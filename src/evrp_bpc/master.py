"""Exact Column Generation (Wentges dual stabilization + Lagrangian bounds) & Branch-and-Price."""

from __future__ import annotations

from dataclasses import dataclass, field
import heapq
import time
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

from .instance import EVRPInstance
from .physics import evaluate_route_deterministic
from .pricing import solve_espprc_cpp


BIG_M_PENALTY = 1.0e5


@dataclass
class Column:
    """Single route column in the Restricted Master Problem."""

    route: list[int]
    charge_targets: list[float]
    cost: float
    cover: np.ndarray  # length n_cust (integer visit counts)
    arcs: set[tuple[int, int]]
    is_elementary: bool


@dataclass
class BnPResult:
    """Complete Branch-and-Price optimization trace & solution summary."""

    status: str
    obj_ub: float
    root_lp_lb: float
    best_lb: float
    gap_pct: float
    routes: list[list[int]]
    charge_targets: list[list[float]]
    route_costs: list[float]
    n_vehicles: int
    n_charge_stops: int
    cg_iterations_root: int
    nodes_explored: int
    n_columns_total: int
    wall_time_s: float
    pricing_time_s: float
    rmp_time_s: float
    root_history: list[dict] = field(default_factory=list)


def make_column(inst: EVRPInstance, route: list[int], charge_targets: list[float], cost: float) -> Column:
    cover = np.zeros(inst.n_cust, dtype=np.float64)
    seen = set()
    is_elem = True
    for node in route:
        if 1 <= node <= inst.n_cust:
            cover[node - 1] += 1.0
            if node in seen:
                is_elem = False
            seen.add(node)
    arcs = {(route[i], route[i + 1]) for i in range(len(route) - 1)}
    return Column(
        route=list(route),
        charge_targets=list(charge_targets),
        cost=float(cost),
        cover=cover,
        arcs=arcs,
        is_elementary=is_elem,
    )


def _col_key(route: list[int], charge_targets: list[float]) -> tuple:
    return (tuple(route), tuple(round(x, 4) for x in charge_targets))


def build_initial_columns(
    inst: EVRPInstance,
    linear_mode: bool = False,
    ttime_override: np.ndarray | None = None,
    energy_override: np.ndarray | None = None,
    extra_routes: list[tuple[list[int], list[float]]] | None = None,
) -> list[Column]:
    """Seed RMP with single-customer feasible routes (plus optional warm-start routes)."""
    cols: list[Column] = []
    seen_keys: set[tuple] = set()
    sink = inst.sink
    levels = inst.charging.charge_levels_kwh

    for i in range(1, inst.n_cust + 1):
        r = [0, i, sink]
        ct = [-1.0, -1.0, -1.0]
        feas, cost = evaluate_route_deterministic(inst, r, ct, linear_mode, ttime_override, energy_override)
        if feas:
            key = _col_key(r, ct)
            seen_keys.add(key)
            cols.append(make_column(inst, r, ct, cost))
            continue
        # Try single-station rescue route if direct trip exceeds battery range.
        for s in range(inst.n_cust + 1, sink):
            for q_dep in levels:
                for cand_r, cand_ct in [
                    ([0, i, s, sink], [-1.0, -1.0, q_dep, -1.0]),
                    ([0, s, i, sink], [-1.0, q_dep, -1.0, -1.0]),
                ]:
                    ok, c = evaluate_route_deterministic(
                        inst, cand_r, cand_ct, linear_mode, ttime_override, energy_override
                    )
                    if ok:
                        key = _col_key(cand_r, cand_ct)
                        if key not in seen_keys:
                            seen_keys.add(key)
                            cols.append(make_column(inst, cand_r, cand_ct, c))
                        break

    if extra_routes:
        for r, ct in extra_routes:
            ok, c = evaluate_route_deterministic(inst, r, ct, linear_mode, ttime_override, energy_override)
            if ok:
                key = _col_key(r, ct)
                if key not in seen_keys:
                    seen_keys.add(key)
                    cols.append(make_column(inst, r, ct, c))
    return cols


def _solve_rmp_lp(
    inst: EVRPInstance,
    active_cols: list[Column],
    fleet_max: float | None = None,
    fleet_min: float | None = None,
) -> dict:
    """Solve continuous Set-Partitioning RMP with slack variables using SciPy HiGHS."""
    nc = inst.n_cust
    k_max = float(inst.max_vehicles if fleet_max is None else fleet_max)
    n_c = len(active_cols)
    n_vars = n_c + nc  # columns + Big-M artificial slacks

    c = np.concatenate([
        np.array([col.cost for col in active_cols], dtype=np.float64),
        np.full(nc, BIG_M_PENALTY, dtype=np.float64),
    ])

    # Equality: A_eq @ x = 1 (set partitioning for exact optimality even with non-triangle/ToU).
    A_eq = np.zeros((nc, n_vars), dtype=np.float64)
    for j, col in enumerate(active_cols):
        A_eq[:, j] = col.cover
    for i in range(nc):
        A_eq[i, n_c + i] = 1.0
    b_eq = np.ones(nc, dtype=np.float64)

    A_ub_rows = []
    b_ub_vals = []
    # sum lambda_r <= k_max
    row_max = np.zeros(n_vars, dtype=np.float64)
    row_max[:n_c] = 1.0
    A_ub_rows.append(row_max)
    b_ub_vals.append(k_max)
    has_min = fleet_min is not None and fleet_min > 0.0
    if has_min:
        row_min = np.zeros(n_vars, dtype=np.float64)
        row_min[:n_c] = -1.0
        A_ub_rows.append(row_min)
        b_ub_vals.append(-float(fleet_min))

    A_ub = np.vstack(A_ub_rows)
    b_ub = np.array(b_ub_vals, dtype=np.float64)

    res = linprog(
        c=c,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=(0.0, None),
        method="highs",
    )
    if not res.success:
        return {"success": False, "message": res.message}

    # Sign convention check for HiGHS marginals in scipy.optimize.linprog:
    # Minimize c^T x s.t. A_eq x = b_eq, A_ub x <= b_ub.
    # At optimum, res.eqlin.marginals gives dy_eq with d(obj)/d(b_eq) = +pi_i (customer dual credit).
    # res.ineqlin.marginals gives mu <= 0 for <= constraints (sum lam <= k_max).
    # Check Lagrangian: obj = sum pi_i + k_max * mu_max (- fleet_min * mu_min).
    pi = np.asarray(res.eqlin.marginals, dtype=np.float64)
    mu_max = float(res.ineqlin.marginals[0])
    mu_min = float(res.ineqlin.marginals[1]) if has_min else 0.0
    # Combined fleet dual subtracting from route reduced cost:
    # In primal LP dual: A_eq^T pi + A_ub^T mu <= c  =>  cover^T pi + mu_max - mu_min <= c_r
    # => rc_r = c_r - cover^T pi - (mu_max - mu_min).
    dual_fleet = mu_max - mu_min
    slack_vals = res.x[n_c:]
    return {
        "success": True,
        "obj": float(res.fun),
        "x": res.x[:n_c].copy(),
        "slacks": slack_vals.copy(),
        "pi": pi.copy(),
        "mu_max": mu_max,
        "mu_min": mu_min,
        "dual_fleet": dual_fleet,
        "k_max": k_max,
        "k_min": float(fleet_min) if has_min else 0.0,
    }


def _solve_node_cg(
    inst: EVRPInstance,
    col_pool: list[Column],
    col_keys: set[tuple],
    forbidden: np.ndarray,
    fleet_max: float | None,
    fleet_min: float | None,
    linear_mode: bool,
    ng_size: int,
    wentges_alpha: float,
    bidirectional: bool,
    use_feillet: bool,
    max_cg_iter: int,
    max_labels: int,
    ttime_override: np.ndarray | None,
    energy_override: np.ndarray | None,
    record_history: bool = False,
) -> dict:
    """Solve Column Generation at a single Branch-and-Price node with Wentges stabilization."""
    t_pricing_tot = 0.0
    t_rmp_tot = 0.0
    history: list[dict] = []

    pi_stab: np.ndarray | None = None
    mu_max_stab = 0.0
    mu_min_stab = 0.0
    alpha_cur = wentges_alpha
    best_lag_lb = -float("inf")
    cur_ng = ng_size
    exact_converged = False
    iters = 0
    last_rmp = None
    active_cols: list[Column] = []

    for it in range(1, max_cg_iter + 1):
        iters = it
        active_cols = [
            col for col in col_pool
            if all(forbidden[u, v] == 0 for (u, v) in col.arcs)
        ]
        if not active_cols:
            return {"status": "infeasible", "iters": iters, "pricing_s": t_pricing_tot, "rmp_s": t_rmp_tot, "history": history}

        t0 = time.perf_counter()
        rmp = _solve_rmp_lp(inst, active_cols, fleet_max=fleet_max, fleet_min=fleet_min)
        t_rmp_tot += time.perf_counter() - t0
        if not rmp["success"]:
            return {"status": "infeasible", "iters": iters, "pricing_s": t_pricing_tot, "rmp_s": t_rmp_tot, "history": history}
        last_rmp = rmp

        pi_rmp = rmp["pi"]
        mu_max_rmp = rmp["mu_max"]
        mu_min_rmp = rmp["mu_min"]

        if pi_stab is None or wentges_alpha <= 0.0:
            pi_query = pi_rmp
            mu_max_query = mu_max_rmp
            mu_min_query = mu_min_rmp
            is_stab_step = False
        else:
            pi_query = alpha_cur * pi_stab + (1.0 - alpha_cur) * pi_rmp
            mu_max_query = alpha_cur * mu_max_stab + (1.0 - alpha_cur) * mu_max_rmp
            mu_min_query = alpha_cur * mu_min_stab + (1.0 - alpha_cur) * mu_min_rmp
            is_stab_step = alpha_cur > 1e-4

        dual_fleet_query = mu_max_query - mu_min_query

        t0 = time.perf_counter()
        pr = solve_espprc_cpp(
            inst=inst,
            duals=pi_query,
            dual_fleet=dual_fleet_query,
            forbidden=forbidden,
            linear_mode=linear_mode,
            ng_size=cur_ng,
            bidirectional=bidirectional,
            use_feillet=use_feillet,
            max_columns=25,
            max_labels=max_labels,
            ttime_override=ttime_override,
            energy_override=energy_override,
        )
        t_pricing_tot += time.perf_counter() - t0

        # Valid Lagrangian lower bound evaluated at (pi_query, mu_query) ONLY if pricing terminated exactly!
        best_rc = float(pr["best_rc"])
        if pr["exact_terminated"]:
            dual_const = float(np.sum(pi_query)) + rmp["k_max"] * mu_max_query - rmp["k_min"] * mu_min_query
            min_rc_neg = min(0.0, best_rc) if best_rc < 1e20 else 0.0
            lag_lb = dual_const + rmp["k_max"] * min_rc_neg
            if lag_lb > best_lag_lb:
                best_lag_lb = lag_lb
                pi_stab = pi_query.copy()
                mu_max_stab = mu_max_query
                mu_min_stab = mu_min_query
        elif pi_stab is None:
            pi_stab = pi_rmp.copy()
            mu_max_stab = mu_max_rmp
            mu_min_stab = mu_min_rmp

        added = 0
        for r, ct, cost in zip(pr["routes"], pr["charge_targets"], pr["route_costs"]):
            key = _col_key(r, ct)
            if key not in col_keys:
                col_keys.add(key)
                col_pool.append(make_column(inst, r, ct, cost))
                added += 1

        if record_history:
            history.append({
                "iter": it,
                "z_rmp": float(rmp["obj"]),
                "lag_lb": float(best_lag_lb) if best_lag_lb > -1e20 else float("nan"),
                "best_rc": best_rc if best_rc < 1e20 else 0.0,
                "added": added,
                "n_cols": len(col_pool),
                "labels_gen": int(pr["labels_generated"]),
                "labels_dom": int(pr["labels_dominated"]),
                "alpha": float(alpha_cur if is_stab_step else 0.0),
                "slack_sum": float(np.sum(rmp["slacks"])),
            })

        if added == 0:
            if is_stab_step:
                # Misprice recovery: decay smoothing toward exact RMP duals.
                alpha_cur = 0.0 if alpha_cur < 0.15 else alpha_cur * 0.5
                continue
            if not pr["exact_terminated"]:
                # Pricing truncated without improving columns -> stop honestly (not exact!).
                break
            # Check if optimal LP solution contains non-elementary ng-route columns;
            # if so, tighten ng_size up to exact elementary to prove elementary optimality!
            non_elem = any(
                rmp["x"][j] > 1e-6 and not active_cols[j].is_elementary
                for j in range(len(active_cols))
            )
            if non_elem and cur_ng < inst.n_cust:
                cur_ng = inst.n_cust
                continue
            exact_converged = True
            break

    # Final RMP solve with newly added columns (if loop hit max_cg_iter or converged).
    if last_rmp is None:
        return {"status": "infeasible", "iters": iters, "pricing_s": t_pricing_tot, "rmp_s": t_rmp_tot, "history": history}
    if float(np.sum(last_rmp["slacks"])) > 1e-5:
        return {
            "status": "infeasible_slack",
            "obj": float("inf"),
            "lb": best_lag_lb if exact_converged else float("nan"),
            "iters": iters,
            "pricing_s": t_pricing_tot,
            "rmp_s": t_rmp_tot,
            "history": history,
        }
    return {
        "status": "optimal" if exact_converged else "iter_limit",
        "obj": float(last_rmp["obj"]),
        "lb": float(last_rmp["obj"]) if exact_converged else max(best_lag_lb, -float("inf")),
        "x": last_rmp["x"],
        "active_cols": active_cols,
        "exact_converged": exact_converged,
        "iters": iters,
        "pricing_s": t_pricing_tot,
        "rmp_s": t_rmp_tot,
        "history": history,
    }


def _diving_mip_heuristic(inst: EVRPInstance, col_pool: list[Column], fleet_max: int | None = None) -> tuple[float, list[Column]]:
    """Solve restricted-master Set-Partitioning MILP over currently generated elementary columns."""
    elem_cols = [c for c in col_pool if c.is_elementary]
    if not elem_cols:
        return float("inf"), []
    nc = inst.n_cust
    k_max = float(inst.max_vehicles if fleet_max is None else fleet_max)
    n_c = len(elem_cols)
    A = np.zeros((nc + 1, n_c), dtype=np.float64)
    for j, col in enumerate(elem_cols):
        A[:nc, j] = col.cover
        A[nc, j] = 1.0
    lb = np.concatenate([np.ones(nc), [0.0]])
    ub = np.concatenate([np.ones(nc), [k_max]])
    c = np.array([col.cost for col in elem_cols], dtype=np.float64)
    res = milp(
        c=c,
        integrality=np.ones(n_c, dtype=np.int8),
        bounds=Bounds(0.0, 1.0),
        constraints=LinearConstraint(A, lb, ub),
    )
    if not res.success:
        return float("inf"), []
    chosen = [elem_cols[j] for j, v in enumerate(res.x) if v > 0.5]
    return float(res.fun), chosen


def _find_branch_decision(inst: EVRPInstance, active_cols: list[Column], x: np.ndarray) -> tuple | None:
    """Select most-fractional arc flow (or fleet count fallback)."""
    # First check if solution is already integral & elementary.
    if all(abs(v - round(v)) < 1e-6 for v in x):
        if all(active_cols[j].is_elementary for j, v in enumerate(x) if v > 0.5):
            return None

    # Fleet size fractional?
    k_val = float(np.sum(x))
    k_frac = abs(k_val - round(k_val))

    arc_flows: dict[tuple[int, int], float] = {}
    for j, col in enumerate(active_cols):
        val = float(x[j])
        if val <= 1e-7:
            continue
        for arc in col.arcs:
            arc_flows[arc] = arc_flows.get(arc, 0.0) + val

    best_arc = None
    best_score = 1.0
    for arc, flow in arc_flows.items():
        u, v = arc
        # Branch primarily on arcs touching at least one customer.
        if not (1 <= u <= inst.n_cust or 1 <= v <= inst.n_cust):
            continue
        dist_half = abs(flow - 0.5)
        if flow > 1e-5 and flow < 1.0 - 1e-5 and dist_half < best_score:
            best_score = dist_half
            best_arc = arc

    if best_arc is not None:
        return ("arc", best_arc)
    if k_frac > 1e-5:
        return ("fleet", int(np.floor(k_val)))
    return None


def solve_branch_and_price(
    inst: EVRPInstance,
    linear_mode: bool = False,
    ng_size: int = 8,
    wentges_alpha: float = 0.6,
    bidirectional: bool = True,
    use_feillet: bool = True,
    max_nodes: int = 35,
    max_cg_iter_root: int = 160,
    max_cg_iter_node: int = 60,
    max_labels: int = 120000,
    time_limit_s: float = 60.0,
    gap_tol: float = 1e-4,
    ttime_override: np.ndarray | None = None,
    energy_override: np.ndarray | None = None,
    extra_routes: list[tuple[list[int], list[float]]] | None = None,
    root_only: bool = False,
) -> BnPResult:
    """Solve E-VRPTW-NL via exact Branch-and-Price with Wentges stabilization & HiGHS diving."""
    t_start = time.perf_counter()
    n = inst.n_nodes
    col_pool = build_initial_columns(inst, linear_mode, ttime_override, energy_override, extra_routes)
    col_keys = {_col_key(c.route, c.charge_targets) for c in col_pool}

    incumbent_obj = float("inf")
    incumbent_cols: list[Column] = []
    tot_pricing_s = 0.0
    tot_rmp_s = 0.0

    # Priority queue of open B&P nodes: (parent_lb, node_id, forbidden, fleet_max, fleet_min)
    root_forb = np.zeros((n, n), dtype=np.uint8)
    node_id_counter = 0
    nodes_explored = 0

    root_res = _solve_node_cg(
        inst=inst,
        col_pool=col_pool,
        col_keys=col_keys,
        forbidden=root_forb,
        fleet_max=None,
        fleet_min=None,
        linear_mode=linear_mode,
        ng_size=ng_size,
        wentges_alpha=wentges_alpha,
        bidirectional=bidirectional,
        use_feillet=use_feillet,
        max_cg_iter=max_cg_iter_root,
        max_labels=max_labels,
        ttime_override=ttime_override,
        energy_override=energy_override,
        record_history=True,
    )
    tot_pricing_s += root_res["pricing_s"]
    tot_rmp_s += root_res["rmp_s"]
    nodes_explored += 1

    if root_res["status"] not in ("optimal", "iter_limit"):
        return BnPResult(
            status=root_res["status"],
            obj_ub=float("inf"),
            root_lp_lb=float("nan"),
            best_lb=float("nan"),
            gap_pct=float("nan"),
            routes=[],
            charge_targets=[],
            route_costs=[],
            n_vehicles=0,
            n_charge_stops=0,
            cg_iterations_root=root_res["iters"],
            nodes_explored=nodes_explored,
            n_columns_total=len(col_pool),
            wall_time_s=time.perf_counter() - t_start,
            pricing_time_s=tot_pricing_s,
            rmp_time_s=tot_rmp_s,
            root_history=root_res["history"],
        )

    root_lb = float(root_res["lb"]) if np.isfinite(root_res["lb"]) else float(root_res["obj"])

    # Check root integrality + run diving MIP heuristic on root column pool.
    br_root = _find_branch_decision(inst, root_res["active_cols"], root_res["x"])
    if br_root is None and root_res.get("exact_converged", False):
        incumbent_obj = float(root_res["obj"])
        incumbent_cols = [root_res["active_cols"][j] for j, v in enumerate(root_res["x"]) if v > 0.5]
        open_nodes: list[tuple] = []
    else:
        mip_obj, mip_cols = _diving_mip_heuristic(inst, col_pool)
        if mip_obj < incumbent_obj:
            incumbent_obj, incumbent_cols = mip_obj, mip_cols
        open_nodes = []
        if not root_only and root_res.get("exact_converged", False) and br_root is not None:
            gap0 = (incumbent_obj - root_lb) / max(1.0, abs(incumbent_obj)) if np.isfinite(incumbent_obj) else 1.0
            if gap0 > gap_tol:
                open_nodes.append((root_lb, node_id_counter, root_forb, None, None, br_root))

    best_open_lb = root_lb
    while open_nodes and nodes_explored < max_nodes and (time.perf_counter() - t_start) < time_limit_s:
        parent_lb, _, forb_p, fmax_p, fmin_p, decision = heapq.heappop(open_nodes)
        if np.isfinite(incumbent_obj) and parent_lb >= incumbent_obj * (1.0 - gap_tol):
            continue

        children = []
        if decision[0] == "arc":
            u, v = decision[1]
            # Left branch: forbid (u, v).
            f_left = forb_p.copy()
            f_left[u, v] = 1
            children.append((f_left, fmax_p, fmin_p))
            # Right branch: force (u, v).
            f_right = forb_p.copy()
            if 1 <= u <= inst.n_cust:
                for k in range(n):
                    if k != v:
                        f_right[u, k] = 1
            if 1 <= v <= inst.n_cust:
                for k in range(n):
                    if k != u:
                        f_right[k, v] = 1
            children.append((f_right, fmax_p, fmin_p))
        else:
            k_floor = decision[1]
            children.append((forb_p.copy(), float(k_floor), fmin_p))
            children.append((forb_p.copy(), fmax_p, float(k_floor + 1)))

        for f_c, fmax_c, fmin_c in children:
            if nodes_explored >= max_nodes or (time.perf_counter() - t_start) >= time_limit_s:
                break
            cres = _solve_node_cg(
                inst=inst,
                col_pool=col_pool,
                col_keys=col_keys,
                forbidden=f_c,
                fleet_max=fmax_c,
                fleet_min=fmin_c,
                linear_mode=linear_mode,
                ng_size=ng_size,
                wentges_alpha=wentges_alpha,
                bidirectional=bidirectional,
                use_feillet=use_feillet,
                max_cg_iter=max_cg_iter_node,
                max_labels=max_labels,
                ttime_override=ttime_override,
                energy_override=energy_override,
            )
            tot_pricing_s += cres["pricing_s"]
            tot_rmp_s += cres["rmp_s"]
            nodes_explored += 1
            if cres["status"] not in ("optimal", "iter_limit"):
                continue
            node_lb = float(cres["lb"]) if np.isfinite(cres["lb"]) else float(cres["obj"])
            if np.isfinite(incumbent_obj) and node_lb >= incumbent_obj * (1.0 - gap_tol):
                continue
            dec_c = _find_branch_decision(inst, cres["active_cols"], cres["x"])
            if dec_c is None:
                if float(cres["obj"]) < incumbent_obj:
                    incumbent_obj = float(cres["obj"])
                    incumbent_cols = [cres["active_cols"][j] for j, val in enumerate(cres["x"]) if val > 0.5]
            elif cres.get("exact_converged", False):
                node_id_counter += 1
                heapq.heappush(open_nodes, (node_lb, node_id_counter, f_c, fmax_c, fmin_c, dec_c))

        # Periodic primal MIP diving over enriched column pool.
        if nodes_explored % 3 == 0:
            mip_obj, mip_cols = _diving_mip_heuristic(inst, col_pool)
            if mip_obj < incumbent_obj:
                incumbent_obj, incumbent_cols = mip_obj, mip_cols

    # Final MIP diving polish.
    if not incumbent_cols or (open_nodes and len(open_nodes) > 0):
        mip_obj, mip_cols = _diving_mip_heuristic(inst, col_pool)
        if mip_obj < incumbent_obj:
            incumbent_obj, incumbent_cols = mip_obj, mip_cols

    if not open_nodes and root_res.get("exact_converged", False) and not root_only:
        best_open_lb = incumbent_obj
        status = "optimal"
    elif open_nodes:
        best_open_lb = min(item[0] for item in open_nodes)
        if np.isfinite(incumbent_obj) and best_open_lb > incumbent_obj:
            best_open_lb = incumbent_obj
        status = "node_or_time_limit"
    else:
        best_open_lb = root_lb
        status = "root_mip_heuristic" if root_only else "gap_or_iter_limit"

    gap_pct = (
        0.0
        if (status == "optimal" or (np.isfinite(incumbent_obj) and best_open_lb >= incumbent_obj * (1.0 - 1e-6)))
        else (100.0 * max(0.0, incumbent_obj - best_open_lb) / max(1.0, abs(incumbent_obj)))
        if np.isfinite(incumbent_obj) and np.isfinite(best_open_lb)
        else float("nan")
    )
    n_chg = sum(sum(1 for node in col.route if inst.n_cust < node < inst.sink) for col in incumbent_cols)
    return BnPResult(
        status=status,
        obj_ub=float(incumbent_obj),
        root_lp_lb=root_lb,
        best_lb=best_open_lb,
        gap_pct=gap_pct,
        routes=[c.route for c in incumbent_cols],
        charge_targets=[c.charge_targets for c in incumbent_cols],
        route_costs=[c.cost for c in incumbent_cols],
        n_vehicles=len(incumbent_cols),
        n_charge_stops=n_chg,
        cg_iterations_root=root_res["iters"],
        nodes_explored=nodes_explored,
        n_columns_total=len(col_pool),
        wall_time_s=time.perf_counter() - t_start,
        pricing_time_s=tot_pricing_s,
        rmp_time_s=tot_rmp_s,
        root_history=root_res["history"],
    )
