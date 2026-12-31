"""Fast strong heuristic baselines: Nearest-Neighbor & Adaptive Large Neighborhood Search (ALNS)."""

from __future__ import annotations

import time
import numpy as np

from .instance import EVRPInstance
from .physics import evaluate_route_deterministic


def _quick_tw_cap_ok(
    inst: EVRPInstance,
    cust_seq: list[int],
    ttime: np.ndarray,
) -> bool:
    """Fast O(L) necessary check: capacity & time windows (adding a station only adds time)."""
    w = 0.0
    t = float(inst.earliest_h[0])
    prev = 0
    for node in cust_seq:
        w += float(inst.demand_kg[node])
        if w > inst.capacity_kg + 1e-8:
            return False
        arr = t + float(ttime[prev, node])
        if arr > float(inst.latest_h[node]) + 1e-8:
            return False
        t = max(arr, float(inst.earliest_h[node])) + float(inst.service_h[node])
        prev = node
    if t + float(ttime[prev, inst.sink]) > float(inst.latest_h[inst.sink]) + 1e-8:
        return False
    return True


def _best_station_repair(
    inst: EVRPInstance,
    cust_seq: list[int],
    linear_mode: bool,
    ttime_override: np.ndarray | None,
    energy_override: np.ndarray | None,
) -> tuple[bool, float, list[int], list[float]]:
    """Evaluate a customer sequence directly or with optimal single station insertion."""
    ttime = inst.base_ttime_h if ttime_override is None else ttime_override
    if not _quick_tw_cap_ok(inst, cust_seq, ttime):
        return False, float("inf"), [], []
    sink = inst.sink
    r0 = [0] + cust_seq + [sink]
    ct0 = [-1.0] * len(r0)
    ok, c = evaluate_route_deterministic(inst, r0, ct0, linear_mode, ttime_override, energy_override)
    if ok:
        return True, c, r0, ct0

    best = (False, float("inf"), [], [])
    if inst.n_stat == 0:
        return best
    levels = inst.charging.charge_levels_kwh
    energy = inst.base_energy_kwh if energy_override is None else energy_override
    # Only try inserting before energy runs out (find first index where energy < b_min).
    q = inst.charging.b_cap_kwh
    fail_pos = len(r0) - 1
    for i in range(len(r0) - 1):
        q -= float(energy[r0[i], r0[i + 1]])
        if q < inst.charging.b_min_kwh - 1e-8:
            fail_pos = i + 1
            break
    for pos in range(1, min(len(r0), fail_pos + 1)):
        for s in range(inst.n_cust + 1, sink):
            for q_dep in levels:
                cand_r = r0[:pos] + [s] + r0[pos:]
                cand_ct = ct0[:pos] + [q_dep] + ct0[pos:]
                ok1, c1 = evaluate_route_deterministic(
                    inst, cand_r, cand_ct, linear_mode, ttime_override, energy_override
                )
                if ok1 and c1 < best[1]:
                    best = (True, c1, cand_r, cand_ct)
    return best


def solve_nearest_neighbor(
    inst: EVRPInstance,
    linear_mode: bool = True,
    ttime_override: np.ndarray | None = None,
    energy_override: np.ndarray | None = None,
) -> dict:
    """Greedy earliest-feasible Nearest-Neighbor EVRP constructive baseline."""
    t0 = time.perf_counter()
    unvisited = set(range(1, inst.n_cust + 1))
    routes: list[list[int]] = []
    chg_targets: list[list[float]] = []
    costs_list: list[float] = []

    while unvisited:
        cur_seq: list[int] = []
        cur_best: tuple[bool, float, list[int], list[float]] | None = None
        while unvisited:
            last = cur_seq[-1] if cur_seq else 0
            cands = sorted(unvisited, key=lambda j: (float(inst.latest_h[j]), float(inst.dist_km[last, j])))
            chosen = None
            for j in cands[:8]:
                res = _best_station_repair(inst, cur_seq + [j], linear_mode, ttime_override, energy_override)
                if res[0]:
                    chosen = (j, res)
                    break
            if chosen is None:
                break
            j, res = chosen
            cur_seq.append(j)
            cur_best = res
            unvisited.remove(j)
        if cur_best is None:
            # Force singleton fallback with station search.
            j = min(unvisited)
            unvisited.remove(j)
            ok, c, r, ct = _best_station_repair(inst, [j], linear_mode, ttime_override, energy_override)
            if not ok:
                r = [0, j, inst.sink]
                ct = [-1.0, -1.0, -1.0]
                c = 500.0
            routes.append(r)
            chg_targets.append(ct)
            costs_list.append(c)
        else:
            routes.append(cur_best[2])
            chg_targets.append(cur_best[3])
            costs_list.append(cur_best[1])

    return {
        "routes": routes,
        "charge_targets": chg_targets,
        "route_costs": costs_list,
        "obj": float(sum(costs_list)),
        "n_vehicles": len(routes),
        "n_charge_stops": sum(sum(1 for x in r if inst.n_cust < x < inst.sink) for r in routes),
        "wall_time_s": time.perf_counter() - t0,
    }


def _extract_cust_seqs(inst: EVRPInstance, routes: list[list[int]]) -> list[list[int]]:
    seqs = []
    for r in routes:
        s = [x for x in r if 1 <= x <= inst.n_cust]
        if s:
            seqs.append(s)
    return seqs


def _eval_solution_seqs(
    inst: EVRPInstance,
    seqs: list[list[int]],
    linear_mode: bool,
    ttime_override: np.ndarray | None,
    energy_override: np.ndarray | None,
) -> tuple[bool, float, list[list[int]], list[list[float]], list[float]]:
    routes, cts, costs = [], [], []
    tot = 0.0
    for sq in seqs:
        if not sq:
            continue
        ok, c, r, ct = _best_station_repair(inst, sq, linear_mode, ttime_override, energy_override)
        if not ok:
            return False, float("inf"), [], [], []
        routes.append(r)
        cts.append(ct)
        costs.append(c)
        tot += c
    return True, tot, routes, cts, costs


def solve_alns(
    inst: EVRPInstance,
    linear_mode: bool = False,
    ttime_override: np.ndarray | None = None,
    energy_override: np.ndarray | None = None,
    n_iters: int = 180,
    seed: int = 123,
) -> dict:
    """Strong Adaptive Large Neighborhood Search (Shaw/random destroy + greedy/regret repair)."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed + inst.seed * 17)
    init = solve_nearest_neighbor(inst, linear_mode, ttime_override, energy_override)
    cur_seqs = _extract_cust_seqs(inst, init["routes"])
    ok, cur_cost, cur_r, cur_ct, cur_costs = _eval_solution_seqs(
        inst, cur_seqs, linear_mode, ttime_override, energy_override
    )
    if not ok:
        cur_cost = init["obj"]
        cur_r, cur_ct, cur_costs = init["routes"], init["charge_targets"], init["route_costs"]

    best_seqs = [list(s) for s in cur_seqs]
    best_cost = cur_cost
    best_r, best_ct, best_costs = cur_r, cur_ct, cur_costs

    temp = max(15.0, 0.05 * cur_cost)
    cooling = 0.985
    # Destroy operator weights: [random, shaw_related, single_route_drop]
    w_dest = np.ones(3, dtype=np.float64)

    for _ in range(n_iters):
        p_d = w_dest / np.sum(w_dest)
        d_op = int(rng.choice(3, p=p_d))
        cand_seqs = [list(s) for s in cur_seqs]
        all_c = [c for s in cand_seqs for c in s]
        q_rem = int(rng.integers(max(1, len(all_c) // 6), max(2, len(all_c) // 3 + 1)))

        if d_op == 0:
            removed = list(rng.choice(all_c, size=min(q_rem, len(all_c)), replace=False))
        elif d_op == 1:
            anchor = int(rng.choice(all_c))
            ranked = sorted(
                all_c,
                key=lambda j: float(inst.dist_km[anchor, j]) + 15.0 * abs(float(inst.earliest_h[anchor] - inst.earliest_h[j])),
            )
            removed = ranked[:q_rem]
        else:
            if cand_seqs:
                ridx = int(rng.integers(0, len(cand_seqs)))
                removed = list(cand_seqs[ridx])
            else:
                removed = []

        rem_set = set(removed)
        cand_seqs = [[c for c in s if c not in rem_set] for s in cand_seqs]
        cand_seqs = [s for s in cand_seqs if s]
        rng.shuffle(removed)

        # Greedy minimum marginal-cost insertion across existing or new route.
        feasible_all = True
        for cust in removed:
            best_ins = (float("inf"), None, None)
            # Option: open a new route.
            ok_n, c_n, _, _ = _best_station_repair(inst, [cust], linear_mode, ttime_override, energy_override)
            if ok_n:
                best_ins = (c_n, len(cand_seqs), 0)
            for ri, sq in enumerate(cand_seqs):
                _, old_c, _, _ = _best_station_repair(inst, sq, linear_mode, ttime_override, energy_override)
                if not np.isfinite(old_c):
                    continue
                for pos in range(len(sq) + 1):
                    trial = sq[:pos] + [cust] + sq[pos:]
                    ok_t, new_c, _, _ = _best_station_repair(inst, trial, linear_mode, ttime_override, energy_override)
                    if ok_t:
                        delta = new_c - old_c
                        if delta < best_ins[0]:
                            best_ins = (delta, ri, pos)
            if best_ins[1] is None:
                feasible_all = False
                break
            if best_ins[1] == len(cand_seqs):
                cand_seqs.append([cust])
            else:
                cand_seqs[best_ins[1]].insert(best_ins[2], cust)

        if not feasible_all:
            temp *= cooling
            continue

        ok_s, cand_cost, cand_r, cand_ct, cand_costs = _eval_solution_seqs(
            inst, cand_seqs, linear_mode, ttime_override, energy_override
        )
        if not ok_s:
            temp *= cooling
            continue

        if cand_cost < best_cost - 1e-6:
            best_cost, best_seqs = cand_cost, cand_seqs
            best_r, best_ct, best_costs = cand_r, cand_ct, cand_costs
            cur_cost, cur_seqs = cand_cost, cand_seqs
            w_dest[d_op] += 1.5
        elif cand_cost < cur_cost or rng.uniform() < np.exp(-(cand_cost - cur_cost) / max(temp, 1e-3)):
            cur_cost, cur_seqs = cand_cost, cand_seqs
            w_dest[d_op] += 0.3
        temp *= cooling

    return {
        "routes": best_r,
        "charge_targets": best_ct,
        "route_costs": best_costs,
        "obj": float(best_cost),
        "n_vehicles": len(best_r),
        "n_charge_stops": sum(sum(1 for x in r if inst.n_cust < x < inst.sink) for r in best_r),
        "wall_time_s": time.perf_counter() - t0,
    }
