"""Independent brute-force elementary route enumerator & HiGHS set-partitioning MILP oracle."""

from __future__ import annotations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from .instance import EVRPInstance
from .physics import cccv_duration, degradation_cost, optimal_tou_charge_start


def solve_exact_enumeration_milp(
    inst: EVRPInstance,
    linear_mode: bool = False,
    ttime_override: np.ndarray | None = None,
    energy_override: np.ndarray | None = None,
    max_routes: int = 50000,
) -> dict:
    """Enumerate ALL feasible elementary routes by DFS and solve exact Set-Partitioning MILP.

    Completely independent of C++17 ESPPRC and Column Generation — used strictly to prove
    0.000% duality/optimality gap on small instances (N <= 9).
    """
    ttime = inst.base_ttime_h if ttime_override is None else ttime_override
    energy = inst.base_energy_kwh if energy_override is None else energy_override
    nc = inst.n_cust
    sink = inst.sink
    chg = inst.charging
    costs = inst.costs
    levels = chg.charge_levels_kwh

    routes: list[list[int]] = []
    chg_targets: list[list[float]] = []
    route_costs: list[float] = []
    truncated = False

    def dfs(
        u: int,
        visited_mask: int,
        t: float,
        w: float,
        q: float,
        cost: float,
        chg_cnt: int,
        path: list[int],
        ct: list[float],
    ) -> None:
        nonlocal truncated
        if len(routes) >= max_routes:
            truncated = True
            return
        is_u_stat = nc < u < sink
        for v in range(1, sink + 1):
            if v == u:
                continue
            if u == 0 and (v == sink or nc < v < sink):
                continue
            if is_u_stat and nc < v < sink:
                continue
            e_uv = float(energy[u, v])
            if q - e_uv < chg.b_min_kwh - 1e-9:
                continue
            t_uv = float(ttime[u, v])
            arr = t + t_uv
            if arr > float(inst.latest_h[v]) + 1e-9:
                continue
            start = max(arr, float(inst.earliest_h[v]))
            q_arr = q - e_uv
            leg_c = costs.c_dist_usd_km * float(inst.dist_km[u, v]) + costs.c_drv_usd_h * t_uv

            if v == sink:
                routes.append(path + [sink])
                chg_targets.append(ct + [-1.0])
                route_costs.append(cost + leg_c)
            elif 1 <= v <= nc:
                bit = 1 << (v - 1)
                if visited_mask & bit:
                    continue
                w_new = w + float(inst.demand_kg[v])
                if w_new > inst.capacity_kg + 1e-9:
                    continue
                t_dep = start + float(inst.service_h[v])
                if t_dep + float(ttime[v, sink]) > float(inst.latest_h[sink]) + 1e-9:
                    continue
                dfs(
                    v,
                    visited_mask | bit,
                    t_dep,
                    w_new,
                    q_arr,
                    cost + leg_c + costs.c_drv_usd_h * float(inst.service_h[v]),
                    chg_cnt,
                    path + [v],
                    ct + [-1.0],
                )
            else:
                if chg_cnt >= inst.max_charges:
                    continue
                for q_dep in levels:
                    if q_dep <= q_arr + 1e-4:
                        continue
                    dt_chg = cccv_duration(q_arr, q_dep, chg, linear_mode)
                    if start + dt_chg > float(inst.latest_h[v]) + 1e-9:
                        continue
                    if start + dt_chg + float(ttime[v, sink]) > float(inst.latest_h[sink]) + 1e-9:
                        continue
                    max_lat = min(float(inst.latest_h[v]), float(inst.latest_h[sink]) - float(ttime[v, sink]))
                    best_ts, elec_c = optimal_tou_charge_start(start, max_lat, q_arr, q_dep, chg, linear_mode)
                    deg_c = degradation_cost(q_arr, q_dep, inst)
                    dfs(
                        v,
                        visited_mask,
                        best_ts + dt_chg,
                        w,
                        q_dep,
                        cost + leg_c + elec_c + costs.c_drv_usd_h * dt_chg + deg_c,
                        chg_cnt + 1,
                        path + [v],
                        ct + [q_dep],
                    )

    dfs(0, 0, float(inst.earliest_h[0]), 0.0, chg.b_cap_kwh, costs.fixed_vehicle_usd, 0, [0], [-1.0])

    n_cols = len(routes)
    if n_cols == 0:
        return {"status": "infeasible", "obj": float("inf"), "routes": [], "charge_targets": [], "n_enumerated": 0}

    # Build exact set-partitioning MILP: sum_r a_ir * x_r == 1, sum_r x_r <= max_vehicles.
    A = np.zeros((nc + 1, n_cols), dtype=np.float64)
    for j, r in enumerate(routes):
        for node in r:
            if 1 <= node <= nc:
                A[node - 1, j] += 1.0
        A[nc, j] = 1.0
    lb = np.concatenate([np.ones(nc), [0.0]])
    ub = np.concatenate([np.ones(nc), [float(inst.max_vehicles)]])
    c = np.asarray(route_costs, dtype=np.float64)
    res = milp(
        c=c,
        integrality=np.ones(n_cols, dtype=np.int8),
        bounds=Bounds(0.0, 1.0),
        constraints=LinearConstraint(A, lb, ub),
    )
    if not res.success:
        return {
            "status": f"milp_failed:{res.message}",
            "obj": float("inf"),
            "routes": [],
            "charge_targets": [],
            "n_enumerated": n_cols,
            "truncated": truncated,
        }
    sel = [j for j, v in enumerate(res.x) if v > 0.5]
    return {
        "status": "optimal" if not truncated else "truncated",
        "obj": float(res.fun),
        "routes": [routes[j] for j in sel],
        "charge_targets": [chg_targets[j] for j in sel],
        "route_costs": [route_costs[j] for j in sel],
        "n_enumerated": n_cols,
        "truncated": truncated,
    }
