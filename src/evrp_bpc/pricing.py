"""ESPPRC pricing interface: C++17 pybind11 engine + pure-Python exact reference oracle."""

from __future__ import annotations

import heapq
import numpy as np

from . import CPP_AVAILABLE, _espprc_core
from .instance import EVRPInstance
from .physics import cccv_duration, degradation_cost, optimal_tou_charge_start


def solve_espprc_cpp(
    inst: EVRPInstance,
    duals: np.ndarray,
    dual_fleet: float,
    forbidden: np.ndarray | None = None,
    linear_mode: bool = False,
    ng_size: int = 64,
    bidirectional: bool = True,
    use_feillet: bool = True,
    max_columns: int = 25,
    max_labels: int = 120000,
    ttime_override: np.ndarray | None = None,
    energy_override: np.ndarray | None = None,
) -> dict:
    """Invoke compiled C++17/pybind11 (ng-)ESPPRC pricing engine."""
    if not CPP_AVAILABLE:
        raise RuntimeError("C++17 extension _espprc_core is not compiled.")
    n = inst.n_nodes
    forb = np.zeros((n, n), dtype=np.uint8) if forbidden is None else np.ascontiguousarray(forbidden, dtype=np.uint8)
    ttime = inst.base_ttime_h if ttime_override is None else ttime_override
    energy = inst.base_energy_kwh if energy_override is None else energy_override
    return _espprc_core.solve_espprc(
        int(inst.n_cust),
        int(inst.n_stat),
        np.ascontiguousarray(inst.dist_km, dtype=np.float64),
        np.ascontiguousarray(ttime, dtype=np.float64),
        np.ascontiguousarray(energy, dtype=np.float64),
        forb,
        np.ascontiguousarray(inst.demand_kg, dtype=np.float64),
        np.ascontiguousarray(inst.service_h, dtype=np.float64),
        np.ascontiguousarray(inst.earliest_h, dtype=np.float64),
        np.ascontiguousarray(inst.latest_h, dtype=np.float64),
        np.ascontiguousarray(duals, dtype=np.float64),
        float(dual_fleet),
        float(inst.capacity_kg),
        float(inst.charging.b_cap_kwh),
        float(inst.charging.b_min_kwh),
        float(inst.costs.fixed_vehicle_usd),
        float(inst.costs.c_dist_usd_km),
        float(inst.costs.c_drv_usd_h),
        float(inst.costs.c_deg_usd_kwh),
        float(inst.costs.kappa_soc),
        list(inst.charging.bps_kwh),
        list(inst.charging.rates_kw),
        list(inst.charging.tou_breaks_h),
        list(inst.charging.tou_prices_usd_kwh),
        list(inst.charging.charge_levels_kwh),
        bool(linear_mode),
        bool(inst.charging.allow_tou_wait),
        int(inst.max_charges),
        int(ng_size),
        bool(bidirectional),
        bool(use_feillet),
        int(max_columns),
        int(max_labels),
    )


def solve_espprc_python_oracle(
    inst: EVRPInstance,
    duals: np.ndarray,
    dual_fleet: float,
    forbidden: np.ndarray | None = None,
    linear_mode: bool = False,
    ng_size: int = 64,
    max_columns: int = 25,
    max_labels: int = 60000,
    ttime_override: np.ndarray | None = None,
    energy_override: np.ndarray | None = None,
) -> dict:
    """Clean pure-Python exact forward labeling oracle for parity & speedup benchmarks."""
    eps = 1e-9
    nc = inst.n_cust
    sink = inst.sink
    n_nodes = inst.n_nodes
    forb = np.zeros((n_nodes, n_nodes), dtype=np.uint8) if forbidden is None else forbidden
    ttime = inst.base_ttime_h if ttime_override is None else ttime_override
    energy = inst.base_energy_kwh if energy_override is None else energy_override
    chg = inst.charging
    costs = inst.costs
    charge_levels = chg.charge_levels_kwh

    # Compute ng-masks.
    all_mask = (1 << nc) - 1
    ng_mask = [0] * n_nodes
    if ng_size >= nc:
        for u in range(1, sink):
            ng_mask[u] = all_mask
    elif ng_size > 0:
        for u in range(1, nc + 1):
            nbrs = sorted(((float(inst.dist_km[u, j]), j) for j in range(1, nc + 1) if j != u))
            m = 1 << (u - 1)
            for _, j in nbrs[: ng_size - 1]:
                m |= 1 << (j - 1)
            ng_mask[u] = m
        for s in range(nc + 1, sink):
            ng_mask[s] = all_mask

    # Labels: [node, parent, chg_visits, rc, time, load, energy, charge_target, ng_mem, active]
    pool: list[list] = []
    node_buckets: list[list[int]] = [[] for _ in range(n_nodes)]
    root = [0, -1, 0, costs.fixed_vehicle_usd - dual_fleet, float(inst.earliest_h[0]), 0.0, chg.b_cap_kwh, -1.0, 0, True]
    pool.append(root)
    node_buckets[0].append(0)
    pq: list[tuple[float, int]] = [(root[3], 0)]
    labels_gen = 0
    labels_dom = 0
    exact_terminated = True
    best_rc = float("inf")
    candidates: dict[tuple, tuple[float, float, list[int], list[float]]] = {}

    def dom(a: list, b: list) -> bool:
        return (
            a[3] <= b[3] + eps
            and a[4] <= b[4] + eps
            and a[5] <= b[5] + eps
            and a[6] >= b[6] - eps
            and a[2] <= b[2]
            and (a[8] & ~b[8]) == 0
        )

    def reconstruct(idx: int) -> tuple[list[int], list[float]]:
        r, c = [], []
        cur = idx
        while cur != -1:
            r.append(pool[cur][0])
            c.append(pool[cur][7])
            cur = pool[cur][1]
        r.reverse()
        c.reverse()
        return r, c

    while pq:
        _, u_idx = heapq.heappop(pq)
        cur = pool[u_idx]
        if not cur[9]:
            continue
        if len(pool) >= max_labels:
            exact_terminated = False
            break
        u = cur[0]
        is_u_stat = nc < u < sink
        for v in range(1, sink + 1):
            if v == u or forb[u, v]:
                continue
            if is_u_stat and nc < v < sink:
                continue
            if u == 0 and (v == sink or nc < v < sink):
                continue
            e_uv = float(energy[u, v])
            if cur[6] - e_uv < chg.b_min_kwh - eps:
                continue
            t_uv = float(ttime[u, v])
            arr = cur[4] + t_uv
            if arr > float(inst.latest_h[v]) + eps:
                continue
            start = max(arr, float(inst.earliest_h[v]))
            q_arr = cur[6] - e_uv
            edge_cost = costs.c_dist_usd_km * float(inst.dist_km[u, v]) + costs.c_drv_usd_h * t_uv

            if v == sink:
                frc = cur[3] + edge_cost
                if frc < best_rc:
                    best_rc = frc
                if frc < -1e-6:
                    r, ct = reconstruct(u_idx)
                    r.append(sink)
                    ct.append(-1.0)
                    key = (tuple(r), tuple(round(x, 4) for x in ct))
                    fcost = frc + dual_fleet + sum(float(duals[n - 1]) for n in r if 1 <= n <= nc)
                    if key not in candidates or frc < candidates[key][0]:
                        candidates[key] = (frc, fcost, r, ct)
                continue

            if 1 <= v <= nc:
                bit = 1 << (v - 1)
                if cur[8] & bit:
                    continue
                w_new = cur[5] + float(inst.demand_kg[v])
                if w_new > inst.capacity_kg + eps:
                    continue
                t_dep = start + float(inst.service_h[v])
                if t_dep + float(ttime[v, sink]) > float(inst.latest_h[sink]) + eps:
                    continue
                ng_new = (cur[8] & ng_mask[v]) | bit
                nxt = [
                    v, u_idx, cur[2],
                    cur[3] + edge_cost + costs.c_drv_usd_h * float(inst.service_h[v]) - float(duals[v - 1]),
                    t_dep, w_new, q_arr, -1.0, ng_new, True,
                ]
                labels_gen += 1
                bkt = node_buckets[v]
                if any(pool[i][9] and dom(pool[i], nxt) for i in bkt):
                    labels_dom += 1
                    continue
                keep = []
                for i in bkt:
                    if pool[i][9] and not dom(nxt, pool[i]):
                        keep.append(i)
                    elif pool[i][9]:
                        pool[i][9] = False
                        labels_dom += 1
                new_idx = len(pool)
                pool.append(nxt)
                keep.append(new_idx)
                node_buckets[v] = keep
                heapq.heappush(pq, (nxt[3], new_idx))
            else:
                if cur[2] >= inst.max_charges:
                    continue
                for q_dep in charge_levels:
                    if q_dep <= q_arr + 1e-4:
                        continue
                    dt_chg = cccv_duration(q_arr, q_dep, chg, linear_mode)
                    if start + dt_chg > float(inst.latest_h[v]) + eps:
                        continue
                    if start + dt_chg + float(ttime[v, sink]) > float(inst.latest_h[sink]) + eps:
                        continue
                    max_lat = min(float(inst.latest_h[v]), float(inst.latest_h[sink]) - float(ttime[v, sink]))
                    best_ts, elec_c = optimal_tou_charge_start(start, max_lat, q_arr, q_dep, chg, linear_mode)
                    deg_c = degradation_cost(q_arr, q_dep, inst)
                    ng_new = cur[8] & ng_mask[v]
                    nxt = [
                        v, u_idx, cur[2] + 1,
                        cur[3] + edge_cost + elec_c + costs.c_drv_usd_h * dt_chg + deg_c,
                        best_ts + dt_chg, cur[5], q_dep, q_dep, ng_new, True,
                    ]
                    labels_gen += 1
                    bkt = node_buckets[v]
                    if any(pool[i][9] and dom(pool[i], nxt) for i in bkt):
                        labels_dom += 1
                        continue
                    keep = []
                    for i in bkt:
                        if pool[i][9] and not dom(nxt, pool[i]):
                            keep.append(i)
                        elif pool[i][9]:
                            pool[i][9] = False
                            labels_dom += 1
                    new_idx = len(pool)
                    pool.append(nxt)
                    keep.append(new_idx)
                    node_buckets[v] = keep
                    heapq.heappush(pq, (nxt[3], new_idx))

    ordered = sorted(candidates.values(), key=lambda x: x[0])[:max_columns]
    return {
        "routes": [x[2] for x in ordered],
        "charge_targets": [x[3] for x in ordered],
        "reduced_costs": [x[0] for x in ordered],
        "route_costs": [x[1] for x in ordered],
        "best_rc": best_rc,
        "labels_generated": labels_gen,
        "labels_dominated": labels_dom,
        "exact_terminated": exact_terminated,
        "used_fallback_uni": False,
    }
