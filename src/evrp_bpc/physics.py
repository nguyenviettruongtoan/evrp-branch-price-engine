"""Python reference physics oracle for CC-CV charging, ToU tariffs, DoD wear, and MC evaluation."""

from __future__ import annotations

import numpy as np
from . import CPP_AVAILABLE, _espprc_core
from .instance import ChargingSpec, EVRPInstance


def cccv_time_from_zero(q_kwh: float, chg: ChargingSpec, linear_mode: bool = False) -> float:
    """Hours required to charge from 0 kWh to q_kwh."""
    if q_kwh <= 0.0:
        return 0.0
    bps = chg.bps_kwh
    rates = chg.rates_kw
    b_cap = bps[-1]
    q = min(q_kwh, b_cap)
    if linear_mode:
        total_t = sum((bps[k + 1] - bps[k]) / rates[k] for k in range(len(rates)))
        return total_t * (q / b_cap)
    t = 0.0
    for k, r in enumerate(rates):
        if q <= bps[k + 1]:
            return t + (q - bps[k]) / r
        t += (bps[k + 1] - bps[k]) / r
    return t


def cccv_duration(q_arr: float, q_dep: float, chg: ChargingSpec, linear_mode: bool = False) -> float:
    """Charging duration in hours from SoC q_arr to q_dep."""
    if q_dep <= q_arr + 1e-9:
        return 0.0
    return cccv_time_from_zero(q_dep, chg, linear_mode) - cccv_time_from_zero(q_arr, chg, linear_mode)


def tou_electricity_cost(
    t_start: float,
    q_arr: float,
    q_dep: float,
    chg: ChargingSpec,
    linear_mode: bool = False,
) -> float:
    """Exact integral of time-of-use tariff over the charging window."""
    if q_dep <= q_arr + 1e-9:
        return 0.0
    dt_total = cccv_duration(q_arr, q_dep, chg, linear_mode)
    if dt_total <= 1e-9:
        return 0.0
    breaks = chg.tou_breaks_h
    prices = chg.tou_prices_usd_kwh

    def integrate_seg(t0: float, t1: float, p_kw: float) -> float:
        c = 0.0
        for b, pr in enumerate(prices):
            lo = max(t0, breaks[b])
            hi = min(t1, breaks[b + 1])
            if hi > lo + 1e-9:
                c += (hi - lo) * p_kw * pr
        if t1 > breaks[-1] + 1e-9:
            lo = max(t0, breaks[-1])
            c += (t1 - lo) * p_kw * prices[-1]
        return c

    if linear_mode:
        return integrate_seg(t_start, t_start + dt_total, (q_dep - q_arr) / dt_total)

    bps = chg.bps_kwh
    cur_t = t_start
    total = 0.0
    for k, r in enumerate(chg.rates_kw):
        lo_q = max(q_arr, bps[k])
        hi_q = min(q_dep, bps[k + 1])
        if hi_q > lo_q + 1e-9:
            seg_dt = (hi_q - lo_q) / r
            total += integrate_seg(cur_t, cur_t + seg_dt, r)
            cur_t += seg_dt
    return total


def degradation_cost(q_arr: float, q_dep: float, inst: EVRPInstance) -> float:
    """Convex high-SoC tapering battery cycle-wear cost (USD)."""
    de = q_dep - q_arr
    if de <= 1e-9 or inst.costs.c_deg_usd_kwh <= 0.0:
        return 0.0
    soc_avg = 0.5 * (q_arr + q_dep) / inst.charging.b_cap_kwh
    stress = 1.0 + inst.costs.kappa_soc * max(0.0, soc_avg - 0.5)
    return inst.costs.c_deg_usd_kwh * de * stress


def optimal_tou_charge_start(
    t_arr: float,
    max_latest: float,
    q_arr: float,
    q_dep: float,
    chg: ChargingSpec,
    linear_mode: bool = False,
) -> tuple[float, float]:
    """Return (best_plug_in_time, min_elec_cost) allowing free waiting until off-peak."""
    dt_chg = cccv_duration(q_arr, q_dep, chg, linear_mode)
    best_t = t_arr
    best_c = tou_electricity_cost(t_arr, q_arr, q_dep, chg, linear_mode)
    if not chg.allow_tou_wait:
        return best_t, best_c
    max_start = max_latest - dt_chg
    for bp in chg.tou_breaks_h[1:]:
        if bp > t_arr + 1e-9 and bp <= max_start + 1e-9:
            c = tou_electricity_cost(bp, q_arr, q_dep, chg, linear_mode)
            if c < best_c - 1e-9:
                best_c = c
                best_t = bp
    return best_t, best_c


def evaluate_route_deterministic(
    inst: EVRPInstance,
    route: list[int],
    charge_targets: list[float],
    linear_mode: bool = False,
    ttime_override: np.ndarray | None = None,
    energy_override: np.ndarray | None = None,
) -> tuple[bool, float]:
    """Check strict route feasibility and return (feasible, cost_usd)."""
    ttime = inst.base_ttime_h if ttime_override is None else ttime_override
    energy = inst.base_energy_kwh if energy_override is None else energy_override
    chg = inst.charging
    costs = inst.costs
    t = float(inst.earliest_h[0])
    q = float(chg.b_cap_kwh)
    w = 0.0
    total = costs.fixed_vehicle_usd

    for idx in range(len(route) - 1):
        u = route[idx]
        v = route[idx + 1]
        e_uv = float(energy[u, v])
        if q - e_uv < chg.b_min_kwh - 1e-8:
            return False, float("inf")
        t_uv = float(ttime[u, v])
        arr = t + t_uv
        if arr > float(inst.latest_h[v]) + 1e-8:
            return False, float("inf")
        start = max(arr, float(inst.earliest_h[v]))
        q -= e_uv
        total += costs.c_dist_usd_km * float(inst.dist_km[u, v]) + costs.c_drv_usd_h * t_uv
        if 1 <= v <= inst.n_cust:
            w += float(inst.demand_kg[v])
            if w > inst.capacity_kg + 1e-8:
                return False, float("inf")
            total += costs.c_drv_usd_h * float(inst.service_h[v])
            t = start + float(inst.service_h[v])
        elif inst.n_cust < v < inst.sink:
            q_dep = float(charge_targets[idx + 1])
            if q_dep > q + 1e-8:
                dt_chg = cccv_duration(q, q_dep, chg, linear_mode)
                if start + dt_chg > float(inst.latest_h[v]) + 1e-8:
                    return False, float("inf")
                if start + dt_chg + float(ttime[v, inst.sink]) > float(inst.latest_h[inst.sink]) + 1e-8:
                    return False, float("inf")
                max_lat = min(float(inst.latest_h[v]), float(inst.latest_h[inst.sink]) - float(ttime[v, inst.sink]))
                best_ts, elec_c = optimal_tou_charge_start(start, max_lat, q, q_dep, chg, linear_mode)
                total += elec_c + costs.c_drv_usd_h * dt_chg + degradation_cost(q, q_dep, inst)
                t = best_ts + dt_chg
                q = q_dep
            else:
                t = start
        else:
            t = start
    return True, total


def simulate_routes_mc(
    inst: EVRPInstance,
    routes: list[list[int]],
    charge_targets: list[list[float]],
    n_scenarios: int = 1000,
    seed: int = 2026,
    sigma_scale: float = 1.0,
    ambient_temp_mult: float | None = None,
    use_cpp: bool = True,
) -> dict:
    """Evaluate routes under correlated stochastic congestion & real nonlinear CC-CV physics."""
    temp_mult = inst.ambient_temp_mult if ambient_temp_mult is None else ambient_temp_mult
    if use_cpp and CPP_AVAILABLE:
        return _espprc_core.simulate_routes_mc(
            inst.n_cust,
            inst.n_stat,
            routes,
            charge_targets,
            np.ascontiguousarray(inst.dist_km, dtype=np.float64),
            np.ascontiguousarray(inst.base_ttime_h, dtype=np.float64),
            np.ascontiguousarray(inst.base_energy_kwh, dtype=np.float64),
            np.ascontiguousarray(inst.grade_delta_m, dtype=np.float64),
            np.ascontiguousarray(inst.demand_kg, dtype=np.float64),
            np.ascontiguousarray(inst.service_h, dtype=np.float64),
            np.ascontiguousarray(inst.earliest_h, dtype=np.float64),
            np.ascontiguousarray(inst.latest_h, dtype=np.float64),
            np.ascontiguousarray(inst.congestion_std, dtype=np.float64),
            float(inst.charging.b_cap_kwh),
            float(inst.charging.b_min_kwh),
            float(inst.costs.fixed_vehicle_usd),
            float(inst.costs.c_dist_usd_km),
            float(inst.costs.c_drv_usd_h),
            float(inst.costs.c_overtime_usd_h),
            float(inst.costs.shift_limit_h),
            float(inst.costs.c_deg_usd_kwh),
            float(inst.costs.kappa_soc),
            float(inst.costs.c_late_usd_h),
            float(inst.costs.c_tow_penalty_usd),
            float(inst.costs.c_reserve_breach_usd),
            float(inst.load_energy_coef),
            float(inst.grade_energy_coef),
            float(temp_mult),
            float(inst.common_shock_corr),
            float(sigma_scale),
            float(inst.capacity_kg),
            list(inst.charging.bps_kwh),
            list(inst.charging.rates_kw),
            list(inst.charging.tou_breaks_h),
            list(inst.charging.tou_prices_usd_kwh),
            bool(inst.charging.allow_tou_wait),
            int(n_scenarios),
            int(seed),
        )

    # Pure-Python fallback / parity reference.
    rng = np.random.default_rng(seed)
    chg = inst.charging
    costs = inst.costs
    scen_costs = np.zeros(n_scenarios, dtype=np.float64)
    total_visits = 0
    late_visits = 0
    tow_events = 0
    res_breaches = 0
    sum_late_h = 0.0
    sum_energy = 0.0
    sum_chg = 0.0
    sum_deg = 0.0
    sum_ov = 0.0
    sum_late_c = 0.0
    sum_tow_c = 0.0
    rho_s = np.sqrt(np.clip(inst.common_shock_corr, 0.0, 1.0))
    rho_i = np.sqrt(max(0.0, 1.0 - inst.common_shock_corr))

    for sc in range(n_scenarios):
        cz = rng.normal()
        tot = 0.0
        sc_tow = False
        sc_res = False
        for r, ct in zip(routes, charge_targets):
            payload = sum(float(inst.demand_kg[n]) for n in r if 1 <= n <= inst.n_cust)
            t = float(inst.earliest_h[0])
            q = float(chg.b_cap_kwh)
            rc = costs.fixed_vehicle_usd
            for idx in range(len(r) - 1):
                u, v = r[idx], r[idx + 1]
                sig = float(inst.congestion_std[u, v]) * sigma_scale
                z = rho_s * cz + rho_i * rng.normal()
                log_m = float(np.exp(sig * z - 0.5 * sig * sig))
                real_t = float(inst.base_ttime_h[u, v]) * log_m
                lf = payload / inst.capacity_kg if inst.capacity_kg > 0 else 0.5
                real_e = (
                    float(inst.base_energy_kwh[u, v])
                    * temp_mult
                    * (1.0 + inst.load_energy_coef * (lf - 0.5))
                    * (1.0 + 0.12 * max(0.0, log_m - 1.0))
                    + inst.grade_energy_coef * (0.6 + 0.4 * lf) * float(inst.grade_delta_m[u, v])
                )
                real_e = max(0.05 * float(inst.base_energy_kwh[u, v]), real_e)
                arr = t + real_t
                q -= real_e
                sum_energy += real_e
                if q < 0.0:
                    sc_tow = True
                    rc += costs.c_tow_penalty_usd
                    sum_tow_c += costs.c_tow_penalty_usd
                    q = 0.25 * chg.b_cap_kwh
                elif q < chg.b_min_kwh:
                    sc_res = True
                    rc += costs.c_reserve_breach_usd
                rc += costs.c_dist_usd_km * float(inst.dist_km[u, v]) + costs.c_drv_usd_h * real_t
                start = max(arr, float(inst.earliest_h[v]))
                if 1 <= v <= inst.n_cust:
                    total_visits += 1
                    if arr > float(inst.latest_h[v]) + 1e-6:
                        lh = arr - float(inst.latest_h[v])
                        late_visits += 1
                        sum_late_h += lh
                        lc = costs.c_late_usd_h * lh
                        rc += lc
                        sum_late_c += lc
                    rc += costs.c_drv_usd_h * float(inst.service_h[v])
                    t = start + float(inst.service_h[v])
                    payload = max(0.0, payload - float(inst.demand_kg[v]))
                elif inst.n_cust < v < inst.sink:
                    q_dep = float(ct[idx + 1])
                    if q_dep > q + 1e-9:
                        dt_chg = cccv_duration(q, q_dep, chg, False)
                        max_lat = min(float(inst.latest_h[v]), float(inst.latest_h[inst.sink]) - float(inst.base_ttime_h[v, inst.sink]))
                        best_ts, elec_c = optimal_tou_charge_start(start, max_lat, q, q_dep, chg, False)
                        deg_c = degradation_cost(q, q_dep, inst)
                        rc += elec_c + costs.c_drv_usd_h * dt_chg + deg_c
                        sum_chg += elec_c
                        sum_deg += deg_c
                        t = best_ts + dt_chg
                        q = q_dep
                    else:
                        t = start
                else:
                    if arr > costs.shift_limit_h:
                        ov = (arr - costs.shift_limit_h) * costs.c_overtime_usd_h
                        rc += ov
                        sum_ov += ov
                    t = start
            tot += rc
        scen_costs[sc] = tot
        if sc_tow:
            tow_events += 1
        if sc_res:
            res_breaches += 1

    return {
        "scenario_costs": scen_costs,
        "late_visit_rate": late_visits / total_visits if total_visits > 0 else 0.0,
        "mean_late_h_per_scenario": sum_late_h / n_scenarios,
        "tow_scenario_rate": tow_events / n_scenarios,
        "reserve_breach_rate": res_breaches / n_scenarios,
        "mean_energy_kwh": sum_energy / n_scenarios,
        "mean_elec_cost": sum_chg / n_scenarios,
        "mean_deg_cost": sum_deg / n_scenarios,
        "mean_overtime_cost": sum_ov / n_scenarios,
        "mean_late_cost": sum_late_c / n_scenarios,
        "mean_tow_cost": sum_tow_c / n_scenarios,
    }
