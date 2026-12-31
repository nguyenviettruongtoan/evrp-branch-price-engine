"""Experiment 3: Multi-topology (C/R/RC) x multi-size x multi-seed benchmark (6 methods, 1,000 OOS MC replays)."""

from __future__ import annotations

import json
from pathlib import Path
import time
import numpy as np
import pandas as pd

from evrp_bpc.alns import solve_alns, solve_nearest_neighbor
from evrp_bpc.conformal import calibrate_conformal_buffers
from evrp_bpc.instance import generate_evrp_instance
from evrp_bpc.master import solve_branch_and_price
from evrp_bpc.physics import simulate_routes_mc
from evrp_bpc.stats import bootstrap_mean_ci, cvar95, holm_bonferroni, paired_wilcoxon_p


REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"


def _summarize_mc(mc: dict) -> dict:
    sc = np.asarray(mc["scenario_costs"], dtype=np.float64)
    return {
        "oot_mean_cost": float(np.mean(sc)),
        "oot_std_cost": float(np.std(sc)),
        "oot_cvar95": cvar95(sc, 0.95),
        "oot_elec_cost": float(mc["mean_elec_cost"]),
        "oot_deg_cost": float(mc["mean_deg_cost"]),
        "oot_overtime_cost": float(mc["mean_overtime_cost"]),
        "oot_late_cost": float(mc["mean_late_cost"]),
        "oot_tow_cost": float(mc["mean_tow_cost"]),
        "late_visit_rate": float(mc["late_visit_rate"]),
        "mean_late_h": float(mc["mean_late_h_per_scenario"]),
        "tow_scenario_rate": float(mc["tow_scenario_rate"]),
        "reserve_breach_rate": float(mc["reserve_breach_rate"]),
        "mean_energy_kwh": float(mc["mean_energy_kwh"]),
    }


def _build_route_replay_payload(inst, routes: list[list[int]], cts: list[list[float]]) -> list[dict]:
    """Build deterministic physical timeline (coords, arrival time, SoC) for dashboard & Figure 2."""
    from evrp_bpc.physics import cccv_duration, optimal_tou_charge_start

    out = []
    chg = inst.charging
    for r_id, (r, ct) in enumerate(zip(routes, cts)):
        t = float(inst.earliest_h[0])
        q = float(chg.b_cap_kwh)
        stops = [{
            "node": int(r[0]),
            "kind": "depot_start",
            "x": float(inst.coords_km[r[0], 0]),
            "y": float(inst.coords_km[r[0], 1]),
            "arr_h": t,
            "dep_h": t,
            "soc_arr_pct": 100.0 * q / chg.b_cap_kwh,
            "soc_dep_pct": 100.0 * q / chg.b_cap_kwh,
        }]
        for idx in range(len(r) - 1):
            u, v = r[idx], r[idx + 1]
            arr = t + float(inst.base_ttime_h[u, v])
            q_arr = q - float(inst.base_energy_kwh[u, v])
            start = max(arr, float(inst.earliest_h[v]))
            if 1 <= v <= inst.n_cust:
                dep = start + float(inst.service_h[v])
                q_dep = q_arr
                kind = "customer"
            elif inst.n_cust < v < inst.sink:
                q_dep = max(q_arr, float(ct[idx + 1]))
                dt_chg = cccv_duration(q_arr, q_dep, chg, linear_mode=False)
                max_lat = min(float(inst.latest_h[v]), float(inst.latest_h[inst.sink]) - float(inst.base_ttime_h[v, inst.sink]))
                best_ts, _ = optimal_tou_charge_start(start, max_lat, q_arr, q_dep, chg, linear_mode=False)
                dep = best_ts + dt_chg
                kind = "station"
            else:
                dep = start
                q_dep = q_arr
                kind = "depot_end"
            stops.append({
                "node": int(v),
                "kind": kind,
                "x": float(inst.coords_km[v, 0]),
                "y": float(inst.coords_km[v, 1]),
                "arr_h": float(arr),
                "dep_h": float(dep),
                "soc_arr_pct": float(100.0 * q_arr / chg.b_cap_kwh),
                "soc_dep_pct": float(100.0 * q_dep / chg.b_cap_kwh),
            })
            t, q = dep, q_dep
        out.append({"route_id": r_id + 1, "stops": stops})
    return out


def run_main_benchmark(
    sizes: tuple[int, ...] = (12, 16),
    topologies: tuple[str, ...] = ("C", "R", "RC"),
    seeds: tuple[int, ...] = (101, 202, 303, 404, 505),
    n_mc: int = 1000,
) -> dict:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    rep_saved = False

    for nc in sizes:
        bcap = 46.0 if nc <= 12 else 48.0
        for topo in topologies:
            for seed in seeds:
                t_inst = time.perf_counter()
                inst = generate_evrp_instance(
                    n_cust=nc,
                    n_stat=3,
                    topology=topo,
                    seed=seed,
                    area_km=56.0,
                    b_cap_kwh=bcap,
                    horizon_h=9.5,
                )
                cal = calibrate_conformal_buffers(
                    inst,
                    alpha_time=0.12,
                    alpha_energy=0.10,
                    n_train_days=120,
                    n_cal_days=60,
                    history_seed=9001,
                )
                mc_seed = seed * 1009 + nc

                # 1. NN-Linear
                nn_res = solve_nearest_neighbor(inst, linear_mode=True)
                # 2. ALNS-Linear (deterministic, naive linear charging)
                alns_lin = solve_alns(inst, linear_mode=True, n_iters=160, seed=seed)
                # 3. ALNS-NL-Conformal (tough metaheuristic baseline w/ CC-CV + conformal buffers)
                alns_nl_conf = solve_alns(
                    inst,
                    linear_mode=False,
                    ttime_override=cal.ttime_buffered,
                    energy_override=cal.energy_buffered,
                    n_iters=160,
                    seed=seed,
                )
                # 4. BnP-Linear-Det (isolates CC-CV vs linear charging mis-specification)
                bnp_lin = solve_branch_and_price(
                    inst,
                    linear_mode=True,
                    ng_size=6,
                    wentges_alpha=0.6,
                    bidirectional=True,
                    use_feillet=True,
                    max_nodes=40,
                    max_cg_iter_root=120,
                    max_cg_iter_node=45,
                    max_labels=60000,
                    time_limit_s=12.0,
                )
                # 5. BnP-CCCV-Det (exact B&P with real CC-CV + ToU + degradation, zero risk buffer)
                bnp_det = solve_branch_and_price(
                    inst,
                    linear_mode=False,
                    ng_size=6,
                    wentges_alpha=0.6,
                    bidirectional=True,
                    use_feillet=True,
                    max_nodes=40,
                    max_cg_iter_root=120,
                    max_cg_iter_node=45,
                    max_labels=60000,
                    time_limit_s=12.0,
                )
                # 6. BnP-CCCV-Conformal (Proposed flagship: B&P + CC-CV + causal split-conformal buffers)
                bnp_conf = solve_branch_and_price(
                    inst,
                    linear_mode=False,
                    ng_size=6,
                    wentges_alpha=0.6,
                    bidirectional=True,
                    use_feillet=True,
                    max_nodes=40,
                    max_cg_iter_root=120,
                    max_cg_iter_node=45,
                    max_labels=60000,
                    time_limit_s=12.0,
                    ttime_override=cal.ttime_buffered,
                    energy_override=cal.energy_buffered,
                )

                methods = [
                    ("NN-Linear", nn_res["routes"], nn_res["charge_targets"], nn_res["obj"], float("nan"), nn_res["wall_time_s"], "heuristic"),
                    ("ALNS-Linear", alns_lin["routes"], alns_lin["charge_targets"], alns_lin["obj"], float("nan"), alns_lin["wall_time_s"], "heuristic"),
                    ("ALNS-NL-Conformal", alns_nl_conf["routes"], alns_nl_conf["charge_targets"], alns_nl_conf["obj"], float("nan"), alns_nl_conf["wall_time_s"], "heuristic"),
                    ("BnP-Linear-Det", bnp_lin.routes, bnp_lin.charge_targets, bnp_lin.obj_ub, bnp_lin.gap_pct, bnp_lin.wall_time_s, bnp_lin.status),
                    ("BnP-CCCV-Det", bnp_det.routes, bnp_det.charge_targets, bnp_det.obj_ub, bnp_det.gap_pct, bnp_det.wall_time_s, bnp_det.status),
                    ("BnP-CCCV-Conformal", bnp_conf.routes, bnp_conf.charge_targets, bnp_conf.obj_ub, bnp_conf.gap_pct, bnp_conf.wall_time_s, bnp_conf.status),
                ]

                for m_name, routes, cts, plan_obj, gap_pct, solve_s, status in methods:
                    if not routes:
                        continue
                    mc = simulate_routes_mc(inst, routes, cts, n_scenarios=n_mc, seed=mc_seed, use_cpp=True)
                    sm = _summarize_mc(mc)
                    n_chg = sum(sum(1 for x in r if inst.n_cust < x < inst.sink) for r in routes)
                    rows.append({
                        "instance": inst.name,
                        "topology": topo,
                        "n_cust": nc,
                        "seed": seed,
                        "method": m_name,
                        "status": status,
                        "plan_obj": float(plan_obj),
                        "opt_gap_pct": float(gap_pct),
                        "n_vehicles": int(len(routes)),
                        "n_charge_stops": int(n_chg),
                        "solve_time_s": float(solve_s),
                        "conformal_q_t": float(cal.q_hat_time),
                        "conformal_q_e": float(cal.q_hat_energy),
                        **sm,
                    })

                if not rep_saved and topo == "RC" and nc == sizes[-1] and seed == seeds[0] and bnp_conf.routes:
                    rep_payload = {
                        "instance": inst.name,
                        "topology": topo,
                        "n_cust": nc,
                        "b_cap_kwh": inst.charging.b_cap_kwh,
                        "b_min_kwh": inst.charging.b_min_kwh,
                        "tou_breaks_h": list(inst.charging.tou_breaks_h),
                        "tou_prices": list(inst.charging.tou_prices_usd_kwh),
                        "bps_frac": list(inst.charging.bps_frac),
                        "rates_kw": list(inst.charging.rates_kw),
                        "coords_cust": [[float(inst.coords_km[i, 0]), float(inst.coords_km[i, 1])] for i in range(1, nc + 1)],
                        "coords_stat": [[float(inst.coords_km[i, 0]), float(inst.coords_km[i, 1])] for i in range(nc + 1, inst.sink)],
                        "depot": [float(inst.coords_km[0, 0]), float(inst.coords_km[0, 1])],
                        "methods": {
                            "BnP-CCCV-Det": _build_route_replay_payload(inst, bnp_det.routes, bnp_det.charge_targets),
                            "BnP-CCCV-Conformal": _build_route_replay_payload(inst, bnp_conf.routes, bnp_conf.charge_targets),
                            "ALNS-Linear": _build_route_replay_payload(inst, alns_lin["routes"], alns_lin["charge_targets"]),
                        },
                    }
                    (REPORTS_DIR / "representative_replay.json").write_text(json.dumps(rep_payload, indent=2), encoding="utf-8")
                    rep_saved = True

                print(f"  done {inst.name} in {time.perf_counter() - t_inst:.2f}s (BnP-Conf obj={bnp_conf.obj_ub:.1f}, chg={bnp_conf.n_charge_stops})")

    df = pd.DataFrame(rows)
    df.to_csv(REPORTS_DIR / "main_benchmark_episodes.csv", index=False)

    # Aggregate statistics with bootstrap 95% CIs + paired Wilcoxon & Holm-Bonferroni.
    method_order = ["NN-Linear", "ALNS-Linear", "ALNS-NL-Conformal", "BnP-Linear-Det", "BnP-CCCV-Det", "BnP-CCCV-Conformal"]
    by_method = {}
    for m in method_order:
        sub = df[df["method"] == m]
        mean_c, lo_c, hi_c = bootstrap_mean_ci(sub["oot_mean_cost"].to_numpy(), seed=42)
        mean_cv, lo_cv, hi_cv = bootstrap_mean_ci(sub["oot_cvar95"].to_numpy(), seed=43)
        by_method[m] = {
            "n_instances": int(len(sub)),
            "oot_mean_cost": mean_c,
            "oot_mean_cost_ci95": [lo_c, hi_c],
            "oot_cvar95": mean_cv,
            "oot_cvar95_ci95": [lo_cv, hi_cv],
            "plan_obj_mean": float(sub["plan_obj"].mean()),
            "oot_late_cost_mean": float(sub["oot_late_cost"].mean()),
            "oot_tow_cost_mean": float(sub["oot_tow_cost"].mean()),
            "oot_elec_cost_mean": float(sub["oot_elec_cost"].mean()),
            "oot_deg_cost_mean": float(sub["oot_deg_cost"].mean()),
            "oot_overtime_cost_mean": float(sub["oot_overtime_cost"].mean()),
            "late_visit_rate": float(sub["late_visit_rate"].mean()),
            "tow_scenario_rate": float(sub["tow_scenario_rate"].mean()),
            "reserve_breach_rate": float(sub["reserve_breach_rate"].mean()),
            "mean_vehicles": float(sub["n_vehicles"].mean()),
            "mean_charge_stops": float(sub["n_charge_stops"].mean()),
            "mean_gap_pct": float(sub["opt_gap_pct"].mean()) if sub["opt_gap_pct"].notna().any() else None,
            "mean_solve_time_s": float(sub["solve_time_s"].mean()),
            "pct_optimal": float((sub["status"] == "optimal").mean() * 100.0),
        }

    # Paired comparisons vs proposed BnP-CCCV-Conformal.
    piv_cost = df.pivot(index="instance", columns="method", values="oot_mean_cost").dropna()
    piv_cvar = df.pivot(index="instance", columns="method", values="oot_cvar95").dropna()
    comparisons = []
    raw_ps = []
    for base in ["NN-Linear", "ALNS-Linear", "ALNS-NL-Conformal", "BnP-Linear-Det", "BnP-CCCV-Det"]:
        a = piv_cost["BnP-CCCV-Conformal"].to_numpy()
        b = piv_cost[base].to_numpy()
        diff = a - b  # negative => proposed cheaper
        md, lo, hi = bootstrap_mean_ci(diff, seed=100)
        p_val = paired_wilcoxon_p(a, b)
        raw_ps.append(p_val)
        win_rate = float(np.mean(diff < 0.0) * 100.0)
        cvar_diff = float(np.mean(piv_cvar["BnP-CCCV-Conformal"].to_numpy() - piv_cvar[base].to_numpy()))
        comparisons.append({
            "baseline": base,
            "delta_oot_cost_usd": md,
            "delta_ci95": [lo, hi],
            "pct_change": float(100.0 * md / max(float(np.mean(b)), 1.0)),
            "delta_cvar95_usd": cvar_diff,
            "win_rate_pct": win_rate,
            "wilcoxon_p": p_val,
        })
    adj_ps = holm_bonferroni(raw_ps)
    for rec, ap in zip(comparisons, adj_ps):
        rec["holm_p"] = ap

    summary = {
        "n_instances": int(piv_cost.shape[0]),
        "n_mc_per_episode": n_mc,
        "total_mc_evaluations": int(len(df) * n_mc),
        "by_method": by_method,
        "paired_vs_bnp_cccv_conformal": comparisons,
    }
    (REPORTS_DIR / "main_benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[exp_main_benchmark] done", piv_cost.shape[0], "instances")
    return summary


if __name__ == "__main__":
    run_main_benchmark()
