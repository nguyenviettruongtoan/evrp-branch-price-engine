"""Experiment 4: Ablations (ng-route, Wentges stabilization, Linear vs CC-CV) & Stress-Tests."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

from evrp_bpc.alns import solve_alns
from evrp_bpc.conformal import calibrate_conformal_buffers
from evrp_bpc.instance import generate_evrp_instance
from evrp_bpc.master import solve_branch_and_price
from evrp_bpc.physics import simulate_routes_mc
from evrp_bpc.stats import bootstrap_mean_ci, cvar95, paired_wilcoxon_p


REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"


def run_ablations_and_stress() -> dict:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. ng-Route neighborhood size ablation across C/R/RC N=14.
    ng_rows = []
    for topo in ["C", "R", "RC"]:
        inst = generate_evrp_instance(
            n_cust=14, n_stat=3, topology=topo, seed=307, area_km=56.0, b_cap_kwh=46.0, horizon_h=9.5
        )
        for k in [0, 3, 5, 8, 14]:
            res = solve_branch_and_price(
                inst,
                linear_mode=False,
                ng_size=k,
                wentges_alpha=0.6,
                bidirectional=True,
                use_feillet=True,
                root_only=True,
                max_cg_iter_root=120,
                max_labels=80000,
                time_limit_s=15.0,
            )
            ng_rows.append({
                "instance": inst.name,
                "topology": topo,
                "ng_size": k,
                "ng_label": "Exact" if k >= inst.n_cust else f"ng-{k}",
                "root_lp_lb": float(res.root_lp_lb),
                "obj_ub": float(res.obj_ub),
                "cg_iters": int(res.cg_iterations_root),
                "n_cols": int(res.n_columns_total),
                "pricing_time_s": float(res.pricing_time_s),
                "wall_time_s": float(res.wall_time_s),
            })
    df_ng = pd.DataFrame(ng_rows)
    df_ng.to_csv(REPORTS_DIR / "ablation_ng_route.csv", index=False)

    # 2. Wentges dual stabilization ablation & CG convergence trace (for Figure 3).
    stab_rows = []
    trace_rows = []
    inst_stab = generate_evrp_instance(
        n_cust=16, n_stat=3, topology="RC", seed=409, area_km=56.0, b_cap_kwh=48.0, horizon_h=9.5
    )
    for alpha in [0.0, 0.35, 0.60, 0.80]:
        res = solve_branch_and_price(
            inst_stab,
            linear_mode=False,
            ng_size=6,
            wentges_alpha=alpha,
            bidirectional=True,
            use_feillet=True,
            root_only=True,
            max_cg_iter_root=140,
            max_labels=80000,
            time_limit_s=15.0,
        )
        stab_rows.append({
            "instance": inst_stab.name,
            "wentges_alpha": alpha,
            "cg_iters": int(res.cg_iterations_root),
            "root_lp_lb": float(res.root_lp_lb),
            "n_cols": int(res.n_columns_total),
            "pricing_time_s": float(res.pricing_time_s),
            "wall_time_s": float(res.wall_time_s),
        })
        for h in res.root_history:
            trace_rows.append({
                "wentges_alpha": alpha,
                **h,
            })
    df_stab = pd.DataFrame(stab_rows)
    df_stab.to_csv(REPORTS_DIR / "ablation_wentges.csv", index=False)
    df_trace = pd.DataFrame(trace_rows)
    df_trace.to_csv(REPORTS_DIR / "cg_convergence_trace.csv", index=False)

    # 3. Congestion variance stress-test: sigma_scale in [0.0, 0.5, 1.0, 1.5, 2.0].
    # Explicitly probes where conformal buffers help vs over-pay in calm regimes!
    stress_rows = []
    stress_seeds = [111, 222, 333, 444]
    for sig_s in [0.0, 0.5, 1.0, 1.5, 2.0]:
        for seed in stress_seeds:
            inst = generate_evrp_instance(
                n_cust=14, n_stat=3, topology="RC", seed=seed, area_km=56.0, b_cap_kwh=47.0, horizon_h=9.5
            )
            bnp_det = solve_branch_and_price(
                inst, linear_mode=False, ng_size=6, wentges_alpha=0.6,
                max_nodes=20, max_cg_iter_root=100, max_cg_iter_node=35, time_limit_s=8.0,
            )
            cal_20 = calibrate_conformal_buffers(inst, alpha_time=0.20, alpha_energy=0.15, sigma_scale=max(sig_s, 0.05), history_seed=8001)
            cal_10 = calibrate_conformal_buffers(inst, alpha_time=0.10, alpha_energy=0.08, sigma_scale=max(sig_s, 0.05), history_seed=8001)
            bnp_c20 = solve_branch_and_price(
                inst, linear_mode=False, ng_size=6, wentges_alpha=0.6,
                max_nodes=20, max_cg_iter_root=100, max_cg_iter_node=35, time_limit_s=8.0,
                ttime_override=cal_20.ttime_buffered, energy_override=cal_20.energy_buffered,
            )
            bnp_c10 = solve_branch_and_price(
                inst, linear_mode=False, ng_size=6, wentges_alpha=0.6,
                max_nodes=20, max_cg_iter_root=100, max_cg_iter_node=35, time_limit_s=8.0,
                ttime_override=cal_10.ttime_buffered, energy_override=cal_10.energy_buffered,
            )
            alns_c10 = solve_alns(
                inst, linear_mode=False, ttime_override=cal_10.ttime_buffered,
                energy_override=cal_10.energy_buffered, n_iters=110, seed=seed,
            )
            for label, r, ct in [
                ("BnP-CCCV-Det", bnp_det.routes, bnp_det.charge_targets),
                ("BnP-Conformal-a0.20", bnp_c20.routes, bnp_c20.charge_targets),
                ("BnP-Conformal-a0.10", bnp_c10.routes, bnp_c10.charge_targets),
                ("ALNS-Conformal-a0.10", alns_c10["routes"], alns_c10["charge_targets"]),
            ]:
                if not r:
                    continue
                mc = simulate_routes_mc(inst, r, ct, n_scenarios=800, seed=seed * 53 + int(sig_s * 10), sigma_scale=sig_s, use_cpp=True)
                sc = np.asarray(mc["scenario_costs"], dtype=np.float64)
                stress_rows.append({
                    "stress_type": "congestion",
                    "sigma_scale": sig_s,
                    "soh_frac": 1.0,
                    "temp_mult": 1.0,
                    "seed": seed,
                    "method": label,
                    "oot_mean_cost": float(np.mean(sc)),
                    "oot_cvar95": cvar95(sc, 0.95),
                    "late_visit_rate": float(mc["late_visit_rate"]),
                    "tow_scenario_rate": float(mc["tow_scenario_rate"]),
                    "n_vehicles": len(r),
                })

    # 4. Battery aging (SoH) + cold-weather HVAC energy stress-test.
    for soh, temp in [(1.00, 1.00), (0.88, 1.15), (0.78, 1.28)]:
        for seed in stress_seeds:
            base_inst = generate_evrp_instance(
                n_cust=14, n_stat=3, topology="RC", seed=seed, area_km=56.0, b_cap_kwh=49.0, horizon_h=9.5
            )
            # Planners unaware of aging/cold (naive) vs conformal recalibrated to cold/aged fleet.
            bnp_naive = solve_branch_and_price(
                base_inst, linear_mode=False, ng_size=6, wentges_alpha=0.6,
                max_nodes=20, max_cg_iter_root=100, max_cg_iter_node=35, time_limit_s=8.0,
            )
            real_inst = base_inst.with_battery_health(soh).with_overrides(ambient_temp_mult=temp)
            cal_adapt = calibrate_conformal_buffers(real_inst, alpha_time=0.12, alpha_energy=0.08, history_seed=8101, ambient_temp_mult=temp)
            bnp_adapt = solve_branch_and_price(
                real_inst, linear_mode=False, ng_size=6, wentges_alpha=0.6,
                max_nodes=20, max_cg_iter_root=100, max_cg_iter_node=35, time_limit_s=8.0,
                ttime_override=cal_adapt.ttime_buffered, energy_override=cal_adapt.energy_buffered,
            )
            for label, r, ct in [
                ("BnP-Unadapted-SoH1.0", bnp_naive.routes, bnp_naive.charge_targets),
                ("BnP-Conformal-Adapted", bnp_adapt.routes, bnp_adapt.charge_targets),
            ]:
                if not r:
                    continue
                mc = simulate_routes_mc(real_inst, r, ct, n_scenarios=800, seed=seed * 71 + int(soh * 100), ambient_temp_mult=temp, use_cpp=True)
                sc = np.asarray(mc["scenario_costs"], dtype=np.float64)
                stress_rows.append({
                    "stress_type": "battery_cold",
                    "sigma_scale": 1.0,
                    "soh_frac": soh,
                    "temp_mult": temp,
                    "seed": seed,
                    "method": label,
                    "oot_mean_cost": float(np.mean(sc)),
                    "oot_cvar95": cvar95(sc, 0.95),
                    "late_visit_rate": float(mc["late_visit_rate"]),
                    "tow_scenario_rate": float(mc["tow_scenario_rate"]),
                    "n_vehicles": len(r),
                })

    df_stress = pd.DataFrame(stress_rows)
    df_stress.to_csv(REPORTS_DIR / "stress_test_matrix.csv", index=False)

    # Check calm-regime cost penalty of conformal vs deterministic (potential honest negative result!).
    calm = df_stress[(df_stress["stress_type"] == "congestion") & (df_stress["sigma_scale"] == 0.0)]
    calm_piv = calm.pivot(index="seed", columns="method", values="oot_mean_cost")
    calm_penalty = float((calm_piv["BnP-Conformal-a0.10"] - calm_piv["BnP-CCCV-Det"]).mean()) if len(calm_piv) else float("nan")

    high = df_stress[(df_stress["stress_type"] == "congestion") & (df_stress["sigma_scale"] == 2.0)]
    high_piv = high.pivot(index="seed", columns="method", values="oot_mean_cost")
    high_saving = float((high_piv["BnP-Conformal-a0.10"] - high_piv["BnP-CCCV-Det"]).mean()) if len(high_piv) else float("nan")

    summary = {
        "ng_route_ablation": df_ng.to_dict(orient="records"),
        "wentges_ablation": df_stab.to_dict(orient="records"),
        "calm_sigma0_conformal_delta_usd": calm_penalty,
        "high_sigma2_conformal_delta_usd": high_saving,
        "stress_rows": int(len(df_stress)),
    }
    (REPORTS_DIR / "ablation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[exp_ablations_stress] done", json.dumps({"calm_delta": calm_penalty, "high_delta": high_saving, "rows": len(df_stress)}))
    return summary


if __name__ == "__main__":
    run_ablations_and_stress()
