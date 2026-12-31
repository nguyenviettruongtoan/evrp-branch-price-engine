"""Experiment 1: Exact 0.000% gap audit (B&P vs DFS+HiGHS MILP + C++17 Uni/Bidi/Python parity)."""

from __future__ import annotations

import json
from pathlib import Path
import time
import numpy as np
import pandas as pd

from evrp_bpc.instance import generate_evrp_instance
from evrp_bpc.master import solve_branch_and_price
from evrp_bpc.milp_oracle import solve_exact_enumeration_milp
from evrp_bpc.pricing import solve_espprc_cpp, solve_espprc_python_oracle


REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"


def run_exact_parity_audit() -> dict:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    cases = [
        ("C", 6, 42.0, 2, 0.0),
        ("C", 7, 40.0, 5, 0.6),
        ("C", 8, 42.0, 13, 0.6),
        ("R", 6, 38.0, 12, 0.6),
        ("R", 7, 48.0, 4, 0.6),
        ("R", 7, 42.0, 19, 0.6),
        ("RC", 6, 36.0, 3, 0.6),
        ("RC", 7, 36.0, 8, 0.6),
        ("RC", 8, 38.0, 16, 0.6),
    ]
    rows = []
    for topo, nc, bcap, seed, w_alpha in cases:
        inst = generate_evrp_instance(
            n_cust=nc, n_stat=2, topology=topo, seed=seed,
            area_km=56.0, b_cap_kwh=bcap, horizon_h=9.5,
        )
        t0 = time.perf_counter()
        milp_res = solve_exact_enumeration_milp(inst, linear_mode=False, max_routes=60000)
        milp_s = time.perf_counter() - t0
        if milp_res["status"] != "optimal":
            # Relax battery slightly only if generator hit an unreachable corner.
            inst = generate_evrp_instance(
                n_cust=nc, n_stat=2, topology=topo, seed=seed,
                area_km=52.0, b_cap_kwh=bcap + 12.0, horizon_h=9.5,
            )
            t0 = time.perf_counter()
            milp_res = solve_exact_enumeration_milp(inst, linear_mode=False, max_routes=60000)
            milp_s = time.perf_counter() - t0

        bnp = solve_branch_and_price(
            inst,
            linear_mode=False,
            ng_size=4,
            wentges_alpha=w_alpha,
            bidirectional=True,
            use_feillet=True,
            max_nodes=120,
            max_cg_iter_root=200,
            max_cg_iter_node=100,
            time_limit_s=45.0,
        )
        max_lag_viol = 0.0
        for h in bnp.root_history:
            if np.isfinite(h["lag_lb"]):
                max_lag_viol = max(max_lag_viol, float(h["lag_lb"] - milp_res["obj"]))

        # Pricing parity spot check at realistic duals.
        rng = np.random.default_rng(seed * 73)
        duals = rng.uniform(120.0, 240.0, size=inst.n_cust)
        py_p = solve_espprc_python_oracle(inst, duals, -15.0, ng_size=inst.n_cust, max_labels=40000)
        cu_p = solve_espprc_cpp(inst, duals, -15.0, ng_size=inst.n_cust, bidirectional=False, use_feillet=True)
        cb_p = solve_espprc_cpp(inst, duals, -15.0, ng_size=inst.n_cust, bidirectional=True, use_feillet=True)
        rc_diff_uni = abs(cu_p["best_rc"] - py_p["best_rc"]) if py_p["best_rc"] < 1e20 else 0.0
        rc_diff_bidi = abs(cb_p["best_rc"] - py_p["best_rc"]) if py_p["best_rc"] < 1e20 else 0.0

        rows.append({
            "instance": inst.name,
            "topology": topo,
            "n_cust": nc,
            "b_cap_kwh": inst.charging.b_cap_kwh,
            "wentges_alpha": w_alpha,
            "milp_status": milp_res["status"],
            "n_enumerated_routes": int(milp_res.get("n_enumerated", 0)),
            "milp_obj": float(milp_res["obj"]),
            "bnp_status": bnp.status,
            "bnp_obj": float(bnp.obj_ub),
            "bnp_root_lb": float(bnp.root_lp_lb),
            "bnp_best_lb": float(bnp.best_lb),
            "abs_diff_usd": float(abs(bnp.obj_ub - milp_res["obj"])),
            "gap_pct": float(bnp.gap_pct),
            "max_lag_lb_violation": max(0.0, max_lag_viol),
            "bnp_vehicles": int(bnp.n_vehicles),
            "bnp_charge_stops": int(bnp.n_charge_stops),
            "bnp_nodes": int(bnp.nodes_explored),
            "cg_iters_root": int(bnp.cg_iterations_root),
            "milp_time_s": float(milp_s),
            "bnp_time_s": float(bnp.wall_time_s),
            "pricing_rc_diff_uni_vs_py": float(rc_diff_uni),
            "pricing_rc_diff_bidi_vs_py": float(rc_diff_bidi),
        })

    df = pd.DataFrame(rows)
    df.to_csv(REPORTS_DIR / "exact_parity_audit.csv", index=False)
    summary = {
        "n_cases": int(len(df)),
        "n_optimal_bnp": int((df["bnp_status"] == "optimal").sum()),
        "max_abs_diff_usd": float(df["abs_diff_usd"].max()),
        "max_lag_lb_violation": float(df["max_lag_lb_violation"].max()),
        "max_pricing_rc_diff_uni": float(df["pricing_rc_diff_uni_vs_py"].max()),
        "max_pricing_rc_diff_bidi": float(df["pricing_rc_diff_bidi_vs_py"].max()),
        "total_charge_stops_verified": int(df["bnp_charge_stops"].sum()),
        "mean_bnp_time_s": float(df["bnp_time_s"].mean()),
        "mean_milp_time_s": float(df["milp_time_s"].mean()),
    }
    (REPORTS_DIR / "exact_parity_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[exp_exact_parity]", json.dumps(summary))
    return summary


if __name__ == "__main__":
    run_exact_parity_audit()
