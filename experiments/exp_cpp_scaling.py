"""Experiment 2: C++17 pybind11 vs Python ESPPRC & Monte Carlo scaling benchmarks."""

from __future__ import annotations

import json
from pathlib import Path
import time
import numpy as np
import pandas as pd

from evrp_bpc.instance import generate_evrp_instance
from evrp_bpc.physics import simulate_routes_mc
from evrp_bpc.pricing import solve_espprc_cpp, solve_espprc_python_oracle


REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"


def run_cpp_scaling_benchmark() -> dict:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    rows = []

    # 1. ESPPRC pricing latency & label pruning across problem sizes.
    for nc, run_py in [(8, True), (10, True), (12, True), (16, False), (20, False), (26, False)]:
        for topo in ["C", "RC"]:
            inst = generate_evrp_instance(
                n_cust=nc, n_stat=3, topology=topo, seed=200 + nc,
                area_km=58.0, b_cap_kwh=48.0, horizon_h=9.5,
            )
            rng = np.random.default_rng(700 + nc)
            duals = rng.uniform(105.0, 190.0, size=nc)
            dual_fleet = -15.0

            def time_call(fn, reps: int = 3):
                best = float("inf")
                out = None
                for _ in range(reps):
                    t0 = time.perf_counter()
                    out = fn()
                    dt = (time.perf_counter() - t0) * 1000.0
                    best = min(best, dt)
                return best, out

            t_uni_nf, r_uni_nf = time_call(
                lambda: solve_espprc_cpp(inst, duals, dual_fleet, ng_size=6, bidirectional=False, use_feillet=False, max_labels=100000),
                reps=2,
            )
            t_uni_f, r_uni_f = time_call(
                lambda: solve_espprc_cpp(inst, duals, dual_fleet, ng_size=6, bidirectional=False, use_feillet=True, max_labels=100000),
                reps=2,
            )
            t_bidi, r_bidi = time_call(
                lambda: solve_espprc_cpp(inst, duals, dual_fleet, ng_size=6, bidirectional=True, use_feillet=True, max_labels=100000),
                reps=2,
            )
            if run_py:
                t_py, r_py = time_call(
                    lambda: solve_espprc_python_oracle(inst, duals, dual_fleet, ng_size=6, max_labels=12000),
                    reps=1,
                )
                py_ok = bool(r_py["exact_terminated"])
                speedup_vs_py = t_py / max(t_uni_f, 1e-4)
                speedup_bidi_vs_py = t_py / max(t_bidi, 1e-4)
            else:
                t_py = float("nan")
                py_ok = False
                speedup_vs_py = float("nan")
                speedup_bidi_vs_py = float("nan")

            rows.append({
                "instance": inst.name,
                "topology": topo,
                "n_cust": nc,
                "py_ms": t_py,
                "py_exact": py_ok,
                "cpp_uni_nofeillet_ms": t_uni_nf,
                "cpp_uni_feillet_ms": t_uni_f,
                "cpp_bidi_ms": t_bidi,
                "cpp_bidi_fallback": bool(r_bidi["used_fallback_uni"]),
                "labels_gen_uni_nof": int(r_uni_nf["labels_generated"]),
                "labels_gen_uni_f": int(r_uni_f["labels_generated"]),
                "labels_gen_bidi": int(r_bidi["labels_generated"]),
                "labels_dom_uni_f": int(r_uni_f["labels_dominated"]),
                "speedup_cpp_uni_vs_py": speedup_vs_py,
                "speedup_cpp_bidi_vs_py": speedup_bidi_vs_py,
                "speedup_feillet_vs_nof": t_uni_nf / max(t_uni_f, 1e-4),
                "speedup_bidi_vs_uni": t_uni_f / max(t_bidi, 1e-4),
                "best_rc_uni": float(r_uni_f["best_rc"]),
                "best_rc_bidi": float(r_bidi["best_rc"]),
            })

    df = pd.DataFrame(rows)
    df.to_csv(REPORTS_DIR / "cpp_scaling_benchmark.csv", index=False)

    # 2. Monte Carlo 5,000-scenario stochastic replay throughput benchmark.
    mc_inst = generate_evrp_instance(n_cust=18, n_stat=3, topology="RC", seed=501, area_km=58.0, b_cap_kwh=52.0)
    routes = [[0, 1, 2, 3, 4, 19, 5, 6, mc_inst.sink], [0, 7, 8, 9, 10, 11, 12, mc_inst.sink], [0, 13, 14, 15, 16, 17, 18, mc_inst.sink]]
    cts = [[-1.0, -1.0, -1.0, -1.0, -1.0, 46.0, -1.0, -1.0, -1.0], [-1.0] * 8, [-1.0] * 8]
    n_sc = 5000
    t0 = time.perf_counter()
    simulate_routes_mc(mc_inst, routes, cts, n_scenarios=n_sc, seed=42, use_cpp=True)
    cpp_mc_ms = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    simulate_routes_mc(mc_inst, routes, cts, n_scenarios=500, seed=42, use_cpp=False)
    py_mc_500_ms = (time.perf_counter() - t0) * 1000.0
    py_mc_5000_est_ms = py_mc_500_ms * 10.0

    summary = {
        "pricing_rows": int(len(df)),
        "max_speedup_cpp_uni_vs_py": float(np.nanmax(df["speedup_cpp_uni_vs_py"])),
        "median_speedup_cpp_uni_vs_py": float(np.nanmedian(df["speedup_cpp_uni_vs_py"])),
        "max_speedup_cpp_bidi_vs_py": float(np.nanmax(df["speedup_cpp_bidi_vs_py"])),
        "max_speedup_feillet_vs_nof": float(np.nanmax(df["speedup_feillet_vs_nof"])),
        "median_speedup_bidi_vs_uni": float(np.nanmedian(df["speedup_bidi_vs_uni"])),
        "mc_5000_cpp_ms": cpp_mc_ms,
        "mc_5000_py_est_ms": py_mc_5000_est_ms,
        "mc_speedup_cpp_vs_py": py_mc_5000_est_ms / max(cpp_mc_ms, 1e-4),
        "mc_scenarios_per_sec_cpp": n_sc / max(cpp_mc_ms / 1000.0, 1e-6),
    }
    (REPORTS_DIR / "cpp_scaling_benchmark.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[exp_cpp_scaling]", json.dumps(summary))
    return summary


if __name__ == "__main__":
    run_cpp_scaling_benchmark()
