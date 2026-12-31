"""Master reproducible experiment runner for evrp-branch-price-engine."""

from __future__ import annotations

import time

from experiments.exp_ablations_stress import run_ablations_and_stress
from experiments.exp_cpp_scaling import run_cpp_scaling_benchmark
from experiments.exp_exact_parity import run_exact_parity_audit
from experiments.exp_main_benchmark import run_main_benchmark
from experiments.render_artifacts import render_all_artifacts


def main() -> None:
    t0 = time.perf_counter()
    print("=== 1/5 Exact Parity Audit (B&P vs DFS+HiGHS MILP + C++17 Uni/Bidi/Python) ===")
    run_exact_parity_audit()
    print("=== 2/5 C++17 pybind11 ESPPRC & Monte Carlo Scaling ===")
    run_cpp_scaling_benchmark()
    print("=== 3/5 Multi-Topology Multi-Seed Benchmark (30 instances x 6 methods x 1,000 MC) ===")
    run_main_benchmark()
    print("=== 4/5 Ablations (ng-route, Wentges, Linear vs CC-CV) & Stress-Tests ===")
    run_ablations_and_stress()
    print("=== 5/5 Render 4 Publication PNGs + Standalone Plotly Dashboard ===")
    render_all_artifacts()
    print(f"=== COMPLETE in {time.perf_counter() - t0:.1f}s ===")


if __name__ == "__main__":
    main()
