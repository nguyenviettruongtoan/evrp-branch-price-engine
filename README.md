# evrp-branch-price-engine

**Exact C++17/`pybind11` Branch-and-Price for Electric Vehicle Routing with Concave CC-CV Nonlinear Charging, Time-of-Use Tariffs, and Causal Split-Conformal Congestion Control**

[Research Paper & Proofs](PAPER.md) · [Interactive Plotly Dashboard](dashboard/index.html) · [Benchmark Episodes (180k MC evals)](reports/main_benchmark_episodes.csv) · [CI Pipeline](.github/workflows/ci.yml)

How should an urban electric delivery fleet route vehicles across clustered, random, and mixed topologies when **DC fast charging tapers nonlinearly (CC-CV)**, **electricity tariffs vary by hour (ToU)**, **high-SoC cycles accelerate battery wear**, and **rush-hour congestion, terrain grade, and cold-weather battery aging (SoH)** trigger severe SLA breaches and roadside towing? This repository delivers a **zero-dependency C++17 + `pybind11` bidirectional `ng`-route ESPPRC pricing and Monte Carlo recourse engine**, a **HiGHS Set-Partitioning Branch-and-Price (B&P) solver**, and a **strictly causal walk-forward normalized split-conformal calibration layer**.

![E-VRPTW-NL Method Benchmark, Cost Channel Attribution, and Reliability-Tail Risk Frontier](reports/figures/fig1_method_benchmark.png)

## Key Verified Empirical Results

| Benchmark Dimension | Baseline / Reference | Proposed / C++17 Engine | Verified Real Outcome |
|---|---|---|---|
| **Exact Gap vs DFS+HiGHS MILP** ($9$ cases, $N=6\text{–}8$) | Independent DFS + MILP | `BnP-CCCV` (C++17 Bidi) | **9/9 optimal**, max diff **`$3.30 × 10⁻¹²`**, **`0.0`** Lag LB violation, **8** charge stops verified |
| **C++17 Bidi vs Python ESPPRC** | Pure-Python Exact Oracle | C++17 Righini-Salani Bidi | **`4,627×`** on `C_N8` (`0.71 ms` vs `3,300 ms`), **`1,211×`** on `RC_N8`, parity **`≤ 2.27 × 10⁻¹³`** |
| **Feillet Pruning & Bidi vs Uni** | No-Feillet / Uni-Feillet | Feillet / Bidi Merge | Up to **`13.68×`** Feillet pruning speedup; **`6.55×`** median Bidi vs Uni speedup |
| **C++17 Stochastic MC Throughput** | Python MC (`619 ms` est.) | C++17 Xoshiro256\*\* | **`5.32 ms`** for 5,000 correlated scenarios (**`940k scen/s`**, **`116.5×`**) |
| **Main Benchmark vs `NN-Linear`** ($30 \times 1{,}000$ MC) | `NN-Linear` (`$1,128.18`) | `BnP-CCCV-Conformal` (`$873.72`) | **`−$254.46 (−22.6%)`**, CVaR95 **`−$504.01`**, **96.7% win**, Holm $p = 6.52 \times 10^{-8}$ |
| **Tail Risk & Reliability vs Det B&P** | `BnP-CCCV-Det` / `Linear-Det` | `BnP-CCCV-Conformal` | Late **`6.0×–9.1×` lower** (`0.23%`), Reserve breach **`490×` lower** (`0.05%`), Tow **`0.00%`**, CVaR95 **`−$50` to `−$71`** |
| **Battery Aging & Cold Stress** (`SoH 88%`, `1.15×`) | Unadapted (`100%` tow) | Conformal-Adapted (`0%` tow) | **`$2,445 → $930 (−62.0%, −$1,515)`**, CVaR95 **`−$1,657`** |
| **Severe Cold Stress** (`SoH 78%`, `1.28×`) | Unadapted (`100%` tow) | Conformal-Adapted (`0%` tow) | **`$4,588 → $1,069 (−76.7%, −$3,520)`**, CVaR95 **`−$3,702`** |

> **Honest Negative Results:** (1) Under a tight `12 s` cold-start cap, B&P proved optimality on only `26.7%` of `N ∈ {12, 16}` instances (`5.25%` mean gap), so `ALNS-Linear` (`$860.07`) and `ALNS-NL-Conformal` (`$863.56`) slightly edged `BnP-CCCV-Conformal` (`$873.72`, Holm $p = 0.92$, non-significant) — though B&P beat ALNS by `$22–$46` across the `RC_N14` congestion stress grid. (2) Fixed split-conformal buffers (`α=0.10`) carry a `+$9.87` mean-cost premium at `σ=0.0` and `+$15.55` at `σ=2.0` while slashing CVaR95 by `−$84.06`. (3) Unstabilized CG (`α=0.00`, `17` iters, `5.25 s`) beat Wentges smoothing (`α=0.80`, `28` iters, `29.87 s`) on tight `RC_N16`. (4) Loose `RC_N20/N26` triggered clean fallback from Bidi to exact Uni Feillet. See [Section 5 of PAPER.md](PAPER.md#5-limitations-scope--honest-negative-results).

![Representative Dispatch Replay: Spatial Routes, Battery SoC & CC-CV Charging Physics](reports/figures/fig2_route_topology_and_soc.png)

![Algorithmic Diagnostics: Dual Stabilization, ng-Route Pareto & Spatial Topology Breakdown](reports/figures/fig3_cg_convergence_and_ablations.png)

![Systems Performance & Out-of-Distribution Stress-Testing](reports/figures/fig4_cpp_scaling_and_stress.png)

## Interactive Plotly Dashboard

Open [`dashboard/index.html`](dashboard/index.html) directly in any browser (**~54 KB**, Plotly.js via CDN, zero backend required):
- Filter benchmark costs, $\text{CVaR}_{95}$, late-visit rates, and emergency tow rates across **All / C / R / RC** topologies.
- Switch the live **2D EV route map** and **Battery SoC trajectory** between `BnP-CCCV-Conformal`, `BnP-CCCV-Det`, and `ALNS-Linear`.
- Inspect **Wentges CG convergence curves** and **congestion volatility stress-tests**.

## Quick Python + C++17 API Example

```python
from evrp_bpc import CPP_AVAILABLE
from evrp_bpc.conformal import calibrate_conformal_buffers
from evrp_bpc.instance import generate_evrp_instance
from evrp_bpc.master import solve_branch_and_price
from evrp_bpc.physics import simulate_routes_mc

assert CPP_AVAILABLE
inst = generate_evrp_instance(n_cust=12, n_stat=3, topology="RC", seed=101, area_km=56.0, b_cap_kwh=46.0)
cal = calibrate_conformal_buffers(inst, alpha_time=0.12, alpha_energy=0.10)
sol = solve_branch_and_price(
    inst,
    ng_size=6,
    wentges_alpha=0.0,
    bidirectional=True,
    use_feillet=True,
    ttime_override=cal.ttime_buffered,
    energy_override=cal.energy_buffered,
)
mc = simulate_routes_mc(inst, sol.routes, sol.charge_targets, n_scenarios=5000, use_cpp=True)
print(f"Obj=${sol.obj_ub:.2f}, gap={sol.gap_pct:.2f}%, tow={mc['tow_scenario_rate']:.2%}")
```

## Reproduce Locally (Linux / macOS / Windows)

Requires Python 3.10+ and a C++17 compiler (`g++` on Linux/macOS or MSVC Build Tools on Windows).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip setuptools wheel pybind11
python -m pip install --no-build-isolation -e ".[test]"

export OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
python -m pytest -v                # 16 tests: CC-CV/ToU physics, C++17 parity, B&P vs MILP, conformal canary, artifacts
python -m experiments.run_all      # Full audit, scaling, 30-instance benchmark, ablations, stress-tests & artifacts
```

### Docker

```bash
docker build -t evrp-branch-price-engine .
docker run --rm evrp-branch-price-engine
```

## Repository Structure

| Path | Description |
|---|---|
| `src/evrp_bpc/cpp/espprc_core.cpp` | Zero-dep C++17 + `pybind11` bidirectional `ng`-route ESPPRC solver, Feillet pruning, CC-CV/ToU kernel & Xoshiro256\*\* MC simulator |
| `src/evrp_bpc/instance.py` | Solomon-style `C/R/RC` E-VRPTW-NL instance generator with terrain grade, road classes, ToU tariffs & battery SoH |
| `src/evrp_bpc/physics.py` | Python reference oracle for CC-CV charging, ToU integral, DoD degradation & stochastic MC evaluation |
| `src/evrp_bpc/conformal.py` | Strictly causal walk-forward heteroscedastic Ridge + finite-sample split-conformal buffer calibration |
| `src/evrp_bpc/pricing.py` | Python reference ESPPRC oracle & C++17 `pybind11` wrapper |
| `src/evrp_bpc/master.py` | Set-Partitioning CG (Wentges stabilization, exact Lagrangian bounds, dynamic `ng`-tightening) & Branch-and-Price |
| `src/evrp_bpc/milp_oracle.py` | Independent brute-force DFS route enumerator + HiGHS Set-Partitioning MILP verifier |
| `src/evrp_bpc/alns.py` | Strong Nearest-Neighbor & Adaptive Large Neighborhood Search (ALNS) baselines |
| `src/evrp_bpc/stats.py` | Bootstrap 95% CIs, empirical $\text{CVaR}_{95}$, paired Wilcoxon signed-rank & Holm-Bonferroni |
| `experiments/` | Reproducible experiment scripts (`exp_exact_parity`, `exp_cpp_scaling`, `exp_main_benchmark`, `exp_ablations_stress`, `render_artifacts`, `run_all`) |
| `tests/` | 16 automated tests verifying physics, C++17 parity, 0.000% B&P vs MILP gap, zero-leakage canary & artifacts |
| `reports/` & `dashboard/` | Verified CSV/JSON outputs, 4 300-DPI PNG figures & standalone Plotly CDN dashboard (`~54 KB`) |

MIT License · Copyright (c) 2026 Nguyen Viet Truong Toan (`nvttlearncode`)
