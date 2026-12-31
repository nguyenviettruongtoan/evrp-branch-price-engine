# Exact C++17 Branch-and-Price for Electric Vehicle Routing with Concave CC-CV Charging, Time-of-Use Economics, and Causal Split-Conformal Congestion Control

**Author:** Nguyen Viet Truong Toan (`nvttlearncode`) — Data Science Engineer, Ho Chi Minh City University of Industry and Trade (HUIT)  
**Repository:** `evrp-branch-price-engine`  
**Date:** December 2026

---

## Abstract

Commercial electric delivery fleets face three tightly coupled operational realities ignored by deterministic linear-charging vehicle routing models: (i) **concave constant-current / constant-voltage (CC-CV) battery charging**, where top-off charging above ~72% state-of-charge (SoC) tapers sharply and amplifies driver and time-window penalties; (ii) **time-of-use (ToU) electricity tariffs and high-SoC cycle degradation** that make partial charging and strategic off-peak waiting economically optimal; and (iii) **correlated urban traffic congestion, payload/grade energy variance, and fleet battery aging (SoH)** that trigger severe SLA breaches and roadside towing events out-of-sample.

We design, prove, implement, and rigorously benchmark **`evrp-branch-price-engine`**: a zero-dependency **C++17 + `pybind11` bidirectional `ng`-route ESPPRC pricing and Monte Carlo recourse engine** coupled with a **SciPy HiGHS Set-Partitioning Branch-and-Price (B&P) master solver** and a **strictly causal walk-forward normalized split-conformal calibration layer**. Across 9 small exact-verification instances (clustered `C`, random `R`, mixed `RC` with active CC-CV recharging), B&P matches an independent brute-force DFS + HiGHS MILP oracle to **`$3.30 × 10⁻¹²`** (`0.000%` gap, `0.0` Lagrangian lower-bound violations). The compiled C++17 bidirectional solver achieves up to **`4,627×`** speedup over the exact Python oracle (`0.71 ms` vs `3,300.2 ms` on `C_N8`), **`6.55×`** median speedup over unidirectional Feillet pruning, and **`940,291` correlated stochastic scenarios/s** (`5.32 ms` for 5,000 replays). On a 30-instance matched benchmark (`180,000` OOS evaluations), our conformal B&P solver cuts mean cost **`−22.6%`** (`−$254.46`, Holm $p = 6.52 \times 10^{-8}$) and $\text{CVaR}_{95}$ **`−$504.01`** vs `NN-Linear`, cuts late visits **`6.0×–9.1×`** and reserve breaches **`490×`** vs deterministic B&P, and under **SoH 78% / Cold 1.28×** stress reduces emergency tow scenarios from **`100.0%` → `0.0%`** (**`−76.7%` cost**, `−$3,519.90` saved). We transparently report **four negative or nuanced empirical findings** covering truncated cold-start B&P vs ALNS, mean-vs-tail over-conservatism of fixed conformal buffers, Wentges dual smoothing overhead on tight small-node EVRP, and conservative station-label fallback in bidirectional search.

---

## 1. Problem Formulation (E-VRPTW-NL-ToU)

Let $G = (V, A)$ be a directed road network with start depot $0$, return depot $\sigma = N+M+1$, customers $C = \{1, \dots, N\}$, and DC fast-charging stations $S = \{N+1, \dots, N+M\}$. Each customer $i \in C$ carries demand $d_i > 0$, service duration $s_i > 0$, and time window $[e_i, l_i]$. Vehicles depart depot $0$ at full battery capacity $B$ and must maintain minimum safety reserve $B_{\min} = 0.10 B$ on every arc.

### 1.1 Concave Piecewise-Linear CC-CV Charging
Following Montoya et al. (2017), battery charging from $0$ to $q \in [0, B]$ follows a strictly concave 3-segment piecewise-linear profile with breakpoints $0 = b_0 < b_1 < b_2 < b_3 = B$ (`[0%, 72%, 90%, 100%]`) and decreasing power rates $r_1 > r_2 > r_3 > 0$ (`[80, 32, 12]` kW). Let $\Phi^{-1}(q)$ denote cumulative charging time from $0$ to $q$. Charging from arrival SoC $q_{\text{arr}}$ to discrete target SoC $q_{\text{dep}} \in \mathcal{L} \subseteq \{0.55B, 0.72B, 0.88B, 1.00B\}$ takes:
$$\Delta t_{\text{chg}}(q_{\text{arr}}, q_{\text{dep}}) = \Phi^{-1}(q_{\text{dep}}) - \Phi^{-1}(q_{\text{arr}}).$$

**Proposition 1 (Linear-Charging Underestimation Bias).** *Because $\Phi$ is strictly concave, $\Phi^{-1}$ is strictly convex. Any linear charger calibrated to the full $0 \to B$ charging duration $\Phi^{-1}(B)$ satisfies $\Delta t_{\text{lin}}(q_{\text{arr}}, q_{\text{dep}}) < \Delta t_{\text{chg}}(q_{\text{arr}}, q_{\text{dep}})$ whenever charging crosses into the CV taper segments from $q_{\text{arr}} > 0$.*

*Proof.* Write $q = \theta B + (1-\theta)\cdot 0$ with $\theta = q/B \in (0,1)$. Strict convexity yields $\Phi^{-1}(q) < \theta \Phi^{-1}(B)$. For any top-off $q_{\text{arr}} \in (0, B)$ to $q_{\text{dep}} = B$,
$$\Delta t_{\text{chg}}(q_{\text{arr}}, B) = \Phi^{-1}(B) - \Phi^{-1}(q_{\text{arr}}) > \Phi^{-1}(B)\!\left(1 - \frac{q_{\text{arr}}}{B}\right) = \Delta t_{\text{lin}}(q_{\text{arr}}, B). \quad \square$$

### 1.2 ToU Electricity Integral & High-SoC Cycle Degradation
For a plug-in interval starting at $t_{\text{start}}$, total electricity cost integrates the piecewise-constant ToU tariff $p_{\text{ToU}}(\tau)$ (`[0.14, 0.24, 0.34, 0.44, 0.20]` USD/kWh across shift windows `[0, 2.5, 5.0, 8.0, 11.0, 24.0]` h) over each CC-CV power segment. High-SoC cycling wear is modeled as:
$$\psi_{\text{deg}}(q_{\text{arr}}, q_{\text{dep}}) = c_{\text{deg}}(q_{\text{dep}} - q_{\text{arr}})\!\left[1 + \kappa \max\!\left(0, \frac{q_{\text{arr}} + q_{\text{dep}}}{2B} - 0.5\right)\right],$$
penalizing unnecessary top-offs above 50% mean SoC ($c_{\text{deg}} = \$0.085$/kWh, $\kappa = 1.45$).

**Lemma 1 (Free-Waiting ToU Monotonicity).** *When waiting before plug-in incurs zero driver idle penalty inside the shift and is capped at $\bar{t}_s = \min(l_s, l_\sigma - t_{s,\sigma}) - \Delta t_{\text{chg}}(q_{\text{arr}}, q_{\text{dep}})$, the optimal ToU cost $C^*_{\text{ToU}}(t_{\text{arr}}) = \min_{\tau \in [t_{\text{arr}}, \bar{t}_s]} \int_{\tau}^{\tau+\Delta t_{\text{chg}}} p_{\text{ToU}}(u)P(u-\tau)\,du$ is non-increasing in earlier arrival: $t_1 \le t_2 \implies C^*_{\text{ToU}}(t_1) \le C^*_{\text{ToU}}(t_2)$, and the minimum is attained at either $t_{\text{arr}}$ or a ToU breakpoint.*

*Proof.* Since $t_1 \le t_2$, the feasible window $[t_2, \bar{t}_s] \subseteq [t_1, \bar{t}_s]$, giving weak dominance immediately. Because $p_{\text{ToU}}$ is piecewise constant, the integral is piecewise linear between breakpoint crossings, so a minimum lies at a boundary or breakpoint. $\square$

### 1.3 Set-Partitioning Master Problem & Exact Lagrangian Bound
Let $\Omega$ be the set of feasible elementary routes and $K_{\max}$ the fleet limit:
$$\min_{\lambda \ge 0} \sum_{r \in \Omega} c_r \lambda_r + M_{\text{pen}} \sum_{i \in C} u_i \quad \text{s.t.} \quad \sum_{r \in \Omega} a_{ir}\lambda_r + u_i = 1 \;(\pi_i),\quad \sum_{r \in \Omega} \lambda_r \le K_{\max} \;(\mu \le 0),\quad \lambda_r \in \{0,1\}.$$
The reduced cost of route $r$ is $\bar{c}_r(\pi, \mu) = c_r - \sum_{i \in C} a_{ir}\pi_i - \mu$, which decomposes additively across arcs and station recharges.

**Theorem 1 (Valid Lagrangian Lower Bound at Stabilized Duals).** *For any dual pair $(\tilde{\pi}, \tilde{\mu})$ with $\tilde{\mu} \le 0$, if the pricing subproblem terminates exactly with $\bar{c}^*(\tilde{\pi}, \tilde{\mu}) = \min_{r \in \Omega_{\text{rel}}} \bar{c}_r(\tilde{\pi}, \tilde{\mu})$ over any relaxation $\Omega_{\text{rel}} \supseteq \Omega$, then*
$$LB_{\text{Lag}}(\tilde{\pi}, \tilde{\mu}) = \sum_{i \in C} \tilde{\pi}_i + K_{\max}\tilde{\mu} + K_{\max} \min\!\big(0, \bar{c}^*(\tilde{\pi}, \tilde{\mu})\big) \le z^*_{\text{IP}}.$$

*Proof.* For any feasible integer solution $\lambda \in \{0,1\}^{|\Omega|}$ with $\sum_r a_{ir}\lambda_r = 1$ and $\sum_r \lambda_r \le K_{\max}$,
$$z^*_{\text{IP}} \ge \sum_r c_r \lambda_r + \sum_i \tilde{\pi}_i\!\left(1 - \sum_r a_{ir}\lambda_r\right) + \tilde{\mu}\!\left(K_{\max} - \sum_r \lambda_r\right) = \sum_i \tilde{\pi}_i + K_{\max}\tilde{\mu} + \sum_r \bar{c}_r \lambda_r \ge LB_{\text{Lag}}(\tilde{\pi}, \tilde{\mu}),$$
since $\tilde{\mu} \le 0$ ensures $\tilde{\mu}(K_{\max} - \sum_r \lambda_r) \le 0$ and $\sum_r \lambda_r \le K_{\max}$. $\square$

Empirically across all 9 exact verification instances (`reports/exact_parity_audit.csv`), `max_lag_lb_violation = 0.0` at every CG iteration.

---

## 2. Algorithmic Architecture

### 2.1 C++17 + `pybind11` Bidirectional `ng`-Route ESPPRC Core
Implemented in zero-dependency C++17 (`src/evrp_bpc/cpp/espprc_core.cpp`):
- **64-bit `uint64_t` bitmasks** for elementary / `ng`-route loop prohibition (`ng(i)` = customer $i$ and its $k-1$ nearest neighbors; full mask at charging stations to eliminate `c -> s -> c` loops).
- **Feillet et al. (2004) unreachable-customer strengthening** computed strictly from **time** (via exact Floyd-Warshall shortest travel+service matrix) and **cargo load**, remaining 100% sound even when vehicles recharge mid-route.
- **Exact dominance**: Label $L_1$ dominates $L_2$ forward iff $(\bar{c}_1 \le \bar{c}_2, t_1 \le t_2, w_1 \le w_2, q_1 \ge q_2, v_1 \le v_2, S_1 \subseteq S_2 \cup U_2)$.
- **Righini-Salani (2006) Bidirectional Merge with Conservative Station Soundness**: Forward labels expand while $t_f \le T_{\text{half}}$; backward labels expand while departure time $> T_{\text{half}}$. Backward suffixes traversing a charging station carry `has_station = true`, use admissible lower-bound charging time/cost (`0`), skip cross-station dominance (zero false pruning), and undergo exact DFS suffix re-evaluation over partial charge targets $\mathcal{L}$ upon merge. If backward station labels exceed the pool budget (`max_labels / 2`), the solver falls back deterministically to exact unidirectional Feillet labeling.
- **Xoshiro256\*\* Stochastic Recourse Simulator**: Evaluates correlated log-normal congestion shocks ($\rho = 0.45$), true payload-dependent + grade-aware + ambient-temperature energy draw, concave CC-CV charging, ToU integral, DoD degradation, overtime, SLA lateness (`$180/h`), safety-reserve breach (`$45`), and roadside tow (`$850`).

### 2.2 Branch-and-Price Master Solver (`src/evrp_bpc/master.py`)
- Continuous Set-Partitioning RMP solved with SciPy HiGHS (`linprog`).
- Optional **Wentges (1997) dual stabilization** with automatic misprice recovery ($\alpha \leftarrow \alpha/2 \to 0$).
- Dynamic `ng`-tightening: if an optimal LP basis contains a non-elementary route, `cur_ng` escalates automatically to $N$ to guarantee elementary optimality.
- **Most-fractional arc-flow branching** (with depot-aware forbid/force rules and fleet-size fallback) + periodic **HiGHS Restricted-Master MILP diving** over elementary columns.

### 2.3 Strictly Causal Split-Conformal Uncertainty Calibration (`src/evrp_bpc/conformal.py`)
Historical pre-dispatch trip telemetry is split chronologically into training (`120` days) and calibration (`60` days). Heteroscedastic Ridge regression estimates conditional log-residual mean $\hat{\mu}(x)$ and scale $\hat{\sigma}(x)$ using only pre-dispatch covariates (road class, log-distance, climb grade, ambient temperature multiplier). One-sided finite-sample split-conformal quantiles (Lei et al., 2018) at miscoverage $(\alpha_t, \alpha_e) = (0.12, 0.10)$ yield buffered planning matrices $(t^{\text{buf}}_{ij}, e^{\text{buf}}_{ij})$. A unit test canary injects `1e6` adversarial future shocks and confirms **bit-for-bit identical** outputs.

---

## 3. Experimental Setup

- **Instance Suite**: Solomon-style urban metro grid (`56×56 km`, elevation hills, 4 road classes, `3` DC fast-charging stations, `b_cap = 46–48 kWh`, `horizon = 9.5 h`).
  1. **Exact Parity Audit**: `9` instances (`C/R/RC` × `N ∈ {6, 7, 8}`, `M = 2`) vs independent brute-force DFS enumeration + HiGHS MILP.
  2. **C++17 Scaling Benchmark**: `12` pricing configurations (`C/RC` × `N ∈ {8, 10, 12, 16, 20, 26}`, `M = 3`) + `5,000`-scenario MC replay (`RC_N18`).
  3. **Main Benchmark**: `30` matched instances (`C/R/RC` × `N ∈ {12, 16}` × `5` seeds) × `6` policies × `1,000` OOS correlated scenarios = **`180,000` evaluations**.
  4. **Ablations & Stress-Tests**: `ng`-route ($k \in \{0, 3, 5, 8, 14\}$), Wentges smoothing ($\alpha \in \{0.00, 0.35, 0.60, 0.80\}$), congestion volatility ($\sigma_{\text{scale}} \in [0.0, 2.0]$), and battery aging × cold-weather HVAC ($\text{SoH} \in \{1.00, 0.88, 0.78\}$, $\gamma_{\text{temp}} \in \{1.00, 1.15, 1.28\}$).

---

## 4. Verified Empirical Results

### 4.1 Exact Ground-Truth Verification (0.000% Optimality Gap)

| Metric (9 Cases: C/R/RC, $N = 6\text{–}8$, $M = 2$) | Verified Result |
|---|---|
| Optimal B&P convergence | **9 / 9 (100%)** |
| Max absolute cost diff vs DFS+HiGHS MILP | **`$3.30 × 10⁻¹²`** (`0.000%` gap) |
| Max Lagrangian lower-bound violation | **`0.0`** |
| Active CC-CV charging stops verified | **8 stops** (across `R` & `RC`) |
| Max C++17 Uni vs Python `best_rc` diff | **`1.14 × 10⁻¹³`** |
| Max C++17 Bidi vs Python `best_rc` diff | **`2.27 × 10⁻¹³`** |
| Mean B&P vs DFS+MILP wall time | `0.49 s` vs `0.34 s` *(tiny $N \le 8$)* |

### 4.2 C++17 `pybind11` Scaling & Monte Carlo Throughput

| Instance | Python (ms) | `py_exact` | C++17 Uni No-F (ms) | C++17 Uni Feillet (ms) | C++17 Bidi (ms) | Bidi vs Py | Bidi vs Uni |
|---|---:|:---:|---:|---:|---:|---:|---:|
| `C_N8_M3` | `3,300.2` | Yes | `108.1` | `12.9` | **`0.71`** | **`4,627×`** | **`18.1×`** |
| `RC_N8_M3` | `1,409.8` | Yes | `31.2` | `11.4` | **`1.16`** | **`1,211×`** | **`9.8×`** |
| `C_N10_M3` | `5,388.2` | Cap* | `141.1` | `20.9` | **`3.05`** | `≥1,767×` | `6.9×` |
| `RC_N12_M3` | `7,467.4` | Cap* | `636.6` | `65.1` | **`4.73`** | `≥1,578×` | **`13.8×`** |
| `C_N16_M3` | — | — | `776.8` | `62.1` | **`8.52`** | — | `7.3×` |
| `C_N26_M3` | — | — | `7,060.8` | `662.4` | **`117.53`** | — | `5.6×` |
| `RC_N20_M3` | — | — | `3,600.8` | **`567.7`** | `632.7` *(fb)* | — | `0.90×` |
| `RC_N26_M3` | — | — | `2,973.5` | **`229.0`** | `295.3` *(fb)* | — | `0.78×` |

*\*Python oracle hit 12,000-label cap, so speedups for $N \ge 10$ are conservative lower bounds. `(fb)` denotes clean exact fallback to Uni Feillet when conservative non-dominated `has_station=True` backward labels reached 50k.*  
**Monte Carlo Replay (`RC_N18`, 5,000 scenarios):** C++17 **`5.32 ms`** (**`940,291 scen/s`**, **`116.5×`** vs Python `619.4 ms` extrapolated from 500 timed scenarios). Peak Feillet pruning speedup vs No-Feillet: **`13.68×`** (`C_N20`). Median Bidi vs Uni Feillet speedup: **`6.55×`**.

### 4.3 Main 30-Instance Benchmark (`180,000` OOS Correlated Evaluations)

| Method | OOS Mean (95% CI) | $\text{CVaR}_{95}$ | Late % | Tow % | Reserve Breach % | Veh / Chg | Gap / Opt % |
|---|---|---:|---:|---:|---:|---:|---:|
| `NN-Linear` | `$1,128.18` [`$1,040.5`, `$1,210.8`] | `$1,467.99` | `4.99%` | `0.02%` | `18.11%` | `3.73 / 2.93` | — |
| `ALNS-Linear` | **`$860.07`** [`$808.7`, `$909.5`] | `$963.56` | `0.60%` | `0.00%` | `14.29%` | `3.37 / 0.63` | — |
| `ALNS-NL-Conformal` | `$863.56` [`$812.3`, `$913.2`] | **`$952.46`** | **`0.22%`** | **`0.00%`** | **`0.00%`** | `3.33 / 1.33` | — |
| `BnP-Linear-Det` | `$875.65` [`$822.8`, `$927.8`] | `$1,035.28` | `2.05%` | `0.22%` | `14.37%` | `3.30 / 1.23` | `6.26% / 23.3%` |
| `BnP-CCCV-Det` | `$874.89` [`$821.1`, `$926.2`] | `$1,014.39` | `1.36%` | `0.01%` | `22.84%` | `3.30 / 1.17` | `6.75% / 23.3%` |
| **`BnP-CCCV-Conformal`** | `$873.72` [`$821.6`, `$924.5`] | `$963.97` | **`0.23%`** | **`0.00%`** | **`0.05%`** | `3.33 / 1.77` | `5.25% / 26.7%` |

Paired Wilcoxon + Holm-Bonferroni tests vs `BnP-CCCV-Conformal`:
- vs `NN-Linear`: **`−$254.46 (−22.6%)`**, CI `[−$310.51, −$198.79]`, $\text{CVaR}_{95}$ **`−$504.01`**, win **`96.7%`**, Holm **$p = 6.52 \times 10^{-8}$**.
- vs `BnP-Linear-Det`: `−$1.93 (−0.22%)`, $\text{CVaR}_{95}$ **`−$71.31`**, late `9.1×` lower, tow `0.22% → 0.00%`, Holm $p = 1.00$.
- vs `BnP-CCCV-Det`: `−$1.17 (−0.13%)`, $\text{CVaR}_{95}$ **`−$50.42`**, late `6.0×` lower, reserve breach **`490×` lower**, Holm $p = 1.00$.
- vs `ALNS-Linear` / `ALNS-NL-Conformal`: `+$13.65` (`+1.59%`, Holm $p = 0.92$) / `+$10.16` (`+1.18%`, Holm $p = 0.92$) — *not statistically significant*; see Section 5.

### 4.4 Battery Aging & Cold-Weather HVAC Stress-Test (`RC_N14`, 4 seeds × 800 MC)

| Fleet Regime | Unadapted Mean / $\text{CVaR}_{95}$ | Unadapted Tow % | Conformal-Adapted Mean / $\text{CVaR}_{95}$ | Adapted Tow % | Savings |
|---|---|---:|---|---:|---:|
| SoH 100%, Temp 1.00× | `$880.20` / `$1,018.40` | `0.0%` | `$876.34` / `$963.56` | `0.0%` | `−$3.85 (−0.4%)` |
| **SoH 88%, Temp 1.15×** | `$2,445.04` / `$2,688.42` | **`100.0%`** | **`$929.79` / `$1,031.16`** | **`0.0%`** | **`−$1,515.24 (−62.0%)`** |
| **SoH 78%, Temp 1.28×** | `$4,588.48` / `$4,937.56` | **`100.0%`** | **`$1,068.59` / `$1,235.92`** | **`0.0%`** | **`−$3,519.90 (−76.7%)`** |

---

## 5. Limitations, Scope & Honest Negative Results

1. **Cold-Start Truncated B&P vs ALNS (`12 s` cap):** Without metaheuristic warm-starting, B&P proved optimality on only `26.7%` of `N ∈ {12, 16}` instances within `12 s` (`mean gap = 5.25%`), allowing `ALNS-Linear` (`$860.07`) and `ALNS-NL-Conformal` (`$863.56`) to slightly outperform `BnP-CCCV-Conformal` (`$873.72`, Holm $p = 0.92$, non-significant) on mean OOS cost. Conversely, on the `RC_N14` congestion stress grid (all $\sigma \in [0, 2]$), `BnP-Conformal(α=0.10)` outperformed `ALNS-Conformal(α=0.10)` by **`$22` to `$46`** at every noise level. Production deployments should warm-start B&P with ALNS columns.
2. **Fixed Split-Conformal Mean-vs-Tail Trade-Off:** Under zero-noise traffic ($\sigma = 0.0$), `BnP-Conformal(α=0.10)` pays **`+$9.87`** extra mean cost vs `BnP-CCCV-Det` with zero risk benefit. At extreme congestion ($\sigma = 2.0$), `BnP-Conformal(α=0.10)` still pays **`+$15.55`** higher *mean* cost (`$909.84` vs `$894.29`), while cutting late visits (`2.68% → 0.87%`), eliminating tows (`0.16% → 0.00%`), and lowering **$\text{CVaR}_{95}$ by `−$84.06`** (`$1,328.08 → $1,244.02`). Fixed quantiles over-protect mean cost whenever SLA penalties (`$180/h`) are moderate relative to detouring.
3. **Wentges Dual Smoothing Overhead on Small Tight EVRP:** On `RC_N16_M3_s409`, unstabilized CG (`α = 0.00`) converged **fastest** (`17` iters, `5.25 s`), whereas `α = 0.35 / 0.60 / 0.80` required `26 / 26 / 28` iters (`10.33 / 11.22 / 29.87 s`, `5.7×` slower at `α = 0.80`) due to misprice-recovery sweeps around an already tight initial basis. All converged identically to LP LB `$823.35`.
4. **`ng`-Route Relaxation vs Exact Elementary on Tight Time Windows:** Across `C/R/RC` ($N=14$), exact elementary (`ng-14`) beat `ng-0` on *both* root LP bound (`$775.53` vs `$744.01`, `+4.2%`) and runtime (`2.05 s` vs `3.61 s`), because tight windows made loop elimination prune labels faster than `ng` dominance relaxed them (`ng-5` captured `99.8%` of the bound at `2.14 s`).
5. **Conservative Bidirectional Station Fallback:** Because cross-station dominance is skipped on `has_station=True` backward labels to guarantee exactness, loose `RC_N20` and `RC_N26` instances triggered clean fallback to unidirectional Feillet (`+11.5%` / `+28.9%` overhead).

---

## 6. Reproducibility & References

- Full source, compiled C++17 core, tests, raw CSV/JSON experiment artifacts, 4 300-DPI figures, and standalone Plotly dashboard reside in this repository (`python -m pytest -v` and `python -m experiments.run_all`).
- **Key Literature:** Montoya et al. (2017) *Transp. Res. Part B* (nonlinear EV charging); Desaulniers et al. (2016) *Transp. Sci.* (exact B&P for E-VRPTW); Feillet et al. (2004) *Networks* (unreachable-node strengthening); Righini & Salani (2006) *Discrete Optim.* (bidirectional labeling); Baldacci et al. (2011) *Oper. Res.* (`ng`-route relaxation); Wentges (1997) *Oper. Res. Lett.* (dual stabilization); Lei et al. (2018) *JASA* (split-conformal inference).
