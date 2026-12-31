"""Exact parity tests: C++17 uni vs bidi vs Feillet vs Python oracle (with stations & ToU)."""

from __future__ import annotations

import numpy as np
import pytest

from evrp_bpc import CPP_AVAILABLE
from evrp_bpc.instance import generate_evrp_instance
from evrp_bpc.physics import evaluate_route_deterministic
from evrp_bpc.pricing import solve_espprc_cpp, solve_espprc_python_oracle


@pytest.mark.skipif(not CPP_AVAILABLE, reason="C++17 extension required")
@pytest.mark.parametrize("topology,seed,b_cap", [("C", 3, 45.0), ("R", 9, 42.0), ("RC", 14, 40.0), ("R", 21, 35.0)])
def test_cpp_uni_bidi_feillet_python_exact_parity(topology: str, seed: int, b_cap: float):
    inst = generate_evrp_instance(n_cust=7, n_stat=2, topology=topology, seed=seed, b_cap_kwh=b_cap, horizon_h=9.0)
    rng = np.random.default_rng(seed * 101)
    # Realistic dual prices strong enough to yield multiple negative reduced-cost routes & station visits.
    duals = rng.uniform(110.0, 260.0, size=inst.n_cust)
    dual_fleet = -25.0

    py_res = solve_espprc_python_oracle(inst, duals, dual_fleet, ng_size=inst.n_cust, max_columns=30, max_labels=40000)
    cpp_uni_nof = solve_espprc_cpp(
        inst, duals, dual_fleet, ng_size=inst.n_cust, bidirectional=False, use_feillet=False, max_columns=30
    )
    cpp_uni_f = solve_espprc_cpp(
        inst, duals, dual_fleet, ng_size=inst.n_cust, bidirectional=False, use_feillet=True, max_columns=30
    )
    cpp_bidi_f = solve_espprc_cpp(
        inst, duals, dual_fleet, ng_size=inst.n_cust, bidirectional=True, use_feillet=True, max_columns=30
    )

    assert py_res["exact_terminated"]
    assert cpp_uni_nof["exact_terminated"]
    assert cpp_uni_f["exact_terminated"]
    assert cpp_bidi_f["exact_terminated"]

    # Best reduced cost must agree across all four exact engines to numerical tolerance.
    if py_res["best_rc"] < -1e-5:
        assert abs(cpp_uni_nof["best_rc"] - py_res["best_rc"]) < 1e-6
        assert abs(cpp_uni_f["best_rc"] - py_res["best_rc"]) < 1e-6
        assert abs(cpp_bidi_f["best_rc"] - py_res["best_rc"]) < 1e-6
    else:
        assert cpp_uni_f["best_rc"] >= -1e-5
        assert cpp_bidi_f["best_rc"] >= -1e-5

    # Every returned route must pass independent deterministic physics & cost verification.
    for r, ct, c_ret in zip(cpp_bidi_f["routes"], cpp_bidi_f["charge_targets"], cpp_bidi_f["route_costs"]):
        ok, c_ref = evaluate_route_deterministic(inst, r, ct, linear_mode=False)
        assert ok, f"Infeasible route returned: {r} / {ct}"
        assert abs(c_ret - c_ref) < 1e-6


@pytest.mark.skipif(not CPP_AVAILABLE, reason="C++17 extension required")
def test_ng_route_relaxes_elementary_lower_bound():
    inst = generate_evrp_instance(n_cust=10, n_stat=2, topology="RC", seed=17, b_cap_kwh=55.0)
    duals = np.full(inst.n_cust, 180.0)
    res_ng2 = solve_espprc_cpp(inst, duals, 0.0, ng_size=2, bidirectional=False, max_columns=20)
    res_elem = solve_espprc_cpp(inst, duals, 0.0, ng_size=inst.n_cust, bidirectional=False, max_columns=20)
    assert res_ng2["exact_terminated"] and res_elem["exact_terminated"]
    # Smaller ng neighborhood enlarges feasible set => min reduced cost <= exact elementary min reduced cost.
    assert res_ng2["best_rc"] <= res_elem["best_rc"] + 1e-7
