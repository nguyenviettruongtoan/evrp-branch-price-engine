"""Tests for concave CC-CV charging, ToU integral, DoD degradation, and C++17 MC parity."""

from __future__ import annotations

import numpy as np
import pytest

from evrp_bpc import CPP_AVAILABLE
from evrp_bpc.instance import generate_evrp_instance
from evrp_bpc.physics import (
    cccv_duration,
    degradation_cost,
    evaluate_route_deterministic,
    optimal_tou_charge_start,
    simulate_routes_mc,
    tou_electricity_cost,
)


def test_cccv_strictly_convex_charging_time():
    inst = generate_evrp_instance(n_cust=8, n_stat=2, topology="RC", seed=11)
    chg = inst.charging
    # Equal 10 kWh increment takes strictly longer in CV taper than in CC fast zone.
    dt_cc = cccv_duration(0.20 * chg.b_cap_kwh, 0.35 * chg.b_cap_kwh, chg, linear_mode=False)
    dt_cv1 = cccv_duration(0.75 * chg.b_cap_kwh, 0.90 * chg.b_cap_kwh, chg, linear_mode=False)
    dt_cv2 = cccv_duration(0.85 * chg.b_cap_kwh, 1.00 * chg.b_cap_kwh, chg, linear_mode=False)
    assert dt_cc < dt_cv1 < dt_cv2
    # Linear mode gives constant slope everywhere and strictly matches total 0->100% time.
    dt_full_nl = cccv_duration(0.0, chg.b_cap_kwh, chg, linear_mode=False)
    dt_full_lin = cccv_duration(0.0, chg.b_cap_kwh, chg, linear_mode=True)
    assert abs(dt_full_nl - dt_full_lin) < 1e-10
    # Naive linear dramatically underestimates top-off charging duration (70% -> 100%).
    assert cccv_duration(0.70 * chg.b_cap_kwh, chg.b_cap_kwh, chg, linear_mode=True) < (
        cccv_duration(0.70 * chg.b_cap_kwh, chg.b_cap_kwh, chg, linear_mode=False)
    )


def test_tou_waiting_monotonicity_and_degradation_convexity():
    inst = generate_evrp_instance(n_cust=8, n_stat=2, topology="C", seed=7)
    chg = inst.charging
    # Arriving earlier at a station always achieves <= electricity cost when waiting is allowed.
    _, c_early = optimal_tou_charge_start(7.6, 12.5, 15.0, 60.0, chg, linear_mode=False)
    _, c_late = optimal_tou_charge_start(8.2, 12.5, 15.0, 60.0, chg, linear_mode=False)
    assert c_early <= c_late + 1e-10
    # Direct ToU cost at peak (t=9.0, $0.44/kWh) > off-peak (t=11.1, $0.20/kWh).
    assert tou_electricity_cost(9.0, 20.0, 50.0, chg) > tou_electricity_cost(11.1, 20.0, 50.0, chg)
    # High-SoC degradation per kWh > low-SoC degradation per kWh.
    deg_low = degradation_cost(10.0, 30.0, inst)
    deg_high = degradation_cost(50.0, 70.0, inst)
    assert deg_high > deg_low > 0.0


@pytest.mark.skipif(not CPP_AVAILABLE, reason="C++17 extension required")
def test_cpp_mc_matches_python_deterministic_zero_noise():
    inst = generate_evrp_instance(n_cust=6, n_stat=2, topology="RC", seed=5)
    # Remove load/grade/noise mismatch to verify exact arithmetic parity.
    inst = inst.with_overrides(load_energy_coef=0.0, grade_energy_coef=0.0, ambient_temp_mult=1.0)
    # Disable shift overtime penalty by setting shift limit > horizon.
    from dataclasses import replace

    inst = inst.with_overrides(costs=replace(inst.costs, shift_limit_h=50.0))

    r = [0, 1, inst.sink]
    ct = [-1.0, -1.0, -1.0]
    feas, det_cost = evaluate_route_deterministic(inst, r, ct, linear_mode=False)
    assert feas

    cpp_res = simulate_routes_mc(inst, [r], [ct], n_scenarios=50, seed=1, sigma_scale=0.0, use_cpp=True)
    py_res = simulate_routes_mc(inst, [r], [ct], n_scenarios=50, seed=1, sigma_scale=0.0, use_cpp=False)
    assert np.allclose(cpp_res["scenario_costs"], det_cost, atol=1e-8)
    assert np.allclose(py_res["scenario_costs"], det_cost, atol=1e-8)
    assert cpp_res["tow_scenario_rate"] == 0.0
    assert cpp_res["late_visit_rate"] == 0.0
