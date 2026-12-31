"""Zero-leakage canary & finite-sample coverage tests for split-conformal buffers."""

from __future__ import annotations

import numpy as np

from evrp_bpc.conformal import calibrate_conformal_buffers
from evrp_bpc.instance import generate_evrp_instance


def test_conformal_zero_leakage_canary():
    inst = generate_evrp_instance(n_cust=12, n_stat=2, topology="RC", seed=23)
    cal_clean = calibrate_conformal_buffers(inst, alpha_time=0.10, alpha_energy=0.10, history_seed=555)
    # Inject extreme adversarial future test outcomes; causal calibration MUST remain bit-for-bit identical.
    future_poison = np.full((inst.n_nodes, inst.n_nodes), 1e6)
    cal_poison = calibrate_conformal_buffers(
        inst, alpha_time=0.10, alpha_energy=0.10, history_seed=555, _future_test_outcomes=future_poison
    )
    assert cal_clean.q_hat_time == cal_poison.q_hat_time
    assert cal_clean.q_hat_energy == cal_poison.q_hat_energy
    assert np.array_equal(cal_clean.ttime_buffered, cal_poison.ttime_buffered)
    assert np.array_equal(cal_clean.energy_buffered, cal_poison.energy_buffered)
    assert np.array_equal(cal_clean.coef_time_mean, cal_poison.coef_time_mean)


def test_conformal_calibration_coverage_and_monotonicity():
    inst = generate_evrp_instance(n_cust=14, n_stat=3, topology="R", seed=31)
    cal_tight = calibrate_conformal_buffers(inst, alpha_time=0.05, alpha_energy=0.05, history_seed=777)
    cal_loose = calibrate_conformal_buffers(inst, alpha_time=0.25, alpha_energy=0.25, history_seed=777)
    # Finite-sample calibration coverage must meet or exceed 1 - alpha.
    assert cal_tight.empirical_cal_cov_time >= 0.949
    assert cal_tight.empirical_cal_cov_energy >= 0.949
    assert cal_loose.empirical_cal_cov_time >= 0.749
    # Tighter miscoverage target alpha=0.05 must produce >= quantile & buffer than alpha=0.25.
    assert cal_tight.q_hat_time >= cal_loose.q_hat_time - 1e-12
    assert np.all(cal_tight.ttime_buffered >= cal_loose.ttime_buffered - 1e-12)
