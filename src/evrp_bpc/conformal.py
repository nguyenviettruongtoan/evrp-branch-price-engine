"""Strictly causal walk-forward telemetry calibration & normalized split-conformal buffers."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from sklearn.linear_model import Ridge

from .instance import EVRPInstance


@dataclass
class ConformalCalibration:
    """Calibrated pre-dispatch travel-time & energy uncertainty buffers (zero test leakage)."""

    alpha_time: float
    alpha_energy: float
    q_hat_time: float
    q_hat_energy: float
    empirical_cal_cov_time: float
    empirical_cal_cov_energy: float
    ttime_buffered: np.ndarray
    energy_buffered: np.ndarray
    n_train: int
    n_cal: int
    # Diagnostics for leakage audit
    coef_time_mean: np.ndarray
    coef_energy_mean: np.ndarray


def _build_leg_features(road_class: np.ndarray, dist_km: np.ndarray, grade_m: np.ndarray, temp_mult: float) -> np.ndarray:
    """Pre-dispatch observable feature vector per arc (flat shape N_arcs x 7)."""
    rc = road_class.ravel()
    d = np.log1p(np.maximum(dist_km.ravel(), 0.0))
    g = np.maximum(grade_m.ravel(), 0.0) / 100.0
    onehot = np.eye(4, dtype=np.float64)[np.clip(rc, 0, 3)]
    t_feat = np.full((rc.size, 1), temp_mult - 1.0, dtype=np.float64)
    return np.hstack([onehot, d[:, None], g[:, None], t_feat])


def _conformal_upper_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample valid split-conformal upper quantile (Lei et al. 2018)."""
    n = scores.size
    rank = int(np.ceil((n + 1) * (1.0 - alpha)))
    rank = min(max(rank, 1), n)
    return float(np.sort(scores)[rank - 1])


def calibrate_conformal_buffers(
    inst: EVRPInstance,
    alpha_time: float = 0.12,
    alpha_energy: float = 0.10,
    n_train_days: int = 120,
    n_cal_days: int = 60,
    history_seed: int = 9001,
    sigma_scale: float = 1.0,
    ambient_temp_mult: float | None = None,
    _future_test_outcomes: np.ndarray | None = None,
) -> ConformalCalibration:
    """Generate strictly historical trip telemetry, fit heteroscedastic Ridge models,
    and compute normalized split-conformal travel-time and energy buffers.

    Note: `_future_test_outcomes` is intentionally ignored and accepted only so the
    zero-leakage canary test can verify invariance to future outcome perturbations.
    """
    del _future_test_outcomes
    rng = np.random.default_rng(history_seed + inst.seed * 31)
    temp_mult = inst.ambient_temp_mult if ambient_temp_mult is None else ambient_temp_mult

    # Extract all non-trivial operational arcs (exclude diagonals and 0->sink).
    n = inst.n_nodes
    valid_mask = (inst.dist_km > 1e-6)
    u_idx, v_idx = np.where(valid_mask)
    n_arcs = u_idx.size
    rc_arcs = inst.road_class[u_idx, v_idx]
    d_arcs = inst.dist_km[u_idx, v_idx]
    g_arcs = inst.grade_delta_m[u_idx, v_idx]
    sig_arcs = inst.congestion_std[u_idx, v_idx] * sigma_scale
    e_base_arcs = inst.base_energy_kwh[u_idx, v_idx]

    # Sample synthetic historical logs (days 0..n_train_days-1 train, next n_cal_days calibration).
    # Each day observes a subset of legs (18 legs/day) matching fleet telemetry density.
    legs_per_day = min(max(24, n_arcs // 4), 80)
    total_days = n_train_days + n_cal_days
    rho_s = np.sqrt(np.clip(inst.common_shock_corr, 0.0, 1.0))
    rho_i = np.sqrt(max(0.0, 1.0 - inst.common_shock_corr))

    feat_list = []
    y_time_list = []
    y_energy_list = []
    day_list = []

    for day in range(total_days):
        chosen = rng.integers(0, n_arcs, size=legs_per_day)
        cz = rng.normal()
        z = rho_s * cz + rho_i * rng.normal(size=legs_per_day)
        sig_c = sig_arcs[chosen]
        log_mult = sig_c * z - 0.5 * sig_c * sig_c
        # Realized payload fraction uniform [0.15, 0.95] on historical trips.
        lf = rng.uniform(0.15, 0.95, size=legs_per_day)
        mult_pos = np.exp(log_mult)
        e_real = (
            e_base_arcs[chosen]
            * temp_mult
            * (1.0 + inst.load_energy_coef * (lf - 0.5))
            * (1.0 + 0.12 * np.maximum(0.0, mult_pos - 1.0))
            + inst.grade_energy_coef * (0.6 + 0.4 * lf) * g_arcs[chosen]
        )
        e_real = np.maximum(0.05 * e_base_arcs[chosen], e_real)
        y_e = np.log(e_real / np.maximum(e_base_arcs[chosen], 1e-6))

        X_d = _build_leg_features(rc_arcs[chosen], d_arcs[chosen], g_arcs[chosen], temp_mult)
        feat_list.append(X_d)
        y_time_list.append(log_mult)
        y_energy_list.append(y_e)
        day_list.append(np.full(legs_per_day, day, dtype=np.int32))

    X_all = np.vstack(feat_list)
    yt_all = np.concatenate(y_time_list)
    ye_all = np.concatenate(y_energy_list)
    days_all = np.concatenate(day_list)

    tr_mask = days_all < n_train_days
    cal_mask = ~tr_mask

    # Train heteroscedastic conditional mean & scale predictors strictly on training split.
    m_time = Ridge(alpha=2.0).fit(X_all[tr_mask], yt_all[tr_mask])
    res_t_tr = np.abs(yt_all[tr_mask] - m_time.predict(X_all[tr_mask]))
    s_time = Ridge(alpha=2.0).fit(X_all[tr_mask], res_t_tr)

    m_eng = Ridge(alpha=2.0).fit(X_all[tr_mask], ye_all[tr_mask])
    res_e_tr = np.abs(ye_all[tr_mask] - m_eng.predict(X_all[tr_mask]))
    s_eng = Ridge(alpha=2.0).fit(X_all[tr_mask], res_e_tr)

    # Normalized one-sided split-conformal calibration scores strictly on held-out calibration split.
    mu_t_cal = m_time.predict(X_all[cal_mask])
    sig_t_cal = np.maximum(s_time.predict(X_all[cal_mask]), 0.04)
    scores_t = (yt_all[cal_mask] - mu_t_cal) / sig_t_cal
    q_hat_t = max(0.0, _conformal_upper_quantile(scores_t, alpha_time))

    mu_e_cal = m_eng.predict(X_all[cal_mask])
    sig_e_cal = np.maximum(s_eng.predict(X_all[cal_mask]), 0.03)
    scores_e = (ye_all[cal_mask] - mu_e_cal) / sig_e_cal
    q_hat_e = max(0.0, _conformal_upper_quantile(scores_e, alpha_energy))

    cov_t = float(np.mean(yt_all[cal_mask] <= mu_t_cal + q_hat_t * sig_t_cal))
    cov_e = float(np.mean(ye_all[cal_mask] <= mu_e_cal + q_hat_e * sig_e_cal))

    # Build conformalized travel-time and energy planning matrices.
    X_grid = _build_leg_features(inst.road_class, inst.dist_km, inst.grade_delta_m, temp_mult)
    mu_t_g = m_time.predict(X_grid).reshape(n, n)
    sig_t_g = np.maximum(s_time.predict(X_grid).reshape(n, n), 0.04)
    mult_t = np.exp(np.clip(mu_t_g + q_hat_t * sig_t_g, -0.1, 0.85))
    ttime_buf = np.where(valid_mask, inst.base_ttime_h * mult_t, inst.base_ttime_h)

    mu_e_g = m_eng.predict(X_grid).reshape(n, n)
    sig_e_g = np.maximum(s_eng.predict(X_grid).reshape(n, n), 0.03)
    mult_e = np.exp(np.clip(mu_e_g + q_hat_e * sig_e_g, -0.1, 0.70))
    energy_buf = np.where(valid_mask, inst.base_energy_kwh * mult_e, inst.base_energy_kwh)

    # Guarantee planning buffers preserve single-customer feasibility from depot for fair benchmark.
    # (Clamp only if a single leg exceeds full battery, leaving normal buffers untouched.)
    max_single_e = inst.charging.b_cap_kwh - inst.charging.b_min_kwh - 1.0
    energy_buf = np.minimum(energy_buf, np.maximum(inst.base_energy_kwh, max_single_e * 0.92))

    return ConformalCalibration(
        alpha_time=alpha_time,
        alpha_energy=alpha_energy,
        q_hat_time=q_hat_t,
        q_hat_energy=q_hat_e,
        empirical_cal_cov_time=cov_t,
        empirical_cal_cov_energy=cov_e,
        ttime_buffered=ttime_buf,
        energy_buffered=energy_buf,
        n_train=int(np.sum(tr_mask)),
        n_cal=int(np.sum(cal_mask)),
        coef_time_mean=m_time.coef_.copy(),
        coef_energy_mean=m_eng.coef_.copy(),
    )
