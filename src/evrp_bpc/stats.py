"""Statistical inference utilities: bootstrap 95% CIs, CVaR95, paired Wilcoxon, Holm-Bonferroni."""

from __future__ import annotations

import numpy as np
from scipy.stats import wilcoxon


def cvar95(x: np.ndarray, alpha: float = 0.95) -> float:
    """Empirical upper-tail Conditional Value-at-Risk (Expected Shortfall)."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    q = float(np.quantile(arr, alpha))
    tail = arr[arr >= q]
    return float(np.mean(tail)) if tail.size > 0 else q


def bootstrap_mean_ci(
    x: np.ndarray,
    n_boot: int = 4000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return (mean, lo, hi) nonparametric percentile bootstrap CI."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    mean_v = float(np.mean(arr))
    if arr.size == 1:
        return mean_v, mean_v, mean_v
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boot_means = np.mean(arr[idx], axis=1)
    lo_q = (1.0 - ci) * 0.5
    hi_q = 1.0 - lo_q
    return mean_v, float(np.quantile(boot_means, lo_q)), float(np.quantile(boot_means, hi_q))


def paired_wilcoxon_p(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sided paired Wilcoxon signed-rank p-value (handles all-zero diffs cleanly)."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if diff.size == 0 or np.allclose(diff, 0.0, atol=1e-12):
        return 1.0
    res = wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
    return float(res.pvalue)


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Step-down Holm-Bonferroni adjusted p-values preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    adj = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * float(p_values[idx])
        running_max = max(running_max, val)
        adj[idx] = min(1.0, running_max)
    return adj.tolist()
