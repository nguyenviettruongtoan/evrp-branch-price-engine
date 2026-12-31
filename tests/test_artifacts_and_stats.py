"""Tests for statistical helpers and final generated artifacts (when present)."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from evrp_bpc.stats import bootstrap_mean_ci, cvar95, holm_bonferroni, paired_wilcoxon_p


def test_stats_invariants():
    rng = np.random.default_rng(42)
    x = rng.normal(100.0, 20.0, size=500)
    mean_v, lo, hi = bootstrap_mean_ci(x, n_boot=1000, seed=42)
    assert lo <= mean_v <= hi
    assert cvar95(x) >= mean_v
    assert paired_wilcoxon_p(x, x) == 1.0
    assert paired_wilcoxon_p(x, x + 5.0) < 1e-10
    p_adj = holm_bonferroni([0.001, 0.02, 0.03, 0.5])
    assert len(p_adj) == 4
    assert all(0.0 <= p <= 1.0 for p in p_adj)
    assert p_adj[0] <= p_adj[1] <= p_adj[2] <= p_adj[3]


def test_published_artifacts_integrity_if_present():
    root = Path(__file__).resolve().parent.parent
    dash = root / "dashboard" / "index.html"
    if dash.exists():
        sz = dash.stat().st_size
        assert 5_000 < sz < 300_000, f"Dashboard size out of range: {sz}"
        text = dash.read_text(encoding="utf-8")
        assert "plotly" in text.lower()
    figs_dir = root / "reports" / "figures"
    if figs_dir.exists():
        pngs = list(figs_dir.glob("*.png"))
        if pngs:
            assert len(pngs) >= 3
            for p in pngs:
                assert p.stat().st_size > 20_000, f"Figure too small: {p}"
