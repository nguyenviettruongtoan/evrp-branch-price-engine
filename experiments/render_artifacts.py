"""Render 4 publication 300-DPI PNG figures & standalone Plotly CDN dashboard (<300 KB)."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from evrp_bpc.stats import bootstrap_mean_ci


ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
DASHBOARD = ROOT / "dashboard" / "index.html"

PALETTE = {
    "NN-Linear": "#94A3B8",
    "ALNS-Linear": "#64748B",
    "ALNS-NL-Conformal": "#F59E0B",
    "BnP-Linear-Det": "#EF4444",
    "BnP-CCCV-Det": "#3B82F6",
    "BnP-CCCV-Conformal": "#0F766E",
}
SHORT_NAMES = {
    "NN-Linear": "NN\nLinear",
    "ALNS-Linear": "ALNS\nLinear",
    "ALNS-NL-Conformal": "ALNS-NL\nConformal",
    "BnP-Linear-Det": "B&P\nLinear-Det",
    "BnP-CCCV-Det": "B&P\nCCCV-Det",
    "BnP-CCCV-Conformal": "B&P CCCV\nConformal",
}
METHOD_ORDER = [
    "NN-Linear",
    "ALNS-Linear",
    "ALNS-NL-Conformal",
    "BnP-Linear-Det",
    "BnP-CCCV-Det",
    "BnP-CCCV-Conformal",
]


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94A3B8")
    ax.set_axisbelow(True)


def _fig1_method_benchmark(df: pd.DataFrame, summary: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel A: Mean OOS Cost with 95% bootstrap CI.
    ax = axes[0]
    means, err_lo, err_hi, colors, labels = [], [], [], [], []
    for m in METHOD_ORDER:
        info = summary["by_method"][m]
        mu = info["oot_mean_cost"]
        lo, hi = info["oot_mean_cost_ci95"]
        means.append(mu)
        err_lo.append(mu - lo)
        err_hi.append(hi - mu)
        colors.append(PALETTE[m])
        labels.append(SHORT_NAMES[m])
    x = np.arange(len(METHOD_ORDER))
    bars = ax.bar(x, means, color=colors, width=0.68, edgecolor="#1E293B", linewidth=0.5)
    ax.errorbar(x, means, yerr=[err_lo, err_hi], fmt="none", ecolor="#0F172A", elinewidth=1.4, capsize=4)
    for b, mu in zip(bars, means):
        ax.text(b.get_x() + b.get_width() / 2, mu + max(err_hi) + 18, f"${mu:,.0f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#0F172A")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_ylabel("Mean Out-of-Sample Cost (USD)", fontsize=9.5, fontweight="bold")
    ax.set_title("A. OOS Total Cost (95% Bootstrap CI)", fontsize=10.5, fontweight="bold", pad=10)
    ax.set_ylim(0, max(means) * 1.18)
    _style_ax(ax)

    # Panel B: Stacked Cost Channel Attribution (Mean OOS).
    ax = axes[1]
    base_c, chg_c, late_c, tow_c, ov_c = [], [], [], [], []
    for m in METHOD_ORDER:
        info = summary["by_method"][m]
        tot = info["oot_mean_cost"]
        el = info["oot_elec_cost_mean"] + info["oot_deg_cost_mean"]
        lt = info["oot_late_cost_mean"]
        tw = info["oot_tow_cost_mean"]
        ov = info["oot_overtime_cost_mean"]
        base_c.append(max(0.0, tot - el - lt - tw - ov))
        chg_c.append(el)
        late_c.append(lt)
        tow_c.append(tw)
        ov_c.append(ov)
    b1 = np.array(base_c)
    b2 = b1 + np.array(chg_c)
    b3 = b2 + np.array(ov_c)
    b4 = b3 + np.array(late_c)
    ax.bar(x, base_c, color="#334155", width=0.66, label="Fixed+Dist+Driver")
    ax.bar(x, chg_c, bottom=b1, color="#0EA5E9", width=0.66, label="ToU Elec + Deg")
    ax.bar(x, ov_c, bottom=b2, color="#F59E0B", width=0.66, label="Overtime")
    ax.bar(x, late_c, bottom=b3, color="#EF4444", width=0.66, label="Late SLA Penalty")
    ax.bar(x, tow_c, bottom=b4, color="#7F1D1D", width=0.66, label="Emergency Tow")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_ylabel("Mean Cost Breakdown (USD)", fontsize=9.5, fontweight="bold")
    ax.set_title("B. Cost Channel Attribution", fontsize=10.5, fontweight="bold", pad=10)
    ax.legend(fontsize=7.2, frameon=True, facecolor="white", edgecolor="#E2E8F0", loc="upper right")
    _style_ax(ax)

    # Panel C: Reliability & Tail Risk (CVaR95 vs Late Visit Rate %).
    ax = axes[2]
    label_offsets = {
        "NN-Linear": (-76, -26),
        "ALNS-Linear": (42, -4),
        "ALNS-NL-Conformal": (28, -22),
        "BnP-Linear-Det": (18, 12),
        "BnP-CCCV-Det": (-32, 34),
        "BnP-CCCV-Conformal": (-6, 70),
    }
    for m in METHOD_ORDER:
        info = summary["by_method"][m]
        lx = info["late_visit_rate"] * 100.0
        cv = info["oot_cvar95"]
        tw = info["tow_scenario_rate"] * 100.0
        size = 90 + tw * 160.0
        ax.scatter(lx, cv, s=size, color=PALETTE[m], edgecolor="#0F172A", linewidth=0.9, zorder=4)
        dx, dy = label_offsets[m]
        ax.annotate(
            f"{m.replace('BnP-', 'B&P-')} (tow {tw:.2f}%)",
            (lx, cv),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=6.4,
            color="#0F172A",
            fontweight="bold" if m == "BnP-CCCV-Conformal" else "normal",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.6),
        )
    ax.set_xlabel("Late Customer Visit Rate (%)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Tail Risk CVaR95 Cost (USD)", fontsize=9.5, fontweight="bold")
    ax.set_xlim(-0.15, 5.45)
    ax.set_ylim(885, 1525)
    ax.set_title("C. Reliability-Tail Risk Frontier (bubble = tow %)", fontsize=10.5, fontweight="bold", pad=10)
    _style_ax(ax)

    fig.suptitle(
        f"E-VRPTW-NL Benchmark ({summary['n_instances']} Matched Instances × {summary['n_mc_per_episode']:,} OOS Correlated Congestion Scenarios)",
        fontsize=12.5, fontweight="bold", y=1.01, color="#0F172A",
    )
    plt.tight_layout()
    fig.savefig(FIGURES / "fig1_method_benchmark.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _fig2_route_and_soc(rep: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.1), dpi=300)
    fig.patch.set_facecolor("white")
    route_colors = ["#0F766E", "#2563EB", "#D97706", "#DC2626", "#7C3AED", "#0891B2", "#4F46E5"]

    # Panel A: 2D Spatial Route Map (BnP-CCCV-Conformal).
    ax = axes[0]
    dep = rep["depot"]
    cust = np.array(rep["coords_cust"])
    stat = np.array(rep["coords_stat"])
    routes = rep["methods"]["BnP-CCCV-Conformal"]
    for idx, rinfo in enumerate(routes):
        xs = [s["x"] for s in rinfo["stops"]]
        ys = [s["y"] for s in rinfo["stops"]]
        col = route_colors[idx % len(route_colors)]
        ax.plot(xs, ys, "-o", color=col, linewidth=1.8, markersize=4.5, alpha=0.88, label=f"EV {rinfo['route_id']}")
    ax.scatter(cust[:, 0], cust[:, 1], s=42, color="#1E293B", zorder=5, label="Customers")
    ax.scatter(stat[:, 0], stat[:, 1], s=110, marker="^", color="#16A34A", edgecolor="#0F172A", linewidth=0.8, zorder=6, label="CC-CV Stations")
    ax.scatter([dep[0]], [dep[1]], s=150, marker="s", color="#EF4444", edgecolor="#0F172A", linewidth=1.0, zorder=7, label="Depot")
    ax.set_xlabel("X Coordinate (km)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Y Coordinate (km)", fontsize=9.5, fontweight="bold")
    ax.set_title(f"A. Optimal Spatial Routes ({rep['instance']})", fontsize=10.5, fontweight="bold", pad=10)
    ax.legend(fontsize=6.8, frameon=True, loc="best", ncol=2)
    ax.grid(True, linestyle="--", alpha=0.25)

    # Panel B: Battery SoC (%) vs Time trajectories.
    ax = axes[1]
    ax.axhspan(72, 100, color="#FEF3C7", alpha=0.55, label="CV Taper Zone (>72% SoC)")
    ax.axhline(10.0, color="#DC2626", linestyle="--", linewidth=1.2, label="Reserve Floor (10%)")
    for idx, rinfo in enumerate(routes):
        col = route_colors[idx % len(route_colors)]
        ts, socs = [], []
        for s in rinfo["stops"]:
            ts.append(s["arr_h"])
            socs.append(s["soc_arr_pct"])
            if abs(s["dep_h"] - s["arr_h"]) > 1e-4 or abs(s["soc_dep_pct"] - s["soc_arr_pct"]) > 1e-4:
                ts.append(s["dep_h"])
                socs.append(s["soc_dep_pct"])
        ax.plot(ts, socs, "-o", color=col, linewidth=1.8, markersize=3.5, label=f"EV {rinfo['route_id']}")
    ax.set_xlabel("Shift Time (hours)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Battery State of Charge (%)", fontsize=9.5, fontweight="bold")
    ax.set_title("B. Vehicle SoC & Partial CC-CV Recharges", fontsize=10.5, fontweight="bold", pad=10)
    ax.set_ylim(0, 106)
    ax.legend(fontsize=6.7, frameon=True, loc="lower left", ncol=2)
    _style_ax(ax)

    # Panel C: Concave CC-CV Charging Profile vs Naive Linear + ToU Tariff.
    ax = axes[2]
    b_cap = rep["b_cap_kwh"]
    bps_f = rep["bps_frac"]
    rates = rep["rates_kw"]
    socs_grid = np.linspace(0, 1.0, 200)
    t_nl = []
    for f in socs_grid:
        q = f * b_cap
        t_acc = 0.0
        for k, r in enumerate(rates):
            lo, hi = bps_f[k] * b_cap, bps_f[k + 1] * b_cap
            if q <= hi:
                t_acc += max(0.0, q - lo) / r
                break
            t_acc += (hi - lo) / r
        t_nl.append(t_acc * 60.0)
    t_full = t_nl[-1]
    t_lin = socs_grid * t_full
    ax.plot(t_nl, socs_grid * 100.0, color="#0F766E", linewidth=2.4, label="Concave CC-CV Physics")
    ax.plot(t_lin, socs_grid * 100.0, "--", color="#EF4444", linewidth=2.0, label="Naive Linear Charger")
    ax.fill_betweenx(socs_grid * 100.0, t_lin, t_nl, color="#FDE68A", alpha=0.35, label="Charging Time Bias")
    ax.set_xlabel("Charging Time from 0% (minutes)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("State of Charge (%)", fontsize=9.5, fontweight="bold")
    ax.set_title("C. CC-CV Nonlinearity vs Linear Illusion", fontsize=10.5, fontweight="bold", pad=10)
    ax.legend(fontsize=7.6, frameon=True, loc="lower right")
    _style_ax(ax)

    # Small inset note for ToU pricing (avoid mathtext '$' parsing).
    tou_str = "ToU Tariff (USD/kWh):  " + "  |  ".join(f"{rep['tou_breaks_h'][i]:.1f}-{rep['tou_breaks_h'][i+1]:.1f}h: USD {rep['tou_prices'][i]:.2f}" for i in range(len(rep["tou_prices"])))
    fig.text(0.5, -0.02, tou_str, ha="center", fontsize=8.0, color="#475569")
    fig.suptitle("Representative Dispatch Replay: Spatial Routes, Battery SoC & CC-CV Charging Physics", fontsize=12.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(FIGURES / "fig2_route_topology_and_soc.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _fig3_cg_and_ablations(df_trace: pd.DataFrame, df_ng: pd.DataFrame, df_main: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.1), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel A: Wentges Dual Stabilization CG convergence trace (feasible zero-slack phase).
    ax = axes[0]
    w_colors = {0.0: "#64748B", 0.35: "#2563EB", 0.60: "#0F766E", 0.80: "#D97706"}
    for alpha, grp in df_trace.groupby("wentges_alpha"):
        g = grp.sort_values("iter")
        gf = g[g["slack_sum"] <= 1e-6] if "slack_sum" in g.columns else g
        if len(gf) == 0:
            gf = g
        col = w_colors.get(float(alpha), "#334155")
        ax.plot(gf["iter"], gf["z_rmp"], linewidth=2.0, color=col, label=f"RMP α={alpha:.2f} ({len(g)} it)")
        valid_lb = gf[gf["lag_lb"].notna() & np.isfinite(gf["lag_lb"]) & (gf["lag_lb"] > 0)]
        if len(valid_lb) > 0:
            ax.plot(valid_lb["iter"], valid_lb["lag_lb"], linestyle="--", linewidth=1.2, color=col, alpha=0.75)
    ax.set_xlabel("Column Generation Iteration (Feasible Phase)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Objective / Lagrangian Bound (USD)", fontsize=9.5, fontweight="bold")
    ax.set_ylim(580, 1220)
    ax.set_title("A. Wentges Dual Stabilization (Solid=UB, Dash=LB)", fontsize=10.2, fontweight="bold", pad=10)
    ax.legend(fontsize=7.3, frameon=True, loc="upper right")
    _style_ax(ax)

    # Panel B: ng-Route neighborhood size trade-off (mean over topologies).
    ax = axes[1]
    agg_ng = df_ng.groupby(["ng_size", "ng_label"], sort=True).agg(
        lb=("root_lp_lb", "mean"),
        wall=("wall_time_s", "mean"),
    ).reset_index().sort_values("ng_size")
    xs = np.arange(len(agg_ng))
    bars = ax.bar(xs, agg_ng["wall"], color="#0EA5E9", alpha=0.75, width=0.55, edgecolor="#0F172A", linewidth=0.5, label="Root Wall Time (s)")
    ax.set_xticks(xs)
    ax.set_xticklabels(agg_ng["ng_label"], fontsize=8.5)
    ax.set_ylabel("Mean Root CG Time (s)", fontsize=9.5, fontweight="bold", color="#0369A1")
    ax2 = ax.twinx()
    ax2.plot(xs, agg_ng["lb"], "-o", color="#DC2626", linewidth=2.2, markersize=6, label="Root LP Lower Bound ($)")
    ax2.set_ylabel("Mean Root LP Lower Bound (USD)", fontsize=9.5, fontweight="bold", color="#B91C1C")
    ax2.spines["top"].set_visible(False)
    for b, w in zip(bars, agg_ng["wall"]):
        ax.text(b.get_x() + b.get_width() / 2, w + 0.03 * max(agg_ng["wall"]), f"{w:.2f}s", ha="center", va="bottom", fontsize=7.2)
    ax.set_title("B. ng-Route Tightness vs Pricing Latency (N=14)", fontsize=10.2, fontweight="bold", pad=10)
    _style_ax(ax)

    # Panel C: Paired Topology Breakdown (C / R / RC).
    ax = axes[2]
    topos = ["C", "R", "RC"]
    comp_methods = ["ALNS-Linear", "ALNS-NL-Conformal", "BnP-CCCV-Det", "BnP-CCCV-Conformal"]
    width = 0.19
    tx = np.arange(len(topos))
    for i, m in enumerate(comp_methods):
        vals = [df_main[(df_main["topology"] == tp) & (df_main["method"] == m)]["oot_mean_cost"].mean() for tp in topos]
        ax.bar(tx + (i - 1.5) * width, vals, width=width, color=PALETTE[m], edgecolor="#1E293B", linewidth=0.4, label=m.replace("BnP-", "B&P-"))
    ax.set_xticks(tx)
    ax.set_xticklabels(["Clustered (C)", "Random (R)", "Mixed (RC)"], fontsize=8.8)
    ax.set_ylabel("Mean OOS Cost (USD)", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 1110)
    ax.set_title("C. Performance by Spatial Topology", fontsize=10.2, fontweight="bold", pad=10)
    ax.legend(fontsize=7.1, frameon=True, loc="upper center", ncol=2)
    _style_ax(ax)

    fig.suptitle("Algorithmic Diagnostics: Dual Stabilization, ng-Route Pareto & Spatial Topology Breakdown", fontsize=12.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(FIGURES / "fig3_cg_convergence_and_ablations.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _fig4_cpp_and_stress(df_cpp: pd.DataFrame, cpp_sum: dict, df_stress: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.1), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel A: C++17 vs Python ESPPRC scaling (log scale).
    ax = axes[0]
    g = df_cpp.groupby("n_cust").agg(
        py_ms=("py_ms", "median"),
        uni_nf=("cpp_uni_nofeillet_ms", "median"),
        uni_f=("cpp_uni_feillet_ms", "median"),
        bidi=("cpp_bidi_ms", "median"),
    ).reset_index()
    py_sub = g[g["py_ms"].notna()]
    ax.semilogy(py_sub["n_cust"], py_sub["py_ms"], "-s", color="#EF4444", linewidth=2.1, markersize=6, label="Python Exact Oracle")
    ax.semilogy(g["n_cust"], g["uni_nf"], "-^", color="#F59E0B", linewidth=1.9, markersize=5.5, label="C++17 Uni (No-Feillet)")
    ax.semilogy(g["n_cust"], g["uni_f"], "-o", color="#2563EB", linewidth=2.1, markersize=5.5, label="C++17 Uni (Feillet)")
    ax.semilogy(g["n_cust"], g["bidi"], "-D", color="#0F766E", linewidth=2.2, markersize=5.5, label="C++17 Bidi (Righini-Salani)")
    ax.text(
        0.52, 0.06,
        f"Peak Bidi vs Py: {cpp_sum['max_speedup_cpp_bidi_vs_py']:,.0f}×\nMC 5k: {cpp_sum['mc_5000_cpp_ms']:.1f} ms ({cpp_sum['mc_speedup_cpp_vs_py']:.0f}×)",
        transform=ax.transAxes, fontsize=7.5, bbox=dict(boxstyle="round,pad=0.35", facecolor="#F0FDFA", edgecolor="#0F766E", alpha=0.92),
    )
    ax.set_xlabel("Customers N (M=3 Charging Stations)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Median Pricing Latency (ms, log scale)", fontsize=9.5, fontweight="bold")
    ax.set_title("A. C++17 pybind11 Pricing Scaling", fontsize=10.2, fontweight="bold", pad=10)
    ax.legend(fontsize=7.1, frameon=True, loc="center right")
    _style_ax(ax)

    # Panel B: Congestion variance stress-test (honest trade-off at sigma=0 vs sigma>=1!).
    ax = axes[1]
    cong = df_stress[df_stress["stress_type"] == "congestion"]
    c_cols = {
        "BnP-CCCV-Det": "#3B82F6",
        "BnP-Conformal-a0.20": "#0EA5E9",
        "BnP-Conformal-a0.10": "#0F766E",
        "ALNS-Conformal-a0.10": "#F59E0B",
    }
    for m, col in c_cols.items():
        sub = cong[cong["method"] == m].groupby("sigma_scale")["oot_mean_cost"].mean().reset_index()
        ax.plot(sub["sigma_scale"], sub["oot_mean_cost"], "-o", color=col, linewidth=2.0, markersize=5.5, label=m.replace("BnP-", "B&P-"))
    ax.set_xlabel("Congestion Volatility Multiplier (σ scale)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Mean OOS Total Cost (USD)", fontsize=9.5, fontweight="bold")
    ax.set_title("B. Congestion Volatility Stress-Test", fontsize=10.2, fontweight="bold", pad=10)
    ax.legend(fontsize=7.2, frameon=True, loc="upper left")
    _style_ax(ax)

    # Panel C: Battery aging (SoH) + cold-weather HVAC stress-test.
    ax = axes[2]
    bc = df_stress[df_stress["stress_type"] == "battery_cold"].copy()
    bc["regime"] = bc.apply(lambda r: f"SoH {int(round(r['soh_frac']*100))}%\nTemp {r['temp_mult']:.2f}×", axis=1)
    reg_order = ["SoH 100%\nTemp 1.00×", "SoH 88%\nTemp 1.15×", "SoH 78%\nTemp 1.28×"]
    rx = np.arange(len(reg_order))
    w = 0.34
    u_vals = [bc[(bc["regime"] == rg) & (bc["method"] == "BnP-Unadapted-SoH1.0")]["oot_mean_cost"].mean() for rg in reg_order]
    a_vals = [bc[(bc["regime"] == rg) & (bc["method"] == "BnP-Conformal-Adapted")]["oot_mean_cost"].mean() for rg in reg_order]
    u_tow = [bc[(bc["regime"] == rg) & (bc["method"] == "BnP-Unadapted-SoH1.0")]["tow_scenario_rate"].mean() * 100.0 for rg in reg_order]
    a_tow = [bc[(bc["regime"] == rg) & (bc["method"] == "BnP-Conformal-Adapted")]["tow_scenario_rate"].mean() * 100.0 for rg in reg_order]
    bu = ax.bar(rx - w / 2, u_vals, width=w, color="#EF4444", edgecolor="#0F172A", linewidth=0.5, label="Unadapted SoH=100%")
    ba = ax.bar(rx + w / 2, a_vals, width=w, color="#0F766E", edgecolor="#0F172A", linewidth=0.5, label="Conformal Adapted")
    for b, tw in zip(bu, u_tow):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 18, f"tow\n{tw:.0f}%", ha="center", va="bottom", fontsize=6.6, color="#991B1B")
    for b, tw in zip(ba, a_tow):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 18, f"tow\n{tw:.0f}%", ha="center", va="bottom", fontsize=6.6, color="#0F766E")
    ax.set_xticks(rx)
    ax.set_xticklabels(reg_order, fontsize=8.3)
    ax.set_ylabel("Mean OOS Cost (USD)", fontsize=9.5, fontweight="bold")
    ax.set_title("C. Battery Aging & Cold-Weather Stress", fontsize=10.2, fontweight="bold", pad=10)
    ax.set_ylim(0, max(max(u_vals), max(a_vals)) * 1.24)
    ax.legend(fontsize=7.3, frameon=True, loc="upper left")
    _style_ax(ax)

    fig.suptitle("Systems Performance & Out-of-Distribution Stress-Testing", fontsize=12.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(FIGURES / "fig4_cpp_scaling_and_stress.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _render_dashboard(
    parity_sum: dict,
    cpp_sum: dict,
    main_sum: dict,
    df_main: pd.DataFrame,
    df_trace: pd.DataFrame,
    df_cpp: pd.DataFrame,
    df_stress: pd.DataFrame,
    rep: dict,
) -> None:
    DASHBOARD.parent.mkdir(parents=True, exist_ok=True)
    # Compact embedded payload (<60 KB total HTML!).
    compact_episodes = df_main[["topology", "n_cust", "method", "oot_mean_cost", "oot_cvar95", "late_visit_rate", "tow_scenario_rate"]].round(4).to_dict(orient="records")
    compact_trace = {}
    for a, grp in df_trace.groupby("wentges_alpha"):
        g = grp.sort_values("iter")
        gf = g[g["slack_sum"] <= 1e-6] if "slack_sum" in g.columns else g
        if len(gf) == 0:
            gf = g
        compact_trace[f"{float(a):.2f}"] = {
            "iter": gf["iter"].astype(int).tolist(),
            "z_rmp": gf["z_rmp"].round(2).tolist(),
            "lag_lb": [None if not np.isfinite(x) else round(float(x), 2) for x in gf["lag_lb"]],
        }
    cong = df_stress[df_stress["stress_type"] == "congestion"]
    compact_stress = cong.groupby(["method", "sigma_scale"])["oot_mean_cost"].mean().round(2).reset_index().to_dict(orient="records")
    compact_cpp = df_cpp.groupby("n_cust").agg(
        py_ms=("py_ms", "median"),
        uni_f=("cpp_uni_feillet_ms", "median"),
        bidi=("cpp_bidi_ms", "median"),
    ).reset_index()
    cpp_payload = {
        "n_cust": compact_cpp["n_cust"].astype(int).tolist(),
        "py_ms": [None if not np.isfinite(x) else round(float(x), 3) for x in compact_cpp["py_ms"]],
        "uni_f": compact_cpp["uni_f"].round(3).tolist(),
        "bidi": compact_cpp["bidi"].round(3).tolist(),
    }

    best_comp = next((c for c in main_sum["paired_vs_bnp_cccv_conformal"] if c["baseline"] == "ALNS-Linear"), None)
    det_comp = next((c for c in main_sum["paired_vs_bnp_cccv_conformal"] if c["baseline"] == "BnP-CCCV-Det"), None)
    saving_alns = f"{best_comp['pct_change']:+.1f}%" if best_comp else "N/A"
    saving_det = f"{det_comp['pct_change']:+.1f}%" if det_comp else "N/A"

    data_blob = json.dumps({
        "episodes": compact_episodes,
        "methods": METHOD_ORDER,
        "palette": PALETTE,
        "trace": compact_trace,
        "stress": compact_stress,
        "cpp": cpp_payload,
        "rep": rep,
    }, separators=(",", ":"))

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>evrp-branch-price-engine — Interactive Research Dashboard</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  :root {{ --bg:#0F172A; --card:#1E293B; --border:#334155; --text:#F8FAFC; --muted:#94A3B8; --accent:#14B8A6; }}
  * {{ box-sizing:border-box; margin:0; padding:0; }}
  body {{ font-family:Inter,system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--text); padding:22px; line-height:1.45; }}
  header {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:flex-end; gap:12px; margin-bottom:20px; border-bottom:1px solid var(--border); padding-bottom:14px; }}
  h1 {{ font-size:1.55rem; letter-spacing:-0.02em; }}
  .sub {{ color:var(--muted); font-size:0.9rem; margin-top:4px; }}
  .controls {{ display:flex; gap:10px; flex-wrap:wrap; align-items:center; }}
  select {{ background:var(--card); color:var(--text); border:1px solid var(--border); border-radius:8px; padding:7px 12px; font-size:0.86rem; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:12px; margin-bottom:18px; }}
  .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:14px 16px; }}
  .kpi .lbl {{ color:var(--muted); font-size:0.78rem; text-transform:uppercase; letter-spacing:0.05em; }}
  .kpi .val {{ font-size:1.45rem; font-weight:700; margin-top:4px; color:#2DD4BF; }}
  .kpi .note {{ color:var(--muted); font-size:0.76rem; margin-top:2px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(440px,1fr)); gap:16px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:14px; }}
  .card h2 {{ font-size:0.98rem; margin-bottom:8px; color:#E2E8F0; }}
  .plot {{ width:100%; height:340px; }}
  footer {{ margin-top:18px; text-align:center; color:var(--muted); font-size:0.78rem; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>evrp-branch-price-engine</h1>
    <div class="sub">Exact C++17/pybind11 Branch-and-Price · Concave CC-CV Charging · Causal Split-Conformal Congestion Control</div>
  </div>
  <div class="controls">
    <label style="color:var(--muted);font-size:0.82rem;">Topology:
      <select id="topoSel">
        <option value="ALL">All (C + R + RC)</option>
        <option value="C">Clustered (C)</option>
        <option value="R">Random (R)</option>
        <option value="RC">Mixed (RC)</option>
      </select>
    </label>
    <label style="color:var(--muted);font-size:0.82rem;">Replay Method:
      <select id="methSel">
        <option value="BnP-CCCV-Conformal">B&P CCCV Conformal</option>
        <option value="BnP-CCCV-Det">B&P CCCV Det</option>
        <option value="ALNS-Linear">ALNS Linear</option>
      </select>
    </label>
  </div>
</header>

<section class="kpis">
  <div class="kpi"><div class="lbl">Exact Gap vs MILP</div><div class="val">${parity_sum['max_abs_diff_usd']:.4f}</div><div class="note">{parity_sum['n_optimal_bnp']}/{parity_sum['n_cases']} optimal · {parity_sum['total_charge_stops_verified']} charge stops</div></div>
  <div class="kpi"><div class="lbl">OOS vs ALNS-Linear</div><div class="val">{saving_alns}</div><div class="note">{main_sum['n_instances']} instances × {main_sum['n_mc_per_episode']:,} MC</div></div>
  <div class="kpi"><div class="lbl">OOS vs B&P Det</div><div class="val">{saving_det}</div><div class="note">Conformal buffer risk gain</div></div>
  <div class="kpi"><div class="lbl">C++17 ESPPRC Speedup</div><div class="val">{cpp_sum['max_speedup_cpp_bidi_vs_py']:,.0f}×</div><div class="note">Bidi vs Py · MC 5k: {cpp_sum['mc_5000_cpp_ms']:.1f} ms ({cpp_sum['mc_speedup_cpp_vs_py']:.0f}×)</div></div>
  <div class="kpi"><div class="lbl">Max Lag LB Violation</div><div class="val">{parity_sum['max_lag_lb_violation']:.2e}</div><div class="note">Strict dual bound proof</div></div>
</section>

<div class="grid">
  <div class="card"><h2>OOS Mean Cost vs Tail Risk CVaR95</h2><div id="pCost" class="plot"></div></div>
  <div class="card"><h2>Late-Delivery Rate vs Emergency Tow Rate</h2><div id="pRel" class="plot"></div></div>
  <div class="card"><h2>Interactive EV Route Map ({rep['instance']})</h2><div id="pMap" class="plot"></div></div>
  <div class="card"><h2>Battery State-of-Charge Trajectory (CC-CV)</h2><div id="pSoc" class="plot"></div></div>
  <div class="card"><h2>Wentges Dual Stabilization Convergence</h2><div id="pCG" class="plot"></div></div>
  <div class="card"><h2>C++17 Pricing Scaling & Congestion Stress</h2><div id="pStress" class="plot"></div></div>
</div>

<footer>Built by Nguyen Viet Truong Toan (nvttlearncode) · All figures rendered from verified real experiment outputs in reports/ · Plotly.js CDN</footer>

<script>
const D = {data_blob};
const layoutBase = {{
  paper_bgcolor:'#1E293B', plot_bgcolor:'#0F172A',
  font:{{color:'#E2E8F0', size:11}},
  margin:{{l:52, r:20, t:18, b:44}},
  legend:{{orientation:'h', y:-0.25, font:{{size:10}}}}
}};
const mean = arr => arr.length ? arr.reduce((a,b)=>a+b,0)/arr.length : 0;
const routeCols = ['#14B8A6','#38BDF8','#F59E0B','#F43F5E','#A78BFA','#34D399','#818CF8'];

function drawFiltered() {{
  const topo = document.getElementById('topoSel').value;
  const rows = topo === 'ALL' ? D.episodes : D.episodes.filter(r => r.topology === topo);
  const means = D.methods.map(m => mean(rows.filter(r=>r.method===m).map(r=>r.oot_mean_cost)));
  const cvars = D.methods.map(m => mean(rows.filter(r=>r.method===m).map(r=>r.oot_cvar95)));
  const lates = D.methods.map(m => 100*mean(rows.filter(r=>r.method===m).map(r=>r.late_visit_rate)));
  const tows  = D.methods.map(m => 100*mean(rows.filter(r=>r.method===m).map(r=>r.tow_scenario_rate)));
  const lbls = D.methods.map(m => m.replace('BnP-','B&P-'));

  Plotly.react('pCost', [
    {{type:'bar', name:'Mean OOS ($)', x:lbls, y:means, marker:{{color:D.methods.map(m=>D.palette[m])}}}},
    {{type:'scatter', mode:'lines+markers', name:'CVaR95 ($)', x:lbls, y:cvars, line:{{color:'#F8FAFC', width:2}}, marker:{{size:7}}}}
  ], {{...layoutBase, yaxis:{{title:'USD', gridcolor:'#334155'}}}}, {{responsive:true}});

  Plotly.react('pRel', [
    {{type:'bar', name:'Late Visit %', x:lbls, y:lates, marker:{{color:'#F59E0B'}}}},
    {{type:'bar', name:'Tow Scenario %', x:lbls, y:tows, marker:{{color:'#EF4444'}}}}
  ], {{...layoutBase, barmode:'group', yaxis:{{title:'Rate (%)', gridcolor:'#334155'}}}}, {{responsive:true}});
}}

function drawReplay() {{
  const m = document.getElementById('methSel').value;
  const routes = D.rep.methods[m] || [];
  const tracesMap = [];
  const tracesSoc = [];
  routes.forEach((rt, idx) => {{
    const col = routeCols[idx % routeCols.length];
    tracesMap.push({{
      type:'scatter', mode:'lines+markers', name:`EV ${{rt.route_id}}`,
      x:rt.stops.map(s=>s.x), y:rt.stops.map(s=>s.y),
      line:{{color:col, width:2.2}}, marker:{{size:6}}
    }});
    const ts=[], socs=[];
    rt.stops.forEach(s => {{
      ts.push(s.arr_h); socs.push(s.soc_arr_pct);
      if (Math.abs(s.dep_h - s.arr_h) > 1e-4 || Math.abs(s.soc_dep_pct - s.soc_arr_pct) > 1e-4) {{
        ts.push(s.dep_h); socs.push(s.soc_dep_pct);
      }}
    }});
    tracesSoc.push({{
      type:'scatter', mode:'lines+markers', name:`EV ${{rt.route_id}}`,
      x:ts, y:socs, line:{{color:col, width:2.2}}, marker:{{size:4.5}}
    }});
  }});
  tracesMap.push({{
    type:'scatter', mode:'markers', name:'Stations',
    x:D.rep.coords_stat.map(c=>c[0]), y:D.rep.coords_stat.map(c=>c[1]),
    marker:{{symbol:'triangle-up', size:12, color:'#22C55E', line:{{width:1,color:'#0F172A'}}}}
  }});
  tracesMap.push({{
    type:'scatter', mode:'markers', name:'Depot',
    x:[D.rep.depot[0]], y:[D.rep.depot[1]],
    marker:{{symbol:'square', size:13, color:'#EF4444', line:{{width:1,color:'#0F172A'}}}}
  }});
  Plotly.react('pMap', tracesMap, {{...layoutBase, xaxis:{{title:'X (km)', gridcolor:'#334155'}}, yaxis:{{title:'Y (km)', gridcolor:'#334155'}}}}, {{responsive:true}});
  Plotly.react('pSoc', tracesSoc, {{
    ...layoutBase,
    shapes:[
      {{type:'rect', x0:0, x1:9.5, y0:72, y1:100, fillcolor:'rgba(250,204,21,0.12)', line:{{width:0}}}},
      {{type:'line', x0:0, x1:9.5, y0:10, y1:10, line:{{color:'#EF4444', dash:'dash', width:1.5}}}}
    ],
    xaxis:{{title:'Shift Time (h)', gridcolor:'#334155'}}, yaxis:{{title:'SoC (%)', range:[0,105], gridcolor:'#334155'}}
  }}, {{responsive:true}});
}}

function drawStatic() {{
  const cgTraces = [];
  const wCol = {{'0.00':'#94A3B8','0.35':'#38BDF8','0.60':'#14B8A6','0.80':'#F59E0B'}};
  Object.keys(D.trace).sort().forEach(k => {{
    cgTraces.push({{type:'scatter', mode:'lines', name:`RMP α=${{k}}`, x:D.trace[k].iter, y:D.trace[k].z_rmp, line:{{color:wCol[k]||'#fff', width:2}}}});
  }});
  Plotly.react('pCG', cgTraces, {{...layoutBase, xaxis:{{title:'CG Iteration', gridcolor:'#334155'}}, yaxis:{{title:'Objective ($)', gridcolor:'#334155'}}}}, {{responsive:true}});

  const stMethods = [...new Set(D.stress.map(r=>r.method))];
  const stCols = {{'BnP-CCCV-Det':'#38BDF8','BnP-Conformal-a0.20':'#0EA5E9','BnP-Conformal-a0.10':'#14B8A6','ALNS-Conformal-a0.10':'#F59E0B'}};
  const stTraces = stMethods.map(m => {{
    const s = D.stress.filter(r=>r.method===m).sort((a,b)=>a.sigma_scale-b.sigma_scale);
    return {{type:'scatter', mode:'lines+markers', name:m.replace('BnP-','B&P-'), x:s.map(r=>r.sigma_scale), y:s.map(r=>r.oot_mean_cost), line:{{color:stCols[m]||'#fff', width:2}}}};
  }});
  Plotly.react('pStress', stTraces, {{...layoutBase, xaxis:{{title:'Congestion σ Scale', gridcolor:'#334155'}}, yaxis:{{title:'Mean OOS Cost ($)', gridcolor:'#334155'}}}}, {{responsive:true}});
}}

document.getElementById('topoSel').addEventListener('change', drawFiltered);
document.getElementById('methSel').addEventListener('change', drawReplay);
drawFiltered(); drawReplay(); drawStatic();
</script>
</body>
</html>
"""
    DASHBOARD.write_text(html, encoding="utf-8")
    sz_kb = DASHBOARD.stat().st_size / 1024.0
    print(f"[render_artifacts] Dashboard written: {DASHBOARD} ({sz_kb:.1f} KB)")
    assert sz_kb < 300.0, f"Dashboard exceeded 300 KB limit: {sz_kb:.1f} KB"


def render_all_artifacts() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    parity_sum = json.loads((REPORTS / "exact_parity_audit.json").read_text(encoding="utf-8"))
    cpp_sum = json.loads((REPORTS / "cpp_scaling_benchmark.json").read_text(encoding="utf-8"))
    main_sum = json.loads((REPORTS / "main_benchmark_summary.json").read_text(encoding="utf-8"))
    rep = json.loads((REPORTS / "representative_replay.json").read_text(encoding="utf-8"))
    df_main = pd.read_csv(REPORTS / "main_benchmark_episodes.csv")
    df_trace = pd.read_csv(REPORTS / "cg_convergence_trace.csv")
    df_ng = pd.read_csv(REPORTS / "ablation_ng_route.csv")
    df_cpp = pd.read_csv(REPORTS / "cpp_scaling_benchmark.csv")
    df_stress = pd.read_csv(REPORTS / "stress_test_matrix.csv")

    _fig1_method_benchmark(df_main, main_sum)
    _fig2_route_and_soc(rep)
    _fig3_cg_and_ablations(df_trace, df_ng, df_main)
    _fig4_cpp_and_stress(df_cpp, cpp_sum, df_stress)
    _render_dashboard(parity_sum, cpp_sum, main_sum, df_main, df_trace, df_cpp, df_stress, rep)
    print("[render_artifacts] 4 PNGs + dashboard complete.")


if __name__ == "__main__":
    render_all_artifacts()
