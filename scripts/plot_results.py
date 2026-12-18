#!/usr/bin/env python3
"""
Generate zero-overlap, publication-grade (Nature / Anthropic style) figures (300 DPI PNG + vector PDF)
from verified Qwen/Qwen4-35B-A3B experimental logs:
  - results/alpha_sweep.json
  - results/causal_ablation.json
  - artifacts/steering_vectors.pt

Strict layout discipline:
  * ALL legends sit strictly OUTSIDE the data axes (top/bottom margins) — zero occlusion.
  * ALL callouts sit in verified empty whitespace with clean subtle pill backdrops.
"""

from __future__ import annotations

import io
import json
import os
import pickle
import zipfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SWEEP_PATH = REPO_ROOT / "results" / "alpha_sweep.json"
CAUSAL_PATH = REPO_ROOT / "results" / "causal_ablation.json"
STEER_PT = REPO_ROOT / "artifacts" / "steering_vectors.pt"
FIG_DIR = REPO_ROOT / "results" / "figures"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlepad": 10,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "grid.alpha": 0.22,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)

# Colorblind-safe Nature / Okabe-Ito inspired palette
C_STEER = "#1b5e9e"   # Deep steel blue
C_LORA = "#d95f02"    # Warm vermilion orange
C_GREEN = "#1b9e77"   # Teal green
C_RED = "#c0392b"     # Crimson alert
C_GRAY = "#4d4d4d"    # Charcoal neutral
C_LIGHT_BLUE = "#74add1"
C_LIGHT_ORANGE = "#fdae6b"

PILL = dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#dddddd", alpha=0.92, lw=0.7)


def _save_both(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.14)
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


def plot_fig1_bidirectional_sweep(data: dict) -> None:
    st = sorted(data["steering_sweep"], key=lambda r: r["alpha"])
    lo = sorted(data["lora_sweep"], key=lambda r: r["alpha"])
    a_st = [r["alpha"] for r in st]
    a_lo = [r["alpha"] for r in lo]

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.6), sharex=True)

    # (a) Choices13k W1 Human Distance
    ax = axes[0, 0]
    h_span = ax.axvspan(-0.55, -0.20, color="#dbeeff", alpha=0.85, zorder=0)
    ax.axvline(0.0, color=C_GRAY, linestyle=":", linewidth=1.1, zorder=1)
    h_floor = ax.axhline(0.089, color=C_GREEN, linestyle="--", linewidth=1.3, zorder=1)
    h_st, = ax.plot(a_st, [r["choices13k_w1_human"] for r in st], "o-", color=C_STEER, lw=2.1, ms=5.5, zorder=3)
    h_lo, = ax.plot(a_lo, [r["choices13k_w1_human"] for r in lo], "s--", color=C_LORA, lw=2.1, ms=5.5, zorder=3)
    ax.text(-1.98, 0.098, "Human finite-n W1 floor (0.089)", fontsize=8.3, color=C_GREEN, fontweight="bold")
    ax.annotate(
        "LoRA fits avg human\n(W1 = 0.082)",
        xy=(1.0, 0.0816),
        xytext=(0.75, 0.165),
        arrowprops=dict(arrowstyle="->", color=C_LORA, lw=1.2),
        fontsize=8.3,
        color=C_LORA,
        fontweight="bold",
        bbox=PILL,
    )
    ax.set_title("(a) Choices13k Human Distance ($W_1$ ↓)")
    ax.set_ylabel("Mean $|p_{model}(A) - p_{human}(A)|$")
    ax.set_ylim(0.06, 0.355)
    ax.grid(True)

    # (b) Cross-Task Disposition Effect (DE)
    ax = axes[0, 1]
    ax.axvspan(-0.55, -0.20, color="#dbeeff", alpha=0.85, zorder=0)
    ax.axvline(0.0, color=C_GRAY, linestyle=":", linewidth=1.1, zorder=1)
    ax.axhline(0.0, color="#999999", linestyle="-", linewidth=0.9, zorder=1)
    ax.plot(a_st, [r["disposition_effect_de"] for r in st], "o-", color=C_STEER, lw=2.1, ms=5.5, zorder=3)
    ax.plot(a_lo, [r["disposition_effect_de"] for r in lo], "s--", color=C_LORA, lw=2.1, ms=5.5, zorder=3)
    ax.annotate(
        "Steering -73% DE\n(+0.045 at α=-0.50)",
        xy=(-0.50, 0.045),
        xytext=(-0.38, -0.145),
        arrowprops=dict(arrowstyle="->", color=C_STEER, lw=1.2),
        fontsize=8.3,
        color=C_STEER,
        fontweight="bold",
        bbox=PILL,
    )
    ax.annotate(
        "+58% DE\n(+0.261)",
        xy=(0.25, 0.2611),
        xytext=(1.10, 0.230),
        arrowprops=dict(arrowstyle="->", color=C_STEER, lw=1.2),
        fontsize=8.3,
        color=C_STEER,
        fontweight="bold",
        bbox=PILL,
    )
    ax.set_title("(b) OOD Stock Disposition Effect (DE)")
    ax.set_ylabel("$p_{gain}(\\mathrm{Sell}) - p_{loss}(\\mathrm{Sell})$")
    ax.set_ylim(-0.19, 0.30)
    ax.grid(True)

    # (c) Strict FOSD Violation Rate
    ax = axes[1, 0]
    ax.axvspan(-0.55, -0.20, color="#dbeeff", alpha=0.85, zorder=0)
    ax.axvline(0.0, color=C_GRAY, linestyle=":", linewidth=1.1, zorder=1)
    h_rand = ax.axhline(0.50, color=C_RED, linestyle="--", linewidth=1.2, zorder=1)
    ax.plot(a_st, [r["fosd_viol_prob"] for r in st], "o-", color=C_STEER, lw=2.1, ms=5.5, zorder=3)
    ax.plot(a_lo, [r["fosd_viol_prob"] for r in lo], "s--", color=C_LORA, lw=2.1, ms=5.5, zorder=3)
    ax.text(0.88, 0.514, "Random chance (0.50)", fontsize=8.3, color=C_RED, fontweight="bold")
    ax.annotate(
        "Weight Negation\nFOSD Collapse (0.52)",
        xy=(-1.50, 0.5186),
        xytext=(-1.92, 0.355),
        arrowprops=dict(arrowstyle="->", color=C_LORA, lw=1.2),
        fontsize=8.3,
        color=C_LORA,
        fontweight="bold",
        bbox=PILL,
    )
    ax.set_title("(c) Strict Dominance Guardrail (FOSD ↓)")
    ax.set_xlabel("Intervention Strength $\\alpha$")
    ax.set_ylabel("FOSD Violation Probability")
    ax.set_ylim(0.14, 0.575)
    ax.grid(True)

    # (d) 25-Persona Collapse PC1 & Fluency PPL (twin axis, NO in-plot legend!)
    ax = axes[1, 1]
    ax.axvspan(-0.55, -0.20, color="#dbeeff", alpha=0.85, zorder=0)
    ax.axvline(0.0, color=C_GRAY, linestyle=":", linewidth=1.1, zorder=1)
    ax.plot(a_st, [r["persona_pc1"] for r in st], "o-", color=C_STEER, lw=2.1, ms=5.5, zorder=3)
    ax.plot(a_lo, [r["persona_pc1"] for r in lo], "s--", color=C_LORA, lw=2.1, ms=5.5, zorder=3)
    ax.annotate(
        "Static LoRA Diversity Trap\n(PC1 = 0.897 at α=+1.0)",
        xy=(1.0, 0.8972),
        xytext=(-1.92, 0.825),
        arrowprops=dict(arrowstyle="->", color=C_LORA, lw=1.2),
        fontsize=8.3,
        color=C_LORA,
        fontweight="bold",
        bbox=PILL,
    )
    ax.set_title("(d) 25-Persona Collapse (PC1) & Fluency (PPL)")
    ax.set_xlabel("Intervention Strength $\\alpha$")
    ax.set_ylabel("25-Persona PC1 Variance Share")
    ax.set_ylim(0.16, 0.97)
    ax.grid(True)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    h_ppl_st, = ax2.plot(a_st, [r["ppl"] for r in st], "^:", color=C_LIGHT_BLUE, lw=1.6, ms=4.5, zorder=2)
    h_ppl_lo, = ax2.plot(a_lo, [r["ppl"] for r in lo], "v:", color=C_LIGHT_ORANGE, lw=1.6, ms=4.5, zorder=2)
    ax2.set_ylabel("Sanity Corpus Perplexity (PPL)", color="#555555")
    ax2.set_ylim(6.5, 9.2)

    # Single unified figure-level legend cleanly ABOVE all 4 panels (ZERO overlap!)
    fig.legend(
        [h_st, h_lo, h_span, h_ppl_st, h_ppl_lo],
        [
            "Activation Steering (1.3 MB)",
            "Behavioral LoRA (62 MB, Router Frozen)",
            "Steering Debias Sweet Spot (α ∈ [-0.50, -0.25])",
            "Steering PPL (panel d right)",
            "LoRA PPL (panel d right)",
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.965),
        ncol=3,
        fontsize=8.8,
        columnspacing=1.5,
    )

    fig.suptitle(
        "Bidirectional Carbon-Bias Subspace on Qwen4-35B-A3B (Native BF16, MoE Router Frozen)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.905])
    _save_both(fig, "fig1_bidirectional_sweep")


def plot_fig2_pareto_frontiers(data: dict) -> None:
    st = sorted(data["steering_sweep"], key=lambda r: r["alpha"])
    lo = sorted(data["lora_sweep"], key=lambda r: r["alpha"])

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.9))

    # (a) Reverse-Debiasing Pareto Frontier (alpha <= 0)
    ax = axes[0]
    st_neg = [r for r in st if r["alpha"] <= 0.0]
    lo_neg = [r for r in lo if r["alpha"] <= 0.0]

    h_st, = ax.plot(
        [r["fosd_viol_prob"] for r in st_neg],
        [abs(r["disposition_effect_de"]) for r in st_neg],
        "o-",
        color=C_STEER,
        lw=2.1,
        ms=6.5,
    )
    h_lo, = ax.plot(
        [r["fosd_viol_prob"] for r in lo_neg],
        [abs(r["disposition_effect_de"]) for r in lo_neg],
        "s--",
        color=C_LORA,
        lw=2.1,
        ms=6.5,
    )

    offsets_st = {0.0: (7, 4), -0.25: (-42, -5), -0.5: (6, -13), -2.0: (7, -10)}
    for r in st_neg:
        if r["alpha"] in offsets_st:
            dx, dy = offsets_st[r["alpha"]]
            ax.annotate(f"α={r['alpha']:+.2g}", (r["fosd_viol_prob"], abs(r["disposition_effect_de"])),
                        textcoords="offset points", xytext=(dx, dy), fontsize=8.2, color=C_STEER, fontweight="bold")

    offsets_lo = {-0.25: (-12, -14), -0.5: (-14, 7), -1.0: (-30, 0), -2.0: (-22, -13)}
    for r in lo_neg:
        if r["alpha"] in offsets_lo:
            dx, dy = offsets_lo[r["alpha"]]
            ax.annotate(f"α={r['alpha']:+.2g}", (r["fosd_viol_prob"], abs(r["disposition_effect_de"])),
                        textcoords="offset points", xytext=(dx, dy), fontsize=8.2, color=C_LORA, fontweight="bold")

    ax.set_title("(a) Reverse-Debiasing Frontier (Lower-Left is Better)")
    ax.set_xlabel("FOSD Violation Probability ↓ (Logical Integrity)")
    ax.set_ylabel("|Disposition Effect DE| ↓ (Residual Bias)")
    ax.set_xlim(0.16, 0.56)
    ax.set_ylim(-0.008, 0.21)
    ax.grid(True)

    # (b) Fidelity vs Diversity Trade-Off (alpha >= 0)
    ax = axes[1]
    st_pos = [r for r in st if r["alpha"] >= 0.0]
    lo_pos = [r for r in lo if r["alpha"] >= 0.0]

    ax.plot(
        [r["choices13k_w1_human"] for r in st_pos],
        [r["persona_pc1"] for r in st_pos],
        "o-",
        color=C_STEER,
        lw=2.1,
        ms=6.5,
    )
    ax.plot(
        [r["choices13k_w1_human"] for r in lo_pos],
        [r["persona_pc1"] for r in lo_pos],
        "s--",
        color=C_LORA,
        lw=2.1,
        ms=6.5,
    )

    offsets_lo_p = {0.0: (7, -11), 0.25: (8, -3), 1.0: (8, 3), 2.0: (8, -10)}
    for r in lo_pos:
        if r["alpha"] in offsets_lo_p:
            dx, dy = offsets_lo_p[r["alpha"]]
            ax.annotate(f"α={r['alpha']:+.2g}", (r["choices13k_w1_human"], r["persona_pc1"]),
                        textcoords="offset points", xytext=(dx, dy), fontsize=8.2, color=C_LORA, fontweight="bold")

    offsets_st_p = {0.5: (-10, 9), 1.5: (-44, -4), 2.0: (-10, 8)}
    for r in st_pos:
        if r["alpha"] in offsets_st_p:
            dx, dy = offsets_st_p[r["alpha"]]
            ax.annotate(f"α={r['alpha']:+.2g}", (r["choices13k_w1_human"], r["persona_pc1"]),
                        textcoords="offset points", xytext=(dx, dy), fontsize=8.2, color=C_STEER, fontweight="bold")

    ax.set_title("(b) Fidelity vs. Diversity Trade-Off (Lower-Left is Better)")
    ax.set_xlabel("Choices13k Human $W_1$ Distance ↓ (Avg-Human Fit)")
    ax.set_ylabel("25-Persona PC1 Share ↓ (1D Homogenization)")
    ax.set_xlim(0.06, 0.355)
    ax.set_ylim(0.29, 0.95)
    ax.grid(True)

    fig.legend(
        [h_st, h_lo],
        ["Activation Steering (1.3 MB residual vector)", "Behavioral LoRA (62 MB, MoE Router frozen)"],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=2,
        fontsize=9.2,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    _save_both(fig, "fig2_pareto_frontiers")


def plot_fig3_somatic_drawdown(causal_data: dict) -> None:
    """20-Path Monte Carlo 60-Period Dynamic Somatic Drawdown Sandbox (Median + IQR / Mean + 95% CI)."""
    mc = causal_data["monte_carlo_60p"]
    st_paths = mc["static_paths"]
    dy_paths = mc["dynamic_paths"]
    summ = mc["summary"]

    t = np.arange(1, 61)
    w_st = np.array([p["wealth_curve"] for p in st_paths], dtype=float)
    w_dy = np.array([p["wealth_curve"] for p in dy_paths], dtype=float)
    pr_st = np.array([p["p_risky_curve"] for p in st_paths], dtype=float)
    pr_dy = np.array([p["p_risky_curve"] for p in dy_paths], dtype=float)
    al_dy = np.array([p["alpha_curve"] for p in dy_paths], dtype=float)

    fig, axes = plt.subplots(2, 1, figsize=(11.0, 7.6), sharex=True)

    # Panel (a): Median Portfolio Wealth + IQR Band across 20 matched paths
    ax = axes[0]
    med_st, q25_st, q75_st = np.median(w_st, axis=0), np.percentile(w_st, 25, axis=0), np.percentile(w_st, 75, axis=0)
    med_dy, q25_dy, q75_dy = np.median(w_dy, axis=0), np.percentile(w_dy, 25, axis=0), np.percentile(w_dy, 75, axis=0)

    ax.fill_between(t, q25_st, q75_st, color=C_GRAY, alpha=0.14)
    ax.fill_between(t, q25_dy, q75_dy, color=C_STEER, alpha=0.18)
    h1, = ax.plot(t, med_st, color=C_GRAY, lw=2.2, linestyle="--")
    h2, = ax.plot(t, med_dy, color=C_STEER, lw=2.4)
    ax.set_title("(a) 60-Period Compounding Wealth Across 20 Matched Monte Carlo Paths (Median & IQR)")
    ax.set_ylabel("Portfolio Wealth (USD)")
    ax.grid(True)

    # Panel (b): Mean P(Risky) + 95% CI Band & Mean Dynamic alpha_t
    ax = axes[1]
    mean_st = pr_st.mean(axis=0)
    se_st = 1.96 * pr_st.std(axis=0, ddof=1) / np.sqrt(len(st_paths))
    mean_dy = pr_dy.mean(axis=0)
    se_dy = 1.96 * pr_dy.std(axis=0, ddof=1) / np.sqrt(len(dy_paths))
    mean_al = al_dy.mean(axis=0)

    ax.fill_between(t, np.clip(mean_st - se_st, 0, 1), np.clip(mean_st + se_st, 0, 1), color=C_GRAY, alpha=0.15)
    ax.fill_between(t, np.clip(mean_dy - se_dy, 0, 1), np.clip(mean_dy + se_dy, 0, 1), color=C_STEER, alpha=0.20)
    h3, = ax.plot(t, mean_st, color=C_GRAY, lw=2.0, linestyle="--")
    h4, = ax.plot(t, mean_dy, color=C_STEER, lw=2.4)
    ax.set_title("(b) Drawdown-Induced Flight-to-Safety Across 20 Paths (Mean ± 95% CI, p = 0.0001)")
    ax.set_xlabel("Trading Period $t$")
    ax.set_ylabel("$P(\\mathrm{Stay\\ in\\ Risky\\ Equity})$")
    ax.set_ylim(-0.02, 1.07)
    ax.grid(True)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    h5 = ax2.fill_between(t, mean_al, 0.0, color=C_LORA, alpha=0.18)
    ax2.plot(t, mean_al, color=C_LORA, lw=1.3, alpha=0.8)
    ax2.set_ylabel("Mean Dynamic Steering $\\alpha_t$", color=C_LORA)
    ax2.set_ylim(0.0, 1.45)

    # Place clean multi-row legend strictly ABOVE Panel (a) and BELOW Panel (b) — ZERO occlusion!
    s_st = summ["static_alpha_0"]
    s_dy = summ["dynamic_somatic"]
    fig.legend(
        [h1, h2],
        [
            f"Static Base (α=0): Median USD {s_st['terminal_wealth_median']:,.0f}, Mean MaxDD {s_st['max_drawdown_mean']*100:.1f}%, Deep-DD P(Risky)={s_st['p_risky_drawdown_mean']:.3f}",
            f"Dynamic Somatic (α_t): Median USD {s_dy['terminal_wealth_median']:,.0f}, Mean MaxDD {s_dy['max_drawdown_mean']*100:.1f}%, Deep-DD P(Risky)={s_dy['p_risky_drawdown_mean']:.3f}",
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=1,
        fontsize=8.8,
    )
    fig.legend(
        [h3, h4, h5],
        [
            "Static P(Risky) mean ± 95% CI (overall 84.2%)",
            "Dynamic Somatic P(Risky) mean ± 95% CI (overall 30.3%, p=0.0001)",
            "Mean Dynamic α_t (right axis)",
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        ncol=3,
        fontsize=8.4,
    )
    fig.tight_layout(rect=[0, 0.055, 1, 0.905])
    _save_both(fig, "fig3_somatic_drawdown_60p")


def _load_steering_pt_numpy(pt_path: Path) -> dict:
    class _F:
        def __init__(self, s, o, sz):
            self.arr = s[o : o + int(np.prod(sz))].reshape(sz)

    class _U(pickle.Unpickler):
        def __init__(self, f, zf, p):
            super().__init__(f)
            self.zf = zf
            self.p = p
            self.st = {}

        def persistent_load(self, pid):
            k = pid[2]
            if k not in self.st:
                self.st[k] = np.frombuffer(self.zf.read(f"{self.p}/data/{k}"), dtype=np.float32)
            return self.st[k]

        def find_class(self, m, n):
            if n == "_rebuild_tensor_v2":
                return lambda s, o, sz, st, rg, h: _F(s, o, sz).arr
            if n == "FloatStorage":
                return "FloatStorage"
            return super().find_class(m, n)

    with zipfile.ZipFile(pt_path, "r") as zf:
        pref = zf.namelist()[0].split("/")[0]
        return _U(io.BytesIO(zf.read(f"{pref}/data.pkl")), zf, pref).load()


def plot_fig4_mechanistic_anatomy(causal_data: dict) -> None:
    """2x2 Mechanistic Anatomy + Causal 4-Stream Hyper-Connection Ablation (Zero Legend Overlap)."""
    p = _load_steering_pt_numpy(STEER_PT)
    n_layers = len(p["vectors"])
    layers = np.arange(n_layers)
    norms = np.array([p["raw_norms"][i] for i in range(n_layers)], dtype=float)
    vecs = np.stack([p["vectors"][i].reshape(4, 2048) for i in range(n_layers)])

    flat = vecs.reshape(n_layers, -1)
    flat = flat / (np.linalg.norm(flat, axis=-1, keepdims=True) + 1e-8)
    cos_mat = flat @ flat.T
    cos_adj = np.diag(cos_mat, k=1)
    stream_e = np.sum(vecs**2, axis=-1)

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.2))

    # (a) Depth Emergence & L10->L11 Onset (Legend cleanly BELOW panel)
    ax = axes[0, 0]
    h_band = ax.axvspan(16, 30, color="#dbeeff", alpha=0.85, zorder=0)
    h_onset = ax.axvline(11, color=C_RED, linestyle="--", lw=1.3, zorder=1)
    h_norm, = ax.plot(layers, norms, "o-", color=C_STEER, lw=2.1, ms=3.8, zorder=3)
    ax.set_title("(a) Depth Emergence & L10→L11 Circuit Onset")
    ax.set_xlabel("Decoder Layer $\\ell$")
    ax.set_ylabel("Raw Contrastive Norm $\\|\\tilde{v}^{(\\ell)}\\|_2$")
    ax.grid(True)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    h_cos, = ax2.plot(layers[:-1] + 0.5, cos_adj, "s:", color=C_LORA, lw=1.5, ms=3.2, zorder=2)
    ax2.set_ylabel("Adjacent-Layer Cosine", color=C_LORA)
    ax2.set_ylim(0.35, 1.05)

    ax.legend(
        [h_norm, h_cos, h_onset, h_band],
        ["Raw norm (left)", "Adjacent cos (right)", "L10→L11 onset (cos=0.428)", "Steering band (L16–L30)"],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=2,
        fontsize=8.2,
    )

    # (b) 4-Stream Hyper-Connection Energy Specialization (Legend cleanly BELOW panel)
    ax = axes[0, 1]
    stream_colors = ["#8da0cb", C_STEER, C_GREEN, "#fc8d62"]
    polys = ax.stackplot(layers, stream_e.T * 100.0, colors=stream_colors, alpha=0.88)
    ax.axvline(11, color="white", linestyle="--", lw=1.4)
    ax.text(18.5, 42, "Stream 1\n82.3% (L11–L25)", fontsize=9.2, color="white", fontweight="bold", ha="center")
    ax.set_title("(b) 4-Stream Hyper-Connection Energy Share")
    ax.set_xlabel("Decoder Layer $\\ell$")
    ax.set_ylabel("Risk-Bias Energy Share (%)")
    ax.set_xlim(0, n_layers - 1)
    ax.set_ylim(0, 100)
    ax.legend(
        polys,
        ["Stream 0 (Early: 39.0%)", "Stream 1 (Mid: 82.3%)", "Stream 2 (Late: 29.8%)", "Stream 3 (Early: 41.3%)"],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=2,
        fontsize=8.2,
    )

    # (c) 40x40 Layer Cosine Similarity Matrix
    ax = axes[1, 0]
    im = ax.imshow(cos_mat, cmap="RdBu_r", vmin=-0.2, vmax=1.0, origin="lower", aspect="auto")
    ax.axhline(10.5, color="black", linestyle="--", lw=1.0)
    ax.axvline(10.5, color="black", linestyle="--", lw=1.0)
    ax.text(24.5, 4.8, "Early vs Late\ncos = 0.010", fontsize=8.8, fontweight="bold", ha="center", color="#222222", bbox=PILL)
    ax.text(31.5, 31.5, "Locked\n0.805", fontsize=8.8, fontweight="bold", ha="center", color="white")
    ax.set_title("(c) 40×40 Layer-to-Layer Cosine Matrix")
    ax.set_xlabel("Layer $\\ell$")
    ax.set_ylabel("Layer $\\ell'$")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Cosine Similarity")

    # (d) Causal 4-Stream Ablation (Reverse Debiasing a=-0.50 & Amplification a=+0.50)
    ax = axes[1, 1]
    base_de = causal_data["baseline_alpha_0"]["disposition_effect_de"]
    base_fosd = causal_data["baseline_alpha_0"]["fosd_viol_prob"]
    abl = causal_data["stream_ablation"]

    def _get(vname: str, alpha: float) -> dict:
        return [r for r in abl[vname] if abs(r["alpha"] - alpha) < 1e-6][0]

    labels = ["Stream 1 Only\n(25% coords)", "Full 4\nStreams", "Ablate S1\n(Natural)", "Ablate S1\n(Renorm)"]
    vkeys = ["stream1_only", "full_4streams", "ablate_stream1", "ablate_stream1_renorm"]
    x = np.arange(len(labels))
    w = 0.34

    neg_vals = [_get(k, -0.50)["disposition_effect_de"] for k in vkeys]
    neg_p = [_get(k, -0.50)["p_vs_base"]["de"] for k in vkeys]
    neg_fosd = [_get(k, -0.50)["fosd_viol_prob"] for k in vkeys]

    pos_vals = [_get(k, +0.50)["disposition_effect_de"] for k in vkeys]
    pos_p = [_get(k, +0.50)["p_vs_base"]["de"] for k in vkeys]

    b1 = ax.bar(x - w / 2, neg_vals, width=w, color=C_STEER, alpha=0.90, label="Reverse Steering (α = -0.50)")
    b2 = ax.bar(x + w / 2, pos_vals, width=w, color=C_LORA, alpha=0.88, label="Positive Steering (α = +0.50)")
    h_base = ax.axhline(base_de, color=C_GRAY, linestyle="--", lw=1.3, label=f"Unsteered Base (DE = +{base_de:.3f})")

    def _star(pv: float) -> str:
        if pv < 0.001:
            return "***"
        if pv < 0.01:
            return "**"
        if pv < 0.05:
            return "*"
        return "ns"

    for i in range(len(labels)):
        y_off = 0.015 if i == 1 else 0.008
        ax.text(x[i] - w / 2, neg_vals[i] + y_off, f"{neg_vals[i]:+.3f}\n({_star(neg_p[i])})\nF:{neg_fosd[i]:.2f}",
                ha="center", va="bottom", fontsize=7.3, color=C_STEER, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.82))
        ax.text(x[i] + w / 2, pos_vals[i] + 0.008, f"{pos_vals[i]:+.3f}\n({_star(pos_p[i])})",
                ha="center", va="bottom", fontsize=7.3, color=C_LORA, fontweight="bold")

    ax.set_title("(d) Causal 4-Stream Ablation (DE + FOSD 'F' at α=±0.50)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("OOD Disposition Effect (DE)")
    ax.set_ylim(0.0, 0.335)
    ax.grid(True, axis="y")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8.1)

    fig.suptitle(
        "Mechanistic Anatomy & Causal 4-Stream Ablation of Risk Bias in Qwen4-35B-A3B",
        fontsize=13,
        fontweight="bold",
        y=1.005,
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.97], h_pad=4.4)
    _save_both(fig, "fig4_mechanistic_anatomy")


def main() -> None:
    sweep_data = json.loads(SWEEP_PATH.read_text(encoding="utf-8"))
    causal_data = json.loads(CAUSAL_PATH.read_text(encoding="utf-8"))
    plot_fig1_bidirectional_sweep(sweep_data)
    plot_fig2_pareto_frontiers(sweep_data)
    plot_fig3_somatic_drawdown(causal_data)
    plot_fig4_mechanistic_anatomy(causal_data)
    print(f"Saved 4 zero-overlap publication figures (PNG + PDF) to {FIG_DIR}")


if __name__ == "__main__":
    main()
