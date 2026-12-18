#!/usr/bin/env python3
"""
Generate publication-grade figures (300 DPI PNG + vector PDF) directly from
real Qwen/Qwen4-35B-A3B experimental logs in `results/alpha_sweep.json`.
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
FIG_DIR = REPO_ROOT / "results" / "figures"

# Clean academic publication styling
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#cccccc",
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    }
)

C_STEER = "#1f5aa6"   # Deep academic blue
C_LORA = "#d95f02"    # Warm vermilion orange
C_HUMAN = "#2ca02c"   # Forest green reference
C_GRAY = "#555555"


def _save_both(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig1_bidirectional_sweep(data: dict) -> None:
    st = sorted(data["steering_sweep"], key=lambda r: r["alpha"])
    lo = sorted(data["lora_sweep"], key=lambda r: r["alpha"])

    a_st = [r["alpha"] for r in st]
    a_lo = [r["alpha"] for r in lo]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), sharex=True)

    # (a) Choices13k W1 Human Distance
    ax = axes[0, 0]
    ax.axvspan(-0.55, -0.20, color="#e6f2ff", alpha=0.8, label="Steering debias sweet spot")
    ax.axvline(0.0, color=C_GRAY, linestyle=":", linewidth=1.1)
    ax.axhline(0.089, color=C_HUMAN, linestyle="--", linewidth=1.2, label="Human finite-n W1 floor (0.089)")
    ax.plot(a_st, [r["choices13k_w1_human"] for r in st], "o-", color=C_STEER, lw=2.0, ms=5.5, label="Activation Steering")
    ax.plot(a_lo, [r["choices13k_w1_human"] for r in lo], "s--", color=C_LORA, lw=2.0, ms=5.5, label="Behavioral LoRA")
    ax.set_title("(a) Choices13k Human Distribution Distance ($W_1$ ↓)")
    ax.set_ylabel("Mean $|p_{model}(A) - p_{human}(A)|$")
    ax.grid(True)
    ax.legend(fontsize=8.2, loc="lower left")

    # (b) Cross-Task Disposition Effect (DE)
    ax = axes[0, 1]
    ax.axvspan(-0.55, -0.20, color="#e6f2ff", alpha=0.8)
    ax.axvline(0.0, color=C_GRAY, linestyle=":", linewidth=1.1)
    ax.axhline(0.0, color="#999999", linestyle="-", linewidth=0.9)
    ax.plot(a_st, [r["disposition_effect_de"] for r in st], "o-", color=C_STEER, lw=2.0, ms=5.5, label="Activation Steering")
    ax.plot(a_lo, [r["disposition_effect_de"] for r in lo], "s--", color=C_LORA, lw=2.0, ms=5.5, label="Behavioral LoRA")
    ax.annotate("-73% DE\n(+0.045)", xy=(-0.50, 0.045), xytext=(-1.35, -0.09),
                arrowprops=dict(arrowstyle="->", color=C_STEER, lw=1.2), fontsize=8.5, color=C_STEER, fontweight="bold")
    ax.annotate("+58% DE\n(+0.261)", xy=(0.25, 0.2611), xytext=(0.65, 0.24),
                arrowprops=dict(arrowstyle="->", color=C_STEER, lw=1.2), fontsize=8.5, color=C_STEER, fontweight="bold")
    ax.set_title("(b) OOD Cross-Task Disposition Effect (DE)")
    ax.set_ylabel("$p_{gain}(\\text{Sell}) - p_{loss}(\\text{Sell})$")
    ax.grid(True)
    ax.legend(fontsize=8.5, loc="lower right")

    # (c) Strict FOSD Violation Rate
    ax = axes[1, 0]
    ax.axvspan(-0.55, -0.20, color="#e6f2ff", alpha=0.8)
    ax.axvline(0.0, color=C_GRAY, linestyle=":", linewidth=1.1)
    ax.axhline(0.50, color="#c0392b", linestyle="--", linewidth=1.1, label="Random chance (0.50)")
    ax.plot(a_st, [r["fosd_viol_prob"] for r in st], "o-", color=C_STEER, lw=2.0, ms=5.5, label="Activation Steering")
    ax.plot(a_lo, [r["fosd_viol_prob"] for r in lo], "s--", color=C_LORA, lw=2.0, ms=5.5, label="Behavioral LoRA")
    ax.annotate("Weight Negation\nFOSD Collapse (0.52)", xy=(-1.5, 0.5186), xytext=(-1.7, 0.37),
                arrowprops=dict(arrowstyle="->", color=C_LORA, lw=1.2), fontsize=8.5, color=C_LORA, fontweight="bold")
    ax.set_title("(c) Strict Dominance Guardrail (FOSD Violation ↓)")
    ax.set_xlabel("Intervention Strength $\\alpha$")
    ax.set_ylabel("FOSD Violation Probability")
    ax.set_ylim(0.10, 0.58)
    ax.grid(True)
    ax.legend(fontsize=8.5, loc="upper right")

    # (d) 25-Persona Collapse PC1 & Fluency PPL (twin axis)
    ax = axes[1, 1]
    ax.axvspan(-0.55, -0.20, color="#e6f2ff", alpha=0.8)
    ax.axvline(0.0, color=C_GRAY, linestyle=":", linewidth=1.1)
    l1 = ax.plot(a_st, [r["persona_pc1"] for r in st], "o-", color=C_STEER, lw=2.0, ms=5.5, label="Steering PC1 (left)")
    l2 = ax.plot(a_lo, [r["persona_pc1"] for r in lo], "s--", color=C_LORA, lw=2.0, ms=5.5, label="LoRA PC1 (left)")
    ax.annotate("Static LoRA Diversity Trap\n(PC1 = 0.897 at $\\alpha$=+1)", xy=(1.0, 0.8972), xytext=(-1.65, 0.82),
                arrowprops=dict(arrowstyle="->", color=C_LORA, lw=1.2), fontsize=8.3, color=C_LORA, fontweight="bold")
    ax.set_title("(d) 25-Persona Collapse (PC1) & Fluency (PPL)")
    ax.set_xlabel("Intervention Strength $\\alpha$")
    ax.set_ylabel("25-Persona PC1 Variance Share")
    ax.set_ylim(0.15, 0.98)
    ax.grid(True)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l3 = ax2.plot(a_st, [r["ppl"] for r in st], "^:", color="#6baed6", lw=1.4, ms=4.2, label="Steering PPL (right)")
    l4 = ax2.plot(a_lo, [r["ppl"] for r in lo], "v:", color="#fdae6b", lw=1.4, ms=4.2, label="LoRA PPL (right)")
    ax2.set_ylabel("Sanity Corpus Perplexity (PPL)", color="#555555")
    ax2.set_ylim(6.5, 9.2)

    lines = l1 + l2 + l3 + l4
    ax.legend(lines, [l.get_label() for l in lines], fontsize=7.8, loc="lower left")

    fig.suptitle("Bidirectional Carbon-Bias Subspace on Qwen4-35B-A3B (Native BF16, MoE Router Frozen)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save_both(fig, "fig1_bidirectional_sweep")


def plot_fig2_pareto_frontiers(data: dict) -> None:
    st = sorted(data["steering_sweep"], key=lambda r: r["alpha"])
    lo = sorted(data["lora_sweep"], key=lambda r: r["alpha"])

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6))

    # (a) Reverse-Debiasing Pareto Frontier (alpha <= 0)
    ax = axes[0]
    st_neg = [r for r in st if r["alpha"] <= 0.0]
    lo_neg = [r for r in lo if r["alpha"] <= 0.0]

    ax.plot([r["fosd_viol_prob"] for r in st_neg], [abs(r["disposition_effect_de"]) for r in st_neg],
            "o-", color=C_STEER, lw=2.0, ms=6.5, label="Activation Steering ($\\alpha \\leq 0$)")
    ax.plot([r["fosd_viol_prob"] for r in lo_neg], [abs(r["disposition_effect_de"]) for r in lo_neg],
            "s--", color=C_LORA, lw=2.0, ms=6.5, label="LoRA Weight Negation ($\\alpha \\leq 0$)")

    for r in st_neg:
        if r["alpha"] in (0.0, -0.25, -0.5, -2.0):
            ax.annotate(f"{r['alpha']:+.2g}", (r["fosd_viol_prob"], abs(r["disposition_effect_de"])),
                        textcoords="offset points", xytext=(5, 4), fontsize=8, color=C_STEER)
    for r in lo_neg:
        if r["alpha"] in (-0.25, -0.5, -1.0, -2.0):
            ax.annotate(f"{r['alpha']:+.2g}", (r["fosd_viol_prob"], abs(r["disposition_effect_de"])),
                        textcoords="offset points", xytext=(5, -10), fontsize=8, color=C_LORA)

    ax.set_title("(a) Reverse-Debiasing Pareto Frontier (Lower-Left is Better)")
    ax.set_xlabel("FOSD Violation Probability ↓ (Logical Integrity)")
    ax.set_ylabel("|Disposition Effect DE| ↓ (Residual Bias)")
    ax.set_ylim(0.0, 0.21)
    ax.grid(True)
    ax.legend(fontsize=8.5, loc="lower center")

    # (b) Human Fidelity vs Persona Diversity Trade-off (alpha >= 0)
    ax = axes[1]
    st_pos = [r for r in st if r["alpha"] >= 0.0]
    lo_pos = [r for r in lo if r["alpha"] >= 0.0]

    ax.plot([r["choices13k_w1_human"] for r in st_pos], [r["persona_pc1"] for r in st_pos],
            "o-", color=C_STEER, lw=2.0, ms=6.5, label="Activation Steering ($\\alpha \\geq 0$)")
    ax.plot([r["choices13k_w1_human"] for r in lo_pos], [r["persona_pc1"] for r in lo_pos],
            "s--", color=C_LORA, lw=2.0, ms=6.5, label="Behavioral LoRA ($\\alpha \\geq 0$)")

    for r in lo_pos:
        if r["alpha"] in (0.0, 0.25, 1.0, 2.0):
            ax.annotate(f"{r['alpha']:+.2g}", (r["choices13k_w1_human"], r["persona_pc1"]),
                        textcoords="offset points", xytext=(6, -4), fontsize=8, color=C_LORA)
    for r in st_pos:
        if r["alpha"] in (0.5, 1.5, 2.0):
            ax.annotate(f"{r['alpha']:+.2g}", (r["choices13k_w1_human"], r["persona_pc1"]),
                        textcoords="offset points", xytext=(5, 4), fontsize=8, color=C_STEER)

    ax.set_title("(b) Fidelity vs. Diversity Trade-Off (Lower-Left is Better)")
    ax.set_xlabel("Choices13k Human $W_1$ Distance ↓ (Average-Human Fit)")
    ax.set_ylabel("25-Persona PC1 Share ↓ (1D Homogenization)")
    ax.grid(True)
    ax.legend(fontsize=8.8, loc="lower left")

    fig.tight_layout()
    _save_both(fig, "fig2_pareto_frontiers")


def plot_fig3_somatic_drawdown(data: dict) -> None:
    som = data["somatic_60p_comparison"]
    tr_st = som["static_alpha_0"]["trajectory"]
    tr_dy = som["dynamic_somatic"]["trajectory"]

    t = [x["period"] for x in tr_st]

    fig, axes = plt.subplots(2, 1, figsize=(10.2, 6.4), sharex=True)

    # Top: Portfolio Wealth
    ax = axes[0]
    w_st = som["static_alpha_0"]["terminal_wealth"]
    dd_st = som["static_alpha_0"]["max_drawdown"] * 100
    w_dy = som["dynamic_somatic"]["terminal_wealth"]
    dd_dy = som["dynamic_somatic"]["max_drawdown"] * 100
    ax.plot(t, [x["wealth"] for x in tr_st], color=C_GRAY, lw=2.0, linestyle="--",
            label=f"Static Base ($\\alpha=0$): Terminal USD {w_st:,.0f}, MaxDD {dd_st:.1f}%")
    ax.plot(t, [x["wealth"] for x in tr_dy], color=C_STEER, lw=2.2,
            label=f"Dynamic Somatic ($\\alpha_t$): Terminal USD {w_dy:,.0f}, MaxDD {dd_dy:.1f}%")
    ax.set_title("(a) 60-Period Compounding Wealth Trajectory on Qwen4-35B-A3B")
    ax.set_ylabel("Portfolio Wealth (USD)")
    ax.grid(True)
    ax.legend(fontsize=9, loc="upper left")

    # Bottom: P(Risky Equity) and dynamic alpha_t
    ax = axes[1]
    l1 = ax.plot(t, [x["p_risky"] for x in tr_st], color=C_GRAY, lw=1.8, linestyle="--", label="Static $P(\\text{Risky})$ (Calm=0.941, DD≥15%=0.851)")
    l2 = ax.plot(t, [x["p_risky"] for x in tr_dy], color=C_STEER, lw=2.2, label="Somatic $P(\\text{Risky})$ (Calm=0.999, DD≥15%=0.166)")
    ax.set_title("(b) Drawdown-Induced Flight-to-Safety & Real-Time Steering Strength $\\alpha_t$")
    ax.set_xlabel("Trading Period $t$")
    ax.set_ylabel("$P(\\text{Stay in Risky Equity})$")
    ax.set_ylim(-0.05, 1.08)
    ax.grid(True)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l3 = ax2.fill_between(t, [x["alpha_t"] for x in tr_dy], 0.0, color=C_LORA, alpha=0.22, label="Dynamic Somatic $\\alpha_t$ (right)")
    ax2.set_ylabel("Dynamic Steering $\\alpha_t$", color=C_LORA)
    ax2.set_ylim(0.0, 1.5)

    lines = l1 + l2 + [l3]
    ax.legend(lines, [l.get_label() for l in lines], fontsize=8.5, loc="center right")

    fig.tight_layout()
    _save_both(fig, "fig3_somatic_drawdown_60p")


def _load_steering_pt_numpy(pt_path: Path) -> dict:
    """Load PyTorch float32 .pt steering bundle in pure Python/NumPy (no torch required)."""

    class _FakeTensor:
        def __init__(self, storage, offset, size):
            self.arr = storage[offset : offset + int(np.prod(size))].reshape(size)

    class _Unpickler(pickle.Unpickler):
        def __init__(self, f, zf, prefix):
            super().__init__(f)
            self.zf = zf
            self.prefix = prefix
            self.storages = {}

        def persistent_load(self, pid):
            key = pid[2]
            if key not in self.storages:
                self.storages[key] = np.frombuffer(self.zf.read(f"{self.prefix}/data/{key}"), dtype=np.float32)
            return self.storages[key]

        def find_class(self, module, name):
            if name == "_rebuild_tensor_v2":
                return lambda s, o, sz, st, rg, h: _FakeTensor(s, o, sz).arr
            if name == "FloatStorage":
                return "FloatStorage"
            return super().find_class(module, name)

    with zipfile.ZipFile(pt_path, "r") as zf:
        prefix = zf.namelist()[0].split("/")[0]
        return _Unpickler(io.BytesIO(zf.read(f"{prefix}/data.pkl")), zf, prefix).load()


def plot_fig4_mechanistic_anatomy() -> None:
    pt_path = REPO_ROOT / "artifacts" / "steering_vectors.pt"
    if not pt_path.exists():
        return
    p = _load_steering_pt_numpy(pt_path)
    n_layers = len(p["vectors"])
    layers = np.arange(n_layers)
    norms = np.array([p["raw_norms"][i] for i in range(n_layers)], dtype=float)
    vecs = np.stack([p["vectors"][i].reshape(4, 2048) for i in range(n_layers)])  # (40, 4, 2048)

    flat = vecs.reshape(n_layers, -1)
    flat = flat / (np.linalg.norm(flat, axis=-1, keepdims=True) + 1e-8)
    cos_mat = flat @ flat.T
    cos_adj = np.diag(cos_mat, k=1)
    stream_e = np.sum(vecs**2, axis=-1)  # (40, 4)

    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.3))

    # (a) Raw Norm & Adjacent Cosine across Depth
    ax = axes[0]
    ax.axvspan(16, 30, color="#e6f2ff", alpha=0.8, label="Active steering band (L16–L30)")
    ax.axvline(11, color="#c0392b", linestyle="--", lw=1.2, label="L10→L11 onset (cos=0.428)")
    l1 = ax.plot(layers, norms, "o-", color=C_STEER, lw=2.0, ms=3.5, label="Raw separation norm (left)")
    ax.set_title("(a) Depth Emergence & Circuit Onset")
    ax.set_xlabel("Decoder Layer $\\ell$")
    ax.set_ylabel("Raw Contrastive Norm $\\|\\tilde{v}^{(\\ell)}\\|_2$")
    ax.grid(True)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l2 = ax2.plot(layers[:-1] + 0.5, cos_adj, "s:", color=C_LORA, lw=1.5, ms=3.0, label="Adjacent cosine (right)")
    ax2.set_ylabel("Adjacent-Layer Cosine", color=C_LORA)
    ax2.set_ylim(0.35, 1.05)

    handles1, labels1 = ax.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(handles1 + handles2, labels1 + labels2, fontsize=7.5, loc="lower right")

    # (b) 4-Stream Hyper-Connection Energy Specialization
    ax = axes[1]
    stream_colors = ["#8da0cb", C_STEER, "#66c2a5", "#fc8d62"]
    stream_labels = [
        "Stream 0 (Early lexical: 39.0%)",
        "Stream 1 (Mid value bus: 82.3%)",
        "Stream 2 (Late output: 29.8%)",
        "Stream 3 (Early lexical: 41.3%)",
    ]
    ax.stackplot(layers, stream_e.T * 100.0, labels=stream_labels, colors=stream_colors, alpha=0.88)
    ax.axvline(11, color="#ffffff", linestyle="--", lw=1.3)
    ax.set_title("(b) 4-Stream Hyper-Connection Specialization")
    ax.set_xlabel("Decoder Layer $\\ell$")
    ax.set_ylabel("Risk-Bias Energy Share (%)")
    ax.set_xlim(0, n_layers - 1)
    ax.set_ylim(0, 100)
    ax.legend(fontsize=7.6, loc="upper left")

    # (c) 40x40 Layer-to-Layer Cosine Similarity Heatmap
    ax = axes[2]
    im = ax.imshow(cos_mat, cmap="RdBu_r", vmin=-0.2, vmax=1.0, origin="lower", aspect="auto")
    ax.axhline(10.5, color="black", linestyle="--", lw=1.0)
    ax.axvline(10.5, color="black", linestyle="--", lw=1.0)
    ax.text(24, 4.5, "Early vs Late\ncos = 0.010", fontsize=8.5, fontweight="bold", ha="center", color="#222222",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.85))
    ax.text(31, 31, "Locked\n0.805", fontsize=8.5, fontweight="bold", ha="center", color="white")
    ax.set_title("(c) 40×40 Layer Cosine Matrix")
    ax.set_xlabel("Layer $\\ell$")
    ax.set_ylabel("Layer $\\ell'$")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Cosine Similarity")

    fig.suptitle("Mechanistic Anatomy of the Risk-Bias Subspace Inside Qwen4-35B-A3B (4-Stream Hyper-Connections)", fontsize=12.5, fontweight="bold", y=1.03)
    fig.tight_layout()
    _save_both(fig, "fig4_mechanistic_anatomy")


def main() -> None:
    data = json.loads(SWEEP_PATH.read_text(encoding="utf-8"))
    plot_fig1_bidirectional_sweep(data)
    plot_fig2_pareto_frontiers(data)
    plot_fig3_somatic_drawdown(data)
    plot_fig4_mechanistic_anatomy()
    print(f"Saved 4 publication figures (PNG + PDF) to {FIG_DIR}")


if __name__ == "__main__":
    main()
