"""Generate publication-quality Figure 5: Prompt Debiasing Paradox, Cross-Family Dense OLMo-2-32B Replication, and Cross-Corpus Framing Geometry."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
MANUSCRIPT_FIG_DIR = REPO_ROOT.parent / "paper-02-bounded-degradation-mechanisms" / "manuscript" / "figures"
OUT_DIR = REPO_ROOT / "results" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MANUSCRIPT_FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})


def main() -> None:
    d_qwen = json.loads((REPO_ROOT / "results" / "dss_prompt_and_multiaxis.json").read_text())
    d_olmo = json.loads((REPO_ROOT / "results" / "olmo2_32b_dense_replication.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.35), constrained_layout=False)
    plt.subplots_adjust(left=0.055, right=0.985, top=0.80, bottom=0.25, wspace=0.28)

    fig.suptitle(
        "Prompt Debiasing Paradox, Cross-Family Dense Replication (OLMo-2-32B), and Cross-Corpus Framing Convergence",
        fontsize=11.0,
        fontweight="bold",
        y=0.96,
    )

    # -------------------------------------------------------------------------
    # Panel (a): Prompt Debiasing Paradox & Synergy on Qwen4-35B-A3B
    # -------------------------------------------------------------------------
    ax = axes[0]
    p_data = d_qwen["exp1a_prompt_vs_steering"]
    labels = ["Base\n(P0)", "Rational\n(P1)", "Anti-Bias\n(P2)", "Stream 1\n(320 KB)", "P2 +\nStream 1"]
    keys = ["P0_base", "P1_rational_ev", "P2_antidebias", "S1_only_neg050", "P2_plus_S1_neg050"]
    de_vals = [p_data[k]["metrics"]["disposition_effect_de"] for k in keys]
    nar_vals = [p_data[k]["metrics"]["narrative_framing"] for k in keys]
    fosd_vals = [p_data[k]["metrics"]["fosd_viol_prob"] for k in keys]

    x = np.arange(len(labels))
    w = 0.27
    b1 = ax.bar(x - w, de_vals, width=w, color="#1f6feb", edgecolor="white", label="Disposition Effect (DE)")
    b2 = ax.bar(x, nar_vals, width=w, color="#d95f02", edgecolor="white", label="Narrative Framing (Nar)")
    b3 = ax.bar(x + w, fosd_vals, width=w, color="#6e7781", edgecolor="white", alpha=0.85, label="FOSD Violation")

    ax.axhline(0, color="#333333", linewidth=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylabel("Bias / Error Magnitude (Lower = Better)")
    ax.set_ylim(0, 0.50)
    ax.set_title("(a) Qwen4: Prompt Paradox vs. Stream 1", pad=8)
    ax.grid(axis="y", linestyle=":", alpha=0.4)

    # Clean non-overlapping value callouts for DE only (plus P2 Nar spike)
    de_annots = [".118", ".061", ".118\n(ns)", ".043\n(*)", ".045\n(†)"]
    for bar, txt in zip(b1, de_annots):
        ax.text(bar.get_x() + bar.get_width() * 0.42, bar.get_height() + 0.010, txt,
                ha="center", va="bottom", fontsize=6.2, color="#1f6feb", fontweight="bold")
    # Highlight 3.2x Narrative Framing explosion on P2
    ax.text(b2[2].get_x() + b2[2].get_width() / 2, b2[2].get_height() + 0.010, ".420\n(3.2×)",
            ha="center", va="bottom", fontsize=6.4, color="#b54700", fontweight="bold")

    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=7.2, columnspacing=0.9)

    # -------------------------------------------------------------------------
    # Panel (b): Cross-Family Dense Replication (AllenAI OLMo-2-32B, 64L Dense)
    # -------------------------------------------------------------------------
    ax = axes[1]
    alphas_str = sorted(d_olmo["steering_sweep"].keys(), key=float)
    alphas = np.array([float(a) for a in alphas_str])
    st_de = [d_olmo["steering_sweep"][a]["metrics"]["disposition_effect_de"] for a in alphas_str]
    st_frm = [d_olmo["steering_sweep"][a]["metrics"]["framing_delta_frm"] for a in alphas_str]
    st_fosd = [d_olmo["steering_sweep"][a]["metrics"]["fosd_viol_prob"] for a in alphas_str]
    lo_fosd = [d_olmo["lora_sweep"][a]["metrics"]["fosd_viol_prob"] for a in alphas_str]

    ax.plot(alphas, st_de, "-o", color="#1f6feb", linewidth=2.0, markersize=4.2, label="Steering DE (ρ=1.00)")
    ax.plot(alphas, st_frm, "-s", color="#2da44e", linewidth=1.8, markersize=3.8, label="Steering δ_frm (ρ=1.00)")
    ax.plot(alphas, st_fosd, "--^", color="#6e7781", linewidth=1.4, markersize=3.5, label="Steering FOSD")
    ax.plot(alphas, lo_fosd, "--D", color="#d95f02", linewidth=1.8, markersize=4.0, label="LoRA FOSD (Collapses)")

    ax.axhline(0.50, color="#cf222e", linestyle=":", linewidth=1.1)
    ax.axvline(0.0, color="#888888", linestyle=":", linewidth=0.8)
    ax.text(1.95, 0.508, "Chance (0.50)", ha="right", va="bottom", fontsize=6.8, color="#cf222e")
    ax.text(-1.50, 0.535, "Weight Negation\nFOSD = 0.526", ha="center", va="bottom", fontsize=6.6, color="#b54700", fontweight="bold")

    ax.set_xlabel("Intervention Strength α")
    ax.set_ylabel("Bias / FOSD Violation")
    ax.set_ylim(0.02, 0.61)
    ax.set_xlim(-2.15, 2.15)
    ax.set_title("(b) Dense OLMo-2-32B: Universal Law", pad=8)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=7.1, columnspacing=0.8)

    # -------------------------------------------------------------------------
    # Panel (c): Cross-Corpus Stream-1 Convergence (v_carbon vs v_framing on Qwen4)
    # -------------------------------------------------------------------------
    ax = axes[2]
    g = d_qwen["exp1b_framing_geometry"]
    c_mid = [v * 100 for v in g["carbon_stream_energy_bands"]["L11_L25"]]
    f_mid = [v * 100 for v in g["framing_stream_energy_bands"]["L11_L25"]]

    streams = ["Stream 0", "Stream 1", "Stream 2", "Stream 3"]
    xs = np.arange(4)
    ws = 0.35
    bc = ax.bar(xs - ws / 2, c_mid, width=ws, color="#1f6feb", edgecolor="white", label="v_carbon (Choices13k)")
    bf = ax.bar(xs + ws / 2, f_mid, width=ws, color="#8250df", edgecolor="white", label="v_framing (Synthetic)")

    for bar, val in zip(bc, c_mid):
        if val > 5:
            ax.text(bar.get_x() + bar.get_width() / 2 - 0.05, val + 1.5, f"{val:.1f}%",
                    ha="center", va="bottom", fontsize=6.6, color="#1f6feb", fontweight="bold")
    for bar, val in zip(bf, f_mid):
        if val > 5:
            ax.text(bar.get_x() + bar.get_width() / 2 + 0.06, val + 1.5, f"{val:.1f}%",
                    ha="center", va="bottom", fontsize=6.6, color="#6639ba", fontweight="bold")

    ax.text(
        2.45, 72,
        "L16–L30 cos = +0.433\nv_framing steers DE:\n+0.029 (β=-1, p=.008)\n→ +0.252 (β=+1, p=.008)\nbut δ_frm stays ns (p>.07)",
        fontsize=6.8,
        ha="center",
        va="top",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f6f8fa", edgecolor="#d0d7de", linewidth=0.8),
    )

    ax.set_xticks(xs)
    ax.set_xticklabels(streams, fontsize=7.8)
    ax.set_ylabel("Mid-Network Energy Share L11–L25 (%)")
    ax.set_ylim(0, 98)
    ax.set_title("(c) Qwen4: Cross-Corpus Stream-1 Hub", pad=8)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=7.2, columnspacing=0.8)

    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"fig5_cross_arch_and_prompts.{ext}")
        fig.savefig(MANUSCRIPT_FIG_DIR / f"fig5_cross_arch_and_prompts.{ext}")
    plt.close(fig)
    print("Saved fig5_cross_arch_and_prompts.{png,pdf} to results/figures and manuscript/figures!")


if __name__ == "__main__":
    main()
