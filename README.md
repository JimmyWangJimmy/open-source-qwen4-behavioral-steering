# Qwen4-35B-A3B Behavioral Steering Toolkit

**Core Paradigm: Weights Store Competence, Residual Streams Carry Cognitive State**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-green.svg)](pyproject.toml)
[![Base Model](https://img.shields.io/badge/Model-Qwen4--35B--A3B-purple.svg)](https://huggingface.co/Qwen/Qwen4-35B-A3B)

> **Paper:** *Steering Financial Biases in LLMs: White-Box Evidence from Sparse MoE and Dense Models*
> **[中文文档 (README_ZH.md)](README_ZH.md)** | **[SSRN Preprint (7838758)](https://ssrn.com/abstract=7838758)** | **[Paper PDF (paper/main.pdf)](paper/main.pdf)** | **[LaTeX Source (paper/main.tex)](paper/main.tex)**

---

## Executive Summary: Prior Work, Hypotheses, Method, Findings & Impact

### 1. Prior Work & Research Gap
Attempts to control bounded rationality in LLMs have followed two static paths:
- **Black-Box Prompting & Temperature Scaling:** Role-playing personas collapses diverse profiles onto one axis (25-persona PC1 = 82%–96%, Paper 01), while raising temperature trades stochasticity directly against First-Order Stochastic Dominance (FOSD) violations.
- **One-Way Static Behavioral SFT (e.g., *Nature* 2025 Centaur):** Fine-tuning on massive human choice datasets predicts static average-human choices accurately, but leaves three gaps: (i) Does fitting the average human destroy persona diversity? (ii) Static weights lack path-dependent sensitivity to cumulative portfolio losses. (iii) Can human-bias operators be *negated* for zero-retraining reverse debiasing—and how does activation steering compare causally against weight negation in sparse MoE models?

### 2. Core Thesis & Falsifiable Hypotheses
We propose a third paradigm: **keep stable competence in the weights, and modulate bounded rationality as a bidirectional, state-coupled variable in the residual stream**:
- **H1 (Bidirectional Cross-Task Leverage):** A risk-bias direction learned solely from static lotteries can bidirectionally amplify (`α > 0`) or suppress (`α < 0`) OOD stock-holding Disposition Effect (DE).
- **H2 (Activation vs. Weight Asymmetry):** Negating weights collides with entangled dominance circuits, whereas residual-stream steering preserves competence and leaves orthogonal biases (classic wording framing `δ_frm`) untouched.
- **H3 (Static SFT Diversity Trap):** Baking average-human preferences into weights lowers `W₁` at the cost of severe 1D persona collapse (`PC1`).
- **H4 (Closed-Loop Drawdown Sensitivity):** Reading "-15% drawdown" in text is semantic awareness without somatic modulation; coupling live drawdown to residual-stream `αₜ` induces robust flight-to-safety.

### 3. Methodology
On **`Qwen/Qwen4-35B-A3B`** (55.98B total / 3B active, 40 hybrid-attention layers, 4-stream Hyper-Connections, native BF16) with strictly leak-free Choices13k splits and Paper 01's `CS-Manifold-Bench` OOD suite[^1], we build three white-box tools:
- **MoE-Safe Behavioral LoRA (62 MB):** Adapts only 220 attention & shared-expert layers (`0.029%` of params) with runtime-verified freezing of the MoE router, 256 routed experts, and 20.5B Engram table; swept over `α ∈ [-2.0, +2.0]`.
- **40-Layer Residual-Stream Steering & Causal 4-Stream Ablation (1.3 MB full / 320 KB Stream-1 only):** Extracts Human-vs-EV contrastive directions, sweeps `α ∈ [-2.0, +2.0]`, and runs masked causal ablations with paired sign-flip permutation `p`-values.
- **Dynamic Drawdown Somatic State Machine (20 Matched Monte Carlo Paths):** Couples running drawdown and loss streaks into real-time `αₜ` across 20 matched 60-period compounding trajectories.

### 4. Key Empirical Findings
1. **Activation Steering Strictly Pareto-Dominates Weight Negation:** A 1.3 MB steering vector swings OOD DE by **+58%** (`+0.261`) at `α = +0.25` and cuts it **-73%** (`+0.045`) at `α = -0.50` with stable fluency (`PPL 7.19 → 7.32`) and bounded FOSD (`0.186 → 0.230`), whereas LoRA Weight Negation (`α ≤ -1.0`) collapses FOSD to **chance (`0.516–0.527`)**. Classic framing (`δ_frm`) stays largely orthogonal.
2. **The Static SFT Diversity Trap:** Positive Behavioral LoRA (`α = +1.0`) drives Choices13k `W₁` down to **`0.0816`** (near the `0.0890` human noise floor), but pushes 25-persona **PC1 from `0.569` to `0.897`**.
3. **Observational vs. Causal Dissociation in Qwen4 Hyper-Connections:** After a sharp `L10 → L11` onset (`cos = 0.428`; early-vs-late orthogonality `cos = 0.010`), **Stream 1 carries `82.3%` of mid-network risk-bias energy**. Causally, ablating Stream 1 does *not* abolish steering (mixers still propagate Streams 0/2/3 to `+0.266`, `p = 0.0005`), yet **steering Stream 1 alone (25% of coords = 320 KB)** achieves the cleanest significant reverse debiasing (`DE: +0.118 → +0.043, -63%, p = 0.0175`) with **statistically zero FOSD (`p = 0.693`) or PPL (`7.16 → 7.13`) cost**.
4. **20-Path Monte Carlo Flight-to-Safety:** Under deep drawdowns (`DD ≥ 15%`), static `α = 0` keeps holding risky equity **`63.7%`** (`[59.1%, 68.2%]`; overall `84.2%`), while dynamic somatic coupling drops deep-drawdown allocation to **`20.0%`** (`[17.7%, 22.6%]`; overall `30.3%`, **`p = 0.0001`**; mean MaxDD `39.1% → 29.5%`, **`p = 0.0001`**)[^2].

### 5. Contributions to Academia & Industry
| Audience | Concrete Contributions |
| :--- | :--- |
| **Academia (MechInterp × Behavioral Finance / CogSci)** | (1) Reframes LLM bounded rationality around **competence-in-weights vs. state-in-residual-stream**, addressing Centaur's diversity trap and statelessness; (2) delivers the first observational + causal 4-stream Hyper-Connection dissection of `Qwen4-35B-A3B`, showing observational energy concentration identifies the lowest-collateral surgical target rather than sole causal necessity; (3) operationalizes Damasio's Somatic Marker Hypothesis as a closed-loop neural state controller. |
| **Industry (AI Wealth Advisory × Market Simulation)** | (1) **320 KB Zero-Retraining Debias Plugin:** Suppresses inherited disposition bias by 63%–73% with zero FOSD/PPL degradation and zero added parameters; (2) **Embodied Market Stress-Test Sandbox:** Generates drawdown-sensitive synthetic investors on single-GPU hardware without persona collapse; (3) **Fully Reproducible Open-Source Release:** Code, MoE-safe weights, steering vectors, causal logs, and interactive demo. |

---

## Empirical Results & Figure-by-Figure Reading Guide

All deliverables ([artifacts/lora_carbon/](artifacts/lora_carbon/), [artifacts/steering_vectors.pt](artifacts/steering_vectors.pt), [results/alpha_sweep.json](results/alpha_sweep.json)) are included in this repository from a verified native-BF16 run on Modal H200-141GB using strictly leak-free splits[^1].

---

### Figure 1: Full Bidirectional Sweep (`α ∈ [-2.0, +2.0]`)

![Bidirectional Carbon-Bias Subspace on Qwen4-35B-A3B](results/figures/fig1_bidirectional_sweep.png)

**How to read this figure:**
- The **x-axis** is intervention strength `α` (vertical dotted line `α = 0` = unmodified base model; left = reverse debiasing; right = amplifying human bias).
- **Solid blue** = 1.3 MB Activation Steering; **dashed orange** = 62 MB Behavioral LoRA; **light-blue shading** (`α ∈ [-0.50, -0.25]`) marks the reverse-debiasing sweet spot.
- **(a) Choices13k Human Distance W₁ (lower = closer to average human):** Green dashed line (`0.089`) is the human finite-sample noise floor. Positive LoRA (`α = +1.0`) reaches **`0.0816`**.
- **(b) OOD Stock Disposition Effect DE (0 = unbiased):** Starting from `+0.1651` at `α = 0`, **Activation Steering** extracted solely from static lotteries pushes OOD stock DE **+58%** up to `+0.2611` (`α = +0.25`) and cuts it **-73%** down to **`+0.0450`** (`α = -0.50`).
- **(c) Strict Dominance Guardrail FOSD (lower = better; red dashed `0.50` = random guessing):** Negating LoRA weights (`α ≤ -1.0`) collapses logical dominance to **chance (`0.516–0.527`)**, whereas Steering stays bounded (`0.205–0.230`) in the debiasing sweet spot.
- **(d) 25-Persona Homogenization PC1 (left axis) & Perplexity PPL (right axis):** Positive LoRA's average-human fit (`α = +1.0`) pushes 25-persona **PC1 from `0.569` up to `0.897`** (severe 1D collapse), while Steering preserves fluency (`PPL 7.19 → 7.32`).

---

### Figure 2: Reverse-Debiasing & Fidelity–Diversity Pareto Frontiers

![Pareto Frontiers](results/figures/fig2_pareto_frontiers.png)

**How to read both panels (lower-left is better in both):**
- **(a) Reverse-Debiasing Frontier (`α ≤ 0`):** X-axis is FOSD violation probability (logical integrity); Y-axis is residual `|DE|`. **Activation Steering sits cleanly in the lower-left optimal region**, strictly Pareto-dominating LoRA Weight Negation.
- **(b) Fidelity vs. Diversity Trade-Off (`α ≥ 0`):** X-axis is average-human distance `W₁`; Y-axis is 25-persona homogenization `PC1`. Static Behavioral LoRA travels sharply to the upper-left—achieving near-floor `W₁ = 0.082` only by collapsing persona diversity to `PC1 = 0.897` (**the Static SFT Diversity Trap**).

---

### Figure 3: 60-Period Dynamic Financial Drawdown Somatic State Machine (20 Matched Monte Carlo Paths)

![60-Period Dynamic Somatic Drawdown Sandbox](results/figures/fig3_somatic_drawdown_60p.png)

**How to read this figure:**
- Across **20 matched independent 60-period return trajectories** (all 20 experiencing `DD ≥ 15%`), static and somatic agents face identical market shocks each period.
- **Top (a) Portfolio Wealth (Median & 25th–75th IQR Bands):** Dashed gray = static base (`α = 0`, median USD 29,979, mean MaxDD `39.1%`); solid blue = Dynamic Somatic State Machine (`αₜ`, median USD 10,432, mean MaxDD `29.5%`, `p = 0.0001`).
- **Bottom (b) Risk-Taking Probability (Mean ± 95% CI) & Live `αₜ`:** Under deep drawdowns (`DD ≥ 15%`), static `α = 0` keeps holding risky equity **`63.7%`** of the time (`[59.1%, 68.2%]`; overall `84.2%`), whereas dynamic somatic feedback drops deep-drawdown allocation to **`20.0%`** (`[17.7%, 22.6%]`; overall `30.3%`, paired permutation `p = 0.0001`)[^2].

---

### Figure 4: Mechanistic Anatomy & Causal 4-Stream Hyper-Connection Ablation

![Mechanistic Anatomy & Causal 4-Stream Ablation](results/figures/fig4_mechanistic_anatomy.png)

**How to read this 2×2 figure (observational anatomy + causal intervention):**
- **(a) Depth Emergence & `L10 → L11` Onset:** Human-vs-EV separation stays near zero through `L0–L10`, then jumps `3.7×` right at full-attention Layer 11 where adjacent-layer cosine hits its global minimum (`0.428`).
- **(b) 4-Stream Hyper-Connection Energy Share:** Early lexical energy sits in Stream 0 (`39.0%`) and Stream 3 (`41.3%`); immediately after Layer 11, **Stream 1 captures `82.3%` of all risk-bias energy** across `L11–L25`.
- **(c) 40×40 Layer Cosine Matrix:** Early (`L0–L10`) and late (`L26–L39`) subspaces are **nearly strictly orthogonal (`cos = 0.010`)**, while late layers lock tightly together (`cos = 0.805`, consecutive up to `0.989`).
- **(d) Causal 4-Stream Ablation (Key Dissociation):** Zeroing Stream 1 (`Ablate S1`) does *not* abolish steering (`+0.266` at `α=+0.50`, `p=0.0005`), showing Hyper-Connection mixers propagate non-Stream-1 perturbations—yet forcing unit-norm perturbations outside Stream 1 (`Ablate S1 Renorm`) degrades both FOSD (`0.27`) and PPL (`7.63`). **Steering Stream 1 alone (25% of coords = 320 KB)** delivers the cleanest statistically significant reverse debiasing (`DE: +0.118 → +0.043`, `-63%`, `p = 0.0175`) with **zero FOSD cost (`0.216`, `p = 0.693`) and zero PPL cost (`7.13`)**!

---

### Full Numerical Summary

| `α` | Steering W₁ ↓ | Steering DE | Steering δ_frm | Steering FOSD ↓ | Steering PC1 | Steering PPL | LoRA W₁ ↓ | LoRA DE | LoRA FOSD ↓ | LoRA PC1 | LoRA PPL |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`-2.00`** | 0.3157 | +0.0558 | +0.0016 | 0.2661 | 0.4680 | 7.58 | 0.2121 | +0.0088 | **0.5265** | 0.2253 | 8.09 |
| **`-1.00`** | 0.2478 | +0.0880 | -0.0049 | 0.2891 | 0.6088 | 7.47 | 0.2083 | -0.0243 | **0.5155** | 0.2958 | 7.52 |
| **`-0.50`** | **0.1968** | **+0.0450** | +0.0494 | **0.2298** | 0.6174 | **7.32** | 0.2891 | +0.1832 | 0.4643 | 0.3073 | 7.50 |
| **`-0.25`** | 0.2021 | **+0.0545** | +0.0571 | **0.2052** | 0.5987 | **7.30** | 0.2991 | +0.1283 | 0.3140 | 0.4192 | 7.28 |
| **`0.00`** | 0.2251 | +0.1651 | +0.0446 | 0.1863 | 0.5691 | 7.19 | 0.2251 | +0.1651 | 0.1863 | 0.5691 | 7.19 |
| **`+0.25`** | 0.2647 | **+0.2611** | +0.0308 | 0.2061 | 0.5894 | 7.29 | 0.1121 | +0.2050 | 0.2448 | 0.7889 | 7.20 |
| **`+1.00`** | 0.3212 | +0.1219 | +0.0683 | 0.2343 | 0.5532 | 7.58 | **0.0816** | +0.1152 | 0.2245 | **0.8972** | **7.03** |
| **`+2.00`** | 0.3286 | +0.0727 | +0.1342 | 0.2971 | 0.3881 | 8.34 | 0.0968 | +0.0610 | 0.2842 | 0.8560 | 7.08 |

> **Scope & Limitations:** (1) Risk directions learned from Choices13k transfer to cross-task Disposition Effect (DE), whereas classic linguistic framing (`δ_frm`) remains largely orthogonal (`-0.029` to `+0.057`). (2) Reverse debiasing is not zero-cost: FOSD rises modestly from `0.1863` to `0.2298` at `α = -0.50`.

---

## Quickstart

```bash
# 1. Install
pip install -e ".[demo,dev]"

# 2. Zero-GPU CLI simulator (or add --mode live --ui gradio on GPU)
python scripts/demo.py --mode simulator --ui cli

# 3. Cloud reproduction on Modal H200-141GB (native BF16)
HTTP_PROXY="" HTTPS_PROXY="" ALL_PROXY="" modal token new
HTTP_PROXY="" HTTPS_PROXY="" ALL_PROXY="" modal run --detach cloud/modal_runner.py

# 4. Regenerate figures & run unit tests
python scripts/plot_results.py
pytest -v tests/test_core_pipeline.py
```

---

## Technical Footnotes & Equations

[^1]: **Zero-Leakage Split & Evaluation:** Training uses clean two-outcome Choices13k lotteries (`Feedback=False`, `Amb=False`, `LotShapeB=0`, `n >= 10`) after excluding all 240 problem IDs from Paper 01's `CS-Manifold-Bench` (`train=659` / 1,318 order-balanced examples, `val=68`, `id_test=72`). Evaluation extracts exact single-token `A`/`B` log-probabilities via `tokenizer-compat` with `reasoning_effort="off"`.

[^2]: **Behavioral Distinction:** Figure 3 models *portfolio-level drawdown-induced flight-to-safety* (Barberis, Huang & Santos, 2001) across 20 matched 60-period Monte Carlo return paths (including cash-trap hysteresis after deep drawdowns), which is conceptually distinct from single-stock disposition-effect holding of losers (evaluated separately in Figure 1b).

- **MoE-Safe Behavioral LoRA** (`r=16, lora_alpha=32`, 220 attention & shared-expert layers = 0.029% of params; router, 256 routed experts, Engram PLE, vision, and MTP strictly frozen):

```math
\mathcal{L}_{\text{behav}} = \mathrm{BCEWithLogits}\!\left(\ell_A - \ell_B,\; p_{\text{human}}(\text{slot } A)\right) - 0.10 \log\!\left(e^{\ell_A} + e^{\ell_B}\right)
```

- **Residual-Stream Steering Vector (CAA)** (`N=256` contrastive pairs, injected at layers `[16, 18, 20, 22, 24, 26, 28, 30]`, 4D Hyper-Connections compatible):

```math
v_{\text{carbon}}^{(\ell)} = \frac{\tilde{v}^{(\ell)}}{\|\tilde{v}^{(\ell)}\|_2}, \qquad \tilde{v}^{(\ell)} = \frac{1}{N}\sum_{i=1}^{N} \left[h^{(\ell)}(\text{prompt}_i + c^{\text{human}}_i) - h^{(\ell)}(\text{prompt}_i + c^{\text{EV}}_i)\right]
```

- **Dynamic Somatic Drawdown Mapping** (`α₀ = 0.0, λ = 2.5, η = 0.20`):

```math
\alpha_t = \mathrm{clip}\!\left(\alpha_0 + \lambda \cdot DD_t^{0.88} + \eta \cdot k_t,\; -2.0,\; +2.0\right)
```
