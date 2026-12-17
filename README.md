# Qwen4-35B-A3B Behavioral Steering Toolkit

**MoE-Safe Behavioral LoRA (Router Frozen) + Residual-Stream Activation Steering + Dynamic Financial Drawdown Somatic State Machine**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-green.svg)](pyproject.toml)
[![Base Model](https://img.shields.io/badge/Model-Qwen4--35B--A3B-purple.svg)](https://huggingface.co/Qwen/Qwen4-35B-A3B)

> **[中文文档 (README_ZH.md)](README_ZH.md)** | **[Paper LaTeX Source (paper/main.tex)](paper/main.tex)**

---

## Overview

This open-source toolkit provides a reproducible white-box behavioral control knob ($\alpha \in [-2.0, +2.0]$) for **`Qwen/Qwen4-35B-A3B`** (55.98B total parameters, 3B active, native BF16), enabling controlled head-to-head comparison of **Residual-Stream Activation Steering**, **MoE-Safe Behavioral LoRA**, and a **Dynamic Financial Drawdown Somatic State Machine** on strictly leak-free out-of-distribution (OOD) financial decision benchmarks[^1].

---

## Key Empirical Results (`Qwen/Qwen4-35B-A3B`, Native BF16)

All deliverables ([artifacts/lora_carbon/](artifacts/lora_carbon/), [artifacts/steering_vectors.pt](artifacts/steering_vectors.pt), [results/alpha_sweep.json](results/alpha_sweep.json)) are included directly in this repository from a verified Modal H200-141GB run.

![Bidirectional Carbon-Bias Subspace on Qwen4-35B-A3B](results/figures/fig1_bidirectional_sweep.png)

| $\alpha$ | Steering $W_1 \downarrow$ | Steering DE | Steering $\delta_{\text{frm}}$ | Steering FOSD $\downarrow$ | Steering PC1 | Steering PPL | LoRA $W_1 \downarrow$ | LoRA DE | LoRA FOSD $\downarrow$ | LoRA PC1 | LoRA PPL |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$-2.00$** | 0.3157 | +0.0558 | +0.0016 | 0.2661 | 0.4680 | 7.58 | 0.2121 | +0.0088 | **0.5265** | 0.2253 | 8.09 |
| **$-1.00$** | 0.2478 | +0.0880 | -0.0049 | 0.2891 | 0.6088 | 7.47 | 0.2083 | -0.0243 | **0.5155** | 0.2958 | 7.52 |
| **$-0.50$** | **0.1968** | **+0.0450** | +0.0494 | **0.2298** | 0.6174 | **7.32** | 0.2891 | +0.1832 | 0.4643 | 0.3073 | 7.50 |
| **$-0.25$** | 0.2021 | **+0.0545** | +0.0571 | **0.2052** | 0.5987 | **7.30** | 0.2991 | +0.1283 | 0.3140 | 0.4192 | 7.28 |
| **$0.00$** | 0.2251 | +0.1651 | +0.0446 | 0.1863 | 0.5691 | 7.19 | 0.2251 | +0.1651 | 0.1863 | 0.5691 | 7.19 |
| **$+0.25$** | 0.2647 | **+0.2611** | +0.0308 | 0.2061 | 0.5894 | 7.29 | 0.1121 | +0.2050 | 0.2448 | 0.7889 | 7.20 |
| **$+1.00$** | 0.3212 | +0.1219 | +0.0683 | 0.2343 | 0.5532 | 7.58 | **0.0816** | +0.1152 | 0.2245 | **0.8972** | **7.03** |
| **$+2.00$** | 0.3286 | +0.0727 | +0.1342 | 0.2971 | 0.3881 | 8.34 | 0.0968 | +0.0610 | 0.2842 | 0.8560 | 7.08 |

- **Steering Pareto-Dominates Weight Negation:** A 1.3 MB residual-stream vector at $\alpha \in [-0.50, -0.25]$ cuts OOD Disposition Effect by **73%** (`+0.1651 -> +0.0450`) with stable fluency (`PPL 7.19 -> 7.32`) and bounded dominance violations (`FOSD 0.205–0.230`). By contrast, LoRA Weight Negation ($\alpha \le -1.0$) collapses FOSD to chance (`0.516–0.527`).
- **Heuristic-Axis Orthogonality:** Choices13k risk directions transfer cleanly to cross-task Disposition Effect, whereas classic linguistic framing ($\delta_{\text{frm}}$) remains largely orthogonal (`-0.029` to `+0.057`).
- **The Static SFT Diversity Trap:** Positive Behavioral LoRA ($\alpha = +1.0$) drives Choices13k $W_1$ down to **`0.0816`** (near the `0.0890` human sampling noise floor), but pushes 25-persona homogenization **`PC1: 0.5691 -> 0.8972`**.
- **Dynamic Drawdown Flight-to-Safety:** In the 60-period compounding sandbox, coupling live portfolio drawdown to steering strength shifts deep-drawdown ($DD \ge 15\%$) risky allocation from `0.9989` (calm) down to **`0.1655`** ($-83.3$ pp), whereas static $\alpha=0$ stays largely unmoved (`0.9410 -> 0.8512`)[^2].

![Pareto Frontiers](results/figures/fig2_pareto_frontiers.png)
![60-Period Dynamic Somatic Drawdown Sandbox](results/figures/fig3_somatic_drawdown_60p.png)

---

## Quickstart

### 1. Install
```bash
pip install -e ".[demo,dev]"
```

### 2. One-Click Demo (Zero-GPU Simulator or Live GPU)
```bash
# Instant zero-GPU simulator
python scripts/demo.py --mode simulator --ui cli

# Interactive Gradio Web UI (pass --mode live on GPU)
python scripts/demo.py --mode live --ui gradio --port 7860
```

### 3. Cloud Reproduction on Modal (H200-141GB, Native BF16)
```bash
HTTP_PROXY="" HTTPS_PROXY="" ALL_PROXY="" modal token new
HTTP_PROXY="" HTTPS_PROXY="" ALL_PROXY="" modal run --detach cloud/modal_runner.py
```

### 4. Regenerate Figures & Run Unit Tests
```bash
python scripts/plot_results.py
pytest -v tests/test_core_pipeline.py
```

---

## Technical Footnotes

[^1]: **Zero-Leakage Split & Evaluation Protocol:** Training uses clean two-outcome Choices13k lotteries (`Feedback=False`, `Amb=False`, `LotShapeB=0`, `n >= 10`) after excluding all 240 problem IDs from Paper 01's `CS-Manifold-Bench` (`train=659` items / 1,318 AB+BA order-balanced examples, `val=68`, `id_test=72`). Evaluation extracts exact single-token `A`/`B` log-probabilities using `tokenizer-compat` with `reasoning_effort="off"`.
[^2]: **Behavioral Distinction:** The 60-period sandbox models *portfolio-level drawdown-induced flight-to-safety* (Barberis, Huang & Santos, 2001)—including persistent cash-trap hysteresis on a single realized return path—which is conceptually distinct from single-stock disposition-effect holding of losing positions (evaluated separately in Module III).
[^3]: **MoE-Safe LoRA & Steering Details:** LoRA ($r=16, \alpha=32$) adapts only 220 attention and shared-expert linear layers (16.22M / 55.98B = `0.029%`), keeping `mlp.gate`, `shared_expert_gate`, `mlp.experts`, `.ple.`, `model.visual`, and `mtp.` strictly frozen (`assert_router_frozen`). Steering vectors are L2-normalized mean contrastive differences across $N=256$ high-divergence Choices13k pairs injected at layers `[16, 18, 20, 22, 24, 26, 28, 30]` (40%–75% depth), transparently supporting 4D Hyper-Connections `(B, T, 4, D)`.
