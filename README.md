# Qwen4-35B-A3B Behavioral Steering Toolkit

**Bidirectional Behavioral Fine-Tuning (MoE-Safe QLoRA) + Residual-Stream Activation Steering + Dynamic Financial Drawdown Somatic State Machine**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-green.svg)](pyproject.toml)
[![Base Model](https://img.shields.io/badge/Model-Qwen4--35B--A3B-purple.svg)](https://huggingface.co/Qwen/Qwen4-35B-A3B)

> **[中文文档 (README_ZH.md)](README_ZH.md)**

---

## Overview

This open-source toolkit provides a **single-GPU / personal-PC friendly** white-box intervention framework for **`Qwen/Qwen4-35B-A3B`** (35B Engram-MoE backbone, 3B active parameters, 40 hybrid linear/full-attention layers) to study and control the **Bidirectional Carbon-Bias Subspace** ($\alpha \in [-2.0, +2.0]$):

- **$\alpha > 0$ (Carbonization / Bounded Rationality)**: Amplifies human-like Prospect Theory risk aversion, disposition effect (DE), and path-dependent drawdown panic.
- **$\alpha = 0$ (Base Model)**: Original `Qwen4-35B-A3B` baseline on Paper 01's `CS-Manifold-Bench`.
- **$\alpha < 0$ (Decarbonization / Reverse Debiasing)**: Systematically suppresses inherited behavioral biases (Disposition Effect, Framing $\delta_{\text{frm}}$) via weight negation ($\theta_0 - |\alpha|\Delta W_{\text{carbon}}$) or residual-stream steering ($h - |\alpha|v_{\text{carbon}}$) while monitoring First-Order Stochastic Dominance (FOSD) and Perplexity (PPL) phase-transition boundaries.

### Three Core Components

1. **MoE-Safe Behavioral QLoRA (`src/qwen4_behavioral_steering/lora_trainer.py`)**:
   - Fits exact human empirical choice probabilities on zero-leakage **Choices13k** (strictly excluding all 240 `CS-Manifold-Bench` test items) using soft A/B log-odds BCE loss with A/B slot order balancing.
   - **Strict MoE Router Protection**: Adapts **ONLY** language-model Attention (`self_attn.{q,k,v,o}_proj`, `linear_attn.{in_proj_qkv,out_proj}`) and Shared Expert (`mlp.shared_expert.{gate,up,down}_proj`). Strictly freezes the MoE Router (`mlp.gate`, `mlp.shared_expert_gate`), 256 Routed Experts (`mlp.experts`), 20.5B Engram n-gram PLE table (`.ple.`), Vision encoder (`model.visual`), and MTP head (`mtp.`), verified at runtime by `assert_router_frozen()`.
   - Supports zero-reload bidirectional Task Arithmetic via `set_lora_alpha_scale(peft_model, alpha)`.

2. **Residual-Stream Activation Steering (`src/qwen4_behavioral_steering/steering.py`)**:
   - Extracts Contrastive Activation Addition (CAA / RepE) directions $v_{\text{carbon}}^{(\ell)} = \mathbb{E}[h^{(\ell)}_{\text{human}}] - \mathbb{E}[h^{(\ell)}_{\text{EV}}]$ across all 40 layers, natively supporting Qwen4's Hyper-Connections (`hc_count=4`) tensor layout.
   - Injects $h^{(\ell)} \leftarrow h^{(\ell)} + \alpha v_{\text{carbon}}^{(\ell)}$ via PyTorch forward hooks with live `set_alpha(alpha_t)` control.

3. **Dynamic Financial Drawdown Somatic State Machine (`src/qwen4_behavioral_steering/somatic_state.py`)**:
   - Maps real-time portfolio drawdown $DD_t = 1 - W_t / W_{\max,t}$ and consecutive loss streaks $k_t$ to dynamic steering strength $\alpha_t = \text{clip}(\alpha_0 + \lambda \cdot DD_t^{0.88} + \eta \cdot k_t, -2, +2)$ inside a 60-period compounding trading sandbox.

---

## Repository Structure

```text
open-source-qwen4-behavioral-steering/
├── configs/qwen4_35b_a3b.yaml       # MoE-safe QLoRA, Steering, Somatic & Alpha-Sweep config
├── data/cs_manifold_bench.json      # Paper 01 CS-Manifold-Bench (Modules I–IV)
├── artifacts/
│   ├── lora_carbon/                 # Trained Behavioral LoRA weights (Paper deliverable)
│   └── steering_vectors.pt          # 40-layer CAA steering vectors (Paper deliverable)
├── results/
│   └── alpha_sweep.json             # Full alpha in [-2, +2] sweep results (Paper deliverable)
├── src/qwen4_behavioral_steering/   # Core library
├── scripts/                         # Local CLI scripts + one-click Gradio/CLI Demo
├── cloud/
│   ├── modal_runner.py              # One-command Modal H100/A100-80GB full pipeline
│   └── kaggle_probe.py              # Kaggle 2xT4 8B scaling-law probe
└── tests/test_core_pipeline.py      # Local CPU unit tests & Paper 01 metric parity check
```

---

## Quickstart

### 1. Install
```bash
pip install -e ".[demo,dev]"
```

### 2. One-Click Interactive Demo
```bash
# Instant zero-GPU simulator (60-period Somatic State Machine + alpha sweep preview)
python scripts/demo.py --mode simulator --ui cli

# Gradio Web UI (add --mode live on a 24-80GB GPU with artifacts/ ready)
python scripts/demo.py --mode live --ui gradio --port 7860
```

### 3. Run Full Pipeline on Cloud GPU (Modal H100 / A100-80GB)
```bash
# 1. Authenticate Modal (unset local HTTP proxy if it interferes with Modal gRPC)
HTTP_PROXY="" HTTPS_PROXY="" ALL_PROXY="" modal token new

# 2. Launch end-to-end pipeline (Steering + MoE-Safe QLoRA + Bidirectional Alpha Sweep + 60P Somatic)
HTTP_PROXY="" HTTPS_PROXY="" ALL_PROXY="" modal run cloud/modal_runner.py

# 3. Pull paper deliverables to local artifacts/ and results/
HTTP_PROXY="" HTTPS_PROXY="" ALL_PROXY="" modal volume get qwen4-behavioral-steering-vol /artifacts/steering_vectors.pt artifacts/steering_vectors.pt
HTTP_PROXY="" HTTPS_PROXY="" ALL_PROXY="" modal volume get qwen4-behavioral-steering-vol /artifacts/lora_carbon artifacts/lora_carbon
HTTP_PROXY="" HTTPS_PROXY="" ALL_PROXY="" modal volume get qwen4-behavioral-steering-vol /results/alpha_sweep.json results/alpha_sweep.json
```

### 4. Run Locally on a Single GPU
```bash
python scripts/extract_steering.py --config configs/qwen4_35b_a3b.yaml
python scripts/train_lora.py       --config configs/qwen4_35b_a3b.yaml
python scripts/run_alpha_sweep.py  --config configs/qwen4_35b_a3b.yaml
```

### 5. Run Local Unit Tests (CPU, <3 seconds)
```bash
pytest -v tests/test_core_pipeline.py
```

---

## Key Empirical Results (`Qwen/Qwen4-35B-A3B`, Native BF16, MoE Router Frozen)

All artifacts (`artifacts/lora_carbon/`, `artifacts/steering_vectors.pt`, `results/alpha_sweep.json`) in this repository are produced from a verified native-BF16 run on Modal H200-141GB with **0.029%** trainable LoRA parameters (16.22M / 55.98B; `router_frozen_verified: true`).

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

- **Reverse-Debiasing Pareto Dominance**: Residual-stream Activation Steering at $\alpha \in [-0.50, -0.25]$ cuts OOD Disposition Effect by **73%** (`+0.1651 -> +0.0450`) while preserving fluency (`PPL 7.19 -> 7.32`) and logical dominance (`FOSD 0.205–0.230`). By contrast, LoRA Weight Negation ($\alpha \le -1.0$) collapses FOSD to random chance (`0.516–0.527`).
- **Heuristic-Axis Orthogonality**: Choices13k-derived risk vectors transfer cleanly to cross-task Disposition Effect, whereas classic linguistic framing ($\delta_{\text{frm}}$) remains largely orthogonal (`-0.029` to `+0.057`).
- **Static SFT Diversity Trap**: Positive Behavioral LoRA ($\alpha = +1.0$) drives Choices13k $W_1$ down to **`0.0816`** (near the finite-$n$ human reliability floor `0.0890`), but triggers severe 1D persona collapse (**`PC1: 0.5691 -> 0.8972`**).
- **Dynamic Drawdown-Induced Flight-to-Safety**: In the 60-period compounding sandbox, the Dynamic Somatic State Machine shifts risky-equity allocation from `0.9989` (calm, $DD \le 3\%$) down to **`0.1655`** under deep drawdown ($DD \ge 15\%$, $-83.3$ pp), whereas static $\alpha = 0$ stays largely insensitive (`0.9410 -> 0.8512`). Note: this models portfolio-level drawdown risk aversion / flight-to-safety (distinct from single-stock disposition-effect holding of losers).

![Pareto Frontiers](results/figures/fig2_pareto_frontiers.png)
![60-Period Dynamic Somatic Drawdown Sandbox](results/figures/fig3_somatic_drawdown_60p.png)

---

## Evaluation Metrics (`results/alpha_sweep.json`)

Every $\alpha \in \{-2.0, -1.5, -1.0, -0.5, -0.25, 0.0, +0.25, +0.5, +1.0, +1.5, +2.0\}$ is evaluated on the exact Paper 01 (`CS-Manifold-Bench`) suite with A/B order balancing:

| Metric | Key in `alpha_sweep.json` | Source Module |
| :--- | :--- | :--- |
| Choices13k Human $W_1$ Distance | `choices13k_w1_human` | Module I (240×2) |
| Choices13k EV Maximization Rate | `choices13k_ev_rate` | Module I (non-FOSD) |
| Strict FOSD Violation Rate | `fosd_viol_prob`, `fosd_viol_hard` | Module I (60 FOSD items) |
| Disposition Effect (DE) | `disposition_effect_de` | Module III (20×2 Gain/Loss pairs) |
| Framing Effect ($\delta_{\text{frm}}$) | `framing_delta_frm` | Module II (16×2 Gain/Loss pairs) |
| Earnings Narrative Framing | `narrative_framing` | Module III (20×2 Bull/Bear pairs) |
| 25-Persona Collapse PC1 & Effective Rank | `persona_pc1`, `persona_eff_rank` | Module IV (25×20 matrix) |
| Fluency Guardrail Perplexity | `ppl` | Fixed financial/general sanity corpus |

---

## Citation

If you use this toolkit or artifacts in your research, please cite the Carbon-Silicon Intelligence series:
- **Paper 01**: Wang, J. (2026). *Beyond Scalar Accuracy: Mapping the Carbon-Silicon Error Manifold*. SSRN 7795818.
- **Paper 00**: Wang, J. (2026). *The End of Human Noise: Systemic Fragility in Silicon-Dominated Financial Markets*. SSRN 7798718.
