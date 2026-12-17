# Qwen4-35B-A3B 行为微调与残差流双向引导工具包

**面向个人 PC / 单卡 GPU 的 MoE 安全 Behavioral QLoRA + 残差流激活引导（Activation Steering）+ 动态金融回撤痛感状态机**

> **[English Documentation (README.md)](README.md)**

---

## 项目简介

本项目基于 **`Qwen/Qwen4-35B-A3B`**（35B Engram-MoE 主干，仅 3B 激活参数，40 层混合线性/全注意力架构），提供一套面向学术复现与个人单卡部署的白盒行为干预工具包，在统一坐标系下扫描**双向碳基偏置子空间（$\alpha \in [-2.0, +2.0]$）**：

- **正向引导（$\alpha > 0$，类人有限理性 / 碳基化）**：推升前景理论损失厌恶、处置效应（DE）以及连续回撤下的恐慌平仓行为。
- **零点基线（$\alpha = 0$）**：无缝对齐 Paper 01（`CS-Manifold-Bench`）实测基线。
- **反向引导（$\alpha < 0$，反碳基去偏）**：无需重新预训练，通过权重取反（$\theta_0 - |\alpha|\Delta W_{\text{carbon}}$）或残差流反向引导（$h - |\alpha|v_{\text{carbon}}$）压低预训练继承的处置效应与措辞框架偏移，并实时监测严格一阶随机占优（FOSD）与困惑度（PPL）相变崩坏边界。

### 三大核心模块

1. **MoE 安全 Behavioral QLoRA（`lora_trainer.py`）**：
   - 在严格防泄漏的 **Choices13k** 训练集（已显式剔除 `CS-Manifold-Bench` 全部 240 道评测题）上，以人类真实选择概率 $p_{\text{human}}(A)$ 为软目标，采用 A/B 顺序平衡的精确单 Token Log-Odds BCE 损失训练。
   - **严格冻结 Router 与非目标层**：仅微调语言模型的 **Attention（`self_attn` + `linear_attn`）与共享专家层（`mlp.shared_expert`）**，通过运行时强断言 `assert_router_frozen()` 100% 冻结 **MoE 路由器（`mlp.gate`、`shared_expert_gate`）**、256 个路由专家（`mlp.experts`）、20.5B Engram N-gram 表（`.ple.`）、视觉编码器（`model.visual`）与 MTP 头（`mtp.`），防止负向 Task Arithmetic 破坏路由分布。
   - 支持免重载的连续双向权重插值 `set_lora_alpha_scale(peft_model, alpha)`。

2. **残差流激活引导 Activation Steering（`steering.py`）**：
   - 在全部 40 层提取“人类高概率选择 vs. 纯期望值（EV）风险中性选择”的对比激活均值差向量 $v_{\text{carbon}}^{(\ell)} = \mathbb{E}[h^{(\ell)}_{\text{human}}] - \mathbb{E}[h^{(\ell)}_{\text{EV}}]$，原生兼容 Qwen4 的 Hyper-Connections（`hc_count=4`）张量维度。
   - 推理期通过 PyTorch Forward Hook 实时注入 $h^{(\ell)} \leftarrow h^{(\ell)} + \alpha v_{\text{carbon}}^{(\ell)}$，支持 `set_alpha(alpha_t)` 动态调参。

3. **动态金融回撤痛感状态机（`somatic_state.py`）**：
   - 在 60 期连续复利与波动回撤交易沙盘中，将实时最大回撤 $DD_t = 1 - W_t / W_{\max,t}$ 与连亏期数 $k_t$ 实时映射为动态激活引导强度 $\alpha_t = \text{clip}(\alpha_0 + \lambda \cdot DD_t^{0.88} + \eta \cdot k_t, -2, +2)$，实现真正的路径依赖“具身金融痛感”。

---

## 标准学术交付物

| 交付路径 | 说明 |
| :--- | :--- |
| `artifacts/lora_carbon/` | MoE 安全 Behavioral QLoRA 权重（仅 Attention + 共享专家，Router 冻结）与审计日志 `training_meta.json` |
| `artifacts/steering_vectors.pt` | 40 层全量残差流对比引导向量 $v_{\text{carbon}}^{(\ell)}$ 及每层原始范数 |
| `results/alpha_sweep.json` | $\alpha \in [-2.0, +2.0]$ 完整双向扫描结果（Choices13k $W_1$/EV、处置效应 DE、措辞框架 $\delta_{\text{frm}}$、FOSD 违背率、25 人设 PC1 与有效秩、PPL 崩坏曲线、60 期动态痛感对比） |

---

## 核心实证结果（`Qwen/Qwen4-35B-A3B`，原生 BF16，MoE Router 严格冻结）

本仓库已附带在云端 Modal H200-141GB 上实测产出的全套交付物（`artifacts/lora_carbon/`、`artifacts/steering_vectors.pt`、`results/alpha_sweep.json`；可训练 LoRA 参数仅占总参 **0.029%**，`router_frozen_verified: true`）。

![Qwen4-35B-A3B 双向碳基偏置子空间](results/figures/fig1_bidirectional_sweep.png)

- **反向去偏帕累托占优**：残差流激活引导在 $\alpha \in [-0.50, -0.25]$ 将跨任务处置效应 DE 压低 **73%**（`+0.1651 -> +0.0450`），同时保持流畅度（`PPL 7.19 -> 7.32`）与严格占优底线（`FOSD 0.205–0.230`）稳健；而权重取反（LoRA $\alpha \le -1.0$）会导致 FOSD 崩塌至随机水平（`0.516–0.527`）。
- **偏置轴正交性**：仅从 Choices13k 提取的风险方向可跨任务双向调控股票处置效应（DE），但对纯措辞框架效应（$\delta_{\text{frm}}$）基本正交，说明不同认知偏置在表征空间并非同一条轴。
- **静态微调的多样性陷阱**：正向 Behavioral LoRA（$\alpha = +1.0$）虽将 Choices13k $W_1$ 压降至 **`0.0816`**（逼近人类样本理论噪声下界 `0.0890`），却导致 25 人设 **PC1 从 `0.5691` 飙升至 `0.8972`**。
- **动态回撤诱发的恐慌逃向现金（Flight-to-Safety）**：60 期复利沙盘中，动态痛感状态机使模型在深度回撤期（$DD \ge 15\%$）的风险资产持股概率从平静期的 `0.9989` 骤降至 **`0.1655`**（-83.3 pp），而静态基座（$\alpha = 0$）几乎无痛感（`0.9410 -> 0.8512`）。*注：该沙盘刻画的是账户级连续回撤下的风险厌恶飙升与逃向现金，与个股浮亏死扛的处置效应分属不同行为机制。*

![帕累托前沿对比](results/figures/fig2_pareto_frontiers.png)
![60期动态回撤痛感沙盘](results/figures/fig3_somatic_drawdown_60p.png)

---

## 快速开始

### 1. 安装依赖
```bash
pip install -e ".[demo,dev]"
```

### 2. 一键体验 Demo
```bash
# 零 GPU 极速模拟器（体验 60 期动态金融回撤痛感状态机）
python scripts/demo.py --mode simulator --ui cli

# 启动 Gradio 交互式网页界面（单卡 GPU 部署后加 --mode live 实时拖动 alpha 滑块）
python scripts/demo.py --mode live --ui gradio --port 7860
```

### 3. 云端一键复现（Modal H100 / A100-80GB）
> 注意：若本机开了 `HTTP_PROXY` / `ALL_PROXY` 代理，调用 `modal` 时请先临时清空代理变量以免中断 gRPC 连接。

```bash
# 1. 登录/刷新 Modal 凭证
HTTP_PROXY="" HTTPS_PROXY="" ALL_PROXY="" modal token new

# 2. 一键在云端 H100/A100-80GB 跑完：Steering 向量提取 + MoE 安全 QLoRA + 全量双向扫描 + 60 期动态痛感
HTTP_PROXY="" HTTPS_PROXY="" ALL_PROXY="" modal run cloud/modal_runner.py

# 3. 将云端产出的权重、向量与扫描结果拉回本地
HTTP_PROXY="" HTTPS_PROXY="" ALL_PROXY="" modal volume get qwen4-behavioral-steering-vol /artifacts/steering_vectors.pt artifacts/steering_vectors.pt
HTTP_PROXY="" HTTPS_PROXY="" ALL_PROXY="" modal volume get qwen4-behavioral-steering-vol /artifacts/lora_carbon artifacts/lora_carbon
HTTP_PROXY="" HTTPS_PROXY="" ALL_PROXY="" modal volume get qwen4-behavioral-steering-vol /results/alpha_sweep.json results/alpha_sweep.json
```

### 4. 本地单卡分步运行
```bash
python scripts/extract_steering.py --config configs/qwen4_35b_a3b.yaml
python scripts/train_lora.py       --config configs/qwen4_35b_a3b.yaml
python scripts/run_alpha_sweep.py  --config configs/qwen4_35b_a3b.yaml
```

### 5. 本地单元测试（纯 CPU，< 3 秒）
```bash
pytest -v tests/test_core_pipeline.py
```
