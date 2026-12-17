# Qwen4-35B-A3B 行为微调与残差流双向引导工具包

**面向个人 PC / 单卡 GPU 的 MoE 安全 Behavioral LoRA + 残差流激活引导（Activation Steering）+ 动态金融回撤痛感状态机**

> **[English Documentation (README.md)](README.md)** | **[对应论文 LaTeX 源码 (paper/main.tex)](paper/main.tex)**

---

## 一句话看懂本项目

本项目基于 **`Qwen/Qwen4-35B-A3B`**（35B 文本主干 / 3B 激活，原生 BF16），提供了一套可复现的白盒“行为旋钮”（$\alpha \in [-2.0, +2.0]$），并在同一套基准上回答三个关键问题：

- **往正方向拧（$\alpha > 0$）**：能否让 AI 表现出更接近人类的风险厌恶与处置效应？接上实时回撤状态机后，能否让原本“亏钱不肉疼”的冷血模型在深度回撤期学会恐慌逃向现金？
- **往反方向拧（$\alpha < 0$）**：能否在不重新预训练的前提下，直接把模型从人类语料中继承的处置效应（卖赢留亏）压下去，同时不把基础算术逻辑弄坏？
- **“调脑电波” vs. “改权重”**：在稀疏 MoE 架构上，残差流激活引导（1.3 MB 向量）与 Behavioral LoRA（62 MB 权重）究竟谁更稳？

---

## 核心实证结果（`Qwen/Qwen4-35B-A3B`，原生 BF16）

本仓库已附带在云端 Modal H200-141GB 上实测产出的全套交付物（[artifacts/lora_carbon/](artifacts/lora_carbon/)、[artifacts/steering_vectors.pt](artifacts/steering_vectors.pt)、[results/alpha_sweep.json](results/alpha_sweep.json)），所有指标均在严格剔除训练泄漏后的 Paper 01 `CS-Manifold-Bench` 零样本评测集上测得[^1]。

![Qwen4-35B-A3B 双向碳基偏置子空间](results/figures/fig1_bidirectional_sweep.png)

1. **残差流引导实现干净的双向调控，且反向去偏显著优于权重取反**：
   - 在基座模型（$\alpha=0$，处置效应 `DE = +0.1651`）上，仅凭一个从静态彩票抽出的 **1.3 MB 残差流向量**，就能跨任务双向操控股票持仓的处置效应：正向（$\alpha = +0.25$）推升 **+58%** 至 `+0.2611`，反向（$\alpha = -0.50$）压低 **73%** 至 `+0.0450`，且语言流畅度（`PPL 7.19 -> 7.32`）与基础占优逻辑（`FOSD 0.186 -> 0.230`）保持平稳。
   - 相比之下，把 Behavioral LoRA 权重直接取反（$\alpha \le -1.0$）虽然消除了 DE，但**基础占优送分题（FOSD）直接崩塌至随机瞎猜水平（`0.516–0.527`）**。
2. **偏置轴正交性（不夸大泛化边界）**：
   - 风险向量可跨任务迁移到股票处置效应（DE），但对纯措辞框架效应（$\delta_{\text{frm}}$）基本正交（维持在 `-0.029` 到 `+0.057` 之间），说明不同认知偏置在模型内部并非同一根轴。
3. **静态行为微调的“多样性陷阱”**：
   - 正向 Behavioral LoRA（$\alpha = +1.0$）能把 Choices13k 人类分布误差 $W_1$ 压到 **`0.0816`**（逼近人类样本理论噪声下界 `0.0890`），但代价是 25 类不同背景投资者画像的 **PC1 同质化比例从 `0.5691` 飙升至 `0.8972`**——越像“平均人”，越千人一面。
4. **动态回撤诱发的恐慌逃向现金（Flight-to-Safety）**：
   - 在 60 期连续复利沙盘中，静态基座（$\alpha = 0$）即使遇到 15% 以上深度回撤，仍保持 **`85.1%`** 的高风险持股概率；而接入动态回撤痛感状态机后，模型在平静期保持 `99.9%` 持股，进入深度回撤期后持股意愿骤降至 **`16.6%`**（-83.3 个百分点）[^2]。

![帕累托前沿对比](results/figures/fig2_pareto_frontiers.png)
![60期动态回撤痛感沙盘](results/figures/fig3_somatic_drawdown_60p.png)

---

## 三大核心模块

1. **MoE 安全 Behavioral LoRA（`src/qwen4_behavioral_steering/lora_trainer.py`）**：
   - 仅微调语言模型的注意力层与共享专家层（仅占 55.98B 总参的 **0.029%**），通过运行时断言 **100% 冻结 MoE Router、256 个路由专家、20.5B Engram 表、视觉分支与 MTP 头**，支持免重载的连续双向权重缩放[^3]。
2. **残差流激活引导（`src/qwen4_behavioral_steering/steering.py`）**：
   - 在全部 40 层提取“人类偏好 vs. 期望值最大化”的对比均值差向量，原生兼容 Qwen4 的 4D Hyper-Connections 残差流张量，推理期通过 Forward Hook 零参数实时注入[^4]。
3. **动态金融回撤痛感状态机（`src/qwen4_behavioral_steering/somatic_state.py`）**：
   - 在 60 期复利波动沙盘中，将账户实时最大回撤与连续亏损期数闭环映射为实时激活引导强度 $\alpha_t$[^5]。

---

## 快速开始

### 1. 安装依赖
```bash
pip install -e ".[demo,dev]"
```

### 2. 一键体验 Demo（零 GPU 也可跑）
```bash
# 命令行模拟器：快速体验 60 期动态回撤状态机并读取已产出的 alpha_sweep.json
python scripts/demo.py --mode simulator --ui cli

# Gradio 交互式网页界面（有单卡 GPU 时加 --mode live 实时拖动 alpha 滑块）
python scripts/demo.py --mode live --ui gradio --port 7860
```

### 3. 云端一键复现（Modal H200-141GB，原生 BF16）
> 提示：若本机开启了 `HTTP_PROXY` / `ALL_PROXY` 代理，调用 `modal` 时请先清空代理变量以免中断 gRPC 连接。

```bash
# 1. 登录 Modal
HTTP_PROXY="" HTTPS_PROXY="" ALL_PROXY="" modal token new

# 2. 后台托管运行全流程（约 20 分钟）
HTTP_PROXY="" HTTPS_PROXY="" ALL_PROXY="" modal run --detach cloud/modal_runner.py

# 3. 拉取全部交付物回本地
HTTP_PROXY="" HTTPS_PROXY="" ALL_PROXY="" modal volume get qwen4-behavioral-steering-vol /artifacts/steering_vectors.pt artifacts/steering_vectors.pt
HTTP_PROXY="" HTTPS_PROXY="" ALL_PROXY="" modal volume get qwen4-behavioral-steering-vol /artifacts/lora_carbon artifacts/
HTTP_PROXY="" HTTPS_PROXY="" ALL_PROXY="" modal volume get qwen4-behavioral-steering-vol /results/alpha_sweep.json results/alpha_sweep.json
```

### 4. 重绘论文图表 & 运行单元测试
```bash
python scripts/plot_results.py
pytest -v tests/test_core_pipeline.py
```

---

## 技术脚注与公式细节

[^1]: **零泄漏切分与评测协议**：训练数据取自 Choices13k 无反馈、非模糊两结果彩票（`n >= 10`），显式剔除 Paper 01 `CS-Manifold-Bench` 全部 240 题后按 SHA-256 哈希切分为 `train=659`（A/B 顺序平衡后 1,318 样本）、`val=68`、`id_test=72`。推理期采用 `tokenizer-compat` 并设置 `reasoning_effort="off"`（闭合 `<think></think>`），通过精确单 Token `A`/`B` 对数概率提取消除采样噪声。
[^2]: **行为机制界定**：60 期动态沙盘刻画的是**账户级连续回撤下的风险厌恶飙升与逃向现金（Drawdown-Induced Flight-to-Safety，Barberis-Huang-Santos 2001）**，并在当前单条随机路径中表现出躲进低息现金（+0.2%/期）后的持续滞后效应；这与个股浮亏死扛不卖的“处置效应”分属不同行为机制（后者已在静态 Module III 中单独验证）。
[^3]: **MoE 冻结正则与软分布损失**：LoRA（$r=16, \alpha=32$）仅匹配 `self_attn.{q,k,v,o}_proj`、`linear_attn.{in_proj_qkv,out_proj}` 与 `mlp.shared_expert.{gate,up,down}_proj` 共 220 个线性层（16,220,160 可训练参数），显式断言 `mlp.gate`、`shared_expert_gate`、`mlp.experts`、`.ple.`、`model.visual`、`mtp.` 可训练参数为 0。训练目标为软分布二元交叉熵加格式锚定：$\mathcal{L} = \mathrm{BCEWithLogits}(\ell_A - \ell_B, p_{\text{human}}(A)) - 0.10 \log(e^{\ell_A} + e^{\ell_B})$。
[^4]: **CAA 向量公式**：基于 $N=256$ 对高分歧 Choices13k 样本，计算每层归一化均值差 $v_{\text{carbon}}^{(\ell)} = \tilde{v}^{(\ell)} / \|\tilde{v}^{(\ell)}\|_2$，其中 $\tilde{v}^{(\ell)} = \frac{1}{N}\sum_i [h^{(\ell)}(\text{prompt}_i + c^{\text{human}}_i) - h^{(\ell)}(\text{prompt}_i + c^{\text{EV}}_i)]$，默认注入 40%–75% 深度层 `[16, 18, 20, 22, 24, 26, 28, 30]`。
[^5]: **动态痛感映射**：采用前景理论曲率映射 $\alpha_t = \mathrm{clip}(\alpha_0 + \lambda \cdot DD_t^{0.88} + \eta \cdot k_t, -2.0, +2.0)$，默认 $\alpha_0=0.0, \lambda=2.5, \eta=0.20$，其中 $DD_t = 1 - W_t / \max_{s \le t} W_s$，$k_t$ 为连亏期数。
