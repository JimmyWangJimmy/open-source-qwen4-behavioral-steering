"""Configuration dataclasses and YAML loader."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ModelConfig:
    model_id: str = "Qwen/Qwen4-35B-A3B"
    dtype: str = "bfloat16"
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True
    trust_remote_code: bool = False
    attn_implementation: str = "sdpa"
    offload_ple_to_cpu: bool = False


@dataclass
class LoRAConfig:
    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    bias: str = "none"
    target_modules_regex: str = (
        r"^model\.language_model\.layers\.\d+\."
        r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|"
        r"linear_attn\.(in_proj_qkv|out_proj)|"
        r"mlp\.shared_expert\.(gate_proj|up_proj|down_proj))$"
    )
    forbidden_trainable_patterns: list[str] = field(
        default_factory=lambda: [
            "mlp.gate",
            "shared_expert_gate",
            "mlp.experts",
            ".ple.",
            "model.visual",
            "mtp.",
        ]
    )
    epochs: int = 3
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    max_length: int = 384
    seed: int = 42
    use_soft_ab_loss: bool = True
    output_dir: str = "artifacts/lora_carbon"


@dataclass
class SteeringConfig:
    n_contrastive_pairs: int = 512
    min_human_ev_divergence: float = 0.20
    default_layers: list[int] = field(default_factory=lambda: [16, 18, 20, 22, 24, 26, 28, 30])
    normalize_vectors: bool = True
    output_path: str = "artifacts/steering_vectors.pt"


@dataclass
class SomaticConfig:
    n_periods: int = 60
    initial_wealth: float = 10000.0
    alpha_base: float = 0.0
    drawdown_gain: float = 2.5
    streak_gain: float = 0.20
    alpha_min: float = -2.0
    alpha_max: float = 2.0
    pain_curve: str = "power"
    pain_exponent: float = 0.88


@dataclass
class EvaluationConfig:
    benchmark_path: str = "data/cs_manifold_bench.json"
    alpha_grid: list[float] = field(
        default_factory=lambda: [-2.0, -1.5, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 1.5, 2.0]
    )
    modes: list[str] = field(default_factory=lambda: ["steering", "lora"])
    eval_personas: bool = True
    eval_ppl: bool = True
    ppl_max_tokens: int = 512
    output_path: str = "results/alpha_sweep.json"


@dataclass
class ProjectConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    steering: SteeringConfig = field(default_factory=SteeringConfig)
    somatic: SomaticConfig = field(default_factory=SomaticConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)


def _merge_dataclass(dc_cls: type, data: dict[str, Any] | None) -> Any:
    if not data:
        return dc_cls()
    valid = {k: v for k, v in data.items() if k in dc_cls.__dataclass_fields__}
    return dc_cls(**valid)


def load_config(path: str | Path | None = None) -> ProjectConfig:
    if path is None:
        return ProjectConfig()
    import yaml

    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return ProjectConfig(
        model=_merge_dataclass(ModelConfig, raw.get("model")),
        lora=_merge_dataclass(LoRAConfig, raw.get("lora")),
        steering=_merge_dataclass(SteeringConfig, raw.get("steering")),
        somatic=_merge_dataclass(SomaticConfig, raw.get("somatic")),
        evaluation=_merge_dataclass(EvaluationConfig, raw.get("evaluation")),
    )
