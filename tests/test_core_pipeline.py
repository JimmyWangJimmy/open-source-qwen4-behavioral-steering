"""Local CPU unit tests verifying MoE Router freezing, Steering hooks, Somatic State Machine, and Paper 01 metric parity."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from qwen4_behavioral_steering.benchmark_eval import (
    compute_core_metrics,
    compute_persona_metrics,
    load_benchmark,
)
from qwen4_behavioral_steering.config import LoRAConfig, SomaticConfig, load_config
from qwen4_behavioral_steering.model_utils import assert_router_frozen, resolve_moe_safe_target_modules
from qwen4_behavioral_steering.somatic_state import DrawdownSomaticStateMachine, TradingEnvironment60P
from qwen4_behavioral_steering.steering import SteeringController, SteeringVectorBundle


class _DummyQwen4Layer(nn.Module):
    """Mimics Qwen4-35B-A3B exact submodule names & Hyper-Connections 4D residual stream."""

    def __init__(self, d: int = 16, is_full_attn: bool = False) -> None:
        super().__init__()
        if is_full_attn:
            self.self_attn = nn.ModuleDict(
                {
                    "q_proj": nn.Linear(d, d, bias=False),
                    "k_proj": nn.Linear(d, d, bias=False),
                    "v_proj": nn.Linear(d, d, bias=False),
                    "o_proj": nn.Linear(d, d, bias=False),
                }
            )
        else:
            self.linear_attn = nn.ModuleDict(
                {
                    "in_proj_qkv": nn.Linear(d, d, bias=False),
                    "out_proj": nn.Linear(d, d, bias=False),
                }
            )
        self.mlp = nn.ModuleDict(
            {
                "gate": nn.Linear(d, 4, bias=False),  # MoE Router (MUST BE FROZEN)
                "shared_expert_gate": nn.Linear(d, 1, bias=False),  # Router gate (MUST BE FROZEN)
                "experts": nn.ModuleDict({"down_proj": nn.Linear(d, d, bias=False)}),  # Routed experts (MUST BE FROZEN)
                "shared_expert": nn.ModuleDict(
                    {
                        "gate_proj": nn.Linear(d, d, bias=False),
                        "up_proj": nn.Linear(d, d, bias=False),
                        "down_proj": nn.Linear(d, d, bias=False),
                    }
                ),
            }
        )
        self.ple = nn.ModuleDict({"key_proj": nn.Linear(d, d, bias=False)})  # Engram PLE (MUST BE FROZEN)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor]:
        return (x,)


class _DummyQwen4Model(nn.Module):
    def __init__(self, n_layers: int = 4, d: int = 16) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleList(
            [_DummyQwen4Layer(d=d, is_full_attn=(i % 4 == 3)) for i in range(n_layers)]
        )
        self.model.visual = nn.Linear(d, d, bias=False)  # Vision (MUST BE FROZEN)
        self.mtp = nn.Linear(d, d, bias=False)  # MTP head (MUST BE FROZEN)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.model.language_model.layers:
            h = layer(h)[0]
        return h


def test_moe_router_freeze_strictness() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "qwen4_35b_a3b.yaml")
    model = _DummyQwen4Model(n_layers=4, d=16)

    targets = resolve_moe_safe_target_modules(
        model,
        target_regex=cfg.lora.target_modules_regex,
        forbidden_patterns=cfg.lora.forbidden_trainable_patterns,
    )
    # 3 linear_attn layers * (2 attn + 3 shared_expert) + 1 full_attn layer * (4 attn + 3 shared_expert) = 15 + 7 = 22
    assert len(targets) == 22
    assert all("mlp.gate" not in t for t in targets)
    assert all("shared_expert_gate" not in t for t in targets)
    assert all("mlp.experts" not in t for t in targets)
    assert all(".ple." not in t for t in targets)
    assert all("visual" not in t for t in targets)
    assert all("mtp" not in t for t in targets)

    # Freeze everything except matched targets -> assert_router_frozen must pass
    for p in model.parameters():
        p.requires_grad = False
    for name, mod in model.named_modules():
        if name in targets:
            for p in mod.parameters():
                p.requires_grad = True

    audit = assert_router_frozen(model, cfg.lora.forbidden_trainable_patterns)
    assert audit["router_frozen_verified"] is True
    assert audit["n_trainable_modules"] == 22

    # Unfreezing MoE Router must immediately trigger RuntimeError
    model.model.language_model.layers[0].mlp["gate"].weight.requires_grad = True
    with pytest.raises(RuntimeError, match="VIOLATED"):
        assert_router_frozen(model, cfg.lora.forbidden_trainable_patterns)


def test_bidirectional_steering_hyper_connections() -> None:
    model = _DummyQwen4Model(n_layers=4, d=16)
    # Test 4D Qwen4 Hyper-Connections tensor shape: (B=2, T=5, hc_count=4, D=16)
    v = torch.ones((4, 16), dtype=torch.float32)
    bundle = SteeringVectorBundle(
        vectors={1: v, 2: v},
        raw_norms={1: 1.0, 2: 1.0},
        default_layers=[1, 2],
        model_id="dummy-qwen4",
        n_pairs=10,
    )
    x = torch.zeros((2, 5, 4, 16), dtype=torch.float32)

    with SteeringController(model, bundle, alpha=0.0) as ctrl:
        y0 = model(x)
        assert torch.allclose(y0, x)

        ctrl.set_alpha(+1.5)
        y_pos = model(x)
        # 2 active layers * (+1.5) * 1.0 = +3.0
        assert torch.allclose(y_pos, torch.full_like(x, +3.0))

        ctrl.set_alpha(-1.5)
        y_neg = model(x)
        assert torch.allclose(y_neg, torch.full_like(x, -3.0))

    # Hooks cleanly detached after context exit
    assert torch.allclose(model(x), x)


def test_somatic_state_machine_dynamics() -> None:
    sm = DrawdownSomaticStateMachine(SomaticConfig(alpha_base=0.0, drawdown_gain=2.5, streak_gain=0.2))
    s0 = sm.reset()
    assert s0.alpha_t == 0.0
    assert s0.drawdown == 0.0

    # Simulate consecutive losses -> drawdown & alpha_t must increase monotonically
    s1 = sm.step(-0.10, action="A", p_risky=0.7)
    s2 = sm.step(-0.10, action="A", p_risky=0.6)
    assert s1.drawdown > 0.09
    assert s2.drawdown > s1.drawdown
    assert s2.loss_streak == 2
    assert s2.alpha_t > s1.alpha_t > 0.0

    # Run full 60-period sandbox episode
    env = TradingEnvironment60P(n_periods=60, seed=2026)
    res = env.run_episode(sm, lambda _s, _u, a: 1.0 / (1.0 + math.exp(-(0.9 - 0.85 * a))))
    assert len(res["trajectory"]) == 60
    assert res["max_alpha_t"] >= 0.0


def test_paper01_metric_parity() -> None:
    """Verify 4-decimal parity with Paper 01's published Qwen4-35B-A3B baseline if available."""
    bench = load_benchmark(REPO_ROOT / "data" / "cs_manifold_bench.json")
    p01_core = REPO_ROOT.parent / "paper-01-cognitive-manifold-benchmark" / "data" / "runs" / "core_qwen4_35b_a3b.jsonl"
    p01_pers = REPO_ROOT.parent / "paper-01-cognitive-manifold-benchmark" / "data" / "runs" / "personas_qwen4_35b_a3b.jsonl"
    if not p01_core.exists():
        pytest.skip("Paper 01 reference JSONL not found alongside repo.")

    core_recs = [json.loads(line) for line in p01_core.read_text(encoding="utf-8").splitlines() if line.strip()]
    m = compute_core_metrics(bench, core_recs)
    assert m["choices13k_w1_human"] == pytest.approx(0.2199, abs=1e-4)
    assert m["disposition_effect_de"] == pytest.approx(0.2135, abs=1e-4)
    assert m["framing_delta_frm"] == pytest.approx(-0.0210, abs=1e-4)
    assert m["narrative_framing"] == pytest.approx(0.1324, abs=1e-4)
    assert m["fosd_viol_prob"] == pytest.approx(0.1598, abs=1e-4)
    assert m["choices13k_ev_rate"] == pytest.approx(0.5740, abs=1e-4)

    if p01_pers.exists():
        pers_recs = [json.loads(line) for line in p01_pers.read_text(encoding="utf-8").splitlines() if line.strip()]
        pm = compute_persona_metrics(bench, pers_recs)
        assert 0.5 < pm["persona_pc1"] <= 1.0
        assert pm["persona_eff_rank"] >= 1.0
