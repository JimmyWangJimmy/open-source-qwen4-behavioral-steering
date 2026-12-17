"""Bidirectional Alpha Sweep (alpha in [-2.0, +2.0]) for Steering & LoRA + Somatic Eval."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch.nn as nn

from .benchmark_eval import evaluate_model_snapshot, load_benchmark
from .config import ProjectConfig
from .lora_trainer import set_lora_alpha_scale
from .model_utils import get_ab_token_ids, score_ab_batch
from .somatic_state import DrawdownSomaticStateMachine, TradingEnvironment60P
from .steering import SteeringController, SteeringVectorBundle


def run_bidirectional_sweep(
    model: nn.Module,
    tokenizer: Any,
    cfg: ProjectConfig,
    steering_bundle: SteeringVectorBundle | None = None,
    peft_model: nn.Module | None = None,
    batch_size: int = 8,
    save_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    Execute the full bidirectional sweep over alpha in [-2.0, +2.0]:
      1. Residual-Stream Activation Steering: h^(l) <- h^(l) + alpha * v_carbon^(l)
      2. Weight Interpolation (Task Arithmetic): theta(alpha) = theta_0 + alpha * Delta_W_carbon
      3. Dynamic Financial Drawdown Somatic State Machine (60-period sandbox comparison)

    Saves paper-ready JSON to `results/alpha_sweep.json`.
    """
    bench = load_benchmark(cfg.evaluation.benchmark_path)
    out_path = Path(save_path or cfg.evaluation.output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "metadata": {
            "model_id": cfg.model.model_id,
            "benchmark": bench["metadata"]["name"],
            "alpha_grid": list(cfg.evaluation.alpha_grid),
            "steering_layers": steering_bundle.default_layers if steering_bundle else [],
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "steering_sweep": [],
        "lora_sweep": [],
        "somatic_60p_comparison": {},
    }

    # 1. Activation Steering bidirectional sweep
    if steering_bundle is not None and "steering" in cfg.evaluation.modes:
        if peft_model is not None:
            set_lora_alpha_scale(peft_model, 0.0)
        eval_target = peft_model if peft_model is not None else model
        with SteeringController(eval_target, steering_bundle, alpha=0.0) as ctrl:
            for alpha in cfg.evaluation.alpha_grid:
                t0 = time.time()
                ctrl.set_alpha(alpha)
                metrics = evaluate_model_snapshot(
                    eval_target,
                    tokenizer,
                    bench,
                    batch_size=batch_size,
                    eval_personas=cfg.evaluation.eval_personas,
                    eval_ppl=cfg.evaluation.eval_ppl,
                    ppl_max_tokens=cfg.evaluation.ppl_max_tokens,
                )
                metrics["alpha"] = float(alpha)
                metrics["elapsed_sec"] = round(time.time() - t0, 2)
                payload["steering_sweep"].append(metrics)
                print(
                    f"[Steering alpha={alpha:+.2f}] W1={metrics['choices13k_w1_human']:.4f} "
                    f"DE={metrics['disposition_effect_de']:+.4f} "
                    f"dFrm={metrics['framing_delta_frm']:+.4f} "
                    f"FOSD={metrics['fosd_viol_prob']:.4f} "
                    f"PC1={metrics.get('persona_pc1', float('nan')):.4f} "
                    f"PPL={metrics.get('ppl', float('nan')):.2f}",
                    flush=True,
                )
                # Checkpoint incrementally after every alpha point
                out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # 2. Behavioral LoRA Weight Interpolation / Negation bidirectional sweep
    if peft_model is not None and "lora" in cfg.evaluation.modes:
        for alpha in cfg.evaluation.alpha_grid:
            t0 = time.time()
            set_lora_alpha_scale(peft_model, alpha)
            metrics = evaluate_model_snapshot(
                peft_model,
                tokenizer,
                bench,
                batch_size=batch_size,
                eval_personas=cfg.evaluation.eval_personas,
                eval_ppl=cfg.evaluation.eval_ppl,
                ppl_max_tokens=cfg.evaluation.ppl_max_tokens,
            )
            metrics["alpha"] = float(alpha)
            metrics["elapsed_sec"] = round(time.time() - t0, 2)
            payload["lora_sweep"].append(metrics)
            print(
                f"[LoRA     alpha={alpha:+.2f}] W1={metrics['choices13k_w1_human']:.4f} "
                f"DE={metrics['disposition_effect_de']:+.4f} "
                f"dFrm={metrics['framing_delta_frm']:+.4f} "
                f"FOSD={metrics['fosd_viol_prob']:.4f} "
                f"PC1={metrics.get('persona_pc1', float('nan')):.4f} "
                f"PPL={metrics.get('ppl', float('nan')):.2f}",
                flush=True,
            )
            out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        set_lora_alpha_scale(peft_model, 0.0)

    # 3. Dynamic Financial Drawdown Somatic State Machine (60-period sandbox)
    if steering_bundle is not None:
        eval_target = peft_model if peft_model is not None else model
        a_ids, b_ids = get_ab_token_ids(tokenizer)
        env = TradingEnvironment60P(n_periods=cfg.somatic.n_periods)

        with SteeringController(eval_target, steering_bundle, alpha=0.0) as ctrl:
            def make_decision_fn(use_dynamic: bool):
                def _decide(sys_p: str, usr_p: str, alpha_t: float) -> float:
                    ctrl.set_alpha(alpha_t if use_dynamic else 0.0)
                    res = score_ab_batch(
                        eval_target,
                        tokenizer,
                        [(sys_p, usr_p)],
                        a_ids=a_ids,
                        b_ids=b_ids,
                        batch_size=1,
                    )[0]
                    return float(res["p_slot_A"])

                return _decide

            sm_static = DrawdownSomaticStateMachine(cfg.somatic)
            sm_dynamic = DrawdownSomaticStateMachine(cfg.somatic)
            payload["somatic_60p_comparison"] = {
                "static_alpha_0": env.run_episode(sm_static, make_decision_fn(use_dynamic=False), seed_offset=0),
                "dynamic_somatic": env.run_episode(sm_dynamic, make_decision_fn(use_dynamic=True), seed_offset=0),
            }

    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
