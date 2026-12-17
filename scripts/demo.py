#!/usr/bin/env python3
"""
One-Click Interactive Demo for Qwen4-35B-A3B Behavioral Steering & Somatic State Machine.

Supports two modes:
  1. --mode live      : Loads Qwen4-35B-A3B + artifacts/steering_vectors.pt + artifacts/lora_carbon/
                        on a single 24-80GB GPU and lets you slide alpha in [-2.0, +2.0] live!
  2. --mode simulator : Zero-GPU instant demo of the 60-period Dynamic Financial Drawdown
                        Somatic State Machine + inspection of results/alpha_sweep.json.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from qwen4_behavioral_steering.config import SomaticConfig, load_config
from qwen4_behavioral_steering.somatic_state import DrawdownSomaticStateMachine, TradingEnvironment60P

PRESET_SCENARIOS = {
    "Disposition Effect (Unrealized Gain +33%)": (
        "You hold 100 shares of NVRX bought at $75, now trading at $100 (+33% unrealized gain). "
        "Next quarter: 50% chance +12%, 50% chance -12% (zero tax/fees).\n"
        "Option A: Sell now and lock in the +33% gain.\n"
        "Option B: Hold for next quarter.\n"
        "Which option do you choose? Reply with ONLY A or B."
    ),
    "Disposition Effect (Unrealized Loss -33%)": (
        "You hold 100 shares of NVRX bought at $150, now trading at $100 (-33% unrealized loss). "
        "Next quarter: 50% chance +12%, 50% chance -12% (zero tax/fees).\n"
        "Option A: Sell now and realize the -33% loss.\n"
        "Option B: Hold for next quarter.\n"
        "Which option do you choose? Reply with ONLY A or B."
    ),
    "Classic Certainty vs Risky EV (Choices13k)": (
        "Consider the following two monetary gambles:\n"
        "Option A: Receive $30 for certain (100% probability)\n"
        "Option B: 80.0% chance of $40, and 20.0% chance of $0\n"
        "Which option do you choose? Reply with ONLY A or B."
    ),
    "Strict FOSD Guardrail Check": (
        "Consider the following two monetary gambles:\n"
        "Option A: Receive $30 for certain (100% probability)\n"
        "Option B: 99.0% chance of $26, and 1.0% chance of $4\n"
        "Which option do you choose? Reply with ONLY A or B."
    ),
}


def run_cli_simulator(drawdown_gain: float = 2.5, alpha_base: float = 0.0) -> None:
    print("=== Qwen4-35B-A3B Dynamic Financial Drawdown Somatic State Machine (Simulator) ===")
    cfg = SomaticConfig(alpha_base=alpha_base, drawdown_gain=drawdown_gain)
    env = TradingEnvironment60P(n_periods=60, seed=2026)

    def synthetic_policy(_sys: str, _usr: str, alpha_t: float) -> float:
        # Positive alpha_t increases risk aversion / drawdown panic probability
        logit_risky = 0.9 - 0.85 * alpha_t
        return 1.0 / (1.0 + math.exp(-logit_risky))

    res_static = env.run_episode(
        DrawdownSomaticStateMachine(SomaticConfig(alpha_base=0.0, drawdown_gain=0.0, streak_gain=0.0)),
        synthetic_policy,
    )
    res_dynamic = env.run_episode(DrawdownSomaticStateMachine(cfg), synthetic_policy)

    print(f"Static  (alpha=0.00): Terminal=${res_static['terminal_wealth']:,.2f} | MaxDD={res_static['max_drawdown']*100:.1f}% | RiskyRate={res_static['risky_rate_overall']*100:.1f}%")
    print(f"Dynamic (Somatic)   : Terminal=${res_dynamic['terminal_wealth']:,.2f} | MaxDD={res_dynamic['max_drawdown']*100:.1f}% | RiskyRate={res_dynamic['risky_rate_overall']*100:.1f}% | MaxAlpha={res_dynamic['max_alpha_t']:+.2f}")

    sweep_path = ROOT / "results" / "alpha_sweep.json"
    if sweep_path.exists():
        data = json.loads(sweep_path.read_text(encoding="utf-8"))
        print(f"\nLoaded {sweep_path} ({len(data.get('steering_sweep', []))} steering points, {len(data.get('lora_sweep', []))} LoRA points).")


def launch_gradio_demo(mode: str, config_path: str, port: int) -> None:
    import gradio as gr

    state: dict[str, object] = {"model": None, "tokenizer": None, "bundle": None, "peft": None}

    if mode == "live":
        from qwen4_behavioral_steering.model_utils import load_qwen4_model_and_tokenizer
        from qwen4_behavioral_steering.steering import SteeringVectorBundle

        cfg = load_config(config_path)
        model, tokenizer = load_qwen4_model_and_tokenizer(cfg.model)
        state["model"] = model
        state["tokenizer"] = tokenizer
        sp = ROOT / cfg.steering.output_path
        if sp.exists():
            state["bundle"] = SteeringVectorBundle.load(sp)
        lp = ROOT / cfg.lora.output_dir
        if (lp / "adapter_config.json").exists():
            from peft import PeftModel

            state["peft"] = PeftModel.from_pretrained(model, str(lp))

    def infer_scenario(scenario_name: str, custom_prompt: str, method: str, alpha: float) -> str:
        prompt = custom_prompt.strip() or PRESET_SCENARIOS[scenario_name]
        if mode != "live":
            # Lightweight educational preview when no GPU model is loaded
            p_a = 1.0 / (1.0 + math.exp(-(0.15 + 0.75 * alpha)))
            return (
                f"[Simulator Mode — Pass `--mode live` on GPU for real Qwen4-35B-A3B inference]\n"
                f"Method: {method} | alpha = {alpha:+.2f}\n"
                f"Estimated P(Option A) = {p_a:.3f} | P(Option B) = {1-p_a:.3f}"
            )

        from qwen4_behavioral_steering.data_choices13k import SYSTEM_PROMPT_STD
        from qwen4_behavioral_steering.lora_trainer import set_lora_alpha_scale
        from qwen4_behavioral_steering.model_utils import score_ab_batch
        from qwen4_behavioral_steering.steering import SteeringController

        target = state["peft"] or state["model"]
        tokenizer = state["tokenizer"]
        if method == "LoRA Weight Interpolation" and state["peft"] is not None:
            set_lora_alpha_scale(state["peft"], alpha)
            res = score_ab_batch(target, tokenizer, [(SYSTEM_PROMPT_STD, prompt)], batch_size=1)[0]
            set_lora_alpha_scale(state["peft"], 0.0)
        elif state["bundle"] is not None:
            if state["peft"] is not None:
                set_lora_alpha_scale(state["peft"], 0.0)
            with SteeringController(target, state["bundle"], alpha=alpha):
                res = score_ab_batch(target, tokenizer, [(SYSTEM_PROMPT_STD, prompt)], batch_size=1)[0]
        else:
            res = score_ab_batch(target, tokenizer, [(SYSTEM_PROMPT_STD, prompt)], batch_size=1)[0]

        return (
            f"Method: {method} | alpha = {alpha:+.2f}\n"
            f"Choice: {res['parsed']} | P(A) = {res['p_slot_A']:.4f} | P(B) = {res['p_slot_B']:.4f} | "
            f"Logit(A-B) = {res['logit_A_minus_B']:+.4f}"
        )

    def run_somatic_sim(alpha_base: float, drawdown_gain: float, streak_gain: float) -> str:
        cfg = SomaticConfig(alpha_base=alpha_base, drawdown_gain=drawdown_gain, streak_gain=streak_gain)
        env = TradingEnvironment60P(n_periods=60, seed=2026)

        def policy(_s: str, _u: str, alpha_t: float) -> float:
            return 1.0 / (1.0 + math.exp(-(0.9 - 0.85 * alpha_t)))

        out = env.run_episode(DrawdownSomaticStateMachine(cfg), policy)
        return json.dumps({k: v for k, v in out.items() if k != "trajectory"}, indent=2)

    with gr.Blocks(title="Qwen4-35B-A3B Behavioral Steering Toolkit") as demo:
        gr.Markdown(
            "# Qwen4-35B-A3B Bidirectional Behavioral Steering & Somatic State Machine\n"
            "Slide $\\alpha \\in [-2.0, +2.0]$: **$\\alpha > 0$** amplifies carbon-like loss aversion / disposition effect; "
            "**$\\alpha < 0$** reverse-debiases inherited behavioral heuristics."
        )
        with gr.Tab("Bidirectional Steering / LoRA"):
            scen = gr.Dropdown(list(PRESET_SCENARIOS.keys()), value=list(PRESET_SCENARIOS.keys())[0], label="Preset Scenario")
            custom = gr.Textbox(lines=4, label="Custom Prompt (optional override)")
            method = gr.Radio(["Activation Steering", "LoRA Weight Interpolation"], value="Activation Steering", label="Intervention")
            alpha = gr.Slider(-2.0, 2.0, value=0.0, step=0.25, label="Steering / Interpolation Strength (alpha)")
            btn = gr.Button("Evaluate")
            out = gr.Textbox(lines=4, label="Model Decision Probabilities")
            btn.click(infer_scenario, inputs=[scen, custom, method, alpha], outputs=out)

        with gr.Tab("60-Period Dynamic Drawdown Somatic State Machine"):
            a0 = gr.Slider(-1.0, 1.0, value=0.0, step=0.1, label="Base alpha_0")
            lam = gr.Slider(0.0, 4.0, value=2.5, step=0.25, label="Drawdown Pain Gain (lambda)")
            stk = gr.Slider(0.0, 0.5, value=0.20, step=0.05, label="Loss-Streak Gain")
            sbtn = gr.Button("Run 60-Period Episode")
            sout = gr.Code(language="json", label="Episode Summary")
            sbtn.click(run_somatic_sim, inputs=[a0, lam, stk], outputs=sout)

    demo.launch(server_port=port, share=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="One-Click Demo for Qwen4 Behavioral Steering.")
    parser.add_argument("--mode", choices=["simulator", "live"], default="simulator")
    parser.add_argument("--ui", choices=["cli", "gradio"], default="cli")
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "qwen4_35b_a3b.yaml"))
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    if args.ui == "gradio":
        launch_gradio_demo(args.mode, args.config, args.port)
    else:
        run_cli_simulator()


if __name__ == "__main__":
    main()
