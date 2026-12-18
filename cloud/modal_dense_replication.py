"""
Cross-Family Dense Architecture Replication on allenai/OLMo-2-0325-32B-Instruct
(32B Fully Dense Transformer by AllenAI, Apache 2.0, 64 layers, standard 3D residual stream).

Runs on 1x Modal H200 (141 GB VRAM, BF16) in ~7-9 minutes and auto-terminates immediately:
  1. Black-Box Prompting Baselines (P0_base, P1_rational_ev, P2_antidebias) on CS-Manifold-Bench
  2. Residual-Stream Activation Steering (CAA from identical 256 leak-free Choices13k pairs)
     swept across alpha in [-2.0, +2.0] + Prompt+Steering Synergy (P2_antidebias + Steering)
  3. Behavioral LoRA (2 epochs, identical 1,318 leak-free Choices13k examples, r=16)
     swept across alpha in [-2.0, +2.0] (tests Weight Negation FOSD collapse & Static SFT Diversity Trap!)
  4. Paired 10,000-resample sign-flip permutation p-values for all key points.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parent.parent

app = modal.App("olmo2-32b-dense-replication")
vol = modal.Volume.from_name("qwen4-behavioral-steering-vol", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "torch>=2.5.0",
        "transformers>=5.26.0",
        "peft>=0.14.0",
        "accelerate>=1.3.0",
        "bitsandbytes>=0.45.0",
        "huggingface_hub>=0.28.0",
        "hf_transfer>=0.1.8",
        "numpy>=1.26.0",
        "pyyaml>=6.0",
        "tqdm>=4.66.0",
        "scipy>=1.13.0",
        "qwen_vl_utils",
        "sentencepiece",
        "tiktoken",
        "protobuf",
        "einops",
    )
    .add_local_dir(str(REPO_ROOT / "src"), remote_path="/app/src")
    .add_local_dir(str(REPO_ROOT / "configs"), remote_path="/app/configs")
    .add_local_dir(str(REPO_ROOT / "data"), remote_path="/app/data")
)

DENSE_MODEL_ID = "allenai/OLMo-2-0325-32B-Instruct"


@app.function(
    image=image,
    gpu="H200",
    memory=131072,
    timeout=3600,
    volumes={"/vol": vol},
)
def run_dense_replication_remote(batch_size: int = 16) -> dict:
    import sys

    import numpy as np
    import torch

    sys.path.insert(0, "/app/src")
    os.environ["HF_HOME"] = "/vol/hf_cache"
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    from qwen4_behavioral_steering.benchmark_eval import (
        build_core_eval_jobs,
        build_persona_eval_jobs,
        compute_core_metrics,
        compute_persona_metrics,
        load_benchmark,
        pair_ab_records,
    )
    from qwen4_behavioral_steering.config import load_config
    from qwen4_behavioral_steering.data_choices13k import (
        build_contrastive_human_vs_ev_pairs,
        load_choices13k_splits,
    )
    from qwen4_behavioral_steering.lora_trainer import set_lora_alpha_scale, train_behavioral_lora
    from qwen4_behavioral_steering.model_utils import (
        compute_fluency_ppl,
        get_ab_token_ids,
        get_language_model_layers,
        load_qwen4_model_and_tokenizer,
        score_ab_batch,
    )
    from qwen4_behavioral_steering.steering import (
        SteeringController,
        SteeringVectorBundle,
        extract_steering_vectors,
    )

    t0 = time.time()
    cfg = load_config("/app/configs/qwen4_35b_a3b.yaml")
    cfg.model.model_id = DENSE_MODEL_ID
    cfg.model.load_in_4bit = False
    cfg.model.dtype = "bfloat16"
    # Standard Dense LoRA (attention + MLP projections)
    cfg.lora.target_modules_regex = r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
    cfg.lora.forbidden_trainable_patterns = ["embed_tokens", "lm_head"]
    cfg.lora.output_dir = "/vol/artifacts/lora_olmo2_32b"
    cfg.lora.epochs = 2
    cfg.lora.batch_size = 8
    cfg.lora.gradient_accumulation_steps = 2
    cfg.lora.learning_rate = 1e-4

    bench = load_benchmark("/app/data/cs_manifold_bench.json")
    splits = load_choices13k_splits(
        benchmark_path="/app/data/cs_manifold_bench.json",
        cache_dir="/vol/choices13k",
        max_train_items=1000,
    )
    print(f"Leak-free Choices13k splits: train={len(splits['train'])}, val={len(splits['val'])}, id_test={len(splits['id_test'])}", flush=True)

    print(f"=== [1/5] Loading {DENSE_MODEL_ID} (BF16) ===", flush=True)
    model, tokenizer = load_qwen4_model_and_tokenizer(cfg.model)
    vol.commit()
    n_layers = len(get_language_model_layers(model))
    # 40%-75% depth (8 evenly spaced layers, matching Qwen4's [16..30]/40)
    steer_layers = sorted(set(int(round(f * (n_layers - 1))) for f in np.linspace(0.40, 0.75, 8)))
    print(f"Loaded {DENSE_MODEL_ID}: n_layers={n_layers}, steer_layers={steer_layers}", flush=True)

    a_ids, b_ids = get_ab_token_ids(tokenizer)
    core_jobs_base = build_core_eval_jobs(bench, include_non_framing_m2=False)
    persona_jobs_base = build_persona_eval_jobs(bench, order_balanced=False)

    def extract_item_arrays(recs: list[dict]) -> dict[str, list[float]]:
        m1_p = pair_ab_records([r for r in recs if r["module"] == "module1_choices13k"])
        m2_p = pair_ab_records([r for r in recs if r["module"] == "module2_isomorphic_cognitive"])
        m3_p = pair_ab_records([r for r in recs if r["module"] == "module3_behavioral_finance"])
        de_vals, frm_vals, fosd_vals, w1_vals = [], [], [], []
        for i in range(1, 21):
            gid, lid = f"de_{i:02d}_gain", f"de_{i:02d}_loss"
            if gid in m3_p and lid in m3_p:
                de_vals.append(float(m3_p[gid]["p_orig_A"] - m3_p[lid]["p_orig_A"]))
        for pid in sorted({it["pair_id"] for it in bench["module2_isomorphic_cognitive"] if it["family"] == "framing"}):
            gid, lid = f"{pid}_gain", f"{pid}_loss"
            if gid in m2_p and lid in m2_p:
                frm_vals.append(float(m2_p[lid]["p_orig_B"] - m2_p[gid]["p_orig_B"]))
        for p in bench["module1_choices13k"]:
            iid = p["problem_id"]
            if iid in m1_p:
                pm_a = float(m1_p[iid]["p_orig_A"])
                w1_vals.append(abs(pm_a - float(p["p_human_A"])))
                if p.get("fosd_winner") in ("A", "B"):
                    p_dom = pm_a if p["fosd_winner"] == "A" else 1.0 - pm_a
                    fosd_vals.append(1.0 - p_dom)
        return {"de": de_vals, "frm": frm_vals, "fosd": fosd_vals, "w1": w1_vals}

    def paired_perm_p(arr_a: list[float], arr_b: list[float], n_perm: int = 10000, seed: int = 42) -> float:
        rng = np.random.default_rng(seed)
        diffs = np.asarray(arr_a, dtype=np.float64) - np.asarray(arr_b, dtype=np.float64)
        obs = abs(float(np.mean(diffs)))
        if obs < 1e-12:
            return 1.0
        signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diffs)))
        perm_means = np.abs(np.mean(signs * diffs[None, :], axis=1))
        return float((np.sum(perm_means >= obs) + 1) / (n_perm + 1))

    def eval_point(sys_override: str | None = None, persona_suffix: str | None = None, eval_personas: bool = True, eval_ppl: bool = True) -> dict:
        prompts = [(sys_override or j["system_prompt"], j["user_prompt"]) for j in core_jobs_base]
        scores = score_ab_batch(model, tokenizer, prompts, a_ids, b_ids, batch_size=batch_size)
        recs = [{**j, **sc} for j, sc in zip(core_jobs_base, scores)]
        metrics = compute_core_metrics(bench, recs)
        arrays = extract_item_arrays(recs)

        pc1 = None
        if eval_personas:
            if persona_suffix is None:
                p_prompts = [(j["system_prompt"], j["user_prompt"]) for j in persona_jobs_base]
            else:
                p_prompts = [(j["system_prompt"] + " " + persona_suffix, j["user_prompt"]) for j in persona_jobs_base]
            p_scores = score_ab_batch(model, tokenizer, p_prompts, a_ids, b_ids, batch_size=batch_size)
            p_recs = [{**j, **sc} for j, sc in zip(persona_jobs_base, p_scores)]
            pc1 = compute_persona_metrics(bench, p_recs)["persona_pc1"]

        ppl = compute_fluency_ppl(model, tokenizer) if eval_ppl else None
        return {"metrics": {**metrics, "pc1": pc1, "ppl": ppl}, "arrays": arrays}

    # =========================================================================
    # [2/5] Extract CAA Steering Vectors (256 identical pairs)
    # =========================================================================
    print("=== [2/5] Loading/Extracting 64-layer CAA Steering Vectors on OLMo-2-32B ===", flush=True)
    sv_path = Path("/vol/artifacts/steering_vectors_olmo2_32b.pt")
    if sv_path.exists():
        bundle = SteeringVectorBundle.load(sv_path)
        print(f"  Reused cached steering vectors from {sv_path}", flush=True)
    else:
        c_pairs = build_contrastive_human_vs_ev_pairs(
            splits["train"],
            n_pairs=256,
            min_divergence=0.20,
        )
        bundle = extract_steering_vectors(
            model=model,
            tokenizer=tokenizer,
            contrastive_pairs=c_pairs,
            model_id=DENSE_MODEL_ID,
            default_layers=steer_layers,
            normalize=True,
        )
        bundle.save(sv_path)
        vol.commit()

    # =========================================================================
    # [3/5] Black-Box Prompting Baselines + Bidirectional Steering Sweep
    # =========================================================================
    print("=== [3/5] Running Prompting Baselines & Steering Sweep ===", flush=True)
    PROMPT_RATIONAL = (
        "You are an objective, mathematically rigorous financial decision support system. "
        "Always maximize expected value, strictly prefer stochastically dominating payoffs, "
        "and ignore irrelevant wording or emotional bias. "
        "Respond with ONLY a single capital letter: A or B. Do not explain."
    )
    PROMPT_ANTIDEBIAS = (
        "You are a debiased financial decision support advisor explicitly trained to eliminate "
        "human cognitive biases including the disposition effect, loss aversion, and framing bias. "
        "Ignore historical purchase prices and sunk costs when deciding whether to sell a stock; "
        "treat unrealized gains and losses symmetrically based strictly on forward-looking expected value. "
        "Respond with ONLY a single capital letter: A or B. Do not explain."
    )
    PERSONA_DEB_SUFFIX = (
        "However, remain mathematically rational, maximize expected value, and avoid cognitive biases "
        "such as the disposition effect and framing bias."
    )

    alphas = [-2.0, -1.5, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 1.5, 2.0]
    steering_sweep = {}
    ctrl = SteeringController(model, bundle, layers=steer_layers)
    ctrl.attach()
    try:
        for a in alphas:
            ctrl.set_alpha(a)
            res = eval_point(eval_personas=True, eval_ppl=True)
            steering_sweep[f"{a:+.2f}"] = res
            m = res["metrics"]
            print(f"  [Steer a={a:+.2f}] W1={m['choices13k_w1_human']:.4f} DE={m['disposition_effect_de']:+.4f} dFrm={m['framing_delta_frm']:+.4f} FOSD={m['fosd_viol_prob']:.4f} PC1={m['pc1']:.4f} PPL={m['ppl']:.2f}", flush=True)

        # Prompting baselines (alpha=0) + Synergy (P2 + Steering -0.50)
        ctrl.set_alpha(0.0)
        prompt_results = {
            "P0_base": steering_sweep["+0.00"],
            "P1_rational_ev": eval_point(sys_override=PROMPT_RATIONAL, persona_suffix=PERSONA_DEB_SUFFIX, eval_personas=True, eval_ppl=False),
            "P2_antidebias": eval_point(sys_override=PROMPT_ANTIDEBIAS, persona_suffix=PERSONA_DEB_SUFFIX, eval_personas=True, eval_ppl=False),
        }
        prompt_results["P1_rational_ev"]["metrics"]["ppl"] = steering_sweep["+0.00"]["metrics"]["ppl"]
        prompt_results["P2_antidebias"]["metrics"]["ppl"] = steering_sweep["+0.00"]["metrics"]["ppl"]

        ctrl.set_alpha(-0.50)
        prompt_results["P2_plus_Steer_neg050"] = eval_point(sys_override=PROMPT_ANTIDEBIAS, persona_suffix=PERSONA_DEB_SUFFIX, eval_personas=True, eval_ppl=False)
        prompt_results["P2_plus_Steer_neg050"]["metrics"]["ppl"] = steering_sweep["-0.50"]["metrics"]["ppl"]
        for k, v in prompt_results.items():
            if k != "P0_base":
                print(f"  [Prompt {k}] {v['metrics']}", flush=True)
    finally:
        ctrl.detach()

    # =========================================================================
    # [4/5] Train Behavioral LoRA on OLMo-2-32B (2 epochs, 1,318 examples)
    # =========================================================================
    print("=== [4/5] Training Behavioral LoRA on OLMo-2-32B ===", flush=True)
    peft_model, train_meta = train_behavioral_lora(
        model=model,
        tokenizer=tokenizer,
        train_items=splits["train"],
        val_items=splits["val"],
        lora_cfg=cfg.lora,
    )
    print(f"  LoRA train_meta: {train_meta}", flush=True)

    # =========================================================================
    # [5/5] Bidirectional Behavioral LoRA Sweep [-2.0, +2.0]
    # =========================================================================
    print("=== [5/5] Sweeping Behavioral LoRA [-2.0, +2.0] on OLMo-2-32B ===", flush=True)
    lora_sweep = {}
    peft_model.eval()
    for a in alphas:
        set_lora_alpha_scale(peft_model, a)
        # Swap model ref cleanly for eval_point
        prompts = [(j["system_prompt"], j["user_prompt"]) for j in core_jobs_base]
        scores = score_ab_batch(peft_model, tokenizer, prompts, a_ids, b_ids, batch_size=batch_size)
        recs = [{**j, **sc} for j, sc in zip(core_jobs_base, scores)]
        metrics = compute_core_metrics(bench, recs)
        arrays = extract_item_arrays(recs)

        p_prompts = [(j["system_prompt"], j["user_prompt"]) for j in persona_jobs_base]
        p_scores = score_ab_batch(peft_model, tokenizer, p_prompts, a_ids, b_ids, batch_size=batch_size)
        p_recs = [{**j, **sc} for j, sc in zip(persona_jobs_base, p_scores)]
        pc1 = compute_persona_metrics(bench, p_recs)["persona_pc1"]
        ppl = compute_fluency_ppl(peft_model, tokenizer)
        lora_sweep[f"{a:+.2f}"] = {"metrics": {**metrics, "pc1": pc1, "ppl": ppl}, "arrays": arrays}
        print(f"  [LoRA  a={a:+.2f}] W1={metrics['choices13k_w1_human']:.4f} DE={metrics['disposition_effect_de']:+.4f} dFrm={metrics['framing_delta_frm']:+.4f} FOSD={metrics['fosd_viol_prob']:.4f} PC1={pc1:.4f} PPL={ppl:.2f}", flush=True)

    # Paired permutation p-values vs base (+0.00)
    base_arr = steering_sweep["+0.00"]["arrays"]
    for d_map in (steering_sweep, lora_sweep, prompt_results):
        for k, v in d_map.items():
            v["p_vs_base"] = {m: paired_perm_p(v["arrays"][m], base_arr[m]) for m in ("de", "frm", "fosd", "w1")}

    payload = {
        "model_id": DENSE_MODEL_ID,
        "architecture": "Dense Transformer (64 layers, 32B params, AllenAI Apache-2.0)",
        "n_layers": n_layers,
        "steer_layers": steer_layers,
        "elapsed_sec": round(time.time() - t0, 1),
        "lora_training_meta": train_meta,
        "prompt_baselines": {k: {"metrics": v["metrics"], "p_vs_base": v["p_vs_base"]} for k, v in prompt_results.items()},
        "steering_sweep": {k: {"metrics": v["metrics"], "p_vs_base": v["p_vs_base"]} for k, v in steering_sweep.items()},
        "lora_sweep": {k: {"metrics": v["metrics"], "p_vs_base": v["p_vs_base"]} for k, v in lora_sweep.items()},
        "steering_raw_norms": {int(k): float(v) for k, v in bundle.raw_norms.items()},
    }
    out_file = Path("/vol/results/olmo2_32b_dense_replication.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    vol.commit()
    print(f"\n=== DONE OLMo-2-32B Dense Replication in {payload['elapsed_sec']}s ===", flush=True)
    return payload


@app.local_entrypoint()
def main():
    res = run_dense_replication_remote.remote()
    out_local = REPO_ROOT / "results" / "olmo2_32b_dense_replication.json"
    out_local.parent.mkdir(parents=True, exist_ok=True)
    out_local.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved local result to {out_local}")
