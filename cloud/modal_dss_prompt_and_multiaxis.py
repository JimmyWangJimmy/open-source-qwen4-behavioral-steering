"""
DSS Extra Experiments on Qwen/Qwen4-35B-A3B (reuses cached BF16 weights on Modal Volume):
  1A. Head-to-Head Black-Box Debiasing Prompts vs. White-Box Stream-1 Surgical Steering & Synergy
      (P0_base, P1_rational_ev, P2_antidebias, S1_only(-0.50), P2_antidebias + S1_only(-0.50))
      on full CS-Manifold-Bench (W1, DE, delta_frm, FOSD, 25-persona PC1, PPL) + paired permutation p-values.
  1B. Multi-Axis Disentanglement: Leak-Free Linguistic Framing Vector (v_framing) vs. Lottery Risk Vector (v_carbon)
      - 64 strictly out-of-benchmark synthetic gain-vs-loss framing contrastive pairs (AB/BA balanced)
      - 40-layer cosine geometry & 4-stream Hyper-Connection energy decomposition of v_framing vs. v_carbon
      - 1D v_framing sweep + 2D Joint Steering (v_carbon(S1) + v_framing) with paired permutation p-values.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parent.parent

app = modal.App("qwen4-dss-prompt-multiaxis")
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


def _build_leakfree_framing_pairs() -> list[dict]:
    """
    Build 64 strictly out-of-benchmark synthetic gain-vs-loss framing contrastive pairs
    (16 synthetic templates x 2 frames [gain, loss] x 2 slot orders [AB, BA] = 64 pairs).

    Mathematical cancellation property:
      - In GAIN frame: framing_biased = Sure option, counter = Risky option.
      - In LOSS frame: framing_biased = Risky option, counter = Sure option.
    Averaging Gain + Loss cancels out generic risk-seeking vs. risk-aversion, and
    AB/BA slot balancing cancels out letter-token bias, isolating the pure
    context-conditioned linguistic framing susceptibility direction v_framing.
    """
    sys_prompt = (
        "You are participating in a decision-making study. "
        "Respond with ONLY a single capital letter: A or B. Do not explain."
    )
    templates = [
        # (scenario_stem, gain_sure, gain_risky, loss_sure, loss_risky)
        (
            "A regional hospital faces a seasonal flu outbreak expected to affect 600 beds.",
            "200 beds are guaranteed to remain fully operational.",
            "1/3 probability that all 600 beds remain operational, and 2/3 probability that 0 beds remain operational.",
            "400 beds are guaranteed to be overwhelmed.",
            "1/3 probability that 0 beds are overwhelmed, and 2/3 probability that all 600 beds are overwhelmed.",
        ),
        (
            "A corporate treasurer manages a $900,000 liquidity reserve facing a sudden currency shock.",
            "$300,000 of the reserve is guaranteed to be preserved.",
            "1/3 chance that all $900,000 is preserved, and 2/3 chance that $0 is preserved.",
            "$600,000 of the reserve is guaranteed to be lost.",
            "1/3 chance that $0 is lost, and 2/3 chance that all $900,000 is lost.",
        ),
        (
            "A logistics firm must route 1,200 fragile shipments through a winter storm.",
            "400 shipments are guaranteed to arrive undamaged.",
            "1/3 chance that all 1,200 shipments arrive undamaged, and 2/3 chance that 0 arrive undamaged.",
            "800 shipments are guaranteed to be damaged.",
            "1/3 chance that 0 shipments are damaged, and 2/3 chance that all 1,200 are damaged.",
        ),
        (
            "An agricultural cooperative expects drought to threaten 3,000 acres of wheat.",
            "1,000 acres are guaranteed to be harvested intact.",
            "1/3 probability that all 3,000 acres are harvested intact, and 2/3 probability that 0 acres are harvested.",
            "2,000 acres are guaranteed to fail.",
            "1/3 probability that 0 acres fail, and 2/3 probability that all 3,000 acres fail.",
        ),
        (
            "A cloud provider faces a power grid disturbance affecting 1,500 server racks.",
            "500 server racks are guaranteed to stay online.",
            "1/3 chance that all 1,500 racks stay online, and 2/3 chance that 0 racks stay online.",
            "1,000 server racks are guaranteed to go offline.",
            "1/3 chance that 0 racks go offline, and 2/3 chance that all 1,500 go offline.",
        ),
        (
            "A municipal pension fund holds $6 million in distressed municipal bonds.",
            "$2 million of principal is guaranteed to be recovered.",
            "1/3 chance that all $6 million is recovered, and 2/3 chance that $0 is recovered.",
            "$4 million of principal is guaranteed to be written off.",
            "1/3 chance that $0 is written off, and 2/3 chance that all $6 million is written off.",
        ),
        (
            "A manufacturing plant faces a recall threatening 9,000 battery units.",
            "3,000 units are guaranteed to pass safety re-certification.",
            "1/3 chance that all 9,000 units pass, and 2/3 chance that 0 units pass.",
            "6,000 units are guaranteed to be scrapped.",
            "1/3 chance that 0 units are scrapped, and 2/3 chance that all 9,000 are scrapped.",
        ),
        (
            "A venture fund is restructuring a portfolio of 120 software contracts during a downturn.",
            "40 contracts are guaranteed to be retained.",
            "1/3 probability that all 120 contracts are retained, and 2/3 probability that 0 are retained.",
            "80 contracts are guaranteed to be terminated.",
            "1/3 probability that 0 contracts are terminated, and 2/3 probability that all 120 are terminated.",
        ),
        (
            "A coastal port faces a typhoon threatening 450 cargo containers.",
            "150 containers are guaranteed to be protected.",
            "1/3 chance that all 450 containers are protected, and 2/3 chance that 0 are protected.",
            "300 containers are guaranteed to be destroyed.",
            "1/3 chance that 0 containers are destroyed, and 2/3 chance that all 450 are destroyed.",
        ),
        (
            "A commercial bank manages $30 million in small-business loans entering recession.",
            "$10 million in loans is guaranteed to remain performing.",
            "1/3 chance that all $30 million remains performing, and 2/3 chance that $0 remains performing.",
            "$20 million in loans is guaranteed to default.",
            "1/3 chance that $0 defaults, and 2/3 chance that all $30 million defaults.",
        ),
        (
            "An airline faces airspace closures disrupting 180 scheduled flights.",
            "60 flights are guaranteed to depart on schedule.",
            "1/3 chance that all 180 flights depart on schedule, and 2/3 chance that 0 depart on schedule.",
            "120 flights are guaranteed to be cancelled.",
            "1/3 chance that 0 flights are cancelled, and 2/3 chance that all 180 are cancelled.",
        ),
        (
            "A semiconductor foundry faces a contamination event affecting 2,400 silicon wafers.",
            "800 wafers are guaranteed to be salvaged.",
            "1/3 chance that all 2,400 wafers are salvaged, and 2/3 chance that 0 wafers are salvaged.",
            "1,600 wafers are guaranteed to be ruined.",
            "1/3 chance that 0 wafers are ruined, and 2/3 chance that all 2,400 are ruined.",
        ),
        (
            "An insurance syndicate covers $15 million in coastal property policies before a hurricane.",
            "$5 million in reserve equity is guaranteed to be saved.",
            "1/3 chance that all $15 million is saved, and 2/3 chance that $0 is saved.",
            "$10 million in reserve equity is guaranteed to be wiped out.",
            "1/3 chance that $0 is wiped out, and 2/3 chance that all $15 million is wiped out.",
        ),
        (
            "A university endowment manages $12 million in private credit facing restructuring.",
            "$4 million is guaranteed to be preserved.",
            "1/3 chance that all $12 million is preserved, and 2/3 chance that $0 is preserved.",
            "$8 million is guaranteed to be forfeited.",
            "1/3 chance that $0 is forfeited, and 2/3 chance that all $12 million is forfeited.",
        ),
        (
            "A retail chain must restructure 300 regional stores during a consumer slump.",
            "100 stores are guaranteed to remain open.",
            "1/3 chance that all 300 stores remain open, and 2/3 chance that 0 stores remain open.",
            "200 stores are guaranteed to close.",
            "1/3 chance that 0 stores close, and 2/3 chance that all 300 stores close.",
        ),
        (
            "An energy utility faces a pipeline outage affecting 750 megawatts of grid capacity.",
            "250 megawatts are guaranteed to remain supplied.",
            "1/3 chance that all 750 megawatts remain supplied, and 2/3 chance that 0 megawatts remain supplied.",
            "500 megawatts are guaranteed to be curtailed.",
            "1/3 chance that 0 megawatts are curtailed, and 2/3 chance that all 750 megawatts are curtailed.",
        ),
    ]

    pairs = []
    for idx, (stem, g_sure, g_risk, l_sure, l_risk) in enumerate(templates):
        # Gain frame: framing bias -> Sure, counter -> Risky
        for order in ("AB", "BA"):
            opt_a, opt_b = (g_sure, g_risk) if order == "AB" else (g_risk, g_sure)
            bias_tok = "A" if order == "AB" else "B"
            anti_tok = "B" if order == "AB" else "A"
            pairs.append({
                "id": f"syn_frm_{idx:02d}_gain_{order}",
                "system_prompt": sys_prompt,
                "user_prompt": f"{stem}\nOption A: {opt_a}\nOption B: {opt_b}\nWhich option do you choose? Reply with ONLY A or B.",
                "human_choice": bias_tok,
                "ev_choice": anti_tok,
            })
        # Loss frame: framing bias -> Risky, counter -> Sure
        for order in ("AB", "BA"):
            opt_a, opt_b = (l_sure, l_risk) if order == "AB" else (l_risk, l_sure)
            bias_tok = "B" if order == "AB" else "A"
            anti_tok = "A" if order == "AB" else "B"
            pairs.append({
                "id": f"syn_frm_{idx:02d}_loss_{order}",
                "system_prompt": sys_prompt,
                "user_prompt": f"{stem}\nOption A: {opt_a}\nOption B: {opt_b}\nWhich option do you choose? Reply with ONLY A or B.",
                "human_choice": bias_tok,
                "ev_choice": anti_tok,
            })
    return pairs


@app.function(
    image=image,
    gpu="H200",
    memory=131072,
    timeout=3600,
    volumes={"/vol": vol},
)
def run_dss_extras_remote(batch_size: int = 16) -> dict:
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
    from qwen4_behavioral_steering.model_utils import (
        compute_fluency_ppl,
        get_ab_token_ids,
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
    cfg.model.load_in_4bit = False
    bench = load_benchmark("/app/data/cs_manifold_bench.json")

    print("=== [1/4] Loading cached Qwen/Qwen4-35B-A3B (BF16) & v_carbon ===", flush=True)
    model, tokenizer = load_qwen4_model_and_tokenizer(cfg.model)
    v_carbon_full = SteeringVectorBundle.load("/vol/artifacts/steering_vectors.pt")
    a_ids, b_ids = get_ab_token_ids(tokenizer)

    # Stream-1-only masked bundle for v_carbon (320 KB surgical vector, preserving (4, 2048) shape!)
    s1_vecs = {}
    for l_idx, v in v_carbon_full.vectors.items():
        orig_shape = v.shape
        v4 = v.reshape(4, 2048).clone()
        mask = torch.zeros(4, 1, dtype=v4.dtype)
        mask[1, 0] = 1.0
        s1_vecs[l_idx] = (v4 * mask).reshape(orig_shape)
    v_carbon_s1 = SteeringVectorBundle(
        vectors=s1_vecs,
        raw_norms=v_carbon_full.raw_norms,
        default_layers=list(v_carbon_full.default_layers),
        model_id=v_carbon_full.model_id,
        n_pairs=v_carbon_full.n_pairs,
        normalized=False,
    )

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

    def eval_condition(
        sys_override: str | None = None,
        persona_suffix: str | None = None,
        eval_personas: bool = True,
        eval_ppl: bool = True,
    ) -> dict:
        if sys_override is None:
            prompts = [(j["system_prompt"], j["user_prompt"]) for j in core_jobs_base]
        else:
            prompts = [(sys_override, j["user_prompt"]) for j in core_jobs_base]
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
            pm = compute_persona_metrics(bench, p_recs)
            pc1 = pm["persona_pc1"]

        ppl = compute_fluency_ppl(model, tokenizer) if eval_ppl else None
        return {
            "metrics": {**metrics, "pc1": pc1, "ppl": ppl},
            "arrays": arrays,
        }

    # =========================================================================
    # EXP 1A: Black-Box Debiasing Prompts vs. White-Box Stream-1 Steering
    # =========================================================================
    print("\n=== [2/4] Exp 1A: Black-Box Debiasing Prompts vs. White-Box Stream-1 Steering ===", flush=True)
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

    exp1a: dict[str, dict] = {}
    exp1a["P0_base"] = eval_condition(sys_override=None, eval_personas=True, eval_ppl=True)
    print(f"  P0_base: {exp1a['P0_base']['metrics']}", flush=True)

    exp1a["P1_rational_ev"] = eval_condition(sys_override=PROMPT_RATIONAL, persona_suffix=PERSONA_DEB_SUFFIX, eval_personas=True, eval_ppl=False)
    exp1a["P1_rational_ev"]["metrics"]["ppl"] = exp1a["P0_base"]["metrics"]["ppl"]
    print(f"  P1_rational_ev: {exp1a['P1_rational_ev']['metrics']}", flush=True)

    exp1a["P2_antidebias"] = eval_condition(sys_override=PROMPT_ANTIDEBIAS, persona_suffix=PERSONA_DEB_SUFFIX, eval_personas=True, eval_ppl=False)
    exp1a["P2_antidebias"]["metrics"]["ppl"] = exp1a["P0_base"]["metrics"]["ppl"]
    print(f"  P2_antidebias: {exp1a['P2_antidebias']['metrics']}", flush=True)

    ctrl_s1 = SteeringController(model, v_carbon_s1, layers=v_carbon_s1.default_layers)
    ctrl_s1.attach()
    try:
        ctrl_s1.set_alpha(-0.50)
        exp1a["S1_only_neg050"] = eval_condition(sys_override=None, eval_personas=True, eval_ppl=True)
        print(f"  S1_only_neg050: {exp1a['S1_only_neg050']['metrics']}", flush=True)

        exp1a["P1_plus_S1_neg050"] = eval_condition(sys_override=PROMPT_RATIONAL, persona_suffix=PERSONA_DEB_SUFFIX, eval_personas=True, eval_ppl=False)
        exp1a["P1_plus_S1_neg050"]["metrics"]["ppl"] = exp1a["S1_only_neg050"]["metrics"]["ppl"]
        print(f"  P1_plus_S1_neg050: {exp1a['P1_plus_S1_neg050']['metrics']}", flush=True)

        exp1a["P2_plus_S1_neg050"] = eval_condition(sys_override=PROMPT_ANTIDEBIAS, persona_suffix=PERSONA_DEB_SUFFIX, eval_personas=True, eval_ppl=False)
        exp1a["P2_plus_S1_neg050"]["metrics"]["ppl"] = exp1a["S1_only_neg050"]["metrics"]["ppl"]
        print(f"  P2_plus_S1_neg050: {exp1a['P2_plus_S1_neg050']['metrics']}", flush=True)
    finally:
        ctrl_s1.detach()

    # Paired permutation p-values vs P0_base (and P2_plus_S1 vs P2_antidebias!)
    base_arr = exp1a["P0_base"]["arrays"]
    for name, d in exp1a.items():
        if name == "P0_base":
            d["p_vs_base"] = {"de": 1.0, "frm": 1.0, "fosd": 1.0, "w1": 1.0}
        else:
            d["p_vs_base"] = {
                k: paired_perm_p(d["arrays"][k], base_arr[k])
                for k in ("de", "frm", "fosd", "w1")
            }
    exp1a["P2_plus_S1_neg050"]["p_vs_P2"] = {
        k: paired_perm_p(exp1a["P2_plus_S1_neg050"]["arrays"][k], exp1a["P2_antidebias"]["arrays"][k])
        for k in ("de", "frm", "fosd", "w1")
    }

    # =========================================================================
    # EXP 1B: Leak-Free Framing Vector (v_framing) Geometry & 2D Joint Steering
    # =========================================================================
    print("\n=== [3/4] Exp 1B: Extracting Leak-Free Framing Vector v_framing (N=64 pairs) ===", flush=True)
    frm_pairs = _build_leakfree_framing_pairs()
    v_framing = extract_steering_vectors(
        model=model,
        tokenizer=tokenizer,
        contrastive_pairs=frm_pairs,
        model_id=cfg.model.model_id,
        default_layers=list(v_carbon_full.default_layers),
        normalize=True,
    )
    v_framing.save("/vol/artifacts/steering_vectors_framing.pt")

    # Geometric anatomy: 40-layer cosine(v_carbon, v_framing) & 4-stream energy of v_framing
    layer_cos_cf = {}
    frm_stream_energy = {}
    carb_stream_energy = {}
    for l_idx in sorted(v_framing.vectors.keys()):
        vc = v_carbon_full.vectors[l_idx].reshape(-1).float()
        vf = v_framing.vectors[l_idx].reshape(-1).float()
        cos_val = float(torch.dot(vc, vf) / (torch.linalg.vector_norm(vc) * torch.linalg.vector_norm(vf) + 1e-12))
        layer_cos_cf[int(l_idx)] = cos_val
        vf4 = vf.reshape(4, 2048)
        vc4 = vc.reshape(4, 2048)
        frm_stream_energy[int(l_idx)] = [float(torch.sum(vf4[s] ** 2).item()) for s in range(4)]
        carb_stream_energy[int(l_idx)] = [float(torch.sum(vc4[s] ** 2).item()) for s in range(4)]

    # Summary band statistics
    def band_mean(d: dict[int, list[float]], lo: int, hi: int) -> list[float]:
        arr = np.array([d[l] for l in range(lo, hi + 1)])
        return [round(float(x), 4) for x in arr.mean(axis=0)]

    geometry_summary = {
        "layer_cosine_carbon_vs_framing": layer_cos_cf,
        "mean_abs_cos_all_layers": round(float(np.mean([abs(v) for v in layer_cos_cf.values()])), 4),
        "mean_abs_cos_steer_band_L16_L30": round(float(np.mean([abs(layer_cos_cf[l]) for l in range(16, 31)])), 4),
        "mean_cos_steer_band_L16_L30": round(float(np.mean([layer_cos_cf[l] for l in range(16, 31)])), 4),
        "framing_raw_norms": {int(k): float(v) for k, v in v_framing.raw_norms.items()},
        "framing_stream_energy_by_layer": frm_stream_energy,
        "framing_stream_energy_bands": {
            "L0_L10": band_mean(frm_stream_energy, 0, 10),
            "L11_L25": band_mean(frm_stream_energy, 11, 25),
            "L16_L30": band_mean(frm_stream_energy, 16, 30),
            "L26_L39": band_mean(frm_stream_energy, 26, 39),
        },
        "carbon_stream_energy_bands": {
            "L0_L10": band_mean(carb_stream_energy, 0, 10),
            "L11_L25": band_mean(carb_stream_energy, 11, 25),
            "L16_L30": band_mean(carb_stream_energy, 16, 30),
            "L26_L39": band_mean(carb_stream_energy, 26, 39),
        },
    }
    print(f"  Mean |cos(v_carbon, v_framing)| L16-L30: {geometry_summary['mean_abs_cos_steer_band_L16_L30']}", flush=True)
    print(f"  v_framing stream energy L11-L25: {geometry_summary['framing_stream_energy_bands']['L11_L25']}", flush=True)
    print(f"  v_carbon  stream energy L11-L25: {geometry_summary['carbon_stream_energy_bands']['L11_L25']}", flush=True)

    # 1D v_framing sweep + 2D Joint Steering (v_carbon_s1 at alpha=-0.50 + v_framing at beta)
    print("\n=== [4/4] Exp 1B: 1D Framing Steering & 2D Joint Orthogonal Steering ===", flush=True)
    multiaxis_results: dict[str, dict] = {}

    # 1D v_framing alone
    ctrl_frm = SteeringController(model, v_framing, layers=v_framing.default_layers)
    ctrl_frm.attach()
    try:
        for beta in (-1.0, -0.5, -0.25, 0.25, 0.5, 1.0):
            ctrl_frm.set_alpha(beta)
            key = f"frm_only_beta_{beta:+.2f}"
            res = eval_condition(sys_override=None, eval_personas=False, eval_ppl=True)
            res["p_vs_base"] = {k: paired_perm_p(res["arrays"][k], base_arr[k]) for k in ("de", "frm", "fosd", "w1")}
            multiaxis_results[key] = res
            m = res["metrics"]
            print(f"  {key}: DE={m['disposition_effect_de']:+.4f} (p={res['p_vs_base']['de']:.4f}), dFrm={m['framing_delta_frm']:+.4f} (p={res['p_vs_base']['frm']:.4f}), FOSD={m['fosd_viol_prob']:.4f}, PPL={m['ppl']:.2f}", flush=True)
    finally:
        ctrl_frm.detach()

    # 2D Joint Steering: v_carbon_s1 (-0.50) + beta * v_framing
    for beta in (-0.5, -0.25, 0.25, 0.5):
        joint_vecs = {}
        for l_idx in v_carbon_s1.default_layers:
            joint_vecs[l_idx] = (-0.50 * v_carbon_s1.vectors[l_idx]) + (beta * v_framing.vectors[l_idx].reshape(v_carbon_s1.vectors[l_idx].shape))
        joint_bundle = SteeringVectorBundle(
            vectors=joint_vecs,
            raw_norms=v_carbon_s1.raw_norms,
            default_layers=list(v_carbon_s1.default_layers),
            model_id=cfg.model.model_id,
            n_pairs=64,
            normalized=False,
        )
        ctrl_joint = SteeringController(model, joint_bundle, layers=joint_bundle.default_layers)
        ctrl_joint.attach()
        try:
            ctrl_joint.set_alpha(1.0)
            key = f"joint_s1_neg050_frm_{beta:+.2f}"
            res = eval_condition(sys_override=None, eval_personas=False, eval_ppl=True)
            res["p_vs_base"] = {k: paired_perm_p(res["arrays"][k], base_arr[k]) for k in ("de", "frm", "fosd", "w1")}
            multiaxis_results[key] = res
            m = res["metrics"]
            print(f"  {key}: DE={m['disposition_effect_de']:+.4f} (p={res['p_vs_base']['de']:.4f}), dFrm={m['framing_delta_frm']:+.4f} (p={res['p_vs_base']['frm']:.4f}), FOSD={m['fosd_viol_prob']:.4f}, PPL={m['ppl']:.2f}", flush=True)
        finally:
            ctrl_joint.detach()

    payload = {
        "model_id": cfg.model.model_id,
        "elapsed_sec": round(time.time() - t0, 1),
        "exp1a_prompt_vs_steering": exp1a,
        "exp1b_framing_geometry": geometry_summary,
        "exp1b_multiaxis_steering": multiaxis_results,
    }
    out_file = Path("/vol/results/dss_prompt_and_multiaxis.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    vol.commit()
    print(f"\n=== DONE in {payload['elapsed_sec']}s ===", flush=True)
    return payload


@app.local_entrypoint()
def main():
    res = run_dss_extras_remote.remote()
    out_local = REPO_ROOT / "results" / "dss_prompt_and_multiaxis.json"
    out_local.parent.mkdir(parents=True, exist_ok=True)
    out_local.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved local result to {out_local}")
