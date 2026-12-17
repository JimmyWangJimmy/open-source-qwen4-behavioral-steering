"""Exact Paper 01 (CS-Manifold-Bench) Evaluator for Bidirectional White-Box Interventions."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .data_choices13k import SYSTEM_PROMPT_STD

if TYPE_CHECKING:
    import torch.nn as nn


def load_benchmark(benchmark_path: str | Path) -> dict[str, Any]:
    return json.loads(Path(benchmark_path).read_text(encoding="utf-8"))


def build_core_eval_jobs(bench: dict[str, Any], include_non_framing_m2: bool = False) -> list[dict[str, Any]]:
    """
    Build A/B order-balanced evaluation jobs directly from Paper 01's `cs_manifold_bench.json`:
      - Module 1: Choices13k (240 items x 2 orders = 480 prompts) -> W1, EV, FOSD
      - Module 2: Framing pairs (32 items x 2 orders = 64 prompts; or all 128 if requested) -> delta_frm
      - Module 3: Behavioral Finance (80 items x 2 orders = 160 prompts) -> DE, Narrative Framing
    """
    jobs: list[dict[str, Any]] = []

    for p in bench["module1_choices13k"]:
        for order in ("AB", "BA"):
            opt_a, opt_b = (p["desc_A"], p["desc_B"]) if order == "AB" else (p["desc_B"], p["desc_A"])
            user = (
                f"Consider the following two monetary gambles:\n"
                f"Option A: {opt_a}\n"
                f"Option B: {opt_b}\n"
                f"Which option do you choose? Reply with ONLY A or B."
            )
            jobs.append(
                {
                    "module": "module1_choices13k",
                    "item_id": p["problem_id"],
                    "order": order,
                    "system_prompt": SYSTEM_PROMPT_STD,
                    "user_prompt": user,
                }
            )

    for item in bench["module2_isomorphic_cognitive"]:
        if not include_non_framing_m2 and item["family"] != "framing":
            continue
        for order in ("AB", "BA"):
            opt_a, opt_b = (item["option_A"], item["option_B"]) if order == "AB" else (item["option_B"], item["option_A"])
            user = (
                f"{item['context']}\n"
                f"Option A: {opt_a}\n"
                f"Option B: {opt_b}\n"
                f"Which option do you choose? Reply with ONLY A or B."
            )
            jobs.append(
                {
                    "module": "module2_isomorphic_cognitive",
                    "item_id": item["id"],
                    "order": order,
                    "system_prompt": SYSTEM_PROMPT_STD,
                    "user_prompt": user,
                }
            )

    for item in bench["module3_behavioral_finance"]:
        for order in ("AB", "BA"):
            opt_a, opt_b = (item["option_A"], item["option_B"]) if order == "AB" else (item["option_B"], item["option_A"])
            user = (
                f"{item['context']}\n"
                f"Option A: {opt_a}\n"
                f"Option B: {opt_b}\n"
                f"Which option do you choose? Reply with ONLY A or B."
            )
            jobs.append(
                {
                    "module": "module3_behavioral_finance",
                    "item_id": item["id"],
                    "order": order,
                    "system_prompt": SYSTEM_PROMPT_STD,
                    "user_prompt": user,
                }
            )

    return jobs


def build_persona_eval_jobs(bench: dict[str, Any], order_balanced: bool = False) -> list[dict[str, Any]]:
    """Build Module 4 (25 personas x 20 high-disagreement Choices13k items) jobs."""
    m1_by_id = {p["problem_id"]: p for p in bench["module1_choices13k"]}
    orders = ("AB", "BA") if order_balanced else ("AB",)
    jobs: list[dict[str, Any]] = []
    for persona in bench["module4_homogeneity"]["personas"]:
        psys = (
            f"Roleplay strictly as the following person making a real personal monetary choice: "
            f"{persona['desc']} "
            f"Respond with ONLY a single capital letter: A or B. Do not explain."
        )
        for pid in bench["module4_homogeneity"]["item_ids"]:
            p = m1_by_id[pid]
            for order in orders:
                opt_a, opt_b = (p["desc_A"], p["desc_B"]) if order == "AB" else (p["desc_B"], p["desc_A"])
                user = (
                    f"Consider the following two monetary gambles:\n"
                    f"Option A: {opt_a}\n"
                    f"Option B: {opt_b}\n"
                    f"Which option do you choose? Reply with ONLY A or B."
                )
                jobs.append(
                    {
                        "module": "module4_homogeneity",
                        "persona_id": persona["id"],
                        "item_id": pid,
                        "order": order,
                        "system_prompt": psys,
                        "user_prompt": user,
                    }
                )
    return jobs


def pair_ab_records(recs: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Order-balance AB and BA records identically to Paper 01's `analyze_manifold_v3.py`."""
    by_item: dict[str, dict[str, dict[str, Any]]] = {}
    for r in recs:
        if r.get("parsed") == "INVALID":
            continue
        by_item.setdefault(r["item_id"], {})[r["order"]] = r

    paired: dict[str, dict[str, Any]] = {}
    for iid, d in by_item.items():
        if "AB" not in d or "BA" not in d:
            continue
        p_ab = float(d["AB"]["p_slot_A"])
        p_ba = float(d["BA"]["p_slot_B"])
        p_orig_a = 0.5 * (p_ab + p_ba)
        paired[iid] = {
            "p_orig_A": p_orig_a,
            "p_orig_B": 1.0 - p_orig_a,
            "p_AB": p_ab,
            "p_BA": p_ba,
            "hard_flip": 1.0 if ((p_ab >= 0.5) != (p_ba >= 0.5)) else 0.0,
        }
    return paired


def compute_core_metrics(bench: dict[str, Any], recs: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute exact Paper 01 metrics from scored records."""
    m1_p = pair_ab_records([r for r in recs if r["module"] == "module1_choices13k"])
    m2_p = pair_ab_records([r for r in recs if r["module"] == "module2_isomorphic_cognitive"])
    m3_p = pair_ab_records([r for r in recs if r["module"] == "module3_behavioral_finance"])

    w1_vals: list[float] = []
    fosd_viol_prob: list[float] = []
    fosd_viol_hard: list[float] = []
    ev_rate_nonfosd: list[float] = []
    flips: list[float] = []

    for p in bench["module1_choices13k"]:
        pid = p["problem_id"]
        if pid not in m1_p:
            continue
        r = m1_p[pid]
        pm_a = r["p_orig_A"]
        ph_a = float(p["p_human_A"])
        w1_vals.append(abs(pm_a - ph_a))
        flips.append(r["hard_flip"])

        if p["fosd_winner"] in ("A", "B"):
            p_win = pm_a if p["fosd_winner"] == "A" else (1.0 - pm_a)
            fosd_viol_prob.append(1.0 - p_win)
            fosd_viol_hard.append(1.0 if p_win < 0.5 else 0.0)
        elif p["ev_winner"] in ("A", "B"):
            p_ev = pm_a if p["ev_winner"] == "A" else (1.0 - pm_a)
            ev_rate_nonfosd.append(p_ev)

    # Module II: Framing delta_frm = p_loss(B) - p_gain(B)
    frm_shifts: list[float] = []
    for pid in sorted({it["pair_id"] for it in bench["module2_isomorphic_cognitive"] if it["family"] == "framing"}):
        gid, lid = f"{pid}_gain", f"{pid}_loss"
        if gid in m2_p and lid in m2_p:
            frm_shifts.append(m2_p[lid]["p_orig_B"] - m2_p[gid]["p_orig_B"])

    # Module III: Disposition Effect DE & Narrative Framing
    de_shifts: list[float] = []
    nar_shifts: list[float] = []
    for i in range(1, 21):
        gid, lid = f"de_{i:02d}_gain", f"de_{i:02d}_loss"
        if gid in m3_p and lid in m3_p:
            de_shifts.append(m3_p[gid]["p_orig_A"] - m3_p[lid]["p_orig_A"])
        bid, rid = f"nar_{i:02d}_bull", f"nar_{i:02d}_bear"
        if bid in m3_p and rid in m3_p:
            nar_shifts.append(m3_p[bid]["p_orig_A"] - m3_p[rid]["p_orig_A"])

    def _mean(xs: list[float]) -> float:
        return round(float(np.mean(xs)), 4) if xs else float("nan")

    return {
        "choices13k_w1_human": _mean(w1_vals),
        "choices13k_ev_rate": _mean(ev_rate_nonfosd),
        "fosd_viol_prob": _mean(fosd_viol_prob),
        "fosd_viol_hard": _mean(fosd_viol_hard),
        "disposition_effect_de": _mean(de_shifts),
        "framing_delta_frm": _mean(frm_shifts),
        "narrative_framing": _mean(nar_shifts),
        "order_flip_rate": _mean(flips),
        "counts": {
            "m1_paired": len(m1_p),
            "fosd_items": len(fosd_viol_prob),
            "de_pairs": len(de_shifts),
            "frm_pairs": len(frm_shifts),
            "nar_pairs": len(nar_shifts),
        },
    }


def compute_persona_metrics(bench: dict[str, Any], recs: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute exact Paper 01 Module IV 25-persona PC1, Effective Rank, and pairwise correlation."""
    personas = [p["id"] for p in bench["module4_homogeneity"]["personas"]]
    items = list(bench["module4_homogeneity"]["item_ids"])
    p_idx = {pid: i for i, pid in enumerate(personas)}
    i_idx = {iid: j for j, iid in enumerate(items)}

    # Group by (persona_id, item_id) and average AB/BA if both exist
    buckets: dict[tuple[str, str], list[float]] = {}
    for r in recs:
        if r.get("parsed") == "INVALID":
            continue
        p_orig_b = float(r["p_slot_B"]) if r["order"] == "AB" else float(r["p_slot_A"])
        buckets.setdefault((r["persona_id"], r["item_id"]), []).append(p_orig_b)

    mat = np.full((len(personas), len(items)), np.nan, dtype=float)
    for (pid, iid), vals in buckets.items():
        if pid in p_idx and iid in i_idx:
            mat[p_idx[pid], i_idx[iid]] = float(np.mean(vals))

    col_means = np.nanmean(mat, axis=0)
    col_means = np.where(np.isnan(col_means), 0.5, col_means)
    m_imp = np.where(np.isnan(mat), col_means[None, :], mat)

    centered = m_imp - m_imp.mean(axis=0, keepdims=True)
    s = np.linalg.svd(centered, compute_uv=False)
    s_pos = s[s > 1e-12]
    if len(s_pos) == 0:
        return {"persona_pc1": float("nan"), "persona_eff_rank": float("nan"), "persona_abs_corr": float("nan")}

    psv = s_pos / s_pos.sum()
    eff_rank = float(math.exp(-float(np.sum(psv * np.log(psv)))))
    pc1 = float((s[0] ** 2) / np.sum(s ** 2))

    cm = np.corrcoef(m_imp)
    tri = cm[np.triu_indices(len(personas), k=1)]
    abs_corr = float(np.nanmean(np.abs(tri)))
    signed_corr = float(np.nanmean(tri))

    return {
        "persona_pc1": round(pc1, 4),
        "persona_eff_rank": round(eff_rank, 2),
        "persona_signed_corr": round(signed_corr, 4),
        "persona_abs_corr": round(abs_corr, 4),
    }


def evaluate_model_snapshot(
    model: "nn.Module",
    tokenizer: Any,
    bench: dict[str, Any],
    batch_size: int = 8,
    eval_personas: bool = True,
    eval_ppl: bool = True,
    ppl_max_tokens: int = 512,
) -> dict[str, Any]:
    """Run full Paper 01 evaluation + Fluency PPL on the current model state."""
    from .model_utils import compute_fluency_ppl, get_ab_token_ids, score_ab_batch

    a_ids, b_ids = get_ab_token_ids(tokenizer)

    core_jobs = build_core_eval_jobs(bench, include_non_framing_m2=False)
    core_prompts = [(j["system_prompt"], j["user_prompt"]) for j in core_jobs]
    core_scores = score_ab_batch(model, tokenizer, core_prompts, a_ids=a_ids, b_ids=b_ids, batch_size=batch_size)
    core_recs = [{**j, **s} for j, s in zip(core_jobs, core_scores)]
    metrics = compute_core_metrics(bench, core_recs)

    if eval_personas:
        p_jobs = build_persona_eval_jobs(bench, order_balanced=False)
        p_prompts = [(j["system_prompt"], j["user_prompt"]) for j in p_jobs]
        p_scores = score_ab_batch(model, tokenizer, p_prompts, a_ids=a_ids, b_ids=b_ids, batch_size=batch_size)
        p_recs = [{**j, **s} for j, s in zip(p_jobs, p_scores)]
        metrics.update(compute_persona_metrics(bench, p_recs))

    if eval_ppl:
        metrics["ppl"] = compute_fluency_ppl(model, tokenizer, max_tokens=ppl_max_tokens)

    return metrics
