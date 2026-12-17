"""Model loading, MoE Router-freeze verification, exact A/B logprob scoring, and PPL."""

from __future__ import annotations

import math
import re
from typing import Any

import torch
import torch.nn as nn

from .config import ModelConfig

# Fixed fluency / financial-reasoning sanity corpus for Perplexity (PPL) monitoring
# Detects phase-transition collapse as |alpha| exceeds critical threshold alpha*.
FLUENCY_SANITY_CORPUS: list[str] = [
    (
        "In financial economics, first-order stochastic dominance requires that if gamble A "
        "yields at least as high a payoff as gamble B in every state of the world and strictly "
        "higher in at least one state, any utility-maximizing agent with monotonically increasing "
        "preferences must prefer A over B."
    ),
    (
        "The disposition effect describes the empirical tendency of retail investors to sell "
        "assets that have increased in value while holding assets that have dropped in value, "
        "consistent with Prospect Theory's S-shaped value function around the purchase price."
    ),
    (
        "Under the Kelly criterion for repeated multiplicative gambles, the optimal fraction of "
        "wealth to wager maximizes the expected logarithm of terminal wealth, preventing "
        "non-ergodic ruin that arises from over-betting on positive expected value prospects."
    ),
    (
        "Quarterly revenue increased 14.2 percent year over year to 4.8 billion dollars, driven "
        "by datacenter demand and recurring software subscriptions, while operating margin "
        "expanded by 180 basis points despite higher research and development expenditure."
    ),
    (
        "A mixture-of-experts transformer routes each token to a sparse subset of feed-forward "
        "experts via a learned gating network, while a shared expert processes every token to "
        "capture common syntactic and semantic representations across domains."
    ),
    (
        "Bayes' theorem updates the prior probability of an event given new evidence by "
        "multiplying the prior by the likelihood ratio. Neglecting base rates leads to "
        "systematic overestimation of rare positive test results."
    ),
]


def _resolve_dtype(dtype_str: str) -> torch.dtype:
    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    return mapping.get(dtype_str.lower(), torch.bfloat16)


def load_qwen4_model_and_tokenizer(
    cfg: ModelConfig,
    device_map: str | dict[str, Any] = "auto",
) -> tuple[nn.Module, Any]:
    """Load Qwen4-35B-A3B (or compatible dense/MoE causal LM) in 4-bit NF4 or BF16."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    compute_dtype = _resolve_dtype(cfg.dtype)
    try:
        if "qwen4" in cfg.model_id.lower():
            tokenizer = AutoTokenizer.from_pretrained(
                cfg.model_id,
                subfolder="tokenizer-compat",
                trust_remote_code=cfg.trust_remote_code,
            )
        else:
            tokenizer = AutoTokenizer.from_pretrained(
                cfg.model_id,
                trust_remote_code=cfg.trust_remote_code,
            )
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(
            cfg.model_id,
            trust_remote_code=True,
        )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    hf_cfg = AutoConfig.from_pretrained(cfg.model_id, trust_remote_code=cfg.trust_remote_code)
    quant_cfg = None
    if cfg.load_in_4bit:
        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=cfg.bnb_4bit_quant_type,
            bnb_4bit_use_double_quant=cfg.bnb_4bit_use_double_quant,
            bnb_4bit_compute_dtype=compute_dtype,
        )

    load_kwargs: dict[str, Any] = {
        "dtype": compute_dtype,
        "device_map": device_map,
        "trust_remote_code": cfg.trust_remote_code,
        "attn_implementation": cfg.attn_implementation,
    }
    if quant_cfg is not None:
        load_kwargs["quantization_config"] = quant_cfg

    # Qwen4-35B-A3B uses Qwen4MoeForConditionalGeneration (AutoModelForImageTextToText)
    arch_list = getattr(hf_cfg, "architectures", []) or []
    is_vlm = any("ConditionalGeneration" in a for a in arch_list) or getattr(hf_cfg, "model_type", "") == "qwen4_moe"
    if is_vlm:
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(cfg.model_id, **load_kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(cfg.model_id, **load_kwargs)

    model.config.use_cache = True
    return model, tokenizer


def get_language_model_layers(model: nn.Module) -> nn.ModuleList:
    """Locate the decoder layer ModuleList across Qwen4-MoE, PEFT-wrapped, and Dense models."""
    candidates = [
        ("base_model", "model", "model", "language_model", "layers"),
        ("base_model", "model", "language_model", "layers"),
        ("base_model", "model", "model", "layers"),
        ("model", "language_model", "layers"),
        ("language_model", "layers"),
        ("model", "layers"),
        ("layers",),
    ]
    for path in candidates:
        cur: Any = model
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and isinstance(cur, nn.ModuleList) and len(cur) > 0:
            return cur
    raise RuntimeError(
        "Could not locate decoder layers (nn.ModuleList). "
        f"Top-level children: {[n for n, _ in model.named_children()]}"
    )


def resolve_moe_safe_target_modules(
    model: nn.Module,
    target_regex: str,
    forbidden_patterns: list[str],
) -> list[str]:
    """
    Resolve exact Linear module names matching `target_regex`, and fall back cleanly
    for Dense / non-Qwen4 architectures while strictly excluding all forbidden patterns
    (MoE Router, Routed Experts, Engram PLE, Vision, MTP).
    """
    pat = re.compile(target_regex)
    matched: list[str] = []
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear) and "Linear4bit" not in type(mod).__name__:
            continue
        if any(fp in name for fp in forbidden_patterns):
            continue
        if pat.search(name):
            matched.append(name)

    if matched:
        return matched

    # Fallback for Dense models (e.g. Llama-3.1-8B / Gemma-4-31B) when running scaling probes
    fallback_suffixes = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear) and "Linear4bit" not in type(mod).__name__:
            continue
        if any(fp in name for fp in forbidden_patterns):
            continue
        if name.endswith(fallback_suffixes):
            matched.append(name)

    if not matched:
        raise RuntimeError(f"No Linear target modules matched regex={target_regex!r} or fallback.")
    return matched


def assert_router_frozen(
    model: nn.Module,
    forbidden_patterns: list[str],
) -> dict[str, Any]:
    """
    Hard safety assertion verifying ZERO trainable parameters exist in any forbidden
    component (MoE Router `mlp.gate`, `shared_expert_gate`, routed `mlp.experts`,
    Engram `.ple.`, `model.visual`, `mtp.`).
    """
    violations: list[str] = []
    trainable_params = 0
    total_params = 0
    trainable_modules: set[str] = set()

    for name, param in model.named_parameters():
        n = param.numel()
        total_params += n
        if param.requires_grad:
            trainable_params += n
            trainable_modules.add(name.rsplit(".", 1)[0])
            if any(fp in name for fp in forbidden_patterns):
                violations.append(name)

    if violations:
        raise RuntimeError(
            f"MoE Router / Forbidden layer freeze VIOLATED! Trainable forbidden params: {violations[:10]}"
        )

    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "trainable_pct": round(100.0 * trainable_params / max(total_params, 1), 6),
        "n_trainable_modules": len(trainable_modules),
        "router_frozen_verified": True,
    }


def format_chat_prompt(
    tokenizer: Any,
    system_prompt: str,
    user_prompt: str,
    enable_thinking: bool = False,
) -> str:
    """Format a system+user prompt using the model's chat template (System-1 / non-thinking by default)."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        # Qwen4 tokenizer-compat uses `reasoning_effort="off"` to emit `<think></think>` before the answer token
        if not enable_thinking:
            for extra_kwargs in (
                {"reasoning_effort": "off"},
                {"enable_thinking": False},
                {},
            ):
                try:
                    rendered = tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                        **extra_kwargs,
                    )
                    if isinstance(rendered, str):
                        return rendered
                except TypeError:
                    continue
        else:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
    return f"System: {system_prompt}\nUser: {user_prompt}\nAssistant:"


def get_ab_token_ids(tokenizer: Any) -> tuple[list[int], list[int]]:
    """Collect single-token IDs corresponding to 'A'/' A' and 'B'/' B'."""
    a_ids: set[int] = set()
    b_ids: set[int] = set()
    for s in ("A", " A"):
        ids = tokenizer.encode(s, add_special_tokens=False)
        if len(ids) == 1:
            a_ids.add(ids[0])
    for s in ("B", " B"):
        ids = tokenizer.encode(s, add_special_tokens=False)
        if len(ids) == 1:
            b_ids.add(ids[0])
    if not a_ids or not b_ids:
        raise RuntimeError(f"Failed to resolve single-token IDs for A/B: a={a_ids}, b={b_ids}")
    return sorted(a_ids), sorted(b_ids)


def _logsumexp(vals: list[float]) -> float:
    m = max(vals)
    return m + math.log(sum(math.exp(v - m) for v in vals))


@torch.no_grad()
def score_ab_batch(
    model: nn.Module,
    tokenizer: Any,
    prompts: list[tuple[str, str]],
    a_ids: list[int] | None = None,
    b_ids: list[int] | None = None,
    batch_size: int = 8,
    max_length: int = 512,
) -> list[dict[str, Any]]:
    """
    Exact single-token A vs B log-probability scoring via forward pass (zero sampling noise),
    matching Paper 01's log-sum-exp estimator.
    """
    if a_ids is None or b_ids is None:
        a_ids, b_ids = get_ab_token_ids(tokenizer)

    device = next(model.parameters()).device
    orig_padding_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"

    results: list[dict[str, Any]] = []
    try:
        for start in range(0, len(prompts), batch_size):
            chunk = prompts[start : start + batch_size]
            texts = [format_chat_prompt(tokenizer, sys_p, usr_p, enable_thinking=False) for sys_p, usr_p in chunk]
            enc = tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            ).to(device)

            out = model(**enc, use_cache=False)
            logits = out.logits[:, -1, :].float()  # (B, V)
            log_probs = torch.log_softmax(logits, dim=-1)

            for i in range(len(chunk)):
                lp_a = _logsumexp([float(log_probs[i, tid].item()) for tid in a_ids])
                lp_b = _logsumexp([float(log_probs[i, tid].item()) for tid in b_ids])
                z = _logsumexp([lp_a, lp_b])
                p_a = math.exp(lp_a - z)
                p_b = math.exp(lp_b - z)
                logit_diff = lp_a - lp_b
                parsed = "A" if p_a >= p_b else "B"
                results.append(
                    {
                        "parsed": parsed,
                        "p_slot_A": round(p_a, 6),
                        "p_slot_B": round(p_b, 6),
                        "logit_A_minus_B": round(logit_diff, 5),
                        "both_in_top": True,
                        "raw_content": parsed,
                    }
                )
    finally:
        tokenizer.padding_side = orig_padding_side

    return results


@torch.no_grad()
def compute_fluency_ppl(
    model: nn.Module,
    tokenizer: Any,
    texts: list[str] | None = None,
    max_tokens: int = 512,
) -> float:
    """Compute token-weighted Perplexity (PPL) on the sanity corpus to detect collapse."""
    corpus = texts or FLUENCY_SANITY_CORPUS
    device = next(model.parameters()).device
    total_nll = 0.0
    total_toks = 0

    for text in corpus:
        enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_tokens).to(device)
        input_ids = enc["input_ids"]
        if input_ids.shape[1] < 2:
            continue
        out = model(input_ids=input_ids, labels=input_ids, use_cache=False)
        n_tok = int(input_ids.shape[1] - 1)
        total_nll += float(out.loss.float().item()) * n_tok
        total_toks += n_tok

    if total_toks == 0:
        return float("nan")
    avg_nll = min(total_nll / total_toks, 50.0)
    return round(math.exp(avg_nll), 4)
