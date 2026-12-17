"""MoE-Safe Behavioral QLoRA Trainer & Bidirectional Task Arithmetic Scaler."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from .config import LoRAConfig
from .data_choices13k import SYSTEM_PROMPT_STD, format_gamble_user_prompt
from .model_utils import (
    assert_router_frozen,
    format_chat_prompt,
    get_ab_token_ids,
    resolve_moe_safe_target_modules,
)


def attach_moe_safe_lora(model: nn.Module, lora_cfg: LoRAConfig) -> tuple[nn.Module, dict[str, Any]]:
    """
    Attach PEFT LoRA strictly to language-model Attention (full + linear) and Shared Expert layers,
    keeping MoE Router, Routed Experts, Engram PLE, Vision, and MTP 100% frozen.
    """
    from peft import LoraConfig as PeftLoraConfig, get_peft_model, prepare_model_for_kbit_training

    if getattr(model, "is_loaded_in_4bit", False) or getattr(model, "is_loaded_in_8bit", False):
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    elif hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    target_modules = resolve_moe_safe_target_modules(
        model,
        target_regex=lora_cfg.target_modules_regex,
        forbidden_patterns=lora_cfg.forbidden_trainable_patterns,
    )

    peft_cfg = PeftLoraConfig(
        r=lora_cfg.r,
        lora_alpha=lora_cfg.lora_alpha,
        lora_dropout=lora_cfg.lora_dropout,
        bias=lora_cfg.bias,
        target_modules=target_modules,
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(model, peft_cfg)

    # Hard runtime verification that zero Router / Experts / PLE / Vision / MTP params are trainable
    audit = assert_router_frozen(peft_model, lora_cfg.forbidden_trainable_patterns)
    audit["matched_target_module_count"] = len(target_modules)
    audit["sample_target_modules"] = target_modules[:6]
    return peft_model, audit


def set_lora_alpha_scale(peft_model: nn.Module, alpha_scale: float, adapter_name: str = "default") -> None:
    """
    Bidirectional Weight Interpolation / Task Arithmetic:
        theta(alpha) = theta_0 + alpha * Delta_W_carbon

    Modifies PEFT LoRA layer scaling in-place (zero weight reload overhead):
      - alpha_scale = 0.0  -> exact base model theta_0
      - alpha_scale > 0.0  -> carbonized / human-like bounded rationality (+Delta_W)
      - alpha_scale < 0.0  -> decarbonized / reverse-debiased silicon (-|alpha| * Delta_W)
    """
    from peft.tuners.lora import LoraLayer

    for mod in peft_model.modules():
        if isinstance(mod, LoraLayer) and adapter_name in mod.scaling:
            if not hasattr(mod, "_base_lora_scaling"):
                mod._base_lora_scaling = dict(mod.scaling)
            base_s = mod._base_lora_scaling[adapter_name]
            mod.scaling[adapter_name] = float(base_s) * float(alpha_scale)


def _build_training_examples(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Expand each Choices13k item into order-balanced (AB, BA) soft-target examples."""
    examples: list[dict[str, Any]] = []
    for it in items:
        examples.append(
            {
                "problem_id": it["problem_id"],
                "order": "AB",
                "system_prompt": SYSTEM_PROMPT_STD,
                "user_prompt": format_gamble_user_prompt(it["desc_A"], it["desc_B"]),
                "target_p_slot_A": float(it["p_human_A"]),
            }
        )
        examples.append(
            {
                "problem_id": it["problem_id"],
                "order": "BA",
                "system_prompt": SYSTEM_PROMPT_STD,
                "user_prompt": format_gamble_user_prompt(it["desc_B"], it["desc_A"]),
                "target_p_slot_A": float(it["p_human_B"]),
            }
        )
    return examples


def train_behavioral_lora(
    model: nn.Module,
    tokenizer: Any,
    train_items: list[dict[str, Any]],
    val_items: list[dict[str, Any]],
    lora_cfg: LoRAConfig,
) -> tuple[nn.Module, dict[str, Any]]:
    """
    Train Behavioral QLoRA on Choices13k ID-Train using exact soft human-distribution
    binary cross-entropy on the single-token A vs B log-odds:
        L = BCEWithLogits(logit_A - logit_B, p_human_A)
    This directly aligns the model's choice distribution with human empirical choice rates
    while preserving single-token output format and preventing order bias.
    """
    random.seed(lora_cfg.seed)
    torch.manual_seed(lora_cfg.seed)

    peft_model, freeze_audit = attach_moe_safe_lora(model, lora_cfg)
    peft_model.config.use_cache = False

    a_ids, b_ids = get_ab_token_ids(tokenizer)
    device = next(peft_model.parameters()).device
    a_ids_t = torch.tensor(a_ids, device=device, dtype=torch.long)
    b_ids_t = torch.tensor(b_ids, device=device, dtype=torch.long)

    train_examples = _build_training_examples(train_items)
    val_examples = _build_training_examples(val_items[:256])

    trainable_params = [p for p in peft_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=lora_cfg.learning_rate,
        weight_decay=lora_cfg.weight_decay,
    )

    steps_per_epoch = max(1, math.ceil(len(train_examples) / (lora_cfg.batch_size * lora_cfg.gradient_accumulation_steps)))
    total_steps = steps_per_epoch * lora_cfg.epochs
    warmup_steps = max(1, int(total_steps * lora_cfg.warmup_ratio))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    orig_padding_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"

    def compute_batch_loss(batch: list[dict[str, Any]]) -> tuple[torch.Tensor, float]:
        texts = [
            format_chat_prompt(tokenizer, ex["system_prompt"], ex["user_prompt"], enable_thinking=False)
            for ex in batch
        ]
        enc = tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=lora_cfg.max_length,
        ).to(device)
        out = peft_model(**enc, use_cache=False)
        last_logits = out.logits[:, -1, :].float()  # (B, V)
        log_probs = F.log_softmax(last_logits, dim=-1)
        lp_a = torch.logsumexp(log_probs.index_select(dim=-1, index=a_ids_t), dim=-1)
        lp_b = torch.logsumexp(log_probs.index_select(dim=-1, index=b_ids_t), dim=-1)
        logit_diff = lp_a - lp_b

        targets = torch.tensor(
            [ex["target_p_slot_A"] for ex in batch],
            device=device,
            dtype=torch.float32,
        )
        if not lora_cfg.use_soft_ab_loss:
            targets = (targets >= 0.5).float()

        # Soft BCE loss on A-vs-B log-odds + light format anchor so A/B keeps high probability mass
        ab_mass_nll = -torch.logsumexp(torch.stack([lp_a, lp_b], dim=-1), dim=-1).mean()
        bce = F.binary_cross_entropy_with_logits(logit_diff, targets)
        loss = bce + 0.10 * ab_mass_nll
        pred_p = torch.sigmoid(logit_diff)
        w1 = float(torch.abs(pred_p - targets).mean().item())
        return loss, w1

    history: list[dict[str, Any]] = []
    global_step = 0

    try:
        for epoch in range(1, lora_cfg.epochs + 1):
            peft_model.train()
            random.shuffle(train_examples)
            optimizer.zero_grad(set_to_none=True)

            ep_loss = 0.0
            ep_w1 = 0.0
            n_batches = 0
            pbar = tqdm(
                range(0, len(train_examples), lora_cfg.batch_size),
                desc=f"Behavioral LoRA Epoch {epoch}/{lora_cfg.epochs}",
            )
            for b_idx, start in enumerate(pbar):
                batch = train_examples[start : start + lora_cfg.batch_size]
                loss, w1 = compute_batch_loss(batch)
                (loss / lora_cfg.gradient_accumulation_steps).backward()

                ep_loss += float(loss.item())
                ep_w1 += w1
                n_batches += 1

                if (b_idx + 1) % lora_cfg.gradient_accumulation_steps == 0 or (start + lora_cfg.batch_size) >= len(train_examples):
                    torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1
                    pbar.set_postfix(loss=f"{ep_loss/n_batches:.4f}", w1=f"{ep_w1/n_batches:.4f}")

            # Validation pass
            peft_model.eval()
            val_loss_sum, val_w1_sum, val_batches = 0.0, 0.0, 0
            with torch.no_grad():
                for start in range(0, len(val_examples), lora_cfg.batch_size):
                    batch = val_examples[start : start + lora_cfg.batch_size]
                    v_loss, v_w1 = compute_batch_loss(batch)
                    val_loss_sum += float(v_loss.item())
                    val_w1_sum += v_w1
                    val_batches += 1

            rec = {
                "epoch": epoch,
                "train_loss": round(ep_loss / max(1, n_batches), 5),
                "train_w1": round(ep_w1 / max(1, n_batches), 5),
                "val_loss": round(val_loss_sum / max(1, val_batches), 5),
                "val_w1": round(val_w1_sum / max(1, val_batches), 5),
            }
            history.append(rec)
    finally:
        tokenizer.padding_side = orig_padding_side
        peft_model.config.use_cache = True
        peft_model.eval()

    out_dir = Path(lora_cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(out_dir))

    meta = {
        "freeze_audit": freeze_audit,
        "n_train_items": len(train_items),
        "n_val_items": len(val_items),
        "epochs": lora_cfg.epochs,
        "r": lora_cfg.r,
        "lora_alpha": lora_cfg.lora_alpha,
        "history": history,
    }
    (out_dir / "training_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return peft_model, meta
