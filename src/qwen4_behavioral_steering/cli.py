"""Unified CLI entrypoints for training, steering extraction, alpha sweep, and demo."""

from __future__ import annotations

import argparse
from pathlib import Path

from .alpha_sweep import run_bidirectional_sweep
from .config import load_config
from .data_choices13k import build_contrastive_human_vs_ev_pairs, load_choices13k_splits
from .lora_trainer import train_behavioral_lora
from .model_utils import load_qwen4_model_and_tokenizer
from .steering import SteeringVectorBundle, extract_steering_vectors


def train_lora_main() -> None:
    parser = argparse.ArgumentParser(description="Train MoE-safe Behavioral QLoRA on Choices13k ID-Train.")
    parser.add_argument("--config", type=str, default="configs/qwen4_35b_a3b.yaml")
    parser.add_argument("--model-id", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-train-items", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.model_id:
        cfg.model.model_id = args.model_id
    if args.epochs is not None:
        cfg.lora.epochs = args.epochs
    if args.output_dir:
        cfg.lora.output_dir = args.output_dir

    splits = load_choices13k_splits(
        benchmark_path=cfg.evaluation.benchmark_path,
        max_train_items=args.max_train_items,
    )
    print(f"Choices13k splits (zero-leakage): train={len(splits['train'])}, val={len(splits['val'])}, id_test={len(splits['id_test'])}")
    model, tokenizer = load_qwen4_model_and_tokenizer(cfg.model)
    _, meta = train_behavioral_lora(model, tokenizer, splits["train"], splits["val"], cfg.lora)
    print(f"Saved Behavioral LoRA to {cfg.lora.output_dir}. Audit: {meta['freeze_audit']}")


def extract_steering_main() -> None:
    parser = argparse.ArgumentParser(description="Extract CAA/RepE residual-stream steering vectors.")
    parser.add_argument("--config", type=str, default="configs/qwen4_35b_a3b.yaml")
    parser.add_argument("--model-id", type=str, default=None)
    parser.add_argument("--n-pairs", type=int, default=None)
    parser.add_argument("--output-path", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.model_id:
        cfg.model.model_id = args.model_id
    if args.n_pairs is not None:
        cfg.steering.n_contrastive_pairs = args.n_pairs
    if args.output_path:
        cfg.steering.output_path = args.output_path

    splits = load_choices13k_splits(benchmark_path=cfg.evaluation.benchmark_path)
    pairs = build_contrastive_human_vs_ev_pairs(
        splits["train"],
        n_pairs=cfg.steering.n_contrastive_pairs,
        min_divergence=cfg.steering.min_human_ev_divergence,
    )
    print(f"Built {len(pairs)} order-balanced Human-vs-EV contrastive pairs.")
    model, tokenizer = load_qwen4_model_and_tokenizer(cfg.model)
    bundle = extract_steering_vectors(
        model,
        tokenizer,
        pairs,
        model_id=cfg.model.model_id,
        default_layers=cfg.steering.default_layers,
        normalize=cfg.steering.normalize_vectors,
    )
    bundle.save(cfg.steering.output_path)
    print(f"Saved steering vectors ({len(bundle.vectors)} layers) to {cfg.steering.output_path}")


def alpha_sweep_main() -> None:
    parser = argparse.ArgumentParser(description="Run full bidirectional alpha in [-2, +2] sweep.")
    parser.add_argument("--config", type=str, default="configs/qwen4_35b_a3b.yaml")
    parser.add_argument("--model-id", type=str, default=None)
    parser.add_argument("--lora-dir", type=str, default=None)
    parser.add_argument("--steering-path", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output-path", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.model_id:
        cfg.model.model_id = args.model_id
    if args.output_path:
        cfg.evaluation.output_path = args.output_path

    model, tokenizer = load_qwen4_model_and_tokenizer(cfg.model)

    steering_path = Path(args.steering_path or cfg.steering.output_path)
    bundle = SteeringVectorBundle.load(steering_path) if steering_path.exists() else None

    lora_dir = Path(args.lora_dir or cfg.lora.output_dir)
    peft_model = None
    if (lora_dir / "adapter_config.json").exists():
        from peft import PeftModel

        peft_model = PeftModel.from_pretrained(model, str(lora_dir))

    run_bidirectional_sweep(
        model=model,
        tokenizer=tokenizer,
        cfg=cfg,
        steering_bundle=bundle,
        peft_model=peft_model,
        batch_size=args.batch_size,
        save_path=cfg.evaluation.output_path,
    )
    print(f"Saved full bidirectional sweep to {cfg.evaluation.output_path}")


def demo_main() -> None:
    from scripts.demo import main as _demo_main

    _demo_main()
