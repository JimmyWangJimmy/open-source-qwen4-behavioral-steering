"""
Kaggle 2xT4 / P100 Lightweight Probe Script.

Note:
  Qwen/Qwen4-35B-A3B has a ~57B total weight footprint (35B MoE backbone + 20.5B Engram
  n-gram table) and requires BF16 + ~48-80GB VRAM (Modal H100/A100-80GB recommended).
  Use this Kaggle script for fast 8B scaling-law probes (e.g. meta-llama/Llama-3.1-8B-Instruct
  or Qwen/Qwen3-8B) on free Kaggle 2xT4 GPUs ($0).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from qwen4_behavioral_steering.alpha_sweep import run_bidirectional_sweep
from qwen4_behavioral_steering.config import load_config
from qwen4_behavioral_steering.data_choices13k import (
    build_contrastive_human_vs_ev_pairs,
    load_choices13k_splits,
)
from qwen4_behavioral_steering.lora_trainer import train_behavioral_lora
from qwen4_behavioral_steering.model_utils import load_qwen4_model_and_tokenizer
from qwen4_behavioral_steering.steering import extract_steering_vectors


def main() -> None:
    parser = argparse.ArgumentParser(description="Kaggle 2xT4 scaling-law probe runner.")
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen3-8B")
    parser.add_argument("--max-train-items", type=int, default=800)
    parser.add_argument("--n-pairs", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()

    cfg = load_config(ROOT / "configs" / "qwen4_35b_a3b.yaml")
    cfg.model.model_id = args.model_id
    cfg.model.dtype = "float16"  # T4 does not support native bf16
    cfg.lora.epochs = args.epochs
    cfg.evaluation.benchmark_path = str(ROOT / "data" / "cs_manifold_bench.json")
    cfg.evaluation.output_path = str(ROOT / "results" / f"alpha_sweep_probe.json")

    splits = load_choices13k_splits(cfg.evaluation.benchmark_path, max_train_items=args.max_train_items)
    model, tokenizer = load_qwen4_model_and_tokenizer(cfg.model)
    pairs = build_contrastive_human_vs_ev_pairs(splits["train"], n_pairs=args.n_pairs)
    bundle = extract_steering_vectors(model, tokenizer, pairs, model_id=args.model_id)
    bundle.save(ROOT / "artifacts" / "steering_vectors_probe.pt")

    peft_model, _ = train_behavioral_lora(model, tokenizer, splits["train"], splits["val"], cfg.lora)
    run_bidirectional_sweep(model, tokenizer, cfg, steering_bundle=bundle, peft_model=peft_model, batch_size=4)


if __name__ == "__main__":
    main()
