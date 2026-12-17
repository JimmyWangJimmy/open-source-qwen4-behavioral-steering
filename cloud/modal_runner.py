"""
Modal Cloud GPU Runner for Qwen/Qwen4-35B-A3B Behavioral Steering & MoE-Safe QLoRA.

Usage (remember to unset local HTTP_PROXY if your local proxy breaks Modal gRPC):
    HTTP_PROXY="" HTTPS_PROXY="" ALL_PROXY="" modal run cloud/modal_runner.py

What this runs on 1x H100-80GB (or A100-80GB):
  1. Extracts 40-layer CAA/RepE steering vectors -> artifacts/steering_vectors.pt
  2. Trains MoE-Safe Behavioral QLoRA (Attention + Shared Expert ONLY; Router/PLE/Experts frozen)
     -> artifacts/lora_carbon/
  3. Runs full bidirectional alpha in [-2.0, +2.0] sweep on Paper 01 CS-Manifold-Bench
     (Choices13k W1/EV, DE, delta_frm, FOSD, 25-Persona PC1, PPL) + 60-period Somatic State Machine
     -> results/alpha_sweep.json
  4. Downloads all deliverables back to local `artifacts/` and `results/` directories!
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parent.parent

app = modal.App("qwen4-behavioral-steering")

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


@app.function(
    image=image,
    gpu="H200",
    memory=131072,
    timeout=4 * 3600,
    volumes={"/vol": vol},
)
def run_full_pipeline_remote(
    model_id: str = "Qwen/Qwen4-35B-A3B",
    epochs: int = 2,
    max_train_items: int = 1000,
    n_steering_pairs: int = 256,
    batch_size: int = 16,
    skip_lora: bool = False,
) -> dict:
    import sys

    sys.path.insert(0, "/app/src")
    os.environ["HF_HOME"] = "/vol/hf_cache"
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    from qwen4_behavioral_steering.alpha_sweep import run_bidirectional_sweep
    from qwen4_behavioral_steering.config import load_config
    from qwen4_behavioral_steering.data_choices13k import (
        build_contrastive_human_vs_ev_pairs,
        load_choices13k_splits,
    )
    from qwen4_behavioral_steering.lora_trainer import train_behavioral_lora
    from qwen4_behavioral_steering.model_utils import load_qwen4_model_and_tokenizer
    from qwen4_behavioral_steering.steering import SteeringVectorBundle, extract_steering_vectors

    cfg = load_config("/app/configs/qwen4_35b_a3b.yaml")
    cfg.model.model_id = model_id
    # On H200 (141GB VRAM), Qwen4-35B-A3B (~114GB BF16 incl. 20.5B Engram table) fits natively in pure BF16!
    cfg.model.load_in_4bit = False
    cfg.lora.epochs = epochs
    cfg.lora.output_dir = "/vol/artifacts/lora_carbon"
    cfg.steering.n_contrastive_pairs = n_steering_pairs
    cfg.steering.output_path = "/vol/artifacts/steering_vectors.pt"
    cfg.evaluation.benchmark_path = "/app/data/cs_manifold_bench.json"
    cfg.evaluation.output_path = "/vol/results/alpha_sweep.json"

    print(f"=== [1/4] Loading Choices13k zero-leakage splits ===")
    splits = load_choices13k_splits(
        benchmark_path=cfg.evaluation.benchmark_path,
        cache_dir="/vol/choices13k",
        max_train_items=max_train_items,
    )
    print(f"Splits: train={len(splits['train'])}, val={len(splits['val'])}, id_test={len(splits['id_test'])}")

    print(f"=== [2/4] Loading {model_id} in 4-bit NF4 ===")
    model, tokenizer = load_qwen4_model_and_tokenizer(cfg.model)
    vol.commit()

    print(f"=== [3/4] Extracting Residual-Stream Steering Vectors ({n_steering_pairs} pairs) ===")
    pairs = build_contrastive_human_vs_ev_pairs(
        splits["train"],
        n_pairs=cfg.steering.n_contrastive_pairs,
        min_divergence=cfg.steering.min_human_ev_divergence,
    )
    bundle = extract_steering_vectors(
        model,
        tokenizer,
        pairs,
        model_id=model_id,
        default_layers=cfg.steering.default_layers,
        normalize=cfg.steering.normalize_vectors,
    )
    bundle.save(cfg.steering.output_path)
    vol.commit()
    print(f"Saved steering vectors -> {cfg.steering.output_path}")

    peft_model = None
    lora_meta = None
    if not skip_lora:
        print(f"=== [3b/4] Training MoE-Safe Behavioral QLoRA (Attention + Shared Expert ONLY) ===")
        peft_model, lora_meta = train_behavioral_lora(
            model,
            tokenizer,
            splits["train"],
            splits["val"],
            cfg.lora,
        )
        vol.commit()
        print(f"Saved LoRA -> {cfg.lora.output_dir} | Audit: {lora_meta['freeze_audit']}")

    print(f"=== [4/4] Running Full Bidirectional Sweep alpha in [-2.0, +2.0] ===")
    sweep = run_bidirectional_sweep(
        model=model,
        tokenizer=tokenizer,
        cfg=cfg,
        steering_bundle=bundle,
        peft_model=peft_model,
        batch_size=batch_size,
        save_path=cfg.evaluation.output_path,
    )
    vol.commit()

    return {
        "status": "ok",
        "lora_meta": lora_meta,
        "sweep_summary_points": {
            "steering": len(sweep["steering_sweep"]),
            "lora": len(sweep["lora_sweep"]),
        },
    }


@app.local_entrypoint()
def main(
    model_id: str = "Qwen/Qwen4-35B-A3B",
    epochs: int = 2,
    max_train_items: int = 1000,
    n_steering_pairs: int = 256,
    batch_size: int = 16,
    skip_lora: bool = False,
) -> None:
    res = run_full_pipeline_remote.remote(
        model_id=model_id,
        epochs=epochs,
        max_train_items=max_train_items,
        n_steering_pairs=n_steering_pairs,
        batch_size=batch_size,
        skip_lora=skip_lora,
    )
    print("Remote pipeline completed:", json.dumps(res, indent=2))
    print("\nTo pull deliverables locally from Modal Volume:")
    print('  HTTP_PROXY="" HTTPS_PROXY="" ALL_PROXY="" modal volume get qwen4-behavioral-steering-vol /artifacts/steering_vectors.pt artifacts/steering_vectors.pt')
    print('  HTTP_PROXY="" HTTPS_PROXY="" ALL_PROXY="" modal volume get qwen4-behavioral-steering-vol /artifacts/lora_carbon artifacts/lora_carbon')
    print('  HTTP_PROXY="" HTTPS_PROXY="" ALL_PROXY="" modal volume get qwen4-behavioral-steering-vol /results/alpha_sweep.json results/alpha_sweep.json')
