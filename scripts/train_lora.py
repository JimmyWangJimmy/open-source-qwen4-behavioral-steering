#!/usr/bin/env python3
"""Train MoE-Safe Behavioral QLoRA for Qwen4-35B-A3B -> artifacts/lora_carbon/."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from qwen4_behavioral_steering.cli import train_lora_main

if __name__ == "__main__":
    train_lora_main()
