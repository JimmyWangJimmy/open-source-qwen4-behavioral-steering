#!/usr/bin/env python3
"""Run Full Bidirectional alpha in [-2.0, +2.0] Sweep -> results/alpha_sweep.json."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from qwen4_behavioral_steering.cli import alpha_sweep_main

if __name__ == "__main__":
    alpha_sweep_main()
