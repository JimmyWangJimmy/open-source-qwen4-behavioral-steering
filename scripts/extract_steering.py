#!/usr/bin/env python3
"""Extract CAA/RepE Residual-Stream Steering Vectors -> artifacts/steering_vectors.pt."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from qwen4_behavioral_steering.cli import extract_steering_main

if __name__ == "__main__":
    extract_steering_main()
