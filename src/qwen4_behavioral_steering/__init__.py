"""Qwen4-35B-A3B Behavioral Fine-Tuning, Residual-Stream Steering & Somatic State Machine."""

from .config import ProjectConfig, load_config
from .somatic_state import DrawdownSomaticStateMachine, SomaticSnapshot, TradingEnvironment60P

__all__ = [
    "ProjectConfig",
    "load_config",
    "DrawdownSomaticStateMachine",
    "SomaticSnapshot",
    "TradingEnvironment60P",
]

__version__ = "0.1.0"
