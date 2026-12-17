"""Residual-Stream Activation Steering (CAA / RepE) for Qwen4-35B-A3B & Dense Models."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from tqdm import tqdm

from .model_utils import format_chat_prompt, get_language_model_layers


@dataclass
class SteeringVectorBundle:
    """Container for per-layer carbon-bias residual-stream steering vectors."""

    vectors: dict[int, torch.Tensor]
    raw_norms: dict[int, float]
    default_layers: list[int]
    model_id: str
    n_pairs: int
    normalized: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)

    def save(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "vectors": {int(k): v.detach().cpu().float() for k, v in self.vectors.items()},
            "raw_norms": {int(k): float(v) for k, v in self.raw_norms.items()},
            "default_layers": [int(x) for x in self.default_layers],
            "model_id": self.model_id,
            "n_pairs": int(self.n_pairs),
            "normalized": bool(self.normalized),
            "metadata": self.metadata,
        }
        torch.save(payload, out_path)

    @classmethod
    def load(cls, path: str | Path) -> "SteeringVectorBundle":
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        return cls(
            vectors={int(k): v.float() for k, v in payload["vectors"].items()},
            raw_norms={int(k): float(v) for k, v in payload.get("raw_norms", {}).items()},
            default_layers=[int(x) for x in payload.get("default_layers", [])],
            model_id=str(payload.get("model_id", "unknown")),
            n_pairs=int(payload.get("n_pairs", 0)),
            normalized=bool(payload.get("normalized", True)),
            metadata=dict(payload.get("metadata", {})),
        )


def _extract_hidden_tensor(output: Any) -> torch.Tensor:
    """Unwrap layer output whether it is a Tensor or a tuple (hidden_states, ...)."""
    if isinstance(output, tuple):
        return output[0]
    return output


def _last_token_state(hidden: torch.Tensor) -> torch.Tensor:
    """
    Extract the final-token residual stream activation.
    Supports both standard 3D residual streams `(B, T, D)` and Qwen4 Hyper-Connections
    4D residual streams `(B, T, hc_count, D)` transparently!
    """
    if hidden.ndim == 3:
        return hidden[:, -1, :]  # (B, D)
    if hidden.ndim == 4:
        return hidden[:, -1, :, :]  # (B, hc_count, D)
    raise ValueError(f"Unexpected decoder layer output shape: {tuple(hidden.shape)}")


@torch.no_grad()
def extract_steering_vectors(
    model: nn.Module,
    tokenizer: Any,
    contrastive_pairs: list[dict[str, Any]],
    model_id: str,
    default_layers: list[int] | None = None,
    normalize: bool = True,
    max_length: int = 384,
) -> SteeringVectorBundle:
    """
    Extract per-layer Contrastive Activation Addition (CAA) steering vectors:
        v_carbon^(l) = E[h^(l)(prompt + human_choice)] - E[h^(l)(prompt + ev_choice)]

    Captures all decoder layers in one pass per example.
    """
    layers = get_language_model_layers(model)
    n_layers = len(layers)
    device = next(model.parameters()).device

    sum_diff: dict[int, torch.Tensor] = {}
    captured: dict[int, torch.Tensor] = {}
    hooks = []

    def make_hook(layer_idx: int):
        def hook_fn(_module: nn.Module, _inp: Any, output: Any) -> None:
            h = _extract_hidden_tensor(output)
            captured[layer_idx] = _last_token_state(h).detach().float().cpu().squeeze(0)

        return hook_fn

    for idx, layer in enumerate(layers):
        hooks.append(layer.register_forward_hook(make_hook(idx)))

    model.eval()
    try:
        for pair in tqdm(contrastive_pairs, desc="Extracting CAA Steering Vectors"):
            base_prompt = format_chat_prompt(
                tokenizer,
                pair["system_prompt"],
                pair["user_prompt"],
                enable_thinking=False,
            )
            hum_text = base_prompt + pair["human_choice"]
            ev_text = base_prompt + pair["ev_choice"]

            captured.clear()
            enc_h = tokenizer(hum_text, return_tensors="pt", truncation=True, max_length=max_length).to(device)
            model(**enc_h, use_cache=False)
            h_states = dict(captured)

            captured.clear()
            enc_e = tokenizer(ev_text, return_tensors="pt", truncation=True, max_length=max_length).to(device)
            model(**enc_e, use_cache=False)
            e_states = dict(captured)

            for idx in range(n_layers):
                diff = h_states[idx] - e_states[idx]
                if idx not in sum_diff:
                    sum_diff[idx] = diff.clone()
                else:
                    sum_diff[idx] += diff
    finally:
        for h in hooks:
            h.remove()

    n_pairs = max(1, len(contrastive_pairs))
    vectors: dict[int, torch.Tensor] = {}
    raw_norms: dict[int, float] = {}

    for idx in range(n_layers):
        mean_vec = sum_diff[idx] / float(n_pairs)
        norm = float(torch.linalg.vector_norm(mean_vec).item())
        raw_norms[idx] = round(norm, 6)
        if normalize and norm > 1e-8:
            vectors[idx] = mean_vec / norm
        else:
            vectors[idx] = mean_vec

    if default_layers is None:
        # 40% - 75% network depth (mid-late layers where behavioral representations concentrate)
        lo = int(0.40 * n_layers)
        hi = int(0.75 * n_layers)
        step = max(1, (hi - lo) // 8)
        default_layers = list(range(lo, hi + 1, step))

    return SteeringVectorBundle(
        vectors=vectors,
        raw_norms=raw_norms,
        default_layers=[l for l in default_layers if 0 <= l < n_layers],
        model_id=model_id,
        n_pairs=len(contrastive_pairs),
        normalized=normalize,
        metadata={"n_layers": n_layers, "vector_shape": list(vectors[0].shape)},
    )


class SteeringController:
    """
    Runtime residual-stream bidirectional steering controller.
    Applies h^(l) <- h^(l) + alpha * v_carbon^(l) on selected decoder layers.

    Supports live `set_alpha(new_alpha)` updates for the Dynamic Financial Drawdown
    Somatic State Machine without re-registering hooks.
    """

    def __init__(
        self,
        model: nn.Module,
        bundle: SteeringVectorBundle,
        alpha: float = 0.0,
        layers: list[int] | None = None,
        last_token_only: bool = False,
    ) -> None:
        self.model = model
        self.bundle = bundle
        self.alpha = float(alpha)
        self.active_layers = layers if layers is not None else list(bundle.default_layers)
        self.last_token_only = last_token_only
        self._handles: list[Any] = []
        self._cached_vecs: dict[tuple[int, torch.device, torch.dtype], torch.Tensor] = {}

    def set_alpha(self, alpha: float) -> None:
        self.alpha = float(alpha)

    def _get_vec(self, layer_idx: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (layer_idx, device, dtype)
        if key not in self._cached_vecs:
            self._cached_vecs[key] = self.bundle.vectors[layer_idx].to(device=device, dtype=dtype)
        return self._cached_vecs[key]

    def attach(self) -> "SteeringController":
        self.detach()
        decoder_layers = get_language_model_layers(self.model)

        for layer_idx in self.active_layers:
            if layer_idx not in self.bundle.vectors or layer_idx >= len(decoder_layers):
                continue

            def make_hook(l_idx: int):
                def hook_fn(_module: nn.Module, _inp: Any, output: Any) -> Any:
                    if abs(self.alpha) < 1e-9:
                        return output
                    is_tuple = isinstance(output, tuple)
                    h = output[0] if is_tuple else output
                    vec = self._get_vec(l_idx, h.device, h.dtype)
                    # Broadcast vec to match (B, T, D) or (B, T, hc_count, D)
                    while vec.ndim < h.ndim:
                        vec = vec.unsqueeze(0)

                    if self.last_token_only:
                        h_new = h.clone()
                        h_new[:, -1] = h_new[:, -1] + self.alpha * vec.squeeze(1)
                    else:
                        h_new = h + self.alpha * vec

                    if is_tuple:
                        return (h_new,) + output[1:]
                    return h_new

                return hook_fn

            self._handles.append(decoder_layers[layer_idx].register_forward_hook(make_hook(layer_idx)))
        return self

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def __enter__(self) -> "SteeringController":
        return self.attach()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.detach()
