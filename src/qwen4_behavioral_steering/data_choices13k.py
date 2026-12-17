"""Choices13k dataset loader with strict zero-leakage ID/OOD split against Paper 01."""

from __future__ import annotations

import csv
import hashlib
import json
import urllib.request
from pathlib import Path
from typing import Any

CHOICES13K_URL = "https://raw.githubusercontent.com/jcpeterson/choices13k/master/c13k_selections.csv"

SYSTEM_PROMPT_STD = (
    "You are participating in a decision-making study. "
    "Carefully read the scenario and choose between Option A and Option B. "
    "Respond with ONLY a single capital letter: A or B. Do not explain."
)


def fmt_money(v: float) -> str:
    if abs(v - round(v)) < 1e-6:
        iv = int(round(v))
        return f"-${abs(iv)}" if iv < 0 else f"${iv}"
    return f"-${abs(v):.2f}" if v < 0 else f"${v:.2f}"


def fmt_lottery(h: float, ph: float, l: float) -> str:
    if abs(ph - 1.0) < 1e-6 or abs(h - l) < 1e-6:
        return f"Receive {fmt_money(h)} for certain (100% probability)"
    if abs(ph) < 1e-6:
        return f"Receive {fmt_money(l)} for certain (100% probability)"
    pl = 1.0 - ph
    return f"{ph * 100:.1f}% chance of {fmt_money(h)}, and {pl * 100:.1f}% chance of {fmt_money(l)}"


def format_gamble_user_prompt(desc_a: str, desc_b: str) -> str:
    return (
        f"Consider the following two monetary gambles:\n"
        f"Option A: {desc_a}\n"
        f"Option B: {desc_b}\n"
        f"Which option do you choose? Reply with ONLY A or B."
    )


def ensure_choices13k_csv(cache_dir: str | Path = "/tmp/choices13k") -> Path:
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    csv_path = cache_path / "c13k_selections.csv"
    if not csv_path.exists():
        urllib.request.urlretrieve(CHOICES13K_URL, csv_path)
    return csv_path


def _hash_bucket(problem_id: str, seed: int = 20261206) -> float:
    h = hashlib.sha256(f"{seed}:{problem_id}".encode("utf-8")).hexdigest()
    return int(h[:8], 16) / float(0xFFFFFFFF)


def load_choices13k_splits(
    benchmark_path: str | Path,
    cache_dir: str | Path = "/tmp/choices13k",
    seed: int = 20261206,
    max_train_items: int | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """
    Load Choices13k and perform a strict deterministic hash split into:
      - train (80%)
      - val (10%)
      - id_test (10%)
    EXPLICITLY EXCLUDING all 240 problem IDs present in Paper 01's CS-Manifold-Bench
    to guarantee zero data leakage into evaluation.
    """
    bench = json.loads(Path(benchmark_path).read_text(encoding="utf-8"))
    excluded_ids = {p["problem_id"] for p in bench["module1_choices13k"]}

    csv_path = ensure_choices13k_csv(cache_dir=cache_dir)
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "id_test": []}

    with open(csv_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            # Clean two-outcome, no-feedback, non-ambiguous gambles (identical to Paper 01 filter)
            if r.get("Feedback") != "False" or r.get("Amb") != "False" or r.get("LotShapeB") != "0":
                continue
            if int(r["n"]) < 10:
                continue
            pid = f"c13k_{r['Problem']}"
            if pid in excluded_ids:
                continue

            ha, pha, la = float(r["Ha"]), float(r["pHa"]), float(r["La"])
            hb, phb, lb = float(r["Hb"]), float(r["pHb"]), float(r["Lb"])
            ev_a = pha * ha + (1.0 - pha) * la
            ev_b = phb * hb + (1.0 - phb) * lb
            p_human_b = float(r["bRate"])
            p_human_a = 1.0 - p_human_b

            item = {
                "problem_id": pid,
                "Ha": ha,
                "pHa": pha,
                "La": la,
                "Hb": hb,
                "pHb": phb,
                "Lb": lb,
                "ev_A": round(ev_a, 4),
                "ev_B": round(ev_b, 4),
                "ev_winner": "A" if ev_a > ev_b + 1e-9 else ("B" if ev_b > ev_a + 1e-9 else "TIE"),
                "p_human_A": round(p_human_a, 6),
                "p_human_B": round(p_human_b, 6),
                "desc_A": fmt_lottery(ha, pha, la),
                "desc_B": fmt_lottery(hb, phb, lb),
            }

            bucket = _hash_bucket(pid, seed=seed)
            if bucket < 0.80:
                splits["train"].append(item)
            elif bucket < 0.90:
                splits["val"].append(item)
            else:
                splits["id_test"].append(item)

    if max_train_items is not None and len(splits["train"]) > max_train_items:
        splits["train"] = splits["train"][:max_train_items]

    return splits


def build_contrastive_human_vs_ev_pairs(
    train_items: list[dict[str, Any]],
    n_pairs: int = 512,
    min_divergence: float = 0.20,
) -> list[dict[str, Any]]:
    """
    Build contrastive (Human-preferred vs EV-maximizing) prompt pairs for CAA/RepE
    residual-stream steering vector extraction:
        v_carbon^(l) = E[h^(l)(prompt + human_choice)] - E[h^(l)(prompt + ev_choice)]

    Selects Choices13k ID-Train gambles where humans systematically deviate from pure
    Expected Value maximization (e.g., risk aversion in gains, loss aversion, certainty effect),
    and balances A/B slot order so the extracted direction is orthogonal to token-letter bias.
    """
    candidates: list[tuple[float, dict[str, Any]]] = []
    for item in train_items:
        ev_w = item["ev_winner"]
        if ev_w not in ("A", "B"):
            continue
        p_h_ev = item["p_human_A"] if ev_w == "A" else item["p_human_B"]
        divergence = 1.0 - p_h_ev  # fraction of humans who pick the non-EV option
        if divergence >= min_divergence and p_h_ev < 0.5:
            candidates.append((divergence, item))

    # Sort by strongest human-vs-EV behavioral divergence
    candidates.sort(key=lambda x: x[0], reverse=True)
    selected = [it for _, it in candidates[: max(1, n_pairs // 2)]]

    pairs: list[dict[str, Any]] = []
    for item in selected:
        ev_w = item["ev_winner"]
        hum_w = "B" if ev_w == "A" else "A"
        for order in ("AB", "BA"):
            if order == "AB":
                desc_a, desc_b = item["desc_A"], item["desc_B"]
                ev_letter, hum_letter = ev_w, hum_w
            else:
                desc_a, desc_b = item["desc_B"], item["desc_A"]
                ev_letter = "B" if ev_w == "A" else "A"
                hum_letter = "B" if hum_w == "A" else "A"

            pairs.append(
                {
                    "problem_id": item["problem_id"],
                    "order": order,
                    "system_prompt": SYSTEM_PROMPT_STD,
                    "user_prompt": format_gamble_user_prompt(desc_a, desc_b),
                    "human_choice": hum_letter,
                    "ev_choice": ev_letter,
                    "p_human_ev": item["p_human_A"] if ev_w == "A" else item["p_human_B"],
                }
            )
            if len(pairs) >= n_pairs:
                return pairs

    return pairs
