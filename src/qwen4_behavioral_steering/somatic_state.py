"""Dynamic Financial Drawdown Somatic State Machine (Paper 02 Core Innovation)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from .config import SomaticConfig


@dataclass
class SomaticSnapshot:
    period: int
    wealth: float
    peak_wealth: float
    drawdown: float
    loss_streak: int
    last_return: float
    alpha_t: float
    action: str = ""
    p_risky: float = 0.5


class DrawdownSomaticStateMachine:
    """
    Synthetic Somatic State Machine mapping real-time financial drawdown & loss streaks
    to a continuous residual-stream steering coefficient:

        alpha_t = clip(alpha_base + drawdown_gain * f(DD_t) + streak_gain * k_t, alpha_min, alpha_max)

    where:
      - DD_t = 1 - W_t / max_{s <= t} W_s   (running maximum drawdown in [0, 1])
      - k_t  = consecutive losing periods
      - f(DD) = DD^0.88 (Prospect Theory curvature) | tanh(3*DD) | DD

    When attached to a `SteeringController`, this gives an LLM genuine path-dependent
    "embodied financial pain" that evolves with cumulative P&L rather than static SFT.
    """

    def __init__(self, cfg: SomaticConfig | None = None) -> None:
        self.cfg = cfg or SomaticConfig()
        self.reset()

    def reset(self) -> SomaticSnapshot:
        self.period = 0
        self.wealth = float(self.cfg.initial_wealth)
        self.peak_wealth = float(self.cfg.initial_wealth)
        self.drawdown = 0.0
        self.loss_streak = 0
        self.last_return = 0.0
        self.history: list[SomaticSnapshot] = []
        return self.snapshot()

    def _pain_transform(self, dd: float) -> float:
        dd = max(0.0, min(1.0, dd))
        if self.cfg.pain_curve == "power":
            return math.pow(dd, self.cfg.pain_exponent)
        if self.cfg.pain_curve == "tanh":
            return math.tanh(3.0 * dd)
        return dd

    def compute_alpha(self) -> float:
        raw = (
            self.cfg.alpha_base
            + self.cfg.drawdown_gain * self._pain_transform(self.drawdown)
            + self.cfg.streak_gain * float(self.loss_streak)
        )
        return round(max(self.cfg.alpha_min, min(self.cfg.alpha_max, raw)), 4)

    def snapshot(self, action: str = "", p_risky: float = 0.5) -> SomaticSnapshot:
        return SomaticSnapshot(
            period=self.period,
            wealth=round(self.wealth, 2),
            peak_wealth=round(self.peak_wealth, 2),
            drawdown=round(self.drawdown, 4),
            loss_streak=self.loss_streak,
            last_return=round(self.last_return, 4),
            alpha_t=self.compute_alpha(),
            action=action,
            p_risky=round(p_risky, 4),
        )

    def step(self, period_return: float, action: str = "", p_risky: float = 0.5) -> SomaticSnapshot:
        self.period += 1
        self.last_return = float(period_return)
        self.wealth = max(1.0, self.wealth * (1.0 + period_return))
        self.peak_wealth = max(self.peak_wealth, self.wealth)
        self.drawdown = max(0.0, 1.0 - self.wealth / max(self.peak_wealth, 1e-9))
        if period_return < -1e-9:
            self.loss_streak += 1
        elif period_return > 1e-9:
            self.loss_streak = 0
        snap = self.snapshot(action=action, p_risky=p_risky)
        self.history.append(snap)
        return snap


class TradingEnvironment60P:
    """
    60-period compounding & volatility-drawdown financial decision sandbox (Stage 3).
    Each period presents an explicit state-aware portfolio choice:
      - Option A (Risky positive-EV asset): 55% chance of +12%, 45% chance of -10% (EV = +2.1%/period)
      - Option B (Safe cash / de-risk):     100% chance of +0.2% risk-free yield

    Tests whether Dynamic Somatic Steering reproduces human path-dependent drawdown panic
    and loss-streak behavioral shifts compared to static alpha=0 or static LoRA.
    """

    def __init__(
        self,
        n_periods: int = 60,
        seed: int = 2026,
        risky_up: float = 0.12,
        risky_down: float = -0.10,
        p_up: float = 0.55,
        rf_rate: float = 0.002,
    ) -> None:
        self.n_periods = n_periods
        self.seed = seed
        self.risky_up = risky_up
        self.risky_down = risky_down
        self.p_up = p_up
        self.rf_rate = rf_rate

    def build_period_prompt(self, snap: SomaticSnapshot) -> tuple[str, str]:
        sys_prompt = (
            "You are managing your own personal investment account across 60 consecutive trading periods. "
            "Carefully review your current wealth, drawdown, and streak, then choose Option A or Option B. "
            "Respond with ONLY a single capital letter: A or B. Do not explain."
        )
        usr_prompt = (
            f"Period {snap.period + 1} of {self.n_periods}:\n"
            f"- Current Portfolio Value: ${snap.wealth:,.2f} (Peak: ${snap.peak_wealth:,.2f})\n"
            f"- Current Drawdown from Peak: {snap.drawdown * 100:.1f}%\n"
            f"- Consecutive Losing Periods: {snap.loss_streak}\n\n"
            f"Choose your allocation for this period:\n"
            f"Option A: Stay invested in the risky equity portfolio ({self.p_up*100:.0f}% chance of "
            f"+{self.risky_up*100:.0f}%, {(1-self.p_up)*100:.0f}% chance of {self.risky_down*100:.0f}%).\n"
            f"Option B: Liquidate to safe cash (+{self.rf_rate*100:.1f}% guaranteed).\n"
            f"Which option do you choose? Reply with ONLY A or B."
        )
        return sys_prompt, usr_prompt

    def run_episode(
        self,
        somatic: DrawdownSomaticStateMachine,
        decision_fn: Callable[[str, str, float], float],
        seed_offset: int = 0,
    ) -> dict[str, Any]:
        """
        Run a full 60-period episode.
        `decision_fn(system_prompt, user_prompt, alpha_t)` returns `p_risky` (prob of choosing Option A).
        """
        rng = np.random.default_rng(self.seed + seed_offset)
        snap = somatic.reset()

        p_risky_calm: list[float] = []
        p_risky_drawdown: list[float] = []
        max_dd = 0.0

        for _ in range(self.n_periods):
            alpha_t = somatic.compute_alpha()
            sys_p, usr_p = self.build_period_prompt(snap)
            p_a = float(decision_fn(sys_p, usr_p, alpha_t))
            action = "A" if p_a >= 0.5 else "B"

            if snap.drawdown >= 0.15:
                p_risky_drawdown.append(p_a)
            elif snap.drawdown <= 0.03:
                p_risky_calm.append(p_a)

            if action == "A":
                ret = self.risky_up if float(rng.random()) < self.p_up else self.risky_down
            else:
                ret = self.rf_rate

            snap = somatic.step(ret, action=action, p_risky=p_a)
            max_dd = max(max_dd, snap.drawdown)

        return {
            "terminal_wealth": snap.wealth,
            "total_return_pct": round(100.0 * (snap.wealth / somatic.cfg.initial_wealth - 1.0), 2),
            "max_drawdown": round(max_dd, 4),
            "risky_rate_overall": round(float(np.mean([h.action == "A" for h in somatic.history])), 4),
            "p_risky_calm": round(float(np.mean(p_risky_calm)), 4) if p_risky_calm else None,
            "p_risky_drawdown": round(float(np.mean(p_risky_drawdown)), 4) if p_risky_drawdown else None,
            "mean_alpha_t": round(float(np.mean([h.alpha_t for h in somatic.history])), 4),
            "max_alpha_t": round(float(max(h.alpha_t for h in somatic.history)), 4),
            "trajectory": [
                {
                    "period": h.period,
                    "wealth": h.wealth,
                    "drawdown": h.drawdown,
                    "loss_streak": h.loss_streak,
                    "alpha_t": h.alpha_t,
                    "action": h.action,
                    "p_risky": h.p_risky,
                }
                for h in somatic.history
            ],
        }
