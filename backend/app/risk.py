"""Deterministic commitment assessment and per-session alert deduplication.

Priority only selects alert thresholds; it never changes the arrival estimate or any
probability. Warning/critical percentages are the provisional policy from the project brief.

Until validated uncertainty exists we do NOT report a probability by default. The provisional
policy is expressed as deterministic time margins: margin = latest safe station arrival minus
predicted arrival. The cutoffs are the margins at which a zero-mean normal error with the
provisional sigma would reach each threshold percentage; they are policy constants, not a
calibrated model. A simulated probability is produced only in demo mode and is labelled so.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from statistics import NormalDist

POLICY = {1: (60, 85), 2: (45, 75), 3: (30, 60), 4: (20, 45), 5: (10, 30)}
LEVELS = ("normal", "warning", "critical")
_N = NormalDist()


def margin_cutoffs(priority: int, sigma_min: float) -> dict[str, float]:
    warn, crit = POLICY[priority]
    # miss iff margin <= -sigma * z(p) for threshold p
    return {
        "warning_at_or_below_min": round(-sigma_min * _N.inv_cdf(warn / 100), 1),
        "critical_at_or_below_min": round(-sigma_min * _N.inv_cdf(crit / 100), 1),
    }


def level_for_margin(margin_min: float, priority: int, sigma_min: float) -> str:
    c = margin_cutoffs(priority, sigma_min)
    if margin_min <= c["critical_at_or_below_min"]:
        return "critical"
    if margin_min <= c["warning_at_or_below_min"]:
        return "warning"
    return "normal"


def miss_probability_pct(margin_min: float, sigma_min: float) -> float:
    """Closed-form normal miss probability under the provisional sigma. Heuristic/demo only."""
    return 100 * _N.cdf(-margin_min / sigma_min)


def demo_probability(margin_min: float, sigma_min: float) -> int:
    return round(miss_probability_pct(margin_min, sigma_min))


def level_for_probability(probability: float, priority: int) -> str:
    warn, crit = POLICY[priority]
    return "critical" if probability >= crit else "warning" if probability >= warn else "normal"


SETTLED = ("feasible", "infeasible", "missed")
NON_ELEVATED = ("normal", "feasible", "unknown")


@dataclass(frozen=True)
class Notified:
    level: str
    probability: int | None
    margin_min: float | None = None


def should_alert(previous: Notified | None, current: Notified, margin_step_min: float = 15.0) -> bool:
    """Level changes always alert. Settled outcomes ("infeasible", "missed") alert once. While elevated,
    re-alert on a 10-point probability change when probabilities exist; otherwise (heuristic-only risk)
    on a margin change of `margin_step_min`."""
    if previous is None:
        return current.level not in NON_ELEVATED
    if previous.level != current.level:
        return True
    if current.level in NON_ELEVATED or current.level in SETTLED:
        return False
    if previous.probability is not None and current.probability is not None:
        return abs(current.probability - previous.probability) >= 10
    if previous.margin_min is not None and current.margin_min is not None:
        return abs(current.margin_min - previous.margin_min) >= margin_step_min
    return False


@dataclass
class SessionAlerts:
    previous: Notified | None = None
    history: list[dict] = field(default_factory=list)


class AlertStore:
    """In-memory per-tracking-session state. Swap for DynamoDB when background checks arrive."""

    def __init__(self, max_sessions: int = 2000, keep: int = 5, margin_step_min: float = 15.0):
        self._sessions: dict[str, SessionAlerts] = {}
        self.max_sessions = max_sessions
        self.keep = keep
        self.margin_step_min = margin_step_min

    def evaluate(self, session_id: str, current: Notified, message: str, at: datetime) -> tuple[list[dict], list[dict]]:
        state = self._sessions.setdefault(session_id, SessionAlerts())
        if len(self._sessions) > self.max_sessions:
            self._sessions.pop(next(iter(self._sessions)))
        new: list[dict] = []
        if should_alert(state.previous, current, self.margin_step_min):
            alert = {
                "level": current.level,
                "probability_percent": current.probability,
                "message": message,
                "at": at,
            }
            new.append(alert)
            state.history = [alert, *state.history][: self.keep]
        if state.previous is None or new:
            state.previous = current
        return new, list(state.history)
