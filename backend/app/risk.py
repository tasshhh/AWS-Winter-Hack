"""Deterministic provisional-margin fallback assessment and per-session alert deduplication.

Priority only selects alert thresholds; it never changes the arrival estimate or any
probability. Warning/critical percentages are the provisional policy from the project brief.

This module implements the heuristic fallback and demo-mode simulation used when empirical
H6 risk is unavailable (`service.py` supplies `h6_empirical_fixed_deadline` probabilities,
with `calibrated=false`, for eligible fresh `live_ml` H4 predictions when H6 is enabled).
The fallback policy is expressed as deterministic time margins: margin = latest safe station
arrival minus predicted arrival. The cutoffs are the margins at which a zero-mean normal error
with the provisional sigma would reach each threshold percentage; they are policy constants,
not a calibrated model. A simulated probability is produced only in fixture/demo mode and is
labelled so.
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
    probability_kind: str | None = None


def should_alert(previous: Notified | None, current: Notified, margin_step_min: float = 15.0) -> bool:
    """Level changes always alert. Settled outcomes ("infeasible", "missed") alert once. While elevated,
    re-alert on a 10-point probability change when probabilities exist; otherwise (heuristic-only risk)
    on a margin change of `margin_step_min`."""
    if previous is None:
        return current.level not in NON_ELEVATED
    if previous.level != current.level:
        # Moving between non-elevated states (normal, feasible, unknown) is not worth a notification.
        return not (previous.level in NON_ELEVATED and current.level in NON_ELEVATED)
    if current.level in NON_ELEVATED or current.level in SETTLED:
        return False
    if (
        previous.probability is not None
        and current.probability is not None
        and previous.probability_kind == current.probability_kind
    ):
        return abs(current.probability - previous.probability) >= 10
    if previous.margin_min is not None and current.margin_min is not None:
        return abs(current.margin_min - previous.margin_min) >= margin_step_min
    return False


@dataclass
class SessionAlerts:
    previous: Notified | None = None
    history: list[dict] = field(default_factory=list)


def apply_alert(previous, history, current, message, at, keep: int = 5, margin_step_min: float = 15.0):
    """Pure alert-dedup step shared by the in-memory and DynamoDB stores.

    Returns (new_previous, new_history, new_alerts). `new_previous is previous` means nothing changed."""
    new: list[dict] = []
    new_history = list(history)
    if should_alert(previous, current, margin_step_min):
        alert = {
            "level": current.level,
            "probability_percent": current.probability,
            "probability_kind": current.probability_kind if current.probability is not None else None,
            "message": message,
            "at": at,
        }
        new.append(alert)
        new_history = [alert, *history][:keep]
    new_previous = current if (previous is None or new) else previous
    return new_previous, new_history, new


class AlertStore:
    """In-memory per-tracking-session state (local development and tests)."""

    def __init__(self, max_sessions: int = 2000, keep: int = 5, margin_step_min: float = 15.0):
        self._sessions: dict[str, SessionAlerts] = {}
        self.max_sessions = max_sessions
        self.keep = keep
        self.margin_step_min = margin_step_min

    def history(self, session_id: str) -> list[dict]:
        """Alert history without evaluating anything (used while the current risk is unknown)."""
        state = self._sessions.get(session_id)
        return list(state.history) if state else []

    def forget(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    def evaluate(self, session_id: str, current: Notified, message: str, at: datetime) -> tuple[list[dict], list[dict]]:
        state = self._sessions.setdefault(session_id, SessionAlerts())
        if len(self._sessions) > self.max_sessions:
            self._sessions.pop(next(iter(self._sessions)))
        state.previous, state.history, new = apply_alert(
            state.previous, state.history, current, message, at, self.keep, self.margin_step_min
        )
        return new, list(state.history)
