"""Observation freshness checks based on the provider's own timestamps (not our fetch time)."""
from __future__ import annotations

from datetime import datetime, timedelta

from .errors import ProviderUnavailable
from .providers.base import RunStatus
from .timeutil import minutes_between


def check_observation(
    run: RunStatus, now: datetime, max_age_min: float, tolerance_min: float, completed: bool
) -> tuple[float, bool]:
    """Return (age_minutes, is_stale). Raises if any observation is timestamped in the future.

    Age is measured from the provider's last-update time. A completed run no longer updates,
    so it is never flagged stale.
    """
    limit = now + timedelta(minutes=tolerance_min)
    stamps = [run.as_of, run.last_reported_at]
    for h in run.halts:
        if h.provenance == "observed":
            stamps += [t for t in (h.arr, h.dep) if t is not None]
    if any(t > limit for t in stamps):
        raise ProviderUnavailable(
            "Railway provider returned an observation timestamped in the future; it was ignored.",
            code="provider_data_invalid",
        )
    age = max(0.0, minutes_between(now, run.as_of))
    return age, (not completed and age > max_age_min)
