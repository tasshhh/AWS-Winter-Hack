"""Server-side stopping rule for tracked journeys.

The frontend does not decide when to stop; it reads `monitoring.state`. When it is `final` the backend has
already closed the session (so it stops consuming railway quota and 10-minute monitor runs), the frontend stops
polling and keeps the last result it received.

  unsupported                    the journey cannot be assessed; nothing to monitor
  journey_completed              destination reached, no commitment to assess
  commitment_assessed            destination reached and a personal commitment has its final outcome
  connection_outcome_established the connecting train's departure was OBSERVED and the outcome is settled
  monitoring_window_ended        our train arrived (or the connecting train left) but the connection is still
                                 uncertain, and the bounded extra monitoring window has run out
"""
from __future__ import annotations

import datetime as dt

from .config import Settings
from .schemas import MonitoringOut, PredictionResponse

SETTLED = ("feasible", "infeasible", "missed")


def monitoring_state(assessment: PredictionResponse, settings: Settings, now: dt.datetime) -> MonitoringOut:
    if not assessment.supported:
        return MonitoringOut(state="final", reason="unsupported")
    c = assessment.commitment
    completed = assessment.journey_status == "completed"
    kind = c.type if c is not None else "none"

    if kind == "connection":
        dep = c.connection.departure if c.connection else None
        if dep is not None and dep.departure_state == "departed" and c.risk_level in SETTLED:
            return MonitoringOut(state="final", reason="connection_outcome_established")
        # Uncertain connection: keep going, but only for a bounded window once there is nothing left to wait for
        # on the primary train (it arrived) or the connecting train has (apparently) left.
        departure_passed = dep is not None and dep.departure_state in ("departed", "unconfirmed")
        if completed or departure_passed:
            anchor = dep.used if dep is not None else now
            if completed and assessment.current is not None:
                anchor = max(anchor, assessment.current.last_reported_at)  # stable, unlike "now"
            final_by = anchor + dt.timedelta(minutes=settings.monitor_window_min)
            if now >= final_by:
                return MonitoringOut(state="final", reason="monitoring_window_ended")
            return MonitoringOut(state="active", reason="connection_uncertain", final_by=final_by)
        return MonitoringOut(state="active", reason="journey_in_progress")

    if completed:
        settled = kind == "personal" and c.available and c.risk_level in SETTLED
        return MonitoringOut(state="final", reason="commitment_assessed" if settled else "journey_completed")
    return MonitoringOut(state="active", reason="journey_in_progress")
