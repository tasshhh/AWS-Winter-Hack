"""Background monitor: re-assess every active tracking session on a schedule (EventBridge, every 10 minutes).

What it does for each active session:
  * runs the same assessment as the app (`predict_journey`), so the per-session alert state is updated and any
    alert raised while the passenger's app was closed is stored with THAT session only. The passenger sees it in
    `alerts.recent` the next time the app fetches the session (nobody else's session is touched);
  * when the journey reaches its final state it marks the session `monitor_final`, so it is not re-assessed again
    (no more railway requests). The session itself stays until the passenger fetches the final result.

What it never does: create sessions, extend their expiry, delete them, send anything to anyone, or call the
railway API itself. Railway requests happen only inside `predict_journey`, through the shared cache and the atomic
quota reservation, so identical runs are fetched once however many sessions track them.
"""
from __future__ import annotations

import logging
import time
from typing import Optional

from .deps import Services
from .errors import AppError, QuotaExhausted
from .monitoring import monitoring_state
from .service import predict_journey

log = logging.getLogger("fogmode.monitor")


async def run_monitor(services: Services, *, max_sessions: int = 200, budget_s: Optional[float] = None) -> dict:
    """One monitoring pass. Returns counters (also logged by the Lambda handler). Never raises for a single
    session's failure: one bad session must not stop the others."""
    started = time.monotonic()
    summary = {"sessions": 0, "assessed": 0, "alerts_raised": 0, "became_final": 0, "already_final": 0,
               "errors": 0, "quota_refusals": 0, "skipped_over_limit": 0, "skipped_over_budget": 0}
    records = services.tracking.list_active()
    summary["sessions"] = len(records)
    if len(records) > max_sessions:
        summary["skipped_over_limit"] = len(records) - max_sessions
        records = records[:max_sessions]
    for i, record in enumerate(records):
        if record.monitor_final:
            summary["already_final"] += 1
            continue
        if budget_s is not None and time.monotonic() - started > budget_s:
            summary["skipped_over_budget"] = sum(1 for r in records[i:] if not r.monitor_final)
            break
        try:
            assessment = await predict_journey(record.request, services)
        except QuotaExhausted:
            summary["quota_refusals"] += 1  # refused locally, no request was made; cached sessions may still work
            continue
        except AppError as exc:
            summary["errors"] += 1
            log.warning("monitor: session %s: %s", record.session_id, exc.code)
            continue
        except Exception:  # noqa: BLE001 - one session's bug must not stop the pass
            summary["errors"] += 1
            log.exception("monitor: unexpected error for session %s", record.session_id)
            continue
        summary["assessed"] += 1
        summary["alerts_raised"] += len(assessment.alerts.new)
        if monitoring_state(assessment, services.settings, services.clock()).state == "final":
            try:
                services.tracking.mark_monitor_final(record.session_id, True)
            except Exception:  # noqa: BLE001 - a database failure for one passenger must not stop the others
                # The session stays unmarked, so the next pass simply assesses it again and retries the mark.
                summary["errors"] += 1
                log.exception("monitor: could not mark session %s final", record.session_id)
                continue
            summary["became_final"] += 1
    summary["duration_ms"] = int((time.monotonic() - started) * 1000)
    return summary
