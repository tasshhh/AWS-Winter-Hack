"""AWS Lambda entry point for the 10-minute monitor (EventBridge schedule). Configuration comes from the
environment (FOG_DATA_MODE, FOG_STORAGE=dynamodb, FOG_DYNAMODB_TABLE, ...), never from code."""
from __future__ import annotations

import asyncio
import json
import logging

from .config import Settings
from .deps import Services, build_services
from .monitor import run_monitor

log = logging.getLogger("fogmode.monitor")
log.setLevel(logging.INFO)

_services: Services | None = None  # reused across warm invocations


def _get_services() -> Services:
    global _services
    if _services is None:
        _services = build_services(Settings.from_env())
    return _services


def handler(event, context):
    services = _get_services()
    remaining_s = context.get_remaining_time_in_millis() / 1000 if context is not None else None
    budget = None if remaining_s is None else max(5.0, remaining_s - 15.0)  # leave time to finish and log
    summary = asyncio.run(run_monitor(services, budget_s=budget))
    summary["data_mode"] = services.settings.data_mode
    log.info(json.dumps({"event": "monitor_run", **summary}))
    return summary
