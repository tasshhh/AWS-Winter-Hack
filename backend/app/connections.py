"""Connecting-train departure lookup.

Three kinds of departure time are kept distinct everywhere:
  * scheduled        - from a verified timetable source (none exist yet; demo timetable is NOT verified)
  * live estimate    - scheduled + live delay of the connecting train (not fetched yet; costs quota)
  * passenger-entered- what the passenger typed; the fallback and, today, the only source used
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Optional, Protocol

from .registry import Registry
from .timeutil import ist_datetime


@dataclass(frozen=True)
class ScheduledDeparture:
    at: dt.datetime
    source: str


class ConnectionSchedule(Protocol):
    def lookup(self, train_number: str, station_code: str, on_date: dt.date) -> Optional[ScheduledDeparture]: ...


class RegistryConnectionSchedule:
    """Only returns times when the registry train is flagged as a verified current timetable."""

    def __init__(self, registry: Registry):
        self.registry = registry

    def lookup(self, train_number, station_code, on_date):
        train = self.registry.get(train_number)
        if train is None or not train.verified_current_timetable:
            return None
        idx = train.index_of(station_code)
        if idx is None:
            return None
        sched = train.stops[idx].sched_min
        return ScheduledDeparture(ist_datetime(on_date, sched % 1440), train.schedule_source)
