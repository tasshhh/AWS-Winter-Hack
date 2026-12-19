from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")


def now_ist() -> datetime:
    return datetime.now(timezone.utc).astimezone(IST)


def ist_datetime(day: date, minutes: int = 0) -> datetime:
    """Midnight IST of `day` plus `minutes` (may exceed 1440 for overnight runs)."""
    return datetime.combine(day, time(0), IST) + timedelta(minutes=minutes)


def ist_from_parts(day: date, clock: time) -> datetime:
    return datetime.combine(day, clock.replace(second=0, microsecond=0), IST)


def to_ist(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Timezone-aware timestamp required")
    return value.astimezone(IST)


def minutes_between(later: datetime, earlier: datetime) -> float:
    return (later - earlier).total_seconds() / 60.0
