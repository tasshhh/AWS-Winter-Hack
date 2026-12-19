"""Parser for RailRadar `trains/{no}/live?date=` responses.

Shape verified against two recorded responses (tests/fixtures): 12004 completed and 12003 in
progress, both for 2026-12-18. Rules:
  * last reported stop = highest-sequence passenger halt with provenance == "observed"
    (consistent with the training data, which uses reported station events)
  * delay = departure delay if it has departed, otherwise arrival delay
  * the provider's live position (possibly a non-halt) is kept separately and informationally
  * every halt's schedule and actual/predicted times are exposed for downstream use
"""
from __future__ import annotations

import datetime as dt
from typing import Any

from ..errors import ProviderUnavailable, RunNotAvailable
from ..timeutil import to_ist
from .base import HaltInfo, RunStatus


def _ts(value: str | None) -> dt.datetime | None:
    return to_ist(dt.datetime.fromisoformat(value)) if value else None


def _num(value) -> float | None:
    return None if value is None else float(value)


def _halt(s: dict) -> HaltInfo:
    return HaltInfo(
        code=s["stationCode"], name=s.get("stationName") or s["stationCode"],
        sched_arr=_ts(s.get("scheduledArrival")), sched_dep=_ts(s.get("scheduledDeparture")),
        arr=_ts(s.get("actualArrival")), dep=_ts(s.get("actualDeparture")),
        provenance=s.get("provenance"), departed=s.get("status") == "departed",
    )


def parse_live_status(raw: Any, train_number: str, origin_date: dt.date) -> RunStatus:
    try:
        data = raw["data"]
        if not raw.get("success") or data["trainNumber"] != train_number:
            raise KeyError("train")
        if data["startDate"] != origin_date.isoformat():
            raise KeyError("date")
        kinds = {str(e.get("type", "")).upper() for e in (data.get("exceptions") or []) if isinstance(e, dict)}
        if data.get("status") == "cancelled" or "CANCELLED" in kinds:
            raise RunNotAvailable(f"Train {train_number} is cancelled on {origin_date.isoformat()}.", reason="cancelled")
        halts_raw = sorted((s for s in data["route"] if s.get("isHalt")), key=lambda s: s["sequence"])
        observed = [s for s in halts_raw if s.get("provenance") == "observed"]
        if not observed:
            if data.get("status") == "not-started":
                raise RunNotAvailable("This train has not started its journey yet.", reason="not_started")
            raise ProviderUnavailable("Provider has no observed running information for this run yet.")
        stop = observed[-1]
        departed = stop.get("actualDeparture") is not None
        reported = _ts(stop["actualDeparture"] if departed else stop["actualArrival"])
        delay = stop["delayDeparture"] if departed else stop["delayArrival"]
        as_of = _ts(data["lastUpdatedAt"])
        if reported is None or delay is None or as_of is None:
            raise KeyError("observation")
        pos = data.get("currentLocation") or {}
        return RunStatus(
            train_number, origin_date, stop["stationCode"], reported, float(delay), as_of,
            halts=tuple(_halt(s) for s in halts_raw),
            run_state=data.get("status"),
            position_station_code=pos.get("stationCode"),
            position_delay_min=float(pos["delayMinutes"]) if pos.get("delayMinutes") is not None else None,
            arrival_delay_min=_num(stop.get("delayArrival")),
            departure_delay_min=_num(stop.get("delayDeparture")),
            delay_basis="departure" if departed else "arrival",
        )
    except ProviderUnavailable:
        raise
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ProviderUnavailable("Railway provider response did not match the expected format.") from exc
