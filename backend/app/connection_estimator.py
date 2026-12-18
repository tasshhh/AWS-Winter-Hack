"""Estimate when a connecting train will leave the passenger's boarding station.

Order of preference (each step labelled in the response; nothing is silently substituted):
  1. Our trained model (arrival) + scheduled halt duration -- only if the model supports the
     train/station, is available, AND the halt-duration approximation is validated (off by default).
  2. RailRadar live status of the connecting train (observed departure, provider estimate, or a
     labelled carry-forward of its latest observed delay). Fetched through the shared cache,
     only inside the monitoring window before departure, and only if quota allows.
  3. Passenger-entered departure (fallback). Verified scheduled departures do not exist yet;
     the provider's schedule is shown for reference but is not treated as verified.

A train never departs before its scheduled departure, so every live estimate is clamped to it.
We invent no uncertainty distribution here: the result is a single labelled estimate.
"""
from __future__ import annotations

import datetime as dt
from typing import Optional

from .deps import Services
from .engine import PredictionContext
from .errors import AppError, ModelUnavailable
from .freshness import check_observation
from .providers.base import HaltInfo, RunStatus
from .registry import Train
from .schemas import DepartureOut, SourceInfo, STATION_RE
from .timeutil import ist_datetime, minutes_between

SCHEDULE_MISMATCH_MIN = 30.0


def _model_support(train: Optional[Train], code: Optional[str]) -> dict:
    if train is None:
        return {"supported": False, "reason": "Train is outside the verified model coverage."}
    if not train.coverage_verified:
        return {"supported": False, "reason": "Model coverage for this train has not been verified."}
    idx = train.index_of(code) if code else None
    if idx is None or train.stops[idx].coverage != "ml":
        return {"supported": False, "reason": "Boarding station is outside the model's coverage for this train."}
    return {"supported": True, "reason": "Train and station are within verified model coverage."}


def _origin_date(train: Optional[Train], code: Optional[str], entered: dt.datetime) -> dt.date:
    idx = train.index_of(code) if (train and code) else None
    offset = train.boarding_day_offset(idx) if idx is not None else 0
    return entered.date() - dt.timedelta(days=offset)


async def estimate_departure(
    services: Services, conn_train: str, station_text: str, entered: dt.datetime
) -> tuple[DepartureOut, list[str]]:
    s = services.settings
    warnings: list[str] = []
    reg = services.registry
    code = reg.resolve_station(station_text) or (
        station_text.strip().upper() if STATION_RE.match(station_text.strip()) else None
    )
    train = reg.get(conn_train)
    model = _model_support(train, code)
    out = DepartureOut(
        passenger_entered=entered, used=entered, used_source="passenger_entered",
        monitoring_window_minutes=s.connection_window_min, model_support=model,
    )

    if s.data_mode == "fixture":
        out.live_estimate_note = ("Demonstration mode: the connecting train's live status is not simulated; "
                                  "the passenger-entered departure is used.")
        return out, warnings

    if code is None:
        out.live_estimate_note = "Boarding station could not be identified; using the passenger-entered departure."
        return out, warnings

    now = services.clock()
    window_start = entered - dt.timedelta(minutes=s.connection_window_min)
    if now < window_start:
        out.live_check = "not_yet_due"
        out.live_estimate_note = (
            f"Live monitoring of the connecting train starts at {window_start.strftime('%H:%M')} IST "
            f"({s.connection_window_min} min before departure) to conserve the railway API quota."
        )
        return out, warnings

    origin = _origin_date(train, code, entered)
    try:
        status_res = await services.rail.get_run_status(conn_train, origin)
    except AppError as exc:
        out.live_check = "unavailable"
        out.live_estimate_note = f"Connecting train live status unavailable ({exc.message})"
        warnings.append("Connecting train live status unavailable; using the passenger-entered departure.")
        return out, warnings

    status: RunStatus = status_res.value
    prov = status_res.provenance
    out.live_check = "performed"
    if prov.warning:
        warnings.append(prov.warning)
    try:
        age, stale = check_observation(status, now, s.observation_max_age_min, s.future_tolerance_min, False)
    except AppError as exc:
        out.live_check = "unavailable"
        out.live_estimate_note = f"Connecting train data rejected ({exc.message})"
        warnings.append("Connecting train data was invalid; using the passenger-entered departure.")
        return out, warnings
    out.status_source = SourceInfo(
        mode=prov.mode, source=prov.source, freshness=prov.freshness,
        fetched_at=prov.fetched_at, expires_at=prov.expires_at, warning=prov.warning,
        last_observation_at=status.as_of, observation_age_minutes=round(age, 1),
    )

    halt: Optional[HaltInfo] = next((h for h in status.halts if h.code == code), None)
    if halt is None or halt.sched_dep is None:
        out.live_estimate_note = ("The provider does not list a departure from this station for that train/date; "
                                  "using the passenger-entered departure.")
        return out, warnings

    out.scheduled, out.scheduled_source, out.scheduled_verified = halt.sched_dep, prov.source, False
    out.connecting_delay_minutes = status.delay_min
    # Train number, journey date (the provider returned this run for the requested date) and station
    # are verified by the provider's own response. The entered time must also fall on the same calendar
    # day as the railway's departure; otherwise the date itself is in doubt and we do not override it.
    diff = minutes_between(halt.sched_dep, entered)
    if halt.sched_dep.date() != entered.date():
        out.live_estimate_note = (
            "The entered departure is on a different date than the railway's schedule for that train; "
            "the live estimate was not used."
        )
        warnings.append("Connecting train date could not be verified; using the passenger-entered departure.")
        return out, warnings
    if abs(diff) > SCHEDULE_MISMATCH_MIN:
        out.entered_time_suspect = True
        out.entered_time_difference_minutes = round(diff, 1)
        warnings.append(
            f"The departure time you entered ({entered.strftime('%H:%M')}) differs from the railway's schedule "
            f"({halt.sched_dep.strftime('%H:%M')}) by {abs(diff):.0f} minutes. Please check it; the railway's "
            "time is being used."
        )

    if halt.departed and halt.dep is not None:
        # The train has already left: report that explicitly instead of forecasting.
        out.already_departed = True
        basis = "observed_departure" if halt.provenance == "observed" else "provider_estimate"
        out.live_estimate, out.live_estimate_basis = halt.dep, basis
        out.live_estimate_note = "The connecting train has already left this station."
        out.used, out.used_source = halt.dep, "live_estimate"
        return out, warnings

    if stale:
        out.live_estimate_note = (f"Connecting train data is {age:.0f} minutes old; not used for the estimate. "
                                  "Using the passenger-entered departure.")
        warnings.append("Connecting train data is out of date; using the passenger-entered departure.")
        return out, warnings

    live, basis, note = None, None, None
    last_idx = train.index_of(status.last_station_code) if train else None
    stn_idx = train.index_of(code) if train else None
    can_model = (
        model["supported"] and s.data_mode == "live_ml" and s.dwell_approximation_validated
        and halt.sched_arr is not None
        and last_idx is not None and stn_idx is not None and last_idx < stn_idx
        and train.pair_supported(status.last_station_code, code)  # pair-level verification, not per station
    )
    if can_model:
        try:
            ctx = PredictionContext(train, last_idx, status.delay_min, status.as_of,
                                    ((stn_idx, train.stops[stn_idx]),),
                                    current_arrival_delay_min=status.arrival_delay_min)
            result = services.select_engine().predict(ctx)
            delay = next(p.delay_min for p in result.predictions if p.stop_index == stn_idx)
            arrival = halt.sched_arr + dt.timedelta(minutes=delay)
            dwell = halt.sched_dep - halt.sched_arr
            live, basis = arrival + dwell, "trained_model_dwell_approx"
            note = "Model arrival estimate plus the scheduled halt duration."
        except (ModelUnavailable, StopIteration) as exc:
            model["note"] = getattr(exc, "message", "Model prediction unavailable.")

    if live is None:
        if halt.dep is not None and halt.provenance == "predicted":
            live, basis, note = halt.dep, "provider_predicted", "Provider's predicted departure."
        else:
            live = halt.sched_dep + dt.timedelta(minutes=max(0.0, status.delay_min))
            basis = "carry_forward_delay"
            note = (f"Scheduled departure plus the connecting train's latest observed delay "
                    f"({status.delay_min:g} min at {status.last_station_code}); a carry-forward, not a prediction.")
    if live < halt.sched_dep:
        live, note = halt.sched_dep, (note or "") + " Clamped to the scheduled departure."
    if live < now:
        # Not reported as departed, yet the estimate is in the past: it cannot be a valid upcoming time.
        live, note = now, (note or "") + " The estimated time had already passed, so the current time is used."

    out.live_estimate, out.live_estimate_basis, out.live_estimate_note = live, basis, note
    out.used, out.used_source = live, "live_estimate"
    return out, warnings
