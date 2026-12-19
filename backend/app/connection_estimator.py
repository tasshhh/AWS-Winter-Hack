"""Estimate when a connecting train will leave the passenger's boarding station.

Order of preference (nothing is silently substituted; the final choice is what the response reports):
  1. Our trained model (arrival) + scheduled halt duration -- only if the model supports the
     train/station pair, is available, AND the halt-duration approximation is validated (off by default).
  2. RailRadar live status of the connecting train (observed departure, provider estimate, or a
     carry-forward of its latest observed delay). Fetched through the shared cache, only inside the
     monitoring window before departure, and only if quota allows.
  3. Passenger-entered departure (fallback).

`departure_state` says how far the departure is established:
  not_checked - no usable live information; the passenger-entered time is used
  pending     - a live estimate that is still in the future
  departed    - the railway observed the train leaving (a fact)
  unconfirmed - the estimate (or the provider's "departed" flag) says the train should have left, but the
                railway has not confirmed it. We refuse to guess: consumers must not call the transfer
                feasible or missed from this.

Warnings are generated once, from the FINAL selected source, so they can never contradict each other.
Passenger-facing warnings are returned separately from internal diagnostics.
"""
from __future__ import annotations

import asyncio
import datetime as dt
from typing import Optional

from . import budget

from .deps import Services
from .discovery import resolve_known_train
from .engine import PredictionContext
from .errors import AppError, ModelUnavailable
from .freshness import check_observation
from .providers.base import HaltInfo, RunStatus
from .registry import Train
from .schemas import DepartureOut, SourceInfo, STATION_RE
from .timeutil import minutes_between

SCHEDULE_MISMATCH_MIN = 30.0


def _model_support(train: Optional[Train], code: Optional[str]) -> dict:
    if train is None:
        return {"supported": False, "reason": "Train is outside the verified model coverage."}
    if not train.coverage_verified:
        return {"supported": False, "reason": "Model coverage for this train has not been verified."}
    if code is None or not train.destination_in_pairs(code):
        return {"supported": False, "reason": "Boarding station is outside the model's verified coverage for this train."}
    return {"supported": True, "reason": "Train and station are within verified model coverage."}


def _origin_date(train: Optional[Train], code: Optional[str], entered: dt.datetime) -> dt.date:
    idx = train.index_of(code) if (train and code) else None
    offset = train.boarding_day_offset(idx) if idx is not None else 0
    return entered.date() - dt.timedelta(days=offset)


def _passenger_warnings(out: DepartureOut, entered: dt.datetime, problem: Optional[str],
                        railway_dep: Optional[dt.datetime], stale_cache_warning: Optional[str]) -> list[str]:
    """Build the warnings from the source that was actually selected (out.used_source)."""
    using_railway = out.used_source == "live_estimate"
    warnings: list[str] = []
    if out.entered_time_suspect and railway_dep is not None:
        warnings.append(
            f"The departure time you entered ({entered.strftime('%H:%M')}) differs from the railway's schedule "
            f"({railway_dep.strftime('%H:%M')}) by {abs(out.entered_time_difference_minutes or 0):.0f} minutes. "
            "Please check it. "
            + ("The railway's time is being used." if using_railway else "Your entered time is being used for now.")
        )
    if not using_railway and problem == "date":
        warnings.append("We could not verify the connecting train's date, so your entered departure time is being used.")
    elif not using_railway and problem in ("unavailable", "stale", "invalid"):
        warnings.append("Live information for the connecting train is unavailable or out of date, "
                        "so your entered departure time is being used.")
    if using_railway and stale_cache_warning:
        warnings.append(stale_cache_warning)
    return warnings


async def estimate_departure(
    services: Services, conn_train: str, station_text: str, entered: dt.datetime
) -> tuple[DepartureOut, list[str], list[str]]:
    """Returns (departure, passenger_warnings, internal_diagnostics).

    If we end up relying on the passenger-entered time and that time has already passed, the departure is
    `unconfirmed`: an expired, unverified time is not evidence that the train left or is still to come, so
    no forecast or risk alert may be built from it."""
    out, warnings, diag = await _estimate(services, conn_train, station_text, entered)
    if (out.used_source == "passenger_entered" and out.departure_state == "not_checked"
            and entered < services.clock()):
        out.departure_state = "unconfirmed"
        out.live_estimate_note = ("The departure time you entered has passed and we have no current "
                                  "information about the connecting train.")
        warnings = [*warnings, "The connecting train's departure time you entered has already passed, and we "
                               "could not get current information about it."]
        diag.append("Passenger-entered departure is in the past with no reliable live information: "
                    "outcome left unconfirmed.")
    return out, warnings, diag


async def _estimate(
    services: Services, conn_train: str, station_text: str, entered: dt.datetime
) -> tuple[DepartureOut, list[str], list[str]]:
    s = services.settings
    diag: list[str] = []
    reg = services.registry
    train = await resolve_known_train(conn_train, services, allow_stale=True)
    code = reg.resolve_station(station_text)
    if code is None and train is not None:
        t_text = station_text.strip()
        if train.index_of(t_text.upper()) is not None:
            code = t_text.upper()
        else:
            code = next((st.code for st in train.stops if st.name.lower() == t_text.lower()), None)
    if code is None and STATION_RE.match(station_text.strip()):
        code = station_text.strip().upper()
    model = _model_support(train, code)
    out = DepartureOut(
        passenger_entered=entered, used=entered, used_source="passenger_entered", departure_state="not_checked",
        monitoring_window_minutes=s.connection_window_min, model_support=model,
    )

    if s.data_mode == "fixture":
        out.live_estimate_note = "Demonstration mode: the passenger-entered departure is used."
        diag.append("Fixture mode: the connecting train's live status is not simulated.")
        return out, [], diag

    if code is None:
        out.live_estimate_note = "The boarding station could not be identified; using the departure time you entered."
        return out, [], diag

    now = services.clock()
    if train is None or entered < now - dt.timedelta(hours=24):
        # Only trains in the supported set are looked up live (their day offsets are known, and unknown
        # numbers could drain the railway call budget); long-past departures are never looked up.
        out.live_estimate_note = "Live information for this connecting train is not available; using the departure time you entered."
        diag.append("Connecting train outside the supported set or long past: no live lookup.")
        return out, [], diag
    window_start = entered - dt.timedelta(minutes=s.connection_window_min)
    if now < window_start:
        out.live_check = "not_yet_due"
        out.live_estimate_note = (
            f"Live monitoring of the connecting train starts at {window_start.strftime('%H:%M')} IST "
            f"({s.connection_window_min} min before departure)."
        )
        diag.append("Live lookup deferred to conserve the railway API quota.")
        return out, [], diag

    origin = _origin_date(train, code, entered)
    try:
        allowed = budget.allowance(s.connection_budget_s, reserve_s=2.0)
        if allowed <= 0.05:
            raise asyncio.TimeoutError  # no time left in the request budget: keep the passenger-entered time
        status_res = await asyncio.wait_for(services.rail.get_run_status(conn_train, origin), allowed)
    except asyncio.TimeoutError:
        out.live_check = "unavailable"
        out.live_estimate_note = "Live information for the connecting train is unavailable; using the departure time you entered."
        diag.append("Connecting train lookup skipped or cut short by the request time budget.")
        return out, _passenger_warnings(out, entered, "unavailable", None, None), diag
    except AppError as exc:
        out.live_check = "unavailable"
        out.live_estimate_note = "Live information for the connecting train is unavailable; using the departure time you entered."
        diag.append(f"Connecting train lookup failed: {exc.message}")
        return out, _passenger_warnings(out, entered, "unavailable", None, None), diag

    status: RunStatus = status_res.value
    prov = status_res.provenance
    out.live_check = "performed"
    try:
        age, stale = check_observation(status, now, s.observation_max_age_min, s.future_tolerance_min, False)
    except AppError as exc:
        out.live_check = "unavailable"
        out.live_estimate_note = "Live information for the connecting train is invalid; using the departure time you entered."
        diag.append(f"Connecting train data rejected: {exc.message}")
        return out, _passenger_warnings(out, entered, "invalid", None, None), diag
    out.status_source = SourceInfo(
        mode=prov.mode, source=prov.source, freshness=prov.freshness,
        fetched_at=prov.fetched_at, expires_at=prov.expires_at, warning=prov.warning,
        last_observation_at=status.as_of, observation_age_minutes=round(age, 1),
    )

    halt: Optional[HaltInfo] = next((h for h in status.halts if h.code == code), None)
    if halt is None or halt.sched_dep is None:
        out.live_estimate_note = ("The railway does not list a departure from this station for that train and date; "
                                  "using the departure time you entered.")
        return out, [], diag

    out.scheduled, out.scheduled_source, out.scheduled_verified = halt.sched_dep, prov.source, False
    out.connecting_delay_minutes = status.delay_min
    diag.append("The railway's schedule is the provider's data for this run and is not independently verified.")
    # Train number, journey date (the provider returned this run for the requested date) and station
    # are verified by the provider's own response. The entered time must also fall on the same calendar
    # day as the railway's departure; otherwise the date itself is in doubt and we do not override it.
    diff = minutes_between(halt.sched_dep, entered)
    if halt.sched_dep.date() != entered.date():
        out.live_estimate_note = "The entered departure is on a different date than the railway's schedule."
        return out, _passenger_warnings(out, entered, "date", halt.sched_dep, None), diag
    if abs(diff) > SCHEDULE_MISMATCH_MIN:
        out.entered_time_suspect = True
        out.entered_time_difference_minutes = round(diff, 1)

    # --- the train has been observed leaving: a fact, no forecasting
    if halt.departed and halt.dep is not None and halt.provenance == "observed":
        out.already_departed = True
        out.departure_state = "departed"
        out.live_estimate, out.live_estimate_basis = halt.dep, "observed_departure"
        out.live_estimate_note = "The connecting train has already left this station."
        out.used, out.used_source = halt.dep, "live_estimate"
        return out, _passenger_warnings(out, entered, None, halt.sched_dep, prov.warning), diag
    if halt.departed:
        # Marked departed by the provider without an OBSERVED departure time. Whatever a calculated estimate
        # says (even one still in the future), the railway itself says the train has gone: never forecast.
        out.departure_state = "unconfirmed"
        out.live_estimate_note = "The railway indicates this train has left, but has not confirmed it."
        if halt.dep is not None:  # shown for information only, never relied on
            out.live_estimate, out.live_estimate_basis = halt.dep, "provider_estimate"
            out.used, out.used_source = halt.dep, "live_estimate"
        diag.append("Provider marked the connecting train as departed without an observed departure time "
                    f"(provenance={halt.provenance!r}, departure={'present' if halt.dep else 'missing'}).")
        return out, _passenger_warnings(out, entered, None, halt.sched_dep, prov.warning), diag

    if stale:
        out.live_estimate_note = (f"Information about the connecting train is {age:.0f} minutes old; "
                                  "using the departure time you entered.")
        diag.append(f"Connecting train observations are {age:.0f} minutes old (limit {s.observation_max_age_min}).")
        return out, _passenger_warnings(out, entered, "stale", halt.sched_dep, None), diag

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
            curr_halt = next((h for h in status.halts if h.code == status.last_station_code), None)
            ctx = PredictionContext(
                train,
                last_idx,
                status.delay_min,
                status.as_of,
                ((stn_idx, train.stops[stn_idx]),),
                current_arrival_delay_min=status.arrival_delay_min,
                current_scheduled_arrival=curr_halt.sched_arr if curr_halt else None,
                candidate_scheduled_arrivals={stn_idx: halt.sched_arr},
            )
            result = services.select_engine().predict(ctx)
            delay = next(p.delay_min for p in result.predictions if p.stop_index == stn_idx)
            arrival = halt.sched_arr + dt.timedelta(minutes=delay)
            dwell = halt.sched_dep - halt.sched_arr
            live, basis = arrival + dwell, "trained_model_dwell_approx"
            note = "Estimated from the connecting train's progress."
            diag.append("Connecting departure = model arrival estimate + scheduled halt duration.")
        except (ModelUnavailable, StopIteration) as exc:
            diag.append(f"Model estimate for the connecting train unavailable: {getattr(exc, 'message', 'no prediction')}")

    if live is None:
        if halt.dep is not None and halt.provenance == "predicted":
            live, basis, note = halt.dep, "provider_predicted", "The railway's predicted departure."
        else:
            live = halt.sched_dep + dt.timedelta(minutes=max(0.0, status.delay_min))
            basis = "carry_forward_delay"
            note = "Estimated from the connecting train's current delay."
            diag.append(f"Connecting departure = scheduled departure + latest observed delay "
                        f"({status.delay_min:g} min at {status.last_station_code}); a carry-forward, not a prediction.")
    if live < halt.sched_dep:
        live = halt.sched_dep
        diag.append("Estimate clamped to the scheduled departure (a train does not leave early).")

    out.live_estimate, out.live_estimate_basis, out.live_estimate_note = live, basis, note
    out.used, out.used_source = live, "live_estimate"
    if live < now:
        # Not reported as departed, yet the estimate is already in the past. Do NOT replace it with
        # "now" (that would invent a departure time and could make a transfer look feasible).
        out.departure_state = "unconfirmed"
        out.live_estimate_note = ("The estimated departure time has passed, but the railway has not confirmed "
                                  "that the train left.")
        diag.append("Estimated departure is in the past with no observed departure.")
    else:
        out.departure_state = "pending"
    return out, _passenger_warnings(out, entered, None, halt.sched_dep, prov.warning), diag
