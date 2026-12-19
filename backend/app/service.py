"""Orchestrates one prediction request. Pure of HTTP concerns; routes only call `predict_journey`."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
import datetime as dt
import logging
import math
from typing import Optional

from . import budget

from .connection_estimator import estimate_departure
from .deps import Services
from .discovery import resolve_known_train
from .engine import BaselineEngine, PredictionContext, StopPrediction
from .errors import AppError, ModelUnavailable, ProviderUnavailable
from .features import load_model_metadata
from .freshness import check_observation
from .h6_u1 import U1
from .providers.base import Provenance, ReplayHint
from .registry import Stop, Train
from .risk import Notified, POLICY, level_for_margin, level_for_probability, margin_cutoffs, miss_probability_pct
from .schemas import (
    AlertOut, AlertsOut, CommitmentOut, ConnectionOut, CurrentStatus, DebugInfo, DestinationOut,
    PredictionIntervalOut, PredictionRequest, PredictionResponse, SourceInfo, StationRef, StopPredictionOut,
    Thresholds, UnsupportedReason, WeatherOut, WeatherPointOut,
)
from .timeutil import ist_datetime, ist_from_parts, minutes_between, to_ist


log = logging.getLogger("fogmode.service")

# Validated zone scope for H4 generalization on unverified/newly typed trains (owner + model team decision,
# 19 Dec 23:57 IST). Confirmed against app/data/model_metadata.json station_zones (LJN is NER -> excluded).
H4_VALIDATED_ZONES: frozenset[str] = frozenset({"NR", "NCR"})
ALLOWED_PROBABILITY_KINDS = frozenset({"demo_simulated", "h6_empirical_fixed_deadline"})


@dataclass(frozen=True)
class _H6DestinationContext:
    u1: U1
    duration_min: float
    unrounded_eta: dt.datetime


def _ref(services: Services, code: str, train: Train | None = None) -> StationRef:
    name = services.registry.station_name(code)
    if name is None and train is not None:
        stop = next((s for s in train.stops if s.code == code), None)
        if stop is not None:
            name = stop.name
    return StationRef(code=code, name=name or code)


def _h4_pair_eligible(train: Train, last_idx: int, stop_idx: int, stop: Stop) -> bool:
    """Decide whether H4 may predict `(train.stops[last_idx] -> stop)`.

    1. First choice (for known inventory trains with `ml_pairs.json`): verified pair in `ml_pairs.json`
       when `stop.coverage == "ml"`.
    2. Scoped generalization (for newly typed trains and unverified pairs inside NR/NCR): allowed only when
       ALL hold:
         - stop is not terminal (`stop.coverage != "terminal_carry_forward"`, `stop_idx < len(stops) - 1`)
           and is eligible (`stop.coverage in ("ml", "baseline_only")`),
         - current stop is not the origin (`last_idx > 0`),
         - the train exists in `model_metadata.json` with a canonical train type,
         - both current and destination stations have zones in `model_metadata.json` inside `{"NR", "NCR"}`.
    Everything else receives the labelled carry-forward baseline.
    """
    if stop.coverage == "ml" and train.pair_supported(train.stops[last_idx].code, stop.code):
        return True
    if stop.coverage not in ("ml", "baseline_only"):
        return False
    if last_idx <= 0 or stop_idx >= len(train.stops) - 1:
        return False
    try:
        metadata = load_model_metadata()
    except Exception:  # noqa: BLE001 - fail closed to baseline
        return False
    if metadata.train_type_for(train.number) is None:
        return False
    curr_zone = metadata.zone_for(train.stops[last_idx].code)
    dest_zone = metadata.zone_for(stop.code)
    return curr_zone in H4_VALIDATED_ZONES and dest_zone in H4_VALIDATED_ZONES


def _source(p: Provenance, run=None, age: Optional[float] = None) -> SourceInfo:
    return SourceInfo(
        mode=p.mode, source=p.source, freshness=p.freshness,
        fetched_at=p.fetched_at, expires_at=p.expires_at, warning=p.warning,
        last_observation_at=run.as_of if (run is not None and p.mode == "live") else None,
        observation_age_minutes=round(age, 1) if (age is not None and p.mode == "live") else None,
    )


def _unsupported(req, services: Services, code: str, message: str, train: Train | None = None):
    return PredictionResponse(
        supported=False,
        unsupported_reason=UnsupportedReason(code=code, message=message),
        train_number=req.train_number,
        train_name=train.name if train else None,
        generated_at=services.clock(),
        data_mode=services.settings.data_mode,
        warnings=[message],
    )


def resolve_dates(train: Train, boarding_idx: int, req) -> tuple[dt.date, dt.date]:
    """Return (origin_date, boarding_date). Passengers board at the stop's departure time, so a stop whose\n    departure falls after midnight is on origin_date + offset (overnight runs)."""
    offset = dt.timedelta(days=train.boarding_day_offset(boarding_idx))
    if req.origin_date is not None:
        return req.origin_date, req.origin_date + offset
    return req.boarding_date - offset, req.boarding_date


async def predict_journey(req: PredictionRequest, services: Services) -> PredictionResponse:
    settings = services.settings
    train = await resolve_known_train(req.train_number, services, allow_stale=True)
    if train is None:
        return _unsupported(req, services, "unsupported_train",
                            f"Train {req.train_number} is not in the supported set.")
    b_idx, d_idx = train.index_of(req.boarding_station), train.index_of(req.destination_station)
    if b_idx is None or d_idx is None:
        missing = req.boarding_station if b_idx is None else req.destination_station
        return _unsupported(req, services, "station_not_on_route",
                            f"Station {missing} is not on the route of train {train.number}.", train)
    if d_idx <= b_idx:
        return _unsupported(req, services, "invalid_direction",
                            "Destination must come after the boarding station on this train's route.", train)
    if train.stops[d_idx].coverage == "none":
        # Decided BEFORE any provider request: the train is supported but this destination is outside our scope.
        return _unsupported(req, services, "destination_not_covered",
                            f"We do not provide predictions for {req.destination_station} on train {train.number}.", train)
    origin_date, boarding_date = resolve_dates(train, b_idx, req)

    fixture_mode = settings.data_mode == "fixture"
    if not fixture_mode:
        today = services.clock().date()
        if not (today - dt.timedelta(days=2) <= origin_date <= today + dt.timedelta(days=1)):
            # Live data exists only for runs around today; anything else would waste a railway request.
            return _unsupported(req, services, "date_out_of_range",
                                "Live running information is only available for journeys from two days ago to tomorrow.", train)

    warnings: list[str] = []  # passenger-facing: data freshness, unavailable estimates and demo labels only
    diag: list[str] = []  # internal technical notes (methods, heuristics, model availability)
    fixture = settings.data_mode == "fixture"

    replay: Optional[ReplayHint] = None
    if fixture:
        anchor = min(d_idx - 1, max(b_idx, 1))
        started = req.tracking_started_at or services.clock()
        replay = ReplayHint(max(0, int(minutes_between(services.clock(), to_ist(started)))), anchor)

    try:
        status = await asyncio.wait_for(  # may raise AppError
            services.rail.get_run_status(train.number, origin_date, replay),
            budget.allowance(settings.primary_budget_s, reserve_s=3.0))
    except asyncio.TimeoutError:
        raise ProviderUnavailable("The railway provider did not answer within the request time budget.",
                                  code="provider_timeout") from None
    run = status.value
    last_idx = train.index_of(run.last_station_code)
    if last_idx is None:
        raise ProviderUnavailable("Provider reported a station that is not on this train's route.")
    completed = last_idx >= d_idx

    # Fixtures simulate their own clock; live data is judged against the real clock.
    ref_now = run.as_of if fixture else services.clock()
    age: Optional[float] = None
    obs_stale = False
    if not fixture:
        age, obs_stale = check_observation(
            run, ref_now, settings.observation_max_age_min, settings.future_tolerance_min, completed
        )
        if obs_stale:
            warnings.append(f"Railway data was last updated {age:.0f} minutes ago; estimates may be out of date.")
    rail_src = _source(status.provenance, run, age)
    stale = status.provenance.freshness == "stale" or obs_stale
    if status.provenance.warning:
        warnings.append(status.provenance.warning)
    if status.provenance.detail:
        diag.append(status.provenance.detail)

    dest_stop = train.stops[d_idx]
    if fixture:
        warnings.append("Demonstration data; not live railway information.")
    if not train.verified_current_timetable:
        if fixture:
            warnings.append("Timetable is demonstration data, not a verified current schedule.")
        else:
            diag.append("Schedule is the railway provider's data for this run; not independently verified.")

    halts = {h.code: h for h in run.halts}

    def sched_at(i: int):
        """Prefer the provider's schedule for this run and date; fall back to the registry."""
        h = halts.get(train.stops[i].code)
        if h is not None and (h.sched_arr or h.sched_dep):
            return h.sched_arr or h.sched_dep
        return ist_datetime(origin_date, train.stops[i].sched_min)

    def sched_arr_at(i: int) -> Optional[dt.datetime]:
        """Scheduled arrival timestamp for stop i (never substituting departure time for ML features)."""
        h = halts.get(train.stops[i].code)
        if h is not None:
            return h.sched_arr
        if i == 0:
            return None
        return ist_datetime(origin_date, train.stops[i].sched_min)

    scheduled_dest = sched_at(d_idx)

    predictions: list[StopPredictionOut] = []
    h4_meta: dict[int, StopPrediction] = {}
    method: Optional[str] = None
    model_version: Optional[str] = None
    unavailable: Optional[str] = None
    fallback_reason: Optional[str] = None

    if not completed:
        future = [(i, train.stops[i]) for i in range(last_idx + 1, d_idx + 1)]
        # First choice: verified (current station -> stop) pairs in ml_pairs.json.
        # Scoped extension for newly typed / unverified trains: only inside NR/NCR with a known canonical
        # train type in model_metadata.json, excluding origin triggers and terminal stops.
        # Every other eligible stop gets the labelled carry-forward baseline.
        ml_stops = tuple((i, s) for i, s in future if _h4_pair_eligible(train, last_idx, i, s))
        base_stops = tuple((i, s) for i, s in future
                           if s.coverage in ("ml", "baseline_only") and (i, s) not in ml_stops)
        delays: dict[int, tuple[float, str]] = {}
        engine = services.select_engine()
        to_baseline = ml_stops + base_stops
        # Observed live status (above) is always fetched before any model feature is built.
        if engine.method == "trained_model" and ml_stops:
            try:
                cand_sched_arr = {i: sched_arr_at(i) for i, _ in ml_stops}
                ctx = PredictionContext(
                    train,
                    last_idx,
                    run.delay_min,
                    run.as_of,
                    ml_stops,
                    current_arrival_delay_min=run.arrival_delay_min,
                    current_scheduled_arrival=sched_arr_at(last_idx),
                    candidate_scheduled_arrivals=cand_sched_arr,
                )
                result = engine.predict(ctx)
                if result.diagnostics:
                    diag.extend(result.diagnostics)
                predicted_indices = {p.stop_index for p in result.predictions}
                if result.predictions:
                    method, model_version = result.method, result.model_version
                    delays.update({p.stop_index: (p.delay_min, result.method) for p in result.predictions})
                    if result.method == "trained_model":
                        h4_meta.update({p.stop_index: p for p in result.predictions})
                missed_ml = tuple((i, s) for i, s in ml_stops if i not in predicted_indices)
                if result.stop_fallbacks:
                    for _, reason in result.stop_fallbacks:
                        diag.append(f"Per-stop model fallback to baseline: {reason}")
                    if not result.predictions:
                        fallback_reason = "; ".join(reason for _, reason in result.stop_fallbacks)
                to_baseline = missed_ml + base_stops
            except ModelUnavailable as exc:
                fallback_reason = exc.message  # internal only: the passenger just gets the baseline
                diag.append(f"Model unavailable; falling back to carry-forward baseline: {exc.message}")
        if to_baseline:
            res = BaselineEngine().predict(PredictionContext(train, last_idx, run.delay_min, run.as_of, to_baseline))
            delays.update({p.stop_index: (p.delay_min, res.method) for p in res.predictions})
            method = method or res.method
        # Terminal without model coverage: carry the previous prediction, or the observed delay when
        # the penultimate stop has already been observed. Observations always take precedence.
        carry = run.delay_min
        for i, s in future:
            if i in delays:
                carry = delays[i][0]
            elif s.coverage == "terminal_carry_forward":
                delays[i] = (carry, "terminal_carry_forward")
        if method is None and delays:
            method = next(iter(delays.values()))[1]
        for i, s in future:
            if i not in delays:
                continue
            d, basis = delays[i]
            sched = sched_at(i)
            arrival = sched + dt.timedelta(minutes=d)
            overdue = arrival < ref_now  # a predicted time that has already passed is not an upcoming ETA
            predictions.append(StopPredictionOut(
                station=_ref(services, s.code, train), scheduled_arrival=sched,
                predicted_arrival=None if overdue else arrival,
                predicted_delay_minutes=None if overdue else round(d, 1),
                state="overdue" if overdue else "upcoming", basis=basis,
            ))
        if d_idx not in delays:
            unavailable = "No prediction is available for this destination (outside supported coverage)."

    # ---- destination block
    dest = DestinationOut(station=_ref(services, dest_stop.code, train), scheduled_arrival=scheduled_dest)
    dh = halts.get(dest_stop.code)
    if dh is not None and dh.provenance == "predicted" and dh.arr is not None and dh.arr >= ref_now and not completed:
        dest.provider_estimated_arrival = dh.arr
    actual_arrival: Optional[dt.datetime] = None
    if completed:
        # Actual *arrival* only: never substitute the departure time.
        if dh is not None and dh.provenance == "observed" and dh.arr is not None:
            actual_arrival = dest.actual_arrival = dh.arr
            dest.prediction_status = "completed"
        else:
            dest.prediction_status = "unavailable"
            dest.unavailable_reason = "The actual arrival at the destination was not reported by the railway."
    else:
        dest.carry_forward_arrival = scheduled_dest + dt.timedelta(minutes=run.delay_min)
        final = next((p for p in predictions if p.station.code == dest_stop.code), None)
        if final is not None and final.state == "upcoming":
            dest.predicted_arrival = final.predicted_arrival
            dest.predicted_delay_minutes = final.predicted_delay_minutes
            if final.basis == "trained_model":
                dest.model_arrival = final.predicted_arrival
        elif final is not None:
            dest.prediction_status = "overdue"
            dest.unavailable_reason = "Train is overdue; updated estimate unavailable."
            warnings.append(dest.unavailable_reason)
        else:
            dest.unavailable_reason = unavailable
            dest.prediction_status = "unavailable"

    # ---- H6 U1 empirical residual interval (destination only; strict provenance & fail-closed)
    h6_ctx: Optional[_H6DestinationContext] = None
    if (
        settings.h6_enabled
        and settings.data_mode == "live_ml"
        and not completed
        and not stale
        and dest.prediction_status == "available"
        and dest.actual_arrival is None
        and dest.predicted_arrival is not None
        and dest.model_arrival is not None
    ):
        sp = h4_meta.get(d_idx)
        if (
            sp is not None
            and sp.model_config_name == "H4_s1_k10"
            and sp.model_variant == "H4"
            and sp.model_min_support == 1
            and sp.model_k == 10.0
            and sp.scheduled_segment_duration_min is not None
            and not isinstance(sp.scheduled_segment_duration_min, bool)
            and math.isfinite(sp.scheduled_segment_duration_min)
            and sp.scheduled_segment_duration_min >= 0
        ):
            u1, h6_err = services.load_h6(sp.model_identity)
            if h6_err:
                diag.append(h6_err)
            if u1 is not None:
                unrounded_eta = dest.model_arrival
                duration_min = float(sp.scheduled_segment_duration_min)
                try:
                    q10, q90 = u1.offsets(duration_min)
                    if not (math.isfinite(q10) and math.isfinite(q90) and q10 <= q90):
                        raise ValueError(f"invalid offsets ({q10!r}, {q90!r})")
                    lower = unrounded_eta + dt.timedelta(minutes=q10)
                    upper = unrounded_eta + dt.timedelta(minutes=q90)
                    if lower > upper:
                        raise ValueError("interval lower exceeds upper")
                    dest.prediction_interval = PredictionIntervalOut(
                        lower=lower,
                        upper=upper,
                        nominal_coverage=0.8,
                        method="h6_u1_duration",
                    )
                    h6_ctx = _H6DestinationContext(u1=u1, duration_min=duration_min, unrounded_eta=unrounded_eta)
                except Exception as exc:  # noqa: BLE001 - fail closed without disrupting H4 ETA
                    dest.prediction_interval = None
                    h6_ctx = None
                    diag.append(f"H6 interval failed closed: {exc}")

    # ---- weather
    weather_out = None
    if not completed:
        # Only the next stop and the destination: weather for every remaining stop would spend many calls per request.
        codes = list(dict.fromkeys([train.stops[last_idx + 1].code, train.stops[d_idx].code]))
        try:
            w = await asyncio.wait_for(services.weather.get_weather(codes),
                                       budget.allowance(settings.weather_budget_s, reserve_s=2.0))
            weather_out = WeatherOut(
                source=_source(w.provenance),
                points=[
                    WeatherPointOut(station=_ref(services, p.station_code, train), sky=p.sky,
                                    temperature_c=p.temperature_c, visibility_m=p.visibility_m)
                    for p in w.value
                ],
            )
            if w.provenance.warning:
                warnings.append(w.provenance.warning)
            if w.provenance.detail:
                diag.append(w.provenance.detail)
        except AppError as exc:
            warnings.append("Weather information is not available right now.")
            diag.append(f"Weather lookup failed: {exc.message}")
        except asyncio.TimeoutError:
            warnings.append("Weather information is not available right now.")
            diag.append("Weather lookup skipped or cut short by the request time budget.")
        except Exception:  # noqa: BLE001 - weather is optional: it must never destroy a valid railway prediction
            log.exception("weather lookup failed unexpectedly")
            warnings.append("Weather information is not available right now.")
            diag.append("Weather lookup failed unexpectedly.")

    # ---- commitment
    commitment_out, alerts_out = None, AlertsOut()
    if req.commitment.type != "none":
        commitment_out = await _assess_commitment(
            req, services, dest.predicted_arrival, actual_arrival, completed, fallback_reason is not None,
            warnings, diag, primary_reliable=not stale, primary_last_observed=run.last_reported_at,
            primary_overdue=any(p.state == "overdue" and p.station.code == dest_stop.code for p in predictions),
            h6_ctx=h6_ctx,
        )
        alerts_out = _alerts(req, services, commitment_out)

    effective = "live_baseline" if (settings.data_mode == "live_ml" and method != "trained_model") else settings.data_mode
    return PredictionResponse(
        supported=True,
        train_number=train.number,
        train_name=train.name,
        journey_id=f"{train.number}-{origin_date.isoformat()}",
        origin_date=origin_date,
        boarding_date=boarding_date,
        boarding_station=_ref(services, req.boarding_station, train),
        destination_station=_ref(services, req.destination_station, train),
        generated_at=services.clock(),
        prediction_as_of=run.as_of,
        data_mode=settings.data_mode,
        journey_status="completed" if completed else "in_progress",
        current=CurrentStatus(
            last_station=_ref(services, run.last_station_code, train),
            last_reported_at=run.last_reported_at,
            delay_minutes=run.delay_min,
            arrival_delay_minutes=run.arrival_delay_min,
            departure_delay_minutes=run.departure_delay_min,
            delay_basis=run.delay_basis,
        ),
        destination=dest,
        predictions=predictions,
        weather=weather_out,
        railway_source=rail_src,
        timetable={
            "source": train.schedule_source,
            "verified_current_timetable": train.verified_current_timetable,
        },
        commitment=commitment_out,
        alerts=alerts_out,
        stale=stale,
        refresh_after_seconds=600,
        warnings=list(dict.fromkeys(warnings)),
        debug=DebugInfo(
            prediction_method=method, prediction_fallback_reason=fallback_reason, model_version=model_version,
            requested_mode=settings.data_mode, effective_mode=effective,
            delay_basis=run.delay_basis, current_arrival_delay_minutes=run.arrival_delay_min,
            observation_age_minutes=None if age is None else round(age, 1),
            diagnostics=list(dict.fromkeys(diag)),
        ),
    )


# Settled outcomes describe feasibility from the actual arrival; we never know whether the passenger boarded.
#   feasible   - arrived by the latest safe time (does NOT confirm the passenger boarded / attended)
#   infeasible - arrived after the latest safe time (inside the buffer), but before the connecting train left
#   missed     - connections only: the connecting train had already left before the primary train arrived
ADVICE = {
    ("critical", "any"): "Consider a backup plan now.",
    ("warning", "any"): "Keep an eye on the journey and prepare alternatives.",
    ("normal", "any"): "Your commitment is currently below the warning threshold.",
    ("feasible", "connection"): "Your train reached the station in time for the transfer. "
                                "We cannot confirm that you boarded the connecting train.",
    ("feasible", "personal"): "Your train reached the destination by your latest safe arrival time.",
    ("infeasible", "connection"): "Your train reached the station after the latest safe transfer time. "
                                  "The connecting train may still be at the station, so check its status.",
    ("infeasible", "personal"): "Your train reached the destination after your latest safe arrival time.",
    ("missed", "connection"): "The connecting train had already left before your train arrived. "
                              "Look for the next available service.",
}
LABEL = {"critical": "Critical risk", "warning": "Early warning", "normal": "Risk eased",
         "feasible": "Arrived in time", "infeasible": "Arrived late", "missed": "Connection left"}


def _advice(level: str, kind: str) -> str:
    return ADVICE.get((level, kind)) or ADVICE.get((level, "any"), "Risk cannot be assessed right now.")


async def _assess_commitment(
    req, services, predicted: Optional[dt.datetime], actual: Optional[dt.datetime], completed: bool,
    fell_back: bool, warnings: list[str], diag: list[str], *, primary_reliable: bool,
    primary_last_observed: dt.datetime, primary_overdue: bool,
    h6_ctx: Optional[_H6DestinationContext] = None,
) -> CommitmentOut:
    c = req.commitment
    sigma = services.settings.provisional_sigma_min
    priority = 5 if c.type == "connection" else c.priority
    entered_by_passenger = ist_from_parts(c.date, c.time)
    entered = entered_by_passenger  # replaced by a live estimate for connections when available
    warn_pct, crit_pct = POLICY[priority]
    cut = margin_cutoffs(priority, sigma)
    thresholds = Thresholds(
        warning_percent=warn_pct, critical_percent=crit_pct,
        warning_margin_minutes=cut["warning_at_or_below_min"],
        critical_margin_minutes=cut["critical_at_or_below_min"],
    )
    heuristic_diag = (
        f"Risk levels are heuristic: deterministic margins derived from a provisional {sigma:g}-minute "
        "spread, not a calibrated or validated model."
    )
    if h6_ctx is None:
        diag.append(heuristic_diag)

    connection, dep = None, None
    if c.type == "connection":
        conn_train_obj = await resolve_known_train(c.connecting_train, services, allow_stale=True)
        code = services.registry.resolve_station(c.connecting_station)
        if code is None and conn_train_obj is not None:
            t_text = c.connecting_station.strip()
            if conn_train_obj.index_of(t_text.upper()) is not None:
                code = t_text.upper()
            else:
                code = next((st.code for st in conn_train_obj.stops if st.name.lower() == t_text.lower()), None)
        sched = services.connections.lookup(c.connecting_train, code, c.date) if code else None
        dep, dep_warnings, dep_diag = await estimate_departure(
            services, c.connecting_train, c.connecting_station, entered)
        warnings.extend(dep_warnings)
        diag.extend(dep_diag)
        if sched is not None:
            dep.scheduled, dep.scheduled_source, dep.scheduled_verified = sched.at, sched.source, True
        connection = ConnectionOut(
            train_number=c.connecting_train,
            boarding_station=_ref(services, code, conn_train_obj) if code else None,
            boarding_station_text=c.connecting_station.strip(),
            departure=dep,
        )
        diag.append(f"Connection departure source: {dep.used_source}"
                    + (f" ({dep.live_estimate_basis}); a single estimate with no uncertainty distribution."
                       if dep.used_source == "live_estimate" else "."))
        entered = dep.used  # the deadline follows the best available departure estimate
    deadline = entered - dt.timedelta(minutes=c.buffer_minutes)
    state = dep.departure_state if dep else None

    out = CommitmentOut(
        type=c.type, available=False, priority=priority,
        commitment_time=entered_by_passenger, buffer_minutes=c.buffer_minutes, latest_safe_station_arrival=deadline,
        risk_level="unknown", sigma_minutes=sigma, thresholds=thresholds,
        advice=_advice("unknown", c.type), connection=connection,
        connection_status={"departed": "departed", "unconfirmed": "unconfirmed"}.get(state, "pending")
        if c.type == "connection" else None,
        actual_arrival=actual,
    )

    # The railway says the connecting train should have left but has not confirmed it: do not guess.
    if state == "unconfirmed":
        out.unavailable_reason = ("The connecting train's departure could not be confirmed. "
                                  "Check its status with the railway.")
        return out

    # The connecting train has been observed leaving: a settled outcome, but only on reliable evidence.
    if state == "departed":
        if actual is not None:  # the primary train's actual arrival is a fact
            if actual <= deadline:
                level = "feasible"
            elif actual > entered:
                level = "missed"  # the connecting train left before our train arrived
            else:
                level = "infeasible"  # arrived inside the buffer, before the train's actual departure time
            out.margin_minutes = round(minutes_between(deadline, actual), 1)
        elif not completed and primary_reliable and not primary_overdue and primary_last_observed > entered:
            # Our train was actually OBSERVED (not merely re-fetched: the provider's lastUpdatedAt proves
            # nothing) at a station after the connecting train left, and has still not reached the
            # destination, so it must have arrived after the departure.
            level = "missed"
        else:
            out.unavailable_reason = ("The connecting train has left, but we cannot yet tell whether your train "
                                      "arrived before it did.")
            diag.append("Outcome left unknown: primary arrival is neither observed nor provably after the "
                        "connecting departure (stale, overdue or not yet reported).")
            return out
        out.available, out.risk_level = True, level
        out.advice = _advice(level, c.type)
        return out

    if actual is not None:
        margin = minutes_between(deadline, actual)
        level = "feasible" if margin >= 0 else "infeasible"
        out.available, out.risk_level, out.margin_minutes = True, level, round(margin, 1)
        out.advice = _advice(level, c.type)
        return out
    if completed:
        out.unavailable_reason = "The actual arrival at the destination was not reported by the railway."
        return out

    out.predicted_arrival = predicted
    if predicted is None:
        out.unavailable_reason = "No destination arrival estimate is available."
        return out

    margin_exact = (deadline - predicted).total_seconds() / 60.0
    out.available = True
    out.margin_minutes = round(margin_exact, 1)
    if h6_ctx is not None:
        try:
            p_frac = h6_ctx.u1.probability(h6_ctx.duration_min, margin_exact)
            if not math.isfinite(p_frac) or not (0.0 <= p_frac <= 1.0):
                raise ValueError(f"invalid probability {p_frac!r}")
            p_pct_exact = 100.0 * p_frac
            out.risk_level = level_for_probability(p_pct_exact, priority)
            out.miss_probability_percent = round(p_pct_exact)
            out.probability_kind = "h6_empirical_fixed_deadline"
            out.risk_basis = "h6_empirical_fixed_deadline"
            out.calibrated = False
            out.sigma_minutes = None
            out.thresholds = Thresholds(
                warning_percent=warn_pct,
                critical_percent=crit_pct,
                warning_margin_minutes=None,
                critical_margin_minutes=None,
                basis="h6_empirical_fixed_deadline",
            )
            out.advice = _advice(out.risk_level, c.type)
            diag.append(
                f"H6 U1 empirical fixed-deadline estimate: D={h6_ctx.duration_min:.2f}m, "
                f"M={margin_exact:.4f}m, p={p_pct_exact:.4f}%."
            )
            return out
        except Exception as exc:  # noqa: BLE001 - fail closed to heuristic
            diag.append(f"H6 risk failed closed to heuristic: {exc}")
            diag.append(heuristic_diag)

    out.risk_level = level_for_margin(margin_exact, priority, sigma)
    out.advice = _advice(out.risk_level, c.type)
    # Demo probabilities are never shown when the requested prediction method fell back.
    if services.settings.demo_probabilities and services.settings.data_mode == "fixture" and not fell_back:
        out.miss_probability_percent = round(miss_probability_pct(margin_exact, sigma))
        out.probability_kind = "demo_simulated"
        warnings.append("Miss probability is simulated demo data; not calibrated.")
    return out


def _kind(alert: dict) -> Optional[str]:
    kind = alert.get("probability_kind")
    return kind if (alert.get("probability_percent") is not None and kind in ALLOWED_PROBABILITY_KINDS) else None


def _alerts(req, services, assessed: CommitmentOut) -> AlertsOut:
    def out(a: dict) -> AlertOut:
        kind = _kind(a)
        return AlertOut(
            level=a["level"],
            probability_percent=a["probability_percent"] if kind is not None else None,
            probability_kind=kind,
            message=a["message"],
            at=a["at"],
        )

    if assessed.risk_level == "unknown":
        # Nothing new to say, but the history already shown to the passenger must not vanish.
        recent = services.alerts.history(req.session_id) if req.session_id else []
        return AlertsOut(tracking_session=req.session_id, deduplicated=bool(req.session_id),
                         recent=[out(a) for a in recent])
    current = Notified(
        assessed.risk_level,
        assessed.miss_probability_percent,
        assessed.margin_minutes,
        assessed.probability_kind,
    )
    now = services.clock()
    message = f"{LABEL.get(assessed.risk_level, assessed.risk_level.capitalize())}: {assessed.advice}"

    if req.session_id:
        new, recent = services.alerts.evaluate(req.session_id, current, message, now)
        return AlertsOut(tracking_session=req.session_id, deduplicated=True,
                         new=[out(a) for a in new], recent=[out(a) for a in recent])
    # Stateless request: alert on any elevated level, nothing to deduplicate against.
    elevated = assessed.risk_level in ("warning", "critical", "infeasible", "missed")
    stateless_alert = {
        "level": current.level,
        "probability_percent": current.probability,
        "probability_kind": current.probability_kind,
        "message": message,
        "at": now,
    }
    new = [out(stateless_alert)] if elevated else []
    return AlertsOut(new=new)
