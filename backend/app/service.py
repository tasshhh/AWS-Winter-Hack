"""Orchestrates one prediction request. Pure of HTTP concerns; routes only call `predict_journey`."""
from __future__ import annotations

import datetime as dt
from typing import Optional

from .deps import Services
from .engine import BaselineEngine, PredictionContext
from .errors import AppError, ModelUnavailable, ProviderUnavailable
from .connection_estimator import estimate_departure
from .providers.base import Provenance, ReplayHint
from .registry import Train
from .risk import (
    Notified, level_for_margin, margin_cutoffs, miss_probability_pct, POLICY,
)
from .schemas import (
    AlertOut, AlertsOut, CommitmentOut, ConnectionOut, CurrentStatus, DepartureOut, DestinationOut,
    PredictionRequest, PredictionResponse, SourceInfo, StationRef, StopPredictionOut, Thresholds,
    UnsupportedReason, WeatherOut, WeatherPointOut,
)
from .timeutil import ist_datetime, ist_from_parts, minutes_between, to_ist


def _ref(services: Services, code: str) -> StationRef:
    return StationRef(code=code, name=services.registry.station_name(code) or code)


def _source(p: Provenance) -> SourceInfo:
    return SourceInfo(
        mode=p.mode, source=p.source, freshness=p.freshness,
        fetched_at=p.fetched_at, expires_at=p.expires_at, warning=p.warning,
    )


def _unsupported(req: PredictionRequest, services: Services, code: str, message: str, train: Train | None = None):
    return PredictionResponse(
        supported=False,
        unsupported_reason=UnsupportedReason(code=code, message=message),
        train_number=req.train_number,
        train_name=train.name if train else None,
        generated_at=services.clock(),
        data_mode=services.settings.data_mode,
        warnings=[message],
    )


async def predict_journey(req: PredictionRequest, services: Services) -> PredictionResponse:
    reg, settings = services.registry, services.settings
    train = reg.get(req.train_number)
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

    warnings: list[str] = []
    fixture = settings.data_mode == "fixture"

    replay: Optional[ReplayHint] = None
    if fixture:
        anchor = min(d_idx - 1, max(b_idx, 1))
        started = req.tracking_started_at or services.clock()
        replay = ReplayHint(max(0, int(minutes_between(services.clock(), to_ist(started)))), anchor)

    status = await services.rail.get_run_status(train.number, req.origin_date, replay)  # may raise AppError
    run = status.value
    rail_src = _source(status.provenance)
    stale = status.provenance.freshness == "stale"
    if status.provenance.warning:
        warnings.append(status.provenance.warning)

    last_idx = train.index_of(run.last_station_code)
    if last_idx is None:
        raise ProviderUnavailable("Provider reported a station that is not on this train's route.")

    dest_stop = train.stops[d_idx]
    completed = last_idx >= d_idx

    if fixture:
        warnings.append("Demonstration data; not live railway information.")
    if not train.verified_current_timetable:
        warnings.append("Timetable is demonstration data, not a verified current schedule."
                        if fixture else
                        "Schedule is the railway provider's data for this run; not independently verified.")

    halts = {h.code: h for h in run.halts}

    def sched_at(i: int):
        """Prefer the provider's schedule for this run and date; fall back to the registry."""
        h = halts.get(train.stops[i].code)
        if h is not None and (h.sched_arr or h.sched_dep):
            return h.sched_arr or h.sched_dep
        return ist_datetime(req.origin_date, train.stops[i].sched_min)

    scheduled_dest = sched_at(d_idx)

    predictions: list[StopPredictionOut] = []
    method: Optional[str] = None
    model_version: Optional[str] = None
    unavailable: Optional[str] = None
    fallback_reason: Optional[str] = None
    effective_mode = settings.data_mode

    if not completed:
        future = [(i, train.stops[i]) for i in range(last_idx + 1, d_idx + 1)]
        ml_stops = tuple((i, s) for i, s in future if s.coverage == "ml")
        base_stops = tuple((i, s) for i, s in future if s.coverage == "baseline_only")
        delays: dict[int, tuple[float, str]] = {}
        engine = services.select_engine()
        baseline = BaselineEngine()
        # Observed live status (above) is always fetched before any model feature is built.
        if engine.method == "trained_model":
            try:
                ctx = PredictionContext(train, last_idx, run.delay_min, run.as_of, ml_stops)
                result = engine.predict(ctx)
                method, model_version = result.method, result.model_version
                delays.update({p.stop_index: (p.delay_min, result.method) for p in result.predictions})
                to_baseline = base_stops
            except ModelUnavailable as exc:
                fallback_reason = exc.message
                effective_mode = "live_baseline"
                to_baseline = ml_stops + base_stops
                warnings.append(f"{exc.message} Showing a labelled carry-forward baseline instead.")
        else:
            to_baseline = ml_stops + base_stops
        if to_baseline:
            res = baseline.predict(PredictionContext(train, last_idx, run.delay_min, run.as_of, to_baseline))
            delays.update({p.stop_index: (p.delay_min, res.method) for p in res.predictions})
            method = method or res.method
        if any(b == "baseline_carry_forward" for _, b in delays.values()):
            warnings.append("Baseline carry-forward estimate; not a trained ML prediction.")
        # Terminal without model coverage: carry the previous prediction, or the observed delay when
        # the penultimate stop has already been observed. Observations always take precedence.
        carry = run.delay_min
        for i, s in future:
            if i in delays:
                carry = delays[i][0]
            elif s.coverage == "terminal_carry_forward":
                delays[i] = (carry, "terminal_carry_forward")
        for i, s in future:
            if i in delays:
                d, basis = delays[i]
                sched = sched_at(i)
                predictions.append(StopPredictionOut(
                    station=_ref(services, s.code), scheduled_arrival=sched,
                    predicted_arrival=sched + dt.timedelta(minutes=d),
                    predicted_delay_minutes=round(d, 1), basis=basis,
                ))
        if d_idx not in delays:
            unavailable = "No prediction is available for this destination (outside supported coverage)."

    # ---- destination block
    dest = DestinationOut(station=_ref(services, dest_stop.code), scheduled_arrival=scheduled_dest)
    dh = halts.get(dest_stop.code)
    if dh is not None and dh.provenance == "predicted" and dh.arr is not None:
        dest.provider_estimated_arrival = dh.arr
    if completed:
        dest.actual_arrival = run.last_reported_at if last_idx == d_idx else None
        dest.unavailable_reason = None if last_idx == d_idx else "Train has already passed the destination."
    else:
        dest.carry_forward_arrival = scheduled_dest + dt.timedelta(minutes=run.delay_min)
        final = next((p for p in predictions if p.station.code == dest_stop.code), None)
        if final is not None:
            dest.predicted_arrival = final.predicted_arrival
            dest.predicted_delay_minutes = final.predicted_delay_minutes
            if final.basis == "trained_model":
                dest.model_arrival = final.predicted_arrival
            if final.predicted_arrival < run.as_of:
                dest.predicted_arrival = None
                dest.predicted_delay_minutes = None
                dest.unavailable_reason = "Train is overdue; updated estimate unavailable."
                warnings.append(dest.unavailable_reason)
        else:
            dest.unavailable_reason = unavailable

    # ---- weather
    weather_out = None
    if not completed:
        codes = [train.stops[i].code for i in range(last_idx + 1, d_idx + 1)]
        try:
            w = await services.weather.get_weather(codes)
            weather_out = WeatherOut(
                source=_source(w.provenance),
                points=[
                    WeatherPointOut(station=_ref(services, p.station_code), sky=p.sky,
                                    temperature_c=p.temperature_c, visibility_m=p.visibility_m)
                    for p in w.value
                ],
            )
            if w.provenance.warning:
                warnings.append(w.provenance.warning)
        except AppError as exc:
            warnings.append(f"Weather unavailable: {exc.message}")

    # ---- commitment
    commitment_out, alerts_out = None, AlertsOut()
    if req.commitment.type != "none":
        target = dest.predicted_arrival or None
        commitment_out = await _assess_commitment(req, services, target, warnings)
        alerts_out = _alerts(req, services, commitment_out)

    return PredictionResponse(
        supported=True,
        train_number=train.number,
        train_name=train.name,
        journey_id=f"{train.number}-{req.origin_date.isoformat()}",
        origin_date=req.origin_date,
        boarding_station=_ref(services, req.boarding_station),
        destination_station=_ref(services, req.destination_station),
        generated_at=services.clock(),
        prediction_as_of=run.as_of,
        data_mode=effective_mode,
        prediction_method=method,
        prediction_fallback_reason=fallback_reason,
        model_version=model_version,
        journey_status="completed" if completed else "in_progress",
        current=CurrentStatus(
            last_station=_ref(services, run.last_station_code),
            last_reported_at=run.last_reported_at,
            delay_minutes=run.delay_min,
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
    )


def _advice(level: str) -> str:
    return {
        "critical": "Consider a backup plan now.",
        "warning": "Keep an eye on the journey and prepare alternatives.",
        "normal": "Your commitment is currently below the warning threshold.",
    }.get(level, "Risk cannot be assessed right now.")


async def _assess_commitment(req, services, predicted: Optional[dt.datetime], warnings: list[str]) -> CommitmentOut:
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
    warnings.append(
        f"Risk levels are heuristic: deterministic margins derived from a provisional {sigma:g}-minute "
        "spread, not a calibrated or validated model."
    )

    connection = None
    if c.type == "connection":
        code = services.registry.resolve_station(c.connecting_station)
        sched = services.connections.lookup(c.connecting_train, code, c.date) if code else None
        dep, dep_warnings = await estimate_departure(services, c.connecting_train, c.connecting_station, entered)
        warnings.extend(dep_warnings)
        if sched is not None:
            dep.scheduled, dep.scheduled_source, dep.scheduled_verified = sched.at, sched.source, True
        connection = ConnectionOut(
            train_number=c.connecting_train,
            boarding_station=_ref(services, code) if code else None,
            boarding_station_text=c.connecting_station.strip(),
            departure=dep,
        )
        if dep.used_source == "live_estimate":
            warnings.append(
                f"Connection departure uses a live estimate ({dep.live_estimate_basis}); a single "
                "labelled estimate with no uncertainty distribution."
            )
        else:
            warnings.append("Connection departure is passenger-entered, not live.")
        entered = dep.used  # the deadline follows the best available departure estimate
    deadline = entered - dt.timedelta(minutes=c.buffer_minutes)

    out = CommitmentOut(
        type=c.type, available=predicted is not None, priority=priority,
        commitment_time=entered_by_passenger, buffer_minutes=c.buffer_minutes, latest_safe_station_arrival=deadline,
        predicted_arrival=predicted, risk_level="unknown", sigma_minutes=sigma, thresholds=thresholds,
        advice=_advice("unknown"), connection=connection,
    )
    if predicted is None:
        out.unavailable_reason = "No destination arrival estimate is available."
        return out

    margin = minutes_between(deadline, predicted)
    out.margin_minutes = round(margin, 1)
    out.risk_level = level_for_margin(margin, priority, sigma)
    out.advice = _advice(out.risk_level)
    if services.settings.demo_probabilities:
        out.miss_probability_percent = round(miss_probability_pct(margin, sigma))
        out.probability_kind = "demo_simulated"
        warnings.append("Miss probability is simulated demo data; not calibrated.")
    return out


def _alerts(req, services, assessed: CommitmentOut) -> AlertsOut:
    if assessed.risk_level == "unknown":
        return AlertsOut(tracking_session=req.session_id)
    current = Notified(assessed.risk_level, assessed.miss_probability_percent, assessed.margin_minutes)
    now = services.clock()
    message = f"{assessed.risk_level.capitalize()} risk (heuristic): {assessed.advice}"

    def out(a: dict) -> AlertOut:
        return AlertOut(level=a["level"], probability_percent=a["probability_percent"],
                        probability_kind=assessed.probability_kind, message=a["message"], at=a["at"])

    if req.session_id:
        new, recent = services.alerts.evaluate(req.session_id, current, message, now)
        return AlertsOut(tracking_session=req.session_id, deduplicated=True,
                         new=[out(a) for a in new], recent=[out(a) for a in recent])
    # Stateless request: alert on any elevated level, nothing to deduplicate against.
    new = [] if current.level == "normal" else [
        AlertOut(level=current.level, probability_percent=current.probability,
                 probability_kind=assessed.probability_kind, message=message, at=now)
    ]
    return AlertsOut(new=new)
