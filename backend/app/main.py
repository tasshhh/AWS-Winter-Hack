from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
from typing import Optional

from fastapi import FastAPI, Header, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from .adapters.frontend_v13 import FrontendTrip, to_prediction_request
from . import budget
from .config import Settings
from .deps import Services, build_services
from .discovery import DISCOVERED_WARNING, lookup_train, resolve_known_train
from .errors import AppError, InvalidRequest, ProviderUnavailable, RunNotAvailable
from .schemas import (
    MonitoringOut, PredictionRequest, PredictionResponse, ScheduleOut, StationRef, StopOut, TrackingRequest,
    TrackingState, TrainListOut, TrainLookupRequest, TrainOut,
)
from .monitoring import monitoring_state
from .service import predict_journey

log = logging.getLogger("fogmode")
DEMO_WARNING = "Timetable is demonstration data copied from the frontend mock; not a verified current schedule."
RECORDED_WARNING = ("Inventory is limited to trains whose schedules were recorded from the railway provider; "
                    "it will expand once verified coverage is integrated.")


def _details(exc) -> list[dict]:
    return [
        {"field": ".".join(str(p) for p in e["loc"] if p != "body"), "message": e["msg"]}
        for e in exc.errors()
    ]


def _train_out(train) -> TrainOut:
    first, last = train.stops[0], train.stops[-1]
    return TrainOut(
        number=train.number, name=train.name,
        origin=StationRef(code=first.code, name=first.name),
        terminus=StationRef(code=last.code, name=last.name),
        stops=len(train.stops), timetable_source=train.schedule_source,
        verified_current_timetable=train.verified_current_timetable,
        model_coverage_verified=train.coverage_verified,
    )


def _hhmm(minutes: int) -> str:
    return f"{(minutes % 1440) // 60:02d}:{minutes % 60:02d}"


def _stop_out(s) -> StopOut:
    return StopOut(
        station=StationRef(code=s.code, name=s.name),
        scheduled_minutes_from_origin_midnight=s.sched_min,
        day_offset=s.sched_min // 1440,
        scheduled_time_ist=_hhmm(s.sched_min),
        scheduled_departure_ist=_hhmm(s.dep_min) if s.dep_min is not None else None,
        boarding_day_offset=s.boarding_min // 1440,
        coverage=s.coverage,
    )


_KEY_RE = re.compile(r"^[A-Za-z0-9_\-]{16,128}$")


def _valid_key(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    if not _KEY_RE.match(value):
        raise InvalidRequest("Idempotency-Key must be 16-128 characters: letters, digits, hyphen or underscore.")
    return value


def _fingerprint(req) -> str:
    """Stable hash of the request body, so a key reused for a DIFFERENT request is rejected."""
    return hashlib.sha256(json.dumps(req.model_dump(mode="json"), sort_keys=True).encode()).hexdigest()


def create_app(services: Optional[Services] = None, settings: Optional[Settings] = None) -> FastAPI:
    services = services or build_services(settings or Settings.from_env())
    fixture = services.settings.data_mode == "fixture"
    app = FastAPI(title="transitQ API", version="0.4.0")
    app.state.services = services
    app.add_middleware(budget.RequestBudgetMiddleware, total_s=services.settings.request_budget_s)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(services.settings.cors_origins),
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type", "Idempotency-Key"],
    )

    @app.exception_handler(AppError)
    async def app_error(_: Request, exc: AppError):
        message = exc.message
        if isinstance(exc, RunNotAvailable):
            # A fact about the train, not an outage: say so plainly.
            return JSONResponse(status_code=409, content={"error": {
                "code": "train_cancelled" if exc.reason == "cancelled" else "train_not_started", "message": message}})
        if isinstance(exc, ProviderUnavailable):
            # Passengers never see provider, quota or cache internals; the detail stays in the server log.
            log.warning("Provider error %s: %s", exc.code, exc.message)
            message = "Live railway information is temporarily unavailable. Please try again shortly."
        body = {"code": exc.code, "message": message}
        if exc.details:
            body["details"] = exc.details
        return JSONResponse(status_code=exc.status_code, content={"error": body})

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError):
        return JSONResponse(status_code=422, content={"error": {
            "code": "invalid_request", "message": "Invalid request.", "details": _details(exc)}})

    @app.exception_handler(ValidationError)
    async def model_validation_error(_: Request, exc: ValidationError):
        return JSONResponse(status_code=422, content={"error": {
            "code": "invalid_request", "message": "Invalid request.", "details": _details(exc)}})

    @app.exception_handler(Exception)
    async def unexpected(_: Request, exc: Exception):
        log.exception("Unhandled error")  # stack trace stays in server logs only
        return JSONResponse(status_code=500, content={"error": {"code": "internal_error", "message": "Internal error."}})

    @app.get("/health")
    async def health():
        s = services.settings
        return {
            "status": "ok",
            "data_mode": s.data_mode,
            "live_railway_configured": bool(s.railradar_api_key),
            "model_available": services.model_available(),
            "provisional_sigma_minutes": s.provisional_sigma_min,
            "demo_probabilities": s.demo_probabilities,
        }

    # ------------------------------------------------------------------ inventory
    # exclude_unset: `stops` is omitted unless requested, but explicit nulls inside it (a terminus has
    # scheduled_departure_ist: null) are kept, as documented.
    @app.get("/api/v1/trains", response_model=TrainListOut, response_model_exclude_unset=True)
    async def trains(q: str = Query("", max_length=64), include_stops: bool = False):
        found = services.registry.search(q) if q else services.registry.trains()
        extra = {"stops": {t.number: [_stop_out(s) for s in t.stops] for t in found}} if include_stops else {}
        return TrainListOut(
            data_mode=services.settings.data_mode,
            inventory_source="frontend_demo_mock" if fixture else "railradar_recorded",
            trains=[_train_out(t) for t in found],
            warnings=[DEMO_WARNING if fixture else RECORDED_WARNING],
            **extra,
        )

    @app.get("/api/v1/trains/{train_number}", response_model=ScheduleOut)
    async def train_detail(train_number: str):
        """Read-only train schedule lookup: checks static inventory and already-cached discovered trains only.
        Never makes a railway provider call; use POST /api/v1/trains/lookup to discover a new train."""
        if not (train_number.isdigit() and len(train_number) == 5):
            raise AppError("Train not found in the supported set.", code="unsupported_train", status_code=404)
        static = services.registry.get(train_number)
        if static is not None:
            return ScheduleOut(train=_train_out(static), stops=[_stop_out(s) for s in static.stops],
                               warnings=[DEMO_WARNING if fixture else RECORDED_WARNING])
        cached = await resolve_known_train(train_number, services, allow_stale=True)
        if cached is None:
            raise AppError("Train not found in the supported set.", code="unsupported_train", status_code=404)
        return ScheduleOut(train=_train_out(cached), stops=[_stop_out(s) for s in cached.stops],
                           warnings=[DISCOVERED_WARNING])

    @app.post("/api/v1/trains/lookup", response_model=ScheduleOut)
    async def train_lookup(req: TrainLookupRequest):
        """Explicitly look up a 5-digit train number. Returns static/cached schedules free, or makes at most
        ONE live railway call for trains inside FOG_ALLOWED_TRAIN_RANGES and caches the schedule for 24 h."""
        train, from_static = await lookup_train(req.train_number, services, req.date)
        warning = (DEMO_WARNING if fixture else RECORDED_WARNING) if from_static else DISCOVERED_WARNING
        return ScheduleOut(train=_train_out(train), stops=[_stop_out(s) for s in train.stops], warnings=[warning])

    @app.get("/api/v1/stations")
    async def stations(q: str = Query("", max_length=64)):
        term = q.strip().lower()
        items = [{"code": c, "name": n} for c, n in services.registry.stations().items()
                 if not term or term in c.lower() or term in n.lower()]
        return {"stations": items}

    # ------------------------------------------------------------------ prediction
    @app.post("/api/v1/predictions", response_model=PredictionResponse)
    async def predictions(req: PredictionRequest):
        return await predict_journey(req, services)

    @app.post("/api/v1/connections/assessments", response_model=PredictionResponse)
    async def connection_assessment(req: PredictionRequest):
        if req.commitment.type != "connection":
            raise InvalidRequest("This endpoint requires commitment.type = \"connection\".")
        return await predict_journey(req, services)

    # ------------------------------------------------------------------ tracking
    def _close(session_id: str, how: str) -> None:
        """End a session. how: "stopped" (passenger), "finished" (backend), "drop" (never confirmed / failed
        creation). stopped and finished are remembered against the Idempotency-Key so a delayed retry cannot
        bring the session back."""
        if how == "stopped":
            services.tracking.stop(session_id)
        elif how == "finished":
            services.tracking.finish(session_id)
        else:
            services.tracking.delete(session_id)
        services.alerts.forget(session_id)

    def _state(record, assessment, new_session: bool = False, replayed: bool = False) -> TrackingState:
        monitoring = monitoring_state(assessment, services.settings, services.clock())
        if monitoring.state == "final":
            _close(record.session_id, "finished")  # a finished journey stops consuming railway quota
            monitoring.session_closed = True
        elif record.monitor_final:
            services.tracking.mark_monitor_final(record.session_id, False)  # no longer final: monitor resumes
        return TrackingState(session_id=record.session_id, created_at=record.created_at,
                             expires_at=record.expires_at, new_session=new_session, replayed=replayed,
                             monitoring=monitoring, assessment=assessment)

    def _unsupported_state(record, assessment) -> TrackingState:
        return TrackingState(session_id=record.session_id, created_at=record.created_at,
                             expires_at=record.expires_at, new_session=True, assessment=assessment,
                             monitoring=MonitoringOut(state="final", reason="unsupported", session_closed=True))

    async def _create_plain(record) -> TrackingState:
        try:
            assessment = await predict_journey(record.request, services)
        except BaseException:
            _close(record.session_id, "drop")  # a failed creation must never leave an active session behind
            raise
        if not assessment.supported:
            _close(record.session_id, "drop")
            return _unsupported_state(record, assessment)
        return _state(record, assessment, new_session=True)

    async def _create_keyed(key: str, fingerprint: str, request: PredictionRequest) -> TrackingState:
        """The first attempt (or a takeover) for an Idempotency-Key. The session stays invisible until its first
        assessment succeeded AND this attempt still owns the key; nothing here ever deletes a session that a
        retry might be relying on."""
        wait_s = min(services.settings.idempotency_wait_s, max(1.0, (budget.remaining() or 99.0) - 8.0))
        deadline = asyncio.get_running_loop().time() + wait_s
        while True:
            begun = services.tracking.begin(key, fingerprint, request)
            if begun.kind == "conflict":
                raise AppError("This Idempotency-Key was already used for a different request.",
                               code="idempotency_key_conflict", status_code=409)
            if begun.kind == "stopped":
                raise AppError("Tracking for this request was stopped. Start a new journey with a new "
                               "Idempotency-Key.", code="tracking_stopped", status_code=409)
            if begun.kind == "finished":
                done = await predict_journey(begun.request, services)
                monitoring = monitoring_state(done, services.settings, services.clock())
                if monitoring.state != "final":
                    monitoring = MonitoringOut(state="final", reason="journey_completed")
                monitoring.session_closed = True
                now = services.clock()
                return TrackingState(session_id=begun.session_id, created_at=now, expires_at=now, replayed=True,
                                     monitoring=monitoring, assessment=done)
            if begun.kind == "existing":
                assessment = await predict_journey(begun.record.request, services)
                return _state(begun.record, assessment, replayed=True)
            if begun.kind == "in_progress":
                # The first attempt is still running. Wait for it instead of starting a second session.
                if asyncio.get_running_loop().time() >= deadline:
                    raise AppError("The first attempt to start tracking is still in progress. Retry in a few "
                                   "seconds with the same Idempotency-Key.", code="request_in_progress",
                                   status_code=409)
                await asyncio.sleep(0.25)
                continue
            record = begun.record  # created: this attempt owns the key
            try:
                assessment = await predict_journey(record.request, services)
            except BaseException:
                services.tracking.fail(key, record.session_id)
                services.alerts.forget(record.session_id)
                raise
            if not assessment.supported:
                services.tracking.fail(key, record.session_id)
                services.alerts.forget(record.session_id)
                return _unsupported_state(record, assessment)
            try:
                confirmed = services.tracking.confirm(key, record.session_id, record)
            except BaseException:
                # e.g. a database error while registering the session: it must not stay behind
                services.tracking.fail(key, record.session_id)
                services.tracking.delete(record.session_id)
                services.alerts.forget(record.session_id)
                raise
            if confirmed:
                return _state(record, assessment, new_session=True)
            # Lost ownership while assessing (lease expired and a retry took over, or it was stopped meanwhile).
            # Our session was never visible; drop its traces and report whatever the key says now.
            services.alerts.forget(record.session_id)
            services.tracking.delete(record.session_id)

    @app.post("/api/v1/tracking", response_model=TrackingState)
    async def tracking_create(
        req: TrackingRequest, idempotency_key: Optional[str] = Header(None, alias="Idempotency-Key"),
    ):
        """Start tracking. With an `Idempotency-Key` header, a repeat of the same operation (for example after
        a lost response) returns the session the first attempt created instead of starting a second one."""
        key = _valid_key(idempotency_key)
        request = PredictionRequest(**req.model_dump(mode="python"))
        if key is None:
            return await _create_plain(services.tracking.create(request))
        return await _create_keyed(key, _fingerprint(req), request)

    @app.get("/api/v1/tracking/{session_id}", response_model=TrackingState)
    async def tracking_refresh(session_id: str):
        record = services.tracking.get(session_id)
        if record is None:
            raise AppError("Tracking session not found or expired. Start a new one.",
                           code="tracking_session_not_found", status_code=404)
        assessment = await predict_journey(record.request, services)
        return _state(record, assessment)

    @app.delete("/api/v1/tracking/{session_id}", status_code=204)
    async def tracking_delete(session_id: str):
        _close(session_id, "stopped")  # manual stop: cancel the session; a delayed retry cannot restart it
    # ------------------------------------------------------------------ operations
    @app.get("/api/v1/usage")
    async def usage():
        return {
            "railway_quota": services.quota.status(),
            "cache": {"upstream_fetches": services.fetcher.fetch_count},
        }

    # ------------------------------------------------------------------ legacy frontend (V1.3)
    @app.post("/api/v1/frontend/v13/predictions", response_model=PredictionResponse)
    async def frontend_v13(trip: FrontendTrip):
        if not fixture:
            raise AppError(
                "The V1.3 index-based frontend payload is only supported in fixture mode. "
                "Send station codes to /api/v1/predictions instead.",
                code="legacy_adapter_disabled", status_code=409,
            )
        return await predict_journey(to_prediction_request(trip, services.registry), services)

    return app


app = create_app()
