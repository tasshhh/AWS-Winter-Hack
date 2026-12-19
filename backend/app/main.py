from __future__ import annotations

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
from .config import Settings
from .deps import Services, build_services
from .errors import AppError, InvalidRequest, ProviderUnavailable
from .schemas import (
    MonitoringOut, PredictionRequest, PredictionResponse, ScheduleOut, StationRef, StopOut, TrackingRequest,
    TrackingState, TrainListOut, TrainOut,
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
    app = FastAPI(title="Fog Mode API", version="0.4.0")
    app.state.services = services
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(services.settings.cors_origins),
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type", "Idempotency-Key"],
    )

    @app.exception_handler(AppError)
    async def app_error(_: Request, exc: AppError):
        message = exc.message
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
            "model_available": False,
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
        train = services.registry.get(train_number) if train_number.isdigit() and len(train_number) == 5 else None
        if train is None:
            raise AppError("Train not found in the supported set.", code="unsupported_train", status_code=404)
        return ScheduleOut(train=_train_out(train), stops=[_stop_out(s) for s in train.stops],
                           warnings=[DEMO_WARNING if fixture else RECORDED_WARNING])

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
    def _discard(session_id: str) -> None:
        services.tracking.delete(session_id)
        services.alerts.forget(session_id)

    def _state(record, assessment, new_session: bool = False, replayed: bool = False) -> TrackingState:
        monitoring = monitoring_state(assessment, services.settings, services.clock())
        if monitoring.state == "final":
            _discard(record.session_id)  # a finished journey stops consuming railway quota
            monitoring.session_closed = True
        return TrackingState(session_id=record.session_id, created_at=record.created_at,
                             expires_at=record.expires_at, new_session=new_session, replayed=replayed,
                             monitoring=monitoring, assessment=assessment)

    async def _finish_create(record) -> TrackingState:
        try:
            assessment = await predict_journey(record.request, services)
        except BaseException:
            _discard(record.session_id)  # a failed creation must never leave an active session behind
            raise
        if not assessment.supported:
            _discard(record.session_id)
            return TrackingState(session_id=record.session_id, created_at=record.created_at,
                                 expires_at=record.expires_at, new_session=True, assessment=assessment,
                                 monitoring=MonitoringOut(state="final", reason="unsupported", session_closed=True))
        return _state(record, assessment, new_session=True)

    @app.post("/api/v1/tracking", response_model=TrackingState)
    async def tracking_create(
        req: TrackingRequest, idempotency_key: Optional[str] = Header(None, alias="Idempotency-Key"),
    ):
        """Start tracking. With an `Idempotency-Key` header, a repeat of the same operation (for example after
        a lost response) returns the session the first attempt created instead of starting a second one."""
        key = _valid_key(idempotency_key)
        record = services.tracking.create(PredictionRequest(**req.model_dump(mode="python")))
        if key is None:
            return await _finish_create(record)
        fingerprint = _fingerprint(req)
        for _ in range(4):
            won, owner_id, owner_fp = services.tracking.claim_key(key, fingerprint, record.session_id,
                                                                  record.expires_at)
            if won:
                return await _finish_create(record)
            if owner_fp != fingerprint:
                _discard(record.session_id)
                raise AppError("This Idempotency-Key was already used for a different request.",
                               code="idempotency_key_conflict", status_code=409)
            existing = services.tracking.get(owner_id)
            if existing is not None:
                _discard(record.session_id)  # our provisional session is not needed
                assessment = await predict_journey(existing.request, services)
                return _state(existing, assessment, replayed=True)
            # The first attempt's session is gone (its creation failed, it finished, or it was stopped):
            # this attempt takes the key over and becomes the session.
            if services.tracking.replace_key(key, owner_id, fingerprint, record.session_id, record.expires_at):
                return await _finish_create(record)
        _discard(record.session_id)
        raise AppError("Another identical request is in progress. Please retry.", code="request_in_progress",
                       status_code=409)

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
        _discard(session_id)  # manual stop: cancel the session and its alert state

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
