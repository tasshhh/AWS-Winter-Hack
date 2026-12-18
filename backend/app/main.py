from __future__ import annotations

import logging
from typing import Optional

from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .adapters.frontend_v13 import FrontendTrip, to_prediction_request
from .config import Settings
from .deps import Services, build_services
from .errors import AppError
from .schemas import (
    PredictionRequest, PredictionResponse, ScheduleOut, StationRef, StopOut, TrainListOut, TrainOut,
)
from .service import predict_journey

log = logging.getLogger("fogmode")
SCHEDULE_WARNING = "Timetable is demonstration data copied from the frontend mock; not a verified current schedule."


def _train_out(train, services: Services) -> TrainOut:
    first, last = train.stops[0], train.stops[-1]
    return TrainOut(
        number=train.number, name=train.name,
        origin=StationRef(code=first.code, name=first.name),
        terminus=StationRef(code=last.code, name=last.name),
        stops=len(train.stops), timetable_source=train.schedule_source,
        verified_current_timetable=train.verified_current_timetable,
    )


def create_app(services: Optional[Services] = None, settings: Optional[Settings] = None) -> FastAPI:
    services = services or build_services(settings or Settings.from_env())
    app = FastAPI(title="Fog Mode API", version="0.2.0")
    app.state.services = services
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(services.settings.cors_origins),
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @app.exception_handler(AppError)
    async def app_error(_: Request, exc: AppError):
        return JSONResponse(status_code=exc.status_code, content={"error": {"code": exc.code, "message": exc.message}})

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError):
        details = [
            {"field": ".".join(str(p) for p in e["loc"] if p != "body"), "message": e["msg"]}
            for e in exc.errors()
        ]
        return JSONResponse(status_code=422, content={"error": {"code": "invalid_request", "message": "Invalid request.", "details": details}})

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

    @app.get("/api/v1/trains", response_model=TrainListOut)
    async def trains(q: str = Query("", max_length=64)):
        found = services.registry.search(q) if q else services.registry.trains()
        return TrainListOut(trains=[_train_out(t, services) for t in found], warnings=[SCHEDULE_WARNING])

    @app.get("/api/v1/trains/{train_number}", response_model=ScheduleOut)
    async def train_detail(train_number: str):
        train = services.registry.get(train_number) if train_number.isdigit() and len(train_number) == 5 else None
        if train is None:
            raise AppError("Train not found in the supported set.", code="unsupported_train", status_code=404)
        stops = [
            StopOut(
                station=StationRef(code=s.code, name=s.name),
                scheduled_minutes_from_origin_midnight=s.sched_min,
                day_offset=s.sched_min // 1440,
                scheduled_time_ist=f"{(s.sched_min % 1440) // 60:02d}:{s.sched_min % 60:02d}",
                coverage=s.coverage,
            )
            for s in train.stops
        ]
        return ScheduleOut(train=_train_out(train, services), stops=stops, warnings=[SCHEDULE_WARNING])

    @app.post("/api/v1/predictions", response_model=PredictionResponse)
    async def predictions(req: PredictionRequest):
        return await predict_journey(req, services)

    @app.post("/api/v1/frontend/v13/predictions", response_model=PredictionResponse)
    async def frontend_v13(trip: FrontendTrip):
        return await predict_journey(to_prediction_request(trip, services.registry), services)

    @app.get("/api/v1/usage")
    async def usage():
        return {
            "railway_quota": services.quota.status(),
            "cache": {"upstream_fetches": services.fetcher.fetch_count},
        }

    return app


app = create_app()
