"""Request/response contracts. Station codes are canonical; times are timezone-aware IST."""
from __future__ import annotations

import datetime as dt
import re
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

TRAIN_RE = re.compile(r"^\d{5}$")
STATION_RE = re.compile(r"^[A-Za-z0-9]{1,8}$")


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------- requests
class CommitmentIn(StrictModel):
    type: Literal["none", "personal", "connection"]
    date: Optional[dt.date] = None  # IST
    time: Optional[dt.time] = None  # IST, HH:MM
    buffer_minutes: Optional[int] = Field(None, ge=0, le=1440)
    priority: Optional[int] = Field(None, ge=1, le=5)
    connecting_train: Optional[str] = None
    connecting_station: Optional[str] = Field(None, max_length=64)

    @model_validator(mode="after")
    def _check(self):
        if self.type == "none":
            return self
        missing = [n for n in ("date", "time", "buffer_minutes") if getattr(self, n) is None]
        if missing:
            raise ValueError("Missing required commitment fields: " + ", ".join(missing))
        if self.time.tzinfo is not None:
            raise ValueError("Commitment time must be a plain IST time (HH:MM).")
        if self.type == "personal" and self.priority is None:
            raise ValueError("Personal commitments require a priority from 1 to 5.")
        if self.type == "connection":
            if not self.connecting_train or not TRAIN_RE.match(self.connecting_train.strip()):
                raise ValueError("Connecting train must be a five-digit number.")
            if not (self.connecting_station or "").strip():
                raise ValueError("Connecting station is required.")
        return self


class PredictionRequest(StrictModel):
    train_number: str
    origin_date: dt.date  # date the train left its origin (IST)
    boarding_station: str
    destination_station: str
    commitment: CommitmentIn = Field(default_factory=lambda: CommitmentIn(type="none"))
    # Alert de-duplication is tracked per session_id. Without one, alerts are not de-duplicated.
    session_id: Optional[str] = Field(None, pattern=r"^[A-Za-z0-9:_.\-]{1,128}$")
    # Fixture mode only: the replay advances from this moment. Ignored in live modes.
    tracking_started_at: Optional[dt.datetime] = None

    @field_validator("train_number")
    @classmethod
    def _train(cls, v: str) -> str:
        v = v.strip()
        if not TRAIN_RE.match(v):
            raise ValueError("Train number must be five digits.")
        return v

    @field_validator("boarding_station", "destination_station")
    @classmethod
    def _station(cls, v: str) -> str:
        v = v.strip().upper()
        if not STATION_RE.match(v):
            raise ValueError("Station code must be 1-8 letters or digits.")
        return v

    @field_validator("tracking_started_at")
    @classmethod
    def _aware(cls, v):
        if v is not None and (v.tzinfo is None or v.utcoffset() is None):
            raise ValueError("tracking_started_at must include a timezone offset.")
        return v


# ---------------------------------------------------------------- responses
class SourceInfo(BaseModel):
    mode: str  # "fixture" | "live"
    source: str
    freshness: str  # "simulated" | "fetched" | "fresh" | "stale"
    fetched_at: Optional[dt.datetime] = None
    expires_at: Optional[dt.datetime] = None
    warning: Optional[str] = None


class StationRef(BaseModel):
    code: str
    name: str


class CurrentStatus(BaseModel):
    last_station: StationRef
    last_reported_at: dt.datetime
    delay_minutes: float


class StopPredictionOut(BaseModel):
    station: StationRef
    scheduled_arrival: dt.datetime
    predicted_arrival: dt.datetime
    predicted_delay_minutes: float
    basis: str  # "baseline_carry_forward" | "trained_model" | "terminal_carry_forward"
    prediction_interval: None = None  # not available until validated uncertainty exists


class DestinationOut(BaseModel):
    station: StationRef
    scheduled_arrival: dt.datetime
    carry_forward_arrival: Optional[dt.datetime] = None
    predicted_arrival: Optional[dt.datetime] = None
    predicted_delay_minutes: Optional[float] = None
    model_arrival: Optional[dt.datetime] = None  # only populated by an approved trained model
    # The railway provider's own forecast, shown for comparison. Not our prediction.
    provider_estimated_arrival: Optional[dt.datetime] = None
    actual_arrival: Optional[dt.datetime] = None
    prediction_interval: None = None
    unavailable_reason: Optional[str] = None


class WeatherPointOut(BaseModel):
    station: StationRef
    sky: Optional[str] = None
    temperature_c: Optional[float] = None
    visibility_m: Optional[float] = None


class WeatherOut(BaseModel):
    source: SourceInfo
    points: list[WeatherPointOut] = []


class Thresholds(BaseModel):
    warning_percent: int
    critical_percent: int
    warning_margin_minutes: float
    critical_margin_minutes: float
    basis: str = "heuristic"


class DepartureOut(BaseModel):
    passenger_entered: dt.datetime
    scheduled: Optional[dt.datetime] = None
    scheduled_source: Optional[str] = None
    scheduled_verified: bool = False
    live_estimate: Optional[dt.datetime] = None
    # "observed_departure" | "provider_estimate" | "provider_predicted" | "carry_forward_delay"
    # | "trained_model_dwell_approx"
    live_estimate_basis: Optional[str] = None
    live_estimate_note: Optional[str] = None
    connecting_delay_minutes: Optional[float] = None
    used: dt.datetime
    used_source: str  # "live_estimate" | "passenger_entered"
    # "performed" | "not_yet_due" | "unavailable" | "not_attempted"
    live_check: str = "not_attempted"
    monitoring_window_minutes: int = 180
    model_support: Optional[dict] = None
    status_source: Optional[SourceInfo] = None


class ConnectionOut(BaseModel):
    train_number: str
    boarding_station: Optional[StationRef] = None
    boarding_station_text: str
    departure: DepartureOut


class CommitmentOut(BaseModel):
    type: str
    available: bool
    unavailable_reason: Optional[str] = None
    priority: int
    commitment_time: dt.datetime
    buffer_minutes: int
    latest_safe_station_arrival: dt.datetime
    predicted_arrival: Optional[dt.datetime] = None
    margin_minutes: Optional[float] = None
    risk_level: str  # "normal" | "warning" | "critical" | "unknown"
    risk_basis: str = "heuristic_margin_provisional_sigma"
    calibrated: bool = False
    sigma_minutes: float
    thresholds: Thresholds
    miss_probability_percent: Optional[int] = None
    probability_kind: Optional[str] = None  # "demo_simulated" when present
    advice: str
    connection: Optional[ConnectionOut] = None


class AlertOut(BaseModel):
    level: str
    probability_percent: Optional[int] = None
    probability_kind: Optional[str] = None
    message: str
    at: dt.datetime


class AlertsOut(BaseModel):
    tracking_session: Optional[str] = None
    deduplicated: bool = False
    new: list[AlertOut] = []
    recent: list[AlertOut] = []


class UnsupportedReason(BaseModel):
    code: str
    message: str


class PredictionResponse(BaseModel):
    supported: bool
    unsupported_reason: Optional[UnsupportedReason] = None
    train_number: str
    train_name: Optional[str] = None
    journey_id: Optional[str] = None  # provisional: "<train>-<origin_date>"
    origin_date: Optional[dt.date] = None
    boarding_station: Optional[StationRef] = None
    destination_station: Optional[StationRef] = None
    generated_at: dt.datetime
    prediction_as_of: Optional[dt.datetime] = None
    data_mode: str  # "fixture" | "live_baseline" | "live_ml" (effective mode)
    prediction_method: Optional[str] = None
    prediction_fallback_reason: Optional[str] = None  # set when a requested method was unavailable
    model_version: Optional[str] = None
    journey_status: Optional[str] = None  # "in_progress" | "completed"
    current: Optional[CurrentStatus] = None
    destination: Optional[DestinationOut] = None
    predictions: list[StopPredictionOut] = []
    weather: Optional[WeatherOut] = None
    railway_source: Optional[SourceInfo] = None
    timetable: Optional[dict] = None
    commitment: Optional[CommitmentOut] = None
    alerts: AlertsOut = AlertsOut()
    stale: bool = False
    refresh_after_seconds: int = 600
    warnings: list[str] = []


# ---------------------------------------------------------------- catalogue
class StopOut(BaseModel):
    station: StationRef
    scheduled_minutes_from_origin_midnight: int
    day_offset: int
    scheduled_time_ist: str
    coverage: str


class TrainOut(BaseModel):
    number: str
    name: str
    origin: StationRef
    terminus: StationRef
    stops: int
    timetable_source: str
    verified_current_timetable: bool


class TrainListOut(BaseModel):
    trains: list[TrainOut]
    warnings: list[str]


class ScheduleOut(BaseModel):
    train: TrainOut
    stops: list[StopOut]
    warnings: list[str]
