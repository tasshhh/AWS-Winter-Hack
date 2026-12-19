"""Request/response contracts. Station codes are canonical; times are timezone-aware IST."""
from __future__ import annotations

import datetime as dt
import re
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

TRAIN_RE = re.compile(r"^\d{5}$")
STATION_RE = re.compile(r"^[A-Za-z0-9]{1,8}$")
MIN_DATE, MAX_DATE = dt.date(2020, 1, 1), dt.date(2100, 12, 31)


def _check_date(v: Optional[dt.date]) -> Optional[dt.date]:
    if v is not None and not (MIN_DATE <= v <= MAX_DATE):
        raise ValueError(f"Date must be between {MIN_DATE} and {MAX_DATE}.")
    return v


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

    _date = field_validator("date")(lambda cls, v: _check_date(v))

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


class JourneyFields(StrictModel):
    train_number: str
    # Exactly one of origin_date / boarding_date. origin_date is the date the train left its ORIGIN
    # station; boarding_date is the date the passenger boards (the server derives origin_date from it,
    # which handles overnight journeys).
    origin_date: Optional[dt.date] = None
    boarding_date: Optional[dt.date] = None
    boarding_station: str
    destination_station: str
    commitment: CommitmentIn = Field(default_factory=lambda: CommitmentIn(type="none"))

    _dates = field_validator("origin_date", "boarding_date")(lambda cls, v: _check_date(v))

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

    @model_validator(mode="after")
    def _dates_and_commitment(self):
        if (self.origin_date is None) == (self.boarding_date is None):
            raise ValueError("Provide exactly one of origin_date or boarding_date.")
        floor = self.origin_date or self.boarding_date
        if self.commitment.type != "none" and self.commitment.date < floor:
            raise ValueError("Commitment date cannot be before the journey date.")
        return self


class PredictionRequest(JourneyFields):
    # Alert de-duplication is tracked per session_id. Without one, alerts are not de-duplicated.
    session_id: Optional[str] = Field(None, pattern=r"^[A-Za-z0-9:_.\-]{1,128}$")
    # Fixture mode only: the replay advances from this moment. Ignored in live modes.
    tracking_started_at: Optional[dt.datetime] = None

    @field_validator("tracking_started_at")
    @classmethod
    def _aware(cls, v):
        if v is not None and (v.tzinfo is None or v.utcoffset() is None):
            raise ValueError("tracking_started_at must include a timezone offset.")
        return v


class TrackingRequest(JourneyFields):
    """Create a tracking session. The server generates the session id."""


class TrainLookupRequest(StrictModel):
    """Explicitly look up a 5-digit train number to load its passenger halts and schedule."""
    train_number: str
    date: Optional[dt.date] = None  # IST origin date to query; defaults to today IST

    _date = field_validator("date")(lambda cls, v: _check_date(v))

    @field_validator("train_number")
    @classmethod
    def _train(cls, v: str) -> str:
        v = v.strip()
        if not TRAIN_RE.match(v):
            raise ValueError("Train number must be five digits.")
        return v


# ---------------------------------------------------------------- responses
class SourceInfo(BaseModel):
    mode: str  # "fixture" | "live"
    source: str
    freshness: str  # "simulated" | "fetched" | "fresh" | "stale"
    fetched_at: Optional[dt.datetime] = None
    expires_at: Optional[dt.datetime] = None
    warning: Optional[str] = None
    # The provider's own last-update time, which is what real data freshness depends on.
    last_observation_at: Optional[dt.datetime] = None
    observation_age_minutes: Optional[float] = None


class StationRef(BaseModel):
    code: str
    name: str


class CurrentStatus(BaseModel):
    last_station: StationRef
    last_reported_at: dt.datetime
    delay_minutes: float  # latest observed event (departure delay if it has left, else arrival delay)
    arrival_delay_minutes: Optional[float] = None
    departure_delay_minutes: Optional[float] = None
    delay_basis: Optional[str] = None  # "arrival" | "departure"


class PredictionIntervalOut(BaseModel):
    lower: dt.datetime
    upper: dt.datetime
    nominal_coverage: float = 0.8
    method: str = "h6_u1_duration"


class StopPredictionOut(BaseModel):
    station: StationRef
    scheduled_arrival: dt.datetime
    predicted_arrival: Optional[dt.datetime] = None
    predicted_delay_minutes: Optional[float] = None
    state: str = "upcoming"  # "upcoming" | "overdue" (predicted time already passed: not a valid ETA)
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
    prediction_interval: Optional[PredictionIntervalOut] = None
    unavailable_reason: Optional[str] = None
    # "available" | "overdue" (predicted time already passed) | "completed" (actual arrival known)
    # | "unavailable" (supported journey, but no arrival could be established right now)
    prediction_status: str = "available"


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
    warning_margin_minutes: Optional[float] = None
    critical_margin_minutes: Optional[float] = None
    basis: str = "heuristic"


class DepartureOut(BaseModel):
    passenger_entered: dt.datetime
    # not_checked | pending | departed (observed) | unconfirmed (should have left, not confirmed by the railway)
    departure_state: str = "not_checked"
    # The railway's schedule disagrees with the entered time by more than 30 minutes.
    entered_time_suspect: bool = False
    entered_time_difference_minutes: Optional[float] = None  # railway schedule minus entered time
    already_departed: bool = False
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
    # "normal" | "warning" | "critical" | "unknown" for forecasts; "feasible" | "infeasible" | "missed" are
    # settled outcomes computed from the actual arrival. "feasible" means the transfer/commitment was
    # theoretically possible; it never confirms the passenger boarded or attended.
    risk_level: str
    connection_status: Optional[str] = None  # connections only: "pending" | "departed"
    actual_arrival: Optional[dt.datetime] = None
    risk_basis: str = "heuristic_margin_provisional_sigma"
    calibrated: bool = False
    sigma_minutes: Optional[float] = None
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


class DebugInfo(BaseModel):
    """For logs, debugging and evaluation. Not for display to passengers."""
    prediction_method: Optional[str] = None
    prediction_fallback_reason: Optional[str] = None
    model_version: Optional[str] = None
    requested_mode: str
    effective_mode: str
    delay_basis: Optional[str] = None
    current_arrival_delay_minutes: Optional[float] = None
    observation_age_minutes: Optional[float] = None
    # Technical notes (risk heuristics, estimation methods, model availability). Never shown to passengers.
    diagnostics: list[str] = []


class PredictionResponse(BaseModel):
    supported: bool
    unsupported_reason: Optional[UnsupportedReason] = None
    train_number: str
    train_name: Optional[str] = None
    journey_id: Optional[str] = None  # provisional: "<train>-<origin_date>"
    origin_date: Optional[dt.date] = None  # date the train left its origin
    boarding_date: Optional[dt.date] = None  # date the passenger boards (differs for overnight runs)
    boarding_station: Optional[StationRef] = None
    destination_station: Optional[StationRef] = None
    generated_at: dt.datetime
    prediction_as_of: Optional[dt.datetime] = None
    data_mode: str  # configured mode: "fixture" | "live_baseline" | "live_ml"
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
    debug: Optional[DebugInfo] = None


# ---------------------------------------------------------------- catalogue
class StopOut(BaseModel):
    station: StationRef
    scheduled_minutes_from_origin_midnight: int
    day_offset: int
    scheduled_time_ist: str  # arrival time (departure time at the origin)
    scheduled_departure_ist: Optional[str] = None  # null for a terminus
    boarding_day_offset: int = 0  # day a passenger boards (the departure time), relative to the origin date
    coverage: str


class TrainOut(BaseModel):
    number: str
    name: str
    origin: StationRef
    terminus: StationRef
    stops: int
    timetable_source: str
    verified_current_timetable: bool
    model_coverage_verified: bool = False


class TrainListOut(BaseModel):
    data_mode: str
    inventory_source: str
    trains: list[TrainOut]
    warnings: list[str]
    stops: Optional[dict[str, list[StopOut]]] = None  # only with ?include_stops=true


class ScheduleOut(BaseModel):
    train: TrainOut
    stops: list[StopOut]
    warnings: list[str]



# ---------------------------------------------------------------- tracking
class MonitoringOut(BaseModel):
    """Server-side stopping rule for a tracked journey. When state == "final" the frontend stops polling,
    keeps the last result it has, and may DELETE the session."""
    state: str  # "active" | "final"
    reason: str  # see FRONTEND_INTEGRATION.md
    final_by: Optional[dt.datetime] = None  # active but bounded: monitoring ends by this time at the latest
    session_closed: bool = False  # true when the backend has already deleted the tracking session


class TrackingState(BaseModel):
    session_id: str
    created_at: dt.datetime
    expires_at: dt.datetime
    refresh_after_seconds: int = 600
    new_session: bool = False
    # true when an Idempotency-Key retry was recognised and the EXISTING session is returned
    replayed: bool = False
    monitoring: Optional[MonitoringOut] = None
    assessment: PredictionResponse
