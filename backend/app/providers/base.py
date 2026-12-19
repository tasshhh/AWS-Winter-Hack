from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Generic, Protocol, TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class Provenance:
    mode: str  # "fixture" | "live"
    source: str
    freshness: str  # "simulated" | "fresh" | "fetched" | "stale"
    fetched_at: datetime | None = None
    expires_at: datetime | None = None
    warning: str | None = None  # passenger-facing, plain language
    detail: str | None = None  # technical, internal only (goes to debug diagnostics)


@dataclass(frozen=True)
class Sourced(Generic[T]):
    value: T
    provenance: Provenance


@dataclass(frozen=True)
class HaltInfo:
    """One passenger halt of a run. `arr`/`dep` are actual when provenance is "observed",
    provider-predicted when "predicted", otherwise None."""
    code: str
    name: str
    sched_arr: Optional[datetime]
    sched_dep: Optional[datetime]
    arr: Optional[datetime]
    dep: Optional[datetime]
    provenance: Optional[str]
    departed: bool = False


@dataclass(frozen=True)
class RunStatus:
    train_number: str
    origin_date: date
    last_station_code: str
    last_reported_at: datetime
    delay_min: float
    as_of: datetime
    halts: tuple[HaltInfo, ...] = ()
    run_state: Optional[str] = None  # provider's own state: "running" | "completed" | ...
    position_station_code: Optional[str] = None  # provider's live position (may be a non-halt)
    position_delay_min: Optional[float] = None
    # Arrival and departure delays at the last observed halt are kept separate. The training
    # pipeline's current_delay_min is arrival-based, so ML features must use arrival_delay_min;
    # delay_min (latest observed event) is only for the carry-forward baseline.
    arrival_delay_min: Optional[float] = None
    departure_delay_min: Optional[float] = None
    delay_basis: Optional[str] = None  # "departure" | "arrival"


@dataclass(frozen=True)
class ReplayHint:
    """Fixture mode only: simulated time elapsed since the tracking session began."""
    elapsed_min: int = 0
    anchor_index: int = 0


@dataclass(frozen=True)
class WeatherPoint:
    station_code: str
    sky: str | None
    temperature_c: float | None
    visibility_m: float | None = None  # never fabricated; None when unavailable


class RailProvider(Protocol):
    async def get_run_status(
        self, train_number: str, origin_date: date, replay: ReplayHint | None = None
    ) -> Sourced[RunStatus]: ...


class WeatherProvider(Protocol):
    async def get_weather(self, station_codes: list[str]) -> Sourced[list[WeatherPoint]]: ...
