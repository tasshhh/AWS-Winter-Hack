"""Adapter for the existing frontend (V1.3) trip payload.

Frontend payload: {id, date, from, to, start, commitment}, where `from`/`to` are indices into the
frontend's mock stop list and `start` is epoch milliseconds. Internally everything uses station
codes; once the frontend sends codes this adapter can be dropped. The mock stop order matches
the backend registry (both derive from frontend/src/mock/trains.js).
"""
from __future__ import annotations

import datetime as dt
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..registry import Registry
from ..schemas import CommitmentIn, PredictionRequest
from ..timeutil import IST


class FrontendCommitment(BaseModel):
    model_config = ConfigDict(extra="ignore")
    type: Literal["none", "personal", "connection"]
    date: Optional[dt.date] = None
    time: Optional[dt.time] = None
    buffer: Optional[int] = None
    priority: Optional[int] = None
    train: Optional[str] = None
    station: Optional[str] = None


class FrontendTrip(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str
    date: dt.date  # the passenger's boarding date
    from_: int = Field(alias="from", ge=0)
    to: int = Field(ge=0)
    start: float
    commitment: FrontendCommitment = FrontendCommitment(type="none")

    @model_validator(mode="after")
    def _order(self):
        if self.to <= self.from_:
            raise ValueError("`to` must come after `from` in the stop list.")
        return self


def to_prediction_request(trip: FrontendTrip, registry: Registry) -> PredictionRequest:
    train = registry.get(trip.id)
    # Indices are positions in the frontend mock's stop list. They are only meaningful for a train whose
    # stops ARE that list; a live timetable has different stops (e.g. index 3 of 12004 is CNB in the mock
    # but TDL in the live timetable), so anything else must never resolve.
    if (train is None or train.schedule_source != "frontend_demo_mock"
            or trip.from_ >= len(train.stops) or trip.to >= len(train.stops)):
        # Defer to the normal "unsupported" path by passing codes that will not resolve.
        boarding = destination = "UNKNOWN"
    else:
        boarding, destination = train.stops[trip.from_].code, train.stops[trip.to].code
    c = trip.commitment
    commitment = CommitmentIn(
        type=c.type, date=c.date, time=c.time, buffer_minutes=c.buffer, priority=c.priority,
        connecting_train=c.train, connecting_station=c.station,
    ) if c.type != "none" else CommitmentIn(type="none")
    return PredictionRequest(
        train_number=trip.id,
        boarding_date=trip.date,
        boarding_station=boarding,
        destination_station=destination,
        commitment=commitment,
        session_id=f"fe-{int(trip.start)}-{trip.id}-{trip.date.isoformat()}-{trip.from_}-{trip.to}",
        tracking_started_at=dt.datetime.fromtimestamp(trip.start / 1000, tz=IST),
    )
