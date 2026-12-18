"""Deterministic synthetic provider for development and demos. No network, no quota.

Mirrors the frontend demo replay (frontend/src/services/journey.js) so the existing mock UI
and the backend agree. Everything returned here is labelled mode="fixture".
"""
from __future__ import annotations

from datetime import date

from ..errors import AppError
from ..registry import DEMO_FORECAST, Registry, Train
from ..timeutil import ist_datetime
from .base import HaltInfo, Provenance, ReplayHint, RunStatus, Sourced, WeatherPoint

FIXTURE = Provenance(mode="fixture", source="fixture_replay", freshness="simulated")


def observed_minutes(train: Train) -> list[int]:
    d = train.fixture_delay_min
    return [s.sched_min + d + (0 if (i < 2 or not d) else 5 * i) for i, s in enumerate(train.stops)]


class FixtureRailProvider:
    def __init__(self, registry: Registry):
        self.registry = registry

    async def get_run_status(self, train_number, origin_date: date, replay: ReplayHint | None = None):
        train = self.registry.get(train_number)
        if train is None:
            raise AppError("Train not found in the supported set.", code="unsupported_train", status_code=404)
        obs = observed_minutes(train)
        last = 0
        minute = obs[0]
        if replay is not None:
            last = max(0, min(replay.anchor_index, len(obs) - 1))
            minute = obs[last] + max(0, replay.elapsed_min)
            while last < len(obs) - 1 and minute >= obs[last + 1]:
                last += 1
        stop = train.stops[last]
        halts = tuple(
            HaltInfo(
                code=s.code, name=s.name,
                sched_arr=ist_datetime(origin_date, s.sched_min), sched_dep=None,
                arr=ist_datetime(origin_date, obs[i]), dep=None,
                provenance="observed", departed=i < last,
            )
            for i, s in enumerate(train.stops[: last + 1])
        )
        delay = float(obs[last] - stop.sched_min)
        status = RunStatus(
            train_number=train_number,
            origin_date=origin_date,
            last_station_code=stop.code,
            last_reported_at=ist_datetime(origin_date, obs[last]),
            delay_min=delay,
            as_of=ist_datetime(origin_date, minute),
            halts=halts,
            arrival_delay_min=delay,
            delay_basis="arrival",
        )
        return Sourced(status, FIXTURE)


class FixtureWeatherProvider:
    async def get_weather(self, station_codes: list[str]):
        points = [
            WeatherPoint(c, DEMO_FORECAST[c][0], float(DEMO_FORECAST[c][1]))
            for c in station_codes
            if c in DEMO_FORECAST
        ]
        return Sourced(points, Provenance(mode="fixture", source="demo_forecast", freshness="simulated"))


class UnavailableWeatherProvider:
    """Used in live modes until a verified weather integration exists."""

    async def get_weather(self, station_codes: list[str]):
        return Sourced(
            [],
            Provenance(
                mode="live",
                source="none",
                freshness="fetched",
                warning="Weather information is not available right now.",
                detail="Live weather integration is not enabled.",
            ),
        )
