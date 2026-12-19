from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

from .cache import CachedFetcher, MemoryCache
from .config import Settings
from .connections import ConnectionSchedule, RegistryConnectionSchedule
from .engine import BaselineEngine, PredictionEngine, TrainedModelEngine
from .providers.base import RailProvider, WeatherProvider
from .providers.fixture import FixtureRailProvider, FixtureWeatherProvider, UnavailableWeatherProvider
from .providers.openweather import OpenWeatherProvider
from .providers.railradar import RailRadarProvider
from .providers.railradar_parser import parse_live_status
from .quota import CappedQuota, QuotaTracker
from .registry import Registry
from .risk import AlertStore
from .timeutil import now_ist
from .tracking import TrackingStore


@dataclass
class Services:
    settings: Settings
    registry: Registry
    rail: RailProvider
    weather: WeatherProvider
    connections: ConnectionSchedule
    alerts: AlertStore
    quota: QuotaTracker
    fetcher: CachedFetcher
    clock: Callable[[], datetime]
    tracking: TrackingStore
    _engine: PredictionEngine | None = None

    def select_engine(self) -> PredictionEngine:
        if self._engine is None:
            if self.settings.data_mode == "live_ml":
                self._engine = TrainedModelEngine(self.settings.model_path)
            else:
                self._engine = BaselineEngine()
        return self._engine

    def model_available(self) -> bool:
        if self.settings.data_mode != "live_ml":
            return False
        engine = self.select_engine()
        checker = getattr(engine, "is_available", None)
        return bool(checker()) if callable(checker) else engine.method == "trained_model"


def build_services(
    settings: Settings,
    *,
    registry: Registry | None = None,
    rail: RailProvider | None = None,
    weather: WeatherProvider | None = None,
    engine: PredictionEngine | None = None,
    clock: Callable[[], datetime] = now_ist,
    table=None,
) -> Services:
    registry = registry or (Registry() if settings.data_mode == "fixture" else Registry.from_files())
    cache_dir = Path(settings.cache_dir)
    if not cache_dir.is_absolute():
        cache_dir = Path(__file__).resolve().parents[1] / cache_dir
    seed = dict(reset_day=settings.quota_reset_day, seed_used=settings.quota_seed_used,
                seed_period=settings.quota_seed_period)
    if settings.storage == "dynamodb":
        from .storage.dynamo import (
            DynamoAlertStore, DynamoCacheBackend, DynamoLock, DynamoQuotaStore, DynamoTrackingStore, get_table,
        )

        table = table or get_table(settings.dynamodb_table, settings.aws_region)
        fetcher = CachedFetcher(DynamoCacheBackend(table), clock, DynamoLock(table, clock))
        quota = QuotaTracker(
            settings.monthly_quota, settings.quota_reserve, settings.quota_mode, None, clock,
            store=DynamoQuotaStore(table), **seed,
        )
        alerts = DynamoAlertStore(table, margin_step_min=settings.alert_margin_step_min)
        tracking = DynamoTrackingStore(table, clock)
    else:
        fetcher = CachedFetcher(MemoryCache(), clock)
        quota = QuotaTracker(
            settings.monthly_quota, settings.quota_reserve, settings.quota_mode, cache_dir / "quota.json", clock, **seed,
        )
        alerts = AlertStore(margin_step_min=settings.alert_margin_step_min)
        tracking = TrackingStore(clock)
    fixture = settings.data_mode == "fixture"
    rail_quota = CappedQuota(quota, settings.app_rail_call_cap, clock) if settings.app_rail_call_cap > 0 else quota
    if rail is None:
        rail = (
            FixtureRailProvider(registry)
            if fixture
            else RailRadarProvider(
                settings.railradar_api_key, fetcher, rail_quota, settings.status_ttl_s, parser=parse_live_status
            )
        )
    if weather is None:
        if fixture or not settings.openweather_api_key:
            weather = FixtureWeatherProvider() if fixture else UnavailableWeatherProvider()
        else:
            weather_quota = QuotaTracker(
                settings.weather_monthly_cap, 0, "demo", None if settings.storage == "dynamodb" else cache_dir / "weather_quota.json",
                clock, store=quota.store if settings.storage == "dynamodb" else None,
                reset_day=1, scope="weather")
            if settings.app_weather_call_cap > 0:
                weather_quota = CappedQuota(weather_quota, settings.app_weather_call_cap, clock)
            weather = OpenWeatherProvider(settings.openweather_api_key, fetcher, weather_quota, ttl_s=settings.weather_ttl_s)
    return Services(
        settings, registry, rail, weather, RegistryConnectionSchedule(registry),
        alerts, rail_quota, fetcher, clock, tracking, _engine=engine,
    )
