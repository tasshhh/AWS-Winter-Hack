"""Hard caps on the calls the app itself may spend (offline; no network)."""
import asyncio
import tempfile
from datetime import datetime

import httpx
import pytest

from app.cache import CachedFetcher, MemoryCache
from app.config import Settings
from app.deps import build_services
from app.errors import QuotaExhausted
from app.providers.railradar import RailRadarProvider
from app.providers.railradar_parser import parse_live_status
from app.quota import CappedQuota, MemoryQuotaStore, QuotaTracker
from app.timeutil import IST

NOW = datetime(2026, 12, 19, 18, 0, tzinfo=IST)


def tracker(limit=500):
    return QuotaTracker(limit, 0, "demo", None, lambda: NOW, store=MemoryQuotaStore())


def test_cap_stops_the_request_and_is_not_counted_when_refused():
    q = tracker()
    capped = CappedQuota(q, 2, lambda: NOW)
    capped.reserve()
    capped.reserve()
    with pytest.raises(QuotaExhausted):
        capped.reserve()
    # the refused third request did not leave a reservation behind in the provider counter
    assert q.store.get_used(q._prepare()) == 2
    assert capped.status()["app_calls_used"] == 2 and capped.status()["app_calls_remaining"] == 0


def test_provider_quota_still_applies_inside_the_cap():
    q = tracker(limit=1)
    capped = CappedQuota(q, 50, lambda: NOW)
    capped.reserve()
    with pytest.raises(QuotaExhausted):
        capped.reserve()
    assert capped.status()["app_calls_used"] == 1  # the cap counter was not charged for a refused call


def test_release_gives_both_counters_back():
    q = tracker()
    capped = CappedQuota(q, 1, lambda: NOW)
    token = capped.reserve()
    capped.release(token)
    capped.reserve()  # the cap was returned, so one more call fits


def test_requests_stop_at_the_cap_through_the_real_provider():
    hits = []

    def handler(request):
        hits.append(str(request.url))
        return httpx.Response(500)  # an error still counts as a call, which is the safest assumption

    capped = CappedQuota(tracker(), 3, lambda: NOW)
    prov = RailRadarProvider("k", CachedFetcher(MemoryCache(), lambda: NOW), capped, 300, parser=parse_live_status,
                             transport=httpx.MockTransport(handler))
    from datetime import date
    for n in ("12004", "12003", "12398", "12420", "12419"):
        try:
            asyncio.run(prov.get_run_status(n, date(2026, 12, 19)))
        except Exception:
            pass
    assert len(hits) == 3  # calls 4 and 5 were refused locally, never sent


def test_settings_wire_the_caps(monkeypatch):
    monkeypatch.setenv("FOG_APP_RAIL_CALL_CAP", "50")
    monkeypatch.setenv("FOG_APP_WEATHER_CALL_CAP", "15")
    s = Settings.from_env(env_file=__import__("pathlib").Path("/nonexistent"))
    assert (s.app_rail_call_cap, s.app_weather_call_cap) == (50, 15)
    svc = build_services(Settings(data_mode="live_baseline", app_rail_call_cap=50, app_weather_call_cap=15,
                                  openweather_api_key="x", railradar_api_key="x",
                                  cache_dir=tempfile.mkdtemp(prefix="fog-test-")))
    assert isinstance(svc.quota, CappedQuota) and svc.quota.cap == 50
    assert svc.quota.status()["app_calls_remaining"] == 50
    assert isinstance(svc.weather.quota, CappedQuota) and svc.weather.quota.cap == 15
    uncapped = build_services(Settings(data_mode="live_baseline", cache_dir=tempfile.mkdtemp(prefix="fog-test-")))
    assert not isinstance(uncapped.quota, CappedQuota)