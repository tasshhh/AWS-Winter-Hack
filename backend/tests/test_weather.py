"""OpenWeather provider (offline: mocked transport, no network, no API key use)."""
import asyncio
import tempfile
from datetime import datetime, timedelta

import httpx
import pytest

from app.cache import CachedFetcher, MemoryCache
from app.config import Settings
from app.deps import build_services
from app.errors import ProviderRateLimited, ProviderUnavailable, QuotaExhausted
from app.providers.openweather import OpenWeatherProvider, load_station_coords, parse_current
from app.quota import QuotaTracker
from app.registry import Registry
from app.timeutil import IST

NOW = datetime(2026, 12, 18, 12, 0, tzinfo=IST)
SECRET = "sk-secret-weather-key-123"
SAMPLE = {"weather": [{"main": "Fog", "description": "fog"}], "main": {"temp": 9.4}, "visibility": 200, "name": "x"}


def provider(handler, cap=100, clock=None, ttl=1800, coords=None, key=SECRET):
    clock = clock or (lambda: NOW)
    quota = QuotaTracker(cap, 0, "demo", None, clock, reset_day=1, scope="weather")
    return OpenWeatherProvider(key, CachedFetcher(MemoryCache(), clock), quota,
                               coords if coords is not None else load_station_coords(), ttl,
                               transport=httpx.MockTransport(handler)), quota


def ok_handler(hits):
    def handler(request):
        hits.append(str(request.url))
        return httpx.Response(200, json=SAMPLE)
    return handler


def test_station_coordinates_cover_the_whole_live_inventory():
    coords, reg = load_station_coords(), Registry.from_files()
    codes = {s.code for t in reg.trains() for s in t.stops}
    assert codes and codes <= set(coords)


def test_parse_current_maps_the_verified_fields_and_never_invents_missing_ones():
    p = parse_current(SAMPLE, "CNB")
    assert (p.sky, p.temperature_c, p.visibility_m) == ("Fog", 9.4, 200.0)
    no_vis = parse_current({"weather": [{"main": "Haze"}], "main": {"temp": 12}}, "CNB")
    assert no_vis.visibility_m is None
    with pytest.raises(ProviderUnavailable):
        parse_current({"unexpected": 1}, "CNB")


def test_weather_is_fetched_once_per_station_and_shared_through_the_cache():
    hits = []
    p, quota = provider(ok_handler(hits))

    async def go():
        a = await p.get_weather(["CNB", "GZB"])
        b = await p.get_weather(["CNB", "GZB"])  # another passenger
        return a, b

    a, b = asyncio.run(go())
    assert len(hits) == 2 and {x.station_code for x in b.value} == {"CNB", "GZB"}
    assert quota.status()["used"] == 2 and a.provenance.mode == "live" and a.provenance.warning is None


def test_unknown_stations_get_no_point_and_cost_nothing():
    hits = []
    p, quota = provider(ok_handler(hits))
    r = asyncio.run(p.get_weather(["ZZZZ"]))
    assert r.value == [] and hits == [] and quota.status()["used"] == 0
    assert r.provenance.warning and "coordinates" in r.provenance.detail


def test_partial_failure_returns_the_stations_that_worked_with_a_plain_warning():
    def handler(request):
        if "lat=26.45" in str(request.url):  # CNB
            return httpx.Response(500)
        return httpx.Response(200, json=SAMPLE)

    p, _ = provider(handler)
    r = asyncio.run(p.get_weather(["CNB", "GZB"]))
    assert [x.station_code for x in r.value] == ["GZB"]
    assert r.provenance.warning == "Weather information is incomplete or may be out of date."
    assert "CNB" in r.provenance.detail  # technical detail kept internal
    assert "http" not in r.provenance.warning.lower()


def test_total_failure_raises_a_generic_unavailable_error():
    p, _ = provider(lambda r: httpx.Response(500))
    with pytest.raises(ProviderUnavailable):
        asyncio.run(p.get_weather(["CNB", "GZB"]))


def test_the_api_key_never_appears_in_errors():
    def unreachable(request):
        raise httpx.ConnectError(f"cannot reach {request.url}")

    for handler in (unreachable, lambda r: httpx.Response(401), lambda r: httpx.Response(200, content=b"not json")):
        p, _ = provider(handler)
        with pytest.raises(ProviderUnavailable) as exc:
            asyncio.run(p.get_weather(["CNB"]))
        assert SECRET not in str(exc.value) and SECRET not in repr(exc.value.__cause__)
        assert exc.value.__suppress_context__ or exc.value.__cause__ is None


def test_own_monthly_cap_is_enforced_before_any_request_and_is_separate_from_railway_quota():
    hits = []
    p, quota = provider(ok_handler(hits), cap=1)
    asyncio.run(p.get_weather(["CNB"]))
    with pytest.raises(Exception):
        asyncio.run(p.get_weather(["GZB"]))  # cap reached: refused locally
    assert len(hits) == 1 and quota.status()["used"] == 1
    rail = QuotaTracker(500, 150, "development", None, lambda: NOW)
    assert rail.status()["used"] == 0  # untouched


def test_provider_429_is_a_rate_limit_not_a_local_quota_refusal_and_cools_down():
    hits = []

    def handler(request):
        hits.append(1)
        return httpx.Response(429, headers={"Retry-After": "30"})

    p, _ = provider(handler)
    with pytest.raises(ProviderUnavailable):
        asyncio.run(p.get_weather(["CNB"]))
    with pytest.raises(ProviderUnavailable):
        asyncio.run(p.get_weather(["CNB"]))
    assert len(hits) == 1  # the shared failure cooldown stops a second request


def test_cache_expiry_refetches_and_stale_data_is_labelled_when_the_provider_fails():
    clock = {"v": NOW}
    state = {"fail": False}
    hits = []

    def handler(request):
        hits.append(1)
        return httpx.Response(500) if state["fail"] else httpx.Response(200, json=SAMPLE)

    p, _ = provider(handler, clock=lambda: clock["v"], ttl=60)
    asyncio.run(p.get_weather(["CNB"]))
    clock["v"] = NOW + timedelta(minutes=5)
    state["fail"] = True
    r = asyncio.run(p.get_weather(["CNB"]))
    assert r.provenance.freshness == "stale" and r.value[0].temperature_c == 9.4
    assert r.provenance.warning and "out of date" in r.provenance.warning


def test_live_mode_without_a_key_keeps_the_unavailable_provider_and_fixture_mode_is_unchanged():
    from app.providers.fixture import FixtureWeatherProvider, UnavailableWeatherProvider

    kw = dict(cache_dir=tempfile.mkdtemp(prefix="fog-test-"))
    live = build_services(Settings(data_mode="live_baseline", **kw), registry=Registry.from_files(), clock=lambda: NOW)
    assert isinstance(live.weather, UnavailableWeatherProvider)
    fixture = build_services(Settings(data_mode="fixture", openweather_api_key=SECRET, **kw), clock=lambda: NOW)
    assert isinstance(fixture.weather, FixtureWeatherProvider)  # fixture mode never uses the real provider
    keyed = build_services(Settings(data_mode="live_baseline", openweather_api_key=SECRET, **kw),
                           registry=Registry.from_files(), clock=lambda: NOW)
    assert isinstance(keyed.weather, OpenWeatherProvider)


def test_weather_appears_in_a_live_prediction_without_technical_wording():
    from fastapi.testclient import TestClient

    from app.main import create_app
    from app.providers.base import Provenance, RunStatus, Sourced

    class Rail:
        async def get_run_status(self, n, d, replay=None):
            s = RunStatus(n, d, "GZB", NOW - timedelta(minutes=80), 10.0, NOW - timedelta(minutes=2),
                          arrival_delay_min=10.0, departure_delay_min=10.0, delay_basis="arrival")
            return Sourced(s, Provenance("live", "test", "fetched", NOW, NOW))

    p, _ = provider(ok_handler([]))
    services = build_services(Settings(data_mode="live_baseline", cache_dir=tempfile.mkdtemp(prefix="fog-test-")),
                              rail=Rail(), weather=p, registry=Registry.from_files(), clock=lambda: NOW)
    r = TestClient(create_app(services)).post("/api/v1/predictions", json={
        "train_number": "12004", "origin_date": "2026-12-18", "boarding_station": "NDLS",
        "destination_station": "CNB"}).json()
    pts = r["weather"]["points"]
    assert pts and {p["sky"] for p in pts} == {"Fog"} and r["weather"]["source"]["source"] == "openweather"
    assert not any("eather" in w for w in r["warnings"])


def test_real_recorded_openweather_response_parses():
    import json
    from pathlib import Path
    from app.providers.openweather import parse_current
    raw = json.loads((Path(__file__).parent / "fixtures" / "openweather_current_NDLS_20261219.json").read_text("utf-8"))
    p = parse_current(raw, "NDLS")
    assert (p.sky, p.temperature_c, p.visibility_m) == ("Haze", 21.99, 2800.0)
