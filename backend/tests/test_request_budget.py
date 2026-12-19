"""End-to-end request budget: slow or failing providers must never push a request past the Lambda timeout, and an
optional step (weather, the connecting train) must never destroy an otherwise valid railway prediction.
Offline: mocked providers with REAL (short) delays, no network. Budgets are scaled down so the suite stays fast."""
import asyncio
import json
import tempfile
import time
from datetime import date, datetime
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app import budget
from app.cache import CachedFetcher, MemoryCache
from app.config import Settings
from app.deps import build_services
from app.errors import ProviderUnavailable
from app.main import create_app
from app.providers.base import Provenance, Sourced
from app.providers.railradar import RailRadarProvider
from app.providers.railradar_parser import parse_live_status
from app.quota import QuotaTracker
from app.registry import Registry
from app.timeutil import IST

FIX = Path(__file__).parent / "fixtures"
RAW_DONE = json.loads((FIX / "railradar_live_12004_20261218.json").read_text("utf-8"))
RAW_RUN = json.loads((FIX / "railradar_live_12003_inprogress_20261218.json").read_text("utf-8"))
NOW = datetime(2026, 12, 18, 21, 0, tzinfo=IST)
D = date(2026, 12, 18)
BODY = {"train_number": "12004", "origin_date": "2026-12-18", "boarding_station": "NDLS", "destination_station": "CNB"}
CONN = {"type": "connection", "date": "2026-12-18", "time": "20:17", "buffer_minutes": 10,
        "connecting_train": "12003", "connecting_station": "ALJN"}


class SlowRail:
    """Answers from the two recordings after a per-train delay (seconds)."""

    def __init__(self, delays=None, error=None):
        self.delays, self.error, self.calls = delays or {}, error, []

    async def get_run_status(self, n, d, replay=None):
        self.calls.append(n)
        await asyncio.sleep(self.delays.get(n, 0))
        if self.error:
            raise self.error
        raw = RAW_DONE if n == "12004" else RAW_RUN
        return Sourced(parse_live_status(raw, n, d), Provenance("live", "test", "fetched", NOW, NOW))


class SlowWeather:
    def __init__(self, delay=0.0, boom=None):
        self.delay, self.boom = delay, boom

    async def get_weather(self, codes):
        await asyncio.sleep(self.delay)
        if self.boom:
            raise self.boom
        return Sourced([], Provenance("live", "test", "fetched"))


def make(rail, weather=None, **kw):
    settings = Settings(data_mode="live_baseline", cache_dir=tempfile.mkdtemp(prefix="fog-test-"), **kw)
    services = build_services(settings, rail=rail, weather=weather or SlowWeather(), registry=Registry.from_files(),
                              clock=lambda: NOW)
    return TestClient(create_app(services), raise_server_exceptions=False), services


FAST = dict(request_budget_s=8.0, primary_budget_s=1.0, weather_budget_s=0.4, connection_budget_s=0.4)


def timed(fn):
    t = time.monotonic()
    r = fn()
    return r, time.monotonic() - t


# ---- the budget helper itself
def test_allowance_shrinks_and_a_nested_scope_can_only_tighten():
    async def go():
        assert budget.allowance(5.0) == 5.0  # no budget active: the cap applies
        with budget.scope(10.0):
            assert 9.0 < budget.remaining() <= 10.0
            assert budget.allowance(30.0, reserve_s=1.0) <= 9.0
            with budget.scope(100.0):  # cannot extend
                assert budget.remaining() <= 10.0
            with budget.scope(2.0):
                assert budget.remaining() <= 2.0
            assert budget.remaining() > 5.0  # restored
        with budget.scope(0.5):
            assert budget.allowance(5.0, reserve_s=1.0) == 0.0  # nothing left for optional work

    asyncio.run(go())


# ---- 1. slow primary railway response
def test_slow_primary_answers_with_a_clean_json_error_inside_the_budget():
    c, _ = make(SlowRail({"12004": 30}), **FAST)
    r, took = timed(lambda: c.post("/api/v1/predictions", json=BODY))
    assert r.status_code == 503 and r.json()["error"]["code"] == "provider_timeout"  # JSON, not a gateway 503
    assert took < FAST["primary_budget_s"] + 1.5


def test_a_fast_primary_is_unaffected():
    c, _ = make(SlowRail(), **FAST)
    assert c.post("/api/v1/predictions", json=BODY).status_code == 200


# ---- 2. slow, failing or crashing weather never costs the railway prediction
@pytest.mark.parametrize("weather", [SlowWeather(delay=30), SlowWeather(boom=ProviderUnavailable("down")),
                                     SlowWeather(boom=RuntimeError("bug"))])
def test_optional_weather_failure_keeps_the_railway_prediction(weather):
    c, _ = make(SlowRail(), weather, **FAST)
    body = {**BODY, "train_number": "12003", "boarding_station": "LJN", "destination_station": "NDLS"}
    r, took = timed(lambda: c.post("/api/v1/predictions", json=body))
    j = r.json()
    assert r.status_code == 200 and j["supported"] and j["current"]["last_station"]["code"]
    assert j["weather"] is None and any("Weather information is not available" in w for w in j["warnings"])
    assert took < FAST["weather_budget_s"] + 1.5


# ---- 3. slow connecting train keeps the passenger-entered time
def test_slow_connecting_train_falls_back_to_the_entered_time():
    rail = SlowRail({"12003": 30})
    c, _ = make(rail, **FAST)
    r, took = timed(lambda: c.post("/api/v1/predictions", json={**BODY, "commitment": CONN}))
    j = r.json()
    dep = j["commitment"]["connection"]["departure"]
    assert r.status_code == 200 and j["journey_status"] == "completed"
    assert dep["live_check"] == "unavailable" and dep["used_source"] == "passenger_entered"
    assert took < FAST["connection_budget_s"] + 1.5
    assert rail.calls.count("12003") == 1  # one attempt, no hidden retry


# ---- 4. several upstream delays at once stay inside the whole-request budget
def test_all_upstream_steps_slow_still_finish_inside_the_budget():
    c, _ = make(SlowRail({"12003": 30}), SlowWeather(delay=30), **FAST)
    body = {**BODY, "commitment": CONN}
    r, took = timed(lambda: c.post("/api/v1/predictions", json=body))
    assert r.status_code == 200
    assert took < FAST["weather_budget_s"] + FAST["connection_budget_s"] + 2.0


def test_whole_request_deadline_returns_json_even_if_something_else_hangs(monkeypatch):
    import app.main as main

    async def hang(req, services):
        await asyncio.sleep(30)

    monkeypatch.setattr(main, "predict_journey", hang)
    c, _ = make(SlowRail(), **{**FAST, "request_budget_s": 0.3})
    r, took = timed(lambda: c.post("/api/v1/predictions", json=BODY))
    assert r.status_code == 503 and r.json()["error"]["code"] == "request_timeout"
    assert took < 3.5


def test_the_deployed_defaults_leave_headroom_under_the_lambda_timeout():
    s = Settings()
    assert s.request_budget_s + 2.0 < 29 - 2  # the middleware's hard stop plus response time
    assert s.primary_budget_s + s.weather_budget_s + s.connection_budget_s <= s.request_budget_s + 6


# ---- 5. duplicate tracking creation during a slow request
def test_duplicate_keyed_creates_during_a_slow_request_yield_one_session():
    rail = SlowRail({"12004": 1.0})
    c, services = make(rail, **{**FAST, "primary_budget_s": 3.0})
    key = "k" * 24

    async def go():
        transport = httpx.ASGITransport(app=c.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as ac:
            return await asyncio.gather(*[ac.post("/api/v1/tracking", json=BODY, headers={"Idempotency-Key": key})
                                          for _ in range(3)])

    rs = asyncio.run(go())
    assert all(r.status_code in (200, 409) for r in rs), [r.text for r in rs]
    sessions = {r.json()["session_id"] for r in rs if r.status_code == 200}
    assert len(sessions) == 1 and len(services.tracking._data) <= 1  # never two sessions for one key
    assert sum(1 for r in rs if r.status_code == 200 and r.json()["new_session"]) <= 1


def test_the_in_progress_wait_fits_inside_the_budget():
    import inspect
    import app.main as main

    assert "budget.remaining()" in inspect.getsource(main.create_app)


# ---- 6. cache-lock contention: simultaneous passengers share one railway request
def test_cache_lock_contention_makes_one_provider_request():
    hits = []

    async def handler(request):
        hits.append(1)
        await asyncio.sleep(0.5)
        return httpx.Response(200, json=RAW_RUN)

    prov = RailRadarProvider("k", CachedFetcher(MemoryCache(), lambda: NOW), QuotaTracker(500, 0, "demo", None, lambda: NOW),
                             300, parse_live_status, transport=httpx.MockTransport(handler))

    async def go():
        return await asyncio.gather(*[prov.get_run_status("12003", D) for _ in range(6)])

    out = asyncio.run(go())
    assert len(hits) == 1 and all(o.value.last_station_code == "ALJN" for o in out)


# ---- 7. provider timeouts and retry behaviour
def test_connect_timeouts_retry_once_and_give_the_reservation_back():
    hits = []

    def handler(request):
        hits.append(1)
        raise httpx.ConnectTimeout("slow")

    q = QuotaTracker(500, 0, "demo", None, lambda: NOW)
    prov = RailRadarProvider("k", CachedFetcher(MemoryCache(), lambda: NOW), q, 300, parse_live_status,
                             transport=httpx.MockTransport(handler))
    with pytest.raises(ProviderUnavailable):
        asyncio.run(prov.get_run_status("12003", D))
    assert len(hits) == 2  # one bounded retry
    assert q.status()["used"] == 0  # never reached the provider, so nothing was counted
    assert 2 * prov.timeout_s <= CachedFetcher(MemoryCache()).lock_ttl_s < 29


def test_dynamodb_client_has_short_timeouts():
    import inspect
    from app.storage import dynamo

    src = inspect.getsource(dynamo.get_table)
    assert "connect_timeout" in src and "read_timeout" in src
