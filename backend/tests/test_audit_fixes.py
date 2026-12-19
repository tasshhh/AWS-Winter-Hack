"""Regression tests for the audit fixes (offline: mocked transports and fakes, no network)."""
import asyncio
import copy
import io
import json
import logging
import tempfile
from datetime import date, datetime, timedelta
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app.cache import CachedFetcher, MemoryCache
from app.config import Settings
from app.deps import build_services
from app.errors import RunNotAvailable
from app.main import create_app
from app.providers.base import Provenance, Sourced
from app.providers.openweather import OpenWeatherProvider, load_station_coords
from app.providers.railradar import RailRadarProvider
from app.providers.railradar_parser import parse_live_status
from app.quota import CappedQuota, MemoryQuotaStore, QuotaTracker
from app.registry import Registry
from app.risk import Notified, should_alert
from app.timeutil import IST

FIX = Path(__file__).parent / "fixtures"
NOW = datetime(2026, 12, 19, 18, 0, tzinfo=IST)


def load(name):
    return json.loads((FIX / name).read_text("utf-8"))


def live_client(rail=None, weather=None, now=NOW, **kw):
    settings = Settings(data_mode="live_baseline", cache_dir=tempfile.mkdtemp(prefix="fog-test-"), **kw)
    services = build_services(settings, rail=rail, weather=weather, registry=Registry.from_files(), clock=lambda: now)
    return TestClient(create_app(services), raise_server_exceptions=False), services


# ---- F-01: the weather key never reaches the logs
def test_weather_key_is_not_written_to_the_logs():
    import app  # noqa: F401  (importing the package silences httpx request logging)

    buf = io.StringIO()
    handler = logging.StreamHandler(buf)
    root = logging.getLogger()
    old = root.level
    root.addHandler(handler)
    root.setLevel(logging.INFO)  # what AWS Lambda does
    try:
        quota = QuotaTracker(100, 0, "demo", None, lambda: NOW, reset_day=1, scope="weather")
        sample = {"weather": [{"main": "Fog"}], "main": {"temp": 9.0}}
        p = OpenWeatherProvider("TOP-SECRET-KEY", CachedFetcher(MemoryCache(), lambda: NOW), quota,
                                load_station_coords(), 1800,
                                transport=httpx.MockTransport(lambda r: httpx.Response(200, json=sample)))
        asyncio.run(p.get_weather(["NDLS"]))
    finally:
        root.removeHandler(handler)
        root.setLevel(old)
    assert "TOP-SECRET-KEY" not in buf.getvalue()


# ---- F-02: the template is safe by default
def test_template_defaults_are_safe():
    text = (Path(__file__).parents[1] / "infra" / "app.yaml").read_text("utf-8")
    monitor = text.split("MonitorState:")[1].split("AllowedValues")[0]
    assert "Default: DISABLED" in monitor
    assert "AppWeatherCallCap:" in text and "Default: 200" in text.split("AppWeatherCallCap:")[1].split("ModelPath")[0]


# ---- F-03: weather asks for the next stop and the destination only
def test_weather_is_requested_for_next_stop_and_destination_only():
    asked = []

    class Weather:
        async def get_weather(self, codes):
            asked.append(list(codes))
            return Sourced([], Provenance("live", "test", "fetched"))

    raw = load("railradar_live_12420_inprogress_20261219.json")
    rail = RailRadarProvider("k", CachedFetcher(MemoryCache(), lambda: NOW), QuotaTracker(500, 0, "demo", None, lambda: NOW),
                             300, parse_live_status, transport=httpx.MockTransport(lambda r: httpx.Response(200, json=raw)))
    c, _ = live_client(rail=rail, weather=Weather(), now=datetime(2026, 12, 19, 16, 10, tzinfo=IST))
    r = c.post("/api/v1/predictions", json={"train_number": "12420", "origin_date": "2026-12-19",
                                            "boarding_station": "NDLS", "destination_station": "LKO"})
    assert r.status_code == 200, r.text
    assert asked == [["TDL", "LKO"]]


# ---- F-04: cancelled and not-started runs are stated plainly
@pytest.mark.parametrize("fixture,day,code", [
    ("railradar_live_12034_cancelled_20261219.json", date(2026, 12, 19), "cancelled"),
    ("railradar_live_12454_notstarted_20261219.json", date(2026, 12, 19), "not_started"),
])
def test_cancelled_and_not_started_are_distinct_from_an_outage(fixture, day, code):
    train = "12034" if "12034" in fixture else "12454"
    with pytest.raises(RunNotAvailable) as exc:
        parse_live_status(load(fixture), train, day)
    assert exc.value.reason == code


def test_api_says_cancelled_not_unavailable():
    raw = load("railradar_live_12034_cancelled_20261219.json")
    raw["data"]["startDate"] = "2026-12-19"
    rail = RailRadarProvider("k", CachedFetcher(MemoryCache(), lambda: NOW), QuotaTracker(500, 0, "demo", None, lambda: NOW),
                             300, parse_live_status, transport=httpx.MockTransport(lambda r: httpx.Response(200, json=raw)))
    c, _ = live_client(rail=rail)
    r = c.post("/api/v1/predictions", json={"train_number": "12034", "origin_date": "2026-12-19",
                                            "boarding_station": "NDLS", "destination_station": "CNB"})
    assert r.status_code == 409 and r.json()["error"]["code"] == "train_cancelled"
    assert "temporarily unavailable" not in r.text


# ---- F-05: date window and connecting-train restrictions protect the railway budget
def test_dates_outside_the_live_window_make_no_railway_request():
    hits = []
    rail = RailRadarProvider("k", CachedFetcher(MemoryCache(), lambda: NOW), QuotaTracker(500, 0, "demo", None, lambda: NOW),
                             300, parse_live_status,
                             transport=httpx.MockTransport(lambda r: hits.append(1) or httpx.Response(500)))
    c, _ = live_client(rail=rail)
    for d in ("2020-01-01", "2026-12-10", "2026-12-25"):
        r = c.post("/api/v1/predictions", json={"train_number": "12004", "origin_date": d,
                                                "boarding_station": "NDLS", "destination_station": "CNB"})
        assert r.json()["supported"] is False and r.json()["unsupported_reason"]["code"] == "date_out_of_range"
    assert hits == []


def test_unknown_connecting_train_is_not_looked_up_live():
    calls = []

    class Rail:
        async def get_run_status(self, n, d, replay=None):
            calls.append(n)
            raise AssertionError("must not be called for the connecting train")

    c, services = live_client(rail=Rail())
    from app.connection_estimator import estimate_departure
    dep, _, _ = asyncio.run(estimate_departure(services, "99999", "CNB", NOW + timedelta(hours=1)))
    assert calls == [] and dep.used_source == "passenger_entered"


# ---- F-06: finished runs are cached for hours, running ones for minutes
def test_finished_runs_are_cached_long():
    rail = RailRadarProvider("k", CachedFetcher(MemoryCache(), lambda: NOW), QuotaTracker(500, 0, "demo", None, lambda: NOW), 300)
    assert rail._ttl_for({"data": {"status": "completed"}}) == 6 * 3600
    assert rail._ttl_for({"data": {"status": "running"}}) == 300
    assert rail._ttl_for("garbage") == 300


# ---- F-07: rail and weather caps never share a counter
def test_rail_and_weather_caps_are_separate_counters():
    store = MemoryQuotaStore()
    rail = CappedQuota(QuotaTracker(500, 0, "demo", None, lambda: NOW, store=store, reset_day=1), 1, lambda: NOW)
    wx = CappedQuota(QuotaTracker(500, 0, "demo", None, lambda: NOW, store=store, reset_day=1, scope="weather"), 1,
                     lambda: NOW)
    rail.reserve()
    wx.reserve()  # would be refused if the two shared one counter
    with pytest.raises(Exception) as exc:
        wx.reserve()
    assert "weather call cap" in str(exc.value)


# ---- F-08: timeouts fit inside the lock and the Lambda timeout
def test_timeouts_fit_inside_the_lock_and_lambda_timeout():
    rail = RailRadarProvider("k", CachedFetcher(MemoryCache()), QuotaTracker(500, 0, "demo"), 300)
    fetcher = CachedFetcher(MemoryCache())
    assert 2 * rail.timeout_s <= fetcher.lock_ttl_s < 29
    assert Settings().idempotency_wait_s + fetcher.wait_s < 40 and fetcher.wait_s < 29


# ---- F-09: a personal commitment with no reported arrival is not "assessed"
def test_personal_commitment_without_arrival_is_not_reported_as_assessed():
    from app.monitoring import monitoring_state
    from app.schemas import CommitmentOut, PredictionResponse

    class Fake:
        supported = True
        journey_status = "completed"
        commitment = type("C", (), {"type": "personal", "available": False, "risk_level": "unknown"})()
        current = None

    out = monitoring_state(Fake(), Settings(), NOW)
    assert (out.state, out.reason) == ("final", "journey_completed")


# ---- F-12: no toast for routine on-time progress; history keeps the simulated label
def test_normal_to_feasible_does_not_alert_but_elevated_to_settled_does():
    assert should_alert(Notified("normal", None), Notified("feasible", None)) is False
    assert should_alert(Notified("critical", 40), Notified("feasible", None)) is True
    assert should_alert(Notified("normal", None), Notified("warning", None)) is True


def test_alert_history_keeps_the_demo_label():
    from app.service import _kind

    assert _kind({"probability_percent": 43, "probability_kind": "demo_simulated"}) == "demo_simulated"
    assert _kind({"probability_percent": 13, "probability_kind": "h6_empirical_fixed_deadline"}) == "h6_empirical_fixed_deadline"
    assert _kind({"probability_percent": 43}) is None
    assert _kind({"probability_percent": 43, "probability_kind": "unexpected"}) is None
    assert _kind({"probability_percent": None, "probability_kind": "demo_simulated"}) is None
