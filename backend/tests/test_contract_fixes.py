"""Regression tests for the frontend-audit contract fixes: StopOut offsets, unsupported vs unavailable,
passenger-safe messages, fixture-only probabilities, alert history on unknown, tracking creation failure,
and the server-side stopping rule."""
import dataclasses
import tempfile
from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.deps import build_services
from app.errors import QuotaExhausted
from app.main import create_app
from app.providers.base import HaltInfo, Provenance, RunStatus, Sourced
from app.registry import Registry
from app.timeutil import IST

D = datetime(2026, 12, 18, tzinfo=IST).date()
NOW = datetime(2026, 12, 18, 12, 0, tzinfo=IST)
BASE = {"train_number": "12004", "origin_date": "2026-12-18", "boarding_station": "NDLS",
        "destination_station": "CNB"}
TECHNICAL = ("quota", "budget", "provider", "cache", "stale cache", "RuntimeError", "http ", "exception", "lock",
             "dynamodb", "retry-after")


def at(h, m=0):
    return datetime(2026, 12, 18, h, m, tzinfo=IST)


class Rail:
    def __init__(self, status=None, error=None, provenance=None):
        self.status, self.error, self.provenance = status, error, provenance
        self.calls = 0

    async def get_run_status(self, n, d, replay=None):
        self.calls += 1
        if self.error:
            raise self.error
        return Sourced(self.status, self.provenance or Provenance("live", "test", "fetched", NOW, NOW))


def status(last="GZB", delay=40.0, as_of=None, halts=()):
    return RunStatus("12004", D, last, at(10, 42), delay, as_of or NOW - timedelta(minutes=2), halts=tuple(halts),
                     arrival_delay_min=delay, departure_delay_min=delay, delay_basis="arrival")


def client(rail=None, mode="live_baseline", registry=None, now=NOW, **kw):
    settings = Settings(data_mode=mode, cache_dir=tempfile.mkdtemp(prefix="fog-test-"), **kw)
    services = build_services(settings, rail=rail, registry=registry or Registry(), clock=lambda: now)
    return TestClient(create_app(services), raise_server_exceptions=False), services


# ---- 1. StopOut offsets -----------------------------------------------------------------------------------
def test_stop_out_includes_departure_time_and_boarding_day_offset():
    c, _ = client(mode="fixture")
    stops = c.get("/api/v1/trains/12004").json()["stops"]
    assert all("scheduled_departure_ist" in s and "boarding_day_offset" in s for s in stops)
    assert stops[-1]["scheduled_departure_ist"] is None  # a terminus has no departure (demo stops have none at all)
    listed = c.get("/api/v1/trains?include_stops=true").json()["stops"]["12004"]
    assert listed == stops
    c2, _ = client(mode="live_baseline", registry=Registry.from_files())
    live = c2.get("/api/v1/trains/12004").json()["stops"]
    assert any(s["scheduled_departure_ist"] for s in live) and live[-1]["scheduled_departure_ist"] is None


def test_overnight_boarding_offset_is_exposed():
    c, _ = client(mode="fixture")
    overnight = [s for t in c.get("/api/v1/trains").json()["trains"]
                 for s in c.get(f"/api/v1/trains/{t['number']}").json()["stops"] if s["boarding_day_offset"] >= 1]
    assert overnight  # the demo set includes an overnight run (12230)


# ---- 2. unsupported journey vs supported journey with an unavailable prediction ------------------------------
def uncovered_registry():
    reg = Registry()
    t = reg.get("12004")
    stops = tuple(dataclasses.replace(s, coverage="none") if s.code == "CNB" else s for s in t.stops)
    reg._trains["12004"] = dataclasses.replace(t, stops=stops)
    return reg


def test_destination_without_coverage_is_unsupported_and_costs_no_provider_request():
    rail = Rail(status())
    c, _ = client(rail, registry=uncovered_registry())
    r = c.post("/api/v1/predictions", json=BASE).json()
    assert r["supported"] is False and r["unsupported_reason"]["code"] == "destination_not_covered"
    assert r["destination"] is None and r["predictions"] == [] and rail.calls == 0


def test_supported_journey_with_no_arrival_available_says_unavailable_not_unsupported():
    c, _ = client(Rail(status(last="GZB", as_of=NOW - timedelta(minutes=1))))
    r = c.post("/api/v1/predictions", json=BASE).json()
    assert r["supported"] is True and r["destination"]["prediction_status"] == "available"
    done = status(last="CNB", halts=[HaltInfo("CNB", "CNB", at(13, 0), None, at(13, 5), None, "observed", False)])
    r = client(Rail(done), now=at(13, 10))[0].post("/api/v1/predictions", json=BASE).json()
    assert r["supported"] is True and r["destination"]["prediction_status"] == "completed"
    done_no_arrival = status(last="CNB", halts=[])
    r = client(Rail(done_no_arrival), now=at(13, 10))[0].post("/api/v1/predictions", json=BASE).json()
    assert r["supported"] is True and r["destination"]["prediction_status"] == "unavailable"
    assert r["unsupported_reason"] is None


# ---- 3. passenger messages never carry technical detail --------------------------------------------------
def assert_passenger_safe(text):
    low = text.lower()
    assert not any(t.lower() in low for t in TECHNICAL), text


def test_stale_cache_warning_is_plain_language_and_detail_goes_to_diagnostics():
    from app.cache import CacheRecord, CachedFetcher, MemoryCache
    import asyncio

    clock = {"v": NOW}
    f = CachedFetcher(MemoryCache(), lambda: clock["v"])

    async def ok():
        return "old"

    async def boom():
        raise RuntimeError("secret internals: lock quota budget")

    async def go():
        await f.get("k", 60, ok, source="t")
        clock["v"] = NOW + timedelta(minutes=5)
        return await f.get("k", 60, boom, source="t")

    r = asyncio.run(go())
    assert r.freshness == "stale"
    assert_passenger_safe(r.warning)
    assert "RuntimeError" in r.detail

    prov = Provenance("live", "railradar", "stale", NOW, NOW, r.warning, r.detail)
    c, _ = client(Rail(status(), provenance=prov))
    resp = c.post("/api/v1/predictions", json=BASE).json()
    assert resp["stale"] is True
    for w in resp["warnings"]:
        assert_passenger_safe(w)
    assert any("RuntimeError" in d for d in resp["debug"]["diagnostics"])
    assert_passenger_safe(resp["railway_source"]["warning"])


def test_provider_errors_and_quota_details_never_reach_the_passenger():
    for exc in (QuotaExhausted("Railway API request budget reached (reserve held back for the demo)."),
                __import__("app.errors", fromlist=["x"]).ProviderUnavailable("Provider request failed (RuntimeError).")):
        c, _ = client(Rail(error=exc))
        r = c.post("/api/v1/predictions", json=BASE)
        assert r.status_code == 503
        body = r.json()["error"]
        assert_passenger_safe(body["message"])
        assert body["code"] in ("quota_exhausted", "provider_unavailable")  # machine code stays for the frontend


def test_weather_failure_is_plain_language_in_live_mode():
    c, _ = client(Rail(status()))
    r = c.post("/api/v1/predictions", json=BASE).json()
    weather = [w for w in r["warnings"] if "eather" in w]
    assert weather and all("integration" not in w.lower() for w in weather)
    assert any("integration" in d.lower() for d in r["debug"]["diagnostics"])


# ---- 4. simulated probabilities only in fixture mode ----------------------------------------------------------
@pytest.mark.parametrize("mode", ["live_baseline", "live_ml"])
def test_demo_probability_flag_cannot_enable_simulated_probabilities_in_live_modes(mode):
    settings = Settings(data_mode=mode, demo_probabilities=True)
    assert settings.demo_probabilities is False
    commitment = {"type": "personal", "date": "2026-12-18", "time": "16:00", "buffer_minutes": 15, "priority": 3}
    c, _ = client(Rail(status()), mode=mode, demo_probabilities=True)
    r = c.post("/api/v1/predictions", json={**BASE, "commitment": commitment}).json()
    assert r["commitment"]["miss_probability_percent"] is None and r["commitment"]["probability_kind"] is None
    assert not any("simulated" in w.lower() for w in r["warnings"])
    assert c.get("/health").json()["demo_probabilities"] is False


def test_fixture_mode_still_shows_labelled_simulated_probabilities():
    c, _ = client(mode="fixture", demo_probabilities=True)
    commitment = {"type": "personal", "date": "2026-12-18", "time": "16:00", "buffer_minutes": 15, "priority": 3}
    r = c.post("/api/v1/predictions", json={**BASE, "commitment": commitment}).json()
    assert r["commitment"]["probability_kind"] == "demo_simulated"


def test_environment_flag_in_live_mode_is_ignored(monkeypatch):
    monkeypatch.setenv("FOG_DATA_MODE", "live_baseline")
    monkeypatch.setenv("FOG_DEMO_PROBABILITIES", "true")
    assert Settings.from_env(env_file=None).demo_probabilities is False


# ---- 5. alert history survives an unknown assessment --------------------------------------------------------
class Switch:
    """A rail provider whose answer can change between refreshes."""

    def __init__(self, status):
        self.status = status
        self.error = None

    async def get_run_status(self, n, d, replay=None):
        return Sourced(self.status, Provenance("live", "test", "fetched", NOW, NOW))


def test_alert_history_is_preserved_when_risk_becomes_unknown_but_no_new_alert_is_made():
    sw = Switch(status(delay=60.0))
    c, services = client(sw)
    body = {**BASE, "commitment": {"type": "personal", "date": "2026-12-18", "time": "13:30", "buffer_minutes": 15,
                                   "priority": 3}}
    created = c.post("/api/v1/tracking", json=body).json()
    sid = created["session_id"]
    assert len(created["assessment"]["alerts"]["new"]) == 1
    sw.status = status(delay=60.0, as_of=NOW - timedelta(minutes=45))  # now stale: risk cannot be assessed
    sw.status = dataclasses.replace(sw.status, halts=())
    services.settings = dataclasses.replace(services.settings)
    refreshed = c.get(f"/api/v1/tracking/{sid}").json()["assessment"]
    # stale data still forecasts, so force an unknown outcome directly through the alert layer as well
    from app.service import _alerts
    from app.schemas import PredictionRequest

    class Unknown:
        risk_level = "unknown"

    req = services.tracking.get(sid, touch=False).request
    out = _alerts(req, services, Unknown())
    assert out.new == [] and len(out.recent) == 1 and out.recent[0].level == created["assessment"]["alerts"]["new"][0]["level"]
    assert out.tracking_session == sid
    assert refreshed["alerts"]["tracking_session"] == sid


# ---- 6. failed tracking creation never leaves an orphan session -------------------------------------------------
def test_tracking_creation_with_a_503_leaves_no_session_and_makes_no_later_requests():
    from app.errors import ProviderUnavailable

    rail = Rail(error=ProviderUnavailable("down"))
    c, services = client(rail)
    r = c.post("/api/v1/tracking", json=BASE)
    assert r.status_code == 503
    assert services.tracking._data == {}  # nothing stored
    assert services.tracking.list_active() == [] if hasattr(services.tracking, "list_active") else True


def test_tracking_creation_with_an_unexpected_error_also_leaves_no_session():
    class Boom:
        async def get_run_status(self, *a, **k):
            raise ValueError("bug")

    c, services = client(Boom())
    assert c.post("/api/v1/tracking", json=BASE).status_code == 500
    assert services.tracking._data == {}


def test_unsupported_tracking_request_is_not_stored_and_reports_final():
    c, services = client(Rail(status()))
    r = c.post("/api/v1/tracking", json={**BASE, "train_number": "99999"}).json()
    assert r["assessment"]["supported"] is False
    assert r["monitoring"] == {"state": "final", "reason": "unsupported", "final_by": None, "session_closed": True}
    assert services.tracking._data == {}


def test_orphan_is_removed_in_dynamodb_mode_too():
    import boto3
    from moto import mock_aws
    from app.errors import ProviderUnavailable
    from app.storage.dynamo import TABLE_SPEC, get_table

    with mock_aws():
        import os
        os.environ.update(AWS_ACCESS_KEY_ID="t", AWS_SECRET_ACCESS_KEY="t", AWS_DEFAULT_REGION="ap-south-1")
        boto3.client("dynamodb", region_name="ap-south-1").create_table(TableName="orph", **TABLE_SPEC)
        table = get_table("orph", "ap-south-1")
        settings = Settings(data_mode="live_baseline", storage="dynamodb", dynamodb_table="orph",
                            cache_dir=tempfile.mkdtemp(prefix="fog-test-"))
        services = build_services(settings, rail=Rail(error=ProviderUnavailable("down")), registry=Registry(),
                                  clock=lambda: NOW, table=table)
        c = TestClient(create_app(services), raise_server_exceptions=False)
        assert c.post("/api/v1/tracking", json=BASE).status_code == 503
        assert services.tracking.list_active() == []
        assert table.query(KeyConditionExpression="pk = :p", ExpressionAttributeValues={":p": "ACTIVE"})["Items"] == []


# ---- stopping rule -----------------------------------------------------------------------------------------------
def completed_status():
    return status(last="CNB", halts=[HaltInfo("CNB", "CNB", at(13, 0), None, at(13, 5), None, "observed", False)])


def test_destination_reached_with_no_commitment_is_final_and_closes_the_session():
    c, services = client(Rail(completed_status()), now=at(13, 10))
    r = c.post("/api/v1/tracking", json=BASE).json()
    assert r["monitoring"]["state"] == "final" and r["monitoring"]["reason"] == "journey_completed"
    assert r["monitoring"]["session_closed"] is True and services.tracking._data == {}
    assert r["assessment"]["destination"]["actual_arrival"]  # the result is still returned
    assert c.get(f"/api/v1/tracking/{r['session_id']}").status_code == 404


def test_destination_reached_with_a_personal_commitment_is_final_with_the_assessment():
    c, services = client(Rail(completed_status()), now=at(13, 10))
    body = {**BASE, "commitment": {"type": "personal", "date": "2026-12-18", "time": "14:00", "buffer_minutes": 15,
                                   "priority": 3}}
    r = c.post("/api/v1/tracking", json=body).json()
    assert r["monitoring"]["reason"] == "commitment_assessed" and r["assessment"]["commitment"]["risk_level"] == "feasible"
    assert services.tracking._data == {}


def test_journey_in_progress_stays_active():
    c, services = client(Rail(status()))
    r = c.post("/api/v1/tracking", json=BASE).json()
    assert r["monitoring"] == {"state": "active", "reason": "journey_in_progress", "final_by": None,
                               "session_closed": False}
    assert len(services.tracking._data) == 1


def connection_body(entered="13:00", buffer=0):
    return {**BASE, "commitment": {"type": "connection", "date": "2026-12-18", "time": entered,
                                   "buffer_minutes": buffer, "connecting_train": "12003", "connecting_station": "CNB"}}


class TwoTrains:
    def __init__(self, primary, connecting):
        self.by = {"12004": primary, "12003": connecting}

    async def get_run_status(self, n, d, replay=None):
        return Sourced(self.by[n], Provenance("live", "test", "fetched", NOW, NOW))


def connecting(dep=None, departed=False, sched_dep=at(13, 0), as_of=None):
    h = HaltInfo("CNB", "CNB", sched_dep - timedelta(minutes=5), sched_dep, None, dep, "observed" if departed else "predicted", departed)
    return RunStatus("12003", D, "ON", at(10, 0), 0.0, as_of or NOW, halts=(h,), arrival_delay_min=0.0,
                     departure_delay_min=0.0, delay_basis="arrival")


def test_connection_outcome_established_is_final():
    rail = TwoTrains(completed_status(), connecting(dep=at(13, 3), departed=True))
    c, services = client(rail, now=at(13, 10))
    r = c.post("/api/v1/tracking", json=connection_body()).json()
    assert r["assessment"]["commitment"]["risk_level"] in ("feasible", "infeasible", "missed")
    assert r["monitoring"]["reason"] == "connection_outcome_established" and r["monitoring"]["state"] == "final"
    assert services.tracking._data == {}


def test_primary_arrived_but_connection_uncertain_continues_within_a_bounded_window_then_stops():
    rail = TwoTrains(completed_status(), connecting(dep=at(13, 3), departed=True))
    rail.by["12003"] = dataclasses.replace(
        rail.by["12003"], halts=(HaltInfo("CNB", "CNB", at(12, 55), at(13, 0), None, at(13, 3), "predicted", True),))
    clock = {"v": at(13, 10)}
    settings = Settings(data_mode="live_baseline", cache_dir=tempfile.mkdtemp(prefix="fog-test-"), monitor_window_min=60)
    services = build_services(settings, rail=rail, registry=Registry(), clock=lambda: clock["v"])
    c = TestClient(create_app(services), raise_server_exceptions=False)
    r = c.post("/api/v1/tracking", json=connection_body()).json()
    assert r["assessment"]["commitment"]["connection_status"] == "unconfirmed"
    assert r["monitoring"]["state"] == "active" and r["monitoring"]["reason"] == "connection_uncertain"
    assert r["monitoring"]["final_by"] is not None and len(services.tracking._data) == 1
    clock["v"] = at(14, 30)  # past the window (anchored on the departure / arrival, not on "now")
    rail.by["12003"] = dataclasses.replace(rail.by["12003"], as_of=at(14, 29))
    rail.by["12004"] = dataclasses.replace(rail.by["12004"], as_of=at(14, 29))
    r2 = c.get(f"/api/v1/tracking/{r['session_id']}").json()
    assert r2["monitoring"]["state"] == "final" and r2["monitoring"]["reason"] == "monitoring_window_ended"
    assert services.tracking._data == {}


def test_manual_stop_removes_the_session_and_its_alert_state():
    c, services = client(Rail(status(delay=60.0)))
    body = {**BASE, "commitment": {"type": "personal", "date": "2026-12-18", "time": "13:30", "buffer_minutes": 15,
                                   "priority": 3}}
    sid = c.post("/api/v1/tracking", json=body).json()["session_id"]
    assert c.delete(f"/api/v1/tracking/{sid}").status_code == 204
    assert c.get(f"/api/v1/tracking/{sid}").status_code == 404 and services.tracking._data == {}
    assert services.alerts.history(sid) == []