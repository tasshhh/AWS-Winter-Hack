"""Regression tests for the Stage 3 audit findings and the Stage 4 tracking/inventory endpoints."""
import dataclasses
import tempfile
from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.deps import build_services
from app.engine import EngineResult, PredictionEngine, StopPrediction
from app.errors import ModelUnavailable
from app.main import create_app
from app.providers.base import HaltInfo, Provenance, RunStatus, Sourced
from app.registry import Registry
from app.timeutil import IST, ist_datetime

D = datetime(2026, 12, 18, tzinfo=IST).date()
NOW = datetime(2026, 12, 18, 12, 0, tzinfo=IST)
BASE = {"train_number": "12004", "origin_date": "2026-12-18", "boarding_station": "NDLS",
        "destination_station": "CNB"}


def at(h, m=0):
    return datetime(2026, 12, 18, h, m, tzinfo=IST)


def halt(code, sched, arr=None, dep=None, prov="observed", departed=False):
    return HaltInfo(code, code, sched, None, arr, dep, prov, departed)


class FakeRail:
    def __init__(self, status):
        self.status = status

    async def get_run_status(self, n, d, replay=None):
        return Sourced(self.status, Provenance("live", "test", "fetched", NOW, NOW))


def run_status(last="GZB", delay=40.0, arrival_delay=None, as_of=None, halts=(), reported=None, basis="arrival"):
    return RunStatus("12004", D, last, reported or at(10, 42), delay, as_of or NOW - timedelta(minutes=2),
                     halts=tuple(halts), arrival_delay_min=arrival_delay if arrival_delay is not None else delay,
                     departure_delay_min=delay, delay_basis=basis)


def live_client(status, now=NOW, mode="live_baseline", registry=None, **settings_kw):
    settings = Settings(data_mode=mode, cache_dir=tempfile.mkdtemp(prefix="fog-test-"), **settings_kw)
    services = build_services(settings, rail=FakeRail(status), registry=registry or Registry(), clock=lambda: now)
    return TestClient(create_app(services), raise_server_exceptions=False), services


def paired_registry():
    reg = Registry()
    reg._trains["12004"] = dataclasses.replace(
        reg.get("12004"), ml_pairs=frozenset({("GZB", "ALJN"), ("GZB", "CNB"), ("ALJN", "CNB")}))
    return reg


def commit(**kw):
    base = {"type": "personal", "date": "2026-12-18", "time": "16:00", "buffer_minutes": 15, "priority": 3}
    return {**BASE, "session_id": "s1", "commitment": {**base, **kw}}


# ---- 2. observation freshness ------------------------------------------------------------------
def test_future_dated_observation_is_rejected():
    c, _ = live_client(run_status(as_of=NOW + timedelta(minutes=20)))
    r = c.post("/api/v1/predictions", json=BASE)
    assert r.status_code == 503 and r.json()["error"]["code"] == "provider_data_invalid"
    future_halt = halt("GZB", at(10, 40), arr=NOW + timedelta(hours=1))
    c, _ = live_client(run_status(halts=[future_halt]))
    assert c.post("/api/v1/predictions", json=BASE).status_code == 503


def test_old_observation_is_flagged_stale_even_when_freshly_fetched():
    c, _ = live_client(run_status(as_of=NOW - timedelta(minutes=45)))
    r = c.post("/api/v1/predictions", json=BASE).json()
    assert r["railway_source"]["freshness"] == "fetched"  # we just fetched it...
    assert r["stale"] is True and r["railway_source"]["observation_age_minutes"] == 45.0  # ...but it is old
    assert any("45 minutes ago" in w for w in r["warnings"])
    ok = live_client(run_status())[0].post("/api/v1/predictions", json=BASE).json()
    assert ok["stale"] is False


def test_predicted_arrival_already_in_the_past_is_not_shown_as_upcoming():
    c, _ = live_client(run_status(delay=0.0, as_of=at(15, 59)), now=at(16, 0))  # CNB due 14:00, nothing reported
    r = c.post("/api/v1/predictions", json=BASE).json()
    cnb = next(p for p in r["predictions"] if p["station"]["code"] == "CNB")
    assert cnb["state"] == "overdue" and cnb["predicted_arrival"] is None and cnb["predicted_delay_minutes"] is None
    d = r["destination"]
    assert d["predicted_arrival"] is None and "overdue" in d["unavailable_reason"]
    assert d["carry_forward_arrival"] is not None  # the reference carry-forward is still labelled as such


def test_provider_estimate_in_the_past_is_not_surfaced():
    stale_est = halt("CNB", at(14), arr=at(14, 5), dep=None, prov="predicted")
    c, _ = live_client(run_status(halts=[stale_est]), now=at(14, 30))
    r = c.post("/api/v1/predictions", json=BASE).json()
    assert r["destination"]["provider_estimated_arrival"] is None


# ---- 3. actual arrival, not departure ----------------------------------------------------------
def test_completed_journey_reports_actual_arrival_not_departure():
    cnb = halt("CNB", at(14), arr=at(14, 12), dep=at(14, 17), departed=True)
    st = run_status(last="LKO", halts=[cnb, halt("LKO", at(15, 30), arr=at(15, 45))], reported=at(15, 45))
    c, _ = live_client(st, now=at(16, 0))
    r = c.post("/api/v1/predictions", json=BASE).json()
    assert r["journey_status"] == "completed"
    assert r["destination"]["actual_arrival"].startswith("2026-12-18T14:12")  # arrival; 14:17 is the departure


def test_completed_without_reported_arrival_is_unavailable_not_substituted():
    cnb_dep_only = halt("CNB", at(14), arr=None, dep=at(14, 17), departed=True)
    st = run_status(last="LKO", halts=[cnb_dep_only], reported=at(15, 45))
    c, _ = live_client(st, now=at(16, 0))
    r = c.post("/api/v1/predictions", json={**commit(time="14:30"), "session_id": "x"}).json()
    assert r["destination"]["actual_arrival"] is None and "not reported" in r["destination"]["unavailable_reason"]
    assert r["commitment"]["available"] is False and r["commitment"]["risk_level"] == "unknown"


def test_commitment_settles_as_feasible_or_infeasible_from_actual_arrival():
    cnb = halt("CNB", at(14), arr=at(14, 12), dep=at(14, 17), departed=True)
    st = run_status(last="LKO", halts=[cnb], reported=at(15, 45))
    c, _ = live_client(st, now=at(16, 0))
    made = c.post("/api/v1/predictions", json=commit(time="15:00")).json()["commitment"]
    assert made["risk_level"] == "feasible" and made["actual_arrival"].startswith("2026-12-18T14:12")
    assert "confirm" not in made["advice"]  # personal commitments: no boarding claim to disclaim
    late = c.post("/api/v1/predictions", json={**commit(time="14:20"), "session_id": "m"}).json()["commitment"]
    # personal commitment: arrived 14:12 but the latest safe arrival was 14:05 (buffer 15 min): infeasible
    assert late["risk_level"] == "infeasible" and late["miss_probability_percent"] is None
    assert late["risk_level"] != "missed"  # "missed" is reserved for a connecting train that already left


# ---- 4. arrival and departure delays kept separate ---------------------------------------------
def test_arrival_and_departure_delays_are_preserved_separately():
    st = RunStatus("12004", D, "GZB", at(10, 50), 26.0, NOW - timedelta(minutes=2), arrival_delay_min=24.0,
                   departure_delay_min=26.0, delay_basis="departure")
    c, _ = live_client(st)
    r = c.post("/api/v1/predictions", json=BASE).json()
    cur = r["current"]
    assert (cur["delay_minutes"], cur["arrival_delay_minutes"], cur["departure_delay_minutes"]) == (26, 24, 26)
    assert cur["delay_basis"] == "departure" and r["debug"]["current_arrival_delay_minutes"] == 24
    assert r["destination"]["predicted_delay_minutes"] == 26  # the baseline carries the latest observed event


class CapturingEngine(PredictionEngine):
    method = "trained_model"

    def __init__(self):
        self.ctx = None

    def predict(self, ctx):
        self.ctx = ctx
        return EngineResult("trained_model", "test-v0", tuple(StopPrediction(i, 12.0) for i, _ in ctx.candidate_stops))


def test_model_engine_receives_arrival_delay_for_training_consistency():
    st = RunStatus("12004", D, "GZB", at(10, 50), 26.0, NOW - timedelta(minutes=2), arrival_delay_min=24.0,
                   departure_delay_min=26.0, delay_basis="departure")
    c, services = live_client(st, mode="live_ml", registry=paired_registry())
    engine = CapturingEngine()
    services.select_engine = lambda: engine
    r = c.post("/api/v1/predictions", json=BASE).json()
    assert engine.ctx.current_arrival_delay_min == 24.0 and engine.ctx.current_delay_min == 26.0
    assert r["destination"]["model_arrival"] is not None and r["debug"]["model_version"] == "test-v0"


# ---- 7. ML failure: silent, internal-only fallback ---------------------------------------------
class FailingEngine(PredictionEngine):
    method = "trained_model"

    def predict(self, ctx):
        raise ModelUnavailable("model exploded")


def test_model_failure_falls_back_to_observed_delay_without_passenger_noise_or_probability():
    c, services = live_client(run_status(delay=40.0), mode="live_ml", registry=paired_registry(), demo_probabilities=True)
    services.select_engine = lambda: FailingEngine()
    r = c.post("/api/v1/predictions", json=commit()).json()
    assert r["destination"]["predicted_delay_minutes"] == 40 and r["destination"]["model_arrival"] is None
    assert r["commitment"]["miss_probability_percent"] is None and r["commitment"]["probability_kind"] is None
    assert not any("baseline" in w.lower() or "fallback" in w.lower() or "exploded" in w or "ML" in w
                   for w in r["warnings"])  # no ML-failure or method chatter (the heuristic-risk label stays)
    assert not any("heuristic" in w.lower() or "provisional" in w.lower() for w in r["warnings"])
    dbg = r["debug"]
    assert any("heuristic" in d.lower() and "provisional" in d.lower() for d in dbg["diagnostics"])
    assert dbg["prediction_fallback_reason"] == "model exploded" and dbg["effective_mode"] == "live_baseline"
    assert dbg["requested_mode"] == "live_ml" and dbg["prediction_method"] == "baseline_carry_forward"


# ---- 6. validation errors, never 500 -----------------------------------------------------------
@pytest.mark.parametrize("payload", [
    {**BASE, "boarding_date": "2026-12-18"},                                   # both dates
    {k: v for k, v in BASE.items() if k != "origin_date"},                     # neither date
    {**BASE, "origin_date": "2026-13-45"}, {**BASE, "origin_date": "1900-01-01"},
    {**BASE, "commitment": {"type": "personal", "date": "2026-12-18", "time": "16:00", "buffer_minutes": 5}},
    {**BASE, "commitment": {"type": "personal", "date": "2026-12-17", "time": "16:00", "buffer_minutes": 5, "priority": 2}},
    {**BASE, "commitment": {"type": "connection", "date": "2026-12-18", "time": "16:00", "buffer_minutes": 5,
                            "connecting_train": "12003"}},
    {**BASE, "session_id": "bad id!"},
])
def test_invalid_prediction_requests_return_422(payload):
    c, _ = live_client(run_status())
    r = c.post("/api/v1/predictions", json=payload)
    assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_request" and r.json()["error"]["details"]


@pytest.mark.parametrize("payload", [
    {"id": "12004", "date": "2026-12-18", "from": 0, "to": 3, "start": 1000,
     "commitment": {"type": "personal", "date": "2026-12-18"}},                       # incomplete commitment
    {"id": "12004", "date": "2026-12-18", "from": 3, "to": 1, "start": 1000},       # reversed stops
    {"id": "12004", "date": "2026-12-18", "from": 0, "to": 3},                      # missing start
    {"id": "12004", "date": "nope", "from": 0, "to": 3, "start": 1000},
    {"id": "12004", "date": "2026-12-18", "from": -1, "to": 3, "start": 1000},
    {"id": "12004", "date": "2026-12-18", "from": 0, "to": 3, "start": 1000,
     "commitment": {"type": "connection", "date": "2026-12-18", "time": "16:00", "buffer": 15, "train": "1"}},
])
def test_invalid_legacy_frontend_payloads_return_422_not_500(payload):
    services = build_services(Settings(cache_dir=tempfile.mkdtemp(prefix="fog-test-")), clock=lambda: NOW)
    r = TestClient(create_app(services), raise_server_exceptions=False).post(
        "/api/v1/frontend/v13/predictions", json=payload)
    assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_request"


def test_legacy_index_out_of_range_cannot_silently_predict_another_station():
    services = build_services(Settings(cache_dir=tempfile.mkdtemp(prefix="fog-test-")), clock=lambda: NOW)
    c = TestClient(create_app(services))
    r = c.post("/api/v1/frontend/v13/predictions",
               json={"id": "12004", "date": "2026-12-18", "from": 0, "to": 99, "start": 1000}).json()
    assert r["supported"] is False and r["predictions"] == []
    live = TestClient(create_app(build_services(Settings(data_mode="live_baseline", cache_dir=tempfile.mkdtemp(prefix="fog-test-")))))
    assert live.post("/api/v1/frontend/v13/predictions",
                     json={"id": "12004", "date": "2026-12-18", "from": 0, "to": 3, "start": 1000}).status_code == 409


# ---- dates ---------------------------------------------------------------------------------------
def test_boarding_date_resolves_origin_date_for_overnight_trains():
    services = build_services(Settings(cache_dir=tempfile.mkdtemp(prefix="fog-test-")), clock=lambda: NOW)
    c = TestClient(create_app(services))
    base = {"train_number": "12230", "boarding_station": "MB", "destination_station": "LKO"}
    # 12230 leaves NDLS at 22:00 on day D; MB (01:xx) is on day D+1.
    r = c.post("/api/v1/predictions", json={**base, "boarding_date": "2026-12-19"}).json()
    assert r["origin_date"] == "2026-12-18" and r["boarding_date"] == "2026-12-19"
    r2 = c.post("/api/v1/predictions", json={**base, "origin_date": "2026-12-18"}).json()
    assert r2["origin_date"] == "2026-12-18" and r2["boarding_date"] == "2026-12-19"
    assert r["journey_id"] == r2["journey_id"] == "12230-2026-12-18"


# ---- inventory + tracking ------------------------------------------------------------------------
def test_inventory_endpoints_report_source_and_stops():
    services = build_services(Settings(cache_dir=tempfile.mkdtemp(prefix="fog-test-")), clock=lambda: NOW)
    c = TestClient(create_app(services))
    r = c.get("/api/v1/trains?include_stops=true").json()
    assert r["inventory_source"] == "frontend_demo_mock" and len(r["trains"]) == 7
    assert [s["station"]["code"] for s in r["stops"]["12004"]] == ["NDLS", "GZB", "ALJN", "CNB", "LKO"]
    assert any(s["code"] == "NDLS" for s in c.get("/api/v1/stations?q=delhi").json()["stations"])
    live = TestClient(create_app(build_services(Settings(data_mode="live_baseline", cache_dir=tempfile.mkdtemp(prefix="fog-test-")))))
    lr = live.get("/api/v1/trains").json()
    assert lr["inventory_source"] == "railradar_recorded" and {"12004", "12003"} <= {t["number"] for t in lr["trains"]}
    assert all(t["model_coverage_verified"] for t in lr["trains"])  # 12004 and 12003 have pair coverage


def test_tracking_lifecycle_and_alert_dedup_across_refreshes():
    services = build_services(Settings(cache_dir=tempfile.mkdtemp(prefix="fog-test-")), clock=lambda: NOW)
    c = TestClient(create_app(services))
    body = {k: v for k, v in commit(time="15:30", priority=5).items() if k != "session_id"}
    created = c.post("/api/v1/tracking", json=body).json()
    sid = created["session_id"]
    assert sid.startswith("trk_") and created["new_session"] is True
    assert len(created["assessment"]["alerts"]["new"]) == 1
    again = c.get(f"/api/v1/tracking/{sid}").json()
    assert again["session_id"] == sid and again["new_session"] is False
    assert again["assessment"]["alerts"]["new"] == []  # de-duplicated across refreshes
    assert c.delete(f"/api/v1/tracking/{sid}").status_code == 204
    assert c.get(f"/api/v1/tracking/{sid}").status_code == 404
    other = c.post("/api/v1/tracking", json=body).json()
    assert other["session_id"] != sid


def test_tracking_unsupported_journey_is_not_stored_and_expiry_is_enforced():
    clock = {"v": NOW}
    services = build_services(Settings(cache_dir=tempfile.mkdtemp(prefix="fog-test-")), clock=lambda: clock["v"])
    c = TestClient(create_app(services))
    bad = c.post("/api/v1/tracking", json={**BASE, "train_number": "11111"}).json()
    assert bad["assessment"]["supported"] is False and c.get(f"/api/v1/tracking/{bad['session_id']}").status_code == 404
    ok = c.post("/api/v1/tracking", json=BASE).json()
    clock["v"] = NOW + timedelta(hours=25)
    assert c.get(f"/api/v1/tracking/{ok['session_id']}").status_code == 404


def test_connection_assessment_endpoint_requires_a_connection():
    services = build_services(Settings(cache_dir=tempfile.mkdtemp(prefix="fog-test-")), clock=lambda: NOW)
    c = TestClient(create_app(services))
    assert c.post("/api/v1/connections/assessments", json=commit()).status_code == 422
    conn = commit(type="connection", connecting_train="12003", connecting_station="CNB")
    conn["commitment"].pop("priority")
    r = c.post("/api/v1/connections/assessments", json=conn)
    assert r.status_code == 200 and r.json()["commitment"]["priority"] == 5
