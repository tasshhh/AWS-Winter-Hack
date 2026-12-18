import tempfile
import asyncio
from datetime import datetime
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.deps import build_services
from app.main import create_app
from app.providers.base import Provenance, RunStatus, Sourced
from app.providers.railradar import RailRadarProvider
from app.providers.railradar_parser import parse_live_status
from app.registry import Registry
from app.timeutil import IST, ist_datetime

NOW = datetime(2026, 12, 18, 12, 0, tzinfo=IST)
START_MS = int(NOW.timestamp() * 1000)


def make_client(mode="fixture", **kw):
    settings = Settings(data_mode=mode, demo_probabilities=kw.pop("demo", mode == "fixture"),
                        cache_dir=kw.pop("cache_dir", tempfile.mkdtemp(prefix="fog-test-")), **kw)
    clock = kw.get("clock") or (lambda: NOW)
    services = build_services(settings, clock=clock)
    return TestClient(create_app(services)), services


BASE = {"train_number": "12004", "origin_date": "2026-12-18",
        "boarding_station": "NDLS", "destination_station": "CNB"}


def test_health_and_modes():
    c, _ = make_client()
    body = c.get("/health").json()
    assert body["status"] == "ok" and body["data_mode"] == "fixture" and body["model_available"] is False
    assert "api_key" not in str(body).lower()


def test_train_catalogue_and_schedule():
    c, _ = make_client()
    r = c.get("/api/v1/trains?q=lucknow").json()
    assert {t["number"] for t in r["trains"]} == {"12004", "12230"}
    assert r["trains"][0]["verified_current_timetable"] is False
    s = c.get("/api/v1/trains/12230").json()
    assert s["stops"][-1]["day_offset"] == 1 and s["stops"][-1]["scheduled_time_ist"] == "06:10"
    assert c.get("/api/v1/trains/99999").status_code == 404
    assert c.get("/api/v1/trains/abc").status_code == 404


def test_prediction_baseline_fixture_matches_frontend_demo():
    c, _ = make_client()
    r = c.post("/api/v1/predictions", json=BASE).json()
    assert r["supported"] and r["data_mode"] == "fixture"
    assert r["debug"]["prediction_method"] == "baseline_carry_forward" and r["debug"]["model_version"] is None
    assert "prediction_method" not in r and "model_version" not in r  # not part of the passenger-facing contract
    assert r["current"]["delay_minutes"] == 60 and r["current"]["last_station"]["code"] == "GZB"
    d = r["destination"]
    assert d["scheduled_arrival"].startswith("2026-12-18T14:00:00+05:30")
    assert d["carry_forward_arrival"].startswith("2026-12-18T15:00:00+05:30")
    assert d["predicted_arrival"] == d["carry_forward_arrival"] and d["model_arrival"] is None
    assert d["prediction_interval"] is None
    assert all(p["prediction_interval"] is None for p in r["predictions"])
    assert not any("ML" in w or "model" in w.lower() for w in r["warnings"])  # no method chatter for passengers
    assert any("Demonstration data" in w for w in r["warnings"])
    assert r["weather"]["source"]["mode"] == "fixture"


def test_terminal_is_carry_forward_and_ml_stops_use_engine():
    c, _ = make_client()
    r = c.post("/api/v1/predictions", json={**BASE, "destination_station": "LKO"}).json()
    by = {p["station"]["code"]: p["basis"] for p in r["predictions"]}
    assert by["LKO"] == "terminal_carry_forward" and by["CNB"] == "baseline_carry_forward"
    assert r["destination"]["predicted_delay_minutes"] == 60


def test_unsupported_and_invalid_requests_never_fabricate():
    c, _ = make_client()
    r = c.post("/api/v1/predictions", json={**BASE, "train_number": "11111"}).json()
    assert r["supported"] is False and r["unsupported_reason"]["code"] == "unsupported_train"
    assert r["predictions"] == [] and r["destination"] is None
    r = c.post("/api/v1/predictions", json={**BASE, "destination_station": "BSB"}).json()
    assert r["unsupported_reason"]["code"] == "station_not_on_route"
    r = c.post("/api/v1/predictions", json={**BASE, "boarding_station": "CNB", "destination_station": "NDLS"}).json()
    assert r["unsupported_reason"]["code"] == "invalid_direction"
    for bad in ({"train_number": "12"}, {"boarding_station": "N D"}, {"origin_date": "x"}, {"extra": 1}):
        resp = c.post("/api/v1/predictions", json={**BASE, **bad})
        assert resp.status_code == 422 and resp.json()["error"]["code"] == "invalid_request"
        assert "Traceback" not in resp.text


def _commit(sid="s1", **kw):
    base = {"type": "personal", "date": "2026-12-18", "time": "16:00", "buffer_minutes": 15, "priority": 3}
    return {**BASE, "commitment": {**base, **kw}, "session_id": sid}


def test_commitment_margin_priority_and_labels():
    c, _ = make_client()
    r = c.post("/api/v1/predictions", json=_commit()).json()["commitment"]
    assert r["latest_safe_station_arrival"].startswith("2026-12-18T15:45:00+05:30")
    assert r["margin_minutes"] == 45.0 and r["risk_level"] == "normal"
    assert r["calibrated"] is False and r["risk_basis"].startswith("heuristic")
    assert r["probability_kind"] == "demo_simulated" and r["miss_probability_percent"] == 7
    assert r["thresholds"]["basis"] == "heuristic" and r["sigma_minutes"] == 30
    # priority changes the level only, not margin or probability
    hi = c.post("/api/v1/predictions", json=_commit(priority=5, time="15:30", sid="s2")).json()["commitment"]
    lo = c.post("/api/v1/predictions", json=_commit(priority=1, time="15:30", sid="s3")).json()["commitment"]
    assert hi["margin_minutes"] == lo["margin_minutes"] and hi["miss_probability_percent"] == lo["miss_probability_percent"]
    assert hi["risk_level"] == "critical" and lo["risk_level"] in ("normal", "warning")


def test_no_probability_outside_demo_mode_and_unavailable_without_estimate():
    c, _ = make_client(demo=False)
    r = c.post("/api/v1/predictions", json=_commit()).json()["commitment"]
    assert r["miss_probability_percent"] is None and r["probability_kind"] is None
    assert r["risk_level"] == "normal" and r["margin_minutes"] == 45.0


def test_alert_deduplication_per_session_via_api():
    c, _ = make_client()
    body = _commit(time="15:30", priority=5)  # margin 15 min -> elevated for P5
    first = c.post("/api/v1/predictions", json=body).json()["alerts"]
    assert first["deduplicated"] and len(first["new"]) == 1
    second = c.post("/api/v1/predictions", json=body).json()["alerts"]
    assert second["new"] == [] and len(second["recent"]) == 1
    other = c.post("/api/v1/predictions", json={**body, "session_id": "other"}).json()["alerts"]
    assert len(other["new"]) == 1


def test_connection_distinguishes_departure_sources():
    c, _ = make_client()
    body = _commit(type="connection", connecting_train="12003", connecting_station="Kanpur Central", priority=None)
    body["commitment"].pop("priority")
    r = c.post("/api/v1/predictions", json=body).json()["commitment"]
    d = r["connection"]["departure"]
    assert r["priority"] == 5 and r["connection"]["boarding_station"]["code"] == "CNB"
    assert d["used_source"] == "passenger_entered" and d["live_estimate"] is None
    assert d["scheduled"] is None  # demo timetable is not verified
    assert "passenger-entered" in d["live_estimate_note"] and d["departure_state"] == "not_checked"


def test_commitment_validation():
    c, _ = make_client()
    for bad in ({"type": "personal", "date": "2026-12-18", "time": "16:00", "buffer_minutes": 15},
                {"type": "connection", "date": "2026-12-18", "time": "16:00", "buffer_minutes": 15,
                 "connecting_train": "12", "connecting_station": "CNB"},
                {"type": "personal", "date": "2026-12-18", "time": "16:00", "buffer_minutes": -1, "priority": 3},
                {"type": "personal", "date": "2026-12-18", "time": "16:00", "buffer_minutes": 15, "priority": 9}):
        assert c.post("/api/v1/predictions", json={**BASE, "commitment": bad}).status_code == 422


def test_overnight_journey_dates():
    c, _ = make_client()
    r = c.post("/api/v1/predictions", json={**BASE, "train_number": "12230", "boarding_station": "NDLS",
                                            "destination_station": "LKO"}).json()
    assert r["destination"]["scheduled_arrival"].startswith("2026-12-19T06:10:00+05:30")
    assert r["current"]["delay_minutes"] == 55


def test_fixture_replay_advances_and_completes():
    from datetime import timedelta
    later = {"v": NOW}
    services = build_services(Settings(data_mode="fixture", cache_dir=tempfile.mkdtemp(prefix="fog-test-")), clock=lambda: later["v"])
    c = TestClient(create_app(services))
    body = {**BASE, "tracking_started_at": NOW.isoformat()}
    assert c.post("/api/v1/predictions", json=body).json()["current"]["last_station"]["code"] == "GZB"
    later["v"] = NOW + timedelta(minutes=300)
    done = c.post("/api/v1/predictions", json=body).json()
    assert done["journey_status"] == "completed" and done["destination"]["actual_arrival"] is not None
    assert done["predictions"] == []


def test_frontend_v13_adapter_maps_indices_to_codes():
    c, _ = make_client()
    payload = {"id": "12004", "date": "2026-12-18", "from": 0, "to": 3, "start": START_MS,
               "commitment": {"type": "personal", "date": "2026-12-18", "time": "16:00", "buffer": 15, "priority": 3}}
    r = c.post("/api/v1/frontend/v13/predictions", json=payload).json()
    assert r["boarding_station"]["code"] == "NDLS" and r["destination_station"]["code"] == "CNB"
    assert r["commitment"]["risk_level"] == "normal"
    bad = c.post("/api/v1/frontend/v13/predictions", json={**payload, "to": 99}).json()
    assert bad["supported"] is False


FIXTURES = Path(__file__).parent / "fixtures"


def _live_services(handler, clock=lambda: NOW, **settings_kw):
    settings = Settings(data_mode="live_baseline", railradar_api_key="k", quota_mode="demo",
                        cache_dir=tempfile.mkdtemp(prefix="fog-test-"), **settings_kw)
    services = build_services(settings, clock=clock)
    services.rail = RailRadarProvider("k", services.fetcher, services.quota, parser=parse_live_status,
                                      transport=httpx.MockTransport(handler))
    return services


def _serve(hits):
    def handler(req):
        hits.append(str(req.url))
        no = str(req.url).split("/trains/")[1].split("/")[0]
        name = {"12004": "railradar_live_12004_20261218.json",
                "12003": "railradar_live_12003_inprogress_20261218.json"}[no]
        return httpx.Response(200, content=(FIXTURES / name).read_text("utf-8"),
                              headers={"X-RateLimit-Remaining-Month": "499"})
    return handler


def test_live_completed_run_from_recorded_response_uses_provider_codes_and_cache():
    hits = []
    services = _live_services(_serve(hits), clock=lambda: datetime(2026, 12, 18, 13, 10, tzinfo=IST))
    c = TestClient(create_app(services))
    body = {**BASE, "destination_station": "LJN"}
    r = c.post("/api/v1/predictions", json=body).json()
    assert r["supported"] and r["journey_status"] == "completed" and r["data_mode"] == "live_baseline"
    assert r["destination"]["station"]["code"] == "LJN"  # LJN and LKO are distinct stations
    assert r["destination"]["actual_arrival"].startswith("2026-12-18T12:57:00+05:30")
    assert r["railway_source"]["mode"] == "live" and r["railway_source"]["freshness"] == "fetched"
    c.post("/api/v1/predictions", json=body)
    assert len(hits) == 1  # second request served from the shared cache
    assert c.post("/api/v1/predictions", json={**BASE, "destination_station": "LKO"}).json()["supported"] is False
    assert services.quota.status()["used"] == 1


def test_live_in_progress_run_terminal_carry_forward_and_provider_estimate_shown_separately():
    services = _live_services(_serve([]), clock=lambda: datetime(2026, 12, 18, 21, 0, tzinfo=IST))
    c = TestClient(create_app(services))
    body = {"train_number": "12003", "origin_date": "2026-12-18", "boarding_station": "LJN",
            "destination_station": "NDLS"}
    r = c.post("/api/v1/predictions", json=body).json()
    assert r["current"]["last_station"]["code"] == "ALJN" and r["current"]["delay_minutes"] == 26
    by = {p["station"]["code"]: p for p in r["predictions"]}
    assert by["GZB"]["basis"] == "baseline_carry_forward" and by["NDLS"]["basis"] == "terminal_carry_forward"
    d = r["destination"]
    assert d["scheduled_arrival"].startswith("2026-12-18T22:35:00+05:30")  # provider schedule for this run
    assert d["predicted_arrival"].startswith("2026-12-18T23:01:00+05:30")
    assert d["provider_estimated_arrival"].startswith("2026-12-18T22:20:00+05:30")  # shown, not used
    assert r["debug"]["prediction_method"] == "baseline_carry_forward" and d["prediction_interval"] is None


def test_live_ml_without_model_falls_back_to_labelled_baseline_not_fake_ml():
    class Rail:
        async def get_run_status(self, n, d, replay=None):
            s = RunStatus(n, d, "GZB", ist_datetime(d, 700), 12.0, ist_datetime(d, 705))
            return Sourced(s, Provenance("live", "test", "fetched", NOW, NOW))
    settings = Settings(data_mode="live_ml", cache_dir=tempfile.mkdtemp(prefix="fog-test-"))
    import dataclasses
    reg = Registry()
    reg._trains["12004"] = dataclasses.replace(reg.get("12004"), ml_pairs=frozenset({("GZB", "CNB")}))
    services = build_services(settings, rail=Rail(), registry=reg, clock=lambda: NOW)
    r = TestClient(create_app(services)).post("/api/v1/predictions", json=BASE).json()
    assert r["supported"] and r["destination"]["predicted_delay_minutes"] == 12.0
    assert r["destination"]["model_arrival"] is None
    dbg = r["debug"]  # retained internally for debugging and evaluation
    assert dbg["prediction_method"] == "baseline_carry_forward" and dbg["model_version"] is None
    assert dbg["requested_mode"] == "live_ml" and dbg["effective_mode"] == "live_baseline"
    assert "No approved model" in dbg["prediction_fallback_reason"]
    assert not any("model" in w.lower() or "baseline" in w.lower() for w in r["warnings"])  # nothing for the passenger


def test_live_mode_without_key_makes_no_request_and_fabricates_nothing():
    c, services = make_client("live_baseline")
    resp = c.post("/api/v1/predictions", json=BASE)
    assert resp.status_code == 503 and "predictions" not in resp.json()
    assert services.quota.status()["used"] == 0


def test_stale_live_data_is_flagged():
    class Rail:
        async def get_run_status(self, n, d, replay=None):
            s = RunStatus(n, d, "GZB", ist_datetime(d, 700), 12.0, ist_datetime(d, 705))
            return Sourced(s, Provenance("live", "railradar", "stale", NOW, NOW, "Using stale cached data."))
    services = build_services(Settings(data_mode="live_baseline", cache_dir=tempfile.mkdtemp(prefix="fog-test-")), rail=Rail(), clock=lambda: NOW)
    r = TestClient(create_app(services)).post("/api/v1/predictions", json=BASE).json()
    assert r["stale"] is True and r["railway_source"]["freshness"] == "stale"
    assert r["weather"]["points"] == [] and any("weather" in w.lower() for w in r["warnings"])


def test_usage_cors_and_unexpected_error_hygiene():
    c, services = make_client()
    u = c.get("/api/v1/usage").json()
    assert u["railway_quota"]["monthly_quota"] == 500
    h = c.options("/api/v1/predictions", headers={"Origin": "http://localhost:5173",
                                                  "Access-Control-Request-Method": "POST"})
    assert h.headers.get("access-control-allow-origin") == "http://localhost:5173"
    bad = c.options("/api/v1/predictions", headers={"Origin": "http://evil.example",
                                                    "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in bad.headers

    async def boom(*a, **k):
        raise RuntimeError("secret detail")
    services.rail.get_run_status = boom
    r = TestClient(c.app, raise_server_exceptions=False).post("/api/v1/predictions", json=BASE)
    assert r.status_code == 500 and "secret" not in r.text and "Traceback" not in r.text
