import tempfile
from datetime import date, datetime, timedelta
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from app.config import Settings
from app.deps import build_services
from app.main import create_app
from app.providers.base import Provenance, RunStatus, Sourced
from app.providers.railradar import RailRadarProvider
from app.providers.railradar_parser import parse_live_status
from app.risk import AlertStore, Notified, should_alert
from app.timeutil import IST, ist_datetime

FIXTURES = Path(__file__).parent / "fixtures"
T20 = datetime(2026, 12, 18, 20, 0, tzinfo=IST)


class Router:
    """12004 -> fake in-progress status; any other train -> recorded provider response via the real provider."""

    def __init__(self, clock, hits, quota_mode="demo", reserve=0, fail=False):
        self.hits = hits
        self.fail = fail
        self.settings = Settings(data_mode="live_baseline", railradar_api_key="k", quota_mode=quota_mode,
                                 quota_reserve=reserve, cache_dir=tempfile.mkdtemp(prefix="fog-test-"))
        self.services = build_services(self.settings, clock=clock)
        self.real = RailRadarProvider("k", self.services.fetcher, self.services.quota, parser=parse_live_status,
                                      transport=httpx.MockTransport(self._handler))
        self.services.rail = self

    def _handler(self, req):
        self.hits.append(str(req.url))
        if self.fail:
            return httpx.Response(500)
        return httpx.Response(200, content=(FIXTURES / "railradar_live_12003_inprogress_20261218.json").read_text("utf-8"),
                              headers={"X-RateLimit-Remaining-Month": "499"})

    async def get_run_status(self, number, origin_date, replay=None):
        if number == "12004":
            s = RunStatus(number, origin_date, "TDL", ist_datetime(origin_date, 530), 30.0, ist_datetime(origin_date, 535))
            return Sourced(s, Provenance("live", "test", "fetched", T20, T20))
        return await self.real.get_run_status(number, origin_date, replay)


def body(station="GZB", time="21:40", **kw):
    return {
        "train_number": "12004", "origin_date": "2026-12-18", "boarding_station": "NDLS",
        "destination_station": "CNB", "session_id": "conn-1",
        "commitment": {"type": "connection", "date": "2026-12-18", "time": time, "buffer_minutes": 15,
                       "connecting_train": "12003", "connecting_station": station, **kw},
    }


def client(clock, **kw):
    hits = []
    r = Router(clock, hits, **kw)
    return TestClient(create_app(r.services)), r, hits


def test_outside_monitoring_window_makes_no_request_and_uses_entered_time():
    c, r, hits = client(lambda: datetime(2026, 12, 18, 12, 0, tzinfo=IST))
    dep = c.post("/api/v1/predictions", json=body()).json()["commitment"]["connection"]["departure"]
    assert dep["live_check"] == "not_yet_due" and dep["used_source"] == "passenger_entered"
    assert dep["live_estimate"] is None and "starts at 18:40" in dep["live_estimate_note"]
    assert hits == []


def test_inside_window_uses_provider_predicted_departure_and_labels_sources():
    c, r, hits = client(lambda: T20)
    resp = c.post("/api/v1/predictions", json=body()).json()
    com = resp["commitment"]
    dep = com["connection"]["departure"]
    assert dep["live_check"] == "performed" and dep["used_source"] == "live_estimate"
    assert dep["live_estimate_basis"] == "provider_predicted" and dep["live_estimate"].startswith("2026-12-18T21:48")
    assert dep["passenger_entered"].startswith("2026-12-18T21:40") and dep["scheduled"].startswith("2026-12-18T21:40")
    assert dep["scheduled_verified"] is False and dep["connecting_delay_minutes"] == 26
    assert com["priority"] == 5 and com["commitment_time"].startswith("2026-12-18T21:40")
    assert com["latest_safe_station_arrival"].startswith("2026-12-18T21:33")  # 21:48 - 15 min buffer
    assert dep["model_support"]["supported"] is False  # 12003 coverage unverified
    assert any("live estimate" in w and "no uncertainty distribution" in w for w in resp["warnings"])


def test_connecting_status_shared_across_passengers_and_polls():
    c, r, hits = client(lambda: T20)
    for sid in ("a", "b", "c"):
        c.post("/api/v1/predictions", json={**body(), "session_id": sid})
    assert len(hits) == 1


def test_observed_departure_is_used_when_train_already_left():
    c, r, hits = client(lambda: T20)
    dep = c.post("/api/v1/predictions", json=body("ALJN", "20:17")).json()["commitment"]["connection"]["departure"]
    assert dep["live_estimate_basis"] == "observed_departure" and dep["live_estimate"].startswith("2026-12-18T20:43")


def test_mismatched_entered_time_does_not_use_live_estimate():
    c, r, hits = client(lambda: datetime(2026, 12, 18, 21, 0, tzinfo=IST))
    resp = c.post("/api/v1/predictions", json=body(time="23:30")).json()
    dep = resp["commitment"]["connection"]["departure"]
    assert dep["used_source"] == "passenger_entered" and "differs" in dep["live_estimate_note"]
    assert any("does not match" in w for w in resp["warnings"])


def test_provider_failure_or_quota_falls_back_to_entered_time():
    c, r, hits = client(lambda: T20, fail=True)
    dep = c.post("/api/v1/predictions", json=body()).json()["commitment"]["connection"]["departure"]
    assert dep["live_check"] == "unavailable" and dep["used_source"] == "passenger_entered"
    c2, r2, hits2 = client(lambda: T20, quota_mode="development", reserve=500)
    dep2 = c2.post("/api/v1/predictions", json=body()).json()["commitment"]["connection"]["departure"]
    assert dep2["live_check"] == "unavailable" and hits2 == [] and "budget" in dep2["live_estimate_note"]


def test_unknown_station_text_falls_back_without_request():
    c, r, hits = client(lambda: T20)
    dep = c.post("/api/v1/predictions", json=body(station="Somewhere Far Away")).json()["commitment"]["connection"]["departure"]
    assert dep["used_source"] == "passenger_entered" and hits == []


def test_connection_miss_rule_uses_primary_arrival_plus_buffer_against_departure():
    c, r, hits = client(lambda: T20)
    resp = c.post("/api/v1/predictions", json=body(time="21:40")).json()
    com = resp["commitment"]
    # margin = (departure - buffer) - predicted primary arrival, in minutes
    arrival = datetime.fromisoformat(com["predicted_arrival"])
    deadline = datetime.fromisoformat(com["latest_safe_station_arrival"])
    assert com["margin_minutes"] == round((deadline - arrival).total_seconds() / 60, 1)
    assert com["available"] and com["risk_basis"].startswith("heuristic") and com["calibrated"] is False


def test_heuristic_only_dedup_uses_margin_step():
    w = Notified("warning", None, 10.0)
    assert not should_alert(w, Notified("warning", None, 0.0))      # 10 min change < 15
    assert should_alert(w, Notified("warning", None, -5.0))        # 15 min change
    assert should_alert(w, Notified("critical", None, 9.0))        # level change
    assert not should_alert(Notified("warning", 25, 10.0), Notified("warning", 30, -50.0))  # probability wins
    store = AlertStore(margin_step_min=15)
    at = T20
    assert len(store.evaluate("s", Notified("warning", None, 10.0), "m", at)[0]) == 1
    assert store.evaluate("s", Notified("warning", None, 5.0), "m", at)[0] == []
    assert len(store.evaluate("s", Notified("warning", None, -6.0), "m", at)[0]) == 1


def test_parser_exposes_halts_and_provider_position():
    import json
    raw = json.loads((FIXTURES / "railradar_live_12003_inprogress_20261218.json").read_text("utf-8"))
    s = parse_live_status(raw, "12003", date(2026, 12, 18))
    assert s.run_state == "running" and s.position_station_code == "DAR" and s.position_delay_min == 16
    assert (s.last_station_code, s.delay_min) == ("ALJN", 26.0)  # last observed passenger halt, departure delay
    gz = next(h for h in s.halts if h.code == "GZB")
    assert gz.provenance == "predicted" and not gz.departed and gz.dep.isoformat().startswith("2026-12-18T21:48")
