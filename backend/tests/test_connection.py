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
from app.registry import Registry, Stop, Train
from app.risk import AlertStore, Notified, should_alert
from app.timeutil import IST, ist_datetime

FIXTURES = Path(__file__).parent / "fixtures"
T21 = datetime(2026, 12, 18, 21, 0, tzinfo=IST)
D = date(2026, 12, 18)


def evening_registry():
    """Recorded provider trains plus one synthetic evening primary train (12999) for the connection tests."""
    stops = (Stop("NDLS", "New Delhi", 1140, "ml"), Stop("GZB", "Ghaziabad", 1180, "ml"),
             Stop("ALJN", "Aligarh Jn", 1245, "ml"), Stop("CNB", "Kanpur Central", 1350, "terminal_carry_forward"))
    return Registry(tuple(Registry.from_files().trains()) + (Train("12999", "Test Evening Express", stops, 0),))


class Router:
    """12999 -> synthetic primary status; any other train -> recorded provider response via the real provider."""

    def __init__(self, clock, hits, quota_mode="demo", reserve=0, fail=False, primary_delay=30.0):
        self.hits, self.fail, self.primary_delay, self.clock = hits, fail, primary_delay, clock
        settings = Settings(data_mode="live_baseline", railradar_api_key="k", quota_mode=quota_mode,
                            quota_reserve=reserve, cache_dir=tempfile.mkdtemp(prefix="fog-test-"))
        self.services = build_services(settings, registry=evening_registry(), clock=clock)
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
        if number == "12999":
            d = self.primary_delay
            now = self.clock()
            s = RunStatus(number, origin_date, "GZB", now - timedelta(minutes=6), d,
                          now - timedelta(minutes=5), arrival_delay_min=d, delay_basis="arrival")
            return Sourced(s, Provenance("live", "test", "fetched", now, now))
        return await self.real.get_run_status(number, origin_date, replay)


def body(station="GZB", time="21:40", dest="ALJN", **kw):
    return {
        "train_number": "12999", "origin_date": "2026-12-18", "boarding_station": "NDLS",
        "destination_station": dest, "session_id": "conn-1",
        "commitment": {"type": "connection", "date": "2026-12-18", "time": time, "buffer_minutes": 15,
                       "connecting_train": "12003", "connecting_station": station, **kw},
    }


def client(clock=lambda: T21, **kw):
    hits = []
    r = Router(clock, hits, **kw)
    return TestClient(create_app(r.services)), r, hits


def dep_of(resp):
    return resp["commitment"]["connection"]["departure"]


def test_outside_monitoring_window_makes_no_request_and_uses_entered_time():
    c, r, hits = client(lambda: datetime(2026, 12, 18, 12, 0, tzinfo=IST))
    dep = dep_of(c.post("/api/v1/predictions", json=body()).json())
    assert dep["live_check"] == "not_yet_due" and dep["used_source"] == "passenger_entered"
    assert dep["live_estimate"] is None and "starts at 18:40" in dep["live_estimate_note"]
    assert hits == []


def test_inside_window_uses_provider_predicted_departure_and_labels_sources():
    c, r, hits = client()
    resp = c.post("/api/v1/predictions", json=body()).json()
    com, dep = resp["commitment"], dep_of(resp)
    assert dep["live_check"] == "performed" and dep["used_source"] == "live_estimate"
    assert dep["live_estimate_basis"] == "provider_predicted" and dep["live_estimate"].startswith("2026-12-18T21:48")
    assert dep["passenger_entered"].startswith("2026-12-18T21:40") and dep["scheduled"].startswith("2026-12-18T21:40")
    assert dep["scheduled_verified"] is False and dep["connecting_delay_minutes"] == 26
    assert dep["entered_time_suspect"] is False and dep["already_departed"] is False
    assert com["priority"] == 5 and com["commitment_time"].startswith("2026-12-18T21:40")
    assert com["latest_safe_station_arrival"].startswith("2026-12-18T21:33")  # 21:48 - 15 min buffer
    # 12003 now has verified pair coverage (V2.2 pair_support), but only GZB-as-destination pairs exist for
    # boarding at GZB: GZB is a verified destination, so support is reported; model use still needs live_ml.
    assert dep["model_support"]["supported"] is True
    assert dep["status_source"]["observation_age_minutes"] == 1.8
    # passengers see no method/uncertainty chatter; it is kept internally
    assert not any("uncertainty" in w or "heuristic" in w.lower() or "carry-forward" in w for w in resp["warnings"])
    assert any("provider_predicted" in d and "no uncertainty distribution" in d for d in resp["debug"]["diagnostics"])
    assert dep["departure_state"] == "pending"


def test_connecting_status_shared_across_passengers_and_polls():
    c, r, hits = client()
    for sid in ("a", "b", "c"):
        c.post("/api/v1/predictions", json={**body(), "session_id": sid})
    assert len(hits) == 1


def test_connection_already_departed_is_explicit_and_settles_as_missed():
    c, r, hits = client()
    resp = c.post("/api/v1/predictions", json=body("ALJN", "20:17")).json()
    dep, com = dep_of(resp), resp["commitment"]
    assert dep["already_departed"] is True and dep["live_estimate_basis"] == "observed_departure"
    assert dep["live_estimate"].startswith("2026-12-18T20:43")
    assert com["connection_status"] == "departed" and com["risk_level"] == "missed"
    assert com["miss_probability_percent"] is None and com["margin_minutes"] is None  # no future risk computed
    assert "already left" in com["advice"]
    assert resp["alerts"]["new"][0]["level"] == "missed"
    again = c.post("/api/v1/predictions", json=body("ALJN", "20:17")).json()
    assert again["alerts"]["new"] == []  # a settled outcome alerts once per session


def test_entered_time_more_than_30_min_off_warns_but_uses_railway_time():
    c, r, hits = client()
    resp = c.post("/api/v1/predictions", json=body(time="22:30")).json()
    dep = dep_of(resp)
    assert dep["entered_time_suspect"] is True and dep["entered_time_difference_minutes"] == -50.0
    assert dep["used_source"] == "live_estimate" and dep["live_estimate"].startswith("2026-12-18T21:48")
    assert any("differs from the railway's schedule" in w for w in resp["warnings"])
    assert resp["commitment"]["commitment_time"].startswith("2026-12-18T22:30")  # what the passenger typed
    ok = dep_of(c.post("/api/v1/predictions", json=body(time="21:50")).json())
    assert ok["entered_time_suspect"] is False


def test_stale_connecting_data_is_not_used():
    c, r, hits = client(lambda: datetime(2026, 12, 18, 21, 40, tzinfo=IST))  # provider data is 42 min old
    dep = dep_of(c.post("/api/v1/predictions", json=body()).json())
    assert dep["used_source"] == "passenger_entered" and "minutes old" in dep["live_estimate_note"]


def test_future_dated_connecting_data_is_rejected():
    c, r, hits = client(lambda: datetime(2026, 12, 18, 20, 0, tzinfo=IST))  # provider claims 20:58
    dep = dep_of(c.post("/api/v1/predictions", json=body(time="20:30")).json())
    assert dep["live_check"] == "unavailable" and dep["used_source"] == "passenger_entered"


def test_provider_failure_or_quota_falls_back_to_entered_time():
    c, r, hits = client(fail=True)
    assert dep_of(c.post("/api/v1/predictions", json=body()).json())["live_check"] == "unavailable"
    c2, r2, hits2 = client(quota_mode="development", reserve=500)
    dep2 = dep_of(c2.post("/api/v1/predictions", json=body()).json())
    assert dep2["live_check"] == "unavailable" and hits2 == []
    assert "budget" not in dep2["live_estimate_note"].lower()  # quota is an internal matter
    internal = c2.post("/api/v1/predictions", json=body()).json()["debug"]["diagnostics"]
    assert any("budget" in d.lower() for d in internal)


def test_unknown_station_text_falls_back_without_request():
    c, r, hits = client()
    dep = dep_of(c.post("/api/v1/predictions", json=body(station="Somewhere Far Away")).json())
    assert dep["used_source"] == "passenger_entered" and hits == []


def test_connection_miss_rule_uses_primary_arrival_plus_buffer_against_departure():
    c, r, hits = client()
    com = c.post("/api/v1/predictions", json=body()).json()["commitment"]
    arrival = datetime.fromisoformat(com["predicted_arrival"])
    deadline = datetime.fromisoformat(com["latest_safe_station_arrival"])
    assert arrival.isoformat().startswith("2026-12-18T21:15")  # ALJN 20:45 + 30 min carry-forward
    assert com["margin_minutes"] == round((deadline - arrival).total_seconds() / 60, 1) == 18.0
    assert com["available"] and com["risk_basis"].startswith("heuristic") and com["calibrated"] is False


def test_heuristic_only_dedup_uses_margin_step():
    w = Notified("warning", None, 10.0)
    assert not should_alert(w, Notified("warning", None, 0.0))
    assert should_alert(w, Notified("warning", None, -5.0))
    assert should_alert(w, Notified("critical", None, 9.0))
    assert not should_alert(Notified("warning", 25, 10.0), Notified("warning", 30, -50.0))
    store = AlertStore(margin_step_min=15)
    assert len(store.evaluate("s", Notified("warning", None, 10.0), "m", T21)[0]) == 1
    assert store.evaluate("s", Notified("warning", None, 5.0), "m", T21)[0] == []
    assert len(store.evaluate("s", Notified("warning", None, -6.0), "m", T21)[0]) == 1


def test_parser_exposes_halts_provider_position_and_separate_delays():
    import json
    raw = json.loads((FIXTURES / "railradar_live_12003_inprogress_20261218.json").read_text("utf-8"))
    s = parse_live_status(raw, "12003", D)
    assert s.run_state == "running" and s.position_station_code == "DAR" and s.position_delay_min == 16
    assert (s.last_station_code, s.delay_min, s.delay_basis) == ("ALJN", 26.0, "departure")
    assert (s.arrival_delay_min, s.departure_delay_min) == (24.0, 26.0)  # arrival delay kept for ML consistency
    gz = next(h for h in s.halts if h.code == "GZB")
    assert gz.provenance == "predicted" and not gz.departed and gz.dep.isoformat().startswith("2026-12-18T21:48")
