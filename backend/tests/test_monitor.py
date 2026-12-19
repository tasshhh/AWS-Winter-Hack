"""The 10-minute background monitor and the Lambda entry points (offline: moto + fakes, no AWS, no railway)."""
import asyncio
import json
import tempfile
from datetime import datetime, timedelta

import boto3
import pytest
from fastapi.testclient import TestClient
from moto import mock_aws

from app.config import Settings
from app.deps import build_services
from app.errors import ProviderUnavailable, QuotaExhausted
from app.main import create_app
from app.monitor import run_monitor
from app.providers.base import HaltInfo, Provenance, RunStatus, Sourced
from app.registry import Registry
from app.storage.dynamo import TABLE_SPEC, get_table
from app.timeutil import IST

NOW = datetime(2026, 12, 18, 12, 0, tzinfo=IST)
D = NOW.date()
BODY = {"train_number": "12004", "origin_date": "2026-12-18", "boarding_station": "NDLS",
        "destination_station": "CNB",
        "commitment": {"type": "personal", "date": "2026-12-18", "time": "16:00", "buffer_minutes": 15, "priority": 3}}


class Rail:
    def __init__(self, delay=10.0, done=False):
        self.delay, self.done, self.calls, self.error = delay, done, 0, None

    async def get_run_status(self, n, d, replay=None):
        self.calls += 1
        if self.error:
            raise self.error
        if self.done:
            cnb = HaltInfo("CNB", "CNB", NOW - timedelta(minutes=10), None, NOW - timedelta(minutes=5), None, "observed", False)
            s = RunStatus(n, d, "CNB", NOW - timedelta(minutes=5), 0.0, NOW - timedelta(minutes=1), halts=(cnb,),
                          arrival_delay_min=0.0, departure_delay_min=0.0, delay_basis="arrival")
        else:
            s = RunStatus(n, d, "GZB", NOW - timedelta(minutes=80), self.delay, NOW - timedelta(minutes=2),
                          arrival_delay_min=self.delay, departure_delay_min=self.delay, delay_basis="arrival")
        return Sourced(s, Provenance("live", "test", "fetched", NOW, NOW))


def make(rail=None, clock=None, table=None, **kw):
    extra = {"storage": "dynamodb", "dynamodb_table": "mon"} if table is not None else {}
    settings = Settings(data_mode="live_baseline", cache_dir=tempfile.mkdtemp(prefix="fog-test-"), **extra, **kw)
    services = build_services(settings, rail=rail or Rail(), registry=Registry(), clock=clock or (lambda: NOW),
                              table=table)
    return TestClient(create_app(services), raise_server_exceptions=False), services


def start(c, body=BODY):
    r = c.post("/api/v1/tracking", json=body)
    assert r.status_code == 200, r.text
    return r.json()


def test_monitor_reassesses_every_active_session_and_stores_alerts_per_session():
    rail = Rail(delay=0.0)
    c, services = make(rail)
    a = start(c)  # on time: no alert yet
    b = start(c, {**BODY, "commitment": {**BODY["commitment"], "time": "20:00"}})  # a much later commitment
    assert a["assessment"]["alerts"]["new"] == []
    rail.delay = 90.0  # the train gets badly delayed while nobody has the app open
    summary = asyncio.run(run_monitor(services))
    assert summary["sessions"] == 2 and summary["assessed"] == 2 and summary["errors"] == 0
    assert summary["alerts_raised"] >= 1
    # each passenger sees only their own session's alerts when they next open the app
    ra = c.get(f"/api/v1/tracking/{a['session_id']}").json()["assessment"]["alerts"]
    rb = c.get(f"/api/v1/tracking/{b['session_id']}").json()["assessment"]["alerts"]
    assert ra["tracking_session"] == a["session_id"] and rb["tracking_session"] == b["session_id"]
    assert len(ra["recent"]) >= 1 and ra["new"] == []  # raised by the monitor earlier, deduplicated now
    assert rb["recent"] == []  # passenger B is not at risk and never sees A's alert


def test_monitor_does_not_extend_create_or_delete_sessions():
    c, services = make()
    s = start(c)
    before = services.tracking.get(s["session_id"], touch=False).expires_at
    asyncio.run(run_monitor(services))
    assert services.tracking.get(s["session_id"], touch=False).expires_at == before
    assert len(services.tracking.list_active()) == 1


def test_monitor_marks_finished_journeys_and_stops_requesting_railway_data_for_them():
    rail = Rail()
    c, services = make(rail)
    s = start(c, {k: v for k, v in BODY.items() if k != "commitment"})
    assert s["monitoring"]["state"] == "active"
    rail.done = True  # the train reaches its destination
    first = asyncio.run(run_monitor(services))
    assert first["became_final"] == 1
    calls = rail.calls
    second = asyncio.run(run_monitor(services))
    assert second["already_final"] == 1 and second["assessed"] == 0 and rail.calls == calls  # no more requests
    result = c.get(f"/api/v1/tracking/{s['session_id']}").json()  # the passenger still gets the final result
    assert result["monitoring"]["state"] == "final" and result["assessment"]["destination"]["actual_arrival"]
    assert c.get(f"/api/v1/tracking/{s['session_id']}").status_code == 404  # then it closes


def test_one_failing_session_does_not_stop_the_others_and_quota_refusals_are_counted():
    rail = Rail()
    c, services = make(rail)
    for _ in range(3):
        start(c)
    real = services.rail.get_run_status
    n = {"i": 0}

    async def flaky(train, day, replay=None):  # exactly the first session's lookup fails
        n["i"] += 1
        if n["i"] == 1:
            raise ProviderUnavailable("down")
        return await real(train, day, replay)

    services.rail.get_run_status = flaky
    s1 = asyncio.run(run_monitor(services))
    assert s1["errors"] == 1 and s1["assessed"] == 2  # one failure never stops the other two
    services.rail.get_run_status = real
    rail.error = QuotaExhausted("budget")
    s2 = asyncio.run(run_monitor(services))
    assert s2["sessions"] == 3 and s2["assessed"] + s2["errors"] + s2["quota_refusals"] == 3


def test_identical_runs_share_one_cache_entry_in_a_monitor_pass(table_unused=None):
    import httpx
    from app.cache import CachedFetcher, MemoryCache
    from app.providers.railradar import RailRadarProvider
    from app.providers.railradar_parser import parse_live_status
    from app.quota import QuotaTracker
    import json
    from pathlib import Path

    raw = json.loads((Path(__file__).parent / "fixtures" / "railradar_live_12004_20261218.json").read_text("utf-8"))
    hits = []

    def handler(request):
        hits.append(1)
        return httpx.Response(200, json=raw)

    c, services = make(Rail())
    services.registry = Registry.from_files()  # the recording uses the provider's station codes (LJN)
    services.rail = RailRadarProvider("k", CachedFetcher(MemoryCache(), lambda: NOW),
                                      QuotaTracker(500, 0, "demo", None, lambda: NOW),
                                      300, parse_live_status, transport=httpx.MockTransport(handler))
    services.clock = lambda: NOW + timedelta(hours=1, minutes=10)  # after the recorded run's last update
    for _ in range(5):
        start(c)
    hits.clear()
    asyncio.run(run_monitor(services))
    assert len(hits) <= 1  # five passengers on the same run share one railway request


def test_a_database_failure_marking_one_session_final_does_not_stop_the_rest_of_the_pass():
    rail = Rail()
    c, services = make(rail)
    body = {k: v for k, v in BODY.items() if k != "commitment"}
    ids = [start(c, body)["session_id"] for _ in range(3)]
    rail.done = True  # every journey is now final
    real = services.tracking.mark_monitor_final
    victim = services.tracking.list_active()[0].session_id  # whichever the monitor meets first

    def flaky(session_id, value=True):
        if session_id == victim:
            raise RuntimeError("database unavailable")
        return real(session_id, value)

    services.tracking.mark_monitor_final = flaky
    summary = asyncio.run(run_monitor(services))  # must not raise
    assert summary["assessed"] == 3 and summary["errors"] == 1 and summary["became_final"] == 2
    marked = {r.session_id: r.monitor_final for r in services.tracking.list_active()}
    assert marked[victim] is False and sum(marked.values()) == 2  # everyone else was still processed
    # the next pass retries the affected session and succeeds once the database is back
    services.tracking.mark_monitor_final = real
    again = asyncio.run(run_monitor(services))
    assert again["became_final"] == 1 and again["already_final"] == 2 and again["errors"] == 0
    assert all(r.monitor_final for r in services.tracking.list_active()) and len(ids) == 3


def test_limits_and_time_budget_are_respected():
    rail = Rail()
    c, services = make(rail)
    for _ in range(4):
        start(c)
    limited = asyncio.run(run_monitor(services, max_sessions=2))
    assert limited["assessed"] == 2 and limited["skipped_over_limit"] == 2
    out_of_time = asyncio.run(run_monitor(services, budget_s=-1))
    assert out_of_time["assessed"] == 0 and out_of_time["skipped_over_budget"] == 4


def test_a_session_expired_before_the_pass_is_not_assessed():
    clock = {"v": NOW}
    rail = Rail()
    c, services = make(rail, clock=lambda: clock["v"])
    start(c)
    clock["v"] = NOW + timedelta(hours=25)
    summary = asyncio.run(run_monitor(services))
    assert summary["sessions"] == 0 and summary["assessed"] == 0


# ---- DynamoDB + Lambda entry points ---------------------------------------------------------------------------------
@pytest.fixture
def table(monkeypatch):
    for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"):
        monkeypatch.setenv(k, "testing")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "ap-south-1")
    with mock_aws():
        boto3.client("dynamodb", region_name="ap-south-1").create_table(TableName="mon", **TABLE_SPEC)
        yield get_table("mon", "ap-south-1")


def test_monitor_on_dynamodb_marks_final_without_reviving_deleted_sessions(table):
    rail = Rail()
    c, services = make(rail, table=table)
    s = start(c, {k: v for k, v in BODY.items() if k != "commitment"})
    gone = start(c, {k: v for k, v in BODY.items() if k != "commitment"})
    c.delete(f"/api/v1/tracking/{gone['session_id']}")
    rail.done = True
    summary = asyncio.run(run_monitor(services))
    assert summary["sessions"] == 1 and summary["became_final"] == 1
    assert services.tracking.get(s["session_id"], touch=False).monitor_final is True
    services.tracking.mark_monitor_final(gone["session_id"])  # a late mark on a deleted session...
    assert services.tracking.get(gone["session_id"], touch=False) is None  # ...does not bring it back
    assert all(r.session_id != gone["session_id"] for r in services.tracking.list_active())


def test_lambda_monitor_handler_runs_a_pass_and_returns_a_summary(table, monkeypatch):
    import app.lambda_monitor as lm

    rail = Rail()
    c, services = make(rail, table=table)
    start(c)
    monkeypatch.setattr(lm, "_services", services)

    class Ctx:
        def get_remaining_time_in_millis(self):
            return 60_000

    out = lm.handler({"source": "aws.events"}, Ctx())
    assert out["sessions"] == 1 and out["assessed"] == 1 and out["data_mode"] == "live_baseline"
    json.dumps(out)  # serialisable


def test_lambda_api_handler_serves_a_request_through_api_gateway_event_format(monkeypatch):
    import app.lambda_api as la

    monkeypatch.setenv("FOG_DATA_MODE", "fixture")
    monkeypatch.setattr(la, "_handler", None)
    event = {"version": "2.0", "routeKey": "$default", "rawPath": "/health", "rawQueryString": "", "headers": {},
             "requestContext": {"http": {"method": "GET", "path": "/health", "sourceIp": "127.0.0.1",
                                         "protocol": "HTTP/1.1", "userAgent": "t"}, "stage": "$default"},
             "isBase64Encoded": False}
    out = la.handler(event, None)
    assert out["statusCode"] == 200 and json.loads(out["body"])["status"] == "ok"
