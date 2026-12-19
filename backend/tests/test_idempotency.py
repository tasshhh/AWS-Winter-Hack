"""Idempotent tracking creation: a retried 'Start tracking' (lost response, double click, second tab) returns the
session the first attempt created instead of starting another one."""
import asyncio
import tempfile
from datetime import datetime, timedelta

import boto3
import httpx
import pytest
from fastapi.testclient import TestClient
from moto import mock_aws

from app.config import Settings
from app.deps import build_services
from app.errors import ProviderUnavailable
from app.main import create_app
from app.providers.base import Provenance, RunStatus, Sourced
from app.registry import Registry
from app.storage.dynamo import TABLE_SPEC, get_table
from app.timeutil import IST

NOW = datetime(2026, 12, 18, 12, 0, tzinfo=IST)
D = NOW.date()
BODY = {"train_number": "12004", "origin_date": "2026-12-18", "boarding_station": "NDLS",
        "destination_station": "CNB"}
KEY = "start-tracking-0001-abcdef"


class Rail:
    def __init__(self, fail=False, delay=0.0):
        self.calls, self.fail, self.delay = 0, fail, delay

    async def get_run_status(self, n, d, replay=None):
        self.calls += 1
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.fail:
            raise ProviderUnavailable("down")
        s = RunStatus(n, d, "GZB", NOW - timedelta(minutes=80), 40.0, NOW - timedelta(minutes=2),
                      arrival_delay_min=40.0, departure_delay_min=40.0, delay_basis="arrival")
        return Sourced(s, Provenance("live", "test", "fetched", NOW, NOW))


def make(rail=None, table=None):
    kw = {"storage": "dynamodb", "dynamodb_table": "idem"} if table is not None else {}
    settings = Settings(data_mode="live_baseline", cache_dir=tempfile.mkdtemp(prefix="fog-test-"), **kw)
    services = build_services(settings, rail=rail or Rail(), registry=Registry(), clock=lambda: NOW, table=table)
    return TestClient(create_app(services), raise_server_exceptions=False), services


def post(c, body=BODY, key=KEY):
    return c.post("/api/v1/tracking", json=body, headers={"Idempotency-Key": key} if key else {})


def test_retry_with_the_same_key_returns_the_existing_session_and_creates_no_second_one():
    c, services = make()
    first = post(c).json()
    again = post(c).json()  # the first response was "lost"
    assert again["session_id"] == first["session_id"]
    assert first["new_session"] is True and first["replayed"] is False
    assert again["new_session"] is False and again["replayed"] is True
    assert len(services.tracking._data) == 1 and again["assessment"]["supported"] is True
    assert post(c).json()["session_id"] == first["session_id"]  # and a third time


def test_without_a_key_behaviour_is_unchanged_each_post_is_a_new_session():
    c, services = make()
    assert post(c, key=None).json()["session_id"] != post(c, key=None).json()["session_id"]
    assert len(services.tracking._data) == 2


def test_different_keys_are_different_operations():
    c, services = make()
    assert post(c, key="start-tracking-0001-abcdef").json()["session_id"] != post(c, key="start-tracking-0002-abcdef").json()["session_id"]
    assert len(services.tracking._data) == 2


def test_the_same_key_with_a_different_request_is_rejected_not_replayed():
    c, services = make()
    post(c)
    r = post(c, {**BODY, "destination_station": "ALJN"})
    assert r.status_code == 409 and r.json()["error"]["code"] == "idempotency_key_conflict"
    assert len(services.tracking._data) == 1


@pytest.mark.parametrize("key", ["short", "has spaces in the key!!", "x" * 129])
def test_malformed_keys_are_a_validation_error_not_a_server_error(key):
    c, services = make()
    r = post(c, key=key)
    assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_request"
    assert services.tracking._data == {}


def test_a_failed_first_attempt_does_not_poison_the_key():
    rail = Rail(fail=True)
    c, services = make(rail)
    assert post(c).status_code == 503 and services.tracking._data == {}
    rail.fail = False
    ok = post(c)  # the user retries with the SAME key after the 503
    assert ok.status_code == 200 and ok.json()["new_session"] is True and len(services.tracking._data) == 1
    assert post(c).json()["session_id"] == ok.json()["session_id"]  # and now it replays


def test_a_retry_after_the_session_was_stopped_starts_a_fresh_session():
    c, services = make()
    first = post(c).json()
    assert c.delete(f"/api/v1/tracking/{first['session_id']}").status_code == 204
    second = post(c).json()
    assert second["session_id"] != first["session_id"] and second["new_session"] is True
    assert len(services.tracking._data) == 1


def test_simultaneous_identical_requests_create_exactly_one_session():
    rail = Rail(delay=0.05)
    c, services = make(rail)
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda _: post(c), range(8)))
    assert all(r.status_code == 200 for r in results)
    assert len({r.json()["session_id"] for r in results}) == 1
    assert len(services.tracking._data) == 1
    assert sum(r.json()["new_session"] for r in results) == 1


def test_cors_allows_the_idempotency_header():
    c, _ = make()
    h = c.options("/api/v1/tracking", headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST",
                                               "Access-Control-Request-Headers": "idempotency-key,content-type"})
    assert h.status_code == 200 and "idempotency-key" in h.headers["access-control-allow-headers"].lower()


# ---- DynamoDB ----------------------------------------------------------------------------------------------
@pytest.fixture
def table(monkeypatch):
    for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"):
        monkeypatch.setenv(k, "testing")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "ap-south-1")
    with mock_aws():
        boto3.client("dynamodb", region_name="ap-south-1").create_table(TableName="idem", **TABLE_SPEC)
        yield get_table("idem", "ap-south-1")


def test_dynamodb_retry_returns_the_existing_session_across_cold_starts(table):
    c1, s1 = make(table=table)
    first = post(c1).json()
    c2, s2 = make(table=table)  # a different Lambda instance with nothing in memory
    again = post(c2).json()
    assert again["session_id"] == first["session_id"] and again["replayed"] is True
    assert len(s2.tracking.list_active()) == 1


def test_dynamodb_key_claim_is_atomic_for_simultaneous_claims(table):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    guard, client = threading.RLock(), table.meta.client  # moto is not thread-safe; each call stays atomic

    def serialised(fn):
        def wrapper(*a, **kw):
            with guard:
                return fn(*a, **kw)
        return wrapper

    for name in ("put_item", "get_item", "update_item", "delete_item", "query", "transact_write_items"):
        setattr(client, name, serialised(getattr(client, name)))
    _, services = make(table=table)
    store = services.tracking
    exp = NOW + timedelta(hours=24)
    with ThreadPoolExecutor(10) as pool:
        outcomes = list(pool.map(lambda i: store.claim_key("k" * 20, "fp", f"trk_{i}", exp), range(10)))
    assert sum(o[0] for o in outcomes) == 1
    assert len({o[1] for o in outcomes}) == 1  # everyone learns the same winner


def test_dynamodb_failed_first_attempt_leaves_no_session_and_the_key_is_reusable(table):
    rail = Rail(fail=True)
    c, services = make(rail, table=table)
    assert post(c).status_code == 503 and services.tracking.list_active() == []
    rail.fail = False
    ok = post(c)
    assert ok.status_code == 200 and len(services.tracking.list_active()) == 1