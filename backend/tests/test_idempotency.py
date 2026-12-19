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
    def __init__(self, fail=False, delay=0.0, done=False):
        self.calls, self.fail, self.delay, self.done = 0, fail, delay, done

    async def get_run_status(self, n, d, replay=None):
        self.calls += 1
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.fail:
            raise ProviderUnavailable("down")
        if self.done:
            from app.providers.base import HaltInfo

            cnb = HaltInfo("CNB", "CNB", NOW - timedelta(minutes=10), None, NOW - timedelta(minutes=5), None, "observed", False)
            s = RunStatus(n, d, "CNB", NOW - timedelta(minutes=5), 0.0, NOW - timedelta(minutes=1), halts=(cnb,),
                          arrival_delay_min=0.0, departure_delay_min=0.0, delay_basis="arrival")
        else:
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


def test_a_failed_first_attempt_does_not_poison_the_key():  # noqa: E501
    rail = Rail(fail=True)
    c, services = make(rail)
    assert post(c).status_code == 503 and services.tracking._data == {}
    rail.fail = False
    ok = post(c)  # the user retries with the SAME key after the 503
    assert ok.status_code == 200 and ok.json()["new_session"] is True and len(services.tracking._data) == 1
    assert post(c).json()["session_id"] == ok.json()["session_id"]  # and now it replays


def test_a_delayed_retry_cannot_restart_a_stopped_session():
    c, services = make()
    first = post(c).json()
    assert c.delete(f"/api/v1/tracking/{first['session_id']}").status_code == 204
    r = post(c)  # an earlier request is retried after the passenger stopped tracking
    assert r.status_code == 409 and r.json()["error"]["code"] == "tracking_stopped"
    assert services.tracking.list_active() == [] and services.tracking._data == {}
    # a genuinely new journey uses a new key and works
    fresh = post(c, key="start-tracking-0002-abcdef")
    assert fresh.status_code == 200 and fresh.json()["session_id"] != first["session_id"]


def test_stopping_before_the_first_response_arrives_is_also_final():
    c, services = make()
    first = post(c).json()
    c.delete(f"/api/v1/tracking/{first['session_id']}")
    c.delete(f"/api/v1/tracking/{first['session_id']}")  # idempotent
    assert post(c).status_code == 409 and services.tracking.list_active() == []


def test_a_retry_after_the_journey_finished_reports_the_result_and_does_not_restart():
    c, services = make(Rail(done=True))
    first = post(c).json()
    assert first["monitoring"]["state"] == "final" and first["monitoring"]["session_closed"] is True
    again = post(c)
    assert again.status_code == 200 and again.json()["monitoring"]["state"] == "final"
    assert again.json()["replayed"] is True and services.tracking.list_active() == []


# ---- A: a slow original request must not be able to delete the session a retry relies on ----------------------
def test_retry_during_a_slow_first_attempt_waits_and_gets_the_same_session():
    rail = Rail(delay=0.6)
    c, services = make(rail)
    from concurrent.futures import ThreadPoolExecutor
    import time

    with ThreadPoolExecutor(2) as pool:
        f1 = pool.submit(post, c)
        time.sleep(0.15)
        f2 = pool.submit(post, c)  # the passenger retries while the first is still running
        r1, r2 = f1.result(), f2.result()
    assert r1.status_code == 200 and r2.status_code == 200
    assert r1.json()["session_id"] == r2.json()["session_id"]
    assert len(services.tracking.list_active()) == 1
    assert c.get(f"/api/v1/tracking/{r1.json()['session_id']}").status_code == 200  # still tracked


class Gate(Rail):
    """First call blocks until released, then fails; later calls succeed."""

    def __init__(self):
        super().__init__()
        import threading

        self.release = threading.Event()

    async def get_run_status(self, n, d, replay=None):
        self.calls += 1
        if self.calls == 1:
            while not self.release.is_set():
                await asyncio.sleep(0.01)
            raise ProviderUnavailable("late failure")
        return await Rail.get_run_status(self, n, d, replay)


def test_original_request_failing_late_cannot_delete_the_session_a_retry_created():
    from concurrent.futures import ThreadPoolExecutor
    import time

    clock = {"v": NOW}
    gate = Gate()
    settings = Settings(data_mode="live_baseline", cache_dir=tempfile.mkdtemp(prefix="fog-test-"))
    services = build_services(settings, rail=gate, registry=Registry(), clock=lambda: clock["v"])
    c = TestClient(create_app(services), raise_server_exceptions=False)
    with ThreadPoolExecutor(2) as pool:
        original = pool.submit(post, c)
        while gate.calls < 1:
            time.sleep(0.01)
        clock["v"] = NOW + timedelta(seconds=120)  # the original's lease runs out while it is still stuck
        retry = post(c)  # takes the key over and succeeds
        assert retry.status_code == 200 and retry.json()["new_session"] is True
        gate.release.set()  # NOW the original fails
        orig = original.result()
    assert orig.status_code == 503
    sid = retry.json()["session_id"]
    assert [r.session_id for r in services.tracking.list_active()] == [sid]  # the retry's session survived
    assert c.get(f"/api/v1/tracking/{sid}").status_code == 200
    assert post(c).json()["session_id"] == sid  # and the key still points at it


def test_original_request_succeeding_after_losing_the_lease_does_not_create_a_second_session():
    from app.tracking import TrackingStore

    clock = {"v": NOW}
    store = TrackingStore(lambda: clock["v"])
    from app.schemas import PredictionRequest

    req = PredictionRequest(**BODY)
    a = store.begin("k" * 20, "fp", req)
    clock["v"] = NOW + timedelta(seconds=120)
    b = store.begin("k" * 20, "fp", req)  # takeover after the lease
    assert a.kind == "created" and b.kind == "created" and a.record.session_id != b.record.session_id
    assert store.confirm("k" * 20, a.record.session_id) is False  # the stale owner cannot confirm
    store.fail("k" * 20, a.record.session_id)  # ...nor fail the new owner's claim
    assert store.confirm("k" * 20, b.record.session_id) is True
    assert [r.session_id for r in store.list_active()] == [b.record.session_id]


# ---- B: a database error while registering the session must not leave one behind --------------------------------
def test_error_while_confirming_the_session_leaves_nothing_active_and_the_key_reusable():
    c, services = make()
    real = services.tracking.confirm

    def boom(*a, **k):
        raise RuntimeError("database error")

    services.tracking.confirm = boom
    assert post(c).status_code == 500
    assert services.tracking.list_active() == [] and services.tracking._data == {}
    services.tracking.confirm = real
    ok = post(c)  # the same key works again
    assert ok.status_code == 200 and len(services.tracking.list_active()) == 1


def test_unconfirmed_sessions_are_invisible_to_refresh_and_monitoring():
    from app.tracking import TrackingStore
    from app.schemas import PredictionRequest

    store = TrackingStore(lambda: NOW)
    begun = store.begin("k" * 20, "fp", PredictionRequest(**BODY))
    assert store.get(begun.record.session_id) is None and store.list_active() == []


def test_dynamodb_database_errors_leave_no_session_at_any_step(table):
    c, services = make(table=table)
    client = table.meta.client
    real_tx = client.transact_write_items

    def boom(**kw):
        raise RuntimeError("dynamodb unavailable")

    client.transact_write_items = boom  # registering/confirming the session fails
    assert post(c).status_code == 500
    client.transact_write_items = real_tx
    assert services.tracking.list_active() == []
    assert table.query(KeyConditionExpression="pk = :p", ExpressionAttributeValues={":p": "ACTIVE"})["Items"] == []
    ok = post(c)  # the key is not poisoned
    assert ok.status_code == 200 and len(services.tracking.list_active()) == 1

    real_put = table.put_item

    def boom_put(**kw):
        raise RuntimeError("dynamodb unavailable")

    table.put_item = boom_put  # claiming the key fails
    assert post(c, key="start-tracking-0009-abcdef").status_code == 500
    table.put_item = real_put
    assert len(services.tracking.list_active()) == 1  # only the earlier, genuine session


def test_dynamodb_stopped_session_cannot_be_restarted_by_a_retry_from_another_instance(table):
    c1, s1 = make(table=table)
    first = post(c1).json()
    assert c1.delete(f"/api/v1/tracking/{first['session_id']}").status_code == 204
    c2, s2 = make(table=table)
    r = post(c2)
    assert r.status_code == 409 and r.json()["error"]["code"] == "tracking_stopped"
    assert s2.tracking.list_active() == []
    assert post(c2, key="start-tracking-0002-abcdef").status_code == 200


def test_dynamodb_lease_takeover_and_stale_owner(table):
    clock = {"v": NOW}
    _, services = make(table=table)
    store = type(services.tracking)(table, lambda: clock["v"])
    from app.schemas import PredictionRequest

    req = PredictionRequest(**BODY)
    a = store.begin("k" * 20, "fp", req)
    assert store.begin("k" * 20, "fp", req).kind == "in_progress"  # lease still valid: the retry must wait
    clock["v"] = NOW + timedelta(seconds=120)
    b = store.begin("k" * 20, "fp", req)
    assert a.kind == "created" and b.kind == "created"
    assert store.confirm("k" * 20, a.record.session_id) is False
    store.fail("k" * 20, a.record.session_id)
    assert store.confirm("k" * 20, b.record.session_id) is True
    assert [r.session_id for r in store.list_active()] == [b.record.session_id]
    assert store.stop(b.record.session_id) is True
    assert store.begin("k" * 20, "fp", req).kind == "stopped" and store.list_active() == []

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


def test_dynamodb_key_claim_is_atomic_for_simultaneous_attempts(table):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from app.schemas import PredictionRequest

    guard, client = threading.RLock(), table.meta.client  # moto is not thread-safe; each call stays atomic

    def serialised(fn):
        def wrapper(*a, **kw):
            with guard:
                return fn(*a, **kw)
        return wrapper

    for name in ("put_item", "get_item", "update_item", "delete_item", "query", "transact_write_items"):
        setattr(client, name, serialised(getattr(client, name)))
    _, services = make(table=table)
    store, req = services.tracking, PredictionRequest(**BODY)
    with ThreadPoolExecutor(10) as pool:
        outcomes = list(pool.map(lambda _: store.begin("k" * 20, "fp", req), range(10)))
    assert sum(o.kind == "created" for o in outcomes) == 1  # exactly one attempt owns the key
    assert all(o.kind in ("created", "in_progress") for o in outcomes)

def test_dynamodb_failed_first_attempt_leaves_no_session_and_the_key_is_reusable(table):
    rail = Rail(fail=True)
    c, services = make(rail, table=table)
    assert post(c).status_code == 503 and services.tracking.list_active() == []
    rail.fail = False
    ok = post(c)
    assert ok.status_code == 200 and len(services.tracking.list_active()) == 1

# ---- the expiry reported to the frontend is the real 24 h session expiry, not the 90 s creation lease ---------------
def _expiry_checks(c, services):
    first = post(c).json()
    assert datetime.fromisoformat(first["expires_at"]) == NOW + timedelta(hours=24)  # 12:00 -> 12:00 tomorrow
    assert datetime.fromisoformat(first["created_at"]) == NOW
    refreshed = c.get(f"/api/v1/tracking/{first['session_id']}").json()
    assert datetime.fromisoformat(refreshed["expires_at"]) == NOW + timedelta(hours=24)
    retry = post(c).json()
    assert retry["replayed"] is True and datetime.fromisoformat(retry["expires_at"]) == NOW + timedelta(hours=24)
    stored = services.tracking.get(first["session_id"], touch=False)
    assert stored.expires_at == NOW + timedelta(hours=24)


def test_expiry_returned_on_keyed_creation_is_24_hours_not_the_lease():
    _expiry_checks(*make())


def test_expiry_returned_on_keyed_creation_is_24_hours_in_dynamodb(table):
    _expiry_checks(*make(table=table))


def test_expiry_without_a_key_is_unchanged():
    c, _ = make()
    assert datetime.fromisoformat(post(c, key=None).json()["expires_at"]) == NOW + timedelta(hours=24)