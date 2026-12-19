"""DynamoDB storage tests. They run against moto (an in-process fake of AWS): no network, no AWS account, no cost."""
import asyncio
import os
import tempfile
from datetime import datetime, timedelta

import boto3
import pytest
from moto import mock_aws

from pathlib import Path

import httpx

from app.cache import CacheRecord, CachedFetcher
from app.errors import ProviderRateLimited, ProviderUnavailable, QuotaExhausted
from app.providers.railradar import RailRadarProvider, _retry_after_s
from app.providers.railradar_parser import parse_live_status
from app.config import Settings
from app.deps import build_services
from app.quota import QuotaTracker, period_start
from app.risk import Notified
from app.schemas import PredictionRequest
from app.storage.dynamo import (
    TABLE_SPEC, DynamoAlertStore, DynamoCacheBackend, DynamoLock, DynamoQuotaStore, DynamoTrackingStore, get_table,
    item_size_bytes, read_units, write_units,
)
from app.timeutil import IST

NOW = datetime(2026, 12, 18, 12, 0, tzinfo=IST)
FIXTURES = Path(__file__).parent / "fixtures"
REQ = {"train_number": "12004", "boarding_date": "2026-12-18", "boarding_station": "NDLS",
       "destination_station": "CNB"}


@pytest.fixture(autouse=True)
def fake_aws(monkeypatch):
    for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
        monkeypatch.setenv(k, "testing")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "ap-south-1")
    with mock_aws():
        yield


@pytest.fixture
def table():
    boto3.client("dynamodb", region_name="ap-south-1").create_table(TableName="fog-test", **TABLE_SPEC)
    table = get_table("fog-test", "ap-south-1")
    # moto is not thread-safe; real DynamoDB serialises conditional writes per item. Serialise each individual
    # call (the interleaving BETWEEN calls, which is what the concurrency tests exercise, stays real).
    import threading

    guard, client = threading.RLock(), table.meta.client

    def serialised(fn):
        def wrapper(*a, **kw):
            with guard:
                return fn(*a, **kw)
        return wrapper

    for name in ("put_item", "get_item", "update_item", "delete_item", "query", "transact_write_items"):
        setattr(client, name, serialised(getattr(client, name)))
    return table


def test_table_spec_stays_inside_the_always_free_allowance():
    assert TABLE_SPEC["BillingMode"] == "PROVISIONED"
    cap = TABLE_SPEC["ProvisionedThroughput"]
    assert cap["ReadCapacityUnits"] <= 25 and cap["WriteCapacityUnits"] <= 25  # free tier: 25 RCU / 25 WCU


# ---- cache ---------------------------------------------------------------------------------------------
def test_dynamo_cache_serves_fresh_expires_and_falls_back_to_stale(table):
    clock = {"v": NOW}
    fetcher = CachedFetcher(DynamoCacheBackend(table), lambda: clock["v"], DynamoLock(table, lambda: clock["v"]))
    calls = []

    async def fetch():
        calls.append(1)
        return {"delay": 12.5, "nested": [1, 2]}  # floats survive (stored as JSON text)

    async def go():
        a = await fetcher.get("run:12004:2026-12-18", 300, fetch, source="t")
        b = await fetcher.get("run:12004:2026-12-18", 300, fetch, source="t")
        clock["v"] = NOW + timedelta(seconds=301)
        c = await fetcher.get("run:12004:2026-12-18", 300, fetch, source="t")
        return a, b, c

    a, b, c = asyncio.run(go())
    assert (a.freshness, b.freshness, c.freshness) == ("fetched", "fresh", "fetched") and len(calls) == 2
    assert b.value == {"delay": 12.5, "nested": [1, 2]}


def test_cache_is_shared_between_two_independent_clients(table):
    """Two Lambda instances = two fetchers over the same table: only one upstream call."""
    first, second = make_fetchers(table, 2, lambda: NOW)
    calls = []

    async def fetch():
        calls.append(1)
        return {"v": 1}

    async def go():
        await first.get("k", 300, fetch, source="t")
        return await second.get("k", 300, fetch, source="t")

    assert asyncio.run(go()).freshness == "fresh" and len(calls) == 1


def test_expired_cache_item_is_not_trusted_even_though_ttl_has_not_deleted_it(table):
    clock = {"v": NOW}
    backend = DynamoCacheBackend(table)
    fetcher = CachedFetcher(backend, lambda: clock["v"], DynamoLock(table, lambda: clock["v"]))

    async def fetch():
        return {"v": 1}

    async def go():
        await fetcher.get("k", 60, fetch, source="t")
        clock["v"] = NOW + timedelta(minutes=5)
        raw = await backend.get("k")
        return raw, await fetcher.get("k", 60, fetch, source="t")

    raw, result = asyncio.run(go())
    assert raw is not None  # still physically in the table...
    assert result.freshness == "fetched"  # ...but the code re-fetched because it had expired


# ---- quota ---------------------------------------------------------------------------------------------
PERIOD = "2026-12-17"


def tracker(table, limit=10, reserve=0, mode="demo", clock=lambda: NOW, **kw):
    return QuotaTracker(limit, reserve, mode, None, clock, store=DynamoQuotaStore(table), **kw)


def test_quota_counter_is_atomic_and_shared(table):
    a, b = tracker(table), tracker(table)
    for _ in range(3):
        a.reserve()
    for _ in range(4):
        b.reserve()
    assert a.status()["used"] == 7 and b.status()["used"] == 7 and a.status()["shared"] is True
    assert DynamoQuotaStore(table).get_used(PERIOD) == 7


def test_quota_exhaustion_is_enforced_atomically_across_concurrent_instances(table):
    """20 simultaneous reservations from 20 'Lambdas' against a limit of 8: exactly 8 succeed."""
    from concurrent.futures import ThreadPoolExecutor

    def attempt(_):
        try:
            tracker(table, limit=8).reserve()
            return True
        except Exception:
            return False

    with ThreadPoolExecutor(20) as pool:
        wins = sum(pool.map(attempt, range(20)))
    assert wins == 8 and DynamoQuotaStore(table).get_used(PERIOD) == 8


def test_reserve_floor_holds_back_the_demo_reserve_and_demo_mode_releases_it(table):
    q = tracker(table, limit=5, reserve=2, mode="development")
    for _ in range(3):
        q.reserve()
    with pytest.raises(Exception) as exc:
        q.reserve()
    assert "budget" in str(exc.value).lower()
    tracker(table, limit=5, reserve=2, mode="demo").reserve()  # the reserve is released in demo mode


def test_release_gives_back_one_and_never_goes_below_zero(table):
    q = tracker(table)
    p = q.reserve()
    q.release(p)
    q.release(p)  # nothing left to give back
    assert q.status()["used"] == 0


def test_provider_header_raises_but_never_lowers_the_count(table):
    q = tracker(table, limit=500)
    p = q.reserve()
    q.settle(p, provider_remaining=400)  # the provider says 100 used
    assert q.status()["used"] == 100
    q.settle(p, provider_remaining=499)  # a stale header must never lower it
    assert q.status()["used"] == 100


def test_seed_sets_a_fresh_counter_and_never_overwrites_a_higher_one(table):
    store = DynamoQuotaStore(table)
    fresh = tracker(table, limit=500, seed_used=6, seed_period=PERIOD)
    assert fresh.status()["used"] == 6
    for _ in range(4):
        fresh.reserve()  # 10 used
    restarted = tracker(table, limit=500, seed_used=6, seed_period=PERIOD)  # a cold start re-applies the seed
    assert restarted.status()["used"] == 10 and store.get_used(PERIOD) == 10
    # ...and a concurrent first start while others already spent more
    store.raise_to(PERIOD, 42, 0)
    assert tracker(table, limit=500, seed_used=6, seed_period=PERIOD).status()["used"] == 42


def test_seed_applies_only_to_its_own_billing_period(table):
    clock = {"v": datetime(2027, 1, 17, 9, 0, tzinfo=IST)}
    q = tracker(table, limit=500, clock=lambda: clock["v"], seed_used=6, seed_period=PERIOD)
    assert q.status()["used"] == 0 and q.status()["period_start"] == "2027-01-17"


def test_quota_follows_the_billing_period_in_dynamodb(table):
    clock = {"v": NOW}
    q = tracker(table, clock=lambda: clock["v"])
    q.reserve()
    clock["v"] = datetime(2027, 1, 16, 23, 59, tzinfo=IST)
    assert q.status()["used"] == 1 and q.status()["period_start"] == PERIOD
    clock["v"] = datetime(2027, 1, 17, 0, 0, tzinfo=IST)
    assert q.status()["used"] == 0 and q.status()["period_start"] == "2027-01-17"


def test_reset_day_is_configurable_and_validated(table):
    assert period_start(datetime(2027, 1, 20, tzinfo=IST), 25).isoformat() == "2026-12-25"
    with pytest.raises(ValueError):
        tracker(table, reset_day=31)


# ---- distributed fetch lock ------------------------------------------------------------------------------
def make_fetchers(table, n, clock, **kw):
    """n independent 'Lambda instances': separate fetchers/in-process state over the same table."""
    return [CachedFetcher(DynamoCacheBackend(table), clock, DynamoLock(table, clock), poll_s=0.01, **kw)
            for _ in range(n)]


def test_simultaneous_instances_make_one_upstream_call(table):
    fetchers, calls = make_fetchers(table, 10, lambda: NOW), []

    async def fetch():
        calls.append(1)
        await asyncio.sleep(0.15)
        return {"delay": 12}

    async def go():
        return await asyncio.gather(*[f.get("run:12004", 300, fetch, source="t") for f in fetchers])

    results = asyncio.run(go())
    assert len(calls) == 1 and all(r.value == {"delay": 12} for r in results)
    assert sorted(r.freshness for r in results).count("fetched") == 1


def test_failed_fetch_does_not_make_waiters_retry_and_falls_back_to_stale(table):
    clock = {"v": NOW}
    seed = CachedFetcher(DynamoCacheBackend(table), lambda: clock["v"], DynamoLock(table, lambda: clock["v"]))
    calls = []

    async def ok():
        return {"v": "old"}

    async def boom():
        calls.append(1)
        await asyncio.sleep(0.1)
        raise RuntimeError("provider down")

    async def go():
        await seed.get("k", 60, ok, source="t")
        clock["v"] = NOW + timedelta(minutes=5)  # now expired
        fs = make_fetchers(table, 6, lambda: clock["v"])
        return await asyncio.gather(*[f.get("k", 60, boom, source="t") for f in fs])

    results = asyncio.run(go())
    assert len(calls) == 1  # one failed upstream call, not six
    assert all(r.freshness == "stale" and r.value == {"v": "old"} for r in results)


def test_failed_fetch_without_stale_data_raises_for_everyone_with_one_call(table):
    fetchers, calls = make_fetchers(table, 5, lambda: NOW), []

    async def boom():
        calls.append(1)
        await asyncio.sleep(0.1)
        raise RuntimeError("down")

    async def go():
        return await asyncio.gather(*[f.get("k", 60, boom, source="t") for f in fetchers], return_exceptions=True)

    results = asyncio.run(go())
    assert len(calls) == 1 and all(isinstance(r, ProviderUnavailable) for r in results)


def test_crashed_lock_owner_is_replaced_after_expiry(table):
    clock = {"v": NOW}
    lock_a, lock_b = DynamoLock(table, lambda: clock["v"]), DynamoLock(table, lambda: clock["v"])

    async def go():
        assert await lock_a.acquire("k", "crashed-owner", 20) is True  # ...and then it never releases
        assert await lock_b.acquire("k", "other", 20) is False  # still held
        assert await lock_b.state("k") == "held"
        clock["v"] = NOW + timedelta(seconds=21)
        assert await lock_b.state("k") is None  # expired, although DynamoDB has not deleted the item
        assert await lock_b.acquire("k", "other", 20) is True  # takeover
        await lock_a.release("k", "crashed-owner")  # the stale owner waking up must not free the new owner's lock
        assert await lock_b.state("k") == "held"
        await lock_b.release("k", "other")
        assert await lock_b.state("k") is None

    asyncio.run(go())


def test_fetch_after_a_crashed_owner_goes_through_once_the_lock_expires(table):
    clock = {"v": NOW}
    asyncio.run(DynamoLock(table, lambda: clock["v"]).acquire("fetch:k", "crashed", 20))
    clock["v"] = NOW + timedelta(seconds=25)
    (f,) = make_fetchers(table, 1, lambda: clock["v"])

    async def fetch():
        return {"ok": 1}

    assert asyncio.run(f.get("k", 60, fetch, source="t")).freshness == "fetched"


def test_waiter_gives_up_with_a_clear_error_if_the_owner_never_finishes(table):
    asyncio.run(DynamoLock(table, lambda: NOW).acquire("fetch:k", "slow", 3600))
    (f,) = make_fetchers(table, 1, lambda: NOW, wait_s=0.2)

    async def fetch():
        raise AssertionError("must not fetch while another instance holds the lock")

    with pytest.raises(ProviderUnavailable):
        asyncio.run(f.get("k", 60, fetch, source="t"))


def test_quota_refusal_makes_no_request_and_leaves_no_failure_cooldown(table):
    q = tracker(table, limit=1, reserve=1, mode="development")  # nothing usable
    prov = RailRadarProvider("k", CachedFetcher(DynamoCacheBackend(table), lambda: NOW, DynamoLock(table, lambda: NOW)),
                             q, parser=lambda *a: None,
                             transport=httpx.MockTransport(lambda r: pytest.fail("request must not be sent")))
    with pytest.raises(QuotaExhausted):
        asyncio.run(prov.get_run_status("12004", NOW.date()))
    assert q.status()["used"] == 0
    assert asyncio.run(DynamoLock(table, lambda: NOW).state("fetch:railradar:live:12004:2026-12-18")) is None


def test_unreachable_provider_gives_the_reservation_back_but_http_errors_stay_counted(table):
    def unreachable(request):
        raise httpx.ConnectError("no route")

    q = tracker(table, limit=500)
    prov = RailRadarProvider("k", CachedFetcher(DynamoCacheBackend(table), lambda: NOW, DynamoLock(table, lambda: NOW)),
                             q, parser=lambda *a: None, transport=httpx.MockTransport(unreachable))
    with pytest.raises(ProviderUnavailable):
        asyncio.run(prov.get_run_status("12004", NOW.date()))
    assert q.status()["used"] == 0  # never reached the provider
    prov.fetcher.lock = DynamoLock(table, lambda: NOW + timedelta(minutes=1))  # skip the failure cooldown
    prov.fetcher.clock = lambda: NOW + timedelta(minutes=1)
    prov._transport = httpx.MockTransport(lambda r: httpx.Response(500, headers={"X-RateLimit-Remaining-Month": "480"}))
    with pytest.raises(ProviderUnavailable):
        asyncio.run(prov.get_run_status("12004", NOW.date()))
    assert q.status()["used"] == 20  # the provider counted it (its header says 20 used), so we do too


def test_concurrent_requests_cost_one_provider_request_end_to_end(table):
    hits = []

    def handler(req):
        hits.append(1)
        return httpx.Response(200, content=(FIXTURES / "railradar_live_12004_20261218.json").read_text("utf-8"),
                              headers={"X-RateLimit-Remaining-Month": "493"})

    day = NOW.date()
    provs = []
    for _ in range(8):  # eight Lambda instances
        q = tracker(table, limit=500)
        provs.append(RailRadarProvider(
            "k", CachedFetcher(DynamoCacheBackend(table), lambda: NOW, DynamoLock(table, lambda: NOW), poll_s=0.01),
            q, parser=parse_live_status, transport=httpx.MockTransport(handler)))

    async def go():
        return await asyncio.gather(*[p.get_run_status("12004", day) for p in provs])

    res = asyncio.run(go())
    assert len(hits) == 1 and all(r.value.train_number == "12004" for r in res)
    assert DynamoQuotaStore(table).get_used(PERIOD) == 7  # 1 reserved, then raised to the provider's own count


# ---- item sizes and capacity -----------------------------------------------------------------------------
def test_compressed_cache_items_are_small_and_round_trip(table):
    import json

    for name in ("railradar_live_12004_20261218.json", "railradar_live_12003_inprogress_20261218.json"):
        raw = json.loads((FIXTURES / name).read_text("utf-8"))
        rec = CacheRecord("railradar:live:12004:2026-12-18", raw, "railradar", NOW, NOW + timedelta(seconds=300),
                          "12004:2026-12-18")
        item = DynamoCacheBackend.build_item(rec)
        size = item_size_bytes(item)
        assert size < 8 * 1024, size  # a handful of KB, including every metadata attribute
        assert write_units(size) <= 8 and read_units(size) <= 2
        asyncio.run(DynamoCacheBackend(table).put(rec))
        assert asyncio.run(DynamoCacheBackend(table).get(rec.key)).value == raw  # lossless


def test_table_capacity_covers_the_planned_peak_load():
    """Planned peak: 15 tracked journeys every 10 minutes -> at most 15 provider fetches per 10 minutes
    (shared cache), each costing one cache write (<= 8 WCU) plus lock/quota writes (1 WCU each)."""
    cap = TABLE_SPEC["ProvisionedThroughput"]
    # fenced cache put (a transaction: 2x cost) + lock acquire + lock release + quota reserve + quota raise
    burst = 2 * 4 + 2 + 1 + 1 + 1 + 1
    assert burst <= cap["WriteCapacityUnits"] * 2  # DynamoDB bursts on 300 s of unused capacity
    assert burst * 15 / 600 < cap["WriteCapacityUnits"]  # sustained average is a fraction of provisioned

# ---- audit round 4: lock ownership, stale age, provider 429 ----------------------------------------------
def test_a_fetch_that_lost_its_lock_cannot_overwrite_newer_cached_data(table):
    clock = {"v": NOW}
    fa, fb = make_fetchers(table, 2, lambda: clock["v"])

    async def go():
        gate = asyncio.Event()

        async def slow():  # Lambda A: still fetching when its 20 s lock expires
            await gate.wait()
            return {"v": "old-from-A"}

        async def fast():
            return {"v": "new-from-B"}

        task_a = asyncio.ensure_future(fa.get("k", 60, slow, source="t"))
        await asyncio.sleep(0.1)  # A now holds the lock
        clock["v"] = NOW + timedelta(seconds=21)  # the lock has expired
        result_b = await fb.get("k", 60, fast, source="t")  # B takes over and stores newer data
        gate.set()
        result_a = await task_a
        return result_a, result_b, await DynamoCacheBackend(table).get("k")

    a, b, stored = asyncio.run(go())
    assert b.freshness == "fetched" and stored.value == {"v": "new-from-B"}
    assert a.value == {"v": "new-from-B"} and a.freshness == "fresh"  # A serves the newer result instead


def test_fenced_put_is_refused_atomically_for_a_stale_owner(table):
    from app.cache import Fence

    clock = {"v": NOW}
    lock = DynamoLock(table, lambda: clock["v"])
    backend = DynamoCacheBackend(table)

    def rec(v):
        return CacheRecord("k", {"v": v}, "t", clock["v"], clock["v"] + timedelta(seconds=60))

    def ms():
        return int(clock["v"].timestamp() * 1000)

    async def go():
        assert await lock.acquire("fetch:k", "A", 20)
        clock["v"] = NOW + timedelta(seconds=25)
        assert await lock.acquire("fetch:k", "B", 20)  # A's lock expired and B took over
        assert await backend.put(rec("A-late"), Fence("fetch:k", "A", ms())) is False  # not the owner any more
        assert await backend.get("k") is None  # nothing was written
        assert await backend.put(rec("B"), Fence("fetch:k", "B", ms())) is True
        await lock.release("fetch:k", "B")
        assert await backend.put(rec("A-later"), Fence("fetch:k", "A", ms())) is False  # lock gone entirely
        assert (await backend.get("k")).value == {"v": "B"}

    asyncio.run(go())


def test_expired_owner_with_the_lock_still_in_the_table_is_refused_by_expiry(table):
    from app.cache import Fence

    clock = {"v": NOW}
    lock, backend = DynamoLock(table, lambda: clock["v"]), DynamoCacheBackend(table)

    async def go():
        await lock.acquire("fetch:k", "A", 20)
        clock["v"] = NOW + timedelta(seconds=21)  # expired, nobody took over, item not yet deleted
        rec = CacheRecord("k", {"v": 1}, "t", clock["v"], clock["v"] + timedelta(seconds=60))
        return await backend.put(rec, Fence("fetch:k", "A", int(clock["v"].timestamp() * 1000)))

    assert asyncio.run(go()) is False


def test_cache_older_than_the_stale_grace_is_never_served_even_if_still_in_the_table(table):
    backend = DynamoCacheBackend(table)
    for key, fetched_h, expired_h in (("old", 48, 47), ("recent", 3, 2), ("edge", 26, 25)):
        asyncio.run(backend.put(CacheRecord(key, {"v": key}, "t", NOW - timedelta(hours=fetched_h),
                                            NOW - timedelta(hours=expired_h))))
    (fetcher,) = make_fetchers(table, 1, lambda: NOW, failure_cooldown_s=0)

    async def boom():
        raise RuntimeError("provider down")

    async def go():
        recent = await fetcher.get("recent", 60, boom, source="t")
        results = {}
        for key in ("old", "edge"):
            try:
                results[key] = await fetcher.get(key, 60, boom, source="t")
            except ProviderUnavailable as exc:
                results[key] = exc
        return recent, results

    recent, results = asyncio.run(go())
    assert recent.freshness == "stale" and recent.value == {"v": "recent"}  # inside the 24 h grace
    assert isinstance(results["old"], ProviderUnavailable)  # expired 47 h ago: refused
    assert isinstance(results["edge"], ProviderUnavailable)  # expired 25 h ago: refused
    assert asyncio.run(backend.get("old")) is not None  # ...although DynamoDB still holds it


def _rate_limited_provider(table, hits, clock, retry_after=None):
    def handler(request):
        hits.append(1)
        return httpx.Response(429, headers={"Retry-After": retry_after} if retry_after else {})

    q = tracker(table, limit=500, clock=lambda: clock["v"])
    fetcher = CachedFetcher(DynamoCacheBackend(table), lambda: clock["v"], DynamoLock(table, lambda: clock["v"]),
                            poll_s=0.01)
    return RailRadarProvider("k", fetcher, q, parser=parse_live_status, transport=httpx.MockTransport(handler))


def test_provider_429_makes_one_upstream_call_for_simultaneous_requests_and_honours_retry_after(table):
    clock, hits = {"v": NOW}, []
    provs = [_rate_limited_provider(table, hits, clock, retry_after="45") for _ in range(4)]

    async def go():
        return await asyncio.gather(*[p.get_run_status("12004", NOW.date()) for p in provs], return_exceptions=True)

    results = asyncio.run(go())
    assert len(hits) == 1  # not four
    assert all(isinstance(r, ProviderUnavailable) for r in results)
    assert any(isinstance(r, ProviderRateLimited) for r in results)
    lock, key = DynamoLock(table, lambda: clock["v"]), "fetch:railradar:live:12004:2026-12-18"
    assert asyncio.run(lock.state(key)) == "failed"
    clock["v"] = NOW + timedelta(seconds=44)
    assert asyncio.run(lock.state(key)) == "failed"  # Retry-After: 45 s is respected
    clock["v"] = NOW + timedelta(seconds=46)
    assert asyncio.run(lock.state(key)) is None
    with pytest.raises(ProviderRateLimited):
        asyncio.run(provs[0].get_run_status("12004", NOW.date()))
    assert len(hits) == 2  # allowed again only after the cooldown


def test_provider_429_without_retry_after_uses_the_default_cooldown_and_is_not_a_local_quota_refusal(table):
    clock, hits = {"v": NOW}, []
    p = _rate_limited_provider(table, hits, clock)
    with pytest.raises(ProviderRateLimited) as exc:
        asyncio.run(p.get_run_status("12004", NOW.date()))
    assert not isinstance(exc.value, QuotaExhausted) and exc.value.retry_after_s is None
    clock["v"] = NOW + timedelta(seconds=10)
    with pytest.raises(ProviderUnavailable):
        asyncio.run(p.get_run_status("12004", NOW.date()))  # still cooling down: no second request
    assert len(hits) == 1
    clock["v"] = NOW + timedelta(seconds=16)
    with pytest.raises(ProviderRateLimited):
        asyncio.run(p.get_run_status("12004", NOW.date()))
    assert len(hits) == 2


def test_retry_after_parsing_and_cap(table):
    assert _retry_after_s("30") == 30.0 and _retry_after_s(None) is None and _retry_after_s("soon") is None
    assert _retry_after_s("Wed, 21 Oct 2015 07:28:00 GMT") == 0.0  # a date in the past
    clock, hits = {"v": NOW}, []
    p = _rate_limited_provider(table, hits, clock, retry_after="999999")
    with pytest.raises(ProviderRateLimited):
        asyncio.run(p.get_run_status("12004", NOW.date()))
    item = table.get_item(Key={"pk": "LOCK#fetch:railradar:live:12004:2026-12-18", "sk": "L"})["Item"]
    assert int(item["expires_ms"]) - int(NOW.timestamp() * 1000) <= 600_000  # capped at 10 minutes


# ---- tracking ---------------------------------------------------------------------------------------------
def test_tracking_roundtrip_expiry_and_active_index(table):
    clock = {"v": NOW}
    store = DynamoTrackingStore(table, lambda: clock["v"])
    rec = store.create(PredictionRequest(**REQ))
    assert rec.session_id.startswith("trk_") and rec.request.session_id == rec.session_id
    got = store.get(rec.session_id)
    assert got.request.train_number == "12004" and str(got.request.boarding_date) == "2026-12-18"
    assert [r.session_id for r in store.list_active()] == [rec.session_id]
    clock["v"] = NOW + timedelta(hours=23)
    assert store.get(rec.session_id) is not None  # sliding expiry: still alive after a touch...
    clock["v"] = NOW + timedelta(hours=23) + timedelta(hours=25)
    assert store.get(rec.session_id) is None and store.list_active() == []  # ...then expired
    assert store.delete("trk_missing") is False


def test_monitor_listing_does_not_extend_sessions(table):
    clock = {"v": NOW}
    store = DynamoTrackingStore(table, lambda: clock["v"])
    rec = store.create(PredictionRequest(**REQ))
    clock["v"] = NOW + timedelta(hours=20)
    store.list_active()
    clock["v"] = NOW + timedelta(hours=25)
    assert store.get(rec.session_id) is None  # the monitor read at +20h did not slide the expiry


def test_refresh_cannot_resurrect_a_session_deleted_after_it_was_read(table):
    store = DynamoTrackingStore(table, lambda: NOW)
    rec = store.create(PredictionRequest(**REQ))
    real_get, state = table.get_item, {"armed": True}

    def deleting_get(**kw):
        out = real_get(**kw)
        if state["armed"] and kw["Key"].get("sk") == "META":
            state["armed"] = False
            store.delete(rec.session_id)  # the passenger deletes between the refresh's read and its write
        return out

    table.get_item = deleting_get
    try:
        assert store.get(rec.session_id) is None  # the refresh does not recreate it
    finally:
        table.get_item = real_get
    assert "Item" not in table.get_item(Key={"pk": f"TRACK#{rec.session_id}", "sk": "META"})
    assert "Item" not in table.get_item(Key={"pk": "ACTIVE", "sk": rec.session_id})
    assert store.list_active() == []


def test_refresh_cannot_extend_a_session_that_expired_after_it_was_read(table):
    clock = {"v": NOW}
    store = DynamoTrackingStore(table, lambda: clock["v"], ttl_hours=1)
    rec = store.create(PredictionRequest(**REQ))
    real_get = table.get_item

    def slow_get(**kw):
        out = real_get(**kw)
        clock["v"] = NOW + timedelta(hours=1, seconds=1)  # time passes during the refresh and it expires
        return out

    clock["v"] = NOW + timedelta(minutes=59, seconds=59)
    table.get_item = slow_get
    try:
        assert store.get(rec.session_id) is None  # read at 59:59 (alive), expired by the time of the write
    finally:
        table.get_item = real_get
    assert store.list_active() == []


def test_session_and_active_index_stay_consistent_under_concurrent_refresh_and_delete(table):
    """Threads interleave between DynamoDB calls (each call is atomic, as in real DynamoDB)."""
    from concurrent.futures import ThreadPoolExecutor

    store = DynamoTrackingStore(table)
    for _ in range(5):
        sid = store.create(PredictionRequest(**REQ)).session_id

        def work(i):
            return store.delete(sid) if i == 4 else store.get(sid) is not None

        with ThreadPoolExecutor(10) as pool:
            list(pool.map(work, range(10)))
        assert "Item" not in table.get_item(Key={"pk": f"TRACK#{sid}", "sk": "META"})
        assert "Item" not in table.get_item(Key={"pk": "ACTIVE", "sk": sid})  # no orphan index row


def test_orphan_index_rows_are_skipped_and_cleaned(table):
    store = DynamoTrackingStore(table, lambda: NOW)
    table.put_item(Item={"pk": "ACTIVE", "sk": "trk_orphan", "expires_at": (NOW + timedelta(hours=5)).isoformat()})
    assert store.list_active() == []
    assert "Item" not in table.get_item(Key={"pk": "ACTIVE", "sk": "trk_orphan"})


# ---- alerts ----------------------------------------------------------------------------------------------
def test_alert_dedup_state_survives_between_independent_instances(table):
    a, b = DynamoAlertStore(table), DynamoAlertStore(table)
    new, _ = a.evaluate("s1", Notified("warning", None, 10.0), "m", NOW)
    assert len(new) == 1
    new, hist = b.evaluate("s1", Notified("warning", None, 5.0), "m", NOW)  # a different "Lambda"
    assert new == [] and len(hist) == 1
    new, hist = b.evaluate("s1", Notified("critical", None, -20.0), "m", NOW)
    assert len(new) == 1 and len(hist) == 2
    assert a.evaluate("other", Notified("warning", None, 10.0), "m", NOW)[0] != []  # per-session


def test_alert_store_survives_a_concurrent_writer(table):
    """A writer that bumps the version between our read and our write must not cause a duplicate alert."""
    store = DynamoAlertStore(table)
    store.evaluate("s1", Notified("warning", None, 10.0), "m", NOW)
    real_get = table.get_item
    state = {"first": True}

    def racing_get(**kw):
        out = real_get(**kw)
        if state["first"] and kw["Key"].get("sk") == "ALERTS":
            state["first"] = False
            DynamoAlertStore(table).evaluate("s1", Notified("critical", None, -20.0), "m", NOW)  # concurrent writer
        return out

    table.get_item = racing_get
    try:
        new, hist = store.evaluate("s1", Notified("critical", None, -20.0), "m", NOW)
    finally:
        table.get_item = real_get
    assert new == [] and len(hist) == 2  # the concurrent writer already alerted; we did not repeat it


# ---- full app on DynamoDB ------------------------------------------------------------------------------
def test_app_runs_on_dynamodb_and_state_survives_a_cold_start(table):
    from fastapi.testclient import TestClient

    from app.main import create_app

    settings = Settings(storage="dynamodb", dynamodb_table="fog-test", cache_dir=tempfile.mkdtemp(prefix="fog-test-"))
    first = TestClient(create_app(build_services(settings, clock=lambda: NOW)))
    body = {**REQ, "commitment": {"type": "personal", "date": "2026-12-18", "time": "15:30",
                                  "buffer_minutes": 15, "priority": 5}}
    created = first.post("/api/v1/tracking", json=body).json()
    sid = created["session_id"]
    assert len(created["assessment"]["alerts"]["new"]) == 1
    # a brand-new process (cold start / another Lambda) with nothing in memory
    second = TestClient(create_app(build_services(settings, clock=lambda: NOW)))
    again = second.get(f"/api/v1/tracking/{sid}").json()
    assert again["session_id"] == sid and again["assessment"]["alerts"]["new"] == []  # deduplicated across instances
    assert second.get("/api/v1/usage").json()["railway_quota"]["shared"] is True
    assert second.delete(f"/api/v1/tracking/{sid}").status_code == 204
    assert first.get(f"/api/v1/tracking/{sid}").status_code == 404


def test_dynamodb_mode_requires_a_table_name():
    with pytest.raises(ValueError):
        os.environ["FOG_STORAGE"] = "dynamodb"
        os.environ.pop("FOG_DYNAMODB_TABLE", None)
        try:
            Settings.from_env(env_file=None)
        finally:
            os.environ.pop("FOG_STORAGE", None)
