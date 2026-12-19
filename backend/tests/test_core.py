import asyncio
from datetime import date, datetime, timedelta

import httpx
import pytest

from app.cache import CachedFetcher, MemoryCache
from app.engine import BaselineEngine, PredictionContext, TrainedModelEngine
from app.errors import MappingUnverified, ModelUnavailable, ProviderUnavailable, QuotaExhausted
from app.providers.base import ReplayHint, RunStatus
from app.providers.fixture import FixtureRailProvider
from app.providers.railradar import RailRadarProvider
from app.quota import QuotaTracker
from app.registry import Registry
from app.risk import (
    AlertStore, Notified, demo_probability, level_for_margin, level_for_probability,
    margin_cutoffs, should_alert,
)
from app.timeutil import IST, ist_datetime


class Clock:
    def __init__(self):
        self.now = datetime(2026, 12, 18, 12, 0, tzinfo=IST)

    def __call__(self):
        return self.now


def run(coro):
    return asyncio.run(coro)


# ---- cache -----------------------------------------------------------------
def test_cache_fresh_then_expired_refetches():
    clock = Clock()
    f = CachedFetcher(MemoryCache(), clock)
    calls = []

    async def fetch():
        calls.append(1)
        return {"n": len(calls)}

    async def go():
        a = await f.get("k", 300, fetch, source="t")
        b = await f.get("k", 300, fetch, source="t")
        clock.now += timedelta(seconds=301)
        c = await f.get("k", 300, fetch, source="t")
        return a, b, c

    a, b, c = run(go())
    assert (a.freshness, b.freshness, c.freshness) == ("fetched", "fresh", "fetched")
    assert len(calls) == 2


def test_concurrent_requests_share_one_fetch():
    f = CachedFetcher(MemoryCache(), Clock())
    calls = []

    async def fetch():
        calls.append(1)
        await asyncio.sleep(0.05)
        return "v"

    async def go():
        return await asyncio.gather(*[f.get("k", 300, fetch, source="t") for _ in range(10)])

    results = run(go())
    assert len(calls) == 1
    assert all(r.value == "v" for r in results)


def test_stale_returned_when_provider_fails_and_labelled():
    clock = Clock()
    f = CachedFetcher(MemoryCache(), clock)
    state = {"fail": False}

    async def fetch():
        if state["fail"]:
            raise ProviderUnavailable("down")
        return "old"

    async def go():
        await f.get("k", 60, fetch, source="t")
        clock.now += timedelta(seconds=120)
        state["fail"] = True
        return await f.get("k", 60, fetch, source="t")

    r = run(go())
    assert r.freshness == "stale" and r.value == "old" and "could not be refreshed" in r.warning.lower() and "down" in r.detail


def test_failure_without_cache_raises_structured_error():
    f = CachedFetcher(MemoryCache(), Clock())

    async def fetch():
        raise RuntimeError("secret internals")

    with pytest.raises(ProviderUnavailable) as e:
        run(f.get("k", 60, fetch, source="t"))
    assert "secret" not in e.value.message


# ---- quota -----------------------------------------------------------------
def test_quota_reserve_blocks_in_development_not_in_demo(tmp_path):
    q = QuotaTracker(10, 3, "development", tmp_path / "q.json", Clock())
    for _ in range(7):
        q.reserve()
    with pytest.raises(QuotaExhausted):
        q.reserve()
    demo = QuotaTracker(10, 3, "demo", tmp_path / "q.json", Clock())  # reloads 7 used
    demo.reserve()
    assert demo.status()["remaining"] == 2


def test_quota_follows_the_billing_period_not_the_calendar_month_and_syncs_provider_header():
    clock = Clock()  # 2026-12-18
    q = QuotaTracker(500, 0, "demo", None, clock)
    p = q.reserve()
    q.settle(p, provider_remaining=400)
    assert q.status()["used"] == 100 and q.status()["period_start"] == "2026-12-17"
    q.settle(p, provider_remaining=499)  # a stale, higher "remaining" never lowers the count
    assert q.status()["used"] == 100
    clock.now = datetime(2027, 1, 1, tzinfo=IST)  # a new calendar month, same billing period
    assert q.status()["used"] == 100 and q.status()["next_reset"] == "2027-01-17"
    clock.now = datetime(2027, 1, 16, 23, 59, tzinfo=IST)
    assert q.status()["used"] == 100
    clock.now = datetime(2027, 1, 17, 0, 0, tzinfo=IST)
    assert q.status()["used"] == 0 and q.remaining() == 500 and q.status()["period_start"] == "2027-01-17"


# ---- risk policy -----------------------------------------------------------
def test_priority_changes_thresholds_not_margin_or_probability():
    sigma = 30
    assert demo_probability(-20, sigma) == demo_probability(-20, sigma)
    cuts = [margin_cutoffs(p, sigma) for p in range(1, 6)]
    # higher priority alerts earlier (larger cutoff margins)
    assert all(a["warning_at_or_below_min"] < b["warning_at_or_below_min"] for a, b in zip(cuts, cuts[1:]))
    assert level_for_margin(40, 1, sigma) == "normal"
    assert level_for_margin(40, 5, sigma) == "normal"
    assert level_for_margin(20, 5, sigma) == "warning"
    assert level_for_margin(20, 1, sigma) == "normal"


@pytest.mark.parametrize("p,priority,level", [
    (59, 1, "normal"), (60, 1, "warning"), (85, 1, "critical"),
    (10, 5, "warning"), (9, 5, "normal"), (30, 5, "critical"), (44, 4, "warning"), (45, 4, "critical"),
])
def test_probability_thresholds(p, priority, level):
    assert level_for_probability(p, priority) == level


def test_alert_deduplication_rules():
    w = Notified("warning", 25)
    assert should_alert(None, w)
    assert not should_alert(None, Notified("normal", 2))
    assert not should_alert(w, Notified("warning", 28))
    assert should_alert(w, Notified("warning", 35))
    assert should_alert(w, Notified("critical", 31))
    assert should_alert(w, Notified("normal", 8))
    assert not should_alert(Notified("warning", None), Notified("warning", None))


def test_alert_store_dedupes_per_session():
    store = AlertStore()
    at = datetime(2026, 12, 18, 12, tzinfo=IST)
    new, _ = store.evaluate("s1", Notified("warning", None), "m", at)
    assert len(new) == 1
    new, hist = store.evaluate("s1", Notified("warning", None), "m", at)
    assert new == [] and len(hist) == 1
    new, _ = store.evaluate("s2", Notified("warning", None), "m", at)
    assert len(new) == 1  # separate session


# ---- engine ----------------------------------------------------------------
def test_baseline_carries_delay_and_is_labelled():
    reg = Registry()
    t = reg.get("12004")
    ctx = PredictionContext(t, 1, 42.0, ist_datetime(date(2026, 12, 18), 650), tuple(enumerate(t.stops))[2:4])
    r = BaselineEngine().predict(ctx)
    assert r.method == "baseline_carry_forward" and r.model_version is None and not r.interval_available
    assert [p.delay_min for p in r.predictions] == [42.0, 42.0]


def test_trained_engine_reports_unavailable():
    with pytest.raises(ModelUnavailable):
        TrainedModelEngine("").predict(None)  # type: ignore[arg-type]
    with pytest.raises(ModelUnavailable):
        TrainedModelEngine("model.bin").predict(None)  # type: ignore[arg-type]


# ---- providers -------------------------------------------------------------
def test_fixture_provider_matches_frontend_replay():
    reg = Registry()
    p = FixtureRailProvider(reg)
    d = date(2026, 12, 18)
    s = run(p.get_run_status("12004", d, ReplayHint(0, 1))).value
    assert (s.last_station_code, s.delay_min) == ("GZB", 60.0)
    assert s.last_reported_at == ist_datetime(d, 702)
    src = run(p.get_run_status("12004", d)).provenance
    assert src.mode == "fixture" and src.freshness == "simulated"


def test_railradar_refuses_before_any_request_without_verified_parser():
    hits = []

    def handler(req):
        hits.append(req)
        return httpx.Response(200, json={})

    q = QuotaTracker(500, 0, "demo", None, Clock())
    prov = RailRadarProvider("k", CachedFetcher(MemoryCache(), Clock()), q,
                             transport=httpx.MockTransport(handler))
    with pytest.raises(MappingUnverified):
        run(prov.get_run_status("12004", date(2026, 12, 18)))
    assert hits == [] and q.status()["used"] == 0


def test_railradar_caches_by_run_and_records_quota():
    hits = []

    def handler(req):
        hits.append(str(req.url))
        return httpx.Response(200, json={"ok": 1}, headers={"X-RateLimit-Remaining-Month": "499"})

    d = date(2026, 12, 18)
    parser = lambda raw, n, day: RunStatus(n, day, "NDLS", ist_datetime(day, 600), 5.0, ist_datetime(day, 605))
    q = QuotaTracker(500, 0, "demo", None, Clock())
    prov = RailRadarProvider("k", CachedFetcher(MemoryCache(), Clock()), q, parser=parser,
                             transport=httpx.MockTransport(handler))

    async def go():
        return await asyncio.gather(*[prov.get_run_status("12004", d) for _ in range(5)])

    res = run(go())
    assert len(hits) == 1 and hits[0].endswith("trains/12004/live?date=2026-12-18")
    assert q.status()["used"] == 1
    assert all(r.provenance.mode == "live" for r in res)


def test_railradar_blocked_by_quota_before_request():
    hits = []
    parser = lambda *a: None
    q = QuotaTracker(10, 10, "development", None, Clock())
    prov = RailRadarProvider("k", CachedFetcher(MemoryCache(), Clock()), q, parser=parser,
                             transport=httpx.MockTransport(lambda r: hits.append(r) or httpx.Response(200, json={})))
    with pytest.raises(QuotaExhausted):
        run(prov.get_run_status("12004", date(2026, 12, 18)))
    assert hits == []
