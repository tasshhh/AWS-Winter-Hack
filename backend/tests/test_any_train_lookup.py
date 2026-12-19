"""Offline tests for any-train lookup (`POST /api/v1/trains/lookup`), allowed train-number ranges,
dynamic schedule caching + negative caching, and scoped H4 generalization for newly typed trains.

Zero live railway/weather API calls and zero AWS calls: all provider traffic uses mocked transports
built from existing recorded RailRadar fixtures.
"""
from __future__ import annotations

import copy
import datetime as dt
import json
import tempfile
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app.cache import CachedFetcher, MemoryCache
from app.config import (
    DEFAULT_ALLOWED_TRAIN_RANGES,
    Settings,
    is_train_in_allowed_ranges,
    parse_train_ranges,
)
from app.deps import build_services
from app.engine import EngineResult, PredictionEngine, StopPrediction
from app.main import create_app
from app.providers.base import HaltInfo, Provenance, RunStatus, Sourced
from app.providers.railradar import RailRadarProvider
from app.providers.railradar_parser import parse_live_status, parse_train_schedule
from app.quota import CappedQuota, MemoryQuotaStore, QuotaTracker
from app.registry import Registry
from app.timeutil import IST

FIX = Path(__file__).parent / "fixtures"
RAW_12420 = json.loads((FIX / "railradar_live_12420_inprogress_20261219.json").read_text("utf-8"))
RAW_12302 = json.loads((FIX / "railradar_live_12302_notstarted_20261219.json").read_text("utf-8"))
RAW_12034_CANCELLED = json.loads((FIX / "railradar_live_12034_cancelled_20261219.json").read_text("utf-8"))
RAW_12004 = json.loads((FIX / "railradar_live_12004_20261218.json").read_text("utf-8"))

NOW = dt.datetime(2026, 12, 19, 16, 30, tzinfo=IST)


def _clone_fixture_as(raw: dict, new_number: str, new_name: str | None = None, start_date: str | None = None) -> dict:
    """Repackage a real recorded RailRadar fixture under a different 5-digit train number for offline testing."""
    out = copy.deepcopy(raw)
    old_date = out["data"].get("startDate")
    if start_date is not None and old_date and start_date != old_date:
        delta = dt.date.fromisoformat(start_date) - dt.date.fromisoformat(old_date)

        def _shift_ts(val: str | None) -> str | None:
            if not val:
                return val
            return (dt.datetime.fromisoformat(val) + delta).isoformat()

        out["data"]["startDate"] = start_date
        out["data"]["lastUpdatedAt"] = _shift_ts(out["data"].get("lastUpdatedAt"))
        for stop in out["data"].get("route") or []:
            for field in ("scheduledArrival", "scheduledDeparture", "actualArrival", "actualDeparture"):
                if stop.get(field):
                    stop[field] = _shift_ts(stop[field])
    out["data"]["trainNumber"] = new_number
    if new_name is not None:
        out["data"]["trainName"] = new_name
    if isinstance(out["data"].get("train"), dict):
        out["data"]["train"]["number"] = new_number
        if new_name is not None:
            out["data"]["train"]["name"] = new_name
    return out


class MutableClock:
    def __init__(self, current: dt.datetime):
        self.current = current

    def __call__(self) -> dt.datetime:
        return self.current

    def advance(self, **kwargs) -> None:
        self.current = self.current + dt.timedelta(**kwargs)


class RecordingEngine(PredictionEngine):
    method = "trained_model"

    def __init__(self):
        self.calls: list[tuple[str, str, list[str]]] = []

    def is_available(self) -> bool:
        return True

    def predict(self, ctx):
        curr = ctx.train.stops[ctx.last_index].code
        dests = [s.code for _, s in ctx.candidate_stops]
        self.calls.append((ctx.train.number, curr, dests))
        return EngineResult(
            "trained_model",
            "test-h4",
            tuple(StopPrediction(i, 12.0) for i, _ in ctx.candidate_stops),
            diagnostics=(f"H4({curr}->{dests[0]}): level=L3, n=42",),
        )


def _make_live_app(
    handler,
    *,
    clock: MutableClock | None = None,
    mode: str = "live_baseline",
    engine: PredictionEngine | None = None,
    cap: int = 70,
    allowed_ranges: tuple[tuple[int, int], ...] = DEFAULT_ALLOWED_TRAIN_RANGES,
    registry: Registry | None = None,
    schedule_ttl_s: int = 86400,
    negative_lookup_ttl_s: int = 3600,
):
    clk = clock or MutableClock(NOW)
    settings = Settings(
        data_mode=mode,
        railradar_api_key="test-key",
        app_rail_call_cap=cap,
        allowed_train_ranges=allowed_ranges,
        schedule_ttl_s=schedule_ttl_s,
        negative_lookup_ttl_s=negative_lookup_ttl_s,
        cache_dir=tempfile.mkdtemp(prefix="fog-any-train-"),
    )
    fetcher = CachedFetcher(MemoryCache(), clk)
    base_quota = QuotaTracker(500, 0, "demo", None, clk, store=MemoryQuotaStore())
    quota = CappedQuota(base_quota, cap, clk) if cap > 0 else base_quota
    rail = RailRadarProvider(
        "test-key",
        fetcher,
        quota,
        status_ttl_s=300,
        parser=parse_live_status,
        transport=httpx.MockTransport(handler),
    )
    services = build_services(
        settings,
        registry=registry or Registry.from_files(),
        rail=rail,
        engine=engine,
        clock=clk,
    )
    services.fetcher = fetcher
    services.quota = quota
    return TestClient(create_app(services), raise_server_exceptions=False), services, clk


# ---- 1. Allowed train-number range config and validation ------------------------------------------------
def test_allowed_train_ranges_parsing_and_membership(monkeypatch):
    assert DEFAULT_ALLOWED_TRAIN_RANGES == ((11000, 15999), (19000, 22999), (54000, 55999), (64000, 64999))
    for ok in ("11000", "12309", "15999", "19000", "22999", "54000", "55999", "64000", "64999"):
        assert is_train_in_allowed_ranges(ok, DEFAULT_ALLOWED_TRAIN_RANGES)
    for bad in ("00001", "10999", "16000", "18999", "23000", "53999", "56000", "63999", "65000", "99999", "1234", "abcde"):
        assert not is_train_in_allowed_ranges(bad, DEFAULT_ALLOWED_TRAIN_RANGES)

    monkeypatch.setenv("FOG_ALLOWED_TRAIN_RANGES", "12000-12999, 54000-54100")
    s = Settings.from_env(env_file=Path("/nonexistent"))
    assert s.allowed_train_ranges == ((12000, 12999), (54000, 54100))

    with pytest.raises(ValueError):
        parse_train_ranges("12000-11000")
    with pytest.raises(ValueError):
        parse_train_ranges("1234-12999")


def test_app_yaml_default_rail_cap_is_70():
    text = (Path(__file__).resolve().parents[1] / "infra" / "app.yaml").read_text(encoding="utf-8")
    idx = text.index("AppRailCallCap:")
    block = text[idx: idx + 120]
    assert "Default: 70" in block


# ---- 2. Range gate, static inventory bypass, and GET read-only protection -------------------------------
def test_out_of_range_number_rejected_before_any_provider_call():
    hits = []

    def handler(req):
        hits.append(str(req.url))
        return httpx.Response(200, json=RAW_12420)

    c, _, _ = _make_live_app(handler)
    r = c.post("/api/v1/trains/lookup", json={"train_number": "18001"})
    assert r.status_code == 404
    err = r.json()["error"]
    assert err["code"] == "unsupported_train"
    assert "11000-15999" in err["message"]
    assert hits == []  # zero railway calls spent


def test_inventory_train_always_allowed_even_outside_configured_ranges():
    hits = []

    def handler(req):
        hits.append(str(req.url))
        return httpx.Response(500)

    # Narrow allowed ranges so 12004 is outside them; static inventory must still resolve with 0 calls.
    c, _, _ = _make_live_app(handler, allowed_ranges=((54000, 54999),))
    r = c.post("/api/v1/trains/lookup", json={"train_number": "12004"})
    assert r.status_code == 200
    assert r.json()["train"]["number"] == "12004"
    assert hits == []


def test_get_train_detail_never_spends_a_provider_call():
    hits = []

    def handler(req):
        hits.append(str(req.url))
        return httpx.Response(200, json=_clone_fixture_as(RAW_12420, "12309", "Rajdhani Test"))

    c, _, _ = _make_live_app(handler)
    # 12309 is in an allowed range, not yet discovered -> GET must return 404 without calling provider
    assert c.get("/api/v1/trains/12309").status_code == 404
    assert hits == []


# ---- 3. Live discovery, 24h schedule cache, shared live cache reuse (zero extra call for predict) -------
def test_lookup_discovers_caches_and_prediction_reuses_same_live_call():
    hits = []
    payload = _clone_fixture_as(RAW_12420, "12309", "Test Gomti Clone", start_date="2026-12-19")

    def handler(req):
        hits.append(str(req.url))
        return httpx.Response(200, json=payload)

    c, _, _ = _make_live_app(handler)
    r = c.post("/api/v1/trains/lookup", json={"train_number": "12309"})
    assert r.status_code == 200
    body = r.json()
    assert body["train"]["number"] == "12309"
    assert body["train"]["name"] == "Test Gomti Clone"
    assert body["train"]["timetable_source"] == "railradar_live_discovered"
    assert body["train"]["verified_current_timetable"] is False
    assert body["train"]["model_coverage_verified"] is False
    assert len(body["stops"]) == 17
    assert body["stops"][-1]["coverage"] == "terminal_carry_forward"
    assert len(hits) == 1

    # Second lookup hits the 24h schedule cache -> still 1 call total
    r2 = c.post("/api/v1/trains/lookup", json={"train_number": "12309"})
    assert r2.status_code == 200
    assert len(hits) == 1

    # Read-only GET /api/v1/trains/12309 now returns the cached discovered schedule -> still 1 call
    r_get = c.get("/api/v1/trains/12309")
    assert r_get.status_code == 200 and r_get.json()["train"]["number"] == "12309"
    assert len(hits) == 1

    # Immediate prediction for the same date reuses the shared `railradar:live:12309:2026-12-19` cache!
    pred = c.post("/api/v1/predictions", json={
        "train_number": "12309",
        "boarding_date": "2026-12-19",
        "boarding_station": "NDLS",
        "destination_station": "CNB",
    })
    assert pred.status_code == 200
    pj = pred.json()
    assert pj["supported"] is True
    assert pj["train_number"] == "12309"
    assert pj["boarding_station"]["name"] == "New Delhi"
    assert pj["destination_station"]["name"] == "Kanpur Central"
    assert pj["current"]["last_station"]["code"] == "HRS"
    assert len(hits) == 1  # ONE railway call total for lookup + prediction!


def test_not_started_overnight_train_discovery_computes_correct_day_offsets():
    payload = _clone_fixture_as(RAW_12302, "12310", "Overnight Test Rajdhani", start_date="2026-12-19")
    train = parse_train_schedule(payload, "12310", dt.date(2026, 12, 19))
    assert train.stops[0].code == "NDLS" and train.boarding_day_offset(0) == 0
    ddu_idx = train.index_of("DDU")
    assert ddu_idx is not None and train.boarding_day_offset(ddu_idx) == 1
    assert train.stops[-1].code == "HWH" and train.stops[-1].coverage == "terminal_carry_forward"
    assert train.stops[-1].dep_min is None

    hits = []

    def handler(req):
        hits.append(str(req.url))
        return httpx.Response(200, json=payload)

    c, _, _ = _make_live_app(handler)
    r = c.post("/api/v1/trains/lookup", json={"train_number": "12310"})
    assert r.status_code == 200
    stops = {s["station"]["code"]: s for s in r.json()["stops"]}
    assert stops["PRYJ"]["boarding_day_offset"] == 0
    assert stops["DDU"]["boarding_day_offset"] == 1
    assert len(hits) == 1


# ---- 4. Strictly 1 call + negative caching (1 h) for 404 / cancelled / no-route ------------------------
def test_provider_404_is_negative_cached_per_date_for_one_hour():
    hits = []
    tomorrow_payload = _clone_fixture_as(RAW_12420, "12999", "Weekly Express", start_date="2026-12-20")

    def handler(req):
        hits.append(str(req.url))
        if "2026-12-20" in str(req.url):
            return httpx.Response(200, json=tomorrow_payload)
        return httpx.Response(404, json={"success": False, "error": "not found"})

    c, _, clk = _make_live_app(handler)
    r1 = c.post("/api/v1/trains/lookup", json={"train_number": "12999", "date": "2026-12-19"})
    assert r1.status_code == 404 and r1.json()["error"]["code"] == "unsupported_train"
    assert len(hits) == 1

    # Immediate retry for the SAME date hits the 1h per-date negative cache: 0 new calls
    r2 = c.post("/api/v1/trains/lookup", json={"train_number": "12999", "date": "2026-12-19"})
    assert r2.status_code == 404 and r2.json()["error"]["code"] == "unsupported_train"
    assert len(hits) == 1

    # After 1 hour + 1 s, the negative cache for 2026-12-19 expires
    clk.advance(seconds=3601)
    r3 = c.post("/api/v1/trains/lookup", json={"train_number": "12999", "date": "2026-12-19"})
    assert r3.status_code == 404
    assert len(hits) == 2

    # Explicitly checking another date (e.g. weekly train running tomorrow) is NOT blocked by today's 404
    r4 = c.post("/api/v1/trains/lookup", json={"train_number": "12999", "date": "2026-12-20"})
    assert r4.status_code == 200 and r4.json()["train"]["number"] == "12999"
    assert len(hits) == 3


def test_prediction_survives_schedule_expiry_inside_stale_grace_and_404_on_predict_is_503():
    payload_today = _clone_fixture_as(RAW_12420, "12313", "Stale Grace Express", start_date="2026-12-19")

    def handler(req):
        if "2026-12-18" in str(req.url):
            return httpx.Response(404)
        return httpx.Response(200, json=payload_today)

    c, _, clk = _make_live_app(handler, schedule_ttl_s=60)
    assert c.post("/api/v1/trains/lookup", json={"train_number": "12313", "date": "2026-12-19"}).status_code == 200

    # A 404 during /predictions (different date where train doesn't run) stays a clean 503 passenger outage, not 404
    r_404 = c.post("/api/v1/predictions", json={
        "train_number": "12313",
        "origin_date": "2026-12-18",
        "boarding_station": "NDLS",
        "destination_station": "CNB",
    })
    assert r_404.status_code == 503

    # Advance past schedule_ttl_s (60 s) but within 24 h stale grace: active /predictions still resolves the train
    clk.advance(seconds=120)
    r_stale = c.post("/api/v1/predictions", json={
        "train_number": "12313",
        "origin_date": "2026-12-19",
        "boarding_station": "NDLS",
        "destination_station": "CNB",
    })
    assert r_stale.status_code == 200 and r_stale.json()["supported"] is True


def test_cancelled_lookup_makes_strictly_one_call_and_negative_caches_that_date():
    hits = []
    cancelled = _clone_fixture_as(RAW_12034_CANCELLED, "12311", "Cancelled Express", start_date="2026-12-19")
    tomorrow = _clone_fixture_as(RAW_12420, "12311", "Cancelled Express", start_date="2026-12-20")

    def handler(req):
        hits.append(str(req.url))
        if "2026-12-19" in str(req.url):
            return httpx.Response(200, json=cancelled)
        return httpx.Response(200, json=tomorrow)

    c, _, _ = _make_live_app(handler)
    r1 = c.post("/api/v1/trains/lookup", json={"train_number": "12311", "date": "2026-12-19"})
    assert r1.status_code == 409 and r1.json()["error"]["code"] == "train_cancelled"
    assert len(hits) == 1  # NO silent retry on tomorrow's date!

    # Repeating the same cancelled date hits negative cache -> still 1 call
    r2 = c.post("/api/v1/trains/lookup", json={"train_number": "12311", "date": "2026-12-19"})
    assert r2.status_code == 409 and r2.json()["error"]["code"] == "train_cancelled"
    assert len(hits) == 1

    # Passenger explicitly asks for tomorrow -> allowed, succeeds in 1 call
    r3 = c.post("/api/v1/trains/lookup", json={"train_number": "12311", "date": "2026-12-20"})
    assert r3.status_code == 200 and r3.json()["train"]["number"] == "12311"
    assert len(hits) == 2


def test_transient_provider_500_is_not_negative_cached():
    hits = []
    payload = _clone_fixture_as(RAW_12420, "12312", "Transient Test", start_date="2026-12-19")

    def handler(req):
        hits.append(str(req.url))
        if len(hits) == 1:
            return httpx.Response(500)
        return httpx.Response(200, json=payload)

    c, _, clk = _make_live_app(handler)
    r1 = c.post("/api/v1/trains/lookup", json={"train_number": "12312"})
    assert r1.status_code == 503 and len(hits) == 1

    # Advance past the 15s lock failure cooldown; NOT negative-cached for 1 hour
    clk.advance(seconds=20)
    r2 = c.post("/api/v1/trains/lookup", json={"train_number": "12312"})
    assert r2.status_code == 200 and len(hits) == 2


def test_lookup_rejects_out_of_window_date_before_provider_call():
    hits = []

    def handler(req):
        hits.append(str(req.url))
        return httpx.Response(200, json=RAW_12420)

    c, _, _ = _make_live_app(handler)
    r = c.post("/api/v1/trains/lookup", json={"train_number": "12309", "date": "2026-12-25"})
    assert r.status_code == 400 and r.json()["error"]["code"] == "date_out_of_range"
    assert hits == []


def test_fixture_mode_lookup_only_allows_demo_inventory():
    services = build_services(Settings(data_mode="fixture", cache_dir=tempfile.mkdtemp(prefix="fog-fix-")))
    c = TestClient(create_app(services))
    assert c.post("/api/v1/trains/lookup", json={"train_number": "12004"}).status_code == 200
    r = c.post("/api/v1/trains/lookup", json={"train_number": "12309"})
    assert r.status_code == 404 and r.json()["error"]["code"] == "unsupported_train"


# ---- 5. Scoped H4 eligibility for newly typed trains (NR/NCR + metadata train_type + no origin/terminal)
def test_h4_allowed_for_newly_discovered_train_in_metadata_within_nr_ncr_excluding_terminal():
    # 12309 IS in model_metadata.json (canonical train_type RAJ); RAW_12420 is at HRS (NCR) with
    # intermediate NR/NCR stops (TDL=NCR, FZD=NCR, SKB=NCR, ETW=NCR, CNB=NCR, ON=NR) and terminal LKO (NR).
    payload = _clone_fixture_as(RAW_12420, "12309", "Rajdhani Clone", start_date="2026-12-19")
    engine = RecordingEngine()
    c, _, _ = _make_live_app(lambda req: httpx.Response(200, json=payload), mode="live_ml", engine=engine)

    assert c.post("/api/v1/trains/lookup", json={"train_number": "12309"}).status_code == 200
    r = c.post("/api/v1/predictions", json={
        "train_number": "12309",
        "boarding_date": "2026-12-19",
        "boarding_station": "NDLS",
        "destination_station": "LKO",
    })
    assert r.status_code == 200
    j = r.json()
    by_code = {p["station"]["code"]: p["basis"] for p in j["predictions"]}
    # Non-terminal NR/NCR stops get H4; terminal LKO stays terminal_carry_forward
    assert by_code["CNB"] == "trained_model"
    assert by_code["ON"] == "trained_model"
    assert by_code["LKO"] == "terminal_carry_forward"
    assert "LKO" not in engine.calls[0][2]
    # No confidence label exposed anywhere in the response
    assert "confidence" not in json.dumps({k: v for k, v in j.items() if k != "debug"}).lower()


def test_h4_blocked_when_discovered_train_missing_from_model_metadata():
    # 11001 is inside allowed range 11000-15999, check it is NOT in model_metadata.json
    meta = json.loads((Path(__file__).resolve().parents[1] / "app" / "data" / "model_metadata.json").read_text("utf-8"))
    unlisted = next(f"{n:05d}" for n in range(11000, 15999) if f"{n:05d}" not in meta["train_types"])

    payload = _clone_fixture_as(RAW_12420, unlisted, "Unknown Metadata Express", start_date="2026-12-19")
    engine = RecordingEngine()
    c, _, _ = _make_live_app(lambda req: httpx.Response(200, json=payload), mode="live_ml", engine=engine)

    assert c.post("/api/v1/trains/lookup", json={"train_number": unlisted}).status_code == 200
    r = c.post("/api/v1/predictions", json={
        "train_number": unlisted,
        "boarding_date": "2026-12-19",
        "boarding_station": "NDLS",
        "destination_station": "CNB",
    }).json()
    assert engine.calls == []  # H4 was never consulted
    assert {p["basis"] for p in r["predictions"]} == {"baseline_carry_forward"}
    assert r["debug"]["prediction_method"] == "baseline_carry_forward"


def test_h4_blocked_for_out_of_scope_zone_like_ljn_ner_and_pan_india_stations():
    # 12309 is in model_metadata.json, but modify stop list so an intermediate stop is LJN (NER) and
    # another is HWH (ER), while CNB is NCR. Current stop is HRS (NCR).
    payload = _clone_fixture_as(RAW_12420, "12309", "Mixed Zone Express", start_date="2026-12-19")
    for s in payload["data"]["route"]:
        if s.get("stationCode") == "ON":
            s["stationCode"] = "LJN"  # NER -> out of NR/NCR scope!
            s["stationName"] = "Lucknow Junction"
        elif s.get("stationCode") == "ETW":
            s["stationCode"] = "HWH"  # ER -> out of NR/NCR scope!
            s["stationName"] = "Howrah Jn"

    engine = RecordingEngine()
    c, _, _ = _make_live_app(lambda req: httpx.Response(200, json=payload), mode="live_ml", engine=engine)

    assert c.post("/api/v1/trains/lookup", json={"train_number": "12309"}).status_code == 200
    r = c.post("/api/v1/predictions", json={
        "train_number": "12309",
        "boarding_date": "2026-12-19",
        "boarding_station": "NDLS",
        "destination_station": "LKO",
    }).json()
    by_code = {p["station"]["code"]: p["basis"] for p in r["predictions"]}
    assert by_code["CNB"] == "trained_model"  # HRS (NCR) -> CNB (NCR): in scope
    assert by_code["LJN"] == "baseline_carry_forward"  # LJN is NER: excluded
    assert by_code["HWH"] == "baseline_carry_forward"  # HWH is ER: excluded
    assert by_code["LKO"] == "terminal_carry_forward"  # terminal: excluded


def test_h4_blocked_when_current_stop_is_origin_even_in_nr_ncr():
    # Mark only origin NDLS as observed -> last_idx == 0 must NEVER use H4.
    payload = _clone_fixture_as(RAW_12420, "12309", "At Origin Express", start_date="2026-12-19")
    for s in payload["data"]["route"]:
        if s.get("stationCode") == "NDLS":
            s["provenance"] = "observed"
            s["actualDeparture"] = "2026-12-19T13:05:00+05:30"
            s["delayDeparture"] = 10
            s["actualArrival"] = None
            s["delayArrival"] = None
        else:
            s["provenance"] = "predicted"
            s["actualArrival"] = None
            s["actualDeparture"] = None

    engine = RecordingEngine()
    c, _, _ = _make_live_app(lambda req: httpx.Response(200, json=payload), mode="live_ml", engine=engine)

    assert c.post("/api/v1/trains/lookup", json={"train_number": "12309"}).status_code == 200
    r = c.post("/api/v1/predictions", json={
        "train_number": "12309",
        "boarding_date": "2026-12-19",
        "boarding_station": "NDLS",
        "destination_station": "CNB",
    }).json()
    assert engine.calls == []
    assert {p["basis"] for p in r["predictions"]} == {"baseline_carry_forward"}


def test_h4_blocked_when_current_station_is_outside_nr_ncr():
    # Move last observed station to LJN (NER) even though destination CNB is NCR -> must NOT use H4.
    payload = _clone_fixture_as(RAW_12420, "12309", "From NER Express", start_date="2026-12-19")
    for s in payload["data"]["route"]:
        if s.get("stationCode") == "HRS":
            s["stationCode"] = "LJN"
            s["stationName"] = "Lucknow Junction"

    engine = RecordingEngine()
    c, _, _ = _make_live_app(lambda req: httpx.Response(200, json=payload), mode="live_ml", engine=engine)

    assert c.post("/api/v1/trains/lookup", json={"train_number": "12309"}).status_code == 200
    r = c.post("/api/v1/predictions", json={
        "train_number": "12309",
        "boarding_date": "2026-12-19",
        "boarding_station": "NDLS",
        "destination_station": "CNB",
    }).json()
    assert engine.calls == []
    assert {p["basis"] for p in r["predictions"]} == {"baseline_carry_forward"}


def test_discovered_schedule_persists_across_cold_start_in_dynamodb():
    import boto3
    from moto import mock_aws
    from app.storage.dynamo import TABLE_SPEC, DynamoCacheBackend, DynamoLock

    payload = _clone_fixture_as(RAW_12420, "12309", "Dynamo Test Express", start_date="2026-12-19")
    hits = []

    def handler(req):
        hits.append(str(req.url))
        return httpx.Response(200, json=payload)

    with mock_aws():
        ddb = boto3.resource("dynamodb", region_name="ap-south-1")
        table = ddb.create_table(TableName="fogmode-state-test", **TABLE_SPEC)
        table.wait_until_exists()

        def make_instance():
            clk = MutableClock(NOW)
            settings = Settings(
                data_mode="live_baseline",
                storage="dynamodb",
                dynamodb_table="fogmode-state-test",
                railradar_api_key="test-key",
                app_rail_call_cap=70,
            )
            fetcher = CachedFetcher(DynamoCacheBackend(table), clk, DynamoLock(table, clk))
            quota = CappedQuota(QuotaTracker(500, 0, "demo", None, clk, store=MemoryQuotaStore()), 70, clk)
            rail = RailRadarProvider(
                "test-key", fetcher, quota, 300, parser=parse_live_status, transport=httpx.MockTransport(handler)
            )
            services = build_services(settings, registry=Registry.from_files(), rail=rail, clock=clk, table=table)
            services.fetcher = fetcher
            services.quota = quota
            return TestClient(create_app(services), raise_server_exceptions=False)

        first = make_instance()
        r1 = first.post("/api/v1/trains/lookup", json={"train_number": "12309"})
        assert r1.status_code == 200 and len(hits) == 1

        # Fresh instance (cold start) reads both schedule and live cache from DynamoDB: zero extra provider calls
        second = make_instance()
        r_get = second.get("/api/v1/trains/12309")
        assert r_get.status_code == 200 and r_get.json()["train"]["name"] == "Dynamo Test Express"
        pred = second.post("/api/v1/predictions", json={
            "train_number": "12309",
            "boarding_date": "2026-12-19",
            "boarding_station": "NDLS",
            "destination_station": "CNB",
        })
        assert pred.status_code == 200 and pred.json()["supported"] is True
        assert len(hits) == 1


def test_concurrent_cross_instance_lookup_on_404_both_return_404_with_one_call():
    import asyncio
    from app.cache import MemoryLock
    from app.discovery import lookup_train
    from app.errors import AppError

    hits = []
    clk = MutableClock(NOW)
    shared_cache = MemoryCache()
    shared_lock = MemoryLock(clk)

    async def handler(req):
        hits.append(str(req.url))
        await asyncio.sleep(0.15)
        return httpx.Response(404, json={"success": False})

    def make_services():
        settings = Settings(data_mode="live_baseline", railradar_api_key="test-key", app_rail_call_cap=70,
                            cache_dir=tempfile.mkdtemp(prefix="fog-conc-"))
        fetcher = CachedFetcher(shared_cache, clk, shared_lock, poll_s=0.02)
        quota = CappedQuota(QuotaTracker(500, 0, "demo", None, clk, store=MemoryQuotaStore()), 70, clk)
        rail = RailRadarProvider("test-key", fetcher, quota, 300, parser=parse_live_status,
                                 transport=httpx.MockTransport(handler))
        svc = build_services(settings, registry=Registry.from_files(), rail=rail, clock=clk)
        svc.fetcher = fetcher
        svc.quota = quota
        return svc

    async def go():
        s1, s2 = make_services(), make_services()
        return await asyncio.gather(
            lookup_train("12888", s1, dt.date(2026, 12, 19)),
            lookup_train("12888", s2, dt.date(2026, 12, 19)),
            return_exceptions=True,
        )

    res = asyncio.run(go())
    assert len(hits) == 1
    assert all(isinstance(r, AppError) and r.status_code == 404 and r.code == "unsupported_train" for r in res)


def test_provider_404_never_masked_by_stale_live_cache():
    hits = []
    mode_404 = {"on": False}
    payload = _clone_fixture_as(RAW_12420, "12319", "Stale Mask Test", start_date="2026-12-19")

    def handler(req):
        hits.append(str(req.url))
        if mode_404["on"]:
            return httpx.Response(404)
        return httpx.Response(200, json=payload)

    c, _, clk = _make_live_app(handler, schedule_ttl_s=60)
    assert c.post("/api/v1/trains/lookup", json={"train_number": "12319", "date": "2026-12-19"}).status_code == 200
    assert len(hits) == 1

    # Advance past both schedule_ttl_s (60 s) and status_ttl_s (300 s), then return 404 from provider
    clk.advance(seconds=400)
    mode_404["on"] = True
    r = c.post("/api/v1/trains/lookup", json={"train_number": "12319", "date": "2026-12-19"})
    assert r.status_code == 404 and r.json()["error"]["code"] == "unsupported_train"
    assert len(hits) == 2


def test_malformed_200_and_blank_station_code_return_503_and_are_not_negative_cached():
    hits = []
    bad_station = _clone_fixture_as(RAW_12420, "12321", "Bad Station Code", start_date="2026-12-19")
    for s in bad_station["data"]["route"]:
        if s.get("isHalt"):
            s["stationCode"] = "   "
            break

    good = _clone_fixture_as(RAW_12420, "12321", "Good Now", start_date="2026-12-19")
    responses = [
        httpx.Response(200, json={"success": False, "error": "upstream hiccup"}),
        httpx.Response(200, json=bad_station),
        httpx.Response(200, json=good),
    ]

    def handler(req):
        hits.append(str(req.url))
        return responses.pop(0)

    c, _, clk = _make_live_app(handler)
    # 1) success: false -> 503 (NOT 404, NOT negative-cached for 1 hour)
    r1 = c.post("/api/v1/trains/lookup", json={"train_number": "12321", "date": "2026-12-19"})
    assert r1.status_code == 503
    # Advance past status_ttl_s (300 s) so live cache refreshes without waiting 1 h
    clk.advance(seconds=301)
    # 2) blank stationCode -> rejected as malformed 503 (NOT cached as Stop(code=''))
    r2 = c.post("/api/v1/trains/lookup", json={"train_number": "12321", "date": "2026-12-19"})
    assert r2.status_code == 503
    clk.advance(seconds=301)
    # 3) valid response succeeds cleanly
    r3 = c.post("/api/v1/trains/lookup", json={"train_number": "12321", "date": "2026-12-19"})
    assert r3.status_code == 200 and r3.json()["train"]["name"] == "Good Now"
    assert len(hits) == 3


def test_discovered_connecting_train_resolves_station_and_works_in_stale_grace():
    # Primary 12004 (static) + discovered connecting train 12322 with non-inventory stop ZZZ
    conn_raw = _clone_fixture_as(RAW_12420, "12322", "Discovered Connector", start_date="2026-12-19")
    for s in conn_raw["data"]["route"]:
        if s.get("stationCode") == "CNB":
            s["stationCode"] = "ZZZ"
            s["stationName"] = "Zed Junction"

    primary_raw = copy.deepcopy(RAW_12420)  # real 12420 static inventory train

    def handler(req):
        if "/12322/" in str(req.url):
            return httpx.Response(200, json=conn_raw)
        return httpx.Response(200, json=primary_raw)

    c, _, clk = _make_live_app(handler, schedule_ttl_s=60)
    assert c.post("/api/v1/trains/lookup", json={"train_number": "12322", "date": "2026-12-19"}).status_code == 200

    # Advance past schedule_ttl_s (60 s) but inside 24 h stale grace
    clk.advance(seconds=120)
    # GET /api/v1/trains/12322 still aligns with predict_journey inside stale grace
    assert c.get("/api/v1/trains/12322").status_code == 200

    # Prediction with discovered connecting train at non-inventory stop ZZZ populates boarding_station & performs live check
    r = c.post("/api/v1/predictions", json={
        "train_number": "12420",
        "origin_date": "2026-12-19",
        "boarding_station": "NDLS",
        "destination_station": "CNB",
        "commitment": {
            "type": "connection",
            "date": "2026-12-19",
            "time": "18:35",
            "buffer_minutes": 15,
            "connecting_train": "12322",
            "connecting_station": "ZZZ",
        },
    })
    assert r.status_code == 200
    conn = r.json()["commitment"]["connection"]
    assert conn["boarding_station"] == {"code": "ZZZ", "name": "Zed Junction"}
    assert conn["departure"]["live_check"] == "performed"


@pytest.mark.parametrize("bad_route_kind", ["omitted", "null", "non_dict_elements", "malformed_dict_element"])
def test_malformed_route_structure_returns_503_and_is_not_negative_cached(bad_route_kind):
    hits = []
    bad = _clone_fixture_as(RAW_12420, "12309", "Malformed Route Test", start_date="2026-12-19")
    if bad_route_kind == "omitted":
        del bad["data"]["route"]
    elif bad_route_kind == "null":
        bad["data"]["route"] = None
    elif bad_route_kind == "non_dict_elements":
        bad["data"]["route"] = ["upstream-error", None, 7]
    elif bad_route_kind == "malformed_dict_element":
        bad["data"]["route"] = [{"unexpected": "shape"}]
    good = _clone_fixture_as(RAW_12420, "12309", "Recovered Express", start_date="2026-12-19")
    responses = [httpx.Response(200, json=bad), httpx.Response(200, json=good)]

    def handler(req):
        hits.append(str(req.url))
        return responses.pop(0)

    c, _, clk = _make_live_app(handler)
    r1 = c.post("/api/v1/trains/lookup", json={"train_number": "12309"})
    assert r1.status_code == 503 and r1.json()["error"]["code"] == "provider_unavailable"
    assert len(hits) == 1

    # Advance past the 5-min live cache TTL (still well inside the 1-hour negative cache window):
    # the recovered provider MUST be consulted and succeed (no 1-hour false negative was written).
    clk.advance(seconds=301)
    r2 = c.post("/api/v1/trains/lookup", json={"train_number": "12309"})
    assert r2.status_code == 200 and r2.json()["train"]["name"] == "Recovered Express"
    assert len(hits) == 2


def test_valid_empty_route_still_returns_404_and_is_negative_cached_for_one_hour():
    hits = []
    empty_route = _clone_fixture_as(RAW_12420, "12325", "Empty Route Express", start_date="2026-12-19")
    empty_route["data"]["route"] = []

    def handler(req):
        hits.append(str(req.url))
        return httpx.Response(200, json=empty_route)

    c, _, clk = _make_live_app(handler)
    r1 = c.post("/api/v1/trains/lookup", json={"train_number": "12325"})
    assert r1.status_code == 404 and r1.json()["error"]["code"] == "unsupported_train"
    assert len(hits) == 1

    # Still blocked by the 1-hour per-date negative cache after 5 min
    clk.advance(seconds=301)
    r2 = c.post("/api/v1/trains/lookup", json={"train_number": "12325"})
    assert r2.status_code == 404 and r2.json()["error"]["code"] == "unsupported_train"
    assert len(hits) == 1
