"""Independent acceptance tests for transitQ H6 U1.

Covers:
  1. Independent arithmetic & asset integrity via raw stdlib struct/linear-scan checks.
  2. Real H4 SQLite + Real H6 U1 end-to-end backend parity (network-denied, pinned clock,
     zero extra rail/weather calls, ETA invariance, and real TrackingState JSON export).
  3. Full API route matrix (/api/v1/predictions, /api/v1/connections/assessments,
     /api/v1/tracking POST/GET/DELETE) and run_monitor coverage, including rollback.

Zero live RailRadar, OpenWeather, or AWS calls.
"""
from __future__ import annotations

import asyncio
from copy import deepcopy
import datetime as dt
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import socket
import struct
import sys
import tempfile

import boto3
from fastapi.testclient import TestClient
import httpx
from moto import mock_aws
import pytest

from app.config import Settings
from app.deps import build_services
from app.engine import APPROVED_MODEL_IDENTITY, clear_predictor_cache
from app.errors import RunNotAvailable
from app.features import scheduled_segment_duration_min
from app.main import create_app
from app.monitor import run_monitor
from app.providers.base import HaltInfo, Provenance, ReplayHint, RunStatus, Sourced, WeatherPoint
from app.providers.railradar_parser import parse_live_status
from app.registry import Registry
from app.risk import POLICY, SessionAlerts, level_for_margin, level_for_probability
from app.storage.dynamo import TABLE_SPEC, DynamoAlertStore, get_table
from app.timeutil import IST, minutes_between, to_ist

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = REPO_ROOT / "backend"
FIXTURES = Path(__file__).parent / "fixtures"
H4_SQLITE_PATH = Path(os.getenv("TRANSITQ_H4_SQLITE") or BACKEND_ROOT / "dist" / "h4_v1.sqlite")
H6_KIT_DIR = Path(os.getenv("TRANSITQ_H6_KIT") or BACKEND_ROOT / "dist")
H6_BIN_PATH = H6_KIT_DIR / "h6_u1_v1.bin"
H6_KIT_PY_PATH = H6_KIT_DIR / "h6_u1.py"
EVIDENCE_DIR = Path(os.getenv("TRANSITQ_EVIDENCE_DIR") or BACKEND_ROOT / "dist" / "evidence")
EVIDENCE_TRACKING_JSON = EVIDENCE_DIR / "real_h4_h6_tracking.json"

EXPECTED_H4_IDENTITY = "fe262467bc763770b7e58019a7baf91f545353b569346d51021af1b66d170428"
EXPECTED_H4_SQLITE_SHA256 = "df9dd2f3f712243752e7ee295acec4909161be3c49659389fb88d57a0078c96a"
EXPECTED_H6_BIN_SHA256 = "209605489a5a5596bc34d10304685122f52e82dca3707208656208a17dcb2390"

H6_EDGES = (30, 60, 120, 240, 480)
H6_COUNTS = (113800, 111431, 145120, 134454, 94914, 78026)
H6_BOUNDS = (0, 113800, 225231, 370351, 504805, 599719, 677745)
H6_PROBABILITY_KIND = "h6_empirical_fixed_deadline"
H6_INTERVAL_METHOD = "h6_u1_duration"

if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from scripts.run_h4_offline import slice_recording_at_station


@pytest.fixture(scope="module", autouse=True)
def require_private_assets():
    missing = [path.name for path in (H4_SQLITE_PATH, H6_BIN_PATH, H6_KIT_PY_PATH)
               if not path.is_file()]
    if missing:
        reason = "Missing private H6 acceptance inputs: " + ", ".join(missing)
        if os.getenv("TRANSITQ_REQUIRE_ASSETS") == "1":
            pytest.fail(reason)
        pytest.skip(reason)


def _load_kit_module():
    spec = importlib.util.spec_from_file_location("fog_h6_kit_u1", H6_KIT_PY_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _independent_raw_buckets() -> tuple[tuple[float, ...], ...]:
    raw = H6_BIN_PATH.read_bytes()
    assert len(raw) == 5421960
    assert hashlib.sha256(raw).hexdigest() == EXPECTED_H6_BIN_SHA256
    total = len(raw) // 8
    assert total == H6_BOUNDS[-1]
    all_vals = struct.unpack(f"<{total}d", raw)
    return tuple(all_vals[lo:hi] for lo, hi in zip(H6_BOUNDS[:-1], H6_BOUNDS[1:]))


def _independent_quantile(sorted_bucket: tuple[float, ...], p: float) -> float:
    n = len(sorted_bucket)
    pos = (n - 1) * p
    j = int(pos)
    frac = pos - j
    x, y = sorted_bucket[j], sorted_bucket[j + 1]
    return x + (y - x) * frac


def _deny_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def _blocked(*args, **kwargs):
        raise AssertionError(f"Live network access is forbidden in acceptance tests: {args!r}")

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", _blocked)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", _blocked)
    monkeypatch.setattr(socket, "create_connection", _blocked)


class CountingRailProvider:
    """Offline RailProvider supporting per-train static or dynamic RunStatus and call counting."""

    def __init__(self, statuses: dict[str, RunStatus | Exception], provenance_fn=None):
        self.statuses = dict(statuses)
        self.provenance_fn = provenance_fn
        self.calls: list[tuple[str, dt.date]] = []

    async def get_run_status(
        self, train_number: str, origin_date: dt.date, replay: ReplayHint | None = None
    ) -> Sourced[RunStatus]:
        self.calls.append((train_number, origin_date))
        entry = self.statuses.get(train_number)
        if entry is None:
            raise AssertionError(f"Unexpected rail lookup for train {train_number}")
        if isinstance(entry, Exception):
            raise entry
        prov = (
            self.provenance_fn(train_number, entry)
            if self.provenance_fn is not None
            else Provenance(
                mode="live",
                source="recorded_offline_acceptance",
                freshness="fetched",
                fetched_at=entry.as_of + dt.timedelta(minutes=2),
                expires_at=entry.as_of + dt.timedelta(minutes=7),
            )
        )
        return Sourced(entry, prov)


class CountingUnavailableWeatherProvider:
    """Offline WeatherProvider returning empty unavailable weather while counting calls."""

    def __init__(self, clock_fn):
        self._clock = clock_fn
        self.calls: list[tuple[str, ...]] = []

    async def get_weather(self, station_codes: list[str]) -> Sourced[list[WeatherPoint]]:
        self.calls.append(tuple(station_codes))
        now = self._clock()
        return Sourced(
            [],
            Provenance(
                mode="live",
                source="unavailable_offline_stub",
                freshness="unavailable",
                fetched_at=now,
                expires_at=now,
            ),
        )


def _load_12004_gzb_status() -> tuple[RunStatus, dt.datetime, dict[str, HaltInfo]]:
    raw = json.loads((FIXTURES / "railradar_live_12004_20261218.json").read_text(encoding="utf-8"))
    sliced = slice_recording_at_station(raw, "GZB")
    status = parse_live_status(sliced, "12004", dt.date(2026, 12, 18))
    clock_now = status.as_of + dt.timedelta(minutes=2)
    halts = {h.code: h for h in status.halts}
    return status, clock_now, halts


def _make_settings(*, tmp_path: Path, h6_enabled: bool = True, h6_path: str | None = None, **overrides) -> Settings:
    kwargs = dict(
        data_mode="live_ml",
        storage="memory",
        model_path=str(H4_SQLITE_PATH),
        h6_enabled=h6_enabled,
        h6_path=str(H6_BIN_PATH) if h6_path is None else h6_path,
        cache_dir=str(tmp_path / "cache"),
    )
    kwargs.update(overrides)
    return Settings(**kwargs)


def _make_client(
    *,
    tmp_path: Path,
    rail: CountingRailProvider,
    clock_fn,
    h6_enabled: bool = True,
    h6_path: str | None = None,
    weather=None,
    table=None,
    **settings_overrides,
):
    clear_predictor_cache()
    weather = weather or CountingUnavailableWeatherProvider(clock_fn)
    settings = _make_settings(tmp_path=tmp_path, h6_enabled=h6_enabled, h6_path=h6_path, **settings_overrides)
    services = build_services(
        settings,
        registry=Registry.from_files(),
        rail=rail,
        weather=weather,
        clock=clock_fn,
        table=table,
    )
    return TestClient(create_app(services), raise_server_exceptions=False), services, weather


def _h6_tier_expected(raw_p_pct: float, priority: int) -> str:
    return level_for_probability(raw_p_pct, priority)


# =============================================================================
# 1. Arithmetic & asset integrity (independent linear scan)
# =============================================================================
class TestH6ArithmeticAndAssetIntegrity:
    def test_asset_hashes_and_independent_linear_scan_counts_with_ties(self):
        assert _sha256_file(H6_BIN_PATH) == EXPECTED_H6_BIN_SHA256
        assert _sha256_file(H4_SQLITE_PATH) == EXPECTED_H4_SQLITE_SHA256

        buckets = _independent_raw_buckets()
        assert tuple(len(b) for b in buckets) == H6_COUNTS

        kit = _load_kit_module()
        u1 = kit.U1(H6_BIN_PATH, EXPECTED_H4_IDENTITY)

        duration_probes = (
            (0, (0.0, 15.0, 29.999)),
            (1, (30.0, 45.0, 59.999)),
            (2, (60.0, 90.0, 119.999)),
            (3, (120.0, 180.0, 239.999)),
            (4, (240.0, 283.0, 479.999)),
            (5, (480.0, 600.0, 960.0)),
        )

        for b_idx, durations in duration_probes:
            bucket = buckets[b_idx]
            # Verify sorted invariant independently
            assert all(bucket[i] <= bucket[i + 1] for i in range(len(bucket) - 1))

            # Collect exact observed tie values from this bucket
            tie_values: list[float] = []
            for i in range(len(bucket) - 1):
                if bucket[i] == bucket[i + 1] and (not tie_values or tie_values[-1] != bucket[i]):
                    tie_values.append(bucket[i])
                    if len(tie_values) >= 3:
                        break
            assert len(tie_values) >= 1, f"Expected observed ties in bucket {b_idx}"

            margins = [
                -60.0,
                -10.0,
                0.0,
                30.0,
                60.0,
                bucket[0],
                bucket[-1],
                *tie_values,
                math.nextafter(tie_values[0], -math.inf),
                math.nextafter(tie_values[0], math.inf),
            ]
            for d in durations:
                assert u1.bucket(d) == b_idx
                for m in margins:
                    expected_k = sum(1 for r in bucket if r > m)
                    expected_n = len(bucket)
                    got_k, got_n = u1.counts(d, m)
                    assert (got_k, got_n) == (expected_k, expected_n), (
                        f"Linear-scan mismatch bucket={b_idx} D={d} M={m}: got {(got_k, got_n)}, "
                        f"expected {(expected_k, expected_n)}"
                    )
                    assert u1.probability(d, m) == expected_k / expected_n

    def test_independent_sorted_quantiles_q10_q90(self):
        buckets = _independent_raw_buckets()
        kit = _load_kit_module()
        u1 = kit.U1(H6_BIN_PATH, EXPECTED_H4_IDENTITY)

        for b_idx, d in enumerate((0.0, 30.0, 60.0, 120.0, 240.0, 480.0)):
            bucket = buckets[b_idx]
            exp_q10 = _independent_quantile(bucket, 0.1)
            exp_q90 = _independent_quantile(bucket, 0.9)
            got_q10, got_q90 = u1.offsets(d)
            assert abs(got_q10 - exp_q10) <= 1e-9
            assert abs(got_q90 - exp_q90) <= 1e-9

    def test_canonical_d180_m30_exact_values(self):
        kit = _load_kit_module()
        u1 = kit.U1(H6_BIN_PATH, EXPECTED_H4_IDENTITY)

        assert u1.counts(180, 30) == (17197, 134454)
        assert u1.probability(180, 30) * 100 == pytest.approx(12.790247965847055, rel=0, abs=1e-12)
        q10, q90 = u1.offsets(180)
        assert q10 == pytest.approx(-26.48564863874527, rel=0, abs=1e-12)
        assert q90 == pytest.approx(36.35763574609552, rel=0, abs=1e-12)

    def test_tamper_and_wrong_h4_identity_rejection(self, tmp_path):
        kit = _load_kit_module()
        raw = bytearray(H6_BIN_PATH.read_bytes())

        # 1-bit flip on a disposable temp copy
        tampered = tmp_path / "h6_u1_tampered.bin"
        raw[12345] ^= 0x01
        tampered.write_bytes(raw)
        with pytest.raises(ValueError):
            kit.U1(tampered, EXPECTED_H4_IDENTITY)

        # Truncated copy
        truncated = tmp_path / "h6_u1_truncated.bin"
        truncated.write_bytes(H6_BIN_PATH.read_bytes()[:-8])
        with pytest.raises(ValueError):
            kit.U1(truncated, EXPECTED_H4_IDENTITY)

        # Wrong H4 identity
        for bad_id in ("wrong", "", "0" * 64, EXPECTED_H4_IDENTITY[:-1] + "9"):
            with pytest.raises(ValueError):
                kit.U1(H6_BIN_PATH, bad_id)

        # Invalid runtime inputs
        u1 = kit.U1(H6_BIN_PATH, EXPECTED_H4_IDENTITY)
        for op in (
            lambda: u1.bucket(-0.1),
            lambda: u1.bucket(float("nan")),
            lambda: u1.bucket(True),
            lambda: u1.counts(180, float("nan")),
            lambda: u1.counts(180, float("inf")),
            lambda: u1.counts(180, False),
        ):
            with pytest.raises(ValueError):
                op()

    def test_backend_app_h6_u1_matches_kit_exactly(self, tmp_path):
        from app.h6_u1 import U1 as AppU1

        kit = _load_kit_module()
        kit_u1 = kit.U1(H6_BIN_PATH, EXPECTED_H4_IDENTITY)
        app_u1 = AppU1(H6_BIN_PATH, EXPECTED_H4_IDENTITY)

        for d in (0, 30, 60, 120, 180, 240, 283, 480, 720):
            assert app_u1.offsets(d) == kit_u1.offsets(d)
            for m in (-60, -10, 0, 13.13, 30, 55.74, 60):
                assert app_u1.counts(d, m) == kit_u1.counts(d, m)
                assert app_u1.probability(d, m) == kit_u1.probability(d, m)

        tampered = tmp_path / "app_tampered.bin"
        b = bytearray(H6_BIN_PATH.read_bytes())
        b[0] ^= 0x80
        tampered.write_bytes(b)
        with pytest.raises(ValueError):
            AppU1(tampered, EXPECTED_H4_IDENTITY)
        with pytest.raises(ValueError):
            AppU1(H6_BIN_PATH, "wrong")


# =============================================================================
# 2. Real H4 SQLite + Real H6 U1 end-to-end backend parity
# =============================================================================
class TestRealH4SQLiteAndRealH6EndToEnd:
    def test_real_h4_h6_parity_eta_invariance_zero_extra_calls_and_evidence_export(
        self, tmp_path, monkeypatch
    ):
        _deny_network(monkeypatch)
        status, clock_now, halts = _load_12004_gzb_status()
        clock_fn = lambda: clock_now

        # Use an unsupported connecting train number (99999) so connecting-train live lookup
        # makes 0 rail calls and uses passenger_entered cleanly.
        payload = {
            "train_number": "12004",
            "origin_date": "2026-12-18",
            "boarding_station": "NDLS",
            "destination_station": "CNB",
            "commitment": {
                "type": "connection",
                "date": "2026-12-18",
                "time": "12:55",
                "buffer_minutes": 15,
                "connecting_train": "99999",
                "connecting_station": "CNB",
            },
        }

        rail_off = CountingRailProvider({"12004": status})
        client_off, services_off, weather_off = _make_client(
            tmp_path=tmp_path / "off", rail=rail_off, clock_fn=clock_fn, h6_enabled=False
        )
        resp_off = client_off.post("/api/v1/predictions", json=payload)
        assert resp_off.status_code == 200, resp_off.text
        off_data = resp_off.json()

        rail_on = CountingRailProvider({"12004": status})
        client_on, services_on, weather_on = _make_client(
            tmp_path=tmp_path / "on", rail=rail_on, clock_fn=clock_fn, h6_enabled=True
        )
        resp_on = client_on.post("/api/v1/predictions", json=payload)
        assert resp_on.status_code == 200, resp_on.text
        on_data = resp_on.json()

        # 1. Prove destination CNB uses real H4 SQLite with approved identity
        assert on_data["destination"]["model_arrival"] is not None
        cnb_stop = next(p for p in on_data["predictions"] if p["station"]["code"] == "CNB")
        assert cnb_stop["basis"] == "trained_model"
        engine_on = services_on.select_engine()
        assert engine_on._get_predictor().model_identity == EXPECTED_H4_IDENTITY
        assert APPROVED_MODEL_IDENTITY == EXPECTED_H4_IDENTITY
        assert EXPECTED_H4_IDENTITY[:12] in (on_data["debug"]["model_version"] or "")
        assert any(EXPECTED_H4_IDENTITY in d for d in on_data["debug"]["diagnostics"])

        # 2. Prove H4 ETA is bit-for-bit identical whether H6 is OFF or ON
        assert on_data["destination"]["predicted_arrival"] == off_data["destination"]["predicted_arrival"]
        assert on_data["destination"]["predicted_delay_minutes"] == off_data["destination"]["predicted_delay_minutes"]
        assert on_data["destination"]["model_arrival"] == off_data["destination"]["model_arrival"]

        # 3. Prove ZERO extra rail or weather calls when H6 is enabled
        assert len(rail_on.calls) == len(rail_off.calls) == 1
        assert len(weather_on.calls) == len(weather_off.calls) == 1

        # 4. Independently recompute D, M, p, risk_level, and prediction_interval from real H4 ETA
        kit = _load_kit_module()
        u1 = kit.U1(H6_BIN_PATH, EXPECTED_H4_IDENTITY)
        d_min = scheduled_segment_duration_min(halts["GZB"].sched_arr, halts["CNB"].sched_arr)
        assert d_min == pytest.approx(283.0)

        h4_eta = to_ist(dt.datetime.fromisoformat(on_data["destination"]["model_arrival"]))
        deadline = to_ist(dt.datetime.fromisoformat(on_data["commitment"]["latest_safe_station_arrival"]))
        margin_min = minutes_between(deadline, h4_eta)
        p_pct = u1.probability(d_min, margin_min) * 100.0
        q10, q90 = u1.offsets(d_min)
        exp_lower = h4_eta + dt.timedelta(minutes=q10)
        exp_upper = h4_eta + dt.timedelta(minutes=q90)

        interval = on_data["destination"]["prediction_interval"]
        assert interval is not None
        assert interval["method"] == H6_INTERVAL_METHOD
        assert interval["nominal_coverage"] == 0.8
        got_lower = to_ist(dt.datetime.fromisoformat(interval["lower"]))
        got_upper = to_ist(dt.datetime.fromisoformat(interval["upper"]))
        assert abs((got_lower - exp_lower).total_seconds()) < 1e-3
        assert abs((got_upper - exp_upper).total_seconds()) < 1e-3

        com = on_data["commitment"]
        assert com["margin_minutes"] == round(margin_min, 1)
        assert com["miss_probability_percent"] == round(p_pct)
        assert com["probability_kind"] == H6_PROBABILITY_KIND
        assert com["risk_basis"] == H6_PROBABILITY_KIND
        assert com["risk_level"] == _h6_tier_expected(p_pct, 5)
        assert com["calibrated"] is False

        # H6 OFF response must NOT carry interval or empirical probability
        assert off_data["destination"]["prediction_interval"] is None
        assert off_data["commitment"]["miss_probability_percent"] is None
        assert off_data["commitment"]["probability_kind"] is None

        # 5. Export one sanitized real TrackingState JSON for Phase 2 Playwright UI verification
        rail_trk = CountingRailProvider({"12004": status})
        client_trk, _, _ = _make_client(
            tmp_path=tmp_path / "trk", rail=rail_trk, clock_fn=clock_fn, h6_enabled=True
        )
        trk_req = {
            "train_number": "12004",
            "boarding_date": "2026-12-18",
            "boarding_station": "NDLS",
            "destination_station": "CNB",
            "commitment": payload["commitment"],
        }
        trk_resp = client_trk.post("/api/v1/tracking", json=trk_req)
        assert trk_resp.status_code == 200, trk_resp.text
        trk_state = trk_resp.json()
        assert trk_state["assessment"]["destination"]["prediction_interval"] is not None
        assert trk_state["assessment"]["commitment"]["probability_kind"] == H6_PROBABILITY_KIND

        # Sanitize session_id only to a deterministic placeholder while keeping exact real assessment
        sanitized = deepcopy(trk_state)
        sanitized["session_id"] = "trk_real_h4_h6_evidence"
        if sanitized["assessment"].get("alerts"):
            sanitized["assessment"]["alerts"]["tracking_session"] = "trk_real_h4_h6_evidence"

        EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
        EVIDENCE_TRACKING_JSON.write_text(json.dumps(sanitized, indent=2) + "\n", encoding="utf-8")
        assert EVIDENCE_TRACKING_JSON.is_file()


# =============================================================================
# 3. Full matrix via API routes & run_monitor
# =============================================================================
class TestH6FullMatrixViaRoutesAndMonitor:
    def test_personal_priority_1_vs_5_same_percent_different_tier(self, tmp_path, monkeypatch):
        _deny_network(monkeypatch)
        status, clock_now, _ = _load_12004_gzb_status()
        rail = CountingRailProvider({"12004": status})
        client, _, _ = _make_client(tmp_path=tmp_path, rail=rail, clock_fn=lambda: clock_now, h6_enabled=True)

        # Deadline 12:40 -> M ~ 31.5 min -> p ~ 18% (P5: warning >=10%, P1: normal <60%)
        req_p1 = {
            "train_number": "12004",
            "origin_date": "2026-12-18",
            "boarding_station": "NDLS",
            "destination_station": "CNB",
            "commitment": {"type": "personal", "date": "2026-12-18", "time": "12:55", "buffer_minutes": 15, "priority": 1},
        }
        req_p5 = deepcopy(req_p1)
        req_p5["commitment"]["priority"] = 5

        r1 = client.post("/api/v1/predictions", json=req_p1)
        r5 = client.post("/api/v1/predictions", json=req_p5)
        assert r1.status_code == 200 and r5.status_code == 200
        d1, d5 = r1.json(), r5.json()

        assert d1["destination"]["predicted_arrival"] == d5["destination"]["predicted_arrival"]
        assert d1["destination"]["prediction_interval"] == d5["destination"]["prediction_interval"]
        assert d1["commitment"]["miss_probability_percent"] == d5["commitment"]["miss_probability_percent"]
        assert d1["commitment"]["probability_kind"] == H6_PROBABILITY_KIND
        assert d5["commitment"]["probability_kind"] == H6_PROBABILITY_KIND
        assert d1["commitment"]["risk_level"] == "normal"
        assert d5["commitment"]["risk_level"] == "warning"

    def test_changed_connecting_departure_live_estimate_vs_passenger_entered(self, tmp_path, monkeypatch):
        _deny_network(monkeypatch)
        status, clock_now, halts = _load_12004_gzb_status()
        # Use clock inside 180-min connection monitoring window (e.g. 10:30 IST, with status as_of 10:25)
        # Keep primary at GZB with fresh as_of = 10:25 so stale=False and ETA stays 12:08:30
        now_in_window = dt.datetime(2026, 12, 18, 10, 30, tzinfo=IST)
        fresh_primary = RunStatus(
            train_number=status.train_number,
            origin_date=status.origin_date,
            last_station_code=status.last_station_code,
            last_reported_at=status.last_reported_at,
            delay_min=status.delay_min,
            as_of=now_in_window - dt.timedelta(minutes=5),
            halts=status.halts,
            arrival_delay_min=status.arrival_delay_min,
            departure_delay_min=status.departure_delay_min,
            delay_basis=status.delay_basis,
        )

        # Connecting train 12003 at CNB: passenger enters 12:35, live estimate delays it to 13:15
        entered_dep = dt.datetime(2026, 12, 18, 12, 35, tzinfo=IST)
        live_dep = dt.datetime(2026, 12, 18, 13, 15, tzinfo=IST)
        conn_halt = HaltInfo(
            "CNB", "Kanpur Central",
            entered_dep - dt.timedelta(minutes=5), entered_dep,
            None, live_dep, "predicted", False,
        )
        conn_status = RunStatus(
            train_number="12003",
            origin_date=dt.date(2026, 12, 18),
            last_station_code="ON",
            last_reported_at=now_in_window - dt.timedelta(minutes=10),
            delay_min=40.0,
            as_of=now_in_window - dt.timedelta(minutes=5),
            halts=(conn_halt,),
            arrival_delay_min=40.0,
            departure_delay_min=40.0,
            delay_basis="arrival",
        )

        req = {
            "train_number": "12004",
            "origin_date": "2026-12-18",
            "boarding_station": "NDLS",
            "destination_station": "CNB",
            "commitment": {
                "type": "connection",
                "date": "2026-12-18",
                "time": "12:35",
                "buffer_minutes": 15,
                "connecting_train": "12003",
                "connecting_station": "CNB",
            },
        }

        # Case A: live_estimate available -> uses 13:15 (deadline 13:00 -> M ~ 51.5 min -> ~11%)
        rail_live = CountingRailProvider({"12004": fresh_primary, "12003": conn_status})
        c_live, _, _ = _make_client(tmp_path=tmp_path / "live", rail=rail_live, clock_fn=lambda: now_in_window)
        r_live = c_live.post("/api/v1/connections/assessments", json=req)
        assert r_live.status_code == 200, r_live.text
        d_live = r_live.json()

        # Case B: passenger_entered fallback (outside monitoring window at clock 06:52 -> not_checked)
        rail_pe = CountingRailProvider({"12004": status})
        c_pe, _, _ = _make_client(tmp_path=tmp_path / "pe", rail=rail_pe, clock_fn=lambda: clock_now)
        r_pe = c_pe.post("/api/v1/connections/assessments", json=req)
        assert r_pe.status_code == 200, r_pe.text
        d_pe = r_pe.json()

        assert d_live["commitment"]["connection"]["departure"]["used_source"] == "live_estimate"
        assert d_live["commitment"]["connection"]["departure"]["used"].startswith("2026-12-18T13:15")
        assert d_pe["commitment"]["connection"]["departure"]["used_source"] == "passenger_entered"
        assert d_pe["commitment"]["connection"]["departure"]["used"].startswith("2026-12-18T12:35")

        # Independently check both probabilities against U1
        kit = _load_kit_module()
        u1 = kit.U1(H6_BIN_PATH, EXPECTED_H4_IDENTITY)
        d_min = scheduled_segment_duration_min(halts["GZB"].sched_arr, halts["CNB"].sched_arr)
        h4_eta = to_ist(dt.datetime.fromisoformat(d_live["destination"]["model_arrival"]))
        exp_live_p = u1.probability(d_min, minutes_between(live_dep - dt.timedelta(minutes=15), h4_eta)) * 100.0
        exp_pe_p = u1.probability(d_min, minutes_between(entered_dep - dt.timedelta(minutes=15), h4_eta)) * 100.0

        assert d_live["commitment"]["miss_probability_percent"] == round(exp_live_p)
        assert d_pe["commitment"]["miss_probability_percent"] == round(exp_pe_p)
        assert d_live["commitment"]["miss_probability_percent"] < d_pe["commitment"]["miss_probability_percent"]

    def test_exact_rounding_boundaries_around_priority_5_cutoffs_10_and_30(self, tmp_path, monkeypatch):
        """Test both sides of P5 warning (10%) and critical (30%) cutoffs including 9.81% / 10.06% and 29.71% / 30.59%."""
        _deny_network(monkeypatch)
        status, clock_now, halts = _load_12004_gzb_status()
        rail = CountingRailProvider({"12004": status})
        client, _, _ = _make_client(tmp_path=tmp_path, rail=rail, clock_fn=lambda: clock_now)

        kit = _load_kit_module()
        u1 = kit.U1(H6_BIN_PATH, EXPECTED_H4_IDENTITY)
        d_min = scheduled_segment_duration_min(halts["GZB"].sched_arr, halts["CNB"].sched_arr)

        # For 12004 GZB->CNB (h4_eta = 12:08:29.904226+05:30, buffer=0):
        #   13:07 -> p=9.39% (round=9)  -> normal
        #   13:05 -> p=9.81% (round=10) -> below 10.0% raw threshold -> normal (policy uses raw p, not rounded int)
        #   13:04 -> p=10.06% (round=10)-> >= 10.0% raw threshold -> warning
        #   12:23 -> p=28.84% (round=29)-> warning
        #   12:22 -> p=29.71% (round=30)-> below 30.0% raw threshold -> warning
        #   12:21 -> p=30.59% (round=31)-> >= 30.0% raw threshold -> critical
        probes = [
            ("13:07", 9, "normal"),
            ("13:05", 10, "normal"),
            ("13:04", 10, "warning"),
            ("12:23", 29, "warning"),
            ("12:22", 30, "warning"),
            ("12:21", 31, "critical"),
        ]
        for hhmm, exp_round, exp_level in probes:
            r = client.post("/api/v1/predictions", json={
                "train_number": "12004",
                "origin_date": "2026-12-18",
                "boarding_station": "NDLS",
                "destination_station": "CNB",
                "commitment": {
                    "type": "personal", "date": "2026-12-18", "time": hhmm,
                    "buffer_minutes": 0, "priority": 5,
                },
            })
            assert r.status_code == 200, r.text
            d = r.json()
            h4_eta = to_ist(dt.datetime.fromisoformat(d["destination"]["model_arrival"]))
            dl = to_ist(dt.datetime.fromisoformat(d["commitment"]["latest_safe_station_arrival"]))
            raw_p = u1.probability(d_min, minutes_between(dl, h4_eta)) * 100.0
            assert round(raw_p) == exp_round
            assert _h6_tier_expected(raw_p, 5) == exp_level
            assert d["commitment"]["miss_probability_percent"] == exp_round
            assert d["commitment"]["risk_level"] == exp_level, (
                f"Boundary mismatch at {hhmm} (raw_p={raw_p:.6f}%): got {d['commitment']['risk_level']}, expected {exp_level}"
            )

    def test_zero_and_negative_margins_never_automatically_100(self, tmp_path, monkeypatch):
        _deny_network(monkeypatch)
        status, clock_now, halts = _load_12004_gzb_status()
        rail = CountingRailProvider({"12004": status})
        client, _, _ = _make_client(tmp_path=tmp_path, rail=rail, clock_fn=lambda: clock_now)

        kit = _load_kit_module()
        u1 = kit.U1(H6_BIN_PATH, EXPECTED_H4_IDENTITY)
        d_min = scheduled_segment_duration_min(halts["GZB"].sched_arr, halts["CNB"].sched_arr)

        # Near-zero margin (12:09 -> +0.5m, 12:08 -> -0.5m) and negative margins (11:58 -> -10.5m, 11:08 -> -60.5m)
        for hhmm in ("12:09", "12:08", "11:58", "11:08"):
            r = client.post("/api/v1/predictions", json={
                "train_number": "12004",
                "origin_date": "2026-12-18",
                "boarding_station": "NDLS",
                "destination_station": "CNB",
                "commitment": {
                    "type": "personal", "date": "2026-12-18", "time": hhmm,
                    "buffer_minutes": 0, "priority": 5,
                },
            })
            assert r.status_code == 200, r.text
            d = r.json()
            h4_eta = to_ist(dt.datetime.fromisoformat(d["destination"]["model_arrival"]))
            dl = to_ist(dt.datetime.fromisoformat(d["commitment"]["latest_safe_station_arrival"]))
            m = minutes_between(dl, h4_eta)
            exp_p = u1.probability(d_min, m) * 100.0
            assert d["commitment"]["miss_probability_percent"] == round(exp_p)
            assert d["commitment"]["miss_probability_percent"] < 100
            assert d["commitment"]["probability_kind"] == H6_PROBABILITY_KIND

    def test_midnight_rollover_interval_and_probability(self, tmp_path, monkeypatch):
        _deny_network(monkeypatch)
        status, _, halts = _load_12004_gzb_status()
        # Shift all timestamps forward by +11h 45m so CNB H4 ETA falls at ~23:53 IST on Dec 18,
        # causing q90 upper bound (+55.7m) to cross midnight into Dec 19 (~00:49 IST).
        shift = dt.timedelta(hours=11, minutes=45)
        shifted_halts = tuple(
            HaltInfo(
                code=h.code,
                name=h.name,
                sched_arr=(h.sched_arr + shift) if h.sched_arr else None,
                sched_dep=(h.sched_dep + shift) if h.sched_dep else None,
                arr=(h.arr + shift) if h.arr else None,
                dep=(h.dep + shift) if h.dep else None,
                provenance=h.provenance,
                departed=h.departed,
            )
            for h in status.halts
        )
        shifted_status = RunStatus(
            train_number=status.train_number,
            origin_date=status.origin_date,
            last_station_code=status.last_station_code,
            last_reported_at=status.last_reported_at + shift,
            delay_min=status.delay_min,
            as_of=status.as_of + shift,
            halts=shifted_halts,
            arrival_delay_min=status.arrival_delay_min,
            departure_delay_min=status.departure_delay_min,
            delay_basis=status.delay_basis,
        )
        clock_now = shifted_status.as_of + dt.timedelta(minutes=2)
        rail = CountingRailProvider({"12004": shifted_status})
        client, _, _ = _make_client(tmp_path=tmp_path, rail=rail, clock_fn=lambda: clock_now)

        r = client.post("/api/v1/predictions", json={
            "train_number": "12004",
            "origin_date": "2026-12-18",
            "boarding_station": "NDLS",
            "destination_station": "CNB",
            "commitment": {
                "type": "personal", "date": "2026-12-19", "time": "00:40",
                "buffer_minutes": 15, "priority": 5,
            },
        })
        assert r.status_code == 200, r.text
        d = r.json()
        interval = d["destination"]["prediction_interval"]
        assert interval is not None
        lo = to_ist(dt.datetime.fromisoformat(interval["lower"]))
        hi = to_ist(dt.datetime.fromisoformat(interval["upper"]))
        eta = to_ist(dt.datetime.fromisoformat(d["destination"]["model_arrival"]))
        assert lo.date() == dt.date(2026, 12, 18)
        assert eta.date() == dt.date(2026, 12, 18)
        assert hi.date() == dt.date(2026, 12, 19)

        kit = _load_kit_module()
        u1 = kit.U1(H6_BIN_PATH, EXPECTED_H4_IDENTITY)
        d_min = scheduled_segment_duration_min(halts["GZB"].sched_arr, halts["CNB"].sched_arr)
        dl = to_ist(dt.datetime.fromisoformat(d["commitment"]["latest_safe_station_arrival"]))
        exp_p = u1.probability(d_min, minutes_between(dl, eta)) * 100.0
        assert d["commitment"]["miss_probability_percent"] == round(exp_p)
        assert d["commitment"]["probability_kind"] == H6_PROBABILITY_KIND

    def test_no_commitment_still_returns_prediction_interval(self, tmp_path, monkeypatch):
        _deny_network(monkeypatch)
        status, clock_now, _ = _load_12004_gzb_status()
        rail = CountingRailProvider({"12004": status})
        client, _, _ = _make_client(tmp_path=tmp_path, rail=rail, clock_fn=lambda: clock_now)

        r = client.post("/api/v1/predictions", json={
            "train_number": "12004",
            "origin_date": "2026-12-18",
            "boarding_station": "NDLS",
            "destination_station": "CNB",
            "commitment": {"type": "none"},
        })
        assert r.status_code == 200, r.text
        d = r.json()
        assert d["commitment"] is None
        assert d["destination"]["model_arrival"] is not None
        assert d["destination"]["prediction_interval"] is not None
        assert d["destination"]["prediction_interval"]["method"] == H6_INTERVAL_METHOD
        assert d["destination"]["prediction_interval"]["nominal_coverage"] == 0.8

    def test_factual_gates_suppress_probability_and_interval_appropriately(self, tmp_path, monkeypatch):
        _deny_network(monkeypatch)
        status, clock_now, halts = _load_12004_gzb_status()

        # 1) unconfirmed connecting departure (past passenger-entered time with no live confirmation)
        now_past_conn = dt.datetime(2026, 12, 18, 11, 10, tzinfo=IST)
        fresh_status = RunStatus(
            status.train_number, status.origin_date, status.last_station_code,
            status.last_reported_at, status.delay_min, now_past_conn - dt.timedelta(minutes=2),
            status.halts, status.arrival_delay_min, status.departure_delay_min, status.delay_basis,
        )
        c_unconf, _, _ = _make_client(
            tmp_path=tmp_path / "unconf",
            rail=CountingRailProvider({"12004": fresh_status}),
            clock_fn=lambda: now_past_conn,
        )
        r_unconf = c_unconf.post("/api/v1/predictions", json={
            "train_number": "12004", "origin_date": "2026-12-18",
            "boarding_station": "NDLS", "destination_station": "CNB",
            "commitment": {
                "type": "connection", "date": "2026-12-18", "time": "11:00",
                "buffer_minutes": 15, "connecting_train": "99999", "connecting_station": "CNB",
            },
        })
        assert r_unconf.status_code == 200
        d_unconf = r_unconf.json()
        assert d_unconf["commitment"]["connection_status"] == "unconfirmed"
        assert d_unconf["commitment"]["risk_level"] == "unknown"
        assert d_unconf["commitment"]["miss_probability_percent"] is None
        assert d_unconf["commitment"]["probability_kind"] is None

        # 2) departed connecting departure
        dep_time = dt.datetime(2026, 12, 18, 11, 0, tzinfo=IST)
        conn_dep = RunStatus(
            "12003", dt.date(2026, 12, 18), "ON", now_past_conn - dt.timedelta(minutes=5),
            0.0, now_past_conn - dt.timedelta(minutes=2),
            halts=(HaltInfo("CNB", "Kanpur Central", dep_time - dt.timedelta(minutes=5), dep_time, None, dep_time, "observed", True),),
            arrival_delay_min=0.0, departure_delay_min=0.0, delay_basis="departure",
        )
        primary_seen_after = RunStatus(
            status.train_number, status.origin_date, status.last_station_code,
            dep_time + dt.timedelta(minutes=5), status.delay_min, now_past_conn - dt.timedelta(minutes=2),
            status.halts, status.arrival_delay_min, status.departure_delay_min, status.delay_basis,
        )
        c_dep, _, _ = _make_client(
            tmp_path=tmp_path / "dep",
            rail=CountingRailProvider({"12004": primary_seen_after, "12003": conn_dep}),
            clock_fn=lambda: now_past_conn,
        )
        r_dep = c_dep.post("/api/v1/predictions", json={
            "train_number": "12004", "origin_date": "2026-12-18",
            "boarding_station": "NDLS", "destination_station": "CNB",
            "commitment": {
                "type": "connection", "date": "2026-12-18", "time": "11:00",
                "buffer_minutes": 15, "connecting_train": "12003", "connecting_station": "CNB",
            },
        })
        assert r_dep.status_code == 200
        d_dep = r_dep.json()
        assert d_dep["commitment"]["connection_status"] == "departed"
        assert d_dep["commitment"]["risk_level"] == "missed"
        assert d_dep["commitment"]["miss_probability_percent"] is None
        assert d_dep["commitment"]["probability_kind"] is None

        # 3) actual_arrival / completed journey
        raw_full = json.loads((FIXTURES / "railradar_live_12004_20261218.json").read_text(encoding="utf-8"))
        completed_status = parse_live_status(raw_full, "12004", dt.date(2026, 12, 18))
        c_done, _, _ = _make_client(
            tmp_path=tmp_path / "done",
            rail=CountingRailProvider({"12004": completed_status}),
            clock_fn=lambda: completed_status.as_of + dt.timedelta(minutes=2),
        )
        r_done = c_done.post("/api/v1/predictions", json={
            "train_number": "12004", "origin_date": "2026-12-18",
            "boarding_station": "NDLS", "destination_station": "CNB",
            "commitment": {"type": "personal", "date": "2026-12-18", "time": "12:55", "buffer_minutes": 15, "priority": 5},
        })
        assert r_done.status_code == 200
        d_done = r_done.json()
        assert d_done["journey_status"] == "completed"
        assert d_done["destination"]["actual_arrival"] is not None
        assert d_done["destination"]["prediction_interval"] is None
        assert d_done["commitment"]["miss_probability_percent"] is None
        assert d_done["commitment"]["probability_kind"] is None

        # 4) overdue primary prediction (clock past H4 ETA 12:08:30 while train still reported at GZB)
        now_overdue = dt.datetime(2026, 12, 18, 12, 20, tzinfo=IST)
        overdue_status = RunStatus(
            status.train_number, status.origin_date, status.last_station_code,
            status.last_reported_at, status.delay_min, now_overdue - dt.timedelta(minutes=2),
            status.halts, status.arrival_delay_min, status.departure_delay_min, status.delay_basis,
        )
        c_over, _, _ = _make_client(
            tmp_path=tmp_path / "overdue",
            rail=CountingRailProvider({"12004": overdue_status}),
            clock_fn=lambda: now_overdue,
        )
        r_over = c_over.post("/api/v1/predictions", json={
            "train_number": "12004", "origin_date": "2026-12-18",
            "boarding_station": "NDLS", "destination_station": "CNB",
            "commitment": {"type": "personal", "date": "2026-12-18", "time": "12:55", "buffer_minutes": 15, "priority": 5},
        })
        assert r_over.status_code == 200
        d_over = r_over.json()
        assert d_over["destination"]["prediction_status"] == "overdue"
        assert d_over["destination"]["prediction_interval"] is None
        assert d_over["commitment"]["miss_probability_percent"] is None
        assert d_over["commitment"]["probability_kind"] is None

        # 5) stale observation (clock 60 min after as_of)
        now_stale = status.as_of + dt.timedelta(minutes=60)
        c_stale, _, _ = _make_client(
            tmp_path=tmp_path / "stale",
            rail=CountingRailProvider({"12004": status}),
            clock_fn=lambda: now_stale,
        )
        r_stale = c_stale.post("/api/v1/predictions", json={
            "train_number": "12004", "origin_date": "2026-12-18",
            "boarding_station": "NDLS", "destination_station": "CNB",
            "commitment": {"type": "personal", "date": "2026-12-18", "time": "12:55", "buffer_minutes": 15, "priority": 5},
        })
        assert r_stale.status_code == 200
        d_stale = r_stale.json()
        assert d_stale["stale"] is True
        assert d_stale["destination"]["prediction_interval"] is None
        assert d_stale["commitment"]["miss_probability_percent"] is None
        assert d_stale["commitment"]["probability_kind"] is None

        # 6) cancelled and not-started runs -> 409
        for reason, code in (("cancelled", "train_cancelled"), ("not_started", "train_not_started")):
            c_na, _, _ = _make_client(
                tmp_path=tmp_path / reason,
                rail=CountingRailProvider({"12004": RunNotAvailable(f"Train {reason}", reason=reason)}),
                clock_fn=lambda: clock_now,
            )
            r_na = c_na.post("/api/v1/predictions", json={
                "train_number": "12004", "origin_date": "2026-12-18",
                "boarding_station": "NDLS", "destination_station": "CNB",
                "commitment": {"type": "personal", "date": "2026-12-18", "time": "12:55", "buffer_minutes": 15, "priority": 5},
            })
            assert r_na.status_code == 409
            assert r_na.json()["error"]["code"] == code

    def test_mixed_h4_intermediate_and_terminal_destination_suppresses_h6(self, tmp_path, monkeypatch):
        """12004 at GZB heading to terminal LJN: intermediates use H4, terminal LJN uses carry-forward -> no H6."""
        _deny_network(monkeypatch)
        status, clock_now, _ = _load_12004_gzb_status()
        rail = CountingRailProvider({"12004": status})
        client, _, _ = _make_client(tmp_path=tmp_path, rail=rail, clock_fn=lambda: clock_now)

        r = client.post("/api/v1/predictions", json={
            "train_number": "12004",
            "origin_date": "2026-12-18",
            "boarding_station": "NDLS",
            "destination_station": "LJN",
            "commitment": {"type": "personal", "date": "2026-12-18", "time": "14:00", "buffer_minutes": 15, "priority": 5},
        })
        assert r.status_code == 200, r.text
        d = r.json()
        by_code = {p["station"]["code"]: p["basis"] for p in d["predictions"]}
        assert by_code["CNB"] == "trained_model"
        assert by_code["LJN"] == "terminal_carry_forward"
        assert d["destination"]["model_arrival"] is None
        assert d["destination"]["prediction_interval"] is None
        assert d["commitment"]["miss_probability_percent"] is None
        assert d["commitment"]["probability_kind"] is None
        assert d["commitment"]["risk_basis"] == "heuristic_margin_provisional_sigma"

    def test_missing_or_corrupt_h6_asset_falls_back_gracefully_never_500_or_demo(self, tmp_path, monkeypatch):
        _deny_network(monkeypatch)
        status, clock_now, _ = _load_12004_gzb_status()

        corrupt = tmp_path / "corrupt_h6.bin"
        raw = bytearray(H6_BIN_PATH.read_bytes())
        raw[42] ^= 0xFF
        corrupt.write_bytes(raw)

        for label, bad_path in (("missing", str(tmp_path / "does_not_exist.bin")), ("corrupt", str(corrupt))):
            rail = CountingRailProvider({"12004": status})
            client, _, _ = _make_client(
                tmp_path=tmp_path / label, rail=rail, clock_fn=lambda: clock_now,
                h6_enabled=True, h6_path=bad_path,
            )
            r = client.post("/api/v1/predictions", json={
                "train_number": "12004",
                "origin_date": "2026-12-18",
                "boarding_station": "NDLS",
                "destination_station": "CNB",
                "commitment": {"type": "personal", "date": "2026-12-18", "time": "12:55", "buffer_minutes": 15, "priority": 5},
            })
            assert r.status_code == 200, f"{label}: {r.text}"
            d = r.json()
            assert d["destination"]["model_arrival"] is not None
            assert d["destination"]["prediction_interval"] is None
            assert d["commitment"]["miss_probability_percent"] is None
            assert d["commitment"]["probability_kind"] is None
            assert d["commitment"]["risk_basis"] == "heuristic_margin_provisional_sigma"

    def test_legacy_unlabelled_alert_history_memory_and_dynamo_no_crash_percent_suppressed(
        self, tmp_path, monkeypatch
    ):
        _deny_network(monkeypatch)
        status, clock_now, _ = _load_12004_gzb_status()

        # 1) Memory store legacy alert without probability_kind
        rail_mem = CountingRailProvider({"12004": status})
        client_mem, services_mem, _ = _make_client(
            tmp_path=tmp_path / "mem", rail=rail_mem, clock_fn=lambda: clock_now
        )
        sid = "legacy_mem_sid"
        services_mem.alerts._sessions[sid] = SessionAlerts(
            previous=None,
            history=[{
                "level": "warning",
                "probability_percent": 27,
                "message": "Legacy warning",
                "at": clock_now - dt.timedelta(minutes=15),
            }],
        )
        # Query with an unconfirmed/unknown state so history is returned verbatim through _alerts
        r_mem = client_mem.post("/api/v1/predictions", json={
            "train_number": "12004", "origin_date": "2026-12-18",
            "boarding_station": "NDLS", "destination_station": "CNB",
            "session_id": sid,
            "commitment": {
                "type": "connection", "date": "2026-12-18", "time": "06:30",
                "buffer_minutes": 15, "connecting_train": "99999", "connecting_station": "CNB",
            },
        })
        assert r_mem.status_code == 200, r_mem.text
        recent_mem = r_mem.json()["alerts"]["recent"]
        assert len(recent_mem) == 1
        assert recent_mem[0]["probability_percent"] is None
        assert recent_mem[0]["probability_kind"] is None

        # 2) DynamoDB store (moto) legacy alert item without probability_kind
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
        monkeypatch.setenv("AWS_SESSION_TOKEN", "testing")
        monkeypatch.setenv("AWS_DEFAULT_REGION", "ap-south-1")
        with mock_aws():
            boto3.client("dynamodb", region_name="ap-south-1").create_table(TableName="fog-h6-legacy", **TABLE_SPEC)
            table = get_table("fog-h6-legacy", "ap-south-1")
            dyn_sid = "legacy_dyn_sid"
            table.put_item(Item={
                "pk": f"TRACK#{dyn_sid}",
                "sk": "ALERTS",
                "version": 1,
                "ttl": int((clock_now + dt.timedelta(hours=24)).timestamp()),
                "data": json.dumps({
                    "previous": {"level": "warning", "probability": 27, "margin_min": 20.0},
                    "history": [{
                        "level": "warning",
                        "probability_percent": 27,
                        "message": "Legacy dynamo warning",
                        "at": (clock_now - dt.timedelta(minutes=15)).isoformat(),
                    }],
                }),
            })
            rail_dyn = CountingRailProvider({"12004": status})
            client_dyn, _, _ = _make_client(
                tmp_path=tmp_path / "dyn",
                rail=rail_dyn,
                clock_fn=lambda: clock_now,
                storage="dynamodb",
                dynamodb_table="fog-h6-legacy",
                table=table,
            )
            r_dyn = client_dyn.post("/api/v1/predictions", json={
                "train_number": "12004", "origin_date": "2026-12-18",
                "boarding_station": "NDLS", "destination_station": "CNB",
                "session_id": dyn_sid,
                "commitment": {
                    "type": "connection", "date": "2026-12-18", "time": "06:30",
                    "buffer_minutes": 15, "connecting_train": "99999", "connecting_station": "CNB",
                },
            })
            assert r_dyn.status_code == 200, r_dyn.text
            recent_dyn = r_dyn.json()["alerts"]["recent"]
            assert len(recent_dyn) == 1
            assert recent_dyn[0]["probability_percent"] is None
            assert recent_dyn[0]["probability_kind"] is None

    def test_tracking_lifecycle_duplicate_and_10pp_dedup_via_routes_and_monitor(
        self, tmp_path, monkeypatch
    ):
        _deny_network(monkeypatch)
        status, clock_now, _ = _load_12004_gzb_status()
        clock = {"now": clock_now}

        def _status_with_arrival_delay(arr_delay: float) -> RunStatus:
            return RunStatus(
                train_number=status.train_number,
                origin_date=status.origin_date,
                last_station_code=status.last_station_code,
                last_reported_at=status.last_reported_at,
                delay_min=arr_delay,
                as_of=clock["now"] - dt.timedelta(minutes=2),
                halts=status.halts,
                arrival_delay_min=arr_delay,
                departure_delay_min=arr_delay,
                delay_basis="arrival",
            )

        # Start at arrival_delay=8 -> CNB H4 ETA 12:08:30; deadline 12:55 (time 13:10, buf 15) -> M~46.5m -> p~12% (warning)
        rail = CountingRailProvider({"12004": _status_with_arrival_delay(8.0)})
        client, services, _ = _make_client(tmp_path=tmp_path, rail=rail, clock_fn=lambda: clock["now"])

        trk_body = {
            "train_number": "12004",
            "boarding_date": "2026-12-18",
            "boarding_station": "NDLS",
            "destination_station": "CNB",
            "commitment": {
                "type": "personal", "date": "2026-12-18", "time": "13:10",
                "buffer_minutes": 15, "priority": 5,
            },
        }
        idem_key = "h6-acceptance-idem-key-0001"
        c1 = client.post("/api/v1/tracking", json=trk_body, headers={"Idempotency-Key": idem_key})
        assert c1.status_code == 200, c1.text
        d1 = c1.json()
        sid = d1["session_id"]
        p_initial = d1["assessment"]["commitment"]["miss_probability_percent"]
        assert d1["assessment"]["commitment"]["risk_level"] == "warning"
        assert len(d1["assessment"]["alerts"]["new"]) == 1
        assert d1["assessment"]["alerts"]["new"][0]["probability_percent"] == p_initial
        assert d1["assessment"]["alerts"]["new"][0]["probability_kind"] == H6_PROBABILITY_KIND

        # Duplicate POST with same Idempotency-Key replays existing session and deduplicates alert
        c_dup = client.post("/api/v1/tracking", json=trk_body, headers={"Idempotency-Key": idem_key})
        assert c_dup.status_code == 200
        d_dup = c_dup.json()
        assert d_dup["session_id"] == sid
        assert d_dup["replayed"] is True
        assert d_dup["assessment"]["alerts"]["new"] == []

        # GET refresh with tiny shift (<10 percentage points, still warning) -> deduplicated (no new alert)
        clock["now"] = clock["now"] + dt.timedelta(minutes=10)
        rail.statuses["12004"] = _status_with_arrival_delay(12.0)
        g_small = client.get(f"/api/v1/tracking/{sid}")
        assert g_small.status_code == 200
        d_small = g_small.json()
        p_small = d_small["assessment"]["commitment"]["miss_probability_percent"]
        assert d_small["assessment"]["commitment"]["risk_level"] == "warning"
        assert abs(p_small - p_initial) < 10
        assert d_small["assessment"]["alerts"]["new"] == []

        # Larger shift within same "warning" tier with >=10 percentage point jump (13% -> 25%) -> run_monitor raises alert
        clock["now"] = clock["now"] + dt.timedelta(minutes=10)
        rail.statuses["12004"] = _status_with_arrival_delay(40.0)
        summary = asyncio.run(run_monitor(services))
        assert summary["sessions"] == 1 and summary["assessed"] == 1 and summary["errors"] == 0
        assert summary["alerts_raised"] == 1

        # Verify via GET that recent history recorded both alerts with empirical provenance and no new dup on GET
        g_after = client.get(f"/api/v1/tracking/{sid}")
        assert g_after.status_code == 200
        d_after = g_after.json()
        p_jump = d_after["assessment"]["commitment"]["miss_probability_percent"]
        assert d_after["assessment"]["commitment"]["risk_level"] == "warning"
        assert abs(p_jump - p_initial) >= 10
        assert d_after["assessment"]["alerts"]["new"] == []
        recent = d_after["assessment"]["alerts"]["recent"]
        assert len(recent) == 2
        assert recent[0]["probability_percent"] == p_jump
        assert recent[0]["probability_kind"] == H6_PROBABILITY_KIND
        assert recent[1]["probability_percent"] == p_initial
        assert recent[1]["probability_kind"] == H6_PROBABILITY_KIND

        # DELETE closes tracking session cleanly
        del_resp = client.delete(f"/api/v1/tracking/{sid}")
        assert del_resp.status_code == 204
        assert client.get(f"/api/v1/tracking/{sid}").status_code == 404

    def test_rollback_restart_with_h6_disabled_restores_heuristic_behavior_and_same_eta(
        self, tmp_path, monkeypatch
    ):
        _deny_network(monkeypatch)
        status, clock_now, _ = _load_12004_gzb_status()
        payload = {
            "train_number": "12004",
            "origin_date": "2026-12-18",
            "boarding_station": "NDLS",
            "destination_station": "CNB",
            "commitment": {"type": "personal", "date": "2026-12-18", "time": "12:55", "buffer_minutes": 15, "priority": 5},
        }

        c_on, _, _ = _make_client(
            tmp_path=tmp_path / "on", rail=CountingRailProvider({"12004": status}),
            clock_fn=lambda: clock_now, h6_enabled=True,
        )
        d_on = c_on.post("/api/v1/predictions", json=payload).json()
        assert d_on["destination"]["prediction_interval"] is not None
        assert d_on["commitment"]["miss_probability_percent"] is not None

        # Simulate restart with FOG_H6_ENABLED=0
        c_rollback, _, _ = _make_client(
            tmp_path=tmp_path / "rollback", rail=CountingRailProvider({"12004": status}),
            clock_fn=lambda: clock_now, h6_enabled=False, h6_path="",
        )
        d_rb = c_rollback.post("/api/v1/predictions", json=payload).json()

        assert d_rb["destination"]["predicted_arrival"] == d_on["destination"]["predicted_arrival"]
        assert d_rb["destination"]["predicted_delay_minutes"] == d_on["destination"]["predicted_delay_minutes"]
        assert d_rb["destination"]["model_arrival"] == d_on["destination"]["model_arrival"]
        assert d_rb["destination"]["prediction_interval"] is None
        assert d_rb["commitment"]["miss_probability_percent"] is None
        assert d_rb["commitment"]["probability_kind"] is None
        assert d_rb["commitment"]["risk_basis"] == "heuristic_margin_provisional_sigma"
        expected_heuristic = level_for_margin(d_rb["commitment"]["margin_minutes"], 5, 30.0)
        assert d_rb["commitment"]["risk_level"] == expected_heuristic
