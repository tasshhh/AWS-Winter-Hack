"""Offline unit & integration tests for Fog Mode H6 U1 empirical residual uncertainty.

Zero live railway, weather, or AWS calls. Uses the real approved H4 SQLite artifact and
real H6 U1 binary when present locally, plus deterministic in-memory / moto fakes.
"""
from __future__ import annotations

import asyncio
import copy
import datetime as dt
import json
import math
import os
import tempfile
from pathlib import Path

import boto3
import pytest
from fastapi.testclient import TestClient
from moto import mock_aws

from app.config import Settings
from app.deps import build_services, clear_h6_cache
from app.engine import (
    APPROVED_MODEL_IDENTITY,
    EngineResult,
    PredictionContext,
    PredictionEngine,
    StopPrediction,
    TrainedModelEngine,
    clear_predictor_cache,
)
from app.h6_u1 import ASSET, BOUNDS, COUNTS, EDGES, H4, U1
from app.main import create_app
from app.monitor import run_monitor
from app.providers.base import HaltInfo, Provenance, RunStatus, Sourced
from app.providers.fixture import UnavailableWeatherProvider
from app.registry import Registry
from app.risk import AlertStore, Notified, POLICY, level_for_probability, should_alert
from app.service import _kind, predict_journey
from app.storage.dynamo import TABLE_SPEC, DynamoAlertStore, get_table
from app.timeutil import IST, ist_datetime

REPO_ROOT = Path(__file__).resolve().parents[2]
H4_SQLITE = Path(os.getenv("TRANSITQ_H4_SQLITE") or REPO_ROOT / "backend" / "dist" / "h4_v1.sqlite")
H6_BIN = Path(os.getenv("TRANSITQ_H6_KIT") or REPO_ROOT / "backend" / "dist") / "h6_u1_v1.bin"
HAS_REAL_ASSETS = H4_SQLITE.is_file() and H6_BIN.is_file()

D = dt.date(2026, 12, 18)


def _ist(h: int, m: int = 0, s: int = 0) -> dt.datetime:
    return dt.datetime(2026, 12, 18, h, m, s, tzinfo=IST)


class _StaticRail:
    def __init__(self, status: RunStatus, provenance: Provenance | None = None):
        self.status = status
        self.provenance = provenance or Provenance("live", "test", "fetched", status.as_of, status.as_of)

    async def get_run_status(self, train_number: str, origin_date: dt.date, replay=None):
        return Sourced(self.status, self.provenance)


class _StubTrainedEngine(PredictionEngine):
    """Deterministic stub emitting controlled StopPrediction provenance for boundary tests."""

    method = "trained_model"

    def __init__(
        self,
        delay_min: float,
        duration_min: float,
        *,
        identity: str | None = H4,
        config_name: str | None = "H4_s1_k10",
        variant: str | None = "H4",
        min_support: int | None = 1,
        k: float | None = 10.0,
        skip_indices: set[int] | None = None,
    ):
        self.delay_min = delay_min
        self.duration_min = duration_min
        self.identity = identity
        self.config_name = config_name
        self.variant = variant
        self.min_support = min_support
        self.k = k
        self.skip_indices = skip_indices or set()

    def is_available(self) -> bool:
        return True

    def predict(self, ctx: PredictionContext) -> EngineResult:
        preds = tuple(
            StopPrediction(
                i,
                self.delay_min,
                scheduled_segment_duration_min=self.duration_min,
                model_identity=self.identity,
                model_config_name=self.config_name,
                model_variant=self.variant,
                model_min_support=self.min_support,
                model_k=self.k,
            )
            for i, _ in ctx.candidate_stops
            if i not in self.skip_indices
        )
        return EngineResult(self.method, "H4_s1_k10:stub", preds)


class _FakeU1:
    """Minimal U1 double for exact rounding-boundary and error-handling tests."""

    def __init__(self, *, prob: float = 0.1, q10: float = -20.0, q90: float = 30.0,
                 offsets_exc: Exception | None = None, prob_exc: Exception | None = None):
        self._prob = prob
        self._q10 = q10
        self._q90 = q90
        self._offsets_exc = offsets_exc
        self._prob_exc = prob_exc

    def offsets(self, duration_min: float) -> tuple[float, float]:
        if self._offsets_exc is not None:
            raise self._offsets_exc
        return self._q10, self._q90

    def probability(self, duration_min: float, margin_min: float) -> float:
        if self._prob_exc is not None:
            raise self._prob_exc
        return self._prob


def _make_12004_run(
    *,
    last_station: str = "GZB",
    arrival_delay: float = 15.0,
    departure_delay: float | None = None,
    as_of: dt.datetime | None = None,
    last_reported_at: dt.datetime | None = None,
    halts: tuple[HaltInfo, ...] = (),
) -> RunStatus:
    dep_delay = arrival_delay if departure_delay is None else departure_delay
    obs_time = last_reported_at or _ist(6, 55)
    as_of_time = as_of or _ist(7, 0)
    return RunStatus(
        train_number="12004",
        origin_date=D,
        last_station_code=last_station,
        last_reported_at=obs_time,
        delay_min=dep_delay,
        as_of=as_of_time,
        halts=halts,
        arrival_delay_min=arrival_delay,
        departure_delay_min=dep_delay,
        delay_basis="departure" if dep_delay != arrival_delay else "arrival",
    )


def _live_ml_client(
    *,
    rail,
    now: dt.datetime,
    h6_enabled: bool = True,
    h6_path: str = "",
    model_path: str = "",
    engine: PredictionEngine | None = None,
    h6=None,
    table=None,
    **extra_settings,
):
    clear_h6_cache()
    storage_kw = {"storage": "dynamodb", "dynamodb_table": "h6-test"} if table is not None else {}
    settings = Settings(
        data_mode="live_ml",
        model_path=model_path or (str(H4_SQLITE) if H4_SQLITE.is_file() else ""),
        h6_enabled=h6_enabled,
        h6_path=h6_path,
        cache_dir=tempfile.mkdtemp(prefix="fog-h6-test-"),
        **storage_kw,
        **extra_settings,
    )
    services = build_services(
        settings,
        registry=Registry.from_files(),
        rail=rail,
        weather=UnavailableWeatherProvider(),
        engine=engine,
        h6=h6,
        clock=lambda: now,
        table=table,
    )
    return TestClient(create_app(services), raise_server_exceptions=False), services


# ---------------------------------------------------------------------------
# 1. Core U1 arithmetic, strict tie safety, bucket edges
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not H6_BIN.is_file(), reason="local H6 binary unavailable")
class TestU1Core:
    def test_canonical_arithmetic_and_intervals(self):
        u = U1(H6_BIN, H4)
        k, n = u.counts(180, 30)
        assert (k, n) == (17197, 134454)
        p_pct = 100.0 * u.probability(180, 30)
        assert abs(p_pct - 12.790247965847055) < 1e-12
        assert round(p_pct) == 13
        assert level_for_probability(p_pct, 5) == "warning"
        q10, q90 = u.offsets(180)
        assert abs(q10 - (-26.48564863874527)) < 1e-7
        assert abs(q90 - 36.35763574609552) < 1e-7

    def test_strict_tie_safety(self):
        u = U1(H6_BIN, H4)
        # Pick an actual interior sample value from bucket 3 (D=180)
        lo, hi = BOUNDS[3], BOUNDS[4]
        sample = u._a[lo + (hi - lo) // 2]
        # Count how many values are strictly greater than sample vs >= sample
        k_at_tie, n = u.counts(180, sample)
        k_below, _ = u.counts(180, math.nextafter(sample, -math.inf))
        k_above, _ = u.counts(180, math.nextafter(sample, math.inf))
        # Exact tie is safe (NOT counted as exceedance), so margin just below sample has strictly MORE exceedances
        assert k_below > k_at_tie
        assert k_at_tie >= k_above
        assert n == COUNTS[3]
        # Verify exact strict definition R > M directly on the bucket
        strict_ref = sum(1 for idx in range(lo, hi) if u._a[idx] > sample)
        assert k_at_tie == strict_ref

    def test_all_six_duration_bucket_edges_and_monotonicity(self):
        u = U1(H6_BIN, H4)
        expected_k_at_30 = (1871, 4531, 10325, 17197, 17953, 18212)
        for i, edge in enumerate((0, *EDGES)):
            assert u.bucket(edge) == i
            if edge > 0:
                assert u.bucket(edge - 0.001) == i - 1
            assert u.counts(edge, 30) == (expected_k_at_30[i], COUNTS[i])
            q10, q90 = u.offsets(edge)
            assert math.isfinite(q10) and math.isfinite(q90) and q10 <= q90
            ps = [u.probability(edge, m) for m in (-90, -60, -30, -15, -5, 0, 15, 30, 45, 60, 90)]
            assert ps == sorted(ps, reverse=True)
            assert all(0.0 <= p <= 1.0 for p in ps)


# ---------------------------------------------------------------------------
# 2. Priority rounding boundaries (1-5) & negative margin
# ---------------------------------------------------------------------------
class TestPriorityRoundingAndNegativeMargin:
    @pytest.mark.parametrize("priority", [1, 2, 3, 4, 5])
    def test_unrounded_probability_decides_risk_level_for_all_priorities(self, priority):
        warn, crit = POLICY[priority]
        now = _ist(7, 0)
        run = _make_12004_run(last_station="GZB", arrival_delay=10.0, as_of=now)
        engine = _StubTrainedEngine(delay_min=10.0, duration_min=180.0)
        body = {
            "train_number": "12004",
            "origin_date": "2026-12-18",
            "boarding_station": "NDLS",
            "destination_station": "CNB",
            "commitment": {
                "type": "personal",
                "date": "2026-12-18",
                "time": "12:15",
                "buffer_minutes": 15,
                "priority": priority,
            },
        }
        cases = [
            ((warn - 0.2) / 100.0, warn, "normal"),       # rounds to warn, unrounded < warn -> normal
            (warn / 100.0, warn, "warning"),              # inclusive boundary -> warning
            ((crit - 0.2) / 100.0, crit, "warning"),      # rounds to crit, unrounded < crit -> warning
            (crit / 100.0, crit, "critical"),             # critical inclusive -> critical
        ]
        for prob_frac, expected_rounded, expected_level in cases:
            c, _ = _live_ml_client(
                rail=_StaticRail(run), now=now, h6_enabled=True, engine=engine, h6=_FakeU1(prob=prob_frac)
            )
            resp = c.post("/api/v1/predictions", json=body)
            assert resp.status_code == 200, resp.text
            com = resp.json()["commitment"]
            assert com["miss_probability_percent"] == expected_rounded
            assert com["risk_level"] == expected_level
            assert com["probability_kind"] == "h6_empirical_fixed_deadline"
            assert com["risk_basis"] == "h6_empirical_fixed_deadline"
            assert com["calibrated"] is False
            assert com["sigma_minutes"] is None
            assert com["thresholds"] == {
                "warning_percent": warn,
                "critical_percent": crit,
                "warning_margin_minutes": None,
                "critical_margin_minutes": None,
                "basis": "h6_empirical_fixed_deadline",
            }
            # Heuristic diagnostic must NOT appear when H6 succeeds
            diags = resp.json()["debug"]["diagnostics"]
            assert not any("Risk levels are heuristic" in d for d in diags)
            assert any("H6 U1 empirical fixed-deadline estimate" in d for d in diags)

    @pytest.mark.skipif(not H6_BIN.is_file(), reason="local H6 binary unavailable")
    def test_exact_canonical_d180_m30_and_negative_margin_end_to_end(self):
        now = _ist(7, 0)
        # CNB scheduled arrival for 12004 in registry is 11:23 (683 min).
        # With stub delay = 10.0 min -> predicted_arrival = 11:33:00+05:30.
        # Commitment time = 12:18, buffer = 15 -> deadline = 12:03 -> M = +30.0 min!
        run = _make_12004_run(last_station="GZB", arrival_delay=10.0, as_of=now)
        engine = _StubTrainedEngine(delay_min=10.0, duration_min=180.0)
        c, _ = _live_ml_client(rail=_StaticRail(run), now=now, h6_enabled=True, h6_path=str(H6_BIN), engine=engine)

        # Positive margin M = +30m, D = 180m -> 17197/134454 = 12.7902% -> 13%, priority 5 -> warning
        r_pos = c.post("/api/v1/predictions", json={
            "train_number": "12004", "origin_date": "2026-12-18",
            "boarding_station": "NDLS", "destination_station": "CNB",
            "commitment": {"type": "personal", "date": "2026-12-18", "time": "12:18", "buffer_minutes": 15, "priority": 5},
        })
        assert r_pos.status_code == 200, r_pos.text
        body_pos = r_pos.json()
        com = body_pos["commitment"]
        assert com["margin_minutes"] == 30.0
        assert com["miss_probability_percent"] == 13
        assert com["risk_level"] == "warning"
        assert com["probability_kind"] == "h6_empirical_fixed_deadline"

        # Destination interval matches exact q10/q90 offsets relative to unrounded ETA (11:33)
        eta = dt.datetime.fromisoformat(body_pos["destination"]["predicted_arrival"])
        iv = body_pos["destination"]["prediction_interval"]
        assert iv is not None
        assert iv["nominal_coverage"] == 0.8 and iv["method"] == "h6_u1_duration"
        lo_diff = (dt.datetime.fromisoformat(iv["lower"]) - eta).total_seconds() / 60.0
        hi_diff = (dt.datetime.fromisoformat(iv["upper"]) - eta).total_seconds() / 60.0
        assert abs(lo_diff - (-26.48564863874527)) < 1e-6
        assert abs(hi_diff - 36.35763574609552) < 1e-6
        # Intermediate stops NEVER receive prediction_interval
        assert all(p["prediction_interval"] is None for p in body_pos["predictions"])

        # Negative margin: deadline 11:13 vs ETA 11:33 -> M = -20.0 min -> valid H6 probability & critical risk
        r_neg = c.post("/api/v1/predictions", json={
            "train_number": "12004", "origin_date": "2026-12-18",
            "boarding_station": "NDLS", "destination_station": "CNB",
            "commitment": {"type": "personal", "date": "2026-12-18", "time": "11:28", "buffer_minutes": 15, "priority": 5},
        })
        assert r_neg.status_code == 200
        com_neg = r_neg.json()["commitment"]
        u = U1(H6_BIN, H4)
        expected_neg_pct = round(100.0 * u.probability(180.0, -20.0))
        assert com_neg["margin_minutes"] == -20.0
        assert com_neg["miss_probability_percent"] == expected_neg_pct
        assert com_neg["risk_level"] == "critical"
        assert com_neg["probability_kind"] == "h6_empirical_fixed_deadline"


# ---------------------------------------------------------------------------
# 3. Fail-closed safety, mixed stops, factual gates, no-commitment & parity
# ---------------------------------------------------------------------------
class TestFailClosedAndGates:
    @pytest.mark.parametrize("bad_case", [
        "missing_file",
        "empty_path",
        "corrupt_file",
        "wrong_identity",
        "wrong_variant",
        "wrong_min_support",
        "wrong_k",
        "wrong_config",
    ])
    def test_missing_corrupt_or_mismatched_h6_fails_closed_without_500(self, tmp_path, bad_case):
        now = _ist(7, 0)
        run = _make_12004_run(last_station="GZB", arrival_delay=12.0, as_of=now)
        h6_path = str(H6_BIN) if H6_BIN.is_file() else str(tmp_path / "missing.bin")
        eng_kw: dict = {}

        if bad_case == "missing_file":
            h6_path = str(tmp_path / "does_not_exist.bin")
        elif bad_case == "empty_path":
            h6_path = ""
        elif bad_case == "corrupt_file":
            corrupt = tmp_path / "corrupt.bin"
            corrupt.write_bytes(b"\x00" * 1024)
            h6_path = str(corrupt)
        elif bad_case == "wrong_identity":
            eng_kw["identity"] = "00" * 32
        elif bad_case == "wrong_variant":
            eng_kw["variant"] = "H3"
        elif bad_case == "wrong_min_support":
            eng_kw["min_support"] = 3
        elif bad_case == "wrong_k":
            eng_kw["k"] = 5.0
        elif bad_case == "wrong_config":
            eng_kw["config_name"] = "H4_s3_k10"

        engine = _StubTrainedEngine(delay_min=12.0, duration_min=180.0, **eng_kw)
        c, _ = _live_ml_client(rail=_StaticRail(run), now=now, h6_enabled=True, h6_path=h6_path, engine=engine)
        r = c.post("/api/v1/predictions", json={
            "train_number": "12004", "origin_date": "2026-12-18",
            "boarding_station": "NDLS", "destination_station": "CNB",
            "commitment": {"type": "personal", "date": "2026-12-18", "time": "12:15", "buffer_minutes": 15, "priority": 3},
        })
        assert r.status_code == 200, r.text
        data = r.json()
        assert data["destination"]["predicted_arrival"] is not None
        assert data["destination"]["model_arrival"] is not None
        assert data["destination"]["prediction_interval"] is None
        com = data["commitment"]
        assert com["risk_basis"] == "heuristic_margin_provisional_sigma"
        assert com["miss_probability_percent"] is None
        assert com["probability_kind"] is None
        assert com["sigma_minutes"] == 30.0
        assert com["thresholds"]["basis"] == "heuristic"

    def test_u1_runtime_exception_fails_closed(self):
        now = _ist(7, 0)
        run = _make_12004_run(last_station="GZB", arrival_delay=10.0, as_of=now)
        engine = _StubTrainedEngine(delay_min=10.0, duration_min=180.0)
        # Failure in offsets() -> no interval and heuristic risk
        c1, _ = _live_ml_client(
            rail=_StaticRail(run), now=now, h6_enabled=True, engine=engine,
            h6=_FakeU1(offsets_exc=RuntimeError("boom")),
        )
        r1 = c1.post("/api/v1/predictions", json={
            "train_number": "12004", "origin_date": "2026-12-18",
            "boarding_station": "NDLS", "destination_station": "CNB",
            "commitment": {"type": "personal", "date": "2026-12-18", "time": "12:15", "buffer_minutes": 15, "priority": 3},
        }).json()
        assert r1["destination"]["prediction_interval"] is None
        assert r1["commitment"]["risk_basis"] == "heuristic_margin_provisional_sigma"

        # Failure in probability() -> interval remains, risk falls back to heuristic
        c2, _ = _live_ml_client(
            rail=_StaticRail(run), now=now, h6_enabled=True, engine=engine,
            h6=_FakeU1(prob_exc=RuntimeError("prob-boom")),
        )
        r2 = c2.post("/api/v1/predictions", json={
            "train_number": "12004", "origin_date": "2026-12-18",
            "boarding_station": "NDLS", "destination_station": "CNB",
            "commitment": {"type": "personal", "date": "2026-12-18", "time": "12:15", "buffer_minutes": 15, "priority": 3},
        }).json()
        assert r2["destination"]["prediction_interval"] is not None
        assert r2["commitment"]["risk_basis"] == "heuristic_margin_provisional_sigma"
        assert any("H6 risk failed closed to heuristic" in d for d in r2["debug"]["diagnostics"])

    @pytest.mark.skipif(not H6_BIN.is_file(), reason="local H6 binary unavailable")
    def test_mixed_h4_and_baseline_or_terminal_destination_never_gets_h6(self):
        now = _ist(7, 0)
        run = _make_12004_run(last_station="GZB", arrival_delay=10.0, as_of=now)
        reg = Registry.from_files()
        train = reg.get("12004")
        cnb_idx = train.index_of("CNB")
        # Case A: Destination is terminal LJN (terminal_carry_forward); intermediate stops use H4
        engine_all = _StubTrainedEngine(delay_min=10.0, duration_min=180.0)
        c_term, _ = _live_ml_client(rail=_StaticRail(run), now=now, h6_enabled=True, h6_path=str(H6_BIN), engine=engine_all)
        r_term = c_term.post("/api/v1/predictions", json={
            "train_number": "12004", "origin_date": "2026-12-18",
            "boarding_station": "NDLS", "destination_station": "LJN",
            "commitment": {"type": "personal", "date": "2026-12-18", "time": "13:30", "buffer_minutes": 15, "priority": 4},
        }).json()
        assert r_term["destination"]["model_arrival"] is None
        assert r_term["destination"]["prediction_interval"] is None
        assert r_term["commitment"]["risk_basis"] == "heuristic_margin_provisional_sigma"
        assert r_term["commitment"]["miss_probability_percent"] is None

        # Case B: Intermediate stops get H4, destination CNB falls back to baseline
        engine_skip_cnb = _StubTrainedEngine(delay_min=10.0, duration_min=180.0, skip_indices={cnb_idx})
        c_mix, _ = _live_ml_client(rail=_StaticRail(run), now=now, h6_enabled=True, h6_path=str(H6_BIN), engine=engine_skip_cnb)
        r_mix = c_mix.post("/api/v1/predictions", json={
            "train_number": "12004", "origin_date": "2026-12-18",
            "boarding_station": "NDLS", "destination_station": "CNB",
            "commitment": {"type": "personal", "date": "2026-12-18", "time": "12:15", "buffer_minutes": 15, "priority": 4},
        }).json()
        assert r_mix["debug"]["prediction_method"] == "trained_model"
        assert r_mix["destination"]["model_arrival"] is None
        assert r_mix["destination"]["prediction_interval"] is None
        assert r_mix["commitment"]["risk_basis"] == "heuristic_margin_provisional_sigma"
        assert r_mix["commitment"]["miss_probability_percent"] is None

    @pytest.mark.skipif(not H6_BIN.is_file(), reason="local H6 binary unavailable")
    def test_no_commitment_still_returns_interval_and_does_not_clip_lower_to_now(self):
        # Train at ETW (sched 09:40), CNB sched 11:23. Set ref_now = 11:15 so ETA 11:23 - 26.48m = 10:56 < ref_now!
        now = _ist(11, 15)
        run = _make_12004_run(last_station="ETW", arrival_delay=0.0, last_reported_at=_ist(11, 10), as_of=now)
        engine = _StubTrainedEngine(delay_min=0.0, duration_min=180.0)
        c, _ = _live_ml_client(rail=_StaticRail(run), now=now, h6_enabled=True, h6_path=str(H6_BIN), engine=engine)
        r = c.post("/api/v1/predictions", json={
            "train_number": "12004", "origin_date": "2026-12-18",
            "boarding_station": "NDLS", "destination_station": "CNB",
        }).json()
        assert r["commitment"] is None
        iv = r["destination"]["prediction_interval"]
        assert iv is not None
        lower = dt.datetime.fromisoformat(iv["lower"])
        upper = dt.datetime.fromisoformat(iv["upper"])
        assert lower < now  # MUST NOT be clipped to now
        assert lower < upper

    @pytest.mark.skipif(not H6_BIN.is_file(), reason="local H6 binary unavailable")
    def test_factual_gates_stale_completed_overdue_departed_unconfirmed(self):
        engine = _StubTrainedEngine(delay_min=10.0, duration_min=180.0)
        base_req = {
            "train_number": "12004", "origin_date": "2026-12-18",
            "boarding_station": "NDLS", "destination_station": "CNB",
            "commitment": {"type": "personal", "date": "2026-12-18", "time": "12:15", "buffer_minutes": 15, "priority": 4},
        }

        # 1) Stale observation (> 30 min old)
        now = _ist(8, 30)
        stale_run = _make_12004_run(last_station="GZB", arrival_delay=10.0, last_reported_at=_ist(7, 0), as_of=_ist(7, 0))
        c_stale, _ = _live_ml_client(rail=_StaticRail(stale_run), now=now, h6_enabled=True, h6_path=str(H6_BIN), engine=engine)
        r_stale = c_stale.post("/api/v1/predictions", json=base_req).json()
        assert r_stale["stale"] is True
        assert r_stale["destination"]["prediction_interval"] is None
        assert r_stale["commitment"]["risk_basis"] == "heuristic_margin_provisional_sigma"
        assert r_stale["commitment"]["miss_probability_percent"] is None

        # 2) Completed journey (actual arrival at CNB observed)
        now_done = _ist(11, 40)
        cnb_halt = HaltInfo("CNB", "Kanpur Central", _ist(11, 23), _ist(11, 28), _ist(11, 30), _ist(11, 35), "observed", True)
        done_run = _make_12004_run(last_station="CNB", arrival_delay=7.0, last_reported_at=_ist(11, 35), as_of=now_done, halts=(cnb_halt,))
        c_done, _ = _live_ml_client(rail=_StaticRail(done_run), now=now_done, h6_enabled=True, h6_path=str(H6_BIN), engine=engine)
        r_done = c_done.post("/api/v1/predictions", json=base_req).json()
        assert r_done["journey_status"] == "completed"
        assert r_done["destination"]["prediction_interval"] is None
        assert r_done["commitment"]["risk_level"] == "feasible"
        assert r_done["commitment"]["miss_probability_percent"] is None
        assert r_done["commitment"]["probability_kind"] is None

        # 3) Overdue destination (predicted arrival 11:33 < ref_now 11:50)
        now_late = _ist(11, 50)
        overdue_run = _make_12004_run(last_station="ETW", arrival_delay=10.0, last_reported_at=_ist(11, 45), as_of=now_late)
        c_over, _ = _live_ml_client(rail=_StaticRail(overdue_run), now=now_late, h6_enabled=True, h6_path=str(H6_BIN), engine=engine)
        r_over = c_over.post("/api/v1/predictions", json=base_req).json()
        assert r_over["destination"]["prediction_status"] == "overdue"
        assert r_over["destination"]["prediction_interval"] is None
        assert r_over["commitment"]["risk_level"] == "unknown"
        assert r_over["commitment"]["miss_probability_percent"] is None

        # 4) Connection departed & 5) Connection unconfirmed
        class _TwoTrainRail:
            def __init__(self, primary: RunStatus, connecting: RunStatus):
                self.primary = primary
                self.connecting = connecting

            async def get_run_status(self, train_number: str, origin_date: dt.date, replay=None):
                st = self.primary if train_number == "12004" else self.connecting
                return Sourced(st, Provenance("live", "test", "fetched", st.as_of, st.as_of))

        conn_req = {
            "train_number": "12004", "origin_date": "2026-12-18",
            "boarding_station": "NDLS", "destination_station": "CNB",
            "commitment": {
                "type": "connection", "date": "2026-12-18", "time": "12:15", "buffer_minutes": 15,
                "connecting_train": "12003", "connecting_station": "CNB",
            },
        }
        # Departed: 12003 already observed departed CNB at 10:30 while primary observed at ETW at 10:40
        now_dep = _ist(10, 45)
        prim_dep = _make_12004_run(last_station="ETW", arrival_delay=10.0, last_reported_at=_ist(10, 40), as_of=now_dep)
        cnb_conn_dep = HaltInfo("CNB", "Kanpur Central", _ist(10, 20), _ist(10, 25), _ist(10, 25), _ist(10, 30), "observed", True)
        conn_dep = RunStatus("12003", D, "CNB", _ist(10, 30), 5.0, now_dep, halts=(cnb_conn_dep,),
                             arrival_delay_min=5.0, departure_delay_min=5.0, delay_basis="departure")
        c_dep, _ = _live_ml_client(
            rail=_TwoTrainRail(prim_dep, conn_dep), now=now_dep, h6_enabled=True, h6_path=str(H6_BIN), engine=engine
        )
        r_dep = c_dep.post("/api/v1/predictions", json=conn_req).json()
        assert r_dep["commitment"]["connection_status"] == "departed"
        assert r_dep["commitment"]["risk_level"] == "missed"
        assert r_dep["commitment"]["miss_probability_percent"] is None
        assert r_dep["commitment"]["probability_kind"] is None

        # Unconfirmed: 12003 predicted departure 10:25 is > 15m in the past at now=10:45 without observed departure
        cnb_conn_unconf = HaltInfo("CNB", "Kanpur Central", _ist(10, 20), _ist(10, 25), _ist(10, 20), _ist(10, 25), "predicted", False)
        conn_unconf = RunStatus("12003", D, "ON", _ist(10, 0), 0.0, now_dep, halts=(cnb_conn_unconf,),
                                arrival_delay_min=0.0, departure_delay_min=0.0, delay_basis="departure")
        c_unc, _ = _live_ml_client(
            rail=_TwoTrainRail(prim_dep, conn_unconf), now=now_dep, h6_enabled=True, h6_path=str(H6_BIN), engine=engine
        )
        r_unc = c_unc.post("/api/v1/predictions", json=conn_req).json()
        assert r_unc["commitment"]["connection_status"] == "unconfirmed"
        assert r_unc["commitment"]["risk_level"] == "unknown"
        assert r_unc["commitment"]["available"] is False
        assert r_unc["commitment"]["miss_probability_percent"] is None


# ---------------------------------------------------------------------------
# 4. Real approved H4 SQLite + Real H6 binary: parity, unchanged ETA, monitor
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not HAS_REAL_ASSETS, reason="approved H4 SQLite and/or H6 binary missing locally")
class TestRealH4SQLiteAndH6:
    def setup_method(self):
        clear_predictor_cache()
        clear_h6_cache()

    def test_h6_off_parity_and_unchanged_h4_eta_with_h6_on(self):
        now = _ist(7, 5)
        run = _make_12004_run(last_station="GZB", arrival_delay=14.0, departure_delay=15.0, last_reported_at=_ist(7, 0), as_of=now)
        req_body = {
            "train_number": "12004", "origin_date": "2026-12-18",
            "boarding_station": "NDLS", "destination_station": "CNB",
            "commitment": {"type": "personal", "date": "2026-12-18", "time": "12:15", "buffer_minutes": 15, "priority": 4},
        }

        c_off_empty, _ = _live_ml_client(rail=_StaticRail(run), now=now, h6_enabled=False, h6_path="")
        c_off_with_path, _ = _live_ml_client(rail=_StaticRail(run), now=now, h6_enabled=False, h6_path=str(H6_BIN))
        c_on, _ = _live_ml_client(rail=_StaticRail(run), now=now, h6_enabled=True, h6_path=str(H6_BIN))

        r_off_empty = c_off_empty.post("/api/v1/predictions", json=req_body).json()
        r_off_path = c_off_with_path.post("/api/v1/predictions", json=req_body).json()
        r_on = c_on.post("/api/v1/predictions", json=req_body).json()

        # FOG_H6_ENABLED=0 is 100% identical regardless of FOG_H6_PATH
        assert r_off_empty == r_off_path
        assert r_off_empty["destination"]["prediction_interval"] is None
        assert r_off_empty["commitment"]["risk_basis"] == "heuristic_margin_provisional_sigma"
        assert r_off_empty["commitment"]["miss_probability_percent"] is None

        # H4 point ETA and every stop prediction are UNCHANGED with H6 on vs off
        assert r_on["destination"]["predicted_arrival"] == r_off_empty["destination"]["predicted_arrival"]
        assert r_on["destination"]["model_arrival"] == r_off_empty["destination"]["model_arrival"]
        assert r_on["destination"]["predicted_delay_minutes"] == r_off_empty["destination"]["predicted_delay_minutes"]
        assert r_on["predictions"] == r_off_empty["predictions"]
        assert r_on["commitment"]["margin_minutes"] == r_off_empty["commitment"]["margin_minutes"]

        # H6 populates destination interval and empirical commitment fields
        iv = r_on["destination"]["prediction_interval"]
        assert iv is not None and iv["nominal_coverage"] == 0.8 and iv["method"] == "h6_u1_duration"
        assert dt.datetime.fromisoformat(iv["lower"]) < dt.datetime.fromisoformat(iv["upper"])
        com = r_on["commitment"]
        assert com["probability_kind"] == "h6_empirical_fixed_deadline"
        assert com["risk_basis"] == "h6_empirical_fixed_deadline"
        assert isinstance(com["miss_probability_percent"], int) and 0 <= com["miss_probability_percent"] <= 100
        assert com["calibrated"] is False and com["sigma_minutes"] is None
        assert com["thresholds"]["basis"] == "h6_empirical_fixed_deadline"

    def test_fixture_mode_ignores_h6_even_if_enabled(self):
        settings = Settings(data_mode="fixture", h6_enabled=True, h6_path=str(H6_BIN),
                            cache_dir=tempfile.mkdtemp(prefix="fog-h6-fix-"))
        services = build_services(settings)
        c = TestClient(create_app(services))
        r = c.post("/api/v1/predictions", json={
            "train_number": "12004", "origin_date": "2026-12-18",
            "boarding_station": "NDLS", "destination_station": "CNB",
            "commitment": {"type": "personal", "date": "2026-12-18", "time": "16:00", "buffer_minutes": 15, "priority": 3},
        }).json()
        assert r["destination"]["prediction_interval"] is None
        assert r["commitment"]["probability_kind"] == "demo_simulated"
        assert r["commitment"]["risk_basis"] == "heuristic_margin_provisional_sigma"

    def test_run_monitor_with_real_h4_sqlite_and_h6(self):
        now = _ist(7, 5)

        class _MutableRail:
            def __init__(self, delay: float):
                self.delay = delay

            async def get_run_status(self, train_number: str, origin_date: dt.date, replay=None):
                st = _make_12004_run(last_station="GZB", arrival_delay=self.delay, departure_delay=self.delay,
                                     last_reported_at=_ist(7, 0), as_of=now)
                return Sourced(st, Provenance("live", "test", "fetched", now, now))

        rail = _MutableRail(delay=0.0)
        c, services = _live_ml_client(rail=rail, now=now, h6_enabled=True, h6_path=str(H6_BIN))
        created = c.post("/api/v1/tracking", json={
            "train_number": "12004", "origin_date": "2026-12-18",
            "boarding_station": "NDLS", "destination_station": "CNB",
            "commitment": {"type": "personal", "date": "2026-12-18", "time": "15:00", "buffer_minutes": 15, "priority": 5},
        })
        assert created.status_code == 200, created.text
        state = created.json()
        assert state["assessment"]["destination"]["prediction_interval"] is not None
        assert state["assessment"]["commitment"]["probability_kind"] == "h6_empirical_fixed_deadline"
        assert state["assessment"]["commitment"]["risk_level"] == "normal"
        assert state["assessment"]["alerts"]["new"] == []

        # Train becomes heavily delayed; background monitor runs and raises an H6-labelled alert
        rail.delay = 210.0
        summary = asyncio.run(run_monitor(services))
        assert summary["sessions"] == 1 and summary["assessed"] == 1 and summary["errors"] == 0
        assert summary["alerts_raised"] == 1

        refreshed = c.get(f"/api/v1/tracking/{state['session_id']}").json()
        recent = refreshed["assessment"]["alerts"]["recent"]
        assert len(recent) == 1
        assert recent[0]["probability_kind"] == "h6_empirical_fixed_deadline"
        assert isinstance(recent[0]["probability_percent"], int)
        assert refreshed["assessment"]["alerts"]["new"] == []


# ---------------------------------------------------------------------------
# 5. Alert dedup (memory + DynamoDB) & legacy unlabelled history suppression
# ---------------------------------------------------------------------------
class TestAlertProvenanceAndDynamoSafety:
    def test_should_alert_respects_probability_kind(self):
        # Same probability_kind: compares 10-point probability delta
        p_h6 = Notified("warning", 20, 30.0, "h6_empirical_fixed_deadline")
        assert should_alert(p_h6, Notified("warning", 29, 0.0, "h6_empirical_fixed_deadline")) is False
        assert should_alert(p_h6, Notified("warning", 30, 29.0, "h6_empirical_fixed_deadline")) is True

        # Mismatched probability_kind: ignores probability diff and falls back to margin_step_min (15)
        p_demo = Notified("warning", 20, 30.0, "demo_simulated")
        assert should_alert(p_demo, Notified("warning", 50, 25.0, "h6_empirical_fixed_deadline")) is False
        assert should_alert(p_demo, Notified("warning", 20, 10.0, "h6_empirical_fixed_deadline")) is True

        # Legacy previous with probability_kind=None vs H6: falls back to margin_step_min
        p_legacy = Notified("warning", 20, 30.0, None)
        assert should_alert(p_legacy, Notified("warning", 45, 25.0, "h6_empirical_fixed_deadline")) is False
        assert should_alert(p_legacy, Notified("warning", 20, 14.0, "h6_empirical_fixed_deadline")) is True

    def test_memory_alert_store_preserves_probability_kind(self):
        store = AlertStore()
        t0 = _ist(7, 0)
        new, hist = store.evaluate("s1", Notified("warning", 13, 30.0, "h6_empirical_fixed_deadline"), "msg", t0)
        assert len(new) == 1 and new[0]["probability_kind"] == "h6_empirical_fixed_deadline"
        assert hist[0]["probability_kind"] == "h6_empirical_fixed_deadline"

        # None probability -> probability_kind stored as None
        new2, _ = store.evaluate("s2", Notified("warning", None, 10.0, "h6_empirical_fixed_deadline"), "msg", t0)
        assert new2[0]["probability_kind"] is None

    def test_dynamo_legacy_row_deserialization_and_unlabelled_history_suppression(self, monkeypatch):
        for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
            monkeypatch.setenv(k, "testing")
        monkeypatch.setenv("AWS_DEFAULT_REGION", "ap-south-1")
        with mock_aws():
            boto3.client("dynamodb", region_name="ap-south-1").create_table(TableName="h6-test", **TABLE_SPEC)
            table = get_table("h6-test", "ap-south-1")
            store = DynamoAlertStore(table)

            # Seed a legacy DynamoDB ALERTS item written BEFORE H6 (no `probability_kind` in previous or history)
            legacy_body = json.dumps({
                "previous": {"level": "warning", "probability": 42, "margin_min": 20.0},
                "history": [{
                    "level": "warning",
                    "probability_percent": 42,
                    "message": "Early warning: legacy alert",
                    "at": _ist(6, 50).isoformat(),
                }],
            })
            table.put_item(Item={
                "pk": "TRACK#legacy-sess",
                "sk": "ALERTS",
                "data": legacy_body,
                "version": 1,
                "ttl": int(_ist(23, 0).timestamp()),
            })

            # _decode handles missing probability_kind cleanly
            raw = table.get_item(Key={"pk": "TRACK#legacy-sess", "sk": "ALERTS"}).get("Item")
            prev, hist, ver = DynamoAlertStore._decode(raw)
            assert prev == Notified("warning", 42, 20.0, None)
            assert ver == 1 and len(hist) == 1 and "probability_kind" not in hist[0]

            # End-to-end via API (unknown branch AND active H6 branch): legacy unlabelled percent is suppressed
            now = _ist(7, 0)
            run = _make_12004_run(last_station="GZB", arrival_delay=10.0, as_of=now)
            engine = _StubTrainedEngine(delay_min=10.0, duration_min=180.0)
            c, _ = _live_ml_client(
                rail=_StaticRail(run), now=now, h6_enabled=True, engine=engine,
                h6=_FakeU1(prob=0.15), table=table,
            )

            # First: unknown-risk branch (overdue destination) still returns recent history with untrusted percent suppressed
            now_over = _ist(11, 50)
            over_run = _make_12004_run(last_station="ETW", arrival_delay=10.0, last_reported_at=_ist(11, 45), as_of=now_over)
            c_over, _ = _live_ml_client(
                rail=_StaticRail(over_run), now=now_over, h6_enabled=True, engine=engine,
                h6=_FakeU1(prob=0.15), table=table,
            )
            r_unk = c_over.post("/api/v1/predictions", json={
                "train_number": "12004", "origin_date": "2026-12-18",
                "boarding_station": "NDLS", "destination_station": "CNB",
                "session_id": "legacy-sess",
                "commitment": {"type": "personal", "date": "2026-12-18", "time": "12:18", "buffer_minutes": 15, "priority": 5},
            }).json()
            assert r_unk["commitment"]["risk_level"] == "unknown"
            assert len(r_unk["alerts"]["recent"]) == 1
            assert r_unk["alerts"]["recent"][0]["probability_percent"] is None
            assert r_unk["alerts"]["recent"][0]["probability_kind"] is None

            # Second: evaluate with margin_min=30.0 (delta from legacy 20.0 is 10 < 15 -> deduped, history returned)
            r1 = c.post("/api/v1/predictions", json={
                "train_number": "12004", "origin_date": "2026-12-18",
                "boarding_station": "NDLS", "destination_station": "CNB",
                "session_id": "legacy-sess",
                "commitment": {"type": "personal", "date": "2026-12-18", "time": "12:18", "buffer_minutes": 15, "priority": 5},
            }).json()
            assert r1["alerts"]["new"] == []
            assert len(r1["alerts"]["recent"]) == 1
            # Untrusted legacy percentage MUST be suppressed (both percent and kind are None)
            assert r1["alerts"]["recent"][0]["probability_percent"] is None
            assert r1["alerts"]["recent"][0]["probability_kind"] is None

            # Second: escalate to critical -> writes H6 probability_kind into DynamoDB, while old row stays suppressed
            c_crit, _ = _live_ml_client(
                rail=_StaticRail(run), now=now, h6_enabled=True, engine=engine,
                h6=_FakeU1(prob=0.55), table=table,
            )
            r2 = c_crit.post("/api/v1/predictions", json={
                "train_number": "12004", "origin_date": "2026-12-18",
                "boarding_station": "NDLS", "destination_station": "CNB",
                "session_id": "legacy-sess",
                "commitment": {"type": "personal", "date": "2026-12-18", "time": "12:18", "buffer_minutes": 15, "priority": 5},
            }).json()
            assert len(r2["alerts"]["new"]) == 1
            assert r2["alerts"]["new"][0]["probability_percent"] == 55
            assert r2["alerts"]["new"][0]["probability_kind"] == "h6_empirical_fixed_deadline"
            assert len(r2["alerts"]["recent"]) == 2
            assert r2["alerts"]["recent"][0]["probability_kind"] == "h6_empirical_fixed_deadline"
            assert r2["alerts"]["recent"][1]["probability_percent"] is None
            assert r2["alerts"]["recent"][1]["probability_kind"] is None

            # Verify DynamoDB stored probability_kind in `previous`
            saved = table.get_item(Key={"pk": "TRACK#legacy-sess", "sk": "ALERTS"}).get("Item")
            prev2, _, _ = DynamoAlertStore._decode(saved)
            assert prev2.probability_kind == "h6_empirical_fixed_deadline"
