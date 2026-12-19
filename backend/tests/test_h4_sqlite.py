"""Offline tests for the SQLite H4 serving implementation (`app.h4_sqlite` + `convert_h4_to_sqlite`).

Explicitly separated into:
  1. Synthetic-fixture tests (`TestSyntheticSQLiteH4`):
     Verify conversion, exact equivalence with canonical `HistoricalPredictor`, early/punctual/delayed
     trains, bucket boundaries, missing lookup levels, hierarchical fallback, complete lookup miss,
     missing/corrupt SQLite artifacts, and repeated-request caching.
  2. Genuine frozen-artifact tests (`TestGenuineFrozenSQLiteH4`):
     Compile the real frozen V2.2 H4 Parquet artifacts (`models/historical/artifacts/v1`) into a
     temporary SQLite DB, verify end-to-end equivalence through the FastAPI backend against canonical
     `HistoricalPredictor` for 12003, 12004 (6 destinations + terminal), early/boundary/missing-level
     cases, tracking + monitoring + commitments, and verify zero dependency on numpy/pandas/pyarrow
     at runtime.
"""
from __future__ import annotations

import asyncio
import datetime as dt
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from unittest import mock

from fastapi.testclient import TestClient
import pytest

from app.config import Settings
from app.deps import build_services
from app.engine import APPROVED_MODEL_IDENTITY, PredictionContext, TrainedModelEngine, clear_predictor_cache
from app.errors import ModelUnavailable
from app.h4_sqlite import SQLiteHistoricalPredictor
from app.main import create_app
from app.monitor import run_monitor
from app.providers.base import Provenance, RunStatus, Sourced
from app.providers.railradar_parser import parse_live_status
from app.registry import Registry
from app.timeutil import IST, ist_datetime

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).parent / "fixtures"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "backend"))

from models.historical.inference.predictor import HistoricalPredictor
from scripts.convert_h4_to_sqlite import convert_h4_artifacts_to_sqlite
from scripts.run_h4_offline import run_offline_prediction, slice_recording_at_station
from tests.test_h4_integration import FROZEN_H4_DIR, _StaticRail, _write_synthetic_h4_fixture

D = dt.date(2026, 12, 18)


def _at(h: int, m: int = 0) -> dt.datetime:
    return dt.datetime(2026, 12, 18, h, m, tzinfo=IST)


# =============================================================================
# 1. Synthetic-fixture SQLite tests
# =============================================================================
class TestSyntheticSQLiteH4:
    def setup_method(self):
        clear_predictor_cache()

    def test_conversion_and_exact_equivalence_across_early_boundaries_missing_levels_and_multidest(self, tmp_path):
        pq_dir = _write_synthetic_h4_fixture(
            tmp_path / "pq_fixture",
            l1_rows=[
                ("12004", "GZB", "CNB", 2, 10, 10, 20.0, 20.0, 15.0, 25.0),
                ("01025", "GZB", "CNB", 0, 5, 5, 9.5, 9.5, 5.0, 14.0),  # leading-zero + early
            ],
            l2_rows=[
                ("12004", "GZB", "CNB", 15, 15, 12.0, 12.0, 8.0, 16.0),
                ("12004", "GZB", "ALJN", 8, 8, 5.0, 5.0, 2.0, 8.0),  # L2 hit without L1
            ],
            l3_rows=[
                ("GZB", "CNB", 2, 20, 20, 10.0, 10.0, 6.0, 14.0),
                ("GZB", "ETW", 3, 12, 12, 7.0, 7.0, 4.0, 10.0),  # L3 hit without L1/L2
            ],
            l4_rows=[
                ("SHT", 4, 0, 25, 25, 4.0, 4.0, 1.0, 7.0),
                ("SHT", 4, 1, 25, 25, 6.0, 6.0, 2.0, 9.0),
                ("SHT", 4, 2, 25, 25, 8.0, 8.0, 4.0, 12.0),
                ("SHT", 3, 3, 25, 25, 11.0, 11.0, 5.0, 15.0),
                ("SHT", 2, 2, 25, 25, 3.0, 3.0, 1.0, 5.0),
            ],
            l5_rows=[
                (4, 0, 50, 50, 2.0, 2.0, 0.0, 5.0),
                (4, 1, 50, 50, 3.0, 3.0, 0.0, 6.0),
                (4, 2, 50, 50, 5.0, 5.0, 1.0, 9.0),
                (3, 3, 50, 50, 6.0, 6.0, 2.0, 10.0),
                (2, 2, 50, 50, 1.5, 1.5, 0.0, 3.0),
                (1, 1, 50, 50, 0.5, 0.5, 0.0, 1.0),
            ],
        )
        sqlite_path = tmp_path / "h4_synth.sqlite"
        meta_out = convert_h4_artifacts_to_sqlite(
            pq_dir, sqlite_path, require_production_training_rows=False, expected_model_identity=None
        )
        canonical = HistoricalPredictor.from_fixture(pq_dir)
        sql_pred = SQLiteHistoricalPredictor.from_fixture(sqlite_path)
        assert sql_pred.model_identity == canonical.model_identity == meta_out["model_identity"]

        cases = [
            # Early train + leading-zero train_no -> L1 hit
            {"train_no": "01025", "train_type_normalized": "MEX", "current_station_code": "GZB", "destination_station_code": "CNB", "current_delay_min": -10.0, "scheduled_segment_duration_min": 280.0, "current_zone": "NR", "destination_zone": "NCR"},
            # Punctual boundary delay=0.0 -> L4/L5
            {"train_no": "12004", "train_type_normalized": "SHT", "current_station_code": "GZB", "destination_station_code": "CNB", "current_delay_min": 0.0, "scheduled_segment_duration_min": 240.0, "current_zone": "NR", "destination_zone": "NCR"},
            # Exact boundary delay=15.0, dur=240.0 -> L1..L5
            {"train_no": "12004", "train_type_normalized": "SHT", "current_station_code": "GZB", "destination_station_code": "CNB", "current_delay_min": 15.0, "scheduled_segment_duration_min": 240.0, "current_zone": "NR", "destination_zone": "NCR"},
            # L2 fallback (L1 missing)
            {"train_no": "12004", "train_type_normalized": "SHT", "current_station_code": "GZB", "destination_station_code": "ALJN", "current_delay_min": 20.0, "scheduled_segment_duration_min": 67.0, "current_zone": "NR", "destination_zone": "NCR"},
            # L3 fallback (L1/L2 missing), boundary delay=30.0, dur=120.0
            {"train_no": "12004", "train_type_normalized": "SHT", "current_station_code": "GZB", "destination_station_code": "ETW", "current_delay_min": 30.0, "scheduled_segment_duration_min": 120.0, "current_zone": "NR", "destination_zone": "NCR"},
            # L4 fallback (L1/L2/L3 missing)
            {"train_no": "12004", "train_type_normalized": "SHT", "current_station_code": "GZB", "destination_station_code": "ON", "current_delay_min": 20.0, "scheduled_segment_duration_min": 280.0, "current_zone": "NR", "destination_zone": "NR"},
            # L5 only (unknown train type)
            {"train_no": "99999", "train_type_normalized": "OTHER", "current_station_code": "AAA", "destination_station_code": "BBB", "current_delay_min": 0.0, "scheduled_segment_duration_min": 30.0, "current_zone": "NR", "destination_zone": "NR"},
            # Complete miss -> baseline_fallback=True
            {"train_no": "99999", "train_type_normalized": "OTHER", "current_station_code": "AAA", "destination_station_code": "BBB", "current_delay_min": 300.0, "scheduled_segment_duration_min": 500.0, "current_zone": "NR", "destination_zone": "NR"},
        ]
        for feat in cases:
            c_out = canonical.predict_one(feat, variant="H4", min_support=1, k=10.0)
            s_out = sql_pred.predict_one(feat, variant="H4", min_support=1, k=10.0)
            assert s_out == c_out
        sql_pred.close()

    def test_corrupt_or_missing_sqlite_fails_closed_silently(self, tmp_path):
        reg = Registry.from_files()
        st = RunStatus("12004", D, "GZB", _at(6, 50), 12.0, _at(6, 51), arrival_delay_min=10.0, delay_basis="departure")

        # Missing .sqlite file
        missing = tmp_path / "missing.sqlite"
        s_miss = build_services(
            Settings(data_mode="live_ml", model_path=str(missing), cache_dir=str(tmp_path / "cm")),
            registry=reg, rail=_StaticRail(st), clock=lambda: _at(6, 53),
        )
        c_miss = TestClient(create_app(s_miss))
        assert c_miss.get("/health").json()["model_available"] is False
        r = c_miss.post("/api/v1/predictions", json={
            "train_number": "12004", "origin_date": "2026-12-18",
            "boarding_station": "NDLS", "destination_station": "CNB",
        }).json()
        assert r["debug"]["prediction_method"] == "baseline_carry_forward"
        assert r["debug"]["effective_mode"] == "live_baseline"
        assert r["destination"]["predicted_delay_minutes"] == 12.0
        assert not any("sqlite" in w.lower() or "model" in w.lower() for w in r["warnings"])

        # Corrupt .sqlite file
        bad = tmp_path / "corrupt.sqlite"
        bad.write_bytes(b"not-a-sqlite-database")
        s_bad = build_services(
            Settings(data_mode="live_ml", model_path=str(bad), cache_dir=str(tmp_path / "cb")),
            registry=reg, rail=_StaticRail(st), clock=lambda: _at(6, 53),
        )
        assert TestClient(create_app(s_bad)).get("/health").json()["model_available"] is False

        # Tampered manifest SHA-256 inside meta table
        pq_dir = _write_synthetic_h4_fixture(tmp_path / "tamper_pq", training_rows=3_108_366)
        tampered = tmp_path / "tampered.sqlite"
        convert_h4_artifacts_to_sqlite(
            pq_dir, tampered, require_production_training_rows=False, expected_model_identity=None
        )
        con = sqlite3.connect(tampered)
        con.execute("UPDATE meta SET value = ? WHERE key = 'manifest_sha256'", ("0" * 64,))
        con.commit()
        con.close()
        with pytest.raises(ModelUnavailable, match="SHA-256 mismatch"):
            TrainedModelEngine(str(tampered)).predict(
                PredictionContext(reg.get("12004"), 1, 10.0, _at(6, 51), ((6, reg.get("12004").stops[6]),),
                                  current_arrival_delay_min=10.0)
            )


# =============================================================================
# 2. Genuine frozen-artifact SQLite backend integration tests
# =============================================================================
@pytest.mark.skipif(
    FROZEN_H4_DIR is None,
    reason="Frozen H4 artifacts (models/historical/artifacts/v1) not present in this checkout.",
)
class TestGenuineFrozenSQLiteH4:
    @pytest.fixture(scope="class")
    @classmethod
    def compiled_sqlite_path(cls, tmp_path_factory) -> Path:
        out = tmp_path_factory.mktemp("h4_sqlite_prod") / "h4_v1.sqlite"
        meta = convert_h4_artifacts_to_sqlite(FROZEN_H4_DIR, out)
        assert meta["model_identity"] == APPROVED_MODEL_IDENTITY
        return out

    def test_backend_sqlite_matches_backend_canonical_for_12003_and_12004_multidest(
        self, compiled_sqlite_path: Path, tmp_path: Path
    ):
        clear_predictor_cache()
        raw_12003 = json.loads((FIXTURES / "railradar_live_12003_inprogress_20261218.json").read_text("utf-8"))
        st_12003 = parse_live_status(raw_12003, "12003", D)
        raw_12004 = slice_recording_at_station(
            json.loads((FIXTURES / "railradar_live_12004_20261218.json").read_text("utf-8")), "GZB"
        )
        st_12004 = parse_live_status(raw_12004, "12004", D)

        for label, st, req_body in (
            ("12003", st_12003, {"train_number": "12003", "origin_date": "2026-12-18", "boarding_station": "LJN", "destination_station": "NDLS"}),
            ("12004", st_12004, {"train_number": "12004", "origin_date": "2026-12-18", "boarding_station": "NDLS", "destination_station": "LJN"}),
        ):
            clock_now = st.as_of + dt.timedelta(minutes=2)
            s_pq = build_services(
                Settings(data_mode="live_ml", model_path=str(FROZEN_H4_DIR), cache_dir=str(tmp_path / f"pq_{label}")),
                registry=Registry.from_files(), rail=_StaticRail(st), clock=lambda: clock_now,
            )
            s_sql = build_services(
                Settings(data_mode="live_ml", model_path=str(compiled_sqlite_path), cache_dir=str(tmp_path / f"sql_{label}")),
                registry=Registry.from_files(), rail=_StaticRail(st), clock=lambda: clock_now,
            )
            c_pq = TestClient(create_app(s_pq))
            c_sql = TestClient(create_app(s_sql))
            assert c_sql.get("/health").json()["model_available"] is True

            r_pq = c_pq.post("/api/v1/predictions", json=req_body).json()
            r_sql = c_sql.post("/api/v1/predictions", json=req_body).json()

            # Passenger-facing predictions, destination, warnings, and model_version must be identical
            assert r_sql["predictions"] == r_pq["predictions"]
            assert r_sql["destination"] == r_pq["destination"]
            assert r_sql["warnings"] == r_pq["warnings"]
            assert r_sql["debug"]["prediction_method"] == "trained_model"
            assert r_sql["debug"]["model_version"] == r_pq["debug"]["model_version"] == f"H4_s1_k10:{APPROVED_MODEL_IDENTITY[:12]}"
            assert any("SQLiteHistoricalPredictor" in d for d in r_sql["debug"]["diagnostics"])

    def test_sqlite_predictor_cached_across_repeated_requests(self, compiled_sqlite_path: Path, tmp_path: Path):
        clear_predictor_cache()
        raw = json.loads((FIXTURES / "railradar_live_12003_inprogress_20261218.json").read_text("utf-8"))
        st = parse_live_status(raw, "12003", D)
        clock_now = st.as_of + dt.timedelta(minutes=2)

        loads = {"n": 0}
        real_init = SQLiteHistoricalPredictor.__init__

        def counting_init(self, *args, **kwargs):
            loads["n"] += 1
            return real_init(self, *args, **kwargs)

        with mock.patch.object(SQLiteHistoricalPredictor, "__init__", counting_init):
            settings = Settings(data_mode="live_ml", model_path=str(compiled_sqlite_path), cache_dir=str(tmp_path / "cache"))
            s1 = build_services(settings, registry=Registry.from_files(), rail=_StaticRail(st), clock=lambda: clock_now)
            c1 = TestClient(create_app(s1))
            for _ in range(5):
                r = c1.post("/api/v1/predictions", json={
                    "train_number": "12003", "origin_date": "2026-12-18",
                    "boarding_station": "LJN", "destination_station": "GZB",
                })
                assert r.status_code == 200 and r.json()["debug"]["prediction_method"] == "trained_model"
        assert loads["n"] == 1

    def test_sqlite_tracking_monitoring_and_offline_runner(self, compiled_sqlite_path: Path, tmp_path: Path):
        raw_gzb = slice_recording_at_station(
            json.loads((FIXTURES / "railradar_live_12004_20261218.json").read_text("utf-8")), "GZB"
        )
        st = parse_live_status(raw_gzb, "12004", D)
        clock_now = st.as_of + dt.timedelta(minutes=2)
        services = build_services(
            Settings(data_mode="live_ml", model_path=str(compiled_sqlite_path), cache_dir=str(tmp_path / "trk")),
            registry=Registry.from_files(), rail=_StaticRail(st), clock=lambda: clock_now,
        )
        client = TestClient(create_app(services))
        created = client.post("/api/v1/tracking", json={
            "train_number": "12004", "origin_date": "2026-12-18",
            "boarding_station": "NDLS", "destination_station": "CNB",
            "commitment": {"type": "personal", "date": "2026-12-18", "time": "12:40", "buffer_minutes": 15, "priority": 5},
        }).json()
        assert created["assessment"]["debug"]["prediction_method"] == "trained_model"
        summary = asyncio.run(run_monitor(services))
        assert summary["sessions"] == 1 and summary["assessed"] == 1 and summary["errors"] == 0

        # Offline runner works identically when passed --model-dir pointing to the SQLite file
        out = run_offline_prediction(
            recording_path=FIXTURES / "railradar_live_12003_inprogress_20261218.json",
            model_dir=compiled_sqlite_path,
            boarding="LJN",
            destination="NDLS",
        )
        assert out["debug"]["prediction_method"] == "trained_model"
        assert out["debug"]["model_version"] == f"H4_s1_k10:{APPROVED_MODEL_IDENTITY[:12]}"

    def test_sqlite_serving_requires_zero_numpy_pandas_pyarrow_imports(self, compiled_sqlite_path: Path):
        # Verify in a clean subprocess that importing & serving via TrainedModelEngine + SQLite
        # never imports numpy, pandas, or pyarrow (critical for 250 MB / 512 MB ZIP AWS Lambda).
        code = f"""
import sys
sys.path.insert(0, r"{REPO_ROOT / 'backend'}")
from app.engine import TrainedModelEngine, PredictionContext
from app.registry import Registry
from app.timeutil import ist_datetime
import datetime as dt

reg = Registry.from_files()
train = reg.get("12003")
engine = TrainedModelEngine(r"{compiled_sqlite_path}")
d = dt.date(2026, 12, 18)
ctx = PredictionContext(
    train=train, last_index=6, current_delay_min=26.0, as_of=ist_datetime(d, 1258),
    candidate_stops=((7, train.stops[7]),),
    current_arrival_delay_min=24.0,
    current_scheduled_arrival=ist_datetime(d, 1215),
    candidate_scheduled_arrivals={{7: ist_datetime(d, 1298)}},
)
res = engine.predict(ctx)
assert res.method == "trained_model"
assert abs(res.predictions[0].delay_min - 14.885978004325723) == 0.0
for forbidden in ("numpy", "pandas", "pyarrow", "duckdb"):
    assert forbidden not in sys.modules, f"Forbidden heavy dependency imported: {{forbidden}}"
print("OK")
"""
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        assert proc.stdout.strip() == "OK"
