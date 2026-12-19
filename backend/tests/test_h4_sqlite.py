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
from app.h4_sqlite import APPROVED_SQLITE_SHA256, SQLiteHistoricalPredictor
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

    def test_sqlite_full_file_integrity_rejects_lookup_tampering_even_with_intact_manifest(self, tmp_path, monkeypatch):
        """Regression suite for the audit finding: modifying lookup data while keeping meta/manifest intact MUST fail."""
        pq_dir = _write_synthetic_h4_fixture(
            tmp_path / "integrity_pq",
            l1_rows=[("12004", "GZB", "CNB", 1, 10, 10, 12.5, 12.5, 8.0, 16.0)],
            l2_rows=[("12004", "GZB", "CNB", 15, 15, 11.0, 11.0, 7.0, 15.0)],
            l3_rows=[("GZB", "CNB", 1, 20, 20, 9.0, 9.0, 5.0, 13.0)],
            l4_rows=[("SHT", 4, 1, 25, 25, 6.0, 6.0, 2.0, 10.0)],
            l5_rows=[(4, 1, 50, 50, 3.0, 3.0, 0.0, 6.0)],
            training_rows=3_108_366,
        )
        base_sqlite = tmp_path / "approved_synth.sqlite"
        conv = convert_h4_artifacts_to_sqlite(
            pq_dir,
            base_sqlite,
            require_production_training_rows=False,
            expected_model_identity=None,
        )
        good_sqlite_sha = conv["sqlite_sha256"]
        good_manifest_sha = conv["model_identity"]

        # Companion .sha256 sidecar is written separately from the SQLite database
        sidecar = Path(conv["sha256_sidecar_path"])
        assert sidecar.is_file()
        assert sidecar.read_text(encoding="utf-8").strip() == f"{good_sqlite_sha}  {base_sqlite.name}"

        reg = Registry.from_files()
        st = RunStatus("12004", D, "GZB", _at(6, 50), 14.0, _at(6, 51), arrival_delay_min=8.0, delay_basis="departure")
        req_body = {
            "train_number": "12004", "origin_date": "2026-12-18",
            "boarding_station": "NDLS", "destination_station": "CNB",
        }

        def make_client(model_file: Path, *, expected_sha: str, expected_manifest: str, label: str):
            clear_predictor_cache()
            eng = TrainedModelEngine(
                str(model_file),
                require_production_training_rows=True,
                expected_model_identity=expected_manifest,
                expected_sqlite_sha256=expected_sha,
            )
            services = build_services(
                Settings(data_mode="live_ml", model_path=str(model_file), cache_dir=str(tmp_path / f"c_{label}")),
                registry=reg, rail=_StaticRail(st), engine=eng, clock=lambda: _at(6, 53),
            )
            return TestClient(create_app(services))

        # 1. Correct artifact accepted
        c_ok = make_client(base_sqlite, expected_sha=good_sqlite_sha, expected_manifest=good_manifest_sha, label="ok")
        assert c_ok.get("/health").json()["model_available"] is True
        r_ok = c_ok.post("/api/v1/predictions", json=req_body).json()
        assert r_ok["debug"]["prediction_method"] == "trained_model"
        assert r_ok["debug"]["effective_mode"] == "live_ml"

        def clone_and_mutate(name: str, sql: str) -> Path:
            dest = tmp_path / name
            dest.write_bytes(base_sqlite.read_bytes())
            con = sqlite3.connect(dest)
            con.execute(sql)
            con.commit()
            con.close()
            return dest

        # 2. Modified median_change (embedded manifest untouched!) -> REJECTED
        tampered_median = clone_and_mutate(
            "tampered_median.sqlite",
            "UPDATE L1 SET median_change = 999.0 WHERE train_no = '12004'",
        )
        # 3. Modified journey_count (embedded manifest untouched!) -> REJECTED
        tampered_jc = clone_and_mutate(
            "tampered_jc.sqlite",
            "UPDATE L1 SET journey_count = 999 WHERE train_no = '12004'",
        )
        # 4. Deleted lookup row (embedded manifest untouched!) -> REJECTED
        deleted_row = clone_and_mutate(
            "deleted_row.sqlite",
            "DELETE FROM L1 WHERE train_no = '12004'",
        )
        # 5. Corrupted SQLite file bytes -> REJECTED
        corrupted = tmp_path / "corrupted_bytes.sqlite"
        raw = bytearray(base_sqlite.read_bytes())
        raw[-1] ^= 0xFF
        corrupted.write_bytes(bytes(raw))

        # 6. Missing artifact -> REJECTED
        missing = tmp_path / "does_not_exist.sqlite"

        rejected_cases = [
            ("missing", missing, good_sqlite_sha, good_manifest_sha),
            ("modified_median_change", tampered_median, good_sqlite_sha, good_manifest_sha),
            ("modified_journey_count", tampered_jc, good_sqlite_sha, good_manifest_sha),
            ("deleted_lookup_row", deleted_row, good_sqlite_sha, good_manifest_sha),
            ("corrupted_sqlite", corrupted, good_sqlite_sha, good_manifest_sha),
            # 7. Incorrect expected checksum -> REJECTED
            ("wrong_expected_sha256", base_sqlite, "a" * 64, good_manifest_sha),
            ("malformed_expected_sha256", base_sqlite, "not-a-hex-sha", good_manifest_sha),
            # 8. Incorrect canonical manifest identity -> REJECTED
            ("wrong_canonical_manifest", base_sqlite, good_sqlite_sha, "b" * 64),
        ]

        for label, path, exp_sha, exp_manifest in rejected_cases:
            c = make_client(path, expected_sha=exp_sha, expected_manifest=exp_manifest, label=label)
            # /health must NEVER report model_available=true for a rejected artifact
            assert c.get("/health").json()["model_available"] is False, f"{label} wrongly reported available"
            # Failed verification safely falls back to carry-forward baseline (departure delay 14.0) silently
            resp = c.post("/api/v1/predictions", json=req_body).json()
            assert resp["debug"]["prediction_method"] == "baseline_carry_forward", label
            assert resp["debug"]["effective_mode"] == "live_baseline", label
            assert resp["debug"]["prediction_fallback_reason"], label
            assert resp["destination"]["predicted_delay_minutes"] == 14.0, label
            assert resp["destination"]["model_arrival"] is None, label
            assert not any("sha" in w.lower() or "model" in w.lower() or "sqlite" in w.lower() for w in resp["warnings"])

        # 9. Defense-in-depth: even if expected_sqlite_sha256 were updated to deleted_row's own hash,
        # the manifest table row-count check still rejects deleted_row!
        from app.h4_sqlite import sha256_file as _sha256
        with pytest.raises(ValueError, match="row count mismatch"):
            SQLiteHistoricalPredictor(deleted_row, expected_sqlite_sha256=_sha256(deleted_row))

        # 10. FOG_MODEL_SHA256 env override is honored and rejects mismatched artifacts
        clear_predictor_cache()
        monkeypatch.setenv("FOG_MODEL_SHA256", "c" * 64)
        s_env = build_services(
            Settings(data_mode="live_ml", model_path=str(base_sqlite), cache_dir=str(tmp_path / "c_env")),
            registry=reg, rail=_StaticRail(st), clock=lambda: _at(6, 53),
        )
        c_env = TestClient(create_app(s_env))
        assert c_env.get("/health").json()["model_available"] is False
        r_env = c_env.post("/api/v1/predictions", json=req_body).json()
        assert r_env["debug"]["prediction_method"] == "baseline_carry_forward"
        assert "SHA-256 mismatch" in (r_env["debug"]["prediction_fallback_reason"] or "")

        # 11. Production loader refuses None/empty expected_sqlite_sha256 (cannot bypass external hash)
        with pytest.raises(ValueError, match="requires an external expected_sqlite_sha256"):
            SQLiteHistoricalPredictor(base_sqlite, expected_sqlite_sha256=None)

        # 12. Repeated predictions reuse the verified predictor and hash the file only ONCE
        clear_predictor_cache()
        monkeypatch.delenv("FOG_MODEL_SHA256", raising=False)
        hash_calls = {"n": 0}
        real_sha = _sha256

        def counting_sha(p, *a, **kw):
            hash_calls["n"] += 1
            return real_sha(p, *a, **kw)

        with mock.patch("app.h4_sqlite.sha256_file", counting_sha):
            c_cached = make_client(base_sqlite, expected_sha=good_sqlite_sha, expected_manifest=good_manifest_sha, label="cached")
            assert c_cached.get("/health").json()["model_available"] is True
            for _ in range(5):
                r = c_cached.post("/api/v1/predictions", json=req_body).json()
                assert r["debug"]["prediction_method"] == "trained_model"
        assert hash_calls["n"] == 1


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
        meta = convert_h4_artifacts_to_sqlite(
            FROZEN_H4_DIR, out, expected_sqlite_sha256=APPROVED_SQLITE_SHA256
        )
        assert meta["model_identity"] == APPROVED_MODEL_IDENTITY
        assert meta["sqlite_sha256"] == APPROVED_SQLITE_SHA256
        sidecar = Path(meta["sha256_sidecar_path"])
        assert sidecar.is_file()
        assert sidecar.read_text(encoding="utf-8").strip() == f"{APPROVED_SQLITE_SHA256}  {out.name}"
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

    def test_genuine_sqlite_rejects_lookup_tampering_and_reuses_verified_hash(
        self, compiled_sqlite_path: Path, tmp_path: Path
    ):
        clear_predictor_cache()
        raw = json.loads((FIXTURES / "railradar_live_12003_inprogress_20261218.json").read_text("utf-8"))
        st = parse_live_status(raw, "12003", D)
        clock_now = st.as_of + dt.timedelta(minutes=2)
        req_body = {
            "train_number": "12003", "origin_date": "2026-12-18",
            "boarding_station": "LJN", "destination_station": "GZB",
        }

        # Tamper a single L1 median_change inside a copy of the genuine production SQLite while keeping meta intact
        tampered = tmp_path / "h4_v1_tampered.sqlite"
        tampered.write_bytes(compiled_sqlite_path.read_bytes())
        con = sqlite3.connect(tampered)
        con.execute(
            "UPDATE L1 SET median_change = median_change + 50.0 "
            "WHERE train_no='12003' AND current_station_code='ALJN' AND destination_station_code='GZB'"
        )
        assert con.total_changes >= 1
        con.commit()
        con.close()

        s_bad = build_services(
            Settings(data_mode="live_ml", model_path=str(tampered), cache_dir=str(tmp_path / "c_bad")),
            registry=Registry.from_files(), rail=_StaticRail(st), clock=lambda: clock_now,
        )
        c_bad = TestClient(create_app(s_bad))
        assert c_bad.get("/health").json()["model_available"] is False
        r_bad = c_bad.post("/api/v1/predictions", json=req_body).json()
        assert r_bad["debug"]["prediction_method"] == "baseline_carry_forward"
        assert r_bad["debug"]["effective_mode"] == "live_baseline"
        assert "SQLite artifact SHA-256 mismatch" in (r_bad["debug"]["prediction_fallback_reason"] or "")
        assert r_bad["destination"]["predicted_delay_minutes"] == 26.0  # carry-forward baseline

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
