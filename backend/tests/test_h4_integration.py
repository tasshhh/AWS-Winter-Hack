"""Offline unit and integration tests for H4 (H4_s1_k10, 3B-v1, V2.2) backend integration.

Explicitly separated into two groups:
  1. Synthetic-fixture tests (`TestH4FeatureConstruction`, `TestSyntheticH4Integration`):
     Use small deterministic synthetic 3B-v1 fixtures via `HistoricalPredictor.from_fixture`.
  2. Genuine frozen-artifact tests (`TestGenuineFrozenH4Integration`):
     Exercise the real frozen V2.2 H4 artifacts (`L1.parquet`-`L5.parquet` + `manifest.json`,
     identity `fe262467bc763770b7e58019a7baf91f545353b569346d51021af1b66d170428`), recorded
     RailRadar fixtures, and representative V2.2 validation samples.

Zero live railway/weather API calls and zero AWS calls.
"""
from __future__ import annotations

import asyncio
import dataclasses
import datetime as dt
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from unittest import mock

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from app.config import Settings
from app.deps import build_services
from app.engine import (
    APPROVED_MODEL_IDENTITY,
    PredictionContext,
    TrainedModelEngine,
    clear_predictor_cache,
)
from app.errors import ModelUnavailable
from app.features import (
    APPROVED_FEATURE_COLUMNS,
    ModelMetadata,
    build_h4_features,
    load_model_metadata,
    normalize_train_type,
    normalize_zone,
    scheduled_segment_duration_min,
)
from app.main import create_app
from app.monitor import run_monitor
from app.providers.base import HaltInfo, Provenance, RunStatus, Sourced
from app.providers.railradar_parser import parse_live_status
from app.registry import Registry, Stop, Train
from app.timeutil import IST, ist_datetime, to_ist

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).parent / "fixtures"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "backend"))

from models.historical.inference.predictor import HistoricalPredictor
from scripts.run_h4_offline import run_offline_prediction, slice_recording_at_station

NOW = dt.datetime(2026, 12, 18, 12, 0, tzinfo=IST)
D = NOW.date()


def _at(h: int, m: int = 0, day: int = 18) -> dt.datetime:
    return dt.datetime(2026, 12, day, h, m, tzinfo=IST)


def _locate_main_repo_root() -> Path:
    """Resolve the primary checkout root even when running inside a linked git worktree."""
    git_marker = REPO_ROOT / ".git"
    if git_marker.is_file():
        text = git_marker.read_text(encoding="utf-8").strip()
        if text.startswith("gitdir:"):
            gitdir = Path(text.split(":", 1)[1].strip())
            if not gitdir.is_absolute():
                gitdir = (REPO_ROOT / gitdir).resolve()
            # <main>/.git/worktrees/<name> -> <main>
            if gitdir.parent.name == "worktrees" and gitdir.parent.parent.name == ".git":
                return gitdir.parent.parent.parent
    return REPO_ROOT


def _find_frozen_h4_artifacts() -> Path | None:
    import os

    candidates = []
    env_dir = os.environ.get("FOG_TEST_H4_ARTIFACTS")
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.append(REPO_ROOT / "models" / "historical" / "artifacts" / "v1")
    candidates.append(_locate_main_repo_root() / "models" / "historical" / "artifacts" / "v1")
    for p in candidates:
        if (p / "manifest.json").is_file() and all((p / f"L{i}.parquet").is_file() for i in range(1, 6)):
            return p.resolve()
    return None


def _find_validation_context_and_saved_predictions() -> tuple[Path, Path] | None:
    for root in (REPO_ROOT, _locate_main_repo_root()):
        val_dir = root / "V2.2" / "Release" / "context" / "validation"
        saved_cmp = root / "models" / "gradient_boosting" / "local" / "evaluation" / "g1_g4_v1" / "comparison.parquet"
        if val_dir.is_dir() and saved_cmp.is_file():
            return val_dir, saved_cmp
    return None


FROZEN_H4_DIR = _find_frozen_h4_artifacts()
VALIDATION_PARITY_PATHS = _find_validation_context_and_saved_predictions()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_synthetic_h4_fixture(
    target_dir: Path,
    *,
    l1_rows: list[tuple] | None = None,
    l2_rows: list[tuple] | None = None,
    l3_rows: list[tuple] | None = None,
    l4_rows: list[tuple] | None = None,
    l5_rows: list[tuple] | None = None,
    training_rows: int = 500,
) -> Path:
    """Create a strictly valid 3B-v1 synthetic fixture directory for `HistoricalPredictor.from_fixture`."""
    target_dir.mkdir(parents=True, exist_ok=True)
    schemas = {
        "L1": (
            ["train_no", "current_station_code", "destination_station_code", "delay_bucket",
             "sample_count", "journey_count", "median_change", "mean_change", "q25", "q75"],
            pa.schema([
                ("train_no", pa.string()), ("current_station_code", pa.string()),
                ("destination_station_code", pa.string()), ("delay_bucket", pa.int8()),
                ("sample_count", pa.int64()), ("journey_count", pa.int64()),
                ("median_change", pa.float64()), ("mean_change", pa.float64()),
                ("q25", pa.float64()), ("q75", pa.float64()),
            ]),
            l1_rows or [],
        ),
        "L2": (
            ["train_no", "current_station_code", "destination_station_code",
             "sample_count", "journey_count", "median_change", "mean_change", "q25", "q75"],
            pa.schema([
                ("train_no", pa.string()), ("current_station_code", pa.string()),
                ("destination_station_code", pa.string()),
                ("sample_count", pa.int64()), ("journey_count", pa.int64()),
                ("median_change", pa.float64()), ("mean_change", pa.float64()),
                ("q25", pa.float64()), ("q75", pa.float64()),
            ]),
            l2_rows or [],
        ),
        "L3": (
            ["current_station_code", "destination_station_code", "delay_bucket",
             "sample_count", "journey_count", "median_change", "mean_change", "q25", "q75"],
            pa.schema([
                ("current_station_code", pa.string()), ("destination_station_code", pa.string()),
                ("delay_bucket", pa.int8()),
                ("sample_count", pa.int64()), ("journey_count", pa.int64()),
                ("median_change", pa.float64()), ("mean_change", pa.float64()),
                ("q25", pa.float64()), ("q75", pa.float64()),
            ]),
            l3_rows or [],
        ),
        "L4": (
            ["train_type_normalized", "duration_bucket", "delay_bucket",
             "sample_count", "journey_count", "median_change", "mean_change", "q25", "q75"],
            pa.schema([
                ("train_type_normalized", pa.string()), ("duration_bucket", pa.int8()),
                ("delay_bucket", pa.int8()),
                ("sample_count", pa.int64()), ("journey_count", pa.int64()),
                ("median_change", pa.float64()), ("mean_change", pa.float64()),
                ("q25", pa.float64()), ("q75", pa.float64()),
            ]),
            l4_rows or [],
        ),
        "L5": (
            ["duration_bucket", "delay_bucket",
             "sample_count", "journey_count", "median_change", "mean_change", "q25", "q75"],
            pa.schema([
                ("duration_bucket", pa.int8()), ("delay_bucket", pa.int8()),
                ("sample_count", pa.int64()), ("journey_count", pa.int64()),
                ("median_change", pa.float64()), ("mean_change", pa.float64()),
                ("q25", pa.float64()), ("q75", pa.float64()),
            ]),
            l5_rows or [],
        ),
    }

    files_meta = {}
    for level, (cols, schema, rows) in schemas.items():
        df = pd.DataFrame(rows, columns=cols)
        table = pa.Table.from_pandas(df, schema=schema, preserve_index=False)
        out_path = target_dir / f"{level}.parquet"
        pq.write_table(table, out_path, compression="zstd")
        files_meta[level] = {"path": f"{level}.parquet", "rows": len(rows), "sha256": _sha256(out_path)}

    manifest = {
        "contract_version": "3B-v1",
        "release": "V2.2",
        "split": "train",
        "training_rows": training_rows,
        "distinct_journeys": min(training_rows, 100),
        "keys": {
            "L1": ["train_no", "current_station_code", "destination_station_code", "delay_bucket"],
            "L2": ["train_no", "current_station_code", "destination_station_code"],
            "L3": ["current_station_code", "destination_station_code", "delay_bucket"],
            "L4": ["train_type_normalized", "duration_bucket", "delay_bucket"],
            "L5": ["duration_bucket", "delay_bucket"],
        },
        "delay_edges": [0, 15, 30, 60, 120, 240],
        "duration_edges": [30, 60, 120, 240, 480],
        "files": files_meta,
    }
    (target_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return target_dir


class _StaticRail:
    def __init__(self, status: RunStatus):
        self.status = status

    async def get_run_status(self, train_number: str, origin_date: dt.date, replay=None):
        return Sourced(self.status, Provenance("live", "test_offline", "fetched", self.status.as_of, self.status.as_of))


# =============================================================================
# 1. Feature construction & canonical V2.2 mapping tests (unit)
# =============================================================================
class TestH4FeatureConstruction:
    def test_canonical_normalizers_and_ljn_lko_distinct(self):
        assert normalize_train_type("mail/express") == "MEX"
        assert normalize_train_type("  Superfast ") == "SUF"
        assert normalize_train_type("EMU - DELHI") == "EMU"
        assert normalize_train_type("SHT") == "SHT"
        assert normalize_train_type("UNKNOWN_CATEGORY") is None
        assert normalize_train_type("") is None

        assert normalize_zone("ne") == "NER"
        assert normalize_zone("NR") == "NR"
        assert normalize_zone("UNKNOWN") is None
        assert normalize_zone("") is None

        meta = load_model_metadata()
        assert meta.train_type_for("12004") == "SHT"
        assert meta.train_type_for("12003") == "SHT"
        assert meta.zone_for("LJN") == "NER"
        assert meta.zone_for("LKO") == "NR"
        assert meta.zone_for("LJN") != meta.zone_for("LKO")
        assert meta.zone_for("GZB") == "NR"
        assert meta.zone_for("CNB") == "NCR"
        assert meta.zone_for("ALJN") == "NCR"
        assert meta.zone_for("ON") == "NR"

    def test_builds_all_eight_features_including_overnight_duration(self):
        meta = load_model_metadata()
        # Overnight segment: 23:15 on Dec 18 -> 02:30 on Dec 19 = 195.0 min
        feats, err = build_h4_features(
            train_no="12230",
            current_station_code="GZB",
            destination_station_code="LKO",
            current_arrival_delay_min=-5.0,
            current_scheduled_arrival=_at(23, 15, day=18),
            destination_scheduled_arrival=_at(2, 30, day=19),
            metadata=meta,
        )
        assert err is None and feats is not None
        assert tuple(feats.keys()) == APPROVED_FEATURE_COLUMNS
        assert feats == {
            "train_no": "12230",
            "train_type_normalized": "SUF",
            "current_station_code": "GZB",
            "destination_station_code": "LKO",
            "current_delay_min": -5.0,
            "scheduled_segment_duration_min": 195.0,
            "current_zone": "NR",
            "destination_zone": "NR",
        }

    def test_missing_inputs_never_invented(self):
        meta = ModelMetadata(train_types={"12004": "SHT"}, station_zones={"GZB": "NR", "CNB": "NCR"})
        # Missing arrival delay
        f, err = build_h4_features(
            train_no="12004", current_station_code="GZB", destination_station_code="CNB",
            current_arrival_delay_min=None, current_scheduled_arrival=_at(6, 40),
            destination_scheduled_arrival=_at(11, 23), metadata=meta,
        )
        assert f is None and "arrival delay" in err.lower()
        # Missing train type
        f, err = build_h4_features(
            train_no="99999", current_station_code="GZB", destination_station_code="CNB",
            current_arrival_delay_min=10.0, current_scheduled_arrival=_at(6, 40),
            destination_scheduled_arrival=_at(11, 23), metadata=meta,
        )
        assert f is None and "train_type_normalized" in err
        # Missing current or destination zone
        f, err = build_h4_features(
            train_no="12004", current_station_code="GZB", destination_station_code="ZZZ",
            current_arrival_delay_min=10.0, current_scheduled_arrival=_at(6, 40),
            destination_scheduled_arrival=_at(11, 23), metadata=meta,
        )
        assert f is None and "ZZZ" in err
        # Negative segment duration
        assert scheduled_segment_duration_min(_at(12, 0), _at(11, 0)) is None


# =============================================================================
# 2. Synthetic-fixture H4 integration tests (isolated from production artifacts)
# =============================================================================
class TestSyntheticH4Integration:
    def setup_method(self):
        clear_predictor_cache()

    def test_synthetic_h4_hierarchy_partial_fallback_early_punctual_delayed_and_overnight(self, tmp_path):
        # Delay buckets: (-inf,0)->0, [0,15)->1, [15,30)->2, [30,60)->3
        # Duration buckets: [30,60)->1, [60,120)->2, [120,240)->3, [240,480)->4
        fixture_dir = _write_synthetic_h4_fixture(
            tmp_path / "synth_h4",
            l1_rows=[
                # Exact L1 hit for GZB -> CNB in delay bucket 2 ([15, 30))
                ("12004", "GZB", "CNB", 2, 10, 10, 20.0, 20.0, 15.0, 25.0),
            ],
            l2_rows=[
                ("12004", "GZB", "CNB", 15, 15, 12.0, 12.0, 8.0, 16.0),
            ],
            l3_rows=[
                ("GZB", "CNB", 2, 20, 20, 10.0, 10.0, 6.0, 14.0),
            ],
            l4_rows=[
                ("SHT", 4, 0, 25, 25, 4.0, 4.0, 1.0, 7.0),   # early train (delay < 0)
                ("SHT", 4, 1, 25, 25, 6.0, 6.0, 2.0, 9.0),   # punctual train (delay == 0)
                ("SHT", 4, 2, 25, 25, 8.0, 8.0, 4.0, 12.0),  # delayed train (15 <= delay < 30)
                ("SHT", 3, 2, 25, 25, -4.0, -4.0, -8.0, 0.0),  # overnight segment [120, 240)
            ],
            l5_rows=[
                (4, 0, 50, 50, 2.0, 2.0, 0.0, 5.0),
                (4, 1, 50, 50, 3.0, 3.0, 0.0, 6.0),
                (4, 2, 50, 50, 5.0, 5.0, 1.0, 9.0),
                (3, 2, 50, 50, -2.0, -2.0, -5.0, 1.0),
            ],
        )
        canonical = HistoricalPredictor.from_fixture(fixture_dir)
        meta = ModelMetadata(
            train_types={"12004": "SHT"},
            station_zones={"GZB": "NR", "CNB": "NCR", "ON": "NR", "LJN": "NER"},  # "NOZONE" intentionally omitted
        )
        engine = TrainedModelEngine(
            str(fixture_dir),
            require_production_training_rows=False,
            expected_model_identity=None,
            metadata=meta,
        )

        # Overnight route: GZB at 23:00 -> NOZONE (missing zone) at 23:45 -> ON at 02:00 (+1 day, dur=180 -> bkt 3)
        # -> CNB at 03:30 (+1 day, dur=270 -> bkt 4) -> LJN (terminus) at 05:00 (+1 day)
        stops = (
            Stop("NDLS", "New Delhi", 22 * 60, "ml", 22 * 60),
            Stop("GZB", "Ghaziabad", 23 * 60, "ml", 23 * 60 + 2),
            Stop("NOZONE", "Missing Zone Halt", 23 * 60 + 45, "ml", 23 * 60 + 47),
            Stop("ON", "Unnao Jn", 26 * 60, "ml", 26 * 60 + 2),
            Stop("CNB", "Kanpur Central", 27 * 60 + 30, "ml", 27 * 60 + 35),
            Stop("LJN", "Lucknow Junction", 29 * 60, "terminal_carry_forward", None),
        )
        train = Train(
            "12004", "Overnight Test", stops, 0,
            ml_pairs=frozenset({("GZB", "NOZONE"), ("GZB", "ON"), ("GZB", "CNB")}),
        )
        reg = Registry((train,))

        # Delayed train with arrival_delay=20.0, departure_delay=28.0 (must use arrival=20.0 for H4, dep=28.0 for baseline!)
        st = RunStatus(
            "12004", D, "GZB", _at(23, 30), 28.0, _at(23, 32),
            arrival_delay_min=20.0, departure_delay_min=28.0, delay_basis="departure",
        )
        services = build_services(
            Settings(data_mode="live_ml", model_path=str(fixture_dir), cache_dir=str(tmp_path / "c1")),
            registry=reg, rail=_StaticRail(st), engine=engine, clock=lambda: _at(23, 34),
        )
        client = TestClient(create_app(services))
        assert client.get("/health").json()["model_available"] is True

        resp = client.post("/api/v1/predictions", json={
            "train_number": "12004", "origin_date": "2026-12-18",
            "boarding_station": "NDLS", "destination_station": "LJN",
        }).json()

        by = {p["station"]["code"]: p for p in resp["predictions"]}
        # NOZONE failed metadata -> fell back to baseline (departure delay 28.0) without invalidating ON or CNB!
        assert by["NOZONE"]["basis"] == "baseline_carry_forward"
        assert by["NOZONE"]["predicted_delay_minutes"] == 28.0

        # ON missed L1/L2/L3 -> used L5+L4 hierarchical fallback with overnight duration 180.0 min
        exp_on = canonical.predict_one({
            "train_no": "12004", "train_type_normalized": "SHT",
            "current_station_code": "GZB", "destination_station_code": "ON",
            "current_delay_min": 20.0, "scheduled_segment_duration_min": 180.0,
            "current_zone": "NR", "destination_zone": "NR",
        }, variant="H4", min_support=1, k=10.0)
        assert exp_on["selected_level"] == "L4" and exp_on["levels_used"] == "L5,L4"
        assert by["ON"]["basis"] == "trained_model"
        assert by["ON"]["predicted_delay_minutes"] == round(exp_on["predicted_delay_min"], 1)
        assert dt.datetime.fromisoformat(by["ON"]["predicted_arrival"]) == (
            ist_datetime(D, 26 * 60) + dt.timedelta(minutes=exp_on["predicted_delay_min"])
        )

        # CNB hit L1..L5 -> exact match with canonical predictor, never adding current_delay twice
        exp_cnb = canonical.predict_one({
            "train_no": "12004", "train_type_normalized": "SHT",
            "current_station_code": "GZB", "destination_station_code": "CNB",
            "current_delay_min": 20.0, "scheduled_segment_duration_min": 270.0,
            "current_zone": "NR", "destination_zone": "NCR",
        }, variant="H4", min_support=1, k=10.0)
        assert exp_cnb["selected_level"] == "L1"
        assert by["CNB"]["basis"] == "trained_model"
        assert by["CNB"]["predicted_delay_minutes"] == round(exp_cnb["predicted_delay_min"], 1)

        # Terminal LJN carries forward CNB's H4 prediction, not baseline 28.0
        assert by["LJN"]["basis"] == "terminal_carry_forward"
        assert by["LJN"]["predicted_delay_minutes"] == by["CNB"]["predicted_delay_minutes"]
        assert resp["destination"]["model_arrival"] is None  # terminal carry-forward, not direct model
        assert not any("model" in w.lower() or "fallback" in w.lower() or "NOZONE" in w for w in resp["warnings"])
        assert any("NOZONE" in d for d in resp["debug"]["diagnostics"])

        # Early (-10.0) and punctual (0.0) trains match canonical H4 identically
        for arr_delay in (-10.0, 0.0):
            ctx = PredictionContext(
                train, 1, arr_delay, _at(23, 5), ((4, stops[4]),),
                current_arrival_delay_min=arr_delay,
                current_scheduled_arrival=ist_datetime(D, 23 * 60),
                candidate_scheduled_arrivals={4: ist_datetime(D, 27 * 60 + 30)},
            )
            res = engine.predict(ctx)
            exp = canonical.predict_one({
                "train_no": "12004", "train_type_normalized": "SHT",
                "current_station_code": "GZB", "destination_station_code": "CNB",
                "current_delay_min": arr_delay, "scheduled_segment_duration_min": 270.0,
                "current_zone": "NR", "destination_zone": "NCR",
            }, variant="H4", min_support=1, k=10.0)
            assert abs(res.predictions[0].delay_min - exp["predicted_delay_min"]) == 0.0

    def test_synthetic_h4_all_levels_miss_falls_back_to_baseline(self, tmp_path):
        # Empty L1-L5 fixture -> H4 returns baseline_fallback=True -> backend falls back cleanly
        fixture_dir = _write_synthetic_h4_fixture(tmp_path / "empty_h4")
        engine = TrainedModelEngine(
            str(fixture_dir), require_production_training_rows=False, expected_model_identity=None,
        )
        reg = Registry.from_files()
        st = RunStatus("12004", D, "GZB", _at(6, 55), 15.0, _at(6, 56), arrival_delay_min=10.0, delay_basis="departure")
        services = build_services(
            Settings(data_mode="live_ml", model_path=str(fixture_dir), cache_dir=str(tmp_path / "c2")),
            registry=reg, rail=_StaticRail(st), engine=engine, clock=lambda: _at(6, 58),
        )
        r = TestClient(create_app(services)).post("/api/v1/predictions", json={
            "train_number": "12004", "origin_date": "2026-12-18",
            "boarding_station": "NDLS", "destination_station": "CNB",
        }).json()
        assert r["debug"]["prediction_method"] == "baseline_carry_forward"
        assert r["debug"]["effective_mode"] == "live_baseline"
        assert r["destination"]["predicted_delay_minutes"] == 15.0  # departure carry-forward baseline
        assert r["destination"]["model_arrival"] is None
        assert not any("baseline" in w.lower() or "model" in w.lower() for w in r["warnings"])

    def test_missing_or_corrupt_artifacts_fail_closed_to_baseline_silently(self, tmp_path):
        reg = Registry.from_files()
        st = RunStatus("12004", D, "GZB", _at(6, 50), 12.0, _at(6, 51), arrival_delay_min=10.0, delay_basis="departure")

        # Case A: Missing directory
        missing = tmp_path / "does_not_exist"
        s_miss = build_services(
            Settings(data_mode="live_ml", model_path=str(missing), cache_dir=str(tmp_path / "cm")),
            registry=reg, rail=_StaticRail(st), clock=lambda: _at(6, 53),
        )
        c_miss = TestClient(create_app(s_miss))
        assert c_miss.get("/health").json()["model_available"] is False
        r_miss = c_miss.post("/api/v1/predictions", json={
            "train_number": "12004", "origin_date": "2026-12-18",
            "boarding_station": "NDLS", "destination_station": "CNB",
        }).json()
        assert r_miss["debug"]["prediction_method"] == "baseline_carry_forward"
        assert r_miss["debug"]["effective_mode"] == "live_baseline"
        assert r_miss["debug"]["prediction_fallback_reason"] is not None
        assert r_miss["destination"]["predicted_delay_minutes"] == 12.0
        assert not any("model" in w.lower() or "corrupt" in w.lower() for w in r_miss["warnings"])

        # Case B: Corrupt Parquet file (SHA-256 mismatch)
        corrupt_dir = _write_synthetic_h4_fixture(tmp_path / "corrupt_h4", training_rows=3_108_366)
        (corrupt_dir / "L5.parquet").write_bytes(b"corrupted-parquet-bytes")
        s_bad = build_services(
            Settings(data_mode="live_ml", model_path=str(corrupt_dir), cache_dir=str(tmp_path / "cb")),
            registry=reg, rail=_StaticRail(st), clock=lambda: _at(6, 53),
        )
        c_bad = TestClient(create_app(s_bad))
        assert c_bad.get("/health").json()["model_available"] is False
        r_bad = c_bad.post("/api/v1/predictions", json={
            "train_number": "12004", "origin_date": "2026-12-18",
            "boarding_station": "NDLS", "destination_station": "CNB",
        }).json()
        assert r_bad["debug"]["prediction_method"] == "baseline_carry_forward"
        assert "SHA-256" in (r_bad["debug"]["prediction_fallback_reason"] or "")
        assert not any("sha" in w.lower() or "model" in w.lower() for w in r_bad["warnings"])

        # Case C: Valid synthetic fixture rejected by production identity gate when loaded as production
        wrong_id_dir = _write_synthetic_h4_fixture(tmp_path / "wrong_id", training_rows=3_108_366)
        with pytest.raises(ModelUnavailable, match="identity mismatch"):
            TrainedModelEngine(str(wrong_id_dir)).predict(
                PredictionContext(reg.get("12004"), 1, 10.0, _at(6, 51), ((6, reg.get("12004").stops[6]),),
                                  current_arrival_delay_min=10.0)
            )


# =============================================================================
# 3. Genuine frozen H4 artifact integration tests (production V2.2 artifacts)
# =============================================================================
@pytest.mark.skipif(
    FROZEN_H4_DIR is None,
    reason="Frozen H4 artifacts (models/historical/artifacts/v1) not present in this checkout.",
)
class TestGenuineFrozenH4Integration:
    def test_genuine_12003_recorded_inprogress_uses_arrival_delay_and_matches_canonical(self, tmp_path):
        raw = json.loads((FIXTURES / "railradar_live_12003_inprogress_20261218.json").read_text("utf-8"))
        st = parse_live_status(raw, "12003", D)
        assert st.last_station_code == "ALJN"
        assert st.arrival_delay_min == 24.0 and st.departure_delay_min == 26.0 and st.delay_min == 26.0

        clock_now = st.as_of + dt.timedelta(minutes=2)
        settings = Settings(data_mode="live_ml", model_path=str(FROZEN_H4_DIR), cache_dir=str(tmp_path / "c1"))
        services = build_services(settings, registry=Registry.from_files(), rail=_StaticRail(st), clock=lambda: clock_now)
        client = TestClient(create_app(services))

        assert client.get("/health").json()["model_available"] is True

        # Destination = GZB (verified ML pair ALJN -> GZB)
        r_gzb = client.post("/api/v1/predictions", json={
            "train_number": "12003", "origin_date": "2026-12-18",
            "boarding_station": "LJN", "destination_station": "GZB",
        }).json()

        canonical = HistoricalPredictor(model_dir=FROZEN_H4_DIR)
        assert canonical.model_identity == APPROVED_MODEL_IDENTITY
        expected = canonical.predict_one({
            "train_no": "12003",
            "train_type_normalized": "SHT",
            "current_station_code": "ALJN",
            "destination_station_code": "GZB",
            "current_delay_min": 24.0,  # arrival delay, NOT departure delay 26.0
            "scheduled_segment_duration_min": 83.0,  # 21:38 - 20:15
            "current_zone": "NCR",
            "destination_zone": "NR",
        }, variant="H4", min_support=1, k=10.0)

        assert r_gzb["debug"]["prediction_method"] == "trained_model"
        assert r_gzb["debug"]["effective_mode"] == "live_ml"
        assert r_gzb["debug"]["model_version"] == f"H4_s1_k10:{APPROVED_MODEL_IDENTITY[:12]}"
        gzb_pred = r_gzb["predictions"][0]
        assert gzb_pred["basis"] == "trained_model"
        assert gzb_pred["predicted_delay_minutes"] == round(expected["predicted_delay_min"], 1)
        exp_arr = dt.datetime(2026, 12, 18, 21, 38, tzinfo=IST) + dt.timedelta(minutes=expected["predicted_delay_min"])
        assert dt.datetime.fromisoformat(gzb_pred["predicted_arrival"]) == exp_arr
        assert r_gzb["destination"]["model_arrival"] == gzb_pred["predicted_arrival"]
        # Carry-forward baseline still uses departure delay (26.0 min), kept strictly separate from H4
        assert r_gzb["destination"]["carry_forward_arrival"] == "2026-12-18T22:04:00+05:30"
        assert not any("model" in w.lower() or "h4" in w.lower() for w in r_gzb["warnings"])

    def test_genuine_12004_multiple_destinations_terminal_and_unsupported_origin_pair(self, tmp_path):
        raw_full = json.loads((FIXTURES / "railradar_live_12004_20261218.json").read_text("utf-8"))
        # 1) Mid-journey at GZB: 6 verified ML destinations + terminal LJN
        raw_gzb = slice_recording_at_station(raw_full, "GZB")
        st_gzb = parse_live_status(raw_gzb, "12004", D)
        clock_now = st_gzb.as_of + dt.timedelta(minutes=2)
        services = build_services(
            Settings(data_mode="live_ml", model_path=str(FROZEN_H4_DIR), cache_dir=str(tmp_path / "c2")),
            registry=Registry.from_files(), rail=_StaticRail(st_gzb), clock=lambda: clock_now,
        )
        client = TestClient(create_app(services))
        resp = client.post("/api/v1/predictions", json={
            "train_number": "12004", "origin_date": "2026-12-18",
            "boarding_station": "NDLS", "destination_station": "LJN",
        }).json()

        canonical = HistoricalPredictor(model_dir=FROZEN_H4_DIR)
        meta = load_model_metadata()
        halts_by_code = {h.code: h for h in st_gzb.halts}
        curr_sched = halts_by_code["GZB"].sched_arr
        by = {p["station"]["code"]: p for p in resp["predictions"]}
        for code in ("ALJN", "TDL", "ETW", "PHD", "CNB", "ON"):
            assert by[code]["basis"] == "trained_model"
            dur = (halts_by_code[code].sched_arr - curr_sched).total_seconds() / 60.0
            exp = canonical.predict_one({
                "train_no": "12004", "train_type_normalized": "SHT",
                "current_station_code": "GZB", "destination_station_code": code,
                "current_delay_min": st_gzb.arrival_delay_min,
                "scheduled_segment_duration_min": dur,
                "current_zone": meta.zone_for("GZB"),
                "destination_zone": meta.zone_for(code),
            }, variant="H4", min_support=1, k=10.0)
            exp_arr = halts_by_code[code].sched_arr + dt.timedelta(minutes=exp["predicted_delay_min"])
            assert dt.datetime.fromisoformat(by[code]["predicted_arrival"]) == exp_arr

        # LJN is terminal_carry_forward carrying ON's H4 delay
        assert by["LJN"]["basis"] == "terminal_carry_forward"
        assert by["LJN"]["predicted_delay_minutes"] == by["ON"]["predicted_delay_minutes"]

        # 2) At origin NDLS: NDLS->* pairs are NOT in ml_pairs.json -> baseline_carry_forward only
        raw_ndls = slice_recording_at_station(raw_full, "NDLS")
        st_ndls = parse_live_status(raw_ndls, "12004", D)
        services_ndls = build_services(
            Settings(data_mode="live_ml", model_path=str(FROZEN_H4_DIR), cache_dir=str(tmp_path / "c3")),
            registry=Registry.from_files(), rail=_StaticRail(st_ndls), clock=lambda: st_ndls.as_of + dt.timedelta(minutes=1),
        )
        r_ndls = TestClient(create_app(services_ndls)).post("/api/v1/predictions", json={
            "train_number": "12004", "origin_date": "2026-12-18",
            "boarding_station": "NDLS", "destination_station": "CNB",
        }).json()
        assert r_ndls["debug"]["prediction_method"] == "baseline_carry_forward"
        assert all(p["basis"] == "baseline_carry_forward" for p in r_ndls["predictions"])

    def test_repeated_requests_load_predictor_once_only(self, tmp_path):
        clear_predictor_cache()
        raw = json.loads((FIXTURES / "railradar_live_12003_inprogress_20261218.json").read_text("utf-8"))
        st = parse_live_status(raw, "12003", D)
        clock_now = st.as_of + dt.timedelta(minutes=2)

        load_count = {"n": 0}
        real_init = HistoricalPredictor.__init__

        def counting_init(self, *args, **kwargs):
            load_count["n"] += 1
            return real_init(self, *args, **kwargs)

        with mock.patch.object(HistoricalPredictor, "__init__", counting_init):
            settings = Settings(data_mode="live_ml", model_path=str(FROZEN_H4_DIR), cache_dir=str(tmp_path / "c4"))
            s1 = build_services(settings, registry=Registry.from_files(), rail=_StaticRail(st), clock=lambda: clock_now)
            c1 = TestClient(create_app(s1))
            for _ in range(5):
                r = c1.post("/api/v1/predictions", json={
                    "train_number": "12003", "origin_date": "2026-12-18",
                    "boarding_station": "LJN", "destination_station": "GZB",
                })
                assert r.status_code == 200 and r.json()["debug"]["prediction_method"] == "trained_model"
            # Even a second Services instance targeting the same artifact path reuses the cached predictor
            s2 = build_services(settings, registry=Registry.from_files(), rail=_StaticRail(st), clock=lambda: clock_now)
            r2 = TestClient(create_app(s2)).post("/api/v1/predictions", json={
                "train_number": "12003", "origin_date": "2026-12-18",
                "boarding_station": "LJN", "destination_station": "GZB",
            })
            assert r2.status_code == 200 and r2.json()["debug"]["prediction_method"] == "trained_model"

        assert load_count["n"] == 1

    def test_tracking_monitoring_commitments_and_priority_independence_with_h4(self, tmp_path):
        raw_gzb = slice_recording_at_station(
            json.loads((FIXTURES / "railradar_live_12004_20261218.json").read_text("utf-8")), "GZB"
        )
        st = parse_live_status(raw_gzb, "12004", D)
        clock_now = st.as_of + dt.timedelta(minutes=2)
        rail = _StaticRail(st)
        services = build_services(
            Settings(data_mode="live_ml", model_path=str(FROZEN_H4_DIR), cache_dir=str(tmp_path / "c5")),
            registry=Registry.from_files(), rail=rail, clock=lambda: clock_now,
        )
        client = TestClient(create_app(services))

        # Priority must NEVER influence H4 predicted delay or arrival
        p1 = client.post("/api/v1/predictions", json={
            "train_number": "12004", "origin_date": "2026-12-18",
            "boarding_station": "NDLS", "destination_station": "CNB",
            "commitment": {"type": "personal", "date": "2026-12-18", "time": "12:40", "buffer_minutes": 15, "priority": 1},
        }).json()
        p5 = client.post("/api/v1/predictions", json={
            "train_number": "12004", "origin_date": "2026-12-18",
            "boarding_station": "NDLS", "destination_station": "CNB",
            "commitment": {"type": "personal", "date": "2026-12-18", "time": "12:40", "buffer_minutes": 15, "priority": 5},
        }).json()
        assert p1["destination"]["predicted_arrival"] == p5["destination"]["predicted_arrival"]
        assert p1["destination"]["predicted_delay_minutes"] == p5["destination"]["predicted_delay_minutes"]
        assert p1["commitment"]["margin_minutes"] == p5["commitment"]["margin_minutes"]
        assert p1["commitment"]["risk_level"] != p5["commitment"]["risk_level"]  # P5 stricter than P1
        assert p5["commitment"]["miss_probability_percent"] is None  # no demo prob in live_ml

        # Tracking lifecycle + monitor pass using genuine H4 predictions
        created = client.post("/api/v1/tracking", json={
            "train_number": "12004", "origin_date": "2026-12-18",
            "boarding_station": "NDLS", "destination_station": "CNB",
            "commitment": {"type": "personal", "date": "2026-12-18", "time": "12:40", "buffer_minutes": 15, "priority": 5},
        }).json()
        sid = created["session_id"]
        assert created["assessment"]["debug"]["prediction_method"] == "trained_model"
        assert len(created["assessment"]["alerts"]["new"]) == 1  # elevated alert raised on H4 prediction

        # Refresh deduplicates
        refreshed = client.get(f"/api/v1/tracking/{sid}").json()
        assert refreshed["assessment"]["alerts"]["new"] == []
        assert len(refreshed["assessment"]["alerts"]["recent"]) == 1

        # Background monitor re-assesses with H4 without error
        summary = asyncio.run(run_monitor(services))
        assert summary["sessions"] == 1 and summary["assessed"] == 1 and summary["errors"] == 0

    def test_offline_recorded_runner_script(self):
        out = run_offline_prediction(
            recording_path=FIXTURES / "railradar_live_12003_inprogress_20261218.json",
            model_dir=FROZEN_H4_DIR,
            boarding="LJN",
            destination="NDLS",
        )
        assert out["supported"] is True
        assert out["debug"]["prediction_method"] == "trained_model"
        assert out["debug"]["model_version"] == f"H4_s1_k10:{APPROVED_MODEL_IDENTITY[:12]}"
        by = {p["station"]["code"]: p["basis"] for p in out["predictions"]}
        assert by == {"GZB": "trained_model", "NDLS": "terminal_carry_forward"}

    @pytest.mark.skipif(
        VALIDATION_PARITY_PATHS is None,
        reason="Local V2.2 validation context or saved H4 comparison parquet not present.",
    )
    def test_numerical_equivalence_against_saved_h4_validation_predictions(self):
        val_dir, saved_cmp = VALIDATION_PARITY_PATHS
        saved_df = pq.read_table(saved_cmp, columns=["sample_id", "H4_s1_k10_predicted_delay_min"]).to_pandas()
        saved_map = dict(zip(saved_df["sample_id"].to_numpy(), saved_df["H4_s1_k10_predicted_delay_min"].to_numpy()))

        # Representative sample: all 12004/12003 validation pairs (618) + stratified draw across partitions
        legacy = pq.read_table(val_dir / "legacy.parquet").to_pandas()
        sample_df = pd.concat([
            legacy[legacy["train_no"].isin(["12004", "12003"])],
            legacy[~legacy["train_no"].isin(["12004", "12003"])].sample(n=400, random_state=42),
        ], ignore_index=True)

        engine = TrainedModelEngine(str(FROZEN_H4_DIR))
        canonical = HistoricalPredictor(model_dir=FROZEN_H4_DIR)
        max_diff_canonical = 0.0
        max_diff_saved = 0.0

        for row in sample_df.itertuples(index=False):
            curr_sched = to_ist(row.current_scheduled_arrival_ist.to_pydatetime())
            dest_sched = to_ist(row.destination_scheduled_arrival_ist.to_pydatetime())
            dummy_stops = (
                Stop("ORG", "Origin", 0, "ml"),
                Stop(row.current_station_code, row.current_station_code, 60, "ml"),
                Stop(row.destination_station_code, row.destination_station_code, 120, "ml"),
            )
            train = Train(
                str(row.train_no), f"Train {row.train_no}", dummy_stops, 0,
                ml_pairs=frozenset({(row.current_station_code, row.destination_station_code)}),
            )
            ctx = PredictionContext(
                train=train,
                last_index=1,
                current_delay_min=float(row.current_delay_min) + 7.0,  # ensure departure delay is NOT used
                as_of=to_ist(row.prediction_timestamp_ist.to_pydatetime()),
                candidate_stops=((2, dummy_stops[2]),),
                current_arrival_delay_min=float(row.current_delay_min),
                current_scheduled_arrival=curr_sched,
                candidate_scheduled_arrivals={2: dest_sched},
            )
            backend_pred = engine.predict(ctx).predictions[0].delay_min
            can_pred = float(canonical.predict_one({
                "train_no": str(row.train_no),
                "train_type_normalized": str(row.train_type_normalized),
                "current_station_code": str(row.current_station_code),
                "destination_station_code": str(row.destination_station_code),
                "current_delay_min": float(row.current_delay_min),
                "scheduled_segment_duration_min": float(row.scheduled_segment_duration_min),
                "current_zone": str(row.current_zone),
                "destination_zone": str(row.destination_zone),
            }, variant="H4", min_support=1, k=10.0)["predicted_delay_min"])
            saved_pred = float(saved_map[int(row.sample_id)])

            max_diff_canonical = max(max_diff_canonical, abs(backend_pred - can_pred))
            max_diff_saved = max(max_diff_saved, abs(backend_pred - saved_pred))

        assert len(sample_df) == 1018
        assert max_diff_canonical == 0.0
        assert max_diff_saved == 0.0
