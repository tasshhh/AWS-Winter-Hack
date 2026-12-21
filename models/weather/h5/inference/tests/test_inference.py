"""Deterministic unit and integration tests for Fog Mode H5-v1 inference."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from models.historical.training.contract import (
    CONTRACT_VERSION as H4_CONTRACT_VERSION,
    DELAY_EDGES,
    DURATION_EDGES,
    KEYS as H4_KEYS,
    LEVELS as H4_LEVELS,
)
from models.weather.h5.inference.contract import (
    CONTRACT_VERSION,
    LEVEL_KEYS,
    LEVEL_ORDER,
    LEVEL_WEATHER_FILE,
    PREDICTION_OUTPUT_COLUMNS,
    RELEASE_NAME,
    RUN_ID,
    bucket_scalar,
    canonical_json_bytes,
    sha256_file,
)
from models.weather.h5.inference.predictor import H5Predictor
from models.weather.h5.inference.runner import run_inference_stage

IST = timezone(timedelta(hours=5, minutes=30))
FIXTURE_DATA_ID = "synthetic-data-id-h5-v1-test-0001"


def _write_h4_fixture(
    h4_dir: Path,
    tables_by_level: dict[str, list[dict[str, Any]]],
    training_rows: int = 100_000,
) -> str:
    """Write a complete, valid 3B-v1 H4 artifact directory and return manifest SHA-256."""
    h4_dir.mkdir(parents=True, exist_ok=True)
    files_meta: dict[str, dict[str, Any]] = {}

    for level in H4_LEVELS:
        key_cols = list(H4_KEYS[level])
        rows = tables_by_level.get(level, [])
        fields: list[pa.Field] = []
        arrays: list[pa.Array] = []

        for col in key_cols:
            if col in ("delay_bucket", "duration_bucket"):
                fields.append(pa.field(col, pa.int8(), nullable=False))
                arrays.append(pa.array([int(r[col]) for r in rows], type=pa.int8()))
            else:
                fields.append(pa.field(col, pa.string(), nullable=False))
                arrays.append(pa.array([str(r[col]) for r in rows], type=pa.string()))

        for col, pa_t in (
            ("sample_count", pa.int64()),
            ("journey_count", pa.int64()),
            ("median_change", pa.float64()),
            ("mean_change", pa.float64()),
            ("q25", pa.float64()),
            ("q75", pa.float64()),
        ):
            fields.append(pa.field(col, pa_t, nullable=False))
            if pa.types.is_int64(pa_t):
                vals = [int(r.get(col, r["journey_count"])) for r in rows]
            else:
                vals = [float(r.get(col, r["median_change"])) for r in rows]
            arrays.append(pa.array(vals, type=pa_t))

        table = pa.Table.from_arrays(arrays, schema=pa.schema(fields))
        fpath = h4_dir / f"{level}.parquet"
        pq.write_table(table, fpath)
        files_meta[level] = {
            "path": f"{level}.parquet",
            "rows": int(table.num_rows),
            "sha256": sha256_file(fpath),
        }

    manifest = {
        "contract_version": H4_CONTRACT_VERSION,
        "release": RELEASE_NAME,
        "split": "train",
        "training_rows": training_rows,
        "keys": {lvl: list(H4_KEYS[lvl]) for lvl in H4_LEVELS},
        "delay_edges": list(DELAY_EDGES),
        "duration_edges": list(DURATION_EDGES),
        "files": files_meta,
    }
    mpath = h4_dir / "manifest.json"
    mpath.write_bytes(canonical_json_bytes(manifest))
    return sha256_file(mpath)


def _write_weather_table(
    path: Path,
    level: str,
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    key_cols = list(LEVEL_KEYS[level])
    fields: list[pa.Field] = []
    arrays: list[pa.Array] = []

    for col in key_cols:
        if col in ("delay_bucket", "duration_bucket"):
            fields.append(pa.field(col, pa.int8(), nullable=False))
            arrays.append(pa.array([int(r[col]) for r in rows], type=pa.int8()))
        else:
            fields.append(pa.field(col, pa.string(), nullable=False))
            arrays.append(pa.array([str(r[col]) for r in rows], type=pa.string()))

    fields.extend(
        [
            pa.field("weather_bucket", pa.int8(), nullable=False),
            pa.field("sample_count", pa.int64(), nullable=False),
            pa.field("journey_count", pa.int64(), nullable=False),
            pa.field("date_count", pa.int64(), nullable=False),
            pa.field("median_change", pa.float64(), nullable=False),
        ]
    )
    arrays.extend(
        [
            pa.array([int(r["weather_bucket"]) for r in rows], type=pa.int8()),
            pa.array([int(r.get("sample_count", r["journey_count"])) for r in rows], type=pa.int64()),
            pa.array([int(r["journey_count"]) for r in rows], type=pa.int64()),
            pa.array([int(r.get("date_count", min(int(r["journey_count"]), 5))) for r in rows], type=pa.int64()),
            pa.array([float(r["median_change"]) for r in rows], type=pa.float64()),
        ]
    )

    table = pa.Table.from_arrays(arrays, schema=pa.schema(fields))
    pq.write_table(table, path)
    return {
        "path": path.relative_to(path.parents[1]).as_posix(),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "rows": int(table.num_rows),
    }


def _write_artifacts_fixture(
    artifacts_dir: Path,
    *,
    h4_sha: str,
    inputs_sha: str,
    tables_a: dict[str, list[dict[str, Any]]],
    tables_b: dict[str, list[dict[str, Any]]],
    data_id: str = FIXTURE_DATA_ID,
) -> str:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    files_list: list[dict[str, Any]] = []
    for variant, tmap in (("H5-A", tables_a), ("H5-B", tables_b)):
        for level in LEVEL_ORDER:
            fpath = artifacts_dir / variant / LEVEL_WEATHER_FILE[level]
            entry = _write_weather_table(fpath, level, tmap.get(level, []))
            files_list.append(entry)

    manifest = {
        "status": "complete",
        "contract": CONTRACT_VERSION,
        "release": RELEASE_NAME,
        "run_id": RUN_ID,
        "stage": "artifacts",
        "data_id": data_id,
        "h4_manifest_sha256": h4_sha,
        "upstream": {"inputs": inputs_sha},
        "files": files_list,
    }
    mpath = artifacts_dir / "manifest.json"
    mpath.write_bytes(canonical_json_bytes(manifest))
    return sha256_file(mpath)


def _make_feature_row(
    sample_id: int,
    *,
    journey_id: str = "J001",
    train_no: str = "12004",
    train_type_normalized: str = "SHATABDI",
    current_station_code: str = "NDLS",
    destination_station_code: str = "CNB",
    current_zone: str = "NR",
    destination_zone: str = "NCR",
    current_delay_min: float = 60.0,
    scheduled_segment_duration_min: float = 150.0,
    fog_a: int | None = None,
    fog_b: int | None = None,
    route_weather_coverage: float | None = None,
) -> dict[str, Any]:
    if fog_b is not None and route_weather_coverage is None:
        route_weather_coverage = 1.0
    return {
        "sample_id": int(sample_id),
        "journey_id": journey_id,
        "train_no": train_no,
        "train_type_normalized": train_type_normalized,
        "current_station_code": current_station_code,
        "destination_station_code": destination_station_code,
        "current_zone": current_zone,
        "destination_zone": destination_zone,
        "current_delay_min": float(current_delay_min),
        "scheduled_segment_duration_min": float(scheduled_segment_duration_min),
        "delay_bucket": bucket_scalar(current_delay_min, DELAY_EDGES),
        "duration_bucket": bucket_scalar(scheduled_segment_duration_min, DURATION_EDGES),
        "prediction_timestamp_ist": datetime(2026, 1, 5, 8, 30, tzinfo=IST),
        "journey_date": date(2026, 1, 5),
        "fog_a": fog_a,
        "fog_b": fog_b,
        "route_weather_coverage": route_weather_coverage,
    }


def _rows_to_feature_arrow(rows: list[dict[str, Any]]) -> pa.Table:
    schema = pa.schema(
        [
            pa.field("sample_id", pa.int64(), nullable=False),
            pa.field("journey_id", pa.string(), nullable=False),
            pa.field("train_no", pa.string(), nullable=True),
            pa.field("train_type_normalized", pa.string(), nullable=True),
            pa.field("current_station_code", pa.string(), nullable=True),
            pa.field("destination_station_code", pa.string(), nullable=True),
            pa.field("current_zone", pa.string(), nullable=True),
            pa.field("destination_zone", pa.string(), nullable=True),
            pa.field("current_delay_min", pa.float64(), nullable=False),
            pa.field("scheduled_segment_duration_min", pa.float64(), nullable=False),
            pa.field("delay_bucket", pa.int8(), nullable=False),
            pa.field("duration_bucket", pa.int8(), nullable=False),
            pa.field("prediction_timestamp_ist", pa.timestamp("us", tz="Asia/Kolkata"), nullable=False),
            pa.field("journey_date", pa.date32(), nullable=False),
            pa.field("fog_a", pa.int8(), nullable=True),
            pa.field("fog_b", pa.int8(), nullable=True),
            pa.field("route_weather_coverage", pa.float64(), nullable=True),
        ]
    )
    cols = {f.name: [r[f.name] for r in rows] for f in schema}
    return pa.Table.from_pydict(cols, schema=schema)


def _write_inputs_fixture(
    inputs_dir: Path,
    partitions: dict[str, list[dict[str, Any]]],
    *,
    h4_sha: str,
    data_id: str = FIXTURE_DATA_ID,
    include_fake_train_entry: bool = True,
) -> str:
    """Write input-preparation inputs directory with validation/features/part-*.parquet.

    Optionally declares a train/features/part-000.parquet entry in manifest WITHOUT
    creating it on disk to prove the inference stage never opens train files.
    """
    val_dir = inputs_dir / "validation" / "features"
    val_dir.mkdir(parents=True, exist_ok=True)
    files_list: list[dict[str, Any]] = []

    if include_fake_train_entry:
        files_list.append(
            {
                "path": "train/features/part-000.parquet",
                "bytes": 999999,
                "sha256": "a" * 64,
                "rows": 12345,
            }
        )

    for fname, rows in sorted(partitions.items()):
        fpath = val_dir / fname
        tbl = _rows_to_feature_arrow(rows)
        pq.write_table(tbl, fpath)
        files_list.append(
            {
                "path": f"validation/features/{fname}",
                "bytes": fpath.stat().st_size,
                "sha256": sha256_file(fpath),
                "rows": int(tbl.num_rows),
            }
        )

    manifest = {
        "status": "complete",
        "contract": CONTRACT_VERSION,
        "release": RELEASE_NAME,
        "run_id": RUN_ID,
        "stage": "inputs",
        "data_id": data_id,
        "h4_manifest_sha256": h4_sha,
        "upstream": {},
        "files": files_list,
    }
    mpath = inputs_dir / "manifest.json"
    mpath.write_bytes(canonical_json_bytes(manifest))
    return sha256_file(mpath)


def _build_rich_fixture(tmp_path: Path) -> dict[str, Any]:
    """Build a multi-level synthetic fixture covering all contract math and edge cases."""
    # Bucket reference:
    # delay=60 -> delay_bucket=4; delay=-10 -> delay_bucket=0; delay=25 -> delay_bucket=2
    # dur=150 -> duration_bucket=3; dur=45 -> duration_bucket=1
    h4_tables: dict[str, list[dict[str, Any]]] = {
        "L5": [
            # Worked single-level unit case: duration_bucket=3, delay_bucket=4, n=20, m=10
            {"duration_bucket": 3, "delay_bucket": 4, "journey_count": 20, "sample_count": 100, "median_change": 10.0},
            # Negative delay case: duration_bucket=1, delay_bucket=0
            {"duration_bucket": 1, "delay_bucket": 0, "journey_count": 30, "sample_count": 200, "median_change": 4.0},
            # Huge count case: duration_bucket=2, delay_bucket=2 (delay=25, dur=90)
            {"duration_bucket": 2, "delay_bucket": 2, "journey_count": 10_000_000, "sample_count": 50_000_000, "median_change": -5.0},
        ],
        "L4": [
            {"train_type_normalized": "SHATABDI", "duration_bucket": 3, "delay_bucket": 4, "journey_count": 15, "sample_count": 60, "median_change": 12.0},
            {"train_type_normalized": "EXPRESS", "duration_bucket": 1, "delay_bucket": 0, "journey_count": 10, "sample_count": 50, "median_change": 6.0},
        ],
        "L3": [
            {"current_station_code": "NDLS", "destination_station_code": "CNB", "delay_bucket": 4, "journey_count": 10, "sample_count": 40, "median_change": 20.0},
            # Leading-zero train test shares L3
            {"current_station_code": "BCT", "destination_station_code": "ST", "delay_bucket": 0, "journey_count": 5, "sample_count": 15, "median_change": -3.0},
        ],
        "L2": [
            {"train_no": "12004", "current_station_code": "NDLS", "destination_station_code": "CNB", "journey_count": 25, "sample_count": 50, "median_change": 14.0},
            {"train_no": "01234", "current_station_code": "BCT", "destination_station_code": "ST", "journey_count": 8, "sample_count": 16, "median_change": -8.0},
        ],
        "L1": [
            {"train_no": "12004", "current_station_code": "NDLS", "destination_station_code": "CNB", "delay_bucket": 4, "journey_count": 6, "sample_count": 12, "median_change": 30.0},
            {"train_no": "01234", "current_station_code": "BCT", "destination_station_code": "ST", "delay_bucket": 0, "journey_count": 4, "sample_count": 8, "median_change": -12.0},
        ],
    }

    tables_a: dict[str, list[dict[str, Any]]] = {
        "L5": [
            # Worked case: fog_a=1 has nw=5, mw=40 -> adj = 10 + (5/15)*(40-10) = 20
            {"duration_bucket": 3, "delay_bucket": 4, "weather_bucket": 1, "journey_count": 5, "sample_count": 20, "median_change": 40.0},
            # Present zero vs null: fog_a=0 has nw=10, mw=10 (eligible, zero change!)
            {"duration_bucket": 3, "delay_bucket": 4, "weather_bucket": 0, "journey_count": 10, "sample_count": 40, "median_change": 10.0},
            # Negative delay bucket: fog_a=1 eligible, fog_a=0 nw=2 (ineligible)
            {"duration_bucket": 1, "delay_bucket": 0, "weather_bucket": 1, "journey_count": 3, "sample_count": 15, "median_change": 14.0},
            {"duration_bucket": 1, "delay_bucket": 0, "weather_bucket": 0, "journey_count": 2, "sample_count": 10, "median_change": -20.0},
            # Huge counts
            {"duration_bucket": 2, "delay_bucket": 2, "weather_bucket": 1, "journey_count": 5_000_000, "sample_count": 10_000_000, "median_change": 15.0},
        ],
        "L4": [
            # nw=2 -> ineligible (boundary check nw=2 vs nw=3)
            {"train_type_normalized": "SHATABDI", "duration_bucket": 3, "delay_bucket": 4, "weather_bucket": 1, "journey_count": 2, "sample_count": 10, "median_change": 100.0},
            # fog_a=0 -> nw=3 (eligible!)
            {"train_type_normalized": "SHATABDI", "duration_bucket": 3, "delay_bucket": 4, "weather_bucket": 0, "journey_count": 3, "sample_count": 12, "median_change": 2.0},
        ],
        "L3": [
            {"current_station_code": "NDLS", "destination_station_code": "CNB", "delay_bucket": 4, "weather_bucket": 1, "journey_count": 4, "sample_count": 10, "median_change": 50.0},
        ],
        "L2": [
            {"train_no": "12004", "current_station_code": "NDLS", "destination_station_code": "CNB", "weather_bucket": 1, "journey_count": 10, "sample_count": 20, "median_change": 34.0},
        ],
        "L1": [
            {"train_no": "12004", "current_station_code": "NDLS", "destination_station_code": "CNB", "delay_bucket": 4, "weather_bucket": 1, "journey_count": 3, "sample_count": 6, "median_change": 60.0},
        ],
    }

    tables_b: dict[str, list[dict[str, Any]]] = {
        "L5": [
            # Worked case nw=2 (should return H4!) for fog_b=2; nw=5 for fog_b=1
            {"duration_bucket": 3, "delay_bucket": 4, "weather_bucket": 2, "journey_count": 2, "sample_count": 8, "median_change": 90.0},
            {"duration_bucket": 3, "delay_bucket": 4, "weather_bucket": 1, "journey_count": 5, "sample_count": 15, "median_change": 40.0},
            {"duration_bucket": 3, "delay_bucket": 4, "weather_bucket": 0, "journey_count": 8, "sample_count": 25, "median_change": 5.0},
            # Negative delay bucket
            {"duration_bucket": 1, "delay_bucket": 0, "weather_bucket": 2, "journey_count": 5, "sample_count": 10, "median_change": -10.0},
        ],
        "L4": [
            {"train_type_normalized": "SHATABDI", "duration_bucket": 3, "delay_bucket": 4, "weather_bucket": 2, "journey_count": 5, "sample_count": 15, "median_change": 42.0},
        ],
        "L3": [
            {"current_station_code": "NDLS", "destination_station_code": "CNB", "delay_bucket": 4, "weather_bucket": 2, "journey_count": 6, "sample_count": 12, "median_change": 36.0},
        ],
        "L2": [
            {"train_no": "12004", "current_station_code": "NDLS", "destination_station_code": "CNB", "weather_bucket": 2, "journey_count": 4, "sample_count": 8, "median_change": 28.0},
        ],
        "L1": [
            {"train_no": "12004", "current_station_code": "NDLS", "destination_station_code": "CNB", "delay_bucket": 4, "weather_bucket": 2, "journey_count": 3, "sample_count": 5, "median_change": 55.0},
        ],
    }

    h4_dir = tmp_path / "h4"
    inputs_dir = tmp_path / "inputs"
    artifacts_dir = tmp_path / "artifacts"

    h4_sha = _write_h4_fixture(h4_dir, h4_tables, training_rows=100_000_000)

    sample_rows_p0 = [
        # 1. Worked single-level unit case (only L5 matches because route/train/type unseen)
        _make_feature_row(
            101,
            journey_id="J101",
            train_no="99999",
            train_type_normalized="UNSEEN_TYPE",
            current_station_code="AAA",
            destination_station_code="BBB",
            current_delay_min=60.0,
            scheduled_segment_duration_min=150.0,
            fog_a=1,
            fog_b=2,  # nw=2 at L5 -> ineligible, returns H4!
            route_weather_coverage=0.5,
        ),
        # 2. Multi-level mixed weather support on train 12004 (L5..L1 all ordinary present;
        #    H5-A: L5 elig, L4 nw=2 inelig, L3 elig, L2 elig, L1 elig -> mask_a = 1|4|8|16 = 29
        #    H5-B: L5 nw=2 inelig, L4..L1 elig -> mask_b = 2|4|8|16 = 30)
        _make_feature_row(
            102,
            journey_id="J102",
            train_no="12004",
            train_type_normalized="SHATABDI",
            current_station_code="NDLS",
            destination_station_code="CNB",
            current_delay_min=60.0,
            scheduled_segment_duration_min=150.0,
            fog_a=1,
            fog_b=2,
            route_weather_coverage=1.0,
        ),
        # 3. Present zero weather (eligible, zero change at L5!) vs null weather
        _make_feature_row(
            103,
            journey_id="J103",
            train_no="99999",
            train_type_normalized="UNSEEN_TYPE",
            current_station_code="AAA",
            destination_station_code="BBB",
            current_delay_min=60.0,
            scheduled_segment_duration_min=150.0,
            fog_a=0,  # L5 fog_a=0 has nw=10, mw=10 == m -> mask_a=1, h5_a == h4
            fog_b=None,
            route_weather_coverage=None,
        ),
        # 4. Absent ordinary support everywhere -> returns M0
        _make_feature_row(
            104,
            journey_id="J104",
            train_no="88888",
            train_type_normalized="NONE",
            current_station_code="XXX",
            destination_station_code="YYY",
            current_delay_min=17.5,
            scheduled_segment_duration_min=500.0,  # dur_bucket=5, delay_bucket=2 absent from L5
            fog_a=1,
            fog_b=1,
            route_weather_coverage=1.0,
        ),
    ]

    sample_rows_p1 = [
        # 5. Negative delay with leading-zero train_no "01234"
        _make_feature_row(
            201,
            journey_id="J201",
            train_no="01234",
            train_type_normalized="EXPRESS",
            current_station_code="BCT",
            destination_station_code="ST",
            current_delay_min=-10.0,
            scheduled_segment_duration_min=45.0,
            fog_a=1,
            fog_b=2,
            route_weather_coverage=0.75,
        ),
        # 6. Huge counts stability test
        _make_feature_row(
            202,
            journey_id="J202",
            train_no="77777",
            train_type_normalized="UNKNOWN",
            current_station_code="ZZZ",
            destination_station_code="WWW",
            current_delay_min=25.0,
            scheduled_segment_duration_min=90.0,
            fog_a=1,
            fog_b=None,
            route_weather_coverage=0.0,
        ),
        # 7. Missing weather on both (null fallback equals H4)
        _make_feature_row(
            203,
            journey_id="J203",
            train_no="12004",
            train_type_normalized="SHATABDI",
            current_station_code="NDLS",
            destination_station_code="CNB",
            current_delay_min=60.0,
            scheduled_segment_duration_min=150.0,
            fog_a=None,
            fog_b=None,
            route_weather_coverage=None,
        ),
        # 8. Present zero fog_a=0 with nw=2 at L5 (negative delay) -> ineligible!
        _make_feature_row(
            204,
            journey_id="J204",
            train_no="01234",
            train_type_normalized="EXPRESS",
            current_station_code="BCT",
            destination_station_code="ST",
            current_delay_min=-10.0,
            scheduled_segment_duration_min=45.0,
            fog_a=0,
            fog_b=0,  # unseen at L5(1,0) -> fallback
            route_weather_coverage=1.0,
        ),
    ]

    inputs_sha = _write_inputs_fixture(
        inputs_dir,
        {"part-000.parquet": sample_rows_p0, "part-001.parquet": sample_rows_p1},
        h4_sha=h4_sha,
    )
    artifacts_sha = _write_artifacts_fixture(
        artifacts_dir,
        h4_sha=h4_sha,
        inputs_sha=inputs_sha,
        tables_a=tables_a,
        tables_b=tables_b,
    )

    return {
        "h4_dir": h4_dir,
        "inputs_dir": inputs_dir,
        "artifacts_dir": artifacts_dir,
        "h4_sha": h4_sha,
        "inputs_sha": inputs_sha,
        "artifacts_sha": artifacts_sha,
        "rows_p0": sample_rows_p0,
        "rows_p1": sample_rows_p1,
        "h4_tables": h4_tables,
        "tables_a": tables_a,
        "tables_b": tables_b,
    }


class TestH5InferenceMathAndContracts(unittest.TestCase):
    """Comprehensive deterministic tests for H5-v1 inference math, invariance, and fail-closed checks."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="h5_inf_test_")
        self.tmp_path = Path(self._tmp.name)
        self.fx = _build_rich_fixture(self.tmp_path)
        self.predictor = H5Predictor.from_fixture(
            h4_dir=self.fx["h4_dir"],
            artifacts_dir=self.fx["artifacts_dir"],
            expected_data_id=FIXTURE_DATA_ID,
            expected_h4_manifest_sha256=self.fx["h4_sha"],
            expected_inputs_manifest_sha256=self.fx["inputs_sha"],
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_worked_single_level_unit_case_and_nw2_threshold(self) -> None:
        # d=60, n=20, m=10, nw=5, mw=40 -> adj=20, H4=66.6666667, H5-A=73.3333333
        # H5-B has nw=2 at L5 -> returns H4 with mask_b=0.
        row = self.fx["rows_p0"][0]
        res = self.predictor.predict_one(row)
        self.assertAlmostEqual(res["m0"], 60.0, places=12)
        self.assertAlmostEqual(res["h4"], 60.0 + (20.0 / 30.0) * 10.0, places=12)
        self.assertAlmostEqual(res["h5_a"], 60.0 + (20.0 / 30.0) * 20.0, places=12)
        self.assertAlmostEqual(res["h5_b"], res["h4"], places=12)
        self.assertEqual(res["mask_a"], 1)  # bit 0 = L5
        self.assertEqual(res["mask_b"], 0)  # nw=2 ineligible
        self.assertEqual(res["l1_support"], 0)

    def test_multi_level_mixed_support_exact_hand_calculation(self) -> None:
        # Row 102: train 12004, NDLS->CNB, SHATABDI, d=60 (bucket 4), dur=150 (bucket 3), fog_a=1, fog_b=2
        # Hand calculation across L5, L4, L3, L2, L1:
        def step(c: float, n: int, m: float, nw: int, mw: float) -> tuple[float, bool]:
            adj = m + (nw / (nw + 10.0)) * (mw - m) if nw >= 3 else m
            w = n / (n + 10.0)
            return w * adj + (1.0 - w) * c, nw >= 3

        # Ordinary (n, m): L5(20,10), L4(15,12), L3(10,20), L2(25,14), L1(6,30)
        # H5-A (nw, mw):   L5(5,40),  L4(2,100), L3(4,50),  L2(10,34), L1(3,60)
        # H5-B (nw, mw):   L5(2,90),  L4(5,42),  L3(6,36),  L2(4,28),  L1(3,55)
        levels_data = [
            (20, 10.0, 5, 40.0, 2, 90.0),
            (15, 12.0, 2, 100.0, 5, 42.0),
            (10, 20.0, 4, 50.0, 6, 36.0),
            (25, 14.0, 10, 34.0, 4, 28.0),
            (6, 30.0, 3, 60.0, 3, 55.0),
        ]
        c_h4 = c_a = c_b = 0.0
        exp_ma = exp_mb = 0
        for bit, (n, m, nwa, mwa, nwb, mwb) in enumerate(levels_data):
            c_h4, _ = step(c_h4, n, m, 0, 0.0)
            c_a, ea = step(c_a, n, m, nwa, mwa)
            c_b, eb = step(c_b, n, m, nwb, mwb)
            if ea:
                exp_ma |= 1 << bit
            if eb:
                exp_mb |= 1 << bit

        row = self.fx["rows_p0"][1]
        res = self.predictor.predict_one(row)
        self.assertEqual(exp_ma, 1 | 4 | 8 | 16)  # L5, L3, L2, L1 (L4 nw=2 skipped)
        self.assertEqual(exp_mb, 2 | 4 | 8 | 16)  # L4, L3, L2, L1 (L5 nw=2 skipped)
        self.assertEqual(res["mask_a"], exp_ma)
        self.assertEqual(res["mask_b"], exp_mb)
        self.assertEqual(res["l1_support"], 6)
        self.assertAlmostEqual(res["h4"], 60.0 + c_h4, places=12)
        self.assertAlmostEqual(res["h5_a"], 60.0 + c_a, places=12)
        self.assertAlmostEqual(res["h5_b"], 60.0 + c_b, places=12)

    def test_present_zero_vs_null_and_zero_change_mask(self) -> None:
        # Row 103: fog_a=0 is eligible at L5 with mw==m==10 -> mask_a=1 even though h5_a==h4!
        # fog_b=None -> mask_b=0, h5_b==h4.
        row = self.fx["rows_p0"][2]
        res = self.predictor.predict_one(row)
        self.assertEqual(res["mask_a"], 1)
        self.assertAlmostEqual(res["h5_a"], res["h4"], places=12)
        self.assertEqual(res["mask_b"], 0)
        self.assertAlmostEqual(res["h5_b"], res["h4"], places=12)

        # Row 103 with fog_b=0 (present zero weather, nw=8, mw=5 != m=10) changes h5_b while leaving h5_a untouched.
        row_b0 = dict(row, fog_b=0, route_weather_coverage=1.0)
        res_b0 = self.predictor.predict_one(row_b0)
        self.assertEqual(res_b0["mask_b"], 1)
        self.assertNotAlmostEqual(res_b0["h5_b"], res_b0["h4"], places=6)
        self.assertAlmostEqual(res_b0["h5_a"], res["h5_a"], places=12)

    def test_absent_ordinary_support_returns_m0(self) -> None:
        row = self.fx["rows_p0"][3]
        res = self.predictor.predict_one(row)
        self.assertAlmostEqual(res["m0"], 17.5, places=12)
        self.assertAlmostEqual(res["h4"], 17.5, places=12)
        self.assertAlmostEqual(res["h5_a"], 17.5, places=12)
        self.assertAlmostEqual(res["h5_b"], 17.5, places=12)
        self.assertEqual(res["mask_a"], 0)
        self.assertEqual(res["mask_b"], 0)
        self.assertEqual(res["l1_support"], 0)

    def test_missing_intermediate_ordinary_level_preserves_previous_correction(self) -> None:
        # Row with L5 ordinary present (dur=150, delay=60 -> L5 present), L4 absent (UNSEEN_TYPE),
        # L3 present (NDLS->CNB, delay_bucket=4), L2/L1 absent (train 99999).
        row = _make_feature_row(
            301,
            train_no="99999",
            train_type_normalized="UNSEEN_TYPE",
            current_station_code="NDLS",
            destination_station_code="CNB",
            current_delay_min=60.0,
            scheduled_segment_duration_min=150.0,
            fog_a=1,
            fog_b=None,
        )
        res_scalar = self.predictor.predict_one(row)
        df = pd.DataFrame([row])
        res_batch = self.predictor.predict_batch(df).iloc[0]

        # Expected: L5 (n=20, m=10, nw=5, mw=40 -> adj=20, w=20/30 -> c_a=40/3, c_h4=20/3)
        #           L4 skipped (c unchanged)
        #           L3 (n=10, m=20, nw=4, mw=50 -> adj=20 + 4/14*30 = 28.57142857, w=10/20=0.5)
        c_h4 = (20.0 / 30.0) * 10.0
        c_h4 = 0.5 * 20.0 + 0.5 * c_h4
        c_a = (20.0 / 30.0) * 20.0
        adj3 = 20.0 + (4.0 / 14.0) * (50.0 - 20.0)
        c_a = 0.5 * adj3 + 0.5 * c_a

        self.assertEqual(res_scalar["mask_a"], 1 | 4)  # L5 and L3 only
        self.assertAlmostEqual(res_scalar["h4"], 60.0 + c_h4, places=12)
        self.assertAlmostEqual(res_scalar["h5_a"], 60.0 + c_a, places=12)
        self.assertAlmostEqual(float(res_batch["h5_a"]), res_scalar["h5_a"], places=12)
        self.assertEqual(int(res_batch["mask_a"]), res_scalar["mask_a"])

    def test_negative_delay_huge_counts_and_unseen_weather_category(self) -> None:
        # Negative delay row 201 (d=-10, leading zero train_no "01234")
        r_neg = self.fx["rows_p1"][0]
        res_neg = self.predictor.predict_one(r_neg)
        self.assertEqual(res_neg["m0"], -10.0)
        self.assertEqual(res_neg["l1_support"], 4)
        self.assertEqual(res_neg["mask_a"], 1)  # L5 fog_a=1 nw=3 eligible
        self.assertEqual(res_neg["mask_b"], 1)  # L5 fog_b=2 nw=5 eligible

        # Huge counts row 202 (n=10_000_000, nw=5_000_000) -> finite and accurate
        r_huge = self.fx["rows_p1"][1]
        res_huge = self.predictor.predict_one(r_huge)
        self.assertTrue(math.isfinite(res_huge["h5_a"]))
        self.assertEqual(res_huge["mask_a"], 1)
        exp_adj = -5.0 + (5_000_000.0 / 5_000_010.0) * (15.0 - (-5.0))
        exp_c = (10_000_000.0 / 10_000_010.0) * exp_adj
        self.assertAlmostEqual(res_huge["h5_a"], 25.0 + exp_c, places=9)

        # Unseen weather category (e.g. fog_a=9) -> normal fallback to H4
        r_unseen_cat = dict(self.fx["rows_p0"][1], fog_a=9, fog_b=9)
        res_uc = self.predictor.predict_one(r_unseen_cat)
        self.assertEqual(res_uc["mask_a"], 0)
        self.assertEqual(res_uc["mask_b"], 0)
        self.assertAlmostEqual(res_uc["h5_a"], res_uc["h4"], places=12)
        self.assertAlmostEqual(res_uc["h5_b"], res_uc["h4"], places=12)

    def test_cross_variant_invariance(self) -> None:
        # H5-A must be strictly invariant to changing only route weather (fog_b / coverage).
        # H5-B must be strictly invariant to changing only destination fog (fog_a).
        base = self.fx["rows_p0"][1]
        variants_b = [
            dict(base, fog_b=None, route_weather_coverage=None),
            dict(base, fog_b=0, route_weather_coverage=0.25),
            dict(base, fog_b=1, route_weather_coverage=0.5),
            dict(base, fog_b=2, route_weather_coverage=1.0),
        ]
        df_b = pd.DataFrame([dict(r, sample_id=500 + i) for i, r in enumerate(variants_b)])
        out_b = self.predictor.predict_batch(df_b)
        self.assertTrue(np.allclose(out_b["h5_a"].to_numpy(), out_b["h5_a"].iloc[0], atol=0.0))
        self.assertTrue(np.all(out_b["mask_a"].to_numpy() == out_b["mask_a"].iloc[0]))
        self.assertGreater(len(np.unique(out_b["h5_b"].to_numpy())), 1)

        variants_a = [
            dict(base, fog_a=None),
            dict(base, fog_a=0),
            dict(base, fog_a=1),
        ]
        df_a = pd.DataFrame([dict(r, sample_id=600 + i) for i, r in enumerate(variants_a)])
        out_a = self.predictor.predict_batch(df_a)
        self.assertTrue(np.allclose(out_a["h5_b"].to_numpy(), out_a["h5_b"].iloc[0], atol=0.0))
        self.assertTrue(np.all(out_a["mask_b"].to_numpy() == out_a["mask_b"].iloc[0]))
        self.assertGreater(len(np.unique(out_a["h5_a"].to_numpy())), 1)

    def test_scalar_vs_vectorized_parity_and_chunked_order_preservation(self) -> None:
        all_rows = self.fx["rows_p0"] + self.fx["rows_p1"]
        # Reverse order to verify sample_id ordering is preserved (not sorted).
        reversed_rows = list(reversed(all_rows))
        df = pd.DataFrame(reversed_rows)
        vec_full = self.predictor.predict_batch(df, chunk_size=100)
        vec_chunked = self.predictor.predict_batch(df, chunk_size=3)

        self.assertEqual(list(vec_full.columns), list(PREDICTION_OUTPUT_COLUMNS))
        self.assertTrue(np.array_equal(vec_full["sample_id"].to_numpy(), df["sample_id"].to_numpy()))
        pd.testing.assert_frame_equal(vec_full, vec_chunked)

        for idx, row in enumerate(reversed_rows):
            sc = self.predictor.predict_one(row)
            vr = vec_full.iloc[idx]
            self.assertEqual(int(vr["sample_id"]), sc["sample_id"])
            for col in ("m0", "h4", "h5_a", "h5_b"):
                self.assertAlmostEqual(float(vr[col]), float(sc[col]), places=12)
            for col in ("mask_a", "mask_b", "l1_support"):
                self.assertEqual(int(vr[col]), int(sc[col]))

    def test_shuffled_partitions_produce_identical_per_sample_predictions(self) -> None:
        out_dir_1 = self.tmp_path / "preds_order_1"
        res1 = run_inference_stage(
            inputs_dir=self.fx["inputs_dir"],
            artifacts_dir=self.fx["artifacts_dir"],
            h4_dir=self.fx["h4_dir"],
            output_dir=out_dir_1,
            expected_data_id=FIXTURE_DATA_ID,
            expected_h4_manifest_sha256=self.fx["h4_sha"],
            require_production_expectations=False,
            chunk_size=2,
        )
        self.assertFalse(res1["reused"])
        self.assertTrue((out_dir_1 / "manifest.json").is_file())
        self.assertTrue((out_dir_1 / "inference_report.md").is_file())
        self.assertTrue((out_dir_1 / "diagnostics_summary.json").is_file())

        # Re-running against identical complete output reuses without overwriting.
        res1_again = run_inference_stage(
            inputs_dir=self.fx["inputs_dir"],
            artifacts_dir=self.fx["artifacts_dir"],
            h4_dir=self.fx["h4_dir"],
            output_dir=out_dir_1,
            expected_data_id=FIXTURE_DATA_ID,
            expected_h4_manifest_sha256=self.fx["h4_sha"],
            require_production_expectations=False,
        )
        self.assertTrue(res1_again["reused"])

        # Build shuffled partitions across 3 files and confirm exact per-sample_id equality.
        all_rows = self.fx["rows_p0"] + self.fx["rows_p1"]
        rng = np.random.default_rng(42)
        perm = rng.permutation(len(all_rows)).tolist()
        shuffled = [all_rows[i] for i in perm]

        shuf_inputs = self.tmp_path / "inputs_shuffled"
        shuf_artifacts = self.tmp_path / "artifacts_shuffled"
        shuf_inputs_sha = _write_inputs_fixture(
            shuf_inputs,
            {
                "part-000.parquet": shuffled[:3],
                "part-001.parquet": shuffled[3:5],
                "part-002.parquet": shuffled[5:],
            },
            h4_sha=self.fx["h4_sha"],
        )
        _write_artifacts_fixture(
            shuf_artifacts,
            h4_sha=self.fx["h4_sha"],
            inputs_sha=shuf_inputs_sha,
            tables_a=self.fx["tables_a"],
            tables_b=self.fx["tables_b"],
        )
        out_dir_2 = self.tmp_path / "preds_order_2"
        run_inference_stage(
            inputs_dir=shuf_inputs,
            artifacts_dir=shuf_artifacts,
            h4_dir=self.fx["h4_dir"],
            output_dir=out_dir_2,
            expected_data_id=FIXTURE_DATA_ID,
            expected_h4_manifest_sha256=self.fx["h4_sha"],
            require_production_expectations=False,
        )

        df1 = pd.concat(
            [pq.read_table(p).to_pandas() for p in sorted((out_dir_1 / "validation").glob("part-*.parquet"))],
            ignore_index=True,
        ).sort_values("sample_id").reset_index(drop=True)
        df2 = pd.concat(
            [pq.read_table(p).to_pandas() for p in sorted((out_dir_2 / "validation").glob("part-*.parquet"))],
            ignore_index=True,
        ).sort_values("sample_id").reset_index(drop=True)
        pd.testing.assert_frame_equal(df1, df2)

    def test_fail_closed_duplicated_weather_keys(self) -> None:
        bad_dir = self.tmp_path / "bad_dup_keys"
        dup_a = {k: list(v) for k, v in self.fx["tables_a"].items()}
        dup_a["L5"].append(dict(dup_a["L5"][0]))
        _write_artifacts_fixture(
            bad_dir,
            h4_sha=self.fx["h4_sha"],
            inputs_sha=self.fx["inputs_sha"],
            tables_a=dup_a,
            tables_b=self.fx["tables_b"],
        )
        with self.assertRaisesRegex(ValueError, "duplicate key"):
            H5Predictor.from_fixture(
                h4_dir=self.fx["h4_dir"],
                artifacts_dir=bad_dir,
                expected_data_id=FIXTURE_DATA_ID,
                expected_h4_manifest_sha256=self.fx["h4_sha"],
                expected_inputs_manifest_sha256=self.fx["inputs_sha"],
            )

    def test_fail_closed_weather_key_missing_ordinary_h4_group(self) -> None:
        bad_dir = self.tmp_path / "bad_orphan_weather"
        orphan_a = {k: list(v) for k, v in self.fx["tables_a"].items()}
        orphan_a["L5"].append(
            {
                "duration_bucket": 5,
                "delay_bucket": 6,
                "weather_bucket": 1,
                "journey_count": 5,
                "sample_count": 10,
                "median_change": 12.0,
            }
        )
        _write_artifacts_fixture(
            bad_dir,
            h4_sha=self.fx["h4_sha"],
            inputs_sha=self.fx["inputs_sha"],
            tables_a=orphan_a,
            tables_b=self.fx["tables_b"],
        )
        with self.assertRaisesRegex(ValueError, "absent from ordinary H4"):
            H5Predictor.from_fixture(
                h4_dir=self.fx["h4_dir"],
                artifacts_dir=bad_dir,
                expected_data_id=FIXTURE_DATA_ID,
                expected_h4_manifest_sha256=self.fx["h4_sha"],
                expected_inputs_manifest_sha256=self.fx["inputs_sha"],
            )

    def test_fail_closed_malformed_and_mismatched_hashes_and_ancestry(self) -> None:
        # 1. Tampered weather parquet file breaks SHA-256 verification.
        bad_hash_dir = self.tmp_path / "bad_hash_artifacts"
        _write_artifacts_fixture(
            bad_hash_dir,
            h4_sha=self.fx["h4_sha"],
            inputs_sha=self.fx["inputs_sha"],
            tables_a=self.fx["tables_a"],
            tables_b=self.fx["tables_b"],
        )
        mpath = bad_hash_dir / "manifest.json"
        m = json.loads(mpath.read_text(encoding="utf-8"))
        m["files"][0]["sha256"] = "0" * 64
        mpath.write_bytes(canonical_json_bytes(m))
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            H5Predictor.from_fixture(
                h4_dir=self.fx["h4_dir"],
                artifacts_dir=bad_hash_dir,
                expected_data_id=FIXTURE_DATA_ID,
                expected_h4_manifest_sha256=self.fx["h4_sha"],
                expected_inputs_manifest_sha256=self.fx["inputs_sha"],
            )

        # 2. Malformed hex hash in manifest rejected.
        m["files"][0]["sha256"] = "not-a-sha256"
        mpath.write_bytes(canonical_json_bytes(m))
        with self.assertRaisesRegex(ValueError, "64-char hex digest"):
            H5Predictor.from_fixture(
                h4_dir=self.fx["h4_dir"],
                artifacts_dir=bad_hash_dir,
                expected_data_id=FIXTURE_DATA_ID,
                expected_h4_manifest_sha256=self.fx["h4_sha"],
                expected_inputs_manifest_sha256=self.fx["inputs_sha"],
            )

        # 3. Upstream ancestry mismatch (artifacts trained on different inputs manifest SHA).
        with self.assertRaisesRegex(ValueError, "ancestry mismatch"):
            H5Predictor.from_fixture(
                h4_dir=self.fx["h4_dir"],
                artifacts_dir=self.fx["artifacts_dir"],
                expected_data_id=FIXTURE_DATA_ID,
                expected_h4_manifest_sha256=self.fx["h4_sha"],
                expected_inputs_manifest_sha256="f" * 64,
            )

        # 4. H4 manifest hash mismatch rejected.
        with self.assertRaisesRegex(ValueError, "H4 manifest SHA-256 mismatch"):
            H5Predictor.from_fixture(
                h4_dir=self.fx["h4_dir"],
                artifacts_dir=self.fx["artifacts_dir"],
                expected_data_id=FIXTURE_DATA_ID,
                expected_h4_manifest_sha256="e" * 64,
            )

    def test_fail_closed_duplicate_sample_ids_and_prohibited_columns(self) -> None:
        dup_df = pd.DataFrame([self.fx["rows_p0"][0], self.fx["rows_p0"][0]])
        with self.assertRaisesRegex(ValueError, "duplicate IDs"):
            self.predictor.predict_batch(dup_df)

        bad_col_df = pd.DataFrame([dict(self.fx["rows_p0"][0], target_delay_change_min=5.0)])
        with self.assertRaisesRegex(ValueError, "Prohibited columns"):
            self.predictor.predict_batch(bad_col_df)

        # Non-null fog_b with zero coverage must fail closed.
        bad_cov_row = dict(self.fx["rows_p0"][0], fog_b=1, route_weather_coverage=0.0)
        with self.assertRaisesRegex(ValueError, "Invalid H5-B input"):
            self.predictor.predict_one(bad_cov_row)


if __name__ == "__main__":
    unittest.main()
