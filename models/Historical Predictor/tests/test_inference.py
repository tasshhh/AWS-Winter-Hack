"""Unit and integration tests for Fog Mode Stage 3B historical inference (3B-v1)."""

from __future__ import annotations

import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from models.historical.inference.predict_validation import (
    format_config_slug,
    main as predict_validation_main,
    predict_validation_directory,
)
from models.historical.inference.predictor import (
    CONTRACT_VERSION,
    DELAY_EDGES,
    DURATION_EDGES,
    EXPECTED_TRAINING_ROWS,
    FEATURE_COLUMNS,
    HistoricalPredictor,
    KEYS,
    LEVELS,
    LOOKUP_OUTPUT_COLUMNS,
    PREDICTION_OUTPUT_COLUMNS,
    RELEASE_NAME,
    TRAINING_SPLIT,
    VARIANTS,
    compute_delay_bucket,
    compute_duration_bucket,
)

ABS_TOL = 1e-8

_ARROW_TYPES: dict[str, pa.DataType] = {
    "train_no": pa.string(),
    "train_type_normalized": pa.string(),
    "current_station_code": pa.string(),
    "destination_station_code": pa.string(),
    "delay_bucket": pa.int8(),
    "duration_bucket": pa.int8(),
    "sample_count": pa.int64(),
    "journey_count": pa.int64(),
    "median_change": pa.float64(),
    "mean_change": pa.float64(),
    "q25": pa.float64(),
    "q75": pa.float64(),
}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_stat_rows(
    level: str,
    rows: list[dict[str, Any]],
) -> pa.Table:
    cols = list(KEYS[level]) + [
        "sample_count",
        "journey_count",
        "median_change",
        "mean_change",
        "q25",
        "q75",
    ]
    schema = pa.schema([pa.field(c, _ARROW_TYPES[c]) for c in cols])
    data: dict[str, list[Any]] = {c: [] for c in cols}
    for row in rows:
        for c in cols:
            if c in row:
                data[c].append(row[c])
            elif c == "sample_count":
                data[c].append(row["journey_count"])
            elif c == "mean_change":
                data[c].append(row["median_change"])
            elif c == "q25":
                data[c].append(row["median_change"] - 2.0)
            elif c == "q75":
                data[c].append(row["median_change"] + 2.0)
            else:
                raise KeyError(f"Missing column {c} in row {row}")
    return pa.Table.from_pydict(data, schema=schema)


def _write_artifact_fixture(
    model_dir: Path,
    tables: dict[str, list[dict[str, Any]]],
    *,
    training_rows: int = 1000,
    manifest_overrides: dict[str, Any] | None = None,
) -> Path:
    model_dir.mkdir(parents=True, exist_ok=True)
    files_meta: dict[str, Any] = {}
    for level in LEVELS:
        arrow_table = _make_stat_rows(level, tables.get(level, []))
        file_path = model_dir / f"{level}.parquet"
        pq.write_table(arrow_table, file_path, compression="zstd")
        files_meta[level] = {
            "path": f"{level}.parquet",
            "rows": arrow_table.num_rows,
            "sha256": _sha256_file(file_path),
        }

    manifest: dict[str, Any] = {
        "contract_version": CONTRACT_VERSION,
        "release": RELEASE_NAME,
        "split": TRAINING_SPLIT,
        "training_rows": training_rows,
        "keys": {lvl: list(KEYS[lvl]) for lvl in LEVELS},
        "delay_edges": [int(x) for x in DELAY_EDGES],
        "duration_edges": [int(x) for x in DURATION_EDGES],
        "files": files_meta,
    }
    if manifest_overrides:
        manifest.update(manifest_overrides)

    manifest_path = model_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return model_dir


def _make_feature_row(
    sample_id: int,
    *,
    journey_id: int = 1000,
    trigger_id: int = 2000,
    destination_event_id: int = 3000,
    train_no: str | None = "12004",
    train_type_normalized: str | None = "SHATABDI",
    current_station_code: str | None = "GZB",
    destination_station_code: str | None = "CNB",
    current_delay_min: float = 60.0,
    scheduled_segment_duration_min: float = 240.0,
    current_zone: str | None = "NR",
    destination_zone: str | None = "NCR",
    delay_bucket: int | None = None,
    duration_bucket: int | None = None,
) -> dict[str, Any]:
    db = (
        int(compute_delay_bucket(current_delay_min))
        if delay_bucket is None
        else delay_bucket
    )
    ub = (
        int(compute_duration_bucket(scheduled_segment_duration_min))
        if duration_bucket is None
        else duration_bucket
    )
    return {
        "sample_id": sample_id,
        "journey_id": journey_id,
        "trigger_id": trigger_id,
        "destination_event_id": destination_event_id,
        "train_no": train_no,
        "train_type_normalized": train_type_normalized,
        "current_station_code": current_station_code,
        "destination_station_code": destination_station_code,
        "current_delay_min": float(current_delay_min),
        "scheduled_segment_duration_min": float(scheduled_segment_duration_min),
        "current_zone": current_zone,
        "destination_zone": destination_zone,
        "delay_bucket": db,
        "duration_bucket": ub,
    }


def _make_features_df(rows: list[dict[str, Any]]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(
            {
                "sample_id": pd.Series([], dtype="int64"),
                "journey_id": pd.Series([], dtype="int64"),
                "trigger_id": pd.Series([], dtype="int64"),
                "destination_event_id": pd.Series([], dtype="int64"),
                "train_no": pd.Series([], dtype="string"),
                "train_type_normalized": pd.Series([], dtype="string"),
                "current_station_code": pd.Series([], dtype="string"),
                "destination_station_code": pd.Series([], dtype="string"),
                "current_delay_min": pd.Series([], dtype="float64"),
                "scheduled_segment_duration_min": pd.Series([], dtype="float64"),
                "current_zone": pd.Series([], dtype="string"),
                "destination_zone": pd.Series([], dtype="string"),
                "delay_bucket": pd.Series([], dtype="int8"),
                "duration_bucket": pd.Series([], dtype="int8"),
            },
            columns=list(FEATURE_COLUMNS),
        )
    df = pd.DataFrame(rows, columns=list(FEATURE_COLUMNS))
    for col in ("sample_id", "journey_id", "trigger_id", "destination_event_id"):
        df[col] = df[col].astype("int64")
    for col in (
        "train_no",
        "train_type_normalized",
        "current_station_code",
        "destination_station_code",
        "current_zone",
        "destination_zone",
    ):
        df[col] = df[col].astype("string")
    df["current_delay_min"] = df["current_delay_min"].astype("float64")
    df["scheduled_segment_duration_min"] = df["scheduled_segment_duration_min"].astype("float64")
    df["delay_bucket"] = df["delay_bucket"].astype("int8")
    df["duration_bucket"] = df["duration_bucket"].astype("int8")
    return df


class TestBucketingBoundaries(unittest.TestCase):
    def test_exact_delay_and_duration_edges(self) -> None:
        # Delay edges [0,15,30,60,120,240] -> 0..6, early trains in 0, exactly 60 -> 4
        self.assertEqual(compute_delay_bucket(-10.0), 0)
        self.assertEqual(compute_delay_bucket(-0.001), 0)
        self.assertEqual(compute_delay_bucket(0.0), 1)
        self.assertEqual(compute_delay_bucket(14.999), 1)
        self.assertEqual(compute_delay_bucket(15.0), 2)
        self.assertEqual(compute_delay_bucket(30.0), 3)
        self.assertEqual(compute_delay_bucket(60.0), 4)
        self.assertEqual(compute_delay_bucket(120.0), 5)
        self.assertEqual(compute_delay_bucket(240.0), 6)

        # Duration edges [30,60,120,240,480] -> 0..5, exactly 60 -> 2
        self.assertEqual(compute_duration_bucket(0.0), 0)
        self.assertEqual(compute_duration_bucket(29.999), 0)
        self.assertEqual(compute_duration_bucket(30.0), 1)
        self.assertEqual(compute_duration_bucket(60.0), 2)
        self.assertEqual(compute_duration_bucket(120.0), 3)
        self.assertEqual(compute_duration_bucket(240.0), 4)
        self.assertEqual(compute_duration_bucket(480.0), 5)

        with self.assertRaises(ValueError):
            compute_duration_bucket(-1.0)
        with self.assertRaises(ValueError):
            compute_delay_bucket(float("nan"))


class TestSharedAcceptanceExample(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.model_dir = _write_artifact_fixture(
            Path(self.tmp.name) / "artifacts",
            {
                "L1": [
                    {
                        "train_no": "12004",
                        "current_station_code": "GZB",
                        "destination_station_code": "CNB",
                        "delay_bucket": 4,
                        "sample_count": 2,
                        "journey_count": 2,
                        "median_change": -35.0,
                    }
                ],
                "L2": [
                    {
                        "train_no": "12004",
                        "current_station_code": "GZB",
                        "destination_station_code": "CNB",
                        "sample_count": 5,
                        "journey_count": 5,
                        "median_change": -8.0,
                    }
                ],
                "L3": [
                    {
                        "current_station_code": "GZB",
                        "destination_station_code": "CNB",
                        "delay_bucket": 4,
                        "sample_count": 10,
                        "journey_count": 10,
                        "median_change": -12.0,
                    }
                ],
                "L4": [],
                "L5": [],
            },
        )
        self.model = HistoricalPredictor.from_fixture(self.model_dir)
        self.features = _make_features_df([_make_feature_row(101, current_delay_min=60.0)])

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_acceptance_all_five_variants(self) -> None:
        expected_delays = {
            "M0": 60.0,
            "H1": 52.0,
            "H2": 60.0,
            "H3": 52.0,
            "H4": 60.0 - 20.0 / 3.0,  # 53.3333333333...
        }
        lookups = self.model.lookup_batch(self.features)
        self.assertEqual(list(lookups.columns), list(LOOKUP_OUTPUT_COLUMNS))
        self.assertEqual(int(lookups.loc[0, "L1_journey_count"]), 2)
        self.assertAlmostEqual(float(lookups.loc[0, "L1_median_change"]), -35.0, delta=ABS_TOL)
        self.assertEqual(int(lookups.loc[0, "L2_journey_count"]), 5)
        self.assertEqual(int(lookups.loc[0, "L3_journey_count"]), 10)
        self.assertEqual(int(lookups.loc[0, "L4_journey_count"]), 0)
        self.assertTrue(math.isnan(float(lookups.loc[0, "L4_median_change"])))
        self.assertEqual(int(lookups.loc[0, "L5_journey_count"]), 0)
        self.assertTrue(math.isnan(float(lookups.loc[0, "L5_median_change"])))

        for variant, exp_delay in expected_delays.items():
            out_batch = self.model.predict_batch(
                self.features, variant=variant, min_support=3, k=10
            )
            out_lookup = self.model.predict_from_lookups(
                lookups, variant=variant, min_support=3, k=10
            )
            pd.testing.assert_frame_equal(out_batch, out_lookup)
            self.assertAlmostEqual(
                float(out_batch.loc[0, "predicted_delay_min"]),
                exp_delay,
                delta=ABS_TOL,
            )

    def test_acceptance_h4_exact_contract_fields(self) -> None:
        out = self.model.predict_batch(self.features, variant="H4", min_support=3, k=10)
        self.assertEqual(list(out.columns), list(PREDICTION_OUTPUT_COLUMNS))
        row = out.iloc[0]
        self.assertEqual(int(row["sample_id"]), 101)
        self.assertEqual(str(row["variant"]), "H4")
        self.assertEqual(int(row["min_support"]), 3)
        self.assertAlmostEqual(float(row["k"]), 10.0, delta=ABS_TOL)
        self.assertAlmostEqual(float(row["predicted_change_min"]), -20.0 / 3.0, delta=ABS_TOL)
        self.assertAlmostEqual(float(row["predicted_delay_min"]), 60.0 - 20.0 / 3.0, delta=ABS_TOL)
        self.assertEqual(str(row["selected_level"]), "L2")
        self.assertEqual(int(row["selected_journey_count"]), 5)
        self.assertEqual(str(row["levels_used"]), "L3,L2")
        self.assertFalse(bool(row["baseline_fallback"]))

        # Verify single-record parity
        one = self.model.predict_one(self.features.iloc[0], variant="H4", min_support=3, k=10)
        self.assertEqual(one["sample_id"], 101)
        self.assertEqual(one["variant"], "H4")
        self.assertEqual(one["min_support"], 3)
        self.assertEqual(one["k"], 10.0)
        self.assertAlmostEqual(one["predicted_change_min"], -20.0 / 3.0, delta=ABS_TOL)
        self.assertAlmostEqual(one["predicted_delay_min"], 60.0 - 20.0 / 3.0, delta=ABS_TOL)
        self.assertEqual(one["selected_level"], "L2")
        self.assertEqual(one["selected_journey_count"], 5)
        self.assertEqual(one["levels_used"], "L3,L2")
        self.assertFalse(one["baseline_fallback"])


class TestInferenceBehaviorsAndEdgeCases(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.model_dir = _write_artifact_fixture(
            Path(self.tmp.name) / "artifacts",
            {
                "L1": [
                    # Leading-zero train code, all-levels-supported case (db=4, ub=4)
                    {
                        "train_no": "01234",
                        "current_station_code": "GZB",
                        "destination_station_code": "CNB",
                        "delay_bucket": 4,
                        "sample_count": 12,
                        "journey_count": 4,
                        "median_change": -20.0,
                    },
                    # Exact threshold boundary test (n=3)
                    {
                        "train_no": "09999",
                        "current_station_code": "NDLS",
                        "destination_station_code": "CNB",
                        "delay_bucket": 2,
                        "sample_count": 3,
                        "journey_count": 3,
                        "median_change": 0.0,  # Supported zero correction!
                    },
                    # Reversed segment CNB -> GZB with positive accumulation (+14.5)
                    {
                        "train_no": "01234",
                        "current_station_code": "CNB",
                        "destination_station_code": "GZB",
                        "delay_bucket": 4,
                        "sample_count": 8,
                        "journey_count": 6,
                        "median_change": 14.5,
                    },
                ],
                "L2": [
                    {
                        "train_no": "01234",
                        "current_station_code": "GZB",
                        "destination_station_code": "CNB",
                        "sample_count": 20,
                        "journey_count": 10,
                        "median_change": -10.0,
                    },
                    {
                        "train_no": "01234",
                        "current_station_code": "CNB",
                        "destination_station_code": "GZB",
                        "sample_count": 15,
                        "journey_count": 10,
                        "median_change": 8.0,
                    },
                ],
                "L3": [
                    {
                        "current_station_code": "GZB",
                        "destination_station_code": "CNB",
                        "delay_bucket": 4,
                        "sample_count": 40,
                        "journey_count": 20,
                        "median_change": -6.0,
                    }
                ],
                "L4": [
                    {
                        "train_type_normalized": "EXP",
                        "duration_bucket": 4,
                        "delay_bucket": 4,
                        "sample_count": 80,
                        "journey_count": 30,
                        "median_change": -4.0,
                    }
                ],
                "L5": [
                    {
                        "duration_bucket": 4,
                        "delay_bucket": 4,
                        "sample_count": 200,
                        "journey_count": 50,
                        "median_change": -2.0,
                    },
                    # Only-L5 case for early arrival (delay_bucket=0, duration_bucket=1)
                    {
                        "duration_bucket": 1,
                        "delay_bucket": 0,
                        "sample_count": 30,
                        "journey_count": 10,
                        "median_change": 5.0,
                    },
                ],
            },
        )
        self.model = HistoricalPredictor.from_fixture(self.model_dir)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_all_levels_supported_and_k_limits(self) -> None:
        big_id = (1 << 53) + 17  # > 2^53 to prove int64 precision preservation
        features = _make_features_df(
            [
                _make_feature_row(
                    big_id,
                    train_no="01234",
                    train_type_normalized="EXP",
                    current_station_code="GZB",
                    destination_station_code="CNB",
                    current_delay_min=75.0,
                    scheduled_segment_duration_min=300.0,
                )
            ]
        )

        # Manual H4 calculation with k=10:
        # L5: n=50, m=-2 -> w=50/60 -> c = -100/60
        # L4: n=30, m=-4 -> w=30/40=0.75 -> c = 0.75*(-4) + 0.25*c
        # L3: n=20, m=-6 -> w=20/30 -> c = (2/3)*(-6) + (1/3)*c
        # L2: n=10, m=-10 -> w=10/20=0.5 -> c = 0.5*(-10) + 0.5*c
        # L1: n=4, m=-20 -> w=4/14 -> c = (4/14)*(-20) + (10/14)*c
        c = 0.0
        for n, m in [(50, -2.0), (30, -4.0), (20, -6.0), (10, -10.0), (4, -20.0)]:
            w = n / (n + 10.0)
            c = w * m + (1.0 - w) * c

        out = self.model.predict_batch(features, variant="H4", min_support=3, k=10)
        self.assertEqual(int(out.loc[0, "sample_id"]), big_id)
        self.assertEqual(str(out.loc[0, "levels_used"]), "L5,L4,L3,L2,L1")
        self.assertEqual(str(out.loc[0, "selected_level"]), "L1")
        self.assertEqual(int(out.loc[0, "selected_journey_count"]), 4)
        self.assertFalse(bool(out.loc[0, "baseline_fallback"]))
        self.assertAlmostEqual(float(out.loc[0, "predicted_change_min"]), c, delta=ABS_TOL)
        self.assertAlmostEqual(float(out.loc[0, "predicted_delay_min"]), 75.0 + c, delta=ABS_TOL)

        # Very large k -> approaches M0 (predicted_change_min -> 0, delay -> 75.0)
        out_large_k = self.model.predict_batch(features, variant="H4", min_support=3, k=1e12)
        self.assertAlmostEqual(float(out_large_k.loc[0, "predicted_change_min"]), 0.0, delta=1e-7)
        self.assertAlmostEqual(float(out_large_k.loc[0, "predicted_delay_min"]), 75.0, delta=1e-7)

        # Tiny positive k -> approaches most specific supported estimate (L1 = -20.0)
        out_tiny_k = self.model.predict_batch(features, variant="H4", min_support=3, k=1e-12)
        self.assertAlmostEqual(float(out_tiny_k.loc[0, "predicted_change_min"]), -20.0, delta=1e-7)
        self.assertAlmostEqual(float(out_tiny_k.loc[0, "predicted_delay_min"]), 55.0, delta=1e-7)

    def test_threshold_equality_below_threshold_and_supported_zero(self) -> None:
        features = _make_features_df(
            [
                _make_feature_row(
                    1,
                    train_no="09999",
                    train_type_normalized="OTHER",
                    current_station_code="NDLS",
                    destination_station_code="CNB",
                    current_delay_min=20.0,  # db=2
                    scheduled_segment_duration_min=90.0,  # ub=2
                )
            ]
        )
        # Exactly at threshold (n=3 == min_support=3), median_change == 0.0 must NOT be baseline_fallback
        for variant in ("H2", "H3", "H4"):
            out = self.model.predict_batch(features, variant=variant, min_support=3, k=10)
            self.assertEqual(str(out.loc[0, "selected_level"]), "L1")
            self.assertEqual(int(out.loc[0, "selected_journey_count"]), 3)
            self.assertEqual(str(out.loc[0, "levels_used"]), "L1")
            self.assertFalse(bool(out.loc[0, "baseline_fallback"]))
            self.assertAlmostEqual(float(out.loc[0, "predicted_change_min"]), 0.0, delta=ABS_TOL)
            self.assertAlmostEqual(float(out.loc[0, "predicted_delay_min"]), 20.0, delta=ABS_TOL)

        # Below threshold (n=3 < min_support=4) -> falls back to baseline
        for variant in ("H2", "H3", "H4"):
            out = self.model.predict_batch(features, variant=variant, min_support=4, k=10)
            self.assertEqual(str(out.loc[0, "selected_level"]), "baseline")
            self.assertEqual(int(out.loc[0, "selected_journey_count"]), 0)
            self.assertEqual(str(out.loc[0, "levels_used"]), "")
            self.assertTrue(bool(out.loc[0, "baseline_fallback"]))
            self.assertAlmostEqual(float(out.loc[0, "predicted_change_min"]), 0.0, delta=ABS_TOL)
            self.assertAlmostEqual(float(out.loc[0, "predicted_delay_min"]), 20.0, delta=ABS_TOL)

    def test_early_arrival_only_l5_no_support_and_reversed_direction(self) -> None:
        rows = [
            # Row 0: Early arrival (-12.5 min), only L5 supported (db=0, ub=1 -> n=10, m=+5.0)
            _make_feature_row(
                10,
                train_no="55555",
                train_type_normalized="UNKNOWN",
                current_station_code="AAA",
                destination_station_code="BBB",
                current_delay_min=-12.5,
                scheduled_segment_duration_min=45.0,
            ),
            # Row 1: No support at any level (db=6, ub=5)
            _make_feature_row(
                20,
                train_no="77777",
                train_type_normalized="UNKNOWN",
                current_station_code="XXX",
                destination_station_code="YYY",
                current_delay_min=300.0,
                scheduled_segment_duration_min=600.0,
            ),
            # Row 2: Reversed direction CNB -> GZB (positive accumulation +14.5 at L1, +8.0 at L2)
            _make_feature_row(
                30,
                train_no="01234",
                train_type_normalized="OTHER",
                current_station_code="CNB",
                destination_station_code="GZB",
                current_delay_min=60.0,
                scheduled_segment_duration_min=10.0,  # ub=0 -> no L4/L5 match
            ),
        ]
        features = _make_features_df(rows)

        # M0 must preserve exact signed delay including early arrivals
        m0 = self.model.predict_batch(features, variant="M0", min_support=3, k=10)
        self.assertAlmostEqual(float(m0.loc[0, "predicted_delay_min"]), -12.5, delta=ABS_TOL)
        self.assertAlmostEqual(float(m0.loc[1, "predicted_delay_min"]), 300.0, delta=ABS_TOL)
        self.assertTrue(bool(m0["baseline_fallback"].all()))
        self.assertTrue((m0["selected_level"] == "baseline").all())
        self.assertTrue((m0["levels_used"] == "").all())

        # H3: row 0 -> L5 (+5.0 => -7.5), row 1 -> baseline, row 2 -> L1 (+14.5 => 74.5)
        h3 = self.model.predict_batch(features, variant="H3", min_support=3, k=10)
        self.assertEqual(str(h3.loc[0, "selected_level"]), "L5")
        self.assertAlmostEqual(float(h3.loc[0, "predicted_delay_min"]), -7.5, delta=ABS_TOL)
        self.assertEqual(str(h3.loc[1, "selected_level"]), "baseline")
        self.assertTrue(bool(h3.loc[1, "baseline_fallback"]))
        self.assertEqual(str(h3.loc[2, "selected_level"]), "L1")
        self.assertAlmostEqual(float(h3.loc[2, "predicted_delay_min"]), 74.5, delta=ABS_TOL)

        # H4 on row 0: only L5 (n=10, m=5.0, k=10) -> c = 0.5*5.0 = 2.5 -> delay = -10.0
        h4 = self.model.predict_batch(features, variant="H4", min_support=3, k=10)
        self.assertEqual(str(h4.loc[0, "levels_used"]), "L5")
        self.assertAlmostEqual(float(h4.loc[0, "predicted_change_min"]), 2.5, delta=ABS_TOL)
        self.assertAlmostEqual(float(h4.loc[0, "predicted_delay_min"]), -10.0, delta=ABS_TOL)
        # H4 on row 2: L2 (n=10, m=8.0) -> c=4.0, then L1 (n=6, m=14.5) -> w=6/16=0.375 -> 0.375*14.5 + 0.625*4.0 = 7.9375
        self.assertEqual(str(h4.loc[2, "levels_used"]), "L2,L1")
        self.assertEqual(str(h4.loc[2, "selected_level"]), "L1")
        self.assertAlmostEqual(float(h4.loc[2, "predicted_change_min"]), 7.9375, delta=ABS_TOL)
        self.assertAlmostEqual(float(h4.loc[2, "predicted_delay_min"]), 67.9375, delta=ABS_TOL)

    def test_missing_categorical_keys_only_disable_affected_levels(self) -> None:
        rows = [
            # Missing train_no -> L1, L2 unavailable; L3, L4, L5 remain usable
            _make_feature_row(
                1,
                train_no=None,
                train_type_normalized="EXP",
                current_station_code="GZB",
                destination_station_code="CNB",
                current_delay_min=65.0,
                scheduled_segment_duration_min=300.0,
            ),
            # Missing station codes (whitespace-only/empty) and train_type -> only L5 remains usable
            _make_feature_row(
                2,
                train_no="01234",
                train_type_normalized="   ",
                current_station_code=None,
                destination_station_code="",
                current_delay_min=65.0,
                scheduled_segment_duration_min=300.0,
            ),
        ]
        features = _make_features_df(rows)
        lookups = self.model.lookup_batch(features)

        self.assertEqual(int(lookups.loc[0, "L1_journey_count"]), 0)
        self.assertEqual(int(lookups.loc[0, "L2_journey_count"]), 0)
        self.assertEqual(int(lookups.loc[0, "L3_journey_count"]), 20)
        self.assertEqual(int(lookups.loc[0, "L4_journey_count"]), 30)
        self.assertEqual(int(lookups.loc[0, "L5_journey_count"]), 50)

        self.assertEqual(int(lookups.loc[1, "L1_journey_count"]), 0)
        self.assertEqual(int(lookups.loc[1, "L2_journey_count"]), 0)
        self.assertEqual(int(lookups.loc[1, "L3_journey_count"]), 0)
        self.assertEqual(int(lookups.loc[1, "L4_journey_count"]), 0)
        self.assertEqual(int(lookups.loc[1, "L5_journey_count"]), 50)

        h4 = self.model.predict_from_lookups(lookups, variant="H4", min_support=3, k=10)
        self.assertEqual(str(h4.loc[0, "levels_used"]), "L5,L4,L3")
        self.assertEqual(str(h4.loc[0, "selected_level"]), "L3")
        self.assertEqual(str(h4.loc[1, "levels_used"]), "L5")
        self.assertEqual(str(h4.loc[1, "selected_level"]), "L5")

    def test_single_eight_predictor_request_and_batch_parity(self) -> None:
        raw_8 = {
            "train_no": "01234",
            "train_type_normalized": "EXP",
            "current_station_code": "GZB",
            "destination_station_code": "CNB",
            "current_delay_min": 75.0,
            "scheduled_segment_duration_min": 300.0,
            "current_zone": "NR",
            "destination_zone": "NCR",
        }
        full_df = _make_features_df(
            [_make_feature_row(999, **raw_8)]
        )
        for variant in VARIANTS:
            one = self.model.predict_one(raw_8, variant=variant, min_support=3, k=10)
            self.assertNotIn("sample_id", one)  # No temporary ID leaked
            batch = self.model.predict_batch(full_df, variant=variant, min_support=3, k=10)
            row = batch.iloc[0]
            self.assertEqual(one["variant"], str(row["variant"]))
            self.assertEqual(one["min_support"], int(row["min_support"]))
            self.assertAlmostEqual(one["k"], float(row["k"]), delta=ABS_TOL)
            self.assertAlmostEqual(
                one["predicted_change_min"], float(row["predicted_change_min"]), delta=ABS_TOL
            )
            self.assertAlmostEqual(
                one["predicted_delay_min"], float(row["predicted_delay_min"]), delta=ABS_TOL
            )
            self.assertEqual(one["selected_level"], str(row["selected_level"]))
            self.assertEqual(one["selected_journey_count"], int(row["selected_journey_count"]))
            self.assertEqual(one["levels_used"], str(row["levels_used"]))
            self.assertEqual(one["baseline_fallback"], bool(row["baseline_fallback"]))

    def test_repeated_calls_row_ordering_and_partition_sizes(self) -> None:
        base_rows = [
            _make_feature_row(
                500,
                train_no="01234",
                train_type_normalized="EXP",
                current_station_code="GZB",
                destination_station_code="CNB",
                current_delay_min=75.0,
                scheduled_segment_duration_min=300.0,
            ),
            _make_feature_row(
                100,
                train_no="09999",
                train_type_normalized="OTHER",
                current_station_code="NDLS",
                destination_station_code="CNB",
                current_delay_min=20.0,
                scheduled_segment_duration_min=90.0,
            ),
            _make_feature_row(
                900,
                train_no="01234",
                train_type_normalized="OTHER",
                current_station_code="CNB",
                destination_station_code="GZB",
                current_delay_min=60.0,
                scheduled_segment_duration_min=10.0,
            ),
            _make_feature_row(
                300,
                train_no=None,
                train_type_normalized="EXP",
                current_station_code="GZB",
                destination_station_code="CNB",
                current_delay_min=65.0,
                scheduled_segment_duration_min=300.0,
            ),
        ]
        df_full = _make_features_df(base_rows)
        # Non-monotonic index and reversed order test
        df_shuffled = df_full.iloc[[2, 0, 3, 1]].copy()
        df_shuffled.index = [10, 5, 99, 2]

        out_1 = self.model.predict_batch(df_full, variant="H4", min_support=3, k=10)
        out_2 = self.model.predict_batch(df_full, variant="H4", min_support=3, k=10)
        pd.testing.assert_frame_equal(out_1, out_2)

        out_shuf = self.model.predict_batch(df_shuffled, variant="H4", min_support=3, k=10)
        self.assertEqual(out_shuf["sample_id"].tolist(), [900, 500, 300, 100])
        pd.testing.assert_frame_equal(
            out_shuf.sort_values("sample_id").reset_index(drop=True),
            out_1.sort_values("sample_id").reset_index(drop=True),
        )

        # Split into partitions of size 1 and 3 and verify identical output
        p1 = self.model.predict_batch(df_full.iloc[:1], variant="H4", min_support=3, k=10)
        p2 = self.model.predict_batch(df_full.iloc[1:], variant="H4", min_support=3, k=10)
        combined = pd.concat([p1, p2], ignore_index=True)
        pd.testing.assert_frame_equal(combined, out_1)

    def test_empty_request_preserves_schema_and_dtypes(self) -> None:
        empty_features = _make_features_df([])
        lookups = self.model.lookup_batch(empty_features)
        self.assertEqual(len(lookups), 0)
        self.assertEqual(list(lookups.columns), list(LOOKUP_OUTPUT_COLUMNS))
        self.assertEqual(lookups["sample_id"].dtype, np.int64)
        self.assertEqual(lookups["current_delay_min"].dtype, np.float64)
        for level in LEVELS:
            self.assertEqual(lookups[f"{level}_journey_count"].dtype, np.int64)
            self.assertEqual(lookups[f"{level}_median_change"].dtype, np.float64)

        preds = self.model.predict_batch(empty_features, variant="H4", min_support=3, k=10)
        self.assertEqual(len(preds), 0)
        self.assertEqual(list(preds.columns), list(PREDICTION_OUTPUT_COLUMNS))
        self.assertEqual(preds["sample_id"].dtype, np.int64)
        self.assertEqual(preds["min_support"].dtype, np.int64)
        self.assertEqual(preds["k"].dtype, np.float64)
        self.assertEqual(preds["predicted_change_min"].dtype, np.float64)
        self.assertEqual(preds["predicted_delay_min"].dtype, np.float64)
        self.assertEqual(preds["selected_journey_count"].dtype, np.int64)
        self.assertEqual(preds["baseline_fallback"].dtype, np.bool_)

    def test_input_and_parameter_validation_errors(self) -> None:
        good = _make_features_df([_make_feature_row(1)])

        # Unknown variant
        with self.assertRaises(ValueError):
            self.model.predict_batch(good, variant="H5")
        # Boolean, nonpositive, fractional min_support
        for bad_ms in (True, False, 0, -1, 3.0, 3.5, "3"):
            with self.assertRaises(ValueError):
                self.model.predict_batch(good, variant="H4", min_support=bad_ms)  # type: ignore[arg-type]
        # Boolean, nonpositive, nonfinite k
        for bad_k in (True, 0, -5.0, float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                self.model.predict_batch(good, variant="H4", k=bad_k)  # type: ignore[arg-type]

        # Prohibited target column in features
        with_target = good.copy()
        with_target["target_arrival_delay_min"] = 50.0
        with self.assertRaises(ValueError):
            self.model.lookup_batch(with_target)

        # Duplicate sample_id
        dup = _make_features_df([_make_feature_row(1), _make_feature_row(1)])
        with self.assertRaises(ValueError):
            self.model.lookup_batch(dup)

        # Nonfinite current_delay_min
        nan_delay = _make_features_df([_make_feature_row(1, current_delay_min=60.0)])
        nan_delay.loc[0, "current_delay_min"] = float("nan")
        with self.assertRaises(ValueError):
            self.model.lookup_batch(nan_delay)

        # Negative scheduled duration
        neg_dur = _make_features_df([_make_feature_row(1, scheduled_segment_duration_min=60.0)])
        neg_dur.loc[0, "scheduled_segment_duration_min"] = -5.0
        with self.assertRaises(ValueError):
            self.model.lookup_batch(neg_dur)

        # Mismatched delay_bucket
        bad_bucket = _make_features_df(
            [_make_feature_row(1, current_delay_min=60.0, delay_bucket=3)]
        )
        with self.assertRaises(ValueError):
            self.model.lookup_batch(bad_bucket)

        # Mismatched duration_bucket
        bad_dur_bucket = _make_features_df(
            [_make_feature_row(1, scheduled_segment_duration_min=60.0, duration_bucket=1)]
        )
        with self.assertRaises(ValueError):
            self.model.lookup_batch(bad_dur_bucket)


class TestArtifactValidationAndCorruption(unittest.TestCase):
    def _base_tables(self) -> dict[str, list[dict[str, Any]]]:
        return {
            "L1": [
                {
                    "train_no": "12004",
                    "current_station_code": "GZB",
                    "destination_station_code": "CNB",
                    "delay_bucket": 4,
                    "sample_count": 5,
                    "journey_count": 3,
                    "median_change": -5.0,
                }
            ],
            "L2": [
                {
                    "train_no": "12004",
                    "current_station_code": "GZB",
                    "destination_station_code": "CNB",
                    "sample_count": 5,
                    "journey_count": 3,
                    "median_change": -5.0,
                }
            ],
            "L3": [
                {
                    "current_station_code": "GZB",
                    "destination_station_code": "CNB",
                    "delay_bucket": 4,
                    "sample_count": 5,
                    "journey_count": 3,
                    "median_change": -5.0,
                }
            ],
            "L4": [
                {
                    "train_type_normalized": "SHATABDI",
                    "duration_bucket": 4,
                    "delay_bucket": 4,
                    "sample_count": 5,
                    "journey_count": 3,
                    "median_change": -5.0,
                }
            ],
            "L5": [
                {
                    "duration_bucket": 4,
                    "delay_bucket": 4,
                    "sample_count": 5,
                    "journey_count": 3,
                    "median_change": -5.0,
                }
            ],
        }

    def test_production_row_count_enforced_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mdir = _write_artifact_fixture(Path(td) / "a", self._base_tables(), training_rows=100)
            with self.assertRaises(ValueError):
                HistoricalPredictor(mdir)
            # Succeeds with production row count
            mdir_prod = _write_artifact_fixture(
                Path(td) / "prod", self._base_tables(), training_rows=EXPECTED_TRAINING_ROWS
            )
            model = HistoricalPredictor(mdir_prod)
            self.assertEqual(len(model.model_identity), 64)

    def test_manifest_field_and_path_escapes_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Wrong contract_version
            d1 = _write_artifact_fixture(
                root / "v", self._base_tables(), manifest_overrides={"contract_version": "3B-v2"}
            )
            with self.assertRaises(ValueError):
                HistoricalPredictor.from_fixture(d1)

            # Wrong split
            d2 = _write_artifact_fixture(
                root / "s", self._base_tables(), manifest_overrides={"split": "validation"}
            )
            with self.assertRaises(ValueError):
                HistoricalPredictor.from_fixture(d2)

            # Wrong delay edges
            d3 = _write_artifact_fixture(
                root / "e", self._base_tables(), manifest_overrides={"delay_edges": [0, 15, 30, 60, 120, 300]}
            )
            with self.assertRaises(ValueError):
                HistoricalPredictor.from_fixture(d3)

            # Path traversal outside model_dir
            d4 = _write_artifact_fixture(root / "p", self._base_tables())
            escaped = root / "outside.parquet"
            escaped.write_bytes((d4 / "L1.parquet").read_bytes())
            m = json.loads((d4 / "manifest.json").read_text(encoding="utf-8"))
            m["files"]["L1"]["path"] = "../outside.parquet"
            (d4 / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
            with self.assertRaises(ValueError):
                HistoricalPredictor.from_fixture(d4)

    def test_sha256_corruption_and_missing_file_detected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = _write_artifact_fixture(Path(td) / "c", self._base_tables())
            # Tamper a byte in L3.parquet
            p = d / "L3.parquet"
            raw = bytearray(p.read_bytes())
            raw[-1] ^= 0xFF
            p.write_bytes(bytes(raw))
            with self.assertRaises(ValueError):
                HistoricalPredictor.from_fixture(d)

            # Delete L5.parquet
            d2 = _write_artifact_fixture(Path(td) / "missing", self._base_tables())
            (d2 / "L5.parquet").unlink()
            with self.assertRaises(FileNotFoundError):
                HistoricalPredictor.from_fixture(d2)

    def test_duplicate_keys_bad_counts_nonfinite_and_quartiles_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # Duplicate group key
            t_dup = self._base_tables()
            t_dup["L5"].append(dict(t_dup["L5"][0]))
            with self.assertRaises(ValueError):
                HistoricalPredictor.from_fixture(_write_artifact_fixture(root / "dup", t_dup))

            # journey_count > sample_count
            t_cnt = self._base_tables()
            t_cnt["L5"][0]["sample_count"] = 2
            t_cnt["L5"][0]["journey_count"] = 3
            with self.assertRaises(ValueError):
                HistoricalPredictor.from_fixture(_write_artifact_fixture(root / "cnt", t_cnt))

            # Non-finite median_change
            t_nan = self._base_tables()
            t_nan["L5"][0]["median_change"] = float("nan")
            with self.assertRaises(ValueError):
                HistoricalPredictor.from_fixture(_write_artifact_fixture(root / "nan", t_nan))

            # Inconsistent quartiles (q25 > median_change)
            t_q = self._base_tables()
            t_q["L5"][0]["q25"] = -1.0
            t_q["L5"][0]["median_change"] = -5.0
            t_q["L5"][0]["q75"] = 2.0
            with self.assertRaises(ValueError):
                HistoricalPredictor.from_fixture(_write_artifact_fixture(root / "q", t_q))


class TestPredictValidationCLI(unittest.TestCase):
    def test_config_slug_formatting(self) -> None:
        self.assertEqual(format_config_slug("H4", 3, 10), "H4_s3_k10")
        self.assertEqual(format_config_slug("H3", 5, 2.5), "H3_s5_k2p5")

    def test_partitioned_validation_cli_and_sidecar_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model_dir = _write_artifact_fixture(
                root / "artifacts",
                {
                    "L1": [
                        {
                            "train_no": "12004",
                            "current_station_code": "GZB",
                            "destination_station_code": "CNB",
                            "delay_bucket": 4,
                            "sample_count": 10,
                            "journey_count": 5,
                            "median_change": -15.0,
                        }
                    ],
                    "L2": [],
                    "L3": [],
                    "L4": [],
                    "L5": [],
                },
            )
            features_dir = root / "validation" / "features"
            features_dir.mkdir(parents=True)
            out_root = root / "outputs"

            part_a = _make_features_df([_make_feature_row(101), _make_feature_row(102, current_delay_min=10.0)])
            part_b = _make_features_df([_make_feature_row((1 << 53) + 5)])
            part_a.to_parquet(features_dir / "part_0001.parquet", index=False, compression="zstd")
            part_b.to_parquet(features_dir / "part_0002.parquet", index=False, compression="zstd")

            rc = predict_validation_main(
                [
                    "--variant",
                    "H4",
                    "--min-support",
                    "3",
                    "--k",
                    "10",
                    "--model-dir",
                    str(model_dir),
                    "--features-dir",
                    str(features_dir),
                    "--output-root",
                    str(out_root),
                    "--fixture-mode",
                ]
            )
            self.assertEqual(rc, 0)

            out_dir = out_root / "H4_s3_k10"
            self.assertTrue((out_dir / "part_0001.parquet").is_file())
            self.assertTrue((out_dir / "part_0002.parquet").is_file())
            manifest_path = out_dir / "manifest.json"
            self.assertTrue(manifest_path.is_file())

            sidecar = json.loads(manifest_path.read_text(encoding="utf-8"))
            expected_model_hash = _sha256_file(model_dir / "manifest.json")
            self.assertEqual(sidecar["model_manifest_sha256"], expected_model_hash)
            self.assertEqual(sidecar["total_rows"], 3)
            self.assertEqual(sidecar["unique_sample_ids"], 3)
            self.assertEqual([f["filename"] for f in sidecar["files"]], ["part_0001.parquet", "part_0002.parquet"])

            df_out_b = pq.read_table(out_dir / "part_0002.parquet").to_pandas()
            self.assertEqual(int(df_out_b.loc[0, "sample_id"]), (1 << 53) + 5)

            # Forbidden targets directory path must fail loudly
            bad_dir = root / "validation" / "targets"
            bad_dir.mkdir(parents=True)
            with self.assertRaises(ValueError):
                predict_validation_directory(
                    model_dir=model_dir,
                    features_dir=bad_dir,
                    output_root=out_root,
                    fixture_mode=True,
                )

            # Duplicate sample_id across partitions must fail loudly
            dup_features_dir = root / "validation_dup" / "features"
            dup_features_dir.mkdir(parents=True)
            part_a.to_parquet(dup_features_dir / "a.parquet", index=False, compression="zstd")
            part_a.to_parquet(dup_features_dir / "b.parquet", index=False, compression="zstd")
            with self.assertRaises(ValueError):
                predict_validation_directory(
                    model_dir=model_dir,
                    features_dir=dup_features_dir,
                    output_root=out_root,
                    fixture_mode=True,
                )


if __name__ == "__main__":
    unittest.main()
