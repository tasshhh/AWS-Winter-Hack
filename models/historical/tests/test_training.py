"""Unit and integration tests for Stage 3B historical lookup training."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from models.historical.training.contract import (
    CATEGORICAL_KEY_FIELDS,
    CONTRACT_VERSION,
    DELAY_EDGES,
    DURATION_EDGES,
    EXPECTED_RUN_MODE,
    EXPECTED_TRAINING_JOURNEYS,
    EXPECTED_TRAINING_PARTITIONS,
    EXPECTED_TRAINING_ROWS,
    FEATURE_SPEC,
    KEYS,
    LEVELS,
    PRODUCTION_ARTIFACTS_ROOT,
    RELEASE_NAME,
    TARGET_SPEC,
    TRAINING_SPLIT,
    bucket_scalar,
    sha256_file,
)
from models.historical.training.fit import fit, fit_fixture
from models.historical.training.validation import (
    TrainingValidationError,
    validate_lookup_table_file,
    validate_published_model_dir,
    validate_training_partitions,
)


def _arrow_type(logical: str) -> pa.DataType:
    return {
        "int64": pa.int64(),
        "int8": pa.int8(),
        "float64": pa.float64(),
        "string": pa.string(),
    }[logical]


def _make_row(
    sample_id: int,
    journey_id: int,
    *,
    train_no: str | None = "12004",
    train_type_normalized: str | None = "SHATABDI",
    current_station_code: str | None = "GZB",
    destination_station_code: str | None = "CNB",
    current_delay_min: float = 45.0,
    scheduled_segment_duration_min: float = 300.0,
    current_zone: str | None = "NR",
    destination_zone: str | None = "NCR",
    r: float = -10.0,
    target_arrival_delay_min: float | None = None,
    delay_bucket: int | None = None,
    duration_bucket: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if delay_bucket is None:
        delay_bucket = bucket_scalar(current_delay_min, DELAY_EDGES)
    if duration_bucket is None:
        duration_bucket = bucket_scalar(scheduled_segment_duration_min, DURATION_EDGES)
    if target_arrival_delay_min is None:
        target_arrival_delay_min = current_delay_min + r

    feat = {
        "sample_id": int(sample_id),
        "journey_id": int(journey_id),
        "trigger_id": int(sample_id * 10 + 1),
        "destination_event_id": int(sample_id * 10 + 2),
        "train_no": train_no,
        "train_type_normalized": train_type_normalized,
        "current_station_code": current_station_code,
        "destination_station_code": destination_station_code,
        "current_delay_min": float(current_delay_min),
        "scheduled_segment_duration_min": float(scheduled_segment_duration_min),
        "current_zone": current_zone,
        "destination_zone": destination_zone,
        "delay_bucket": int(delay_bucket),
        "duration_bucket": int(duration_bucket),
    }
    tgt = {
        "sample_id": int(sample_id),
        "target_arrival_delay_min": float(target_arrival_delay_min),
        "target_delay_change_min": float(r),
    }
    return feat, tgt


def _write_typed_parquet(
    rows: list[dict[str, Any]],
    spec: tuple[tuple[str, str], ...],
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = [
        pa.array([row[name] for row in rows], type=_arrow_type(logical))
        for name, logical in spec
    ]
    schema = pa.schema([pa.field(name, _arrow_type(logical)) for name, logical in spec])
    table = pa.Table.from_arrays(arrays, schema=schema)
    pq.write_table(table, path, compression="zstd")


def _write_partition(
    data_root: Path,
    split: str,
    filename: str,
    pairs: list[tuple[dict[str, Any], dict[str, Any]]],
    *,
    reverse_targets: bool = False,
) -> tuple[Path, Path]:
    feats = [f for f, _ in pairs]
    tgts = [t for _, t in pairs]
    if reverse_targets:
        tgts = list(reversed(tgts))
    f_path = data_root / split / "features" / filename
    t_path = data_root / split / "targets" / filename
    _write_typed_parquet(feats, FEATURE_SPEC, f_path)
    _write_typed_parquet(tgts, TARGET_SPEC, t_path)
    return f_path, t_path


def _reference_level_table(
    joined_df: pd.DataFrame,
    level: str,
) -> pd.DataFrame:
    """Independent in-memory NumPy/pandas reference matching exact linear quantile_cont."""
    keys = list(KEYS[level])
    mask = pd.Series(True, index=joined_df.index)
    for col in keys:
        mask &= joined_df[col].notna()
        if col in CATEGORICAL_KEY_FIELDS:
            mask &= joined_df[col].astype(str).str.strip().str.len() > 0

    valid = joined_df.loc[mask].copy()
    records: list[dict[str, Any]] = []
    for key_vals, grp in valid.groupby(keys, sort=True, dropna=False):
        if not isinstance(key_vals, tuple):
            key_vals = (key_vals,)
        r_vals = grp["target_delay_change_min"].to_numpy(dtype=np.float64)
        rec = {col: val for col, val in zip(keys, key_vals)}
        rec["sample_count"] = int(len(grp))
        rec["journey_count"] = int(grp["journey_id"].nunique())
        rec["median_change"] = float(np.quantile(r_vals, 0.50, method="linear"))
        rec["mean_change"] = float(np.mean(r_vals))
        rec["q25"] = float(np.quantile(r_vals, 0.25, method="linear"))
        rec["q75"] = float(np.quantile(r_vals, 0.75, method="linear"))
        records.append(rec)

    out_cols = keys + ["sample_count", "journey_count", "median_change", "mean_change", "q25", "q75"]
    if not records:
        return pd.DataFrame(columns=out_cols)
    ref = pd.DataFrame(records, columns=out_cols)
    return ref.sort_values(by=keys, kind="mergesort").reset_index(drop=True)


def _build_rich_two_file_fixture(data_root: Path) -> pd.DataFrame:
    """Build the comprehensive 2-file fixture for pooled medians and support counts."""
    # Partition B (intentionally named to test partition shuffling & cross-file joins)
    part_b = [
        # Three rows for L1=(12004, GZB, CNB, 3) across distinct journeys: r = -20, -10, +6
        _make_row(101, 1001, train_no="12004", current_station_code="GZB", destination_station_code="CNB",
                  current_delay_min=45.0, scheduled_segment_duration_min=300.0, r=-20.0),
        _make_row(102, 1002, train_no="12004", current_station_code="GZB", destination_station_code="CNB",
                  current_delay_min=45.0, scheduled_segment_duration_min=300.0, r=-10.0),
        # Second segment from existing journey 1001 in matching L5=(duration_bucket=4, delay_bucket=3)
        # so sample_count and journey_count diverge in L4 and L5.
        _make_row(104, 1001, train_no="12004", current_station_code="ALD", destination_station_code="MGS",
                  current_delay_min=50.0, scheduled_segment_duration_min=310.0, r=-4.0),
        # Reverse directional segment CNB -> GZB (must remain separate from GZB -> CNB)
        _make_row(105, 2001, train_no="12004", current_station_code="CNB", destination_station_code="GZB",
                  current_delay_min=45.0, scheduled_segment_duration_min=300.0, r=12.0),
        # Leading-zero train_no string preservation + exact boundary 60.0 -> delay=4, duration=2
        _make_row(106, 3001, train_no="04011", train_type_normalized="SPECIAL",
                  current_station_code="NDLS", destination_station_code="GZB",
                  current_delay_min=60.0, scheduled_segment_duration_min=60.0, r=-5.0),
        # Identical residuals in an even-sized group (size 2)
        _make_row(107, 4001, train_no="12302", train_type_normalized="RAJDHANI",
                  current_station_code="NDLS", destination_station_code="CNB",
                  current_delay_min=-5.0, scheduled_segment_duration_min=240.0, r=3.5),
        # Missing train_type_normalized: excluded from L4, kept in L1, L2, L3, L5
        _make_row(108, 5001, train_no="12302", train_type_normalized=None,
                  current_station_code="NDLS", destination_station_code="CNB",
                  current_delay_min=-5.0, scheduled_segment_duration_min=240.0, r=3.5),
    ]

    # Partition A: includes 3rd row of the worked L1 group + repeated journey_id across files + missing keys
    part_a = [
        _make_row(103, 1003, train_no="12004", current_station_code="GZB", destination_station_code="CNB",
                  current_delay_min=45.0, scheduled_segment_duration_min=300.0, r=6.0),
        # Repeated journey_id=1001 across files in same L5=(4, 3) and L4=(SHATABDI, 4, 3)
        _make_row(109, 1001, train_no="12004", current_station_code="CNB", destination_station_code="LKO",
                  current_delay_min=40.0, scheduled_segment_duration_min=260.0, r=-2.0),
        # Different train & different delay bucket (singleton group)
        _make_row(110, 6001, train_no="12951", train_type_normalized="RAJDHANI",
                  current_station_code="BCT", destination_station_code="NDLS",
                  current_delay_min=130.0, scheduled_segment_duration_min=500.0, r=-18.25),
        # Even-sized group (4 rows) for exact linear interpolation verification
        _make_row(111, 7001, train_no="12002", train_type_normalized="SHATABDI",
                  current_station_code="NDLS", destination_station_code="AGC",
                  current_delay_min=20.0, scheduled_segment_duration_min=120.0, r=-10.0),
        _make_row(112, 7002, train_no="12002", train_type_normalized="SHATABDI",
                  current_station_code="NDLS", destination_station_code="AGC",
                  current_delay_min=22.0, scheduled_segment_duration_min=120.0, r=-2.0),
        _make_row(113, 7003, train_no="12002", train_type_normalized="SHATABDI",
                  current_station_code="NDLS", destination_station_code="AGC",
                  current_delay_min=25.0, scheduled_segment_duration_min=120.0, r=4.0),
        _make_row(114, 7004, train_no="12002", train_type_normalized="SHATABDI",
                  current_delay_min=29.0, scheduled_segment_duration_min=120.0, r=12.0),
        # Missing train_no: excluded from L1 & L2, kept in L3, L4, L5
        _make_row(115, 8001, train_no=None, train_type_normalized="MAIL_EXP",
                  current_station_code="GZB", destination_station_code="CNB",
                  current_delay_min=45.0, scheduled_segment_duration_min=300.0, r=0.0),
        # Missing destination_station_code (empty string): excluded from L1, L2, L3, kept in L4, L5
        _make_row(116, 8002, train_no="15011", train_type_normalized="MAIL_EXP",
                  current_station_code="GZB", destination_station_code="",
                  current_delay_min=45.0, scheduled_segment_duration_min=300.0, r=-7.0),
    ]

    _write_partition(data_root, TRAINING_SPLIT, "part_b.parquet", part_b, reverse_targets=True)
    _write_partition(data_root, TRAINING_SPLIT, "part_a.parquet", part_a, reverse_targets=True)

    all_rows = part_b + part_a
    feat_df = pd.DataFrame([f for f, _ in all_rows])
    tgt_df = pd.DataFrame([t for _, t in all_rows])
    return feat_df.merge(tgt_df, on="sample_id", how="inner")


class TestHistoricalLookupTraining(unittest.TestCase):
    def test_rich_two_file_fixture_matches_worked_example_and_reference(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_root = root / "data"
            out_dir = root / "artifacts" / "v1"
            scratch = root / "scratch"

            joined_df = _build_rich_two_file_fixture(data_root)
            result = fit_fixture(data_root, out_dir, scratch_dir=scratch, memory_limit="512MB", threads=2)

            self.assertFalse(result.reused_existing)
            self.assertEqual(result.training_rows, len(joined_df))
            self.assertEqual(result.partition_count, 2)
            self.assertEqual(result.model_identity, sha256_file(out_dir / "manifest.json"))

            # Verify worked L1 row: (12004, GZB, CNB, 3) -> n=3, j=3, med=-10, mean=-8, q25=-15, q75=-2
            l1 = pd.read_parquet(out_dir / "L1.parquet")
            worked = l1[
                (l1["train_no"] == "12004")
                & (l1["current_station_code"] == "GZB")
                & (l1["destination_station_code"] == "CNB")
                & (l1["delay_bucket"] == 3)
            ]
            self.assertEqual(len(worked), 1)
            row = worked.iloc[0]
            self.assertEqual(int(row["sample_count"]), 3)
            self.assertEqual(int(row["journey_count"]), 3)
            self.assertAlmostEqual(float(row["median_change"]), -10.0, places=12)
            self.assertAlmostEqual(float(row["mean_change"]), -8.0, places=12)
            self.assertAlmostEqual(float(row["q25"]), -15.0, places=12)
            self.assertAlmostEqual(float(row["q75"]), -2.0, places=12)

            # Verify reverse segment CNB -> GZB is kept separate from GZB -> CNB
            rev = l1[
                (l1["train_no"] == "12004")
                & (l1["current_station_code"] == "CNB")
                & (l1["destination_station_code"] == "GZB")
            ]
            self.assertEqual(len(rev), 1)
            self.assertAlmostEqual(float(rev.iloc[0]["median_change"]), 12.0, places=12)

            # Verify leading-zero train_no string preserved and exact boundary 60 -> delay=4, duration=2
            leading = l1[l1["train_no"] == "04011"]
            self.assertEqual(len(leading), 1)
            self.assertEqual(int(leading.iloc[0]["delay_bucket"]), 4)

            # Verify L5 sample_count > journey_count divergence from journey 1001 across segments/files
            l5 = pd.read_parquet(out_dir / "L5.parquet")
            l5_bucket = l5[(l5["duration_bucket"] == 4) & (l5["delay_bucket"] == 3)]
            self.assertEqual(len(l5_bucket), 1)
            self.assertEqual(int(l5_bucket.iloc[0]["sample_count"]), 8)
            self.assertEqual(int(l5_bucket.iloc[0]["journey_count"]), 6)
            self.assertGreater(int(l5_bucket.iloc[0]["sample_count"]), int(l5_bucket.iloc[0]["journey_count"]))

            # Independent reference comparison for all 5 levels + read-back schema/invariant checks
            for level in LEVELS:
                expected_usable = result.null_key_exclusions[level]["usable_rows"]
                validate_lookup_table_file(out_dir / f"{level}.parquet", level, expected_usable_rows=expected_usable)

                actual = pd.read_parquet(out_dir / f"{level}.parquet")
                expected = _reference_level_table(joined_df, level)
                self.assertEqual(list(actual.columns), list(expected.columns))
                self.assertEqual(len(actual), len(expected), f"Row mismatch at {level}")
                self.assertEqual(actual["sample_count"].dtype, np.int64)
                self.assertEqual(actual["journey_count"].dtype, np.int64)

                for col in KEYS[level]:
                    self.assertEqual(actual[col].tolist(), expected[col].tolist(), f"Key mismatch at {level}.{col}")
                for col in ("sample_count", "journey_count"):
                    np.testing.assert_array_equal(actual[col].to_numpy(), expected[col].to_numpy())
                for col in ("median_change", "mean_change", "q25", "q75"):
                    np.testing.assert_allclose(actual[col].to_numpy(), expected[col].to_numpy(), rtol=0.0, atol=1e-12)

            # Verify missing-key exclusions by level:
            # sample 115 (train_no=None) excluded from L1,L2;
            # sample 116 (destination_station_code="") excluded from L1,L2,L3;
            # sample 108 (train_type_normalized=None) excluded from L4;
            # L5 retains all 16 rows.
            self.assertEqual(result.null_key_exclusions["L1"]["excluded_rows"], 2)
            self.assertEqual(result.null_key_exclusions["L2"]["excluded_rows"], 2)
            self.assertEqual(result.null_key_exclusions["L3"]["excluded_rows"], 1)
            self.assertEqual(result.null_key_exclusions["L4"]["excluded_rows"], 1)
            self.assertEqual(result.null_key_exclusions["L5"]["excluded_rows"], 0)

            manifest = validate_published_model_dir(out_dir)
            self.assertEqual(manifest["contract_version"], CONTRACT_VERSION)
            self.assertEqual(manifest["release"], RELEASE_NAME)
            self.assertEqual(manifest["split"], TRAINING_SPLIT)
            self.assertEqual(manifest["delay_edges"], list(DELAY_EDGES))
            self.assertEqual(manifest["duration_edges"], list(DURATION_EDGES))
            self.assertEqual(set(manifest["files"].keys()), set(LEVELS))

    def test_global_pooled_median_across_partitions(self) -> None:
        """[1,2,3] in file 1 and [100,101,102,103,104] in file 2 must give global median 100.5."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_root = root / "data"
            out_dir = root / "artifacts" / "v1"

            p1 = [_make_row(i, 10 + i, r=float(v)) for i, v in enumerate([1, 2, 3], start=1)]
            p2 = [_make_row(100 + i, 200 + i, r=float(v)) for i, v in enumerate([100, 101, 102, 103, 104], start=1)]
            _write_partition(data_root, TRAINING_SPLIT, "dec_part1.parquet", p1)
            _write_partition(data_root, TRAINING_SPLIT, "dec_part2.parquet", p2)

            fit_fixture(data_root, out_dir)
            l1 = pd.read_parquet(out_dir / "L1.parquet")
            self.assertEqual(len(l1), 1)
            self.assertAlmostEqual(float(l1.iloc[0]["median_change"]), 100.5, places=12)
            self.assertEqual(int(l1.iloc[0]["sample_count"]), 8)
            self.assertEqual(int(l1.iloc[0]["journey_count"]), 8)

    def test_validation_data_cannot_affect_fit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_root = root / "data"
            out_a = root / "artifacts_a"
            out_b = root / "artifacts_b"

            _build_rich_two_file_fixture(data_root)
            res_a = fit_fixture(data_root, out_a)

            # Add large dummy validation data with extreme values (must never be read)
            val_rows = [
                _make_row(9001, 90001, r=9999.0),
                _make_row(9002, 90002, r=-9999.0),
            ]
            _write_partition(data_root, "validation", "val_dummy.parquet", val_rows)
            # Even corrupt test/quarantine files must never be touched
            (data_root / "test" / "features").mkdir(parents=True, exist_ok=True)
            (data_root / "test" / "features" / "corrupt.parquet").write_bytes(b"NOT_PARQUET")
            (data_root / "boundary_quarantine").mkdir(parents=True, exist_ok=True)
            (data_root / "boundary_quarantine" / "bad.parquet").write_bytes(b"NOT_PARQUET")

            res_b = fit_fixture(data_root, out_b)
            self.assertEqual(res_a.model_identity, res_b.model_identity)
            for level in LEVELS:
                self.assertEqual(
                    sha256_file(out_a / f"{level}.parquet"),
                    sha256_file(out_b / f"{level}.parquet"),
                )

    def test_reuse_identical_artifact_and_refuse_conflicting_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_a = root / "data_a"
            data_b = root / "data_b"
            out_dir = root / "artifacts" / "v1"

            _build_rich_two_file_fixture(data_a)
            first = fit_fixture(data_a, out_dir)
            self.assertFalse(first.reused_existing)

            second = fit_fixture(data_a, out_dir)
            self.assertTrue(second.reused_existing)
            self.assertEqual(first.model_identity, second.model_identity)

            # Conflicting dataset targeting the same output_dir must be refused
            _write_partition(data_b, TRAINING_SPLIT, "only.parquet", [_make_row(1, 1, r=2.0)])
            with self.assertRaises(FileExistsError):
                fit_fixture(data_b, out_dir)

    def test_training_manifest_verification_pass_and_fail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_root = root / "data"
            out_dir = root / "artifacts" / "v1"

            rows = [_make_row(1, 10, r=-3.0), _make_row(2, 11, r=5.0)]
            f_path, t_path = _write_partition(data_root, TRAINING_SPLIT, "p1.parquet", rows)

            good_manifest = {
                "contract_version": CONTRACT_VERSION,
                "release": RELEASE_NAME,
                "split": TRAINING_SPLIT,
                "training_rows": 2,
                "delay_edges": list(DELAY_EDGES),
                "duration_edges": list(DURATION_EDGES),
                "partitions": [
                    {
                        "filename": "p1.parquet",
                        "rows": 2,
                        "features_sha256": sha256_file(f_path),
                        "targets_sha256": sha256_file(t_path),
                    }
                ],
            }
            manifest_file = data_root / TRAINING_SPLIT / "manifest.json"
            manifest_file.write_text(json.dumps(good_manifest), encoding="utf-8")

            res = fit_fixture(data_root, out_dir)
            self.assertTrue(res.manifest["training_manifest_verified"])

            # Corrupt manifest row count and expect loud failure
            bad_manifest = dict(good_manifest)
            bad_manifest["training_rows"] = 999
            manifest_file.write_text(json.dumps(bad_manifest), encoding="utf-8")
            with self.assertRaises(TrainingValidationError):
                fit_fixture(data_root, root / "artifacts" / "v2")

            # Sibling reports/dataset_manifest.json format (release layout)
            manifest_file.unlink()
            reports_dir = root / "reports"
            reports_dir.mkdir(parents=True, exist_ok=True)
            sibling_manifest = {
                "contract_version": CONTRACT_VERSION,
                "release": RELEASE_NAME,
                "bucket_config": {
                    "buckets": {
                        "delay_bucket": {"edges": list(DELAY_EDGES)},
                        "duration_bucket": {"edges": list(DURATION_EDGES)},
                    }
                },
                "splits": {
                    "train": {
                        "rows": 2,
                        "partitions": [
                            {
                                "filename": "p1.parquet",
                                "rows": 2,
                                "features_sha256": sha256_file(f_path),
                                "targets_sha256": sha256_file(t_path),
                            }
                        ],
                    }
                },
            }
            sibling_file = reports_dir / "dataset_manifest.json"
            sibling_file.write_text(json.dumps(sibling_manifest), encoding="utf-8")
            res_sibling = fit_fixture(data_root, root / "artifacts" / "v3")
            self.assertTrue(res_sibling.manifest["training_manifest_verified"])

            sibling_manifest["bucket_config"]["buckets"]["delay_bucket"]["edges"] = [0, 10, 30, 60, 120, 240]
            sibling_file.write_text(json.dumps(sibling_manifest), encoding="utf-8")
            with self.assertRaises(TrainingValidationError):
                fit_fixture(data_root, root / "artifacts" / "v4")

    def test_negative_duplicate_sample_ids_across_files(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_root = root / "data"
            _write_partition(data_root, TRAINING_SPLIT, "p1.parquet", [_make_row(42, 1, r=1.0)])
            _write_partition(data_root, TRAINING_SPLIT, "p2.parquet", [_make_row(42, 2, r=2.0)])
            with self.assertRaises(TrainingValidationError):
                fit_fixture(data_root, root / "out")

    def test_negative_orphan_labels_and_mismatched_filenames(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_root = root / "data"
            f1, t1 = _make_row(1, 10, r=1.0)
            _, t2 = _make_row(2, 11, r=2.0)
            _write_typed_parquet([f1], FEATURE_SPEC, data_root / TRAINING_SPLIT / "features" / "p1.parquet")
            _write_typed_parquet([t1, t2], TARGET_SPEC, data_root / TRAINING_SPLIT / "targets" / "p1.parquet")
            with self.assertRaises(TrainingValidationError):
                fit_fixture(data_root, root / "out")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_root = root / "data"
            f1, t1 = _make_row(1, 10, r=1.0)
            _write_typed_parquet([f1], FEATURE_SPEC, data_root / TRAINING_SPLIT / "features" / "a.parquet")
            _write_typed_parquet([t1], TARGET_SPEC, data_root / TRAINING_SPLIT / "targets" / "b.parquet")
            with self.assertRaises(TrainingValidationError):
                fit_fixture(data_root, root / "out")

    def test_negative_inconsistent_residual(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_root = root / "data"
            # d=45, y=35 -> true r=-10, but store r=-9.999
            bad = _make_row(1, 10, current_delay_min=45.0, target_arrival_delay_min=35.0, r=-9.999)
            _write_partition(data_root, TRAINING_SPLIT, "p1.parquet", [bad])
            with self.assertRaises(TrainingValidationError):
                fit_fixture(data_root, root / "out")

    def test_negative_nonfinite_target_and_negative_duration(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_root = root / "data"
            bad = _make_row(1, 10, current_delay_min=10.0, target_arrival_delay_min=float("nan"), r=float("nan"))
            _write_partition(data_root, TRAINING_SPLIT, "p1.parquet", [bad])
            with self.assertRaises(TrainingValidationError):
                fit_fixture(data_root, root / "out")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_root = root / "data"
            bad = _make_row(
                1, 10, current_delay_min=10.0, scheduled_segment_duration_min=-1.0, duration_bucket=0, r=0.0
            )
            _write_partition(data_root, TRAINING_SPLIT, "p1.parquet", [bad])
            with self.assertRaises(TrainingValidationError):
                fit_fixture(data_root, root / "out")

    def test_negative_wrong_bucket(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_root = root / "data"
            # d=60 must map to delay_bucket=4; force delay_bucket=3
            bad = _make_row(1, 10, current_delay_min=60.0, delay_bucket=3, r=-5.0)
            _write_partition(data_root, TRAINING_SPLIT, "p1.parquet", [bad])
            with self.assertRaises(TrainingValidationError):
                fit_fixture(data_root, root / "out")

    def test_negative_wrong_split_path(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            val_dir = root / "data" / "validation"
            _write_partition(root / "data", "validation", "p1.parquet", [_make_row(1, 10, r=-2.0)])
            with self.assertRaises(TrainingValidationError):
                fit(val_dir, root / "out")
            with self.assertRaises(TrainingValidationError):
                fit_fixture(val_dir, root / "out")

            test_dir = root / "data" / "test"
            _write_partition(root / "data", "test", "p1.parquet", [_make_row(2, 11, r=-2.0)])
            with self.assertRaises(TrainingValidationError):
                fit(test_dir, root / "out")
            with self.assertRaises(TrainingValidationError):
                fit_fixture(test_dir, root / "out")

    def test_negative_schema_mismatch_and_nonfinite_feature(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_root = root / "data"
            feat, tgt = _make_row(1, 10, r=-2.0)
            # Drop a required feature column
            bad_spec = FEATURE_SPEC[:-1]
            _write_typed_parquet([feat], bad_spec, data_root / TRAINING_SPLIT / "features" / "p1.parquet")
            _write_typed_parquet([tgt], TARGET_SPEC, data_root / TRAINING_SPLIT / "targets" / "p1.parquet")
            with self.assertRaises(TrainingValidationError):
                fit_fixture(data_root, root / "out")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_root = root / "data"
            bad = _make_row(
                1,
                10,
                current_delay_min=float("inf"),
                delay_bucket=6,
                target_arrival_delay_min=10.0,
                r=0.0,
            )
            _write_partition(data_root, TRAINING_SPLIT, "p1.parquet", [bad])
            with self.assertRaises(TrainingValidationError):
                fit_fixture(data_root, root / "out")

    def test_cli_invocation_from_repo_root(self) -> None:
        repo_root = Path(__file__).resolve().parents[3]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_root = root / "data"
            out_dir = root / "artifacts" / "v1"
            _build_rich_two_file_fixture(data_root)

            # Default CLI is production mode: must reject tiny fixture without canonical manifest.
            prod_proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "models.historical.training.fit",
                    "--data-root",
                    str(data_root),
                    "--output-dir",
                    str(out_dir),
                ],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(prod_proc.returncode, 0)
            self.assertFalse(out_dir.exists())

            # Explicit --fixture-mode succeeds in an isolated temporary directory.
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "models.historical.training.fit",
                    "--data-root",
                    str(data_root),
                    "--output-dir",
                    str(out_dir),
                    "--fixture-mode",
                    "--threads",
                    "2",
                    "--memory-limit",
                    "512MB",
                ],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
            self.assertIn("Model identity (manifest SHA-256):", proc.stdout)
            validate_published_model_dir(out_dir)


def _write_canonical_manifest(
    root: Path,
    partition_records: list[dict[str, Any]],
    *,
    total_rows: int,
    distinct_journeys: int,
    contract_version: str = CONTRACT_VERSION,
    release: str = RELEASE_NAME,
    run_mode: str = EXPECTED_RUN_MODE,
    delay_edges: list[int] | None = None,
    duration_edges: list[int] | None = None,
) -> Path:
    reports_dir = root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "contract_version": contract_version,
        "release": release,
        "run_mode": run_mode,
        "bucket_config": {
            "buckets": {
                "delay_bucket": {"edges": list(DELAY_EDGES) if delay_edges is None else delay_edges},
                "duration_bucket": {"edges": list(DURATION_EDGES) if duration_edges is None else duration_edges},
            }
        },
        "splits": {
            "train": {
                "partition_count": len(partition_records),
                "rows": total_rows,
                "distinct_journeys": distinct_journeys,
                "partitions": partition_records,
            }
        },
    }
    manifest_path = reports_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


def _build_consistent_mini_release(root: Path) -> tuple[Path, Path, list[dict[str, Any]]]:
    data_root = root / "data"
    rows_a = [_make_row(1, 101, r=-5.0), _make_row(2, 102, r=3.0)]
    rows_b = [_make_row(3, 103, r=-1.0)]
    fa, ta = _write_partition(data_root, TRAINING_SPLIT, "000.parquet", rows_a)
    fb, tb = _write_partition(data_root, TRAINING_SPLIT, "001.parquet", rows_b)
    records = [
        {
            "filename": "000.parquet",
            "rows": 2,
            "distinct_journeys": 2,
            "features_relpath": "train/features/000.parquet",
            "targets_relpath": "train/targets/000.parquet",
            "features_sha256": sha256_file(fa),
            "targets_sha256": sha256_file(ta),
        },
        {
            "filename": "001.parquet",
            "rows": 1,
            "distinct_journeys": 1,
            "features_relpath": "train/features/001.parquet",
            "targets_relpath": "train/targets/001.parquet",
            "features_sha256": sha256_file(fb),
            "targets_sha256": sha256_file(tb),
        },
    ]
    manifest_path = _write_canonical_manifest(
        root,
        records,
        total_rows=3,
        distinct_journeys=3,
    )
    return data_root, manifest_path, records


class TestProductionTrainingSafeguards(unittest.TestCase):
    def _assert_fit_fails_before_aggregation_and_publication(
        self,
        data_root: Path,
        out_dir: Path,
        expected_substring: str,
    ) -> None:
        with (
            patch("models.historical.training.fit._build_aligned_training_view") as mock_view,
            patch("models.historical.training.fit._aggregate_level_to_parquet") as mock_agg,
            patch("models.historical.training.fit._publish_staged_directory") as mock_pub,
        ):
            with self.assertRaises(TrainingValidationError) as ctx:
                fit(data_root, out_dir)
            self.assertIn(expected_substring, str(ctx.exception))
            mock_view.assert_not_called()
            mock_agg.assert_not_called()
            mock_pub.assert_not_called()

        self.assertFalse(out_dir.exists())
        if out_dir.parent.exists():
            leftover = [p.name for p in out_dir.parent.iterdir() if p.name.startswith(".staging_")]
            self.assertEqual(leftover, [])

    def test_production_fails_on_missing_canonical_manifest_and_ignores_weaker_local_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_root = root / "data"
            out_dir = root / "artifacts" / "v1"
            f_path, t_path = _write_partition(data_root, TRAINING_SPLIT, "000.parquet", [_make_row(1, 10, r=-2.0)])
            # Place a weaker manifest inside train/ — production must NOT silently substitute it.
            (data_root / TRAINING_SPLIT / "manifest.json").write_text(
                json.dumps(
                    {
                        "contract_version": CONTRACT_VERSION,
                        "release": RELEASE_NAME,
                        "split": TRAINING_SPLIT,
                        "training_rows": 1,
                        "partitions": [
                            {
                                "filename": "000.parquet",
                                "rows": 1,
                                "features_sha256": sha256_file(f_path),
                                "targets_sha256": sha256_file(t_path),
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            self._assert_fit_fails_before_aggregation_and_publication(
                data_root,
                out_dir,
                "Missing required production release manifest",
            )

    def test_production_fails_on_missing_required_hash(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_root, manifest_path, records = _build_consistent_mini_release(root)
            bad_records = copy.deepcopy(records)
            del bad_records[0]["targets_sha256"]
            _write_canonical_manifest(root, bad_records, total_rows=3, distinct_journeys=3)
            self._assert_fit_fails_before_aggregation_and_publication(
                data_root,
                root / "artifacts" / "v1",
                "targets_sha256",
            )

    def test_production_fails_on_changed_bucket_edges_and_wrong_run_mode(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_root, _, records = _build_consistent_mini_release(root)
            _write_canonical_manifest(
                root,
                records,
                total_rows=3,
                distinct_journeys=3,
                delay_edges=[0, 10, 30, 60, 120, 240],
            )
            self._assert_fit_fails_before_aggregation_and_publication(
                data_root,
                root / "artifacts" / "v1",
                "delay_bucket.edges",
            )

            _write_canonical_manifest(
                root,
                records,
                total_rows=3,
                distinct_journeys=3,
                duration_edges=[30, 60, 120, 240, 500],
            )
            self._assert_fit_fails_before_aggregation_and_publication(
                data_root,
                root / "artifacts" / "v1",
                "duration_bucket.edges",
            )

            _write_canonical_manifest(
                root,
                records,
                total_rows=3,
                distinct_journeys=3,
                run_mode="smoke_test",
            )
            self._assert_fit_fails_before_aggregation_and_publication(
                data_root,
                root / "artifacts" / "v1",
                "run_mode",
            )

    def test_production_fails_on_duplicate_inventory_entry(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_root, _, records = _build_consistent_mini_release(root)
            dup_records = [records[0], copy.deepcopy(records[0]), records[1]]
            _write_canonical_manifest(root, dup_records, total_rows=3, distinct_journeys=3)
            # Keep partition_count aligned to actual 2 so duplicate entry check fires explicitly
            payload = json.loads((root / "reports" / "dataset_manifest.json").read_text(encoding="utf-8"))
            payload["splits"]["train"]["partition_count"] = 2
            (root / "reports" / "dataset_manifest.json").write_text(json.dumps(payload), encoding="utf-8")

            self._assert_fit_fails_before_aggregation_and_publication(
                data_root,
                root / "artifacts" / "v1",
                "Duplicate partition inventory entry",
            )

    def test_production_fails_on_missing_file_and_extra_disk_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_root, _, records = _build_consistent_mini_release(root)
            # Delete 001.parquet from disk while manifest still lists it
            (data_root / TRAINING_SPLIT / "features" / "001.parquet").unlink()
            (data_root / TRAINING_SPLIT / "targets" / "001.parquet").unlink()
            payload = json.loads((root / "reports" / "dataset_manifest.json").read_text(encoding="utf-8"))
            payload["splits"]["train"]["rows"] = 2
            payload["splits"]["train"]["partition_count"] = 1
            payload["splits"]["train"]["distinct_journeys"] = 2
            (root / "reports" / "dataset_manifest.json").write_text(json.dumps(payload), encoding="utf-8")

            self._assert_fit_fails_before_aggregation_and_publication(
                data_root,
                root / "artifacts" / "v1",
                "missing_on_disk=['001.parquet']",
            )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_root, _, records = _build_consistent_mini_release(root)
            # Add an extra partition on disk not present in manifest
            _write_partition(data_root, TRAINING_SPLIT, "002.parquet", [_make_row(4, 104, r=0.5)])
            payload = json.loads((root / "reports" / "dataset_manifest.json").read_text(encoding="utf-8"))
            payload["splits"]["train"]["rows"] = 4
            payload["splits"]["train"]["partition_count"] = 3
            payload["splits"]["train"]["distinct_journeys"] = 4
            (root / "reports" / "dataset_manifest.json").write_text(json.dumps(payload), encoding="utf-8")

            self._assert_fit_fails_before_aggregation_and_publication(
                data_root,
                root / "artifacts" / "v1",
                "extra_on_disk=['002.parquet']",
            )

    def test_production_fails_on_mismatched_hash(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_root, _, records = _build_consistent_mini_release(root)
            bad_records = copy.deepcopy(records)
            bad_records[0]["features_sha256"] = "0" * 64
            _write_canonical_manifest(root, bad_records, total_rows=3, distinct_journeys=3)
            self._assert_fit_fails_before_aggregation_and_publication(
                data_root,
                root / "artifacts" / "v1",
                "features_sha256 mismatch",
            )

    def test_production_fails_on_shortened_dataset_with_internally_consistent_manifest(self) -> None:
        """Even when manifest matches all shortened partitions and hashes, V2.2 release totals reject it."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_root, _, _ = _build_consistent_mini_release(root)
            out_dir = root / "artifacts" / "v1"

            # Fails on expected V2.2 partition count (2 != 40)
            self._assert_fit_fails_before_aggregation_and_publication(
                data_root,
                out_dir,
                f"expected {EXPECTED_TRAINING_PARTITIONS}",
            )

            # Even if partition count were patched to 2, expected V2.2 row count (3 != 3,108,366) rejects it.
            with patch("models.historical.training.validation.EXPECTED_TRAINING_PARTITIONS", 2):
                self._assert_fit_fails_before_aggregation_and_publication(
                    data_root,
                    out_dir,
                    f"expected {EXPECTED_TRAINING_ROWS}",
                )

            # Even if partition and row counts were patched, expected V2.2 journey count rejects it.
            with (
                patch("models.historical.training.validation.EXPECTED_TRAINING_PARTITIONS", 2),
                patch("models.historical.training.validation.EXPECTED_TRAINING_ROWS", 3),
            ):
                self._assert_fit_fails_before_aggregation_and_publication(
                    data_root,
                    out_dir,
                    f"expected {EXPECTED_TRAINING_JOURNEYS}",
                )

    def test_fixture_mode_cannot_write_into_production_artifacts_directory(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_root = root / "data"
            _build_rich_two_file_fixture(data_root)

            protected_targets = (
                PRODUCTION_ARTIFACTS_ROOT / "v1",
                PRODUCTION_ARTIFACTS_ROOT / "fixture_should_fail",
                PRODUCTION_ARTIFACTS_ROOT,
            )
            for target in protected_targets:
                with (
                    patch("models.historical.training.fit._aggregate_level_to_parquet") as mock_agg,
                    self.assertRaises(TrainingValidationError) as ctx,
                ):
                    fit_fixture(data_root, target)
                self.assertIn("production artifacts directory", str(ctx.exception))
                mock_agg.assert_not_called()

    def test_isolated_fixture_succeeds_without_production_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_root = root / "data"
            out_dir = root / "isolated_fixture_out"
            _write_partition(
                data_root,
                TRAINING_SPLIT,
                "tiny.parquet",
                [_make_row(1, 10, r=-4.0), _make_row(2, 11, r=2.0)],
            )

            # Default production validate_training_partitions must fail loudly
            with self.assertRaises(TrainingValidationError):
                validate_training_partitions(data_root)

            # Explicit fixture route succeeds cleanly in isolated directory
            result = fit_fixture(data_root, out_dir)
            self.assertEqual(result.training_rows, 2)
            self.assertEqual(result.distinct_journeys, 2)
            validate_published_model_dir(out_dir)


if __name__ == "__main__":
    unittest.main()
