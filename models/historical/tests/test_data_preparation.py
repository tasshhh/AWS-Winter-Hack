"""Unit and synthetic-fixture integration tests for Stage 3B data preparation."""

from __future__ import annotations

import json
import math
import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from models.historical.data_preparation.bucketing import (
    DELAY_EDGES,
    DURATION_EDGES,
    add_bucket_columns,
    get_delay_bucket,
    get_delay_buckets,
    get_duration_bucket,
    get_duration_buckets,
    load_bucket_config,
)
from models.historical.data_preparation.data_loader import (
    generate_batches,
    get_dataset_info,
    load_features,
    load_targets,
)
from models.historical.data_preparation.prepare_datasets import (
    FEATURE_ARROW_SCHEMA,
    FEATURE_COLUMNS,
    ID_COLUMNS,
    PREDICTOR_COLUMNS,
    TARGET_ARROW_SCHEMA,
    TARGET_COLUMNS,
    DataIntegrityError,
    normalize_train_type_series,
    prepare_datasets,
)
from models.historical.data_preparation.support import (
    KEYS,
    LEVELS,
    VALIDATION_SUPPORT_COLUMNS,
    VALIDATION_SUPPORT_SCHEMA,
    compute_support,
)
from models.historical.data_preparation.validate_datasets import validate_datasets


def _make_v22_sample_id(journey_key: int, trig_seq: int, dest_seq: int) -> int:
    return journey_key * 1_000_000 + trig_seq * 1_000 + dest_seq


def _build_synthetic_source_partition(
    rows: list[dict[str, Any]],
    *,
    shuffle_targets: bool = False,
    native_int_ids: bool = False,
    include_pre_normalized_type: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create paired synthetic V2.2 context and targets DataFrames."""
    ctx_records: list[dict[str, Any]] = []
    tgt_records: list[dict[str, Any]] = []

    for r in rows:
        sid = int(r["sample_id"])
        jk = sid // 1_000_000
        tseq = (sid // 1_000) % 1_000
        dseq = sid % 1_000
        tk = sid // 1_000
        dk = jk * 1_000 + dseq
        train_no = r.get("train_no", "01025")
        date_str = r.get("date", f"2025-12-{(jk % 28) + 1:02d}")
        cur_stn = r.get("current_station_code", "GZB")
        dst_stn = r.get("destination_station_code", "CNB")

        if native_int_ids:
            jid_val: Any = jk
            tid_val: Any = tk
            did_val: Any = dk
        else:
            jid_val = f"{train_no}|{date_str}|{jk}"
            tid_val = f"{jid_val}|{cur_stn}|{tseq}"
            did_val = f"{jid_val}|{dst_stn}|{dseq}"

        cur_delay = float(r.get("current_delay_min", 15.0))
        sched_dur = float(r.get("scheduled_segment_duration_min", 60.0))
        tgt_delay = float(r.get("target_arrival_delay_min", cur_delay + 5.0))
        tgt_change = float(
            r.get("target_delay_change_min", tgt_delay - cur_delay)
        )

        ctx_rec: dict[str, Any] = {
            "sample_id": np.int64(sid),
            "journey_id": jid_val,
            "trigger_id": tid_val,
            "destination_event_id": did_val,
            "train_no": train_no,
            "train_type": r.get("train_type", "MEX"),
            "current_station_code": cur_stn,
            "destination_station_code": dst_stn,
            "current_zone": r.get("current_zone", "NR"),
            "destination_zone": r.get("destination_zone", "NCR"),
            "current_delay_min": cur_delay,
            "scheduled_segment_duration_min": sched_dur,
            # Extra audit column that MUST NOT leak into prepared features
            "reporting_latency_min": 3.5,
        }
        if include_pre_normalized_type:
            ctx_rec["train_type_normalized"] = r.get(
                "train_type_normalized",
                normalize_train_type_series(pd.Series([ctx_rec["train_type"]])).iloc[0],
            )
        ctx_records.append(ctx_rec)

        tgt_records.append(
            {
                "sample_id": np.int64(sid),
                "destination_event_id": r.get("target_destination_event_id", did_val),
                "target_arrival_delay_min": tgt_delay,
                "target_delay_change_min": tgt_change,
                # Extra target column that MUST NOT leak into prepared targets
                "actual_remaining_min": sched_dur + tgt_delay,
            }
        )

    ctx_df = pd.DataFrame(ctx_records)
    tgt_df = pd.DataFrame(tgt_records)
    if shuffle_targets and len(tgt_df) > 1:
        tgt_df = tgt_df.iloc[::-1].reset_index(drop=True)
    return ctx_df, tgt_df


def _write_fixture_release(
    src_root: Path,
    train_parts: dict[str, tuple[pd.DataFrame, pd.DataFrame]],
    val_parts: dict[str, tuple[pd.DataFrame, pd.DataFrame]],
) -> None:
    for split, parts in (("train", train_parts), ("validation", val_parts)):
        ctx_dir = src_root / "context" / split
        tgt_dir = src_root / "targets" / split
        ctx_dir.mkdir(parents=True, exist_ok=True)
        tgt_dir.mkdir(parents=True, exist_ok=True)
        for fname, (ctx_df, tgt_df) in parts.items():
            ctx_df.to_parquet(ctx_dir / fname, index=False)
            tgt_df.to_parquet(tgt_dir / fname, index=False)


class TestBucketing(unittest.TestCase):
    def test_bucket_config_matches_contract(self) -> None:
        cfg = load_bucket_config()
        self.assertEqual(cfg["contract_version"], "3B-v1")
        self.assertEqual(tuple(cfg["buckets"]["delay_bucket"]["edges"]), (0, 15, 30, 60, 120, 240))
        self.assertEqual(tuple(cfg["buckets"]["duration_bucket"]["edges"]), (30, 60, 120, 240, 480))
        self.assertEqual(cfg["buckets"]["duration_bucket"]["min_value"], 0.0)

    def test_delay_boundaries_epsilon_and_scalar_vector_parity(self) -> None:
        eps = 1e-9
        test_points: list[tuple[float, int]] = [
            (-500.0, 0),
            (-1.0, 0),
            (0.0 - eps, 0),
            (0.0, 1),
            (0.0 + eps, 1),
            (15.0 - eps, 1),
            (15.0, 2),
            (15.0 + eps, 2),
            (30.0 - eps, 2),
            (30.0, 3),
            (30.0 + eps, 3),
            (60.0 - eps, 3),
            (60.0, 4),  # Contract explicit check: 60 -> delay 4
            (60.0 + eps, 4),
            (120.0 - eps, 4),
            (120.0, 5),
            (120.0 + eps, 5),
            (240.0 - eps, 5),
            (240.0, 6),
            (240.0 + eps, 6),
            (10_000.0, 6),
        ]
        values = [v for v, _ in test_points]
        expected = [code for _, code in test_points]

        for val, exp in test_points:
            self.assertEqual(get_delay_bucket(val), exp, msg=f"delay={val}")

        vec = get_delay_buckets(values)
        self.assertEqual(vec.dtype, np.int8)
        self.assertEqual(vec.tolist(), expected)

    def test_duration_boundaries_epsilon_and_scalar_vector_parity(self) -> None:
        eps = 1e-9
        test_points: list[tuple[float, int]] = [
            (0.0, 0),
            (0.0 + eps, 0),
            (30.0 - eps, 0),
            (30.0, 1),
            (30.0 + eps, 1),
            (60.0 - eps, 1),
            (60.0, 2),  # Contract explicit check: 60 -> duration 2
            (60.0 + eps, 2),
            (120.0 - eps, 2),
            (120.0, 3),
            (120.0 + eps, 3),
            (240.0 - eps, 3),
            (240.0, 4),
            (240.0 + eps, 4),
            (480.0 - eps, 4),
            (480.0, 5),
            (480.0 + eps, 5),
            (2000.0, 5),
        ]
        values = [v for v, _ in test_points]
        expected = [code for _, code in test_points]

        for val, exp in test_points:
            self.assertEqual(get_duration_bucket(val), exp, msg=f"duration={val}")

        vec = get_duration_buckets(values)
        self.assertEqual(vec.dtype, np.int8)
        self.assertEqual(vec.tolist(), expected)

    def test_invalid_inputs_rejected(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf"), None):
            with self.assertRaises(ValueError):
                get_delay_bucket(bad)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                get_duration_bucket(bad)  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            get_duration_bucket(-1e-9)
        with self.assertRaises(ValueError):
            get_duration_bucket(-10.0)

        with self.assertRaises(ValueError):
            get_delay_buckets(np.array([0.0, np.nan]))
        with self.assertRaises(ValueError):
            get_delay_buckets(np.array([0.0, np.inf]))
        with self.assertRaises(ValueError):
            get_duration_buckets(np.array([0.0, -0.001]))
        with self.assertRaises(ValueError):
            get_duration_buckets(pd.Series([10.0, None]))

    def test_add_bucket_columns(self) -> None:
        df = pd.DataFrame(
            {
                "current_delay_min": [-5.0, 60.0],
                "scheduled_segment_duration_min": [0.0, 60.0],
            }
        )
        out = add_bucket_columns(df)
        self.assertEqual(out["delay_bucket"].tolist(), [0, 4])
        self.assertEqual(out["duration_bucket"].tolist(), [0, 2])
        self.assertEqual(out["delay_bucket"].dtype, np.int8)
        self.assertEqual(out["duration_bucket"].dtype, np.int8)


class TestTrainTypeNormalization(unittest.TestCase):
    def test_v22_normalization_rules(self) -> None:
        s = pd.Series(
            [
                " mail/express ",
                "MAIL/EXPRESS",
                "superfast",
                "EMU - Delhi",
                "  sht ",
                "PAS",
                "",
                "   ",
                None,
            ]
        )
        got = normalize_train_type_series(s)
        self.assertEqual(got.iloc[0], "MEX")
        self.assertEqual(got.iloc[1], "MEX")
        self.assertEqual(got.iloc[2], "SUF")
        self.assertEqual(got.iloc[3], "EMU")
        self.assertEqual(got.iloc[4], "SHT")
        self.assertEqual(got.iloc[5], "PAS")
        self.assertTrue(pd.isna(got.iloc[6]))
        self.assertTrue(pd.isna(got.iloc[7]))
        self.assertTrue(pd.isna(got.iloc[8]))


class TestPrepareValidateLoaderSupport(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = Path(tempfile.mkdtemp(prefix="test_stage3b_shared_"))
        self.src_root = self.tmpdir / "source"
        self.out_root = self.tmpdir / "data"
        self.rep_dir = self.tmpdir / "reports"

    def tearDown(self) -> None:
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _create_standard_fixture(self) -> None:
        # Train spans 2 partitions. Journey 1001 deliberately spans BOTH partitions
        # (part_a and part_b) to verify global distinct journey counting in support.py!
        train_a_rows = [
            {
                "sample_id": _make_v22_sample_id(1001, 1, 2),
                "train_no": "01025",  # leading zero preserved
                "train_type": "mail/express",
                "current_station_code": "GZB",
                "destination_station_code": "CNB",
                "current_delay_min": 60.0,  # bucket 4
                "scheduled_segment_duration_min": 60.0,  # bucket 2
                "target_arrival_delay_min": 45.0,
            },
            {
                "sample_id": _make_v22_sample_id(1002, 1, 2),
                "train_no": "01025",
                "train_type": "SUPERFAST",
                "current_station_code": "GZB",
                "destination_station_code": "CNB",
                "current_delay_min": 60.0,  # bucket 4
                "scheduled_segment_duration_min": 60.0,  # bucket 2
                "target_arrival_delay_min": 50.0,
            },
            {
                "sample_id": _make_v22_sample_id(1003, 1, 2),
                "train_no": "12004",
                "train_type": "SHT",
                "current_station_code": "GZB",
                "destination_station_code": "CNB",
                "current_delay_min": -10.0,  # bucket 0
                "scheduled_segment_duration_min": 240.0,  # bucket 4
                "target_arrival_delay_min": 5.0,
            },
        ]
        train_b_rows = [
            # Same journey 1001, same (train_no, GZB, CNB, delay_bucket=4) in second partition!
            {
                "sample_id": _make_v22_sample_id(1001, 2, 3),
                "train_no": "01025",
                "train_type": "MAIL/EXPRESS",
                "current_station_code": "GZB",
                "destination_station_code": "CNB",
                "current_delay_min": 65.0,  # bucket 4
                "scheduled_segment_duration_min": 60.0,  # bucket 2
                "target_arrival_delay_min": 55.0,
            },
            {
                "sample_id": _make_v22_sample_id(1004, 1, 2),
                "train_no": "01025",
                "train_type": "EMU - DELHI",
                "current_station_code": "GZB",
                "destination_station_code": "CNB",
                "current_delay_min": 60.0,  # bucket 4
                "scheduled_segment_duration_min": 60.0,  # bucket 2
                "target_arrival_delay_min": 52.0,
            },
            # Missing train_type_normalized row: L4 unavailable, L1/L2/L3/L5 still usable
            {
                "sample_id": _make_v22_sample_id(1005, 1, 2),
                "train_no": "12004",
                "train_type": None,
                "current_station_code": "GZB",
                "destination_station_code": "CNB",
                "current_delay_min": 30.0,  # bucket 3
                "scheduled_segment_duration_min": 0.0,  # bucket 0
                "target_arrival_delay_min": 35.0,
            },
        ]

        # Validation spans 2 partitions with shuffled targets
        val_a_rows = [
            # Matches train L1 (01025, GZB, CNB, 4): 3 distinct journeys (1001, 1002, 1004), 4 samples!
            {
                "sample_id": _make_v22_sample_id(2001, 1, 2),
                "train_no": "01025",
                "train_type": "MEX",
                "current_station_code": "GZB",
                "destination_station_code": "CNB",
                "current_delay_min": 75.0,  # bucket 4
                "scheduled_segment_duration_min": 60.0,  # bucket 2
                "target_arrival_delay_min": 65.0,
            },
            # Unseen train & segment, but L5 (dur=2, delay=4) exists with 3 journeys (1001,1002,1004)
            {
                "sample_id": _make_v22_sample_id(2002, 1, 2),
                "train_no": "99999",
                "train_type": "RAJ",
                "current_station_code": "AAA",
                "destination_station_code": "BBB",
                "current_delay_min": 80.0,  # bucket 4
                "scheduled_segment_duration_min": 90.0,  # bucket 2
                "target_arrival_delay_min": 70.0,
            },
        ]
        val_b_rows = [
            # Completely unseen L1-L5 (dur=5, delay=6) -> all 0 counts -> baseline
            {
                "sample_id": _make_v22_sample_id(2003, 1, 2),
                "train_no": "12004",
                "train_type": "SHT",
                "current_station_code": "XXX",
                "destination_station_code": "YYY",
                "current_delay_min": 300.0,  # bucket 6
                "scheduled_segment_duration_min": 500.0,  # bucket 5
                "target_arrival_delay_min": 310.0,
            },
            # Missing current_station_code -> L1/L2/L3 unavailable (0), L4/L5 still usable!
            {
                "sample_id": _make_v22_sample_id(2004, 1, 2),
                "train_no": "01025",
                "train_type": "MEX",
                "current_station_code": None,
                "destination_station_code": "CNB",
                "current_delay_min": 60.0,  # bucket 4
                "scheduled_segment_duration_min": 60.0,  # bucket 2
                "target_arrival_delay_min": 58.0,
            },
        ]

        _write_fixture_release(
            self.src_root,
            train_parts={
                "000.parquet": _build_synthetic_source_partition(train_a_rows, shuffle_targets=True),
                "001.parquet": _build_synthetic_source_partition(train_b_rows, shuffle_targets=True),
            },
            val_parts={
                "000.parquet": _build_synthetic_source_partition(val_a_rows, shuffle_targets=True),
                "001.parquet": _build_synthetic_source_partition(val_b_rows, shuffle_targets=True),
            },
        )

    def test_end_to_end_prepare_validate_load_and_support(self) -> None:
        self._create_standard_fixture()

        manifest = prepare_datasets(
            source_root=self.src_root,
            output_root=self.out_root,
            reports_dir=self.rep_dir,
            expect_full_release=False,
        )
        self.assertEqual(manifest["combined_rows"], 10)
        self.assertEqual(manifest["splits"]["train"]["rows"], 6)
        self.assertEqual(manifest["splits"]["validation"]["rows"], 4)
        self.assertEqual(manifest["cross_split_checks"]["sample_id_overlap"], 0)
        self.assertEqual(manifest["cross_split_checks"]["journey_id_overlap"], 0)
        self.assertTrue((self.rep_dir / "dataset_manifest.json").is_file())
        self.assertTrue((self.rep_dir / "dataset_preparation_report.md").is_file())

        # Independent validator passes with source parity + manifest SHA checks
        val_summary = validate_datasets(
            data_root=self.out_root,
            source_root=self.src_root,
            manifest_path=self.rep_dir / "dataset_manifest.json",
            expect_full_release=False,
        )
        self.assertTrue(val_summary["manifest_verified"])
        self.assertTrue(val_summary["source_parity_verified"])
        self.assertEqual(val_summary["splits"]["train"]["distinct_journeys"], 5)
        self.assertEqual(val_summary["splits"]["validation"]["distinct_journeys"], 4)

        # Verify schemas, leading zeros, and train_type_normalized
        train_feat = load_features("train", data_root=self.out_root)
        self.assertEqual(list(train_feat.columns), list(FEATURE_COLUMNS))
        self.assertIn("01025", set(train_feat["train_no"].dropna()))
        norm_types = set(train_feat["train_type_normalized"].dropna())
        self.assertEqual(norm_types, {"MEX", "SUF", "SHT", "EMU"})
        self.assertEqual(int(train_feat["train_type_normalized"].isna().sum()), 1)

        # Data loader tests across multiple batch sizes + deterministic reruns
        info_tr = get_dataset_info("train", data_root=self.out_root)
        self.assertEqual(info_tr["total_rows"], 6)
        self.assertEqual(info_tr["distinct_journeys"], 5)
        self.assertTrue(info_tr["targets_available"])

        for bs in (1, 2, 4, 6, 100):
            run1 = list(generate_batches("train", batch_size=bs, include_targets=True, data_root=self.out_root))
            run2 = list(generate_batches("train", batch_size=bs, include_targets=True, data_root=self.out_root))
            self.assertEqual(len(run1), math.ceil(6 / bs))
            self.assertEqual(len(run1[-1]["identifiers"]), 6 % bs or bs)

            all_ids_1 = pd.concat([b["identifiers"]["sample_id"] for b in run1], ignore_index=True)
            all_ids_2 = pd.concat([b["identifiers"]["sample_id"] for b in run2], ignore_index=True)
            self.assertTrue(all_ids_1.equals(all_ids_2))

            for b in run1:
                self.assertEqual(list(b["identifiers"].columns), list(ID_COLUMNS))
                self.assertEqual(
                    list(b["features"].columns),
                    list(PREDICTOR_COLUMNS) + ["delay_bucket", "duration_bucket"],
                )
                self.assertEqual(list(b["targets"].columns), list(TARGET_COLUMNS))
                # Row-for-row sample_id alignment despite shuffled source targets
                self.assertTrue(
                    np.array_equal(
                        b["identifiers"]["sample_id"].to_numpy(),
                        b["targets"]["sample_id"].to_numpy(),
                    )
                )

        # Feature-only streaming & support MUST succeed when targets directories do not exist!
        shutil.rmtree(self.out_root / "train" / "targets")
        shutil.rmtree(self.out_root / "validation" / "targets")

        feat_only_batches = list(
            generate_batches("validation", batch_size=3, include_targets=False, data_root=self.out_root)
        )
        self.assertEqual([len(b["identifiers"]) for b in feat_only_batches], [3, 1])
        self.assertTrue(all(b["targets"] is None for b in feat_only_batches))

        # Support measurement (strictly label-free; target dirs already deleted above!)
        sup_summary = compute_support(
            data_root=self.out_root,
            reports_dir=self.rep_dir,
            expect_full_release=False,
        )
        self.assertTrue((self.rep_dir / "historical_support_report.md").is_file())
        self.assertTrue((self.rep_dir / "dataset_support_summary.json").is_file())

        vs_path = self.out_root / "support" / "validation_support.parquet"
        vs_tbl = pq.read_table(vs_path)
        self.assertTrue(vs_tbl.schema.equals(VALIDATION_SUPPORT_SCHEMA, check_metadata=False))
        self.assertEqual(vs_tbl.num_columns, 11)
        self.assertEqual(vs_tbl.num_rows, 4)

        vs = vs_tbl.to_pandas().set_index("sample_id")
        # Row 2001: train_no=01025, GZB->CNB, delay_bucket=4.
        # Journey 1001 appeared in BOTH train partitions (2 samples, 1 journey), plus 1002 and 1004 ->
        # MUST be journey_count=3 (NOT 4!), sample_count=4!
        s2001 = _make_v22_sample_id(2001, 1, 2)
        self.assertEqual(int(vs.loc[s2001, "L1_journey_count"]), 3)
        self.assertEqual(int(vs.loc[s2001, "L1_sample_count"]), 4)
        self.assertEqual(int(vs.loc[s2001, "L2_journey_count"]), 3)
        self.assertEqual(int(vs.loc[s2001, "L2_sample_count"]), 4)
        # L4 (MEX, dur=2, delay=4): only journey 1001 (2 samples across 2 partitions -> 1 journey, 2 samples)
        self.assertEqual(int(vs.loc[s2001, "L4_journey_count"]), 1)
        self.assertEqual(int(vs.loc[s2001, "L4_sample_count"]), 2)
        # L5 (dur=2, delay=4): journeys 1001, 1002, 1004 -> 3 journeys, 4 samples
        self.assertEqual(int(vs.loc[s2001, "L5_journey_count"]), 3)
        self.assertEqual(int(vs.loc[s2001, "L5_sample_count"]), 4)

        # Row 2002: unseen train/segment -> L1=L2=L3=L4=0, L5=3 journeys / 4 samples
        s2002 = _make_v22_sample_id(2002, 1, 2)
        self.assertEqual(int(vs.loc[s2002, "L1_journey_count"]), 0)
        self.assertEqual(int(vs.loc[s2002, "L4_journey_count"]), 0)
        self.assertEqual(int(vs.loc[s2002, "L5_journey_count"]), 3)

        # Row 2003: completely unseen across all levels -> all 0
        s2003 = _make_v22_sample_id(2003, 1, 2)
        for lvl in LEVELS:
            self.assertEqual(int(vs.loc[s2003, f"{lvl}_journey_count"]), 0)
            self.assertEqual(int(vs.loc[s2003, f"{lvl}_sample_count"]), 0)

        # Row 2004: missing current_station_code -> L1=L2=L3=0, L4=1, L5=3
        s2004 = _make_v22_sample_id(2004, 1, 2)
        self.assertEqual(int(vs.loc[s2004, "L1_journey_count"]), 0)
        self.assertEqual(int(vs.loc[s2004, "L2_journey_count"]), 0)
        self.assertEqual(int(vs.loc[s2004, "L3_journey_count"]), 0)
        self.assertEqual(int(vs.loc[s2004, "L4_journey_count"]), 1)
        self.assertEqual(int(vs.loc[s2004, "L5_journey_count"]), 3)

        # First-match distributions sum to 100%
        for t in ("1", "3", "5", "10"):
            self.assertAlmostEqual(sup_summary["first_match"][t]["sum_pct"], 100.0, places=6)

    def test_forbidden_splits_rejected_everywhere(self) -> None:
        for bad_split in ("test", "boundary_quarantine", "all", "../train"):
            with self.assertRaises(ValueError):
                load_features(bad_split, data_root=self.out_root)
            with self.assertRaises(ValueError):
                load_targets(bad_split, data_root=self.out_root)
            with self.assertRaises(ValueError):
                get_dataset_info(bad_split, data_root=self.out_root)
            with self.assertRaises(ValueError):
                list(generate_batches(bad_split, data_root=self.out_root))
            with self.assertRaises(ValueError):
                prepare_datasets(
                    source_root=self.src_root,
                    output_root=self.out_root,
                    reports_dir=self.rep_dir,
                    splits=[bad_split],
                    expect_full_release=False,
                )

    def test_pre_normalized_train_type_consistency_checked(self) -> None:
        # Matching train_type_normalized succeeds
        good_row = [
            {
                "sample_id": _make_v22_sample_id(3001, 1, 2),
                "train_type": "MAIL/EXPRESS",
                "train_type_normalized": "MEX",
            }
        ]
        _write_fixture_release(
            self.src_root,
            {"000.parquet": _build_synthetic_source_partition(good_row, include_pre_normalized_type=True)},
            {"000.parquet": _build_synthetic_source_partition([{"sample_id": _make_v22_sample_id(4001, 1, 2)}])},
        )
        prepare_datasets(
            source_root=self.src_root,
            output_root=self.out_root,
            reports_dir=self.rep_dir,
            expect_full_release=False,
        )

        # Conflicting train_type_normalized MUST fail loudly
        bad_row = [
            {
                "sample_id": _make_v22_sample_id(3001, 1, 2),
                "train_type": "MAIL/EXPRESS",
                "train_type_normalized": "PAS",
            }
        ]
        _write_fixture_release(
            self.src_root,
            {"000.parquet": _build_synthetic_source_partition(bad_row, include_pre_normalized_type=True)},
            {"000.parquet": _build_synthetic_source_partition([{"sample_id": _make_v22_sample_id(4001, 1, 2)}])},
        )
        with self.assertRaises(DataIntegrityError):
            prepare_datasets(
                source_root=self.src_root,
                output_root=self.out_root,
                reports_dir=self.rep_dir,
                expect_full_release=False,
            )

    def test_integrity_failures_raise_loudly(self) -> None:
        val_ok = {"000.parquet": _build_synthetic_source_partition([{"sample_id": _make_v22_sample_id(9001, 1, 2)}])}

        # 1. Target identity residual mismatch
        bad_resid = [
            {
                "sample_id": _make_v22_sample_id(5001, 1, 2),
                "current_delay_min": 20.0,
                "target_arrival_delay_min": 30.0,
                "target_delay_change_min": 12.0,  # should be 10.0
            }
        ]
        _write_fixture_release(self.src_root, {"000.parquet": _build_synthetic_source_partition(bad_resid)}, val_ok)
        with self.assertRaises(DataIntegrityError):
            prepare_datasets(
                source_root=self.src_root,
                output_root=self.out_root,
                reports_dir=self.rep_dir,
                expect_full_release=False,
            )

        # 2. Raw destination_event_id mismatch between context and targets
        bad_dest = [
            {
                "sample_id": _make_v22_sample_id(5002, 1, 2),
                "target_destination_event_id": "WRONG_DEST_EVENT",
            }
        ]
        _write_fixture_release(self.src_root, {"000.parquet": _build_synthetic_source_partition(bad_dest)}, val_ok)
        with self.assertRaises(DataIntegrityError):
            prepare_datasets(
                source_root=self.src_root,
                output_root=self.out_root,
                reports_dir=self.rep_dir,
                expect_full_release=False,
            )

        # 3. Duplicate sample_id across partitions
        dup_row = [{"sample_id": _make_v22_sample_id(5003, 1, 2)}]
        _write_fixture_release(
            self.src_root,
            {
                "000.parquet": _build_synthetic_source_partition(dup_row),
                "001.parquet": _build_synthetic_source_partition(dup_row),
            },
            val_ok,
        )
        with self.assertRaises(DataIntegrityError):
            prepare_datasets(
                source_root=self.src_root,
                output_root=self.out_root,
                reports_dir=self.rep_dir,
                expect_full_release=False,
            )

        # 4. Cross-split journey_id overlap
        shutil.rmtree(self.src_root)
        overlap_tr = [{"sample_id": _make_v22_sample_id(7777, 1, 2)}]
        overlap_va = [{"sample_id": _make_v22_sample_id(7777, 2, 3)}]
        _write_fixture_release(
            self.src_root,
            {"000.parquet": _build_synthetic_source_partition(overlap_tr)},
            {"000.parquet": _build_synthetic_source_partition(overlap_va)},
        )
        with self.assertRaises(DataIntegrityError):
            prepare_datasets(
                source_root=self.src_root,
                output_root=self.out_root,
                reports_dir=self.rep_dir,
                expect_full_release=False,
            )

        # 5. Negative scheduled duration rejected
        shutil.rmtree(self.src_root)
        neg_dur = [{"sample_id": _make_v22_sample_id(5005, 1, 2), "scheduled_segment_duration_min": -1.0}]
        _write_fixture_release(self.src_root, {"000.parquet": _build_synthetic_source_partition(neg_dur)}, val_ok)
        with self.assertRaises(DataIntegrityError):
            prepare_datasets(
                source_root=self.src_root,
                output_root=self.out_root,
                reports_dir=self.rep_dir,
                expect_full_release=False,
            )

    def test_loader_rejects_corrupted_missing_or_duplicate_target_keys(self) -> None:
        self._create_standard_fixture()
        prepare_datasets(
            source_root=self.src_root,
            output_root=self.out_root,
            reports_dir=self.rep_dir,
            expect_full_release=False,
        )

        # Corrupt one target sample_id to simulate missing key
        t_path = self.out_root / "validation" / "targets" / "000.parquet"
        t_df = pd.read_parquet(t_path)
        t_df.loc[0, "sample_id"] = np.int64(999_999_999_999)
        pq.write_table(pa.Table.from_pandas(t_df, schema=TARGET_ARROW_SCHEMA, preserve_index=False), t_path)

        with self.assertRaises(DataIntegrityError):
            list(generate_batches("validation", batch_size=2, include_targets=True, data_root=self.out_root))

        # Corrupt with duplicate sample_id in targets
        t_df.loc[0, "sample_id"] = t_df.loc[1, "sample_id"]
        pq.write_table(pa.Table.from_pandas(t_df, schema=TARGET_ARROW_SCHEMA, preserve_index=False), t_path)
        with self.assertRaises(DataIntegrityError):
            list(generate_batches("validation", batch_size=2, include_targets=True, data_root=self.out_root))

    def test_release_features_py_allowlist_and_24_field_context_filtering(self) -> None:
        # Copy the real V2.2 column_policy.json and code/features.py into the fixture release
        repo_release = Path(__file__).resolve().parents[3] / "V2.2" / "Release"
        if not (repo_release / "code" / "features.py").is_file():
            self.skipTest("V2.2/Release/code/features.py not present")

        (self.src_root / "code").mkdir(parents=True, exist_ok=True)
        shutil.copy2(repo_release / "column_policy.json", self.src_root / "column_policy.json")
        shutil.copy2(repo_release / "code" / "features.py", self.src_root / "code" / "features.py")

        tr_ctx, tr_tgt = _build_synthetic_source_partition(
            [{"sample_id": _make_v22_sample_id(8001, 1, 2), "train_type": "MAIL/EXPRESS"}],
            include_pre_normalized_type=True,
        )
        va_ctx, va_tgt = _build_synthetic_source_partition(
            [{"sample_id": _make_v22_sample_id(8002, 1, 2), "train_type": "SUPERFAST"}],
            include_pre_normalized_type=True,
        )
        # Add the new PR #2 / PR #3 audit columns; confirm they stay excluded from prepared features
        for df in (tr_ctx, va_ctx):
            df["suspicious_arrival"] = False
            df["weather_mapping_valid"] = True

        _write_fixture_release(self.src_root, {"000.parquet": (tr_ctx, tr_tgt)}, {"000.parquet": (va_ctx, va_tgt)})
        manifest = prepare_datasets(
            source_root=self.src_root,
            output_root=self.out_root,
            reports_dir=self.rep_dir,
            expect_full_release=False,
        )
        self.assertTrue(manifest["allowlist_audit"]["features_py_present"])
        self.assertTrue(manifest["allowlist_audit"]["allowlist_verified"])

        prepared_tr = load_features("train", data_root=self.out_root)
        self.assertEqual(list(prepared_tr.columns), list(FEATURE_COLUMNS))
        self.assertNotIn("suspicious_arrival", prepared_tr.columns)
        self.assertNotIn("weather_mapping_valid", prepared_tr.columns)


if __name__ == "__main__":
    unittest.main()
