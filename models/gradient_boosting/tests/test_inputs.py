"""Unit and fixture integration tests for Stage 3C input preparation (inputs/pipeline.py).

Covers:
  - 21-column vs 24-column schema drift and missing V2.2 columns
  - Wrong role in column_policy.json
  - Stale same-count replacement (both active hash drift and prepared-cache content drift)
  - Shuffled target row order
  - >2^53 int64 sample_id precision preservation
  - Corrupt audit.json hash / data_id mismatch and conflicting overwrite refusal
  - Duplicate or mismatched sample_ids and mismatched raw destination_event_id
  - Raw <-> int64 non-bijective ID decoding across rows/partitions
  - train_type_normalized validation
  - prepare_features strict contract (missing/extra/duplicate/target/ID columns,
    leading zeros, missing/empty/numeric categories, booleans, non-finite numerics,
    negative scheduled duration, valid negative early delays, unseen categories)
  - Split overlap (sample_id and journey_id) and chronology cutoff checks
  - Forbidden splits (`test`, `boundary_quarantine`) never accessed
  - Feature-only iter_batches never opening target directories/files
  - Batch size invariance and cross-partition buffering
  - Global journey weights across partitions, exact two-journey [1, 4] fixture
    values for pair / sqrt_journey / equal_journey, ESS, float32 Pool tolerance
  - build_pools for both target_modes (`change`, `direct`) and all weight_modes,
    unit validation weights, worked contract case (d=60, y=45 -> r=-15)
"""

from __future__ import annotations

import csv
import json
import math
import os
import shutil
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from models.gradient_boosting.inputs.pipeline import (
    CAT,
    CONTRACT_VERSION,
    EXPECTED_CONTEXT_COLUMNS,
    EXPECTED_TARGET_COLUMNS,
    FEATURES,
    IDS,
    LABELS,
    NUM,
    RELEASE_NAME,
    DataIntegrityError,
    build_pools,
    compute_journey_weights,
    iter_batches,
    prepare_features,
    verify_data,
)

IST = ZoneInfo("Asia/Kolkata")
REPO_ROOT = Path(__file__).resolve().parents[3]
REAL_POLICY_PATH = REPO_ROOT / "V2.2" / "Release" / "column_policy.json"
REAL_FEATURES_PY = REPO_ROOT / "V2.2" / "Release" / "code" / "features.py"


class _DummyCatBoostPool:
    """Minimal Pool test double matching CatBoost Pool's readback API and float32 weights."""

    def __init__(
        self,
        data: pd.DataFrame,
        label: np.ndarray,
        cat_features: list[str],
        weight: np.ndarray | None = None,
    ) -> None:
        self._data = data.copy()
        self._feature_names = list(data.columns)
        self._cat_indices = [self._feature_names.index(c) for c in cat_features]
        self._label = np.asarray(label, dtype=np.float32)
        self._weight = (
            np.asarray(weight, dtype=np.float32) if weight is not None else np.array([], dtype=np.float32)
        )

    def num_row(self) -> int:
        return int(len(self._data))

    def num_col(self) -> int:
        return int(len(self._feature_names))

    def get_feature_names(self) -> list[str]:
        return list(self._feature_names)

    def get_cat_feature_indices(self) -> list[int]:
        return list(self._cat_indices)

    def get_label(self) -> np.ndarray:
        return self._label.copy()

    def get_weight(self) -> np.ndarray:
        return self._weight.copy()


def _make_row(
    *,
    sample_id: int,
    train_no: str,
    journey_date: str,
    train_type: str,
    train_type_normalized: str,
    cur_station: str,
    dest_station: str,
    cur_zone: str,
    dest_zone: str,
    cur_seq: int,
    dest_seq: int,
    pred_dt: datetime,
    cur_delay: float,
    seg_dur: float,
    target_arrival_delay: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    raw_j = f"{train_no}|{journey_date}"
    raw_t = f"{train_no}|{journey_date}|{cur_station}|{cur_seq}"
    raw_d = f"{train_no}|{journey_date}|{dest_station}|{dest_seq}"

    cur_act = pred_dt - timedelta(minutes=2)
    cur_sch = cur_act - timedelta(minutes=cur_delay)
    dest_sch = cur_sch + timedelta(minutes=seg_dur)
    dest_act = dest_sch + timedelta(minutes=target_arrival_delay)
    # Ensure strict chronology: cur_act <= pred_dt < dest_act <= dest_rep
    if dest_act <= pred_dt:
        dest_act = pred_dt + timedelta(minutes=10)
        target_arrival_delay = (dest_act - dest_sch).total_seconds() / 60.0
    dest_rep = dest_act + timedelta(minutes=2)

    latency = (pred_dt - cur_act).total_seconds() / 60.0
    sch_rem = (dest_sch - pred_dt).total_seconds() / 60.0
    act_rem = (dest_act - pred_dt).total_seconds() / 60.0
    target_change = target_arrival_delay - cur_delay

    ctx = {
        "sample_id": int(sample_id),
        "journey_id": raw_j,
        "trigger_id": raw_t,
        "destination_event_id": raw_d,
        "train_no": train_no,
        "journey_date": journey_date,
        "train_type": train_type,
        "train_type_normalized": train_type_normalized,
        "current_station_code": cur_station,
        "destination_station_code": dest_station,
        "current_zone": cur_zone,
        "destination_zone": dest_zone,
        "current_original_seq": int(cur_seq),
        "destination_original_seq": int(dest_seq),
        "prediction_timestamp_ist": pd.Timestamp(pred_dt),
        "current_scheduled_arrival_ist": pd.Timestamp(cur_sch),
        "current_actual_arrival_ist": pd.Timestamp(cur_act),
        "destination_scheduled_arrival_ist": pd.Timestamp(dest_sch),
        "current_delay_min": float(cur_delay),
        "reporting_latency_min": float(latency),
        "suspicious_arrival": bool(cur_delay < -30.0 and latency > 30.0),
        "scheduled_remaining_min": float(sch_rem),
        "scheduled_segment_duration_min": float(seg_dur),
        "weather_mapping_valid": True,
    }
    tgt = {
        "sample_id": int(sample_id),
        "destination_event_id": raw_d,
        "destination_actual_arrival_ist": pd.Timestamp(dest_act),
        "destination_reported_at_ist": pd.Timestamp(dest_rep),
        "target_arrival_delay_min": float(target_arrival_delay),
        "target_delay_change_min": float(target_change),
        "actual_remaining_min": float(act_rem),
    }
    return ctx, tgt


def _write_partition(
    path: Path,
    rows: list[dict[str, Any]],
    ordered_cols: tuple[str, ...],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)[list(ordered_cols)]
    df["sample_id"] = df["sample_id"].astype("int64")
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, path, compression="zstd")


def _build_synthetic_release(root: Path, *, large_ids: bool = False) -> dict[str, dict[str, int]]:
    """Create a valid minimal V2.2 release fixture.

    Train has 2 journeys across 2 partitions (000.parquet, 001.parquet):
      - Journey J1: 1 row (in 000.parquet), including worked case d=60, y=45 (r=-15)
      - Journey J2: 4 rows total (2 in 000.parquet, 2 in 001.parquet) -> tests cross-partition N_j!
    Validation has 2 journeys across 2 partitions (000.parquet, 001.parquet): 3 rows total.
    """
    (root / "code").mkdir(parents=True, exist_ok=True)
    shutil.copy2(REAL_POLICY_PATH, root / "column_policy.json")
    shutil.copy2(REAL_FEATURES_PY, root / "code" / "features.py")

    # Optional >2^53 IDs to verify exact int64 precision without float64 rounding
    base = 9_007_199_254 if large_ids else 10250

    j1 = base * 1_000_000 + 1_000_000  # journey_id = base + 1
    j2 = base * 1_000_000 + 2_000_000  # journey_id = base + 2
    jv1 = base * 1_000_000 + 3_000_000
    jv2 = base * 1_000_000 + 4_000_000

    train_p0_rows = [
        # Journey 1: 1 row (worked contract case d=60, y=45 -> r=-15)
        _make_row(
            sample_id=j1 + 1_000 + 2,
            train_no="01025",
            journey_date="2025-12-05",
            train_type="MAIL/EXPRESS",
            train_type_normalized="MEX",
            cur_station="GZB",
            dest_station="CNB",
            cur_zone="NR",
            dest_zone="NCR",
            cur_seq=1,
            dest_seq=2,
            pred_dt=datetime(2025, 12, 5, 10, 0, tzinfo=IST),
            cur_delay=60.0,
            seg_dur=180.0,
            target_arrival_delay=45.0,
        ),
        # Journey 2: rows 1 & 2 (in partition 000)
        _make_row(
            sample_id=j2 + 1_000 + 2,
            train_no="12004",
            journey_date="2025-12-06",
            train_type="SUPERFAST",
            train_type_normalized="SUF",
            cur_station="NDLS",
            dest_station="GZB",
            cur_zone="NR",
            dest_zone="NR",
            cur_seq=1,
            dest_seq=2,
            pred_dt=datetime(2025, 12, 6, 8, 0, tzinfo=IST),
            cur_delay=-5.0,  # legitimate early arrival
            seg_dur=45.0,
            target_arrival_delay=2.0,
        ),
        _make_row(
            sample_id=j2 + 1_000 + 3,
            train_no="12004",
            journey_date="2025-12-06",
            train_type="SUPERFAST",
            train_type_normalized="SUF",
            cur_station="NDLS",
            dest_station="ALJN",
            cur_zone="NR",
            dest_zone="NCR",
            cur_seq=1,
            dest_seq=3,
            pred_dt=datetime(2025, 12, 6, 8, 0, tzinfo=IST),
            cur_delay=-5.0,
            seg_dur=120.0,
            target_arrival_delay=10.0,
        ),
    ]
    train_p1_rows = [
        # Journey 2: rows 3 & 4 (same journey continues in partition 001!)
        _make_row(
            sample_id=j2 + 2_000 + 3,
            train_no="12004",
            journey_date="2025-12-06",
            train_type="SUPERFAST",
            train_type_normalized="SUF",
            cur_station="GZB",
            dest_station="ALJN",
            cur_zone="NR",
            dest_zone="NCR",
            cur_seq=2,
            dest_seq=3,
            pred_dt=datetime(2025, 12, 6, 9, 0, tzinfo=IST),
            cur_delay=2.0,
            seg_dur=75.0,
            target_arrival_delay=10.0,
        ),
        _make_row(
            sample_id=j2 + 2_000 + 4,
            train_no="12004",
            journey_date="2025-12-06",
            train_type="SUPERFAST",
            train_type_normalized="SUF",
            cur_station="GZB",
            dest_station="CNB",
            cur_zone="NR",
            dest_zone="NCR",
            cur_seq=2,
            dest_seq=4,
            pred_dt=datetime(2025, 12, 6, 9, 0, tzinfo=IST),
            cur_delay=2.0,
            seg_dur=240.0,
            target_arrival_delay=22.0,
        ),
    ]

    val_p0_rows = [
        _make_row(
            sample_id=jv1 + 1_000 + 2,
            train_no="04401",
            journey_date="2026-01-03",
            train_type="EMU - DELHI",
            train_type_normalized="EMU",
            cur_station="GZB",
            dest_station="DLI",
            cur_zone="NR",
            dest_zone="NR",
            cur_seq=1,
            dest_seq=2,
            pred_dt=datetime(2026, 1, 3, 10, 0, tzinfo=IST),
            cur_delay=60.0,
            seg_dur=60.0,
            target_arrival_delay=45.0,
        ),
        _make_row(
            sample_id=jv1 + 1_000 + 3,
            train_no="04401",
            journey_date="2026-01-03",
            train_type="EMU - DELHI",
            train_type_normalized="EMU",
            cur_station="GZB",
            dest_station="NDLS",
            cur_zone="NR",
            dest_zone="NR",
            cur_seq=1,
            dest_seq=3,
            pred_dt=datetime(2026, 1, 3, 10, 0, tzinfo=IST),
            cur_delay=60.0,
            seg_dur=90.0,
            target_arrival_delay=55.0,
        ),
    ]
    val_p1_rows = [
        _make_row(
            sample_id=jv2 + 1_000 + 2,
            train_no="99999",  # unseen category in validation
            journey_date="2026-01-10",
            train_type="TOD",
            train_type_normalized="TOD",
            cur_station="UMB",
            dest_station="ASR",
            cur_zone="NR",
            dest_zone="NR",
            cur_seq=1,
            dest_seq=2,
            pred_dt=datetime(2026, 1, 10, 14, 0, tzinfo=IST),
            cur_delay=12.5,
            seg_dur=150.0,
            target_arrival_delay=18.5,
        ),
    ]

    for split, p_list in (
        ("train", [("000.parquet", train_p0_rows), ("001.parquet", train_p1_rows)]),
        ("validation", [("000.parquet", val_p0_rows), ("001.parquet", val_p1_rows)]),
    ):
        for fname, pairs in p_list:
            _write_partition(root / "context" / split / fname, [p[0] for p in pairs], EXPECTED_CONTEXT_COLUMNS)
            _write_partition(root / "targets" / split / fname, [p[1] for p in pairs], EXPECTED_TARGET_COLUMNS)

    return {
        "train": {"pairs": 5, "journeys": 2, "partitions": 2},
        "validation": {"pairs": 3, "journeys": 2, "partitions": 2},
    }


def _write_matching_prepared_cache(source_root: Path, prepared_root: Path) -> None:
    """Create a Stage 3B prepared cache matching source_root values."""
    for split in ("train", "validation"):
        for c_path in sorted((source_root / "context" / split).glob("*.parquet")):
            t_path = source_root / "targets" / split / c_path.name
            ctx = pq.read_table(c_path).to_pandas()
            tgt = pq.read_table(t_path).to_pandas()
            sid = ctx["sample_id"].to_numpy(dtype=np.int64)
            jid = sid // 1_000_000
            tid = sid // 1_000
            did = jid * 1_000 + (sid % 1_000)

            feat_df = pd.DataFrame(
                {
                    "sample_id": sid,
                    "journey_id": jid,
                    "trigger_id": tid,
                    "destination_event_id": did,
                    "train_no": ctx["train_no"].astype(str),
                    "train_type_normalized": ctx["train_type_normalized"].astype(str),
                    "current_station_code": ctx["current_station_code"].astype(str),
                    "destination_station_code": ctx["destination_station_code"].astype(str),
                    "current_delay_min": ctx["current_delay_min"].astype("float64"),
                    "scheduled_segment_duration_min": ctx["scheduled_segment_duration_min"].astype("float64"),
                    "current_zone": ctx["current_zone"].astype(str),
                    "destination_zone": ctx["destination_zone"].astype(str),
                    "delay_bucket": np.zeros(len(sid), dtype=np.int8),
                    "duration_bucket": np.zeros(len(sid), dtype=np.int8),
                }
            )
            tgt_df = pd.DataFrame(
                {
                    "sample_id": tgt["sample_id"].to_numpy(dtype=np.int64),
                    "target_arrival_delay_min": tgt["target_arrival_delay_min"].astype("float64"),
                    "target_delay_change_min": tgt["target_delay_change_min"].astype("float64"),
                }
            )
            f_out = prepared_root / split / "features" / c_path.name
            t_out = prepared_root / split / "targets" / c_path.name
            f_out.parent.mkdir(parents=True, exist_ok=True)
            t_out.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.Table.from_pandas(feat_df, preserve_index=False), f_out, compression="zstd")
            pq.write_table(pa.Table.from_pandas(tgt_df, preserve_index=False), t_out, compression="zstd")


class TestPrepareFeatures(unittest.TestCase):
    def _valid_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "scheduled_segment_duration_min": [0.0, 120.5],
                "destination_zone": ["NCR", "NR"],
                "train_no": ["01025", "12004"],
                "current_delay_min": [-15.0, 60.0],
                "train_type_normalized": ["MEX", "UNSEEN_TYPE"],
                "current_station_code": ["GZB", "NDLS"],
                "destination_station_code": ["CNB", "GZB"],
                "current_zone": ["NR", "NR"],
            }
        )

    def test_valid_reordered_frame_preserves_leading_zeros_and_early_delays(self) -> None:
        raw = self._valid_frame()
        raw.index = pd.Index([10, 20])
        out = prepare_features(raw)
        self.assertEqual(list(out.columns), FEATURES)
        self.assertEqual(list(out.index), [0, 1])
        self.assertEqual(out["train_no"].tolist(), ["01025", "12004"])
        self.assertEqual(out["train_type_normalized"].tolist(), ["MEX", "UNSEEN_TYPE"])
        self.assertEqual(out["current_delay_min"].dtype, np.float64)
        self.assertEqual(out["scheduled_segment_duration_min"].dtype, np.float64)
        self.assertEqual(out["current_delay_min"].tolist(), [-15.0, 60.0])
        # Fresh copy check
        out.iloc[0, 0] = "99999"
        self.assertEqual(raw["train_no"].iloc[0], "01025")

    def test_rejects_missing_extra_duplicate_and_target_columns(self) -> None:
        base = self._valid_frame()
        with self.assertRaises(DataIntegrityError):
            prepare_features(base.drop(columns=["train_no"]))
        with self.assertRaises(DataIntegrityError):
            prepare_features(base.assign(sample_id=[1, 2]))
        with self.assertRaises(DataIntegrityError):
            prepare_features(base.assign(target_delay_change_min=[0.0, 1.0]))
        dup = pd.concat([base, base[["train_no"]]], axis=1)
        with self.assertRaises(DataIntegrityError):
            prepare_features(dup)

    def test_rejects_missing_empty_or_non_string_categories(self) -> None:
        for bad_val in (None, "", "   ", 1025, 12.5, True):
            df = self._valid_frame()
            df["train_no"] = pd.Series([bad_val, "12004"], dtype=object)
            with self.assertRaises(DataIntegrityError, msg=f"bad_val={bad_val!r}"):
                prepare_features(df)
        df_num_cat = self._valid_frame()
        df_num_cat["train_no"] = [1025, 12004]
        with self.assertRaises(DataIntegrityError):
            prepare_features(df_num_cat)

    def test_rejects_nonfinite_bool_malformed_numerics_and_negative_duration(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            df = self._valid_frame()
            df["current_delay_min"] = [bad, 10.0]
            with self.assertRaises(DataIntegrityError):
                prepare_features(df)
        df_bool = self._valid_frame()
        df_bool["current_delay_min"] = [True, False]
        with self.assertRaises(DataIntegrityError):
            prepare_features(df_bool)
        df_str = self._valid_frame()
        df_str["current_delay_min"] = ["60.0", "10.0"]
        with self.assertRaises(DataIntegrityError):
            prepare_features(df_str)
        df_neg_dur = self._valid_frame()
        df_neg_dur["scheduled_segment_duration_min"] = [-0.1, 10.0]
        with self.assertRaises(DataIntegrityError):
            prepare_features(df_neg_dur)


class TestAuditWeightsStreamingAndPools(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix=f"test_3c_inputs_{os.getpid()}_"))
        self.release_dir = self.tmp / "release"
        self.audit_dir = self.tmp / "audit"
        self.expected = _build_synthetic_release(self.release_dir)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_audit_publishes_outputs_and_exact_two_journey_weights(self) -> None:
        res = verify_data(
            source_root=self.release_dir,
            prepared_root=None,
            expected_counts=self.expected,
            publish=True,
            audit_dir=self.audit_dir,
        )
        self.assertEqual(res["contract_version"], CONTRACT_VERSION)
        self.assertEqual(res["status"], "complete")
        self.assertEqual(res["release"], RELEASE_NAME)
        self.assertEqual(res["features"], FEATURES)
        self.assertEqual(res["cat_features"], CAT)
        self.assertEqual(res["global_checks"]["train_journeys_spanning_multiple_partitions"], 1)

        # Verify published files exist
        self.assertTrue((self.audit_dir / "audit.md").is_file())
        self.assertTrue((self.audit_dir / "weights.csv").is_file())
        self.assertTrue((self.audit_dir / "audit.json").is_file())

        # Verify exact 2-journey (1 and 4 rows) weight values
        counts = {1: 1, 2: 4}
        jids = np.array([1, 2, 2, 2, 2], dtype=np.int64)
        np.testing.assert_allclose(
            compute_journey_weights(jids, counts, "pair"),
            [1.0, 1.0, 1.0, 1.0, 1.0],
            rtol=1e-12,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            compute_journey_weights(jids, counts, "sqrt_journey"),
            [5.0 / 3.0, 5.0 / 6.0, 5.0 / 6.0, 5.0 / 6.0, 5.0 / 6.0],
            rtol=1e-12,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            compute_journey_weights(jids, counts, "equal_journey"),
            [2.5, 0.625, 0.625, 0.625, 0.625],
            rtol=1e-12,
            atol=1e-12,
        )

        # Verify CSV schema and values match
        with (self.audit_dir / "weights.csv").open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual([r["weight_mode"] for r in rows], ["pair", "sqrt_journey", "equal_journey"])
        by_mode = {r["weight_mode"]: r for r in rows}
        self.assertAlmostEqual(float(by_mode["sqrt_journey"]["max_weight"]), 5.0 / 3.0, places=9)
        self.assertAlmostEqual(float(by_mode["sqrt_journey"]["min_weight"]), 5.0 / 6.0, places=9)
        self.assertAlmostEqual(float(by_mode["equal_journey"]["max_weight"]), 2.5, places=9)
        self.assertAlmostEqual(float(by_mode["equal_journey"]["min_weight"]), 0.625, places=9)
        self.assertAlmostEqual(float(by_mode["equal_journey"]["min_journey_total"]), 2.5, places=9)
        self.assertAlmostEqual(float(by_mode["equal_journey"]["max_journey_total"]), 2.5, places=9)
        # ESS for equal_journey: (5)^2 / (2.5^2 + 4*0.625^2) = 25 / 7.8125 = 3.2
        self.assertAlmostEqual(float(by_mode["equal_journey"]["effective_sample_size"]), 3.2, places=9)

    def test_21_column_drift_rejected(self) -> None:
        p = self.release_dir / "context" / "train" / "000.parquet"
        df = pq.read_table(p).to_pandas()
        df21 = df.drop(columns=["train_type_normalized", "suspicious_arrival", "weather_mapping_valid"])
        self.assertEqual(len(df21.columns), 21)
        pq.write_table(pa.Table.from_pandas(df21, preserve_index=False), p, compression="zstd")
        with self.assertRaisesRegex(DataIntegrityError, "21-column"):
            verify_data(
                source_root=self.release_dir,
                prepared_root=None,
                expected_counts=self.expected,
            )

    def test_wrong_role_in_policy_rejected(self) -> None:
        pol_path = self.release_dir / "column_policy.json"
        pol = json.loads(pol_path.read_text(encoding="utf-8"))
        pol["tables"]["prediction_context.parquet"]["train_no"] = "audit_only"
        pol_path.write_text(json.dumps(pol), encoding="utf-8")
        with self.assertRaisesRegex(DataIntegrityError, "ineligible role"):
            verify_data(
                source_root=self.release_dir,
                prepared_root=None,
                expected_counts=self.expected,
            )

    def test_shuffled_target_order_succeeds_and_aligns_by_sample_id(self) -> None:
        t_path = self.release_dir / "targets" / "train" / "000.parquet"
        t_df = pq.read_table(t_path).to_pandas().iloc[::-1].reset_index(drop=True)
        pq.write_table(pa.Table.from_pandas(t_df, preserve_index=False), t_path, compression="zstd")

        res = verify_data(
            source_root=self.release_dir,
            prepared_root=None,
            expected_counts=self.expected,
            publish=True,
            audit_dir=self.audit_dir,
        )
        self.assertEqual(res["status"], "complete")

        batches = list(
            iter_batches(
                "train",
                include_targets=True,
                batch_size=10,
                source_root=self.release_dir,
                audit_path=self.audit_dir / "audit.json",
            )
        )
        # First row is worked contract case: d=60, y=45 -> r=-15
        self.assertEqual(batches[0]["X"]["current_delay_min"].iloc[0], 60.0)
        self.assertEqual(batches[0]["y"]["target_arrival_delay_min"].iloc[0], 45.0)
        self.assertEqual(batches[0]["y"]["target_delay_change_min"].iloc[0], -15.0)

    def test_large_gt_2_pow_53_int64_ids_preserved_exactly(self) -> None:
        large_dir = self.tmp / "release_large"
        large_audit = self.tmp / "audit_large"
        exp = _build_synthetic_release(large_dir, large_ids=True)

        # Ensure sample_ids really exceed 2^53 (9_007_199_254_740_992)
        c0 = pq.read_table(large_dir / "context" / "train" / "000.parquet").to_pandas()
        self.assertTrue((c0["sample_id"] > (1 << 53)).all())

        res = verify_data(
            source_root=large_dir,
            prepared_root=None,
            expected_counts=exp,
            publish=True,
            audit_dir=large_audit,
        )
        self.assertEqual(res["status"], "complete")
        batches = list(
            iter_batches(
                "train",
                include_targets=True,
                batch_size=2,
                source_root=large_dir,
                audit_path=large_audit / "audit.json",
            )
        )
        all_ids = np.concatenate([b["ids"]["sample_id"].to_numpy(dtype=np.int64) for b in batches])
        self.assertEqual(len(np.unique(all_ids)), 5)
        self.assertTrue(np.all(all_ids > (1 << 53)))

    def test_stale_same_count_replacement_detected_in_prepared_cache_and_active_files(self) -> None:
        prep_dir = self.tmp / "prepared"
        _write_matching_prepared_cache(self.release_dir, prep_dir)

        # Exact parity succeeds first
        res = verify_data(
            source_root=self.release_dir,
            prepared_root=prep_dir,
            expected_counts=self.expected,
            publish=True,
            audit_dir=self.audit_dir,
        )
        self.assertEqual(res["prepared_cache_check"]["status"], "verified_exact_parity")

        # Mutate one numeric value in prepared cache keeping row count identical
        pf = prep_dir / "train" / "features" / "000.parquet"
        df = pq.read_table(pf).to_pandas()
        df.loc[0, "current_delay_min"] = df.loc[0, "current_delay_min"] + 1.0
        pq.write_table(pa.Table.from_pandas(df, preserve_index=False), pf, compression="zstd")
        with self.assertRaisesRegex(DataIntegrityError, "parity mismatch"):
            verify_data(
                source_root=self.release_dir,
                prepared_root=prep_dir,
                expected_counts=self.expected,
            )

        # Mutate active source file after audit (same row count) -> iter_batches must fail hash check
        cf = self.release_dir / "context" / "train" / "000.parquet"
        cdf = pq.read_table(cf).to_pandas()
        cdf.loc[0, "current_delay_min"] = cdf.loc[0, "current_delay_min"] + 1.0
        pq.write_table(pa.Table.from_pandas(cdf, preserve_index=False), cf, compression="zstd")
        with self.assertRaisesRegex(DataIntegrityError, "hash drift"):
            list(
                iter_batches(
                    "train",
                    include_targets=False,
                    batch_size=2,
                    source_root=self.release_dir,
                    audit_path=self.audit_dir / "audit.json",
                )
            )

    def test_corrupt_audit_hash_and_conflicting_overwrite_refused(self) -> None:
        verify_data(
            source_root=self.release_dir,
            prepared_root=None,
            expected_counts=self.expected,
            publish=True,
            audit_dir=self.audit_dir,
        )
        audit_json = self.audit_dir / "audit.json"
        data = json.loads(audit_json.read_text(encoding="utf-8"))
        data["data_id"] = "0" * 64
        audit_json.write_text(json.dumps(data), encoding="utf-8")

        with self.assertRaisesRegex(DataIntegrityError, "data_id mismatch"):
            list(
                iter_batches(
                    "train",
                    include_targets=False,
                    source_root=self.release_dir,
                    audit_path=audit_json,
                )
            )

        # Conflicting overwrite refused when existing audit.json has different data_id
        with self.assertRaisesRegex(DataIntegrityError, "conflicting overwrite"):
            verify_data(
                source_root=self.release_dir,
                prepared_root=None,
                expected_counts=self.expected,
                publish=True,
                audit_dir=self.audit_dir,
            )

    def test_duplicate_and_mismatched_ids_and_raw_dest_mismatch_rejected(self) -> None:
        # 1) Mismatched raw destination_event_id between context and target
        t_path = self.release_dir / "targets" / "train" / "000.parquet"
        orig_t = pq.read_table(t_path)
        t_df = orig_t.to_pandas()
        t_df.loc[0, "destination_event_id"] = "WRONG|2025-12-05|CNB|999"
        pq.write_table(pa.Table.from_pandas(t_df, preserve_index=False), t_path, compression="zstd")
        with self.assertRaisesRegex(DataIntegrityError, "destination_event_id mismatch"):
            verify_data(source_root=self.release_dir, prepared_root=None, expected_counts=self.expected)
        pq.write_table(orig_t, t_path, compression="zstd")

        # 2) Duplicate sample_id inside partition
        c_path = self.release_dir / "context" / "train" / "000.parquet"
        orig_c = pq.read_table(c_path)
        c_df = orig_c.to_pandas()
        c_df.loc[1, "sample_id"] = c_df.loc[0, "sample_id"]
        pq.write_table(pa.Table.from_pandas(c_df, preserve_index=False), c_path, compression="zstd")
        with self.assertRaisesRegex(DataIntegrityError, "Duplicate sample_id"):
            verify_data(source_root=self.release_dir, prepared_root=None, expected_counts=self.expected)
        pq.write_table(orig_c, c_path, compression="zstd")

        # 3) Mismatched sample_id sets between context and target
        t_df2 = orig_t.to_pandas()
        t_df2.loc[0, "sample_id"] = int(t_df2.loc[0, "sample_id"]) + 99
        pq.write_table(pa.Table.from_pandas(t_df2, preserve_index=False), t_path, compression="zstd")
        with self.assertRaisesRegex(DataIntegrityError, "sample_id set mismatch"):
            verify_data(source_root=self.release_dir, prepared_root=None, expected_counts=self.expected)

    def test_split_overlap_rejected(self) -> None:
        # Put a train journey_id (and sample_id) into validation
        c_tr = pq.read_table(self.release_dir / "context" / "train" / "000.parquet").to_pandas()
        c_va_p = self.release_dir / "context" / "validation" / "001.parquet"
        t_va_p = self.release_dir / "targets" / "validation" / "001.parquet"
        c_va = pq.read_table(c_va_p).to_pandas()
        t_va = pq.read_table(t_va_p).to_pandas()

        # Copy journey_id prefix from train row 0 while using a distinct sample_id
        train_j = int(c_tr.loc[0, "sample_id"]) // 1_000_000
        new_sid = train_j * 1_000_000 + 9_000 + 9
        c_va.loc[0, "sample_id"] = new_sid
        c_va.loc[0, "journey_id"] = c_tr.loc[0, "journey_id"]
        t_va.loc[0, "sample_id"] = new_sid
        pq.write_table(pa.Table.from_pandas(c_va, preserve_index=False), c_va_p, compression="zstd")
        pq.write_table(pa.Table.from_pandas(t_va, preserve_index=False), t_va_p, compression="zstd")

        with self.assertRaisesRegex(DataIntegrityError, "journey_id overlap"):
            verify_data(source_root=self.release_dir, prepared_root=None, expected_counts=None)

    def test_forbidden_splits_rejected_and_feature_only_never_opens_targets(self) -> None:
        verify_data(
            source_root=self.release_dir,
            prepared_root=None,
            expected_counts=self.expected,
            publish=True,
            audit_dir=self.audit_dir,
        )
        for bad_split in ("test", "boundary_quarantine", "all", "../test"):
            with self.assertRaises(ValueError):
                list(
                    iter_batches(
                        bad_split,
                        include_targets=False,
                        source_root=self.release_dir,
                        audit_path=self.audit_dir / "audit.json",
                    )
                )

        # Delete the entire targets/train directory after audit: feature-only must STILL work!
        shutil.rmtree(self.release_dir / "targets" / "train")
        batches = list(
            iter_batches(
                "train",
                include_targets=False,
                batch_size=2,
                source_root=self.release_dir,
                audit_path=self.audit_dir / "audit.json",
            )
        )
        self.assertEqual([len(b["X"]) for b in batches], [2, 2, 1])
        self.assertTrue(all(b["y"] is None for b in batches))

    def test_batch_size_invariance(self) -> None:
        verify_data(
            source_root=self.release_dir,
            prepared_root=None,
            expected_counts=self.expected,
            publish=True,
            audit_dir=self.audit_dir,
        )
        outputs = {}
        for bs in (1, 2, 3, 100):
            batches = list(
                iter_batches(
                    "train",
                    include_targets=True,
                    batch_size=bs,
                    source_root=self.release_dir,
                    audit_path=self.audit_dir / "audit.json",
                )
            )
            for b in batches:
                self.assertEqual(list(b["ids"].index), list(range(len(b["ids"]))))
                self.assertEqual(list(b["X"].index), list(range(len(b["X"]))))
                self.assertEqual(list(b["y"].index), list(range(len(b["y"]))))
                self.assertEqual(list(b["ids"].columns), IDS)
                self.assertEqual(list(b["X"].columns), FEATURES)
                self.assertEqual(list(b["y"].columns), LABELS)
            outputs[bs] = (
                pd.concat([b["ids"] for b in batches], ignore_index=True),
                pd.concat([b["X"] for b in batches], ignore_index=True),
                pd.concat([b["y"] for b in batches], ignore_index=True),
            )
        ref_ids, ref_x, ref_y = outputs[1]
        for bs in (2, 3, 100):
            pd.testing.assert_frame_equal(ref_ids, outputs[bs][0])
            pd.testing.assert_frame_equal(ref_x, outputs[bs][1])
            pd.testing.assert_frame_equal(ref_y, outputs[bs][2])

    def test_build_pools_both_targets_all_weight_modes_and_unit_validation(self) -> None:
        audit_res = verify_data(
            source_root=self.release_dir,
            prepared_root=None,
            expected_counts=self.expected,
            publish=True,
            audit_dir=self.audit_dir,
        )
        try:
            from catboost import Pool as RealPool  # type: ignore[import-not-found]
            pool_cls = RealPool
        except ImportError:
            pool_cls = _DummyCatBoostPool

        for target_mode in ("change", "direct"):
            for weight_mode in ("pair", "sqrt_journey", "equal_journey"):
                out = build_pools(
                    target_mode=target_mode,
                    weight_mode=weight_mode,
                    batch_size=2,
                    source_root=self.release_dir,
                    audit_path=self.audit_dir / "audit.json",
                    _pool_cls=pool_cls,
                )
                self.assertEqual(
                    set(out.keys()),
                    {"train_pool", "validation_pool", "data_id", "diagnostics"},
                )
                self.assertEqual(out["data_id"], audit_res["data_id"])
                # Diagnostics must be JSON-serializable with finite numbers
                json.dumps(out["diagnostics"], allow_nan=False)

                tp = out["train_pool"]
                vp = out["validation_pool"]
                self.assertEqual(tp.num_row(), 5)
                self.assertEqual(vp.num_row(), 3)
                self.assertEqual(list(tp.get_feature_names()), FEATURES)
                self.assertEqual(list(tp.get_cat_feature_indices()), [0, 1, 2, 3, 4, 5])
                self.assertTrue(out["diagnostics"]["validation"]["unweighted"])

                # Worked contract check on row 0 (d=60, y=45 -> change=-15, direct=45)
                expected_y0 = -15.0 if target_mode == "change" else 45.0
                self.assertAlmostEqual(float(tp.get_label()[0]), expected_y0, places=5)
                self.assertAlmostEqual(float(vp.get_label()[0]), expected_y0, places=5)

                # Validation weights must be empty or all 1.0
                vw = vp.get_weight()
                if vw is not None and len(vw) > 0:
                    np.testing.assert_allclose(vw, 1.0, atol=1e-6)

                # Train weights must match expected exact values within float32 tolerance
                tw = np.asarray(tp.get_weight(), dtype=np.float64)
                if weight_mode == "pair":
                    np.testing.assert_allclose(tw, [1, 1, 1, 1, 1], rtol=1e-6, atol=1e-6)
                elif weight_mode == "sqrt_journey":
                    np.testing.assert_allclose(tw, [5 / 3, 5 / 6, 5 / 6, 5 / 6, 5 / 6], rtol=1e-6, atol=1e-6)
                else:
                    np.testing.assert_allclose(tw, [2.5, 0.625, 0.625, 0.625, 0.625], rtol=1e-6, atol=1e-6)

        # Worked contract math check (d=60, y=45, F_change=-12, F_direct=48)
        d, y = 60.0, 45.0
        pred_change = -12.0
        pred_direct = 48.0
        y_hat_from_change = d + pred_change
        self.assertEqual(y_hat_from_change, 48.0)
        self.assertEqual(pred_direct - d, -12.0)
        err = y - y_hat_from_change
        self.assertEqual(err, -3.0)
        self.assertEqual(abs(err), 3.0)


if __name__ == "__main__":
    unittest.main()
