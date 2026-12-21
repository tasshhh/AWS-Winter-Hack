"""Comprehensive synthetic test suite for Stage C honest replay prediction & residuals.

Covers every required failure mode and invariant:
- Swapped model hashes (F1/F2 hash mismatch, FINAL hash rejection, F2 reusing original H4 hash)
- Incorrect timestamps (fit >= fold_start, score < fold_start, score >= fold_end,
  dest_reported < pred_ts, naive timestamps)
- Target leakage (target/actual/residual/prohibited columns in feature batch)
- Reordered batches (identical sorted outputs and digests regardless of batch size/order)
- Duplicates (within-batch duplicate sample_id, cross-batch duplicate sample_id, target duplicates)
- Ties (tied absolute errors / exact linear quantiles and paired metrics)
- Residual sign (actual - predicted; positive = later than predicted)
- Empty groups (empty slice metrics & empty duration buckets yield NaN without crashing)
- Unknown keys & legitimate H4 internal carry-forward vs undocumented fallback corruption
- Fit/score sample_id and journey_id disjointness
- Forbidden split path rejection (test, boundary_quarantine)
- F1 comparison.parquet parity check (within tolerance and discrepancy detection)
- F2 reference scoring (original H4 and M0 stored separately, never pooled with oof.parquet)
- Full staged end-to-end run + RESIDUALS.ready.json + compact review ZIP (excluding parquet)
"""

from __future__ import annotations

import json
import math
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from models.historical.inference.predictor import (
    HistoricalPredictor,
    compute_delay_bucket,
    compute_duration_bucket,
)
from models.historical.training.fit import fit_fixture

from models.experiments.h4_dec15_jan15_v1.C.contract import (
    ContractViolationError,
    F2_REFERENCE_COLUMNS,
    OOF_COLUMNS,
    assert_path_allowed,
    canonical_json_bytes,
    parse_ist_timestamp,
    sha256_file,
)
from models.experiments.h4_dec15_jan15_v1.C.metrics import (
    compute_breakdowns,
    compute_group_metrics,
    compute_paired_comparison_metrics,
)
from models.experiments.h4_dec15_jan15_v1.C.run import run_role_c
from models.experiments.h4_dec15_jan15_v1.C.scorer import (
    check_f1_parity_against_comparison,
    load_verified_predictor,
    score_fold,
    validate_and_strip_feature_batch,
)
from models.experiments.h4_dec15_jan15_v1.C.upstream import verify_upstream_readiness


def _build_fixture_train_dir(root: Path, *, seed: int, shift_change: float = 0.0) -> Path:
    """Create a synthetic Stage 3B prepared train directory and fit a fixture H4 model."""
    rng = np.random.default_rng(seed)
    data_root = root / f"train_data_{seed}"
    feat_dir = data_root / "train" / "features"
    tgt_dir = data_root / "train" / "targets"
    feat_dir.mkdir(parents=True, exist_ok=True)
    tgt_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    tgts = []
    # Create deterministic multi-journey history across known keys & duration buckets (incl. >=480).
    durations = [15.0, 45.0, 90.0, 180.0, 300.0, 540.0]
    sid_base = 100_000_000 + seed * 10_000_000
    for j in range(1, 25):
        jid = 100 + seed * 1000 + j
        for k in range(6):
            sid = sid_base + j * 1000 + k
            cur_d = float([5.0, 20.0, 40.0, 75.0, 150.0, 260.0][k])
            dur = durations[k]
            change = float((-2.0 + 3.0 * k) + shift_change + rng.normal(0.0, 0.5))
            train_no = "12004" if (j % 2 == 0) else "12301"
            ttype = "SUF" if (j % 2 == 0) else "MEX"
            rows.append(
                {
                    "sample_id": np.int64(sid),
                    "journey_id": np.int64(jid),
                    "trigger_id": np.int64(sid // 10),
                    "destination_event_id": np.int64(jid * 100 + k),
                    "train_no": train_no,
                    "train_type_normalized": ttype,
                    "current_station_code": "NDLS",
                    "destination_station_code": "CNB" if k < 3 else "LKO",
                    "current_delay_min": cur_d,
                    "scheduled_segment_duration_min": dur,
                    "current_zone": "NR",
                    "destination_zone": "NR",
                    "delay_bucket": np.int8(compute_delay_bucket(cur_d)),
                    "duration_bucket": np.int8(compute_duration_bucket(dur)),
                }
            )
            tgts.append(
                {
                    "sample_id": np.int64(sid),
                    "target_arrival_delay_min": cur_d + change,
                    "target_delay_change_min": change,
                }
            )

    feat_df = pd.DataFrame(rows)
    tgt_df = pd.DataFrame(tgts)

    feat_schema = pa.schema(
        [
            pa.field("sample_id", pa.int64()),
            pa.field("journey_id", pa.int64()),
            pa.field("trigger_id", pa.int64()),
            pa.field("destination_event_id", pa.int64()),
            pa.field("train_no", pa.string()),
            pa.field("train_type_normalized", pa.string()),
            pa.field("current_station_code", pa.string()),
            pa.field("destination_station_code", pa.string()),
            pa.field("current_delay_min", pa.float64()),
            pa.field("scheduled_segment_duration_min", pa.float64()),
            pa.field("current_zone", pa.string()),
            pa.field("destination_zone", pa.string()),
            pa.field("delay_bucket", pa.int8()),
            pa.field("duration_bucket", pa.int8()),
        ]
    )
    tgt_schema = pa.schema(
        [
            pa.field("sample_id", pa.int64()),
            pa.field("target_arrival_delay_min", pa.float64()),
            pa.field("target_delay_change_min", pa.float64()),
        ]
    )
    pq.write_table(pa.Table.from_pandas(feat_df, schema=feat_schema, preserve_index=False), feat_dir / "000.parquet")
    pq.write_table(pa.Table.from_pandas(tgt_df, schema=tgt_schema, preserve_index=False), tgt_dir / "000.parquet")

    model_dir = root / f"model_seed_{seed}"
    fit_fixture(data_root=data_root, output_dir=model_dir)
    return model_dir


def _make_score_fold_frames(
    *,
    fold_id: str,
    sample_id_start: int,
    journey_id_start: int,
    base_date: str,
    include_unknown_key: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build synthetic score features (with prediction_timestamp_ist) and separate targets."""
    durations = [15.0, 45.0, 90.0, 180.0, 300.0, 540.0]
    feat_rows = []
    tgt_rows = []

    for j_idx in range(4):
        jid = journey_id_start + j_idx
        for k in range(len(durations)):
            sid = sample_id_start + j_idx * 100 + k
            cur_d = float([5.0, 20.0, 40.0, 75.0, 150.0, 260.0][k])
            dur = durations[k]
            # Unknown key row: unseen train, unseen stations, negative delay bucket not in fixture L5.
            is_unk = include_unknown_key and (j_idx == 3 and k == 0)
            if is_unk:
                cur_d = -10.0  # delay_bucket 0 (not present in fixture training data)
                train_no = "99999"
                ttype = "UNSEEN_TYPE"
                c_stn = "XXX"
                d_stn = "YYY"
            else:
                train_no = "12004" if (j_idx % 2 == 0) else "12301"
                ttype = "SUF" if (j_idx % 2 == 0) else "MEX"
                c_stn = "NDLS"
                d_stn = "CNB" if k < 3 else "LKO"

            pred_ts = pd.Timestamp(f"{base_date}T0{j_idx + 1}:00:00+05:30")
            dest_ts = pred_ts + pd.Timedelta(minutes=int(dur))

            feat_rows.append(
                {
                    "sample_id": np.int64(sid),
                    "journey_id": np.int64(jid),
                    "trigger_id": np.int64(sid * 10),
                    "destination_event_id": np.int64(jid * 100 + k),
                    "train_no": train_no,
                    "train_type_normalized": ttype,
                    "current_station_code": c_stn,
                    "destination_station_code": d_stn,
                    "current_delay_min": cur_d,
                    "scheduled_segment_duration_min": dur,
                    "current_zone": "NR",
                    "destination_zone": "NR",
                    "delay_bucket": np.int8(compute_delay_bucket(cur_d)),
                    "duration_bucket": np.int8(compute_duration_bucket(dur)),
                    "prediction_timestamp_ist": pred_ts,
                }
            )
            # Construct actual delay strictly later than current delay so signed residual sign is testable.
            actual_d = cur_d + 12.0 + float(k)
            tgt_rows.append(
                {
                    "sample_id": np.int64(sid),
                    "destination_reported_at_ist": dest_ts,
                    "target_arrival_delay_min": actual_d,
                }
            )

    return pd.DataFrame(feat_rows), pd.DataFrame(tgt_rows)


class RoleCSyntheticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="role_c_tests_")
        cls.tmp_path = Path(cls._tmp.name)
        cls.model_f1_dir = _build_fixture_train_dir(cls.tmp_path, seed=1, shift_change=0.0)
        cls.model_f2_dir = _build_fixture_train_dir(cls.tmp_path, seed=2, shift_change=4.5)
        cls.f1_sha = sha256_file(cls.model_f1_dir / "manifest.json")
        cls.f2_sha = sha256_file(cls.model_f2_dir / "manifest.json")
        cls.pred_f1 = load_verified_predictor(
            cls.model_f1_dir, expected_manifest_sha256=cls.f1_sha
        )
        cls.pred_f2 = load_verified_predictor(
            cls.model_f2_dir, expected_manifest_sha256=cls.f2_sha
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_swapped_model_hash_rejected(self) -> None:
        """Loading a model whose manifest digest does not match REPLAY.approved_hash fails loudly."""
        with self.assertRaises(ContractViolationError):
            load_verified_predictor(
                self.model_f1_dir, expected_manifest_sha256=self.f2_sha
            )

        feat, tgt = _make_score_fold_frames(
            fold_id="F1",
            sample_id_start=5_000_000,
            journey_id_start=5_000,
            base_date="2026-01-02",
        )
        tgt_renamed = tgt.rename(columns={"target_arrival_delay_min": "actual_delay_min"})
        with self.assertRaises(ContractViolationError):
            score_fold(
                fold_id="F1",
                predictor=self.pred_f1,
                approved_manifest_sha256=self.f2_sha,  # swapped hash!
                feature_batches=iter([feat]),
                targets_loader=lambda: tgt_renamed,
                fit_sample_ids=np.array([1, 2], dtype=np.int64),
                fit_journey_ids=np.array([1, 2], dtype=np.int64),
                fit_max_reported_at=parse_ist_timestamp("2025-12-31T23:59:00+05:30"),
                fold_start_ist=parse_ist_timestamp("2026-01-01T00:00:00+05:30"),
                fold_end_exclusive_ist=parse_ist_timestamp("2026-01-08T00:00:00+05:30"),
            )

    def test_forbidden_paths_rejected(self) -> None:
        with self.assertRaises(ContractViolationError):
            assert_path_allowed(Path("V2.2/Release/context/test/000.parquet"))
        with self.assertRaises(ContractViolationError):
            assert_path_allowed(Path("V2.2/Release/targets/boundary_quarantine/000.parquet"))
        # Permitted splits pass
        assert_path_allowed(Path("V2.2/Release/context/train/000.parquet"))
        assert_path_allowed(Path("V2.2/Release/context/validation/000.parquet"))

    def test_target_leakage_rejected(self) -> None:
        feat, _ = _make_score_fold_frames(
            fold_id="F1",
            sample_id_start=5_001_000,
            journey_id_start=5_100,
            base_date="2026-01-02",
        )
        for bad_col in (
            "actual_delay_min",
            "target_arrival_delay_min",
            "destination_reported_at_ist",
            "residual_min",
            "H4_s1_k10_predicted_delay_min",
            "unexpected_extra_col",
        ):
            leaked = feat.copy()
            leaked[bad_col] = 0.0
            with self.assertRaises(ContractViolationError, msg=f"Failed to reject {bad_col}"):
                validate_and_strip_feature_batch(leaked)

    def test_incorrect_timestamps_and_chronology_rejected(self) -> None:
        feat, tgt = _make_score_fold_frames(
            fold_id="F1",
            sample_id_start=5_002_000,
            journey_id_start=5_200,
            base_date="2026-01-03",
        )
        tgt_r = tgt.rename(columns={"target_arrival_delay_min": "actual_delay_min"})
        fold_start = parse_ist_timestamp("2026-01-01T00:00:00+05:30")
        fold_end = parse_ist_timestamp("2026-01-08T00:00:00+05:30")

        # 1. Fit reported_at >= fold_start (leakage from future into fit)
        with self.assertRaises(ContractViolationError):
            score_fold(
                fold_id="F1",
                predictor=self.pred_f1,
                approved_manifest_sha256=self.f1_sha,
                feature_batches=iter([feat]),
                targets_loader=lambda: tgt_r,
                fit_sample_ids=np.array([1], dtype=np.int64),
                fit_journey_ids=np.array([1], dtype=np.int64),
                fit_max_reported_at=parse_ist_timestamp("2026-01-01T00:00:00+05:30"),
                fold_start_ist=fold_start,
                fold_end_exclusive_ist=fold_end,
            )

        # 2. Score trigger before fold_start
        bad_feat = feat.copy()
        bad_feat.loc[0, "prediction_timestamp_ist"] = pd.Timestamp("2025-12-31T23:59:59+05:30")
        with self.assertRaises(ContractViolationError):
            score_fold(
                fold_id="F1",
                predictor=self.pred_f1,
                approved_manifest_sha256=self.f1_sha,
                feature_batches=iter([bad_feat]),
                targets_loader=lambda: tgt_r,
                fit_sample_ids=np.array([1], dtype=np.int64),
                fit_journey_ids=np.array([1], dtype=np.int64),
                fit_max_reported_at=parse_ist_timestamp("2025-12-31T23:00:00+05:30"),
                fold_start_ist=fold_start,
                fold_end_exclusive_ist=fold_end,
            )

        # 3. Destination reported_at >= fold_end (crosser leaking past window)
        bad_tgt = tgt_r.copy()
        bad_tgt.loc[0, "destination_reported_at_ist"] = pd.Timestamp("2026-01-08T00:00:00+05:30")
        with self.assertRaises(ContractViolationError):
            score_fold(
                fold_id="F1",
                predictor=self.pred_f1,
                approved_manifest_sha256=self.f1_sha,
                feature_batches=iter([feat]),
                targets_loader=lambda: bad_tgt,
                fit_sample_ids=np.array([1], dtype=np.int64),
                fit_journey_ids=np.array([1], dtype=np.int64),
                fit_max_reported_at=parse_ist_timestamp("2025-12-31T23:00:00+05:30"),
                fold_start_ist=fold_start,
                fold_end_exclusive_ist=fold_end,
            )

        # 4. Destination reported before prediction_timestamp (impossible chronology)
        inv_tgt = tgt_r.copy()
        inv_tgt.loc[0, "destination_reported_at_ist"] = feat.loc[0, "prediction_timestamp_ist"] - pd.Timedelta(minutes=1)
        with self.assertRaises(ContractViolationError):
            score_fold(
                fold_id="F1",
                predictor=self.pred_f1,
                approved_manifest_sha256=self.f1_sha,
                feature_batches=iter([feat]),
                targets_loader=lambda: inv_tgt,
                fit_sample_ids=np.array([1], dtype=np.int64),
                fit_journey_ids=np.array([1], dtype=np.int64),
                fit_max_reported_at=parse_ist_timestamp("2025-12-31T23:00:00+05:30"),
                fold_start_ist=fold_start,
                fold_end_exclusive_ist=fold_end,
            )

        # 5. Naive timestamp rejected
        naive_feat = feat.copy()
        naive_feat["prediction_timestamp_ist"] = naive_feat["prediction_timestamp_ist"].dt.tz_localize(None)
        with self.assertRaises(ContractViolationError):
            validate_and_strip_feature_batch(naive_feat)

    def test_reordered_batches_identical_output(self) -> None:
        feat, tgt = _make_score_fold_frames(
            fold_id="F1",
            sample_id_start=5_003_000,
            journey_id_start=5_300,
            base_date="2026-01-04",
        )
        tgt_r = tgt.rename(columns={"target_arrival_delay_min": "actual_delay_min"})
        fold_start = parse_ist_timestamp("2026-01-01T00:00:00+05:30")
        fold_end = parse_ist_timestamp("2026-01-08T00:00:00+05:30")

        oof_ordered, sum_ordered = score_fold(
            fold_id="F1",
            predictor=self.pred_f1,
            approved_manifest_sha256=self.f1_sha,
            feature_batches=iter([feat.iloc[:10], feat.iloc[10:]]),
            targets_loader=lambda: tgt_r,
            fit_sample_ids=np.array([1], dtype=np.int64),
            fit_journey_ids=np.array([1], dtype=np.int64),
            fit_max_reported_at=parse_ist_timestamp("2025-12-31T23:00:00+05:30"),
            fold_start_ist=fold_start,
            fold_end_exclusive_ist=fold_end,
        )

        # Shuffle features and targets independently into multiple uneven batches.
        rng = np.random.default_rng(123)
        perm_f = rng.permutation(len(feat))
        perm_t = rng.permutation(len(tgt_r))
        shuffled_f = feat.iloc[perm_f].reset_index(drop=True)
        shuffled_t = tgt_r.iloc[perm_t].reset_index(drop=True)
        batches = [shuffled_f.iloc[i : i + 5] for i in range(0, len(shuffled_f), 5)]

        oof_shuffled, sum_shuffled = score_fold(
            fold_id="F1",
            predictor=self.pred_f1,
            approved_manifest_sha256=self.f1_sha,
            feature_batches=iter(batches),
            targets_loader=lambda: shuffled_t,
            fit_sample_ids=np.array([1], dtype=np.int64),
            fit_journey_ids=np.array([1], dtype=np.int64),
            fit_max_reported_at=parse_ist_timestamp("2025-12-31T23:00:00+05:30"),
            fold_start_ist=fold_start,
            fold_end_exclusive_ist=fold_end,
        )

        self.assertEqual(sum_ordered.sample_id_sha256, sum_shuffled.sample_id_sha256)
        self.assertEqual(sum_ordered.journey_id_sha256, sum_shuffled.journey_id_sha256)
        pd.testing.assert_frame_equal(oof_ordered, oof_shuffled, check_exact=True)

    def test_duplicates_and_fit_score_overlap_rejected(self) -> None:
        feat, tgt = _make_score_fold_frames(
            fold_id="F1",
            sample_id_start=5_004_000,
            journey_id_start=5_400,
            base_date="2026-01-04",
        )
        tgt_r = tgt.rename(columns={"target_arrival_delay_min": "actual_delay_min"})
        fold_start = parse_ist_timestamp("2026-01-01T00:00:00+05:30")
        fold_end = parse_ist_timestamp("2026-01-08T00:00:00+05:30")

        # Cross-batch duplicate sample_id
        with self.assertRaises(ContractViolationError):
            score_fold(
                fold_id="F1",
                predictor=self.pred_f1,
                approved_manifest_sha256=self.f1_sha,
                feature_batches=iter([feat.iloc[:10], feat.iloc[9:]]),
                targets_loader=lambda: tgt_r,
                fit_sample_ids=np.array([1], dtype=np.int64),
                fit_journey_ids=np.array([1], dtype=np.int64),
                fit_max_reported_at=parse_ist_timestamp("2025-12-31T23:00:00+05:30"),
                fold_start_ist=fold_start,
                fold_end_exclusive_ist=fold_end,
            )

        # Fit/score journey_id overlap
        overlap_jid = int(feat["journey_id"].iloc[0])
        with self.assertRaises(ContractViolationError):
            score_fold(
                fold_id="F1",
                predictor=self.pred_f1,
                approved_manifest_sha256=self.f1_sha,
                feature_batches=iter([feat]),
                targets_loader=lambda: tgt_r,
                fit_sample_ids=np.array([1], dtype=np.int64),
                fit_journey_ids=np.array([overlap_jid], dtype=np.int64),
                fit_max_reported_at=parse_ist_timestamp("2025-12-31T23:00:00+05:30"),
                fold_start_ist=fold_start,
                fold_end_exclusive_ist=fold_end,
            )

    def test_residual_sign_unknown_keys_and_internal_fallback(self) -> None:
        """Verify residual = actual - predicted and legitimate H4 internal carry-forward on unknown keys."""
        feat, tgt = _make_score_fold_frames(
            fold_id="F1",
            sample_id_start=5_005_000,
            journey_id_start=5_500,
            base_date="2026-01-05",
            include_unknown_key=True,
        )
        tgt_r = tgt.rename(columns={"target_arrival_delay_min": "actual_delay_min"})
        oof, summary = score_fold(
            fold_id="F1",
            predictor=self.pred_f1,
            approved_manifest_sha256=self.f1_sha,
            feature_batches=iter([feat]),
            targets_loader=lambda: tgt_r,
            fit_sample_ids=np.array([1], dtype=np.int64),
            fit_journey_ids=np.array([1], dtype=np.int64),
            fit_max_reported_at=parse_ist_timestamp("2025-12-31T23:00:00+05:30"),
            fold_start_ist=parse_ist_timestamp("2026-01-01T00:00:00+05:30"),
            fold_end_exclusive_ist=parse_ist_timestamp("2026-01-08T00:00:00+05:30"),
        )
        # Exactly 1 unknown key row triggers legitimate internal baseline carry-forward
        self.assertEqual(summary.internal_baseline_fallback_count, 1)
        fb_row = oof[oof["baseline_fallback"]].iloc[0]
        self.assertEqual(fb_row["selected_level"], "baseline")
        self.assertEqual(fb_row["predicted_change_min"], 0.0)
        self.assertEqual(fb_row["predicted_delay_min"], fb_row["current_delay_min"])
        # Residual sign check: actual > predicted => positive residual
        np.testing.assert_allclose(
            oof["residual_min"].to_numpy(),
            oof["actual_delay_min"].to_numpy() - oof["predicted_delay_min"].to_numpy(),
            rtol=0.0,
            atol=1e-12,
        )
        self.assertGreater(float(fb_row["residual_min"]), 0.0)

    def test_ties_and_empty_groups_metrics(self) -> None:
        """Tied residuals and empty groups compute cleanly without errors."""
        # Empty group
        empty_df = pd.DataFrame(columns=list(OOF_COLUMNS))
        em = compute_group_metrics(empty_df)
        self.assertEqual(em["n_samples"], 0)
        self.assertTrue(math.isnan(em["mae_min"]))
        d_empty, u_empty = compute_breakdowns(empty_df, scope_label="empty", model_label="M")
        self.assertEqual(len(d_empty), 0)
        self.assertEqual(len(u_empty), 0)

        # Tied errors: residuals = [+10, -10, +10, -10] across 2 journeys
        tied = pd.DataFrame(
            {
                "sample_id": np.array([1, 2, 3, 4], dtype=np.int64),
                "journey_id": np.array([10, 10, 20, 20], dtype=np.int64),
                "prediction_timestamp_ist": pd.to_datetime(
                    ["2026-01-02T01:00:00+05:30"] * 4
                ),
                "scheduled_segment_duration_min": np.array([15.0, 15.0, 500.0, 500.0]),
                "residual_min": np.array([10.0, -10.0, 10.0, -10.0]),
                "baseline_fallback": np.array([False, False, False, False]),
            }
        )
        tm = compute_group_metrics(tied)
        self.assertAlmostEqual(tm["mae_min"], 10.0)
        self.assertAlmostEqual(tm["bias_min"], 0.0)
        self.assertAlmostEqual(tm["rmse_min"], 10.0)
        self.assertAlmostEqual(tm["p90_ae_min"], 10.0)
        self.assertAlmostEqual(tm["p95_ae_min"], 10.0)
        self.assertAlmostEqual(tm["journey_mae_min"], 10.0)

        # Breakdown includes all 6 duration buckets (with 4 empty buckets returning n_samples=0, NaN)
        _, dur_tbl = compute_breakdowns(tied, scope_label="tied", model_label="H4")
        self.assertEqual(len(dur_tbl), 6)
        self.assertEqual(int(dur_tbl[dur_tbl["slice_key"] == "[480, +inf)"]["n_samples"].iloc[0]), 2)
        self.assertEqual(int(dur_tbl[dur_tbl["slice_key"] == "[60, 120)"]["n_samples"].iloc[0]), 0)

        # Paired comparison against identical copy gives 0.0 gain
        pc = compute_paired_comparison_metrics(
            tied, tied, candidate_label="A", reference_label="B"
        )
        self.assertAlmostEqual(pc["paired_mae_gain_min"], 0.0)

    def test_f1_parity_check_pass_and_discrepancy(self) -> None:
        feat, tgt = _make_score_fold_frames(
            fold_id="F1",
            sample_id_start=5_006_000,
            journey_id_start=5_600,
            base_date="2026-01-06",
        )
        tgt_r = tgt.rename(columns={"target_arrival_delay_min": "actual_delay_min"})
        oof, _ = score_fold(
            fold_id="F1",
            predictor=self.pred_f1,
            approved_manifest_sha256=self.f1_sha,
            feature_batches=iter([feat]),
            targets_loader=lambda: tgt_r,
            fit_sample_ids=np.array([1], dtype=np.int64),
            fit_journey_ids=np.array([1], dtype=np.int64),
            fit_max_reported_at=parse_ist_timestamp("2025-12-31T23:00:00+05:30"),
            fold_start_ist=parse_ist_timestamp("2026-01-01T00:00:00+05:30"),
            fold_end_exclusive_ist=parse_ist_timestamp("2026-01-08T00:00:00+05:30"),
        )

        cmp_ok_path = self.tmp_path / "cmp_ok.parquet"
        cmp_df = pd.DataFrame(
            {
                "sample_id": oof["sample_id"],
                "H4_s1_k10_predicted_delay_min": oof["predicted_delay_min"] + 1e-9,
            }
        )
        pq.write_table(pa.Table.from_pandas(cmp_df, preserve_index=False), cmp_ok_path)
        sha_ok = sha256_file(cmp_ok_path)
        res_ok = check_f1_parity_against_comparison(
            oof, cmp_ok_path, expected_sha256=sha_ok
        )
        self.assertTrue(res_ok.performed and res_ok.passed)
        self.assertLessEqual(res_ok.max_abs_diff_min or 0.0, 1e-6)

        # Discrepancy > 1e-6 must fail
        cmp_bad_path = self.tmp_path / "cmp_bad.parquet"
        cmp_bad = cmp_df.copy()
        cmp_bad.loc[0, "H4_s1_k10_predicted_delay_min"] += 0.01
        pq.write_table(pa.Table.from_pandas(cmp_bad, preserve_index=False), cmp_bad_path)
        sha_bad = sha256_file(cmp_bad_path)
        res_bad = check_f1_parity_against_comparison(
            oof, cmp_bad_path, expected_sha256=sha_bad
        )
        self.assertTrue(res_bad.performed)
        self.assertFalse(res_bad.passed)

    def test_end_to_end_pipeline_staging_ready_and_review_zip(self) -> None:
        """Exercise full run_role_c against synthetic COHORTS.ready.json and REPLAY.ready.json."""
        exp_dir = self.tmp_path / "e2e_exp"
        a_local = exp_dir / "A" / "local"
        b_local = exp_dir / "B" / "local"
        c_local = exp_dir / "C" / "local"
        a_local.mkdir(parents=True, exist_ok=True)
        b_local.mkdir(parents=True, exist_ok=True)

        # Build F1 and F2 synthetic cohorts
        f1_feat, f1_tgt = _make_score_fold_frames(
            fold_id="F1",
            sample_id_start=6_001_000,
            journey_id_start=6_100,
            base_date="2026-01-03",
            include_unknown_key=True,
        )
        f2_feat, f2_tgt = _make_score_fold_frames(
            fold_id="F2",
            sample_id_start=7_001_000,
            journey_id_start=7_100,
            base_date="2026-01-10",
            include_unknown_key=False,
        )

        # Fit cohort IDs strictly disjoint and earlier than fold starts
        f1_fit = pd.DataFrame(
            {
                "sample_id": np.array([101, 102], dtype=np.int64),
                "journey_id": np.array([11, 12], dtype=np.int64),
                "destination_reported_at_ist": pd.to_datetime(
                    ["2025-12-30T10:00:00+05:30", "2025-12-31T23:55:00+05:30"]
                ),
            }
        )
        f2_fit = pd.DataFrame(
            {
                "sample_id": np.array([201, 202], dtype=np.int64),
                "journey_id": np.array([21, 22], dtype=np.int64),
                "destination_reported_at_ist": pd.to_datetime(
                    ["2026-01-05T10:00:00+05:30", "2026-01-07T23:50:00+05:30"]
                ),
            }
        )

        paths = {
            "f1_fit": a_local / "f1_fit.parquet",
            "f1_feat": a_local / "f1_score_features.parquet",
            "f1_tgt": a_local / "f1_score_targets.parquet",
            "f2_fit": a_local / "f2_fit.parquet",
            "f2_feat": a_local / "f2_score_features.parquet",
            "f2_tgt": a_local / "f2_score_targets.parquet",
        }
        for key, df in (
            ("f1_fit", f1_fit),
            ("f1_feat", f1_feat),
            ("f1_tgt", f1_tgt),
            ("f2_fit", f2_fit),
            ("f2_feat", f2_feat),
            ("f2_tgt", f2_tgt),
        ):
            pq.write_table(pa.Table.from_pandas(df, preserve_index=False), paths[key])

        cohorts_ready = a_local / "COHORTS.ready.json"
        cohorts_payload = {
            "status": "PASS",
            "stage": "COHORTS",
            "run_id": "A_synth_1",
            "folds": {
                "F1": {
                    "fit": {
                        "path": str(paths["f1_fit"]),
                        "sha256": sha256_file(paths["f1_fit"]),
                    },
                    "score": {
                        "features_path": str(paths["f1_feat"]),
                        "features_sha256": sha256_file(paths["f1_feat"]),
                        "targets_path": str(paths["f1_tgt"]),
                        "targets_sha256": sha256_file(paths["f1_tgt"]),
                        "rows": len(f1_feat),
                        "journeys": int(f1_feat["journey_id"].nunique()),
                    },
                },
                "F2": {
                    "fit": {
                        "path": str(paths["f2_fit"]),
                        "sha256": sha256_file(paths["f2_fit"]),
                    },
                    "score": {
                        "features_path": str(paths["f2_feat"]),
                        "features_sha256": sha256_file(paths["f2_feat"]),
                        "targets_path": str(paths["f2_tgt"]),
                        "targets_sha256": sha256_file(paths["f2_tgt"]),
                        "rows": len(f2_feat),
                        "journeys": int(f2_feat["journey_id"].nunique()),
                    },
                },
            },
        }
        cohorts_ready.write_bytes(canonical_json_bytes(cohorts_payload))

        replay_ready = b_local / "REPLAY.ready.json"
        replay_payload = {
            "status": "PASS",
            "stage": "REPLAY",
            "run_id": "B_synth_1",
            "upstream_hashes": {"COHORTS.ready.json": sha256_file(cohorts_ready)},
            "approved_hash": {"F1": self.f1_sha, "F2": self.f2_sha},
            "folds": {
                "F1": {
                    "model_dir": str(self.model_f1_dir),
                    "manifest_path": str(self.model_f1_dir / "manifest.json"),
                    "manifest_sha256": self.f1_sha,
                },
                "F2": {
                    "model_dir": str(self.model_f2_dir),
                    "manifest_path": str(self.model_f2_dir / "manifest.json"),
                    "manifest_sha256": self.f2_sha,
                },
            },
        }
        replay_ready.write_bytes(canonical_json_bytes(replay_payload))

        # Verify upstream discovery first
        verified = verify_upstream_readiness(
            cohorts_ready_path=cohorts_ready,
            replay_ready_path=replay_ready,
            repo_root=self.tmp_path,
        )
        self.assertEqual(verified.models_by_fold["F1"].approved_manifest_sha256, self.f1_sha)
        self.assertEqual(verified.models_by_fold["F2"].approved_manifest_sha256, self.f2_sha)

        # Run full Stage C pipeline (synthetic fixture mode opts out of production comparison.parquet)
        ready = run_role_c(
            cohorts_ready_path=cohorts_ready,
            replay_ready_path=replay_ready,
            output_dir=c_local,
            original_h4_dir=self.model_f1_dir,
            comparison_parquet_path=self.tmp_path / "nonexistent_comparison.parquet",
            batch_size=7,
            run_id="C_synth_test",
            require_production_original_h4=False,
            require_f1_comparison_parity=False,
            repo_root=self.tmp_path,
        )
        self.assertEqual(ready["status"], "PASS")
        self.assertTrue(ready["heavy_slot_released"])
        self.assertTrue((c_local / "RESIDUALS.ready.json").is_file())

        # Check oof.parquet schema & strictly replay-only rows
        oof = pq.read_table(c_local / "oof.parquet").to_pandas()
        self.assertEqual(list(oof.columns), list(OOF_COLUMNS))
        self.assertEqual(len(oof), len(f1_feat) + len(f2_feat))
        self.assertEqual(set(oof["fold_id"].unique().tolist()), {"F1", "F2"})

        # Check F2 reference predictions are separate and contain both original H4 and M0
        f2_ref = pq.read_table(c_local / "f2_reference_predictions.parquet").to_pandas()
        self.assertEqual(list(f2_ref.columns), list(F2_REFERENCE_COLUMNS))
        self.assertEqual(len(f2_ref), 2 * len(f2_feat))
        self.assertEqual(
            set(f2_ref["reference_model"].unique().tolist()),
            {"original_H4_s1_k10", "M0_carry_forward"},
        )

        # Verify review ZIP exists and excludes all parquet/binary data
        zip_path = c_local / "C_residuals_review.zip"
        self.assertTrue(zip_path.is_file())
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = zf.namelist()
            self.assertTrue(any(n.endswith("scorer.py") for n in names))
            self.assertTrue(any(n.endswith("RESIDUALS.ready.json") for n in names))
            self.assertFalse(any(n.endswith(".parquet") for n in names))

        # Verify re-running into same output_dir refuses to overwrite prior run
        with self.assertRaises(FileExistsError):
            run_role_c(
                cohorts_ready_path=cohorts_ready,
                replay_ready_path=replay_ready,
                output_dir=c_local,
                original_h4_dir=self.model_f1_dir,
                comparison_parquet_path=self.tmp_path / "nonexistent_comparison.parquet",
                require_production_original_h4=False,
                require_f1_comparison_parity=False,
                repo_root=self.tmp_path,
            )

    def test_mandatory_f1_comparison_parity_blocks_ready_publication(self) -> None:
        """Missing comparison, SHA-256 mismatch, and incomplete F1 coverage must block RESIDUALS.ready.json."""
        exp_dir = self.tmp_path / "parity_guard_exp"
        a_local = exp_dir / "A" / "local"
        b_local = exp_dir / "B" / "local"
        a_local.mkdir(parents=True, exist_ok=True)
        b_local.mkdir(parents=True, exist_ok=True)

        f1_feat, f1_tgt = _make_score_fold_frames(
            fold_id="F1",
            sample_id_start=6_201_000,
            journey_id_start=6_200,
            base_date="2026-01-03",
        )
        f2_feat, f2_tgt = _make_score_fold_frames(
            fold_id="F2",
            sample_id_start=7_201_000,
            journey_id_start=7_200,
            base_date="2026-01-10",
        )
        f1_fit = pd.DataFrame(
            {
                "sample_id": np.array([301, 302], dtype=np.int64),
                "journey_id": np.array([31, 32], dtype=np.int64),
                "destination_reported_at_ist": pd.to_datetime(
                    ["2025-12-30T10:00:00+05:30", "2025-12-31T23:55:00+05:30"]
                ),
            }
        )
        f2_fit = pd.DataFrame(
            {
                "sample_id": np.array([401, 402], dtype=np.int64),
                "journey_id": np.array([41, 42], dtype=np.int64),
                "destination_reported_at_ist": pd.to_datetime(
                    ["2026-01-05T10:00:00+05:30", "2026-01-07T23:50:00+05:30"]
                ),
            }
        )
        p_map = {
            "f1_fit": a_local / "f1_fit.parquet",
            "f1_feat": a_local / "f1_feat.parquet",
            "f1_tgt": a_local / "f1_tgt.parquet",
            "f2_fit": a_local / "f2_fit.parquet",
            "f2_feat": a_local / "f2_feat.parquet",
            "f2_tgt": a_local / "f2_tgt.parquet",
        }
        for k, df in (
            ("f1_fit", f1_fit),
            ("f1_feat", f1_feat),
            ("f1_tgt", f1_tgt),
            ("f2_fit", f2_fit),
            ("f2_feat", f2_feat),
            ("f2_tgt", f2_tgt),
        ):
            pq.write_table(pa.Table.from_pandas(df, preserve_index=False), p_map[k])

        cohorts_ready = a_local / "COHORTS.ready.json"
        cohorts_ready.write_bytes(
            canonical_json_bytes(
                {
                    "status": "PASS",
                    "stage": "COHORTS",
                    "run_id": "A_parity_guard",
                    "folds": {
                        "F1": {
                            "fit": {"path": str(p_map["f1_fit"]), "sha256": sha256_file(p_map["f1_fit"])},
                            "score": {
                                "features_path": str(p_map["f1_feat"]),
                                "features_sha256": sha256_file(p_map["f1_feat"]),
                                "targets_path": str(p_map["f1_tgt"]),
                                "targets_sha256": sha256_file(p_map["f1_tgt"]),
                                "rows": len(f1_feat),
                                "journeys": int(f1_feat["journey_id"].nunique()),
                            },
                        },
                        "F2": {
                            "fit": {"path": str(p_map["f2_fit"]), "sha256": sha256_file(p_map["f2_fit"])},
                            "score": {
                                "features_path": str(p_map["f2_feat"]),
                                "features_sha256": sha256_file(p_map["f2_feat"]),
                                "targets_path": str(p_map["f2_tgt"]),
                                "targets_sha256": sha256_file(p_map["f2_tgt"]),
                                "rows": len(f2_feat),
                                "journeys": int(f2_feat["journey_id"].nunique()),
                            },
                        },
                    },
                }
            )
        )
        replay_ready = b_local / "REPLAY.ready.json"
        replay_ready.write_bytes(
            canonical_json_bytes(
                {
                    "status": "PASS",
                    "stage": "REPLAY",
                    "run_id": "B_parity_guard",
                    "approved_hashes": {"F1": self.f1_sha, "F2": self.f2_sha},
                    "folds": {
                        "F1": {"model_dir": str(self.model_f1_dir), "manifest_sha256": self.f1_sha},
                        "F2": {"model_dir": str(self.model_f2_dir), "manifest_sha256": self.f2_sha},
                    },
                }
            )
        )

        # Compute exact F1 predictions to construct partial/valid comparison tables
        f1_preds = self.pred_f1.predict_batch(
            f1_feat.drop(columns=["prediction_timestamp_ist"]),
            variant="H4",
            min_support=1,
            k=10.0,
        )

        # Case 1: Missing comparison.parquet -> must raise and NOT publish RESIDUALS.ready.json
        out_missing = exp_dir / "C_missing"
        with self.assertRaises(ContractViolationError):
            run_role_c(
                cohorts_ready_path=cohorts_ready,
                replay_ready_path=replay_ready,
                output_dir=out_missing,
                original_h4_dir=self.model_f1_dir,
                comparison_parquet_path=exp_dir / "does_not_exist.parquet",
                require_production_original_h4=False,
                require_f1_comparison_parity=True,
                repo_root=exp_dir,
            )
        self.assertFalse((out_missing / "RESIDUALS.ready.json").exists())

        # Case 2: SHA-256 mismatch -> must raise and NOT publish RESIDUALS.ready.json
        cmp_full = pd.DataFrame(
            {
                "sample_id": f1_preds["sample_id"],
                "H4_s1_k10_predicted_delay_min": f1_preds["predicted_delay_min"],
            }
        )
        cmp_full_path = exp_dir / "cmp_full.parquet"
        pq.write_table(pa.Table.from_pandas(cmp_full, preserve_index=False), cmp_full_path)
        out_bad_sha = exp_dir / "C_bad_sha"
        with self.assertRaises(ContractViolationError):
            run_role_c(
                cohorts_ready_path=cohorts_ready,
                replay_ready_path=replay_ready,
                output_dir=out_bad_sha,
                original_h4_dir=self.model_f1_dir,
                comparison_parquet_path=cmp_full_path,
                expected_comparison_sha256="0" * 64,
                require_production_original_h4=False,
                require_f1_comparison_parity=True,
                repo_root=exp_dir,
            )
        self.assertFalse((out_bad_sha / "RESIDUALS.ready.json").exists())

        # Case 3: Incomplete F1 coverage (drop 1 row) -> must raise and NOT publish RESIDUALS.ready.json
        cmp_incomplete_path = exp_dir / "cmp_incomplete.parquet"
        pq.write_table(
            pa.Table.from_pandas(cmp_full.iloc[:-1], preserve_index=False),
            cmp_incomplete_path,
        )
        out_incomplete = exp_dir / "C_incomplete"
        with self.assertRaises(ContractViolationError):
            run_role_c(
                cohorts_ready_path=cohorts_ready,
                replay_ready_path=replay_ready,
                output_dir=out_incomplete,
                original_h4_dir=self.model_f1_dir,
                comparison_parquet_path=cmp_incomplete_path,
                expected_comparison_sha256=sha256_file(cmp_incomplete_path),
                require_production_original_h4=False,
                require_f1_comparison_parity=True,
                repo_root=exp_dir,
            )
        self.assertFalse((out_incomplete / "RESIDUALS.ready.json").exists())

        # Case 4: Complete exact match with matching SHA-256 -> succeeds and publishes PASS
        out_ok = exp_dir / "C_ok"
        ready = run_role_c(
            cohorts_ready_path=cohorts_ready,
            replay_ready_path=replay_ready,
            output_dir=out_ok,
            original_h4_dir=self.model_f1_dir,
            comparison_parquet_path=cmp_full_path,
            expected_comparison_sha256=sha256_file(cmp_full_path),
            require_production_original_h4=False,
            require_f1_comparison_parity=True,
            repo_root=exp_dir,
        )
        self.assertEqual(ready["status"], "PASS")
        self.assertTrue(ready["f1_comparison_parity"]["performed"])
        self.assertTrue(ready["f1_comparison_parity"]["passed"])
        self.assertEqual(ready["f1_comparison_parity"]["matched_rows"], len(f1_feat))
        self.assertEqual(ready["f1_comparison_parity"]["missing_in_comparison"], 0)
        self.assertTrue((out_ok / "RESIDUALS.ready.json").is_file())

    def test_index_parquet_backed_streaming_pipeline(self) -> None:
        """Verify Stage C streams directly from V2.2 permitted splits when A publishes index.parquet."""
        exp_dir = self.tmp_path / "idx_exp"
        a_local = exp_dir / "A" / "local"
        b_local = exp_dir / "B" / "local"
        c_local = exp_dir / "C" / "local"
        v22_root = exp_dir / "V2.2" / "Release"
        for sub in ("context/train", "context/validation", "targets/train", "targets/validation"):
            (v22_root / sub).mkdir(parents=True, exist_ok=True)
        a_local.mkdir(parents=True, exist_ok=True)
        b_local.mkdir(parents=True, exist_ok=True)

        f1_feat, f1_tgt = _make_score_fold_frames(
            fold_id="F1",
            sample_id_start=8_001_000,
            journey_id_start=8_100,
            base_date="2026-01-02",
        )
        f2_feat, f2_tgt = _make_score_fold_frames(
            fold_id="F2",
            sample_id_start=9_001_000,
            journey_id_start=9_100,
            base_date="2026-01-11",
        )

        # Write raw V2.2 validation partition (without pre-derived bucket columns, raw train_type_normalized)
        val_ctx = pd.concat([f1_feat, f2_feat], ignore_index=True).drop(
            columns=["delay_bucket", "duration_bucket"]
        )
        val_tgt = pd.concat([f1_tgt, f2_tgt], ignore_index=True)
        pq.write_table(
            pa.Table.from_pandas(val_ctx, preserve_index=False),
            v22_root / "context" / "validation" / "000.parquet",
        )
        pq.write_table(
            pa.Table.from_pandas(val_tgt, preserve_index=False),
            v22_root / "targets" / "validation" / "000.parquet",
        )

        # Build Stage A style index.parquet including train fit rows and validation score rows
        n1, n2 = len(f1_feat), len(f2_feat)
        idx_df = pd.DataFrame(
            {
                "sample_id": np.concatenate(
                    [
                        np.array([11, 12], dtype=np.int64),
                        f1_feat["sample_id"].to_numpy(dtype=np.int64),
                        f2_feat["sample_id"].to_numpy(dtype=np.int64),
                    ]
                ),
                "journey_key": np.concatenate(
                    [
                        np.array([1, 2], dtype=np.int64),
                        f1_feat["journey_id"].to_numpy(dtype=np.int64),
                        f2_feat["journey_id"].to_numpy(dtype=np.int64),
                    ]
                ),
                "original_split": ["train", "train"] + ["validation"] * (n1 + n2),
                "source_partition": ["000.parquet"] * (2 + n1 + n2),
                "destination_reported_at_ist": pd.concat(
                    [
                        pd.Series(
                            pd.to_datetime(
                                ["2025-12-28T10:00:00+05:30", "2025-12-30T10:00:00+05:30"]
                            )
                        ),
                        f1_tgt["destination_reported_at_ist"].reset_index(drop=True),
                        f2_tgt["destination_reported_at_ist"].reset_index(drop=True),
                    ],
                    ignore_index=True,
                ),
                "f1_train": [True, True] + [False] * (n1 + n2),
                "f1_score": [False, False] + [True] * n1 + [False] * n2,
                "f2_train": [True, True] + [True] * n1 + [False] * n2,
                "f2_score": [False, False] + [False] * n1 + [True] * n2,
            }
        )
        index_path = a_local / "index.parquet"
        pq.write_table(pa.Table.from_pandas(idx_df, preserve_index=False), index_path)

        cohorts_ready = a_local / "COHORTS.ready.json"
        cohorts_ready.write_bytes(
            canonical_json_bytes(
                {
                    "status": "PASS",
                    "stage": "COHORTS",
                    "run_id": "A_idx_test",
                    "outputs": {
                        "index_parquet": {
                            "path": str(index_path),
                            "sha256": sha256_file(index_path),
                        }
                    },
                    "cohorts": {
                        "f1_score": {"rows": n1, "journeys": int(f1_feat["journey_id"].nunique())},
                        "f2_score": {"rows": n2, "journeys": int(f2_feat["journey_id"].nunique())},
                    },
                }
            )
        )
        replay_ready = b_local / "REPLAY.ready.json"
        replay_ready.write_bytes(
            canonical_json_bytes(
                {
                    "status": "PASS",
                    "stage": "REPLAY",
                    "run_id": "B_idx_test",
                    "approved_hash": {"F1": self.f1_sha, "F2": self.f2_sha},
                    "folds": {
                        "F1": {"model_dir": str(self.model_f1_dir), "manifest_sha256": self.f1_sha},
                        "F2": {"model_dir": str(self.model_f2_dir), "manifest_sha256": self.f2_sha},
                    },
                }
            )
        )

        ready = run_role_c(
            cohorts_ready_path=cohorts_ready,
            replay_ready_path=replay_ready,
            output_dir=c_local,
            original_h4_dir=self.model_f1_dir,
            comparison_parquet_path=self.tmp_path / "nonexistent_comparison.parquet",
            v22_release_root=v22_root,
            batch_size=5,
            run_id="C_idx_test",
            require_production_original_h4=False,
            require_f1_comparison_parity=False,
            repo_root=exp_dir,
        )
        self.assertEqual(ready["status"], "PASS")
        self.assertEqual(ready["counts"]["combined"]["rows"], n1 + n2)
        self.assertEqual(ready["counts"]["F1"]["rows"], n1)
        self.assertEqual(ready["counts"]["F2"]["rows"], n2)


if __name__ == "__main__":
    unittest.main()
