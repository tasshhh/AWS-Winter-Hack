"""Unit and integration tests for Stage 3A deterministic persistence baseline."""

from __future__ import annotations

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

STAGE_DIR = Path(__file__).resolve().parents[1]
if str(STAGE_DIR) not in sys.path:
    sys.path.insert(0, str(STAGE_DIR))

from baseline import INPUT_FEATURE, PersistenceBaselineModel
from evaluate import (
    ACCURACY_THRESHOLDS_MIN,
    IntegrityError,
    _materialize_shard_from_stage2,
    assign_delay_buckets,
    assign_duration_buckets,
    compute_journey_equal_mae,
    compute_membership_fingerprint,
    compute_metrics_from_errors,
    evaluate_split,
    join_and_verify_context_target,
    run_evaluation,
)


def _write_stage2_release(
    release_dir: Path,
    stage2a_rows: list[dict],
    stage2b_rows: list[dict],
    stage2c_rows: list[dict] | None = None,
    shard_name: str = "000.parquet",
) -> None:
    (release_dir / "stage2a").mkdir(parents=True, exist_ok=True)
    (release_dir / "stage2b").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(stage2a_rows).to_parquet(release_dir / "stage2a" / shard_name, index=False)
    pd.DataFrame(stage2b_rows).to_parquet(release_dir / "stage2b" / shard_name, index=False)
    if stage2c_rows is not None:
        (release_dir / "stage2c").mkdir(parents=True, exist_ok=True)
        pd.DataFrame(stage2c_rows).to_parquet(
            release_dir / "stage2c" / "journeys.parquet", index=False
        )


def _write_context_targets_release(
    release_dir: Path,
    split_shards: dict[str, dict[str, tuple[pd.DataFrame, pd.DataFrame]]],
) -> None:
    for split, shards in split_shards.items():
        (release_dir / "context" / split).mkdir(parents=True, exist_ok=True)
        (release_dir / "targets" / split).mkdir(parents=True, exist_ok=True)
        for shard_name, (ctx_df, tgt_df) in shards.items():
            ctx_df.to_parquet(release_dir / "context" / split / shard_name, index=False)
            tgt_df.to_parquet(release_dir / "targets" / split / shard_name, index=False)


class TestPersistenceBaselineModel(unittest.TestCase):
    def test_identity_prediction_and_zero_delay_change(self) -> None:
        model = PersistenceBaselineModel()
        self.assertEqual(model.spec.trainable_parameters, 0)
        self.assertIs(model.fit(), model)

        df = pd.DataFrame({"current_delay_min": [-12.5, 0.0, 15.0, 120.0]})
        preds = model.predict(df)
        np.testing.assert_allclose(preds, [-12.5, 0.0, 15.0, 120.0])

        delay_change = model.predict_delay_change(df)
        np.testing.assert_allclose(delay_change, [0.0, 0.0, 0.0, 0.0])

    def test_fit_is_noop_and_parameters_zero(self) -> None:
        model = PersistenceBaselineModel()
        X = pd.DataFrame({"current_delay_min": [1.0, 2.0, 3.0]})
        y = np.array([100.0, 200.0, 300.0])
        before = model.predict(X)
        returned = model.fit(X, y)
        after = model.predict(X)
        self.assertIs(returned, model)
        self.assertEqual(model.spec.trainable_parameters, 0)
        np.testing.assert_array_equal(before, after)

    def test_predict_arrival_time_formula(self) -> None:
        model = PersistenceBaselineModel()
        sched_dest = pd.to_datetime(
            ["2026-01-05 10:00:00+05:30", "2026-01-05 23:50:00+05:30"]
        )
        delays = np.array([-10.0, 25.0])
        predicted_arr = model.predict_arrival_time(pd.Series(sched_dest), delays)
        expected = pd.Series(
            pd.to_datetime(
                ["2026-01-05 09:50:00+05:30", "2026-01-06 00:15:00+05:30"]
            )
        )
        pd.testing.assert_series_equal(predicted_arr, expected)

    def test_error_sign_convention_and_nan_rejection(self) -> None:
        model = PersistenceBaselineModel()
        err, abse, sqe = model.compute_errors(
            actual_delay=np.array([20.0, 5.0, 10.0]),
            predicted_delay=np.array([10.0, 15.0, 10.0]),
        )
        np.testing.assert_allclose(err, [10.0, -10.0, 0.0])
        np.testing.assert_allclose(abse, [10.0, 10.0, 0.0])
        np.testing.assert_allclose(sqe, [100.0, 100.0, 0.0])

        with self.assertRaises(ValueError):
            model.predict(np.array([1.0, np.nan]))
        with self.assertRaises(KeyError):
            model.predict(pd.DataFrame({"wrong_col": [1.0]}))


class TestMetricsAndIntegrity(unittest.TestCase):
    def test_metric_calculations(self) -> None:
        errors = np.array([-10.0, 0.0, 5.0, 20.0, 65.0])
        metrics = compute_metrics_from_errors(errors)

        self.assertEqual(metrics["n_samples"], 5)
        self.assertAlmostEqual(metrics["mae_min"], 20.0)
        self.assertAlmostEqual(metrics["rmse_min"], np.sqrt((100 + 0 + 25 + 400 + 4225) / 5))
        self.assertAlmostEqual(metrics["median_ae_min"], 10.0)
        self.assertAlmostEqual(metrics["p50_ae_min"], 10.0)
        self.assertAlmostEqual(metrics["p75_ae_min"], 20.0)
        self.assertAlmostEqual(metrics["bias_min"], 16.0)
        self.assertAlmostEqual(metrics["acc_within_5m_pct"], 40.0)
        self.assertAlmostEqual(metrics["acc_within_10m_pct"], 60.0)
        self.assertAlmostEqual(metrics["acc_within_15m_pct"], 60.0)
        self.assertAlmostEqual(metrics["acc_within_30m_pct"], 80.0)
        self.assertAlmostEqual(metrics["acc_within_60m_pct"], 80.0)

    def test_bucket_boundaries(self) -> None:
        delays = np.array([-31.0, -30.0, -1.0, 0.0, 15.0, 30.0, 60.0, 120.0, 240.0, 241.0])
        buckets = assign_delay_buckets(delays).tolist()
        self.assertEqual(
            buckets,
            [
                "early_lt_-30",
                "early_-30_to_0",
                "early_-30_to_0",
                "on_time_0",
                "minor_0_to_15",
                "moderate_15_to_30",
                "delay_30_to_60",
                "heavy_60_to_120",
                "severe_120_to_240",
                "extreme_gt_240",
            ],
        )

        durs = np.array([1.0, 30.0, 31.0, 60.0, 120.0, 240.0, 360.0, 720.0, 721.0])
        dur_buckets = assign_duration_buckets(durs).tolist()
        self.assertEqual(
            dur_buckets,
            [
                "0_to_30",
                "0_to_30",
                "30_to_60",
                "30_to_60",
                "60_to_120",
                "120_to_240",
                "240_to_360",
                "360_to_720",
                "gt_720",
            ],
        )

    def test_join_verification_catches_mismatches(self) -> None:
        ctx = pd.DataFrame(
            {
                "sample_id": [1, 2],
                "journey_id": ["12004|2025-12-01", "12004|2025-12-01"],
                "destination_event_id": ["d1", "d2"],
                "train_no": ["12004", "12004"],
                "current_station_code": ["GZB", "GZB"],
                "destination_station_code": ["ALJN", "CNB"],
                "current_delay_min": [5.0, 5.0],
                "scheduled_segment_duration_min": [90.0, 280.0],
            }
        )
        tgt = pd.DataFrame(
            {
                "sample_id": [1, 2],
                "destination_event_id": ["d1", "d2"],
                "target_arrival_delay_min": [10.0, 20.0],
                "target_delay_change_min": [5.0, 15.0],
            }
        )
        joined = join_and_verify_context_target(ctx, tgt, source_label="valid")
        self.assertEqual(len(joined), 2)

        bad_dest = tgt.copy()
        bad_dest.loc[1, "destination_event_id"] = "d_wrong"
        with self.assertRaises(IntegrityError):
            join_and_verify_context_target(ctx, bad_dest, source_label="bad_dest")

        dup_ctx = pd.concat([ctx.iloc[[0]], ctx.iloc[[0]]], ignore_index=True)
        with self.assertRaises(IntegrityError):
            join_and_verify_context_target(dup_ctx, tgt, source_label="dup_ctx")

        bad_id = tgt.copy()
        bad_id.loc[1, "sample_id"] = 999
        with self.assertRaises(IntegrityError):
            join_and_verify_context_target(ctx, bad_id, source_label="bad_id")


class TestTimestampCompatibility(unittest.TestCase):
    def _make_obs(
        self,
        ek: int,
        oid: str,
        jid: str,
        st: str,
        sch: pd.Timestamp,
        act: pd.Timestamp,
        rep: pd.Timestamp,
        trig: bool,
        dest: bool = True,
    ) -> dict:
        return {
            "observation_id": oid,
            "event_key": ek,
            "journey_id": jid,
            "train_no": "12004",
            "station_code": st,
            "sch_arrival_ist": sch,
            "reliable_act_arrival_ist": act,
            "reported_at_ist": rep,
            "eligible_trigger": trig,
            "eligible_destination": dest,
        }

    def test_tz_aware_ist_midnight_negative_and_fractional_minutes(self) -> None:
        tz = "Asia/Kolkata"
        obs = [
            self._make_obs(
                101,
                "o1",
                "12004|2025-12-10",
                "GZB",
                pd.Timestamp("2025-12-10 23:55:00", tz=tz),
                pd.Timestamp("2025-12-10 23:42:30", tz=tz),  # -12.5 min (early / negative)
                pd.Timestamp("2025-12-10 23:43:00", tz=tz),
                True,
            ),
            self._make_obs(
                102,
                "o2",
                "12004|2025-12-10",
                "CNB",
                pd.Timestamp("2025-12-11 00:55:00", tz=tz),  # crosses midnight, 60.0 min seg
                pd.Timestamp("2025-12-11 01:12:15", tz=tz),  # +17.25 min (fractional)
                pd.Timestamp("2025-12-11 01:13:00", tz=tz),
                False,
            ),
        ]
        pairs = [{"sample_id": 101002, "trigger_key": 101, "destination_key": 102, "split": "train"}]
        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp) / "Release"
            _write_stage2_release(rdir, obs, pairs)
            res = _materialize_shard_from_stage2(rdir, "000.parquet", "train")
            self.assertIsNotNone(res)
            ctx, tgt = res  # type: ignore[misc]
            self.assertAlmostEqual(float(ctx.loc[0, "current_delay_min"]), -12.5, places=9)
            self.assertAlmostEqual(
                float(ctx.loc[0, "scheduled_segment_duration_min"]), 60.0, places=9
            )
            self.assertAlmostEqual(
                float(tgt.loc[0, "target_arrival_delay_min"]), 17.25, places=9
            )
            self.assertAlmostEqual(
                float(tgt.loc[0, "target_delay_change_min"]), 29.75, places=9
            )

    def test_invalid_chronology_rejected(self) -> None:
        tz = "Asia/Kolkata"
        # Violation: trigger reported_at (11:30) >= destination actual_arrival (11:25)
        obs = [
            self._make_obs(
                101,
                "o1",
                "12004|2025-12-10",
                "GZB",
                pd.Timestamp("2025-12-10 06:40:00", tz=tz),
                pd.Timestamp("2025-12-10 06:45:00", tz=tz),
                pd.Timestamp("2025-12-10 11:30:00", tz=tz),
                True,
            ),
            self._make_obs(
                102,
                "o2",
                "12004|2025-12-10",
                "CNB",
                pd.Timestamp("2025-12-10 11:20:00", tz=tz),
                pd.Timestamp("2025-12-10 11:25:00", tz=tz),
                pd.Timestamp("2025-12-10 11:26:00", tz=tz),
                False,
            ),
        ]
        pairs = [{"sample_id": 101002, "trigger_key": 101, "destination_key": 102, "split": "train"}]
        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp) / "Release"
            _write_stage2_release(rdir, obs, pairs)
            with self.assertRaises(IntegrityError):
                _materialize_shard_from_stage2(rdir, "000.parquet", "train")

    def test_missing_required_timestamp_rejected(self) -> None:
        tz = "Asia/Kolkata"
        obs = [
            self._make_obs(
                101,
                "o1",
                "12004|2025-12-10",
                "GZB",
                pd.Timestamp("2025-12-10 06:40:00", tz=tz),
                pd.NaT,
                pd.Timestamp("2025-12-10 06:45:00", tz=tz),
                True,
            ),
            self._make_obs(
                102,
                "o2",
                "12004|2025-12-10",
                "CNB",
                pd.Timestamp("2025-12-10 11:20:00", tz=tz),
                pd.Timestamp("2025-12-10 11:25:00", tz=tz),
                pd.Timestamp("2025-12-10 11:26:00", tz=tz),
                False,
            ),
        ]
        pairs = [{"sample_id": 101002, "trigger_key": 101, "destination_key": 102, "split": "train"}]
        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp) / "Release"
            _write_stage2_release(rdir, obs, pairs)
            with self.assertRaises(IntegrityError):
                _materialize_shard_from_stage2(rdir, "000.parquet", "train")

    def test_stage2_fallback_parity_with_context_targets(self) -> None:
        tz = "Asia/Kolkata"
        with tempfile.TemporaryDirectory() as tmp:
            release_dir = Path(tmp) / "Release"
            stage2a = [
                self._make_obs(
                    101,
                    "o1",
                    "12004|2025-12-01",
                    "GZB",
                    pd.Timestamp("2025-12-01 06:40:00", tz=tz),
                    pd.Timestamp("2025-12-01 06:44:00", tz=tz),
                    pd.Timestamp("2025-12-01 06:45:00", tz=tz),
                    True,
                ),
                self._make_obs(
                    102,
                    "o2",
                    "12004|2025-12-01",
                    "CNB",
                    pd.Timestamp("2025-12-01 11:20:00", tz=tz),
                    pd.Timestamp("2025-12-01 11:32:00", tz=tz),
                    pd.Timestamp("2025-12-01 11:33:00", tz=tz),
                    False,
                ),
                self._make_obs(
                    201,
                    "o3",
                    "12004|2026-01-05",
                    "GZB",
                    pd.Timestamp("2026-01-05 06:40:00", tz=tz),
                    pd.Timestamp("2026-01-05 06:50:00", tz=tz),
                    pd.Timestamp("2026-01-05 06:51:00", tz=tz),
                    True,
                ),
                self._make_obs(
                    202,
                    "o4",
                    "12004|2026-01-05",
                    "CNB",
                    pd.Timestamp("2026-01-05 11:20:00", tz=tz),
                    pd.Timestamp("2026-01-05 11:25:00", tz=tz),
                    pd.Timestamp("2026-01-05 11:26:00", tz=tz),
                    False,
                ),
            ]
            stage2b = [
                {
                    "sample_id": 101002,
                    "trigger_key": 101,
                    "destination_key": 102,
                    "journey_key": 1,
                    "split": "train",
                },
                {
                    "sample_id": 201002,
                    "trigger_key": 201,
                    "destination_key": 202,
                    "journey_key": 2,
                    "split": "validation",
                },
            ]
            stage2c = [
                {
                    "journey_key": 1,
                    "journey_id": "12004|2025-12-01",
                    "split": "train",
                    "samples": 1,
                },
                {
                    "journey_key": 2,
                    "journey_id": "12004|2026-01-05",
                    "split": "validation",
                    "samples": 1,
                },
            ]
            _write_stage2_release(release_dir, stage2a, stage2b, stage2c)

            results_dir = Path(tmp) / "results"
            outputs = run_evaluation(release_dir, results_dir)
            overall = outputs["overall_metrics.csv"].set_index("split")
            self.assertAlmostEqual(float(overall.loc["train", "mae_min"]), 8.0)
            self.assertAlmostEqual(float(overall.loc["train", "bias_min"]), 8.0)
            self.assertAlmostEqual(float(overall.loc["train", "journey_equal_mae_min"]), 8.0)
            self.assertAlmostEqual(float(overall.loc["validation", "mae_min"]), 5.0)
            self.assertAlmostEqual(float(overall.loc["validation", "bias_min"]), -5.0)
            self.assertAlmostEqual(float(overall.loc["validation", "journey_equal_mae_min"]), 5.0)


class TestGlobalIntegrityAndMembership(unittest.TestCase):
    def _build_clean_release_with_authority(self, release_dir: Path) -> None:
        tz = "Asia/Kolkata"
        stage2a = [
            {
                "observation_id": "o101",
                "event_key": 101,
                "journey_id": "12004|2025-12-01",
                "train_no": "12004",
                "station_code": "GZB",
                "sch_arrival_ist": pd.Timestamp("2025-12-01 06:40:00", tz=tz),
                "reliable_act_arrival_ist": pd.Timestamp("2025-12-01 06:45:00", tz=tz),
                "reported_at_ist": pd.Timestamp("2025-12-01 06:46:00", tz=tz),
                "eligible_trigger": True,
                "eligible_destination": True,
            },
            {
                "observation_id": "o102",
                "event_key": 102,
                "journey_id": "12004|2025-12-01",
                "train_no": "12004",
                "station_code": "ALJN",
                "sch_arrival_ist": pd.Timestamp("2025-12-01 07:40:00", tz=tz),
                "reliable_act_arrival_ist": pd.Timestamp("2025-12-01 07:50:00", tz=tz),
                "reported_at_ist": pd.Timestamp("2025-12-01 07:51:00", tz=tz),
                "eligible_trigger": True,
                "eligible_destination": True,
            },
            {
                "observation_id": "o103",
                "event_key": 103,
                "journey_id": "12004|2025-12-01",
                "train_no": "12004",
                "station_code": "CNB",
                "sch_arrival_ist": pd.Timestamp("2025-12-01 11:20:00", tz=tz),
                "reliable_act_arrival_ist": pd.Timestamp("2025-12-01 11:40:00", tz=tz),
                "reported_at_ist": pd.Timestamp("2025-12-01 11:41:00", tz=tz),
                "eligible_trigger": False,
                "eligible_destination": True,
            },
            {
                "observation_id": "o201",
                "event_key": 201,
                "journey_id": "12301|2025-12-02",
                "train_no": "12301",
                "station_code": "CNB",
                "sch_arrival_ist": pd.Timestamp("2025-12-02 10:00:00", tz=tz),
                "reliable_act_arrival_ist": pd.Timestamp("2025-12-02 10:00:00", tz=tz),
                "reported_at_ist": pd.Timestamp("2025-12-02 10:01:00", tz=tz),
                "eligible_trigger": True,
                "eligible_destination": True,
            },
            {
                "observation_id": "o202",
                "event_key": 202,
                "journey_id": "12301|2025-12-02",
                "train_no": "12301",
                "station_code": "PRYJ",
                "sch_arrival_ist": pd.Timestamp("2025-12-02 12:00:00", tz=tz),
                "reliable_act_arrival_ist": pd.Timestamp("2025-12-02 12:15:00", tz=tz),
                "reported_at_ist": pd.Timestamp("2025-12-02 12:16:00", tz=tz),
                "eligible_trigger": False,
                "eligible_destination": True,
            },
            {
                "observation_id": "o301",
                "event_key": 301,
                "journey_id": "12004|2026-01-05",
                "train_no": "12004",
                "station_code": "GZB",
                "sch_arrival_ist": pd.Timestamp("2026-01-05 06:40:00", tz=tz),
                "reliable_act_arrival_ist": pd.Timestamp("2026-01-05 06:45:00", tz=tz),
                "reported_at_ist": pd.Timestamp("2026-01-05 06:46:00", tz=tz),
                "eligible_trigger": True,
                "eligible_destination": True,
            },
            {
                "observation_id": "o302",
                "event_key": 302,
                "journey_id": "12004|2026-01-05",
                "train_no": "12004",
                "station_code": "CNB",
                "sch_arrival_ist": pd.Timestamp("2026-01-05 11:20:00", tz=tz),
                "reliable_act_arrival_ist": pd.Timestamp("2026-01-05 11:30:00", tz=tz),
                "reported_at_ist": pd.Timestamp("2026-01-05 11:31:00", tz=tz),
                "eligible_trigger": False,
                "eligible_destination": True,
            },
        ]
        stage2b = [
            {"sample_id": 1001, "trigger_key": 101, "destination_key": 103, "journey_key": 1, "split": "train"},
            {"sample_id": 1002, "trigger_key": 102, "destination_key": 103, "journey_key": 1, "split": "train"},
            {"sample_id": 1003, "trigger_key": 201, "destination_key": 202, "journey_key": 2, "split": "train"},
            {"sample_id": 2001, "trigger_key": 301, "destination_key": 302, "journey_key": 3, "split": "validation"},
        ]
        stage2c = [
            {"journey_key": 1, "journey_id": "12004|2025-12-01", "split": "train", "samples": 2},
            {"journey_key": 2, "journey_id": "12301|2025-12-02", "split": "train", "samples": 1},
            {"journey_key": 3, "journey_id": "12004|2026-01-05", "split": "validation", "samples": 1},
        ]
        _write_stage2_release(release_dir, stage2a, stage2b, stage2c)

        ctx_t0 = pd.DataFrame(
            {
                "sample_id": [1001, 1002],
                "journey_id": ["12004|2025-12-01", "12004|2025-12-01"],
                "trigger_id": ["o101", "o102"],
                "destination_event_id": ["o103", "o103"],
                "train_no": ["12004", "12004"],
                "current_station_code": ["GZB", "ALJN"],
                "destination_station_code": ["CNB", "CNB"],
                "current_delay_min": [5.0, 10.0],
                "scheduled_segment_duration_min": [280.0, 220.0],
            }
        )
        tgt_t0 = pd.DataFrame(
            {
                "sample_id": [1001, 1002],
                "destination_event_id": ["o103", "o103"],
                "target_arrival_delay_min": [20.0, 20.0],
                "target_delay_change_min": [15.0, 10.0],
            }
        )
        ctx_t1 = pd.DataFrame(
            {
                "sample_id": [1003],
                "journey_id": ["12301|2025-12-02"],
                "trigger_id": ["o201"],
                "destination_event_id": ["o202"],
                "train_no": ["12301"],
                "current_station_code": ["CNB"],
                "destination_station_code": ["PRYJ"],
                "current_delay_min": [0.0],
                "scheduled_segment_duration_min": [120.0],
            }
        )
        tgt_t1 = pd.DataFrame(
            {
                "sample_id": [1003],
                "destination_event_id": ["o202"],
                "target_arrival_delay_min": [15.0],
                "target_delay_change_min": [15.0],
            }
        )
        ctx_v0 = pd.DataFrame(
            {
                "sample_id": [2001],
                "journey_id": ["12004|2026-01-05"],
                "trigger_id": ["o301"],
                "destination_event_id": ["o302"],
                "train_no": ["12004"],
                "current_station_code": ["GZB"],
                "destination_station_code": ["CNB"],
                "current_delay_min": [5.0],
                "scheduled_segment_duration_min": [280.0],
            }
        )
        tgt_v0 = pd.DataFrame(
            {
                "sample_id": [2001],
                "destination_event_id": ["o302"],
                "target_arrival_delay_min": [10.0],
                "target_delay_change_min": [5.0],
            }
        )
        _write_context_targets_release(
            release_dir,
            {
                "train": {"000.parquet": (ctx_t0, tgt_t0), "001.parquet": (ctx_t1, tgt_t1)},
                "validation": {"000.parquet": (ctx_v0, tgt_v0)},
            },
        )

    def test_legitimate_shared_destination_and_journey_pass_and_fingerprint_matches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp) / "Release"
            out_dir = Path(tmp) / "results"
            self._build_clean_release_with_authority(rdir)
            outputs, integrity = run_evaluation(rdir, out_dir, return_integrity=True)

            expected_train_fp = hashlib.sha256(b"1001\n1002\n1003\n").hexdigest()
            self.assertEqual(
                integrity["splits"]["train"]["evaluated_fingerprint_sha256"],  # type: ignore[index]
                expected_train_fp,
            )
            self.assertEqual(
                compute_membership_fingerprint(np.array([1003, 1001, 1002], dtype=np.int64)),
                expected_train_fp,
            )
            self.assertTrue(integrity["splits"]["train"]["fingerprint_match"])  # type: ignore[index]
            self.assertEqual(
                int(outputs["overall_metrics.csv"].set_index("split").loc["train", "n_samples"]), 3
            )

    def test_reject_duplicate_sample_id_inside_one_shard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp) / "Release"
            self._build_clean_release_with_authority(rdir)
            ctx = pd.read_parquet(rdir / "context" / "train" / "000.parquet")
            tgt = pd.read_parquet(rdir / "targets" / "train" / "000.parquet")
            ctx.loc[1, "sample_id"] = 1001
            tgt.loc[1, "sample_id"] = 1001
            ctx.to_parquet(rdir / "context" / "train" / "000.parquet", index=False)
            tgt.to_parquet(rdir / "targets" / "train" / "000.parquet", index=False)
            with self.assertRaises(IntegrityError):
                run_evaluation(rdir, Path(tmp) / "results")

    def test_reject_duplicate_sample_id_across_different_shards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp) / "Release"
            self._build_clean_release_with_authority(rdir)
            # Substitute shard 1's sample_id (1003) with shard 0's sample_id (1001) in BOTH context & targets
            ctx1 = pd.read_parquet(rdir / "context" / "train" / "001.parquet")
            tgt1 = pd.read_parquet(rdir / "targets" / "train" / "001.parquet")
            ctx1.loc[0, "sample_id"] = 1001
            tgt1.loc[0, "sample_id"] = 1001
            ctx1.to_parquet(rdir / "context" / "train" / "001.parquet", index=False)
            tgt1.to_parquet(rdir / "targets" / "train" / "001.parquet", index=False)
            with self.assertRaises(IntegrityError):
                run_evaluation(rdir, Path(tmp) / "results")

    def test_reject_substituted_sample_id_with_unchanged_total_count(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp) / "Release"
            self._build_clean_release_with_authority(rdir)
            ctx1 = pd.read_parquet(rdir / "context" / "train" / "001.parquet")
            tgt1 = pd.read_parquet(rdir / "targets" / "train" / "001.parquet")
            ctx1.loc[0, "sample_id"] = 9999
            tgt1.loc[0, "sample_id"] = 9999
            ctx1.to_parquet(rdir / "context" / "train" / "001.parquet", index=False)
            tgt1.to_parquet(rdir / "targets" / "train" / "001.parquet", index=False)
            with self.assertRaises(IntegrityError):
                run_evaluation(rdir, Path(tmp) / "results")

    def test_reject_missing_sample_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp) / "Release"
            self._build_clean_release_with_authority(rdir)
            ctx0 = pd.read_parquet(rdir / "context" / "train" / "000.parquet").iloc[[0]]
            tgt0 = pd.read_parquet(rdir / "targets" / "train" / "000.parquet").iloc[[0]]
            ctx0.to_parquet(rdir / "context" / "train" / "000.parquet", index=False)
            tgt0.to_parquet(rdir / "targets" / "train" / "000.parquet", index=False)
            with self.assertRaises(IntegrityError):
                run_evaluation(rdir, Path(tmp) / "results")

    def test_reject_unexpected_sample_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp) / "Release"
            self._build_clean_release_with_authority(rdir)
            ctx1 = pd.read_parquet(rdir / "context" / "train" / "001.parquet")
            tgt1 = pd.read_parquet(rdir / "targets" / "train" / "001.parquet")
            extra_ctx = ctx1.copy()
            extra_ctx["sample_id"] = 8888
            extra_tgt = tgt1.copy()
            extra_tgt["sample_id"] = 8888
            pd.concat([ctx1, extra_ctx], ignore_index=True).to_parquet(
                rdir / "context" / "train" / "001.parquet", index=False
            )
            pd.concat([tgt1, extra_tgt], ignore_index=True).to_parquet(
                rdir / "targets" / "train" / "001.parquet", index=False
            )
            with self.assertRaises(IntegrityError):
                run_evaluation(rdir, Path(tmp) / "results")

    def test_reject_incorrect_destination_event_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp) / "Release"
            self._build_clean_release_with_authority(rdir)
            # Corrupt destination_event_id identically in context & targets so upstream authority catches it
            ctx1 = pd.read_parquet(rdir / "context" / "train" / "001.parquet")
            tgt1 = pd.read_parquet(rdir / "targets" / "train" / "001.parquet")
            ctx1.loc[0, "destination_event_id"] = "o103"
            tgt1.loc[0, "destination_event_id"] = "o103"
            ctx1.to_parquet(rdir / "context" / "train" / "001.parquet", index=False)
            tgt1.to_parquet(rdir / "targets" / "train" / "001.parquet", index=False)
            with self.assertRaises(IntegrityError):
                run_evaluation(rdir, Path(tmp) / "results")

    def test_reject_journey_appearing_in_both_train_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp) / "Release"
            ctx_t = pd.DataFrame(
                {
                    "sample_id": [1],
                    "journey_id": ["12004|2025-12-31"],
                    "destination_event_id": ["d1"],
                    "train_no": ["12004"],
                    "current_station_code": ["GZB"],
                    "destination_station_code": ["CNB"],
                    "current_delay_min": [5.0],
                    "scheduled_segment_duration_min": [280.0],
                }
            )
            tgt_t = pd.DataFrame(
                {
                    "sample_id": [1],
                    "destination_event_id": ["d1"],
                    "target_arrival_delay_min": [10.0],
                    "target_delay_change_min": [5.0],
                }
            )
            ctx_v = ctx_t.copy()
            ctx_v["sample_id"] = [2]
            ctx_v["destination_event_id"] = ["d2"]
            tgt_v = tgt_t.copy()
            tgt_v["sample_id"] = [2]
            tgt_v["destination_event_id"] = ["d2"]
            _write_context_targets_release(
                rdir,
                {
                    "train": {"000.parquet": (ctx_t, tgt_t)},
                    "validation": {"000.parquet": (ctx_v, tgt_v)},
                },
            )
            with self.assertRaises(IntegrityError):
                run_evaluation(rdir, Path(tmp) / "results")

    def test_reject_incorrect_split_assignment(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp) / "Release"
            self._build_clean_release_with_authority(rdir)
            b0 = pd.read_parquet(rdir / "stage2b" / "000.parquet")
            b0.loc[b0["sample_id"] == 1003, "split"] = "validation"
            b0.to_parquet(rdir / "stage2b" / "000.parquet", index=False)
            with self.assertRaises(IntegrityError):
                run_evaluation(rdir, Path(tmp) / "results")

    def test_reject_null_sample_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp) / "Release"
            ctx = pd.DataFrame(
                {
                    "sample_id": pd.array([1, pd.NA], dtype="Int64"),
                    "journey_id": ["j1", "j1"],
                    "destination_event_id": ["d1", "d2"],
                    "train_no": ["12004", "12004"],
                    "current_station_code": ["GZB", "GZB"],
                    "destination_station_code": ["ALJN", "CNB"],
                    "current_delay_min": [5.0, 5.0],
                    "scheduled_segment_duration_min": [90.0, 280.0],
                }
            )
            tgt = pd.DataFrame(
                {
                    "sample_id": pd.array([1, pd.NA], dtype="Int64"),
                    "destination_event_id": ["d1", "d2"],
                    "target_arrival_delay_min": [10.0, 15.0],
                    "target_delay_change_min": [5.0, 10.0],
                }
            )
            _write_context_targets_release(rdir, {"train": {"000.parquet": (ctx, tgt)}})
            with self.assertRaises(IntegrityError):
                evaluate_split(rdir, "train", PersistenceBaselineModel())

    def test_row_order_and_shard_order_invariance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rdir_a = Path(tmp) / "ReleaseA"
            rdir_b = Path(tmp) / "ReleaseB"
            self._build_clean_release_with_authority(rdir_a)
            self._build_clean_release_with_authority(rdir_b)

            # Reverse rows inside shard 000 and swap shards 000 <-> 001 in ReleaseB
            ctx0 = pd.read_parquet(rdir_b / "context" / "train" / "000.parquet").iloc[::-1].reset_index(drop=True)
            tgt0 = pd.read_parquet(rdir_b / "targets" / "train" / "000.parquet").iloc[::-1].reset_index(drop=True)
            ctx1 = pd.read_parquet(rdir_b / "context" / "train" / "001.parquet")
            tgt1 = pd.read_parquet(rdir_b / "targets" / "train" / "001.parquet")
            ctx1.to_parquet(rdir_b / "context" / "train" / "000.parquet", index=False)
            tgt1.to_parquet(rdir_b / "targets" / "train" / "000.parquet", index=False)
            ctx0.to_parquet(rdir_b / "context" / "train" / "001.parquet", index=False)
            tgt0.to_parquet(rdir_b / "targets" / "train" / "001.parquet", index=False)

            out_a, int_a = run_evaluation(rdir_a, Path(tmp) / "resA", return_integrity=True)
            out_b, int_b = run_evaluation(rdir_b, Path(tmp) / "resB", return_integrity=True)

            self.assertEqual(
                int_a["splits"]["train"]["evaluated_fingerprint_sha256"],  # type: ignore[index]
                int_b["splits"]["train"]["evaluated_fingerprint_sha256"],  # type: ignore[index]
            )
            pd.testing.assert_frame_equal(
                out_a["overall_metrics.csv"], out_b["overall_metrics.csv"], atol=1e-12, rtol=0.0
            )


class TestJourneyEqualWeightedMAE(unittest.TestCase):
    def test_required_two_journey_example_and_weight_equivalence(self) -> None:
        errors = np.array([0.0, 0.0, 0.0, 20.0])
        ordinary_mae = float(np.mean(np.abs(errors)))
        self.assertAlmostEqual(ordinary_mae, 5.0)

        weights = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 1.0])
        weighted_mae = float(np.sum(weights * np.abs(errors)) / np.sum(weights))
        self.assertAlmostEqual(weighted_mae, 10.0)

        grouped_mae = compute_journey_equal_mae(
            journey_abs_error_sum={"J_A": 0.0, "J_B": 20.0},
            journey_sample_count={"J_A": 3, "J_B": 1},
            expected_n_samples=4,
        )
        self.assertAlmostEqual(grouped_mae, weighted_mae, places=12)

    def test_journey_spanning_multiple_shards_and_signed_error_no_cancellation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp) / "Release"
            # Journey A spans shards 000 & 001 with signed errors [+10, -10, -10] -> abs [10, 10, 10]
            # Journey B in shard 001 has signed error [+30] -> abs [30]
            # Ordinary MAE = (10+10+10+30)/4 = 15.0; Journey-equal MAE = (10 + 30)/2 = 20.0
            ctx0 = pd.DataFrame(
                {
                    "sample_id": [1, 2],
                    "journey_id": ["J_A", "J_A"],
                    "destination_event_id": ["d1", "d2"],
                    "train_no": ["12004", "12004"],
                    "current_station_code": ["GZB", "GZB"],
                    "destination_station_code": ["ALJN", "CNB"],
                    "current_delay_min": [10.0, 20.0],
                    "scheduled_segment_duration_min": [60.0, 120.0],
                }
            )
            tgt0 = pd.DataFrame(
                {
                    "sample_id": [1, 2],
                    "destination_event_id": ["d1", "d2"],
                    "target_arrival_delay_min": [20.0, 10.0],
                    "target_delay_change_min": [10.0, -10.0],
                }
            )
            ctx1 = pd.DataFrame(
                {
                    "sample_id": [3, 4],
                    "journey_id": ["J_A", "J_B"],
                    "destination_event_id": ["d3", "d4"],
                    "train_no": ["12004", "12301"],
                    "current_station_code": ["ALJN", "CNB"],
                    "destination_station_code": ["CNB", "PRYJ"],
                    "current_delay_min": [15.0, 5.0],
                    "scheduled_segment_duration_min": [60.0, 120.0],
                }
            )
            tgt1 = pd.DataFrame(
                {
                    "sample_id": [3, 4],
                    "destination_event_id": ["d3", "d4"],
                    "target_arrival_delay_min": [5.0, 35.0],
                    "target_delay_change_min": [-10.0, 30.0],
                }
            )
            _write_context_targets_release(
                rdir,
                {
                    "train": {
                        "000.parquet": (ctx0, tgt0),
                        "001.parquet": (ctx1, tgt1),
                    }
                },
            )
            res = evaluate_split(rdir, "train", PersistenceBaselineModel())
            row = res["overall"].iloc[0]  # type: ignore[union-attr]
            self.assertEqual(int(row["n_samples"]), 4)
            self.assertEqual(int(row["n_journeys"]), 2)
            self.assertAlmostEqual(float(row["mae_min"]), 15.0, places=12)
            self.assertAlmostEqual(float(row["journey_equal_mae_min"]), 20.0, places=12)
            self.assertAlmostEqual(float(row["bias_min"]), 5.0, places=12)


class TestPredictionInputIsolation(unittest.TestCase):
    def test_predict_receives_only_current_delay_min_and_is_target_invariant(self) -> None:
        observed_columns: list[list[str]] = []
        observed_preds: list[np.ndarray] = []

        class SpyBaselineModel(PersistenceBaselineModel):
            def predict(self, current_delay):
                if not isinstance(current_delay, pd.DataFrame):
                    raise AssertionError("Expected DataFrame passed to predict()")
                observed_columns.append(list(current_delay.columns))
                out = super().predict(current_delay)
                observed_preds.append(out.copy())
                return out

        ctx = pd.DataFrame(
            {
                "sample_id": [10, 20, 30],
                "journey_id": ["j1", "j1", "j2"],
                "destination_event_id": ["d1", "d2", "d3"],
                "train_no": ["12004", "12004", "12301"],
                "current_station_code": ["GZB", "ALJN", "CNB"],
                "destination_station_code": ["ALJN", "CNB", "PRYJ"],
                "current_delay_min": [-5.0, 12.0, 45.0],
                "scheduled_segment_duration_min": [60.0, 180.0, 120.0],
            }
        )
        tgt_orig = pd.DataFrame(
            {
                "sample_id": [10, 20, 30],
                "destination_event_id": ["d1", "d2", "d3"],
                "target_arrival_delay_min": [0.0, 20.0, 50.0],
                "target_delay_change_min": [5.0, 8.0, 5.0],
            }
        )
        tgt_mod_shuffled = pd.DataFrame(
            {
                "sample_id": [30, 10, 20],
                "destination_event_id": ["d3", "d1", "d2"],
                "target_arrival_delay_min": [200.0, -50.0, 100.0],
                "target_delay_change_min": [155.0, -45.0, 88.0],
            }
        )

        with tempfile.TemporaryDirectory() as tmp:
            rdir1 = Path(tmp) / "R1"
            rdir2 = Path(tmp) / "R2"
            _write_context_targets_release(rdir1, {"train": {"000.parquet": (ctx, tgt_orig)}})
            _write_context_targets_release(
                rdir2, {"train": {"000.parquet": (ctx, tgt_mod_shuffled)}}
            )

            spy = SpyBaselineModel()
            evaluate_split(rdir1, "train", spy)
            evaluate_split(rdir2, "train", spy)

            self.assertEqual(observed_columns, [[INPUT_FEATURE], [INPUT_FEATURE]])
            np.testing.assert_array_equal(observed_preds[0], observed_preds[1])
            np.testing.assert_allclose(observed_preds[0], [-5.0, 12.0, 45.0])


class TestEndToEndPipelines(unittest.TestCase):
    def _write_synthetic_context_targets(self, root: Path) -> None:
        for split, offset in (("train", 0), ("validation", 100)):
            (root / "context" / split).mkdir(parents=True, exist_ok=True)
            (root / "targets" / split).mkdir(parents=True, exist_ok=True)

            for shard_idx in (0, 1):
                base_id = offset + shard_idx * 10
                date_prefix = "2025-12-0" if split == "train" else "2026-01-0"
                ctx = pd.DataFrame(
                    {
                        "sample_id": [base_id + 1, base_id + 2, base_id + 3],
                        "journey_id": [
                            f"12004|{date_prefix}{shard_idx + 1}",
                            f"12004|{date_prefix}{shard_idx + 1}",
                            f"12301|{date_prefix}{shard_idx + 1}",
                        ],
                        "destination_event_id": [
                            f"dest_{base_id + 1}",
                            f"dest_{base_id + 2}",
                            f"dest_{base_id + 3}",
                        ],
                        "train_no": ["12004", "12004", "12301"],
                        "current_station_code": ["GZB", "GZB", "CNB"],
                        "destination_station_code": ["ALJN", "CNB", "PRYJ"],
                        "current_delay_min": [0.0, 20.0, -5.0],
                        "scheduled_segment_duration_min": [25.0, 150.0, 90.0],
                    }
                )
                tgt = pd.DataFrame(
                    {
                        "sample_id": [base_id + 1, base_id + 2, base_id + 3],
                        "destination_event_id": [
                            f"dest_{base_id + 1}",
                            f"dest_{base_id + 2}",
                            f"dest_{base_id + 3}",
                        ],
                        "target_arrival_delay_min": [5.0, 10.0, 25.0],
                        "target_delay_change_min": [5.0, -10.0, 30.0],
                    }
                )
                ctx.to_parquet(root / "context" / split / f"00{shard_idx}.parquet", index=False)
                tgt.to_parquet(root / "targets" / split / f"00{shard_idx}.parquet", index=False)

    def test_context_targets_pipeline_and_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            release_dir = tmp_path / "Release"
            results_dir = tmp_path / "results"
            self._write_synthetic_context_targets(release_dir)

            outputs = run_evaluation(release_dir, results_dir)

            expected_files = [
                "overall_metrics.csv",
                "delay_buckets.csv",
                "duration_buckets.csv",
                "train_metrics.csv",
                "station_pair_metrics.csv",
                "error_distribution.csv",
            ]
            for name in expected_files:
                self.assertTrue((results_dir / name).is_file(), f"Missing {name}")

            overall = outputs["overall_metrics.csv"].set_index("split")
            self.assertIn("journey_equal_mae_min", overall.columns)
            for split in ("train", "validation"):
                row = overall.loc[split]
                self.assertEqual(int(row["n_samples"]), 6)
                self.assertEqual(int(row["n_journeys"]), 4)
                self.assertEqual(int(row["files_processed"]), 2)
                self.assertAlmostEqual(float(row["mae_min"]), 15.0)
                self.assertAlmostEqual(float(row["journey_equal_mae_min"]), 18.75)
                self.assertAlmostEqual(float(row["bias_min"]), 25.0 / 3.0)
                self.assertAlmostEqual(float(row["rmse_min"]), np.sqrt((25 + 100 + 900) / 3))
                self.assertAlmostEqual(float(row["median_ae_min"]), 10.0)
                self.assertAlmostEqual(float(row["max_identity_diff_min"]), 0.0)
                for k in ACCURACY_THRESHOLDS_MIN:
                    self.assertIn(f"acc_within_{k}m_pct", overall.columns)

            for tbl_name in ("delay_buckets.csv", "duration_buckets.csv"):
                tbl = outputs[tbl_name]
                for split in ("train", "validation"):
                    self.assertEqual(int(tbl.loc[tbl["split"] == split, "n_samples"].sum()), 6)

            with self.assertRaises(ValueError):
                evaluate_split(release_dir, "test", PersistenceBaselineModel())
            with self.assertRaises(ValueError):
                evaluate_split(release_dir, "boundary_quarantine", PersistenceBaselineModel())

    def test_identity_mismatch_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            release_dir = Path(tmp) / "Release"
            (release_dir / "context" / "train").mkdir(parents=True)
            (release_dir / "targets" / "train").mkdir(parents=True)

            ctx = pd.DataFrame(
                {
                    "sample_id": [1],
                    "journey_id": ["12004|2025-12-01"],
                    "destination_event_id": ["d1"],
                    "train_no": ["12004"],
                    "current_station_code": ["GZB"],
                    "destination_station_code": ["CNB"],
                    "current_delay_min": [10.0],
                    "scheduled_segment_duration_min": [280.0],
                }
            )
            tgt = pd.DataFrame(
                {
                    "sample_id": [1],
                    "destination_event_id": ["d1"],
                    "target_arrival_delay_min": [25.0],
                    "target_delay_change_min": [99.0],
                }
            )
            ctx.to_parquet(release_dir / "context" / "train" / "000.parquet", index=False)
            tgt.to_parquet(release_dir / "targets" / "train" / "000.parquet", index=False)

            with self.assertRaises(IntegrityError):
                evaluate_split(release_dir, "train", PersistenceBaselineModel())


if __name__ == "__main__":
    unittest.main()
