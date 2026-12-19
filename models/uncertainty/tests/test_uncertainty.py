"""Deterministic synthetic tests for Fog Mode H6 uncertainty module.

Covers:
  - Correct residual sign (actual - predicted)
  - Duration bucket boundaries (lower-inclusive bisect_right)
  - Temporal leakage prevention (strict journey-level cutoff)
  - Quantile calculation and pooled fallback support rule
  - Interval coverage and Winkler/Gneiting-Raftery interval score
  - Deadline-exceedance probability calculation (U0 and U1)
  - Brier score calculation
  - Monte Carlo reproducibility and agreement
  - Missing or duplicate sample IDs and parity errors
"""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from scipy.stats import norm

from models.uncertainty.bucketing import get_duration_bucket, get_duration_buckets
from models.uncertainty.evaluation import (
    compute_brier_score,
    compute_interval_score,
    evaluate_deadline_probabilities,
    evaluate_prediction_intervals,
    run_monte_carlo_demonstration,
)
from models.uncertainty.inputs import (
    compute_signed_residuals,
    split_chronologically_by_journey,
    validate_sample_ids,
    verify_and_join_tables,
)
from models.uncertainty.models import (
    EmpiricalDurationModel,
    GaussianBaselineModel,
    load_calibrated_u1,
)


class TestResidualAndBuckets(unittest.TestCase):
    def test_residual_sign_convention(self) -> None:
        # Positive residual means train arrived later than predicted.
        actual = np.array([50.0, 10.0, 25.0])
        pred = np.array([30.0, 25.0, 25.0])
        res = compute_signed_residuals(actual, pred)
        np.testing.assert_allclose(res, np.array([20.0, -15.0, 0.0]))

    def test_residual_rejects_non_finite(self) -> None:
        with self.assertRaises(ValueError):
            compute_signed_residuals([10.0, np.nan], [5.0, 5.0])
        with self.assertRaises(ValueError):
            compute_signed_residuals([10.0, 5.0], [5.0, np.inf])

    def test_duration_bucket_boundaries(self) -> None:
        # Lower-inclusive boundaries: [0,30), [30,60), [60,120), [120,240), [240,480), [480,+inf)
        cases = [
            (0.0, 0),
            (29.999, 0),
            (30.0, 1),
            (59.999, 1),
            (60.0, 2),
            (119.999, 2),
            (120.0, 3),
            (239.999, 3),
            (240.0, 4),
            (479.999, 4),
            (480.0, 5),
            (1500.0, 5),
        ]
        for val, expected in cases:
            self.assertEqual(get_duration_bucket(val), expected)

        vec = get_duration_buckets([c[0] for c in cases])
        np.testing.assert_array_equal(vec, np.array([c[1] for c in cases], dtype=np.int8))

    def test_duration_bucket_rejects_negative_and_nan(self) -> None:
        with self.assertRaises(ValueError):
            get_duration_bucket(-0.1)
        with self.assertRaises(ValueError):
            get_duration_bucket(float("nan"))
        with self.assertRaises(ValueError):
            get_duration_buckets([10.0, -1.0])


class TestTemporalLeakageAndSampleIds(unittest.TestCase):
    def test_temporal_split_prevents_leakage_and_excludes_crossers(self) -> None:
        # Cutoff: 2026-01-08 00:00:00 IST
        # Journey 1: strictly before cutoff -> calibration
        # Journey 2: pred before cutoff, dest at/after cutoff -> excluded (crosses boundary)
        # Journey 3: pred at exact cutoff -> evaluation
        # Journey 4: multi-row journey where one row is before cutoff and one after -> excluded
        # Journey 5: dest at exact cutoff (not strictly < cutoff) -> excluded
        df = pd.DataFrame(
            {
                "journey_id": [1, 1, 2, 3, 3, 4, 4, 5],
                "pred_ts": [
                    "2026-01-07T18:00:00+05:30",
                    "2026-01-07T20:00:00+05:30",
                    "2026-01-07T23:00:00+05:30",
                    "2026-01-08T00:00:00+05:30",
                    "2026-01-08T04:00:00+05:30",
                    "2026-01-07T23:30:00+05:30",
                    "2026-01-08T01:00:00+05:30",
                    "2026-01-07T22:00:00+05:30",
                ],
                "dest_ts": [
                    "2026-01-07T21:00:00+05:30",
                    "2026-01-07T23:59:59+05:30",
                    "2026-01-08T01:00:00+05:30",
                    "2026-01-08T03:00:00+05:30",
                    "2026-01-08T06:00:00+05:30",
                    "2026-01-08T00:30:00+05:30",
                    "2026-01-08T03:00:00+05:30",
                    "2026-01-08T00:00:00+05:30",
                ],
            }
        )
        res = split_chronologically_by_journey(
            df["journey_id"],
            df["pred_ts"],
            df["dest_ts"],
            cutoff_ist="2026-01-08T00:00:00+05:30",
        )
        cal_j = set(df.loc[res.calibration_mask, "journey_id"])
        eval_j = set(df.loc[res.evaluation_mask, "journey_id"])
        excl_j = set(df.loc[res.excluded_mask, "journey_id"])

        self.assertEqual(cal_j, {1})
        self.assertEqual(eval_j, {3})
        self.assertEqual(excl_j, {2, 4, 5})
        self.assertEqual(res.summary["calibration"]["pairs"], 2)
        self.assertEqual(res.summary["evaluation"]["pairs"], 2)
        self.assertEqual(res.summary["excluded"]["pairs"], 4)

    def test_missing_or_duplicate_sample_ids_fail(self) -> None:
        with self.assertRaises(ValueError):
            validate_sample_ids(pd.Series([1, 2, 2], dtype="int64"), "dup_test")
        with self.assertRaises(ValueError):
            validate_sample_ids(pd.Series([1, None, 3]), "null_test")
        with self.assertRaises(ValueError):
            validate_sample_ids(pd.Series(["1", "2"]), "dtype_test")

    def test_verify_and_join_tables_rejects_mismatched_sample_ids(self) -> None:
        pred = pd.DataFrame(
            {
                "sample_id": pd.Series([10, 20], dtype="int64"),
                "journey_id": [1, 2],
                "train_no": ["12001", "12002"],
                "actual_delay_min": [15.0, 30.0],
                "H4_s1_k10_predicted_delay_min": [10.0, 20.0],
            }
        )
        ctx = pd.DataFrame(
            {
                "sample_id": pd.Series([10, 99], dtype="int64"),
                "scheduled_segment_duration_min": [20.0, 45.0],
                "prediction_timestamp_ist": [
                    "2026-01-05T10:00:00+05:30",
                    "2026-01-05T11:00:00+05:30",
                ],
            }
        )
        tgt = pd.DataFrame(
            {
                "sample_id": pd.Series([10, 20], dtype="int64"),
                "destination_reported_at_ist": [
                    "2026-01-05T10:30:00+05:30",
                    "2026-01-05T12:00:00+05:30",
                ],
            }
        )
        with self.assertRaises(ValueError):
            verify_and_join_tables(pred, ctx, tgt)


class TestModelsAndMetrics(unittest.TestCase):
    def test_quantiles_and_fallback_support_rule(self) -> None:
        # Bucket 0 gets 10 samples across 10 journeys (passes min_samples=5, min_journeys=5)
        # Bucket 1 gets 2 samples across 2 journeys -> triggers pooled fallback
        b0_res = np.array([-10.0, -5.0, 0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 20.0])
        b1_res = np.array([100.0, 200.0])
        res = np.concatenate([b0_res, b1_res])
        durs = np.array([15.0] * 10 + [45.0] * 2)
        journeys = np.arange(12)

        u1 = EmpiricalDurationModel.fit(
            res,
            durs,
            journeys,
            min_bucket_samples=5,
            min_bucket_journeys=5,
        )
        self.assertFalse(u1.buckets[0].used_pooled_fallback)
        self.assertTrue(u1.buckets[1].used_pooled_fallback)
        self.assertTrue(u1.buckets[5].used_pooled_fallback)

        # Verify exact linear quantile match on bucket 0
        self.assertAlmostEqual(
            u1.buckets[0].quantile(0.50),
            float(np.quantile(b0_res, 0.50, method="linear")),
            places=12,
        )
        self.assertAlmostEqual(
            u1.buckets[0].quantile(0.90),
            float(np.quantile(b0_res, 0.90, method="linear")),
            places=12,
        )
        # Bucket 1 must match pooled quantile because it fell back
        self.assertAlmostEqual(
            u1.buckets[1].quantile(0.50),
            float(np.quantile(res, 0.50, method="linear")),
            places=12,
        )

        # Save and reload round-trip verification
        with tempfile.TemporaryDirectory() as tmp:
            u1.save(Path(tmp))
            loaded = load_calibrated_u1(Path(tmp))
            self.assertAlmostEqual(
                loaded.buckets[0].quantile(0.75),
                u1.buckets[0].quantile(0.75),
                places=12,
            )
            self.assertTrue(loaded.buckets[1].used_pooled_fallback)

    def test_interval_coverage_and_interval_score(self) -> None:
        # Three points with interval [0, 10] and alpha=0.2 (2/alpha = 10):
        # y=5 -> covered -> IS = 10
        # y=-2 -> below by 2 -> IS = 10 + 10*2 = 30
        # y=13 -> above by 3 -> IS = 10 + 10*3 = 40
        actual = np.array([5.0, -2.0, 13.0])
        lo = np.array([0.0, 0.0, 0.0])
        hi = np.array([10.0, 10.0, 10.0])
        scores = compute_interval_score(actual, lo, hi, alpha=0.2)
        np.testing.assert_allclose(scores, np.array([10.0, 30.0, 40.0]))

        # Check end-to-end evaluate_prediction_intervals
        u0 = GaussianBaselineModel(mean_min=0.0, std_min=30.0)
        cal_res = np.linspace(-20.0, 20.0, 41)
        u1 = EmpiricalDurationModel.fit(
            cal_res,
            np.full(41, 15.0),
            np.arange(41),
            min_bucket_samples=10,
            min_bucket_journeys=10,
        )
        eval_df = pd.DataFrame(
            {
                "actual_delay_min": np.array([10.0, 20.0, 30.0, 40.0]),
                "predicted_delay_min": np.array([10.0, 10.0, 10.0, 10.0]),
                "residual_min": np.array([0.0, 10.0, 20.0, 30.0]),
                "duration_bucket": np.array([0, 0, 0, 0], dtype=np.int8),
                "journey_id": np.array([101, 102, 103, 104]),
            }
        )
        int_df = evaluate_prediction_intervals(
            eval_df, u0, u1, interval_specs=[("central_50", 0.50, 0.50, 0.25, 0.75)]
        )
        # For cal_res = linspace(-20, 20, 41), Q25 = -10, Q75 = +10 -> interval [0, 20]
        # Actuals [10, 20, 30, 40] -> 10 and 20 are inside [0, 20] -> coverage = 0.50
        u1_ov = int_df[(int_df["model"] == "U1") & (int_df["scope"] == "overall")].iloc[0]
        self.assertAlmostEqual(float(u1_ov["empirical_coverage"]), 0.50, places=12)
        self.assertAlmostEqual(float(u1_ov["mean_width_min"]), 20.0, places=12)

    def test_deadline_exceedance_and_brier_score(self) -> None:
        u0 = GaussianBaselineModel(mean_min=0.0, std_min=30.0)
        self.assertAlmostEqual(u0.deadline_exceedance_prob(0.0), 0.5, places=12)
        self.assertAlmostEqual(
            u0.deadline_exceedance_prob(30.0), float(1.0 - norm.cdf(1.0)), places=12
        )

        # Strict inequality residual > M:
        # residuals = [-5, 0, 15, 15, 30, 45] (N=6)
        # M=0  -> {15, 15, 30, 45} -> 4/6
        # M=15 -> {30, 45} -> 2/6
        # M=45 -> {} -> 0/6
        cal_res = np.array([-5.0, 0.0, 15.0, 15.0, 30.0, 45.0])
        u1 = EmpiricalDurationModel.fit(
            cal_res,
            np.full(6, 10.0),
            np.arange(6),
            min_bucket_samples=3,
            min_bucket_journeys=3,
        )
        self.assertAlmostEqual(u1.deadline_exceedance_prob(0.0, bucket_codes=0), 4.0 / 6.0, places=12)
        self.assertAlmostEqual(u1.deadline_exceedance_prob(15.0, bucket_codes=0), 2.0 / 6.0, places=12)
        self.assertAlmostEqual(u1.deadline_exceedance_prob(45.0, bucket_codes=0), 0.0, places=12)

        # Direct Brier check: y=[1,0,1,0], p=[0.8, 0.2, 0.6, 0.4]
        # squared errors = [0.04, 0.04, 0.16, 0.16] -> mean = 0.10
        self.assertAlmostEqual(
            compute_brier_score(np.array([1, 0, 1, 0]), np.array([0.8, 0.2, 0.6, 0.4])),
            0.10,
            places=12,
        )

        eval_df = pd.DataFrame(
            {
                "actual_delay_min": np.array([10.0, 40.0]),
                "predicted_delay_min": np.array([10.0, 10.0]),
                "residual_min": np.array([0.0, 30.0]),
                "duration_bucket": np.array([0, 0], dtype=np.int8),
                "journey_id": np.array([1, 2]),
            }
        )
        prob_df = evaluate_deadline_probabilities(eval_df, u0, u1, margins_min=[15.0])
        u1_row = prob_df[(prob_df["model"] == "U1") & (prob_df["scope"] == "overall")].iloc[0]
        # eval residuals [0, 30] > 15 -> events [0, 1], predicted prob = 2/6 = 1/3
        expected_brier = 0.5 * ((1.0 / 3.0 - 0.0) ** 2 + (1.0 / 3.0 - 1.0) ** 2)
        self.assertAlmostEqual(float(u1_row["brier_score"]), expected_brier, places=12)
        self.assertAlmostEqual(float(u1_row["observed_exceedance_freq"]), 0.5, places=12)
        self.assertAlmostEqual(float(u1_row["calibration_gap"]), (1.0 / 3.0) - 0.5, places=12)

    def test_monte_carlo_reproducibility_and_accuracy(self) -> None:
        rng = np.random.default_rng(123)
        res = rng.normal(loc=5.0, scale=20.0, size=600)
        durs = np.repeat([10.0, 45.0, 90.0, 180.0, 360.0, 600.0], 100)
        journeys = np.arange(600)
        u1 = EmpiricalDurationModel.fit(
            res, durs, journeys, min_bucket_samples=20, min_bucket_journeys=20
        )

        mc1 = run_monte_carlo_demonstration(u1, margins_min=[0.0, 15.0, 30.0], n_simulations=10_000, seed=42)
        mc2 = run_monte_carlo_demonstration(u1, margins_min=[0.0, 15.0, 30.0], n_simulations=10_000, seed=42)
        pd.testing.assert_frame_equal(mc1, mc2)
        # With 10,000 draws, binomial SE <= 0.005 so all diffs should easily be < 0.025
        self.assertLess(float(mc1["abs_diff"].max()), 0.025)


if __name__ == "__main__":
    unittest.main()
