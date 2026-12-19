"""Unit and fixture integration tests for Stage 3B evaluation suite.

All tests run on clearly labelled synthetic fixtures in temporary directories.
They never write into production paths (`models/historical/evaluation/outputs/`),
never access V2.2 test/quarantine splits, and verify both exact mathematical
identities and failure modes on incompatible inputs.
"""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from models.historical.evaluation.metrics import (
    CONTRACT_VERSION,
    DELAY_EDGES,
    DURATION_EDGES,
    EXPECTED_GRID_SIZE,
    EXPECTED_RELEASE,
    KEYS,
    LEVELS_SPECIFIC_TO_GENERAL,
    StreamingMetricAccumulator,
    build_experiment_grid,
    classify_first_eligible_level,
    classify_l1_support_bin,
    compute_gain_metrics,
    compute_metrics_from_errors,
    compute_paired_journey_bootstrap,
    compute_signed_errors,
    rank_leaderboard,
    sha256_file,
)
from models.historical.evaluation.run import (
    align_features_and_targets,
    check_stage3a_parity,
    cross_check_validation_support,
    discover_validation_partitions,
    run_evaluation,
    validate_model_manifest,
)


class _SyntheticFixturePredictor:
    """Test-only fixture predictor implementing the frozen 3B-v1 lookup/predict contract.

    Used strictly inside unit/integration tests when the production module is
    not present or when exact deterministic lookup outputs are needed for scoring checks.
    """

    def __init__(
        self,
        lookup_by_sample_id: dict[int, dict[str, tuple[int, float]]],
        *,
        shuffle_predictions: bool = False,
        corrupt_identity: bool = False,
    ) -> None:
        self._lookup_by_sample_id = lookup_by_sample_id
        self._shuffle_predictions = shuffle_predictions
        self._corrupt_identity = corrupt_identity
        self.lookup_calls: int = 0
        self.predict_calls: int = 0

    def lookup_batch(self, features: pd.DataFrame) -> pd.DataFrame:
        self.lookup_calls += 1
        rows: list[dict[str, Any]] = []
        for sid, delay in zip(
            features["sample_id"].to_numpy(dtype=np.int64),
            features["current_delay_min"].to_numpy(dtype=np.float64),
        ):
            rec: dict[str, Any] = {
                "sample_id": int(sid),
                "current_delay_min": float(delay),
            }
            per_level = self._lookup_by_sample_id.get(int(sid), {})
            for lvl in LEVELS_SPECIFIC_TO_GENERAL:
                if lvl in per_level:
                    cnt, med = per_level[lvl]
                    rec[f"{lvl}_journey_count"] = int(cnt)
                    rec[f"{lvl}_median_change"] = float(med)
                else:
                    rec[f"{lvl}_journey_count"] = 0
                    rec[f"{lvl}_median_change"] = np.nan
            rows.append(rec)
        return pd.DataFrame(rows)

    def predict_from_lookups(
        self,
        lookups: pd.DataFrame,
        *,
        variant: str,
        min_support: int,
        k: float,
    ) -> pd.DataFrame:
        self.predict_calls += 1
        out_rows: list[dict[str, Any]] = []
        for _, row in lookups.iterrows():
            sid = int(row["sample_id"])
            d = float(row["current_delay_min"])

            def _supported(lvl: str) -> tuple[bool, int, float]:
                cnt = int(row[f"{lvl}_journey_count"])
                med = float(row[f"{lvl}_median_change"])
                ok = cnt >= int(min_support) and math.isfinite(med)
                return ok, cnt, med

            change = 0.0
            sel_level = "baseline"
            sel_count = 0
            levels_used = ""
            fallback = True

            if variant == "M0":
                pass
            elif variant == "H1":
                ok, cnt, med = _supported("L2")
                if ok:
                    change, sel_level, sel_count, levels_used, fallback = (
                        med,
                        "L2",
                        cnt,
                        "L2",
                        False,
                    )
            elif variant == "H2":
                ok, cnt, med = _supported("L1")
                if ok:
                    change, sel_level, sel_count, levels_used, fallback = (
                        med,
                        "L1",
                        cnt,
                        "L1",
                        False,
                    )
            elif variant == "H3":
                for lvl in ("L1", "L2", "L3", "L4", "L5"):
                    ok, cnt, med = _supported(lvl)
                    if ok:
                        change, sel_level, sel_count, levels_used, fallback = (
                            med,
                            lvl,
                            cnt,
                            lvl,
                            False,
                        )
                        break
            elif variant == "H4":
                c = 0.0
                used: list[str] = []
                last_cnt = 0
                for lvl in ("L5", "L4", "L3", "L2", "L1"):
                    ok, cnt, med = _supported(lvl)
                    if ok:
                        w = float(cnt) / (float(cnt) + float(k))
                        c = w * med + (1.0 - w) * c
                        used.append(lvl)
                        last_cnt = cnt
                if used:
                    change = c
                    sel_level = used[-1]
                    sel_count = last_cnt
                    levels_used = ",".join(used)
                    fallback = False
            else:
                raise ValueError(f"Unknown variant {variant}")

            pred_delay = d + change
            if self._corrupt_identity:
                pred_delay += 5.0

            out_rows.append(
                {
                    "sample_id": sid,
                    "variant": variant,
                    "min_support": int(min_support),
                    "k": float(k),
                    "predicted_change_min": float(change),
                    "predicted_delay_min": float(pred_delay),
                    "selected_level": sel_level,
                    "selected_journey_count": int(sel_count),
                    "levels_used": levels_used,
                    "baseline_fallback": bool(fallback),
                }
            )

        df = pd.DataFrame(out_rows)
        df["sample_id"] = df["sample_id"].astype(np.int64)
        df["min_support"] = df["min_support"].astype(np.int64)
        df["k"] = df["k"].astype(np.float64)
        df["selected_journey_count"] = df["selected_journey_count"].astype(np.int64)
        df["baseline_fallback"] = df["baseline_fallback"].astype(bool)
        if self._shuffle_predictions and len(df) > 1:
            df = df.iloc[::-1].reset_index(drop=True)
        return df


def _write_synthetic_model_dir(model_dir: Path) -> str:
    """Create a minimal valid model artifact directory and return manifest SHA-256."""
    model_dir.mkdir(parents=True, exist_ok=True)
    files_meta: dict[str, Any] = {}
    for level in LEVELS_SPECIFIC_TO_GENERAL:
        cols = list(KEYS[level]) + [
            "sample_count",
            "journey_count",
            "median_change",
            "mean_change",
            "q25",
            "q75",
        ]
        empty_data: dict[str, Any] = {}
        for col in cols:
            if col in ("delay_bucket", "duration_bucket"):
                empty_data[col] = pd.Series([], dtype="int8")
            elif col in ("sample_count", "journey_count"):
                empty_data[col] = pd.Series([], dtype="int64")
            elif col in ("median_change", "mean_change", "q25", "q75"):
                empty_data[col] = pd.Series([], dtype="float64")
            else:
                empty_data[col] = pd.Series([], dtype="string")
        p = model_dir / f"{level}.parquet"
        pd.DataFrame(empty_data).to_parquet(p, index=False, compression="zstd")
        files_meta[level] = {
            "path": f"{level}.parquet",
            "rows": 0,
            "sha256": sha256_file(p),
        }

    manifest = {
        "contract_version": CONTRACT_VERSION,
        "release": EXPECTED_RELEASE,
        "split": "train",
        "training_rows": 100,
        "keys": {k: list(v) for k, v in KEYS.items()},
        "delay_edges": list(DELAY_EDGES),
        "duration_edges": list(DURATION_EDGES),
        "files": files_meta,
    }
    mpath = model_dir / "manifest.json"
    with mpath.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    return sha256_file(mpath)


def _make_feature_df(rows: list[dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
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
    for col in ("current_delay_min", "scheduled_segment_duration_min"):
        df[col] = df[col].astype("float64")
    for col in ("delay_bucket", "duration_bucket"):
        df[col] = df[col].astype("int8")
    return df


def _make_target_df(rows: list[dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df["sample_id"] = df["sample_id"].astype("int64")
    df["target_arrival_delay_min"] = df["target_arrival_delay_min"].astype("float64")
    df["target_delay_change_min"] = df["target_delay_change_min"].astype("float64")
    return df


class TestSharedAcceptanceAndGrid(unittest.TestCase):
    def test_shared_acceptance_example_values(self) -> None:
        # d=60; L1=(2,-35), L2=(5,-8), L3=(10,-12), L4/L5 absent.
        # At min_support=3, k=10: expected delays M0,H1,H2,H3,H4 = 60, 52, 60, 52, 53.3333333333
        feat = _make_feature_df(
            [
                {
                    "sample_id": 1,
                    "journey_id": 100,
                    "trigger_id": 10,
                    "destination_event_id": 20,
                    "train_no": "12004",
                    "train_type_normalized": "SHATABDI",
                    "current_station_code": "GZB",
                    "destination_station_code": "CNB",
                    "current_delay_min": 60.0,
                    "scheduled_segment_duration_min": 240.0,
                    "current_zone": "NR",
                    "destination_zone": "NCR",
                    "delay_bucket": 4,
                    "duration_bucket": 4,
                }
            ]
        )
        pred = _SyntheticFixturePredictor(
            {1: {"L1": (2, -35.0), "L2": (5, -8.0), "L3": (10, -12.0)}}
        )
        lookups = pred.lookup_batch(feat)
        expected = {
            "M0": (60.0, "baseline", True, ""),
            "H1": (52.0, "L2", False, "L2"),
            "H2": (60.0, "baseline", True, ""),
            "H3": (52.0, "L2", False, "L2"),
            "H4": (53.333333333333336, "L2", False, "L3,L2"),
        }
        for variant, (exp_delay, exp_lvl, exp_fb, exp_used) in expected.items():
            out = pred.predict_from_lookups(lookups, variant=variant, min_support=3, k=10.0)
            self.assertAlmostEqual(float(out.iloc[0]["predicted_delay_min"]), exp_delay, places=9)
            self.assertEqual(str(out.iloc[0]["selected_level"]), exp_lvl)
            self.assertEqual(bool(out.iloc[0]["baseline_fallback"]), exp_fb)
            self.assertEqual(str(out.iloc[0]["levels_used"]), exp_used)

    def test_experiment_grid_has_33_unique_configs_and_defaults_deduplicated(self) -> None:
        grid = build_experiment_grid()
        self.assertEqual(len(grid), EXPECTED_GRID_SIZE)
        self.assertEqual(len(set(grid)), 33)
        self.assertEqual(len({c.config_id for c in grid}), 33)
        defaults = [c for c in grid if c.is_default]
        self.assertEqual([c.variant for c in defaults], ["M0", "H1", "H2", "H3", "H4"])
        self.assertEqual(sum(1 for c in grid if c.variant == "M0"), 1)
        self.assertEqual(sum(1 for c in grid if c.variant == "H1"), 4)
        self.assertEqual(sum(1 for c in grid if c.variant == "H2"), 4)
        self.assertEqual(sum(1 for c in grid if c.variant == "H3"), 4)
        self.assertEqual(sum(1 for c in grid if c.variant == "H4"), 20)


class TestMetricsAndEdgeCases(unittest.TestCase):
    def test_signed_error_convention_actual_minus_predicted(self) -> None:
        # actual 50 vs predicted 40 -> +10 (arrived later than predicted)
        e_pos = compute_signed_errors([50.0], [40.0])
        self.assertAlmostEqual(float(e_pos[0]), 10.0, places=12)
        self.assertAlmostEqual(float(compute_metrics_from_errors(e_pos)["bias_min"]), 10.0, places=12)

        # actual 40 vs predicted 50 -> -10 (arrived earlier than predicted)
        e_neg = compute_signed_errors([40.0], [50.0])
        self.assertAlmostEqual(float(e_neg[0]), -10.0, places=12)
        self.assertAlmostEqual(float(compute_metrics_from_errors(e_neg)["bias_min"]), -10.0, places=12)

        # exact match -> 0.0
        e_zero = compute_signed_errors([25.0], [25.0])
        self.assertAlmostEqual(float(e_zero[0]), 0.0, places=12)
        self.assertAlmostEqual(float(compute_metrics_from_errors(e_zero)["bias_min"]), 0.0, places=12)

        # mixed nonzero bias across values: [+10, -10, 0, +8] -> bias = +2.0, MAE = 7.0
        e_mixed = compute_signed_errors([50.0, 40.0, 25.0, 28.0], [40.0, 50.0, 25.0, 20.0])
        m_mixed = compute_metrics_from_errors(e_mixed)
        self.assertAlmostEqual(float(m_mixed["bias_min"]), 2.0, places=12)
        self.assertAlmostEqual(float(m_mixed["mae_min"]), 7.0, places=12)

    def test_known_error_vector_exact_metrics(self) -> None:
        # Fixture from brief: errors [-5, 10, -15, 2]
        # -> MAE=8, bias=-2, RMSE=sqrt(88.5), inclusive fractions within 5/10/15 = 0.5, 0.75, 1.0
        errors = np.array([-5.0, 10.0, -15.0, 2.0], dtype=np.float64)
        m = compute_metrics_from_errors(
            errors,
            journey_ids=np.array([1, 1, 2, 2], dtype=np.int64),
            baseline_fallback=np.array([False, True, False, False], dtype=bool),
        )
        self.assertAlmostEqual(float(m["mae_min"]), 8.0, places=12)
        self.assertAlmostEqual(float(m["bias_min"]), -2.0, places=12)
        self.assertAlmostEqual(float(m["rmse_min"]), math.sqrt(88.5), places=12)
        self.assertAlmostEqual(float(m["within_5_min"]), 0.5, places=12)
        self.assertAlmostEqual(float(m["within_10_min"]), 0.75, places=12)
        self.assertAlmostEqual(float(m["within_15_min"]), 1.0, places=12)
        # Journey 1 abs errors [5, 10] -> mean 7.5; Journey 2 abs errors [15, 2] -> mean 8.5; average = 8.0
        self.assertAlmostEqual(float(m["journey_mae_min"]), 8.0, places=12)
        self.assertAlmostEqual(float(m["fallback_rate"]), 0.25, places=12)
        self.assertAlmostEqual(float(m["coverage"]), 0.75, places=12)
        # Linear quantiles of [2, 5, 10, 15]: p50=7.5, p90=13.5, p95=14.25
        self.assertAlmostEqual(float(m["median_ae_min"]), 7.5, places=12)
        self.assertAlmostEqual(float(m["p90_ae_min"]), 13.5, places=12)
        self.assertAlmostEqual(float(m["p95_ae_min"]), 14.25, places=12)

    def test_zero_baseline_mae_makes_gain_pct_undefined(self) -> None:
        gain_min, gain_pct = compute_gain_metrics(0.0, 0.0)
        self.assertEqual(gain_min, 0.0)
        self.assertTrue(math.isnan(gain_pct))

        gain_min2, gain_pct2 = compute_gain_metrics(0.0, 2.5)
        self.assertAlmostEqual(gain_min2, -2.5)
        self.assertTrue(math.isnan(gain_pct2))

    def test_streaming_uneven_batches_and_repeated_journeys_across_partitions(self) -> None:
        # Journey 10 appears in batch 1 (1 row) and batch 2 (3 rows)
        # Journey 20 appears only in batch 2 (2 rows)
        # Journey 30 appears in batch 1 (1 row) and batch 3 (1 row)
        e1 = np.array([-5.0, 20.0])
        j1 = np.array([10, 30], dtype=np.int64)
        fb1 = np.array([False, True])

        e2 = np.array([10.0, -15.0, 2.0, 4.0, -8.0])
        j2 = np.array([10, 10, 10, 20, 20], dtype=np.int64)
        fb2 = np.array([False, False, False, True, False])

        e3 = np.array([-4.0])
        j3 = np.array([30], dtype=np.int64)
        fb3 = np.array([False])

        all_e = np.concatenate([e1, e2, e3])
        all_j = np.concatenate([j1, j2, j3])
        all_fb = np.concatenate([fb1, fb2, fb3])
        expected = compute_metrics_from_errors(all_e, journey_ids=all_j, baseline_fallback=all_fb)

        with tempfile.TemporaryDirectory() as tmp:
            acc = StreamingMetricAccumulator(Path(tmp) / "abs_e.parquet")
            acc.update(e1, j1, fb1)
            acc.update(e2, j2, fb2)
            acc.update(e3, j3, fb3)
            got = acc.finalize()

        self.assertEqual(got["n_samples"], expected["n_samples"])
        self.assertEqual(got["n_journeys"], 3)
        for key in (
            "mae_min",
            "bias_min",
            "rmse_min",
            "median_ae_min",
            "p90_ae_min",
            "p95_ae_min",
            "within_5_min",
            "within_10_min",
            "within_15_min",
            "journey_mae_min",
            "fallback_rate",
            "coverage",
        ):
            self.assertAlmostEqual(float(got[key]), float(expected[key]), places=11, msg=key)

    def test_tie_breaking_order_exact(self) -> None:
        base = {
            "is_default": False,
            "n_samples": 10,
            "n_journeys": 5,
            "bias_min": 0.0,
            "rmse_min": 10.0,
            "median_ae_min": 5.0,
            "p95_ae_min": 25.0,
            "within_5_min": 0.5,
            "within_10_min": 0.7,
            "within_15_min": 0.9,
            "journey_mae_min": 10.0,
            "fallback_rate": 0.0,
            "coverage": 1.0,
        }
        rows = [
            {**base, "config_id": "H4_s5_k20", "variant": "H4", "min_support": 5, "k": 20.0, "mae_min": 10.0, "p90_ae_min": 20.0},
            {**base, "config_id": "H4_s5_k10", "variant": "H4", "min_support": 5, "k": 10.0, "mae_min": 10.0, "p90_ae_min": 20.0},
            {**base, "config_id": "H4_s3_k50", "variant": "H4", "min_support": 3, "k": 50.0, "mae_min": 10.0, "p90_ae_min": 20.0},
            {**base, "config_id": "H3_s10_k10", "variant": "H3", "min_support": 10, "k": 10.0, "mae_min": 10.0, "p90_ae_min": 20.0},
            {**base, "config_id": "M0", "variant": "M0", "min_support": 3, "k": 10.0, "mae_min": 10.0, "p90_ae_min": 20.0},
            {**base, "config_id": "H2_s3_k10", "variant": "H2", "min_support": 3, "k": 10.0, "mae_min": 10.0, "p90_ae_min": 18.0},
        ]
        ranked = rank_leaderboard(rows)
        self.assertEqual(
            ranked["config_id"].tolist(),
            ["H2_s3_k10", "M0", "H3_s10_k10", "H4_s3_k50", "H4_s5_k10", "H4_s5_k20"],
        )

    def test_l1_support_bins_and_first_eligible_level(self) -> None:
        bins = classify_l1_support_bin(np.array([0, 1, 2, 3, 5, 6, 10, 11, 20, 21, 99], dtype=np.int64))
        self.assertEqual(
            bins.tolist(),
            ["0", "1-2", "1-2", "3-5", "3-5", "6-10", "6-10", "11-20", "11-20", "21+", "21+"],
        )
        lookups = pd.DataFrame(
            [
                {"L1_journey_count": 3, "L1_median_change": -1.0, "L2_journey_count": 5, "L2_median_change": -2.0, "L3_journey_count": 5, "L3_median_change": -3.0, "L4_journey_count": 5, "L4_median_change": -4.0, "L5_journey_count": 5, "L5_median_change": -5.0},
                {"L1_journey_count": 2, "L1_median_change": -1.0, "L2_journey_count": 4, "L2_median_change": 0.0, "L3_journey_count": 5, "L3_median_change": -3.0, "L4_journey_count": 5, "L4_median_change": -4.0, "L5_journey_count": 5, "L5_median_change": -5.0},
                {"L1_journey_count": 0, "L1_median_change": np.nan, "L2_journey_count": 0, "L2_median_change": np.nan, "L3_journey_count": 0, "L3_median_change": np.nan, "L4_journey_count": 0, "L4_median_change": np.nan, "L5_journey_count": 2, "L5_median_change": -5.0},
            ]
        )
        elig = classify_first_eligible_level(lookups, min_support=3)
        self.assertEqual(elig.tolist(), ["L1", "L2", "baseline"])

    def test_paired_journey_bootstrap_deterministic_and_bounds(self) -> None:
        # Journey 1: 2 rows, each improves by +4 -> diff_sum=8, count=2
        # Journey 2: 2 rows, each improves by +10 -> diff_sum=20, count=2
        # Every resample must yield gain in [4.0, 10.0], point gain = 7.0.
        r1 = compute_paired_journey_bootstrap({1: 8.0, 2: 20.0}, {1: 2, 2: 2}, n_replicates=1000, seed=42)
        r2 = compute_paired_journey_bootstrap({1: 8.0, 2: 20.0}, {1: 2, 2: 2}, n_replicates=1000, seed=42)
        self.assertAlmostEqual(r1.point_gain_min, 7.0, places=12)
        self.assertEqual(r1.ci_low_min, r2.ci_low_min)
        self.assertEqual(r1.ci_high_min, r2.ci_high_min)
        self.assertGreaterEqual(r1.ci_low_min, 4.0)
        self.assertLessEqual(r1.ci_high_min, 10.0)


class TestAlignmentAndIntegrityGuards(unittest.TestCase):
    def _sample_pair(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        feat = _make_feature_df(
            [
                {
                    "sample_id": 101,
                    "journey_id": 1,
                    "trigger_id": 10,
                    "destination_event_id": 11,
                    "train_no": "01234",
                    "train_type_normalized": "EXPRESS",
                    "current_station_code": "GZB",
                    "destination_station_code": "CNB",
                    "current_delay_min": 20.0,
                    "scheduled_segment_duration_min": 180.0,
                    "current_zone": "NR",
                    "destination_zone": "NCR",
                    "delay_bucket": 2,
                    "duration_bucket": 3,
                },
                {
                    "sample_id": 102,
                    "journey_id": 1,
                    "trigger_id": 10,
                    "destination_event_id": 12,
                    "train_no": "01234",
                    "train_type_normalized": "EXPRESS",
                    "current_station_code": "GZB",
                    "destination_station_code": "PRYJ",
                    "current_delay_min": 20.0,
                    "scheduled_segment_duration_min": 300.0,
                    "current_zone": "NR",
                    "destination_zone": "NCR",
                    "delay_bucket": 2,
                    "duration_bucket": 4,
                },
            ]
        )
        targ = _make_target_df(
            [
                {"sample_id": 102, "target_arrival_delay_min": 35.0, "target_delay_change_min": 15.0},
                {"sample_id": 101, "target_arrival_delay_min": 15.0, "target_delay_change_min": -5.0},
            ]
        )
        return feat, targ

    def test_shuffled_target_ids_realign_and_preserve_leading_zeros(self) -> None:
        feat, targ = self._sample_pair()
        X, Y = align_features_and_targets(feat, targ, source="shuffled")
        self.assertEqual(X["sample_id"].tolist(), [101, 102])
        self.assertEqual(Y["sample_id"].tolist(), [101, 102])
        self.assertEqual(X["train_no"].tolist(), ["01234", "01234"])
        self.assertEqual(Y["target_delay_change_min"].tolist(), [-5.0, 15.0])

    def test_missing_duplicate_nonfinite_and_identity_failures(self) -> None:
        feat, targ = self._sample_pair()

        # Missing target ID
        with self.assertRaises(ValueError):
            align_features_and_targets(feat, targ.iloc[:1], source="missing")

        # Duplicate sample_id
        dup_feat = pd.concat([feat, feat.iloc[:1]], ignore_index=True)
        dup_targ = pd.concat([targ, targ.iloc[:1]], ignore_index=True)
        with self.assertRaises(ValueError):
            align_features_and_targets(dup_feat, dup_targ, source="duplicate")

        # Non-finite target
        bad_targ = targ.copy()
        bad_targ.loc[0, "target_arrival_delay_min"] = np.nan
        with self.assertRaises(ValueError):
            align_features_and_targets(feat, bad_targ, source="nan_target")

        # Broken target identity
        bad_id_targ = targ.copy()
        bad_id_targ.loc[0, "target_delay_change_min"] = 999.0
        with self.assertRaises(ValueError):
            align_features_and_targets(feat, bad_id_targ, source="bad_identity")

        # Negative scheduled duration
        bad_dur = feat.copy()
        bad_dur.loc[0, "scheduled_segment_duration_min"] = -1.0
        with self.assertRaises(ValueError):
            align_features_and_targets(bad_dur, targ, source="neg_dur")

    def test_mismatched_partition_filenames_fail_loudly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data"
            (root / "validation" / "features").mkdir(parents=True)
            (root / "validation" / "targets").mkdir(parents=True)
            feat, targ = self._sample_pair()
            feat.to_parquet(root / "validation" / "features" / "000.parquet", index=False)
            targ.to_parquet(root / "validation" / "targets" / "001.parquet", index=False)
            with self.assertRaises(ValueError):
                discover_validation_partitions(root)

    def test_manifest_sha_tamper_fails_loudly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mdir = Path(tmp) / "v1"
            _write_synthetic_model_dir(mdir)
            validate_model_manifest(mdir)
            # Tamper with L1.parquet bytes
            (mdir / "L1.parquet").write_bytes(b"corrupted")
            with self.assertRaises(ValueError):
                validate_model_manifest(mdir)


class TestEndToEndFixtureEvaluation(unittest.TestCase):
    def _build_fixture_workspace(
        self, root: Path, *, zero_m0_mae: bool = False
    ) -> tuple[Path, Path, Path, _SyntheticFixturePredictor]:
        model_dir = root / "artifacts" / "v1"
        data_root = root / "data"
        out_dir = root / "eval_out"
        _write_synthetic_model_dir(model_dir)

        (data_root / "validation" / "features").mkdir(parents=True)
        (data_root / "validation" / "targets").mkdir(parents=True)

        # Two uneven partitions; journey 1001 spans both partitions; train 12004 present;
        # includes a supported zero correction (sample 3: L1=(5, 0.0)) and missing categorical key (sample 5).
        p0_feat = _make_feature_df(
            [
                {
                    "sample_id": 1,
                    "journey_id": 1001,
                    "trigger_id": 10,
                    "destination_event_id": 11,
                    "train_no": "12004",
                    "train_type_normalized": "SHATABDI",
                    "current_station_code": "GZB",
                    "destination_station_code": "CNB",
                    "current_delay_min": 60.0,
                    "scheduled_segment_duration_min": 240.0,
                    "current_zone": "NR",
                    "destination_zone": "NCR",
                    "delay_bucket": 4,
                    "duration_bucket": 4,
                },
                {
                    "sample_id": 2,
                    "journey_id": 1002,
                    "trigger_id": 20,
                    "destination_event_id": 21,
                    "train_no": "04123",
                    "train_type_normalized": "EXPRESS",
                    "current_station_code": "NDLS",
                    "destination_station_code": "ALJN",
                    "current_delay_min": -5.0,
                    "scheduled_segment_duration_min": 90.0,
                    "current_zone": "NR",
                    "destination_zone": "NCR",
                    "delay_bucket": 0,
                    "duration_bucket": 2,
                },
            ]
        )
        p1_feat = _make_feature_df(
            [
                {
                    "sample_id": 3,
                    "journey_id": 1001,
                    "trigger_id": 10,
                    "destination_event_id": 12,
                    "train_no": "12004",
                    "train_type_normalized": "SHATABDI",
                    "current_station_code": "GZB",
                    "destination_station_code": "ON",
                    "current_delay_min": 15.0,
                    "scheduled_segment_duration_min": 300.0,
                    "current_zone": "NR",
                    "destination_zone": "NR",
                    "delay_bucket": 2,
                    "duration_bucket": 4,
                },
                {
                    "sample_id": 4,
                    "journey_id": 1003,
                    "trigger_id": 30,
                    "destination_event_id": 31,
                    "train_no": "12301",
                    "train_type_normalized": "RAJDHANI",
                    "current_station_code": "NDLS",
                    "destination_station_code": "CNB",
                    "current_delay_min": 120.0,
                    "scheduled_segment_duration_min": 270.0,
                    "current_zone": "NR",
                    "destination_zone": "NCR",
                    "delay_bucket": 5,
                    "duration_bucket": 4,
                },
                {
                    "sample_id": 5,
                    "journey_id": 1004,
                    "trigger_id": 40,
                    "destination_event_id": 41,
                    "train_no": "14030",
                    "train_type_normalized": None,
                    "current_station_code": "GZB",
                    "destination_station_code": "MTJ",
                    "current_delay_min": 30.0,
                    "scheduled_segment_duration_min": 120.0,
                    "current_zone": "NR",
                    "destination_zone": "NCR",
                    "delay_bucket": 3,
                    "duration_bucket": 3,
                },
            ]
        )

        if zero_m0_mae:
            p0_targ = _make_target_df(
                [
                    {"sample_id": 2, "target_arrival_delay_min": -5.0, "target_delay_change_min": 0.0},
                    {"sample_id": 1, "target_arrival_delay_min": 60.0, "target_delay_change_min": 0.0},
                ]
            )
            p1_targ = _make_target_df(
                [
                    {"sample_id": 5, "target_arrival_delay_min": 30.0, "target_delay_change_min": 0.0},
                    {"sample_id": 3, "target_arrival_delay_min": 15.0, "target_delay_change_min": 0.0},
                    {"sample_id": 4, "target_arrival_delay_min": 120.0, "target_delay_change_min": 0.0},
                ]
            )
        else:
            # Target delays deliberately shuffled relative to features
            p0_targ = _make_target_df(
                [
                    {"sample_id": 2, "target_arrival_delay_min": 10.0, "target_delay_change_min": 15.0},
                    {"sample_id": 1, "target_arrival_delay_min": 50.0, "target_delay_change_min": -10.0},
                ]
            )
            p1_targ = _make_target_df(
                [
                    {"sample_id": 5, "target_arrival_delay_min": 40.0, "target_delay_change_min": 10.0},
                    {"sample_id": 3, "target_arrival_delay_min": 15.0, "target_delay_change_min": 0.0},
                    {"sample_id": 4, "target_arrival_delay_min": 90.0, "target_delay_change_min": -30.0},
                ]
            )

        p0_feat.to_parquet(data_root / "validation" / "features" / "000.parquet", index=False)
        p0_targ.to_parquet(data_root / "validation" / "targets" / "000.parquet", index=False)
        p1_feat.to_parquet(data_root / "validation" / "features" / "001.parquet", index=False)
        p1_targ.to_parquet(data_root / "validation" / "targets" / "001.parquet", index=False)

        lookup_map = {
            1: {"L1": (2, -35.0), "L2": (5, -8.0), "L3": (10, -12.0)},
            2: {"L3": (12, 12.0), "L4": (25, 10.0), "L5": (50, 8.0)},
            # Supported zero correction at L1: must NOT be counted as baseline fallback
            3: {"L1": (5, 0.0), "L2": (8, 0.0), "L5": (40, 2.0)},
            4: {"L1": (12, -28.0), "L2": (15, -20.0), "L5": (30, -10.0)},
            # Sparse sample: only L5 supported at s=3 (L4 missing due to missing train_type_normalized)
            5: {"L5": (22, 8.0)},
        }
        predictor = _SyntheticFixturePredictor(lookup_map, shuffle_predictions=True)
        return model_dir, data_root, out_dir, predictor

    def test_full_fixture_pipeline_outputs_parity_and_support_crosscheck(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir, data_root, out_dir, predictor = self._build_fixture_workspace(root)

            # Create an optional Stage 3A raw prediction file matching M0 within 1e-12
            s3a_raw = root / "stage3a_raw.parquet"
            pd.DataFrame(
                {
                    "sample_id": np.array([5, 3, 1, 4, 2], dtype=np.int64),
                    "predicted_delay_min": np.array([30.0, 15.0, 60.0, 120.0, -5.0], dtype=np.float64),
                }
            ).to_parquet(s3a_raw, index=False)

            # Create an optional validation_support.parquet with one intentional L2 mismatch on sample 1
            sup_path = root / "validation_support.parquet"
            pd.DataFrame(
                {
                    "sample_id": np.array([1, 2, 3, 4, 5], dtype=np.int64),
                    "L1_journey_count": np.array([2, 0, 5, 12, 0], dtype=np.int64),
                    "L2_journey_count": np.array([99, 0, 8, 15, 0], dtype=np.int64),
                    "L3_journey_count": np.array([10, 12, 0, 0, 0], dtype=np.int64),
                    "L4_journey_count": np.array([0, 25, 0, 0, 0], dtype=np.int64),
                    "L5_journey_count": np.array([0, 50, 40, 30, 22], dtype=np.int64),
                }
            ).to_parquet(sup_path, index=False)

            result = run_evaluation(
                model_dir=model_dir,
                data_root=data_root,
                output_dir=out_dir,
                predictor=predictor,
                stage3a_raw_predictions=s3a_raw,
                stage3a_overall_csv=None,
                validation_support_path=sup_path,
                expected_validation_rows=5,
                bootstrap_replicates=200,
                bootstrap_seed=42,
                fixture_mode=True,
            )

            # All 6 deliverables exist
            for fname in (
                "leaderboard.csv",
                "subgroup_metrics.csv",
                "comparison.parquet",
                "selected_config.json",
                "run_manifest.json",
                "validation_report.md",
            ):
                self.assertTrue((out_dir / fname).is_file(), f"Missing output {fname}")

            lb = pd.read_csv(out_dir / "leaderboard.csv")
            self.assertEqual(len(lb), 33)
            self.assertEqual(lb["n_samples"].unique().tolist(), [5])
            self.assertEqual(lb["n_journeys"].unique().tolist(), [4])

            # Supported zero correction on sample 3 must NOT count as fallback in H2_s3_k10:
            # At s=3, H2 uses L1 -> supported on sample 3 (cnt=5, med=0.0) and sample 4 (cnt=12, med=-28.0) -> 2/5 covered, 3/5 fallback = 0.6.
            h2_s3 = lb.loc[lb["config_id"] == "H2_s3_k10"].iloc[0]
            self.assertAlmostEqual(float(h2_s3["fallback_rate"]), 0.6, places=12)
            self.assertAlmostEqual(float(h2_s3["coverage"]), 0.4, places=12)

            # Verify lookup_batch was reused across the 33 configs (2 partitions in Pass 1 + 2 partitions in Pass 2 = 4 calls, not 33*2)
            self.assertEqual(predictor.lookup_calls, 4)

            # Verify M0 signed bias uses actual - predicted:
            # Sample 1: 50-60=-10, Sample 2: 10-(-5)=+15, Sample 3: 15-15=0, Sample 4: 90-120=-30, Sample 5: 40-30=+10
            # Mean = (-10 + 15 + 0 - 30 + 10) / 5 = -3.0 min
            m0_row = lb.loc[lb["config_id"] == "M0"].iloc[0]
            self.assertAlmostEqual(float(m0_row["bias_min"]), -3.0, places=12)

            # Verify subgroup signed bias for train 12004 (samples 1 & 3, across uneven partitions 000 & 001):
            # M0 errors = [-10, 0] -> bias = -5.0; H2_s3_k10 (s1 fallback 60->-10, s3 L1 0->0) -> bias = -5.0
            sub = pd.read_csv(out_dir / "subgroup_metrics.csv")
            m0_12004 = sub.loc[
                (sub["config_id"] == "M0")
                & (sub["dimension"] == "train_12004")
                & (sub["bin"] == "12004")
            ].iloc[0]
            self.assertAlmostEqual(float(m0_12004["bias_min"]), -5.0, places=12)
            m0_other = sub.loc[
                (sub["config_id"] == "M0")
                & (sub["dimension"] == "train_12004")
                & (sub["bin"] == "other_trains")
            ].iloc[0]
            # Samples 2 (+15), 4 (-30), 5 (+10) -> mean = -5/3
            self.assertAlmostEqual(float(m0_other["bias_min"]), -5.0 / 3.0, places=12)

            # Check empty subgroups exist cleanly with NaN metrics (e.g., delay_bucket 1:[0, 15) has 0 rows)
            empty_rows = sub.loc[sub["n_samples"] == 0]
            self.assertGreater(len(empty_rows), 0)
            self.assertTrue(empty_rows["mae_min"].isna().all())

            # Check Stage 3A raw parity exact match, unverified summary parity when CSV absent, and support mismatch detection
            run_manifest = json.loads((out_dir / "run_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(run_manifest["stage3a_parity"]["raw_parity_status"], "exact_match")
            self.assertEqual(run_manifest["stage3a_parity"]["summary_parity_status"], "unverified")
            self.assertEqual(
                run_manifest["scoring_conventions"]["error_definition"],
                "e = target_arrival_delay_min - predicted_delay_min",
            )
            self.assertEqual(run_manifest["validation_support_cross_check"]["status"], "mismatches_found")
            self.assertEqual(
                run_manifest["validation_support_cross_check"]["level_mismatches"]["L2"]["mismatched_rows"],
                1,
            )

            # Verify report explicitly labels synthetic fixture mode
            report_text = (out_dir / "validation_report.md").read_text(encoding="utf-8")
            self.assertIn("SYNTHETIC FIXTURE RUN", report_text)

            # Re-verify comparison.parquet exact columns and 1-to-1 sample coverage
            comp = pd.read_parquet(out_dir / "comparison.parquet")
            self.assertEqual(len(comp), 5)
            self.assertEqual(set(comp["sample_id"].tolist()), {1, 2, 3, 4, 5})
            for col in (
                "sample_id",
                "journey_id",
                "target_arrival_delay_min",
                "M0_predicted_delay_min",
                "H1_predicted_delay_min",
                "H2_predicted_delay_min",
                "H3_predicted_delay_min",
                "H4_predicted_delay_min",
                "selected_predicted_delay_min",
            ):
                self.assertIn(col, comp.columns)

    def test_zero_m0_mae_retains_m0_and_handles_undefined_gain_pct(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir, data_root, out_dir, predictor = self._build_fixture_workspace(
                root, zero_m0_mae=True
            )
            result = run_evaluation(
                model_dir=model_dir,
                data_root=data_root,
                output_dir=out_dir,
                predictor=predictor,
                stage3a_overall_csv=None,
                expected_validation_rows=5,
                bootstrap_replicates=100,
                bootstrap_seed=42,
                fixture_mode=True,
            )
            sel = result["selected_config"]
            self.assertTrue(sel["recommend_retain_m0"])
            self.assertEqual(sel["selected"]["variant"], "M0")
            self.assertEqual(sel["selected"]["mae_min"], 0.0)
            self.assertIsNone(sel["selected"]["gain_vs_m0_pct"])

    def test_corrupted_prediction_identity_fails_loudly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir, data_root, out_dir, predictor = self._build_fixture_workspace(root)
            predictor._corrupt_identity = True
            with self.assertRaises(ValueError):
                run_evaluation(
                    model_dir=model_dir,
                    data_root=data_root,
                    output_dir=out_dir,
                    predictor=predictor,
                    stage3a_overall_csv=None,
                    expected_validation_rows=5,
                    fixture_mode=True,
                )

    def test_wrong_expected_validation_row_count_fails_loudly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir, data_root, out_dir, predictor = self._build_fixture_workspace(root)
            with self.assertRaises(ValueError):
                run_evaluation(
                    model_dir=model_dir,
                    data_root=data_root,
                    output_dir=out_dir,
                    predictor=predictor,
                    stage3a_overall_csv=None,
                    expected_validation_rows=1_518_787,
                    fixture_mode=True,
                )

    def test_auto_discovers_support_under_data_support_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir, data_root, out_dir, predictor = self._build_fixture_workspace(root)
            support_dir = data_root / "support"
            support_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(
                {
                    "sample_id": np.array([1, 2, 3, 4, 5], dtype=np.int64),
                    "L1_journey_count": np.array([2, 0, 5, 12, 0], dtype=np.int64),
                    "L1_sample_count": np.array([2, 0, 5, 12, 0], dtype=np.int64),
                    "L2_journey_count": np.array([5, 0, 8, 15, 0], dtype=np.int64),
                    "L2_sample_count": np.array([5, 0, 8, 15, 0], dtype=np.int64),
                    "L3_journey_count": np.array([10, 12, 0, 0, 0], dtype=np.int64),
                    "L3_sample_count": np.array([10, 12, 0, 0, 0], dtype=np.int64),
                    "L4_journey_count": np.array([0, 25, 0, 0, 0], dtype=np.int64),
                    "L4_sample_count": np.array([0, 25, 0, 0, 0], dtype=np.int64),
                    "L5_journey_count": np.array([0, 50, 40, 30, 22], dtype=np.int64),
                    "L5_sample_count": np.array([0, 50, 40, 30, 22], dtype=np.int64),
                }
            ).to_parquet(support_dir / "validation_support.parquet", index=False)

            result = run_evaluation(
                model_dir=model_dir,
                data_root=data_root,
                output_dir=out_dir,
                predictor=predictor,
                stage3a_overall_csv=None,
                expected_validation_rows=5,
                bootstrap_replicates=100,
                bootstrap_seed=42,
                fixture_mode=True,
            )
            cross = result["run_manifest"]["validation_support_cross_check"]
            self.assertTrue(cross["checked"])
            self.assertEqual(cross["status"], "exact_match")
            self.assertTrue(cross["id_exact_match"])
            for lvl in LEVELS_SPECIFIC_TO_GENERAL:
                self.assertEqual(cross["level_mismatches"][lvl]["mismatched_rows"], 0)

    def test_integration_with_historical_predictor_fixture(self) -> None:
        try:
            from models.historical.inference.predictor import HistoricalPredictor
        except ModuleNotFoundError:
            self.skipTest("HistoricalPredictor unavailable")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir, data_root, out_dir, _ = self._build_fixture_workspace(root)
            # Populate valid L1-L5 rows with real hashes so HistoricalPredictor.from_fixture loads them.
            l1 = pd.DataFrame(
                {
                    "train_no": pd.Series(["12004", "12301"], dtype="string"),
                    "current_station_code": pd.Series(["GZB", "NDLS"], dtype="string"),
                    "destination_station_code": pd.Series(["ON", "CNB"], dtype="string"),
                    "delay_bucket": pd.Series([2, 5], dtype="int8"),
                    "sample_count": pd.Series([6, 15], dtype="int64"),
                    "journey_count": pd.Series([5, 12], dtype="int64"),
                    "median_change": pd.Series([0.0, -28.0], dtype="float64"),
                    "mean_change": pd.Series([0.5, -26.0], dtype="float64"),
                    "q25": pd.Series([-2.0, -35.0], dtype="float64"),
                    "q75": pd.Series([2.0, -20.0], dtype="float64"),
                }
            )
            l2 = pd.DataFrame(
                {
                    "train_no": pd.Series(["12004", "12301"], dtype="string"),
                    "current_station_code": pd.Series(["GZB", "NDLS"], dtype="string"),
                    "destination_station_code": pd.Series(["CNB", "CNB"], dtype="string"),
                    "sample_count": pd.Series([7, 20], dtype="int64"),
                    "journey_count": pd.Series([5, 15], dtype="int64"),
                    "median_change": pd.Series([-8.0, -20.0], dtype="float64"),
                    "mean_change": pd.Series([-7.5, -19.0], dtype="float64"),
                    "q25": pd.Series([-12.0, -30.0], dtype="float64"),
                    "q75": pd.Series([-4.0, -10.0], dtype="float64"),
                }
            )
            l3 = pd.DataFrame(
                {
                    "current_station_code": pd.Series(["GZB", "NDLS"], dtype="string"),
                    "destination_station_code": pd.Series(["CNB", "ALJN"], dtype="string"),
                    "delay_bucket": pd.Series([4, 0], dtype="int8"),
                    "sample_count": pd.Series([15, 18], dtype="int64"),
                    "journey_count": pd.Series([10, 12], dtype="int64"),
                    "median_change": pd.Series([-12.0, 12.0], dtype="float64"),
                    "mean_change": pd.Series([-11.0, 11.5], dtype="float64"),
                    "q25": pd.Series([-18.0, 6.0], dtype="float64"),
                    "q75": pd.Series([-6.0, 18.0], dtype="float64"),
                }
            )
            l4 = pd.DataFrame(
                {
                    "train_type_normalized": pd.Series(["EXPRESS"], dtype="string"),
                    "duration_bucket": pd.Series([2], dtype="int8"),
                    "delay_bucket": pd.Series([0], dtype="int8"),
                    "sample_count": pd.Series([40], dtype="int64"),
                    "journey_count": pd.Series([25], dtype="int64"),
                    "median_change": pd.Series([10.0], dtype="float64"),
                    "mean_change": pd.Series([9.5], dtype="float64"),
                    "q25": pd.Series([4.0], dtype="float64"),
                    "q75": pd.Series([15.0], dtype="float64"),
                }
            )
            l5 = pd.DataFrame(
                {
                    "duration_bucket": pd.Series([2, 3, 4], dtype="int8"),
                    "delay_bucket": pd.Series([0, 3, 5], dtype="int8"),
                    "sample_count": pd.Series([80, 35, 50], dtype="int64"),
                    "journey_count": pd.Series([50, 22, 30], dtype="int64"),
                    "median_change": pd.Series([8.0, 8.0, -10.0], dtype="float64"),
                    "mean_change": pd.Series([8.0, 7.5, -9.0], dtype="float64"),
                    "q25": pd.Series([2.0, 3.0, -15.0], dtype="float64"),
                    "q75": pd.Series([14.0, 12.0, -5.0], dtype="float64"),
                }
            )
            tables = {"L1": l1, "L2": l2, "L3": l3, "L4": l4, "L5": l5}
            files_meta: dict[str, Any] = {}
            for lvl, df in tables.items():
                p = model_dir / f"{lvl}.parquet"
                df.to_parquet(p, index=False, compression="zstd")
                files_meta[lvl] = {
                    "path": f"{lvl}.parquet",
                    "rows": int(len(df)),
                    "sha256": sha256_file(p),
                }
            manifest = {
                "contract_version": CONTRACT_VERSION,
                "release": EXPECTED_RELEASE,
                "split": "train",
                "training_rows": 200,
                "keys": {k: list(v) for k, v in KEYS.items()},
                "delay_edges": list(DELAY_EDGES),
                "duration_edges": list(DURATION_EDGES),
                "files": files_meta,
            }
            (model_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

            real_predictor = HistoricalPredictor.from_fixture(model_dir)
            result = run_evaluation(
                model_dir=model_dir,
                data_root=data_root,
                output_dir=out_dir,
                predictor=real_predictor,
                stage3a_overall_csv=None,
                expected_validation_rows=5,
                bootstrap_replicates=100,
                bootstrap_seed=42,
                fixture_mode=True,
            )
            self.assertEqual(len(result["leaderboard"]), 33)
            self.assertTrue((out_dir / "validation_report.md").is_file())


class TestDirectStage3AParityAndStrictSupportVerification(unittest.TestCase):
    def _base_lookup_df(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "sample_id": np.array([10, 20, 30, 40], dtype=np.int64),
                "L1_journey_count": np.array([0, 2, 5, 12], dtype=np.int64),
                "L2_journey_count": np.array([0, 5, 8, 15], dtype=np.int64),
                "L3_journey_count": np.array([3, 10, 0, 1], dtype=np.int64),
                "L4_journey_count": np.array([25, 0, 4, 20], dtype=np.int64),
                "L5_journey_count": np.array([50, 40, 30, 22], dtype=np.int64),
            }
        )

    def test_stage3a_direct_bias_parity_and_missing_csv_unverified(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            comp_path = root / "comparison.parquet"
            pd.DataFrame(
                {
                    "sample_id": np.array([1, 2], dtype=np.int64),
                    "M0_predicted_delay_min": np.array([40.0, 50.0], dtype=np.float64),
                }
            ).to_parquet(comp_path, index=False)

            s3a_csv = root / "overall_metrics.csv"
            pd.DataFrame(
                [
                    {
                        "split": "validation",
                        "n_samples": 2,
                        "n_journeys": 1,
                        "mae_min": 10.0,
                        "rmse_min": 10.0,
                        "median_ae_min": 10.0,
                        "bias_min": 10.0,  # Stage 3A actual - predicted = +10.0
                        "p90_ae_min": 10.0,
                        "p95_ae_min": 10.0,
                        "acc_within_5m_pct": 0.0,
                        "acc_within_10m_pct": 100.0,
                        "acc_within_15m_pct": 100.0,
                    }
                ]
            ).to_csv(s3a_csv, index=False)

            m0_metrics = {
                "n_samples": 2,
                "n_journeys": 1,
                "mae_min": 10.0,
                "rmse_min": 10.0,
                "median_ae_min": 10.0,
                "bias_min": 10.0,  # Direct match (no negation)
                "p90_ae_min": 10.0,
                "p95_ae_min": 10.0,
                "within_5_min": 0.0,
                "within_10_min": 1.0,
                "within_15_min": 1.0,
            }
            matched = check_stage3a_parity(
                m0_metrics=m0_metrics,
                comparison_parquet_path=comp_path,
                stage3a_overall_csv=s3a_csv,
            )
            self.assertEqual(matched["summary_parity_status"], "exact_match")
            self.assertIn("bias_min", matched["summary_comparisons"])
            self.assertNotIn("bias_min_sign_adjusted", matched["summary_comparisons"])
            self.assertAlmostEqual(
                float(matched["summary_comparisons"]["bias_min"]["abs_diff"]), 0.0, places=12
            )

            # Opposite sign must NOT pass as exact_match
            m0_wrong_sign = {**m0_metrics, "bias_min": -10.0}
            mismatched = check_stage3a_parity(
                m0_metrics=m0_wrong_sign,
                comparison_parquet_path=comp_path,
                stage3a_overall_csv=s3a_csv,
            )
            self.assertEqual(mismatched["summary_parity_status"], "mismatch")
            self.assertAlmostEqual(
                float(mismatched["summary_comparisons"]["bias_min"]["abs_diff"]), 20.0, places=12
            )

            # Unavailable Stage 3A CSV must report unverified without fabricating numbers
            missing = check_stage3a_parity(
                m0_metrics=m0_metrics,
                comparison_parquet_path=comp_path,
                stage3a_overall_csv=root / "does_not_exist.csv",
            )
            self.assertEqual(missing["summary_parity_status"], "unverified")
            self.assertFalse(missing["summary_csv_checked"])
            self.assertEqual(missing["summary_comparisons"], {})

    def test_strict_support_check_passes_with_shuffled_ids_and_genuine_zeros(self) -> None:
        lookups = self._base_lookup_df()
        with tempfile.TemporaryDirectory() as tmp:
            sup_path = Path(tmp) / "validation_support.parquet"
            shuffled = lookups.iloc[[2, 0, 3, 1]].reset_index(drop=True)
            shuffled.to_parquet(sup_path, index=False)

            res = cross_check_validation_support(sup_path, lookups, strict=True)
            self.assertEqual(res["status"], "exact_match")
            self.assertTrue(res["id_exact_match"])
            self.assertEqual(res["levels_compared"], ["L1", "L2", "L3", "L4", "L5"])
            for lvl in LEVELS_SPECIFIC_TO_GENERAL:
                self.assertEqual(res["level_mismatches"][lvl]["mismatched_rows"], 0)

    def test_strict_support_check_rejects_all_invalid_conditions(self) -> None:
        lookups = self._base_lookup_df()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. Missing file
            with self.assertRaises(FileNotFoundError):
                cross_check_validation_support(root / "missing.parquet", lookups, strict=True)

            # 2. Differing sample_ids
            bad_ids = lookups.copy()
            bad_ids.loc[0, "sample_id"] = 999
            p = root / "diff_ids.parquet"
            bad_ids.to_parquet(p, index=False)
            with self.assertRaises(ValueError):
                cross_check_validation_support(p, lookups, strict=True)

            # 3. Duplicate sample_ids
            dup_ids = pd.concat([lookups.iloc[:3], lookups.iloc[:1]], ignore_index=True)
            p = root / "dup_ids.parquet"
            dup_ids.to_parquet(p, index=False)
            with self.assertRaises(ValueError):
                cross_check_validation_support(p, lookups, strict=True)

            # 4. One missing required level (L4 absent)
            missing_l4 = lookups.drop(columns=["L4_journey_count"])
            p = root / "missing_l4.parquet"
            missing_l4.to_parquet(p, index=False)
            with self.assertRaises(ValueError):
                cross_check_validation_support(p, lookups, strict=True)

            # 5. Null count (must NOT be coerced to 0 even where lookup count is 0!)
            null_cnt = lookups.copy()
            null_cnt["L1_journey_count"] = pd.Series([pd.NA, 2, 5, 12], dtype="Int64")
            p = root / "null_cnt.parquet"
            null_cnt.to_parquet(p, index=False)
            with self.assertRaises(ValueError):
                cross_check_validation_support(p, lookups, strict=True)

            # 6. Negative count
            neg_cnt = lookups.copy()
            neg_cnt.loc[1, "L2_journey_count"] = -1
            p = root / "neg_cnt.parquet"
            neg_cnt.to_parquet(p, index=False)
            with self.assertRaises(ValueError):
                cross_check_validation_support(p, lookups, strict=True)

            # 7. Fractional count
            frac_cnt = lookups.copy()
            frac_cnt["L3_journey_count"] = np.array([3.5, 10.0, 0.0, 1.0], dtype=np.float64)
            p = root / "frac_cnt.parquet"
            frac_cnt.to_parquet(p, index=False)
            with self.assertRaises(ValueError):
                cross_check_validation_support(p, lookups, strict=True)

            # 8. String / non-numeric count
            str_cnt = lookups.copy()
            str_cnt["L5_journey_count"] = pd.Series(["50", "40", "30", "22"], dtype="string")
            p = root / "str_cnt.parquet"
            str_cnt.to_parquet(p, index=False)
            with self.assertRaises(ValueError):
                cross_check_validation_support(p, lookups, strict=True)

            # 9. Valid int64 count mismatch
            diff_cnt = lookups.copy()
            diff_cnt.loc[2, "L5_journey_count"] = 31
            p = root / "diff_cnt.parquet"
            diff_cnt.to_parquet(p, index=False)
            with self.assertRaises(ValueError):
                cross_check_validation_support(p, lookups, strict=True)

    def test_production_mode_rejects_missing_level_and_publishes_no_report(self) -> None:
        helper = TestEndToEndFixtureEvaluation()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir, data_root, out_dir, predictor = helper._build_fixture_workspace(root)

            # Write a support file missing L5_journey_count at the auto-discovered default path
            support_dir = data_root / "support"
            support_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(
                {
                    "sample_id": np.array([1, 2, 3, 4, 5], dtype=np.int64),
                    "L1_journey_count": np.array([2, 0, 5, 12, 0], dtype=np.int64),
                    "L2_journey_count": np.array([5, 0, 8, 15, 0], dtype=np.int64),
                    "L3_journey_count": np.array([10, 12, 0, 0, 0], dtype=np.int64),
                    "L4_journey_count": np.array([0, 25, 0, 0, 0], dtype=np.int64),
                }
            ).to_parquet(support_dir / "validation_support.parquet", index=False)

            with self.assertRaises(ValueError):
                run_evaluation(
                    model_dir=model_dir,
                    data_root=data_root,
                    output_dir=out_dir,
                    predictor=predictor,
                    stage3a_overall_csv=None,
                    expected_validation_rows=5,
                    bootstrap_replicates=50,
                    bootstrap_seed=42,
                    fixture_mode=False,
                )

            # No successful evaluation artifacts may be left behind in out_dir
            for fname in (
                "leaderboard.csv",
                "subgroup_metrics.csv",
                "comparison.parquet",
                "selected_config.json",
                "run_manifest.json",
                "validation_report.md",
            ):
                self.assertFalse(
                    (out_dir / fname).exists(),
                    f"Output {fname} must not exist after failed support verification",
                )

    def test_production_mode_rejects_missing_support_file_and_disabling_support_check(self) -> None:
        helper = TestEndToEndFixtureEvaluation()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir, data_root, out_dir, predictor = helper._build_fixture_workspace(root)

            # Missing support file in production mode fails before creating any outputs
            with self.assertRaises(FileNotFoundError):
                run_evaluation(
                    model_dir=model_dir,
                    data_root=data_root,
                    output_dir=out_dir,
                    predictor=predictor,
                    stage3a_overall_csv=None,
                    expected_validation_rows=5,
                    fixture_mode=False,
                )
            self.assertFalse(out_dir.exists())

            # Attempting to bypass support check in production mode is rejected
            with self.assertRaises(ValueError):
                run_evaluation(
                    model_dir=model_dir,
                    data_root=data_root,
                    output_dir=out_dir,
                    predictor=predictor,
                    stage3a_overall_csv=None,
                    require_support_check=False,
                    expected_validation_rows=5,
                    fixture_mode=False,
                )


if __name__ == "__main__":
    unittest.main()
