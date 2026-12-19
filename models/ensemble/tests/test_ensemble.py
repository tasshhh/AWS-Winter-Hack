"""Comprehensive deterministic synthetic test suite for models/ensemble (Section 20).

Strictly uses tiny synthetic fixtures in temporary directories — never touches
any production V2.2 dataset, Stage 3B/3C parquet, or sealed split.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from models.ensemble.blends import (
    PREDEFINED_ENSEMBLES,
    compute_linear_blend,
    compute_median_blend,
    evaluate_predefined_ensembles,
    generate_simplex_grid,
    run_convex_weight_search,
    validate_convex_weights,
)
from models.ensemble.bootstrap import (
    build_bootstrap_spec_from_predictions,
    compute_paired_journey_bootstrap_batch,
)
from models.ensemble.config import (
    CONTRACT_VERSION,
    EXPECTED_G1_EXPERIMENT,
    EXPECTED_G1_RUN_ID,
    EXPECTED_G4_EXPERIMENT,
    EXPECTED_G4_RUN_ID,
    EXPECTED_H4_CONFIG_ID,
    EXPECTED_H4_K,
    EXPECTED_H4_MIN_SUPPORT,
    EXPECTED_H4_VARIANT,
    RELEASE_NAME,
    EnsembleConfig,
)
from models.ensemble.correlations import compute_error_correlations, safe_pearson, safe_spearman
from models.ensemble.diagnostics import (
    build_subgroup_definitions,
    compute_complementarity,
    compute_oracle_diagnostics,
    compute_service_regressions,
    compute_subgroup_metrics,
    run_temporal_robustness,
)
from models.ensemble.inputs import InputIntegrityError, load_and_validate_inputs
from models.ensemble.metrics import (
    build_group_index,
    compute_full_metrics,
    compute_signed_errors,
    exact_linear_quantiles,
    sha256_file,
    write_json_strict,
)
from models.ensemble.reporting import (
    OutputOverwriteError,
    check_output_dir_safe,
    package_results_zip,
)
from models.ensemble.run import run_ensemble_experiment


def _make_synthetic_evaluation_dir(
    root: Path,
    *,
    df: pd.DataFrame | None = None,
    status: str = "complete",
    h4_config_id: str = EXPECTED_H4_CONFIG_ID,
    h4_min_support: int = EXPECTED_H4_MIN_SUPPORT,
    h4_k: float = EXPECTED_H4_K,
    corrupt_hash: bool = False,
    with_enrichment: bool = False,
) -> tuple[Path, Path, Path, Path]:
    """Create a complete synthetic Stage 3C evaluation directory + optional V2.2 validation context."""
    eval_dir = root / "eval"
    gb_local = root / "gb_local"
    hist_root = root / "historical"
    v22_root = root / "v22"
    eval_dir.mkdir(parents=True, exist_ok=True)
    gb_local.mkdir(parents=True, exist_ok=True)
    hist_root.mkdir(parents=True, exist_ok=True)
    v22_root.mkdir(parents=True, exist_ok=True)

    if df is None:
        # Includes leading-zero train_no ('01025'), negative delays/predictions, ties, opposite-sign errors.
        df = pd.DataFrame(
            {
                "sample_id": np.array([101, 102, 103, 104, 105, 106, 107, 108], dtype=np.int64),
                "journey_id": np.array([10, 10, 20, 20, 30, 30, 40, 40], dtype=np.int64),
                "train_no": ["01025", "01025", "12004", "12004", "12003", "12003", "01025", "01025"],
                "actual_delay_min": np.array([-5.0, 20.0, 40.0, 130.0, 10.0, 0.0, 60.0, 25.0], dtype=np.float64),
                "M0_predicted_delay_min": np.array([-10.0, 5.0, 10.0, 125.0, 20.0, 15.0, 30.0, 0.0], dtype=np.float64),
                "H4_s1_k10_predicted_delay_min": np.array([-4.0, 16.0, 34.0, 120.0, 14.0, 2.0, 50.0, 30.0], dtype=np.float64),
                "g1_v1": np.array([-6.0, 24.0, 44.0, 138.0, 8.0, -2.0, 66.0, 22.0], dtype=np.float64),
                "g4_v1": np.array([-5.0, 22.0, 38.0, 134.0, 12.0, 1.0, 56.0, 28.0], dtype=np.float64),
            }
        )

    comp_path = eval_dir / "comparison.parquet"
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, comp_path)
    comp_sha = sha256_file(comp_path)
    if corrupt_hash:
        comp_sha = "0" * 64

    # Build matching leaderboard.csv when df is valid.
    lb_rows = []
    try:
        gidx = build_group_index(df["journey_id"].to_numpy(dtype=np.int64), df["train_no"].astype(str).to_numpy(dtype=object))
        actual = df["actual_delay_min"].to_numpy(dtype=np.float64)
        for run_id, col in (
            ("M0", "M0_predicted_delay_min"),
            ("H4_s1_k10", "H4_s1_k10_predicted_delay_min"),
            ("g1_v1", "g1_v1"),
            ("g4_v1", "g4_v1"),
        ):
            m = compute_full_metrics(actual, df[col].to_numpy(dtype=np.float64), group_index=gidx)
            lb_rows.append({"run_id": run_id, **m})
    except Exception:
        # Deliberately malformed df test cases still need a leaderboard.csv file on disk.
        lb_rows = [{"run_id": r, "pair_mae": 0.0} for r in ("M0", "H4_s1_k10", "g1_v1", "g4_v1")]
    pd.DataFrame(lb_rows).to_csv(eval_dir / "leaderboard.csv", index=False)

    fake_data_id = "a" * 64
    fake_h4_sha = "b" * 64
    fake_g1_m = "c" * 64
    fake_g1_p = "d" * 64
    fake_g4_m = "e" * 64
    fake_g4_p = "f" * 64

    manifest = {
        "contract_version": CONTRACT_VERSION,
        "status": status,
        "release": RELEASE_NAME,
        "comparison_id": "synthetic_v1",
        "data_id": fake_data_id,
        "split": "validation",
        "population": {
            "pairs": int(len(df)),
            "journeys": int(df["journey_id"].nunique()) if "journey_id" in df.columns else 0,
            "trains": int(df["train_no"].nunique()) if "train_no" in df.columns else 0,
        },
        "selected_h4_identity": {
            "selected_config": {
                "config_id": h4_config_id,
                "variant": EXPECTED_H4_VARIANT,
                "min_support": h4_min_support,
                "k": h4_k,
                "model_manifest_sha256": fake_h4_sha,
            }
        },
        "run_inventory": [
            {
                "run_id": EXPECTED_G1_RUN_ID,
                "experiment": EXPECTED_G1_EXPERIMENT,
                "weight_mode": "pair",
                "data_id": fake_data_id,
                "model_sha256": fake_g1_m,
                "prediction_sha256": fake_g1_p,
                "rows": int(len(df)),
            },
            {
                "run_id": EXPECTED_G4_RUN_ID,
                "experiment": EXPECTED_G4_EXPERIMENT,
                "weight_mode": "sqrt_journey",
                "data_id": fake_data_id,
                "model_sha256": fake_g4_m,
                "prediction_sha256": fake_g4_p,
                "rows": int(len(df)),
            },
        ],
        "output_hashes": {
            "comparison.parquet": comp_sha,
        },
    }
    write_json_strict(eval_dir / "manifest.json", manifest)

    if with_enrichment:
        ctx_dir = v22_root / "context" / "validation"
        tgt_dir = v22_root / "targets" / "validation"
        ctx_dir.mkdir(parents=True, exist_ok=True)
        tgt_dir.mkdir(parents=True, exist_ok=True)

        ctx_df = pd.DataFrame(
            {
                "sample_id": df["sample_id"].to_numpy(dtype=np.int64),
                "journey_id": df["journey_id"].to_numpy(dtype=np.int64),
                "train_no": df["train_no"].astype(str),
                "train_type_normalized": ["EMU", "EMU", "SHT", "SHT", "RAJ", "RAJ", "TOD", "TOD"],
                "current_station_code": ["NDLS", "GZB", "CNB", "TDL", "NDLS", "ALD", "NDLS", "GZB"],
                "destination_station_code": ["GZB", "CNB", "NDLS", "NDLS", "ALD", "CNB", "GZB", "CNB"],
                "current_zone": ["NR", "NR", "NCR", "NCR", "NR", "NCR", "NR", "NR"],
                "destination_zone": ["NR", "NCR", "NR", "NR", "NCR", "NCR", "NR", "NCR"],
                "current_delay_min": df["M0_predicted_delay_min"].to_numpy(dtype=np.float64),
                "scheduled_segment_duration_min": np.array([20.0, 45.0, 90.0, 180.0, 260.0, 50.0, 25.0, 300.0]),
                "prediction_timestamp_ist": pd.to_datetime(
                    [
                        "2026-01-02T08:00:00+05:30",
                        "2026-01-02T09:00:00+05:30",
                        "2026-01-07T22:00:00+05:30",  # Journey 20 crosses Jan 8 00:00 cutoff!
                        "2026-01-08T01:00:00+05:30",
                        "2026-01-10T10:00:00+05:30",
                        "2026-01-10T11:00:00+05:30",
                        "2026-01-12T10:00:00+05:30",
                        "2026-01-12T12:00:00+05:30",
                    ]
                ),
            }
        )
        pq.write_table(pa.Table.from_pandas(ctx_df, preserve_index=False), ctx_dir / "000.parquet")

        tgt_df = pd.DataFrame(
            {
                "sample_id": df["sample_id"].to_numpy(dtype=np.int64),
                "target_arrival_delay_min": df["actual_delay_min"].to_numpy(dtype=np.float64),
                "destination_reported_at_ist": pd.to_datetime(
                    [
                        "2026-01-02T10:00:00+05:30",
                        "2026-01-02T11:00:00+05:30",
                        "2026-01-08T02:00:00+05:30",  # Crosses cutoff
                        "2026-01-08T04:00:00+05:30",
                        "2026-01-10T14:00:00+05:30",
                        "2026-01-10T15:00:00+05:30",
                        "2026-01-12T13:00:00+05:30",
                        "2026-01-12T15:00:00+05:30",
                    ]
                ),
            }
        )
        pq.write_table(pa.Table.from_pandas(tgt_df, preserve_index=False), tgt_dir / "000.parquet")

        # Provide validation_support.parquet for L1 support testing (including 0 support).
        sup_dir = hist_root / "data" / "support"
        sup_dir.mkdir(parents=True, exist_ok=True)
        sup_df = pd.DataFrame(
            {
                "sample_id": df["sample_id"].to_numpy(dtype=np.int64),
                "L1_journey_count": np.array([0, 1, 3, 7, 15, 25, 0, 10], dtype=np.int64),
            }
        )
        pq.write_table(pa.Table.from_pandas(sup_df, preserve_index=False), sup_dir / "validation_support.parquet")

    return eval_dir, gb_local, hist_root, v22_root


class TestMetricsAndBlends(unittest.TestCase):
    def test_signed_error_convention_and_negative_delays(self) -> None:
        actual = np.array([-10.0, 25.0, 0.0])
        pred = np.array([-15.0, 30.0, 0.0])
        e = compute_signed_errors(actual, pred)
        # Positive = arrived later than predicted (-10 - (-15) = +5).
        np.testing.assert_allclose(e, np.array([5.0, -5.0, 0.0]))

    def test_weighted_average_and_median_ensemble(self) -> None:
        h4 = np.array([10.0, -4.0, 100.0])
        g1 = np.array([20.0, 6.0, 40.0])
        g4 = np.array([30.0, 2.0, 70.0])

        blend = compute_linear_blend(h4, g1, g4, 0.50, 0.25, 0.25)
        np.testing.assert_allclose(blend, np.array([17.5, 0.0, 77.5]))

        med = compute_median_blend(h4, g1, g4)
        np.testing.assert_allclose(med, np.array([20.0, 2.0, 70.0]))

    def test_pair_journey_train_mae_and_global_quantiles(self) -> None:
        # Journey 1 (train '00123'): 3 rows with |e| = 0, 6, 12 -> journey mean = 6.0
        # Journey 2 (train '00123'): 1 row  with |e| = 10 -> journey mean = 10.0
        # Journey 3 (train '12004'): 2 rows with |e| = 2, 4 -> journey mean = 3.0
        actual = np.array([0.0, 6.0, 12.0, 10.0, 2.0, 4.0])
        pred = np.zeros(6)
        jids = np.array([1, 1, 1, 2, 3, 3], dtype=np.int64)
        trains = np.array(["00123", "00123", "00123", "00123", "12004", "12004"], dtype=object)

        m = compute_full_metrics(actual, pred, journey_ids=jids, train_nos=trains)
        # Pair MAE: (0+6+12+10+2+4)/6 = 34/6
        self.assertAlmostEqual(m["pair_mae"], 34.0 / 6.0, places=12)
        # Equal-journey MAE: (6.0 + 10.0 + 3.0) / 3 = 19/3
        self.assertAlmostEqual(m["journey_mae"], 19.0 / 3.0, places=12)
        # Equal-train MAE: train '00123' mean = (0+6+12+10)/4 = 7.0; train '12004' mean = 3.0 -> mean = 5.0
        self.assertAlmostEqual(m["train_mae"], 5.0, places=12)
        # Global quantiles match np.quantile(..., method='linear')
        expected_q = np.quantile(actual, [0.5, 0.9, 0.95, 0.99], method="linear")
        self.assertAlmostEqual(m["p50_ae"], float(expected_q[0]), places=12)
        self.assertAlmostEqual(m["p90_ae"], float(expected_q[1]), places=12)
        self.assertAlmostEqual(m["p95_ae"], float(expected_q[2]), places=12)
        self.assertAlmostEqual(m["p99_ae"], float(expected_q[3]), places=12)
        self.assertAlmostEqual(m["within_5_min"], 3.0 / 6.0, places=12)
        self.assertAlmostEqual(m["within_10_min"], 5.0 / 6.0, places=12)
        self.assertAlmostEqual(m["within_15_min"], 1.0, places=12)
        self.assertAlmostEqual(m["within_30_min"], 1.0, places=12)

    def test_exact_linear_quantiles_matches_numpy(self) -> None:
        rng = np.random.default_rng(7)
        arr = rng.normal(loc=15.0, scale=20.0, size=1001)
        q = exact_linear_quantiles(arr, (0.5, 0.9, 0.95, 0.99))
        for p in (0.5, 0.9, 0.95, 0.99):
            self.assertAlmostEqual(q[p], float(np.quantile(arr, p, method="linear")), places=12)

    def test_convex_weight_constraints_and_grid_size_231(self) -> None:
        validate_convex_weights(0.5, 0.25, 0.25)
        with self.assertRaises(ValueError):
            validate_convex_weights(-0.1, 0.6, 0.5)
        with self.assertRaises(ValueError):
            validate_convex_weights(0.5, 0.5, 0.1)

        grid = generate_simplex_grid(0.05)
        self.assertEqual(len(grid), 231)
        # Verify uniqueness and exact convex sum.
        int_tuples = {(ih, i1, i4) for ih, i1, i4, _, _, _ in grid}
        self.assertEqual(len(int_tuples), 231)
        for ih, i1, i4, wh, w1, w4 in grid:
            self.assertEqual(ih + i1 + i4, 20)
            self.assertGreaterEqual(wh, 0.0)
            self.assertGreaterEqual(w1, 0.0)
            self.assertGreaterEqual(w4, 0.0)
            self.assertAlmostEqual(wh + w1 + w4, 1.0, places=12)
        # Individual pure models included.
        self.assertIn((20, 0, 0), int_tuples)
        self.assertIn((0, 20, 0), int_tuples)
        self.assertIn((0, 0, 20), int_tuples)

    def test_predefined_ensembles_all_ten_evaluated(self) -> None:
        self.assertEqual(len(PREDEFINED_ENSEMBLES), 10)
        actual = np.array([10.0, 20.0, 30.0, 40.0])
        m0 = np.array([0.0, 0.0, 0.0, 0.0])
        h4 = np.array([8.0, 22.0, 28.0, 42.0])
        g1 = np.array([12.0, 18.0, 32.0, 38.0])
        g4 = np.array([11.0, 19.0, 29.0, 41.0])
        jids = np.array([1, 1, 2, 2], dtype=np.int64)
        trains = np.array(["10001", "10001", "10002", "10002"], dtype=object)

        lb = evaluate_predefined_ensembles(actual, m0, h4, g1, g4, journey_ids=jids, train_nos=trains)
        # 4 base + 10 predefined = 14 rows
        self.assertEqual(len(lb), 14)
        # Opposite-sign symmetric errors between H4 and G1 mean E1 = 0.5*H4 + 0.5*G1 has 0 MAE!
        e1_row = lb.loc[lb["candidate_id"] == "E1"].iloc[0]
        self.assertAlmostEqual(float(e1_row["pair_mae"]), 0.0, places=12)


class TestCorrelationsComplementarityOracle(unittest.TestCase):
    def test_correlations_constant_and_identical_predictions(self) -> None:
        # Constant residual array handled explicitly without error.
        r_const, reason = safe_pearson(np.array([5.0, 5.0, 5.0]), np.array([1.0, 2.0, 3.0]))
        self.assertTrue(math.isnan(r_const))
        self.assertEqual(reason, "first_array_constant")

        rs_const, s_reason = safe_spearman(np.array([5.0, 5.0, 5.0]), np.array([5.0, 5.0, 5.0]))
        self.assertTrue(math.isnan(rs_const))
        self.assertEqual(s_reason, "both_arrays_constant")

        # Identical model predictions yield correlation 1.0 and 0 disagreement.
        actual = np.array([10.0, 20.0, 30.0, 50.0])
        p_same = np.array([8.0, 25.0, 29.0, 40.0])
        bundle = compute_error_correlations(
            actual,
            {"H4_s1_k10": p_same, "g1_v1": p_same.copy(), "g4_v1": p_same.copy()},
        )
        self.assertAlmostEqual(float(bundle.signed_pearson.loc["H4_s1_k10", "g1_v1"]), 1.0, places=12)
        self.assertAlmostEqual(float(bundle.prediction_disagreement["mean_abs_disagreement_min"].max()), 0.0, places=12)

    def test_opposite_sign_residuals_ties_and_complementarity_reconciliation(self) -> None:
        # Sample 0: actual=10, H4=14 (e=-4, over), G1=6 (e=+4, under), G4=10 (e=0, best) -> opposite sign H4 vs G1, actual between
        # Sample 1: actual=20, H4=20, G1=20, G4=20 -> exact 3-way tie
        # Sample 2: actual=30, H4=25 (e=+5, under), G1=20 (e=+10, under), G4=28 (e=+2, under) -> both underpredict, G4 best
        # Sample 3: actual=15, H4=14 (|e|=1, best), G1=25 (|e|=10), G4=35 (|e|=20) -> H4 improves >=5 and >=15
        actual = np.array([10.0, 20.0, 30.0, 15.0])
        preds = {
            "H4_s1_k10": np.array([14.0, 20.0, 25.0, 14.0]),
            "g1_v1": np.array([6.0, 20.0, 20.0, 25.0]),
            "g4_v1": np.array([10.0, 20.0, 28.0, 35.0]),
        }
        comp_df, three_way = compute_complementarity(actual, preds)
        pair_h4_g1 = comp_df.loc[comp_df["comparison"] == "H4_s1_k10_vs_g1_v1"].iloc[0]
        # Sample 0 is a tie in |e| (4 vs 4), Sample 1 is a tie (0 vs 0), Sample 2 H4 wins, Sample 3 H4 wins
        self.assertEqual(int(pair_h4_g1["a_better_count"]), 2)
        self.assertEqual(int(pair_h4_g1["b_better_count"]), 0)
        self.assertEqual(int(pair_h4_g1["tie_count"]), 2)
        self.assertEqual(int(pair_h4_g1["opposite_sign_count"]), 2)  # Samples 0 and 3 (H4 e=+1 vs G1 e=-10)
        self.assertEqual(int(pair_h4_g1["actual_between_preds_count"]), 3)  # Samples 0, 1, 3

        # Mutually exclusive three-way partitions sum exactly to N=4.
        self.assertEqual(three_way["best_model_partition"]["sum_check"], 4)
        self.assertEqual(three_way["catboost_vs_h4_partition"]["sum_check"], 4)
        self.assertEqual(three_way["best_model_partition"]["ties_count"], 1)  # Sample 1

    def test_oracle_and_continuous_blend_distinction(self) -> None:
        # Opposite-sign errors: H4=+10, G1=-10, G4=+10 -> discrete oracle AE=10, but 0.5*H4+0.5*G1 has AE=0!
        actual = np.array([0.0, 0.0])
        h4 = np.array([10.0, 10.0])
        g1 = np.array([-10.0, -10.0])
        g4 = np.array([10.0, 10.0])
        gidx = build_group_index(np.array([1, 2], dtype=np.int64), np.array(["T1", "T2"], dtype=object))

        oracle = compute_oracle_diagnostics(actual, h4, g1, g4, group_index=gidx, candidate_pair_maes={"E1": 0.0})
        per_sample = oracle.loc[oracle["oracle_level"] == "per_sample"].iloc[0]
        self.assertAlmostEqual(float(per_sample["oracle_pair_mae"]), 10.0, places=12)
        # Continuous blend E1 achieves 0.0 MAE, strictly better than discrete oracle 10.0.
        e1_cap = oracle.loc[oracle["candidate_id"] == "E1"].iloc[0]
        self.assertAlmostEqual(float(e1_cap["oracle_pair_mae"]), 0.0, places=12)


class TestBootstrapAndTemporal(unittest.TestCase):
    def test_bootstrap_reproducibility_and_journey_level_resampling(self) -> None:
        # 4 journeys with identical gain = +2.0 min per sample -> bootstrap CI must collapse tightly to [2.0, 2.0].
        actual = np.array([10.0, 10.0, 10.0, 10.0, 10.0, 10.0])
        h4 = np.array([15.0, 15.0, 15.0, 15.0, 15.0, 15.0])  # |e| = 5
        cand = np.array([13.0, 13.0, 13.0, 13.0, 13.0, 13.0])  # |e| = 3 -> delta = +2
        gidx = build_group_index(np.array([1, 1, 2, 2, 3, 4], dtype=np.int64), np.array(["T1"] * 6, dtype=object))

        spec = build_bootstrap_spec_from_predictions("E1", "test", actual, h4, cand, gidx)
        b1 = compute_paired_journey_bootstrap_batch([spec], gidx.journey_counts, n_replicates=200, seed=42)
        b2 = compute_paired_journey_bootstrap_batch([spec], gidx.journey_counts, n_replicates=200, seed=42)
        pd.testing.assert_frame_equal(b1, b2)
        self.assertAlmostEqual(float(b1.iloc[0]["point_pair_gain_min"]), 2.0, places=12)
        self.assertAlmostEqual(float(b1.iloc[0]["pair_ci_low_min"]), 2.0, places=12)
        self.assertAlmostEqual(float(b1.iloc[0]["pair_ci_high_min"]), 2.0, places=12)

        # Varying gains across journeys verify journey-level clustering and deterministic paired sampling.
        cand_var = np.array([10.0, 10.0, 15.0, 15.0, 19.0, 11.0])  # journey gains: +5, 0, -4, +4
        spec_v = build_bootstrap_spec_from_predictions("E2", "var", actual, h4, cand_var, gidx)
        bv1 = compute_paired_journey_bootstrap_batch([spec_v], gidx.journey_counts, n_replicates=300, seed=42)
        bv2 = compute_paired_journey_bootstrap_batch([spec_v], gidx.journey_counts, n_replicates=300, seed=42)
        pd.testing.assert_frame_equal(bv1, bv2)
        self.assertLess(float(bv1.iloc[0]["pair_ci_low_min"]), float(bv1.iloc[0]["pair_ci_high_min"]))

    def test_temporal_cutoff_excludes_boundary_crossing_journeys(self) -> None:
        # Journey 1: strictly early (max dest < Jan 8)
        # Journey 2: crosses cutoff (pred Jan 7 23:00, dest Jan 8 01:00) -> MUST be excluded
        # Journey 3: strictly late (min pred >= Jan 8)
        actual = np.array([10.0, 12.0, 50.0, 55.0, 20.0, 22.0])
        h4 = np.array([12.0, 14.0, 10.0, 15.0, 22.0, 24.0])
        g1 = np.array([10.0, 12.0, 50.0, 55.0, 20.0, 22.0])
        g4 = np.array([11.0, 13.0, 40.0, 45.0, 21.0, 23.0])
        jids = np.array([1, 1, 2, 2, 3, 3], dtype=np.int64)
        trains = np.array(["T1", "T1", "T2", "T2", "T3", "T3"], dtype=object)
        pred_ts = pd.Series(
            [
                "2026-01-03T10:00:00+05:30",
                "2026-01-03T11:00:00+05:30",
                "2026-01-07T23:00:00+05:30",
                "2026-01-07T23:30:00+05:30",
                "2026-01-09T10:00:00+05:30",
                "2026-01-09T11:00:00+05:30",
            ]
        )
        dest_ts = pd.Series(
            [
                "2026-01-03T13:00:00+05:30",
                "2026-01-03T14:00:00+05:30",
                "2026-01-08T01:00:00+05:30",
                "2026-01-08T02:00:00+05:30",
                "2026-01-09T13:00:00+05:30",
                "2026-01-09T14:00:00+05:30",
            ]
        )
        t_df, meta = run_temporal_robustness(
            actual,
            h4,
            g1,
            g4,
            journey_ids=jids,
            train_nos=trains,
            prediction_timestamps=pred_ts,
            destination_reported_timestamps=dest_ts,
            cutoff_ist="2026-01-08T00:00:00+05:30",
            weight_step=0.25,
        )
        self.assertTrue(meta["available"])
        self.assertEqual(meta["early_journeys"], 1)
        self.assertEqual(meta["late_journeys"], 1)
        self.assertEqual(meta["boundary_crossing_journeys_excluded"], 1)
        self.assertEqual(meta["boundary_crossing_pairs_excluded"], 2)
        self.assertEqual(meta["total_pairs_reconciled"], 6)
        self.assertFalse(t_df.empty)


class TestIntegrityAndIntegration(unittest.TestCase):
    def _cfg(self, eval_dir: Path, gb_local: Path, hist_root: Path, v22_root: Path, out_dir: Path) -> EnsembleConfig:
        return EnsembleConfig(
            experiment_id="synth_test",
            mode="full",
            evaluation_dir=eval_dir,
            gb_local_root=gb_local,
            historical_root=hist_root,
            v22_release_root=v22_root,
            output_dir=out_dir,
            weight_step=0.25,
            bootstrap_replicates=50,
            seed=42,
            generate_plots=True,
            verify_production_population=False,
            verify_expected_hashes=False,
            expected_population=None,
        )

    def test_rejects_duplicate_sample_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            df = pd.DataFrame(
                {
                    "sample_id": np.array([1, 1], dtype=np.int64),
                    "journey_id": np.array([10, 10], dtype=np.int64),
                    "train_no": ["01025", "01025"],
                    "actual_delay_min": [10.0, 20.0],
                    "M0_predicted_delay_min": [5.0, 15.0],
                    "H4_s1_k10_predicted_delay_min": [8.0, 18.0],
                    "g1_v1": [9.0, 19.0],
                    "g4_v1": [9.5, 19.5],
                }
            )
            eval_dir, gb, hist, v22 = _make_synthetic_evaluation_dir(root, df=df)
            with self.assertRaisesRegex(InputIntegrityError, "duplicate sample_id"):
                load_and_validate_inputs(self._cfg(eval_dir, gb, hist, v22, root / "out"))

    def test_rejects_missing_sample_ids_and_missing_predictions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            df_null_id = pd.DataFrame(
                {
                    "sample_id": pd.array([1, pd.NA], dtype="Int64"),
                    "journey_id": np.array([10, 10], dtype=np.int64),
                    "train_no": ["01025", "01025"],
                    "actual_delay_min": [10.0, 20.0],
                    "M0_predicted_delay_min": [5.0, 15.0],
                    "H4_s1_k10_predicted_delay_min": [8.0, 18.0],
                    "g1_v1": [9.0, 19.0],
                    "g4_v1": [9.5, 19.5],
                }
            )
            eval_dir, gb, hist, v22 = _make_synthetic_evaluation_dir(root / "c1", df=df_null_id)
            with self.assertRaisesRegex(InputIntegrityError, "null/missing"):
                load_and_validate_inputs(self._cfg(eval_dir, gb, hist, v22, root / "out1"))

            df_nan_pred = pd.DataFrame(
                {
                    "sample_id": np.array([1, 2], dtype=np.int64),
                    "journey_id": np.array([10, 10], dtype=np.int64),
                    "train_no": ["01025", "01025"],
                    "actual_delay_min": [10.0, 20.0],
                    "M0_predicted_delay_min": [5.0, 15.0],
                    "H4_s1_k10_predicted_delay_min": [8.0, 18.0],
                    "g1_v1": [9.0, np.nan],
                    "g4_v1": [9.5, 19.5],
                }
            )
            eval_dir2, gb2, hist2, v22_2 = _make_synthetic_evaluation_dir(root / "c2", df=df_nan_pred)
            with self.assertRaisesRegex(InputIntegrityError, "null/missing"):
                load_and_validate_inputs(self._cfg(eval_dir2, gb2, hist2, v22_2, root / "out2"))

            df_inf_pred = pd.DataFrame(
                {
                    "sample_id": np.array([1, 2], dtype=np.int64),
                    "journey_id": np.array([10, 10], dtype=np.int64),
                    "train_no": ["01025", "01025"],
                    "actual_delay_min": [10.0, 20.0],
                    "M0_predicted_delay_min": [5.0, 15.0],
                    "H4_s1_k10_predicted_delay_min": [8.0, 18.0],
                    "g1_v1": [9.0, np.inf],
                    "g4_v1": [9.5, 19.5],
                }
            )
            eval_dir3, gb3, hist3, v22_3 = _make_synthetic_evaluation_dir(root / "c3", df=df_inf_pred)
            with self.assertRaisesRegex(InputIntegrityError, "non-finite"):
                load_and_validate_inputs(self._cfg(eval_dir3, gb3, hist3, v22_3, root / "out3"))

    def test_rejects_corrupt_hash_wrong_h4_config_and_incomplete_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            e1, gb1, h1, v1 = _make_synthetic_evaluation_dir(root / "h", corrupt_hash=True)
            with self.assertRaisesRegex(InputIntegrityError, "SHA-256 mismatch"):
                load_and_validate_inputs(self._cfg(e1, gb1, h1, v1, root / "o1"))

            e2, gb2, h2, v2 = _make_synthetic_evaluation_dir(
                root / "w", h4_config_id="H4_s3_k10", h4_min_support=3
            )
            with self.assertRaisesRegex(InputIntegrityError, "Wrong H4 configuration"):
                load_and_validate_inputs(self._cfg(e2, gb2, h2, v2, root / "o2"))

            e3, gb3, h3, v3 = _make_synthetic_evaluation_dir(root / "inc", status="in_progress")
            with self.assertRaisesRegex(InputIntegrityError, "incomplete"):
                load_and_validate_inputs(self._cfg(e3, gb3, h3, v3, root / "o3"))

    def test_preserves_leading_zeros_and_handles_unavailable_subgroups(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # with_enrichment=False -> V2.2 validation context absent -> subgroup dimensions explicitly marked unavailable.
            eval_dir, gb, hist, v22 = _make_synthetic_evaluation_dir(root, with_enrichment=False)
            loaded = load_and_validate_inputs(self._cfg(eval_dir, gb, hist, v22, root / "out"))
            self.assertIn("01025", set(loaded.df["train_no"].tolist()))
            self.assertTrue(loaded.audit["comparison_schema"]["train_no_leading_zeros_present"])

            dims, unavail = build_subgroup_definitions(loaded.df, loaded.group_index)
            dim_names = {d[0] for d in dims}
            self.assertIn("current_delay_group", dim_names)
            self.assertIn("train_12004", dim_names)
            self.assertIn("train_category", unavail)
            self.assertIn("scheduled_duration_group", unavail)
            self.assertIn("l1_support_bin", unavail)

    def test_enrichment_supports_raw_string_journey_id_decoded_from_sample_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Use V2.2-style encoded sample_ids where journey_id = sample_id // 1_000_000
            df = pd.DataFrame(
                {
                    "sample_id": np.array([10_000_001, 10_000_002, 20_000_001, 20_000_002], dtype=np.int64),
                    "journey_id": np.array([10, 10, 20, 20], dtype=np.int64),
                    "train_no": ["04688", "04688", "12004", "12004"],
                    "actual_delay_min": np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64),
                    "M0_predicted_delay_min": np.array([5.0, 15.0, 25.0, 35.0], dtype=np.float64),
                    "H4_s1_k10_predicted_delay_min": np.array([8.0, 18.0, 28.0, 38.0], dtype=np.float64),
                    "g1_v1": np.array([9.0, 19.0, 29.0, 39.0], dtype=np.float64),
                    "g4_v1": np.array([8.5, 18.5, 28.5, 38.5], dtype=np.float64),
                }
            )
            eval_dir, gb, hist, v22 = _make_synthetic_evaluation_dir(root, df=df, with_enrichment=False)
            ctx_dir = v22 / "context" / "validation"
            ctx_dir.mkdir(parents=True, exist_ok=True)
            ctx_df = pd.DataFrame(
                {
                    "sample_id": df["sample_id"].to_numpy(dtype=np.int64),
                    "journey_id": ["04688|2026-01-01", "04688|2026-01-01", "12004|2026-01-02", "12004|2026-01-02"],
                    "train_no": ["04688", "04688", "12004", "12004"],
                    "train_type_normalized": ["EMU", "EMU", "SHT", "SHT"],
                    "current_station_code": ["NDLS", "GZB", "NDLS", "CNB"],
                    "destination_station_code": ["GZB", "CNB", "CNB", "ALD"],
                    "current_zone": ["NR", "NR", "NR", "NCR"],
                    "destination_zone": ["NR", "NCR", "NCR", "NCR"],
                    "current_delay_min": df["M0_predicted_delay_min"].to_numpy(dtype=np.float64),
                    "scheduled_segment_duration_min": np.array([25.0, 45.0, 120.0, 250.0]),
                    "prediction_timestamp_ist": pd.to_datetime(
                        [
                            "2026-01-01T08:00:00+05:30",
                            "2026-01-01T09:00:00+05:30",
                            "2026-01-02T08:00:00+05:30",
                            "2026-01-02T09:00:00+05:30",
                        ]
                    ),
                }
            )
            pq.write_table(pa.Table.from_pandas(ctx_df, preserve_index=False), ctx_dir / "000.parquet")

            loaded = load_and_validate_inputs(self._cfg(eval_dir, gb, hist, v22, root / "out"))
            self.assertEqual(loaded.enrichment_status["context_enrichment"]["status"], "verified")
            self.assertEqual(
                loaded.enrichment_status["context_enrichment"]["journey_id_mode"],
                "decoded_from_sample_id",
            )

    def test_end_to_end_pipeline_outputs_zip_and_refuses_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            eval_dir, gb, hist, v22 = _make_synthetic_evaluation_dir(root, with_enrichment=True)
            out_dir = root / "out" / "h4_g1_g4_synth"
            cfg = self._cfg(eval_dir, gb, hist, v22, out_dir)

            published = run_ensemble_experiment(cfg)
            self.assertEqual(published, out_dir)

            expected_files = [
                "manifest.json",
                "input_audit.json",
                "leaderboard.csv",
                "signed_error_pearson.csv",
                "signed_error_spearman.csv",
                "absolute_error_pearson.csv",
                "absolute_error_spearman.csv",
                "prediction_disagreement.csv",
                "complementarity.csv",
                "fixed_ensemble_results.csv",
                "weight_search.csv",
                "weight_search_top10.csv",
                "temporal_robustness.csv",
                "oracle_diagnostics.csv",
                "subgroup_metrics.csv",
                "per_train.csv",
                "service_regressions.csv",
                "bootstrap_intervals.csv",
                "analysis_report.md",
                "summary.json",
                "plots/signed_error_correlation_heatmap.png",
                "plots/absolute_error_correlation_heatmap.png",
                "plots/candidate_mae_comparison.png",
                "plots/improvement_over_h4_seconds.png",
                "plots/weight_search_simplex.png",
                "plots/subgroup_improvements.png",
            ]
            for rel in expected_files:
                self.assertTrue((out_dir / rel).is_file(), f"Missing expected output: {rel}")

            # Verify manifest hashes match actual files on disk.
            manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "complete")
            for rel, digest in manifest["output_hashes"].items():
                self.assertEqual(sha256_file(out_dir / rel), digest)

            # Verify leading zeros preserved in per_train.csv.
            pt = pd.read_csv(out_dir / "per_train.csv", dtype={"train_no": str})
            self.assertIn("01025", set(pt["train_no"].tolist()))

            # Refusal to overwrite completed output directory.
            with self.assertRaises(OutputOverwriteError):
                run_ensemble_experiment(cfg)

            # Refusal to overwrite partial/incomplete non-empty output directory.
            partial_dir = root / "out" / "partial_run"
            partial_dir.mkdir(parents=True, exist_ok=True)
            (partial_dir / "leaderboard.csv").write_text("partial", encoding="utf-8")
            with self.assertRaises(OutputOverwriteError):
                check_output_dir_safe(partial_dir)

            # Clean ZIP packaging works and excludes parquet/cbm files.
            zip_file = package_results_zip(out_dir)
            self.assertTrue(zip_file.is_file())
            with self.assertRaises(FileNotFoundError):
                package_results_zip(partial_dir)


if __name__ == "__main__":
    unittest.main()
