"""Deterministic synthetic tests for Stage D (H6 calibration & independent release audit).

Verifies:
  - Exact exceedance counts via searchsorted(right), negative margins, ties, monotonicity
  - Pooled fallback rule (>=100 pairs AND >=20 distinct journeys) and exact pooled reconstruction
  - Linear quantile parity and unmodified H4 point output
  - Sorted float64 arrays, checksums, save/load parity, corruption rejection, identity mismatch rejection
  - Forbidden partition path rejection (`test`, `boundary_quarantine`)
  - Fold chronology, zero train/score overlap, residual recomputation, duplicate ID rejection
  - Pair-weighted vs journey-equal interval & exceedance metrics (both tail misses, interval score, Brier, gap)
  - Long-segment underprediction flagging
  - Canonical HistoricalPredictor random spot-checking with fixed seed
  - End-to-end synthetic Stage 1 + Stage 2 execution, isolated replay/final dirs, AUDIT.ready.json, and review ZIP
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import norm

from models.historical.inference.predictor import (
    CONTRACT_VERSION as H4_CONTRACT_VERSION,
    DELAY_EDGES,
    DURATION_EDGES as H4_DURATION_EDGES,
    KEYS as H4_KEYS,
    LEVELS as H4_LEVELS,
    RELEASE_NAME as H4_RELEASE_NAME,
    TRAINING_SPLIT as H4_TRAINING_SPLIT,
    HistoricalPredictor,
    compute_delay_bucket,
    compute_duration_bucket,
)

from models.experiments.h4_dec15_jan15_v1.D.audit import (
    AuditFailure,
    assert_path_permitted,
    audit_combined_calibration_cohort,
    audit_fold_residuals_and_chronology,
    audit_index_and_training_folds,
    load_spotcheck_features_via_source_manifest,
    select_deterministic_sample_ids,
    sha256_int64_set,
    sha256_string_set,
    spotcheck_canonical_predictions,
    verify_all_upstream_markers,
    verify_model_identities,
    verify_original_artifacts,
    verify_supplied_residuals,
)
from models.experiments.h4_dec15_jan15_v1.D.config import (
    DEADLINE_MARGINS_MIN,
    DURATION_BUCKET_CODES,
    EXPERIMENT_ID,
    ORIGINAL_H4_MANIFEST_SHA256,
    REPO_ROOT,
    RoleDPaths,
)
from models.experiments.h4_dec15_jan15_v1.D.metrics import (
    compute_interval_score,
    evaluate_exceedances,
    evaluate_intervals,
    evaluate_point_diagnostics,
    flag_long_segment_underprediction,
)
from models.experiments.h4_dec15_jan15_v1.D.reporting import (
    build_frozen_test_protocol_markdown,
    build_review_zip,
)
from models.experiments.h4_dec15_jan15_v1.D.run_audit import (
    _normalize_oof_frame,
    check_upstream_readiness,
    run_stage1_and_stage2,
)
from models.experiments.h4_dec15_jan15_v1.D.u1_model import (
    DurationEmpiricalU1,
    GaussianBaselineU0,
    IdentityBinding,
    empirical_exceedance_prob_sorted,
    get_duration_bucket,
    get_duration_buckets,
    load_u1,
    sha256_file,
    verify_u1_parity,
)


def _fake_sha(ch: str) -> str:
    return (ch * 64)[:64]


def _write_synthetic_h4_model(model_dir: Path, *, shift_l5: float = 2.5) -> str:
    """Create a valid minimal 3B-v1 H4 model directory on disk and return manifest sha256."""
    model_dir.mkdir(parents=True, exist_ok=True)
    files_meta: dict[str, dict[str, object]] = {}

    # Build minimal valid tables for L1..L5 with non-null keys & consistent quartiles.
    l1 = pd.DataFrame(
        {
            "train_no": pd.Series(["12001"], dtype="string"),
            "current_station_code": pd.Series(["NDLS"], dtype="string"),
            "destination_station_code": pd.Series(["CNB"], dtype="string"),
            "delay_bucket": pd.Series([1], dtype="int8"),
            "sample_count": pd.Series([10], dtype="int64"),
            "journey_count": pd.Series([5], dtype="int64"),
            "median_change": pd.Series([shift_l5 + 3.0], dtype="float64"),
            "mean_change": pd.Series([shift_l5 + 3.5], dtype="float64"),
            "q25": pd.Series([shift_l5 + 1.0], dtype="float64"),
            "q75": pd.Series([shift_l5 + 5.0], dtype="float64"),
        }
    )
    l2 = pd.DataFrame(
        {
            "train_no": pd.Series(["12001"], dtype="string"),
            "current_station_code": pd.Series(["NDLS"], dtype="string"),
            "destination_station_code": pd.Series(["CNB"], dtype="string"),
            "sample_count": pd.Series([12], dtype="int64"),
            "journey_count": pd.Series([6], dtype="int64"),
            "median_change": pd.Series([shift_l5 + 2.0], dtype="float64"),
            "mean_change": pd.Series([shift_l5 + 2.1], dtype="float64"),
            "q25": pd.Series([shift_l5 + 0.5], dtype="float64"),
            "q75": pd.Series([shift_l5 + 4.0], dtype="float64"),
        }
    )
    l3 = pd.DataFrame(
        {
            "current_station_code": pd.Series(["NDLS"], dtype="string"),
            "destination_station_code": pd.Series(["CNB"], dtype="string"),
            "delay_bucket": pd.Series([1], dtype="int8"),
            "sample_count": pd.Series([15], dtype="int64"),
            "journey_count": pd.Series([8], dtype="int64"),
            "median_change": pd.Series([shift_l5 + 1.0], dtype="float64"),
            "mean_change": pd.Series([shift_l5 + 1.2], dtype="float64"),
            "q25": pd.Series([shift_l5 - 1.0], dtype="float64"),
            "q75": pd.Series([shift_l5 + 3.0], dtype="float64"),
        }
    )
    l4 = pd.DataFrame(
        {
            "train_type_normalized": pd.Series(["SUPERFAST"], dtype="string"),
            "duration_bucket": pd.Series([1], dtype="int8"),
            "delay_bucket": pd.Series([1], dtype="int8"),
            "sample_count": pd.Series([20], dtype="int64"),
            "journey_count": pd.Series([10], dtype="int64"),
            "median_change": pd.Series([shift_l5 + 0.5], dtype="float64"),
            "mean_change": pd.Series([shift_l5 + 0.5], dtype="float64"),
            "q25": pd.Series([shift_l5 - 2.0], dtype="float64"),
            "q75": pd.Series([shift_l5 + 2.0], dtype="float64"),
        }
    )
    l5_rows = []
    for dur_b in range(6):
        for del_b in range(7):
            l5_rows.append(
                {
                    "duration_bucket": np.int8(dur_b),
                    "delay_bucket": np.int8(del_b),
                    "sample_count": np.int64(30),
                    "journey_count": np.int64(15),
                    "median_change": float(shift_l5 + 0.5 * dur_b),
                    "mean_change": float(shift_l5 + 0.5 * dur_b),
                    "q25": float(shift_l5 - 3.0),
                    "q75": float(shift_l5 + 3.0 + dur_b),
                }
            )
    l5 = pd.DataFrame(l5_rows)

    tables = {"L1": l1, "L2": l2, "L3": l3, "L4": l4, "L5": l5}
    for level in H4_LEVELS:
        df = tables[level]
        p = model_dir / f"{level}.parquet"
        fields = []
        for col in df.columns:
            if col in ("train_no", "train_type_normalized", "current_station_code", "destination_station_code"):
                fields.append(pa.field(col, pa.string()))
            elif col in ("delay_bucket", "duration_bucket"):
                fields.append(pa.field(col, pa.int8()))
            elif col in ("sample_count", "journey_count"):
                fields.append(pa.field(col, pa.int64()))
            else:
                fields.append(pa.field(col, pa.float64()))
        table = pa.Table.from_pandas(df, schema=pa.schema(fields), preserve_index=False)
        pq.write_table(table, p)
        files_meta[level] = {
            "path": f"{level}.parquet",
            "rows": int(len(df)),
            "sha256": sha256_file(p),
        }

    manifest = {
        "contract_version": H4_CONTRACT_VERSION,
        "release": H4_RELEASE_NAME,
        "split": H4_TRAINING_SPLIT,
        "training_rows": 5000,
        "keys": {lvl: list(H4_KEYS[lvl]) for lvl in H4_LEVELS},
        "delay_edges": list(DELAY_EDGES),
        "duration_edges": list(H4_DURATION_EDGES),
        "files": files_meta,
    }
    mp = model_dir / "manifest.json"
    mp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return sha256_file(mp)


class TestU1CoreContract(unittest.TestCase):
    def test_duration_buckets_lower_inclusive(self) -> None:
        cases = [
            (0.0, 0),
            (29.9999, 0),
            (30.0, 1),
            (59.9999, 1),
            (60.0, 2),
            (119.9999, 2),
            (120.0, 3),
            (239.9999, 3),
            (240.0, 4),
            (479.9999, 4),
            (480.0, 5),
            (1200.0, 5),
        ]
        for val, exp in cases:
            self.assertEqual(get_duration_bucket(val), exp)
        np.testing.assert_array_equal(
            get_duration_buckets([c[0] for c in cases]),
            np.array([c[1] for c in cases], dtype=np.int8),
        )

    def test_exact_counts_negative_margins_ties_and_monotonicity(self) -> None:
        # Sorted residuals with negative values and repeated ties.
        r = np.array([-90.0, -30.0, -30.0, -5.0, 0.0, 0.0, 15.0, 15.0, 45.0, 90.0], dtype=np.float64)
        # Strict inequality R > M:
        expected = {
            -100.0: 10 / 10,
            -90.0: 9 / 10,
            -60.0: 9 / 10,
            -30.0: 7 / 10,  # skips both -30 ties
            -15.0: 7 / 10,
            -5.0: 6 / 10,
            0.0: 4 / 10,    # skips both 0 ties
            15.0: 2 / 10,   # skips both 15 ties
            30.0: 2 / 10,
            45.0: 1 / 10,
            60.0: 1 / 10,
            90.0: 0 / 10,
        }
        prev_p = 1.0
        for m in sorted(expected.keys()):
            p = empirical_exceedance_prob_sorted(r, m)
            self.assertAlmostEqual(p, expected[m], places=15)
            self.assertLessEqual(p, prev_p)  # non-increasing in M
            prev_p = p

        # Vectorized call over DEADLINE_MARGINS_MIN must be non-increasing.
        vec = empirical_exceedance_prob_sorted(r, np.asarray(DEADLINE_MARGINS_MIN))
        self.assertTrue(np.all(np.diff(vec) <= 0.0))

    def test_pooled_fallback_and_exact_pooled_reconstruction(self) -> None:
        rng = np.random.default_rng(7)
        # Bucket 0: 120 samples across 25 journeys -> meets >=100 AND >=20
        b0_r = rng.normal(0.0, 5.0, size=120)
        b0_d = np.full(120, 15.0)
        b0_j = np.tile(np.arange(1, 26), 5)[:120]
        # Bucket 1: 120 samples across only 10 journeys -> fails >=20 journeys -> pooled fallback
        b1_r = rng.normal(50.0, 10.0, size=120)
        b1_d = np.full(120, 45.0)
        b1_j = np.repeat(np.arange(100, 110), 12)
        # Bucket 2: 50 samples across 50 journeys -> fails >=100 samples -> pooled fallback
        b2_r = rng.normal(-20.0, 8.0, size=50)
        b2_d = np.full(50, 90.0)
        b2_j = np.arange(200, 250)

        res = np.concatenate([b0_r, b1_r, b2_r])
        durs = np.concatenate([b0_d, b1_d, b2_d])
        jids = np.concatenate([b0_j, b1_j, b2_j])

        identity = IdentityBinding(
            intended_model_role="F2_test",
            intended_model_manifest_sha256=_fake_sha("a"),
            source_fit_manifest_sha256s=(_fake_sha("b"),),
            calibration_mode="replay",
        )
        u1 = DurationEmpiricalU1.fit(res, durs, jids, identity=identity)

        self.assertFalse(u1.buckets[0].used_pooled_fallback)
        self.assertEqual(u1.buckets[0].raw_n_samples, 120)
        self.assertEqual(u1.buckets[0].raw_n_journeys, 25)

        self.assertTrue(u1.buckets[1].used_pooled_fallback)
        self.assertEqual(u1.buckets[1].raw_n_samples, 120)
        self.assertEqual(u1.buckets[1].raw_n_journeys, 10)
        self.assertEqual(u1.buckets[1].effective_n_samples, len(res))

        self.assertTrue(u1.buckets[2].used_pooled_fallback)
        self.assertEqual(u1.buckets[2].raw_n_samples, 50)
        self.assertEqual(u1.buckets[2].raw_n_journeys, 50)

        # Buckets 3, 4, 5 have 0 samples -> fallback to pooled
        for code in (3, 4, 5):
            self.assertTrue(u1.buckets[code].used_pooled_fallback)
            self.assertEqual(u1.buckets[code].raw_n_samples, 0)
            np.testing.assert_array_equal(
                u1.buckets[code].sorted_residuals, np.sort(res)
            )

        # Quantile parity with numpy linear interpolation
        for q in (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95):
            self.assertAlmostEqual(
                u1.buckets[0].quantile(q),
                float(np.quantile(b0_r, q, method="linear")),
                places=14,
            )
            self.assertAlmostEqual(
                u1.buckets[1].quantile(q),
                float(np.quantile(res, q, method="linear")),
                places=14,
            )

        # Quantile monotonicity across q
        qs = u1.buckets[0].quantiles([0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
        self.assertTrue(np.all(np.diff(qs) >= 0.0))

    def test_save_load_parity_checksum_and_identity_rejection(self) -> None:
        rng = np.random.default_rng(11)
        res = rng.normal(3.0, 12.0, size=300)
        durs = np.repeat([10.0, 45.0, 90.0], 100)
        jids = np.tile(np.arange(1, 26), 12)
        intended_sha = _fake_sha("c")
        wrong_sha = _fake_sha("d")

        identity = IdentityBinding(
            intended_model_role="FINAL_research_H4",
            intended_model_manifest_sha256=intended_sha,
            source_fit_manifest_sha256s=(_fake_sha("1"), _fake_sha("2")),
            calibration_mode="final_surrogate",
            surrogate_calibration_limitation="Surrogate test",
        )
        u1 = DurationEmpiricalU1.fit(res, durs, jids, identity=identity)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "final"
            u1.save(out_dir)

            # Refusal to overwrite existing artifact when overwrite=False
            with self.assertRaises(FileExistsError):
                u1.save(out_dir, overwrite=False)

            # Exact parity reload
            loaded = load_u1(out_dir, expected_model_manifest_sha256=intended_sha)
            verify_u1_parity(u1, loaded)

            # Reject incompatible point-model identity at load and at prediction time
            with self.assertRaises(ValueError):
                load_u1(out_dir, expected_model_manifest_sha256=wrong_sha)
            with self.assertRaises(ValueError):
                loaded.prediction_intervals(
                    np.array([10.0]),
                    bucket_codes=np.array([0], dtype=np.int8),
                    lower_q=0.10,
                    upper_q=0.90,
                    point_model_manifest_sha256=wrong_sha,
                )

            # Corrupt checksum in metadata -> rejected on reload
            meta_p = out_dir / "u1_distribution_metadata.json"
            payload = json.loads(meta_p.read_text(encoding="utf-8"))
            payload["arrays_file_sha256"] = _fake_sha("0")
            meta_p.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_u1(out_dir)

            # Tamper with array sort order AND update file sha -> rejected by sort check
            out_dir2 = Path(tmp) / "unsorted"
            u1.save(out_dir2)
            npz_p = out_dir2 / "u1_empirical_distributions.npz"
            meta_p2 = out_dir2 / "u1_distribution_metadata.json"
            with np.load(npz_p) as d:
                arrs = {k: d[k].copy() for k in d.files}
            arrs["pooled"] = arrs["pooled"][::-1]  # reversed -> unsorted
            np.savez_compressed(npz_p, **arrs)
            p2 = json.loads(meta_p2.read_text(encoding="utf-8"))
            p2["arrays_file_sha256"] = sha256_file(npz_p)
            meta_p2.write_text(json.dumps(p2), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_u1(out_dir2)

    def test_u0_gaussian_parity_and_point_preservation(self) -> None:
        u0 = GaussianBaselineU0(mean_min=0.0, std_min=30.0)
        for m in DEADLINE_MARGINS_MIN:
            self.assertAlmostEqual(
                u0.deadline_exceedance_prob(m),
                float(norm.sf(m / 30.0)),
                places=14,
            )
        preds = np.array([-5.0, 0.0, 12.5, 80.0], dtype=np.float64)
        preds_copy = preds.copy()
        lo, hi = u0.prediction_intervals(preds, lower_q=0.10, upper_q=0.90)
        np.testing.assert_array_equal(preds, preds_copy)
        np.testing.assert_allclose(0.5 * (lo + hi), preds, atol=1e-12)

    def test_combined_cohort_rejects_duplicates_and_post_jan16_labels(self) -> None:
        base = pd.DataFrame(
            {
                "sample_id": pd.Series([1, 2], dtype="int64"),
                "journey_id": pd.Series([10, 11], dtype="int64"),
                "destination_reported_at_ist": [
                    "2026-01-05T10:00:00+05:30",
                    "2026-01-06T10:00:00+05:30",
                ],
            }
        )
        dup_f2 = pd.DataFrame(
            {
                "sample_id": pd.Series([2, 3], dtype="int64"),
                "journey_id": pd.Series([20, 21], dtype="int64"),
                "destination_reported_at_ist": [
                    "2026-01-10T10:00:00+05:30",
                    "2026-01-11T10:00:00+05:30",
                ],
            }
        )
        with self.assertRaises(AuditFailure):
            audit_combined_calibration_cohort(base, dup_f2)

        late_f2 = pd.DataFrame(
            {
                "sample_id": pd.Series([3, 4], dtype="int64"),
                "journey_id": pd.Series([20, 21], dtype="int64"),
                "destination_reported_at_ist": [
                    "2026-01-15T23:59:59+05:30",
                    "2026-01-16T00:00:00+05:30",  # violates strict < Jan16
                ],
            }
        )
        with self.assertRaises(AuditFailure):
            audit_combined_calibration_cohort(base, late_f2)


class TestMetricsAndAuditGuards(unittest.TestCase):
    def test_pair_weighted_vs_journey_equal_and_tail_misses(self) -> None:
        # Journey 1 has 3 rows with residuals [0, 0, 0]; Journey 2 has 1 row with residual +100.
        # Calibration bucket 0 has uniform residuals [-10..+10] -> Q10=-8, Q90=+8.
        cal_r = np.linspace(-10.0, 10.0, 101)
        u1 = DurationEmpiricalU1.fit(
            cal_r,
            np.full(101, 10.0),
            np.arange(101),
            identity=IdentityBinding(
                intended_model_role="test",
                intended_model_manifest_sha256=_fake_sha("a"),
                source_fit_manifest_sha256s=(_fake_sha("b"),),
                calibration_mode="replay",
            ),
        )
        u0 = GaussianBaselineU0()
        eval_df = pd.DataFrame(
            {
                "sample_id": pd.Series([1, 2, 3, 4], dtype="int64"),
                "journey_id": pd.Series([10, 10, 10, 20], dtype="int64"),
                "actual_delay_min": [5.0, 5.0, 5.0, 105.0],
                "predicted_delay_min": [5.0, 5.0, 5.0, 5.0],
                "residual_min": [0.0, 0.0, 0.0, 100.0],
                "scheduled_segment_duration_min": [10.0, 10.0, 10.0, 10.0],
                "current_delay_min": [5.0, 5.0, 5.0, 5.0],
                "duration_bucket": np.array([0, 0, 0, 0], dtype=np.int8),
                "delay_bucket": np.array([1, 1, 1, 1], dtype=np.int8),
                "prediction_timestamp_ist": [
                    "2026-01-08T01:00:00+05:30",
                    "2026-01-08T02:00:00+05:30",
                    "2026-01-08T03:00:00+05:30",
                    "2026-01-09T01:00:00+05:30",
                ],
            }
        )
        int_df = evaluate_intervals(eval_df, u0, u1)
        u1_80_pw = int_df[
            (int_df["model"] == "U1")
            & (int_df["weighting"] == "pair_weighted")
            & (int_df["scope"] == "overall")
            & (int_df["interval_name"] == "central_80")
        ].iloc[0]
        u1_80_je = int_df[
            (int_df["model"] == "U1")
            & (int_df["weighting"] == "journey_equal")
            & (int_df["scope"] == "overall")
            & (int_df["interval_name"] == "central_80")
        ].iloc[0]

        # Pair-weighted: 3 of 4 covered (0.75), upper miss = 0.25, lower miss = 0.0
        self.assertAlmostEqual(float(u1_80_pw["empirical_coverage"]), 0.75, places=12)
        self.assertAlmostEqual(float(u1_80_pw["upper_tail_miss_rate"]), 0.25, places=12)
        self.assertAlmostEqual(float(u1_80_pw["lower_tail_miss_rate"]), 0.0, places=12)
        # Journey-equal: J10 (cov=1) and J20 (cov=0) -> 0.50 coverage, 0.50 upper miss
        self.assertAlmostEqual(float(u1_80_je["empirical_coverage"]), 0.50, places=12)
        self.assertAlmostEqual(float(u1_80_je["upper_tail_miss_rate"]), 0.50, places=12)

        exc_df = evaluate_exceedances(eval_df, u0, u1, margins_min=[-5.0, 0.0, 30.0])
        m30_pw = exc_df[
            (exc_df["model"] == "U1")
            & (exc_df["weighting"] == "pair_weighted")
            & (exc_df["scope"] == "overall")
            & (exc_df["margin_min"] == 30.0)
        ].iloc[0]
        m30_je = exc_df[
            (exc_df["model"] == "U1")
            & (exc_df["weighting"] == "journey_equal")
            & (exc_df["scope"] == "overall")
            & (exc_df["margin_min"] == 30.0)
        ].iloc[0]
        self.assertAlmostEqual(float(m30_pw["observed_frequency"]), 0.25, places=12)
        self.assertAlmostEqual(float(m30_je["observed_frequency"]), 0.50, places=12)
        self.assertAlmostEqual(
            float(m30_pw["predicted_minus_observed_gap"]),
            float(m30_pw["mean_predicted_prob"]) - 0.25,
            places=12,
        )

    def test_forbidden_paths_and_audit_guards(self) -> None:
        with self.assertRaises(AuditFailure):
            assert_path_permitted(Path("V2.2/Release/context/test/000.parquet"))
        with self.assertRaises(AuditFailure):
            assert_path_permitted(Path("V2.2/Release/targets/boundary_quarantine/000.parquet"))
        assert_path_permitted(Path("V2.2/Release/context/validation/000.parquet"))

        # Verify model identity rules
        res = verify_model_identities(
            original_h4_manifest_sha256=ORIGINAL_H4_MANIFEST_SHA256,
            f1_model_manifest_sha256=ORIGINAL_H4_MANIFEST_SHA256,
            f2_model_manifest_sha256=_fake_sha("2"),
            final_model_manifest_sha256=_fake_sha("3"),
        )
        self.assertTrue(res["distinct_fresh_identities_verified"])
        with self.assertRaises(AuditFailure):
            verify_model_identities(
                original_h4_manifest_sha256=ORIGINAL_H4_MANIFEST_SHA256,
                f1_model_manifest_sha256=ORIGINAL_H4_MANIFEST_SHA256,
                f2_model_manifest_sha256=_fake_sha("2"),
                final_model_manifest_sha256=_fake_sha("2"),  # FINAL == F2 forbidden
            )

    def test_fold_chronology_overlap_and_residual_recompute_guards(self) -> None:
        good_df = pd.DataFrame(
            {
                "sample_id": pd.Series([1, 2], dtype="int64"),
                "journey_id": pd.Series([100, 101], dtype="int64"),
                "actual_delay_min": [20.0, 35.0],
                "predicted_delay_min": [15.0, 25.0],
                "residual_min": [5.0, 10.0],
                "scheduled_segment_duration_min": [45.0, 300.0],
                "current_delay_min": [10.0, 20.0],
                "prediction_timestamp_ist": [
                    "2026-01-02T08:00:00+05:30",
                    "2026-01-05T10:00:00+05:30",
                ],
                "destination_reported_at_ist": [
                    "2026-01-02T09:00:00+05:30",
                    "2026-01-05T15:00:00+05:30",
                ],
            }
        )
        recomp, ok = audit_fold_residuals_and_chronology(
            good_df,
            fold_name="F1",
            window_start_ist="2026-01-01T00:00:00+05:30",
            window_end_ist="2026-01-08T00:00:00+05:30",
            train_journey_ids={999},
            expected_sample_ids=np.array([2, 1], dtype=np.int64),
        )
        self.assertTrue(ok["passed"])
        np.testing.assert_allclose(recomp, np.array([5.0, 10.0]))
        self.assertEqual(ok["residual_verification"]["n_checked"], 2)
        self.assertEqual(ok["residual_verification"]["mismatch_count"], 0)
        self.assertEqual(ok["residual_verification"]["max_abs_error_min"], 0.0)

        # Train/score journey overlap fails
        with self.assertRaises(AuditFailure):
            audit_fold_residuals_and_chronology(
                good_df,
                fold_name="F1",
                window_start_ist="2026-01-01T00:00:00+05:30",
                window_end_ist="2026-01-08T00:00:00+05:30",
                train_journey_ids={100},
            )

        # Residual sign / value mismatch fails
        bad_res = good_df.copy()
        bad_res.loc[0, "residual_min"] = -5.0
        with self.assertRaises(AuditFailure):
            audit_fold_residuals_and_chronology(
                bad_res,
                fold_name="F1",
                window_start_ist="2026-01-01T00:00:00+05:30",
                window_end_ist="2026-01-08T00:00:00+05:30",
            )

        # String journey_id values (matching Stage A index.parquet / Stage C oof.parquet)
        str_df = good_df.copy()
        str_df["journey_id"] = pd.Series(["12001_2026-01-02", "12002_2026-01-05"], dtype="string")
        _, ok_str = audit_fold_residuals_and_chronology(
            str_df,
            fold_name="F1",
            window_start_ist="2026-01-01T00:00:00+05:30",
            window_end_ist="2026-01-08T00:00:00+05:30",
            train_journey_ids={"12001_2025-12-20"},
        )
        self.assertTrue(ok_str["passed"])
        with self.assertRaises(AuditFailure):
            audit_fold_residuals_and_chronology(
                str_df,
                fold_name="F1",
                window_start_ist="2026-01-01T00:00:00+05:30",
                window_end_ist="2026-01-08T00:00:00+05:30",
                train_journey_ids={"12001_2026-01-02"},
            )

        # Destination after Jan8 cutoff fails
        bad_ts = good_df.copy()
        bad_ts.loc[1, "destination_reported_at_ist"] = "2026-01-08T00:00:00+05:30"
        with self.assertRaises(AuditFailure):
            audit_fold_residuals_and_chronology(
                bad_ts,
                fold_name="F1",
                window_start_ist="2026-01-01T00:00:00+05:30",
                window_end_ist="2026-01-08T00:00:00+05:30",
            )

    def test_canonical_h4_spotcheck_and_end_to_end_synthetic_pipeline(self) -> None:
        # Self-contained even in an isolated review environment without original repo artifacts.
        if (REPO_ROOT / "models" / "historical" / "artifacts" / "v1" / "manifest.json").is_file():
            orig_check = verify_original_artifacts(REPO_ROOT)
            self.assertTrue(orig_check["all_match"], f"Original artifacts check failed: {orig_check}")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            f1_model_dir = tmp_root / "models_f1"
            f2_model_dir = tmp_root / "models_f2"
            final_model_dir = tmp_root / "models_final"
            f1_sha = _write_synthetic_h4_model(f1_model_dir, shift_l5=1.0)
            f2_sha = _write_synthetic_h4_model(f2_model_dir, shift_l5=2.0)
            _write_synthetic_h4_model(final_model_dir, shift_l5=3.5)

            rng = np.random.default_rng(42)
            n_f1 = 240
            n_f2 = 240
            durs_cycle = np.array([15.0, 45.0, 90.0, 180.0, 300.0, 600.0])

            def _make_features(start_sid: int, start_jid: int, n: int) -> pd.DataFrame:
                df = pd.DataFrame(
                    {
                        "sample_id": pd.Series(np.arange(start_sid, start_sid + n, dtype=np.int64)),
                        "journey_id": pd.Series(np.repeat(np.arange(start_jid, start_jid + 30), 8), dtype="int64"),
                        "trigger_id": pd.Series(np.arange(1, n + 1, dtype=np.int64)),
                        "destination_event_id": pd.Series(np.arange(10001, 10001 + n, dtype=np.int64)),
                        "train_no": pd.Series(["12001"] * n, dtype="string"),
                        "train_type_normalized": pd.Series(["SUPERFAST"] * n, dtype="string"),
                        "current_station_code": pd.Series(["NDLS"] * n, dtype="string"),
                        "destination_station_code": pd.Series(["CNB"] * n, dtype="string"),
                        "current_delay_min": pd.Series(rng.uniform(0.0, 60.0, size=n), dtype="float64"),
                        "scheduled_segment_duration_min": pd.Series(
                            np.tile(durs_cycle, n // len(durs_cycle)), dtype="float64"
                        ),
                        "current_zone": pd.Series(["NR"] * n, dtype="string"),
                        "destination_zone": pd.Series(["NCR"] * n, dtype="string"),
                    }
                )
                df["delay_bucket"] = compute_delay_bucket(df["current_delay_min"])
                df["duration_bucket"] = compute_duration_bucket(df["scheduled_segment_duration_min"])
                return df

            f1_features = _make_features(1, 1, n_f1)
            f2_features = _make_features(1000, 500, n_f2)

            pred_f1 = HistoricalPredictor.from_fixture(f1_model_dir).predict_batch(
                f1_features, variant="H4", min_support=1, k=10.0
            )
            pred_f2 = HistoricalPredictor.from_fixture(f2_model_dir).predict_batch(
                f2_features, variant="H4", min_support=1, k=10.0
            )

            f1_actual = pred_f1["predicted_delay_min"].to_numpy() + rng.normal(0.0, 6.0, size=n_f1)
            f1_df = pd.DataFrame(
                {
                    "sample_id": f1_features["sample_id"],
                    "journey_id": f1_features["journey_id"],
                    "actual_delay_min": f1_actual,
                    "predicted_delay_min": pred_f1["predicted_delay_min"].to_numpy(),
                    "residual_min": f1_actual - pred_f1["predicted_delay_min"].to_numpy(),
                    "scheduled_segment_duration_min": f1_features["scheduled_segment_duration_min"],
                    "current_delay_min": f1_features["current_delay_min"],
                    "prediction_timestamp_ist": ["2026-01-03T08:00:00+05:30"] * n_f1,
                    "destination_reported_at_ist": ["2026-01-03T12:00:00+05:30"] * n_f1,
                }
            )

            # Inject strong positive drift on long segments (>=240 min) so underprediction flag triggers.
            drift = np.where(f2_features["scheduled_segment_duration_min"] >= 240.0, 25.0, 0.0)
            f2_actual = pred_f2["predicted_delay_min"].to_numpy() + rng.normal(0.0, 8.0, size=n_f2) + drift
            f2_df = pd.DataFrame(
                {
                    "sample_id": f2_features["sample_id"],
                    "journey_id": f2_features["journey_id"],
                    "actual_delay_min": f2_actual,
                    "predicted_delay_min": pred_f2["predicted_delay_min"].to_numpy(),
                    "residual_min": f2_actual - pred_f2["predicted_delay_min"].to_numpy(),
                    "scheduled_segment_duration_min": f2_features["scheduled_segment_duration_min"],
                    "current_delay_min": f2_features["current_delay_min"],
                    "prediction_timestamp_ist": ["2026-01-10T08:00:00+05:30"] * n_f2,
                    "destination_reported_at_ist": ["2026-01-10T12:00:00+05:30"] * n_f2,
                }
            )

            # Verify canonical spot-check passes on exact predictions and fails on perturbed ones.
            sc = spotcheck_canonical_predictions(
                model_dir=f2_model_dir,
                expected_model_manifest_sha256=f2_sha,
                features_df=f2_features,
                supplied_predictions=f2_df,
                require_production_training_rows=False,
                sample_size=50,
            )
            self.assertTrue(sc["passed"])
            self.assertEqual(sc["n_checked"], 50)

            bad_f2 = f2_df.copy()
            bad_f2["predicted_delay_min"] = bad_f2["predicted_delay_min"] + 1.0
            with self.assertRaises(AuditFailure):
                spotcheck_canonical_predictions(
                    model_dir=f2_model_dir,
                    expected_model_manifest_sha256=f2_sha,
                    features_df=f2_features,
                    supplied_predictions=bad_f2,
                    require_production_training_rows=False,
                    sample_size=50,
                )

            role_d_tmp = tmp_root / "D"
            role_d_tmp.mkdir(parents=True, exist_ok=True)
            (role_d_tmp / "dummy_code.py").write_text("# test\n", encoding="utf-8")

            paths = RoleDPaths(
                repo_root=tmp_root,
                experiment_root=tmp_root,
                role_d_dir=role_d_tmp,
            )
            result = run_stage1_and_stage2(
                paths=paths,
                f1_df=f1_df,
                f2_df=f2_df,
                f1_model_dir=f1_model_dir,
                f2_model_dir=f2_model_dir,
                final_model_dir=final_model_dir,
                f1_train_journeys={999999},
                f2_train_journeys={888888},
                f1_features_df=f1_features,
                f2_features_df=f2_features,
                run_continuity=False,
                require_production_orig_rows=False,
                require_original_artifacts=False,
                require_both_spotchecks=True,
                run_id="synthetic_e2e_test",
            )
            self.assertEqual(result["status"], "PASS")
            self.assertEqual(result["verdicts"]["data_integrity"]["verdict"], "PASS")
            self.assertEqual(result["verdicts"]["empirical_calibration"]["verdict"], "CONCERNS_EXPLORATORY")
            self.assertEqual(
                result["verdicts"]["deployment_readiness"]["verdict"],
                "HOLD_NOT_READY_FOR_PRODUCTION",
            )

            # Verify isolated replay and final artifact directories + AUDIT.ready.json + ZIP contents
            self.assertTrue((paths.replay_dir / "u1_empirical_distributions.npz").is_file())
            self.assertTrue((paths.final_dir / "u1_empirical_distributions.npz").is_file())
            self.assertTrue(paths.audit_ready_path.is_file())
            self.assertTrue((paths.local_dir / "proposed_test_protocol.md").is_file())

            with zipfile.ZipFile(paths.review_zip_path, "r") as zf:
                names = zf.namelist()
                self.assertTrue(any(n.endswith("audit_report.md") for n in names))
                self.assertTrue(any(n.endswith("proposed_test_protocol.md") for n in names))
                self.assertTrue(any(n.endswith("AUDIT.ready.json") for n in names))
                self.assertFalse(any(n.endswith((".npz", ".parquet", ".npy", ".pkl")) for n in names))


class TestAuditDefectRegressions(unittest.TestCase):
    """Explicit regression tests for D-01, D-02, and D-03 audit defects."""

    def test_d01_residual_verification_not_bypassed(self) -> None:
        # Exact reviewer reproduction: actual=85, predicted=50, supplied=-35
        bad_row = pd.DataFrame(
            {
                "sample_id": pd.Series([1], dtype="int64"),
                "journey_id": pd.Series([10], dtype="int64"),
                "actual_delay_min": [85.0],
                "predicted_delay_min": [50.0],
                "residual_min": [-35.0],
                "scheduled_segment_duration_min": [60.0],
                "current_delay_min": [20.0],
                "prediction_timestamp_ist": ["2026-01-03T08:00:00+05:30"],
                "destination_reported_at_ist": ["2026-01-03T09:00:00+05:30"],
            }
        )
        # Step 1: _normalize_oof_frame MUST preserve supplied -35.0 unchanged.
        norm_df = _normalize_oof_frame(bad_row)
        self.assertEqual(float(norm_df["residual_min"].iloc[0]), -35.0)

        # Step 2: Verification must fail closed with mismatch_count=1 and error=70.
        with self.assertRaises(AuditFailure) as ctx:
            verify_supplied_residuals(norm_df, fold_name="F1")
        self.assertIn("mismatch_count=1", str(ctx.exception))

        # Step 3: Integration test through real run_stage1_and_stage2 fails BEFORE calibration
        # (no replay_u1 / final_u1 / AUDIT.ready.json created).
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            f1_dir = tmp_root / "m1"
            f2_dir = tmp_root / "m2"
            fin_dir = tmp_root / "m3"
            _write_synthetic_h4_model(f1_dir, shift_l5=1.0)
            _write_synthetic_h4_model(f2_dir, shift_l5=2.0)
            _write_synthetic_h4_model(fin_dir, shift_l5=3.0)

            good_f2 = pd.DataFrame(
                {
                    "sample_id": pd.Series([2], dtype="int64"),
                    "journey_id": pd.Series([20], dtype="int64"),
                    "actual_delay_min": [40.0],
                    "predicted_delay_min": [30.0],
                    "residual_min": [10.0],
                    "scheduled_segment_duration_min": [60.0],
                    "current_delay_min": [20.0],
                    "prediction_timestamp_ist": ["2026-01-10T08:00:00+05:30"],
                    "destination_reported_at_ist": ["2026-01-10T09:00:00+05:30"],
                }
            )
            paths = RoleDPaths(repo_root=tmp_root, experiment_root=tmp_root, role_d_dir=tmp_root / "D")
            with self.assertRaises(AuditFailure):
                run_stage1_and_stage2(
                    paths=paths,
                    f1_df=bad_row,
                    f2_df=good_f2,
                    f1_model_dir=f1_dir,
                    f2_model_dir=f2_dir,
                    final_model_dir=fin_dir,
                    run_continuity=False,
                    require_production_orig_rows=False,
                    require_original_artifacts=False,
                    require_both_spotchecks=False,
                )
            self.assertFalse((paths.replay_dir / "u1_empirical_distributions.npz").exists())
            self.assertFalse(paths.audit_ready_path.exists())

        # Step 4: Test valid, zero, reversed sign, missing, null, non-numeric, and nonfinite residuals.
        valid_df = pd.DataFrame(
            {
                "actual_delay_min": [85.0, 50.0, 10.0],
                "predicted_delay_min": [50.0, 50.0, 25.0],
                "residual_min": [35.0, 0.0, -15.0],
            }
        )
        recomp, stats = verify_supplied_residuals(valid_df, fold_name="valid")
        np.testing.assert_allclose(recomp, [35.0, 0.0, -15.0])
        self.assertEqual(stats["n_checked"], 3)
        self.assertEqual(stats["mismatch_count"], 0)
        self.assertEqual(stats["max_abs_error_min"], 0.0)

        # Missing residual_min column fails in both _normalize_oof_frame and verify_supplied_residuals
        no_res = bad_row.drop(columns=["residual_min"])
        with self.assertRaises(AuditFailure):
            _normalize_oof_frame(no_res)
        with self.assertRaises(AuditFailure):
            verify_supplied_residuals(no_res, fold_name="missing")

        # Non-finite / null / non-numeric supplied residuals fail
        for bad_val in (np.nan, np.inf, -np.inf, None, "35.0"):
            df_bad = valid_df.copy()
            df_bad["residual_min"] = pd.Series([bad_val, 0.0, -15.0], dtype=object)
            with self.assertRaises(AuditFailure):
                verify_supplied_residuals(df_bad, fold_name="bad_val")

    def _build_valid_four_marker_fixture(self, root: Path) -> dict[str, Path]:
        """Create a complete valid 4-marker upstream chain (A, B REPLAY, B FINAL, C) on disk."""
        exp = root / "models" / "experiments" / EXPERIMENT_ID
        for role in ("A", "B", "C"):
            (exp / role / "local").mkdir(parents=True, exist_ok=True)

        # Minimal valid A files
        a_local = exp / "A" / "local"
        idx_df = pd.DataFrame(
            {
                "sample_id": pd.Series([1, 2, 3, 4], dtype="int64"),
                "journey_id": pd.Series(["12001|2025-12-10", "12001|2026-01-03", "12001|2026-01-10", "12001|2025-12-20"], dtype="string"),
                "journey_key": pd.Series([10, 20, 30, 40], dtype="int64"),
                "trigger_key": pd.Series([101, 201, 301, 401], dtype="int64"),
                "destination_event_key": pd.Series([102, 202, 302, 402], dtype="int64"),
                "prediction_timestamp_ist": pd.to_datetime(
                    [
                        "2025-12-10T08:00:00+05:30",
                        "2026-01-03T08:00:00+05:30",
                        "2026-01-10T08:00:00+05:30",
                        "2025-12-20T08:00:00+05:30",
                    ],
                    utc=True,
                ).tz_convert("Asia/Kolkata"),
                "destination_reported_at_ist": pd.to_datetime(
                    [
                        "2025-12-10T09:00:00+05:30",
                        "2026-01-03T09:00:00+05:30",
                        "2026-01-10T09:00:00+05:30",
                        "2025-12-20T09:00:00+05:30",
                    ],
                    utc=True,
                ).tz_convert("Asia/Kolkata"),
                "f1_train": [True, False, False, True],
                "f1_score": [False, True, False, False],
                "f2_train": [True, True, False, True],
                "f2_score": [False, False, True, False],
                "final_train": [False, True, True, True],
            }
        )
        idx_path = a_local / "index.parquet"
        idx_df.to_parquet(idx_path, index=False)

        # Minimal permitted context parquet under V2.2/Release/context/{train,validation}
        ctx_val_dir = root / "V2.2" / "Release" / "context" / "validation"
        ctx_trn_dir = root / "V2.2" / "Release" / "context" / "train"
        ctx_val_dir.mkdir(parents=True, exist_ok=True)
        ctx_trn_dir.mkdir(parents=True, exist_ok=True)
        ctx_df = pd.DataFrame(
            {
                "sample_id": pd.Series([1, 2, 3, 4], dtype="int64"),
                "train_no": pd.Series(["12001"] * 4, dtype="string"),
                "train_type_normalized": pd.Series(["SUPERFAST"] * 4, dtype="string"),
                "current_station_code": pd.Series(["NDLS"] * 4, dtype="string"),
                "destination_station_code": pd.Series(["CNB"] * 4, dtype="string"),
                "current_delay_min": pd.Series([10.0, 20.0, 30.0, 15.0], dtype="float64"),
                "scheduled_segment_duration_min": pd.Series([60.0, 60.0, 60.0, 60.0], dtype="float64"),
                "current_zone": pd.Series(["NR"] * 4, dtype="string"),
                "destination_zone": pd.Series(["NCR"] * 4, dtype="string"),
            }
        )
        ctx_val_p = ctx_val_dir / "000.parquet"
        ctx_trn_p = ctx_trn_dir / "000.parquet"
        ctx_df.iloc[[1, 2]].to_parquet(ctx_val_p, index=False)
        ctx_df.iloc[[0, 3]].to_parquet(ctx_trn_p, index=False)

        src_manifest = {
            "splits": {
                "train": [{"context_path": "V2.2/Release/context/train/000.parquet"}],
                "validation": [{"context_path": "V2.2/Release/context/validation/000.parquet"}],
            }
        }
        src_p = a_local / "source_manifest.json"
        src_p.write_text(json.dumps(src_manifest), encoding="utf-8")
        stats_p = a_local / "cohort_stats.json"
        stats_p.write_text("{}", encoding="utf-8")
        rep_p = a_local / "cohort_report.md"
        rep_p.write_text("# A\n", encoding="utf-8")

        cohorts_meta = {}
        for cname in ("f1_train", "f1_score", "f2_train", "f2_score", "final_train"):
            sub = idx_df[idx_df[cname]]
            cohorts_meta[cname] = {
                "rows": int(len(sub)),
                "journeys": int(sub["journey_key"].nunique()),
                "sample_id_sha256": sha256_int64_set(sub["sample_id"].to_numpy(dtype=np.int64)),
                "journey_key_sha256": sha256_int64_set(sub["journey_key"].to_numpy(dtype=np.int64)),
                "journey_id_sha256": sha256_string_set(sub["journey_id"]),
            }

        rel = lambda p: str(p.relative_to(root)).replace("\\", "/")
        a_ready = a_local / "COHORTS.ready.json"
        a_payload = {
            "status": "PASS",
            "role": "A",
            "stage": "COHORTS",
            "run_id": "A_run_1",
            "release": "V2.2",
            "fixture_mode": False,
            "index_path": rel(idx_path),
            "index_sha256": sha256_file(idx_path),
            "source_manifest_path": rel(src_p),
            "source_manifest_sha256": sha256_file(src_p),
            "outputs": {
                "index.parquet": {"path": rel(idx_path), "sha256": sha256_file(idx_path)},
                "source_manifest.json": {"path": rel(src_p), "sha256": sha256_file(src_p)},
                "cohort_stats.json": {"path": rel(stats_p), "sha256": sha256_file(stats_p)},
                "cohort_report.md": {"path": rel(rep_p), "sha256": sha256_file(rep_p)},
            },
            "cohorts": cohorts_meta,
        }
        a_ready.write_text(json.dumps(a_payload, indent=2), encoding="utf-8")
        a_sha = sha256_file(a_ready)

        # Models for F1 (original), F2train, FINAL
        orig_dir = root / "models" / "historical" / "artifacts" / "v1"
        f2_dir = exp / "B" / "local" / "F2train"
        fin_dir = exp / "B" / "local" / "FINAL"
        f1_msha = _write_synthetic_h4_model(orig_dir, shift_l5=1.0)
        f2_msha = _write_synthetic_h4_model(f2_dir, shift_l5=2.0)
        fin_msha = _write_synthetic_h4_model(fin_dir, shift_l5=3.0)

        def _dir_hashes(d: Path) -> dict[str, str]:
            return {rel(d / f): sha256_file(d / f) for f in ("L1.parquet", "L2.parquet", "L3.parquet", "L4.parquet", "L5.parquet", "manifest.json")}

        frozen_cfg = {"config_id": "H4_s1_k10", "variant": "H4", "min_support": 1, "k": 10.0}
        b_replay = exp / "B" / "local" / "REPLAY.ready.json"
        b_replay_payload = {
            "status": "PASS",
            "role": "B",
            "stage": "REPLAY",
            "experiment_id": EXPERIMENT_ID,
            "run_id": "B_replay_1",
            "release": "V2.2",
            "frozen_config": frozen_cfg,
            "upstream_hashes": {"cohorts_ready_sha256": a_sha},
            "approved_hashes": {"F1": f1_msha, "F2": f2_msha},
            "folds": {
                "F1": {
                    "is_final": False,
                    "model_dir": rel(orig_dir),
                    "manifest_sha256": f1_msha,
                    "file_hashes": _dir_hashes(orig_dir),
                },
                "F2": {
                    "is_final": False,
                    "model_dir": rel(f2_dir),
                    "manifest_sha256": f2_msha,
                    "sample_id_sha256": cohorts_meta["f2_train"]["sample_id_sha256"],
                    "journey_id_sha256": cohorts_meta["f2_train"]["journey_key_sha256"],
                    "file_hashes": _dir_hashes(f2_dir),
                },
            },
            "outputs": _dir_hashes(f2_dir),
        }
        b_replay.write_text(json.dumps(b_replay_payload, indent=2), encoding="utf-8")
        b_replay_sha = sha256_file(b_replay)

        # Stage C outputs
        c_local = exp / "C" / "local"
        oof_p = c_local / "oof.parquet"
        ref_p = c_local / "f2_reference_predictions.parquet"
        ms_p = c_local / "metrics_summary.json"
        md_p = c_local / "metrics_by_date.csv"
        mu_p = c_local / "metrics_by_duration.csv"
        mr_p = c_local / "residuals_report.md"
        for fp, content in ((ms_p, "{}"), (md_p, "a\n1\n"), (mu_p, "a\n1\n"), (mr_p, "# C\n")):
            fp.write_text(content, encoding="utf-8")
        pd.DataFrame({"sample_id": [2, 3]}).to_parquet(oof_p, index=False)
        pd.DataFrame({"sample_id": [3]}).to_parquet(ref_p, index=False)

        c_ready = c_local / "RESIDUALS.ready.json"
        c_payload = {
            "status": "PASS",
            "role": "C",
            "stage": "RESIDUALS",
            "run_id": "C_run_1",
            "release": "V2.2",
            "config": frozen_cfg,
            "upstream_identities": {
                "cohorts_ready_sha256": a_sha,
                "replay_ready_sha256": b_replay_sha,
                "F1_model_manifest_sha256": f1_msha,
                "F2_model_manifest_sha256": f2_msha,
            },
            "outputs": {
                "oof_parquet": {"path": rel(oof_p), "sha256": sha256_file(oof_p)},
                "f2_reference_predictions_parquet": {
                    "path": rel(ref_p),
                    "sha256": sha256_file(ref_p),
                    "pooled_with_replay": False,
                },
                "metrics_summary_json": {"path": rel(ms_p), "sha256": sha256_file(ms_p)},
                "metrics_by_date_csv": {"path": rel(md_p), "sha256": sha256_file(md_p)},
                "metrics_by_duration_csv": {"path": rel(mu_p), "sha256": sha256_file(mu_p)},
                "residuals_report_md": {"path": rel(mr_p), "sha256": sha256_file(mr_p)},
            },
            "counts": {
                "F1": {
                    "rows": cohorts_meta["f1_score"]["rows"],
                    "journeys": cohorts_meta["f1_score"]["journeys"],
                    "sample_id_sha256": cohorts_meta["f1_score"]["sample_id_sha256"],
                },
                "F2": {
                    "rows": cohorts_meta["f2_score"]["rows"],
                    "journeys": cohorts_meta["f2_score"]["journeys"],
                    "sample_id_sha256": cohorts_meta["f2_score"]["sample_id_sha256"],
                },
            },
        }
        c_ready.write_text(json.dumps(c_payload, indent=2), encoding="utf-8")
        c_sha = sha256_file(c_ready)

        b_final = exp / "B" / "local" / "FINAL.ready.json"
        b_final_payload = {
            "status": "PASS",
            "role": "B",
            "stage": "FINAL",
            "experiment_id": EXPERIMENT_ID,
            "run_id": "B_final_1",
            "release": "V2.2",
            "frozen_config": frozen_cfg,
            "upstream_hashes": {
                "cohorts_ready_sha256": a_sha,
                "replay_ready_sha256": b_replay_sha,
                "c_heavy_slot_signal_path": rel(c_ready),
                "c_heavy_slot_signal_sha256": c_sha,
            },
            "FINAL": {
                "is_final": True,
                "model_dir": rel(fin_dir),
                "manifest_sha256": fin_msha,
                "sample_id_sha256": cohorts_meta["final_train"]["sample_id_sha256"],
                "journey_id_sha256": cohorts_meta["final_train"]["journey_key_sha256"],
                "file_hashes": _dir_hashes(fin_dir),
            },
            "outputs": _dir_hashes(fin_dir),
        }
        b_final.write_text(json.dumps(b_final_payload, indent=2), encoding="utf-8")

        return {
            "exp": exp,
            "A": a_ready,
            "B_REPLAY": b_replay,
            "B_FINAL": b_final,
            "C": c_ready,
            "index": idx_path,
            "source_manifest": src_p,
        }

    def test_d02_readiness_gate_rejects_incomplete_dummy_and_stale_handoffs(self) -> None:
        # 1. Exact reviewer reproduction: 3 dummy {"status": "PASS"} markers and NO REPLAY marker -> MUST be ready=False.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exp = root / "models" / "experiments" / EXPERIMENT_ID
            for rel in (
                "A/local/COHORTS.ready.json",
                "B/local/FINAL.ready.json",
                "C/local/RESIDUALS.ready.json",
            ):
                p = exp / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps({"status": "PASS"}), encoding="utf-8")
            paths = RoleDPaths(repo_root=root, experiment_root=exp, role_d_dir=exp / "D")
            st = check_upstream_readiness(paths, require_original_h4_hash=False)
            self.assertFalse(st["ready"])
            self.assertTrue(any("B_REPLAY" in m for m in st["missing_markers"]))

            # Even if a dummy B/local/REPLAY.ready.json is added, empty PASS markers must still be rejected.
            (exp / "B/local/REPLAY.ready.json").write_text(json.dumps({"status": "PASS"}), encoding="utf-8")
            st2 = check_upstream_readiness(paths, require_original_h4_hash=False)
            self.assertFalse(st2["ready"])
            self.assertTrue(len(st2["errors"]) > 0)

        # 2. Valid 4-marker chain passes; then mutate one defect at a time and assert rejection.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fx = self._build_valid_four_marker_fixture(root)
            exp = fx["exp"]
            ok = verify_all_upstream_markers(exp, repo_root=root, require_original_h4_hash=False)
            self.assertTrue(ok["ready"], f"Expected valid fixture ready=True, got {ok}")

            # 2a. Missing REPLAY marker
            saved_replay = fx["B_REPLAY"].read_text(encoding="utf-8")
            fx["B_REPLAY"].unlink()
            self.assertFalse(verify_all_upstream_markers(exp, repo_root=root, require_original_h4_hash=False)["ready"])
            fx["B_REPLAY"].write_text(saved_replay, encoding="utf-8")

            # 2b. Mismatched role/stage declaration
            raw_c = json.loads(fx["C"].read_text(encoding="utf-8"))
            raw_c["stage"] = "WRONG_STAGE"
            fx["C"].write_text(json.dumps(raw_c), encoding="utf-8")
            self.assertFalse(verify_all_upstream_markers(exp, repo_root=root, require_original_h4_hash=False)["ready"])
            raw_c["stage"] = "RESIDUALS"
            fx["C"].write_text(json.dumps(raw_c), encoding="utf-8")

            # 2c. Missing mandatory artifact (f2_reference_predictions_parquet removed from C)
            saved_ref = raw_c["outputs"].pop("f2_reference_predictions_parquet")
            fx["C"].write_text(json.dumps(raw_c), encoding="utf-8")
            self.assertFalse(verify_all_upstream_markers(exp, repo_root=root, require_original_h4_hash=False)["ready"])
            raw_c["outputs"]["f2_reference_predictions_parquet"] = saved_ref
            fx["C"].write_text(json.dumps(raw_c), encoding="utf-8")

            # 2d. Stale upstream hash (C references stale cohorts_ready_sha256)
            orig_c_a = raw_c["upstream_identities"]["cohorts_ready_sha256"]
            raw_c["upstream_identities"]["cohorts_ready_sha256"] = _fake_sha("9")
            fx["C"].write_text(json.dumps(raw_c), encoding="utf-8")
            self.assertFalse(verify_all_upstream_markers(exp, repo_root=root, require_original_h4_hash=False)["ready"])
            raw_c["upstream_identities"]["cohorts_ready_sha256"] = orig_c_a
            fx["C"].write_text(json.dumps(raw_c), encoding="utf-8")

            # 2e. Swapped identities (F1 and F2 manifest_sha256 swapped in C)
            f1_s = raw_c["upstream_identities"]["F1_model_manifest_sha256"]
            f2_s = raw_c["upstream_identities"]["F2_model_manifest_sha256"]
            raw_c["upstream_identities"]["F1_model_manifest_sha256"] = f2_s
            raw_c["upstream_identities"]["F2_model_manifest_sha256"] = f1_s
            fx["C"].write_text(json.dumps(raw_c), encoding="utf-8")
            self.assertFalse(verify_all_upstream_markers(exp, repo_root=root, require_original_h4_hash=False)["ready"])
            raw_c["upstream_identities"]["F1_model_manifest_sha256"] = f1_s
            raw_c["upstream_identities"]["F2_model_manifest_sha256"] = f2_s
            fx["C"].write_text(json.dumps(raw_c), encoding="utf-8")

            # 2f. Fixture-mode flag rejected in A
            raw_a = json.loads(fx["A"].read_text(encoding="utf-8"))
            raw_a["fixture_mode"] = True
            fx["A"].write_text(json.dumps(raw_a), encoding="utf-8")
            self.assertFalse(verify_all_upstream_markers(exp, repo_root=root, require_original_h4_hash=False)["ready"])

    def test_d03_mandatory_spotchecks_and_direct_index_training_fold_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fx = self._build_valid_four_marker_fixture(root)
            a_raw = json.loads(fx["A"].read_text(encoding="utf-8"))

            # Direct A-index audit verifies membership hashes, cutoffs, and zero train/score overlap.
            idx_res = audit_index_and_training_folds(fx["index"], cohorts_metadata=a_raw["cohorts"])
            self.assertTrue(idx_res["train_score_overlap"]["F1"]["zero_overlap_verified"])
            self.assertTrue(idx_res["train_score_overlap"]["F2"]["zero_overlap_verified"])
            self.assertTrue(idx_res["cohorts"]["f1_train"]["strict_cutoff_available"])
            self.assertTrue(idx_res["cohorts"]["f2_train"]["strict_cutoff_available"])

            # Feature reconstruction via A's source_manifest retrieves exact 14-col H4 features by sample_id.
            f1_feats = load_spotcheck_features_via_source_manifest(
                index_path=fx["index"],
                source_manifest_path=fx["source_manifest"],
                repo_root=root,
                cohort="f1_score",
                sample_ids=np.array([2], dtype=np.int64),
            )
            self.assertEqual(len(f1_feats), 1)
            self.assertEqual(int(f1_feats["sample_id"].iloc[0]), 2)

            # Missing F1 or F2 features MUST fail closed when require_both_spotchecks=True (default).
            f1_dir = root / "models" / "historical" / "artifacts" / "v1"
            f2_dir = fx["exp"] / "B" / "local" / "F2train"
            fin_dir = fx["exp"] / "B" / "local" / "FINAL"
            f1_df = pd.DataFrame(
                {
                    "sample_id": pd.Series([2], dtype="int64"),
                    "journey_id": pd.Series([20], dtype="int64"),
                    "actual_delay_min": [25.0],
                    "predicted_delay_min": [20.0],
                    "residual_min": [5.0],
                    "scheduled_segment_duration_min": [60.0],
                    "current_delay_min": [20.0],
                    "prediction_timestamp_ist": ["2026-01-03T08:00:00+05:30"],
                    "destination_reported_at_ist": ["2026-01-03T09:00:00+05:30"],
                }
            )
            f2_df = pd.DataFrame(
                {
                    "sample_id": pd.Series([3], dtype="int64"),
                    "journey_id": pd.Series([30], dtype="int64"),
                    "actual_delay_min": [35.0],
                    "predicted_delay_min": [30.0],
                    "residual_min": [5.0],
                    "scheduled_segment_duration_min": [60.0],
                    "current_delay_min": [30.0],
                    "prediction_timestamp_ist": ["2026-01-10T08:00:00+05:30"],
                    "destination_reported_at_ist": ["2026-01-10T09:00:00+05:30"],
                }
            )
            paths = RoleDPaths(repo_root=root, experiment_root=fx["exp"], role_d_dir=fx["exp"] / "D")
            with self.assertRaises(AuditFailure) as ctx_f1:
                run_stage1_and_stage2(
                    paths=paths,
                    f1_df=f1_df,
                    f2_df=f2_df,
                    f1_model_dir=f1_dir,
                    f2_model_dir=f2_dir,
                    final_model_dir=fin_dir,
                    f1_features_df=None,
                    f2_features_df=None,
                    run_continuity=False,
                    require_production_orig_rows=False,
                    require_original_artifacts=False,
                    require_both_spotchecks=True,
                )
            self.assertIn("Mandatory F1", str(ctx_f1.exception))
            self.assertFalse(paths.audit_ready_path.exists())


if __name__ == "__main__":
    unittest.main()
