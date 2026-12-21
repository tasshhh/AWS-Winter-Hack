"""Comprehensive unit & integration tests for Fog Mode Stage 3C evaluation.

All tests run in isolated per-test temporary directories using synthetic fixtures
(never publishing to local/ or touching test/boundary_quarantine).
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest
from typing import Any, Iterator

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from models.gradient_boosting.evaluation.evaluate import (
    EvaluationBlockerError,
    EvaluationContractError,
    evaluate_runs,
)
from models.gradient_boosting.evaluation.metrics import (
    CAT,
    CONTRACT_VERSION,
    EXPECTED_H4_CONFIG_ID,
    EXPECTED_H4_MODEL_SHA256,
    EXPERIMENT_REGISTRY,
    FEATURES,
    IDS,
    LABELS,
    RELEASE_NAME,
    bucket_delay,
    bucket_duration,
    classify_delta,
    compute_aggregate_metrics,
    compute_gain,
    compute_paired_journey_bootstrap,
    compute_signed_errors,
    rank_leaderboard,
    sha256_file,
)


def _make_sample_id(journey_id: int, dest_seq: int, trig_seq: int = 1) -> int:
    # Satisfies journey_id = sample_id // 1_000_000,
    # trigger_id = sample_id // 1_000,
    # destination_event_id = journey_id * 1000 + sample_id % 1000.
    assert 0 <= trig_seq < 1000
    assert 0 <= dest_seq < 1000
    return journey_id * 1_000_000 + trig_seq * 1_000 + dest_seq


def _build_synthetic_fixture(
    root: Path,
    *,
    rows_spec: list[dict[str, Any]],
    runs_spec: list[dict[str, Any]],
    shuffle_predictions: bool = False,
    omit_comparison_parquet: bool = False,
    incomplete_support: bool = False,
    wrong_model_sha_in_selected_config: bool = False,
    include_feature_importance: bool = True,
    partition_sizes: list[int] | None = None,
) -> dict[str, Any]:
    """Create a complete synthetic Stage 3C evaluation workspace inside `root`."""
    data_id = hashlib.sha256(b"synthetic-v22-inventory").hexdigest()
    train_root = root / "training"
    infer_root = root / "inference"
    eval_root = root / "evaluation"
    hist_root = root / "historical"
    audit_path = root / "inputs" / "audit.json"
    for p in (train_root, infer_root, eval_root, hist_root, audit_path.parent):
        p.mkdir(parents=True, exist_ok=True)

    # Write input-preparation audit.json
    audit_payload = {
        "contract_version": CONTRACT_VERSION,
        "status": "complete",
        "release": RELEASE_NAME,
        "data_id": data_id,
        "features": list(FEATURES),
        "cat_features": list(CAT),
        "splits": {
            "train": {"pairs": len(rows_spec), "journeys": 1, "partitions": 1},
            "validation": {"pairs": len(rows_spec), "journeys": 1, "partitions": 1},
        },
        "inventory": {"synthetic": True},
    }
    audit_path.write_text(json.dumps(audit_payload, indent=2), encoding="utf-8")

    # Build base dataframe from rows_spec
    base_df = pd.DataFrame(rows_spec)
    base_df["sample_id"] = base_df["sample_id"].astype(np.int64)
    base_df["journey_id"] = (base_df["sample_id"] // 1_000_000).astype(np.int64)
    base_df["trigger_id"] = (base_df["sample_id"] // 1_000).astype(np.int64)
    base_df["destination_event_id"] = (
        base_df["journey_id"] * 1_000 + (base_df["sample_id"] % 1_000)
    ).astype(np.int64)
    base_df["target_delay_change_min"] = (
        base_df["target_arrival_delay_min"] - base_df["current_delay_min"]
    ).astype(np.float64)

    # Historical selected_config.json
    out_corr = hist_root / "evaluation" / "outputs_corrected"
    out_corr.mkdir(parents=True, exist_ok=True)
    h4_model_sha = (
        "0" * 64 if wrong_model_sha_in_selected_config else EXPECTED_H4_MODEL_SHA256
    )
    selected_cfg = {
        "contract_version": "3B-v1",
        "release": RELEASE_NAME,
        "model_manifest_sha256": h4_model_sha,
        "selected": {
            "config_id": EXPECTED_H4_CONFIG_ID,
            "variant": "H4",
            "min_support": 1,
            "k": 10.0,
        },
    }
    selected_cfg_path = out_corr / "selected_config.json"
    selected_cfg_path.write_text(json.dumps(selected_cfg, indent=2), encoding="utf-8")

    # Historical comparison.parquet (including distinct H4_predicted_delay_min vs selected_predicted_delay_min)
    comp_path = out_corr / "comparison.parquet"
    if not omit_comparison_parquet:
        comp_df = pd.DataFrame(
            {
                "sample_id": base_df["sample_id"].astype(np.int64),
                "journey_id": base_df["journey_id"].astype(np.int64),
                "target_arrival_delay_min": base_df["target_arrival_delay_min"].astype(np.float64),
                "M0_predicted_delay_min": base_df["current_delay_min"].astype(np.float64),
                "H4_predicted_delay_min": (base_df["h4_pred"] + 99.0).astype(np.float64),
                "selected_predicted_delay_min": base_df["h4_pred"].astype(np.float64),
            }
        )
        if shuffle_predictions:
            comp_df = comp_df.iloc[::-1].reset_index(drop=True)
        pq.write_table(pa.Table.from_pandas(comp_df, preserve_index=False), comp_path, compression="zstd")

    # Historical validation_support.parquet
    sup_dir = hist_root / "data" / "support"
    sup_dir.mkdir(parents=True, exist_ok=True)
    sup_path = sup_dir / "validation_support.parquet"
    sup_df = pd.DataFrame(
        {
            "sample_id": base_df["sample_id"].astype(np.int64),
            "L1_journey_count": base_df["l1_count"].astype(np.int64),
        }
    )
    if incomplete_support:
        sup_df = sup_df.iloc[:-1].reset_index(drop=True)
    elif shuffle_predictions:
        sup_df = sup_df.iloc[::-1].reset_index(drop=True)
    pq.write_table(pa.Table.from_pandas(sup_df, preserve_index=False), sup_path, compression="zstd")

    # Build training and inference run artifacts
    for run in runs_spec:
        run_id = run["run_id"]
        exp = run["experiment"]
        target_mode, loss_fn, weight_mode = EXPERIMENT_REGISTRY[exp]

        r_train_dir = train_root / run_id
        r_infer_dir = infer_root / run_id
        r_train_dir.mkdir(parents=True, exist_ok=True)
        r_infer_dir.mkdir(parents=True, exist_ok=True)

        model_path = r_train_dir / "model.cbm"
        model_path.write_bytes(f"synthetic-cbm-{run_id}-{exp}".encode("utf-8"))
        model_sha = sha256_file(model_path)

        if include_feature_importance:
            fi_df = pd.DataFrame(
                {
                    "feature": list(FEATURES),
                    "importance": [float(len(FEATURES) - i) for i in range(len(FEATURES))],
                }
            )
            fi_df.to_csv(r_train_dir / "feature_importance.csv", index=False)

        t_manifest = {
            "contract_version": CONTRACT_VERSION,
            "status": "complete",
            "release": RELEASE_NAME,
            "experiment": exp,
            "run_id": run_id,
            "data_id": data_id,
            "target_mode": target_mode,
            "weight_mode": weight_mode,
            "loss_function": loss_fn,
            "features": list(FEATURES),
            "cat_features": list(CAT),
            "model_sha256": model_sha,
            "model_file": "model.cbm",
            "best_iteration": 12,
            "tree_count": 13,
            "params": {"depth": 6, "learning_rate": 0.05},
            "seed": 42,
            "versions": {"python": "3.14", "catboost": "1.2"},
            "validation_mae": float(
                np.mean(
                    np.abs(
                        base_df["target_arrival_delay_min"].to_numpy(dtype=np.float64)
                        - np.asarray(run["pred_delay"], dtype=np.float64)
                    )
                )
            ),
            "timings": {"fit_seconds": 1.25},
            "memory": {"peak_memory_mb": 128.5},
        }
        (r_train_dir / "manifest.json").write_text(json.dumps(t_manifest, indent=2), encoding="utf-8")

        pred_delay = np.asarray(run["pred_delay"], dtype=np.float64)
        pred_change = pred_delay - base_df["current_delay_min"].to_numpy(dtype=np.float64)
        pred_df = pd.DataFrame(
            {
                "sample_id": base_df["sample_id"].astype(np.int64),
                "predicted_change_min": pred_change.astype(np.float64),
                "predicted_delay_min": pred_delay.astype(np.float64),
            }
        )
        if shuffle_predictions:
            rng = np.random.default_rng(123 + len(run_id))
            perm = rng.permutation(len(pred_df))
            pred_df = pred_df.iloc[perm].reset_index(drop=True)

        pred_schema = pa.schema(
            [
                pa.field("sample_id", pa.int64(), nullable=False),
                pa.field("predicted_change_min", pa.float64(), nullable=False),
                pa.field("predicted_delay_min", pa.float64(), nullable=False),
            ]
        )
        pred_path = r_infer_dir / "predictions.parquet"
        pq.write_table(
            pa.Table.from_pandas(pred_df, schema=pred_schema, preserve_index=False),
            pred_path,
            compression="zstd",
        )
        pred_sha = sha256_file(pred_path)

        i_manifest = {
            "contract_version": CONTRACT_VERSION,
            "status": "complete",
            "release": RELEASE_NAME,
            "run_id": run_id,
            "experiment": exp,
            "data_id": data_id,
            "model_sha256": model_sha,
            "prediction_sha256": pred_sha,
            "rows": int(len(pred_df)),
            "split": "validation",
            "peak_memory_bytes": 64 * 1024 * 1024,
            "single_request_latency": {"p50_ms": 0.45, "p95_ms": 0.90},
        }
        (r_infer_dir / "manifest.json").write_text(json.dumps(i_manifest, indent=2), encoding="utf-8")

    # Build deterministic iter_batches_fn with unequal partition sizes when requested
    def iter_batches_fn(
        split: str, *, include_targets: bool = False, batch_size: int = 100_000
    ) -> Iterator[dict[str, Any]]:
        assert split == "validation"
        assert include_targets is True
        if partition_sizes is not None:
            offset = 0
            for sz in partition_sizes:
                chunk = base_df.iloc[offset : offset + sz].reset_index(drop=True)
                offset += sz
                yield {
                    "ids": chunk[list(IDS)].copy(),
                    "X": chunk[list(FEATURES)].copy(),
                    "y": chunk[list(LABELS)].copy(),
                }
            assert offset == len(base_df)
        else:
            for start in range(0, len(base_df), batch_size):
                chunk = base_df.iloc[start : start + batch_size].reset_index(drop=True)
                yield {
                    "ids": chunk[list(IDS)].copy(),
                    "X": chunk[list(FEATURES)].copy(),
                    "y": chunk[list(LABELS)].copy(),
                }

    return {
        "data_id": data_id,
        "training_root": train_root,
        "inference_root": infer_root,
        "output_root": eval_root,
        "audit_path": audit_path,
        "historical_root": hist_root,
        "iter_batches_fn": iter_batches_fn,
        "base_df": base_df,
    }


def _default_row(
    *,
    sample_id: int,
    train_no: str,
    current_delay_min: float,
    target_arrival_delay_min: float,
    h4_pred: float,
    scheduled_segment_duration_min: float = 90.0,
    train_type_normalized: str = "MEX",
    current_zone: str = "NR",
    destination_zone: str = "NCR",
    l1_count: int = 5,
) -> dict[str, Any]:
    return {
        "sample_id": sample_id,
        "train_no": train_no,
        "train_type_normalized": train_type_normalized,
        "current_station_code": "GZB",
        "destination_station_code": "CNB",
        "current_zone": current_zone,
        "destination_zone": destination_zone,
        "current_delay_min": float(current_delay_min),
        "scheduled_segment_duration_min": float(scheduled_segment_duration_min),
        "target_arrival_delay_min": float(target_arrival_delay_min),
        "h4_pred": float(h4_pred),
        "l1_count": int(l1_count),
    }


class TestEvaluationMetrics(unittest.TestCase):
    """Unit tests for evaluation mathematical specifications and edge cases."""

    def test_worked_contract_example(self) -> None:
        """d=60, y=45; change pred -12 and direct pred 48 both yield e=-3, |e|=3."""
        d = 60.0
        y = 45.0
        pred_change_model = d + (-12.0)
        pred_direct_model = 48.0
        self.assertEqual(pred_change_model, 48.0)
        self.assertEqual(pred_direct_model, 48.0)

        e_change = compute_signed_errors([y], [pred_change_model])
        e_direct = compute_signed_errors([y], [pred_direct_model])
        self.assertAlmostEqual(float(e_change[0]), -3.0, places=12)
        self.assertAlmostEqual(float(e_direct[0]), -3.0, places=12)
        self.assertAlmostEqual(abs(float(e_change[0])), 3.0, places=12)

    def test_three_aggregations_worked_example(self) -> None:
        """Train A: journey 1 errors [0,0,0], journey 2 [12]; Train B: journey 3 [6].
        Pair MAE = 3.6, Journey MAE = 6.0, Train MAE = 4.5.
        """
        actual = np.array([0.0, 0.0, 0.0, 12.0, 6.0])
        predicted = np.zeros(5, dtype=np.float64)
        journey_ids = np.array([1, 1, 1, 2, 3], dtype=np.int64)
        train_nos = np.array(["0001A", "0001A", "0001A", "0001A", "0002B"], dtype=object)

        m = compute_aggregate_metrics(actual, predicted, journey_ids, train_nos)
        self.assertEqual(m["pair_count"], 5)
        self.assertEqual(m["journey_count"], 3)
        self.assertEqual(m["train_count"], 2)
        self.assertAlmostEqual(m["pair_mae"], 3.6, places=12)
        self.assertAlmostEqual(m["journey_mae"], 6.0, places=12)
        self.assertAlmostEqual(m["train_mae"], 4.5, places=12)

    def test_both_bias_signs_and_equal_errors(self) -> None:
        # Arrived later than predicted -> positive bias
        m_pos = compute_aggregate_metrics([25.0, 35.0], [20.0, 25.0], [1, 2], ["12004", "12004"])
        self.assertAlmostEqual(m_pos["bias"], 7.5, places=12)
        self.assertAlmostEqual(m_pos["pair_mae"], 7.5, places=12)

        # Arrived earlier than predicted -> negative bias
        m_neg = compute_aggregate_metrics([10.0, 15.0], [20.0, 25.0], [1, 2], ["12004", "12004"])
        self.assertAlmostEqual(m_neg["bias"], -10.0, places=12)
        self.assertAlmostEqual(m_neg["pair_mae"], 10.0, places=12)

        # Equal errors -> zero variance, p50=p90=p95=mae=rmse
        m_eq = compute_aggregate_metrics([15.0, 25.0, 35.0], [10.0, 20.0, 30.0], [1, 2, 3], ["A", "B", "C"])
        self.assertAlmostEqual(m_eq["pair_mae"], 5.0, places=12)
        self.assertAlmostEqual(m_eq["rmse"], 5.0, places=12)
        self.assertAlmostEqual(m_eq["p50_ae"], 5.0, places=12)
        self.assertAlmostEqual(m_eq["p90_ae"], 5.0, places=12)
        self.assertAlmostEqual(m_eq["p95_ae"], 5.0, places=12)
        self.assertAlmostEqual(m_eq["within_5_min"], 1.0, places=12)
        self.assertEqual(classify_delta(0.0), "tie")
        self.assertEqual(classify_delta(5e-9), "tie")
        self.assertEqual(classify_delta(-5e-9), "tie")
        self.assertEqual(classify_delta(2e-8), "worse")
        self.assertEqual(classify_delta(-2e-8), "better")

    def test_zero_denominator_gain(self) -> None:
        gain, gain_pct = compute_gain(0.0, 2.5)
        self.assertAlmostEqual(gain, -2.5, places=12)
        self.assertIsNone(gain_pct)

        gain2, gain_pct2 = compute_gain(20.0, 15.0)
        self.assertAlmostEqual(gain2, 5.0, places=12)
        self.assertAlmostEqual(gain_pct2, 25.0, places=12)

    def test_exact_pooled_quantiles_and_bucketing(self) -> None:
        # Exact linear quantiles across pooled array
        abs_errs = np.array([1.0, 2.0, 3.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 100.0])
        m = compute_aggregate_metrics(abs_errs, np.zeros_like(abs_errs), np.arange(10), ["T"] * 10)
        q50, q90, q95 = np.quantile(abs_errs, [0.5, 0.9, 0.95], method="linear")
        self.assertAlmostEqual(m["p50_ae"], float(q50), places=12)
        self.assertAlmostEqual(m["p90_ae"], float(q90), places=12)
        self.assertAlmostEqual(m["p95_ae"], float(q95), places=12)

        # Right-insertion boundary checks: edge maps to upper bucket
        self.assertEqual(bucket_delay([-0.1, 0.0, 14.9, 15.0, 30.0, 60.0, 120.0, 240.0]).tolist(), [0, 1, 1, 2, 3, 4, 5, 6])
        self.assertEqual(bucket_duration([0.0, 29.9, 30.0, 60.0, 120.0, 240.0, 480.0]).tolist(), [0, 0, 1, 2, 3, 4, 5])

    def test_bootstrap_determinism_and_ci_ordering(self) -> None:
        diff_sums = {10: 15.0, 20: -2.0, 30: 8.0, 40: 12.0, 50: 4.0}
        counts = {10: 5, 20: 1, 30: 2, 40: 4, 50: 3}
        r1 = compute_paired_journey_bootstrap(diff_sums, counts, n_replicates=1000, seed=42)
        r2 = compute_paired_journey_bootstrap(diff_sums, counts, n_replicates=1000, seed=42)
        self.assertEqual(r1, r2)
        self.assertAlmostEqual(r1.point_gain_min, sum(diff_sums.values()) / sum(counts.values()), places=12)
        self.assertLessEqual(r1.ci_low_min, r1.ci_high_min)

    def test_leaderboard_deterministic_tie_breakers(self) -> None:
        rows = [
            {"run_id": "M0", "experiment": "M0", "pair_mae": 20.0, "journey_mae": 18.0, "train_mae": 17.0, "p90_ae": 50.0},
            {"run_id": EXPECTED_H4_CONFIG_ID, "experiment": EXPECTED_H4_CONFIG_ID, "pair_mae": 15.0, "journey_mae": 14.0, "train_mae": 13.0, "p90_ae": 40.0},
            {"run_id": "g4_v1", "experiment": "G4", "pair_mae": 12.0, "journey_mae": 10.0, "train_mae": 9.0, "p90_ae": 35.0},
            {"run_id": "g1_v1", "experiment": "G1", "pair_mae": 12.0, "journey_mae": 11.0, "train_mae": 11.5, "p90_ae": 35.0},
        ]
        lb = rank_leaderboard(rows)
        # Same pair_mae and p90_ae -> journey_mae breaks the tie in favor of g4_v1
        self.assertEqual(lb.iloc[0]["run_id"], "g4_v1")
        self.assertEqual(lb.iloc[1]["run_id"], "g1_v1")
        self.assertTrue(bool(lb.loc[lb["run_id"] == "g4_v1", "is_pair_mae_winner"].iloc[0]))
        self.assertTrue(bool(lb.loc[lb["run_id"] == "g4_v1", "is_journey_mae_winner"].iloc[0]))
        self.assertTrue(bool(lb.loc[lb["run_id"] == "g4_v1", "is_train_mae_winner"].iloc[0]))


class TestEvaluationPipelineEndToEnd(unittest.TestCase):
    """End-to-end fixture tests covering alignment, cohorts, weighting, blockers, and reload checks."""

    def test_end_to_end_overall_improvement_with_single_service_regression_and_cohorts(self) -> None:
        """Synthetic case where overall MAE improves (G1/G4/G5) while one service worsens,
        with shuffled/large int64 IDs, unequal partitions, leading-zero train_no, and
        H4-regressed cohort recovery + new regression tracking.
        """
        with tempfile.TemporaryDirectory(prefix="eval_e2e_") as tmp:
            root = Path(tmp)
            # Large 64-bit journey IDs (> 2^31 when scaled by 1_000_000)
            base_j = 5_000_000_000  # sample_id ~ 5e15, fits int64 cleanly
            rows: list[dict[str, Any]] = []

            # Service "00100" (leading zeros): 10 journeys, H4 WORSE than M0 (in h4_regressed_ge10).
            # M0 error = 4, H4 error = 10 -> H4 regresses by +6 min.
            # G1 recovers to error = 2 (recovered!); G4 also recovers to error = 1.
            for j_off in range(10):
                rows.append(
                    _default_row(
                        sample_id=_make_sample_id(base_j + j_off, 1),
                        train_no="00100",
                        current_delay_min=10.0,
                        target_arrival_delay_min=14.0,  # M0 err = +4
                        h4_pred=4.0,  # H4 err = +10 (worse than M0)
                        scheduled_segment_duration_min=60.0,
                        l1_count=0,
                    )
                )

            # Service "12004": 10 journeys, H4 BETTER than M0 (in h4_unaffected_ge10).
            # M0 error = 20, H4 error = 5.
            # G1 predicts error = 2 (better than both), G4 predicts error = 2.
            for j_off in range(10, 20):
                rows.append(
                    _default_row(
                        sample_id=_make_sample_id(base_j + j_off, 1),
                        train_no="12004",
                        current_delay_min=130.0,  # delay >= 120 bin
                        target_arrival_delay_min=150.0,  # M0 err = +20
                        h4_pred=145.0,  # H4 err = +5
                        scheduled_segment_duration_min=300.0,  # duration >= 240 bin
                        train_type_normalized="SHT",
                        l1_count=12,
                    )
                )

            # Service "99999": 2 journeys (tiny group <10), H4 BETTER than M0 (unaffected by H4),
            # but G1 WORSENS vs M0 (new regression!), while G4 avoids regressing.
            for j_off in range(20, 22):
                rows.append(
                    _default_row(
                        sample_id=_make_sample_id(base_j + j_off, 1),
                        train_no="99999",
                        current_delay_min=20.0,
                        target_arrival_delay_min=25.0,  # M0 err = +5
                        h4_pred=23.0,  # H4 err = +2 (better than M0)
                        scheduled_segment_duration_min=45.0,
                        train_type_normalized="EMU",
                        l1_count=2,
                    )
                )

            # Service "88888": 1 journey with 3 pairs (to create unequal journey lengths + H4 regressed <10).
            # M0 err = 3, H4 err = 9 (in h4_regressed_all, NOT in h4_regressed_ge10).
            # G1 still worse than M0 (err = 6), G4 recovers (err = 2).
            for d_seq in (1, 2, 3):
                rows.append(
                    _default_row(
                        sample_id=_make_sample_id(base_j + 22, d_seq),
                        train_no="88888",
                        current_delay_min=5.0,
                        target_arrival_delay_min=8.0,  # M0 err = +3
                        h4_pred=-1.0,  # H4 err = +9 (worse than M0)
                        scheduled_segment_duration_min=20.0,
                        train_type_normalized="PAS",
                        l1_count=25,
                    )
                )

            # Build predictions matching the above design (total 25 rows)
            g1_pred = (
                [12.0] * 10  # 00100: |e|=2 (recovers from H4 regression)
                + [148.0] * 10  # 12004: |e|=2 (improves overall MAE strongly)
                + [35.0] * 2  # 99999: e=-10, |e|=10 (worsens vs M0=5 and H4=2 -> NEW REGRESSION)
                + [14.0] * 3  # 88888: e=-6, |e|=6 (still worse than M0=3)
            )
            g4_pred = (
                [13.0] * 10  # 00100: |e|=1 (recovers)
                + [147.0] * 10  # 12004: |e|=3
                + [24.0] * 2  # 99999: |e|=1 (no regression)
                + [6.0] * 3  # 88888: |e|=2 (recovers!)
            )

            fx = _build_synthetic_fixture(
                root,
                rows_spec=rows,
                runs_spec=[
                    {"run_id": "g1_v1", "experiment": "G1", "pred_delay": g1_pred},
                    {"run_id": "g4_v1", "experiment": "G4", "pred_delay": g4_pred},
                ],
                shuffle_predictions=True,
                partition_sizes=[3, 7, 1, 14],  # Unequal partitions summing to 25
            )

            out_dir = evaluate_runs(
                ["g1_v1", "g4_v1"],
                "cmp_e2e_v1",
                training_root=fx["training_root"],
                inference_root=fx["inference_root"],
                output_root=fx["output_root"],
                audit_path=fx["audit_path"],
                historical_root=fx["historical_root"],
                iter_batches_fn=fx["iter_batches_fn"],
                enforce_benchmark=False,
                bootstrap_replicates=200,
                bootstrap_seed=42,
            )

            # Verify all 9 required output files exist
            expected_files = {
                "leaderboard.csv",
                "per_train.csv",
                "regressions.csv",
                "subgroup_metrics.csv",
                "weighting.csv",
                "comparison.parquet",
                "intervals.csv",
                "validation_report.md",
                "manifest.json",
            }
            self.assertEqual({p.name for p in out_dir.iterdir()}, expected_files)

            # Verify manifest.json completeness and exact file hashes
            manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["contract_version"], CONTRACT_VERSION)
            self.assertEqual(manifest["status"], "complete")
            self.assertEqual(manifest["data_id"], fx["data_id"])
            self.assertTrue(manifest["scope"]["preliminary"])
            self.assertEqual(manifest["scope"]["pending_experiments"], ["G5", "G2", "G3"])
            for fname, digest in manifest["output_hashes"].items():
                self.assertEqual(sha256_file(out_dir / fname), digest)

            # Reload and verify leaderboard independently against comparison.parquet
            lb = pd.read_csv(out_dir / "leaderboard.csv")
            comp = pd.read_parquet(out_dir / "comparison.parquet")
            self.assertEqual(len(comp), 25)
            # Leading zero preserved in comparison.parquet
            self.assertIn("00100", set(comp["train_no"].tolist()))

            actual = comp["actual_delay_min"].to_numpy(dtype=np.float64)
            j_ids = comp["journey_id"].to_numpy(dtype=np.int64)
            t_nos = comp["train_no"].to_numpy(dtype=object)
            for run_key, col in (
                ("M0", "M0_predicted_delay_min"),
                (EXPECTED_H4_CONFIG_ID, "H4_s1_k10_predicted_delay_min"),
                ("g1_v1", "g1_v1"),
                ("g4_v1", "g4_v1"),
            ):
                ref_m = compute_aggregate_metrics(actual, comp[col].to_numpy(dtype=np.float64), j_ids, t_nos)
                lb_row = lb.loc[lb["run_id"] == run_key].iloc[0]
                self.assertAlmostEqual(float(lb_row["pair_mae"]), ref_m["pair_mae"], places=10)
                self.assertAlmostEqual(float(lb_row["journey_mae"]), ref_m["journey_mae"], places=10)
                self.assertAlmostEqual(float(lb_row["train_mae"]), ref_m["train_mae"], places=10)
                self.assertAlmostEqual(float(lb_row["p50_ae"]), ref_m["p50_ae"], places=10)
                self.assertAlmostEqual(float(lb_row["p90_ae"]), ref_m["p90_ae"], places=10)
                self.assertAlmostEqual(float(lb_row["p95_ae"]), ref_m["p95_ae"], places=10)

            # Verify overall MAE improved for g1_v1 vs both M0 and H4, yet train 99999 worsened!
            g1_lb = lb.loc[lb["run_id"] == "g1_v1"].iloc[0]
            self.assertGreater(float(g1_lb["gain_vs_m0_min"]), 0.0)
            self.assertGreater(float(g1_lb["gain_vs_h4_min"]), 0.0)

            pt = pd.read_csv(out_dir / "per_train.csv", dtype={"train_no": str})
            g1_99999 = pt.loc[(pt["run_id"] == "g1_v1") & (pt["train_no"] == "99999")].iloc[0]
            self.assertTrue(bool(g1_99999["worse_than_m0"]))
            self.assertTrue(bool(g1_99999["worse_than_h4"]))
            self.assertTrue(bool(g1_99999["new_regression_vs_m0"]))
            self.assertTrue(bool(g1_99999["tiny_group_uncertain"]))

            # Verify fixed H4-regressed cohort counts and recoveries
            reg = pd.read_csv(out_dir / "regressions.csv")
            # H4 regressed all = {"00100", "88888"} (2 trains), ge10 = {"00100"} (1 train)
            g1_h4reg_all = reg.loc[
                (reg["run_id"] == "g1_v1")
                & (reg["reference"] == "M0")
                & (reg["cohort"] == "h4_regressed_all")
            ].iloc[0]
            self.assertEqual(int(g1_h4reg_all["denominator"]), 2)
            self.assertEqual(int(g1_h4reg_all["recoveries_to_m0_or_better"]), 1)  # 00100 recovered
            self.assertEqual(int(g1_h4reg_all["still_worse_than_m0"]), 1)  # 88888 still worse

            g4_h4reg_all = reg.loc[
                (reg["run_id"] == "g4_v1")
                & (reg["reference"] == "M0")
                & (reg["cohort"] == "h4_regressed_all")
            ].iloc[0]
            self.assertEqual(int(g4_h4reg_all["recoveries_to_m0_or_better"]), 2)  # both recovered
            self.assertEqual(int(g4_h4reg_all["still_worse_than_m0"]), 0)

            g1_unaff = reg.loc[
                (reg["run_id"] == "g1_v1")
                & (reg["reference"] == "M0")
                & (reg["cohort"] == "h4_unaffected_all")
            ].iloc[0]
            self.assertEqual(int(g1_unaff["new_regressions_vs_m0"]), 1)  # train 99999

            # Verify weighting.csv contains paired differences vs G1
            w_df = pd.read_csv(out_dir / "weighting.csv")
            self.assertEqual(w_df["experiment"].tolist(), ["G1", "G4"])
            g4_w = w_df.loc[w_df["experiment"] == "G4"].iloc[0]
            self.assertAlmostEqual(float(g4_w["delta_pair_mae_vs_g1"]), float(lb.loc[lb["run_id"] == "g4_v1", "pair_mae"].iloc[0]) - float(g1_lb["pair_mae"]), places=10)

            # Verify intervals.csv has 2 rows per candidate run (vs M0 and vs H4_s1_k10)
            int_df = pd.read_csv(out_dir / "intervals.csv")
            self.assertEqual(len(int_df), 4)
            self.assertEqual(set(int_df["reference"].tolist()), {"M0", EXPECTED_H4_CONFIG_ID})

            # Verify subgroup_metrics.csv includes all mandatory diagnostic dimensions
            sub_df = pd.read_csv(out_dir / "subgroup_metrics.csv")
            expected_dims = {
                "train_type_normalized",
                "current_zone",
                "destination_zone",
                "l1_support_bin",
                "journey_pairs_bin",
                "delay_bucket",
                "duration_bucket",
                "severe_delay_ge_120",
                "long_duration_ge_240",
                "service_journeys_bin",
                "train_12004",
                "signed_error_regime",
            }
            self.assertTrue(expected_dims.issubset(set(sub_df["dimension"].unique())))

            # Verify validation_report.md contains preliminary notice, feature importance & train 12004
            report_text = (out_dir / "validation_report.md").read_text(encoding="utf-8")
            self.assertIn("PRELIMINARY COMPARISON", report_text)
            self.assertIn("Feature Importance", report_text)
            self.assertIn("12004", report_text)

            # Refuses conflicting overwrite on the same comparison_id
            with self.assertRaises(FileExistsError):
                evaluate_runs(
                    ["g1_v1"],
                    "cmp_e2e_v1",
                    training_root=fx["training_root"],
                    inference_root=fx["inference_root"],
                    output_root=fx["output_root"],
                    audit_path=fx["audit_path"],
                    historical_root=fx["historical_root"],
                    iter_batches_fn=fx["iter_batches_fn"],
                    enforce_benchmark=False,
                )

    def test_rejects_wrong_h4_column(self) -> None:
        with tempfile.TemporaryDirectory(prefix="eval_wrong_h4_") as tmp:
            root = Path(tmp)
            rows = [
                _default_row(
                    sample_id=_make_sample_id(100, 1),
                    train_no="12004",
                    current_delay_min=60.0,
                    target_arrival_delay_min=45.0,
                    h4_pred=50.0,
                )
            ]
            fx = _build_synthetic_fixture(
                root,
                rows_spec=rows,
                runs_spec=[{"run_id": "g1_v1", "experiment": "G1", "pred_delay": [48.0]}],
            )
            with self.assertRaisesRegex(EvaluationContractError, "selected_predicted_delay_min"):
                evaluate_runs(
                    ["g1_v1"],
                    "cmp_wrong_col",
                    training_root=fx["training_root"],
                    inference_root=fx["inference_root"],
                    output_root=fx["output_root"],
                    audit_path=fx["audit_path"],
                    historical_root=fx["historical_root"],
                    iter_batches_fn=fx["iter_batches_fn"],
                    enforce_benchmark=False,
                    h4_prediction_column="H4_predicted_delay_min",
                )

    def test_rejects_wrong_h4_model_identity_digest(self) -> None:
        with tempfile.TemporaryDirectory(prefix="eval_bad_h4_sha_") as tmp:
            root = Path(tmp)
            rows = [
                _default_row(
                    sample_id=_make_sample_id(100, 1),
                    train_no="12004",
                    current_delay_min=60.0,
                    target_arrival_delay_min=45.0,
                    h4_pred=50.0,
                )
            ]
            fx = _build_synthetic_fixture(
                root,
                rows_spec=rows,
                runs_spec=[{"run_id": "g1_v1", "experiment": "G1", "pred_delay": [48.0]}],
                wrong_model_sha_in_selected_config=True,
            )
            with self.assertRaisesRegex(EvaluationContractError, "model_manifest_sha256"):
                evaluate_runs(
                    ["g1_v1"],
                    "cmp_bad_h4_sha",
                    training_root=fx["training_root"],
                    inference_root=fx["inference_root"],
                    output_root=fx["output_root"],
                    audit_path=fx["audit_path"],
                    historical_root=fx["historical_root"],
                    iter_batches_fn=fx["iter_batches_fn"],
                    enforce_benchmark=False,
                )

    def test_rejects_incomplete_historical_support(self) -> None:
        with tempfile.TemporaryDirectory(prefix="eval_inc_sup_") as tmp:
            root = Path(tmp)
            rows = [
                _default_row(
                    sample_id=_make_sample_id(100, 1),
                    train_no="12004",
                    current_delay_min=60.0,
                    target_arrival_delay_min=45.0,
                    h4_pred=50.0,
                ),
                _default_row(
                    sample_id=_make_sample_id(101, 1),
                    train_no="12004",
                    current_delay_min=30.0,
                    target_arrival_delay_min=35.0,
                    h4_pred=32.0,
                ),
            ]
            fx = _build_synthetic_fixture(
                root,
                rows_spec=rows,
                runs_spec=[{"run_id": "g1_v1", "experiment": "G1", "pred_delay": [48.0, 33.0]}],
                incomplete_support=True,
            )
            with self.assertRaisesRegex(EvaluationContractError, "Incomplete historical support"):
                evaluate_runs(
                    ["g1_v1"],
                    "cmp_inc_sup",
                    training_root=fx["training_root"],
                    inference_root=fx["inference_root"],
                    output_root=fx["output_root"],
                    audit_path=fx["audit_path"],
                    historical_root=fx["historical_root"],
                    iter_batches_fn=fx["iter_batches_fn"],
                    enforce_benchmark=False,
                )

    def test_rejects_stale_model_and_prediction_digests(self) -> None:
        with tempfile.TemporaryDirectory(prefix="eval_stale_") as tmp:
            root = Path(tmp)
            rows = [
                _default_row(
                    sample_id=_make_sample_id(100, 1),
                    train_no="12004",
                    current_delay_min=60.0,
                    target_arrival_delay_min=45.0,
                    h4_pred=50.0,
                )
            ]
            fx = _build_synthetic_fixture(
                root,
                rows_spec=rows,
                runs_spec=[{"run_id": "g1_v1", "experiment": "G1", "pred_delay": [48.0]}],
            )
            # Corrupt model.cbm on disk -> stale model digest
            (fx["training_root"] / "g1_v1" / "model.cbm").write_bytes(b"tampered-model")
            with self.assertRaisesRegex(EvaluationContractError, "model.cbm digest"):
                evaluate_runs(
                    ["g1_v1"],
                    "cmp_stale_model",
                    training_root=fx["training_root"],
                    inference_root=fx["inference_root"],
                    output_root=fx["output_root"],
                    audit_path=fx["audit_path"],
                    historical_root=fx["historical_root"],
                    iter_batches_fn=fx["iter_batches_fn"],
                    enforce_benchmark=False,
                )

        with tempfile.TemporaryDirectory(prefix="eval_stale_pred_") as tmp:
            root = Path(tmp)
            rows = [
                _default_row(
                    sample_id=_make_sample_id(100, 1),
                    train_no="12004",
                    current_delay_min=60.0,
                    target_arrival_delay_min=45.0,
                    h4_pred=50.0,
                )
            ]
            fx = _build_synthetic_fixture(
                root,
                rows_spec=rows,
                runs_spec=[{"run_id": "g1_v1", "experiment": "G1", "pred_delay": [48.0]}],
            )
            # Corrupt predictions.parquet on disk -> stale prediction digest
            (fx["inference_root"] / "g1_v1" / "predictions.parquet").write_bytes(b"tampered-parquet")
            with self.assertRaisesRegex(EvaluationContractError, "predictions.parquet digest"):
                evaluate_runs(
                    ["g1_v1"],
                    "cmp_stale_pred",
                    training_root=fx["training_root"],
                    inference_root=fx["inference_root"],
                    output_root=fx["output_root"],
                    audit_path=fx["audit_path"],
                    historical_root=fx["historical_root"],
                    iter_batches_fn=fx["iter_batches_fn"],
                    enforce_benchmark=False,
                )

    def test_rejects_broken_change_delay_identity_in_predictions(self) -> None:
        with tempfile.TemporaryDirectory(prefix="eval_bad_identity_") as tmp:
            root = Path(tmp)
            rows = [
                _default_row(
                    sample_id=_make_sample_id(100, 1),
                    train_no="12004",
                    current_delay_min=60.0,
                    target_arrival_delay_min=45.0,
                    h4_pred=50.0,
                )
            ]
            fx = _build_synthetic_fixture(
                root,
                rows_spec=rows,
                runs_spec=[{"run_id": "g1_v1", "experiment": "G1", "pred_delay": [48.0]}],
            )
            # Rewrite predictions.parquet with inconsistent predicted_change_min and update its digest
            pred_path = fx["inference_root"] / "g1_v1" / "predictions.parquet"
            bad_df = pd.DataFrame(
                {
                    "sample_id": np.array([_make_sample_id(100, 1)], dtype=np.int64),
                    "predicted_change_min": np.array([-5.0], dtype=np.float64),  # 60 + (-5) = 55 != 48
                    "predicted_delay_min": np.array([48.0], dtype=np.float64),
                }
            )
            pq.write_table(pa.Table.from_pandas(bad_df, preserve_index=False), pred_path, compression="zstd")
            im_path = fx["inference_root"] / "g1_v1" / "manifest.json"
            im = json.loads(im_path.read_text(encoding="utf-8"))
            im["prediction_sha256"] = sha256_file(pred_path)
            im_path.write_text(json.dumps(im, indent=2), encoding="utf-8")

            with self.assertRaisesRegex(EvaluationContractError, "current_delay_min \\+ predicted_change_min"):
                evaluate_runs(
                    ["g1_v1"],
                    "cmp_bad_id",
                    training_root=fx["training_root"],
                    inference_root=fx["inference_root"],
                    output_root=fx["output_root"],
                    audit_path=fx["audit_path"],
                    historical_root=fx["historical_root"],
                    iter_batches_fn=fx["iter_batches_fn"],
                    enforce_benchmark=False,
                )

    def test_fallback_frozen_h4_predictor_when_comparison_parquet_missing(self) -> None:
        """If comparison.parquet is absent but a verified frozen H4 predictor is provided,
        evaluate_runs uses HistoricalPredictor.predict_batch(..., variant='H4', min_support=1, k=10)
        and records fallback_used=True.
        """
        with tempfile.TemporaryDirectory(prefix="eval_h4_fallback_") as tmp:
            root = Path(tmp)
            rows = [
                _default_row(
                    sample_id=_make_sample_id(100, 1),
                    train_no="12004",
                    current_delay_min=60.0,
                    target_arrival_delay_min=45.0,
                    h4_pred=49.0,
                ),
                _default_row(
                    sample_id=_make_sample_id(101, 1),
                    train_no="12004",
                    current_delay_min=20.0,
                    target_arrival_delay_min=25.0,
                    h4_pred=22.0,
                ),
            ]
            fx = _build_synthetic_fixture(
                root,
                rows_spec=rows,
                runs_spec=[{"run_id": "g1_v1", "experiment": "G1", "pred_delay": [48.0, 24.0]}],
                omit_comparison_parquet=True,
            )

            called_args: list[tuple[str, int, float]] = []

            class _FakeFrozenH4Predictor:
                def predict_batch(
                    self, df: pd.DataFrame, *, variant: str, min_support: int, k: float
                ) -> pd.DataFrame:
                    called_args.append((variant, min_support, k))
                    lookup = {_make_sample_id(100, 1): 49.0, _make_sample_id(101, 1): 22.0}
                    return pd.DataFrame(
                        {
                            "sample_id": df["sample_id"].astype(np.int64),
                            "predicted_delay_min": [lookup[int(sid)] for sid in df["sample_id"]],
                        }
                    )

            out_dir = evaluate_runs(
                ["g1_v1"],
                "cmp_h4_fb",
                training_root=fx["training_root"],
                inference_root=fx["inference_root"],
                output_root=fx["output_root"],
                audit_path=fx["audit_path"],
                historical_root=fx["historical_root"],
                historical_predictor=_FakeFrozenH4Predictor(),
                iter_batches_fn=fx["iter_batches_fn"],
                enforce_benchmark=False,
                bootstrap_replicates=50,
            )
            self.assertEqual(called_args, [("H4", 1, 10.0)])
            manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertTrue(manifest["selected_h4_identity"]["fallback_used"])
            self.assertEqual(manifest["selected_h4_identity"]["source"], "frozen_h4_fallback")

    def test_blocker_when_neither_comparison_parquet_nor_frozen_h4_available(self) -> None:
        with tempfile.TemporaryDirectory(prefix="eval_blocker_") as tmp:
            root = Path(tmp)
            rows = [
                _default_row(
                    sample_id=_make_sample_id(100, 1),
                    train_no="12004",
                    current_delay_min=60.0,
                    target_arrival_delay_min=45.0,
                    h4_pred=49.0,
                )
            ]
            fx = _build_synthetic_fixture(
                root,
                rows_spec=rows,
                runs_spec=[{"run_id": "g1_v1", "experiment": "G1", "pred_delay": [48.0]}],
                omit_comparison_parquet=True,
            )
            with self.assertRaises(EvaluationBlockerError):
                evaluate_runs(
                    ["g1_v1"],
                    "cmp_blocker",
                    training_root=fx["training_root"],
                    inference_root=fx["inference_root"],
                    output_root=fx["output_root"],
                    audit_path=fx["audit_path"],
                    historical_root=fx["historical_root"],
                    iter_batches_fn=fx["iter_batches_fn"],
                    enforce_benchmark=False,
                )

    def test_rejects_duplicate_missing_extra_and_nonfinite_predictions(self) -> None:
        base_rows = [
            _default_row(
                sample_id=_make_sample_id(100, 1),
                train_no="12004",
                current_delay_min=60.0,
                target_arrival_delay_min=45.0,
                h4_pred=50.0,
            ),
            _default_row(
                sample_id=_make_sample_id(101, 1),
                train_no="12004",
                current_delay_min=20.0,
                target_arrival_delay_min=25.0,
                h4_pred=22.0,
            ),
        ]

        # Duplicate sample_id in PRED
        with tempfile.TemporaryDirectory(prefix="eval_dup_") as tmp:
            root = Path(tmp)
            fx = _build_synthetic_fixture(
                root,
                rows_spec=base_rows,
                runs_spec=[{"run_id": "g1_v1", "experiment": "G1", "pred_delay": [48.0, 23.0]}],
            )
            pred_path = fx["inference_root"] / "g1_v1" / "predictions.parquet"
            dup_df = pd.DataFrame(
                {
                    "sample_id": np.array([_make_sample_id(100, 1), _make_sample_id(100, 1)], dtype=np.int64),
                    "predicted_change_min": np.array([-12.0, -12.0], dtype=np.float64),
                    "predicted_delay_min": np.array([48.0, 48.0], dtype=np.float64),
                }
            )
            pq.write_table(pa.Table.from_pandas(dup_df, preserve_index=False), pred_path, compression="zstd")
            im_path = fx["inference_root"] / "g1_v1" / "manifest.json"
            im = json.loads(im_path.read_text(encoding="utf-8"))
            im["prediction_sha256"] = sha256_file(pred_path)
            im_path.write_text(json.dumps(im, indent=2), encoding="utf-8")
            with self.assertRaisesRegex(EvaluationContractError, "duplicate sample_id"):
                evaluate_runs(
                    ["g1_v1"],
                    "cmp_dup",
                    training_root=fx["training_root"],
                    inference_root=fx["inference_root"],
                    output_root=fx["output_root"],
                    audit_path=fx["audit_path"],
                    historical_root=fx["historical_root"],
                    iter_batches_fn=fx["iter_batches_fn"],
                    enforce_benchmark=False,
                )

        # Extra/wrong sample_id in PRED (same row count, mismatched ID set)
        with tempfile.TemporaryDirectory(prefix="eval_extra_") as tmp:
            root = Path(tmp)
            fx = _build_synthetic_fixture(
                root,
                rows_spec=base_rows,
                runs_spec=[{"run_id": "g1_v1", "experiment": "G1", "pred_delay": [48.0, 23.0]}],
            )
            pred_path = fx["inference_root"] / "g1_v1" / "predictions.parquet"
            bad_id_df = pd.DataFrame(
                {
                    "sample_id": np.array([_make_sample_id(100, 1), _make_sample_id(999, 1)], dtype=np.int64),
                    "predicted_change_min": np.array([-12.0, 3.0], dtype=np.float64),
                    "predicted_delay_min": np.array([48.0, 23.0], dtype=np.float64),
                }
            )
            pq.write_table(pa.Table.from_pandas(bad_id_df, preserve_index=False), pred_path, compression="zstd")
            im_path = fx["inference_root"] / "g1_v1" / "manifest.json"
            im = json.loads(im_path.read_text(encoding="utf-8"))
            im["prediction_sha256"] = sha256_file(pred_path)
            im_path.write_text(json.dumps(im, indent=2), encoding="utf-8")
            with self.assertRaisesRegex(EvaluationContractError, "sample_id set mismatch"):
                evaluate_runs(
                    ["g1_v1"],
                    "cmp_extra",
                    training_root=fx["training_root"],
                    inference_root=fx["inference_root"],
                    output_root=fx["output_root"],
                    audit_path=fx["audit_path"],
                    historical_root=fx["historical_root"],
                    iter_batches_fn=fx["iter_batches_fn"],
                    enforce_benchmark=False,
                )

        # Non-finite prediction value
        with tempfile.TemporaryDirectory(prefix="eval_nan_") as tmp:
            root = Path(tmp)
            fx = _build_synthetic_fixture(
                root,
                rows_spec=base_rows,
                runs_spec=[{"run_id": "g1_v1", "experiment": "G1", "pred_delay": [48.0, 23.0]}],
            )
            pred_path = fx["inference_root"] / "g1_v1" / "predictions.parquet"
            nan_df = pd.DataFrame(
                {
                    "sample_id": np.array([_make_sample_id(100, 1), _make_sample_id(101, 1)], dtype=np.int64),
                    "predicted_change_min": np.array([float("nan"), 3.0], dtype=np.float64),
                    "predicted_delay_min": np.array([float("nan"), 23.0], dtype=np.float64),
                }
            )
            pq.write_table(pa.Table.from_pandas(nan_df, preserve_index=False), pred_path, compression="zstd")
            im_path = fx["inference_root"] / "g1_v1" / "manifest.json"
            im = json.loads(im_path.read_text(encoding="utf-8"))
            im["prediction_sha256"] = sha256_file(pred_path)
            im_path.write_text(json.dumps(im, indent=2), encoding="utf-8")
            with self.assertRaisesRegex(EvaluationContractError, "non-finite"):
                evaluate_runs(
                    ["g1_v1"],
                    "cmp_nan",
                    training_root=fx["training_root"],
                    inference_root=fx["inference_root"],
                    output_root=fx["output_root"],
                    audit_path=fx["audit_path"],
                    historical_root=fx["historical_root"],
                    iter_batches_fn=fx["iter_batches_fn"],
                    enforce_benchmark=False,
                )

    def test_all_five_experiments_g1_to_g5_with_weighting_tradeoff_and_ablations(self) -> None:
        with tempfile.TemporaryDirectory(prefix="eval_all5_") as tmp:
            root = Path(tmp)
            # Train A: 1 journey with 4 pairs; Train B: 1 journey with 1 pair.
            # G1 optimizes pair MAE (low error on A, higher on B);
            # G5 optimizes journey/train MAE (slightly worse pair MAE, lower journey/train MAE).
            rows = [
                _default_row(
                    sample_id=_make_sample_id(200, seq),
                    train_no="12004",
                    current_delay_min=10.0,
                    target_arrival_delay_min=20.0,
                    h4_pred=15.0,
                )
                for seq in (1, 2, 3, 4)
            ] + [
                _default_row(
                    sample_id=_make_sample_id(201, 1),
                    train_no="02005",
                    current_delay_min=10.0,
                    target_arrival_delay_min=30.0,
                    h4_pred=20.0,
                )
            ]
            # Actuals: [20, 20, 20, 20, 30]
            fx = _build_synthetic_fixture(
                root,
                rows_spec=rows,
                runs_spec=[
                    {"run_id": "g1_v1", "experiment": "G1", "pred_delay": [19.0, 19.0, 19.0, 19.0, 22.0]},  # pair=2.4, journey=4.5
                    {"run_id": "g4_v1", "experiment": "G4", "pred_delay": [18.5, 18.5, 18.5, 18.5, 25.0]},  # pair=2.2, journey=3.25
                    {"run_id": "g5_v1", "experiment": "G5", "pred_delay": [17.0, 17.0, 17.0, 17.0, 29.0]},  # pair=2.6 (>G1), journey=2.0 (<G1) -> tradeoff!
                    {"run_id": "g2_v1", "experiment": "G2", "pred_delay": [18.0, 18.0, 18.0, 18.0, 24.0]},
                    {"run_id": "g3_v1", "experiment": "G3", "pred_delay": [17.5, 17.5, 17.5, 17.5, 26.0]},
                ],
            )
            out_dir = evaluate_runs(
                ["g1_v1", "g4_v1", "g5_v1", "g2_v1", "g3_v1"],
                "full_5_v1",
                training_root=fx["training_root"],
                inference_root=fx["inference_root"],
                output_root=fx["output_root"],
                audit_path=fx["audit_path"],
                historical_root=fx["historical_root"],
                iter_batches_fn=fx["iter_batches_fn"],
                enforce_benchmark=False,
                bootstrap_replicates=100,
            )
            manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertFalse(manifest["scope"]["preliminary"])
            self.assertEqual(manifest["scope"]["pending_experiments"], [])

            lb = pd.read_csv(out_dir / "leaderboard.csv")
            # G4 wins pair MAE (2.2), G5 wins journey MAE (2.0) and train MAE (2.0)
            self.assertEqual(lb.loc[lb["is_pair_mae_winner"], "run_id"].iloc[0], "g4_v1")
            self.assertEqual(lb.loc[lb["is_journey_mae_winner"], "run_id"].iloc[0], "g5_v1")
            self.assertEqual(lb.loc[lb["is_train_mae_winner"], "run_id"].iloc[0], "g5_v1")

            report_text = (out_dir / "validation_report.md").read_text(encoding="utf-8")
            self.assertIn("COMPLETE 5-EXPERIMENT COMPARISON", report_text)
            self.assertIn("Tradeoff (`G5` vs `G1`)", report_text)
            self.assertIn("Target Choice (`G2` direct vs `G1` change)", report_text)
            self.assertIn("Loss Function (`G3` RMSE vs `G1` MAE)", report_text)


if __name__ == "__main__":
    unittest.main()
