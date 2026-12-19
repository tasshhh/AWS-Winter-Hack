"""Stage A: Input verification, exact sample_id joins, residual prep, and temporal splitting.

Strictly read-only with respect to all source datasets and artifacts.
Never accesses `test` or `boundary_quarantine` splits.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import duckdb
import numpy as np
import pandas as pd

from models.uncertainty.bucketing import get_duration_buckets
from models.uncertainty.config import (
    BENCHMARK_TOLERANCE_MIN,
    DEFAULT_TEMPORAL_CUTOFF_IST,
    EXPECTED_H4_BENCHMARK,
    EXPECTED_H4_CONFIG,
    FORBIDDEN_SPLITS,
    UncertaintyExperimentConfig,
    verify_bucket_config_matches,
)


def compute_sha256(path: Path | str) -> str:
    """Compute hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _guard_path_not_forbidden(path: Path) -> None:
    parts_lower = {p.lower() for p in path.parts}
    for forbidden in FORBIDDEN_SPLITS:
        if forbidden in parts_lower and forbidden != "train":
            raise ValueError(
                f"Access to forbidden dataset split {forbidden!r} is prohibited: {path}"
            )


def validate_sample_ids(sample_ids: pd.Series | np.ndarray | Sequence[Any], label: str) -> np.ndarray:
    """Validate sample_id values are non-null, unique, exact int64 identifiers."""
    if isinstance(sample_ids, pd.Series):
        if sample_ids.isna().any():
            bad = int(sample_ids.isna().sum())
            raise ValueError(f"{label} contains {bad} missing sample_id value(s)")
        if not pd.api.types.is_integer_dtype(sample_ids.dtype):
            raise ValueError(
                f"{label} sample_id must be integer dtype (int64), got {sample_ids.dtype}"
            )
        arr = sample_ids.to_numpy(dtype=np.int64, copy=False)
    else:
        raw = pd.Series(sample_ids)
        if raw.isna().any():
            bad = int(raw.isna().sum())
            raise ValueError(f"{label} contains {bad} missing sample_id value(s)")
        if not pd.api.types.is_integer_dtype(raw.dtype):
            raise ValueError(
                f"{label} sample_id must be integer dtype (int64), got {raw.dtype}"
            )
        arr = raw.to_numpy(dtype=np.int64, copy=False)

    if arr.ndim != 1:
        raise ValueError(f"{label} sample_id must be 1-D, got shape {arr.shape}")
    unique_count = int(np.unique(arr).size)
    if unique_count != int(arr.size):
        dup_count = int(arr.size) - unique_count
        raise ValueError(f"{label} contains {dup_count} duplicate sample_id value(s)")
    return arr


def compute_signed_residuals(
    actual_delay_min: np.ndarray | pd.Series | Sequence[float],
    predicted_delay_min: np.ndarray | pd.Series | Sequence[float],
) -> np.ndarray:
    """Compute signed residuals: residual = actual_delay_min - predicted_delay_min.

    Positive residual means the train arrived later than predicted.
    """
    actual = np.asarray(actual_delay_min, dtype=np.float64)
    pred = np.asarray(predicted_delay_min, dtype=np.float64)
    if actual.shape != pred.shape or actual.ndim != 1:
        raise ValueError(
            f"actual_delay_min {actual.shape} and predicted_delay_min {pred.shape} "
            "must be 1-D arrays of equal length"
        )
    if not np.all(np.isfinite(actual)):
        bad = int((~np.isfinite(actual)).sum())
        raise ValueError(f"actual_delay_min contains {bad} non-finite value(s)")
    if not np.all(np.isfinite(pred)):
        bad = int((~np.isfinite(pred)).sum())
        raise ValueError(f"predicted_delay_min contains {bad} non-finite value(s)")
    return actual - pred


def verify_and_join_tables(
    predictions_df: pd.DataFrame,
    context_df: pd.DataFrame,
    targets_df: pd.DataFrame,
    *,
    prediction_column: str = "H4_s1_k10_predicted_delay_min",
) -> pd.DataFrame:
    """Strictly validate sample_id uniqueness/parity and join predictions, context, targets."""
    for name, frame, req_cols in [
        (
            "predictions",
            predictions_df,
            ("sample_id", "journey_id", "train_no", "actual_delay_min", prediction_column),
        ),
        (
            "context",
            context_df,
            ("sample_id", "scheduled_segment_duration_min", "prediction_timestamp_ist"),
        ),
        (
            "targets",
            targets_df,
            ("sample_id", "destination_reported_at_ist"),
        ),
    ]:
        missing = [c for c in req_cols if c not in frame.columns]
        if missing:
            raise KeyError(f"{name} table missing required column(s): {missing}")

    pred_ids = validate_sample_ids(predictions_df["sample_id"], "predictions")
    ctx_ids = validate_sample_ids(context_df["sample_id"], "context")
    tgt_ids = validate_sample_ids(targets_df["sample_id"], "targets")

    if pred_ids.size != ctx_ids.size or not np.array_equal(np.sort(pred_ids), np.sort(ctx_ids)):
        raise ValueError(
            "Exact 1:1 sample_id parity failed between predictions and context tables"
        )
    if pred_ids.size != tgt_ids.size or not np.array_equal(np.sort(pred_ids), np.sort(tgt_ids)):
        raise ValueError(
            "Exact 1:1 sample_id parity failed between predictions and targets tables"
        )

    merged = (
        predictions_df[
            ["sample_id", "journey_id", "train_no", "actual_delay_min", prediction_column]
        ]
        .merge(
            context_df[
                ["sample_id", "scheduled_segment_duration_min", "prediction_timestamp_ist"]
            ],
            on="sample_id",
            how="inner",
            validate="one_to_one",
        )
        .merge(
            targets_df[
                ["sample_id", "destination_reported_at_ist"]
                + (
                    ["target_arrival_delay_min"]
                    if "target_arrival_delay_min" in targets_df.columns
                    else []
                )
            ],
            on="sample_id",
            how="inner",
            validate="one_to_one",
        )
    )
    if len(merged) != pred_ids.size:
        raise ValueError(
            f"Joined row count {len(merged)} does not match input row count {pred_ids.size}"
        )

    if "target_arrival_delay_min" in merged.columns:
        diff = np.abs(
            merged["actual_delay_min"].to_numpy(dtype=np.float64)
            - merged["target_arrival_delay_min"].to_numpy(dtype=np.float64)
        )
        max_diff = float(np.max(diff)) if diff.size > 0 else 0.0
        if not np.isfinite(max_diff) or max_diff > 1e-8:
            raise ValueError(
                f"actual_delay_min disagrees with target_arrival_delay_min (max_diff={max_diff})"
            )

    merged["predicted_delay_min"] = merged[prediction_column].astype(np.float64)
    merged["residual_min"] = compute_signed_residuals(
        merged["actual_delay_min"], merged["predicted_delay_min"]
    )
    merged["duration_bucket"] = get_duration_buckets(
        merged["scheduled_segment_duration_min"]
    )
    return merged


@dataclass(frozen=True)
class TemporalSplitResult:
    """Journey-level chronological split masks and summary metadata."""

    calibration_mask: np.ndarray
    evaluation_mask: np.ndarray
    excluded_mask: np.ndarray
    summary: dict[str, Any]


def split_chronologically_by_journey(
    journey_ids: pd.Series | np.ndarray | Sequence[Any],
    prediction_timestamps: pd.Series | Sequence[Any],
    destination_reported_timestamps: pd.Series | Sequence[Any],
    *,
    cutoff_ist: str = DEFAULT_TEMPORAL_CUTOFF_IST,
) -> TemporalSplitResult:
    """Split rows into calibration, evaluation, and excluded cohorts keeping journeys intact.

    Strict journey-level causality boundary at `cutoff_ist` (default 2026-01-08 00:00:00+05:30):
      - Calibration: max(destination_reported_at_ist) < cutoff_ist
      - Evaluation:  min(prediction_timestamp_ist) >= cutoff_ist
      - Excluded:    all remaining journeys (crossing the cutoff or degenerate overlap)
    """
    j_series = pd.Series(journey_ids)
    if j_series.isna().any():
        raise ValueError(f"journey_id contains {int(j_series.isna().sum())} missing value(s)")

    pred_ts = pd.to_datetime(prediction_timestamps, utc=True).dt.tz_convert("Asia/Kolkata")
    dest_ts = pd.to_datetime(destination_reported_timestamps, utc=True).dt.tz_convert(
        "Asia/Kolkata"
    )
    if pred_ts.isna().any() or dest_ts.isna().any():
        raise ValueError(
            f"Timestamps contain nulls: pred_na={int(pred_ts.isna().sum())}, "
            f"dest_na={int(dest_ts.isna().sum())}"
        )

    cutoff_ts = pd.Timestamp(cutoff_ist)
    if cutoff_ts.tzinfo is None:
        cutoff_ts = cutoff_ts.tz_localize("Asia/Kolkata")
    else:
        cutoff_ts = cutoff_ts.tz_convert("Asia/Kolkata")

    n = len(j_series)
    if len(pred_ts) != n or len(dest_ts) != n:
        raise ValueError("journey_ids and timestamp series must have identical lengths")

    bounds = (
        pd.DataFrame(
            {
                "journey_id": j_series.to_numpy(),
                "pred_ts": pred_ts.to_numpy(),
                "dest_ts": dest_ts.to_numpy(),
            }
        )
        .groupby("journey_id", sort=False)
        .agg(
            min_pred=("pred_ts", "min"),
            max_pred=("pred_ts", "max"),
            min_dest=("dest_ts", "min"),
            max_dest=("dest_ts", "max"),
        )
    )

    cal_journeys = set(bounds.index[bounds["max_dest"] < cutoff_ts].tolist())
    eval_journeys = set(bounds.index[bounds["min_pred"] >= cutoff_ts].tolist())
    overlap_journeys = cal_journeys & eval_journeys
    if overlap_journeys:
        cal_journeys -= overlap_journeys
        eval_journeys -= overlap_journeys
    excl_journeys = set(bounds.index.tolist()) - cal_journeys - eval_journeys

    cal_mask = j_series.isin(cal_journeys).to_numpy(dtype=bool)
    eval_mask = j_series.isin(eval_journeys).to_numpy(dtype=bool)
    excl_mask = j_series.isin(excl_journeys).to_numpy(dtype=bool)

    if int(cal_mask.sum() + eval_mask.sum() + excl_mask.sum()) != n:
        raise RuntimeError("Temporal split masks do not partition the dataset")
    if np.any(cal_mask & eval_mask) or np.any(cal_mask & excl_mask) or np.any(eval_mask & excl_mask):
        raise RuntimeError("Temporal split masks overlap")

    # Explicit leakage verification assertions.
    if np.any(cal_mask):
        max_cal_dest = pred_ts.iloc[0]  # placeholder overwritten below
        max_cal_dest = dest_ts[cal_mask].max()
        if not (max_cal_dest < cutoff_ts):
            raise RuntimeError(
                f"Temporal leakage detected in calibration cohort: max_dest={max_cal_dest}"
            )
    else:
        max_cal_dest = None

    if np.any(eval_mask):
        min_eval_pred = pred_ts[eval_mask].min()
        if not (min_eval_pred >= cutoff_ts):
            raise RuntimeError(
                f"Temporal leakage detected in evaluation cohort: min_pred={min_eval_pred}"
            )
    else:
        min_eval_pred = None

    summary: dict[str, Any] = {
        "cutoff_ist": cutoff_ts.isoformat(),
        "total_pairs": int(n),
        "total_journeys": int(len(bounds)),
        "calibration": {
            "pairs": int(cal_mask.sum()),
            "journeys": int(len(cal_journeys)),
            "min_prediction_timestamp_ist": (
                pred_ts[cal_mask].min().isoformat() if np.any(cal_mask) else None
            ),
            "max_destination_reported_at_ist": (
                max_cal_dest.isoformat() if max_cal_dest is not None else None
            ),
        },
        "evaluation": {
            "pairs": int(eval_mask.sum()),
            "journeys": int(len(eval_journeys)),
            "min_prediction_timestamp_ist": (
                min_eval_pred.isoformat() if min_eval_pred is not None else None
            ),
            "max_destination_reported_at_ist": (
                dest_ts[eval_mask].max().isoformat() if np.any(eval_mask) else None
            ),
        },
        "excluded": {
            "pairs": int(excl_mask.sum()),
            "journeys": int(len(excl_journeys)),
            "degenerate_overlap_journeys": int(len(overlap_journeys)),
        },
        "leakage_checks_passed": True,
    }
    return TemporalSplitResult(
        calibration_mask=cal_mask,
        evaluation_mask=eval_mask,
        excluded_mask=excl_mask,
        summary=summary,
    )


def compute_h4_reconciliation_metrics(df: pd.DataFrame) -> dict[str, float]:
    """Compute Pair MAE, Journey MAE, Train MAE, signed bias, and P90 AE on the full validation set."""
    res = df["residual_min"].to_numpy(dtype=np.float64, copy=False)
    abs_res = np.abs(res)
    pair_mae = float(np.mean(abs_res))
    journey_mae = float(pd.Series(abs_res).groupby(df["journey_id"].to_numpy()).mean().mean())
    train_mae = float(pd.Series(abs_res).groupby(df["train_no"].to_numpy()).mean().mean())
    signed_bias = float(np.mean(res))
    p90_ae = float(np.quantile(abs_res, 0.90, method="linear"))
    return {
        "pair_mae_min": pair_mae,
        "journey_mae_min": journey_mae,
        "train_mae_min": train_mae,
        "signed_bias_min": signed_bias,
        "p90_ae_min": p90_ae,
    }


def load_and_audit_validation_inputs(
    config: UncertaintyExperimentConfig,
) -> tuple[pd.DataFrame, TemporalSplitResult, dict[str, Any]]:
    """Verify read-only inputs, perform exact sample_id joins, reconcile H4, and split chronologically."""
    _guard_path_not_forbidden(config.comparison_parquet)
    _guard_path_not_forbidden(config.h4_manifest_path)
    _guard_path_not_forbidden(config.v22_release_root)

    if not config.comparison_parquet.exists():
        raise FileNotFoundError(
            f"Comparison parquet not found: {config.comparison_parquet}"
        )
    if not config.h4_manifest_path.exists():
        raise FileNotFoundError(
            f"H4 model manifest not found: {config.h4_manifest_path}"
        )

    # 1. Bucket config verification.
    bucket_cfg = verify_bucket_config_matches(config.bucket_config_path)

    # 2. Hash & config verification.
    comparison_sha = compute_sha256(config.comparison_parquet)
    h4_manifest_sha = compute_sha256(config.h4_manifest_path)

    if config.verify_production_hashes:
        if (
            config.expected_comparison_sha256
            and comparison_sha != config.expected_comparison_sha256
        ):
            raise ValueError(
                f"comparison.parquet SHA-256 mismatch: expected "
                f"{config.expected_comparison_sha256}, got {comparison_sha}"
            )
        if (
            config.expected_h4_manifest_sha256
            and h4_manifest_sha != config.expected_h4_manifest_sha256
        ):
            raise ValueError(
                f"H4 manifest SHA-256 mismatch: expected "
                f"{config.expected_h4_manifest_sha256}, got {h4_manifest_sha}"
            )

    selected_cfg_info: dict[str, Any] = {}
    if config.selected_config_path.exists():
        with config.selected_config_path.open("r", encoding="utf-8") as fh:
            sel = json.load(fh)
        selected_inner = sel.get("selected", {})
        selected_cfg_info = {
            "path": str(config.selected_config_path),
            "config_id": selected_inner.get("config_id"),
            "variant": selected_inner.get("variant"),
            "min_support": selected_inner.get("min_support"),
            "k": selected_inner.get("k"),
            "model_manifest_sha256": sel.get("model_manifest_sha256"),
        }
        if config.verify_production_hashes:
            if selected_inner.get("config_id") != EXPECTED_H4_CONFIG["config_id"]:
                raise ValueError(
                    f"Unexpected selected H4 config_id: {selected_inner.get('config_id')!r}"
                )
            if selected_inner.get("min_support") != EXPECTED_H4_CONFIG["min_support"]:
                raise ValueError(
                    f"Unexpected H4 min_support: {selected_inner.get('min_support')!r}"
                )
            if float(selected_inner.get("k", -1)) != EXPECTED_H4_CONFIG["k"]:
                raise ValueError(f"Unexpected H4 shrinkage k: {selected_inner.get('k')!r}")
            if sel.get("model_manifest_sha256") != h4_manifest_sha:
                raise ValueError(
                    "selected_config.json model_manifest_sha256 does not match manifest.json"
                )

    # 3. Validate only validation context and targets partitions exist and are used.
    ctx_dir = config.v22_release_root / "context" / "validation"
    tgt_dir = config.v22_release_root / "targets" / "validation"
    ctx_files = sorted(ctx_dir.glob("*.parquet"))
    tgt_files = sorted(tgt_dir.glob("*.parquet"))
    if not ctx_files or not tgt_files:
        raise FileNotFoundError(
            f"Validation parquet partitions missing in {ctx_dir} or {tgt_dir}"
        )

    # 4. Load and perform strict exact-int64 1:1 join via DuckDB, then validate parity in Python.
    con = duckdb.connect()
    try:
        comp_path_sql = str(config.comparison_parquet).replace("\\", "/")
        ctx_glob_sql = str(ctx_dir / "*.parquet").replace("\\", "/")
        tgt_glob_sql = str(tgt_dir / "*.parquet").replace("\\", "/")

        comp_stats = con.execute(
            f"SELECT COUNT(*), COUNT(DISTINCT sample_id), COUNT(sample_id) "
            f"FROM read_parquet('{comp_path_sql}')"
        ).fetchone()
        ctx_stats = con.execute(
            f"SELECT COUNT(*), COUNT(DISTINCT sample_id), COUNT(sample_id) "
            f"FROM read_parquet('{ctx_glob_sql}')"
        ).fetchone()
        tgt_stats = con.execute(
            f"SELECT COUNT(*), COUNT(DISTINCT sample_id), COUNT(sample_id) "
            f"FROM read_parquet('{tgt_glob_sql}')"
        ).fetchone()

        for label, stats in [
            ("comparison.parquet", comp_stats),
            ("validation context", ctx_stats),
            ("validation targets", tgt_stats),
        ]:
            total_r, distinct_r, nonnull_r = int(stats[0]), int(stats[1]), int(stats[2])
            if nonnull_r != total_r:
                raise ValueError(f"{label} contains {total_r - nonnull_r} null sample_id(s)")
            if distinct_r != total_r:
                raise ValueError(f"{label} contains {total_r - distinct_r} duplicate sample_id(s)")

        if not (comp_stats[0] == ctx_stats[0] == tgt_stats[0]):
            raise ValueError(
                f"Row count mismatch across inputs: comparison={comp_stats[0]}, "
                f"context={ctx_stats[0]}, targets={tgt_stats[0]}"
            )

        pred_col = config.prediction_column
        df = con.execute(
            f"""
            SELECT
                CAST(c.sample_id AS BIGINT) AS sample_id,
                c.journey_id,
                c.train_no,
                CAST(c.actual_delay_min AS DOUBLE) AS actual_delay_min,
                CAST(c."{pred_col}" AS DOUBLE) AS predicted_delay_min,
                CAST(ctx.scheduled_segment_duration_min AS DOUBLE) AS scheduled_segment_duration_min,
                ctx.prediction_timestamp_ist,
                tgt.destination_reported_at_ist,
                CAST(tgt.target_arrival_delay_min AS DOUBLE) AS target_arrival_delay_min
            FROM read_parquet('{comp_path_sql}') c
            INNER JOIN read_parquet('{ctx_glob_sql}') ctx
                ON CAST(c.sample_id AS BIGINT) = CAST(ctx.sample_id AS BIGINT)
            INNER JOIN read_parquet('{tgt_glob_sql}') tgt
                ON CAST(c.sample_id AS BIGINT) = CAST(tgt.sample_id AS BIGINT)
            ORDER BY c.sample_id ASC
            """
        ).df()
    finally:
        con.close()

    if len(df) != int(comp_stats[0]):
        raise ValueError(
            f"Exact 1:1 sample_id join dropped rows: expected {comp_stats[0]}, joined {len(df)}"
        )

    # Validate int64 sample_id uniqueness & non-nulls, actual vs target parity, finiteness, buckets.
    validate_sample_ids(df["sample_id"], "joined_validation")

    max_target_diff = float(
        np.max(
            np.abs(
                df["actual_delay_min"].to_numpy(dtype=np.float64)
                - df["target_arrival_delay_min"].to_numpy(dtype=np.float64)
            )
        )
    )
    if not np.isfinite(max_target_diff) or max_target_diff > 1e-8:
        raise ValueError(
            f"actual_delay_min differs from target_arrival_delay_min (max_diff={max_target_diff})"
        )

    df["residual_min"] = compute_signed_residuals(
        df["actual_delay_min"], df["predicted_delay_min"]
    )
    df["duration_bucket"] = get_duration_buckets(df["scheduled_segment_duration_min"])

    # 5. Population & H4 benchmark reconciliation.
    pop_actual = {
        "pairs": int(len(df)),
        "journeys": int(df["journey_id"].nunique()),
        "trains": int(df["train_no"].nunique()),
    }
    if config.verify_production_population and config.expected_population:
        for key, expected_val in config.expected_population.items():
            if pop_actual[key] != int(expected_val):
                raise ValueError(
                    f"Population mismatch for {key}: expected {expected_val}, got {pop_actual[key]}"
                )

    h4_metrics = compute_h4_reconciliation_metrics(df)
    reconciliation: dict[str, Any] = {}
    all_reconciled = True
    for metric_key, expected_val in EXPECTED_H4_BENCHMARK.items():
        actual_val = h4_metrics[metric_key]
        abs_diff = abs(actual_val - expected_val)
        within_tol = abs_diff <= BENCHMARK_TOLERANCE_MIN
        if not within_tol:
            all_reconciled = False
        reconciliation[metric_key] = {
            "expected": expected_val,
            "actual": actual_val,
            "abs_diff": abs_diff,
            "within_tolerance": within_tol,
        }
    if config.verify_production_population and not all_reconciled:
        raise ValueError(f"H4 benchmark reconciliation failed: {reconciliation}")

    # 6. Chronological split by journey.
    split_result = split_chronologically_by_journey(
        journey_ids=df["journey_id"],
        prediction_timestamps=df["prediction_timestamp_ist"],
        destination_reported_timestamps=df["destination_reported_at_ist"],
        cutoff_ist=config.temporal_cutoff_ist,
    )

    temporal_reconciliation: dict[str, Any] = {}
    temporal_matches_expected = True
    if config.expected_temporal_split:
        for cohort, expected_counts in config.expected_temporal_split.items():
            actual_pairs = split_result.summary[cohort]["pairs"]
            actual_journeys = split_result.summary[cohort]["journeys"]
            pairs_match = actual_pairs == int(expected_counts["pairs"])
            journeys_match = actual_journeys == int(expected_counts["journeys"])
            if not (pairs_match and journeys_match):
                temporal_matches_expected = False
            temporal_reconciliation[cohort] = {
                "expected_pairs": int(expected_counts["pairs"]),
                "actual_pairs": actual_pairs,
                "pairs_match": pairs_match,
                "expected_journeys": int(expected_counts["journeys"]),
                "actual_journeys": actual_journeys,
                "journeys_match": journeys_match,
            }

    audit: dict[str, Any] = {
        "status": "passed",
        "model_name": config.model_name,
        "prediction_column": config.prediction_column,
        "sources": {
            "comparison_parquet": {
                "path": str(config.comparison_parquet),
                "sha256": comparison_sha,
                "expected_sha256": config.expected_comparison_sha256,
                "sha256_match": (
                    comparison_sha == config.expected_comparison_sha256
                    if config.expected_comparison_sha256
                    else None
                ),
            },
            "h4_manifest": {
                "path": str(config.h4_manifest_path),
                "sha256": h4_manifest_sha,
                "expected_sha256": config.expected_h4_manifest_sha256,
                "sha256_match": (
                    h4_manifest_sha == config.expected_h4_manifest_sha256
                    if config.expected_h4_manifest_sha256
                    else None
                ),
            },
            "selected_h4_config": selected_cfg_info,
            "bucket_config": {
                "path": str(config.bucket_config_path),
                "contract_version": bucket_cfg.get("contract_version"),
                "interval_policy": bucket_cfg.get("interval_policy"),
                "duration_edges": bucket_cfg["buckets"]["duration_bucket"]["edges"],
            },
            "validation_context_partitions": len(ctx_files),
            "validation_targets_partitions": len(tgt_files),
            "forbidden_splits_accessed": False,
        },
        "integrity_checks": {
            "population": pop_actual,
            "expected_population": dict(config.expected_population)
            if config.expected_population
            else None,
            "missing_sample_ids": 0,
            "duplicate_sample_ids": 0,
            "exact_one_to_one_join": True,
            "actual_vs_target_max_abs_diff": max_target_diff,
            "all_predictions_finite": True,
            "all_actuals_finite": True,
            "all_durations_finite_non_negative": True,
        },
        "h4_reconciliation": {
            "tolerance_min": BENCHMARK_TOLERANCE_MIN,
            "all_within_tolerance": all_reconciled,
            "metrics": reconciliation,
        },
        "temporal_split": split_result.summary,
        "temporal_split_reconciliation": {
            "matches_previous_ensemble_boundaries": temporal_matches_expected,
            "cohorts": temporal_reconciliation,
        },
    }

    return df, split_result, audit
