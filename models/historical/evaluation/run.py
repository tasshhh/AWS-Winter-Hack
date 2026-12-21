"""Stage 3B validation evaluator, model comparator, and hyperparameter selector.

Usage (from repository root):
    python -m models.historical.evaluation.run \
        --model-dir models/historical/artifacts/v1 \
        --data-root models/historical/data

This module never accesses `test` or `boundary_quarantine`, never fits or
modifies model parameters, and writes outputs only under its output directory
(default: `models/historical/evaluation/outputs/`).
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import shutil
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Protocol, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from models.historical.evaluation.metrics import (
    CONTRACT_VERSION,
    DEFAULT_BOOTSTRAP_REPLICATES,
    DEFAULT_BOOTSTRAP_SEED,
    DEFAULT_K,
    DEFAULT_MIN_SUPPORT,
    DELAY_BUCKET_LABELS,
    DELAY_EDGES,
    DURATION_BUCKET_LABELS,
    DURATION_EDGES,
    EXPECTED_RELEASE,
    EXPECTED_VALIDATION_ROWS,
    FEATURE_COLUMNS,
    FIRST_ELIGIBLE_BINS,
    KEYS,
    L1_SUPPORT_BINS,
    LEVELS_SPECIFIC_TO_GENERAL,
    LOOKUP_REQUIRED_COLUMNS,
    PREDICTION_COLUMNS,
    TARGET_COLUMNS,
    ConfigSpec,
    PairedBootstrapResult,
    StreamingMetricAccumulator,
    SubgroupAccumulator,
    build_experiment_grid,
    classify_first_eligible_level,
    classify_l1_support_bin,
    compute_gain_metrics,
    compute_paired_journey_bootstrap,
    compute_signed_errors,
    rank_leaderboard,
    sha256_file,
)


IDENTITY_TOLERANCE = 1e-6
STAGE3A_PARITY_TOLERANCE = 1e-8
DEFAULT_OUTPUT_DIR = Path("models/historical/evaluation/outputs")
DEFAULT_STAGE3A_REPORT_CSV = Path("models/baseline/results/overall_metrics.csv")


class PredictorProtocol(Protocol):
    """Contract expected from `models.historical.inference.predictor.HistoricalPredictor`."""

    def lookup_batch(self, features: pd.DataFrame) -> pd.DataFrame: ...

    def predict_from_lookups(
        self,
        lookups: pd.DataFrame,
        *,
        variant: str,
        min_support: int,
        k: float,
    ) -> pd.DataFrame: ...


@dataclass(frozen=True)
class MatchedPartition:
    filename: str
    features_path: Path
    targets_path: Path


def _is_int64_dtype(dtype: Any) -> bool:
    return dtype == np.dtype("int64") or str(dtype) in ("int64", "Int64")


def _is_float64_dtype(dtype: Any) -> bool:
    return dtype == np.dtype("float64") or str(dtype) in ("float64", "Float64")


def _is_int8_dtype(dtype: Any) -> bool:
    return dtype == np.dtype("int8") or str(dtype) in ("int8", "Int8")


def _is_string_dtype(dtype: Any) -> bool:
    return (
        pd.api.types.is_string_dtype(dtype)
        or dtype == np.dtype("object")
        or str(dtype).startswith("string")
    )


def discover_validation_partitions(data_root: Path) -> list[MatchedPartition]:
    """Discover matched feature/target Parquet files under `<data_root>/validation/` ONLY.

    Never scans `train`, `test`, or `boundary_quarantine`.
    """
    val_root = Path(data_root) / "validation"
    feat_dir = val_root / "features"
    targ_dir = val_root / "targets"

    missing = [str(p) for p in (val_root, feat_dir, targ_dir) if not p.is_dir()]
    if missing:
        raise FileNotFoundError(
            "Missing required prepared validation directory(ies): " + ", ".join(missing)
        )

    feat_files = {p.name: p for p in sorted(feat_dir.glob("*.parquet"))}
    targ_files = {p.name: p for p in sorted(targ_dir.glob("*.parquet"))}

    if not feat_files and not targ_files:
        raise FileNotFoundError(
            f"No Parquet partitions found under {feat_dir} and {targ_dir}"
        )

    feat_only = sorted(set(feat_files) - set(targ_files))
    targ_only = sorted(set(targ_files) - set(feat_files))
    if feat_only or targ_only:
        raise ValueError(
            f"Mismatched validation partition filenames. "
            f"features_only={feat_only}, targets_only={targ_only}"
        )

    return [
        MatchedPartition(
            filename=name,
            features_path=feat_files[name],
            targets_path=targ_files[name],
        )
        for name in sorted(feat_files)
    ]


def validate_features_frame(df: pd.DataFrame, *, source: str) -> None:
    """Validate frozen 3B-v1 feature schema, finite numerics, and non-negative duration."""
    if tuple(df.columns) != FEATURE_COLUMNS:
        raise ValueError(
            f"Feature columns mismatch in {source}: expected {list(FEATURE_COLUMNS)}, "
            f"got {list(df.columns)}"
        )

    for col in ("sample_id", "journey_id", "trigger_id", "destination_event_id"):
        if df[col].isna().any():
            raise ValueError(f"Feature column '{col}' contains nulls in {source}")
        if not _is_int64_dtype(df[col].dtype):
            raise TypeError(
                f"Feature column '{col}' in {source} must be int64, got {df[col].dtype}"
            )

    for col in ("delay_bucket", "duration_bucket"):
        if df[col].isna().any():
            raise ValueError(f"Feature column '{col}' contains nulls in {source}")
        if not _is_int8_dtype(df[col].dtype):
            raise TypeError(
                f"Feature column '{col}' in {source} must be int8, got {df[col].dtype}"
            )

    for col in (
        "train_no",
        "train_type_normalized",
        "current_station_code",
        "destination_station_code",
        "current_zone",
        "destination_zone",
    ):
        if not _is_string_dtype(df[col].dtype):
            raise TypeError(
                f"Feature column '{col}' in {source} must be string, got {df[col].dtype}"
            )

    for col in ("current_delay_min", "scheduled_segment_duration_min"):
        if not _is_float64_dtype(df[col].dtype):
            raise TypeError(
                f"Feature column '{col}' in {source} must be float64, got {df[col].dtype}"
            )
        vals = df[col].to_numpy(dtype=np.float64, copy=False)
        if not np.isfinite(vals).all():
            raise ValueError(f"Non-finite values in '{col}' in {source}")

    dur = df["scheduled_segment_duration_min"].to_numpy(dtype=np.float64, copy=False)
    if (dur < 0.0).any():
        raise ValueError(f"Negative scheduled_segment_duration_min in {source}")

    if df["sample_id"].duplicated().any():
        raise ValueError(f"Duplicate sample_id values in feature partition {source}")


def validate_targets_frame(df: pd.DataFrame, *, source: str) -> None:
    """Validate frozen 3B-v1 target schema and finite outcomes."""
    if tuple(df.columns) != TARGET_COLUMNS:
        raise ValueError(
            f"Target columns mismatch in {source}: expected {list(TARGET_COLUMNS)}, "
            f"got {list(df.columns)}"
        )

    if df["sample_id"].isna().any():
        raise ValueError(f"Target column 'sample_id' contains nulls in {source}")
    if not _is_int64_dtype(df["sample_id"].dtype):
        raise TypeError(
            f"Target column 'sample_id' in {source} must be int64, got {df['sample_id'].dtype}"
        )
    if df["sample_id"].duplicated().any():
        raise ValueError(f"Duplicate sample_id values in target partition {source}")

    for col in ("target_arrival_delay_min", "target_delay_change_min"):
        if not _is_float64_dtype(df[col].dtype):
            raise TypeError(
                f"Target column '{col}' in {source} must be float64, got {df[col].dtype}"
            )
        vals = df[col].to_numpy(dtype=np.float64, copy=False)
        if not np.isfinite(vals).all():
            raise ValueError(f"Non-finite values in '{col}' in {source}")


def align_features_and_targets(
    features: pd.DataFrame,
    targets: pd.DataFrame,
    *,
    source: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate schemas, verify one-to-one sample_id equality, and align targets to features.

    Never assumes input row order. Returns `(features_copy, aligned_targets)` where
    `aligned_targets['sample_id']` matches `features_copy['sample_id']` row-for-row,
    and checks the target identity:
        target_arrival_delay_min - current_delay_min == target_delay_change_min.
    """
    validate_features_frame(features, source=f"{source}:features")
    validate_targets_frame(targets, source=f"{source}:targets")

    if len(features) != len(targets):
        raise ValueError(
            f"Row count mismatch in {source}: features={len(features)}, targets={len(targets)}"
        )

    feat_ids = features["sample_id"].to_numpy(dtype=np.int64, copy=False)
    targ_ids = targets["sample_id"].to_numpy(dtype=np.int64, copy=False)

    if len(feat_ids) == 0:
        return features.reset_index(drop=True), targets.reset_index(drop=True)

    features_clean = features.reset_index(drop=True)
    if np.array_equal(feat_ids, targ_ids):
        targets_aligned = targets.reset_index(drop=True)
    else:
        feat_sorted = np.sort(feat_ids)
        targ_sorted = np.sort(targ_ids)
        if not np.array_equal(feat_sorted, targ_sorted):
            missing_in_targ = np.setdiff1d(feat_sorted, targ_sorted, assume_unique=True)[:5].tolist()
            missing_in_feat = np.setdiff1d(targ_sorted, feat_sorted, assume_unique=True)[:5].tolist()
            raise ValueError(
                f"sample_id set mismatch in {source}: "
                f"missing_in_targets={missing_in_targ}, missing_in_features={missing_in_feat}"
            )
        targets_indexed = targets.set_index("sample_id")
        if not targets_indexed.index.is_unique:
            raise ValueError(f"Duplicate sample_id values in target partition {source}")
        targets_aligned = targets_indexed.loc[feat_ids].reset_index()

    # Check target identity: target_arrival_delay_min - current_delay_min == target_delay_change_min
    lhs = (
        targets_aligned["target_arrival_delay_min"].to_numpy(dtype=np.float64)
        - features_clean["current_delay_min"].to_numpy(dtype=np.float64)
    )
    rhs = targets_aligned["target_delay_change_min"].to_numpy(dtype=np.float64)
    max_diff = float(np.max(np.abs(lhs - rhs)))
    if not math.isfinite(max_diff) or max_diff > IDENTITY_TOLERANCE:
        raise ValueError(
            f"Target identity check failed in {source}: "
            f"max |(target_arrival_delay_min - current_delay_min) - target_delay_change_min| = {max_diff}"
        )

    return features_clean, targets_aligned


def validate_lookup_frame(
    lookups: pd.DataFrame, features: pd.DataFrame, *, source: str
) -> None:
    """Validate `model.lookup_batch(features)` return structure and ID alignment."""
    missing_cols = [c for c in LOOKUP_REQUIRED_COLUMNS if c not in lookups.columns]
    if missing_cols:
        raise ValueError(
            f"lookup_batch output missing required columns in {source}: {missing_cols}"
        )
    if len(lookups) != len(features):
        raise ValueError(
            f"lookup_batch row count mismatch in {source}: "
            f"lookups={len(lookups)}, features={len(features)}"
        )
    if lookups["sample_id"].duplicated().any():
        raise ValueError(f"Duplicate sample_id values in lookup_batch output for {source}")

    expected_ids = features["sample_id"].to_numpy(dtype=np.int64, copy=False)
    actual_ids = lookups["sample_id"].to_numpy(dtype=np.int64, copy=False)
    if not np.array_equal(expected_ids, actual_ids):
        if set(expected_ids.tolist()) != set(actual_ids.tolist()):
            raise ValueError(f"lookup_batch sample_id set mismatch in {source}")
        raise ValueError(
            f"lookup_batch did not preserve input row order for sample_id in {source}"
        )

    d_expected = features["current_delay_min"].to_numpy(dtype=np.float64, copy=False)
    d_actual = lookups["current_delay_min"].to_numpy(dtype=np.float64, copy=False)
    if not np.isfinite(d_actual).all() or np.max(np.abs(d_expected - d_actual)) > IDENTITY_TOLERANCE:
        raise ValueError(f"lookup_batch current_delay_min mismatch in {source}")


def validate_and_align_prediction(
    pred: pd.DataFrame,
    features: pd.DataFrame,
    cfg: ConfigSpec,
    *,
    source: str,
) -> pd.DataFrame:
    """Validate prediction contract, finite outputs, identity y_hat == d + change, and sample_id match."""
    missing_cols = [c for c in PREDICTION_COLUMNS if c not in pred.columns]
    if missing_cols:
        raise ValueError(
            f"Prediction output missing columns for {cfg.config_id} in {source}: {missing_cols}"
        )
    if len(pred) != len(features):
        raise ValueError(
            f"Prediction row count mismatch for {cfg.config_id} in {source}: "
            f"pred={len(pred)}, features={len(features)}"
        )
    if pred["sample_id"].isna().any():
        raise ValueError(f"Null sample_id in predictions for {cfg.config_id} in {source}")
    if pred["sample_id"].duplicated().any():
        raise ValueError(
            f"Duplicate sample_id in predictions for {cfg.config_id} in {source}"
        )

    feat_ids = features["sample_id"].to_numpy(dtype=np.int64, copy=False)
    pred_ids = pred["sample_id"].to_numpy(dtype=np.int64, copy=False)
    if not np.array_equal(feat_ids, pred_ids):
        if set(feat_ids.tolist()) != set(pred_ids.tolist()):
            raise ValueError(
                f"Prediction sample_id set mismatch for {cfg.config_id} in {source}"
            )
        # Re-index by sample_id safely when shuffled, after verifying one-to-one set match.
        pred_indexed = pred.set_index("sample_id")
        if not pred_indexed.index.is_unique:
            raise ValueError(
                f"Duplicate sample_id in predictions for {cfg.config_id} in {source}"
            )
        pred_aligned = pred_indexed.loc[feat_ids].reset_index()
    else:
        pred_aligned = pred.reset_index(drop=True)

    # Check echoed settings
    variants = pred_aligned["variant"].astype(str).unique().tolist()
    if variants != [cfg.variant]:
        raise ValueError(
            f"Prediction variant mismatch for {cfg.config_id} in {source}: got {variants}"
        )
    supports = pred_aligned["min_support"].astype(np.int64).unique().tolist()
    if supports != [int(cfg.min_support)]:
        raise ValueError(
            f"Prediction min_support mismatch for {cfg.config_id} in {source}: got {supports}"
        )
    ks = pred_aligned["k"].to_numpy(dtype=np.float64)
    if not np.isfinite(ks).all() or np.max(np.abs(ks - float(cfg.k))) > 1e-12:
        raise ValueError(f"Prediction k mismatch for {cfg.config_id} in {source}")

    pred_change = pred_aligned["predicted_change_min"].to_numpy(dtype=np.float64)
    pred_delay = pred_aligned["predicted_delay_min"].to_numpy(dtype=np.float64)
    if not (np.isfinite(pred_change).all() and np.isfinite(pred_delay).all()):
        raise ValueError(
            f"Non-finite prediction values for {cfg.config_id} in {source}"
        )

    cur_delay = features["current_delay_min"].to_numpy(dtype=np.float64, copy=False)
    max_id_err = float(np.max(np.abs(pred_delay - (cur_delay + pred_change))))
    if max_id_err > IDENTITY_TOLERANCE:
        raise ValueError(
            f"Prediction identity failed for {cfg.config_id} in {source}: "
            f"max |predicted_delay_min - (current_delay_min + predicted_change_min)| = {max_id_err}"
        )

    # Verify baseline_fallback contract consistency:
    # A supported zero correction remains a historical prediction (baseline_fallback=False).
    fb = pred_aligned["baseline_fallback"].to_numpy(dtype=bool)
    sel_level = pred_aligned["selected_level"].astype(str).to_numpy()
    if cfg.variant == "M0":
        if not fb.all() or not np.all(sel_level == "baseline"):
            raise ValueError(
                f"M0 predictions must set baseline_fallback=True and selected_level='baseline' in {source}"
            )
        if float(np.max(np.abs(pred_delay - cur_delay))) > IDENTITY_TOLERANCE:
            raise ValueError(
                f"M0 predicted_delay_min differs from signed current_delay_min in {source}"
            )
    else:
        if np.any(fb & (sel_level != "baseline")) or np.any((~fb) & (sel_level == "baseline")):
            raise ValueError(
                f"Inconsistent baseline_fallback vs selected_level for {cfg.config_id} in {source}"
            )

    return pred_aligned


def validate_model_manifest(model_dir: Path) -> tuple[dict[str, Any], str]:
    """Validate the model manifest.json and return `(manifest_dict, manifest_sha256)`."""
    manifest_path = Path(model_dir) / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing model manifest at {manifest_path}. "
            "Run training first to generate frozen L1-L5 artifacts."
        )

    manifest_sha = sha256_file(manifest_path)
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)

    if manifest.get("contract_version") != CONTRACT_VERSION:
        raise ValueError(
            f"Incompatible model contract_version: expected {CONTRACT_VERSION!r}, "
            f"got {manifest.get('contract_version')!r}"
        )
    if manifest.get("release") != EXPECTED_RELEASE:
        raise ValueError(
            f"Incompatible model release: expected {EXPECTED_RELEASE!r}, "
            f"got {manifest.get('release')!r}"
        )
    if manifest.get("split") != "train":
        raise ValueError(
            f"Model must be trained on 'train' split only, got {manifest.get('split')!r}"
        )

    manifest_delay_edges = [float(x) for x in manifest.get("delay_edges", [])]
    manifest_dur_edges = [float(x) for x in manifest.get("duration_edges", [])]
    if manifest_delay_edges != list(DELAY_EDGES):
        raise ValueError(
            f"Model delay_edges mismatch: expected {list(DELAY_EDGES)}, got {manifest_delay_edges}"
        )
    if manifest_dur_edges != list(DURATION_EDGES):
        raise ValueError(
            f"Model duration_edges mismatch: expected {list(DURATION_EDGES)}, got {manifest_dur_edges}"
        )

    manifest_keys = manifest.get("keys", {})
    for level, expected_cols in KEYS.items():
        if list(manifest_keys.get(level, [])) != list(expected_cols):
            raise ValueError(
                f"Model keys mismatch for {level}: expected {list(expected_cols)}, "
                f"got {manifest_keys.get(level)}"
            )

    files = manifest.get("files", {})
    for level in LEVELS_SPECIFIC_TO_GENERAL:
        if level not in files:
            raise ValueError(f"Manifest missing file entry for {level}")
        entry = files[level]
        rel_path = entry.get("path")
        expected_hash = entry.get("sha256")
        if not rel_path or not expected_hash:
            raise ValueError(f"Manifest entry for {level} missing path or sha256")
        artifact_path = (manifest_path.parent / rel_path).resolve()
        if not artifact_path.is_file():
            raise FileNotFoundError(
                f"Manifest references missing artifact file for {level}: {artifact_path}"
            )
        actual_hash = sha256_file(artifact_path)
        if actual_hash != expected_hash:
            raise ValueError(
                f"SHA-256 mismatch for {level} artifact ({artifact_path}): "
                f"manifest={expected_hash}, actual={actual_hash}"
            )

    return manifest, manifest_sha


def load_production_predictor(model_dir: Path) -> PredictorProtocol:
    """Import and instantiate HistoricalPredictor."""
    try:
        mod = importlib.import_module("models.historical.inference.predictor")
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "The inference module `models.historical.inference.predictor` is not available yet. "
            "Check the installation of models/historical/inference/predictor.py with HistoricalPredictor."
        ) from exc

    predictor_cls = getattr(mod, "HistoricalPredictor", None)
    if predictor_cls is None:
        raise ImportError(
            "models.historical.inference.predictor does not expose HistoricalPredictor"
        )
    predictor = predictor_cls(model_dir=str(model_dir))
    for method in ("lookup_batch", "predict_from_lookups"):
        if not callable(getattr(predictor, method, None)):
            raise TypeError(
                f"HistoricalPredictor is missing required method `{method}`"
            )
    return predictor


def check_stage3a_parity(
    *,
    m0_metrics: dict[str, Any],
    comparison_parquet_path: Path,
    stage3a_raw_predictions: Path | None = None,
    stage3a_overall_csv: Path | None = DEFAULT_STAGE3A_REPORT_CSV,
) -> dict[str, Any]:
    """Compare independently derived M0 against Stage 3A raw predictions (if present) or summary CSV."""
    report: dict[str, Any] = {
        "raw_file_checked": False,
        "raw_file_path": str(stage3a_raw_predictions) if stage3a_raw_predictions else None,
        "raw_parity_status": "not_available",
        "raw_max_abs_diff": None,
        "raw_id_match": None,
        "summary_csv_checked": False,
        "summary_csv_path": str(stage3a_overall_csv) if stage3a_overall_csv else None,
        "summary_parity_status": "unverified",
        "summary_comparisons": {},
        "notes": [],
    }

    if stage3a_raw_predictions is not None:
        raw_path = Path(stage3a_raw_predictions)
        if not raw_path.exists():
            report["raw_parity_status"] = "missing_path"
            report["notes"].append(f"Specified Stage 3A raw predictions path not found: {raw_path}")
        else:
            report["raw_file_checked"] = True
            raw_df = (
                pd.read_parquet(raw_path)
                if raw_path.suffix.lower() == ".parquet"
                else pd.read_csv(raw_path)
            )
            pred_col = None
            for candidate in ("predicted_delay_min", "m0_predicted_delay_min", "pred_delay_min", "y_hat"):
                if candidate in raw_df.columns:
                    pred_col = candidate
                    break
            if "sample_id" not in raw_df.columns or pred_col is None:
                report["raw_parity_status"] = "incompatible_schema"
                report["notes"].append(
                    f"Stage 3A raw file {raw_path} missing sample_id or prediction column; columns={list(raw_df.columns)}"
                )
            else:
                comp = pd.read_parquet(
                    comparison_parquet_path, columns=["sample_id", "M0_predicted_delay_min"]
                )
                comp_ids = set(comp["sample_id"].astype(np.int64).tolist())
                raw_ids = set(raw_df["sample_id"].astype(np.int64).tolist())
                id_match = (
                    len(raw_df) == len(comp)
                    and not raw_df["sample_id"].duplicated().any()
                    and comp_ids == raw_ids
                )
                report["raw_id_match"] = bool(id_match)
                if not id_match:
                    report["raw_parity_status"] = "id_mismatch"
                    report["notes"].append(
                        f"Stage 3A raw sample_id mismatch: comp_rows={len(comp)}, raw_rows={len(raw_df)}, "
                        f"only_in_eval={len(comp_ids - raw_ids)}, only_in_stage3a={len(raw_ids - comp_ids)}"
                    )
                else:
                    merged = comp.merge(
                        raw_df[["sample_id", pred_col]], on="sample_id", how="inner", validate="one_to_one"
                    )
                    diffs = np.abs(
                        merged["M0_predicted_delay_min"].to_numpy(dtype=np.float64)
                        - merged[pred_col].to_numpy(dtype=np.float64)
                    )
                    max_diff = float(np.max(diffs)) if diffs.size > 0 else 0.0
                    report["raw_max_abs_diff"] = max_diff
                    if math.isfinite(max_diff) and max_diff <= STAGE3A_PARITY_TOLERANCE:
                        report["raw_parity_status"] = "exact_match"
                    else:
                        report["raw_parity_status"] = "value_mismatch"
                        report["notes"].append(
                            f"Max absolute difference vs Stage 3A raw predictions is {max_diff} "
                            f"(tolerance {STAGE3A_PARITY_TOLERANCE}). Check clipping, filtering, or precision."
                        )
    else:
        report["notes"].append(
            "No Stage 3A per-sample raw prediction file exists in models/baseline/ "
            "(Stage 3A stores aggregated CSV reports only)."
        )

    if stage3a_overall_csv is not None and Path(stage3a_overall_csv).is_file():
        csv_path = Path(stage3a_overall_csv)
        report["summary_csv_checked"] = True
        report["summary_csv_path"] = str(csv_path)
        s3a = pd.read_csv(csv_path)
        val_rows = s3a.loc[s3a["split"] == "validation"]
        if len(val_rows) == 1:
            row = val_rows.iloc[0]
            # Stage 3A and Stage 3B share the same signed error convention: actual - predicted.
            s3a_n = int(row["n_samples"])
            s3a_j = int(row["n_journeys"])
            s3a_mae = float(row["mae_min"])
            s3a_rmse = float(row["rmse_min"])
            s3a_bias = float(row["bias_min"])
            s3a_p50 = float(row["median_ae_min"])
            s3a_p90 = float(row["p90_ae_min"])
            s3a_p95 = float(row["p95_ae_min"])
            s3a_w5 = float(row["acc_within_5m_pct"]) / 100.0
            s3a_w10 = float(row["acc_within_10m_pct"]) / 100.0
            s3a_w15 = float(row["acc_within_15m_pct"]) / 100.0

            comparisons = {
                "n_samples": {"eval_m0": int(m0_metrics["n_samples"]), "stage3a": s3a_n},
                "n_journeys": {"eval_m0": int(m0_metrics["n_journeys"]), "stage3a": s3a_j},
                "mae_min": {
                    "eval_m0": float(m0_metrics["mae_min"]),
                    "stage3a": s3a_mae,
                    "abs_diff": abs(float(m0_metrics["mae_min"]) - s3a_mae),
                },
                "rmse_min": {
                    "eval_m0": float(m0_metrics["rmse_min"]),
                    "stage3a": s3a_rmse,
                    "abs_diff": abs(float(m0_metrics["rmse_min"]) - s3a_rmse),
                },
                "bias_min": {
                    "eval_m0": float(m0_metrics["bias_min"]),
                    "stage3a": s3a_bias,
                    "abs_diff": abs(float(m0_metrics["bias_min"]) - s3a_bias),
                },
                "median_ae_min": {
                    "eval_m0": float(m0_metrics["median_ae_min"]),
                    "stage3a": s3a_p50,
                    "abs_diff": abs(float(m0_metrics["median_ae_min"]) - s3a_p50),
                },
                "p90_ae_min": {
                    "eval_m0": float(m0_metrics["p90_ae_min"]),
                    "stage3a": s3a_p90,
                    "abs_diff": abs(float(m0_metrics["p90_ae_min"]) - s3a_p90),
                },
                "p95_ae_min": {
                    "eval_m0": float(m0_metrics["p95_ae_min"]),
                    "stage3a": s3a_p95,
                    "abs_diff": abs(float(m0_metrics["p95_ae_min"]) - s3a_p95),
                },
                "within_5_min": {
                    "eval_m0": float(m0_metrics["within_5_min"]),
                    "stage3a": s3a_w5,
                    "abs_diff": abs(float(m0_metrics["within_5_min"]) - s3a_w5),
                },
                "within_10_min": {
                    "eval_m0": float(m0_metrics["within_10_min"]),
                    "stage3a": s3a_w10,
                    "abs_diff": abs(float(m0_metrics["within_10_min"]) - s3a_w10),
                },
                "within_15_min": {
                    "eval_m0": float(m0_metrics["within_15_min"]),
                    "stage3a": s3a_w15,
                    "abs_diff": abs(float(m0_metrics["within_15_min"]) - s3a_w15),
                },
            }
            report["summary_comparisons"] = comparisons
            counts_match = (
                int(m0_metrics["n_samples"]) == s3a_n
                and int(m0_metrics["n_journeys"]) == s3a_j
            )
            max_metric_diff = max(
                float(v["abs_diff"]) for v in comparisons.values() if "abs_diff" in v
            )
            if counts_match and math.isfinite(max_metric_diff) and max_metric_diff <= STAGE3A_PARITY_TOLERANCE:
                report["summary_parity_status"] = "exact_match"
            else:
                report["summary_parity_status"] = "mismatch"
            report["notes"].append(
                "Direct sign parity: both Stage 3A and Stage 3B define signed error as "
                "actual_delay_min - predicted_delay_min (positive bias = arrived later than predicted)."
            )
        else:
            report["summary_parity_status"] = "unverified"
            report["notes"].append(
                f"Stage 3A summary CSV {csv_path} did not contain a unique validation split row."
            )
    else:
        report["summary_parity_status"] = "unverified"
        report["notes"].append(
            "Stage 3A overall_metrics.csv is unavailable; summary parity is unverified."
        )

    return report


def _require_valid_int64_column(
    series: pd.Series,
    *,
    column_name: str,
    allow_negative: bool = False,
    source: str,
) -> np.ndarray:
    """Strictly validate an integer column before int64 conversion without coercion to zero.

    Rejects nulls, booleans, strings/non-numeric objects, non-finite floats, fractional
    floats, int64 overflow, and (when allow_negative=False) negative values.
    """
    if len(series) == 0:
        return np.empty(0, dtype=np.int64)

    dtype = series.dtype
    if pd.api.types.is_bool_dtype(dtype):
        raise ValueError(f"{source}: column '{column_name}' must be integer, got boolean dtype")

    if series.isna().any():
        n_null = int(series.isna().sum())
        raise ValueError(f"{source}: column '{column_name}' contains {n_null} null value(s)")

    if pd.api.types.is_integer_dtype(dtype):
        if pd.api.types.is_unsigned_integer_dtype(dtype):
            u_arr = series.to_numpy(copy=False)
            if int(np.max(u_arr)) > (2**63 - 1):
                raise ValueError(f"{source}: column '{column_name}' overflows int64")
            arr = u_arr.astype(np.int64, copy=False)
        else:
            arr = series.to_numpy(dtype=np.int64, copy=False)
    elif pd.api.types.is_float_dtype(dtype):
        f_arr = series.to_numpy(dtype=np.float64, copy=False)
        if not np.isfinite(f_arr).all():
            raise ValueError(f"{source}: column '{column_name}' contains non-finite values")
        if not np.array_equal(f_arr, np.trunc(f_arr)):
            raise ValueError(f"{source}: column '{column_name}' contains fractional values")
        if np.any((f_arr < float(-(2**63))) | (f_arr >= float(2**63))):
            raise ValueError(f"{source}: column '{column_name}' overflows int64")
        arr = f_arr.astype(np.int64)
    else:
        values = series.tolist()
        out = np.empty(len(values), dtype=np.int64)
        for idx, item in enumerate(values):
            if isinstance(item, (bool, np.bool_)):
                raise ValueError(
                    f"{source}: column '{column_name}' contains boolean value at row {idx}"
                )
            if isinstance(item, (int, np.integer)):
                iv = int(item)
            elif isinstance(item, (float, np.floating)):
                fv = float(item)
                if not math.isfinite(fv) or not fv.is_integer():
                    raise ValueError(
                        f"{source}: column '{column_name}' contains non-integer float {item!r} at row {idx}"
                    )
                iv = int(fv)
            else:
                raise ValueError(
                    f"{source}: column '{column_name}' contains invalid non-integer value "
                    f"{item!r} ({type(item).__name__}) at row {idx}"
                )
            if iv < -(2**63) or iv > (2**63 - 1):
                raise ValueError(f"{source}: column '{column_name}' value {iv} overflows int64")
            out[idx] = iv
        arr = out

    if not allow_negative and bool(np.any(arr < 0)):
        min_val = int(np.min(arr))
        raise ValueError(
            f"{source}: column '{column_name}' contains negative count(s) (min={min_val})"
        )
    return arr


def cross_check_validation_support(
    support_path: Path,
    lookup_support_records: pd.DataFrame,
    *,
    strict: bool = True,
) -> dict[str, Any]:
    """Verify validation_support.parquet against model lookup journey counts.

    When `strict=True` (production default), raises FileNotFoundError or ValueError
    on any missing file, schema/column absence, invalid/null/negative/fractional count,
    missing/extra/duplicate sample_id, or any count mismatch across L1..L5.
    Never coerces invalid values to zero. Genuine zero support is valid.
    """
    support_path = Path(support_path)
    result: dict[str, Any] = {
        "checked": False,
        "required": bool(strict),
        "path": str(support_path),
        "status": "not_found",
        "row_count_support_file": 0,
        "row_count_eval": int(len(lookup_support_records)),
        "id_exact_match": None,
        "levels_compared": [],
        "level_mismatches": {},
        "notes": [],
    }

    if not support_path.is_file():
        msg = (
            f"Required validation support file not found at {support_path}. "
            "Run support diagnostics or supply --validation-support."
        )
        result["notes"].append(msg)
        if strict:
            raise FileNotFoundError(msg)
        return result

    result["checked"] = True
    sup = pd.read_parquet(support_path)
    result["row_count_support_file"] = int(len(sup))
    source_label = str(support_path)

    if "sample_id" not in sup.columns:
        msg = f"{source_label}: missing required 'sample_id' column"
        result["status"] = "incompatible_schema"
        result["notes"].append(msg)
        if strict:
            raise ValueError(msg)
        return result

    try:
        sup_ids_raw = _require_valid_int64_column(
            sup["sample_id"], column_name="sample_id", allow_negative=True, source=source_label
        )
    except ValueError as exc:
        result["status"] = "invalid_ids"
        result["notes"].append(str(exc))
        if strict:
            raise
        return result

    sup_ids_sorted = np.sort(sup_ids_raw)
    if sup_ids_sorted.size > 1 and bool(np.any(sup_ids_sorted[1:] == sup_ids_sorted[:-1])):
        msg = f"{source_label}: contains duplicate sample_id values"
        result["status"] = "duplicate_ids"
        result["notes"].append(msg)
        if strict:
            raise ValueError(msg)
        return result

    eval_ids_raw = _require_valid_int64_column(
        lookup_support_records["sample_id"],
        column_name="sample_id",
        allow_negative=True,
        source="lookup_support_records",
    )
    eval_ids_sorted = np.sort(eval_ids_raw)
    if eval_ids_sorted.size > 1 and bool(np.any(eval_ids_sorted[1:] == eval_ids_sorted[:-1])):
        raise ValueError("lookup_support_records: contains duplicate sample_id values")

    id_match = len(eval_ids_sorted) == len(sup_ids_sorted) and bool(
        np.array_equal(eval_ids_sorted, sup_ids_sorted)
    )
    result["id_exact_match"] = bool(id_match)
    if not id_match:
        only_in_eval = int(np.setdiff1d(eval_ids_sorted, sup_ids_sorted, assume_unique=True).size)
        only_in_sup = int(np.setdiff1d(sup_ids_sorted, eval_ids_sorted, assume_unique=True).size)
        msg = (
            f"{source_label}: sample_id mismatch against validation split "
            f"(eval_rows={len(eval_ids_sorted)}, support_rows={len(sup_ids_sorted)}, "
            f"only_in_eval={only_in_eval}, only_in_support={only_in_sup})"
        )
        result["status"] = "id_mismatch"
        result["notes"].append(msg)
        if strict:
            raise ValueError(msg)
        return result

    required_cols = [f"{lvl}_journey_count" for lvl in LEVELS_SPECIFIC_TO_GENERAL]
    missing_cols = [c for c in required_cols if c not in sup.columns]
    if missing_cols:
        msg = (
            f"{source_label}: missing required level journey_count column(s): {missing_cols}; "
            f"present columns={list(sup.columns)}"
        )
        result["status"] = "missing_level_columns"
        result["notes"].append(msg)
        if strict:
            raise ValueError(msg)
        return result

    # Validate all five level columns in both support and lookup frames before aligning/comparing.
    sup_counts_by_level: dict[str, np.ndarray] = {}
    eval_counts_by_level: dict[str, np.ndarray] = {}
    try:
        for level in LEVELS_SPECIFIC_TO_GENERAL:
            col = f"{level}_journey_count"
            sup_counts_by_level[level] = _require_valid_int64_column(
                sup[col], column_name=col, allow_negative=False, source=source_label
            )
            eval_counts_by_level[level] = _require_valid_int64_column(
                lookup_support_records[col],
                column_name=col,
                allow_negative=False,
                source="lookup_support_records",
            )
    except ValueError as exc:
        result["status"] = "invalid_counts"
        result["notes"].append(str(exc))
        if strict:
            raise
        return result

    # Align both tables identically by sorted sample_id (handles shuffled IDs with zero Python overhead).
    eval_order = np.argsort(eval_ids_raw, kind="mergesort")
    sup_order = np.argsort(sup_ids_raw, kind="mergesort")
    if not np.array_equal(eval_ids_raw[eval_order], sup_ids_raw[sup_order]):
        raise RuntimeError("Internal alignment mismatch while verifying validation support")

    total_mismatches = 0
    for level in LEVELS_SPECIFIC_TO_GENERAL:
        col = f"{level}_journey_count"
        lhs = eval_counts_by_level[level][eval_order]
        rhs = sup_counts_by_level[level][sup_order]
        n_diff = int(np.count_nonzero(lhs != rhs))
        max_diff = int(np.max(np.abs(lhs - rhs))) if lhs.size > 0 else 0
        total_mismatches += n_diff
        result["levels_compared"].append(level)
        result["level_mismatches"][level] = {
            "compared_column": col,
            "mismatched_rows": n_diff,
            "max_abs_diff": max_diff,
        }

    if len(result["levels_compared"]) != len(LEVELS_SPECIFIC_TO_GENERAL):
        msg = (
            f"{source_label}: expected all {len(LEVELS_SPECIFIC_TO_GENERAL)} levels compared, "
            f"got {result['levels_compared']}"
        )
        result["status"] = "incomplete_comparison"
        result["notes"].append(msg)
        if strict:
            raise ValueError(msg)
        return result

    if total_mismatches > 0:
        bad_levels = {
            lvl: info["mismatched_rows"]
            for lvl, info in result["level_mismatches"].items()
            if info["mismatched_rows"] > 0
        }
        msg = (
            f"{source_label}: support count mismatch against model lookups across "
            f"{total_mismatches} level-row(s): {bad_levels}"
        )
        result["status"] = "mismatches_found"
        result["notes"].append(msg)
        if strict:
            raise ValueError(msg)
        return result

    result["status"] = "exact_match"
    return result


def _summarize_worst_regressions(
    subgroup_df: pd.DataFrame,
    *,
    selected_config_id: str,
    top_n: int = 8,
) -> list[dict[str, Any]]:
    """Return worst subgroup regressions (most negative gain_vs_m0_min) for selected config."""
    sub = subgroup_df.loc[
        (subgroup_df["config_id"] == selected_config_id)
        & (subgroup_df["n_samples"] > 0)
        & (subgroup_df["gain_vs_m0_min"].notna())
    ].copy()
    if sub.empty:
        return []
    regressions = sub.loc[sub["gain_vs_m0_min"] < 0.0].sort_values(
        by=["gain_vs_m0_min", "n_samples"], ascending=[True, False]
    )
    if regressions.empty:
        return []
    out: list[dict[str, Any]] = []
    for _, row in regressions.head(top_n).iterrows():
        out.append(
            {
                "dimension": str(row["dimension"]),
                "bin": str(row["bin"]),
                "n_samples": int(row["n_samples"]),
                "n_journeys": int(row["n_journeys"]),
                "mae_min": float(row["mae_min"]),
                "m0_mae_min": float(row["m0_mae_min"]),
                "gain_vs_m0_min": float(row["gain_vs_m0_min"]),
                "bias_min": float(row["bias_min"]),
            }
        )
    return out


def _fmt_num(val: float | int | None, digits: int = 3) -> str:
    if val is None:
        return "N/A"
    if isinstance(val, (int, np.integer)):
        return f"{int(val):,}"
    f = float(val)
    if not math.isfinite(f):
        return "undefined"
    return f"{f:.{digits}f}"


def _fmt_pct(val: float | None, digits: int = 2) -> str:
    if val is None or not math.isfinite(float(val)):
        return "undefined"
    return f"{float(val) * 100.0:.{digits}f}%"


def _fmt_gain_pct(val: float | None, digits: int = 2) -> str:
    if val is None or not math.isfinite(float(val)):
        return "undefined"
    return f"{float(val):+.{digits}f}%"


def _render_markdown_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def build_validation_report(
    *,
    leaderboard_df: pd.DataFrame,
    subgroup_df: pd.DataFrame,
    selected_row: Mapping[str, Any],
    best_historical_row: Mapping[str, Any],
    bootstrap_result: PairedBootstrapResult,
    worst_regressions: Sequence[Mapping[str, Any]],
    parity_report: Mapping[str, Any],
    support_check: Mapping[str, Any],
    run_manifest: Mapping[str, Any],
    fixture_mode: bool,
) -> str:
    """Render `validation_report.md` with required sections and disclaimers."""
    m0_row = leaderboard_df.loc[leaderboard_df["variant"] == "M0"].iloc[0]
    default_rows = leaderboard_df.loc[leaderboard_df["is_default"] == True].copy()  # noqa: E712
    default_order = {"M0": 0, "H1": 1, "H2": 2, "H3": 3, "H4": 4}
    default_rows["_ord"] = default_rows["variant"].map(default_order)
    default_rows = default_rows.sort_values("_ord").drop(columns=["_ord"])

    # Best config per variant
    best_per_variant = (
        leaderboard_df.sort_values("rank")
        .groupby("variant", as_index=False, sort=False)
        .first()
    )
    best_per_variant["_ord"] = best_per_variant["variant"].map(default_order)
    best_per_variant = best_per_variant.sort_values("_ord").drop(columns=["_ord"])

    banner = (
        "**RUN MODE: SYNTHETIC FIXTURE RUN (NOT V2.2 RELEASE DATA)**\n"
        if fixture_mode
        else "**RUN MODE: V2.2 VALIDATION SPLIT (EXPLORATORY VALIDATION SELECTION — TEST EXCLUDED FROM THIS RUN)**\n"
    )

    lines: list[str] = [
        "# Fog Mode • Stage 3B Historical Correction Validation Report",
        "",
        banner,
        f"- **Contract version:** `{run_manifest['contract_version']}`",
        f"- **Release:** `{run_manifest['release']}`",
        f"- **Model manifest SHA-256:** `{run_manifest['model_manifest_sha256']}`",
        f"- **Validation rows / journeys:** `{int(m0_row['n_samples']):,}` / `{int(m0_row['n_journeys']):,}`",
        f"- **Configurations evaluated:** `{len(leaderboard_df)}` (frozen 33-config grid)",
        f"- **Error sign convention:** `e = target_arrival_delay_min - predicted_delay_min` (positive bias = arrived later than predicted; negative bias = arrived earlier than predicted)",
        "",
        "---",
        "",
        "## 1. Default Comparison (M0 and H1–H4 at `min_support=3`, `k=10`)",
        "",
    ]

    default_table_rows = [
        [
            str(r["variant"]),
            str(int(r["rank"])),
            _fmt_num(r["mae_min"], 4),
            _fmt_num(r["gain_vs_m0_min"], 4),
            _fmt_gain_pct(r["gain_vs_m0_pct"], 2),
            _fmt_num(r["bias_min"], 4),
            _fmt_num(r["rmse_min"], 4),
            _fmt_num(r["median_ae_min"], 2),
            _fmt_num(r["p90_ae_min"], 2),
            _fmt_num(r["p95_ae_min"], 2),
            _fmt_pct(r["within_5_min"], 2),
            _fmt_pct(r["within_10_min"], 2),
            _fmt_pct(r["within_15_min"], 2),
            _fmt_num(r["journey_mae_min"], 4),
            _fmt_pct(r["fallback_rate"], 2),
        ]
        for _, r in default_rows.iterrows()
    ]
    lines.append(
        _render_markdown_table(
            [
                "Variant",
                "Rank",
                "MAE (m)",
                "Gain (m)",
                "Gain %",
                "Bias (m)",
                "RMSE (m)",
                "Med AE",
                "p90 AE",
                "p95 AE",
                "<=5m",
                "<=10m",
                "<=15m",
                "Journey MAE",
                "Fallback",
            ],
            default_table_rows,
        )
    )
    lines.extend(
        [
            "",
            "---",
            "",
            "## 2. Tuned Comparison (Best Configuration per Variant & Overall Winner)",
            "",
            "*All validation-selected results are exploratory estimates on validation only; do not extrapolate as test performance.*",
            "",
        ]
    )

    tuned_rows = [
        [
            str(r["variant"]),
            str(r["config_id"]),
            str(int(r["min_support"])),
            _fmt_num(r["k"], 1),
            str(int(r["rank"])),
            _fmt_num(r["mae_min"], 4),
            _fmt_num(r["gain_vs_m0_min"], 4),
            _fmt_gain_pct(r["gain_vs_m0_pct"], 2),
            _fmt_num(r["bias_min"], 4),
            _fmt_num(r["p90_ae_min"], 2),
            _fmt_num(r["journey_mae_min"], 4),
            _fmt_pct(r["fallback_rate"], 2),
        ]
        for _, r in best_per_variant.iterrows()
    ]
    lines.append(
        _render_markdown_table(
            [
                "Variant",
                "Best Config",
                "min_support",
                "k",
                "Overall Rank",
                "MAE (m)",
                "Gain (m)",
                "Gain %",
                "Bias (m)",
                "p90 AE",
                "Journey MAE",
                "Fallback",
            ],
            tuned_rows,
        )
    )

    winner_is_m0 = str(selected_row["variant"]) == "M0"
    lines.extend(
        [
            "",
            f"**Overall validation winner:** `{selected_row['config_id']}` "
            f"(variant=`{selected_row['variant']}`, `min_support={int(selected_row['min_support'])}`, "
            f"`k={_fmt_num(selected_row['k'], 1)}`, MAE=`{_fmt_num(selected_row['mae_min'], 4)}` min, "
            f"gain vs M0=`{_fmt_num(selected_row['gain_vs_m0_min'], 4)}` min / `{_fmt_gain_pct(selected_row['gain_vs_m0_pct'], 2)}`).",
            "",
            "---",
            "",
            "## 3. Research Questions & Diagnostic Breakdowns",
            "",
        ]
    )

    def _slice_table(config_id: str, dimension: str) -> str:
        sub = subgroup_df.loc[
            (subgroup_df["config_id"] == config_id)
            & (subgroup_df["dimension"] == dimension)
        ]
        if sub.empty:
            return "_No rows available._"
        trows = [
            [
                str(r["bin"]),
                _fmt_num(int(r["n_samples"])),
                _fmt_num(int(r["n_journeys"])),
                _fmt_num(r["mae_min"], 3),
                _fmt_num(r["m0_mae_min"], 3),
                _fmt_num(r["gain_vs_m0_min"], 3),
                _fmt_num(r["bias_min"], 3),
                _fmt_num(r["p90_ae_min"], 2),
                _fmt_pct(r["fallback_rate"], 2),
            ]
            for _, r in sub.iterrows()
        ]
        return _render_markdown_table(
            ["Bin", "Rows", "Journeys", "MAE", "M0 MAE", "Gain", "Bias", "p90 AE", "Fallback"],
            trows,
        )

    sel_cid = str(selected_row["config_id"])
    lines.extend(
        [
            f"### 3.1 By Delay Bucket (`{sel_cid}`)",
            "",
            _slice_table(sel_cid, "delay_bucket"),
            "",
            f"### 3.2 By Scheduled Duration Bucket (`{sel_cid}`)",
            "",
            _slice_table(sel_cid, "duration_bucket"),
            "",
            f"### 3.3 By L1 Journey Support Bin (`{sel_cid}`)",
            "",
            _slice_table(sel_cid, "l1_support_bin"),
            "",
            "### 3.4 Mutually Exclusive First Eligible Level at `min_support=3` (H3 vs H4 on identical subsets)",
            "",
        ]
    )

    h3_def = subgroup_df.loc[
        (subgroup_df["config_id"] == "H3_s3_k10")
        & (subgroup_df["dimension"] == "first_eligible_level_s3")
    ].set_index("bin")
    h4_def = subgroup_df.loc[
        (subgroup_df["config_id"] == "H4_s3_k10")
        & (subgroup_df["dimension"] == "first_eligible_level_s3")
    ].set_index("bin")
    h3_vs_h4_rows = []
    for lvl in FIRST_ELIGIBLE_BINS:
        if lvl not in h3_def.index or lvl not in h4_def.index:
            continue
        r3 = h3_def.loc[lvl]
        r4 = h4_def.loc[lvl]
        h4_minus_h3 = (
            float(r3["mae_min"]) - float(r4["mae_min"])
            if math.isfinite(float(r3["mae_min"])) and math.isfinite(float(r4["mae_min"]))
            else math.nan
        )
        h3_vs_h4_rows.append(
            [
                lvl,
                _fmt_num(int(r3["n_samples"])),
                _fmt_num(int(r3["n_journeys"])),
                _fmt_num(r3["m0_mae_min"], 3),
                _fmt_num(r3["mae_min"], 3),
                _fmt_num(r4["mae_min"], 3),
                _fmt_num(h4_minus_h3, 3),
            ]
        )
    lines.append(
        _render_markdown_table(
            [
                "First Eligible (s=3)",
                "Rows",
                "Journeys",
                "M0 MAE",
                "H3 (s=3) MAE",
                "H4 (s=3,k=10) MAE",
                "H4 Gain over H3",
            ],
            h3_vs_h4_rows,
        )
    )

    lines.extend(
        [
            "",
            f"### 3.5 By Train Type (`{sel_cid}`)",
            "",
            _slice_table(sel_cid, "train_type_normalized"),
            "",
            f"### 3.6 Reference Service `12004` (`{sel_cid}`)",
            "",
            _slice_table(sel_cid, "train_12004"),
            "",
            "---",
            "",
            "## 4. Paired Journey-Clustered 95% Validation Bootstrap Interval",
            "",
            f"- **Compared candidate:** `{best_historical_row['config_id']}` vs `M0`",
            f"- **Point MAE gain (`MAE(M0) - MAE(candidate)`):** `{_fmt_num(bootstrap_result.point_gain_min, 4)}` min",
            f"- **95% percentile CI (2.5%, 97.5%):** `[{_fmt_num(bootstrap_result.ci_low_min, 4)}, {_fmt_num(bootstrap_result.ci_high_min, 4)}]` min",
            f"- **Resampling design:** `{bootstrap_result.n_replicates:,}` replicates, seed `{bootstrap_result.seed}`, "
            f"resampling `{bootstrap_result.n_journeys:,}` whole journeys (`{bootstrap_result.n_samples:,}` rows).",
            "- **Caveat:** Accounts for within-journey correlation only. Because the candidate was selected on this same validation split, the interval is exploratory and can be optimistic.",
            "",
            "---",
            "",
            "## 5. Worst Subgroup Regressions",
            "",
        ]
    )

    if worst_regressions:
        reg_rows = [
            [
                str(r["dimension"]),
                str(r["bin"]),
                _fmt_num(int(r["n_samples"])),
                _fmt_num(int(r["n_journeys"])),
                _fmt_num(r["m0_mae_min"], 3),
                _fmt_num(r["mae_min"], 3),
                _fmt_num(r["gain_vs_m0_min"], 3),
                _fmt_num(r["bias_min"], 3),
            ]
            for r in worst_regressions
        ]
        lines.append(
            _render_markdown_table(
                ["Dimension", "Bin", "Rows", "Journeys", "M0 MAE", "Selected MAE", "Gain (m)", "Bias (m)"],
                reg_rows,
            )
        )
    else:
        lines.append(
            f"No subgroup regressions (`gain_vs_m0_min < 0`) observed across the evaluated aggregate slices for `{sel_cid}`."
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 6. Baseline Parity & Support Cross-Check",
            "",
            f"- **Stage 3A raw prediction parity status:** `{parity_report.get('raw_parity_status')}`",
            f"- **Stage 3A summary CSV parity status:** `{parity_report.get('summary_parity_status')}` "
            f"(checked=`{parity_report.get('summary_csv_checked')}`)",
        ]
    )
    for note in parity_report.get("notes", []):
        lines.append(f"  - {note}")
    if parity_report.get("summary_comparisons"):
        comp_rows = []
        for metric_name, vals in parity_report["summary_comparisons"].items():
            if "abs_diff" in vals:
                comp_rows.append(
                    [
                        metric_name,
                        _fmt_num(vals["eval_m0"], 6),
                        _fmt_num(vals["stage3a"], 6),
                        _fmt_num(vals["abs_diff"], 8),
                    ]
                )
            else:
                comp_rows.append(
                    [metric_name, _fmt_num(vals["eval_m0"]), _fmt_num(vals["stage3a"]), "—"]
                )
        lines.extend(["", _render_markdown_table(["Metric", "Eval M0", "Stage 3A (val)", "Abs Diff"], comp_rows)])

    levels_compared = support_check.get("levels_compared", [])
    lines.extend(
        [
            "",
            f"- **`validation_support.parquet` cross-check:** `{support_check.get('status')}` "
            f"(checked=`{support_check.get('checked')}`, required=`{support_check.get('required')}`, "
            f"levels_compared=`{levels_compared}`, path=`{support_check.get('path')}`)",
        ]
    )
    for note in support_check.get("notes", []):
        lines.append(f"  - {note}")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 7. Practical Recommendation & Limitations",
            "",
        ]
    )

    if winner_is_m0:
        lines.append(
            "- **Recommendation:** **Retain `M0` (carry-forward baseline).** No historical configuration "
            "beat `M0` on validation pair MAE under the frozen 3B-v1 contract."
        )
    else:
        lines.append(
            f"- **Recommendation:** Candidate `{selected_row['config_id']}` improves validation pair MAE "
            f"over `M0` by `{_fmt_num(selected_row['gain_vs_m0_min'], 4)}` min "
            f"(`{_fmt_gain_pct(selected_row['gain_vs_m0_pct'], 2)}`) with 95% journey-clustered CI "
            f"`[{_fmt_num(bootstrap_result.ci_low_min, 4)}, {_fmt_num(bootstrap_result.ci_high_min, 4)}]` min. "
            "Treat this as an exploratory validation selection; any independent test-split evaluation is tracked as a separate artifact."
        )

    lines.extend(
        [
            "- **Limitations:**",
            "  - Validation selection and interval estimation use the same validation split (`Jan 1–15, 2026 IST`), so selected gains may be optimistically biased.",
            "  - No weather, live congestion, timetable change detection, or real-time publication latency adjustments are included in Stage 3B.",
            "  - Bucket boundaries remain fixed per contract `3B-v1`; deferred Stage 3B journey-balanced `H5` statistics are distinct from the later `H5-A`/`H5-B` weather lookup studies in `models/weather/h5/`.",
            "  - Test split and `boundary_quarantine` were strictly excluded from this Stage 3B validation run.",
            "",
        ]
    )
    return "\n".join(lines)


def run_evaluation(
    *,
    model_dir: Path,
    data_root: Path,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    predictor: PredictorProtocol | None = None,
    stage3a_raw_predictions: Path | None = None,
    stage3a_overall_csv: Path | None = DEFAULT_STAGE3A_REPORT_CSV,
    validation_support_path: Path | None = None,
    require_support_check: bool | None = None,
    expected_validation_rows: int | None = EXPECTED_VALIDATION_ROWS,
    bootstrap_replicates: int = DEFAULT_BOOTSTRAP_REPLICATES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    fixture_mode: bool = False,
) -> dict[str, Any]:
    """Execute the full Stage 3B validation evaluation and write all output artifacts."""
    model_dir = Path(model_dir)
    data_root = Path(data_root)
    output_dir = Path(output_dir)

    if require_support_check is None:
        strict_support = not bool(fixture_mode)
    else:
        if not fixture_mode and not require_support_check:
            raise ValueError(
                "Support verification cannot be disabled in production mode (fixture_mode=False)."
            )
        strict_support = bool(require_support_check)

    manifest, manifest_sha = validate_model_manifest(model_dir)
    partitions = discover_validation_partitions(data_root)

    if validation_support_path is None:
        support_candidates = (
            data_root / "support" / "validation_support.parquet",
            data_root.parent / "reports" / "validation_support.parquet",
            data_root / "validation_support.parquet",
        )
        support_path = next(
            (cand for cand in support_candidates if cand.is_file()),
            support_candidates[0],
        )
    else:
        support_path = Path(validation_support_path)

    if strict_support and not support_path.is_file():
        raise FileNotFoundError(
            f"Required validation support file not found at {support_path}. "
            "Production evaluation requires a verified 5-level support comparison before publishing outputs."
        )

    if predictor is None:
        predictor = load_production_predictor(model_dir)

    grid = build_experiment_grid()
    tmp_root = Path(tempfile.mkdtemp(prefix="fog_eval_tmp_"))

    try:
        # Pass 1: stream all partitions across all 33 configs, reusing lookup_batch per partition.
        accumulators: dict[str, StreamingMetricAccumulator] = {
            cfg.config_id: StreamingMetricAccumulator(tmp_root / f"abs_e_{cfg.config_id}.parquet")
            for cfg in grid
        }

        all_batch_id_arrays: list[np.ndarray] = []
        total_rows = 0
        partition_inventory: list[dict[str, Any]] = []
        lookup_support_chunks: list[pd.DataFrame] = []

        # Default variants to capture into comparison.parquet in Pass 2.
        default_variants_set = {"M0", "H1", "H2", "H3", "H4"}

        for part in partitions:
            raw_feat = pd.read_parquet(part.features_path)
            raw_targ = pd.read_parquet(part.targets_path)
            X, Y = align_features_and_targets(raw_feat, raw_targ, source=part.filename)

            batch_ids = X["sample_id"].to_numpy(dtype=np.int64, copy=True)
            all_batch_id_arrays.append(batch_ids)

            total_rows += len(X)
            partition_inventory.append(
                {
                    "filename": part.filename,
                    "rows": int(len(X)),
                    "features_sha256": sha256_file(part.features_path),
                    "targets_sha256": sha256_file(part.targets_path),
                }
            )

            if len(X) == 0:
                continue

            lookups = predictor.lookup_batch(X)
            validate_lookup_frame(lookups, X, source=part.filename)

            if strict_support or support_path.is_file():
                lookup_support_chunks.append(
                    lookups[
                        ["sample_id"] + [f"{lvl}_journey_count" for lvl in LEVELS_SPECIFIC_TO_GENERAL]
                    ].copy()
                )

            y_actual = Y["target_arrival_delay_min"].to_numpy(dtype=np.float64, copy=False)
            journey_ids = X["journey_id"].to_numpy(dtype=np.int64, copy=False)

            for cfg in grid:
                pred = predictor.predict_from_lookups(
                    lookups,
                    variant=cfg.variant,
                    min_support=cfg.min_support,
                    k=cfg.k,
                )
                pred_aligned = validate_and_align_prediction(
                    pred, X, cfg, source=part.filename
                )
                error = compute_signed_errors(
                    y_actual,
                    pred_aligned["predicted_delay_min"].to_numpy(dtype=np.float64, copy=False),
                )
                fb = pred_aligned["baseline_fallback"].to_numpy(dtype=bool, copy=False)
                accumulators[cfg.config_id].update(error, journey_ids, fb)

        if expected_validation_rows is not None and total_rows != expected_validation_rows:
            raise ValueError(
                f"Expected {expected_validation_rows:,} unique validation sample_ids, "
                f"found {total_rows:,}"
            )
        if total_rows == 0:
            raise ValueError("Validation split contains zero rows")

        all_ids_sorted = np.sort(np.concatenate(all_batch_id_arrays))
        if all_ids_sorted.size > 1 and bool(np.any(all_ids_sorted[1:] == all_ids_sorted[:-1])):
            raise ValueError("Duplicate sample_id detected across validation partitions")
        del all_batch_id_arrays, all_ids_sorted

        # Verify support counts BEFORE writing any outputs to output_dir.
        if lookup_support_chunks:
            lookup_support_df = pd.concat(lookup_support_chunks, ignore_index=True)
        else:
            lookup_support_df = pd.DataFrame(
                columns=["sample_id"] + [f"{lvl}_journey_count" for lvl in LEVELS_SPECIFIC_TO_GENERAL]
            )
        support_check = cross_check_validation_support(
            support_path, lookup_support_df, strict=strict_support
        )
        del lookup_support_chunks, lookup_support_df

        # Finalize global metrics and verify full coverage for every configuration.
        leaderboard_rows: list[dict[str, Any]] = []
        for cfg in grid:
            metrics = accumulators[cfg.config_id].finalize()
            if int(metrics["n_samples"]) != total_rows:
                raise RuntimeError(
                    f"Incomplete coverage for {cfg.config_id}: "
                    f"{metrics['n_samples']} != {total_rows}"
                )
            row = cfg.to_dict()
            row.update(metrics)
            leaderboard_rows.append(row)

        leaderboard_df = rank_leaderboard(leaderboard_rows)
        selected_row = leaderboard_df.iloc[0].to_dict()
        selected_cfg = ConfigSpec(
            variant=str(selected_row["variant"]),
            min_support=int(selected_row["min_support"]),
            k=float(selected_row["k"]),
        )

        hist_only = leaderboard_df.loc[leaderboard_df["variant"] != "M0"]
        best_historical_row = hist_only.iloc[0].to_dict()
        best_historical_cfg = ConfigSpec(
            variant=str(best_historical_row["variant"]),
            min_support=int(best_historical_row["min_support"]),
            k=float(best_historical_row["k"]),
        )

        # Configs to slice for subgroup diagnostics:
        # All 5 defaults + best-of-each-variant + overall winner (deduplicated).
        best_per_variant_cfgs: list[ConfigSpec] = []
        for variant in ("M0", "H1", "H2", "H3", "H4"):
            sub_v = leaderboard_df.loc[leaderboard_df["variant"] == variant]
            if not sub_v.empty:
                r = sub_v.iloc[0]
                best_per_variant_cfgs.append(
                    ConfigSpec(str(r["variant"]), int(r["min_support"]), float(r["k"]))
                )
        diagnostic_cfgs_ordered: list[ConfigSpec] = []
        seen_diag: set[ConfigSpec] = set()
        for cfg in (
            [c for c in grid if c.is_default]
            + best_per_variant_cfgs
            + [selected_cfg, best_historical_cfg]
        ):
            if cfg not in seen_diag:
                seen_diag.add(cfg)
                diagnostic_cfgs_ordered.append(cfg)

        # Also add matched H3/H4 at selected min_support if different from 3 so H3 vs H4 can be compared at identical threshold.
        if selected_cfg.variant in ("H3", "H4"):
            for v in ("H3", "H4"):
                extra_k = selected_cfg.k if v == "H4" else DEFAULT_K
                extra_cfg = ConfigSpec(v, selected_cfg.min_support, extra_k)
                if extra_cfg not in seen_diag:
                    seen_diag.add(extra_cfg)
                    diagnostic_cfgs_ordered.append(extra_cfg)

        # Pass 2: stream partitions once more to build comparison.parquet, subgroup metrics, and journey bootstrap sums.
        dimensions = (
            "delay_bucket",
            "duration_bucket",
            "train_type_normalized",
            "train_12004",
            "l1_support_bin",
            "first_eligible_level_s3",
        )
        subgroup_accums: dict[tuple[str, str], SubgroupAccumulator] = {}
        for cfg in diagnostic_cfgs_ordered:
            for dim in dimensions:
                slug = f"{cfg.config_id}_{dim}"
                subgroup_accums[(cfg.config_id, dim)] = SubgroupAccumulator(tmp_root, slug)

        output_dir.mkdir(parents=True, exist_ok=True)
        comparison_path = output_dir / "comparison.parquet"
        comp_schema = pa.schema(
            [
                pa.field("sample_id", pa.int64()),
                pa.field("journey_id", pa.int64()),
                pa.field("target_arrival_delay_min", pa.float64()),
                pa.field("M0_predicted_delay_min", pa.float64()),
                pa.field("H1_predicted_delay_min", pa.float64()),
                pa.field("H2_predicted_delay_min", pa.float64()),
                pa.field("H3_predicted_delay_min", pa.float64()),
                pa.field("H4_predicted_delay_min", pa.float64()),
                pa.field("selected_predicted_delay_min", pa.float64()),
            ]
        )
        comp_writer = pq.ParquetWriter(comparison_path, comp_schema, compression="zstd")

        # Paired journey bootstrap sums for best historical candidate vs M0
        boot_diff_sums: dict[int, float] = {}
        boot_counts: dict[int, int] = {}

        default_cfg_by_variant = {
            c.variant: c for c in grid if c.is_default and c.variant in default_variants_set
        }

        try:
            for part in partitions:
                raw_feat = pd.read_parquet(part.features_path)
                raw_targ = pd.read_parquet(part.targets_path)
                X, Y = align_features_and_targets(raw_feat, raw_targ, source=part.filename)
                if len(X) == 0:
                    continue

                lookups = predictor.lookup_batch(X)
                validate_lookup_frame(lookups, X, source=part.filename)

                y_actual = Y["target_arrival_delay_min"].to_numpy(dtype=np.float64, copy=False)
                j_ids = X["journey_id"].to_numpy(dtype=np.int64, copy=False)
                s_ids = X["sample_id"].to_numpy(dtype=np.int64, copy=False)

                # Derive M0 independently as signed current_delay_min
                m0_delay = X["current_delay_min"].to_numpy(dtype=np.float64, copy=True)
                e0 = compute_signed_errors(y_actual, m0_delay)
                abs_e0 = np.abs(e0)

                # Compute slice labels once per partition
                delay_bins = np.array(
                    [
                        f"{int(b)}:{DELAY_BUCKET_LABELS.get(int(b), str(int(b)))}"
                        for b in X["delay_bucket"].to_numpy(dtype=np.int64)
                    ],
                    dtype=object,
                )
                dur_bins = np.array(
                    [
                        f"{int(b)}:{DURATION_BUCKET_LABELS.get(int(b), str(int(b)))}"
                        for b in X["duration_bucket"].to_numpy(dtype=np.int64)
                    ],
                    dtype=object,
                )
                train_type_bins = (
                    X["train_type_normalized"]
                    .fillna("<MISSING>")
                    .astype(str)
                    .to_numpy(dtype=object)
                )
                train_12004_bins = np.where(
                    X["train_no"].fillna("").astype(str).to_numpy() == "12004",
                    "12004",
                    "other_trains",
                ).astype(object)
                l1_counts = (
                    pd.to_numeric(lookups["L1_journey_count"], errors="coerce")
                    .fillna(0)
                    .to_numpy(dtype=np.int64)
                )
                l1_bins = classify_l1_support_bin(l1_counts)
                first_elig_s3 = classify_first_eligible_level(
                    lookups, min_support=DEFAULT_MIN_SUPPORT
                )

                dim_arrays = {
                    "delay_bucket": delay_bins,
                    "duration_bucket": dur_bins,
                    "train_type_normalized": train_type_bins,
                    "train_12004": train_12004_bins,
                    "l1_support_bin": l1_bins,
                    "first_eligible_level_s3": first_elig_s3,
                }

                preds_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
                for cfg in diagnostic_cfgs_ordered:
                    pred = predictor.predict_from_lookups(
                        lookups,
                        variant=cfg.variant,
                        min_support=cfg.min_support,
                        k=cfg.k,
                    )
                    pred_aligned = validate_and_align_prediction(
                        pred, X, cfg, source=part.filename
                    )
                    p_delay = pred_aligned["predicted_delay_min"].to_numpy(
                        dtype=np.float64, copy=False
                    )
                    p_fb = pred_aligned["baseline_fallback"].to_numpy(
                        dtype=bool, copy=False
                    )
                    preds_cache[cfg.config_id] = (p_delay, p_fb)
                    err = compute_signed_errors(y_actual, p_delay)
                    for dim_name, b_arr in dim_arrays.items():
                        subgroup_accums[(cfg.config_id, dim_name)].update(
                            b_arr, err, e0, j_ids, p_fb
                        )

                # Update paired journey bootstrap accumulators for best historical candidate vs M0
                hist_delay, _ = preds_cache[best_historical_cfg.config_id]
                diff_abs = abs_e0 - np.abs(compute_signed_errors(y_actual, hist_delay))
                uniq_j, inv, cnts = np.unique(j_ids, return_inverse=True, return_counts=True)
                dsums = np.bincount(inv, weights=diff_abs).astype(np.float64, copy=False)
                for jid, d_val, c_val in zip(uniq_j.tolist(), dsums.tolist(), cnts.tolist()):
                    boot_diff_sums[jid] = boot_diff_sums.get(jid, 0.0) + d_val
                    boot_counts[jid] = boot_counts.get(jid, 0) + c_val

                # Write comparison.parquet batch
                comp_table = pa.table(
                    {
                        "sample_id": pa.array(s_ids, type=pa.int64()),
                        "journey_id": pa.array(j_ids, type=pa.int64()),
                        "target_arrival_delay_min": pa.array(y_actual, type=pa.float64()),
                        "M0_predicted_delay_min": pa.array(m0_delay, type=pa.float64()),
                        "H1_predicted_delay_min": pa.array(
                            preds_cache[default_cfg_by_variant["H1"].config_id][0],
                            type=pa.float64(),
                        ),
                        "H2_predicted_delay_min": pa.array(
                            preds_cache[default_cfg_by_variant["H2"].config_id][0],
                            type=pa.float64(),
                        ),
                        "H3_predicted_delay_min": pa.array(
                            preds_cache[default_cfg_by_variant["H3"].config_id][0],
                            type=pa.float64(),
                        ),
                        "H4_predicted_delay_min": pa.array(
                            preds_cache[default_cfg_by_variant["H4"].config_id][0],
                            type=pa.float64(),
                        ),
                        "selected_predicted_delay_min": pa.array(
                            preds_cache[selected_cfg.config_id][0],
                            type=pa.float64(),
                        ),
                    },
                    schema=comp_schema,
                )
                comp_writer.write_table(comp_table)
        finally:
            comp_writer.close()

        # Verify comparison.parquet coverage and recompute selected MAE from disk.
        comp_check_df = pd.read_parquet(
            comparison_path,
            columns=[
                "sample_id",
                "target_arrival_delay_min",
                "M0_predicted_delay_min",
                "selected_predicted_delay_min",
            ],
        )
        if len(comp_check_df) != total_rows:
            raise RuntimeError(
                f"comparison.parquet row count mismatch: {len(comp_check_df)} != {total_rows}"
            )
        if comp_check_df["sample_id"].duplicated().any():
            raise RuntimeError("comparison.parquet contains duplicate sample_id values")
        recomputed_selected_mae = float(
            np.mean(
                np.abs(
                    compute_signed_errors(
                        comp_check_df["target_arrival_delay_min"].to_numpy(dtype=np.float64),
                        comp_check_df["selected_predicted_delay_min"].to_numpy(dtype=np.float64),
                    )
                )
            )
        )
        leaderboard_selected_mae = float(selected_row["mae_min"])
        if not math.isclose(
            recomputed_selected_mae,
            leaderboard_selected_mae,
            rel_tol=1e-12,
            abs_tol=1e-10,
        ):
            raise RuntimeError(
                f"Selected MAE recomputed from comparison.parquet ({recomputed_selected_mae}) "
                f"does not match leaderboard MAE ({leaderboard_selected_mae})"
            )

        # Finalize subgroup metrics
        ordered_bins_by_dim: dict[str, Sequence[str] | None] = {
            "delay_bucket": [f"{b}:{DELAY_BUCKET_LABELS[b]}" for b in sorted(DELAY_BUCKET_LABELS)],
            "duration_bucket": [
                f"{b}:{DURATION_BUCKET_LABELS[b]}" for b in sorted(DURATION_BUCKET_LABELS)
            ],
            "train_type_normalized": None,
            "train_12004": ("12004", "other_trains"),
            "l1_support_bin": L1_SUPPORT_BINS,
            "first_eligible_level_s3": FIRST_ELIGIBLE_BINS,
        }
        subgroup_rows: list[dict[str, Any]] = []
        for cfg in diagnostic_cfgs_ordered:
            for dim in dimensions:
                subgroup_rows.extend(
                    subgroup_accums[(cfg.config_id, dim)].finalize(
                        config_id=cfg.config_id,
                        variant=cfg.variant,
                        min_support=cfg.min_support,
                        k=cfg.k,
                        dimension=dim,
                        ordered_bins=ordered_bins_by_dim[dim],
                    )
                )
        subgroup_df = pd.DataFrame(subgroup_rows)

        # Paired journey bootstrap CI
        bootstrap_result = compute_paired_journey_bootstrap(
            boot_diff_sums,
            boot_counts,
            n_replicates=bootstrap_replicates,
            seed=bootstrap_seed,
        )

        # Stage 3A parity check (support_check already verified prior to publishing outputs)
        m0_metrics = leaderboard_df.loc[leaderboard_df["variant"] == "M0"].iloc[0].to_dict()
        parity_report = check_stage3a_parity(
            m0_metrics=m0_metrics,
            comparison_parquet_path=comparison_path,
            stage3a_raw_predictions=stage3a_raw_predictions,
            stage3a_overall_csv=stage3a_overall_csv,
        )

        worst_regressions = _summarize_worst_regressions(
            subgroup_df, selected_config_id=selected_cfg.config_id
        )

        # Write CSV/JSON/MD deliverables
        leaderboard_path = output_dir / "leaderboard.csv"
        subgroup_path = output_dir / "subgroup_metrics.csv"
        selected_config_path = output_dir / "selected_config.json"
        run_manifest_path = output_dir / "run_manifest.json"
        report_path = output_dir / "validation_report.md"

        leaderboard_df.to_csv(leaderboard_path, index=False)
        subgroup_df.to_csv(subgroup_path, index=False)

        selected_config_payload = {
            "contract_version": CONTRACT_VERSION,
            "release": EXPECTED_RELEASE,
            "fixture_mode": bool(fixture_mode),
            "exploratory_validation_selection": True,
            "model_manifest_sha256": manifest_sha,
            "error_sign_convention": "actual_delay_min - predicted_delay_min",
            "recommend_retain_m0": bool(selected_cfg.variant == "M0"),
            "selected": {
                "config_id": selected_cfg.config_id,
                "variant": selected_cfg.variant,
                "min_support": int(selected_cfg.min_support),
                "k": float(selected_cfg.k),
                "rank": int(selected_row["rank"]),
                "mae_min": float(selected_row["mae_min"]),
                "recomputed_mae_min": float(recomputed_selected_mae),
                "bias_min": float(selected_row["bias_min"]),
                "rmse_min": float(selected_row["rmse_min"]),
                "p90_ae_min": float(selected_row["p90_ae_min"]),
                "journey_mae_min": float(selected_row["journey_mae_min"]),
                "fallback_rate": float(selected_row["fallback_rate"]),
                "gain_vs_m0_min": float(selected_row["gain_vs_m0_min"]),
                "gain_vs_m0_pct": (
                    None
                    if not math.isfinite(float(selected_row["gain_vs_m0_pct"]))
                    else float(selected_row["gain_vs_m0_pct"])
                ),
            },
            "best_historical_candidate": {
                "config_id": best_historical_cfg.config_id,
                "variant": best_historical_cfg.variant,
                "min_support": int(best_historical_cfg.min_support),
                "k": float(best_historical_cfg.k),
                "mae_min": float(best_historical_row["mae_min"]),
                "gain_vs_m0_min": float(best_historical_row["gain_vs_m0_min"]),
            },
            "paired_journey_bootstrap_95ci": bootstrap_result.to_dict(),
            "tie_breaking_rule": [
                "lower unrounded pair MAE",
                "lower p90 absolute error",
                "simpler variant M0 -> H1 -> H2 -> H3 -> H4",
                "smaller min_support",
                "smaller k",
            ],
        }
        with selected_config_path.open("w", encoding="utf-8") as handle:
            json.dump(selected_config_payload, handle, indent=2)

        run_manifest_payload = {
            "contract_version": CONTRACT_VERSION,
            "release": EXPECTED_RELEASE,
            "split_evaluated": "validation",
            "fixture_mode": bool(fixture_mode),
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "model_dir": str(model_dir),
            "model_manifest_sha256": manifest_sha,
            "model_training_rows": manifest.get("training_rows"),
            "data_root": str(data_root),
            "validation_rows": int(total_rows),
            "validation_journeys": int(m0_metrics["n_journeys"]),
            "expected_validation_rows": expected_validation_rows,
            "experiment_grid_size": len(grid),
            "experiment_grid": [c.to_dict() for c in grid],
            "scoring_conventions": {
                "error_definition": "e = target_arrival_delay_min - predicted_delay_min",
                "positive_bias_meaning": "train arrived later than predicted",
                "negative_bias_meaning": "train arrived earlier than predicted",
                "quantile_method": "continuous linear interpolation (DuckDB quantile_cont / NumPy linear)",
                "within_thresholds_inclusive": [5, 10, 15],
                "journey_mae_definition": "unweighted mean of per-journey mean absolute errors aggregated globally across partitions",
                "gain_min": "MAE(M0) - MAE(candidate)",
                "gain_pct": "100 * (MAE(M0) - MAE(candidate)) / MAE(M0); undefined if MAE(M0) == 0",
                "bootstrap_seed": int(bootstrap_seed),
                "bootstrap_replicates": int(bootstrap_replicates),
            },
            "stage3a_parity": parity_report,
            "validation_support_cross_check": support_check,
            "input_inventory": partition_inventory,
            "output_files": {
                "leaderboard_csv": {
                    "path": "leaderboard.csv",
                    "sha256": sha256_file(leaderboard_path),
                },
                "subgroup_metrics_csv": {
                    "path": "subgroup_metrics.csv",
                    "sha256": sha256_file(subgroup_path),
                },
                "comparison_parquet": {
                    "path": "comparison.parquet",
                    "sha256": sha256_file(comparison_path),
                    "rows": int(total_rows),
                    "recomputed_selected_mae_min": float(recomputed_selected_mae),
                },
                "selected_config_json": {
                    "path": "selected_config.json",
                    "sha256": sha256_file(selected_config_path),
                },
            },
        }

        report_md = build_validation_report(
            leaderboard_df=leaderboard_df,
            subgroup_df=subgroup_df,
            selected_row=selected_row,
            best_historical_row=best_historical_row,
            bootstrap_result=bootstrap_result,
            worst_regressions=worst_regressions,
            parity_report=parity_report,
            support_check=support_check,
            run_manifest=run_manifest_payload,
            fixture_mode=fixture_mode,
        )
        with report_path.open("w", encoding="utf-8") as handle:
            handle.write(report_md)

        run_manifest_payload["output_files"]["validation_report_md"] = {
            "path": "validation_report.md",
            "sha256": sha256_file(report_path),
        }
        with run_manifest_path.open("w", encoding="utf-8") as handle:
            json.dump(run_manifest_payload, handle, indent=2)

        return {
            "leaderboard": leaderboard_df,
            "subgroup_metrics": subgroup_df,
            "selected_config": selected_config_payload,
            "run_manifest": run_manifest_payload,
            "output_dir": str(output_dir),
        }
    finally:
        # Clean up temporary per-config/subgroup Parquet scratch files.
        shutil.rmtree(tmp_root, ignore_errors=True)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 3B validation evaluator, model comparator, and hyperparameter tuner."
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("models/historical/artifacts/v1"),
        help="Path to frozen model artifact directory containing manifest.json and L1-L5.parquet.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("models/historical/data"),
        help="Path to prepared data root containing validation/{features,targets}/*.parquet.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory for leaderboard.csv, subgroup_metrics.csv, comparison.parquet, JSON manifests, and report.",
    )
    parser.add_argument(
        "--stage3a-raw-predictions",
        type=Path,
        default=None,
        help="Optional path to a compatible Stage 3A per-sample raw prediction file (Parquet or CSV) for sample-level parity.",
    )
    parser.add_argument(
        "--stage3a-overall-csv",
        type=Path,
        default=DEFAULT_STAGE3A_REPORT_CSV,
        help="Optional path to Stage 3A overall_metrics.csv for summary metric cross-check.",
    )
    parser.add_argument(
        "--validation-support",
        type=Path,
        default=None,
        help="Optional path to validation_support.parquet for lookup count cross-check.",
    )
    parser.add_argument(
        "--bootstrap-replicates",
        type=int,
        default=DEFAULT_BOOTSTRAP_REPLICATES,
        help="Number of paired journey bootstrap replicates (default: 1000).",
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=DEFAULT_BOOTSTRAP_SEED,
        help="Random seed for paired journey bootstrap (default: 42).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    result = run_evaluation(
        model_dir=args.model_dir,
        data_root=args.data_root,
        output_dir=args.output_dir,
        stage3a_raw_predictions=args.stage3a_raw_predictions,
        stage3a_overall_csv=args.stage3a_overall_csv,
        validation_support_path=args.validation_support,
        expected_validation_rows=EXPECTED_VALIDATION_ROWS,
        bootstrap_replicates=args.bootstrap_replicates,
        bootstrap_seed=args.bootstrap_seed,
        fixture_mode=False,
    )
    sel = result["selected_config"]["selected"]
    print(
        f"Stage 3B evaluation complete. Winner: {sel['config_id']} "
        f"(MAE={sel['mae_min']:.4f} min, gain vs M0={sel['gain_vs_m0_min']:+.4f} min). "
        f"Outputs written to {result['output_dir']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
