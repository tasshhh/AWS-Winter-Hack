"""Fog Mode H5 (contract H5-v1) — Agent 4 Validation Evaluation CLI.

Runs complete comparative validation evaluation of H5-A and H5-B against frozen H4
and carry-forward M0 (plus optional verified Stage 3C E1 reference) on V2.2 validation.
Never trains, tunes, accesses test/boundary_quarantine, or modifies upstream artifacts.

Usage (from repository root):
    python -m models.weather.h5.evaluation.evaluate
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from models.weather.h5.evaluation.contract import (
    BENCHMARK_H4_JOURNEY_MAE,
    BENCHMARK_H4_PAIR_MAE,
    BENCHMARK_H4_WORSE_ALL,
    BENCHMARK_H4_WORSE_GE10,
    BENCHMARK_M0_PAIR_MAE,
    BENCHMARK_MAE_TOL,
    BENCHMARK_SERVICES_ALL,
    BENCHMARK_SERVICES_GE10,
    CONTRACT_VERSION,
    DEFAULT_RUN_ID,
    DELAY_EDGES,
    DURATION_EDGES,
    EXPECTED_E1_PAIR_MAE,
    EXPECTED_H4_MANIFEST_SHA256,
    EXPECTED_STAGE3C_COMPARISON_SHA256,
    EXPECTED_STAGE3C_DATA_ID,
    EXPECTED_VALIDATION_JOURNEYS,
    EXPECTED_VALIDATION_PARTITIONS,
    EXPECTED_VALIDATION_ROWS,
    EXPECTED_VALIDATION_TRAINS,
    FEATURE_COLUMNS,
    IDENTITY_TOL,
    PREDICTION_COLUMNS,
    RELEASE_NAME,
    REQUIRED_TARGET_COLUMNS,
    STAGE_NAME,
    TIE_TOL,
    ContractError,
    assert_not_forbidden_path,
    atomic_publish_dir,
    build_file_entries,
    check_existing_output_for_reuse,
    cleanup_temp_dir,
    collect_versions,
    get_peak_rss_mb,
    make_temp_sibling_dir,
    sha256_file,
    utc_now_iso,
    verify_h4_artifacts,
    verify_lineage_consistency,
    verify_stage_manifest,
    write_json_strict,
)
from models.weather.h5.evaluation.metrics import (
    DEFAULT_BOOTSTRAP_REPLICATES,
    DEFAULT_BOOTSTRAP_SEED,
    build_leaderboard,
    compute_activation_diagnostics,
    compute_daily_sensitivity,
    compute_paired_journey_bootstrap_batch,
    compute_per_train_and_regressions,
    encode_group_codes,
)
from models.weather.h5.evaluation.plots import generate_plots
from models.weather.h5.evaluation.reporting import (
    build_review_zip,
    reload_and_reconcile,
    render_report_md,
    synthesize_recommendation,
)
from models.weather.h5.evaluation.subgroups import compute_subgroup_metrics

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_INPUTS_DIR = REPO_ROOT / "models" / "weather" / "local" / "inputs" / DEFAULT_RUN_ID
DEFAULT_ARTIFACTS_DIR = REPO_ROOT / "models" / "weather" / "local" / "artifacts" / DEFAULT_RUN_ID
DEFAULT_PREDICTIONS_DIR = REPO_ROOT / "models" / "weather" / "local" / "predictions" / DEFAULT_RUN_ID
DEFAULT_EVALUATION_DIR = REPO_ROOT / "models" / "weather" / "local" / "evaluation" / DEFAULT_RUN_ID
DEFAULT_TARGETS_DIR = REPO_ROOT / "V2.2" / "Release" / "targets" / "validation"
DEFAULT_H4_DIR = REPO_ROOT / "models" / "historical" / "artifacts" / "v1"
DEFAULT_STAGE3C_COMPARISON = (
    REPO_ROOT
    / "models"
    / "gradient_boosting"
    / "local"
    / "evaluation"
    / "g1_g4_v1"
    / "comparison.parquet"
)


def _is_string_type(t: pa.DataType) -> bool:
    return bool(pa.types.is_string(t) or pa.types.is_large_string(t) or pa.types.is_string_view(t))


def _validate_feature_schema(schema: pa.Schema, path: Path) -> None:
    names = tuple(schema.names)
    if names != FEATURE_COLUMNS:
        raise ContractError(
            f"Validation feature columns mismatch in {path}: got {names}, expected {FEATURE_COLUMNS}"
        )
    expected_checks = {
        "sample_id": pa.types.is_int64,
        "journey_id": _is_string_type,
        "train_no": _is_string_type,
        "train_type_normalized": _is_string_type,
        "current_station_code": _is_string_type,
        "destination_station_code": _is_string_type,
        "current_zone": _is_string_type,
        "destination_zone": _is_string_type,
        "current_delay_min": pa.types.is_float64,
        "scheduled_segment_duration_min": pa.types.is_float64,
        "delay_bucket": pa.types.is_int8,
        "duration_bucket": pa.types.is_int8,
        "prediction_timestamp_ist": lambda t: bool(pa.types.is_timestamp(t) and t.tz is not None),
        "journey_date": pa.types.is_date32,
        "fog_a": pa.types.is_int8,
        "fog_b": pa.types.is_int8,
        "route_weather_coverage": pa.types.is_float64,
    }
    for col, pred in expected_checks.items():
        dtype = schema.field(col).type
        if not pred(dtype):
            raise ContractError(
                f"Feature column {col!r} in {path} has invalid Arrow type {dtype}"
            )


def _validate_prediction_schema(schema: pa.Schema, path: Path) -> None:
    names = tuple(schema.names)
    if names != PREDICTION_COLUMNS:
        raise ContractError(
            f"Prediction columns mismatch in {path}: got {names}, expected {PREDICTION_COLUMNS}"
        )
    expected_checks = {
        "sample_id": pa.types.is_int64,
        "m0": pa.types.is_float64,
        "h4": pa.types.is_float64,
        "h5_a": pa.types.is_float64,
        "h5_b": pa.types.is_float64,
        "mask_a": pa.types.is_uint8,
        "mask_b": pa.types.is_uint8,
        "l1_support": pa.types.is_int64,
    }
    for col, pred in expected_checks.items():
        dtype = schema.field(col).type
        if not pred(dtype):
            raise ContractError(
                f"Prediction column {col!r} in {path} has invalid Arrow type {dtype}"
            )


def _load_parquet_parts(
    paths: Sequence[Path],
    *,
    columns: Sequence[str] | None = None,
    schema_validator: Any = None,
) -> pd.DataFrame:
    if not paths:
        raise ContractError("No parquet partitions found to load")
    tables: list[pa.Table] = []
    for p in paths:
        assert_not_forbidden_path(p, label="parquet input")
        if schema_validator is not None:
            schema_validator(pq.read_schema(p), p)
        tbl = pq.read_table(p, columns=list(columns) if columns is not None else None)
        tables.append(tbl)
    combined = pa.concat_tables(tables, promote_options="none")
    return combined.to_pandas()


def _verify_unique_int64_key(series: pd.Series, *, label: str) -> np.ndarray:
    if series.isna().any():
        raise ContractError(f"{label} contains null sample_id values")
    arr = series.to_numpy(dtype=np.int64, copy=False)
    order = np.argsort(arr, kind="mergesort")
    sorted_arr = arr[order]
    if sorted_arr.size > 1 and bool(np.any(sorted_arr[1:] == sorted_arr[:-1])):
        dup_count = int(np.count_nonzero(sorted_arr[1:] == sorted_arr[:-1]))
        raise ContractError(f"{label} contains {dup_count} duplicate sample_id value(s)")
    return order


def _verify_stage3c_e1(
    *,
    comparison_path: Path | None,
    sample_ids_sorted: np.ndarray,
    actual_sorted: np.ndarray,
    m0_sorted: np.ndarray,
    h4_sorted: np.ndarray,
    mode: str,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Verify optional Stage 3C comparison.parquet and compute separate E1 = (H4 + g1_v1) / 2."""
    if comparison_path is None:
        return None, {
            "included": False,
            "path": None,
            "status_note": "Omitted by configuration (--stage3c-comparison not provided).",
        }

    comparison_path = comparison_path.resolve()
    if not comparison_path.is_file():
        return None, {
            "included": False,
            "path": str(comparison_path),
            "status_note": f"Stage 3C comparison.parquet not found at {comparison_path}; omitted without blocking H4 comparison.",
        }

    actual_sha = sha256_file(comparison_path)
    if mode == "production" and actual_sha != EXPECTED_STAGE3C_COMPARISON_SHA256:
        return None, {
            "included": False,
            "path": str(comparison_path),
            "sha256": actual_sha,
            "expected_sha256": EXPECTED_STAGE3C_COMPARISON_SHA256,
            "status_note": (
                f"SHA-256 mismatch ({actual_sha} != {EXPECTED_STAGE3C_COMPARISON_SHA256}); "
                "E1 omitted without blocking H4 comparison."
            ),
        }

    req_cols = [
        "sample_id",
        "actual_delay_min",
        "M0_predicted_delay_min",
        "H4_s1_k10_predicted_delay_min",
        "g1_v1",
    ]
    try:
        schema = pq.read_schema(comparison_path)
        missing = [c for c in req_cols if c not in schema.names]
        if missing:
            return None, {
                "included": False,
                "path": str(comparison_path),
                "sha256": actual_sha,
                "status_note": f"Missing required columns {missing}; E1 omitted.",
            }
        comp_df = pq.read_table(comparison_path, columns=req_cols).to_pandas()
        order = _verify_unique_int64_key(comp_df["sample_id"], label="Stage 3C comparison")
        comp_ids = comp_df["sample_id"].to_numpy(dtype=np.int64)[order]
        if comp_ids.shape != sample_ids_sorted.shape or not np.array_equal(comp_ids, sample_ids_sorted):
            return None, {
                "included": False,
                "path": str(comparison_path),
                "sha256": actual_sha,
                "rows": int(len(comp_df)),
                "status_note": "Population/sample_id bijection mismatch with validation split; E1 omitted.",
            }

        c_actual = comp_df["actual_delay_min"].to_numpy(dtype=np.float64)[order]
        c_m0 = comp_df["M0_predicted_delay_min"].to_numpy(dtype=np.float64)[order]
        c_h4 = comp_df["H4_s1_k10_predicted_delay_min"].to_numpy(dtype=np.float64)[order]
        c_g1 = comp_df["g1_v1"].to_numpy(dtype=np.float64)[order]

        if not (
            np.all(np.isfinite(c_actual))
            and np.all(np.isfinite(c_m0))
            and np.all(np.isfinite(c_h4))
            and np.all(np.isfinite(c_g1))
        ):
            return None, {
                "included": False,
                "path": str(comparison_path),
                "sha256": actual_sha,
                "status_note": "Non-finite values found in Stage 3C comparison; E1 omitted.",
            }

        diff_actual = float(np.max(np.abs(c_actual - actual_sorted)))
        diff_m0 = float(np.max(np.abs(c_m0 - m0_sorted)))
        diff_h4 = float(np.max(np.abs(c_h4 - h4_sorted)))
        if max(diff_actual, diff_m0, diff_h4) > IDENTITY_TOL:
            return None, {
                "included": False,
                "path": str(comparison_path),
                "sha256": actual_sha,
                "max_diff_actual": diff_actual,
                "max_diff_m0": diff_m0,
                "max_diff_h4": diff_h4,
                "status_note": (
                    f"Parity mismatch vs validation inputs/targets (actual={diff_actual:.3e}, "
                    f"M0={diff_m0:.3e}, H4={diff_h4:.3e}); E1 omitted."
                ),
            }

        e1_pred = 0.5 * (c_h4 + c_g1)
        e1_mae = float(np.mean(np.abs(actual_sorted - e1_pred)))
        e1_mae_diff = abs(e1_mae - EXPECTED_E1_PAIR_MAE)
        if mode == "production" and e1_mae_diff > BENCHMARK_MAE_TOL:
            return None, {
                "included": False,
                "path": str(comparison_path),
                "sha256": actual_sha,
                "e1_pair_mae": e1_mae,
                "expected_e1_pair_mae": EXPECTED_E1_PAIR_MAE,
                "status_note": (
                    f"Computed E1 MAE ({e1_mae:.8f}) deviates from expected {EXPECTED_E1_PAIR_MAE:.8f}; "
                    "E1 omitted."
                ),
            }

        return e1_pred, {
            "included": True,
            "path": str(comparison_path),
            "sha256": actual_sha,
            "expected_sha256": EXPECTED_STAGE3C_COMPARISON_SHA256 if mode == "production" else None,
            "rows": int(len(comp_df)),
            "max_diff_actual": diff_actual,
            "max_diff_m0": diff_m0,
            "max_diff_h4": diff_h4,
            "e1_pair_mae": e1_mae,
            "expected_e1_pair_mae": EXPECTED_E1_PAIR_MAE if mode == "production" else None,
            "status_note": "Verified SHA-256, population bijection, truth/M0/H4 parity, and E1=(H4+g1_v1)/2 pair MAE.",
        }
    except Exception as exc:
        return None, {
            "included": False,
            "path": str(comparison_path),
            "sha256": actual_sha,
            "status_note": f"Verification error ({exc}); E1 omitted without blocking H4 comparison.",
        }


def _check_optional_metar(
    metar_path: Path | None,
    sample_ids_sorted: np.ndarray,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Optionally inspect an already-matched, lagged validation METAR source if explicitly verified."""
    if metar_path is None:
        return None, {
            "status": "omitted",
            "path": None,
            "note": (
                "No already-matched, lagged sample_id-level validation METAR file was provided or present; "
                "omitted without modifying feature matrix X."
            ),
        }
    metar_path = metar_path.resolve()
    assert_not_forbidden_path(metar_path, label="METAR validation source")
    if not metar_path.is_file():
        return None, {
            "status": "omitted",
            "path": str(metar_path),
            "note": f"Specified METAR file not found: {metar_path}.",
        }
    try:
        schema = pq.read_schema(metar_path)
        vis_col = None
        for candidate in ("metar_low_visibility_flag", "low_visibility_flag", "visibility_m"):
            if candidate in schema.names:
                vis_col = candidate
                break
        if "sample_id" not in schema.names or vis_col is None:
            return None, {
                "status": "omitted",
                "path": str(metar_path),
                "note": "METAR file does not contain sample_id plus recognized lagged low-visibility column.",
            }
        mdf = pq.read_table(metar_path, columns=["sample_id", vis_col]).to_pandas()
        order = _verify_unique_int64_key(mdf["sample_id"], label="METAR validation")
        m_ids = mdf["sample_id"].to_numpy(dtype=np.int64)[order]
        if m_ids.shape != sample_ids_sorted.shape or not np.array_equal(m_ids, sample_ids_sorted):
            return None, {
                "status": "omitted",
                "path": str(metar_path),
                "note": "METAR sample_id set does not match validation split bijection; omitted.",
            }
        vals = mdf[vis_col].iloc[order]
        if vis_col == "visibility_m":
            arr = vals.to_numpy(dtype=np.float64, na_value=np.nan)
            labels = np.full(arr.shape[0], "metar_missing", dtype=object)
            labels[np.isfinite(arr) & (arr < 1000.0)] = "metar_low_vis_lt_1000m"
            labels[np.isfinite(arr) & (arr >= 1000.0)] = "metar_vis_ge_1000m"
        else:
            arr = vals.to_numpy(dtype=np.float64, na_value=np.nan)
            labels = np.full(arr.shape[0], "metar_missing", dtype=object)
            labels[arr == 1.0] = "metar_low_vis_flag_1"
            labels[arr == 0.0] = "metar_low_vis_flag_0"
        return labels, {
            "status": "verified",
            "path": str(metar_path),
            "sha256": sha256_file(metar_path),
            "column": vis_col,
            "note": "Verified lagged sample_id-matched METAR low-visibility slice included for diagnostics only.",
        }
    except Exception as exc:
        return None, {
            "status": "omitted",
            "path": str(metar_path),
            "note": f"Failed METAR verification ({exc}); omitted.",
        }


def run_evaluation(
    *,
    inputs_dir: Path,
    predictions_dir: Path,
    targets_dir: Path,
    h4_dir: Path,
    output_dir: Path,
    review_zip_path: Path | None = None,
    artifacts_dir: Path | None = None,
    stage3c_comparison_path: Path | None = None,
    metar_validation_path: Path | None = None,
    run_id: str = DEFAULT_RUN_ID,
    mode: str = "production",
    replicates: int = DEFAULT_BOOTSTRAP_REPLICATES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    expected_h4_manifest_sha256: str | None = EXPECTED_H4_MANIFEST_SHA256,
    expected_stage3c_data_id: str | None = EXPECTED_STAGE3C_DATA_ID,
) -> dict[str, Any]:
    """Execute complete Agent 4 evaluation stage and publish atomically."""
    if mode not in {"production", "fixture"}:
        raise ContractError(f"mode must be 'production' or 'fixture', got {mode!r}")

    started_utc = utc_now_iso()
    t0 = time.perf_counter()

    inputs_dir = inputs_dir.resolve()
    predictions_dir = predictions_dir.resolve()
    targets_dir = targets_dir.resolve()
    h4_dir = h4_dir.resolve()
    output_dir = output_dir.resolve()
    if review_zip_path is None:
        review_zip_path = output_dir.parent / f"{output_dir.name}_review.zip"
    else:
        review_zip_path = review_zip_path.resolve()

    for label, p in (
        ("inputs_dir", inputs_dir),
        ("predictions_dir", predictions_dir),
        ("targets_dir", targets_dir),
        ("h4_dir", h4_dir),
    ):
        assert_not_forbidden_path(p, label=label)

    # 1. Verify H4 baseline artifacts (manifest + L1..L5 hashes)
    h4_start = verify_h4_artifacts(
        h4_dir,
        expected_manifest_sha256=expected_h4_manifest_sha256 if mode == "production" else None,
    )

    # 2. Verify Agent 1 inputs manifest (permitted validation/features/ subset only) & Agent 3 predictions manifest
    inputs_info = verify_stage_manifest(
        inputs_dir,
        expected_stage="inputs",
        expected_run_id=run_id,
        allowed_prefixes=("validation/features/",),
        require_complete_file_set_for_prefixes=True,
    )
    predictions_info = verify_stage_manifest(
        predictions_dir,
        expected_stage="predictions",
        expected_run_id=run_id,
        allowed_prefixes=("validation/",),
        require_complete_file_set_for_prefixes=True,
    )

    # 3. Verify lineage & ancestry consistency
    lineage = verify_lineage_consistency(
        inputs_info=inputs_info,
        predictions_info=predictions_info,
        h4_info=h4_start,
        artifacts_dir=artifacts_dir,
        expected_stage3c_data_id=expected_stage3c_data_id if mode == "production" else None,
    )

    # 4. Check existing output directory for strict identical reuse (fail closed on partial/mismatched)
    upstream_map = {
        "inputs": inputs_info["manifest_sha256"],
        "predictions": predictions_info["manifest_sha256"],
    }
    if lineage["artifacts_ancestry_verified"] is not None:
        upstream_map["artifacts"] = lineage["artifacts_ancestry_verified"]["manifest_sha256"]

    config_payload = {
        "mode": mode,
        "bootstrap_replicates": int(replicates),
        "bootstrap_seed": int(seed),
        "tie_tolerance": TIE_TOL,
        "identity_tolerance": IDENTITY_TOL,
        "benchmark_mae_tolerance": BENCHMARK_MAE_TOL,
        "early_morning_ist_hours": [0, 1, 2, 3, 4, 5, 6, 7],
        "stage3c_comparison_requested": stage3c_comparison_path is not None,
    }

    reused = check_existing_output_for_reuse(
        output_dir,
        expected_run_id=run_id,
        expected_data_id=lineage["data_id"],
        expected_h4_sha256=h4_start["manifest_sha256"],
        expected_upstream=upstream_map,
        expected_config=config_payload,
    )
    if reused is not None:
        return reused

    # 5. Load validation features, predictions, and ground truth targets
    feat_paths = [Path(f["abs_path"]) for f in inputs_info["verified_files"]]
    pred_paths = [Path(f["abs_path"]) for f in predictions_info["verified_files"]]
    if not targets_dir.is_dir():
        raise ContractError(f"Validation targets directory not found: {targets_dir}")
    target_paths = sorted(targets_dir.glob("*.parquet"))
    if not target_paths:
        raise ContractError(f"No validation target parquet files found in {targets_dir}")
    if mode == "production" and len(target_paths) != EXPECTED_VALIDATION_PARTITIONS:
        raise ContractError(
            f"Expected {EXPECTED_VALIDATION_PARTITIONS} validation target partitions, "
            f"found {len(target_paths)} in {targets_dir}"
        )

    target_files_audit = [
        {
            "path": p.name,
            "bytes": int(p.stat().st_size),
            "sha256": sha256_file(p),
            "rows": int(pq.read_metadata(p).num_rows),
        }
        for p in target_paths
    ]

    feat_df = _load_parquet_parts(feat_paths, schema_validator=_validate_feature_schema)
    pred_df = _load_parquet_parts(pred_paths, schema_validator=_validate_prediction_schema)
    tgt_df = _load_parquet_parts(target_paths, columns=REQUIRED_TARGET_COLUMNS)

    # 6. Global exact sample_id bijection (int64 key, never infer row order)
    feat_order = _verify_unique_int64_key(feat_df["sample_id"], label="Agent 1 validation features")
    pred_order = _verify_unique_int64_key(pred_df["sample_id"], label="Agent 3 validation predictions")
    tgt_order = _verify_unique_int64_key(tgt_df["sample_id"], label="V2.2 validation targets")

    feat_ids = feat_df["sample_id"].to_numpy(dtype=np.int64)[feat_order]
    pred_ids = pred_df["sample_id"].to_numpy(dtype=np.int64)[pred_order]
    tgt_ids = tgt_df["sample_id"].to_numpy(dtype=np.int64)[tgt_order]

    if not (
        feat_ids.shape == pred_ids.shape == tgt_ids.shape
        and np.array_equal(feat_ids, pred_ids)
        and np.array_equal(feat_ids, tgt_ids)
    ):
        raise ContractError(
            "Global sample_id bijection failed across features "
            f"({feat_ids.size}), predictions ({pred_ids.size}), and targets ({tgt_ids.size})"
        )

    # Reorder all three frames to canonical sorted sample_id order
    feat_df = feat_df.iloc[feat_order].reset_index(drop=True)
    pred_df = pred_df.iloc[pred_order].reset_index(drop=True)
    tgt_df = tgt_df.iloc[tgt_order].reset_index(drop=True)
    n_rows = int(len(feat_df))

    # Extract aligned numpy arrays & release duplicate references as we go
    journey_ids = feat_df["journey_id"].astype(str).to_numpy(dtype=object)
    train_nos = feat_df["train_no"].astype(str).to_numpy(dtype=object)
    train_type = feat_df["train_type_normalized"].astype(str).to_numpy(dtype=object)
    current_zone = feat_df["current_zone"].astype(str).to_numpy(dtype=object)
    destination_zone = feat_df["destination_zone"].astype(str).to_numpy(dtype=object)
    current_delay = feat_df["current_delay_min"].to_numpy(dtype=np.float64)
    duration_min = feat_df["scheduled_segment_duration_min"].to_numpy(dtype=np.float64)
    delay_bucket = feat_df["delay_bucket"].to_numpy(dtype=np.int8)
    duration_bucket = feat_df["duration_bucket"].to_numpy(dtype=np.int8)
    fog_a = feat_df["fog_a"]
    fog_b = feat_df["fog_b"]
    route_cov = feat_df["route_weather_coverage"]

    ts_ist = pd.to_datetime(feat_df["prediction_timestamp_ist"]).dt.tz_convert("Asia/Kolkata")
    hours_ist = ts_ist.dt.hour.to_numpy(dtype=np.int16)
    pred_dates = ts_ist.dt.strftime("%Y-%m-%d").to_numpy(dtype=object)

    m0 = pred_df["m0"].to_numpy(dtype=np.float64)
    h4 = pred_df["h4"].to_numpy(dtype=np.float64)
    h5_a = pred_df["h5_a"].to_numpy(dtype=np.float64)
    h5_b = pred_df["h5_b"].to_numpy(dtype=np.float64)
    mask_a = pred_df["mask_a"].to_numpy(dtype=np.uint8)
    mask_b = pred_df["mask_b"].to_numpy(dtype=np.uint8)
    l1_support = pred_df["l1_support"].to_numpy(dtype=np.int64)

    actual = tgt_df["target_arrival_delay_min"].to_numpy(dtype=np.float64)
    target_change = tgt_df["target_delay_change_min"].to_numpy(dtype=np.float64)

    # 7. Value, range, finiteness, identity, and eligibility invariant checks (fail closed)
    for arr_name, arr in (
        ("current_delay_min", current_delay),
        ("scheduled_segment_duration_min", duration_min),
        ("m0", m0),
        ("h4", h4),
        ("h5_a", h5_a),
        ("h5_b", h5_b),
        ("target_arrival_delay_min", actual),
        ("target_delay_change_min", target_change),
    ):
        if not np.all(np.isfinite(arr)):
            bad = int(np.count_nonzero(~np.isfinite(arr)))
            raise ContractError(f"{arr_name} contains {bad} non-finite value(s)")

    if bool(np.any(duration_min < 0.0)):
        raise ContractError("scheduled_segment_duration_min contains negative values")
    if bool(np.any(l1_support < 0)):
        raise ContractError("l1_support contains negative values")
    if bool(np.any(mask_a > 31)) or bool(np.any(mask_b > 31)):
        raise ContractError("mask_a or mask_b sets reserved bits outside 0..4 (value > 31)")

    # Verify bucket alignment with H4 right-insertion edges
    exp_delay_b = np.searchsorted(np.asarray(DELAY_EDGES, dtype=np.float64), current_delay, side="right").astype(np.int8)
    exp_dur_b = np.searchsorted(np.asarray(DURATION_EDGES, dtype=np.float64), duration_min, side="right").astype(np.int8)
    if not np.array_equal(delay_bucket, exp_delay_b):
        raise ContractError("delay_bucket does not match H4 right-insertion edges [0,15,30,60,120,240]")
    if not np.array_equal(duration_bucket, exp_dur_b):
        raise ContractError("duration_bucket does not match H4 right-insertion edges [30,60,120,240,480]")

    # Verify weather domains and coverage consistency
    fog_a_nn = fog_a.dropna().to_numpy(dtype=np.int64)
    if fog_a_nn.size > 0 and not np.all(np.isin(fog_a_nn, [0, 1])):
        raise ContractError("fog_a contains invalid non-null category outside {0, 1}")
    fog_b_nn = fog_b.dropna().to_numpy(dtype=np.int64)
    if fog_b_nn.size > 0 and not np.all(np.isin(fog_b_nn, [0, 1, 2])):
        raise ContractError("fog_b contains invalid non-null category outside {0, 1, 2}")
    cov_arr = route_cov.to_numpy(dtype=np.float64, na_value=np.nan)
    cov_valid = ~np.isnan(cov_arr)
    if np.any(cov_valid):
        if not np.all(np.isfinite(cov_arr[cov_valid])):
            raise ContractError("route_weather_coverage contains non-finite values")
        if bool(np.any((cov_arr[cov_valid] < 0.0) | (cov_arr[cov_valid] > 1.0))):
            raise ContractError("route_weather_coverage contains out-of-range values outside [0, 1]")
    fog_b_present = (~fog_b.isna()).to_numpy(dtype=bool)
    if bool(np.any(fog_b_present & (~cov_valid | (cov_arr <= 0.0)))):
        bad_b = int(np.count_nonzero(fog_b_present & (~cov_valid | (cov_arr <= 0.0))))
        raise ContractError(
            f"fog_b is non-null on {bad_b} row(s) without positive finite route_weather_coverage"
        )

    # Identity checks: M0 == current_delay_min and target_delay_change_min == target_arrival_delay_min - current_delay_min
    m0_max_diff = float(np.max(np.abs(m0 - current_delay)))
    if m0_max_diff > IDENTITY_TOL:
        raise ContractError(f"M0 != current_delay_min (max abs diff {m0_max_diff:.3e} > {IDENTITY_TOL})")
    sign_max_diff = float(np.max(np.abs(target_change - (actual - current_delay))))
    if sign_max_diff > IDENTITY_TOL:
        raise ContractError(
            f"Target sign invariant failed: max |target_delay_change_min - (target_arrival - current)| = {sign_max_diff:.3e}"
        )

    # Honest eligibility & fallback parity (fail closed)
    fog_a_missing = fog_a.isna().to_numpy(dtype=bool)
    fog_b_missing = fog_b.isna().to_numpy(dtype=bool)
    if bool(np.any(fog_a_missing & (mask_a != 0))):
        bad = int(np.count_nonzero(fog_a_missing & (mask_a != 0)))
        raise ContractError(f"Honest eligibility violation: {bad} rows have null fog_a with mask_a != 0")
    if bool(np.any(fog_b_missing & (mask_b != 0))):
        bad = int(np.count_nonzero(fog_b_missing & (mask_b != 0)))
        raise ContractError(f"Honest eligibility violation: {bad} rows have null fog_b with mask_b != 0")

    mask_a_zero = mask_a == 0
    mask_b_zero = mask_b == 0
    fb_a_max_diff = float(np.max(np.abs(h5_a[mask_a_zero] - h4[mask_a_zero]))) if np.any(mask_a_zero) else 0.0
    fb_b_max_diff = float(np.max(np.abs(h5_b[mask_b_zero] - h4[mask_b_zero]))) if np.any(mask_b_zero) else 0.0
    if fb_a_max_diff > IDENTITY_TOL:
        raise ContractError(f"H5-A fallback parity violation on mask_a==0: max |h5_a - h4| = {fb_a_max_diff:.3e}")
    if fb_b_max_diff > IDENTITY_TOL:
        raise ContractError(f"H5-B fallback parity violation on mask_b==0: max |h5_b - h4| = {fb_b_max_diff:.3e}")

    # Encode integer group codes for fast exact grouping
    journey_codes, journey_uniques, journey_counts = encode_group_codes(journey_ids)
    train_codes, train_uniques, train_counts = encode_group_codes(train_nos)
    date_codes, date_uniques, _ = encode_group_codes(pred_dates)

    n_journeys = int(journey_uniques.size)
    n_trains = int(train_uniques.size)
    n_dates = int(date_uniques.size)

    if mode == "production":
        if (
            n_rows != EXPECTED_VALIDATION_ROWS
            or n_journeys != EXPECTED_VALIDATION_JOURNEYS
            or n_trains != EXPECTED_VALIDATION_TRAINS
        ):
            raise ContractError(
                f"Validation population mismatch: got ({n_rows} rows, {n_journeys} journeys, {n_trains} trains), "
                f"expected ({EXPECTED_VALIDATION_ROWS}, {EXPECTED_VALIDATION_JOURNEYS}, {EXPECTED_VALIDATION_TRAINS})"
            )

    # 8. Optional Stage 3C E1 reference & optional verified lagged METAR
    e1_pred, e1_audit = _verify_stage3c_e1(
        comparison_path=stage3c_comparison_path,
        sample_ids_sorted=feat_ids,
        actual_sorted=actual,
        m0_sorted=m0,
        h4_sorted=h4,
        mode=mode,
    )
    metar_labels, metar_audit = _check_optional_metar(metar_validation_path, feat_ids)

    # 9. Compute per-train & regression summaries first so we can check frozen benchmark parity before ranking
    per_train_df, regressions_df, regression_summary = compute_per_train_and_regressions(
        actual=actual,
        m0=m0,
        h4=h4,
        h5_a=h5_a,
        h5_b=h5_b,
        mask_a=mask_a,
        mask_b=mask_b,
        fog_a=fog_a,
        fog_b=fog_b,
        train_nos=train_nos,
        journey_ids=journey_ids,
        pred_dates=pred_dates,
        e1=e1_pred,
        tie_tol=TIE_TOL,
    )

    model_preds: dict[str, np.ndarray] = {
        "M0": m0,
        "H4": h4,
        "H5-A": h5_a,
        "H5-B": h5_b,
    }
    separate_refs: set[str] = set()
    if e1_pred is not None:
        model_preds["E1"] = e1_pred
        separate_refs.add("E1")

    # Compute preliminary metrics to check benchmark parity before final ranking
    prelim_lb = build_leaderboard(
        actual,
        model_preds,
        journey_codes,
        journey_counts,
        train_codes,
        train_counts,
        separate_references=separate_refs,
        withhold_ranking=True,
    )
    plb_map = {str(r["model"]): r for _, r in prelim_lb.iterrows()}

    h4_m0_all = regression_summary["H4_vs_M0"]["all_services"]
    h4_m0_ge10 = regression_summary["H4_vs_M0"]["ge_10_journeys"]

    if mode == "production":
        bench_checks = {
            "m0_pair_mae": {
                "actual": float(plb_map["M0"]["pair_mae"]),
                "expected": BENCHMARK_M0_PAIR_MAE,
                "passed": abs(float(plb_map["M0"]["pair_mae"]) - BENCHMARK_M0_PAIR_MAE) <= BENCHMARK_MAE_TOL,
            },
            "h4_pair_mae": {
                "actual": float(plb_map["H4"]["pair_mae"]),
                "expected": BENCHMARK_H4_PAIR_MAE,
                "passed": abs(float(plb_map["H4"]["pair_mae"]) - BENCHMARK_H4_PAIR_MAE) <= BENCHMARK_MAE_TOL,
            },
            "h4_journey_mae": {
                "actual": float(plb_map["H4"]["journey_mae"]),
                "expected": BENCHMARK_H4_JOURNEY_MAE,
                "passed": abs(float(plb_map["H4"]["journey_mae"]) - BENCHMARK_H4_JOURNEY_MAE) <= BENCHMARK_MAE_TOL,
            },
            "h4_worse_than_m0_all_services": {
                "actual_worse": int(h4_m0_all["worse_services"]),
                "actual_total": int(h4_m0_all["total_services"]),
                "expected_worse": BENCHMARK_H4_WORSE_ALL,
                "expected_total": BENCHMARK_SERVICES_ALL,
                "passed": (
                    int(h4_m0_all["worse_services"]) == BENCHMARK_H4_WORSE_ALL
                    and int(h4_m0_all["total_services"]) == BENCHMARK_SERVICES_ALL
                ),
            },
            "h4_worse_than_m0_ge10_journeys": {
                "actual_worse": int(h4_m0_ge10["worse_services"]),
                "actual_total": int(h4_m0_ge10["total_services"]),
                "expected_worse": BENCHMARK_H4_WORSE_GE10,
                "expected_total": BENCHMARK_SERVICES_GE10,
                "passed": (
                    int(h4_m0_ge10["worse_services"]) == BENCHMARK_H4_WORSE_GE10
                    and int(h4_m0_ge10["total_services"]) == BENCHMARK_SERVICES_GE10
                ),
            },
        }
        benchmark_all_passed = all(c["passed"] for c in bench_checks.values())
    else:
        bench_checks = {"mode": "fixture_benchmark_checks_not_applicable"}
        benchmark_all_passed = True

    leaderboard_df = build_leaderboard(
        actual,
        model_preds,
        journey_codes,
        journey_counts,
        train_codes,
        train_counts,
        separate_references=separate_refs,
        withhold_ranking=not benchmark_all_passed,
    )

    # 10. Activation diagnostics, subgroups, paired journey bootstrap, and daily LODO sensitivity
    activation_df, activation_summary = compute_activation_diagnostics(
        actual=actual,
        h4=h4,
        h5_a=h5_a,
        h5_b=h5_b,
        mask_a=mask_a,
        mask_b=mask_b,
        fog_a=fog_a,
        fog_b=fog_b,
        tie_tol=TIE_TOL,
    )

    subgroups_df = compute_subgroup_metrics(
        actual=actual,
        m0=m0,
        h4=h4,
        h5_a=h5_a,
        h5_b=h5_b,
        mask_a=mask_a,
        mask_b=mask_b,
        l1_support=l1_support,
        fog_a=fog_a,
        fog_b=fog_b,
        route_weather_coverage=route_cov,
        duration_min=duration_min,
        current_delay_min=current_delay,
        duration_bucket=duration_bucket,
        delay_bucket=delay_bucket,
        hours_ist=hours_ist,
        pred_dates=pred_dates,
        train_type=train_type,
        current_zone=current_zone,
        destination_zone=destination_zone,
        train_nos=train_nos,
        journey_codes=journey_codes,
        train_codes=train_codes,
        date_codes=date_codes,
        e1=e1_pred,
        metar_low_vis_labels=metar_labels,
    )

    # Paired journey-clustered bootstrap (1,000 common draws, seed 42)
    full_pairs: list[tuple[str, str, np.ndarray, np.ndarray]] = [
        ("H5-A", "H4", h5_a, h4),
        ("H5-B", "H4", h5_b, h4),
        ("H5-A", "H5-B", h5_a, h5_b),
        ("H5-A", "M0", h5_a, m0),
        ("H5-B", "M0", h5_b, m0),
        ("H4", "M0", h4, m0),
    ]
    if e1_pred is not None:
        full_pairs.append(("E1", "H4", e1_pred, h4))

    interval_rows: list[dict[str, Any]] = compute_paired_journey_bootstrap_batch(
        actual,
        full_pairs,
        journey_ids,
        scope="entire_population",
        n_replicates=replicates,
        seed=seed,
    )

    # Common coverage A vs B + key target slices bootstrap
    slice_defs: list[tuple[str, np.ndarray, list[tuple[str, str, np.ndarray, np.ndarray]]]] = [
        (
            "common_weather_coverage",
            (~fog_a_missing) & (~fog_b_missing),
            [
                ("H5-A", "H4", h5_a, h4),
                ("H5-B", "H4", h5_b, h4),
                ("H5-A", "H5-B", h5_a, h5_b),
            ],
        ),
        (
            "fog_a_positive",
            (fog_a.fillna(-1).to_numpy(dtype=np.int16) == 1),
            [("H5-A", "H4", h5_a, h4), ("H5-B", "H4", h5_b, h4)],
        ),
        (
            "fog_b_positive",
            (fog_b.fillna(-1).to_numpy(dtype=np.int16) > 0),
            [("H5-A", "H4", h5_a, h4), ("H5-B", "H4", h5_b, h4)],
        ),
        (
            "scheduled_duration_ge_240",
            duration_min >= 240.0,
            [("H5-A", "H4", h5_a, h4), ("H5-B", "H4", h5_b, h4), ("H5-A", "H5-B", h5_a, h5_b)],
        ),
    ]
    for scope_name, sel_mask, comp_list in slice_defs:
        if int(np.count_nonzero(sel_mask)) > 0:
            sliced_comps = [(cn, rn, cp[sel_mask], rp[sel_mask]) for cn, rn, cp, rp in comp_list]
            interval_rows.extend(
                compute_paired_journey_bootstrap_batch(
                    actual[sel_mask],
                    sliced_comps,
                    journey_ids[sel_mask],
                    scope=scope_name,
                    n_replicates=replicates,
                    seed=seed,
                )
            )
    intervals_df = pd.DataFrame(interval_rows)

    daily_df, daily_summary = compute_daily_sensitivity(
        actual=actual,
        m0=m0,
        h4=h4,
        h5_a=h5_a,
        h5_b=h5_b,
        fog_a=fog_a,
        fog_b=fog_b,
        journey_ids=journey_ids,
        train_nos=train_nos,
        pred_dates=pred_dates,
        e1=e1_pred,
    )

    # 11. End-of-run H4 integrity recheck before publishing
    h4_end = verify_h4_artifacts(
        h4_dir,
        expected_manifest_sha256=h4_start["manifest_sha256"],
    )
    if h4_end["tables"] != h4_start["tables"]:
        raise ContractError("H4 lookup tables changed during evaluation run!")

    input_audit = {
        "contract": CONTRACT_VERSION,
        "release": RELEASE_NAME,
        "run_id": run_id,
        "stage": STAGE_NAME,
        "mode": mode,
        "audited_at_utc": utc_now_iso(),
        "lineage": lineage,
        "h4_verified_start": h4_start,
        "h4_verified_end_unchanged": True,
        "inputs_verified_files": inputs_info["verified_files"],
        "predictions_verified_files": predictions_info["verified_files"],
        "targets_verified_files": target_files_audit,
        "population": {
            "rows": n_rows,
            "journeys": n_journeys,
            "trains": n_trains,
            "distinct_prediction_dates_ist": n_dates,
            "target_partitions": len(target_paths),
        },
        "identity_checks": {
            "sample_id_bijection_passed": True,
            "m0_max_abs_diff": m0_max_diff,
            "target_sign_max_abs_diff": sign_max_diff,
            "delay_bucket_exact_match": True,
            "duration_bucket_exact_match": True,
            "honest_eligibility_passed": True,
            "h5_a_fallback_max_abs_diff": fb_a_max_diff,
            "h5_b_fallback_max_abs_diff": fb_b_max_diff,
        },
        "benchmark_parity": {
            "all_passed": benchmark_all_passed,
            "checks": bench_checks,
        },
        "stage3c_e1_audit": e1_audit,
        "metar_audit": metar_audit,
    }

    recommendation = synthesize_recommendation(
        leaderboard=leaderboard_df,
        intervals=intervals_df,
        subgroups=subgroups_df,
        regression_summary=regression_summary,
        daily_summary=daily_summary,
        activation_summary=activation_summary,
        benchmark_checks_passed=benchmark_all_passed,
    )

    # 12. Publish via unique temporary sibling directory, reload & reconcile, write manifest last, rename atomically
    tmp_dir: Path | None = None
    try:
        tmp_dir = make_temp_sibling_dir(output_dir)

        write_json_strict(tmp_dir / "input_audit.json", input_audit)
        leaderboard_df.to_csv(tmp_dir / "leaderboard.csv", index=False)
        subgroups_df.to_csv(tmp_dir / "subgroup_metrics.csv", index=False)
        per_train_df.to_csv(tmp_dir / "per_train.csv", index=False)
        regressions_df.to_csv(tmp_dir / "regressions.csv", index=False)
        activation_df.to_csv(tmp_dir / "activation.csv", index=False)
        intervals_df.to_csv(tmp_dir / "intervals.csv", index=False)
        daily_df.to_csv(tmp_dir / "daily_sensitivity.csv", index=False)

        # Independent reload & reconciliation check on written CSVs
        reconciliation = reload_and_reconcile(
            stage_dir=tmp_dir,
            has_e1=e1_pred is not None,
        )

        # Generate concise plots
        plot_rel_paths = generate_plots(
            plots_dir=tmp_dir / "plots",
            leaderboard=leaderboard_df,
            intervals=intervals_df,
            subgroups=subgroups_df,
            daily=daily_df,
        )

        # Render report.md & summary.json
        report_text = render_report_md(
            input_audit=input_audit,
            leaderboard=leaderboard_df,
            intervals=intervals_df,
            subgroups=subgroups_df,
            regressions=regressions_df,
            regression_summary=regression_summary,
            activation_summary=activation_summary,
            daily=daily_df,
            daily_summary=daily_summary,
            reconciliation=reconciliation,
            recommendation=recommendation,
            e1_audit=e1_audit,
            metar_audit=metar_audit,
        )
        (tmp_dir / "report.md").write_text(report_text, encoding="utf-8")

        lb_summary = {
            str(r["model"]): {
                "rank": None if pd.isna(r["rank"]) else int(r["rank"]),
                "role": str(r["role"]),
                "pair_mae": float(r["pair_mae"]),
                "journey_mae": float(r["journey_mae"]),
                "train_mae": float(r["train_mae"]),
                "rmse": float(r["rmse"]),
                "bias": float(r["bias"]),
                "p50_ae": float(r["p50_ae"]),
                "p90_ae": float(r["p90_ae"]),
                "p95_ae": float(r["p95_ae"]),
                "p99_ae": float(r["p99_ae"]),
                "within_5_min": float(r["within_5_min"]),
                "within_10_min": float(r["within_10_min"]),
                "within_15_min": float(r["within_15_min"]),
                "within_30_min": float(r["within_30_min"]),
                "underpred_gt_15_min": float(r["underpred_gt_15_min"]),
                "underpred_gt_30_min": float(r["underpred_gt_30_min"]),
                "underpred_gt_60_min": float(r["underpred_gt_60_min"]),
                "gain_vs_h4_min": float(r["gain_vs_h4_min"]),
                "gain_vs_h4_sec": float(r["gain_vs_h4_sec"]),
                "gain_vs_h4_pct": None if pd.isna(r["gain_vs_h4_pct"]) else float(r["gain_vs_h4_pct"]),
            }
            for _, r in leaderboard_df.iterrows()
        }

        summary_payload = {
            "contract": CONTRACT_VERSION,
            "release": RELEASE_NAME,
            "run_id": run_id,
            "stage": STAGE_NAME,
            "mode": mode,
            "population": input_audit["population"],
            "benchmark_parity_passed": benchmark_all_passed,
            "reconciliation": reconciliation,
            "leaderboard": lb_summary,
            "activation": activation_summary,
            "regressions": regression_summary,
            "daily_sensitivity": daily_summary,
            "stage3c_e1": e1_audit,
            "metar": metar_audit,
            "recommendation": recommendation,
        }
        write_json_strict(tmp_dir / "summary.json", summary_payload)

        finished_utc = utc_now_iso()
        elapsed_sec = round(time.perf_counter() - t0, 3)

        table_row_counts = {
            "leaderboard.csv": int(len(leaderboard_df)),
            "subgroup_metrics.csv": int(len(subgroups_df)),
            "per_train.csv": int(len(per_train_df)),
            "regressions.csv": int(len(regressions_df)),
            "activation.csv": int(len(activation_df)),
            "intervals.csv": int(len(intervals_df)),
            "daily_sensitivity.csv": int(len(daily_df)),
        }
        published_rel_paths = [
            "input_audit.json",
            "leaderboard.csv",
            "subgroup_metrics.csv",
            "per_train.csv",
            "regressions.csv",
            "activation.csv",
            "intervals.csv",
            "daily_sensitivity.csv",
            "report.md",
            "summary.json",
            *plot_rel_paths,
        ]
        file_entries = build_file_entries(tmp_dir, published_rel_paths, row_counts=table_row_counts)

        manifest_payload = {
            "status": "complete",
            "contract": CONTRACT_VERSION,
            "release": RELEASE_NAME,
            "run_id": run_id,
            "stage": STAGE_NAME,
            "data_id": lineage["data_id"],
            "h4_manifest_sha256": h4_start["manifest_sha256"],
            "upstream": upstream_map,
            "files": file_entries,
            "config": config_payload,
            "provenance": {
                "inputs_dir": str(inputs_dir),
                "predictions_dir": str(predictions_dir),
                "targets_dir": str(targets_dir),
                "h4_dir": str(h4_dir),
                "stage3c_comparison_path": str(stage3c_comparison_path.resolve()) if stage3c_comparison_path else None,
                "benchmark_parity_passed": benchmark_all_passed,
                "reconciliation_passed": reconciliation["all_reconciliations_passed"],
            },
            "versions": collect_versions(),
            "started_at_utc": started_utc,
            "finished_at_utc": finished_utc,
            "resources": {
                "elapsed_seconds": elapsed_sec,
                "peak_rss_mb": get_peak_rss_mb(),
            },
        }
        # Write manifest LAST inside temp sibling dir before atomic rename
        manifest_sha = write_json_strict(tmp_dir / "manifest.json", manifest_payload)

        # Verify reread of manifest and all listed files before atomic rename
        for entry in file_entries:
            fp = tmp_dir / entry["path"]
            if sha256_file(fp) != entry["sha256"]:
                raise ContractError(f"Pre-publish reread hash mismatch for {entry['path']}")
        if sha256_file(tmp_dir / "manifest.json") != manifest_sha:
            raise ContractError("Pre-publish reread hash mismatch for manifest.json")

        atomic_publish_dir(tmp_dir, output_dir)
        tmp_dir = None  # Successfully renamed

        # Package compact local review ZIP alongside published directory (no raw rows, datasets, secrets, or binaries)
        zip_info = build_review_zip(
            stage_dir=output_dir,
            zip_dest_path=review_zip_path,
            included_rel_paths=published_rel_paths,
            manifest_rel_path="manifest.json",
        )

        return {
            "reused": False,
            "output_dir": str(output_dir),
            "manifest_path": str(output_dir / "manifest.json"),
            "manifest_sha256": manifest_sha,
            "review_zip": zip_info,
            "benchmark_parity_passed": benchmark_all_passed,
            "recommendation": recommendation,
            "elapsed_seconds": elapsed_sec,
            "peak_rss_mb": manifest_payload["resources"]["peak_rss_mb"],
        }
    finally:
        cleanup_temp_dir(tmp_dir)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fog Mode H5-v1 Agent 4 Validation Evaluator"
    )
    parser.add_argument("--inputs-dir", type=Path, default=DEFAULT_INPUTS_DIR)
    parser.add_argument("--predictions-dir", type=Path, default=DEFAULT_PREDICTIONS_DIR)
    parser.add_argument("--targets-dir", type=Path, default=DEFAULT_TARGETS_DIR)
    parser.add_argument("--h4-dir", type=Path, default=DEFAULT_H4_DIR)
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument(
        "--stage3c-comparison",
        type=Path,
        default=DEFAULT_STAGE3C_COMPARISON,
        help="Optional Stage 3C comparison.parquet for E1 reference parity (pass 'none' to disable).",
    )
    parser.add_argument("--metar-validation-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_EVALUATION_DIR)
    parser.add_argument("--review-zip", type=Path, default=None)
    parser.add_argument("--run-id", type=str, default=DEFAULT_RUN_ID)
    parser.add_argument("--mode", choices=("production", "fixture"), default="production")
    parser.add_argument("--replicates", type=int, default=DEFAULT_BOOTSTRAP_REPLICATES)
    parser.add_argument("--seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    comp_path = None if str(args.stage3c_comparison).lower() == "none" else args.stage3c_comparison
    art_dir = args.artifacts_dir if args.artifacts_dir is not None and args.artifacts_dir.exists() else None
    result = run_evaluation(
        inputs_dir=args.inputs_dir,
        predictions_dir=args.predictions_dir,
        targets_dir=args.targets_dir,
        h4_dir=args.h4_dir,
        output_dir=args.output_dir,
        review_zip_path=args.review_zip,
        artifacts_dir=art_dir,
        stage3c_comparison_path=comp_path,
        metar_validation_path=args.metar_validation_path,
        run_id=args.run_id,
        mode=args.mode,
        replicates=args.replicates,
        seed=args.seed,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
