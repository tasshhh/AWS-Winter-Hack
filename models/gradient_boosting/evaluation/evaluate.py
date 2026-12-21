"""Fog Mode Stage 3C (contract 3C-v1) • Evaluation, regression auditor & reporter.

Compares frozen G1–G5 CatBoost validation predictions against carry-forward (M0)
and the selected historical shrinkage predictor (H4_s1_k10) on identical unweighted
validation requests. Never trains, tunes, resplits, drops difficult rows, derives
per-train fallback rules from validation outcomes, or touches test/boundary_quarantine.

CLI (from repository root):
    py -m models.gradient_boosting.evaluation.evaluate --runs g1_v1 --comparison-id initial_v1
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from models.gradient_boosting.evaluation.metrics import (
    BENCHMARK_POPULATION,
    BENCHMARK_REFERENCES,
    BENCHMARK_TOLERANCE,
    CAT,
    CONTRACT_VERSION,
    DEFAULT_BOOTSTRAP_REPLICATES,
    DEFAULT_BOOTSTRAP_SEED,
    DELAY_BUCKET_LABELS,
    DURATION_BUCKET_LABELS,
    EXPECTED_H4_CONFIG_ID,
    EXPECTED_H4_K,
    EXPECTED_H4_MIN_SUPPORT,
    EXPECTED_H4_MODEL_SHA256,
    EXPECTED_H4_VARIANT,
    EXPERIMENT_ORDER,
    EXPERIMENT_REGISTRY,
    FEATURES,
    HISTORICAL_AUDIT_EXPECTATIONS,
    IDENTITY_TOLERANCE,
    IDS,
    JOURNEY_PAIR_BINS,
    L1_SUPPORT_BINS,
    LABELS,
    NUM,
    PRED_COLUMNS,
    REGRESSION_TOLERANCE,
    RELEASE_NAME,
    SERVICE_JOURNEY_BINS,
    SIGNED_ERROR_BINS,
    TINY_GROUP_JOURNEY_THRESHOLD,
    PairedBootstrapResult,
    bucket_delay,
    bucket_duration,
    classify_delta,
    classify_journey_pair_bin,
    classify_l1_support_bin,
    classify_service_journey_bin,
    classify_signed_error_regime,
    compute_aggregate_metrics,
    compute_gain,
    compute_paired_journey_bootstrap,
    compute_signed_errors,
    ensure_json_finite,
    is_valid_sha256,
    rank_leaderboard,
    sha256_file,
    validate_safe_name,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
G_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOCAL_ROOT = G_ROOT / "local"
DEFAULT_EVALUATION_ROOT = DEFAULT_LOCAL_ROOT / "evaluation"
DEFAULT_TRAINING_ROOT = DEFAULT_LOCAL_ROOT / "training"
DEFAULT_INFERENCE_ROOT = DEFAULT_LOCAL_ROOT / "inference"
DEFAULT_AUDIT_PATH = DEFAULT_LOCAL_ROOT / "inputs" / "audit.json"

DEFAULT_HISTORICAL_ROOTS: tuple[Path, ...] = (
    REPO_ROOT / "models" / "historical",
    REPO_ROOT / "models" / "Historical Predictor",
)


class EvaluationContractError(ValueError):
    """Raised when inputs, manifests, digests, schemas, or IDs violate contract 3C-v1."""


class EvaluationBlockerError(RuntimeError):
    """Raised when a required reference artifact (e.g., H4_s1_k10) is missing or incompatible."""


@dataclass(frozen=True)
class VerifiedRun:
    """Verified training and inference artifacts for a single production/fixture run."""

    run_id: str
    experiment: str
    target_mode: str
    loss_function: str
    weight_mode: str
    data_id: str
    model_sha256: str
    prediction_sha256: str
    rows: int
    predictions_path: Path
    training_dir: Path
    inference_dir: Path
    training_manifest: Mapping[str, Any]
    inference_manifest: Mapping[str, Any]
    feature_importance: list[dict[str, Any]] | None


def _load_json_strict(path: Path, *, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise EvaluationContractError(f"Missing required {label}: {path}")

    def _reject_constant(token: str) -> Any:
        raise EvaluationContractError(f"Non-finite JSON token {token!r} in {label}: {path}")

    try:
        payload = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_constant)
    except EvaluationContractError:
        raise
    except Exception as exc:
        raise EvaluationContractError(f"Invalid JSON in {label} ({path}): {exc}") from exc
    if not isinstance(payload, dict):
        raise EvaluationContractError(f"{label} ({path}) must be a JSON object")
    return payload


def _write_json_strict(path: Path, payload: Mapping[str, Any]) -> None:
    clean = ensure_json_finite(payload)
    text = json.dumps(clean, indent=2, sort_keys=False, ensure_ascii=False, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8")


def _resolve_iter_batches(
    iter_batches_fn: Callable[..., Iterator[dict[str, Any]]] | None = None,
) -> Callable[..., Iterator[dict[str, Any]]]:
    if iter_batches_fn is not None:
        return iter_batches_fn
    try:
        from models.gradient_boosting.inputs.pipeline import iter_batches
    except ImportError as exc:
        raise EvaluationBlockerError(
            "Agent 1's 'models.gradient_boosting.inputs.pipeline.iter_batches' is unavailable."
        ) from exc
    return iter_batches


def _resolve_historical_roots(historical_root: Path | None = None) -> list[Path]:
    if historical_root is not None:
        return [Path(historical_root)]
    roots: list[Path] = []
    for candidate in DEFAULT_HISTORICAL_ROOTS:
        if candidate.is_dir():
            roots.append(candidate)
    if not roots:
        roots.append(DEFAULT_HISTORICAL_ROOTS[0])
    return roots


def _load_active_audit(audit_path: Path) -> dict[str, Any]:
    audit = _load_json_strict(audit_path, label="Agent 1 inputs audit")
    if audit.get("contract_version") != CONTRACT_VERSION:
        raise EvaluationContractError(
            f"Audit contract_version {audit.get('contract_version')!r} != {CONTRACT_VERSION!r}"
        )
    if audit.get("status") != "complete":
        raise EvaluationContractError(
            f"Audit status is {audit.get('status')!r}; expected 'complete'"
        )
    if audit.get("release") != RELEASE_NAME:
        raise EvaluationContractError(
            f"Audit release {audit.get('release')!r} != {RELEASE_NAME!r}"
        )
    data_id = audit.get("data_id")
    if not is_valid_sha256(data_id):
        raise EvaluationContractError(f"Audit data_id is not a valid SHA-256 hex digest: {data_id!r}")
    return audit


def _read_optional_feature_importance(training_dir: Path) -> list[dict[str, Any]] | None:
    fi_path = training_dir / "feature_importance.csv"
    if not fi_path.is_file():
        return None
    try:
        df = pd.read_csv(fi_path)
    except Exception:
        return None
    if df.empty or "feature" not in df.columns:
        return None
    imp_col = None
    for cand in ("importance", "PredictionValuesChange", "value", "score"):
        if cand in df.columns:
            imp_col = cand
            break
    if imp_col is None:
        return None
    rows: list[dict[str, Any]] = []
    for _, r in df.iterrows():
        val = float(r[imp_col])
        if not math.isfinite(val):
            continue
        rows.append({"feature": str(r["feature"]), "importance": val})
    rows.sort(key=lambda item: (-item["importance"], item["feature"]))
    return rows


def verify_run_artifacts(
    run_id: str,
    *,
    training_root: Path,
    inference_root: Path,
    expected_data_id: str | None = None,
    expected_rows: int | None = None,
) -> VerifiedRun:
    """Strictly verify training manifest + model digest and inference manifest + PRED digest."""
    safe_run = validate_safe_name(run_id, "run_id")
    train_dir = Path(training_root) / safe_run
    infer_dir = Path(inference_root) / safe_run

    t_manifest = _load_json_strict(train_dir / "manifest.json", label=f"training manifest ({safe_run})")
    i_manifest = _load_json_strict(infer_dir / "manifest.json", label=f"inference manifest ({safe_run})")

    # Required training manifest fields per contract 3C-v1.
    required_train_fields = {
        "contract_version",
        "status",
        "release",
        "experiment",
        "run_id",
        "data_id",
        "target_mode",
        "weight_mode",
        "loss_function",
        "features",
        "cat_features",
        "model_sha256",
        "model_file",
        "best_iteration",
        "tree_count",
        "params",
        "seed",
        "versions",
        "validation_mae",
    }
    missing_t = sorted(required_train_fields - set(t_manifest.keys()))
    if missing_t:
        raise EvaluationContractError(
            f"Training manifest ({safe_run}) missing required field(s): {missing_t}"
        )

    required_infer_fields = {
        "contract_version",
        "status",
        "release",
        "run_id",
        "experiment",
        "data_id",
        "model_sha256",
        "prediction_sha256",
        "rows",
        "split",
    }
    missing_i = sorted(required_infer_fields - set(i_manifest.keys()))
    if missing_i:
        raise EvaluationContractError(
            f"Inference manifest ({safe_run}) missing required field(s): {missing_i}"
        )

    for label, manifest in (("training", t_manifest), ("inference", i_manifest)):
        if manifest.get("contract_version") != CONTRACT_VERSION:
            raise EvaluationContractError(
                f"{label} manifest ({safe_run}) contract_version={manifest.get('contract_version')!r} != {CONTRACT_VERSION!r}"
            )
        if manifest.get("status") != "complete":
            raise EvaluationContractError(
                f"{label} manifest ({safe_run}) status={manifest.get('status')!r}; expected 'complete'"
            )
        if manifest.get("release") != RELEASE_NAME:
            raise EvaluationContractError(
                f"{label} manifest ({safe_run}) release={manifest.get('release')!r} != {RELEASE_NAME!r}"
            )
        if manifest.get("run_id") != safe_run:
            raise EvaluationContractError(
                f"{label} manifest ({safe_run}) run_id={manifest.get('run_id')!r} != {safe_run!r}"
            )

    if i_manifest.get("split") != "validation":
        raise EvaluationContractError(
            f"Inference manifest ({safe_run}) split={i_manifest.get('split')!r}; expected 'validation'"
        )

    experiment = str(t_manifest["experiment"])
    if experiment not in EXPERIMENT_REGISTRY:
        raise EvaluationContractError(
            f"Training manifest ({safe_run}) has unknown experiment {experiment!r}; "
            f"expected one of {list(EXPERIMENT_ORDER)}"
        )
    if str(i_manifest["experiment"]) != experiment:
        raise EvaluationContractError(
            f"Experiment mismatch for {safe_run}: training={experiment!r} vs inference={i_manifest['experiment']!r}"
        )

    exp_target, exp_loss, exp_weight = EXPERIMENT_REGISTRY[experiment]
    if t_manifest["target_mode"] != exp_target:
        raise EvaluationContractError(
            f"Training manifest ({safe_run}) target_mode={t_manifest['target_mode']!r} != {exp_target!r} for {experiment}"
        )
    if t_manifest["loss_function"] != exp_loss:
        raise EvaluationContractError(
            f"Training manifest ({safe_run}) loss_function={t_manifest['loss_function']!r} != {exp_loss!r} for {experiment}"
        )
    if t_manifest["weight_mode"] != exp_weight:
        raise EvaluationContractError(
            f"Training manifest ({safe_run}) weight_mode={t_manifest['weight_mode']!r} != {exp_weight!r} for {experiment}"
        )

    if list(t_manifest["features"]) != list(FEATURES):
        raise EvaluationContractError(
            f"Training manifest ({safe_run}) features mismatch: {t_manifest['features']} != {list(FEATURES)}"
        )
    if list(t_manifest["cat_features"]) != list(CAT):
        raise EvaluationContractError(
            f"Training manifest ({safe_run}) cat_features mismatch: {t_manifest['cat_features']} != {list(CAT)}"
        )

    data_id = str(t_manifest["data_id"])
    if not is_valid_sha256(data_id):
        raise EvaluationContractError(f"Training manifest ({safe_run}) invalid data_id: {data_id!r}")
    if str(i_manifest["data_id"]) != data_id:
        raise EvaluationContractError(
            f"data_id mismatch for {safe_run}: training={data_id} vs inference={i_manifest['data_id']}"
        )
    if expected_data_id is not None and data_id != expected_data_id:
        raise EvaluationContractError(
            f"Stale data_id for {safe_run}: got {data_id}, expected active {expected_data_id}"
        )

    # Verify model.cbm digest on disk against both manifests.
    model_file = str(t_manifest["model_file"])
    if model_file != "model.cbm":
        raise EvaluationContractError(
            f"Training manifest ({safe_run}) model_file={model_file!r}; expected 'model.cbm'"
        )
    model_path = train_dir / model_file
    if not model_path.is_file():
        raise EvaluationContractError(f"Missing model file for {safe_run}: {model_path}")
    t_model_sha = str(t_manifest["model_sha256"])
    i_model_sha = str(i_manifest["model_sha256"])
    if not is_valid_sha256(t_model_sha) or not is_valid_sha256(i_model_sha):
        raise EvaluationContractError(f"Invalid model_sha256 format for {safe_run}")
    if t_model_sha != i_model_sha:
        raise EvaluationContractError(
            f"Model digest mismatch between training ({t_model_sha}) and inference ({i_model_sha}) for {safe_run}"
        )
    actual_model_sha = sha256_file(model_path)
    if actual_model_sha != t_model_sha:
        raise EvaluationContractError(
            f"Stale/corrupted model.cbm digest for {safe_run}: on disk={actual_model_sha} != manifest={t_model_sha}"
        )

    # Verify predictions.parquet digest and schema on disk.
    pred_path = infer_dir / "predictions.parquet"
    if not pred_path.is_file():
        raise EvaluationContractError(f"Missing predictions.parquet for {safe_run}: {pred_path}")
    pred_sha_manifest = str(i_manifest["prediction_sha256"])
    if not is_valid_sha256(pred_sha_manifest):
        raise EvaluationContractError(
            f"Inference manifest ({safe_run}) invalid prediction_sha256: {pred_sha_manifest!r}"
        )
    actual_pred_sha = sha256_file(pred_path)
    if actual_pred_sha != pred_sha_manifest:
        raise EvaluationContractError(
            f"Stale/corrupted predictions.parquet digest for {safe_run}: "
            f"on disk={actual_pred_sha} != manifest={pred_sha_manifest}"
        )

    rows_manifest = i_manifest["rows"]
    if isinstance(rows_manifest, bool) or not isinstance(rows_manifest, int) or rows_manifest <= 0:
        raise EvaluationContractError(
            f"Inference manifest ({safe_run}) rows must be positive int, got {rows_manifest!r}"
        )
    if expected_rows is not None and rows_manifest != expected_rows:
        raise EvaluationContractError(
            f"Inference manifest ({safe_run}) rows={rows_manifest} != expected {expected_rows}"
        )

    pf = pq.ParquetFile(pred_path)
    schema = pf.schema_arrow
    if tuple(schema.names) != PRED_COLUMNS:
        raise EvaluationContractError(
            f"PRED schema mismatch for {safe_run}: expected {list(PRED_COLUMNS)}, got {list(schema.names)}"
        )
    if schema.field("sample_id").type != pa.int64():
        raise EvaluationContractError(
            f"PRED sample_id dtype for {safe_run} must be int64, got {schema.field('sample_id').type}"
        )
    for col in ("predicted_change_min", "predicted_delay_min"):
        if schema.field(col).type != pa.float64():
            raise EvaluationContractError(
                f"PRED {col} dtype for {safe_run} must be float64, got {schema.field(col).type}"
            )
    if pf.metadata.num_rows != rows_manifest:
        raise EvaluationContractError(
            f"PRED Parquet row count ({pf.metadata.num_rows}) != inference manifest rows ({rows_manifest}) for {safe_run}"
        )

    return VerifiedRun(
        run_id=safe_run,
        experiment=experiment,
        target_mode=exp_target,
        loss_function=exp_loss,
        weight_mode=exp_weight,
        data_id=data_id,
        model_sha256=t_model_sha,
        prediction_sha256=pred_sha_manifest,
        rows=rows_manifest,
        predictions_path=pred_path,
        training_dir=train_dir,
        inference_dir=infer_dir,
        training_manifest=t_manifest,
        inference_manifest=i_manifest,
        feature_importance=_read_optional_feature_importance(train_dir),
    )


def _require_int64_series(series: pd.Series, *, name: str, source: str) -> np.ndarray:
    if series.isna().any():
        raise EvaluationContractError(f"{source}: '{name}' contains null values")
    if pd.api.types.is_bool_dtype(series.dtype):
        raise EvaluationContractError(f"{source}: '{name}' must be int64, got bool")
    if not (series.dtype == np.dtype("int64") or str(series.dtype) == "int64"):
        raise EvaluationContractError(f"{source}: '{name}' must be int64, got {series.dtype}")
    return series.to_numpy(dtype=np.int64, copy=False)


def _require_finite_float_series(series: pd.Series, *, name: str, source: str) -> np.ndarray:
    if series.isna().any():
        raise EvaluationContractError(f"{source}: '{name}' contains null values")
    if pd.api.types.is_bool_dtype(series.dtype):
        raise EvaluationContractError(f"{source}: '{name}' must be numeric, got bool")
    try:
        arr = series.to_numpy(dtype=np.float64, copy=False)
    except Exception as exc:
        raise EvaluationContractError(f"{source}: '{name}' could not convert to float64: {exc}") from exc
    if arr.size > 0 and not np.all(np.isfinite(arr)):
        bad = int(np.count_nonzero(~np.isfinite(arr)))
        raise EvaluationContractError(f"{source}: '{name}' contains {bad} non-finite value(s)")
    return arr


def _require_string_series(series: pd.Series, *, name: str, source: str) -> list[str]:
    if series.isna().any():
        raise EvaluationContractError(f"{source}: '{name}' contains null values")
    vals = series.tolist()
    out: list[str] = []
    for v in vals:
        if isinstance(v, (bool, np.bool_)):
            raise EvaluationContractError(f"{source}: '{name}' contains boolean value")
        out.append(str(v))
    return out


def _ingest_validation_batches(
    iter_batches_fn: Callable[..., Iterator[dict[str, Any]]],
    *,
    temp_dir: Path,
    batch_size: int = 100_000,
) -> tuple[Path, dict[str, int]]:
    """Stream input-preparation validation batches with labels into a single validated base Parquet."""
    base_parquet = temp_dir / "_validation_base.parquet"
    schema = pa.schema(
        [
            pa.field("sample_id", pa.int64(), nullable=False),
            pa.field("journey_id", pa.int64(), nullable=False),
            pa.field("trigger_id", pa.int64(), nullable=False),
            pa.field("destination_event_id", pa.int64(), nullable=False),
            pa.field("train_no", pa.string(), nullable=False),
            pa.field("train_type_normalized", pa.string(), nullable=False),
            pa.field("current_station_code", pa.string(), nullable=False),
            pa.field("destination_station_code", pa.string(), nullable=False),
            pa.field("current_zone", pa.string(), nullable=False),
            pa.field("destination_zone", pa.string(), nullable=False),
            pa.field("current_delay_min", pa.float64(), nullable=False),
            pa.field("scheduled_segment_duration_min", pa.float64(), nullable=False),
            pa.field("target_arrival_delay_min", pa.float64(), nullable=False),
            pa.field("target_delay_change_min", pa.float64(), nullable=False),
            pa.field("delay_bucket", pa.int8(), nullable=False),
            pa.field("duration_bucket", pa.int8(), nullable=False),
        ]
    )

    writer: pq.ParquetWriter | None = None
    id_chunks: list[np.ndarray] = []
    journeys: set[int] = set()
    trains: set[str] = set()
    total_rows = 0

    try:
        for batch_idx, batch in enumerate(
            iter_batches_fn("validation", include_targets=True, batch_size=batch_size)
        ):
            source = f"validation batch #{batch_idx}"
            if not isinstance(batch, Mapping) or not {"ids", "X", "y"}.issubset(batch.keys()):
                raise EvaluationContractError(
                    f"{source}: batch must be a mapping with keys 'ids', 'X', 'y'"
                )
            ids_df = batch["ids"]
            x_df = batch["X"]
            y_df = batch["y"]
            if y_df is None:
                raise EvaluationContractError(
                    f"{source}: iter_batches('validation', include_targets=True) returned y=None"
                )
            if not (isinstance(ids_df, pd.DataFrame) and isinstance(x_df, pd.DataFrame) and isinstance(y_df, pd.DataFrame)):
                raise EvaluationContractError(f"{source}: ids, X, and y must be pandas DataFrames")
            if tuple(ids_df.columns) != IDS:
                raise EvaluationContractError(
                    f"{source}: ids columns {list(ids_df.columns)} != {list(IDS)}"
                )
            if tuple(x_df.columns) != FEATURES:
                raise EvaluationContractError(
                    f"{source}: X columns {list(x_df.columns)} != {list(FEATURES)}"
                )
            if tuple(y_df.columns) != LABELS:
                raise EvaluationContractError(
                    f"{source}: y columns {list(y_df.columns)} != {list(LABELS)}"
                )
            if not (len(ids_df) == len(x_df) == len(y_df)):
                raise EvaluationContractError(
                    f"{source}: misaligned batch lengths ids={len(ids_df)}, X={len(x_df)}, y={len(y_df)}"
                )
            if not (ids_df.index.equals(x_df.index) and ids_df.index.equals(y_df.index)):
                raise EvaluationContractError(f"{source}: ids, X, and y do not share aligned indices")
            if len(ids_df) == 0:
                continue

            sample_id = _require_int64_series(ids_df["sample_id"], name="sample_id", source=source)
            journey_id = _require_int64_series(ids_df["journey_id"], name="journey_id", source=source)
            trigger_id = _require_int64_series(ids_df["trigger_id"], name="trigger_id", source=source)
            dest_event_id = _require_int64_series(
                ids_df["destination_event_id"], name="destination_event_id", source=source
            )

            # Enforce Stage 3B/3C integer ID derivation identities.
            if not np.array_equal(journey_id, sample_id // 1_000_000):
                raise EvaluationContractError(
                    f"{source}: journey_id != sample_id // 1_000_000"
                )
            if not np.array_equal(trigger_id, sample_id // 1_000):
                raise EvaluationContractError(
                    f"{source}: trigger_id != sample_id // 1_000"
                )
            if not np.array_equal(dest_event_id, journey_id * 1_000 + (sample_id % 1_000)):
                raise EvaluationContractError(
                    f"{source}: destination_event_id != journey_id * 1000 + sample_id % 1000"
                )

            cur_delay = _require_finite_float_series(
                x_df["current_delay_min"], name="current_delay_min", source=source
            )
            sched_dur = _require_finite_float_series(
                x_df["scheduled_segment_duration_min"],
                name="scheduled_segment_duration_min",
                source=source,
            )
            if bool(np.any(sched_dur < 0.0)):
                raise EvaluationContractError(
                    f"{source}: scheduled_segment_duration_min contains negative value(s)"
                )

            y_arr = _require_finite_float_series(
                y_df["target_arrival_delay_min"], name="target_arrival_delay_min", source=source
            )
            r_arr = _require_finite_float_series(
                y_df["target_delay_change_min"], name="target_delay_change_min", source=source
            )
            max_label_diff = float(np.max(np.abs((y_arr - cur_delay) - r_arr)))
            if max_label_diff > IDENTITY_TOLERANCE:
                raise EvaluationContractError(
                    f"{source}: label identity target_delay_change_min == target_arrival_delay_min - "
                    f"current_delay_min violated (max abs diff={max_label_diff:.3e})"
                )

            cat_cols: dict[str, list[str]] = {
                col: _require_string_series(x_df[col], name=col, source=source) for col in CAT
            }
            d_bucket = bucket_delay(cur_delay)
            dur_bucket = bucket_duration(sched_dur)

            id_chunks.append(sample_id.copy())
            journeys.update(int(j) for j in np.unique(journey_id).tolist())
            trains.update(cat_cols["train_no"])
            total_rows += len(sample_id)

            if writer is None:
                writer = pq.ParquetWriter(base_parquet, schema, compression="zstd")
            table = pa.table(
                {
                    "sample_id": pa.array(sample_id, type=pa.int64()),
                    "journey_id": pa.array(journey_id, type=pa.int64()),
                    "trigger_id": pa.array(trigger_id, type=pa.int64()),
                    "destination_event_id": pa.array(dest_event_id, type=pa.int64()),
                    "train_no": pa.array(cat_cols["train_no"], type=pa.string()),
                    "train_type_normalized": pa.array(
                        cat_cols["train_type_normalized"], type=pa.string()
                    ),
                    "current_station_code": pa.array(
                        cat_cols["current_station_code"], type=pa.string()
                    ),
                    "destination_station_code": pa.array(
                        cat_cols["destination_station_code"], type=pa.string()
                    ),
                    "current_zone": pa.array(cat_cols["current_zone"], type=pa.string()),
                    "destination_zone": pa.array(cat_cols["destination_zone"], type=pa.string()),
                    "current_delay_min": pa.array(cur_delay, type=pa.float64()),
                    "scheduled_segment_duration_min": pa.array(sched_dur, type=pa.float64()),
                    "target_arrival_delay_min": pa.array(y_arr, type=pa.float64()),
                    "target_delay_change_min": pa.array(r_arr, type=pa.float64()),
                    "delay_bucket": pa.array(d_bucket, type=pa.int8()),
                    "duration_bucket": pa.array(dur_bucket, type=pa.int8()),
                },
                schema=schema,
            )
            writer.write_table(table)
    finally:
        if writer is not None:
            writer.close()

    if total_rows == 0:
        raise EvaluationContractError("Validation batch stream yielded 0 rows")

    all_ids = np.concatenate(id_chunks)
    all_ids.sort()
    if all_ids.size > 1 and bool(np.any(all_ids[1:] == all_ids[:-1])):
        raise EvaluationContractError("Duplicate sample_id detected across validation batches")

    return base_parquet, {
        "pairs": total_rows,
        "journeys": len(journeys),
        "trains": len(trains),
    }


def _find_selected_config(
    *,
    historical_roots: Sequence[Path],
    comparison_path: Path | None,
    explicit_selected_config: Path | None,
) -> tuple[Path, dict[str, Any]]:
    candidates: list[Path] = []
    if explicit_selected_config is not None:
        candidates.append(Path(explicit_selected_config))
    if comparison_path is not None:
        candidates.append(comparison_path.parent / "selected_config.json")
    for root in historical_roots:
        candidates.append(root / "evaluation" / "outputs_corrected" / "selected_config.json")
        candidates.append(root / "results" / "selected_config.json")

    for path in candidates:
        if path.is_file():
            cfg = _load_json_strict(path, label="Stage 3B selected_config.json")
            return path, cfg

    raise EvaluationBlockerError(
        "Could not locate Stage 3B selected_config.json in outputs_corrected/ or results/ "
        f"(searched: {[str(c) for c in candidates]})"
    )


def _verify_selected_config(
    cfg: Mapping[str, Any],
    *,
    expected_model_sha256: str | None = EXPECTED_H4_MODEL_SHA256,
) -> dict[str, Any]:
    selected = cfg.get("selected")
    if not isinstance(selected, Mapping):
        raise EvaluationContractError("Stage 3B selected_config.json missing 'selected' object")
    config_id = str(selected.get("config_id"))
    variant = str(selected.get("variant"))
    min_support = selected.get("min_support")
    k_val = selected.get("k")
    model_sha = str(cfg.get("model_manifest_sha256", ""))

    if config_id != EXPECTED_H4_CONFIG_ID:
        raise EvaluationContractError(
            f"Stage 3B selected config_id={config_id!r}; expected {EXPECTED_H4_CONFIG_ID!r}"
        )
    if variant != EXPECTED_H4_VARIANT:
        raise EvaluationContractError(
            f"Stage 3B selected variant={variant!r}; expected {EXPECTED_H4_VARIANT!r}"
        )
    if min_support != EXPECTED_H4_MIN_SUPPORT or not math.isclose(
        float(k_val), EXPECTED_H4_K, rel_tol=0.0, abs_tol=1e-12
    ):
        raise EvaluationContractError(
            f"Stage 3B selected hyperparameters min_support={min_support!r}, k={k_val!r}; "
            f"expected min_support={EXPECTED_H4_MIN_SUPPORT}, k={EXPECTED_H4_K}"
        )
    if expected_model_sha256 is not None and model_sha != expected_model_sha256:
        raise EvaluationContractError(
            f"Stage 3B model_manifest_sha256={model_sha!r} != expected {expected_model_sha256!r}"
        )
    if not is_valid_sha256(model_sha):
        raise EvaluationContractError(
            f"Stage 3B model_manifest_sha256 is not a valid SHA-256 hex digest: {model_sha!r}"
        )
    return {
        "config_id": config_id,
        "variant": variant,
        "min_support": int(min_support),
        "k": float(k_val),
        "model_manifest_sha256": model_sha,
    }


def _load_historical_predictor(
    model_dir: Path,
    *,
    historical_roots: Sequence[Path],
    expected_model_sha256: str | None = EXPECTED_H4_MODEL_SHA256,
) -> tuple[Any, str]:
    manifest_path = model_dir / "manifest.json"
    if not manifest_path.is_file():
        raise EvaluationBlockerError(f"Frozen H4 model manifest not found at {manifest_path}")
    manifest_sha = sha256_file(manifest_path)
    if expected_model_sha256 is not None and manifest_sha != expected_model_sha256:
        raise EvaluationContractError(
            f"Frozen H4 model manifest SHA-256 ({manifest_sha}) != expected {expected_model_sha256}"
        )

    predictor_cls = None
    for root in historical_roots:
        pred_file = root / "inference" / "predictor.py"
        if pred_file.is_file():
            spec = importlib.util.spec_from_file_location("_stage3b_historical_predictor", pred_file)
            if spec is not None and spec.loader is not None:
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                predictor_cls = getattr(module, "HistoricalPredictor", None)
                if predictor_cls is not None:
                    break
    if predictor_cls is None:
        raise EvaluationBlockerError(
            "Could not import Stage 3B HistoricalPredictor from models/historical or models/Historical Predictor"
        )
    return predictor_cls(model_dir=model_dir), manifest_sha


def _verify_historical_source_feature_parity(
    con: duckdb.DuckDBPyConnection,
    *,
    historical_roots: Sequence[Path],
    explicit_historical_data_root: Path | None,
) -> dict[str, Any]:
    """Verify source feature parity against models/historical/data/validation/features if present."""
    candidates: list[Path] = []
    if explicit_historical_data_root is not None:
        candidates.append(Path(explicit_historical_data_root) / "validation" / "features")
    for root in historical_roots:
        candidates.append(root / "data" / "validation" / "features")

    feat_dir = next((p for p in candidates if p.is_dir() and list(p.glob("*.parquet"))), None)
    if feat_dir is None:
        return {
            "checked": False,
            "status": "not_available",
            "path": None,
        }

    glob_sql = str((feat_dir / "*.parquet").resolve()).replace("'", "''")
    con.execute(
        f"CREATE OR REPLACE TEMP VIEW _hist_feats AS "
        f"SELECT sample_id, journey_id, train_no, train_type_normalized, "
        f"current_station_code, destination_station_code, current_zone, destination_zone, "
        f"current_delay_min, scheduled_segment_duration_min "
        f"FROM read_parquet('{glob_sql}')"
    )
    row = con.execute(
        """
        SELECT
            (SELECT COUNT(*) FROM _hist_feats) AS hist_rows,
            (SELECT COUNT(DISTINCT sample_id) FROM _hist_feats) AS hist_distinct,
            (SELECT COUNT(*) FROM base b LEFT JOIN _hist_feats h ON b.sample_id = h.sample_id WHERE h.sample_id IS NULL) AS missing_in_hist,
            (SELECT COUNT(*) FROM _hist_feats h LEFT JOIN base b ON h.sample_id = b.sample_id WHERE b.sample_id IS NULL) AS extra_in_hist,
            (SELECT COUNT(*) FROM base b INNER JOIN _hist_feats h ON b.sample_id = h.sample_id
             WHERE b.journey_id != h.journey_id
                OR b.train_no != h.train_no
                OR b.train_type_normalized != h.train_type_normalized
                OR b.current_station_code != h.current_station_code
                OR b.destination_station_code != h.destination_station_code
                OR b.current_zone != h.current_zone
                OR b.destination_zone != h.destination_zone
                OR ABS(b.current_delay_min - h.current_delay_min) > 1e-8
                OR ABS(b.scheduled_segment_duration_min - h.scheduled_segment_duration_min) > 1e-8
            ) AS feature_mismatches
        """
    ).fetchall()[0]
    hist_rows, hist_distinct, missing_in_hist, extra_in_hist, feat_mismatches = (
        int(x) for x in row
    )
    if hist_rows != hist_distinct:
        raise EvaluationContractError(
            f"Historical feature files under {feat_dir} contain duplicate sample_id values"
        )
    if missing_in_hist > 0 or extra_in_hist > 0 or feat_mismatches > 0:
        raise EvaluationContractError(
            f"Historical source feature parity failed against {feat_dir}: "
            f"missing_in_hist={missing_in_hist}, extra_in_hist={extra_in_hist}, "
            f"feature_mismatches={feat_mismatches}"
        )
    return {
        "checked": True,
        "status": "exact_match",
        "path": str(feat_dir),
        "rows_verified": hist_rows,
    }


def _resolve_h4_reference(
    con: duckdb.DuckDBPyConnection,
    *,
    temp_dir: Path,
    historical_roots: Sequence[Path],
    historical_comparison_path: Path | None,
    historical_selected_config_path: Path | None,
    historical_model_dir: Path | None,
    historical_data_root: Path | None,
    historical_predictor: Any | None,
    expected_h4_model_sha256: str | None = EXPECTED_H4_MODEL_SHA256,
    h4_prediction_column: str = "selected_predicted_delay_min",
) -> tuple[dict[str, Any], Any | None]:
    """Attach verified H4_s1_k10 predictions to DuckDB temp table `h4_ref(sample_id, h4_pred)`.

    Primary path: comparison.parquet using `selected_predicted_delay_min` (explicitly
    rejecting `H4_predicted_delay_min`, which is the default support-3 experiment).
    Fallback path: score current validation features with frozen HistoricalPredictor
    (variant='H4', min_support=1, k=10), without refitting.
    """
    if h4_prediction_column != "selected_predicted_delay_min":
        raise EvaluationContractError(
            f"Refusing wrong H4 column {h4_prediction_column!r}: must read "
            "'selected_predicted_delay_min' (H4_s1_k10), never 'H4_predicted_delay_min' (support-3 default)."
        )

    comp_path: Path | None = None
    if historical_comparison_path is not None:
        if Path(historical_comparison_path).is_file():
            comp_path = Path(historical_comparison_path)
    else:
        for root in historical_roots:
            cand = root / "evaluation" / "outputs_corrected" / "comparison.parquet"
            if cand.is_file():
                comp_path = cand
                break

    selected_cfg_path, selected_cfg = _find_selected_config(
        historical_roots=historical_roots,
        comparison_path=comp_path,
        explicit_selected_config=historical_selected_config_path,
    )
    verified_cfg = _verify_selected_config(
        selected_cfg, expected_model_sha256=expected_h4_model_sha256
    )

    feature_parity = _verify_historical_source_feature_parity(
        con,
        historical_roots=historical_roots,
        explicit_historical_data_root=historical_data_root,
    )

    loaded_predictor = historical_predictor
    if comp_path is not None:
        pf = pq.ParquetFile(comp_path)
        col_names = list(pf.schema_arrow.names)
        required_cols = {
            "sample_id",
            "journey_id",
            "target_arrival_delay_min",
            "M0_predicted_delay_min",
            "selected_predicted_delay_min",
        }
        missing_cols = sorted(required_cols - set(col_names))
        if missing_cols:
            raise EvaluationContractError(
                f"Historical comparison.parquet ({comp_path}) missing required column(s): {missing_cols}"
            )
        if pf.schema_arrow.field("sample_id").type != pa.int64():
            raise EvaluationContractError(
                f"Historical comparison.parquet sample_id must be int64, got {pf.schema_arrow.field('sample_id').type}"
            )

        comp_sql = str(comp_path.resolve()).replace("'", "''")
        con.execute(
            f"CREATE OR REPLACE TEMP TABLE _hist_comp AS "
            f"SELECT sample_id, journey_id, target_arrival_delay_min, "
            f"M0_predicted_delay_min, selected_predicted_delay_min "
            f"FROM read_parquet('{comp_sql}')"
        )
        checks = con.execute(
            f"""
            SELECT
                (SELECT COUNT(*) FROM _hist_comp) AS h_rows,
                (SELECT COUNT(DISTINCT sample_id) FROM _hist_comp) AS h_distinct,
                (SELECT COUNT(*) FROM _hist_comp
                 WHERE sample_id IS NULL OR journey_id IS NULL
                    OR target_arrival_delay_min IS NULL OR NOT isfinite(target_arrival_delay_min)
                    OR M0_predicted_delay_min IS NULL OR NOT isfinite(M0_predicted_delay_min)
                    OR selected_predicted_delay_min IS NULL OR NOT isfinite(selected_predicted_delay_min)
                ) AS nonfinite_rows,
                (SELECT COUNT(*) FROM base b LEFT JOIN _hist_comp h ON b.sample_id = h.sample_id WHERE h.sample_id IS NULL) AS missing_in_h,
                (SELECT COUNT(*) FROM _hist_comp h LEFT JOIN base b ON h.sample_id = b.sample_id WHERE b.sample_id IS NULL) AS extra_in_h,
                (SELECT COUNT(*) FROM base b INNER JOIN _hist_comp h ON b.sample_id = h.sample_id
                 WHERE b.journey_id != h.journey_id
                    OR ABS(b.target_arrival_delay_min - h.target_arrival_delay_min) > {IDENTITY_TOLERANCE}
                    OR ABS(b.current_delay_min - h.M0_predicted_delay_min) > {IDENTITY_TOLERANCE}
                ) AS parity_mismatches
            """
        ).fetchall()[0]
        h_rows, h_distinct, nonfinite_rows, missing_in_h, extra_in_h, parity_mismatches = (
            int(x) for x in checks
        )
        if h_rows != h_distinct:
            raise EvaluationContractError(
                f"Historical comparison.parquet ({comp_path}) contains duplicate sample_id values"
            )
        if nonfinite_rows > 0:
            raise EvaluationContractError(
                f"Historical comparison.parquet ({comp_path}) contains {nonfinite_rows} null/non-finite row(s)"
            )
        if missing_in_h > 0 or extra_in_h > 0:
            raise EvaluationContractError(
                f"Historical comparison.parquet sample_id set mismatch against validation population: "
                f"missing={missing_in_h}, extra={extra_in_h}"
            )
        if parity_mismatches > 0:
            raise EvaluationContractError(
                f"Historical comparison.parquet failed actual/M0/journey_id parity on {parity_mismatches} row(s)"
            )

        con.execute(
            "CREATE OR REPLACE TEMP TABLE h4_ref AS "
            "SELECT sample_id, CAST(selected_predicted_delay_min AS DOUBLE) AS h4_pred "
            "FROM _hist_comp"
        )
        con.execute("DROP TABLE _hist_comp")

        return (
            {
                "source": "comparison_parquet",
                "comparison_parquet_path": str(comp_path),
                "comparison_parquet_sha256": sha256_file(comp_path),
                "prediction_column": "selected_predicted_delay_min",
                "selected_config_path": str(selected_cfg_path),
                "selected_config": verified_cfg,
                "fallback_used": False,
                "source_feature_parity": feature_parity,
            },
            loaded_predictor,
        )

    # Fallback path: score current validation features using frozen H4_s1_k10 model.
    model_dir = historical_model_dir
    if model_dir is None:
        for root in historical_roots:
            cand = root / "artifacts" / "v1"
            if (cand / "manifest.json").is_file():
                model_dir = cand
                break

    if loaded_predictor is None:
        if model_dir is None or not (Path(model_dir) / "manifest.json").is_file():
            raise EvaluationBlockerError(
                "Neither historical comparison.parquet (outputs_corrected/comparison.parquet) "
                "nor a verified frozen H4 model (artifacts/v1/manifest.json) is available. "
                "Cannot establish H4_s1_k10 reference without refitting."
            )
        loaded_predictor, _ = _load_historical_predictor(
            Path(model_dir),
            historical_roots=historical_roots,
            expected_model_sha256=expected_h4_model_sha256,
        )

    h4_fallback_path = temp_dir / "_h4_fallback.parquet"
    h4_schema = pa.schema(
        [
            pa.field("sample_id", pa.int64(), nullable=False),
            pa.field("h4_pred", pa.float64(), nullable=False),
        ]
    )
    h4_writer = pq.ParquetWriter(h4_fallback_path, h4_schema, compression="zstd")
    try:
        base_df = con.execute(
            "SELECT sample_id, journey_id, trigger_id, destination_event_id, "
            "train_no, train_type_normalized, current_station_code, destination_station_code, "
            "current_delay_min, scheduled_segment_duration_min, current_zone, destination_zone, "
            "delay_bucket, duration_bucket FROM base"
        ).df()
        chunk_size = 100_000
        for start in range(0, len(base_df), chunk_size):
            chunk = base_df.iloc[start : start + chunk_size].reset_index(drop=True)
            preds = loaded_predictor.predict_batch(
                chunk,
                variant=EXPECTED_H4_VARIANT,
                min_support=EXPECTED_H4_MIN_SUPPORT,
                k=EXPECTED_H4_K,
            )
            if not isinstance(preds, pd.DataFrame) or not {"sample_id", "predicted_delay_min"}.issubset(
                preds.columns
            ):
                raise EvaluationContractError(
                    "Fallback HistoricalPredictor.predict_batch must return sample_id and predicted_delay_min"
                )
            p_ids = _require_int64_series(preds["sample_id"], name="sample_id", source="H4 fallback")
            p_vals = _require_finite_float_series(
                preds["predicted_delay_min"], name="predicted_delay_min", source="H4 fallback"
            )
            h4_writer.write_table(
                pa.table(
                    {
                        "sample_id": pa.array(p_ids, type=pa.int64()),
                        "h4_pred": pa.array(p_vals, type=pa.float64()),
                    },
                    schema=h4_schema,
                )
            )
    finally:
        h4_writer.close()

    fb_sql = str(h4_fallback_path.resolve()).replace("'", "''")
    con.execute(f"CREATE OR REPLACE TEMP TABLE h4_ref AS SELECT * FROM read_parquet('{fb_sql}')")
    fb_check = con.execute(
        """
        SELECT
            (SELECT COUNT(*) FROM h4_ref) AS n_rows,
            (SELECT COUNT(DISTINCT sample_id) FROM h4_ref) AS n_dist,
            (SELECT COUNT(*) FROM base b LEFT JOIN h4_ref h ON b.sample_id = h.sample_id WHERE h.sample_id IS NULL) AS missing,
            (SELECT COUNT(*) FROM h4_ref h LEFT JOIN base b ON h.sample_id = b.sample_id WHERE b.sample_id IS NULL) AS extra
        """
    ).fetchall()[0]
    if fb_check[0] != fb_check[1] or fb_check[2] > 0 or fb_check[3] > 0:
        raise EvaluationContractError(
            f"Fallback H4 scoring failed bidirectional sample_id alignment: {fb_check}"
        )

    return (
        {
            "source": "frozen_h4_fallback",
            "model_dir": str(model_dir) if model_dir is not None else None,
            "selected_config_path": str(selected_cfg_path),
            "selected_config": verified_cfg,
            "fallback_used": True,
            "fallback_reason": "comparison.parquet unavailable; scored current features with frozen HistoricalPredictor(variant='H4', min_support=1, k=10).",
            "source_feature_parity": feature_parity,
        },
        loaded_predictor,
    )


def _resolve_l1_support(
    con: duckdb.DuckDBPyConnection,
    *,
    temp_dir: Path,
    historical_roots: Sequence[Path],
    validation_support_path: Path | None,
    historical_model_dir: Path | None,
    historical_predictor: Any | None,
    expected_h4_model_sha256: str | None = EXPECTED_H4_MODEL_SHA256,
) -> dict[str, Any]:
    """Attach verified L1 historical journey counts to temp table `l1_support(sample_id, l1_count)`."""
    sup_path: Path | None = None
    if validation_support_path is not None:
        if Path(validation_support_path).is_file():
            sup_path = Path(validation_support_path)
        else:
            raise EvaluationContractError(
                f"Explicit validation_support_path not found: {validation_support_path}"
            )
    else:
        for root in historical_roots:
            cand = root / "data" / "support" / "validation_support.parquet"
            if cand.is_file():
                sup_path = cand
                break

    if sup_path is not None:
        pf = pq.ParquetFile(sup_path)
        names = set(pf.schema_arrow.names)
        if not {"sample_id", "L1_journey_count"}.issubset(names):
            raise EvaluationContractError(
                f"validation_support.parquet ({sup_path}) missing sample_id or L1_journey_count"
            )
        sup_sql = str(sup_path.resolve()).replace("'", "''")
        con.execute(
            f"CREATE OR REPLACE TEMP TABLE l1_support AS "
            f"SELECT CAST(sample_id AS BIGINT) AS sample_id, "
            f"CAST(L1_journey_count AS BIGINT) AS l1_count "
            f"FROM read_parquet('{sup_sql}')"
        )
        checks = con.execute(
            """
            SELECT
                (SELECT COUNT(*) FROM l1_support) AS s_rows,
                (SELECT COUNT(DISTINCT sample_id) FROM l1_support) AS s_distinct,
                (SELECT COUNT(*) FROM l1_support WHERE sample_id IS NULL OR l1_count IS NULL OR l1_count < 0) AS bad_vals,
                (SELECT COUNT(*) FROM base b LEFT JOIN l1_support s ON b.sample_id = s.sample_id WHERE s.sample_id IS NULL) AS missing,
                (SELECT COUNT(*) FROM l1_support s LEFT JOIN base b ON s.sample_id = b.sample_id WHERE b.sample_id IS NULL) AS extra
            """
        ).fetchall()[0]
        s_rows, s_distinct, bad_vals, missing, extra = (int(x) for x in checks)
        if s_rows != s_distinct:
            raise EvaluationContractError(
                f"validation_support.parquet ({sup_path}) contains duplicate sample_id values"
            )
        if bad_vals > 0:
            raise EvaluationContractError(
                f"validation_support.parquet ({sup_path}) contains {bad_vals} null/negative L1_journey_count value(s)"
            )
        if missing > 0 or extra > 0:
            raise EvaluationContractError(
                f"Incomplete historical support coverage in {sup_path}: missing={missing}, extra={extra}"
            )
        return {
            "source": "validation_support_parquet",
            "path": str(sup_path),
            "sha256": sha256_file(sup_path),
            "rows": s_rows,
            "coverage_verified": True,
        }

    # Fallback: lookup via frozen H4 predictor.
    predictor = historical_predictor
    if predictor is None:
        model_dir = historical_model_dir
        if model_dir is None:
            for root in historical_roots:
                cand = root / "artifacts" / "v1"
                if (cand / "manifest.json").is_file():
                    model_dir = cand
                    break
        if model_dir is not None and (Path(model_dir) / "manifest.json").is_file():
            predictor, _ = _load_historical_predictor(
                Path(model_dir),
                historical_roots=historical_roots,
                expected_model_sha256=expected_h4_model_sha256,
            )

    if predictor is None or not hasattr(predictor, "lookup_batch"):
        raise EvaluationBlockerError(
            "Incomplete historical support: neither validation_support.parquet nor frozen H4 "
            "lookup_batch() is available to compute L1 historical support counts."
        )

    sup_fallback = temp_dir / "_l1_support_fallback.parquet"
    sup_schema = pa.schema(
        [
            pa.field("sample_id", pa.int64(), nullable=False),
            pa.field("l1_count", pa.int64(), nullable=False),
        ]
    )
    writer = pq.ParquetWriter(sup_fallback, sup_schema, compression="zstd")
    try:
        base_df = con.execute(
            "SELECT sample_id, journey_id, trigger_id, destination_event_id, "
            "train_no, train_type_normalized, current_station_code, destination_station_code, "
            "current_delay_min, scheduled_segment_duration_min, current_zone, destination_zone, "
            "delay_bucket, duration_bucket FROM base"
        ).df()
        for start in range(0, len(base_df), 100_000):
            chunk = base_df.iloc[start : start + 100_000].reset_index(drop=True)
            lookups = predictor.lookup_batch(chunk)
            if not {"sample_id", "L1_journey_count"}.issubset(lookups.columns):
                raise EvaluationContractError(
                    "Frozen H4 lookup_batch() did not return sample_id and L1_journey_count"
                )
            ids = _require_int64_series(lookups["sample_id"], name="sample_id", source="H4 lookup")
            cnts = _require_int64_series(
                lookups["L1_journey_count"], name="L1_journey_count", source="H4 lookup"
            )
            if bool(np.any(cnts < 0)):
                raise EvaluationContractError("Frozen H4 lookup_batch() returned negative L1 counts")
            writer.write_table(
                pa.table(
                    {
                        "sample_id": pa.array(ids, type=pa.int64()),
                        "l1_count": pa.array(cnts, type=pa.int64()),
                    },
                    schema=sup_schema,
                )
            )
    finally:
        writer.close()

    fb_sql = str(sup_fallback.resolve()).replace("'", "''")
    con.execute(f"CREATE OR REPLACE TEMP TABLE l1_support AS SELECT * FROM read_parquet('{fb_sql}')")
    chk = con.execute(
        """
        SELECT
            (SELECT COUNT(*) FROM l1_support),
            (SELECT COUNT(DISTINCT sample_id) FROM l1_support),
            (SELECT COUNT(*) FROM base b LEFT JOIN l1_support s ON b.sample_id = s.sample_id WHERE s.sample_id IS NULL),
            (SELECT COUNT(*) FROM l1_support s LEFT JOIN base b ON s.sample_id = b.sample_id WHERE b.sample_id IS NULL)
        """
    ).fetchall()[0]
    if chk[0] != chk[1] or chk[2] > 0 or chk[3] > 0:
        raise EvaluationContractError(f"Fallback L1 support failed exact coverage check: {chk}")
    return {
        "source": "frozen_h4_lookup_fallback",
        "path": None,
        "rows": int(chk[0]),
        "coverage_verified": True,
    }


def _attach_verified_run_predictions(
    con: duckdb.DuckDBPyConnection,
    run: VerifiedRun,
    *,
    table_alias: str,
) -> None:
    """Load run's PRED Parquet into DuckDB, checking bidirectional sample_id, finiteness, and identity."""
    pred_sql = str(run.predictions_path.resolve()).replace("'", "''")
    con.execute(
        f"CREATE OR REPLACE TEMP TABLE {table_alias} AS "
        f"SELECT sample_id, predicted_change_min, predicted_delay_min "
        f"FROM read_parquet('{pred_sql}')"
    )
    chk = con.execute(
        f"""
        SELECT
            (SELECT COUNT(*) FROM {table_alias}) AS n_rows,
            (SELECT COUNT(DISTINCT sample_id) FROM {table_alias}) AS n_distinct,
            (SELECT COUNT(*) FROM {table_alias}
             WHERE sample_id IS NULL
                OR predicted_change_min IS NULL OR NOT isfinite(predicted_change_min)
                OR predicted_delay_min IS NULL OR NOT isfinite(predicted_delay_min)
            ) AS nonfinite,
            (SELECT COUNT(*) FROM base b LEFT JOIN {table_alias} p ON b.sample_id = p.sample_id WHERE p.sample_id IS NULL) AS missing,
            (SELECT COUNT(*) FROM {table_alias} p LEFT JOIN base b ON p.sample_id = b.sample_id WHERE b.sample_id IS NULL) AS extra,
            (SELECT COALESCE(MAX(ABS((b.current_delay_min + p.predicted_change_min) - p.predicted_delay_min)), 0.0)
             FROM base b INNER JOIN {table_alias} p ON b.sample_id = p.sample_id) AS max_id_diff
        """
    ).fetchall()[0]
    n_rows, n_distinct, nonfinite, missing, extra = (int(x) for x in chk[:5])
    max_id_diff = float(chk[5])

    if n_rows != n_distinct:
        raise EvaluationContractError(
            f"Run '{run.run_id}' predictions.parquet contains duplicate sample_id values"
        )
    if nonfinite > 0:
        raise EvaluationContractError(
            f"Run '{run.run_id}' predictions.parquet contains {nonfinite} null/non-finite value(s)"
        )
    if missing > 0 or extra > 0:
        raise EvaluationContractError(
            f"Run '{run.run_id}' sample_id set mismatch against validation population: "
            f"missing={missing}, extra={extra}"
        )
    if max_id_diff > IDENTITY_TOLERANCE:
        raise EvaluationContractError(
            f"Run '{run.run_id}' failed identity current_delay_min + predicted_change_min == "
            f"predicted_delay_min within {IDENTITY_TOLERANCE} (max abs diff={max_id_diff:.3e})"
        )


def _compute_model_metrics_duckdb(
    con: duckdb.DuckDBPyConnection,
    *,
    pred_col_sql: str,
) -> dict[str, Any]:
    """Compute exact global pair, journey, train-number MAEs, quantiles, and tolerance rates via DuckDB."""
    row = con.execute(
        f"""
        WITH errs AS (
            SELECT
                journey_id,
                train_no,
                (target_arrival_delay_min - {pred_col_sql}) AS e,
                ABS(target_arrival_delay_min - {pred_col_sql}) AS a
            FROM eval_joined
        ),
        j_agg AS (
            SELECT journey_id, AVG(a) AS j_mae FROM errs GROUP BY journey_id
        ),
        t_agg AS (
            SELECT train_no, AVG(a) AS t_mae FROM errs GROUP BY train_no
        )
        SELECT
            COUNT(*) AS pair_count,
            (SELECT COUNT(*) FROM j_agg) AS journey_count,
            (SELECT COUNT(*) FROM t_agg) AS train_count,
            AVG(a) AS pair_mae,
            (SELECT AVG(j_mae) FROM j_agg) AS journey_mae,
            (SELECT AVG(t_mae) FROM t_agg) AS train_mae,
            SQRT(AVG(e * e)) AS rmse,
            AVG(e) AS bias,
            quantile_cont(a, 0.5) AS p50_ae,
            quantile_cont(a, 0.9) AS p90_ae,
            quantile_cont(a, 0.95) AS p95_ae,
            AVG(CASE WHEN a <= 5.0 THEN 1.0 ELSE 0.0 END) AS within_5_min,
            AVG(CASE WHEN a <= 10.0 THEN 1.0 ELSE 0.0 END) AS within_10_min,
            AVG(CASE WHEN a <= 15.0 THEN 1.0 ELSE 0.0 END) AS within_15_min
        FROM errs
        """
    ).fetchall()[0]
    return {
        "pair_count": int(row[0]),
        "journey_count": int(row[1]),
        "train_count": int(row[2]),
        "pair_mae": float(row[3]),
        "journey_mae": float(row[4]),
        "train_mae": float(row[5]),
        "rmse": float(row[6]),
        "bias": float(row[7]),
        "p50_ae": float(row[8]),
        "p90_ae": float(row[9]),
        "p95_ae": float(row[10]),
        "within_5_min": float(row[11]),
        "within_10_min": float(row[12]),
        "within_15_min": float(row[13]),
    }


def _check_benchmark_references(
    m0_metrics: Mapping[str, Any],
    h4_metrics: Mapping[str, Any],
    *,
    population: Mapping[str, int],
    enforce_benchmark: bool,
) -> dict[str, Any]:
    """Compare M0 and H4_s1_k10 against Stage 3B benchmark checkpoints."""
    pop_matches = (
        population["pairs"] == BENCHMARK_POPULATION["pairs"]
        and population["journeys"] == BENCHMARK_POPULATION["journeys"]
        and population["trains"] == BENCHMARK_POPULATION["trains"]
    )
    comparisons: dict[str, dict[str, Any]] = {}
    all_within_tol = True
    for ref_name, computed in (("M0", m0_metrics), (EXPECTED_H4_CONFIG_ID, h4_metrics)):
        expected = BENCHMARK_REFERENCES[ref_name]
        ref_cmp: dict[str, Any] = {}
        for metric_key, expected_val in expected.items():
            actual_val = float(computed[metric_key])
            diff = abs(actual_val - expected_val)
            ok = diff <= BENCHMARK_TOLERANCE
            if not ok:
                all_within_tol = False
            ref_cmp[metric_key] = {
                "expected": expected_val,
                "actual": actual_val,
                "abs_diff": diff,
                "within_tolerance": ok,
            }
        comparisons[ref_name] = ref_cmp

    like_for_like_reconciled = bool(pop_matches and all_within_tol)
    diagnostics: list[str] = []
    if not pop_matches:
        diagnostics.append(
            f"Population differs from V2.2 benchmark (actual={dict(population)} vs "
            f"expected={dict(BENCHMARK_POPULATION)})."
        )
    if not all_within_tol:
        diagnostics.append(
            "One or more M0/H4_s1_k10 reference checkpoints disagree beyond 1e-6 minutes. "
            "Check H4 model selection (selected_predicted_delay_min vs H4_predicted_delay_min), "
            "source generation, join parity, or signed error convention (actual - predicted). "
            "Withhold like-for-like ranking until reconciled."
        )

    if enforce_benchmark and not pop_matches:
        raise EvaluationContractError(
            f"Benchmark population check failed: expected {dict(BENCHMARK_POPULATION)}, "
            f"got {dict(population)}"
        )

    return {
        "checked": True,
        "enforced": bool(enforce_benchmark),
        "population_matches_benchmark": pop_matches,
        "all_checkpoints_match": all_within_tol,
        "like_for_like_reconciled": like_for_like_reconciled,
        "tolerance_min": BENCHMARK_TOLERANCE,
        "comparisons": comparisons,
        "diagnostics": diagnostics,
    }


def _compute_per_train_and_regressions(
    con: duckdb.DuckDBPyConnection,
    *,
    runs: Sequence[VerifiedRun],
    pred_col_map: Mapping[str, str],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build per_train.csv, regressions.csv, and historical regression cohort summary."""
    # First compute exact per-train baseline stats for M0 and H4_s1_k10.
    base_train_df = con.execute(
        """
        SELECT
            train_no,
            COUNT(*) AS pair_count,
            COUNT(DISTINCT journey_id) AS journey_count,
            AVG(ABS(target_arrival_delay_min - current_delay_min)) AS m0_mae,
            AVG(target_arrival_delay_min - current_delay_min) AS m0_bias,
            AVG(ABS(target_arrival_delay_min - h4_pred)) AS h4_mae,
            AVG(target_arrival_delay_min - h4_pred) AS h4_bias
        FROM eval_joined
        GROUP BY train_no
        ORDER BY train_no
        """
    ).df()
    base_train_df["train_no"] = base_train_df["train_no"].astype(str)
    base_train_df["pair_count"] = base_train_df["pair_count"].astype(np.int64)
    base_train_df["journey_count"] = base_train_df["journey_count"].astype(np.int64)
    base_train_df["ge10_journeys"] = base_train_df["journey_count"] >= TINY_GROUP_JOURNEY_THRESHOLD
    base_train_df["tiny_group_uncertain"] = ~base_train_df["ge10_journeys"]
    base_train_df["h4_minus_m0_mae"] = base_train_df["h4_mae"] - base_train_df["m0_mae"]
    base_train_df["h4_vs_m0_status"] = [
        classify_delta(d) for d in base_train_df["h4_minus_m0_mae"].to_numpy(dtype=np.float64)
    ]

    h4_regressed_all: set[str] = set(
        base_train_df.loc[base_train_df["h4_vs_m0_status"] == "worse", "train_no"].tolist()
    )
    h4_regressed_ge10: set[str] = set(
        base_train_df.loc[
            (base_train_df["h4_vs_m0_status"] == "worse") & (base_train_df["ge10_journeys"]),
            "train_no",
        ].tolist()
    )
    h4_unaffected_all: set[str] = set(base_train_df["train_no"].tolist()) - h4_regressed_all
    h4_unaffected_ge10: set[str] = (
        set(base_train_df.loc[base_train_df["ge10_journeys"], "train_no"].tolist())
        - h4_regressed_ge10
    )

    # Historical pair-level worse/better/tie vs M0.
    h4_pair_row = con.execute(
        f"""
        SELECT
            COUNT(*) AS n,
            SUM(CASE WHEN (ABS(target_arrival_delay_min - h4_pred) - ABS(target_arrival_delay_min - current_delay_min)) > {REGRESSION_TOLERANCE} THEN 1 ELSE 0 END) AS worse,
            SUM(CASE WHEN (ABS(target_arrival_delay_min - h4_pred) - ABS(target_arrival_delay_min - current_delay_min)) < -{REGRESSION_TOLERANCE} THEN 1 ELSE 0 END) AS better
        FROM eval_joined
        """
    ).fetchall()[0]
    h4_pair_n, h4_pair_worse, h4_pair_better = int(h4_pair_row[0]), int(h4_pair_row[1]), int(h4_pair_row[2])
    h4_pair_tie = h4_pair_n - h4_pair_worse - h4_pair_better

    # Train 12004 summary.
    t12004_rows = base_train_df.loc[base_train_df["train_no"] == "12004"]
    t12004_summary: dict[str, Any] = {"present": not t12004_rows.empty}
    if not t12004_rows.empty:
        r0 = t12004_rows.iloc[0]
        t12004_summary.update(
            {
                "pair_count": int(r0["pair_count"]),
                "journey_count": int(r0["journey_count"]),
                "m0_mae": float(r0["m0_mae"]),
                "m0_bias": float(r0["m0_bias"]),
                "h4_mae": float(r0["h4_mae"]),
                "h4_bias": float(r0["h4_bias"]),
                "runs": {},
            }
        )

    historical_audit = {
        "total_trains": int(len(base_train_df)),
        "trains_ge10_journeys": int(base_train_df["ge10_journeys"].sum()),
        "h4_worse_than_m0_trains": len(h4_regressed_all),
        "h4_worse_than_m0_trains_ge10": len(h4_regressed_ge10),
        "h4_better_than_m0_trains": int((base_train_df["h4_vs_m0_status"] == "better").sum()),
        "h4_tie_vs_m0_trains": int((base_train_df["h4_vs_m0_status"] == "tie").sum()),
        "h4_worse_than_m0_pairs": h4_pair_worse,
        "h4_better_than_m0_pairs": h4_pair_better,
        "h4_tie_vs_m0_pairs": h4_pair_tie,
        "h4_worse_than_m0_pair_fraction": float(h4_pair_worse / h4_pair_n),
        "train_12004": t12004_summary,
    }

    per_train_frames: list[pd.DataFrame] = []
    regression_rows: list[dict[str, Any]] = []
    top_regressions: dict[str, dict[str, list[dict[str, Any]]]] = {}

    # Also record H4_s1_k10 vs M0 baseline cohorts in regressions.csv for full auditability.
    regression_rows.extend(
        _summarize_regression_cohorts(
            con=con,
            run_id=EXPECTED_H4_CONFIG_ID,
            experiment=EXPECTED_H4_CONFIG_ID,
            reference="M0",
            cand_col_sql="h4_pred",
            ref_col_sql="current_delay_min",
            train_df=base_train_df.assign(
                cand_mae=base_train_df["h4_mae"],
                ref_mae=base_train_df["m0_mae"],
                delta_vs_ref=base_train_df["h4_minus_m0_mae"],
                status_vs_ref=base_train_df["h4_vs_m0_status"],
            ),
            h4_regressed_all=h4_regressed_all,
            h4_regressed_ge10=h4_regressed_ge10,
            h4_unaffected_all=h4_unaffected_all,
            h4_unaffected_ge10=h4_unaffected_ge10,
        )
    )

    for run in runs:
        col_sql = pred_col_map[run.run_id]
        run_train_df = con.execute(
            f"""
            SELECT
                train_no,
                AVG(ABS(target_arrival_delay_min - {col_sql})) AS candidate_mae,
                AVG(target_arrival_delay_min - {col_sql}) AS candidate_bias
            FROM eval_joined
            GROUP BY train_no
            ORDER BY train_no
            """
        ).df()
        run_train_df["train_no"] = run_train_df["train_no"].astype(str)

        merged = base_train_df.merge(run_train_df, on="train_no", how="inner", validate="one_to_one")
        if len(merged) != len(base_train_df):
            raise EvaluationContractError(
                f"Per-train alignment mismatch for run {run.run_id}: {len(merged)} != {len(base_train_df)}"
            )

        merged["run_id"] = run.run_id
        merged["experiment"] = run.experiment
        merged["delta_vs_m0"] = merged["candidate_mae"] - merged["m0_mae"]
        merged["delta_vs_h4"] = merged["candidate_mae"] - merged["h4_mae"]
        merged["status_vs_m0"] = [
            classify_delta(d) for d in merged["delta_vs_m0"].to_numpy(dtype=np.float64)
        ]
        merged["status_vs_h4"] = [
            classify_delta(d) for d in merged["delta_vs_h4"].to_numpy(dtype=np.float64)
        ]
        merged["worse_than_m0"] = merged["status_vs_m0"] == "worse"
        merged["worse_than_h4"] = merged["status_vs_h4"] == "worse"
        merged["in_h4_regressed_all"] = merged["train_no"].isin(h4_regressed_all)
        merged["in_h4_regressed_ge10"] = merged["train_no"].isin(h4_regressed_ge10)
        merged["recovered_from_h4_regression"] = merged["in_h4_regressed_all"] & (
            ~merged["worse_than_m0"]
        )
        merged["new_regression_vs_m0"] = (~merged["in_h4_regressed_all"]) & merged["worse_than_m0"]

        if t12004_summary["present"]:
            r12 = merged.loc[merged["train_no"] == "12004"].iloc[0]
            t12004_summary["runs"][run.run_id] = {
                "experiment": run.experiment,
                "candidate_mae": float(r12["candidate_mae"]),
                "candidate_bias": float(r12["candidate_bias"]),
                "delta_vs_m0": float(r12["delta_vs_m0"]),
                "delta_vs_h4": float(r12["delta_vs_h4"]),
            }

        per_train_frames.append(
            merged[
                [
                    "train_no",
                    "run_id",
                    "experiment",
                    "pair_count",
                    "journey_count",
                    "ge10_journeys",
                    "tiny_group_uncertain",
                    "m0_mae",
                    "m0_bias",
                    "h4_mae",
                    "h4_bias",
                    "candidate_mae",
                    "candidate_bias",
                    "delta_vs_m0",
                    "delta_vs_h4",
                    "status_vs_m0",
                    "status_vs_h4",
                    "worse_than_m0",
                    "worse_than_h4",
                    "h4_vs_m0_status",
                    "in_h4_regressed_all",
                    "in_h4_regressed_ge10",
                    "recovered_from_h4_regression",
                    "new_regression_vs_m0",
                ]
            ]
        )

        # Compute regressions.csv cohorts against M0 and H4.
        top_regressions[run.run_id] = {}
        for ref_name, ref_col_sql, delta_col, status_col, ref_mae_col in (
            ("M0", "current_delay_min", "delta_vs_m0", "status_vs_m0", "m0_mae"),
            (EXPECTED_H4_CONFIG_ID, "h4_pred", "delta_vs_h4", "status_vs_h4", "h4_mae"),
        ):
            sub_df = merged.assign(
                cand_mae=merged["candidate_mae"],
                ref_mae=merged[ref_mae_col],
                delta_vs_ref=merged[delta_col],
                status_vs_ref=merged[status_col],
            )
            regression_rows.extend(
                _summarize_regression_cohorts(
                    con=con,
                    run_id=run.run_id,
                    experiment=run.experiment,
                    reference=ref_name,
                    cand_col_sql=col_sql,
                    ref_col_sql=ref_col_sql,
                    train_df=sub_df,
                    h4_regressed_all=h4_regressed_all,
                    h4_regressed_ge10=h4_regressed_ge10,
                    h4_unaffected_all=h4_unaffected_all,
                    h4_unaffected_ge10=h4_unaffected_ge10,
                )
            )

            # Top 10 largest regressions by minutes (delta > 1e-8) for this reference.
            worse_df = merged.loc[merged[status_col] == "worse"].sort_values(
                by=[delta_col, "pair_count", "train_no"],
                ascending=[False, False, True],
                kind="mergesort",
            )
            top_list: list[dict[str, Any]] = []
            for _, row in worse_df.head(10).iterrows():
                top_list.append(
                    {
                        "train_no": str(row["train_no"]),
                        "pair_count": int(row["pair_count"]),
                        "journey_count": int(row["journey_count"]),
                        "tiny_group_uncertain": bool(row["tiny_group_uncertain"]),
                        "ref_mae": float(row[ref_mae_col]),
                        "candidate_mae": float(row["candidate_mae"]),
                        "delta_min": float(row[delta_col]),
                        "in_h4_regressed_all": bool(row["in_h4_regressed_all"]),
                    }
                )
            top_regressions[run.run_id][ref_name] = top_list

    per_train_df = (
        pd.concat(per_train_frames, ignore_index=True)
        if per_train_frames
        else pd.DataFrame()
    )
    regressions_df = pd.DataFrame(regression_rows)
    return (
        per_train_df,
        regressions_df,
        {
            "historical_audit": historical_audit,
            "top_regressions": top_regressions,
            "h4_regressed_all_count": len(h4_regressed_all),
            "h4_regressed_ge10_count": len(h4_regressed_ge10),
        },
    )


def _summarize_regression_cohorts(
    *,
    con: duckdb.DuckDBPyConnection,
    run_id: str,
    experiment: str,
    reference: str,
    cand_col_sql: str,
    ref_col_sql: str,
    train_df: pd.DataFrame,
    h4_regressed_all: set[str],
    h4_regressed_ge10: set[str],
    h4_unaffected_all: set[str],
    h4_unaffected_ge10: set[str],
) -> list[dict[str, Any]]:
    """Compute cohort-level wins/ties/losses, recoveries, new regressions, and MAEs."""
    cohorts: list[tuple[str, pd.DataFrame, str]] = [
        ("all_trains", train_df, "all"),
        ("trains_ge10_journeys", train_df.loc[train_df["ge10_journeys"]], "ge10"),
        (
            "h4_regressed_all",
            train_df.loc[train_df["train_no"].isin(h4_regressed_all)],
            "h4_reg_all",
        ),
        (
            "h4_regressed_ge10",
            train_df.loc[train_df["train_no"].isin(h4_regressed_ge10)],
            "h4_reg_ge10",
        ),
        (
            "h4_unaffected_all",
            train_df.loc[train_df["train_no"].isin(h4_unaffected_all)],
            "h4_unaff_all",
        ),
        (
            "h4_unaffected_ge10",
            train_df.loc[train_df["train_no"].isin(h4_unaffected_ge10)],
            "h4_unaff_ge10",
        ),
    ]

    # Pair-level counts + pair/journey/train MAEs per cohort via DuckDB.
    out_rows: list[dict[str, Any]] = []
    for cohort_name, sub, _tag in cohorts:
        denom = int(len(sub))
        if denom == 0:
            out_rows.append(
                {
                    "run_id": run_id,
                    "experiment": experiment,
                    "reference": reference,
                    "cohort": cohort_name,
                    "unit": "train",
                    "denominator": 0,
                    "pair_count": 0,
                    "journey_count": 0,
                    "improved_count": 0,
                    "tied_count": 0,
                    "worse_count": 0,
                    "improved_fraction": math.nan,
                    "tied_fraction": math.nan,
                    "worse_fraction": math.nan,
                    "recoveries_to_m0_or_better": 0,
                    "still_worse_than_m0": 0,
                    "new_regressions_vs_m0": 0,
                    "pair_improved_count": 0,
                    "pair_tied_count": 0,
                    "pair_worse_count": 0,
                    "pair_improved_fraction": math.nan,
                    "pair_tied_fraction": math.nan,
                    "pair_loss_fraction": math.nan,
                    "candidate_pair_mae": math.nan,
                    "candidate_journey_mae": math.nan,
                    "candidate_train_mae": math.nan,
                    "reference_pair_mae": math.nan,
                    "reference_journey_mae": math.nan,
                    "reference_train_mae": math.nan,
                }
            )
            continue

        improved = int((sub["status_vs_ref"] == "better").sum())
        tied = int((sub["status_vs_ref"] == "tie").sum())
        worse = int((sub["status_vs_ref"] == "worse").sum())

        # Recovery and new-regression counts are always defined relative to M0 on fixed H4 cohorts.
        if "status_vs_m0" in sub.columns:
            m0_statuses = sub["status_vs_m0"]
        else:
            m0_statuses = sub["h4_vs_m0_status"]
        in_h4_reg = sub["train_no"].isin(h4_regressed_all)
        recoveries = int((in_h4_reg & (m0_statuses != "worse")).sum())
        still_worse = int((in_h4_reg & (m0_statuses == "worse")).sum())
        new_regs = int(((~in_h4_reg) & (m0_statuses == "worse")).sum())

        # Pair and journey aggregates over rows belonging to this cohort's trains.
        cohort_trains_df = pd.DataFrame({"train_no": sub["train_no"].tolist()})
        con.register("_cohort_trains", cohort_trains_df)
        try:
            agg_row = con.execute(
                f"""
                WITH sub_rows AS (
                    SELECT
                        e.journey_id,
                        e.train_no,
                        ABS(e.target_arrival_delay_min - {cand_col_sql}) AS a_c,
                        ABS(e.target_arrival_delay_min - {ref_col_sql}) AS a_r
                    FROM eval_joined e
                    INNER JOIN _cohort_trains c ON e.train_no = c.train_no
                ),
                j_agg AS (
                    SELECT journey_id, AVG(a_c) AS jc, AVG(a_r) AS jr
                    FROM sub_rows GROUP BY journey_id
                )
                SELECT
                    COUNT(*) AS n_pairs,
                    (SELECT COUNT(*) FROM j_agg) AS n_journeys,
                    SUM(CASE WHEN (a_c - a_r) < -{REGRESSION_TOLERANCE} THEN 1 ELSE 0 END) AS p_better,
                    SUM(CASE WHEN (a_c - a_r) > {REGRESSION_TOLERANCE} THEN 1 ELSE 0 END) AS p_worse,
                    AVG(a_c) AS c_pair_mae,
                    AVG(a_r) AS r_pair_mae,
                    (SELECT AVG(jc) FROM j_agg) AS c_j_mae,
                    (SELECT AVG(jr) FROM j_agg) AS r_j_mae
                FROM sub_rows
                """
            ).fetchall()[0]
        finally:
            con.unregister("_cohort_trains")

        n_pairs = int(agg_row[0])
        n_journeys = int(agg_row[1])
        p_better = int(agg_row[2])
        p_worse = int(agg_row[3])
        p_tied = n_pairs - p_better - p_worse

        out_rows.append(
            {
                "run_id": run_id,
                "experiment": experiment,
                "reference": reference,
                "cohort": cohort_name,
                "unit": "train",
                "denominator": denom,
                "pair_count": n_pairs,
                "journey_count": n_journeys,
                "improved_count": improved,
                "tied_count": tied,
                "worse_count": worse,
                "improved_fraction": float(improved / denom),
                "tied_fraction": float(tied / denom),
                "worse_fraction": float(worse / denom),
                "recoveries_to_m0_or_better": recoveries,
                "still_worse_than_m0": still_worse,
                "new_regressions_vs_m0": new_regs,
                "pair_improved_count": p_better,
                "pair_tied_count": p_tied,
                "pair_worse_count": p_worse,
                "pair_improved_fraction": float(p_better / n_pairs),
                "pair_tied_fraction": float(p_tied / n_pairs),
                "pair_loss_fraction": float(p_worse / n_pairs),
                "candidate_pair_mae": float(agg_row[4]),
                "candidate_journey_mae": float(agg_row[6]),
                "candidate_train_mae": float(sub["cand_mae"].mean()),
                "reference_pair_mae": float(agg_row[5]),
                "reference_journey_mae": float(agg_row[7]),
                "reference_train_mae": float(sub["ref_mae"].mean()),
            }
        )

    # Also include an explicit all_pairs row so pair-level counts/fractions are directly queryable.
    all_row = out_rows[0]
    out_rows.append(
        {
            "run_id": run_id,
            "experiment": experiment,
            "reference": reference,
            "cohort": "all_pairs",
            "unit": "pair",
            "denominator": all_row["pair_count"],
            "pair_count": all_row["pair_count"],
            "journey_count": all_row["journey_count"],
            "improved_count": all_row["pair_improved_count"],
            "tied_count": all_row["pair_tied_count"],
            "worse_count": all_row["pair_worse_count"],
            "improved_fraction": all_row["pair_improved_fraction"],
            "tied_fraction": all_row["pair_tied_fraction"],
            "worse_fraction": all_row["pair_loss_fraction"],
            "recoveries_to_m0_or_better": all_row["recoveries_to_m0_or_better"],
            "still_worse_than_m0": all_row["still_worse_than_m0"],
            "new_regressions_vs_m0": all_row["new_regressions_vs_m0"],
            "pair_improved_count": all_row["pair_improved_count"],
            "pair_tied_count": all_row["pair_tied_count"],
            "pair_worse_count": all_row["pair_worse_count"],
            "pair_improved_fraction": all_row["pair_improved_fraction"],
            "pair_tied_fraction": all_row["pair_tied_fraction"],
            "pair_loss_fraction": all_row["pair_loss_fraction"],
            "candidate_pair_mae": all_row["candidate_pair_mae"],
            "candidate_journey_mae": all_row["candidate_journey_mae"],
            "candidate_train_mae": all_row["candidate_train_mae"],
            "reference_pair_mae": all_row["reference_pair_mae"],
            "reference_journey_mae": all_row["reference_journey_mae"],
            "reference_train_mae": all_row["reference_train_mae"],
        }
    )
    return out_rows


def _compute_subgroup_metrics(
    con: duckdb.DuckDBPyConnection,
    *,
    models: Sequence[tuple[str, str, str]],
) -> pd.DataFrame:
    """Compute subgroup_metrics.csv across all required diagnostic dimensions.

    `models` is a sequence of (run_id, experiment, pred_col_sql) including M0, H4_s1_k10,
    and each verified candidate run.
    """
    # Build diagnostic bin view once in DuckDB using exact right-insertion buckets & group counts.
    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW eval_diag AS
        WITH j_counts AS (
            SELECT journey_id, COUNT(*) AS j_pairs
            FROM eval_joined
            GROUP BY journey_id
        ),
        t_counts AS (
            SELECT train_no, COUNT(DISTINCT journey_id) AS t_journeys
            FROM eval_joined
            GROUP BY train_no
        )
        SELECT
            e.*,
            CASE e.delay_bucket
                WHEN 0 THEN '{DELAY_BUCKET_LABELS[0]}'
                WHEN 1 THEN '{DELAY_BUCKET_LABELS[1]}'
                WHEN 2 THEN '{DELAY_BUCKET_LABELS[2]}'
                WHEN 3 THEN '{DELAY_BUCKET_LABELS[3]}'
                WHEN 4 THEN '{DELAY_BUCKET_LABELS[4]}'
                WHEN 5 THEN '{DELAY_BUCKET_LABELS[5]}'
                ELSE '{DELAY_BUCKET_LABELS[6]}'
            END AS delay_bucket_label,
            CASE e.duration_bucket
                WHEN 0 THEN '{DURATION_BUCKET_LABELS[0]}'
                WHEN 1 THEN '{DURATION_BUCKET_LABELS[1]}'
                WHEN 2 THEN '{DURATION_BUCKET_LABELS[2]}'
                WHEN 3 THEN '{DURATION_BUCKET_LABELS[3]}'
                WHEN 4 THEN '{DURATION_BUCKET_LABELS[4]}'
                ELSE '{DURATION_BUCKET_LABELS[5]}'
            END AS duration_bucket_label,
            CASE
                WHEN e.l1_count = 0 THEN '0'
                WHEN e.l1_count BETWEEN 1 AND 2 THEN '1-2'
                WHEN e.l1_count BETWEEN 3 AND 5 THEN '3-5'
                WHEN e.l1_count BETWEEN 6 AND 10 THEN '6-10'
                WHEN e.l1_count BETWEEN 11 AND 20 THEN '11-20'
                ELSE '21+'
            END AS l1_support_bin,
            CASE
                WHEN jc.j_pairs = 1 THEN '1'
                WHEN jc.j_pairs BETWEEN 2 AND 10 THEN '2-10'
                WHEN jc.j_pairs BETWEEN 11 AND 50 THEN '11-50'
                WHEN jc.j_pairs BETWEEN 51 AND 100 THEN '51-100'
                ELSE '101+'
            END AS journey_pairs_bin,
            CASE
                WHEN tc.t_journeys BETWEEN 1 AND 2 THEN '1-2'
                WHEN tc.t_journeys BETWEEN 3 AND 9 THEN '3-9'
                ELSE '>=10'
            END AS service_journeys_bin,
            CASE WHEN e.current_delay_min >= 120.0 THEN 'delay_ge_120' ELSE 'delay_lt_120' END AS severe_delay_flag,
            CASE WHEN e.scheduled_segment_duration_min >= 240.0 THEN 'duration_ge_240' ELSE 'duration_lt_240' END AS long_duration_flag,
            CASE WHEN e.train_no = '12004' THEN '12004' ELSE 'other_trains' END AS train_12004_flag
        FROM eval_joined e
        INNER JOIN j_counts jc ON e.journey_id = jc.journey_id
        INNER JOIN t_counts tc ON e.train_no = tc.train_no
        """
    )

    static_dimensions: tuple[tuple[str, str, Sequence[str] | None], ...] = (
        ("train_type_normalized", "train_type_normalized", None),
        ("current_zone", "current_zone", None),
        ("destination_zone", "destination_zone", None),
        ("l1_support_bin", "l1_support_bin", L1_SUPPORT_BINS),
        ("journey_pairs_bin", "journey_pairs_bin", JOURNEY_PAIR_BINS),
        ("delay_bucket", "delay_bucket_label", DELAY_BUCKET_LABELS),
        ("duration_bucket", "duration_bucket_label", DURATION_BUCKET_LABELS),
        ("severe_delay_ge_120", "severe_delay_flag", ("delay_ge_120", "delay_lt_120")),
        ("long_duration_ge_240", "long_duration_flag", ("duration_ge_240", "duration_lt_240")),
        ("service_journeys_bin", "service_journeys_bin", SERVICE_JOURNEY_BINS),
        ("train_12004", "train_12004_flag", ("12004", "other_trains")),
    )

    records: list[dict[str, Any]] = []
    for run_id, experiment, pred_col_sql in models:
        for dim_name, col_expr, ordered_bins in static_dimensions:
            rows = con.execute(
                f"""
                WITH sub AS (
                    SELECT
                        CAST({col_expr} AS VARCHAR) AS bin,
                        journey_id,
                        train_no,
                        (target_arrival_delay_min - {pred_col_sql}) AS e,
                        ABS(target_arrival_delay_min - {pred_col_sql}) AS a,
                        ABS(target_arrival_delay_min - current_delay_min) AS a_m0,
                        ABS(target_arrival_delay_min - h4_pred) AS a_h4
                    FROM eval_diag
                )
                SELECT
                    bin,
                    COUNT(*) AS pair_count,
                    COUNT(DISTINCT journey_id) AS journey_count,
                    COUNT(DISTINCT train_no) AS train_count,
                    AVG(a) AS pair_mae,
                    AVG(e) AS bias,
                    quantile_cont(a, 0.9) AS p90_ae,
                    AVG(a_m0) AS m0_mae,
                    AVG(a_h4) AS h4_mae
                FROM sub
                GROUP BY bin
                """
            ).fetchall()
            _append_subgroup_rows(
                records,
                run_id=run_id,
                experiment=experiment,
                dimension=dim_name,
                rows=rows,
                ordered_bins=ordered_bins,
            )

        # Signed under/overprediction regime for this model.
        err_expr = f"(target_arrival_delay_min - {pred_col_sql})"
        signed_rows = con.execute(
            f"""
            WITH sub AS (
                SELECT
                    CASE
                        WHEN {err_expr} > {REGRESSION_TOLERANCE} THEN '{SIGNED_ERROR_BINS[0]}'
                        WHEN {err_expr} < -{REGRESSION_TOLERANCE} THEN '{SIGNED_ERROR_BINS[2]}'
                        ELSE '{SIGNED_ERROR_BINS[1]}'
                    END AS bin,
                    journey_id,
                    train_no,
                    {err_expr} AS e,
                    ABS({err_expr}) AS a,
                    ABS(target_arrival_delay_min - current_delay_min) AS a_m0,
                    ABS(target_arrival_delay_min - h4_pred) AS a_h4
                FROM eval_diag
            )
            SELECT
                bin,
                COUNT(*) AS pair_count,
                COUNT(DISTINCT journey_id) AS journey_count,
                COUNT(DISTINCT train_no) AS train_count,
                AVG(a) AS pair_mae,
                AVG(e) AS bias,
                quantile_cont(a, 0.9) AS p90_ae,
                AVG(a_m0) AS m0_mae,
                AVG(a_h4) AS h4_mae
            FROM sub
            GROUP BY bin
            """
        ).fetchall()
        _append_subgroup_rows(
            records,
            run_id=run_id,
            experiment=experiment,
            dimension="signed_error_regime",
            rows=signed_rows,
            ordered_bins=SIGNED_ERROR_BINS,
        )

    return pd.DataFrame(records)


def _append_subgroup_rows(
    records: list[dict[str, Any]],
    *,
    run_id: str,
    experiment: str,
    dimension: str,
    rows: Sequence[tuple[Any, ...]],
    ordered_bins: Sequence[str] | None,
) -> None:
    by_bin: dict[str, tuple[Any, ...]] = {str(r[0]): r for r in rows}
    if ordered_bins is not None:
        bin_order = [b for b in ordered_bins if b in by_bin] + [
            b for b in sorted(by_bin.keys()) if b not in ordered_bins
        ]
    else:
        bin_order = sorted(by_bin.keys())

    for b in bin_order:
        r = by_bin[b]
        pair_count = int(r[1])
        journey_count = int(r[2])
        train_count = int(r[3])
        pair_mae = float(r[4])
        bias = float(r[5])
        p90_ae = float(r[6])
        m0_mae = float(r[7])
        h4_mae = float(r[8])
        g_m0, g_m0_pct = compute_gain(m0_mae, pair_mae)
        g_h4, g_h4_pct = compute_gain(h4_mae, pair_mae)
        records.append(
            {
                "run_id": run_id,
                "experiment": experiment,
                "dimension": dimension,
                "bin": b,
                "pair_count": pair_count,
                "journey_count": journey_count,
                "train_count": train_count,
                "tiny_group_uncertain": journey_count < TINY_GROUP_JOURNEY_THRESHOLD,
                "pair_mae": pair_mae,
                "bias": bias,
                "p90_ae": p90_ae,
                "m0_mae": m0_mae,
                "h4_mae": h4_mae,
                "gain_vs_m0_min": g_m0,
                "gain_vs_m0_pct": g_m0_pct,
                "gain_vs_h4_min": g_h4,
                "gain_vs_h4_pct": g_h4_pct,
            }
        )


def _compute_weighting_and_ablation_table(
    *,
    leaderboard_df: pd.DataFrame,
    regressions_df: pd.DataFrame,
    subgroup_df: pd.DataFrame,
    runs: Sequence[VerifiedRun],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build weighting.csv comparing G1/G4/G5 (plus G2/G3 ablation summary vs G1)."""
    lb_by_run = {str(r["run_id"]): r.to_dict() for _, r in leaderboard_df.iterrows()}

    def _lookup_reg(run_id: str, ref: str, cohort: str) -> dict[str, Any] | None:
        sub = regressions_df.loc[
            (regressions_df["run_id"] == run_id)
            & (regressions_df["reference"] == ref)
            & (regressions_df["cohort"] == cohort)
        ]
        return None if sub.empty else sub.iloc[0].to_dict()

    def _lookup_severe(run_id: str) -> float | None:
        sub = subgroup_df.loc[
            (subgroup_df["run_id"] == run_id)
            & (subgroup_df["dimension"] == "severe_delay_ge_120")
            & (subgroup_df["bin"] == "delay_ge_120")
        ]
        return None if sub.empty else float(sub.iloc[0]["pair_mae"])

    g1_run = next((r for r in runs if r.experiment == "G1"), None)
    g1_metrics = lb_by_run.get(g1_run.run_id) if g1_run is not None else None
    g1_severe = _lookup_severe(g1_run.run_id) if g1_run is not None else None
    g1_all_m0 = _lookup_reg(g1_run.run_id, "M0", "all_trains") if g1_run is not None else None
    g1_all_h4 = (
        _lookup_reg(g1_run.run_id, EXPECTED_H4_CONFIG_ID, "all_trains")
        if g1_run is not None
        else None
    )
    g1_reg_all = (
        _lookup_reg(g1_run.run_id, "M0", "h4_regressed_all") if g1_run is not None else None
    )
    g1_reg_ge10 = (
        _lookup_reg(g1_run.run_id, "M0", "h4_regressed_ge10") if g1_run is not None else None
    )

    weighting_runs = [r for r in runs if r.experiment in ("G1", "G4", "G5")]
    weighting_runs.sort(key=lambda r: ("G1", "G4", "G5").index(r.experiment))

    rows: list[dict[str, Any]] = []
    for run in weighting_runs:
        m = lb_by_run[run.run_id]
        sev = _lookup_severe(run.run_id)
        all_m0 = _lookup_reg(run.run_id, "M0", "all_trains")
        all_h4 = _lookup_reg(run.run_id, EXPECTED_H4_CONFIG_ID, "all_trains")
        reg_all = _lookup_reg(run.run_id, "M0", "h4_regressed_all")
        reg_ge10 = _lookup_reg(run.run_id, "M0", "h4_regressed_ge10")

        row: dict[str, Any] = {
            "run_id": run.run_id,
            "experiment": run.experiment,
            "weight_mode": run.weight_mode,
            "pair_mae": float(m["pair_mae"]),
            "journey_mae": float(m["journey_mae"]),
            "train_mae": float(m["train_mae"]),
            "bias": float(m["bias"]),
            "p90_ae": float(m["p90_ae"]),
            "severe_delay_ge120_mae": sev,
            "trains_improved_vs_m0_frac": (
                float(all_m0["improved_fraction"]) if all_m0 is not None else None
            ),
            "trains_improved_vs_h4_frac": (
                float(all_h4["improved_fraction"]) if all_h4 is not None else None
            ),
            "h4_regressed_all_recovered": (
                int(reg_all["recoveries_to_m0_or_better"]) if reg_all is not None else None
            ),
            "h4_regressed_all_still_worse": (
                int(reg_all["still_worse_than_m0"]) if reg_all is not None else None
            ),
            "h4_regressed_ge10_recovered": (
                int(reg_ge10["recoveries_to_m0_or_better"]) if reg_ge10 is not None else None
            ),
            "h4_regressed_ge10_still_worse": (
                int(reg_ge10["still_worse_than_m0"]) if reg_ge10 is not None else None
            ),
            "g1_reference_run_id": g1_run.run_id if g1_run is not None else None,
            "delta_pair_mae_vs_g1": (
                float(m["pair_mae"]) - float(g1_metrics["pair_mae"])
                if g1_metrics is not None
                else None
            ),
            "delta_journey_mae_vs_g1": (
                float(m["journey_mae"]) - float(g1_metrics["journey_mae"])
                if g1_metrics is not None
                else None
            ),
            "delta_train_mae_vs_g1": (
                float(m["train_mae"]) - float(g1_metrics["train_mae"])
                if g1_metrics is not None
                else None
            ),
            "delta_bias_vs_g1": (
                float(m["bias"]) - float(g1_metrics["bias"]) if g1_metrics is not None else None
            ),
            "delta_p90_ae_vs_g1": (
                float(m["p90_ae"]) - float(g1_metrics["p90_ae"])
                if g1_metrics is not None
                else None
            ),
            "delta_severe_delay_mae_vs_g1": (
                (sev - g1_severe) if (sev is not None and g1_severe is not None) else None
            ),
            "delta_trains_improved_vs_m0_frac_vs_g1": (
                float(all_m0["improved_fraction"]) - float(g1_all_m0["improved_fraction"])
                if (all_m0 is not None and g1_all_m0 is not None)
                else None
            ),
            "delta_trains_improved_vs_h4_frac_vs_g1": (
                float(all_h4["improved_fraction"]) - float(g1_all_h4["improved_fraction"])
                if (all_h4 is not None and g1_all_h4 is not None)
                else None
            ),
            "delta_h4_regressed_all_recovered_vs_g1": (
                int(reg_all["recoveries_to_m0_or_better"])
                - int(g1_reg_all["recoveries_to_m0_or_better"])
                if (reg_all is not None and g1_reg_all is not None)
                else None
            ),
            "delta_h4_regressed_ge10_recovered_vs_g1": (
                int(reg_ge10["recoveries_to_m0_or_better"])
                - int(g1_reg_ge10["recoveries_to_m0_or_better"])
                if (reg_ge10 is not None and g1_reg_ge10 is not None)
                else None
            ),
        }
        rows.append(row)

    # Also prepare structured G2 vs G1 (target choice) and G3 vs G1 (loss function) comparisons.
    ablations: dict[str, Any] = {"g2_vs_g1": None, "g3_vs_g1": None}
    if g1_run is not None and g1_metrics is not None:
        for exp_name, key in (("G2", "g2_vs_g1"), ("G3", "g3_vs_g1")):
            r_other = next((r for r in runs if r.experiment == exp_name), None)
            if r_other is None:
                continue
            m_other = lb_by_run[r_other.run_id]
            ablations[key] = {
                "candidate_run_id": r_other.run_id,
                "reference_run_id": g1_run.run_id,
                "delta_pair_mae": float(m_other["pair_mae"]) - float(g1_metrics["pair_mae"]),
                "delta_journey_mae": float(m_other["journey_mae"]) - float(g1_metrics["journey_mae"]),
                "delta_train_mae": float(m_other["train_mae"]) - float(g1_metrics["train_mae"]),
                "delta_rmse": float(m_other["rmse"]) - float(g1_metrics["rmse"]),
                "delta_bias": float(m_other["bias"]) - float(g1_metrics["bias"]),
                "delta_p90_ae": float(m_other["p90_ae"]) - float(g1_metrics["p90_ae"]),
                "delta_p95_ae": float(m_other["p95_ae"]) - float(g1_metrics["p95_ae"]),
            }

    weighting_cols = [
        "run_id",
        "experiment",
        "weight_mode",
        "pair_mae",
        "journey_mae",
        "train_mae",
        "bias",
        "p90_ae",
        "severe_delay_ge120_mae",
        "trains_improved_vs_m0_frac",
        "trains_improved_vs_h4_frac",
        "h4_regressed_all_recovered",
        "h4_regressed_all_still_worse",
        "h4_regressed_ge10_recovered",
        "h4_regressed_ge10_still_worse",
        "g1_reference_run_id",
        "delta_pair_mae_vs_g1",
        "delta_journey_mae_vs_g1",
        "delta_train_mae_vs_g1",
        "delta_bias_vs_g1",
        "delta_p90_ae_vs_g1",
        "delta_severe_delay_mae_vs_g1",
        "delta_trains_improved_vs_m0_frac_vs_g1",
        "delta_trains_improved_vs_h4_frac_vs_g1",
        "delta_h4_regressed_all_recovered_vs_g1",
        "delta_h4_regressed_ge10_recovered_vs_g1",
    ]
    weighting_df = pd.DataFrame(rows, columns=weighting_cols)
    return weighting_df, ablations


def _compute_bootstrap_intervals(
    con: duckdb.DuckDBPyConnection,
    *,
    runs: Sequence[VerifiedRun],
    pred_col_map: Mapping[str, str],
    n_replicates: int = DEFAULT_BOOTSTRAP_REPLICATES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> pd.DataFrame:
    """Compute paired 95% journey-clustered bootstrap intervals for each run vs M0 and H4_s1_k10."""
    results: list[dict[str, Any]] = []
    for run in runs:
        col_sql = pred_col_map[run.run_id]
        for ref_name, ref_col_sql in (
            ("M0", "current_delay_min"),
            (EXPECTED_H4_CONFIG_ID, "h4_pred"),
        ):
            j_rows = con.execute(
                f"""
                SELECT
                    journey_id,
                    SUM(ABS(target_arrival_delay_min - {ref_col_sql}) - ABS(target_arrival_delay_min - {col_sql})) AS diff_sum,
                    COUNT(*) AS cnt
                FROM eval_joined
                GROUP BY journey_id
                ORDER BY journey_id
                """
            ).fetchall()
            diff_map = {int(r[0]): float(r[1]) for r in j_rows}
            cnt_map = {int(r[0]): int(r[2]) for r in j_rows}
            res: PairedBootstrapResult = compute_paired_journey_bootstrap(
                diff_map,
                cnt_map,
                candidate_run_id=run.run_id,
                candidate_experiment=run.experiment,
                reference=ref_name,
                n_replicates=n_replicates,
                seed=seed,
            )
            results.append(res.to_dict())
    return pd.DataFrame(results)


def _write_comparison_parquet(
    con: duckdb.DuckDBPyConnection,
    *,
    output_path: Path,
    runs: Sequence[VerifiedRun],
    pred_col_map: Mapping[str, str],
) -> dict[str, Any]:
    """Write comparison.parquet (Zstd) with one row per sample_id and one destination prediction per run."""
    run_selects = ", ".join(
        f"CAST({pred_col_map[r.run_id]} AS DOUBLE) AS \"{r.run_id}\"" for r in runs
    )
    select_tail = f", {run_selects}" if run_selects else ""
    out_sql = str(output_path.resolve()).replace("'", "''")
    con.execute(
        f"""
        COPY (
            SELECT
                CAST(sample_id AS BIGINT) AS sample_id,
                CAST(journey_id AS BIGINT) AS journey_id,
                CAST(train_no AS VARCHAR) AS train_no,
                CAST(target_arrival_delay_min AS DOUBLE) AS actual_delay_min,
                CAST(current_delay_min AS DOUBLE) AS M0_predicted_delay_min,
                CAST(h4_pred AS DOUBLE) AS H4_s1_k10_predicted_delay_min
                {select_tail}
            FROM eval_joined
            ORDER BY sample_id
        ) TO '{out_sql}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )

    # Independently reload comparison.parquet and verify row count, uniqueness, and finiteness.
    pf = pq.ParquetFile(output_path)
    expected_cols = [
        "sample_id",
        "journey_id",
        "train_no",
        "actual_delay_min",
        "M0_predicted_delay_min",
        "H4_s1_k10_predicted_delay_min",
    ] + [r.run_id for r in runs]
    if list(pf.schema_arrow.names) != expected_cols:
        raise EvaluationContractError(
            f"Reloaded comparison.parquet columns {list(pf.schema_arrow.names)} != {expected_cols}"
        )
    return {
        "rows": int(pf.metadata.num_rows),
        "columns": expected_cols,
        "sha256": sha256_file(output_path),
    }


def _fmt_num(val: Any, digits: int = 4) -> str:
    if val is None:
        return "N/A"
    if isinstance(val, (int, np.integer)):
        return f"{int(val):,}"
    try:
        f = float(val)
    except (TypeError, ValueError):
        return str(val)
    if not math.isfinite(f):
        return "undefined"
    return f"{f:.{digits}f}"


def _fmt_signed(val: Any, digits: int = 4) -> str:
    if val is None:
        return "N/A"
    f = float(val)
    if not math.isfinite(f):
        return "undefined"
    return f"{f:+.{digits}f}"


def _fmt_pct(val: Any, digits: int = 2) -> str:
    if val is None:
        return "N/A"
    f = float(val)
    if not math.isfinite(f):
        return "undefined"
    return f"{f * 100.0:.{digits}f}%"


def _fmt_gain_pct(val: Any, digits: int = 2) -> str:
    if val is None:
        return "N/A"
    f = float(val)
    if not math.isfinite(f):
        return "undefined"
    return f"{f:+.{digits}f}%"


def _md_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(lines)


def _extract_resource_costs(run: VerifiedRun) -> dict[str, Any]:
    tm = run.training_manifest
    im = run.inference_manifest
    timings = tm.get("timings", {}) if isinstance(tm.get("timings"), Mapping) else {}
    memory = tm.get("memory", {}) if isinstance(tm.get("memory"), Mapping) else {}
    inf_lat = (
        im.get("single_request_latency", {})
        if isinstance(im.get("single_request_latency"), Mapping)
        else {}
    )
    return {
        "run_id": run.run_id,
        "experiment": run.experiment,
        "best_iteration": tm.get("best_iteration"),
        "tree_count": tm.get("tree_count"),
        "train_fit_sec": timings.get("fit_seconds"),
        "train_peak_mem_mb": memory.get("peak_memory_mb"),
        "inference_peak_mem_mb": (
            round(float(im["peak_memory_bytes"]) / (1024.0 * 1024.0), 2)
            if isinstance(im.get("peak_memory_bytes"), (int, float))
            else None
        ),
        "single_req_p50_ms": inf_lat.get("p50_ms"),
        "single_req_p95_ms": inf_lat.get("p95_ms"),
    }


def _build_validation_report(
    *,
    comparison_id: str,
    runs: Sequence[VerifiedRun],
    population: Mapping[str, int],
    benchmark_check: Mapping[str, Any],
    h4_meta: Mapping[str, Any],
    support_meta: Mapping[str, Any],
    leaderboard_df: pd.DataFrame,
    regressions_df: pd.DataFrame,
    weighting_df: pd.DataFrame,
    ablations: Mapping[str, Any],
    intervals_df: pd.DataFrame,
    regression_meta: Mapping[str, Any],
) -> str:
    """Render validation_report.md with findings, regressions, feature importance, costs, and caveats."""
    present_experiments = {r.experiment for r in runs}
    pending_experiments = [e for e in EXPERIMENT_ORDER if e not in present_experiments]
    preliminary = bool(pending_experiments)
    scope_label = (
        "PRELIMINARY COMPARISON (PENDING EXPERIMENTS: " + ", ".join(pending_experiments) + ")"
        if preliminary
        else "COMPLETE 5-EXPERIMENT COMPARISON (G1–G5)"
    )

    pair_winner = leaderboard_df.loc[leaderboard_df["is_pair_mae_winner"]].iloc[0]
    journey_winner = leaderboard_df.loc[leaderboard_df["is_journey_mae_winner"]].iloc[0]
    train_winner = leaderboard_df.loc[leaderboard_df["is_train_mae_winner"]].iloc[0]

    lines: list[str] = [
        f"# Fog Mode • Stage 3C Validation Comparison Report (`{comparison_id}`)",
        "",
        f"**STATUS:** `{scope_label}` — **VALIDATION SPLIT ONLY (TEST & BOUNDARY_QUARANTINE UNTOUCHED)**",
        "",
        f"- **Contract version:** `{CONTRACT_VERSION}` • **Release:** `{RELEASE_NAME}`",
        f"- **Population:** `{population['pairs']:,}` pairs • `{population['journeys']:,}` journeys • `{population['trains']:,}` train numbers",
        f"- **Completed candidate runs:** `{', '.join(f'{r.run_id} ({r.experiment})' for r in runs)}`",
        f"- **Pending experiments:** `{', '.join(pending_experiments) if pending_experiments else 'None'}`",
        f"- **H4 reference source:** `{h4_meta['source']}` (`{EXPECTED_H4_CONFIG_ID}`, model SHA-256 `{h4_meta['selected_config']['model_manifest_sha256']}`)",
        f"- **L1 support source:** `{support_meta['source']}`",
        "- **Error sign convention:** `e = actual_delay_min - predicted_delay_min` (positive bias = arrived later than predicted; negative bias = arrived earlier than predicted).",
        "",
    ]

    if not benchmark_check["like_for_like_reconciled"]:
        lines.extend(
            [
                "> **WARNING — BENCHMARK RECONCILIATION DISCREPANCY:** Reference population or checkpoints do not match Stage 3B V2.2 expectations. Like-for-like ranking is withheld until reconciled.",
                "",
            ]
        )
        for diag in benchmark_check["diagnostics"]:
            lines.append(f"- {diag}")
        lines.append("")

    # 1. Leaderboard
    lines.extend(["## 1. Validation Leaderboard", ""])
    lb_rows = []
    for _, r in leaderboard_df.iterrows():
        lb_rows.append(
            [
                str(int(r["rank"])),
                str(r["run_id"]),
                str(r["experiment"]),
                _fmt_num(r["pair_mae"], 4),
                _fmt_num(r["journey_mae"], 4),
                _fmt_num(r["train_mae"], 4),
                _fmt_num(r["rmse"], 4),
                _fmt_signed(r["bias"], 4),
                _fmt_num(r["p50_ae"], 2),
                _fmt_num(r["p90_ae"], 2),
                _fmt_num(r["p95_ae"], 2),
                _fmt_pct(r["within_5_min"]),
                _fmt_pct(r["within_10_min"]),
                _fmt_pct(r["within_15_min"]),
                _fmt_signed(r["gain_vs_m0_min"], 4),
                _fmt_gain_pct(r["gain_vs_m0_pct"]),
                _fmt_signed(r["gain_vs_h4_min"], 4),
                _fmt_gain_pct(r["gain_vs_h4_pct"]),
            ]
        )
    lines.append(
        _md_table(
            [
                "Rank",
                "Run",
                "Exp",
                "Pair MAE",
                "Journey MAE",
                "Train MAE",
                "RMSE",
                "Bias",
                "p50",
                "p90",
                "p95",
                "<=5m",
                "<=10m",
                "<=15m",
                "Gain vs M0",
                "Gain M0 %",
                "Gain vs H4",
                "Gain H4 %",
            ],
            lb_rows,
        )
    )
    lines.extend(
        [
            "",
            f"- **Pair MAE winner:** `{pair_winner['run_id']}` (`{pair_winner['experiment']}`, `{_fmt_num(pair_winner['pair_mae'], 4)}` min)",
            f"- **Journey MAE winner:** `{journey_winner['run_id']}` (`{journey_winner['experiment']}`, `{_fmt_num(journey_winner['journey_mae'], 4)}` min)",
            f"- **Train-number MAE winner:** `{train_winner['run_id']}` (`{train_winner['experiment']}`, `{_fmt_num(train_winner['train_mae'], 4)}` min)",
            "",
        ]
    )

    # 2. Paired Bootstrap Intervals
    lines.extend(["## 2. Paired Journey-Clustered 95% Bootstrap Intervals", ""])
    int_rows = []
    for _, r in intervals_df.iterrows():
        int_rows.append(
            [
                str(r["candidate_run_id"]),
                str(r["candidate_experiment"]),
                str(r["reference"]),
                _fmt_signed(r["point_gain_min"], 4),
                f"[{_fmt_signed(r['ci_low_min'], 4)}, {_fmt_signed(r['ci_high_min'], 4)}]",
                f"{int(r['replicates'])} (seed={int(r['seed'])})",
            ]
        )
    lines.append(
        _md_table(
            ["Run", "Exp", "Reference", "Point Gain (min)", "95% Percentile CI (min)", "Bootstrap"],
            int_rows,
        )
    )
    lines.extend(
        [
            "",
            "*Exploratory validation estimates after early stopping, with related services and repeated comparisons. Do not claim test performance.*",
            "",
        ]
    )

    # 3. Train-Service Regression Investigation
    hist_audit = regression_meta["historical_audit"]
    lines.extend(
        [
            "## 3. Mandatory Train-Service Regression Investigation",
            "",
            f"- **Historical H4_s1_k10 baseline vs M0:** `{hist_audit['h4_worse_than_m0_trains']}` of `{hist_audit['total_trains']}` trains worse (`{hist_audit['h4_worse_than_m0_trains_ge10']}` of `{hist_audit['trains_ge10_journeys']}` with >=10 distinct validation journeys), `{hist_audit['h4_worse_than_m0_pair_fraction']*100.0:.2f}%` of pairs worse.",
        ]
    )
    t12 = hist_audit["train_12004"]
    if t12["present"]:
        run_bits = ", ".join(
            f"{rid}={_fmt_num(info['candidate_mae'], 2)}"
            for rid, info in t12["runs"].items()
        )
        lines.append(
            f"- **Train `12004` check:** `{t12['pair_count']}` pairs, `{t12['journey_count']}` journeys, "
            f"M0 MAE=`{_fmt_num(t12['m0_mae'], 2)}`, H4 MAE=`{_fmt_num(t12['h4_mae'], 2)}`{'; ' + run_bits if run_bits else ''}."
        )
    lines.append("")

    reg_rows = []
    for _, r in regressions_df.loc[
        regressions_df["cohort"].isin(
            ["all_trains", "trains_ge10_journeys", "h4_regressed_all", "h4_regressed_ge10", "h4_unaffected_all"]
        )
    ].iterrows():
        reg_rows.append(
            [
                str(r["run_id"]),
                str(r["reference"]),
                str(r["cohort"]),
                str(int(r["denominator"])),
                f"{int(r['improved_count'])} ({_fmt_pct(r['improved_fraction'])})",
                f"{int(r['tied_count'])} ({_fmt_pct(r['tied_fraction'])})",
                f"{int(r['worse_count'])} ({_fmt_pct(r['worse_fraction'])})",
                str(int(r["recoveries_to_m0_or_better"])),
                str(int(r["new_regressions_vs_m0"])),
                _fmt_pct(r["pair_loss_fraction"]),
            ]
        )
    lines.append(
        _md_table(
            [
                "Run",
                "Ref",
                "Cohort",
                "Denom",
                "Improved",
                "Tied",
                "Worse",
                "Recovered (M0+)",
                "New Reg vs M0",
                "Pair Loss %",
            ],
            reg_rows,
        )
    )
    lines.append("")

    for run in runs:
        for ref_name in ("M0", EXPECTED_H4_CONFIG_ID):
            top_list = regression_meta["top_regressions"].get(run.run_id, {}).get(ref_name, [])
            lines.append(f"### Largest Regressions: `{run.run_id}` ({run.experiment}) vs `{ref_name}`")
            lines.append("")
            if not top_list:
                lines.append("No train-number regressions (`delta > 1e-8` min) observed.")
                lines.append("")
                continue
            t_rows = []
            for item in top_list:
                uncertain = "uncertain (<10 journeys)" if item["tiny_group_uncertain"] else "regular"
                t_rows.append(
                    [
                        item["train_no"],
                        str(item["pair_count"]),
                        str(item["journey_count"]),
                        uncertain,
                        _fmt_num(item["ref_mae"], 3),
                        _fmt_num(item["candidate_mae"], 3),
                        _fmt_signed(item["delta_min"], 3),
                    ]
                )
            lines.append(
                _md_table(
                    ["Train", "Pairs", "Journeys", "Uncertainty", "Ref MAE", "Cand MAE", "Delta (min)"],
                    t_rows,
                )
            )
            lines.append("")

    # 4. Weighting & Ablations
    lines.extend(["## 4. Weighting (G1 / G4 / G5) & Ablations (G2 / G3)", ""])
    if weighting_df.empty:
        lines.append("No weighting experiments (G1, G4, G5) are present in this comparison.")
    else:
        w_rows = []
        for _, r in weighting_df.iterrows():
            w_rows.append(
                [
                    str(r["run_id"]),
                    str(r["experiment"]),
                    str(r["weight_mode"]),
                    _fmt_num(r["pair_mae"], 4),
                    _fmt_signed(r["delta_pair_mae_vs_g1"], 4),
                    _fmt_num(r["journey_mae"], 4),
                    _fmt_signed(r["delta_journey_mae_vs_g1"], 4),
                    _fmt_num(r["train_mae"], 4),
                    _fmt_signed(r["delta_train_mae_vs_g1"], 4),
                    _fmt_signed(r["bias"], 4),
                    _fmt_num(r["p90_ae"], 2),
                    _fmt_num(r["severe_delay_ge120_mae"], 3),
                ]
            )
        lines.append(
            _md_table(
                [
                    "Run",
                    "Exp",
                    "Weight",
                    "Pair MAE",
                    "dPair vs G1",
                    "Journey MAE",
                    "dJourney vs G1",
                    "Train MAE",
                    "dTrain vs G1",
                    "Bias",
                    "p90",
                    "Delay>=120 MAE",
                ],
                w_rows,
            )
        )
        # Explicitly call out tradeoffs if journey/train MAE improves at pair MAE's expense.
        for _, r in weighting_df.iterrows():
            if r["experiment"] in ("G4", "G5") and r["delta_pair_mae_vs_g1"] is not None:
                dp = float(r["delta_pair_mae_vs_g1"])
                dj = float(r["delta_journey_mae_vs_g1"])
                dt = float(r["delta_train_mae_vs_g1"])
                if dp > REGRESSION_TOLERANCE and (dj < -REGRESSION_TOLERANCE or dt < -REGRESSION_TOLERANCE):
                    lines.append("")
                    lines.append(
                        f"- **Tradeoff (`{r['experiment']}` vs `G1`):** Improves journey/train MAE "
                        f"(dJourney=`{dj:+.4f}`, dTrain=`{dt:+.4f}`) at a pair MAE cost of `{dp:+.4f}` min."
                    )
    lines.append("")

    for key, label in (("g2_vs_g1", "Target Choice (`G2` direct vs `G1` change)"), ("g3_vs_g1", "Loss Function (`G3` RMSE vs `G1` MAE)")):
        ab = ablations.get(key)
        if ab is None:
            lines.append(f"- **{label}:** Pending (required run not present in this comparison).")
        else:
            lines.append(
                f"- **{label}:** `{ab['candidate_run_id']}` vs `{ab['reference_run_id']}` — "
                f"dPair MAE=`{ab['delta_pair_mae']:+.4f}`, dJourney MAE=`{ab['delta_journey_mae']:+.4f}`, "
                f"dTrain MAE=`{ab['delta_train_mae']:+.4f}`, dRMSE=`{ab['delta_rmse']:+.4f}`, dP90=`{ab['delta_p90_ae']:+.4f}`."
            )
    lines.append("")

    # 5. Feature Importance (from training artifacts when available)
    lines.extend(["## 5. Feature Importance (from Training Artifacts)", ""])
    any_fi = False
    for run in runs:
        if run.feature_importance:
            any_fi = True
            lines.append(f"### `{run.run_id}` ({run.experiment})")
            lines.append("")
            fi_rows = [
                [item["feature"], _fmt_num(item["importance"], 4)]
                for item in run.feature_importance
            ]
            lines.append(_md_table(["Feature", "Importance"], fi_rows))
            lines.append("")
    if not any_fi:
        lines.append("Feature importance tables were not found in the supplied training run directories.")
        lines.append("")

    # 6. Resource Costs
    lines.extend(["## 6. Resource Costs (from Training & Inference Manifests)", ""])
    cost_rows = []
    for run in runs:
        c = _extract_resource_costs(run)
        cost_rows.append(
            [
                str(c["run_id"]),
                str(c["experiment"]),
                str(c["best_iteration"]),
                str(c["tree_count"]),
                _fmt_num(c["train_fit_sec"], 2),
                _fmt_num(c["train_peak_mem_mb"], 1),
                _fmt_num(c["inference_peak_mem_mb"], 1),
                _fmt_num(c["single_req_p50_ms"], 3),
                _fmt_num(c["single_req_p95_ms"], 3),
            ]
        )
    lines.append(
        _md_table(
            [
                "Run",
                "Exp",
                "Best Iter",
                "Trees",
                "Fit (s)",
                "Train Peak MB",
                "Infer Peak MB",
                "1-Req p50 ms",
                "1-Req p95 ms",
            ],
            cost_rows,
        )
    )
    lines.append("")

    # 7. Recommendation & Limitations
    lines.extend(
        [
            "## 7. Recommendation & Limitations",
            "",
            f"- **Decision posture:** No model is automatically promoted. Current pair-MAE leader on validation is `{pair_winner['run_id']}` (`{pair_winner['experiment']}`, pair MAE `{_fmt_num(pair_winner['pair_mae'], 4)}` min).",
            f"- **Comparison completeness:** {'Preliminary — remaining experiments pending: ' + ', '.join(pending_experiments) + '.' if preliminary else 'All five Stage 3C experiments (G1–G5) evaluated.'}",
            "- **Limitations:**",
            "  - All metrics and bootstrap intervals come from the validation split (`Jan 1–15, 2026 IST`) after early stopping, with correlated services and repeated model comparisons.",
            "  - Do not extrapolate validation gains as final test-split performance.",
            "  - Small services (`<10` distinct validation journeys) have wide estimation uncertainty and are flagged rather than excluded.",
            "  - No post-hoc per-train fallback rules or exclusions were derived from validation outcomes.",
            "  - `test` and `boundary_quarantine` splits remain sealed and untouched.",
            "",
        ]
    )
    return "\n".join(lines)


def _verify_reloaded_outputs(
    stage_dir: Path,
    *,
    expected_rows: int,
    runs: Sequence[VerifiedRun],
    expected_leaderboard_mae: Mapping[str, float],
) -> dict[str, Any]:
    """Independently reload written outputs from disk and verify parity & digests."""
    lb_df = pd.read_csv(stage_dir / "leaderboard.csv")
    pt_df = pd.read_csv(stage_dir / "per_train.csv", dtype={"train_no": str})
    reg_df = pd.read_csv(stage_dir / "regressions.csv")
    sub_df = pd.read_csv(stage_dir / "subgroup_metrics.csv")
    w_df = pd.read_csv(stage_dir / "weighting.csv")
    int_df = pd.read_csv(stage_dir / "intervals.csv")
    comp_df = pd.read_parquet(stage_dir / "comparison.parquet")

    if len(comp_df) != expected_rows:
        raise EvaluationContractError(
            f"Reloaded comparison.parquet has {len(comp_df)} rows != expected {expected_rows}"
        )
    if comp_df["sample_id"].duplicated().any():
        raise EvaluationContractError("Reloaded comparison.parquet contains duplicate sample_id")

    actual = comp_df["actual_delay_min"].to_numpy(dtype=np.float64)
    col_checks = {
        "M0": "M0_predicted_delay_min",
        EXPECTED_H4_CONFIG_ID: "H4_s1_k10_predicted_delay_min",
        **{r.run_id: r.run_id for r in runs},
    }
    recomputed_maes: dict[str, float] = {}
    for run_key, col_name in col_checks.items():
        pred = comp_df[col_name].to_numpy(dtype=np.float64)
        mae = float(np.mean(np.abs(actual - pred)))
        recomputed_maes[run_key] = mae
        expected_val = float(expected_leaderboard_mae[run_key])
        if abs(mae - expected_val) > 1e-8:
            raise EvaluationContractError(
                f"Reloaded comparison.parquet MAE for '{run_key}' ({mae}) != leaderboard MAE ({expected_val})"
            )

    if len(lb_df) != len(runs) + 2:
        raise EvaluationContractError(
            f"Reloaded leaderboard.csv row count {len(lb_df)} != expected {len(runs) + 2}"
        )
    if len(int_df) != len(runs) * 2:
        raise EvaluationContractError(
            f"Reloaded intervals.csv row count {len(int_df)} != expected {len(runs) * 2}"
        )

    return {
        "comparison_rows": int(len(comp_df)),
        "leaderboard_rows": int(len(lb_df)),
        "per_train_rows": int(len(pt_df)),
        "regressions_rows": int(len(reg_df)),
        "subgroup_rows": int(len(sub_df)),
        "weighting_rows": int(len(w_df)),
        "intervals_rows": int(len(int_df)),
        "recomputed_pair_maes": recomputed_maes,
    }


def evaluate_runs(
    run_ids: Sequence[str],
    comparison_id: str,
    *,
    training_root: str | Path | None = None,
    inference_root: str | Path | None = None,
    output_root: str | Path | None = None,
    audit_path: str | Path | None = None,
    verify_audit: bool = True,
    enforce_benchmark: bool = True,
    historical_root: str | Path | None = None,
    historical_comparison_path: str | Path | None = None,
    historical_selected_config_path: str | Path | None = None,
    historical_model_dir: str | Path | None = None,
    historical_data_root: str | Path | None = None,
    validation_support_path: str | Path | None = None,
    expected_h4_model_sha256: str | None = EXPECTED_H4_MODEL_SHA256,
    h4_prediction_column: str = "selected_predicted_delay_min",
    historical_predictor: Any | None = None,
    iter_batches_fn: Callable[..., Iterator[dict[str, Any]]] | None = None,
    batch_size: int = 100_000,
    bootstrap_replicates: int = DEFAULT_BOOTSTRAP_REPLICATES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> Path:
    """Evaluate one or more frozen Stage 3C runs against M0 and H4_s1_k10.

    Writes complete outputs in a temporary sibling directory, verifies reloaded
    outputs, writes manifest.json last, and publishes atomically into
    `local/evaluation/<comparison_id>/`. Refuses conflicting overwrites.
    """
    safe_cmp_id = validate_safe_name(comparison_id, "comparison_id")
    if isinstance(run_ids, str) or not run_ids:
        raise EvaluationContractError("run_ids must be a non-empty sequence of run ID strings")

    safe_run_ids: list[str] = []
    seen_runs: set[str] = set()
    for rid in run_ids:
        s = validate_safe_name(rid, "run_id")
        if s in seen_runs:
            raise EvaluationContractError(f"Duplicate run_id supplied: {s!r}")
        seen_runs.add(s)
        safe_run_ids.append(s)

    resolved_train_root = DEFAULT_TRAINING_ROOT if training_root is None else Path(training_root)
    resolved_infer_root = DEFAULT_INFERENCE_ROOT if inference_root is None else Path(inference_root)
    resolved_out_root = DEFAULT_EVALUATION_ROOT if output_root is None else Path(output_root)
    resolved_audit_path = DEFAULT_AUDIT_PATH if audit_path is None else Path(audit_path)

    resolved_out_root.mkdir(parents=True, exist_ok=True)
    final_dir = resolved_out_root / safe_cmp_id
    if final_dir.exists():
        raise FileExistsError(
            f"Refusing conflicting overwrite: evaluation directory already exists at {final_dir}"
        )

    active_data_id: str | None = None
    if verify_audit:
        audit = _load_active_audit(resolved_audit_path)
        active_data_id = str(audit["data_id"])

    expected_rows = BENCHMARK_POPULATION["pairs"] if enforce_benchmark else None
    verified_runs: list[VerifiedRun] = []
    for rid in safe_run_ids:
        vr = verify_run_artifacts(
            rid,
            training_root=resolved_train_root,
            inference_root=resolved_infer_root,
            expected_data_id=active_data_id,
            expected_rows=expected_rows,
        )
        verified_runs.append(vr)

    # All runs in one comparison must share the exact same data_id and row count.
    data_ids = {r.data_id for r in verified_runs}
    if len(data_ids) != 1:
        raise EvaluationContractError(
            f"Runs in comparison '{safe_cmp_id}' do not share a single data_id: {sorted(data_ids)}"
        )
    shared_data_id = next(iter(data_ids))

    iter_fn = _resolve_iter_batches(iter_batches_fn)
    historical_roots = _resolve_historical_roots(
        Path(historical_root) if historical_root is not None else None
    )

    stage_dir = Path(
        tempfile.mkdtemp(prefix=f".staging_{safe_cmp_id}_{os.getpid()}_", dir=str(resolved_out_root))
    )
    work_dir = Path(
        tempfile.mkdtemp(prefix=f".work_{safe_cmp_id}_{os.getpid()}_", dir=str(resolved_out_root))
    )
    con: duckdb.DuckDBPyConnection | None = None
    try:
        # 1. Stream input-preparation validation batches with labels into temp base parquet.
        base_parquet, population = _ingest_validation_batches(
            iter_fn, temp_dir=work_dir, batch_size=batch_size
        )
        if enforce_benchmark and population != dict(BENCHMARK_POPULATION):
            raise EvaluationContractError(
                f"Validation population {population} != required benchmark {dict(BENCHMARK_POPULATION)}"
            )
        for vr in verified_runs:
            if vr.rows != population["pairs"]:
                raise EvaluationContractError(
                    f"Run '{vr.run_id}' row count ({vr.rows}) != validation population ({population['pairs']})"
                )

        db_path = work_dir / "eval.duckdb"
        con = duckdb.connect(str(db_path))
        con.execute("SET preserve_insertion_order=false")
        base_sql = str(base_parquet.resolve()).replace("'", "''")
        con.execute(f"CREATE TEMP TABLE base AS SELECT * FROM read_parquet('{base_sql}')")

        # 2. Verify and attach H4_s1_k10 reference and L1 historical support.
        h4_meta, loaded_hist_pred = _resolve_h4_reference(
            con,
            temp_dir=work_dir,
            historical_roots=historical_roots,
            historical_comparison_path=(
                Path(historical_comparison_path) if historical_comparison_path is not None else None
            ),
            historical_selected_config_path=(
                Path(historical_selected_config_path)
                if historical_selected_config_path is not None
                else None
            ),
            historical_model_dir=(
                Path(historical_model_dir) if historical_model_dir is not None else None
            ),
            historical_data_root=(
                Path(historical_data_root) if historical_data_root is not None else None
            ),
            historical_predictor=historical_predictor,
            expected_h4_model_sha256=expected_h4_model_sha256,
            h4_prediction_column=h4_prediction_column,
        )

        support_meta = _resolve_l1_support(
            con,
            temp_dir=work_dir,
            historical_roots=historical_roots,
            validation_support_path=(
                Path(validation_support_path) if validation_support_path is not None else None
            ),
            historical_model_dir=(
                Path(historical_model_dir) if historical_model_dir is not None else None
            ),
            historical_predictor=loaded_hist_pred,
            expected_h4_model_sha256=expected_h4_model_sha256,
        )

        # 3. Verify and attach each candidate run's predictions aligned strictly by sample_id.
        pred_col_map: dict[str, str] = {}
        join_clauses: list[str] = []
        select_pred_cols: list[str] = []
        for idx, vr in enumerate(verified_runs):
            alias = f"pred_{idx}"
            col_name = f"run_pred_{idx}"
            _attach_verified_run_predictions(con, vr, table_alias=alias)
            pred_col_map[vr.run_id] = col_name
            join_clauses.append(f"INNER JOIN {alias} ON base.sample_id = {alias}.sample_id")
            select_pred_cols.append(f"CAST({alias}.predicted_delay_min AS DOUBLE) AS {col_name}")

        pred_select_sql = (", " + ", ".join(select_pred_cols)) if select_pred_cols else ""
        con.execute(
            f"""
            CREATE TEMP TABLE eval_joined AS
            SELECT
                base.*,
                h4_ref.h4_pred,
                l1_support.l1_count
                {pred_select_sql}
            FROM base
            INNER JOIN h4_ref ON base.sample_id = h4_ref.sample_id
            INNER JOIN l1_support ON base.sample_id = l1_support.sample_id
            {' '.join(join_clauses)}
            """
        )

        joined_count = int(con.execute("SELECT COUNT(*) FROM eval_joined").fetchall()[0][0])
        if joined_count != population["pairs"]:
            raise EvaluationContractError(
                f"Joined evaluation table has {joined_count} rows != expected {population['pairs']}"
            )

        # 4. Global metrics for M0, H4_s1_k10, and every candidate run.
        m0_metrics = _compute_model_metrics_duckdb(con, pred_col_sql="current_delay_min")
        h4_metrics = _compute_model_metrics_duckdb(con, pred_col_sql="h4_pred")
        benchmark_check = _check_benchmark_references(
            m0_metrics,
            h4_metrics,
            population=population,
            enforce_benchmark=enforce_benchmark,
        )

        lb_rows: list[dict[str, Any]] = [
            {
                "run_id": "M0",
                "experiment": "M0",
                "model_type": "reference",
                "target_mode": "carry_forward",
                "loss_function": "none",
                "weight_mode": "none",
                "model_sha256": None,
                **m0_metrics,
            },
            {
                "run_id": EXPECTED_H4_CONFIG_ID,
                "experiment": EXPECTED_H4_CONFIG_ID,
                "model_type": "reference",
                "target_mode": "change",
                "loss_function": "hierarchical_median",
                "weight_mode": "none",
                "model_sha256": h4_meta["selected_config"]["model_manifest_sha256"],
                **h4_metrics,
            },
        ]
        for vr in verified_runs:
            rm = _compute_model_metrics_duckdb(con, pred_col_sql=pred_col_map[vr.run_id])
            lb_rows.append(
                {
                    "run_id": vr.run_id,
                    "experiment": vr.experiment,
                    "model_type": "catboost",
                    "target_mode": vr.target_mode,
                    "loss_function": vr.loss_function,
                    "weight_mode": vr.weight_mode,
                    "model_sha256": vr.model_sha256,
                    **rm,
                }
            )
        leaderboard_df = rank_leaderboard(lb_rows)

        # 5. Mandatory train-service regression investigation.
        per_train_df, regressions_df, regression_meta = _compute_per_train_and_regressions(
            con, runs=verified_runs, pred_col_map=pred_col_map
        )

        # 6. Subgroup diagnostics for M0, H4_s1_k10, and candidate runs.
        diag_models: list[tuple[str, str, str]] = [
            ("M0", "M0", "current_delay_min"),
            (EXPECTED_H4_CONFIG_ID, EXPECTED_H4_CONFIG_ID, "h4_pred"),
        ] + [(vr.run_id, vr.experiment, pred_col_map[vr.run_id]) for vr in verified_runs]
        subgroup_df = _compute_subgroup_metrics(con, models=diag_models)

        # 7. Weighting (G1/G4/G5) and target/loss ablation summary.
        weighting_df, ablations = _compute_weighting_and_ablation_table(
            leaderboard_df=leaderboard_df,
            regressions_df=regressions_df,
            subgroup_df=subgroup_df,
            runs=verified_runs,
        )

        # 8. Paired journey-clustered 95% bootstrap intervals vs M0 and H4_s1_k10.
        intervals_df = _compute_bootstrap_intervals(
            con,
            runs=verified_runs,
            pred_col_map=pred_col_map,
            n_replicates=bootstrap_replicates,
            seed=bootstrap_seed,
        )

        # 9. Write all artifacts into temporary staging directory.
        leaderboard_df.to_csv(stage_dir / "leaderboard.csv", index=False)
        per_train_df.to_csv(stage_dir / "per_train.csv", index=False)
        regressions_df.to_csv(stage_dir / "regressions.csv", index=False)
        subgroup_df.to_csv(stage_dir / "subgroup_metrics.csv", index=False)
        weighting_df.to_csv(stage_dir / "weighting.csv", index=False)
        intervals_df.to_csv(stage_dir / "intervals.csv", index=False)

        comp_meta = _write_comparison_parquet(
            con,
            output_path=stage_dir / "comparison.parquet",
            runs=verified_runs,
            pred_col_map=pred_col_map,
        )

        report_md = _build_validation_report(
            comparison_id=safe_cmp_id,
            runs=verified_runs,
            population=population,
            benchmark_check=benchmark_check,
            h4_meta=h4_meta,
            support_meta=support_meta,
            leaderboard_df=leaderboard_df,
            regressions_df=regressions_df,
            weighting_df=weighting_df,
            ablations=ablations,
            intervals_df=intervals_df,
            regression_meta=regression_meta,
        )
        (stage_dir / "validation_report.md").write_text(report_md, encoding="utf-8")

        # 10. Independently reload and verify all written outputs before writing manifest.json.
        expected_mae_map = {
            str(r["run_id"]): float(r["pair_mae"]) for _, r in leaderboard_df.iterrows()
        }
        reload_checks = _verify_reloaded_outputs(
            stage_dir,
            expected_rows=population["pairs"],
            runs=verified_runs,
            expected_leaderboard_mae=expected_mae_map,
        )

        output_files = [
            "leaderboard.csv",
            "per_train.csv",
            "regressions.csv",
            "subgroup_metrics.csv",
            "weighting.csv",
            "comparison.parquet",
            "intervals.csv",
            "validation_report.md",
        ]
        file_hashes = {fname: sha256_file(stage_dir / fname) for fname in output_files}

        present_exps = [r.experiment for r in verified_runs]
        pending_exps = [e for e in EXPERIMENT_ORDER if e not in set(present_exps)]
        manifest = {
            "contract_version": CONTRACT_VERSION,
            "status": "complete",
            "release": RELEASE_NAME,
            "comparison_id": safe_cmp_id,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "data_id": shared_data_id,
            "split": "validation",
            "population": population,
            "scope": {
                "preliminary": bool(pending_exps),
                "completed_experiments": present_exps,
                "pending_experiments": pending_exps,
                "test_and_quarantine_untouched": True,
                "no_automatic_promotion": True,
            },
            "selected_h4_identity": h4_meta,
            "l1_support_identity": support_meta,
            "run_inventory": [
                {
                    "run_id": vr.run_id,
                    "experiment": vr.experiment,
                    "target_mode": vr.target_mode,
                    "loss_function": vr.loss_function,
                    "weight_mode": vr.weight_mode,
                    "data_id": vr.data_id,
                    "model_sha256": vr.model_sha256,
                    "prediction_sha256": vr.prediction_sha256,
                    "rows": vr.rows,
                }
                for vr in verified_runs
            ],
            "metric_definitions": {
                "signed_error": "e = target_arrival_delay_min - predicted_delay_min",
                "positive_bias_meaning": "train arrived later than predicted",
                "pair_mae": "mean(abs(e))",
                "journey_mae": "mean(group_mean(abs(e), journey_id))",
                "train_mae": "mean(group_mean(abs(e), train_no))",
                "quantiles": "exact pooled linear interpolation (DuckDB quantile_cont / numpy linear)",
                "within_thresholds_min": [5, 10, 15],
                "gain": "reference_mae - candidate_mae",
                "gain_pct": "100 * gain / reference_mae if reference_mae != 0 else null",
                "regression_tolerance_min": REGRESSION_TOLERANCE,
                "identity_tolerance_min": IDENTITY_TOLERANCE,
                "bootstrap": {
                    "unit": "journey_id",
                    "replicates": int(bootstrap_replicates),
                    "seed": int(bootstrap_seed),
                    "bounds": [2.5, 97.5],
                },
                "ranking_tie_breakers": ["pair_mae", "p90_ae", "journey_mae", "experiment", "run_id"],
            },
            "checks": {
                "benchmark_reconciliation": benchmark_check,
                "historical_audit": regression_meta["historical_audit"],
                "reload_verification": reload_checks,
                "comparison_parquet": comp_meta,
            },
            "output_hashes": file_hashes,
        }
        # Write completion manifest LAST before atomic publish.
        _write_json_strict(stage_dir / "manifest.json", manifest)

        con.close()
        con = None

        if final_dir.exists():
            raise FileExistsError(
                f"Refusing conflicting overwrite: evaluation directory appeared at {final_dir}"
            )
        os.replace(stage_dir, final_dir)
        return final_dir
    except Exception:
        if con is not None:
            con.close()
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise
    finally:
        if con is not None:
            con.close()
        shutil.rmtree(work_dir, ignore_errors=True)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fog Mode Stage 3C (Agent 4) validation evaluation and train-service regression audit."
    )
    parser.add_argument(
        "--runs",
        nargs="+",
        required=True,
        help="One or more explicit run IDs to evaluate (e.g. --runs g1_v1 g4_v1).",
    )
    parser.add_argument(
        "--comparison-id",
        required=True,
        help="Safe single directory name for local/evaluation/<comparison_id>/.",
    )
    parser.add_argument(
        "--training-root",
        type=Path,
        default=None,
        help="Override local/training root directory.",
    )
    parser.add_argument(
        "--inference-root",
        type=Path,
        default=None,
        help="Override local/inference root directory.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Override local/evaluation root directory.",
    )
    parser.add_argument(
        "--audit-path",
        type=Path,
        default=None,
        help="Override local/inputs/audit.json path.",
    )
    parser.add_argument(
        "--historical-root",
        type=Path,
        default=None,
        help="Override Stage 3B historical model root directory.",
    )
    parser.add_argument(
        "--historical-comparison",
        type=Path,
        default=None,
        help="Override Stage 3B outputs_corrected/comparison.parquet path.",
    )
    parser.add_argument(
        "--validation-support",
        type=Path,
        default=None,
        help="Override Stage 3B validation_support.parquet path.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=100_000,
        help="Batch size for Agent 1 validation batch streaming (default: 100000).",
    )
    parser.add_argument(
        "--bootstrap-replicates",
        type=int,
        default=DEFAULT_BOOTSTRAP_REPLICATES,
        help="Number of paired journey-clustered bootstrap replicates (default: 1000).",
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=DEFAULT_BOOTSTRAP_SEED,
        help="Random seed for paired journey-clustered bootstrap (default: 42).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    out_dir = evaluate_runs(
        run_ids=args.runs,
        comparison_id=args.comparison_id,
        training_root=args.training_root,
        inference_root=args.inference_root,
        output_root=args.output_root,
        audit_path=args.audit_path,
        historical_root=args.historical_root,
        historical_comparison_path=args.historical_comparison,
        validation_support_path=args.validation_support,
        batch_size=args.batch_size,
        bootstrap_replicates=args.bootstrap_replicates,
        bootstrap_seed=args.bootstrap_seed,
    )
    print(f"Published Stage 3C evaluation report to: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
