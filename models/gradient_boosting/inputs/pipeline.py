"""Fog Mode Stage 3C (contract 3C-v1) • Input preparation pipeline.

Responsibilities:
  - Read-only freshness, schema, role, join, chronology, and ID-bijection audit
    of V2.2/Release/{context,targets}/{train,validation}.
  - Optional keyed parity verification against an existing Stage 3B prepared
    dataset (models/historical/data/{train,validation}/{features,targets}).
  - Strict 8-column feature preparation (`prepare_features`) shared across
    training and inference.
  - Deterministic, memory-bounded batch streaming (`iter_batches`) with strict
    split whitelisting and zero target-file access in feature-only mode.
  - Global training journey weights (`pair`, `sqrt_journey`, `equal_journey`)
    normalized to global mean 1.0, plus CatBoost Pool construction
    (`build_pools`).

CLI (from repository root):
    py -m models.gradient_boosting.inputs.pipeline --audit
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence
from zoneinfo import ZoneInfo

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None  # type: ignore[assignment]

CONTRACT_VERSION = "3C-v1"
RELEASE_NAME = "V2.2"

CAT: list[str] = [
    "train_no",
    "train_type_normalized",
    "current_station_code",
    "destination_station_code",
    "current_zone",
    "destination_zone",
]
NUM: list[str] = [
    "current_delay_min",
    "scheduled_segment_duration_min",
]
FEATURES: list[str] = CAT + NUM
IDS: list[str] = [
    "sample_id",
    "journey_id",
    "trigger_id",
    "destination_event_id",
]
LABELS: list[str] = [
    "target_arrival_delay_min",
    "target_delay_change_min",
]

ALLOWED_SPLITS: tuple[str, ...] = ("train", "validation")
FORBIDDEN_SPLITS: tuple[str, ...] = ("test", "boundary_quarantine")

TARGET_MODES: tuple[str, ...] = ("change", "direct")
WEIGHT_MODES: tuple[str, ...] = ("pair", "sqrt_journey", "equal_journey")
WEIGHT_ALPHA: dict[str, float] = {
    "pair": 0.0,
    "sqrt_journey": 0.5,
    "equal_journey": 1.0,
}

EXPECTED_COUNTS: dict[str, dict[str, int]] = {
    "train": {"pairs": 3_108_366, "journeys": 32_033, "partitions": 40},
    "validation": {"pairs": 1_518_787, "journeys": 15_702, "partitions": 39},
}

EXPECTED_CONTEXT_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "journey_id",
    "trigger_id",
    "destination_event_id",
    "train_no",
    "journey_date",
    "train_type",
    "train_type_normalized",
    "current_station_code",
    "destination_station_code",
    "current_zone",
    "destination_zone",
    "current_original_seq",
    "destination_original_seq",
    "prediction_timestamp_ist",
    "current_scheduled_arrival_ist",
    "current_actual_arrival_ist",
    "destination_scheduled_arrival_ist",
    "current_delay_min",
    "reporting_latency_min",
    "suspicious_arrival",
    "scheduled_remaining_min",
    "scheduled_segment_duration_min",
    "weather_mapping_valid",
)

EXPECTED_TARGET_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "destination_event_id",
    "destination_actual_arrival_ist",
    "destination_reported_at_ist",
    "target_arrival_delay_min",
    "target_delay_change_min",
    "actual_remaining_min",
)

REQUIRED_NEW_V22_CONTEXT_COLUMNS: tuple[str, ...] = (
    "train_type_normalized",
    "suspicious_arrival",
    "weather_mapping_valid",
)

ELIGIBLE_FEATURE_ROLES: frozenset[str] = frozenset(
    {
        "prediction_time_available",
        "schedule_assumption_required",
    }
)

TRAIN_TYPE_MAP: dict[str, str] = {
    "MAIL/EXPRESS": "MEX",
    "SUPERFAST": "SUF",
    "EMU - DELHI": "EMU",
}

TARGET_IDENTITY_ATOL: float = 1e-8
FLOAT32_WEIGHT_RTOL: float = 1e-6
FLOAT32_WEIGHT_ATOL: float = 1e-6

IST = ZoneInfo("Asia/Kolkata")
TRAIN_END_EXCLUSIVE_IST = datetime(2026, 1, 1, 0, 0, 0, tzinfo=IST)
VALIDATION_START_INCLUSIVE_IST = datetime(2026, 1, 1, 0, 0, 0, tzinfo=IST)
VALIDATION_END_EXCLUSIVE_IST = datetime(2026, 1, 16, 0, 0, 0, tzinfo=IST)

REPO_ROOT = Path(__file__).resolve().parents[3]
G_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_ROOT = REPO_ROOT / "V2.2" / "Release"
DEFAULT_PREPARED_ROOT = REPO_ROOT / "models" / "historical" / "data"
DEFAULT_AUDIT_DIR = G_ROOT / "local" / "inputs"


class DataIntegrityError(ValueError):
    """Raised on any schema, contract, freshness, alignment, or integrity error."""


def _require_allowed_split(split: str) -> str:
    if not isinstance(split, str) or split not in ALLOWED_SPLITS:
        raise ValueError(
            f"Split {split!r} is not permitted. Allowed splits are {ALLOWED_SPLITS}. "
            f"Access to {FORBIDDEN_SPLITS} is strictly forbidden."
        )
    return split


def _require_safe_path_not_forbidden(path: Path) -> None:
    parts_lower = {p.lower() for p in path.parts}
    for forbidden in FORBIDDEN_SPLITS:
        if forbidden in parts_lower:
            raise DataIntegrityError(
                f"Forbidden split segment {forbidden!r} encountered in path: {path}"
            )


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _compute_data_id(inventory: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(inventory).encode("utf-8")).hexdigest()


def _relative_posix(path: Path, base: Path) -> str:
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return path.name


def _get_git_revision(repo_root: Path) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0:
            rev = proc.stdout.strip()
            if rev:
                return rev
    except Exception:
        pass
    return None


def _get_process_rss_bytes() -> int | None:
    if psutil is not None:
        try:
            return int(psutil.Process(os.getpid()).memory_info().rss)
        except Exception:
            return None
    return None


def _assert_finite_json(obj: Any, path_label: str = "root") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise DataIntegrityError(f"Non-finite float at {path_label}: {obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_finite_json(v, f"{path_label}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _assert_finite_json(v, f"{path_label}[{i}]")


def _load_release_policy(source_root: Path) -> tuple[dict[str, Any], Path]:
    policy_path = source_root / "column_policy.json"
    if not policy_path.is_file():
        raise FileNotFoundError(f"Missing release column_policy.json: {policy_path}")
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    if not isinstance(policy, dict):
        raise DataIntegrityError(f"Invalid column_policy.json structure in {policy_path}")

    tables = policy.get("tables")
    if not isinstance(tables, dict):
        raise DataIntegrityError("column_policy.json missing 'tables' section")
    ctx_table = tables.get("prediction_context.parquet")
    tgt_table = tables.get("prediction_targets.parquet")
    if not isinstance(ctx_table, dict) or not isinstance(tgt_table, dict):
        raise DataIntegrityError(
            "column_policy.json missing prediction_context.parquet or prediction_targets.parquet"
        )

    if len(ctx_table) != 24:
        raise DataIntegrityError(
            f"Expected 24 context fields in column_policy.json, got {len(ctx_table)}"
        )
    if tuple(ctx_table.keys()) != EXPECTED_CONTEXT_COLUMNS:
        raise DataIntegrityError(
            f"Context column order/names mismatch policy contract: "
            f"expected {list(EXPECTED_CONTEXT_COLUMNS)}, got {list(ctx_table.keys())}"
        )
    if len(tgt_table) != 7:
        raise DataIntegrityError(
            f"Expected 7 target fields in column_policy.json, got {len(tgt_table)}"
        )
    if tuple(tgt_table.keys()) != EXPECTED_TARGET_COLUMNS:
        raise DataIntegrityError(
            f"Target column order/names mismatch policy contract: "
            f"expected {list(EXPECTED_TARGET_COLUMNS)}, got {list(tgt_table.keys())}"
        )

    allowlist = policy.get("ml_feature_allowlist", {})
    allowed_cols = allowlist.get("columns", [])
    if set(allowed_cols) != set(FEATURES) or len(allowed_cols) != len(FEATURES):
        raise DataIntegrityError(
            f"ml_feature_allowlist.columns mismatch: expected set {FEATURES}, got {allowed_cols}"
        )

    denied = {
        col
        for group in policy.get("denylist_prohibited_categories", {}).values()
        for col in group
    }
    for col in FEATURES:
        if col in denied:
            raise DataIntegrityError(f"Feature {col!r} appears in denylist_prohibited_categories")
        role = ctx_table.get(col)
        if role not in ELIGIBLE_FEATURE_ROLES:
            raise DataIntegrityError(
                f"Feature {col!r} has ineligible role {role!r} in column_policy.json; "
                f"eligible roles are {sorted(ELIGIBLE_FEATURE_ROLES)}"
            )
    for col in IDS:
        role = ctx_table.get(col)
        if role != "identifier_only":
            raise DataIntegrityError(
                f"Identifier {col!r} must have role 'identifier_only' in context policy, got {role!r}"
            )
    for col in LABELS:
        role = tgt_table.get(col)
        if role != "target_only":
            raise DataIntegrityError(
                f"Target {col!r} must have role 'target_only' in targets policy, got {role!r}"
            )
    return policy, policy_path


def _load_release_feature_selector(source_root: Path):
    features_path = source_root / "code" / "features.py"
    if not features_path.is_file():
        raise FileNotFoundError(f"Missing release feature selector: {features_path}")
    spec = importlib.util.spec_from_file_location("_v22_release_features", features_path)
    if spec is None or spec.loader is None:
        raise DataIntegrityError(f"Unable to load release feature selector module: {features_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "select_features") or not hasattr(module, "validate_feature_allowlist"):
        raise DataIntegrityError(
            f"Release feature selector {features_path} missing select_features/validate_feature_allowlist"
        )
    return module, features_path


def _resolve_explicit_split_roots(
    source_root: Path,
    split: str,
    *,
    include_targets: bool,
) -> tuple[Path, Path | None]:
    _require_allowed_split(split)
    base = Path(source_root).resolve()
    ctx_dir = base / "context" / split
    _require_safe_path_not_forbidden(ctx_dir)
    if not ctx_dir.is_dir():
        raise FileNotFoundError(f"Missing source context directory for {split!r}: {ctx_dir}")
    if not include_targets:
        return ctx_dir, None
    tgt_dir = base / "targets" / split
    _require_safe_path_not_forbidden(tgt_dir)
    if not tgt_dir.is_dir():
        raise FileNotFoundError(f"Missing source targets directory for {split!r}: {tgt_dir}")
    return ctx_dir, tgt_dir


def _list_parquet_names(directory: Path) -> list[str]:
    _require_safe_path_not_forbidden(directory)
    names = sorted(
        p.name for p in directory.iterdir() if p.is_file() and p.suffix == ".parquet"
    )
    if not names:
        raise DataIntegrityError(f"No Parquet files found in {directory}")
    return names


def _verified_partition_pairs(source_root: Path, split: str) -> tuple[Path, Path, list[str]]:
    ctx_dir, tgt_dir = _resolve_explicit_split_roots(source_root, split, include_targets=True)
    assert tgt_dir is not None
    ctx_names = _list_parquet_names(ctx_dir)
    tgt_names = _list_parquet_names(tgt_dir)
    only_ctx = sorted(set(ctx_names) - set(tgt_names))
    only_tgt = sorted(set(tgt_names) - set(ctx_names))
    if only_ctx or only_tgt:
        raise DataIntegrityError(
            f"Partition filename mismatch in split '{split}': "
            f"only_in_context={only_ctx}, only_in_targets={only_tgt}"
        )
    return ctx_dir, tgt_dir, ctx_names


def _validate_context_schema_columns(
    table: pa.Table,
    policy: Mapping[str, Any],
    path: Path,
) -> None:
    actual_cols = list(table.schema.names)
    expected_cols = list(policy["tables"]["prediction_context.parquet"].keys())
    if len(actual_cols) == 21:
        raise DataIntegrityError(
            f"Stale 21-column context schema detected in {path}; expected 24 V2.2 columns"
        )
    missing_new = [c for c in REQUIRED_NEW_V22_CONTEXT_COLUMNS if c not in actual_cols]
    if missing_new:
        raise DataIntegrityError(
            f"Context partition {path} missing required V2.2 columns: {missing_new}"
        )
    if actual_cols != expected_cols:
        raise DataIntegrityError(
            f"Context schema mismatch in {path}: expected {len(expected_cols)} columns "
            f"{expected_cols}, got {len(actual_cols)} columns {actual_cols}"
        )
    sample_field = table.schema.field("sample_id")
    if not pa.types.is_int64(sample_field.type):
        raise DataIntegrityError(
            f"Context {path}: sample_id must be int64, got {sample_field.type}"
        )


def _validate_target_schema_columns(
    table: pa.Table,
    policy: Mapping[str, Any],
    path: Path,
) -> None:
    actual_cols = list(table.schema.names)
    expected_cols = list(policy["tables"]["prediction_targets.parquet"].keys())
    if actual_cols != expected_cols:
        raise DataIntegrityError(
            f"Target schema mismatch in {path}: expected {len(expected_cols)} columns "
            f"{expected_cols}, got {len(actual_cols)} columns {actual_cols}"
        )
    sample_field = table.schema.field("sample_id")
    if not pa.types.is_int64(sample_field.type):
        raise DataIntegrityError(
            f"Target {path}: sample_id must be int64, got {sample_field.type}"
        )


def _extract_strict_int64(series: pd.Series, label: str) -> np.ndarray:
    if series.isna().any():
        raise DataIntegrityError(f"{label} contains null values")
    dtype = series.dtype
    if pd.api.types.is_bool_dtype(dtype) or not pd.api.types.is_integer_dtype(dtype):
        raise DataIntegrityError(f"{label} must be strict integer (int64), got dtype={dtype}")
    if dtype != np.int64:
        # Check exact representability in int64 without silent float coercion
        vals = series.to_numpy(copy=False)
        if np.issubdtype(vals.dtype, np.unsignedinteger) and np.any(vals > np.iinfo(np.int64).max):
            raise DataIntegrityError(f"{label} overflows signed int64")
        return vals.astype(np.int64, copy=False)
    return series.to_numpy(dtype=np.int64, copy=False)


def _assert_unique_same_ids(
    context: pd.DataFrame,
    target: pd.DataFrame,
    partition_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    ctx_ids = _extract_strict_int64(context["sample_id"], f"{partition_name}:context.sample_id")
    tgt_ids = _extract_strict_int64(target["sample_id"], f"{partition_name}:target.sample_id")

    ctx_unique = np.unique(ctx_ids)
    if len(ctx_unique) != len(ctx_ids):
        raise DataIntegrityError(
            f"Duplicate sample_id in context partition {partition_name}: "
            f"rows={len(ctx_ids)}, unique={len(ctx_unique)}"
        )
    tgt_unique = np.unique(tgt_ids)
    if len(tgt_unique) != len(tgt_ids):
        raise DataIntegrityError(
            f"Duplicate sample_id in target partition {partition_name}: "
            f"rows={len(tgt_ids)}, unique={len(tgt_unique)}"
        )
    if len(ctx_ids) != len(tgt_ids) or not np.array_equal(ctx_unique, tgt_unique):
        only_ctx = np.setdiff1d(ctx_unique, tgt_unique)
        only_tgt = np.setdiff1d(tgt_unique, ctx_unique)
        raise DataIntegrityError(
            f"sample_id set mismatch in partition {partition_name}: "
            f"context_rows={len(ctx_ids)}, target_rows={len(tgt_ids)}, "
            f"only_in_context={len(only_ctx)}, only_in_targets={len(only_tgt)}"
        )
    return ctx_ids, tgt_ids


def _align_to_context_by_int64_sample_id(
    ctx_ids: np.ndarray,
    target: pd.DataFrame,
    tgt_ids: np.ndarray,
    partition_name: str,
) -> pd.DataFrame:
    if np.array_equal(ctx_ids, tgt_ids):
        return target.reset_index(drop=True)
    # Sort-and-searchsorted in exact int64 space avoids float64 coercion for >2^53 IDs
    order = np.argsort(tgt_ids, kind="mergesort")
    sorted_tgt = tgt_ids[order]
    pos = np.searchsorted(sorted_tgt, ctx_ids)
    if np.any(pos >= len(sorted_tgt)) or not np.array_equal(sorted_tgt[pos], ctx_ids):
        raise DataIntegrityError(
            f"Failed exact int64 sample_id alignment in partition {partition_name}"
        )
    aligned = target.iloc[order[pos]].reset_index(drop=True)
    aligned_ids = _extract_strict_int64(
        aligned["sample_id"], f"{partition_name}:aligned_target.sample_id"
    )
    if not np.array_equal(ctx_ids, aligned_ids):
        raise DataIntegrityError(f"Post-alignment sample_id mismatch in {partition_name}")
    return aligned


def _check_raw_destination_event_ids(
    context: pd.DataFrame,
    aligned_target: pd.DataFrame,
    partition_name: str,
) -> None:
    c_dest = context["destination_event_id"]
    t_dest = aligned_target["destination_event_id"]
    if c_dest.isna().any() or t_dest.isna().any():
        raise DataIntegrityError(
            f"Null raw destination_event_id detected in partition {partition_name}"
        )
    c_is_int = pd.api.types.is_integer_dtype(c_dest.dtype) and not pd.api.types.is_bool_dtype(c_dest.dtype)
    t_is_int = pd.api.types.is_integer_dtype(t_dest.dtype) and not pd.api.types.is_bool_dtype(t_dest.dtype)
    if c_is_int and t_is_int:
        c_arr = _extract_strict_int64(c_dest, f"{partition_name}:context.destination_event_id")
        t_arr = _extract_strict_int64(t_dest, f"{partition_name}:target.destination_event_id")
        if not np.array_equal(c_arr, t_arr):
            mismatches = int(np.sum(c_arr != t_arr))
            raise DataIntegrityError(
                f"Raw destination_event_id mismatch in {partition_name}: {mismatches} rows differ"
            )
    else:
        c_vals = c_dest.astype(object).to_numpy()
        t_vals = t_dest.astype(object).to_numpy()
        if not np.array_equal(c_vals, t_vals):
            mismatches = int(np.sum(c_vals != t_vals))
            raise DataIntegrityError(
                f"Raw destination_event_id mismatch in {partition_name}: {mismatches} rows differ"
            )


def _decode_int64_ids(
    context: pd.DataFrame,
    partition_name: str,
) -> tuple[pd.DataFrame, str, dict[str, np.ndarray] | None]:
    """Decode Stage 3C int64 metadata IDs from sample_id (or verify native int64).

    Returns:
      - ids_df: DataFrame with columns IDS, all strict int64, RangeIndex
      - id_mode: "decoded_from_sample_id" or "native_int64"
      - raw_strings: dict of raw string arrays for global bijection checks (or None if native)
    """
    sample_id = _extract_strict_int64(
        context["sample_id"], f"{partition_name}:context.sample_id"
    )
    if np.any(sample_id < 0):
        raise DataIntegrityError(
            f"Negative sample_id in {partition_name} cannot be decoded into V2.2 integer IDs"
        )

    other_cols = ("journey_id", "trigger_id", "destination_event_id")
    for col in other_cols:
        if context[col].isna().any():
            raise DataIntegrityError(f"Null {col} in context partition {partition_name}")

    all_int = all(
        pd.api.types.is_integer_dtype(context[c].dtype)
        and not pd.api.types.is_bool_dtype(context[c].dtype)
        for c in other_cols
    )
    all_str = all(
        pd.api.types.is_string_dtype(context[c].dtype) or context[c].dtype == object
        for c in other_cols
    )

    journey_id = (sample_id // 1_000_000).astype(np.int64)
    trigger_id = (sample_id // 1_000).astype(np.int64)
    dest_id = (journey_id * 1_000 + (sample_id % 1_000)).astype(np.int64)

    if all_int:
        raw_j = _extract_strict_int64(context["journey_id"], f"{partition_name}:journey_id")
        raw_t = _extract_strict_int64(context["trigger_id"], f"{partition_name}:trigger_id")
        raw_d = _extract_strict_int64(
            context["destination_event_id"], f"{partition_name}:destination_event_id"
        )
        if not (
            np.array_equal(raw_j, journey_id)
            and np.array_equal(raw_t, trigger_id)
            and np.array_equal(raw_d, dest_id)
        ):
            raise DataIntegrityError(
                f"Native int64 IDs in {partition_name} disagree with sample_id encoding formulas"
            )
        ids_df = pd.DataFrame(
            {
                "sample_id": sample_id,
                "journey_id": raw_j,
                "trigger_id": raw_t,
                "destination_event_id": raw_d,
            }
        )
        return ids_df, "native_int64", None

    if not all_str:
        dtypes = {c: str(context[c].dtype) for c in other_cols}
        raise DataIntegrityError(
            f"Mixed or unsupported ID column dtypes in {partition_name}: {dtypes}"
        )

    raw_strings: dict[str, np.ndarray] = {}
    for col in other_cols:
        arr = context[col].astype(object).to_numpy()
        # Reject empty or non-string entries
        for v in arr[:1]:
            if not isinstance(v, str):
                raise DataIntegrityError(
                    f"Expected string raw IDs for {col} in {partition_name}, got {type(v).__name__}"
                )
        raw_strings[col] = arr

    ids_df = pd.DataFrame(
        {
            "sample_id": sample_id,
            "journey_id": journey_id,
            "trigger_id": trigger_id,
            "destination_event_id": dest_id,
        }
    )
    return ids_df, "decoded_from_sample_id", raw_strings


def _validate_train_type_normalization(context: pd.DataFrame, partition_name: str) -> None:
    if "train_type" not in context.columns or "train_type_normalized" not in context.columns:
        raise DataIntegrityError(
            f"Partition {partition_name} missing train_type or train_type_normalized"
        )
    raw = context["train_type"]
    norm = context["train_type_normalized"]
    if raw.isna().any() or norm.isna().any():
        raise DataIntegrityError(
            f"Partition {partition_name} contains null train_type or train_type_normalized"
        )
    expected = raw.astype("string").str.strip().str.upper().replace(TRAIN_TYPE_MAP)
    actual = norm.astype("string")
    mismatch = expected != actual
    if bool(mismatch.any()):
        idx = int(np.flatnonzero(mismatch.to_numpy())[0])
        raise DataIntegrityError(
            f"train_type_normalized mismatch in {partition_name} at row {idx}: "
            f"raw={raw.iloc[idx]!r}, expected={expected.iloc[idx]!r}, actual={actual.iloc[idx]!r}"
        )


def _extract_finite_float64(series: pd.Series, col_name: str) -> np.ndarray:
    dtype = series.dtype
    if pd.api.types.is_bool_dtype(dtype):
        raise DataIntegrityError(f"Numeric feature {col_name!r} cannot have boolean dtype")
    if isinstance(dtype, pd.CategoricalDtype):
        raise DataIntegrityError(f"Numeric feature {col_name!r} cannot be Categorical")
    if dtype == object or pd.api.types.is_string_dtype(dtype):
        # Inspect object/string values explicitly to reject booleans and malformed strings
        out = np.empty(len(series), dtype=np.float64)
        for i, val in enumerate(series.to_numpy(copy=False)):
            if isinstance(val, (bool, np.bool_)):
                raise DataIntegrityError(
                    f"Numeric feature {col_name!r} contains boolean value at index {i}: {val!r}"
                )
            if val is None or (isinstance(val, float) and not math.isfinite(val)):
                raise DataIntegrityError(
                    f"Numeric feature {col_name!r} contains missing/non-finite value at index {i}"
                )
            if isinstance(val, str):
                raise DataIntegrityError(
                    f"Numeric feature {col_name!r} contains string value at index {i}: {val!r}"
                )
            try:
                fval = float(val)
            except (TypeError, ValueError) as exc:
                raise DataIntegrityError(
                    f"Numeric feature {col_name!r} contains malformed value at index {i}: {val!r}"
                ) from exc
            if not math.isfinite(fval):
                raise DataIntegrityError(
                    f"Numeric feature {col_name!r} contains non-finite value at index {i}: {val!r}"
                )
            out[i] = fval
        return out

    if not pd.api.types.is_numeric_dtype(dtype):
        raise DataIntegrityError(
            f"Numeric feature {col_name!r} must be numeric, got dtype={dtype}"
        )

    if series.isna().any():
        raise DataIntegrityError(f"Numeric feature {col_name!r} contains missing/NaN values")

    arr = series.to_numpy(dtype=np.float64, copy=True)
    if not np.all(np.isfinite(arr)):
        raise DataIntegrityError(f"Numeric feature {col_name!r} contains non-finite values")
    return arr


def _extract_valid_cat_strings(series: pd.Series, col_name: str) -> pd.Series:
    dtype = series.dtype
    if pd.api.types.is_bool_dtype(dtype):
        raise DataIntegrityError(f"Categorical feature {col_name!r} cannot be boolean")
    if pd.api.types.is_numeric_dtype(dtype):
        raise DataIntegrityError(
            f"Categorical feature {col_name!r} must be strings, got numeric dtype={dtype}"
        )
    if isinstance(dtype, pd.CategoricalDtype):
        raise DataIntegrityError(
            f"Categorical feature {col_name!r} must be plain strings, not Categorical"
        )
    if series.isna().any():
        raise DataIntegrityError(f"Categorical feature {col_name!r} contains missing/null values")

    raw_vals = series.to_numpy(dtype=object, copy=False)
    # Fast path when dtype is already string/str (Arrow or numpy string)
    if pd.api.types.is_string_dtype(dtype) and dtype != object:
        str_series = series.astype(object)
        raw_vals = str_series.to_numpy(copy=False)

    # Validate every entry is an exact non-empty string (not whitespace-only, not int/float/bool)
    if dtype == object:
        for i, v in enumerate(raw_vals):
            if not isinstance(v, str):
                raise DataIntegrityError(
                    f"Categorical feature {col_name!r} contains non-string value at index {i}: "
                    f"{v!r} ({type(v).__name__})"
                )
            if v == "" or v.strip() == "":
                raise DataIntegrityError(
                    f"Categorical feature {col_name!r} contains empty/blank string at index {i}"
                )
    else:
        stripped = series.astype("string").str.strip()
        if bool((stripped == "").any()):
            idx = int(np.flatnonzero((stripped == "").to_numpy())[0])
            raise DataIntegrityError(
                f"Categorical feature {col_name!r} contains empty/blank string at index {idx}"
            )

    # Store as object-dtype Python strings so CatBoost and pandas preserve exact leading zeros
    # consistently across pandas 2.x and 3.x without Arrow/Categorical conversions.
    return pd.Series(list(raw_vals), dtype=object, name=col_name)


def prepare_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate and prepare an 8-column feature DataFrame in contract order.

    Accepts a pandas DataFrame containing the exact 8 approved feature columns
    (`FEATURES`) in any order. Rejects missing, extra, duplicate, ID, bucket, or
    target columns. Returns a fresh DataFrame in exact contract order `CAT + NUM`
    with RangeIndex, exact non-empty Python strings for `CAT` (preserving
    leading zeros), and finite `float64` values for `NUM` (requiring
    `scheduled_segment_duration_min >= 0` while allowing negative
    `current_delay_min` for legitimate early arrivals).
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"prepare_features expects a pandas DataFrame, got {type(frame).__name__}")

    cols = list(frame.columns)
    if len(cols) != len(set(cols)):
        seen: set[str] = set()
        dups = [c for c in cols if c in seen or seen.add(c)]  # type: ignore[func-returns-value]
        raise DataIntegrityError(f"Input frame contains duplicate columns: {dups}")

    expected_set = set(FEATURES)
    actual_set = set(cols)
    missing = [c for c in FEATURES if c not in actual_set]
    extra = [c for c in cols if c not in expected_set]
    if missing or extra:
        raise DataIntegrityError(
            f"prepare_features requires exact 8 columns {FEATURES}; "
            f"missing={missing}, extra={extra}"
        )

    data: dict[str, Any] = {}
    for col in CAT:
        data[col] = _extract_valid_cat_strings(frame[col], col)

    for col in NUM:
        arr = _extract_finite_float64(frame[col], col)
        if col == "scheduled_segment_duration_min" and np.any(arr < 0.0):
            bad_idx = int(np.flatnonzero(arr < 0.0)[0])
            raise DataIntegrityError(
                f"scheduled_segment_duration_min must be >= 0, got {arr[bad_idx]} at index {bad_idx}"
            )
        data[col] = arr

    out = pd.DataFrame(data, columns=FEATURES)
    out.index = pd.RangeIndex(len(out))
    return out


def _validate_target_values(
    X: pd.DataFrame,
    aligned_target: pd.DataFrame,
    partition_name: str,
) -> pd.DataFrame:
    arr_delay = _extract_finite_float64(
        aligned_target["target_arrival_delay_min"],
        f"{partition_name}:target_arrival_delay_min",
    )
    arr_change = _extract_finite_float64(
        aligned_target["target_delay_change_min"],
        f"{partition_name}:target_delay_change_min",
    )
    cur_delay = X["current_delay_min"].to_numpy(dtype=np.float64, copy=False)
    expected_change = arr_delay - cur_delay
    max_diff = float(np.max(np.abs(arr_change - expected_change))) if len(arr_change) else 0.0
    if not np.allclose(arr_change, expected_change, atol=TARGET_IDENTITY_ATOL, rtol=0.0):
        raise DataIntegrityError(
            f"Target identity violation in {partition_name}: "
            f"max |target_delay_change_min - (target_arrival_delay_min - current_delay_min)| = {max_diff:.3e} "
            f"(atol={TARGET_IDENTITY_ATOL})"
        )
    y_df = pd.DataFrame(
        {
            "target_arrival_delay_min": arr_delay,
            "target_delay_change_min": arr_change,
        },
        columns=LABELS,
    )
    y_df.index = pd.RangeIndex(len(y_df))
    return y_df


def _check_chronology(
    split: str,
    context: pd.DataFrame,
    aligned_target: pd.DataFrame,
    partition_name: str,
) -> dict[str, str]:
    pred_ts = pd.to_datetime(context["prediction_timestamp_ist"])
    dest_rep = pd.to_datetime(aligned_target["destination_reported_at_ist"])
    dest_act = pd.to_datetime(aligned_target["destination_actual_arrival_ist"])

    if pred_ts.isna().any() or dest_rep.isna().any() or dest_act.isna().any():
        raise DataIntegrityError(f"Null timestamp detected in {split}/{partition_name}")

    if pred_ts.dt.tz is None:
        pred_ts = pred_ts.dt.tz_localize(IST)
    else:
        pred_ts = pred_ts.dt.tz_convert(IST)

    if dest_rep.dt.tz is None:
        dest_rep = dest_rep.dt.tz_localize(IST)
    else:
        dest_rep = dest_rep.dt.tz_convert(IST)

    if dest_act.dt.tz is None:
        dest_act = dest_act.dt.tz_localize(IST)
    else:
        dest_act = dest_act.dt.tz_convert(IST)

    if bool((pred_ts >= dest_act).any()):
        raise DataIntegrityError(
            f"Chronology failure in {split}/{partition_name}: prediction_timestamp_ist >= destination_actual_arrival_ist"
        )
    if bool((dest_act > dest_rep).any()):
        raise DataIntegrityError(
            f"Chronology failure in {split}/{partition_name}: destination_actual_arrival_ist > destination_reported_at_ist"
        )

    min_pred = pred_ts.min()
    max_pred = pred_ts.max()
    min_dest_rep = dest_rep.min()
    max_dest_rep = dest_rep.max()

    if split == "train":
        if max_dest_rep >= pd.Timestamp(TRAIN_END_EXCLUSIVE_IST):
            raise DataIntegrityError(
                f"Train chronology cutoff violated in {partition_name}: "
                f"max destination_reported_at_ist={max_dest_rep.isoformat()} >= 2026-01-01T00:00:00+05:30"
            )
    elif split == "validation":
        if min_pred < pd.Timestamp(VALIDATION_START_INCLUSIVE_IST):
            raise DataIntegrityError(
                f"Validation lower chronology cutoff violated in {partition_name}: "
                f"min prediction_timestamp_ist={min_pred.isoformat()} < 2026-01-01T00:00:00+05:30"
            )
        if max_dest_rep >= pd.Timestamp(VALIDATION_END_EXCLUSIVE_IST):
            raise DataIntegrityError(
                f"Validation upper chronology cutoff violated in {partition_name}: "
                f"max destination_reported_at_ist={max_dest_rep.isoformat()} >= 2026-01-16T00:00:00+05:30"
            )

    return {
        "min_prediction_timestamp_ist": min_pred.isoformat(),
        "max_prediction_timestamp_ist": max_pred.isoformat(),
        "min_destination_reported_at_ist": min_dest_rep.isoformat(),
        "max_destination_reported_at_ist": max_dest_rep.isoformat(),
    }


def _check_prepared_partition_parity(
    prepared_root: Path,
    split: str,
    partition_name: str,
    ids_df: pd.DataFrame,
    X: pd.DataFrame,
    y_df: pd.DataFrame,
) -> dict[str, Any]:
    """Verify exact keyed parity against an existing Stage 3B prepared partition."""
    feat_path = prepared_root / split / "features" / partition_name
    tgt_path = prepared_root / split / "targets" / partition_name
    if not feat_path.is_file() or not tgt_path.is_file():
        raise DataIntegrityError(
            f"Prepared cache incomplete for {split}/{partition_name}: "
            f"features_exists={feat_path.is_file()}, targets_exists={tgt_path.is_file()}"
        )

    pf_df = pq.read_table(feat_path).to_pandas()
    pt_df = pq.read_table(tgt_path).to_pandas()

    pf_ids = _extract_strict_int64(pf_df["sample_id"], f"prepared:{split}/{partition_name}:features")
    pt_ids = _extract_strict_int64(pt_df["sample_id"], f"prepared:{split}/{partition_name}:targets")
    src_ids = ids_df["sample_id"].to_numpy(dtype=np.int64, copy=False)

    if len(pf_ids) != len(src_ids) or len(pt_ids) != len(src_ids):
        raise DataIntegrityError(
            f"Prepared row count mismatch for {split}/{partition_name}: "
            f"source={len(src_ids)}, prepared_features={len(pf_ids)}, prepared_targets={len(pt_ids)}"
        )

    pf_aligned = _align_to_context_by_int64_sample_id(
        src_ids, pf_df, pf_ids, f"prepared_features:{partition_name}"
    )
    pt_aligned = _align_to_context_by_int64_sample_id(
        src_ids, pt_df, pt_ids, f"prepared_targets:{partition_name}"
    )

    for col in IDS:
        actual = _extract_strict_int64(pf_aligned[col], f"prepared:{partition_name}:{col}")
        expected = ids_df[col].to_numpy(dtype=np.int64, copy=False)
        if not np.array_equal(actual, expected):
            raise DataIntegrityError(
                f"Prepared cache ID parity mismatch in {split}/{partition_name} column {col}"
            )

    for col in CAT:
        actual = pf_aligned[col].astype(object).to_numpy()
        expected = X[col].astype(object).to_numpy()
        if not np.array_equal(actual, expected):
            raise DataIntegrityError(
                f"Prepared cache categorical parity mismatch in {split}/{partition_name} column {col}"
            )

    for col in NUM:
        actual = _extract_finite_float64(pf_aligned[col], f"prepared:{partition_name}:{col}")
        expected = X[col].to_numpy(dtype=np.float64, copy=False)
        if not np.array_equal(actual, expected):
            raise DataIntegrityError(
                f"Prepared cache numeric parity mismatch in {split}/{partition_name} column {col}"
            )

    for col in LABELS:
        actual = _extract_finite_float64(pt_aligned[col], f"prepared:{partition_name}:{col}")
        expected = y_df[col].to_numpy(dtype=np.float64, copy=False)
        if not np.array_equal(actual, expected):
            raise DataIntegrityError(
                f"Prepared cache label parity mismatch in {split}/{partition_name} column {col}"
            )

    return {
        "features_sha256": _sha256_file(feat_path),
        "targets_sha256": _sha256_file(tgt_path),
        "rows": len(src_ids),
    }


def _check_prepared_cache_availability(
    prepared_root: Path | None,
    split_partition_names: Mapping[str, list[str]],
) -> tuple[bool, str]:
    if prepared_root is None or not prepared_root.exists():
        return False, "not_present"
    for split in ALLOWED_SPLITS:
        f_dir = prepared_root / split / "features"
        t_dir = prepared_root / split / "targets"
        if not f_dir.is_dir() or not t_dir.is_dir():
            return False, f"incomplete_directories_for_{split}"
        f_names = sorted(p.name for p in f_dir.iterdir() if p.is_file() and p.suffix == ".parquet")
        t_names = sorted(p.name for p in t_dir.iterdir() if p.is_file() and p.suffix == ".parquet")
        expected = split_partition_names[split]
        if f_names != expected or t_names != expected:
            raise DataIntegrityError(
                f"Prepared cache partition set mismatch for split '{split}': "
                f"expected={len(expected)}, features={len(f_names)}, targets={len(t_names)}"
            )
    return True, "available"


def compute_journey_weights(
    journey_ids: np.ndarray,
    journey_counts: Mapping[int, int],
    weight_mode: str,
) -> np.ndarray:
    """Compute globally normalized float64 sample weights for a batch or split.

    Given training journey pair counts `N_j` over all training rows:
        raw_w_i = N_{j(i)} ** (-alpha),   alpha in {0.0, 0.5, 1.0}
        normalizer = (sum_j N_j ** (1 - alpha)) / (sum_j N_j)
        w_i = raw_w_i / normalizer
    """
    if weight_mode not in WEIGHT_ALPHA:
        raise ValueError(f"Unsupported weight_mode {weight_mode!r}; expected one of {WEIGHT_MODES}")
    if not journey_counts:
        raise DataIntegrityError("Cannot compute journey weights from empty journey_counts")

    total_rows = sum(int(n) for n in journey_counts.values())
    if total_rows <= 0:
        raise DataIntegrityError("Total training rows must be positive")
    for jid, cnt in journey_counts.items():
        if int(cnt) <= 0:
            raise DataIntegrityError(f"Non-positive journey count for journey_id={jid}: {cnt}")

    alpha = WEIGHT_ALPHA[weight_mode]
    normalizer = sum(float(n) ** (1.0 - alpha) for n in journey_counts.values()) / float(total_rows)

    jids = np.asarray(journey_ids, dtype=np.int64)
    if weight_mode == "pair":
        return np.ones(len(jids), dtype=np.float64)

    # Vectorized sorted-array lookup in exact int64 space
    keys = np.fromiter(journey_counts.keys(), dtype=np.int64, count=len(journey_counts))
    vals = np.fromiter(journey_counts.values(), dtype=np.float64, count=len(journey_counts))
    order = np.argsort(keys)
    sorted_keys = keys[order]
    sorted_vals = vals[order]

    pos = np.searchsorted(sorted_keys, jids)
    if np.any(pos >= len(sorted_keys)) or not np.array_equal(sorted_keys[pos], jids):
        raise DataIntegrityError("Batch contains journey_id missing from training journey counts")

    counts_for_batch = sorted_vals[pos]
    weights = (counts_for_batch ** (-alpha)) / normalizer
    if not np.all(np.isfinite(weights)) or np.any(weights <= 0.0):
        raise DataIntegrityError(f"Computed non-finite or non-positive weights for {weight_mode}")
    return weights.astype(np.float64, copy=False)


def _summarize_weight_modes(journey_counts: Mapping[int, int]) -> list[dict[str, Any]]:
    """Compute exact global diagnostics for all three weight modes from N_j."""
    counts_arr = np.fromiter(journey_counts.values(), dtype=np.int64, count=len(journey_counts))
    n_pairs = int(np.sum(counts_arr))
    n_journeys = int(len(counts_arr))
    if n_pairs <= 0 or n_journeys <= 0:
        raise DataIntegrityError("Journey counts must be non-empty with positive pair counts")

    counts_f = counts_arr.astype(np.float64)
    rows: list[dict[str, Any]] = []
    for mode in WEIGHT_MODES:
        alpha = WEIGHT_ALPHA[mode]
        normalizer = float(np.sum(counts_f ** (1.0 - alpha))) / float(n_pairs)
        per_row_w = (counts_f ** (-alpha)) / normalizer
        journey_totals = counts_f * per_row_w

        total_weight = float(np.sum(journey_totals))
        mean_weight = total_weight / float(n_pairs)
        sum_w_sq = float(np.sum(counts_f * (per_row_w ** 2)))
        ess = (total_weight ** 2) / sum_w_sq

        if not np.all(np.isfinite(per_row_w)) or np.any(per_row_w <= 0.0):
            raise DataIntegrityError(f"Invalid weights generated for mode {mode!r}")
        if not math.isclose(mean_weight, 1.0, rel_tol=1e-12, abs_tol=1e-12):
            raise DataIntegrityError(f"Global mean weight != 1.0 for {mode!r}: {mean_weight}")
        if not math.isclose(total_weight, float(n_pairs), rel_tol=1e-9, abs_tol=1e-6):
            raise DataIntegrityError(
                f"Total weight != pair count for {mode!r}: {total_weight} vs {n_pairs}"
            )
        if mode == "equal_journey":
            min_jt = float(np.min(journey_totals))
            max_jt = float(np.max(journey_totals))
            if not math.isclose(min_jt, max_jt, rel_tol=1e-10, abs_tol=1e-10):
                raise DataIntegrityError(
                    f"equal_journey does not produce constant journey totals: min={min_jt}, max={max_jt}"
                )

        rows.append(
            {
                "weight_mode": mode,
                "pairs": n_pairs,
                "journeys": n_journeys,
                "min_weight": float(np.min(per_row_w)),
                "mean_weight": mean_weight,
                "max_weight": float(np.max(per_row_w)),
                "total_weight": total_weight,
                "min_journey_total": float(np.min(journey_totals)),
                "max_journey_total": float(np.max(journey_totals)),
                "effective_sample_size": float(ess),
            }
        )
    return rows


def _compute_top_decile_pair_share(journey_counts: Mapping[int, int]) -> dict[str, Any]:
    """Compute top-decile journey pair concentration with explicit rounding rule."""
    counts_sorted = np.sort(
        np.fromiter(journey_counts.values(), dtype=np.int64, count=len(journey_counts))
    )[::-1]
    n_journeys = int(len(counts_sorted))
    total_pairs = int(np.sum(counts_sorted))
    top_k = max(1, math.ceil(0.10 * n_journeys))
    top_pairs = int(np.sum(counts_sorted[:top_k]))
    return {
        "rounding_rule": "top_k = max(1, ceil(0.10 * journeys)) sorted descending by pair count",
        "journeys": n_journeys,
        "top_decile_journeys": top_k,
        "top_decile_pairs": top_pairs,
        "total_pairs": total_pairs,
        "top_decile_pair_share": float(top_pairs / total_pairs),
        "min_pairs_in_journey": int(counts_sorted[-1]),
        "median_pairs_in_journey": float(np.median(counts_sorted)),
        "max_pairs_in_journey": int(counts_sorted[0]),
    }


def _check_global_integrity_duckdb(
    temp_dir: Path,
    split_id_files: Mapping[str, list[Path]],
    check_raw_bijection: bool,
) -> dict[str, Any]:
    """Run out-of-core DuckDB checks for global uniqueness, disjointness, and raw<->int64 bijection."""
    db_path = temp_dir / "integrity.duckdb"
    spill_dir = temp_dir / "duckdb_spill"
    spill_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(str(db_path))
    try:
        con.execute(f"PRAGMA temp_directory='{spill_dir.as_posix()}'")
        con.execute("PRAGMA threads=4")

        per_split_counts: dict[str, dict[str, int]] = {}
        for split in ALLOWED_SPLITS:
            files = [p.as_posix().replace("'", "''") for p in split_id_files[split]]
            files_sql = ", ".join(f"'{f}'" for f in files)
            con.execute(
                f"CREATE VIEW v_{split} AS SELECT * FROM read_parquet([{files_sql}])"
            )
            total_rows, dist_s, dist_j, dist_t, dist_d = con.execute(
                f"SELECT COUNT(*), COUNT(DISTINCT sample_id), COUNT(DISTINCT journey_id), "
                f"COUNT(DISTINCT trigger_id), COUNT(DISTINCT destination_event_id) FROM v_{split}"
            ).fetchone()
            if int(total_rows) != int(dist_s):
                raise DataIntegrityError(
                    f"Global duplicate sample_id across partitions in split '{split}': "
                    f"rows={total_rows}, distinct={dist_s}"
                )
            per_split_counts[split] = {
                "rows": int(total_rows),
                "distinct_sample_ids": int(dist_s),
                "distinct_journeys": int(dist_j),
                "distinct_triggers": int(dist_t),
                "distinct_destination_events": int(dist_d),
            }

        # Disjoint sample_id and journey_id between train and validation
        sample_overlap = int(
            con.execute(
                "SELECT COUNT(*) FROM (SELECT DISTINCT sample_id FROM v_train) a "
                "INNER JOIN (SELECT DISTINCT sample_id FROM v_validation) b USING (sample_id)"
            ).fetchone()[0]
        )
        if sample_overlap != 0:
            raise DataIntegrityError(
                f"Train/validation sample_id overlap detected: {sample_overlap} shared sample_ids"
            )

        journey_overlap = int(
            con.execute(
                "SELECT COUNT(*) FROM (SELECT DISTINCT journey_id FROM v_train) a "
                "INNER JOIN (SELECT DISTINCT journey_id FROM v_validation) b USING (journey_id)"
            ).fetchone()[0]
        )
        if journey_overlap != 0:
            raise DataIntegrityError(
                f"Train/validation journey_id overlap detected: {journey_overlap} shared journey_ids"
            )

        # Global 1-to-1 raw <-> integer ID bijections across all train + validation rows
        bijection_summary: dict[str, Any] = {"checked": check_raw_bijection}
        if check_raw_bijection:
            con.execute("CREATE VIEW v_all AS SELECT * FROM v_train UNION ALL SELECT * FROM v_validation")
            for int_col, raw_col in (
                ("journey_id", "raw_journey_id"),
                ("trigger_id", "raw_trigger_id"),
                ("destination_event_id", "raw_destination_event_id"),
            ):
                n_int, n_raw = con.execute(
                    f"SELECT COUNT(DISTINCT {int_col}), COUNT(DISTINCT {raw_col}) FROM v_all"
                ).fetchone()
                n_pairs = con.execute(
                    f"SELECT COUNT(*) FROM (SELECT DISTINCT {int_col}, {raw_col} FROM v_all)"
                ).fetchone()[0]
                if not (int(n_int) == int(n_raw) == int(n_pairs)):
                    raise DataIntegrityError(
                        f"Global raw<->int64 bijection failed for {int_col}: "
                        f"distinct_int64={n_int}, distinct_raw={n_raw}, distinct_pairs={n_pairs}"
                    )
                bijection_summary[int_col] = {
                    "distinct_int64": int(n_int),
                    "distinct_raw": int(n_raw),
                    "distinct_pairs": int(n_pairs),
                    "bijective": True,
                }

        # Count training rows per journey globally across all partitions
        train_journey_rows = con.execute(
            "SELECT journey_id, COUNT(*)::BIGINT AS cnt FROM v_train GROUP BY journey_id"
        ).fetchall()
        train_journey_counts = {int(jid): int(cnt) for jid, cnt in train_journey_rows}

        # Count journeys spanning multiple partitions in train (diagnostic)
        multi_part_train_journeys = int(
            con.execute(
                "SELECT COUNT(*) FROM ("
                "  SELECT journey_id FROM v_train GROUP BY journey_id HAVING COUNT(DISTINCT partition_name) > 1"
                ")"
            ).fetchone()[0]
        )

        return {
            "per_split_counts": per_split_counts,
            "sample_overlap": sample_overlap,
            "journey_overlap": journey_overlap,
            "bijection": bijection_summary,
            "train_journey_counts": train_journey_counts,
            "train_journeys_spanning_multiple_partitions": multi_part_train_journeys,
        }
    finally:
        con.close()


def _build_inventory(
    source_root: Path,
    policy_path: Path,
    selector_path: Path,
    split_digests: Mapping[str, dict[str, dict[str, str]]],
) -> dict[str, Any]:
    """Build deterministic inventory used to compute `data_id`.

    Contains ONLY stable relative paths and SHA-256 hex digests for the release
    policy, feature selector, and source partitions. Excludes timestamps,
    absolute paths, and Git HEAD.
    """
    return {
        "contract_version": CONTRACT_VERSION,
        "release": RELEASE_NAME,
        "source_mode": "v22_release",
        "policy": {
            "path": _relative_posix(policy_path, source_root),
            "sha256": _sha256_file(policy_path),
        },
        "feature_selector": {
            "path": _relative_posix(selector_path, source_root),
            "sha256": _sha256_file(selector_path),
        },
        "splits": {
            split: {
                "context": dict(sorted(split_digests[split]["context"].items())),
                "targets": dict(sorted(split_digests[split]["targets"].items())),
            }
            for split in ALLOWED_SPLITS
        },
    }


def _publish_audit_outputs(
    audit_dir: Path,
    audit_payload: Mapping[str, Any],
    weight_rows: Sequence[Mapping[str, Any]],
    markdown_report: str,
) -> Path:
    """Write audit.md, weights.csv, and audit.json atomically into a temp sibling, then publish.

    Writes audit.json last. Refuses conflicting overwrites if an existing
    audit.json has a different data_id.
    """
    _assert_finite_json(audit_payload, "audit_payload")
    audit_dir.parent.mkdir(parents=True, exist_ok=True)

    existing_manifest = audit_dir / "audit.json"
    if existing_manifest.is_file():
        try:
            existing = json.loads(existing_manifest.read_text(encoding="utf-8"))
        except Exception as exc:
            raise DataIntegrityError(
                f"Existing {existing_manifest} is unreadable/corrupt; refusing overwrite"
            ) from exc
        if existing.get("data_id") != audit_payload["data_id"]:
            raise DataIntegrityError(
                f"Refusing conflicting overwrite of {existing_manifest}: "
                f"existing data_id={existing.get('data_id')!r} != new data_id={audit_payload['data_id']!r}"
            )

    stage_dir = Path(
        tempfile.mkdtemp(prefix=f".tmp_{audit_dir.name}_{os.getpid()}_", dir=str(audit_dir.parent))
    )
    try:
        md_stage = stage_dir / "audit.md"
        md_stage.write_text(markdown_report, encoding="utf-8")

        csv_stage = stage_dir / "weights.csv"
        fieldnames = [
            "weight_mode",
            "pairs",
            "journeys",
            "min_weight",
            "mean_weight",
            "max_weight",
            "total_weight",
            "min_journey_total",
            "max_journey_total",
            "effective_sample_size",
        ]
        with csv_stage.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for row in weight_rows:
                writer.writerow(row)

        json_stage = stage_dir / "audit.json"
        json_stage.write_text(
            json.dumps(audit_payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )

        # Publish into audit_dir writing audit.json LAST
        audit_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("audit.md", "weights.csv", "audit.json"):
            os.replace(stage_dir / fname, audit_dir / fname)
        return audit_dir / "audit.json"
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


def _render_audit_markdown(
    audit_payload: Mapping[str, Any],
    weight_rows: Sequence[Mapping[str, Any]],
) -> str:
    lines: list[str] = [
        "# Fog Mode Stage 3C • Input Data Audit",
        "",
        f"- **Contract version:** `{audit_payload['contract_version']}`",
        f"- **Status:** `{audit_payload['status']}`",
        f"- **Release:** `{audit_payload['release']}`",
        f"- **Active physical source:** `{audit_payload['active_source']}`",
        f"- **data_id:** `{audit_payload['data_id']}`",
        f"- **Git HEAD (recorded separately, excluded from data_id):** `{audit_payload['git_revision']}`",
        f"- **Audited at (UTC):** `{audit_payload['audited_at_utc']}`",
        "",
        "## Split integrity summary",
        "",
        "| Split | Partitions | Pairs | Journeys | Min pred (IST) | Max dest reported (IST) |",
        "|---|---:|---:|---:|---|---|",
    ]
    for split in ALLOWED_SPLITS:
        s = audit_payload["splits"][split]
        lines.append(
            f"| {split} | {s['partitions']} | {s['pairs']:,} | {s['journeys']:,} | "
            f"{s['chronology']['min_prediction_timestamp_ist']} | "
            f"{s['chronology']['max_destination_reported_at_ist']} |"
        )

    conc = audit_payload["weight_concentration"]
    lines.extend(
        [
            "",
            "## Training journey pair concentration",
            "",
            f"- **Rounding rule:** {conc['rounding_rule']}",
            f"- **Top-decile journeys:** {conc['top_decile_journeys']:,} / {conc['journeys']:,}",
            f"- **Top-decile pairs:** {conc['top_decile_pairs']:,} / {conc['total_pairs']:,} "
            f"({conc['top_decile_pair_share'] * 100.0:.2f}%)",
            f"- **Pairs per journey (min / median / max):** "
            f"{conc['min_pairs_in_journey']} / {conc['median_pairs_in_journey']:.1f} / {conc['max_pairs_in_journey']}",
            f"- **Journeys spanning multiple partitions:** "
            f"{audit_payload['global_checks']['train_journeys_spanning_multiple_partitions']:,}",
            "",
            "## Global journey weight diagnostics (train split)",
            "",
            "| weight_mode | pairs | journeys | min_weight | mean_weight | max_weight | total_weight | min_journey_total | max_journey_total | effective_sample_size |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in weight_rows:
        lines.append(
            f"| {row['weight_mode']} | {row['pairs']:,} | {row['journeys']:,} | "
            f"{row['min_weight']:.6f} | {row['mean_weight']:.6f} | {row['max_weight']:.6f} | "
            f"{row['total_weight']:.2f} | {row['min_journey_total']:.6f} | "
            f"{row['max_journey_total']:.6f} | {row['effective_sample_size']:.2f} |"
        )

    prep = audit_payload["prepared_cache_check"]
    lines.extend(
        [
            "",
            "## Stage 3B prepared cache parity",
            "",
            f"- **Status:** `{prep['status']}`",
            f"- **Detail:** {prep['detail']}",
            "",
            "## Exact files read",
            "",
            f"- Policy: `{audit_payload['inventory']['policy']['path']}` (`{audit_payload['inventory']['policy']['sha256']}`)",
            f"- Feature selector: `{audit_payload['inventory']['feature_selector']['path']}` (`{audit_payload['inventory']['feature_selector']['sha256']}`)",
        ]
    )
    for split in ALLOWED_SPLITS:
        ctx_files = audit_payload["inventory"]["splits"][split]["context"]
        tgt_files = audit_payload["inventory"]["splits"][split]["targets"]
        lines.append(
            f"- `{split}` context ({len(ctx_files)} files): "
            + ", ".join(f"`{k}`" for k in sorted(ctx_files.keys()))
        )
        lines.append(
            f"- `{split}` targets ({len(tgt_files)} files): "
            + ", ".join(f"`{k}`" for k in sorted(tgt_files.keys()))
        )
    lines.append("")
    return "\n".join(lines)


def verify_data(
    *,
    source_root: Path | str = DEFAULT_SOURCE_ROOT,
    prepared_root: Path | str | None = DEFAULT_PREPARED_ROOT,
    expected_counts: Mapping[str, Mapping[str, int]] | None = EXPECTED_COUNTS,
    enforce_chronology_cutoffs: bool = True,
    publish: bool = False,
    audit_dir: Path | str = DEFAULT_AUDIT_DIR,
) -> dict[str, Any]:
    """Audit V2.2 train and validation sources for freshness, schema, joins, IDs, and weights.

    Reads ONLY `{source_root}/context/{train,validation}` and
    `{source_root}/targets/{train,validation}` plus `column_policy.json` and
    `code/features.py`. Never touches `test` or `boundary_quarantine`.
    """
    src = Path(source_root).resolve()
    prep = Path(prepared_root).resolve() if prepared_root is not None else None
    audit_out = Path(audit_dir).resolve()

    policy, policy_path = _load_release_policy(src)
    features_mod, selector_path = _load_release_feature_selector(src)
    features_mod.validate_feature_allowlist(policy=policy)

    # Resolve explicit train/validation roots and match partition filenames in both directions
    split_dirs: dict[str, tuple[Path, Path, list[str]]] = {}
    for split in ALLOWED_SPLITS:
        split_dirs[split] = _verified_partition_pairs(src, split)

    prep_available, prep_reason = _check_prepared_cache_availability(
        prep, {s: split_dirs[s][2] for s in ALLOWED_SPLITS}
    )

    # Pre-audit file hashes to detect mid-audit mutation
    pre_hashes: dict[str, dict[str, dict[str, str]]] = {
        split: {"context": {}, "targets": {}} for split in ALLOWED_SPLITS
    }
    for split in ALLOWED_SPLITS:
        ctx_dir, tgt_dir, names = split_dirs[split]
        for name in names:
            c_path = ctx_dir / name
            t_path = tgt_dir / name
            pre_hashes[split]["context"][_relative_posix(c_path, src)] = _sha256_file(c_path)
            pre_hashes[split]["targets"][_relative_posix(t_path, src)] = _sha256_file(t_path)

    temp_dir = Path(tempfile.mkdtemp(prefix=f"fog_3c_audit_{os.getpid()}_"))
    try:
        split_id_files: dict[str, list[Path]] = {s: [] for s in ALLOWED_SPLITS}
        split_chronology: dict[str, dict[str, str]] = {}
        split_row_counts: dict[str, dict[str, int]] = {s: {} for s in ALLOWED_SPLITS}
        id_modes_seen: set[str] = set()
        prepared_digests: dict[str, dict[str, dict[str, str]]] = {
            s: {"features": {}, "targets": {}} for s in ALLOWED_SPLITS
        }

        for split in ALLOWED_SPLITS:
            ctx_dir, tgt_dir, names = split_dirs[split]
            if expected_counts is not None and split in expected_counts:
                exp_parts = expected_counts[split].get("partitions")
                if exp_parts is not None and len(names) != int(exp_parts):
                    raise DataIntegrityError(
                        f"Partition count mismatch for split '{split}': "
                        f"expected {exp_parts}, got {len(names)}"
                    )

            min_pred_ts: pd.Timestamp | None = None
            max_pred_ts: pd.Timestamp | None = None
            min_dest_rep: pd.Timestamp | None = None
            max_dest_rep: pd.Timestamp | None = None

            split_tmp = temp_dir / split
            split_tmp.mkdir(parents=True, exist_ok=True)

            for name in names:
                c_path = ctx_dir / name
                t_path = tgt_dir / name
                c_table = pq.read_table(c_path)
                t_table = pq.read_table(t_path)
                _validate_context_schema_columns(c_table, policy, c_path)
                _validate_target_schema_columns(t_table, policy, t_path)

                context = c_table.to_pandas()
                target = t_table.to_pandas()
                del c_table, t_table

                ctx_ids, tgt_ids = _assert_unique_same_ids(context, target, f"{split}/{name}")
                aligned_target = _align_to_context_by_int64_sample_id(
                    ctx_ids, target, tgt_ids, f"{split}/{name}"
                )
                _check_raw_destination_event_ids(context, aligned_target, f"{split}/{name}")
                ids_df, id_mode, raw_strings = _decode_int64_ids(context, f"{split}/{name}")
                id_modes_seen.add(id_mode)

                _validate_train_type_normalization(context, f"{split}/{name}")
                allowed = features_mod.select_features(context, policy=policy)
                X = prepare_features(allowed)
                y_df = _validate_target_values(X, aligned_target, f"{split}/{name}")

                if enforce_chronology_cutoffs:
                    chrono = _check_chronology(split, context, aligned_target, f"{split}/{name}")
                    p_min = pd.Timestamp(chrono["min_prediction_timestamp_ist"])
                    p_max = pd.Timestamp(chrono["max_prediction_timestamp_ist"])
                    d_min = pd.Timestamp(chrono["min_destination_reported_at_ist"])
                    d_max = pd.Timestamp(chrono["max_destination_reported_at_ist"])
                    min_pred_ts = p_min if min_pred_ts is None or p_min < min_pred_ts else min_pred_ts
                    max_pred_ts = p_max if max_pred_ts is None or p_max > max_pred_ts else max_pred_ts
                    min_dest_rep = d_min if min_dest_rep is None or d_min < min_dest_rep else min_dest_rep
                    max_dest_rep = d_max if max_dest_rep is None or d_max > max_dest_rep else max_dest_rep

                if prep_available and prep is not None:
                    p_info = _check_prepared_partition_parity(prep, split, name, ids_df, X, y_df)
                    prepared_digests[split]["features"][name] = p_info["features_sha256"]
                    prepared_digests[split]["targets"][name] = p_info["targets_sha256"]

                # Persist compact ID table to process-local temp parquet for out-of-core DuckDB checks
                id_cols_dict: dict[str, Any] = {
                    "sample_id": pa.array(ids_df["sample_id"].to_numpy(dtype=np.int64), type=pa.int64()),
                    "journey_id": pa.array(ids_df["journey_id"].to_numpy(dtype=np.int64), type=pa.int64()),
                    "trigger_id": pa.array(ids_df["trigger_id"].to_numpy(dtype=np.int64), type=pa.int64()),
                    "destination_event_id": pa.array(
                        ids_df["destination_event_id"].to_numpy(dtype=np.int64), type=pa.int64()
                    ),
                    "partition_name": pa.array([name] * len(ids_df), type=pa.string()),
                }
                if raw_strings is not None:
                    id_cols_dict["raw_journey_id"] = pa.array(raw_strings["journey_id"], type=pa.string())
                    id_cols_dict["raw_trigger_id"] = pa.array(raw_strings["trigger_id"], type=pa.string())
                    id_cols_dict["raw_destination_event_id"] = pa.array(
                        raw_strings["destination_event_id"], type=pa.string()
                    )
                id_out = split_tmp / name
                pq.write_table(pa.table(id_cols_dict), id_out, compression="zstd")
                split_id_files[split].append(id_out)
                split_row_counts[split][name] = int(len(ids_df))

                del context, target, aligned_target, ids_df, allowed, X, y_df, raw_strings

            split_chronology[split] = {
                "min_prediction_timestamp_ist": min_pred_ts.isoformat() if min_pred_ts is not None else "",
                "max_prediction_timestamp_ist": max_pred_ts.isoformat() if max_pred_ts is not None else "",
                "min_destination_reported_at_ist": min_dest_rep.isoformat() if min_dest_rep is not None else "",
                "max_destination_reported_at_ist": max_dest_rep.isoformat() if max_dest_rep is not None else "",
            }

        if len(id_modes_seen) != 1:
            raise DataIntegrityError(
                f"Inconsistent ID encoding modes across partitions: {sorted(id_modes_seen)}"
            )
        id_mode_str = next(iter(id_modes_seen))
        global_info = _check_global_integrity_duckdb(
            temp_dir,
            split_id_files,
            check_raw_bijection=(id_mode_str == "decoded_from_sample_id"),
        )

        # Validate expected row and journey counts if provided
        for split in ALLOWED_SPLITS:
            actual_pairs = global_info["per_split_counts"][split]["rows"]
            actual_journeys = global_info["per_split_counts"][split]["distinct_journeys"]
            if expected_counts is not None and split in expected_counts:
                exp_pairs = expected_counts[split].get("pairs")
                exp_journeys = expected_counts[split].get("journeys")
                if exp_pairs is not None and actual_pairs != int(exp_pairs):
                    raise DataIntegrityError(
                        f"Pair count mismatch for split '{split}': "
                        f"expected {exp_pairs}, got {actual_pairs}"
                    )
                if exp_journeys is not None and actual_journeys != int(exp_journeys):
                    raise DataIntegrityError(
                        f"Journey count mismatch for split '{split}': "
                        f"expected {exp_journeys}, got {actual_journeys}"
                    )

        # Post-audit hash re-check to guarantee inputs did not change mid-audit
        for split in ALLOWED_SPLITS:
            ctx_dir, tgt_dir, names = split_dirs[split]
            for name in names:
                c_path = ctx_dir / name
                t_path = tgt_dir / name
                c_rel = _relative_posix(c_path, src)
                t_rel = _relative_posix(t_path, src)
                if _sha256_file(c_path) != pre_hashes[split]["context"][c_rel]:
                    raise DataIntegrityError(f"Source file changed during audit: {c_rel}")
                if _sha256_file(t_path) != pre_hashes[split]["targets"][t_rel]:
                    raise DataIntegrityError(f"Source file changed during audit: {t_rel}")

        inventory = _build_inventory(src, policy_path, selector_path, pre_hashes)
        data_id = _compute_data_id(inventory)

        train_journey_counts = global_info["train_journey_counts"]
        weight_rows = _summarize_weight_modes(train_journey_counts)
        concentration = _compute_top_decile_pair_share(train_journey_counts)

        splits_summary: dict[str, Any] = {}
        for split in ALLOWED_SPLITS:
            counts = global_info["per_split_counts"][split]
            splits_summary[split] = {
                "partitions": len(split_dirs[split][2]),
                "pairs": counts["rows"],
                "journeys": counts["distinct_journeys"],
                "triggers": counts["distinct_triggers"],
                "destination_events": counts["distinct_destination_events"],
                "chronology": split_chronology[split],
                "partition_row_counts": split_row_counts[split],
            }

        audit_payload: dict[str, Any] = {
            "contract_version": CONTRACT_VERSION,
            "status": "complete",
            "release": RELEASE_NAME,
            "active_source": "v22_release",
            "data_id": data_id,
            "git_revision": _get_git_revision(REPO_ROOT),
            "audited_at_utc": datetime.now(timezone.utc).isoformat(),
            "features": list(FEATURES),
            "cat_features": list(CAT),
            "num_features": list(NUM),
            "ids": list(IDS),
            "labels": list(LABELS),
            "id_mode": id_mode_str,
            "splits": splits_summary,
            "global_checks": {
                "sample_overlap": global_info["sample_overlap"],
                "journey_overlap": global_info["journey_overlap"],
                "bijection": global_info["bijection"],
                "train_journeys_spanning_multiple_partitions": global_info[
                    "train_journeys_spanning_multiple_partitions"
                ],
                "hashes_unchanged_during_audit": True,
            },
            "weight_concentration": concentration,
            "weights": {row["weight_mode"]: row for row in weight_rows},
            "prepared_cache_check": {
                "status": "verified_exact_parity" if prep_available else "not_present",
                "detail": (
                    "All 4 IDs, 8 features, and 2 labels matched V2.2 source by sample_id."
                    if prep_available
                    else f"Prepared 3B cache unavailable ({prep_reason}); streaming directly from V2.2/Release."
                ),
                "digests": prepared_digests if prep_available else None,
            },
            "inventory": inventory,
        }

        if publish:
            md_report = _render_audit_markdown(audit_payload, weight_rows)
            _publish_audit_outputs(audit_out, audit_payload, weight_rows, md_report)

        return audit_payload
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def _load_and_verify_audit_for_streaming(
    audit_path: Path,
    source_root: Path,
    split: str,
    *,
    include_targets: bool,
) -> tuple[dict[str, Any], Path, Path | None, list[str]]:
    """Verify completed audit manifest and confirm active files match its inventory.

    In feature-only mode (`include_targets=False`), NEVER opens or lists target
    directories or target files.
    """
    _require_allowed_split(split)
    if not audit_path.is_file():
        raise FileNotFoundError(
            f"Completed audit manifest not found at {audit_path}. "
            f"Run `py -m models.gradient_boosting.inputs.pipeline --audit` first."
        )
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit.get("contract_version") != CONTRACT_VERSION:
        raise DataIntegrityError(
            f"Audit contract_version mismatch: expected {CONTRACT_VERSION!r}, got {audit.get('contract_version')!r}"
        )
    if audit.get("status") != "complete":
        raise DataIntegrityError(
            f"Audit status is not 'complete': got {audit.get('status')!r}"
        )
    inventory = audit.get("inventory")
    if not isinstance(inventory, dict):
        raise DataIntegrityError("Audit manifest missing 'inventory'")
    recomputed_id = _compute_data_id(inventory)
    if recomputed_id != audit.get("data_id"):
        raise DataIntegrityError(
            f"Audit data_id mismatch (corrupt manifest): stored={audit.get('data_id')!r}, "
            f"recomputed={recomputed_id!r}"
        )

    src = Path(source_root).resolve()
    # Verify policy and feature selector digests
    for key in ("policy", "feature_selector"):
        entry = inventory.get(key, {})
        rel = entry.get("path")
        expected_sha = entry.get("sha256")
        if not rel or not expected_sha:
            raise DataIntegrityError(f"Audit inventory missing {key} path/sha256")
        file_path = src / rel
        if not file_path.is_file():
            raise FileNotFoundError(f"Missing audited release file: {file_path}")
        actual_sha = _sha256_file(file_path)
        if actual_sha != expected_sha:
            raise DataIntegrityError(
                f"Active {key} hash drift detected for {rel}: expected {expected_sha}, got {actual_sha}"
            )

    ctx_dir, tgt_dir = _resolve_explicit_split_roots(
        src, split, include_targets=include_targets
    )
    split_inv = inventory["splits"][split]
    expected_ctx_map: dict[str, str] = split_inv["context"]

    actual_ctx_names = _list_parquet_names(ctx_dir)
    expected_ctx_rels = sorted(expected_ctx_map.keys())
    actual_ctx_rels = [_relative_posix(ctx_dir / n, src) for n in actual_ctx_names]
    if actual_ctx_rels != expected_ctx_rels:
        raise DataIntegrityError(
            f"Active context partition set for {split!r} drifted from audit inventory"
        )
    for name, rel in zip(actual_ctx_names, actual_ctx_rels):
        actual_sha = _sha256_file(ctx_dir / name)
        if actual_sha != expected_ctx_map[rel]:
            raise DataIntegrityError(
                f"Active context file hash drift for {rel}: expected {expected_ctx_map[rel]}, got {actual_sha}"
            )

    if include_targets:
        assert tgt_dir is not None
        expected_tgt_map: dict[str, str] = split_inv["targets"]
        actual_tgt_names = _list_parquet_names(tgt_dir)
        expected_tgt_rels = sorted(expected_tgt_map.keys())
        actual_tgt_rels = [_relative_posix(tgt_dir / n, src) for n in actual_tgt_names]
        if actual_tgt_rels != expected_tgt_rels:
            raise DataIntegrityError(
                f"Active target partition set for {split!r} drifted from audit inventory"
            )
        if actual_tgt_names != actual_ctx_names:
            raise DataIntegrityError(
                f"Context/target partition filename mismatch for split {split!r}"
            )
        for name, rel in zip(actual_tgt_names, actual_tgt_rels):
            actual_sha = _sha256_file(tgt_dir / name)
            if actual_sha != expected_tgt_map[rel]:
                raise DataIntegrityError(
                    f"Active target file hash drift for {rel}: expected {expected_tgt_map[rel]}, got {actual_sha}"
                )

    return audit, ctx_dir, tgt_dir, actual_ctx_names


def _emit_batch(
    ids_chunks: list[pd.DataFrame],
    x_chunks: list[pd.DataFrame],
    y_chunks: list[pd.DataFrame],
    include_targets: bool,
) -> dict[str, pd.DataFrame | None]:
    ids_df = (
        ids_chunks[0].reset_index(drop=True)
        if len(ids_chunks) == 1
        else pd.concat(ids_chunks, ignore_index=True)
    )
    x_df = (
        x_chunks[0].reset_index(drop=True)
        if len(x_chunks) == 1
        else pd.concat(x_chunks, ignore_index=True)
    )
    y_df: pd.DataFrame | None = None
    if include_targets:
        y_df = (
            y_chunks[0].reset_index(drop=True)
            if len(y_chunks) == 1
            else pd.concat(y_chunks, ignore_index=True)
        )
        y_df.index = pd.RangeIndex(len(y_df))
    ids_df.index = pd.RangeIndex(len(ids_df))
    x_df.index = pd.RangeIndex(len(x_df))
    return {"ids": ids_df, "X": x_df, "y": y_df}


def iter_batches(
    split: str,
    *,
    include_targets: bool = False,
    batch_size: int = 100_000,
    source_root: Path | str = DEFAULT_SOURCE_ROOT,
    audit_path: Path | str | None = None,
) -> Iterator[dict[str, pd.DataFrame | None]]:
    """Stream deterministic aligned batches of (ids, X, y) for an allowlisted split.

    Args:
        split: `"train"` or `"validation"`. Forbidden splits raise ValueError.
        include_targets: If False (default), target directories/files are NEVER
            opened and `"y"` is `None`.
        batch_size: Positive integer max rows per yielded batch.
        source_root: Override V2.2/Release root (for fixtures/testing).
        audit_path: Override path to completed `audit.json`.

    Yields:
        dict with keys `"ids"` (IDS frame), `"X"` (FEATURES frame), `"y"` (LABELS
        frame or None), all sharing aligned `RangeIndex(0, n)` in deterministic
        sorted-partition and partition-row order.
    """
    _require_allowed_split(split)
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")

    src = Path(source_root).resolve()
    resolved_audit = Path(audit_path).resolve() if audit_path is not None else (DEFAULT_AUDIT_DIR / "audit.json")

    _, ctx_dir, tgt_dir, part_names = _load_and_verify_audit_for_streaming(
        resolved_audit, src, split, include_targets=include_targets
    )
    policy, _ = _load_release_policy(src)
    features_mod, _ = _load_release_feature_selector(src)

    ids_buf: list[pd.DataFrame] = []
    x_buf: list[pd.DataFrame] = []
    y_buf: list[pd.DataFrame] = []
    buffered = 0

    for name in part_names:
        c_path = ctx_dir / name
        c_table = pq.read_table(c_path)
        _validate_context_schema_columns(c_table, policy, c_path)
        context = c_table.to_pandas()
        del c_table

        ids_df, _, _ = _decode_int64_ids(context, f"{split}/{name}")
        allowed = features_mod.select_features(context, policy=policy)
        X = prepare_features(allowed)

        y_df: pd.DataFrame | None = None
        if include_targets:
            assert tgt_dir is not None
            t_path = tgt_dir / name
            t_table = pq.read_table(t_path)
            _validate_target_schema_columns(t_table, policy, t_path)
            target = t_table.to_pandas()
            del t_table
            ctx_ids, tgt_ids = _assert_unique_same_ids(context, target, f"{split}/{name}")
            aligned_target = _align_to_context_by_int64_sample_id(
                ctx_ids, target, tgt_ids, f"{split}/{name}"
            )
            _check_raw_destination_event_ids(context, aligned_target, f"{split}/{name}")
            y_df = _validate_target_values(X, aligned_target, f"{split}/{name}")
            del target, aligned_target

        del context, allowed

        n_part = len(ids_df)
        offset = 0
        while offset < n_part:
            take = min(batch_size - buffered, n_part - offset)
            end = offset + take
            ids_buf.append(ids_df.iloc[offset:end])
            x_buf.append(X.iloc[offset:end])
            if include_targets and y_df is not None:
                y_buf.append(y_df.iloc[offset:end])
            buffered += take
            offset = end

            if buffered == batch_size:
                yield _emit_batch(ids_buf, x_buf, y_buf, include_targets)
                ids_buf.clear()
                x_buf.clear()
                y_buf.clear()
                buffered = 0

        del ids_df, X, y_df

    if buffered > 0:
        yield _emit_batch(ids_buf, x_buf, y_buf, include_targets)
        ids_buf.clear()
        x_buf.clear()
        y_buf.clear()


def _count_rows_per_journey_over_train_features(
    *,
    batch_size: int,
    source_root: Path,
    audit_path: Path,
) -> tuple[dict[int, int], int]:
    """Pass 1 (feature-only): count N_j globally across all train partitions."""
    counts: dict[int, int] = {}
    total_rows = 0
    for batch in iter_batches(
        "train",
        include_targets=False,
        batch_size=batch_size,
        source_root=source_root,
        audit_path=audit_path,
    ):
        jids = batch["ids"]["journey_id"].to_numpy(dtype=np.int64, copy=False)  # type: ignore[index]
        uniq, cnt = np.unique(jids, return_counts=True)
        for u, c in zip(uniq.tolist(), cnt.tolist()):
            counts[u] = counts.get(u, 0) + c
        total_rows += len(jids)
    return counts, total_rows


def _build_split_pool(
    split: str,
    *,
    total_rows: int,
    label_col: str,
    weight_mode: str | None,
    train_journey_counts: Mapping[int, int] | None,
    batch_size: int,
    source_root: Path,
    audit_path: Path,
    pool_cls: Any,
) -> tuple[Any, dict[str, Any]]:
    """Build one CatBoost Pool for a single split using preallocated buffers."""
    cat_buffers: dict[str, np.ndarray] = {
        col: np.empty(total_rows, dtype=object) for col in CAT
    }
    num_buffers: dict[str, np.ndarray] = {
        col: np.empty(total_rows, dtype=np.float64) for col in NUM
    }
    y_buffer = np.empty(total_rows, dtype=np.float64)
    w_buffer: np.ndarray | None = (
        np.empty(total_rows, dtype=np.float64) if split == "train" else None
    )

    # Intern repeated categorical strings to cut Python object overhead
    intern_maps: dict[str, dict[str, str]] = {col: {} for col in CAT}

    offset = 0
    sample_check_indices: list[int] = []
    sample_check_labels: list[float] = []
    for batch in iter_batches(
        split,
        include_targets=True,
        batch_size=batch_size,
        source_root=source_root,
        audit_path=audit_path,
    ):
        X_b = batch["X"]
        y_b = batch["y"]
        ids_b = batch["ids"]
        assert X_b is not None and y_b is not None and ids_b is not None
        n = len(X_b)
        end = offset + n

        for col in CAT:
            imap = intern_maps[col]
            raw_col = X_b[col].to_numpy(dtype=object, copy=False)
            cat_buffers[col][offset:end] = [imap.setdefault(s, s) for s in raw_col]

        for col in NUM:
            num_buffers[col][offset:end] = X_b[col].to_numpy(dtype=np.float64, copy=False)

        y_vals = y_b[label_col].to_numpy(dtype=np.float64, copy=False)
        y_buffer[offset:end] = y_vals

        if split == "train":
            assert w_buffer is not None and weight_mode is not None and train_journey_counts is not None
            jids = ids_b["journey_id"].to_numpy(dtype=np.int64, copy=False)
            w_buffer[offset:end] = compute_journey_weights(jids, train_journey_counts, weight_mode)

        if n > 0:
            sample_check_indices.append(offset)
            sample_check_labels.append(float(y_vals[0]))
            if n > 1:
                sample_check_indices.append(end - 1)
                sample_check_labels.append(float(y_vals[-1]))

        offset = end

    if offset != total_rows:
        raise DataIntegrityError(
            f"Row count mismatch while building {split} Pool: expected {total_rows}, filled {offset}"
        )

    # Free interning dictionaries before constructing DataFrame/Pool
    intern_maps.clear()

    data_dict: dict[str, Any] = {}
    for col in CAT:
        data_dict[col] = cat_buffers.pop(col)
    for col in NUM:
        data_dict[col] = num_buffers.pop(col)
    df_split = pd.DataFrame(data_dict, columns=FEATURES)
    del data_dict

    weight_diagnostics: dict[str, Any] = {"weighted": False}
    if split == "train":
        assert w_buffer is not None and weight_mode is not None
        mean_w = float(np.mean(w_buffer))
        total_w = float(np.sum(w_buffer))
        sum_w_sq = float(np.sum(w_buffer ** 2))
        ess = (total_w ** 2) / sum_w_sq
        if not np.all(np.isfinite(w_buffer)) or np.any(w_buffer <= 0.0):
            raise DataIntegrityError("Pre-Pool train weights contain non-finite or non-positive values")
        if not math.isclose(mean_w, 1.0, rel_tol=1e-9, abs_tol=1e-9):
            raise DataIntegrityError(f"Pre-Pool train weights global mean != 1.0: {mean_w}")
        weight_diagnostics = {
            "weighted": True,
            "weight_mode": weight_mode,
            "min_weight_f64": float(np.min(w_buffer)),
            "mean_weight_f64": mean_w,
            "max_weight_f64": float(np.max(w_buffer)),
            "total_weight_f64": total_w,
            "effective_sample_size_f64": float(ess),
        }

    pool = pool_cls(
        data=df_split,
        label=y_buffer,
        cat_features=list(CAT),
        weight=w_buffer if split == "train" else None,
    )

    # Verify Pool metadata, rows, features, cat_feature_indices, target order, and weights
    if int(pool.num_row()) != total_rows:
        raise DataIntegrityError(
            f"{split} Pool row count mismatch: expected {total_rows}, got {pool.num_row()}"
        )
    if int(pool.num_col()) != len(FEATURES):
        raise DataIntegrityError(
            f"{split} Pool column count mismatch: expected {len(FEATURES)}, got {pool.num_col()}"
        )
    feature_names = list(pool.get_feature_names())
    if feature_names != list(FEATURES):
        raise DataIntegrityError(
            f"{split} Pool feature names mismatch: expected {FEATURES}, got {feature_names}"
        )
    cat_indices = list(pool.get_cat_feature_indices())
    expected_cat_indices = list(range(len(CAT)))
    if cat_indices != expected_cat_indices:
        raise DataIntegrityError(
            f"{split} Pool cat_feature_indices mismatch: expected {expected_cat_indices}, got {cat_indices}"
        )

    pool_labels = np.asarray(pool.get_label(), dtype=np.float64)
    if len(pool_labels) != total_rows or not np.allclose(pool_labels, y_buffer, rtol=1e-6, atol=1e-6):
        raise DataIntegrityError(f"{split} Pool label alignment verification failed")
    for idx_pos, expected_val in zip(sample_check_indices, sample_check_labels):
        if not math.isclose(float(pool_labels[idx_pos]), expected_val, rel_tol=1e-6, abs_tol=1e-6):
            raise DataIntegrityError(
                f"{split} Pool spot-check label mismatch at row {idx_pos}: "
                f"expected {expected_val}, got {pool_labels[idx_pos]}"
            )

    pool_weights = pool.get_weight()
    if split == "train":
        assert w_buffer is not None
        pw = np.asarray(pool_weights, dtype=np.float64)
        if len(pw) != total_rows or not np.allclose(
            pw, w_buffer, rtol=FLOAT32_WEIGHT_RTOL, atol=FLOAT32_WEIGHT_ATOL
        ):
            raise DataIntegrityError(
                f"Train Pool weight readback exceeded float32 tolerance "
                f"(rtol={FLOAT32_WEIGHT_RTOL}, atol={FLOAT32_WEIGHT_ATOL})"
            )
    else:
        # Validation split must have unit weights (either None/empty or all 1.0)
        if pool_weights is not None and len(pool_weights) > 0:
            pw = np.asarray(pool_weights, dtype=np.float64)
            if not np.allclose(pw, 1.0, rtol=0.0, atol=1e-6):
                raise DataIntegrityError(
                    "Validation Pool weights are not unit weights (1.0)"
                )

    del df_split, y_buffer, w_buffer
    gc.collect()

    return pool, {
        "rows": total_rows,
        "columns": len(FEATURES),
        "feature_names": feature_names,
        "cat_feature_indices": cat_indices,
        "label_column": label_col,
        "weights": weight_diagnostics,
    }


def _resolve_catboost_pool_class(pool_cls: Any = None) -> Any:
    if pool_cls is not None:
        return pool_cls
    try:
        from catboost import Pool  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "catboost is required by build_pools() to construct CatBoost Pool objects. "
            "Install catboost in the experiment environment or inject a test pool_cls in unit tests."
        ) from exc
    return Pool


def build_pools(
    *,
    target_mode: str,
    weight_mode: str,
    batch_size: int = 100_000,
    source_root: Path | str = DEFAULT_SOURCE_ROOT,
    audit_path: Path | str | None = None,
    _pool_cls: Any = None,
) -> dict[str, Any]:
    """Build one CatBoost Pool for train and one unweighted Pool for validation.

    Returns exact contract dictionary:
        {
            "train_pool": Pool,
            "validation_pool": Pool,
            "data_id": str,
            "diagnostics": dict (JSON-safe),
        }
    """
    if target_mode not in TARGET_MODES:
        raise ValueError(f"Unsupported target_mode {target_mode!r}; expected one of {TARGET_MODES}")
    if weight_mode not in WEIGHT_MODES:
        raise ValueError(f"Unsupported weight_mode {weight_mode!r}; expected one of {WEIGHT_MODES}")

    pool_cls = _resolve_catboost_pool_class(_pool_cls)
    src = Path(source_root).resolve()
    resolved_audit = Path(audit_path).resolve() if audit_path is not None else (DEFAULT_AUDIT_DIR / "audit.json")

    audit_train, _, _, _ = _load_and_verify_audit_for_streaming(
        resolved_audit, src, "train", include_targets=True
    )
    audit_val, _, _, _ = _load_and_verify_audit_for_streaming(
        resolved_audit, src, "validation", include_targets=True
    )
    if audit_train["data_id"] != audit_val["data_id"]:
        raise DataIntegrityError("Inconsistent data_id between train and validation audit checks")
    data_id = str(audit_train["data_id"])

    label_col = LABELS[1] if target_mode == "change" else LABELS[0]
    peak_rss_bytes = _get_process_rss_bytes()

    def _update_rss() -> None:
        nonlocal peak_rss_bytes
        cur = _get_process_rss_bytes()
        if cur is not None:
            peak_rss_bytes = cur if peak_rss_bytes is None else max(peak_rss_bytes, cur)

    train_journey_counts, train_rows = _count_rows_per_journey_over_train_features(
        batch_size=batch_size,
        source_root=src,
        audit_path=resolved_audit,
    )
    _update_rss()

    expected_train_rows = int(audit_train["splits"]["train"]["pairs"])
    if train_rows != expected_train_rows:
        raise DataIntegrityError(
            f"Train row count mismatch vs audit: counted={train_rows}, audited={expected_train_rows}"
        )

    train_pool, train_diag = _build_split_pool(
        "train",
        total_rows=train_rows,
        label_col=label_col,
        weight_mode=weight_mode,
        train_journey_counts=train_journey_counts,
        batch_size=batch_size,
        source_root=src,
        audit_path=resolved_audit,
        pool_cls=pool_cls,
    )
    _update_rss()

    val_rows = int(audit_val["splits"]["validation"]["pairs"])
    validation_pool, val_diag = _build_split_pool(
        "validation",
        total_rows=val_rows,
        label_col=label_col,
        weight_mode=None,
        train_journey_counts=None,
        batch_size=batch_size,
        source_root=src,
        audit_path=resolved_audit,
        pool_cls=pool_cls,
    )
    _update_rss()

    diagnostics: dict[str, Any] = {
        "contract_version": CONTRACT_VERSION,
        "release": RELEASE_NAME,
        "data_id": data_id,
        "target_mode": target_mode,
        "weight_mode": weight_mode,
        "label_column": label_col,
        "features": list(FEATURES),
        "cat_features": list(CAT),
        "train": train_diag,
        "validation": {
            **val_diag,
            "unweighted": True,
        },
        "train_journeys": len(train_journey_counts),
        "peak_rss_bytes_measured": peak_rss_bytes,
        "peak_rss_mib_measured": (
            round(peak_rss_bytes / (1024.0 * 1024.0), 2) if peak_rss_bytes is not None else None
        ),
    }
    _assert_finite_json(diagnostics, "build_pools.diagnostics")

    return {
        "train_pool": train_pool,
        "validation_pool": validation_pool,
        "data_id": data_id,
        "diagnostics": diagnostics,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fog Mode Stage 3C • Agent 1 input integrity audit and verification CLI."
    )
    parser.add_argument(
        "--audit",
        action="store_true",
        help="Run read-only V2.2 train/validation audit and publish local/inputs/{audit.md,weights.csv,audit.json}.",
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=DEFAULT_SOURCE_ROOT,
        help="Path to V2.2/Release directory (default: V2.2/Release).",
    )
    parser.add_argument(
        "--prepared-root",
        type=Path,
        default=DEFAULT_PREPARED_ROOT,
        help="Optional Stage 3B prepared data root for keyed parity check.",
    )
    parser.add_argument(
        "--audit-dir",
        type=Path,
        default=DEFAULT_AUDIT_DIR,
        help="Output directory for audit.md, weights.csv, and audit.json.",
    )
    args = parser.parse_args(argv)

    if not args.audit:
        parser.print_help()
        return 0

    result = verify_data(
        source_root=args.source_root,
        prepared_root=args.prepared_root,
        publish=True,
        audit_dir=args.audit_dir,
    )
    summary = {
        "contract_version": result["contract_version"],
        "status": result["status"],
        "release": result["release"],
        "active_source": result["active_source"],
        "data_id": result["data_id"],
        "train_pairs": result["splits"]["train"]["pairs"],
        "train_journeys": result["splits"]["train"]["journeys"],
        "validation_pairs": result["splits"]["validation"]["pairs"],
        "validation_journeys": result["splits"]["validation"]["journeys"],
        "prepared_cache_status": result["prepared_cache_check"]["status"],
        "audit_manifest": str((args.audit_dir / "audit.json").resolve()),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
