"""Prepare Fog Mode Stage 3B train and validation Parquet partitions (3B-v1).

Reads ONLY `V2.2/Release/context/{train,validation}` and
`V2.2/Release/targets/{train,validation}`. Never accesses `test` or
`boundary_quarantine`.

Usage (from repository root):
    python -m models.historical.data_preparation.prepare_datasets
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .bucketing import (
    BUCKET_CONFIG_PATH,
    DELAY_BUCKET_LABELS,
    DELAY_EDGES,
    DURATION_BUCKET_LABELS,
    DURATION_EDGES,
    get_delay_buckets,
    get_duration_buckets,
    load_bucket_config,
)

CONTRACT_VERSION = "3B-v1"
RELEASE_NAME = "V2.2"
ALLOWED_SPLITS: tuple[str, ...] = ("train", "validation")
FORBIDDEN_SPLITS: tuple[str, ...] = ("test", "boundary_quarantine")

EXPECTED_SPLIT_ROWS: dict[str, int] = {
    "train": 3_108_366,
    "validation": 1_518_787,
}
EXPECTED_TOTAL_ROWS: int = sum(EXPECTED_SPLIT_ROWS.values())  # 4,627,153

ID_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "journey_id",
    "trigger_id",
    "destination_event_id",
)
PREDICTOR_COLUMNS: tuple[str, ...] = (
    "train_no",
    "train_type_normalized",
    "current_station_code",
    "destination_station_code",
    "current_delay_min",
    "scheduled_segment_duration_min",
    "current_zone",
    "destination_zone",
)
BUCKET_COLUMNS: tuple[str, ...] = (
    "delay_bucket",
    "duration_bucket",
)
FEATURE_COLUMNS: tuple[str, ...] = ID_COLUMNS + PREDICTOR_COLUMNS + BUCKET_COLUMNS
TARGET_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "target_arrival_delay_min",
    "target_delay_change_min",
)
STRING_FEATURE_COLUMNS: tuple[str, ...] = (
    "train_no",
    "train_type_normalized",
    "current_station_code",
    "destination_station_code",
    "current_zone",
    "destination_zone",
)
FLOAT_FEATURE_COLUMNS: tuple[str, ...] = (
    "current_delay_min",
    "scheduled_segment_duration_min",
)

FEATURE_ARROW_SCHEMA = pa.schema(
    [
        pa.field("sample_id", pa.int64()),
        pa.field("journey_id", pa.int64()),
        pa.field("trigger_id", pa.int64()),
        pa.field("destination_event_id", pa.int64()),
        pa.field("train_no", pa.string()),
        pa.field("train_type_normalized", pa.string()),
        pa.field("current_station_code", pa.string()),
        pa.field("destination_station_code", pa.string()),
        pa.field("current_delay_min", pa.float64()),
        pa.field("scheduled_segment_duration_min", pa.float64()),
        pa.field("current_zone", pa.string()),
        pa.field("destination_zone", pa.string()),
        pa.field("delay_bucket", pa.int8()),
        pa.field("duration_bucket", pa.int8()),
    ]
)

TARGET_ARROW_SCHEMA = pa.schema(
    [
        pa.field("sample_id", pa.int64()),
        pa.field("target_arrival_delay_min", pa.float64()),
        pa.field("target_delay_change_min", pa.float64()),
    ]
)

TRAIN_TYPE_NORMALIZATION_MAP: dict[str, str] = {
    "MAIL/EXPRESS": "MEX",
    "SUPERFAST": "SUF",
    "EMU - DELHI": "EMU",
}

TARGET_IDENTITY_ATOL: float = 1e-8
PARQUET_COMPRESSION: str = "zstd"
PARQUET_COMPRESSION_LEVEL: int = 5

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SOURCE_ROOT = REPO_ROOT / "V2.2" / "Release"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "models" / "historical" / "data"
DEFAULT_REPORTS_DIR = REPO_ROOT / "models" / "historical" / "reports"


class DataIntegrityError(ValueError):
    """Raised on any dataset contract, schema, alignment, or integrity failure."""


def require_allowed_split(split: str) -> str:
    """Validate that `split` is strictly allowlisted (`train` or `validation`)."""
    if not isinstance(split, str) or split not in ALLOWED_SPLITS:
        raise ValueError(
            f"Split {split!r} is not allowed. Permitted splits are {ALLOWED_SPLITS}. "
            f"Access to {FORBIDDEN_SPLITS} is strictly forbidden."
        )
    return split


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Return lowercase hexadecimal SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def normalize_train_type_series(series: pd.Series) -> pd.Series:
    """Normalize `train_type` using strip + uppercase and V2.2 canonical code mapping.

    Mapping:
      - MAIL/EXPRESS -> MEX
      - SUPERFAST    -> SUF
      - EMU - DELHI  -> EMU
    Empty/whitespace-only values become missing (`pd.NA`); all other categories are preserved.
    """
    out = series.astype("string").str.strip().str.upper()
    out = out.mask(out == "", pd.NA)
    return out.replace(TRAIN_TYPE_NORMALIZATION_MAP)


def _normalize_optional_string_series(series: pd.Series) -> pd.Series:
    """Preserve exact string codes (including leading zeros); treat blank/null as pd.NA."""
    out = series.astype("string")
    stripped = out.str.strip()
    return out.mask(stripped == "", pd.NA)


def decode_v22_int64_ids(
    ctx: pd.DataFrame,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Return strict int64 arrays for ID_COLUMNS and metadata on ID representation.

    - If source `journey_id`, `trigger_id`, and `destination_event_id` are already
      integer dtypes, validate non-null and convert directly to int64.
    - If source IDs are V2.2 string identifiers (`train_no|date`,
      `train_no|date|station|seq`), decode exact 64-bit integer keys encoded in
      `sample_id` (`journey_key = sample_id // 1_000_000`,
      `trigger_key = sample_id // 1_000`,
      `destination_event_key = (sample_id // 1_000_000) * 1_000 + (sample_id % 1_000)`)
      and verify strict 1-to-1 bijection within the partition.
    """
    if ctx["sample_id"].isna().any():
        raise DataIntegrityError("context.sample_id contains null values")
    if not pd.api.types.is_integer_dtype(ctx["sample_id"].dtype):
        raise DataIntegrityError(
            f"context.sample_id must be integer dtype, got {ctx['sample_id'].dtype}"
        )
    sample_id = ctx["sample_id"].to_numpy(dtype=np.int64, copy=False)

    other_cols = ("journey_id", "trigger_id", "destination_event_id")
    all_int = all(pd.api.types.is_integer_dtype(ctx[c].dtype) for c in other_cols)
    all_str = all(
        pd.api.types.is_string_dtype(ctx[c].dtype) or ctx[c].dtype == object
        for c in other_cols
    )

    if all_int:
        for col in other_cols:
            if ctx[col].isna().any():
                raise DataIntegrityError(f"context.{col} contains null values")
        return (
            {
                "sample_id": sample_id,
                "journey_id": ctx["journey_id"].to_numpy(dtype=np.int64, copy=False),
                "trigger_id": ctx["trigger_id"].to_numpy(dtype=np.int64, copy=False),
                "destination_event_id": ctx["destination_event_id"].to_numpy(
                    dtype=np.int64, copy=False
                ),
            },
            {"mode": "native_int64", "bijection_verified": True},
        )

    if not all_str:
        dtypes = {c: str(ctx[c].dtype) for c in other_cols}
        raise DataIntegrityError(f"Mixed or unsupported ID column dtypes: {dtypes}")

    for col in other_cols:
        if ctx[col].isna().any():
            raise DataIntegrityError(f"context.{col} contains null values")

    if np.any(sample_id < 0):
        raise DataIntegrityError(
            "Negative sample_id cannot be decoded with V2.2 integer key layout"
        )

    journey_key = (sample_id // 1_000_000).astype(np.int64)
    trigger_key = (sample_id // 1_000).astype(np.int64)
    dest_key = (journey_key * 1_000 + (sample_id % 1_000)).astype(np.int64)

    # Verify strict 1-to-1 bijection within partition between raw strings and int64 keys
    decoded_pairs = (
        ("journey_id", journey_key),
        ("trigger_id", trigger_key),
        ("destination_event_id", dest_key),
    )
    for col, int_arr in decoded_pairs:
        raw_vals = ctx[col].astype("string")
        check_df = pd.DataFrame({"raw": raw_vals, "key": int_arr})
        n_raw = int(check_df["raw"].nunique(dropna=False))
        n_key = int(check_df["key"].nunique(dropna=False))
        n_pairs = len(check_df.drop_duplicates())
        if not (n_raw == n_key == n_pairs):
            raise DataIntegrityError(
                f"Non-bijective ID decoding for {col}: "
                f"distinct_raw={n_raw}, distinct_int64={n_key}, distinct_pairs={n_pairs}"
            )

    return (
        {
            "sample_id": sample_id,
            "journey_id": journey_key,
            "trigger_id": trigger_key,
            "destination_event_id": dest_key,
        },
        {"mode": "decoded_from_sample_id", "bijection_verified": True},
    )


def _match_partition_names(source_root: Path, split: str) -> list[str]:
    """Compare context and targets Parquet filename sets in both directions."""
    require_allowed_split(split)
    ctx_dir = source_root / "context" / split
    tgt_dir = source_root / "targets" / split

    if not ctx_dir.is_dir():
        raise FileNotFoundError(f"Missing source context directory: {ctx_dir}")
    if not tgt_dir.is_dir():
        raise FileNotFoundError(f"Missing source targets directory: {tgt_dir}")

    ctx_names = {p.name for p in ctx_dir.iterdir() if p.is_file() and p.suffix == ".parquet"}
    tgt_names = {p.name for p in tgt_dir.iterdir() if p.is_file() and p.suffix == ".parquet"}

    only_in_ctx = sorted(ctx_names - tgt_names)
    only_in_tgt = sorted(tgt_names - ctx_names)
    if only_in_ctx or only_in_tgt:
        raise DataIntegrityError(
            f"Partition filename mismatch in split '{split}': "
            f"only_in_context={only_in_ctx}, only_in_targets={only_in_tgt}"
        )
    if not ctx_names:
        raise DataIntegrityError(f"No Parquet partitions found for split '{split}' in {ctx_dir}")

    return sorted(ctx_names)


def _write_table_zstd(table: pa.Table, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        table,
        path,
        compression=PARQUET_COMPRESSION,
        compression_level=PARQUET_COMPRESSION_LEVEL,
    )


def _to_feature_arrow_table(df: pd.DataFrame) -> pa.Table:
    arrays: list[pa.Array] = []
    for field in FEATURE_ARROW_SCHEMA:
        col = df[field.name]
        if pa.types.is_int64(field.type):
            arrays.append(pa.array(col.to_numpy(dtype=np.int64, copy=False), type=pa.int64()))
        elif pa.types.is_int8(field.type):
            arrays.append(pa.array(col.to_numpy(dtype=np.int8, copy=False), type=pa.int8()))
        elif pa.types.is_float64(field.type):
            arrays.append(pa.array(col.to_numpy(dtype=np.float64, copy=False), type=pa.float64()))
        elif pa.types.is_string(field.type):
            arrays.append(pa.array(col.astype("string"), type=pa.string(), from_pandas=True))
        else:
            raise TypeError(f"Unsupported schema field type: {field}")
    return pa.Table.from_arrays(arrays, schema=FEATURE_ARROW_SCHEMA)


def _to_target_arrow_table(df: pd.DataFrame) -> pa.Table:
    arrays = [
        pa.array(df["sample_id"].to_numpy(dtype=np.int64, copy=False), type=pa.int64()),
        pa.array(
            df["target_arrival_delay_min"].to_numpy(dtype=np.float64, copy=False),
            type=pa.float64(),
        ),
        pa.array(
            df["target_delay_change_min"].to_numpy(dtype=np.float64, copy=False),
            type=pa.float64(),
        ),
    ]
    return pa.Table.from_arrays(arrays, schema=TARGET_ARROW_SCHEMA)


def _load_release_features_module(source_root: Path) -> Any | None:
    """Dynamically load `<source_root>/code/features.py` when available."""
    features_py = source_root / "code" / "features.py"
    if not features_py.is_file():
        return None
    spec = importlib.util.spec_from_file_location("_v22_release_features", features_py)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _check_source_context_allowlist(
    ctx_cols: Sequence[str],
    policy_path: Path | None,
    release_features_mod: Any | None = None,
) -> dict[str, Any]:
    """Verify required source columns exist and enforce V2.2 allowlist/column_policy.json."""
    required = {
        "sample_id",
        "journey_id",
        "trigger_id",
        "destination_event_id",
        "train_no",
        "current_station_code",
        "destination_station_code",
        "current_delay_min",
        "scheduled_segment_duration_min",
        "current_zone",
        "destination_zone",
    }
    col_set = set(ctx_cols)
    missing = sorted(required - col_set)
    if missing:
        raise DataIntegrityError(f"Source context missing required columns: {missing}")
    if "train_type" not in col_set and "train_type_normalized" not in col_set:
        raise DataIntegrityError(
            "Source context must contain 'train_type' or 'train_type_normalized'"
        )

    audit_info: dict[str, Any] = {
        "policy_present": False,
        "features_py_present": release_features_mod is not None,
        "policy_expects_train_type_normalized": False,
        "policy_context_column_count": None,
        "source_context_column_count": len(ctx_cols),
        "allowlist_verified": False,
    }

    if policy_path is not None and policy_path.is_file():
        policy = json.loads(policy_path.read_text(encoding="utf-8"))
        audit_info["policy_present"] = True
        ctx_policy = policy.get("tables", {}).get("prediction_context.parquet", {})
        audit_info["policy_context_column_count"] = len(ctx_policy)
        audit_info["policy_expects_train_type_normalized"] = "train_type_normalized" in ctx_policy

        # Enforce V2.2/Release/code/features.py allowlist if present
        if release_features_mod is not None and "ml_feature_allowlist" in policy:
            allowed_cols = release_features_mod.validate_feature_allowlist(
                list(PREDICTOR_COLUMNS), policy=policy
            )
            if list(allowed_cols) != list(PREDICTOR_COLUMNS):
                raise DataIntegrityError(
                    f"Contract PREDICTOR_COLUMNS {list(PREDICTOR_COLUMNS)} != "
                    f"release allowlist {list(allowed_cols)}"
                )
            audit_info["allowlist_verified"] = True
        elif "ml_feature_allowlist" in policy:
            policy_cols = list(policy["ml_feature_allowlist"]["columns"])
            if policy_cols != list(PREDICTOR_COLUMNS):
                raise DataIntegrityError(
                    f"Contract PREDICTOR_COLUMNS {list(PREDICTOR_COLUMNS)} != "
                    f"column_policy ml_feature_allowlist {policy_cols}"
                )
            audit_info["allowlist_verified"] = True

        denied_roles = {"target_only", "audit_only", "prohibited_model_input"}
        for col in PREDICTOR_COLUMNS:
            if col in ctx_policy and ctx_policy[col] in denied_roles:
                raise DataIntegrityError(
                    f"Feature column {col!r} has prohibited role {ctx_policy[col]!r} in {policy_path}"
                )

    return audit_info


def _prepare_single_partition(
    ctx_path: Path,
    tgt_path: Path,
    feat_out_path: Path,
    tgt_out_path: Path,
    policy_path: Path | None,
    release_features_mod: Any | None = None,
) -> dict[str, Any]:
    """Read, validate, join, bucket, write, and reload-verify one partition pair."""
    ctx = pd.read_parquet(ctx_path)
    tgt = pd.read_parquet(tgt_path)

    allowlist_audit = _check_source_context_allowlist(
        ctx.columns.tolist(), policy_path, release_features_mod=release_features_mod
    )
    required_tgt = {
        "sample_id",
        "destination_event_id",
        "target_arrival_delay_min",
        "target_delay_change_min",
    }
    missing_tgt = sorted(required_tgt - set(tgt.columns))
    if missing_tgt:
        raise DataIntegrityError(f"{tgt_path.name}: missing required target columns {missing_tgt}")

    # Validate sample_id uniqueness and exact key set equality (row-order independent)
    if ctx["sample_id"].isna().any() or tgt["sample_id"].isna().any():
        raise DataIntegrityError(f"{ctx_path.name}: null sample_id detected")
    if not ctx["sample_id"].is_unique:
        raise DataIntegrityError(f"{ctx_path.name}: duplicate sample_id in context")
    if not tgt["sample_id"].is_unique:
        raise DataIntegrityError(f"{tgt_path.name}: duplicate sample_id in targets")
    if len(ctx) != len(tgt):
        raise DataIntegrityError(
            f"{ctx_path.name}: row count mismatch context={len(ctx)} vs targets={len(tgt)}"
        )

    ctx_ids = set(ctx["sample_id"].to_numpy(dtype=np.int64))
    tgt_ids = set(tgt["sample_id"].to_numpy(dtype=np.int64))
    if ctx_ids != tgt_ids:
        raise DataIntegrityError(
            f"{ctx_path.name}: sample_id set mismatch "
            f"(only_in_context={len(ctx_ids - tgt_ids)}, only_in_targets={len(tgt_ids - ctx_ids)})"
        )

    # One-to-one keyed join (never assumes row order)
    tgt_subset = tgt[
        [
            "sample_id",
            "destination_event_id",
            "target_arrival_delay_min",
            "target_delay_change_min",
        ]
    ].rename(columns={"destination_event_id": "_tgt_destination_event_id"})

    joined = ctx.merge(tgt_subset, on="sample_id", how="inner", validate="1:1", sort=False)
    if len(joined) != len(ctx):
        raise DataIntegrityError(
            f"{ctx_path.name}: 1:1 join row count {len(joined)} != source {len(ctx)}"
        )

    # Verify raw destination_event_id agreement BEFORE discarding target copy or decoding
    raw_ctx_dest = joined["destination_event_id"]
    raw_tgt_dest = joined["_tgt_destination_event_id"]
    if raw_ctx_dest.isna().any() or raw_tgt_dest.isna().any():
        raise DataIntegrityError(f"{ctx_path.name}: null destination_event_id detected")
    dest_equal = raw_ctx_dest.astype("string").equals(raw_tgt_dest.astype("string"))
    if not dest_equal:
        mismatch_count = int(
            (raw_ctx_dest.astype("string") != raw_tgt_dest.astype("string")).sum()
        )
        raise DataIntegrityError(
            f"{ctx_path.name}: destination_event_id mismatch on {mismatch_count} row(s)"
        )

    # Validate finite numeric inputs and non-negative scheduled segment duration
    current_delay = joined["current_delay_min"].to_numpy(dtype=np.float64, copy=False)
    sched_duration = joined["scheduled_segment_duration_min"].to_numpy(
        dtype=np.float64, copy=False
    )
    target_delay = joined["target_arrival_delay_min"].to_numpy(dtype=np.float64, copy=False)
    target_change = joined["target_delay_change_min"].to_numpy(dtype=np.float64, copy=False)

    for name, arr in (
        ("current_delay_min", current_delay),
        ("scheduled_segment_duration_min", sched_duration),
        ("target_arrival_delay_min", target_delay),
        ("target_delay_change_min", target_change),
    ):
        if not np.all(np.isfinite(arr)):
            bad = int((~np.isfinite(arr)).sum())
            raise DataIntegrityError(f"{ctx_path.name}: {name} has {bad} non-finite value(s)")

    if np.any(sched_duration < 0.0):
        bad = int((sched_duration < 0.0).sum())
        raise DataIntegrityError(
            f"{ctx_path.name}: scheduled_segment_duration_min has {bad} negative value(s)"
        )

    # Verify target_delay_change_min == target_arrival_delay_min - current_delay_min
    expected_change = target_delay - current_delay
    max_abs_diff = float(np.max(np.abs(target_change - expected_change))) if len(joined) else 0.0
    if not np.allclose(target_change, expected_change, atol=TARGET_IDENTITY_ATOL, rtol=0.0):
        raise DataIntegrityError(
            f"{ctx_path.name}: target_delay_change_min residual max_abs_diff={max_abs_diff:.3e} "
            f"exceeds atol={TARGET_IDENTITY_ATOL}"
        )

    # Normalize train_type -> train_type_normalized (and check consistency if already present)
    has_src_norm = "train_type_normalized" in joined.columns
    has_src_raw = "train_type" in joined.columns
    if has_src_raw:
        derived_norm = normalize_train_type_series(joined["train_type"])
        if has_src_norm:
            existing_norm = _normalize_optional_string_series(joined["train_type_normalized"])
            both_na = derived_norm.isna() & existing_norm.isna()
            same = both_na | (derived_norm == existing_norm).fillna(False)
            if not bool(same.all()):
                mismatch = int((~same).sum())
                raise DataIntegrityError(
                    f"{ctx_path.name}: existing train_type_normalized disagrees with V2.2 "
                    f"normalization mapping on {mismatch} row(s)"
                )
            train_type_norm = existing_norm
        else:
            train_type_norm = derived_norm
    else:
        train_type_norm = normalize_train_type_series(joined["train_type_normalized"])

    # Attach normalized train_type and enforce release select_features() allowlist when available
    joined_for_select = joined.copy()
    joined_for_select["train_type_normalized"] = train_type_norm
    if release_features_mod is not None and policy_path is not None and policy_path.is_file():
        policy = release_features_mod.load_policy(policy_path)
        selected_predictors = release_features_mod.select_features(
            joined_for_select, policy=policy
        )
    else:
        selected_predictors = joined_for_select[list(PREDICTOR_COLUMNS)].copy()

    # Decode/validate 64-bit integer IDs
    id_arrays, id_meta = decode_v22_int64_ids(joined)

    # Derive buckets (int8)
    delay_bucket = get_delay_buckets(current_delay)
    duration_bucket = get_duration_buckets(sched_duration)

    # Build strict 14-column features frame and 3-column targets frame
    features_df = pd.DataFrame(
        {
            "sample_id": id_arrays["sample_id"],
            "journey_id": id_arrays["journey_id"],
            "trigger_id": id_arrays["trigger_id"],
            "destination_event_id": id_arrays["destination_event_id"],
            "train_no": _normalize_optional_string_series(selected_predictors["train_no"]),
            "train_type_normalized": _normalize_optional_string_series(
                selected_predictors["train_type_normalized"]
            ),
            "current_station_code": _normalize_optional_string_series(
                selected_predictors["current_station_code"]
            ),
            "destination_station_code": _normalize_optional_string_series(
                selected_predictors["destination_station_code"]
            ),
            "current_delay_min": selected_predictors["current_delay_min"].to_numpy(
                dtype=np.float64, copy=False
            ),
            "scheduled_segment_duration_min": selected_predictors[
                "scheduled_segment_duration_min"
            ].to_numpy(dtype=np.float64, copy=False),
            "current_zone": _normalize_optional_string_series(selected_predictors["current_zone"]),
            "destination_zone": _normalize_optional_string_series(
                selected_predictors["destination_zone"]
            ),
            "delay_bucket": delay_bucket,
            "duration_bucket": duration_bucket,
        },
        columns=list(FEATURE_COLUMNS),
    )

    targets_df = pd.DataFrame(
        {
            "sample_id": id_arrays["sample_id"],
            "target_arrival_delay_min": target_delay,
            "target_delay_change_min": target_change,
        },
        columns=list(TARGET_COLUMNS),
    )

    # Write to staging Parquet with Zstd
    feat_table = _to_feature_arrow_table(features_df)
    tgt_table = _to_target_arrow_table(targets_df)
    _write_table_zstd(feat_table, feat_out_path)
    _write_table_zstd(tgt_table, tgt_out_path)

    # Reload verification on staged files (schema, IDs, keyed value equality)
    reloaded_feat_table = pq.read_table(feat_out_path)
    reloaded_tgt_table = pq.read_table(tgt_out_path)
    if not reloaded_feat_table.schema.equals(FEATURE_ARROW_SCHEMA, check_metadata=False):
        raise DataIntegrityError(
            f"{feat_out_path}: schema mismatch after write: {reloaded_feat_table.schema}"
        )
    if not reloaded_tgt_table.schema.equals(TARGET_ARROW_SCHEMA, check_metadata=False):
        raise DataIntegrityError(
            f"{tgt_out_path}: schema mismatch after write: {reloaded_tgt_table.schema}"
        )

    reloaded_feat = reloaded_feat_table.to_pandas()
    reloaded_tgt = reloaded_tgt_table.to_pandas()

    # Exact keyed pre/post comparison
    pre_f = features_df.set_index("sample_id").sort_index()
    post_f = reloaded_feat.set_index("sample_id").sort_index()
    if not pre_f.index.equals(post_f.index):
        raise DataIntegrityError(f"{feat_out_path}: reloaded sample_id index mismatch")
    for col in pre_f.columns:
        if col in FLOAT_FEATURE_COLUMNS:
            if not np.array_equal(
                pre_f[col].to_numpy(dtype=np.float64),
                post_f[col].to_numpy(dtype=np.float64),
            ):
                raise DataIntegrityError(f"{feat_out_path}: float value changed in column {col}")
        elif col in STRING_FEATURE_COLUMNS:
            s_pre = pre_f[col].astype("string")
            s_post = post_f[col].astype("string")
            if not s_pre.equals(s_post):
                raise DataIntegrityError(f"{feat_out_path}: string value changed in column {col}")
        else:
            if not np.array_equal(pre_f[col].to_numpy(), post_f[col].to_numpy()):
                raise DataIntegrityError(f"{feat_out_path}: value changed in column {col}")

    pre_t = targets_df.set_index("sample_id").sort_index()
    post_t = reloaded_tgt.set_index("sample_id").sort_index()
    if not pre_t.index.equals(post_t.index):
        raise DataIntegrityError(f"{tgt_out_path}: reloaded target sample_id index mismatch")
    for col in ("target_arrival_delay_min", "target_delay_change_min"):
        if not np.array_equal(
            pre_t[col].to_numpy(dtype=np.float64),
            post_t[col].to_numpy(dtype=np.float64),
        ):
            raise DataIntegrityError(f"{tgt_out_path}: target value changed in column {col}")

    # Collect per-partition diagnostics
    raw_train_type_counts = (
        joined["train_type"].astype("string").value_counts(dropna=False).to_dict()
        if has_src_raw
        else {}
    )
    norm_train_type_counts = (
        features_df["train_type_normalized"].astype("string").value_counts(dropna=False).to_dict()
    )
    mapped_rows = 0
    if has_src_raw:
        stripped_upper = joined["train_type"].astype("string").str.strip().str.upper()
        mapped_rows = int(stripped_upper.isin(TRAIN_TYPE_NORMALIZATION_MAP.keys()).sum())

    null_counts_features = {
        col: int(reloaded_feat[col].isna().sum()) for col in FEATURE_COLUMNS
    }
    null_counts_targets = {col: int(reloaded_tgt[col].isna().sum()) for col in TARGET_COLUMNS}

    delay_bucket_counts = {
        int(k): int(v)
        for k, v in pd.Series(delay_bucket).value_counts().sort_index().items()
    }
    duration_bucket_counts = {
        int(k): int(v)
        for k, v in pd.Series(duration_bucket).value_counts().sort_index().items()
    }

    return {
        "filename": ctx_path.name,
        "rows": int(len(features_df)),
        "distinct_journeys": int(features_df["journey_id"].nunique()),
        "source_context_sha256": sha256_file(ctx_path),
        "source_targets_sha256": sha256_file(tgt_path),
        "features_sha256": sha256_file(feat_out_path),
        "targets_sha256": sha256_file(tgt_out_path),
        "features_bytes": int(feat_out_path.stat().st_size),
        "targets_bytes": int(tgt_out_path.stat().st_size),
        "max_target_identity_abs_diff": max_abs_diff,
        "source_had_train_type_normalized": has_src_norm,
        "allowlist_audit": allowlist_audit,
        "train_type_mapped_rows": mapped_rows,
        "raw_train_type_counts": {str(k): int(v) for k, v in raw_train_type_counts.items()},
        "norm_train_type_counts": {str(k): int(v) for k, v in norm_train_type_counts.items()},
        "id_decoding": id_meta,
        "null_counts_features": null_counts_features,
        "null_counts_targets": null_counts_targets,
        "delay_bucket_counts": delay_bucket_counts,
        "duration_bucket_counts": duration_bucket_counts,
    }


def _verify_staged_cross_partition_and_split(
    staging_root: Path,
    splits: Sequence[str],
    expect_full_release: bool,
) -> dict[str, Any]:
    """Use DuckDB to verify cross-partition uniqueness and cross-split disjointness."""
    con = duckdb.connect()
    try:
        split_checks: dict[str, Any] = {}
        for split in splits:
            feat_glob = str((staging_root / split / "features" / "*.parquet").as_posix())
            tgt_glob = str((staging_root / split / "targets" / "*.parquet").as_posix())

            f_rows, f_distinct_samples, f_distinct_journeys = con.execute(
                f"SELECT COUNT(*), COUNT(DISTINCT sample_id), COUNT(DISTINCT journey_id) "
                f"FROM read_parquet('{feat_glob}')"
            ).fetchone()
            t_rows, t_distinct_samples = con.execute(
                f"SELECT COUNT(*), COUNT(DISTINCT sample_id) FROM read_parquet('{tgt_glob}')"
            ).fetchone()

            if f_rows != f_distinct_samples:
                raise DataIntegrityError(
                    f"Duplicate sample_id across feature partitions in split '{split}': "
                    f"rows={f_rows}, distinct={f_distinct_samples}"
                )
            if t_rows != t_distinct_samples:
                raise DataIntegrityError(
                    f"Duplicate sample_id across target partitions in split '{split}': "
                    f"rows={t_rows}, distinct={t_distinct_samples}"
                )
            if f_rows != t_rows:
                raise DataIntegrityError(
                    f"Split '{split}' total row mismatch: features={f_rows}, targets={t_rows}"
                )

            if expect_full_release and split in EXPECTED_SPLIT_ROWS:
                expected = EXPECTED_SPLIT_ROWS[split]
                if f_rows != expected:
                    raise DataIntegrityError(
                        f"Full-release row count mismatch for split '{split}': "
                        f"expected {expected:,}, got {f_rows:,}"
                    )

            # Verify split-wide 1-to-1 sample_id match and target identity
            matched_rows, max_resid = con.execute(
                f"""
                SELECT COUNT(*),
                       COALESCE(MAX(ABS(t.target_delay_change_min - (t.target_arrival_delay_min - f.current_delay_min))), 0.0)
                FROM read_parquet('{feat_glob}') f
                JOIN read_parquet('{tgt_glob}') t USING (sample_id)
                """
            ).fetchone()
            if matched_rows != f_rows:
                raise DataIntegrityError(
                    f"Split '{split}' global sample_id join matched {matched_rows} of {f_rows}"
                )
            if max_resid > TARGET_IDENTITY_ATOL:
                raise DataIntegrityError(
                    f"Split '{split}' max target identity residual {max_resid:.3e} > {TARGET_IDENTITY_ATOL}"
                )

            split_checks[split] = {
                "rows": int(f_rows),
                "distinct_sample_ids": int(f_distinct_samples),
                "distinct_journey_ids": int(f_distinct_journeys),
                "max_target_identity_abs_diff": float(max_resid),
            }

        cross_split = {
            "sample_id_overlap": 0,
            "journey_id_overlap": 0,
            "checked": False,
        }
        if "train" in splits and "validation" in splits:
            train_glob = str((staging_root / "train" / "features" / "*.parquet").as_posix())
            val_glob = str((staging_root / "validation" / "features" / "*.parquet").as_posix())
            sample_overlap = int(
                con.execute(
                    f"""
                    SELECT COUNT(*) FROM (
                        SELECT DISTINCT sample_id FROM read_parquet('{train_glob}')
                        INTERSECT
                        SELECT DISTINCT sample_id FROM read_parquet('{val_glob}')
                    )
                    """
                ).fetchone()[0]
            )
            journey_overlap = int(
                con.execute(
                    f"""
                    SELECT COUNT(*) FROM (
                        SELECT DISTINCT journey_id FROM read_parquet('{train_glob}')
                        INTERSECT
                        SELECT DISTINCT journey_id FROM read_parquet('{val_glob}')
                    )
                    """
                ).fetchone()[0]
            )
            if sample_overlap > 0:
                raise DataIntegrityError(
                    f"Detected {sample_overlap} overlapping sample_id(s) between train and validation"
                )
            if journey_overlap > 0:
                raise DataIntegrityError(
                    f"Detected {journey_overlap} overlapping journey_id(s) between train and validation"
                )
            cross_split = {
                "sample_id_overlap": sample_overlap,
                "journey_id_overlap": journey_overlap,
                "checked": True,
            }

        if expect_full_release and set(splits) == set(ALLOWED_SPLITS):
            combined = sum(split_checks[s]["rows"] for s in splits)
            if combined != EXPECTED_TOTAL_ROWS:
                raise DataIntegrityError(
                    f"Full-release combined row count mismatch: expected {EXPECTED_TOTAL_ROWS:,}, got {combined:,}"
                )

        return {"splits": split_checks, "cross_split": cross_split}
    finally:
        con.close()


def _verify_source_id_bijection_splitwide(
    source_root: Path,
    splits: Sequence[str],
) -> dict[str, Any]:
    """Verify split-wide 1-to-1 bijection between raw V2.2 string IDs and int64 keys."""
    con = duckdb.connect()
    results: dict[str, Any] = {}
    try:
        for split in splits:
            src_glob = str((source_root / "context" / split / "*.parquet").as_posix())
            desc = {
                r[0]: r[1]
                for r in con.execute(
                    f"DESCRIBE SELECT sample_id, journey_id, trigger_id, destination_event_id "
                    f"FROM read_parquet('{src_glob}')"
                ).fetchall()
            }
            if desc.get("journey_id", "").upper() == "VARCHAR":
                row = con.execute(
                    f"""
                    SELECT
                        COUNT(DISTINCT journey_id) AS raw_j,
                        COUNT(DISTINCT (sample_id // 1000000)) AS int_j,
                        COUNT(DISTINCT (journey_id, sample_id // 1000000)) AS pair_j,
                        COUNT(DISTINCT trigger_id) AS raw_t,
                        COUNT(DISTINCT (sample_id // 1000)) AS int_t,
                        COUNT(DISTINCT (trigger_id, sample_id // 1000)) AS pair_t,
                        COUNT(DISTINCT destination_event_id) AS raw_d,
                        COUNT(DISTINCT ((sample_id // 1000000) * 1000 + (sample_id % 1000))) AS int_d,
                        COUNT(DISTINCT (destination_event_id, (sample_id // 1000000) * 1000 + (sample_id % 1000))) AS pair_d
                    FROM read_parquet('{src_glob}')
                    """
                ).fetchone()
                raw_j, int_j, pair_j, raw_t, int_t, pair_t, raw_d, int_d, pair_d = [
                    int(v) for v in row
                ]
                if not (raw_j == int_j == pair_j):
                    raise DataIntegrityError(
                        f"Split '{split}' journey_id bijection failed: {(raw_j, int_j, pair_j)}"
                    )
                if not (raw_t == int_t == pair_t):
                    raise DataIntegrityError(
                        f"Split '{split}' trigger_id bijection failed: {(raw_t, int_t, pair_t)}"
                    )
                if not (raw_d == int_d == pair_d):
                    raise DataIntegrityError(
                        f"Split '{split}' destination_event_id bijection failed: {(raw_d, int_d, pair_d)}"
                    )
                results[split] = {
                    "mode": "decoded_from_sample_id",
                    "distinct_journey_ids": int_j,
                    "distinct_trigger_ids": int_t,
                    "distinct_destination_event_ids": int_d,
                    "bijection_verified": True,
                }
            else:
                results[split] = {"mode": "native_int64", "bijection_verified": True}
    finally:
        con.close()
    return results


def _publish_staged_splits(staging_root: Path, output_root: Path, splits: Sequence[str]) -> None:
    """Publish verified staged splits into output_root without partial writes."""
    output_root.mkdir(parents=True, exist_ok=True)
    for split in splits:
        target_split_dir = output_root / split
        staged_split_dir = staging_root / split
        backup_dir = output_root / f".{split}.prev_{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S%f')}"

        if target_split_dir.exists():
            shutil.move(str(target_split_dir), str(backup_dir))
        try:
            shutil.move(str(staged_split_dir), str(target_split_dir))
        except Exception:
            if backup_dir.exists() and not target_split_dir.exists():
                shutil.move(str(backup_dir), str(target_split_dir))
            raise
        else:
            if backup_dir.exists():
                shutil.rmtree(backup_dir)


def _format_schema_dict(schema: pa.Schema) -> list[dict[str, Any]]:
    return [
        {"name": field.name, "type": str(field.type), "nullable": bool(field.nullable)}
        for field in schema
    ]


def _render_preparation_report(manifest: dict[str, Any]) -> str:
    """Render concise, evidence-based dataset preparation report Markdown."""
    lines: list[str] = []
    lines.append("# Fog Mode Stage 3B — Dataset Preparation Report")
    lines.append("")
    lines.append(f"- **Contract Version:** `{manifest['contract_version']}`")
    lines.append(f"- **Source Release:** `{manifest['release']}` (`{manifest['source_root']}`)")
    lines.append(f"- **Prepared Output Root:** `{manifest['output_root']}`")
    lines.append(f"- **Generated (UTC):** `{manifest['generated_at_utc']}`")
    lines.append(f"- **Run Mode:** `{manifest['run_mode']}`")
    lines.append(f"- **Combined Prepared Rows:** `{manifest['combined_rows']:,}`")
    lines.append("")

    lines.append("## 1. Split Summary")
    lines.append("")
    lines.append("| Split | Partitions | Rows | Distinct Journeys | Max Target Identity Diff (min) | Missing Categorical Keys |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for split, info in manifest["splits"].items():
        cat_nulls = sum(
            info["null_counts_features"].get(c, 0)
            for c in STRING_FEATURE_COLUMNS
        )
        lines.append(
            f"| `{split}` | {info['partition_count']} | {info['rows']:,} | "
            f"{info['distinct_journeys']:,} | {info['max_target_identity_abs_diff']:.3e} | {cat_nulls:,} |"
        )
    lines.append("")

    cross = manifest["cross_split_checks"]
    lines.append("## 2. Integrity & Leakage Checks")
    lines.append("")
    lines.append(f"- **Allowed Splits Read:** `{', '.join(manifest['splits'].keys())}` (strictly excluded: `test`, `boundary_quarantine`).")
    lines.append(f"- **Cross-Split `sample_id` Overlap:** `{cross['sample_id_overlap']}`")
    lines.append(f"- **Cross-Split `journey_id` Overlap:** `{cross['journey_id_overlap']}`")
    lines.append("- **Partition Filename Parity:** Verified bidirectionally between `context/<split>` and `targets/<split>`.")
    lines.append("- **One-to-One Join & Alignment:** Verified unique and equal `sample_id` sets per partition, raw `destination_event_id` parity prior to dropping target copy, and exact keyed pre/post reload value parity.")
    lines.append(f"- **Target Identity (`target_delay_change_min == target_arrival_delay_min - current_delay_min`):** Verified within `atol = {TARGET_IDENTITY_ATOL}` across all rows.")
    lines.append("- **Parquet Compression:** Zstandard (`zstd`, level 5). All features and targets stored separately.")
    lines.append("")

    lines.append("## 3. Source Schema Findings & Normalization Audit")
    lines.append("")
    lines.append("### 3.1 `train_type_normalized` Audit")
    lines.append("")
    any_src_norm = any(
        info["source_had_train_type_normalized"] for info in manifest["splits"].values()
    )
    allow_audit = manifest.get("allowlist_audit", {})
    if not any_src_norm:
        if allow_audit.get("policy_expects_train_type_normalized"):
            src_cols = allow_audit.get("source_context_column_count")
            pol_cols = allow_audit.get("policy_context_column_count")
            lines.append(
                f"- **Finding (Outdated Local Materialized Context):** `train_type_normalized` is absent from the "
                f"local gitignored source Parquets under `V2.2/Release/context/{{train,validation}}/` "
                f"(`{src_cols}` columns on disk), even though the current `V2.2/Release/code/materialize.py`, "
                f"`V2.2/Release/column_policy.json`, and `V2.2/Release/code/features.py` specify a `{pol_cols}`-column "
                f"context including `train_type_normalized`, `suspicious_arrival`, and `weather_mapping_valid`. "
                f"Because `V2.2/Release/context/` is gitignored, the local checkout retains the pre-PR#2/PR#3 materialized "
                f"Parquets; Stage 3B derived `train_type_normalized` via the identical V2.2 normalization rule and "
                f"validated the 8 predictors through `V2.2/Release/code/features.py` (`select_features`)."
            )
        else:
            lines.append(
                "- **Finding:** `train_type_normalized` is absent from the source context Parquets; "
                "derived from `train_type` using the V2.2 normalization mapping."
            )
    else:
        lines.append(
            "- **Finding:** Source context already contained `train_type_normalized`; verified 100% consistent "
            "against strip + uppercase + V2.2 canonical code mapping and validated through `features.py` allowlist."
        )
    lines.append(
        "- **Normalization Applied:** `strip().upper()` followed by `MAIL/EXPRESS -> MEX`, "
        "`SUPERFAST -> SUF`, `EMU - DELHI -> EMU`; all other categories preserved verbatim."
    )
    lines.append("")
    lines.append("| Split | Mapped Rows (`MAIL/EXPRESS`, `SUPERFAST`, `EMU - DELHI`) | Normalized Categories |")
    lines.append("|---|---:|---|")
    for split, info in manifest["splits"].items():
        cats = ", ".join(
            f"`{k}` ({v:,})"
            for k, v in sorted(
                info["norm_train_type_counts"].items(), key=lambda kv: (-kv[1], kv[0])
            )
        )
        lines.append(f"| `{split}` | {info['train_type_mapped_rows']:,} | {cats} |")
    lines.append("")

    lines.append("### 3.2 64-Bit Integer ID Representation")
    lines.append("")
    for split, id_info in manifest["id_bijection_checks"].items():
        mode = id_info["mode"]
        if mode == "decoded_from_sample_id":
            lines.append(
                f"- **`{split}`:** Source context stores `sample_id` as `int64` and `journey_id`, `trigger_id`, "
                f"`destination_event_id` as pipe-delimited strings (`train_no|date...`). Decoded exact V2.2 64-bit "
                f"integer keys from `sample_id` (`journey_id = sample_id // 1_000_000`, `trigger_id = sample_id // 1_000`, "
                f"`destination_event_id = (sample_id // 1_000_000) * 1_000 + (sample_id % 1_000)`) and verified strict "
                f"split-wide 1-to-1 bijection (`{id_info['distinct_journey_ids']:,}` journeys, "
                f"`{id_info['distinct_trigger_ids']:,}` triggers, "
                f"`{id_info['distinct_destination_event_ids']:,}` destinations)."
            )
        else:
            lines.append(
                f"- **`{split}`:** Source IDs were native `int64` and preserved directly."
            )
    lines.append("")

    lines.append("## 4. Bucket Distributions by Split")
    lines.append("")
    lines.append(f"Delay edges (`bisect_right`): `{list(DELAY_EDGES)}` -> codes `0..6`.")
    lines.append("")
    lines.append("| Code | Interval (min) | " + " | ".join(f"`{s}` Rows (%)" for s in manifest["splits"]) + " |")
    lines.append("|---:|---|" + "|".join("---:" for _ in manifest["splits"]) + "|")
    for code, label in enumerate(DELAY_BUCKET_LABELS):
        cells = []
        for split, info in manifest["splits"].items():
            cnt = info["delay_bucket_counts"].get(str(code), info["delay_bucket_counts"].get(code, 0))
            pct = (100.0 * cnt / info["rows"]) if info["rows"] else 0.0
            cells.append(f"{cnt:,} ({pct:.2f}%)")
        lines.append(f"| {code} | `{label}` | " + " | ".join(cells) + " |")
    lines.append("")

    lines.append(f"Scheduled segment duration edges (`bisect_right`): `{list(DURATION_EDGES)}` -> codes `0..5`.")
    lines.append("")
    lines.append("| Code | Interval (min) | " + " | ".join(f"`{s}` Rows (%)" for s in manifest["splits"]) + " |")
    lines.append("|---:|---|" + "|".join("---:" for _ in manifest["splits"]) + "|")
    for code, label in enumerate(DURATION_BUCKET_LABELS):
        cells = []
        for split, info in manifest["splits"].items():
            cnt = info["duration_bucket_counts"].get(str(code), info["duration_bucket_counts"].get(code, 0))
            pct = (100.0 * cnt / info["rows"]) if info["rows"] else 0.0
            cells.append(f"{cnt:,} ({pct:.2f}%)")
        lines.append(f"| {code} | `{label}` | " + " | ".join(cells) + " |")
    lines.append("")

    lines.append("## 5. Null Counts by Column")
    lines.append("")
    lines.append("| Table | Column | " + " | ".join(f"`{s}` Nulls" for s in manifest["splits"]) + " |")
    lines.append("|---|---|" + "|".join("---:" for _ in manifest["splits"]) + "|")
    for col in FEATURE_COLUMNS:
        vals = [f"{manifest['splits'][s]['null_counts_features'].get(col, 0):,}" for s in manifest["splits"]]
        lines.append(f"| `features` | `{col}` | " + " | ".join(vals) + " |")
    for col in TARGET_COLUMNS:
        vals = [f"{manifest['splits'][s]['null_counts_targets'].get(col, 0):,}" for s in manifest["splits"]]
        lines.append(f"| `targets` | `{col}` | " + " | ".join(vals) + " |")
    lines.append("")

    return "\n".join(lines)


def prepare_datasets(
    *,
    source_root: Path | str = DEFAULT_SOURCE_ROOT,
    output_root: Path | str = DEFAULT_OUTPUT_ROOT,
    reports_dir: Path | str = DEFAULT_REPORTS_DIR,
    splits: Sequence[str] = ALLOWED_SPLITS,
    expect_full_release: bool = True,
    bucket_config_path: Path | str = BUCKET_CONFIG_PATH,
) -> dict[str, Any]:
    """Run the full staged data-preparation pipeline for train and validation splits."""
    src_root = Path(source_root).resolve()
    out_root = Path(output_root).resolve()
    rep_dir = Path(reports_dir).resolve()
    validated_splits = tuple(require_allowed_split(s) for s in splits)
    if len(set(validated_splits)) != len(validated_splits):
        raise ValueError(f"Duplicate split names requested: {validated_splits}")

    bucket_cfg = load_bucket_config(bucket_config_path)
    policy_path = src_root / "column_policy.json"
    release_features_mod = _load_release_features_module(src_root)
    last_allowlist_audit: dict[str, Any] = {}

    # Verify split-wide source ID bijection before transforming
    id_bijection = _verify_source_id_bijection_splitwide(src_root, validated_splits)

    out_root.mkdir(parents=True, exist_ok=True)
    staging_parent = out_root
    staging_dir = Path(tempfile.mkdtemp(prefix=".staging_3b_", dir=staging_parent))

    try:
        splits_manifest: dict[str, Any] = {}
        for split in validated_splits:
            matched_names = _match_partition_names(src_root, split)
            partitions_meta: list[dict[str, Any]] = []
            agg_nulls_feat = {c: 0 for c in FEATURE_COLUMNS}
            agg_nulls_tgt = {c: 0 for c in TARGET_COLUMNS}
            agg_delay_buckets = {str(i): 0 for i in range(len(DELAY_BUCKET_LABELS))}
            agg_dur_buckets = {str(i): 0 for i in range(len(DURATION_BUCKET_LABELS))}
            agg_raw_tt: dict[str, int] = {}
            agg_norm_tt: dict[str, int] = {}
            total_mapped_rows = 0
            any_src_norm = False
            max_resid = 0.0

            for fname in matched_names:
                ctx_path = src_root / "context" / split / fname
                tgt_path = src_root / "targets" / split / fname
                feat_out = staging_dir / split / "features" / fname
                tgt_out = staging_dir / split / "targets" / fname

                part_info = _prepare_single_partition(
                    ctx_path=ctx_path,
                    tgt_path=tgt_path,
                    feat_out_path=feat_out,
                    tgt_out_path=tgt_out,
                    policy_path=policy_path if policy_path.is_file() else None,
                    release_features_mod=release_features_mod,
                )
                last_allowlist_audit = part_info["allowlist_audit"]
                partitions_meta.append(
                    {
                        "filename": fname,
                        "rows": part_info["rows"],
                        "distinct_journeys": part_info["distinct_journeys"],
                        "features_relpath": f"{split}/features/{fname}",
                        "targets_relpath": f"{split}/targets/{fname}",
                        "features_sha256": part_info["features_sha256"],
                        "targets_sha256": part_info["targets_sha256"],
                        "features_bytes": part_info["features_bytes"],
                        "targets_bytes": part_info["targets_bytes"],
                        "source_context_sha256": part_info["source_context_sha256"],
                        "source_targets_sha256": part_info["source_targets_sha256"],
                        "max_target_identity_abs_diff": part_info["max_target_identity_abs_diff"],
                    }
                )
                max_resid = max(max_resid, part_info["max_target_identity_abs_diff"])
                any_src_norm = any_src_norm or part_info["source_had_train_type_normalized"]
                total_mapped_rows += part_info["train_type_mapped_rows"]
                for col, cnt in part_info["null_counts_features"].items():
                    agg_nulls_feat[col] += cnt
                for col, cnt in part_info["null_counts_targets"].items():
                    agg_nulls_tgt[col] += cnt
                for b, cnt in part_info["delay_bucket_counts"].items():
                    agg_delay_buckets[str(b)] += cnt
                for b, cnt in part_info["duration_bucket_counts"].items():
                    agg_dur_buckets[str(b)] += cnt
                for k, cnt in part_info["raw_train_type_counts"].items():
                    agg_raw_tt[k] = agg_raw_tt.get(k, 0) + cnt
                for k, cnt in part_info["norm_train_type_counts"].items():
                    agg_norm_tt[k] = agg_norm_tt.get(k, 0) + cnt

            splits_manifest[split] = {
                "partition_count": len(partitions_meta),
                "rows": sum(p["rows"] for p in partitions_meta),
                "distinct_journeys": 0,  # filled from DuckDB global check below
                "max_target_identity_abs_diff": max_resid,
                "source_had_train_type_normalized": any_src_norm,
                "train_type_mapped_rows": total_mapped_rows,
                "raw_train_type_counts": agg_raw_tt,
                "norm_train_type_counts": agg_norm_tt,
                "null_counts_features": agg_nulls_feat,
                "null_counts_targets": agg_nulls_tgt,
                "delay_bucket_counts": agg_delay_buckets,
                "duration_bucket_counts": agg_dur_buckets,
                "partitions": partitions_meta,
            }

        # Verify staging cross-partition uniqueness, cross-split disjointness, and full-release counts
        staged_checks = _verify_staged_cross_partition_and_split(
            staging_root=staging_dir,
            splits=validated_splits,
            expect_full_release=expect_full_release,
        )
        for split in validated_splits:
            splits_manifest[split]["distinct_journeys"] = staged_checks["splits"][split][
                "distinct_journey_ids"
            ]

        # Atomically publish verified staging splits
        _publish_staged_splits(staging_dir, out_root, validated_splits)
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)

    # Assemble manifest and report
    combined_rows = sum(splits_manifest[s]["rows"] for s in validated_splits)
    try:
        src_display = str(src_root.relative_to(REPO_ROOT).as_posix())
    except ValueError:
        src_display = str(src_root)
    try:
        out_display = str(out_root.relative_to(REPO_ROOT).as_posix())
    except ValueError:
        out_display = str(out_root)

    manifest: dict[str, Any] = {
        "contract_version": CONTRACT_VERSION,
        "release": RELEASE_NAME,
        "run_mode": "full_release" if expect_full_release else "fixture_or_custom",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_root": src_display,
        "output_root": out_display,
        "compression": {"codec": PARQUET_COMPRESSION, "level": PARQUET_COMPRESSION_LEVEL},
        "train_type_normalization_map": TRAIN_TYPE_NORMALIZATION_MAP,
        "bucket_config": bucket_cfg,
        "schemas": {
            "features": _format_schema_dict(FEATURE_ARROW_SCHEMA),
            "targets": _format_schema_dict(TARGET_ARROW_SCHEMA),
        },
        "combined_rows": combined_rows,
        "allowlist_audit": last_allowlist_audit,
        "cross_split_checks": staged_checks["cross_split"],
        "id_bijection_checks": id_bijection,
        "splits": splits_manifest,
    }

    rep_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = rep_dir / "dataset_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    report_path = rep_dir / "dataset_preparation_report.md"
    report_path.write_text(_render_preparation_report(manifest) + "\n", encoding="utf-8")

    return manifest


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare Fog Mode Stage 3B train/validation Parquet partitions (3B-v1)."
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=DEFAULT_SOURCE_ROOT,
        help="Path to V2.2/Release directory (default: V2.2/Release).",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Output root for prepared partitions (default: models/historical/data).",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=DEFAULT_REPORTS_DIR,
        help="Directory for dataset_manifest.json and dataset_preparation_report.md.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=list(ALLOWED_SPLITS),
        default=list(ALLOWED_SPLITS),
        help="Splits to prepare (allowlisted: train, validation).",
    )
    parser.add_argument(
        "--fixture-mode",
        action="store_true",
        help="Disable full-release row-count assertions (for synthetic fixture runs).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    manifest = prepare_datasets(
        source_root=args.source_root,
        output_root=args.output_root,
        reports_dir=args.reports_dir,
        splits=args.splits,
        expect_full_release=not args.fixture_mode,
    )
    for split, info in manifest["splits"].items():
        print(
            f"[prepare_datasets] split={split} partitions={info['partition_count']} "
            f"rows={info['rows']:,} journeys={info['distinct_journeys']:,} "
            f"max_resid={info['max_target_identity_abs_diff']:.3e}",
            flush=True,
        )
    print(
        f"[prepare_datasets] combined_rows={manifest['combined_rows']:,} "
        f"mode={manifest['run_mode']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
