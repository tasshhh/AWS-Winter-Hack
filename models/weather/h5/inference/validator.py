"""Strict fail-closed validation for H5-v1 manifests, ancestry, tables, and features."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from models.weather.h5.inference.contract import (
    CONTRACT_VERSION,
    DELAY_EDGES,
    DURATION_EDGES,
    EXPECTED_VALIDATION_PARTITIONS,
    H4_MANIFEST_SHA256_EXPECTED,
    KEY_LOGICAL_TYPES,
    LEVEL_KEYS,
    LEVEL_ORDER,
    LEVEL_WEATHER_FILE,
    PROHIBITED_INPUT_COLUMNS,
    RELEASE_NAME,
    RUN_ID,
    VALIDATION_FEATURE_COLUMNS,
    VALIDATION_FEATURE_SPEC,
    VARIANT_CONFIG,
    VARIANTS,
    bucket_array,
    expected_weather_table_spec,
    is_valid_sha256_hex,
    sha256_file,
)


@dataclass(frozen=True)
class VerifiedFileEntry:
    """One verified file entry from an upstream stage manifest."""

    rel_path: str
    abs_path: Path
    size_bytes: int
    sha256: str
    rows: int | None


@dataclass(frozen=True)
class VerifiedUpstreamStage:
    """Verified upstream stage manifest metadata and file index."""

    stage: str
    stage_dir: Path
    manifest_path: Path
    manifest_sha256: str
    manifest: dict[str, Any]
    data_id: str
    h4_manifest_sha256: str | None
    upstream: dict[str, str]
    files_by_rel: dict[str, VerifiedFileEntry]


def arrow_type_matches(arrow_type: pa.DataType, logical_type: str) -> bool:
    """Return True if a PyArrow DataType satisfies the H5-v1 logical type."""
    if logical_type == "int64":
        return pa.types.is_int64(arrow_type)
    if logical_type == "uint8":
        return pa.types.is_uint8(arrow_type)
    if logical_type in ("int8", "int8_nullable"):
        return pa.types.is_int8(arrow_type)
    if logical_type in ("float64", "float64_nullable"):
        return pa.types.is_float64(arrow_type)
    if logical_type == "string":
        return (
            pa.types.is_string(arrow_type)
            or pa.types.is_large_string(arrow_type)
            or pa.types.is_string_view(arrow_type)
        )
    if logical_type == "timestamp_tz":
        return pa.types.is_timestamp(arrow_type) and arrow_type.tz is not None
    if logical_type == "date32":
        return pa.types.is_date32(arrow_type)
    return False


def resolve_contained_path(root_dir: Path, rel_path: str, label: str) -> Path:
    """Resolve a relative manifest path and enforce strict containment within root_dir."""
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise ValueError(f"Invalid relative path for {label}: {rel_path!r}")
    norm_rel = rel_path.replace("\\", "/")
    if norm_rel.startswith("/") or Path(rel_path).is_absolute():
        raise ValueError(f"Manifest path for {label} must be relative, got {rel_path!r}")
    parts = Path(norm_rel).parts
    if any(p == ".." for p in parts):
        raise ValueError(f"Manifest path for {label} must not traverse upward: {rel_path!r}")

    resolved_root = root_dir.resolve()
    resolved_target = (resolved_root / norm_rel).resolve()
    try:
        resolved_target.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(f"Manifest path for {label} escapes stage root: {rel_path!r}") from exc
    if not resolved_target.is_file():
        raise FileNotFoundError(f"Declared file for {label} does not exist: {resolved_target}")
    return resolved_target


def _parse_manifest_json(manifest_path: Path, stage_label: str) -> tuple[dict[str, Any], str]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"{stage_label} manifest.json not found at {manifest_path}")
    manifest_sha = sha256_file(manifest_path)
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Failed to parse {stage_label} manifest at {manifest_path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{stage_label} manifest root must be a JSON object.")
    return payload, manifest_sha


def _validate_stage_manifest_envelope(
    manifest: Mapping[str, Any],
    *,
    expected_stage: str,
    expected_run_id: str | None = RUN_ID,
    require_h4_sha: bool = False,
) -> tuple[str, str | None, dict[str, str], list[dict[str, Any]]]:
    for req in ("status", "contract", "release", "run_id", "stage", "data_id", "files"):
        if req not in manifest:
            raise ValueError(f"{expected_stage} manifest missing required field {req!r}.")

    if manifest["status"] != "complete":
        raise ValueError(
            f"{expected_stage} manifest status must be 'complete', got {manifest['status']!r}."
        )
    if manifest["contract"] != CONTRACT_VERSION:
        raise ValueError(
            f"{expected_stage} manifest contract mismatch: expected {CONTRACT_VERSION!r}, "
            f"got {manifest['contract']!r}."
        )
    if manifest["release"] != RELEASE_NAME:
        raise ValueError(
            f"{expected_stage} manifest release mismatch: expected {RELEASE_NAME!r}, "
            f"got {manifest['release']!r}."
        )
    if expected_run_id is not None and manifest["run_id"] != expected_run_id:
        raise ValueError(
            f"{expected_stage} manifest run_id mismatch: expected {expected_run_id!r}, "
            f"got {manifest['run_id']!r}."
        )
    if manifest["stage"] != expected_stage:
        raise ValueError(
            f"Manifest stage mismatch: expected {expected_stage!r}, got {manifest['stage']!r}."
        )

    data_id = manifest["data_id"]
    if not isinstance(data_id, str) or not data_id.strip():
        raise ValueError(f"{expected_stage} manifest data_id must be a non-empty string.")

    h4_sha = manifest.get("h4_manifest_sha256")
    if h4_sha is not None:
        if not is_valid_sha256_hex(h4_sha):
            raise ValueError(
                f"{expected_stage} manifest h4_manifest_sha256 is not a valid SHA-256 hex digest: {h4_sha!r}"
            )
        h4_sha = h4_sha.lower()
    elif require_h4_sha:
        raise ValueError(f"{expected_stage} manifest is missing required 'h4_manifest_sha256'.")

    raw_upstream = manifest.get("upstream", {})
    if raw_upstream is None:
        raw_upstream = {}
    if not isinstance(raw_upstream, dict):
        raise ValueError(f"{expected_stage} manifest 'upstream' must be a JSON object.")
    upstream: dict[str, str] = {}
    for k, v in raw_upstream.items():
        if not isinstance(k, str) or not k.strip():
            raise ValueError(f"{expected_stage} manifest has invalid upstream key: {k!r}")
        if not is_valid_sha256_hex(v):
            raise ValueError(
                f"{expected_stage} manifest upstream[{k!r}] is not a valid SHA-256 hex digest: {v!r}"
            )
        upstream[k] = v.lower()

    files = manifest["files"]
    if not isinstance(files, list) or len(files) == 0:
        raise ValueError(f"{expected_stage} manifest 'files' must be a non-empty array.")
    for idx, entry in enumerate(files):
        if not isinstance(entry, dict):
            raise ValueError(f"{expected_stage} manifest files[{idx}] must be an object.")
        for key in ("path", "bytes", "sha256"):
            if key not in entry:
                raise ValueError(f"{expected_stage} manifest files[{idx}] missing {key!r}.")

    return data_id, h4_sha, upstream, files


def _verify_file_entries(
    stage_dir: Path,
    raw_entries: Sequence[Mapping[str, Any]],
    *,
    stage_label: str,
    rel_filter: Any = None,
) -> dict[str, VerifiedFileEntry]:
    """Verify bytes and SHA-256 for selected manifest file entries.

    Only entries matched by ``rel_filter(rel_path)`` are opened on disk so that
    The inference stage never opens train data or validation targets.
    """
    verified: dict[str, VerifiedFileEntry] = {}
    seen_paths: set[str] = set()
    for idx, entry in enumerate(raw_entries):
        raw_path = entry["path"]
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError(f"{stage_label} files[{idx}].path must be a non-empty string.")
        norm_rel = raw_path.replace("\\", "/")
        if norm_rel in seen_paths:
            raise ValueError(f"{stage_label} manifest lists duplicate file path: {norm_rel!r}")
        seen_paths.add(norm_rel)

        # Explicitly reject prohibited splits anywhere in a consumed manifest's permitted files.
        lower_parts = {p.lower() for p in Path(norm_rel).parts}
        if "test" in lower_parts or "boundary_quarantine" in lower_parts:
            raise ValueError(
                f"{stage_label} manifest contains prohibited split path: {norm_rel!r}"
            )

        if rel_filter is not None and not rel_filter(norm_rel):
            continue

        expected_bytes = entry["bytes"]
        if isinstance(expected_bytes, bool) or not isinstance(expected_bytes, int) or expected_bytes < 0:
            raise ValueError(
                f"{stage_label} files[{idx}].bytes must be a non-negative int, got {expected_bytes!r}"
            )
        expected_sha = entry["sha256"]
        if not is_valid_sha256_hex(expected_sha):
            raise ValueError(
                f"{stage_label} files[{idx}].sha256 must be a 64-char hex digest, got {expected_sha!r}"
            )
        expected_rows = entry.get("rows")
        if expected_rows is not None and (
            isinstance(expected_rows, bool) or not isinstance(expected_rows, int) or expected_rows < 0
        ):
            raise ValueError(
                f"{stage_label} files[{idx}].rows must be a non-negative int or null, got {expected_rows!r}"
            )

        abs_path = resolve_contained_path(stage_dir, norm_rel, f"{stage_label}:{norm_rel}")
        actual_bytes = abs_path.stat().st_size
        if actual_bytes != expected_bytes:
            raise ValueError(
                f"Byte size mismatch for {stage_label}:{norm_rel}: "
                f"manifest says {expected_bytes}, disk has {actual_bytes}"
            )
        actual_sha = sha256_file(abs_path)
        if actual_sha.lower() != expected_sha.lower():
            raise ValueError(
                f"SHA-256 mismatch for {stage_label}:{norm_rel}: "
                f"expected {expected_sha.lower()}, got {actual_sha.lower()}"
            )

        verified[norm_rel] = VerifiedFileEntry(
            rel_path=norm_rel,
            abs_path=abs_path,
            size_bytes=actual_bytes,
            sha256=actual_sha.lower(),
            rows=expected_rows,
        )
    return verified


def is_permitted_validation_feature_relpath(rel_path: str) -> bool:
    """Return True only for input preparation validation/features/part-*.parquet files."""
    norm = rel_path.replace("\\", "/")
    parts = Path(norm).parts
    return (
        len(parts) == 3
        and parts[0] == "validation"
        and parts[1] == "features"
        and parts[2].startswith("part-")
        and parts[2].endswith(".parquet")
    )


def verify_inputs_stage(
    inputs_dir: Path,
    *,
    expected_data_id: str | None = None,
    expected_h4_manifest_sha256: str | None = None,
    expected_run_id: str | None = RUN_ID,
    require_production_partitions: bool = True,
) -> VerifiedUpstreamStage:
    """Verify the input-preparation stage's inputs manifest and ONLY validation/features/part-*.parquet files.

    Never opens train/files or any target/label files.
    """
    stage_dir = Path(inputs_dir).resolve()
    manifest_path = stage_dir / "manifest.json"
    manifest, manifest_sha = _parse_manifest_json(manifest_path, "inputs")
    data_id, h4_sha, upstream, raw_files = _validate_stage_manifest_envelope(
        manifest,
        expected_stage="inputs",
        expected_run_id=expected_run_id,
        require_h4_sha=False,
    )

    if expected_data_id is not None and data_id != expected_data_id:
        raise ValueError(
            f"inputs manifest data_id mismatch: expected {expected_data_id!r}, got {data_id!r}"
        )
    if expected_h4_manifest_sha256 is not None and h4_sha is not None:
        if h4_sha != expected_h4_manifest_sha256.lower():
            raise ValueError(
                f"inputs manifest h4_manifest_sha256 mismatch: expected "
                f"{expected_h4_manifest_sha256.lower()!r}, got {h4_sha!r}"
            )

    # Confirm no validation/labels files are advertised by input-preparation.
    for entry in raw_files:
        norm = str(entry["path"]).replace("\\", "/")
        parts = Path(norm).parts
        if len(parts) >= 2 and parts[0] == "validation" and parts[1] in ("labels", "targets"):
            raise ValueError(
                f"inputs manifest must not include validation labels/targets: {norm!r}"
            )

    verified = _verify_file_entries(
        stage_dir,
        raw_files,
        stage_label="inputs",
        rel_filter=is_permitted_validation_feature_relpath,
    )
    if not verified:
        raise ValueError(
            f"inputs manifest at {manifest_path} contains no validation/features/part-*.parquet entries."
        )
    if require_production_partitions and len(verified) != EXPECTED_VALIDATION_PARTITIONS:
        raise ValueError(
            f"Expected {EXPECTED_VALIDATION_PARTITIONS} validation feature partitions in production, "
            f"found {len(verified)}."
        )

    return VerifiedUpstreamStage(
        stage="inputs",
        stage_dir=stage_dir,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        manifest=manifest,
        data_id=data_id,
        h4_manifest_sha256=h4_sha,
        upstream=upstream,
        files_by_rel=verified,
    )


def expected_artifact_table_relpaths() -> set[str]:
    """Return the exact set of 10 required training weather table relative paths."""
    paths: set[str] = set()
    for variant in VARIANTS:
        subdir = VARIANT_CONFIG[variant]["subdir"]
        for level in LEVEL_ORDER:
            paths.add(f"{subdir}/{LEVEL_WEATHER_FILE[level]}")
    return paths


def verify_artifacts_stage(
    artifacts_dir: Path,
    *,
    expected_data_id: str | None = None,
    expected_h4_manifest_sha256: str | None = None,
    expected_inputs_manifest_sha256: str | None = None,
    expected_run_id: str | None = RUN_ID,
) -> VerifiedUpstreamStage:
    """Verify the training stage's artifacts manifest, ancestry, and all 10 weather table hashes."""
    stage_dir = Path(artifacts_dir).resolve()
    manifest_path = stage_dir / "manifest.json"
    manifest, manifest_sha = _parse_manifest_json(manifest_path, "artifacts")
    data_id, h4_sha, upstream, raw_files = _validate_stage_manifest_envelope(
        manifest,
        expected_stage="artifacts",
        expected_run_id=expected_run_id,
        require_h4_sha=True,
    )

    if expected_data_id is not None and data_id != expected_data_id:
        raise ValueError(
            f"artifacts manifest data_id mismatch: expected {expected_data_id!r}, got {data_id!r}"
        )
    if expected_h4_manifest_sha256 is not None and h4_sha != expected_h4_manifest_sha256.lower():
        raise ValueError(
            f"artifacts manifest h4_manifest_sha256 mismatch: expected "
            f"{expected_h4_manifest_sha256.lower()!r}, got {h4_sha!r}"
        )

    if "inputs" not in upstream:
        raise ValueError("artifacts manifest upstream must declare 'inputs' manifest SHA-256.")
    if (
        expected_inputs_manifest_sha256 is not None
        and upstream["inputs"] != expected_inputs_manifest_sha256.lower()
    ):
        raise ValueError(
            "Upstream ancestry mismatch: artifacts.upstream['inputs']="
            f"{upstream['inputs']!r} does not match consumed inputs manifest SHA-256 "
            f"{expected_inputs_manifest_sha256.lower()!r}."
        )

    required_tables = expected_artifact_table_relpaths()
    verified = _verify_file_entries(
        stage_dir,
        raw_files,
        stage_label="artifacts",
        rel_filter=lambda rel: rel in required_tables,
    )
    missing_tables = sorted(required_tables - set(verified.keys()))
    if missing_tables:
        raise ValueError(
            f"artifacts manifest is missing required weather table(s): {missing_tables}"
        )

    return VerifiedUpstreamStage(
        stage="artifacts",
        stage_dir=stage_dir,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        manifest=manifest,
        data_id=data_id,
        h4_manifest_sha256=h4_sha,
        upstream=upstream,
        files_by_rel=verified,
    )


def verify_h4_manifest_hash(
    h4_dir: Path,
    *,
    expected_h4_manifest_sha256: str | None = H4_MANIFEST_SHA256_EXPECTED,
) -> str:
    """Verify H4 manifest.json SHA-256 directly from disk."""
    manifest_path = Path(h4_dir).resolve() / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"H4 manifest.json not found at {manifest_path}")
    actual_sha = sha256_file(manifest_path).lower()
    if expected_h4_manifest_sha256 is not None and actual_sha != expected_h4_manifest_sha256.lower():
        raise ValueError(
            f"H4 manifest SHA-256 mismatch at {manifest_path}: "
            f"expected {expected_h4_manifest_sha256.lower()}, got {actual_sha}"
        )
    return actual_sha


def _validate_non_null_string_series(series: pd.Series, label: str) -> pd.Series:
    if len(series) == 0:
        return pd.Series([], dtype="string", index=series.index)
    values = series.tolist()
    out: list[str] = []
    for idx, val in enumerate(values):
        if val is None or val is pd.NA or (isinstance(val, float) and math.isnan(val)):
            raise ValueError(f"{label} contains null value at row {idx}.")
        if not isinstance(val, str):
            raise ValueError(
                f"{label} requires string values, got {type(val).__name__} ({val!r}) at row {idx}."
            )
        if val.strip() == "":
            raise ValueError(f"{label} contains empty/whitespace string at row {idx}.")
        out.append(val)
    return pd.Series(out, dtype="string", index=series.index)


def _validate_nullable_string_series(series: pd.Series, label: str) -> pd.Series:
    if len(series) == 0:
        return pd.Series([], dtype="string", index=series.index)
    values = series.tolist()
    out: list[str | None] = []
    for idx, val in enumerate(values):
        if val is None or val is pd.NA or (isinstance(val, float) and math.isnan(val)):
            out.append(None)
        elif isinstance(val, str):
            out.append(None if val.strip() == "" else val)
        else:
            raise ValueError(
                f"{label} requires string or null values, got {type(val).__name__} ({val!r}) at row {idx}."
            )
    return pd.Series(out, dtype="string", index=series.index)


def load_and_validate_weather_table(
    *,
    variant: str,
    level: str,
    entry: VerifiedFileEntry,
    ordinary_table: pd.DataFrame,
) -> pd.DataFrame:
    """Load one training weather table and validate schema, keys, domains, stats, and H4 membership.

    Raises ValueError on any corruption, schema mismatch, duplicate key, null weather key,
    invalid category domain, invalid counts, non-finite median, or eligible weather key not
    present in the corresponding ordinary H4 table.
    """
    label = f"{variant}/{LEVEL_WEATHER_FILE[level]}"
    allowed_categories: frozenset[int] = VARIANT_CONFIG[variant]["allowed_categories"]

    try:
        arrow_table = pq.read_table(entry.abs_path)
    except Exception as exc:
        raise ValueError(f"Failed to read weather Parquet table {label} ({entry.abs_path}): {exc}") from exc

    if entry.rows is not None and arrow_table.num_rows != entry.rows:
        raise ValueError(
            f"Row count mismatch for {label}: manifest says {entry.rows}, Parquet has {arrow_table.num_rows}."
        )

    expected_spec = expected_weather_table_spec(level)
    expected_cols = [c for c, _ in expected_spec]
    actual_cols = list(arrow_table.column_names)
    if actual_cols != expected_cols:
        raise ValueError(
            f"Schema column mismatch for {label}: expected {expected_cols}, got {actual_cols}."
        )

    for col, logical in expected_spec:
        field_type = arrow_table.schema.field(col).type
        if not arrow_type_matches(field_type, logical):
            raise ValueError(
                f"Schema type mismatch for {label}.{col}: expected {logical}, got {field_type}."
            )

    df = arrow_table.to_pandas()
    key_cols = list(LEVEL_KEYS[level])
    full_key_cols = key_cols + ["weather_bucket"]

    # Validate ordinary key columns (non-null, valid domains).
    for col in key_cols:
        if KEY_LOGICAL_TYPES[col] == "string":
            df[col] = _validate_non_null_string_series(df[col], f"{label}.{col}")
        else:
            if df[col].isna().any():
                raise ValueError(f"{label}.{col} contains null values.")
            arr = df[col].to_numpy(dtype=np.int8, copy=False)
            max_code = len(DELAY_EDGES) if col == "delay_bucket" else len(DURATION_EDGES)
            if np.any((arr < 0) | (arr > max_code)):
                raise ValueError(
                    f"{label}.{col} has out-of-range bucket codes (expected 0..{max_code})."
                )
            df[col] = pd.Series(arr, dtype="int8", index=df.index)

    # Validate weather_bucket (non-null int8 within variant category domain).
    if df["weather_bucket"].isna().any():
        raise ValueError(f"{label}.weather_bucket contains null values (prohibited).")
    wb_arr = df["weather_bucket"].to_numpy(dtype=np.int8, copy=False)
    invalid_wb = sorted(set(int(v) for v in np.unique(wb_arr)) - allowed_categories)
    if invalid_wb:
        raise ValueError(
            f"{label}.weather_bucket contains invalid categories {invalid_wb}; "
            f"allowed for {variant}: {sorted(allowed_categories)}."
        )
    df["weather_bucket"] = pd.Series(wb_arr, dtype="int8", index=df.index)

    # Unique key including weather_bucket.
    if len(df) > 0 and df.duplicated(subset=full_key_cols).any():
        dup_n = int(df.duplicated(subset=full_key_cols).sum())
        raise ValueError(f"{label} contains {dup_n} duplicate key row(s) on {full_key_cols}.")

    # Validate counts and median_change.
    for count_col in ("sample_count", "journey_count", "date_count"):
        if df[count_col].isna().any():
            raise ValueError(f"{label}.{count_col} contains null values.")
        c_arr = df[count_col].to_numpy(dtype=np.int64, copy=False)
        if np.any(c_arr <= 0):
            raise ValueError(f"{label}.{count_col} contains non-positive values.")
        df[count_col] = pd.Series(c_arr, dtype="int64", index=df.index)

    sc = df["sample_count"].to_numpy(dtype=np.int64, copy=False)
    jc = df["journey_count"].to_numpy(dtype=np.int64, copy=False)
    dc = df["date_count"].to_numpy(dtype=np.int64, copy=False)
    if np.any(jc > sc):
        raise ValueError(f"{label} has journey_count > sample_count.")
    if np.any(dc > jc):
        raise ValueError(f"{label} has date_count > journey_count.")

    if df["median_change"].isna().any():
        raise ValueError(f"{label}.median_change contains null values.")
    mc = df["median_change"].to_numpy(dtype=np.float64, copy=False)
    if not np.all(np.isfinite(mc)):
        raise ValueError(f"{label}.median_change contains non-finite values.")
    df["median_change"] = pd.Series(mc, dtype="float64", index=df.index)

    # Verify every weather key (and specifically every eligible nw>=3 key, plus all keys) belongs
    # to an ordinary H4 group, and weather counts do not exceed ordinary H4 counts.
    if len(df) > 0:
        ord_sub = ordinary_table[key_cols + ["sample_count", "journey_count"]].rename(
            columns={
                "sample_count": "_ord_sample_count",
                "journey_count": "_ord_journey_count",
            }
        )
        merged = df[key_cols + ["weather_bucket", "sample_count", "journey_count"]].merge(
            ord_sub,
            on=key_cols,
            how="left",
            sort=False,
            validate="many_to_one",
        )
        missing_ord = merged["_ord_journey_count"].isna()
        if missing_ord.any():
            n_missing = int(missing_ord.sum())
            sample_bad = merged.loc[missing_ord, key_cols + ["weather_bucket", "journey_count"]].head(3).to_dict("records")
            raise ValueError(
                f"{label} has {n_missing} weather key(s) absent from ordinary H4 {level} table. "
                f"Examples: {sample_bad}"
            )
        ord_jc = merged["_ord_journey_count"].to_numpy(dtype=np.int64, copy=False)
        ord_sc = merged["_ord_sample_count"].to_numpy(dtype=np.int64, copy=False)
        if np.any(jc > ord_jc):
            raise ValueError(
                f"{label} has weather journey_count > ordinary H4 {level} journey_count."
            )
        if np.any(sc > ord_sc):
            raise ValueError(
                f"{label} has weather sample_count > ordinary H4 {level} sample_count."
            )

    return df


def validate_validation_feature_parquet_schema(
    parquet_path: Path,
    *,
    expected_rows: int | None = None,
) -> pa.Table:
    """Read a validation feature partition and enforce exact H5-v1 schema and column order."""
    try:
        table = pq.read_table(parquet_path)
    except Exception as exc:
        raise ValueError(f"Failed to read validation partition {parquet_path}: {exc}") from exc

    if expected_rows is not None and table.num_rows != expected_rows:
        raise ValueError(
            f"Row count mismatch in {parquet_path.name}: manifest says {expected_rows}, "
            f"Parquet has {table.num_rows}."
        )

    actual_cols = list(table.column_names)
    prohibited = sorted(set(actual_cols) & PROHIBITED_INPUT_COLUMNS)
    if prohibited:
        raise ValueError(
            f"Prohibited target/departure columns present in {parquet_path.name}: {prohibited}"
        )

    expected_cols = list(VALIDATION_FEATURE_COLUMNS)
    if actual_cols != expected_cols:
        raise ValueError(
            f"Validation feature schema mismatch in {parquet_path.name}: "
            f"expected {expected_cols}, got {actual_cols}."
        )

    for col, logical in VALIDATION_FEATURE_SPEC:
        field_type = table.schema.field(col).type
        if not arrow_type_matches(field_type, logical):
            raise ValueError(
                f"Validation feature type mismatch in {parquet_path.name}.{col}: "
                f"expected {logical}, got Arrow type {field_type}."
            )

    return table


def validate_feature_dataframe_values(
    df: pd.DataFrame,
    *,
    require_exact_schema_order: bool = True,
    source_label: str = "features",
) -> pd.DataFrame:
    """Validate H5-v1 feature DataFrame values, buckets, IDs, and weather domains.

    Returns a normalized DataFrame preserving input row order and exact values.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"{source_label} must be a pandas DataFrame, got {type(df).__name__}.")

    cols = list(df.columns)
    if len(cols) != len(set(cols)):
        raise ValueError(f"{source_label} contains duplicate column names.")

    prohibited = sorted(set(cols) & PROHIBITED_INPUT_COLUMNS)
    if prohibited:
        raise ValueError(f"Prohibited columns present in {source_label}: {prohibited}")

    if require_exact_schema_order:
        if cols != list(VALIDATION_FEATURE_COLUMNS):
            raise ValueError(
                f"{source_label} columns mismatch: expected {list(VALIDATION_FEATURE_COLUMNS)}, "
                f"got {cols}."
            )
    else:
        missing = sorted(set(VALIDATION_FEATURE_COLUMNS) - set(cols))
        unexpected = sorted(set(cols) - set(VALIDATION_FEATURE_COLUMNS))
        if missing:
            raise ValueError(f"{source_label} missing required columns: {missing}")
        if unexpected:
            raise ValueError(f"{source_label} has unexpected columns: {unexpected}")

    n_rows = len(df)
    if n_rows == 0:
        return df.copy()

    # sample_id: unique signed int64, non-null.
    sid_series = df["sample_id"]
    if pd.api.types.is_bool_dtype(sid_series.dtype) or sid_series.isna().any():
        raise ValueError(f"{source_label}.sample_id must be non-null int64.")
    if not pd.api.types.is_integer_dtype(sid_series.dtype) or pd.api.types.is_unsigned_integer_dtype(
        sid_series.dtype
    ):
        raise ValueError(f"{source_label}.sample_id must be signed integer, got {sid_series.dtype}.")
    sample_ids = sid_series.to_numpy(dtype=np.int64, copy=False)
    if len(np.unique(sample_ids)) != n_rows:
        raise ValueError(f"{source_label}.sample_id contains duplicate IDs within batch.")

    # journey_id: non-null string.
    journey_id = _validate_non_null_string_series(df["journey_id"], f"{source_label}.journey_id")

    # Categorical strings (nullable allowed for optional fallback, never numeric/corrupt).
    train_no = _validate_nullable_string_series(df["train_no"], f"{source_label}.train_no")
    train_type = _validate_nullable_string_series(
        df["train_type_normalized"], f"{source_label}.train_type_normalized"
    )
    curr_stn = _validate_nullable_string_series(
        df["current_station_code"], f"{source_label}.current_station_code"
    )
    dest_stn = _validate_nullable_string_series(
        df["destination_station_code"], f"{source_label}.destination_station_code"
    )
    curr_zone = _validate_nullable_string_series(df["current_zone"], f"{source_label}.current_zone")
    dest_zone = _validate_nullable_string_series(
        df["destination_zone"], f"{source_label}.destination_zone"
    )

    # Numeric predictors.
    if pd.api.types.is_bool_dtype(df["current_delay_min"].dtype):
        raise ValueError(f"{source_label}.current_delay_min cannot be boolean.")
    current_delay = df["current_delay_min"].to_numpy(dtype=np.float64, na_value=np.nan)
    if not np.all(np.isfinite(current_delay)):
        raise ValueError(f"{source_label}.current_delay_min contains NaN or non-finite values.")

    if pd.api.types.is_bool_dtype(df["scheduled_segment_duration_min"].dtype):
        raise ValueError(f"{source_label}.scheduled_segment_duration_min cannot be boolean.")
    sched_dur = df["scheduled_segment_duration_min"].to_numpy(dtype=np.float64, na_value=np.nan)
    if not np.all(np.isfinite(sched_dur)) or np.any(sched_dur < 0.0):
        raise ValueError(
            f"{source_label}.scheduled_segment_duration_min must be finite and >= 0."
        )

    # Buckets must match exact right-insertion edges.
    for b_col in ("delay_bucket", "duration_bucket"):
        if pd.api.types.is_bool_dtype(df[b_col].dtype) or df[b_col].isna().any():
            raise ValueError(f"{source_label}.{b_col} must be non-null int8.")
        if not pd.api.types.is_integer_dtype(df[b_col].dtype):
            raise ValueError(f"{source_label}.{b_col} must have integer dtype, got {df[b_col].dtype}.")
    delay_b = df["delay_bucket"].to_numpy(dtype=np.int8, copy=False)
    dur_b = df["duration_bucket"].to_numpy(dtype=np.int8, copy=False)

    exp_delay_b = bucket_array(current_delay, DELAY_EDGES)
    if not np.array_equal(delay_b, exp_delay_b):
        bad = int(np.flatnonzero(delay_b != exp_delay_b)[0])
        raise ValueError(
            f"{source_label}.delay_bucket mismatch at row {bad}: delay={current_delay[bad]!r} "
            f"expects {int(exp_delay_b[bad])}, got {int(delay_b[bad])}."
        )
    exp_dur_b = bucket_array(sched_dur, DURATION_EDGES)
    if not np.array_equal(dur_b, exp_dur_b):
        bad = int(np.flatnonzero(dur_b != exp_dur_b)[0])
        raise ValueError(
            f"{source_label}.duration_bucket mismatch at row {bad}: duration={sched_dur[bad]!r} "
            f"expects {int(exp_dur_b[bad])}, got {int(dur_b[bad])}."
        )

    # Validate nullable weather fields:
    # fog_a: nullable int8, allowed {0, 1}
    # fog_b: nullable int8, allowed {0, 1, 2}; must be null if route_weather_coverage is null or <= 0.
    # route_weather_coverage: nullable float64 in [0, 1] when non-null.
    fog_a_s = _validate_nullable_int8_weather_series(
        df["fog_a"], f"{source_label}.fog_a", VARIANT_CONFIG["H5-A"]["allowed_categories"]
    )
    fog_b_s = _validate_nullable_int8_weather_series(
        df["fog_b"], f"{source_label}.fog_b", VARIANT_CONFIG["H5-B"]["allowed_categories"]
    )

    if pd.api.types.is_bool_dtype(df["route_weather_coverage"].dtype):
        raise ValueError(f"{source_label}.route_weather_coverage cannot be boolean.")
    cov_arr = df["route_weather_coverage"].to_numpy(dtype=np.float64, na_value=np.nan)
    cov_valid = ~np.isnan(cov_arr)
    if np.any(~np.isfinite(cov_arr[cov_valid])):
        raise ValueError(f"{source_label}.route_weather_coverage contains infinite values.")
    if np.any((cov_arr[cov_valid] < 0.0) | (cov_arr[cov_valid] > 1.0)):
        raise ValueError(
            f"{source_label}.route_weather_coverage has out-of-range values outside [0, 1]."
        )

    # Enforce H5-B coverage contract: positive valid route_weather_coverage required whenever fog_b is non-null.
    fog_b_present = fog_b_s.notna().to_numpy(dtype=bool)
    if np.any(fog_b_present & (~cov_valid | (cov_arr <= 0.0))):
        bad = int(np.flatnonzero(fog_b_present & (~cov_valid | (cov_arr <= 0.0)))[0])
        raise ValueError(
            f"{source_label} violates H5-B coverage contract at row {bad}: "
            f"fog_b={fog_b_s.iloc[bad]!r} with route_weather_coverage={cov_arr[bad]!r}."
        )

    out = pd.DataFrame(
        {
            "sample_id": pd.Series(sample_ids, dtype="int64"),
            "journey_id": journey_id.reset_index(drop=True),
            "train_no": train_no.reset_index(drop=True),
            "train_type_normalized": train_type.reset_index(drop=True),
            "current_station_code": curr_stn.reset_index(drop=True),
            "destination_station_code": dest_stn.reset_index(drop=True),
            "current_zone": curr_zone.reset_index(drop=True),
            "destination_zone": dest_zone.reset_index(drop=True),
            "current_delay_min": pd.Series(current_delay, dtype="float64"),
            "scheduled_segment_duration_min": pd.Series(sched_dur, dtype="float64"),
            "delay_bucket": pd.Series(delay_b, dtype="int8"),
            "duration_bucket": pd.Series(dur_b, dtype="int8"),
            "prediction_timestamp_ist": df["prediction_timestamp_ist"].reset_index(drop=True),
            "journey_date": df["journey_date"].reset_index(drop=True),
            "fog_a": fog_a_s.reset_index(drop=True),
            "fog_b": fog_b_s.reset_index(drop=True),
            "route_weather_coverage": pd.Series(cov_arr, dtype="float64"),
        }
    )
    return out


def _validate_nullable_int8_weather_series(
    series: pd.Series,
    label: str,
    allowed_categories: frozenset[int],
) -> pd.Series:
    """Validate nullable weather category series into pandas nullable Int8 dtype.

    Notes on unseen vs corrupt categories:
    - Non-integer types, booleans, floats with fractional parts, inf/NaN-as-string,
      and out-of-int8 values are rejected as corrupt inputs.
    - Integer values outside allowed_categories are also rejected on input-preparation Parquet files
      (since H5-v1 restricts fog_a to {0, 1} and fog_b to {0, 1, 2}); for direct
      in-memory scoring via predict_one/predict_batch, unseen integer weather categories
      fall back cleanly without matching any table entry.
    """
    if len(series) == 0:
        return pd.Series([], dtype="Int8", index=series.index)
    if pd.api.types.is_bool_dtype(series.dtype):
        raise ValueError(f"{label} cannot have boolean dtype.")

    if isinstance(series.dtype, pd.Int8Dtype) or series.dtype == np.int8:
        s = series.astype("Int8")
    elif pd.api.types.is_integer_dtype(series.dtype):
        non_null = series.dropna().to_numpy(dtype=np.int64, copy=False)
        if np.any((non_null < -128) | (non_null > 127)):
            raise ValueError(f"{label} has values outside int8 range.")
        s = series.astype("Int8")
    elif pd.api.types.is_float_dtype(series.dtype):
        arr = series.to_numpy(dtype=np.float64, na_value=np.nan)
        non_null = arr[~np.isnan(arr)]
        if not np.all(np.isfinite(non_null)):
            raise ValueError(f"{label} contains infinite values.")
        if np.any(np.floor(non_null) != non_null):
            raise ValueError(f"{label} contains non-integer float values.")
        if np.any((non_null < -128) | (non_null > 127)):
            raise ValueError(f"{label} has values outside int8 range.")
        s = pd.Series(
            [pd.NA if np.isnan(v) else int(v) for v in arr], dtype="Int8", index=series.index
        )
    else:
        parsed: list[Any] = []
        for idx, item in enumerate(series.tolist()):
            if item is None or item is pd.NA or (isinstance(item, float) and math.isnan(item)):
                parsed.append(pd.NA)
            elif isinstance(item, (bool, np.bool_)):
                raise ValueError(f"{label} contains boolean value at row {idx}: {item!r}")
            elif isinstance(item, (int, np.integer)):
                iv = int(item)
                if iv < -128 or iv > 127:
                    raise ValueError(f"{label} value out of int8 range at row {idx}: {iv}")
                parsed.append(iv)
            else:
                raise ValueError(
                    f"{label} must contain int8 or null values, got {type(item).__name__} ({item!r}) at row {idx}."
                )
        s = pd.Series(parsed, dtype="Int8", index=series.index)

    non_null_vals = set(int(v) for v in s.dropna().unique().tolist())
    bad_vals = sorted(non_null_vals - allowed_categories)
    if bad_vals:
        raise ValueError(
            f"{label} contains out-of-domain weather category value(s) {bad_vals}; "
            f"expected subset of {sorted(allowed_categories)}."
        )
    return s
