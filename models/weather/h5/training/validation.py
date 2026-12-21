"""Strict fail-closed input, H4 dependency, and output validation for H5-v1 training."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .contract import (
    ALLOWED_DELAY_BUCKETS,
    ALLOWED_DURATION_BUCKETS,
    CATEGORICAL_KEY_FIELDS,
    CONFIG_NAMES,
    CONFIGS,
    CONTRACT_VERSION,
    DELAY_EDGES,
    DURATION_EDGES,
    EXPECTED_DATA_ID,
    EXPECTED_H4_CONTRACT_VERSION,
    EXPECTED_H4_MANIFEST_SHA256,
    EXPECTED_TRAIN_JOURNEYS,
    EXPECTED_TRAIN_PARTITIONS,
    EXPECTED_TRAIN_ROWS,
    KEYS,
    LEVELS_ORDER,
    PRODUCTION_ARTIFACTS_ROOT,
    RELEASE_NAME,
    RUN_ID,
    STAGE_NAME,
    TRAIN_FEATURE_SPEC,
    TRAIN_LABEL_SPEC,
    UPSTREAM_INPUTS_STAGE,
    bucket_array,
    expected_artifact_relpaths,
    expected_h4_table_spec,
    expected_weather_table_spec,
    sha256_file,
    weather_table_relpath,
)

LOGGER = logging.getLogger(__name__)


class H5TrainingValidationError(ValueError):
    """Raised when H5-v1 inputs, H4 dependencies, parity checks, or outputs violate contract."""


@dataclass(frozen=True)
class PartitionInfo:
    """Verified train feature or label partition metadata."""

    relpath: str
    path: Path
    rows: int
    bytes: int
    sha256: str


@dataclass(frozen=True)
class InputsValidationSummary:
    """Verified metadata and audit statistics for the input-preparation stage's train handoff."""

    inputs_dir: Path
    manifest_path: Path
    manifest_sha256: str
    manifest: dict[str, Any]
    data_id: str
    h4_manifest_sha256: str
    feature_partitions: tuple[PartitionInfo, ...]
    label_partitions: tuple[PartitionInfo, ...]
    total_rows: int
    distinct_journeys: int
    distinct_dates: int
    min_journey_date: str
    max_journey_date: str
    audit: dict[str, Any]


@dataclass(frozen=True)
class H4ValidationSummary:
    """Verified metadata and file digests for frozen H4 reference tables."""

    h4_dir: Path
    manifest_path: Path
    manifest_sha256: str
    manifest: dict[str, Any]
    table_paths: dict[str, Path]
    table_sha256s: dict[str, str]
    table_rows: dict[str, int]
    table_bytes: dict[str, int]


def _is_valid_sha256(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    try:
        int(value, 16)
    except ValueError:
        return False
    return True


def _is_logical_type(pa_type: pa.DataType, logical: str) -> bool:
    if logical == "int64":
        return pa.types.is_int64(pa_type)
    if logical == "int8":
        return pa.types.is_int8(pa_type)
    if logical == "float64":
        return pa.types.is_float64(pa_type)
    if logical == "string":
        return pa.types.is_string(pa_type) or pa.types.is_large_string(pa_type)
    if logical == "date32":
        return pa.types.is_date32(pa_type)
    if logical == "timestamp_tz":
        return pa.types.is_timestamp(pa_type) and bool(pa_type.tz)
    raise ValueError(f"Unsupported logical type {logical!r}")


def validate_parquet_schema(
    schema: pa.Schema,
    expected_spec: tuple[tuple[str, str], ...],
    label: str,
) -> None:
    """Verify exact column names, order, and Arrow logical types."""
    actual_names = tuple(schema.names)
    expected_names = tuple(name for name, _ in expected_spec)
    if actual_names != expected_names:
        raise H5TrainingValidationError(
            f"{label}: column mismatch. Expected {expected_names}, got {actual_names}."
        )
    for col_name, logical in expected_spec:
        pa_type = schema.field(col_name).type
        if not _is_logical_type(pa_type, logical):
            raise H5TrainingValidationError(
                f"{label}: column {col_name!r} has Arrow type {pa_type}, expected {logical}."
            )


def _reject_forbidden_path(path: Path, label: str) -> None:
    lowered_parts = {part.lower() for part in path.parts}
    forbidden = {"test", "boundary_quarantine", "quarantine"}
    bad = sorted(lowered_parts & forbidden)
    if bad:
        raise H5TrainingValidationError(
            f"{label}: refusing forbidden path segment(s) {bad} in {path}."
        )


def assert_not_production_artifact_path(output_dir: Path) -> None:
    """Prevent synthetic fixture runs from publishing into production artifacts."""
    resolved = Path(output_dir).resolve()
    try:
        resolved.relative_to(PRODUCTION_ARTIFACTS_ROOT)
    except ValueError:
        return
    raise H5TrainingValidationError(
        f"Refusing to write synthetic fixture output inside production artifacts directory: "
        f"{resolved} (protected root: {PRODUCTION_ARTIFACTS_ROOT})."
    )


def _validate_manifest_file_entry(entry: Any, idx: int, label: str) -> dict[str, Any]:
    if not isinstance(entry, dict):
        raise H5TrainingValidationError(f"{label}: files[{idx}] must be a JSON object.")
    relpath = entry.get("path")
    if not isinstance(relpath, str) or not relpath.strip():
        raise H5TrainingValidationError(f"{label}: files[{idx}] missing valid 'path'.")
    norm = relpath.replace("\\", "/")
    if norm.startswith("/") or ".." in norm.split("/"):
        raise H5TrainingValidationError(f"{label}: unsafe relative path {relpath!r}.")
    digest = entry.get("sha256")
    if not _is_valid_sha256(digest):
        raise H5TrainingValidationError(
            f"{label}: files[{idx}] ({relpath}) has invalid sha256={digest!r}."
        )
    size_bytes = entry.get("bytes")
    if isinstance(size_bytes, bool) or not isinstance(size_bytes, int) or size_bytes < 0:
        raise H5TrainingValidationError(
            f"{label}: files[{idx}] ({relpath}) has invalid bytes={size_bytes!r}."
        )
    rows = entry.get("rows")
    if rows is not None and (isinstance(rows, bool) or not isinstance(rows, int) or rows < 0):
        raise H5TrainingValidationError(
            f"{label}: files[{idx}] ({relpath}) has invalid rows={rows!r}."
        )
    return {
        "path": norm,
        "bytes": int(size_bytes),
        "sha256": digest.lower(),
        "rows": int(rows) if rows is not None else None,
    }


def validate_h4_reference(
    h4_dir: str | Path,
    *,
    expected_manifest_sha256: str | None = EXPECTED_H4_MANIFEST_SHA256,
    fixture_mode: bool = False,
) -> H4ValidationSummary:
    """Verify frozen H4 manifest and L1-L5 Parquet files byte-for-byte."""
    h4_path = Path(h4_dir).resolve()
    _reject_forbidden_path(h4_path, "h4_dir")
    if not h4_path.is_dir():
        raise H5TrainingValidationError(f"H4 directory does not exist: {h4_path}")

    manifest_path = h4_path / "manifest.json"
    if not manifest_path.is_file():
        raise H5TrainingValidationError(f"Missing H4 manifest.json at {manifest_path}")

    actual_manifest_sha = sha256_file(manifest_path)
    if not fixture_mode and expected_manifest_sha256 is not None:
        if actual_manifest_sha != expected_manifest_sha256.lower():
            raise H5TrainingValidationError(
                f"H4 manifest SHA-256 mismatch at {manifest_path}: "
                f"expected {expected_manifest_sha256.lower()}, got {actual_manifest_sha}."
            )

    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise H5TrainingValidationError(f"Failed to parse H4 manifest {manifest_path}: {exc}") from exc

    if not isinstance(payload, dict):
        raise H5TrainingValidationError(f"H4 manifest {manifest_path} must be a JSON object.")

    if payload.get("contract_version") != EXPECTED_H4_CONTRACT_VERSION:
        raise H5TrainingValidationError(
            f"H4 manifest contract_version={payload.get('contract_version')!r}, "
            f"expected {EXPECTED_H4_CONTRACT_VERSION!r}."
        )
    if payload.get("release") != RELEASE_NAME:
        raise H5TrainingValidationError(
            f"H4 manifest release={payload.get('release')!r}, expected {RELEASE_NAME!r}."
        )
    if payload.get("delay_edges") != list(DELAY_EDGES):
        raise H5TrainingValidationError(
            f"H4 manifest delay_edges={payload.get('delay_edges')!r}, expected {list(DELAY_EDGES)!r}."
        )
    if payload.get("duration_edges") != list(DURATION_EDGES):
        raise H5TrainingValidationError(
            f"H4 manifest duration_edges={payload.get('duration_edges')!r}, expected {list(DURATION_EDGES)!r}."
        )

    files_section = payload.get("files")
    if not isinstance(files_section, dict):
        raise H5TrainingValidationError("H4 manifest missing 'files' mapping.")

    table_paths: dict[str, Path] = {}
    table_sha256s: dict[str, str] = {}
    table_rows: dict[str, int] = {}
    table_bytes: dict[str, int] = {}

    for level in LEVELS_ORDER:
        entry = files_section.get(level)
        if not isinstance(entry, dict):
            raise H5TrainingValidationError(f"H4 manifest missing entry for level {level!r}.")
        rel = entry.get("path")
        expected_sha = entry.get("sha256")
        expected_rows = entry.get("rows")
        if rel != f"{level}.parquet":
            raise H5TrainingValidationError(
                f"H4 manifest files[{level!r}].path={rel!r}, expected {f'{level}.parquet'!r}."
            )
        if not _is_valid_sha256(expected_sha):
            raise H5TrainingValidationError(
                f"H4 manifest files[{level!r}].sha256 is invalid: {expected_sha!r}."
            )
        if isinstance(expected_rows, bool) or not isinstance(expected_rows, int) or expected_rows < 0:
            raise H5TrainingValidationError(
                f"H4 manifest files[{level!r}].rows is invalid: {expected_rows!r}."
            )

        t_path = h4_path / rel
        if not t_path.is_file():
            raise H5TrainingValidationError(f"Missing frozen H4 table: {t_path}")

        actual_sha = sha256_file(t_path)
        if actual_sha != expected_sha.lower():
            raise H5TrainingValidationError(
                f"Frozen H4 table {t_path} SHA-256 mismatch: "
                f"manifest={expected_sha.lower()}, actual={actual_sha}."
            )

        schema = pq.read_schema(t_path)
        validate_parquet_schema(schema, expected_h4_table_spec(level), f"H4/{level}")
        pf = pq.ParquetFile(t_path)
        actual_rows = int(pf.metadata.num_rows)
        if actual_rows != expected_rows:
            raise H5TrainingValidationError(
                f"Frozen H4 table {t_path} row count mismatch: "
                f"manifest={expected_rows}, actual={actual_rows}."
            )

        table_paths[level] = t_path
        table_sha256s[level] = actual_sha
        table_rows[level] = actual_rows
        table_bytes[level] = int(t_path.stat().st_size)

    return H4ValidationSummary(
        h4_dir=h4_path,
        manifest_path=manifest_path,
        manifest_sha256=actual_manifest_sha,
        manifest=payload,
        table_paths=table_paths,
        table_sha256s=table_sha256s,
        table_rows=table_rows,
        table_bytes=table_bytes,
    )


def _check_non_null_int64(arr: pa.ChunkedArray, col_name: str, ctx: str) -> np.ndarray:
    if arr.null_count > 0:
        raise H5TrainingValidationError(f"{ctx}: column {col_name!r} has {arr.null_count} nulls.")
    return arr.to_numpy(zero_copy_only=False).astype(np.int64, copy=False)


def _check_finite_float64(arr: pa.ChunkedArray, col_name: str, ctx: str) -> np.ndarray:
    if arr.null_count > 0:
        raise H5TrainingValidationError(f"{ctx}: column {col_name!r} has {arr.null_count} nulls.")
    vals = arr.to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
    if not np.all(np.isfinite(vals)):
        bad = int(np.count_nonzero(~np.isfinite(vals)))
        raise H5TrainingValidationError(
            f"{ctx}: column {col_name!r} has {bad} non-finite values."
        )
    return vals


def _check_non_empty_strings(arr: pa.ChunkedArray, col_name: str, ctx: str) -> None:
    if arr.null_count > 0:
        raise H5TrainingValidationError(
            f"{ctx}: string column {col_name!r} has {arr.null_count} nulls."
        )
    if len(arr) == 0:
        return
    trimmed_len = pa.compute.utf8_length(pa.compute.utf8_trim_whitespace(arr))
    empty_mask = pa.compute.equal(trimmed_len, 0)
    empty_count = int(pa.compute.sum(empty_mask).as_py() or 0)
    if empty_count > 0:
        raise H5TrainingValidationError(
            f"{ctx}: string column {col_name!r} has {empty_count} blank/whitespace-only value(s)."
        )


def _check_nullable_int8_domain(
    arr: pa.ChunkedArray,
    allowed: tuple[int, ...],
    col_name: str,
    ctx: str,
) -> tuple[int, dict[int, int]]:
    null_count = int(arr.null_count)
    non_null = arr.drop_null()
    counts = {v: 0 for v in allowed}
    if len(non_null) == 0:
        return null_count, counts
    vals = non_null.to_numpy(zero_copy_only=False).astype(np.int8, copy=False)
    uniq, cnts = np.unique(vals, return_counts=True)
    allowed_set = set(allowed)
    invalid = [int(u) for u in uniq if int(u) not in allowed_set]
    if invalid:
        raise H5TrainingValidationError(
            f"{ctx}: column {col_name!r} contains disallowed value(s) {invalid}; allowed={list(allowed)}."
        )
    for u, c in zip(uniq, cnts):
        counts[int(u)] = int(c)
    return null_count, counts


def validate_inputs_stage(
    inputs_dir: str | Path,
    h4_summary: H4ValidationSummary,
    *,
    fixture_mode: bool = False,
) -> InputsValidationSummary:
    """Validate the input-preparation stage manifest and all train feature/label partitions.

    Only reads the input-preparation stage's manifest.json and train/{features,labels}/*.parquet.
    Never touches validation, test, or boundary_quarantine directories.
    """
    inputs_path = Path(inputs_dir).resolve()
    _reject_forbidden_path(inputs_path, "inputs_dir")
    if not inputs_path.is_dir():
        raise H5TrainingValidationError(f"Agent 1 inputs directory does not exist: {inputs_path}")

    manifest_path = inputs_path / "manifest.json"
    if not manifest_path.is_file():
        raise H5TrainingValidationError(f"Missing Agent 1 manifest.json at {manifest_path}")

    manifest_sha256 = sha256_file(manifest_path)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise H5TrainingValidationError(
            f"Failed to parse Agent 1 manifest {manifest_path}: {exc}"
        ) from exc

    if not isinstance(manifest, dict):
        raise H5TrainingValidationError(f"Agent 1 manifest {manifest_path} must be a JSON object.")

    if manifest.get("status") != "complete":
        raise H5TrainingValidationError(
            f"Agent 1 manifest status={manifest.get('status')!r}, expected 'complete'."
        )
    if manifest.get("contract") != CONTRACT_VERSION:
        raise H5TrainingValidationError(
            f"Agent 1 manifest contract={manifest.get('contract')!r}, expected {CONTRACT_VERSION!r}."
        )
    if manifest.get("release") != RELEASE_NAME:
        raise H5TrainingValidationError(
            f"Agent 1 manifest release={manifest.get('release')!r}, expected {RELEASE_NAME!r}."
        )
    if not fixture_mode and manifest.get("run_id") != RUN_ID:
        raise H5TrainingValidationError(
            f"Agent 1 manifest run_id={manifest.get('run_id')!r}, expected {RUN_ID!r}."
        )
    if manifest.get("stage") != UPSTREAM_INPUTS_STAGE:
        raise H5TrainingValidationError(
            f"Agent 1 manifest stage={manifest.get('stage')!r}, expected {UPSTREAM_INPUTS_STAGE!r}."
        )

    data_id = manifest.get("data_id")
    if not isinstance(data_id, str) or not data_id.strip():
        raise H5TrainingValidationError("Agent 1 manifest missing non-empty 'data_id'.")
    if not fixture_mode and data_id.lower() != EXPECTED_DATA_ID:
        raise H5TrainingValidationError(
            f"Agent 1 manifest data_id={data_id!r} != expected {EXPECTED_DATA_ID!r}."
        )

    manifest_h4_sha = manifest.get("h4_manifest_sha256")
    if not _is_valid_sha256(manifest_h4_sha):
        raise H5TrainingValidationError(
            f"Agent 1 manifest has missing/invalid h4_manifest_sha256={manifest_h4_sha!r}."
        )
    if manifest_h4_sha.lower() != h4_summary.manifest_sha256:
        raise H5TrainingValidationError(
            f"Ancestry mismatch: Agent 1 manifest h4_manifest_sha256={manifest_h4_sha.lower()} "
            f"!= verified H4 manifest SHA-256={h4_summary.manifest_sha256}."
        )

    raw_files = manifest.get("files")
    if not isinstance(raw_files, list) or not raw_files:
        raise H5TrainingValidationError("Agent 1 manifest missing non-empty 'files' array.")

    manifest_train_features: dict[str, dict[str, Any]] = {}
    manifest_train_labels: dict[str, dict[str, Any]] = {}
    for idx, raw_entry in enumerate(raw_files):
        entry = _validate_manifest_file_entry(raw_entry, idx, "Agent 1 manifest")
        rel = entry["path"]
        if rel.startswith("train/features/") and rel.endswith(".parquet"):
            if rel in manifest_train_features:
                raise H5TrainingValidationError(f"Duplicate manifest entry for {rel!r}.")
            manifest_train_features[rel] = entry
        elif rel.startswith("train/labels/") and rel.endswith(".parquet"):
            if rel in manifest_train_labels:
                raise H5TrainingValidationError(f"Duplicate manifest entry for {rel!r}.")
            manifest_train_labels[rel] = entry

    if not manifest_train_features:
        raise H5TrainingValidationError(
            "Agent 1 manifest lists no train/features/*.parquet files."
        )
    if not manifest_train_labels:
        raise H5TrainingValidationError(
            "Agent 1 manifest lists no train/labels/*.parquet files."
        )

    # Check exact bidirectional inventory on disk inside train/features and train/labels only.
    feat_dir = inputs_path / "train" / "features"
    lbl_dir = inputs_path / "train" / "labels"
    if not feat_dir.is_dir():
        raise H5TrainingValidationError(f"Missing directory: {feat_dir}")
    if not lbl_dir.is_dir():
        raise H5TrainingValidationError(f"Missing directory: {lbl_dir}")

    disk_features = {
        f"train/features/{p.name}": p for p in sorted(feat_dir.glob("*.parquet"))
    }
    disk_labels = {
        f"train/labels/{p.name}": p for p in sorted(lbl_dir.glob("*.parquet"))
    }

    if set(disk_features) != set(manifest_train_features):
        raise H5TrainingValidationError(
            "train/features inventory mismatch between Agent 1 manifest and disk: "
            f"missing_on_disk={sorted(set(manifest_train_features) - set(disk_features))}, "
            f"extra_on_disk={sorted(set(disk_features) - set(manifest_train_features))}."
        )
    if set(disk_labels) != set(manifest_train_labels):
        raise H5TrainingValidationError(
            "train/labels inventory mismatch between Agent 1 manifest and disk: "
            f"missing_on_disk={sorted(set(manifest_train_labels) - set(disk_labels))}, "
            f"extra_on_disk={sorted(set(disk_labels) - set(manifest_train_labels))}."
        )

    if not fixture_mode:
        if len(disk_features) != EXPECTED_TRAIN_PARTITIONS:
            raise H5TrainingValidationError(
                f"Expected {EXPECTED_TRAIN_PARTITIONS} train feature partitions, found {len(disk_features)}."
            )
        if len(disk_labels) != EXPECTED_TRAIN_PARTITIONS:
            raise H5TrainingValidationError(
                f"Expected {EXPECTED_TRAIN_PARTITIONS} train label partitions, found {len(disk_labels)}."
            )

    feature_partitions: list[PartitionInfo] = []
    label_partitions: list[PartitionInfo] = []

    feature_id_chunks: list[np.ndarray] = []
    label_id_chunks: list[np.ndarray] = []
    distinct_journeys_set: set[str] = set()
    distinct_dates_set: set[Any] = set()

    total_feature_rows = 0
    total_label_rows = 0
    fog_a_nulls = 0
    fog_a_counts: dict[int, int] = {0: 0, 1: 0}
    fog_b_nulls = 0
    fog_b_counts: dict[int, int] = {0: 0, 1: 0, 2: 0}
    coverage_nulls = 0
    coverage_zero = 0
    coverage_partial = 0
    coverage_full = 0
    fog_b_partial_coverage_rows = 0
    fog_b_full_coverage_rows = 0
    label_min = float("inf")
    label_max = float("-inf")
    delay_min = float("inf")
    delay_max = float("-inf")

    for rel in sorted(disk_features):
        p = disk_features[rel]
        entry = manifest_train_features[rel]
        actual_bytes = int(p.stat().st_size)
        if actual_bytes != entry["bytes"]:
            raise H5TrainingValidationError(
                f"{rel}: byte size mismatch (manifest={entry['bytes']}, actual={actual_bytes})."
            )
        actual_sha = sha256_file(p)
        if actual_sha != entry["sha256"]:
            raise H5TrainingValidationError(
                f"{rel}: SHA-256 mismatch (manifest={entry['sha256']}, actual={actual_sha})."
            )

        schema = pq.read_schema(p)
        validate_parquet_schema(schema, TRAIN_FEATURE_SPEC, rel)

        tbl = pq.read_table(p)
        n_rows = int(tbl.num_rows)
        if n_rows == 0:
            raise H5TrainingValidationError(f"{rel}: empty feature partition is not allowed.")
        if entry["rows"] is not None and n_rows != entry["rows"]:
            raise H5TrainingValidationError(
                f"{rel}: row count mismatch (manifest={entry['rows']}, actual={n_rows})."
            )

        s_ids = _check_non_null_int64(tbl["sample_id"], "sample_id", rel)
        s_ids_sorted = np.sort(s_ids, kind="mergesort")
        if s_ids_sorted.size > 1 and np.any(s_ids_sorted[1:] == s_ids_sorted[:-1]):
            raise H5TrainingValidationError(f"{rel}: duplicate sample_id values inside partition.")
        feature_id_chunks.append(s_ids_sorted)

        # Required non-empty string columns.
        for str_col in ("journey_id", *CATEGORICAL_KEY_FIELDS):
            _check_non_empty_strings(tbl[str_col], str_col, rel)

        # Distinct journey_id strings.
        j_unique = pa.compute.unique(tbl["journey_id"]).to_pylist()
        distinct_journeys_set.update(j_unique)

        # journey_date and prediction_timestamp_ist must be non-null.
        if tbl["journey_date"].null_count > 0:
            raise H5TrainingValidationError(
                f"{rel}: journey_date contains {tbl['journey_date'].null_count} nulls."
            )
        if tbl["prediction_timestamp_ist"].null_count > 0:
            raise H5TrainingValidationError(
                f"{rel}: prediction_timestamp_ist contains {tbl['prediction_timestamp_ist'].null_count} nulls."
            )
        distinct_dates_set.update(pa.compute.unique(tbl["journey_date"]).to_pylist())

        # Delays, durations, and H4 bucket checks.
        d_vals = _check_finite_float64(tbl["current_delay_min"], "current_delay_min", rel)
        dur_vals = _check_finite_float64(
            tbl["scheduled_segment_duration_min"], "scheduled_segment_duration_min", rel
        )
        if np.any(dur_vals < 0.0):
            bad = int(np.count_nonzero(dur_vals < 0.0))
            raise H5TrainingValidationError(
                f"{rel}: scheduled_segment_duration_min has {bad} negative values."
            )
        delay_min = min(delay_min, float(np.min(d_vals)))
        delay_max = max(delay_max, float(np.max(d_vals)))

        if tbl["delay_bucket"].null_count > 0:
            raise H5TrainingValidationError(f"{rel}: delay_bucket contains nulls.")
        if tbl["duration_bucket"].null_count > 0:
            raise H5TrainingValidationError(f"{rel}: duration_bucket contains nulls.")

        delay_b = tbl["delay_bucket"].to_numpy(zero_copy_only=False).astype(np.int8, copy=False)
        dur_b = tbl["duration_bucket"].to_numpy(zero_copy_only=False).astype(np.int8, copy=False)

        if not set(int(x) for x in np.unique(delay_b)).issubset(ALLOWED_DELAY_BUCKETS):
            raise H5TrainingValidationError(
                f"{rel}: delay_bucket contains out-of-range values; allowed={ALLOWED_DELAY_BUCKETS}."
            )
        if not set(int(x) for x in np.unique(dur_b)).issubset(ALLOWED_DURATION_BUCKETS):
            raise H5TrainingValidationError(
                f"{rel}: duration_bucket contains out-of-range values; allowed={ALLOWED_DURATION_BUCKETS}."
            )

        expected_delay_b = bucket_array(d_vals, DELAY_EDGES)
        if not np.array_equal(delay_b, expected_delay_b):
            bad_idx = int(np.flatnonzero(delay_b != expected_delay_b)[0])
            raise H5TrainingValidationError(
                f"{rel}: delay_bucket inconsistent with DELAY_EDGES={list(DELAY_EDGES)} "
                f"at sample_id={int(s_ids[bad_idx])} (d={d_vals[bad_idx]}, "
                f"actual={int(delay_b[bad_idx])}, expected={int(expected_delay_b[bad_idx])})."
            )
        expected_dur_b = bucket_array(dur_vals, DURATION_EDGES)
        if not np.array_equal(dur_b, expected_dur_b):
            bad_idx = int(np.flatnonzero(dur_b != expected_dur_b)[0])
            raise H5TrainingValidationError(
                f"{rel}: duration_bucket inconsistent with DURATION_EDGES={list(DURATION_EDGES)} "
                f"at sample_id={int(s_ids[bad_idx])} (dur={dur_vals[bad_idx]}, "
                f"actual={int(dur_b[bad_idx])}, expected={int(expected_dur_b[bad_idx])})."
            )

        # Weather category domain checks (nulls allowed and preserved).
        n_null_a, cnt_a = _check_nullable_int8_domain(
            tbl["fog_a"], tuple(CONFIGS["H5-A"]["allowed_values"]), "fog_a", rel
        )
        fog_a_nulls += n_null_a
        for k, v in cnt_a.items():
            fog_a_counts[k] += v

        n_null_b, cnt_b = _check_nullable_int8_domain(
            tbl["fog_b"], tuple(CONFIGS["H5-B"]["allowed_values"]), "fog_b", rel
        )
        fog_b_nulls += n_null_b
        for k, v in cnt_b.items():
            fog_b_counts[k] += v

        # Route weather coverage validity and H5-B eligibility consistency.
        cov_col = tbl["route_weather_coverage"]
        cov_null_mask = pa.compute.is_null(cov_col).to_numpy(zero_copy_only=False).astype(bool)
        cov_non_null = cov_col.drop_null()
        if len(cov_non_null) > 0:
            cov_nn_vals = cov_non_null.to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
            if not np.all(np.isfinite(cov_nn_vals)):
                raise H5TrainingValidationError(
                    f"{rel}: route_weather_coverage contains non-finite values."
                )
            if np.any((cov_nn_vals < 0.0) | (cov_nn_vals > 1.0 + 1e-12)):
                raise H5TrainingValidationError(
                    f"{rel}: route_weather_coverage outside [0, 1] "
                    f"(min={float(np.min(cov_nn_vals))}, max={float(np.max(cov_nn_vals))})."
                )

        cov_vals = np.where(
            cov_null_mask,
            np.nan,
            cov_col.to_numpy(zero_copy_only=False).astype(np.float64, copy=False),
        )
        fog_b_not_null_mask = (
            pa.compute.is_valid(tbl["fog_b"]).to_numpy(zero_copy_only=False).astype(bool)
        )
        # H5-B requires positive valid route_weather_coverage.
        invalid_fog_b = fog_b_not_null_mask & (cov_null_mask | ~(cov_vals > 0.0))
        if np.any(invalid_fog_b):
            bad_count = int(np.count_nonzero(invalid_fog_b))
            raise H5TrainingValidationError(
                f"{rel}: {bad_count} row(s) have non-null fog_b without positive valid route_weather_coverage."
            )

        coverage_nulls += int(np.count_nonzero(cov_null_mask))
        valid_cov = ~cov_null_mask
        coverage_zero += int(np.count_nonzero(valid_cov & (cov_vals == 0.0)))
        partial_mask = valid_cov & (cov_vals > 0.0) & (cov_vals < 1.0)
        full_mask = valid_cov & (cov_vals >= 1.0)
        coverage_partial += int(np.count_nonzero(partial_mask))
        coverage_full += int(np.count_nonzero(full_mask))
        fog_b_partial_coverage_rows += int(np.count_nonzero(fog_b_not_null_mask & partial_mask))
        fog_b_full_coverage_rows += int(np.count_nonzero(fog_b_not_null_mask & full_mask))

        total_feature_rows += n_rows
        feature_partitions.append(
            PartitionInfo(
                relpath=rel,
                path=p,
                rows=n_rows,
                bytes=actual_bytes,
                sha256=actual_sha,
            )
        )

    for rel in sorted(disk_labels):
        p = disk_labels[rel]
        entry = manifest_train_labels[rel]
        actual_bytes = int(p.stat().st_size)
        if actual_bytes != entry["bytes"]:
            raise H5TrainingValidationError(
                f"{rel}: byte size mismatch (manifest={entry['bytes']}, actual={actual_bytes})."
            )
        actual_sha = sha256_file(p)
        if actual_sha != entry["sha256"]:
            raise H5TrainingValidationError(
                f"{rel}: SHA-256 mismatch (manifest={entry['sha256']}, actual={actual_sha})."
            )

        schema = pq.read_schema(p)
        validate_parquet_schema(schema, TRAIN_LABEL_SPEC, rel)

        tbl = pq.read_table(p)
        n_rows = int(tbl.num_rows)
        if n_rows == 0:
            raise H5TrainingValidationError(f"{rel}: empty label partition is not allowed.")
        if entry["rows"] is not None and n_rows != entry["rows"]:
            raise H5TrainingValidationError(
                f"{rel}: row count mismatch (manifest={entry['rows']}, actual={n_rows})."
            )

        s_ids = _check_non_null_int64(tbl["sample_id"], "sample_id", rel)
        s_ids_sorted = np.sort(s_ids, kind="mergesort")
        if s_ids_sorted.size > 1 and np.any(s_ids_sorted[1:] == s_ids_sorted[:-1]):
            raise H5TrainingValidationError(f"{rel}: duplicate sample_id values inside label partition.")
        label_id_chunks.append(s_ids_sorted)

        r_vals = _check_finite_float64(
            tbl["target_delay_change_min"], "target_delay_change_min", rel
        )
        label_min = min(label_min, float(np.min(r_vals)))
        label_max = max(label_max, float(np.max(r_vals)))

        total_label_rows += n_rows
        label_partitions.append(
            PartitionInfo(
                relpath=rel,
                path=p,
                rows=n_rows,
                bytes=actual_bytes,
                sha256=actual_sha,
            )
        )

    # Cross-partition sample_id uniqueness and exact bijection between features and labels.
    all_feature_ids = np.concatenate(feature_id_chunks)
    all_feature_ids.sort(kind="mergesort")
    if all_feature_ids.size > 1 and np.any(all_feature_ids[1:] == all_feature_ids[:-1]):
        dup_pos = int(np.flatnonzero(all_feature_ids[1:] == all_feature_ids[:-1])[0])
        raise H5TrainingValidationError(
            f"Duplicate sample_id across train feature partitions: sample_id={int(all_feature_ids[dup_pos])}."
        )

    all_label_ids = np.concatenate(label_id_chunks)
    all_label_ids.sort(kind="mergesort")
    if all_label_ids.size > 1 and np.any(all_label_ids[1:] == all_label_ids[:-1]):
        dup_pos = int(np.flatnonzero(all_label_ids[1:] == all_label_ids[:-1])[0])
        raise H5TrainingValidationError(
            f"Duplicate sample_id across train label partitions: sample_id={int(all_label_ids[dup_pos])}."
        )

    if total_feature_rows != total_label_rows or not np.array_equal(all_feature_ids, all_label_ids):
        only_f = np.setdiff1d(all_feature_ids, all_label_ids, assume_unique=True)
        only_l = np.setdiff1d(all_label_ids, all_feature_ids, assume_unique=True)
        raise H5TrainingValidationError(
            f"Train features and labels do not form an exact sample_id bijection: "
            f"feature_rows={total_feature_rows}, label_rows={total_label_rows}, "
            f"features_only={only_f.size}, labels_only={only_l.size}."
        )

    distinct_journeys = len(distinct_journeys_set)
    sorted_dates = sorted(distinct_dates_set)
    distinct_dates = len(sorted_dates)
    min_date_str = str(sorted_dates[0]) if sorted_dates else ""
    max_date_str = str(sorted_dates[-1]) if sorted_dates else ""

    if not fixture_mode:
        if total_feature_rows != EXPECTED_TRAIN_ROWS:
            raise H5TrainingValidationError(
                f"Production V2.2 train row count mismatch: got {total_feature_rows}, "
                f"expected {EXPECTED_TRAIN_ROWS}."
            )
        if distinct_journeys != EXPECTED_TRAIN_JOURNEYS:
            raise H5TrainingValidationError(
                f"Production V2.2 distinct journey count mismatch: got {distinct_journeys}, "
                f"expected {EXPECTED_TRAIN_JOURNEYS}."
            )

    audit: dict[str, Any] = {
        "train_feature_partitions": len(feature_partitions),
        "train_label_partitions": len(label_partitions),
        "total_rows": total_feature_rows,
        "distinct_journeys": distinct_journeys,
        "distinct_dates": distinct_dates,
        "min_journey_date": min_date_str,
        "max_journey_date": max_date_str,
        "current_delay_min_range": [delay_min, delay_max],
        "target_delay_change_min_range": [label_min, label_max],
        "fog_a": {
            "eligible_rows": total_feature_rows - fog_a_nulls,
            "null_rows": fog_a_nulls,
            "null_fraction": fog_a_nulls / total_feature_rows,
            "category_counts": {str(k): v for k, v in sorted(fog_a_counts.items())},
        },
        "fog_b": {
            "eligible_rows": total_feature_rows - fog_b_nulls,
            "null_rows": fog_b_nulls,
            "null_fraction": fog_b_nulls / total_feature_rows,
            "category_counts": {str(k): v for k, v in sorted(fog_b_counts.items())},
            "partial_coverage_eligible_rows": fog_b_partial_coverage_rows,
            "full_coverage_eligible_rows": fog_b_full_coverage_rows,
        },
        "route_weather_coverage": {
            "null_rows": coverage_nulls,
            "zero_rows": coverage_zero,
            "partial_rows": coverage_partial,
            "full_rows": coverage_full,
        },
    }

    return InputsValidationSummary(
        inputs_dir=inputs_path,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha256,
        manifest=manifest,
        data_id=data_id,
        h4_manifest_sha256=manifest_h4_sha.lower(),
        feature_partitions=tuple(feature_partitions),
        label_partitions=tuple(label_partitions),
        total_rows=total_feature_rows,
        distinct_journeys=distinct_journeys,
        distinct_dates=distinct_dates,
        min_journey_date=min_date_str,
        max_journey_date=max_date_str,
        audit=audit,
    )


def validate_weather_table_file(
    path: Path,
    config_name: str,
    level: str,
    expected_eligible_rows: int | None = None,
) -> dict[str, Any]:
    """Read back a fitted weather lookup Parquet table and verify every H5-v1 invariant."""
    if not path.is_file():
        raise H5TrainingValidationError(f"Missing weather table {config_name}/{level}W: {path}")

    spec = expected_weather_table_spec(level)
    schema = pq.read_schema(path)
    validate_parquet_schema(schema, spec, f"{config_name}/{level}W")

    tbl = pq.read_table(path)
    n_groups = int(tbl.num_rows)

    keys = KEYS[level]
    full_keys = list(keys) + ["weather_bucket"]

    # Check non-null keys, non-null weather_bucket, allowed weather domain, and stats.
    for col in full_keys:
        if tbl[col].null_count > 0:
            raise H5TrainingValidationError(
                f"{config_name}/{level}W: key column {col!r} contains {tbl[col].null_count} nulls."
            )

    allowed_weather = set(CONFIGS[config_name]["allowed_values"])
    wb = tbl["weather_bucket"].to_numpy(zero_copy_only=False).astype(np.int8, copy=False)
    if n_groups > 0:
        bad_wb = [int(v) for v in np.unique(wb) if int(v) not in allowed_weather]
        if bad_wb:
            raise H5TrainingValidationError(
                f"{config_name}/{level}W: disallowed weather_bucket values {bad_wb}."
            )

    for stat_col in ("sample_count", "journey_count", "date_count", "median_change"):
        if tbl[stat_col].null_count > 0:
            raise H5TrainingValidationError(
                f"{config_name}/{level}W: {stat_col!r} contains nulls."
            )

    sc = tbl["sample_count"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    jc = tbl["journey_count"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    dc = tbl["date_count"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    med = tbl["median_change"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)

    if n_groups > 0:
        if np.any(sc < 1) or np.any(jc < 1) or np.any(dc < 1):
            raise H5TrainingValidationError(
                f"{config_name}/{level}W: counts must all be >= 1."
            )
        if np.any(jc > sc):
            raise H5TrainingValidationError(
                f"{config_name}/{level}W: journey_count exceeds sample_count."
            )
        if np.any(dc > jc):
            raise H5TrainingValidationError(
                f"{config_name}/{level}W: date_count exceeds journey_count."
            )
        if not np.all(np.isfinite(med)):
            raise H5TrainingValidationError(
                f"{config_name}/{level}W: median_change contains non-finite values."
            )

        # Unique composite key check including weather_bucket.
        df_keys = tbl.select(full_keys).to_pandas()
        if df_keys.duplicated().any():
            raise H5TrainingValidationError(
                f"{config_name}/{level}W: duplicate key rows detected on {full_keys}."
            )

    sum_sample_count = int(np.sum(sc)) if n_groups > 0 else 0
    if expected_eligible_rows is not None and sum_sample_count != expected_eligible_rows:
        raise H5TrainingValidationError(
            f"{config_name}/{level}W: sum(sample_count)={sum_sample_count} != "
            f"expected eligible rows={expected_eligible_rows}."
        )

    return {
        "path": path,
        "rows": n_groups,
        "bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
        "sum_sample_count": sum_sample_count,
        "min_journey_count": int(np.min(jc)) if n_groups > 0 else 0,
        "max_journey_count": int(np.max(jc)) if n_groups > 0 else 0,
    }


def validate_published_artifacts_dir(
    output_dir: str | Path,
    *,
    fixture_mode: bool = False,
) -> dict[str, Any]:
    """Validate a published training artifacts stage directory end-to-end."""
    out_path = Path(output_dir).resolve()
    if not out_path.is_dir():
        raise H5TrainingValidationError(f"Artifacts directory does not exist: {out_path}")

    manifest_path = out_path / "manifest.json"
    if not manifest_path.is_file():
        raise H5TrainingValidationError(f"Missing manifest.json in {out_path}")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise H5TrainingValidationError(
            f"Failed to parse artifacts manifest {manifest_path}: {exc}"
        ) from exc

    if manifest.get("status") != "complete":
        raise H5TrainingValidationError(f"Artifacts manifest status={manifest.get('status')!r} != 'complete'.")
    if manifest.get("contract") != CONTRACT_VERSION:
        raise H5TrainingValidationError(f"Artifacts manifest contract={manifest.get('contract')!r} != {CONTRACT_VERSION!r}.")
    if manifest.get("release") != RELEASE_NAME:
        raise H5TrainingValidationError(f"Artifacts manifest release={manifest.get('release')!r} != {RELEASE_NAME!r}.")
    if not fixture_mode and manifest.get("run_id") != RUN_ID:
        raise H5TrainingValidationError(f"Artifacts manifest run_id={manifest.get('run_id')!r} != {RUN_ID!r}.")
    if manifest.get("stage") != STAGE_NAME:
        raise H5TrainingValidationError(f"Artifacts manifest stage={manifest.get('stage')!r} != {STAGE_NAME!r}.")

    raw_files = manifest.get("files")
    if not isinstance(raw_files, list) or not raw_files:
        raise H5TrainingValidationError("Artifacts manifest missing non-empty 'files' list.")

    expected_non_manifest = set(expected_artifact_relpaths()) - {"manifest.json"}
    listed: dict[str, dict[str, Any]] = {}
    for idx, raw_entry in enumerate(raw_files):
        entry = _validate_manifest_file_entry(raw_entry, idx, "Artifacts manifest")
        rel = entry["path"]
        if rel == "manifest.json":
            raise H5TrainingValidationError("Manifest must exclude its own digest from 'files'.")
        if rel in listed:
            raise H5TrainingValidationError(f"Duplicate file entry in artifacts manifest: {rel!r}.")
        listed[rel] = entry

    if set(listed) != expected_non_manifest:
        raise H5TrainingValidationError(
            f"Artifacts manifest files mismatch: missing={sorted(expected_non_manifest - set(listed))}, "
            f"extra={sorted(set(listed) - expected_non_manifest)}."
        )

    for cfg in CONFIG_NAMES:
        for level in LEVELS_ORDER:
            rel = weather_table_relpath(cfg, level)
            entry = listed[rel]
            fpath = out_path / rel
            checked = validate_weather_table_file(fpath, cfg, level)
            if checked["bytes"] != entry["bytes"]:
                raise H5TrainingValidationError(
                    f"Artifacts {rel}: bytes mismatch (manifest={entry['bytes']}, actual={checked['bytes']})."
                )
            if checked["sha256"] != entry["sha256"]:
                raise H5TrainingValidationError(
                    f"Artifacts {rel}: sha256 mismatch (manifest={entry['sha256']}, actual={checked['sha256']})."
                )
            if entry["rows"] is None or checked["rows"] != entry["rows"]:
                raise H5TrainingValidationError(
                    f"Artifacts {rel}: rows mismatch (manifest={entry['rows']}, actual={checked['rows']})."
                )

    for rel in ("support_summary.csv", "training_report.md"):
        entry = listed[rel]
        fpath = out_path / rel
        if not fpath.is_file():
            raise H5TrainingValidationError(f"Missing artifact file: {fpath}")
        actual_bytes = int(fpath.stat().st_size)
        actual_sha = sha256_file(fpath)
        if actual_bytes != entry["bytes"]:
            raise H5TrainingValidationError(
                f"Artifacts {rel}: bytes mismatch (manifest={entry['bytes']}, actual={actual_bytes})."
            )
        if actual_sha != entry["sha256"]:
            raise H5TrainingValidationError(
                f"Artifacts {rel}: sha256 mismatch (manifest={entry['sha256']}, actual={actual_sha})."
            )

    return manifest
