"""Input partition, manifest, and output artifact validation for Stage 3B training."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .contract import (
    CONTRACT_VERSION,
    DELAY_EDGES,
    DURATION_EDGES,
    EXPECTED_RUN_MODE,
    EXPECTED_TRAINING_JOURNEYS,
    EXPECTED_TRAINING_PARTITIONS,
    EXPECTED_TRAINING_ROWS,
    FEATURE_COLUMNS,
    FEATURE_SPEC,
    KEYS,
    LEVELS,
    PRODUCTION_ARTIFACTS_ROOT,
    RELEASE_NAME,
    RESIDUAL_ABS_TOL_MIN,
    TARGET_COLUMNS,
    TARGET_SPEC,
    TRAINING_SPLIT,
    bucket_array,
    expected_table_spec,
    sha256_file,
)

LOGGER = logging.getLogger(__name__)


class TrainingValidationError(ValueError):
    """Raised when training inputs, manifests, or fitted outputs violate 3B-v1."""


@dataclass(frozen=True)
class PartitionPair:
    """One matched (features, targets) Parquet partition pair under train/."""

    filename: str
    features_path: Path
    targets_path: Path
    rows: int
    features_sha256: str
    targets_sha256: str


@dataclass(frozen=True)
class InputValidationSummary:
    """Verified metadata collected while validating prepared training partitions."""

    data_root: Path
    train_dir: Path
    pairs: tuple[PartitionPair, ...]
    total_rows: int
    distinct_journeys: int
    manifest_path: Path | None
    manifest_verified: bool


def _is_logical_type(pa_type: pa.DataType, logical: str) -> bool:
    if logical == "int64":
        return pa.types.is_int64(pa_type)
    if logical == "int8":
        return pa.types.is_int8(pa_type)
    if logical == "float64":
        return pa.types.is_float64(pa_type)
    if logical == "string":
        return pa.types.is_string(pa_type) or pa.types.is_large_string(pa_type)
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
        raise TrainingValidationError(
            f"{label}: column mismatch. Expected {expected_names}, got {actual_names}."
        )
    for col_name, logical in expected_spec:
        pa_type = schema.field(col_name).type
        if not _is_logical_type(pa_type, logical):
            raise TrainingValidationError(
                f"{label}: column {col_name!r} has Arrow type {pa_type}, expected {logical}."
            )


def _reject_non_train_root(data_root: Path) -> None:
    """Refuse paths that point directly at validation, test, or quarantine splits."""
    lowered_parts = {part.lower() for part in data_root.parts}
    forbidden_leaf = {"validation", "val", "test", "boundary_quarantine", "quarantine"}
    if data_root.name.lower() in forbidden_leaf:
        raise TrainingValidationError(
            f"Refusing non-train split path {data_root}. Pass the data_root containing 'train/'."
        )
    if (data_root / "features").is_dir() and (data_root / "targets").is_dir() and not (
        data_root / TRAINING_SPLIT
    ).is_dir():
        raise TrainingValidationError(
            f"Received split directory {data_root} instead of data_root containing '{TRAINING_SPLIT}/'."
        )
    if "boundary_quarantine" in lowered_parts:
        raise TrainingValidationError(
            f"Refusing quarantine path {data_root}."
        )


def discover_train_partition_pairs(data_root: Path) -> tuple[Path, list[tuple[str, Path, Path]]]:
    """Locate and pair Parquet files under data_root/train/{features,targets} only."""
    data_root = Path(data_root)
    _reject_non_train_root(data_root)

    train_dir = data_root / TRAINING_SPLIT
    features_dir = train_dir / "features"
    targets_dir = train_dir / "targets"

    if not train_dir.is_dir():
        raise TrainingValidationError(
            f"Missing training directory: {train_dir}. Expected prepared partitions under "
            f"data_root/train/features and data_root/train/targets."
        )
    if not features_dir.is_dir():
        raise TrainingValidationError(f"Missing features directory: {features_dir}")
    if not targets_dir.is_dir():
        raise TrainingValidationError(f"Missing targets directory: {targets_dir}")

    feature_files = {p.name: p for p in sorted(features_dir.glob("*.parquet"))}
    target_files = {p.name: p for p in sorted(targets_dir.glob("*.parquet"))}

    if not feature_files:
        raise TrainingValidationError(f"No Parquet feature files found in {features_dir}")
    if not target_files:
        raise TrainingValidationError(f"No Parquet target files found in {targets_dir}")

    only_in_features = sorted(set(feature_files) - set(target_files))
    only_in_targets = sorted(set(target_files) - set(feature_files))
    if only_in_features or only_in_targets:
        raise TrainingValidationError(
            "Mismatched feature/target partition filenames under train/: "
            f"only_in_features={only_in_features}, only_in_targets={only_in_targets}."
        )

    pairs = [(name, feature_files[name], target_files[name]) for name in sorted(feature_files)]
    return train_dir, pairs


def canonical_release_manifest_path(data_root: Path) -> Path:
    """Return the canonical dataset manifest path for the standard layout."""
    return Path(data_root).resolve().parent / "reports" / "dataset_manifest.json"


def _is_valid_sha256(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    try:
        int(value, 16)
    except ValueError:
        return False
    return True


def _require_exact_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TrainingValidationError(f"{label} must be an integer, got {value!r}.")
    return int(value)


def _validate_edge_list(actual: Any, expected: tuple[int, ...], label: str) -> None:
    if not isinstance(actual, list) or len(actual) != len(expected):
        raise TrainingValidationError(
            f"{label}: expected {list(expected)}, got {actual!r}."
        )
    parsed: list[float] = []
    for item in actual:
        if isinstance(item, bool) or not isinstance(item, (int, float)) or not np.isfinite(item):
            raise TrainingValidationError(
                f"{label}: invalid edge entry {item!r}; expected {list(expected)}."
            )
        parsed.append(float(item))
    if parsed != [float(x) for x in expected]:
        raise TrainingValidationError(
            f"{label}: expected {list(expected)}, got {actual!r}."
        )


def require_release_manifest(data_root: Path) -> tuple[Path, dict[str, Any]]:
    """Load and validate the canonical release manifest metadata.

    Requires `<data_root>/../reports/dataset_manifest.json` with contract_version=3B-v1,
    release=V2.2, run_mode=full_release, both bucket edge arrays under
    `bucket_config.buckets`, and a `splits.train` section with a non-empty `partitions` list.
    Never silently substitutes a weaker or alternative manifest.
    """
    manifest_path = canonical_release_manifest_path(data_root)
    if not manifest_path.is_file():
        raise TrainingValidationError(
            f"Missing required production release manifest: {manifest_path}. "
            "Production training requires the canonical reports/dataset_manifest.json."
        )

    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise TrainingValidationError(
            f"Failed to parse production release manifest {manifest_path}: {exc}"
        ) from exc

    if not isinstance(payload, dict):
        raise TrainingValidationError(
            f"Production release manifest {manifest_path} must be a JSON object."
        )

    if payload.get("contract_version") != CONTRACT_VERSION:
        raise TrainingValidationError(
            f"Manifest contract_version={payload.get('contract_version')!r}, "
            f"expected {CONTRACT_VERSION!r}."
        )
    if payload.get("release") != RELEASE_NAME:
        raise TrainingValidationError(
            f"Manifest release={payload.get('release')!r}, expected {RELEASE_NAME!r}."
        )
    if payload.get("run_mode") != EXPECTED_RUN_MODE:
        raise TrainingValidationError(
            f"Manifest run_mode={payload.get('run_mode')!r}, expected {EXPECTED_RUN_MODE!r}."
        )

    bucket_cfg = payload.get("bucket_config")
    if not isinstance(bucket_cfg, dict) or not isinstance(bucket_cfg.get("buckets"), dict):
        raise TrainingValidationError(
            "Manifest is missing required object 'bucket_config.buckets'."
        )
    buckets = bucket_cfg["buckets"]
    delay_cfg = buckets.get("delay_bucket")
    dur_cfg = buckets.get("duration_bucket")
    if not isinstance(delay_cfg, dict) or "edges" not in delay_cfg:
        raise TrainingValidationError(
            "Manifest is missing required 'bucket_config.buckets.delay_bucket.edges'."
        )
    if not isinstance(dur_cfg, dict) or "edges" not in dur_cfg:
        raise TrainingValidationError(
            "Manifest is missing required 'bucket_config.buckets.duration_bucket.edges'."
        )
    _validate_edge_list(
        delay_cfg["edges"],
        DELAY_EDGES,
        "Manifest bucket_config.buckets.delay_bucket.edges",
    )
    _validate_edge_list(
        dur_cfg["edges"],
        DURATION_EDGES,
        "Manifest bucket_config.buckets.duration_bucket.edges",
    )

    splits = payload.get("splits")
    if not isinstance(splits, dict) or TRAINING_SPLIT not in splits:
        raise TrainingValidationError(
            f"Manifest is missing required 'splits.{TRAINING_SPLIT}' section."
        )
    train_section = splits[TRAINING_SPLIT]
    if not isinstance(train_section, dict):
        raise TrainingValidationError(f"Manifest 'splits.{TRAINING_SPLIT}' must be an object.")

    partitions = train_section.get("partitions")
    if not isinstance(partitions, list) or not partitions:
        raise TrainingValidationError(
            f"Manifest 'splits.{TRAINING_SPLIT}.partitions' must be a non-empty list."
        )

    return manifest_path, payload


def verify_exact_inventory_and_hashes(
    train_section: dict[str, Any],
    pairs: tuple[PartitionPair, ...],
    total_rows: int,
    distinct_journeys: int,
) -> None:
    """Strictly verify bidirectional partition inventory, counts, and SHA-256 digests."""
    if "rows" not in train_section:
        raise TrainingValidationError("Manifest splits.train is missing required 'rows'.")
    manifest_rows = _require_exact_int(train_section["rows"], "Manifest splits.train.rows")
    if manifest_rows != total_rows:
        raise TrainingValidationError(
            f"Manifest splits.train.rows={manifest_rows} does not match actual training rows={total_rows}."
        )

    if "partition_count" in train_section:
        manifest_pcount = _require_exact_int(
            train_section["partition_count"], "Manifest splits.train.partition_count"
        )
        if manifest_pcount != len(pairs):
            raise TrainingValidationError(
                f"Manifest splits.train.partition_count={manifest_pcount} "
                f"does not match actual partition count={len(pairs)}."
            )

    if "distinct_journeys" in train_section:
        manifest_journeys = _require_exact_int(
            train_section["distinct_journeys"], "Manifest splits.train.distinct_journeys"
        )
        if manifest_journeys != distinct_journeys:
            raise TrainingValidationError(
                f"Manifest splits.train.distinct_journeys={manifest_journeys} "
                f"does not match actual distinct journeys={distinct_journeys}."
            )

    partitions = train_section.get("partitions")
    if not isinstance(partitions, list) or not partitions:
        raise TrainingValidationError("Manifest splits.train.partitions must be a non-empty list.")

    manifest_entries: dict[str, dict[str, Any]] = {}
    for idx, entry in enumerate(partitions):
        if not isinstance(entry, dict):
            raise TrainingValidationError(
                f"Manifest splits.train.partitions[{idx}] must be an object."
            )
        raw_name = entry.get("filename")
        if not isinstance(raw_name, str) or not raw_name.strip() or Path(raw_name).name != raw_name:
            raise TrainingValidationError(
                f"Manifest splits.train.partitions[{idx}] has invalid filename={raw_name!r}."
            )
        if raw_name in manifest_entries:
            raise TrainingValidationError(
                f"Duplicate partition inventory entry in manifest splits.train.partitions: {raw_name!r}."
            )
        if "rows" not in entry:
            raise TrainingValidationError(
                f"Manifest partition entry {raw_name!r} is missing required 'rows'."
            )
        _require_exact_int(entry["rows"], f"Manifest partition {raw_name!r} rows")

        for digest_key in ("features_sha256", "targets_sha256"):
            digest_val = entry.get(digest_key)
            if not _is_valid_sha256(digest_val):
                raise TrainingValidationError(
                    f"Manifest partition entry {raw_name!r} has missing or malformed {digest_key}={digest_val!r}."
                )

        if "features_relpath" in entry and entry["features_relpath"] != f"{TRAINING_SPLIT}/features/{raw_name}":
            raise TrainingValidationError(
                f"Manifest partition entry {raw_name!r} has unexpected features_relpath={entry['features_relpath']!r}."
            )
        if "targets_relpath" in entry and entry["targets_relpath"] != f"{TRAINING_SPLIT}/targets/{raw_name}":
            raise TrainingValidationError(
                f"Manifest partition entry {raw_name!r} has unexpected targets_relpath={entry['targets_relpath']!r}."
            )

        manifest_entries[raw_name] = entry

    pair_by_name = {p.filename: p for p in pairs}
    missing_on_disk = sorted(set(manifest_entries) - set(pair_by_name))
    extra_on_disk = sorted(set(pair_by_name) - set(manifest_entries))
    if missing_on_disk or extra_on_disk:
        raise TrainingValidationError(
            "Bidirectional partition inventory mismatch between manifest and train/ directories: "
            f"missing_on_disk={missing_on_disk}, extra_on_disk={extra_on_disk}."
        )

    partition_row_sum = 0
    for fname, pair in pair_by_name.items():
        entry = manifest_entries[fname]
        entry_rows = int(entry["rows"])
        partition_row_sum += entry_rows
        if entry_rows != pair.rows:
            raise TrainingValidationError(
                f"Manifest row count mismatch for {fname}: manifest={entry_rows}, actual={pair.rows}."
            )
        if str(entry["features_sha256"]).lower() != pair.features_sha256:
            raise TrainingValidationError(
                f"Manifest features_sha256 mismatch for {fname}: "
                f"manifest={entry['features_sha256']}, actual={pair.features_sha256}."
            )
        if str(entry["targets_sha256"]).lower() != pair.targets_sha256:
            raise TrainingValidationError(
                f"Manifest targets_sha256 mismatch for {fname}: "
                f"manifest={entry['targets_sha256']}, actual={pair.targets_sha256}."
            )

    if partition_row_sum != manifest_rows:
        raise TrainingValidationError(
            f"Manifest partition row sum ({partition_row_sum}) != splits.train.rows ({manifest_rows})."
        )


def _find_fixture_manifest(data_root: Path, train_dir: Path) -> Path | None:
    """Find an optional manifest only when running in explicit fixture_mode."""
    candidates = (
        data_root.resolve().parent / "reports" / "dataset_manifest.json",
        train_dir / "manifest.json",
        train_dir / "train_manifest.json",
        data_root / "train_manifest.json",
        data_root / "manifest.json",
        data_root / "dataset_manifest.json",
    )
    for path in candidates:
        if path.is_file():
            return path
    return None


def _verify_fixture_manifest(
    manifest_path: Path,
    pairs: tuple[PartitionPair, ...],
    total_rows: int,
    distinct_journeys: int,
) -> None:
    """Validate an optional manifest in isolated synthetic fixture_mode."""
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise TrainingValidationError(f"Failed to parse fixture manifest {manifest_path}: {exc}") from exc

    if not isinstance(payload, dict):
        raise TrainingValidationError(f"Fixture manifest {manifest_path} must be a JSON object.")
    if "contract_version" in payload and payload["contract_version"] != CONTRACT_VERSION:
        raise TrainingValidationError(
            f"Manifest contract_version={payload['contract_version']!r}, expected {CONTRACT_VERSION!r}."
        )
    if "release" in payload and payload["release"] != RELEASE_NAME:
        raise TrainingValidationError(
            f"Manifest release={payload['release']!r}, expected {RELEASE_NAME!r}."
        )
    if "delay_edges" in payload:
        _validate_edge_list(payload["delay_edges"], DELAY_EDGES, "Manifest delay_edges")
    if "duration_edges" in payload:
        _validate_edge_list(payload["duration_edges"], DURATION_EDGES, "Manifest duration_edges")

    bucket_cfg = payload.get("bucket_config")
    if isinstance(bucket_cfg, dict) and isinstance(bucket_cfg.get("buckets"), dict):
        buckets = bucket_cfg["buckets"]
        if isinstance(buckets.get("delay_bucket"), dict) and "edges" in buckets["delay_bucket"]:
            _validate_edge_list(
                buckets["delay_bucket"]["edges"],
                DELAY_EDGES,
                "Manifest bucket_config.buckets.delay_bucket.edges",
            )
        if isinstance(buckets.get("duration_bucket"), dict) and "edges" in buckets["duration_bucket"]:
            _validate_edge_list(
                buckets["duration_bucket"]["edges"],
                DURATION_EDGES,
                "Manifest bucket_config.buckets.duration_bucket.edges",
            )

    if "splits" in payload and isinstance(payload["splits"], dict):
        if TRAINING_SPLIT not in payload["splits"] or not isinstance(payload["splits"][TRAINING_SPLIT], dict):
            raise TrainingValidationError(f"Manifest splits must contain object '{TRAINING_SPLIT}'.")
        section = payload["splits"][TRAINING_SPLIT]
    else:
        section = payload

    if "partitions" in section:
        normalized_section = dict(section)
        if "rows" not in normalized_section:
            for alt_key in ("training_rows", "total_rows", "row_count"):
                if alt_key in normalized_section:
                    normalized_section["rows"] = normalized_section[alt_key]
                    break
            else:
                normalized_section["rows"] = total_rows
        verify_exact_inventory_and_hashes(normalized_section, pairs, total_rows, distinct_journeys)
    else:
        for row_key in ("rows", "total_rows", "training_rows", "row_count"):
            if row_key in section and _require_exact_int(section[row_key], f"Manifest {row_key}") != total_rows:
                raise TrainingValidationError(
                    f"Manifest {row_key}={section[row_key]} does not match actual training rows={total_rows}."
                )


def enforce_production_release_expectations(summary: InputValidationSummary) -> None:
    """Enforce frozen V2.2 release totals independently of the manifest."""
    if len(summary.pairs) != EXPECTED_TRAINING_PARTITIONS:
        raise TrainingValidationError(
            f"Unexpected {RELEASE_NAME} training partition count: "
            f"got {len(summary.pairs)}, expected {EXPECTED_TRAINING_PARTITIONS}."
        )
    if summary.total_rows != EXPECTED_TRAINING_ROWS:
        raise TrainingValidationError(
            f"Unexpected {RELEASE_NAME} training row count: "
            f"got {summary.total_rows}, expected {EXPECTED_TRAINING_ROWS}."
        )
    if summary.distinct_journeys != EXPECTED_TRAINING_JOURNEYS:
        raise TrainingValidationError(
            f"Unexpected {RELEASE_NAME} distinct training journey count: "
            f"got {summary.distinct_journeys}, expected {EXPECTED_TRAINING_JOURNEYS}."
        )


def assert_not_production_artifact_path(output_dir: Path) -> None:
    """Prevent synthetic fixture runs from publishing into production artifact paths."""
    resolved = Path(output_dir).resolve()
    try:
        resolved.relative_to(PRODUCTION_ARTIFACTS_ROOT)
    except ValueError:
        return
    raise TrainingValidationError(
        f"Refusing to write synthetic fixture output inside production artifacts directory: {resolved} "
        f"(protected root: {PRODUCTION_ARTIFACTS_ROOT})."
    )


def _check_non_null_int64(arr: pa.ChunkedArray, col_name: str, context: str) -> np.ndarray:
    if arr.null_count > 0:
        raise TrainingValidationError(f"{context}: column {col_name!r} contains {arr.null_count} nulls.")
    return arr.to_numpy(zero_copy_only=False).astype(np.int64, copy=False)


def _check_finite_float64(arr: pa.ChunkedArray, col_name: str, context: str) -> np.ndarray:
    if arr.null_count > 0:
        raise TrainingValidationError(f"{context}: column {col_name!r} contains {arr.null_count} nulls.")
    vals = arr.to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
    if not np.all(np.isfinite(vals)):
        bad = int(np.count_nonzero(~np.isfinite(vals)))
        raise TrainingValidationError(
            f"{context}: column {col_name!r} contains {bad} non-finite values."
        )
    return vals


def inspect_training_partitions(
    data_root: Path,
    residual_abs_tol: float = RESIDUAL_ABS_TOL_MIN,
) -> tuple[Path, tuple[PartitionPair, ...], int, int]:
    """Validate train/ partition pairs, schemas, IDs, buckets, and r = y - d."""
    data_root = Path(data_root)
    train_dir, raw_pairs = discover_train_partition_pairs(data_root)

    verified_pairs: list[PartitionPair] = []
    per_file_sorted_ids: list[np.ndarray] = []
    journey_id_chunks: list[np.ndarray] = []
    total_rows = 0

    for filename, f_path, t_path in raw_pairs:
        f_schema = pq.read_schema(f_path)
        t_schema = pq.read_schema(t_path)
        validate_parquet_schema(f_schema, FEATURE_SPEC, f"train/features/{filename}")
        validate_parquet_schema(t_schema, TARGET_SPEC, f"train/targets/{filename}")

        f_table = pq.read_table(
            f_path,
            columns=[
                "sample_id",
                "journey_id",
                "trigger_id",
                "destination_event_id",
                "current_delay_min",
                "scheduled_segment_duration_min",
                "delay_bucket",
                "duration_bucket",
            ],
        )
        t_table = pq.read_table(t_path, columns=list(TARGET_COLUMNS))

        if f_table.num_rows == 0 or t_table.num_rows == 0:
            raise TrainingValidationError(
                f"Partition {filename}: empty partition is not allowed "
                f"(features={f_table.num_rows}, targets={t_table.num_rows})."
            )
        if f_table.num_rows != t_table.num_rows:
            raise TrainingValidationError(
                f"Partition {filename}: row count mismatch "
                f"(features={f_table.num_rows}, targets={t_table.num_rows})."
            )

        ctx = f"train/{filename}"
        f_ids = _check_non_null_int64(f_table["sample_id"], "sample_id", f"{ctx} features")
        t_ids = _check_non_null_int64(t_table["sample_id"], "sample_id", f"{ctx} targets")
        j_ids = _check_non_null_int64(f_table["journey_id"], "journey_id", f"{ctx} features")
        _check_non_null_int64(f_table["trigger_id"], "trigger_id", f"{ctx} features")
        _check_non_null_int64(
            f_table["destination_event_id"], "destination_event_id", f"{ctx} features"
        )

        f_order = np.argsort(f_ids, kind="mergesort")
        t_order = np.argsort(t_ids, kind="mergesort")
        f_ids_sorted = f_ids[f_order]
        t_ids_sorted = t_ids[t_order]

        if f_ids_sorted.size > 1 and np.any(f_ids_sorted[1:] == f_ids_sorted[:-1]):
            raise TrainingValidationError(f"{ctx}: duplicate sample_id values inside features file.")
        if t_ids_sorted.size > 1 and np.any(t_ids_sorted[1:] == t_ids_sorted[:-1]):
            raise TrainingValidationError(f"{ctx}: duplicate sample_id values inside targets file.")
        if not np.array_equal(f_ids_sorted, t_ids_sorted):
            only_f = np.setdiff1d(f_ids_sorted, t_ids_sorted, assume_unique=True)
            only_t = np.setdiff1d(t_ids_sorted, f_ids_sorted, assume_unique=True)
            raise TrainingValidationError(
                f"{ctx}: features and targets sample_id key sets do not match "
                f"(features_only={only_f.size}, targets_only={only_t.size})."
            )

        d_vals = _check_finite_float64(
            f_table["current_delay_min"], "current_delay_min", f"{ctx} features"
        )
        dur_vals = _check_finite_float64(
            f_table["scheduled_segment_duration_min"],
            "scheduled_segment_duration_min",
            f"{ctx} features",
        )
        if np.any(dur_vals < 0.0):
            neg_count = int(np.count_nonzero(dur_vals < 0.0))
            raise TrainingValidationError(
                f"{ctx}: scheduled_segment_duration_min has {neg_count} negative values."
            )

        if f_table["delay_bucket"].null_count > 0:
            raise TrainingValidationError(f"{ctx}: delay_bucket contains nulls.")
        if f_table["duration_bucket"].null_count > 0:
            raise TrainingValidationError(f"{ctx}: duration_bucket contains nulls.")

        delay_b = f_table["delay_bucket"].to_numpy(zero_copy_only=False).astype(np.int8, copy=False)
        dur_b = f_table["duration_bucket"].to_numpy(zero_copy_only=False).astype(np.int8, copy=False)

        expected_delay_b = bucket_array(d_vals, DELAY_EDGES)
        if not np.array_equal(delay_b, expected_delay_b):
            bad_idx = int(np.flatnonzero(delay_b != expected_delay_b)[0])
            raise TrainingValidationError(
                f"{ctx}: delay_bucket inconsistent with DELAY_EDGES={list(DELAY_EDGES)} "
                f"at sample_id={int(f_ids[bad_idx])} (d={d_vals[bad_idx]}, "
                f"actual={int(delay_b[bad_idx])}, expected={int(expected_delay_b[bad_idx])})."
            )

        expected_dur_b = bucket_array(dur_vals, DURATION_EDGES)
        if not np.array_equal(dur_b, expected_dur_b):
            bad_idx = int(np.flatnonzero(dur_b != expected_dur_b)[0])
            raise TrainingValidationError(
                f"{ctx}: duration_bucket inconsistent with DURATION_EDGES={list(DURATION_EDGES)} "
                f"at sample_id={int(f_ids[bad_idx])} (dur={dur_vals[bad_idx]}, "
                f"actual={int(dur_b[bad_idx])}, expected={int(expected_dur_b[bad_idx])})."
            )

        y_vals = _check_finite_float64(
            t_table["target_arrival_delay_min"], "target_arrival_delay_min", f"{ctx} targets"
        )
        r_vals = _check_finite_float64(
            t_table["target_delay_change_min"], "target_delay_change_min", f"{ctx} targets"
        )

        # Align by sorted sample_id so row order never matters.
        d_aligned = d_vals[f_order]
        y_aligned = y_vals[t_order]
        r_aligned = r_vals[t_order]
        diff = np.abs(r_aligned - (y_aligned - d_aligned))
        max_diff = float(np.max(diff))
        if not np.isfinite(max_diff) or max_diff > residual_abs_tol:
            bad_pos = int(np.argmax(diff))
            raise TrainingValidationError(
                f"{ctx}: target_delay_change_min != target_arrival_delay_min - current_delay_min "
                f"beyond tol={residual_abs_tol} at sample_id={int(f_ids_sorted[bad_pos])} "
                f"(r={r_aligned[bad_pos]}, y-d={y_aligned[bad_pos] - d_aligned[bad_pos]}, "
                f"abs_err={diff[bad_pos]})."
            )

        per_file_sorted_ids.append(f_ids_sorted)
        journey_id_chunks.append(np.unique(j_ids))
        total_rows += int(f_table.num_rows)

        verified_pairs.append(
            PartitionPair(
                filename=filename,
                features_path=f_path,
                targets_path=t_path,
                rows=int(f_table.num_rows),
                features_sha256=sha256_file(f_path),
                targets_sha256=sha256_file(t_path),
            )
        )

    all_ids = np.concatenate(per_file_sorted_ids)
    all_ids.sort(kind="mergesort")
    if all_ids.size > 1 and np.any(all_ids[1:] == all_ids[:-1]):
        dup_pos = int(np.flatnonzero(all_ids[1:] == all_ids[:-1])[0])
        raise TrainingValidationError(
            f"Duplicate sample_id detected across training partitions: sample_id={int(all_ids[dup_pos])}."
        )

    distinct_journeys = int(np.unique(np.concatenate(journey_id_chunks)).size)
    return train_dir, tuple(verified_pairs), total_rows, distinct_journeys


def validate_training_partitions(
    data_root: str | Path,
    residual_abs_tol: float = RESIDUAL_ABS_TOL_MIN,
    *,
    fixture_mode: bool = False,
) -> InputValidationSummary:
    """Validate training partitions with production release safeguards active by default.

    In production mode (default, fixture_mode=False):
      1. Requires the canonical manifest at <data_root>/../reports/dataset_manifest.json
         with contract_version=3B-v1, release=V2.2, run_mode=full_release, matching bucket
         edges, and splits.train.
      2. Validates all train/features and train/targets partitions (schemas, IDs, buckets, r=y-d).
      3. Verifies exact bidirectional partition inventory, row counts, and SHA-256 digests.
      4. Independently enforces V2.2 release totals (40 partitions, 3,108,366 rows, 32,033 journeys).

    In explicit synthetic fixture mode (fixture_mode=True):
      Skips the canonical manifest requirement and V2.2 release totals while still enforcing
      all schema, uniqueness, bucket, and target identity checks (and verifying any optional
      manifest if present). Never inferred automatically.
    """
    data_root_path = Path(data_root)
    if not fixture_mode:
        # Reject non-train split paths and missing/malformed canonical manifest immediately.
        _reject_non_train_root(data_root_path)
        manifest_path, manifest_payload = require_release_manifest(data_root_path)
        train_dir, pairs_tuple, total_rows, distinct_journeys = inspect_training_partitions(
            data_root_path,
            residual_abs_tol=residual_abs_tol,
        )
        verify_exact_inventory_and_hashes(
            manifest_payload["splits"][TRAINING_SPLIT],
            pairs_tuple,
            total_rows,
            distinct_journeys,
        )
        summary = InputValidationSummary(
            data_root=data_root_path,
            train_dir=train_dir,
            pairs=pairs_tuple,
            total_rows=total_rows,
            distinct_journeys=distinct_journeys,
            manifest_path=manifest_path,
            manifest_verified=True,
        )
        enforce_production_release_expectations(summary)
        LOGGER.info(
            "Verified production training inputs and canonical manifest at %s "
            "(partitions=%d, rows=%d, distinct_journeys=%d).",
            manifest_path,
            len(summary.pairs),
            summary.total_rows,
            summary.distinct_journeys,
        )
        return summary

    train_dir, pairs_tuple, total_rows, distinct_journeys = inspect_training_partitions(
        data_root_path,
        residual_abs_tol=residual_abs_tol,
    )
    fixture_manifest = _find_fixture_manifest(data_root_path, train_dir)
    manifest_verified = False
    if fixture_manifest is not None:
        _verify_fixture_manifest(fixture_manifest, pairs_tuple, total_rows, distinct_journeys)
        manifest_verified = True
        LOGGER.info("Verified optional fixture manifest at %s", fixture_manifest)
    else:
        LOGGER.info("Fixture mode: no optional manifest found under %s.", data_root_path)

    return InputValidationSummary(
        data_root=data_root_path,
        train_dir=train_dir,
        pairs=pairs_tuple,
        total_rows=total_rows,
        distinct_journeys=distinct_journeys,
        manifest_path=fixture_manifest,
        manifest_verified=manifest_verified,
    )


def validate_lookup_table_file(
    path: Path,
    level: str,
    expected_usable_rows: int | None = None,
) -> dict[str, Any]:
    """Read back a fitted Parquet lookup table and verify every 3B-v1 invariant."""
    if not path.is_file():
        raise TrainingValidationError(f"Missing lookup table file for {level}: {path}")

    spec = expected_table_spec(level)
    schema = pq.read_schema(path)
    validate_parquet_schema(schema, spec, f"artifact/{level}")

    pf = pq.ParquetFile(path)
    if pf.num_row_groups > 0:
        compressions = {
            pf.metadata.row_group(rg).column(c).compression
            for rg in range(pf.num_row_groups)
            for c in range(pf.metadata.row_group(rg).num_columns)
        }
        if compressions != {"ZSTD"}:
            raise TrainingValidationError(
                f"artifact/{level}: expected ZSTD compression, found {sorted(compressions)}."
            )

    table = pq.read_table(path)
    n_groups = int(table.num_rows)
    key_cols = KEYS[level]

    for col in key_cols:
        if table[col].null_count > 0:
            raise TrainingValidationError(
                f"artifact/{level}: key column {col!r} contains {table[col].null_count} nulls."
            )
        if col in ("train_no", "train_type_normalized", "current_station_code", "destination_station_code"):
            # Ensure blank / whitespace-only strings did not slip through as complete keys.
            py_vals = table[col].to_pylist()
            if any(v == "" or v.strip() == "" for v in py_vals):
                raise TrainingValidationError(
                    f"artifact/{level}: key column {col!r} contains empty or whitespace-only strings."
                )

    sample_counts = _check_non_null_int64(table["sample_count"], "sample_count", f"artifact/{level}")
    journey_counts = _check_non_null_int64(table["journey_count"], "journey_count", f"artifact/{level}")
    medians = _check_finite_float64(table["median_change"], "median_change", f"artifact/{level}")
    means = _check_finite_float64(table["mean_change"], "mean_change", f"artifact/{level}")
    q25s = _check_finite_float64(table["q25"], "q25", f"artifact/{level}")
    q75s = _check_finite_float64(table["q75"], "q75", f"artifact/{level}")

    if n_groups > 0:
        if np.any(journey_counts < 1):
            raise TrainingValidationError(f"artifact/{level}: journey_count < 1 detected.")
        if np.any(journey_counts > sample_counts):
            raise TrainingValidationError(f"artifact/{level}: journey_count > sample_count detected.")
        if np.any(q25s > medians + 1e-12) or np.any(medians > q75s + 1e-12):
            raise TrainingValidationError(
                f"artifact/{level}: quartile ordering violated (expected q25 <= median_change <= q75)."
            )

        # Verify strict key uniqueness and deterministic ascending key sort order.
        key_df = table.select(list(key_cols)).to_pandas()
        if key_df.duplicated().any():
            raise TrainingValidationError(f"artifact/{level}: duplicate keys detected.")

        rows_as_tuples = list(key_df.itertuples(index=False, name=None))
        if rows_as_tuples != sorted(rows_as_tuples):
            raise TrainingValidationError(
                f"artifact/{level}: rows are not sorted deterministically by {list(key_cols)}."
            )

    total_samples = int(np.sum(sample_counts)) if n_groups > 0 else 0
    if expected_usable_rows is not None and total_samples != expected_usable_rows:
        raise TrainingValidationError(
            f"artifact/{level}: sum(sample_count)={total_samples} != usable_rows={expected_usable_rows}."
        )

    singleton_groups = int(np.count_nonzero(journey_counts == 1)) if n_groups > 0 else 0
    ge3_groups = int(np.count_nonzero(journey_counts >= 3)) if n_groups > 0 else 0
    ge10_groups = int(np.count_nonzero(journey_counts >= 10)) if n_groups > 0 else 0

    return {
        "rows": n_groups,
        "sum_sample_count": total_samples,
        "max_sample_count": int(np.max(sample_counts)) if n_groups > 0 else 0,
        "max_journey_count": int(np.max(journey_counts)) if n_groups > 0 else 0,
        "min_journey_count": int(np.min(journey_counts)) if n_groups > 0 else 0,
        "median_journey_count": float(np.median(journey_counts)) if n_groups > 0 else 0.0,
        "singleton_journey_groups": singleton_groups,
        "journey_count_ge_3_groups": ge3_groups,
        "journey_count_ge_10_groups": ge10_groups,
        "median_change_min": float(np.min(medians)) if n_groups > 0 else None,
        "median_change_max": float(np.max(medians)) if n_groups > 0 else None,
        "mean_change_min": float(np.min(means)) if n_groups > 0 else None,
        "mean_change_max": float(np.max(means)) if n_groups > 0 else None,
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
    }


def validate_published_model_dir(model_dir: Path) -> dict[str, Any]:
    """Validate a complete published artifact directory (L1-L5 + manifest.json)."""
    model_dir = Path(model_dir)
    manifest_path = model_dir / "manifest.json"
    if not manifest_path.is_file():
        raise TrainingValidationError(f"Missing manifest.json in {model_dir}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("contract_version") != CONTRACT_VERSION:
        raise TrainingValidationError(
            f"Unexpected manifest contract_version={manifest.get('contract_version')!r}"
        )
    if manifest.get("release") != RELEASE_NAME:
        raise TrainingValidationError(f"Unexpected manifest release={manifest.get('release')!r}")
    if manifest.get("split") != TRAINING_SPLIT:
        raise TrainingValidationError(f"Unexpected manifest split={manifest.get('split')!r}")
    if manifest.get("delay_edges") != list(DELAY_EDGES):
        raise TrainingValidationError(f"Unexpected manifest delay_edges={manifest.get('delay_edges')!r}")
    if manifest.get("duration_edges") != list(DURATION_EDGES):
        raise TrainingValidationError(
            f"Unexpected manifest duration_edges={manifest.get('duration_edges')!r}"
        )

    expected_keys_obj = {lvl: list(cols) for lvl, cols in KEYS.items()}
    if manifest.get("keys") != expected_keys_obj:
        raise TrainingValidationError("Manifest keys do not match frozen 3B-v1 KEYS.")

    files_meta = manifest.get("files")
    if not isinstance(files_meta, dict) or set(files_meta.keys()) != set(LEVELS):
        raise TrainingValidationError(f"Manifest files must be keyed by {list(LEVELS)}.")

    exclusions = manifest.get("null_key_exclusions", {})
    training_rows = int(manifest["training_rows"])

    for level in LEVELS:
        entry = files_meta[level]
        rel_path = entry["path"]
        table_path = model_dir / rel_path
        expected_usable = None
        if isinstance(exclusions, dict) and level in exclusions:
            expected_usable = training_rows - int(exclusions[level]["excluded_rows"])
        checked = validate_lookup_table_file(table_path, level, expected_usable_rows=expected_usable)
        if int(entry["rows"]) != checked["rows"]:
            raise TrainingValidationError(
                f"Manifest row count mismatch for {level}: manifest={entry['rows']}, actual={checked['rows']}."
            )
        if str(entry["sha256"]).lower() != checked["sha256"]:
            raise TrainingValidationError(
                f"Manifest SHA-256 mismatch for {level}: manifest={entry['sha256']}, actual={checked['sha256']}."
            )

    return manifest


def _build_validation_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m models.historical.training.validation",
        description="Run Stage 3B production training input preflight validation without fitting.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="Root directory containing prepared train/features and train/targets partitions.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity (default: INFO).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_validation_arg_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    summary = validate_training_partitions(args.data_root, fixture_mode=False)
    print(f"Validation passed (production mode): {summary.data_root}")
    print(f"manifest_verified={summary.manifest_verified}")
    print(f"manifest_path={summary.manifest_path}")
    print(
        f"partitions={len(summary.pairs)} rows={summary.total_rows:,} "
        f"distinct_journeys={summary.distinct_journeys:,}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
