"""Frozen contract constants, path guards, and deterministic hashing for Stage B."""

from __future__ import annotations

import hashlib
import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence
from zoneinfo import ZoneInfo

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa

from models.historical.training.contract import (
    CATEGORICAL_KEY_FIELDS,
    CONTRACT_VERSION as HISTORICAL_CONTRACT_VERSION,
    DELAY_EDGES,
    DURATION_EDGES,
    EXPECTED_TRAINING_JOURNEYS as ORIGINAL_EXPECTED_JOURNEYS,
    EXPECTED_TRAINING_PARTITIONS as ORIGINAL_EXPECTED_PARTITIONS,
    EXPECTED_TRAINING_ROWS as ORIGINAL_EXPECTED_ROWS,
    KEYS,
    LEVELS,
    PRODUCTION_ARTIFACTS_ROOT,
    RELEASE_NAME,
    RESIDUAL_ABS_TOL_MIN,
    TRAINING_SPLIT,
)

ROLE = "B"
EXPERIMENT_ID = "h4_dec15_jan15_v1"
ADAPTER_CONTRACT_VERSION = "H4-RETRAIN-B-v1"

IST = ZoneInfo("Asia/Kolkata")

# Frozen H4 configuration (explicit arguments required; canonical default min_support is 3).
FROZEN_CONFIG_ID = "H4_s1_k10"
FROZEN_VARIANT = "H4"
FROZEN_MIN_SUPPORT = 1
FROZEN_K = 10.0

# Original frozen H4 v1 hashes (apply ONLY to models/historical/artifacts/v1).
ORIGINAL_H4_MANIFEST_SHA256 = (
    "fe262467bc763770b7e58019a7baf91f545353b569346d51021af1b66d170428"
)
ORIGINAL_H4_FILE_SHA256: Mapping[str, str] = {
    "manifest.json": ORIGINAL_H4_MANIFEST_SHA256,
    "L1.parquet": "db38a2e032f664c3167b1f7efb6ed4f366fd71d7d132187912f024818018e499",
    "L2.parquet": "d3c4aeb2c8cf174ee0e34afbfbf5a9cf4a7540d96454dbaa5e78c5adc0782774",
    "L3.parquet": "cc4a5589d040b092916604dc851044ba4ddac21d160f2dfd459f91cd9ec9e748",
    "L4.parquet": "0ff73dfb1d87a87f5ccca2677073944e74c25d0827ad0ee80f6b9ed1c2cc090c",
    "L5.parquet": "36018ca38b448b300f17a35ee0a0a7794c93c13a85b168078b0a202f7ea31e2b",
}

# Original H6 artifact hashes recorded for immutability verification.
ORIGINAL_H6_FILE_SHA256: Mapping[str, str] = {
    "models/uncertainty/local/h6_v1/manifest.json": (
        "07117b3d6b10b4edd7f3791cbffe4ab1398e62ec526f67f8330acd6708e37058"
    ),
    "models/uncertainty/local/h6_v1/calibrated_u1/u1_distribution_metadata.json": (
        "72cff2a37edaf56de32df6d6fe63388b807826cfff3da72bb54753508025ef3e"
    ),
}

# Permitted V2.2 splits ONLY. Never enumerate, read, hash, count, fit, or score forbidden splits.
PERMITTED_SPLITS: tuple[str, ...] = ("train", "validation")
FORBIDDEN_PATH_TOKENS: frozenset[str] = frozenset({"test", "boundary_quarantine"})

# Canonical midnight Asia/Kolkata window bounds (end exclusive).
F1_FIT_END_EXCLUSIVE_IST = "2026-01-01T00:00:00+05:30"
F1_SCORE_START_INCLUSIVE_IST = "2026-01-01T00:00:00+05:30"
F1_SCORE_END_EXCLUSIVE_IST = "2026-01-08T00:00:00+05:30"

F2_FIT_START_INCLUSIVE_IST = "2025-12-07T00:00:00+05:30"
F2_FIT_END_EXCLUSIVE_IST = "2026-01-08T00:00:00+05:30"
F2_SCORE_START_INCLUSIVE_IST = "2026-01-08T00:00:00+05:30"
F2_SCORE_END_EXCLUSIVE_IST = "2026-01-16T00:00:00+05:30"

FINAL_FIT_START_INCLUSIVE_IST = "2025-12-15T00:00:00+05:30"
FINAL_FIT_END_EXCLUSIVE_IST = "2026-01-16T00:00:00+05:30"

PHASE_WINDOWS_IST: Mapping[str, Mapping[str, str]] = {
    "F2train": {
        "fit_start_inclusive_ist": F2_FIT_START_INCLUSIVE_IST,
        "fit_end_exclusive_ist": F2_FIT_END_EXCLUSIVE_IST,
        "dataset_id": f"{EXPERIMENT_ID}__F2train__20251207_20260108",
        "model_role": "F2_REPLAY",
    },
    "FINAL": {
        "fit_start_inclusive_ist": FINAL_FIT_START_INCLUSIVE_IST,
        "fit_end_exclusive_ist": FINAL_FIT_END_EXCLUSIVE_IST,
        "dataset_id": f"{EXPERIMENT_ID}__FINAL__20251215_20260116",
        "model_role": "FINAL_CANDIDATE",
    },
}

# Resource defaults for 16 GB shared RAM machine.
DEFAULT_MEMORY_LIMIT = "3GB"
DEFAULT_THREADS = 2

# Canonical paths.
ROLE_DIR = Path(__file__).resolve().parent
EXPERIMENT_ROOT = ROLE_DIR.parent
REPO_ROOT = ROLE_DIR.parents[3]
DEFAULT_LOCAL_DIR = ROLE_DIR / "local"
DEFAULT_V22_RELEASE_ROOT = REPO_ROOT / "V2.2" / "Release"
DEFAULT_ORIGINAL_H4_DIR = REPO_ROOT / "models" / "historical" / "artifacts" / "v1"
DEFAULT_SELECTED_CONFIG_PATH = (
    REPO_ROOT / "models" / "historical" / "results" / "selected_config.json"
)
DEFAULT_BUCKET_CONFIG_PATH = (
    REPO_ROOT / "models" / "historical" / "data_preparation" / "bucket_config.json"
)
DEFAULT_COHORTS_READY_PATH = EXPERIMENT_ROOT / "A" / "local" / "COHORTS.ready.json"
DEFAULT_RESIDUALS_READY_PATH = EXPERIMENT_ROOT / "C" / "local" / "RESIDUALS.ready.json"
DEFAULT_C_SLOT_RELEASE_PATH = EXPERIMENT_ROOT / "C" / "local" / "HEAVY_SLOT_RELEASED.json"

ARTIFACT_FILENAMES: tuple[str, ...] = tuple(f"{level}.parquet" for level in LEVELS) + (
    "manifest.json",
)


class RoleBError(ValueError):
    """Raised when Stage B verification, cohort binding, fitting, or handoff invariants fail."""


def assert_path_permitted(path: Path | str) -> Path:
    """Reject any path containing forbidden split names (test or boundary_quarantine)."""
    p = Path(path)
    parts_lower = {part.lower() for part in p.parts}
    bad = sorted(parts_lower & FORBIDDEN_PATH_TOKENS)
    if bad:
        raise RoleBError(f"Forbidden split token(s) {bad} in path: {p}")
    resolved_parts = {part.lower() for part in p.resolve().parts}
    bad_res = sorted(resolved_parts & FORBIDDEN_PATH_TOKENS)
    if bad_res:
        raise RoleBError(f"Forbidden split token(s) {bad_res} in resolved path: {p.resolve()}")
    return p


def assert_not_original_artifact_path(output_dir: Path | str) -> None:
    """Refuse to write inside models/historical/artifacts or other original model directories."""
    resolved = Path(output_dir).resolve()
    try:
        resolved.relative_to(PRODUCTION_ARTIFACTS_ROOT)
    except ValueError:
        return
    raise RoleBError(
        f"Refusing to write inside protected original H4 artifacts directory: {resolved}"
    )


def assert_within_role_b_local(output_dir: Path | str, *, role_local_root: Path | None = None) -> None:
    """Ensure production Stage B outputs remain isolated under R/B/local/ unless overridden in tests."""
    if role_local_root is None:
        return
    resolved = Path(output_dir).resolve()
    allowed = Path(role_local_root).resolve()
    try:
        resolved.relative_to(allowed)
    except ValueError as exc:
        raise RoleBError(
            f"Refusing to write outside isolated Role B local root {allowed}: {resolved}"
        ) from exc


def sha256_file(path: Path | str, chunk_size: int = 1024 * 1024) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file."""
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_sorted_int64(values: np.ndarray | Sequence[int]) -> str:
    """Deterministic SHA-256 digest of a sorted unique little-endian int64 membership array."""
    arr = np.asarray(values, dtype=np.int64)
    if arr.ndim != 1:
        raise RoleBError(f"Expected 1-D int64 array for membership digest, got shape {arr.shape}")
    unique_sorted = np.unique(arr)
    h = hashlib.sha256()
    h.update(unique_sorted.astype("<i8", copy=False).tobytes())
    return h.hexdigest()


def sha256_sorted_strings(values: Sequence[str]) -> str:
    """Deterministic SHA-256 digest of sorted unique UTF-8 strings (length-prefixed)."""
    unique_sorted = sorted({str(v) for v in values})
    h = hashlib.sha256()
    for item in unique_sorted:
        encoded = item.encode("utf-8")
        h.update(len(encoded).to_bytes(8, "little"))
        h.update(encoded)
    return h.hexdigest()


def canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    """Deterministic UTF-8 JSON bytes with trailing newline."""
    return (json.dumps(payload, indent=2, sort_keys=False, ensure_ascii=False) + "\n").encode(
        "utf-8"
    )


def atomic_write_bytes(dest: Path, data: bytes) -> None:
    """Write bytes to a sibling staging temp file, fsync, and publish atomically."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.name}.staging.{os.getpid()}.tmp"
    try:
        with tmp.open("wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, dest)
    except BaseException:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def is_hex_sha256(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    try:
        int(value, 16)
    except ValueError:
        return False
    return True


def parse_ist_timestamp(value: Any, *, field_name: str = "timestamp") -> pd.Timestamp:
    """Parse a timezone-aware timestamp and convert strictly to Asia/Kolkata."""
    ts = pd.Timestamp(value)
    if pd.isna(ts):
        raise RoleBError(f"{field_name} is missing/NaT: {value!r}")
    if ts.tzinfo is None:
        raise RoleBError(
            f"{field_name} must be timezone-aware (naive timestamps rejected): {value!r}"
        )
    return ts.tz_convert("Asia/Kolkata")


def dependency_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "duckdb": duckdb.__version__,
        "pyarrow": pa.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
    }


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def relative_posix(path: Path, base: Path = REPO_ROOT) -> str:
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def explicit_permitted_split_files(
    release_root: Path,
    split: str,
    kind: str,
) -> list[Path]:
    """Return sorted Parquet files from an explicitly permitted V2.2 split only.

    Never uses unrestricted discovery globs; rejects any split outside ('train', 'validation').
    """
    if split not in PERMITTED_SPLITS:
        raise RoleBError(
            f"Split {split!r} is forbidden. Only {PERMITTED_SPLITS} are permitted."
        )
    if kind not in ("context", "targets"):
        raise RoleBError(f"Kind {kind!r} must be 'context' or 'targets'.")
    directory = assert_path_permitted(Path(release_root) / kind / split)
    if not directory.is_dir():
        raise FileNotFoundError(f"Missing permitted V2.2 directory: {directory}")
    files = sorted(
        (p for p in directory.iterdir() if p.is_file() and p.suffix == ".parquet"),
        key=lambda p: p.name,
    )
    if not files:
        raise FileNotFoundError(f"No Parquet files found in {directory}")
    for f in files:
        assert_path_permitted(f)
    return files


__all__ = [
    "ADAPTER_CONTRACT_VERSION",
    "ARTIFACT_FILENAMES",
    "CATEGORICAL_KEY_FIELDS",
    "DEFAULT_BUCKET_CONFIG_PATH",
    "DEFAULT_COHORTS_READY_PATH",
    "DEFAULT_C_SLOT_RELEASE_PATH",
    "DEFAULT_LOCAL_DIR",
    "DEFAULT_MEMORY_LIMIT",
    "DEFAULT_ORIGINAL_H4_DIR",
    "DEFAULT_RESIDUALS_READY_PATH",
    "DEFAULT_SELECTED_CONFIG_PATH",
    "DEFAULT_THREADS",
    "DEFAULT_V22_RELEASE_ROOT",
    "DELAY_EDGES",
    "DURATION_EDGES",
    "EXPERIMENT_ID",
    "EXPERIMENT_ROOT",
    "F1_FIT_END_EXCLUSIVE_IST",
    "F1_SCORE_END_EXCLUSIVE_IST",
    "F1_SCORE_START_INCLUSIVE_IST",
    "F2_FIT_END_EXCLUSIVE_IST",
    "F2_FIT_START_INCLUSIVE_IST",
    "F2_SCORE_END_EXCLUSIVE_IST",
    "F2_SCORE_START_INCLUSIVE_IST",
    "FINAL_FIT_END_EXCLUSIVE_IST",
    "FINAL_FIT_START_INCLUSIVE_IST",
    "FORBIDDEN_PATH_TOKENS",
    "FROZEN_CONFIG_ID",
    "FROZEN_K",
    "FROZEN_MIN_SUPPORT",
    "FROZEN_VARIANT",
    "HISTORICAL_CONTRACT_VERSION",
    "IST",
    "KEYS",
    "LEVELS",
    "ORIGINAL_EXPECTED_JOURNEYS",
    "ORIGINAL_EXPECTED_PARTITIONS",
    "ORIGINAL_EXPECTED_ROWS",
    "ORIGINAL_H4_FILE_SHA256",
    "ORIGINAL_H4_MANIFEST_SHA256",
    "ORIGINAL_H6_FILE_SHA256",
    "PERMITTED_SPLITS",
    "PHASE_WINDOWS_IST",
    "RELEASE_NAME",
    "REPO_ROOT",
    "RESIDUAL_ABS_TOL_MIN",
    "ROLE",
    "ROLE_DIR",
    "RoleBError",
    "TRAINING_SPLIT",
    "assert_not_original_artifact_path",
    "assert_path_permitted",
    "assert_within_role_b_local",
    "atomic_write_bytes",
    "canonical_json_bytes",
    "dependency_versions",
    "explicit_permitted_split_files",
    "is_hex_sha256",
    "parse_ist_timestamp",
    "relative_posix",
    "sha256_bytes",
    "sha256_file",
    "sha256_sorted_int64",
    "sha256_sorted_strings",
    "utc_now_iso",
]
