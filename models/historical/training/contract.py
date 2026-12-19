"""Frozen 3B-v1 contract constants, bucket helpers, and deterministic hashing."""

from __future__ import annotations

import hashlib
import json
from bisect import bisect_right
from pathlib import Path
from typing import Any

import numpy as np

CONTRACT_VERSION = "3B-v1"
RELEASE_NAME = "V2.2"
TRAINING_SPLIT = "train"
RESIDUAL_ABS_TOL_MIN = 1e-8

# Release-specific production expectations for V2.2 December 2025 training split.
EXPECTED_RUN_MODE = "full_release"
EXPECTED_TRAINING_ROWS = 3_108_366
EXPECTED_TRAINING_PARTITIONS = 40
EXPECTED_TRAINING_JOURNEYS = 32_033
RELEASE_TRAINING_EXPECTATIONS: dict[str, Any] = {
    "contract_version": CONTRACT_VERSION,
    "release": RELEASE_NAME,
    "run_mode": EXPECTED_RUN_MODE,
    "split": TRAINING_SPLIT,
    "rows": EXPECTED_TRAINING_ROWS,
    "partitions": EXPECTED_TRAINING_PARTITIONS,
    "distinct_journeys": EXPECTED_TRAINING_JOURNEYS,
}

# Canonical production paths relative to models/historical/.
HISTORICAL_ROOT = Path(__file__).resolve().parents[1]
PRODUCTION_ARTIFACTS_ROOT = (HISTORICAL_ROOT / "artifacts").resolve()

DELAY_EDGES: tuple[int, ...] = (0, 15, 30, 60, 120, 240)
DURATION_EDGES: tuple[int, ...] = (30, 60, 120, 240, 480)

LEVELS: tuple[str, ...] = ("L1", "L2", "L3", "L4", "L5")

KEYS: dict[str, tuple[str, ...]] = {
    "L1": ("train_no", "current_station_code", "destination_station_code", "delay_bucket"),
    "L2": ("train_no", "current_station_code", "destination_station_code"),
    "L3": ("current_station_code", "destination_station_code", "delay_bucket"),
    "L4": ("train_type_normalized", "duration_bucket", "delay_bucket"),
    "L5": ("duration_bucket", "delay_bucket"),
}

CATEGORICAL_KEY_FIELDS: tuple[str, ...] = (
    "train_no",
    "train_type_normalized",
    "current_station_code",
    "destination_station_code",
)

FEATURE_SPEC: tuple[tuple[str, str], ...] = (
    ("sample_id", "int64"),
    ("journey_id", "int64"),
    ("trigger_id", "int64"),
    ("destination_event_id", "int64"),
    ("train_no", "string"),
    ("train_type_normalized", "string"),
    ("current_station_code", "string"),
    ("destination_station_code", "string"),
    ("current_delay_min", "float64"),
    ("scheduled_segment_duration_min", "float64"),
    ("current_zone", "string"),
    ("destination_zone", "string"),
    ("delay_bucket", "int8"),
    ("duration_bucket", "int8"),
)

TARGET_SPEC: tuple[tuple[str, str], ...] = (
    ("sample_id", "int64"),
    ("target_arrival_delay_min", "float64"),
    ("target_delay_change_min", "float64"),
)

STAT_SPEC: tuple[tuple[str, str], ...] = (
    ("sample_count", "int64"),
    ("journey_count", "int64"),
    ("median_change", "float64"),
    ("mean_change", "float64"),
    ("q25", "float64"),
    ("q75", "float64"),
)

FEATURE_COLUMNS: tuple[str, ...] = tuple(name for name, _ in FEATURE_SPEC)
FEATURE_TYPES: dict[str, str] = dict(FEATURE_SPEC)

TARGET_COLUMNS: tuple[str, ...] = tuple(name for name, _ in TARGET_SPEC)
TARGET_TYPES: dict[str, str] = dict(TARGET_SPEC)

STAT_COLUMNS: tuple[str, ...] = tuple(name for name, _ in STAT_SPEC)
STAT_TYPES: dict[str, str] = dict(STAT_SPEC)


def expected_table_spec(level: str) -> tuple[tuple[str, str], ...]:
    """Return ordered (column_name, logical_type) pairs for a fitted lookup table."""
    if level not in KEYS:
        raise ValueError(f"Unknown level {level!r}; expected one of {LEVELS}")
    key_spec = tuple((col, FEATURE_TYPES[col]) for col in KEYS[level])
    return key_spec + STAT_SPEC


def bucket_scalar(value: float, edges: tuple[int, ...]) -> int:
    """Right insertion bucket index (bisect_right) for a single finite scalar."""
    if not np.isfinite(value):
        raise ValueError(f"Cannot bucket non-finite value: {value!r}")
    return bisect_right(edges, value)


def bucket_array(values: np.ndarray, edges: tuple[int, ...]) -> np.ndarray:
    """Vectorized right insertion bucket index (equivalent to bisect_right)."""
    arr = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Cannot bucket array containing non-finite values.")
    edge_arr = np.asarray(edges, dtype=np.float64)
    return np.searchsorted(edge_arr, arr, side="right").astype(np.int8)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def canonical_json_bytes(payload: dict[str, Any]) -> bytes:
    """Serialize manifest JSON deterministically as UTF-8 with trailing newline."""
    text = json.dumps(payload, indent=2, sort_keys=False, ensure_ascii=False) + "\n"
    return text.encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()
