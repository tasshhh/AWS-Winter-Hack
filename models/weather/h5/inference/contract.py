"""Frozen H5-v1 inference contract constants, schema specs, and hashing helpers."""

from __future__ import annotations

import hashlib
import json
import math
from bisect import bisect_right
from pathlib import Path
from typing import Any, Sequence

import numpy as np

CONTRACT_VERSION = "H5-v1"
RELEASE_NAME = "V2.2"
RUN_ID = "h5_v1"
STAGE_NAME = "predictions"

DATA_ID_EXPECTED = "987c977bef815ff2b7515afabe5b8152138c98b619ed49d48f9f38008eeec2bc"
H4_MANIFEST_SHA256_EXPECTED = "fe262467bc763770b7e58019a7baf91f545353b569346d51021af1b66d170428"

# Validation split expectations for V2.2 Jan 1-15 2026 IST.
EXPECTED_VALIDATION_ROWS = 1_518_787
EXPECTED_VALIDATION_JOURNEYS = 15_702
EXPECTED_VALIDATION_TRAINS = 1_683
EXPECTED_VALIDATION_PARTITIONS = 39

# Canonical shrinkage parameters for H4_s1_k10 and H5-v1.
H4_MIN_SUPPORT: int = 1
H4_K: float = 10.0
WEATHER_MIN_SUPPORT: int = 3
WEATHER_K: float = 10.0
H4_CANONICAL_ABS_TOL_MIN: float = 1e-9

# Bucket edges (right insertion, bisect_right).
DELAY_EDGES: tuple[float, ...] = (0.0, 15.0, 30.0, 60.0, 120.0, 240.0)
DURATION_EDGES: tuple[float, ...] = (30.0, 60.0, 120.0, 240.0, 480.0)

# Hierarchy traversal order (coarse to fine) and bit mapping:
# bits 0..4 correspond to L5, L4, L3, L2, L1.
LEVEL_ORDER: tuple[str, ...] = ("L5", "L4", "L3", "L2", "L1")
LEVEL_TO_BIT: dict[str, int] = {level: idx for idx, level in enumerate(LEVEL_ORDER)}
LEVEL_WEATHER_FILE: dict[str, str] = {
    "L5": "L5W.parquet",
    "L4": "L4W.parquet",
    "L3": "L3W.parquet",
    "L2": "L2W.parquet",
    "L1": "L1W.parquet",
}

LEVEL_KEYS: dict[str, tuple[str, ...]] = {
    "L5": ("duration_bucket", "delay_bucket"),
    "L4": ("train_type_normalized", "duration_bucket", "delay_bucket"),
    "L3": ("current_station_code", "destination_station_code", "delay_bucket"),
    "L2": ("train_no", "current_station_code", "destination_station_code"),
    "L1": ("train_no", "current_station_code", "destination_station_code", "delay_bucket"),
}

KEY_LOGICAL_TYPES: dict[str, str] = {
    "train_no": "string",
    "train_type_normalized": "string",
    "current_station_code": "string",
    "destination_station_code": "string",
    "delay_bucket": "int8",
    "duration_bucket": "int8",
}

# input-preparation validation feature schema (exact column order).
VALIDATION_FEATURE_SPEC: tuple[tuple[str, str], ...] = (
    ("sample_id", "int64"),
    ("journey_id", "string"),
    ("train_no", "string"),
    ("train_type_normalized", "string"),
    ("current_station_code", "string"),
    ("destination_station_code", "string"),
    ("current_zone", "string"),
    ("destination_zone", "string"),
    ("current_delay_min", "float64"),
    ("scheduled_segment_duration_min", "float64"),
    ("delay_bucket", "int8"),
    ("duration_bucket", "int8"),
    ("prediction_timestamp_ist", "timestamp_tz"),
    ("journey_date", "date32"),
    ("fog_a", "int8_nullable"),
    ("fog_b", "int8_nullable"),
    ("route_weather_coverage", "float64_nullable"),
)
VALIDATION_FEATURE_COLUMNS: tuple[str, ...] = tuple(c for c, _ in VALIDATION_FEATURE_SPEC)

# Weather model configurations.
VARIANTS: tuple[str, ...] = ("H5-A", "H5-B")
VARIANT_CONFIG: dict[str, dict[str, Any]] = {
    "H5-A": {
        "subdir": "H5-A",
        "feature_col": "fog_a",
        "allowed_categories": frozenset({0, 1}),
        "pred_col": "h5_a",
        "mask_col": "mask_a",
    },
    "H5-B": {
        "subdir": "H5-B",
        "feature_col": "fog_b",
        "allowed_categories": frozenset({0, 1, 2}),
        "pred_col": "h5_b",
        "mask_col": "mask_b",
    },
}

# training weather table trailing columns after ordinary keys.
WEATHER_TABLE_STAT_SPEC: tuple[tuple[str, str], ...] = (
    ("weather_bucket", "int8"),
    ("sample_count", "int64"),
    ("journey_count", "int64"),
    ("date_count", "int64"),
    ("median_change", "float64"),
)

# inference published prediction output schema (exact column order and dtypes).
PREDICTION_OUTPUT_SPEC: tuple[tuple[str, str], ...] = (
    ("sample_id", "int64"),
    ("m0", "float64"),
    ("h4", "float64"),
    ("h5_a", "float64"),
    ("h5_b", "float64"),
    ("mask_a", "uint8"),
    ("mask_b", "uint8"),
    ("l1_support", "int64"),
)
PREDICTION_OUTPUT_COLUMNS: tuple[str, ...] = tuple(c for c, _ in PREDICTION_OUTPUT_SPEC)

# Prohibited target / label / leakage columns that must never enter inference.
PROHIBITED_INPUT_COLUMNS: frozenset[str] = frozenset(
    {
        "target_arrival_delay_min",
        "target_delay_change_min",
        "destination_actual_arrival_ist",
        "destination_reported_at_ist",
        "actual_remaining_min",
        "realised_segment_duration_min",
        "actual_dwell_min",
        "delay_departure_min",
        "calc_departure_delay_min",
        "act_departure",
        "act_departure_date",
        "act_departure_ist",
        "reliable_act_departure_ist",
    }
)


def expected_weather_table_spec(level: str) -> tuple[tuple[str, str], ...]:
    """Return exact ordered (column_name, logical_type) for an H5 weather table."""
    if level not in LEVEL_KEYS:
        raise ValueError(f"Unknown hierarchy level {level!r}; expected one of {LEVEL_ORDER}.")
    key_spec = tuple((col, KEY_LOGICAL_TYPES[col]) for col in LEVEL_KEYS[level])
    return key_spec + WEATHER_TABLE_STAT_SPEC


def bucket_scalar(value: float, edges: Sequence[float]) -> int:
    """Right insertion bucket index (bisect_right) for a single finite scalar."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"Boolean is not valid for bucketing: {value!r}")
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"Cannot bucket non-finite value: {value!r}")
    return int(bisect_right(edges, v))


def bucket_array(values: np.ndarray, edges: Sequence[float]) -> np.ndarray:
    """Vectorized right insertion bucket index (equivalent to bisect_right)."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1-D array for bucketing, got shape {arr.shape}")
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
    """Serialize JSON deterministically as UTF-8 with trailing newline."""
    return (json.dumps(payload, indent=2, sort_keys=False, ensure_ascii=False) + "\n").encode(
        "utf-8"
    )


def sha256_bytes(data: bytes) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def is_valid_sha256_hex(value: Any) -> bool:
    """Return True if value is a 64-character hexadecimal string."""
    if not isinstance(value, str) or len(value) != 64:
        return False
    try:
        int(value, 16)
    except ValueError:
        return False
    return True
