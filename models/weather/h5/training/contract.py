"""Frozen H5-v1 training contract constants, schemas, and deterministic helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

CONTRACT_VERSION = "H5-v1"
RELEASE_NAME = "V2.2"
RUN_ID = "h5_v1"
STAGE_NAME = "artifacts"
UPSTREAM_INPUTS_STAGE = "inputs"

EXPECTED_DATA_ID = "987c977bef815ff2b7515afabe5b8152138c98b619ed49d48f9f38008eeec2bc"
EXPECTED_H4_MANIFEST_SHA256 = "fe262467bc763770b7e58019a7baf91f545353b569346d51021af1b66d170428"
EXPECTED_H4_CONTRACT_VERSION = "3B-v1"

EXPECTED_TRAIN_ROWS = 3_108_366
EXPECTED_TRAIN_JOURNEYS = 32_033
EXPECTED_TRAIN_PARTITIONS = 40

MIN_WEATHER_SUPPORT_AT_INFERENCE = 3
SHRINKAGE_K = 10.0

DELAY_EDGES: tuple[int, ...] = (0, 15, 30, 60, 120, 240)
DURATION_EDGES: tuple[int, ...] = (30, 60, 120, 240, 480)
ALLOWED_DELAY_BUCKETS: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6)
ALLOWED_DURATION_BUCKETS: tuple[int, ...] = (0, 1, 2, 3, 4, 5)

# Levels ordered from coarsest (L5) to finest (L1) as listed in the shared contract.
LEVELS_ORDER: tuple[str, ...] = ("L5", "L4", "L3", "L2", "L1")

KEYS: dict[str, tuple[str, ...]] = {
    "L5": ("duration_bucket", "delay_bucket"),
    "L4": ("train_type_normalized", "duration_bucket", "delay_bucket"),
    "L3": ("current_station_code", "destination_station_code", "delay_bucket"),
    "L2": ("train_no", "current_station_code", "destination_station_code"),
    "L1": ("train_no", "current_station_code", "destination_station_code", "delay_bucket"),
}

CATEGORICAL_KEY_FIELDS: tuple[str, ...] = (
    "train_no",
    "train_type_normalized",
    "current_station_code",
    "destination_station_code",
)

CONFIGS: dict[str, dict[str, Any]] = {
    "H5-A": {
        "weather_column": "fog_a",
        "allowed_values": (0, 1),
        "clear_bucket": 0,
        "fog_buckets": (1,),
        "description": "Weather V2 dest_eta_potential_fog_flag (0=clear, 1=fog)",
    },
    "H5-B": {
        "weather_column": "fog_b",
        "allowed_values": (0, 1, 2),
        "clear_bucket": 0,
        "fog_buckets": (1, 2),
        "description": "Route fog fraction bucket (0=zero, 1=(0,0.5), 2=[0.5,1])",
    },
}
CONFIG_NAMES: tuple[str, ...] = ("H5-A", "H5-B")

# Exact input-preparation feature and label schemas per H5-v1.
TRAIN_FEATURE_SPEC: tuple[tuple[str, str], ...] = (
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
    ("fog_a", "int8"),
    ("fog_b", "int8"),
    ("route_weather_coverage", "float64"),
)

TRAIN_LABEL_SPEC: tuple[tuple[str, str], ...] = (
    ("sample_id", "int64"),
    ("target_delay_change_min", "float64"),
)

TRAIN_FEATURE_TYPES: dict[str, str] = dict(TRAIN_FEATURE_SPEC)

WEATHER_STAT_SPEC: tuple[tuple[str, str], ...] = (
    ("weather_bucket", "int8"),
    ("sample_count", "int64"),
    ("journey_count", "int64"),
    ("date_count", "int64"),
    ("median_change", "float64"),
)

H4_STAT_SPEC: tuple[tuple[str, str], ...] = (
    ("sample_count", "int64"),
    ("journey_count", "int64"),
    ("median_change", "float64"),
    ("mean_change", "float64"),
    ("q25", "float64"),
    ("q75", "float64"),
)

H4_PARITY_MEDIAN_ABS_TOL = 1e-9

REPO_ROOT = Path(__file__).resolve().parents[4]
WEATHER_ROOT = REPO_ROOT / "models" / "weather"
DEFAULT_INPUTS_DIR = WEATHER_ROOT / "local" / "inputs" / RUN_ID
DEFAULT_OUTPUT_DIR = WEATHER_ROOT / "local" / "artifacts" / RUN_ID
DEFAULT_H4_DIR = REPO_ROOT / "models" / "historical" / "artifacts" / "v1"
PRODUCTION_ARTIFACTS_ROOT = (WEATHER_ROOT / "local" / "artifacts").resolve()


def expected_weather_table_spec(level: str) -> tuple[tuple[str, str], ...]:
    """Return ordered (column_name, logical_type) pairs for an H5 weather lookup table."""
    if level not in KEYS:
        raise ValueError(f"Unknown level {level!r}; expected one of {LEVELS_ORDER}")
    key_spec = tuple((col, TRAIN_FEATURE_TYPES[col]) for col in KEYS[level])
    return key_spec + WEATHER_STAT_SPEC


def expected_h4_table_spec(level: str) -> tuple[tuple[str, str], ...]:
    """Return ordered (column_name, logical_type) pairs for a frozen H4 lookup table."""
    if level not in KEYS:
        raise ValueError(f"Unknown level {level!r}; expected one of {LEVELS_ORDER}")
    key_spec = tuple((col, TRAIN_FEATURE_TYPES[col]) for col in KEYS[level])
    return key_spec + H4_STAT_SPEC


def weather_table_relpath(config_name: str, level: str) -> str:
    """Return relative Parquet path inside the artifacts stage directory."""
    return f"{config_name}/{level}W.parquet"


def expected_artifact_relpaths() -> tuple[str, ...]:
    """Return all required files inside the published artifacts stage directory."""
    tables = [
        weather_table_relpath(cfg, level)
        for cfg in CONFIG_NAMES
        for level in LEVELS_ORDER
    ]
    return tuple(tables + ["support_summary.csv", "training_report.md", "manifest.json"])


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


def sha256_bytes(data: bytes) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def canonical_json_bytes(payload: dict[str, Any]) -> bytes:
    """Serialize manifest JSON deterministically as UTF-8 with trailing newline."""
    text = json.dumps(payload, indent=2, sort_keys=False, ensure_ascii=False) + "\n"
    return text.encode("utf-8")
