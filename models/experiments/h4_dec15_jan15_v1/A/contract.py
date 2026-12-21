"""Frozen contract constants, schemas, path guards, and hashing utilities for Stage A."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow as pa

ROLE = "A"
STAGE = "COHORTS"
CONTRACT_VERSION = "H4-REPLAY-A-v1"
EXPERIMENT_ID = "h4_dec15_jan15_v1"
RELEASE_NAME = "V2.2"
IST_TZ_NAME = "Asia/Kolkata"
IST = ZoneInfo(IST_TZ_NAME)

# Strictly permitted V2.2 splits. Never touch test or boundary_quarantine.
PERMITTED_SPLITS: tuple[str, ...] = ("train", "validation")
FORBIDDEN_PATH_TOKENS: frozenset[str] = frozenset({"test", "boundary_quarantine"})

# Expected V2.2 split populations and partition counts (verified against manifests, never forced).
EXPECTED_SPLIT_POPULATION: Mapping[str, Mapping[str, int]] = {
    "train": {"pairs": 3_108_366, "journeys": 32_033, "partitions": 40},
    "validation": {"pairs": 1_518_787, "journeys": 15_702, "partitions": 39},
}

EXPECTED_REPLAY_SCORE_COUNTS: Mapping[str, Mapping[str, int]] = {
    "f1_score": {"pairs": 677_745, "journeys": 7_222},
    "f2_score": {"pairs": 798_640, "journeys": 8_274},
    "jan8_crossers_in_validation": {"pairs": 42_402, "journeys": 206},
}

# Frozen H4 config reference (Stage A never fits models; used strictly for audit/reconciliation).
ORIGINAL_H4_MANIFEST_SHA256 = (
    "fe262467bc763770b7e58019a7baf91f545353b569346d51021af1b66d170428"
)
ORIGINAL_COMPARISON_PARQUET_SHA256 = (
    "46c156b77fe237664641aed6a6b3bd8ac0e0599708d6bfd92d1c2fa81843c800"
)

# Canonical bucket definitions (must match models/historical/data_preparation/bucket_config.json).
DELAY_EDGES: tuple[float, ...] = (0.0, 15.0, 30.0, 60.0, 120.0, 240.0)
DURATION_EDGES: tuple[float, ...] = (30.0, 60.0, 120.0, 240.0, 480.0)

TRAIN_TYPE_NORMALIZATION_MAP: Mapping[str, str] = {
    "MAIL/EXPRESS": "MEX",
    "SUPERFAST": "SUF",
    "EMU - DELHI": "EMU",
}

# Whole-journey cohort windows in Asia/Kolkata (midnight boundaries, [start, end)).
# For each window [start, end), a complete eligible journey belongs iff:
#   min(prediction_timestamp_ist) >= start  AND  max(destination_reported_at_ist) < end
@dataclass(frozen=True)
class CohortWindow:
    name: str
    start_ist: str
    end_exclusive_ist: str
    calendar_days: int
    description: str


COHORT_WINDOWS: tuple[CohortWindow, ...] = (
    CohortWindow(
        name="f1_train",
        start_ist="2025-12-01T00:00:00+05:30",
        end_exclusive_ist="2026-01-01T00:00:00+05:30",
        calendar_days=31,
        description="Original December H4 training window [2025-12-01, 2026-01-01) IST (31 days; no November data).",
    ),
    CohortWindow(
        name="f1_score",
        start_ist="2026-01-01T00:00:00+05:30",
        end_exclusive_ist="2026-01-08T00:00:00+05:30",
        calendar_days=7,
        description="Fold 1 replay scoring window [2026-01-01, 2026-01-08) IST (complete Jan 1-7 journeys).",
    ),
    CohortWindow(
        name="f2_train",
        start_ist="2025-12-07T00:00:00+05:30",
        end_exclusive_ist="2026-01-08T00:00:00+05:30",
        calendar_days=32,
        description="Fold 2 replay training window [2025-12-07, 2026-01-08) IST (32 calendar days).",
    ),
    CohortWindow(
        name="f2_score",
        start_ist="2026-01-08T00:00:00+05:30",
        end_exclusive_ist="2026-01-16T00:00:00+05:30",
        calendar_days=8,
        description="Fold 2 replay scoring window [2026-01-08, 2026-01-16) IST (complete Jan 8-15 journeys).",
    ),
    CohortWindow(
        name="final_train",
        start_ist="2025-12-15T00:00:00+05:30",
        end_exclusive_ist="2026-01-16T00:00:00+05:30",
        calendar_days=32,
        description="FINAL candidate training window [2025-12-15, 2026-01-16) IST (Dec 15 2025 - Jan 15 2026 inclusive, 32 days).",
    ),
)

COHORT_NAMES: tuple[str, ...] = tuple(w.name for w in COHORT_WINDOWS)
COHORT_WINDOWS_IST: Mapping[str, CohortWindow] = {w.name: w for w in COHORT_WINDOWS}

# Canonical H4 predictor and feature columns (strictly prediction-time / schedule-assumption allowlist).
H4_ID_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "journey_id",
    "trigger_id",
    "destination_event_id",
)
H4_PREDICTOR_COLUMNS: tuple[str, ...] = (
    "train_no",
    "train_type_normalized",
    "current_station_code",
    "destination_station_code",
    "current_delay_min",
    "scheduled_segment_duration_min",
    "current_zone",
    "destination_zone",
)
H4_BUCKET_COLUMNS: tuple[str, ...] = (
    "delay_bucket",
    "duration_bucket",
)
H4_FEATURE_COLUMNS: tuple[str, ...] = H4_ID_COLUMNS + H4_PREDICTOR_COLUMNS + H4_BUCKET_COLUMNS

# Separately ordered label columns (NEVER mixed into feature frames).
LABEL_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "target_arrival_delay_min",
    "target_delay_change_min",
    "destination_reported_at_ist",
)

PROHIBITED_FEATURE_COLUMNS: frozenset[str] = frozenset(
    {
        "target_arrival_delay_min",
        "target_delay_change_min",
        "destination_actual_arrival_ist",
        "destination_reported_at_ist",
        "actual_remaining_min",
        "realised_segment_duration_min",
        "actual_dwell_min",
        "split",
        "dq_flags",
        "current_dq_flags",
        "destination_dq_flags",
        "stale",
        "stale_witness_obs_id",
        "stale_witness_count",
        "destination_was_stale_trigger",
        "flag_report_after_next_stop_arrival",
        "flag_report_before_act_departure",
        "act_departure",
        "act_departure_date",
        "act_departure_ist",
        "reliable_act_departure_ist",
        "delay_departure_min",
        "calc_departure_delay_min",
        "departed",
        "origin_departure_status",
        "platform",
        "lat",
        "lng",
    }
)

INDEX_ARROW_SCHEMA = pa.schema(
    [
        pa.field("sample_id", pa.int64(), nullable=False),
        pa.field("journey_id", pa.string(), nullable=False),
        pa.field("journey_key", pa.int64(), nullable=False),
        pa.field("trigger_key", pa.int64(), nullable=False),
        pa.field("destination_event_key", pa.int64(), nullable=False),
        pa.field("train_no", pa.string(), nullable=False),
        pa.field("journey_date", pa.string(), nullable=False),
        pa.field("original_split", pa.string(), nullable=False),
        pa.field("source_partition", pa.string(), nullable=False),
        pa.field("prediction_timestamp_ist", pa.timestamp("us", tz=IST_TZ_NAME), nullable=False),
        pa.field("destination_reported_at_ist", pa.timestamp("us", tz=IST_TZ_NAME), nullable=False),
        pa.field("journey_min_pred_ist", pa.timestamp("us", tz=IST_TZ_NAME), nullable=False),
        pa.field("journey_max_dest_rep_ist", pa.timestamp("us", tz=IST_TZ_NAME), nullable=False),
        pa.field("f1_train", pa.bool_(), nullable=False),
        pa.field("f1_score", pa.bool_(), nullable=False),
        pa.field("f2_train", pa.bool_(), nullable=False),
        pa.field("f2_score", pa.bool_(), nullable=False),
        pa.field("final_train", pa.bool_(), nullable=False),
        pa.field("f1_train_reason", pa.string(), nullable=False),
        pa.field("f1_score_reason", pa.string(), nullable=False),
        pa.field("f2_train_reason", pa.string(), nullable=False),
        pa.field("f2_score_reason", pa.string(), nullable=False),
        pa.field("final_train_reason", pa.string(), nullable=False),
    ]
)

INDEX_COLUMNS: tuple[str, ...] = tuple(INDEX_ARROW_SCHEMA.names)

H4_FEATURE_ARROW_SCHEMA = pa.schema(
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

LABEL_ARROW_SCHEMA = pa.schema(
    [
        pa.field("sample_id", pa.int64()),
        pa.field("target_arrival_delay_min", pa.float64()),
        pa.field("target_delay_change_min", pa.float64()),
        pa.field("destination_reported_at_ist", pa.timestamp("us", tz=IST_TZ_NAME)),
    ]
)

# Repository and Stage A default paths.
ROLE_DIR = Path(__file__).resolve().parent
EXPERIMENT_ROOT = ROLE_DIR.parent
REPO_ROOT = EXPERIMENT_ROOT.parents[2]
DEFAULT_V22_RELEASE_ROOT = REPO_ROOT / "V2.2" / "Release"
DEFAULT_LOCAL_DIR = ROLE_DIR / "local"
DEFAULT_INDEX_PATH = DEFAULT_LOCAL_DIR / "index.parquet"
DEFAULT_SOURCE_MANIFEST_PATH = DEFAULT_LOCAL_DIR / "source_manifest.json"
DEFAULT_STATS_PATH = DEFAULT_LOCAL_DIR / "cohort_stats.json"
DEFAULT_REPORT_PATH = DEFAULT_LOCAL_DIR / "cohort_report.md"
DEFAULT_READY_PATH = DEFAULT_LOCAL_DIR / "COHORTS.ready.json"
DEFAULT_REVIEW_ZIP_PATH = DEFAULT_LOCAL_DIR / "agent_a_review_bundle.zip"

# Original read-only artifacts tracked for provenance and immutability.
ORIGINAL_IMMUTABLE_ARTIFACTS: tuple[str, ...] = (
    "V2.2/Release/column_policy.json",
    "models/historical/artifacts/v1/manifest.json",
    "models/historical/artifacts/v1/L1.parquet",
    "models/historical/artifacts/v1/L2.parquet",
    "models/historical/artifacts/v1/L3.parquet",
    "models/historical/artifacts/v1/L4.parquet",
    "models/historical/artifacts/v1/L5.parquet",
    "models/historical/results/selected_config.json",
    "models/historical/results/run_manifest.json",
    "models/historical/data_preparation/bucket_config.json",
    "models/uncertainty/local/h6_v1/manifest.json",
    "models/uncertainty/local/h6_v1/input_audit.json",
    "models/uncertainty/local/h6_v1/calibrated_u1/u1_distribution_metadata.json",
    "models/uncertainty/local/h6_v1/calibrated_u1/u1_empirical_distributions.npz",
    "models/gradient_boosting/local/evaluation/g1_g4_v1/comparison.parquet",
)

RESIDUAL_IDENTITY_ATOL = 1e-8
DEFAULT_MEMORY_LIMIT = "3GB"
DEFAULT_THREADS = 4


class CohortContractError(ValueError):
    """Raised when any split, ID, schema, chronology, leakage, or hash contract fails."""


def assert_path_allowed(path: Path | str) -> Path:
    """Reject any path that references forbidden splits (test or boundary_quarantine)."""
    p = Path(path)
    parts_lower = {part.lower() for part in p.parts}
    bad = sorted(parts_lower & FORBIDDEN_PATH_TOKENS)
    if bad:
        raise CohortContractError(
            f"Access to forbidden V2.2 split/partition token(s) {bad} is prohibited: {p}"
        )
    resolved = p.resolve()
    resolved_bad = sorted({part.lower() for part in resolved.parts} & FORBIDDEN_PATH_TOKENS)
    if resolved_bad:
        raise CohortContractError(
            f"Resolved path accesses forbidden split token(s) {resolved_bad}: {resolved}"
        )
    return p


def assert_split_allowed(split: str) -> str:
    if not isinstance(split, str) or split not in PERMITTED_SPLITS:
        raise CohortContractError(
            f"Split {split!r} is prohibited. Permitted splits: {PERMITTED_SPLITS}."
        )
    return split


def assert_cohort_allowed(cohort: str) -> str:
    if not isinstance(cohort, str) or cohort not in COHORT_WINDOWS_IST:
        raise CohortContractError(
            f"Unknown cohort {cohort!r}; expected one of {COHORT_NAMES}."
        )
    return cohort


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


def sha256_int64_le(values: np.ndarray | Sequence[int]) -> str:
    """SHA-256 of sorted unique signed int64 little-endian bytes."""
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise CohortContractError(f"Expected 1-D array for int64 hash, got shape {arr.shape}")
    if arr.size == 0:
        return hashlib.sha256(b"").hexdigest()
    if not np.issubdtype(arr.dtype, np.signedinteger) or arr.dtype != np.int64:
        raise CohortContractError(f"Expected canonical signed int64 dtype, got {arr.dtype}")
    unique_sorted = np.unique(arr)
    return hashlib.sha256(unique_sorted.astype("<i8", copy=False).tobytes()).hexdigest()


def sha256_string_set(values: Sequence[str] | pd.Series) -> str:
    """Order-independent SHA-256 of sorted unique UTF-8 strings with length prefixes."""
    unique_sorted = sorted({str(v) for v in values})
    h = hashlib.sha256()
    for s in unique_sorted:
        b = s.encode("utf-8")
        h.update(len(b).to_bytes(8, "little"))
        h.update(b)
    return h.hexdigest()


def parse_ist_timestamp(value: Any, *, field_name: str = "timestamp") -> pd.Timestamp:
    """Require timezone-aware timestamp and convert strictly to Asia/Kolkata."""
    ts = pd.Timestamp(value)
    if pd.isna(ts):
        raise CohortContractError(f"{field_name} is missing/NaT: {value!r}")
    if ts.tzinfo is None:
        raise CohortContractError(
            f"{field_name} must be timezone-aware (naive timestamps rejected): {value!r}"
        )
    return ts.tz_convert(IST_TZ_NAME)


def validate_ist_arrow_column(field: pa.Field, source_label: str) -> None:
    """Assert an Arrow timestamp field is timezone-aware (never naive)."""
    if not pa.types.is_timestamp(field.type):
        raise CohortContractError(
            f"{source_label}.{field.name} must be an Arrow timestamp, got {field.type}"
        )
    if field.type.tz is None or str(field.type.tz).strip() == "":
        raise CohortContractError(
            f"{source_label}.{field.name} has naive timestamp type {field.type}; timezone-aware required."
        )


def validate_int64_arrow_column(field: pa.Field, source_label: str) -> None:
    """Assert an Arrow column is canonical signed int64 BEFORE any casting."""
    if not pa.types.is_int64(field.type):
        raise CohortContractError(
            f"{source_label}.{field.name} must be canonical signed int64 before casting, got {field.type}"
        )


def bucket_array_int8(values: np.ndarray, edges: Sequence[float]) -> np.ndarray:
    """Vectorized lower-inclusive right-insertion bucketing matching bucket_config.json."""
    arr = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise CohortContractError("Cannot bucket non-finite values.")
    edge_arr = np.asarray(edges, dtype=np.float64)
    return np.searchsorted(edge_arr, arr, side="right").astype(np.int8)


def canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    """Serialize JSON deterministically as UTF-8 with trailing newline."""
    return (json.dumps(payload, indent=2, sort_keys=False, ensure_ascii=False) + "\n").encode("utf-8")


def atomic_write_bytes(dest: Path, data: bytes) -> None:
    """Write bytes to a sibling staging file and atomically replace destination."""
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


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def relative_posix(path: Path, base: Path = REPO_ROOT) -> str:
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def schema_to_list(schema: pa.Schema) -> list[dict[str, Any]]:
    return [
        {"name": f.name, "type": str(f.type), "nullable": bool(f.nullable)}
        for f in schema
    ]
