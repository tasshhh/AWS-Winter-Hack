"""Frozen contract constants, schema definitions, path guards, and hashing for Stage C."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROLE = "C"
STAGE = "RESIDUALS"
CONTRACT_VERSION = "H4-REPLAY-C-v1"
RELEASE_NAME = "V2.2"

IST = ZoneInfo("Asia/Kolkata")

# Frozen H4 settings (must be passed explicitly; canonical default min_support is 3).
FROZEN_CONFIG_ID = "H4_s1_k10"
FROZEN_VARIANT = "H4"
FROZEN_MIN_SUPPORT = 1
FROZEN_K = 10.0

# Original reference digests (apply ONLY to original frozen artifacts).
ORIGINAL_H4_MANIFEST_SHA256 = (
    "fe262467bc763770b7e58019a7baf91f545353b569346d51021af1b66d170428"
)
ORIGINAL_COMPARISON_PARQUET_SHA256 = (
    "46c156b77fe237664641aed6a6b3bd8ac0e0599708d6bfd92d1c2fa81843c800"
)
COMPARISON_PARITY_TOL_MIN = 1e-6

# Expected combined replay score population when A's references reconcile.
EXPECTED_COMBINED_ROWS = 1_476_385
EXPECTED_COMBINED_JOURNEYS = 15_496
EXPECTED_FOLD_ROWS: Mapping[str, int] = {
    "F1": 677_745,
    "F2": 798_640,
}
EXPECTED_FOLD_JOURNEYS: Mapping[str, int] = {
    "F1": 7_222,
    "F2": 8_274,
}

# Fixed chronological fold bounds in Asia/Kolkata (midnight boundaries, end exclusive).
FOLD_IDS: tuple[str, ...] = ("F1", "F2")
FOLD_WINDOWS_IST: Mapping[str, Mapping[str, str]] = {
    "F1": {
        "fit_end_exclusive_ist": "2026-01-01T00:00:00+05:30",
        "score_start_inclusive_ist": "2026-01-01T00:00:00+05:30",
        "score_end_exclusive_ist": "2026-01-08T00:00:00+05:30",
    },
    "F2": {
        "fit_start_inclusive_ist": "2025-12-07T00:00:00+05:30",
        "fit_end_exclusive_ist": "2026-01-08T00:00:00+05:30",
        "score_start_inclusive_ist": "2026-01-08T00:00:00+05:30",
        "score_end_exclusive_ist": "2026-01-16T00:00:00+05:30",
    },
}

# Canonical bucket definitions (from models/historical/data_preparation/bucket_config.json).
DELAY_EDGES: tuple[float, ...] = (0.0, 15.0, 30.0, 60.0, 120.0, 240.0)
DURATION_EDGES: tuple[float, ...] = (30.0, 60.0, 120.0, 240.0, 480.0)
DURATION_BUCKET_LABELS: Mapping[int, str] = {
    0: "[0, 30)",
    1: "[30, 60)",
    2: "[60, 120)",
    3: "[120, 240)",
    4: "[240, 480)",
    5: "[480, +inf)",
}

# Strictly permitted splits and forbidden path segments.
PERMITTED_SPLITS: frozenset[str] = frozenset({"train", "validation"})
FORBIDDEN_PATH_TOKENS: frozenset[str] = frozenset({"test", "boundary_quarantine"})

# Canonical 14 feature columns required by HistoricalPredictor.predict_batch.
PREDICTOR_FEATURE_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "journey_id",
    "trigger_id",
    "destination_event_id",
    "train_no",
    "train_type_normalized",
    "current_station_code",
    "destination_station_code",
    "current_delay_min",
    "scheduled_segment_duration_min",
    "current_zone",
    "destination_zone",
    "delay_bucket",
    "duration_bucket",
)

# Columns that must NEVER be passed to the predictor during feature scoring.
PROHIBITED_TARGET_COLUMNS: frozenset[str] = frozenset(
    {
        "actual_delay_min",
        "target_arrival_delay_min",
        "target_delay_change_min",
        "destination_actual_arrival_ist",
        "destination_reported_at_ist",
        "actual_remaining_min",
        "realised_segment_duration_min",
        "actual_dwell_min",
        "residual_min",
        "predicted_delay_min",
        "H4_s1_k10_predicted_delay_min",
        "selected_predicted_delay_min",
        "M0_predicted_delay_min",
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

# Canonical output schema for local/oof.parquet.
OOF_COLUMNS: tuple[str, ...] = (
    "fold_id",
    "model_manifest_sha256",
    "fit_end_exclusive_ist",
    "sample_id",
    "journey_id",
    "train_no",
    "prediction_timestamp_ist",
    "destination_reported_at_ist",
    "scheduled_segment_duration_min",
    "current_delay_min",
    "actual_delay_min",
    "predicted_delay_min",
    "residual_min",
    "predicted_change_min",
    "selected_level",
    "selected_journey_count",
    "levels_used",
    "baseline_fallback",
)

# Reference comparison schema for F2 original H4 and M0 (strictly separate file).
F2_REFERENCE_COLUMNS: tuple[str, ...] = (
    "fold_id",
    "reference_model",
    "model_manifest_sha256",
    "sample_id",
    "journey_id",
    "train_no",
    "prediction_timestamp_ist",
    "destination_reported_at_ist",
    "scheduled_segment_duration_min",
    "current_delay_min",
    "actual_delay_min",
    "predicted_delay_min",
    "residual_min",
    "predicted_change_min",
    "selected_level",
    "selected_journey_count",
    "levels_used",
    "baseline_fallback",
)

# Repository and experiment default paths.
ROLE_DIR = Path(__file__).resolve().parent
EXPERIMENT_ROOT = ROLE_DIR.parent
REPO_ROOT = EXPERIMENT_ROOT.parents[2]
DEFAULT_LOCAL_DIR = ROLE_DIR / "local"
DEFAULT_ORIGINAL_H4_DIR = REPO_ROOT / "models" / "historical" / "artifacts" / "v1"
DEFAULT_COMPARISON_PARQUET = (
    REPO_ROOT
    / "models"
    / "gradient_boosting"
    / "local"
    / "evaluation"
    / "g1_g4_v1"
    / "comparison.parquet"
)
DEFAULT_COHORTS_READY = EXPERIMENT_ROOT / "A" / "local" / "COHORTS.ready.json"
DEFAULT_REPLAY_READY = EXPERIMENT_ROOT / "B" / "local" / "REPLAY.ready.json"

DEFAULT_BATCH_SIZE = 100_000


class ContractViolationError(ValueError):
    """Raised whenever an input, model, temporal, leakage, or output invariant fails."""


def assert_path_allowed(path: Path | str, *, repo_root: Path | None = None) -> Path:
    """Reject any path referencing forbidden splits (test or boundary_quarantine)."""
    p = Path(path)
    parts_lower = {part.lower() for part in p.parts}
    bad = sorted(parts_lower & FORBIDDEN_PATH_TOKENS)
    if bad:
        raise ContractViolationError(
            f"Forbidden split/partition token(s) {bad} in path: {p}"
        )
    if repo_root is not None:
        resolved = p.resolve()
        resolved_parts = {part.lower() for part in resolved.parts}
        bad_resolved = sorted(resolved_parts & FORBIDDEN_PATH_TOKENS)
        if bad_resolved:
            raise ContractViolationError(
                f"Forbidden split/partition token(s) {bad_resolved} in resolved path: {resolved}"
            )
    return p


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


def sha256_int64_set(values: np.ndarray | Sequence[int]) -> str:
    """Order-independent SHA-256 digest of a sorted unique int64 membership set."""
    arr = np.asarray(values, dtype=np.int64)
    if arr.ndim != 1:
        raise ContractViolationError(f"Expected 1-D int64 array, got shape {arr.shape}")
    sorted_unique = np.unique(arr)
    h = hashlib.sha256()
    h.update(sorted_unique.astype("<i8", copy=False).tobytes())
    return h.hexdigest()


def sha256_string_set(values: Sequence[str] | pd.Series) -> str:
    """Order-independent SHA-256 digest of a sorted unique UTF-8 string set."""
    unique_sorted = sorted({str(v) for v in values})
    h = hashlib.sha256()
    for item in unique_sorted:
        b = item.encode("utf-8")
        h.update(len(b).to_bytes(8, "little"))
        h.update(b)
    return h.hexdigest()


def parse_ist_timestamp(value: Any, *, field_name: str = "timestamp") -> pd.Timestamp:
    """Parse a timezone-aware timestamp and convert strictly to Asia/Kolkata.

    Naive timestamps are rejected so timezone assumptions cannot silently drift.
    """
    ts = pd.Timestamp(value)
    if pd.isna(ts):
        raise ContractViolationError(f"{field_name} is missing/NaT: {value!r}")
    if ts.tzinfo is None:
        raise ContractViolationError(
            f"{field_name} must be timezone-aware (no naive timestamps allowed): {value!r}"
        )
    return ts.tz_convert("Asia/Kolkata")


def to_ist_series(series: pd.Series, *, field_name: str) -> pd.Series:
    """Validate and convert a timestamp Series to timezone-aware Asia/Kolkata."""
    if len(series) == 0:
        return pd.Series([], dtype="datetime64[us, Asia/Kolkata]")

    if isinstance(series.dtype, pd.DatetimeTZDtype):
        out = series.dt.tz_convert("Asia/Kolkata")
    elif pd.api.types.is_datetime64_ns_dtype(series.dtype) or pd.api.types.is_datetime64_any_dtype(series.dtype):
        raise ContractViolationError(
            f"{field_name} has naive datetime dtype ({series.dtype}); timezone-aware timestamps required."
        )
    else:
        # String or object timestamps: require explicit timezone info on every non-null element.
        if series.isna().any():
            raise ContractViolationError(f"{field_name} contains null timestamps.")
        parsed_list = [parse_ist_timestamp(v, field_name=field_name) for v in series.tolist()]
        out = pd.Series(parsed_list, index=series.index)

    if out.isna().any():
        raise ContractViolationError(f"{field_name} contains NaT timestamps.")
    return out


def canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    """Deterministic UTF-8 JSON bytes with trailing newline."""
    return (json.dumps(payload, indent=2, sort_keys=False, ensure_ascii=False) + "\n").encode("utf-8")


def atomic_write_bytes(dest: Path, data: bytes) -> None:
    """Write bytes to a sibling staging file and replace atomically."""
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
