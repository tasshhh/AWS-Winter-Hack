"""Historical fallback and shrinkage predictor for Fog Mode Stage 3B (3B-v1).

Loads the frozen L1-L5 lookup artifacts once, validates manifest and
table integrity strictly, performs reusable 5-level lookups, and computes
deterministic predictions for variants M0, H1, H2, H3, and H4.
"""

from __future__ import annotations

import hashlib
import json
import math
from bisect import bisect_right
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

CONTRACT_VERSION = "3B-v1"
RELEASE_NAME = "V2.2"
TRAINING_SPLIT = "train"
EXPECTED_TRAINING_ROWS = 3_108_366

DELAY_EDGES: tuple[float, ...] = (0.0, 15.0, 30.0, 60.0, 120.0, 240.0)
DURATION_EDGES: tuple[float, ...] = (30.0, 60.0, 120.0, 240.0, 480.0)

LEVELS: tuple[str, ...] = ("L1", "L2", "L3", "L4", "L5")

KEYS: dict[str, tuple[str, ...]] = {
    "L1": ("train_no", "current_station_code", "destination_station_code", "delay_bucket"),
    "L2": ("train_no", "current_station_code", "destination_station_code"),
    "L3": ("current_station_code", "destination_station_code", "delay_bucket"),
    "L4": ("train_type_normalized", "duration_bucket", "delay_bucket"),
    "L5": ("duration_bucket", "delay_bucket"),
}

VARIANTS: tuple[str, ...] = ("M0", "H1", "H2", "H3", "H4")
VARIANT_LEVEL_ORDER: dict[str, tuple[str, ...]] = {
    "M0": (),
    "H1": ("L2",),
    "H2": ("L1",),
    "H3": ("L1", "L2", "L3", "L4", "L5"),
    "H4": ("L5", "L4", "L3", "L2", "L1"),
}

DEFAULT_MIN_SUPPORT: int = 3
DEFAULT_K: float = 10.0

ID_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "journey_id",
    "trigger_id",
    "destination_event_id",
)

APPROVED_PREDICTOR_COLUMNS: tuple[str, ...] = (
    "train_no",
    "train_type_normalized",
    "current_station_code",
    "destination_station_code",
    "current_delay_min",
    "scheduled_segment_duration_min",
    "current_zone",
    "destination_zone",
)

DERIVED_BUCKET_COLUMNS: tuple[str, ...] = (
    "delay_bucket",
    "duration_bucket",
)

FEATURE_COLUMNS: tuple[str, ...] = (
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

CATEGORICAL_KEY_COLUMNS: tuple[str, ...] = (
    "train_no",
    "train_type_normalized",
    "current_station_code",
    "destination_station_code",
)

STRING_FEATURE_COLUMNS: tuple[str, ...] = (
    "train_no",
    "train_type_normalized",
    "current_station_code",
    "destination_station_code",
    "current_zone",
    "destination_zone",
)

REQUIRED_SINGLE_PREDICTOR_COLUMNS: tuple[str, ...] = APPROVED_PREDICTOR_COLUMNS

PROHIBITED_COLUMNS: frozenset[str] = frozenset(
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

TABLE_STAT_COLUMNS: tuple[str, ...] = (
    "sample_count",
    "journey_count",
    "median_change",
    "mean_change",
    "q25",
    "q75",
)

LOOKUP_OUTPUT_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "current_delay_min",
    "L1_journey_count",
    "L1_median_change",
    "L2_journey_count",
    "L2_median_change",
    "L3_journey_count",
    "L3_median_change",
    "L4_journey_count",
    "L4_median_change",
    "L5_journey_count",
    "L5_median_change",
)

PREDICTION_OUTPUT_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "variant",
    "min_support",
    "k",
    "predicted_change_min",
    "predicted_delay_min",
    "selected_level",
    "selected_journey_count",
    "levels_used",
    "baseline_fallback",
)

_KEY_LOGICAL_TYPES: dict[str, str] = {
    "train_no": "string",
    "train_type_normalized": "string",
    "current_station_code": "string",
    "destination_station_code": "string",
    "delay_bucket": "int8",
    "duration_bucket": "int8",
}

_STAT_LOGICAL_TYPES: dict[str, str] = {
    "sample_count": "int64",
    "journey_count": "int64",
    "median_change": "float64",
    "mean_change": "float64",
    "q25": "float64",
    "q75": "float64",
}

_INTERNAL_SAMPLE_ID: int = 0
_QUARTILE_TOL: float = 1e-12


def _try_import_shared_bucketing() -> tuple[Any, Any] | None:
    """Attempt to import the shared bucketing helpers if present."""
    candidates = (
        ("models.historical.data_preparation.bucketing", "get_delay_buckets", "get_duration_buckets"),
        ("models.historical.data_preparation.bucketing", "compute_delay_bucket", "compute_duration_bucket"),
    )
    for mod_name, delay_fn, dur_fn in candidates:
        try:
            mod = __import__(mod_name, fromlist=[delay_fn, dur_fn])
            fn_d = getattr(mod, delay_fn, None)
            fn_u = getattr(mod, dur_fn, None)
            if callable(fn_d) and callable(fn_u):
                return fn_d, fn_u
        except Exception:
            continue
    return None


def _bisect_right_array(values: np.ndarray, edges: Sequence[float]) -> np.ndarray:
    """Compute bisect_right bucket codes as int8 for a 1-D finite float64 array."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1-D array for bucketing, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Cannot compute buckets for non-finite values.")
    edge_arr = np.asarray(edges, dtype=np.float64)
    return np.searchsorted(edge_arr, arr, side="right").astype(np.int8)


def compute_delay_bucket(
    values: float | int | np.ndarray | pd.Series,
    edges: Sequence[float] = DELAY_EDGES,
) -> int | np.ndarray:
    """Map current_delay_min to int8 bucket code using bisect_right."""
    if isinstance(values, (pd.Series, np.ndarray)):
        return _bisect_right_array(np.asarray(values, dtype=np.float64), edges)
    if isinstance(values, bool):
        raise ValueError("Boolean value is not valid for current_delay_min.")
    v = float(values)
    if not math.isfinite(v):
        raise ValueError(f"current_delay_min must be finite, got {values!r}")
    return int(bisect_right(edges, v))


def compute_duration_bucket(
    values: float | int | np.ndarray | pd.Series,
    edges: Sequence[float] = DURATION_EDGES,
) -> int | np.ndarray:
    """Map scheduled_segment_duration_min to int8 bucket code using bisect_right."""
    if isinstance(values, (pd.Series, np.ndarray)):
        arr = np.asarray(values, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError("scheduled_segment_duration_min contains non-finite values.")
        if np.any(arr < 0.0):
            raise ValueError("scheduled_segment_duration_min must be non-negative.")
        return _bisect_right_array(arr, edges)
    if isinstance(values, bool):
        raise ValueError("Boolean value is not valid for scheduled_segment_duration_min.")
    v = float(values)
    if not math.isfinite(v):
        raise ValueError(f"scheduled_segment_duration_min must be finite, got {values!r}")
    if v < 0.0:
        raise ValueError(f"scheduled_segment_duration_min must be >= 0, got {v!r}")
    return int(bisect_right(edges, v))


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _arrow_type_matches(arrow_type: pa.DataType, logical_type: str) -> bool:
    """Check whether a PyArrow DataType matches the contract logical type."""
    if logical_type == "int64":
        return pa.types.is_int64(arrow_type)
    if logical_type == "int8":
        return pa.types.is_int8(arrow_type)
    if logical_type == "float64":
        return pa.types.is_float64(arrow_type)
    if logical_type == "string":
        return (
            pa.types.is_string(arrow_type)
            or pa.types.is_large_string(arrow_type)
            or pa.types.is_string_view(arrow_type)
        )
    return False


def _validate_variant(variant: Any) -> str:
    if not isinstance(variant, str) or variant not in VARIANTS:
        raise ValueError(
            f"Unknown variant {variant!r}; expected one of {VARIANTS}."
        )
    return variant


def _validate_min_support(min_support: Any) -> int:
    if isinstance(min_support, (bool, np.bool_)):
        raise ValueError(f"min_support must be a positive integer, not bool ({min_support!r}).")
    if isinstance(min_support, (int, np.integer)):
        val = int(min_support)
    elif isinstance(min_support, (float, np.floating)):
        raise ValueError(
            f"min_support must be a positive integer, not float ({min_support!r})."
        )
    else:
        raise ValueError(f"min_support must be a positive integer, got {type(min_support).__name__}.")
    if val <= 0:
        raise ValueError(f"min_support must be >= 1, got {val}.")
    return val


def _validate_k(k: Any) -> float:
    if isinstance(k, (bool, np.bool_)):
        raise ValueError(f"k must be a positive finite number, not bool ({k!r}).")
    if not isinstance(k, (int, float, np.integer, np.floating)):
        raise ValueError(f"k must be a positive finite number, got {type(k).__name__}.")
    val = float(k)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"k must be positive and finite, got {k!r}.")
    return val


def _normalize_string_value(value: Any, column_name: str) -> str | None:
    """Validate and normalize a single categorical string value (preserving leading zeros)."""
    if value is None or pd.isna(value):
        return None
    if isinstance(value, str):
        if value.strip() == "":
            return None
        return value
    raise ValueError(
        f"Column {column_name!r} requires string or null values, got {type(value).__name__} ({value!r})."
    )


def _normalize_string_series(series: pd.Series, column_name: str) -> pd.Series:
    """Validate and normalize a string column to nullable pandas string dtype.

    Empty or whitespace-only strings are treated as missing categorical keys (NA) so
    they never match an incomplete key, while preserving leading zeros and exact string codes.
    """
    if len(series) == 0:
        return pd.Series([], dtype="string", index=series.index)

    dtype = series.dtype
    if pd.api.types.is_string_dtype(dtype) and dtype != object:
        s = series.astype("string")
        blank_mask = s.str.strip().eq("").fillna(False)
        if blank_mask.any():
            s = s.mask(blank_mask, pd.NA)
        return s

    # Object or mixed dtype: verify every non-null entry is strictly a str
    values = series.tolist()
    normalized: list[str | None] = []
    for item in values:
        if item is None or (isinstance(item, float) and math.isnan(item)) or item is pd.NA:
            normalized.append(None)
        elif isinstance(item, str):
            normalized.append(None if item.strip() == "" else item)
        else:
            raise ValueError(
                f"Column {column_name!r} must contain string or null values, "
                f"found {type(item).__name__} ({item!r})."
            )
    return pd.Series(normalized, dtype="string", index=series.index)


def _validate_int64_series(series: pd.Series, column_name: str) -> np.ndarray:
    """Extract an exact int64 array without float64 precision loss."""
    if len(series) == 0:
        return np.empty(0, dtype=np.int64)
    if pd.api.types.is_bool_dtype(series.dtype):
        raise ValueError(f"Column {column_name!r} must be int64, not boolean.")
    if series.isna().any():
        raise ValueError(f"Column {column_name!r} contains null values.")
    if series.dtype == np.int64:
        return series.to_numpy(dtype=np.int64, copy=False)
    if isinstance(series.dtype, pd.Int64Dtype):
        return series.to_numpy(dtype=np.int64, copy=True)
    if pd.api.types.is_integer_dtype(series.dtype) and not pd.api.types.is_unsigned_integer_dtype(series.dtype):
        return series.to_numpy(dtype=np.int64, copy=True)
    if series.dtype == object:
        out = np.empty(len(series), dtype=np.int64)
        for idx, item in enumerate(series.tolist()):
            if isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, np.integer)):
                raise ValueError(
                    f"Column {column_name!r} must contain int64 integers, "
                    f"got {type(item).__name__} ({item!r})."
                )
            iv = int(item)
            if iv < -(2**63) or iv > (2**63 - 1):
                raise ValueError(f"Column {column_name!r} value {iv} overflows int64.")
            out[idx] = iv
        return out
    raise ValueError(f"Column {column_name!r} must be int64, got dtype {series.dtype}.")


def _validate_int8_bucket_series(series: pd.Series, column_name: str) -> np.ndarray:
    """Extract exact integer bucket codes as int8 without silently truncating floats."""
    if len(series) == 0:
        return np.empty(0, dtype=np.int8)
    if pd.api.types.is_bool_dtype(series.dtype):
        raise ValueError(f"Column {column_name!r} must be integer bucket code, not boolean.")
    if series.isna().any():
        raise ValueError(f"Column {column_name!r} contains null values.")
    if series.dtype == np.int8:
        return series.to_numpy(dtype=np.int8, copy=False)
    if pd.api.types.is_integer_dtype(series.dtype):
        arr = series.to_numpy(dtype=np.int64, copy=False)
        if np.any((arr < -128) | (arr > 127)):
            raise ValueError(f"Column {column_name!r} has out-of-range int8 bucket values.")
        return arr.astype(np.int8)
    raise ValueError(f"Column {column_name!r} must have integer dtype, got {series.dtype}.")


def _validate_float64_series(
    series: pd.Series,
    column_name: str,
    *,
    allow_negative: bool = True,
    allow_null: bool = False,
) -> np.ndarray:
    """Validate and extract a float64 array, rejecting booleans and non-finite values."""
    if len(series) == 0:
        return np.empty(0, dtype=np.float64)
    if pd.api.types.is_bool_dtype(series.dtype):
        raise ValueError(f"Column {column_name!r} must be numeric float64, not boolean.")
    if series.dtype == object:
        for item in series.tolist():
            if isinstance(item, (bool, np.bool_)):
                raise ValueError(f"Column {column_name!r} contains boolean value {item!r}.")
            if item is None or item is pd.NA:
                if not allow_null:
                    raise ValueError(f"Column {column_name!r} contains null values.")
            elif not isinstance(item, (int, float, np.integer, np.floating)):
                raise ValueError(
                    f"Column {column_name!r} must be numeric, got {type(item).__name__} ({item!r})."
                )
    elif not pd.api.types.is_numeric_dtype(series.dtype):
        raise ValueError(f"Column {column_name!r} must be numeric, got dtype {series.dtype}.")

    arr = series.to_numpy(dtype=np.float64, na_value=np.nan)
    if allow_null:
        non_null = arr[~np.isnan(arr)]
        if not np.all(np.isfinite(non_null)):
            raise ValueError(f"Column {column_name!r} contains infinite values.")
        if not allow_negative and np.any(non_null < 0.0):
            raise ValueError(f"Column {column_name!r} contains negative values.")
    else:
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Column {column_name!r} contains NaN or infinite values.")
        if not allow_negative and np.any(arr < 0.0):
            raise ValueError(f"Column {column_name!r} contains negative values.")
    return arr


def _empty_lookup_frame() -> pd.DataFrame:
    data: dict[str, pd.Series] = {
        "sample_id": pd.Series([], dtype="int64"),
        "current_delay_min": pd.Series([], dtype="float64"),
    }
    for level in LEVELS:
        data[f"{level}_journey_count"] = pd.Series([], dtype="int64")
        data[f"{level}_median_change"] = pd.Series([], dtype="float64")
    return pd.DataFrame(data, columns=list(LOOKUP_OUTPUT_COLUMNS))


def _empty_prediction_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "sample_id": pd.Series([], dtype="int64"),
            "variant": pd.Series([], dtype="string"),
            "min_support": pd.Series([], dtype="int64"),
            "k": pd.Series([], dtype="float64"),
            "predicted_change_min": pd.Series([], dtype="float64"),
            "predicted_delay_min": pd.Series([], dtype="float64"),
            "selected_level": pd.Series([], dtype="string"),
            "selected_journey_count": pd.Series([], dtype="int64"),
            "levels_used": pd.Series([], dtype="string"),
            "baseline_fallback": pd.Series([], dtype="bool"),
        },
        columns=list(PREDICTION_OUTPUT_COLUMNS),
    )


def _edge_sequences_equal(actual: Any, expected: Sequence[float]) -> bool:
    if not isinstance(actual, list) or len(actual) != len(expected):
        return False
    for a, e in zip(actual, expected):
        if isinstance(a, bool) or not isinstance(a, (int, float)):
            return False
        if not math.isfinite(float(a)) or float(a) != float(e):
            return False
    return True


def _resolve_model_file(model_dir: Path, rel_path: Any, level: str) -> Path:
    """Resolve a manifest-declared file path and verify it stays strictly within model_dir."""
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise ValueError(f"Manifest entry for {level} has invalid path: {rel_path!r}")
    rel = Path(rel_path)
    if rel.is_absolute():
        raise ValueError(f"Manifest path for {level} must be relative, got {rel_path!r}")
    resolved_dir = model_dir.resolve()
    resolved_file = (resolved_dir / rel).resolve()
    try:
        resolved_file.relative_to(resolved_dir)
    except ValueError as exc:
        raise ValueError(
            f"Manifest path for {level} escapes model_dir: {rel_path!r}"
        ) from exc
    if not resolved_file.is_file():
        raise FileNotFoundError(
            f"Model artifact file for {level} not found at {resolved_file}"
        )
    return resolved_file


class HistoricalPredictor:
    """Frozen-table hierarchical fallback and shrinkage predictor (contract 3B-v1).

    Parameters
    ----------
    model_dir:
        Directory containing ``manifest.json`` and ``L1.parquet`` .. ``L5.parquet``.
    require_production_training_rows:
        When True (default), requires ``manifest["training_rows"] == 3_108_366``.
        Use :meth:`from_fixture` for small synthetic test fixtures.
    """

    def __init__(
        self,
        model_dir: str | Path = "models/historical/artifacts/v1",
        *,
        require_production_training_rows: bool = True,
    ) -> None:
        self._model_dir = Path(model_dir).resolve()
        self._require_production_training_rows = bool(require_production_training_rows)
        self._manifest_path = self._model_dir / "manifest.json"
        if not self._model_dir.is_dir():
            raise FileNotFoundError(f"Model directory does not exist: {self._model_dir}")
        if not self._manifest_path.is_file():
            raise FileNotFoundError(f"Model manifest not found: {self._manifest_path}")

        self._model_sha256: str = sha256_file(self._manifest_path)
        self._manifest: dict[str, Any] = self._load_and_validate_manifest()
        self._delay_edges: tuple[float, ...] = tuple(
            float(x) for x in self._manifest["delay_edges"]
        )
        self._duration_edges: tuple[float, ...] = tuple(
            float(x) for x in self._manifest["duration_edges"]
        )
        self._tables: dict[str, pd.DataFrame] = {}
        self._lookup_frames: dict[str, pd.DataFrame] = {}
        self._single_indexes: dict[str, dict[tuple[Any, ...], tuple[int, float]]] = {}
        self._load_and_validate_tables()

        shared_bucketing = _try_import_shared_bucketing()
        self._shared_delay_bucket = shared_bucketing[0] if shared_bucketing else None
        self._shared_duration_bucket = shared_bucketing[1] if shared_bucketing else None

    @classmethod
    def from_fixture(cls, model_dir: str | Path) -> "HistoricalPredictor":
        """Isolated loader for synthetic test fixtures (skips 3,108,366 row-count gate).

        All schema, SHA-256, path-containment, uniqueness, count, finiteness, and
        quartile integrity checks remain strictly enforced.
        """
        return cls(model_dir=model_dir, require_production_training_rows=False)

    @property
    def model_dir(self) -> Path:
        return self._model_dir

    @property
    def manifest_path(self) -> Path:
        return self._manifest_path

    @property
    def model_identity(self) -> str:
        """SHA-256 hex digest of manifest.json (the canonical 3B-v1 model identity)."""
        return self._model_sha256

    @property
    def manifest(self) -> dict[str, Any]:
        """Shallow copy of the validated manifest metadata."""
        return json.loads(json.dumps(self._manifest))

    @property
    def delay_edges(self) -> tuple[float, ...]:
        return self._delay_edges

    @property
    def duration_edges(self) -> tuple[float, ...]:
        return self._duration_edges

    @property
    def table_row_counts(self) -> dict[str, int]:
        return {level: len(self._tables[level]) for level in LEVELS}

    def _load_and_validate_manifest(self) -> dict[str, Any]:
        try:
            raw_text = self._manifest_path.read_text(encoding="utf-8")
            manifest = json.loads(raw_text)
        except Exception as exc:
            raise ValueError(
                f"Failed to parse manifest JSON at {self._manifest_path}: {exc}"
            ) from exc

        if not isinstance(manifest, dict):
            raise ValueError("Manifest JSON root must be an object.")

        required_fields = (
            "contract_version",
            "release",
            "split",
            "training_rows",
            "keys",
            "delay_edges",
            "duration_edges",
            "files",
        )
        missing = [f for f in required_fields if f not in manifest]
        if missing:
            raise ValueError(f"Manifest is missing required fields: {missing}")

        if manifest["contract_version"] != CONTRACT_VERSION:
            raise ValueError(
                f"Incompatible contract_version: expected {CONTRACT_VERSION!r}, "
                f"got {manifest['contract_version']!r}"
            )
        if manifest["release"] != RELEASE_NAME:
            raise ValueError(
                f"Incompatible release: expected {RELEASE_NAME!r}, "
                f"got {manifest['release']!r}"
            )
        if manifest["split"] != TRAINING_SPLIT:
            raise ValueError(
                f"Incompatible split: expected {TRAINING_SPLIT!r}, "
                f"got {manifest['split']!r}"
            )

        training_rows = manifest["training_rows"]
        if isinstance(training_rows, bool) or not isinstance(training_rows, int):
            raise ValueError(
                f"Manifest training_rows must be an integer, got {training_rows!r}"
            )
        if training_rows <= 0:
            raise ValueError(
                f"Manifest training_rows must be positive, got {training_rows}"
            )
        if (
            self._require_production_training_rows
            and training_rows != EXPECTED_TRAINING_ROWS
        ):
            raise ValueError(
                f"Production model requires training_rows == {EXPECTED_TRAINING_ROWS}, "
                f"got {training_rows}. Use HistoricalPredictor.from_fixture() for synthetic fixtures."
            )

        keys = manifest["keys"]
        if not isinstance(keys, dict) or set(keys.keys()) != set(LEVELS):
            raise ValueError(
                f"Manifest keys must define exactly {LEVELS}, got {keys!r}"
            )
        for level in LEVELS:
            if not isinstance(keys[level], list) or tuple(keys[level]) != KEYS[level]:
                raise ValueError(
                    f"Manifest keys for {level} mismatch: expected {list(KEYS[level])}, "
                    f"got {keys[level]!r}"
                )

        if not _edge_sequences_equal(manifest["delay_edges"], DELAY_EDGES):
            raise ValueError(
                f"Manifest delay_edges mismatch: expected {list(DELAY_EDGES)}, "
                f"got {manifest['delay_edges']!r}"
            )
        if not _edge_sequences_equal(manifest["duration_edges"], DURATION_EDGES):
            raise ValueError(
                f"Manifest duration_edges mismatch: expected {list(DURATION_EDGES)}, "
                f"got {manifest['duration_edges']!r}"
            )

        files = manifest["files"]
        if not isinstance(files, dict) or set(files.keys()) != set(LEVELS):
            raise ValueError(
                f"Manifest files must define exactly {LEVELS}, got {files!r}"
            )

        return manifest

    def _load_and_validate_tables(self) -> None:
        training_rows: int = self._manifest["training_rows"]
        files_meta: dict[str, Any] = self._manifest["files"]

        for level in LEVELS:
            meta = files_meta[level]
            if not isinstance(meta, dict):
                raise ValueError(f"Manifest files[{level!r}] must be an object.")
            for req in ("path", "rows", "sha256"):
                if req not in meta:
                    raise ValueError(f"Manifest files[{level!r}] missing {req!r}.")

            expected_rows = meta["rows"]
            if isinstance(expected_rows, bool) or not isinstance(expected_rows, int) or expected_rows < 0:
                raise ValueError(
                    f"Manifest files[{level!r}].rows must be a non-negative integer, got {expected_rows!r}"
                )
            expected_sha = meta["sha256"]
            if not isinstance(expected_sha, str) or len(expected_sha) != 64:
                raise ValueError(
                    f"Manifest files[{level!r}].sha256 must be a 64-char hex digest, got {expected_sha!r}"
                )
            try:
                int(expected_sha, 16)
            except ValueError as exc:
                raise ValueError(
                    f"Manifest files[{level!r}].sha256 is not valid hexadecimal: {expected_sha!r}"
                ) from exc

            file_path = _resolve_model_file(self._model_dir, meta["path"], level)
            actual_sha = sha256_file(file_path)
            if actual_sha.lower() != expected_sha.lower():
                raise ValueError(
                    f"SHA-256 mismatch for {level} ({file_path.name}): "
                    f"expected {expected_sha}, got {actual_sha}"
                )

            try:
                arrow_table = pq.read_table(file_path)
            except Exception as exc:
                raise ValueError(
                    f"Failed to read Parquet file for {level} at {file_path}: {exc}"
                ) from exc

            if arrow_table.num_rows != expected_rows:
                raise ValueError(
                    f"Row count mismatch for {level}: manifest says {expected_rows}, "
                    f"file has {arrow_table.num_rows}"
                )

            expected_cols = list(KEYS[level]) + list(TABLE_STAT_COLUMNS)
            actual_cols = list(arrow_table.column_names)
            if actual_cols != expected_cols:
                raise ValueError(
                    f"Schema column mismatch for {level}: expected {expected_cols}, "
                    f"got {actual_cols}"
                )

            for col in expected_cols:
                logical = _KEY_LOGICAL_TYPES.get(col) or _STAT_LOGICAL_TYPES[col]
                field_type = arrow_table.schema.field(col).type
                if not _arrow_type_matches(field_type, logical):
                    raise ValueError(
                        f"Schema type mismatch for {level}.{col}: expected {logical}, "
                        f"got Arrow type {field_type}"
                    )

            df = arrow_table.to_pandas()
            self._validate_table_contents(level, df, training_rows)
            self._tables[level] = df

            key_cols = list(KEYS[level])
            lookup_df = df[key_cols + ["journey_count", "median_change"]].copy()
            lookup_df = lookup_df.rename(
                columns={
                    "journey_count": f"{level}_journey_count",
                    "median_change": f"{level}_median_change",
                }
            )
            self._lookup_frames[level] = lookup_df
            self._single_indexes[level] = self._build_single_index(level, df)

    def _validate_table_contents(
        self, level: str, df: pd.DataFrame, training_rows: int
    ) -> None:
        key_cols = list(KEYS[level])
        # Normalize string key columns and verify complete non-null keys
        for col in key_cols:
            if _KEY_LOGICAL_TYPES[col] == "string":
                s = _normalize_string_series(df[col], f"{level}.{col}")
                if s.isna().any():
                    raise ValueError(
                        f"Table {level} contains null or empty key values in column {col!r}."
                    )
                df[col] = s
            else:
                arr = _validate_int8_bucket_series(df[col], f"{level}.{col}")
                max_code = len(self._delay_edges) if col == "delay_bucket" else len(self._duration_edges)
                if np.any((arr < 0) | (arr > max_code)):
                    raise ValueError(
                        f"Table {level} has out-of-range bucket code in {col!r} (valid 0..{max_code})."
                    )
                df[col] = pd.Series(arr, dtype="int8", index=df.index)

        if len(df) > 0 and df.duplicated(subset=key_cols).any():
            dup_count = int(df.duplicated(subset=key_cols).sum())
            raise ValueError(
                f"Table {level} contains {dup_count} duplicate group key(s) on {key_cols}."
            )

        sample_counts = _validate_int64_series(df["sample_count"], f"{level}.sample_count")
        journey_counts = _validate_int64_series(df["journey_count"], f"{level}.journey_count")
        if np.any(sample_counts <= 0):
            raise ValueError(f"Table {level} has non-positive sample_count values.")
        if np.any(journey_counts <= 0):
            raise ValueError(f"Table {level} has non-positive journey_count values.")
        if np.any(journey_counts > sample_counts):
            raise ValueError(
                f"Table {level} has journey_count > sample_count, which is impossible."
            )
        if int(sample_counts.sum()) > training_rows:
            raise ValueError(
                f"Table {level} sample_count sum ({int(sample_counts.sum())}) exceeds "
                f"manifest training_rows ({training_rows})."
            )

        median_arr = _validate_float64_series(df["median_change"], f"{level}.median_change")
        mean_arr = _validate_float64_series(df["mean_change"], f"{level}.mean_change")
        q25_arr = _validate_float64_series(df["q25"], f"{level}.q25")
        q75_arr = _validate_float64_series(df["q75"], f"{level}.q75")

        if np.any(q25_arr > median_arr + _QUARTILE_TOL):
            raise ValueError(f"Table {level} has inconsistent quartiles: q25 > median_change.")
        if np.any(median_arr > q75_arr + _QUARTILE_TOL):
            raise ValueError(f"Table {level} has inconsistent quartiles: median_change > q75.")
        if np.any(q25_arr > q75_arr + _QUARTILE_TOL):
            raise ValueError(f"Table {level} has inconsistent quartiles: q25 > q75.")

        # Ensure canonical dtypes on stored dataframe
        df["sample_count"] = pd.Series(sample_counts, dtype="int64", index=df.index)
        df["journey_count"] = pd.Series(journey_counts, dtype="int64", index=df.index)
        df["median_change"] = pd.Series(median_arr, dtype="float64", index=df.index)
        df["mean_change"] = pd.Series(mean_arr, dtype="float64", index=df.index)
        df["q25"] = pd.Series(q25_arr, dtype="float64", index=df.index)
        df["q75"] = pd.Series(q75_arr, dtype="float64", index=df.index)

    @staticmethod
    def _build_single_index(
        level: str, df: pd.DataFrame
    ) -> dict[tuple[Any, ...], tuple[int, float]]:
        key_cols = KEYS[level]
        if len(df) == 0:
            return {}
        col_lists = [
            df[col].tolist() if _KEY_LOGICAL_TYPES[col] == "string" else df[col].astype(int).tolist()
            for col in key_cols
        ]
        j_list = df["journey_count"].tolist()
        m_list = df["median_change"].tolist()
        index: dict[tuple[Any, ...], tuple[int, float]] = {}
        for idx in range(len(df)):
            key = tuple(col_list[idx] for col_list in col_lists)
            index[key] = (int(j_list[idx]), float(m_list[idx]))
        return index

    def _derive_delay_buckets(self, values: np.ndarray) -> np.ndarray:
        if self._shared_delay_bucket is not None:
            try:
                res = np.asarray(self._shared_delay_bucket(values), dtype=np.int8)
                expected = _bisect_right_array(values, self._delay_edges)
                if res.shape == expected.shape and np.array_equal(res, expected):
                    return res
            except Exception:
                pass
        return _bisect_right_array(values, self._delay_edges)

    def _derive_duration_buckets(self, values: np.ndarray) -> np.ndarray:
        if self._shared_duration_bucket is not None:
            try:
                res = np.asarray(self._shared_duration_bucket(values), dtype=np.int8)
                expected = _bisect_right_array(values, self._duration_edges)
                if res.shape == expected.shape and np.array_equal(res, expected):
                    return res
            except Exception:
                pass
        return _bisect_right_array(values, self._duration_edges)

    def _validate_and_prepare_batch_features(self, features: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(features, pd.DataFrame):
            raise TypeError(
                f"features must be a pandas DataFrame, got {type(features).__name__}."
            )

        cols = list(features.columns)
        if len(cols) != len(set(cols)):
            raise ValueError("features DataFrame contains duplicate column names.")

        prohibited_found = sorted(set(cols) & PROHIBITED_COLUMNS)
        if prohibited_found:
            raise ValueError(
                f"Prohibited target or audit columns found in features: {prohibited_found}"
            )

        allowed_cols = set(FEATURE_COLUMNS)
        unexpected = sorted(set(cols) - allowed_cols)
        if unexpected:
            raise ValueError(
                f"Unexpected or disallowed columns found in features: {unexpected}"
            )

        required_cols = set(FEATURE_COLUMNS)
        missing = sorted(required_cols - set(cols))
        if missing:
            raise ValueError(
                f"features DataFrame is missing required columns: {missing}"
            )

        n_rows = len(features)
        if n_rows == 0:
            # Still check that column dtypes are not blatantly invalid where non-empty checks don't apply
            return pd.DataFrame(
                {
                    "sample_id": pd.Series([], dtype="int64"),
                    "train_no": pd.Series([], dtype="string"),
                    "train_type_normalized": pd.Series([], dtype="string"),
                    "current_station_code": pd.Series([], dtype="string"),
                    "destination_station_code": pd.Series([], dtype="string"),
                    "current_delay_min": pd.Series([], dtype="float64"),
                    "scheduled_segment_duration_min": pd.Series([], dtype="float64"),
                    "delay_bucket": pd.Series([], dtype="int8"),
                    "duration_bucket": pd.Series([], dtype="int8"),
                }
            )

        sample_ids = _validate_int64_series(features["sample_id"], "sample_id")
        if len(np.unique(sample_ids)) != n_rows:
            raise ValueError("features['sample_id'] must contain unique values.")

        # Validate the remaining 64-bit IDs for contract integrity (never used for estimation)
        for id_col in ("journey_id", "trigger_id", "destination_event_id"):
            _validate_int64_series(features[id_col], id_col)

        current_delay = _validate_float64_series(
            features["current_delay_min"], "current_delay_min", allow_negative=True
        )
        scheduled_duration = _validate_float64_series(
            features["scheduled_segment_duration_min"],
            "scheduled_segment_duration_min",
            allow_negative=False,
        )

        delay_bucket = _validate_int8_bucket_series(features["delay_bucket"], "delay_bucket")
        duration_bucket = _validate_int8_bucket_series(
            features["duration_bucket"], "duration_bucket"
        )

        expected_delay_bucket = self._derive_delay_buckets(current_delay)
        if not np.array_equal(delay_bucket, expected_delay_bucket):
            mismatch_idx = int(np.flatnonzero(delay_bucket != expected_delay_bucket)[0])
            raise ValueError(
                f"delay_bucket mismatch at row {mismatch_idx}: "
                f"current_delay_min={current_delay[mismatch_idx]!r} gives "
                f"expected bucket {int(expected_delay_bucket[mismatch_idx])}, "
                f"got {int(delay_bucket[mismatch_idx])}."
            )

        expected_duration_bucket = self._derive_duration_buckets(scheduled_duration)
        if not np.array_equal(duration_bucket, expected_duration_bucket):
            mismatch_idx = int(np.flatnonzero(duration_bucket != expected_duration_bucket)[0])
            raise ValueError(
                f"duration_bucket mismatch at row {mismatch_idx}: "
                f"scheduled_segment_duration_min={scheduled_duration[mismatch_idx]!r} gives "
                f"expected bucket {int(expected_duration_bucket[mismatch_idx])}, "
                f"got {int(duration_bucket[mismatch_idx])}."
            )

        # Normalize string columns (validate zones too so bad types fail loudly)
        _normalize_string_series(features["current_zone"], "current_zone")
        _normalize_string_series(features["destination_zone"], "destination_zone")

        work = pd.DataFrame(
            {
                "_row_pos": np.arange(n_rows, dtype=np.int64),
                "sample_id": pd.Series(sample_ids, dtype="int64"),
                "train_no": _normalize_string_series(features["train_no"], "train_no").reset_index(drop=True),
                "train_type_normalized": _normalize_string_series(
                    features["train_type_normalized"], "train_type_normalized"
                ).reset_index(drop=True),
                "current_station_code": _normalize_string_series(
                    features["current_station_code"], "current_station_code"
                ).reset_index(drop=True),
                "destination_station_code": _normalize_string_series(
                    features["destination_station_code"], "destination_station_code"
                ).reset_index(drop=True),
                "current_delay_min": pd.Series(current_delay, dtype="float64"),
                "delay_bucket": pd.Series(delay_bucket, dtype="int8"),
                "duration_bucket": pd.Series(duration_bucket, dtype="int8"),
            }
        )
        return work

    def lookup_batch(self, features: pd.DataFrame) -> pd.DataFrame:
        """Join prepared features against L1-L5 lookup tables in input order.

        Returns a DataFrame with columns:
        ``sample_id``, ``current_delay_min``, ``L1_journey_count``, ``L1_median_change``,
        ..., ``L5_journey_count``, ``L5_median_change``.
        Absent groups or rows with missing categorical keys for a level receive
        ``journey_count = 0`` and ``median_change = NaN``.
        """
        work = self._validate_and_prepare_batch_features(features)
        n_rows = len(work)
        if n_rows == 0:
            return _empty_lookup_frame()

        original_sample_ids = work["sample_id"].to_numpy(dtype=np.int64, copy=True)

        for level in LEVELS:
            key_cols = list(KEYS[level])
            lookup_df = self._lookup_frames[level]
            jc_col = f"{level}_journey_count"
            mc_col = f"{level}_median_change"

            # Identify rows with complete non-null keys for this level.
            # Never match nulls to nulls.
            complete_mask = np.ones(n_rows, dtype=bool)
            for col in key_cols:
                if _KEY_LOGICAL_TYPES[col] == "string":
                    complete_mask &= work[col].notna().to_numpy(dtype=bool)

            jc_out = np.zeros(n_rows, dtype=np.int64)
            mc_out = np.full(n_rows, np.nan, dtype=np.float64)

            if complete_mask.any() and len(lookup_df) > 0:
                valid_positions = np.flatnonzero(complete_mask)
                sub = work.iloc[valid_positions][["_row_pos"] + key_cols]
                merged = sub.merge(
                    lookup_df,
                    on=key_cols,
                    how="left",
                    sort=False,
                    validate="many_to_one",
                )
                if len(merged) != len(sub):
                    raise RuntimeError(
                        f"Left join on {level} changed row count from {len(sub)} to {len(merged)}."
                    )
                if not np.array_equal(
                    merged["_row_pos"].to_numpy(dtype=np.int64),
                    valid_positions,
                ):
                    merged = merged.sort_values("_row_pos", kind="mergesort")

                matched = merged[jc_col].notna().to_numpy(dtype=bool)
                if matched.any():
                    matched_pos = valid_positions[matched]
                    jc_out[matched_pos] = (
                        merged.loc[matched, jc_col].to_numpy(dtype=np.int64)
                    )
                    mc_out[matched_pos] = (
                        merged.loc[matched, mc_col].to_numpy(dtype=np.float64)
                    )

            work[jc_col] = pd.Series(jc_out, dtype="int64")
            work[mc_col] = pd.Series(mc_out, dtype="float64")

        if len(work) != n_rows or not np.array_equal(
            work["sample_id"].to_numpy(dtype=np.int64), original_sample_ids
        ):
            raise RuntimeError("Lookup step failed row-count or sample_id preservation check.")

        result = work[list(LOOKUP_OUTPUT_COLUMNS)].copy()
        return result

    def _validate_lookups_frame(self, lookups: pd.DataFrame) -> tuple[
        np.ndarray,
        np.ndarray,
        dict[str, np.ndarray],
        dict[str, np.ndarray],
    ]:
        if not isinstance(lookups, pd.DataFrame):
            raise TypeError(
                f"lookups must be a pandas DataFrame, got {type(lookups).__name__}."
            )
        cols = list(lookups.columns)
        if len(cols) != len(set(cols)):
            raise ValueError("lookups DataFrame contains duplicate column names.")
        prohibited = sorted(set(cols) & PROHIBITED_COLUMNS)
        if prohibited:
            raise ValueError(f"Prohibited columns present in lookups: {prohibited}")

        missing = [c for c in LOOKUP_OUTPUT_COLUMNS if c not in cols]
        if missing:
            raise ValueError(f"lookups DataFrame is missing required columns: {missing}")

        n_rows = len(lookups)
        if n_rows == 0:
            return (
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.float64),
                {level: np.empty(0, dtype=np.int64) for level in LEVELS},
                {level: np.empty(0, dtype=np.float64) for level in LEVELS},
            )

        sample_ids = _validate_int64_series(lookups["sample_id"], "sample_id")
        if len(np.unique(sample_ids)) != n_rows:
            raise ValueError("lookups['sample_id'] must contain unique values.")

        current_delay = _validate_float64_series(
            lookups["current_delay_min"], "current_delay_min", allow_negative=True
        )

        counts: dict[str, np.ndarray] = {}
        medians: dict[str, np.ndarray] = {}
        for level in LEVELS:
            jc_col = f"{level}_journey_count"
            mc_col = f"{level}_median_change"
            jc = _validate_int64_series(lookups[jc_col], jc_col)
            if np.any(jc < 0):
                raise ValueError(f"lookups[{jc_col!r}] contains negative journey counts.")
            mc = _validate_float64_series(
                lookups[mc_col], mc_col, allow_negative=True, allow_null=True
            )
            positive_mask = jc > 0
            if np.any(positive_mask & np.isnan(mc)):
                raise ValueError(
                    f"lookups[{mc_col!r}] has null median_change where {jc_col} > 0."
                )
            counts[level] = jc
            medians[level] = mc

        return sample_ids, current_delay, counts, medians

    def predict_from_lookups(
        self,
        lookups: pd.DataFrame,
        variant: str = "H4",
        min_support: int = DEFAULT_MIN_SUPPORT,
        k: float = DEFAULT_K,
    ) -> pd.DataFrame:
        """Compute predictions from a pre-joined lookup table produced by :meth:`lookup_batch`."""
        variant_val = _validate_variant(variant)
        min_support_val = _validate_min_support(min_support)
        k_val = _validate_k(k)

        sample_ids, current_delay, counts, medians = self._validate_lookups_frame(lookups)
        n_rows = len(sample_ids)
        if n_rows == 0:
            return _empty_prediction_frame()

        pred_change = np.zeros(n_rows, dtype=np.float64)
        selected_level = np.full(n_rows, "baseline", dtype=object)
        selected_jc = np.zeros(n_rows, dtype=np.int64)
        baseline_fallback = np.ones(n_rows, dtype=bool)
        levels_used = np.full(n_rows, "", dtype=object)

        if variant_val == "M0":
            pass
        elif variant_val in ("H1", "H2", "H3"):
            unresolved = np.ones(n_rows, dtype=bool)
            for level in VARIANT_LEVEL_ORDER[variant_val]:
                n_arr = counts[level]
                m_arr = medians[level]
                take = unresolved & (n_arr >= min_support_val)
                if np.any(take):
                    pred_change[take] = m_arr[take]
                    selected_level[take] = level
                    selected_jc[take] = n_arr[take]
                    levels_used[take] = level
                    baseline_fallback[take] = False
                    unresolved[take] = False
                    if not np.any(unresolved):
                        break
        elif variant_val == "H4":
            # Blend from broadest (L5) to most specific (L1):
            # w = n / (n + k), c = w * median_change + (1 - w) * c
            level_mask_bits = np.zeros(n_rows, dtype=np.uint8)
            for bit_idx, level in enumerate(VARIANT_LEVEL_ORDER["H4"]):
                n_arr = counts[level]
                m_arr = medians[level]
                active = n_arr >= min_support_val
                if np.any(active):
                    n_f = n_arr[active].astype(np.float64)
                    w = n_f / (n_f + k_val)
                    pred_change[active] = (
                        w * m_arr[active] + (1.0 - w) * pred_change[active]
                    )
                    selected_level[active] = level
                    selected_jc[active] = n_arr[active]
                    baseline_fallback[active] = False
                    level_mask_bits[active] |= np.uint8(1 << bit_idx)

            # Map the 32 possible 5-bit combinations to comma-separated levels_used strings
            order_h4 = VARIANT_LEVEL_ORDER["H4"]
            bit_to_str = np.array(
                [
                    ",".join(
                        order_h4[b] for b in range(len(order_h4)) if (mask & (1 << b))
                    )
                    for mask in range(1 << len(order_h4))
                ],
                dtype=object,
            )
            levels_used = bit_to_str[level_mask_bits]

        pred_delay = current_delay + pred_change

        return pd.DataFrame(
            {
                "sample_id": pd.Series(sample_ids, dtype="int64"),
                "variant": pd.Series([variant_val] * n_rows, dtype="string"),
                "min_support": pd.Series(
                    np.full(n_rows, min_support_val, dtype=np.int64), dtype="int64"
                ),
                "k": pd.Series(np.full(n_rows, k_val, dtype=np.float64), dtype="float64"),
                "predicted_change_min": pd.Series(pred_change, dtype="float64"),
                "predicted_delay_min": pd.Series(pred_delay, dtype="float64"),
                "selected_level": pd.Series(selected_level, dtype="string"),
                "selected_journey_count": pd.Series(selected_jc, dtype="int64"),
                "levels_used": pd.Series(levels_used, dtype="string"),
                "baseline_fallback": pd.Series(baseline_fallback, dtype="bool"),
            },
            columns=list(PREDICTION_OUTPUT_COLUMNS),
        )

    def predict_batch(
        self,
        features: pd.DataFrame,
        variant: str = "H4",
        min_support: int = DEFAULT_MIN_SUPPORT,
        k: float = DEFAULT_K,
    ) -> pd.DataFrame:
        """Predict destination arrival delays for a batch of prepared feature rows."""
        _validate_variant(variant)
        _validate_min_support(min_support)
        _validate_k(k)
        lookups = self.lookup_batch(features)
        return self.predict_from_lookups(
            lookups, variant=variant, min_support=min_support, k=k
        )

    def predict_one(
        self,
        features: Mapping[str, Any] | pd.Series | pd.DataFrame,
        variant: str = "H4",
        min_support: int = DEFAULT_MIN_SUPPORT,
        k: float = DEFAULT_K,
    ) -> dict[str, Any]:
        """Predict for a single prepared record or an 8-predictor raw request.

        Accepts either:
        - A mapping / Series / 1-row DataFrame containing the 14 prepared feature columns.
        - A mapping / Series / 1-row DataFrame containing the 8 approved predictors
          (``train_no``, ``train_type_normalized``, ``current_station_code``,
          ``destination_station_code``, ``current_delay_min``,
          ``scheduled_segment_duration_min``, ``current_zone``, ``destination_zone``),
          with optional ``sample_id``, ``delay_bucket``, and ``duration_bucket``.
          When ``sample_id`` is omitted, any internal temporary ID is stripped and
          ``sample_id`` is omitted from the returned dict (or preserved if supplied).
        """
        variant_val = _validate_variant(variant)
        min_support_val = _validate_min_support(min_support)
        k_val = _validate_k(k)

        if isinstance(features, pd.DataFrame):
            if len(features) != 1:
                raise ValueError(
                    f"predict_one requires a single-row DataFrame, got {len(features)} rows."
                )
            record = {col: features.iloc[0][col] for col in features.columns}
        elif isinstance(features, pd.Series):
            record = features.to_dict()
        elif isinstance(features, Mapping):
            record = dict(features)
        else:
            raise TypeError(
                "predict_one expects a Mapping, pandas Series, or 1-row DataFrame, "
                f"got {type(features).__name__}."
            )

        keys_set = set(record.keys())
        prohibited = sorted(keys_set & PROHIBITED_COLUMNS)
        if prohibited:
            raise ValueError(
                f"Prohibited target or audit fields found in request: {prohibited}"
            )
        unexpected = sorted(keys_set - set(FEATURE_COLUMNS))
        if unexpected:
            raise ValueError(f"Unexpected fields found in request: {unexpected}")

        missing_core = sorted(set(REQUIRED_SINGLE_PREDICTOR_COLUMNS) - keys_set)
        if missing_core:
            raise ValueError(
                f"Single request is missing required predictor fields: {missing_core}"
            )

        # Validate IDs if present
        has_sample_id = "sample_id" in record
        sample_id_val: int = _INTERNAL_SAMPLE_ID
        for id_col in ID_COLUMNS:
            if id_col in record:
                raw_id = record[id_col]
                if isinstance(raw_id, (bool, np.bool_)) or not isinstance(
                    raw_id, (int, np.integer)
                ):
                    raise ValueError(
                        f"Field {id_col!r} must be an int64 integer, got {raw_id!r}."
                    )
                iv = int(raw_id)
                if iv < -(2**63) or iv > (2**63 - 1):
                    raise ValueError(f"Field {id_col!r} overflows int64: {iv}")
                if id_col == "sample_id":
                    sample_id_val = iv

        # Validate numeric predictors
        raw_delay = record["current_delay_min"]
        if isinstance(raw_delay, (bool, np.bool_)) or not isinstance(
            raw_delay, (int, float, np.integer, np.floating)
        ):
            raise ValueError(
                f"current_delay_min must be a finite number, got {raw_delay!r}."
            )
        current_delay = float(raw_delay)
        if not math.isfinite(current_delay):
            raise ValueError(
                f"current_delay_min must be finite, got {raw_delay!r}."
            )

        raw_duration = record["scheduled_segment_duration_min"]
        if isinstance(raw_duration, (bool, np.bool_)) or not isinstance(
            raw_duration, (int, float, np.integer, np.floating)
        ):
            raise ValueError(
                f"scheduled_segment_duration_min must be a finite non-negative number, got {raw_duration!r}."
            )
        scheduled_duration = float(raw_duration)
        if not math.isfinite(scheduled_duration) or scheduled_duration < 0.0:
            raise ValueError(
                f"scheduled_segment_duration_min must be finite and >= 0, got {raw_duration!r}."
            )

        # Derive or verify buckets
        expected_delay_b = int(
            self._derive_delay_buckets(np.array([current_delay], dtype=np.float64))[0]
        )
        expected_dur_b = int(
            self._derive_duration_buckets(np.array([scheduled_duration], dtype=np.float64))[0]
        )

        if "delay_bucket" in record:
            raw_db = record["delay_bucket"]
            if isinstance(raw_db, (bool, np.bool_)) or not isinstance(
                raw_db, (int, np.integer)
            ):
                raise ValueError(f"delay_bucket must be an integer, got {raw_db!r}.")
            if int(raw_db) != expected_delay_b:
                raise ValueError(
                    f"delay_bucket mismatch: current_delay_min={current_delay!r} "
                    f"expects {expected_delay_b}, got {int(raw_db)}."
                )
        if "duration_bucket" in record:
            raw_ub = record["duration_bucket"]
            if isinstance(raw_ub, (bool, np.bool_)) or not isinstance(
                raw_ub, (int, np.integer)
            ):
                raise ValueError(f"duration_bucket must be an integer, got {raw_ub!r}.")
            if int(raw_ub) != expected_dur_b:
                raise ValueError(
                    f"duration_bucket mismatch: scheduled_segment_duration_min={scheduled_duration!r} "
                    f"expects {expected_dur_b}, got {int(raw_ub)}."
                )

        # Normalize string predictors
        train_no = _normalize_string_value(record["train_no"], "train_no")
        train_type = _normalize_string_value(
            record["train_type_normalized"], "train_type_normalized"
        )
        curr_stn = _normalize_string_value(
            record["current_station_code"], "current_station_code"
        )
        dest_stn = _normalize_string_value(
            record["destination_station_code"], "destination_station_code"
        )
        _normalize_string_value(record["current_zone"], "current_zone")
        _normalize_string_value(record["destination_zone"], "destination_zone")

        field_values: dict[str, Any] = {
            "train_no": train_no,
            "train_type_normalized": train_type,
            "current_station_code": curr_stn,
            "destination_station_code": dest_stn,
            "delay_bucket": expected_delay_b,
            "duration_bucket": expected_dur_b,
        }

        correction = 0.0
        used: list[str] = []
        selected_jc = 0

        for level in VARIANT_LEVEL_ORDER[variant_val]:
            key_cols = KEYS[level]
            key_tuple = tuple(field_values[c] for c in key_cols)
            if any(v is None for v in key_tuple):
                continue
            stat = self._single_indexes[level].get(key_tuple)
            if stat is None:
                continue
            n_j, med = stat
            if n_j < min_support_val:
                continue
            used.append(level)
            selected_jc = n_j
            if variant_val != "H4":
                correction = med
                break
            w = n_j / (n_j + k_val)
            correction = w * med + (1.0 - w) * correction

        chosen = used[-1] if used else "baseline"
        baseline_fb = len(used) == 0
        predicted_delay = current_delay + correction

        result: dict[str, Any] = {}
        if has_sample_id:
            result["sample_id"] = sample_id_val
        result.update(
            {
                "variant": variant_val,
                "min_support": min_support_val,
                "k": k_val,
                "predicted_change_min": float(correction),
                "predicted_delay_min": float(predicted_delay),
                "selected_level": chosen,
                "selected_journey_count": int(selected_jc),
                "levels_used": ",".join(used),
                "baseline_fallback": bool(baseline_fb),
            }
        )
        return result
