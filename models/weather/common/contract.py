"""Frozen H5-v1 input contract, bucketing rules, schema guards, and manifest verification."""

from __future__ import annotations

import hashlib
import json
import math
import re
from bisect import bisect_right
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

CONTRACT_VERSION = "H5-v1"
RELEASE_NAME = "V2.2"
RUN_ID = "h5_v1"
STAGE_NAME = "inputs"

EXPECTED_STAGE3C_DATA_ID = "987c977bef815ff2b7515afabe5b8152138c98b619ed49d48f9f38008eeec2bc"
EXPECTED_H4_MANIFEST_SHA256 = "fe262467bc763770b7e58019a7baf91f545353b569346d51021af1b66d170428"

EXPECTED_RELEASE_COUNTS: dict[str, dict[str, int]] = {
    "train": {
        "pairs": 3_108_366,
        "journeys": 32_033,
        "partitions": 40,
    },
    "validation": {
        "pairs": 1_518_787,
        "journeys": 15_702,
        "train_numbers": 1_683,
        "partitions": 39,
    },
}

DELAY_EDGES: tuple[int, ...] = (0, 15, 30, 60, 120, 240)
DURATION_EDGES: tuple[int, ...] = (30, 60, 120, 240, 480)
MIN_WEATHER_JOURNEY_SUPPORT: int = 3
SHRINKAGE_K: float = 10.0
RESIDUAL_ABS_TOL_MIN: float = 1e-8

# Weather V2 provisional potential-fog generating thresholds (read-only audit verification)
POTENTIAL_FOG_MAX_DPD_C: float = 2.0
POTENTIAL_FOG_MIN_RH_PCT: float = 90.0
POTENTIAL_FOG_MAX_WIND_KMH: float = 10.0
SAFETY_MARGIN_HOURS: float = 6.0
DAY1_MAX_HORIZON_HOURS: float = 18.0
DAY2_MAX_HORIZON_HOURS: float = 42.0

# Ordered coarse -> fine as visited by H4/H5 inference (bits 0..4 = L5, L4, L3, L2, L1)
H5_LEVELS: tuple[str, ...] = ("L5", "L4", "L3", "L2", "L1")
H5_LEVEL_BITS: dict[str, int] = {
    "L5": 0,
    "L4": 1,
    "L3": 2,
    "L2": 3,
    "L1": 4,
}
H5_LEVEL_KEYS: dict[str, tuple[str, ...]] = {
    "L5": ("duration_bucket", "delay_bucket"),
    "L4": ("train_type_normalized", "duration_bucket", "delay_bucket"),
    "L3": ("current_station_code", "destination_station_code", "delay_bucket"),
    "L2": ("train_no", "current_station_code", "destination_station_code"),
    "L1": ("train_no", "current_station_code", "destination_station_code", "delay_bucket"),
}

ALLOWED_SPLITS: tuple[str, ...] = ("train", "validation")
FORBIDDEN_SPLIT_TOKENS: tuple[str, ...] = ("test", "boundary_quarantine")

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

# Exact ordered 17-column feature schema for input preparation published features
FEATURE_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("sample_id", pa.int64(), nullable=False),
        pa.field("journey_id", pa.string(), nullable=False),
        pa.field("train_no", pa.string(), nullable=False),
        pa.field("train_type_normalized", pa.string(), nullable=False),
        pa.field("current_station_code", pa.string(), nullable=False),
        pa.field("destination_station_code", pa.string(), nullable=False),
        pa.field("current_zone", pa.string(), nullable=False),
        pa.field("destination_zone", pa.string(), nullable=False),
        pa.field("current_delay_min", pa.float64(), nullable=False),
        pa.field("scheduled_segment_duration_min", pa.float64(), nullable=False),
        pa.field("delay_bucket", pa.int8(), nullable=False),
        pa.field("duration_bucket", pa.int8(), nullable=False),
        pa.field("prediction_timestamp_ist", pa.timestamp("us", tz="Asia/Kolkata"), nullable=False),
        pa.field("journey_date", pa.date32(), nullable=False),
        pa.field("fog_a", pa.int8(), nullable=True),
        pa.field("fog_b", pa.int8(), nullable=True),
        pa.field("route_weather_coverage", pa.float64(), nullable=True),
    ]
)

FEATURE_COLUMNS: tuple[str, ...] = tuple(FEATURE_SCHEMA.names)

# Exact ordered 2-column schema for training labels (train split only; NEVER validation)
LABEL_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("sample_id", pa.int64(), nullable=False),
        pa.field("target_delay_change_min", pa.float64(), nullable=False),
    ]
)

LABEL_COLUMNS: tuple[str, ...] = tuple(LABEL_SCHEMA.names)

# Explicitly prohibited columns that must never appear in feature tables
PROHIBITED_FEATURE_COLUMNS: frozenset[str] = frozenset(
    {
        "target_arrival_delay_min",
        "target_delay_change_min",
        "destination_actual_arrival_ist",
        "destination_reported_at_ist",
        "actual_remaining_min",
        "destination_event_id",
        "trigger_id",
        "delay_departure_min",
        "calc_departure_delay_min",
        "act_departure",
        "act_departure_date",
        "act_departure_ist",
        "reliable_act_departure_ist",
        "departed",
        "origin_departure_status",
        "actual_dwell_min",
        "realised_segment_duration_min",
        "destination_reporting_latency_min",
        "destination_suspicious_arrival",
    }
)


class InputContractError(ValueError):
    """Raised when an H5-v1 input, schema, alignment, identity, or manifest rule is violated."""


def assert_not_forbidden_path(path: Path | str, *, forbid_validation_targets: bool = True) -> Path:
    """Block any access to sealed splits (test, boundary_quarantine) and validation targets."""
    raw = str(path)
    p = Path(path)
    tokens = [tok.lower() for tok in re.split(r"[\\/]+", raw) if tok]
    tokens_set = set(tokens) | {part.lower() for part in p.parts}
    for forbidden in FORBIDDEN_SPLIT_TOKENS:
        if forbidden in tokens_set:
            raise InputContractError(
                f"Access to forbidden path component {forbidden!r} is strictly prohibited: {raw}"
            )
    if forbid_validation_targets:
        for i in range(len(tokens) - 1):
            pair = (tokens[i], tokens[i + 1])
            if pair in {("targets", "validation"), ("validation", "targets"), ("validation", "labels")}:
                raise InputContractError(
                    f"Validation targets/labels are exclusive to Agent 4 and forbidden for Agent 1: {raw}"
                )
    return p


def assert_permitted_split(split: str) -> str:
    if split not in ALLOWED_SPLITS:
        raise InputContractError(
            f"Unsupported or forbidden split {split!r}; permitted splits are {ALLOWED_SPLITS}."
        )
    return split


def validate_feature_columns(columns: Sequence[str]) -> tuple[str, ...]:
    """Enforce exact 17-column H5-v1 feature allowlist and order."""
    cols = tuple(columns)
    for col in cols:
        if col in PROHIBITED_FEATURE_COLUMNS:
            raise InputContractError(f"Prohibited target/leakage/departure column in features: {col!r}")
    if len(set(cols)) != len(cols):
        raise InputContractError(f"Duplicate feature columns detected: {cols}")
    if cols != FEATURE_COLUMNS:
        raise InputContractError(
            f"Feature columns do not match strict H5-v1 allowlist/order: got {cols}, expected {FEATURE_COLUMNS}"
        )
    return cols


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json_bytes(payload: Mapping[str, Any], *, pretty: bool = True) -> bytes:
    if pretty:
        text = json.dumps(payload, indent=2, sort_keys=False, ensure_ascii=False, allow_nan=False) + "\n"
    else:
        text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return text.encode("utf-8")


def bucket_delay_scalar(value: float) -> int:
    """Right-insertion H4 delay bucket (bisect_right on [0,15,30,60,120,240]). Preserves negatives."""
    if value is None or isinstance(value, bool) or not math.isfinite(float(value)):
        raise InputContractError(f"current_delay_min must be a finite number, got {value!r}")
    return bisect_right(DELAY_EDGES, float(value))


def bucket_duration_scalar(value: float) -> int:
    """Right-insertion H4 duration bucket (bisect_right on [30,60,120,240,480]). Rejects negative values."""
    if value is None or isinstance(value, bool) or not math.isfinite(float(value)):
        raise InputContractError(f"scheduled_segment_duration_min must be a finite number, got {value!r}")
    v = float(value)
    if v < 0.0:
        raise InputContractError(f"scheduled_segment_duration_min must be >= 0, got {v!r}")
    return bisect_right(DURATION_EDGES, v)


def bucket_delay_array(values: np.ndarray | pa.Array | pa.ChunkedArray) -> pa.Array:
    """Vectorized right-insertion delay bucketing returning non-null Arrow int8."""
    arr = _to_finite_float64_numpy(values, name="current_delay_min")
    edges = np.asarray(DELAY_EDGES, dtype=np.float64)
    codes = np.searchsorted(edges, arr, side="right").astype(np.int8)
    return pa.array(codes, type=pa.int8())


def bucket_duration_array(values: np.ndarray | pa.Array | pa.ChunkedArray) -> pa.Array:
    """Vectorized right-insertion duration bucketing returning non-null Arrow int8."""
    arr = _to_finite_float64_numpy(values, name="scheduled_segment_duration_min")
    if arr.size > 0 and float(np.min(arr)) < 0.0:
        raise InputContractError(
            f"scheduled_segment_duration_min contains negative value: min={float(np.min(arr))}"
        )
    edges = np.asarray(DURATION_EDGES, dtype=np.float64)
    codes = np.searchsorted(edges, arr, side="right").astype(np.int8)
    return pa.array(codes, type=pa.int8())


def _to_finite_float64_numpy(values: Any, *, name: str) -> np.ndarray:
    if isinstance(values, (pa.Array, pa.ChunkedArray)):
        if values.null_count > 0:
            raise InputContractError(f"{name} contains {values.null_count} null values.")
        arr = values.cast(pa.float64()).to_numpy(zero_copy_only=False)
    else:
        arr = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        bad = int(np.sum(~np.isfinite(arr)))
        raise InputContractError(f"{name} contains {bad} non-finite (NaN/Inf) values.")
    return arr


def bucket_fog_a_scalar(flag: Any) -> int | None:
    """H5-A weather bucket from Weather V2 dest_eta_potential_fog_flag ({0, 1} or None).

    Missing (None) stays None (unknown); clear (0) stays 0. Rejects NaN, bool, and values outside {0, 1}.
    """
    if flag is None:
        return None
    if isinstance(flag, bool):
        raise InputContractError(f"fog_a expects integer 0/1 or None, got bool {flag!r}")
    if isinstance(flag, (float, np.floating)):
        if not math.isfinite(float(flag)) or not float(flag).is_integer():
            raise InputContractError(f"fog_a value must be integer 0 or 1, got {flag!r}")
        iv = int(flag)
    elif isinstance(flag, (int, np.integer)):
        iv = int(flag)
    else:
        raise InputContractError(f"Unsupported fog_a value type: {type(flag).__name__} ({flag!r})")
    if iv not in (0, 1):
        raise InputContractError(f"fog_a value out of range {{0, 1}}: got {iv}")
    return iv


def bucket_fog_b_scalar(
    route_fog_fraction: Any,
    route_weather_coverage: Any,
    resolved_stops: int | None = None,
) -> int | None:
    """H5-B weather bucket from route_fog_fraction and positive valid route_weather_coverage.

    Returns:
      - None when coverage is None/0, fraction is None, or resolved_stops == 0.
      - 0 when fraction == 0.0
      - 1 when 0.0 < fraction < 0.5
      - 2 when 0.5 <= fraction <= 1.0
    Rejects NaN, Inf, out-of-range fraction/coverage (<0 or >1), or contradictory resolved_stops.
    """
    cov_val: float | None = None
    if route_weather_coverage is not None:
        if isinstance(route_weather_coverage, bool):
            raise InputContractError("route_weather_coverage cannot be bool")
        cov_val = float(route_weather_coverage)
        if not math.isfinite(cov_val):
            raise InputContractError(f"route_weather_coverage must be finite, got {route_weather_coverage!r}")
        if cov_val < 0.0 or cov_val > 1.0:
            raise InputContractError(f"route_weather_coverage out of [0, 1]: got {cov_val!r}")

    frac_val: float | None = None
    if route_fog_fraction is not None:
        if isinstance(route_fog_fraction, bool):
            raise InputContractError("route_fog_fraction cannot be bool")
        frac_val = float(route_fog_fraction)
        if not math.isfinite(frac_val):
            raise InputContractError(f"route_fog_fraction must be finite, got {route_fog_fraction!r}")
        if frac_val < 0.0 or frac_val > 1.0:
            raise InputContractError(f"route_fog_fraction out of [0, 1]: got {frac_val!r}")

    if resolved_stops is not None:
        if isinstance(resolved_stops, bool) or int(resolved_stops) < 0:
            raise InputContractError(f"resolved_stops must be non-negative int, got {resolved_stops!r}")
        if int(resolved_stops) == 0:
            if cov_val is not None and cov_val > 0.0:
                raise InputContractError(
                    f"Contradictory route weather: resolved_stops=0 with positive coverage={cov_val}"
                )
            if frac_val is not None:
                raise InputContractError(
                    f"Contradictory route weather: resolved_stops=0 with non-null route_fog_fraction={frac_val}"
                )
            return None

    if cov_val is None or cov_val == 0.0 or frac_val is None:
        return None

    if frac_val == 0.0:
        return 0
    if frac_val < 0.5:
        return 1
    return 2


def bucket_fog_a_array(flag_arr: pa.Array | pa.ChunkedArray) -> pa.Array:
    """Validate and convert Arrow dest_eta_potential_fog_flag array to nullable Arrow int8."""
    arr = flag_arr.combine_chunks() if isinstance(flag_arr, pa.ChunkedArray) else flag_arr
    if pa.types.is_floating(arr.type):
        valid = pc.is_valid(arr)
        non_finite = pc.and_(valid, pc.invert(pc.is_finite(arr)))
        if pc.any(non_finite).as_py():
            raise InputContractError("dest_eta_potential_fog_flag contains NaN or Inf values.")
        f64 = arr.cast(pa.float64())
        valid = pc.is_valid(f64)
        non_int = pc.and_(valid, pc.not_equal(pc.trunc(f64), f64))
        if pc.any(non_int).as_py():
            raise InputContractError("dest_eta_potential_fog_flag contains non-integer floating values.")
        int_arr = f64.cast(pa.int64())
    elif pa.types.is_integer(arr.type):
        int_arr = arr.cast(pa.int64())
    elif pa.types.is_null(arr.type):
        return pa.nulls(len(arr), type=pa.int8())
    else:
        raise InputContractError(f"Unsupported Arrow type for dest_eta_potential_fog_flag: {arr.type}")

    valid = pc.is_valid(int_arr)
    out_of_range = pc.and_(valid, pc.or_(pc.less(int_arr, 0), pc.greater(int_arr, 1)))
    if pc.any(out_of_range).as_py():
        raise InputContractError("dest_eta_potential_fog_flag contains values outside {0, 1}.")
    return int_arr.cast(pa.int8())


def bucket_fog_b_array(
    frac_arr: pa.Array | pa.ChunkedArray,
    cov_arr: pa.Array | pa.ChunkedArray,
    resolved_stops_arr: pa.Array | pa.ChunkedArray | None = None,
) -> tuple[pa.Array, pa.Array]:
    """Validate route_fog_fraction & route_weather_coverage and compute nullable Arrow int8 fog_b.

    Returns:
      (fog_b_int8_array, route_weather_coverage_float64_array)
    """
    f_arr = frac_arr.combine_chunks() if isinstance(frac_arr, pa.ChunkedArray) else frac_arr
    c_arr = cov_arr.combine_chunks() if isinstance(cov_arr, pa.ChunkedArray) else cov_arr
    if len(f_arr) != len(c_arr):
        raise InputContractError(f"Length mismatch: route_fog_fraction={len(f_arr)} vs coverage={len(c_arr)}")

    f64 = pa.nulls(len(f_arr), type=pa.float64()) if pa.types.is_null(f_arr.type) else f_arr.cast(pa.float64())
    c64 = pa.nulls(len(c_arr), type=pa.float64()) if pa.types.is_null(c_arr.type) else c_arr.cast(pa.float64())

    # Reject IEEE NaN or +/-Inf in valid slots (Arrow null is missing; NaN/Inf is corrupt!)
    f_valid = pc.is_valid(f64)
    c_valid = pc.is_valid(c64)
    if pc.any(pc.and_(f_valid, pc.invert(pc.is_finite(f64)))).as_py():
        raise InputContractError("route_fog_fraction contains non-finite (NaN/Inf) values in non-null slots.")
    if pc.any(pc.and_(c_valid, pc.invert(pc.is_finite(c64)))).as_py():
        raise InputContractError("route_weather_coverage contains non-finite (NaN/Inf) values in non-null slots.")

    if pc.any(pc.and_(f_valid, pc.or_(pc.less(f64, 0.0), pc.greater(f64, 1.0)))).as_py():
        raise InputContractError("route_fog_fraction contains values outside [0.0, 1.0].")
    if pc.any(pc.and_(c_valid, pc.or_(pc.less(c64, 0.0), pc.greater(c64, 1.0)))).as_py():
        raise InputContractError("route_weather_coverage contains values outside [0.0, 1.0].")

    if resolved_stops_arr is not None:
        r_arr = (
            resolved_stops_arr.combine_chunks()
            if isinstance(resolved_stops_arr, pa.ChunkedArray)
            else resolved_stops_arr
        )
        if len(r_arr) != len(f64):
            raise InputContractError("Length mismatch between resolved_stops and route_fog_fraction.")
        r64 = r_arr.cast(pa.int64())
        r_valid = pc.is_valid(r64)
        if pc.any(pc.and_(r_valid, pc.less(r64, 0))).as_py():
            raise InputContractError("route_n_resolved_stops contains negative values.")
        zero_res = pc.and_(r_valid, pc.equal(r64, 0))
        if pc.any(pc.and_(zero_res, pc.and_(c_valid, pc.greater(c64, 0.0)))).as_py():
            raise InputContractError("Contradictory route audit: resolved_stops == 0 with coverage > 0.")
        if pc.any(pc.and_(zero_res, f_valid)).as_py():
            raise InputContractError("Contradictory route audit: resolved_stops == 0 with non-null route_fog_fraction.")
        has_resolved = pc.and_(r_valid, pc.greater(r64, 0))
    else:
        has_resolved = pa.array(np.ones(len(f64), dtype=bool))

    eligible = pc.and_(
        pc.and_(f_valid, c_valid),
        pc.and_(pc.greater(c64, 0.0), has_resolved),
    )

    n = len(f64)
    elig_np = eligible.fill_null(False).to_numpy(zero_copy_only=False)
    frac_np = f64.fill_null(0.0).to_numpy(zero_copy_only=False)

    out_vals = np.zeros(n, dtype=np.int8)
    out_vals[(elig_np) & (frac_np > 0.0) & (frac_np < 0.5)] = 1
    out_vals[(elig_np) & (frac_np >= 0.5)] = 2
    mask_null = ~elig_np
    fog_b = pa.array(out_vals, mask=mask_null, type=pa.int8())
    return fog_b, c64


def verify_stage_manifest(
    stage_dir: Path,
    *,
    subset: str = "all",
    expected_contract: str = CONTRACT_VERSION,
    expected_release: str = RELEASE_NAME,
    expected_run_id: str = RUN_ID,
    expected_stage: str = STAGE_NAME,
    expected_data_id: str | None = None,
    expected_h4_manifest_sha256: str | None = None,
    verify_parquet_rows: bool = True,
) -> dict[str, Any]:
    """Verify an inputs stage directory and its manifest.json, supporting consumer subsets.

    Args:
      stage_dir: Path to published stage directory (containing manifest.json).
      subset: "all" (verify all files), "train" (verify train/* + metadata),
              or "validation" (verify validation/* + metadata; never requires train/*).
    Returns:
      Dict with manifest dict, manifest_sha256, and verified_files list.
    """
    import pyarrow.parquet as pq

    if subset not in {"all", "train", "validation"}:
        raise InputContractError(f"Unsupported subset {subset!r}; expected 'all', 'train', or 'validation'.")

    stage_dir = Path(stage_dir).resolve()
    manifest_path = stage_dir / "manifest.json"
    if not manifest_path.is_file():
        raise InputContractError(f"Stage manifest not found: {manifest_path}")

    raw = manifest_path.read_bytes()
    manifest_sha256 = sha256_bytes(raw)
    try:
        manifest = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise InputContractError(f"Malformed manifest JSON at {manifest_path}: {exc}") from exc

    required_fields = (
        "status",
        "contract",
        "release",
        "run_id",
        "stage",
        "data_id",
        "h4_manifest_sha256",
        "upstream",
        "files",
        "config",
        "provenance",
        "versions",
        "utc_times",
        "resources",
    )
    missing = [k for k in required_fields if k not in manifest]
    if missing:
        raise InputContractError(f"Manifest missing required fields: {missing}")

    if manifest["status"] != "complete":
        raise InputContractError(f"Manifest status is not 'complete': {manifest['status']!r}")
    if manifest["contract"] != expected_contract:
        raise InputContractError(f"Manifest contract mismatch: {manifest['contract']!r} != {expected_contract!r}")
    if manifest["release"] != expected_release:
        raise InputContractError(f"Manifest release mismatch: {manifest['release']!r} != {expected_release!r}")
    if manifest["run_id"] != expected_run_id:
        raise InputContractError(f"Manifest run_id mismatch: {manifest['run_id']!r} != {expected_run_id!r}")
    if manifest["stage"] != expected_stage:
        raise InputContractError(f"Manifest stage mismatch: {manifest['stage']!r} != {expected_stage!r}")
    if not isinstance(manifest["data_id"], str) or not SHA256_RE.fullmatch(manifest["data_id"]):
        raise InputContractError(f"Invalid manifest data_id: {manifest['data_id']!r}")
    if not isinstance(manifest["h4_manifest_sha256"], str) or not SHA256_RE.fullmatch(manifest["h4_manifest_sha256"]):
        raise InputContractError(f"Invalid manifest h4_manifest_sha256: {manifest['h4_manifest_sha256']!r}")
    if expected_data_id is not None and manifest["data_id"] != expected_data_id:
        raise InputContractError(f"Manifest data_id mismatch: {manifest['data_id']} != {expected_data_id}")
    if expected_h4_manifest_sha256 is not None and manifest["h4_manifest_sha256"] != expected_h4_manifest_sha256:
        raise InputContractError(
            f"Manifest h4_manifest_sha256 mismatch: {manifest['h4_manifest_sha256']} != {expected_h4_manifest_sha256}"
        )

    files = manifest["files"]
    if not isinstance(files, list) or not files:
        raise InputContractError("Manifest 'files' must be a non-empty list.")

    seen_paths: set[str] = set()
    verified_files: list[str] = []
    for entry in files:
        if not isinstance(entry, dict):
            raise InputContractError(f"Invalid file entry in manifest: {entry!r}")
        rel = entry.get("path")
        if not isinstance(rel, str) or not rel or rel.startswith("/") or ".." in Path(rel).parts:
            raise InputContractError(f"Invalid relative path in manifest: {rel!r}")
        if rel == "manifest.json":
            raise InputContractError("Manifest must exclude its own digest/entry.")
        if rel in seen_paths:
            raise InputContractError(f"Duplicate file path in manifest: {rel!r}")
        seen_paths.add(rel)

        # Ensure validation labels never appear anywhere in input-preparation manifest
        if rel.startswith("validation/labels") or rel.startswith("validation/targets"):
            raise InputContractError(f"Forbidden validation labels path in inputs manifest: {rel!r}")

        if subset == "train" and rel.startswith("validation/"):
            continue
        if subset == "validation" and rel.startswith("train/"):
            continue

        target = (stage_dir / rel).resolve()
        try:
            target.relative_to(stage_dir)
        except ValueError as exc:
            raise InputContractError(f"Manifest path escapes stage directory: {rel!r}") from exc
        if not target.is_file():
            raise InputContractError(f"Listed manifest file missing: {target}")

        actual_bytes = target.stat().st_size
        if actual_bytes != entry.get("bytes"):
            raise InputContractError(
                f"Byte size mismatch for {rel}: actual={actual_bytes} vs manifest={entry.get('bytes')}"
            )
        actual_sha = sha256_file(target)
        if actual_sha != entry.get("sha256"):
            raise InputContractError(
                f"SHA-256 mismatch for {rel}: actual={actual_sha} vs manifest={entry.get('sha256')}"
            )
        if verify_parquet_rows and rel.endswith(".parquet"):
            pf = pq.ParquetFile(target)
            actual_rows = int(pf.metadata.num_rows)
            if actual_rows != entry.get("rows"):
                raise InputContractError(
                    f"Parquet row count mismatch for {rel}: actual={actual_rows} vs manifest={entry.get('rows')}"
                )
        verified_files.append(rel)

    if subset == "all":
        has_train_feat = any(p.startswith("train/features/part-") for p in seen_paths)
        has_train_lbl = any(p.startswith("train/labels/part-") for p in seen_paths)
        has_val_feat = any(p.startswith("validation/features/part-") for p in seen_paths)
        if not (has_train_feat and has_train_lbl and has_val_feat):
            raise InputContractError("Complete inputs manifest must include train/features, train/labels, validation/features.")
    elif subset == "train":
        if not any(p.startswith("train/features/part-") for p in verified_files):
            raise InputContractError("Train subset missing train/features/part-*.parquet.")
        if not any(p.startswith("train/labels/part-") for p in verified_files):
            raise InputContractError("Train subset missing train/labels/part-*.parquet.")
    elif subset == "validation":
        if not any(p.startswith("validation/features/part-") for p in verified_files):
            raise InputContractError("Validation subset missing validation/features/part-*.parquet.")

    return {
        "manifest": manifest,
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_sha256,
        "subset": subset,
        "verified_file_count": len(verified_files),
        "verified_files": verified_files,
    }
