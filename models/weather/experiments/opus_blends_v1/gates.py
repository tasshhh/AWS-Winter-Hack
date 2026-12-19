"""Frozen input lineage, hash, schema, bijection, E1 parity, and chronology gates."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import sys
import uuid
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

try:
    import psutil
except Exception:  # pragma: no cover - psutil is optional
    psutil = None

EXPERIMENT_NAME = "opus_blends_v1"
CONTRACT_VERSION = "H5-v1"
RELEASE_NAME = "V2.2"
UPSTREAM_RUN_ID = "h5_v1"

EXPECTED_H4_MANIFEST_SHA256 = "fe262467bc763770b7e58019a7baf91f545353b569346d51021af1b66d170428"
EXPECTED_STAGE3C_DATA_ID = "987c977bef815ff2b7515afabe5b8152138c98b619ed49d48f9f38008eeec2bc"
EXPECTED_STAGE3C_COMPARISON_SHA256 = (
    "46c156b77fe237664641aed6a6b3bd8ac0e0599708d6bfd92d1c2fa81843c800"
)

EXPECTED_VALIDATION_ROWS = 1_518_787
EXPECTED_VALIDATION_JOURNEYS = 15_702
EXPECTED_VALIDATION_TRAINS = 1_683
EXPECTED_VALIDATION_PARTITIONS = 39
EXPECTED_VALIDATION_DATES = 15

BENCHMARK_M0_PAIR_MAE = 28.25351020
BENCHMARK_H4_PAIR_MAE = 19.73518360
BENCHMARK_H4_JOURNEY_MAE = 15.86856194
EXPECTED_E1_PAIR_MAE = 19.50625314
REPORTED_H5_A_PAIR_MAE_3DP = 19.884
REPORTED_H5_B_PAIR_MAE_3DP = 19.863

BENCHMARK_MAE_TOL = 1e-6
IDENTITY_TOL = 1e-8
TIE_TOL = 1e-8
RECONCILIATION_TOL = 1e-7
PROVISIONAL_BENCHMARK_SEC = 30.0

ALPHAS: tuple[float, ...] = (0.0, 0.05, 0.10, 0.20, 0.25, 0.40, 0.50, 1.0)
WEATHER_VARIANTS: tuple[str, ...] = ("H5-A", "H5-B")

EARLY_START_IST = pd.Timestamp("2026-01-01 00:00:00", tz="Asia/Kolkata")
SPLIT_BOUNDARY_IST = pd.Timestamp("2026-01-08 00:00:00", tz="Asia/Kolkata")
LATE_END_IST = pd.Timestamp("2026-01-16 00:00:00", tz="Asia/Kolkata")

FORBIDDEN_PATH_TOKENS: tuple[str, ...] = ("test", "boundary_quarantine")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

NEEDED_FEATURE_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "journey_id",
    "train_no",
    "prediction_timestamp_ist",
    "current_delay_min",
    "scheduled_segment_duration_min",
    "fog_a",
    "fog_b",
    "route_weather_coverage",
)

NEEDED_PREDICTION_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "m0",
    "h4",
    "h5_a",
    "h5_b",
    "mask_a",
    "mask_b",
)

NEEDED_TARGET_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "target_arrival_delay_min",
    "target_delay_change_min",
    "destination_reported_at_ist",
)

NEEDED_CONTEXT_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "journey_id",
    "train_no",
    "prediction_timestamp_ist",
    "current_delay_min",
    "scheduled_segment_duration_min",
)


class GateError(ValueError):
    """Fail-closed integrity, lineage, schema, alignment, or chronology error."""


class PartialRunError(RuntimeError):
    """Raised when an existing output directory is incomplete, corrupt, or mismatched."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def ensure_json_finite(value: Any, path: str = "root") -> Any:
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if not math.isfinite(fval):
            raise GateError(f"Non-finite floating value at {path}: {value!r}")
        return fval
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise GateError(f"Non-string JSON key at {path}: {k!r}")
            out[k] = ensure_json_finite(v, f"{path}.{k}")
        return out
    if isinstance(value, (list, tuple)):
        return [ensure_json_finite(item, f"{path}[{idx}]") for idx, item in enumerate(value)]
    if isinstance(value, np.ndarray):
        return ensure_json_finite(value.tolist(), path)
    raise GateError(f"Unsupported non-JSON type {type(value).__name__} at {path}")


def write_json_strict(path: Path, payload: Mapping[str, Any]) -> str:
    clean = ensure_json_finite(dict(payload))
    text = json.dumps(clean, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    raw = text.encode("utf-8")
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def load_json_strict(path: Path, *, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise GateError(f"Missing required {label}: {path}")

    def _reject_const(tok: str) -> Any:
        raise GateError(f"Non-finite JSON token {tok!r} in {label}: {path}")

    try:
        data = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_const)
    except GateError:
        raise
    except Exception as exc:
        raise GateError(f"Malformed JSON in {label} ({path}): {exc}") from exc
    if not isinstance(data, dict):
        raise GateError(f"{label} ({path}) must be a JSON object")
    return data


def assert_not_forbidden_path(path: Path, *, label: str) -> None:
    parts = [p.lower() for p in Path(path).resolve().parts]
    for token in FORBIDDEN_PATH_TOKENS:
        if token in parts:
            raise GateError(f"Forbidden path token {token!r} in {label}: {Path(path).resolve()}")


def _is_valid_sha256(value: Any) -> bool:
    return isinstance(value, str) and bool(SHA256_RE.match(value))


def _norm_rel(rel_path: str) -> str:
    return rel_path.replace("\\", "/").lstrip("./")


def _is_string_type(t: pa.DataType) -> bool:
    return bool(pa.types.is_string(t) or pa.types.is_large_string(t) or pa.types.is_string_view(t))


def _is_ist_timestamp_type(t: pa.DataType) -> bool:
    if not pa.types.is_timestamp(t) or t.tz is None:
        return False
    tz_str = str(t.tz)
    return tz_str in {"Asia/Kolkata", "Asia/Calcutta", "+05:30", "IST"}


def collect_versions() -> dict[str, str]:
    info = {
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "pyarrow": pa.__version__,
    }
    if psutil is not None:
        info["psutil"] = psutil.__version__
    return info


def get_memory_snapshot_mb() -> dict[str, float | None]:
    if psutil is None:
        return {"rss_mb": None, "available_mb": None, "total_mb": None}
    proc = psutil.Process(os.getpid())
    vm = psutil.virtual_memory()
    return {
        "rss_mb": round(proc.memory_info().rss / (1024 * 1024), 2),
        "available_mb": round(vm.available / (1024 * 1024), 2),
        "total_mb": round(vm.total / (1024 * 1024), 2),
    }


def get_peak_rss_mb() -> float | None:
    if psutil is None:
        return None
    mi = psutil.Process(os.getpid()).memory_info()
    peak = getattr(mi, "peak_wset", None) or getattr(mi, "rss", None)
    return round(peak / (1024 * 1024), 2) if peak is not None else None


def verify_h4_manifest(
    h4_dir: Path,
    *,
    expected_sha256: str | None = EXPECTED_H4_MANIFEST_SHA256,
) -> dict[str, Any]:
    h4_dir = Path(h4_dir).resolve()
    assert_not_forbidden_path(h4_dir, label="H4 directory")
    manifest_path = h4_dir / "manifest.json"
    if not manifest_path.is_file():
        raise GateError(f"Missing H4 manifest: {manifest_path}")
    actual_sha = sha256_file(manifest_path)
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise GateError(
            f"H4 manifest SHA-256 mismatch: expected {expected_sha256}, got {actual_sha}"
        )
    manifest = load_json_strict(manifest_path, label="H4 manifest")
    if manifest.get("contract_version") != "3B-v1":
        raise GateError(
            f"H4 contract_version is {manifest.get('contract_version')!r}, expected '3B-v1'"
        )
    if manifest.get("release") != RELEASE_NAME:
        raise GateError(f"H4 release is {manifest.get('release')!r}, expected {RELEASE_NAME!r}")
    return {
        "h4_dir": str(h4_dir),
        "manifest_path": str(manifest_path),
        "manifest_sha256": actual_sha,
        "expected_sha256": expected_sha256,
        "contract_version": manifest.get("contract_version"),
        "release": manifest.get("release"),
        "split": manifest.get("split"),
        "training_rows": manifest.get("training_rows"),
    }


def verify_stage_manifest(
    stage_dir: Path,
    *,
    expected_stage: str,
    expected_run_id: str | None = UPSTREAM_RUN_ID,
    allowed_prefixes: tuple[str, ...],
) -> dict[str, Any]:
    stage_dir = Path(stage_dir).resolve()
    assert_not_forbidden_path(stage_dir, label=f"{expected_stage} directory")
    manifest_path = stage_dir / "manifest.json"
    if not manifest_path.is_file():
        raise GateError(f"Missing upstream {expected_stage} manifest: {manifest_path}")
    manifest_sha = sha256_file(manifest_path)
    manifest = load_json_strict(manifest_path, label=f"{expected_stage} manifest")

    if manifest.get("status") != "complete":
        raise GateError(f"Upstream {expected_stage} status is {manifest.get('status')!r}, expected 'complete'")
    if manifest.get("contract") != CONTRACT_VERSION:
        raise GateError(
            f"Upstream {expected_stage} contract is {manifest.get('contract')!r}, expected {CONTRACT_VERSION!r}"
        )
    if manifest.get("release") != RELEASE_NAME:
        raise GateError(
            f"Upstream {expected_stage} release is {manifest.get('release')!r}, expected {RELEASE_NAME!r}"
        )
    if manifest.get("stage") != expected_stage:
        raise GateError(
            f"Upstream manifest stage is {manifest.get('stage')!r}, expected {expected_stage!r}"
        )
    if expected_run_id is not None and manifest.get("run_id") != expected_run_id:
        raise GateError(
            f"Upstream {expected_stage} run_id is {manifest.get('run_id')!r}, expected {expected_run_id!r}"
        )
    if not manifest.get("data_id") or not isinstance(manifest.get("data_id"), str):
        raise GateError(f"Upstream {expected_stage} manifest missing valid data_id")
    if not _is_valid_sha256(manifest.get("h4_manifest_sha256")):
        raise GateError(f"Upstream {expected_stage} manifest missing valid h4_manifest_sha256")

    files_list = manifest.get("files")
    if not isinstance(files_list, list) or not files_list:
        raise GateError(f"Upstream {expected_stage} manifest missing non-empty 'files' list")

    verified_files: list[dict[str, Any]] = []
    seen: set[str] = set()
    for entry in files_list:
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            raise GateError(f"Invalid file entry in {expected_stage} manifest")
        rel = _norm_rel(entry["path"])
        if rel in seen:
            raise GateError(f"Duplicate file path {rel!r} in {expected_stage} manifest")
        seen.add(rel)
        if not any(rel.startswith(pref) for pref in allowed_prefixes):
            continue
        full = (stage_dir / rel).resolve()
        try:
            full.relative_to(stage_dir)
        except ValueError as exc:
            raise GateError(f"Manifest path escapes stage dir: {rel!r}") from exc
        assert_not_forbidden_path(full, label=f"{expected_stage} shard")
        if not full.is_file():
            raise GateError(f"Missing shard declared in {expected_stage} manifest: {full}")
        actual_bytes = int(full.stat().st_size)
        expected_bytes = entry.get("bytes")
        if expected_bytes is None or actual_bytes != int(expected_bytes):
            raise GateError(
                f"Byte mismatch for {expected_stage}/{rel}: expected {expected_bytes}, got {actual_bytes}"
            )
        expected_sha = entry.get("sha256")
        if not _is_valid_sha256(expected_sha):
            raise GateError(f"Invalid sha256 in {expected_stage} manifest for {rel}")
        actual_sha = sha256_file(full)
        if actual_sha != expected_sha:
            raise GateError(
                f"SHA-256 mismatch for {expected_stage}/{rel}: expected {expected_sha}, got {actual_sha}"
            )
        actual_rows: int | None = None
        if full.suffix.lower() == ".parquet":
            actual_rows = int(pq.read_metadata(full).num_rows)
            expected_rows = entry.get("rows")
            if expected_rows is None or actual_rows != int(expected_rows):
                raise GateError(
                    f"Row count mismatch for {expected_stage}/{rel}: expected {expected_rows}, got {actual_rows}"
                )
        verified_files.append(
            {
                "rel_path": rel,
                "abs_path": str(full),
                "bytes": actual_bytes,
                "sha256": actual_sha,
                "rows": actual_rows,
            }
        )

    if not verified_files:
        raise GateError(
            f"No validation shards matched prefixes {allowed_prefixes!r} in {expected_stage} manifest"
        )

    verified_rel = {f["rel_path"] for f in verified_files}
    for pref in allowed_prefixes:
        subdir = stage_dir / pref.rstrip("/")
        if subdir.is_dir():
            for disk_file in sorted(subdir.glob("*.parquet")):
                rel_disk = _norm_rel(str(disk_file.relative_to(stage_dir)))
                if rel_disk not in verified_rel:
                    raise GateError(f"Unlisted parquet file in {expected_stage}: {disk_file}")

    return {
        "stage_dir": str(stage_dir),
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_sha,
        "manifest": manifest,
        "verified_files": sorted(verified_files, key=lambda x: x["rel_path"]),
    }


def verify_lineage(
    *,
    inputs_info: Mapping[str, Any],
    predictions_info: Mapping[str, Any],
    h4_info: Mapping[str, Any],
    artifacts_dir: Path | None = None,
    h5_eval_dir: Path | None = None,
    expected_stage3c_data_id: str | None = EXPECTED_STAGE3C_DATA_ID,
) -> dict[str, Any]:
    in_m = inputs_info["manifest"]
    pred_m = predictions_info["manifest"]
    h4_sha = h4_info["manifest_sha256"]

    if in_m["h4_manifest_sha256"] != h4_sha:
        raise GateError(
            f"Inputs h4_manifest_sha256 ({in_m['h4_manifest_sha256']}) != H4 manifest ({h4_sha})"
        )
    if pred_m["h4_manifest_sha256"] != h4_sha:
        raise GateError(
            f"Predictions h4_manifest_sha256 ({pred_m['h4_manifest_sha256']}) != H4 manifest ({h4_sha})"
        )
    if in_m["data_id"] != pred_m["data_id"]:
        raise GateError(
            f"data_id mismatch between inputs ({in_m['data_id']}) and predictions ({pred_m['data_id']})"
        )

    pred_cfg = pred_m.get("config") or {}
    if pred_cfg.get("h4_variant") not in (None, "H4_s1_k10"):
        raise GateError(f"Unexpected predictions h4_variant: {pred_cfg.get('h4_variant')!r}")

    pred_up = pred_m.get("upstream")
    if not isinstance(pred_up, dict):
        raise GateError("Predictions manifest missing 'upstream' dict")
    if pred_up.get("inputs") != inputs_info["manifest_sha256"]:
        raise GateError(
            f"Predictions upstream['inputs'] ({pred_up.get('inputs')}) != "
            f"inputs manifest SHA-256 ({inputs_info['manifest_sha256']})"
        )

    artifacts_meta: dict[str, Any] | None = None
    if artifacts_dir is not None and (Path(artifacts_dir) / "manifest.json").is_file():
        art_path = Path(artifacts_dir).resolve() / "manifest.json"
        art_sha = sha256_file(art_path)
        art_m = load_json_strict(art_path, label="artifacts manifest")
        if pred_up.get("artifacts") and pred_up["artifacts"] != art_sha:
            raise GateError(
                f"Predictions upstream['artifacts'] ({pred_up['artifacts']}) != {art_sha}"
            )
        if art_m.get("h4_manifest_sha256") != h4_sha:
            raise GateError("Artifacts h4_manifest_sha256 mismatch")
        if art_m.get("data_id") != in_m["data_id"]:
            raise GateError("Artifacts data_id mismatch")
        artifacts_meta = {"manifest_path": str(art_path), "manifest_sha256": art_sha}

    h5_eval_ref: dict[str, Any] | None = None
    if h5_eval_dir is not None and (Path(h5_eval_dir) / "manifest.json").is_file():
        ev_dir = Path(h5_eval_dir).resolve()
        ev_m = load_json_strict(ev_dir / "manifest.json", label="H5 evaluation manifest")
        ev_sha = sha256_file(ev_dir / "manifest.json")
        lb_path = ev_dir / "leaderboard.csv"
        unrounded_refs: dict[str, float] = {}
        if lb_path.is_file():
            lb_df = pd.read_csv(lb_path)
            for _, row in lb_df.iterrows():
                unrounded_refs[str(row["model"])] = float(row["pair_mae"])
        h5_eval_ref = {
            "manifest_path": str(ev_dir / "manifest.json"),
            "manifest_sha256": ev_sha,
            "status": ev_m.get("status"),
            "upstream": ev_m.get("upstream"),
            "unrounded_pair_mae_refs": unrounded_refs,
        }

    return {
        "data_id": in_m["data_id"],
        "expected_stage3c_data_id": expected_stage3c_data_id,
        "stage3c_data_id_matches": (
            in_m["data_id"] == expected_stage3c_data_id
            if expected_stage3c_data_id is not None
            else None
        ),
        "h4_manifest_sha256": h4_sha,
        "inputs_manifest_sha256": inputs_info["manifest_sha256"],
        "predictions_manifest_sha256": predictions_info["manifest_sha256"],
        "artifacts": artifacts_meta,
        "h5_eval_reference": h5_eval_ref,
    }


def _validate_feature_schema(schema: pa.Schema, path: Path) -> None:
    missing = [c for c in NEEDED_FEATURE_COLUMNS if c not in schema.names]
    if missing:
        raise GateError(f"Feature shard {path} missing columns: {missing}")
    checks = {
        "sample_id": pa.types.is_int64,
        "journey_id": _is_string_type,
        "train_no": _is_string_type,
        "prediction_timestamp_ist": _is_ist_timestamp_type,
        "current_delay_min": pa.types.is_floating,
        "scheduled_segment_duration_min": pa.types.is_floating,
        "fog_a": lambda t: pa.types.is_integer(t) or pa.types.is_floating(t),
        "fog_b": lambda t: pa.types.is_integer(t) or pa.types.is_floating(t),
        "route_weather_coverage": pa.types.is_floating,
    }
    for col, pred in checks.items():
        dtype = schema.field(col).type
        if not pred(dtype):
            raise GateError(f"Feature column {col!r} in {path} has unsafe Arrow type {dtype}")


def _validate_prediction_schema(schema: pa.Schema, path: Path) -> list[str]:
    if "sample_id" not in schema.names or "m0" not in schema.names or "h4" not in schema.names:
        raise GateError(f"Prediction shard {path} missing sample_id/m0/h4")
    if not pa.types.is_int64(schema.field("sample_id").type):
        raise GateError(f"Prediction sample_id in {path} must be int64, got {schema.field('sample_id').type}")
    for col in ("m0", "h4"):
        if not pa.types.is_floating(schema.field(col).type):
            raise GateError(f"Prediction {col!r} in {path} must be float, got {schema.field(col).type}")

    avail_variants: list[str] = []
    for var_name, pred_col, mask_col in (("H5-A", "h5_a", "mask_a"), ("H5-B", "h5_b", "mask_b")):
        has_pred = pred_col in schema.names
        has_mask = mask_col in schema.names
        if has_pred != has_mask:
            raise GateError(f"Prediction shard {path} has partial {var_name} columns ({pred_col}/{mask_col})")
        if has_pred:
            if not pa.types.is_floating(schema.field(pred_col).type):
                raise GateError(f"Prediction {pred_col!r} in {path} must be float")
            if not (pa.types.is_unsigned_integer(schema.field(mask_col).type) or pa.types.is_signed_integer(schema.field(mask_col).type)):
                raise GateError(f"Prediction {mask_col!r} in {path} must be integer")
            avail_variants.append(var_name)
    if not avail_variants:
        raise GateError(f"Prediction shard {path} contains neither H5-A nor H5-B")
    return avail_variants


def _validate_target_schema(schema: pa.Schema, path: Path) -> None:
    missing = [c for c in NEEDED_TARGET_COLUMNS if c not in schema.names]
    if missing:
        raise GateError(f"Target shard {path} missing columns: {missing}")
    if not pa.types.is_int64(schema.field("sample_id").type):
        raise GateError(f"Target sample_id in {path} must be int64, got {schema.field('sample_id').type}")
    for col in ("target_arrival_delay_min", "target_delay_change_min"):
        if not pa.types.is_floating(schema.field(col).type):
            raise GateError(f"Target {col!r} in {path} must be float")
    if not _is_ist_timestamp_type(schema.field("destination_reported_at_ist").type):
        raise GateError(
            f"Target destination_reported_at_ist in {path} must be Asia/Kolkata timestamp, "
            f"got {schema.field('destination_reported_at_ist').type}"
        )


def _validate_context_schema(schema: pa.Schema, path: Path) -> None:
    missing = [c for c in NEEDED_CONTEXT_COLUMNS if c not in schema.names]
    if missing:
        raise GateError(f"Context shard {path} missing columns: {missing}")
    if not pa.types.is_int64(schema.field("sample_id").type):
        raise GateError(f"Context sample_id in {path} must be int64")
    if not _is_string_type(schema.field("journey_id").type):
        raise GateError(f"Context journey_id in {path} must be string")
    if not _is_string_type(schema.field("train_no").type):
        raise GateError(f"Context train_no in {path} must be string (preserving leading zeros)")
    if not _is_ist_timestamp_type(schema.field("prediction_timestamp_ist").type):
        raise GateError(
            f"Context prediction_timestamp_ist in {path} must be Asia/Kolkata timestamp, "
            f"got {schema.field('prediction_timestamp_ist').type}"
        )
    for col in ("current_delay_min", "scheduled_segment_duration_min"):
        if not pa.types.is_floating(schema.field(col).type):
            raise GateError(f"Context {col!r} in {path} must be float")


def _list_parquet_shards(directory: Path, *, label: str) -> list[Path]:
    directory = Path(directory).resolve()
    assert_not_forbidden_path(directory, label=label)
    if not directory.is_dir():
        raise GateError(f"Missing required {label} directory: {directory}")
    files = sorted(directory.glob("*.parquet"))
    if not files:
        raise GateError(f"No parquet shards found in {label}: {directory}")
    for p in files:
        assert_not_forbidden_path(p, label=f"{label} shard")
    return files


def _read_projected_shards(
    paths: Sequence[Path],
    columns: Sequence[str],
    schema_validator: Any,
) -> pd.DataFrame:
    tables: list[pa.Table] = []
    for p in paths:
        assert_not_forbidden_path(p, label="parquet shard")
        schema_validator(pq.read_schema(p), p)
        tables.append(pq.read_table(p, columns=list(columns)))
    return pa.concat_tables(tables, promote_options="default").to_pandas()


def verify_unique_sorted_int64_ids(series: pd.Series, *, label: str) -> tuple[np.ndarray, np.ndarray]:
    """Verify non-null, strictly unique int64 sample_ids and return (sort_order, sorted_ids)."""
    if series.isna().any():
        raise GateError(f"{label} contains {int(series.isna().sum())} null sample_id(s)")
    if series.dtype != np.int64 and str(series.dtype) != "int64":
        raise GateError(f"{label} sample_id has unsafe dtype {series.dtype}, expected int64")
    arr = series.to_numpy(dtype=np.int64, copy=False)
    order = np.argsort(arr, kind="mergesort")
    sorted_ids = arr[order]
    if sorted_ids.size > 1:
        dups = sorted_ids[1:] == sorted_ids[:-1]
        if bool(np.any(dups)):
            raise GateError(f"{label} contains {int(np.count_nonzero(dups))} duplicate sample_id(s)")
    return order, sorted_ids


def assert_bijection(ref_sorted_ids: np.ndarray, other_sorted_ids: np.ndarray, *, ref_label: str, other_label: str) -> None:
    """Prove exact global 1-to-1 sample_id bijection with explicit both-side anti-join counts."""
    if ref_sorted_ids.shape == other_sorted_ids.shape and np.array_equal(ref_sorted_ids, other_sorted_ids):
        return
    only_in_ref = np.setdiff1d(ref_sorted_ids, other_sorted_ids, assume_unique=True)
    only_in_other = np.setdiff1d(other_sorted_ids, ref_sorted_ids, assume_unique=True)
    raise GateError(
        f"Global sample_id bijection failed between {ref_label} (n={ref_sorted_ids.size}) and "
        f"{other_label} (n={other_sorted_ids.size}): "
        f"missing_from_{other_label}={only_in_ref.size}, extra_in_{other_label}={only_in_other.size}"
    )


def _require_finite_f64(series: pd.Series, *, label: str) -> np.ndarray:
    if series.isna().any():
        raise GateError(f"{label} contains {int(series.isna().sum())} null value(s)")
    arr = series.to_numpy(dtype=np.float64, copy=True)
    if arr.size > 0 and not np.all(np.isfinite(arr)):
        raise GateError(f"{label} contains {int(np.count_nonzero(~np.isfinite(arr)))} non-finite value(s)")
    return arr


def _require_nonnull_str(series: pd.Series, *, label: str) -> np.ndarray:
    if series.isna().any():
        raise GateError(f"{label} contains {int(series.isna().sum())} null string value(s)")
    arr = series.astype(str).to_numpy(dtype=object)
    if np.any(arr == ""):
        raise GateError(f"{label} contains empty string value(s)")
    return arr


def _require_nonnull_ist_ns(series: pd.Series, *, label: str) -> np.ndarray:
    if series.isna().any():
        raise GateError(f"{label} contains {int(series.isna().sum())} null timestamp(s)")
    if not isinstance(series.dtype, pd.DatetimeTZDtype):
        raise GateError(f"{label} is not timezone-aware: {series.dtype}")
    ts_ist = series.dt.tz_convert("Asia/Kolkata")
    return pd.DatetimeIndex(ts_ist).as_unit("ns").asi8.copy()


def verify_and_load_e1(
    *,
    comparison_path: Path | None,
    sample_ids_sorted: np.ndarray,
    actual_sorted: np.ndarray,
    m0_sorted: np.ndarray,
    h4_sorted: np.ndarray,
    train_no_sorted: np.ndarray,
    mode: str,
    expected_sha256: str | None = EXPECTED_STAGE3C_COMPARISON_SHA256,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Verify optional Stage 3C comparison.parquet and compute E1 = (H4 + g1_v1) / 2."""
    if comparison_path is None:
        return None, {"included": False, "path": None, "reason": "comparison_path omitted"}

    comparison_path = Path(comparison_path).resolve()
    assert_not_forbidden_path(comparison_path, label="Stage 3C comparison")
    if not comparison_path.is_file():
        return None, {
            "included": False,
            "path": str(comparison_path),
            "reason": f"comparison file missing: {comparison_path}",
        }

    actual_sha = sha256_file(comparison_path)
    if mode == "production" and expected_sha256 is not None and actual_sha != expected_sha256:
        return None, {
            "included": False,
            "path": str(comparison_path),
            "sha256": actual_sha,
            "expected_sha256": expected_sha256,
            "reason": f"SHA-256 mismatch ({actual_sha} != {expected_sha256})",
        }

    req_cols = [
        "sample_id",
        "train_no",
        "actual_delay_min",
        "M0_predicted_delay_min",
        "H4_s1_k10_predicted_delay_min",
        "g1_v1",
    ]
    try:
        schema = pq.read_schema(comparison_path)
        missing = [c for c in req_cols if c not in schema.names]
        if missing:
            return None, {
                "included": False,
                "path": str(comparison_path),
                "sha256": actual_sha,
                "reason": f"missing columns: {missing}",
            }
        if not pa.types.is_int64(schema.field("sample_id").type):
            return None, {
                "included": False,
                "path": str(comparison_path),
                "sha256": actual_sha,
                "reason": f"unsafe sample_id type: {schema.field('sample_id').type}",
            }
        if not _is_string_type(schema.field("train_no").type):
            return None, {
                "included": False,
                "path": str(comparison_path),
                "sha256": actual_sha,
                "reason": f"unsafe train_no type: {schema.field('train_no').type}",
            }
        df = pq.read_table(comparison_path, columns=req_cols).to_pandas()
        order, comp_ids = verify_unique_sorted_int64_ids(df["sample_id"], label="comparison.parquet")
        assert_bijection(sample_ids_sorted, comp_ids, ref_label="validation", other_label="comparison")

        c_train = _require_nonnull_str(df["train_no"], label="comparison.train_no")[order]
        if not np.array_equal(c_train, train_no_sorted):
            return None, {
                "included": False,
                "path": str(comparison_path),
                "sha256": actual_sha,
                "reason": "train_no mismatch against validation features",
            }
        c_actual = _require_finite_f64(df["actual_delay_min"], label="comparison.actual")[order]
        c_m0 = _require_finite_f64(df["M0_predicted_delay_min"], label="comparison.M0")[order]
        c_h4 = _require_finite_f64(df["H4_s1_k10_predicted_delay_min"], label="comparison.H4")[order]
        c_g1 = _require_finite_f64(df["g1_v1"], label="comparison.g1_v1")[order]

        diff_actual = float(np.max(np.abs(c_actual - actual_sorted)))
        diff_m0 = float(np.max(np.abs(c_m0 - m0_sorted)))
        diff_h4 = float(np.max(np.abs(c_h4 - h4_sorted)))
        if max(diff_actual, diff_m0, diff_h4) > IDENTITY_TOL:
            return None, {
                "included": False,
                "path": str(comparison_path),
                "sha256": actual_sha,
                "max_diff_actual": diff_actual,
                "max_diff_m0": diff_m0,
                "max_diff_h4": diff_h4,
                "reason": "parity mismatch on actual/M0/H4 vs independent validation sources",
            }

        e1 = 0.5 * (h4_sorted + c_g1)
        e1_pair_mae = float(np.mean(np.abs(actual_sorted - e1)))
        if mode == "production" and abs(e1_pair_mae - EXPECTED_E1_PAIR_MAE) > BENCHMARK_MAE_TOL:
            return None, {
                "included": False,
                "path": str(comparison_path),
                "sha256": actual_sha,
                "e1_pair_mae": e1_pair_mae,
                "expected_e1_pair_mae": EXPECTED_E1_PAIR_MAE,
                "reason": (
                    f"E1 pair MAE {e1_pair_mae:.8f} deviates from expected {EXPECTED_E1_PAIR_MAE:.8f}"
                ),
            }

        return e1, {
            "included": True,
            "path": str(comparison_path),
            "sha256": actual_sha,
            "expected_sha256": expected_sha256 if mode == "production" else None,
            "rows": int(len(df)),
            "g1_column": "g1_v1",
            "max_diff_actual": diff_actual,
            "max_diff_m0": diff_m0,
            "max_diff_h4": diff_h4,
            "e1_pair_mae": e1_pair_mae,
            "expected_e1_pair_mae": EXPECTED_E1_PAIR_MAE if mode == "production" else None,
        }
    except Exception as exc:
        return None, {
            "included": False,
            "path": str(comparison_path),
            "sha256": actual_sha,
            "reason": f"verification failed: {exc}",
        }


def compute_chronological_split(
    *,
    sample_ids: np.ndarray,
    journey_ids: np.ndarray,
    pred_ts_ns: np.ndarray,
    rep_ts_ns: np.ndarray,
    early_start_ist: pd.Timestamp = EARLY_START_IST,
    split_boundary_ist: pd.Timestamp = SPLIT_BOUNDARY_IST,
    late_end_ist: pd.Timestamp = LATE_END_IST,
) -> dict[str, Any]:
    """Classify whole physical journeys into early [Jan 1, Jan 8), late [Jan 8, Jan 16), or excluded.

    Uses ALL validation context rows per journey for earliest prediction and latest destination_reported_at_ist.
    Midnight Jan 8 00:00:00+05:30 belongs strictly to the late window.
    """
    n = int(sample_ids.size)
    if n == 0:
        raise GateError("Empty dataset passed to chronological split")

    chronology_violations = int(np.count_nonzero(rep_ts_ns < pred_ts_ns))
    if chronology_violations > 0:
        raise GateError(
            f"Chronology violation: {chronology_violations} row(s) have "
            "destination_reported_at_ist < prediction_timestamp_ist"
        )

    t0 = int(early_start_ist.value)
    t1 = int(split_boundary_ist.value)
    t2 = int(late_end_ist.value)

    j_codes, j_uniques = pd.factorize(journey_ids, sort=True)
    n_j = int(j_uniques.size)

    j_min_pred = np.full(n_j, np.iinfo(np.int64).max, dtype=np.int64)
    j_max_pred = np.full(n_j, np.iinfo(np.int64).min, dtype=np.int64)
    j_min_rep = np.full(n_j, np.iinfo(np.int64).max, dtype=np.int64)
    j_max_rep = np.full(n_j, np.iinfo(np.int64).min, dtype=np.int64)
    np.minimum.at(j_min_pred, j_codes, pred_ts_ns)
    np.maximum.at(j_max_pred, j_codes, pred_ts_ns)
    np.minimum.at(j_min_rep, j_codes, rep_ts_ns)
    np.maximum.at(j_max_rep, j_codes, rep_ts_ns)
    j_row_counts = np.bincount(j_codes, minlength=n_j).astype(np.int64)

    j_early = (j_min_pred >= t0) & (j_max_pred < t1) & (j_min_rep >= t0) & (j_max_rep < t1)
    j_late = (j_min_pred >= t1) & (j_max_pred < t2) & (j_min_rep >= t1) & (j_max_rep < t2)
    j_excl = ~(j_early | j_late)

    # Disjointness on journeys
    if bool(np.any(j_early & j_late)):
        raise GateError("Internal error: journey assigned to both early and late windows")

    r_pred_cross = j_excl & (j_min_pred < t1) & (j_max_pred >= t1) & (j_min_pred >= t0) & (j_max_rep < t2)
    r_late_label = j_excl & (~r_pred_cross) & (j_min_pred >= t0) & (j_max_pred < t1) & (j_max_rep >= t1) & (j_max_rep < t2)
    r_outside = j_excl & (~r_pred_cross) & (~r_late_label)

    early_mask = j_early[j_codes]
    late_mask = j_late[j_codes]
    excl_mask = j_excl[j_codes]

    # Explicit zero-overlap proofs on both sample_id and journey_id
    early_sids = sample_ids[early_mask]
    late_sids = sample_ids[late_mask]
    shared_sids = int(np.intersect1d(early_sids, late_sids, assume_unique=True).size)
    shared_jids = int(np.intersect1d(j_uniques[j_early], j_uniques[j_late], assume_unique=True).size)
    if shared_sids != 0 or shared_jids != 0:
        raise GateError(
            f"Chronological leakage detected: shared_sample_ids={shared_sids}, shared_journey_ids={shared_jids}"
        )

    return {
        "early_mask": early_mask,
        "late_mask": late_mask,
        "excluded_mask": excl_mask,
        "summary": {
            "timezone": "Asia/Kolkata",
            "early_window": "[2026-01-01T00:00:00+05:30, 2026-01-08T00:00:00+05:30)",
            "late_window": "[2026-01-08T00:00:00+05:30, 2026-01-16T00:00:00+05:30)",
            "chronology_violations": chronology_violations,
            "shared_sample_ids_early_vs_late": shared_sids,
            "shared_journey_ids_early_vs_late": shared_jids,
            "total_pairs": n,
            "total_journeys": n_j,
            "early_pairs": int(np.count_nonzero(early_mask)),
            "early_journeys": int(np.count_nonzero(j_early)),
            "late_pairs": int(np.count_nonzero(late_mask)),
            "late_journeys": int(np.count_nonzero(j_late)),
            "excluded_pairs": int(np.count_nonzero(excl_mask)),
            "excluded_journeys": int(np.count_nonzero(j_excl)),
            "exclusion_reasons": {
                "predictions_cross_jan8": {
                    "journeys": int(np.count_nonzero(r_pred_cross)),
                    "pairs": int(np.sum(j_row_counts[r_pred_cross])),
                },
                "late_label_after_jan8": {
                    "journeys": int(np.count_nonzero(r_late_label)),
                    "pairs": int(np.sum(j_row_counts[r_late_label])),
                },
                "outside_jan1_jan15_bounds": {
                    "journeys": int(np.count_nonzero(r_outside)),
                    "pairs": int(np.sum(j_row_counts[r_outside])),
                },
            },
        },
    }


def load_and_verify_all_inputs(
    *,
    inputs_dir: Path,
    predictions_dir: Path,
    targets_dir: Path,
    context_dir: Path,
    h4_dir: Path,
    artifacts_dir: Path | None = None,
    h5_eval_dir: Path | None = None,
    comparison_path: Path | None = None,
    mode: str = "production",
    expected_h4_sha256: str | None = EXPECTED_H4_MANIFEST_SHA256,
    expected_stage3c_data_id: str | None = EXPECTED_STAGE3C_DATA_ID,
    expected_comparison_sha256: str | None = EXPECTED_STAGE3C_COMPARISON_SHA256,
    expected_upstream_run_id: str | None = UPSTREAM_RUN_ID,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify lineage, hashes, schemas, global 1-to-1 IDs, parity, and chronology.

    Returns (data_arrays, input_audit).
    """
    h4_info = verify_h4_manifest(
        h4_dir,
        expected_sha256=expected_h4_sha256 if mode == "production" else None,
    )
    inputs_info = verify_stage_manifest(
        inputs_dir,
        expected_stage="inputs",
        expected_run_id=expected_upstream_run_id if mode == "production" else None,
        allowed_prefixes=("validation/features/",),
    )
    preds_info = verify_stage_manifest(
        predictions_dir,
        expected_stage="predictions",
        expected_run_id=expected_upstream_run_id if mode == "production" else None,
        allowed_prefixes=("validation/",),
    )
    lineage = verify_lineage(
        inputs_info=inputs_info,
        predictions_info=preds_info,
        h4_info=h4_info,
        artifacts_dir=artifacts_dir,
        h5_eval_dir=h5_eval_dir,
        expected_stage3c_data_id=expected_stage3c_data_id if mode == "production" else None,
    )

    feature_paths = [Path(f["abs_path"]) for f in inputs_info["verified_files"]]
    pred_paths = [Path(f["abs_path"]) for f in preds_info["verified_files"]]
    target_paths = _list_parquet_shards(targets_dir, label="validation targets")
    context_paths = _list_parquet_shards(context_dir, label="validation context")

    if mode == "production":
        for label, plist in (
            ("features", feature_paths),
            ("predictions", pred_paths),
            ("targets", target_paths),
            ("context", context_paths),
        ):
            if len(plist) != EXPECTED_VALIDATION_PARTITIONS:
                raise GateError(
                    f"Expected {EXPECTED_VALIDATION_PARTITIONS} validation {label} partitions, got {len(plist)}"
                )

    # Check available weather variants across prediction shards
    avail_sets = [tuple(_validate_prediction_schema(pq.read_schema(p), p)) for p in pred_paths]
    if len(set(avail_sets)) != 1:
        raise GateError(f"Inconsistent prediction schema variants across shards: {set(avail_sets)}")
    available_weather = list(avail_sets[0])

    pred_cols = ["sample_id", "m0", "h4"]
    if "H5-A" in available_weather:
        pred_cols.extend(["h5_a", "mask_a"])
    if "H5-B" in available_weather:
        pred_cols.extend(["h5_b", "mask_b"])

    # Load projected columns, sort each independently by int64 sample_id, prove 1-to-1 bijection
    feat_df = _read_projected_shards(feature_paths, NEEDED_FEATURE_COLUMNS, _validate_feature_schema)
    f_ord, f_ids = verify_unique_sorted_int64_ids(feat_df["sample_id"], label="features")

    pred_df = _read_projected_shards(pred_paths, pred_cols, _validate_prediction_schema)
    p_ord, p_ids = verify_unique_sorted_int64_ids(pred_df["sample_id"], label="predictions")
    assert_bijection(f_ids, p_ids, ref_label="features", other_label="predictions")

    targ_df = _read_projected_shards(target_paths, NEEDED_TARGET_COLUMNS, _validate_target_schema)
    t_ord, t_ids = verify_unique_sorted_int64_ids(targ_df["sample_id"], label="targets")
    assert_bijection(f_ids, t_ids, ref_label="features", other_label="targets")

    ctx_df = _read_projected_shards(context_paths, NEEDED_CONTEXT_COLUMNS, _validate_context_schema)
    c_ord, c_ids = verify_unique_sorted_int64_ids(ctx_df["sample_id"], label="context")
    assert_bijection(f_ids, c_ids, ref_label="features", other_label="context")

    # Extract narrow aligned arrays and immediately drop DataFrames to keep memory low
    sample_ids = f_ids
    journey_id = _require_nonnull_str(feat_df["journey_id"], label="features.journey_id")[f_ord]
    train_no = _require_nonnull_str(feat_df["train_no"], label="features.train_no")[f_ord]
    pred_ts_ns = _require_nonnull_ist_ns(feat_df["prediction_timestamp_ist"], label="features.prediction_timestamp_ist")[f_ord]
    current_delay_min = _require_finite_f64(feat_df["current_delay_min"], label="features.current_delay_min")[f_ord]
    sched_dur_min = _require_finite_f64(
        feat_df["scheduled_segment_duration_min"], label="features.scheduled_segment_duration_min"
    )[f_ord]
    fog_a = feat_df["fog_a"].to_numpy(dtype=np.float64, na_value=np.nan)[f_ord]
    fog_b = feat_df["fog_b"].to_numpy(dtype=np.float64, na_value=np.nan)[f_ord]
    route_cov = feat_df["route_weather_coverage"].to_numpy(dtype=np.float64, na_value=np.nan)[f_ord]
    # Also compute local IST date strings directly from tz-aware series
    pred_dates_ist = (
        feat_df["prediction_timestamp_ist"]
        .dt.tz_convert("Asia/Kolkata")
        .dt.strftime("%Y-%m-%d")
        .to_numpy(dtype=object)[f_ord]
    )
    del feat_df

    # Cross-check shared fields against context
    ctx_journey = _require_nonnull_str(ctx_df["journey_id"], label="context.journey_id")[c_ord]
    ctx_train = _require_nonnull_str(ctx_df["train_no"], label="context.train_no")[c_ord]
    ctx_pred_ts_ns = _require_nonnull_ist_ns(ctx_df["prediction_timestamp_ist"], label="context.prediction_timestamp_ist")[c_ord]
    ctx_cur_delay = _require_finite_f64(ctx_df["current_delay_min"], label="context.current_delay_min")[c_ord]
    ctx_sched_dur = _require_finite_f64(
        ctx_df["scheduled_segment_duration_min"], label="context.scheduled_segment_duration_min"
    )[c_ord]
    del ctx_df

    if not np.array_equal(journey_id, ctx_journey):
        raise GateError("Shared field mismatch: features.journey_id != context.journey_id")
    if not np.array_equal(train_no, ctx_train):
        raise GateError("Shared field mismatch: features.train_no != context.train_no")
    if not np.array_equal(pred_ts_ns, ctx_pred_ts_ns):
        raise GateError("Shared field mismatch: features.prediction_timestamp_ist != context.prediction_timestamp_ist")
    max_cur_delay_diff = float(np.max(np.abs(current_delay_min - ctx_cur_delay)))
    max_sched_dur_diff = float(np.max(np.abs(sched_dur_min - ctx_sched_dur)))
    if max(max_cur_delay_diff, max_sched_dur_diff) > IDENTITY_TOL:
        raise GateError(
            f"Shared field mismatch vs context: max_cur_delay_diff={max_cur_delay_diff:.3e}, "
            f"max_sched_dur_diff={max_sched_dur_diff:.3e}"
        )
    del ctx_journey, ctx_train, ctx_pred_ts_ns, ctx_cur_delay, ctx_sched_dur

    # Targets
    actual = _require_finite_f64(targ_df["target_arrival_delay_min"], label="targets.target_arrival_delay_min")[t_ord]
    target_change = _require_finite_f64(targ_df["target_delay_change_min"], label="targets.target_delay_change_min")[t_ord]
    rep_ts_ns = _require_nonnull_ist_ns(
        targ_df["destination_reported_at_ist"], label="targets.destination_reported_at_ist"
    )[t_ord]
    del targ_df

    # Units & swapped-truth gate: target_arrival_delay_min - current_delay_min == target_delay_change_min
    target_identity_max_diff = float(np.max(np.abs((actual - current_delay_min) - target_change)))
    if target_identity_max_diff > IDENTITY_TOL:
        raise GateError(
            "Target identity/units check failed: max |(target_arrival_delay_min - current_delay_min) "
            f"- target_delay_change_min| = {target_identity_max_diff:.6e} > {IDENTITY_TOL}"
        )
    del target_change

    # Predictions
    m0 = _require_finite_f64(pred_df["m0"], label="predictions.m0")[p_ord]
    h4 = _require_finite_f64(pred_df["h4"], label="predictions.h4")[p_ord]
    m0_diff = float(np.max(np.abs(m0 - current_delay_min)))
    if m0_diff > IDENTITY_TOL:
        raise GateError(f"M0 parity failed: max |m0 - current_delay_min| = {m0_diff:.6e} > {IDENTITY_TOL}")

    weather_preds: dict[str, np.ndarray] = {}
    weather_masks: dict[str, np.ndarray] = {}
    mask_audit: dict[str, Any] = {}
    for var_name, pred_col, mask_col in (("H5-A", "h5_a", "mask_a"), ("H5-B", "h5_b", "mask_b")):
        if var_name not in available_weather:
            continue
        w_pred = _require_finite_f64(pred_df[pred_col], label=f"predictions.{pred_col}")[p_ord]
        if pred_df[mask_col].isna().any():
            raise GateError(f"predictions.{mask_col} contains null values")
        raw_mask = pred_df[mask_col].to_numpy(dtype=np.int64, copy=False)[p_ord]
        if int(np.min(raw_mask)) < 0 or int(np.max(raw_mask)) > 31:
            raise GateError(
                f"predictions.{mask_col} outside valid 0..31 range: [{int(np.min(raw_mask))}, {int(np.max(raw_mask))}]"
            )
        w_mask = raw_mask.astype(np.uint8, copy=True)

        # Zero-mask parity gate
        zero_mask = w_mask == 0
        n_zero = int(np.count_nonzero(zero_mask))
        zero_max_diff = float(np.max(np.abs(w_pred[zero_mask] - h4[zero_mask]))) if n_zero > 0 else 0.0
        if zero_max_diff > IDENTITY_TOL:
            raise GateError(
                f"{var_name} zero-mask parity violation: {n_zero} mask==0 rows have "
                f"max |{pred_col} - h4| = {zero_max_diff:.6e} > {IDENTITY_TOL}"
            )

        abs_adj = np.abs(w_pred - h4)
        active = w_mask > 0
        changed = abs_adj > TIE_TOL
        n_active = int(np.count_nonzero(active))
        n_changed = int(np.count_nonzero(changed))
        n_active_unchanged = int(np.count_nonzero(active & (~changed)))

        med_all, p90_all = np.quantile(abs_adj, [0.50, 0.90], method="linear")
        if n_active > 0:
            med_act, p90_act = np.quantile(abs_adj[active], [0.50, 0.90], method="linear")
        else:
            med_act, p90_act = 0.0, 0.0
        if n_changed > 0:
            med_chg, p90_chg = np.quantile(abs_adj[changed], [0.50, 0.90], method="linear")
        else:
            med_chg, p90_chg = 0.0, 0.0

        weather_preds[var_name] = w_pred
        weather_masks[var_name] = w_mask
        mask_audit[var_name] = {
            "total_pairs": int(sample_ids.size),
            "mask_min": int(np.min(w_mask)),
            "mask_max": int(np.max(w_mask)),
            "zero_mask_pairs": n_zero,
            "zero_mask_max_abs_diff_vs_h4": zero_max_diff,
            "eligible_active_pairs": n_active,
            "eligible_active_fraction": float(n_active / sample_ids.size),
            "active_unchanged_pairs": n_active_unchanged,
            "changed_pairs": n_changed,
            "changed_fraction": float(n_changed / sample_ids.size),
            "median_abs_adj_all_min": float(med_all),
            "p90_abs_adj_all_min": float(p90_all),
            "median_abs_adj_active_min": float(med_act),
            "p90_abs_adj_active_min": float(p90_act),
            "median_abs_adj_changed_min": float(med_chg),
            "p90_abs_adj_changed_min": float(p90_chg),
        }
    del pred_df

    # Validate fog_a / fog_b / route_weather_coverage value domains (allow NaN for missing)
    valid_fa = fog_a[~np.isnan(fog_a)]
    if valid_fa.size > 0 and not np.all(np.isin(valid_fa, [0.0, 1.0])):
        raise GateError("Unexpected values in fog_a outside {0, 1, NaN}")
    valid_fb = fog_b[~np.isnan(fog_b)]
    if valid_fb.size > 0 and not np.all(np.isin(valid_fb, [0.0, 1.0, 2.0])):
        raise GateError("Unexpected values in fog_b outside {0, 1, 2, NaN}")
    valid_rc = route_cov[~np.isnan(route_cov)]
    if valid_rc.size > 0 and (np.any(~np.isfinite(valid_rc)) or np.any(valid_rc < -1e-12) or np.any(valid_rc > 1.0 + 1e-12)):
        raise GateError("Unexpected values in route_weather_coverage outside [0, 1]")

    # Population & benchmark verification
    n_pairs = int(sample_ids.size)
    n_journeys = int(pd.Series(journey_id).nunique())
    n_trains = int(pd.Series(train_no).nunique())
    distinct_dates = sorted(set(pred_dates_ist.tolist()))

    # Compute reference benchmark MAEs
    m0_pair_mae = float(np.mean(np.abs(actual - m0)))
    h4_pair_mae = float(np.mean(np.abs(actual - h4)))
    j_codes_all, j_uniq_all = pd.factorize(journey_id, sort=True)
    j_cnt_all = np.bincount(j_codes_all, minlength=j_uniq_all.size).astype(np.float64)
    h4_journey_mae = float(np.mean(np.bincount(j_codes_all, weights=np.abs(actual - h4), minlength=j_uniq_all.size) / j_cnt_all))

    h5_pair_maes = {
        v: float(np.mean(np.abs(actual - weather_preds[v]))) for v in available_weather
    }

    if mode == "production":
        if n_pairs != EXPECTED_VALIDATION_ROWS:
            raise GateError(f"Expected {EXPECTED_VALIDATION_ROWS} pairs, got {n_pairs}")
        if n_journeys != EXPECTED_VALIDATION_JOURNEYS:
            raise GateError(f"Expected {EXPECTED_VALIDATION_JOURNEYS} journeys, got {n_journeys}")
        if n_trains != EXPECTED_VALIDATION_TRAINS:
            raise GateError(f"Expected {EXPECTED_VALIDATION_TRAINS} trains, got {n_trains}")
        if len(distinct_dates) != EXPECTED_VALIDATION_DATES:
            raise GateError(f"Expected {EXPECTED_VALIDATION_DATES} IST dates, got {len(distinct_dates)}")
        if distinct_dates[0] != "2026-01-01" or distinct_dates[-1] != "2026-01-15":
            raise GateError(f"Unexpected date span: {distinct_dates[0]} .. {distinct_dates[-1]}")
        if abs(m0_pair_mae - BENCHMARK_M0_PAIR_MAE) > BENCHMARK_MAE_TOL:
            raise GateError(f"M0 pair MAE mismatch: {m0_pair_mae:.8f} vs {BENCHMARK_M0_PAIR_MAE:.8f}")
        if abs(h4_pair_mae - BENCHMARK_H4_PAIR_MAE) > BENCHMARK_MAE_TOL:
            raise GateError(f"H4 pair MAE mismatch: {h4_pair_mae:.8f} vs {BENCHMARK_H4_PAIR_MAE:.8f}")
        if abs(h4_journey_mae - BENCHMARK_H4_JOURNEY_MAE) > BENCHMARK_MAE_TOL:
            raise GateError(f"H4 journey MAE mismatch: {h4_journey_mae:.8f} vs {BENCHMARK_H4_JOURNEY_MAE:.8f}")
        if "H5-A" in h5_pair_maes and abs(round(h5_pair_maes["H5-A"], 3) - REPORTED_H5_A_PAIR_MAE_3DP) > 1e-9:
            raise GateError(f"H5-A 3dp MAE mismatch: {h5_pair_maes['H5-A']:.8f} vs {REPORTED_H5_A_PAIR_MAE_3DP}")
        if "H5-B" in h5_pair_maes and abs(round(h5_pair_maes["H5-B"], 3) - REPORTED_H5_B_PAIR_MAE_3DP) > 1e-9:
            raise GateError(f"H5-B 3dp MAE mismatch: {h5_pair_maes['H5-B']:.8f} vs {REPORTED_H5_B_PAIR_MAE_3DP}")

    # Optional E1 verification
    e1_pred, e1_audit = verify_and_load_e1(
        comparison_path=comparison_path,
        sample_ids_sorted=sample_ids,
        actual_sorted=actual,
        m0_sorted=m0,
        h4_sorted=h4,
        train_no_sorted=train_no,
        mode=mode,
        expected_sha256=expected_comparison_sha256,
    )

    # Chronological split
    chrono = compute_chronological_split(
        sample_ids=sample_ids,
        journey_ids=journey_id,
        pred_ts_ns=pred_ts_ns,
        rep_ts_ns=rep_ts_ns,
    )

    # Hash target and context shards for audit & re-check
    target_hashes = [
        {"rel_path": p.name, "abs_path": str(p), "bytes": int(p.stat().st_size), "sha256": sha256_file(p)}
        for p in target_paths
    ]
    context_hashes = [
        {"rel_path": p.name, "abs_path": str(p), "bytes": int(p.stat().st_size), "sha256": sha256_file(p)}
        for p in context_paths
    ]

    # Compare H5 unrounded local reference if present
    unrounded_refs = ((lineage.get("h5_eval_reference") or {}).get("unrounded_pair_mae_refs")) or {}
    benchmark_checks = {
        "M0_pair_mae": {
            "measured": m0_pair_mae,
            "expected": BENCHMARK_M0_PAIR_MAE if mode == "production" else None,
            "abs_diff": abs(m0_pair_mae - BENCHMARK_M0_PAIR_MAE) if mode == "production" else None,
        },
        "H4_pair_mae": {
            "measured": h4_pair_mae,
            "expected": BENCHMARK_H4_PAIR_MAE if mode == "production" else None,
            "abs_diff": abs(h4_pair_mae - BENCHMARK_H4_PAIR_MAE) if mode == "production" else None,
        },
        "H4_journey_mae": {
            "measured": h4_journey_mae,
            "expected": BENCHMARK_H4_JOURNEY_MAE if mode == "production" else None,
            "abs_diff": abs(h4_journey_mae - BENCHMARK_H4_JOURNEY_MAE) if mode == "production" else None,
        },
    }
    for v in available_weather:
        ref_unrounded = unrounded_refs.get(v)
        rep_3dp = REPORTED_H5_A_PAIR_MAE_3DP if v == "H5-A" else REPORTED_H5_B_PAIR_MAE_3DP
        benchmark_checks[f"{v}_pair_mae"] = {
            "measured": h5_pair_maes[v],
            "reported_3dp": rep_3dp,
            "unrounded_local_eval_ref": ref_unrounded,
            "abs_diff_vs_local_eval": abs(h5_pair_maes[v] - ref_unrounded) if ref_unrounded is not None else None,
        }

    negative_delay_counts = {
        "actual_lt_0": int(np.count_nonzero(actual < 0.0)),
        "current_delay_lt_0": int(np.count_nonzero(current_delay_min < 0.0)),
        "h4_lt_0": int(np.count_nonzero(h4 < 0.0)),
    }

    data = {
        "sample_id": sample_ids,
        "journey_id": journey_id,
        "train_no": train_no,
        "pred_ts_ns": pred_ts_ns,
        "rep_ts_ns": rep_ts_ns,
        "pred_date_ist": pred_dates_ist,
        "current_delay_min": current_delay_min,
        "scheduled_segment_duration_min": sched_dur_min,
        "fog_a": fog_a,
        "fog_b": fog_b,
        "route_weather_coverage": route_cov,
        "actual": actual,
        "m0": m0,
        "h4": h4,
        "e1": e1_pred,
        "weather_preds": weather_preds,
        "weather_masks": weather_masks,
        "available_weather": available_weather,
        "early_mask": chrono["early_mask"],
        "late_mask": chrono["late_mask"],
        "excluded_mask": chrono["excluded_mask"],
    }

    audit = {
        "mode": mode,
        "h4": h4_info,
        "lineage": lineage,
        "available_weather_variants": available_weather,
        "e1": e1_audit,
        "population": {
            "pairs": n_pairs,
            "journeys": n_journeys,
            "trains": n_trains,
            "distinct_dates_ist": distinct_dates,
            "date_count": len(distinct_dates),
            "partitions": {
                "features": len(feature_paths),
                "predictions": len(pred_paths),
                "targets": len(target_paths),
                "context": len(context_paths),
            },
            "negative_delay_counts": negative_delay_counts,
        },
        "parity_checks": {
            "m0_max_abs_diff_vs_current_delay": m0_diff,
            "target_identity_max_abs_diff": target_identity_max_diff,
            "context_max_cur_delay_diff": max_cur_delay_diff,
            "context_max_sched_dur_diff": max_sched_dur_diff,
        },
        "benchmarks": benchmark_checks,
        "mask_and_adjustment_audit": mask_audit,
        "chronological_split": chrono["summary"],
        "consumed_files": {
            "h4_manifest": {"abs_path": h4_info["manifest_path"], "sha256": h4_info["manifest_sha256"]},
            "inputs_manifest": {"abs_path": inputs_info["manifest_path"], "sha256": inputs_info["manifest_sha256"]},
            "predictions_manifest": {"abs_path": preds_info["manifest_path"], "sha256": preds_info["manifest_sha256"]},
            "features_shards": inputs_info["verified_files"],
            "predictions_shards": preds_info["verified_files"],
            "targets_shards": target_hashes,
            "context_shards": context_hashes,
            "comparison_parquet": (
                {"abs_path": e1_audit["path"], "sha256": e1_audit["sha256"]}
                if e1_audit.get("included")
                else None
            ),
        },
    }
    return data, audit


def reverify_consumed_input_hashes(input_audit: Mapping[str, Any]) -> dict[str, Any]:
    """Re-hash every consumed input file after scoring to prove no concurrent mutation."""
    cf = input_audit["consumed_files"]
    checked = 0
    for key in ("h4_manifest", "inputs_manifest", "predictions_manifest", "comparison_parquet"):
        item = cf.get(key)
        if item is None:
            continue
        actual = sha256_file(Path(item["abs_path"]))
        if actual != item["sha256"]:
            raise GateError(f"Consumed input changed during run ({key}): {item['abs_path']}")
        checked += 1
    for list_key in ("features_shards", "predictions_shards", "targets_shards", "context_shards"):
        for item in cf.get(list_key, []):
            actual = sha256_file(Path(item["abs_path"]))
            if actual != item["sha256"]:
                raise GateError(f"Consumed shard changed during run ({list_key}): {item['abs_path']}")
            checked += 1
    return {"files_reverified": checked, "passed": True}


def check_existing_output_for_reuse(
    output_dir: Path,
    *,
    expected_run_id: str,
    expected_config_hash: str,
    expected_lineage_fingerprints: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Reuse an existing output directory ONLY if complete, verified, and identical.

    Never overwrite partial, corrupt, or non-identical directories.
    """
    output_dir = Path(output_dir).resolve()
    if not output_dir.exists():
        return None
    if not output_dir.is_dir():
        raise PartialRunError(f"Output path exists and is not a directory: {output_dir}")
    manifest_path = output_dir / "manifest.json"
    if not manifest_path.is_file():
        raise PartialRunError(
            f"Partial/unmanifested output directory exists at {output_dir}; refusing to overwrite."
        )
    try:
        manifest = load_json_strict(manifest_path, label="existing run manifest")
    except GateError as exc:
        raise PartialRunError(f"Corrupt manifest at {manifest_path}: {exc}") from exc

    if manifest.get("status") not in ("complete", "partial"):
        raise PartialRunError(
            f"Existing output at {output_dir} has status={manifest.get('status')!r}; refusing to overwrite."
        )
    if manifest.get("experiment") != EXPERIMENT_NAME or manifest.get("run_id") != expected_run_id:
        raise PartialRunError(f"Existing output identity mismatch at {output_dir}; refusing to overwrite.")
    if manifest.get("config_hash") != expected_config_hash:
        raise PartialRunError(f"Existing output config_hash differs at {output_dir}; refusing to overwrite.")
    if manifest.get("source_lineage") != ensure_json_finite(dict(expected_lineage_fingerprints)):
        raise PartialRunError(f"Existing output source_lineage differs at {output_dir}; refusing to overwrite.")

    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise PartialRunError(f"Existing manifest at {manifest_path} has invalid 'files' list")
    for entry in files:
        rel = _norm_rel(str(entry.get("path", "")))
        full = (output_dir / rel).resolve()
        if not full.is_file():
            raise PartialRunError(f"Existing output missing file {rel}")
        if int(full.stat().st_size) != int(entry.get("bytes", -1)):
            raise PartialRunError(f"Existing output size mismatch for {rel}")
        if sha256_file(full) != entry.get("sha256"):
            raise PartialRunError(f"Existing output SHA-256 mismatch for {rel}")

    return {
        "reused": True,
        "output_dir": str(output_dir),
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "manifest": manifest,
    }


def make_temp_sibling_dir(target_dir: Path) -> Path:
    target_dir = Path(target_dir).resolve()
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = target_dir.parent / f".tmp_{target_dir.name}_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    tmp_dir.mkdir(parents=False, exist_ok=False)
    return tmp_dir


def atomic_publish_dir(tmp_dir: Path, target_dir: Path) -> None:
    target_dir = Path(target_dir).resolve()
    tmp_dir = Path(tmp_dir).resolve()
    if target_dir.exists():
        raise PartialRunError(f"Target directory already exists before publish: {target_dir}")
    os.replace(tmp_dir, target_dir)


def cleanup_dir_quiet(path: Path | None) -> None:
    if path is not None and Path(path).exists():
        shutil.rmtree(path, ignore_errors=True)
