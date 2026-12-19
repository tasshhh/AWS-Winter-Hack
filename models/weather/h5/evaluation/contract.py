"""Contract H5-v1 constants, lineage/hash verification, and atomic publishing."""

from __future__ import annotations

from dataclasses import dataclass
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
import tempfile
from typing import Any, Mapping
import uuid

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

CONTRACT_VERSION = "H5-v1"
RELEASE_NAME = "V2.2"
DEFAULT_RUN_ID = "h5_v1"
STAGE_NAME = "evaluation"

EXPECTED_STAGE3C_DATA_ID = "987c977bef815ff2b7515afabe5b8152138c98b619ed49d48f9f38008eeec2bc"
EXPECTED_H4_MANIFEST_SHA256 = "fe262467bc763770b7e58019a7baf91f545353b569346d51021af1b66d170428"
EXPECTED_STAGE3C_COMPARISON_SHA256 = (
    "46c156b77fe237664641aed6a6b3bd8ac0e0599708d6bfd92d1c2fa81843c800"
)
EXPECTED_E1_PAIR_MAE = 19.50625314
EARLIER_TUNED_E1_BACKGROUND_MAE = 19.4987

H4_TABLE_NAMES: tuple[str, ...] = (
    "L1.parquet",
    "L2.parquet",
    "L3.parquet",
    "L4.parquet",
    "L5.parquet",
)

EXPECTED_VALIDATION_ROWS = 1_518_787
EXPECTED_VALIDATION_JOURNEYS = 15_702
EXPECTED_VALIDATION_TRAINS = 1_683
EXPECTED_VALIDATION_PARTITIONS = 39

BENCHMARK_M0_PAIR_MAE = 28.25351020
BENCHMARK_H4_PAIR_MAE = 19.73518360
BENCHMARK_H4_JOURNEY_MAE = 15.86856194
BENCHMARK_H4_WORSE_ALL = 254
BENCHMARK_SERVICES_ALL = 1_683
BENCHMARK_H4_WORSE_GE10 = 76
BENCHMARK_SERVICES_GE10 = 923

BENCHMARK_MAE_TOL = 1e-6
IDENTITY_TOL = 1e-8
TIE_TOL = 1e-8
RECONCILIATION_TOL = 1e-9

PROVISIONAL_GAIN_BENCHMARK_SEC = 30.0
PROVISIONAL_GAIN_BENCHMARK_MIN = 0.5

DELAY_EDGES: tuple[float, ...] = (0.0, 15.0, 30.0, 60.0, 120.0, 240.0)
DURATION_EDGES: tuple[float, ...] = (30.0, 60.0, 120.0, 240.0, 480.0)

FEATURE_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "journey_id",
    "train_no",
    "train_type_normalized",
    "current_station_code",
    "destination_station_code",
    "current_zone",
    "destination_zone",
    "current_delay_min",
    "scheduled_segment_duration_min",
    "delay_bucket",
    "duration_bucket",
    "prediction_timestamp_ist",
    "journey_date",
    "fog_a",
    "fog_b",
    "route_weather_coverage",
)

PREDICTION_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "m0",
    "h4",
    "h5_a",
    "h5_b",
    "mask_a",
    "mask_b",
    "l1_support",
)

REQUIRED_TARGET_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "target_arrival_delay_min",
    "target_delay_change_min",
)

FORBIDDEN_PATH_TOKENS: tuple[str, ...] = ("test", "boundary_quarantine")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class ContractError(ValueError):
    """Fail-closed error raised on contract, schema, alignment, or lineage defects."""


class PartialRunError(RuntimeError):
    """Raised when an existing output directory is partial, corrupt, or non-identical."""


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
    """Validate and convert objects to strictly finite JSON primitives."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if not math.isfinite(fval):
            raise ContractError(f"Non-finite floating value at {path}: {value!r}")
        return fval
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise ContractError(f"Non-string JSON key at {path}: {k!r}")
            out[k] = ensure_json_finite(v, f"{path}.{k}")
        return out
    if isinstance(value, (list, tuple)):
        return [ensure_json_finite(item, f"{path}[{idx}]") for idx, item in enumerate(value)]
    if isinstance(value, np.ndarray):
        return ensure_json_finite(value.tolist(), path)
    raise ContractError(f"Unsupported non-JSON type {type(value).__name__} at {path}")


def write_json_strict(path: Path, payload: Mapping[str, Any]) -> str:
    clean = ensure_json_finite(dict(payload))
    text = json.dumps(clean, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    raw = text.encode("utf-8")
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def load_json_strict(path: Path, *, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise ContractError(f"Missing required {label}: {path}")

    def _reject_const(tok: str) -> Any:
        raise ContractError(f"Non-finite JSON token {tok!r} in {label}: {path}")

    try:
        data = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_const)
    except ContractError:
        raise
    except Exception as exc:
        raise ContractError(f"Malformed JSON in {label} ({path}): {exc}") from exc
    if not isinstance(data, dict):
        raise ContractError(f"{label} ({path}) must be a JSON object")
    return data


def assert_not_forbidden_path(path: Path, *, label: str) -> None:
    """Block any accidental access to test or boundary_quarantine directories."""
    parts = [p.lower() for p in path.resolve().parts]
    for token in FORBIDDEN_PATH_TOKENS:
        if token in parts:
            raise ContractError(
                f"Forbidden path segment {token!r} in {label}: {path.resolve()}"
            )


def _is_valid_sha256(value: Any) -> bool:
    return isinstance(value, str) and bool(SHA256_RE.match(value))


def verify_h4_artifacts(
    h4_dir: Path,
    *,
    expected_manifest_sha256: str | None = EXPECTED_H4_MANIFEST_SHA256,
) -> dict[str, Any]:
    """Independently hash and verify H4 manifest and L1..L5 lookup tables."""
    h4_dir = h4_dir.resolve()
    manifest_path = h4_dir / "manifest.json"
    if not manifest_path.is_file():
        raise ContractError(f"Missing H4 manifest: {manifest_path}")
    manifest_sha = sha256_file(manifest_path)
    if expected_manifest_sha256 is not None and manifest_sha != expected_manifest_sha256:
        raise ContractError(
            f"H4 manifest SHA-256 mismatch: expected {expected_manifest_sha256}, "
            f"got {manifest_sha} ({manifest_path})"
        )
    manifest = load_json_strict(manifest_path, label="H4 manifest")
    files_meta = manifest.get("files")
    if not isinstance(files_meta, dict):
        raise ContractError(f"H4 manifest missing 'files' object: {manifest_path}")

    verified_tables: dict[str, dict[str, Any]] = {}
    for level in ("L1", "L2", "L3", "L4", "L5"):
        entry = files_meta.get(level)
        if not isinstance(entry, dict):
            raise ContractError(f"H4 manifest missing table entry for {level}")
        rel_path = entry.get("path", f"{level}.parquet")
        table_path = h4_dir / rel_path
        if not table_path.is_file():
            raise ContractError(f"Missing H4 table {level}: {table_path}")
        actual_sha = sha256_file(table_path)
        expected_sha = entry.get("sha256")
        if expected_sha and actual_sha != expected_sha:
            raise ContractError(
                f"H4 table {level} SHA-256 mismatch: expected {expected_sha}, got {actual_sha}"
            )
        actual_rows = pq.read_metadata(table_path).num_rows
        expected_rows = entry.get("rows")
        if expected_rows is not None and int(actual_rows) != int(expected_rows):
            raise ContractError(
                f"H4 table {level} row count mismatch: expected {expected_rows}, got {actual_rows}"
            )
        verified_tables[level] = {
            "path": str(table_path),
            "bytes": table_path.stat().st_size,
            "sha256": actual_sha,
            "rows": int(actual_rows),
        }

    return {
        "h4_dir": str(h4_dir),
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_sha,
        "contract_version": manifest.get("contract_version"),
        "release": manifest.get("release"),
        "tables": verified_tables,
    }


def _normalize_rel_path(rel_path: str) -> str:
    return rel_path.replace("\\", "/").lstrip("./")


def verify_stage_manifest(
    stage_dir: Path,
    *,
    expected_stage: str,
    expected_run_id: str | None = None,
    allowed_prefixes: tuple[str, ...] | None = None,
    require_complete_file_set_for_prefixes: bool = True,
) -> dict[str, Any]:
    """Verify an upstream stage manifest and hash-check permitted files."""
    stage_dir = stage_dir.resolve()
    manifest_path = stage_dir / "manifest.json"
    if not manifest_path.is_file():
        raise ContractError(f"Missing upstream {expected_stage} manifest: {manifest_path}")
    manifest_sha = sha256_file(manifest_path)
    manifest = load_json_strict(manifest_path, label=f"{expected_stage} manifest")

    if manifest.get("status") != "complete":
        raise ContractError(
            f"Upstream {expected_stage} status is {manifest.get('status')!r}, expected 'complete'"
        )
    if manifest.get("contract") != CONTRACT_VERSION:
        raise ContractError(
            f"Upstream {expected_stage} contract is {manifest.get('contract')!r}, "
            f"expected {CONTRACT_VERSION!r}"
        )
    if manifest.get("release") != RELEASE_NAME:
        raise ContractError(
            f"Upstream {expected_stage} release is {manifest.get('release')!r}, "
            f"expected {RELEASE_NAME!r}"
        )
    if manifest.get("stage") != expected_stage:
        raise ContractError(
            f"Upstream manifest stage is {manifest.get('stage')!r}, expected {expected_stage!r}"
        )
    if expected_run_id is not None and manifest.get("run_id") != expected_run_id:
        raise ContractError(
            f"Upstream {expected_stage} run_id is {manifest.get('run_id')!r}, "
            f"expected {expected_run_id!r}"
        )
    if not manifest.get("data_id") or not isinstance(manifest.get("data_id"), str):
        raise ContractError(f"Upstream {expected_stage} manifest missing valid data_id")
    if not _is_valid_sha256(manifest.get("h4_manifest_sha256")):
        raise ContractError(
            f"Upstream {expected_stage} manifest missing valid h4_manifest_sha256"
        )

    files_list = manifest.get("files")
    if not isinstance(files_list, list) or not files_list:
        raise ContractError(f"Upstream {expected_stage} manifest missing non-empty 'files' list")

    verified_files: list[dict[str, Any]] = []
    listed_rel_paths: set[str] = set()
    for entry in files_list:
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            raise ContractError(f"Invalid file entry in {expected_stage} manifest: {entry!r}")
        rel_norm = _normalize_rel_path(entry["path"])
        if rel_norm in listed_rel_paths:
            raise ContractError(
                f"Duplicate file path {rel_norm!r} in {expected_stage} manifest"
            )
        listed_rel_paths.add(rel_norm)

        if allowed_prefixes is not None and not any(
            rel_norm.startswith(prefix) for prefix in allowed_prefixes
        ):
            continue

        full_path = (stage_dir / rel_norm).resolve()
        try:
            full_path.relative_to(stage_dir)
        except ValueError as exc:
            raise ContractError(
                f"Manifest path escapes stage directory: {rel_norm!r}"
            ) from exc
        assert_not_forbidden_path(full_path, label=f"{expected_stage} file")
        if not full_path.is_file():
            raise ContractError(
                f"Missing file declared in {expected_stage} manifest: {full_path}"
            )

        actual_bytes = full_path.stat().st_size
        expected_bytes = entry.get("bytes")
        if expected_bytes is None or int(actual_bytes) != int(expected_bytes):
            raise ContractError(
                f"Byte size mismatch for {expected_stage}/{rel_norm}: "
                f"expected {expected_bytes}, got {actual_bytes}"
            )

        expected_sha = entry.get("sha256")
        if not _is_valid_sha256(expected_sha):
            raise ContractError(f"Invalid sha256 in {expected_stage} manifest for {rel_norm}")
        actual_sha = sha256_file(full_path)
        if actual_sha != expected_sha:
            raise ContractError(
                f"SHA-256 mismatch for {expected_stage}/{rel_norm}: "
                f"expected {expected_sha}, got {actual_sha}"
            )

        actual_rows: int | None = None
        if full_path.suffix.lower() == ".parquet":
            actual_rows = int(pq.read_metadata(full_path).num_rows)
            expected_rows = entry.get("rows")
            if expected_rows is None or int(expected_rows) != actual_rows:
                raise ContractError(
                    f"Parquet row count mismatch for {expected_stage}/{rel_norm}: "
                    f"expected {expected_rows}, got {actual_rows}"
                )

        verified_files.append(
            {
                "rel_path": rel_norm,
                "abs_path": str(full_path),
                "bytes": int(actual_bytes),
                "sha256": actual_sha,
                "rows": actual_rows,
            }
        )

    if not verified_files:
        raise ContractError(
            f"No permitted files matched prefixes {allowed_prefixes!r} in {expected_stage} manifest"
        )

    if require_complete_file_set_for_prefixes and allowed_prefixes is not None:
        verified_rel_set = {f["rel_path"] for f in verified_files}
        for prefix in allowed_prefixes:
            subdir = stage_dir / prefix.rstrip("/")
            if subdir.is_dir():
                for disk_file in sorted(subdir.glob("*.parquet")):
                    rel_disk = _normalize_rel_path(str(disk_file.relative_to(stage_dir)))
                    if rel_disk not in verified_rel_set:
                        raise ContractError(
                            f"Unlisted parquet file present on disk in {expected_stage}: {disk_file}"
                        )

    return {
        "stage_dir": str(stage_dir),
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_sha,
        "manifest": manifest,
        "verified_files": sorted(verified_files, key=lambda x: x["rel_path"]),
    }


def verify_lineage_consistency(
    *,
    inputs_info: Mapping[str, Any],
    predictions_info: Mapping[str, Any],
    h4_info: Mapping[str, Any],
    artifacts_dir: Path | None = None,
    expected_stage3c_data_id: str | None = EXPECTED_STAGE3C_DATA_ID,
) -> dict[str, Any]:
    """Verify consistent ancestry across direct and indirect upstream manifests."""
    in_m = inputs_info["manifest"]
    pred_m = predictions_info["manifest"]
    h4_sha = h4_info["manifest_sha256"]

    if in_m["h4_manifest_sha256"] != h4_sha:
        raise ContractError(
            f"Agent 1 inputs h4_manifest_sha256 ({in_m['h4_manifest_sha256']}) "
            f"!= verified H4 manifest SHA-256 ({h4_sha})"
        )
    if pred_m["h4_manifest_sha256"] != h4_sha:
        raise ContractError(
            f"Agent 3 predictions h4_manifest_sha256 ({pred_m['h4_manifest_sha256']}) "
            f"!= verified H4 manifest SHA-256 ({h4_sha})"
        )

    if in_m["data_id"] != pred_m["data_id"]:
        raise ContractError(
            f"data_id mismatch between Agent 1 inputs ({in_m['data_id']}) "
            f"and Agent 3 predictions ({pred_m['data_id']})"
        )

    stage3c_data_id_matches: bool | None = None
    if expected_stage3c_data_id is not None:
        stage3c_data_id_matches = in_m["data_id"] == expected_stage3c_data_id

    pred_upstream = pred_m.get("upstream")
    if not isinstance(pred_upstream, dict):
        raise ContractError("Agent 3 predictions manifest missing 'upstream' map")
    if pred_upstream.get("inputs") != inputs_info["manifest_sha256"]:
        raise ContractError(
            "Upstream ancestry mismatch: Agent 3 predictions upstream['inputs'] "
            f"({pred_upstream.get('inputs')}) != Agent 1 inputs manifest SHA-256 "
            f"({inputs_info['manifest_sha256']})"
        )

    artifacts_checked: dict[str, Any] | None = None
    if artifacts_dir is not None and (artifacts_dir / "manifest.json").is_file():
        art_m_path = artifacts_dir.resolve() / "manifest.json"
        art_sha = sha256_file(art_m_path)
        art_m = load_json_strict(art_m_path, label="Agent 2 artifacts manifest")
        if pred_upstream.get("artifacts") and pred_upstream.get("artifacts") != art_sha:
            raise ContractError(
                f"Upstream ancestry mismatch: Agent 3 upstream['artifacts'] "
                f"({pred_upstream.get('artifacts')}) != Agent 2 manifest SHA-256 ({art_sha})"
            )
        if art_m.get("data_id") != in_m["data_id"]:
            raise ContractError(
                f"data_id mismatch between Agent 2 artifacts ({art_m.get('data_id')}) "
                f"and Agent 1 inputs ({in_m['data_id']})"
            )
        if art_m.get("h4_manifest_sha256") != h4_sha:
            raise ContractError(
                f"Agent 2 artifacts h4_manifest_sha256 ({art_m.get('h4_manifest_sha256')}) "
                f"!= verified H4 manifest SHA-256 ({h4_sha})"
            )
        art_upstream = art_m.get("upstream")
        if isinstance(art_upstream, dict) and art_upstream.get("inputs") != inputs_info["manifest_sha256"]:
            raise ContractError(
                f"Indirect ancestry mismatch: Agent 2 upstream['inputs'] "
                f"({art_upstream.get('inputs')}) != Agent 1 manifest SHA-256 "
                f"({inputs_info['manifest_sha256']})"
            )
        artifacts_checked = {
            "manifest_path": str(art_m_path),
            "manifest_sha256": art_sha,
            "data_id": art_m.get("data_id"),
            "upstream_inputs_matches": True,
        }

    return {
        "data_id": in_m["data_id"],
        "expected_stage3c_data_id": expected_stage3c_data_id,
        "stage3c_data_id_exact_match": stage3c_data_id_matches,
        "h4_manifest_sha256": h4_sha,
        "inputs_manifest_sha256": inputs_info["manifest_sha256"],
        "predictions_manifest_sha256": predictions_info["manifest_sha256"],
        "predictions_upstream": pred_upstream,
        "artifacts_ancestry_verified": artifacts_checked,
    }


def check_existing_output_for_reuse(
    output_dir: Path,
    *,
    expected_run_id: str,
    expected_data_id: str,
    expected_h4_sha256: str,
    expected_upstream: Mapping[str, str],
    expected_config: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Reuse an existing output directory ONLY if complete, verified, and identical.

    Fail closed on any partial, corrupt, or non-identical directory (never overwrite).
    """
    output_dir = output_dir.resolve()
    if not output_dir.exists():
        return None
    if not output_dir.is_dir():
        raise PartialRunError(f"Output path exists and is not a directory: {output_dir}")

    manifest_path = output_dir / "manifest.json"
    if not manifest_path.is_file():
        raise PartialRunError(
            f"Partial or non-manifested output directory exists at {output_dir}; "
            "refusing to overwrite."
        )

    try:
        manifest = load_json_strict(manifest_path, label="existing evaluation manifest")
    except ContractError as exc:
        raise PartialRunError(f"Corrupt existing manifest at {manifest_path}: {exc}") from exc

    if manifest.get("status") != "complete":
        raise PartialRunError(
            f"Existing output directory {output_dir} is incomplete (status={manifest.get('status')!r}); "
            "refusing to overwrite."
        )

    mismatches: list[str] = []
    if manifest.get("contract") != CONTRACT_VERSION:
        mismatches.append(f"contract={manifest.get('contract')!r}")
    if manifest.get("release") != RELEASE_NAME:
        mismatches.append(f"release={manifest.get('release')!r}")
    if manifest.get("stage") != STAGE_NAME:
        mismatches.append(f"stage={manifest.get('stage')!r}")
    if manifest.get("run_id") != expected_run_id:
        mismatches.append(f"run_id={manifest.get('run_id')!r}")
    if manifest.get("data_id") != expected_data_id:
        mismatches.append(f"data_id={manifest.get('data_id')!r}")
    if manifest.get("h4_manifest_sha256") != expected_h4_sha256:
        mismatches.append(f"h4_manifest_sha256={manifest.get('h4_manifest_sha256')!r}")
    if manifest.get("upstream") != dict(expected_upstream):
        mismatches.append("upstream differs")
    if manifest.get("config") != ensure_json_finite(dict(expected_config)):
        mismatches.append("config differs")

    if mismatches:
        raise PartialRunError(
            f"Existing completed output at {output_dir} does not match requested run "
            f"({', '.join(mismatches)}); refusing to overwrite."
        )

    files_list = manifest.get("files")
    if not isinstance(files_list, list) or not files_list:
        raise PartialRunError(f"Existing manifest at {manifest_path} has invalid 'files' list")

    for entry in files_list:
        rel = _normalize_rel_path(str(entry.get("path", "")))
        full = (output_dir / rel).resolve()
        if not full.is_file():
            raise PartialRunError(f"Existing output missing file {rel}: {full}")
        if full.stat().st_size != int(entry.get("bytes", -1)):
            raise PartialRunError(f"Existing output byte mismatch for {rel}")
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
    target_dir = target_dir.resolve()
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    token = f".tmp_{target_dir.name}_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    tmp_dir = target_dir.parent / token
    tmp_dir.mkdir(parents=False, exist_ok=False)
    return tmp_dir


def atomic_publish_dir(tmp_dir: Path, target_dir: Path) -> None:
    """Atomically rename temp sibling directory to target_dir, never overwriting."""
    target_dir = target_dir.resolve()
    tmp_dir = tmp_dir.resolve()
    if target_dir.exists():
        raise PartialRunError(
            f"Target directory appeared before atomic publish: {target_dir}; refusing to overwrite."
        )
    os.replace(tmp_dir, target_dir)


def build_file_entries(stage_dir: Path, rel_paths: list[str], row_counts: Mapping[str, int] | None = None) -> list[dict[str, Any]]:
    row_counts = row_counts or {}
    entries: list[dict[str, Any]] = []
    for rel in sorted(_normalize_rel_path(p) for p in rel_paths):
        full = stage_dir / rel
        if not full.is_file():
            raise ContractError(f"Expected published file missing during manifest build: {full}")
        item: dict[str, Any] = {
            "path": rel,
            "bytes": int(full.stat().st_size),
            "sha256": sha256_file(full),
        }
        if rel in row_counts:
            item["rows"] = int(row_counts[rel])
        entries.append(item)
    return entries


def collect_versions() -> dict[str, str]:
    versions: dict[str, str] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    for pkg in ("numpy", "pandas", "pyarrow", "duckdb", "scipy", "matplotlib", "psutil"):
        try:
            mod = __import__(pkg)
            versions[pkg] = str(getattr(mod, "__version__", "unknown"))
        except Exception:
            versions[pkg] = "not_installed"
    return versions


def get_peak_rss_mb() -> float | None:
    try:
        import psutil

        proc = psutil.Process(os.getpid())
        mem = proc.memory_info()
        peak = getattr(mem, "peak_wset", None)
        if peak is not None:
            return round(float(peak) / (1024.0 * 1024.0), 2)
        return round(float(mem.rss) / (1024.0 * 1024.0), 2)
    except Exception:
        return None


def cleanup_temp_dir(tmp_dir: Path | None) -> None:
    if tmp_dir is not None and tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
