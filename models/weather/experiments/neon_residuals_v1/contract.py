"""Frozen contracts, integrity checks, and atomic publishing for neon_residuals_v1."""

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
import pyarrow as pa

DIAGNOSTIC_CONTRACT = "neon_residuals_v1"
UPSTREAM_H5_CONTRACT = "H5-v1"
RELEASE_NAME = "V2.2"
DEFAULT_RUN_ID = "neon_residuals_v1"

EXPECTED_H4_MANIFEST_SHA256 = "fe262467bc763770b7e58019a7baf91f545353b569346d51021af1b66d170428"
EXPECTED_STAGE3C_DATA_ID = "987c977bef815ff2b7515afabe5b8152138c98b619ed49d48f9f38008eeec2bc"
EXPECTED_STAGE3C_COMPARISON_SHA256 = (
    "46c156b77fe237664641aed6a6b3bd8ac0e0599708d6bfd92d1c2fa81843c800"
)

EXPECTED_VALIDATION_ROWS = 1_518_787
EXPECTED_VALIDATION_JOURNEYS = 15_702
EXPECTED_VALIDATION_TRAINS = 1_683
EXPECTED_VALIDATION_PARTITIONS = 39
EXPECTED_IST_DATES = tuple(f"2026-01-{day:02d}" for day in range(1, 16))

BENCHMARK_M0_PAIR_MAE = 28.25351020
BENCHMARK_H4_PAIR_MAE = 19.73518360
BENCHMARK_H4_JOURNEY_MAE = 15.86856194
BENCHMARK_MAE_TOL = 1e-6
IDENTITY_TOL = 1e-8
FLOAT32_EQ_TOL = 1e-6

EXPECTED_WEATHER_COVERAGE = {
    "curr_forecast_rows": 1_517_933,
    "dest_eta_forecast_rows": 1_518_787,
    "route_aggregate_rows": 1_338_798,
    "route_midpoint_rows": 1_317_751,
    "curr_metar_rows": 169_609,
    "dest_metar_rows": 146_073,
}

SPOT_CHECK_SAMPLE_ID = 1200331003008

DURATION_EDGES = (30.0, 60.0, 120.0, 240.0, 480.0)
DELAY_EDGES = (0.0, 15.0, 30.0, 60.0, 120.0, 240.0)
DPD_EDGES = (0.0, 1.0, 2.0, 4.0)
RH_EDGES = (80.0, 90.0, 95.0)
WIND_EDGES = (5.0, 10.0, 20.0)
VIS_EDGES = (500.0, 1000.0, 3000.0)

H4_TABLE_NAMES = (
    "L1.parquet",
    "L2.parquet",
    "L3.parquet",
    "L4.parquet",
    "L5.parquet",
)

FORBIDDEN_PATH_TOKENS = ("test", "boundary_quarantine")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class ContractError(ValueError):
    """Fail-closed error raised on contract, schema, alignment, or lineage defects."""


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


def is_string_arrow_type(dtype: pa.DataType) -> bool:
    return bool(pa.types.is_string(dtype) or pa.types.is_large_string(dtype) or pa.types.is_string_view(dtype))


def assert_not_forbidden_path(path: Path, *, label: str) -> None:
    parts = [p.lower() for p in Path(path).parts]
    for token in FORBIDDEN_PATH_TOKENS:
        if token in parts:
            raise ContractError(
                f"Forbidden partition token {token!r} detected in {label} path: {path}"
            )


def ensure_json_safe(value: Any, path: str = "root") -> Any:
    """Validate and convert objects to JSON-safe primitives; reject NaN/Inf."""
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
            out[k] = ensure_json_safe(v, f"{path}.{k}")
        return out
    if isinstance(value, (list, tuple)):
        return [ensure_json_safe(item, f"{path}[{idx}]") for idx, item in enumerate(value)]
    if isinstance(value, np.ndarray):
        return ensure_json_safe(value.tolist(), path)
    raise ContractError(f"Unsupported non-JSON type {type(value).__name__} at {path}")


def write_json_strict(path: Path, payload: Mapping[str, Any]) -> None:
    safe = ensure_json_safe(payload)
    text = json.dumps(safe, indent=2, sort_keys=False, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def collect_versions() -> dict[str, str]:
    versions: dict[str, str] = {
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
    }
    for mod in ("numpy", "pandas", "pyarrow", "duckdb", "scipy", "psutil"):
        try:
            m = __import__(mod)
            versions[mod] = str(getattr(m, "__version__", "unknown"))
        except Exception:
            versions[mod] = "not_installed"
    return versions


def get_rss_mb() -> float | None:
    try:
        import psutil  # type: ignore

        proc = psutil.Process(os.getpid())
        return round(float(proc.memory_info().rss) / (1024.0 * 1024.0), 2)
    except Exception:
        return None


def get_peak_rss_mb() -> float | None:
    try:
        import psutil  # type: ignore

        proc = psutil.Process(os.getpid())
        info = proc.memory_info()
        peak = getattr(info, "peak_wset", None) or getattr(info, "rss", None)
        if peak is not None:
            return round(float(peak) / (1024.0 * 1024.0), 2)
    except Exception:
        pass
    return get_rss_mb()


def get_system_memory_disk(path: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    try:
        import psutil  # type: ignore

        vm = psutil.virtual_memory()
        out["total_ram_gb"] = round(vm.total / (1024.0**3), 2)
        out["available_ram_gb"] = round(vm.available / (1024.0**3), 2)
    except Exception:
        pass
    try:
        du = shutil.disk_usage(path)
        out["disk_total_gb"] = round(du.total / (1024.0**3), 2)
        out["disk_free_gb"] = round(du.free / (1024.0**3), 2)
    except Exception:
        pass
    return out


def verify_h4_artifacts(
    h4_dir: Path,
    *,
    expected_manifest_sha256: str | None = EXPECTED_H4_MANIFEST_SHA256,
) -> dict[str, Any]:
    """Verify original December 2025 H4_s1_k10 (contract 3B-v1) manifest and L1..L5 hashes."""
    h4_dir = h4_dir.resolve()
    assert_not_forbidden_path(h4_dir, label="h4_dir")
    manifest_path = h4_dir / "manifest.json"
    if not manifest_path.is_file():
        raise ContractError(f"Frozen H4 manifest not found: {manifest_path}")

    actual_sha = sha256_file(manifest_path)
    if expected_manifest_sha256 is not None and actual_sha != expected_manifest_sha256:
        raise ContractError(
            f"Frozen H4 manifest SHA-256 mismatch: got {actual_sha}, expected {expected_manifest_sha256}"
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("contract_version") != "3B-v1":
        raise ContractError(
            f"H4 manifest contract_version must be '3B-v1', got {manifest.get('contract_version')!r}"
        )
    if manifest.get("release") != RELEASE_NAME:
        raise ContractError(
            f"H4 manifest release must be {RELEASE_NAME!r}, got {manifest.get('release')!r}"
        )
    if manifest.get("split") != "train":
        raise ContractError(
            f"H4 manifest split must be 'train', got {manifest.get('split')!r}"
        )

    files_section = manifest.get("files")
    if not isinstance(files_section, Mapping):
        raise ContractError("H4 manifest missing 'files' mapping")

    verified_tables: dict[str, dict[str, Any]] = {}
    for table_name in H4_TABLE_NAMES:
        level_key = table_name.removesuffix(".parquet")
        entry = files_section.get(level_key)
        if not isinstance(entry, Mapping):
            raise ContractError(f"H4 manifest missing table entry for {level_key}")
        rel = entry.get("path", table_name)
        tpath = (h4_dir / rel).resolve()
        if not tpath.is_file():
            raise ContractError(f"H4 artifact file missing: {tpath}")
        expected_tsha = entry.get("sha256")
        if not isinstance(expected_tsha, str) or not SHA256_RE.match(expected_tsha):
            raise ContractError(f"H4 manifest invalid sha256 for {level_key}: {expected_tsha!r}")
        actual_tsha = sha256_file(tpath)
        if actual_tsha != expected_tsha:
            raise ContractError(
                f"H4 artifact {table_name} SHA-256 mismatch: got {actual_tsha}, expected {expected_tsha}"
            )
        verified_tables[level_key] = {
            "path": str(rel),
            "rows": int(entry.get("rows", 0)),
            "sha256": actual_tsha,
        }

    return {
        "h4_dir": str(h4_dir),
        "manifest_path": str(manifest_path),
        "manifest_sha256": actual_sha,
        "contract_version": manifest.get("contract_version"),
        "release": manifest.get("release"),
        "split": manifest.get("split"),
        "tables": verified_tables,
    }


def verify_h5_stage_manifest(
    stage_dir: Path,
    *,
    expected_stage: str,
    allowed_prefixes: Sequence[str],
    expected_contract: str = UPSTREAM_H5_CONTRACT,
    expected_release: str = RELEASE_NAME,
    expected_h4_manifest_sha256: str | None = EXPECTED_H4_MANIFEST_SHA256,
    expected_data_id: str | None = EXPECTED_STAGE3C_DATA_ID,
) -> dict[str, Any]:
    """Verify an upstream H5-v1 manifest and every consumed validation shard hash."""
    stage_dir = stage_dir.resolve()
    assert_not_forbidden_path(stage_dir, label=f"h5_{expected_stage}_dir")
    manifest_path = stage_dir / "manifest.json"
    if not manifest_path.is_file():
        raise ContractError(f"H5 {expected_stage} manifest not found: {manifest_path}")

    manifest_sha = sha256_file(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if manifest.get("status") != "complete":
        raise ContractError(
            f"H5 {expected_stage} manifest status must be 'complete', got {manifest.get('status')!r}"
        )
    if manifest.get("stage") != expected_stage:
        raise ContractError(
            f"H5 {expected_stage} manifest stage mismatch: got {manifest.get('stage')!r}"
        )
    if manifest.get("contract") != expected_contract:
        raise ContractError(
            f"H5 {expected_stage} manifest contract mismatch: got {manifest.get('contract')!r}, expected {expected_contract!r}"
        )
    if manifest.get("release") != expected_release:
        raise ContractError(
            f"H5 {expected_stage} manifest release mismatch: got {manifest.get('release')!r}, expected {expected_release!r}"
        )

    h4_sha = manifest.get("h4_manifest_sha256")
    if expected_h4_manifest_sha256 is not None and h4_sha != expected_h4_manifest_sha256:
        raise ContractError(
            f"H5 {expected_stage} h4_manifest_sha256 mismatch: got {h4_sha!r}, expected {expected_h4_manifest_sha256!r}"
        )

    data_id = manifest.get("data_id")
    if expected_data_id is not None and data_id != expected_data_id:
        raise ContractError(
            f"H5 {expected_stage} data_id mismatch: got {data_id!r}, expected {expected_data_id!r}"
        )

    if expected_stage == "predictions":
        cfg = manifest.get("config") or {}
        if cfg.get("h4_variant") != "H4_s1_k10":
            raise ContractError(
                f"H5 predictions h4_variant must be 'H4_s1_k10', got {cfg.get('h4_variant')!r}"
            )
        if cfg.get("h4_min_support") != 1 or float(cfg.get("h4_k", -1.0)) != 10.0:
            raise ContractError(
                f"H5 predictions H4 hyperparameters must be min_support=1, k=10.0; got {cfg!r}"
            )

    files_list = manifest.get("files")
    if not isinstance(files_list, list):
        raise ContractError(f"H5 {expected_stage} manifest missing 'files' list")

    consumed_files: list[dict[str, Any]] = []
    for entry in files_list:
        if not isinstance(entry, Mapping):
            continue
        rel = str(entry.get("path", "")).replace("\\", "/")
        if not any(rel.startswith(pref) for pref in allowed_prefixes):
            continue
        fpath = (stage_dir / rel).resolve()
        assert_not_forbidden_path(fpath, label=f"h5_{expected_stage}_file")
        if not fpath.is_file():
            raise ContractError(f"Consumed file declared in {manifest_path} missing: {fpath}")
        expected_fsha = entry.get("sha256")
        if not isinstance(expected_fsha, str) or not SHA256_RE.match(expected_fsha):
            raise ContractError(f"Invalid sha256 in {manifest_path} for {rel}: {expected_fsha!r}")
        actual_fsha = sha256_file(fpath)
        if actual_fsha != expected_fsha:
            raise ContractError(
                f"SHA-256 mismatch for consumed file {fpath}: got {actual_fsha}, expected {expected_fsha}"
            )
        consumed_files.append(
            {
                "rel_path": rel,
                "abs_path": str(fpath),
                "bytes": int(fpath.stat().st_size),
                "rows": entry.get("rows"),
                "sha256": actual_fsha,
            }
        )

    if not consumed_files:
        raise ContractError(
            f"No consumed files matching prefixes {allowed_prefixes} found in {manifest_path}"
        )

    # Also verify no extra untracked parquet files exist in the allowed prefix directories
    expected_abs = {Path(item["abs_path"]).resolve() for item in consumed_files}
    for pref in allowed_prefixes:
        pdir = (stage_dir / pref).resolve()
        if pdir.is_dir():
            on_disk = {p.resolve() for p in pdir.glob("*.parquet")}
            extras = on_disk - expected_abs
            if extras:
                raise ContractError(
                    f"Untracked parquet files present in {pdir}: {sorted(str(x) for x in extras)}"
                )

    consumed_files.sort(key=lambda x: x["rel_path"])

    return {
        "stage": expected_stage,
        "stage_dir": str(stage_dir),
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_sha,
        "run_id": manifest.get("run_id"),
        "contract": manifest.get("contract"),
        "release": manifest.get("release"),
        "data_id": data_id,
        "h4_manifest_sha256": h4_sha,
        "upstream": manifest.get("upstream", {}),
        "config": manifest.get("config", {}),
        "provenance": manifest.get("provenance", {}),
        "consumed_files": consumed_files,
    }


def make_temp_sibling_dir(output_dir: Path) -> Path:
    parent = output_dir.parent
    parent.mkdir(parents=True, exist_ok=True)
    tmp = parent / f".staging_{output_dir.name}_{uuid.uuid4().hex[:12]}"
    tmp.mkdir(parents=True, exist_ok=False)
    return tmp


def cleanup_temp_dir(tmp_dir: Path | None) -> None:
    if tmp_dir is not None and tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)


def build_file_entries(base_dir: Path, *, exclude_names: Sequence[str] = ("manifest.json",)) -> list[dict[str, Any]]:
    excl = set(exclude_names)
    entries: list[dict[str, Any]] = []
    for p in sorted(base_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(base_dir).as_posix()
        if rel in excl or p.name in excl:
            continue
        entry: dict[str, Any] = {
            "path": rel,
            "bytes": int(p.stat().st_size),
            "sha256": sha256_file(p),
        }
        if p.suffix.lower() == ".csv":
            with p.open("r", encoding="utf-8") as fh:
                n_lines = sum(1 for _ in fh)
            entry["rows"] = max(0, n_lines - 1)
        entries.append(entry)
    return entries


def check_existing_output_for_reuse(
    output_dir: Path,
    *,
    expected_run_id: str,
    expected_config_digest: str,
    expected_input_digest: str,
) -> dict[str, Any] | None:
    """If output_dir exists, either verify it matches identical inputs/config or fail closed."""
    if not output_dir.exists():
        return None
    manifest_path = output_dir / "manifest.json"
    if not manifest_path.is_file():
        raise PartialRunError(
            f"Existing output directory {output_dir} has no manifest.json (partial/interrupted run). "
            "Refusing to overwrite or accept partial output."
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise PartialRunError(
            f"Existing manifest at {manifest_path} is unreadable/corrupt: {exc}"
        ) from exc

    if manifest.get("status") != "complete":
        raise PartialRunError(
            f"Existing run at {output_dir} has status={manifest.get('status')!r}, not 'complete'."
        )
    if manifest.get("run_id") != expected_run_id:
        raise PartialRunError(
            f"Existing run_id {manifest.get('run_id')!r} != requested {expected_run_id!r}."
        )
    if manifest.get("config_sha256") != expected_config_digest:
        raise PartialRunError(
            f"Existing output at {output_dir} has different config_sha256 "
            f"({manifest.get('config_sha256')} != {expected_config_digest}); refusing to overwrite."
        )
    if manifest.get("input_fingerprint_sha256") != expected_input_digest:
        raise PartialRunError(
            f"Existing output at {output_dir} has different input_fingerprint_sha256 "
            f"({manifest.get('input_fingerprint_sha256')} != {expected_input_digest}); refusing to overwrite."
        )

    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise PartialRunError(f"Existing manifest at {manifest_path} lists no files.")
    for entry in files:
        rel = entry.get("path")
        fsha = entry.get("sha256")
        if not rel or not fsha:
            raise PartialRunError(f"Malformed file entry in {manifest_path}: {entry!r}")
        fp = (output_dir / rel).resolve()
        if not fp.is_file():
            raise PartialRunError(f"Missing declared output file in {output_dir}: {rel}")
        if sha256_file(fp) != fsha:
            raise PartialRunError(f"Corrupt/modified output file in {output_dir}: {rel}")
    return manifest


def atomic_publish_dir(staging_dir: Path, output_dir: Path) -> None:
    if output_dir.exists():
        raise PartialRunError(f"Target output directory already exists before publish: {output_dir}")
    os.replace(staging_dir, output_dir)
