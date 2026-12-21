"""Independent upstream verification and release audit checks for Stage D.

Fixes and enforces:
  - D-01: Strict supplied residual_min preservation and verification against independent
          float64 (actual_delay_min - predicted_delay_min) with rtol=0, atol=RESIDUAL_TOL_MIN.
  - D-02: Strict 4-marker upstream readiness verification (A/COHORTS, B/REPLAY, B/FINAL,
          C/RESIDUALS) against exact producer schemas, mandatory artifacts, SHA-256 digests,
          consistent cross-marker chain hashes, model table hashes, and no fixture mode.
  - D-03: Mandatory canonical HistoricalPredictor (H4_s1_k10) random spot-checks for both
          F1 (original Dec H4) and F2 (fresh F2 replay H4) via A's verified manifest / explicit
          permitted context files, plus direct A-index fit-membership and cutoff verification
          for both training folds.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import duckdb
import numpy as np
import pandas as pd

from models.historical.inference.predictor import (
    FEATURE_COLUMNS,
    HistoricalPredictor,
    LEVELS as H4_LEVELS,
    compute_delay_bucket,
    compute_duration_bucket,
)

from .config import (
    EXPERIMENT_ID,
    F1_END_IST,
    F1_START_IST,
    F2_SCORE_END_IST,
    F2_SCORE_START_IST,
    F2_TRAIN_END_IST,
    F2_TRAIN_START_IST,
    FINAL_TRAIN_END_IST,
    FINAL_TRAIN_START_IST,
    FORBIDDEN_PATH_TOKENS,
    FROZEN_H4_CONFIG_ID,
    FROZEN_H4_K,
    FROZEN_H4_MIN_SUPPORT,
    FROZEN_H4_VARIANT,
    IST_TZ,
    ORIGINAL_H4_FILE_SHA256,
    ORIGINAL_H4_MANIFEST_SHA256,
    ORIGINAL_H6_FILE_SHA256,
    PREDICTION_SPOTCHECK_TOL_MIN,
    RANDOM_SPOTCHECK_SAMPLE_SIZE,
    RANDOM_SPOTCHECK_SEED,
    RELEASE_NAME,
    REQUIRED_UPSTREAM_MARKERS,
    RESIDUAL_RTOL,
    RESIDUAL_TOL_MIN,
)
from .u1_model import sha256_file


class AuditFailure(RuntimeError):
    """Raised when an independent verification or integrity check fails."""


def assert_path_permitted(path: Path | str) -> Path:
    """Reject any path that references forbidden test or boundary_quarantine partitions."""
    p = Path(path)
    parts_lower = [part.lower() for part in p.parts]
    for token in FORBIDDEN_PATH_TOKENS:
        if token in parts_lower:
            raise AuditFailure(
                f"Forbidden partition token {token!r} detected in path: {p}"
            )
    resolved_parts = [part.lower() for part in p.resolve().parts]
    for token in FORBIDDEN_PATH_TOKENS:
        if token in resolved_parts:
            raise AuditFailure(
                f"Forbidden partition token {token!r} detected in resolved path: {p.resolve()}"
            )
    return p


def is_hex_sha256(val: Any) -> bool:
    if not isinstance(val, str) or len(val) != 64:
        return False
    try:
        int(val, 16)
        return True
    except ValueError:
        return False


def sha256_int64_set(values: np.ndarray | Sequence[int]) -> str:
    """Order-independent SHA-256 of sorted unique signed little-endian int64 values."""
    arr = np.asarray(values, dtype=np.int64)
    if arr.ndim != 1:
        raise AuditFailure(f"Expected 1-D int64 array for membership hash, got shape {arr.shape}")
    if arr.size == 0:
        return hashlib.sha256(b"").hexdigest()
    unique_sorted = np.unique(arr)
    return hashlib.sha256(unique_sorted.astype("<i8", copy=False).tobytes()).hexdigest()


def sha256_string_set(values: Sequence[str] | pd.Series) -> str:
    """Order-independent SHA-256 of sorted unique UTF-8 strings with 8-byte length prefixes."""
    unique_sorted = sorted({str(v) for v in values})
    h = hashlib.sha256()
    for s in unique_sorted:
        b = s.encode("utf-8")
        h.update(len(b).to_bytes(8, "little"))
        h.update(b)
    return h.hexdigest()


def verify_original_artifacts(repo_root: Path) -> dict[str, Any]:
    """Verify SHA-256 digests of all original frozen H4 and H6 artifacts."""
    results: dict[str, dict[str, Any]] = {}
    all_ok = True
    expected_map: dict[str, str] = {
        **dict(ORIGINAL_H4_FILE_SHA256),
        **dict(ORIGINAL_H6_FILE_SHA256),
    }
    for rel_path, expected_sha in expected_map.items():
        full = assert_path_permitted(repo_root / rel_path)
        exists = full.is_file()
        actual_sha = sha256_file(full) if exists else None
        match = bool(exists and actual_sha == expected_sha.lower())
        if not match:
            all_ok = False
        results[rel_path] = {
            "exists": exists,
            "expected_sha256": expected_sha.lower(),
            "actual_sha256": actual_sha,
            "match": match,
        }
    return {"all_match": all_ok, "files": results}


def _resolve_repo_file(rel_or_abs: Any, *, repo_root: Path, label: str) -> Path:
    if not isinstance(rel_or_abs, str) or not rel_or_abs.strip():
        raise AuditFailure(f"{label}: expected non-empty path string, got {rel_or_abs!r}")
    p = Path(rel_or_abs)
    full = p if p.is_absolute() else (repo_root / p)
    assert_path_permitted(full)
    if not full.is_file():
        raise AuditFailure(f"{label}: required file not found at {full}")
    return full.resolve()


def _resolve_repo_dir(rel_or_abs: Any, *, repo_root: Path, label: str) -> Path:
    if not isinstance(rel_or_abs, str) or not rel_or_abs.strip():
        raise AuditFailure(f"{label}: expected non-empty directory path string, got {rel_or_abs!r}")
    p = Path(rel_or_abs)
    full = p if p.is_absolute() else (repo_root / p)
    assert_path_permitted(full)
    if not full.is_dir():
        raise AuditFailure(f"{label}: required directory not found at {full}")
    return full.resolve()


def _verify_file_digest(
    path: Path,
    expected_sha: Any,
    *,
    label: str,
    repo_root: Path,
) -> dict[str, Any]:
    assert_path_permitted(path)
    if not is_hex_sha256(expected_sha):
        raise AuditFailure(f"{label}: invalid SHA-256 digest {expected_sha!r}")
    if not path.is_file():
        raise AuditFailure(f"{label}: file not found at {path}")
    actual = sha256_file(path).lower()
    exp = str(expected_sha).lower()
    if actual != exp:
        raise AuditFailure(
            f"{label}: SHA-256 mismatch for {path}: expected {exp}, got {actual}"
        )
    rel = (
        str(path.relative_to(repo_root)).replace("\\", "/")
        if path.is_relative_to(repo_root)
        else str(path)
    )
    return {"label": label, "path": rel, "sha256": actual, "match": True}


def _verify_h4_model_bundle(
    model_dir: Path,
    *,
    expected_manifest_sha256: str,
    expected_file_hashes: Mapping[str, str] | None,
    repo_root: Path,
    label: str,
) -> dict[str, Any]:
    """Verify manifest.json and all five L1..L5 Parquet tables for one H4 model directory."""
    assert_path_permitted(model_dir)
    manifest_path = model_dir / "manifest.json"
    verified_files: list[dict[str, Any]] = [
        _verify_file_digest(
            manifest_path,
            expected_manifest_sha256,
            label=f"{label}.manifest.json",
            repo_root=repo_root,
        )
    ]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), dict):
        raise AuditFailure(f"{label}: invalid manifest.json structure at {manifest_path}")
    if manifest.get("fixture_mode") is True:
        raise AuditFailure(f"{label}: fixture_mode=True is forbidden in real runs")

    files_meta = manifest["files"]
    for level in H4_LEVELS:
        if level not in files_meta or not isinstance(files_meta[level], dict):
            raise AuditFailure(f"{label}: manifest.json missing table entry for {level}")
        rel_tbl = files_meta[level].get("path")
        tbl_sha = files_meta[level].get("sha256")
        if not isinstance(rel_tbl, str) or not rel_tbl.strip():
            raise AuditFailure(f"{label}: manifest.json invalid path for {level}")
        tbl_path = (model_dir / rel_tbl).resolve()
        if not tbl_path.is_relative_to(model_dir.resolve()):
            raise AuditFailure(f"{label}: table path escapes model_dir: {rel_tbl}")
        v = _verify_file_digest(
            tbl_path, tbl_sha, label=f"{label}.{level}", repo_root=repo_root
        )
        verified_files.append(v)
        if expected_file_hashes is not None:
            rel_posix = (
                str(tbl_path.relative_to(repo_root)).replace("\\", "/")
                if tbl_path.is_relative_to(repo_root)
                else str(tbl_path)
            )
            decl = expected_file_hashes.get(rel_posix) or expected_file_hashes.get(f"{level}.parquet")
            if decl is None:
                raise AuditFailure(f"{label}: producer marker omitted file hash for {rel_posix}")
            if str(decl).lower() != v["sha256"]:
                raise AuditFailure(
                    f"{label}: producer file hash disagrees with manifest for {level}"
                )

    return {
        "model_dir": model_dir,
        "manifest_path": manifest_path,
        "manifest_sha256": expected_manifest_sha256.lower(),
        "training_rows": manifest.get("training_rows"),
        "distinct_journeys": manifest.get("distinct_journeys"),
        "verified_files": verified_files,
    }


def _require_nonempty_str(obj: Mapping[str, Any], key: str, label: str) -> str:
    val = obj.get(key)
    if not isinstance(val, str) or not val.strip():
        raise AuditFailure(f"{label}: missing or empty required string field {key!r}")
    return val.strip()


def _verify_common_marker_header(
    raw: Mapping[str, Any],
    *,
    expected_role: str,
    expected_stage: str,
    label: str,
    require_experiment_id: bool = False,
) -> dict[str, str]:
    status = raw.get("status")
    if status != "PASS":
        raise AuditFailure(f"{label}: status={status!r}, expected exact 'PASS'")
    role = _require_nonempty_str(raw, "role", label)
    if role != expected_role:
        raise AuditFailure(f"{label}: role={role!r}, expected {expected_role!r}")
    stage = _require_nonempty_str(raw, "stage", label)
    if stage != expected_stage:
        raise AuditFailure(f"{label}: stage={stage!r}, expected {expected_stage!r}")
    run_id = _require_nonempty_str(raw, "run_id", label)

    if raw.get("fixture_mode") is True:
        raise AuditFailure(f"{label}: fixture_mode=True is forbidden in a real run")
    release = raw.get("release")
    if release is not None and release != RELEASE_NAME:
        raise AuditFailure(f"{label}: release={release!r}, expected {RELEASE_NAME!r}")

    exp_id = raw.get("experiment_id")
    if require_experiment_id:
        if exp_id != EXPERIMENT_ID:
            raise AuditFailure(
                f"{label}: experiment_id={exp_id!r}, expected {EXPERIMENT_ID!r}"
            )
    elif exp_id is not None and exp_id != EXPERIMENT_ID:
        raise AuditFailure(
            f"{label}: experiment_id={exp_id!r}, expected {EXPERIMENT_ID!r}"
        )

    return {"role": role, "stage": stage, "run_id": run_id}


def verify_cohorts_marker(
    marker_path: Path,
    *,
    repo_root: Path,
) -> dict[str, Any]:
    """Strictly verify A/local/COHORTS.ready.json and all mandatory outputs."""
    label = "A/COHORTS.ready.json"
    assert_path_permitted(marker_path)
    if not marker_path.is_file():
        raise AuditFailure(f"{label}: missing required readiness marker at {marker_path}")
    raw = json.loads(marker_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise AuditFailure(f"{label}: JSON root must be an object")

    hdr = _verify_common_marker_header(
        raw, expected_role="A", expected_stage="COHORTS", label=label
    )
    if raw.get("fixture_mode") is not False:
        raise AuditFailure(
            f"{label}: fixture_mode must be explicitly false, got {raw.get('fixture_mode')!r}"
        )

    outputs = raw.get("outputs")
    if not isinstance(outputs, dict) or not outputs:
        raise AuditFailure(f"{label}: missing or empty 'outputs' mapping")

    mandatory_outputs = ("index.parquet", "source_manifest.json", "cohort_stats.json", "cohort_report.md")
    verified_files: list[dict[str, Any]] = []
    resolved_outputs: dict[str, Path] = {}
    for key in mandatory_outputs:
        entry = outputs.get(key)
        if not isinstance(entry, dict):
            raise AuditFailure(f"{label}: missing mandatory output entry {key!r}")
        fp = _resolve_repo_file(entry.get("path"), repo_root=repo_root, label=f"{label}.outputs[{key}]")
        v = _verify_file_digest(fp, entry.get("sha256"), label=f"{label}.outputs[{key}]", repo_root=repo_root)
        verified_files.append(v)
        resolved_outputs[key] = fp

    idx_top = _resolve_repo_file(raw.get("index_path"), repo_root=repo_root, label=f"{label}.index_path")
    if idx_top != resolved_outputs["index.parquet"]:
        raise AuditFailure(f"{label}: top-level index_path disagrees with outputs['index.parquet']")
    idx_sha = _verify_file_digest(
        idx_top, raw.get("index_sha256"), label=f"{label}.index_sha256", repo_root=repo_root
    )["sha256"]

    src_top = _resolve_repo_file(
        raw.get("source_manifest_path"), repo_root=repo_root, label=f"{label}.source_manifest_path"
    )
    if src_top != resolved_outputs["source_manifest.json"]:
        raise AuditFailure(f"{label}: top-level source_manifest_path disagrees with outputs['source_manifest.json']")
    src_sha = _verify_file_digest(
        src_top,
        raw.get("source_manifest_sha256"),
        label=f"{label}.source_manifest_sha256",
        repo_root=repo_root,
    )["sha256"]

    cohorts = raw.get("cohorts")
    if not isinstance(cohorts, dict):
        raise AuditFailure(f"{label}: missing 'cohorts' metadata")
    for cname in ("f1_train", "f1_score", "f2_train", "f2_score", "final_train"):
        cm = cohorts.get(cname)
        if not isinstance(cm, dict):
            raise AuditFailure(f"{label}: cohorts missing {cname!r}")
        for req in ("rows", "journeys", "sample_id_sha256", "journey_key_sha256", "journey_id_sha256"):
            if req not in cm:
                raise AuditFailure(f"{label}: cohorts[{cname!r}] missing {req!r}")
        if not is_hex_sha256(cm["sample_id_sha256"]) or not is_hex_sha256(cm["journey_key_sha256"]):
            raise AuditFailure(f"{label}: cohorts[{cname!r}] has invalid membership SHA-256")

    return {
        "marker_path": marker_path.resolve(),
        "marker_sha256": sha256_file(marker_path).lower(),
        **hdr,
        "index_path": idx_top,
        "index_sha256": idx_sha,
        "source_manifest_path": src_top,
        "source_manifest_sha256": src_sha,
        "cohorts": cohorts,
        "verified_files": verified_files,
        "raw": raw,
    }


def verify_replay_marker(
    marker_path: Path,
    *,
    cohorts_verified: Mapping[str, Any],
    repo_root: Path,
    require_original_h4_hash: bool = True,
) -> dict[str, Any]:
    """Strictly verify B/local/REPLAY.ready.json, upstream chain, F1 original & F2 replay models."""
    label = "B/REPLAY.ready.json"
    assert_path_permitted(marker_path)
    if not marker_path.is_file():
        raise AuditFailure(f"{label}: missing required readiness marker at {marker_path}")
    raw = json.loads(marker_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise AuditFailure(f"{label}: JSON root must be an object")

    hdr = _verify_common_marker_header(
        raw,
        expected_role="B",
        expected_stage="REPLAY",
        label=label,
        require_experiment_id=True,
    )

    fcfg = raw.get("frozen_config")
    if not isinstance(fcfg, dict):
        raise AuditFailure(f"{label}: missing 'frozen_config'")
    if (
        fcfg.get("config_id") != FROZEN_H4_CONFIG_ID
        or fcfg.get("variant") != FROZEN_H4_VARIANT
        or fcfg.get("min_support") != FROZEN_H4_MIN_SUPPORT
        or float(fcfg.get("k", -1)) != FROZEN_H4_K
    ):
        raise AuditFailure(f"{label}: frozen_config does not match H4_s1_k10: {fcfg!r}")

    up = raw.get("upstream_hashes")
    if not isinstance(up, dict):
        raise AuditFailure(f"{label}: missing 'upstream_hashes'")
    b_cohorts_sha = up.get("cohorts_ready_sha256")
    if not is_hex_sha256(b_cohorts_sha) or b_cohorts_sha.lower() != cohorts_verified["marker_sha256"]:
        raise AuditFailure(
            f"{label}: stale or mismatched cohorts_ready_sha256 "
            f"(B={b_cohorts_sha!r}, A={cohorts_verified['marker_sha256']!r})"
        )

    approved = raw.get("approved_hashes")
    folds = raw.get("folds")
    outputs = raw.get("outputs")
    if not isinstance(approved, dict) or not isinstance(folds, dict):
        raise AuditFailure(f"{label}: missing 'approved_hashes' or 'folds'")
    if not isinstance(outputs, dict) or not outputs:
        raise AuditFailure(f"{label}: missing or empty 'outputs' digest map")

    f1_entry = folds.get("F1")
    f2_entry = folds.get("F2")
    if not isinstance(f1_entry, dict) or not isinstance(f2_entry, dict):
        raise AuditFailure(f"{label}: folds must define both 'F1' and 'F2'")
    if f1_entry.get("is_final") is not False or f2_entry.get("is_final") is not False:
        raise AuditFailure(f"{label}: replay folds must have is_final=False")

    f1_sha = str(f1_entry.get("manifest_sha256", "")).lower()
    f2_sha = str(f2_entry.get("manifest_sha256", "")).lower()
    if not is_hex_sha256(f1_sha) or not is_hex_sha256(f2_sha):
        raise AuditFailure(f"{label}: invalid F1 or F2 manifest_sha256")
    if str(approved.get("F1", "")).lower() != f1_sha or str(approved.get("F2", "")).lower() != f2_sha:
        raise AuditFailure(f"{label}: approved_hashes disagree with folds F1/F2 manifest_sha256")
    if require_original_h4_hash and f1_sha != ORIGINAL_H4_MANIFEST_SHA256:
        raise AuditFailure(
            f"{label}: F1 manifest_sha256 must equal original December H4 "
            f"({ORIGINAL_H4_MANIFEST_SHA256}), got {f1_sha}"
        )
    if f2_sha == f1_sha:
        raise AuditFailure(f"{label}: F2 manifest_sha256 must be distinct from F1 original H4")

    f1_dir = _resolve_repo_dir(f1_entry.get("model_dir"), repo_root=repo_root, label=f"{label}.folds.F1.model_dir")
    f2_dir = _resolve_repo_dir(f2_entry.get("model_dir"), repo_root=repo_root, label=f"{label}.folds.F2.model_dir")

    f1_bundle = _verify_h4_model_bundle(
        f1_dir,
        expected_manifest_sha256=f1_sha,
        expected_file_hashes=f1_entry.get("file_hashes"),
        repo_root=repo_root,
        label=f"{label}.F1_model",
    )
    f2_bundle = _verify_h4_model_bundle(
        f2_dir,
        expected_manifest_sha256=f2_sha,
        expected_file_hashes=f2_entry.get("file_hashes"),
        repo_root=repo_root,
        label=f"{label}.F2_model",
    )

    verified_files: list[dict[str, Any]] = [*f1_bundle["verified_files"], *f2_bundle["verified_files"]]
    for out_rel, out_sha in outputs.items():
        fp = _resolve_repo_file(out_rel, repo_root=repo_root, label=f"{label}.outputs[{out_rel}]")
        verified_files.append(
            _verify_file_digest(fp, out_sha, label=f"{label}.outputs[{out_rel}]", repo_root=repo_root)
        )

    a_f2_train = cohorts_verified["cohorts"]["f2_train"]
    if str(f2_entry.get("sample_id_sha256", "")).lower() != str(a_f2_train["sample_id_sha256"]).lower():
        raise AuditFailure(f"{label}: F2 training sample_id_sha256 disagrees with A/COHORTS f2_train")
    b_f2_jsha = str(f2_entry.get("journey_id_sha256", "")).lower()
    if b_f2_jsha not in {
        str(a_f2_train["journey_key_sha256"]).lower(),
        str(a_f2_train["journey_id_sha256"]).lower(),
    }:
        raise AuditFailure(f"{label}: F2 training journey_id_sha256 disagrees with A/COHORTS f2_train")

    return {
        "marker_path": marker_path.resolve(),
        "marker_sha256": sha256_file(marker_path).lower(),
        **hdr,
        "f1_model_dir": f1_dir,
        "f1_manifest_sha256": f1_sha,
        "f2_model_dir": f2_dir,
        "f2_manifest_sha256": f2_sha,
        "verified_files": verified_files,
        "raw": raw,
    }


def verify_final_marker(
    marker_path: Path,
    *,
    cohorts_verified: Mapping[str, Any],
    replay_verified: Mapping[str, Any],
    residuals_verified: Mapping[str, Any],
    repo_root: Path,
) -> dict[str, Any]:
    """Strictly verify B/local/FINAL.ready.json, upstream chain, and FINAL model bundle."""
    label = "B/FINAL.ready.json"
    assert_path_permitted(marker_path)
    if not marker_path.is_file():
        raise AuditFailure(f"{label}: missing required readiness marker at {marker_path}")
    raw = json.loads(marker_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise AuditFailure(f"{label}: JSON root must be an object")

    hdr = _verify_common_marker_header(
        raw,
        expected_role="B",
        expected_stage="FINAL",
        label=label,
        require_experiment_id=True,
    )

    fcfg = raw.get("frozen_config")
    if not isinstance(fcfg, dict):
        raise AuditFailure(f"{label}: missing 'frozen_config'")
    if (
        fcfg.get("config_id") != FROZEN_H4_CONFIG_ID
        or fcfg.get("variant") != FROZEN_H4_VARIANT
        or fcfg.get("min_support") != FROZEN_H4_MIN_SUPPORT
        or float(fcfg.get("k", -1)) != FROZEN_H4_K
    ):
        raise AuditFailure(f"{label}: frozen_config does not match H4_s1_k10: {fcfg!r}")

    up = raw.get("upstream_hashes")
    if not isinstance(up, dict):
        raise AuditFailure(f"{label}: missing 'upstream_hashes'")
    if str(up.get("cohorts_ready_sha256", "")).lower() != cohorts_verified["marker_sha256"]:
        raise AuditFailure(
            f"{label}: stale or mismatched cohorts_ready_sha256 "
            f"(B_FINAL={up.get('cohorts_ready_sha256')!r}, A={cohorts_verified['marker_sha256']!r})"
        )
    if str(up.get("replay_ready_sha256", "")).lower() != replay_verified["marker_sha256"]:
        raise AuditFailure(
            f"{label}: stale or mismatched replay_ready_sha256 "
            f"(B_FINAL={up.get('replay_ready_sha256')!r}, B_REPLAY={replay_verified['marker_sha256']!r})"
        )
    c_sig_path = up.get("c_heavy_slot_signal_path")
    c_sig_sha = up.get("c_heavy_slot_signal_sha256")
    if isinstance(c_sig_path, str) and c_sig_path.endswith("RESIDUALS.ready.json"):
        if str(c_sig_sha or "").lower() != residuals_verified["marker_sha256"]:
            raise AuditFailure(
                f"{label}: c_heavy_slot_signal_sha256 disagrees with current C/RESIDUALS.ready.json"
            )

    final_entry = raw.get("FINAL") or raw.get("final_model")
    if not isinstance(final_entry, dict):
        raise AuditFailure(f"{label}: missing 'FINAL' / 'final_model' entry")
    if final_entry.get("is_final") is not True:
        raise AuditFailure(f"{label}: FINAL entry must have is_final=True")

    final_sha = str(final_entry.get("manifest_sha256", "")).lower()
    if not is_hex_sha256(final_sha):
        raise AuditFailure(f"{label}: invalid FINAL manifest_sha256: {final_sha!r}")
    if final_sha in {replay_verified["f1_manifest_sha256"], replay_verified["f2_manifest_sha256"]}:
        raise AuditFailure(f"{label}: FINAL manifest_sha256 must be distinct from F1 and F2")

    outputs = raw.get("outputs")
    if not isinstance(outputs, dict) or not outputs:
        raise AuditFailure(f"{label}: missing or empty 'outputs' digest map")

    final_dir = _resolve_repo_dir(
        final_entry.get("model_dir"), repo_root=repo_root, label=f"{label}.FINAL.model_dir"
    )
    final_bundle = _verify_h4_model_bundle(
        final_dir,
        expected_manifest_sha256=final_sha,
        expected_file_hashes=final_entry.get("file_hashes"),
        repo_root=repo_root,
        label=f"{label}.FINAL_model",
    )

    verified_files = list(final_bundle["verified_files"])
    for out_rel, out_sha in outputs.items():
        fp = _resolve_repo_file(out_rel, repo_root=repo_root, label=f"{label}.outputs[{out_rel}]")
        verified_files.append(
            _verify_file_digest(fp, out_sha, label=f"{label}.outputs[{out_rel}]", repo_root=repo_root)
        )

    a_final = cohorts_verified["cohorts"]["final_train"]
    if str(final_entry.get("sample_id_sha256", "")).lower() != str(a_final["sample_id_sha256"]).lower():
        raise AuditFailure(f"{label}: FINAL training sample_id_sha256 disagrees with A/COHORTS final_train")
    b_fin_jsha = str(final_entry.get("journey_id_sha256", "")).lower()
    if b_fin_jsha not in {
        str(a_final["journey_key_sha256"]).lower(),
        str(a_final["journey_id_sha256"]).lower(),
    }:
        raise AuditFailure(f"{label}: FINAL training journey_id_sha256 disagrees with A/COHORTS final_train")

    return {
        "marker_path": marker_path.resolve(),
        "marker_sha256": sha256_file(marker_path).lower(),
        **hdr,
        "final_model_dir": final_dir,
        "final_manifest_sha256": final_sha,
        "verified_files": verified_files,
        "raw": raw,
    }


def verify_residuals_marker(
    marker_path: Path,
    *,
    cohorts_verified: Mapping[str, Any],
    replay_verified: Mapping[str, Any],
    repo_root: Path,
) -> dict[str, Any]:
    """Strictly verify C/local/RESIDUALS.ready.json, upstream chain, oof.parquet & f2_reference."""
    label = "C/RESIDUALS.ready.json"
    assert_path_permitted(marker_path)
    if not marker_path.is_file():
        raise AuditFailure(f"{label}: missing required readiness marker at {marker_path}")
    raw = json.loads(marker_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise AuditFailure(f"{label}: JSON root must be an object")

    hdr = _verify_common_marker_header(
        raw, expected_role="C", expected_stage="RESIDUALS", label=label
    )

    cfg = raw.get("config")
    if not isinstance(cfg, dict):
        raise AuditFailure(f"{label}: missing 'config'")
    if (
        cfg.get("config_id") != FROZEN_H4_CONFIG_ID
        or cfg.get("variant") != FROZEN_H4_VARIANT
        or cfg.get("min_support") != FROZEN_H4_MIN_SUPPORT
        or float(cfg.get("k", -1)) != FROZEN_H4_K
    ):
        raise AuditFailure(f"{label}: config does not match frozen H4_s1_k10: {cfg!r}")

    up_id = raw.get("upstream_identities")
    if not isinstance(up_id, dict):
        raise AuditFailure(f"{label}: missing 'upstream_identities'")
    if str(up_id.get("cohorts_ready_sha256", "")).lower() != cohorts_verified["marker_sha256"]:
        raise AuditFailure(
            f"{label}: stale or mismatched cohorts_ready_sha256 "
            f"(C={up_id.get('cohorts_ready_sha256')!r}, A={cohorts_verified['marker_sha256']!r})"
        )
    if str(up_id.get("replay_ready_sha256", "")).lower() != replay_verified["marker_sha256"]:
        raise AuditFailure(
            f"{label}: stale or mismatched replay_ready_sha256 "
            f"(C={up_id.get('replay_ready_sha256')!r}, B={replay_verified['marker_sha256']!r})"
        )
    if str(up_id.get("F1_model_manifest_sha256", "")).lower() != replay_verified["f1_manifest_sha256"]:
        raise AuditFailure(f"{label}: F1_model_manifest_sha256 disagrees with B/REPLAY")
    if str(up_id.get("F2_model_manifest_sha256", "")).lower() != replay_verified["f2_manifest_sha256"]:
        raise AuditFailure(f"{label}: F2_model_manifest_sha256 disagrees with B/REPLAY")

    outputs = raw.get("outputs")
    if not isinstance(outputs, dict) or not outputs:
        raise AuditFailure(f"{label}: missing or empty 'outputs' mapping")

    mandatory_outputs = (
        "oof_parquet",
        "f2_reference_predictions_parquet",
        "metrics_summary_json",
        "metrics_by_date_csv",
        "metrics_by_duration_csv",
        "residuals_report_md",
    )
    verified_files: list[dict[str, Any]] = []
    resolved: dict[str, Path] = {}
    for key in mandatory_outputs:
        entry = outputs.get(key)
        if not isinstance(entry, dict):
            raise AuditFailure(f"{label}: missing mandatory output entry {key!r}")
        fp = _resolve_repo_file(entry.get("path"), repo_root=repo_root, label=f"{label}.outputs[{key}]")
        v = _verify_file_digest(fp, entry.get("sha256"), label=f"{label}.outputs[{key}]", repo_root=repo_root)
        verified_files.append(v)
        resolved[key] = fp

    if outputs["f2_reference_predictions_parquet"].get("pooled_with_replay") is not False:
        raise AuditFailure(f"{label}: f2_reference_predictions_parquet must declare pooled_with_replay=False")
    if resolved["oof_parquet"] == resolved["f2_reference_predictions_parquet"]:
        raise AuditFailure(f"{label}: oof_parquet and f2_reference_predictions_parquet must be separate files")

    counts = raw.get("counts")
    if not isinstance(counts, dict) or "F1" not in counts or "F2" not in counts:
        raise AuditFailure(f"{label}: missing counts.F1 or counts.F2")
    for fold_id, a_key in (("F1", "f1_score"), ("F2", "f2_score")):
        c_cnt = counts[fold_id]
        a_cnt = cohorts_verified["cohorts"][a_key]
        if int(c_cnt.get("rows", -1)) != int(a_cnt["rows"]):
            raise AuditFailure(f"{label}: counts.{fold_id}.rows disagrees with A/COHORTS.{a_key}.rows")
        if int(c_cnt.get("journeys", -1)) != int(a_cnt["journeys"]):
            raise AuditFailure(f"{label}: counts.{fold_id}.journeys disagrees with A/COHORTS.{a_key}.journeys")
        if str(c_cnt.get("sample_id_sha256", "")).lower() != str(a_cnt["sample_id_sha256"]).lower():
            raise AuditFailure(f"{label}: counts.{fold_id}.sample_id_sha256 disagrees with A/COHORTS.{a_key}")

    return {
        "marker_path": marker_path.resolve(),
        "marker_sha256": sha256_file(marker_path).lower(),
        **hdr,
        "oof_parquet_path": resolved["oof_parquet"],
        "f2_reference_parquet_path": resolved["f2_reference_predictions_parquet"],
        "verified_files": verified_files,
        "raw": raw,
    }


def verify_all_upstream_markers(
    experiment_root: Path,
    *,
    repo_root: Path,
    require_original_h4_hash: bool = True,
) -> dict[str, Any]:
    """Verify all four mandatory markers (A/COHORTS, B/REPLAY, B/FINAL, C/RESIDUALS) and their chain.

    Fails closed if ANY marker is missing, incomplete, mismatched, stale, or in fixture mode.
    """
    errors: list[str] = []
    missing_markers: list[str] = []
    verified: dict[str, Any] = {}

    paths_map = {
        key: (experiment_root / rel) for key, rel in REQUIRED_UPSTREAM_MARKERS.items()
    }
    for key, mp in paths_map.items():
        if not mp.is_file():
            missing_markers.append(f"{key} ({REQUIRED_UPSTREAM_MARKERS[key]})")

    if missing_markers:
        return {
            "ready": False,
            "missing_markers": missing_markers,
            "errors": [f"Missing required readiness marker(s): {', '.join(missing_markers)}"],
            "verified": verified,
        }

    try:
        cohorts = verify_cohorts_marker(paths_map["A_COHORTS"], repo_root=repo_root)
        verified["A_COHORTS"] = cohorts
    except Exception as exc:
        errors.append(str(exc))
        return {"ready": False, "missing_markers": [], "errors": errors, "verified": verified}

    try:
        replay = verify_replay_marker(
            paths_map["B_REPLAY"],
            cohorts_verified=cohorts,
            repo_root=repo_root,
            require_original_h4_hash=require_original_h4_hash,
        )
        verified["B_REPLAY"] = replay
    except Exception as exc:
        errors.append(str(exc))
        return {"ready": False, "missing_markers": [], "errors": errors, "verified": verified}

    try:
        residuals = verify_residuals_marker(
            paths_map["C_RESIDUALS"],
            cohorts_verified=cohorts,
            replay_verified=replay,
            repo_root=repo_root,
        )
        verified["C_RESIDUALS"] = residuals
    except Exception as exc:
        errors.append(str(exc))
        return {"ready": False, "missing_markers": [], "errors": errors, "verified": verified}

    try:
        final = verify_final_marker(
            paths_map["B_FINAL"],
            cohorts_verified=cohorts,
            replay_verified=replay,
            residuals_verified=residuals,
            repo_root=repo_root,
        )
        verified["B_FINAL"] = final
    except Exception as exc:
        errors.append(str(exc))
        return {"ready": False, "missing_markers": [], "errors": errors, "verified": verified}

    try:
        identities = verify_model_identities(
            original_h4_manifest_sha256=(
                ORIGINAL_H4_MANIFEST_SHA256 if require_original_h4_hash else replay["f1_manifest_sha256"]
            ),
            f1_model_manifest_sha256=replay["f1_manifest_sha256"],
            f2_model_manifest_sha256=replay["f2_manifest_sha256"],
            final_model_manifest_sha256=final["final_manifest_sha256"],
            require_production_original=require_original_h4_hash,
        )
    except Exception as exc:
        errors.append(str(exc))
        return {"ready": False, "missing_markers": [], "errors": errors, "verified": verified}

    return {
        "ready": True,
        "missing_markers": [],
        "errors": [],
        "verified": verified,
        "model_identities": identities,
        "upstream_hashes": {
            REQUIRED_UPSTREAM_MARKERS[k]: verified[k]["marker_sha256"]
            for k in ("A_COHORTS", "B_REPLAY", "B_FINAL", "C_RESIDUALS")
        },
    }


def parse_ist_series(values: pd.Series | Sequence[Any]) -> pd.Series:
    """Parse timezone-aware timestamps and normalize to Asia/Kolkata."""
    s = pd.Series(values)
    if s.isna().any():
        raise AuditFailure(f"Timestamp series contains {int(s.isna().sum())} missing value(s)")
    if isinstance(s.dtype, pd.DatetimeTZDtype):
        return s.dt.tz_convert(IST_TZ)
    if pd.api.types.is_datetime64_any_dtype(s.dtype):
        raise AuditFailure("Timestamp column is timezone-naive; timezone-aware instants required")
    parsed = pd.to_datetime(s, utc=True, errors="raise")
    return parsed.dt.tz_convert(IST_TZ)


def to_ist_timestamp(iso_str: str) -> pd.Timestamp:
    ts = pd.Timestamp(iso_str)
    if ts.tzinfo is None:
        raise AuditFailure(f"Cutoff timestamp must be timezone-aware, got {iso_str!r}")
    return ts.tz_convert(IST_TZ)


def validate_int64_unique_ids(series: pd.Series, label: str) -> np.ndarray:
    """Validate non-null, unique, exact int64 sample_id values."""
    if series.isna().any():
        raise AuditFailure(f"{label} contains {int(series.isna().sum())} null sample_id(s)")
    if pd.api.types.is_bool_dtype(series.dtype) or not pd.api.types.is_integer_dtype(series.dtype):
        raise AuditFailure(f"{label} sample_id must be integer dtype, got {series.dtype}")
    arr = series.to_numpy(dtype=np.int64, copy=False)
    if np.unique(arr).size != arr.size:
        raise AuditFailure(f"{label} contains {arr.size - int(np.unique(arr).size)} duplicate sample_id(s)")
    return arr


def _canonical_journey_set(series: pd.Series) -> set[str]:
    if series.isna().any():
        raise AuditFailure(f"journey_id contains {int(series.isna().sum())} missing value(s)")
    vals = series.astype(str).str.strip()
    if (vals == "").any():
        raise AuditFailure("journey_id contains empty/whitespace string value(s)")
    return set(vals.unique().tolist())


def _extract_strict_float64(series: pd.Series, label: str) -> np.ndarray:
    """Reject missing, null, boolean, non-numeric, or non-finite values strictly."""
    if pd.api.types.is_bool_dtype(series.dtype):
        raise AuditFailure(f"{label} must be numeric float64, not boolean")
    if series.isna().any():
        raise AuditFailure(f"{label} contains {int(series.isna().sum())} missing/null value(s)")
    if series.dtype == object or pd.api.types.is_string_dtype(series.dtype):
        for item in series.tolist():
            if isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, float, np.integer, np.floating)):
                raise AuditFailure(
                    f"{label} contains non-numeric value {item!r} ({type(item).__name__})"
                )
    elif not pd.api.types.is_numeric_dtype(series.dtype):
        raise AuditFailure(f"{label} must be numeric, got dtype {series.dtype}")
    arr = series.to_numpy(dtype=np.float64, copy=False)
    if not np.all(np.isfinite(arr)):
        bad = int((~np.isfinite(arr)).sum())
        raise AuditFailure(f"{label} contains {bad} non-finite value(s)")
    return arr


def verify_supplied_residuals(
    df: pd.DataFrame,
    *,
    fold_name: str,
    atol: float = RESIDUAL_TOL_MIN,
    rtol: float = RESIDUAL_RTOL,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Independently verify supplied residual_min against actual_delay_min - predicted_delay_min.

    D-01 rules:
      1. Require residual_min column present (never silently fabricated or overwritten beforehand).
      2. Reject missing, null, boolean, non-numeric, or non-finite supplied residuals.
      3. Independently calculate actual - predicted in float64.
      4. Compare with np.isclose(..., rtol=0.0, atol=atol) — zero relative tolerance.
      5. Fail closed on any mismatch; record n_checked, mismatch_count, max_abs_error.
      6. Return independently recomputed float64 residuals ONLY after verification passes.
    """
    if "residual_min" not in df.columns:
        raise AuditFailure(
            f"{fold_name}: required 'residual_min' column is missing from supplied OOF data"
        )
    actual = _extract_strict_float64(df["actual_delay_min"], f"{fold_name}.actual_delay_min")
    pred = _extract_strict_float64(df["predicted_delay_min"], f"{fold_name}.predicted_delay_min")
    supplied = _extract_strict_float64(df["residual_min"], f"{fold_name}.residual_min")

    recomputed = actual - pred
    abs_diff = np.abs(recomputed - supplied)
    ok_mask = np.isclose(recomputed, supplied, rtol=float(rtol), atol=float(atol))
    mismatch_count = int(np.count_nonzero(~ok_mask))
    max_abs_err = float(np.max(abs_diff)) if abs_diff.size > 0 else 0.0

    stats = {
        "n_checked": int(supplied.size),
        "mismatch_count": mismatch_count,
        "max_abs_error_min": max_abs_err,
        "atol_min": float(atol),
        "rtol": float(rtol),
        "passed": mismatch_count == 0,
    }
    if mismatch_count > 0:
        first_idx = int(np.flatnonzero(~ok_mask)[0])
        raise AuditFailure(
            f"{fold_name}: supplied residual_min failed independent verification "
            f"(mismatch_count={mismatch_count}/{supplied.size}, max_abs_error={max_abs_err:.6g}, "
            f"first_mismatch_row={first_idx}: actual={actual[first_idx]}, pred={pred[first_idx]}, "
            f"recomputed={recomputed[first_idx]}, supplied={supplied[first_idx]})"
        )
    return recomputed, stats


def audit_fold_residuals_and_chronology(
    df: pd.DataFrame,
    *,
    fold_name: str,
    window_start_ist: str,
    window_end_ist: str,
    train_journey_ids: set[Any] | None = None,
    train_sample_ids: np.ndarray | None = None,
    expected_sample_ids: np.ndarray | None = None,
    residual_tol: float = RESIDUAL_TOL_MIN,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Independently verify one OOF fold (F1 or F2) and return verified recomputed residuals."""
    required = (
        "sample_id",
        "journey_id",
        "actual_delay_min",
        "predicted_delay_min",
        "residual_min",
        "scheduled_segment_duration_min",
        "current_delay_min",
        "prediction_timestamp_ist",
        "destination_reported_at_ist",
    )
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise AuditFailure(f"{fold_name} frame missing required columns: {missing}")

    if len(df) == 0:
        raise AuditFailure(f"{fold_name} frame is empty")

    sample_ids = validate_int64_unique_ids(df["sample_id"], fold_name)
    if expected_sample_ids is not None:
        exp_sorted = np.sort(np.asarray(expected_sample_ids, dtype=np.int64))
        act_sorted = np.sort(sample_ids)
        if exp_sorted.size != act_sorted.size or not np.array_equal(exp_sorted, act_sorted):
            raise AuditFailure(
                f"{fold_name} sample_id set does not match A's cohort index "
                f"(expected {exp_sorted.size}, got {act_sorted.size})"
            )

    sample_overlap_count = 0
    if train_sample_ids is not None:
        s_ov = np.intersect1d(sample_ids, np.asarray(train_sample_ids, dtype=np.int64))
        sample_overlap_count = int(s_ov.size)
        if sample_overlap_count > 0:
            raise AuditFailure(
                f"{fold_name} has {sample_overlap_count} overlapping sample_id(s) between train and score"
            )

    score_journeys = _canonical_journey_set(df["journey_id"])
    journey_overlap_count = 0
    if train_journey_ids is not None:
        train_norm = {str(x).strip() for x in train_journey_ids}
        overlap = score_journeys & train_norm
        journey_overlap_count = len(overlap)
        if journey_overlap_count > 0:
            raise AuditFailure(
                f"{fold_name} has {journey_overlap_count} overlapping physical journey_id(s) between train and score"
            )

    dur = _extract_strict_float64(
        df["scheduled_segment_duration_min"], f"{fold_name}.scheduled_segment_duration_min"
    )
    if np.any(dur < 0.0):
        raise AuditFailure(f"{fold_name}.scheduled_segment_duration_min contains negative values")
    _extract_strict_float64(df["current_delay_min"], f"{fold_name}.current_delay_min")

    # D-01: Verify supplied residual_min strictly before using recomputed residuals downstream.
    recomputed_res, res_check = verify_supplied_residuals(
        df, fold_name=fold_name, atol=residual_tol, rtol=RESIDUAL_RTOL
    )

    pred_ts = parse_ist_series(df["prediction_timestamp_ist"])
    dest_ts = parse_ist_series(df["destination_reported_at_ist"])
    bad_chrono = int((dest_ts < pred_ts).sum())
    if bad_chrono > 0:
        raise AuditFailure(
            f"{fold_name} has {bad_chrono} row(s) with destination_reported_at_ist < prediction_timestamp_ist"
        )

    s_ts = to_ist_timestamp(window_start_ist)
    e_ts = to_ist_timestamp(window_end_ist)
    min_pred = pred_ts.min()
    max_dest = dest_ts.max()
    if not (min_pred >= s_ts):
        raise AuditFailure(
            f"{fold_name} violates window start {window_start_ist}: min_pred={min_pred.isoformat()}"
        )
    if not (max_dest < e_ts):
        raise AuditFailure(
            f"{fold_name} violates window end {window_end_ist}: max_dest={max_dest.isoformat()}"
        )

    return recomputed_res, {
        "fold": fold_name,
        "n_samples": int(len(df)),
        "n_journeys": len(score_journeys),
        "train_score_sample_overlap": sample_overlap_count,
        "train_score_journey_overlap": journey_overlap_count,
        "residual_verification": res_check,
        "invalid_chronology_rows": bad_chrono,
        "min_prediction_timestamp_ist": min_pred.isoformat(),
        "max_destination_reported_at_ist": max_dest.isoformat(),
        "window_start_ist": s_ts.isoformat(),
        "window_end_ist": e_ts.isoformat(),
        "passed": True,
    }


def audit_index_and_training_folds(
    index_path: Path,
    *,
    cohorts_metadata: Mapping[str, Any],
) -> dict[str, Any]:
    """Directly verify A's index.parquet membership hashes, fit cutoffs, and zero train/score overlap."""
    assert_path_permitted(index_path)
    if not index_path.is_file():
        raise AuditFailure(f"A's index.parquet not found at {index_path}")

    con = duckdb.connect()
    try:
        con.execute("SET threads = 2")
        con.execute("SET memory_limit = '3GB'")
        con.execute(f"SET TimeZone = '{IST_TZ}'")
        idx_sql = "'" + index_path.resolve().as_posix().replace("'", "''") + "'"
        idx_df = con.execute(
            f"""
            SELECT
                sample_id,
                journey_id,
                journey_key,
                prediction_timestamp_ist,
                destination_reported_at_ist,
                f1_train,
                f1_score,
                f2_train,
                f2_score,
                final_train
            FROM read_parquet({idx_sql})
            ORDER BY sample_id ASC
            """
        ).df()
    finally:
        con.close()

    validate_int64_unique_ids(idx_df["sample_id"], "A_index")
    pred_ts = parse_ist_series(idx_df["prediction_timestamp_ist"])
    dest_ts = parse_ist_series(idx_df["destination_reported_at_ist"])
    bad_chrono = int((dest_ts < pred_ts).sum())
    if bad_chrono > 0:
        raise AuditFailure(f"A index.parquet has {bad_chrono} chronology violation row(s)")

    window_bounds = {
        "f1_train": ("2025-12-01T00:00:00+05:30", F1_START_IST),
        "f1_score": (F1_START_IST, F1_END_IST),
        "f2_train": (F2_TRAIN_START_IST, F2_TRAIN_END_IST),
        "f2_score": (F2_SCORE_START_IST, F2_SCORE_END_IST),
        "final_train": (FINAL_TRAIN_START_IST, FINAL_TRAIN_END_IST),
    }

    cohort_checks: dict[str, Any] = {}
    sample_sets: dict[str, np.ndarray] = {}
    jkey_sets: dict[str, set[int]] = {}
    jstr_sets: dict[str, set[str]] = {}

    for cname, (w_start, w_end) in window_bounds.items():
        mask = idx_df[cname].to_numpy(dtype=bool)
        sids = idx_df.loc[mask, "sample_id"].to_numpy(dtype=np.int64)
        jkeys = idx_df.loc[mask, "journey_key"].to_numpy(dtype=np.int64)
        jstrs = idx_df.loc[mask, "journey_id"].astype(str)

        s_sha = sha256_int64_set(sids)
        jk_sha = sha256_int64_set(jkeys)
        js_sha = sha256_string_set(jstrs)

        expected = cohorts_metadata[cname]
        if int(sids.size) != int(expected["rows"]):
            raise AuditFailure(
                f"A index {cname} row count mismatch: actual={sids.size}, declared={expected['rows']}"
            )
        n_j = int(np.unique(jkeys).size)
        if n_j != int(expected["journeys"]) or int(jstrs.nunique()) != n_j:
            raise AuditFailure(
                f"A index {cname} journey count mismatch: jkey={n_j}, jstr={jstrs.nunique()}, declared={expected['journeys']}"
            )
        if s_sha != str(expected["sample_id_sha256"]).lower():
            raise AuditFailure(f"A index {cname} sample_id_sha256 mismatch against COHORTS.ready.json")
        if jk_sha != str(expected["journey_key_sha256"]).lower():
            raise AuditFailure(f"A index {cname} journey_key_sha256 mismatch against COHORTS.ready.json")
        if js_sha != str(expected["journey_id_sha256"]).lower():
            raise AuditFailure(f"A index {cname} journey_id_sha256 mismatch against COHORTS.ready.json")

        min_p = pred_ts.loc[mask].min()
        max_d = dest_ts.loc[mask].max()
        s_ts = to_ist_timestamp(w_start)
        e_ts = to_ist_timestamp(w_end)
        if not (min_p >= s_ts):
            raise AuditFailure(f"A index {cname} violates start bound {w_start}: min_pred={min_p.isoformat()}")
        if not (max_d < e_ts):
            raise AuditFailure(f"A index {cname} violates end cutoff {w_end}: max_dest={max_d.isoformat()}")

        sample_sets[cname] = sids
        jkey_sets[cname] = set(int(x) for x in np.unique(jkeys))
        jstr_sets[cname] = set(jstrs.unique().tolist())
        cohort_checks[cname] = {
            "rows": int(sids.size),
            "journeys": n_j,
            "sample_id_sha256": s_sha,
            "journey_key_sha256": jk_sha,
            "journey_id_sha256": js_sha,
            "min_prediction_timestamp_ist": min_p.isoformat(),
            "max_destination_reported_at_ist": max_d.isoformat(),
            "window_start_ist": s_ts.isoformat(),
            "window_end_exclusive_ist": e_ts.isoformat(),
            "strict_cutoff_available": True,
        }

    overlap_checks: dict[str, Any] = {}
    for fold_name, tr_k, sc_k in (("F1", "f1_train", "f1_score"), ("F2", "f2_train", "f2_score")):
        s_ov = int(np.intersect1d(sample_sets[tr_k], sample_sets[sc_k]).size)
        jk_ov = len(jkey_sets[tr_k] & jkey_sets[sc_k])
        js_ov = len(jstr_sets[tr_k] & jstr_sets[sc_k])
        if s_ov > 0 or jk_ov > 0 or js_ov > 0:
            raise AuditFailure(
                f"A index {fold_name} train/score leakage detected: "
                f"sample_overlap={s_ov}, journey_key_overlap={jk_ov}, journey_id_overlap={js_ov}"
            )
        overlap_checks[fold_name] = {
            "sample_overlap": s_ov,
            "journey_key_overlap": jk_ov,
            "journey_id_overlap": js_ov,
            "zero_overlap_verified": True,
        }

    return {
        "index_rows": int(len(idx_df)),
        "chronology_violations": bad_chrono,
        "cohorts": cohort_checks,
        "train_score_overlap": overlap_checks,
        "sample_sets": sample_sets,
        "jkey_sets": jkey_sets,
        "jstr_sets": jstr_sets,
    }


def load_spotcheck_features_via_source_manifest(
    *,
    index_path: Path,
    source_manifest_path: Path,
    repo_root: Path,
    cohort: str,
    sample_ids: np.ndarray,
) -> pd.DataFrame:
    """Reconstruct exact 14-column H4 feature rows for sampled sample_ids via A's verified manifest."""
    assert_path_permitted(index_path)
    assert_path_permitted(source_manifest_path)
    sample_ids_arr = np.sort(np.unique(np.asarray(sample_ids, dtype=np.int64)))
    if sample_ids_arr.size == 0:
        raise AuditFailure(f"Spot-check sample_ids for {cohort} must be non-empty")

    manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    ctx_paths: list[Path] = []
    for sp in ("train", "validation"):
        entries = manifest.get("splits", {}).get(sp, [])
        for entry in entries:
            cp = _resolve_repo_file(
                entry.get("context_path"), repo_root=repo_root, label=f"source_manifest.{sp}.context"
            )
            ctx_paths.append(cp)
    if not ctx_paths:
        raise AuditFailure("No permitted context files found in A's source_manifest.json")

    con = duckdb.connect()
    try:
        con.execute("SET threads = 2")
        con.execute("SET memory_limit = '3GB'")
        con.register("sampled_ids", pd.DataFrame({"sample_id": sample_ids_arr}))
        idx_sql = "'" + index_path.resolve().as_posix().replace("'", "''") + "'"
        ctx_sql = "[" + ", ".join("'" + p.resolve().as_posix().replace("'", "''") + "'" for p in ctx_paths) + "]"
        df = con.execute(
            f"""
            SELECT
                CAST(idx.sample_id AS BIGINT) AS sample_id,
                CAST(idx.journey_key AS BIGINT) AS journey_id,
                CAST(idx.trigger_key AS BIGINT) AS trigger_id,
                CAST(idx.destination_event_key AS BIGINT) AS destination_event_id,
                CAST(c.train_no AS VARCHAR) AS train_no,
                CAST(c.train_type_normalized AS VARCHAR) AS train_type_normalized,
                CAST(c.current_station_code AS VARCHAR) AS current_station_code,
                CAST(c.destination_station_code AS VARCHAR) AS destination_station_code,
                CAST(c.current_delay_min AS DOUBLE) AS current_delay_min,
                CAST(c.scheduled_segment_duration_min AS DOUBLE) AS scheduled_segment_duration_min,
                CAST(c.current_zone AS VARCHAR) AS current_zone,
                CAST(c.destination_zone AS VARCHAR) AS destination_zone
            FROM sampled_ids AS s
            INNER JOIN read_parquet({idx_sql}) AS idx
                ON s.sample_id = idx.sample_id
            INNER JOIN read_parquet({ctx_sql}) AS c
                ON idx.sample_id = c.sample_id
            WHERE idx.{cohort} = TRUE
            ORDER BY idx.sample_id ASC
            """
        ).df()
    finally:
        con.close()

    got_ids = validate_int64_unique_ids(df["sample_id"], f"{cohort}_spotcheck_features")
    if got_ids.size != sample_ids_arr.size or not np.array_equal(got_ids, sample_ids_arr):
        raise AuditFailure(
            f"{cohort}: exact 1:1 sample_id correspondence failed reconstructing spot-check features "
            f"(requested {sample_ids_arr.size}, retrieved {got_ids.size})"
        )

    df["delay_bucket"] = compute_delay_bucket(df["current_delay_min"])
    df["duration_bucket"] = compute_duration_bucket(df["scheduled_segment_duration_min"])
    for col in (
        "train_no",
        "train_type_normalized",
        "current_station_code",
        "destination_station_code",
        "current_zone",
        "destination_zone",
    ):
        s = df[col].astype("string")
        df[col] = s.mask(s.str.strip() == "", pd.NA)
    return df[list(FEATURE_COLUMNS)].copy()


def select_deterministic_sample_ids(
    sample_ids: np.ndarray | pd.Series,
    *,
    seed: int,
    sample_size: int,
) -> np.ndarray:
    """Deterministically sample unique sorted int64 sample_ids using a fixed seed."""
    sorted_ids = np.sort(np.unique(np.asarray(sample_ids, dtype=np.int64)))
    if sorted_ids.size == 0:
        raise AuditFailure("Cannot select spot-check sample from empty sample_id array")
    n_check = min(int(sample_size), int(sorted_ids.size))
    if n_check <= 0:
        raise AuditFailure(f"Spot-check sample_size must be positive, got {sample_size}")
    rng = np.random.default_rng(int(seed))
    chosen_idx = np.sort(rng.choice(sorted_ids.size, size=n_check, replace=False))
    return sorted_ids[chosen_idx]


def audit_combined_calibration_cohort(
    early_df: pd.DataFrame,
    later_df: pd.DataFrame,
    *,
    cutoff_end_ist: str = F2_SCORE_END_IST,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Verify combined = concat(F1, F2) has unique IDs, disjoint journeys, and labels < Jan 16."""
    early_ids = validate_int64_unique_ids(early_df["sample_id"], "F1")
    later_ids = validate_int64_unique_ids(later_df["sample_id"], "F2")
    id_overlap = np.intersect1d(early_ids, later_ids)
    if id_overlap.size > 0:
        raise AuditFailure(
            f"Combined calibration cohort has {int(id_overlap.size)} duplicate sample_id(s) across F1 and F2"
        )

    early_j = _canonical_journey_set(early_df["journey_id"])
    later_j = _canonical_journey_set(later_df["journey_id"])
    j_overlap = early_j & later_j
    if j_overlap:
        raise AuditFailure(
            f"Combined calibration cohort has {len(j_overlap)} overlapping journey_id(s) across F1 and F2"
        )

    combined = pd.concat([early_df, later_df], ignore_index=True)
    validate_int64_unique_ids(combined["sample_id"], "combined_oof")
    dest_ts = parse_ist_series(combined["destination_reported_at_ist"])
    end_ts = to_ist_timestamp(cutoff_end_ist)
    max_dest = dest_ts.max()
    if not (max_dest < end_ts):
        raise AuditFailure(
            f"Combined calibration cohort label not available strictly before {cutoff_end_ist}: "
            f"max_dest={max_dest.isoformat()}"
        )

    return combined, {
        "n_samples": int(len(combined)),
        "n_journeys": int(combined["journey_id"].nunique()),
        "f1_samples": int(len(early_df)),
        "f2_samples": int(len(later_df)),
        "cross_fold_sample_overlap": 0,
        "cross_fold_journey_overlap": 0,
        "max_destination_reported_at_ist": max_dest.isoformat(),
        "strictly_before_ist": end_ts.isoformat(),
        "passed": True,
    }


def verify_model_identities(
    *,
    original_h4_manifest_sha256: str,
    f1_model_manifest_sha256: str,
    f2_model_manifest_sha256: str,
    final_model_manifest_sha256: str,
    require_production_original: bool = True,
) -> dict[str, Any]:
    """Verify role-specific H4 model identities are valid and distinct where required."""
    orig = original_h4_manifest_sha256.lower()
    f1 = f1_model_manifest_sha256.lower()
    f2 = f2_model_manifest_sha256.lower()
    fin = final_model_manifest_sha256.lower()

    for nm, val in (("original", orig), ("f1", f1), ("f2", f2), ("final", fin)):
        if not is_hex_sha256(val):
            raise AuditFailure(f"Invalid {nm} manifest SHA-256: {val!r}")

    if require_production_original and orig != ORIGINAL_H4_MANIFEST_SHA256:
        raise AuditFailure(
            f"Original H4 manifest hash mismatch: expected {ORIGINAL_H4_MANIFEST_SHA256}, got {orig}"
        )
    if f1 != orig:
        raise AuditFailure(
            f"F1 must use verified original December H4 ({orig}), got {f1}"
        )
    if f2 == orig:
        raise AuditFailure("F2 fresh fit must have a new identity distinct from original December H4")
    if fin == orig:
        raise AuditFailure("FINAL fresh fit must have a new identity distinct from original December H4")
    if fin == f2:
        raise AuditFailure("FINAL fresh fit must have an identity distinct from F2 fresh fit")

    return {
        "original_h4_manifest_sha256": orig,
        "f1_model_manifest_sha256": f1,
        "f2_model_manifest_sha256": f2,
        "final_model_manifest_sha256": fin,
        "distinct_fresh_identities_verified": True,
    }


def spotcheck_canonical_predictions(
    *,
    model_dir: Path,
    expected_model_manifest_sha256: str,
    features_df: pd.DataFrame,
    supplied_predictions: pd.DataFrame,
    sampled_ids: np.ndarray | None = None,
    require_production_training_rows: bool = False,
    seed: int = RANDOM_SPOTCHECK_SEED,
    sample_size: int = RANDOM_SPOTCHECK_SAMPLE_SIZE,
    tol: float = PREDICTION_SPOTCHECK_TOL_MIN,
    label: str = "spotcheck",
) -> dict[str, Any]:
    """Independently spot-check canonical H4_s1_k10 predictions using HistoricalPredictor directly.

    Fails closed if features are missing, model identity mismatches, correspondence is not 1:1,
    or max discrepancy exceeds tol (1e-6 min). Never uses Stage C's scorer as oracle.
    """
    if features_df is None or len(features_df) == 0:
        raise AuditFailure(f"{label}: mandatory canonical spot-check features are missing or empty")
    assert_path_permitted(model_dir)
    predictor = HistoricalPredictor(
        model_dir=model_dir,
        require_production_training_rows=require_production_training_rows,
    )
    if predictor.model_identity.lower() != expected_model_manifest_sha256.lower():
        raise AuditFailure(
            f"{label}: loaded HistoricalPredictor identity {predictor.model_identity} "
            f"!= expected {expected_model_manifest_sha256}"
        )

    if sampled_ids is not None:
        target_ids = np.sort(np.unique(np.asarray(sampled_ids, dtype=np.int64)))
    else:
        target_ids = select_deterministic_sample_ids(
            supplied_predictions["sample_id"], seed=seed, sample_size=sample_size
        )

    pred_sub = supplied_predictions.loc[
        supplied_predictions["sample_id"].isin(target_ids), ["sample_id", "predicted_delay_min"]
    ].copy()
    feat_sub = features_df.loc[features_df["sample_id"].isin(target_ids)].copy()
    if len(pred_sub) != target_ids.size or len(feat_sub) != target_ids.size:
        raise AuditFailure(
            f"{label}: 1:1 correspondence failed for sampled IDs "
            f"(target={target_ids.size}, pred={len(pred_sub)}, feat={len(feat_sub)})"
        )
    sub = pred_sub.merge(feat_sub, on="sample_id", how="inner", validate="one_to_one")
    sub = sub.sort_values("sample_id", kind="mergesort").reset_index(drop=True)
    if len(sub) == 0:
        raise AuditFailure(f"{label}: zero spot-check rows verified (non-zero required)")

    feat_input = sub.copy()
    if "delay_bucket" not in feat_input.columns:
        feat_input["delay_bucket"] = compute_delay_bucket(feat_input["current_delay_min"])
    if "duration_bucket" not in feat_input.columns:
        feat_input["duration_bucket"] = compute_duration_bucket(
            feat_input["scheduled_segment_duration_min"]
        )
    missing_feat = [c for c in FEATURE_COLUMNS if c not in feat_input.columns]
    if missing_feat:
        raise AuditFailure(f"{label}: spot-check feature frame missing canonical columns: {missing_feat}")

    canonical_input = feat_input[list(FEATURE_COLUMNS)].copy()
    recomputed = predictor.predict_batch(
        canonical_input,
        variant=FROZEN_H4_VARIANT,
        min_support=FROZEN_H4_MIN_SUPPORT,
        k=FROZEN_H4_K,
    )

    if not np.array_equal(
        recomputed["sample_id"].to_numpy(dtype=np.int64),
        sub["sample_id"].to_numpy(dtype=np.int64),
    ):
        raise AuditFailure(f"{label}: predictor output sample_id order mismatch")

    diffs = np.abs(
        recomputed["predicted_delay_min"].to_numpy(dtype=np.float64)
        - sub["predicted_delay_min"].to_numpy(dtype=np.float64)
    )
    max_diff = float(np.max(diffs))
    if not np.isfinite(max_diff) or max_diff > tol:
        raise AuditFailure(
            f"{label}: canonical H4_s1_k10 spot-check failed "
            f"(max_abs_diff={max_diff:.3e} > tol={tol:.3e})"
        )

    return {
        "label": label,
        "model_dir": str(model_dir),
        "model_identity_sha256": predictor.model_identity,
        "variant": FROZEN_H4_VARIANT,
        "min_support": FROZEN_H4_MIN_SUPPORT,
        "k": FROZEN_H4_K,
        "seed": int(seed),
        "n_checked": int(len(sub)),
        "max_abs_diff_min": max_diff,
        "tol_min": float(tol),
        "passed": True,
    }
