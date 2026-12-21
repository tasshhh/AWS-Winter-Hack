"""CLI and programmatic orchestrator for Stage B (H4 replay and final retraining)."""

from __future__ import annotations

import argparse
import json
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

from .adapter import (
    CandidateFitResult,
    DOCUMENTED_DEVIATIONS,
    fit_h4_candidate,
)
from .contract import (
    ADAPTER_CONTRACT_VERSION,
    ARTIFACT_FILENAMES,
    DEFAULT_COHORTS_READY_PATH,
    DEFAULT_C_SLOT_RELEASE_PATH,
    DEFAULT_LOCAL_DIR,
    DEFAULT_MEMORY_LIMIT,
    DEFAULT_ORIGINAL_H4_DIR,
    DEFAULT_RESIDUALS_READY_PATH,
    DEFAULT_THREADS,
    DEFAULT_V22_RELEASE_ROOT,
    DELAY_EDGES,
    DURATION_EDGES,
    EXPERIMENT_ID,
    F1_FIT_END_EXCLUSIVE_IST,
    FROZEN_CONFIG_ID,
    FROZEN_K,
    FROZEN_MIN_SUPPORT,
    FROZEN_VARIANT,
    HISTORICAL_CONTRACT_VERSION,
    KEYS,
    LEVELS,
    ORIGINAL_H4_MANIFEST_SHA256,
    PHASE_WINDOWS_IST,
    RELEASE_NAME,
    REPO_ROOT,
    ROLE,
    ROLE_DIR,
    RoleBError,
    assert_path_permitted,
    atomic_write_bytes,
    canonical_json_bytes,
    dependency_versions,
    relative_posix,
    sha256_file,
    utc_now_iso,
)
from .verify import (
    check_c_heavy_slot_released,
    verify_cohorts_ready,
    verify_original_artifacts_immutable,
    verify_original_h4_and_december_provenance,
)

BATCH_WRAPPER_IMPORT_EXAMPLE = """from models.experiments.h4_dec15_jan15_v1.B.adapter import load_candidate_predictor

# Load verified model (works for both original F1 and fresh F2; rejects hash mismatch)
predictor = load_candidate_predictor(
    model_dir="<model_dir_from_REPLAY_ready_json>",
    approved_manifest_sha256="<approved_manifest_sha256>",
)
# Explicit frozen H4_s1_k10 settings (variant="H4", min_support=1, k=10.0)
preds = predictor.predict_batch(features_df, variant="H4", min_support=1, k=10.0)
"""


def _table_schemas_summary() -> dict[str, list[str]]:
    return {
        level: list(KEYS[level])
        + ["sample_count", "journey_count", "median_change", "mean_change", "q25", "q75"]
        for level in LEVELS
    }


def _build_replay_ready_payload(
    *,
    run_id: str,
    original_ver: Any,
    cohorts_up: Any,
    f2_res: CandidateFitResult,
    repo_root: Path,
    total_elapsed_s: float,
) -> dict[str, Any]:
    f1_dir_rel = relative_posix(original_ver.model_dir, repo_root)
    f1_manifest_rel = relative_posix(original_ver.manifest_path, repo_root)
    f2_dir_rel = relative_posix(f2_res.output_dir, repo_root)
    f2_manifest_rel = relative_posix(f2_res.manifest_path, repo_root)

    f1_output_hashes = {
        relative_posix(original_ver.model_dir / fname, repo_root): digest
        for fname, digest in sorted(original_ver.file_hashes.items())
    }
    f2_output_hashes = {
        relative_posix(f2_res.output_dir / fname, repo_root): digest
        for fname, digest in sorted(f2_res.file_hashes.items())
    }

    return {
        "status": "PASS",
        "run_id": run_id,
        "role": ROLE,
        "stage": "REPLAY",
        "experiment_id": EXPERIMENT_ID,
        "contract_version": ADAPTER_CONTRACT_VERSION,
        "historical_contract_version": HISTORICAL_CONTRACT_VERSION,
        "release": RELEASE_NAME,
        "generated_at_utc": utc_now_iso(),
        "frozen_config": {
            "config_id": FROZEN_CONFIG_ID,
            "variant": FROZEN_VARIANT,
            "min_support": FROZEN_MIN_SUPPORT,
            "k": FROZEN_K,
            "delay_edges": list(DELAY_EDGES),
            "duration_edges": list(DURATION_EDGES),
        },
        "upstream_hashes": {
            "cohorts_ready_path": relative_posix(cohorts_up.ready_path, repo_root),
            "cohorts_ready_sha256": cohorts_up.ready_sha256,
            "original_h4_manifest_sha256": original_ver.manifest_sha256,
            "selected_config_sha256": original_ver.config_verified["selected_config_sha256"],
            "bucket_config_sha256": original_ver.config_verified["bucket_config_sha256"],
        },
        "approved_hashes": {
            "F1": original_ver.manifest_sha256,
            "F2": f2_res.model_identity,
        },
        "folds": {
            "F1": {
                "fold_id": "F1",
                "model_role": "ORIGINAL_DECEMBER_H4",
                "is_final": False,
                "dataset_id": "V2.2__train__december_2025_original",
                "model_dir": f1_dir_rel,
                "manifest_path": f1_manifest_rel,
                "manifest_sha256": original_ver.manifest_sha256,
                "approved_hash": original_ver.manifest_sha256,
                "adapter_module": "models.experiments.h4_dec15_jan15_v1.B.adapter",
                "fit_end_exclusive_ist": F1_FIT_END_EXCLUSIVE_IST,
                "training_rows": original_ver.training_rows,
                "distinct_journeys": original_ver.distinct_journeys,
                "partition_count": original_ver.partition_count,
                "table_row_counts": original_ver.table_row_counts,
                "december_availability": original_ver.december_availability,
                "file_hashes": f1_output_hashes,
            },
            "F2": {
                "fold_id": "F2",
                "model_role": f2_res.model_role,
                "is_final": False,
                "dataset_id": f2_res.dataset_id,
                "model_dir": f2_dir_rel,
                "manifest_path": f2_manifest_rel,
                "manifest_sha256": f2_res.model_identity,
                "approved_hash": f2_res.model_identity,
                "adapter_module": "models.experiments.h4_dec15_jan15_v1.B.adapter",
                "fit_start_inclusive_ist": f2_res.fit_start_inclusive_ist,
                "fit_end_exclusive_ist": f2_res.fit_end_exclusive_ist,
                "observed_min_prediction_timestamp_ist": f2_res.observed_min_prediction_timestamp_ist,
                "observed_max_prediction_timestamp_ist": f2_res.observed_max_prediction_timestamp_ist,
                "observed_min_destination_reported_at_ist": f2_res.observed_min_destination_reported_at_ist,
                "observed_max_destination_reported_at_ist": f2_res.observed_max_destination_reported_at_ist,
                "training_rows": f2_res.training_rows,
                "distinct_journeys": f2_res.distinct_journeys,
                "sample_id_sha256": f2_res.sample_id_sha256,
                "journey_id_sha256": f2_res.journey_id_sha256,
                "table_row_counts": f2_res.group_counts,
                "null_key_exclusions": f2_res.null_key_exclusions,
                "file_hashes": f2_output_hashes,
                "file_sizes_bytes": f2_res.file_sizes,
                "total_artifact_bytes": f2_res.total_artifact_bytes,
                "reused_existing": f2_res.reused_existing,
                "independent_audit": f2_res.independent_audit,
                "reload_parity": f2_res.reload_parity,
            },
        },
        "outputs": f2_output_hashes,
        "batch_inference_wrapper": {
            "module": "models.experiments.h4_dec15_jan15_v1.B.adapter",
            "factory": "load_candidate_predictor",
            "class": "H4CandidatePredictor",
            "method": "predict_batch",
            "explicit_arguments": {
                "variant": FROZEN_VARIANT,
                "min_support": FROZEN_MIN_SUPPORT,
                "k": FROZEN_K,
            },
            "example_import": BATCH_WRAPPER_IMPORT_EXAMPLE,
        },
        "schema": {
            "levels": list(LEVELS),
            "keys": {lvl: list(KEYS[lvl]) for lvl in LEVELS},
            "table_columns": _table_schemas_summary(),
        },
        "deviations_from_stock_trainer": list(DOCUMENTED_DEVIATIONS),
        "versions": dependency_versions(),
        "timings_seconds": {
            "f2_fit_seconds": round(f2_res.runtime_seconds, 4),
            "total_replay_stage_seconds": round(total_elapsed_s, 4),
        },
        "peak_rss_mb": round(f2_res.peak_rss_mb, 2) if f2_res.peak_rss_mb is not None else None,
        "original_artifacts_immutable": True,
        "reproduction_commands": [
            "py -3.14 -m models.experiments.h4_dec15_jan15_v1.B.pipeline fit-replay",
        ],
    }


def _build_final_ready_payload(
    *,
    run_id: str,
    cohorts_up: Any,
    replay_ready_path: Path,
    replay_ready_sha256: str,
    slot_status: Any,
    final_res: CandidateFitResult,
    repo_root: Path,
    total_elapsed_s: float,
) -> dict[str, Any]:
    final_dir_rel = relative_posix(final_res.output_dir, repo_root)
    final_manifest_rel = relative_posix(final_res.manifest_path, repo_root)
    final_output_hashes = {
        relative_posix(final_res.output_dir / fname, repo_root): digest
        for fname, digest in sorted(final_res.file_hashes.items())
    }

    final_entry = {
        "phase": "FINAL",
        "model_role": final_res.model_role,
        "is_final": True,
        "dataset_id": final_res.dataset_id,
        "model_dir": final_dir_rel,
        "manifest_path": final_manifest_rel,
        "manifest_sha256": final_res.model_identity,
        "approved_hash": final_res.model_identity,
        "fit_start_inclusive_ist": final_res.fit_start_inclusive_ist,
        "fit_end_exclusive_ist": final_res.fit_end_exclusive_ist,
        "observed_min_prediction_timestamp_ist": final_res.observed_min_prediction_timestamp_ist,
        "observed_max_prediction_timestamp_ist": final_res.observed_max_prediction_timestamp_ist,
        "observed_min_destination_reported_at_ist": final_res.observed_min_destination_reported_at_ist,
        "observed_max_destination_reported_at_ist": final_res.observed_max_destination_reported_at_ist,
        "training_rows": final_res.training_rows,
        "distinct_journeys": final_res.distinct_journeys,
        "sample_id_sha256": final_res.sample_id_sha256,
        "journey_id_sha256": final_res.journey_id_sha256,
        "table_row_counts": final_res.group_counts,
        "null_key_exclusions": final_res.null_key_exclusions,
        "file_hashes": final_output_hashes,
        "file_sizes_bytes": final_res.file_sizes,
        "total_artifact_bytes": final_res.total_artifact_bytes,
        "reused_existing": final_res.reused_existing,
        "independent_audit": final_res.independent_audit,
        "reload_parity": final_res.reload_parity,
    }

    return {
        "status": "PASS",
        "run_id": run_id,
        "role": ROLE,
        "stage": "FINAL",
        "experiment_id": EXPERIMENT_ID,
        "contract_version": ADAPTER_CONTRACT_VERSION,
        "historical_contract_version": HISTORICAL_CONTRACT_VERSION,
        "release": RELEASE_NAME,
        "generated_at_utc": utc_now_iso(),
        "frozen_config": {
            "config_id": FROZEN_CONFIG_ID,
            "variant": FROZEN_VARIANT,
            "min_support": FROZEN_MIN_SUPPORT,
            "k": FROZEN_K,
            "delay_edges": list(DELAY_EDGES),
            "duration_edges": list(DURATION_EDGES),
        },
        "upstream_hashes": {
            "cohorts_ready_path": relative_posix(cohorts_up.ready_path, repo_root),
            "cohorts_ready_sha256": cohorts_up.ready_sha256,
            "replay_ready_path": relative_posix(replay_ready_path, repo_root),
            "replay_ready_sha256": replay_ready_sha256,
            "c_heavy_slot_signal_path": (
                relative_posix(slot_status.source_path, repo_root)
                if slot_status.source_path is not None
                else None
            ),
            "c_heavy_slot_signal_sha256": slot_status.source_sha256,
            "original_h4_manifest_sha256": ORIGINAL_H4_MANIFEST_SHA256,
        },
        "FINAL": final_entry,
        "final_model": final_entry,
        "outputs": final_output_hashes,
        "safety_guarantees": {
            "final_scored_on_january": False,
            "final_residuals_generated_for_h6": False,
            "converted_to_deployed_sqlite": False,
            "pinned_hashes_altered": False,
            "promoted_to_production": False,
            "replay_artifacts_preserved_immutable": True,
            "original_artifacts_immutable": True,
        },
        "schema": {
            "levels": list(LEVELS),
            "keys": {lvl: list(KEYS[lvl]) for lvl in LEVELS},
            "table_columns": _table_schemas_summary(),
        },
        "deviations_from_stock_trainer": list(DOCUMENTED_DEVIATIONS),
        "versions": dependency_versions(),
        "timings_seconds": {
            "final_fit_seconds": round(final_res.runtime_seconds, 4),
            "total_final_stage_seconds": round(total_elapsed_s, 4),
        },
        "peak_rss_mb": round(final_res.peak_rss_mb, 2) if final_res.peak_rss_mb is not None else None,
        "reproduction_commands": [
            "py -3.14 -m models.experiments.h4_dec15_jan15_v1.B.pipeline fit-final",
        ],
    }


def run_verify_original(
    *,
    local_dir: Path = DEFAULT_LOCAL_DIR,
    original_h4_dir: Path = DEFAULT_ORIGINAL_H4_DIR,
    v22_release_root: Path = DEFAULT_V22_RELEASE_ROOT,
    repo_root: Path = REPO_ROOT,
    memory_limit: str = DEFAULT_MEMORY_LIMIT,
    threads: int = DEFAULT_THREADS,
) -> dict[str, Any]:
    """Verify original H4 v1 and December availability, saving a local provenance report."""
    started = time.perf_counter()
    ver = verify_original_h4_and_december_provenance(
        original_h4_dir=original_h4_dir,
        v22_release_root=v22_release_root,
        repo_root=repo_root,
        memory_limit=memory_limit,
        threads=threads,
        check_december_source=True,
    )
    elapsed = time.perf_counter() - started
    report = {
        "status": "PASS",
        "generated_at_utc": utc_now_iso(),
        "model_dir": relative_posix(ver.model_dir, repo_root),
        "manifest_sha256": ver.manifest_sha256,
        "file_hashes": ver.file_hashes,
        "table_row_counts": ver.table_row_counts,
        "training_rows": ver.training_rows,
        "distinct_journeys": ver.distinct_journeys,
        "partition_count": ver.partition_count,
        "config_verified": ver.config_verified,
        "december_availability": ver.december_availability,
        "original_h6_hashes": ver.original_h6_hashes,
        "runtime_seconds": round(elapsed, 4),
    }
    report_path = Path(local_dir) / "original_h4_verification.json"
    atomic_write_bytes(report_path, canonical_json_bytes(report))
    return report


def run_fit_replay(
    *,
    cohorts_ready_path: Path = DEFAULT_COHORTS_READY_PATH,
    local_dir: Path = DEFAULT_LOCAL_DIR,
    original_h4_dir: Path = DEFAULT_ORIGINAL_H4_DIR,
    v22_release_root: Path = DEFAULT_V22_RELEASE_ROOT,
    repo_root: Path = REPO_ROOT,
    memory_limit: str = DEFAULT_MEMORY_LIMIT,
    threads: int = DEFAULT_THREADS,
    check_december_source: bool = True,
) -> dict[str, Any]:
    """Execute REPLAY stage: verify original H4 + Stage A, fit F2train, publish REPLAY.ready.json."""
    started = time.perf_counter()
    local_dir = assert_path_permitted(Path(local_dir)).resolve()
    replay_ready_path = local_dir / "REPLAY.ready.json"

    original_ver = verify_original_h4_and_december_provenance(
        original_h4_dir=original_h4_dir,
        v22_release_root=v22_release_root,
        repo_root=repo_root,
        memory_limit=memory_limit,
        threads=threads,
        check_december_source=check_december_source,
    )
    cohorts_up = verify_cohorts_ready(cohorts_ready_path, repo_root=repo_root)

    f2_spec = cohorts_up.phases["F2train"]
    f2_output_dir = local_dir / "F2train"

    f2_res = fit_h4_candidate(
        phase="F2train",
        cohort_spec=f2_spec,
        output_dir=f2_output_dir,
        v22_release_root=v22_release_root,
        upstream_hashes={
            "cohorts_ready_sha256": cohorts_up.ready_sha256,
            "original_h4_manifest_sha256": original_ver.manifest_sha256,
        },
        memory_limit=memory_limit,
        threads=threads,
        role_local_root=local_dir,
    )

    if f2_res.model_identity == ORIGINAL_H4_MANIFEST_SHA256:
        raise RoleBError("F2train model_identity cannot equal original December H4 manifest SHA-256.")

    # Verify original H4/H6 artifacts remain completely untouched.
    immut = verify_original_artifacts_immutable(
        repo_root=repo_root, original_h4_dir=original_h4_dir
    )
    if not immut["all_match"]:
        raise RoleBError(f"Original artifacts mutated during fit-replay: {immut}")

    total_elapsed = time.perf_counter() - started
    run_id = f"B-REPLAY-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    payload = _build_replay_ready_payload(
        run_id=run_id,
        original_ver=original_ver,
        cohorts_up=cohorts_up,
        f2_res=f2_res,
        repo_root=repo_root,
        total_elapsed_s=total_elapsed,
    )

    # Do not silently overwrite a different existing REPLAY.ready.json.
    if replay_ready_path.is_file():
        existing = json.loads(replay_ready_path.read_text(encoding="utf-8"))
        existing_f2_sha = existing.get("approved_hashes", {}).get("F2")
        if existing_f2_sha and existing_f2_sha != f2_res.model_identity:
            raise FileExistsError(
                f"Refusing to overwrite existing REPLAY.ready.json with different F2 identity "
                f"({existing_f2_sha} != {f2_res.model_identity})."
            )

    atomic_write_bytes(replay_ready_path, canonical_json_bytes(payload))
    return payload


def run_fit_final(
    *,
    cohorts_ready_path: Path = DEFAULT_COHORTS_READY_PATH,
    residuals_ready_path: Path = DEFAULT_RESIDUALS_READY_PATH,
    c_slot_release_path: Path = DEFAULT_C_SLOT_RELEASE_PATH,
    local_dir: Path = DEFAULT_LOCAL_DIR,
    original_h4_dir: Path = DEFAULT_ORIGINAL_H4_DIR,
    v22_release_root: Path = DEFAULT_V22_RELEASE_ROOT,
    repo_root: Path = REPO_ROOT,
    memory_limit: str = DEFAULT_MEMORY_LIMIT,
    threads: int = DEFAULT_THREADS,
) -> dict[str, Any]:
    """Execute FINAL stage after REPLAY PASS and C slot release / RESIDUALS PASS."""
    started = time.perf_counter()
    local_dir = assert_path_permitted(Path(local_dir)).resolve()
    replay_ready_path = local_dir / "REPLAY.ready.json"
    final_ready_path = local_dir / "FINAL.ready.json"

    if not replay_ready_path.is_file():
        raise RoleBError(
            f"Cannot fit FINAL before REPLAY.ready.json is published at {replay_ready_path}."
        )
    replay_sha_before = sha256_file(replay_ready_path).lower()
    replay_payload = json.loads(replay_ready_path.read_text(encoding="utf-8"))
    if str(replay_payload.get("status", "")).upper() != "PASS":
        raise RoleBError("REPLAY.ready.json does not have status=PASS.")

    # Enforce heavy-job ordering: B fits FINAL only after C signals RESIDUALS PASS or releases slot.
    slot_status = check_c_heavy_slot_released(
        residuals_ready_path=residuals_ready_path,
        slot_release_path=c_slot_release_path,
        repo_root=repo_root,
    )
    if not slot_status.allowed:
        raise RoleBError(slot_status.reason)

    cohorts_up = verify_cohorts_ready(cohorts_ready_path, repo_root=repo_root)
    # Ensure COHORTS.ready.json matches what REPLAY used.
    replay_cohorts_sha = replay_payload.get("upstream_hashes", {}).get("cohorts_ready_sha256")
    if replay_cohorts_sha and replay_cohorts_sha.lower() != cohorts_up.ready_sha256:
        raise RoleBError(
            f"COHORTS.ready.json changed since REPLAY: replay={replay_cohorts_sha}, "
            f"current={cohorts_up.ready_sha256}."
        )

    final_spec = cohorts_up.phases["FINAL"]
    final_output_dir = local_dir / "FINAL"
    f2_identity = replay_payload.get("approved_hashes", {}).get("F2")

    final_res = fit_h4_candidate(
        phase="FINAL",
        cohort_spec=final_spec,
        output_dir=final_output_dir,
        v22_release_root=v22_release_root,
        upstream_hashes={
            "cohorts_ready_sha256": cohorts_up.ready_sha256,
            "replay_ready_sha256": replay_sha_before,
            "original_h4_manifest_sha256": ORIGINAL_H4_MANIFEST_SHA256,
            **(
                {"c_heavy_slot_signal_sha256": slot_status.source_sha256}
                if slot_status.source_sha256
                else {}
            ),
        },
        memory_limit=memory_limit,
        threads=threads,
        role_local_root=local_dir,
    )

    if final_res.model_identity == ORIGINAL_H4_MANIFEST_SHA256:
        raise RoleBError("FINAL model_identity collided with original December H4 manifest SHA-256.")
    if f2_identity and final_res.model_identity == f2_identity:
        raise RoleBError("FINAL model_identity collided with F2 replay model_identity.")

    # Verify REPLAY.ready.json and original artifacts remained immutable.
    replay_sha_after = sha256_file(replay_ready_path).lower()
    if replay_sha_after != replay_sha_before:
        raise RoleBError("REPLAY.ready.json mutated during fit-final.")

    immut = verify_original_artifacts_immutable(
        repo_root=repo_root, original_h4_dir=original_h4_dir
    )
    if not immut["all_match"]:
        raise RoleBError(f"Original artifacts mutated during fit-final: {immut}")

    total_elapsed = time.perf_counter() - started
    run_id = f"B-FINAL-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    payload = _build_final_ready_payload(
        run_id=run_id,
        cohorts_up=cohorts_up,
        replay_ready_path=replay_ready_path,
        replay_ready_sha256=replay_sha_before,
        slot_status=slot_status,
        final_res=final_res,
        repo_root=repo_root,
        total_elapsed_s=total_elapsed,
    )

    if final_ready_path.is_file():
        existing = json.loads(final_ready_path.read_text(encoding="utf-8"))
        existing_sha = existing.get("final_model", {}).get("manifest_sha256")
        if existing_sha and existing_sha != final_res.model_identity:
            raise FileExistsError(
                f"Refusing to overwrite existing FINAL.ready.json with different FINAL identity "
                f"({existing_sha} != {final_res.model_identity})."
            )

    atomic_write_bytes(final_ready_path, canonical_json_bytes(payload))
    return payload


def build_review_zip(
    *,
    role_dir: Path = ROLE_DIR,
    dest_zip: Path | None = None,
) -> Path:
    """Build compact review ZIP of Stage B code, reports, provenance, and tests only.

    Excludes raw data, model binaries (*.parquet), prediction/residual rows, caches, and credentials.
    """
    role_dir = assert_path_permitted(Path(role_dir)).resolve()
    local_dir = role_dir / "local"
    out_zip = Path(dest_zip) if dest_zip is not None else (local_dir / "agent_b_review_bundle.zip")
    out_zip.parent.mkdir(parents=True, exist_ok=True)

    excluded_suffixes = {".parquet", ".db", ".sqlite", ".pyc", ".pyo", ".zip", ".tmp", ".env"}
    excluded_dirs = {"__pycache__", ".pytest_cache"}

    files_to_pack: list[Path] = []
    # Top-level code, README, .gitignore, tests
    for p in sorted(role_dir.iterdir()):
        if p.name in excluded_dirs or p.name == "local":
            continue
        if p.is_file() and p.suffix.lower() not in excluded_suffixes:
            files_to_pack.append(p)
        elif p.is_dir() and p.name == "tests":
            for tp in sorted(p.rglob("*")):
                if any(part in excluded_dirs for part in tp.parts):
                    continue
                if tp.is_file() and tp.suffix.lower() not in excluded_suffixes:
                    files_to_pack.append(tp)

    # Compact provenance JSON / MD reports under local/ (never *.parquet or staging dirs)
    if local_dir.is_dir():
        for lp in sorted(local_dir.rglob("*")):
            if any(part.startswith(".staging_") or part in excluded_dirs for part in lp.parts):
                continue
            if lp.is_file() and lp.suffix.lower() in (".json", ".md", ".txt"):
                files_to_pack.append(lp)

    tmp_zip = out_zip.parent / f".{out_zip.name}.staging.tmp"
    try:
        with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for fpath in files_to_pack:
                arcname = fpath.relative_to(role_dir).as_posix()
                zf.write(fpath, arcname=arcname)
        tmp_zip.replace(out_zip)
    except BaseException:
        if tmp_zip.exists():
            tmp_zip.unlink(missing_ok=True)
        raise

    return out_zip


def check_status(
    *,
    cohorts_ready_path: Path = DEFAULT_COHORTS_READY_PATH,
    residuals_ready_path: Path = DEFAULT_RESIDUALS_READY_PATH,
    c_slot_release_path: Path = DEFAULT_C_SLOT_RELEASE_PATH,
    local_dir: Path = DEFAULT_LOCAL_DIR,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Inspect upstream readiness markers and Stage B publication status."""
    cohorts_ok = False
    cohorts_msg = ""
    try:
        up = verify_cohorts_ready(cohorts_ready_path, repo_root=repo_root)
        cohorts_ok = True
        cohorts_msg = f"PASS (sha256={up.ready_sha256})"
    except Exception as exc:
        cohorts_msg = f"NOT READY: {exc}"

    slot = check_c_heavy_slot_released(
        residuals_ready_path=residuals_ready_path,
        slot_release_path=c_slot_release_path,
        repo_root=repo_root,
    )
    replay_ready = Path(local_dir) / "REPLAY.ready.json"
    final_ready = Path(local_dir) / "FINAL.ready.json"
    return {
        "cohorts_ready": cohorts_ok,
        "cohorts_detail": cohorts_msg,
        "c_heavy_slot_released": slot.allowed,
        "c_heavy_slot_detail": slot.reason,
        "replay_ready_exists": replay_ready.is_file(),
        "final_ready_exists": final_ready.is_file(),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m models.experiments.h4_dec15_jan15_v1.B.pipeline",
        description="Role B: H4 replay (F2) and final (FINAL) retraining pipeline.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_stat = sub.add_parser("status", help="Check upstream readiness and Role B status.")
    p_stat.add_argument("--cohorts-ready", type=Path, default=DEFAULT_COHORTS_READY_PATH)
    p_stat.add_argument("--residuals-ready", type=Path, default=DEFAULT_RESIDUALS_READY_PATH)
    p_stat.add_argument("--c-slot-release", type=Path, default=DEFAULT_C_SLOT_RELEASE_PATH)
    p_stat.add_argument("--local-dir", type=Path, default=DEFAULT_LOCAL_DIR)

    p_ver = sub.add_parser("verify-original", help="Verify original H4 v1 and December pre-Jan1 provenance.")
    p_ver.add_argument("--local-dir", type=Path, default=DEFAULT_LOCAL_DIR)
    p_ver.add_argument("--memory-limit", type=str, default=DEFAULT_MEMORY_LIMIT)
    p_ver.add_argument("--threads", type=int, default=DEFAULT_THREADS)

    p_rep = sub.add_parser("fit-replay", help="Fit F2train and publish REPLAY.ready.json.")
    p_rep.add_argument("--cohorts-ready", type=Path, default=DEFAULT_COHORTS_READY_PATH)
    p_rep.add_argument("--local-dir", type=Path, default=DEFAULT_LOCAL_DIR)
    p_rep.add_argument("--v22-release-root", type=Path, default=DEFAULT_V22_RELEASE_ROOT)
    p_rep.add_argument("--memory-limit", type=str, default=DEFAULT_MEMORY_LIMIT)
    p_rep.add_argument("--threads", type=int, default=DEFAULT_THREADS)

    p_fin = sub.add_parser("fit-final", help="Fit FINAL after C releases slot and publish FINAL.ready.json.")
    p_fin.add_argument("--cohorts-ready", type=Path, default=DEFAULT_COHORTS_READY_PATH)
    p_fin.add_argument("--residuals-ready", type=Path, default=DEFAULT_RESIDUALS_READY_PATH)
    p_fin.add_argument("--c-slot-release", type=Path, default=DEFAULT_C_SLOT_RELEASE_PATH)
    p_fin.add_argument("--local-dir", type=Path, default=DEFAULT_LOCAL_DIR)
    p_fin.add_argument("--v22-release-root", type=Path, default=DEFAULT_V22_RELEASE_ROOT)
    p_fin.add_argument("--memory-limit", type=str, default=DEFAULT_MEMORY_LIMIT)
    p_fin.add_argument("--threads", type=int, default=DEFAULT_THREADS)

    p_zip = sub.add_parser("review-zip", help="Build compact Role B review bundle ZIP.")
    p_zip.add_argument("--dest", type=Path, default=None)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.command == "status":
        res = check_status(
            cohorts_ready_path=args.cohorts_ready,
            residuals_ready_path=args.residuals_ready,
            c_slot_release_path=args.c_slot_release,
            local_dir=args.local_dir,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "verify-original":
        res = run_verify_original(
            local_dir=args.local_dir,
            memory_limit=args.memory_limit,
            threads=args.threads,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "fit-replay":
        res = run_fit_replay(
            cohorts_ready_path=args.cohorts_ready,
            local_dir=args.local_dir,
            v22_release_root=args.v22_release_root,
            memory_limit=args.memory_limit,
            threads=args.threads,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "fit-final":
        res = run_fit_final(
            cohorts_ready_path=args.cohorts_ready,
            residuals_ready_path=args.residuals_ready,
            c_slot_release_path=args.c_slot_release,
            local_dir=args.local_dir,
            v22_release_root=args.v22_release_root,
            memory_limit=args.memory_limit,
            threads=args.threads,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "review-zip":
        out = build_review_zip(dest_zip=args.dest)
        print(f"Wrote review bundle: {out} ({out.stat().st_size:,} bytes, sha256={sha256_file(out)})")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
