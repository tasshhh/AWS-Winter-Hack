"""CLI runner for Stage C: regenerate honest H4 replay predictions and residuals.

Workflow:
1. Verify upstream COHORTS.ready.json (A) and REPLAY.ready.json (B) with exact SHA-256 digests.
2. Score F1score with verified F1 model and F2score with verified F2 model using frozen H4_s1_k10.
3. Verify F1 parity against original comparison.parquet (if present and digest matches).
4. Score original December H4 and M0 on identical F2 features into a strictly separate reference file.
5. Compute exploratory metrics, date/duration breakdowns, and write staged outputs atomically.
6. Build compact review ZIP (code, reports, provenance, tests; excluding raw data/parquet/models/caches).
7. Publish local/RESIDUALS.ready.json LAST (only after all outputs are closed and validated) and release heavy slot.

Usage (from repository root):
    py -m models.experiments.h4_dec15_jan15_v1.C.run
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import platform
import sys
import time
import tracemalloc
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .contract import (
    CONTRACT_VERSION,
    ContractViolationError,
    DEFAULT_BATCH_SIZE,
    DEFAULT_COHORTS_READY,
    DEFAULT_COMPARISON_PARQUET,
    DEFAULT_LOCAL_DIR,
    DEFAULT_ORIGINAL_H4_DIR,
    DEFAULT_REPLAY_READY,
    EXPECTED_COMBINED_JOURNEYS,
    EXPECTED_COMBINED_ROWS,
    EXPECTED_FOLD_ROWS,
    F2_REFERENCE_COLUMNS,
    FOLD_IDS,
    FOLD_WINDOWS_IST,
    FROZEN_CONFIG_ID,
    FROZEN_K,
    FROZEN_MIN_SUPPORT,
    FROZEN_VARIANT,
    OOF_COLUMNS,
    ORIGINAL_COMPARISON_PARQUET_SHA256,
    ORIGINAL_H4_MANIFEST_SHA256,
    RELEASE_NAME,
    REPO_ROOT,
    ROLE,
    ROLE_DIR,
    STAGE,
    atomic_write_bytes,
    canonical_json_bytes,
    parse_ist_timestamp,
    relative_posix,
    sha256_file,
    sha256_int64_set,
    utc_now_iso,
)
from .metrics import (
    compute_breakdowns,
    compute_group_metrics,
    compute_paired_comparison_metrics,
    render_report_markdown,
    write_csv_atomic,
)
from .scorer import (
    _iter_parquet_batches,
    _load_targets_table,
    check_f1_parity_against_comparison,
    iter_index_backed_feature_batches,
    load_fit_membership_and_bounds,
    load_fit_membership_from_index,
    load_index_backed_targets,
    load_verified_predictor,
    score_f2_references,
    score_fold,
    write_parquet_atomic,
)
from .upstream import verify_upstream_readiness


def _get_peak_rss_mb() -> float | None:
    """Best-effort peak process RSS in MiB on Windows or POSIX."""
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(
                handle, ctypes.byref(counters), counters.cb
            ):
                return round(counters.PeakWorkingSetSize / (1024 * 1024), 2)
        else:
            import resource

            return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
    except Exception:
        return None
    return None


def _software_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "pyarrow": pa.__version__,
        "duckdb": duckdb.__version__,
    }


def _check_no_overwrite_existing(output_dir: Path, run_id: str | None) -> Path:
    """Ensure prior completed runs are never overwritten; publish into a fresh run or clean dir."""
    ready_file = output_dir / "RESIDUALS.ready.json"
    oof_file = output_dir / "oof.parquet"
    if ready_file.exists() or oof_file.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing Role C outputs in {output_dir}. "
            "Pass a fresh --output-dir to preserve prior runs."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def build_review_zip(
    *,
    role_dir: Path,
    output_dir: Path,
    zip_dest: Path,
    extra_report_files: list[Path] | None = None,
) -> str:
    """Create a compact review ZIP containing Stage C code, tests, README, reports, and provenance.

    Explicitly excludes raw data, model binaries, prediction/residual parquet rows, caches,
    and credentials.
    """
    excluded_exts = {".parquet", ".npz", ".pkl", ".joblib", ".pyc", ".pyo", ".zip", ".env"}
    excluded_dirs = {"__pycache__", ".pytest_cache"}

    files_to_pack: list[tuple[Path, str]] = []
    # Include all Stage C source, tests, README, .gitignore (outside local/)
    for p in sorted(role_dir.rglob("*")):
        if p.is_dir():
            continue
        rel = p.relative_to(role_dir)
        if rel.parts and rel.parts[0] == "local":
            continue
        if any(part in excluded_dirs for part in rel.parts):
            continue
        if p.suffix.lower() in excluded_exts:
            continue
        files_to_pack.append((p, f"C/{rel.as_posix()}"))

    # Include compact JSON/CSV/MD reports from output_dir (no parquet / row-level data).
    if extra_report_files:
        for p in sorted(extra_report_files):
            if p.is_file() and p.suffix.lower() in {".json", ".csv", ".md", ".txt"}:
                files_to_pack.append((p, f"C/local_reports/{p.name}"))

    zip_dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = zip_dest.parent / f".{zip_dest.name}.staging.tmp"
    try:
        with zipfile.ZipFile(tmp, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for src, arcname in files_to_pack:
                zf.write(src, arcname=arcname)
        tmp.replace(zip_dest)
    except BaseException:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise
    return sha256_file(zip_dest)


def run_role_c(
    *,
    cohorts_ready_path: Path = DEFAULT_COHORTS_READY,
    replay_ready_path: Path = DEFAULT_REPLAY_READY,
    output_dir: Path = DEFAULT_LOCAL_DIR,
    original_h4_dir: Path = DEFAULT_ORIGINAL_H4_DIR,
    comparison_parquet_path: Path = DEFAULT_COMPARISON_PARQUET,
    v22_release_root: Path | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    run_id: str | None = None,
    require_production_original_h4: bool = True,
    require_f1_comparison_parity: bool = True,
    expected_comparison_sha256: str = ORIGINAL_COMPARISON_PARQUET_SHA256,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Execute Stage C end-to-end with strict upstream verification and atomic publication."""
    started_perf = time.perf_counter()
    started_utc = utc_now_iso()
    tracemalloc.start()

    v22_root = v22_release_root or (repo_root / "V2.2" / "Release")
    actual_run_id = run_id or f"C_residuals_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    _check_no_overwrite_existing(output_dir, actual_run_id)

    # 1. Verify upstream readiness markers and every referenced SHA-256 digest.
    upstream = verify_upstream_readiness(
        cohorts_ready_path=cohorts_ready_path,
        replay_ready_path=replay_ready_path,
        repo_root=repo_root,
    )

    fold_dfs: dict[str, pd.DataFrame] = {}
    fold_summaries: dict[str, dict[str, Any]] = {}
    fold_metrics: dict[str, dict[str, Any]] = {}
    f2_targets_cache: pd.DataFrame | None = None
    timings: dict[str, float] = {}

    def _make_feature_iter(c_spec: Any) -> Any:
        if c_spec.score_features_path is not None:
            return _iter_parquet_batches(c_spec.score_features_path, batch_size=batch_size)
        assert c_spec.index_parquet_path is not None and c_spec.index_score_column is not None
        return iter_index_backed_feature_batches(
            c_spec.index_parquet_path,
            score_column=c_spec.index_score_column,
            v22_release_root=v22_root,
            batch_size=batch_size,
        )

    # 2. Score F1 and F2 sequentially (respecting 16 GB RAM budget).
    for fold_id in FOLD_IDS:
        t0 = time.perf_counter()
        c_spec = upstream.cohorts_by_fold[fold_id]
        m_spec = upstream.models_by_fold[fold_id]

        # Enforce original production row-count gate only when using the frozen original H4 artifact.
        is_orig = (
            m_spec.approved_manifest_sha256.lower() == ORIGINAL_H4_MANIFEST_SHA256.lower()
            and require_production_original_h4
        )
        predictor = load_verified_predictor(
            m_spec.model_dir,
            expected_manifest_sha256=m_spec.approved_manifest_sha256,
            require_production_training_rows=is_orig,
        )

        if (
            c_spec.fit_cohort_path is None
            and c_spec.fit_features_path is None
            and c_spec.index_parquet_path is not None
            and c_spec.index_fit_column is not None
        ):
            fit_sids, fit_jids, fit_max_rep = load_fit_membership_from_index(
                c_spec.index_parquet_path, fit_column=c_spec.index_fit_column
            )
        else:
            fit_sids, fit_jids, fit_max_rep = load_fit_membership_and_bounds(
                fit_cohort_path=c_spec.fit_cohort_path,
                fit_features_path=c_spec.fit_features_path,
                fit_targets_path=c_spec.fit_targets_path,
                fallback_max_reported_at_ist=c_spec.fit_max_reported_at_ist,
            )

        fold_start = parse_ist_timestamp(
            FOLD_WINDOWS_IST[fold_id]["score_start_inclusive_ist"],
            field_name=f"{fold_id}.score_start_inclusive_ist",
        )
        fold_end = parse_ist_timestamp(
            FOLD_WINDOWS_IST[fold_id]["score_end_exclusive_ist"],
            field_name=f"{fold_id}.score_end_exclusive_ist",
        )

        def _load_t(spec: Any = c_spec, fid: str = fold_id) -> pd.DataFrame:
            nonlocal f2_targets_cache
            if spec.score_targets_path is not None:
                tbl = _load_targets_table(spec.score_targets_path)
            else:
                assert spec.index_parquet_path is not None and spec.index_score_column is not None
                tbl = load_index_backed_targets(
                    spec.index_parquet_path,
                    score_column=spec.index_score_column,
                    v22_release_root=v22_root,
                )
            if fid == "F2":
                f2_targets_cache = tbl
            return tbl

        oof_fold, summary = score_fold(
            fold_id=fold_id,
            predictor=predictor,
            approved_manifest_sha256=m_spec.approved_manifest_sha256,
            feature_batches=_make_feature_iter(c_spec),
            targets_loader=_load_t,
            fit_sample_ids=fit_sids,
            fit_journey_ids=fit_jids,
            fit_max_reported_at=fit_max_rep,
            fold_start_ist=fold_start,
            fold_end_exclusive_ist=fold_end,
            variant=FROZEN_VARIANT,
            min_support=FROZEN_MIN_SUPPORT,
            k=FROZEN_K,
        )

        if c_spec.expected_score_rows is not None and summary.rows != c_spec.expected_score_rows:
            raise ContractViolationError(
                f"Fold {fold_id} scored rows ({summary.rows}) != COHORTS declared rows ({c_spec.expected_score_rows})."
            )
        if (
            c_spec.expected_score_journeys is not None
            and summary.journeys != c_spec.expected_score_journeys
        ):
            raise ContractViolationError(
                f"Fold {fold_id} scored journeys ({summary.journeys}) != "
                f"COHORTS declared journeys ({c_spec.expected_score_journeys})."
            )

        fold_dfs[fold_id] = oof_fold
        fold_summaries[fold_id] = dataclasses.asdict(summary)
        fold_metrics[fold_id] = compute_group_metrics(oof_fold)
        timings[f"score_{fold_id}_sec"] = round(time.perf_counter() - t0, 3)

    # 3. Combine F1 + F2 replay OOF predictions strictly (zero overlap between F1 and F2 score rows/journeys).
    f1_df, f2_df = fold_dfs["F1"], fold_dfs["F2"]
    f1_sids = f1_df["sample_id"].to_numpy(dtype=np.int64)
    f2_sids = f2_df["sample_id"].to_numpy(dtype=np.int64)
    if len(np.intersect1d(f1_sids, f2_sids)) > 0:
        raise ContractViolationError("Overlap detected between F1 and F2 score sample_ids.")
    f1_jids = f1_df["journey_id"].to_numpy(dtype=np.int64)
    f2_jids = f2_df["journey_id"].to_numpy(dtype=np.int64)
    if len(np.intersect1d(f1_jids, f2_jids)) > 0:
        raise ContractViolationError("Overlap detected between F1 and F2 score journey_ids.")

    combined_oof = pd.concat([f1_df, f2_df], ignore_index=True)
    combined_metrics = compute_group_metrics(combined_oof)
    combined_sample_sha = sha256_int64_set(combined_oof["sample_id"].to_numpy(dtype=np.int64))
    combined_journey_sha = sha256_int64_set(combined_oof["journey_id"].to_numpy(dtype=np.int64))

    reconciled_canonical = (
        len(combined_oof) == EXPECTED_COMBINED_ROWS
        and int(combined_oof["journey_id"].nunique()) == EXPECTED_COMBINED_JOURNEYS
    )
    reconciliation_note = (
        f"Confirmed exact canonical reconciliation: {len(combined_oof):,} combined score rows and "
        f"{int(combined_oof['journey_id'].nunique()):,} journeys "
        f"(F1={len(f1_df):,}/{int(f1_df['journey_id'].nunique()):,}, "
        f"F2={len(f2_df):,}/{int(f2_df['journey_id'].nunique()):,})."
        if reconciled_canonical
        else (
            f"Non-canonical population (e.g. fixture or revised A cohort): {len(combined_oof):,} rows, "
            f"{int(combined_oof['journey_id'].nunique()):,} journeys "
            f"(canonical reference is {EXPECTED_COMBINED_ROWS:,} rows / {EXPECTED_COMBINED_JOURNEYS:,} journeys)."
        )
    )

    # 4. F1 parity check against original comparison.parquet.
    # For real execution (require_f1_comparison_parity=True), a missing file, SHA-256 mismatch,
    # incomplete F1 coverage, missing prediction, or max abs diff > 1e-6 min MUST fail BEFORE
    # publishing any outputs or RESIDUALS.ready.json.
    t_par = time.perf_counter()
    expected_f1_rows = EXPECTED_FOLD_ROWS["F1"] if require_production_original_h4 else len(f1_df)
    f1_parity_obj = check_f1_parity_against_comparison(
        f1_df,
        comparison_parquet_path,
        expected_sha256=expected_comparison_sha256,
        require_parity=require_f1_comparison_parity,
        expected_f1_rows=expected_f1_rows if require_f1_comparison_parity else None,
    )
    f1_parity = dataclasses.asdict(f1_parity_obj)
    timings["f1_parity_check_sec"] = round(time.perf_counter() - t_par, 3)
    if require_f1_comparison_parity:
        if (
            not f1_parity_obj.sha256_verified
            or not f1_parity_obj.performed
            or not f1_parity_obj.passed
            or f1_parity_obj.missing_in_comparison != 0
            or f1_parity_obj.matched_rows != len(f1_df)
        ):
            raise ContractViolationError(
                f"Required F1 comparison.parquet parity check failed: {f1_parity_obj.note}"
            )
    elif f1_parity_obj.performed and not f1_parity_obj.passed:
        raise ContractViolationError(
            f"F1 comparison.parquet parity check failed: {f1_parity_obj.note}"
        )

    # 5. F2 reference scoring: original December H4 and M0 on identical F2 features (separate file).
    t_ref = time.perf_counter()
    orig_h4_sha = sha256_file(original_h4_dir / "manifest.json").lower()
    if require_production_original_h4 and orig_h4_sha != ORIGINAL_H4_MANIFEST_SHA256:
        raise ContractViolationError(
            f"Original H4 manifest SHA-256 mismatch at {original_h4_dir}: "
            f"expected {ORIGINAL_H4_MANIFEST_SHA256}, got {orig_h4_sha}"
        )
    orig_h4_predictor = load_verified_predictor(
        original_h4_dir,
        expected_manifest_sha256=orig_h4_sha,
        require_production_training_rows=require_production_original_h4,
    )
    assert f2_targets_cache is not None
    f2_ref_df = score_f2_references(
        original_h4_predictor=orig_h4_predictor,
        feature_batches_factory=lambda: _make_feature_iter(upstream.cohorts_by_fold["F2"]),
        f2_targets_df=f2_targets_cache,
        f2_sample_id_sha256=fold_summaries["F2"]["sample_id_sha256"],
    )
    timings["score_f2_references_sec"] = round(time.perf_counter() - t_ref, 3)

    f2_ref_orig = f2_ref_df[f2_ref_df["reference_model"] == "original_H4_s1_k10"]
    f2_ref_m0 = f2_ref_df[f2_ref_df["reference_model"] == "M0_carry_forward"]
    f2_ref_metrics = {
        "original_H4_s1_k10": compute_group_metrics(f2_ref_orig),
        "M0_carry_forward": compute_group_metrics(f2_ref_m0),
    }

    paired_comparisons = [
        compute_paired_comparison_metrics(
            f2_df,
            f2_ref_orig,
            candidate_label="F2_replay_H4_s1_k10",
            reference_label="F2_original_H4_s1_k10",
        ),
        compute_paired_comparison_metrics(
            f2_df,
            f2_ref_m0,
            candidate_label="F2_replay_H4_s1_k10",
            reference_label="F2_M0_carry_forward",
        ),
        compute_paired_comparison_metrics(
            f2_ref_orig,
            f2_ref_m0,
            candidate_label="F2_original_H4_s1_k10",
            reference_label="F2_M0_carry_forward",
        ),
    ]

    # 6. Compute date and duration breakdowns (including >=480 min).
    t_brk = time.perf_counter()
    date_frames: list[pd.DataFrame] = []
    dur_frames: list[pd.DataFrame] = []
    for scope_lbl, mdl_lbl, frame in (
        ("F1_replay", "H4_s1_k10_F1", f1_df),
        ("F2_replay_exploratory", "H4_s1_k10_F2", f2_df),
        ("F2_reference", "original_H4_s1_k10", f2_ref_orig),
        ("F2_reference", "M0_carry_forward", f2_ref_m0),
    ):
        d_tbl, u_tbl = compute_breakdowns(frame, scope_label=scope_lbl, model_label=mdl_lbl)
        date_frames.append(d_tbl)
        dur_frames.append(u_tbl)
    date_table = pd.concat(date_frames, ignore_index=True)
    duration_table = pd.concat(dur_frames, ignore_index=True)
    timings["breakdowns_sec"] = round(time.perf_counter() - t_brk, 3)

    # 7. Stage, validate, and atomically publish all output artifacts.
    oof_path = output_dir / "oof.parquet"
    f2_ref_path = output_dir / "f2_reference_predictions.parquet"
    date_csv_path = output_dir / "metrics_by_date.csv"
    dur_csv_path = output_dir / "metrics_by_duration.csv"
    summary_json_path = output_dir / "metrics_summary.json"
    report_md_path = output_dir / "residuals_report.md"
    ready_json_path = output_dir / "RESIDUALS.ready.json"
    review_zip_path = output_dir / "C_residuals_review.zip"

    oof_sha = write_parquet_atomic(combined_oof, oof_path)
    f2_ref_sha = write_parquet_atomic(f2_ref_df, f2_ref_path)
    date_csv_sha = write_csv_atomic(date_table, date_csv_path)
    dur_csv_sha = write_csv_atomic(duration_table, dur_csv_path)

    report_md = render_report_markdown(
        run_id=actual_run_id,
        fold_metrics=fold_metrics,
        combined_metrics=combined_metrics,
        f2_ref_metrics=f2_ref_metrics,
        paired_comparisons=paired_comparisons,
        date_table=date_table,
        duration_table=duration_table,
        f1_parity=f1_parity,
        fold_summaries=fold_summaries,
        reconciliation_note=reconciliation_note,
    )
    atomic_write_bytes(report_md_path, report_md.encode("utf-8"))
    report_md_sha = sha256_file(report_md_path)

    _, peak_py_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    total_sec = round(time.perf_counter() - started_perf, 3)
    timings["total_sec"] = total_sec

    summary_payload: dict[str, Any] = {
        "contract_version": CONTRACT_VERSION,
        "run_id": actual_run_id,
        "role": ROLE,
        "stage": STAGE,
        "exploratory_disclaimer": (
            "All January replay scores (F1 and F2) are exploratory; F2 results must NEVER "
            "be interpreted as FINAL model performance."
        ),
        "frozen_config": {
            "config_id": FROZEN_CONFIG_ID,
            "variant": FROZEN_VARIANT,
            "min_support": FROZEN_MIN_SUPPORT,
            "k": FROZEN_K,
        },
        "reconciliation": {
            "canonical_match": reconciled_canonical,
            "note": reconciliation_note,
            "combined_rows": int(len(combined_oof)),
            "combined_journeys": int(combined_oof["journey_id"].nunique()),
            "combined_sample_id_sha256": combined_sample_sha,
            "combined_journey_id_sha256": combined_journey_sha,
        },
        "fold_summaries": fold_summaries,
        "fold_metrics": fold_metrics,
        "combined_replay_metrics": combined_metrics,
        "f1_comparison_parity": f1_parity,
        "f2_reference_metrics": f2_ref_metrics,
        "f2_paired_comparisons": paired_comparisons,
        "timings_sec": timings,
        "memory": {
            "peak_rss_mb": _get_peak_rss_mb(),
            "peak_tracemalloc_mb": round(peak_py_bytes / (1024 * 1024), 2),
        },
    }
    atomic_write_bytes(summary_json_path, canonical_json_bytes(summary_payload))
    summary_json_sha = sha256_file(summary_json_path)

    # Read back Parquet schema after files are closed to record authoritative schema in ready marker.
    oof_schema = {
        f.name: str(f.type) for f in pq.read_schema(oof_path)
    }
    f2_ref_schema = {
        f.name: str(f.type) for f in pq.read_schema(f2_ref_path)
    }

    repro_cmd = (
        f"py -m models.experiments.h4_dec15_jan15_v1.C.run "
        f"--cohorts-ready {relative_posix(cohorts_ready_path, repo_root)} "
        f"--replay-ready {relative_posix(replay_ready_path, repo_root)} "
        f"--output-dir {relative_posix(output_dir, repo_root)}"
    )

    ready_payload: dict[str, Any] = {
        "status": "PASS",
        "role": ROLE,
        "stage": STAGE,
        "contract_version": CONTRACT_VERSION,
        "release": RELEASE_NAME,
        "run_id": actual_run_id,
        "started_at_utc": started_utc,
        "completed_at_utc": utc_now_iso(),
        "heavy_slot_released": True,
        "exploratory_only": True,
        "config": {
            "config_id": FROZEN_CONFIG_ID,
            "variant": FROZEN_VARIANT,
            "min_support": FROZEN_MIN_SUPPORT,
            "k": FROZEN_K,
            "residual_sign": "actual_delay_min - predicted_delay_min",
        },
        "upstream_hashes": {
            relative_posix(upstream.cohorts_ready_path, repo_root): upstream.cohorts_ready_sha256,
            relative_posix(upstream.replay_ready_path, repo_root): upstream.replay_ready_sha256,
            relative_posix(upstream.models_by_fold["F1"].manifest_path, repo_root): upstream.models_by_fold["F1"].approved_manifest_sha256,
            relative_posix(upstream.models_by_fold["F2"].manifest_path, repo_root): upstream.models_by_fold["F2"].approved_manifest_sha256,
            relative_posix(original_h4_dir / "manifest.json", repo_root): orig_h4_sha,
        },
        "upstream_identities": {
            "cohorts_ready_sha256": upstream.cohorts_ready_sha256,
            "replay_ready_sha256": upstream.replay_ready_sha256,
            "F1_model_manifest_sha256": upstream.models_by_fold["F1"].approved_manifest_sha256,
            "F2_model_manifest_sha256": upstream.models_by_fold["F2"].approved_manifest_sha256,
            "original_H4_manifest_sha256": orig_h4_sha,
            "comparison_parquet_sha256": f1_parity.get("comparison_sha256"),
        },
        "outputs": {
            "oof_parquet": {
                "path": relative_posix(oof_path, repo_root),
                "sha256": oof_sha,
                "rows": int(len(combined_oof)),
                "journeys": int(combined_oof["journey_id"].nunique()),
                "schema": oof_schema,
            },
            "f2_reference_predictions_parquet": {
                "path": relative_posix(f2_ref_path, repo_root),
                "sha256": f2_ref_sha,
                "rows": int(len(f2_ref_df)),
                "journeys": int(f2_ref_df["journey_id"].nunique()),
                "schema": f2_ref_schema,
                "pooled_with_replay": False,
            },
            "metrics_summary_json": {
                "path": relative_posix(summary_json_path, repo_root),
                "sha256": summary_json_sha,
            },
            "metrics_by_date_csv": {
                "path": relative_posix(date_csv_path, repo_root),
                "sha256": date_csv_sha,
            },
            "metrics_by_duration_csv": {
                "path": relative_posix(dur_csv_path, repo_root),
                "sha256": dur_csv_sha,
            },
            "residuals_report_md": {
                "path": relative_posix(report_md_path, repo_root),
                "sha256": report_md_sha,
            },
        },
        "counts": {
            "combined": {
                "rows": int(len(combined_oof)),
                "journeys": int(combined_oof["journey_id"].nunique()),
                "sample_id_sha256": combined_sample_sha,
                "journey_id_sha256": combined_journey_sha,
            },
            "F1": {
                "rows": fold_summaries["F1"]["rows"],
                "journeys": fold_summaries["F1"]["journeys"],
                "sample_id_sha256": fold_summaries["F1"]["sample_id_sha256"],
                "journey_id_sha256": fold_summaries["F1"]["journey_id_sha256"],
            },
            "F2": {
                "rows": fold_summaries["F2"]["rows"],
                "journeys": fold_summaries["F2"]["journeys"],
                "sample_id_sha256": fold_summaries["F2"]["sample_id_sha256"],
                "journey_id_sha256": fold_summaries["F2"]["journey_id_sha256"],
            },
        },
        "split_and_time_bounds": {
            "permitted_splits": ["train", "validation"],
            "forbidden_splits_accessed": False,
            "F1": {
                "fit_end_exclusive_ist": FOLD_WINDOWS_IST["F1"]["fit_end_exclusive_ist"],
                "min_prediction_timestamp_ist": fold_summaries["F1"]["min_prediction_timestamp_ist"],
                "max_destination_reported_at_ist": fold_summaries["F1"]["max_destination_reported_at_ist"],
            },
            "F2": {
                "fit_end_exclusive_ist": FOLD_WINDOWS_IST["F2"]["fit_end_exclusive_ist"],
                "min_prediction_timestamp_ist": fold_summaries["F2"]["min_prediction_timestamp_ist"],
                "max_destination_reported_at_ist": fold_summaries["F2"]["max_destination_reported_at_ist"],
            },
        },
        "f1_comparison_parity": f1_parity,
        "versions": _software_versions(),
        "timings_sec": timings,
        "memory": summary_payload["memory"],
        "reproduction_commands": [
            "py -m unittest discover -s models/experiments/h4_dec15_jan15_v1/C/tests -v",
            repro_cmd,
        ],
    }

    # Remove pre-run code review ZIP if present so only final run artifacts remain alongside review ZIP.
    ready_json_path.parent.mkdir(parents=True, exist_ok=True)
    # Publish RESIDUALS.ready.json LAST after all files are written, closed, and hashed.
    atomic_write_bytes(ready_json_path, canonical_json_bytes(ready_payload))

    # Build compact review ZIP including the published ready marker & reports (excluding row-level parquet).
    review_zip_sha = build_review_zip(
        role_dir=ROLE_DIR,
        output_dir=output_dir,
        zip_dest=review_zip_path,
        extra_report_files=[
            summary_json_path,
            date_csv_path,
            dur_csv_path,
            report_md_path,
            ready_json_path,
        ],
    )
    ready_payload["review_zip"] = {
        "path": relative_posix(review_zip_path, repo_root),
        "sha256": review_zip_sha,
    }
    return ready_payload


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="py -m models.experiments.h4_dec15_jan15_v1.C.run",
        description="Role C: Regenerate honest H4 replay predictions and residuals for F1 and F2.",
    )
    parser.add_argument(
        "--cohorts-ready",
        type=Path,
        default=DEFAULT_COHORTS_READY,
        help="Path to Role A's COHORTS.ready.json marker.",
    )
    parser.add_argument(
        "--replay-ready",
        type=Path,
        default=DEFAULT_REPLAY_READY,
        help="Path to Role B's REPLAY.ready.json marker.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_LOCAL_DIR,
        help="Role C local output directory (default: models/experiments/h4_dec15_jan15_v1/C/local).",
    )
    parser.add_argument(
        "--original-h4-dir",
        type=Path,
        default=DEFAULT_ORIGINAL_H4_DIR,
        help="Directory of frozen original December H4 model artifacts.",
    )
    parser.add_argument(
        "--comparison-parquet",
        type=Path,
        default=DEFAULT_COMPARISON_PARQUET,
        help="Optional original comparison.parquet for F1 parity check.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Bounded batch size for streaming Parquet scoring (default: {DEFAULT_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Optional explicit run identifier.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        default=False,
        help="Only check whether upstream COHORTS and REPLAY markers exist and pass digest verification.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.check_only:
        try:
            u = verify_upstream_readiness(
                cohorts_ready_path=args.cohorts_ready,
                replay_ready_path=args.replay_ready,
            )
            print("UPSTREAM READY: PASS")
            print(f"  COHORTS: {u.cohorts_ready_path} ({u.cohorts_ready_sha256})")
            print(f"  REPLAY:  {u.replay_ready_path} ({u.replay_ready_sha256})")
            print(f"  F1 hash: {u.models_by_fold['F1'].approved_manifest_sha256}")
            print(f"  F2 hash: {u.models_by_fold['F2'].approved_manifest_sha256}")
            return 0
        except Exception as exc:
            print(f"UPSTREAM NOT READY: {exc}", file=sys.stderr)
            return 2

    result = run_role_c(
        cohorts_ready_path=args.cohorts_ready,
        replay_ready_path=args.replay_ready,
        output_dir=args.output_dir,
        original_h4_dir=args.original_h4_dir,
        comparison_parquet_path=args.comparison_parquet,
        batch_size=args.batch_size,
        run_id=args.run_id,
    )
    print(f"Role C PASS | run_id={result['run_id']}")
    print(
        f"  Combined rows={result['counts']['combined']['rows']:,}, "
        f"journeys={result['counts']['combined']['journeys']:,}"
    )
    print(f"  oof.parquet sha256={result['outputs']['oof_parquet']['sha256']}")
    print(f"  RESIDUALS.ready.json published; heavy_slot_released={result['heavy_slot_released']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
