"""Stage D CLI: preflight check, independent audit, Stage 1 replay H6, Stage 2 final H6.

Never touches forbidden V2.2 splits (`test`, `boundary_quarantine`).
Starts real execution only when upstream A, B, and C PASS readiness markers exist
and every referenced SHA-256 digest matches.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
import tracemalloc
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from models.historical.inference.predictor import HistoricalPredictor

from .audit import (
    AuditFailure,
    assert_path_permitted,
    audit_combined_calibration_cohort,
    audit_fold_residuals_and_chronology,
    audit_index_and_training_folds,
    load_spotcheck_features_via_source_manifest,
    select_deterministic_sample_ids,
    spotcheck_canonical_predictions,
    verify_all_upstream_markers,
    verify_model_identities,
    verify_original_artifacts,
)
from .config import (
    CONTINUITY_COVERAGE_TOL,
    CONTINUITY_EXPECTED_CENTRAL_80_COVERAGE,
    CONTRACT_VERSION,
    DEADLINE_MARGINS_MIN,
    EXPECTED_COHORT_POPULATIONS,
    EXPECTED_COMBINED_OOF,
    EXPERIMENT_ID,
    F1_END_IST,
    F1_START_IST,
    F2_SCORE_END_IST,
    F2_SCORE_START_IST,
    MIN_BUCKET_JOURNEYS,
    MIN_BUCKET_SAMPLES,
    ORIGINAL_COMPARISON_PARQUET_REL,
    ORIGINAL_COMPARISON_PARQUET_SHA256,
    ORIGINAL_H4_DIR,
    ORIGINAL_H4_MANIFEST_SHA256,
    RANDOM_SPOTCHECK_SAMPLE_SIZE,
    RANDOM_SPOTCHECK_SEED,
    REQUIRED_UPSTREAM_MARKERS,
    RoleDPaths,
)
from .metrics import (
    evaluate_exceedances,
    evaluate_intervals,
    evaluate_point_diagnostics,
    flag_long_segment_underprediction,
)
from .reporting import (
    atomic_write_json,
    atomic_write_text,
    build_audit_report_markdown,
    build_frozen_test_protocol_markdown,
    build_review_zip,
    compute_three_verdicts,
    generate_diagnostic_plots,
    software_versions,
)
from .u1_model import (
    DurationEmpiricalU1,
    GaussianBaselineU0,
    IdentityBinding,
    get_delay_buckets,
    get_duration_buckets,
    load_u1,
    sha256_file,
    verify_u1_parity,
)


def _find_first_existing(candidates: Sequence[Path]) -> Path | None:
    for p in candidates:
        assert_path_permitted(p)
        if p.exists():
            return p
    return None


def _read_parquet_projected(path: Path, preferred_cols: Sequence[str] | None = None) -> pd.DataFrame:
    assert_path_permitted(path)
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    avail = set(pf.schema_arrow.names)
    if preferred_cols is None:
        return pf.read().to_pandas()
    cols = [c for c in preferred_cols if c in avail]
    return pf.read(columns=cols).to_pandas()


def check_upstream_readiness(
    paths: RoleDPaths,
    *,
    require_original_h4_hash: bool = True,
) -> dict[str, Any]:
    """Strictly verify all four mandatory upstream PASS markers (A, B REPLAY, B FINAL, C) and their chain."""
    return verify_all_upstream_markers(
        paths.experiment_root,
        repo_root=paths.repo_root,
        require_original_h4_hash=require_original_h4_hash,
    )


def _normalize_oof_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize column names while strictly preserving supplied residual_min unchanged (D-01)."""
    out = df.copy()
    rename_map: dict[str, str] = {}
    if "target_arrival_delay_min" in out.columns and "actual_delay_min" not in out.columns:
        rename_map["target_arrival_delay_min"] = "actual_delay_min"
    for cand in ("H4_s1_k10_predicted_delay_min", "selected_predicted_delay_min"):
        if cand in out.columns and "predicted_delay_min" not in out.columns:
            rename_map[cand] = "predicted_delay_min"
            break
    if rename_map:
        out = out.rename(columns=rename_map)

    if "residual_min" not in out.columns:
        raise AuditFailure("Supplied OOF frame is missing mandatory 'residual_min' column")

    # Preserve supplied actual_delay_min, predicted_delay_min, and residual_min UNCHANGED
    # so audit_fold_residuals_and_chronology validates them before recomputed residuals are used.
    out["duration_bucket"] = get_duration_buckets(out["scheduled_segment_duration_min"])
    out["delay_bucket"] = get_delay_buckets(out["current_delay_min"])
    return out


def _run_continuity_check(
    *,
    paths: RoleDPaths,
    f1_df: pd.DataFrame,
    f2_sample_ids: np.ndarray,
) -> dict[str, Any] | None:
    """Separately reproduce U1 against original H4 on F2 reference rows (~79.12% central 80%)."""
    comp_path = paths.repo_root / ORIGINAL_COMPARISON_PARQUET_REL
    if not comp_path.is_file():
        return None
    assert_path_permitted(comp_path)
    comp_sha = sha256_file(comp_path)
    if comp_sha != ORIGINAL_COMPARISON_PARQUET_SHA256:
        return {
            "available": True,
            "comparison_parquet_sha256": comp_sha,
            "expected_sha256": ORIGINAL_COMPARISON_PARQUET_SHA256,
            "sha_match": False,
            "within_tolerance": False,
        }

    comp_df = _read_parquet_projected(
        comp_path,
        preferred_cols=[
            "sample_id",
            "journey_id",
            "actual_delay_min",
            "H4_s1_k10_predicted_delay_min",
        ],
    )
    comp_df = comp_df.rename(columns={"H4_s1_k10_predicted_delay_min": "orig_h4_pred"})

    # Join against V2.2 validation context/targets for scheduled_segment_duration_min & timestamps
    val_ctx_dir = paths.repo_root / "V2.2" / "Release" / "context" / "validation"
    assert_path_permitted(val_ctx_dir)
    import duckdb

    con = duckdb.connect()
    try:
        con.execute("SET threads TO 2")
        con.execute("SET memory_limit = '3GB'")
        ctx_glob = str(val_ctx_dir / "*.parquet").replace("\\", "/")
        dur_df = con.execute(
            f"""
            SELECT
                CAST(sample_id AS BIGINT) AS sample_id,
                CAST(scheduled_segment_duration_min AS DOUBLE) AS scheduled_segment_duration_min,
                CAST(current_delay_min AS DOUBLE) AS current_delay_min,
                prediction_timestamp_ist
            FROM read_parquet('{ctx_glob}')
            """
        ).df()
    finally:
        con.close()

    f2_id_df = pd.DataFrame({"sample_id": np.asarray(f2_sample_ids, dtype=np.int64)})
    ref = (
        f2_id_df.merge(comp_df, on="sample_id", how="inner", validate="one_to_one")
        .merge(dur_df, on="sample_id", how="inner", validate="one_to_one")
    )
    ref["predicted_delay_min"] = ref["orig_h4_pred"].astype(np.float64)
    ref["residual_min"] = ref["actual_delay_min"].astype(np.float64) - ref["predicted_delay_min"]
    ref["duration_bucket"] = get_duration_buckets(ref["scheduled_segment_duration_min"])
    ref["delay_bucket"] = get_delay_buckets(ref["current_delay_min"])

    orig_u1 = DurationEmpiricalU1.fit(
        residuals=f1_df["residual_min"],
        scheduled_durations_min=f1_df["scheduled_segment_duration_min"],
        journey_ids=f1_df["journey_id"],
        identity=IdentityBinding(
            intended_model_role="original_december_H4_continuity_reference",
            intended_model_manifest_sha256=ORIGINAL_H4_MANIFEST_SHA256,
            source_fit_manifest_sha256s=(ORIGINAL_H4_MANIFEST_SHA256,),
            calibration_mode="continuity_original",
        ),
        min_bucket_samples=MIN_BUCKET_SAMPLES,
        min_bucket_journeys=MIN_BUCKET_JOURNEYS,
    )
    u0 = GaussianBaselineU0()
    int_df = evaluate_intervals(
        ref,
        u0,
        orig_u1,
        point_model_manifest_sha256=ORIGINAL_H4_MANIFEST_SHA256,
    )
    row80 = int_df[
        (int_df["model"] == "U1")
        & (int_df["weighting"] == "pair_weighted")
        & (int_df["scope"] == "overall")
        & (int_df["interval_name"] == "central_80")
    ].iloc[0]
    row50 = int_df[
        (int_df["model"] == "U1")
        & (int_df["weighting"] == "pair_weighted")
        & (int_df["scope"] == "overall")
        & (int_df["interval_name"] == "central_50")
    ].iloc[0]
    row90 = int_df[
        (int_df["model"] == "U1")
        & (int_df["weighting"] == "pair_weighted")
        & (int_df["scope"] == "overall")
        & (int_df["interval_name"] == "central_90")
    ].iloc[0]
    ref_res = ref["residual_min"].to_numpy(dtype=np.float64, copy=False)
    cov80 = float(row80["empirical_coverage"])
    diff = abs(cov80 - CONTINUITY_EXPECTED_CENTRAL_80_COVERAGE)
    return {
        "available": True,
        "comparison_parquet_sha256": comp_sha,
        "sha_match": True,
        "n_reference_rows": int(len(ref)),
        "n_reference_journeys": int(ref["journey_id"].nunique()),
        "original_h4_f2_underpred_gt30": int(np.count_nonzero(ref_res > 30.0)),
        "original_h4_f2_overpred_gt30": int(np.count_nonzero(ref_res < -30.0)),
        "original_h4_f2_abs_err_gt30": int(np.count_nonzero(np.abs(ref_res) > 30.0)),
        "central_50_coverage": float(row50["empirical_coverage"]),
        "central_50_lower_miss": float(row50["lower_tail_miss_rate"]),
        "central_50_upper_miss": float(row50["upper_tail_miss_rate"]),
        "central_50_interval_score": float(row50["mean_interval_score"]),
        "central_80_coverage": cov80,
        "central_80_lower_miss": float(row80["lower_tail_miss_rate"]),
        "central_80_upper_miss": float(row80["upper_tail_miss_rate"]),
        "central_80_interval_score": float(row80["mean_interval_score"]),
        "central_90_coverage": float(row90["empirical_coverage"]),
        "central_90_lower_miss": float(row90["lower_tail_miss_rate"]),
        "central_90_upper_miss": float(row90["upper_tail_miss_rate"]),
        "central_90_interval_score": float(row90["mean_interval_score"]),
        "expected_central_80_coverage": CONTINUITY_EXPECTED_CENTRAL_80_COVERAGE,
        "abs_diff": diff,
        "tolerance": CONTINUITY_COVERAGE_TOL,
        "within_tolerance": bool(diff <= CONTINUITY_COVERAGE_TOL),
    }


def run_stage1_and_stage2(
    *,
    paths: RoleDPaths,
    f1_df: pd.DataFrame,
    f2_df: pd.DataFrame,
    f1_model_dir: Path,
    f2_model_dir: Path,
    final_model_dir: Path,
    f1_train_journeys: set[Any] | None = None,
    f2_train_journeys: set[Any] | None = None,
    f1_train_sample_ids: np.ndarray | None = None,
    f2_train_sample_ids: np.ndarray | None = None,
    f1_expected_sample_ids: np.ndarray | None = None,
    f2_expected_sample_ids: np.ndarray | None = None,
    f1_features_df: pd.DataFrame | None = None,
    f2_features_df: pd.DataFrame | None = None,
    f1_spotcheck_ids: np.ndarray | None = None,
    f2_spotcheck_ids: np.ndarray | None = None,
    index_audit_summary: Mapping[str, Any] | None = None,
    upstream_summary: Mapping[str, Any] | None = None,
    run_continuity: bool = True,
    require_production_orig_rows: bool = True,
    require_original_artifacts: bool = True,
    require_both_spotchecks: bool = True,
    run_id: str | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Execute full Stage D audit + Stage 1 replay H6 + Stage 2 final H6 + reporting."""
    t0 = time.perf_counter()
    tracemalloc.start()
    try:
        run_id_val = run_id or f"agent_d_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
        paths.local_dir.mkdir(parents=True, exist_ok=True)
        paths.replay_dir.mkdir(parents=True, exist_ok=True)
        paths.final_dir.mkdir(parents=True, exist_ok=True)

        if not overwrite and paths.audit_ready_path.exists():
            raise FileExistsError(
                f"{paths.audit_ready_path} already exists; refusing to overwrite prior published run"
            )

        # 1. Pre-run original artifact immutability check.
        orig_before = verify_original_artifacts(paths.repo_root)
        if require_original_artifacts and not orig_before["all_match"]:
            raise AuditFailure("Original frozen H4/H6 artifact hash check failed before run")

        # 2. Verify role-specific H4 model identities.
        f1_manifest_sha = sha256_file(assert_path_permitted(f1_model_dir / "manifest.json"))
        f2_manifest_sha = sha256_file(assert_path_permitted(f2_model_dir / "manifest.json"))
        final_manifest_sha = sha256_file(assert_path_permitted(final_model_dir / "manifest.json"))
        model_identities = verify_model_identities(
            original_h4_manifest_sha256=(
                ORIGINAL_H4_MANIFEST_SHA256 if require_original_artifacts else f1_manifest_sha
            ),
            f1_model_manifest_sha256=f1_manifest_sha,
            f2_model_manifest_sha256=f2_manifest_sha,
            final_model_manifest_sha256=final_manifest_sha,
            require_production_original=require_original_artifacts,
        )

        # 3. Normalize (WITHOUT overwriting supplied residual_min) and strictly audit F1 & F2.
        early = _normalize_oof_frame(f1_df)
        later = _normalize_oof_frame(f2_df)

        early_recomputed_res, f1_audit = audit_fold_residuals_and_chronology(
            early,
            fold_name="F1",
            window_start_ist=F1_START_IST,
            window_end_ist=F1_END_IST,
            train_journey_ids=f1_train_journeys,
            train_sample_ids=f1_train_sample_ids,
            expected_sample_ids=f1_expected_sample_ids,
        )
        later_recomputed_res, f2_audit = audit_fold_residuals_and_chronology(
            later,
            fold_name="F2",
            window_start_ist=F2_SCORE_START_IST,
            window_end_ist=F2_SCORE_END_IST,
            train_journey_ids=f2_train_journeys,
            train_sample_ids=f2_train_sample_ids,
            expected_sample_ids=f2_expected_sample_ids,
        )

        # Only AFTER independent residual verification succeeds, use recomputed float64 residuals downstream.
        early["actual_delay_min"] = early["actual_delay_min"].astype(np.float64)
        early["predicted_delay_min"] = early["predicted_delay_min"].astype(np.float64)
        early["residual_min"] = early_recomputed_res

        later["actual_delay_min"] = later["actual_delay_min"].astype(np.float64)
        later["predicted_delay_min"] = later["predicted_delay_min"].astype(np.float64)
        later["residual_min"] = later_recomputed_res

        combined, combined_audit = audit_combined_calibration_cohort(
            early,
            later,
            cutoff_end_ist=F2_SCORE_END_IST,
        )
        fold_audits: dict[str, Any] = {
            "F1": f1_audit,
            "F2": f2_audit,
            "combined_F1_F2": combined_audit,
        }
        if index_audit_summary is not None:
            fold_audits["index_and_training_folds"] = dict(index_audit_summary)

        # 4. Mandatory random canonical H4_s1_k10 prediction spot-checks (D-03: fail closed if missing).
        if require_both_spotchecks:
            if f1_features_df is None or len(f1_features_df) == 0:
                raise AuditFailure(
                    "Mandatory F1 canonical H4_s1_k10 spot-check features are missing (fail closed)"
                )
            if f2_features_df is None or len(f2_features_df) == 0:
                raise AuditFailure(
                    "Mandatory F2 canonical H4_s1_k10 spot-check features are missing (fail closed)"
                )

        spotchecks: list[dict[str, Any]] = []
        if f1_features_df is not None:
            sc_f1 = spotcheck_canonical_predictions(
                model_dir=f1_model_dir,
                expected_model_manifest_sha256=f1_manifest_sha,
                features_df=f1_features_df,
                supplied_predictions=early,
                sampled_ids=f1_spotcheck_ids,
                require_production_training_rows=require_production_orig_rows,
                seed=RANDOM_SPOTCHECK_SEED,
                sample_size=RANDOM_SPOTCHECK_SAMPLE_SIZE,
                label="F1_original_H4_spotcheck",
            )
            spotchecks.append(sc_f1)
        if f2_features_df is not None:
            sc_f2 = spotcheck_canonical_predictions(
                model_dir=f2_model_dir,
                expected_model_manifest_sha256=f2_manifest_sha,
                features_df=f2_features_df,
                supplied_predictions=later,
                sampled_ids=f2_spotcheck_ids,
                require_production_training_rows=False,
                seed=RANDOM_SPOTCHECK_SEED + 1,
                sample_size=RANDOM_SPOTCHECK_SAMPLE_SIZE,
                label="F2_fresh_H4_spotcheck",
            )
            spotchecks.append(sc_f2)

        if require_both_spotchecks:
            if len(spotchecks) != 2 or any(int(s.get("n_checked", 0)) <= 0 or not s.get("passed") for s in spotchecks):
                raise AuditFailure(
                    f"Both F1 and F2 canonical H4_s1_k10 spot-checks must verify >0 samples before PASS: {spotchecks}"
                )

        # 5. Stage 1 — Replay uncertainty workflow in time order.
        t_stage1 = time.perf_counter()
        replay_identity = IdentityBinding(
            intended_model_role="F2_replay_H4",
            intended_model_manifest_sha256=f2_manifest_sha,
            source_fit_manifest_sha256s=(f1_manifest_sha,),
            calibration_mode="replay",
            surrogate_calibration_limitation=(
                "Replay U1 fitted on oof[F1] (original Dec H4) and evaluated frozen on oof[F2] "
                "(fresh Dec7-Jan7 H4). Measures transfer across successive H4 fits; exploratory only."
            ),
        )
        replay_u1 = DurationEmpiricalU1.fit(
            residuals=early["residual_min"],
            scheduled_durations_min=early["scheduled_segment_duration_min"],
            journey_ids=early["journey_id"],
            identity=replay_identity,
            min_bucket_samples=MIN_BUCKET_SAMPLES,
            min_bucket_journeys=MIN_BUCKET_JOURNEYS,
            metadata={
                "run_id": run_id_val,
                "stage": "stage1_replay",
                "calibration_cohort": "oof[F1]",
                "calibration_window_ist": f"[{F1_START_IST}, {F1_END_IST})",
                "evaluation_cohort": "oof[F2]",
                "evaluation_window_ist": f"[{F2_SCORE_START_IST}, {F2_SCORE_END_IST})",
            },
        )
        replay_saved = replay_u1.save(paths.replay_dir, overwrite=overwrite)
        replay_reloaded = load_u1(
            paths.replay_dir,
            expected_model_manifest_sha256=f2_manifest_sha,
        )
        verify_u1_parity(replay_u1, replay_reloaded)

        u0 = GaussianBaselineU0()
        interval_eval = evaluate_intervals(
            later,
            u0,
            replay_reloaded,
            point_model_manifest_sha256=f2_manifest_sha,
        )
        exceedance_eval = evaluate_exceedances(
            later,
            u0,
            replay_reloaded,
            point_model_manifest_sha256=f2_manifest_sha,
            margins_min=DEADLINE_MARGINS_MIN,
        )
        point_diag = evaluate_point_diagnostics(later)
        long_segment_flags = flag_long_segment_underprediction(
            point_diag, interval_eval, exceedance_eval
        )
        replay_u1_summary = replay_reloaded.summary_dataframe()
        stage1_sec = time.perf_counter() - t_stage1

        # 6. Continuity reproduction (separate from replay_u1 / final_u1).
        continuity_result = (
            _run_continuity_check(
                paths=paths,
                f1_df=early,
                f2_sample_ids=later["sample_id"].to_numpy(dtype=np.int64),
            )
            if run_continuity
            else None
        )

        # 7. Stage 2 — Predeclared final H6 research candidate bound to FINAL manifest.
        t_stage2 = time.perf_counter()
        final_identity = IdentityBinding(
            intended_model_role="FINAL_research_H4",
            intended_model_manifest_sha256=final_manifest_sha,
            source_fit_manifest_sha256s=(f1_manifest_sha, f2_manifest_sha),
            calibration_mode="final_surrogate",
            surrogate_calibration_limitation=(
                "Surrogate calibration: residuals were generated by earlier replay models "
                f"(F1={f1_manifest_sha}, F2={f2_manifest_sha}), NOT by FINAL ({final_manifest_sha}). "
                "There is no independent pre-Jan16 calibration sample for the exact FINAL fit. "
                "Do not score final_u1 on its own fitting rows as evidence of accuracy."
            ),
        )
        final_u1 = DurationEmpiricalU1.fit(
            residuals=combined["residual_min"],
            scheduled_durations_min=combined["scheduled_segment_duration_min"],
            journey_ids=combined["journey_id"],
            identity=final_identity,
            min_bucket_samples=MIN_BUCKET_SAMPLES,
            min_bucket_journeys=MIN_BUCKET_JOURNEYS,
            metadata={
                "run_id": run_id_val,
                "stage": "stage2_final",
                "calibration_cohort": "concatenate(oof[F1], oof[F2])",
                "labels_available_strictly_before_ist": F2_SCORE_END_IST,
                "f1_source_manifest_sha256": f1_manifest_sha,
                "f2_source_manifest_sha256": f2_manifest_sha,
                "intended_final_manifest_sha256": final_manifest_sha,
            },
        )
        final_saved = final_u1.save(paths.final_dir, overwrite=overwrite)
        final_reloaded = load_u1(
            paths.final_dir,
            expected_model_manifest_sha256=final_manifest_sha,
        )
        verify_u1_parity(final_u1, final_reloaded)
        final_u1_summary = final_reloaded.summary_dataframe()
        stage2_sec = time.perf_counter() - t_stage2

        # 8. Post-run original artifact immutability check.
        orig_after = verify_original_artifacts(paths.repo_root)
        if require_original_artifacts and not orig_after["all_match"]:
            raise AuditFailure("Original frozen H4/H6 artifact hash check failed after run")

        # 9. Compute separate verdicts and write isolated replay/final CSVs & reports.
        verdicts = compute_three_verdicts(
            integrity_passed=True,
            integrity_issues=[],
            interval_eval=interval_eval,
            exceedance_eval=exceedance_eval,
            long_segment_flags=long_segment_flags,
            continuity_result=continuity_result,
        )

        replay_summary_csv = paths.replay_dir / "replay_u1_residual_summary.csv"
        replay_intervals_csv = paths.replay_dir / "replay_interval_evaluation.csv"
        replay_exceedance_csv = paths.replay_dir / "replay_exceedance_evaluation.csv"
        replay_point_csv = paths.replay_dir / "replay_point_diagnostics.csv"
        final_summary_csv = paths.final_dir / "final_u1_residual_summary.csv"

        replay_u1_summary.to_csv(replay_summary_csv, index=False)
        interval_eval.to_csv(replay_intervals_csv, index=False)
        exceedance_eval.to_csv(replay_exceedance_csv, index=False)
        point_diag.to_csv(replay_point_csv, index=False)
        final_u1_summary.to_csv(final_summary_csv, index=False)

        plot_paths = generate_diagnostic_plots(
            replay_u1_summary=replay_u1_summary,
            interval_eval=interval_eval,
            exceedance_eval=exceedance_eval,
            plots_dir=paths.local_dir / "plots",
        )

        # Measure peak RSS on Windows/POSIX alongside Python tracemalloc
        peak_rss_mib: float | None = None
        try:
            import os as _os
            if _os.name == "nt":
                import ctypes
                from ctypes import wintypes

                class _PMC(ctypes.Structure):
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

                pmc = _PMC()
                pmc.cb = ctypes.sizeof(_PMC)
                h = ctypes.windll.kernel32.GetCurrentProcess()
                if ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
                    peak_rss_mib = round(pmc.PeakWorkingSetSize / (1024.0 * 1024.0), 2)
        except Exception:
            peak_rss_mib = None

        _, peak_bytes = tracemalloc.get_traced_memory()
        total_sec = time.perf_counter() - t0
        timings = {
            "stage1_replay_seconds": round(stage1_sec, 4),
            "stage2_final_seconds": round(stage2_sec, 4),
            "total_seconds": round(total_sec, 4),
            "python_tracemalloc_peak_mib": round(peak_bytes / (1024.0 * 1024.0), 2),
            "process_peak_rss_mib": peak_rss_mib,
        }

        audit_report_md = build_audit_report_markdown(
            run_id=run_id_val,
            verdicts=verdicts,
            upstream_summary=upstream_summary or {"markers": []},
            model_identities=model_identities,
            fold_audits=fold_audits,
            spotchecks=spotchecks,
            original_hashes_before=orig_before,
            original_hashes_after=orig_after,
            replay_u1_summary=replay_u1_summary,
            final_u1_summary=final_u1_summary,
            interval_eval=interval_eval,
            exceedance_eval=exceedance_eval,
            point_diag=point_diag,
            long_segment_flags=long_segment_flags,
            continuity_result=continuity_result,
            timings=timings,
        )
        audit_report_path = paths.local_dir / "audit_report.md"
        atomic_write_text(audit_report_path, audit_report_md)

        test_protocol_md = build_frozen_test_protocol_markdown(
            final_h4_manifest_sha256=final_manifest_sha,
            final_u1_metadata_sha256=final_saved["metadata_sha256"],
            final_u1_arrays_sha256=final_saved["arrays_sha256"],
        )
        test_protocol_path = paths.local_dir / "proposed_test_protocol.md"
        atomic_write_text(test_protocol_path, test_protocol_md)

        provenance_path = paths.local_dir / "audit_provenance.json"
        provenance_payload = {
            "run_id": run_id_val,
            "experiment_id": EXPERIMENT_ID,
            "contract_version": CONTRACT_VERSION,
            "verdicts": verdicts,
            "model_identities": model_identities,
            "fold_audits": fold_audits,
            "spotchecks": spotchecks,
            "long_segment_flags": long_segment_flags,
            "continuity_result": continuity_result,
            "original_artifacts_before": orig_before,
            "original_artifacts_after": orig_after,
            "timings": timings,
            "software_versions": software_versions(),
        }
        atomic_write_json(provenance_path, provenance_payload)

        # 10. Publish AUDIT.ready.json last (only on technical success).
        def _rel(p: Path) -> str:
            try:
                return str(p.relative_to(paths.repo_root)).replace("\\", "/")
            except ValueError:
                return str(p).replace("\\", "/")

        outputs = {
            _rel(replay_saved["arrays_path"]): replay_saved["arrays_sha256"],
            _rel(replay_saved["metadata_path"]): replay_saved["metadata_sha256"],
            _rel(replay_summary_csv): sha256_file(replay_summary_csv),
            _rel(replay_intervals_csv): sha256_file(replay_intervals_csv),
            _rel(replay_exceedance_csv): sha256_file(replay_exceedance_csv),
            _rel(replay_point_csv): sha256_file(replay_point_csv),
            _rel(final_saved["arrays_path"]): final_saved["arrays_sha256"],
            _rel(final_saved["metadata_path"]): final_saved["metadata_sha256"],
            _rel(final_summary_csv): sha256_file(final_summary_csv),
            _rel(audit_report_path): sha256_file(audit_report_path),
            _rel(test_protocol_path): sha256_file(test_protocol_path),
            _rel(provenance_path): sha256_file(provenance_path),
            **{_rel(pp): sha256_file(pp) for pp in plot_paths},
        }

        ready_payload = {
            "status": "PASS",
            "run_id": run_id_val,
            "stage": "D_H6_CALIBRATION_AND_AUDIT",
            "experiment_id": EXPERIMENT_ID,
            "contract_version": CONTRACT_VERSION,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "verdicts": verdicts,
            "upstream_hashes": (upstream_summary or {}).get("upstream_hashes", {}),
            "model_identities": model_identities,
            "outputs_sha256": outputs,
            "schema": {
                "u1_artifact_format": DurationEmpiricalU1.ARTIFACT_FORMAT_VERSION,
                "duration_edges": [30.0, 60.0, 120.0, 240.0, 480.0],
                "quantile_method": "linear",
                "margins_min": list(DEADLINE_MARGINS_MIN),
            },
            "counts": {
                "f1_oof_samples": f1_audit["n_samples"],
                "f1_oof_journeys": f1_audit["n_journeys"],
                "f2_oof_samples": f2_audit["n_samples"],
                "f2_oof_journeys": f2_audit["n_journeys"],
                "combined_final_u1_samples": combined_audit["n_samples"],
                "combined_final_u1_journeys": combined_audit["n_journeys"],
            },
            "split_and_time_bounds": {
                "permitted_splits": ["train", "validation"],
                "forbidden_splits_accessed": False,
                "f1_min_pred_ist": f1_audit["min_prediction_timestamp_ist"],
                "f1_max_dest_ist": f1_audit["max_destination_reported_at_ist"],
                "f2_min_pred_ist": f2_audit["min_prediction_timestamp_ist"],
                "f2_max_dest_ist": f2_audit["max_destination_reported_at_ist"],
            },
            "versions": software_versions(),
            "timings": timings,
            "reproduction_commands": [
                "py -3.14 -m unittest discover -s models/experiments/h4_dec15_jan15_v1/D/tests -v",
                "py -3.14 -m models.experiments.h4_dec15_jan15_v1.D.run_audit --mode run",
            ],
        }
        atomic_write_json(paths.audit_ready_path, ready_payload)

        # 11. Build compact review ZIP (excluding binaries, raw data, .npz, .parquet, caches).
        zip_info = build_review_zip(
            role_d_dir=paths.role_d_dir,
            zip_path=paths.review_zip_path,
            extra_local_reports=[
                audit_report_path,
                test_protocol_path,
                provenance_path,
                paths.audit_ready_path,
                replay_saved["metadata_path"],
                final_saved["metadata_path"],
                replay_summary_csv,
                replay_intervals_csv,
                replay_exceedance_csv,
                replay_point_csv,
                final_summary_csv,
                *plot_paths,
            ],
        )

        return {
            "status": "PASS",
            "run_id": run_id_val,
            "verdicts": verdicts,
            "audit_ready_path": str(paths.audit_ready_path),
            "review_zip": zip_info,
            "timings": timings,
        }
    finally:
        tracemalloc.stop()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Agent D: H6 calibration and independent release audit runner."
    )
    parser.add_argument(
        "--mode",
        choices=("check", "run", "package-code"),
        default="check",
        help="check: inspect upstream A/B/C readiness; run: execute real audit; package-code: zip D code/tests.",
    )
    parser.add_argument("--f1-oof", type=Path, default=None, help="Override path to F1 OOF parquet.")
    parser.add_argument("--f2-oof", type=Path, default=None, help="Override path to F2 OOF parquet.")
    parser.add_argument("--f1-model-dir", type=Path, default=ORIGINAL_H4_DIR, help="F1 H4 model directory.")
    parser.add_argument("--f2-model-dir", type=Path, default=None, help="F2 fresh H4 model directory.")
    parser.add_argument("--final-model-dir", type=Path, default=None, help="FINAL fresh H4 model directory.")
    parser.add_argument("--run-id", type=str, default=None, help="Optional run identifier.")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting prior local outputs.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    paths = RoleDPaths()

    if args.mode == "package-code":
        info = build_review_zip(role_d_dir=paths.role_d_dir, zip_path=paths.review_zip_path)
        print(json.dumps(info, indent=2))
        return 0

    status = check_upstream_readiness(paths)
    if args.mode == "check":
        # Strip non-JSON-serializable Path objects cleanly before printing.
        def _json_safe(obj: Any) -> Any:
            if isinstance(obj, Path):
                return str(obj)
            if isinstance(obj, dict):
                return {k: _json_safe(v) for k, v in obj.items() if k != "raw"}
            if isinstance(obj, list):
                return [_json_safe(x) for x in obj]
            return obj

        print(json.dumps(_json_safe(status), indent=2))
        return 0 if status["ready"] else 2

    # mode == "run" — strict 4-marker gate, direct A-index verification, mandatory F1+F2 spot-checks.
    if not status["ready"]:
        print("UPSTREAM NOT READY — refusing to start real Agent D run.", file=sys.stderr)
        print(
            json.dumps(
                {
                    "ready": False,
                    "missing_markers": status.get("missing_markers", []),
                    "errors": status.get("errors", []),
                },
                indent=2,
            ),
            file=sys.stderr,
        )
        return 2

    cohorts_v = status["verified"]["A_COHORTS"]
    replay_v = status["verified"]["B_REPLAY"]
    final_v = status["verified"]["B_FINAL"]
    residuals_v = status["verified"]["C_RESIDUALS"]

    f1_model_dir = args.f1_model_dir if args.f1_model_dir != ORIGINAL_H4_DIR else replay_v["f1_model_dir"]
    f2_model_dir = args.f2_model_dir or replay_v["f2_model_dir"]
    final_model_dir = args.final_model_dir or final_v["final_model_dir"]

    # Directly verify A's index.parquet membership hashes, fit cutoffs, and zero train/score overlap.
    idx_audit = audit_index_and_training_folds(
        cohorts_v["index_path"],
        cohorts_metadata=cohorts_v["cohorts"],
    )
    # Enforce expected verified V2.2 cohort populations in real mode.
    for cname, exp_pop in EXPECTED_COHORT_POPULATIONS.items():
        got_c = idx_audit["cohorts"][cname]
        if int(got_c["rows"]) != int(exp_pop["rows"]) or int(got_c["journeys"]) != int(exp_pop["journeys"]):
            raise AuditFailure(
                f"Cohort {cname} population mismatch: got ({got_c['rows']} rows, {got_c['journeys']} journeys), "
                f"expected ({exp_pop['rows']} rows, {exp_pop['journeys']} journeys)"
            )

    # Read Stage C's verified oof.parquet and separate strictly into F1 and F2.
    if args.f1_oof and args.f2_oof:
        f1_df = _read_parquet_projected(args.f1_oof)
        f2_df = _read_parquet_projected(args.f2_oof)
    else:
        oof_all = _read_parquet_projected(residuals_v["oof_parquet_path"])
        if "fold_id" not in oof_all.columns:
            raise AuditFailure(f"{residuals_v['oof_parquet_path']} missing required 'fold_id' column")
        fold_vals = set(oof_all["fold_id"].astype(str).unique().tolist())
        if fold_vals != {"F1", "F2"}:
            raise AuditFailure(f"Unexpected fold_id values in oof.parquet: {sorted(fold_vals)}")
        f1_df = oof_all[oof_all["fold_id"] == "F1"].reset_index(drop=True)
        f2_df = oof_all[oof_all["fold_id"] == "F2"].reset_index(drop=True)

    if len(f1_df) + len(f2_df) != EXPECTED_COMBINED_OOF["rows"]:
        raise AuditFailure(
            f"Combined OOF row count {len(f1_df) + len(f2_df)} != expected {EXPECTED_COMBINED_OOF['rows']}"
        )

    # Validate fold-level model_manifest_sha256 column strictly against B/REPLAY.
    for fid, fdf, exp_sha in (
        ("F1", f1_df, replay_v["f1_manifest_sha256"]),
        ("F2", f2_df, replay_v["f2_manifest_sha256"]),
    ):
        if "model_manifest_sha256" not in fdf.columns:
            raise AuditFailure(f"{fid} OOF frame missing required 'model_manifest_sha256' column")
        got_shas = set(fdf["model_manifest_sha256"].astype(str).str.lower().unique().tolist())
        if got_shas != {exp_sha}:
            raise AuditFailure(
                f"{fid} OOF model_manifest_sha256 mismatch: expected {{{exp_sha}}}, got {got_shas}"
            )

    # Match journey identifier type (int64 journey_key vs string journey_id).
    use_jkey = pd.api.types.is_integer_dtype(f1_df["journey_id"].dtype)
    f1_train_journeys = idx_audit["jkey_sets"]["f1_train"] if use_jkey else idx_audit["jstr_sets"]["f1_train"]
    f2_train_journeys = idx_audit["jkey_sets"]["f2_train"] if use_jkey else idx_audit["jstr_sets"]["f2_train"]

    # D-03: Deterministically sample F1 & F2 sample_ids and reconstruct exact 14-column H4 features
    # via A's verified source_manifest.json & index.parquet (never skip, never use C's scorer).
    f1_spot_ids = select_deterministic_sample_ids(
        f1_df["sample_id"], seed=RANDOM_SPOTCHECK_SEED, sample_size=RANDOM_SPOTCHECK_SAMPLE_SIZE
    )
    f2_spot_ids = select_deterministic_sample_ids(
        f2_df["sample_id"], seed=RANDOM_SPOTCHECK_SEED + 1, sample_size=RANDOM_SPOTCHECK_SAMPLE_SIZE
    )
    f1_features_df = load_spotcheck_features_via_source_manifest(
        index_path=cohorts_v["index_path"],
        source_manifest_path=cohorts_v["source_manifest_path"],
        repo_root=paths.repo_root,
        cohort="f1_score",
        sample_ids=f1_spot_ids,
    )
    f2_features_df = load_spotcheck_features_via_source_manifest(
        index_path=cohorts_v["index_path"],
        source_manifest_path=cohorts_v["source_manifest_path"],
        repo_root=paths.repo_root,
        cohort="f2_score",
        sample_ids=f2_spot_ids,
    )

    index_audit_public = {
        "index_rows": idx_audit["index_rows"],
        "chronology_violations": idx_audit["chronology_violations"],
        "cohorts": idx_audit["cohorts"],
        "train_score_overlap": idx_audit["train_score_overlap"],
    }

    res = run_stage1_and_stage2(
        paths=paths,
        f1_df=f1_df,
        f2_df=f2_df,
        f1_model_dir=f1_model_dir,
        f2_model_dir=f2_model_dir,
        final_model_dir=final_model_dir,
        f1_train_journeys=f1_train_journeys,
        f2_train_journeys=f2_train_journeys,
        f1_train_sample_ids=idx_audit["sample_sets"]["f1_train"],
        f2_train_sample_ids=idx_audit["sample_sets"]["f2_train"],
        f1_expected_sample_ids=idx_audit["sample_sets"]["f1_score"],
        f2_expected_sample_ids=idx_audit["sample_sets"]["f2_score"],
        f1_features_df=f1_features_df,
        f2_features_df=f2_features_df,
        f1_spotcheck_ids=f1_spot_ids,
        f2_spotcheck_ids=f2_spot_ids,
        index_audit_summary=index_audit_public,
        upstream_summary={
            "markers": list(REQUIRED_UPSTREAM_MARKERS.values()),
            "upstream_hashes": status["upstream_hashes"],
        },
        require_both_spotchecks=True,
        run_id=args.run_id,
        overwrite=args.overwrite,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
