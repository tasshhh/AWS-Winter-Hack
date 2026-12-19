"""Opus Weather Blends (opus_blends_v1) — Offline arithmetic blend evaluation CLI.

Usage (from models/weather/experiments/opus_blends_v1/):
    python -B run.py --repo-root C:\\Users\\tanis\\AWS-Winter-Hack --run-id opus_v1

Frozen predictions only: no fitting, weather retrieval, inference reruns,
learned gates, optimiser, H6 work, or production deployment changes.
"""

from __future__ import annotations

import os

# Enforce thread caps before importing numpy/pyarrow
for _env_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env_var, "2")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

# Ensure local modules resolve regardless of CWD
EXPERIMENT_DIR = Path(__file__).resolve().parent
if str(EXPERIMENT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_DIR))

import numpy as np
import pyarrow as pa

from gates import (
    ALPHAS,
    CONTRACT_VERSION,
    EXPECTED_H4_MANIFEST_SHA256,
    EXPECTED_STAGE3C_COMPARISON_SHA256,
    EXPECTED_STAGE3C_DATA_ID,
    EXPERIMENT_NAME,
    GateError,
    PartialRunError,
    RELEASE_NAME,
    UPSTREAM_RUN_ID,
    atomic_publish_dir,
    check_existing_output_for_reuse,
    cleanup_dir_quiet,
    collect_versions,
    ensure_json_finite,
    get_memory_snapshot_mb,
    get_peak_rss_mb,
    load_and_verify_all_inputs,
    make_temp_sibling_dir,
    reverify_consumed_input_hashes,
    sha256_file,
    utc_now_iso,
    write_json_strict,
)
from reporting import (
    build_manifest_entries,
    build_review_zip,
    reload_and_verify_saved_csvs,
    render_report_md,
    synthesize_decision,
)
from scoring import (
    BOOTSTRAP_REPLICATES,
    BOOTSTRAP_SEED,
    compute_daily_sensitivity,
    compute_e1_control,
    compute_late_and_full_grid,
    compute_late_slices,
    compute_locked_comparisons_and_attribution,
    compute_paired_journey_bootstrap,
    compute_per_train_audit,
    independent_recompute_headline,
    run_early_selection_and_lock,
    _resolve_locked_pred,
    format_alpha,
)


def _slice_window(data: dict[str, Any], mask: np.ndarray | None) -> dict[str, Any]:
    if mask is None:
        refs = {"H4": data["h4"]}
        if data["e1"] is not None:
            refs["E1"] = data["e1"]
        return {
            "actual": data["actual"],
            "references": refs,
            "weather_preds": data["weather_preds"],
            "weather_masks": data["weather_masks"],
            "journey_id": data["journey_id"],
            "train_no": data["train_no"],
            "pred_date_ist": data["pred_date_ist"],
            "current_delay_min": data["current_delay_min"],
            "scheduled_segment_duration_min": data["scheduled_segment_duration_min"],
            "fog_a": data["fog_a"],
            "fog_b": data["fog_b"],
            "route_weather_coverage": data["route_weather_coverage"],
        }

    refs = {"H4": data["h4"][mask]}
    if data["e1"] is not None:
        refs["E1"] = data["e1"][mask]
    return {
        "actual": data["actual"][mask],
        "references": refs,
        "weather_preds": {k: v[mask] for k, v in data["weather_preds"].items()},
        "weather_masks": {k: v[mask] for k, v in data["weather_masks"].items()},
        "journey_id": data["journey_id"][mask],
        "train_no": data["train_no"][mask],
        "pred_date_ist": data["pred_date_ist"][mask],
        "current_delay_min": data["current_delay_min"][mask],
        "scheduled_segment_duration_min": data["scheduled_segment_duration_min"][mask],
        "fog_a": data["fog_a"][mask],
        "fog_b": data["fog_b"][mask],
        "route_weather_coverage": data["route_weather_coverage"][mask],
    }


def _resolve_default_paths(repo_root: Path) -> dict[str, Path]:
    return {
        "inputs_dir": repo_root / "models" / "weather" / "local" / "inputs" / UPSTREAM_RUN_ID,
        "predictions_dir": repo_root / "models" / "weather" / "local" / "predictions" / UPSTREAM_RUN_ID,
        "artifacts_dir": repo_root / "models" / "weather" / "local" / "artifacts" / UPSTREAM_RUN_ID,
        "h5_eval_dir": repo_root / "models" / "weather" / "local" / "evaluation" / UPSTREAM_RUN_ID,
        "targets_dir": repo_root / "V2.2" / "Release" / "targets" / "validation",
        "context_dir": repo_root / "V2.2" / "Release" / "context" / "validation",
        "h4_dir": repo_root / "models" / "historical" / "artifacts" / "v1",
        "comparison_path": (
            repo_root
            / "models"
            / "gradient_boosting"
            / "local"
            / "evaluation"
            / "g1_g4_v1"
            / "comparison.parquet"
        ),
    }


def run_pipeline(
    *,
    repo_root: Path,
    run_id: str,
    mode: str = "production",
    inputs_dir: Path | None = None,
    predictions_dir: Path | None = None,
    targets_dir: Path | None = None,
    context_dir: Path | None = None,
    h4_dir: Path | None = None,
    artifacts_dir: Path | None = None,
    h5_eval_dir: Path | None = None,
    comparison_path: Path | None = None,
    omit_comparison: bool = False,
    output_root: Path | None = None,
    bootstrap_replicates: int = BOOTSTRAP_REPLICATES,
    bootstrap_seed: int = BOOTSTRAP_SEED,
    build_zip: bool = True,
) -> dict[str, Any]:
    """Execute full offline verification, locked selection, evaluation, and atomic publish."""
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)

    repo_root = Path(repo_root).resolve()
    defaults = _resolve_default_paths(repo_root)
    p_inputs = Path(inputs_dir).resolve() if inputs_dir else defaults["inputs_dir"]
    p_preds = Path(predictions_dir).resolve() if predictions_dir else defaults["predictions_dir"]
    p_targets = Path(targets_dir).resolve() if targets_dir else defaults["targets_dir"]
    p_context = Path(context_dir).resolve() if context_dir else defaults["context_dir"]
    p_h4 = Path(h4_dir).resolve() if h4_dir else defaults["h4_dir"]
    p_artifacts = Path(artifacts_dir).resolve() if artifacts_dir else defaults["artifacts_dir"]
    p_h5_eval = Path(h5_eval_dir).resolve() if h5_eval_dir else defaults["h5_eval_dir"]
    p_comp = None if omit_comparison else (
        Path(comparison_path).resolve() if comparison_path else defaults["comparison_path"]
    )

    out_root = Path(output_root).resolve() if output_root else (EXPERIMENT_DIR / "local")
    out_root.mkdir(parents=True, exist_ok=True)
    target_dir = out_root / run_id

    # Private temp directory under local/ (restored on exit so callers/tests keep their tempdir)
    private_tmp = out_root / ".tmp_work"
    private_tmp.mkdir(parents=True, exist_ok=True)
    prev_tmp = os.environ.get("TMP")
    prev_temp = os.environ.get("TEMP")
    prev_tempdir = tempfile.tempdir
    os.environ["TMP"] = str(private_tmp)
    os.environ["TEMP"] = str(private_tmp)
    tempfile.tempdir = str(private_tmp)
    try:
        return _run_pipeline_body(
            p_inputs=p_inputs,
            p_preds=p_preds,
            p_targets=p_targets,
            p_context=p_context,
            p_h4=p_h4,
            p_artifacts=p_artifacts,
            p_h5_eval=p_h5_eval,
            p_comp=p_comp,
            omit_comparison=omit_comparison,
            out_root=out_root,
            target_dir=target_dir,
            run_id=run_id,
            mode=mode,
            bootstrap_replicates=bootstrap_replicates,
            bootstrap_seed=bootstrap_seed,
            build_zip=build_zip,
        )
    finally:
        if prev_tmp is None:
            os.environ.pop("TMP", None)
        else:
            os.environ["TMP"] = prev_tmp
        if prev_temp is None:
            os.environ.pop("TEMP", None)
        else:
            os.environ["TEMP"] = prev_temp
        tempfile.tempdir = prev_tempdir


def _run_pipeline_body(
    *,
    p_inputs: Path,
    p_preds: Path,
    p_targets: Path,
    p_context: Path,
    p_h4: Path,
    p_artifacts: Path,
    p_h5_eval: Path,
    p_comp: Path | None,
    omit_comparison: bool,
    out_root: Path,
    target_dir: Path,
    run_id: str,
    mode: str,
    bootstrap_replicates: int,
    bootstrap_seed: int,
    build_zip: bool,
) -> dict[str, Any]:

    t_start = time.perf_counter()
    started_utc = utc_now_iso()
    mem_start = get_memory_snapshot_mb()

    # Load and strictly verify all frozen inputs
    data, input_audit = load_and_verify_all_inputs(
        inputs_dir=p_inputs,
        predictions_dir=p_preds,
        targets_dir=p_targets,
        context_dir=p_context,
        h4_dir=p_h4,
        artifacts_dir=p_artifacts if p_artifacts.is_dir() else None,
        h5_eval_dir=p_h5_eval if p_h5_eval.is_dir() else None,
        comparison_path=p_comp,
        mode=mode,
        expected_h4_sha256=EXPECTED_H4_MANIFEST_SHA256 if mode == "production" else None,
        expected_stage3c_data_id=EXPECTED_STAGE3C_DATA_ID if mode == "production" else None,
        expected_comparison_sha256=EXPECTED_STAGE3C_COMPARISON_SHA256 if mode == "production" else None,
        expected_upstream_run_id=UPSTREAM_RUN_ID if mode == "production" else None,
    )

    e1_included = bool(input_audit["e1"].get("included"))
    available_weather = list(data["available_weather"])
    families = ["H4", "E1"] if e1_included else ["H4"]

    config_payload = {
        "experiment": EXPERIMENT_NAME,
        "mode": mode,
        "alphas": list(ALPHAS),
        "available_weather": available_weather,
        "families": families,
        "bootstrap_replicates": int(bootstrap_replicates),
        "bootstrap_seed": int(bootstrap_seed),
        "e1_included": e1_included,
    }
    config_hash = hashlib.sha256(
        json.dumps(ensure_json_finite(config_payload), sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    source_lineage = {
        "contract": CONTRACT_VERSION,
        "release": RELEASE_NAME,
        "data_id": input_audit["lineage"]["data_id"],
        "h4_manifest_sha256": input_audit["h4"]["manifest_sha256"],
        "inputs_manifest_sha256": input_audit["lineage"]["inputs_manifest_sha256"],
        "predictions_manifest_sha256": input_audit["lineage"]["predictions_manifest_sha256"],
        "comparison_parquet_sha256": input_audit["e1"].get("sha256") if e1_included else None,
        "targets_sha256_digest": hashlib.sha256(
            "|".join(f["sha256"] for f in input_audit["consumed_files"]["targets_shards"]).encode("utf-8")
        ).hexdigest(),
        "context_sha256_digest": hashlib.sha256(
            "|".join(f["sha256"] for f in input_audit["consumed_files"]["context_shards"]).encode("utf-8")
        ).hexdigest(),
    }

    # Reuse check: only accept complete, verified, identical existing run; never overwrite partial runs
    reused = check_existing_output_for_reuse(
        target_dir,
        expected_run_id=run_id,
        expected_config_hash=config_hash,
        expected_lineage_fingerprints=source_lineage,
    )
    if reused is not None:
        zip_info = None
        if build_zip:
            zip_path = out_root / f"{run_id}_review.zip"
            zip_info = build_review_zip(
                experiment_dir=EXPERIMENT_DIR,
                run_output_dir=target_dir,
                zip_path=zip_path,
            )
        return {
            "status": reused["manifest"]["status"],
            "reused": True,
            "output_dir": str(target_dir),
            "manifest_sha256": reused["manifest_sha256"],
            "review_zip": zip_info,
        }

    staging_dir: Path | None = None
    try:
        staging_dir = make_temp_sibling_dir(target_dir)

        # Prepare window slices
        early_data = _slice_window(data, data["early_mask"])
        late_data = _slice_window(data, data["late_mask"])
        full_data = _slice_window(data, None)

        # Step 2: Early-window selection & LOCK to selection.json BEFORE computing any late/full metrics
        early_rows, selection_payload, selection_path = run_early_selection_and_lock(
            staging_dir=staging_dir,
            early_actual=early_data["actual"],
            early_references=early_data["references"],
            early_weather_preds=early_data["weather_preds"],
            available_weather=available_weather,
            early_journey_ids=early_data["journey_id"],
            early_train_nos=early_data["train_no"],
            config_payload=config_payload,
            chronological_summary=input_audit["chronological_split"],
        )

        # Step 4a: Now compute late & full grid
        grid_df = compute_late_and_full_grid(
            selection_path=selection_path,
            selection_payload=selection_payload,
            early_rows=early_rows,
            late_actual=late_data["actual"],
            late_references=late_data["references"],
            late_weather_preds=late_data["weather_preds"],
            full_actual=full_data["actual"],
            full_references=full_data["references"],
            full_weather_preds=full_data["weather_preds"],
            available_weather=available_weather,
            late_journey_ids=late_data["journey_id"],
            late_train_nos=late_data["train_no"],
            full_journey_ids=full_data["journey_id"],
            full_train_nos=full_data["train_no"],
        )
        grid_df.to_csv(staging_dir / "grid.csv", index=False)

        # Step 4b: Locked comparisons + E1 control C attribution + H4 inactive-mask check
        locked_df, attribution_audit = compute_locked_comparisons_and_attribution(
            selection_payload=selection_payload,
            window_data={
                "early_jan1_7": early_data,
                "late_jan8_15": late_data,
                "full_jan1_15": full_data,
            },
        )
        locked_df.to_csv(staging_dir / "locked_comparisons.csv", index=False)

        # Release full & early references once no longer needed to reduce peak memory
        del early_data, full_data
        gc.collect()

        # Step 4c: Daily sensitivity + LODO on late window
        daily_df, daily_summary = compute_daily_sensitivity(
            selection_payload=selection_payload,
            late_data=late_data,
        )
        daily_df.to_csv(staging_dir / "daily_sensitivity.csv", index=False)

        # Step 4d: Per-train audit on late window
        per_train_df, per_train_summary = compute_per_train_audit(
            selection_payload=selection_payload,
            late_data=late_data,
        )
        per_train_df.to_csv(staging_dir / "per_train.csv", index=False)

        # Step 4e: Disjoint slices on late window with exact reconciliation
        slices_df, slices_recon = compute_late_slices(
            selection_payload=selection_payload,
            late_data=late_data,
        )
        slices_df.to_csv(staging_dir / "slices.csv", index=False)

        # Step 4f: Paired whole-journey bootstrap (common draws across comparisons)
        boot_comparisons: list[tuple[str, str, str, np.ndarray, np.ndarray]] = []
        h4_dec = selection_payload["decisions"]["H4"]
        h4_cand_late = _resolve_locked_pred(h4_dec, late_data["references"], late_data["weather_preds"])
        boot_comparisons.append(
            ("H4_locked_vs_H4", h4_dec["selected_id"], "H4", h4_cand_late, late_data["references"]["H4"])
        )
        e1_cand_late = None
        if e1_included and "E1" in selection_payload["decisions"]:
            e1_dec = selection_payload["decisions"]["E1"]
            e1_cand_late = _resolve_locked_pred(e1_dec, late_data["references"], late_data["weather_preds"])
            e1_ctrl_late = compute_e1_control(
                late_data["references"]["E1"], late_data["references"]["H4"], float(e1_dec["alpha"])
            )
            boot_comparisons.append(
                ("E1_locked_vs_E1", e1_dec["selected_id"], "E1", e1_cand_late, late_data["references"]["E1"])
            )
            boot_comparisons.append(
                (
                    "E1_locked_vs_control_C",
                    e1_dec["selected_id"],
                    f"E1_control_C(alpha={format_alpha(e1_dec['alpha'])})",
                    e1_cand_late,
                    e1_ctrl_late,
                )
            )
            boot_comparisons.append(
                (
                    "E1_control_C_vs_E1",
                    f"E1_control_C(alpha={format_alpha(e1_dec['alpha'])})",
                    "E1",
                    e1_ctrl_late,
                    late_data["references"]["E1"],
                )
            )
            boot_comparisons.append(
                ("E1_locked_vs_H4", e1_dec["selected_id"], "H4", e1_cand_late, late_data["references"]["H4"])
            )

        intervals_df = compute_paired_journey_bootstrap(
            actual=late_data["actual"],
            comparisons=boot_comparisons,
            journey_ids=late_data["journey_id"],
            n_replicates=bootstrap_replicates,
            seed=bootstrap_seed,
        )
        intervals_df.to_csv(staging_dir / "intervals.csv", index=False)

        # Step 5: Synthesize decision and render report.md
        decision = synthesize_decision(
            selection_payload=selection_payload,
            locked_df=locked_df,
            intervals_df=intervals_df,
            per_train_summary=per_train_summary,
            attribution_audit=attribution_audit,
            e1_included=e1_included,
            available_weather=available_weather,
        )

        report_md = render_report_md(
            run_id=run_id,
            input_audit=input_audit,
            selection_payload=selection_payload,
            grid_df=grid_df,
            locked_df=locked_df,
            daily_summary=daily_summary,
            per_train_summary=per_train_summary,
            slices_df=slices_df,
            intervals_df=intervals_df,
            attribution_audit=attribution_audit,
            decision=decision,
        )
        (staging_dir / "report.md").write_text(report_md, encoding="utf-8")

        # Acceptance verification: reload CSVs, check totals, independent recompute, re-hash consumed inputs
        cs = input_audit["chronological_split"]
        reload_check = reload_and_verify_saved_csvs(
            staging_dir=staging_dir,
            expected_late_pairs=cs["late_pairs"],
            expected_full_pairs=cs["total_pairs"],
            expected_early_pairs=cs["early_pairs"],
            families=families,
        )

        ind_checks = {
            "H4": independent_recompute_headline(
                late_actual=late_data["actual"],
                late_ref=late_data["references"]["H4"],
                late_cand=h4_cand_late,
                late_journey_ids=late_data["journey_id"],
                saved_locked_df=reload_check["loaded_locked_df"],
                family="H4",
            )
        }
        if e1_included and e1_cand_late is not None:
            ind_checks["E1"] = independent_recompute_headline(
                late_actual=late_data["actual"],
                late_ref=late_data["references"]["E1"],
                late_cand=e1_cand_late,
                late_journey_ids=late_data["journey_id"],
                saved_locked_df=reload_check["loaded_locked_df"],
                family="E1",
            )

        rehash_check = reverify_consumed_input_hashes(input_audit)

        elapsed_sec = round(time.perf_counter() - t_start, 3)
        finished_utc = utc_now_iso()
        mem_end = get_memory_snapshot_mb()
        peak_rss = get_peak_rss_mb()

        run_status = "complete" if (len(available_weather) == 2 and (e1_included or omit_comparison)) else "partial"

        write_json_strict(staging_dir / "input_audit.json", input_audit)

        summary_payload = {
            "experiment": EXPERIMENT_NAME,
            "run_id": run_id,
            "status": run_status,
            "mode": mode,
            "config_hash": config_hash,
            "decision": decision,
            "selection": selection_payload["decisions"],
            "attribution_audit": attribution_audit,
            "daily_sensitivity": daily_summary,
            "per_train_summary": per_train_summary,
            "slices_reconciliation": slices_recon,
            "verification": {
                "reload_csv_row_counts": reload_check["csv_row_counts"],
                "reload_max_reconciliation_abs_err_min": reload_check["max_reconciliation_abs_err_min"],
                "independent_recompute": ind_checks,
                "consumed_inputs_rehashed": rehash_check,
            },
            "timing_and_resources": {
                "started_utc": started_utc,
                "finished_utc": finished_utc,
                "elapsed_seconds": elapsed_sec,
                "memory_start_mb": mem_start,
                "memory_end_mb": mem_end,
                "peak_rss_mb": peak_rss,
            },
        }
        write_json_strict(staging_dir / "summary.json", summary_payload)

        # Write manifest.json LAST (excluding its own digest)
        file_entries = build_manifest_entries(staging_dir)
        manifest_payload = {
            "status": run_status,
            "experiment": EXPERIMENT_NAME,
            "run_id": run_id,
            "mode": mode,
            "config_hash": config_hash,
            "config": config_payload,
            "units": {
                "delays_and_mae": "minutes (float64)",
                "gains_reported_in": "minutes, seconds, percent",
                "underprediction_rate_change": "percentage_points (pp)",
                "residual_definition": "r = target_arrival_delay_min - predicted_delay_min (positive = arrived later than predicted)",
                "severe_underprediction": "strictly r > 30.0 minutes",
                "timezone": "Asia/Kolkata",
            },
            "schema_summary": {
                "csv_row_counts": reload_check["csv_row_counts"],
                "population": input_audit["population"],
                "chronological_split": input_audit["chronological_split"],
            },
            "source_lineage": source_lineage,
            "versions": collect_versions(),
            "timing": {
                "started_utc": started_utc,
                "finished_utc": finished_utc,
                "elapsed_seconds": elapsed_sec,
                "peak_rss_mb": peak_rss,
            },
            "files": file_entries,
        }
        manifest_sha = write_json_strict(staging_dir / "manifest.json", manifest_payload)

        # Atomic rename into final target_dir
        atomic_publish_dir(staging_dir, target_dir)
        staging_dir = None

        zip_info = None
        if build_zip:
            zip_path = out_root / f"{run_id}_review.zip"
            zip_info = build_review_zip(
                experiment_dir=EXPERIMENT_DIR,
                run_output_dir=target_dir,
                zip_path=zip_path,
            )

        return {
            "status": run_status,
            "reused": False,
            "output_dir": str(target_dir),
            "manifest_sha256": manifest_sha,
            "elapsed_seconds": elapsed_sec,
            "peak_rss_mb": peak_rss,
            "decision": decision,
            "review_zip": zip_info,
        }
    except Exception:
        cleanup_dir_quiet(staging_dir)
        raise


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Opus Weather Blends (opus_blends_v1): offline arithmetic blend comparison."
    )
    p.add_argument("--repo-root", type=Path, required=True, help="Root of tasshhh/AWS-Winter-Hack repository")
    p.add_argument("--run-id", type=str, required=True, help="Output run identifier under local/<run-id>/")
    p.add_argument("--mode", choices=["production", "synthetic"], default="production")
    p.add_argument("--inputs-dir", type=Path, default=None, help="Override H5 validation inputs stage directory")
    p.add_argument("--predictions-dir", type=Path, default=None, help="Override H5 predictions stage directory")
    p.add_argument("--targets-dir", type=Path, default=None, help="Override V2.2 validation targets directory")
    p.add_argument("--context-dir", type=Path, default=None, help="Override V2.2 validation context directory")
    p.add_argument("--h4-dir", type=Path, default=None, help="Override frozen H4 artifacts v1 directory")
    p.add_argument("--artifacts-dir", type=Path, default=None, help="Override H5 artifacts stage directory")
    p.add_argument("--h5-eval-dir", type=Path, default=None, help="Override H5 local evaluation directory")
    p.add_argument("--comparison-path", type=Path, default=None, help="Override Stage 3C comparison.parquet path")
    p.add_argument("--omit-comparison", action="store_true", help="Explicitly omit Stage 3C E1 arm")
    p.add_argument("--output-root", type=Path, default=None, help="Override local/ output parent directory")
    p.add_argument("--bootstrap-replicates", type=int, default=BOOTSTRAP_REPLICATES)
    p.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED)
    p.add_argument("--skip-zip", action="store_true", help="Skip creating review ZIP")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    result = run_pipeline(
        repo_root=args.repo_root,
        run_id=args.run_id,
        mode=args.mode,
        inputs_dir=args.inputs_dir,
        predictions_dir=args.predictions_dir,
        targets_dir=args.targets_dir,
        context_dir=args.context_dir,
        h4_dir=args.h4_dir,
        artifacts_dir=args.artifacts_dir,
        h5_eval_dir=args.h5_eval_dir,
        comparison_path=args.comparison_path,
        omit_comparison=args.omit_comparison,
        output_root=args.output_root,
        bootstrap_replicates=args.bootstrap_replicates,
        bootstrap_seed=args.bootstrap_seed,
        build_zip=not args.skip_zip,
    )
    print(json.dumps(ensure_json_finite(result), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
