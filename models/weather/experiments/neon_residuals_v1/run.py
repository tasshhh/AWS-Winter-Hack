"""CLI runner for Neon Weather Residuals offline diagnostic (models/weather/experiments/neon_residuals_v1).

Usage (from models/weather/experiments/neon_residuals_v1/):
    python -B run.py --repo-root <ROOT> --run-id <ID>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

# Limit numeric/BLAS threads before importing numpy/pandas/pyarrow
for _env_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "ARROW_NUM_THREADS",
):
    os.environ.setdefault(_env_var, "2")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from analysis import (
    build_coverage_table,
    compute_all_residual_groups,
    compute_daily_sensitivity_and_lodo,
    independently_recompute_headline_metrics,
    run_matched_analyses,
    synthesize_decision,
)
from contract import (
    DEFAULT_RUN_ID,
    DIAGNOSTIC_CONTRACT,
    EXPECTED_H4_MANIFEST_SHA256,
    EXPECTED_STAGE3C_DATA_ID,
    RELEASE_NAME,
    ContractError,
    PartialRunError,
    atomic_publish_dir,
    build_file_entries,
    check_existing_output_for_reuse,
    cleanup_temp_dir,
    collect_versions,
    get_peak_rss_mb,
    get_rss_mb,
    get_system_memory_disk,
    make_temp_sibling_dir,
    sha256_file,
    utc_now_iso,
    write_json_strict,
)
from loader import load_and_verify_validation_data
from metrics import compute_residuals
from reporting import build_and_verify_review_zip, reload_and_verify_csvs, render_report_md


def _default_repo_root() -> Path:
    return SCRIPT_DIR.parents[3].resolve()


def _config_digest(cfg: dict[str, Any]) -> str:
    payload = json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _reverify_consumed_hashes(input_audit: dict[str, Any]) -> dict[str, Any]:
    """Re-hash consumed inputs at end of run to prove immutability during execution."""
    files_checked = 0
    mismatches: list[str] = []

    def _check(path_str: str, expected_sha: str) -> None:
        nonlocal files_checked
        files_checked += 1
        actual = sha256_file(Path(path_str))
        if actual != expected_sha:
            mismatches.append(f"{path_str}: {actual} != {expected_sha}")

    _check(input_audit["h4_artifacts"]["manifest_path"], input_audit["h4_artifacts"]["manifest_sha256"])
    _check(input_audit["h5_inputs"]["manifest_path"], input_audit["h5_inputs"]["manifest_sha256"])
    for entry in input_audit["h5_inputs"]["consumed_files"]:
        _check(entry["abs_path"], entry["sha256"])
    h5p = input_audit.get("h5_predictions") or {}
    if h5p.get("manifest_path"):
        _check(h5p["manifest_path"], h5p["manifest_sha256"])
        for entry in h5p.get("consumed_files", []):
            _check(entry["abs_path"], entry["sha256"])
    for entry in input_audit["targets_validation"]["files"]:
        _check(entry["path"], entry["sha256"])
    comp = input_audit.get("comparison_parquet") or {}
    if comp.get("status") == "verified":
        _check(comp["path"], comp["sha256"])
    part_hashes = (input_audit.get("weather_v2") or {}).get("partition_hashes") or {}
    for entries in part_hashes.values():
        for entry in entries:
            _check(entry["path"], entry["sha256"])

    if mismatches:
        raise ContractError(f"Input immutability re-hash failed ({len(mismatches)} mismatch(es)): {mismatches[:3]}")
    return {"files_reverified": files_checked, "mismatches": 0, "passed": True}


def run_diagnostic(
    *,
    repo_root: Path,
    run_id: str = DEFAULT_RUN_ID,
    output_base_dir: Path | None = None,
    h4_dir: Path | None = None,
    h5_inputs_dir: Path | None = None,
    h5_predictions_dir: Path | None = None,
    targets_dir: Path | None = None,
    weather_root: Path | None = None,
    comparison_path: Path | None = None,
    mode: str = "production",
    create_review_zip: bool = True,
    expected_h4_manifest_sha256: str | None = EXPECTED_H4_MANIFEST_SHA256,
    expected_data_id: str | None = EXPECTED_STAGE3C_DATA_ID,
) -> dict[str, Any]:
    """Execute the full offline residual diagnostic, stage privately, verify, and publish atomically."""
    started_utc = utc_now_iso()
    t0 = time.perf_counter()

    repo_root = repo_root.resolve()
    out_base = (output_base_dir or (SCRIPT_DIR / "local")).resolve()
    output_dir = out_base / run_id

    # Private temp directory inside local/.tmp (restored on exit so library callers/tests stay clean)
    priv_tmp = out_base / ".tmp"
    priv_tmp.mkdir(parents=True, exist_ok=True)
    prev_tmp_env = os.environ.get("TMP")
    prev_temp_env = os.environ.get("TEMP")
    prev_tempdir = tempfile.tempdir
    os.environ["TMP"] = str(priv_tmp)
    os.environ["TEMP"] = str(priv_tmp)
    tempfile.tempdir = str(priv_tmp)

    try:
        return _run_diagnostic_inner(
            started_utc=started_utc,
            t0=t0,
            repo_root=repo_root,
            run_id=run_id,
            out_base=out_base,
            output_dir=output_dir,
            h4_dir=h4_dir,
            h5_inputs_dir=h5_inputs_dir,
            h5_predictions_dir=h5_predictions_dir,
            targets_dir=targets_dir,
            weather_root=weather_root,
            comparison_path=comparison_path,
            mode=mode,
            create_review_zip=create_review_zip,
            expected_h4_manifest_sha256=expected_h4_manifest_sha256,
            expected_data_id=expected_data_id,
        )
    finally:
        tempfile.tempdir = prev_tempdir
        if prev_tmp_env is None:
            os.environ.pop("TMP", None)
        else:
            os.environ["TMP"] = prev_tmp_env
        if prev_temp_env is None:
            os.environ.pop("TEMP", None)
        else:
            os.environ["TEMP"] = prev_temp_env


def _run_diagnostic_inner(
    *,
    started_utc: str,
    t0: float,
    repo_root: Path,
    run_id: str,
    out_base: Path,
    output_dir: Path,
    h4_dir: Path | None,
    h5_inputs_dir: Path | None,
    h5_predictions_dir: Path | None,
    targets_dir: Path | None,
    weather_root: Path | None,
    comparison_path: Path | None,
    mode: str,
    create_review_zip: bool,
    expected_h4_manifest_sha256: str | None,
    expected_data_id: str | None,
) -> dict[str, Any]:

    resolved_h4 = (h4_dir or (repo_root / "models" / "historical" / "artifacts" / "v1")).resolve()
    resolved_h5_inp = (
        h5_inputs_dir or (repo_root / "models" / "weather" / "local" / "inputs" / "h5_v1")
    ).resolve()
    resolved_h5_pred = (
        h5_predictions_dir
        if h5_predictions_dir is not None
        else (repo_root / "models" / "weather" / "local" / "predictions" / "h5_v1").resolve()
    )
    resolved_targets = (targets_dir or (repo_root / "V2.2" / "Release" / "targets" / "validation")).resolve()
    resolved_comp = (
        comparison_path
        if comparison_path is not None
        else (
            repo_root
            / "models"
            / "gradient_boosting"
            / "local"
            / "evaluation"
            / "g1_g4_v1"
            / "comparison.parquet"
        ).resolve()
    )

    config = {
        "contract": DIAGNOSTIC_CONTRACT,
        "release": RELEASE_NAME,
        "mode": mode,
        "residual_definition": "r = target_arrival_delay_min - h4_predicted_delay_min",
        "severe_underprediction_rule": "r > 30.0 (strict)",
        "quantile_method_unweighted": "linear",
        "quantile_method_matched": "weighted_empirical_cdf_lower_inverse_step",
        "duration_edges_min": [30, 60, 120, 240, 480],
        "delay_edges_min": [0, 15, 30, 60, 120, 240],
        "dpd_edges_c": [0, 1, 2, 4],
        "rh_edges_pct": [80, 90, 95],
        "wind_edges_kmh": [5, 10, 20],
        "metar_vis_edges_m": [500, 1000, 3000],
        "edge_policy": "left_inclusive_open_outer_tails",
    }
    cfg_sha = _config_digest(config)

    # Load and verify all inputs first (so we know exact input fingerprint for reuse check)
    ds = load_and_verify_validation_data(
        repo_root=repo_root,
        h4_dir=resolved_h4,
        h5_inputs_dir=resolved_h5_inp,
        h5_predictions_dir=resolved_h5_pred,
        targets_dir=resolved_targets,
        weather_root=weather_root,
        comparison_path=resolved_comp,
        mode=mode,
        expected_h4_manifest_sha256=expected_h4_manifest_sha256,
        expected_data_id=expected_data_id,
    )

    # Reuse check: never overwrite; fail closed on partial/corrupt/mismatched existing output
    existing = check_existing_output_for_reuse(
        output_dir,
        expected_run_id=run_id,
        expected_config_digest=cfg_sha,
        expected_input_digest=ds.input_fingerprint_sha256,
    )
    if existing is not None:
        zip_info = None
        if create_review_zip:
            zip_path = out_base / f"{run_id}_review.zip"
            zip_info = build_and_verify_review_zip(
                experiment_dir=SCRIPT_DIR,
                run_output_dir=output_dir,
                zip_path=zip_path,
            )
        return {
            "status": "reused_verified",
            "output_dir": str(output_dir),
            "manifest": existing,
            "review_zip": zip_info,
        }

    # Compute residuals (float64) and run all frozen analyses
    residuals = compute_residuals(ds.actual_arrival_delay_min, ds.h4_pred)
    coverage_df = build_coverage_table(ds)
    residual_groups_df, high_mask, zero_mask, primary_mode = compute_all_residual_groups(ds, residuals)
    matched_df, matched_results = run_matched_analyses(ds, residuals, high_mask, zero_mask)
    daily_df, daily_summary = compute_daily_sensitivity_and_lodo(ds, residuals, high_mask, zero_mask)

    ov_row = residual_groups_df[residual_groups_df["table_name"] == "overall_h4"].iloc[0].to_dict()
    indep_recomp = independently_recompute_headline_metrics(ds, ov_row, high_mask, zero_mask)
    if not indep_recomp["passed"]:
        raise ContractError(f"Independent headline recomputation failed: {indep_recomp}")

    decision = synthesize_decision(matched_results=matched_results, daily_summary=daily_summary)

    # Re-verify consumed input hashes after compute
    immutability = _reverify_consumed_hashes(ds.input_audit)

    # Stage all outputs privately, verify saved CSVs, write manifest LAST, and atomically rename
    staging_dir: Path | None = None
    try:
        staging_dir = make_temp_sibling_dir(output_dir)

        coverage_df.to_csv(staging_dir / "coverage.csv", index=False)
        residual_groups_df.to_csv(staging_dir / "residual_groups.csv", index=False)
        matched_df.to_csv(staging_dir / "matched_contrasts.csv", index=False)
        daily_df.to_csv(staging_dir / "daily_sensitivity.csv", index=False)

        primary_tname = (
            "primary_exposure"
            if primary_mode == "route_fog_fraction_full_coverage"
            else "primary_exposure_h5_bucket_fallback"
        )
        reconciliation = reload_and_verify_csvs(
            staging_dir,
            expected_total_rows=int(ds.sample_id.size),
            primary_exposure_table=primary_tname,
            independent_recomp=indep_recomp,
        )

        report_md = render_report_md(
            run_id=run_id,
            primary_mode=primary_mode,
            input_audit=ds.input_audit,
            residual_groups_df=residual_groups_df,
            matched_results=matched_results,
            daily_df=daily_df,
            daily_summary=daily_summary,
            decision=decision,
            independent_recomp=indep_recomp,
        )
        (staging_dir / "report.md").write_text(report_md, encoding="utf-8")

        write_json_strict(staging_dir / "input_audit.json", ds.input_audit)

        elapsed_sec = round(time.perf_counter() - t0, 3)
        summary_payload = {
            "status": "complete" if ds.has_raw_weather else "partial_h5_buckets_only",
            "run_id": run_id,
            "contract": DIAGNOSTIC_CONTRACT,
            "release": RELEASE_NAME,
            "primary_exposure_mode": primary_mode,
            "has_raw_weather": ds.has_raw_weather,
            "decision": decision,
            "overall_h4": ov_row,
            "daily_summary": daily_summary,
            "matched_results": matched_results,
            "independent_recomputation": indep_recomp,
            "csv_reconciliation": reconciliation,
            "input_immutability": immutability,
            "timing": {
                "started_at_utc": started_utc,
                "finished_at_utc": utc_now_iso(),
                "elapsed_seconds": elapsed_sec,
            },
            "resources": {
                "rss_mb_end": get_rss_mb(),
                "peak_rss_mb": get_peak_rss_mb(),
                "system": get_system_memory_disk(out_base),
            },
        }
        write_json_strict(staging_dir / "summary.json", summary_payload)

        # Write manifest.json LAST (excluding its own digest)
        file_entries = build_file_entries(staging_dir, exclude_names=("manifest.json",))
        manifest_payload = {
            "status": "complete" if ds.has_raw_weather else "partial_h5_buckets_only",
            "contract": DIAGNOSTIC_CONTRACT,
            "release": RELEASE_NAME,
            "run_id": run_id,
            "config_sha256": cfg_sha,
            "input_fingerprint_sha256": ds.input_fingerprint_sha256,
            "config": config,
            "source_lineage": {
                "h4_manifest_sha256": ds.input_audit["h4_artifacts"]["manifest_sha256"],
                "h5_inputs_manifest_sha256": ds.input_audit["h5_inputs"]["manifest_sha256"],
                "h5_predictions_manifest_sha256": (ds.input_audit.get("h5_predictions") or {}).get("manifest_sha256"),
                "stage3c_data_id": ds.input_audit["h5_inputs"]["data_id"],
                "comparison_parquet_status": ds.input_audit["comparison_parquet"].get("status"),
                "comparison_parquet_sha256": ds.input_audit["comparison_parquet"].get("sha256"),
                "weather_v2_selected_root": ds.input_audit["weather_v2"]["resolution"].get("selected_root"),
            },
            "population": ds.input_audit["population"],
            "schema_and_units": {
                "residual_unit": "minutes",
                "duration_unit": "minutes",
                "delay_unit": "minutes",
                "temperature_unit": "degC",
                "humidity_unit": "percent",
                "wind_unit": "km/h",
                "visibility_unit": "metres",
                "rate_unit": "fraction [0,1] (differences in percentage points)",
                "csv_schemas": {
                    "coverage.csv": list(coverage_df.columns),
                    "residual_groups.csv": list(residual_groups_df.columns),
                    "matched_contrasts.csv": list(matched_df.columns),
                    "daily_sensitivity.csv": list(daily_df.columns),
                },
            },
            "files": file_entries,
            "versions": collect_versions(),
            "timing": summary_payload["timing"],
            "resources": summary_payload["resources"],
        }
        write_json_strict(staging_dir / "manifest.json", manifest_payload)

        atomic_publish_dir(staging_dir, output_dir)
        staging_dir = None
    finally:
        cleanup_temp_dir(staging_dir)

    zip_info = None
    if create_review_zip:
        zip_path = out_base / f"{run_id}_review.zip"
        zip_info = build_and_verify_review_zip(
            experiment_dir=SCRIPT_DIR,
            run_output_dir=output_dir,
            zip_path=zip_path,
        )

    return {
        "status": manifest_payload["status"],
        "output_dir": str(output_dir),
        "manifest": manifest_payload,
        "summary": summary_payload,
        "review_zip": zip_info,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Neon offline weather residuals diagnostic for frozen H4_s1_k10 on V2.2 validation."
    )
    p.add_argument("--repo-root", type=Path, default=_default_repo_root(), help="Path to tasshhh/AWS-Winter-Hack root")
    p.add_argument("--run-id", type=str, default=DEFAULT_RUN_ID, help="Run ID under local/<run-id>/")
    p.add_argument("--output-base-dir", type=Path, default=None, help="Override base dir (default: ./local)")
    p.add_argument("--h4-dir", type=Path, default=None, help="Override frozen H4 artifacts dir")
    p.add_argument("--h5-inputs-dir", type=Path, default=None, help="Override H5 inputs dir")
    p.add_argument("--h5-predictions-dir", type=Path, default=None, help="Override H5 predictions dir")
    p.add_argument("--targets-dir", type=Path, default=None, help="Override V2.2 validation targets dir")
    p.add_argument("--weather-root", type=Path, default=None, help="Override weather_v2_forecasts_20261219 root")
    p.add_argument("--comparison-path", type=Path, default=None, help="Override Stage 3C comparison.parquet")
    p.add_argument("--mode", choices=("production", "fixture"), default="production")
    p.add_argument("--no-zip", action="store_true", help="Skip review ZIP creation")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    result = run_diagnostic(
        repo_root=args.repo_root,
        run_id=args.run_id,
        output_base_dir=args.output_base_dir,
        h4_dir=args.h4_dir,
        h5_inputs_dir=args.h5_inputs_dir,
        h5_predictions_dir=args.h5_predictions_dir,
        targets_dir=args.targets_dir,
        weather_root=args.weather_root,
        comparison_path=args.comparison_path,
        mode=args.mode,
        create_review_zip=not args.no_zip,
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "output_dir": result["output_dir"],
                "review_zip": result.get("review_zip"),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
