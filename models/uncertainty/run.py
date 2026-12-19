"""CLI runner for the Fog Mode H6 preliminary uncertainty experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Sequence

from models.uncertainty.config import (
    DEFAULT_BUNDLE_ZIP_PATH,
    DEFAULT_COMPARISON_PARQUET,
    DEFAULT_H4_MANIFEST_PATH,
    DEFAULT_MC_SEED,
    DEFAULT_MC_SIMULATIONS,
    DEFAULT_MIN_BUCKET_JOURNEYS,
    DEFAULT_MIN_BUCKET_SAMPLES,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_TEMPORAL_CUTOFF_IST,
    UNCERTAINTY_ROOT,
    UncertaintyExperimentConfig,
)
from models.uncertainty.evaluation import (
    evaluate_deadline_probabilities,
    evaluate_prediction_intervals,
    run_monte_carlo_demonstration,
)
from models.uncertainty.inputs import load_and_audit_validation_inputs
from models.uncertainty.models import (
    EmpiricalDurationModel,
    GaussianBaselineModel,
    load_calibrated_u1,
)
from models.uncertainty.reporting import (
    build_uncertainty_report,
    generate_plots,
    package_results_zip,
    write_manifest,
)


def run_experiment(config: UncertaintyExperimentConfig) -> dict[str, object]:
    """Execute Stages A, B, C, reporting, and compact ZIP packaging end to end."""
    t0 = time.perf_counter()
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("[Stage A] Verifying read-only inputs, joining by int64 sample_id, and splitting chronologically...")
    df, split_result, audit = load_and_audit_validation_inputs(config)

    cal_df = df.loc[split_result.calibration_mask].reset_index(drop=True)
    eval_df = df.loc[split_result.evaluation_mask].reset_index(drop=True)
    print(
        f"[Stage A] Verified {len(df):,} pairs | "
        f"Calibration: {len(cal_df):,} pairs ({audit['temporal_split']['calibration']['journeys']:,} journeys) | "
        f"Evaluation: {len(eval_df):,} pairs ({audit['temporal_split']['evaluation']['journeys']:,} journeys) | "
        f"Excluded: {audit['temporal_split']['excluded']['pairs']:,} pairs ({audit['temporal_split']['excluded']['journeys']:,} journeys)"
    )

    print("[Stage B] Calibrating U1 empirical distributions strictly on calibration cohort & initializing U0...")
    u0 = GaussianBaselineModel()
    u1 = EmpiricalDurationModel.fit(
        residuals=cal_df["residual_min"],
        scheduled_durations_min=cal_df["scheduled_segment_duration_min"],
        journey_ids=cal_df["journey_id"],
        min_bucket_samples=config.min_bucket_samples,
        min_bucket_journeys=config.min_bucket_journeys,
        metadata={
            "point_model": config.model_name,
            "calibration_cutoff_ist": config.temporal_cutoff_ist,
            "calibration_pairs": int(len(cal_df)),
            "calibration_journeys": int(audit["temporal_split"]["calibration"]["journeys"]),
        },
    )
    # Persist calibrated distributions locally (gitignored) and verify round-trip loading.
    saved_u1 = u1.save(output_dir / "calibrated_u1")
    u1_reloaded = load_calibrated_u1(output_dir / "calibrated_u1")

    residual_summary = u1_reloaded.summary_dataframe()

    print("[Stage C] Evaluating prediction intervals, deadline-exceedance probabilities, and Monte Carlo on evaluation cohort...")
    interval_eval = evaluate_prediction_intervals(eval_df, u0, u1_reloaded)
    prob_eval = evaluate_deadline_probabilities(eval_df, u0, u1_reloaded)
    mc_df = run_monte_carlo_demonstration(
        u1_reloaded,
        n_simulations=config.mc_simulations,
        seed=config.mc_seed,
    )

    # Write lightweight outputs.
    input_audit_path = output_dir / "input_audit.json"
    residual_summary_path = output_dir / "residual_summary.csv"
    interval_eval_path = output_dir / "interval_evaluation.csv"
    prob_eval_path = output_dir / "probability_evaluation.csv"
    mc_path = output_dir / "monte_carlo_comparison.csv"
    report_path = output_dir / "uncertainty_report.md"

    with input_audit_path.open("w", encoding="utf-8") as fh:
        json.dump(audit, fh, indent=2)
    residual_summary.to_csv(residual_summary_path, index=False)
    interval_eval.to_csv(interval_eval_path, index=False)
    prob_eval.to_csv(prob_eval_path, index=False)
    mc_df.to_csv(mc_path, index=False)

    plot_paths: list[Path] = []
    if config.generate_plots:
        print("[Reporting] Generating diagnostic plots...")
        plot_paths = generate_plots(residual_summary, interval_eval, prob_eval, output_dir)

    elapsed = time.perf_counter() - t0
    report_md = build_uncertainty_report(
        audit=audit,
        residual_summary=residual_summary,
        interval_eval=interval_eval,
        prob_eval=prob_eval,
        mc_df=mc_df,
        min_bucket_samples=config.min_bucket_samples,
        min_bucket_journeys=config.min_bucket_journeys,
        execution_seconds=elapsed,
    )
    report_path.write_text(report_md, encoding="utf-8")

    bundle_files = [
        input_audit_path,
        residual_summary_path,
        interval_eval_path,
        prob_eval_path,
        mc_path,
        report_path,
        *plot_paths,
    ]
    config_dict = {
        "experiment_id": config.experiment_id,
        "model_name": config.model_name,
        "prediction_column": config.prediction_column,
        "temporal_cutoff_ist": config.temporal_cutoff_ist,
        "min_bucket_samples": config.min_bucket_samples,
        "min_bucket_journeys": config.min_bucket_journeys,
        "mc_simulations": config.mc_simulations,
        "mc_seed": config.mc_seed,
        "calibrated_u1_local_arrays": str(saved_u1["arrays"]),
        "calibrated_u1_local_metadata": str(saved_u1["metadata"]),
    }
    manifest_path = write_manifest(
        output_dir=output_dir,
        audit=audit,
        bundle_files=bundle_files,
        execution_seconds=elapsed,
        config_dict=config_dict,
    )

    readme_path = UNCERTAINTY_ROOT / "README.md"
    bundle_rel = [
        str(p.relative_to(output_dir)).replace("\\", "/")
        for p in [*bundle_files, manifest_path]
    ]
    zip_path = package_results_zip(
        output_dir=output_dir,
        zip_path=Path(config.bundle_zip_path),
        readme_source=readme_path,
        bundle_relative_paths=bundle_rel,
    )
    total_elapsed = time.perf_counter() - t0
    print(f"[Done] Finished in {total_elapsed:.2f}s. Output dir: {output_dir}")
    print(f"[Done] Compact results ZIP: {zip_path} ({zip_path.stat().st_size:,} bytes)")

    return {
        "audit": audit,
        "residual_summary": residual_summary,
        "interval_eval": interval_eval,
        "prob_eval": prob_eval,
        "mc_df": mc_df,
        "output_dir": output_dir,
        "zip_path": zip_path,
        "execution_seconds": total_elapsed,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Fog Mode H6 preliminary uncertainty experiment (U0 vs U1)."
    )
    parser.add_argument(
        "--comparison-parquet",
        type=Path,
        default=DEFAULT_COMPARISON_PARQUET,
        help="Path to validation comparison.parquet (default: g1_g4_v1/comparison.parquet).",
    )
    parser.add_argument(
        "--prediction-column",
        type=str,
        default="H4_s1_k10_predicted_delay_min",
        help="Prediction column in comparison.parquet.",
    )
    parser.add_argument(
        "--h4-manifest",
        type=Path,
        default=DEFAULT_H4_MANIFEST_PATH,
        help="Path to H4 model manifest.json.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Gitignored local directory for outputs.",
    )
    parser.add_argument(
        "--bundle-zip",
        type=Path,
        default=DEFAULT_BUNDLE_ZIP_PATH,
        help="Path for compact review ZIP bundle.",
    )
    parser.add_argument(
        "--cutoff-ist",
        type=str,
        default=DEFAULT_TEMPORAL_CUTOFF_IST,
        help="IST chronological cutoff separating calibration and evaluation journeys.",
    )
    parser.add_argument(
        "--min-bucket-samples",
        type=int,
        default=DEFAULT_MIN_BUCKET_SAMPLES,
        help="Minimum calibration pairs required per bucket before pooled fallback.",
    )
    parser.add_argument(
        "--min-bucket-journeys",
        type=int,
        default=DEFAULT_MIN_BUCKET_JOURNEYS,
        help="Minimum distinct calibration journeys required per bucket before pooled fallback.",
    )
    parser.add_argument(
        "--mc-simulations",
        type=int,
        default=DEFAULT_MC_SIMULATIONS,
        help="Monte Carlo draws per duration bucket.",
    )
    parser.add_argument(
        "--mc-seed",
        type=int,
        default=DEFAULT_MC_SEED,
        help="Random seed for Monte Carlo demonstration.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip matplotlib plot generation.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config = UncertaintyExperimentConfig(
        comparison_parquet=args.comparison_parquet,
        prediction_column=args.prediction_column,
        h4_manifest_path=args.h4_manifest,
        output_dir=args.output_dir,
        bundle_zip_path=args.bundle_zip,
        temporal_cutoff_ist=args.cutoff_ist,
        min_bucket_samples=args.min_bucket_samples,
        min_bucket_journeys=args.min_bucket_journeys,
        mc_simulations=args.mc_simulations,
        mc_seed=args.mc_seed,
        generate_plots=not args.no_plots,
    )
    run_experiment(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
