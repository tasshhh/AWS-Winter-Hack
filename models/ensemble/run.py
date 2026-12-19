"""CLI entry point for Fog Mode Stage 3C Supplementary Ensemble Investigation (H4 + G1 + G4).

Examples (run from repository root):
    py -m models.ensemble.run --preflight
    py -m models.ensemble.run --mode quick
    py -m models.ensemble.run --mode fixed
    py -m models.ensemble.run --mode full --weight-step 0.05 --bootstrap 1000 --seed 42
    py -m models.ensemble.run --package-zip models/ensemble/local/evaluation/h4_g1_g4_v1
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from models.ensemble.blends import (
    PREDEFINED_ENSEMBLES,
    compute_linear_blend,
    evaluate_predefined_ensembles,
    predict_predefined_ensemble,
    run_convex_weight_search,
)
from models.ensemble.bootstrap import (
    BootstrapCandidateSpec,
    build_bootstrap_spec_from_predictions,
    compute_paired_journey_bootstrap_batch,
)
from models.ensemble.config import (
    BASE_MODELS,
    DEFAULT_BOOTSTRAP_REPLICATES,
    DEFAULT_BOOTSTRAP_SEED,
    DEFAULT_EVALUATION_DIR,
    DEFAULT_EXPERIMENT_ID,
    DEFAULT_GB_LOCAL_ROOT,
    DEFAULT_HISTORICAL_ROOT,
    DEFAULT_TEMPORAL_CUTOFF_IST,
    DEFAULT_V22_RELEASE_ROOT,
    DEFAULT_WEIGHT_STEP,
    EnsembleConfig,
    classify_practical_gain_band,
)
from models.ensemble.correlations import compute_error_correlations
from models.ensemble.diagnostics import (
    build_subgroup_definitions,
    compute_complementarity,
    compute_oracle_diagnostics,
    compute_service_regressions,
    compute_subgroup_metrics,
    run_temporal_robustness,
)
from models.ensemble.inputs import load_and_validate_inputs
from models.ensemble.metrics import attach_reference_comparisons, compute_full_metrics
from models.ensemble.reporting import (
    check_output_dir_safe,
    package_results_zip,
    publish_outputs_atomically,
)


def _log(message: str) -> None:
    print(f"[ensemble] {message}", flush=True)


def _build_practical_decision_table(
    leaderboard: pd.DataFrame,
    subgroup_df: pd.DataFrame,
    service_reg_df: pd.DataFrame,
) -> pd.DataFrame:
    """Assemble Section 18 practical significance & operational decision summary."""
    sev_map: dict[str, float] = {}
    long_map: dict[str, float] = {}
    if subgroup_df is not None and not subgroup_df.empty:
        sev = subgroup_df.loc[
            (subgroup_df["dimension"] == "severe_delay_ge_120")
            & (subgroup_df["bin"] == "delay_ge_120")
        ]
        for _, r in sev.iterrows():
            sev_map[str(r["candidate_id"])] = float(r["gain_vs_h4_sec"])
        lng = subgroup_df.loc[
            (subgroup_df["dimension"] == "long_duration_ge_240")
            & (subgroup_df["bin"] == "duration_ge_240")
        ]
        for _, r in lng.iterrows():
            long_map[str(r["candidate_id"])] = float(r["gain_vs_h4_sec"])

    reg_map: dict[str, dict[str, Any]] = {}
    if service_reg_df is not None and not service_reg_df.empty:
        for _, r in service_reg_df.iterrows():
            reg_map[str(r["candidate_id"])] = {
                "recovered_all": int(r["recovered_of_h4_regressed_all"]),
                "new_reg_all": int(r["new_regressions_vs_m0_all"]),
                "deteriorated_vs_h4": int(r["services_deteriorated_vs_h4_all"]),
            }

    artifact_reqs = {
        "M0": "None (carry-forward only)",
        "H4_s1_k10": "Frozen H4 lookup tables only (5 small Parquet files, ~8 MB)",
        "g1_v1": "1 CatBoost binary (G1 model.cbm)",
        "g4_v1": "1 CatBoost binary (G4 model.cbm)",
        "E1": "H4 lookup tables + G1 CatBoost model.cbm",
        "E2": "H4 lookup tables + G4 CatBoost model.cbm",
        "E3": "G1 + G4 CatBoost model.cbm binaries",
        "E9": "H4 lookup tables + G1 CatBoost model.cbm",
        "E10": "H4 lookup tables + G4 CatBoost model.cbm",
    }

    rows: list[dict[str, Any]] = []
    for _, r in leaderboard.iterrows():
        cid = str(r["candidate_id"])
        if cid == "M0":
            continue
        gain_min = float(r["gain_vs_h4_min"])
        gain_sec = float(r["gain_vs_h4_sec"])
        reqs = artifact_reqs.get(cid, "H4 lookup tables + G1 & G4 CatBoost model.cbm binaries")
        if cid == "H4_s1_k10":
            pref_note = "Incumbent baseline (simplest operational footprint)"
        elif gain_min <= 0.0:
            pref_note = "H4 alone remains preferable (no overall pair MAE gain)"
        elif gain_min < 0.10:
            pref_note = "H4 alone likely preferable (<6s overall gain; inspect severe/tail subgroups before adding CatBoost artifacts)"
        elif gain_min < 0.25:
            pref_note = "Borderline (6-15s gain); weigh against CatBoost inference & deployment complexity"
        else:
            pref_note = "Candidate worth further review (>=15s gain); verify temporal stability, bootstrap CI, and regressions"

        reg_info = reg_map.get(cid, {})
        rows.append(
            {
                "candidate_id": cid,
                "category": str(r["category"]),
                "is_exploratory_tuned": bool(r["is_exploratory_tuned"]),
                "pair_gain_vs_h4_sec": gain_sec,
                "journey_gain_vs_h4_sec": float(r["journey_gain_vs_h4_sec"]),
                "train_gain_vs_h4_sec": float(r["train_gain_vs_h4_sec"]),
                "p90_gain_vs_h4_min": float(r["p90_gain_vs_h4_min"]),
                "p95_gain_vs_h4_min": float(r["p95_gain_vs_h4_min"]),
                "practical_gain_band": classify_practical_gain_band(gain_min),
                "severe_delay_ge120_gain_sec": sev_map.get(cid),
                "long_duration_ge240_gain_sec": long_map.get(cid),
                "recovered_h4_regressions": reg_info.get("recovered_all"),
                "new_regressions_vs_m0": reg_info.get("new_reg_all"),
                "services_deteriorated_vs_h4": reg_info.get("deteriorated_vs_h4"),
                "additional_artifact_requirements": reqs,
                "operational_assessment": pref_note,
            }
        )
    return pd.DataFrame(rows)


def run_ensemble_experiment(
    config: EnsembleConfig,
    *,
    allow_overwrite: bool = False,
) -> Path | dict[str, Any]:
    """Execute the configured Stage 3C ensemble investigation pipeline."""
    t0 = time.perf_counter()

    if config.mode == "preflight":
        _log("Running preflight integrity verification...")
        loaded = load_and_validate_inputs(config, load_enrichment=True)
        elapsed = time.perf_counter() - t0
        pop = loaded.audit["comparison_schema"]["population"]
        _log(
            f"Preflight PASSED in {elapsed:.2f}s "
            f"(pairs={pop['pairs']:,}, journeys={pop['journeys']:,}, trains={pop['trains']:,}, "
            f"temporal_ready={loaded.temporal_columns_available})."
        )
        return loaded.audit

    out_dir = config.resolved_output_dir()
    # Fail fast BEFORE doing heavy computation if target output dir already has completed results.
    check_output_dir_safe(out_dir, allow_overwrite=allow_overwrite)

    need_enrichment = config.run_subgroups or config.run_temporal_robustness or config.run_service_regressions
    _log(f"Stage 1/8: Loading and verifying Stage 3C comparison inputs (mode={config.mode})...")
    loaded = load_and_validate_inputs(config, load_enrichment=need_enrichment)
    df = loaded.df
    gidx = loaded.group_index

    actual = df["actual_delay_min"].to_numpy(dtype=np.float64)
    m0 = df["M0_predicted_delay_min"].to_numpy(dtype=np.float64)
    h4 = df["H4_s1_k10_predicted_delay_min"].to_numpy(dtype=np.float64)
    g1 = df["g1_v1"].to_numpy(dtype=np.float64)
    g4 = df["g4_v1"].to_numpy(dtype=np.float64)
    journey_ids = df["journey_id"].to_numpy(dtype=np.int64)
    train_nos = df["train_no"].astype(str).to_numpy(dtype=object)

    base_preds = {"H4_s1_k10": h4, "g1_v1": g1, "g4_v1": g4}

    # Build subgroup masks early so Experiment A can also report key subgroup correlations.
    subgroup_dims, subgroup_unavailable = build_subgroup_definitions(df, gidx)
    corr_subgroups: dict[str, dict[str, np.ndarray]] = {}
    if config.run_subgroups:
        corr_dims = {"train_category", "severe_delay_ge_120", "long_duration_ge_240", "zero_historical_support"}
        for dim, labels, ordered_bins in subgroup_dims:
            if dim in corr_dims:
                corr_subgroups[dim] = {str(b): (labels == b) for b in ordered_bins if np.any(labels == b)}

    _log("Stage 2/8: Experiment A (residual correlations & prediction disagreement)...")
    corr_bundle = compute_error_correlations(
        actual,
        base_preds,
        model_order=BASE_MODELS,
        subgroup_slices=corr_subgroups if corr_subgroups else None,
        journey_ids=journey_ids,
    )

    _log("Stage 3/8: Experiment B (complementarity & error cancellation)...")
    comp_df, three_way = compute_complementarity(actual, base_preds, model_order=BASE_MODELS)

    _log("Stage 4/8: Experiment C (predefined ensembles E1-E10)...")
    fixed_df = evaluate_predefined_ensembles(actual, m0, h4, g1, g4, group_index=gidx)

    # Materialise predefined predictions only when needed for downstream diagnostics.
    predefined_preds: dict[str, np.ndarray] = {
        spec.candidate_id: predict_predefined_ensemble(spec, h4, g1, g4)
        for spec in PREDEFINED_ENSEMBLES
    }

    # Experiment D: Optional convex weight search.
    ws_grid_df: pd.DataFrame | None = None
    ws_top10_df: pd.DataFrame | None = None
    ws_summary: dict[str, Any] | None = None
    exploratory_candidates: dict[str, tuple[str, np.ndarray, tuple[float, float, float]]] = {}
    leaderboard_rows: list[dict[str, Any]] = fixed_df.to_dict(orient="records")

    if config.run_weight_search:
        _log(f"Stage 5/8: Experiment D (exploratory convex weight search, step={config.weight_step})...")
        ws_res = run_convex_weight_search(
            actual,
            h4,
            g1,
            g4,
            group_index=gidx,
            step=config.weight_step,
            progress_callback=lambda done, tot: _log(f"  weight search progress: {done}/{tot}"),
        )
        ws_grid_df = ws_res.grid_df
        ws_top10_df = ws_res.top10_df
        ws_summary = {
            "step": ws_res.step,
            "grid_n": ws_res.grid_n,
            "n_combinations": ws_res.n_combinations,
            "best_by_pair_mae": ws_res.best_by_pair_mae,
            "best_by_journey_mae": ws_res.best_by_journey_mae,
            "best_by_train_mae": ws_res.best_by_train_mae,
            "best_by_p90_ae": ws_res.best_by_p90_ae,
            "indistinguishable_from_h4": ws_res.indistinguishable_from_h4,
            "indistinguishable_note": ws_res.indistinguishable_note,
        }

        # Shortlist distinct exploratory optima (pair-MAE and journey-MAE) for full evaluation.
        shortlist_specs = [
            ("OPT_PAIR_TUNED", ws_res.best_by_pair_mae, "Validation-tuned Pair-MAE optimum"),
            ("OPT_JOURNEY_TUNED", ws_res.best_by_journey_mae, "Validation-tuned Journey-MAE optimum"),
        ]
        seen_weights: set[tuple[int, int, int]] = set()
        for opt_id, opt_row, desc in shortlist_specs:
            key = (int(opt_row["grid_i_H4"]), int(opt_row["grid_i_G1"]), int(opt_row["grid_i_G4"]))
            if key in seen_weights:
                continue
            seen_weights.add(key)
            wh, w1, w4 = float(opt_row["w_H4"]), float(opt_row["w_G1"]), float(opt_row["w_G4"])
            opt_pred = compute_linear_blend(h4, g1, g4, wh, w1, w4)
            exploratory_candidates[opt_id] = (
                f"{desc} ({wh:.2f} H4 + {w1:.2f} G1 + {w4:.2f} G4)",
                opt_pred,
                (wh, w1, w4),
            )
            full_m = compute_full_metrics(actual, opt_pred, group_index=gidx)
            leaderboard_rows.append(
                {
                    "candidate_id": opt_id,
                    "category": "exploratory_tuned",
                    "label": exploratory_candidates[opt_id][0],
                    "is_exploratory_tuned": True,
                    "w_H4": wh,
                    "w_G1": w1,
                    "w_G4": w4,
                    **full_m,
                }
            )
    else:
        _log("Stage 5/8: Experiment D (weight search) skipped.")

    # Rebuild unified ranked leaderboard across individual, predefined, and shortlisted exploratory rows.
    # Strip derived columns before recomputing clean reference comparisons.
    base_metric_cols = {
        "candidate_id",
        "category",
        "label",
        "is_exploratory_tuned",
        "w_H4",
        "w_G1",
        "w_G4",
        "pair_count",
        "journey_count",
        "train_count",
        "pair_mae",
        "journey_mae",
        "train_mae",
        "rmse",
        "bias",
        "p50_ae",
        "p90_ae",
        "p95_ae",
        "p99_ae",
        "within_5_min",
        "within_10_min",
        "within_15_min",
        "within_30_min",
        "within_5_min_pct",
        "within_10_min_pct",
        "within_15_min_pct",
        "within_30_min_pct",
    }
    clean_rows = [{k: v for k, v in r.items() if k in base_metric_cols} for r in leaderboard_rows]
    leaderboard = attach_reference_comparisons(clean_rows)

    # Experiment E: Temporal robustness.
    if config.run_temporal_robustness:
        _log("Stage 6/8: Experiment E (temporal robustness) & Experiment F (oracle diagnostics)...")
        temporal_df, temporal_meta = run_temporal_robustness(
            actual,
            h4,
            g1,
            g4,
            journey_ids=journey_ids,
            train_nos=train_nos,
            prediction_timestamps=df["prediction_timestamp_ist"] if "prediction_timestamp_ist" in df.columns else None,
            destination_reported_timestamps=(
                df["destination_reported_at_ist"] if "destination_reported_at_ist" in df.columns else None
            ),
            cutoff_ist=config.temporal_cutoff_ist,
            weight_step=config.weight_step,
        )
    else:
        _log("Stage 6/8: Experiment E skipped; running Experiment F (oracle diagnostics)...")
        temporal_meta = {"available": False, "reason": f"Skipped in mode={config.mode}"}
        temporal_df = pd.DataFrame([{"status": "skipped", "reason": temporal_meta["reason"]}])

    cand_pair_maes = {
        str(r["candidate_id"]): float(r["pair_mae"])
        for _, r in leaderboard.iterrows()
        if str(r["candidate_id"]) not in {"M0", "H4_s1_k10"}
    }
    oracle_df = compute_oracle_diagnostics(
        actual,
        h4,
        g1,
        g4,
        group_index=gidx,
        candidate_pair_maes=cand_pair_maes,
    )

    # Candidate map for Subgroup (G), Service Regressions (H), and Bootstrap (I).
    all_eval_preds: dict[str, np.ndarray] = {
        "M0": m0,
        "H4_s1_k10": h4,
        "g1_v1": g1,
        "g4_v1": g4,
        **predefined_preds,
        **{cid: val[1] for cid, val in exploratory_candidates.items()},
    }

    if config.run_subgroups:
        _log("Stage 7/8: Experiment G (subgroups) & Experiment H (service-level regressions)...")
        subgroup_df = compute_subgroup_metrics(
            actual,
            all_eval_preds,
            journey_ids=journey_ids,
            train_nos=train_nos,
            subgroup_dimensions=subgroup_dims,
        )
    else:
        subgroup_df = pd.DataFrame()

    if config.run_service_regressions:
        reg_cands = {k: v for k, v in all_eval_preds.items() if k not in {"M0", "H4_s1_k10"}}
        reg_bundle = compute_service_regressions(
            actual,
            m0,
            h4,
            reg_cands,
            group_index=gidx,
            train_categories=loaded.train_categories,
        )
        per_train_df = reg_bundle.per_train_df
        service_reg_df = reg_bundle.summary_df
        largest_changes_df = reg_bundle.largest_changes_df
    else:
        per_train_df = pd.DataFrame()
        service_reg_df = pd.DataFrame()
        largest_changes_df = pd.DataFrame()

    # Experiment I: Paired journey-clustered bootstrap.
    if config.run_bootstrap and config.bootstrap_replicates > 0:
        _log(
            f"Stage 8/8: Experiment I (paired journey bootstrap, replicates={config.bootstrap_replicates}, seed={config.seed})..."
        )
        boot_specs: list[BootstrapCandidateSpec] = []
        for _, r in leaderboard.iterrows():
            cid = str(r["candidate_id"])
            if cid in {"M0", "H4_s1_k10"}:
                continue
            boot_specs.append(
                build_bootstrap_spec_from_predictions(
                    candidate_id=cid,
                    label=str(r["label"]),
                    actual=actual,
                    h4_pred=h4,
                    candidate_pred=all_eval_preds[cid],
                    group_index=gidx,
                    is_validation_tuned=bool(r["is_exploratory_tuned"]),
                )
            )
        bootstrap_df = compute_paired_journey_bootstrap_batch(
            boot_specs,
            gidx.journey_counts,
            n_replicates=config.bootstrap_replicates,
            seed=config.seed,
        )
    else:
        _log("Stage 8/8: Experiment I (bootstrap) skipped.")
        bootstrap_df = pd.DataFrame()

    practical_df = _build_practical_decision_table(leaderboard, subgroup_df, service_reg_df)
    elapsed = time.perf_counter() - t0

    config_dict = {
        "experiment_id": config.experiment_id,
        "mode": config.mode,
        "evaluation_dir": str(config.evaluation_dir),
        "run_weight_search": config.run_weight_search,
        "weight_step": config.weight_step,
        "run_temporal_robustness": config.run_temporal_robustness,
        "temporal_cutoff_ist": config.temporal_cutoff_ist,
        "run_subgroups": config.run_subgroups,
        "run_service_regressions": config.run_service_regressions,
        "run_bootstrap": config.run_bootstrap,
        "bootstrap_replicates": config.bootstrap_replicates,
        "seed": config.seed,
        "generate_plots": config.generate_plots,
    }

    _log(f"Publishing outputs atomically to {out_dir}...")
    final_path = publish_outputs_atomically(
        output_dir=out_dir,
        experiment_id=config.experiment_id,
        mode=config.mode,
        config_dict=config_dict,
        audit=loaded.audit,
        leaderboard=leaderboard,
        fixed_results=fixed_df,
        signed_pearson=corr_bundle.signed_pearson,
        signed_spearman=corr_bundle.signed_spearman,
        absolute_pearson=corr_bundle.absolute_pearson,
        absolute_spearman=corr_bundle.absolute_spearman,
        prediction_disagreement=corr_bundle.prediction_disagreement,
        subgroup_correlations=corr_bundle.subgroup_correlations,
        complementarity=comp_df,
        three_way=three_way,
        weight_search_df=ws_grid_df,
        weight_search_top10=ws_top10_df,
        weight_search_summary=ws_summary,
        temporal_df=temporal_df,
        temporal_meta=temporal_meta,
        oracle_df=oracle_df,
        subgroup_df=subgroup_df,
        subgroup_unavailable=subgroup_unavailable,
        per_train_df=per_train_df,
        service_reg_df=service_reg_df,
        largest_changes_df=largest_changes_df,
        bootstrap_df=bootstrap_df,
        practical_df=practical_df,
        runtime_sec=elapsed,
        seed=config.seed,
        generate_plots=config.generate_plots,
        allow_overwrite=allow_overwrite,
    )
    _log(f"Completed successfully in {elapsed:.2f}s. Output directory: {final_path}")
    return final_path


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="py -m models.ensemble.run",
        description="Fog Mode Stage 3C Supplementary Ensemble Investigation (H4 + G1 + G4)",
    )
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Run input integrity, hash, schema, and leaderboard reconciliation checks only.",
    )
    parser.add_argument(
        "--mode",
        choices=("quick", "fixed", "full"),
        default="full",
        help=(
            "Execution preset: 'quick' (Exp A, B, C, F only, no search/bootstrap/subgroups), "
            "'fixed' (Exp A, B, C, F, G, H, I without weight search/temporal search), "
            "'full' (all Experiments A–I)."
        ),
    )
    parser.add_argument(
        "--experiment-id",
        default=DEFAULT_EXPERIMENT_ID,
        help=f"Output folder name under models/ensemble/local/evaluation/ (default: {DEFAULT_EXPERIMENT_ID}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Explicit output directory (overrides --experiment-id).",
    )
    parser.add_argument(
        "--evaluation-dir",
        type=Path,
        default=DEFAULT_EVALUATION_DIR,
        help="Path to Stage 3C g1_g4_v1 evaluation directory containing comparison.parquet.",
    )
    parser.add_argument(
        "--gb-local-root",
        type=Path,
        default=DEFAULT_GB_LOCAL_ROOT,
        help="Path to models/gradient_boosting/local for training/inference manifest cross-checks.",
    )
    parser.add_argument(
        "--historical-root",
        type=Path,
        default=DEFAULT_HISTORICAL_ROOT,
        help="Path to models/historical for Stage 3B selected_config.json and frozen L1 support.",
    )
    parser.add_argument(
        "--v22-release-root",
        type=Path,
        default=DEFAULT_V22_RELEASE_ROOT,
        help="Path to V2.2/Release (validation context/targets only; test/quarantine never accessed).",
    )
    parser.add_argument(
        "--weight-step",
        type=float,
        default=DEFAULT_WEIGHT_STEP,
        help=f"Convex weight search grid increment (default: {DEFAULT_WEIGHT_STEP} -> 231 combinations).",
    )
    parser.add_argument(
        "--skip-weight-search",
        action="store_true",
        help="Disable Experiment D convex weight search even in full mode.",
    )
    parser.add_argument(
        "--skip-temporal",
        action="store_true",
        help="Disable Experiment E temporal robustness diagnostic.",
    )
    parser.add_argument(
        "--temporal-cutoff-ist",
        default=DEFAULT_TEMPORAL_CUTOFF_IST,
        help=f"IST boundary timestamp for Experiment E (default: {DEFAULT_TEMPORAL_CUTOFF_IST}).",
    )
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=DEFAULT_BOOTSTRAP_REPLICATES,
        help=f"Number of paired journey-clustered bootstrap replicates (0 disables; default: {DEFAULT_BOOTSTRAP_REPLICATES}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_BOOTSTRAP_SEED,
        help=f"Deterministic random seed for bootstrap resampling (default: {DEFAULT_BOOTSTRAP_SEED}).",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip PNG plot generation.",
    )
    parser.add_argument(
        "--package-zip",
        type=Path,
        default=None,
        help="Package an existing completed experiment output directory into a clean return ZIP and exit.",
    )
    parser.add_argument(
        "--zip-out",
        type=Path,
        default=None,
        help="Optional destination path for --package-zip.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)

    if args.package_zip is not None:
        zip_file = package_results_zip(args.package_zip, args.zip_out)
        _log(f"Packaged return bundle: {zip_file} ({zip_file.stat().st_size / 1024:.1f} KiB)")
        return 0

    if args.preflight:
        cfg = EnsembleConfig(
            experiment_id=args.experiment_id,
            mode="preflight",
            evaluation_dir=args.evaluation_dir,
            gb_local_root=args.gb_local_root,
            historical_root=args.historical_root,
            v22_release_root=args.v22_release_root,
            output_dir=args.output_dir,
        )
        run_ensemble_experiment(cfg)
        return 0

    mode = args.mode
    if mode == "quick":
        run_ws = False
        run_temp = False
        run_sub = False
        run_reg = False
        run_boot = False
    elif mode == "fixed":
        run_ws = False
        run_temp = False
        run_sub = True
        run_reg = True
        run_boot = args.bootstrap > 0
    else:  # full
        run_ws = not args.skip_weight_search
        run_temp = not args.skip_temporal
        run_sub = True
        run_reg = True
        run_boot = args.bootstrap > 0

    cfg = EnsembleConfig(
        experiment_id=args.experiment_id,
        mode=mode,
        evaluation_dir=args.evaluation_dir,
        gb_local_root=args.gb_local_root,
        historical_root=args.historical_root,
        v22_release_root=args.v22_release_root,
        output_dir=args.output_dir,
        run_weight_search=run_ws,
        weight_step=args.weight_step,
        run_temporal_robustness=run_temp,
        temporal_cutoff_ist=args.temporal_cutoff_ist,
        run_subgroups=run_sub,
        run_service_regressions=run_reg,
        run_bootstrap=run_boot,
        bootstrap_replicates=args.bootstrap,
        seed=args.seed,
        generate_plots=not args.no_plots,
    )
    run_ensemble_experiment(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
