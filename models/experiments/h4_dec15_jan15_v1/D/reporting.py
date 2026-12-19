"""Reporting, verdicts, frozen proposed test protocol, atomic ready-marker, and review ZIP."""

from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import shutil
import tempfile
from typing import Any, Mapping, Sequence
import zipfile

import numpy as np
import pandas as pd

from .config import (
    CONTRACT_VERSION,
    DEADLINE_MARGINS_MIN,
    EXPERIMENT_ID,
    FROZEN_H4_CONFIG_ID,
    FROZEN_H4_K,
    FROZEN_H4_MIN_SUPPORT,
    FROZEN_H4_VARIANT,
    INTERVAL_SPECS,
    MIN_BUCKET_JOURNEYS,
    MIN_BUCKET_SAMPLES,
    ORIGINAL_H4_MANIFEST_SHA256,
    RELEASE_NAME,
)
from .u1_model import sha256_file


def atomic_write_text(path: Path, text: str) -> None:
    """Write text via a temporary sibling file and atomic os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def compute_three_verdicts(
    *,
    integrity_passed: bool,
    integrity_issues: Sequence[str],
    interval_eval: pd.DataFrame,
    exceedance_eval: pd.DataFrame,
    long_segment_flags: Mapping[str, Any],
    continuity_result: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Produce separate verdicts for data integrity, empirical calibration, and deployment readiness."""
    # 1. Data integrity verdict
    data_integrity = {
        "verdict": "PASS" if (integrity_passed and not integrity_issues) else "FAIL",
        "issues": list(integrity_issues),
    }

    # 2. Empirical calibration verdict (strictly exploratory — never promotes automatically)
    u1_pw_ov = interval_eval[
        (interval_eval["model"] == "U1")
        & (interval_eval["weighting"] == "pair_weighted")
        & (interval_eval["scope"] == "overall")
    ]
    u0_pw_ov = interval_eval[
        (interval_eval["model"] == "U0")
        & (interval_eval["weighting"] == "pair_weighted")
        & (interval_eval["scope"] == "overall")
    ]
    u1_je_ov = interval_eval[
        (interval_eval["model"] == "U1")
        & (interval_eval["weighting"] == "journey_equal")
        & (interval_eval["scope"] == "overall")
    ]

    cal_concerns: list[str] = []
    if not u1_pw_ov.empty:
        max_cov_err = float(u1_pw_ov["abs_coverage_error"].max())
        if max_cov_err > 0.05:
            cal_concerns.append(
                f"Overall pair-weighted U1 interval |coverage_error| reaches {max_cov_err:.4f} (> 0.05)."
            )
    if not u1_je_ov.empty:
        max_je_cov_err = float(u1_je_ov["abs_coverage_error"].max())
        if max_je_cov_err > 0.05:
            cal_concerns.append(
                f"Overall journey-equal U1 interval |coverage_error| reaches {max_je_cov_err:.4f} (> 0.05)."
            )

    if not u1_pw_ov.empty and not u0_pw_ov.empty:
        u1_is_mean = float(u1_pw_ov["mean_interval_score"].mean())
        u0_is_mean = float(u0_pw_ov["mean_interval_score"].mean())
        if u1_is_mean >= u0_is_mean:
            cal_concerns.append(
                f"U1 mean overall interval score ({u1_is_mean:.2f}) did not improve over U0 ({u0_is_mean:.2f})."
            )

    u1_exc_pw = exceedance_eval[
        (exceedance_eval["model"] == "U1")
        & (exceedance_eval["weighting"] == "pair_weighted")
        & (exceedance_eval["scope"] == "overall")
    ]
    if not u1_exc_pw.empty:
        max_gap = float(u1_exc_pw["abs_gap"].max())
        if max_gap > 0.05:
            cal_concerns.append(
                f"Overall pair-weighted U1 exceedance |pred - obs| reaches {max_gap:.4f} (> 0.05)."
            )

    if long_segment_flags.get("any_long_segment_flagged"):
        flagged_labels = [
            b["duration_bucket"]
            for b in long_segment_flags.get("buckets", [])
            if b.get("flagged_underprediction")
        ]
        cal_concerns.append(
            f"Long-segment underprediction flagged on bucket(s): {', '.join(flagged_labels)}."
        )

    if continuity_result is not None and not continuity_result.get("within_tolerance", True):
        cal_concerns.append(
            f"Continuity check against original H4 central 80% coverage deviated "
            f"(observed={continuity_result.get('central_80_coverage')}, expected~0.7912)."
        )

    if not integrity_passed:
        cal_verdict = "FAIL"
    elif cal_concerns:
        cal_verdict = "CONCERNS_EXPLORATORY"
    else:
        cal_verdict = "PASS_EXPLORATORY"

    empirical_calibration = {
        "verdict": cal_verdict,
        "exploratory_only": True,
        "concerns": cal_concerns,
        "caveats": [
            "All January 2026 scores are exploratory: January was previously used to select H4_s1_k10 and diagnose errors.",
            "Replay Stage 1 evaluates U1 transfer across successive H4 fits (F1 -> F2) and cannot establish calibration of FINAL.",
            "Stage 2 final_u1 is fitted on surrogate past-only residuals from earlier fits (F1 original Dec H4 + F2 Dec7-Jan7 fit); there is no independent pre-Jan16 calibration sample for FINAL itself.",
            "Exceedance probabilities P(R > M) measure hypothetical residual thresholds only, never genuine railway connection-miss probabilities.",
        ],
    }

    # 3. Deployment readiness verdict (always HOLD before authorized official test evaluation)
    deployment_blockers = [
        "Official V2.2 test partition has not been accessed or evaluated (requires separate explicit authorization).",
        "No independent post-Jan15 out-of-sample verification exists for the FINAL H4 fit or its surrogate-calibrated final_u1.",
        "No production integration or automatic promotion is permitted under this research contract.",
    ]
    if data_integrity["verdict"] != "PASS":
        deployment_blockers.insert(0, "Data integrity verification failed.")
    if cal_concerns:
        deployment_blockers.append(
            "Unresolved exploratory calibration concerns (including temporal drift / long-segment behavior) remain open."
        )

    deployment_readiness = {
        "verdict": "HOLD_NOT_READY_FOR_PRODUCTION",
        "production_integration_permitted": False,
        "test_access_authorized": False,
        "blockers": deployment_blockers,
    }

    return {
        "data_integrity": data_integrity,
        "empirical_calibration": empirical_calibration,
        "deployment_readiness": deployment_readiness,
    }


def _df_to_markdown_table(df: pd.DataFrame, *, float_digits: int = 4) -> str:
    if df.empty:
        return "_No rows._"
    cols = list(df.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    lines = [header, sep]
    for _, row in df.iterrows():
        cells: list[str] = []
        for col in cols:
            val = row[col]
            if isinstance(val, (float, np.floating)):
                cells.append(f"{float(val):.{float_digits}f}" if np.isfinite(val) else "NaN")
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build_audit_report_markdown(
    *,
    run_id: str,
    verdicts: Mapping[str, Any],
    upstream_summary: Mapping[str, Any],
    model_identities: Mapping[str, Any],
    fold_audits: Mapping[str, Any],
    spotchecks: Sequence[Mapping[str, Any]],
    original_hashes_before: Mapping[str, Any],
    original_hashes_after: Mapping[str, Any],
    replay_u1_summary: pd.DataFrame,
    final_u1_summary: pd.DataFrame,
    interval_eval: pd.DataFrame,
    exceedance_eval: pd.DataFrame,
    point_diag: pd.DataFrame,
    long_segment_flags: Mapping[str, Any],
    continuity_result: Mapping[str, Any] | None,
    timings: Mapping[str, Any],
) -> str:
    """Render comprehensive independent release audit and H6 calibration report."""
    lines: list[str] = [
        f"# Agent D — H6 Calibration and Independent Release Audit ({EXPERIMENT_ID})",
        "",
        f"- **Run ID:** `{run_id}`",
        f"- **Contract:** `{CONTRACT_VERSION}` (`{RELEASE_NAME}`, permitted splits `train` & `validation` only)",
        f"- **Frozen H4 Design:** `{FROZEN_H4_CONFIG_ID}` (`variant={FROZEN_H4_VARIANT}`, `min_support={FROZEN_H4_MIN_SUPPORT}`, `k={FROZEN_H4_K}`)",
        "- **Residual Convention:** `residual_min = actual_delay_min - predicted_delay_min` (positive = arrived later than predicted)",
        "- **Priority Input Policy:** Priority is never used as an input.",
        "",
        "## 1. Independent Verdicts",
        "",
        f"- **Data Integrity:** `{verdicts['data_integrity']['verdict']}`",
        f"- **Empirical Calibration (Exploratory):** `{verdicts['empirical_calibration']['verdict']}`",
        f"- **Deployment Readiness:** `{verdicts['deployment_readiness']['verdict']}`",
        "",
    ]

    if verdicts["data_integrity"]["issues"]:
        lines.append("### Data Integrity Issues")
        for item in verdicts["data_integrity"]["issues"]:
            lines.append(f"- {item}")
        lines.append("")

    if verdicts["empirical_calibration"]["concerns"]:
        lines.append("### Exploratory Calibration Concerns")
        for item in verdicts["empirical_calibration"]["concerns"]:
            lines.append(f"- {item}")
        lines.append("")

    lines.append("### Mandatory Scientific Caveats")
    for item in verdicts["empirical_calibration"]["caveats"]:
        lines.append(f"- {item}")
    lines.append("")

    lines.append("### Deployment Readiness Blockers")
    for item in verdicts["deployment_readiness"]["blockers"]:
        lines.append(f"- {item}")
    lines.append("")

    lines.extend(
        [
            "## 2. Provenance, Model Identities & Immutability",
            "",
            f"- **Original December H4 manifest SHA-256:** `{model_identities.get('original_h4_manifest_sha256')}`",
            f"- **F1 scoring model manifest SHA-256:** `{model_identities.get('f1_model_manifest_sha256')}`",
            f"- **F2 fresh fit manifest SHA-256:** `{model_identities.get('f2_model_manifest_sha256')}`",
            f"- **FINAL fresh fit manifest SHA-256:** `{model_identities.get('final_model_manifest_sha256')}`",
            f"- **Original H4/H6 artifacts intact before run:** `{original_hashes_before.get('all_match')}`",
            f"- **Original H4/H6 artifacts intact after run:** `{original_hashes_after.get('all_match')}`",
            f"- **Upstream markers verified:** `{len(upstream_summary.get('markers', []))}`",
            "",
            "### Fold & Combined Cohort Audit Summary",
            "",
            "```json",
            json.dumps(fold_audits, indent=2, sort_keys=True),
            "```",
            "",
            "### Canonical H4_s1_k10 Random Spot-Checks",
            "",
            "```json",
            json.dumps(list(spotchecks), indent=2, sort_keys=True),
            "```",
            "",
        ]
    )

    lines.extend(
        [
            "## 3. Stage 1 — Chronological Replay Calibration (`early = oof[F1]` -> `later = oof[F2]`)",
            "",
            "Replay U1 is fitted strictly on `oof[F1]` (all `destination_reported_at_ist < 2026-01-08T00:00:00+05:30`) and evaluated frozen alongside U0 (`Normal(0, 30)`) on `oof[F2]` against F2 point predictions only.",
            "",
            "### Replay U1 Calibration Residual Summary (`oof[F1]`)",
            "",
            _df_to_markdown_table(
                replay_u1_summary[
                    [
                        "duration_bucket",
                        "raw_n_samples",
                        "raw_n_journeys",
                        "used_pooled_fallback",
                        "mean_min",
                        "median_min",
                        "std_min",
                        "q05_min",
                        "q10_min",
                        "q90_min",
                        "q95_min",
                    ]
                ],
                float_digits=3,
            ),
            "",
            "### Overall Interval Comparison (Pair-Weighted vs Journey-Equal on `oof[F2]`)",
            "",
            _df_to_markdown_table(
                interval_eval[interval_eval["scope"] == "overall"][
                    [
                        "interval_name",
                        "model",
                        "weighting",
                        "nominal_coverage",
                        "empirical_coverage",
                        "coverage_error",
                        "lower_tail_miss_rate",
                        "upper_tail_miss_rate",
                        "mean_width_min",
                        "mean_interval_score",
                    ]
                ],
                float_digits=4,
            ),
            "",
            "### Overall Exceedance Probability Comparison (`P(R > M)`, Pair-Weighted vs Journey-Equal on `oof[F2]`)",
            "",
            _df_to_markdown_table(
                exceedance_eval[exceedance_eval["scope"] == "overall"][
                    [
                        "margin_min",
                        "model",
                        "weighting",
                        "mean_predicted_prob",
                        "observed_frequency",
                        "predicted_minus_observed_gap",
                        "brier_score",
                    ]
                ],
                float_digits=4,
            ),
            "",
            "### Duration-Bucket Point & U1 Central-80/90 Summary (Pair-Weighted on `oof[F2]`)",
            "",
            _df_to_markdown_table(
                point_diag[point_diag["scope"] == "duration_bucket"][
                    [
                        "slice_label",
                        "n_samples",
                        "n_journeys",
                        "pair_mae_min",
                        "journey_mae_min",
                        "pair_bias_min",
                        "journey_bias_min",
                        "pair_p90_ae_min",
                    ]
                ],
                float_digits=3,
            ),
            "",
            "### Long-Segment Underprediction Audit (`[240, 480)` and `[480, +inf)`)",
            "",
            "```json",
            json.dumps(long_segment_flags, indent=2, sort_keys=True),
            "```",
            "",
        ]
    )

    lines.extend(["## 4. Continuity & Two-Tail Shift Diagnostic (Original H4 vs Fresh F2 Replay on Identical F2 IDs)", ""])
    if continuity_result is not None:
        lines.extend(
            [
                "```json",
                json.dumps(continuity_result, indent=2, sort_keys=True),
                "```",
                "",
                "### Two-Tail Asymmetry & Replay U1 Assessment",
                "",
                "- Severe errors (`|residual| > 30 min`) are evaluated separately for the **upper tail** (underprediction: `residual > +30`, train arrived >30 min later than predicted) and **lower tail** (overprediction: `residual < -30`, train arrived >30 min earlier than predicted).",
                "- Because Replay U1 is calibrated strictly on F1 residuals (generated by original December H4), any shift in F2's error distribution caused by the fresh F2 point model (reduced severe underprediction but increased severe overprediction) manifests directly as asymmetric lower-tail vs upper-tail miss rates and opposite-sign exceedance gaps on negative vs positive margins.",
                "- Continuity reproduction (~79.12% central 80% coverage) checks parity with the original December H4 workflow on identical F2 IDs; fresh F2 replay evaluates transfer across successive H4 fits and is kept strictly separate from original-H4 residuals.",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "_Original comparison reference parquet was not available locally; continuity check skipped._",
                "",
            ]
        )

    lines.extend(
        [
            "## 5. Stage 2 — Final H6 Research Candidate (`final_u1` Bound to FINAL H4)",
            "",
            "- **Calibration Cohort:** `concatenate(oof[F1], oof[F2])` with all labels verified strictly before `2026-01-16T00:00:00+05:30`, unique `sample_id`s, zero crossers, and zero FINAL in-sample training errors.",
            f"- **Intended Point Model Binding:** FINAL H4 (`{model_identities.get('final_model_manifest_sha256')}`).",
            f"- **Actual Source Fit Hashes Generating Residuals:** `F1={model_identities.get('f1_model_manifest_sha256')}`, `F2={model_identities.get('f2_model_manifest_sha256')}`.",
            "- **Surrogate Calibration Limitation:** `final_u1` is NOT scored on its own fitting rows as evidence of accuracy. Because its residuals come from earlier replay fits rather than FINAL itself, it is a surrogate calibration candidate with no independent pre-Jan16 validation sample.",
            "",
            _df_to_markdown_table(
                final_u1_summary[
                    [
                        "duration_bucket",
                        "raw_n_samples",
                        "raw_n_journeys",
                        "used_pooled_fallback",
                        "mean_min",
                        "median_min",
                        "std_min",
                        "q05_min",
                        "q10_min",
                        "q90_min",
                        "q95_min",
                    ]
                ],
                float_digits=3,
            ),
            "",
            "## 6. Runtime & Resource Summary",
            "",
            "```json",
            json.dumps(timings, indent=2, sort_keys=True),
            "```",
            "",
        ]
    )

    return "\n".join(lines)


def build_frozen_test_protocol_markdown(
    *,
    final_h4_manifest_sha256: str,
    final_u1_metadata_sha256: str,
    final_u1_arrays_sha256: str,
    original_h4_manifest_sha256: str = ORIGINAL_H4_MANIFEST_SHA256,
) -> str:
    """Write the frozen proposed official test protocol (no test access permitted without separate authorization)."""
    margins_str = ", ".join(f"{m:g}" for m in DEADLINE_MARGINS_MIN)
    return "\n".join(
        [
            f"# Frozen Proposed Official V2.2 Test Evaluation Protocol ({EXPERIMENT_ID})",
            "",
            "> **AUTHORIZATION GATE:** Do NOT enumerate, read, hash, count, fit, or score the official `V2.2` `test` or `boundary_quarantine` partitions under this protocol until separate explicit written authorization is granted after reviewing all pre-test audit artifacts.",
            "",
            "## 1. Frozen Model Roles and Identities",
            "",
            "| Role | Model | Frozen Artifact Identity (SHA-256) | Permitted Evaluation Scope |",
            "| --- | --- | --- | --- |",
            f"| **Primary Point Candidate** | `FINAL` (`{FROZEN_H4_CONFIG_ID}`, fitted on `[2025-12-15, 2026-01-16)` IST) | `{final_h4_manifest_sha256}` | Point metrics + H6 uncertainty |",
            f"| **Reference Point Baseline 1** | Original December `H4_s1_k10` (`models/historical/artifacts/v1`) | `{original_h4_manifest_sha256}` | Paired point comparison only |",
            "| **Reference Point Baseline 2** | Carry-forward `M0` (`predicted_delay_min = current_delay_min`) | Deterministic (`variant=M0`) | Paired point comparison only |",
            f"| **Primary H6 Uncertainty Candidate** | `final_u1` (duration-conditioned empirical, 6 buckets) | metadata `{final_u1_metadata_sha256}` / arrays `{final_u1_arrays_sha256}` | **Bound to `FINAL` only** (reject mismatched manifest hash) |",
            "| **Reference H6 Baseline** | `U0` (`Normal(0, 30 min)`) | Deterministic (`mean=0, std=30`) | Paired uncertainty comparison on `FINAL` residuals only |",
            "",
            "## 2. Frozen Inference & Cohort Rules",
            "",
            f"- **H4 settings fixed:** `variant={FROZEN_H4_VARIANT}`, `min_support={FROZEN_H4_MIN_SUPPORT}`, `k={FROZEN_H4_K}` (no retuning, clipping, bias shifting, recency weighting, or U2 fitting).",
            "- **Paired common rows:** All point models (`FINAL`, original `H4`, `M0`) must be scored on the exact same verified `sample_id` set from the official `V2.2` `test` partition only (`boundary_quarantine` stays excluded). Verify 1:1 `sample_id` parity across context, targets, and predictions, valid chronology per row, and zero overlap with any training `journey_id`.",
            "- **Unmodified point output:** H6 uncertainty outputs must preserve `FINAL`'s point `predicted_delay_min` unchanged.",
            "- **Strict identity binding:** Loader must enforce `final_u1.intended_model_manifest_sha256 == FINAL.manifest_sha256` before computing any interval or exceedance probability. Do NOT apply `final_u1` to original `H4` or `M0`.",
            "- **Priority excluded:** Priority is never used as an input.",
            "",
            "## 3. Pre-Declared Primary and Secondary Metrics",
            "",
            "### Point Accuracy (Paired Common Rows: `FINAL` vs Original `H4` vs `M0`)",
            "- **Primary metric:** Pair-weighted MAE (`mean(|actual_delay_min - predicted_delay_min|)`).",
            "- **Secondary point metrics:**",
            "  - Signed bias (`mean(actual_delay_min - predicted_delay_min)`, positive = later than predicted).",
            "  - Tail errors: P90 AE, P95 AE, and P95 positive residual.",
            "  - Journey-equal metrics: Journey MAE and Journey signed bias (each journey weighted equally), plus paired journey-clustered bootstrap 95% CI for `FINAL - original H4` and `FINAL - M0` MAE differences.",
            "  - Subgroup diagnostics: by 6 duration buckets, IST calendar day, and 7 current-delay buckets, with explicit flagging of long-segment (`>=240 min`) underprediction.",
            "",
            "### H6 Uncertainty Evaluation (`final_u1` vs `U0` on `FINAL` Point Predictions Only)",
            "- **Central intervals:** 50% (`[Q25, Q75]`), 80% (`[Q10, Q90]`), 90% (`[Q05, Q95]`) — report empirical coverage, coverage error, lower-tail miss rate, upper-tail miss rate, mean width (min), and Winkler/Gneiting-Raftery interval score.",
            f"- **Hypothetical deadline exceedance `P(R > M)`:** Fixed margins `M in {{{margins_str}}}` min — report Brier score, observed frequency, mean predicted probability, and `predicted - observed` gap.",
            "- **Weightings & slices:** Report both pair-weighted and journey-equal views overall, by duration bucket, by IST day, and by current-delay bucket.",
            "- **Interpretation constraint:** Report exceedance metrics strictly as hypothetical delay-residual threshold probabilities, never as genuine railway connection-miss probabilities. Document the surrogate-calibration provenance of `final_u1` alongside all test numbers.",
            "",
            "## 4. Non-Negotiable Release Gates",
            "",
            "- Zero automatic tuning, threshold re-calibration, or post-hoc promotion after viewing test results.",
            "- Any technical check failure, identity mismatch, or unresolved calibration degradation (including long-segment underprediction) must be reported verbatim as a blocking finding.",
            "- Production deployment remains untouched until a separate release review approves integration.",
            "",
        ]
    )


def build_review_zip(
    *,
    role_d_dir: Path,
    zip_path: Path,
    extra_local_reports: Sequence[Path] = (),
) -> dict[str, Any]:
    """Package compact Agent D review ZIP (code, tests, README, reports, provenance only).

    Strictly excludes raw data, model binaries, prediction/residual rows, .npz/.parquet,
    caches, and credentials.
    """
    excluded_suffixes = {".parquet", ".npz", ".npy", ".pkl", ".joblib", ".pyc", ".pyo", ".zip", ".db"}
    excluded_dirs = {"__pycache__", ".pytest_cache", ".git", ".venv", "venv"}

    files_to_pack: list[tuple[Path, str]] = []
    # 1. All tracked/source files under R/D excluding local/ and caches.
    for path in sorted(role_d_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(role_d_dir)
        if any(part in excluded_dirs for part in rel.parts):
            continue
        if rel.parts and rel.parts[0] == "local":
            continue
        if path.suffix.lower() in excluded_suffixes:
            continue
        files_to_pack.append((path, str(Path("D") / rel).replace("\\", "/")))

    # 2. Explicitly whitelisted compact local reports & provenance metadata.
    for report_path in extra_local_reports:
        if not report_path.is_file():
            continue
        if report_path.suffix.lower() in excluded_suffixes:
            continue
        rel = report_path.relative_to(role_d_dir)
        files_to_pack.append((report_path, str(Path("D") / rel).replace("\\", "/")))

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".review_zip_", suffix=".zip", dir=str(zip_path.parent))
    os.close(fd)
    try:
        with zipfile.ZipFile(tmp_name, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
            for src, arcname in files_to_pack:
                zf.write(src, arcname=arcname)
        os.replace(tmp_name, zip_path)
    finally:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)

    return {
        "zip_path": str(zip_path),
        "size_bytes": int(zip_path.stat().st_size),
        "sha256": sha256_file(zip_path),
        "file_count": len(files_to_pack),
        "members": [arc for _, arc in files_to_pack],
    }


def generate_diagnostic_plots(
    *,
    replay_u1_summary: pd.DataFrame,
    interval_eval: pd.DataFrame,
    exceedance_eval: pd.DataFrame,
    plots_dir: Path,
) -> list[Path]:
    """Generate compact matplotlib diagnostic PNGs for the review bundle."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plots_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    # 1. Interval coverage & tail misses by duration bucket (Central 80%, Pair-Weighted)
    sub80 = interval_eval[
        (interval_eval["weighting"] == "pair_weighted")
        & (interval_eval["scope"] == "duration_bucket")
        & (interval_eval["interval_name"] == "central_80")
    ].copy()
    if not sub80.empty:
        u0_s = sub80[sub80["model"] == "U0"].sort_values("slice_key")
        u1_s = sub80[sub80["model"] == "U1"].sort_values("slice_key")
        labels = u1_s["slice_label"].tolist()
        x = np.arange(len(labels))
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
        ax1.plot(x, u0_s["empirical_coverage"].to_numpy(), marker="o", label="U0 (Normal 0,30)")
        ax1.plot(x, u1_s["empirical_coverage"].to_numpy(), marker="s", label="Replay U1")
        ax1.axhline(0.80, color="gray", linestyle="--", label="Nominal 80%")
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, rotation=25, ha="right")
        ax1.set_ylabel("Empirical coverage")
        ax1.set_title("Central 80% Coverage by Duration (F2 Replay)")
        ax1.legend(fontsize=8)
        ax1.grid(alpha=0.3)

        width = 0.35
        ax2.bar(x - width / 2, u1_s["lower_tail_miss_rate"].to_numpy(), width, label="U1 lower-tail miss (overpred)")
        ax2.bar(x + width / 2, u1_s["upper_tail_miss_rate"].to_numpy(), width, label="U1 upper-tail miss (underpred)")
        ax2.axhline(0.10, color="gray", linestyle="--", label="Nominal 10% per tail")
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels, rotation=25, ha="right")
        ax2.set_ylabel("Tail miss rate")
        ax2.set_title("Replay U1 Central 80% Two-Tail Miss Rates")
        ax2.legend(fontsize=8)
        ax2.grid(alpha=0.3)

        fig.tight_layout()
        p1 = plots_dir / "replay_central80_coverage_and_tails.png"
        fig.savefig(p1, dpi=130)
        plt.close(fig)
        created.append(p1)

    # 2. Exceedance calibration across all 11 margins [-90..+90] (Pair-Weighted Overall)
    exc_ov = exceedance_eval[
        (exceedance_eval["weighting"] == "pair_weighted")
        & (exceedance_eval["scope"] == "overall")
    ].copy()
    if not exc_ov.empty:
        u0_e = exc_ov[exc_ov["model"] == "U0"].sort_values("margin_min")
        u1_e = exc_ov[exc_ov["model"] == "U1"].sort_values("margin_min")
        m_vals = u1_e["margin_min"].to_numpy()
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
        ax1.plot(m_vals, u1_e["observed_frequency"].to_numpy(), marker="o", label="Observed P(R > M)")
        ax1.plot(m_vals, u1_e["mean_predicted_prob"].to_numpy(), marker="s", label="Replay U1 predicted")
        ax1.plot(m_vals, u0_e["mean_predicted_prob"].to_numpy(), marker="^", label="U0 predicted")
        ax1.set_xlabel("Margin M (min)")
        ax1.set_ylabel("Exceedance probability")
        ax1.set_title("Exceedance Calibration Across All 11 Margins (F2)")
        ax1.legend(fontsize=8)
        ax1.grid(alpha=0.3)

        ax2.axhline(0.0, color="gray", linestyle="--")
        ax2.plot(m_vals, u1_e["predicted_minus_observed_gap"].to_numpy(), marker="s", label="Replay U1 (pred - obs)")
        ax2.plot(m_vals, u0_e["predicted_minus_observed_gap"].to_numpy(), marker="^", label="U0 (pred - obs)")
        ax2.set_xlabel("Margin M (min)")
        ax2.set_ylabel("Predicted - Observed")
        ax2.set_title("Exceedance Calibration Gap (F2)")
        ax2.legend(fontsize=8)
        ax2.grid(alpha=0.3)

        fig.tight_layout()
        p2 = plots_dir / "replay_exceedance_calibration_11_margins.png"
        fig.savefig(p2, dpi=130)
        plt.close(fig)
        created.append(p2)

    # 3. Calibration residual quantiles (q05/q10/q50/q90/q95) by duration bucket
    b_only = replay_u1_summary[replay_u1_summary["bucket_code"] >= 0].sort_values("bucket_code")
    if not b_only.empty:
        x = np.arange(len(b_only))
        labels = b_only["duration_bucket"].tolist()
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        ax.fill_between(x, b_only["q05_min"], b_only["q95_min"], alpha=0.2, label="Central 90% [q05, q95]")
        ax.fill_between(x, b_only["q10_min"], b_only["q90_min"], alpha=0.35, label="Central 80% [q10, q90]")
        ax.plot(x, b_only["q50_min"], marker="o", label="Median (q50)")
        ax.plot(x, b_only["mean_min"], marker="x", linestyle="--", label="Mean")
        ax.axhline(0.0, color="gray", linestyle=":")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=25, ha="right")
        ax.set_ylabel("Residual (actual - predicted, min)")
        ax.set_title("Stage 1 Calibration Residual Quantiles (F1, Original Dec H4)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        p3 = plots_dir / "replay_f1_residual_quantiles.png"
        fig.savefig(p3, dpi=130)
        plt.close(fig)
        created.append(p3)

    return created


def software_versions() -> dict[str, str]:
    import duckdb
    import pyarrow as pa
    import scipy

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "pyarrow": pa.__version__,
        "scipy": scipy.__version__,
        "duckdb": duckdb.__version__,
    }
