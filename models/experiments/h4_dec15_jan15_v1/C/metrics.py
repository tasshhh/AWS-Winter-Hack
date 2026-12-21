"""Exact exploratory metrics and breakdown reporting for Stage C replay residuals.

Computes paired MAE, signed bias (actual - predicted), RMSE, P90/P95 absolute error,
fallback rate, and journey-equal MAE overall, by fold, by IST calendar date, and by
canonical duration bucket (including >=480 min). Labels F2 results exploratory only.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from models.historical.inference.predictor import compute_duration_bucket

from .contract import (
    ContractViolationError,
    DURATION_BUCKET_LABELS,
    atomic_write_bytes,
    sha256_file,
    to_ist_series,
)


def compute_group_metrics(df: pd.DataFrame) -> dict[str, Any]:
    """Compute exact unrounded error metrics for a non-empty or empty residual slice.

    Sign convention: residual_min = actual_delay_min - predicted_delay_min.
    Positive bias means the train arrived later than predicted.
    """
    n = int(len(df))
    if n == 0:
        return {
            "n_samples": 0,
            "n_journeys": 0,
            "mae_min": math.nan,
            "bias_min": math.nan,
            "rmse_min": math.nan,
            "p90_ae_min": math.nan,
            "p95_ae_min": math.nan,
            "journey_mae_min": math.nan,
            "severe_underpred_gt30_count": 0,
            "severe_underpred_gt30_rate": math.nan,
            "fallback_count": 0,
            "fallback_rate": math.nan,
        }

    res = df["residual_min"].to_numpy(dtype=np.float64, copy=False)
    if not np.all(np.isfinite(res)):
        raise ContractViolationError("Cannot compute metrics on non-finite residuals.")
    abs_res = np.abs(res)
    severe_gt30_count = int(np.sum(res > 30.0))

    j_ids = df["journey_id"].to_numpy(dtype=np.int64, copy=False)
    j_mae = float(pd.Series(abs_res).groupby(j_ids, sort=False).mean().mean())
    n_journeys = int(pd.Series(j_ids).nunique())

    fb = (
        df["baseline_fallback"].to_numpy(dtype=bool, copy=False)
        if "baseline_fallback" in df.columns
        else np.zeros(n, dtype=bool)
    )
    fb_count = int(fb.sum())

    return {
        "n_samples": n,
        "n_journeys": n_journeys,
        "mae_min": float(np.mean(abs_res)),
        "bias_min": float(np.mean(res)),
        "rmse_min": float(np.sqrt(np.mean(res * res))),
        "p90_ae_min": float(np.quantile(abs_res, 0.90, method="linear")),
        "p95_ae_min": float(np.quantile(abs_res, 0.95, method="linear")),
        "journey_mae_min": j_mae,
        "severe_underpred_gt30_count": severe_gt30_count,
        "severe_underpred_gt30_rate": float(severe_gt30_count / n),
        "fallback_count": fb_count,
        "fallback_rate": float(fb_count / n),
    }


def compute_paired_comparison_metrics(
    candidate_df: pd.DataFrame,
    reference_df: pd.DataFrame,
    *,
    candidate_label: str,
    reference_label: str,
) -> dict[str, Any]:
    """Compute strictly paired comparison metrics aligned 1:1 on exact int64 sample_id."""
    cand_ids = candidate_df["sample_id"].to_numpy(dtype=np.int64, copy=False)
    ref_ids = reference_df["sample_id"].to_numpy(dtype=np.int64, copy=False)
    if len(cand_ids) != len(ref_ids) or not np.array_equal(np.sort(cand_ids), np.sort(ref_ids)):
        raise ContractViolationError(
            f"Paired comparison {candidate_label} vs {reference_label} sample_id sets do not match 1:1."
        )

    merged = candidate_df[["sample_id", "journey_id", "residual_min"]].merge(
        reference_df[["sample_id", "residual_min"]],
        on="sample_id",
        how="inner",
        suffixes=("_cand", "_ref"),
        validate="one_to_one",
    )
    ae_cand = np.abs(merged["residual_min_cand"].to_numpy(dtype=np.float64))
    ae_ref = np.abs(merged["residual_min_ref"].to_numpy(dtype=np.float64))
    diff_ae = ae_ref - ae_cand  # positive = candidate improves MAE over reference

    cand_m = compute_group_metrics(candidate_df)
    ref_m = compute_group_metrics(reference_df)

    j_ids = merged["journey_id"].to_numpy(dtype=np.int64)
    j_cand = pd.Series(ae_cand).groupby(j_ids, sort=False).mean()
    j_ref = pd.Series(ae_ref).groupby(j_ids, sort=False).mean()

    mae_gain = float(ref_m["mae_min"] - cand_m["mae_min"])
    mae_gain_pct = (
        float(100.0 * mae_gain / ref_m["mae_min"])
        if ref_m["mae_min"] and ref_m["mae_min"] > 0.0
        else math.nan
    )
    j_gain = float((j_ref - j_cand).mean()) if len(j_cand) > 0 else math.nan

    return {
        "candidate": candidate_label,
        "reference": reference_label,
        "n_samples": int(len(merged)),
        "n_journeys": int(len(j_cand)),
        "candidate_mae_min": cand_m["mae_min"],
        "reference_mae_min": ref_m["mae_min"],
        "paired_mae_gain_min": mae_gain,
        "paired_mae_gain_sec": mae_gain * 60.0 if math.isfinite(mae_gain) else math.nan,
        "paired_mae_gain_pct": mae_gain_pct,
        "paired_ae_diff_mean_min": float(np.mean(diff_ae)) if len(diff_ae) > 0 else math.nan,
        "candidate_bias_min": cand_m["bias_min"],
        "reference_bias_min": ref_m["bias_min"],
        "bias_delta_min": float(cand_m["bias_min"] - ref_m["bias_min"]),
        "bias_delta_sec": float((cand_m["bias_min"] - ref_m["bias_min"]) * 60.0),
        "candidate_rmse_min": cand_m["rmse_min"],
        "reference_rmse_min": ref_m["rmse_min"],
        "rmse_gain_min": float(ref_m["rmse_min"] - cand_m["rmse_min"]),
        "rmse_gain_sec": float((ref_m["rmse_min"] - cand_m["rmse_min"]) * 60.0),
        "candidate_p90_ae_min": cand_m["p90_ae_min"],
        "reference_p90_ae_min": ref_m["p90_ae_min"],
        "p90_ae_gain_min": float(ref_m["p90_ae_min"] - cand_m["p90_ae_min"]),
        "p90_ae_gain_sec": float((ref_m["p90_ae_min"] - cand_m["p90_ae_min"]) * 60.0),
        "candidate_p95_ae_min": cand_m["p95_ae_min"],
        "reference_p95_ae_min": ref_m["p95_ae_min"],
        "p95_ae_gain_min": float(ref_m["p95_ae_min"] - cand_m["p95_ae_min"]),
        "p95_ae_gain_sec": float((ref_m["p95_ae_min"] - cand_m["p95_ae_min"]) * 60.0),
        "candidate_journey_mae_min": cand_m["journey_mae_min"],
        "reference_journey_mae_min": ref_m["journey_mae_min"],
        "paired_journey_mae_gain_min": j_gain,
        "paired_journey_mae_gain_sec": j_gain * 60.0 if math.isfinite(j_gain) else math.nan,
        "candidate_severe_underpred_gt30_count": cand_m["severe_underpred_gt30_count"],
        "reference_severe_underpred_gt30_count": ref_m["severe_underpred_gt30_count"],
        "candidate_severe_underpred_gt30_rate": cand_m["severe_underpred_gt30_rate"],
        "reference_severe_underpred_gt30_rate": ref_m["severe_underpred_gt30_rate"],
        "severe_underpred_gt30_count_delta": int(
            cand_m["severe_underpred_gt30_count"] - ref_m["severe_underpred_gt30_count"]
        ),
        "severe_underpred_gt30_rate_delta_pp": float(
            100.0
            * (
                cand_m["severe_underpred_gt30_rate"]
                - ref_m["severe_underpred_gt30_rate"]
            )
        ),
        "candidate_fallback_rate": cand_m["fallback_rate"],
        "reference_fallback_rate": ref_m["fallback_rate"],
    }


def compute_breakdowns(
    df: pd.DataFrame,
    *,
    scope_label: str,
    model_label: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute IST-date and duration-bucket (0..5 including >=480) metric tables."""
    if len(df) == 0:
        empty_cols = [
            "scope",
            "model",
            "slice_key",
            "n_samples",
            "n_journeys",
            "mae_min",
            "bias_min",
            "rmse_min",
            "p90_ae_min",
            "p95_ae_min",
            "journey_mae_min",
            "fallback_count",
            "fallback_rate",
        ]
        return pd.DataFrame(columns=empty_cols), pd.DataFrame(columns=empty_cols)

    work = df.copy()
    pred_ts = to_ist_series(
        work["prediction_timestamp_ist"], field_name="prediction_timestamp_ist"
    )
    work["_ist_date"] = pred_ts.dt.strftime("%Y-%m-%d")
    work["_dur_bucket"] = compute_duration_bucket(
        work["scheduled_segment_duration_min"].to_numpy(dtype=np.float64)
    )

    date_rows: list[dict[str, Any]] = []
    for date_str in sorted(work["_ist_date"].unique().tolist()):
        sub = work[work["_ist_date"] == date_str]
        m = compute_group_metrics(sub)
        date_rows.append({"scope": scope_label, "model": model_label, "slice_key": date_str, **m})

    dur_rows: list[dict[str, Any]] = []
    for code in sorted(DURATION_BUCKET_LABELS.keys()):
        label = DURATION_BUCKET_LABELS[code]
        sub = work[work["_dur_bucket"] == code]
        m = compute_group_metrics(sub)
        dur_rows.append(
            {
                "scope": scope_label,
                "model": model_label,
                "bucket_code": int(code),
                "slice_key": label,
                **m,
            }
        )

    return pd.DataFrame(date_rows), pd.DataFrame(dur_rows)


def write_csv_atomic(df: pd.DataFrame, dest: Path) -> str:
    """Write a DataFrame as UTF-8 CSV atomically and return its SHA-256 digest."""
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    atomic_write_bytes(dest, csv_bytes)
    return sha256_file(dest)


def render_report_markdown(
    *,
    run_id: str,
    fold_metrics: Mapping[str, dict[str, Any]],
    combined_metrics: Mapping[str, Any],
    f2_ref_metrics: Mapping[str, dict[str, Any]],
    paired_comparisons: list[dict[str, Any]],
    date_table: pd.DataFrame,
    duration_table: pd.DataFrame,
    f1_parity: Mapping[str, Any],
    fold_summaries: Mapping[str, dict[str, Any]],
    reconciliation_note: str,
) -> str:
    """Render concise Markdown audit report labeling all January/F2 results exploratory."""

    def _fmt(v: Any, digits: int = 4) -> str:
        if v is None or (isinstance(v, float) and not math.isfinite(v)):
            return "NaN"
        if isinstance(v, float):
            return f"{v:.{digits}f}"
        return str(v)

    lines: list[str] = [
        "# Stage C | Honest H4 Replay Prediction & Residual Report",
        "",
        f"- **Run ID:** `{run_id}`",
        "- **Status:** Exploratory chronological replay (January was already used to select H4_s1_k10 and diagnose errors; **F2 results are exploratory and are NEVER claims of FINAL model performance**).",
        "- **Sign convention:** `residual_min = actual_delay_min - predicted_delay_min` (positive = arrived later than predicted).",
        "- **Frozen config:** `H4_s1_k10` (`variant='H4'`, `min_support=1`, `k=10.0`). No parameter search, clipping, shifting, or model selection performed.",
        f"- **Population reconciliation:** {reconciliation_note}",
        "",
        "## 1. Replay Summary (oof.parquet — Replay Errors Only)",
        "",
        "| Scope | Rows | Journeys | MAE (min) | Bias (min) | RMSE (min) | P90 AE | P95 AE | Journey MAE | Fallback Rate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, m in [
        ("F1 (Jan 1–7, Original Dec H4)", fold_metrics["F1"]),
        ("F2 (Jan 8–15, Exploratory [Dec7,Jan8) H4)", fold_metrics["F2"]),
        ("Combined Replay (F1 + F2)", combined_metrics),
    ]:
        lines.append(
            f"| {label} | {m['n_samples']:,} | {m['n_journeys']:,} | "
            f"{_fmt(m['mae_min'])} | {_fmt(m['bias_min'], 4)} | {_fmt(m['rmse_min'])} | "
            f"{_fmt(m['p90_ae_min'])} | {_fmt(m['p95_ae_min'])} | {_fmt(m['journey_mae_min'])} | "
            f"{_fmt(m['fallback_rate'], 6)} |"
        )

    lines.extend(
        [
            "",
            "## 2. F1 Parity vs Original `comparison.parquet`",
            "",
            f"- Performed: `{f1_parity.get('performed')}` | SHA-256 verified: `{f1_parity.get('sha256_verified')}` | Passed: `{f1_parity.get('passed')}`",
            f"- Matched rows: `{f1_parity.get('matched_rows')}` | Missing: `{f1_parity.get('missing_in_comparison')}`",
            f"- Max abs diff: `{_fmt(f1_parity.get('max_abs_diff_min'), 9)}` min (tolerance `{f1_parity.get('tolerance_min')}` min)",
            f"- Note: {f1_parity.get('note')}",
            "",
            "## 3. F2 Exploratory Reference Comparison (Stored Separately — Never Pooled with Replay)",
            "",
            "| Model on F2 (Jan 8–15) | Rows | Journeys | MAE (min) | Bias (min) | RMSE (min) | P90 AE | P95 AE | Journey MAE | Fallback Rate |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for label, m in [
        ("F2 Replay H4 ([Dec7,Jan8) fit — exploratory)", fold_metrics["F2"]),
        ("Original Dec H4 (reference)", f2_ref_metrics["original_H4_s1_k10"]),
        ("M0 Carry-Forward (reference)", f2_ref_metrics["M0_carry_forward"]),
    ]:
        lines.append(
            f"| {label} | {m['n_samples']:,} | {m['n_journeys']:,} | "
            f"{_fmt(m['mae_min'])} | {_fmt(m['bias_min'], 4)} | {_fmt(m['rmse_min'])} | "
            f"{_fmt(m['p90_ae_min'])} | {_fmt(m['p95_ae_min'])} | {_fmt(m['journey_mae_min'])} | "
            f"{_fmt(m['fallback_rate'], 6)} |"
        )

    lines.extend(
        [
            "",
            "### Paired F2 Comparisons (1:1 by `sample_id`)",
            "",
            "| Candidate vs Reference | Paired MAE Gain (min / sec) | MAE Gain (%) | Paired Journey MAE Gain (min / sec) | RMSE Gain (min / sec) | P90 AE Gain (min / sec) | P95 AE Gain (min / sec) | Severe >30m Rate (Cand vs Ref, pp delta) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for pc in paired_comparisons:
        lines.append(
            f"| `{pc['candidate']}` vs `{pc['reference']}` | "
            f"{_fmt(pc['paired_mae_gain_min'])}m / {_fmt(pc['paired_mae_gain_sec'], 2)}s | "
            f"{_fmt(pc['paired_mae_gain_pct'], 2)}% | "
            f"{_fmt(pc['paired_journey_mae_gain_min'])}m / {_fmt(pc['paired_journey_mae_gain_sec'], 2)}s | "
            f"{_fmt(pc['rmse_gain_min'])}m / {_fmt(pc['rmse_gain_sec'], 2)}s | "
            f"{_fmt(pc['p90_ae_gain_min'])}m / {_fmt(pc['p90_ae_gain_sec'], 2)}s | "
            f"{_fmt(pc['p95_ae_gain_min'])}m / {_fmt(pc['p95_ae_gain_sec'], 2)}s | "
            f"{_fmt(100.0 * pc['candidate_severe_underpred_gt30_rate'], 3)}% vs "
            f"{_fmt(100.0 * pc['reference_severe_underpred_gt30_rate'], 3)}% "
            f"({_fmt(pc['severe_underpred_gt30_rate_delta_pp'], 3)} pp) |"
        )

    lines.extend(
        [
            "",
            "## 4. Breakdown by Duration Bucket (Including `>=480` min)",
            "",
            "| Scope | Model | Duration Bucket | Rows | Journeys | MAE | Bias | RMSE | P90 AE | P95 AE | Journey MAE | Fallback |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for _, row in duration_table.iterrows():
        lines.append(
            f"| {row['scope']} | {row['model']} | `{row['slice_key']}` | "
            f"{int(row['n_samples']):,} | {int(row['n_journeys']):,} | "
            f"{_fmt(row['mae_min'])} | {_fmt(row['bias_min'])} | {_fmt(row['rmse_min'])} | "
            f"{_fmt(row['p90_ae_min'])} | {_fmt(row['p95_ae_min'])} | "
            f"{_fmt(row['journey_mae_min'])} | {_fmt(row['fallback_rate'], 6)} |"
        )

    lines.extend(
        [
            "",
            "## 5. Breakdown by IST Date",
            "",
            "| Scope | Model | IST Date | Rows | Journeys | MAE | Bias | RMSE | P90 AE | P95 AE | Journey MAE | Fallback |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for _, row in date_table.iterrows():
        lines.append(
            f"| {row['scope']} | {row['model']} | {row['slice_key']} | "
            f"{int(row['n_samples']):,} | {int(row['n_journeys']):,} | "
            f"{_fmt(row['mae_min'])} | {_fmt(row['bias_min'])} | {_fmt(row['rmse_min'])} | "
            f"{_fmt(row['p90_ae_min'])} | {_fmt(row['p95_ae_min'])} | "
            f"{_fmt(row['journey_mae_min'])} | {_fmt(row['fallback_rate'], 6)} |"
        )

    lines.extend(
        [
            "",
            "## 6. Fold Membership Digests & Provenance",
            "",
        ]
    )
    for fid, fs in fold_summaries.items():
        lines.extend(
            [
                f"### Fold {fid}",
                f"- Model manifest SHA-256: `{fs['model_manifest_sha256']}`",
                f"- Fit end exclusive (IST): `{fs['fit_end_exclusive_ist']}` | Fit max reported at: `{fs['fit_max_reported_at_ist']}`",
                f"- Score window observed: `{fs['min_prediction_timestamp_ist']}` to `{fs['max_destination_reported_at_ist']}`",
                f"- Sample ID set SHA-256: `{fs['sample_id_sha256']}` (`{fs['rows']:,}` rows)",
                f"- Journey ID set SHA-256: `{fs['journey_id_sha256']}` (`{fs['journeys']:,}` journeys)",
                f"- Selected levels: `{fs['selected_level_counts']}`",
                "",
            ]
        )
    return "\n".join(lines) + "\n"
