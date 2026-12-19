"""Calibration, interval, exceedance, subgroup, and weighting evaluation metrics for Agent D.

Computes:
  - Central 50% / 80% / 90% intervals: empirical coverage, width, lower-tail miss rate,
    upper-tail miss rate, and Winkler/Gneiting-Raftery interval score.
  - Exceedance probabilities P(R > M) across all 11 margins [-90..+90]: Brier score,
    observed frequency, mean predicted probability, and predicted-minus-observed gap.
  - Both pair-weighted (every sample weight = 1) and journey-equal (each journey sums
    to weight = 1 within the slice) summaries.
  - Breakdowns overall, by duration bucket, by IST calendar day, and by current delay bucket.
  - Explicit flagging of long-segment underprediction (duration buckets [240, 480) and [480, +inf)).
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd

from .config import (
    DEADLINE_MARGINS_MIN,
    DELAY_BUCKET_CODES,
    DELAY_BUCKET_LABELS,
    DURATION_BUCKET_CODES,
    DURATION_BUCKET_LABELS,
    INTERVAL_SPECS,
    IST_TZ,
    LONG_SEGMENT_BUCKET_CODES,
    LONG_SEGMENT_EXCEEDANCE_GAP_FLAG,
    LONG_SEGMENT_POSITIVE_BIAS_FLAG_MIN,
    LONG_SEGMENT_UPPER_MISS_EXCESS_FLAG,
)
from .u1_model import DurationEmpiricalU1, GaussianBaselineU0, get_delay_buckets


def compute_interval_score(
    actual: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Winkler / Gneiting-Raftery interval score (lower is better)."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    y = np.asarray(actual, dtype=np.float64)
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    if np.any(hi < lo):
        raise ValueError("Upper bound must be >= lower bound")
    return (hi - lo) + (2.0 / alpha) * (np.maximum(lo - y, 0.0) + np.maximum(y - hi, 0.0))


def _journey_equal_weights(journey_ids: np.ndarray) -> np.ndarray:
    """Return per-row weights w_i = 1 / (J * n_{j(i)}) so each journey has equal weight 1/J."""
    if journey_ids.size == 0:
        return np.empty(0, dtype=np.float64)
    _, inv, counts = np.unique(journey_ids, return_inverse=True, return_counts=True)
    n_journeys = counts.size
    return 1.0 / (float(n_journeys) * counts[inv].astype(np.float64))


def _weighted_mean(values: np.ndarray, weights: np.ndarray | None) -> float:
    if values.size == 0:
        return float("nan")
    if weights is None:
        return float(np.mean(values))
    return float(np.sum(values * weights))


def _build_slices(eval_df: pd.DataFrame) -> list[tuple[str, str, str, np.ndarray]]:
    """Build deterministic slice definitions: overall, duration_bucket, day_ist, delay_bucket."""
    n = len(eval_df)
    slices: list[tuple[str, str, str, np.ndarray]] = [
        ("overall", "overall", "overall", np.ones(n, dtype=bool))
    ]

    dur_codes = eval_df["duration_bucket"].to_numpy(dtype=np.int8, copy=False)
    for code in DURATION_BUCKET_CODES:
        mask = dur_codes == code
        if np.any(mask):
            slices.append(("duration_bucket", str(code), DURATION_BUCKET_LABELS[code], mask))

    # Explicit long-segment aggregate slices (>=240 min and >=480 min)
    mask_ge240 = dur_codes >= 4
    if np.any(mask_ge240):
        slices.append(("long_segment", "ge_240", "[240, +inf)", mask_ge240))
    mask_ge480 = dur_codes >= 5
    if np.any(mask_ge480):
        slices.append(("long_segment", "ge_480", "[480, +inf)", mask_ge480))

    if "prediction_day_ist" in eval_df.columns:
        days = eval_df["prediction_day_ist"].astype(str).to_numpy()
    else:
        pred_ts = pd.to_datetime(eval_df["prediction_timestamp_ist"], utc=True).dt.tz_convert(IST_TZ)
        days = pred_ts.dt.strftime("%Y-%m-%d").to_numpy()
    for day in sorted(set(days.tolist())):
        mask = days == day
        if np.any(mask):
            slices.append(("day_ist", day, day, mask))

    if "delay_bucket" in eval_df.columns:
        del_codes = eval_df["delay_bucket"].to_numpy(dtype=np.int8, copy=False)
    else:
        del_codes = get_delay_buckets(eval_df["current_delay_min"])
    for code in DELAY_BUCKET_CODES:
        mask = del_codes == code
        if np.any(mask):
            slices.append(("delay_bucket", str(code), DELAY_BUCKET_LABELS[code], mask))

    return slices


def evaluate_intervals(
    eval_df: pd.DataFrame,
    u0: GaussianBaselineU0,
    u1: DurationEmpiricalU1,
    *,
    point_model_manifest_sha256: str | None = None,
    interval_specs: Sequence[tuple[str, float, float, float, float]] = INTERVAL_SPECS,
) -> pd.DataFrame:
    """Evaluate U0 and U1 central intervals across pair-weighted and journey-equal views."""
    if len(eval_df) == 0:
        raise ValueError("Evaluation DataFrame is empty")

    actual = eval_df["actual_delay_min"].to_numpy(dtype=np.float64, copy=False)
    pred = eval_df["predicted_delay_min"].to_numpy(dtype=np.float64, copy=False)
    dur_codes = eval_df["duration_bucket"].to_numpy(dtype=np.int8, copy=False)
    journeys = eval_df["journey_id"].to_numpy()
    slices = _build_slices(eval_df)

    rows: list[dict[str, Any]] = []
    for interval_name, nominal, alpha, q_lo, q_hi in interval_specs:
        u0_lo, u0_hi = u0.prediction_intervals(pred, lower_q=q_lo, upper_q=q_hi)
        u1_lo, u1_hi = u1.prediction_intervals(
            pred,
            bucket_codes=dur_codes,
            lower_q=q_lo,
            upper_q=q_hi,
            point_model_manifest_sha256=point_model_manifest_sha256,
        )

        for model_name, lo, hi in (("U0", u0_lo, u0_hi), ("U1", u1_lo, u1_hi)):
            below = (actual < lo).astype(np.float64)
            above = (actual > hi).astype(np.float64)
            covered = ((actual >= lo) & (actual <= hi)).astype(np.float64)
            width = hi - lo
            iscore = compute_interval_score(actual, lo, hi, alpha)
            nominal_tail = alpha / 2.0

            for scope, slice_key, slice_label, mask in slices:
                n_samp = int(np.count_nonzero(mask))
                sub_j = journeys[mask]
                n_journ = int(np.unique(sub_j).size)
                j_weights = _journey_equal_weights(sub_j)

                for weighting, w in (("pair_weighted", None), ("journey_equal", j_weights)):
                    cov = _weighted_mean(covered[mask], w)
                    lo_miss = _weighted_mean(below[mask], w)
                    hi_miss = _weighted_mean(above[mask], w)
                    mean_w = _weighted_mean(width[mask], w)
                    mean_is = _weighted_mean(iscore[mask], w)
                    rows.append(
                        {
                            "model": model_name,
                            "weighting": weighting,
                            "scope": scope,
                            "slice_key": slice_key,
                            "slice_label": slice_label,
                            "interval_name": interval_name,
                            "nominal_coverage": float(nominal),
                            "nominal_tail_miss": float(nominal_tail),
                            "alpha": float(alpha),
                            "lower_q": float(q_lo),
                            "upper_q": float(q_hi),
                            "n_samples": n_samp,
                            "n_journeys": n_journ,
                            "empirical_coverage": cov,
                            "coverage_error": cov - float(nominal),
                            "coverage_error_pp": (cov - float(nominal)) * 100.0,
                            "abs_coverage_error": abs(cov - float(nominal)),
                            "lower_tail_miss_rate": lo_miss,
                            "upper_tail_miss_rate": hi_miss,
                            "lower_tail_miss_excess": lo_miss - nominal_tail,
                            "upper_tail_miss_excess": hi_miss - nominal_tail,
                            "mean_width_min": mean_w,
                            "mean_interval_score": mean_is,
                        }
                    )

    return pd.DataFrame(rows)


def evaluate_exceedances(
    eval_df: pd.DataFrame,
    u0: GaussianBaselineU0,
    u1: DurationEmpiricalU1,
    *,
    point_model_manifest_sha256: str | None = None,
    margins_min: Sequence[float] = DEADLINE_MARGINS_MIN,
) -> pd.DataFrame:
    """Evaluate P(R > M) across all margins, scopes, and pair-weighted / journey-equal views."""
    if len(eval_df) == 0:
        raise ValueError("Evaluation DataFrame is empty")

    residuals = eval_df["residual_min"].to_numpy(dtype=np.float64, copy=False)
    dur_codes = eval_df["duration_bucket"].to_numpy(dtype=np.int8, copy=False)
    journeys = eval_df["journey_id"].to_numpy()
    slices = _build_slices(eval_df)
    n_total = residuals.size

    rows: list[dict[str, Any]] = []
    for margin in margins_min:
        m_val = float(margin)
        exceeded = (residuals > m_val).astype(np.float64)
        u0_probs = np.full(n_total, float(u0.deadline_exceedance_prob(m_val)), dtype=np.float64)
        u1_probs = np.asarray(
            u1.deadline_exceedance_prob(
                m_val,
                bucket_codes=dur_codes,
                point_model_manifest_sha256=point_model_manifest_sha256,
            ),
            dtype=np.float64,
        )

        for model_name, probs in (("U0", u0_probs), ("U1", u1_probs)):
            sq_err = (probs - exceeded) ** 2
            for scope, slice_key, slice_label, mask in slices:
                n_samp = int(np.count_nonzero(mask))
                sub_j = journeys[mask]
                n_journ = int(np.unique(sub_j).size)
                j_weights = _journey_equal_weights(sub_j)

                for weighting, w in (("pair_weighted", None), ("journey_equal", j_weights)):
                    mean_p = _weighted_mean(probs[mask], w)
                    obs_f = _weighted_mean(exceeded[mask], w)
                    brier = _weighted_mean(sq_err[mask], w)
                    gap = mean_p - obs_f  # predicted minus observed
                    rows.append(
                        {
                            "model": model_name,
                            "weighting": weighting,
                            "scope": scope,
                            "slice_key": slice_key,
                            "slice_label": slice_label,
                            "margin_min": m_val,
                            "n_samples": n_samp,
                            "n_journeys": n_journ,
                            "mean_predicted_prob": mean_p,
                            "observed_frequency": obs_f,
                            "predicted_minus_observed_gap": gap,
                            "abs_gap": abs(gap),
                            "brier_score": brier,
                        }
                    )

    return pd.DataFrame(rows)


def evaluate_point_diagnostics(eval_df: pd.DataFrame) -> pd.DataFrame:
    """Compute point-error summaries (MAE, bias, median, P90 AE) by slice and weighting."""
    if len(eval_df) == 0:
        raise ValueError("Evaluation DataFrame is empty")

    residuals = eval_df["residual_min"].to_numpy(dtype=np.float64, copy=False)
    abs_err = np.abs(residuals)
    journeys = eval_df["journey_id"].to_numpy()
    slices = _build_slices(eval_df)

    rows: list[dict[str, Any]] = []
    for scope, slice_key, slice_label, mask in slices:
        sub_r = residuals[mask]
        sub_ae = abs_err[mask]
        sub_j = journeys[mask]
        n_samp = int(sub_r.size)
        n_journ = int(np.unique(sub_j).size)
        j_weights = _journey_equal_weights(sub_j)

        rows.append(
            {
                "scope": scope,
                "slice_key": slice_key,
                "slice_label": slice_label,
                "n_samples": n_samp,
                "n_journeys": n_journ,
                "pair_mae_min": float(np.mean(sub_ae)),
                "journey_mae_min": _weighted_mean(sub_ae, j_weights),
                "pair_bias_min": float(np.mean(sub_r)),
                "journey_bias_min": _weighted_mean(sub_r, j_weights),
                "pair_median_residual_min": float(np.quantile(sub_r, 0.50, method="linear")),
                "pair_p90_ae_min": float(np.quantile(sub_ae, 0.90, method="linear")),
                "pair_p95_residual_min": float(np.quantile(sub_r, 0.95, method="linear")),
                "count_underpred_gt30": int(np.count_nonzero(sub_r > 30.0)),
                "count_overpred_gt30": int(np.count_nonzero(sub_r < -30.0)),
                "count_abs_err_gt30": int(np.count_nonzero(sub_ae > 30.0)),
            }
        )

    return pd.DataFrame(rows)


def flag_long_segment_underprediction(
    point_df: pd.DataFrame,
    interval_df: pd.DataFrame,
    exceedance_df: pd.DataFrame,
) -> dict[str, Any]:
    """Explicitly inspect long duration buckets [240, 480) and [480, +inf) for underprediction."""
    flags: list[dict[str, Any]] = []
    long_keys = {str(c) for c in LONG_SEGMENT_BUCKET_CODES}

    for key in sorted(long_keys):
        p_rows = point_df[(point_df["scope"] == "duration_bucket") & (point_df["slice_key"] == key)]
        if p_rows.empty:
            continue
        p = p_rows.iloc[0]
        label = str(p["slice_label"])

        i80 = interval_df[
            (interval_df["model"] == "U1")
            & (interval_df["weighting"] == "pair_weighted")
            & (interval_df["scope"] == "duration_bucket")
            & (interval_df["slice_key"] == key)
            & (interval_df["interval_name"] == "central_80")
        ]
        i90 = interval_df[
            (interval_df["model"] == "U1")
            & (interval_df["weighting"] == "pair_weighted")
            & (interval_df["scope"] == "duration_bucket")
            & (interval_df["slice_key"] == key)
            & (interval_df["interval_name"] == "central_90")
        ]
        e_pos = exceedance_df[
            (exceedance_df["model"] == "U1")
            & (exceedance_df["weighting"] == "pair_weighted")
            & (exceedance_df["scope"] == "duration_bucket")
            & (exceedance_df["slice_key"] == key)
            & (exceedance_df["margin_min"].isin([0.0, 15.0, 30.0, 45.0, 60.0]))
        ]

        pair_bias = float(p["pair_bias_min"])
        journey_bias = float(p["journey_bias_min"])
        upper_miss_80 = float(i80.iloc[0]["upper_tail_miss_rate"]) if not i80.empty else float("nan")
        upper_excess_80 = float(i80.iloc[0]["upper_tail_miss_excess"]) if not i80.empty else float("nan")
        upper_miss_90 = float(i90.iloc[0]["upper_tail_miss_rate"]) if not i90.empty else float("nan")
        upper_excess_90 = float(i90.iloc[0]["upper_tail_miss_excess"]) if not i90.empty else float("nan")
        worst_pos_gap = (
            float(e_pos["predicted_minus_observed_gap"].min()) if not e_pos.empty else float("nan")
        )

        reasons: list[str] = []
        if pair_bias >= LONG_SEGMENT_POSITIVE_BIAS_FLAG_MIN or journey_bias >= LONG_SEGMENT_POSITIVE_BIAS_FLAG_MIN:
            reasons.append(
                f"positive_bias(pair={pair_bias:+.2f}m,journey={journey_bias:+.2f}m>={LONG_SEGMENT_POSITIVE_BIAS_FLAG_MIN}m)"
            )
        if np.isfinite(upper_excess_80) and upper_excess_80 >= LONG_SEGMENT_UPPER_MISS_EXCESS_FLAG:
            reasons.append(
                f"u1_central80_upper_tail_miss_excess({upper_miss_80:.4f},+{upper_excess_80:.4f})"
            )
        if np.isfinite(upper_excess_90) and upper_excess_90 >= LONG_SEGMENT_UPPER_MISS_EXCESS_FLAG:
            reasons.append(
                f"u1_central90_upper_tail_miss_excess({upper_miss_90:.4f},+{upper_excess_90:.4f})"
            )
        if np.isfinite(worst_pos_gap) and worst_pos_gap <= LONG_SEGMENT_EXCEEDANCE_GAP_FLAG:
            reasons.append(
                f"u1_exceedance_underpredicted(min_pred_minus_obs={worst_pos_gap:+.4f})"
            )

        flags.append(
            {
                "bucket_code": int(key),
                "duration_bucket": label,
                "n_samples": int(p["n_samples"]),
                "n_journeys": int(p["n_journeys"]),
                "pair_bias_min": pair_bias,
                "journey_bias_min": journey_bias,
                "u1_central80_upper_tail_miss": upper_miss_80,
                "u1_central80_upper_tail_miss_excess": upper_excess_80,
                "u1_central90_upper_tail_miss": upper_miss_90,
                "u1_central90_upper_tail_miss_excess": upper_excess_90,
                "u1_min_positive_margin_pred_minus_obs_gap": worst_pos_gap,
                "flagged_underprediction": bool(reasons),
                "reasons": reasons,
            }
        )

    return {
        "any_long_segment_flagged": any(f["flagged_underprediction"] for f in flags),
        "thresholds": {
            "positive_bias_min": LONG_SEGMENT_POSITIVE_BIAS_FLAG_MIN,
            "upper_tail_miss_excess": LONG_SEGMENT_UPPER_MISS_EXCESS_FLAG,
            "exceedance_pred_minus_obs_gap": LONG_SEGMENT_EXCEEDANCE_GAP_FLAG,
        },
        "buckets": flags,
    }
