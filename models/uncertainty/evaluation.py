"""Stage C: Evaluation of prediction intervals, deadline-exceedance probabilities, and Monte Carlo."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd

from models.uncertainty.bucketing import bucket_label
from models.uncertainty.config import (
    DEADLINE_MARGINS_MIN,
    DEFAULT_MC_SEED,
    DEFAULT_MC_SIMULATIONS,
    DURATION_BUCKET_CODES,
    INTERVAL_SPECS,
)
from models.uncertainty.models import EmpiricalDurationModel, GaussianBaselineModel


def compute_interval_score(
    actual: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Standard Winkler / Gneiting-Raftery interval score (lower is better).

    IS_alpha(l, u; y) = (u - l) + (2/alpha)*(l - y)*1{y < l} + (2/alpha)*(y - u)*1{y > u}
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    y = np.asarray(actual, dtype=np.float64)
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    if np.any(hi < lo):
        raise ValueError("Upper interval bound must be >= lower interval bound")
    width = hi - lo
    below = np.maximum(lo - y, 0.0)
    above = np.maximum(y - hi, 0.0)
    return width + (2.0 / alpha) * (below + above)


def compute_brier_score(
    events: np.ndarray,
    predicted_probs: np.ndarray,
) -> float:
    """Compute Brier score = mean((p - y)^2) for binary outcomes y in {0, 1}."""
    y = np.asarray(events, dtype=np.float64)
    p = np.asarray(predicted_probs, dtype=np.float64)
    if y.shape != p.shape or y.ndim != 1 or y.size == 0:
        raise ValueError("events and predicted_probs must be non-empty 1-D arrays of equal length")
    return float(np.mean((p - y) ** 2))


def evaluate_prediction_intervals(
    eval_df: pd.DataFrame,
    u0: GaussianBaselineModel,
    u1: EmpiricalDurationModel,
    *,
    interval_specs: Sequence[tuple[str, float, float, float, float]] = INTERVAL_SPECS,
) -> pd.DataFrame:
    """Evaluate U0 and U1 prediction intervals overall and by duration bucket on evaluation data."""
    actual = eval_df["actual_delay_min"].to_numpy(dtype=np.float64, copy=False)
    pred = eval_df["predicted_delay_min"].to_numpy(dtype=np.float64, copy=False)
    codes = eval_df["duration_bucket"].to_numpy(dtype=np.int8, copy=False)
    journeys = eval_df["journey_id"].to_numpy()
    n_total = int(actual.size)
    if n_total == 0:
        raise ValueError("Evaluation DataFrame is empty")

    rows: list[dict[str, Any]] = []

    for interval_name, nominal, alpha, q_lo, q_hi in interval_specs:
        u0_lo, u0_hi = u0.prediction_intervals(pred, lower_q=q_lo, upper_q=q_hi)
        u1_lo, u1_hi = u1.prediction_intervals(
            pred, bucket_codes=codes, lower_q=q_lo, upper_q=q_hi
        )

        for model_label, lo, hi in (("U0", u0_lo, u0_hi), ("U1", u1_lo, u1_hi)):
            covered = (actual >= lo) & (actual <= hi)
            width = hi - lo
            score = compute_interval_score(actual, lo, hi, alpha)

            # Overall row.
            emp_cov = float(np.mean(covered))
            rows.append(
                {
                    "model": model_label,
                    "scope": "overall",
                    "bucket_code": -1,
                    "duration_bucket": "overall",
                    "interval_name": interval_name,
                    "nominal_coverage": float(nominal),
                    "alpha": float(alpha),
                    "lower_q": float(q_lo),
                    "upper_q": float(q_hi),
                    "n_samples": n_total,
                    "n_journeys": int(pd.Series(journeys).nunique()),
                    "empirical_coverage": emp_cov,
                    "coverage_error": emp_cov - float(nominal),
                    "abs_coverage_error": abs(emp_cov - float(nominal)),
                    "mean_width_min": float(np.mean(width)),
                    "mean_interval_score": float(np.mean(score)),
                }
            )

            # Per duration bucket rows.
            for code in DURATION_BUCKET_CODES:
                mask = codes == code
                cnt = int(np.count_nonzero(mask))
                if cnt == 0:
                    continue
                b_cov = float(np.mean(covered[mask]))
                rows.append(
                    {
                        "model": model_label,
                        "scope": "duration_bucket",
                        "bucket_code": int(code),
                        "duration_bucket": bucket_label(code),
                        "interval_name": interval_name,
                        "nominal_coverage": float(nominal),
                        "alpha": float(alpha),
                        "lower_q": float(q_lo),
                        "upper_q": float(q_hi),
                        "n_samples": cnt,
                        "n_journeys": int(pd.Series(journeys[mask]).nunique()),
                        "empirical_coverage": b_cov,
                        "coverage_error": b_cov - float(nominal),
                        "abs_coverage_error": abs(b_cov - float(nominal)),
                        "mean_width_min": float(np.mean(width[mask])),
                        "mean_interval_score": float(np.mean(score[mask])),
                    }
                )

    return pd.DataFrame(rows)


def evaluate_deadline_probabilities(
    eval_df: pd.DataFrame,
    u0: GaussianBaselineModel,
    u1: EmpiricalDurationModel,
    *,
    margins_min: Sequence[float] = DEADLINE_MARGINS_MIN,
) -> pd.DataFrame:
    """Evaluate hypothetical deadline-exceedance probabilities P(residual > M) for U0 and U1."""
    residuals = eval_df["residual_min"].to_numpy(dtype=np.float64, copy=False)
    codes = eval_df["duration_bucket"].to_numpy(dtype=np.int8, copy=False)
    journeys = eval_df["journey_id"].to_numpy()
    n_total = int(residuals.size)
    if n_total == 0:
        raise ValueError("Evaluation DataFrame is empty")

    rows: list[dict[str, Any]] = []

    for margin in margins_min:
        m_val = float(margin)
        exceeded = (residuals > m_val).astype(np.float64)

        u0_p_scalar = float(u0.deadline_exceedance_prob(m_val))
        u0_probs = np.full(n_total, u0_p_scalar, dtype=np.float64)
        u1_probs = np.asarray(
            u1.deadline_exceedance_prob(m_val, bucket_codes=codes), dtype=np.float64
        )

        for model_label, probs in (("U0", u0_probs), ("U1", u1_probs)):
            mean_p = float(np.mean(probs))
            obs_f = float(np.mean(exceeded))
            brier = compute_brier_score(exceeded, probs)
            cal_gap = mean_p - obs_f
            rows.append(
                {
                    "model": model_label,
                    "scope": "overall",
                    "bucket_code": -1,
                    "duration_bucket": "overall",
                    "margin_min": m_val,
                    "n_samples": n_total,
                    "n_journeys": int(pd.Series(journeys).nunique()),
                    "mean_predicted_prob": mean_p,
                    "observed_exceedance_freq": obs_f,
                    "brier_score": brier,
                    "calibration_gap": cal_gap,
                    "abs_calibration_gap": abs(cal_gap),
                }
            )

            for code in DURATION_BUCKET_CODES:
                mask = codes == code
                cnt = int(np.count_nonzero(mask))
                if cnt == 0:
                    continue
                b_p = probs[mask]
                b_y = exceeded[mask]
                b_mean_p = float(np.mean(b_p))
                b_obs = float(np.mean(b_y))
                b_brier = compute_brier_score(b_y, b_p)
                b_gap = b_mean_p - b_obs
                rows.append(
                    {
                        "model": model_label,
                        "scope": "duration_bucket",
                        "bucket_code": int(code),
                        "duration_bucket": bucket_label(code),
                        "margin_min": m_val,
                        "n_samples": cnt,
                        "n_journeys": int(pd.Series(journeys[mask]).nunique()),
                        "mean_predicted_prob": b_mean_p,
                        "observed_exceedance_freq": b_obs,
                        "brier_score": b_brier,
                        "calibration_gap": b_gap,
                        "abs_calibration_gap": abs(b_gap),
                    }
                )

    return pd.DataFrame(rows)


def run_monte_carlo_demonstration(
    u1: EmpiricalDurationModel,
    *,
    margins_min: Sequence[float] = DEADLINE_MARGINS_MIN,
    n_simulations: int = DEFAULT_MC_SIMULATIONS,
    seed: int = DEFAULT_MC_SEED,
) -> pd.DataFrame:
    """Distribution-level Monte Carlo sampling from U1 (10,000 draws per bucket, seed 42).

    Reuses the simulated draws at the bucket distribution level rather than drawing
    separately per evaluation pair, and compares Monte Carlo P(residual > M) against
    exact empirical P(residual > M).
    """
    if n_simulations <= 0:
        raise ValueError(f"n_simulations must be positive, got {n_simulations}")

    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []

    for code in DURATION_BUCKET_CODES:
        dist = u1.buckets[code]
        draws = dist.sample(n_simulations, rng=rng)
        draws_sorted = np.sort(draws)

        for margin in margins_min:
            m_val = float(margin)
            exact_p = float(dist.exceedance_prob(m_val))
            idx = int(np.searchsorted(draws_sorted, m_val, side="right"))
            mc_p = float((n_simulations - idx) / float(n_simulations))
            diff = mc_p - exact_p
            # Standard binomial Monte Carlo standard error at the exact probability.
            mc_se = float(np.sqrt(max(exact_p * (1.0 - exact_p), 0.0) / n_simulations))
            rows.append(
                {
                    "bucket_code": int(code),
                    "duration_bucket": dist.label,
                    "margin_min": m_val,
                    "n_simulations": int(n_simulations),
                    "seed": int(seed),
                    "calibration_n_samples": int(dist.n_samples),
                    "used_pooled_fallback": bool(dist.used_pooled_fallback),
                    "exact_empirical_prob": exact_p,
                    "monte_carlo_prob": mc_p,
                    "diff_mc_minus_exact": diff,
                    "abs_diff": abs(diff),
                    "theoretical_mc_se": mc_se,
                }
            )

    return pd.DataFrame(rows)
