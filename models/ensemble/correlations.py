"""Experiment A: Residual correlations and prediction disagreement across H4, G1, and G4.

Computes pairwise:
  1. Pearson correlation of signed residuals (e = actual - predicted)
  2. Spearman correlation of signed residuals
  3. Pearson correlation of absolute residuals (a = |e|)
  4. Spearman correlation of absolute residuals
  5. Pearson & Spearman correlation of predictions (supplementary diagnostic)
  6. Mean, median, P90, and P95 absolute prediction disagreement |pred_A - pred_B|

Explicitly handles constant/zero-variance arrays and undefined correlations without
emitting NaN-division warnings or silent crashes.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from models.ensemble.config import (
    BASE_MODELS,
    MIN_CORRELATION_SUBGROUP_JOURNEYS,
    MIN_CORRELATION_SUBGROUP_PAIRS,
)
from models.ensemble.metrics import exact_linear_quantiles, validate_1d_finite

CONSTANT_STD_TOL = 1e-15


def safe_pearson(x: np.ndarray, y: np.ndarray) -> tuple[float, str | None]:
    """Compute Pearson correlation safely, handling constant arrays explicitly."""
    xa = validate_1d_finite("x", x)
    ya = validate_1d_finite("y", y)
    if xa.shape != ya.shape:
        raise ValueError(f"Shape mismatch: x={xa.shape} vs y={ya.shape}")
    n = int(xa.size)
    if n < 2:
        return math.nan, "insufficient_samples (<2)"

    dx = xa - float(np.mean(xa))
    dy = ya - float(np.mean(ya))
    sx = float(np.sqrt(np.dot(dx, dx)))
    sy = float(np.sqrt(np.dot(dy, dy)))
    if sx <= CONSTANT_STD_TOL and sy <= CONSTANT_STD_TOL:
        return math.nan, "both_arrays_constant"
    if sx <= CONSTANT_STD_TOL:
        return math.nan, "first_array_constant"
    if sy <= CONSTANT_STD_TOL:
        return math.nan, "second_array_constant"

    r = float(np.dot(dx, dy) / (sx * sy))
    # Clamp minor floating-point overshoot beyond [-1, 1].
    if r > 1.0:
        r = 1.0
    elif r < -1.0:
        r = -1.0
    return r, None


def safe_spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, str | None]:
    """Compute Spearman rank correlation safely, handling constant arrays explicitly."""
    xa = validate_1d_finite("x", x)
    ya = validate_1d_finite("y", y)
    if xa.shape != ya.shape:
        raise ValueError(f"Shape mismatch: x={xa.shape} vs y={ya.shape}")
    if xa.size < 2:
        return math.nan, "insufficient_samples (<2)"

    rx = rankdata(xa, method="average")
    ry = rankdata(ya, method="average")
    return safe_pearson(rx, ry)


def _correlation_matrix_from_dict(
    arrays: Mapping[str, np.ndarray],
    model_order: Sequence[str],
    *,
    method: str,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Build symmetric correlation matrix and record any undefined-entry reasons."""
    if method not in {"pearson", "spearman"}:
        raise ValueError(f"Unsupported correlation method: {method!r}")

    prepared: dict[str, np.ndarray] = {}
    for m in model_order:
        arr = validate_1d_finite(m, arrays[m])
        if method == "spearman":
            prepared[m] = rankdata(arr, method="average") if arr.size >= 2 else arr
        else:
            prepared[m] = arr

    k = len(model_order)
    mat = np.full((k, k), np.nan, dtype=np.float64)
    undefined: dict[str, str] = {}

    for i, mi in enumerate(model_order):
        for j in range(i, k):
            mj = model_order[j]
            r, reason = safe_pearson(prepared[mi], prepared[mj])
            mat[i, j] = r
            mat[j, i] = r
            if reason is not None:
                undefined[f"{mi}__vs__{mj}"] = reason

    df = pd.DataFrame(mat, index=list(model_order), columns=list(model_order))
    df.index.name = "model"
    return df, undefined


def compute_prediction_disagreement(
    predictions: Mapping[str, np.ndarray],
    model_order: Sequence[str] = BASE_MODELS,
) -> pd.DataFrame:
    """Compute pairwise |pred_A - pred_B| summary statistics plus prediction correlations."""
    rows: list[dict[str, Any]] = []
    for i, m_a in enumerate(model_order):
        pa = validate_1d_finite(m_a, predictions[m_a])
        for j in range(i + 1, len(model_order)):
            m_b = model_order[j]
            pb = validate_1d_finite(m_b, predictions[m_b])
            diff = np.abs(pa - pb)
            q = exact_linear_quantiles(diff, (0.50, 0.90, 0.95))
            pred_pearson, pred_p_reason = safe_pearson(pa, pb)
            pred_spearman, pred_s_reason = safe_spearman(pa, pb)
            rows.append(
                {
                    "model_a": m_a,
                    "model_b": m_b,
                    "pair_count": int(diff.size),
                    "mean_abs_disagreement_min": float(np.mean(diff)),
                    "median_abs_disagreement_min": q[0.50],
                    "p90_abs_disagreement_min": q[0.90],
                    "p95_abs_disagreement_min": q[0.95],
                    "max_abs_disagreement_min": float(np.max(diff)),
                    "prediction_pearson": pred_pearson,
                    "prediction_pearson_status": "ok" if pred_p_reason is None else pred_p_reason,
                    "prediction_spearman": pred_spearman,
                    "prediction_spearman_status": "ok" if pred_s_reason is None else pred_s_reason,
                }
            )
    return pd.DataFrame(rows)


@dataclass
class CorrelationBundle:
    """Complete Experiment A outputs."""

    signed_pearson: pd.DataFrame
    signed_spearman: pd.DataFrame
    absolute_pearson: pd.DataFrame
    absolute_spearman: pd.DataFrame
    prediction_pearson: pd.DataFrame
    prediction_spearman: pd.DataFrame
    prediction_disagreement: pd.DataFrame
    subgroup_correlations: pd.DataFrame
    undefined_notes: dict[str, dict[str, str]]


def compute_error_correlations(
    actual_delay_min: np.ndarray,
    predictions: Mapping[str, np.ndarray],
    *,
    model_order: Sequence[str] = BASE_MODELS,
    subgroup_slices: Mapping[str, Mapping[str, np.ndarray]] | None = None,
    journey_ids: np.ndarray | None = None,
) -> CorrelationBundle:
    """Run Experiment A on overall validation set and optional adequate subgroups."""
    actual = validate_1d_finite("actual_delay_min", actual_delay_min)
    signed_errors: dict[str, np.ndarray] = {}
    abs_errors: dict[str, np.ndarray] = {}
    preds_clean: dict[str, np.ndarray] = {}

    for m in model_order:
        p = validate_1d_finite(m, predictions[m])
        if p.shape != actual.shape:
            raise ValueError(f"Prediction array for {m!r} has shape {p.shape} != {actual.shape}")
        preds_clean[m] = p
        e = actual - p
        signed_errors[m] = e
        abs_errors[m] = np.abs(e)

    sp_df, sp_undef = _correlation_matrix_from_dict(signed_errors, model_order, method="pearson")
    ss_df, ss_undef = _correlation_matrix_from_dict(signed_errors, model_order, method="spearman")
    ap_df, ap_undef = _correlation_matrix_from_dict(abs_errors, model_order, method="pearson")
    as_df, as_undef = _correlation_matrix_from_dict(abs_errors, model_order, method="spearman")
    pp_df, pp_undef = _correlation_matrix_from_dict(preds_clean, model_order, method="pearson")
    ps_df, ps_undef = _correlation_matrix_from_dict(preds_clean, model_order, method="spearman")
    dis_df = compute_prediction_disagreement(preds_clean, model_order=model_order)

    sub_rows: list[dict[str, Any]] = []
    if subgroup_slices:
        for dimension, bins in subgroup_slices.items():
            for bin_label, mask in bins.items():
                mask_arr = np.asarray(mask, dtype=bool)
                n_pairs = int(np.count_nonzero(mask_arr))
                n_journeys = (
                    int(np.unique(journey_ids[mask_arr]).size)
                    if journey_ids is not None and n_pairs > 0
                    else None
                )
                adequate = n_pairs >= MIN_CORRELATION_SUBGROUP_PAIRS and (
                    n_journeys is None or n_journeys >= MIN_CORRELATION_SUBGROUP_JOURNEYS
                )
                for i, m_a in enumerate(model_order):
                    for j in range(i + 1, len(model_order)):
                        m_b = model_order[j]
                        if not adequate:
                            sub_rows.append(
                                {
                                    "dimension": dimension,
                                    "bin": bin_label,
                                    "model_a": m_a,
                                    "model_b": m_b,
                                    "pair_count": n_pairs,
                                    "journey_count": n_journeys,
                                    "adequate_sample": False,
                                    "signed_pearson": math.nan,
                                    "signed_spearman": math.nan,
                                    "abs_pearson": math.nan,
                                    "abs_spearman": math.nan,
                                    "mean_abs_disagreement_min": math.nan,
                                    "median_abs_disagreement_min": math.nan,
                                    "status": "skipped_small_sample",
                                }
                            )
                            continue

                        ea = signed_errors[m_a][mask_arr]
                        eb = signed_errors[m_b][mask_arr]
                        aa = abs_errors[m_a][mask_arr]
                        ab = abs_errors[m_b][mask_arr]
                        diff = np.abs(preds_clean[m_a][mask_arr] - preds_clean[m_b][mask_arr])

                        r_sp, r_sp_err = safe_pearson(ea, eb)
                        r_ss, r_ss_err = safe_spearman(ea, eb)
                        r_ap, r_ap_err = safe_pearson(aa, ab)
                        r_as, r_as_err = safe_spearman(aa, ab)
                        q_diff = exact_linear_quantiles(diff, (0.50,))
                        reasons = [x for x in (r_sp_err, r_ss_err, r_ap_err, r_as_err) if x]
                        sub_rows.append(
                            {
                                "dimension": dimension,
                                "bin": bin_label,
                                "model_a": m_a,
                                "model_b": m_b,
                                "pair_count": n_pairs,
                                "journey_count": n_journeys,
                                "adequate_sample": True,
                                "signed_pearson": r_sp,
                                "signed_spearman": r_ss,
                                "abs_pearson": r_ap,
                                "abs_spearman": r_as,
                                "mean_abs_disagreement_min": float(np.mean(diff)),
                                "median_abs_disagreement_min": q_diff[0.50],
                                "status": "ok" if not reasons else "; ".join(sorted(set(reasons))),
                            }
                        )

    sub_df = pd.DataFrame(sub_rows)
    return CorrelationBundle(
        signed_pearson=sp_df,
        signed_spearman=ss_df,
        absolute_pearson=ap_df,
        absolute_spearman=as_df,
        prediction_pearson=pp_df,
        prediction_spearman=ps_df,
        prediction_disagreement=dis_df,
        subgroup_correlations=sub_df,
        undefined_notes={
            "signed_pearson": sp_undef,
            "signed_spearman": ss_undef,
            "absolute_pearson": ap_undef,
            "absolute_spearman": as_undef,
            "prediction_pearson": pp_undef,
            "prediction_spearman": ps_undef,
        },
    )
