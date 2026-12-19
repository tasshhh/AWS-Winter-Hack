"""Exact float64 residual metrics, bucketing, weighted quantiles, and matched stratification."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from contract import (
    DELAY_EDGES,
    DPD_EDGES,
    DURATION_EDGES,
    FLOAT32_EQ_TOL,
    RH_EDGES,
    VIS_EDGES,
    WIND_EDGES,
)

# Column order for residual_groups.csv
GROUP_METRIC_COLUMNS = (
    "table_name",
    "group_label",
    "sort_order",
    "pairs",
    "distinct_journeys",
    "distinct_trains",
    "distinct_dates",
    "share_of_population",
    "mean_signed_residual_min",
    "median_signed_residual_min",
    "sd_signed_residual_min",
    "pair_mae_min",
    "journey_mae_min",
    "train_mae_min",
    "rmse_min",
    "p90_abs_error_min",
    "p99_abs_error_min",
    "p90_signed_residual_min",
    "count_r_gt_15",
    "rate_r_gt_15",
    "count_r_gt_30",
    "rate_r_gt_30",
    "count_r_gt_60",
    "rate_r_gt_60",
)


def compute_residuals(actual: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    """Signed residual r = actual - predicted in float64 (+ means arrived later than predicted)."""
    a = np.asarray(actual, dtype=np.float64)
    p = np.asarray(predicted, dtype=np.float64)
    return a - p


def encode_int_codes(values: Sequence[Any] | np.ndarray) -> tuple[np.ndarray, int]:
    """Deterministically encode values into contiguous int32 codes [0..K-1]."""
    codes, uniques = pd.factorize(values, sort=False)
    return codes.astype(np.int32, copy=False), int(len(uniques))


def compute_group_mae(abs_err: np.ndarray, group_codes: np.ndarray) -> float:
    """Equal-weight mean of per-group MAEs (each group's MAE computed first, then averaged equally)."""
    if abs_err.size == 0:
        return float("nan")
    # Re-factorize subset codes via np.unique to avoid zero-count bins and keep memory small
    _, inv = np.unique(group_codes, return_inverse=True)
    n_groups = int(inv.max()) + 1
    sums = np.bincount(inv, weights=abs_err, minlength=n_groups)
    counts = np.bincount(inv, minlength=n_groups)
    return float(np.mean(sums / counts))


def compute_residual_stats(
    residuals: np.ndarray,
    journey_codes: np.ndarray,
    train_codes: np.ndarray,
    date_codes: np.ndarray,
    *,
    total_population: int,
    table_name: str,
    group_label: str,
    sort_order: int,
) -> dict[str, Any]:
    """Compute all required residual metrics for a subgroup. Empty groups receive None metrics."""
    n = int(residuals.size)
    if n == 0:
        return {
            "table_name": table_name,
            "group_label": group_label,
            "sort_order": int(sort_order),
            "pairs": 0,
            "distinct_journeys": 0,
            "distinct_trains": 0,
            "distinct_dates": 0,
            "share_of_population": 0.0,
            "mean_signed_residual_min": None,
            "median_signed_residual_min": None,
            "sd_signed_residual_min": None,
            "pair_mae_min": None,
            "journey_mae_min": None,
            "train_mae_min": None,
            "rmse_min": None,
            "p90_abs_error_min": None,
            "p99_abs_error_min": None,
            "p90_signed_residual_min": None,
            "count_r_gt_15": 0,
            "rate_r_gt_15": None,
            "count_r_gt_30": 0,
            "rate_r_gt_30": None,
            "count_r_gt_60": 0,
            "rate_r_gt_60": None,
        }

    r = np.asarray(residuals, dtype=np.float64)
    abs_r = np.abs(r)

    mean_r = float(np.mean(r))
    # Population SD (ddof=0) as explicitly requested ("population SD")
    sd_r = float(np.std(r, ddof=0))
    pair_mae = float(np.mean(abs_r))
    rmse = float(np.sqrt(np.mean(r * r)))

    q_r = np.quantile(r, [0.5, 0.9], method="linear")
    median_r = float(q_r[0])
    p90_r = float(q_r[1])

    q_abs = np.quantile(abs_r, [0.9, 0.99], method="linear")
    p90_abs = float(q_abs[0])
    p99_abs = float(q_abs[1])

    c15 = int(np.count_nonzero(r > 15.0))
    c30 = int(np.count_nonzero(r > 30.0))
    c60 = int(np.count_nonzero(r > 60.0))

    # Distinct counts and equal-weight group MAEs
    _, j_inv = np.unique(journey_codes, return_inverse=True)
    n_journeys = int(j_inv.max()) + 1
    j_sums = np.bincount(j_inv, weights=abs_r, minlength=n_journeys)
    j_cnts = np.bincount(j_inv, minlength=n_journeys)
    journey_mae = float(np.mean(j_sums / j_cnts))

    _, t_inv = np.unique(train_codes, return_inverse=True)
    n_trains = int(t_inv.max()) + 1
    t_sums = np.bincount(t_inv, weights=abs_r, minlength=n_trains)
    t_cnts = np.bincount(t_inv, minlength=n_trains)
    train_mae = float(np.mean(t_sums / t_cnts))

    n_dates = int(np.unique(date_codes).size)

    return {
        "table_name": table_name,
        "group_label": group_label,
        "sort_order": int(sort_order),
        "pairs": n,
        "distinct_journeys": n_journeys,
        "distinct_trains": n_trains,
        "distinct_dates": n_dates,
        "share_of_population": float(n / total_population) if total_population > 0 else 0.0,
        "mean_signed_residual_min": mean_r,
        "median_signed_residual_min": median_r,
        "sd_signed_residual_min": sd_r,
        "pair_mae_min": pair_mae,
        "journey_mae_min": journey_mae,
        "train_mae_min": train_mae,
        "rmse_min": rmse,
        "p90_abs_error_min": p90_abs,
        "p99_abs_error_min": p99_abs,
        "p90_signed_residual_min": p90_r,
        "count_r_gt_15": c15,
        "rate_r_gt_15": float(c15 / n),
        "count_r_gt_30": c30,
        "rate_r_gt_30": float(c30 / n),
        "count_r_gt_60": c60,
        "rate_r_gt_60": float(c60 / n),
    }


def weighted_quantile_step(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Weighted empirical quantile using lower-inverse CDF convention:
    smallest x with cumulative normalized weight >= q (weights > 0).
    """
    if not (0.0 <= q <= 1.0):
        raise ValueError(f"q must be in [0, 1], got {q}")
    v = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    pos = w > 0.0
    v = v[pos]
    w = w[pos]
    if v.size == 0:
        return float("nan")
    order = np.argsort(v, kind="mergesort")
    v_s = v[order]
    w_s = w[order]
    total_w = float(np.sum(w_s))
    cdf = np.cumsum(w_s) / total_w
    idx = int(np.searchsorted(cdf, q, side="left"))
    if idx >= v_s.size:
        idx = v_s.size - 1
    return float(v_s[idx])


def bucket_left_inclusive(
    values: np.ndarray,
    edges: Sequence[float],
    labels: Sequence[str],
    *,
    missing_label: str = "missing",
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Left-inclusive intervals with open outer tails: (-inf, e0), [e0, e1), ..., [e_{k-1}, +inf).
    Exact edge values enter the higher bucket (np.searchsorted(..., side='right')).
    NaN/nonfinite values map to missing_label (index = len(labels)).
    """
    if len(labels) != len(edges) + 1:
        raise ValueError("labels must have length len(edges) + 1")
    arr = np.asarray(values, dtype=np.float64)
    edge_arr = np.asarray(edges, dtype=np.float64)
    codes = np.full(arr.shape[0], len(labels), dtype=np.int16)
    valid = np.isfinite(arr)
    if np.any(valid):
        codes[valid] = np.searchsorted(edge_arr, arr[valid], side="right").astype(np.int16)
    all_labels = tuple(labels) + (missing_label,)
    return codes, all_labels


def duration_bucket_codes(duration_min: np.ndarray) -> tuple[np.ndarray, tuple[str, ...]]:
    labels = ("<30m", "[30,60)m", "[60,120)m", "[120,240)m", "[240,480)m", ">=480m")
    return bucket_left_inclusive(duration_min, DURATION_EDGES, labels, missing_label="missing")


def delay_bucket_codes(delay_min: np.ndarray) -> tuple[np.ndarray, tuple[str, ...]]:
    labels = ("<0m", "[0,15)m", "[15,30)m", "[30,60)m", "[60,120)m", "[120,240)m", ">=240m")
    return bucket_left_inclusive(delay_min, DELAY_EDGES, labels, missing_label="missing")


def dpd_bucket_codes(dpd_c: np.ndarray) -> tuple[np.ndarray, tuple[str, ...]]:
    labels = ("<0C", "[0,1)C", "[1,2)C", "[2,4)C", ">=4C")
    return bucket_left_inclusive(dpd_c, DPD_EDGES, labels, missing_label="missing")


def rh_bucket_codes(rh_pct: np.ndarray) -> tuple[np.ndarray, tuple[str, ...]]:
    labels = ("<80%", "[80,90)%", "[90,95)%", ">=95%")
    return bucket_left_inclusive(rh_pct, RH_EDGES, labels, missing_label="missing")


def wind_bucket_codes(wind_kmh: np.ndarray) -> tuple[np.ndarray, tuple[str, ...]]:
    labels = ("<5km/h", "[5,10)km/h", "[10,20)km/h", ">=20km/h")
    return bucket_left_inclusive(wind_kmh, WIND_EDGES, labels, missing_label="missing")


def route_fraction_bucket_codes(
    frac: np.ndarray,
    cov: np.ndarray,
    *,
    require_full_coverage: bool = False,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Bucket route fog fraction into {0}, (0,0.25], (0.25,0.50], (0.50,0.75], (0.75,1], plus missing."""
    f = np.asarray(frac, dtype=np.float64)
    c = np.asarray(cov, dtype=np.float64)
    if require_full_coverage:
        labels = ("0", "(0,0.25]", "(0.25,0.50]", "(0.50,0.75]", "(0.75,1]", "partial_coverage", "missing")
        codes = np.full(f.shape[0], 6, dtype=np.int16)
        partial = np.isfinite(c) & (c > 0.0) & (c < 1.0 - FLOAT32_EQ_TOL)
        codes[partial] = 5
        valid = np.isfinite(f) & np.isfinite(c) & (c >= 1.0 - FLOAT32_EQ_TOL)
    else:
        labels = ("0", "(0,0.25]", "(0.25,0.50]", "(0.50,0.75]", "(0.75,1]", "missing")
        codes = np.full(f.shape[0], 5, dtype=np.int16)
        valid = np.isfinite(f) & np.isfinite(c) & (c > 0.0)

    if np.any(valid):
        fv = f[valid]
        out = np.empty(fv.shape[0], dtype=np.int16)
        out[fv == 0.0] = 0
        out[(fv > 0.0) & (fv <= 0.25)] = 1
        out[(fv > 0.25) & (fv <= 0.50)] = 2
        out[(fv > 0.50) & (fv <= 0.75)] = 3
        out[fv > 0.75] = 4
        codes[valid] = out
    return codes, labels


def primary_exposure_codes(
    frac: np.ndarray,
    cov: np.ndarray,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Primary exposure among fully covered routes with intermediate stops:
    0 -> zero_fog (cov==1 & frac==0)
    1 -> intermediate_fog (cov==1 & 0 < frac < 0.5)
    2 -> high_fog (cov==1 & frac >= 0.5)
    3 -> partial_coverage (0 < cov < 1)
    4 -> missing_or_no_intermediates (cov is null or cov == 0 or frac is null)
    """
    f = np.asarray(frac, dtype=np.float64)
    c = np.asarray(cov, dtype=np.float64)
    labels = (
        "full_cov_frac_0",
        "full_cov_frac_0_to_lt_0.50",
        "full_cov_frac_ge_0.50",
        "partial_coverage",
        "missing_or_no_intermediates",
    )
    codes = np.full(f.shape[0], 4, dtype=np.int16)
    partial = np.isfinite(c) & (c > 0.0) & (c < 1.0 - FLOAT32_EQ_TOL)
    codes[partial] = 3
    full_valid = np.isfinite(f) & np.isfinite(c) & (c >= 1.0 - FLOAT32_EQ_TOL)
    codes[full_valid & (f == 0.0)] = 0
    codes[full_valid & (f > 0.0) & (f < 0.5)] = 1
    codes[full_valid & (f >= 0.5)] = 2
    return codes, labels


def streak_bucket_codes(streak: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, tuple[str, ...]]:
    """Longest potential fog streak: 0, 1, 2, 3+, missing."""
    s = np.asarray(streak, dtype=np.float64)
    c = np.asarray(cov, dtype=np.float64)
    labels = ("0", "1", "2", "3+", "missing")
    codes = np.full(s.shape[0], 4, dtype=np.int16)
    valid = np.isfinite(s) & np.isfinite(c) & (c > 0.0)
    if np.any(valid):
        sv = s[valid]
        out = np.empty(sv.shape[0], dtype=np.int16)
        out[sv <= 0.0] = 0
        out[sv == 1.0] = 1
        out[sv == 2.0] = 2
        out[sv >= 3.0] = 3
        codes[valid] = out
    return codes, labels


def metar_visibility_bucket_codes(
    available: np.ndarray,
    visibility_m: np.ndarray,
    cavok_flag: np.ndarray,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """METAR visibility buckets respecting CAVOK and unavailable semantics.
    Edges: 500, 1000, 3000 (left-inclusive: <500, [500,1000), [1000,3000), >=3000).
    CAVOK (available==1 & cavok_flag==1) is placed in 'cavok_ge_10000m' (distinct from unavailable).
    Unavailable (available!=1) -> 'unavailable'.
    Available but unparsed numeric visibility & not CAVOK -> 'available_vis_missing'.
    """
    avail = np.asarray(available, dtype=np.float64) == 1.0
    vis = np.asarray(visibility_m, dtype=np.float64)
    cavok = np.asarray(cavok_flag, dtype=np.float64) == 1.0
    labels = (
        "<500m",
        "[500,1000)m",
        "[1000,3000)m",
        ">=3000m",
        "cavok_ge_10000m",
        "available_vis_missing",
        "unavailable",
    )
    codes = np.full(avail.shape[0], 6, dtype=np.int16)
    codes[avail] = 5
    codes[avail & cavok] = 4
    num_valid = avail & np.isfinite(vis) & (~cavok)
    if np.any(num_valid):
        codes[num_valid] = np.searchsorted(
            np.asarray(VIS_EDGES, dtype=np.float64), vis[num_valid], side="right"
        ).astype(np.int16)
    return codes, labels


def metar_fg_bucket_codes(
    available: np.ndarray,
    fg_flag: np.ndarray,
) -> tuple[np.ndarray, tuple[str, ...]]:
    avail = np.asarray(available, dtype=np.float64) == 1.0
    fg = np.asarray(fg_flag, dtype=np.float64)
    labels = ("fg_0_observed", "fg_1_observed", "available_fg_missing", "unavailable")
    codes = np.full(avail.shape[0], 3, dtype=np.int16)
    codes[avail] = 2
    codes[avail & (fg == 0.0)] = 0
    codes[avail & (fg == 1.0)] = 1
    return codes, labels


def binary_flag_bucket_codes(flag: np.ndarray) -> tuple[np.ndarray, tuple[str, ...]]:
    arr = np.asarray(flag, dtype=np.float64)
    labels = ("0", "1", "missing")
    codes = np.full(arr.shape[0], 2, dtype=np.int16)
    codes[arr == 0.0] = 0
    codes[arr == 1.0] = 1
    return codes, labels


def run_matched_stratification(
    *,
    residuals: np.ndarray,
    high_mask: np.ndarray,
    zero_mask: np.ndarray,
    stratum_keys: Sequence[np.ndarray],
    date_codes: np.ndarray,
    date_labels: Sequence[str],
    journey_codes: np.ndarray,
    train_codes: np.ndarray,
    analysis_name: str,
) -> dict[str, Any]:
    """Matched contrast between high_mask and zero_mask within exact strata.

    Retains only strata containing at least one high row AND at least one zero row.
    Row weights in retained stratum s:
        mass_s = min(n_high_s, n_zero_s)
        w_high_row = mass_s / n_high_s
        w_zero_row = mass_s / n_zero_s
    Thus both groups receive identical mass = mass_s in every retained stratum, and
    total mass = sum_s min(n_high_s, n_zero_s) for each group.
    """
    r = np.asarray(residuals, dtype=np.float64)
    hi = np.asarray(high_mask, dtype=bool)
    lo = np.asarray(zero_mask, dtype=bool)
    if np.any(hi & lo):
        raise ValueError("high_mask and zero_mask must be mutually exclusive")

    elig = hi | lo
    n_elig_high = int(np.count_nonzero(hi))
    n_elig_zero = int(np.count_nonzero(lo))
    n_elig_total = n_elig_high + n_elig_zero

    if n_elig_high == 0 or n_elig_zero == 0:
        return _empty_matched_result(
            analysis_name=analysis_name,
            n_elig_high=n_elig_high,
            n_elig_zero=n_elig_zero,
            n_total_strata=0,
        )

    # Subset to eligible rows (high or zero)
    elig_idx = np.flatnonzero(elig)
    r_e = r[elig_idx]
    hi_e = hi[elig_idx]
    d_e = date_codes[elig_idx]
    j_e = journey_codes[elig_idx]
    t_e = train_codes[elig_idx]

    # Build exact integer stratum codes from the tuple of integer keys
    key_df = pd.DataFrame({f"k{i}": np.asarray(k)[elig_idx] for i, k in enumerate(stratum_keys)})
    strata_codes = pd.MultiIndex.from_frame(key_df).codes
    # Factorize cleanly via groupby ngroup to handle any number of columns without overflow
    if hasattr(strata_codes, "to_numpy"):
        pass
    stratum_id = key_df.groupby(list(key_df.columns), sort=False, observed=True).ngroup().to_numpy(dtype=np.int64)
    n_total_strata = int(stratum_id.max()) + 1

    n_hi_per_s = np.bincount(stratum_id, weights=hi_e.astype(np.int64), minlength=n_total_strata).astype(np.int64)
    n_lo_per_s = np.bincount(stratum_id, weights=(~hi_e).astype(np.int64), minlength=n_total_strata).astype(np.int64)

    retained_s = (n_hi_per_s > 0) & (n_lo_per_s > 0)
    n_retained_strata = int(np.count_nonzero(retained_s))
    if n_retained_strata == 0:
        return _empty_matched_result(
            analysis_name=analysis_name,
            n_elig_high=n_elig_high,
            n_elig_zero=n_elig_zero,
            n_total_strata=n_total_strata,
        )

    mass_per_s = np.minimum(n_hi_per_s, n_lo_per_s).astype(np.float64)
    total_mass = float(np.sum(mass_per_s[retained_s]))

    row_retained = retained_s[stratum_id]
    s_ret = stratum_id[row_retained]
    r_ret = r_e[row_retained]
    hi_ret = hi_e[row_retained]
    d_ret = d_e[row_retained]
    j_ret = j_e[row_retained]
    t_ret = t_e[row_retained]

    w_hi_s = np.zeros(n_total_strata, dtype=np.float64)
    w_lo_s = np.zeros(n_total_strata, dtype=np.float64)
    w_hi_s[retained_s] = mass_per_s[retained_s] / n_hi_per_s[retained_s]
    w_lo_s[retained_s] = mass_per_s[retained_s] / n_lo_per_s[retained_s]

    weights = np.where(hi_ret, w_hi_s[s_ret], w_lo_s[s_ret])

    hi_sel = hi_ret
    lo_sel = ~hi_ret

    r_hi = r_ret[hi_sel]
    w_hi = weights[hi_sel]
    r_lo = r_ret[lo_sel]
    w_lo = weights[lo_sel]

    abs_hi = np.abs(r_hi)
    abs_lo = np.abs(r_lo)

    w_sum_hi = float(np.sum(w_hi))
    w_sum_lo = float(np.sum(w_lo))

    mean_hi = float(np.sum(w_hi * r_hi) / w_sum_hi)
    mean_lo = float(np.sum(w_lo * r_lo) / w_sum_lo)

    mae_hi = float(np.sum(w_hi * abs_hi) / w_sum_hi)
    mae_lo = float(np.sum(w_lo * abs_lo) / w_sum_lo)

    rmse_hi = float(np.sqrt(np.sum(w_hi * r_hi * r_hi) / w_sum_hi))
    rmse_lo = float(np.sqrt(np.sum(w_lo * r_lo * r_lo) / w_sum_lo))

    gt15_hi = float(np.sum(w_hi * (r_hi > 15.0)) / w_sum_hi)
    gt15_lo = float(np.sum(w_lo * (r_lo > 15.0)) / w_sum_lo)
    gt30_hi = float(np.sum(w_hi * (r_hi > 30.0)) / w_sum_hi)
    gt30_lo = float(np.sum(w_lo * (r_lo > 30.0)) / w_sum_lo)
    gt60_hi = float(np.sum(w_hi * (r_hi > 60.0)) / w_sum_hi)
    gt60_lo = float(np.sum(w_lo * (r_lo > 60.0)) / w_sum_lo)

    med_hi = weighted_quantile_step(r_hi, w_hi, 0.5)
    med_lo = weighted_quantile_step(r_lo, w_lo, 0.5)
    p90_abs_hi = weighted_quantile_step(abs_hi, w_hi, 0.9)
    p90_abs_lo = weighted_quantile_step(abs_lo, w_lo, 0.9)
    p90_sig_hi = weighted_quantile_step(r_hi, w_hi, 0.9)
    p90_sig_lo = weighted_quantile_step(r_lo, w_lo, 0.9)

    n_ret_high = int(r_hi.size)
    n_ret_zero = int(r_lo.size)
    n_ret_total = n_ret_high + n_ret_zero

    # Raw (unmatched) metrics on the FULL eligible high vs zero population for direct side-by-side comparison
    r_raw_hi = r[hi]
    r_raw_lo = r[lo]
    raw_mean_hi = float(np.mean(r_raw_hi))
    raw_mean_lo = float(np.mean(r_raw_lo))
    raw_med_hi = float(np.quantile(r_raw_hi, 0.5, method="linear"))
    raw_med_lo = float(np.quantile(r_raw_lo, 0.5, method="linear"))
    raw_mae_hi = float(np.mean(np.abs(r_raw_hi)))
    raw_mae_lo = float(np.mean(np.abs(r_raw_lo)))
    raw_p90_abs_hi = float(np.quantile(np.abs(r_raw_hi), 0.9, method="linear"))
    raw_p90_abs_lo = float(np.quantile(np.abs(r_raw_lo), 0.9, method="linear"))
    raw_gt30_hi = float(np.mean(r_raw_hi > 30.0))
    raw_gt30_lo = float(np.mean(r_raw_lo > 30.0))

    # Support by IST date among retained rows
    support_by_date: list[dict[str, Any]] = []
    for d_idx, d_str in enumerate(date_labels):
        dm = d_ret == d_idx
        dm_hi = dm & hi_sel
        dm_lo = dm & lo_sel
        support_by_date.append(
            {
                "date_ist": d_str,
                "retained_high_pairs": int(np.count_nonzero(dm_hi)),
                "retained_zero_pairs": int(np.count_nonzero(dm_lo)),
                "retained_high_weight": float(np.sum(weights[dm_hi])),
                "retained_zero_weight": float(np.sum(weights[dm_lo])),
            }
        )

    return {
        "analysis_name": analysis_name,
        "quantile_convention": "weighted_empirical_cdf_lower_inverse_step",
        "eligible_high_pairs": n_elig_high,
        "eligible_zero_pairs": n_elig_zero,
        "eligible_total_pairs": n_elig_total,
        "retained_high_pairs": n_ret_high,
        "retained_zero_pairs": n_ret_zero,
        "retained_total_pairs": n_ret_total,
        "excluded_high_share": float(1.0 - n_ret_high / n_elig_high),
        "excluded_zero_share": float(1.0 - n_ret_zero / n_elig_zero),
        "excluded_total_share": float(1.0 - n_ret_total / n_elig_total),
        "total_strata": n_total_strata,
        "retained_strata": n_retained_strata,
        "retained_distinct_trains": int(np.unique(t_ret).size),
        "retained_distinct_journeys": int(np.unique(j_ret).size),
        "retained_distinct_dates": int(np.unique(d_ret).size),
        "total_matched_mass": total_mass,
        "raw_high_mean_min": raw_mean_hi,
        "raw_zero_mean_min": raw_mean_lo,
        "raw_diff_mean_min": raw_mean_hi - raw_mean_lo,
        "raw_high_median_min": raw_med_hi,
        "raw_zero_median_min": raw_med_lo,
        "raw_diff_median_min": raw_med_hi - raw_med_lo,
        "raw_high_mae_min": raw_mae_hi,
        "raw_zero_mae_min": raw_mae_lo,
        "raw_diff_mae_min": raw_mae_hi - raw_mae_lo,
        "raw_high_p90_abs_min": raw_p90_abs_hi,
        "raw_zero_p90_abs_min": raw_p90_abs_lo,
        "raw_diff_p90_abs_min": raw_p90_abs_hi - raw_p90_abs_lo,
        "raw_high_rate_gt_30": raw_gt30_hi,
        "raw_zero_rate_gt_30": raw_gt30_lo,
        "raw_diff_rate_gt_30_pp": (raw_gt30_hi - raw_gt30_lo) * 100.0,
        "matched_high_mean_min": mean_hi,
        "matched_zero_mean_min": mean_lo,
        "matched_diff_mean_min": mean_hi - mean_lo,
        "matched_high_median_min": med_hi,
        "matched_zero_median_min": med_lo,
        "matched_diff_median_min": med_hi - med_lo,
        "matched_high_mae_min": mae_hi,
        "matched_zero_mae_min": mae_lo,
        "matched_diff_mae_min": mae_hi - mae_lo,
        "matched_high_rmse_min": rmse_hi,
        "matched_zero_rmse_min": rmse_lo,
        "matched_diff_rmse_min": rmse_hi - rmse_lo,
        "matched_high_p90_abs_min": p90_abs_hi,
        "matched_zero_p90_abs_min": p90_abs_lo,
        "matched_diff_p90_abs_min": p90_abs_hi - p90_abs_lo,
        "matched_high_p90_signed_min": p90_sig_hi,
        "matched_zero_p90_signed_min": p90_sig_lo,
        "matched_diff_p90_signed_min": p90_sig_hi - p90_sig_lo,
        "matched_high_rate_gt_15": gt15_hi,
        "matched_zero_rate_gt_15": gt15_lo,
        "matched_diff_rate_gt_15_pp": (gt15_hi - gt15_lo) * 100.0,
        "matched_high_rate_gt_30": gt30_hi,
        "matched_zero_rate_gt_30": gt30_lo,
        "matched_diff_rate_gt_30_pp": (gt30_hi - gt30_lo) * 100.0,
        "matched_high_rate_gt_60": gt60_hi,
        "matched_zero_rate_gt_60": gt60_lo,
        "matched_diff_rate_gt_60_pp": (gt60_hi - gt60_lo) * 100.0,
        "support_by_date": support_by_date,
    }


def _empty_matched_result(
    *,
    analysis_name: str,
    n_elig_high: int,
    n_elig_zero: int,
    n_total_strata: int,
) -> dict[str, Any]:
    n_elig_total = n_elig_high + n_elig_zero
    return {
        "analysis_name": analysis_name,
        "quantile_convention": "weighted_empirical_cdf_lower_inverse_step",
        "eligible_high_pairs": n_elig_high,
        "eligible_zero_pairs": n_elig_zero,
        "eligible_total_pairs": n_elig_total,
        "retained_high_pairs": 0,
        "retained_zero_pairs": 0,
        "retained_total_pairs": 0,
        "excluded_high_share": 1.0 if n_elig_high > 0 else None,
        "excluded_zero_share": 1.0 if n_elig_zero > 0 else None,
        "excluded_total_share": 1.0 if n_elig_total > 0 else None,
        "total_strata": n_total_strata,
        "retained_strata": 0,
        "retained_distinct_trains": 0,
        "retained_distinct_journeys": 0,
        "retained_distinct_dates": 0,
        "total_matched_mass": 0.0,
        "raw_high_mean_min": None,
        "raw_zero_mean_min": None,
        "raw_diff_mean_min": None,
        "raw_high_median_min": None,
        "raw_zero_median_min": None,
        "raw_diff_median_min": None,
        "raw_high_mae_min": None,
        "raw_zero_mae_min": None,
        "raw_diff_mae_min": None,
        "raw_high_p90_abs_min": None,
        "raw_zero_p90_abs_min": None,
        "raw_diff_p90_abs_min": None,
        "raw_high_rate_gt_30": None,
        "raw_zero_rate_gt_30": None,
        "raw_diff_rate_gt_30_pp": None,
        "matched_high_mean_min": None,
        "matched_zero_mean_min": None,
        "matched_diff_mean_min": None,
        "matched_high_median_min": None,
        "matched_zero_median_min": None,
        "matched_diff_median_min": None,
        "matched_high_mae_min": None,
        "matched_zero_mae_min": None,
        "matched_diff_mae_min": None,
        "matched_high_rmse_min": None,
        "matched_zero_rmse_min": None,
        "matched_diff_rmse_min": None,
        "matched_high_p90_abs_min": None,
        "matched_zero_p90_abs_min": None,
        "matched_diff_p90_abs_min": None,
        "matched_high_p90_signed_min": None,
        "matched_zero_p90_signed_min": None,
        "matched_diff_p90_signed_min": None,
        "matched_high_rate_gt_15": None,
        "matched_zero_rate_gt_15": None,
        "matched_diff_rate_gt_15_pp": None,
        "matched_high_rate_gt_30": None,
        "matched_zero_rate_gt_30": None,
        "matched_diff_rate_gt_30_pp": None,
        "matched_high_rate_gt_60": None,
        "matched_zero_rate_gt_60": None,
        "matched_diff_rate_gt_60_pp": None,
        "support_by_date": [],
    }
