"""Prespecified subgroup evaluation, cross-tabs, coverage comparisons, and reconciliation."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from models.weather.h5.evaluation.contract import TIE_TOL
from models.weather.h5.evaluation.metrics import compute_gain

DELAY_BUCKET_LABELS: dict[int, str] = {
    0: "0:(-inf,0)",
    1: "1:[0,15)",
    2: "2:[15,30)",
    3: "3:[30,60)",
    4: "4:[60,120)",
    5: "5:[120,240)",
    6: "6:[240,+inf)",
}

DURATION_BUCKET_LABELS: dict[int, str] = {
    0: "0:[0,30)",
    1: "1:[30,60)",
    2: "2:[60,120)",
    3: "3:[120,240)",
    4: "4:[240,480)",
    5: "5:[480,+inf)",
}

EARLY_MORNING_IST_HOURS: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7)


def _label_fog_a(fog_a: pd.Series) -> np.ndarray:
    arr = fog_a.to_numpy(dtype=np.float64, na_value=np.nan)
    out = np.full(arr.shape[0], "missing", dtype=object)
    out[arr == 0.0] = "0:no_fog_flag"
    out[arr == 1.0] = "1:potential_fog_flag"
    return out


def _label_fog_b(fog_b: pd.Series) -> np.ndarray:
    arr = fog_b.to_numpy(dtype=np.float64, na_value=np.nan)
    out = np.full(arr.shape[0], "missing", dtype=object)
    out[arr == 0.0] = "0:zero_route_fog"
    out[arr == 1.0] = "1:partial_route_fog_(0,0.5)"
    out[arr == 2.0] = "2:heavy_route_fog_[0.5,1]"
    return out


def _label_route_coverage(cov: pd.Series) -> np.ndarray:
    arr = cov.to_numpy(dtype=np.float64, na_value=np.nan)
    out = np.full(arr.shape[0], "missing_or_zero", dtype=object)
    valid = np.isfinite(arr) & (arr > 0.0)
    complete = valid & (arr >= 1.0 - 1e-12)
    partial = valid & (~complete)
    out[partial] = "partial_(0,1)"
    out[complete] = "complete_1.0"
    return out


def _label_highest_mask_level(mask: np.ndarray) -> np.ndarray:
    out = np.full(mask.shape[0], "0:fallback_mask_0", dtype=object)
    out[(mask & 1) != 0] = "1:highest_L5"
    out[(mask & 2) != 0] = "2:highest_L4"
    out[(mask & 4) != 0] = "3:highest_L3"
    out[(mask & 8) != 0] = "4:highest_L2"
    out[(mask & 16) != 0] = "5:highest_L1"
    return out


def _label_change_status(mask: np.ndarray, h4: np.ndarray, h5: np.ndarray) -> np.ndarray:
    changed = np.abs(h5 - h4) > TIE_TOL
    out = np.full(mask.shape[0], "0:fallback_mask_0", dtype=object)
    out[(mask > 0) & (~changed)] = "1:active_unchanged"
    out[(mask > 0) & changed] = "2:active_changed"
    return out


def _label_l1_support(l1_support: np.ndarray) -> np.ndarray:
    out = np.empty(l1_support.shape[0], dtype=object)
    out[l1_support == 0] = "0"
    out[(l1_support >= 1) & (l1_support <= 2)] = "1-2"
    out[(l1_support >= 3) & (l1_support <= 5)] = "3-5"
    out[(l1_support >= 6) & (l1_support <= 10)] = "6-10"
    out[(l1_support >= 11) & (l1_support <= 20)] = "11-20"
    out[l1_support >= 21] = "21+"
    return out


def _label_bucket(arr: np.ndarray, mapping: Mapping[int, str]) -> np.ndarray:
    out = np.empty(arr.shape[0], dtype=object)
    for k, v in mapping.items():
        out[arr == k] = v
    return out


def _label_early_morning_binary(hours_ist: np.ndarray) -> np.ndarray:
    is_early = np.isin(hours_ist, EARLY_MORNING_IST_HOURS)
    return np.where(is_early, "early_morning_00_07_IST", "other_hours_08_23_IST")


def _label_time_of_day_bands(hours_ist: np.ndarray) -> np.ndarray:
    out = np.empty(hours_ist.shape[0], dtype=object)
    out[(hours_ist >= 0) & (hours_ist <= 5)] = "00_05_IST_late_night_predawn"
    out[(hours_ist >= 6) & (hours_ist <= 9)] = "06_09_IST_morning_fog_peak"
    out[(hours_ist >= 10) & (hours_ist <= 17)] = "10_17_IST_daytime"
    out[(hours_ist >= 18) & (hours_ist <= 23)] = "18_23_IST_evening_night"
    return out


def _label_coverage_overlap(fog_a: pd.Series, fog_b: pd.Series) -> np.ndarray:
    a_ok = (~fog_a.isna()).to_numpy(dtype=bool)
    b_ok = (~fog_b.isna()).to_numpy(dtype=bool)
    out = np.full(a_ok.shape[0], "both_missing", dtype=object)
    out[a_ok & b_ok] = "common_weather_coverage"
    out[a_ok & (~b_ok)] = "fog_a_only"
    out[(~a_ok) & b_ok] = "fog_b_only"
    return out


def _compute_slice_row(
    *,
    dimension: str,
    subgroup: str,
    is_disjoint: bool,
    idx: np.ndarray,
    total_pairs: int,
    overall_gain_a_min: float,
    overall_gain_b_min: float,
    ae_m0: np.ndarray,
    ae_h4: np.ndarray,
    ae_a: np.ndarray,
    ae_b: np.ndarray,
    ae_e1: np.ndarray | None,
    err_h4: np.ndarray,
    err_a: np.ndarray,
    err_b: np.ndarray,
    active_a: np.ndarray,
    active_b: np.ndarray,
    changed_a: np.ndarray,
    changed_b: np.ndarray,
    journey_codes: np.ndarray,
    train_codes: np.ndarray,
    date_codes: np.ndarray,
) -> dict[str, Any]:
    n = int(idx.size)
    if n == 0:
        return {
            "dimension": dimension,
            "subgroup": subgroup,
            "is_disjoint_partition": is_disjoint,
            "pairs": 0,
            "pair_share": 0.0,
            "journeys": 0,
            "trains": 0,
            "dates": 0,
            "h5_a_active_rate": None,
            "h5_a_changed_rate": None,
            "h5_b_active_rate": None,
            "h5_b_changed_rate": None,
            "m0_pair_mae": None,
            "h4_pair_mae": None,
            "h5_a_pair_mae": None,
            "h5_b_pair_mae": None,
            "e1_pair_mae": None,
            "h4_journey_mae": None,
            "h5_a_journey_mae": None,
            "h5_b_journey_mae": None,
            "h4_bias": None,
            "h5_a_bias": None,
            "h5_b_bias": None,
            "h4_p90_ae": None,
            "h5_a_p90_ae": None,
            "h5_b_p90_ae": None,
            "h4_p95_ae": None,
            "h5_a_p95_ae": None,
            "h5_b_p95_ae": None,
            "h4_underpred_gt_30": None,
            "h5_a_underpred_gt_30": None,
            "h5_b_underpred_gt_30": None,
            "gain_h5_a_vs_h4_min": None,
            "gain_h5_a_vs_h4_sec": None,
            "gain_h5_a_vs_h4_pct": None,
            "gain_h5_b_vs_h4_min": None,
            "gain_h5_b_vs_h4_sec": None,
            "gain_h5_b_vs_h4_pct": None,
            "gain_h5_a_vs_h5_b_min": None,
            "gain_h5_a_vs_h5_b_sec": None,
            "journey_gain_h5_a_vs_h4_min": None,
            "journey_gain_h5_b_vs_h4_min": None,
            "contribution_h5_a_min": 0.0,
            "contribution_h5_a_sec": 0.0,
            "contribution_h5_a_share": None,
            "contribution_h5_b_min": 0.0,
            "contribution_h5_b_sec": 0.0,
            "contribution_h5_b_share": None,
            "sum_ae_m0": 0.0,
            "sum_ae_h4": 0.0,
            "sum_ae_h5_a": 0.0,
            "sum_ae_h5_b": 0.0,
        }

    s_m0 = ae_m0[idx]
    s_h4 = ae_h4[idx]
    s_a = ae_a[idx]
    s_b = ae_b[idx]
    s_eh4 = err_h4[idx]
    s_ea = err_a[idx]
    s_eb = err_b[idx]

    sum_m0 = float(np.sum(s_m0))
    sum_h4 = float(np.sum(s_h4))
    sum_a = float(np.sum(s_a))
    sum_b = float(np.sum(s_b))

    m0_mae = sum_m0 / n
    h4_mae = sum_h4 / n
    a_mae = sum_a / n
    b_mae = sum_b / n
    e1_mae = float(np.mean(ae_e1[idx])) if ae_e1 is not None else None

    # Per-journey MAE inside this subgroup
    jc = journey_codes[idx]
    local_j_codes, j_uniques = pd.factorize(jc, sort=False)
    n_j = int(j_uniques.size)
    j_cnt = np.bincount(local_j_codes, minlength=n_j).astype(np.float64)
    h4_j_mae = float(np.mean(np.bincount(local_j_codes, weights=s_h4, minlength=n_j) / j_cnt))
    a_j_mae = float(np.mean(np.bincount(local_j_codes, weights=s_a, minlength=n_j) / j_cnt))
    b_j_mae = float(np.mean(np.bincount(local_j_codes, weights=s_b, minlength=n_j) / j_cnt))

    n_trains = int(np.unique(train_codes[idx]).size)
    n_dates = int(np.unique(date_codes[idx]).size)

    h4_p90, h4_p95 = np.quantile(s_h4, [0.90, 0.95], method="linear")
    a_p90, a_p95 = np.quantile(s_a, [0.90, 0.95], method="linear")
    b_p90, b_p95 = np.quantile(s_b, [0.90, 0.95], method="linear")

    ga_min, ga_sec, ga_pct = compute_gain(h4_mae, a_mae)
    gb_min, gb_sec, gb_pct = compute_gain(h4_mae, b_mae)
    gab_min, gab_sec, _ = compute_gain(b_mae, a_mae)

    contrib_a_min = (sum_h4 - sum_a) / float(total_pairs)
    contrib_b_min = (sum_h4 - sum_b) / float(total_pairs)
    contrib_a_share = (
        None if abs(overall_gain_a_min) <= 1e-12 else (contrib_a_min / overall_gain_a_min)
    )
    contrib_b_share = (
        None if abs(overall_gain_b_min) <= 1e-12 else (contrib_b_min / overall_gain_b_min)
    )

    return {
        "dimension": dimension,
        "subgroup": str(subgroup),
        "is_disjoint_partition": bool(is_disjoint),
        "pairs": n,
        "pair_share": float(n / total_pairs),
        "journeys": n_j,
        "trains": n_trains,
        "dates": n_dates,
        "h5_a_active_rate": float(np.mean(active_a[idx])),
        "h5_a_changed_rate": float(np.mean(changed_a[idx])),
        "h5_b_active_rate": float(np.mean(active_b[idx])),
        "h5_b_changed_rate": float(np.mean(changed_b[idx])),
        "m0_pair_mae": m0_mae,
        "h4_pair_mae": h4_mae,
        "h5_a_pair_mae": a_mae,
        "h5_b_pair_mae": b_mae,
        "e1_pair_mae": e1_mae,
        "h4_journey_mae": h4_j_mae,
        "h5_a_journey_mae": a_j_mae,
        "h5_b_journey_mae": b_j_mae,
        "h4_bias": float(np.mean(s_eh4)),
        "h5_a_bias": float(np.mean(s_ea)),
        "h5_b_bias": float(np.mean(s_eb)),
        "h4_p90_ae": float(h4_p90),
        "h5_a_p90_ae": float(a_p90),
        "h5_b_p90_ae": float(b_p90),
        "h4_p95_ae": float(h4_p95),
        "h5_a_p95_ae": float(a_p95),
        "h5_b_p95_ae": float(b_p95),
        "h4_underpred_gt_30": float(np.mean(s_eh4 > 30.0)),
        "h5_a_underpred_gt_30": float(np.mean(s_ea > 30.0)),
        "h5_b_underpred_gt_30": float(np.mean(s_eb > 30.0)),
        "gain_h5_a_vs_h4_min": ga_min,
        "gain_h5_a_vs_h4_sec": ga_sec,
        "gain_h5_a_vs_h4_pct": ga_pct,
        "gain_h5_b_vs_h4_min": gb_min,
        "gain_h5_b_vs_h4_sec": gb_sec,
        "gain_h5_b_vs_h4_pct": gb_pct,
        "gain_h5_a_vs_h5_b_min": gab_min,
        "gain_h5_a_vs_h5_b_sec": gab_sec,
        "journey_gain_h5_a_vs_h4_min": h4_j_mae - a_j_mae,
        "journey_gain_h5_b_vs_h4_min": h4_j_mae - b_j_mae,
        "contribution_h5_a_min": contrib_a_min,
        "contribution_h5_a_sec": contrib_a_min * 60.0,
        "contribution_h5_a_share": contrib_a_share,
        "contribution_h5_b_min": contrib_b_min,
        "contribution_h5_b_sec": contrib_b_min * 60.0,
        "contribution_h5_b_share": contrib_b_share,
        "sum_ae_m0": sum_m0,
        "sum_ae_h4": sum_h4,
        "sum_ae_h5_a": sum_a,
        "sum_ae_h5_b": sum_b,
    }


def compute_subgroup_metrics(
    *,
    actual: np.ndarray,
    m0: np.ndarray,
    h4: np.ndarray,
    h5_a: np.ndarray,
    h5_b: np.ndarray,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    l1_support: np.ndarray,
    fog_a: pd.Series,
    fog_b: pd.Series,
    route_weather_coverage: pd.Series,
    duration_min: np.ndarray,
    current_delay_min: np.ndarray,
    duration_bucket: np.ndarray,
    delay_bucket: np.ndarray,
    hours_ist: np.ndarray,
    pred_dates: np.ndarray,
    train_type: np.ndarray,
    current_zone: np.ndarray,
    destination_zone: np.ndarray,
    train_nos: np.ndarray,
    journey_codes: np.ndarray,
    train_codes: np.ndarray,
    date_codes: np.ndarray,
    e1: np.ndarray | None = None,
    metar_low_vis_labels: np.ndarray | None = None,
) -> pd.DataFrame:
    """Compute all prespecified disjoint partitions and non-disjoint comparison slices."""
    total_pairs = int(actual.size)
    err_h4 = actual - h4
    err_a = actual - h5_a
    err_b = actual - h5_b
    ae_m0 = np.abs(actual - m0)
    ae_h4 = np.abs(err_h4)
    ae_a = np.abs(err_a)
    ae_b = np.abs(err_b)
    ae_e1 = np.abs(actual - e1) if e1 is not None else None

    active_a = (mask_a > 0).astype(np.float64)
    active_b = (mask_b > 0).astype(np.float64)
    changed_a = (np.abs(h5_a - h4) > TIE_TOL).astype(np.float64)
    changed_b = (np.abs(h5_b - h4) > TIE_TOL).astype(np.float64)

    overall_gain_a_min = float((np.sum(ae_h4) - np.sum(ae_a)) / total_pairs)
    overall_gain_b_min = float((np.sum(ae_h4) - np.sum(ae_b)) / total_pairs)

    fog_a_lbl = _label_fog_a(fog_a)
    fog_b_lbl = _label_fog_b(fog_b)
    dur_ge_240_lbl = np.where(duration_min >= 240.0, ">=240_min", "<240_min")
    delay_ge_120_lbl = np.where(current_delay_min >= 120.0, ">=120_min", "<120_min")
    fog_a_x_dur = np.array([f"{a} | {d}" for a, d in zip(fog_a_lbl, dur_ge_240_lbl)], dtype=object)
    fog_b_x_dur = np.array([f"{b} | {d}" for b, d in zip(fog_b_lbl, dur_ge_240_lbl)], dtype=object)

    disjoint_partitions: list[tuple[str, np.ndarray]] = [
        ("fog_a_state", fog_a_lbl),
        ("fog_b_state", fog_b_lbl),
        ("route_coverage_band", _label_route_coverage(route_weather_coverage)),
        ("eligibility_mask_a", _label_highest_mask_level(mask_a)),
        ("eligibility_mask_b", _label_highest_mask_level(mask_b)),
        ("change_status_a", _label_change_status(mask_a, h4, h5_a)),
        ("change_status_b", _label_change_status(mask_b, h4, h5_b)),
        ("l1_support_bin", _label_l1_support(l1_support)),
        ("duration_bucket", _label_bucket(duration_bucket, DURATION_BUCKET_LABELS)),
        ("delay_bucket", _label_bucket(delay_bucket, DELAY_BUCKET_LABELS)),
        ("scheduled_duration_ge_240", dur_ge_240_lbl),
        ("current_delay_ge_120", delay_ge_120_lbl),
        ("early_morning_ist", _label_early_morning_binary(hours_ist)),
        ("time_of_day_ist", _label_time_of_day_bands(hours_ist)),
        ("train_type_normalized", train_type.astype(object)),
        ("current_zone", current_zone.astype(object)),
        ("destination_zone", destination_zone.astype(object)),
        ("prediction_date_ist", pred_dates.astype(object)),
        ("fog_a_x_duration_ge_240", fog_a_x_dur),
        ("fog_b_x_duration_ge_240", fog_b_x_dur),
        ("coverage_overlap_partition", _label_coverage_overlap(fog_a, fog_b)),
    ]

    if metar_low_vis_labels is not None:
        disjoint_partitions.append(("metar_low_visibility_lagged", metar_low_vis_labels.astype(object)))

    common_kwargs = dict(
        total_pairs=total_pairs,
        overall_gain_a_min=overall_gain_a_min,
        overall_gain_b_min=overall_gain_b_min,
        ae_m0=ae_m0,
        ae_h4=ae_h4,
        ae_a=ae_a,
        ae_b=ae_b,
        ae_e1=ae_e1,
        err_h4=err_h4,
        err_a=err_a,
        err_b=err_b,
        active_a=active_a,
        active_b=active_b,
        changed_a=changed_a,
        changed_b=changed_b,
        journey_codes=journey_codes,
        train_codes=train_codes,
        date_codes=date_codes,
    )

    rows: list[dict[str, Any]] = []
    for dim_name, labels in disjoint_partitions:
        g_codes, uniques = pd.factorize(labels, sort=True)
        order = np.argsort(g_codes, kind="mergesort")
        sorted_codes = g_codes[order]
        boundaries = np.flatnonzero(np.diff(sorted_codes)) + 1
        starts = np.concatenate(([0], boundaries))
        ends = np.concatenate((boundaries, [total_pairs]))
        for start, end in zip(starts, ends):
            code = int(sorted_codes[start])
            idx = order[start:end]
            rows.append(
                _compute_slice_row(
                    dimension=dim_name,
                    subgroup=str(uniques[code]),
                    is_disjoint=True,
                    idx=idx,
                    **common_kwargs,
                )
            )

    # Non-disjoint comparison scopes: A vs B over entire population then common coverage
    all_idx = np.arange(total_pairs, dtype=np.int64)
    common_cov_idx = np.flatnonzero((~fog_a.isna()).to_numpy() & (~fog_b.isna()).to_numpy())
    rows.append(
        _compute_slice_row(
            dimension="a_vs_b_scope",
            subgroup="entire_population",
            is_disjoint=False,
            idx=all_idx,
            **common_kwargs,
        )
    )
    rows.append(
        _compute_slice_row(
            dimension="a_vs_b_scope",
            subgroup="common_weather_coverage",
            is_disjoint=False,
            idx=common_cov_idx,
            **common_kwargs,
        )
    )

    # Prespecified focus trains: 12004 and 12003 (non-disjoint subset)
    for train_id in ("12004", "12003"):
        t_idx = np.flatnonzero(train_nos == train_id)
        rows.append(
            _compute_slice_row(
                dimension="focus_trains",
                subgroup=train_id,
                is_disjoint=False,
                idx=t_idx,
                **common_kwargs,
            )
        )

    return pd.DataFrame(rows)
