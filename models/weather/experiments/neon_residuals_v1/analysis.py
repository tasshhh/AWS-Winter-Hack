"""Frozen offline residual diagnostic tables, matched stratification, daily sensitivity, and decision."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from contract import FLOAT32_EQ_TOL
from loader import ValidationDataset
from metrics import (
    GROUP_METRIC_COLUMNS,
    binary_flag_bucket_codes,
    compute_residual_stats,
    compute_residuals,
    delay_bucket_codes,
    dpd_bucket_codes,
    duration_bucket_codes,
    metar_fg_bucket_codes,
    metar_visibility_bucket_codes,
    primary_exposure_codes,
    rh_bucket_codes,
    route_fraction_bucket_codes,
    run_matched_stratification,
    streak_bucket_codes,
    wind_bucket_codes,
)


def _table_from_codes(
    *,
    table_name: str,
    codes: np.ndarray,
    labels: Sequence[str],
    residuals: np.ndarray,
    journey_codes: np.ndarray,
    train_codes: np.ndarray,
    date_codes: np.ndarray,
    total_population: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx, label in enumerate(labels):
        mask = codes == idx
        rows.append(
            compute_residual_stats(
                residuals[mask],
                journey_codes[mask],
                train_codes[mask],
                date_codes[mask],
                total_population=total_population,
                table_name=table_name,
                group_label=label,
                sort_order=idx,
            )
        )
    return rows


def build_coverage_table(ds: ValidationDataset) -> pd.DataFrame:
    """Summarize weather feature coverage, null semantics, and route/METAR population partitions."""
    n = int(ds.sample_id.size)
    rows: list[dict[str, Any]] = []

    def add(category: str, metric: str, count: int, note: str) -> None:
        rows.append(
            {
                "category": category,
                "metric": metric,
                "pairs": int(count),
                "share_of_population": float(count / n) if n > 0 else 0.0,
                "note": note,
            }
        )

    add("population", "total_validation_pairs", n, "Full V2.2 validation split (Jan 1-15 2026 IST)")
    add("h5_features", "fog_a_valid", int(np.count_nonzero(np.isfinite(ds.fog_a))), "H5 destination ETA potential fog flag valid")
    add("h5_features", "fog_b_valid", int(np.count_nonzero(np.isfinite(ds.fog_b))), "H5 route fog bucket valid (cov > 0)")

    if ds.has_raw_weather:
        assert ds.curr_potential_fog_flag is not None
        assert ds.dest_eta_potential_fog_flag is not None
        assert ds.route_fog_fraction is not None
        assert ds.route_mid_temp_2m_c is not None
        assert ds.route_weather_coverage is not None
        assert ds.curr_metar_available is not None
        assert ds.dest_metar_available is not None
        assert ds.curr_metar_cavok_flag is not None
        assert ds.dest_metar_cavok_flag is not None
        assert ds.curr_metar_visibility_m is not None
        assert ds.dest_metar_visibility_m is not None

        c_fc = int(np.count_nonzero(np.isfinite(ds.curr_potential_fog_flag)))
        d_fc = int(np.count_nonzero(np.isfinite(ds.dest_eta_potential_fog_flag)))
        r_agg = int(np.count_nonzero(np.isfinite(ds.route_fog_fraction)))
        r_mid = int(np.count_nonzero(np.isfinite(ds.route_mid_temp_2m_c)))

        cov = ds.route_weather_coverage
        cov_full = int(np.count_nonzero(np.isfinite(cov) & (cov >= 1.0 - FLOAT32_EQ_TOL)))
        cov_partial = int(np.count_nonzero(np.isfinite(cov) & (cov > 0.0) & (cov < 1.0 - FLOAT32_EQ_TOL)))
        cov_zero = int(np.count_nonzero(np.isfinite(cov) & (cov == 0.0)))
        cov_null = int(np.count_nonzero(np.isnan(cov)))

        c_met = int(np.count_nonzero(ds.curr_metar_available == 1.0))
        d_met = int(np.count_nonzero(ds.dest_metar_available == 1.0))
        c_cavok = int(np.count_nonzero(ds.curr_metar_cavok_flag == 1.0))
        d_cavok = int(np.count_nonzero(ds.dest_metar_cavok_flag == 1.0))
        c_vis = int(np.count_nonzero(np.isfinite(ds.curr_metar_visibility_m)))
        d_vis = int(np.count_nonzero(np.isfinite(ds.dest_metar_visibility_m)))

        add("forecast_features", "curr_forecast_valid", c_fc, "Current station archived forecast valid (missing = unresolved station)")
        add("forecast_features", "curr_forecast_missing", n - c_fc, "Unresolved current station cell (e.g. CKLA/SHGN)")
        add("forecast_features", "dest_eta_forecast_valid", d_fc, "Destination baseline-ETA archived forecast valid")
        add("route_features", "route_aggregate_valid", r_agg, "Resolved intermediate stops > 0 (cov > 0)")
        add("route_features", "route_midpoint_valid", r_mid, "Midpoint intermediate station forecast valid")
        add("route_features", "route_coverage_complete_1.0", cov_full, "All intermediate stops resolved (cov == 1.0)")
        add("route_features", "route_coverage_partial_0_to_1", cov_partial, "Partial intermediate stop resolution (0 < cov < 1)")
        add("route_features", "route_coverage_zero", cov_zero, "Matched with intermediates but 0 stops resolved (cov == 0)")
        add("route_features", "route_coverage_null", cov_null, "Adjacent stops / unmatched train or stop / duration mismatch")
        add("metar_delta_30m", "curr_metar_available", c_met, "Airport METAR within 30 km aged 30-90 min at prediction time")
        add("metar_delta_30m", "curr_metar_numeric_visibility", c_vis, "Current METAR with numeric visibility in metres")
        add("metar_delta_30m", "curr_metar_cavok", c_cavok, "Current METAR reporting CAVOK (>=10,000m; visibility_m is NULL)")
        add("metar_delta_30m", "curr_metar_unavailable", n - c_met, "No eligible current airport METAR in [t-90m, t-30m] within 30 km")
        add("metar_delta_30m", "dest_metar_available", d_met, "Destination airport METAR within 30 km aged 30-90 min at prediction time")
        add("metar_delta_30m", "dest_metar_numeric_visibility", d_vis, "Destination METAR with numeric visibility in metres")
        add("metar_delta_30m", "dest_metar_cavok", d_cavok, "Destination METAR reporting CAVOK (>=10,000m; visibility_m is NULL)")
        add("metar_delta_30m", "dest_metar_unavailable", n - d_met, "No eligible destination airport METAR in [t-90m, t-30m] within 30 km")

    return pd.DataFrame(rows)


def compute_all_residual_groups(
    ds: ValidationDataset,
    residuals: np.ndarray,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, str]:
    """Compute all frozen 1-D subgroup tables plus primary exposure crosses.

    Returns (residual_groups_df, high_mask, zero_mask, primary_exposure_mode).
    """
    n = int(ds.sample_id.size)
    all_rows: list[dict[str, Any]] = []

    # Overall population row (for H4)
    all_rows.append(
        compute_residual_stats(
            residuals,
            ds.journey_codes,
            ds.train_codes,
            ds.date_codes,
            total_population=n,
            table_name="overall_h4",
            group_label="all_validation",
            sort_order=0,
        )
    )

    # Also overall reference rows for M0, and H5-A/H5-B if present (read-only context, H4 remains fixed)
    m0_res = compute_residuals(ds.actual_arrival_delay_min, ds.m0_pred)
    all_rows.append(
        compute_residual_stats(
            m0_res,
            ds.journey_codes,
            ds.train_codes,
            ds.date_codes,
            total_population=n,
            table_name="overall_baselines",
            group_label="M0_carry_forward",
            sort_order=0,
        )
    )
    all_rows.append(
        compute_residual_stats(
            residuals,
            ds.journey_codes,
            ds.train_codes,
            ds.date_codes,
            total_population=n,
            table_name="overall_baselines",
            group_label="H4_s1_k10",
            sort_order=1,
        )
    )
    if ds.h5_a_pred is not None and ds.h5_b_pred is not None:
        all_rows.append(
            compute_residual_stats(
                compute_residuals(ds.actual_arrival_delay_min, ds.h5_a_pred),
                ds.journey_codes,
                ds.train_codes,
                ds.date_codes,
                total_population=n,
                table_name="overall_baselines",
                group_label="H5_A_reference",
                sort_order=2,
            )
        )
        all_rows.append(
            compute_residual_stats(
                compute_residuals(ds.actual_arrival_delay_min, ds.h5_b_pred),
                ds.journey_codes,
                ds.train_codes,
                ds.date_codes,
                total_population=n,
                table_name="overall_baselines",
                group_label="H5_B_reference",
                sort_order=3,
            )
        )
    del m0_res

    # Primary exposure definition
    if ds.has_raw_weather:
        assert ds.route_fog_fraction is not None
        assert ds.route_weather_coverage is not None
        primary_mode = "route_fog_fraction_full_coverage"
        pe_codes, pe_labels = primary_exposure_codes(ds.route_fog_fraction, ds.route_weather_coverage)
        high_mask = pe_codes == 2  # cov==1 & frac>=0.5
        zero_mask = pe_codes == 0  # cov==1 & frac==0
        all_rows.extend(
            _table_from_codes(
                table_name="primary_exposure",
                codes=pe_codes,
                labels=pe_labels,
                residuals=residuals,
                journey_codes=ds.journey_codes,
                train_codes=ds.train_codes,
                date_codes=ds.date_codes,
                total_population=n,
            )
        )
    else:
        primary_mode = "h5_fog_b_bucket_fallback"
        # Documented H5 fog_b buckets: 0 (frac==0), 1 (0<frac<0.5), 2 (frac>=0.5), null
        pe_labels = (
            "fog_b_0_frac_eq_0",
            "fog_b_1_frac_0_to_lt_0.5",
            "fog_b_2_frac_ge_0.5",
            "missing",
        )
        pe_codes = np.full(n, 3, dtype=np.int16)
        pe_codes[ds.fog_b == 0.0] = 0
        pe_codes[ds.fog_b == 1.0] = 1
        pe_codes[ds.fog_b == 2.0] = 2
        high_mask = pe_codes == 2
        zero_mask = pe_codes == 0
        all_rows.extend(
            _table_from_codes(
                table_name="primary_exposure_h5_bucket_fallback",
                codes=pe_codes,
                labels=pe_labels,
                residuals=residuals,
                journey_codes=ds.journey_codes,
                train_codes=ds.train_codes,
                date_codes=ds.date_codes,
                total_population=n,
            )
        )

    # H5 bucket descriptive tables (always available)
    fog_a_codes, fog_a_labels = binary_flag_bucket_codes(ds.fog_a)
    all_rows.extend(
        _table_from_codes(
            table_name="h5_fog_a_bucket",
            codes=fog_a_codes,
            labels=fog_a_labels,
            residuals=residuals,
            journey_codes=ds.journey_codes,
            train_codes=ds.train_codes,
            date_codes=ds.date_codes,
            total_population=n,
        )
    )
    fb_codes = np.full(n, 3, dtype=np.int16)
    fb_codes[ds.fog_b == 0.0] = 0
    fb_codes[ds.fog_b == 1.0] = 1
    fb_codes[ds.fog_b == 2.0] = 2
    all_rows.extend(
        _table_from_codes(
            table_name="h5_fog_b_bucket",
            codes=fb_codes,
            labels=("0_clear", "1_partial_gt0_lt0.5", "2_high_ge0.5", "missing"),
            residuals=residuals,
            journey_codes=ds.journey_codes,
            train_codes=ds.train_codes,
            date_codes=ds.date_codes,
            total_population=n,
        )
    )

    if ds.has_raw_weather:
        assert ds.route_fog_fraction is not None
        assert ds.route_wmo_fog_fraction is not None
        assert ds.route_weather_coverage is not None
        assert ds.route_max_consecutive_fog_points is not None
        assert ds.curr_potential_fog_flag is not None
        assert ds.curr_fog_wmo_flag is not None
        assert ds.dest_eta_potential_fog_flag is not None
        assert ds.dest_eta_fog_wmo_flag is not None
        assert ds.route_min_dewpoint_depression is not None
        assert ds.route_max_humidity is not None
        assert ds.route_min_wind_speed is not None
        assert ds.curr_metar_available is not None
        assert ds.curr_metar_visibility_m is not None
        assert ds.curr_metar_cavok_flag is not None
        assert ds.curr_metar_fg_flag is not None
        assert ds.dest_metar_available is not None
        assert ds.dest_metar_visibility_m is not None
        assert ds.dest_metar_cavok_flag is not None
        assert ds.dest_metar_fg_flag is not None

        cov = ds.route_weather_coverage
        full_cov_mask = np.isfinite(cov) & (cov >= 1.0 - FLOAT32_EQ_TOL)
        partial_cov_mask = np.isfinite(cov) & (cov > 0.0) & (cov < 1.0 - FLOAT32_EQ_TOL)

        # Route coverage status breakdown (complete vs partial vs zero vs null)
        cov_status = np.full(n, 3, dtype=np.int16)
        cov_status[full_cov_mask] = 0
        cov_status[partial_cov_mask] = 1
        cov_status[np.isfinite(cov) & (cov == 0.0)] = 2
        all_rows.extend(
            _table_from_codes(
                table_name="route_coverage_status",
                codes=cov_status,
                labels=("complete_cov_1.0", "partial_cov_0_to_1", "zero_cov_0.0", "missing_or_adjacent"),
                residuals=residuals,
                journey_codes=ds.journey_codes,
                train_codes=ds.train_codes,
                date_codes=ds.date_codes,
                total_population=n,
            )
        )

        # Route potential fog fraction: all covered, complete coverage separately, and partial coverage separately
        c, l = route_fraction_bucket_codes(ds.route_fog_fraction, cov, require_full_coverage=False)
        all_rows.extend(
            _table_from_codes(
                table_name="route_potential_fog_fraction_all_covered",
                codes=c,
                labels=l,
                residuals=residuals,
                journey_codes=ds.journey_codes,
                train_codes=ds.train_codes,
                date_codes=ds.date_codes,
                total_population=n,
            )
        )
        c, l = route_fraction_bucket_codes(ds.route_fog_fraction, cov, require_full_coverage=True)
        all_rows.extend(
            _table_from_codes(
                table_name="route_potential_fog_fraction_complete_cov",
                codes=c,
                labels=l,
                residuals=residuals,
                journey_codes=ds.journey_codes,
                train_codes=ds.train_codes,
                date_codes=ds.date_codes,
                total_population=n,
            )
        )

        # Partial coverage route potential fog fraction separately
        p_codes = np.full(n, 5, dtype=np.int16)
        pf = ds.route_fog_fraction
        pv = partial_cov_mask & np.isfinite(pf)
        p_codes[pv & (pf == 0.0)] = 0
        p_codes[pv & (pf > 0.0) & (pf <= 0.25)] = 1
        p_codes[pv & (pf > 0.25) & (pf <= 0.50)] = 2
        p_codes[pv & (pf > 0.50) & (pf <= 0.75)] = 3
        p_codes[pv & (pf > 0.75)] = 4
        all_rows.extend(
            _table_from_codes(
                table_name="route_potential_fog_fraction_partial_cov_only",
                codes=p_codes,
                labels=("0", "(0,0.25]", "(0.25,0.50]", "(0.50,0.75]", "(0.75,1]", "not_partial_cov"),
                residuals=residuals,
                journey_codes=ds.journey_codes,
                train_codes=ds.train_codes,
                date_codes=ds.date_codes,
                total_population=n,
            )
        )

        # Route WMO fog fraction (all covered and complete coverage separately)
        c, l = route_fraction_bucket_codes(ds.route_wmo_fog_fraction, cov, require_full_coverage=False)
        all_rows.extend(
            _table_from_codes(
                table_name="route_wmo_fog_fraction_all_covered",
                codes=c,
                labels=l,
                residuals=residuals,
                journey_codes=ds.journey_codes,
                train_codes=ds.train_codes,
                date_codes=ds.date_codes,
                total_population=n,
            )
        )
        c, l = route_fraction_bucket_codes(ds.route_wmo_fog_fraction, cov, require_full_coverage=True)
        all_rows.extend(
            _table_from_codes(
                table_name="route_wmo_fog_fraction_complete_cov",
                codes=c,
                labels=l,
                residuals=residuals,
                journey_codes=ds.journey_codes,
                train_codes=ds.train_codes,
                date_codes=ds.date_codes,
                total_population=n,
            )
        )

        # Longest potential fog streak (0, 1, 2, 3+, missing)
        c, l = streak_bucket_codes(ds.route_max_consecutive_fog_points, cov)
        all_rows.extend(
            _table_from_codes(
                table_name="route_longest_potential_fog_streak",
                codes=c,
                labels=l,
                residuals=residuals,
                journey_codes=ds.journey_codes,
                train_codes=ds.train_codes,
                date_codes=ds.date_codes,
                total_population=n,
            )
        )

        # Endpoint flags: current and destination ETA potential and WMO flags
        for tname, arr in (
            ("curr_potential_fog_flag", ds.curr_potential_fog_flag),
            ("curr_wmo_fog_flag", ds.curr_fog_wmo_flag),
            ("dest_eta_potential_fog_flag", ds.dest_eta_potential_fog_flag),
            ("dest_eta_wmo_fog_flag", ds.dest_eta_fog_wmo_flag),
        ):
            c, l = binary_flag_bucket_codes(arr)
            all_rows.extend(
                _table_from_codes(
                    table_name=tname,
                    codes=c,
                    labels=l,
                    residuals=residuals,
                    journey_codes=ds.journey_codes,
                    train_codes=ds.train_codes,
                    date_codes=ds.date_codes,
                    total_population=n,
                )
            )

        # Intermediate-only fog check: both endpoints unflagged (curr==0 & dest_eta==0) with intermediate potential fog (>0) vs fully unflagged (curr==0 & dest_eta==0 & route_frac==0)
        both_ep_0 = (ds.curr_potential_fog_flag == 0.0) & (ds.dest_eta_potential_fog_flag == 0.0)
        any_ep_1 = (ds.curr_potential_fog_flag == 1.0) | (ds.dest_eta_potential_fog_flag == 1.0)
        ep_missing = np.isnan(ds.curr_potential_fog_flag) | np.isnan(ds.dest_eta_potential_fog_flag)
        rf_fin = np.isfinite(ds.route_fog_fraction) & np.isfinite(cov) & (cov > 0.0)

        inter_codes = np.full(n, 4, dtype=np.int16)
        inter_labels = (
            "both_endpoints_0_route_frac_0",
            "both_endpoints_0_route_frac_gt_0",
            "both_endpoints_0_route_missing",
            "at_least_one_endpoint_1",
            "endpoint_missing",
        )
        inter_codes[both_ep_0 & rf_fin & (ds.route_fog_fraction == 0.0)] = 0
        inter_codes[both_ep_0 & rf_fin & (ds.route_fog_fraction > 0.0)] = 1
        inter_codes[both_ep_0 & (~rf_fin)] = 2
        inter_codes[any_ep_1] = 3
        inter_codes[ep_missing & (~any_ep_1)] = 4
        all_rows.extend(
            _table_from_codes(
                table_name="endpoints_vs_intermediate_potential_fog",
                codes=inter_codes,
                labels=inter_labels,
                residuals=residuals,
                journey_codes=ds.journey_codes,
                train_codes=ds.train_codes,
                date_codes=ds.date_codes,
                total_population=n,
            )
        )

        # Route continuous meteorology extrema (left-inclusive intervals, open outer tails)
        for tname, fn, arr in (
            ("route_min_dewpoint_depression_c", dpd_bucket_codes, ds.route_min_dewpoint_depression),
            ("route_max_relative_humidity_pct", rh_bucket_codes, ds.route_max_humidity),
            ("route_min_wind_speed_kmh", wind_bucket_codes, ds.route_min_wind_speed),
        ):
            c, l = fn(arr)
            all_rows.extend(
                _table_from_codes(
                    table_name=tname,
                    codes=c,
                    labels=l,
                    residuals=residuals,
                    journey_codes=ds.journey_codes,
                    train_codes=ds.train_codes,
                    date_codes=ds.date_codes,
                    total_population=n,
                )
            )

        # Current and destination METAR separately (visibility + explicit FG)
        c, l = metar_visibility_bucket_codes(
            ds.curr_metar_available, ds.curr_metar_visibility_m, ds.curr_metar_cavok_flag
        )
        all_rows.extend(
            _table_from_codes(
                table_name="curr_metar_visibility_m",
                codes=c,
                labels=l,
                residuals=residuals,
                journey_codes=ds.journey_codes,
                train_codes=ds.train_codes,
                date_codes=ds.date_codes,
                total_population=n,
            )
        )
        c, l = metar_fg_bucket_codes(ds.curr_metar_available, ds.curr_metar_fg_flag)
        all_rows.extend(
            _table_from_codes(
                table_name="curr_metar_fg_flag",
                codes=c,
                labels=l,
                residuals=residuals,
                journey_codes=ds.journey_codes,
                train_codes=ds.train_codes,
                date_codes=ds.date_codes,
                total_population=n,
            )
        )
        c, l = metar_visibility_bucket_codes(
            ds.dest_metar_available, ds.dest_metar_visibility_m, ds.dest_metar_cavok_flag
        )
        all_rows.extend(
            _table_from_codes(
                table_name="dest_metar_visibility_m",
                codes=c,
                labels=l,
                residuals=residuals,
                journey_codes=ds.journey_codes,
                train_codes=ds.train_codes,
                date_codes=ds.date_codes,
                total_population=n,
            )
        )
        c, l = metar_fg_bucket_codes(ds.dest_metar_available, ds.dest_metar_fg_flag)
        all_rows.extend(
            _table_from_codes(
                table_name="dest_metar_fg_flag",
                codes=c,
                labels=l,
                residuals=residuals,
                journey_codes=ds.journey_codes,
                train_codes=ds.train_codes,
                date_codes=ds.date_codes,
                total_population=n,
            )
        )

    # Scheduled duration buckets & cross with primary exposure (high vs zero, plus >=240m explicitly)
    dur_codes, dur_labels = duration_bucket_codes(ds.scheduled_segment_duration_min)
    all_rows.extend(
        _table_from_codes(
            table_name="scheduled_duration_bucket",
            codes=dur_codes,
            labels=dur_labels,
            residuals=residuals,
            journey_codes=ds.journey_codes,
            train_codes=ds.train_codes,
            date_codes=ds.date_codes,
            total_population=n,
        )
    )

    # Cross primary exposure with duration buckets (6 valid buckets + missing)
    sort_i = 0
    for d_idx, d_lab in enumerate(dur_labels):
        dm = dur_codes == d_idx
        if not np.any(dm) and d_lab == "missing":
            # Still include missing row for completeness
            pass
        for exp_lab, exp_mask in (("zero_fog", zero_mask), ("high_fog_ge_0.50", high_mask)):
            m = dm & exp_mask
            all_rows.append(
                compute_residual_stats(
                    residuals[m],
                    ds.journey_codes[m],
                    ds.train_codes[m],
                    ds.date_codes[m],
                    total_population=n,
                    table_name="primary_exposure_x_duration",
                    group_label=f"{d_lab}__{exp_lab}",
                    sort_order=sort_i,
                )
            )
            sort_i += 1

    # Explicitly show >=240m crossed with primary exposure (plus <240m for reference)
    ge240 = ds.scheduled_segment_duration_min >= 240.0
    sort_i = 0
    for d_lab, dm in (("<240m", ~ge240), (">=240m", ge240)):
        for exp_lab, exp_mask in (("zero_fog", zero_mask), ("high_fog_ge_0.50", high_mask)):
            m = dm & exp_mask
            all_rows.append(
                compute_residual_stats(
                    residuals[m],
                    ds.journey_codes[m],
                    ds.train_codes[m],
                    ds.date_codes[m],
                    total_population=n,
                    table_name="primary_exposure_x_duration_ge240",
                    group_label=f"{d_lab}__{exp_lab}",
                    sort_order=sort_i,
                )
            )
            sort_i += 1

    # Current delay buckets & cross with primary exposure
    del_codes, del_labels = delay_bucket_codes(ds.current_delay_min)
    all_rows.extend(
        _table_from_codes(
            table_name="current_delay_bucket",
            codes=del_codes,
            labels=del_labels,
            residuals=residuals,
            journey_codes=ds.journey_codes,
            train_codes=ds.train_codes,
            date_codes=ds.date_codes,
            total_population=n,
        )
    )
    sort_i = 0
    for d_idx, d_lab in enumerate(del_labels):
        dm = del_codes == d_idx
        for exp_lab, exp_mask in (("zero_fog", zero_mask), ("high_fog_ge_0.50", high_mask)):
            m = dm & exp_mask
            all_rows.append(
                compute_residual_stats(
                    residuals[m],
                    ds.journey_codes[m],
                    ds.train_codes[m],
                    ds.date_codes[m],
                    total_population=n,
                    table_name="primary_exposure_x_current_delay",
                    group_label=f"{d_lab}__{exp_lab}",
                    sort_order=sort_i,
                )
            )
            sort_i += 1

    # Separate train 12003 and 12004 tables (if present)
    for target_train in ("12003", "12004"):
        t_mask = ds.train_no == target_train
        if np.any(t_mask):
            sort_i = 0
            for exp_lab, exp_mask in (
                ("all_rows", np.ones(n, dtype=bool)),
                ("zero_fog", zero_mask),
                ("high_fog_ge_0.50", high_mask),
            ):
                m = t_mask & exp_mask
                all_rows.append(
                    compute_residual_stats(
                        residuals[m],
                        ds.journey_codes[m],
                        ds.train_codes[m],
                        ds.date_codes[m],
                        total_population=n,
                        table_name=f"train_{target_train}_primary_exposure",
                        group_label=exp_lab,
                        sort_order=sort_i,
                    )
                )
                sort_i += 1

    df = pd.DataFrame(all_rows, columns=list(GROUP_METRIC_COLUMNS))
    return df, high_mask, zero_mask, primary_mode


def compute_daily_sensitivity_and_lodo(
    ds: ValidationDataset,
    residuals: np.ndarray,
    high_mask: np.ndarray,
    zero_mask: np.ndarray,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute per-IST-date high-minus-zero effects and exact leave-one-IST-date-out ranges."""
    rows: list[dict[str, Any]] = []
    abs_r = np.abs(residuals)

    # Full primary raw contrasts (recomputed directly)
    hi_r_all = residuals[high_mask]
    lo_r_all = residuals[zero_mask]
    full_contrast = {
        "high_pairs": int(hi_r_all.size),
        "zero_pairs": int(lo_r_all.size),
        "diff_mean_min": float(np.mean(hi_r_all) - np.mean(lo_r_all)) if hi_r_all.size and lo_r_all.size else None,
        "diff_median_min": (
            float(np.quantile(hi_r_all, 0.5, method="linear") - np.quantile(lo_r_all, 0.5, method="linear"))
            if hi_r_all.size and lo_r_all.size
            else None
        ),
        "diff_mae_min": (
            float(np.mean(abs_r[high_mask]) - np.mean(abs_r[zero_mask]))
            if hi_r_all.size and lo_r_all.size
            else None
        ),
        "diff_p90_abs_min": (
            float(
                np.quantile(abs_r[high_mask], 0.9, method="linear")
                - np.quantile(abs_r[zero_mask], 0.9, method="linear")
            )
            if hi_r_all.size and lo_r_all.size
            else None
        ),
        "diff_rate_gt_30_pp": (
            float((np.mean(hi_r_all > 30.0) - np.mean(lo_r_all > 30.0)) * 100.0)
            if hi_r_all.size and lo_r_all.size
            else None
        ),
    }

    pos_med = neg_med = tie_med = 0
    pos_mae = neg_mae = tie_mae = 0
    pos_p90 = neg_p90 = tie_p90 = 0
    pos_gt30 = neg_gt30 = tie_gt30 = 0
    dates_with_both = 0

    for d_idx, d_str in enumerate(ds.date_labels):
        dm = ds.date_codes == d_idx
        hi_d = dm & high_mask
        lo_d = dm & zero_mask
        n_hi = int(np.count_nonzero(hi_d))
        n_lo = int(np.count_nonzero(lo_d))

        # Leave-one-date-out recomputation directly on remaining rows (never subtracting quantiles)
        keep_hi = (~dm) & high_mask
        keep_lo = (~dm) & zero_mask
        n_k_hi = int(np.count_nonzero(keep_hi))
        n_k_lo = int(np.count_nonzero(keep_lo))

        if n_k_hi > 0 and n_k_lo > 0:
            r_kh = residuals[keep_hi]
            r_kl = residuals[keep_lo]
            a_kh = abs_r[keep_hi]
            a_kl = abs_r[keep_lo]
            lodo_diff_mean = float(np.mean(r_kh) - np.mean(r_kl))
            lodo_diff_med = float(
                np.quantile(r_kh, 0.5, method="linear") - np.quantile(r_kl, 0.5, method="linear")
            )
            lodo_diff_mae = float(np.mean(a_kh) - np.mean(a_kl))
            lodo_diff_p90_abs = float(
                np.quantile(a_kh, 0.9, method="linear") - np.quantile(a_kl, 0.9, method="linear")
            )
            lodo_diff_gt30_pp = float((np.mean(r_kh > 30.0) - np.mean(r_kl > 30.0)) * 100.0)
        else:
            lodo_diff_mean = lodo_diff_med = lodo_diff_mae = lodo_diff_p90_abs = lodo_diff_gt30_pp = None

        if n_hi > 0 and n_lo > 0:
            dates_with_both += 1
            rh = residuals[hi_d]
            rl = residuals[lo_d]
            ah = abs_r[hi_d]
            al = abs_r[lo_d]

            mean_h = float(np.mean(rh))
            mean_l = float(np.mean(rl))
            med_h = float(np.quantile(rh, 0.5, method="linear"))
            med_l = float(np.quantile(rl, 0.5, method="linear"))
            mae_h = float(np.mean(ah))
            mae_l = float(np.mean(al))
            p90_h = float(np.quantile(ah, 0.9, method="linear"))
            p90_l = float(np.quantile(al, 0.9, method="linear"))
            c30_h = int(np.count_nonzero(rh > 30.0))
            c30_l = int(np.count_nonzero(rl > 30.0))
            r30_h = float(c30_h / n_hi)
            r30_l = float(c30_l / n_lo)

            d_mean = mean_h - mean_l
            d_med = med_h - med_l
            d_mae = mae_h - mae_l
            d_p90 = p90_h - p90_l
            d_gt30 = (r30_h - r30_l) * 100.0

            if d_med > 0:
                pos_med += 1
            elif d_med < 0:
                neg_med += 1
            else:
                tie_med += 1

            if d_mae > 0:
                pos_mae += 1
            elif d_mae < 0:
                neg_mae += 1
            else:
                tie_mae += 1

            if d_p90 > 0:
                pos_p90 += 1
            elif d_p90 < 0:
                neg_p90 += 1
            else:
                tie_p90 += 1

            if d_gt30 > 0:
                pos_gt30 += 1
            elif d_gt30 < 0:
                neg_gt30 += 1
            else:
                tie_gt30 += 1
        else:
            mean_h = mean_l = med_h = med_l = mae_h = mae_l = p90_h = p90_l = None
            c30_h = int(np.count_nonzero(residuals[hi_d] > 30.0)) if n_hi > 0 else 0
            c30_l = int(np.count_nonzero(residuals[lo_d] > 30.0)) if n_lo > 0 else 0
            r30_h = float(c30_h / n_hi) if n_hi > 0 else None
            r30_l = float(c30_l / n_lo) if n_lo > 0 else None
            d_mean = d_med = d_mae = d_p90 = d_gt30 = None

        rows.append(
            {
                "date_ist": d_str,
                "total_pairs_on_date": int(np.count_nonzero(dm)),
                "high_pairs": n_hi,
                "zero_pairs": n_lo,
                "high_journeys": int(np.unique(ds.journey_codes[hi_d]).size) if n_hi > 0 else 0,
                "zero_journeys": int(np.unique(ds.journey_codes[lo_d]).size) if n_lo > 0 else 0,
                "high_mean_signed_min": mean_h,
                "zero_mean_signed_min": mean_l,
                "diff_mean_signed_min": d_mean,
                "high_median_signed_min": med_h,
                "zero_median_signed_min": med_l,
                "diff_median_signed_min": d_med,
                "high_mae_min": mae_h,
                "zero_mae_min": mae_l,
                "diff_mae_min": d_mae,
                "high_p90_abs_min": p90_h,
                "zero_p90_abs_min": p90_l,
                "diff_p90_abs_min": d_p90,
                "high_count_r_gt_30": c30_h,
                "zero_count_r_gt_30": c30_l,
                "high_rate_r_gt_30": r30_h,
                "zero_rate_r_gt_30": r30_l,
                "diff_rate_r_gt_30_pp": d_gt30,
                "lodo_diff_mean_signed_min": lodo_diff_mean,
                "lodo_diff_median_signed_min": lodo_diff_med,
                "lodo_diff_mae_min": lodo_diff_mae,
                "lodo_diff_p90_abs_min": lodo_diff_p90_abs,
                "lodo_diff_rate_r_gt_30_pp": lodo_diff_gt30_pp,
            }
        )

    df = pd.DataFrame(rows)

    def _lodo_summary(col: str, full_val: float | None) -> dict[str, Any]:
        valid = df[col].dropna()
        if valid.empty:
            return {"min": None, "max": None, "most_influential_date": None, "max_abs_shift_from_full": None}
        min_v = float(valid.min())
        max_v = float(valid.max())
        if full_val is not None:
            shifts = (df[col] - full_val).abs()
            idx_max = int(shifts.idxmax())
            most_date = str(df.loc[idx_max, "date_ist"])
            max_shift = float(shifts.loc[idx_max])
        else:
            most_date = None
            max_shift = None
        return {
            "min": min_v,
            "max": max_v,
            "most_influential_date": most_date,
            "max_abs_shift_from_full": max_shift,
        }

    # Jan 8 specific check
    jan8_row = df[df["date_ist"] == "2026-01-08"]
    jan8_info = jan8_row.iloc[0].to_dict() if not jan8_row.empty else None

    # Check single-train concentration of high/zero pairs and severe events
    hi_trains, hi_t_counts = np.unique(ds.train_no[high_mask], return_counts=True)
    if hi_trains.size > 0:
        top_t_idx = int(np.argmax(hi_t_counts))
        top_train = str(hi_trains[top_t_idx])
        top_train_hi_pairs = int(hi_t_counts[top_t_idx])
        top_train_hi_share = float(top_train_hi_pairs / max(1, int(np.count_nonzero(high_mask))))
        # Recompute primary contrasts excluding that single largest train
        not_top = ds.train_no != top_train
        r_h_nt = residuals[high_mask & not_top]
        r_l_nt = residuals[zero_mask & not_top]
        excl_top_train = {
            "top_train_no": top_train,
            "top_train_high_pairs": top_train_hi_pairs,
            "top_train_high_share": top_train_hi_share,
            "diff_median_excl_top_train_min": (
                float(np.quantile(r_h_nt, 0.5, method="linear") - np.quantile(r_l_nt, 0.5, method="linear"))
                if r_h_nt.size and r_l_nt.size
                else None
            ),
            "diff_p90_abs_excl_top_train_min": (
                float(
                    np.quantile(np.abs(r_h_nt), 0.9, method="linear")
                    - np.quantile(np.abs(r_l_nt), 0.9, method="linear")
                )
                if r_h_nt.size and r_l_nt.size
                else None
            ),
            "diff_rate_gt_30_excl_top_train_pp": (
                float((np.mean(r_h_nt > 30.0) - np.mean(r_l_nt > 30.0)) * 100.0)
                if r_h_nt.size and r_l_nt.size
                else None
            ),
        }
    else:
        excl_top_train = {"top_train_no": None}

    summary = {
        "full_primary_raw_contrast": full_contrast,
        "dates_total": int(len(ds.date_labels)),
        "dates_with_both_groups": dates_with_both,
        "daily_sign_counts": {
            "median_signed_residual": {"positive": pos_med, "negative": neg_med, "tied": tie_med},
            "pair_mae": {"positive": pos_mae, "negative": neg_mae, "tied": tie_mae},
            "p90_abs_error": {"positive": pos_p90, "negative": neg_p90, "tied": tie_p90},
            "rate_r_gt_30": {"positive": pos_gt30, "negative": neg_gt30, "tied": tie_gt30},
        },
        "lodo_ranges": {
            "diff_mean_signed_min": _lodo_summary("lodo_diff_mean_signed_min", full_contrast["diff_mean_min"]),
            "diff_median_signed_min": _lodo_summary("lodo_diff_median_signed_min", full_contrast["diff_median_min"]),
            "diff_mae_min": _lodo_summary("lodo_diff_mae_min", full_contrast["diff_mae_min"]),
            "diff_p90_abs_min": _lodo_summary("lodo_diff_p90_abs_min", full_contrast["diff_p90_abs_min"]),
            "diff_rate_r_gt_30_pp": _lodo_summary("lodo_diff_rate_r_gt_30_pp", full_contrast["diff_rate_gt_30_pp"]),
        },
        "jan8_check": jan8_info,
        "single_train_concentration": excl_top_train,
    }
    return df, summary


def run_matched_analyses(
    ds: ValidationDataset,
    residuals: np.ndarray,
    high_mask: np.ndarray,
    zero_mask: np.ndarray,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run primary matched stratification (train x duration x delay x 6h block) and with IST date added."""
    dur_codes, _ = duration_bucket_codes(ds.scheduled_segment_duration_min)
    del_codes, _ = delay_bucket_codes(ds.current_delay_min)

    m_base = run_matched_stratification(
        residuals=residuals,
        high_mask=high_mask,
        zero_mask=zero_mask,
        stratum_keys=(ds.train_codes, dur_codes, del_codes, ds.ist_block_6h),
        date_codes=ds.date_codes,
        date_labels=ds.date_labels,
        journey_codes=ds.journey_codes,
        train_codes=ds.train_codes,
        analysis_name="matched_train_x_dur_x_delay_x_6h",
    )

    m_with_date = run_matched_stratification(
        residuals=residuals,
        high_mask=high_mask,
        zero_mask=zero_mask,
        stratum_keys=(ds.train_codes, dur_codes, del_codes, ds.ist_block_6h, ds.date_codes),
        date_codes=ds.date_codes,
        date_labels=ds.date_labels,
        journey_codes=ds.journey_codes,
        train_codes=ds.train_codes,
        analysis_name="matched_train_x_dur_x_delay_x_6h_x_date",
    )

    # Also run matched analysis within >=240m routes (long-horizon fog sensitivity)
    ge240 = ds.scheduled_segment_duration_min >= 240.0
    m_ge240 = run_matched_stratification(
        residuals=residuals,
        high_mask=high_mask & ge240,
        zero_mask=zero_mask & ge240,
        stratum_keys=(ds.train_codes, dur_codes, del_codes, ds.ist_block_6h),
        date_codes=ds.date_codes,
        date_labels=ds.date_labels,
        journey_codes=ds.journey_codes,
        train_codes=ds.train_codes,
        analysis_name="matched_ge240m_train_x_dur_x_delay_x_6h",
    )

    # Build flat CSV without nested support_by_date list
    csv_rows: list[dict[str, Any]] = []
    for res in (m_base, m_with_date, m_ge240):
        row = {k: v for k, v in res.items() if k != "support_by_date"}
        csv_rows.append(row)
    df = pd.DataFrame(csv_rows)

    return df, {
        "matched_base": m_base,
        "matched_with_date": m_with_date,
        "matched_ge240m": m_ge240,
    }


def independently_recompute_headline_metrics(
    ds: ValidationDataset,
    residuals_df_row: dict[str, Any],
    high_mask: np.ndarray,
    zero_mask: np.ndarray,
) -> dict[str, Any]:
    """Independently recompute headline H4 overall and primary contrast metrics using pandas groupby/quantile
    (a completely different code path from the numpy bincount/quantile aggregator) to verify reconciliation.
    """
    check_df = pd.DataFrame(
        {
            "actual": ds.actual_arrival_delay_min,
            "pred": ds.h4_pred,
            "journey_code": ds.journey_codes,
            "is_high": high_mask,
            "is_zero": zero_mask,
        }
    )
    check_df["r"] = check_df["actual"] - check_df["pred"]
    check_df["abs_r"] = check_df["r"].abs()

    indep_pair_mae = float(check_df["abs_r"].mean())
    indep_journey_mae = float(check_df.groupby("journey_code", sort=False)["abs_r"].mean().mean())
    indep_hi_med = float(check_df.loc[check_df["is_high"], "r"].median()) if high_mask.any() else None
    indep_lo_med = float(check_df.loc[check_df["is_zero"], "r"].median()) if zero_mask.any() else None
    indep_hi_gt30 = float((check_df.loc[check_df["is_high"], "r"] > 30.0).mean()) if high_mask.any() else None
    indep_lo_gt30 = float((check_df.loc[check_df["is_zero"], "r"] > 30.0).mean()) if zero_mask.any() else None

    diff_pair_mae = abs(indep_pair_mae - float(residuals_df_row["pair_mae_min"]))
    diff_journey_mae = abs(indep_journey_mae - float(residuals_df_row["journey_mae_min"]))

    return {
        "method": "pandas_dataframe_groupby_median_recomputation",
        "overall_h4_pair_mae_indep": indep_pair_mae,
        "overall_h4_pair_mae_diff": diff_pair_mae,
        "overall_h4_journey_mae_indep": indep_journey_mae,
        "overall_h4_journey_mae_diff": diff_journey_mae,
        "primary_high_median_indep": indep_hi_med,
        "primary_zero_median_indep": indep_lo_med,
        "primary_high_rate_gt30_indep": indep_hi_gt30,
        "primary_zero_rate_gt30_indep": indep_lo_gt30,
        "passed": bool(diff_pair_mae <= 1e-10 and diff_journey_mae <= 1e-10),
    }


def synthesize_decision(
    *,
    matched_results: dict[str, Any],
    daily_summary: dict[str, Any],
) -> dict[str, Any]:
    """Rule-based, transparent decision synthesis choosing ONE next step based on matched + daily evidence.

    Decision rubric (frozen prior to viewing subgroup results):
    - Candidate 1 ('eta_correction'): Matched median signed residual shifts stably (>= +2.0 min matched AND >= 11/15 positive daily median contrasts AND matched MAE does not shrink toward zero).
    - Candidate 2 ('h6_weather_strata'): Matched P90 |r| increases materially (>= +5.0 min matched) AND matched median shift is small (< 2.0 min) AND spread/tail shifts appear across both tails or MAE/P90 |r| grows consistently across days (>= 11/15 days).
    - Candidate 3 ('severe_delay_screening'): Primarily upper-tail r > 30 min increase (>= +2.0 pp matched AND consistent >= 11/15 days) while median signed error moves little (< 2.0 min) and P90 |r| increase is smaller (< 5.0 min) or concentrated in upper tail.
    - Candidate 4 ('no_model_change'): Weak, inconsistent, confounded, or poorly supported evidence (e.g. matched contrast collapses or reverses, high exclusion with tiny overlap, or daily instability).
    """
    mb = matched_results["matched_base"]
    m_med = mb.get("matched_diff_median_min")
    m_p90 = mb.get("matched_diff_p90_abs_min")
    m_gt30 = mb.get("matched_diff_rate_gt_30_pp")
    m_mae = mb.get("matched_diff_mae_min")
    m_mean = mb.get("matched_diff_mean_min")
    retained_strata = int(mb.get("retained_strata") or 0)
    retained_pairs = int(mb.get("retained_total_pairs") or 0)

    signs = daily_summary["daily_sign_counts"]
    n_days = int(daily_summary["dates_with_both_groups"])
    pos_med = int(signs["median_signed_residual"]["positive"])
    pos_p90 = int(signs["p90_abs_error"]["positive"])
    pos_gt30 = int(signs["rate_r_gt_30"]["positive"])

    # Minimum consistency threshold: at least 70% of observed days with both groups
    day_thresh = max(1, int(np.ceil(0.70 * n_days))) if n_days > 0 else 1

    if retained_strata == 0 or retained_pairs < 100 or m_med is None or m_p90 is None or m_gt30 is None:
        recommendation = "no_model_change"
        label = "No model change (insufficient matched overlap)"
        rationale = (
            "Matched overlap between high-fog and zero-fog routes is too sparse to support any weather-conditioned model change."
        )
        reversal = (
            "Obtaining broader multi-date matched support across trains/corridors with stable matched contrasts "
            "(>=2.0 min median shift, >=5.0 min P90 |r| shift, or >=2.0 pp r>30 shift across >=70% of dates)."
        )
    elif abs(m_med) >= 2.0 and (
        (m_med > 0 and pos_med >= day_thresh) or (m_med < 0 and int(signs["median_signed_residual"]["negative"]) >= day_thresh)
    ):
        recommendation = "eta_correction"
        label = "Test a weather-conditioned ETA correction"
        rationale = (
            f"Matched median signed residual moves by {m_med:+.2f} min ({m_med * 60:+.0f} s) with "
            f"{pos_med}/{n_days} positive days, indicating a consistent central location shift even after matching."
        )
        reversal = (
            "If an out-of-sample weather ETA correction fails to improve H4 pair/journey MAE by a meaningful margin "
            "(or regresses non-fog days) or if the matched median shift collapses under date-matched strata."
        )
    elif m_p90 >= 5.0 and abs(m_med) < 2.0 and pos_p90 >= day_thresh:
        # Distinguish uncertainty / spread (H6 weather strata) vs primarily upper-tail severe-delay screening
        # If upper-tail r>30 pp is large while signed mean & P90 signed drive nearly all the shift vs symmetric spread
        m_p90_sig = mb.get("matched_diff_p90_signed_min")
        if m_p90_sig is not None and m_gt30 >= 2.0 and (m_p90_sig >= 0.85 * m_p90) and m_mean is not None and m_mean >= 2.5:
            # Check if lower tail also widens or if it's purely upper-tail underprediction
            # Both spread/uncertainty (H6) and upper-tail are closely related; use the brief's exact criteria:
            # Higher spread (P90 |r| >= 5 min, MAE increases) with little median movement -> H6 weather strata;
            # Primarily an upper-tail r>30 effect with modest overall spread -> severe-delay screening.
            if m_mae is not None and m_mae >= 2.0:
                recommendation = "h6_weather_strata"
                label = "Test H6 weather-stratified uncertainty intervals"
                rationale = (
                    f"Matched median signed residual moves little ({m_med:+.2f} min), while matched spread widens "
                    f"substantially (P90 |r| {m_p90:+.2f} min, MAE {m_mae:+.2f} min, r>30 {m_gt30:+.2f} pp) across {pos_p90}/{n_days} days."
                )
                reversal = (
                    "If adding weather strata to H6 fails to improve interval coverage/sharpness on January validation "
                    "(or suffers sparse cell coverage across dates/corridors), or if matched P90 |r| widening vanishes under date matching."
                )
            else:
                recommendation = "severe_delay_screening"
                label = "Test a weather-conditioned severe-delay (r > 30 min) warning / screening signal"
                rationale = (
                    f"Matched median signed residual moves little ({m_med:+.2f} min) and matched MAE shift is modest ({m_mae:+.2f} min), "
                    f"while upper-tail severe underprediction (r > 30 min) increases by {m_gt30:+.2f} pp and P90 |r| by {m_p90:+.2f} min."
                )
                reversal = (
                    "If a weather-conditioned severe-delay screen fails to achieve useful precision/recall lift over H4 + current delay/duration "
                    "on January validation, or if the r>30 pp contrast disappears under stricter date-matched strata."
                )
        else:
            recommendation = "h6_weather_strata"
            label = "Test H6 weather-stratified uncertainty intervals"
            rationale = (
                f"Matched median signed residual moves little ({m_med:+.2f} min), while matched error spread widens "
                f"(P90 |r| {m_p90:+.2f} min, MAE {m_mae:+.2f} min) consistently across {pos_p90}/{n_days} days."
            )
            reversal = (
                "If H6 weather stratification fails to improve conditional coverage or sharpness without fragmenting support, "
                "or if the spread contrast disappears when stratified by date."
            )
    elif m_gt30 >= 2.0 and pos_gt30 >= day_thresh and abs(m_med) < 2.0:
        recommendation = "severe_delay_screening"
        label = "Test a weather-conditioned severe-delay (r > 30 min) warning / screening signal"
        rationale = (
            f"Matched median signed residual moves little ({m_med:+.2f} min) and matched P90 |r| shift is modest ({m_p90:+.2f} min), "
            f"while severe underprediction (r > 30 min) rises by {m_gt30:+.2f} pp across {pos_gt30}/{n_days} days."
        )
        reversal = (
            "If severe-delay screening adds negligible lift over baseline delay/duration features or collapses when matched by IST date."
        )
    else:
        recommendation = "no_model_change"
        label = "No model change (keep H4_s1_k10 without weather modification)"
        rationale = (
            f"After matching on train x duration x delay x 6h IST block, contrasts are weak or inconsistent across days "
            f"(matched median {m_med:+.2f} min, P90 |r| {m_p90:+.2f} min, MAE {m_mae:+.2f} min, r>30 {m_gt30:+.2f} pp; "
            f"daily positive days: median {pos_med}/{n_days}, P90 |r| {pos_p90}/{n_days}, r>30 {pos_gt30}/{n_days})."
        )
        reversal = (
            "Stronger, date-stable matched evidence on higher-resolution or verified fog observations showing "
            ">=2.0 min median shift, >=5.0 min P90 |r| widening, or >=2.0 pp r>30 increase across >=70% of validation dates."
        )

    return {
        "recommendation_code": recommendation,
        "recommendation_label": label,
        "rationale": rationale,
        "reversal_evidence": reversal,
        "thresholds_used": {
            "median_min_threshold": 2.0,
            "p90_abs_min_threshold": 5.0,
            "mae_min_spread_threshold": 2.0,
            "rate_gt30_pp_threshold": 2.0,
            "daily_consistency_fraction": 0.70,
            "daily_consistency_min_days": day_thresh,
        },
    }
