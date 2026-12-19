"""Report rendering, CSV reload reconciliation, and compact review ZIP builder."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import zipfile

import numpy as np
import pandas as pd

from contract import ContractError, sha256_file


def _fmt_min_sec(val: float | None) -> str:
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return "N/A"
    secs = val * 60.0
    sign = "+" if val > 0 else ""
    return f"{sign}{val:.2f} min ({sign}{secs:.0f} s)"


def _fmt_min_sec_plain(val: float | None) -> str:
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return "N/A"
    secs = val * 60.0
    return f"{val:.2f} min ({secs:.0f} s)"


def _fmt_pp(val: float | None) -> str:
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return "N/A"
    sign = "+" if val > 0 else ""
    return f"{sign}{val:.2f} pp"


def _fmt_rate(rate: float | None, count: int | None) -> str:
    if rate is None or (isinstance(rate, float) and not np.isfinite(rate)):
        return "N/A"
    c_str = f"{int(count):,}" if count is not None else "?"
    return f"{rate * 100.0:.2f}% ({c_str})"


def reload_and_verify_csvs(
    staging_dir: Path,
    *,
    expected_total_rows: int,
    primary_exposure_table: str,
    independent_recomp: dict[str, Any],
) -> dict[str, Any]:
    """Reread saved CSVs from disk and verify totals, non-null consistency, and headline reconciliation."""
    cov_df = pd.read_csv(staging_dir / "coverage.csv")
    rg_df = pd.read_csv(staging_dir / "residual_groups.csv")
    mc_df = pd.read_csv(staging_dir / "matched_contrasts.csv")
    ds_df = pd.read_csv(staging_dir / "daily_sensitivity.csv")

    checks: dict[str, Any] = {}

    # 1. Verify overall_h4 row count equals expected_total_rows
    ov = rg_df[rg_df["table_name"] == "overall_h4"]
    if len(ov) != 1 or int(ov.iloc[0]["pairs"]) != expected_total_rows:
        raise ContractError(
            f"Reloaded residual_groups.csv overall_h4 count mismatch: got {ov['pairs'].tolist()}, expected {expected_total_rows}"
        )
    checks["overall_h4_pairs"] = int(ov.iloc[0]["pairs"])

    # 2. Verify every exhaustive partition table sums to expected_total_rows
    partition_tables = [
        primary_exposure_table,
        "h5_fog_a_bucket",
        "h5_fog_b_bucket",
        "scheduled_duration_bucket",
        "current_delay_bucket",
    ]
    for opt_t in (
        "route_coverage_status",
        "route_potential_fog_fraction_all_covered",
        "route_potential_fog_fraction_complete_cov",
        "route_wmo_fog_fraction_all_covered",
        "route_longest_potential_fog_streak",
        "curr_potential_fog_flag",
        "dest_eta_potential_fog_flag",
        "endpoints_vs_intermediate_potential_fog",
        "route_min_dewpoint_depression_c",
        "route_max_relative_humidity_pct",
        "route_min_wind_speed_kmh",
        "curr_metar_visibility_m",
        "dest_metar_visibility_m",
    ):
        if (rg_df["table_name"] == opt_t).any():
            partition_tables.append(opt_t)

    table_sums: dict[str, int] = {}
    for tname in partition_tables:
        sub = rg_df[rg_df["table_name"] == tname]
        s = int(sub["pairs"].sum())
        table_sums[tname] = s
        if s != expected_total_rows:
            raise ContractError(
                f"Reloaded residual_groups.csv table {tname!r} pairs sum {s} != {expected_total_rows}"
            )
    checks["partition_table_sums_verified"] = len(table_sums)

    # 3. Verify daily_sensitivity total_pairs_on_date sums to expected_total_rows
    daily_total_sum = int(ds_df["total_pairs_on_date"].sum())
    if daily_total_sum != expected_total_rows:
        raise ContractError(
            f"Reloaded daily_sensitivity.csv total_pairs_on_date sum {daily_total_sum} != {expected_total_rows}"
        )
    checks["daily_total_pairs_sum"] = daily_total_sum

    # 4. Verify reloaded overall_h4 MAE matches independent pandas recomputation within 1e-9
    reloaded_pair_mae = float(ov.iloc[0]["pair_mae_min"])
    reloaded_journey_mae = float(ov.iloc[0]["journey_mae_min"])
    pair_diff = abs(reloaded_pair_mae - float(independent_recomp["overall_h4_pair_mae_indep"]))
    journey_diff = abs(reloaded_journey_mae - float(independent_recomp["overall_h4_journey_mae_indep"]))
    if pair_diff > 1e-9 or journey_diff > 1e-9:
        raise ContractError(
            f"Reloaded CSV vs independent recomputation mismatch: pair_diff={pair_diff:.3e}, journey_diff={journey_diff:.3e}"
        )
    checks["reloaded_vs_indep_pair_mae_diff"] = pair_diff
    checks["reloaded_vs_indep_journey_mae_diff"] = journey_diff
    checks["csv_row_counts"] = {
        "coverage.csv": int(len(cov_df)),
        "residual_groups.csv": int(len(rg_df)),
        "matched_contrasts.csv": int(len(mc_df)),
        "daily_sensitivity.csv": int(len(ds_df)),
    }
    checks["passed"] = True
    return checks


def render_report_md(
    *,
    run_id: str,
    primary_mode: str,
    input_audit: dict[str, Any],
    residual_groups_df: pd.DataFrame,
    matched_results: dict[str, Any],
    daily_df: pd.DataFrame,
    daily_summary: dict[str, Any],
    decision: dict[str, Any],
    independent_recomp: dict[str, Any],
) -> str:
    """Render concise, decision-first diagnostic report.md."""
    mb = matched_results["matched_base"]
    md = matched_results["matched_with_date"]
    m240 = matched_results["matched_ge240m"]
    full = daily_summary["full_primary_raw_contrast"]
    signs = daily_summary["daily_sign_counts"]
    lodo = daily_summary["lodo_ranges"]
    pop = input_audit["population"]
    bench = input_audit["benchmark_parity"]

    # Helper to pull a row from residual_groups_df
    def _get_row(tname: str, glabel: str) -> dict[str, Any] | None:
        m = residual_groups_df[
            (residual_groups_df["table_name"] == tname) & (residual_groups_df["group_label"] == glabel)
        ]
        if m.empty:
            return None
        return m.iloc[0].to_dict()

    primary_tname = (
        "primary_exposure"
        if primary_mode == "route_fog_fraction_full_coverage"
        else "primary_exposure_h5_bucket_fallback"
    )
    hi_label = "full_cov_frac_ge_0.50" if primary_mode == "route_fog_fraction_full_coverage" else "fog_b_2_frac_ge_0.5"
    lo_label = "full_cov_frac_0" if primary_mode == "route_fog_fraction_full_coverage" else "fog_b_0_frac_eq_0"
    hi_row = _get_row(primary_tname, hi_label)
    lo_row = _get_row(primary_tname, lo_label)
    ov_row = _get_row("overall_h4", "all_validation")

    # Identify strongest counterexample (e.g., matched vs raw shrinkage, date-matched collapse, or negative/reversed day or METAR/short-duration subgroup)
    counter_lines: list[str] = []
    # Check raw vs matched attenuation
    if full["diff_p90_abs_min"] is not None and mb["matched_diff_p90_abs_min"] is not None:
        counter_lines.append(
            f"- **Confounding attenuation (raw vs matched)**: Raw high-vs-zero P90 |r| contrast is "
            f"{_fmt_min_sec(full['diff_p90_abs_min'])}, pair MAE contrast is {_fmt_min_sec(full['diff_mae_min'])}, "
            f"and r>30 rate contrast is {_fmt_pp(full['diff_rate_gt_30_pp'])}; after exact matching on "
            f"`train_no x duration_bucket x delay_bucket x 6h_IST_block` "
            f"(retaining {mb['retained_high_pairs']:,} high + {mb['retained_zero_pairs']:,} zero pairs across "
            f"{mb['retained_strata']:,}/{mb['total_strata']:,} strata, excluding {mb['excluded_total_share']*100:.1f}% of eligible rows), "
            f"these shift to median {_fmt_min_sec(mb['matched_diff_median_min'])}, "
            f"MAE {_fmt_min_sec(mb['matched_diff_mae_min'])}, "
            f"P90 |r| {_fmt_min_sec(mb['matched_diff_p90_abs_min'])}, "
            f"and r>30 {_fmt_pp(mb['matched_diff_rate_gt_30_pp'])}."
        )
    # Check date-matched overlap / attenuation
    if md["retained_strata"] == 0:
        counter_lines.append(
            "- **Zero within-date overlap**: Adding IST prediction date to the matching key leaves 0 overlapping strata."
        )
    else:
        counter_lines.append(
            f"- **With IST date added to matching**: Only {md['retained_strata']:,}/{md['total_strata']:,} strata overlap "
            f"({md['retained_high_pairs']:,} high, {md['retained_zero_pairs']:,} zero; {md['excluded_total_share']*100:.1f}% excluded), "
            f"yielding matched median {_fmt_min_sec(md['matched_diff_median_min'])}, "
            f"MAE {_fmt_min_sec(md['matched_diff_mae_min'])}, "
            f"P90 |r| {_fmt_min_sec(md['matched_diff_p90_abs_min'])}, "
            f"r>30 {_fmt_pp(md['matched_diff_rate_gt_30_pp'])}."
        )
    # Check worst/negative daily contrast
    valid_days = daily_df.dropna(subset=["diff_median_signed_min", "diff_rate_r_gt_30_pp"])
    if not valid_days.empty:
        min_med_row = valid_days.loc[valid_days["diff_median_signed_min"].idxmin()]
        min_gt30_row = valid_days.loc[valid_days["diff_rate_r_gt_30_pp"].idxmin()]
        counter_lines.append(
            f"- **Weakest/reversed calendar dates**: Smallest daily median contrast on `{min_med_row['date_ist']}` "
            f"({_fmt_min_sec(float(min_med_row['diff_median_signed_min']))}, "
            f"n_high={int(min_med_row['high_pairs']):,}, n_zero={int(min_med_row['zero_pairs']):,}); "
            f"smallest r>30 contrast on `{min_gt30_row['date_ist']}` "
            f"({_fmt_pp(float(min_gt30_row['diff_rate_r_gt_30_pp']))}, "
            f"n_high={int(min_gt30_row['high_pairs']):,}, n_zero={int(min_gt30_row['zero_pairs']):,})."
        )

    lines: list[str] = [
        f"# Neon Weather Residuals Diagnostic (`{run_id}`)",
        "",
        "> **Exploratory diagnostic only.** January 2026 validation already informed H4 selection from 33 configurations and prior research. Results do not prove causality, calibrated passenger risk, or approval to deploy. H4_s1_k10 remains the serving baseline.",
        "",
        "## 1. Decision & Recommendation",
        "",
        f"**Recommended next step (ONE):** **{decision['recommendation_label']}** (`{decision['recommendation_code']}`)",
        "",
        f"- **Rationale:** {decision['rationale']}",
        f"- **What would reverse this recommendation:** {decision['reversal_evidence']}",
        "",
        "### Compact Decision Table",
        "",
        "| Contrast / Check | Denominator (High vs Zero) | Median Signed r | Mean Signed r | Pair MAE | P90 \\|r\\| | Share r > 30 min |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| **Raw primary (`{primary_mode}`)** | {full['high_pairs']:,} vs {full['zero_pairs']:,} | {_fmt_min_sec(full['diff_median_min'])} | {_fmt_min_sec(full['diff_mean_min'])} | {_fmt_min_sec(full['diff_mae_min'])} | {_fmt_min_sec(full['diff_p90_abs_min'])} | {_fmt_pp(full['diff_rate_gt_30_pp'])} |",
        f"| **Matched (`train x dur x delay x 6h`)** | {mb['retained_high_pairs']:,} vs {mb['retained_zero_pairs']:,} ({mb['retained_strata']:,} strata, mass={mb['total_matched_mass']:,.1f}) | {_fmt_min_sec(mb['matched_diff_median_min'])} | {_fmt_min_sec(mb['matched_diff_mean_min'])} | {_fmt_min_sec(mb['matched_diff_mae_min'])} | {_fmt_min_sec(mb['matched_diff_p90_abs_min'])} | {_fmt_pp(mb['matched_diff_rate_gt_30_pp'])} |",
        f"| **Matched + IST date (`... x date`)** | {md['retained_high_pairs']:,} vs {md['retained_zero_pairs']:,} ({md['retained_strata']:,} strata, mass={md['total_matched_mass']:,.1f}) | {_fmt_min_sec(md['matched_diff_median_min'])} | {_fmt_min_sec(md['matched_diff_mean_min'])} | {_fmt_min_sec(md['matched_diff_mae_min'])} | {_fmt_min_sec(md['matched_diff_p90_abs_min'])} | {_fmt_pp(md['matched_diff_rate_gt_30_pp'])} |",
        f"| **Matched within >=240m routes** | {m240['retained_high_pairs']:,} vs {m240['retained_zero_pairs']:,} ({m240['retained_strata']:,} strata) | {_fmt_min_sec(m240['matched_diff_median_min'])} | {_fmt_min_sec(m240['matched_diff_mean_min'])} | {_fmt_min_sec(m240['matched_diff_mae_min'])} | {_fmt_min_sec(m240['matched_diff_p90_abs_min'])} | {_fmt_pp(m240['matched_diff_rate_gt_30_pp'])} |",
        "",
        "## 2. Strongest Measured Contrast & Strongest Counterexample",
        "",
    ]

    if hi_row and lo_row and ov_row:
        lines.extend(
            [
                f"- **Primary exposure (`{hi_label}` vs `{lo_label}`):**",
                f"  - High fog (`>=0.50`, full route coverage): {int(hi_row['pairs']):,} pairs ({hi_row['share_of_population']*100:.2f}%), {int(hi_row['distinct_journeys']):,} journeys, {int(hi_row['distinct_trains']):,} trains, {int(hi_row['distinct_dates'])} dates — median r = {_fmt_min_sec_plain(hi_row['median_signed_residual_min'])}, mean r = {_fmt_min_sec_plain(hi_row['mean_signed_residual_min'])}, MAE = {_fmt_min_sec_plain(hi_row['pair_mae_min'])}, journey MAE = {_fmt_min_sec_plain(hi_row['journey_mae_min'])}, P90 |r| = {_fmt_min_sec_plain(hi_row['p90_abs_error_min'])}, r>30 = {_fmt_rate(hi_row['rate_r_gt_30'], hi_row['count_r_gt_30'])}.",
                f"  - Zero fog (`==0`, full route coverage): {int(lo_row['pairs']):,} pairs ({lo_row['share_of_population']*100:.2f}%), {int(lo_row['distinct_journeys']):,} journeys, {int(lo_row['distinct_trains']):,} trains, {int(lo_row['distinct_dates'])} dates — median r = {_fmt_min_sec_plain(lo_row['median_signed_residual_min'])}, mean r = {_fmt_min_sec_plain(lo_row['mean_signed_residual_min'])}, MAE = {_fmt_min_sec_plain(lo_row['pair_mae_min'])}, journey MAE = {_fmt_min_sec_plain(lo_row['journey_mae_min'])}, P90 |r| = {_fmt_min_sec_plain(lo_row['p90_abs_error_min'])}, r>30 = {_fmt_rate(lo_row['rate_r_gt_30'], lo_row['count_r_gt_30'])}.",
                f"  - Overall H4 validation baseline ({int(ov_row['pairs']):,} pairs): median r = {_fmt_min_sec_plain(ov_row['median_signed_residual_min'])}, mean r = {_fmt_min_sec_plain(ov_row['mean_signed_residual_min'])}, MAE = {_fmt_min_sec_plain(ov_row['pair_mae_min'])}, journey MAE = {_fmt_min_sec_plain(ov_row['journey_mae_min'])}, P90 |r| = {_fmt_min_sec_plain(ov_row['p90_abs_error_min'])}, r>30 = {_fmt_rate(ov_row['rate_r_gt_30'], ov_row['count_r_gt_30'])}.",
            ]
        )

    lines.extend(["", "### Strongest Counterexamples & Confounding Checks", ""])
    lines.extend(counter_lines)

    # Intermediate-only vs endpoints check
    ep0_r0 = _get_row("endpoints_vs_intermediate_potential_fog", "both_endpoints_0_route_frac_0")
    ep0_rgt0 = _get_row("endpoints_vs_intermediate_potential_fog", "both_endpoints_0_route_frac_gt_0")
    if ep0_r0 and ep0_rgt0:
        lines.extend(
            [
                "",
                "## 3. Selected Subgroup Highlights (see `residual_groups.csv` for all tables)",
                "",
                f"- **Both endpoints unflagged (`curr=0 & dest_eta=0`), intermediate route fog > 0 vs = 0:** "
                f"{int(ep0_rgt0['pairs']):,} vs {int(ep0_r0['pairs']):,} pairs; "
                f"median r {_fmt_min_sec_plain(ep0_rgt0['median_signed_residual_min'])} vs {_fmt_min_sec_plain(ep0_r0['median_signed_residual_min'])}, "
                f"MAE {_fmt_min_sec_plain(ep0_rgt0['pair_mae_min'])} vs {_fmt_min_sec_plain(ep0_r0['pair_mae_min'])}, "
                f"P90 |r| {_fmt_min_sec_plain(ep0_rgt0['p90_abs_error_min'])} vs {_fmt_min_sec_plain(ep0_r0['p90_abs_error_min'])}, "
                f"r>30 {_fmt_rate(ep0_rgt0['rate_r_gt_30'], ep0_rgt0['count_r_gt_30'])} vs {_fmt_rate(ep0_r0['rate_r_gt_30'], ep0_r0['count_r_gt_30'])}.",
            ]
        )

    # Duration >=240m vs <240m primary cross
    ge240_hi = _get_row("primary_exposure_x_duration_ge240", ">=240m__high_fog_ge_0.50")
    ge240_lo = _get_row("primary_exposure_x_duration_ge240", ">=240m__zero_fog")
    lt240_hi = _get_row("primary_exposure_x_duration_ge240", "<240m__high_fog_ge_0.50")
    lt240_lo = _get_row("primary_exposure_x_duration_ge240", "<240m__zero_fog")
    if ge240_hi and ge240_lo and lt240_hi and lt240_lo:
        lines.extend(
            [
                f"- **Scheduled duration >= 240m (high vs zero):** {int(ge240_hi['pairs']):,} vs {int(ge240_lo['pairs']):,} pairs; "
                f"median r {_fmt_min_sec_plain(ge240_hi['median_signed_residual_min'])} vs {_fmt_min_sec_plain(ge240_lo['median_signed_residual_min'])}, "
                f"P90 |r| {_fmt_min_sec_plain(ge240_hi['p90_abs_error_min'])} vs {_fmt_min_sec_plain(ge240_lo['p90_abs_error_min'])}, "
                f"r>30 {_fmt_rate(ge240_hi['rate_r_gt_30'], ge240_hi['count_r_gt_30'])} vs {_fmt_rate(ge240_lo['rate_r_gt_30'], ge240_lo['count_r_gt_30'])}.",
                f"- **Scheduled duration < 240m (high vs zero):** {int(lt240_hi['pairs']):,} vs {int(lt240_lo['pairs']):,} pairs; "
                f"median r {_fmt_min_sec_plain(lt240_hi['median_signed_residual_min'])} vs {_fmt_min_sec_plain(lt240_lo['median_signed_residual_min'])}, "
                f"P90 |r| {_fmt_min_sec_plain(lt240_hi['p90_abs_error_min'])} vs {_fmt_min_sec_plain(lt240_lo['p90_abs_error_min'])}, "
                f"r>30 {_fmt_rate(lt240_hi['rate_r_gt_30'], lt240_hi['count_r_gt_30'])} vs {_fmt_rate(lt240_lo['rate_r_gt_30'], lt240_lo['count_r_gt_30'])}.",
            ]
        )

    # METAR observed contrast (within observed population only)
    cm_lt500 = _get_row("curr_metar_visibility_m", "<500m")
    cm_ge3000 = _get_row("curr_metar_visibility_m", ">=3000m")
    dm_lt500 = _get_row("dest_metar_visibility_m", "<500m")
    dm_ge3000 = _get_row("dest_metar_visibility_m", ">=3000m")
    if cm_lt500 and cm_ge3000:
        lines.append(
            f"- **Current METAR visibility (<500m vs >=3000m, observed airport subset only):** "
            f"{int(cm_lt500['pairs']):,} vs {int(cm_ge3000['pairs']):,} pairs; "
            f"median r {_fmt_min_sec_plain(cm_lt500['median_signed_residual_min'])} vs {_fmt_min_sec_plain(cm_ge3000['median_signed_residual_min'])}, "
            f"P90 |r| {_fmt_min_sec_plain(cm_lt500['p90_abs_error_min'])} vs {_fmt_min_sec_plain(cm_ge3000['p90_abs_error_min'])}, "
            f"r>30 {_fmt_rate(cm_lt500['rate_r_gt_30'], cm_lt500['count_r_gt_30'])} vs {_fmt_rate(cm_ge3000['rate_r_gt_30'], cm_ge3000['count_r_gt_30'])}."
        )
    if dm_lt500 and dm_ge3000:
        lines.append(
            f"- **Destination METAR visibility (<500m vs >=3000m, observed airport subset only):** "
            f"{int(dm_lt500['pairs']):,} vs {int(dm_ge3000['pairs']):,} pairs; "
            f"median r {_fmt_min_sec_plain(dm_lt500['median_signed_residual_min'])} vs {_fmt_min_sec_plain(dm_ge3000['median_signed_residual_min'])}, "
            f"P90 |r| {_fmt_min_sec_plain(dm_lt500['p90_abs_error_min'])} vs {_fmt_min_sec_plain(dm_ge3000['p90_abs_error_min'])}, "
            f"r>30 {_fmt_rate(dm_lt500['rate_r_gt_30'], dm_lt500['count_r_gt_30'])} vs {_fmt_rate(dm_ge3000['rate_r_gt_30'], dm_ge3000['count_r_gt_30'])}."
        )

    # Trains 12003 and 12004
    for tno in ("12003", "12004"):
        thi = _get_row(f"train_{tno}_primary_exposure", "high_fog_ge_0.50")
        tlo = _get_row(f"train_{tno}_primary_exposure", "zero_fog")
        if thi and tlo:
            lines.append(
                f"- **Train `{tno}` (high vs zero):** {int(thi['pairs']):,} vs {int(tlo['pairs']):,} pairs; "
                f"median r {_fmt_min_sec_plain(thi['median_signed_residual_min'])} vs {_fmt_min_sec_plain(tlo['median_signed_residual_min'])}, "
                f"MAE {_fmt_min_sec_plain(thi['pair_mae_min'])} vs {_fmt_min_sec_plain(tlo['pair_mae_min'])}, "
                f"r>30 {_fmt_rate(thi['rate_r_gt_30'], thi['count_r_gt_30'])} vs {_fmt_rate(tlo['rate_r_gt_30'], tlo['count_r_gt_30'])}."
            )

    # Section 4: Daily sensitivity & LODO
    jan8 = daily_summary.get("jan8_check")
    top_t = daily_summary.get("single_train_concentration") or {}
    lines.extend(
        [
            "",
            "## 4. Daily Sensitivity, LODO, and Concentration Checks",
            "",
            f"- **Effective calendar sample:** {daily_summary['dates_total']} IST dates (not {pop['rows']:,} independent weather events); {daily_summary['dates_with_both_groups']} dates contain both primary exposure groups.",
            f"- **Daily sign counts (high - zero):** "
            f"median signed r: +{signs['median_signed_residual']['positive']} / -{signs['median_signed_residual']['negative']} / ={signs['median_signed_residual']['tied']}; "
            f"MAE: +{signs['pair_mae']['positive']} / -{signs['pair_mae']['negative']} / ={signs['pair_mae']['tied']}; "
            f"P90 |r|: +{signs['p90_abs_error']['positive']} / -{signs['p90_abs_error']['negative']} / ={signs['p90_abs_error']['tied']}; "
            f"r>30 rate: +{signs['rate_r_gt_30']['positive']} / -{signs['rate_r_gt_30']['negative']} / ={signs['rate_r_gt_30']['tied']}.",
            f"- **Leave-one-IST-date-out (LODO) raw contrast ranges:**",
            f"  - Median signed r: [{_fmt_min_sec(lodo['diff_median_signed_min']['min'])}, {_fmt_min_sec(lodo['diff_median_signed_min']['max'])}] (most influential: `{lodo['diff_median_signed_min']['most_influential_date']}`)",
            f"  - Pair MAE: [{_fmt_min_sec(lodo['diff_mae_min']['min'])}, {_fmt_min_sec(lodo['diff_mae_min']['max'])}] (most influential: `{lodo['diff_mae_min']['most_influential_date']}`)",
            f"  - P90 |r|: [{_fmt_min_sec(lodo['diff_p90_abs_min']['min'])}, {_fmt_min_sec(lodo['diff_p90_abs_min']['max'])}] (most influential: `{lodo['diff_p90_abs_min']['most_influential_date']}`)",
            f"  - Share r>30: [{_fmt_pp(lodo['diff_rate_r_gt_30_pp']['min'])}, {_fmt_pp(lodo['diff_rate_r_gt_30_pp']['max'])}] (most influential: `{lodo['diff_rate_r_gt_30_pp']['most_influential_date']}`)",
        ]
    )
    if jan8 is not None:
        lines.append(
            f"- **Jan 8 (`2026-01-08`) check:** high={int(jan8['high_pairs']):,}, zero={int(jan8['zero_pairs']):,}, "
            f"daily diff median={_fmt_min_sec(jan8['diff_median_signed_min'])}, "
            f"MAE={_fmt_min_sec(jan8['diff_mae_min'])}, P90 |r|={_fmt_min_sec(jan8['diff_p90_abs_min'])}, "
            f"r>30={_fmt_pp(jan8['diff_rate_r_gt_30_pp'])}; LODO without Jan 8: "
            f"median={_fmt_min_sec(jan8['lodo_diff_median_signed_min'])}, P90 |r|={_fmt_min_sec(jan8['lodo_diff_p90_abs_min'])}, "
            f"r>30={_fmt_pp(jan8['lodo_diff_rate_r_gt_30_pp'])}."
        )
    if top_t.get("top_train_no"):
        lines.append(
            f"- **Single-train concentration:** Largest train in high-fog group is `{top_t['top_train_no']}` "
            f"({top_t['top_train_high_pairs']:,} pairs, {top_t['top_train_high_share']*100:.2f}% of high-fog pairs); "
            f"excluding it leaves raw contrasts at median {_fmt_min_sec(top_t['diff_median_excl_top_train_min'])}, "
            f"P90 |r| {_fmt_min_sec(top_t['diff_p90_abs_excl_top_train_min'])}, "
            f"r>30 {_fmt_pp(top_t['diff_rate_gt_30_excl_top_train_pp'])}."
        )

    lines.extend(
        [
            "",
            "## 5. Integrity Gates & Limitations",
            "",
            f"- **Population verified:** {pop['rows']:,} pairs, {pop['distinct_journeys']:,} journeys, {pop['distinct_trains']:,} trains, {pop['n_ist_dates']} IST dates.",
            f"- **Frozen benchmark parity:** M0 pair MAE = {bench['m0_pair_mae_measured']:.8f} min, H4 pair MAE = {bench['h4_pair_mae_measured']:.8f} min, H4 journey MAE = {bench['h4_journey_mae_measured']:.8f} min (all within {bench['tolerance_min']:.1e} min).",
            f"- **Independent recomputation (`{independent_recomp['method']}`):** overall H4 pair MAE diff = {independent_recomp['overall_h4_pair_mae_diff']:.3e}, journey MAE diff = {independent_recomp['overall_h4_journey_mae_diff']:.3e}.",
            "- **Key limitations:** (1) 15 calendar dates only, with strong within-journey and within-day spatial correlation; (2) longer routes have more intermediate stops and therefore greater probability of encountering extreme weather extrema (min DPD, max RH, min wind) — extrema need not co-occur at the same stop; (3) forecast potential-fog flags are archived NWP proxies, not verified track-level fog; (4) METAR covers only ~10–11% of pairs within 30 km of 13 airports (urban/corridor selection bias); (5) row-level p-values are intentionally omitted due to strong journey/date dependence.",
            "",
        ]
    )
    return "\n".join(lines)


def build_and_verify_review_zip(
    *,
    experiment_dir: Path,
    run_output_dir: Path,
    zip_path: Path,
) -> dict[str, Any]:
    """Create a compact review ZIP containing source, tests, README, aggregate reports, and manifest only.
    Excludes row-level data, predictions, binaries, credentials, caches, and prior runs.
    """
    experiment_dir = experiment_dir.resolve()
    run_output_dir = run_output_dir.resolve()
    zip_path = zip_path.resolve()
    zip_path.parent.mkdir(parents=True, exist_ok=True)

    # Collect allowed files strictly by allowlist
    entries_to_pack: list[tuple[Path, str]] = []

    # 1. Source, README, .gitignore, tests inside experiment_dir
    for p in sorted(experiment_dir.iterdir()):
        if p.is_file() and (p.suffix in {".py", ".md"} or p.name == ".gitignore"):
            entries_to_pack.append((p, p.name))
    tests_dir = experiment_dir / "tests"
    if tests_dir.is_dir():
        for p in sorted(tests_dir.rglob("*.py")):
            if "__pycache__" in p.parts:
                continue
            rel = p.relative_to(experiment_dir).as_posix()
            entries_to_pack.append((p, rel))

    # 2. Aggregate reports & manifest from run_output_dir only
    allowed_run_files = (
        "coverage.csv",
        "residual_groups.csv",
        "matched_contrasts.csv",
        "daily_sensitivity.csv",
        "report.md",
        "input_audit.json",
        "summary.json",
        "manifest.json",
    )
    for fname in allowed_run_files:
        fp = run_output_dir / fname
        if fp.is_file():
            entries_to_pack.append((fp, f"output/{fname}"))

    tmp_zip = zip_path.parent / f".{zip_path.name}.tmp"
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for src, arcname in entries_to_pack:
            zf.write(src, arcname=arcname)
    tmp_zip.replace(zip_path)

    # Verify archive integrity and contents
    forbidden_ext = {".parquet", ".pkl", ".joblib", ".bin", ".exe", ".dll", ".env", ".pyc"}
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise ContractError(f"Review ZIP integrity test failed on entry: {bad}")
        names = zf.namelist()
        for nm in names:
            ext = Path(nm).suffix.lower()
            if ext in forbidden_ext or "__pycache__" in nm:
                raise ContractError(f"Forbidden file found in review ZIP: {nm}")

    return {
        "zip_path": str(zip_path),
        "bytes": int(zip_path.stat().st_size),
        "sha256": sha256_file(zip_path),
        "entries": names,
        "entry_count": len(names),
    }
