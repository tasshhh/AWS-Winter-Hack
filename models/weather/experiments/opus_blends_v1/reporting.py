"""Decision synthesis, report.md rendering, reload verification, manifest, and compact review ZIP."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from pathlib import Path
from typing import Any
import zipfile

import pandas as pd

from gates import (
    EXPERIMENT_NAME,
    GateError,
    PROVISIONAL_BENCHMARK_SEC,
    RECONCILIATION_TOL,
    sha256_file,
    write_json_strict,
)


def synthesize_decision(
    *,
    selection_payload: Mapping[str, Any],
    locked_df: pd.DataFrame,
    intervals_df: pd.DataFrame,
    per_train_summary: Mapping[str, Any],
    attribution_audit: Mapping[str, Any],
    e1_included: bool,
    available_weather: Sequence[str],
) -> dict[str, Any]:
    """Produce explicit recommendation: keep H4, investigate one specific blend, or investigate uncertainty only."""
    h4_dec = selection_payload["decisions"]["H4"]
    h4_late = locked_df[
        (locked_df["window"] == "late_jan8_15")
        & (locked_df["family"] == "H4")
        & (locked_df["comparison_type"] == "locked_vs_own_reference")
    ].iloc[0]
    h4_ci = intervals_df[intervals_df["comparison"] == "H4_locked_vs_H4"].iloc[0]

    h4_gain_sec = float(h4_late["gain_vs_ref_sec"])
    h4_u30_pp = float(h4_late["underpred_gt_30_diff_vs_ref_pp"])
    h4_ci_lo_sec = float(h4_ci["pair_ci_low_sec"])
    h4_ci_hi_sec = float(h4_ci["pair_ci_high_sec"])
    h4_worst = per_train_summary["H4"]["worst_5_ge_10_journeys"]
    h4_worst_is_ge10 = bool(h4_worst)
    if not h4_worst:
        h4_worst = per_train_summary["H4"]["worst_5_all_trains"]
    h4_worst_rec = h4_worst[0] if h4_worst else None
    e1_worst_rec = None
    if e1_included and "E1" in per_train_summary:
        e1_w = per_train_summary["E1"]["worst_5_ge_10_journeys"] or per_train_summary["E1"]["worst_5_all_trains"]
        e1_worst_rec = e1_w[0] if e1_w else None

    e1_survived_control = False
    e1_weather_net_sec = 0.0
    e1_weather_u30_pp = 0.0
    e1_dec = None
    if e1_included and "E1" in selection_payload["decisions"]:
        e1_dec = selection_payload["decisions"]["E1"]
        e1_ctrl = attribution_audit.get("e1_control_check_late") or {}
        e1_weather_net_sec = float(e1_ctrl.get("weather_net_gain_p_vs_c_sec", 0.0))
        e1_weather_u30_pp = float(e1_ctrl.get("underpred_gt_30_diff_p_vs_c_pp", 0.0))
        e1_ctrl_ci_rows = intervals_df[intervals_df["comparison"] == "E1_locked_vs_control_C"]
        if len(e1_ctrl_ci_rows) == 1:
            e1_ctrl_ci_lo = float(e1_ctrl_ci_rows.iloc[0]["pair_ci_low_sec"])
            e1_survived_control = (e1_weather_net_sec > 0.0) and (e1_ctrl_ci_lo > 0.0)
        else:
            e1_survived_control = e1_weather_net_sec > 0.0

    # Extra serving dependencies if weather is added
    extra_deps_h5 = [
        "live/cached station or route weather ingestion feed (Open-Meteo / METAR / fog pipeline)",
        "station-to-weather spatial/temporal alignment and route coverage computation",
        "H5 weather lookup tables (L1-L5) alongside frozen H4 tables",
    ]
    if e1_included:
        extra_deps_e1_blend = extra_deps_h5 + ["G1 gradient-boosting model artifact + feature pipeline"]
    else:
        extra_deps_e1_blend = extra_deps_h5

    # Decision logic grounded strictly in measured late-window results
    if h4_dec["alpha"] == 0.0 and (not e1_survived_control):
        rec_code = "keep_h4"
        rec_label = "Keep H4_s1_k10 unchanged (do not add H5 weather blend)"
        rationale = (
            "Early-window selection chose alpha=0.00 (unmodified H4) for the primary H4 family, "
            "and no material weather-attributed gain survived the E1 control check on Jan 8-15."
        )
    elif h4_gain_sec >= PROVISIONAL_BENCHMARK_SEC and h4_ci_lo_sec > 0.0:
        rec_code = "investigate_specific_blend"
        rec_label = f"Investigate {h4_dec['selected_id']} further (exploratory; not deployment approval)"
        rationale = (
            f"Locked primary blend {h4_dec['selected_id']} achieved {h4_gain_sec:+.2f}s late-window pair gain "
            f"(95% journey CI [{h4_ci_lo_sec:+.2f}s, {h4_ci_hi_sec:+.2f}s]), exceeding the 30s context benchmark."
        )
    elif h4_gain_sec > 0.0 and h4_ci_lo_sec > 0.0:
        # Positive & CI > 0, check if small relative to 30s provisional context benchmark and serving cost
        if h4_gain_sec < 5.0 and abs(h4_u30_pp) < 0.5:
            rec_code = "keep_h4"
            rec_label = "Keep H4_s1_k10 unchanged (weather blend gain is too small to justify live weather dependencies)"
            rationale = (
                f"Locked primary blend {h4_dec['selected_id']} gained only {h4_gain_sec:+.2f}s "
                f"(95% CI [{h4_ci_lo_sec:+.2f}s, {h4_ci_hi_sec:+.2f}s]) and shifted severe underprediction (>30 min) "
                f"by {h4_u30_pp:+.3f} pp on Jan 8-15—well below the 30s provisional context benchmark and too small "
                "to justify 3 extra live weather serving dependencies."
            )
        else:
            rec_code = "investigate_specific_blend"
            rec_label = f"Keep H4 for Dec 23 submission; optionally investigate {h4_dec['selected_id']} post-submission"
            rationale = (
                f"Locked primary blend {h4_dec['selected_id']} achieved {h4_gain_sec:+.2f}s late-window pair gain "
                f"(95% CI [{h4_ci_lo_sec:+.2f}s, {h4_ci_hi_sec:+.2f}s]) and {h4_u30_pp:+.3f} pp change in >30 min misses, "
                "below the 30s context benchmark."
            )
    elif h4_gain_sec <= 0.0 and h4_u30_pp <= -0.3:
        rec_code = "investigate_uncertainty_only"
        rec_label = "Keep H4_s1_k10 for point ETA; investigate weather for uncertainty / severe-tail risk only"
        rationale = (
            f"Locked primary blend {h4_dec['selected_id']} did not improve pair MAE ({h4_gain_sec:+.2f}s, "
            f"95% CI [{h4_ci_lo_sec:+.2f}s, {h4_ci_hi_sec:+.2f}s]) but reduced severe underprediction (>30 min) "
            f"by {abs(h4_u30_pp):.3f} pp; point ETA should stay on H4 while weather can be explored for tail/uncertainty."
        )
    else:
        rec_code = "keep_h4"
        rec_label = "Keep H4_s1_k10 unchanged (no justified point-ETA or severe-tail gain)"
        rationale = (
            f"Locked primary blend {h4_dec['selected_id']} gave {h4_gain_sec:+.2f}s late-window pair gain "
            f"(95% CI [{h4_ci_lo_sec:+.2f}s, {h4_ci_hi_sec:+.2f}s]) and {h4_u30_pp:+.3f} pp >30 min rate change, "
            "failing to justify adding weather serving dependencies."
        )

    partial = len(available_weather) < 2
    return {
        "recommendation_code": rec_code,
        "recommendation_label": rec_label,
        "rationale": rationale,
        "partial_verdict": partial,
        "primary_locked_id": h4_dec["selected_id"],
        "primary_locked_alpha": float(h4_dec["alpha"]),
        "primary_late_gain_sec": h4_gain_sec,
        "primary_late_ci_sec": [h4_ci_lo_sec, h4_ci_hi_sec],
        "primary_late_underpred_gt_30_diff_pp": h4_u30_pp,
        "primary_worst_ge10_regression": h4_worst_rec if h4_worst_is_ge10 else None,
        "primary_worst_all_regression": h4_worst_rec,
        "secondary_worst_all_regression": e1_worst_rec,
        "secondary_e1_included": e1_included,
        "secondary_locked_id": e1_dec["selected_id"] if e1_dec else None,
        "secondary_locked_alpha": float(e1_dec["alpha"]) if e1_dec else None,
        "secondary_weather_net_gain_vs_control_sec": e1_weather_net_sec if e1_dec else None,
        "secondary_weather_u30_diff_vs_control_pp": e1_weather_u30_pp if e1_dec else None,
        "secondary_survived_control": e1_survived_control if e1_dec else None,
        "provisional_benchmark_sec": PROVISIONAL_BENCHMARK_SEC,
        "extra_serving_dependencies_h4_blend": len(extra_deps_h5),
        "extra_serving_dependencies_list": extra_deps_h5,
        "extra_serving_dependencies_e1_blend_count": len(extra_deps_e1_blend),
    }


def render_report_md(
    *,
    run_id: str,
    input_audit: Mapping[str, Any],
    selection_payload: Mapping[str, Any],
    grid_df: pd.DataFrame,
    locked_df: pd.DataFrame,
    daily_summary: Mapping[str, Any],
    per_train_summary: Mapping[str, Any],
    slices_df: pd.DataFrame,
    intervals_df: pd.DataFrame,
    attribution_audit: Mapping[str, Any],
    decision: Mapping[str, Any],
) -> str:
    """Render concise, evidence-grounded report.md leading with locked results and decision."""
    lines: list[str] = []
    lines.append(f"# Weather Blend Comparison (`{EXPERIMENT_NAME}` — Run `{run_id}`)")
    lines.append("")
    lines.append("> **Exploratory stability check only.** January 2026 validation already informed upstream H4 configuration selection (33 configs) and later research. Results here are **not** an independent test, proof of causality, calibrated passenger risk, or deployment approval. `H4_s1_k10` remains the serving choice.")
    lines.append("")

    # Lead section
    lines.append("## Executive Decision & Headline Results (Jan 8–15, 2026 IST)")
    lines.append("")
    lines.append(f"- **Recommendation:** **{decision['recommendation_label']}**")
    lines.append(f"- **Rationale:** {decision['rationale']}")
    lines.append(
        f"- **Primary family (H4):** Locked `{decision['primary_locked_id']}` (alpha = `{decision['primary_locked_alpha']:.2f}`) -> "
        f"late-window pair gain **{decision['primary_late_gain_sec']:+.2f} s** "
        f"(95% whole-journey CI `[{decision['primary_late_ci_sec'][0]:+.2f} s, {decision['primary_late_ci_sec'][1]:+.2f} s]`), "
        f"severe underprediction (`r > 30 min`) change **{decision['primary_late_underpred_gt_30_diff_pp']:+.3f} pp**."
    )
    if decision.get("primary_worst_ge10_regression"):
        w = decision["primary_worst_ge10_regression"]
        lines.append(
            f"- **Worst primary regression (>=10 journeys):** train `{w['train_no']}` "
            f"({w['journey_count']} journeys, {w['pair_count']} pairs): `{w['gain_sec']:+.2f} s` "
            f"({w['ref_pair_mae']:.3f} -> {w['cand_pair_mae']:.3f} min)."
        )
    elif decision.get("primary_worst_all_regression"):
        w = decision["primary_worst_all_regression"]
        lines.append(
            f"- **Worst primary regression (all trains; 0 trains have >=10 journeys in the 8-day late window):** "
            f"train `{w['train_no']}` ({w['journey_count']} journeys, {w['pair_count']} pairs): `{w['gain_sec']:+.2f} s` "
            f"({w['ref_pair_mae']:.3f} -> {w['cand_pair_mae']:.3f} min)."
        )
    if decision.get("secondary_worst_all_regression"):
        w2 = decision["secondary_worst_all_regression"]
        lines.append(
            f"- **Worst secondary (E1) regression (all trains):** train `{w2['train_no']}` "
            f"({w2['journey_count']} journeys, {w2['pair_count']} pairs): `{w2['gain_sec']:+.2f} s` "
            f"({w2['ref_pair_mae']:.3f} -> {w2['cand_pair_mae']:.3f} min)."
        )
    if decision["secondary_e1_included"]:
        ctrl = attribution_audit["e1_control_check_late"]
        lines.append(
            f"- **Secondary family (E1) & Control C attribution:** Locked `{decision['secondary_locked_id']}` "
            f"(alpha = `{decision['secondary_locked_alpha']:.2f}`) -> total late gain vs E1 = "
            f"**{ctrl['total_gain_p_vs_e1_sec']:+.2f} s**, split into non-weather H4/G1 reweighting (`C vs E1`) = "
            f"**{ctrl['non_weather_reweight_gain_c_vs_e1_sec']:+.2f} s** and net weather effect (`P vs C`) = "
            f"**{ctrl['weather_net_gain_p_vs_c_sec']:+.2f} s** "
            f"(`r > 30` diff vs C = `{ctrl['underpred_gt_30_diff_p_vs_c_pp']:+.3f} pp`). "
            f"Survived control: **{decision['secondary_survived_control']}**."
        )
    else:
        lines.append(f"- **Secondary family (E1):** Omitted ({input_audit['e1'].get('reason', 'unavailable')}).")
    lines.append(
        f"- **Context benchmark:** Earlier provisional 30.0 s overall improvement benchmark (context only, not deployment approval). "
        f"Adding H5 to H4 would introduce **{decision['extra_serving_dependencies_h4_blend']}** extra serving dependencies "
        f"({'; '.join(decision['extra_serving_dependencies_list'])})."
    )
    lines.append("")

    # Section 1: Reference reproduction & masks
    lines.append("## 1. Frozen Input Integrity, Reference Reproduction & Mask Scale")
    lines.append("")
    pop = input_audit["population"]
    lines.append(
        f"- Population verified: **{pop['pairs']:,} pairs**, **{pop['journeys']:,} journeys**, "
        f"**{pop['trains']:,} trains**, **{pop['date_count']} IST dates** "
        f"({pop['distinct_dates_ist'][0]} to {pop['distinct_dates_ist'][-1]}), 39 partitions across all four sources."
    )
    lines.append(f"- H4 manifest SHA-256 verified: `{input_audit['h4']['manifest_sha256']}` (`contract 3B-v1`).")
    lines.append(f"- Stage 3C `data_id` verified: `{input_audit['lineage']['data_id']}`.")
    lines.append(
        f"- Negative delays preserved: actual `< 0` = {pop['negative_delay_counts']['actual_lt_0']:,}, "
        f"current_delay `< 0` = {pop['negative_delay_counts']['current_delay_lt_0']:,}, "
        f"H4 `< 0` = {pop['negative_delay_counts']['h4_lt_0']:,}."
    )
    lines.append("")
    lines.append("| Model / Reference | Measured Full Pair MAE (min) | Expected / Prior Reference | Abs Diff (min) |")
    lines.append("|---|---:|---:|---:|")
    bm = input_audit["benchmarks"]
    for label, key in (("M0", "M0_pair_mae"), ("H4 (pair)", "H4_pair_mae"), ("H4 (journey)", "H4_journey_mae")):
        exp_v = bm[key]["expected"]
        diff_v = bm[key]["abs_diff"]
        exp_s = f"{exp_v:.8f}" if exp_v is not None else "n/a"
        diff_s = f"{diff_v:.2e}" if diff_v is not None else "n/a"
        lines.append(f"| {label} | {bm[key]['measured']:.8f} | {exp_s} | {diff_s} |")
    for v in input_audit["available_weather_variants"]:
        b = bm[f"{v}_pair_mae"]
        ref_u = b["unrounded_local_eval_ref"]
        diff_u = b["abs_diff_vs_local_eval"]
        ref_s = f"{b['reported_3dp']:.3f} (3dp) / {ref_u:.8f} (local eval)" if ref_u is not None else f"{b['reported_3dp']:.3f} (3dp)"
        diff_s = f"{diff_u:.2e}" if diff_u is not None else "n/a"
        lines.append(f"| {v} | {b['measured']:.8f} | {ref_s} | {diff_s} |")
    if input_audit["e1"].get("included"):
        e1a = input_audit["e1"]
        exp_e1 = e1a.get("expected_e1_pair_mae")
        diff_e1 = abs(e1a["e1_pair_mae"] - exp_e1) if exp_e1 is not None else None
        lines.append(
            f"| E1 = (H4+G1)/2 | {e1a['e1_pair_mae']:.8f} | "
            f"{f'{exp_e1:.8f}' if exp_e1 is not None else 'n/a'} | "
            f"{f'{diff_e1:.2e}' if diff_e1 is not None else 'n/a'} |"
        )
    lines.append("")

    lines.append("### Weather Eligibility Masks & Adjustment Scale (Full Validation)")
    lines.append("")
    lines.append("| Variant | Mask Range | Zero-Mask Rows | Zero-Mask Max Diff vs H4 | Eligible (`mask>0`) | Changed (`|W-H4|>1e-8`) | Median `|W-H4|` All / Active / Changed (min) | P90 `|W-H4|` All / Active / Changed (min) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for v, ma in input_audit["mask_and_adjustment_audit"].items():
        lines.append(
            f"| {v} | {ma['mask_min']}–{ma['mask_max']} | {ma['zero_mask_pairs']:,} | "
            f"{ma['zero_mask_max_abs_diff_vs_h4']:.2e} | "
            f"{ma['eligible_active_pairs']:,} ({100*ma['eligible_active_fraction']:.2f}%) | "
            f"{ma['changed_pairs']:,} ({100*ma['changed_fraction']:.2f}%) | "
            f"{ma['median_abs_adj_all_min']:.3f} / {ma['median_abs_adj_active_min']:.3f} / {ma['median_abs_adj_changed_min']:.3f} | "
            f"{ma['p90_abs_adj_all_min']:.3f} / {ma['p90_abs_adj_active_min']:.3f} / {ma['p90_abs_adj_changed_min']:.3f} |"
        )
    lines.append("")

    # Section 2: Chronological Split
    lines.append("## 2. Chronological Split (Whole Physical Journeys, Asia/Kolkata)")
    lines.append("")
    cs = input_audit["chronological_split"]
    lines.append(f"- **Early selection window `[Jan 1, Jan 8)`:** {cs['early_journeys']:,} journeys, {cs['early_pairs']:,} pairs.")
    lines.append(f"- **Late evaluation window `[Jan 8, Jan 16)`:** {cs['late_journeys']:,} journeys, {cs['late_pairs']:,} pairs.")
    lines.append(
        f"- **Excluded from split (retained in full 15-day benchmark):** {cs['excluded_journeys']:,} journeys, "
        f"{cs['excluded_pairs']:,} pairs — "
        f"{cs['exclusion_reasons']['predictions_cross_jan8']['journeys']:,} journeys ({cs['exclusion_reasons']['predictions_cross_jan8']['pairs']:,} pairs) "
        f"with predictions crossing Jan 8 midnight IST, and "
        f"{cs['exclusion_reasons']['late_label_after_jan8']['journeys']:,} journeys ({cs['exclusion_reasons']['late_label_after_jan8']['pairs']:,} pairs) "
        f"with early predictions but destination label reported at/after Jan 8 00:00 IST."
    )
    lines.append(
        f"- **Leakage / chronology proofs:** `shared_sample_ids = {cs['shared_sample_ids_early_vs_late']}`, "
        f"`shared_journey_ids = {cs['shared_journey_ids_early_vs_late']}`, "
        f"`chronology_violations (reported < predicted) = {cs['chronology_violations']}`."
    )
    lines.append("")

    # Section 3: Locked Selection & Late-Window Comparisons
    lines.append("## 3. Locked Early Selections & Late-Window Performance (Jan 8–15)")
    lines.append("")
    lines.append(f"- Selection locked to `selection.json` (`config_hash = {selection_payload['config_hash'][:16]}...`) strictly before computing late or full-window metrics.")
    lines.append("")
    lines.append("| Window | Family | Comparison | Candidate | Reference | Pair MAE (min) | Gain vs Ref (min / s / %) | Journey MAE | Train MAE | RMSE | Bias | P90 / P99 AE | `r>30` Rate (Count, Diff pp) |")
    lines.append("|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for _, r in locked_df[locked_df["window"] == "late_jan8_15"].iterrows():
        pct = f"{r['gain_vs_ref_pct']:+.3f}%" if pd.notna(r["gain_vs_ref_pct"]) else "n/a"
        lines.append(
            f"| {r['window']} | {r['family']} | {r['comparison_type']} | `{r['candidate_id']}` | `{r['reference_id']}` | "
            f"{r['pair_mae']:.6f} | {r['gain_vs_ref_min']:+.6f} / {r['gain_vs_ref_sec']:+.2f}s / {pct} | "
            f"{r['journey_mae']:.6f} | {r['train_mae']:.6f} | {r['rmse']:.4f} | {r['bias']:+.4f} | "
            f"{r['p90_ae']:.2f} / {r['p99_ae']:.2f} | "
            f"{100*r['underpred_gt_30_rate']:.3f}% ({int(r['underpred_gt_30_count']):,}, {r['underpred_gt_30_diff_vs_ref_pp']:+.3f} pp) |"
        )
    lines.append("")

    # Post-hoc best vs locked transparency note
    lines.append("### Locked Choice vs Post-Hoc Window Best (Transparency Check)")
    lines.append("")
    lines.append("| Window | Reference | Locked Choice | Locked Pair MAE | Post-Hoc Best | Post-Hoc Pair MAE |")
    lines.append("|---|---|---|---:|---|---:|")
    for (win, ref), grp in grid_df.groupby(["window", "reference"], sort=False):
        lk = grp[grp["is_locked_choice"]].iloc[0]
        ph = grp[grp["is_window_post_hoc_best"]].iloc[0]
        lines.append(
            f"| {win} | {ref} | `{lk['candidate_id']}` | {lk['pair_mae']:.6f} | `{ph['candidate_id']}` | {ph['pair_mae']:.6f} |"
        )
    lines.append("")

    # Section 4: Bootstrap CIs, Daily Sensitivity & Per-Train Regressions
    lines.append("## 4. Uncertainty (Whole-Journey Bootstrap), Daily Sensitivity & Per-Train Audit (Jan 8–15)")
    lines.append("")
    lines.append("| Comparison | Candidate | Reference | Pair Gain (s) | 95% Pair CI (s) | Journey Gain (s) | 95% Journey CI (s) |")
    lines.append("|---|---|---|---:|---:|---:|---:|")
    for _, r in intervals_df.iterrows():
        lines.append(
            f"| {r['comparison']} | `{r['candidate_id']}` | `{r['reference_id']}` | "
            f"{r['pair_gain_sec']:+.2f} | [{r['pair_ci_low_sec']:+.2f}, {r['pair_ci_high_sec']:+.2f}] | "
            f"{r['journey_gain_sec']:+.2f} | [{r['journey_ci_low_sec']:+.2f}, {r['journey_ci_high_sec']:+.2f}] |"
        )
    lines.append("")
    lines.append("*Note: 1,000 whole-journey bootstrap draws with replacement (seed 42, common draws across comparisons). Because validation spans only 15 calendar dates (8 late dates) with shared regional fog/disruption shocks across trains running on the same day, journey-level resampling does not capture cross-journey same-day weather correlation and does not make an exploratory January check an independent test.*")
    lines.append("")

    lines.append("### Daily Sensitivity & Leave-One-Date-Out Range (Jan 8–15)")
    lines.append("")
    for ck, ds in daily_summary.items():
        lines.append(
            f"- **{ck}** (`{ds['candidate_id']}` vs `{ds['reference_id']}`): "
            f"{ds['dates_improved']} improved / {ds['dates_tied']} tied / {ds['dates_worse']} worse across {ds['dates']} IST dates; "
            f"LODO overall pair gain range: `[{ds['lodo_min_gain_sec']:+.2f} s, {ds['lodo_max_gain_sec']:+.2f} s]`."
        )
    lines.append("")

    lines.append("### Per-Train Counts, Worst Regressions & Focus Trains (`12003`, `12004`) on Jan 8–15")
    lines.append("")
    for fam, ts in per_train_summary.items():
        lines.append(
            f"- **{fam}** (`{ts['candidate_id']}`): all {ts['total_trains']:,} trains -> "
            f"**{ts['improved']:,} improved**, **{ts['tied']:,} tied**, **{ts['worse']:,} worse**; "
            f">=10 journeys ({ts['ge_10_journeys_total']:,} trains) -> "
            f"**{ts['ge_10_journeys_improved']:,} improved**, **{ts['ge_10_journeys_tied']:,} tied**, **{ts['ge_10_journeys_worse']:,} worse**."
        )
        for tid in ("12003", "12004"):
            ft = ts["focus_trains"][tid]
            if ft.get("present"):
                lines.append(
                    f"  - Train `{tid}`: {ft['journey_count']} journeys, {ft['pair_count']} pairs, "
                    f"MAE {ft['ref_pair_mae']:.3f} -> {ft['cand_pair_mae']:.3f} min (`{ft['gain_sec']:+.2f} s`, "
                    f"`r>30` {ft['underpred_gt_30_diff_pp']:+.3f} pp, {ft['status']})."
                )
            else:
                lines.append(f"  - Train `{tid}`: not present in late window.")
        worst = ts["worst_5_all_trains"]
        if worst:
            w_str = "; ".join(
                f"`{w['train_no']}` ({w['journey_count']}j/{w['pair_count']}p: {w['gain_sec']:+.2f}s)"
                for w in worst
            )
            lines.append(f"  - Worst 5 trains (all): {w_str}.")
    lines.append("")

    # Section 5: Key Slices Summary
    lines.append("## 5. Subgroup Slices Summary (Late Window, Disjoint Partitions Reconciled)")
    lines.append("")
    lines.append("All disjoint subgroup partitions reconcile to total late pairs and total absolute error difference within floating-point precision (`<1e-7`). See `slices.csv` for full breakdown including fog buckets, route weather coverage, scheduled duration >=240 min, current delay >=120 min, and eligible vs changed rows.")
    lines.append("")
    for fam in selection_payload["decisions"].keys():
        fam_slices = slices_df[slices_df["family"] == fam]
        lines.append(f"### Family `{fam}` (`{selection_payload['decisions'][fam]['selected_id']}` vs `{fam}`)")
        lines.append("")
        lines.append(f"| Dimension | Subgroup | Pairs | Share | Gain vs {fam} (s) | Contribution (s) | `r>30` Diff (pp) |")
        lines.append("|---|---|---:|---:|---:|---:|---:|")
        for _, r in fam_slices.iterrows():
            lines.append(
                f"| {r['dimension']} | {r['subgroup']} | {int(r['pair_count']):,} | "
                f"{100*r['pair_share']:.2f}% | {r['gain_sec']:+.2f} | {r['contribution_sec']:+.2f} | "
                f"{r['underpred_gt_30_diff_pp']:+.3f} |"
            )
        lines.append("")
    return "\n".join(lines)


def reload_and_verify_saved_csvs(
    *,
    staging_dir: Path,
    expected_late_pairs: int,
    expected_full_pairs: int,
    expected_early_pairs: int,
    families: Sequence[str],
) -> dict[str, Any]:
    """Re-read every saved CSV from staging_dir and verify non-empty schemas and additive totals."""
    staging_dir = Path(staging_dir)
    csv_names = [
        "grid.csv",
        "locked_comparisons.csv",
        "daily_sensitivity.csv",
        "slices.csv",
        "per_train.csv",
        "intervals.csv",
    ]
    loaded: dict[str, pd.DataFrame] = {}
    row_counts: dict[str, int] = {}
    for name in csv_names:
        p = staging_dir / name
        if not p.is_file():
            raise GateError(f"Missing expected output CSV: {p}")
        df = pd.read_csv(p)
        if len(df) == 0:
            raise GateError(f"Saved CSV is empty: {p}")
        loaded[name] = df
        row_counts[name] = int(len(df))

    locked_df = loaded["locked_comparisons.csv"]
    daily_df = loaded["daily_sensitivity.csv"]
    slices_df = loaded["slices.csv"]
    per_train_df = loaded["per_train.csv"]

    # Check daily totals and per-train totals against locked_comparisons late rows
    max_recon_err = 0.0
    for fam in families:
        lk_row = locked_df[
            (locked_df["window"] == "late_jan8_15")
            & (locked_df["family"] == fam)
            & (locked_df["comparison_type"] == "locked_vs_own_reference")
        ]
        if len(lk_row) != 1:
            raise GateError(f"Reload check: expected 1 late locked row for {fam}")
        lk = lk_row.iloc[0]
        if int(lk["pair_count"]) != expected_late_pairs:
            raise GateError(f"Reload check: late pair count mismatch for {fam}")
        expected_gain_min = float(lk["gain_vs_ref_min"])

        # Daily reconciliation
        d_sub = daily_df[daily_df["comparison"] == fam]
        if int(d_sub["pair_count"].sum()) != expected_late_pairs:
            raise GateError(f"Reload check: daily pair sum mismatch for {fam}")
        d_gain_min = float(d_sub["sum_ae_diff"].sum() / expected_late_pairs)
        err_d = abs(d_gain_min - expected_gain_min)
        max_recon_err = max(max_recon_err, err_d)
        if err_d > RECONCILIATION_TOL:
            raise GateError(f"Reload check: daily gain mismatch for {fam}: {err_d:.3e}")

        # Per-train reconciliation
        t_sub = per_train_df[per_train_df["family"] == fam]
        if int(t_sub["pair_count"].sum()) != expected_late_pairs:
            raise GateError(f"Reload check: per_train pair sum mismatch for {fam}")
        t_gain_min = float(t_sub["sum_ae_diff"].sum() / expected_late_pairs)
        err_t = abs(t_gain_min - expected_gain_min)
        max_recon_err = max(max_recon_err, err_t)
        if err_t > RECONCILIATION_TOL:
            raise GateError(f"Reload check: per_train gain mismatch for {fam}: {err_t:.3e}")

        # Slices reconciliation per dimension
        s_fam = slices_df[slices_df["family"] == fam]
        for dim, grp in s_fam.groupby("dimension"):
            if int(grp["pair_count"].sum()) != expected_late_pairs:
                raise GateError(f"Reload check: slice pair sum mismatch for {fam}/{dim}")
            s_gain_min = float(grp["sum_ae_diff"].sum() / expected_late_pairs)
            err_s = abs(s_gain_min - expected_gain_min)
            max_recon_err = max(max_recon_err, err_s)
            if err_s > RECONCILIATION_TOL:
                raise GateError(f"Reload check: slice gain mismatch for {fam}/{dim}: {err_s:.3e}")

    # Verify grid window pair counts
    grid_df = loaded["grid.csv"]
    for win, exp_n in (
        ("early_jan1_7", expected_early_pairs),
        ("late_jan8_15", expected_late_pairs),
        ("full_jan1_15", expected_full_pairs),
    ):
        g_win = grid_df[grid_df["window"] == win]
        if not (g_win["pair_count"] == exp_n).all():
            raise GateError(f"Reload check: grid pair_count mismatch in {win}")

    return {
        "csv_row_counts": row_counts,
        "max_reconciliation_abs_err_min": max_recon_err,
        "loaded_locked_df": locked_df,
        "passed": True,
    }


def build_manifest_entries(output_dir: Path) -> list[dict[str, Any]]:
    """Build relative-path file entries excluding manifest.json itself and any .zip archives."""
    output_dir = Path(output_dir).resolve()
    entries: list[dict[str, Any]] = []
    for p in sorted(output_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(output_dir).as_posix()
        if rel == "manifest.json" or rel.endswith(".zip"):
            continue
        row_count: int | None = None
        if p.suffix.lower() == ".csv":
            row_count = int(len(pd.read_csv(p)))
        entries.append(
            {
                "path": rel,
                "bytes": int(p.stat().st_size),
                "sha256": sha256_file(p),
                "rows": row_count,
            }
        )
    return entries


def build_review_zip(
    *,
    experiment_dir: Path,
    run_output_dir: Path,
    zip_path: Path,
) -> dict[str, Any]:
    """Create compact review ZIP with source, tests, README, aggregate reports, and manifest only.

    Excludes row-level data, predictions, binaries, credentials, caches, and prior runs.
    """
    experiment_dir = Path(experiment_dir).resolve()
    run_output_dir = Path(run_output_dir).resolve()
    zip_path = Path(zip_path).resolve()

    source_files = [
        experiment_dir / "README.md",
        experiment_dir / ".gitignore",
        experiment_dir / "run.py",
        experiment_dir / "gates.py",
        experiment_dir / "scoring.py",
        experiment_dir / "reporting.py",
    ]
    tests_dir = experiment_dir / "tests"
    if tests_dir.is_dir():
        for tf in sorted(tests_dir.glob("*.py")):
            source_files.append(tf)

    report_files = [
        run_output_dir / name
        for name in (
            "grid.csv",
            "selection.json",
            "locked_comparisons.csv",
            "daily_sensitivity.csv",
            "slices.csv",
            "per_train.csv",
            "intervals.csv",
            "report.md",
            "input_audit.json",
            "summary.json",
            "manifest.json",
        )
    ]

    forbidden_exts = {".parquet", ".pkl", ".bin", ".exe", ".dll", ".pyc", ".env", ".zip"}
    included: list[str] = []
    tmp_zip = zip_path.with_suffix(".zip.tmp")
    if tmp_zip.exists():
        tmp_zip.unlink()

    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for src in source_files:
            if not src.is_file():
                continue
            if src.suffix.lower() in forbidden_exts:
                raise GateError(f"Refusing to package forbidden file into review ZIP: {src}")
            arcname = f"{EXPERIMENT_NAME}/{src.relative_to(experiment_dir).as_posix()}"
            zf.write(src, arcname=arcname)
            included.append(arcname)

        run_id = run_output_dir.name
        for rf in report_files:
            if not rf.is_file():
                raise GateError(f"Missing required report file for review ZIP: {rf}")
            if rf.suffix.lower() in forbidden_exts:
                raise GateError(f"Refusing to package forbidden report file: {rf}")
            arcname = f"{EXPERIMENT_NAME}/local/{run_id}/{rf.name}"
            zf.write(rf, arcname=arcname)
            included.append(arcname)

    tmp_zip.replace(zip_path)

    # Verify archive integrity and contents
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise GateError(f"Corrupt entry in review ZIP: {bad}")
        names = zf.namelist()
        for n in names:
            low = n.lower()
            if any(low.endswith(ext) for ext in forbidden_exts) or "__pycache__" in low:
                raise GateError(f"Forbidden entry detected in review ZIP: {n}")

    return {
        "zip_path": str(zip_path),
        "bytes": int(zip_path.stat().st_size),
        "sha256": sha256_file(zip_path),
        "entries": sorted(included),
        "entry_count": len(included),
    }
