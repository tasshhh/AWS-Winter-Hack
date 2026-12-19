"""Reload reconciliation, decision synthesis, report.md rendering, and compact review ZIP."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any
import zipfile

import numpy as np
import pandas as pd

from models.weather.h5.evaluation.contract import (
    ContractError,
    EARLIER_TUNED_E1_BACKGROUND_MAE,
    PROVISIONAL_GAIN_BENCHMARK_MIN,
    PROVISIONAL_GAIN_BENCHMARK_SEC,
    RECONCILIATION_TOL,
    sha256_file,
)


def reload_and_reconcile(
    *,
    stage_dir: Path,
    has_e1: bool,
    tol: float = RECONCILIATION_TOL,
) -> dict[str, Any]:
    """Independently reload written CSVs from disk and reconcile weighted sums."""
    lb = pd.read_csv(stage_dir / "leaderboard.csv")
    pt = pd.read_csv(stage_dir / "per_train.csv", dtype={"train_no": str})
    sg = pd.read_csv(stage_dir / "subgroup_metrics.csv")
    ds = pd.read_csv(stage_dir / "daily_sensitivity.csv")

    lb_map = {str(r["model"]): r for _, r in lb.iterrows()}
    total_pairs = int(lb_map["H4"]["pair_count"])
    total_trains = int(lb_map["H4"]["train_count"])

    checks: dict[str, Any] = {}

    # 1. Reconcile per_train.csv weighted sums against leaderboard.csv
    pt_pairs = int(pt["pairs"].sum())
    pt_trains = int(len(pt))
    if pt_pairs != total_pairs or pt_trains != total_trains:
        raise ContractError(
            f"per_train.csv count mismatch: pairs={pt_pairs} (expected {total_pairs}), "
            f"trains={pt_trains} (expected {total_trains})"
        )
    train_diffs: dict[str, float] = {}
    for model_name, col in (("M0", "m0_mae"), ("H4", "h4_mae"), ("H5-A", "h5_a_mae"), ("H5-B", "h5_b_mae")):
        rebuilt = float(np.sum(pt["pairs"].to_numpy(dtype=float) * pt[col].to_numpy(dtype=float)) / pt_pairs)
        diff = abs(rebuilt - float(lb_map[model_name]["pair_mae"]))
        train_diffs[model_name] = diff
        if diff > tol:
            raise ContractError(
                f"per_train reconciliation failed for {model_name}: diff={diff:.3e} > {tol}"
            )
    if has_e1 and "E1" in lb_map and "e1_mae" in pt.columns:
        rebuilt = float(np.sum(pt["pairs"].to_numpy(dtype=float) * pt["e1_mae"].to_numpy(dtype=float)) / pt_pairs)
        diff = abs(rebuilt - float(lb_map["E1"]["pair_mae"]))
        train_diffs["E1"] = diff
        if diff > tol:
            raise ContractError(f"per_train reconciliation failed for E1: diff={diff:.3e} > {tol}")
    checks["per_train_max_abs_diff"] = max(train_diffs.values())
    checks["per_train_diffs"] = train_diffs

    # 2. Reconcile every disjoint partition in subgroup_metrics.csv
    disjoint_df = sg.loc[sg["is_disjoint_partition"] == True]  # noqa: E712
    overall_gain_a = float(lb_map["H5-A"]["gain_vs_h4_min"])
    overall_gain_b = float(lb_map["H5-B"]["gain_vs_h4_min"])
    partition_checks: dict[str, dict[str, Any]] = {}
    max_part_diff = 0.0

    for dim_name, gdf in disjoint_df.groupby("dimension", sort=True):
        g_pairs = int(gdf["pairs"].sum())
        if g_pairs != total_pairs:
            raise ContractError(
                f"Disjoint subgroup partition {dim_name!r} pair sum {g_pairs} != {total_pairs}"
            )
        w_m0 = float(np.sum(gdf["pairs"] * gdf["m0_pair_mae"]) / g_pairs)
        w_h4 = float(np.sum(gdf["pairs"] * gdf["h4_pair_mae"]) / g_pairs)
        w_a = float(np.sum(gdf["pairs"] * gdf["h5_a_pair_mae"]) / g_pairs)
        w_b = float(np.sum(gdf["pairs"] * gdf["h5_b_pair_mae"]) / g_pairs)
        c_a = float(gdf["contribution_h5_a_min"].sum())
        c_b = float(gdf["contribution_h5_b_min"].sum())

        d_m0 = abs(w_m0 - float(lb_map["M0"]["pair_mae"]))
        d_h4 = abs(w_h4 - float(lb_map["H4"]["pair_mae"]))
        d_a = abs(w_a - float(lb_map["H5-A"]["pair_mae"]))
        d_b = abs(w_b - float(lb_map["H5-B"]["pair_mae"]))
        d_ca = abs(c_a - overall_gain_a)
        d_cb = abs(c_b - overall_gain_b)
        d_max = max(d_m0, d_h4, d_a, d_b, d_ca, d_cb)
        max_part_diff = max(max_part_diff, d_max)
        if d_max > tol:
            raise ContractError(
                f"Disjoint subgroup reconciliation failed for {dim_name!r}: max_diff={d_max:.3e} > {tol}"
            )
        partition_checks[str(dim_name)] = {
            "groups": int(len(gdf)),
            "pairs": g_pairs,
            "max_abs_diff": d_max,
        }

    checks["disjoint_partitions_checked"] = len(partition_checks)
    checks["disjoint_partitions_max_abs_diff"] = max_part_diff

    # 3. Reconcile daily_sensitivity.csv weighted sums
    ds_pairs = int(ds["pairs"].sum())
    if ds_pairs != total_pairs:
        raise ContractError(f"daily_sensitivity.csv pair sum {ds_pairs} != {total_pairs}")
    daily_diffs: dict[str, float] = {}
    for model_name, col in (("M0", "m0_mae"), ("H4", "h4_mae"), ("H5-A", "h5_a_mae"), ("H5-B", "h5_b_mae")):
        rebuilt = float(np.sum(ds["pairs"].to_numpy(dtype=float) * ds[col].to_numpy(dtype=float)) / ds_pairs)
        diff = abs(rebuilt - float(lb_map[model_name]["pair_mae"]))
        daily_diffs[model_name] = diff
        if diff > tol:
            raise ContractError(
                f"daily_sensitivity reconciliation failed for {model_name}: diff={diff:.3e} > {tol}"
            )
    checks["daily_max_abs_diff"] = max(daily_diffs.values())
    checks["all_reconciliations_passed"] = True
    return checks


def synthesize_recommendation(
    *,
    leaderboard: pd.DataFrame,
    intervals: pd.DataFrame,
    subgroups: pd.DataFrame,
    regression_summary: Mapping[str, Any],
    daily_summary: Mapping[str, Any],
    activation_summary: Mapping[str, Any],
    benchmark_checks_passed: bool,
) -> dict[str, Any]:
    """Generate an evidence-based operational recommendation without promoting H5."""
    lb = {str(r["model"]): r for _, r in leaderboard.iterrows()}

    def _iv_row(cand: str, ref: str, scope: str = "entire_population") -> dict[str, Any] | None:
        m = intervals.loc[
            (intervals["scope"] == scope)
            & (intervals["candidate"] == cand)
            & (intervals["reference"] == ref)
        ]
        if len(m) == 0:
            return None
        return m.iloc[0].to_dict()

    iv_a = _iv_row("H5-A", "H4")
    iv_b = _iv_row("H5-B", "H4")
    iv_ab_full = _iv_row("H5-A", "H5-B", "entire_population")
    iv_ab_common = _iv_row("H5-A", "H5-B", "common_weather_coverage")

    gain_a_sec = float(lb["H5-A"]["gain_vs_h4_sec"])
    gain_b_sec = float(lb["H5-B"]["gain_vs_h4_sec"])
    best_cand = "H5-A" if gain_a_sec >= gain_b_sec else "H5-B"
    best_gain_sec = max(gain_a_sec, gain_b_sec)
    best_iv = iv_a if best_cand == "H5-A" else iv_b

    meets_30s_point = best_gain_sec >= PROVISIONAL_GAIN_BENCHMARK_SEC
    meets_30s_ci_low = bool(best_iv is not None and float(best_iv["pair_ci_low_sec"]) >= PROVISIONAL_GAIN_BENCHMARK_SEC)
    beats_zero_ci_a = bool(iv_a is not None and float(iv_a["pair_ci_low_sec"]) > 0.0)
    beats_zero_ci_b = bool(iv_b is not None and float(iv_b["pair_ci_low_sec"]) > 0.0)

    # Check tail & subgroup evidence
    p95_a_delta = float(lb["H4"]["p95_ae"]) - float(lb["H5-A"]["p95_ae"])
    p95_b_delta = float(lb["H4"]["p95_ae"]) - float(lb["H5-B"]["p95_ae"])
    u30_a_delta = float(lb["H4"]["underpred_gt_30_min"]) - float(lb["H5-A"]["underpred_gt_30_min"])
    u30_b_delta = float(lb["H4"]["underpred_gt_30_min"]) - float(lb["H5-B"]["underpred_gt_30_min"])

    # Check fog & long-duration slices
    fog_a1 = subgroups.loc[
        (subgroups["dimension"] == "fog_a_state") & (subgroups["subgroup"] == "1:potential_fog_flag")
    ]
    fog_b2 = subgroups.loc[
        (subgroups["dimension"] == "fog_b_state") & (subgroups["subgroup"] == "2:heavy_route_fog_[0.5,1]")
    ]
    dur240 = subgroups.loc[
        (subgroups["dimension"] == "scheduled_duration_ge_240") & (subgroups["subgroup"] == ">=240_min")
    ]

    reg_a_ge10 = regression_summary.get("H5-A_vs_H4", {}).get("ge_10_journeys", {})
    reg_b_ge10 = regression_summary.get("H5-B_vs_H4", {}).get("ge_10_journeys", {})

    if not benchmark_checks_passed:
        verdict = "WITHHELD_BENCHMARK_CHECK_FAILED"
        rationale = "Required frozen H4/M0 benchmark parity checks failed; ranking and operational recommendation are withheld."
    elif meets_30s_ci_low:
        verdict = f"KEEP_H4_DEPLOYED_EXPLORATORY_PROMISING_{best_cand}"
        rationale = (
            f"{best_cand} exceeds the provisional 30-second overall pair MAE gain benchmark "
            f"({best_gain_sec:+.2f}s, 95% CI [{best_iv['pair_ci_low_sec']:+.2f}s, {best_iv['pair_ci_high_sec']:+.2f}s]). "
            "Keep H4 deployed by default because validation was reused after H4 selection and weather adds an operational forecast dependency; "
            "any promotion decision requires prospective / test confirmation outside this stage."
        )
    elif meets_30s_point:
        verdict = f"KEEP_H4_DEPLOYED_BORDERLINE_{best_cand}"
        rationale = (
            f"{best_cand} meets the provisional 30-second point-estimate gain ({best_gain_sec:+.2f}s) "
            f"but the 95% journey-clustered CI spans [{best_iv['pair_ci_low_sec']:+.2f}s, {best_iv['pair_ci_high_sec']:+.2f}s]. "
            "Keep H4 deployed by default; the weather forecast dependency is not yet unambiguously justified."
        )
    else:
        verdict = "KEEP_H4_DEPLOYED_DO_NOT_ADOPT_WEATHER_DEPENDENCY"
        rationale = (
            f"Neither H5-A ({gain_a_sec:+.2f}s) nor H5-B ({gain_b_sec:+.2f}s) clears the provisional "
            f"30-second ({PROVISIONAL_GAIN_BENCHMARK_MIN:.2f} min) overall pair MAE gain benchmark vs frozen H4. "
            "Keep H4 deployed by default; the added external forecast pipeline, failure modes, and coverage gaps are not justified by overall validation gains."
        )

    return {
        "verdict": verdict,
        "default_production_model": "H4_s1_k10",
        "best_h5_candidate": best_cand,
        "provisional_benchmark_sec": PROVISIONAL_GAIN_BENCHMARK_SEC,
        "h5_a_gain_vs_h4_sec": gain_a_sec,
        "h5_b_gain_vs_h4_sec": gain_b_sec,
        "h5_a_ci_excludes_zero_positive": beats_zero_ci_a,
        "h5_b_ci_excludes_zero_positive": beats_zero_ci_b,
        "meets_30s_point_benchmark": meets_30s_point,
        "meets_30s_ci_lower_benchmark": meets_30s_ci_low,
        "p95_ae_gain_h5_a_min": p95_a_delta,
        "p95_ae_gain_h5_b_min": p95_b_delta,
        "underpred_gt_30_reduction_h5_a": u30_a_delta,
        "underpred_gt_30_reduction_h5_b": u30_b_delta,
        "fog_a_pos_gain_h5_a_sec": float(fog_a1.iloc[0]["gain_h5_a_vs_h4_sec"]) if len(fog_a1) > 0 and pd.notna(fog_a1.iloc[0]["gain_h5_a_vs_h4_sec"]) else None,
        "fog_b_heavy_gain_h5_b_sec": float(fog_b2.iloc[0]["gain_h5_b_vs_h4_sec"]) if len(fog_b2) > 0 and pd.notna(fog_b2.iloc[0]["gain_h5_b_vs_h4_sec"]) else None,
        "duration_ge_240_gain_h5_a_sec": float(dur240.iloc[0]["gain_h5_a_vs_h4_sec"]) if len(dur240) > 0 and pd.notna(dur240.iloc[0]["gain_h5_a_vs_h4_sec"]) else None,
        "duration_ge_240_gain_h5_b_sec": float(dur240.iloc[0]["gain_h5_b_vs_h4_sec"]) if len(dur240) > 0 and pd.notna(dur240.iloc[0]["gain_h5_b_vs_h4_sec"]) else None,
        "h5_a_vs_h5_b_full_sec": float(iv_ab_full["pair_gain_sec"]) if iv_ab_full is not None else None,
        "h5_a_vs_h5_b_common_sec": float(iv_ab_common["pair_gain_sec"]) if iv_ab_common is not None else None,
        "ge_10_journeys_h5_a_vs_h4": reg_a_ge10,
        "ge_10_journeys_h5_b_vs_h4": reg_b_ge10,
        "daily_lodo_h5_a_range_sec": [
            daily_summary.get("lodo_h5_a_min_gain_sec"),
            daily_summary.get("lodo_h5_a_max_gain_sec"),
        ],
        "daily_lodo_h5_b_range_sec": [
            daily_summary.get("lodo_h5_b_min_gain_sec"),
            daily_summary.get("lodo_h5_b_max_gain_sec"),
        ],
        "h5_a_changed_rate": activation_summary["H5-A"]["changed_rate"],
        "h5_b_changed_rate": activation_summary["H5-B"]["changed_rate"],
        "rationale": rationale,
    }


def _fmt(val: Any, digits: int = 4) -> str:
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return "N/A"
    return f"{float(val):.{digits}f}"


def _fmt_signed(val: Any, digits: int = 4) -> str:
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return "N/A"
    return f"{float(val):+.{digits}f}"


def render_report_md(
    *,
    input_audit: Mapping[str, Any],
    leaderboard: pd.DataFrame,
    intervals: pd.DataFrame,
    subgroups: pd.DataFrame,
    regressions: pd.DataFrame,
    regression_summary: Mapping[str, Any],
    activation_summary: Mapping[str, Any],
    daily: pd.DataFrame,
    daily_summary: Mapping[str, Any],
    reconciliation: Mapping[str, Any],
    recommendation: Mapping[str, Any],
    e1_audit: Mapping[str, Any],
    metar_audit: Mapping[str, Any],
) -> str:
    """Render concise, evidence-grounded Markdown evaluation report."""
    lines: list[str] = []
    lines.append("# Fog Mode H5-v1 Comparative Validation Evaluation (Agent 4)")
    lines.append("")
    lines.append(
        "> **Exploratory Validation Caveat:** H4 (`H4_s1_k10`) was previously selected on this V2.2 validation split "
        "(January 1–15, 2026 IST). All H5-A and H5-B results are exploratory validation comparisons; "
        "correlated multi-train weather disruptions occur across dates, forecast flags are NOT verified fog, "
        "and no test generalisation or causal fog effect is claimed. **H4 remains deployed by default.**"
    )
    lines.append("")

    # 1. Recommendation
    lines.append("## 1. Executive Decision & Recommendation")
    lines.append(f"- **Verdict:** `{recommendation['verdict']}`")
    lines.append(f"- **Default Deployed Model:** `{recommendation['default_production_model']}`")
    lines.append(
        f"- **Overall Pair MAE Gain vs H4:** H5-A = `{_fmt_signed(recommendation['h5_a_gain_vs_h4_sec'], 2)}s` "
        f"(`{_fmt_signed(recommendation['h5_a_gain_vs_h4_sec'] / 60.0, 6)}` min), "
        f"H5-B = `{_fmt_signed(recommendation['h5_b_gain_vs_h4_sec'], 2)}s` "
        f"(`{_fmt_signed(recommendation['h5_b_gain_vs_h4_sec'] / 60.0, 6)}` min) "
        f"(provisional benchmark: `+{PROVISIONAL_GAIN_BENCHMARK_SEC:.0f}s`)."
    )
    lines.append(f"- **Assessment:** {recommendation['rationale']}")
    lines.append("")

    # 2. Input & Parity Audit
    lines.append("## 2. Input Verification, Lineage & Frozen Benchmark Parity")
    lin = input_audit["lineage"]
    pop = input_audit["population"]
    bench = input_audit["benchmark_parity"]
    lines.append(f"- **Release / Contract / Mode:** `{input_audit['release']}` / `{input_audit['contract']}` / `{input_audit['mode']}`")
    lines.append(f"- **Population:** `{pop['rows']:,}` pairs, `{pop['journeys']:,}` journeys, `{pop['trains']:,}` services, `{pop['distinct_prediction_dates_ist']}` IST prediction dates.")
    lines.append(f"- **data_id:** `{lin['data_id']}` (exact match with prior Stage 3C `data_id`: `{lin['stage3c_data_id_exact_match']}`).")
    lines.append(f"- **H4 Manifest SHA-256:** `{lin['h4_manifest_sha256']}` (tables L1–L5 verified before & after).")
    lines.append(f"- **Agent 1 Inputs Manifest SHA-256:** `{lin['inputs_manifest_sha256']}`.")
    lines.append(f"- **Agent 3 Predictions Manifest SHA-256:** `{lin['predictions_manifest_sha256']}`.")
    lines.append(
        f"- **Identity & Eligibility Checks:** M0==current_delay max diff `{input_audit['identity_checks']['m0_max_abs_diff']:.3e}`; "
        f"target sign max diff `{input_audit['identity_checks']['target_sign_max_abs_diff']:.3e}`; "
        f"H5-A fallback violations `{activation_summary['H5-A']['fallback_parity_violations']}` (max diff `{activation_summary['H5-A']['fallback_max_abs_diff']:.3e}`); "
        f"H5-B fallback violations `{activation_summary['H5-B']['fallback_parity_violations']}` (max diff `{activation_summary['H5-B']['fallback_max_abs_diff']:.3e}`)."
    )
    lines.append(f"- **Benchmark Parity Passed:** `{bench['all_passed']}` (details in `input_audit.json`).")
    lines.append(
        f"- **Stage 3C E1 Reference:** included=`{e1_audit['included']}` ({e1_audit['status_note']}). "
        f"Earlier tuned E1 MAE `{EARLIER_TUNED_E1_BACKGROUND_MAE:.4f}` is background only."
    )
    lines.append(f"- **Lagged Validation METAR Check:** `{metar_audit['status']}` — {metar_audit['note']}")
    lines.append(
        f"- **Reload Reconciliation:** passed=`{reconciliation['all_reconciliations_passed']}` "
        f"(per-train max diff `{reconciliation['per_train_max_abs_diff']:.3e}`, "
        f"{reconciliation['disjoint_partitions_checked']} disjoint partitions max diff `{reconciliation['disjoint_partitions_max_abs_diff']:.3e}`, "
        f"daily max diff `{reconciliation['daily_max_abs_diff']:.3e}`)."
    )
    lines.append("")

    # 3. Leaderboard
    lines.append("## 3. Overall Leaderboard")
    lines.append(
        "| Rank | Model | Role | Pair MAE | Journey MAE | Train MAE | RMSE | Bias (actual-pred) | P50 | P90 | P95 | P99 | <=5m | <=15m | <=30m | >30m Under | Gain vs H4 (min / sec / %) |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for _, r in leaderboard.iterrows():
        rk = "-" if pd.isna(r["rank"]) else str(int(r["rank"]))
        gain_str = (
            f"{_fmt_signed(r['gain_vs_h4_min'], 6)} / {_fmt_signed(r['gain_vs_h4_sec'], 2)}s / "
            f"{_fmt_signed(r['gain_vs_h4_pct'], 3)}%"
        )
        lines.append(
            f"| {rk} | {r['model']} | {r['role']} | {_fmt(r['pair_mae'], 6)} | {_fmt(r['journey_mae'], 6)} | "
            f"{_fmt(r['train_mae'], 6)} | {_fmt(r['rmse'], 4)} | {_fmt_signed(r['bias'], 4)} | "
            f"{_fmt(r['p50_ae'], 2)} | {_fmt(r['p90_ae'], 2)} | {_fmt(r['p95_ae'], 2)} | {_fmt(r['p99_ae'], 2)} | "
            f"{100.0 * r['within_5_min']:.2f}% | {100.0 * r['within_15_min']:.2f}% | {100.0 * r['within_30_min']:.2f}% | "
            f"{100.0 * r['underpred_gt_30_min']:.2f}% | {gain_str} |"
        )
    lines.append("")

    # 4. Paired Journey-Clustered Bootstrap Intervals
    lines.append("## 4. Paired Journey-Clustered Bootstrap Intervals (1,000 Common Draws, Seed 42)")
    lines.append("| Scope | Comparison | Pairs | Journeys | Pair Gain (sec) [95% CI] | Journey Gain (sec) [95% CI] |")
    lines.append("|---|---|---|---|---|---|")
    for _, r in intervals.iterrows():
        p_str = f"{_fmt_signed(r['pair_gain_sec'], 2)}s [{_fmt_signed(r['pair_ci_low_sec'], 2)}s, {_fmt_signed(r['pair_ci_high_sec'], 2)}s]"
        j_str = f"{_fmt_signed(r['journey_gain_sec'], 2)}s [{_fmt_signed(r['journey_ci_low_sec'], 2)}s, {_fmt_signed(r['journey_ci_high_sec'], 2)}s]"
        lines.append(
            f"| {r['scope']} | {r['candidate']} vs {r['reference']} | {int(r['pairs']):,} | {int(r['journeys']):,} | {p_str} | {j_str} |"
        )
    lines.append("")

    # 5. Activation vs Numerical Change
    lines.append("## 5. Weather Activation, Numerical Change & Fallback Parity")
    for m_name in ("H5-A", "H5-B"):
        s = activation_summary[m_name]
        lines.append(
            f"- **{m_name}:** weather available `{s['weather_available_pairs']:,}` / `{s['total_pairs']:,}`, "
            f"mask>0 active `{s['active_mask_gt_0_pairs']:,}` ({100.0 * s['active_rate']:.2f}%), "
            f"numerically changed (`|h5-h4|>1e-8`) `{s['active_changed_pairs']:,}` ({100.0 * s['changed_rate']:.2f}%), "
            f"active-but-unchanged `{s['active_unchanged_pairs']:,}`, "
            f"fallback (`mask=0`) `{s['fallback_mask_0_pairs']:,}` (max diff `{s['fallback_max_abs_diff']:.3e}`)."
        )
    lines.append("")

    # 6. Key Subgroups (Fog, Coverage, Long Duration, Early Morning, Focus Trains)
    lines.append("## 6. Prespecified Subgroup Highlights (Same-Row Gains vs H4 & Contribution)")
    key_dims = [
        "fog_a_state",
        "fog_b_state",
        "route_coverage_band",
        "scheduled_duration_ge_240",
        "current_delay_ge_120",
        "early_morning_ist",
        "a_vs_b_scope",
        "focus_trains",
    ]
    sub_sel = subgroups.loc[subgroups["dimension"].isin(key_dims)]
    lines.append("| Dimension | Subgroup | Pairs | Journeys | Dates | A Active% | B Active% | H4 MAE | H5-A Gain (sec) | H5-A Contrib (sec) | H5-B Gain (sec) | H5-B Contrib (sec) | A vs B (sec) |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for _, r in sub_sel.iterrows():
        a_act = "N/A" if pd.isna(r["h5_a_active_rate"]) else f"{100.0 * r['h5_a_active_rate']:.1f}%"
        b_act = "N/A" if pd.isna(r["h5_b_active_rate"]) else f"{100.0 * r['h5_b_active_rate']:.1f}%"
        lines.append(
            f"| {r['dimension']} | {r['subgroup']} | {int(r['pairs']):,} | {int(r['journeys']):,} | {int(r['dates'])} | "
            f"{a_act} | {b_act} | {_fmt(r['h4_pair_mae'], 3)} | {_fmt_signed(r['gain_h5_a_vs_h4_sec'], 2)}s | "
            f"{_fmt_signed(r['contribution_h5_a_sec'], 2)}s | {_fmt_signed(r['gain_h5_b_vs_h4_sec'], 2)}s | "
            f"{_fmt_signed(r['contribution_h5_b_sec'], 2)}s | {_fmt_signed(r['gain_h5_a_vs_h5_b_sec'], 2)}s |"
        )
    lines.append("")

    # 7. Fog x >=240 Duration Cross-Tab
    lines.append("## 7. Fog State x >=240 Min Scheduled Duration Cross-Tab")
    xt_sel = subgroups.loc[subgroups["dimension"].isin(["fog_a_x_duration_ge_240", "fog_b_x_duration_ge_240"])]
    lines.append("| Cross-Tab | Cell | Pairs | Journeys | H4 MAE | H5-A Gain (sec) | H5-B Gain (sec) | H5-A Contrib (sec) | H5-B Contrib (sec) |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for _, r in xt_sel.iterrows():
        lines.append(
            f"| {r['dimension']} | {r['subgroup']} | {int(r['pairs']):,} | {int(r['journeys']):,} | "
            f"{_fmt(r['h4_pair_mae'], 3)} | {_fmt_signed(r['gain_h5_a_vs_h4_sec'], 2)}s | "
            f"{_fmt_signed(r['gain_h5_b_vs_h4_sec'], 2)}s | {_fmt_signed(r['contribution_h5_a_sec'], 2)}s | "
            f"{_fmt_signed(r['contribution_h5_b_sec'], 2)}s |"
        )
    lines.append("")

    # 8. Service Regressions
    lines.append("## 8. Service-Level Regressions & Recoveries vs M0 (Tie Tol 1e-8)")
    lines.append("| Comparison | Cohort | Services | Improved | Tied | Worse | H4 Worse M0 | Cand Worse M0 | Recoveries vs M0 | New Losses vs M0 |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for comp_name, cohorts_map in regression_summary.items():
        for cohort_name, s in cohorts_map.items():
            lines.append(
                f"| {comp_name} | {cohort_name} | {s['total_services']} | {s['improved_services']} | "
                f"{s['tied_services']} | {s['worse_services']} | {s['h4_worse_than_m0']} | "
                f"{s['cand_worse_than_m0'] if s['cand_worse_than_m0'] is not None else '-'} | "
                f"{s['recoveries_vs_m0'] if s['recoveries_vs_m0'] is not None else '-'} | "
                f"{s['new_losses_vs_m0'] if s['new_losses_vs_m0'] is not None else '-'} |"
            )
    lines.append("")

    # Top gains/losses on >=10 journeys
    top_ge10 = regressions.loc[
        (regressions["cohort"] == "ge_10_journeys")
        & (regressions["comparison"].isin(["H5-A_vs_H4", "H5-B_vs_H4"]))
        & (regressions["section"].isin(["largest_gain", "largest_loss"]))
        & (regressions["rank_in_section"] <= 5)
    ]
    if len(top_ge10) > 0:
        lines.append("### Largest Service Gains & Losses (>=10 Journeys, Top 5 Each)")
        lines.append("| Comparison | Direction | Rank | Train | Pairs | Journeys | H4 MAE | Cand MAE | Gain (min / sec) |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for _, r in top_ge10.iterrows():
            lines.append(
                f"| {r['comparison']} | {r['section']} | {int(r['rank_in_section'])} | {r['train_no']} | "
                f"{int(r['pairs']):,} | {int(r['journeys'])} | {_fmt(r['ref_mae'], 3)} | {_fmt(r['cand_mae'], 3)} | "
                f"{_fmt_signed(r['gain_min'], 3)} / {_fmt_signed(r['gain_sec'], 1)}s |"
            )
        lines.append("")

    # 9. Daily & Leave-One-Day-Out Sensitivity
    lines.append("## 9. Daily & Leave-One-Day-Out Sensitivity (IST Prediction Date)")
    lines.append(
        f"- **Distinct Dates:** `{daily_summary['distinct_dates']}`; "
        f"H5-A positive days: `{daily_summary['days_h5_a_positive']}/{daily_summary['distinct_dates']}`, "
        f"LODO range: `[{_fmt_signed(daily_summary['lodo_h5_a_min_gain_sec'], 2)}s, {_fmt_signed(daily_summary['lodo_h5_a_max_gain_sec'], 2)}s]`; "
        f"H5-B positive days: `{daily_summary['days_h5_b_positive']}/{daily_summary['distinct_dates']}`, "
        f"LODO range: `[{_fmt_signed(daily_summary['lodo_h5_b_min_gain_sec'], 2)}s, {_fmt_signed(daily_summary['lodo_h5_b_max_gain_sec'], 2)}s]`."
    )
    lines.append("")
    lines.append("| IST Date | Pairs | Journeys | Fog-A Pos% | Fog-B Pos% | H4 MAE | H5-A Gain (sec) | H5-B Gain (sec) | LODO H5-A (sec) | LODO H5-B (sec) |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for _, r in daily.iterrows():
        lines.append(
            f"| {r['pred_date_ist']} | {int(r['pairs']):,} | {int(r['journeys']):,} | "
            f"{100.0 * r['fog_a_pos_rate']:.1f}% | {100.0 * r['fog_b_pos_rate']:.1f}% | "
            f"{_fmt(r['h4_mae'], 3)} | {_fmt_signed(r['gain_h5_a_vs_h4_sec'], 2)}s | "
            f"{_fmt_signed(r['gain_h5_b_vs_h4_sec'], 2)}s | {_fmt_signed(r['lodo_gain_h5_a_vs_h4_sec'], 2)}s | "
            f"{_fmt_signed(r['lodo_gain_h5_b_vs_h4_sec'], 2)}s |"
        )
    lines.append("")

    # 10. Practical Limitations & Scope Guardrails
    lines.append("## 10. Practical Limitations & Guardrails")
    lines.append("- **Validation Reuse:** Frozen H4 (`H4_s1_k10`) was selected on this same V2.2 validation split; all comparisons remain exploratory.")
    lines.append("- **Correlated Disruptions:** Multi-train corridor disruptions share calendar dates and zones; journey-clustered CIs account for within-journey correlation but not cross-train same-day weather correlation (see LODO table).")
    lines.append("- **Forecast Flags != Observed Fog:** `fog_a` and `fog_b` are forecast-derived categories, not verified ground-truth fog; subgroup gains reflect forecast-conditioned delay regularisation, not causal fog effects.")
    lines.append("- **Operational Dependency:** Adopting H5 requires live weather forecast ingestion, station/route coordinate mapping, and graceful fallback handling when forecasts are missing or partial.")
    lines.append("- **Out of Scope:** No test access, no validation tuning, no H5-C/H6, no backend changes, and no automatic promotion.")
    lines.append("")

    return "\n".join(lines)


def build_review_zip(
    *,
    stage_dir: Path,
    zip_dest_path: Path,
    included_rel_paths: list[str],
    manifest_rel_path: str = "manifest.json",
) -> dict[str, Any]:
    """Package a compact local review ZIP containing ONLY reports, aggregate CSVs, manifest, and hashes.

    Writes atomically to zip_dest_path without modifying stage_dir.
    Strictly excludes raw rows, parquet files, datasets, secrets, and binary files.
    """
    allowed_suffixes = {".md", ".json", ".csv", ".txt"}
    stage_dir = stage_dir.resolve()
    zip_dest_path = zip_dest_path.resolve()
    zip_dest_path.parent.mkdir(parents=True, exist_ok=True)

    checksum_lines: list[str] = []
    all_for_sums = sorted(set(included_rel_paths + [manifest_rel_path]))
    for rel in all_for_sums:
        full = stage_dir / rel
        if full.is_file():
            checksum_lines.append(f"{sha256_file(full)}  {rel}")
    sums_text = "\n".join(checksum_lines) + "\n"

    tmp_zip = zip_dest_path.parent / f".tmp_{zip_dest_path.name}"
    packaged_members: list[str] = []
    try:
        with zipfile.ZipFile(tmp_zip, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for rel in sorted(set(included_rel_paths + [manifest_rel_path])):
                full = stage_dir / rel
                if not full.is_file():
                    continue
                if full.suffix.lower() not in allowed_suffixes:
                    continue
                zf.write(full, arcname=rel)
                packaged_members.append(rel)
            zf.writestr("SHA256SUMS.txt", sums_text.encode("utf-8"))
            packaged_members.append("SHA256SUMS.txt")
        tmp_zip.replace(zip_dest_path)
    finally:
        if tmp_zip.exists():
            tmp_zip.unlink(missing_ok=True)

    return {
        "zip_path": str(zip_dest_path),
        "bytes": int(zip_dest_path.stat().st_size),
        "sha256": sha256_file(zip_dest_path),
        "members": sorted(packaged_members),
    }
