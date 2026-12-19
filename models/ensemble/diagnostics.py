"""Experiments B, E, F, G, and H: Complementarity, temporal robustness, oracle, subgroups, regressions.

All diagnostics use the frozen error convention e_m_i = actual_i - predicted_m_i
(positive = arrived later than predicted) and never modify or drop records silently.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from models.ensemble.blends import (
    compute_linear_blend,
    generate_simplex_grid,
    run_convex_weight_search,
)
from models.ensemble.config import (
    BASE_MODELS,
    CURRENT_DELAY_GROUP_ORDER,
    DEFAULT_TEMPORAL_CUTOFF_IST,
    DEFAULT_WEIGHT_STEP,
    DURATION_GROUP_ORDER,
    JOURNEY_PAIR_BINS,
    L1_SUPPORT_BINS,
    LONG_DURATION_ORDER,
    PRIMARY_TRAIN_CATEGORIES,
    REGRESSION_TOLERANCE,
    SERVICE_JOURNEY_BINS,
    SEVERE_DELAY_ORDER,
    SMALL_GROUP_JOURNEY_THRESHOLD,
    SMALL_GROUP_PAIR_THRESHOLD,
    TIE_TOLERANCE,
    TRAIN_CATEGORY_ORDER,
    ZERO_SUPPORT_ORDER,
)
from models.ensemble.metrics import (
    GroupIndex,
    build_group_index,
    classify_delta,
    compute_fast_search_metrics,
    compute_gain,
    exact_linear_quantiles,
    validate_1d_finite,
)


# ---------------------------------------------------------------------------
# Experiment B: Complementarity & error cancellation
# ---------------------------------------------------------------------------

def compute_complementarity(
    actual_delay_min: np.ndarray,
    predictions: Mapping[str, np.ndarray],
    *,
    model_order: Sequence[str] = BASE_MODELS,
    tie_tol: float = TIE_TOLERANCE,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute pairwise and 3-way complementarity diagnostics with reconciled counts."""
    actual = validate_1d_finite("actual_delay_min", actual_delay_min)
    n = int(actual.size)
    if n == 0:
        raise ValueError("Cannot compute complementarity on an empty population")

    preds = {m: validate_1d_finite(m, predictions[m]) for m in model_order}
    signed = {m: actual - preds[m] for m in model_order}
    abs_e = {m: np.abs(signed[m]) for m in model_order}

    rows: list[dict[str, Any]] = []

    # Pairwise analysis across every pair among H4, G1, G4.
    for i, m_a in enumerate(model_order):
        ea = signed[m_a]
        aa = abs_e[m_a]
        pa = preds[m_a]
        for j in range(i + 1, len(model_order)):
            m_b = model_order[j]
            eb = signed[m_b]
            ab = abs_e[m_b]
            pb = preds[m_b]

            diff_abs = ab - aa  # positive when A has smaller absolute error than B
            a_better = diff_abs > tie_tol
            b_better = diff_abs < -tie_tol
            tied = ~(a_better | b_better)

            # Signed error directions (e > 0 underprediction, e < 0 overprediction).
            a_over = ea < -tie_tol
            b_over = eb < -tie_tol
            a_under = ea > tie_tol
            b_under = eb > tie_tol
            both_over = a_over & b_over
            both_under = a_under & b_under
            opposite_sign = (a_over & b_under) | (a_under & b_over)

            # Actual lies strictly/inclusively between predictions: min(pa, pb) <= actual <= max(pa, pb)
            # when pa != pb (or exact match when pa == pb == actual).
            lo_p = np.minimum(pa, pb)
            hi_p = np.maximum(pa, pb)
            actual_between = (actual >= lo_p - tie_tol) & (actual <= hi_p + tie_tol)

            a_cnt = int(np.count_nonzero(a_better))
            b_cnt = int(np.count_nonzero(b_better))
            t_cnt = int(np.count_nonzero(tied))
            if a_cnt + b_cnt + t_cnt != n:
                raise RuntimeError("Pairwise win/loss/tie counts failed reconciliation")

            mean_imp_a = float(np.mean(diff_abs[a_better])) if a_cnt > 0 else 0.0
            mean_imp_b = float(np.mean((-diff_abs)[b_better])) if b_cnt > 0 else 0.0

            a_ge_5 = int(np.count_nonzero(diff_abs >= 5.0 - 1e-12))
            a_ge_15 = int(np.count_nonzero(diff_abs >= 15.0 - 1e-12))
            b_ge_5 = int(np.count_nonzero(-diff_abs >= 5.0 - 1e-12))
            b_ge_15 = int(np.count_nonzero(-diff_abs >= 15.0 - 1e-12))

            rows.append(
                {
                    "scope": "pairwise",
                    "comparison": f"{m_a}_vs_{m_b}",
                    "model_a": m_a,
                    "model_b": m_b,
                    "denominator": n,
                    "tie_tolerance_min": float(tie_tol),
                    "a_better_count": a_cnt,
                    "a_better_pct": 100.0 * a_cnt / n,
                    "b_better_count": b_cnt,
                    "b_better_pct": 100.0 * b_cnt / n,
                    "tie_count": t_cnt,
                    "tie_pct": 100.0 * t_cnt / n,
                    "both_overpredict_count": int(np.count_nonzero(both_over)),
                    "both_overpredict_pct": 100.0 * int(np.count_nonzero(both_over)) / n,
                    "both_underpredict_count": int(np.count_nonzero(both_under)),
                    "both_underpredict_pct": 100.0 * int(np.count_nonzero(both_under)) / n,
                    "opposite_sign_count": int(np.count_nonzero(opposite_sign)),
                    "opposite_sign_pct": 100.0 * int(np.count_nonzero(opposite_sign)) / n,
                    "actual_between_preds_count": int(np.count_nonzero(actual_between)),
                    "actual_between_preds_pct": 100.0 * int(np.count_nonzero(actual_between)) / n,
                    "mean_improvement_when_a_wins_min": mean_imp_a,
                    "mean_improvement_when_b_wins_min": mean_imp_b,
                    "a_improves_ge_5m_count": a_ge_5,
                    "a_improves_ge_5m_pct": 100.0 * a_ge_5 / n,
                    "a_improves_ge_15m_count": a_ge_15,
                    "a_improves_ge_15m_pct": 100.0 * a_ge_15 / n,
                    "b_improves_ge_5m_count": b_ge_5,
                    "b_improves_ge_5m_pct": 100.0 * b_ge_5 / n,
                    "b_improves_ge_15m_count": b_ge_15,
                    "b_improves_ge_15m_pct": 100.0 * b_ge_15 / n,
                }
            )

    # Three-way mutually exclusive categories for H4, G1, G4.
    three_way: dict[str, Any] = {}
    if len(model_order) == 3:
        m_h, m_1, m_4 = model_order[0], model_order[1], model_order[2]
        ah, a1, a4 = abs_e[m_h], abs_e[m_1], abs_e[m_4]

        h_uniq = (ah < a1 - tie_tol) & (ah < a4 - tie_tol)
        g1_uniq = (a1 < ah - tie_tol) & (a1 < a4 - tie_tol)
        g4_uniq = (a4 < ah - tie_tol) & (a4 < a1 - tie_tol)
        best_ties = ~(h_uniq | g1_uniq | g4_uniq)

        cnt_h = int(np.count_nonzero(h_uniq))
        cnt_1 = int(np.count_nonzero(g1_uniq))
        cnt_4 = int(np.count_nonzero(g4_uniq))
        cnt_t = int(np.count_nonzero(best_ties))
        if cnt_h + cnt_1 + cnt_4 + cnt_t != n:
            raise RuntimeError("Three-way best-model mutually exclusive counts failed reconciliation")

        # CatBoost vs H4 quadrant (mutually exclusive & exhaustive):
        # "improves upon H4" means abs_err < abs_err(H4) - tie_tol.
        g1_imp = a1 < ah - tie_tol
        g4_imp = a4 < ah - tie_tol
        g1_worse = a1 > ah + tie_tol
        g4_worse = a4 > ah + tie_tol

        both_imp = g1_imp & g4_imp
        g1_only_imp = g1_imp & (~g4_imp)
        g4_only_imp = (~g1_imp) & g4_imp
        neither_imp = (~g1_imp) & (~g4_imp)
        both_underperform = g1_worse & g4_worse
        neither_imp_with_tie = neither_imp & (~both_underperform)

        c_both_imp = int(np.count_nonzero(both_imp))
        c_g1_only = int(np.count_nonzero(g1_only_imp))
        c_g4_only = int(np.count_nonzero(g4_only_imp))
        c_both_under = int(np.count_nonzero(both_underperform))
        c_neither_tie = int(np.count_nonzero(neither_imp_with_tie))
        if c_both_imp + c_g1_only + c_g4_only + c_both_under + c_neither_tie != n:
            raise RuntimeError("Three-way CatBoost-vs-H4 counts failed reconciliation")

        three_way = {
            "denominator": n,
            "tie_tolerance_min": float(tie_tol),
            "best_model_partition": {
                "h4_uniquely_best_count": cnt_h,
                "h4_uniquely_best_pct": 100.0 * cnt_h / n,
                "g1_uniquely_best_count": cnt_1,
                "g1_uniquely_best_pct": 100.0 * cnt_1 / n,
                "g4_uniquely_best_count": cnt_4,
                "g4_uniquely_best_pct": 100.0 * cnt_4 / n,
                "ties_count": cnt_t,
                "ties_pct": 100.0 * cnt_t / n,
                "sum_check": cnt_h + cnt_1 + cnt_4 + cnt_t,
            },
            "catboost_vs_h4_partition": {
                "both_g1_g4_improve_h4_count": c_both_imp,
                "both_g1_g4_improve_h4_pct": 100.0 * c_both_imp / n,
                "g1_only_improves_h4_count": c_g1_only,
                "g1_only_improves_h4_pct": 100.0 * c_g1_only / n,
                "g4_only_improves_h4_count": c_g4_only,
                "g4_only_improves_h4_pct": 100.0 * c_g4_only / n,
                "both_g1_g4_underperform_h4_count": c_both_under,
                "both_g1_g4_underperform_h4_pct": 100.0 * c_both_under / n,
                "neither_improves_with_tie_count": c_neither_tie,
                "neither_improves_with_tie_pct": 100.0 * c_neither_tie / n,
                "sum_check": c_both_imp + c_g1_only + c_g4_only + c_both_under + c_neither_tie,
            },
        }

        # Also append tidy three-way rows to complementarity.csv so everything is in one CSV.
        three_way_entries = [
            ("three_way_best", "H4_uniquely_best", cnt_h),
            ("three_way_best", "G1_uniquely_best", cnt_1),
            ("three_way_best", "G4_uniquely_best", cnt_4),
            ("three_way_best", "ties_for_best", cnt_t),
            ("three_way_vs_H4", "both_G1_and_G4_improve_upon_H4", c_both_imp),
            ("three_way_vs_H4", "G1_improves_upon_H4_G4_does_not", c_g1_only),
            ("three_way_vs_H4", "G4_improves_upon_H4_G1_does_not", c_g4_only),
            ("three_way_vs_H4", "both_G1_and_G4_underperform_H4", c_both_under),
            ("three_way_vs_H4", "neither_improves_involves_tie_with_H4", c_neither_tie),
        ]
        for scope, label, cnt in three_way_entries:
            rows.append(
                {
                    "scope": scope,
                    "comparison": label,
                    "model_a": m_h,
                    "model_b": f"{m_1}+{m_4}",
                    "denominator": n,
                    "tie_tolerance_min": float(tie_tol),
                    "a_better_count": cnt,
                    "a_better_pct": 100.0 * cnt / n,
                }
            )

    return pd.DataFrame(rows), three_way


# ---------------------------------------------------------------------------
# Experiment E: Temporal robustness (early vs late validation)
# ---------------------------------------------------------------------------

def run_temporal_robustness(
    actual: np.ndarray,
    h4: np.ndarray,
    g1: np.ndarray,
    g4: np.ndarray,
    *,
    journey_ids: np.ndarray,
    train_nos: np.ndarray,
    prediction_timestamps: pd.Series | Sequence[Any] | None,
    destination_reported_timestamps: pd.Series | Sequence[Any] | None,
    cutoff_ist: str = DEFAULT_TEMPORAL_CUTOFF_IST,
    weight_step: float = DEFAULT_WEIGHT_STEP,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Select convex weights strictly on early journeys, evaluate frozen weights on late journeys.

    Strict journey-level causality boundary:
      - Let T_cut be the IST cutoff timestamp (default 2026-01-08 00:00:00+05:30).
      - A journey j is placed in EARLY iff max(destination_reported_at_ist in j) < T_cut
        (so no destination outcome observed at or after T_cut enters weight selection).
      - A journey j is placed in LATE iff min(prediction_timestamp_ist in j) >= T_cut.
      - Any journey whose span crosses T_cut (neither strictly early nor strictly late) is
        explicitly excluded and counted as a boundary-crossing journey.
    """
    if prediction_timestamps is None or destination_reported_timestamps is None:
        meta = {
            "available": False,
            "reason": (
                "Validation timestamps (prediction_timestamp_ist and destination_reported_at_ist) "
                "are unavailable from approved V2.2 validation artifacts."
            ),
            "cutoff_ist": cutoff_ist,
        }
        return (
            pd.DataFrame(
                [
                    {
                        "status": "unavailable",
                        "reason": meta["reason"],
                        "cutoff_ist": cutoff_ist,
                    }
                ]
            ),
            meta,
        )

    cutoff_ts = pd.Timestamp(cutoff_ist)
    if cutoff_ts.tzinfo is None:
        cutoff_ts = cutoff_ts.tz_localize("Asia/Kolkata")
    else:
        cutoff_ts = cutoff_ts.tz_convert("Asia/Kolkata")

    pred_ts = pd.to_datetime(prediction_timestamps, utc=True).dt.tz_convert("Asia/Kolkata")
    dest_ts = pd.to_datetime(destination_reported_timestamps, utc=True).dt.tz_convert("Asia/Kolkata")
    if pred_ts.isna().any() or dest_ts.isna().any():
        bad_p = int(pred_ts.isna().sum())
        bad_d = int(dest_ts.isna().sum())
        raise ValueError(
            f"Temporal diagnostic timestamps contain nulls: pred_ts_na={bad_p}, dest_ts_na={bad_d}"
        )

    j_arr = np.asarray(journey_ids, dtype=np.int64)
    t_arr = np.asarray(train_nos, dtype=object)

    ts_frame = pd.DataFrame(
        {
            "journey_id": j_arr,
            "pred_ts": pred_ts.to_numpy(),
            "dest_ts": dest_ts.to_numpy(),
        }
    )
    j_bounds = ts_frame.groupby("journey_id", sort=False).agg(
        min_pred=("pred_ts", "min"),
        max_dest=("dest_ts", "max"),
        pair_count=("pred_ts", "size"),
    )

    early_journeys = set(j_bounds.index[j_bounds["max_dest"] < cutoff_ts].tolist())
    late_journeys = set(j_bounds.index[j_bounds["min_pred"] >= cutoff_ts].tolist())
    # Ensure disjointness even for degenerate zero-duration timestamps.
    overlap = early_journeys & late_journeys
    if overlap:
        early_journeys -= overlap
        late_journeys -= overlap

    all_journeys = set(j_bounds.index.tolist())
    boundary_journeys = all_journeys - early_journeys - late_journeys

    early_mask = np.isin(j_arr, list(early_journeys))
    late_mask = np.isin(j_arr, list(late_journeys))
    boundary_mask = ~(early_mask | late_mask)

    n_early_pairs = int(np.count_nonzero(early_mask))
    n_late_pairs = int(np.count_nonzero(late_mask))
    n_boundary_pairs = int(np.count_nonzero(boundary_mask))

    if n_early_pairs == 0 or n_late_pairs == 0:
        meta = {
            "available": False,
            "reason": (
                f"Cutoff {cutoff_ist} produced an empty partition "
                f"(early_pairs={n_early_pairs}, late_pairs={n_late_pairs}, "
                f"boundary_pairs={n_boundary_pairs})."
            ),
            "cutoff_ist": cutoff_ist,
            "early_journeys": len(early_journeys),
            "late_journeys": len(late_journeys),
            "boundary_journeys": len(boundary_journeys),
        }
        return pd.DataFrame([{"status": "unavailable", "reason": meta["reason"], "cutoff_ist": cutoff_ist}]), meta

    early_group = build_group_index(j_arr[early_mask], t_arr[early_mask])
    late_group = build_group_index(j_arr[late_mask], t_arr[late_mask])

    early_search = run_convex_weight_search(
        actual[early_mask],
        h4[early_mask],
        g1[early_mask],
        g4[early_mask],
        group_index=early_group,
        step=weight_step,
    )

    wh = float(early_search.best_by_pair_mae["w_H4"])
    w1 = float(early_search.best_by_pair_mae["w_G1"])
    w4 = float(early_search.best_by_pair_mae["w_G4"])

    # Also find ex-post best late weights strictly for stability comparison (clearly labelled).
    late_search = run_convex_weight_search(
        actual[late_mask],
        h4[late_mask],
        g1[late_mask],
        g4[late_mask],
        group_index=late_group,
        step=weight_step,
    )

    def _eval_split(
        split_name: str,
        mask: np.ndarray,
        gidx: GroupIndex,
        cand_id: str,
        cw_h: float,
        cw_1: float,
        cw_4: float,
        note: str,
    ) -> dict[str, Any]:
        h4_m = compute_fast_search_metrics(actual[mask], h4[mask], gidx)
        pred = compute_linear_blend(h4[mask], g1[mask], g4[mask], cw_h, cw_1, cw_4)
        cm = compute_fast_search_metrics(actual[mask], pred, gidx)
        gm, gs, gp = compute_gain(h4_m["pair_mae"], cm["pair_mae"])
        jgm, jgs, _ = compute_gain(h4_m["journey_mae"], cm["journey_mae"])
        tgm, tgs, _ = compute_gain(h4_m["train_mae"], cm["train_mae"])
        return {
            "status": "ok",
            "period": split_name,
            "candidate": cand_id,
            "w_H4": cw_h,
            "w_G1": cw_1,
            "w_G4": cw_4,
            "pair_count": gidx.n_samples,
            "journey_count": gidx.n_journeys,
            "train_count": gidx.n_trains,
            "pair_mae": cm["pair_mae"],
            "journey_mae": cm["journey_mae"],
            "train_mae": cm["train_mae"],
            "bias": cm["bias"],
            "p90_ae": cm["p90_ae"],
            "p95_ae": cm["p95_ae"],
            "gain_vs_h4_min": gm,
            "gain_vs_h4_sec": gs,
            "gain_vs_h4_pct": gp,
            "journey_gain_vs_h4_min": jgm,
            "journey_gain_vs_h4_sec": jgs,
            "train_gain_vs_h4_min": tgm,
            "train_gain_vs_h4_sec": tgs,
            "cutoff_ist": cutoff_ist,
            "note": note,
        }

    eval_candidates = [
        ("H4_s1_k10", 1.0, 0.0, 0.0, "Incumbent historical model"),
        ("g1_v1", 0.0, 1.0, 0.0, "CatBoost G1"),
        ("g4_v1", 0.0, 0.0, 1.0, "CatBoost G4"),
        ("E1_50H4_50G1", 0.50, 0.50, 0.00, "Predefined E1"),
        ("E6_70H4_15G1_15G4", 0.70, 0.15, 0.15, "Predefined E6"),
        ("E7_80H4_10G1_10G4", 0.80, 0.10, 0.10, "Predefined E7"),
        (
            "early_tuned_frozen",
            wh,
            w1,
            w4,
            "Convex weights tuned strictly on EARLY journeys (max destination_reported_at < cutoff) and frozen on LATE",
        ),
        (
            "late_tuned_reference_only",
            float(late_search.best_by_pair_mae["w_H4"]),
            float(late_search.best_by_pair_mae["w_G1"]),
            float(late_search.best_by_pair_mae["w_G4"]),
            "Ex-post LATE-period optimum shown only for weight-stability comparison",
        ),
    ]

    rows: list[dict[str, Any]] = []
    for cid, cw_h, cw_1, cw_4, note in eval_candidates:
        rows.append(_eval_split("early_selection", early_mask, early_group, cid, cw_h, cw_1, cw_4, note))
        rows.append(_eval_split("late_evaluation", late_mask, late_group, cid, cw_h, cw_1, cw_4, note))

    meta = {
        "available": True,
        "cutoff_ist": cutoff_ist,
        "weight_step": float(weight_step),
        "early_pairs": n_early_pairs,
        "early_journeys": len(early_journeys),
        "late_pairs": n_late_pairs,
        "late_journeys": len(late_journeys),
        "boundary_crossing_pairs_excluded": n_boundary_pairs,
        "boundary_crossing_journeys_excluded": len(boundary_journeys),
        "total_pairs_reconciled": n_early_pairs + n_late_pairs + n_boundary_pairs,
        "total_journeys_reconciled": len(early_journeys) + len(late_journeys) + len(boundary_journeys),
        "early_selected_weights": {"w_H4": wh, "w_G1": w1, "w_G4": w4},
        "late_expost_weights": {
            "w_H4": float(late_search.best_by_pair_mae["w_H4"]),
            "w_G1": float(late_search.best_by_pair_mae["w_G1"]),
            "w_G4": float(late_search.best_by_pair_mae["w_G4"]),
        },
        "caveat": (
            "Exploratory robustness check inside validation only: base models (H4 selection, "
            "G1/G4 CatBoost early stopping) already used the full validation split. Sealed test split remains untouched."
        ),
    }
    return pd.DataFrame(rows), meta


# ---------------------------------------------------------------------------
# Experiment F: Oracle diagnostics
# ---------------------------------------------------------------------------

def compute_oracle_diagnostics(
    actual: np.ndarray,
    h4: np.ndarray,
    g1: np.ndarray,
    g4: np.ndarray,
    *,
    group_index: GroupIndex,
    candidate_pair_maes: Mapping[str, float] | None = None,
) -> pd.DataFrame:
    """Compute theoretical per-sample, per-journey, and per-train discrete-selection oracles.

    Strictly a diagnostic upper bound on discrete model selection among {H4, G1, G4};
    never deployable and never a predictive candidate.
    """
    actual = validate_1d_finite("actual", actual)
    ah = np.abs(actual - validate_1d_finite("H4_s1_k10", h4))
    a1 = np.abs(actual - validate_1d_finite("g1_v1", g1))
    a4 = np.abs(actual - validate_1d_finite("g4_v1", g4))

    h4_pair_mae = float(np.mean(ah))
    h4_journey_mae = float(np.mean(group_index.journey_means(ah)))
    h4_train_mae = float(np.mean(group_index.train_means(ah)))

    # 1. Per-sample oracle: min(|e_H4|, |e_G1|, |e_G4|)
    sample_oracle_ae = np.minimum(ah, np.minimum(a1, a4))
    sample_oracle_pair_mae = float(np.mean(sample_oracle_ae))
    sample_oracle_journey_mae = float(np.mean(group_index.journey_means(sample_oracle_ae)))
    sample_oracle_train_mae = float(np.mean(group_index.train_means(sample_oracle_ae)))

    # 2. Per-journey oracle: choose the single model with lowest MAE for each journey.
    jh = group_index.journey_means(ah)
    j1 = group_index.journey_means(a1)
    j4 = group_index.journey_means(a4)
    j_best_mae = np.minimum(jh, np.minimum(j1, j4))
    # Pair-weighted MAE under per-journey discrete selection:
    j_best_sum = np.minimum(
        group_index.journey_sums(ah),
        np.minimum(group_index.journey_sums(a1), group_index.journey_sums(a4)),
    )
    journey_oracle_pair_mae = float(np.sum(j_best_sum) / float(group_index.n_samples))
    journey_oracle_journey_mae = float(np.mean(j_best_mae))

    # 3. Per-train oracle: choose the single model with lowest MAE for each train_no.
    th = group_index.train_means(ah)
    t1 = group_index.train_means(a1)
    t4 = group_index.train_means(a4)
    t_best_mae = np.minimum(th, np.minimum(t1, t4))
    t_best_sum = np.minimum(
        np.bincount(group_index.train_codes, weights=ah, minlength=group_index.n_trains),
        np.minimum(
            np.bincount(group_index.train_codes, weights=a1, minlength=group_index.n_trains),
            np.bincount(group_index.train_codes, weights=a4, minlength=group_index.n_trains),
        ),
    )
    train_oracle_pair_mae = float(np.sum(t_best_sum) / float(group_index.n_samples))
    train_oracle_train_mae = float(np.mean(t_best_mae))

    rows: list[dict[str, Any]] = []

    def _add_oracle(
        level: str,
        oracle_pair: float,
        oracle_journey: float | None,
        oracle_train: float | None,
        desc: str,
    ) -> None:
        gm, gs, gp = compute_gain(h4_pair_mae, oracle_pair)
        jgm = (h4_journey_mae - oracle_journey) if oracle_journey is not None else None
        tgm = (h4_train_mae - oracle_train) if oracle_train is not None else None
        rows.append(
            {
                "row_type": "oracle",
                "oracle_level": level,
                "candidate_id": f"ORACLE_{level}",
                "oracle_pair_mae": oracle_pair,
                "oracle_journey_mae": oracle_journey,
                "oracle_train_mae": oracle_train,
                "h4_pair_mae": h4_pair_mae,
                "gain_vs_h4_min": gm,
                "gain_vs_h4_sec": gs,
                "gain_vs_h4_pct": gp,
                "journey_gain_vs_h4_min": jgm,
                "train_gain_vs_h4_min": tgm,
                "pct_of_sample_oracle_captured": None,
                "pct_of_journey_oracle_captured": None,
                "pct_of_train_oracle_captured": None,
                "note": desc,
            }
        )

    _add_oracle(
        "per_sample",
        sample_oracle_pair_mae,
        sample_oracle_journey_mae,
        sample_oracle_train_mae,
        "Diagnostic only (uses actual target): min(|e_H4|, |e_G1|, |e_G4|) per sample. Continuous blends can beat discrete selection when errors have opposite signs.",
    )
    _add_oracle(
        "per_journey",
        journey_oracle_pair_mae,
        journey_oracle_journey_mae,
        None,
        "Diagnostic only (uses actual target): best single model among {H4, G1, G4} per journey.",
    )
    _add_oracle(
        "per_train",
        train_oracle_pair_mae,
        None,
        train_oracle_train_mae,
        "Diagnostic only (uses actual target): best single model among {H4, G1, G4} per train_no.",
    )

    sample_headroom = h4_pair_mae - sample_oracle_pair_mae
    journey_headroom = h4_pair_mae - journey_oracle_pair_mae
    train_headroom = h4_pair_mae - train_oracle_pair_mae

    if candidate_pair_maes:
        for cid, c_mae in candidate_pair_maes.items():
            gain = h4_pair_mae - float(c_mae)
            rows.append(
                {
                    "row_type": "candidate_capture",
                    "oracle_level": "comparison",
                    "candidate_id": cid,
                    "oracle_pair_mae": float(c_mae),
                    "oracle_journey_mae": None,
                    "oracle_train_mae": None,
                    "h4_pair_mae": h4_pair_mae,
                    "gain_vs_h4_min": gain,
                    "gain_vs_h4_sec": gain * 60.0,
                    "gain_vs_h4_pct": (100.0 * gain / h4_pair_mae) if h4_pair_mae > 0 else None,
                    "journey_gain_vs_h4_min": None,
                    "train_gain_vs_h4_min": None,
                    "pct_of_sample_oracle_captured": (
                        100.0 * gain / sample_headroom if sample_headroom > 1e-12 else None
                    ),
                    "pct_of_journey_oracle_captured": (
                        100.0 * gain / journey_headroom if journey_headroom > 1e-12 else None
                    ),
                    "pct_of_train_oracle_captured": (
                        100.0 * gain / train_headroom if train_headroom > 1e-12 else None
                    ),
                    "note": "Share of discrete model-selection headroom over H4 captured by this ensemble.",
                }
            )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Experiment G: Subgroup analysis
# ---------------------------------------------------------------------------

def _map_train_category(series: pd.Series) -> np.ndarray:
    vals = series.astype(str).to_numpy(dtype=object)
    primary = set(PRIMARY_TRAIN_CATEGORIES)
    return np.array([v if v in primary else "Other" for v in vals], dtype=object)


def _map_current_delay_group(values: np.ndarray) -> np.ndarray:
    arr = validate_1d_finite("current_delay_min", values)
    out = np.empty(arr.size, dtype=object)
    out[arr <= 0.0] = "<=0 (early or on time)"
    out[(arr > 0.0) & (arr <= 15.0)] = "1-15 min"
    out[(arr > 15.0) & (arr <= 30.0)] = "16-30 min"
    out[(arr > 30.0) & (arr <= 60.0)] = "31-60 min"
    out[(arr > 60.0) & (arr <= 120.0)] = "61-120 min"
    out[arr > 120.0] = ">120 min"
    return out


def _map_severe_delay_cohort(values: np.ndarray) -> np.ndarray:
    arr = validate_1d_finite("current_delay_min", values)
    return np.where(arr >= 120.0, "delay_ge_120", "delay_lt_120").astype(object)


def _map_duration_group(values: np.ndarray) -> np.ndarray:
    arr = validate_1d_finite("scheduled_segment_duration_min", values)
    out = np.empty(arr.size, dtype=object)
    out[arr < 30.0] = "<30 min"
    out[(arr >= 30.0) & (arr < 60.0)] = "30-59 min"
    out[(arr >= 60.0) & (arr < 120.0)] = "60-119 min"
    out[(arr >= 120.0) & (arr < 240.0)] = "120-239 min"
    out[arr >= 240.0] = ">=240 min"
    return out


def _map_long_duration_cohort(values: np.ndarray) -> np.ndarray:
    arr = validate_1d_finite("scheduled_segment_duration_min", values)
    return np.where(arr >= 240.0, "duration_ge_240", "duration_lt_240").astype(object)


def _map_l1_support_bin(l1_counts: np.ndarray) -> np.ndarray:
    arr = np.asarray(l1_counts, dtype=np.int64)
    out = np.empty(arr.size, dtype=object)
    out[arr == 0] = "0"
    out[(arr >= 1) & (arr <= 2)] = "1-2"
    out[(arr >= 3) & (arr <= 5)] = "3-5"
    out[(arr >= 6) & (arr <= 10)] = "6-10"
    out[(arr >= 11) & (arr <= 20)] = "11-20"
    out[arr >= 21] = "21+"
    return out


def _map_journey_pair_bin(counts_per_row: np.ndarray) -> np.ndarray:
    arr = np.asarray(counts_per_row, dtype=np.int64)
    out = np.empty(arr.size, dtype=object)
    out[arr == 1] = "1"
    out[(arr >= 2) & (arr <= 10)] = "2-10"
    out[(arr >= 11) & (arr <= 50)] = "11-50"
    out[(arr >= 51) & (arr <= 100)] = "51-100"
    out[arr >= 101] = "101+"
    return out


def _map_service_journey_bin(journey_counts_per_row: np.ndarray) -> np.ndarray:
    arr = np.asarray(journey_counts_per_row, dtype=np.int64)
    out = np.empty(arr.size, dtype=object)
    out[(arr >= 1) & (arr <= 2)] = "1-2"
    out[(arr >= 3) & (arr <= 9)] = "3-9"
    out[arr >= 10] = ">=10"
    return out


def build_subgroup_definitions(
    df: pd.DataFrame,
    group_index: GroupIndex,
    *,
    top_station_pairs: int = 10,
) -> tuple[list[tuple[str, np.ndarray, Sequence[str]]], dict[str, str]]:
    """Construct verified subgroup label arrays from comparison + optional enrichment columns.

    Returns (available_dimensions, unavailable_reasons).
    """
    available: list[tuple[str, np.ndarray, Sequence[str]]] = []
    unavailable: dict[str, str] = {}

    # Always available from comparison.parquet:
    # 1. Current delay (= M0_predicted_delay_min when current_delay_min is absent, verified identical).
    if "current_delay_min" in df.columns:
        delay_vals = df["current_delay_min"].to_numpy(dtype=np.float64)
    else:
        delay_vals = df["M0_predicted_delay_min"].to_numpy(dtype=np.float64)
    available.append(("current_delay_group", _map_current_delay_group(delay_vals), CURRENT_DELAY_GROUP_ORDER))
    available.append(("severe_delay_ge_120", _map_severe_delay_cohort(delay_vals), SEVERE_DELAY_ORDER))

    # 2. Validation journey pair counts.
    j_pairs_per_row = group_index.journey_counts[group_index.journey_codes]
    available.append(("journey_pairs_bin", _map_journey_pair_bin(j_pairs_per_row), JOURNEY_PAIR_BINS))

    # 3. Distinct validation journeys per train_no (including >=10 regular services).
    jt_pairs = pd.DataFrame(
        {"train_code": group_index.train_codes, "journey_code": group_index.journey_codes}
    )
    train_j_counts = jt_pairs.groupby("train_code", sort=False)["journey_code"].nunique()
    t_j_arr = np.zeros(group_index.n_trains, dtype=np.int64)
    t_j_arr[train_j_counts.index.to_numpy(dtype=np.int64)] = train_j_counts.to_numpy(dtype=np.int64)
    service_j_per_row = t_j_arr[group_index.train_codes]
    available.append(("service_journeys_bin", _map_service_journey_bin(service_j_per_row), SERVICE_JOURNEY_BINS))

    # 4. Reference trains 12004 and 12003.
    train_str = df["train_no"].astype(str).to_numpy(dtype=object)
    available.append(
        ("train_12004", np.where(train_str == "12004", "12004", "other_trains"), ("12004", "other_trains"))
    )
    available.append(
        ("train_12003", np.where(train_str == "12003", "12003", "other_trains"), ("12003", "other_trains"))
    )

    # Optional enrichment columns from approved V2.2 validation context & frozen H4 L1 table:
    if "train_type_normalized" in df.columns:
        cat_arr = _map_train_category(df["train_type_normalized"])
        available.append(("train_category", cat_arr, TRAIN_CATEGORY_ORDER))
    else:
        unavailable["train_category"] = "Missing train_type_normalized (V2.2 validation context not loaded)."

    if "scheduled_segment_duration_min" in df.columns:
        dur_vals = df["scheduled_segment_duration_min"].to_numpy(dtype=np.float64)
        available.append(("scheduled_duration_group", _map_duration_group(dur_vals), DURATION_GROUP_ORDER))
        available.append(("long_duration_ge_240", _map_long_duration_cohort(dur_vals), LONG_DURATION_ORDER))
    else:
        unavailable["scheduled_duration_group"] = (
            "Missing scheduled_segment_duration_min (V2.2 validation context not loaded)."
        )
        unavailable["long_duration_ge_240"] = (
            "Missing scheduled_segment_duration_min (V2.2 validation context not loaded)."
        )

    if "current_zone" in df.columns:
        cz = df["current_zone"].astype(str).to_numpy(dtype=object)
        available.append(("current_zone", cz, tuple(sorted(set(cz.tolist())))))
    else:
        unavailable["current_zone"] = "Missing current_zone (V2.2 validation context not loaded)."

    if "destination_zone" in df.columns:
        dz = df["destination_zone"].astype(str).to_numpy(dtype=object)
        available.append(("destination_zone", dz, tuple(sorted(set(dz.tolist())))))
    else:
        unavailable["destination_zone"] = "Missing destination_zone (V2.2 validation context not loaded)."

    if "l1_journey_count" in df.columns:
        l1 = df["l1_journey_count"].to_numpy(dtype=np.int64)
        available.append(("l1_support_bin", _map_l1_support_bin(l1), L1_SUPPORT_BINS))
        zero_arr = np.where(l1 == 0, "zero_l1_support", "nonzero_l1_support").astype(object)
        available.append(("zero_historical_support", zero_arr, ZERO_SUPPORT_ORDER))
    else:
        unavailable["l1_support_bin"] = "Missing L1 support (frozen H4 L1.parquet or validation_support.parquet not available)."
        unavailable["zero_historical_support"] = "Missing L1 support."

    if {"current_station_code", "destination_station_code"}.issubset(df.columns):
        sp = (
            df["current_station_code"].astype(str) + "->" + df["destination_station_code"].astype(str)
        ).to_numpy(dtype=object)
        # Keep the top-N most frequent station pairs (plus 'other_station_pairs') to keep output readable.
        counts = pd.Series(sp).value_counts()
        top_pairs = counts.head(top_station_pairs).index.tolist()
        top_set = set(top_pairs)
        sp_binned = np.array([v if v in top_set else "other_station_pairs" for v in sp], dtype=object)
        available.append(("top_station_pairs", sp_binned, tuple(top_pairs) + ("other_station_pairs",)))
    else:
        unavailable["top_station_pairs"] = (
            "Missing current_station_code / destination_station_code (V2.2 validation context not loaded)."
        )

    return available, unavailable


def compute_subgroup_metrics(
    actual: np.ndarray,
    candidate_predictions: Mapping[str, np.ndarray],
    *,
    journey_ids: np.ndarray,
    train_nos: np.ndarray,
    subgroup_dimensions: Sequence[tuple[str, np.ndarray, Sequence[str]]],
    h4_key: str = "H4_s1_k10",
    m0_key: str = "M0",
) -> pd.DataFrame:
    """Compute subgroup MAE, bias, P90/P95 tail errors, and gain vs H4 for each candidate."""
    actual = validate_1d_finite("actual", actual)
    j_arr = np.asarray(journey_ids, dtype=np.int64)
    t_arr = np.asarray(train_nos, dtype=object)

    if h4_key not in candidate_predictions:
        raise ValueError(f"candidate_predictions must contain {h4_key!r}")

    signed_map = {cid: actual - validate_1d_finite(cid, pred) for cid, pred in candidate_predictions.items()}
    abs_map = {cid: np.abs(e) for cid, e in signed_map.items()}

    rows: list[dict[str, Any]] = []
    for dimension, labels, ordered_bins in subgroup_dimensions:
        present = set(labels.tolist())
        bins_to_eval = [b for b in ordered_bins if b in present]
        for extra_b in sorted(present - set(bins_to_eval)):
            bins_to_eval.append(extra_b)

        for bin_label in bins_to_eval:
            mask = labels == bin_label
            pair_count = int(np.count_nonzero(mask))
            if pair_count == 0:
                continue
            j_sub = j_arr[mask]
            t_sub = t_arr[mask]
            journey_count = int(np.unique(j_sub).size)
            train_count = int(np.unique(t_sub).size)
            small_group = bool(
                journey_count < SMALL_GROUP_JOURNEY_THRESHOLD
                or pair_count < SMALL_GROUP_PAIR_THRESHOLD
            )

            h4_abs = abs_map[h4_key][mask]
            h4_mae = float(np.mean(h4_abs))
            h4_q = exact_linear_quantiles(h4_abs, (0.90, 0.95))
            m0_mae = float(np.mean(abs_map[m0_key][mask])) if m0_key in abs_map else None

            for cid in candidate_predictions.keys():
                e_sub = signed_map[cid][mask]
                a_sub = abs_map[cid][mask]
                mae = float(np.mean(a_sub))
                bias = float(np.mean(e_sub))
                q = exact_linear_quantiles(a_sub, (0.50, 0.90, 0.95))
                gh_min, gh_sec, gh_pct = compute_gain(h4_mae, mae)
                gm_min, _, gm_pct = (
                    compute_gain(m0_mae, mae) if m0_mae is not None else (None, None, None)
                )
                rows.append(
                    {
                        "candidate_id": cid,
                        "dimension": dimension,
                        "bin": str(bin_label),
                        "pair_count": pair_count,
                        "journey_count": journey_count,
                        "train_count": train_count,
                        "small_group_flag": small_group,
                        "pair_mae": mae,
                        "bias": bias,
                        "p50_ae": q[0.50],
                        "p90_ae": q[0.90],
                        "p95_ae": q[0.95],
                        "h4_mae": h4_mae,
                        "m0_mae": m0_mae,
                        "gain_vs_h4_min": gh_min,
                        "gain_vs_h4_sec": gh_sec,
                        "gain_vs_h4_pct": gh_pct,
                        "p90_gain_vs_h4_min": h4_q[0.90] - q[0.90],
                        "p95_gain_vs_h4_min": h4_q[0.95] - q[0.95],
                        "gain_vs_m0_min": gm_min,
                        "gain_vs_m0_pct": gm_pct,
                    }
                )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Experiment H: Service-level (per-train) regression analysis
# ---------------------------------------------------------------------------

@dataclass
class ServiceRegressionBundle:
    """Outputs of Experiment H."""

    per_train_df: pd.DataFrame
    summary_df: pd.DataFrame
    baseline_cohort_audit: dict[str, Any]
    largest_changes_df: pd.DataFrame


def compute_service_regressions(
    actual: np.ndarray,
    m0_pred: np.ndarray,
    h4_pred: np.ndarray,
    candidate_predictions: Mapping[str, np.ndarray],
    *,
    group_index: GroupIndex,
    train_categories: Mapping[str, str] | None = None,
    reg_tol: float = REGRESSION_TOLERANCE,
) -> ServiceRegressionBundle:
    """Reconstruct H4-vs-M0 regression cohorts and audit every candidate at train-number level.

    Separates pair-weighted success from train-number-level success.
    """
    actual = validate_1d_finite("actual", actual)
    e_m0 = actual - validate_1d_finite("M0", m0_pred)
    e_h4 = actual - validate_1d_finite("H4_s1_k10", h4_pred)
    a_m0 = np.abs(e_m0)
    a_h4 = np.abs(e_h4)

    n_trains = group_index.n_trains
    trains = group_index.train_nos_sorted
    pair_counts = group_index.train_counts

    # Distinct validation journeys per train_no.
    jt = pd.DataFrame({"t": group_index.train_codes, "j": group_index.journey_codes})
    j_per_t_series = jt.groupby("t", sort=False)["j"].nunique()
    journey_counts = np.zeros(n_trains, dtype=np.int64)
    journey_counts[j_per_t_series.index.to_numpy(dtype=np.int64)] = j_per_t_series.to_numpy(dtype=np.int64)
    ge10_mask = journey_counts >= 10

    m0_t_mae = group_index.train_means(a_m0)
    m0_t_bias = group_index.train_means(e_m0)
    h4_t_mae = group_index.train_means(a_h4)
    h4_t_bias = group_index.train_means(e_h4)

    h4_vs_m0_delta = h4_t_mae - m0_t_mae
    h4_reg_all = h4_vs_m0_delta > reg_tol
    h4_reg_ge10 = h4_reg_all & ge10_mask

    baseline_audit = {
        "total_trains": int(n_trains),
        "trains_ge10_journeys": int(np.count_nonzero(ge10_mask)),
        "h4_worse_than_m0_trains": int(np.count_nonzero(h4_reg_all)),
        "h4_worse_than_m0_trains_ge10": int(np.count_nonzero(h4_reg_ge10)),
        "h4_better_than_m0_trains": int(np.count_nonzero(h4_vs_m0_delta < -reg_tol)),
        "h4_tie_vs_m0_trains": int(np.count_nonzero(np.abs(h4_vs_m0_delta) <= reg_tol)),
    }

    per_train_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    largest_rows: list[dict[str, Any]] = []

    for cid, c_pred in candidate_predictions.items():
        e_c = actual - validate_1d_finite(cid, c_pred)
        a_c = np.abs(e_c)
        c_t_mae = group_index.train_means(a_c)
        c_t_bias = group_index.train_means(e_c)

        delta_vs_m0 = c_t_mae - m0_t_mae
        delta_vs_h4 = c_t_mae - h4_t_mae  # negative = candidate improved over H4; positive = deteriorated

        worse_m0 = delta_vs_m0 > reg_tol
        better_m0 = delta_vs_m0 < -reg_tol
        worse_h4 = delta_vs_h4 > reg_tol
        better_h4 = delta_vs_h4 < -reg_tol
        tie_h4 = ~(worse_h4 | better_h4)

        recovered_all = h4_reg_all & (~worse_m0)
        recovered_ge10 = h4_reg_ge10 & (~worse_m0)
        new_reg_all = (~h4_reg_all) & worse_m0
        new_reg_ge10 = (~h4_reg_all) & ge10_mask & worse_m0

        # Pair-level success vs H4 (separated explicitly from train-level success).
        pair_delta_h4 = a_c - a_h4
        pair_imp_h4 = int(np.count_nonzero(pair_delta_h4 < -reg_tol))
        pair_det_h4 = int(np.count_nonzero(pair_delta_h4 > reg_tol))
        pair_tie_h4 = int(group_index.n_samples) - pair_imp_h4 - pair_det_h4

        max_det_idx = int(np.argmax(delta_vs_h4))
        max_imp_idx = int(np.argmin(delta_vs_h4))

        # Regular (>=10 journeys) extremes as well.
        ge10_indices = np.flatnonzero(ge10_mask)
        if ge10_indices.size > 0:
            reg_max_det_idx = int(ge10_indices[int(np.argmax(delta_vs_h4[ge10_indices]))])
            reg_max_imp_idx = int(ge10_indices[int(np.argmin(delta_vs_h4[ge10_indices]))])
            reg_max_det_min = float(delta_vs_h4[reg_max_det_idx])
            reg_max_det_train = str(trains[reg_max_det_idx])
            reg_max_imp_min = float(-delta_vs_h4[reg_max_imp_idx])
            reg_max_imp_train = str(trains[reg_max_imp_idx])
        else:
            reg_max_det_min = 0.0
            reg_max_det_train = ""
            reg_max_imp_min = 0.0
            reg_max_imp_train = ""

        summary_rows.append(
            {
                "candidate_id": cid,
                "total_trains": int(n_trains),
                "trains_ge10_journeys": int(np.count_nonzero(ge10_mask)),
                "baseline_h4_regressed_all": int(np.count_nonzero(h4_reg_all)),
                "baseline_h4_regressed_ge10": int(np.count_nonzero(h4_reg_ge10)),
                "recovered_of_h4_regressed_all": int(np.count_nonzero(recovered_all)),
                "recovered_of_h4_regressed_ge10": int(np.count_nonzero(recovered_ge10)),
                "new_regressions_vs_m0_all": int(np.count_nonzero(new_reg_all)),
                "new_regressions_vs_m0_ge10": int(np.count_nonzero(new_reg_ge10)),
                "total_worse_than_m0_all": int(np.count_nonzero(worse_m0)),
                "total_worse_than_m0_ge10": int(np.count_nonzero(worse_m0 & ge10_mask)),
                "services_improved_vs_h4_all": int(np.count_nonzero(better_h4)),
                "services_tied_vs_h4_all": int(np.count_nonzero(tie_h4)),
                "services_deteriorated_vs_h4_all": int(np.count_nonzero(worse_h4)),
                "services_improved_vs_h4_pct": 100.0 * int(np.count_nonzero(better_h4)) / n_trains,
                "services_deteriorated_vs_h4_pct": 100.0 * int(np.count_nonzero(worse_h4)) / n_trains,
                "services_improved_vs_h4_ge10": int(np.count_nonzero(better_h4 & ge10_mask)),
                "services_deteriorated_vs_h4_ge10": int(np.count_nonzero(worse_h4 & ge10_mask)),
                "pairs_improved_vs_h4_count": pair_imp_h4,
                "pairs_tied_vs_h4_count": pair_tie_h4,
                "pairs_deteriorated_vs_h4_count": pair_det_h4,
                "pairs_improved_vs_h4_pct": 100.0 * pair_imp_h4 / group_index.n_samples,
                "pairs_deteriorated_vs_h4_pct": 100.0 * pair_det_h4 / group_index.n_samples,
                "largest_deterioration_vs_h4_min": float(delta_vs_h4[max_det_idx]),
                "largest_deterioration_train_no": str(trains[max_det_idx]),
                "largest_improvement_vs_h4_min": float(-delta_vs_h4[max_imp_idx]),
                "largest_improvement_train_no": str(trains[max_imp_idx]),
                "largest_ge10_deterioration_vs_h4_min": reg_max_det_min,
                "largest_ge10_deterioration_train_no": reg_max_det_train,
                "largest_ge10_improvement_vs_h4_min": reg_max_imp_min,
                "largest_ge10_improvement_train_no": reg_max_imp_train,
                "candidate_pair_mae": float(np.mean(a_c)),
                "candidate_train_mae": float(np.mean(c_t_mae)),
            }
        )

        for idx in range(n_trains):
            t_no = str(trains[idx])
            cat = train_categories.get(t_no, "unknown") if train_categories else "unknown"
            per_train_rows.append(
                {
                    "candidate_id": cid,
                    "train_no": t_no,
                    "train_category": cat,
                    "pair_count": int(pair_counts[idx]),
                    "journey_count": int(journey_counts[idx]),
                    "ge10_journeys": bool(ge10_mask[idx]),
                    "small_group_flag": bool(journey_counts[idx] < SMALL_GROUP_JOURNEY_THRESHOLD),
                    "m0_mae": float(m0_t_mae[idx]),
                    "m0_bias": float(m0_t_bias[idx]),
                    "h4_mae": float(h4_t_mae[idx]),
                    "h4_bias": float(h4_t_bias[idx]),
                    "candidate_mae": float(c_t_mae[idx]),
                    "candidate_bias": float(c_t_bias[idx]),
                    "delta_vs_m0_min": float(delta_vs_m0[idx]),
                    "delta_vs_h4_min": float(delta_vs_h4[idx]),
                    "gain_vs_h4_min": float(-delta_vs_h4[idx]),
                    "status_vs_m0": classify_delta(float(delta_vs_m0[idx]), tol=reg_tol),
                    "status_vs_h4": classify_delta(float(delta_vs_h4[idx]), tol=reg_tol),
                    "in_h4_regressed_all": bool(h4_reg_all[idx]),
                    "in_h4_regressed_ge10": bool(h4_reg_ge10[idx]),
                    "recovered_from_h4_regression": bool(recovered_all[idx]),
                    "new_regression_vs_m0": bool(new_reg_all[idx]),
                }
            )

        # Record top-10 deteriorations and top-10 improvements vs H4 for reporting.
        order_det = np.argsort(-delta_vs_h4, kind="mergesort")[:10]
        order_imp = np.argsort(delta_vs_h4, kind="mergesort")[:10]
        for rank_i, idx in enumerate(order_det, start=1):
            t_no = str(trains[idx])
            largest_rows.append(
                {
                    "candidate_id": cid,
                    "direction": "deterioration_vs_H4",
                    "rank": rank_i,
                    "train_no": t_no,
                    "train_category": train_categories.get(t_no, "unknown") if train_categories else "unknown",
                    "pair_count": int(pair_counts[idx]),
                    "journey_count": int(journey_counts[idx]),
                    "ge10_journeys": bool(ge10_mask[idx]),
                    "m0_mae": float(m0_t_mae[idx]),
                    "h4_mae": float(h4_t_mae[idx]),
                    "candidate_mae": float(c_t_mae[idx]),
                    "delta_vs_h4_min": float(delta_vs_h4[idx]),
                    "gain_vs_h4_min": float(-delta_vs_h4[idx]),
                }
            )
        for rank_i, idx in enumerate(order_imp, start=1):
            t_no = str(trains[idx])
            largest_rows.append(
                {
                    "candidate_id": cid,
                    "direction": "improvement_vs_H4",
                    "rank": rank_i,
                    "train_no": t_no,
                    "train_category": train_categories.get(t_no, "unknown") if train_categories else "unknown",
                    "pair_count": int(pair_counts[idx]),
                    "journey_count": int(journey_counts[idx]),
                    "ge10_journeys": bool(ge10_mask[idx]),
                    "m0_mae": float(m0_t_mae[idx]),
                    "h4_mae": float(h4_t_mae[idx]),
                    "candidate_mae": float(c_t_mae[idx]),
                    "delta_vs_h4_min": float(delta_vs_h4[idx]),
                    "gain_vs_h4_min": float(-delta_vs_h4[idx]),
                }
            )

    return ServiceRegressionBundle(
        per_train_df=pd.DataFrame(per_train_rows),
        summary_df=pd.DataFrame(summary_rows),
        baseline_cohort_audit=baseline_audit,
        largest_changes_df=pd.DataFrame(largest_rows),
    )
