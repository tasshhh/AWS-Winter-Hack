"""Core evaluation metrics, paired journey bootstrap, regressions, activation, and daily sensitivity.

Sign convention (frozen across Stage 3A/3B/3C/H5):
    e_i = actual_delay_min_i - predicted_delay_min_i
    abs_e_i = |e_i|
Positive bias means the train arrived later than predicted (underprediction).
Positive gain = reference_MAE - candidate_MAE (candidate is better than reference).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import pandas as pd

from models.weather.h5.evaluation.contract import ContractError, TIE_TOL

DEFAULT_BOOTSTRAP_REPLICATES = 1_000
DEFAULT_BOOTSTRAP_SEED = 42

WITHIN_THRESHOLDS: tuple[float, ...] = (5.0, 10.0, 15.0, 30.0)
UNDERPRED_THRESHOLDS: tuple[float, ...] = (15.0, 30.0, 60.0)
QUANTILE_PROBS: tuple[float, ...] = (0.50, 0.90, 0.95, 0.99)
LEVEL_BITS: tuple[tuple[int, str], ...] = (
    (0, "L5"),
    (1, "L4"),
    (2, "L3"),
    (3, "L2"),
    (4, "L1"),
)


def _as_finite_f64(name: str, values: Any) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ContractError(f"{name} must be 1-D, got shape {arr.shape}")
    if arr.size > 0 and not np.all(np.isfinite(arr)):
        bad = int(np.count_nonzero(~np.isfinite(arr)))
        raise ContractError(f"{name} contains {bad} non-finite value(s)")
    return arr


def compute_gain(reference_mae: float, candidate_mae: float) -> tuple[float, float, float | None]:
    """Return (gain_min, gain_sec, gain_pct) where gain = reference_mae - candidate_mae."""
    ref = float(reference_mae)
    cand = float(candidate_mae)
    if not (math.isfinite(ref) and math.isfinite(cand)):
        raise ContractError(f"Non-finite MAE in compute_gain: ref={ref!r}, cand={cand!r}")
    gain_min = ref - cand
    gain_sec = gain_min * 60.0
    gain_pct = None if ref == 0.0 else (100.0 * gain_min / ref)
    return gain_min, gain_sec, gain_pct


def classify_gain(gain_min: float, *, tol: float = TIE_TOL) -> str:
    """Classify gain = ref_mae - cand_mae with tie tolerance tol.

    gain > tol   -> 'improved' (candidate better than reference)
    gain < -tol  -> 'worse'    (candidate worse than reference)
    |gain| <= tol -> 'tied'
    """
    g = float(gain_min)
    if not math.isfinite(g):
        raise ContractError(f"Non-finite gain: {gain_min!r}")
    if g > tol:
        return "improved"
    if g < -tol:
        return "worse"
    return "tied"


def encode_group_codes(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (codes, unique_values, counts) using stable pandas factorization."""
    codes, uniques = pd.factorize(values, sort=True)
    codes = codes.astype(np.int64, copy=False)
    if np.any(codes < 0):
        raise ContractError("Grouping key contains missing/null values")
    counts = np.bincount(codes, minlength=len(uniques)).astype(np.int64)
    return codes, np.asarray(uniques), counts


def compute_model_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
    journey_codes: np.ndarray,
    journey_counts: np.ndarray,
    train_codes: np.ndarray,
    train_counts: np.ndarray,
) -> dict[str, Any]:
    """Compute exact global unweighted pair, per-journey, per-train, tail, and error metrics."""
    y = _as_finite_f64("actual", actual)
    yhat = _as_finite_f64("predicted", predicted)
    if y.shape != yhat.shape:
        raise ContractError(f"Length mismatch: actual={y.shape}, predicted={yhat.shape}")
    n = int(y.size)
    if n == 0:
        raise ContractError("Cannot compute metrics on empty arrays")

    err = y - yhat  # positive = underprediction (train arrived later than predicted)
    abs_err = np.abs(err)

    pair_mae = float(np.mean(abs_err))
    rmse = float(math.sqrt(float(np.mean(err * err))))
    bias = float(np.mean(err))

    q50, q90, q95, q99 = np.quantile(abs_err, QUANTILE_PROBS, method="linear")

    n_journeys = int(journey_counts.size)
    n_trains = int(train_counts.size)
    journey_sums = np.bincount(journey_codes, weights=abs_err, minlength=n_journeys)
    journey_mae = float(np.mean(journey_sums / journey_counts))

    train_sums = np.bincount(train_codes, weights=abs_err, minlength=n_trains)
    train_mae = float(np.mean(train_sums / train_counts))

    return {
        "pair_count": n,
        "journey_count": n_journeys,
        "train_count": n_trains,
        "pair_mae": pair_mae,
        "journey_mae": journey_mae,
        "train_mae": train_mae,
        "rmse": rmse,
        "bias": bias,
        "p50_ae": float(q50),
        "p90_ae": float(q90),
        "p95_ae": float(q95),
        "p99_ae": float(q99),
        "within_5_min": float(np.mean(abs_err <= 5.0)),
        "within_10_min": float(np.mean(abs_err <= 10.0)),
        "within_15_min": float(np.mean(abs_err <= 15.0)),
        "within_30_min": float(np.mean(abs_err <= 30.0)),
        "underpred_gt_15_min": float(np.mean(err > 15.0)),
        "underpred_gt_30_min": float(np.mean(err > 30.0)),
        "underpred_gt_60_min": float(np.mean(err > 60.0)),
        "sum_abs_err": float(np.sum(abs_err)),
    }


def build_leaderboard(
    actual: np.ndarray,
    model_predictions: Mapping[str, np.ndarray],
    journey_codes: np.ndarray,
    journey_counts: np.ndarray,
    train_codes: np.ndarray,
    train_counts: np.ndarray,
    *,
    separate_references: set[str] | None = None,
    withhold_ranking: bool = False,
) -> pd.DataFrame:
    """Compute leaderboard metrics for M0, H4, H5-A, H5-B, and optional verified E1."""
    separate_references = separate_references or set()
    raw_metrics: dict[str, dict[str, Any]] = {}
    for name, preds in model_predictions.items():
        raw_metrics[name] = compute_model_metrics(
            actual, preds, journey_codes, journey_counts, train_codes, train_counts
        )

    m0_m = raw_metrics["M0"]
    h4_m = raw_metrics["H4"]

    rows: list[dict[str, Any]] = []
    for name, m in raw_metrics.items():
        is_sep = name in separate_references
        g_m0_min, g_m0_sec, g_m0_pct = compute_gain(m0_m["pair_mae"], m["pair_mae"])
        g_h4_min, g_h4_sec, g_h4_pct = compute_gain(h4_m["pair_mae"], m["pair_mae"])
        gj_h4_min, gj_h4_sec, gj_h4_pct = compute_gain(h4_m["journey_mae"], m["journey_mae"])
        gt_h4_min, gt_h4_sec, gt_h4_pct = compute_gain(h4_m["train_mae"], m["train_mae"])

        row = {
            "rank": None,
            "model": name,
            "role": "separate_reference" if is_sep else ("reference" if name in {"M0", "H4"} else "candidate"),
            "pair_count": m["pair_count"],
            "journey_count": m["journey_count"],
            "train_count": m["train_count"],
            "pair_mae": m["pair_mae"],
            "journey_mae": m["journey_mae"],
            "train_mae": m["train_mae"],
            "rmse": m["rmse"],
            "bias": m["bias"],
            "p50_ae": m["p50_ae"],
            "p90_ae": m["p90_ae"],
            "p95_ae": m["p95_ae"],
            "p99_ae": m["p99_ae"],
            "within_5_min": m["within_5_min"],
            "within_10_min": m["within_10_min"],
            "within_15_min": m["within_15_min"],
            "within_30_min": m["within_30_min"],
            "underpred_gt_15_min": m["underpred_gt_15_min"],
            "underpred_gt_30_min": m["underpred_gt_30_min"],
            "underpred_gt_60_min": m["underpred_gt_60_min"],
            "gain_vs_m0_min": g_m0_min,
            "gain_vs_m0_sec": g_m0_sec,
            "gain_vs_m0_pct": g_m0_pct,
            "gain_vs_h4_min": g_h4_min,
            "gain_vs_h4_sec": g_h4_sec,
            "gain_vs_h4_pct": g_h4_pct,
            "journey_gain_vs_h4_min": gj_h4_min,
            "journey_gain_vs_h4_sec": gj_h4_sec,
            "journey_gain_vs_h4_pct": gj_h4_pct,
            "train_gain_vs_h4_min": gt_h4_min,
            "train_gain_vs_h4_sec": gt_h4_sec,
            "train_gain_vs_h4_pct": gt_h4_pct,
            "sum_abs_err": m["sum_abs_err"],
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    if not withhold_ranking:
        # Rank core models (M0, H4, H5-A, H5-B) by pair_mae ascending; keep separate references unranked.
        core_mask = df["role"] != "separate_reference"
        core_df = df.loc[core_mask].sort_values(by=["pair_mae", "model"], ascending=[True, True]).copy()
        core_df["rank"] = np.arange(1, len(core_df) + 1, dtype=np.int64)
        sep_df = df.loc[~core_mask].sort_values(by=["pair_mae", "model"], ascending=[True, True]).copy()
        df = pd.concat([core_df, sep_df], ignore_index=True)
    return df


def compute_paired_journey_bootstrap_batch(
    actual: np.ndarray,
    pairs_to_compare: Sequence[tuple[str, str, np.ndarray, np.ndarray]],
    journey_ids: np.ndarray,
    *,
    scope: str = "entire_population",
    n_replicates: int = DEFAULT_BOOTSTRAP_REPLICATES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> list[dict[str, Any]]:
    """Compute paired journey-clustered 95% percentile bootstrap CIs using COMMON draws.

    For each (candidate_name, reference_name, cand_pred, ref_pred):
        delta_i = |actual_i - ref_i| - |actual_i - cand_i|
        sum_j   = sum_{i in journey j} delta_i
        count_j = number of rows in journey j
    Resamples whole journeys with replacement n_replicates times using seed and common draws:
        pair_gain    = sum(sums) / sum(counts)
        journey_gain = mean(sums / counts)
    Point estimates are computed on original unresampled data.
    """
    if isinstance(n_replicates, bool) or not isinstance(n_replicates, int) or n_replicates <= 0:
        raise ContractError(f"n_replicates must be positive int, got {n_replicates!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ContractError(f"seed must be int, got {seed!r}")

    y = _as_finite_f64("actual", actual)
    if y.size == 0:
        raise ContractError(f"Cannot run bootstrap on empty scope {scope!r}")

    j_codes, j_uniques, j_counts = encode_group_codes(journey_ids)
    n_journeys = int(j_uniques.size)
    counts_f = j_counts.astype(np.float64)
    total_pairs = int(y.size)

    # Pre-aggregate per-journey sum(delta) and mean(delta) for every comparison
    comp_data: list[tuple[str, str, np.ndarray, np.ndarray, float, float]] = []
    for cand_name, ref_name, cand_pred, ref_pred in pairs_to_compare:
        c_arr = _as_finite_f64(cand_name, cand_pred)
        r_arr = _as_finite_f64(ref_name, ref_pred)
        if c_arr.shape != y.shape or r_arr.shape != y.shape:
            raise ContractError(
                f"Length mismatch in bootstrap for {cand_name} vs {ref_name}"
            )
        delta = np.abs(y - r_arr) - np.abs(y - c_arr)
        j_sums = np.bincount(j_codes, weights=delta, minlength=n_journeys).astype(np.float64)
        j_means = j_sums / counts_f
        pt_pair = float(np.sum(j_sums) / float(total_pairs))
        pt_journey = float(np.mean(j_means))
        comp_data.append((cand_name, ref_name, j_sums, j_means, pt_pair, pt_journey))

    n_comps = len(comp_data)
    pair_reps = np.empty((n_comps, n_replicates), dtype=np.float64)
    journey_reps = np.empty((n_comps, n_replicates), dtype=np.float64)

    rng = np.random.default_rng(seed)
    for rep in range(n_replicates):
        idx = rng.integers(0, n_journeys, size=n_journeys)
        denom = float(np.sum(counts_f[idx]))
        for ci, (_, _, j_sums, j_means, _, _) in enumerate(comp_data):
            pair_reps[ci, rep] = float(np.sum(j_sums[idx]) / denom)
            journey_reps[ci, rep] = float(np.mean(j_means[idx]))

    results: list[dict[str, Any]] = []
    for ci, (cand_name, ref_name, _, _, pt_pair, pt_journey) in enumerate(comp_data):
        p_lo, p_hi = np.percentile(pair_reps[ci], [2.5, 97.5], method="linear")
        j_lo, j_hi = np.percentile(journey_reps[ci], [2.5, 97.5], method="linear")
        results.append(
            {
                "scope": scope,
                "candidate": cand_name,
                "reference": ref_name,
                "pairs": total_pairs,
                "journeys": n_journeys,
                "replicates": n_replicates,
                "seed": seed,
                "pair_gain_min": pt_pair,
                "pair_gain_sec": pt_pair * 60.0,
                "pair_ci_low_min": float(p_lo),
                "pair_ci_high_min": float(p_hi),
                "pair_ci_low_sec": float(p_lo) * 60.0,
                "pair_ci_high_sec": float(p_hi) * 60.0,
                "pair_ci_excludes_zero": bool((p_lo > 0.0) or (p_hi < 0.0)),
                "journey_gain_min": pt_journey,
                "journey_gain_sec": pt_journey * 60.0,
                "journey_ci_low_min": float(j_lo),
                "journey_ci_high_min": float(j_hi),
                "journey_ci_low_sec": float(j_lo) * 60.0,
                "journey_ci_high_sec": float(j_hi) * 60.0,
                "journey_ci_excludes_zero": bool((j_lo > 0.0) or (j_hi < 0.0)),
            }
        )
    return results


def compute_per_train_and_regressions(
    *,
    actual: np.ndarray,
    m0: np.ndarray,
    h4: np.ndarray,
    h5_a: np.ndarray,
    h5_b: np.ndarray,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    fog_a: pd.Series,
    fog_b: pd.Series,
    train_nos: np.ndarray,
    journey_ids: np.ndarray,
    pred_dates: np.ndarray,
    e1: np.ndarray | None = None,
    tie_tol: float = TIE_TOL,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build per_train.csv, regressions.csv, and regression summary dict."""
    ae_m0 = np.abs(actual - m0)
    ae_h4 = np.abs(actual - h4)
    ae_a = np.abs(actual - h5_a)
    ae_b = np.abs(actual - h5_b)

    active_a = (mask_a > 0).astype(np.float64)
    active_b = (mask_b > 0).astype(np.float64)
    changed_a = (np.abs(h5_a - h4) > tie_tol).astype(np.float64)
    changed_b = (np.abs(h5_b - h4) > tie_tol).astype(np.float64)
    fog_a_pos = (fog_a.fillna(-1).to_numpy(dtype=np.int16) == 1).astype(np.float64)
    fog_b_pos = (fog_b.fillna(-1).to_numpy(dtype=np.int16) > 0).astype(np.float64)

    data: dict[str, Any] = {
        "train_no": train_nos,
        "journey_id": journey_ids,
        "pred_date": pred_dates,
        "ae_m0": ae_m0,
        "ae_h4": ae_h4,
        "ae_a": ae_a,
        "ae_b": ae_b,
        "active_a": active_a,
        "active_b": active_b,
        "changed_a": changed_a,
        "changed_b": changed_b,
        "fog_a_pos": fog_a_pos,
        "fog_b_pos": fog_b_pos,
    }
    if e1 is not None:
        data["ae_e1"] = np.abs(actual - e1)

    df = pd.DataFrame(data)
    agg_spec: dict[str, tuple[str, str]] = {
        "pairs": ("ae_h4", "size"),
        "journeys": ("journey_id", "nunique"),
        "dates": ("pred_date", "nunique"),
        "sum_ae_m0": ("ae_m0", "sum"),
        "sum_ae_h4": ("ae_h4", "sum"),
        "sum_ae_h5_a": ("ae_a", "sum"),
        "sum_ae_h5_b": ("ae_b", "sum"),
        "h5_a_active_rate": ("active_a", "mean"),
        "h5_b_active_rate": ("active_b", "mean"),
        "h5_a_changed_rate": ("changed_a", "mean"),
        "h5_b_changed_rate": ("changed_b", "mean"),
        "fog_a_pos_rate": ("fog_a_pos", "mean"),
        "fog_b_pos_rate": ("fog_b_pos", "mean"),
    }
    if e1 is not None:
        agg_spec["sum_ae_e1"] = ("ae_e1", "sum")

    pt = df.groupby("train_no", sort=True).agg(**agg_spec).reset_index()
    pt["ge_10_journeys"] = pt["journeys"] >= 10

    pt["m0_mae"] = pt["sum_ae_m0"] / pt["pairs"]
    pt["h4_mae"] = pt["sum_ae_h4"] / pt["pairs"]
    pt["h5_a_mae"] = pt["sum_ae_h5_a"] / pt["pairs"]
    pt["h5_b_mae"] = pt["sum_ae_h5_b"] / pt["pairs"]
    if e1 is not None:
        pt["e1_mae"] = pt["sum_ae_e1"] / pt["pairs"]

    pt["gain_h4_vs_m0_min"] = pt["m0_mae"] - pt["h4_mae"]
    pt["gain_h5_a_vs_h4_min"] = pt["h4_mae"] - pt["h5_a_mae"]
    pt["gain_h5_a_vs_h4_sec"] = pt["gain_h5_a_vs_h4_min"] * 60.0
    pt["gain_h5_b_vs_h4_min"] = pt["h4_mae"] - pt["h5_b_mae"]
    pt["gain_h5_b_vs_h4_sec"] = pt["gain_h5_b_vs_h4_min"] * 60.0
    pt["gain_h5_a_vs_m0_min"] = pt["m0_mae"] - pt["h5_a_mae"]
    pt["gain_h5_b_vs_m0_min"] = pt["m0_mae"] - pt["h5_b_mae"]
    pt["gain_h5_a_vs_h5_b_min"] = pt["h5_b_mae"] - pt["h5_a_mae"]

    pt["status_h4_vs_m0"] = [classify_gain(v, tol=tie_tol) for v in pt["gain_h4_vs_m0_min"]]
    pt["status_h5_a_vs_h4"] = [classify_gain(v, tol=tie_tol) for v in pt["gain_h5_a_vs_h4_min"]]
    pt["status_h5_b_vs_h4"] = [classify_gain(v, tol=tie_tol) for v in pt["gain_h5_b_vs_h4_min"]]
    pt["status_h5_a_vs_m0"] = [classify_gain(v, tol=tie_tol) for v in pt["gain_h5_a_vs_m0_min"]]
    pt["status_h5_b_vs_m0"] = [classify_gain(v, tol=tie_tol) for v in pt["gain_h5_b_vs_m0_min"]]
    pt["status_h5_a_vs_h5_b"] = [classify_gain(v, tol=tie_tol) for v in pt["gain_h5_a_vs_h5_b_min"]]

    if e1 is not None:
        pt["gain_e1_vs_h4_min"] = pt["h4_mae"] - pt["e1_mae"]
        pt["gain_e1_vs_m0_min"] = pt["m0_mae"] - pt["e1_mae"]
        pt["status_e1_vs_h4"] = [classify_gain(v, tol=tie_tol) for v in pt["gain_e1_vs_h4_min"]]
        pt["status_e1_vs_m0"] = [classify_gain(v, tol=tie_tol) for v in pt["gain_e1_vs_m0_min"]]

    # Build regressions.csv (cohort summaries + largest gains & losses with denominators)
    reg_rows: list[dict[str, Any]] = []
    summary_dict: dict[str, Any] = {}

    comparisons: list[tuple[str, str, str, str, str | None]] = [
        ("H4_vs_M0", "m0_mae", "h4_mae", "status_h4_vs_m0", None),
        ("H5-A_vs_H4", "h4_mae", "h5_a_mae", "status_h5_a_vs_h4", "status_h5_a_vs_m0"),
        ("H5-B_vs_H4", "h4_mae", "h5_b_mae", "status_h5_b_vs_h4", "status_h5_b_vs_m0"),
        ("H5-A_vs_M0", "m0_mae", "h5_a_mae", "status_h5_a_vs_m0", "status_h5_a_vs_m0"),
        ("H5-B_vs_M0", "m0_mae", "h5_b_mae", "status_h5_b_vs_m0", "status_h5_b_vs_m0"),
        ("H5-A_vs_H5-B", "h5_b_mae", "h5_a_mae", "status_h5_a_vs_h5_b", None),
    ]
    if e1 is not None:
        comparisons.append(("E1_vs_H4", "h4_mae", "e1_mae", "status_e1_vs_h4", "status_e1_vs_m0"))

    cohorts: list[tuple[str, pd.DataFrame]] = [
        ("all_services", pt),
        ("ge_10_journeys", pt.loc[pt["ge_10_journeys"]].copy()),
    ]

    for comp_name, ref_col, cand_col, status_col, m0_status_col in comparisons:
        summary_dict[comp_name] = {}
        for cohort_name, cdf in cohorts:
            total = int(len(cdf))
            improved = int((cdf[status_col] == "improved").sum())
            tied = int((cdf[status_col] == "tied").sum())
            worse = int((cdf[status_col] == "worse").sum())

            h4_worse_m0 = int((cdf["status_h4_vs_m0"] == "worse").sum())
            cand_worse_m0: int | None = None
            recoveries_vs_m0: int | None = None
            new_losses_vs_m0: int | None = None
            persisting_losses_vs_m0: int | None = None

            if m0_status_col is not None:
                h4_bad = cdf["status_h4_vs_m0"] == "worse"
                cand_bad = cdf[m0_status_col] == "worse"
                cand_worse_m0 = int(cand_bad.sum())
                recoveries_vs_m0 = int((h4_bad & ~cand_bad).sum())
                new_losses_vs_m0 = int((~h4_bad & cand_bad).sum())
                persisting_losses_vs_m0 = int((h4_bad & cand_bad).sum())

            summary_entry = {
                "total_services": total,
                "improved_services": improved,
                "tied_services": tied,
                "worse_services": worse,
                "h4_worse_than_m0": h4_worse_m0,
                "cand_worse_than_m0": cand_worse_m0,
                "recoveries_vs_m0": recoveries_vs_m0,
                "new_losses_vs_m0": new_losses_vs_m0,
                "persisting_losses_vs_m0": persisting_losses_vs_m0,
            }
            summary_dict[comp_name][cohort_name] = summary_entry

            reg_rows.append(
                {
                    "section": "cohort_summary",
                    "comparison": comp_name,
                    "cohort": cohort_name,
                    **summary_entry,
                    "rank_in_section": None,
                    "train_no": None,
                    "pairs": int(cdf["pairs"].sum()) if total > 0 else 0,
                    "journeys": int(cdf["journeys"].sum()) if total > 0 else 0,
                    "ref_mae": None,
                    "cand_mae": None,
                    "gain_min": None,
                    "gain_sec": None,
                    "gain_pct": None,
                }
            )

            # Top 10 largest gains and top 10 largest losses with denominators for key comparisons
            if comp_name in {"H5-A_vs_H4", "H5-B_vs_H4", "H5-A_vs_H5-B"} and total > 0:
                work = cdf.copy()
                work["_gain"] = work[ref_col] - work[cand_col]
                top_gains = work.sort_values(
                    by=["_gain", "pairs", "train_no"], ascending=[False, False, True]
                ).head(10)
                for r_idx, (_, r) in enumerate(top_gains.iterrows(), start=1):
                    g_min, g_sec, g_pct = compute_gain(float(r[ref_col]), float(r[cand_col]))
                    reg_rows.append(
                        {
                            "section": "largest_gain",
                            "comparison": comp_name,
                            "cohort": cohort_name,
                            "total_services": total,
                            "improved_services": None,
                            "tied_services": None,
                            "worse_services": None,
                            "h4_worse_than_m0": None,
                            "cand_worse_than_m0": None,
                            "recoveries_vs_m0": None,
                            "new_losses_vs_m0": None,
                            "persisting_losses_vs_m0": None,
                            "rank_in_section": r_idx,
                            "train_no": str(r["train_no"]),
                            "pairs": int(r["pairs"]),
                            "journeys": int(r["journeys"]),
                            "ref_mae": float(r[ref_col]),
                            "cand_mae": float(r[cand_col]),
                            "gain_min": g_min,
                            "gain_sec": g_sec,
                            "gain_pct": g_pct,
                        }
                    )

                top_losses = work.sort_values(
                    by=["_gain", "pairs", "train_no"], ascending=[True, False, True]
                ).head(10)
                for r_idx, (_, r) in enumerate(top_losses.iterrows(), start=1):
                    g_min, g_sec, g_pct = compute_gain(float(r[ref_col]), float(r[cand_col]))
                    reg_rows.append(
                        {
                            "section": "largest_loss",
                            "comparison": comp_name,
                            "cohort": cohort_name,
                            "total_services": total,
                            "improved_services": None,
                            "tied_services": None,
                            "worse_services": None,
                            "h4_worse_than_m0": None,
                            "cand_worse_than_m0": None,
                            "recoveries_vs_m0": None,
                            "new_losses_vs_m0": None,
                            "persisting_losses_vs_m0": None,
                            "rank_in_section": r_idx,
                            "train_no": str(r["train_no"]),
                            "pairs": int(r["pairs"]),
                            "journeys": int(r["journeys"]),
                            "ref_mae": float(r[ref_col]),
                            "cand_mae": float(r[cand_col]),
                            "gain_min": g_min,
                            "gain_sec": g_sec,
                            "gain_pct": g_pct,
                        }
                    )

    reg_df = pd.DataFrame(reg_rows)
    return pt, reg_df, summary_dict


def compute_activation_diagnostics(
    *,
    actual: np.ndarray,
    h4: np.ndarray,
    h5_a: np.ndarray,
    h5_b: np.ndarray,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    fog_a: pd.Series,
    fog_b: pd.Series,
    tie_tol: float = TIE_TOL,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Separate weather activation (mask > 0) from numerical change (|h5 - h4| > 1e-8) and verify fallback parity."""
    n = int(actual.size)
    ae_h4 = np.abs(actual - h4)
    rows: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}

    for model_name, h5_pred, mask_arr, fog_series in (
        ("H5-A", h5_a, mask_a, fog_a),
        ("H5-B", h5_b, mask_b, fog_b),
    ):
        diff = h5_pred - h4
        abs_diff = np.abs(diff)
        ae_h5 = np.abs(actual - h5_pred)
        delta_gain = ae_h4 - ae_h5

        fog_missing = fog_series.isna().to_numpy(dtype=bool)
        is_fallback = mask_arr == 0
        is_active = mask_arr > 0
        is_changed = abs_diff > tie_tol
        is_active_unchanged = is_active & (~is_changed)
        is_active_changed = is_active & is_changed
        fallback_violations = int(np.count_nonzero(is_fallback & is_changed))
        missing_mask_violations = int(np.count_nonzero(fog_missing & is_active))
        fallback_max_diff = float(np.max(abs_diff[is_fallback])) if np.any(is_fallback) else 0.0
        missing_max_diff = float(np.max(abs_diff[fog_missing])) if np.any(fog_missing) else 0.0

        summary[model_name] = {
            "total_pairs": n,
            "weather_available_pairs": int(np.count_nonzero(~fog_missing)),
            "weather_missing_pairs": int(np.count_nonzero(fog_missing)),
            "fallback_mask_0_pairs": int(np.count_nonzero(is_fallback)),
            "active_mask_gt_0_pairs": int(np.count_nonzero(is_active)),
            "active_rate": float(np.mean(is_active)),
            "active_unchanged_pairs": int(np.count_nonzero(is_active_unchanged)),
            "active_changed_pairs": int(np.count_nonzero(is_active_changed)),
            "changed_rate": float(np.mean(is_changed)),
            "fallback_parity_violations": fallback_violations,
            "fallback_max_abs_diff": fallback_max_diff,
            "missing_weather_mask_violations": missing_mask_violations,
            "missing_weather_max_abs_diff": missing_max_diff,
        }

        def _append_slice(section: str, label: str, sel: np.ndarray) -> None:
            cnt = int(np.count_nonzero(sel))
            if cnt == 0:
                rows.append(
                    {
                        "model": model_name,
                        "section": section,
                        "category": label,
                        "pairs": 0,
                        "pair_share": 0.0,
                        "mean_abs_pred_diff": None,
                        "p50_abs_pred_diff": None,
                        "p90_abs_pred_diff": None,
                        "p95_abs_pred_diff": None,
                        "max_abs_pred_diff": None,
                        "mean_signed_pred_diff": None,
                        "h4_mae": None,
                        "h5_mae": None,
                        "gain_vs_h4_min": None,
                        "gain_vs_h4_sec": None,
                        "contribution_to_overall_gain_min": 0.0,
                    }
                )
                return
            ad = abs_diff[sel]
            q50, q90, q95 = np.quantile(ad, [0.50, 0.90, 0.95], method="linear")
            h4_m = float(np.mean(ae_h4[sel]))
            h5_m = float(np.mean(ae_h5[sel]))
            g_min = h4_m - h5_m
            rows.append(
                {
                    "model": model_name,
                    "section": section,
                    "category": label,
                    "pairs": cnt,
                    "pair_share": float(cnt / n),
                    "mean_abs_pred_diff": float(np.mean(ad)),
                    "p50_abs_pred_diff": float(q50),
                    "p90_abs_pred_diff": float(q90),
                    "p95_abs_pred_diff": float(q95),
                    "max_abs_pred_diff": float(np.max(ad)),
                    "mean_signed_pred_diff": float(np.mean(diff[sel])),
                    "h4_mae": h4_m,
                    "h5_mae": h5_m,
                    "gain_vs_h4_min": g_min,
                    "gain_vs_h4_sec": g_min * 60.0,
                    "contribution_to_overall_gain_min": float(np.sum(delta_gain[sel]) / n),
                }
            )

        _append_slice("status", "fallback_mask_0", is_fallback)
        _append_slice("status", "active_unchanged_abs_le_1e-8", is_active_unchanged)
        _append_slice("status", "active_changed_abs_gt_1e-8", is_active_changed)
        _append_slice("eligibility", "weather_missing", fog_missing)
        _append_slice("eligibility", "weather_available_fallback", (~fog_missing) & is_fallback)
        _append_slice("eligibility", "weather_available_active", (~fog_missing) & is_active)

        # Per-level bit activation (bits 0..4 correspond to L5, L4, L3, L2, L1)
        for bit_idx, level_name in LEVEL_BITS:
            sel = (mask_arr & (1 << bit_idx)) != 0
            _append_slice("level_bit", f"bit_{bit_idx}_{level_name}", sel)

        # Exact bitmask counts for every observed mask in 0..31
        present_masks = np.unique(mask_arr)
        for mv in present_masks:
            mv_int = int(mv)
            active_levels = [lvl for b, lvl in LEVEL_BITS if (mv_int & (1 << b)) != 0]
            lbl = f"mask_{mv_int:02d}_" + ("+".join(active_levels) if active_levels else "NONE")
            _append_slice("bitmask", lbl, mask_arr == mv_int)

    return pd.DataFrame(rows), summary


def compute_daily_sensitivity(
    *,
    actual: np.ndarray,
    m0: np.ndarray,
    h4: np.ndarray,
    h5_a: np.ndarray,
    h5_b: np.ndarray,
    fog_a: pd.Series,
    fog_b: pd.Series,
    journey_ids: np.ndarray,
    train_nos: np.ndarray,
    pred_dates: np.ndarray,
    e1: np.ndarray | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute per-IST-prediction-date gains and leave-one-day-out (LODO) sensitivity."""
    ae_m0 = np.abs(actual - m0)
    ae_h4 = np.abs(actual - h4)
    ae_a = np.abs(actual - h5_a)
    ae_b = np.abs(actual - h5_b)

    fog_a_pos = (fog_a.fillna(-1).to_numpy(dtype=np.int16) == 1).astype(np.float64)
    fog_b_pos = (fog_b.fillna(-1).to_numpy(dtype=np.int16) > 0).astype(np.float64)

    data: dict[str, Any] = {
        "pred_date_ist": pred_dates,
        "journey_id": journey_ids,
        "train_no": train_nos,
        "ae_m0": ae_m0,
        "ae_h4": ae_h4,
        "ae_a": ae_a,
        "ae_b": ae_b,
        "fog_a_pos": fog_a_pos,
        "fog_b_pos": fog_b_pos,
    }
    if e1 is not None:
        data["ae_e1"] = np.abs(actual - e1)

    df = pd.DataFrame(data)
    agg_spec: dict[str, tuple[str, str]] = {
        "pairs": ("ae_h4", "size"),
        "journeys": ("journey_id", "nunique"),
        "trains": ("train_no", "nunique"),
        "sum_ae_m0": ("ae_m0", "sum"),
        "sum_ae_h4": ("ae_h4", "sum"),
        "sum_ae_h5_a": ("ae_a", "sum"),
        "sum_ae_h5_b": ("ae_b", "sum"),
        "fog_a_pos_rate": ("fog_a_pos", "mean"),
        "fog_b_pos_rate": ("fog_b_pos", "mean"),
    }
    if e1 is not None:
        agg_spec["sum_ae_e1"] = ("ae_e1", "sum")

    daily = df.groupby("pred_date_ist", sort=True).agg(**agg_spec).reset_index()
    total_pairs = int(daily["pairs"].sum())
    total_h4 = float(daily["sum_ae_h4"].sum())
    total_a = float(daily["sum_ae_h5_a"].sum())
    total_b = float(daily["sum_ae_h5_b"].sum())

    daily["m0_mae"] = daily["sum_ae_m0"] / daily["pairs"]
    daily["h4_mae"] = daily["sum_ae_h4"] / daily["pairs"]
    daily["h5_a_mae"] = daily["sum_ae_h5_a"] / daily["pairs"]
    daily["h5_b_mae"] = daily["sum_ae_h5_b"] / daily["pairs"]
    if e1 is not None:
        daily["e1_mae"] = daily["sum_ae_e1"] / daily["pairs"]

    daily["gain_h5_a_vs_h4_min"] = daily["h4_mae"] - daily["h5_a_mae"]
    daily["gain_h5_a_vs_h4_sec"] = daily["gain_h5_a_vs_h4_min"] * 60.0
    daily["gain_h5_b_vs_h4_min"] = daily["h4_mae"] - daily["h5_b_mae"]
    daily["gain_h5_b_vs_h4_sec"] = daily["gain_h5_b_vs_h4_min"] * 60.0
    daily["gain_h5_a_vs_h5_b_min"] = daily["h5_b_mae"] - daily["h5_a_mae"]
    daily["contribution_h5_a_min"] = (daily["sum_ae_h4"] - daily["sum_ae_h5_a"]) / float(total_pairs)
    daily["contribution_h5_b_min"] = (daily["sum_ae_h4"] - daily["sum_ae_h5_b"]) / float(total_pairs)

    # Leave-one-day-out sensitivity
    lodo_pairs = total_pairs - daily["pairs"]
    has_lodo = lodo_pairs > 0
    daily["lodo_pairs"] = lodo_pairs
    daily["lodo_gain_h5_a_vs_h4_min"] = np.where(
        has_lodo,
        ((total_h4 - daily["sum_ae_h4"]) - (total_a - daily["sum_ae_h5_a"])) / np.where(has_lodo, lodo_pairs, 1),
        np.nan,
    )
    daily["lodo_gain_h5_a_vs_h4_sec"] = daily["lodo_gain_h5_a_vs_h4_min"] * 60.0
    daily["lodo_gain_h5_b_vs_h4_min"] = np.where(
        has_lodo,
        ((total_h4 - daily["sum_ae_h4"]) - (total_b - daily["sum_ae_h5_b"])) / np.where(has_lodo, lodo_pairs, 1),
        np.nan,
    )
    daily["lodo_gain_h5_b_vs_h4_sec"] = daily["lodo_gain_h5_b_vs_h4_min"] * 60.0
    daily["lodo_gain_h5_a_vs_h5_b_min"] = np.where(
        has_lodo,
        ((total_b - daily["sum_ae_h5_b"]) - (total_a - daily["sum_ae_h5_a"])) / np.where(has_lodo, lodo_pairs, 1),
        np.nan,
    )

    valid_lodo = daily.loc[has_lodo]
    summary = {
        "distinct_dates": int(len(daily)),
        "days_h5_a_positive": int((daily["gain_h5_a_vs_h4_min"] > TIE_TOL).sum()),
        "days_h5_a_negative": int((daily["gain_h5_a_vs_h4_min"] < -TIE_TOL).sum()),
        "days_h5_b_positive": int((daily["gain_h5_b_vs_h4_min"] > TIE_TOL).sum()),
        "days_h5_b_negative": int((daily["gain_h5_b_vs_h4_min"] < -TIE_TOL).sum()),
        "days_h5_a_beats_h5_b": int((daily["gain_h5_a_vs_h5_b_min"] > TIE_TOL).sum()),
        "lodo_h5_a_min_gain_sec": float(valid_lodo["lodo_gain_h5_a_vs_h4_sec"].min()) if len(valid_lodo) > 0 else None,
        "lodo_h5_a_max_gain_sec": float(valid_lodo["lodo_gain_h5_a_vs_h4_sec"].max()) if len(valid_lodo) > 0 else None,
        "lodo_h5_b_min_gain_sec": float(valid_lodo["lodo_gain_h5_b_vs_h4_sec"].min()) if len(valid_lodo) > 0 else None,
        "lodo_h5_b_max_gain_sec": float(valid_lodo["lodo_gain_h5_b_vs_h4_sec"].max()) if len(valid_lodo) > 0 else None,
        "best_day_h5_a": str(daily.loc[daily["gain_h5_a_vs_h4_min"].idxmax(), "pred_date_ist"]) if len(daily) > 0 else None,
        "worst_day_h5_a": str(daily.loc[daily["gain_h5_a_vs_h4_min"].idxmin(), "pred_date_ist"]) if len(daily) > 0 else None,
        "best_day_h5_b": str(daily.loc[daily["gain_h5_b_vs_h4_min"].idxmax(), "pred_date_ist"]) if len(daily) > 0 else None,
        "worst_day_h5_b": str(daily.loc[daily["gain_h5_b_vs_h4_min"].idxmin(), "pred_date_ist"]) if len(daily) > 0 else None,
    }
    return daily, summary
