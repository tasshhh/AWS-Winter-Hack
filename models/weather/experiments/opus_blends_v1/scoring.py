"""Arithmetic blending, early-window selection locking, late/full scoring, attribution, slices, and bootstrap."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from gates import (
    ALPHAS,
    GateError,
    IDENTITY_TOL,
    RECONCILIATION_TOL,
    TIE_TOL,
    ensure_json_finite,
    write_json_strict,
)

BOOTSTRAP_REPLICATES = 1_000
BOOTSTRAP_SEED = 42
BOOTSTRAP_BATCH_SIZE = 100


def format_alpha(alpha: float) -> str:
    return f"{float(alpha):.2f}"


def make_candidate_id(reference: str, weather: str | None, alpha: float) -> str:
    if abs(float(alpha)) <= 1e-15 or weather is None:
        return reference
    return f"{reference}/{weather}/{format_alpha(alpha)}"


def blend_predictions(ref_pred: np.ndarray, weather_pred: np.ndarray, alpha: float) -> np.ndarray:
    """Compute P = B + alpha * (W - B) in float64 with exact endpoint identities."""
    b = np.asarray(ref_pred, dtype=np.float64)
    w = np.asarray(weather_pred, dtype=np.float64)
    a = float(alpha)
    if a == 0.0:
        return b.copy()
    if a == 1.0:
        return w.copy()
    return b + a * (w - b)


def compute_e1_control(e1_pred: np.ndarray, h4_pred: np.ndarray, alpha: float) -> np.ndarray:
    """Compute control C = E1 + alpha * (H4 - E1) to isolate non-weather H4/G1 reweighting."""
    return blend_predictions(e1_pred, h4_pred, alpha)


def encode_groups(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    codes, uniques = pd.factorize(values, sort=True)
    codes = codes.astype(np.int64, copy=False)
    if np.any(codes < 0):
        raise GateError("Grouping key contains missing values")
    counts = np.bincount(codes, minlength=len(uniques)).astype(np.int64)
    return codes, np.asarray(uniques), counts


def compute_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
    journey_codes: np.ndarray,
    journey_counts: np.ndarray,
    train_codes: np.ndarray,
    train_counts: np.ndarray,
) -> dict[str, Any]:
    """Compute pair, journey, train MAE, RMSE, bias, P90/P99 AE, and strict underprediction >15/>30/>60."""
    n = int(actual.size)
    if n == 0:
        raise GateError("Cannot compute metrics on empty slice")
    r = actual - predicted  # positive = arrived later than predicted (underprediction)
    ae = np.abs(r)

    sum_ae = float(np.sum(ae))
    pair_mae = sum_ae / n
    rmse = float(math.sqrt(float(np.mean(r * r))))
    bias = float(np.mean(r))
    p90, p99 = np.quantile(ae, [0.90, 0.99], method="linear")

    j_sums = np.bincount(journey_codes, weights=ae, minlength=journey_counts.size)
    journey_mae = float(np.mean(j_sums / journey_counts))

    t_sums = np.bincount(train_codes, weights=ae, minlength=train_counts.size)
    train_mae = float(np.mean(t_sums / train_counts))

    gt15_cnt = int(np.count_nonzero(r > 15.0))
    gt30_cnt = int(np.count_nonzero(r > 30.0))
    gt60_cnt = int(np.count_nonzero(r > 60.0))

    return {
        "pair_count": n,
        "journey_count": int(journey_counts.size),
        "train_count": int(train_counts.size),
        "pair_mae": pair_mae,
        "journey_mae": journey_mae,
        "train_mae": train_mae,
        "rmse": rmse,
        "bias": bias,
        "p90_ae": float(p90),
        "p99_ae": float(p99),
        "underpred_gt_15_count": gt15_cnt,
        "underpred_gt_15_rate": gt15_cnt / n,
        "underpred_gt_30_count": gt30_cnt,
        "underpred_gt_30_rate": gt30_cnt / n,
        "underpred_gt_60_count": gt60_cnt,
        "underpred_gt_60_rate": gt60_cnt / n,
        "sum_abs_err": sum_ae,
    }


def _add_gain_fields(
    cand_m: Mapping[str, Any],
    ref_m: Mapping[str, Any],
    prefix: str,
) -> dict[str, Any]:
    g_min = float(ref_m["pair_mae"]) - float(cand_m["pair_mae"])
    g_sec = g_min * 60.0
    g_pct = None if float(ref_m["pair_mae"]) == 0.0 else 100.0 * g_min / float(ref_m["pair_mae"])
    gj_min = float(ref_m["journey_mae"]) - float(cand_m["journey_mae"])
    gt_min = float(ref_m["train_mae"]) - float(cand_m["train_mae"])
    # Percentage-point change in >30 underprediction rate: candidate - reference (negative = improvement)
    u30_diff_pp = 100.0 * (float(cand_m["underpred_gt_30_rate"]) - float(ref_m["underpred_gt_30_rate"]))
    u30_diff_cnt = int(cand_m["underpred_gt_30_count"]) - int(ref_m["underpred_gt_30_count"])
    u15_diff_pp = 100.0 * (float(cand_m["underpred_gt_15_rate"]) - float(ref_m["underpred_gt_15_rate"]))
    u60_diff_pp = 100.0 * (float(cand_m["underpred_gt_60_rate"]) - float(ref_m["underpred_gt_60_rate"]))
    return {
        f"gain_vs_{prefix}_min": g_min,
        f"gain_vs_{prefix}_sec": g_sec,
        f"gain_vs_{prefix}_pct": g_pct,
        f"journey_gain_vs_{prefix}_min": gj_min,
        f"journey_gain_vs_{prefix}_sec": gj_min * 60.0,
        f"train_gain_vs_{prefix}_min": gt_min,
        f"train_gain_vs_{prefix}_sec": gt_min * 60.0,
        f"underpred_gt_15_diff_vs_{prefix}_pp": u15_diff_pp,
        f"underpred_gt_30_diff_vs_{prefix}_pp": u30_diff_pp,
        f"underpred_gt_30_diff_vs_{prefix}_count": u30_diff_cnt,
        f"underpred_gt_60_diff_vs_{prefix}_pp": u60_diff_pp,
    }


def _evaluate_grid_for_window(
    *,
    window_name: str,
    actual: np.ndarray,
    references: Mapping[str, np.ndarray],
    weather_preds: Mapping[str, np.ndarray],
    available_weather: Sequence[str],
    journey_ids: np.ndarray,
    train_nos: np.ndarray,
    alphas: Sequence[float] = ALPHAS,
) -> list[dict[str, Any]]:
    """Score the predeclared grid for a single window, processing one prediction vector at a time."""
    j_codes, _, j_counts = encode_groups(journey_ids)
    t_codes, _, t_counts = encode_groups(train_nos)

    ref_metrics: dict[str, dict[str, Any]] = {}
    for ref_name, ref_vec in references.items():
        ref_metrics[ref_name] = compute_metrics(actual, ref_vec, j_codes, j_counts, t_codes, t_counts)
    h4_m = ref_metrics["H4"]

    rows: list[dict[str, Any]] = []
    for ref_name, ref_vec in references.items():
        own_m = ref_metrics[ref_name]
        # Canonical alpha=0 row
        base_row = {
            "window": window_name,
            "reference": ref_name,
            "weather_variant": "none",
            "alpha": 0.0,
            "candidate_id": make_candidate_id(ref_name, None, 0.0),
            "is_reference_baseline": True,
            **own_m,
            **_add_gain_fields(own_m, own_m, "own_ref"),
            **_add_gain_fields(own_m, h4_m, "h4"),
        }
        rows.append(base_row)

        for w_name in available_weather:
            w_vec = weather_preds[w_name]
            for alpha in alphas:
                if alpha == 0.0:
                    continue
                pred_vec = blend_predictions(ref_vec, w_vec, alpha)
                m = compute_metrics(actual, pred_vec, j_codes, j_counts, t_codes, t_counts)
                del pred_vec
                rows.append(
                    {
                        "window": window_name,
                        "reference": ref_name,
                        "weather_variant": w_name,
                        "alpha": float(alpha),
                        "candidate_id": make_candidate_id(ref_name, w_name, alpha),
                        "is_reference_baseline": False,
                        **m,
                        **_add_gain_fields(m, own_m, "own_ref"),
                        **_add_gain_fields(m, h4_m, "h4"),
                    }
                )
    return rows


def select_locked_winner(
    early_rows_for_ref: Sequence[Mapping[str, Any]],
    *,
    tie_tol: float = TIE_TOL,
) -> dict[str, Any]:
    """Select single winner minimising Jan 1-7 pair MAE; ties within tie_tol favour smaller alpha, then H5-A."""
    if not early_rows_for_ref:
        raise GateError("No early-window candidates provided for selection")
    min_mae = min(float(r["pair_mae"]) for r in early_rows_for_ref)
    variant_rank = {"none": 0, "H5-A": 1, "H5-B": 2}
    tied_best = [r for r in early_rows_for_ref if float(r["pair_mae"]) <= min_mae + tie_tol]
    tied_best.sort(
        key=lambda r: (
            float(r["alpha"]),
            variant_rank.get(str(r["weather_variant"]), 99),
            float(r["pair_mae"]),
        )
    )
    winner = dict(tied_best[0])
    # Canonicalise alpha=0 to the reference
    if abs(float(winner["alpha"])) <= 1e-15:
        winner["weather_variant"] = "none"
        winner["alpha"] = 0.0
        winner["candidate_id"] = str(winner["reference"])
    return {
        "reference": str(winner["reference"]),
        "selected_id": str(winner["candidate_id"]),
        "weather_variant": str(winner["weather_variant"]),
        "alpha": float(winner["alpha"]),
        "early_pair_mae": float(winner["pair_mae"]),
        "early_gain_vs_own_ref_min": float(winner["gain_vs_own_ref_min"]),
        "early_gain_vs_own_ref_sec": float(winner["gain_vs_own_ref_sec"]),
        "min_early_pair_mae_in_family": float(min_mae),
        "tied_within_tol_candidates": [str(r["candidate_id"]) for r in tied_best],
        "early_pair_count": int(winner["pair_count"]),
        "early_journey_count": int(winner["journey_count"]),
        "early_train_count": int(winner["train_count"]),
    }


def run_early_selection_and_lock(
    *,
    staging_dir: Path,
    early_actual: np.ndarray,
    early_references: Mapping[str, np.ndarray],
    early_weather_preds: Mapping[str, np.ndarray],
    available_weather: Sequence[str],
    early_journey_ids: np.ndarray,
    early_train_nos: np.ndarray,
    config_payload: Mapping[str, Any],
    chronological_summary: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any], Path]:
    """Compute ONLY Jan 1-7 early metrics, lock selections, and write selection.json BEFORE late scoring."""
    early_rows = _evaluate_grid_for_window(
        window_name="early_jan1_7",
        actual=early_actual,
        references=early_references,
        weather_preds=early_weather_preds,
        available_weather=available_weather,
        journey_ids=early_journey_ids,
        train_nos=early_train_nos,
    )

    config_json = json.dumps(ensure_json_finite(dict(config_payload)), sort_keys=True, separators=(",", ":"))
    config_hash = hashlib.sha256(config_json.encode("utf-8")).hexdigest()

    decisions: dict[str, Any] = {}
    for ref_name in early_references.keys():
        ref_rows = [r for r in early_rows if r["reference"] == ref_name]
        decisions[ref_name] = select_locked_winner(ref_rows, tie_tol=TIE_TOL)

    selection_payload = {
        "locked_before_late_evaluation": True,
        "selection_window": "early_jan1_7",
        "selection_rule": {
            "objective": "minimise_early_jan1_7_pair_mae",
            "tie_tolerance_min": TIE_TOL,
            "tie_break_order": ["smaller_alpha", "H5-A_before_H5-B"],
            "alpha_zero_canonicalised_to_reference": True,
        },
        "config_hash": config_hash,
        "grid_alphas": list(ALPHAS),
        "available_weather_variants": list(available_weather),
        "references_evaluated": list(early_references.keys()),
        "chronological_counts": {
            "early_pairs": chronological_summary["early_pairs"],
            "early_journeys": chronological_summary["early_journeys"],
            "late_pairs": chronological_summary["late_pairs"],
            "late_journeys": chronological_summary["late_journeys"],
            "excluded_pairs": chronological_summary["excluded_pairs"],
            "excluded_journeys": chronological_summary["excluded_journeys"],
        },
        "decisions": decisions,
    }
    selection_path = Path(staging_dir) / "selection.json"
    write_json_strict(selection_path, selection_payload)
    return early_rows, selection_payload, selection_path


def compute_late_and_full_grid(
    *,
    selection_path: Path,
    selection_payload: Mapping[str, Any],
    early_rows: Sequence[Mapping[str, Any]],
    late_actual: np.ndarray,
    late_references: Mapping[str, np.ndarray],
    late_weather_preds: Mapping[str, np.ndarray],
    full_actual: np.ndarray,
    full_references: Mapping[str, np.ndarray],
    full_weather_preds: Mapping[str, np.ndarray],
    available_weather: Sequence[str],
    late_journey_ids: np.ndarray,
    late_train_nos: np.ndarray,
    full_journey_ids: np.ndarray,
    full_train_nos: np.ndarray,
) -> pd.DataFrame:
    """Compute late and full-window grid ONLY after selection.json has been persisted."""
    if not Path(selection_path).is_file():
        raise GateError("Protocol violation: selection.json must be written before computing late/full grid")

    late_rows = _evaluate_grid_for_window(
        window_name="late_jan8_15",
        actual=late_actual,
        references=late_references,
        weather_preds=late_weather_preds,
        available_weather=available_weather,
        journey_ids=late_journey_ids,
        train_nos=late_train_nos,
    )
    full_rows = _evaluate_grid_for_window(
        window_name="full_jan1_15",
        actual=full_actual,
        references=full_references,
        weather_preds=full_weather_preds,
        available_weather=available_weather,
        journey_ids=full_journey_ids,
        train_nos=full_train_nos,
    )

    locked_ids = {
        ref_name: dec["selected_id"]
        for ref_name, dec in selection_payload["decisions"].items()
    }

    all_rows = list(early_rows) + late_rows + full_rows
    df = pd.DataFrame(all_rows)
    df["is_locked_choice"] = [
        locked_ids.get(ref) == cid for ref, cid in zip(df["reference"], df["candidate_id"])
    ]

    # Mark post-hoc best within each (window, reference) clearly so locked vs post-hoc is unambiguous
    post_hoc_flags = np.zeros(len(df), dtype=bool)
    for (win, ref), grp in df.groupby(["window", "reference"], sort=False):
        best = select_locked_winner(grp.to_dict("records"), tie_tol=TIE_TOL)
        match_idx = grp.index[grp["candidate_id"] == best["selected_id"]]
        post_hoc_flags[match_idx] = True
    df["is_window_post_hoc_best"] = post_hoc_flags
    return df


def _resolve_locked_pred(
    decision: Mapping[str, Any],
    references: Mapping[str, np.ndarray],
    weather_preds: Mapping[str, np.ndarray],
) -> np.ndarray:
    ref_name = str(decision["reference"])
    w_name = str(decision["weather_variant"])
    alpha = float(decision["alpha"])
    if alpha == 0.0 or w_name == "none":
        return references[ref_name].copy()
    return blend_predictions(references[ref_name], weather_preds[w_name], alpha)


def compute_locked_comparisons_and_attribution(
    *,
    selection_payload: Mapping[str, Any],
    window_data: Mapping[str, dict[str, Any]],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build locked_comparisons.csv and verify E1 control identity + H4 inactive-mask invariance."""
    decisions = selection_payload["decisions"]
    rows: list[dict[str, Any]] = []
    attribution_audit: dict[str, Any] = {}

    for win_name in ("early_jan1_7", "late_jan8_15", "full_jan1_15"):
        wd = window_data[win_name]
        actual = wd["actual"]
        refs = wd["references"]
        w_preds = wd["weather_preds"]
        w_masks = wd["weather_masks"]
        j_codes, _, j_counts = encode_groups(wd["journey_id"])
        t_codes, _, t_counts = encode_groups(wd["train_no"])

        ref_m = {
            k: compute_metrics(actual, v, j_codes, j_counts, t_codes, t_counts)
            for k, v in refs.items()
        }
        h4_m = ref_m["H4"]

        for ref_name, dec in decisions.items():
            cand_pred = _resolve_locked_pred(dec, refs, w_preds)
            cand_m = compute_metrics(actual, cand_pred, j_codes, j_counts, t_codes, t_counts)
            w_name = str(dec["weather_variant"])
            alpha = float(dec["alpha"])

            # For H4: verify inactive mask leaves blend unchanged
            if ref_name == "H4" and w_name != "none":
                zero_m = w_masks[w_name] == 0
                max_zero_diff = (
                    float(np.max(np.abs(cand_pred[zero_m] - refs["H4"][zero_m])))
                    if int(np.count_nonzero(zero_m)) > 0
                    else 0.0
                )
                if max_zero_diff > IDENTITY_TOL:
                    raise GateError(
                        f"H4 inactive-mask invariance failed on {win_name}: max diff = {max_zero_diff:.3e}"
                    )
                if win_name == "late_jan8_15":
                    attribution_audit["h4_inactive_mask_check"] = {
                        "weather_variant": w_name,
                        "inactive_rows": int(np.count_nonzero(zero_m)),
                        "max_abs_diff_vs_h4": max_zero_diff,
                        "passed": True,
                    }

            rows.append(
                {
                    "window": win_name,
                    "family": ref_name,
                    "comparison_type": "locked_vs_own_reference",
                    "candidate_id": dec["selected_id"],
                    "reference_id": ref_name,
                    "weather_variant": w_name,
                    "alpha": alpha,
                    **cand_m,
                    "reference_pair_mae": ref_m[ref_name]["pair_mae"],
                    "reference_journey_mae": ref_m[ref_name]["journey_mae"],
                    "reference_train_mae": ref_m[ref_name]["train_mae"],
                    "reference_underpred_gt_30_rate": ref_m[ref_name]["underpred_gt_30_rate"],
                    "reference_underpred_gt_30_count": ref_m[ref_name]["underpred_gt_30_count"],
                    **_add_gain_fields(cand_m, ref_m[ref_name], "ref"),
                    **_add_gain_fields(cand_m, h4_m, "h4"),
                }
            )

            # Critical attribution control C = E1 + alpha * (H4 - E1) for E1 family
            if ref_name == "E1":
                ctrl_pred = compute_e1_control(refs["E1"], refs["H4"], alpha)
                # Algebraic identity verification: P - C == alpha * (W - H4)
                if w_name != "none":
                    expected_diff = alpha * (w_preds[w_name] - refs["H4"])
                else:
                    expected_diff = np.zeros_like(cand_pred)
                identity_max_err = float(np.max(np.abs((cand_pred - ctrl_pred) - expected_diff)))
                if identity_max_err > 1e-9:
                    raise GateError(
                        f"E1 control identity P - C == alpha*(W - H4) failed on {win_name}: {identity_max_err:.3e}"
                    )

                ctrl_m = compute_metrics(actual, ctrl_pred, j_codes, j_counts, t_codes, t_counts)
                ctrl_gains = _add_gain_fields(cand_m, ctrl_m, "ref")
                rows.append(
                    {
                        "window": win_name,
                        "family": "E1",
                        "comparison_type": "locked_vs_e1_control_C",
                        "candidate_id": dec["selected_id"],
                        "reference_id": f"E1_control_C(alpha={format_alpha(alpha)})",
                        "weather_variant": w_name,
                        "alpha": alpha,
                        **cand_m,
                        "reference_pair_mae": ctrl_m["pair_mae"],
                        "reference_journey_mae": ctrl_m["journey_mae"],
                        "reference_train_mae": ctrl_m["train_mae"],
                        "reference_underpred_gt_30_rate": ctrl_m["underpred_gt_30_rate"],
                        "reference_underpred_gt_30_count": ctrl_m["underpred_gt_30_count"],
                        **ctrl_gains,
                        **_add_gain_fields(cand_m, h4_m, "h4"),
                    }
                )
                # Also record control C vs E1 so reader sees the pure non-weather reweighting effect
                rows.append(
                    {
                        "window": win_name,
                        "family": "E1",
                        "comparison_type": "e1_control_C_vs_E1",
                        "candidate_id": f"E1_control_C(alpha={format_alpha(alpha)})",
                        "reference_id": "E1",
                        "weather_variant": "none_control",
                        "alpha": alpha,
                        **ctrl_m,
                        "reference_pair_mae": ref_m["E1"]["pair_mae"],
                        "reference_journey_mae": ref_m["E1"]["journey_mae"],
                        "reference_train_mae": ref_m["E1"]["train_mae"],
                        "reference_underpred_gt_30_rate": ref_m["E1"]["underpred_gt_30_rate"],
                        "reference_underpred_gt_30_count": ref_m["E1"]["underpred_gt_30_count"],
                        **_add_gain_fields(ctrl_m, ref_m["E1"], "ref"),
                        **_add_gain_fields(ctrl_m, h4_m, "h4"),
                    }
                )
                if win_name == "late_jan8_15":
                    attribution_audit["e1_control_check_late"] = {
                        "selected_id": dec["selected_id"],
                        "alpha": alpha,
                        "weather_variant": w_name,
                        "identity_max_abs_err": identity_max_err,
                        "e1_pair_mae": ref_m["E1"]["pair_mae"],
                        "control_c_pair_mae": ctrl_m["pair_mae"],
                        "locked_p_pair_mae": cand_m["pair_mae"],
                        "total_gain_p_vs_e1_min": ref_m["E1"]["pair_mae"] - cand_m["pair_mae"],
                        "total_gain_p_vs_e1_sec": (ref_m["E1"]["pair_mae"] - cand_m["pair_mae"]) * 60.0,
                        "non_weather_reweight_gain_c_vs_e1_min": ref_m["E1"]["pair_mae"] - ctrl_m["pair_mae"],
                        "non_weather_reweight_gain_c_vs_e1_sec": (ref_m["E1"]["pair_mae"] - ctrl_m["pair_mae"]) * 60.0,
                        "weather_net_gain_p_vs_c_min": ctrl_m["pair_mae"] - cand_m["pair_mae"],
                        "weather_net_gain_p_vs_c_sec": (ctrl_m["pair_mae"] - cand_m["pair_mae"]) * 60.0,
                        "underpred_gt_30_diff_p_vs_c_pp": ctrl_gains["underpred_gt_30_diff_vs_ref_pp"],
                        "underpred_gt_30_diff_p_vs_c_count": ctrl_gains["underpred_gt_30_diff_vs_ref_count"],
                    }
            del cand_pred

    return pd.DataFrame(rows), attribution_audit


def compute_daily_sensitivity(
    *,
    selection_payload: Mapping[str, Any],
    late_data: Mapping[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute per-date IST pair gains and leave-one-prediction-date-out (LODO) range on Jan 8-15."""
    actual = late_data["actual"]
    refs = late_data["references"]
    w_preds = late_data["weather_preds"]
    pred_dates = late_data["pred_date_ist"]
    journey_ids = late_data["journey_id"]
    total_n = int(actual.size)

    d_codes, d_uniques, d_counts = encode_groups(pred_dates)
    rows: list[dict[str, Any]] = []
    lodo_summary: dict[str, Any] = {}

    comparisons: list[tuple[str, str, str, np.ndarray, np.ndarray]] = []
    for ref_name, dec in selection_payload["decisions"].items():
        cand = _resolve_locked_pred(dec, refs, w_preds)
        comparisons.append((ref_name, dec["selected_id"], ref_name, cand, refs[ref_name]))
        if ref_name == "E1":
            ctrl = compute_e1_control(refs["E1"], refs["H4"], float(dec["alpha"]))
            comparisons.append(
                ("E1_vs_control_C", dec["selected_id"], f"E1_control_C(alpha={format_alpha(dec['alpha'])})", cand, ctrl)
            )

    for comp_key, cand_id, ref_id, cand_pred, ref_pred in comparisons:
        ae_ref = np.abs(actual - ref_pred)
        ae_cand = np.abs(actual - cand_pred)
        sum_ae_ref_all = float(np.sum(ae_ref))
        sum_ae_cand_all = float(np.sum(ae_cand))
        overall_gain_min = (sum_ae_ref_all - sum_ae_cand_all) / total_n

        day_ref_sums = np.bincount(d_codes, weights=ae_ref, minlength=len(d_uniques))
        day_cand_sums = np.bincount(d_codes, weights=ae_cand, minlength=len(d_uniques))

        lodo_gains_min: list[float] = []
        n_pos = 0
        n_neg = 0
        n_tie = 0
        for idx, d_str in enumerate(d_uniques):
            n_d = int(d_counts[idx])
            s_ref = float(day_ref_sums[idx])
            s_cand = float(day_cand_sums[idx])
            day_ref_mae = s_ref / n_d
            day_cand_mae = s_cand / n_d
            day_gain_min = day_ref_mae - day_cand_mae
            if day_gain_min > TIE_TOL:
                n_pos += 1
            elif day_gain_min < -TIE_TOL:
                n_neg += 1
            else:
                n_tie += 1

            rem_n = total_n - n_d
            lodo_gain_min = (
                ((sum_ae_ref_all - s_ref) - (sum_ae_cand_all - s_cand)) / rem_n
                if rem_n > 0
                else 0.0
            )
            lodo_gains_min.append(lodo_gain_min)

            day_j = int(pd.Series(journey_ids[d_codes == idx]).nunique())
            rows.append(
                {
                    "comparison": comp_key,
                    "candidate_id": cand_id,
                    "reference_id": ref_id,
                    "prediction_date_ist": str(d_str),
                    "pair_count": n_d,
                    "journey_count": day_j,
                    "ref_pair_mae": day_ref_mae,
                    "cand_pair_mae": day_cand_mae,
                    "day_gain_min": day_gain_min,
                    "day_gain_sec": day_gain_min * 60.0,
                    "sum_ae_diff": s_ref - s_cand,
                    "lodo_overall_gain_min": lodo_gain_min,
                    "lodo_overall_gain_sec": lodo_gain_min * 60.0,
                }
            )

        lodo_summary[comp_key] = {
            "candidate_id": cand_id,
            "reference_id": ref_id,
            "dates": int(len(d_uniques)),
            "overall_gain_min": overall_gain_min,
            "overall_gain_sec": overall_gain_min * 60.0,
            "dates_improved": n_pos,
            "dates_tied": n_tie,
            "dates_worse": n_neg,
            "lodo_min_gain_min": float(min(lodo_gains_min)),
            "lodo_min_gain_sec": float(min(lodo_gains_min) * 60.0),
            "lodo_max_gain_min": float(max(lodo_gains_min)),
            "lodo_max_gain_sec": float(max(lodo_gains_min) * 60.0),
        }

    return pd.DataFrame(rows), lodo_summary


def compute_per_train_audit(
    *,
    selection_payload: Mapping[str, Any],
    late_data: Mapping[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute per-train metrics on Jan 8-15: improved/tied/worse, >=10 journeys, worst 5, and 12003/12004."""
    actual = late_data["actual"]
    refs = late_data["references"]
    w_preds = late_data["weather_preds"]
    train_nos = late_data["train_no"]
    journey_ids = late_data["journey_id"]

    t_codes, t_uniques, t_pair_counts = encode_groups(train_nos)
    n_t = len(t_uniques)

    # Distinct journeys per train
    tj_df = pd.DataFrame({"t": t_codes, "j": journey_ids})
    j_per_t = tj_df.groupby("t", sort=True)["j"].nunique().reindex(range(n_t), fill_value=0).to_numpy(dtype=np.int64)
    del tj_df

    rows: list[dict[str, Any]] = []
    train_summary: dict[str, Any] = {}

    for ref_name, dec in selection_payload["decisions"].items():
        cand_pred = _resolve_locked_pred(dec, refs, w_preds)
        ref_pred = refs[ref_name]

        ae_ref = np.abs(actual - ref_pred)
        ae_cand = np.abs(actual - cand_pred)
        r_ref = actual - ref_pred
        r_cand = actual - cand_pred

        sum_ref = np.bincount(t_codes, weights=ae_ref, minlength=n_t)
        sum_cand = np.bincount(t_codes, weights=ae_cand, minlength=n_t)
        u30_ref = np.bincount(t_codes, weights=(r_ref > 30.0).astype(np.float64), minlength=n_t)
        u30_cand = np.bincount(t_codes, weights=(r_cand > 30.0).astype(np.float64), minlength=n_t)

        ref_maes = sum_ref / t_pair_counts
        cand_maes = sum_cand / t_pair_counts
        gains = ref_maes - cand_maes

        fam_rows: list[dict[str, Any]] = []
        for i in range(n_t):
            g = float(gains[i])
            if g > TIE_TOL:
                status = "improved"
            elif g < -TIE_TOL:
                status = "worse"
            else:
                status = "tied"
            row = {
                "family": ref_name,
                "candidate_id": dec["selected_id"],
                "reference_id": ref_name,
                "train_no": str(t_uniques[i]),
                "pair_count": int(t_pair_counts[i]),
                "journey_count": int(j_per_t[i]),
                "ge_10_journeys": bool(j_per_t[i] >= 10),
                "ref_pair_mae": float(ref_maes[i]),
                "cand_pair_mae": float(cand_maes[i]),
                "gain_min": g,
                "gain_sec": g * 60.0,
                "sum_ae_ref": float(sum_ref[i]),
                "sum_ae_cand": float(sum_cand[i]),
                "sum_ae_diff": float(sum_ref[i] - sum_cand[i]),
                "ref_underpred_gt_30_count": int(u30_ref[i]),
                "cand_underpred_gt_30_count": int(u30_cand[i]),
                "underpred_gt_30_diff_pp": float(100.0 * (u30_cand[i] - u30_ref[i]) / t_pair_counts[i]),
                "status": status,
            }
            fam_rows.append(row)
            rows.append(row)

        fam_df = pd.DataFrame(fam_rows)
        ge10 = fam_df[fam_df["ge_10_journeys"]]
        worst5_all = (
            fam_df.sort_values(by=["gain_min", "train_no"], ascending=[True, True])
            .head(5)[["train_no", "pair_count", "journey_count", "ref_pair_mae", "cand_pair_mae", "gain_min", "gain_sec"]]
            .to_dict("records")
        )
        worst5_ge10 = (
            ge10.sort_values(by=["gain_min", "train_no"], ascending=[True, True])
            .head(5)[["train_no", "pair_count", "journey_count", "ref_pair_mae", "cand_pair_mae", "gain_min", "gain_sec"]]
            .to_dict("records")
        )
        focus = {}
        for tid in ("12003", "12004"):
            sub = fam_df[fam_df["train_no"] == tid]
            if len(sub) == 1:
                rec = sub.iloc[0].to_dict()
                focus[tid] = {
                    "present": True,
                    "pair_count": int(rec["pair_count"]),
                    "journey_count": int(rec["journey_count"]),
                    "ref_pair_mae": float(rec["ref_pair_mae"]),
                    "cand_pair_mae": float(rec["cand_pair_mae"]),
                    "gain_min": float(rec["gain_min"]),
                    "gain_sec": float(rec["gain_sec"]),
                    "underpred_gt_30_diff_pp": float(rec["underpred_gt_30_diff_pp"]),
                    "status": str(rec["status"]),
                }
            else:
                focus[tid] = {"present": False}

        train_summary[ref_name] = {
            "candidate_id": dec["selected_id"],
            "total_trains": int(len(fam_df)),
            "improved": int((fam_df["status"] == "improved").sum()),
            "tied": int((fam_df["status"] == "tied").sum()),
            "worse": int((fam_df["status"] == "worse").sum()),
            "ge_10_journeys_total": int(len(ge10)),
            "ge_10_journeys_improved": int((ge10["status"] == "improved").sum()),
            "ge_10_journeys_tied": int((ge10["status"] == "tied").sum()),
            "ge_10_journeys_worse": int((ge10["status"] == "worse").sum()),
            "worst_5_all_trains": worst5_all,
            "worst_5_ge_10_journeys": worst5_ge10,
            "focus_trains": focus,
        }
        del cand_pred

    return pd.DataFrame(rows), train_summary


def _label_fog_a(arr: np.ndarray) -> np.ndarray:
    out = np.full(arr.shape[0], "missing", dtype=object)
    out[arr == 0.0] = "0:no_fog_flag"
    out[arr == 1.0] = "1:potential_fog_flag"
    return out


def _label_fog_b(arr: np.ndarray) -> np.ndarray:
    out = np.full(arr.shape[0], "missing", dtype=object)
    out[arr == 0.0] = "0:zero_route_fog"
    out[arr == 1.0] = "1:partial_route_fog_(0,0.5)"
    out[arr == 2.0] = "2:heavy_route_fog_[0.5,1]"
    return out


def _label_route_coverage(arr: np.ndarray) -> np.ndarray:
    out = np.full(arr.shape[0], "missing_or_zero", dtype=object)
    valid = np.isfinite(arr) & (arr > 0.0)
    complete = valid & (arr >= 1.0 - 1e-12)
    partial = valid & (~complete)
    out[partial] = "partial_(0,1)"
    out[complete] = "complete_1.0"
    return out


def compute_late_slices(
    *,
    selection_payload: Mapping[str, Any],
    late_data: Mapping[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute disjoint subgroup slices on Jan 8-15 and verify every partition sums back to overall."""
    actual = late_data["actual"]
    refs = late_data["references"]
    w_preds = late_data["weather_preds"]
    w_masks = late_data["weather_masks"]
    sched_dur = late_data["scheduled_segment_duration_min"]
    cur_delay = late_data["current_delay_min"]
    fog_a = late_data["fog_a"]
    fog_b = late_data["fog_b"]
    route_cov = late_data["route_weather_coverage"]
    journey_ids = late_data["journey_id"]
    total_n = int(actual.size)

    dur_lbl = np.where(sched_dur >= 240.0, ">=240_min", "<240_min")
    delay_lbl = np.where(cur_delay >= 120.0, ">=120_min", "<120_min")
    fog_a_lbl = _label_fog_a(fog_a)
    fog_b_lbl = _label_fog_b(fog_b)
    cov_lbl = _label_route_coverage(route_cov)

    rows: list[dict[str, Any]] = []
    reconciliation_summary: dict[str, Any] = {}

    for ref_name, dec in selection_payload["decisions"].items():
        cand_pred = _resolve_locked_pred(dec, refs, w_preds)
        ref_pred = refs[ref_name]
        w_name = str(dec["weather_variant"])

        ae_ref = np.abs(actual - ref_pred)
        ae_cand = np.abs(actual - cand_pred)
        r_ref = actual - ref_pred
        r_cand = actual - cand_pred

        overall_sum_ae_ref = float(np.sum(ae_ref))
        overall_sum_ae_cand = float(np.sum(ae_cand))
        overall_sum_diff = overall_sum_ae_ref - overall_sum_ae_cand

        # For mask/change slices, use the locked variant's mask (or H5-B / first available if alpha==0)
        mask_variant = w_name if w_name in w_masks else sorted(w_masks.keys())[0]
        w_mask = w_masks[mask_variant]
        w_raw = w_preds[mask_variant]
        h4_vec = refs["H4"]

        mask_status_lbl = np.where(w_mask > 0, "active_mask_gt_0", "inactive_mask_0")
        weather_changed = np.abs(w_raw - h4_vec) > TIE_TOL
        change_status_lbl = np.full(total_n, "inactive_mask_0", dtype=object)
        change_status_lbl[(w_mask > 0) & (~weather_changed)] = "active_unchanged"
        change_status_lbl[(w_mask > 0) & weather_changed] = "active_changed"

        partitions: list[tuple[str, np.ndarray]] = [
            ("scheduled_duration_ge_240", dur_lbl),
            ("current_delay_ge_120", delay_lbl),
            ("fog_a_bucket", fog_a_lbl),
            ("fog_b_bucket", fog_b_lbl),
            ("route_weather_coverage", cov_lbl),
            (f"mask_status_{mask_variant}", mask_status_lbl),
            (f"change_status_{mask_variant}", change_status_lbl),
        ]

        fam_recon: dict[str, Any] = {}
        for dim_name, labels in partitions:
            g_codes, uniques = pd.factorize(labels, sort=True)
            sum_pairs = 0
            sum_diff_check = 0.0
            for code, u_lbl in enumerate(uniques):
                idx = np.flatnonzero(g_codes == code)
                n_sub = int(idx.size)
                s_ref = float(np.sum(ae_ref[idx]))
                s_cand = float(np.sum(ae_cand[idx]))
                s_diff = s_ref - s_cand
                ref_mae = s_ref / n_sub
                cand_mae = s_cand / n_sub
                gain_min = ref_mae - cand_mae
                u30_ref_cnt = int(np.count_nonzero(r_ref[idx] > 30.0))
                u30_cand_cnt = int(np.count_nonzero(r_cand[idx] > 30.0))
                u30_diff_pp = 100.0 * (u30_cand_cnt - u30_ref_cnt) / n_sub
                n_j = int(pd.Series(journey_ids[idx]).nunique())

                sum_pairs += n_sub
                sum_diff_check += s_diff

                rows.append(
                    {
                        "family": ref_name,
                        "candidate_id": dec["selected_id"],
                        "reference_id": ref_name,
                        "dimension": dim_name,
                        "subgroup": str(u_lbl),
                        "pair_count": n_sub,
                        "pair_share": n_sub / total_n,
                        "journey_count": n_j,
                        "ref_pair_mae": ref_mae,
                        "cand_pair_mae": cand_mae,
                        "gain_min": gain_min,
                        "gain_sec": gain_min * 60.0,
                        "contribution_min": s_diff / total_n,
                        "contribution_sec": (s_diff / total_n) * 60.0,
                        "sum_ae_ref": s_ref,
                        "sum_ae_cand": s_cand,
                        "sum_ae_diff": s_diff,
                        "ref_underpred_gt_30_count": u30_ref_cnt,
                        "cand_underpred_gt_30_count": u30_cand_cnt,
                        "underpred_gt_30_diff_pp": u30_diff_pp,
                    }
                )

            diff_err = abs(sum_diff_check - overall_sum_diff)
            if sum_pairs != total_n or diff_err > RECONCILIATION_TOL * max(1.0, abs(overall_sum_ae_ref)):
                raise GateError(
                    f"Slice reconciliation failed for {ref_name}/{dim_name}: "
                    f"pairs={sum_pairs}/{total_n}, sum_diff_err={diff_err:.3e}"
                )
            fam_recon[dim_name] = {
                "sum_pairs": sum_pairs,
                "expected_pairs": total_n,
                "sum_ae_diff_abs_err": diff_err,
                "passed": True,
            }

        reconciliation_summary[ref_name] = fam_recon
        del cand_pred

    return pd.DataFrame(rows), reconciliation_summary


def compute_paired_journey_bootstrap(
    *,
    actual: np.ndarray,
    comparisons: Sequence[tuple[str, str, str, np.ndarray, np.ndarray]],
    journey_ids: np.ndarray,
    n_replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
    batch_size: int = BOOTSTRAP_BATCH_SIZE,
) -> pd.DataFrame:
    """Whole-journey paired bootstrap (with replacement) using common draws across all comparisons.

    Each tuple in comparisons: (comparison_label, candidate_id, reference_id, cand_pred, ref_pred).
    """
    if n_replicates <= 0:
        raise GateError(f"n_replicates must be positive, got {n_replicates}")
    j_codes, _, j_counts = encode_groups(journey_ids)
    n_j = int(j_counts.size)
    j_counts_f = j_counts.astype(np.float64)
    total_pairs = float(np.sum(j_counts_f))

    # Pre-aggregate per-journey paired absolute-error improvements: delta_i = |y - ref| - |y - cand|
    n_comp = len(comparisons)
    j_deltas = np.empty((n_comp, n_j), dtype=np.float64)
    j_means = np.empty((n_comp, n_j), dtype=np.float64)
    identical_flags: list[bool] = []
    orig_pair_gains = np.empty(n_comp, dtype=np.float64)
    orig_journey_gains = np.empty(n_comp, dtype=np.float64)

    for c_idx, (_, _, _, cand_pred, ref_pred) in enumerate(comparisons):
        if np.array_equal(cand_pred, ref_pred):
            identical_flags.append(True)
            j_deltas[c_idx, :] = 0.0
            j_means[c_idx, :] = 0.0
            orig_pair_gains[c_idx] = 0.0
            orig_journey_gains[c_idx] = 0.0
        else:
            identical_flags.append(False)
            delta = np.abs(actual - ref_pred) - np.abs(actual - cand_pred)
            jsum = np.bincount(j_codes, weights=delta, minlength=n_j)
            j_deltas[c_idx, :] = jsum
            j_means[c_idx, :] = jsum / j_counts_f
            orig_pair_gains[c_idx] = float(np.sum(jsum) / total_pairs)
            orig_journey_gains[c_idx] = float(np.mean(j_means[c_idx, :]))

    boot_pair = np.zeros((n_comp, n_replicates), dtype=np.float64)
    boot_journey = np.zeros((n_comp, n_replicates), dtype=np.float64)

    rng = np.random.default_rng(seed)
    done = 0
    while done < n_replicates:
        b = min(batch_size, n_replicates - done)
        # Draw whole journey indices with replacement: shape (b, n_j)
        draws = rng.integers(0, n_j, size=(b, n_j), dtype=np.int64)
        denom_pairs = np.sum(j_counts_f[draws], axis=1)  # shape (b,)
        for c_idx in range(n_comp):
            if identical_flags[c_idx]:
                continue
            num_pairs = np.sum(j_deltas[c_idx, draws], axis=1)
            boot_pair[c_idx, done : done + b] = num_pairs / denom_pairs
            boot_journey[c_idx, done : done + b] = np.mean(j_means[c_idx, draws], axis=1)
        done += b

    rows: list[dict[str, Any]] = []
    for c_idx, (comp_lbl, cand_id, ref_id, _, _) in enumerate(comparisons):
        if identical_flags[c_idx]:
            p_lo = p_hi = j_lo = j_hi = 0.0
        else:
            p_lo, p_hi = np.quantile(boot_pair[c_idx], [0.025, 0.975], method="linear")
            j_lo, j_hi = np.quantile(boot_journey[c_idx], [0.025, 0.975], method="linear")
        rows.append(
            {
                "window": "late_jan8_15",
                "comparison": comp_lbl,
                "candidate_id": cand_id,
                "reference_id": ref_id,
                "pair_count": int(total_pairs),
                "journey_count": n_j,
                "replicates": n_replicates,
                "seed": seed,
                "identical_predictions": identical_flags[c_idx],
                "pair_gain_min": float(orig_pair_gains[c_idx]),
                "pair_gain_sec": float(orig_pair_gains[c_idx] * 60.0),
                "pair_ci_low_min": float(p_lo),
                "pair_ci_high_min": float(p_hi),
                "pair_ci_low_sec": float(p_lo * 60.0),
                "pair_ci_high_sec": float(p_hi * 60.0),
                "journey_gain_min": float(orig_journey_gains[c_idx]),
                "journey_gain_sec": float(orig_journey_gains[c_idx] * 60.0),
                "journey_ci_low_min": float(j_lo),
                "journey_ci_high_min": float(j_hi),
                "journey_ci_low_sec": float(j_lo * 60.0),
                "journey_ci_high_sec": float(j_hi * 60.0),
            }
        )
    return pd.DataFrame(rows)


def independent_recompute_headline(
    *,
    late_actual: np.ndarray,
    late_ref: np.ndarray,
    late_cand: np.ndarray,
    late_journey_ids: np.ndarray,
    saved_locked_df: pd.DataFrame,
    family: str,
) -> dict[str, Any]:
    """Independently recompute headline pair MAE & journey MAE using pandas groupby (different aggregation path)."""
    df_ind = pd.DataFrame(
        {
            "j": late_journey_ids,
            "ae_ref": np.abs(late_actual - late_ref),
            "ae_cand": np.abs(late_actual - late_cand),
            "u30_ref": (late_actual - late_ref) > 30.0,
            "u30_cand": (late_actual - late_cand) > 30.0,
        }
    )
    ind_pair_mae = float(df_ind["ae_cand"].sum() / len(df_ind))
    ind_ref_pair_mae = float(df_ind["ae_ref"].sum() / len(df_ind))
    ind_journey_mae = float(df_ind.groupby("j", sort=False)["ae_cand"].mean().mean())
    ind_u30_rate = float(df_ind["u30_cand"].sum() / len(df_ind))

    saved_row = saved_locked_df[
        (saved_locked_df["window"] == "late_jan8_15")
        & (saved_locked_df["family"] == family)
        & (saved_locked_df["comparison_type"] == "locked_vs_own_reference")
    ]
    if len(saved_row) != 1:
        raise GateError(f"Expected 1 saved late row for family {family}, found {len(saved_row)}")
    s = saved_row.iloc[0]

    diffs = {
        "pair_mae_abs_diff": abs(ind_pair_mae - float(s["pair_mae"])),
        "ref_pair_mae_abs_diff": abs(ind_ref_pair_mae - float(s["reference_pair_mae"])),
        "journey_mae_abs_diff": abs(ind_journey_mae - float(s["journey_mae"])),
        "underpred_gt_30_rate_abs_diff": abs(ind_u30_rate - float(s["underpred_gt_30_rate"])),
    }
    if max(diffs.values()) > 1e-12:
        raise GateError(f"Independent recomputation mismatch for {family}: {diffs}")
    return {
        "family": family,
        "candidate_id": str(s["candidate_id"]),
        "ind_pair_mae": ind_pair_mae,
        "ind_journey_mae": ind_journey_mae,
        "ind_underpred_gt_30_rate": ind_u30_rate,
        **diffs,
        "passed": True,
    }
