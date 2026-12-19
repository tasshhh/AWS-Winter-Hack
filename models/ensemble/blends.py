"""Experiments C & D: Predefined ensembles (E1-E10) and exploratory convex weight search.

All blends combine destination arrival delay predictions in minutes directly:
    pred = w_H * H4 + w_1 * G1 + w_4 * G4
with w_H, w_1, w_4 >= 0 and w_H + w_1 + w_4 = 1 (or elementwise median for E8).
Never materialises a (n_samples x n_weights) matrix.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd

from models.ensemble.config import DEFAULT_WEIGHT_STEP, classify_practical_gain_band
from models.ensemble.metrics import (
    GroupIndex,
    attach_reference_comparisons,
    build_group_index,
    compute_fast_search_metrics,
    compute_full_metrics,
    compute_gain,
    validate_1d_finite,
)


@dataclass(frozen=True)
class PredefinedEnsembleSpec:
    """Definition of a fixed candidate ensemble (E1-E10)."""

    candidate_id: str
    label: str
    blend_type: str  # "linear" | "median"
    w_H4: float | None
    w_G1: float | None
    w_G4: float | None
    required_models: tuple[str, ...]


PREDEFINED_ENSEMBLES: tuple[PredefinedEnsembleSpec, ...] = (
    PredefinedEnsembleSpec("E1", "0.50 H4 + 0.50 G1", "linear", 0.50, 0.50, 0.00, ("H4_s1_k10", "g1_v1")),
    PredefinedEnsembleSpec("E2", "0.50 H4 + 0.50 G4", "linear", 0.50, 0.00, 0.50, ("H4_s1_k10", "g4_v1")),
    PredefinedEnsembleSpec("E3", "0.50 G1 + 0.50 G4", "linear", 0.00, 0.50, 0.50, ("g1_v1", "g4_v1")),
    PredefinedEnsembleSpec("E4", "(H4 + G1 + G4) / 3", "linear", 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, ("H4_s1_k10", "g1_v1", "g4_v1")),
    PredefinedEnsembleSpec("E5", "0.50 H4 + 0.25 G1 + 0.25 G4", "linear", 0.50, 0.25, 0.25, ("H4_s1_k10", "g1_v1", "g4_v1")),
    PredefinedEnsembleSpec("E6", "0.70 H4 + 0.15 G1 + 0.15 G4", "linear", 0.70, 0.15, 0.15, ("H4_s1_k10", "g1_v1", "g4_v1")),
    PredefinedEnsembleSpec("E7", "0.80 H4 + 0.10 G1 + 0.10 G4", "linear", 0.80, 0.10, 0.10, ("H4_s1_k10", "g1_v1", "g4_v1")),
    PredefinedEnsembleSpec("E8", "median(H4, G1, G4)", "median", None, None, None, ("H4_s1_k10", "g1_v1", "g4_v1")),
    PredefinedEnsembleSpec("E9", "0.75 H4 + 0.25 G1", "linear", 0.75, 0.25, 0.00, ("H4_s1_k10", "g1_v1")),
    PredefinedEnsembleSpec("E10", "0.75 H4 + 0.25 G4", "linear", 0.75, 0.00, 0.25, ("H4_s1_k10", "g4_v1")),
)


def validate_convex_weights(
    w_h4: float,
    w_g1: float,
    w_g4: float,
    *,
    tol: float = 1e-9,
) -> tuple[float, float, float]:
    """Verify w_H >= 0, w_1 >= 0, w_4 >= 0 and w_H + w_1 + w_4 == 1."""
    wh, w1, w4 = float(w_h4), float(w_g1), float(w_g4)
    if not (math.isfinite(wh) and math.isfinite(w1) and math.isfinite(w4)):
        raise ValueError(f"Weights must be finite: ({wh}, {w1}, {w4})")
    if wh < -tol or w1 < -tol or w4 < -tol:
        raise ValueError(f"Convex weights must be non-negative: ({wh}, {w1}, {w4})")
    total = wh + w1 + w4
    if abs(total - 1.0) > tol:
        raise ValueError(f"Convex weights must sum to 1.0 (got {total:.12f}): ({wh}, {w1}, {w4})")
    return max(0.0, wh), max(0.0, w1), max(0.0, w4)


def compute_linear_blend(
    h4: np.ndarray,
    g1: np.ndarray,
    g4: np.ndarray,
    w_h4: float,
    w_g1: float,
    w_g4: float,
    *,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Compute w_H4 * h4 + w_G1 * g1 + w_G4 * g4 using a single buffer without extra copies."""
    wh, w1, w4 = validate_convex_weights(w_h4, w_g1, w_g4)
    if h4.shape != g1.shape or h4.shape != g4.shape:
        raise ValueError(f"Prediction shapes mismatch: {h4.shape}, {g1.shape}, {g4.shape}")

    if out is None:
        buf = np.empty_like(h4, dtype=np.float64)
    else:
        buf = out

    # Fast exact endpoints avoid rounding noise when a weight is 1.0.
    if wh == 1.0 and w1 == 0.0 and w4 == 0.0:
        np.copyto(buf, h4)
        return buf
    if w1 == 1.0 and wh == 0.0 and w4 == 0.0:
        np.copyto(buf, g1)
        return buf
    if w4 == 1.0 and wh == 0.0 and w1 == 0.0:
        np.copyto(buf, g4)
        return buf

    np.multiply(h4, wh, out=buf)
    if w1 != 0.0:
        buf += w1 * g1
    if w4 != 0.0:
        buf += w4 * g4
    return buf


def compute_median_blend(
    h4: np.ndarray,
    g1: np.ndarray,
    g4: np.ndarray,
) -> np.ndarray:
    """Compute exact elementwise median of three 1-D prediction arrays without 3-row sort copies.

    For three finite values (a, b, c), median(a, b, c) == max(min(a, b), min(max(a, b), c)).
    """
    if h4.shape != g1.shape or h4.shape != g4.shape:
        raise ValueError(f"Prediction shapes mismatch: {h4.shape}, {g1.shape}, {g4.shape}")
    min_ab = np.minimum(h4, g1)
    max_ab = np.maximum(h4, g1)
    return np.maximum(min_ab, np.minimum(max_ab, g4))


def predict_predefined_ensemble(
    spec: PredefinedEnsembleSpec,
    h4: np.ndarray,
    g1: np.ndarray,
    g4: np.ndarray,
) -> np.ndarray:
    """Materialise predictions for one predefined ensemble candidate."""
    if spec.blend_type == "median":
        return compute_median_blend(h4, g1, g4)
    if spec.blend_type == "linear":
        assert spec.w_H4 is not None and spec.w_G1 is not None and spec.w_G4 is not None
        return compute_linear_blend(h4, g1, g4, spec.w_H4, spec.w_G1, spec.w_G4)
    raise ValueError(f"Unknown blend_type: {spec.blend_type!r}")


def evaluate_predefined_ensembles(
    actual: np.ndarray,
    m0: np.ndarray,
    h4: np.ndarray,
    g1: np.ndarray,
    g4: np.ndarray,
    *,
    journey_ids: np.ndarray | None = None,
    train_nos: np.ndarray | None = None,
    group_index: GroupIndex | None = None,
) -> pd.DataFrame:
    """Evaluate M0, H4, G1, G4, and predefined ensembles E1-E10 with full metrics and rankings."""
    actual = validate_1d_finite("actual", actual)
    m0 = validate_1d_finite("M0", m0)
    h4 = validate_1d_finite("H4_s1_k10", h4)
    g1 = validate_1d_finite("g1_v1", g1)
    g4 = validate_1d_finite("g4_v1", g4)

    if group_index is None:
        if journey_ids is None or train_nos is None:
            raise ValueError("Provide group_index or both journey_ids and train_nos")
        group_index = build_group_index(journey_ids, train_nos)

    rows: list[dict[str, Any]] = []
    base_specs = [
        ("M0", "baseline", "Carry-forward (M0)", None, None, None, m0),
        ("H4_s1_k10", "individual", "Historical incumbent (H4_s1_k10)", 1.0, 0.0, 0.0, h4),
        ("g1_v1", "individual", "CatBoost pair-weighted (G1)", 0.0, 1.0, 0.0, g1),
        ("g4_v1", "individual", "CatBoost sqrt-journey (G4)", 0.0, 0.0, 1.0, g4),
    ]
    for cid, cat, label, wh, w1, w4, pred in base_specs:
        m = compute_full_metrics(actual, pred, group_index=group_index)
        rows.append(
            {
                "candidate_id": cid,
                "category": cat,
                "label": label,
                "is_exploratory_tuned": False,
                "w_H4": wh,
                "w_G1": w1,
                "w_G4": w4,
                **m,
            }
        )

    for spec in PREDEFINED_ENSEMBLES:
        pred = predict_predefined_ensemble(spec, h4, g1, g4)
        m = compute_full_metrics(actual, pred, group_index=group_index)
        rows.append(
            {
                "candidate_id": spec.candidate_id,
                "category": "predefined_ensemble",
                "label": spec.label,
                "is_exploratory_tuned": False,
                "w_H4": spec.w_H4,
                "w_G1": spec.w_G1,
                "w_G4": spec.w_G4,
                **m,
            }
        )

    return attach_reference_comparisons(rows)


def generate_simplex_grid(step: float = DEFAULT_WEIGHT_STEP) -> list[tuple[int, int, int, float, float, float]]:
    """Generate unique convex simplex weights using exact integer grid coordinates.

    At step=0.05 (grid_n=20), produces exactly (20+1)*(20+2)//2 = 231 unique combinations
    including the three pure-model vertices (1,0,0), (0,1,0), (0,0,1).
    """
    step_f = float(step)
    if not math.isfinite(step_f) or step_f <= 0.0 or step_f > 1.0:
        raise ValueError(f"weight_step must be in (0, 1], got {step!r}")
    grid_n = int(round(1.0 / step_f))
    if grid_n < 1 or abs(grid_n * step_f - 1.0) > 1e-9:
        raise ValueError(
            f"weight_step={step!r} does not evenly divide 1.0 (nearest denominator={grid_n}). "
            "Use a divisor such as 0.1, 0.05, 0.025, 0.02, or 0.01."
        )

    coords: list[tuple[int, int, int, float, float, float]] = []
    for i_h in range(grid_n + 1):
        for i_1 in range(grid_n + 1 - i_h):
            i_4 = grid_n - i_h - i_1
            coords.append((i_h, i_1, i_4, i_h / grid_n, i_1 / grid_n, i_4 / grid_n))
    return coords


@dataclass
class WeightSearchResult:
    """Outputs of Experiment D (validation-tuned exploratory convex weight search)."""

    step: float
    grid_n: int
    n_combinations: int
    grid_df: pd.DataFrame
    top10_df: pd.DataFrame
    best_by_pair_mae: dict[str, Any]
    best_by_journey_mae: dict[str, Any]
    best_by_train_mae: dict[str, Any]
    best_by_p90_ae: dict[str, Any]
    neighborhood_df: pd.DataFrame
    indistinguishable_from_h4: bool
    indistinguishable_note: str


def run_convex_weight_search(
    actual: np.ndarray,
    h4: np.ndarray,
    g1: np.ndarray,
    g4: np.ndarray,
    *,
    group_index: GroupIndex,
    step: float = DEFAULT_WEIGHT_STEP,
    progress_callback: Callable[[int, int], None] | None = None,
) -> WeightSearchResult:
    """Evaluate all convex simplex weights one candidate at a time with O(N) peak memory.

    Explicitly tagged as validation-tuned exploratory output.
    """
    actual = validate_1d_finite("actual", actual)
    h4 = validate_1d_finite("H4_s1_k10", h4)
    g1 = validate_1d_finite("g1_v1", g1)
    g4 = validate_1d_finite("g4_v1", g4)

    coords = generate_simplex_grid(step)
    grid_n = int(round(1.0 / step))
    total = len(coords)

    # Single reusable prediction buffer: never materialise samples x combinations.
    pred_buf = np.empty_like(h4, dtype=np.float64)

    # Compute H4 reference directly for gain columns.
    h4_metrics = compute_fast_search_metrics(actual, h4, group_index)
    h4_pair = h4_metrics["pair_mae"]
    h4_journey = h4_metrics["journey_mae"]
    h4_train = h4_metrics["train_mae"]
    h4_p90 = h4_metrics["p90_ae"]

    rows: list[dict[str, Any]] = []
    for idx, (ih, i1, i4, wh, w1, w4) in enumerate(coords, start=1):
        compute_linear_blend(h4, g1, g4, wh, w1, w4, out=pred_buf)
        m = compute_fast_search_metrics(actual, pred_buf, group_index)
        gm, gs, gp = compute_gain(h4_pair, m["pair_mae"])
        jgm, jgs, _ = compute_gain(h4_journey, m["journey_mae"])
        tgm, tgs, _ = compute_gain(h4_train, m["train_mae"])
        rows.append(
            {
                "grid_i_H4": ih,
                "grid_i_G1": i1,
                "grid_i_G4": i4,
                "w_H4": wh,
                "w_G1": w1,
                "w_G4": w4,
                "is_exploratory_validation_tuned": True,
                "pair_mae": m["pair_mae"],
                "journey_mae": m["journey_mae"],
                "train_mae": m["train_mae"],
                "rmse": m["rmse"],
                "bias": m["bias"],
                "p50_ae": m["p50_ae"],
                "p90_ae": m["p90_ae"],
                "p95_ae": m["p95_ae"],
                "gain_vs_h4_min": gm,
                "gain_vs_h4_sec": gs,
                "gain_vs_h4_pct": gp,
                "practical_gain_band": classify_practical_gain_band(gm),
                "journey_gain_vs_h4_min": jgm,
                "journey_gain_vs_h4_sec": jgs,
                "train_gain_vs_h4_min": tgm,
                "train_gain_vs_h4_sec": tgs,
                "p90_gain_vs_h4_min": h4_p90 - m["p90_ae"],
            }
        )
        if progress_callback is not None and (idx % 25 == 0 or idx == total):
            progress_callback(idx, total)

    grid_df = pd.DataFrame(rows)

    def _best_row(primary: str) -> dict[str, Any]:
        tie_cols = [primary, "pair_mae", "p90_ae", "journey_mae", "w_H4", "w_G1"]
        # De-duplicate while preserving order.
        sort_cols: list[str] = []
        asc: list[bool] = []
        for col in tie_cols:
            if col not in sort_cols:
                sort_cols.append(col)
                # Prefer higher w_H4 on exact metric ties (simpler incumbent preference).
                asc.append(False if col == "w_H4" else True)
        ordered = grid_df.sort_values(by=sort_cols, ascending=asc, kind="mergesort")
        return ordered.iloc[0].to_dict()

    best_pair = _best_row("pair_mae")
    best_journey = _best_row("journey_mae")
    best_train = _best_row("train_mae")
    best_p90 = _best_row("p90_ae")

    top10_df = (
        grid_df.sort_values(
            by=["pair_mae", "p90_ae", "journey_mae", "w_H4"],
            ascending=[True, True, True, False],
            kind="mergesort",
        )
        .head(10)
        .reset_index(drop=True)
    )
    top10_df.insert(0, "rank", np.arange(1, len(top10_df) + 1, dtype=np.int64))

    # Immediate simplex neighbours of best pair-MAE optimum (L1 integer grid distance <= 2).
    bh = int(best_pair["grid_i_H4"])
    b1 = int(best_pair["grid_i_G1"])
    b4 = int(best_pair["grid_i_G4"])
    l1_grid = (
        (grid_df["grid_i_H4"] - bh).abs()
        + (grid_df["grid_i_G1"] - b1).abs()
        + (grid_df["grid_i_G4"] - b4).abs()
    )
    neighborhood_df = (
        grid_df.loc[l1_grid <= 2]
        .assign(
            delta_pair_mae_vs_opt_min=lambda d: d["pair_mae"] - float(best_pair["pair_mae"]),
            delta_pair_mae_vs_opt_sec=lambda d: (d["pair_mae"] - float(best_pair["pair_mae"])) * 60.0,
        )
        .sort_values(by=["pair_mae", "w_H4"], ascending=[True, False], kind="mergesort")
        .reset_index(drop=True)
    )

    opt_gain_min = float(best_pair["gain_vs_h4_min"])
    opt_gain_sec = opt_gain_min * 60.0
    # Practical indistinguishability flag: < 0.05 min (3 seconds) OR pure H4 vertex.
    is_pure_h4 = (bh == grid_n and b1 == 0 and b4 == 0)
    indistinguishable = is_pure_h4 or (opt_gain_min < 0.05)
    if is_pure_h4:
        note = "Validation-tuned optimum lies at pure H4 (1.00, 0.00, 0.00); blending does not reduce pair MAE."
    elif opt_gain_min < 0.05:
        note = (
            f"Validation-tuned optimum improves pair MAE over H4 by only {opt_gain_min:.5f} min "
            f"({opt_gain_sec:.2f} s), practically indistinguishable from H4 alone (<3 seconds) even before "
            "accounting for validation-tuning optimism."
        )
    else:
        note = (
            f"Validation-tuned optimum improves pair MAE over H4 by {opt_gain_min:.5f} min "
            f"({opt_gain_sec:.2f} s; band={classify_practical_gain_band(opt_gain_min)}). "
            "This is an exploratory validation-tuned estimate, not an unbiased test estimate."
        )

    return WeightSearchResult(
        step=float(step),
        grid_n=grid_n,
        n_combinations=total,
        grid_df=grid_df,
        top10_df=top10_df,
        best_by_pair_mae=best_pair,
        best_by_journey_mae=best_journey,
        best_by_train_mae=best_train,
        best_by_p90_ae=best_p90,
        neighborhood_df=neighborhood_df,
        indistinguishable_from_h4=indistinguishable,
        indistinguishable_note=note,
    )
