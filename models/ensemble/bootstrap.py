"""Experiment I: Paired journey-clustered bootstrap uncertainty estimation.

Keeps every prediction pair belonging to a journey together by aggregating
    delta_i = abs(actual_i - H4_i) - abs(actual_i - candidate_i)
into per-journey sums s_j and counts n_j, then resampling whole journeys with
replacement using shared replicate indices across all candidates (paired design).

Computes both:
  - pair_gain_rep    = sum(resampled s_j) / sum(resampled n_j)
  - journey_gain_rep = mean(resampled s_j / resampled n_j)

Point estimates are always computed on the original unsampled population.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from models.ensemble.config import DEFAULT_BOOTSTRAP_REPLICATES, DEFAULT_BOOTSTRAP_SEED
from models.ensemble.metrics import GroupIndex, validate_1d_finite


@dataclass(frozen=True)
class BootstrapCandidateSpec:
    """One candidate's precomputed per-journey gain sums relative to H4."""

    candidate_id: str
    label: str
    is_validation_tuned: bool
    journey_diff_sums: np.ndarray  # shape (n_journeys,), sum_i (|e_H4| - |e_cand|)


def compute_paired_journey_bootstrap_batch(
    candidates: Sequence[BootstrapCandidateSpec],
    journey_counts: np.ndarray,
    *,
    reference_id: str = "H4_s1_k10",
    n_replicates: int = DEFAULT_BOOTSTRAP_REPLICATES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    chunk_size: int = 200,
) -> pd.DataFrame:
    """Run paired journey-clustered bootstrap across all candidates using identical resamples.

    Resampling indices are generated once per replicate chunk using `np.random.default_rng(seed)`
    so every candidate is compared on the exact same journey resamples and results are
    100% deterministic for a given `(n_replicates, seed)` regardless of candidate count.
    """
    if isinstance(n_replicates, bool) or not isinstance(n_replicates, int) or n_replicates <= 0:
        raise ValueError(f"n_replicates must be a positive integer, got {n_replicates!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    if not candidates:
        return pd.DataFrame()

    counts = np.asarray(journey_counts, dtype=np.int64)
    if counts.ndim != 1 or counts.size == 0:
        raise ValueError("journey_counts must be a non-empty 1-D int64 array")
    if bool(np.any(counts <= 0)):
        raise ValueError("journey_counts must be strictly positive for every journey")

    n_journeys = int(counts.size)
    total_samples = int(np.sum(counts))
    counts_f64 = counts.astype(np.float64)

    n_cands = len(candidates)
    diff_sums_mat = np.empty((n_cands, n_journeys), dtype=np.float64)
    diff_means_mat = np.empty((n_cands, n_journeys), dtype=np.float64)
    for k, spec in enumerate(candidates):
        arr = validate_1d_finite(f"journey_diff_sums[{spec.candidate_id}]", spec.journey_diff_sums)
        if arr.size != n_journeys:
            raise ValueError(
                f"Candidate {spec.candidate_id!r} has {arr.size} journeys != {n_journeys}"
            )
        diff_sums_mat[k] = arr
        diff_means_mat[k] = arr / counts_f64

    # Exact unsampled population point estimates.
    point_pair_gains = np.sum(diff_sums_mat, axis=1) / float(total_samples)
    point_journey_gains = np.mean(diff_means_mat, axis=1)

    pair_reps = np.empty((n_cands, n_replicates), dtype=np.float64)
    journey_reps = np.empty((n_cands, n_replicates), dtype=np.float64)

    rng = np.random.default_rng(seed)
    done = 0
    while done < n_replicates:
        b = min(chunk_size, n_replicates - done)
        # Draw whole-journey indices shape (b, n_journeys), then compute bincount-equivalent
        # frequency weights per replicate for compact matrix multiplication:
        #   weights[r, j] = count of times journey j was drawn in replicate r
        # This avoids allocating (n_cands, b, n_journeys) tensors.
        idx = rng.integers(0, n_journeys, size=(b, n_journeys), dtype=np.int32)
        weights = np.zeros((b, n_journeys), dtype=np.float64)
        for r in range(b):
            weights[r] = np.bincount(idx[r], minlength=n_journeys)

        denom_pairs = weights @ counts_f64  # shape (b,)
        numer_pairs = diff_sums_mat @ weights.T  # shape (n_cands, b)
        pair_reps[:, done : done + b] = numer_pairs / denom_pairs[None, :]
        journey_reps[:, done : done + b] = (diff_means_mat @ weights.T) / float(n_journeys)
        done += b

    rows: list[dict[str, Any]] = []
    for k, spec in enumerate(candidates):
        p_lo, p_hi = np.percentile(pair_reps[k], [2.5, 97.5], method="linear")
        j_lo, j_hi = np.percentile(journey_reps[k], [2.5, 97.5], method="linear")
        p_inc_zero = bool(p_lo <= 0.0 <= p_hi)
        j_inc_zero = bool(j_lo <= 0.0 <= j_hi)

        caveats = [
            "Clustered by journey_id only; does not adjust for multiple comparisons, correlated railway services, shared corridor disruptions, or validation-set reuse (CatBoost early stopping and H4 selection used this same validation split)."
        ]
        if spec.is_validation_tuned:
            caveats.insert(
                0,
                "CONDITIONAL ON VALIDATION-TUNED WEIGHTS: ignores weight-selection uncertainty and can be optimistically biased.",
            )

        rows.append(
            {
                "candidate_id": spec.candidate_id,
                "label": spec.label,
                "reference": reference_id,
                "is_validation_tuned": bool(spec.is_validation_tuned),
                "point_pair_gain_min": float(point_pair_gains[k]),
                "point_pair_gain_sec": float(point_pair_gains[k] * 60.0),
                "pair_ci_low_min": float(p_lo),
                "pair_ci_high_min": float(p_hi),
                "pair_ci_low_sec": float(p_lo * 60.0),
                "pair_ci_high_sec": float(p_hi * 60.0),
                "pair_ci_includes_zero": p_inc_zero,
                "point_journey_gain_min": float(point_journey_gains[k]),
                "point_journey_gain_sec": float(point_journey_gains[k] * 60.0),
                "journey_ci_low_min": float(j_lo),
                "journey_ci_high_min": float(j_hi),
                "journey_ci_low_sec": float(j_lo * 60.0),
                "journey_ci_high_sec": float(j_hi * 60.0),
                "journey_ci_includes_zero": j_inc_zero,
                "n_journeys": n_journeys,
                "n_samples": total_samples,
                "replicates": int(n_replicates),
                "seed": int(seed),
                "caveat": " ".join(caveats),
            }
        )

    return pd.DataFrame(rows)


def build_bootstrap_spec_from_predictions(
    candidate_id: str,
    label: str,
    actual: np.ndarray,
    h4_pred: np.ndarray,
    candidate_pred: np.ndarray,
    group_index: GroupIndex,
    *,
    is_validation_tuned: bool = False,
) -> BootstrapCandidateSpec:
    """Aggregate per-sample absolute error gains vs H4 into per-journey sums."""
    delta = np.abs(actual - h4_pred) - np.abs(actual - candidate_pred)
    journey_diff_sums = group_index.journey_sums(delta)
    return BootstrapCandidateSpec(
        candidate_id=candidate_id,
        label=label,
        is_validation_tuned=is_validation_tuned,
        journey_diff_sums=journey_diff_sums,
    )
