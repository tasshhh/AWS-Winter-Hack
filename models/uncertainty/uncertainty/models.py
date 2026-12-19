"""Stage B: Uncertainty models U0 (fixed Gaussian) and U1 (duration-conditioned empirical).

Designed to be model-agnostic: any point predictor (currently H4, later H5 after
recalibration) can supply point delay predictions while keeping point predictions
unmodified.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm

from models.uncertainty.bucketing import (
    bucket_description,
    bucket_label,
    get_duration_bucket,
    get_duration_buckets,
)
from models.uncertainty.config import (
    DEFAULT_MIN_BUCKET_JOURNEYS,
    DEFAULT_MIN_BUCKET_SAMPLES,
    DURATION_BUCKET_CODES,
    DURATION_BUCKET_LABELS,
    DURATION_EDGES,
    QUANTILE_METHOD,
    REPORTED_QUANTILES,
    U0_MEAN_MIN,
    U0_STD_MIN,
)


def _compute_distribution_stats(
    sorted_residuals: np.ndarray,
    n_journeys: int,
) -> dict[str, float | int]:
    """Compute exact summary statistics and linear quantiles from sorted residuals."""
    n = int(sorted_residuals.size)
    if n == 0:
        raise ValueError("Cannot compute residual distribution statistics on empty array")
    qs = np.quantile(sorted_residuals, REPORTED_QUANTILES, method=QUANTILE_METHOD)
    return {
        "n_samples": n,
        "n_journeys": int(n_journeys),
        "mean_min": float(np.mean(sorted_residuals)),
        "median_min": float(qs[3]),
        "std_min": float(np.std(sorted_residuals, ddof=1)) if n > 1 else 0.0,
        "min_min": float(sorted_residuals[0]),
        "max_min": float(sorted_residuals[-1]),
        "q05_min": float(qs[0]),
        "q10_min": float(qs[1]),
        "q25_min": float(qs[2]),
        "q50_min": float(qs[3]),
        "q75_min": float(qs[4]),
        "q90_min": float(qs[5]),
        "q95_min": float(qs[6]),
    }


def empirical_exceedance_prob_sorted(
    sorted_residuals: np.ndarray,
    margin_min: float | np.ndarray,
) -> float | np.ndarray:
    """Exact empirical P(residual > M) using sorted residuals and `np.searchsorted`.

    For sorted 1-D array `r` of length N:
      count(r > M) = N - searchsorted(r, M, side='right')
      P(r > M)     = count(r > M) / N
    """
    n = int(sorted_residuals.size)
    if n == 0:
        raise ValueError("sorted_residuals must be non-empty")
    idx = np.searchsorted(sorted_residuals, margin_min, side="right")
    prob = (n - idx) / float(n)
    if np.ndim(margin_min) == 0:
        return float(prob)
    return np.asarray(prob, dtype=np.float64)


class GaussianBaselineModel:
    """U0 — Fixed Gaussian reference uncertainty model: Residual ~ Normal(0, 30 min)."""

    def __init__(self, mean_min: float = U0_MEAN_MIN, std_min: float = U0_STD_MIN) -> None:
        if std_min <= 0.0 or not np.isfinite(std_min):
            raise ValueError(f"std_min must be finite and positive, got {std_min!r}")
        if not np.isfinite(mean_min):
            raise ValueError(f"mean_min must be finite, got {mean_min!r}")
        self.mean_min = float(mean_min)
        self.std_min = float(std_min)

    def residual_quantile(self, q: float) -> float:
        """Return the q-th quantile of the residual distribution."""
        if not (0.0 < q < 1.0):
            raise ValueError(f"Quantile q must be in (0, 1), got {q!r}")
        return float(norm.ppf(q, loc=self.mean_min, scale=self.std_min))

    def prediction_intervals(
        self,
        predicted_delay_min: float | np.ndarray | Sequence[float],
        *,
        lower_q: float,
        upper_q: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (lower, upper) delay bounds = predicted_delay + residual quantiles."""
        if not (0.0 < lower_q < upper_q < 1.0):
            raise ValueError(
                f"Expected 0 < lower_q < upper_q < 1, got ({lower_q}, {upper_q})"
            )
        preds = np.asarray(predicted_delay_min, dtype=np.float64)
        lo_offset = self.residual_quantile(lower_q)
        hi_offset = self.residual_quantile(upper_q)
        return preds + lo_offset, preds + hi_offset

    def deadline_exceedance_prob(
        self,
        margin_min: float | np.ndarray | Sequence[float],
    ) -> float | np.ndarray:
        """Return P(residual > M) = 1 - NormalCDF((M - mean) / std) = NormalSF."""
        arr = np.asarray(margin_min, dtype=np.float64)
        z = (arr - self.mean_min) / self.std_min
        probs = norm.sf(z)
        if np.ndim(margin_min) == 0:
            return float(probs)
        return np.asarray(probs, dtype=np.float64)


@dataclass(frozen=True)
class BucketDistribution:
    """Empirical residual distribution for a single duration bucket (or pooled fallback)."""

    bucket_code: int  # 0..5 for duration buckets, -1 for pooled
    label: str
    description: str
    sorted_residuals: np.ndarray
    n_samples: int
    n_journeys: int
    used_pooled_fallback: bool
    stats: Mapping[str, float | int]

    def quantile(self, q: float) -> float:
        if not (0.0 <= q <= 1.0):
            raise ValueError(f"Quantile q must be in [0, 1], got {q!r}")
        return float(np.quantile(self.sorted_residuals, q, method=QUANTILE_METHOD))

    def quantiles(self, qs: Sequence[float]) -> np.ndarray:
        return np.asarray(
            np.quantile(self.sorted_residuals, qs, method=QUANTILE_METHOD),
            dtype=np.float64,
        )

    def exceedance_prob(self, margin_min: float | np.ndarray) -> float | np.ndarray:
        return empirical_exceedance_prob_sorted(self.sorted_residuals, margin_min)

    def sample(
        self,
        n_simulations: int,
        *,
        rng: np.random.Generator | None = None,
        seed: int | None = None,
    ) -> np.ndarray:
        """Draw residuals with replacement for Monte Carlo simulation."""
        if n_simulations <= 0:
            raise ValueError(f"n_simulations must be positive, got {n_simulations}")
        generator = rng if rng is not None else np.random.default_rng(seed)
        idx = generator.integers(0, self.sorted_residuals.size, size=n_simulations)
        return self.sorted_residuals[idx]


class EmpiricalDurationModel:
    """U1 — Duration-conditioned empirical residual distribution model.

    Constructs sorted empirical residual arrays per scheduled_segment_duration_min
    bucket from calibration residuals only, with pooled fallback when a bucket fails
    the pre-specified minimum support rule.
    """

    def __init__(
        self,
        *,
        buckets: Mapping[int, BucketDistribution],
        pooled: BucketDistribution,
        min_bucket_samples: int = DEFAULT_MIN_BUCKET_SAMPLES,
        min_bucket_journeys: int = DEFAULT_MIN_BUCKET_JOURNEYS,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.buckets: dict[int, BucketDistribution] = dict(buckets)
        self.pooled: BucketDistribution = pooled
        self.min_bucket_samples = int(min_bucket_samples)
        self.min_bucket_journeys = int(min_bucket_journeys)
        self.metadata: dict[str, Any] = dict(metadata or {})

    @classmethod
    def fit(
        cls,
        residuals: np.ndarray | pd.Series | Sequence[float],
        scheduled_durations_min: np.ndarray | pd.Series | Sequence[float],
        journey_ids: np.ndarray | pd.Series | Sequence[Any],
        *,
        min_bucket_samples: int = DEFAULT_MIN_BUCKET_SAMPLES,
        min_bucket_journeys: int = DEFAULT_MIN_BUCKET_JOURNEYS,
        metadata: Mapping[str, Any] | None = None,
    ) -> "EmpiricalDurationModel":
        """Calibrate U1 from calibration residuals, durations, and journey identifiers."""
        res = np.asarray(residuals, dtype=np.float64)
        if res.ndim != 1 or res.size == 0:
            raise ValueError("residuals must be a non-empty 1-D array")
        if not np.all(np.isfinite(res)):
            raise ValueError("Calibration residuals contain non-finite values")

        bucket_codes = get_duration_buckets(scheduled_durations_min)
        j_arr = np.asarray(journey_ids)
        if bucket_codes.shape != res.shape or j_arr.shape != res.shape:
            raise ValueError(
                "residuals, scheduled_durations_min, and journey_ids must share identical 1-D length"
            )

        pooled_sorted = np.sort(res).astype(np.float64, copy=True)
        pooled_journeys = int(pd.Series(j_arr).nunique())
        pooled_stats = _compute_distribution_stats(pooled_sorted, pooled_journeys)
        pooled_dist = BucketDistribution(
            bucket_code=-1,
            label="pooled",
            description="All calibration pairs (pooled fallback)",
            sorted_residuals=pooled_sorted,
            n_samples=int(pooled_sorted.size),
            n_journeys=pooled_journeys,
            used_pooled_fallback=False,
            stats=pooled_stats,
        )

        buckets: dict[int, BucketDistribution] = {}
        for code in DURATION_BUCKET_CODES:
            mask = bucket_codes == code
            n_samp = int(np.count_nonzero(mask))
            n_journ = int(pd.Series(j_arr[mask]).nunique()) if n_samp > 0 else 0
            meets_support = (n_samp >= min_bucket_samples) and (
                n_journ >= min_bucket_journeys
            )

            if meets_support:
                sorted_r = np.sort(res[mask]).astype(np.float64, copy=True)
                stats = _compute_distribution_stats(sorted_r, n_journ)
                used_fallback = False
            else:
                sorted_r = pooled_sorted
                stats = dict(pooled_stats)
                stats["raw_bucket_n_samples"] = n_samp
                stats["raw_bucket_n_journeys"] = n_journ
                used_fallback = True

            buckets[code] = BucketDistribution(
                bucket_code=code,
                label=bucket_label(code),
                description=bucket_description(code),
                sorted_residuals=sorted_r,
                n_samples=n_samp,
                n_journeys=n_journ,
                used_pooled_fallback=used_fallback,
                stats=stats,
            )

        meta = {
            "duration_edges": list(DURATION_EDGES),
            "duration_labels": list(DURATION_BUCKET_LABELS),
            "quantile_method": QUANTILE_METHOD,
            "min_bucket_samples": int(min_bucket_samples),
            "min_bucket_journeys": int(min_bucket_journeys),
            **(dict(metadata) if metadata else {}),
        }
        return cls(
            buckets=buckets,
            pooled=pooled_dist,
            min_bucket_samples=min_bucket_samples,
            min_bucket_journeys=min_bucket_journeys,
            metadata=meta,
        )

    def get_distribution(self, *, duration_min: float | None = None, bucket_code: int | None = None) -> BucketDistribution:
        """Look up the active empirical residual distribution for a duration or bucket code."""
        if bucket_code is None:
            if duration_min is None:
                return self.pooled
            code = get_duration_bucket(duration_min)
        else:
            code = int(bucket_code)
        return self.buckets.get(code, self.pooled)

    def prediction_intervals(
        self,
        predicted_delay_min: float | np.ndarray | Sequence[float],
        *,
        scheduled_durations_min: float | np.ndarray | Sequence[float] | None = None,
        bucket_codes: int | np.ndarray | Sequence[int] | None = None,
        lower_q: float,
        upper_q: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute delay prediction intervals without modifying point predictions.

        Estimated delay quantile = predicted_delay + corresponding residual quantile.
        """
        if not (0.0 <= lower_q < upper_q <= 1.0):
            raise ValueError(
                f"Expected 0 <= lower_q < upper_q <= 1, got ({lower_q}, {upper_q})"
            )
        preds = np.asarray(predicted_delay_min, dtype=np.float64)
        scalar_input = preds.ndim == 0
        preds_1d = np.atleast_1d(preds)

        if bucket_codes is not None:
            codes_1d = np.atleast_1d(np.asarray(bucket_codes, dtype=np.int8))
        elif scheduled_durations_min is not None:
            d_arr = np.atleast_1d(np.asarray(scheduled_durations_min, dtype=np.float64))
            codes_1d = get_duration_buckets(d_arr)
        else:
            raise ValueError("Provide either scheduled_durations_min or bucket_codes")

        if codes_1d.shape != preds_1d.shape:
            raise ValueError(
                f"predicted_delay_min {preds_1d.shape} and bucket_codes {codes_1d.shape} must align"
            )

        lo_offsets = np.empty(preds_1d.shape, dtype=np.float64)
        hi_offsets = np.empty(preds_1d.shape, dtype=np.float64)

        for code in np.unique(codes_1d):
            dist = self.buckets.get(int(code), self.pooled)
            q_lo, q_hi = dist.quantiles([lower_q, upper_q])
            mask = codes_1d == code
            lo_offsets[mask] = q_lo
            hi_offsets[mask] = q_hi

        lo = preds_1d + lo_offsets
        hi = preds_1d + hi_offsets
        if scalar_input:
            return lo[0:1], hi[0:1]
        return lo, hi

    def deadline_exceedance_prob(
        self,
        margin_min: float | np.ndarray | Sequence[float],
        *,
        scheduled_durations_min: float | np.ndarray | Sequence[float] | None = None,
        bucket_codes: int | np.ndarray | Sequence[int] | None = None,
    ) -> float | np.ndarray:
        """Compute empirical P(residual > M) directly from sorted calibration residuals."""
        if bucket_codes is None and scheduled_durations_min is None:
            return self.pooled.exceedance_prob(margin_min)

        scalar_margin = np.ndim(margin_min) == 0
        scalar_bucket = (
            (bucket_codes is not None and np.ndim(bucket_codes) == 0)
            or (
                bucket_codes is None
                and scheduled_durations_min is not None
                and np.ndim(scheduled_durations_min) == 0
            )
        )
        if scalar_margin and scalar_bucket:
            code = (
                int(bucket_codes)
                if bucket_codes is not None
                else get_duration_bucket(float(scheduled_durations_min))
            )
            dist = self.buckets.get(code, self.pooled)
            return float(dist.exceedance_prob(float(margin_min)))

        if bucket_codes is not None:
            codes_1d = np.atleast_1d(np.asarray(bucket_codes, dtype=np.int8))
        else:
            d_arr = np.atleast_1d(np.asarray(scheduled_durations_min, dtype=np.float64))
            codes_1d = get_duration_buckets(d_arr)

        margins_arr = np.asarray(margin_min, dtype=np.float64)
        if margins_arr.ndim == 0:
            margins_1d = np.full(codes_1d.shape, float(margins_arr), dtype=np.float64)
        else:
            margins_1d = np.broadcast_to(margins_arr, codes_1d.shape)

        probs = np.empty(codes_1d.shape, dtype=np.float64)
        for code in np.unique(codes_1d):
            dist = self.buckets.get(int(code), self.pooled)
            mask = codes_1d == code
            probs[mask] = dist.exceedance_prob(margins_1d[mask])
        return probs

    def sample_residuals(
        self,
        *,
        n_simulations: int,
        duration_min: float | None = None,
        bucket_code: int | None = None,
        rng: np.random.Generator | None = None,
        seed: int | None = None,
    ) -> np.ndarray:
        """Sample residuals with replacement from the matching bucket distribution."""
        dist = self.get_distribution(duration_min=duration_min, bucket_code=bucket_code)
        return dist.sample(n_simulations, rng=rng, seed=seed)

    def summary_dataframe(self) -> pd.DataFrame:
        """Build the residual summary table across all six duration buckets plus pooled."""
        rows: list[dict[str, Any]] = []
        for code in DURATION_BUCKET_CODES:
            d = self.buckets[code]
            s = d.stats
            rows.append(
                {
                    "bucket_code": code,
                    "duration_bucket": d.label,
                    "description": d.description,
                    "n_samples": d.n_samples,
                    "n_journeys": d.n_journeys,
                    "used_pooled_fallback": d.used_pooled_fallback,
                    "mean_min": s["mean_min"],
                    "median_min": s["median_min"],
                    "std_min": s["std_min"],
                    "min_min": s["min_min"],
                    "max_min": s["max_min"],
                    "q05_min": s["q05_min"],
                    "q10_min": s["q10_min"],
                    "q25_min": s["q25_min"],
                    "q50_min": s["q50_min"],
                    "q75_min": s["q75_min"],
                    "q90_min": s["q90_min"],
                    "q95_min": s["q95_min"],
                }
            )
        ps = self.pooled.stats
        rows.append(
            {
                "bucket_code": -1,
                "duration_bucket": "pooled",
                "description": self.pooled.description,
                "n_samples": self.pooled.n_samples,
                "n_journeys": self.pooled.n_journeys,
                "used_pooled_fallback": False,
                "mean_min": ps["mean_min"],
                "median_min": ps["median_min"],
                "std_min": ps["std_min"],
                "min_min": ps["min_min"],
                "max_min": ps["max_min"],
                "q05_min": ps["q05_min"],
                "q10_min": ps["q10_min"],
                "q25_min": ps["q25_min"],
                "q50_min": ps["q50_min"],
                "q75_min": ps["q75_min"],
                "q90_min": ps["q90_min"],
                "q95_min": ps["q95_min"],
            }
        )
        return pd.DataFrame(rows)

    def save(self, directory: Path | str) -> dict[str, Path]:
        """Persist calibrated sorted residual arrays (.npz) and metadata (.json)."""
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        arrays_path = out_dir / "u1_empirical_distributions.npz"
        meta_path = out_dir / "u1_distribution_metadata.json"

        arrays: dict[str, np.ndarray] = {"pooled": self.pooled.sorted_residuals}
        buckets_meta: dict[str, Any] = {}
        for code in DURATION_BUCKET_CODES:
            d = self.buckets[code]
            if not d.used_pooled_fallback:
                arrays[f"bucket_{code}"] = d.sorted_residuals
            buckets_meta[str(code)] = {
                "bucket_code": code,
                "label": d.label,
                "description": d.description,
                "n_samples": d.n_samples,
                "n_journeys": d.n_journeys,
                "used_pooled_fallback": d.used_pooled_fallback,
                "stats": dict(d.stats),
            }

        np.savez_compressed(arrays_path, **arrays)
        payload = {
            "model_type": "U1_empirical_duration_residuals",
            "min_bucket_samples": self.min_bucket_samples,
            "min_bucket_journeys": self.min_bucket_journeys,
            "metadata": self.metadata,
            "pooled": {
                "bucket_code": -1,
                "label": self.pooled.label,
                "description": self.pooled.description,
                "n_samples": self.pooled.n_samples,
                "n_journeys": self.pooled.n_journeys,
                "stats": dict(self.pooled.stats),
            },
            "buckets": buckets_meta,
        }
        with meta_path.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        return {"arrays": arrays_path, "metadata": meta_path}


def load_calibrated_u1(directory: Path | str) -> EmpiricalDurationModel:
    """Load a previously calibrated U1 model from disk."""
    in_dir = Path(directory)
    arrays_path = in_dir / "u1_empirical_distributions.npz"
    meta_path = in_dir / "u1_distribution_metadata.json"
    with meta_path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    with np.load(arrays_path) as data:
        pooled_arr = np.asarray(data["pooled"], dtype=np.float64)
        pooled_meta = payload["pooled"]
        pooled_dist = BucketDistribution(
            bucket_code=-1,
            label=str(pooled_meta["label"]),
            description=str(pooled_meta["description"]),
            sorted_residuals=pooled_arr,
            n_samples=int(pooled_meta["n_samples"]),
            n_journeys=int(pooled_meta["n_journeys"]),
            used_pooled_fallback=False,
            stats=dict(pooled_meta["stats"]),
        )
        buckets: dict[int, BucketDistribution] = {}
        for code in DURATION_BUCKET_CODES:
            bm = payload["buckets"][str(code)]
            used_fb = bool(bm["used_pooled_fallback"])
            arr = (
                pooled_arr
                if used_fb
                else np.asarray(data[f"bucket_{code}"], dtype=np.float64)
            )
            buckets[code] = BucketDistribution(
                bucket_code=code,
                label=str(bm["label"]),
                description=str(bm["description"]),
                sorted_residuals=arr,
                n_samples=int(bm["n_samples"]),
                n_journeys=int(bm["n_journeys"]),
                used_pooled_fallback=used_fb,
                stats=dict(bm["stats"]),
            )
    return EmpiricalDurationModel(
        buckets=buckets,
        pooled=pooled_dist,
        min_bucket_samples=int(payload["min_bucket_samples"]),
        min_bucket_journeys=int(payload["min_bucket_journeys"]),
        metadata=dict(payload.get("metadata", {})),
    )
