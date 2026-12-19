"""H6 U0 Gaussian reference and U1 duration-conditioned empirical residual models.

Implements strict identity binding, sorted float64 residual storage, pooled fallback
when a bucket fails (>=100 pairs AND >=20 distinct journeys), exact searchsorted(right)
exceedance counting, linear quantiles, checksum verification, and atomic staging/publish.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm

from .config import (
    DELAY_BUCKET_CODES,
    DELAY_BUCKET_LABELS,
    DELAY_EDGES,
    DURATION_BUCKET_CODES,
    DURATION_BUCKET_DESCRIPTIONS,
    DURATION_BUCKET_LABELS,
    DURATION_EDGES,
    MIN_BUCKET_JOURNEYS,
    MIN_BUCKET_SAMPLES,
    QUANTILE_METHOD,
    REPORTED_QUANTILES,
    U0_MEAN_MIN,
    U0_STD_MIN,
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_array_f64(arr: np.ndarray) -> str:
    """Deterministic SHA-256 of a contiguous little-endian float64 array."""
    c_arr = np.ascontiguousarray(arr, dtype="<f8")
    return sha256_bytes(c_arr.tobytes())


def sha256_file(path: Path | str, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def get_duration_bucket(duration_min: float) -> int:
    """Map one finite non-negative scheduled segment duration (min) to bucket 0..5."""
    if duration_min is None or isinstance(duration_min, (bool, np.bool_)):
        raise ValueError(f"scheduled_segment_duration_min must be numeric, got {duration_min!r}")
    val = float(duration_min)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"scheduled_segment_duration_min must be finite and >= 0, got {val!r}")
    return int(bisect_right(DURATION_EDGES, val))


def get_duration_buckets(durations: pd.Series | np.ndarray | Sequence[float]) -> np.ndarray:
    """Vectorized lower-inclusive duration bucketing on edges [30, 60, 120, 240, 480]."""
    if isinstance(durations, pd.Series):
        if durations.isna().any():
            raise ValueError(f"scheduled_segment_duration_min contains {int(durations.isna().sum())} nulls")
        arr = durations.to_numpy(dtype=np.float64, copy=False)
    else:
        arr = np.asarray(durations, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"scheduled_segment_duration_min must be 1-D, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("scheduled_segment_duration_min contains non-finite values")
    if arr.size > 0 and np.any(arr < 0.0):
        raise ValueError("scheduled_segment_duration_min contains negative values")
    edges = np.asarray(DURATION_EDGES, dtype=np.float64)
    return np.searchsorted(edges, arr, side="right").astype(np.int8)


def get_delay_buckets(delays: pd.Series | np.ndarray | Sequence[float]) -> np.ndarray:
    """Vectorized lower-inclusive current_delay_min bucketing on edges [0, 15, 30, 60, 120, 240]."""
    if isinstance(delays, pd.Series):
        if delays.isna().any():
            raise ValueError(f"current_delay_min contains {int(delays.isna().sum())} nulls")
        arr = delays.to_numpy(dtype=np.float64, copy=False)
    else:
        arr = np.asarray(delays, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"current_delay_min must be 1-D, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("current_delay_min contains non-finite values")
    edges = np.asarray(DELAY_EDGES, dtype=np.float64)
    return np.searchsorted(edges, arr, side="right").astype(np.int8)


def duration_bucket_label(code: int) -> str:
    if code not in DURATION_BUCKET_CODES:
        raise ValueError(f"Unknown duration bucket code: {code!r}")
    return DURATION_BUCKET_LABELS[code]


def delay_bucket_label(code: int) -> str:
    if code not in DELAY_BUCKET_CODES:
        raise ValueError(f"Unknown delay bucket code: {code!r}")
    return DELAY_BUCKET_LABELS[code]


def empirical_exceedance_prob_sorted(
    sorted_residuals: np.ndarray,
    margin_min: float | np.ndarray,
) -> float | np.ndarray:
    """Exact empirical P(R > M) = (N - searchsorted(sorted_R, M, side='right')) / N."""
    arr = np.asarray(sorted_residuals, dtype=np.float64)
    n = int(arr.size)
    if arr.ndim != 1 or n == 0:
        raise ValueError("sorted_residuals must be a non-empty 1-D float64 array")
    idx = np.searchsorted(arr, margin_min, side="right")
    prob = (n - idx) / float(n)
    if np.ndim(margin_min) == 0:
        return float(prob)
    return np.asarray(prob, dtype=np.float64)


def _compute_stats(sorted_residuals: np.ndarray, n_journeys: int) -> dict[str, float | int]:
    n = int(sorted_residuals.size)
    if n == 0:
        raise ValueError("Cannot compute distribution statistics on empty array")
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


def _assert_sorted_finite_f64(arr: np.ndarray, label: str) -> np.ndarray:
    if arr.dtype != np.float64:
        raise ValueError(f"{label} must have dtype float64, got {arr.dtype}")
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{label} must be non-empty 1-D array, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} contains non-finite values")
    if arr.size > 1 and np.any(arr[1:] < arr[:-1]):
        raise ValueError(f"{label} is not sorted in non-decreasing order")
    return arr


class GaussianBaselineU0:
    """U0 reference uncertainty model: Residual ~ Normal(0, 30 min)."""

    def __init__(self, mean_min: float = U0_MEAN_MIN, std_min: float = U0_STD_MIN) -> None:
        if not math.isfinite(mean_min):
            raise ValueError(f"mean_min must be finite, got {mean_min!r}")
        if not math.isfinite(std_min) or std_min <= 0.0:
            raise ValueError(f"std_min must be finite and positive, got {std_min!r}")
        self.mean_min = float(mean_min)
        self.std_min = float(std_min)

    def residual_quantile(self, q: float) -> float:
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
        """Compute intervals around unmodified H4 point prediction."""
        if not (0.0 < lower_q < upper_q < 1.0):
            raise ValueError(f"Require 0 < lower_q < upper_q < 1, got ({lower_q}, {upper_q})")
        preds = np.asarray(predicted_delay_min, dtype=np.float64)
        return preds + self.residual_quantile(lower_q), preds + self.residual_quantile(upper_q)

    def deadline_exceedance_prob(
        self,
        margin_min: float | np.ndarray | Sequence[float],
    ) -> float | np.ndarray:
        arr = np.asarray(margin_min, dtype=np.float64)
        probs = norm.sf((arr - self.mean_min) / self.std_min)
        if np.ndim(margin_min) == 0:
            return float(probs)
        return np.asarray(probs, dtype=np.float64)


@dataclass(frozen=True)
class IdentityBinding:
    """Explicit point-model identity binding carried by every saved U1 artifact."""

    intended_model_role: str
    intended_model_manifest_sha256: str
    source_fit_manifest_sha256s: tuple[str, ...]
    calibration_mode: str  # "replay" | "final_surrogate" | "continuity_original"
    surrogate_calibration_limitation: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "intended_model_role": self.intended_model_role,
            "intended_model_manifest_sha256": self.intended_model_manifest_sha256,
            "source_fit_manifest_sha256s": list(self.source_fit_manifest_sha256s),
            "calibration_mode": self.calibration_mode,
            "surrogate_calibration_limitation": self.surrogate_calibration_limitation,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "IdentityBinding":
        for key in (
            "intended_model_role",
            "intended_model_manifest_sha256",
            "source_fit_manifest_sha256s",
            "calibration_mode",
        ):
            if key not in data:
                raise ValueError(f"IdentityBinding missing required field {key!r}")
        intended_sha = str(data["intended_model_manifest_sha256"]).lower()
        if len(intended_sha) != 64:
            raise ValueError(f"Invalid intended_model_manifest_sha256: {intended_sha!r}")
        int(intended_sha, 16)
        src_shas = tuple(str(x).lower() for x in data["source_fit_manifest_sha256s"])
        if not src_shas:
            raise ValueError("source_fit_manifest_sha256s must be non-empty")
        for s in src_shas:
            if len(s) != 64:
                raise ValueError(f"Invalid source fit manifest sha256: {s!r}")
            int(s, 16)
        return cls(
            intended_model_role=str(data["intended_model_role"]),
            intended_model_manifest_sha256=intended_sha,
            source_fit_manifest_sha256s=src_shas,
            calibration_mode=str(data["calibration_mode"]),
            surrogate_calibration_limitation=(
                None
                if data.get("surrogate_calibration_limitation") is None
                else str(data["surrogate_calibration_limitation"])
            ),
        )


@dataclass(frozen=True)
class EmpiricalBucket:
    """Sorted empirical float64 residual distribution for one duration bucket or pooled."""

    bucket_code: int
    label: str
    description: str
    sorted_residuals: np.ndarray
    raw_n_samples: int
    raw_n_journeys: int
    effective_n_samples: int
    effective_n_journeys: int
    used_pooled_fallback: bool
    array_sha256: str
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


class DurationEmpiricalU1:
    """U1 duration-conditioned empirical residual model with strict identity verification."""

    ARTIFACT_FORMAT_VERSION = "H6-U1-research-v2"

    def __init__(
        self,
        *,
        buckets: Mapping[int, EmpiricalBucket],
        pooled: EmpiricalBucket,
        identity: IdentityBinding,
        min_bucket_samples: int = MIN_BUCKET_SAMPLES,
        min_bucket_journeys: int = MIN_BUCKET_JOURNEYS,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        if set(buckets.keys()) != set(DURATION_BUCKET_CODES):
            raise ValueError(
                f"Expected exact duration bucket codes {DURATION_BUCKET_CODES}, got {sorted(buckets.keys())}"
            )
        _assert_sorted_finite_f64(pooled.sorted_residuals, "pooled")
        for code in DURATION_BUCKET_CODES:
            _assert_sorted_finite_f64(buckets[code].sorted_residuals, f"bucket_{code}")
        self.buckets: dict[int, EmpiricalBucket] = dict(buckets)
        self.pooled: EmpiricalBucket = pooled
        self.identity: IdentityBinding = identity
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
        identity: IdentityBinding,
        min_bucket_samples: int = MIN_BUCKET_SAMPLES,
        min_bucket_journeys: int = MIN_BUCKET_JOURNEYS,
        metadata: Mapping[str, Any] | None = None,
    ) -> "DurationEmpiricalU1":
        """Fit U1 strictly on provided past-only residuals."""
        res = np.asarray(residuals, dtype=np.float64)
        if res.ndim != 1 or res.size == 0:
            raise ValueError("residuals must be a non-empty 1-D array")
        if not np.all(np.isfinite(res)):
            raise ValueError("residuals contain non-finite values")

        codes = get_duration_buckets(scheduled_durations_min)
        j_series = pd.Series(journey_ids)
        if j_series.isna().any():
            raise ValueError("journey_ids contain missing values")
        j_arr = j_series.to_numpy()
        if codes.shape != res.shape or j_arr.shape != res.shape:
            raise ValueError("residuals, scheduled_durations_min, and journey_ids must align")

        pooled_sorted = np.sort(res).astype(np.float64, copy=True)
        pooled_n = int(pooled_sorted.size)
        pooled_j = int(pd.Series(j_arr).nunique())
        pooled_sha = sha256_array_f64(pooled_sorted)
        pooled_stats = _compute_stats(pooled_sorted, pooled_j)
        pooled_bucket = EmpiricalBucket(
            bucket_code=-1,
            label="pooled",
            description="All calibration pairs (pooled fallback)",
            sorted_residuals=pooled_sorted,
            raw_n_samples=pooled_n,
            raw_n_journeys=pooled_j,
            effective_n_samples=pooled_n,
            effective_n_journeys=pooled_j,
            used_pooled_fallback=False,
            array_sha256=pooled_sha,
            stats=pooled_stats,
        )

        buckets: dict[int, EmpiricalBucket] = {}
        for code in DURATION_BUCKET_CODES:
            mask = codes == code
            raw_n = int(np.count_nonzero(mask))
            raw_j = int(pd.Series(j_arr[mask]).nunique()) if raw_n > 0 else 0
            meets_support = (raw_n >= int(min_bucket_samples)) and (
                raw_j >= int(min_bucket_journeys)
            )
            if meets_support:
                sorted_r = np.sort(res[mask]).astype(np.float64, copy=True)
                arr_sha = sha256_array_f64(sorted_r)
                stats = _compute_stats(sorted_r, raw_j)
                eff_n = raw_n
                eff_j = raw_j
                used_fb = False
            else:
                sorted_r = pooled_sorted
                arr_sha = pooled_sha
                stats = dict(pooled_stats)
                eff_n = pooled_n
                eff_j = pooled_j
                used_fb = True

            buckets[code] = EmpiricalBucket(
                bucket_code=code,
                label=DURATION_BUCKET_LABELS[code],
                description=DURATION_BUCKET_DESCRIPTIONS[code],
                sorted_residuals=sorted_r,
                raw_n_samples=raw_n,
                raw_n_journeys=raw_j,
                effective_n_samples=eff_n,
                effective_n_journeys=eff_j,
                used_pooled_fallback=used_fb,
                array_sha256=arr_sha,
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
            pooled=pooled_bucket,
            identity=identity,
            min_bucket_samples=min_bucket_samples,
            min_bucket_journeys=min_bucket_journeys,
            metadata=meta,
        )

    def verify_compatible_model_identity(self, model_manifest_sha256: str) -> None:
        """Fail loudly if caller attempts to apply U1 to an incompatible point model."""
        actual = str(model_manifest_sha256).lower()
        expected = self.identity.intended_model_manifest_sha256.lower()
        if actual != expected:
            raise ValueError(
                f"Incompatible H4 point-model identity for U1 artifact "
                f"({self.identity.intended_model_role}): expected {expected}, got {actual}"
            )

    def prediction_intervals(
        self,
        predicted_delay_min: float | np.ndarray | Sequence[float],
        *,
        scheduled_durations_min: float | np.ndarray | Sequence[float] | None = None,
        bucket_codes: int | np.ndarray | Sequence[int] | None = None,
        lower_q: float,
        upper_q: float,
        point_model_manifest_sha256: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (lower, upper) intervals while preserving unmodified H4 point predictions."""
        if point_model_manifest_sha256 is not None:
            self.verify_compatible_model_identity(point_model_manifest_sha256)
        if not (0.0 <= lower_q < upper_q <= 1.0):
            raise ValueError(f"Require 0 <= lower_q < upper_q <= 1, got ({lower_q}, {upper_q})")
        preds = np.asarray(predicted_delay_min, dtype=np.float64)
        preds_1d = np.atleast_1d(preds)
        if bucket_codes is not None:
            codes_1d = np.atleast_1d(np.asarray(bucket_codes, dtype=np.int8))
        elif scheduled_durations_min is not None:
            codes_1d = get_duration_buckets(np.atleast_1d(np.asarray(scheduled_durations_min, dtype=np.float64)))
        else:
            raise ValueError("Provide either scheduled_durations_min or bucket_codes")
        if codes_1d.shape != preds_1d.shape:
            raise ValueError(f"Shape mismatch: preds {preds_1d.shape} vs codes {codes_1d.shape}")

        lo_off = np.empty(preds_1d.shape, dtype=np.float64)
        hi_off = np.empty(preds_1d.shape, dtype=np.float64)
        for code in np.unique(codes_1d):
            dist = self.buckets[int(code)]
            q_lo, q_hi = dist.quantiles([lower_q, upper_q])
            mask = codes_1d == code
            lo_off[mask] = q_lo
            hi_off[mask] = q_hi
        return preds_1d + lo_off, preds_1d + hi_off

    def deadline_exceedance_prob(
        self,
        margin_min: float | np.ndarray | Sequence[float],
        *,
        scheduled_durations_min: float | np.ndarray | Sequence[float] | None = None,
        bucket_codes: int | np.ndarray | Sequence[int] | None = None,
        point_model_manifest_sha256: str | None = None,
    ) -> float | np.ndarray:
        """Exact empirical P(R > M) via searchsorted(right)."""
        if point_model_manifest_sha256 is not None:
            self.verify_compatible_model_identity(point_model_manifest_sha256)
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
            return float(self.buckets[code].exceedance_prob(float(margin_min)))

        if bucket_codes is not None:
            codes_1d = np.atleast_1d(np.asarray(bucket_codes, dtype=np.int8))
        else:
            codes_1d = get_duration_buckets(np.atleast_1d(np.asarray(scheduled_durations_min, dtype=np.float64)))
        m_arr = np.asarray(margin_min, dtype=np.float64)
        m_1d = np.full(codes_1d.shape, float(m_arr), dtype=np.float64) if m_arr.ndim == 0 else np.broadcast_to(m_arr, codes_1d.shape)

        out = np.empty(codes_1d.shape, dtype=np.float64)
        for code in np.unique(codes_1d):
            mask = codes_1d == code
            out[mask] = self.buckets[int(code)].exceedance_prob(m_1d[mask])
        return out

    def summary_dataframe(self) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for code in DURATION_BUCKET_CODES:
            b = self.buckets[code]
            s = b.stats
            rows.append(
                {
                    "bucket_code": code,
                    "duration_bucket": b.label,
                    "description": b.description,
                    "raw_n_samples": b.raw_n_samples,
                    "raw_n_journeys": b.raw_n_journeys,
                    "effective_n_samples": b.effective_n_samples,
                    "effective_n_journeys": b.effective_n_journeys,
                    "used_pooled_fallback": b.used_pooled_fallback,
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
        p = self.pooled
        ps = p.stats
        rows.append(
            {
                "bucket_code": -1,
                "duration_bucket": "pooled",
                "description": p.description,
                "raw_n_samples": p.raw_n_samples,
                "raw_n_journeys": p.raw_n_journeys,
                "effective_n_samples": p.effective_n_samples,
                "effective_n_journeys": p.effective_n_journeys,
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

    def save(self, directory: Path | str, *, overwrite: bool = False) -> dict[str, Any]:
        """Stage, validate, and atomically publish U1 arrays + metadata with checksums."""
        out_dir = Path(directory)
        arrays_path = out_dir / "u1_empirical_distributions.npz"
        meta_path = out_dir / "u1_distribution_metadata.json"
        if not overwrite and (arrays_path.exists() or meta_path.exists()):
            raise FileExistsError(
                f"U1 artifacts already exist in {out_dir}; refusing to overwrite prior run"
            )
        out_dir.mkdir(parents=True, exist_ok=True)

        stage_dir = Path(tempfile.mkdtemp(prefix=".u1_stage_", dir=str(out_dir.parent)))
        try:
            stage_arrays = stage_dir / "u1_empirical_distributions.npz"
            stage_meta = stage_dir / "u1_distribution_metadata.json"

            arrays: dict[str, np.ndarray] = {"pooled": self.pooled.sorted_residuals}
            buckets_meta: dict[str, Any] = {}
            for code in DURATION_BUCKET_CODES:
                b = self.buckets[code]
                if not b.used_pooled_fallback:
                    arrays[f"bucket_{code}"] = b.sorted_residuals
                buckets_meta[str(code)] = {
                    "bucket_code": code,
                    "label": b.label,
                    "description": b.description,
                    "raw_n_samples": b.raw_n_samples,
                    "raw_n_journeys": b.raw_n_journeys,
                    "effective_n_samples": b.effective_n_samples,
                    "effective_n_journeys": b.effective_n_journeys,
                    "used_pooled_fallback": b.used_pooled_fallback,
                    "array_sha256": b.array_sha256,
                    "stats": dict(b.stats),
                }

            np.savez_compressed(stage_arrays, **arrays)
            arrays_file_sha = sha256_file(stage_arrays)

            payload = {
                "artifact_format_version": self.ARTIFACT_FORMAT_VERSION,
                "model_type": "U1_empirical_duration_residuals",
                "duration_edges": list(DURATION_EDGES),
                "quantile_method": QUANTILE_METHOD,
                "min_bucket_samples": self.min_bucket_samples,
                "min_bucket_journeys": self.min_bucket_journeys,
                "identity_binding": self.identity.to_dict(),
                "arrays_file": "u1_empirical_distributions.npz",
                "arrays_file_sha256": arrays_file_sha,
                "metadata": self.metadata,
                "pooled": {
                    "bucket_code": -1,
                    "label": self.pooled.label,
                    "description": self.pooled.description,
                    "raw_n_samples": self.pooled.raw_n_samples,
                    "raw_n_journeys": self.pooled.raw_n_journeys,
                    "effective_n_samples": self.pooled.effective_n_samples,
                    "effective_n_journeys": self.pooled.effective_n_journeys,
                    "array_sha256": self.pooled.array_sha256,
                    "stats": dict(self.pooled.stats),
                },
                "buckets": buckets_meta,
            }
            stage_meta.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

            # Validate staged artifact round-trip before publishing.
            reloaded = load_u1(
                stage_dir,
                expected_model_manifest_sha256=self.identity.intended_model_manifest_sha256,
            )
            verify_u1_parity(self, reloaded)

            os.replace(stage_arrays, arrays_path)
            os.replace(stage_meta, meta_path)
            return {
                "arrays_path": arrays_path,
                "metadata_path": meta_path,
                "arrays_sha256": sha256_file(arrays_path),
                "metadata_sha256": sha256_file(meta_path),
            }
        finally:
            if stage_dir.exists():
                shutil.rmtree(stage_dir, ignore_errors=True)


def load_u1(
    directory: Path | str,
    *,
    expected_model_manifest_sha256: str | None = None,
) -> DurationEmpiricalU1:
    """Load and strictly verify a saved U1 artifact (checksums, sort order, identity)."""
    in_dir = Path(directory)
    arrays_path = in_dir / "u1_empirical_distributions.npz"
    meta_path = in_dir / "u1_distribution_metadata.json"
    if not arrays_path.is_file() or not meta_path.is_file():
        raise FileNotFoundError(f"Missing U1 artifact files in {in_dir}")

    payload = json.loads(meta_path.read_text(encoding="utf-8"))
    if payload.get("artifact_format_version") != DurationEmpiricalU1.ARTIFACT_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported U1 artifact_format_version: {payload.get('artifact_format_version')!r}"
        )
    if tuple(float(x) for x in payload.get("duration_edges", [])) != DURATION_EDGES:
        raise ValueError("Duration edges in U1 metadata do not match frozen contract")
    if payload.get("quantile_method") != QUANTILE_METHOD:
        raise ValueError(f"Unexpected quantile_method: {payload.get('quantile_method')!r}")

    expected_file_sha = str(payload["arrays_file_sha256"]).lower()
    actual_file_sha = sha256_file(arrays_path)
    if actual_file_sha != expected_file_sha:
        raise ValueError(
            f"U1 arrays file SHA-256 mismatch: expected {expected_file_sha}, got {actual_file_sha}"
        )

    identity = IdentityBinding.from_dict(payload["identity_binding"])
    if expected_model_manifest_sha256 is not None:
        if identity.intended_model_manifest_sha256.lower() != expected_model_manifest_sha256.lower():
            raise ValueError(
                f"U1 identity mismatch: artifact is bound to "
                f"{identity.intended_model_manifest_sha256}, caller expected {expected_model_manifest_sha256}"
            )

    with np.load(arrays_path) as data:
        if "pooled" not in data:
            raise ValueError("U1 arrays file missing 'pooled' array")
        pooled_arr = _assert_sorted_finite_f64(np.asarray(data["pooled"]), "pooled")
        pm = payload["pooled"]
        pooled_sha = sha256_array_f64(pooled_arr)
        if pooled_sha != str(pm["array_sha256"]).lower():
            raise ValueError("Pooled residual array SHA-256 mismatch")
        if int(pooled_arr.size) != int(pm["effective_n_samples"]):
            raise ValueError("Pooled residual array length mismatch")

        pooled_bucket = EmpiricalBucket(
            bucket_code=-1,
            label=str(pm["label"]),
            description=str(pm["description"]),
            sorted_residuals=pooled_arr.copy(),
            raw_n_samples=int(pm["raw_n_samples"]),
            raw_n_journeys=int(pm["raw_n_journeys"]),
            effective_n_samples=int(pm["effective_n_samples"]),
            effective_n_journeys=int(pm["effective_n_journeys"]),
            used_pooled_fallback=False,
            array_sha256=pooled_sha,
            stats=dict(pm["stats"]),
        )

        buckets: dict[int, EmpiricalBucket] = {}
        for code in DURATION_BUCKET_CODES:
            bm = payload["buckets"][str(code)]
            used_fb = bool(bm["used_pooled_fallback"])
            if used_fb:
                arr = pooled_bucket.sorted_residuals
            else:
                key = f"bucket_{code}"
                if key not in data:
                    raise ValueError(f"U1 arrays file missing '{key}'")
                arr = _assert_sorted_finite_f64(np.asarray(data[key]), key).copy()
            arr_sha = sha256_array_f64(arr)
            if arr_sha != str(bm["array_sha256"]).lower():
                raise ValueError(f"Bucket {code} residual array SHA-256 mismatch")
            if int(arr.size) != int(bm["effective_n_samples"]):
                raise ValueError(f"Bucket {code} residual array length mismatch")
            buckets[code] = EmpiricalBucket(
                bucket_code=code,
                label=str(bm["label"]),
                description=str(bm["description"]),
                sorted_residuals=arr,
                raw_n_samples=int(bm["raw_n_samples"]),
                raw_n_journeys=int(bm["raw_n_journeys"]),
                effective_n_samples=int(bm["effective_n_samples"]),
                effective_n_journeys=int(bm["effective_n_journeys"]),
                used_pooled_fallback=used_fb,
                array_sha256=arr_sha,
                stats=dict(bm["stats"]),
            )

    return DurationEmpiricalU1(
        buckets=buckets,
        pooled=pooled_bucket,
        identity=identity,
        min_bucket_samples=int(payload["min_bucket_samples"]),
        min_bucket_journeys=int(payload["min_bucket_journeys"]),
        metadata=dict(payload.get("metadata", {})),
    )


def verify_u1_parity(a: DurationEmpiricalU1, b: DurationEmpiricalU1) -> None:
    """Assert exact array, checksum, quantile, fallback, and identity parity between two U1 models."""
    if a.identity != b.identity:
        raise AssertionError(f"Identity mismatch: {a.identity} != {b.identity}")
    if not np.array_equal(a.pooled.sorted_residuals, b.pooled.sorted_residuals):
        raise AssertionError("Pooled sorted residual arrays differ")
    for code in DURATION_BUCKET_CODES:
        ba, bb = a.buckets[code], b.buckets[code]
        if ba.used_pooled_fallback != bb.used_pooled_fallback:
            raise AssertionError(f"Bucket {code} fallback flag differs")
        if ba.raw_n_samples != bb.raw_n_samples or ba.raw_n_journeys != bb.raw_n_journeys:
            raise AssertionError(f"Bucket {code} raw support differs")
        if not np.array_equal(ba.sorted_residuals, bb.sorted_residuals):
            raise AssertionError(f"Bucket {code} sorted residual arrays differ")
        qa = ba.quantiles(REPORTED_QUANTILES)
        qb = bb.quantiles(REPORTED_QUANTILES)
        if not np.allclose(qa, qb, atol=0.0, rtol=0.0):
            raise AssertionError(f"Bucket {code} quantiles differ")
