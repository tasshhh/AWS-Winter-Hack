"""Core metrics, aggregations, bucketing, ranking, and bootstrap for Stage 3C (evaluation).

Error sign convention (frozen across Stage 3A/3B/3C):
    e_i = actual_delay_min_i - predicted_delay_min_i
    a_i = abs(e_i)
Positive bias means the train arrived later than predicted.
Negative bias means the train arrived earlier than predicted.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

CONTRACT_VERSION = "3C-v1"
RELEASE_NAME = "V2.2"

CAT: tuple[str, ...] = (
    "train_no",
    "train_type_normalized",
    "current_station_code",
    "destination_station_code",
    "current_zone",
    "destination_zone",
)
NUM: tuple[str, ...] = (
    "current_delay_min",
    "scheduled_segment_duration_min",
)
FEATURES: tuple[str, ...] = CAT + NUM
IDS: tuple[str, ...] = (
    "sample_id",
    "journey_id",
    "trigger_id",
    "destination_event_id",
)
LABELS: tuple[str, ...] = (
    "target_arrival_delay_min",
    "target_delay_change_min",
)
PRED_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "predicted_change_min",
    "predicted_delay_min",
)

EXPERIMENT_ORDER: tuple[str, ...] = ("G1", "G4", "G5", "G2", "G3")
EXPERIMENT_REGISTRY: Mapping[str, tuple[str, str, str]] = {
    "G1": ("change", "MAE", "pair"),
    "G4": ("change", "MAE", "sqrt_journey"),
    "G5": ("change", "MAE", "equal_journey"),
    "G2": ("direct", "MAE", "pair"),
    "G3": ("change", "RMSE", "pair"),
}

EXPECTED_H4_CONFIG_ID = "H4_s1_k10"
EXPECTED_H4_VARIANT = "H4"
EXPECTED_H4_MIN_SUPPORT = 1
EXPECTED_H4_K = 10.0
EXPECTED_H4_MODEL_SHA256 = "fe262467bc763770b7e58019a7baf91f545353b569346d51021af1b66d170428"

BENCHMARK_POPULATION: Mapping[str, int] = {
    "pairs": 1_518_787,
    "journeys": 15_702,
    "trains": 1_683,
}

BENCHMARK_REFERENCES: Mapping[str, Mapping[str, float]] = {
    "M0": {
        "pair_mae": 28.25351020,
        "journey_mae": 21.36725216,
        "bias": 19.61707863,
    },
    "H4_s1_k10": {
        "pair_mae": 19.73518360,
        "journey_mae": 15.86856194,
        "bias": 4.26485705,
    },
}
BENCHMARK_TOLERANCE = 1e-6

HISTORICAL_AUDIT_EXPECTATIONS: Mapping[str, Any] = {
    "total_trains": 1_683,
    "h4_worse_than_m0_trains": 254,
    "trains_ge10_journeys": 923,
    "h4_worse_than_m0_trains_ge10": 76,
    "h4_worse_than_m0_pair_pct": 32.33,
    "h4_worse_than_m0_pair_pct_tol": 0.05,
    "train_12004": {
        "train_no": "12004",
        "pairs": 315,
        "journeys": 15,
        "m0_mae": 27.31,
        "h4_mae": 20.21,
        "mae_tol": 0.01,
    },
}

IDENTITY_TOLERANCE = 1e-8
REGRESSION_TOLERANCE = 1e-8
TINY_GROUP_JOURNEY_THRESHOLD = 10

DELAY_EDGES: tuple[float, ...] = (0.0, 15.0, 30.0, 60.0, 120.0, 240.0)
DURATION_EDGES: tuple[float, ...] = (30.0, 60.0, 120.0, 240.0, 480.0)

DELAY_BUCKET_LABELS: tuple[str, ...] = (
    "0:(-inf, 0)",
    "1:[0, 15)",
    "2:[15, 30)",
    "3:[30, 60)",
    "4:[60, 120)",
    "5:[120, 240)",
    "6:[240, +inf)",
)
DURATION_BUCKET_LABELS: tuple[str, ...] = (
    "0:[0, 30)",
    "1:[30, 60)",
    "2:[60, 120)",
    "3:[120, 240)",
    "4:[240, 480)",
    "5:[480, +inf)",
)
L1_SUPPORT_BINS: tuple[str, ...] = ("0", "1-2", "3-5", "6-10", "11-20", "21+")
JOURNEY_PAIR_BINS: tuple[str, ...] = ("1", "2-10", "11-50", "51-100", "101+")
SERVICE_JOURNEY_BINS: tuple[str, ...] = ("1-2", "3-9", ">=10")
SIGNED_ERROR_BINS: tuple[str, ...] = (
    "underprediction (e > 0)",
    "exact (|e| <= 1e-8)",
    "overprediction (e < 0)",
)

WITHIN_THRESHOLDS_MIN: tuple[float, ...] = (5.0, 10.0, 15.0)
DEFAULT_BOOTSTRAP_REPLICATES = 1_000
DEFAULT_BOOTSTRAP_SEED = 42

SAFE_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
SHA256_HEX_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def validate_safe_name(value: str, label: str) -> str:
    """Validate that a run_id or comparison_id is a safe single directory name."""
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a non-empty string, got {value!r}")
    if "/" in value or "\\" in value or ".." in value or value in {".", ".."}:
        raise ValueError(
            f"{label} must be a safe single directory name without path separators: {value!r}"
        )
    if not SAFE_NAME_PATTERN.match(value):
        raise ValueError(
            f"{label} {value!r} does not match allowed pattern {SAFE_NAME_PATTERN.pattern}"
        )
    return value


def is_valid_sha256(value: Any) -> bool:
    return isinstance(value, str) and bool(SHA256_HEX_PATTERN.match(value))


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file in 1 MiB chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(1 << 20)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def sha256_canonical_json(payload: Any) -> str:
    """Compute SHA-256 of sorted-key compact UTF-8 JSON with finite numbers only."""
    clean = ensure_json_finite(payload)
    encoded = json.dumps(
        clean,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def ensure_json_finite(value: Any, path: str = "root") -> Any:
    """Recursively validate and convert values to JSON-safe finite primitives."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if not math.isfinite(fval):
            raise ValueError(f"Non-finite floating-point value at {path}: {value!r}")
        return fval
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise ValueError(f"Non-string JSON key at {path}: {k!r}")
            out[k] = ensure_json_finite(v, f"{path}.{k}")
        return out
    if isinstance(value, (list, tuple)):
        return [ensure_json_finite(item, f"{path}[{idx}]") for idx, item in enumerate(value)]
    if isinstance(value, np.ndarray):
        return ensure_json_finite(value.tolist(), path)
    raise ValueError(f"Unsupported non-JSON type {type(value).__name__} at {path}")


def _validate_1d_finite(name: str, values: Any) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
    if arr.size > 0 and not np.all(np.isfinite(arr)):
        bad = int(np.count_nonzero(~np.isfinite(arr)))
        raise ValueError(f"{name} contains {bad} non-finite value(s)")
    return arr


def compute_signed_errors(
    actual_delay_min: Sequence[float] | np.ndarray,
    predicted_delay_min: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Compute signed error e = actual - predicted.

    Positive error/bias means the train arrived later than predicted.
    Negative error/bias means the train arrived earlier than predicted.
    """
    actual = _validate_1d_finite("actual_delay_min", actual_delay_min)
    predicted = _validate_1d_finite("predicted_delay_min", predicted_delay_min)
    if actual.shape != predicted.shape:
        raise ValueError(
            f"Shape mismatch: actual_delay_min={actual.shape} vs predicted_delay_min={predicted.shape}"
        )
    return actual - predicted


def compute_gain(reference_mae: float, candidate_mae: float) -> tuple[float, float | None]:
    """Compute (gain_min, gain_pct) where gain = reference_mae - candidate_mae.

    Returns gain_pct = None when reference_mae == 0 (zero denominator).
    """
    ref = float(reference_mae)
    cand = float(candidate_mae)
    if not (math.isfinite(ref) and math.isfinite(cand)):
        raise ValueError(
            f"MAE values must be finite for gain calculation: ref={ref!r}, cand={cand!r}"
        )
    gain = ref - cand
    if ref == 0.0:
        return gain, None
    return gain, 100.0 * gain / ref


def classify_delta(delta: float, tol: float = REGRESSION_TOLERANCE) -> str:
    """Classify delta = mae(candidate) - mae(reference) with tolerance tol."""
    d = float(delta)
    if not math.isfinite(d):
        raise ValueError(f"Non-finite delta: {delta!r}")
    if d > tol:
        return "worse"
    if d < -tol:
        return "better"
    return "tie"


def bucket_delay(values: Sequence[float] | np.ndarray | pd.Series) -> np.ndarray:
    """Map current_delay_min via right insertion into [0, 15, 30, 60, 120, 240]."""
    arr = _validate_1d_finite("current_delay_min", values)
    edges = np.asarray(DELAY_EDGES, dtype=np.float64)
    return np.searchsorted(edges, arr, side="right").astype(np.int8)


def bucket_duration(values: Sequence[float] | np.ndarray | pd.Series) -> np.ndarray:
    """Map scheduled_segment_duration_min via right insertion into [30, 60, 120, 240, 480]."""
    arr = _validate_1d_finite("scheduled_segment_duration_min", values)
    if arr.size > 0 and bool(np.any(arr < 0.0)):
        raise ValueError(
            f"scheduled_segment_duration_min contains negative value(s) (min={float(np.min(arr))!r})"
        )
    edges = np.asarray(DURATION_EDGES, dtype=np.float64)
    return np.searchsorted(edges, arr, side="right").astype(np.int8)


def classify_l1_support_bin(l1_counts: Sequence[int] | np.ndarray) -> np.ndarray:
    """Map integer L1 historical journey counts to 0, 1-2, 3-5, 6-10, 11-20, 21+."""
    arr = np.asarray(l1_counts, dtype=np.int64)
    if arr.ndim != 1:
        raise ValueError(f"l1_counts must be 1-D, got shape {arr.shape}")
    if arr.size > 0 and bool(np.any(arr < 0)):
        raise ValueError("l1_counts cannot contain negative values")
    out = np.empty(arr.shape[0], dtype=object)
    out[arr == 0] = "0"
    out[(arr >= 1) & (arr <= 2)] = "1-2"
    out[(arr >= 3) & (arr <= 5)] = "3-5"
    out[(arr >= 6) & (arr <= 10)] = "6-10"
    out[(arr >= 11) & (arr <= 20)] = "11-20"
    out[arr >= 21] = "21+"
    return out


def classify_journey_pair_bin(pair_counts: Sequence[int] | np.ndarray) -> np.ndarray:
    """Map pairs-per-validation-journey counts to 1, 2-10, 11-50, 51-100, 101+."""
    arr = np.asarray(pair_counts, dtype=np.int64)
    if arr.ndim != 1:
        raise ValueError(f"pair_counts must be 1-D, got shape {arr.shape}")
    if arr.size > 0 and bool(np.any(arr < 1)):
        raise ValueError("journey pair counts must be >= 1")
    out = np.empty(arr.shape[0], dtype=object)
    out[arr == 1] = "1"
    out[(arr >= 2) & (arr <= 10)] = "2-10"
    out[(arr >= 11) & (arr <= 50)] = "11-50"
    out[(arr >= 51) & (arr <= 100)] = "51-100"
    out[arr >= 101] = "101+"
    return out


def classify_service_journey_bin(journey_counts: Sequence[int] | np.ndarray) -> np.ndarray:
    """Map distinct validation journeys per train_no to 1-2, 3-9, >=10."""
    arr = np.asarray(journey_counts, dtype=np.int64)
    if arr.ndim != 1:
        raise ValueError(f"journey_counts must be 1-D, got shape {arr.shape}")
    if arr.size > 0 and bool(np.any(arr < 1)):
        raise ValueError("service journey counts must be >= 1")
    out = np.empty(arr.shape[0], dtype=object)
    out[(arr >= 1) & (arr <= 2)] = "1-2"
    out[(arr >= 3) & (arr <= 9)] = "3-9"
    out[arr >= 10] = ">=10"
    return out


def classify_signed_error_regime(
    errors: Sequence[float] | np.ndarray,
    *,
    tol: float = REGRESSION_TOLERANCE,
) -> np.ndarray:
    """Classify per-row signed error e = actual - predicted into under/exact/overprediction."""
    arr = _validate_1d_finite("errors", errors)
    out = np.full(arr.shape[0], "exact (|e| <= 1e-8)", dtype=object)
    out[arr > tol] = "underprediction (e > 0)"
    out[arr < -tol] = "overprediction (e < 0)"
    return out


def compute_aggregate_metrics(
    actual_delay_min: Sequence[float] | np.ndarray,
    predicted_delay_min: Sequence[float] | np.ndarray,
    journey_ids: Sequence[int] | np.ndarray,
    train_nos: Sequence[str] | np.ndarray,
) -> dict[str, Any]:
    """Compute exact unweighted pair, journey, and train-number metrics on aligned 1-D arrays.

    Definitions:
      - e = actual - predicted, a = abs(e)
      - pair_mae = mean(a)
      - journey_mae = mean(group_mean(a, journey_id))
      - train_mae = mean(group_mean(a, train_no))
      - p50, p90, p95 = np.quantile(a, [0.5, 0.9, 0.95], method="linear")
      - within_k = mean(a <= k) for k in (5, 10, 15)
    """
    e = compute_signed_errors(actual_delay_min, predicted_delay_min)
    n = int(e.size)
    j_arr = np.asarray(journey_ids, dtype=np.int64)
    t_arr = np.asarray(train_nos, dtype=object)
    if j_arr.shape != e.shape or t_arr.shape != e.shape:
        raise ValueError(
            f"Input length mismatch: e={e.shape}, journey_ids={j_arr.shape}, train_nos={t_arr.shape}"
        )
    if n == 0:
        raise ValueError("Cannot compute aggregate metrics on an empty population")
    if any(v is None or (isinstance(v, float) and math.isnan(v)) for v in t_arr.tolist()):
        raise ValueError("train_nos contains missing/null values")

    t_str = np.array([str(v) for v in t_arr.tolist()], dtype=object)
    abs_e = np.abs(e)
    pair_mae = float(np.mean(abs_e))
    bias = float(np.mean(e))
    rmse = float(math.sqrt(float(np.mean(e * e))))
    q50, q90, q95 = np.quantile(abs_e, [0.5, 0.9, 0.95], method="linear")

    frame = pd.DataFrame({"journey_id": j_arr, "train_no": t_str, "abs_e": abs_e})
    per_journey = frame.groupby("journey_id", sort=False)["abs_e"].mean()
    per_train = frame.groupby("train_no", sort=False)["abs_e"].mean()

    return {
        "pair_count": n,
        "journey_count": int(per_journey.size),
        "train_count": int(per_train.size),
        "pair_mae": pair_mae,
        "journey_mae": float(per_journey.mean()),
        "train_mae": float(per_train.mean()),
        "rmse": rmse,
        "bias": bias,
        "p50_ae": float(q50),
        "p90_ae": float(q90),
        "p95_ae": float(q95),
        "within_5_min": float(np.mean(abs_e <= 5.0)),
        "within_10_min": float(np.mean(abs_e <= 10.0)),
        "within_15_min": float(np.mean(abs_e <= 15.0)),
    }


@dataclass(frozen=True)
class PairedBootstrapResult:
    """Paired journey-clustered 95% percentile bootstrap interval for pair MAE gain."""

    candidate_run_id: str
    candidate_experiment: str
    reference: str
    point_gain_min: float
    ci_low_min: float
    ci_high_min: float
    n_journeys: int
    n_samples: int
    replicates: int
    seed: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_run_id": self.candidate_run_id,
            "candidate_experiment": self.candidate_experiment,
            "reference": self.reference,
            "point_gain_min": float(self.point_gain_min),
            "ci_low_min": float(self.ci_low_min),
            "ci_high_min": float(self.ci_high_min),
            "n_journeys": int(self.n_journeys),
            "n_samples": int(self.n_samples),
            "replicates": int(self.replicates),
            "seed": int(self.seed),
            "note": (
                "Exploratory validation estimate after early stopping, clustered by "
                "journey_id with related services and repeated comparisons; do not "
                "claim test performance."
            ),
        }


def compute_paired_journey_bootstrap(
    journey_diff_sums: Mapping[int, float],
    journey_counts: Mapping[int, int],
    *,
    candidate_run_id: str = "candidate",
    candidate_experiment: str = "candidate",
    reference: str = "M0",
    n_replicates: int = DEFAULT_BOOTSTRAP_REPLICATES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> PairedBootstrapResult:
    """Compute paired 95% journey-clustered bootstrap CI for MAE(ref) - MAE(cand).

    For each journey j:
      diff_sum_j = sum_{i in j} (|e_ref_i| - |e_cand_i|)
      count_j    = number of validation rows in journey j

    Resamples whole journey indices with replacement (`n_replicates`, `seed`),
    dividing resampled total gain by resampled total row count, and reports
    percentile bounds at 2.5% and 97.5% (`method="linear"`).
    """
    if set(journey_diff_sums.keys()) != set(journey_counts.keys()):
        raise ValueError("journey_diff_sums and journey_counts must have identical journey keys")
    if isinstance(n_replicates, bool) or not isinstance(n_replicates, int) or n_replicates <= 0:
        raise ValueError(f"n_replicates must be a positive integer, got {n_replicates!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}")

    j_ids = sorted(int(k) for k in journey_counts.keys())
    n_journeys = len(j_ids)
    if n_journeys == 0:
        raise ValueError("Cannot compute bootstrap interval with zero journeys")

    diffs = np.array([float(journey_diff_sums[j]) for j in j_ids], dtype=np.float64)
    counts = np.array([int(journey_counts[j]) for j in j_ids], dtype=np.int64)
    if not np.all(np.isfinite(diffs)):
        raise ValueError("journey_diff_sums contains non-finite values")
    if bool(np.any(counts <= 0)):
        raise ValueError("journey_counts must be strictly positive for every journey")

    total_samples = int(np.sum(counts))
    point_gain = float(np.sum(diffs) / float(total_samples))

    rng = np.random.default_rng(seed)
    rep_gains = np.empty(n_replicates, dtype=np.float64)
    for rep in range(n_replicates):
        idx = rng.integers(0, n_journeys, size=n_journeys)
        rep_gains[rep] = float(np.sum(diffs[idx]) / float(np.sum(counts[idx])))

    ci_low, ci_high = np.percentile(rep_gains, [2.5, 97.5], method="linear")
    return PairedBootstrapResult(
        candidate_run_id=str(candidate_run_id),
        candidate_experiment=str(candidate_experiment),
        reference=str(reference),
        point_gain_min=point_gain,
        ci_low_min=float(ci_low),
        ci_high_min=float(ci_high),
        n_journeys=n_journeys,
        n_samples=total_samples,
        replicates=n_replicates,
        seed=seed,
    )


def rank_leaderboard(rows: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Rank models deterministically on unrounded validation pair MAE.

    Tie-breakers:
      1. pair_mae (ascending)
      2. p90_ae (ascending)
      3. journey_mae (ascending)
      4. experiment (ascending lexicographical)
      5. run_id (ascending lexicographical)

    Also identifies separate winners for pair_mae, journey_mae, and train_mae.
    """
    if not rows:
        raise ValueError("Cannot rank an empty leaderboard")

    df = pd.DataFrame([dict(r) for r in rows])
    required = {
        "run_id",
        "experiment",
        "pair_mae",
        "journey_mae",
        "train_mae",
        "p90_ae",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Leaderboard rows missing required columns: {sorted(missing)}")

    m0_rows = df.loc[df["run_id"] == "M0"]
    h4_rows = df.loc[df["run_id"] == EXPECTED_H4_CONFIG_ID]
    if len(m0_rows) != 1 or len(h4_rows) != 1:
        raise ValueError(
            f"Leaderboard must include exactly one M0 and one {EXPECTED_H4_CONFIG_ID} row; "
            f"found M0={len(m0_rows)}, {EXPECTED_H4_CONFIG_ID}={len(h4_rows)}"
        )

    m0_mae = float(m0_rows.iloc[0]["pair_mae"])
    h4_mae = float(h4_rows.iloc[0]["pair_mae"])

    g_m0_min, g_m0_pct = [], []
    g_h4_min, g_h4_pct = [], []
    for mae_val in df["pair_mae"].to_numpy(dtype=np.float64):
        gm, gmp = compute_gain(m0_mae, float(mae_val))
        gh, ghp = compute_gain(h4_mae, float(mae_val))
        g_m0_min.append(gm)
        g_m0_pct.append(gmp)
        g_h4_min.append(gh)
        g_h4_pct.append(ghp)

    df["gain_vs_m0_min"] = g_m0_min
    df["gain_vs_m0_pct"] = g_m0_pct
    df["gain_vs_h4_min"] = g_h4_min
    df["gain_vs_h4_pct"] = g_h4_pct

    df = df.sort_values(
        by=["pair_mae", "p90_ae", "journey_mae", "experiment", "run_id"],
        ascending=[True, True, True, True, True],
        kind="mergesort",
    ).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1, dtype=np.int64)

    pair_winner_run = str(df.iloc[0]["run_id"])
    journey_sorted = df.sort_values(
        by=["journey_mae", "pair_mae", "p90_ae", "experiment", "run_id"],
        ascending=[True, True, True, True, True],
        kind="mergesort",
    )
    journey_winner_run = str(journey_sorted.iloc[0]["run_id"])
    train_sorted = df.sort_values(
        by=["train_mae", "pair_mae", "p90_ae", "experiment", "run_id"],
        ascending=[True, True, True, True, True],
        kind="mergesort",
    )
    train_winner_run = str(train_sorted.iloc[0]["run_id"])

    df["is_pair_mae_winner"] = df["run_id"] == pair_winner_run
    df["is_journey_mae_winner"] = df["run_id"] == journey_winner_run
    df["is_train_mae_winner"] = df["run_id"] == train_winner_run

    preferred = [
        "rank",
        "run_id",
        "experiment",
        "model_type",
        "target_mode",
        "loss_function",
        "weight_mode",
        "model_sha256",
        "pair_count",
        "journey_count",
        "train_count",
        "pair_mae",
        "journey_mae",
        "train_mae",
        "rmse",
        "bias",
        "p50_ae",
        "p90_ae",
        "p95_ae",
        "within_5_min",
        "within_10_min",
        "within_15_min",
        "gain_vs_m0_min",
        "gain_vs_m0_pct",
        "gain_vs_h4_min",
        "gain_vs_h4_pct",
        "is_pair_mae_winner",
        "is_journey_mae_winner",
        "is_train_mae_winner",
    ]
    existing = [c for c in preferred if c in df.columns]
    extra = [c for c in df.columns if c not in existing]
    return df[existing + extra]
