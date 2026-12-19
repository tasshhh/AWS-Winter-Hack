"""Core evaluation metrics, group indexing, exact quantiles, and hashing utilities.

Error sign convention (frozen across Stage 3A / 3B / 3C):
    e_m_i = actual_delay_min_i - predicted_delay_m_i
    a_m_i = abs(e_m_i)
Positive signed error means the train arrived later than predicted.
Negative signed error means the train arrived earlier than predicted.
Predictions and delays are never clipped.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from models.ensemble.config import (
    QUANTILE_PROBS,
    REGRESSION_TOLERANCE,
    WITHIN_THRESHOLDS_MIN,
    classify_practical_gain_band,
)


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


def ensure_json_finite(value: Any, path: str = "root") -> Any:
    """Recursively convert values to JSON-safe finite primitives (NaN/Inf rejected)."""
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


def write_json_strict(path: Path, payload: Mapping[str, Any]) -> None:
    """Write strictly finite, UTF-8 JSON with trailing newline."""
    clean = ensure_json_finite(payload)
    text = json.dumps(clean, indent=2, sort_keys=False, ensure_ascii=False, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8")


def validate_1d_finite(name: str, values: Any) -> np.ndarray:
    """Convert to 1-D float64 ndarray and reject any NaN or Inf."""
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
    """Compute signed error e = actual - predicted (positive = arrived later than predicted)."""
    actual = validate_1d_finite("actual_delay_min", actual_delay_min)
    predicted = validate_1d_finite("predicted_delay_min", predicted_delay_min)
    if actual.shape != predicted.shape:
        raise ValueError(
            f"Shape mismatch: actual_delay_min={actual.shape} vs predicted_delay_min={predicted.shape}"
        )
    return actual - predicted


def exact_linear_quantiles(
    values: np.ndarray,
    probs: Sequence[float] = QUANTILE_PROBS,
) -> dict[float, float]:
    """Compute exact pooled linear-interpolation quantiles matching np.quantile(..., method='linear').

    Uses O(N) np.partition on a single copied buffer so repeated calls over 1.5M rows
    remain memory-bounded and fast while matching DuckDB quantile_cont / NumPy linear exactly.
    """
    arr = validate_1d_finite("values", values)
    n = int(arr.size)
    if n == 0:
        raise ValueError("Cannot compute quantiles on an empty array")
    if n == 1:
        val = float(arr[0])
        return {float(p): val for p in probs}

    kth_set: set[int] = set()
    plan: list[tuple[float, int, int, float]] = []
    for p in probs:
        pf = float(p)
        if not (0.0 <= pf <= 1.0):
            raise ValueError(f"Quantile probability must be in [0, 1], got {p!r}")
        pos = pf * (n - 1)
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        frac = pos - lo
        kth_set.add(lo)
        kth_set.add(hi)
        plan.append((pf, lo, hi, frac))

    kth = sorted(kth_set)
    part = np.partition(arr, kth)
    out: dict[float, float] = {}
    for pf, lo, hi, frac in plan:
        v_lo = float(part[lo])
        v_hi = float(part[hi])
        out[pf] = v_lo if lo == hi else v_lo + frac * (v_hi - v_lo)
    return out


@dataclass(frozen=True)
class GroupIndex:
    """Precomputed dense integer group mapping for fast equal-journey and equal-train metrics."""

    journey_ids_sorted: np.ndarray  # shape (n_journeys,), int64
    journey_codes: np.ndarray       # shape (n_samples,), int32 in [0, n_journeys)
    journey_counts: np.ndarray      # shape (n_journeys,), int64
    train_nos_sorted: np.ndarray    # shape (n_trains,), object (str)
    train_codes: np.ndarray         # shape (n_samples,), int32 in [0, n_trains)
    train_counts: np.ndarray        # shape (n_trains,), int64

    @property
    def n_samples(self) -> int:
        return int(self.journey_codes.size)

    @property
    def n_journeys(self) -> int:
        return int(self.journey_ids_sorted.size)

    @property
    def n_trains(self) -> int:
        return int(self.train_nos_sorted.size)

    def journey_means(self, values: np.ndarray) -> np.ndarray:
        sums = np.bincount(self.journey_codes, weights=values, minlength=self.n_journeys)
        return sums / self.journey_counts

    def train_means(self, values: np.ndarray) -> np.ndarray:
        sums = np.bincount(self.train_codes, weights=values, minlength=self.n_trains)
        return sums / self.train_counts

    def journey_sums(self, values: np.ndarray) -> np.ndarray:
        return np.bincount(self.journey_codes, weights=values, minlength=self.n_journeys)


def build_group_index(
    journey_ids: Sequence[int] | np.ndarray,
    train_nos: Sequence[str] | np.ndarray,
) -> GroupIndex:
    """Build deterministic sorted GroupIndex for journey_id (int64) and train_no (str)."""
    j_arr = np.asarray(journey_ids, dtype=np.int64)
    if j_arr.ndim != 1:
        raise ValueError(f"journey_ids must be 1-D, got shape {j_arr.shape}")
    n = int(j_arr.size)
    if n == 0:
        raise ValueError("Cannot build GroupIndex for an empty population")

    t_list = list(train_nos)
    if len(t_list) != n:
        raise ValueError(f"Length mismatch: journey_ids={n} vs train_nos={len(t_list)}")
    for val in t_list:
        if val is None or (isinstance(val, float) and math.isnan(val)):
            raise ValueError("train_nos contains missing/null values")
    t_arr = np.array([str(v) for v in t_list], dtype=object)

    j_unique, j_codes, j_counts = np.unique(j_arr, return_inverse=True, return_counts=True)
    t_unique, t_codes, t_counts = np.unique(t_arr, return_inverse=True, return_counts=True)

    return GroupIndex(
        journey_ids_sorted=j_unique.astype(np.int64, copy=False),
        journey_codes=j_codes.astype(np.int32, copy=False),
        journey_counts=j_counts.astype(np.int64, copy=False),
        train_nos_sorted=t_unique,
        train_codes=t_codes.astype(np.int32, copy=False),
        train_counts=t_counts.astype(np.int64, copy=False),
    )


def compute_gain(reference_mae: float, candidate_mae: float) -> tuple[float, float, float | None]:
    """Return (gain_min, gain_sec, gain_pct) where gain = reference_mae - candidate_mae.

    Positive gain means improvement over reference.
    """
    ref = float(reference_mae)
    cand = float(candidate_mae)
    if not (math.isfinite(ref) and math.isfinite(cand)):
        raise ValueError(f"MAE values must be finite: ref={ref!r}, cand={cand!r}")
    gain_min = ref - cand
    gain_sec = gain_min * 60.0
    if ref == 0.0:
        return gain_min, gain_sec, None
    return gain_min, gain_sec, 100.0 * gain_min / ref


def classify_delta(delta: float, tol: float = REGRESSION_TOLERANCE) -> str:
    """Classify delta = candidate_mae - reference_mae into 'better', 'tie', or 'worse'."""
    d = float(delta)
    if not math.isfinite(d):
        raise ValueError(f"Non-finite delta: {delta!r}")
    if d > tol:
        return "worse"
    if d < -tol:
        return "better"
    return "tie"


def compute_full_metrics(
    actual_delay_min: Sequence[float] | np.ndarray,
    predicted_delay_min: Sequence[float] | np.ndarray,
    *,
    journey_ids: Sequence[int] | np.ndarray | None = None,
    train_nos: Sequence[str] | np.ndarray | None = None,
    group_index: GroupIndex | None = None,
) -> dict[str, Any]:
    """Compute the complete Stage 3C ensemble evaluation metric suite.

    Metrics:
      - pair_mae, journey_mae, train_mae
      - rmse, bias (mean signed error = mean(actual - predicted))
      - p50_ae (median AE), p90_ae, p95_ae, p99_ae (exact pooled linear quantiles)
      - within_5_min_pct, within_10_min_pct, within_15_min_pct, within_30_min_pct
        (plus fractional within_5_min, within_10_min, within_15_min, within_30_min)
    """
    e = compute_signed_errors(actual_delay_min, predicted_delay_min)
    n = int(e.size)
    if n == 0:
        raise ValueError("Cannot compute metrics on an empty population")

    if group_index is None:
        if journey_ids is None or train_nos is None:
            raise ValueError("Either group_index or both journey_ids and train_nos must be provided")
        group_index = build_group_index(journey_ids, train_nos)
    elif group_index.n_samples != n:
        raise ValueError(
            f"group_index size ({group_index.n_samples}) != prediction array size ({n})"
        )

    abs_e = np.abs(e)
    pair_mae = float(np.mean(abs_e))
    journey_mae = float(np.mean(group_index.journey_means(abs_e)))
    train_mae = float(np.mean(group_index.train_means(abs_e)))
    bias = float(np.mean(e))
    rmse = float(math.sqrt(float(np.mean(e * e))))
    q = exact_linear_quantiles(abs_e, QUANTILE_PROBS)

    within_fracs: dict[int, float] = {}
    for thresh in WITHIN_THRESHOLDS_MIN:
        t_int = int(thresh)
        within_fracs[t_int] = float(np.mean(abs_e <= thresh))

    return {
        "pair_count": n,
        "journey_count": group_index.n_journeys,
        "train_count": group_index.n_trains,
        "pair_mae": pair_mae,
        "journey_mae": journey_mae,
        "train_mae": train_mae,
        "rmse": rmse,
        "bias": bias,
        "p50_ae": q[0.50],
        "p90_ae": q[0.90],
        "p95_ae": q[0.95],
        "p99_ae": q[0.99],
        "within_5_min": within_fracs[5],
        "within_10_min": within_fracs[10],
        "within_15_min": within_fracs[15],
        "within_30_min": within_fracs[30],
        "within_5_min_pct": within_fracs[5] * 100.0,
        "within_10_min_pct": within_fracs[10] * 100.0,
        "within_15_min_pct": within_fracs[15] * 100.0,
        "within_30_min_pct": within_fracs[30] * 100.0,
    }


def compute_fast_search_metrics(
    actual_delay_min: np.ndarray,
    predicted_delay_min: np.ndarray,
    group_index: GroupIndex,
) -> dict[str, float]:
    """Fast subset of metrics used inside convex weight grid search."""
    e = actual_delay_min - predicted_delay_min
    abs_e = np.abs(e)
    pair_mae = float(np.mean(abs_e))
    journey_mae = float(np.mean(group_index.journey_means(abs_e)))
    train_mae = float(np.mean(group_index.train_means(abs_e)))
    bias = float(np.mean(e))
    rmse = float(math.sqrt(float(np.mean(e * e))))
    q = exact_linear_quantiles(abs_e, (0.50, 0.90, 0.95))
    return {
        "pair_mae": pair_mae,
        "journey_mae": journey_mae,
        "train_mae": train_mae,
        "rmse": rmse,
        "bias": bias,
        "p50_ae": q[0.50],
        "p90_ae": q[0.90],
        "p95_ae": q[0.95],
    }


def attach_reference_comparisons(
    rows: Sequence[Mapping[str, Any]],
    *,
    h4_key: str = "H4_s1_k10",
    m0_key: str = "M0",
) -> pd.DataFrame:
    """Rank candidates deterministically and attach gains vs H4 and M0 in min, sec, and %."""
    if not rows:
        raise ValueError("Cannot build leaderboard from empty rows")
    df = pd.DataFrame([dict(r) for r in rows])

    h4_matches = df.loc[df["candidate_id"] == h4_key]
    m0_matches = df.loc[df["candidate_id"] == m0_key]
    if len(h4_matches) != 1 or len(m0_matches) != 1:
        raise ValueError(
            f"Leaderboard must include exactly one {h4_key!r} and one {m0_key!r} row; "
            f"found {h4_key}={len(h4_matches)}, {m0_key}={len(m0_matches)}"
        )

    h4 = h4_matches.iloc[0]
    m0 = m0_matches.iloc[0]

    h4_pair = float(h4["pair_mae"])
    h4_journey = float(h4["journey_mae"])
    h4_train = float(h4["train_mae"])
    h4_p90 = float(h4["p90_ae"])
    h4_p95 = float(h4["p95_ae"])
    h4_p99 = float(h4["p99_ae"])
    m0_pair = float(m0["pair_mae"])

    g_h4_min, g_h4_sec, g_h4_pct = [], [], []
    g_m0_min, g_m0_sec, g_m0_pct = [], [], []
    jg_h4_min, jg_h4_sec, jg_h4_pct = [], [], []
    tg_h4_min, tg_h4_sec, tg_h4_pct = [], [], []
    p90_gain, p95_gain, p99_gain, bands = [], [], [], []

    for _, row in df.iterrows():
        pm = float(row["pair_mae"])
        jm = float(row["journey_mae"])
        tm = float(row["train_mae"])

        gm, gs, gp = compute_gain(h4_pair, pm)
        g_h4_min.append(gm)
        g_h4_sec.append(gs)
        g_h4_pct.append(gp)
        bands.append(classify_practical_gain_band(gm))

        mm, ms, mp = compute_gain(m0_pair, pm)
        g_m0_min.append(mm)
        g_m0_sec.append(ms)
        g_m0_pct.append(mp)

        jgm, jgs, jgp = compute_gain(h4_journey, jm)
        jg_h4_min.append(jgm)
        jg_h4_sec.append(jgs)
        jg_h4_pct.append(jgp)

        tgm, tgs, tgp = compute_gain(h4_train, tm)
        tg_h4_min.append(tgm)
        tg_h4_sec.append(tgs)
        tg_h4_pct.append(tgp)

        p90_gain.append(h4_p90 - float(row["p90_ae"]))
        p95_gain.append(h4_p95 - float(row["p95_ae"]))
        p99_gain.append(h4_p99 - float(row["p99_ae"]))

    df["gain_vs_h4_min"] = g_h4_min
    df["gain_vs_h4_sec"] = g_h4_sec
    df["gain_vs_h4_pct"] = g_h4_pct
    df["practical_gain_band"] = bands
    df["gain_vs_m0_min"] = g_m0_min
    df["gain_vs_m0_sec"] = g_m0_sec
    df["gain_vs_m0_pct"] = g_m0_pct
    df["journey_gain_vs_h4_min"] = jg_h4_min
    df["journey_gain_vs_h4_sec"] = jg_h4_sec
    df["journey_gain_vs_h4_pct"] = jg_h4_pct
    df["train_gain_vs_h4_min"] = tg_h4_min
    df["train_gain_vs_h4_sec"] = tg_h4_sec
    df["train_gain_vs_h4_pct"] = tg_h4_pct
    df["p90_gain_vs_h4_min"] = p90_gain
    df["p95_gain_vs_h4_min"] = p95_gain
    df["p99_gain_vs_h4_min"] = p99_gain

    df = df.sort_values(
        by=["pair_mae", "p90_ae", "journey_mae", "candidate_id"],
        ascending=[True, True, True, True],
        kind="mergesort",
    ).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1, dtype=np.int64)

    pair_winner = str(df.iloc[0]["candidate_id"])
    journey_winner = str(
        df.sort_values(
            by=["journey_mae", "pair_mae", "p90_ae", "candidate_id"],
            ascending=[True, True, True, True],
            kind="mergesort",
        ).iloc[0]["candidate_id"]
    )
    train_winner = str(
        df.sort_values(
            by=["train_mae", "pair_mae", "p90_ae", "candidate_id"],
            ascending=[True, True, True, True],
            kind="mergesort",
        ).iloc[0]["candidate_id"]
    )
    df["is_pair_mae_winner"] = df["candidate_id"] == pair_winner
    df["is_journey_mae_winner"] = df["candidate_id"] == journey_winner
    df["is_train_mae_winner"] = df["candidate_id"] == train_winner

    preferred = [
        "rank",
        "candidate_id",
        "category",
        "label",
        "is_exploratory_tuned",
        "w_H4",
        "w_G1",
        "w_G4",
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
        "p99_ae",
        "within_5_min_pct",
        "within_10_min_pct",
        "within_15_min_pct",
        "within_30_min_pct",
        "within_5_min",
        "within_10_min",
        "within_15_min",
        "within_30_min",
        "gain_vs_h4_min",
        "gain_vs_h4_sec",
        "gain_vs_h4_pct",
        "practical_gain_band",
        "journey_gain_vs_h4_min",
        "journey_gain_vs_h4_sec",
        "journey_gain_vs_h4_pct",
        "train_gain_vs_h4_min",
        "train_gain_vs_h4_sec",
        "train_gain_vs_h4_pct",
        "p90_gain_vs_h4_min",
        "p95_gain_vs_h4_min",
        "p99_gain_vs_h4_min",
        "gain_vs_m0_min",
        "gain_vs_m0_sec",
        "gain_vs_m0_pct",
        "is_pair_mae_winner",
        "is_journey_mae_winner",
        "is_train_mae_winner",
    ]
    existing = [c for c in preferred if c in df.columns]
    extra = [c for c in df.columns if c not in existing]
    return df[existing + extra]
