"""Duration bucketing helpers aligned with Fog Mode Stage 3B (contract 3B-v1)."""

from __future__ import annotations

from bisect import bisect_right
import math
from typing import Any, Sequence

import numpy as np
import pandas as pd

from models.uncertainty.config import (
    DURATION_BUCKET_CODES,
    DURATION_BUCKET_DESCRIPTIONS,
    DURATION_BUCKET_LABELS,
    DURATION_EDGES,
)


def get_duration_bucket(duration_min: float) -> int:
    """Map a single finite non-negative scheduled segment duration (min) to bucket 0..5.

    Uses lower-inclusive right-insertion (`bisect_right`) on [30, 60, 120, 240, 480]:
      - [0, 30)     -> 0
      - [30, 60)    -> 1
      - [60, 120)   -> 2
      - [120, 240)  -> 3
      - [240, 480)  -> 4
      - [480, +inf) -> 5
    """
    if duration_min is None or isinstance(duration_min, bool):
        raise ValueError(
            f"scheduled_segment_duration_min must be a finite number, got {duration_min!r}"
        )
    try:
        val = float(duration_min)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"scheduled_segment_duration_min must be numeric, got {duration_min!r}"
        ) from exc
    if not math.isfinite(val):
        raise ValueError(
            f"scheduled_segment_duration_min must be finite, got {duration_min!r}"
        )
    if val < 0.0:
        raise ValueError(
            f"scheduled_segment_duration_min must be >= 0, got {val!r}"
        )
    return int(bisect_right(DURATION_EDGES, val))


def get_duration_buckets(
    durations: pd.Series | np.ndarray | Sequence[float],
) -> np.ndarray:
    """Vectorized equivalent of `get_duration_bucket`, returning int8 codes 0..5."""
    if isinstance(durations, pd.Series):
        if durations.isna().any():
            bad = int(durations.isna().sum())
            raise ValueError(
                f"scheduled_segment_duration_min contains {bad} missing value(s)"
            )
        arr = durations.to_numpy(dtype=np.float64, copy=False)
    else:
        arr = np.asarray(durations, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(
            f"scheduled_segment_duration_min must be 1-D, got shape {arr.shape}"
        )
    if not np.all(np.isfinite(arr)):
        bad = int((~np.isfinite(arr)).sum())
        raise ValueError(
            f"scheduled_segment_duration_min contains {bad} non-finite value(s)"
        )
    if arr.size > 0 and np.any(arr < 0.0):
        bad = int((arr < 0.0).sum())
        raise ValueError(
            f"scheduled_segment_duration_min contains {bad} negative value(s) "
            f"(min={float(np.min(arr))!r})"
        )
    edges = np.asarray(DURATION_EDGES, dtype=np.float64)
    return np.searchsorted(edges, arr, side="right").astype(np.int8)


def bucket_label(code: int) -> str:
    """Return the canonical interval label for a duration bucket code 0..5."""
    if code not in DURATION_BUCKET_CODES:
        raise ValueError(f"Unknown duration bucket code: {code!r}")
    return DURATION_BUCKET_LABELS[code]


def bucket_description(code: int) -> str:
    """Return the human-readable description for a duration bucket code 0..5."""
    if code not in DURATION_BUCKET_CODES:
        raise ValueError(f"Unknown duration bucket code: {code!r}")
    return DURATION_BUCKET_DESCRIPTIONS[code]
