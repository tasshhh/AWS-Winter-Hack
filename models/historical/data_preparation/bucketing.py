"""Versioned bucketing helpers for Fog Mode Stage 3B (contract 3B-v1).

Implements scalar and vectorized right-insertion (`bisect_right`) bucketing for
`current_delay_min` and `scheduled_segment_duration_min`.
"""

from __future__ import annotations

import json
import math
from bisect import bisect_right
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

BUCKET_CONFIG_PATH = Path(__file__).resolve().with_name("bucket_config.json")


def load_bucket_config(path: Path | str | None = None) -> dict[str, Any]:
    """Load and validate the versioned bucket configuration JSON."""
    cfg_path = Path(path) if path is not None else BUCKET_CONFIG_PATH
    with cfg_path.open("r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    if cfg.get("contract_version") != "3B-v1":
        raise ValueError(
            f"Unsupported bucket_config contract_version={cfg.get('contract_version')!r}"
        )
    return cfg


_DEFAULT_CONFIG = load_bucket_config()

DELAY_EDGES: tuple[int, ...] = tuple(
    int(x) for x in _DEFAULT_CONFIG["buckets"]["delay_bucket"]["edges"]
)
DURATION_EDGES: tuple[int, ...] = tuple(
    int(x) for x in _DEFAULT_CONFIG["buckets"]["duration_bucket"]["edges"]
)
DELAY_BUCKET_LABELS: tuple[str, ...] = tuple(
    str(x) for x in _DEFAULT_CONFIG["buckets"]["delay_bucket"]["labels"]
)
DURATION_BUCKET_LABELS: tuple[str, ...] = tuple(
    str(x) for x in _DEFAULT_CONFIG["buckets"]["duration_bucket"]["labels"]
)
DURATION_MIN_VALUE: float = float(
    _DEFAULT_CONFIG["buckets"]["duration_bucket"]["min_value"]
)


def _require_finite_scalar(value: Any, name: str) -> float:
    if value is None or isinstance(value, bool):
        raise ValueError(f"{name} must be a finite numeric scalar, got {value!r}")
    try:
        val = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric, got {value!r}") from exc
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return val


def _require_finite_array(values: Any, name: str) -> np.ndarray:
    if isinstance(values, pd.Series):
        if values.isna().any():
            bad_count = int(values.isna().sum())
            raise ValueError(f"{name} contains {bad_count} missing/NaN value(s)")
        arr = values.to_numpy(dtype=np.float64, copy=False)
    else:
        arr = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        bad_count = int((~np.isfinite(arr)).sum())
        raise ValueError(f"{name} contains {bad_count} non-finite value(s)")
    return arr


def get_delay_bucket(delay: float) -> int:
    """Map a single finite `current_delay_min` value to delay bucket code 0..6.

    Uses right-insertion (`bisect_right`) into [0, 15, 30, 60, 120, 240]:
      - (-inf, 0)   -> 0
      - [0, 15)     -> 1
      - [15, 30)    -> 2
      - [30, 60)    -> 3
      - [60, 120)   -> 4
      - [120, 240)  -> 5
      - [240, +inf) -> 6
    """
    val = _require_finite_scalar(delay, "current_delay_min")
    return int(bisect_right(DELAY_EDGES, val))


def get_duration_bucket(duration: float) -> int:
    """Map a single finite non-negative `scheduled_segment_duration_min` to 0..5.

    Uses right-insertion (`bisect_right`) into [30, 60, 120, 240, 480]:
      - [0, 30)     -> 0
      - [30, 60)    -> 1
      - [60, 120)   -> 2
      - [120, 240)  -> 3
      - [240, 480)  -> 4
      - [480, +inf) -> 5
    """
    val = _require_finite_scalar(duration, "scheduled_segment_duration_min")
    if val < DURATION_MIN_VALUE:
        raise ValueError(
            f"scheduled_segment_duration_min must be >= {DURATION_MIN_VALUE}, got {val!r}"
        )
    return int(bisect_right(DURATION_EDGES, val))


def get_delay_buckets(
    delays: pd.Series | np.ndarray | Sequence[float],
) -> np.ndarray:
    """Vectorized equivalent of `get_delay_bucket`, returning int8 NumPy array."""
    arr = _require_finite_array(delays, "current_delay_min")
    edge_arr = np.asarray(DELAY_EDGES, dtype=np.float64)
    return np.searchsorted(edge_arr, arr, side="right").astype(np.int8)


def get_duration_buckets(
    durations: pd.Series | np.ndarray | Sequence[float],
) -> np.ndarray:
    """Vectorized equivalent of `get_duration_bucket`, returning int8 NumPy array."""
    arr = _require_finite_array(durations, "scheduled_segment_duration_min")
    if arr.size > 0 and np.any(arr < DURATION_MIN_VALUE):
        min_val = float(np.min(arr))
        bad_count = int((arr < DURATION_MIN_VALUE).sum())
        raise ValueError(
            f"scheduled_segment_duration_min contains {bad_count} negative value(s) "
            f"(min={min_val!r})"
        )
    edge_arr = np.asarray(DURATION_EDGES, dtype=np.float64)
    return np.searchsorted(edge_arr, arr, side="right").astype(np.int8)


def add_bucket_columns(df: pd.DataFrame, *, inplace: bool = False) -> pd.DataFrame:
    """Attach `delay_bucket` and `duration_bucket` (int8) columns to a DataFrame."""
    target = df if inplace else df.copy()
    if "current_delay_min" not in target.columns:
        raise KeyError("Missing required column 'current_delay_min'")
    if "scheduled_segment_duration_min" not in target.columns:
        raise KeyError("Missing required column 'scheduled_segment_duration_min'")
    target["delay_bucket"] = get_delay_buckets(target["current_delay_min"])
    target["duration_bucket"] = get_duration_buckets(
        target["scheduled_segment_duration_min"]
    )
    return target
