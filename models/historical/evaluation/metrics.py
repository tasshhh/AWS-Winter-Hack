"""Metrics, configuration grid, exact quantiles, and paired bootstrap for Stage 3B.

All error metrics follow the standard Fog Mode sign convention:
    e = target_arrival_delay_min - predicted_delay_min
Positive bias indicates the train arrived later than predicted; negative bias
indicates the train arrived earlier than predicted.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


CONTRACT_VERSION = "3B-v1"
EXPECTED_RELEASE = "V2.2"
EXPECTED_TRAIN_ROWS = 3_108_366
EXPECTED_VALIDATION_ROWS = 1_518_787

DELAY_EDGES: tuple[float, ...] = (0.0, 15.0, 30.0, 60.0, 120.0, 240.0)
DURATION_EDGES: tuple[float, ...] = (30.0, 60.0, 120.0, 240.0, 480.0)

DELAY_BUCKET_LABELS: dict[int, str] = {
    0: "<0 (early)",
    1: "[0, 15)",
    2: "[15, 30)",
    3: "[30, 60)",
    4: "[60, 120)",
    5: "[120, 240)",
    6: ">=240",
}

DURATION_BUCKET_LABELS: dict[int, str] = {
    0: "<30",
    1: "[30, 60)",
    2: "[60, 120)",
    3: "[120, 240)",
    4: "[240, 480)",
    5: ">=480",
}

KEYS: dict[str, tuple[str, ...]] = {
    "L1": (
        "train_no",
        "current_station_code",
        "destination_station_code",
        "delay_bucket",
    ),
    "L2": (
        "train_no",
        "current_station_code",
        "destination_station_code",
    ),
    "L3": (
        "current_station_code",
        "destination_station_code",
        "delay_bucket",
    ),
    "L4": (
        "train_type_normalized",
        "duration_bucket",
        "delay_bucket",
    ),
    "L5": (
        "duration_bucket",
        "delay_bucket",
    ),
}

LEVELS_SPECIFIC_TO_GENERAL: tuple[str, ...] = ("L1", "L2", "L3", "L4", "L5")

FEATURE_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "journey_id",
    "trigger_id",
    "destination_event_id",
    "train_no",
    "train_type_normalized",
    "current_station_code",
    "destination_station_code",
    "current_delay_min",
    "scheduled_segment_duration_min",
    "current_zone",
    "destination_zone",
    "delay_bucket",
    "duration_bucket",
)

TARGET_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "target_arrival_delay_min",
    "target_delay_change_min",
)

PREDICTION_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "variant",
    "min_support",
    "k",
    "predicted_change_min",
    "predicted_delay_min",
    "selected_level",
    "selected_journey_count",
    "levels_used",
    "baseline_fallback",
)

LOOKUP_REQUIRED_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "current_delay_min",
    "L1_journey_count",
    "L1_median_change",
    "L2_journey_count",
    "L2_median_change",
    "L3_journey_count",
    "L3_median_change",
    "L4_journey_count",
    "L4_median_change",
    "L5_journey_count",
    "L5_median_change",
)

VARIANT_ORDER: dict[str, int] = {
    "M0": 0,
    "H1": 1,
    "H2": 2,
    "H3": 3,
    "H4": 4,
}

DEFAULT_MIN_SUPPORT = 3
DEFAULT_K = 10.0
MIN_SUPPORT_VALUES: tuple[int, ...] = (1, 3, 5, 10)
H4_K_VALUES: tuple[float, ...] = (2.0, 5.0, 10.0, 20.0, 50.0)
EXPECTED_GRID_SIZE = 33

DEFAULT_BOOTSTRAP_REPLICATES = 1_000
DEFAULT_BOOTSTRAP_SEED = 42

WITHIN_THRESHOLDS_MIN: tuple[float, ...] = (5.0, 10.0, 15.0)
L1_SUPPORT_BINS: tuple[str, ...] = ("0", "1-2", "3-5", "6-10", "11-20", "21+")
FIRST_ELIGIBLE_BINS: tuple[str, ...] = ("L1", "L2", "L3", "L4", "L5", "baseline")


@dataclass(frozen=True)
class ConfigSpec:
    """Single immutable evaluation configuration in the frozen 3B-v1 grid."""

    variant: str
    min_support: int
    k: float

    @property
    def config_id(self) -> str:
        if self.variant == "M0":
            return "M0"
        k_str = (
            str(int(self.k))
            if float(self.k).is_integer()
            else str(float(self.k)).replace(".", "p")
        )
        return f"{self.variant}_s{self.min_support}_k{k_str}"

    @property
    def is_default(self) -> bool:
        if self.variant == "M0":
            return True
        return self.min_support == DEFAULT_MIN_SUPPORT and math.isclose(
            self.k, DEFAULT_K, rel_tol=0.0, abs_tol=1e-12
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "variant": self.variant,
            "min_support": int(self.min_support),
            "k": float(self.k),
            "is_default": self.is_default,
        }


def build_experiment_grid() -> list[ConfigSpec]:
    """Return the deduplicated 33-configuration Stage 3B-v1 evaluation grid.

    Defaults (M0 and H1–H4 at min_support=3, k=10) are listed first, followed by
    the remaining unique combinations:
      - M0: 1 config (min_support=3, k=10 recorded placeholders)
      - H1, H2, H3: 4 min_support values [1, 3, 5, 10] with k=10 placeholder -> 12
      - H4: 4 min_support values x 5 k values [2, 5, 10, 20, 50] -> 20
      Total = 33 unique configurations.
    """
    candidates: list[ConfigSpec] = [
        ConfigSpec("M0", DEFAULT_MIN_SUPPORT, DEFAULT_K),
        ConfigSpec("H1", DEFAULT_MIN_SUPPORT, DEFAULT_K),
        ConfigSpec("H2", DEFAULT_MIN_SUPPORT, DEFAULT_K),
        ConfigSpec("H3", DEFAULT_MIN_SUPPORT, DEFAULT_K),
        ConfigSpec("H4", DEFAULT_MIN_SUPPORT, DEFAULT_K),
    ]
    for variant in ("H1", "H2", "H3"):
        for s in MIN_SUPPORT_VALUES:
            candidates.append(ConfigSpec(variant, int(s), DEFAULT_K))
    for s in MIN_SUPPORT_VALUES:
        for k_val in H4_K_VALUES:
            candidates.append(ConfigSpec("H4", int(s), float(k_val)))

    seen: set[ConfigSpec] = set()
    unique: list[ConfigSpec] = []
    for cfg in candidates:
        if cfg not in seen:
            seen.add(cfg)
            unique.append(cfg)

    if len(unique) != EXPECTED_GRID_SIZE:
        raise RuntimeError(
            f"Expected {EXPECTED_GRID_SIZE} unique configurations, got {len(unique)}"
        )
    return unique


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file using 1 MiB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1 << 20)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _validate_1d_finite(name: str, arr: np.ndarray) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float64)
    if out.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {out.shape}")
    if out.size > 0 and not np.isfinite(out).all():
        raise ValueError(f"{name} contains non-finite values")
    return out


def compute_signed_errors(
    actual_delay_min: Sequence[float] | np.ndarray,
    predicted_delay_min: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Compute Fog Mode signed errors: actual_delay_min - predicted_delay_min.

    Positive error/bias means the train arrived later than predicted.
    Negative error/bias means the train arrived earlier than predicted.
    """
    actual = _validate_1d_finite("actual_delay_min", np.asarray(actual_delay_min, dtype=np.float64))
    predicted = _validate_1d_finite(
        "predicted_delay_min", np.asarray(predicted_delay_min, dtype=np.float64)
    )
    if actual.shape != predicted.shape:
        raise ValueError(
            f"Shape mismatch: actual_delay_min={actual.shape} vs predicted_delay_min={predicted.shape}"
        )
    return actual - predicted


def compute_gain_metrics(
    baseline_mae: float, candidate_mae: float
) -> tuple[float, float]:
    """Compute (gain_min, gain_pct) versus M0 baseline MAE.

    gain_min = MAE(M0) - MAE(candidate)
    gain_pct = 100 * gain_min / MAE(M0), or NaN when MAE(M0) == 0 or NaN.
    """
    if not (math.isfinite(baseline_mae) and math.isfinite(candidate_mae)):
        return math.nan, math.nan
    gain_min = baseline_mae - candidate_mae
    if baseline_mae == 0.0:
        return gain_min, math.nan
    return gain_min, 100.0 * gain_min / baseline_mae


def compute_metrics_from_errors(
    errors: Sequence[float] | np.ndarray,
    *,
    journey_ids: Sequence[int] | np.ndarray | None = None,
    baseline_fallback: Sequence[bool] | np.ndarray | None = None,
) -> dict[str, float | int]:
    """Compute exact global metrics directly from an in-memory 1-D error array.

    Error convention: e = actual - predicted (positive bias = arrived later than predicted).
    Quantiles use continuous linear interpolation (`method="linear"`), matching
    DuckDB `quantile_cont`.
    """
    e = _validate_1d_finite("errors", np.asarray(errors, dtype=np.float64))
    n = int(e.size)
    if n == 0:
        return {
            "n_samples": 0,
            "n_journeys": 0,
            "mae_min": math.nan,
            "bias_min": math.nan,
            "rmse_min": math.nan,
            "median_ae_min": math.nan,
            "p90_ae_min": math.nan,
            "p95_ae_min": math.nan,
            "within_5_min": math.nan,
            "within_10_min": math.nan,
            "within_15_min": math.nan,
            "journey_mae_min": math.nan,
            "fallback_rate": math.nan,
            "coverage": math.nan,
        }

    abs_e = np.abs(e)
    mae = float(np.mean(abs_e))
    bias = float(np.mean(e))
    rmse = float(math.sqrt(float(np.mean(e * e))))
    q50, q90, q95 = np.quantile(abs_e, [0.5, 0.9, 0.95], method="linear")

    within_5 = float(np.mean(abs_e <= 5.0))
    within_10 = float(np.mean(abs_e <= 10.0))
    within_15 = float(np.mean(abs_e <= 15.0))

    if journey_ids is not None:
        j_arr = np.asarray(journey_ids, dtype=np.int64)
        if j_arr.shape != e.shape:
            raise ValueError(
                f"journey_ids shape {j_arr.shape} does not match errors shape {e.shape}"
            )
        j_df = pd.DataFrame({"journey_id": j_arr, "abs_e": abs_e})
        per_journey_mae = j_df.groupby("journey_id", sort=False)["abs_e"].mean()
        n_journeys = int(per_journey_mae.size)
        journey_mae = float(per_journey_mae.mean())
    else:
        n_journeys = 0
        journey_mae = math.nan

    if baseline_fallback is not None:
        fb = np.asarray(baseline_fallback, dtype=bool)
        if fb.shape != e.shape:
            raise ValueError(
                f"baseline_fallback shape {fb.shape} does not match errors shape {e.shape}"
            )
        fallback_rate = float(np.mean(fb))
        coverage = 1.0 - fallback_rate
    else:
        fallback_rate = math.nan
        coverage = math.nan

    return {
        "n_samples": n,
        "n_journeys": n_journeys,
        "mae_min": mae,
        "bias_min": bias,
        "rmse_min": rmse,
        "median_ae_min": float(q50),
        "p90_ae_min": float(q90),
        "p95_ae_min": float(q95),
        "within_5_min": within_5,
        "within_10_min": within_10,
        "within_15_min": within_15,
        "journey_mae_min": journey_mae,
        "fallback_rate": fallback_rate,
        "coverage": coverage,
    }


def _exact_quantiles_from_parquet(parquet_path: Path, column: str = "abs_e") -> tuple[float, float, float]:
    """Compute exact continuous linear quantiles (p50, p90, p95) from a Parquet file via DuckDB."""
    con = duckdb.connect()
    try:
        path_sql = str(parquet_path.resolve()).replace("'", "''")
        row = con.execute(
            f"SELECT "
            f"quantile_cont({column}, 0.5), "
            f"quantile_cont({column}, 0.9), "
            f"quantile_cont({column}, 0.95) "
            f"FROM read_parquet('{path_sql}')"
        ).fetchone()
    finally:
        con.close()
    if row is None or any(val is None for val in row):
        return math.nan, math.nan, math.nan
    return float(row[0]), float(row[1]), float(row[2])


class StreamingMetricAccumulator:
    """Streaming global accumulator with cross-partition journey sums and disk-backed exact quantiles.

    Maintains additive counts/sums in memory, aggregates per-journey absolute error
    sums and counts across all partitions (so a journey split across files is never
    double-counted), and streams compact float64 `abs_e` batches to a Zstandard
    Parquet file for exact global quantiles via DuckDB `quantile_cont`.
    """

    def __init__(self, abs_error_parquet_path: Path) -> None:
        self.abs_error_parquet_path = Path(abs_error_parquet_path)
        self.abs_error_parquet_path.parent.mkdir(parents=True, exist_ok=True)
        self._schema = pa.schema([pa.field("abs_e", pa.float64())])
        self._writer: pq.ParquetWriter | None = None

        self.n_samples: int = 0
        self.sum_e: float = 0.0
        self.sum_abs_e: float = 0.0
        self.sum_sq_e: float = 0.0
        self.within_5_count: int = 0
        self.within_10_count: int = 0
        self.within_15_count: int = 0
        self.fallback_count: int = 0

        # journey_id -> [sum_abs_e, count]
        self._journey_sum_abs_e: dict[int, float] = {}
        self._journey_count: dict[int, int] = {}

    def update(
        self,
        errors: np.ndarray,
        journey_ids: np.ndarray,
        baseline_fallback: np.ndarray,
    ) -> None:
        e = _validate_1d_finite("errors", errors)
        j_ids = np.asarray(journey_ids, dtype=np.int64)
        fb = np.asarray(baseline_fallback, dtype=bool)
        if not (e.shape == j_ids.shape == fb.shape):
            raise ValueError(
                f"Batch shape mismatch: errors={e.shape}, journey_ids={j_ids.shape}, fallback={fb.shape}"
            )
        if e.size == 0:
            return

        abs_e = np.abs(e)
        self.n_samples += int(e.size)
        self.sum_e += float(np.sum(e, dtype=np.float64))
        self.sum_abs_e += float(np.sum(abs_e, dtype=np.float64))
        self.sum_sq_e += float(np.sum(e * e, dtype=np.float64))
        self.within_5_count += int(np.count_nonzero(abs_e <= 5.0))
        self.within_10_count += int(np.count_nonzero(abs_e <= 10.0))
        self.within_15_count += int(np.count_nonzero(abs_e <= 15.0))
        self.fallback_count += int(np.count_nonzero(fb))

        # Vectorized per-journey aggregation within batch, merged across partitions.
        uniq_j, inv, counts = np.unique(j_ids, return_inverse=True, return_counts=True)
        sums = np.bincount(inv, weights=abs_e).astype(np.float64, copy=False)
        for jid, s_val, c_val in zip(uniq_j.tolist(), sums.tolist(), counts.tolist()):
            self._journey_sum_abs_e[jid] = self._journey_sum_abs_e.get(jid, 0.0) + s_val
            self._journey_count[jid] = self._journey_count.get(jid, 0) + c_val

        if self._writer is None:
            self._writer = pq.ParquetWriter(
                self.abs_error_parquet_path,
                self._schema,
                compression="zstd",
            )
        table = pa.table({"abs_e": pa.array(abs_e, type=pa.float64())}, schema=self._schema)
        self._writer.write_table(table)

    def close(self) -> None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None

    def finalize(self) -> dict[str, float | int]:
        self.close()
        if self.n_samples == 0:
            return {
                "n_samples": 0,
                "n_journeys": 0,
                "mae_min": math.nan,
                "bias_min": math.nan,
                "rmse_min": math.nan,
                "median_ae_min": math.nan,
                "p90_ae_min": math.nan,
                "p95_ae_min": math.nan,
                "within_5_min": math.nan,
                "within_10_min": math.nan,
                "within_15_min": math.nan,
                "journey_mae_min": math.nan,
                "fallback_rate": math.nan,
                "coverage": math.nan,
            }

        n = self.n_samples
        q50, q90, q95 = _exact_quantiles_from_parquet(self.abs_error_parquet_path)
        n_journeys = len(self._journey_count)
        journey_mae = (
            float(
                sum(
                    self._journey_sum_abs_e[jid] / self._journey_count[jid]
                    for jid in self._journey_count
                )
                / n_journeys
            )
            if n_journeys > 0
            else math.nan
        )
        fallback_rate = float(self.fallback_count / n)
        return {
            "n_samples": n,
            "n_journeys": n_journeys,
            "mae_min": float(self.sum_abs_e / n),
            "bias_min": float(self.sum_e / n),
            "rmse_min": float(math.sqrt(self.sum_sq_e / n)),
            "median_ae_min": q50,
            "p90_ae_min": q90,
            "p95_ae_min": q95,
            "within_5_min": float(self.within_5_count / n),
            "within_10_min": float(self.within_10_count / n),
            "within_15_min": float(self.within_15_count / n),
            "journey_mae_min": journey_mae,
            "fallback_rate": fallback_rate,
            "coverage": 1.0 - fallback_rate,
        }


class SubgroupAccumulator:
    """Streaming subgroup accumulator storing matched candidate and M0 errors on identical rows."""

    def __init__(self, temp_dir: Path, slug: str) -> None:
        self._parquet_path = temp_dir / f"subgroup_{slug}.parquet"
        self._parquet_path.parent.mkdir(parents=True, exist_ok=True)
        self._schema = pa.schema(
            [
                pa.field("bin", pa.string()),
                pa.field("abs_e", pa.float64()),
            ]
        )
        self._writer: pq.ParquetWriter | None = None

        # Per-bin additive statistics
        self._n: dict[str, int] = {}
        self._sum_e: dict[str, float] = {}
        self._sum_abs_e: dict[str, float] = {}
        self._sum_sq_e: dict[str, float] = {}
        self._sum_abs_e0: dict[str, float] = {}
        self._within_5: dict[str, int] = {}
        self._within_10: dict[str, int] = {}
        self._within_15: dict[str, int] = {}
        self._fallback: dict[str, int] = {}
        self._journeys: dict[str, set[int]] = {}

    def update(
        self,
        bins: np.ndarray,
        errors: np.ndarray,
        baseline_errors: np.ndarray,
        journey_ids: np.ndarray,
        baseline_fallback: np.ndarray,
    ) -> None:
        e = _validate_1d_finite("errors", errors)
        e0 = _validate_1d_finite("baseline_errors", baseline_errors)
        b_arr = np.asarray(bins, dtype=object)
        j_arr = np.asarray(journey_ids, dtype=np.int64)
        fb = np.asarray(baseline_fallback, dtype=bool)
        if not (b_arr.shape == e.shape == e0.shape == j_arr.shape == fb.shape):
            raise ValueError("Subgroup update arrays must share identical 1-D shape")
        if e.size == 0:
            return

        abs_e = np.abs(e)
        abs_e0 = np.abs(e0)
        str_bins = np.array([str(val) for val in b_arr], dtype=object)

        if self._writer is None:
            self._writer = pq.ParquetWriter(
                self._parquet_path, self._schema, compression="zstd"
            )
        self._writer.write_table(
            pa.table(
                {
                    "bin": pa.array(str_bins.tolist(), type=pa.string()),
                    "abs_e": pa.array(abs_e, type=pa.float64()),
                },
                schema=self._schema,
            )
        )

        # Group within batch by bin string.
        frame = pd.DataFrame(
            {
                "bin": str_bins,
                "e": e,
                "abs_e": abs_e,
                "sq_e": e * e,
                "abs_e0": abs_e0,
                "w5": (abs_e <= 5.0).astype(np.int64),
                "w10": (abs_e <= 10.0).astype(np.int64),
                "w15": (abs_e <= 15.0).astype(np.int64),
                "fb": fb.astype(np.int64),
                "journey_id": j_arr,
            }
        )
        agg = frame.groupby("bin", sort=False).agg(
            n=("e", "size"),
            sum_e=("e", "sum"),
            sum_abs_e=("abs_e", "sum"),
            sum_sq_e=("sq_e", "sum"),
            sum_abs_e0=("abs_e0", "sum"),
            w5=("w5", "sum"),
            w10=("w10", "sum"),
            w15=("w15", "sum"),
            fb=("fb", "sum"),
        )
        for bin_label, row in agg.iterrows():
            key = str(bin_label)
            self._n[key] = self._n.get(key, 0) + int(row["n"])
            self._sum_e[key] = self._sum_e.get(key, 0.0) + float(row["sum_e"])
            self._sum_abs_e[key] = self._sum_abs_e.get(key, 0.0) + float(row["sum_abs_e"])
            self._sum_sq_e[key] = self._sum_sq_e.get(key, 0.0) + float(row["sum_sq_e"])
            self._sum_abs_e0[key] = self._sum_abs_e0.get(key, 0.0) + float(row["sum_abs_e0"])
            self._within_5[key] = self._within_5.get(key, 0) + int(row["w5"])
            self._within_10[key] = self._within_10.get(key, 0) + int(row["w10"])
            self._within_15[key] = self._within_15.get(key, 0) + int(row["w15"])
            self._fallback[key] = self._fallback.get(key, 0) + int(row["fb"])

        for bin_label, grp in frame.groupby("bin", sort=False)["journey_id"]:
            key = str(bin_label)
            j_set = self._journeys.setdefault(key, set())
            j_set.update(grp.unique().tolist())

    def close(self) -> None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None

    def finalize(
        self,
        *,
        config_id: str,
        variant: str,
        min_support: int,
        k: float,
        dimension: str,
        ordered_bins: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        self.close()
        quantiles_by_bin: dict[str, tuple[float, float, float]] = {}
        if self._parquet_path.exists() and self._n:
            con = duckdb.connect()
            try:
                path_sql = str(self._parquet_path.resolve()).replace("'", "''")
                rows = con.execute(
                    f"SELECT bin, "
                    f"quantile_cont(abs_e, 0.5), "
                    f"quantile_cont(abs_e, 0.9), "
                    f"quantile_cont(abs_e, 0.95) "
                    f"FROM read_parquet('{path_sql}') GROUP BY bin"
                ).fetchall()
            finally:
                con.close()
            for bin_label, q50, q90, q95 in rows:
                quantiles_by_bin[str(bin_label)] = (float(q50), float(q90), float(q95))

        if ordered_bins is not None:
            all_bins = list(ordered_bins) + [
                b for b in sorted(self._n.keys()) if b not in ordered_bins
            ]
        else:
            all_bins = sorted(self._n.keys())

        results: list[dict[str, Any]] = []
        for bin_label in all_bins:
            n = self._n.get(bin_label, 0)
            if n == 0:
                results.append(
                    {
                        "config_id": config_id,
                        "variant": variant,
                        "min_support": int(min_support),
                        "k": float(k),
                        "dimension": dimension,
                        "bin": str(bin_label),
                        "n_samples": 0,
                        "n_journeys": 0,
                        "mae_min": math.nan,
                        "bias_min": math.nan,
                        "rmse_min": math.nan,
                        "median_ae_min": math.nan,
                        "p90_ae_min": math.nan,
                        "p95_ae_min": math.nan,
                        "within_5_min": math.nan,
                        "within_10_min": math.nan,
                        "within_15_min": math.nan,
                        "fallback_rate": math.nan,
                        "coverage": math.nan,
                        "m0_mae_min": math.nan,
                        "gain_vs_m0_min": math.nan,
                        "gain_vs_m0_pct": math.nan,
                    }
                )
                continue

            mae = self._sum_abs_e[bin_label] / n
            m0_mae = self._sum_abs_e0[bin_label] / n
            gain_min, gain_pct = compute_gain_metrics(m0_mae, mae)
            q50, q90, q95 = quantiles_by_bin.get(
                bin_label, (math.nan, math.nan, math.nan)
            )
            fb_rate = self._fallback[bin_label] / n
            results.append(
                {
                    "config_id": config_id,
                    "variant": variant,
                    "min_support": int(min_support),
                    "k": float(k),
                    "dimension": dimension,
                    "bin": str(bin_label),
                    "n_samples": int(n),
                    "n_journeys": int(len(self._journeys.get(bin_label, set()))),
                    "mae_min": float(mae),
                    "bias_min": float(self._sum_e[bin_label] / n),
                    "rmse_min": float(math.sqrt(self._sum_sq_e[bin_label] / n)),
                    "median_ae_min": float(q50),
                    "p90_ae_min": float(q90),
                    "p95_ae_min": float(q95),
                    "within_5_min": float(self._within_5[bin_label] / n),
                    "within_10_min": float(self._within_10[bin_label] / n),
                    "within_15_min": float(self._within_15[bin_label] / n),
                    "fallback_rate": float(fb_rate),
                    "coverage": float(1.0 - fb_rate),
                    "m0_mae_min": float(m0_mae),
                    "gain_vs_m0_min": float(gain_min),
                    "gain_vs_m0_pct": float(gain_pct),
                }
            )
        return results


def classify_l1_support_bin(l1_journey_counts: np.ndarray) -> np.ndarray:
    """Map integer L1 journey counts to mutually exclusive bins: 0, 1-2, 3-5, 6-10, 11-20, 21+."""
    arr = np.asarray(l1_journey_counts, dtype=np.int64)
    if arr.ndim != 1:
        raise ValueError(f"l1_journey_counts must be 1-D, got shape {arr.shape}")
    if (arr < 0).any():
        raise ValueError("l1_journey_counts cannot be negative")
    out = np.empty(arr.shape[0], dtype=object)
    out[arr == 0] = "0"
    out[(arr >= 1) & (arr <= 2)] = "1-2"
    out[(arr >= 3) & (arr <= 5)] = "3-5"
    out[(arr >= 6) & (arr <= 10)] = "6-10"
    out[(arr >= 11) & (arr <= 20)] = "11-20"
    out[arr >= 21] = "21+"
    return out


def classify_first_eligible_level(
    lookups: pd.DataFrame, *, min_support: int = DEFAULT_MIN_SUPPORT
) -> np.ndarray:
    """Assign each row to its first eligible level L1->L5 at `min_support`, else 'baseline'.

    A level is eligible when `<level>_journey_count >= min_support` and
    `<level>_median_change` is finite. This produces mutually exclusive groups
    shared identically across H3, H4, and M0 comparisons.
    """
    n = len(lookups)
    out = np.full(n, "baseline", dtype=object)
    assigned = np.zeros(n, dtype=bool)
    for level in LEVELS_SPECIFIC_TO_GENERAL:
        counts = pd.to_numeric(lookups[f"{level}_journey_count"], errors="coerce").fillna(0).to_numpy(dtype=np.int64)
        medians = pd.to_numeric(lookups[f"{level}_median_change"], errors="coerce").to_numpy(dtype=np.float64)
        eligible = (~assigned) & (counts >= int(min_support)) & np.isfinite(medians)
        out[eligible] = level
        assigned |= eligible
    return out


def rank_leaderboard(rows: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Rank evaluation configurations and compute gain vs M0.

    Tie-breaking order (exact unrounded values):
      1. Lower unrounded pair MAE (`mae_min`)
      2. Lower p90 absolute error (`p90_ae_min`)
      3. Simpler variant: M0 -> H1 -> H2 -> H3 -> H4
      4. Smaller `min_support`
      5. Smaller `k`
    """
    if not rows:
        raise ValueError("Cannot rank an empty leaderboard")

    df = pd.DataFrame([dict(r) for r in rows])
    m0_rows = df.loc[df["variant"] == "M0"]
    if len(m0_rows) != 1:
        raise ValueError(f"Expected exactly 1 M0 row in leaderboard, found {len(m0_rows)}")
    m0_mae = float(m0_rows.iloc[0]["mae_min"])

    gains_min: list[float] = []
    gains_pct: list[float] = []
    for cand_mae in df["mae_min"].to_numpy(dtype=np.float64):
        g_min, g_pct = compute_gain_metrics(m0_mae, float(cand_mae))
        gains_min.append(g_min)
        gains_pct.append(g_pct)
    df["gain_vs_m0_min"] = gains_min
    df["gain_vs_m0_pct"] = gains_pct

    df["_variant_rank"] = df["variant"].map(VARIANT_ORDER)
    if df["_variant_rank"].isna().any():
        unknown = sorted(set(df.loc[df["_variant_rank"].isna(), "variant"].tolist()))
        raise ValueError(f"Unknown variants in leaderboard: {unknown}")

    df = df.sort_values(
        by=["mae_min", "p90_ae_min", "_variant_rank", "min_support", "k"],
        ascending=[True, True, True, True, True],
        kind="mergesort",
    ).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1, dtype=np.int64)
    df = df.drop(columns=["_variant_rank"])

    preferred_order = [
        "rank",
        "config_id",
        "variant",
        "min_support",
        "k",
        "is_default",
        "n_samples",
        "n_journeys",
        "mae_min",
        "bias_min",
        "rmse_min",
        "median_ae_min",
        "p90_ae_min",
        "p95_ae_min",
        "within_5_min",
        "within_10_min",
        "within_15_min",
        "journey_mae_min",
        "fallback_rate",
        "coverage",
        "gain_vs_m0_min",
        "gain_vs_m0_pct",
    ]
    existing_cols = [c for c in preferred_order if c in df.columns]
    extra_cols = [c for c in df.columns if c not in existing_cols]
    return df[existing_cols + extra_cols]


@dataclass(frozen=True)
class PairedBootstrapResult:
    """Paired journey-clustered bootstrap interval for MAE gain (M0 - candidate)."""

    point_gain_min: float
    ci_low_min: float
    ci_high_min: float
    n_journeys: int
    n_samples: int
    n_replicates: int
    seed: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "point_gain_min": float(self.point_gain_min),
            "ci_low_min": float(self.ci_low_min),
            "ci_high_min": float(self.ci_high_min),
            "n_journeys": int(self.n_journeys),
            "n_samples": int(self.n_samples),
            "n_replicates": int(self.n_replicates),
            "seed": int(self.seed),
            "note": (
                "Clustered by journey_id only; validation-selected configuration "
                "estimates can be optimistic."
            ),
        }


def compute_paired_journey_bootstrap(
    journey_diff_sums: Mapping[int, float],
    journey_counts: Mapping[int, int],
    *,
    n_replicates: int = DEFAULT_BOOTSTRAP_REPLICATES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> PairedBootstrapResult:
    """Estimate a paired 95% percentile bootstrap CI for MAE(M0) - MAE(candidate).

    For each journey j:
        diff_sum_j = sum_{i in j} (|e0_i| - |e_cand_i|)
        count_j    = number of validation rows in journey j

    Resamples whole journeys with replacement `n_replicates` times with `seed`,
    evaluating sum(diff_sum_sampled) / sum(count_sampled) per replicate and
    reporting percentile bounds at 2.5% and 97.5%.
    """
    if set(journey_diff_sums.keys()) != set(journey_counts.keys()):
        raise ValueError("journey_diff_sums and journey_counts must have identical journey keys")
    if n_replicates <= 0:
        raise ValueError("n_replicates must be positive")

    j_ids = sorted(journey_counts.keys())
    n_journeys = len(j_ids)
    if n_journeys == 0:
        return PairedBootstrapResult(
            point_gain_min=math.nan,
            ci_low_min=math.nan,
            ci_high_min=math.nan,
            n_journeys=0,
            n_samples=0,
            n_replicates=int(n_replicates),
            seed=int(seed),
        )

    diffs = np.array([float(journey_diff_sums[j]) for j in j_ids], dtype=np.float64)
    counts = np.array([int(journey_counts[j]) for j in j_ids], dtype=np.int64)
    if not np.isfinite(diffs).all():
        raise ValueError("journey_diff_sums contains non-finite values")
    if (counts <= 0).any():
        raise ValueError("journey_counts must be strictly positive for every journey")

    total_samples = int(np.sum(counts))
    point_gain = float(np.sum(diffs) / total_samples)

    rng = np.random.default_rng(seed)
    replicates = np.empty(n_replicates, dtype=np.float64)
    # Process in chunks to keep memory bounded even for large journey counts.
    chunk_size = 100
    for start in range(0, n_replicates, chunk_size):
        end = min(start + chunk_size, n_replicates)
        b = end - start
        idx = rng.integers(0, n_journeys, size=(b, n_journeys))
        rep_diff = diffs[idx].sum(axis=1)
        rep_count = counts[idx].sum(axis=1)
        replicates[start:end] = rep_diff / rep_count

    ci_low, ci_high = np.percentile(replicates, [2.5, 97.5])
    return PairedBootstrapResult(
        point_gain_min=point_gain,
        ci_low_min=float(ci_low),
        ci_high_min=float(ci_high),
        n_journeys=n_journeys,
        n_samples=total_samples,
        n_replicates=int(n_replicates),
        seed=int(seed),
    )
