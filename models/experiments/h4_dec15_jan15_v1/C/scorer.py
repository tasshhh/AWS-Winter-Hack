"""Honest batch scorer for Fog Mode Stage C (H4 replay predictions and residuals).

Enforces:
- Frozen H4_s1_k10 (variant="H4", min_support=1, k=10.0) explicit arguments.
- Exact model manifest SHA-256 parity against REPLAY.ready.json per fold.
- No predictor changes mid-fold, no FINAL model usage, no comparison.parquet substitution.
- Strict feature allowlist / zero target leakage into predict_batch.
- Strict sample_id and journey_id disjointness between fit and score cohorts per fold.
- Strict chronological separation: max(fit_reported_at) < fold_start <= min(score_trigger_at),
  and valid row/journey chronology inside [fold_start, fold_end).
- One-to-one post-prediction target join keyed by exact int64 sample_id.
- Signed residual convention: residual_min = actual_delay_min - predicted_delay_min (float64).
- Rejection of duplicates, missing IDs, wrong ordering, non-finite outputs, and
  undocumented fallback (while preserving legitimate H4 internal baseline carry-forward).
- F1 parity check against original comparison.parquet (tolerance 1e-6 min) when SHA-256 matches.
- F2 reference scoring (original H4 and M0 on identical F2 features) into a strictly separate file.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from models.historical.data_preparation.prepare_datasets import (
    normalize_train_type_series,
)
from models.historical.inference.predictor import (
    HistoricalPredictor,
    compute_delay_bucket,
    compute_duration_bucket,
)

from .contract import (
    COMPARISON_PARITY_TOL_MIN,
    ContractViolationError,
    DEFAULT_BATCH_SIZE,
    F2_REFERENCE_COLUMNS,
    FOLD_IDS,
    FOLD_WINDOWS_IST,
    FROZEN_K,
    FROZEN_MIN_SUPPORT,
    FROZEN_VARIANT,
    OOF_COLUMNS,
    ORIGINAL_COMPARISON_PARQUET_SHA256,
    ORIGINAL_H4_MANIFEST_SHA256,
    PERMITTED_SPLITS,
    PREDICTOR_FEATURE_COLUMNS,
    PROHIBITED_TARGET_COLUMNS,
    assert_path_allowed,
    parse_ist_timestamp,
    sha256_file,
    sha256_int64_set,
    to_ist_series,
)

VALID_H4_SELECTED_LEVELS: frozenset[str] = frozenset(
    {"L1", "L2", "L3", "L4", "L5", "baseline"}
)
VALID_M0_SELECTED_LEVELS: frozenset[str] = frozenset({"baseline"})

# Columns needed from a score feature source (may be Parquet file or directory of Parquet files).
FEATURE_META_COLUMNS: tuple[str, ...] = (
    "prediction_timestamp_ist",
)
TARGET_REQUIRED_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "destination_reported_at_ist",
)
ACTUAL_DELAY_CANDIDATES: tuple[str, ...] = (
    "actual_delay_min",
    "target_arrival_delay_min",
)


@dataclass(frozen=True)
class FoldScoreSummary:
    """Audit summary produced for a single scored fold."""

    fold_id: str
    model_manifest_sha256: str
    fit_end_exclusive_ist: str
    rows: int
    journeys: int
    trains: int
    sample_id_sha256: str
    journey_id_sha256: str
    min_prediction_timestamp_ist: str
    max_prediction_timestamp_ist: str
    min_destination_reported_at_ist: str
    max_destination_reported_at_ist: str
    fit_max_reported_at_ist: str | None
    fit_rows_checked: int
    fit_journeys_checked: int
    internal_baseline_fallback_count: int
    internal_baseline_fallback_rate: float
    selected_level_counts: dict[str, int]
    mean_residual_min: float
    batch_count: int


@dataclass(frozen=True)
class ParityCheckResult:
    """Result of comparing F1 regenerated predictions to original comparison.parquet."""

    performed: bool
    comparison_path: str | None
    comparison_sha256: str | None
    sha256_verified: bool
    matched_rows: int
    missing_in_comparison: int
    max_abs_diff_min: float | None
    mean_abs_diff_min: float | None
    tolerance_min: float
    passed: bool
    note: str


def _list_parquet_files(path: Path) -> list[Path]:
    """Resolve a single Parquet file or directory of Parquet files with strict path guard."""
    assert_path_allowed(path)
    if path.is_file():
        return [path]
    if path.is_dir():
        files = sorted(
            p for p in path.iterdir() if p.is_file() and p.suffix.lower() == ".parquet"
        )
        for f in files:
            assert_path_allowed(f)
        if not files:
            raise FileNotFoundError(f"No Parquet files found in directory: {path}")
        return files
    raise FileNotFoundError(f"Parquet path does not exist: {path}")


def load_verified_predictor(
    model_dir: Path | str,
    *,
    expected_manifest_sha256: str,
    require_production_training_rows: bool = False,
) -> HistoricalPredictor:
    """Load canonical HistoricalPredictor and verify its manifest SHA-256 strictly.

    Note: Freshly fitted F2 models have a different training row count than the frozen
    3,108,366 December V2.2 train split, so ``require_production_training_rows`` defaults
    to False while ALL manifest schema, SHA-256, file digest, key uniqueness, support,
    and quartile checks remain strictly enforced by HistoricalPredictor.
    """
    m_dir = assert_path_allowed(Path(model_dir)).resolve()
    manifest_path = m_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Model manifest not found: {manifest_path}")

    actual_sha = sha256_file(manifest_path).lower()
    if actual_sha != expected_manifest_sha256.lower():
        raise ContractViolationError(
            f"Swapped or mismatched model manifest SHA-256 at {manifest_path}: "
            f"expected {expected_manifest_sha256.lower()}, got {actual_sha}"
        )

    predictor = HistoricalPredictor(
        model_dir=m_dir,
        require_production_training_rows=require_production_training_rows,
    )
    if predictor.model_identity.lower() != expected_manifest_sha256.lower():
        raise ContractViolationError(
            f"Loaded predictor identity {predictor.model_identity} != "
            f"approved hash {expected_manifest_sha256}"
        )
    return predictor


def _validate_int64_column(series: pd.Series, name: str) -> np.ndarray:
    if len(series) == 0:
        return np.empty(0, dtype=np.int64)
    if pd.api.types.is_bool_dtype(series.dtype):
        raise ContractViolationError(f"Column {name!r} must be int64, not bool.")
    if series.isna().any():
        raise ContractViolationError(f"Column {name!r} contains missing values.")
    if not pd.api.types.is_integer_dtype(series.dtype):
        raise ContractViolationError(
            f"Column {name!r} must be integer dtype (int64), got {series.dtype}."
        )
    return series.to_numpy(dtype=np.int64, copy=False)


def _decode_or_validate_ids(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Ensure sample_id, journey_id, trigger_id, destination_event_id are valid int64 arrays.

    Supports both pre-prepared int64 IDs (from Stage 3B/A) and raw V2.2 string IDs
    by applying the canonical V2.2 bijection check when string IDs are supplied.
    """
    if "sample_id" not in df.columns:
        raise ContractViolationError("Features frame missing required column 'sample_id'.")
    sample_id = _validate_int64_column(df["sample_id"], "sample_id")
    if len(np.unique(sample_id)) != len(sample_id):
        raise ContractViolationError("Duplicate sample_id values detected in features batch.")

    out: dict[str, np.ndarray] = {"sample_id": sample_id}
    derived = {
        "journey_id": (sample_id // 1_000_000).astype(np.int64),
        "trigger_id": (sample_id // 1_000).astype(np.int64),
        "destination_event_id": (
            (sample_id // 1_000_000) * 1_000 + (sample_id % 1_000)
        ).astype(np.int64),
    }

    for col in ("journey_id", "trigger_id", "destination_event_id"):
        if col not in df.columns:
            raise ContractViolationError(f"Features frame missing required ID column {col!r}.")
        s = df[col]
        if s.isna().any():
            raise ContractViolationError(f"ID column {col!r} contains nulls.")
        if pd.api.types.is_integer_dtype(s.dtype) and not pd.api.types.is_bool_dtype(s.dtype):
            out[col] = s.to_numpy(dtype=np.int64, copy=False)
        elif pd.api.types.is_string_dtype(s.dtype) or s.dtype == object:
            if np.any(sample_id < 0):
                raise ContractViolationError(f"Negative sample_id cannot decode string {col!r}.")
            int_arr = derived[col]
            raw_vals = s.astype("string")
            chk = pd.DataFrame({"raw": raw_vals, "key": int_arr})
            if not (chk["raw"].nunique(dropna=False) == chk["key"].nunique(dropna=False) == len(chk.drop_duplicates())):
                raise ContractViolationError(
                    f"Non-bijective string-to-int64 decoding for {col!r}."
                )
            out[col] = int_arr
        else:
            raise ContractViolationError(
                f"Unsupported dtype for ID column {col!r}: {s.dtype}"
            )
    return out


def validate_and_strip_feature_batch(
    raw_batch: pd.DataFrame,
    *,
    allow_metadata_columns: Sequence[str] = ("prediction_timestamp_ist",),
) -> tuple[pd.DataFrame, pd.Series]:
    """Validate feature allowlist, reject any target/prohibited leakage, and prepare 14 predictor columns.

    Returns ``(predictor_features_df, prediction_timestamp_ist_series)``.
    """
    if not isinstance(raw_batch, pd.DataFrame):
        raise ContractViolationError(
            f"Feature batch must be a DataFrame, got {type(raw_batch).__name__}."
        )
    cols = list(raw_batch.columns)
    if len(cols) != len(set(cols)):
        raise ContractViolationError("Feature batch contains duplicate column names.")

    leaked = sorted(set(cols) & PROHIBITED_TARGET_COLUMNS)
    if leaked:
        raise ContractViolationError(
            f"Target or prohibited column leakage detected in scoring feature batch: {leaked}"
        )

    allowed_extras = set(allow_metadata_columns) | {"delay_bucket", "duration_bucket"}
    allowed_all = set(PREDICTOR_FEATURE_COLUMNS) | allowed_extras
    unexpected = sorted(set(cols) - allowed_all)
    if unexpected:
        raise ContractViolationError(
            f"Disallowed/unexpected columns in feature batch (allowlist violation): {unexpected}"
        )

    if "prediction_timestamp_ist" not in raw_batch.columns:
        raise ContractViolationError(
            "Feature batch missing required timestamp column 'prediction_timestamp_ist'."
        )

    pred_ts = to_ist_series(
        raw_batch["prediction_timestamp_ist"], field_name="prediction_timestamp_ist"
    ).reset_index(drop=True)

    ids = _decode_or_validate_ids(raw_batch)

    required_core = (
        "train_no",
        "train_type_normalized",
        "current_station_code",
        "destination_station_code",
        "current_delay_min",
        "scheduled_segment_duration_min",
        "current_zone",
        "destination_zone",
    )
    missing_core = [c for c in required_core if c not in raw_batch.columns]
    if missing_core:
        raise ContractViolationError(
            f"Feature batch missing required predictor columns: {missing_core}"
        )

    cur_delay = raw_batch["current_delay_min"].to_numpy(dtype=np.float64, copy=False)
    sched_dur = raw_batch["scheduled_segment_duration_min"].to_numpy(dtype=np.float64, copy=False)
    if not np.all(np.isfinite(cur_delay)):
        raise ContractViolationError("current_delay_min contains non-finite values.")
    if not np.all(np.isfinite(sched_dur)) or np.any(sched_dur < 0.0):
        raise ContractViolationError(
            "scheduled_segment_duration_min contains non-finite or negative values."
        )

    expected_delay_b = np.asarray(compute_delay_bucket(cur_delay), dtype=np.int8)
    expected_dur_b = np.asarray(compute_duration_bucket(sched_dur), dtype=np.int8)

    if "delay_bucket" in raw_batch.columns:
        got_db = raw_batch["delay_bucket"].to_numpy(dtype=np.int8, copy=False)
        if not np.array_equal(got_db, expected_delay_b):
            raise ContractViolationError("delay_bucket disagrees with canonical delay_edges.")
        delay_b = got_db
    else:
        delay_b = expected_delay_b

    if "duration_bucket" in raw_batch.columns:
        got_ub = raw_batch["duration_bucket"].to_numpy(dtype=np.int8, copy=False)
        if not np.array_equal(got_ub, expected_dur_b):
            raise ContractViolationError("duration_bucket disagrees with canonical duration_edges.")
        dur_b = got_ub
    else:
        dur_b = expected_dur_b

    # Construct strictly the 14 canonical feature columns (zero targets/timestamps).
    clean = pd.DataFrame(
        {
            "sample_id": pd.Series(ids["sample_id"], dtype="int64"),
            "journey_id": pd.Series(ids["journey_id"], dtype="int64"),
            "trigger_id": pd.Series(ids["trigger_id"], dtype="int64"),
            "destination_event_id": pd.Series(ids["destination_event_id"], dtype="int64"),
            "train_no": raw_batch["train_no"].astype("string").reset_index(drop=True),
            "train_type_normalized": raw_batch["train_type_normalized"]
            .astype("string")
            .reset_index(drop=True),
            "current_station_code": raw_batch["current_station_code"]
            .astype("string")
            .reset_index(drop=True),
            "destination_station_code": raw_batch["destination_station_code"]
            .astype("string")
            .reset_index(drop=True),
            "current_delay_min": pd.Series(cur_delay, dtype="float64"),
            "scheduled_segment_duration_min": pd.Series(sched_dur, dtype="float64"),
            "current_zone": raw_batch["current_zone"].astype("string").reset_index(drop=True),
            "destination_zone": raw_batch["destination_zone"]
            .astype("string")
            .reset_index(drop=True),
            "delay_bucket": pd.Series(delay_b, dtype="int8"),
            "duration_bucket": pd.Series(dur_b, dtype="int8"),
        },
        columns=list(PREDICTOR_FEATURE_COLUMNS),
    )
    return clean, pred_ts


def _validate_prediction_batch_output(
    preds: pd.DataFrame,
    expected_sample_ids: np.ndarray,
    expected_current_delay: np.ndarray,
    *,
    variant: str,
    min_support: int,
    k: float,
) -> pd.DataFrame:
    """Strictly verify predictor output alignment, order, finiteness, and fallback semantics."""
    if not isinstance(preds, pd.DataFrame):
        raise ContractViolationError(
            f"Predictor returned {type(preds).__name__}, expected DataFrame."
        )
    req_cols = (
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
    missing = [c for c in req_cols if c not in preds.columns]
    if missing:
        raise ContractViolationError(f"Predictor output missing columns: {missing}")

    if len(preds) != len(expected_sample_ids):
        raise ContractViolationError(
            f"Predictor output row count {len(preds)} != input batch count {len(expected_sample_ids)}."
        )

    out_ids = _validate_int64_column(preds["sample_id"], "preds.sample_id")
    if not np.array_equal(out_ids, expected_sample_ids):
        raise ContractViolationError(
            "Predictor output sample_id ordering or membership does not match input batch exactly."
        )

    if len(preds) == 0:
        return preds

    # Verify frozen hyperparameters were actually honored.
    if not (preds["variant"].astype("string") == variant).all():
        raise ContractViolationError(
            f"Predictor output variant mismatch; expected {variant!r}."
        )
    if not (preds["min_support"].to_numpy(dtype=np.int64) == int(min_support)).all():
        raise ContractViolationError(
            f"Predictor output min_support mismatch; expected {min_support}."
        )
    if not np.allclose(
        preds["k"].to_numpy(dtype=np.float64), float(k), rtol=0.0, atol=1e-12
    ):
        raise ContractViolationError(f"Predictor output k mismatch; expected {k}.")

    pred_change = preds["predicted_change_min"].to_numpy(dtype=np.float64, copy=False)
    pred_delay = preds["predicted_delay_min"].to_numpy(dtype=np.float64, copy=False)
    if not np.all(np.isfinite(pred_change)):
        raise ContractViolationError("predicted_change_min contains non-finite values.")
    if not np.all(np.isfinite(pred_delay)):
        raise ContractViolationError("predicted_delay_min contains non-finite values.")

    if not np.allclose(
        pred_delay, expected_current_delay + pred_change, rtol=0.0, atol=1e-9
    ):
        raise ContractViolationError(
            "predicted_delay_min disagrees with current_delay_min + predicted_change_min."
        )

    # Distinguish legitimate H4 internal carry-forward from undocumented fallback/corruption.
    sel_level = preds["selected_level"].astype("string")
    if sel_level.isna().any():
        raise ContractViolationError("selected_level contains null values.")
    allowed_levels = (
        VALID_M0_SELECTED_LEVELS if variant == "M0" else VALID_H4_SELECTED_LEVELS
    )
    bad_levels = sorted(set(sel_level.unique().tolist()) - allowed_levels)
    if bad_levels:
        raise ContractViolationError(
            f"Undocumented selected_level value(s) in predictor output: {bad_levels}"
        )

    fb = preds["baseline_fallback"].to_numpy(dtype=bool, copy=False)
    sel_jc = _validate_int64_column(
        preds["selected_journey_count"], "selected_journey_count"
    )
    levels_used = preds["levels_used"].astype("string")
    if levels_used.isna().any():
        raise ContractViolationError("levels_used contains null values.")

    is_baseline = (sel_level == "baseline").to_numpy(dtype=bool)
    if not np.array_equal(fb, is_baseline):
        raise ContractViolationError(
            "Inconsistent fallback flags: baseline_fallback must equal (selected_level == 'baseline')."
        )
    if np.any(fb):
        # Legitimate internal carry-forward must have zero correction, zero support, and empty levels_used.
        if not np.all(pred_change[fb] == 0.0):
            raise ContractViolationError(
                "Corrupt fallback row: baseline_fallback=True but predicted_change_min != 0."
            )
        if not np.all(sel_jc[fb] == 0):
            raise ContractViolationError(
                "Corrupt fallback row: baseline_fallback=True but selected_journey_count != 0."
            )
        if not np.all((levels_used[fb] == "").to_numpy(dtype=bool)):
            raise ContractViolationError(
                "Corrupt fallback row: baseline_fallback=True but levels_used is non-empty."
            )
    if np.any(~fb):
        if np.any(sel_jc[~fb] < int(min_support)):
            raise ContractViolationError(
                "Non-fallback row has selected_journey_count < min_support."
            )
        if np.any((levels_used[~fb] == "").to_numpy(dtype=bool)):
            raise ContractViolationError(
                "Non-fallback row has empty levels_used."
            )

    return preds


def _iter_parquet_batches(
    path: Path,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    columns: Sequence[str] | None = None,
) -> Iterator[pd.DataFrame]:
    """Stream bounded pandas DataFrames from a Parquet file or directory of Parquet files."""
    files = _list_parquet_files(path)
    for f in files:
        with pq.ParquetFile(f) as pf:
            for batch in pf.iter_batches(batch_size=batch_size, columns=list(columns) if columns else None):
                yield batch.to_pandas()


def load_fit_membership_from_index(
    index_parquet_path: Path,
    *,
    fit_column: str,
) -> tuple[np.ndarray, np.ndarray, pd.Timestamp | None]:
    """Read fit sample_id, journey_key/journey_id, and max(destination_reported_at_ist) from A's index.parquet."""
    assert_path_allowed(index_parquet_path)
    schema_names = set(pq.read_schema(index_parquet_path).names)
    if fit_column not in schema_names:
        raise ContractViolationError(
            f"index.parquet missing fit membership column {fit_column!r}."
        )
    jid_col = "journey_key" if "journey_key" in schema_names else "journey_id"
    cols = ["sample_id", jid_col, fit_column]
    if "destination_reported_at_ist" in schema_names:
        cols.append("destination_reported_at_ist")

    tbl = pq.read_table(index_parquet_path, columns=cols).to_pandas()
    mask = tbl[fit_column].to_numpy(dtype=bool, copy=False)
    sub = tbl.loc[mask]
    if len(sub) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), None

    sids = _validate_int64_column(sub["sample_id"], f"index.{fit_column}.sample_id")
    if pd.api.types.is_integer_dtype(sub[jid_col].dtype):
        jids = _validate_int64_column(sub[jid_col], f"index.{fit_column}.{jid_col}")
    else:
        jids = (sids // 1_000_000).astype(np.int64)
    max_rep: pd.Timestamp | None = None
    if "destination_reported_at_ist" in sub.columns:
        ts = to_ist_series(
            sub["destination_reported_at_ist"],
            field_name=f"index.{fit_column}.destination_reported_at_ist",
        )
        max_rep = ts.max()
    return np.unique(sids), np.unique(jids), max_rep


def iter_index_backed_feature_batches(
    index_parquet_path: Path,
    *,
    score_column: str,
    v22_release_root: Path,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> Iterator[pd.DataFrame]:
    """Stream strictly target-free canonical feature batches from V2.2 context partitions selected by A's index.parquet."""
    assert_path_allowed(index_parquet_path)
    assert_path_allowed(v22_release_root)

    idx_df = pq.read_table(
        index_parquet_path,
        columns=["sample_id", "original_split", "source_partition", score_column],
    ).to_pandas()
    sub = idx_df.loc[idx_df[score_column].to_numpy(dtype=bool, copy=False)]
    if len(sub) == 0:
        return

    splits = sorted(sub["original_split"].astype(str).unique().tolist())
    bad_splits = [s for s in splits if s not in PERMITTED_SPLITS]
    if bad_splits:
        raise ContractViolationError(
            f"index.parquet references forbidden split(s) {bad_splits} for {score_column}."
        )

    context_cols = [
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
        "prediction_timestamp_ist",
    ]

    for (split_name, part_name), grp in sub.groupby(
        ["original_split", "source_partition"], sort=True
    ):
        split_s = str(split_name)
        if split_s not in PERMITTED_SPLITS:
            raise ContractViolationError(f"Forbidden split {split_s!r} encountered.")
        part_file = assert_path_allowed(
            v22_release_root / "context" / split_s / str(part_name)
        )
        if not part_file.is_file():
            raise FileNotFoundError(f"Context partition not found: {part_file}")

        wanted_sids = grp["sample_id"].to_numpy(dtype=np.int64, copy=False)
        wanted_set = set(int(x) for x in wanted_sids.tolist())
        schema_names = set(pq.read_schema(part_file).names)
        read_cols = [c for c in context_cols if c in schema_names]
        if "train_type_normalized" not in schema_names and "train_type" in schema_names:
            read_cols.append("train_type")

        matched_chunks: list[pd.DataFrame] = []
        matched_count = 0
        with pq.ParquetFile(part_file) as pf:
            for rec_batch in pf.iter_batches(batch_size=batch_size, columns=read_cols):
                chunk = rec_batch.to_pandas()
                mask = chunk["sample_id"].isin(wanted_set).to_numpy(dtype=bool)
                if not np.any(mask):
                    continue
                sel = chunk.loc[mask].copy()
                if "train_type_normalized" not in sel.columns and "train_type" in sel.columns:
                    sel["train_type_normalized"] = normalize_train_type_series(sel["train_type"])
                    sel = sel.drop(columns=["train_type"])
                else:
                    sel["train_type_normalized"] = normalize_train_type_series(
                        sel["train_type_normalized"]
                    )
                matched_count += len(sel)
                matched_chunks.append(sel)

        if matched_count != len(wanted_sids):
            raise ContractViolationError(
                f"Partition {split_s}/{part_name} matched {matched_count} rows, "
                f"expected {len(wanted_sids)} from index.{score_column}."
            )
        for mc in matched_chunks:
            yield mc


def load_index_backed_targets(
    index_parquet_path: Path,
    *,
    score_column: str,
    v22_release_root: Path,
) -> pd.DataFrame:
    """Load strictly post-prediction targets from explicit V2.2 target partitions selected by A's index.parquet."""
    assert_path_allowed(index_parquet_path)
    assert_path_allowed(v22_release_root)

    idx_df = pq.read_table(
        index_parquet_path,
        columns=["sample_id", "original_split", "source_partition", score_column],
    ).to_pandas()
    sub = idx_df.loc[idx_df[score_column].to_numpy(dtype=bool, copy=False)]
    if len(sub) == 0:
        raise ContractViolationError(f"index.{score_column} selected zero score rows.")

    chunks: list[pd.DataFrame] = []
    for (split_name, part_name), grp in sub.groupby(
        ["original_split", "source_partition"], sort=True
    ):
        split_s = str(split_name)
        if split_s not in PERMITTED_SPLITS:
            raise ContractViolationError(f"Forbidden split {split_s!r} encountered in targets.")
        part_file = assert_path_allowed(
            v22_release_root / "targets" / split_s / str(part_name)
        )
        if not part_file.is_file():
            raise FileNotFoundError(f"Targets partition not found: {part_file}")

        wanted_sids = grp["sample_id"].to_numpy(dtype=np.int64, copy=False)
        wanted_set = set(int(x) for x in wanted_sids.tolist())
        tbl = pq.read_table(
            part_file,
            columns=[
                "sample_id",
                "destination_reported_at_ist",
                "target_arrival_delay_min",
            ],
        ).to_pandas()
        sel = tbl.loc[tbl["sample_id"].isin(wanted_set)].copy()
        if len(sel) != len(wanted_sids):
            raise ContractViolationError(
                f"Targets partition {split_s}/{part_name} matched {len(sel)} rows, "
                f"expected {len(wanted_sids)}."
            )
        part = pd.DataFrame(
            {
                "sample_id": pd.Series(
                    _validate_int64_column(sel["sample_id"], "targets.sample_id"),
                    dtype="int64",
                ),
                "destination_reported_at_ist": to_ist_series(
                    sel["destination_reported_at_ist"],
                    field_name="targets.destination_reported_at_ist",
                ).reset_index(drop=True),
                "actual_delay_min": pd.Series(
                    sel["target_arrival_delay_min"].to_numpy(dtype=np.float64, copy=False),
                    dtype="float64",
                ),
            }
        )
        if not np.all(np.isfinite(part["actual_delay_min"].to_numpy(dtype=np.float64))):
            raise ContractViolationError(
                f"Targets partition {split_s}/{part_name} has non-finite target_arrival_delay_min."
            )
        chunks.append(part)

    targets = pd.concat(chunks, ignore_index=True)
    if len(np.unique(targets["sample_id"].to_numpy(dtype=np.int64))) != len(targets):
        raise ContractViolationError("Duplicate sample_id values in index-backed score targets.")
    return targets


def load_fit_membership_and_bounds(
    *,
    fit_cohort_path: Path | None = None,
    fit_features_path: Path | None = None,
    fit_targets_path: Path | None = None,
    fallback_max_reported_at_ist: str | None = None,
) -> tuple[np.ndarray, np.ndarray, pd.Timestamp | None]:
    """Load fit sample_ids, journey_ids, and max(destination_reported_at_ist) for disjointness/chronology checks."""
    sample_chunks: list[np.ndarray] = []
    journey_chunks: list[np.ndarray] = []
    max_reported: pd.Timestamp | None = None

    def _consume_ts(series: pd.Series) -> None:
        nonlocal max_reported
        ts = to_ist_series(series, field_name="fit.destination_reported_at_ist")
        if len(ts) > 0:
            cand = ts.max()
            if max_reported is None or cand > max_reported:
                max_reported = cand

    if fit_cohort_path is not None:
        files = _list_parquet_files(fit_cohort_path)
        for f in files:
            schema_names = set(pq.read_schema(f).names)
            cols = [
                c
                for c in ("sample_id", "journey_id", "destination_reported_at_ist")
                if c in schema_names
            ]
            if "sample_id" not in cols:
                raise ContractViolationError(
                    f"Fit cohort file {f} missing 'sample_id'."
                )
            for chunk in _iter_parquet_batches(f, columns=cols):
                sids = _validate_int64_column(chunk["sample_id"], "fit.sample_id")
                sample_chunks.append(sids)
                if "journey_id" in chunk.columns:
                    if pd.api.types.is_integer_dtype(chunk["journey_id"].dtype):
                        journey_chunks.append(
                            _validate_int64_column(chunk["journey_id"], "fit.journey_id")
                        )
                    else:
                        journey_chunks.append((sids // 1_000_000).astype(np.int64))
                else:
                    journey_chunks.append((sids // 1_000_000).astype(np.int64))
                if "destination_reported_at_ist" in chunk.columns:
                    _consume_ts(chunk["destination_reported_at_ist"])
    elif fit_features_path is not None:
        for f in _list_parquet_files(fit_features_path):
            schema_names = set(pq.read_schema(f).names)
            cols = [c for c in ("sample_id", "journey_id") if c in schema_names]
            for chunk in _iter_parquet_batches(f, columns=cols):
                sids = _validate_int64_column(chunk["sample_id"], "fit.sample_id")
                sample_chunks.append(sids)
                if "journey_id" in chunk.columns and pd.api.types.is_integer_dtype(chunk["journey_id"].dtype):
                    journey_chunks.append(
                        _validate_int64_column(chunk["journey_id"], "fit.journey_id")
                    )
                else:
                    journey_chunks.append((sids // 1_000_000).astype(np.int64))

    if max_reported is None and fit_targets_path is not None:
        for f in _list_parquet_files(fit_targets_path):
            schema_names = set(pq.read_schema(f).names)
            if "destination_reported_at_ist" in schema_names:
                for chunk in _iter_parquet_batches(
                    f, columns=("destination_reported_at_ist",)
                ):
                    _consume_ts(chunk["destination_reported_at_ist"])

    if max_reported is None and fallback_max_reported_at_ist is not None:
        max_reported = parse_ist_timestamp(
            fallback_max_reported_at_ist, field_name="fit_max_reported_at_ist"
        )

    fit_sids = (
        np.unique(np.concatenate(sample_chunks))
        if sample_chunks
        else np.empty(0, dtype=np.int64)
    )
    fit_jids = (
        np.unique(np.concatenate(journey_chunks))
        if journey_chunks
        else np.empty(0, dtype=np.int64)
    )
    return fit_sids, fit_jids, max_reported


def _load_targets_table(targets_path: Path) -> pd.DataFrame:
    """Load score targets strictly AFTER predictions and validate 1:1 integrity."""
    chunks: list[pd.DataFrame] = []
    for f in _list_parquet_files(targets_path):
        schema_names = set(pq.read_schema(f).names)
        actual_col = None
        for cand in ACTUAL_DELAY_CANDIDATES:
            if cand in schema_names:
                actual_col = cand
                break
        if actual_col is None:
            raise ContractViolationError(
                f"Targets file {f} missing actual delay column (expected one of {ACTUAL_DELAY_CANDIDATES})."
            )
        missing_req = [c for c in TARGET_REQUIRED_COLUMNS if c not in schema_names]
        if missing_req:
            raise ContractViolationError(
                f"Targets file {f} missing required columns: {missing_req}"
            )
        cols = ["sample_id", "destination_reported_at_ist", actual_col]
        if "journey_id" in schema_names:
            cols.append("journey_id")

        for batch in _iter_parquet_batches(f, columns=cols):
            part = pd.DataFrame(
                {
                    "sample_id": pd.Series(
                        _validate_int64_column(batch["sample_id"], "targets.sample_id"),
                        dtype="int64",
                    ),
                    "destination_reported_at_ist": to_ist_series(
                        batch["destination_reported_at_ist"],
                        field_name="targets.destination_reported_at_ist",
                    ).reset_index(drop=True),
                    "actual_delay_min": pd.Series(
                        batch[actual_col].to_numpy(dtype=np.float64, copy=False),
                        dtype="float64",
                    ),
                }
            )
            if not np.all(np.isfinite(part["actual_delay_min"].to_numpy(dtype=np.float64))):
                raise ContractViolationError(
                    f"Targets file {f} contains non-finite {actual_col} values."
                )
            chunks.append(part)

    if not chunks:
        raise ContractViolationError(f"Targets source {targets_path} contains zero rows.")

    targets = pd.concat(chunks, ignore_index=True)
    if len(np.unique(targets["sample_id"].to_numpy(dtype=np.int64))) != len(targets):
        raise ContractViolationError("Duplicate sample_id values detected in score targets.")
    return targets


def _assert_disjoint_int64(a: np.ndarray, b: np.ndarray, label: str) -> None:
    if len(a) == 0 or len(b) == 0:
        return
    overlap = np.intersect1d(a, b, assume_unique=False)
    if len(overlap) > 0:
        raise ContractViolationError(
            f"Fit/score overlap violation on {label}: {len(overlap)} overlapping ID(s), "
            f"first={int(overlap[0])}."
        )


def _validate_fold_chronology(
    df: pd.DataFrame,
    *,
    fold_id: str,
    fit_max_reported_at: pd.Timestamp | None,
    fold_start_ist: pd.Timestamp,
    fold_end_exclusive_ist: pd.Timestamp,
) -> None:
    """Verify strict chronological causality: fit_max < fold_start <= score_min and whole-journey window."""
    if len(df) == 0:
        raise ContractViolationError(f"Fold {fold_id} has zero score rows.")

    pred_ts = df["prediction_timestamp_ist"]
    dest_ts = df["destination_reported_at_ist"]

    # Per-row chronology: destination cannot be reported before prediction timestamp.
    if (dest_ts < pred_ts).any():
        bad_n = int((dest_ts < pred_ts).sum())
        raise ContractViolationError(
            f"Fold {fold_id} has {bad_n} row(s) with destination_reported_at_ist < prediction_timestamp_ist."
        )

    min_pred = pred_ts.min()
    max_dest = dest_ts.max()

    if fit_max_reported_at is not None and not (fit_max_reported_at < fold_start_ist):
        raise ContractViolationError(
            f"Fold {fold_id} temporal leakage: max(fit_reported_at)={fit_max_reported_at.isoformat()} "
            f"is not strictly before fold_start={fold_start_ist.isoformat()}."
        )

    if not (min_pred >= fold_start_ist):
        raise ContractViolationError(
            f"Fold {fold_id} temporal leakage: min(score_trigger_at)={min_pred.isoformat()} "
            f"< fold_start={fold_start_ist.isoformat()}."
        )

    if not (max_dest < fold_end_exclusive_ist):
        raise ContractViolationError(
            f"Fold {fold_id} upper bound violation: max(destination_reported_at_ist)={max_dest.isoformat()} "
            f">= fold_end_exclusive={fold_end_exclusive_ist.isoformat()}."
        )

    # Whole-journey bounds check inside [fold_start, fold_end_exclusive).
    j_bounds = (
        pd.DataFrame(
            {
                "journey_id": df["journey_id"].to_numpy(dtype=np.int64),
                "pred_ts": pred_ts.to_numpy(),
                "dest_ts": dest_ts.to_numpy(),
            }
        )
        .groupby("journey_id", sort=False)
        .agg(min_pred=("pred_ts", "min"), max_dest=("dest_ts", "max"))
    )
    if (j_bounds["min_pred"] < fold_start_ist).any() or (
        j_bounds["max_dest"] >= fold_end_exclusive_ist
    ).any():
        raise ContractViolationError(
            f"Fold {fold_id} contains journeys outside [{fold_start_ist.isoformat()}, "
            f"{fold_end_exclusive_ist.isoformat()})."
        )


def score_fold(
    *,
    fold_id: str,
    predictor: HistoricalPredictor,
    approved_manifest_sha256: str,
    feature_batches: Iterator[pd.DataFrame],
    targets_loader: Callable[[], pd.DataFrame],
    fit_sample_ids: np.ndarray,
    fit_journey_ids: np.ndarray,
    fit_max_reported_at: pd.Timestamp | None,
    fold_start_ist: pd.Timestamp,
    fold_end_exclusive_ist: pd.Timestamp,
    variant: str = FROZEN_VARIANT,
    min_support: int = FROZEN_MIN_SUPPORT,
    k: float = FROZEN_K,
) -> tuple[pd.DataFrame, FoldScoreSummary]:
    """Run strict batch scoring for one fold, then join targets one-to-one after prediction."""
    if fold_id not in FOLD_IDS:
        raise ContractViolationError(f"Unsupported fold_id {fold_id!r}; expected one of {FOLD_IDS}.")

    if predictor.model_identity.lower() != approved_manifest_sha256.lower():
        raise ContractViolationError(
            f"Predictor model identity {predictor.model_identity} != "
            f"approved hash {approved_manifest_sha256} for fold {fold_id}."
        )

    # Phase 1: score all feature batches strictly BEFORE loading/joining targets.
    pred_parts: list[pd.DataFrame] = []
    seen_sample_ids: set[int] = set()
    batch_count = 0

    for raw_batch in feature_batches:
        batch_count += 1
        clean_features, pred_ts = validate_and_strip_feature_batch(raw_batch)
        if len(clean_features) == 0:
            continue

        batch_sids = clean_features["sample_id"].to_numpy(dtype=np.int64, copy=False)
        # Check cross-batch duplicate sample_id immediately.
        prev_len = len(seen_sample_ids)
        seen_sample_ids.update(int(x) for x in batch_sids.tolist())
        if len(seen_sample_ids) != prev_len + len(batch_sids):
            raise ContractViolationError(
                f"Fold {fold_id} contains duplicate sample_id across feature batches."
            )

        # Call canonical predictor on target-free 14-column DataFrame with explicit frozen args.
        preds = predictor.predict_batch(
            clean_features,
            variant=variant,
            min_support=min_support,
            k=k,
        )
        _validate_prediction_batch_output(
            preds,
            batch_sids,
            clean_features["current_delay_min"].to_numpy(dtype=np.float64, copy=False),
            variant=variant,
            min_support=min_support,
            k=k,
        )

        # Persist batch predictions keyed by exact original int64 sample_id.
        part = pd.DataFrame(
            {
                "sample_id": clean_features["sample_id"].astype("int64"),
                "journey_id": clean_features["journey_id"].astype("int64"),
                "train_no": clean_features["train_no"].astype("string"),
                "prediction_timestamp_ist": pred_ts,
                "scheduled_segment_duration_min": clean_features[
                    "scheduled_segment_duration_min"
                ].astype("float64"),
                "current_delay_min": clean_features["current_delay_min"].astype("float64"),
                "predicted_delay_min": preds["predicted_delay_min"].astype("float64"),
                "predicted_change_min": preds["predicted_change_min"].astype("float64"),
                "selected_level": preds["selected_level"].astype("string"),
                "selected_journey_count": preds["selected_journey_count"].astype("int64"),
                "levels_used": preds["levels_used"].astype("string"),
                "baseline_fallback": preds["baseline_fallback"].astype("bool"),
            }
        )
        pred_parts.append(part)

    if not pred_parts:
        raise ContractViolationError(f"Fold {fold_id} produced zero scored rows.")

    pred_df = pd.concat(pred_parts, ignore_index=True)

    # Confirm predictor identity did not change mid-fold.
    if predictor.model_identity.lower() != approved_manifest_sha256.lower():
        raise ContractViolationError(f"Predictor identity changed mid-fold {fold_id}.")

    # Enforce disjointness between fit and score sample_ids and physical journey_ids.
    score_sids = pred_df["sample_id"].to_numpy(dtype=np.int64, copy=False)
    score_jids = pred_df["journey_id"].to_numpy(dtype=np.int64, copy=False)
    _assert_disjoint_int64(fit_sample_ids, score_sids, f"{fold_id}.sample_id")
    _assert_disjoint_int64(fit_journey_ids, score_jids, f"{fold_id}.journey_id")

    # Phase 2: load targets ONLY after all predictions are persisted, then join 1:1 on sample_id.
    targets_df = targets_loader()
    target_sids = _validate_int64_column(targets_df["sample_id"], "targets.sample_id")
    if len(np.unique(target_sids)) != len(target_sids):
        raise ContractViolationError(f"Fold {fold_id} targets contain duplicate sample_id.")

    if len(target_sids) != len(score_sids) or not np.array_equal(
        np.sort(target_sids), np.sort(score_sids)
    ):
        missing_in_targets = int(len(np.setdiff1d(score_sids, target_sids)))
        extra_in_targets = int(len(np.setdiff1d(target_sids, score_sids)))
        raise ContractViolationError(
            f"Fold {fold_id} 1:1 sample_id parity failed between predictions and targets: "
            f"pred_rows={len(score_sids)}, target_rows={len(target_sids)}, "
            f"missing_in_targets={missing_in_targets}, extra_in_targets={extra_in_targets}."
        )

    joined = pred_df.merge(
        targets_df[["sample_id", "destination_reported_at_ist", "actual_delay_min"]],
        on="sample_id",
        how="inner",
        validate="one_to_one",
    )
    if len(joined) != len(pred_df):
        raise ContractViolationError(
            f"Fold {fold_id} post-prediction target join changed row count: "
            f"{len(pred_df)} -> {len(joined)}."
        )

    # Sort deterministically by sample_id so batch ordering can never perturb outputs.
    joined = joined.sort_values("sample_id", kind="mergesort").reset_index(drop=True)

    # Validate strict chronology and window boundaries.
    _validate_fold_chronology(
        joined,
        fold_id=fold_id,
        fit_max_reported_at=fit_max_reported_at,
        fold_start_ist=fold_start_ist,
        fold_end_exclusive_ist=fold_end_exclusive_ist,
    )

    # Compute unrounded float64 signed residuals: actual - predicted.
    actual = joined["actual_delay_min"].to_numpy(dtype=np.float64, copy=False)
    predicted = joined["predicted_delay_min"].to_numpy(dtype=np.float64, copy=False)
    if not np.all(np.isfinite(actual)) or not np.all(np.isfinite(predicted)):
        raise ContractViolationError(
            f"Fold {fold_id} contains non-finite actual or predicted delay values."
        )
    residual = actual - predicted
    if not np.all(np.isfinite(residual)):
        raise ContractViolationError(f"Fold {fold_id} contains non-finite residual_min.")

    fit_end_str = fold_start_ist.isoformat()
    joined["fold_id"] = pd.Series([fold_id] * len(joined), dtype="string")
    joined["model_manifest_sha256"] = pd.Series(
        [approved_manifest_sha256.lower()] * len(joined), dtype="string"
    )
    joined["fit_end_exclusive_ist"] = pd.Series([fit_end_str] * len(joined), dtype="string")
    joined["residual_min"] = pd.Series(residual, dtype="float64")

    oof_df = joined[list(OOF_COLUMNS)].copy()

    fb_count = int(oof_df["baseline_fallback"].sum())
    level_counts = {
        str(k): int(v)
        for k, v in oof_df["selected_level"].value_counts(dropna=False).items()
    }
    summary = FoldScoreSummary(
        fold_id=fold_id,
        model_manifest_sha256=approved_manifest_sha256.lower(),
        fit_end_exclusive_ist=fit_end_str,
        rows=int(len(oof_df)),
        journeys=int(oof_df["journey_id"].nunique()),
        trains=int(oof_df["train_no"].nunique()),
        sample_id_sha256=sha256_int64_set(oof_df["sample_id"].to_numpy(dtype=np.int64)),
        journey_id_sha256=sha256_int64_set(oof_df["journey_id"].to_numpy(dtype=np.int64)),
        min_prediction_timestamp_ist=oof_df["prediction_timestamp_ist"].min().isoformat(),
        max_prediction_timestamp_ist=oof_df["prediction_timestamp_ist"].max().isoformat(),
        min_destination_reported_at_ist=oof_df["destination_reported_at_ist"].min().isoformat(),
        max_destination_reported_at_ist=oof_df["destination_reported_at_ist"].max().isoformat(),
        fit_max_reported_at_ist=(
            fit_max_reported_at.isoformat() if fit_max_reported_at is not None else None
        ),
        fit_rows_checked=int(len(fit_sample_ids)),
        fit_journeys_checked=int(len(fit_journey_ids)),
        internal_baseline_fallback_count=fb_count,
        internal_baseline_fallback_rate=float(fb_count / len(oof_df)),
        selected_level_counts=level_counts,
        mean_residual_min=float(np.mean(residual)),
        batch_count=batch_count,
    )
    return oof_df, summary


def score_f2_references(
    *,
    original_h4_predictor: HistoricalPredictor,
    feature_batches_factory: Callable[[], Iterator[pd.DataFrame]],
    f2_targets_df: pd.DataFrame,
    f2_sample_id_sha256: str,
) -> pd.DataFrame:
    """Score original December H4 and carry-forward M0 on identical F2 features in a separate frame.

    Never pools these reference rows with replay oof.parquet.
    """
    fold_start = parse_ist_timestamp(
        FOLD_WINDOWS_IST["F2"]["score_start_inclusive_ist"], field_name="F2.start"
    )
    fold_end = parse_ist_timestamp(
        FOLD_WINDOWS_IST["F2"]["score_end_exclusive_ist"], field_name="F2.end"
    )

    ref_frames: list[pd.DataFrame] = []
    for ref_label, variant, min_support, k in (
        ("original_H4_s1_k10", FROZEN_VARIANT, FROZEN_MIN_SUPPORT, FROZEN_K),
        ("M0_carry_forward", "M0", FROZEN_MIN_SUPPORT, FROZEN_K),
    ):
        df, summary = score_fold(
            fold_id="F2",
            predictor=original_h4_predictor,
            approved_manifest_sha256=original_h4_predictor.model_identity,
            feature_batches=feature_batches_factory(),
            targets_loader=lambda: f2_targets_df,
            fit_sample_ids=np.empty(0, dtype=np.int64),
            fit_journey_ids=np.empty(0, dtype=np.int64),
            fit_max_reported_at=None,
            fold_start_ist=fold_start,
            fold_end_exclusive_ist=fold_end,
            variant=variant,
            min_support=min_support,
            k=k,
        )
        if summary.sample_id_sha256 != f2_sample_id_sha256:
            raise ContractViolationError(
                f"F2 reference {ref_label} sample_id membership digest does not match F2 replay."
            )
        ref_df = df.copy()
        ref_df["reference_model"] = pd.Series([ref_label] * len(ref_df), dtype="string")
        ref_frames.append(ref_df[list(F2_REFERENCE_COLUMNS)])

    return pd.concat(ref_frames, ignore_index=True)


def check_f1_parity_against_comparison(
    f1_oof: pd.DataFrame,
    comparison_path: Path | str,
    *,
    expected_sha256: str = ORIGINAL_COMPARISON_PARQUET_SHA256,
    tolerance_min: float = COMPARISON_PARITY_TOL_MIN,
    prediction_column: str = "H4_s1_k10_predicted_delay_min",
    require_parity: bool = True,
    expected_f1_rows: int | None = None,
) -> ParityCheckResult:
    """Compare regenerated F1 predictions against original comparison.parquet by sample_id.

    When ``require_parity=True`` (default for production runs), missing comparison.parquet,
    SHA-256 mismatch, incomplete F1 coverage, missing/non-finite predictions, or max abs
    diff > tolerance_min all return ``passed=False``.
    """
    c_path = Path(comparison_path)
    n_f1 = int(len(f1_oof))
    if not c_path.is_file():
        return ParityCheckResult(
            performed=False,
            comparison_path=str(c_path),
            comparison_sha256=None,
            sha256_verified=False,
            matched_rows=0,
            missing_in_comparison=n_f1,
            max_abs_diff_min=None,
            mean_abs_diff_min=None,
            tolerance_min=tolerance_min,
            passed=not require_parity,
            note=(
                "comparison.parquet missing; required F1 parity check failed."
                if require_parity
                else "comparison.parquet not present; skipped parity check (fixture mode)."
            ),
        )

    assert_path_allowed(c_path)
    actual_sha = sha256_file(c_path).lower()
    if actual_sha != expected_sha256.lower():
        return ParityCheckResult(
            performed=False,
            comparison_path=str(c_path),
            comparison_sha256=actual_sha,
            sha256_verified=False,
            matched_rows=0,
            missing_in_comparison=n_f1,
            max_abs_diff_min=None,
            mean_abs_diff_min=None,
            tolerance_min=tolerance_min,
            passed=False,
            note=(
                f"comparison.parquet SHA-256 mismatch: expected {expected_sha256.lower()}, "
                f"got {actual_sha}; parity check aborted and failed."
            ),
        )

    f1_sids = _validate_int64_column(f1_oof["sample_id"], "f1_oof.sample_id")
    if len(np.unique(f1_sids)) != n_f1:
        raise ContractViolationError("f1_oof contains duplicate sample_id values.")

    cmp_table = pq.read_table(c_path, columns=["sample_id", prediction_column]).to_pandas()
    cmp_sids = _validate_int64_column(cmp_table["sample_id"], "comparison.sample_id")
    if len(np.unique(cmp_sids)) != len(cmp_sids):
        raise ContractViolationError("comparison.parquet contains duplicate sample_id values.")

    merged = f1_oof[["sample_id", "predicted_delay_min"]].merge(
        cmp_table[["sample_id", prediction_column]],
        on="sample_id",
        how="left",
        validate="one_to_one",
    )
    cmp_vals = merged[prediction_column].to_numpy(dtype=np.float64, copy=False)
    valid_mask = np.isfinite(cmp_vals)
    matched_rows = int(np.sum(valid_mask))
    missing_cnt = int(n_f1 - matched_rows)

    if matched_rows == 0:
        return ParityCheckResult(
            performed=True,
            comparison_path=str(c_path),
            comparison_sha256=actual_sha,
            sha256_verified=True,
            matched_rows=0,
            missing_in_comparison=missing_cnt,
            max_abs_diff_min=None,
            mean_abs_diff_min=None,
            tolerance_min=tolerance_min,
            passed=False,
            note="Zero F1 sample_ids matched finite predictions in comparison.parquet.",
        )

    diff = np.abs(
        merged["predicted_delay_min"].to_numpy(dtype=np.float64)[valid_mask]
        - cmp_vals[valid_mask]
    )
    max_diff = float(np.max(diff))
    mean_diff = float(np.mean(diff))
    count_ok = (expected_f1_rows is None) or (matched_rows == int(expected_f1_rows))
    ok = (
        (missing_cnt == 0)
        and (matched_rows == n_f1)
        and count_ok
        and math.isfinite(max_diff)
        and (max_diff <= tolerance_min)
    )
    note_parts: list[str] = []
    if ok:
        note_parts.append(
            f"Exact 1:1 parity verified on all {matched_rows:,} F1 sample_ids "
            f"(max_abs_diff={max_diff:.3e} <= {tolerance_min})."
        )
    else:
        if missing_cnt > 0:
            note_parts.append(f"missing_or_nonfinite={missing_cnt}")
        if not count_ok:
            note_parts.append(
                f"matched_rows={matched_rows} != expected_f1_rows={expected_f1_rows}"
            )
        if not (math.isfinite(max_diff) and max_diff <= tolerance_min):
            note_parts.append(f"max_abs_diff={max_diff:.9g} > {tolerance_min}")
    return ParityCheckResult(
        performed=True,
        comparison_path=str(c_path),
        comparison_sha256=actual_sha,
        sha256_verified=True,
        matched_rows=matched_rows,
        missing_in_comparison=missing_cnt,
        max_abs_diff_min=max_diff,
        mean_abs_diff_min=mean_diff,
        tolerance_min=tolerance_min,
        passed=ok,
        note="Discrepancy detected: " + "; ".join(note_parts) if not ok else note_parts[0],
    )


def write_parquet_atomic(df: pd.DataFrame, dest: Path) -> str:
    """Write a DataFrame to Parquet via staging file, validate readability, replace atomically, return SHA-256."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.name}.staging.tmp"
    try:
        table = pa.Table.from_pandas(df, preserve_index=False)
        pq.write_table(table, tmp, compression="zstd", compression_level=5)
        # Validate readable row count and explicitly close file handle before Windows atomic replace.
        with pq.ParquetFile(tmp) as pf:
            num_rows = pf.metadata.num_rows
        if num_rows != len(df):
            raise ContractViolationError(
                f"Staged Parquet row count mismatch for {dest.name}: "
                f"{num_rows} != {len(df)}"
            )
        tmp.replace(dest)
    except BaseException:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise
    return sha256_file(dest)
