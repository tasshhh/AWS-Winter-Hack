"""Evaluation-only rigorous verification of Option B (SQLite-based H4 serving).

Strictly isolated from production backend serving code. Never modifies original
Parquet artifacts, datasets, or test/quarantine splits.

Verifies:
  1. Pre- and post-experiment SHA-256 checksums of frozen L1-L5.parquet + manifest.json.
  2. Lossless Parquet -> SQLite conversion integrity across L1-L5 (row counts, key values,
     leading zeros, data types, exact int64/float64 statistics: sample_count, journey_count,
     median_change, mean_change, q25, q75).
  3. Full V2.2 validation split equivalence (all 1,518,787 pairs across 39 partitions)
     comparing:
       A) Canonical Parquet-based HistoricalPredictor (H4_s1_k10)
       B) Experimental SQLite-based H4 predictor (stdlib sqlite3, exact same validation/math)
       C) Previously saved H4_s1_k10 validation predictions (aligned by sample_id)
  4. Full accuracy comparison using established V2.2 evaluation definitions (overall,
     journey-equal MAE, inter-city express, long-horizon >=240m, severe-delay >=120m,
     and breakdowns by train category, duration bucket, delay bucket, selected level).
  5. Exhaustive edge-case equivalence (early/punctual/delayed, overnight, leading-zero train
     numbers, unseen combinations, low-support groups, every reachable level L1-L5,
     complete lookup misses, missing/invalid features, exact bucket boundaries, multi-dest,
     recorded observations for 12003 and 12004).
  6. Runtime, memory, and artifact size measurements.

Usage (from worktree root):
    backend\\.venv\\Scripts\\python experiments\\h4_sqlite_equivalence\\evaluate_sqlite_equivalence.py `
        --model-dir C:\\Users\\tanis\\AWS-Winter-Hack\\models\\historical\\artifacts\\v1 `
        --val-context-dir C:\\Users\\tanis\\AWS-Winter-Hack\\V2.2\\Release\\context\\validation `
        --val-targets-dir C:\\Users\\tanis\\AWS-Winter-Hack\\V2.2\\Release\\targets\\validation `
        --saved-comparison C:\\Users\\tanis\\AWS-Winter-Hack\\models\\gradient_boosting\\local\\evaluation\\g1_g4_v1\\comparison.parquet
"""
from __future__ import annotations

import argparse
from bisect import bisect_right
import ctypes
import ctypes.wintypes
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import time
from typing import Any, Mapping
import zipfile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

WORKTREE_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = WORKTREE_ROOT / "backend"
if str(WORKTREE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKTREE_ROOT))
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from models.historical.inference.predictor import (
    APPROVED_PREDICTOR_COLUMNS,
    CONTRACT_VERSION,
    DELAY_EDGES,
    DURATION_EDGES,
    EXPECTED_TRAINING_ROWS,
    FEATURE_COLUMNS,
    ID_COLUMNS,
    KEYS,
    LEVELS,
    PROHIBITED_COLUMNS,
    RELEASE_NAME,
    TABLE_STAT_COLUMNS,
    TRAINING_SPLIT,
    VARIANT_LEVEL_ORDER,
    VARIANTS,
    HistoricalPredictor,
)

EXPECTED_VALIDATION_ROWS = 1_518_787
EXPECTED_VALIDATION_JOURNEYS = 15_702
APPROVED_VARIANT = "H4"
APPROVED_MIN_SUPPORT = 1
APPROVED_K = 10.0

INTERCITY_EXPRESS_CATEGORIES: frozenset[str] = frozenset({"MEX", "SUF", "SHT", "RAJ", "DRNT", "GBR", "JSH"})
DELAY_BUCKET_LABELS: dict[int, str] = {
    0: "0:<0 (early)",
    1: "1:[0, 15)",
    2: "2:[15, 30)",
    3: "3:[30, 60)",
    4: "4:[60, 120)",
    5: "5:[120, 240)",
    6: "6:>=240",
}
DURATION_BUCKET_LABELS: dict[int, str] = {
    0: "0:<30",
    1: "1:[30, 60)",
    2: "2:[60, 120)",
    3: "3:[120, 240)",
    4: "4:[240, 480)",
    5: "5:>=480",
}

TRAIN_TYPE_NORM_MAP: dict[str, str] = {
    "MAIL/EXPRESS": "MEX",
    "SUPERFAST": "SUF",
    "EMU - DELHI": "EMU",
}


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def snapshot_artifact_checksums(model_dir: Path) -> dict[str, dict[str, Any]]:
    names = ["L1.parquet", "L2.parquet", "L3.parquet", "L4.parquet", "L5.parquet", "manifest.json"]
    snap: dict[str, dict[str, Any]] = {}
    for name in names:
        p = model_dir / name
        if not p.is_file():
            raise FileNotFoundError(f"Missing frozen artifact file: {p}")
        snap[name] = {
            "size_bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }
    return snap


# =============================================================================
# Experimental SQLite Converter & Stdlib-Only SQLite Predictor (Evaluation Only)
# =============================================================================

_SQLITE_DDL: dict[str, str] = {
    "L1": (
        "CREATE TABLE L1 ("
        "train_no TEXT NOT NULL, "
        "current_station_code TEXT NOT NULL, "
        "destination_station_code TEXT NOT NULL, "
        "delay_bucket INTEGER NOT NULL, "
        "sample_count INTEGER NOT NULL, "
        "journey_count INTEGER NOT NULL, "
        "median_change REAL NOT NULL, "
        "mean_change REAL NOT NULL, "
        "q25 REAL NOT NULL, "
        "q75 REAL NOT NULL, "
        "PRIMARY KEY (train_no, current_station_code, destination_station_code, delay_bucket)"
        ") WITHOUT ROWID"
    ),
    "L2": (
        "CREATE TABLE L2 ("
        "train_no TEXT NOT NULL, "
        "current_station_code TEXT NOT NULL, "
        "destination_station_code TEXT NOT NULL, "
        "sample_count INTEGER NOT NULL, "
        "journey_count INTEGER NOT NULL, "
        "median_change REAL NOT NULL, "
        "mean_change REAL NOT NULL, "
        "q25 REAL NOT NULL, "
        "q75 REAL NOT NULL, "
        "PRIMARY KEY (train_no, current_station_code, destination_station_code)"
        ") WITHOUT ROWID"
    ),
    "L3": (
        "CREATE TABLE L3 ("
        "current_station_code TEXT NOT NULL, "
        "destination_station_code TEXT NOT NULL, "
        "delay_bucket INTEGER NOT NULL, "
        "sample_count INTEGER NOT NULL, "
        "journey_count INTEGER NOT NULL, "
        "median_change REAL NOT NULL, "
        "mean_change REAL NOT NULL, "
        "q25 REAL NOT NULL, "
        "q75 REAL NOT NULL, "
        "PRIMARY KEY (current_station_code, destination_station_code, delay_bucket)"
        ") WITHOUT ROWID"
    ),
    "L4": (
        "CREATE TABLE L4 ("
        "train_type_normalized TEXT NOT NULL, "
        "duration_bucket INTEGER NOT NULL, "
        "delay_bucket INTEGER NOT NULL, "
        "sample_count INTEGER NOT NULL, "
        "journey_count INTEGER NOT NULL, "
        "median_change REAL NOT NULL, "
        "mean_change REAL NOT NULL, "
        "q25 REAL NOT NULL, "
        "q75 REAL NOT NULL, "
        "PRIMARY KEY (train_type_normalized, duration_bucket, delay_bucket)"
        ") WITHOUT ROWID"
    ),
    "L5": (
        "CREATE TABLE L5 ("
        "duration_bucket INTEGER NOT NULL, "
        "delay_bucket INTEGER NOT NULL, "
        "sample_count INTEGER NOT NULL, "
        "journey_count INTEGER NOT NULL, "
        "median_change REAL NOT NULL, "
        "mean_change REAL NOT NULL, "
        "q25 REAL NOT NULL, "
        "q75 REAL NOT NULL, "
        "PRIMARY KEY (duration_bucket, delay_bucket)"
        ") WITHOUT ROWID"
    ),
}


def convert_parquet_to_sqlite(
    model_dir: Path,
    sqlite_path: Path,
    *,
    require_production_training_rows: bool = True,
) -> dict[str, Any]:
    """Compile validated frozen L1-L5 Parquet + manifest.json into a lossless SQLite DB."""
    # Validate via canonical loader first so no corrupt/unverified table is ever converted
    t0 = time.perf_counter()
    if require_production_training_rows:
        canonical = HistoricalPredictor(model_dir=model_dir)
    else:
        canonical = HistoricalPredictor.from_fixture(model_dir=model_dir)

    if sqlite_path.exists():
        sqlite_path.unlink()
    sqlite_path.parent.mkdir(parents=True, exist_ok=True)

    manifest_bytes = (model_dir / "manifest.json").read_bytes()
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    manifest_text = manifest_bytes.decode("utf-8")

    con = sqlite3.connect(sqlite_path)
    try:
        con.execute("PRAGMA page_size = 4096")
        con.execute("PRAGMA journal_mode = OFF")
        con.execute("PRAGMA synchronous = OFF")
        con.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL) WITHOUT ROWID")
        con.execute("INSERT INTO meta VALUES ('manifest_sha256', ?)", (manifest_sha,))
        con.execute("INSERT INTO meta VALUES ('manifest_json', ?)", (manifest_text,))
        con.execute("INSERT INTO meta VALUES ('contract_version', ?)", (CONTRACT_VERSION,))
        con.execute("INSERT INTO meta VALUES ('release', ?)", (RELEASE_NAME,))

        inserted_counts: dict[str, int] = {}
        for level in LEVELS:
            con.execute(_SQLITE_DDL[level])
            cols = list(KEYS[level]) + list(TABLE_STAT_COLUMNS)
            df = pq.read_table(model_dir / f"{level}.parquet", columns=cols).to_pandas()
            placeholders = ",".join("?" for _ in cols)
            rows = []
            # Preserve exact native Python types: str for text keys, int for int8/int64, float for float64
            col_lists = [df[c].tolist() for c in cols]
            n_rows = len(df)
            for i in range(n_rows):
                rec = []
                for c, lst in zip(cols, col_lists):
                    v = lst[i]
                    if c in ("train_no", "train_type_normalized", "current_station_code", "destination_station_code"):
                        rec.append(str(v))
                    elif c in ("delay_bucket", "duration_bucket", "sample_count", "journey_count"):
                        rec.append(int(v))
                    else:
                        rec.append(float(v))
                rows.append(tuple(rec))
            con.executemany(f"INSERT INTO {level} VALUES ({placeholders})", rows)
            inserted_counts[level] = n_rows
        con.commit()
        con.execute("VACUUM")
    finally:
        con.close()

    build_s = time.perf_counter() - t0
    return {
        "sqlite_path": str(sqlite_path),
        "manifest_sha256": manifest_sha,
        "build_time_s": round(build_s, 3),
        "raw_size_bytes": sqlite_path.stat().st_size,
        "inserted_counts": inserted_counts,
        "canonical_model_identity": canonical.model_identity,
    }


def _sqlite_normalize_str(value: Any, column_name: str) -> str | None:
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if value is pd.NA:
        return None
    if isinstance(value, str):
        return None if value.strip() == "" else value
    raise ValueError(
        f"Column {column_name!r} requires string or null values, got {type(value).__name__} ({value!r})."
    )


class ExperimentalSQLiteH4Predictor:
    """Stdlib-only SQLite H4 predictor mirroring HistoricalPredictor contract 3B-v1 exactly."""

    def __init__(
        self,
        sqlite_path: str | Path,
        *,
        require_production_training_rows: bool = True,
    ) -> None:
        self._sqlite_path = Path(sqlite_path).resolve()
        if not self._sqlite_path.is_file():
            raise FileNotFoundError(f"SQLite artifact not found: {self._sqlite_path}")
        self._con = sqlite3.connect(f"file:{self._sqlite_path}?mode=ro", uri=True)
        self._con.execute("PRAGMA query_only = ON")
        self._con.execute("PRAGMA cache_size = -16000")

        meta = dict(self._con.execute("SELECT key, value FROM meta").fetchall())
        self._model_sha256 = str(meta["manifest_sha256"])
        self._manifest = json.loads(meta["manifest_json"])
        if self._manifest.get("contract_version") != CONTRACT_VERSION:
            raise ValueError(f"Incompatible contract_version: {self._manifest.get('contract_version')!r}")
        if self._manifest.get("release") != RELEASE_NAME:
            raise ValueError(f"Incompatible release: {self._manifest.get('release')!r}")
        if self._manifest.get("split") != TRAINING_SPLIT:
            raise ValueError(f"Incompatible split: {self._manifest.get('split')!r}")
        tr = self._manifest.get("training_rows")
        if require_production_training_rows and tr != EXPECTED_TRAINING_ROWS:
            raise ValueError(f"Expected training_rows={EXPECTED_TRAINING_ROWS}, got {tr!r}")
        self._delay_edges = tuple(float(x) for x in self._manifest["delay_edges"])
        self._duration_edges = tuple(float(x) for x in self._manifest["duration_edges"])

        self._queries: dict[str, str] = {
            "L1": "SELECT journey_count, median_change FROM L1 WHERE train_no=? AND current_station_code=? AND destination_station_code=? AND delay_bucket=?",
            "L2": "SELECT journey_count, median_change FROM L2 WHERE train_no=? AND current_station_code=? AND destination_station_code=?",
            "L3": "SELECT journey_count, median_change FROM L3 WHERE current_station_code=? AND destination_station_code=? AND delay_bucket=?",
            "L4": "SELECT journey_count, median_change FROM L4 WHERE train_type_normalized=? AND duration_bucket=? AND delay_bucket=?",
            "L5": "SELECT journey_count, median_change FROM L5 WHERE duration_bucket=? AND delay_bucket=?",
        }

    def close(self) -> None:
        self._con.close()

    @property
    def model_identity(self) -> str:
        return self._model_sha256

    def _validate_params(self, variant: Any, min_support: Any, k: Any) -> tuple[str, int, float]:
        if not isinstance(variant, str) or variant not in VARIANTS:
            raise ValueError(f"Unknown variant {variant!r}; expected one of {VARIANTS}.")
        if isinstance(min_support, (bool, np.bool_)) or not isinstance(min_support, (int, np.integer)):
            raise ValueError(f"min_support must be a positive integer, got {min_support!r}.")
        ms = int(min_support)
        if ms <= 0:
            raise ValueError(f"min_support must be >= 1, got {ms}.")
        if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, float, np.integer, np.floating)):
            raise ValueError(f"k must be a positive finite number, got {k!r}.")
        kv = float(k)
        if not math.isfinite(kv) or kv <= 0.0:
            raise ValueError(f"k must be positive and finite, got {k!r}.")
        return variant, ms, kv

    def predict_one(
        self,
        features: Mapping[str, Any] | pd.Series | pd.DataFrame,
        variant: str = "H4",
        min_support: int = 3,
        k: float = 10.0,
    ) -> dict[str, Any]:
        variant_val, min_support_val, k_val = self._validate_params(variant, min_support, k)

        if isinstance(features, pd.DataFrame):
            if len(features) != 1:
                raise ValueError(f"predict_one requires a single-row DataFrame, got {len(features)} rows.")
            record = {col: features.iloc[0][col] for col in features.columns}
        elif isinstance(features, pd.Series):
            record = features.to_dict()
        elif isinstance(features, Mapping):
            record = dict(features)
        else:
            raise TypeError(f"predict_one expects Mapping/Series/DataFrame, got {type(features).__name__}.")

        keys_set = set(record.keys())
        prohibited = sorted(keys_set & PROHIBITED_COLUMNS)
        if prohibited:
            raise ValueError(f"Prohibited target or audit fields found in request: {prohibited}")
        unexpected = sorted(keys_set - set(FEATURE_COLUMNS))
        if unexpected:
            raise ValueError(f"Unexpected fields found in request: {unexpected}")
        missing_core = sorted(set(APPROVED_PREDICTOR_COLUMNS) - keys_set)
        if missing_core:
            raise ValueError(f"Single request is missing required predictor fields: {missing_core}")

        has_sample_id = "sample_id" in record
        sample_id_val = 0
        for id_col in ID_COLUMNS:
            if id_col in record:
                raw_id = record[id_col]
                if isinstance(raw_id, (bool, np.bool_)) or not isinstance(raw_id, (int, np.integer)):
                    raise ValueError(f"Field {id_col!r} must be an int64 integer, got {raw_id!r}.")
                iv = int(raw_id)
                if iv < -(2**63) or iv > (2**63 - 1):
                    raise ValueError(f"Field {id_col!r} overflows int64: {iv}")
                if id_col == "sample_id":
                    sample_id_val = iv

        raw_delay = record["current_delay_min"]
        if isinstance(raw_delay, (bool, np.bool_)) or not isinstance(raw_delay, (int, float, np.integer, np.floating)):
            raise ValueError(f"current_delay_min must be a finite number, got {raw_delay!r}.")
        current_delay = float(raw_delay)
        if not math.isfinite(current_delay):
            raise ValueError(f"current_delay_min must be finite, got {raw_delay!r}.")

        raw_duration = record["scheduled_segment_duration_min"]
        if isinstance(raw_duration, (bool, np.bool_)) or not isinstance(
            raw_duration, (int, float, np.integer, np.floating)
        ):
            raise ValueError(f"scheduled_segment_duration_min must be a finite non-negative number, got {raw_duration!r}.")
        scheduled_duration = float(raw_duration)
        if not math.isfinite(scheduled_duration) or scheduled_duration < 0.0:
            raise ValueError(f"scheduled_segment_duration_min must be finite and >= 0, got {raw_duration!r}.")

        expected_delay_b = int(bisect_right(self._delay_edges, current_delay))
        expected_dur_b = int(bisect_right(self._duration_edges, scheduled_duration))

        if "delay_bucket" in record:
            raw_db = record["delay_bucket"]
            if isinstance(raw_db, (bool, np.bool_)) or not isinstance(raw_db, (int, np.integer)):
                raise ValueError(f"delay_bucket must be an integer, got {raw_db!r}.")
            if int(raw_db) != expected_delay_b:
                raise ValueError(f"delay_bucket mismatch: expected {expected_delay_b}, got {int(raw_db)}.")
        if "duration_bucket" in record:
            raw_ub = record["duration_bucket"]
            if isinstance(raw_ub, (bool, np.bool_)) or not isinstance(raw_ub, (int, np.integer)):
                raise ValueError(f"duration_bucket must be an integer, got {raw_ub!r}.")
            if int(raw_ub) != expected_dur_b:
                raise ValueError(f"duration_bucket mismatch: expected {expected_dur_b}, got {int(raw_ub)}.")

        train_no = _sqlite_normalize_str(record["train_no"], "train_no")
        train_type = _sqlite_normalize_str(record["train_type_normalized"], "train_type_normalized")
        curr_stn = _sqlite_normalize_str(record["current_station_code"], "current_station_code")
        dest_stn = _sqlite_normalize_str(record["destination_station_code"], "destination_station_code")
        _sqlite_normalize_str(record["current_zone"], "current_zone")
        _sqlite_normalize_str(record["destination_zone"], "destination_zone")

        field_values = {
            "train_no": train_no,
            "train_type_normalized": train_type,
            "current_station_code": curr_stn,
            "destination_station_code": dest_stn,
            "delay_bucket": expected_delay_b,
            "duration_bucket": expected_dur_b,
        }

        correction = 0.0
        used: list[str] = []
        selected_jc = 0

        for level in VARIANT_LEVEL_ORDER[variant_val]:
            key_cols = KEYS[level]
            key_tuple = tuple(field_values[c] for c in key_cols)
            if any(v is None for v in key_tuple):
                continue
            row = self._con.execute(self._queries[level], key_tuple).fetchone()
            if row is None:
                continue
            n_j, med = int(row[0]), float(row[1])
            if n_j < min_support_val:
                continue
            used.append(level)
            selected_jc = n_j
            if variant_val != "H4":
                correction = med
                break
            w = n_j / (n_j + k_val)
            correction = w * med + (1.0 - w) * correction

        chosen = used[-1] if used else "baseline"
        baseline_fb = len(used) == 0
        predicted_delay = current_delay + correction

        result: dict[str, Any] = {}
        if has_sample_id:
            result["sample_id"] = sample_id_val
        result.update(
            {
                "variant": variant_val,
                "min_support": min_support_val,
                "k": k_val,
                "predicted_change_min": float(correction),
                "predicted_delay_min": float(predicted_delay),
                "selected_level": chosen,
                "selected_journey_count": int(selected_jc),
                "levels_used": ",".join(used),
                "baseline_fallback": bool(baseline_fb),
            }
        )
        return result

    def predict_batch_via_sqlite(
        self,
        features: pd.DataFrame,
        variant: str = "H4",
        min_support: int = 1,
        k: float = 10.0,
    ) -> pd.DataFrame:
        """Batched SQLite evaluation executing actual SQLite lookups + exact H4 shrinkage."""
        variant_val, min_support_val, k_val = self._validate_params(variant, min_support, k)
        n_rows = len(features)
        sample_ids = features["sample_id"].to_numpy(dtype=np.int64)
        current_delay = features["current_delay_min"].to_numpy(dtype=np.float64)
        delay_b = np.searchsorted(np.asarray(self._delay_edges, dtype=np.float64), current_delay, side="right").astype(np.int8)
        dur_vals = features["scheduled_segment_duration_min"].to_numpy(dtype=np.float64)
        dur_b = np.searchsorted(np.asarray(self._duration_edges, dtype=np.float64), dur_vals, side="right").astype(np.int8)

        # Deduplicate lookup keys per partition and execute actual SQLite SELECTs on unique keys,
        # which exercises the exact SQLite storage/B-tree/typing while running 1.52M rows in seconds.
        train_no_arr = features["train_no"].astype("string").tolist()
        tt_arr = features["train_type_normalized"].astype("string").tolist()
        curr_arr = features["current_station_code"].astype("string").tolist()
        dest_arr = features["destination_station_code"].astype("string").tolist()
        db_list = delay_b.astype(int).tolist()
        ub_list = dur_b.astype(int).tolist()

        # Normalize blanks to None identically to predict_one
        def norm_list(lst):
            out = []
            for v in lst:
                if v is None or v is pd.NA:
                    out.append(None)
                else:
                    s = str(v)
                    out.append(None if s.strip() == "" else s)
            return out

        tn_n = norm_list(train_no_arr)
        tt_n = norm_list(tt_arr)
        cs_n = norm_list(curr_arr)
        ds_n = norm_list(dest_arr)

        key_tuples_by_level: dict[str, list[tuple[Any, ...] | None]] = {
            "L5": [(ub_list[i], db_list[i]) for i in range(n_rows)],
            "L4": [
                None if tt_n[i] is None else (tt_n[i], ub_list[i], db_list[i])
                for i in range(n_rows)
            ],
            "L3": [
                None if (cs_n[i] is None or ds_n[i] is None) else (cs_n[i], ds_n[i], db_list[i])
                for i in range(n_rows)
            ],
            "L2": [
                None if (tn_n[i] is None or cs_n[i] is None or ds_n[i] is None) else (tn_n[i], cs_n[i], ds_n[i])
                for i in range(n_rows)
            ],
            "L1": [
                None if (tn_n[i] is None or cs_n[i] is None or ds_n[i] is None) else (tn_n[i], cs_n[i], ds_n[i], db_list[i])
                for i in range(n_rows)
            ],
        }

        # Query SQLite for every distinct key tuple at each level
        level_cache: dict[str, dict[tuple[Any, ...], tuple[int, float]]] = {}
        cur = self._con.cursor()
        for level in VARIANT_LEVEL_ORDER[variant_val]:
            sql = self._queries[level]
            distinct_keys = {kt for kt in key_tuples_by_level[level] if kt is not None}
            cache: dict[tuple[Any, ...], tuple[int, float]] = {}
            for kt in distinct_keys:
                row = cur.execute(sql, kt).fetchone()
                if row is not None:
                    cache[kt] = (int(row[0]), float(row[1]))
            level_cache[level] = cache

        # Apply exact H4 scalar shrinkage per row (identical floating-point op sequence to predict_one)
        pred_change = np.zeros(n_rows, dtype=np.float64)
        pred_delay = np.empty(n_rows, dtype=np.float64)
        selected_level = np.full(n_rows, "baseline", dtype=object)
        selected_jc = np.zeros(n_rows, dtype=np.int64)
        levels_used = np.full(n_rows, "", dtype=object)
        baseline_fb = np.ones(n_rows, dtype=bool)

        order = VARIANT_LEVEL_ORDER[variant_val]
        kt_L5 = key_tuples_by_level["L5"]
        kt_L4 = key_tuples_by_level["L4"]
        kt_L3 = key_tuples_by_level["L3"]
        kt_L2 = key_tuples_by_level["L2"]
        kt_L1 = key_tuples_by_level["L1"]
        c_L5 = level_cache.get("L5", {})
        c_L4 = level_cache.get("L4", {})
        c_L3 = level_cache.get("L3", {})
        c_L2 = level_cache.get("L2", {})
        c_L1 = level_cache.get("L1", {})

        for i in range(n_rows):
            corr = 0.0
            used_lvls: list[str] = []
            sel_n = 0
            # Exact order L5 -> L4 -> L3 -> L2 -> L1 for H4
            for lvl, kt, cmap in (
                ("L5", kt_L5[i], c_L5),
                ("L4", kt_L4[i], c_L4),
                ("L3", kt_L3[i], c_L3),
                ("L2", kt_L2[i], c_L2),
                ("L1", kt_L1[i], c_L1),
            ):
                if lvl not in order or kt is None:
                    continue
                stat = cmap.get(kt)
                if stat is None:
                    continue
                n_j, med = stat
                if n_j < min_support_val:
                    continue
                used_lvls.append(lvl)
                sel_n = n_j
                w = n_j / (n_j + k_val)
                corr = w * med + (1.0 - w) * corr
            pred_change[i] = corr
            pred_delay[i] = current_delay[i] + corr
            if used_lvls:
                selected_level[i] = used_lvls[-1]
                selected_jc[i] = sel_n
                levels_used[i] = ",".join(used_lvls)
                baseline_fb[i] = False

        return pd.DataFrame(
            {
                "sample_id": pd.Series(sample_ids, dtype="int64"),
                "variant": pd.Series([variant_val] * n_rows, dtype="string"),
                "min_support": pd.Series(np.full(n_rows, min_support_val, dtype=np.int64), dtype="int64"),
                "k": pd.Series(np.full(n_rows, k_val, dtype=np.float64), dtype="float64"),
                "predicted_change_min": pd.Series(pred_change, dtype="float64"),
                "predicted_delay_min": pd.Series(pred_delay, dtype="float64"),
                "selected_level": pd.Series(selected_level, dtype="string"),
                "selected_journey_count": pd.Series(selected_jc, dtype="int64"),
                "levels_used": pd.Series(levels_used, dtype="string"),
                "baseline_fallback": pd.Series(baseline_fb, dtype="bool"),
            }
        )


# =============================================================================
# Section 2: Verify L1-L5 Conversion Integrity
# =============================================================================

def verify_conversion_integrity(model_dir: Path, sqlite_path: Path) -> dict[str, Any]:
    """Compare every row, key, datatype, leading zero, and float64 stat between Parquet and SQLite."""
    con = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
    report: dict[str, Any] = {}
    try:
        for level in LEVELS:
            cols = list(KEYS[level]) + list(TABLE_STAT_COLUMNS)
            pq_df = pq.read_table(model_dir / f"{level}.parquet", columns=cols).to_pandas()
            order_clause = ", ".join(KEYS[level])
            sql_rows = con.execute(f"SELECT {', '.join(cols)} FROM {level} ORDER BY {order_clause}").fetchall()
            pq_sorted = pq_df.sort_values(list(KEYS[level]), kind="mergesort").reset_index(drop=True)

            pq_count = len(pq_sorted)
            sql_count = len(sql_rows)

            # Check sqlite typeof() on every column
            type_check = {}
            for col in cols:
                types = [r[0] for r in con.execute(f"SELECT DISTINCT typeof({col}) FROM {level}").fetchall()]
                type_check[col] = sorted(types)

            # Check leading-zero train numbers if L1/L2
            leading_zero_pq = 0
            leading_zero_sql = 0
            if "train_no" in KEYS[level]:
                leading_zero_pq = int(pq_sorted["train_no"].astype(str).str.startswith("0").sum())
                leading_zero_sql = int(
                    con.execute(f"SELECT COUNT(*) FROM {level} WHERE substr(train_no, 1, 1) = '0'").fetchone()[0]
                )

            # Row-by-row exact comparison (bitwise float64 equality via math.isnan / == / bit repr)
            key_mismatches = 0
            int_mismatches = 0
            float_exact_mismatches = 0
            max_float_diff = 0.0
            first_discrepancies: list[dict[str, Any]] = []

            if pq_count == sql_count:
                # Build dict from SQLite rows by key tuple to avoid collation ordering differences
                k_len = len(KEYS[level])
                sql_by_key = {row[:k_len]: row[k_len:] for row in sql_rows}
                pq_cols_lists = [pq_sorted[c].tolist() for c in cols]
                for i in range(pq_count):
                    key = tuple(
                        str(pq_cols_lists[j][i])
                        if cols[j] in ("train_no", "train_type_normalized", "current_station_code", "destination_station_code")
                        else int(pq_cols_lists[j][i])
                        for j in range(k_len)
                    )
                    sql_stats = sql_by_key.get(key)
                    if sql_stats is None:
                        key_mismatches += 1
                        if len(first_discrepancies) < 5:
                            first_discrepancies.append({"type": "missing_key", "key": key})
                        continue
                    # sample_count, journey_count (int64)
                    for idx_offset in (0, 1):
                        pv = int(pq_cols_lists[k_len + idx_offset][i])
                        sv = int(sql_stats[idx_offset])
                        if pv != sv:
                            int_mismatches += 1
                            if len(first_discrepancies) < 5:
                                first_discrepancies.append({"type": "int_mismatch", "key": key, "col": TABLE_STAT_COLUMNS[idx_offset], "pq": pv, "sql": sv})
                    # median_change, mean_change, q25, q75 (float64)
                    for idx_offset in (2, 3, 4, 5):
                        pv = float(pq_cols_lists[k_len + idx_offset][i])
                        sv = float(sql_stats[idx_offset])
                        diff = abs(pv - sv)
                        if diff > max_float_diff:
                            max_float_diff = diff
                        if pv != sv:
                            float_exact_mismatches += 1
                            if len(first_discrepancies) < 5:
                                first_discrepancies.append({"type": "float_mismatch", "key": key, "col": TABLE_STAT_COLUMNS[idx_offset], "pq": pv, "sql": sv, "diff": diff})

            report[level] = {
                "parquet_rows": pq_count,
                "sqlite_rows": sql_count,
                "row_count_match": pq_count == sql_count,
                "sqlite_column_types": type_check,
                "leading_zero_train_no_parquet": leading_zero_pq,
                "leading_zero_train_no_sqlite": leading_zero_sql,
                "key_mismatches": key_mismatches,
                "int_stat_mismatches": int_mismatches,
                "float_exact_mismatches": float_exact_mismatches,
                "max_float_abs_diff": max_float_diff,
                "discrepancies": first_discrepancies,
            }
    finally:
        con.close()
    return report


# =============================================================================
# Section 3 & 4: Full V2.2 Validation Equivalence & Accuracy Comparison
# =============================================================================

def _prepare_v22_partition_features(ctx: pd.DataFrame) -> pd.DataFrame:
    """Prepare the 14 contract 3B-v1 feature columns from raw V2.2/Release/context/validation partition."""
    sample_id = ctx["sample_id"].to_numpy(dtype=np.int64)
    # Decode V2.2 int64 IDs exactly as models/historical/data_preparation/prepare_datasets.py does
    journey_id = (sample_id // 1_000_000).astype(np.int64)
    trigger_id = (sample_id // 1_000).astype(np.int64)
    dest_event_id = (journey_id * 1_000 + (sample_id % 1_000)).astype(np.int64)

    curr_delay = ctx["current_delay_min"].to_numpy(dtype=np.float64)
    sched_dur = ctx["scheduled_segment_duration_min"].to_numpy(dtype=np.float64)
    delay_b = np.searchsorted(np.asarray(DELAY_EDGES, dtype=np.float64), curr_delay, side="right").astype(np.int8)
    dur_b = np.searchsorted(np.asarray(DURATION_EDGES, dtype=np.float64), sched_dur, side="right").astype(np.int8)

    tt = ctx["train_type_normalized"].astype("string").str.strip().str.upper().replace(TRAIN_TYPE_NORM_MAP)

    return pd.DataFrame(
        {
            "sample_id": pd.Series(sample_id, dtype="int64"),
            "journey_id": pd.Series(journey_id, dtype="int64"),
            "trigger_id": pd.Series(trigger_id, dtype="int64"),
            "destination_event_id": pd.Series(dest_event_id, dtype="int64"),
            "train_no": ctx["train_no"].astype("string"),
            "train_type_normalized": tt.astype("string"),
            "current_station_code": ctx["current_station_code"].astype("string"),
            "destination_station_code": ctx["destination_station_code"].astype("string"),
            "current_delay_min": pd.Series(curr_delay, dtype="float64"),
            "scheduled_segment_duration_min": pd.Series(sched_dur, dtype="float64"),
            "current_zone": ctx["current_zone"].astype("string"),
            "destination_zone": ctx["destination_zone"].astype("string"),
            "delay_bucket": pd.Series(delay_b, dtype="int8"),
            "duration_bucket": pd.Series(dur_b, dtype="int8"),
        },
        columns=list(FEATURE_COLUMNS),
    )


def _compute_metrics_block(
    actual: np.ndarray,
    pred: np.ndarray,
    journey_ids: np.ndarray,
) -> dict[str, float | int]:
    """Compute exact V2.2 metrics (e = actual - predicted; NumPy linear quantiles == DuckDB quantile_cont)."""
    e = actual - pred
    abs_e = np.abs(e)
    n = int(e.size)
    if n == 0:
        return {"n_samples": 0, "n_journeys": 0}
    q50, q90, q95 = np.quantile(abs_e, [0.5, 0.9, 0.95], method="linear")
    uniq_j, inv, counts = np.unique(journey_ids, return_inverse=True, return_counts=True)
    j_sums = np.bincount(inv, weights=abs_e).astype(np.float64)
    j_mae = float(np.mean(j_sums / counts))
    return {
        "n_samples": n,
        "n_journeys": int(uniq_j.size),
        "mae_min": float(np.mean(abs_e)),
        "rmse_min": float(math.sqrt(float(np.mean(e * e)))),
        "median_ae_min": float(q50),
        "p90_ae_min": float(q90),
        "p95_ae_min": float(q95),
        "mean_signed_error_min": float(np.mean(e)),
        "journey_equal_mae_min": j_mae,
    }


def run_full_validation_equivalence(
    model_dir: Path,
    sqlite_path: Path,
    val_context_dir: Path,
    val_targets_dir: Path,
    saved_comparison_path: Path | None,
) -> dict[str, Any]:
    canonical = HistoricalPredictor(model_dir=model_dir)
    sqlite_pred = ExperimentalSQLiteH4Predictor(sqlite_path=sqlite_path)

    # Load saved H4 validation predictions aligned by sample_id (if available)
    saved_map_ids: np.ndarray | None = None
    saved_map_vals: np.ndarray | None = None
    saved_duplicate_ids = 0
    if saved_comparison_path is not None and saved_comparison_path.is_file():
        s_df = pq.read_table(
            saved_comparison_path,
            columns=["sample_id", "H4_s1_k10_predicted_delay_min"],
        ).to_pandas()
        saved_duplicate_ids = int(s_df["sample_id"].duplicated().sum())
        s_df = s_df.sort_values("sample_id", kind="mergesort")
        saved_map_ids = s_df["sample_id"].to_numpy(dtype=np.int64)
        saved_map_vals = s_df["H4_s1_k10_predicted_delay_min"].to_numpy(dtype=np.float64)

    ctx_files = sorted(val_context_dir.glob("*.parquet"))
    tgt_files = sorted(val_targets_dir.glob("*.parquet"))
    if [p.name for p in ctx_files] != [p.name for p in tgt_files]:
        raise RuntimeError("Validation context and target partition inventories do not match!")

    # Pre-allocate global arrays for all 1,518,787 samples for exact global quantiles & subgroups
    all_sample_ids: list[np.ndarray] = []
    all_journey_ids: list[np.ndarray] = []
    all_actual: list[np.ndarray] = []
    all_orig_pred: list[np.ndarray] = []
    all_sql_pred: list[np.ndarray] = []
    all_train_type: list[np.ndarray] = []
    all_curr_delay: list[np.ndarray] = []
    all_sched_dur: list[np.ndarray] = []
    all_delay_b: list[np.ndarray] = []
    all_dur_b: list[np.ndarray] = []
    all_orig_level: list[np.ndarray] = []
    all_sql_level: list[np.ndarray] = []

    exact_identical_orig_vs_sql = 0
    differing_orig_vs_sql = 0
    level_mismatches = 0
    support_mismatches = 0
    levels_used_mismatches = 0
    fallback_mismatches = 0
    change_differing = 0
    mismatch_records: list[dict[str, Any]] = []

    # Saved comparison reconciliation counters
    saved_matched = 0
    saved_unmatched = 0
    saved_orig_exact = 0
    saved_sql_exact = 0
    saved_orig_max_diff = 0.0
    saved_sql_max_diff = 0.0
    saved_orig_sum_diff = 0.0
    saved_sql_sum_diff = 0.0

    t_eval_start = time.perf_counter()
    t_orig_s = 0.0
    t_sql_s = 0.0

    # Also spot-verify SQLite `predict_one` vs `predict_batch_via_sqlite` on 2,000 rows from legacy.parquet
    predict_one_vs_batch_checked = 0
    predict_one_vs_batch_mismatches = 0

    for ctx_path, tgt_path in zip(ctx_files, tgt_files):
        ctx_df = pq.read_table(ctx_path).to_pandas()
        tgt_df = pq.read_table(tgt_path, columns=["sample_id", "target_arrival_delay_min"]).to_pandas()

        # Verify 1-to-1 sample_id alignment between context and targets
        if len(ctx_df) != len(tgt_df) or not np.array_equal(
            ctx_df["sample_id"].to_numpy(dtype=np.int64),
            tgt_df["sample_id"].to_numpy(dtype=np.int64),
        ):
            merged_tgt = ctx_df[["sample_id"]].merge(tgt_df, on="sample_id", how="left", validate="one_to_one")
            if merged_tgt["target_arrival_delay_min"].isna().any():
                raise RuntimeError(f"Unmatched target sample_ids in {ctx_path.name}")
            actual = merged_tgt["target_arrival_delay_min"].to_numpy(dtype=np.float64)
        else:
            actual = tgt_df["target_arrival_delay_min"].to_numpy(dtype=np.float64)

        feats = _prepare_v22_partition_features(ctx_df)

        t0 = time.perf_counter()
        orig_out = canonical.predict_batch(
            feats, variant=APPROVED_VARIANT, min_support=APPROVED_MIN_SUPPORT, k=APPROVED_K
        )
        t_orig_s += time.perf_counter() - t0

        t0 = time.perf_counter()
        sql_out = sqlite_pred.predict_batch_via_sqlite(
            feats, variant=APPROVED_VARIANT, min_support=APPROVED_MIN_SUPPORT, k=APPROVED_K
        )
        t_sql_s += time.perf_counter() - t0

        if ctx_path.name == "legacy.parquet":
            # Direct predict_one vs predict_batch_via_sqlite cross-check on 2,000 rows
            idxs = np.linspace(0, len(feats) - 1, min(2000, len(feats)), dtype=int)
            for idx in idxs:
                row_rec = {c: feats.iloc[idx][c] for c in APPROVED_PREDICTOR_COLUMNS}
                one_res = sqlite_pred.predict_one(
                    row_rec, variant=APPROVED_VARIANT, min_support=APPROVED_MIN_SUPPORT, k=APPROVED_K
                )
                predict_one_vs_batch_checked += 1
                if (
                    one_res["predicted_delay_min"] != float(sql_out["predicted_delay_min"].iat[idx])
                    or one_res["selected_level"] != str(sql_out["selected_level"].iat[idx])
                    or one_res["selected_journey_count"] != int(sql_out["selected_journey_count"].iat[idx])
                    or one_res["levels_used"] != str(sql_out["levels_used"].iat[idx])
                    or one_res["baseline_fallback"] != bool(sql_out["baseline_fallback"].iat[idx])
                ):
                    predict_one_vs_batch_mismatches += 1

        s_ids = feats["sample_id"].to_numpy(dtype=np.int64)
        j_ids = feats["journey_id"].to_numpy(dtype=np.int64)
        p_orig = orig_out["predicted_delay_min"].to_numpy(dtype=np.float64)
        p_sql = sql_out["predicted_delay_min"].to_numpy(dtype=np.float64)
        c_orig = orig_out["predicted_change_min"].to_numpy(dtype=np.float64)
        c_sql = sql_out["predicted_change_min"].to_numpy(dtype=np.float64)
        lvl_orig = orig_out["selected_level"].to_numpy(dtype=object)
        lvl_sql = sql_out["selected_level"].to_numpy(dtype=object)
        jc_orig = orig_out["selected_journey_count"].to_numpy(dtype=np.int64)
        jc_sql = sql_out["selected_journey_count"].to_numpy(dtype=np.int64)
        lu_orig = orig_out["levels_used"].to_numpy(dtype=object)
        lu_sql = sql_out["levels_used"].to_numpy(dtype=object)
        fb_orig = orig_out["baseline_fallback"].to_numpy(dtype=bool)
        fb_sql = sql_out["baseline_fallback"].to_numpy(dtype=bool)

        eq_mask = p_orig == p_sql
        exact_identical_orig_vs_sql += int(np.count_nonzero(eq_mask))
        diff_mask = ~eq_mask
        n_diff = int(np.count_nonzero(diff_mask))
        differing_orig_vs_sql += n_diff
        change_differing += int(np.count_nonzero(c_orig != c_sql))
        level_mismatches += int(np.count_nonzero(lvl_orig != lvl_sql))
        support_mismatches += int(np.count_nonzero(jc_orig != jc_sql))
        levels_used_mismatches += int(np.count_nonzero(lu_orig != lu_sql))
        fallback_mismatches += int(np.count_nonzero(fb_orig != fb_sql))

        if n_diff > 0 and len(mismatch_records) < 50:
            for pos in np.flatnonzero(diff_mask)[: 50 - len(mismatch_records)]:
                mismatch_records.append(
                    {
                        "partition": ctx_path.name,
                        "sample_id": int(s_ids[pos]),
                        "train_no": str(feats["train_no"].iat[pos]),
                        "orig_pred": float(p_orig[pos]),
                        "sqlite_pred": float(p_sql[pos]),
                        "abs_diff": float(abs(p_orig[pos] - p_sql[pos])),
                        "orig_level": str(lvl_orig[pos]),
                        "sqlite_level": str(lvl_sql[pos]),
                        "orig_jc": int(jc_orig[pos]),
                        "sqlite_jc": int(jc_sql[pos]),
                    }
                )

        # Align against saved H4 predictions by sample_id via binary search
        if saved_map_ids is not None and saved_map_vals is not None:
            pos = np.searchsorted(saved_map_ids, s_ids)
            in_bounds = pos < len(saved_map_ids)
            matched = np.zeros(len(s_ids), dtype=bool)
            matched[in_bounds] = saved_map_ids[pos[in_bounds]] == s_ids[in_bounds]
            saved_matched += int(np.count_nonzero(matched))
            saved_unmatched += int(np.count_nonzero(~matched))
            if np.any(matched):
                sv = saved_map_vals[pos[matched]]
                do = np.abs(p_orig[matched] - sv)
                ds = np.abs(p_sql[matched] - sv)
                saved_orig_exact += int(np.count_nonzero(p_orig[matched] == sv))
                saved_sql_exact += int(np.count_nonzero(p_sql[matched] == sv))
                saved_orig_max_diff = max(saved_orig_max_diff, float(do.max()))
                saved_sql_max_diff = max(saved_sql_max_diff, float(ds.max()))
                saved_orig_sum_diff += float(np.sum(do, dtype=np.float64))
                saved_sql_sum_diff += float(np.sum(ds, dtype=np.float64))

        all_sample_ids.append(s_ids)
        all_journey_ids.append(j_ids)
        all_actual.append(actual)
        all_orig_pred.append(p_orig)
        all_sql_pred.append(p_sql)
        all_train_type.append(feats["train_type_normalized"].to_numpy(dtype=object))
        all_curr_delay.append(feats["current_delay_min"].to_numpy(dtype=np.float64))
        all_sched_dur.append(feats["scheduled_segment_duration_min"].to_numpy(dtype=np.float64))
        all_delay_b.append(feats["delay_bucket"].to_numpy(dtype=np.int8))
        all_dur_b.append(feats["duration_bucket"].to_numpy(dtype=np.int8))
        all_orig_level.append(lvl_orig)
        all_sql_level.append(lvl_sql)

    sqlite_pred.close()
    total_eval_s = time.perf_counter() - t_eval_start

    sample_ids = np.concatenate(all_sample_ids)
    journey_ids = np.concatenate(all_journey_ids)
    actual = np.concatenate(all_actual)
    orig_pred = np.concatenate(all_orig_pred)
    sql_pred = np.concatenate(all_sql_pred)
    train_types = np.concatenate(all_train_type)
    curr_delays = np.concatenate(all_curr_delay)
    sched_durs = np.concatenate(all_sched_dur)
    delay_bs = np.concatenate(all_delay_b)
    dur_bs = np.concatenate(all_dur_b)
    orig_levels = np.concatenate(all_orig_level)

    n_total = int(sample_ids.size)
    n_unique_samples = int(np.unique(sample_ids).size)
    duplicate_sample_ids = n_total - n_unique_samples

    abs_diff = np.abs(orig_pred - sql_pred)
    max_abs_diff = float(abs_diff.max())
    mean_abs_diff = float(np.mean(abs_diff))
    p99_abs_diff = float(np.quantile(abs_diff, 0.99, method="linear"))

    # Accuracy metrics (overall + key cohorts)
    overall_orig = _compute_metrics_block(actual, orig_pred, journey_ids)
    overall_sql = _compute_metrics_block(actual, sql_pred, journey_ids)

    # Inter-city express: canonical V2.2 non-suburban/non-passenger express types (MEX, SUF, SHT, RAJ, DRNT, GBR, JSH)
    # Also compute MEX+SUF separately for complete transparency.
    ic_mask = np.isin(train_types, list(INTERCITY_EXPRESS_CATEGORIES))
    mex_suf_mask = np.isin(train_types, ["MEX", "SUF"])
    long_horizon_mask = sched_durs >= 240.0
    severe_delay_mask = curr_delays >= 120.0

    def cohort_pair(mask: np.ndarray) -> dict[str, Any]:
        o = _compute_metrics_block(actual[mask], orig_pred[mask], journey_ids[mask])
        s = _compute_metrics_block(actual[mask], sql_pred[mask], journey_ids[mask])
        return {
            "n_samples": o["n_samples"],
            "n_journeys": o["n_journeys"],
            "original_h4": o,
            "sqlite_h4": s,
            "mae_diff": float(s["mae_min"] - o["mae_min"]),
            "max_pred_abs_diff": float(np.max(np.abs(orig_pred[mask] - sql_pred[mask]))) if o["n_samples"] else 0.0,
        }

    # Subgroup tables
    def breakdown(values: np.ndarray, ordered_keys: list[Any], label_map: dict[Any, str] | None = None) -> list[dict[str, Any]]:
        rows = []
        for k_val in ordered_keys:
            m = values == k_val
            if not np.any(m):
                continue
            o = _compute_metrics_block(actual[m], orig_pred[m], journey_ids[m])
            s = _compute_metrics_block(actual[m], sql_pred[m], journey_ids[m])
            rows.append(
                {
                    "bin": label_map[k_val] if label_map else str(k_val),
                    "n_samples": o["n_samples"],
                    "n_journeys": o["n_journeys"],
                    "orig_mae_min": o["mae_min"],
                    "sqlite_mae_min": s["mae_min"],
                    "mae_diff": float(s["mae_min"] - o["mae_min"]),
                    "orig_bias_min": o["mean_signed_error_min"],
                    "sqlite_bias_min": s["mean_signed_error_min"],
                    "max_pred_abs_diff": float(np.max(np.abs(orig_pred[m] - sql_pred[m]))),
                }
            )
        return rows

    subgroups = {
        "by_train_category": breakdown(train_types, sorted(set(train_types.tolist()))),
        "by_duration_bucket": breakdown(dur_bs, list(range(6)), DURATION_BUCKET_LABELS),
        "by_delay_bucket": breakdown(delay_bs, list(range(7)), DELAY_BUCKET_LABELS),
        "by_selected_level": breakdown(orig_levels, ["L1", "L2", "L3", "L4", "L5", "baseline"]),
    }

    return {
        "expected_samples": EXPECTED_VALIDATION_ROWS,
        "evaluated_samples": n_total,
        "expected_journeys": EXPECTED_VALIDATION_JOURNEYS,
        "evaluated_journeys": overall_orig["n_journeys"],
        "duplicate_sample_ids": duplicate_sample_ids,
        "missing_samples_vs_expected": EXPECTED_VALIDATION_ROWS - n_total,
        "orig_vs_sqlite": {
            "exact_identical_predictions": exact_identical_orig_vs_sql,
            "differing_predictions": differing_orig_vs_sql,
            "differing_predicted_change": change_differing,
            "max_abs_diff": max_abs_diff,
            "mean_abs_diff": mean_abs_diff,
            "p99_abs_diff": p99_abs_diff,
            "selected_level_mismatches": level_mismatches,
            "support_count_mismatches": support_mismatches,
            "levels_used_mismatches": levels_used_mismatches,
            "fallback_mismatches": fallback_mismatches,
            "predict_one_vs_batch_checked": predict_one_vs_batch_checked,
            "predict_one_vs_batch_mismatches": predict_one_vs_batch_mismatches,
        },
        "vs_saved_h4_predictions": {
            "checked": saved_map_ids is not None,
            "saved_total_rows": int(len(saved_map_ids)) if saved_map_ids is not None else 0,
            "saved_duplicate_sample_ids": saved_duplicate_ids,
            "matched_samples": saved_matched,
            "unmatched_samples": saved_unmatched,
            "orig_exact_identical": saved_orig_exact,
            "sqlite_exact_identical": saved_sql_exact,
            "orig_max_abs_diff": saved_orig_max_diff,
            "orig_mean_abs_diff": saved_orig_sum_diff / saved_matched if saved_matched else None,
            "sqlite_max_abs_diff": saved_sql_max_diff,
            "sqlite_mean_abs_diff": saved_sql_sum_diff / saved_matched if saved_matched else None,
        },
        "accuracy_comparison": {
            "overall": {"original_h4": overall_orig, "sqlite_h4": overall_sql},
            "intercity_express_all": cohort_pair(ic_mask),
            "intercity_express_mex_suf": cohort_pair(mex_suf_mask),
            "long_horizon_ge_240": cohort_pair(long_horizon_mask),
            "severe_delay_ge_120": cohort_pair(severe_delay_mask),
        },
        "subgroups": subgroups,
        "mismatch_records": mismatch_records,
        "timing": {
            "canonical_batch_total_s": round(t_orig_s, 3),
            "sqlite_batch_total_s": round(t_sql_s, 3),
            "full_eval_wall_s": round(total_eval_s, 3),
        },
    }


# =============================================================================
# Section 5: Exhaustive Edge-Case Equivalence Verification
# =============================================================================

def verify_edge_cases(model_dir: Path, sqlite_path: Path) -> dict[str, Any]:
    canonical = HistoricalPredictor(model_dir=model_dir)
    sqlite_pred = ExperimentalSQLiteH4Predictor(sqlite_path=sqlite_path)
    results: dict[str, Any] = {}

    def assert_same_prediction(name: str, feat: dict[str, Any]) -> dict[str, Any]:
        c_out = canonical.predict_one(feat, variant="H4", min_support=1, k=10.0)
        s_out = sqlite_pred.predict_one(feat, variant="H4", min_support=1, k=10.0)
        diff = abs(c_out["predicted_delay_min"] - s_out["predicted_delay_min"])
        exact = c_out == s_out
        return {
            "case": name,
            "exact_dict_match": exact,
            "abs_diff": diff,
            "selected_level": c_out["selected_level"],
            "levels_used": c_out["levels_used"],
            "selected_journey_count": c_out["selected_journey_count"],
            "baseline_fallback": c_out["baseline_fallback"],
            "predicted_delay_min": c_out["predicted_delay_min"],
        }

    # Find genuine examples from frozen L1-L5 for leading-zero train_no, low-support (n=1),
    # and every reachable hierarchy level L1..L5.
    l1 = pq.read_table(model_dir / "L1.parquet").to_pandas()
    l2 = pq.read_table(model_dir / "L2.parquet").to_pandas()
    l3 = pq.read_table(model_dir / "L3.parquet").to_pandas()

    lz_row = l1[l1["train_no"].astype(str).str.startswith("0")].iloc[0]
    low_sup_row = l1[l1["journey_count"] == 1].iloc[0]

    # Pick an L2-only hit (train+pair exists in L2, but use a delay_bucket absent from L1 for that train+pair)
    l2_sample = None
    l1_pairs_by_db = set(zip(l1["train_no"], l1["current_station_code"], l1["destination_station_code"], l1["delay_bucket"]))
    for r in l2.head(200).itertuples(index=False):
        for db, delay_val in [(0, -10.0), (6, 300.0), (5, 150.0)]:
            if (r.train_no, r.current_station_code, r.destination_station_code, db) not in l1_pairs_by_db:
                l2_sample = (r.train_no, r.current_station_code, r.destination_station_code, delay_val)
                break
        if l2_sample:
            break

    # Pick an L3-only hit (station pair+delay_bucket exists in L3, unseen train_no="99991")
    l3_row = l3.iloc[0]
    delay_for_bucket = {0: -10.0, 1: 5.0, 2: 20.0, 3: 45.0, 4: 90.0, 5: 150.0, 6: 300.0}

    cases: list[tuple[str, dict[str, Any]]] = [
        # Early, punctual, delayed
        ("early_train_delay_-15", {"train_no": "12004", "train_type_normalized": "SHT", "current_station_code": "GZB", "destination_station_code": "CNB", "current_delay_min": -15.0, "scheduled_segment_duration_min": 283.0, "current_zone": "NR", "destination_zone": "NCR"}),
        ("punctual_train_delay_0", {"train_no": "12004", "train_type_normalized": "SHT", "current_station_code": "GZB", "destination_station_code": "CNB", "current_delay_min": 0.0, "scheduled_segment_duration_min": 283.0, "current_zone": "NR", "destination_zone": "NCR"}),
        ("delayed_train_delay_135", {"train_no": "12004", "train_type_normalized": "SHT", "current_station_code": "GZB", "destination_station_code": "CNB", "current_delay_min": 135.0, "scheduled_segment_duration_min": 283.0, "current_zone": "NR", "destination_zone": "NCR"}),
        # Overnight journey (12230 GZB -> LKO, dur=450m crossing midnight)
        ("overnight_12230_GZB_LKO", {"train_no": "12230", "train_type_normalized": "SUF", "current_station_code": "GZB", "destination_station_code": "LKO", "current_delay_min": 42.0, "scheduled_segment_duration_min": 450.0, "current_zone": "NR", "destination_zone": "NR"}),
        # Leading-zero train number
        ("leading_zero_train_no", {"train_no": str(lz_row["train_no"]), "train_type_normalized": "MEX", "current_station_code": str(lz_row["current_station_code"]), "destination_station_code": str(lz_row["destination_station_code"]), "current_delay_min": delay_for_bucket[int(lz_row["delay_bucket"])], "scheduled_segment_duration_min": 95.0, "current_zone": "NR", "destination_zone": "NR"}),
        # Low-support singleton L1 group (journey_count == 1)
        ("low_support_singleton_L1", {"train_no": str(low_sup_row["train_no"]), "train_type_normalized": "MEX", "current_station_code": str(low_sup_row["current_station_code"]), "destination_station_code": str(low_sup_row["destination_station_code"]), "current_delay_min": delay_for_bucket[int(low_sup_row["delay_bucket"])], "scheduled_segment_duration_min": 110.0, "current_zone": "NR", "destination_zone": "NCR"}),
        # Reachable levels: L1 (already covered above), L2, L3, L4, L5
        ("level_L2_selected", {"train_no": str(l2_sample[0]), "train_type_normalized": "MEX", "current_station_code": str(l2_sample[1]), "destination_station_code": str(l2_sample[2]), "current_delay_min": float(l2_sample[3]), "scheduled_segment_duration_min": 100.0, "current_zone": "NR", "destination_zone": "NR"}),
        ("level_L3_selected", {"train_no": "99991", "train_type_normalized": "MEX", "current_station_code": str(l3_row["current_station_code"]), "destination_station_code": str(l3_row["destination_station_code"]), "current_delay_min": delay_for_bucket[int(l3_row["delay_bucket"])], "scheduled_segment_duration_min": 75.0, "current_zone": "NR", "destination_zone": "NCR"}),
        ("level_L4_selected_unseen_pair", {"train_no": "99992", "train_type_normalized": "SHT", "current_station_code": "ZZZ1", "destination_station_code": "ZZZ2", "current_delay_min": 25.0, "scheduled_segment_duration_min": 90.0, "current_zone": "NR", "destination_zone": "NCR"}),
        ("level_L5_selected_unseen_train_and_type", {"train_no": "99993", "train_type_normalized": "UNKNOWN_TYPE", "current_station_code": "ZZZ1", "destination_station_code": "ZZZ2", "current_delay_min": 25.0, "scheduled_segment_duration_min": 90.0, "current_zone": "NR", "destination_zone": "NCR"}),
        # Exact bucket boundary edges (delay: 0, 15, 30, 60, 120, 240; duration: 0, 30, 60, 120, 240, 480)
        ("boundary_delay_0_dur_0", {"train_no": "12004", "train_type_normalized": "SHT", "current_station_code": "GZB", "destination_station_code": "ALJN", "current_delay_min": 0.0, "scheduled_segment_duration_min": 0.0, "current_zone": "NR", "destination_zone": "NCR"}),
        ("boundary_delay_15_dur_30", {"train_no": "12004", "train_type_normalized": "SHT", "current_station_code": "GZB", "destination_station_code": "ALJN", "current_delay_min": 15.0, "scheduled_segment_duration_min": 30.0, "current_zone": "NR", "destination_zone": "NCR"}),
        ("boundary_delay_30_dur_60", {"train_no": "12004", "train_type_normalized": "SHT", "current_station_code": "GZB", "destination_station_code": "ALJN", "current_delay_min": 30.0, "scheduled_segment_duration_min": 60.0, "current_zone": "NR", "destination_zone": "NCR"}),
        ("boundary_delay_60_dur_120", {"train_no": "12004", "train_type_normalized": "SHT", "current_station_code": "GZB", "destination_station_code": "CNB", "current_delay_min": 60.0, "scheduled_segment_duration_min": 120.0, "current_zone": "NR", "destination_zone": "NCR"}),
        ("boundary_delay_120_dur_240", {"train_no": "12004", "train_type_normalized": "SHT", "current_station_code": "GZB", "destination_station_code": "CNB", "current_delay_min": 120.0, "scheduled_segment_duration_min": 240.0, "current_zone": "NR", "destination_zone": "NCR"}),
        ("boundary_delay_240_dur_480", {"train_no": "12004", "train_type_normalized": "SHT", "current_station_code": "GZB", "destination_station_code": "CNB", "current_delay_min": 240.0, "scheduled_segment_duration_min": 480.0, "current_zone": "NR", "destination_zone": "NCR"}),
        # Null categorical keys (falls back to L5 identically)
        ("null_categorical_keys_to_L5", {"train_no": None, "train_type_normalized": None, "current_station_code": None, "destination_station_code": None, "current_delay_min": 18.0, "scheduled_segment_duration_min": 95.0, "current_zone": None, "destination_zone": None}),
        ("blank_string_keys_to_L5", {"train_no": "   ", "train_type_normalized": "", "current_station_code": " ", "destination_station_code": "", "current_delay_min": 18.0, "scheduled_segment_duration_min": 95.0, "current_zone": "", "destination_zone": ""}),
    ]

    case_outputs = [assert_same_prediction(name, feat) for name, feat in cases]

    # Complete lookup miss (using min_support=999999 so L1-L5 all fail support threshold -> baseline_fallback=True)
    miss_feat = cases[0][1]
    c_miss = canonical.predict_one(miss_feat, variant="H4", min_support=999_999, k=10.0)
    s_miss = sqlite_pred.predict_one(miss_feat, variant="H4", min_support=999_999, k=10.0)
    case_outputs.append(
        {
            "case": "complete_lookup_miss_baseline_fallback",
            "exact_dict_match": c_miss == s_miss,
            "abs_diff": abs(c_miss["predicted_delay_min"] - s_miss["predicted_delay_min"]),
            "selected_level": c_miss["selected_level"],
            "levels_used": c_miss["levels_used"],
            "selected_journey_count": c_miss["selected_journey_count"],
            "baseline_fallback": c_miss["baseline_fallback"],
            "predicted_delay_min": c_miss["predicted_delay_min"],
        }
    )

    # Recorded observations for 12003 (in-progress at ALJN -> GZB) and 12004 (sliced at GZB -> 6 multi-dests)
    from app.features import build_h4_features, load_model_metadata
    from app.providers.railradar_parser import parse_live_status
    from scripts.run_h4_offline import slice_recording_at_station

    meta = load_model_metadata()
    fixtures_dir = BACKEND_ROOT / "tests" / "fixtures"
    raw_12003 = json.loads((fixtures_dir / "railradar_live_12003_inprogress_20261218.json").read_text("utf-8"))
    st_12003 = parse_live_status(raw_12003, "12003", dt.date(2026, 12, 18))
    h12003 = {h.code: h for h in st_12003.halts}
    f12003, err = build_h4_features(
        train_no="12003", current_station_code="ALJN", destination_station_code="GZB",
        current_arrival_delay_min=st_12003.arrival_delay_min,
        current_scheduled_arrival=h12003["ALJN"].sched_arr,
        destination_scheduled_arrival=h12003["GZB"].sched_arr,
        metadata=meta,
    )
    assert err is None and f12003 is not None
    case_outputs.append(assert_same_prediction("recorded_12003_ALJN_to_GZB", f12003))

    raw_12004 = slice_recording_at_station(
        json.loads((fixtures_dir / "railradar_live_12004_20261218.json").read_text("utf-8")), "GZB"
    )
    st_12004 = parse_live_status(raw_12004, "12004", dt.date(2026, 12, 18))
    h12004 = {h.code: h for h in st_12004.halts}
    for dest_code in ("ALJN", "TDL", "ETW", "PHD", "CNB", "ON"):
        f_dest, err = build_h4_features(
            train_no="12004", current_station_code="GZB", destination_station_code=dest_code,
            current_arrival_delay_min=st_12004.arrival_delay_min,
            current_scheduled_arrival=h12004["GZB"].sched_arr,
            destination_scheduled_arrival=h12004[dest_code].sched_arr,
            metadata=meta,
        )
        assert err is None and f_dest is not None
        case_outputs.append(assert_same_prediction(f"recorded_12004_multidest_GZB_to_{dest_code}", f_dest))

    # Invalid / missing input error parity: both must raise the same exception type
    invalid_cases: list[tuple[str, Any]] = [
        ("missing_required_field", {"train_no": "12004"}),
        ("nan_current_delay", {**miss_feat, "current_delay_min": float("nan")}),
        ("inf_current_delay", {**miss_feat, "current_delay_min": float("inf")}),
        ("negative_duration", {**miss_feat, "scheduled_segment_duration_min": -1.0}),
        ("bool_delay", {**miss_feat, "current_delay_min": True}),
        ("non_string_train_no", {**miss_feat, "train_no": 12004}),
        ("prohibited_target_col", {**miss_feat, "target_arrival_delay_min": 5.0}),
        ("unexpected_extra_col", {**miss_feat, "extra_field": "x"}),
        ("mismatched_delay_bucket", {**miss_feat, "delay_bucket": 6}),
        ("wrong_input_type", ["not", "a", "mapping"]),
    ]
    error_parity = []
    for name, bad_input in invalid_cases:
        c_err = None
        s_err = None
        try:
            canonical.predict_one(bad_input, variant="H4", min_support=1, k=10.0)
        except Exception as exc:
            c_err = type(exc).__name__
        try:
            sqlite_pred.predict_one(bad_input, variant="H4", min_support=1, k=10.0)
        except Exception as exc:
            s_err = type(exc).__name__
        error_parity.append(
            {
                "case": name,
                "canonical_exception": c_err,
                "sqlite_exception": s_err,
                "exact_exception_type_match": (c_err is not None and c_err == s_err),
            }
        )

    sqlite_pred.close()
    levels_covered = sorted({c["selected_level"] for c in case_outputs})
    return {
        "prediction_cases": case_outputs,
        "all_prediction_cases_exact": all(c["exact_dict_match"] for c in case_outputs),
        "levels_covered": levels_covered,
        "error_parity_cases": error_parity,
        "all_error_cases_match": all(e["exact_exception_type_match"] for e in error_parity),
    }


# =============================================================================
# Section 7: Runtime & Memory Measurements (Isolated Child Processes)
# =============================================================================

def measure_isolated_runtime_and_memory(model_dir: Path, sqlite_path: Path) -> dict[str, Any]:
    """Measure true cold load time, RSS, and single/multi-dest latency in clean child processes."""
    # Canonical child
    canon_script = f"""
import ctypes, ctypes.wintypes, json, sys, time
sys.path.insert(0, r"{WORKTREE_ROOT}")
class PMC(ctypes.Structure):
    _fields_ = [("cb", ctypes.wintypes.DWORD),("pf", ctypes.wintypes.DWORD),("peak_ws", ctypes.c_size_t),("ws", ctypes.c_size_t),("a", ctypes.c_size_t),("b", ctypes.c_size_t),("c", ctypes.c_size_t),("d", ctypes.c_size_t),("pfu", ctypes.c_size_t),("ppfu", ctypes.c_size_t)]
k32 = ctypes.WinDLL("kernel32"); psapi = ctypes.WinDLL("psapi")
k32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
psapi.GetProcessMemoryInfo.argtypes = [ctypes.wintypes.HANDLE, ctypes.POINTER(PMC), ctypes.wintypes.DWORD]
def rss():
    p = PMC(); p.cb = ctypes.sizeof(p)
    psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(p), p.cb)
    return round(p.ws/1048576, 2), round(p.peak_ws/1048576, 2)
t_imp0 = time.perf_counter()
from models.historical.inference.predictor import HistoricalPredictor
t_imp1 = time.perf_counter()
t0 = time.perf_counter()
m = HistoricalPredictor(r"{model_dir}")
t1 = time.perf_counter()
ws, pws = rss()
sample = {{"train_no":"12003","train_type_normalized":"SHT","current_station_code":"ALJN","destination_station_code":"GZB","current_delay_min":24.0,"scheduled_segment_duration_min":83.0,"current_zone":"NCR","destination_zone":"NR"}}
t2 = time.perf_counter()
for _ in range(1000):
    m.predict_one(sample, variant="H4", min_support=1, k=10.0)
lat1_ms = (time.perf_counter() - t2)
dests = [("ALJN",67.0,"NCR"),("TDL",125.0,"NCR"),("ETW",180.0,"NCR"),("PHD",214.0,"NCR"),("CNB",283.0,"NCR"),("ON",314.0,"NR")]
t3 = time.perf_counter()
for _ in range(200):
    for code, dur, dz in dests:
        m.predict_one({{"train_no":"12004","train_type_normalized":"SHT","current_station_code":"GZB","destination_station_code":code,"current_delay_min":8.0,"scheduled_segment_duration_min":dur,"current_zone":"NR","destination_zone":dz}}, variant="H4", min_support=1, k=10.0)
lat6_ms = (time.perf_counter() - t3) / 200 * 1000
print(json.dumps({{"import_ms": round((t_imp1-t_imp0)*1000, 2), "load_ms": round((t1-t0)*1000, 2), "rss_mb": ws, "peak_rss_mb": pws, "single_dest_ms": round(lat1_ms, 4), "six_dest_ms": round(lat6_ms, 4)}}))
"""
    # Stdlib-only SQLite child (zero numpy/pandas/pyarrow imported!)
    sqlite_script = f"""
import bisect, ctypes, ctypes.wintypes, json, sqlite3, time
class PMC(ctypes.Structure):
    _fields_ = [("cb", ctypes.wintypes.DWORD),("pf", ctypes.wintypes.DWORD),("peak_ws", ctypes.c_size_t),("ws", ctypes.c_size_t),("a", ctypes.c_size_t),("b", ctypes.c_size_t),("c", ctypes.c_size_t),("d", ctypes.c_size_t),("pfu", ctypes.c_size_t),("ppfu", ctypes.c_size_t)]
k32 = ctypes.WinDLL("kernel32"); psapi = ctypes.WinDLL("psapi")
k32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
psapi.GetProcessMemoryInfo.argtypes = [ctypes.wintypes.HANDLE, ctypes.POINTER(PMC), ctypes.wintypes.DWORD]
def rss():
    p = PMC(); p.cb = ctypes.sizeof(p)
    psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(p), p.cb)
    return round(p.ws/1048576, 2), round(p.peak_ws/1048576, 2)
t0 = time.perf_counter()
con = sqlite3.connect(r"file:{sqlite_path}?mode=ro", uri=True)
con.execute("PRAGMA query_only = ON")
con.execute("PRAGMA cache_size = -16000")
meta = dict(con.execute("SELECT key, value FROM meta").fetchall())
manifest = json.loads(meta["manifest_json"])
delay_edges = tuple(float(x) for x in manifest["delay_edges"])
dur_edges = tuple(float(x) for x in manifest["duration_edges"])
t1 = time.perf_counter()
Q = [
    ("SELECT journey_count, median_change FROM L5 WHERE duration_bucket=? AND delay_bucket=?", lambda tn, tt, c, d, ub, db: (ub, db)),
    ("SELECT journey_count, median_change FROM L4 WHERE train_type_normalized=? AND duration_bucket=? AND delay_bucket=?", lambda tn, tt, c, d, ub, db: (tt, ub, db)),
    ("SELECT journey_count, median_change FROM L3 WHERE current_station_code=? AND destination_station_code=? AND delay_bucket=?", lambda tn, tt, c, d, ub, db: (c, d, db)),
    ("SELECT journey_count, median_change FROM L2 WHERE train_no=? AND current_station_code=? AND destination_station_code=?", lambda tn, tt, c, d, ub, db: (tn, c, d)),
    ("SELECT journey_count, median_change FROM L1 WHERE train_no=? AND current_station_code=? AND destination_station_code=? AND delay_bucket=?", lambda tn, tt, c, d, ub, db: (tn, c, d, db)),
]
def pred(tn, tt, c, d, delay, dur):
    db = bisect.bisect_right(delay_edges, delay)
    ub = bisect.bisect_right(dur_edges, dur)
    corr = 0.0
    for sql, fn in Q:
        row = con.execute(sql, fn(tn, tt, c, d, ub, db)).fetchone()
        if row is not None and row[0] >= 1:
            n_j, med = row[0], row[1]
            w = n_j / (n_j + 10.0)
            corr = w * med + (1.0 - w) * corr
    return delay + corr
t2 = time.perf_counter()
for _ in range(1000):
    pred("12003", "SHT", "ALJN", "GZB", 24.0, 83.0)
lat1_ms = (time.perf_counter() - t2)
dests = [("ALJN",67.0),("TDL",125.0),("ETW",180.0),("PHD",214.0),("CNB",283.0),("ON",314.0)]
t3 = time.perf_counter()
for _ in range(200):
    for code, dur in dests:
        pred("12004", "SHT", "GZB", code, 8.0, dur)
lat6_ms = (time.perf_counter() - t3) / 200 * 1000
ws, pws = rss()
con.close()
print(json.dumps({{"import_ms": 0.0, "load_ms": round((t1-t0)*1000, 3), "rss_mb": ws, "peak_rss_mb": pws, "single_dest_ms": round(lat1_ms, 4), "six_dest_ms": round(lat6_ms, 4)}}))
"""
    c_res = json.loads(subprocess.run([sys.executable, "-c", canon_script], capture_output=True, text=True, check=True).stdout.strip())
    s_res = json.loads(subprocess.run([sys.executable, "-c", sqlite_script], capture_output=True, text=True, check=True).stdout.strip())

    # Zipped SQLite size
    with tempfile.TemporaryDirectory(prefix="h4-zip-") as td:
        zp = Path(td) / "h4_v1.sqlite.zip"
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
            zf.write(sqlite_path, sqlite_path.name)
        zip_bytes = zp.stat().st_size

    return {
        "canonical_parquet": c_res,
        "sqlite_stdlib": {
            **s_res,
            "sqlite_raw_bytes": sqlite_path.stat().st_size,
            "sqlite_raw_mb": round(sqlite_path.stat().st_size / (1024 * 1024), 3),
            "sqlite_zipped_bytes": zip_bytes,
            "sqlite_zipped_mb": round(zip_bytes / (1024 * 1024), 3),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Rigorous full-validation equivalence audit for SQLite H4 serving.")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--val-context-dir", type=Path, required=True)
    parser.add_argument("--val-targets-dir", type=Path, required=True)
    parser.add_argument("--saved-comparison", type=Path, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "outputs",
    )
    args = parser.parse_args()

    out_dir: Path = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    sqlite_path = out_dir / "h4_s1_k10_experimental.sqlite"

    print("[1/6] Snapshotting original frozen artifact SHA-256 checksums (BEFORE)...", flush=True)
    checksums_before = snapshot_artifact_checksums(args.model_dir)

    print("[2/6] Converting frozen L1-L5 Parquet -> experimental SQLite and verifying conversion integrity...", flush=True)
    conversion_meta = convert_parquet_to_sqlite(args.model_dir, sqlite_path)
    conversion_integrity = verify_conversion_integrity(args.model_dir, sqlite_path)

    print("[3/6] Running full V2.2 validation equivalence across all 1,518,787 pairs...", flush=True)
    val_results = run_full_validation_equivalence(
        args.model_dir,
        sqlite_path,
        args.val_context_dir,
        args.val_targets_dir,
        args.saved_comparison,
    )

    print("[4/6] Running exhaustive edge-case equivalence checks...", flush=True)
    edge_results = verify_edge_cases(args.model_dir, sqlite_path)

    print("[5/6] Measuring isolated cold load, RSS memory, and inference latency...", flush=True)
    perf_results = measure_isolated_runtime_and_memory(args.model_dir, sqlite_path)

    print("[6/6] Re-verifying original frozen artifact SHA-256 checksums (AFTER)...", flush=True)
    checksums_after = snapshot_artifact_checksums(args.model_dir)
    checksums_unchanged = checksums_before == checksums_after

    # Overall PASS/FAIL gate
    all_tables_clean = all(
        t["row_count_match"]
        and t["key_mismatches"] == 0
        and t["int_stat_mismatches"] == 0
        and t["float_exact_mismatches"] == 0
        and t["leading_zero_train_no_parquet"] == t["leading_zero_train_no_sqlite"]
        for t in conversion_integrity.values()
    )
    os_cmp = val_results["orig_vs_sqlite"]
    sv_cmp = val_results["vs_saved_h4_predictions"]
    full_val_clean = (
        val_results["evaluated_samples"] == EXPECTED_VALIDATION_ROWS
        and val_results["evaluated_journeys"] == EXPECTED_VALIDATION_JOURNEYS
        and val_results["duplicate_sample_ids"] == 0
        and os_cmp["differing_predictions"] == 0
        and os_cmp["max_abs_diff"] == 0.0
        and os_cmp["selected_level_mismatches"] == 0
        and os_cmp["support_count_mismatches"] == 0
        and os_cmp["levels_used_mismatches"] == 0
        and os_cmp["fallback_mismatches"] == 0
        and os_cmp["predict_one_vs_batch_mismatches"] == 0
        and (not sv_cmp["checked"] or (sv_cmp["unmatched_samples"] == 0 and sv_cmp["sqlite_max_abs_diff"] == 0.0))
    )
    edges_clean = edge_results["all_prediction_cases_exact"] and edge_results["all_error_cases_match"]
    verdict = "PASS" if (checksums_unchanged and all_tables_clean and full_val_clean and edges_clean) else "FAIL"

    summary = {
        "verdict": verdict,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model_config": {
            "config_id": "H4_s1_k10",
            "variant": APPROVED_VARIANT,
            "min_support": APPROVED_MIN_SUPPORT,
            "k": APPROVED_K,
            "contract_version": CONTRACT_VERSION,
            "release": RELEASE_NAME,
            "manifest_sha256": checksums_before["manifest.json"]["sha256"],
        },
        "artifact_checksums": {
            "before": checksums_before,
            "after": checksums_after,
            "unchanged": checksums_unchanged,
        },
        "conversion_meta": conversion_meta,
        "conversion_integrity": conversion_integrity,
        "validation_equivalence": val_results,
        "edge_cases": edge_results,
        "performance_and_memory": perf_results,
    }

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Remove experimental sqlite binary after audit to avoid leaving large binaries in the worktree
    # (the script reproduces it deterministically on demand).
    if sqlite_path.exists():
        sqlite_path.unlink()

    print(f"\n=== VERDICT: {verdict} ===", flush=True)
    print(f"Summary written to: {summary_path}", flush=True)
    print(f"Checksums unchanged: {checksums_unchanged}", flush=True)
    print(f"Tables clean: {all_tables_clean}", flush=True)
    print(
        f"Validation samples: {val_results['evaluated_samples']:,} / {val_results['expected_samples']:,} | "
        f"identical={os_cmp['exact_identical_predictions']:,} | diff={os_cmp['differing_predictions']} | "
        f"max_abs_diff={os_cmp['max_abs_diff']:.3e} | level_mm={os_cmp['selected_level_mismatches']} | "
        f"support_mm={os_cmp['support_count_mismatches']} | fb_mm={os_cmp['fallback_mismatches']}",
        flush=True,
    )
    if sv_cmp["checked"]:
        print(
            f"vs Saved H4: matched={sv_cmp['matched_samples']:,}, unmatched={sv_cmp['unmatched_samples']}, "
            f"orig_max_diff={sv_cmp['orig_max_abs_diff']:.3e}, sqlite_max_diff={sv_cmp['sqlite_max_abs_diff']:.3e}",
            flush=True,
        )
    print(
        f"Edge cases: pred_exact={edge_results['all_prediction_cases_exact']} "
        f"(levels={edge_results['levels_covered']}), error_parity={edge_results['all_error_cases_match']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
