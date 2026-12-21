"""Canonical H4 retraining adapter and batch inference wrapper for Stage B.

Wraps the canonical Stage 3B aggregation, bucketing, validation, and inference
primitives in `models/historical/` without editing any upstream files or
disabling validation. Deviations from stock `models.historical.training.fit`
are explicitly documented in each candidate's `manifest.json` under
`adapter_metadata.deviations_from_stock_trainer`.
"""

from __future__ import annotations

import logging
import math
import os
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from models.historical.data_preparation.bucketing import (
    get_delay_buckets,
    get_duration_buckets,
)
from models.historical.data_preparation.prepare_datasets import (
    TRAIN_TYPE_NORMALIZATION_MAP,
)
from models.historical.inference.predictor import (
    FEATURE_COLUMNS,
    HistoricalPredictor,
    PROHIBITED_COLUMNS,
)
from models.historical.training.validation import (
    validate_lookup_table_file,
    validate_published_model_dir,
)

from .contract import (
    ADAPTER_CONTRACT_VERSION,
    ARTIFACT_FILENAMES,
    CATEGORICAL_KEY_FIELDS,
    DEFAULT_MEMORY_LIMIT,
    DEFAULT_THREADS,
    DELAY_EDGES,
    DURATION_EDGES,
    EXPERIMENT_ID,
    FROZEN_CONFIG_ID,
    FROZEN_K,
    FROZEN_MIN_SUPPORT,
    FROZEN_VARIANT,
    HISTORICAL_CONTRACT_VERSION,
    KEYS,
    LEVELS,
    ORIGINAL_H4_MANIFEST_SHA256,
    PHASE_WINDOWS_IST,
    RELEASE_NAME,
    RESIDUAL_ABS_TOL_MIN,
    RoleBError,
    TRAINING_SPLIT,
    assert_not_original_artifact_path,
    assert_path_permitted,
    assert_within_role_b_local,
    canonical_json_bytes,
    dependency_versions,
    explicit_permitted_split_files,
    parse_ist_timestamp,
    sha256_bytes,
    sha256_file,
    sha256_sorted_int64,
    sha256_sorted_strings,
    utc_now_iso,
)
from .verify import CohortPhaseSpec

LOGGER = logging.getLogger(__name__)

# Explicit documentation of every deviation from stock models/historical/training/fit.py.
DOCUMENTED_DEVIATIONS: tuple[str, ...] = (
    "Uses explicit cohort membership IDs from Agent A over permitted V2.2 train/validation splits "
    "instead of the hardcoded 40-partition / 3,108,366-row December-only dataset_manifest.json gate.",
    "Writes immutable candidate artifacts under models/experiments/h4_dec15_jan15_v1/B/local/<phase>/ "
    "with fresh dataset_identity and manifest SHA-256; never writes to models/historical/artifacts/.",
    "Records cohort membership SHA-256 digests, IST window bounds, and upstream readiness hashes "
    "in manifest.json while preserving 100% of canonical 3B-v1 L1..L5 table schemas, ZSTD compression, "
    "key sorting, quantile_cont(r, 0.50), distinct journey_id support, and validate_published_model_dir checks.",
    "Reloads fresh candidate models with explicit approved manifest SHA-256 and training_rows verification "
    "instead of HistoricalPredictor's hardcoded 3,108,366 December-only production row gate.",
)


@dataclass(frozen=True)
class CandidateFitResult:
    """Summary returned after fitting, validating, and publishing one H4 candidate."""

    phase: str
    dataset_id: str
    model_role: str
    output_dir: Path
    manifest_path: Path
    model_identity: str
    training_rows: int
    distinct_journeys: int
    sample_id_sha256: str
    journey_id_sha256: str
    fit_start_inclusive_ist: str
    fit_end_exclusive_ist: str
    observed_min_prediction_timestamp_ist: str | None
    observed_max_prediction_timestamp_ist: str | None
    observed_min_destination_reported_at_ist: str | None
    observed_max_destination_reported_at_ist: str | None
    group_counts: dict[str, int]
    null_key_exclusions: dict[str, dict[str, Any]]
    file_hashes: dict[str, str]
    file_sizes: dict[str, int]
    total_artifact_bytes: int
    reused_existing: bool
    runtime_seconds: float
    peak_rss_mb: float | None
    independent_audit: dict[str, Any]
    reload_parity: dict[str, Any]
    manifest: dict[str, Any]


def _sql_quote(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"


def _sql_file_list(paths: Sequence[Path]) -> str:
    return "[" + ", ".join(_sql_quote(p.resolve().as_posix()) for p in paths) + "]"


def _key_present_predicate(keys: tuple[str, ...]) -> str:
    clauses: list[str] = []
    for col in keys:
        if col in CATEGORICAL_KEY_FIELDS:
            clauses.append(f'("{col}" IS NOT NULL AND length(trim("{col}")) > 0)')
        else:
            clauses.append(f'("{col}" IS NOT NULL)')
    return " AND ".join(clauses)


def _select_cast_expression(col: str) -> str:
    if col in CATEGORICAL_KEY_FIELDS:
        return f'CAST("{col}" AS VARCHAR) AS "{col}"'
    if col in ("delay_bucket", "duration_bucket"):
        return f'CAST("{col}" AS TINYINT) AS "{col}"'
    raise RoleBError(f"Unexpected key column {col!r}")


def _delay_bucket_sql(col_expr: str) -> str:
    """Exact SQL equivalent of bisect_right([0, 15, 30, 60, 120, 240], x)."""
    parts = [f"WHEN {col_expr} < {DELAY_EDGES[0]} THEN 0"]
    for idx in range(len(DELAY_EDGES) - 1):
        parts.append(f"WHEN {col_expr} < {DELAY_EDGES[idx + 1]} THEN {idx + 1}")
    parts.append(f"ELSE {len(DELAY_EDGES)}")
    return "CAST(CASE " + " ".join(parts) + " END AS TINYINT)"


def _duration_bucket_sql(col_expr: str) -> str:
    """Exact SQL equivalent of bisect_right([30, 60, 120, 240, 480], x)."""
    parts = [f"WHEN {col_expr} < {DURATION_EDGES[0]} THEN 0"]
    for idx in range(len(DURATION_EDGES) - 1):
        parts.append(f"WHEN {col_expr} < {DURATION_EDGES[idx + 1]} THEN {idx + 1}")
    parts.append(f"ELSE {len(DURATION_EDGES)}")
    return "CAST(CASE " + " ".join(parts) + " END AS TINYINT)"


def _train_type_norm_sql(raw_expr: str) -> str:
    """Exact SQL equivalent of normalize_train_type_series()."""
    trimmed = f"NULLIF(upper(trim(CAST({raw_expr} AS VARCHAR))), '')"
    when_clauses = " ".join(
        f"WHEN {trimmed} = {_sql_quote(k)} THEN {_sql_quote(v)}"
        for k, v in TRAIN_TYPE_NORMALIZATION_MAP.items()
    )
    return f"CASE {when_clauses} ELSE {trimmed} END"


def _clean_string_sql(raw_expr: str) -> str:
    """Preserve exact string codes (including leading zeros); blank/whitespace -> NULL."""
    casted = f"CAST({raw_expr} AS VARCHAR)"
    return f"CASE WHEN {casted} IS NULL OR length(trim({casted})) = 0 THEN NULL ELSE {casted} END"


def _current_rss_mb() -> float | None:
    try:
        import psutil

        return float(psutil.Process(os.getpid()).memory_info().rss) / (1024.0 * 1024.0)
    except Exception:
        return None


def _list_parquet_files(path: Path) -> list[Path]:
    assert_path_permitted(path)
    if path.is_file():
        return [path]
    if path.is_dir():
        files = sorted(
            p for p in path.iterdir() if p.is_file() and p.suffix.lower() == ".parquet"
        )
        for f in files:
            assert_path_permitted(f)
        if not files:
            raise FileNotFoundError(f"No Parquet files found in {path}")
        return files
    raise FileNotFoundError(f"Path does not exist: {path}")


def _load_membership_ids(
    con: duckdb.DuckDBPyConnection,
    spec: CohortPhaseSpec,
) -> tuple[int, bool]:
    """Load exact selected sample_id values into DuckDB table `selected_ids`.

    Returns (count, has_membership_table).
    """
    if spec.membership_path is None:
        return 0, False

    mpath = assert_path_permitted(spec.membership_path)
    suffix = mpath.suffix.lower()
    if suffix == ".parquet":
        reader = f"read_parquet({_sql_quote(mpath.resolve().as_posix())})"
    elif suffix == ".csv":
        reader = f"read_csv_auto({_sql_quote(mpath.resolve().as_posix())}, header=true)"
    else:
        raise RoleBError(f"Unsupported membership file format: {mpath}")

    cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {reader}").fetchall()]
    if "sample_id" not in cols:
        raise RoleBError(
            f"Cohort membership file {mpath} is missing required 'sample_id' column (found {cols})."
        )

    where_clause = ""
    if spec.membership_column is not None and spec.membership_column in cols:
        where_clause = f'WHERE CAST("{spec.membership_column}" AS BOOLEAN) = TRUE'
    elif spec.membership_column is not None:
        raise RoleBError(
            f"Specified membership_column {spec.membership_column!r} not in {mpath} columns {cols}."
        )
    elif spec.phase == "F2train" and "f2_train" in cols:
        where_clause = 'WHERE CAST("f2_train" AS BOOLEAN) = TRUE'
    elif spec.phase == "FINAL" and "final_train" in cols:
        where_clause = 'WHERE CAST("final_train" AS BOOLEAN) = TRUE'
    elif "cohort" in cols:
        where_clause = f"WHERE lower(CAST(cohort AS VARCHAR)) = {_sql_quote(spec.phase.lower())}"
    elif "phase" in cols:
        where_clause = f"WHERE lower(CAST(phase AS VARCHAR)) = {_sql_quote(spec.phase.lower())}"
    elif f"in_{spec.phase.lower()}" in cols:
        flag_col = f"in_{spec.phase.lower()}"
        where_clause = f'WHERE CAST("{flag_col}" AS BOOLEAN) = TRUE'

    con.execute(
        f"""
        CREATE TABLE selected_ids AS
        SELECT CAST(sample_id AS BIGINT) AS sample_id
        FROM {reader}
        {where_clause}
        """
    )

    n_total, n_null, n_distinct = con.execute(
        "SELECT COUNT(*), SUM(CASE WHEN sample_id IS NULL THEN 1 ELSE 0 END), COUNT(DISTINCT sample_id) "
        "FROM selected_ids"
    ).fetchone()
    if int(n_null) > 0:
        raise RoleBError(f"Cohort membership for {spec.phase} contains {n_null} null sample_ids.")
    if int(n_total) == 0:
        raise RoleBError(f"Cohort membership for {spec.phase} selected 0 sample_ids.")
    if int(n_total) != int(n_distinct):
        raise RoleBError(
            f"Cohort membership for {spec.phase} contains duplicate sample_ids "
            f"(total={n_total}, distinct={n_distinct})."
        )
    return int(n_total), True


def _build_aligned_fit_table(
    con: duckdb.DuckDBPyConnection,
    *,
    phase: str,
    spec: CohortPhaseSpec,
    v22_release_root: Path | None,
    fit_start_inclusive_ist: str | None,
    fit_end_exclusive_ist: str | None,
) -> dict[str, Any]:
    """Create disk-backed `aligned_train` for this phase with full validation and membership binding."""
    selected_count, has_membership = _load_membership_ids(con, spec)

    if spec.features_path is not None and spec.targets_path is not None:
        ctx_files = _list_parquet_files(spec.features_path)
        tgt_files = _list_parquet_files(spec.targets_path)
        source_mode = "cohort_materialized_parquets"
    else:
        if v22_release_root is None:
            raise RoleBError(
                f"Phase {phase} provides membership IDs without materialized feature/target parquets, "
                "so v22_release_root must be provided."
            )
        ctx_files = explicit_permitted_split_files(v22_release_root, "train", "context") + (
            explicit_permitted_split_files(v22_release_root, "validation", "context")
        )
        tgt_files = explicit_permitted_split_files(v22_release_root, "train", "targets") + (
            explicit_permitted_split_files(v22_release_root, "validation", "targets")
        )
        source_mode = "v22_permitted_train_and_validation"

    ctx_sql = _sql_file_list(ctx_files)
    tgt_sql = _sql_file_list(tgt_files)

    ctx_desc = {
        r[0]: r[1]
        for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet({ctx_sql})").fetchall()
    }
    tgt_desc = {
        r[0]: r[1]
        for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet({tgt_sql})").fetchall()
    }

    required_ctx = {
        "sample_id",
        "journey_id",
        "train_no",
        "current_station_code",
        "destination_station_code",
        "current_delay_min",
        "scheduled_segment_duration_min",
    }
    missing_ctx = sorted(required_ctx - set(ctx_desc.keys()))
    if missing_ctx:
        raise RoleBError(f"Phase {phase}: source context missing required columns {missing_ctx}")
    if "train_type_normalized" not in ctx_desc and "train_type" not in ctx_desc:
        raise RoleBError(
            f"Phase {phase}: source context must contain 'train_type_normalized' or 'train_type'."
        )
    if "sample_id" not in tgt_desc or "target_arrival_delay_min" not in tgt_desc:
        raise RoleBError(
            f"Phase {phase}: source targets missing required 'sample_id' or 'target_arrival_delay_min'."
        )

    # Determine journey_id expression: native BIGINT or V2.2 bijection-verified string -> sample_id // 1_000_000.
    j_type = ctx_desc["journey_id"].upper()
    if "INT" in j_type:
        journey_int_expr = "CAST(c.journey_id AS BIGINT)"
        journey_raw_expr = "CAST(c.journey_id AS VARCHAR)"
        verify_string_bijection = False
    else:
        journey_int_expr = "CAST(c.sample_id // 1000000 AS BIGINT)"
        journey_raw_expr = "CAST(c.journey_id AS VARCHAR)"
        verify_string_bijection = True

    if "train_type_normalized" in ctx_desc:
        train_type_expr = _train_type_norm_sql("c.train_type_normalized")
    else:
        train_type_expr = _train_type_norm_sql("c.train_type")

    has_delay_bucket = "delay_bucket" in ctx_desc
    has_duration_bucket = "duration_bucket" in ctx_desc
    has_target_change = "target_delay_change_min" in tgt_desc
    has_pred_ts = "prediction_timestamp_ist" in ctx_desc
    has_rep_ts = "destination_reported_at_ist" in tgt_desc
    has_ctx_dest_id = "destination_event_id" in ctx_desc
    has_tgt_dest_id = "destination_event_id" in tgt_desc

    delay_bucket_derived = _delay_bucket_sql("CAST(c.current_delay_min AS DOUBLE)")
    dur_bucket_derived = _duration_bucket_sql("CAST(c.scheduled_segment_duration_min AS DOUBLE)")

    # Filter via INNER JOIN selected_ids when membership table is present.
    id_join_clause = "INNER JOIN selected_ids s ON c.sample_id = s.sample_id" if has_membership else ""

    con.execute(
        f"""
        CREATE TABLE aligned_raw AS
        SELECT
            CAST(c.sample_id AS BIGINT) AS sample_id,
            {journey_int_expr} AS journey_id,
            {journey_raw_expr} AS journey_id_raw,
            {_clean_string_sql('c.train_no')} AS train_no,
            {train_type_expr} AS train_type_normalized,
            {_clean_string_sql('c.current_station_code')} AS current_station_code,
            {_clean_string_sql('c.destination_station_code')} AS destination_station_code,
            CAST(c.current_delay_min AS DOUBLE) AS current_delay_min,
            CAST(c.scheduled_segment_duration_min AS DOUBLE) AS scheduled_segment_duration_min,
            CAST(t.target_arrival_delay_min AS DOUBLE) AS target_arrival_delay_min,
            {('CAST(t.target_delay_change_min AS DOUBLE)' if has_target_change else 'NULL::DOUBLE')} AS source_target_delay_change_min,
            (CAST(t.target_arrival_delay_min AS DOUBLE) - CAST(c.current_delay_min AS DOUBLE)) AS r,
            {delay_bucket_derived} AS delay_bucket,
            {dur_bucket_derived} AS duration_bucket,
            {('CAST(c.delay_bucket AS TINYINT)' if has_delay_bucket else 'NULL::TINYINT')} AS source_delay_bucket,
            {('CAST(c.duration_bucket AS TINYINT)' if has_duration_bucket else 'NULL::TINYINT')} AS source_duration_bucket,
            {('c.prediction_timestamp_ist' if has_pred_ts else 'NULL::TIMESTAMPTZ')} AS prediction_timestamp_ist,
            {('t.destination_reported_at_ist' if has_rep_ts else 'NULL::TIMESTAMPTZ')} AS destination_reported_at_ist,
            {('CAST(c.destination_event_id AS VARCHAR)' if has_ctx_dest_id else 'NULL::VARCHAR')} AS ctx_destination_event_id,
            {('CAST(t.destination_event_id AS VARCHAR)' if has_tgt_dest_id else 'NULL::VARCHAR')} AS tgt_destination_event_id
        FROM read_parquet({ctx_sql}) AS c
        {id_join_clause}
        INNER JOIN read_parquet({tgt_sql}) AS t
            ON c.sample_id = t.sample_id
        """
    )

    # Core structural & numeric integrity checks.
    stats = con.execute(
        """
        SELECT
            COUNT(*) AS n_rows,
            COUNT(DISTINCT sample_id) AS n_distinct_samples,
            COUNT(DISTINCT journey_id) AS n_distinct_journeys,
            COUNT(DISTINCT journey_id_raw) AS n_distinct_journeys_raw,
            COUNT(DISTINCT (journey_id, journey_id_raw)) AS n_distinct_journey_pairs,
            SUM(CASE WHEN sample_id IS NULL OR journey_id IS NULL OR journey_id_raw IS NULL THEN 1 ELSE 0 END) AS null_ids,
            SUM(CASE WHEN current_delay_min IS NULL OR isnan(current_delay_min) OR isinf(current_delay_min) THEN 1 ELSE 0 END) AS bad_delay,
            SUM(CASE WHEN scheduled_segment_duration_min IS NULL OR isnan(scheduled_segment_duration_min) OR isinf(scheduled_segment_duration_min) OR scheduled_segment_duration_min < 0 THEN 1 ELSE 0 END) AS bad_dur,
            SUM(CASE WHEN target_arrival_delay_min IS NULL OR isnan(target_arrival_delay_min) OR isinf(target_arrival_delay_min) THEN 1 ELSE 0 END) AS bad_target,
            SUM(CASE WHEN r IS NULL OR isnan(r) OR isinf(r) THEN 1 ELSE 0 END) AS bad_r
        FROM aligned_raw
        """
    ).fetchone()
    (
        n_rows,
        n_distinct_samples,
        n_distinct_journeys,
        n_distinct_journeys_raw,
        n_distinct_journey_pairs,
        null_ids,
        bad_delay,
        bad_dur,
        bad_target,
        bad_r,
    ) = [int(x) for x in stats]

    if n_rows == 0:
        raise RoleBError(f"Phase {phase}: aligned training table has 0 rows.")
    if null_ids > 0:
        raise RoleBError(f"Phase {phase}: found {null_ids} rows with null sample_id/journey_id.")
    if n_rows != n_distinct_samples:
        raise RoleBError(
            f"Phase {phase}: duplicate sample_id after context/target join "
            f"(rows={n_rows}, distinct={n_distinct_samples})."
        )
    if has_membership and n_rows != selected_count:
        raise RoleBError(
            f"Phase {phase}: aligned rows ({n_rows}) != Agent A selected membership count ({selected_count}). "
            "Some cohort sample_ids were missing from context or targets."
        )
    if verify_string_bijection and not (
        n_distinct_journeys == n_distinct_journeys_raw == n_distinct_journey_pairs
    ):
        raise RoleBError(
            f"Phase {phase}: non-bijective journey_id decoding: "
            f"int={n_distinct_journeys}, raw={n_distinct_journeys_raw}, pairs={n_distinct_journey_pairs}."
        )
    if bad_delay > 0 or bad_dur > 0 or bad_target > 0 or bad_r > 0:
        raise RoleBError(
            f"Phase {phase}: invalid numeric values detected: "
            f"bad_delay={bad_delay}, bad_dur={bad_dur}, bad_target={bad_target}, bad_r={bad_r}."
        )

    if has_ctx_dest_id and has_tgt_dest_id:
        dest_mismatch = int(
            con.execute(
                "SELECT COUNT(*) FROM aligned_raw "
                "WHERE ctx_destination_event_id IS NULL OR tgt_destination_event_id IS NULL "
                "OR ctx_destination_event_id != tgt_destination_event_id"
            ).fetchone()[0]
        )
        if dest_mismatch > 0:
            raise RoleBError(
                f"Phase {phase}: destination_event_id mismatch between context and targets on {dest_mismatch} rows."
            )

    if has_target_change:
        max_resid_diff = float(
            con.execute(
                "SELECT COALESCE(MAX(ABS(source_target_delay_change_min - r)), 0.0) FROM aligned_raw"
            ).fetchone()[0]
        )
        if not math.isfinite(max_resid_diff) or max_resid_diff > RESIDUAL_ABS_TOL_MIN:
            raise RoleBError(
                f"Phase {phase}: source target_delay_change_min disagrees with "
                f"target_arrival_delay_min - current_delay_min (max_abs_diff={max_resid_diff:.3e} > {RESIDUAL_ABS_TOL_MIN})."
            )

    if has_delay_bucket:
        bad_db = int(
            con.execute(
                "SELECT COUNT(*) FROM aligned_raw "
                "WHERE source_delay_bucket IS NULL OR source_delay_bucket != delay_bucket"
            ).fetchone()[0]
        )
        if bad_db > 0:
            raise RoleBError(
                f"Phase {phase}: source delay_bucket disagrees with canonical DELAY_EDGES on {bad_db} rows."
            )

    if has_duration_bucket:
        bad_ub = int(
            con.execute(
                "SELECT COUNT(*) FROM aligned_raw "
                "WHERE source_duration_bucket IS NULL OR source_duration_bucket != duration_bucket"
            ).fetchone()[0]
        )
        if bad_ub > 0:
            raise RoleBError(
                f"Phase {phase}: source duration_bucket disagrees with canonical DURATION_EDGES on {bad_ub} rows."
            )

    # Verify timestamp bounds and valid chronology whenever timestamps are available.
    obs_min_pred: str | None = None
    obs_max_pred: str | None = None
    obs_min_rep: str | None = None
    obs_max_rep: str | None = None
    if has_pred_ts and has_rep_ts:
        ts_stats = con.execute(
            """
            SELECT
                SUM(CASE WHEN prediction_timestamp_ist IS NULL OR destination_reported_at_ist IS NULL THEN 1 ELSE 0 END) AS null_ts,
                SUM(CASE WHEN destination_reported_at_ist < prediction_timestamp_ist THEN 1 ELSE 0 END) AS inverted_ts,
                MIN(prediction_timestamp_ist),
                MAX(prediction_timestamp_ist),
                MIN(destination_reported_at_ist),
                MAX(destination_reported_at_ist)
            FROM aligned_raw
            """
        ).fetchone()
        null_ts, inverted_ts = int(ts_stats[0]), int(ts_stats[1])
        if null_ts > 0:
            raise RoleBError(f"Phase {phase}: {null_ts} rows have null timestamps.")
        if inverted_ts > 0:
            raise RoleBError(
                f"Phase {phase}: {inverted_ts} rows have destination_reported_at_ist < prediction_timestamp_ist."
            )
        obs_min_pred = str(ts_stats[2])
        obs_max_pred = str(ts_stats[3])
        obs_min_rep = str(ts_stats[4])
        obs_max_rep = str(ts_stats[5])

        if fit_start_inclusive_ist is not None:
            start_ts = parse_ist_timestamp(fit_start_inclusive_ist, field_name="fit_start_inclusive_ist")
            before_start = int(
                con.execute(
                    f"SELECT COUNT(*) FROM aligned_raw WHERE prediction_timestamp_ist < TIMESTAMPTZ {_sql_quote(start_ts.isoformat())}"
                ).fetchone()[0]
            )
            if before_start > 0:
                raise RoleBError(
                    f"Phase {phase}: {before_start} rows have prediction_timestamp_ist < {start_ts.isoformat()}."
                )
        if fit_end_exclusive_ist is not None:
            end_ts = parse_ist_timestamp(fit_end_exclusive_ist, field_name="fit_end_exclusive_ist")
            at_or_after_end = int(
                con.execute(
                    f"SELECT COUNT(*) FROM aligned_raw "
                    f"WHERE destination_reported_at_ist >= TIMESTAMPTZ {_sql_quote(end_ts.isoformat())} "
                    f"OR prediction_timestamp_ist >= TIMESTAMPTZ {_sql_quote(end_ts.isoformat())}"
                ).fetchone()[0]
            )
            if at_or_after_end > 0:
                raise RoleBError(
                    f"Phase {phase}: {at_or_after_end} rows violate strict label availability before {end_ts.isoformat()}."
                )

    # Check against Stage A declared counts.
    if spec.expected_rows is not None and n_rows != spec.expected_rows:
        raise RoleBError(
            f"Phase {phase}: aligned rows ({n_rows}) != Agent A expected rows ({spec.expected_rows})."
        )
    if spec.expected_journeys is not None and n_distinct_journeys != spec.expected_journeys:
        raise RoleBError(
            f"Phase {phase}: distinct journeys ({n_distinct_journeys}) != "
            f"Agent A expected journeys ({spec.expected_journeys})."
        )

    # Compute deterministic sorted membership digests (int64 little-endian SHA-256 + string SHA-256).
    sample_id_arr = con.execute("SELECT sample_id FROM aligned_raw ORDER BY sample_id ASC").fetchnumpy()["sample_id"]
    journey_id_arr = con.execute(
        "SELECT DISTINCT journey_id FROM aligned_raw ORDER BY journey_id ASC"
    ).fetchnumpy()["journey_id"]
    journey_str_rows = con.execute(
        "SELECT DISTINCT journey_id_raw FROM aligned_raw ORDER BY journey_id_raw ASC"
    ).fetchall()
    sample_id_sha = sha256_sorted_int64(sample_id_arr)
    journey_id_sha = sha256_sorted_int64(journey_id_arr)
    journey_str_sha = sha256_sorted_strings([str(r[0]) for r in journey_str_rows])

    if spec.expected_sample_id_sha256 is not None and sample_id_sha != spec.expected_sample_id_sha256:
        raise RoleBError(
            f"Phase {phase}: sample_id membership digest mismatch: "
            f"computed={sample_id_sha}, Agent A declared={spec.expected_sample_id_sha256}."
        )
    if spec.expected_journey_id_sha256 is not None and journey_id_sha != spec.expected_journey_id_sha256:
        raise RoleBError(
            f"Phase {phase}: journey_key int64 membership digest mismatch: "
            f"computed={journey_id_sha}, Agent A declared={spec.expected_journey_id_sha256}."
        )
    if spec.expected_journey_str_sha256 is not None and journey_str_sha != spec.expected_journey_str_sha256:
        raise RoleBError(
            f"Phase {phase}: journey_id string membership digest mismatch: "
            f"computed={journey_str_sha}, Agent A declared={spec.expected_journey_str_sha256}."
        )

    # Materialize lean canonical `aligned_train` view/table for L1..L5 aggregation and drop wide raw table.
    con.execute(
        """
        CREATE TABLE aligned_train AS
        SELECT
            sample_id,
            journey_id,
            train_no,
            train_type_normalized,
            current_station_code,
            destination_station_code,
            delay_bucket,
            duration_bucket,
            r
        FROM aligned_raw
        """
    )
    con.execute("DROP TABLE aligned_raw")

    return {
        "source_mode": source_mode,
        "training_rows": n_rows,
        "distinct_journeys": n_distinct_journeys,
        "sample_id_sha256": sample_id_sha,
        "journey_id_sha256": journey_id_sha,
        "observed_min_prediction_timestamp_ist": obs_min_pred,
        "observed_max_prediction_timestamp_ist": obs_max_pred,
        "observed_min_destination_reported_at_ist": obs_min_rep,
        "observed_max_destination_reported_at_ist": obs_max_rep,
        "source_file_count": len(ctx_files),
    }


def _collect_null_key_exclusions(
    con: duckdb.DuckDBPyConnection,
    total_rows: int,
) -> dict[str, dict[str, Any]]:
    exclusions: dict[str, dict[str, Any]] = {}
    for level in LEVELS:
        keys = KEYS[level]
        predicate = _key_present_predicate(keys)
        usable_rows = int(
            con.execute(f"SELECT COUNT(*) FROM aligned_train WHERE {predicate}").fetchone()[0]
        )
        excluded_rows = total_rows - usable_rows
        by_field: dict[str, int] = {}
        for col in keys:
            if col in CATEGORICAL_KEY_FIELDS:
                missing = int(
                    con.execute(
                        f'SELECT COUNT(*) FROM aligned_train '
                        f'WHERE "{col}" IS NULL OR length(trim("{col}")) = 0'
                    ).fetchone()[0]
                )
            else:
                missing = int(
                    con.execute(f'SELECT COUNT(*) FROM aligned_train WHERE "{col}" IS NULL').fetchone()[0]
                )
            by_field[col] = missing
        exclusions[level] = {
            "usable_rows": usable_rows,
            "excluded_rows": excluded_rows,
            "missing_by_field": by_field,
        }
    return exclusions


def _aggregate_level_to_parquet(
    con: duckdb.DuckDBPyConnection,
    level: str,
    dest_path: Path,
) -> None:
    """Canonical DuckDB aggregation matching models/historical/training/fit.py."""
    keys = KEYS[level]
    predicate = _key_present_predicate(keys)
    select_keys = ", ".join(_select_cast_expression(col) for col in keys)
    group_cols = ", ".join(f'"{col}"' for col in keys)
    order_cols = ", ".join(f'"{col}" ASC' for col in keys)

    query = f"""
        COPY (
            SELECT
                {select_keys},
                CAST(COUNT(*) AS BIGINT) AS sample_count,
                CAST(COUNT(DISTINCT journey_id) AS BIGINT) AS journey_count,
                CAST(quantile_cont(r, 0.50) AS DOUBLE) AS median_change,
                CAST(avg(r) AS DOUBLE) AS mean_change,
                CAST(quantile_cont(r, 0.25) AS DOUBLE) AS q25,
                CAST(quantile_cont(r, 0.75) AS DOUBLE) AS q75
            FROM aligned_train
            WHERE {predicate}
            GROUP BY {group_cols}
            ORDER BY {order_cols}
        ) TO {_sql_quote(dest_path.resolve().as_posix())}
        (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 100000)
    """
    con.execute(query)


def _independent_recompute_spotcheck(
    con: duckdb.DuckDBPyConnection,
    staged_dir: Path,
    *,
    max_groups_per_level: int = 8,
    abs_tol: float = 1e-11,
) -> dict[str, Any]:
    """Independently recompute group statistics in NumPy/Python across every level L1..L5.

    Selects deterministic groups spanning:
      - even-sized sample_count groups (tests continuous linear interpolation)
      - groups with duplicate journey contributions (sample_count > journey_count)
      - singleton groups (journey_count == 1)
      - highest-support group
      - first and last lexicographic key groups
    """
    report: dict[str, Any] = {"abs_tol": abs_tol, "levels": {}, "all_passed": True}

    for level in LEVELS:
        key_cols = list(KEYS[level])
        table_df = pq.read_table(staged_dir / f"{level}.parquet").to_pandas()
        if len(table_df) == 0:
            report["levels"][level] = {"groups_checked": 0, "max_abs_diff": 0.0, "passed": True}
            continue

        selected_indices: list[int] = []

        def _add_first(mask: np.ndarray) -> None:
            hits = np.flatnonzero(mask)
            if hits.size > 0:
                idx = int(hits[0])
                if idx not in selected_indices:
                    selected_indices.append(idx)

        sc = table_df["sample_count"].to_numpy(dtype=np.int64)
        jc = table_df["journey_count"].to_numpy(dtype=np.int64)

        _add_first(np.arange(len(table_df)) == 0)
        _add_first(np.arange(len(table_df)) == len(table_df) - 1)
        _add_first((sc % 2 == 0) & (sc >= 2))
        _add_first((sc % 2 == 1) & (sc >= 3))
        _add_first(sc > jc)
        _add_first(jc == 1)
        _add_first(sc == sc.max())
        # Fill up to max_groups_per_level deterministically if room remains
        for idx in range(len(table_df)):
            if len(selected_indices) >= max_groups_per_level:
                break
            if idx not in selected_indices:
                selected_indices.append(idx)

        max_diff = 0.0
        checked_details: list[dict[str, Any]] = []
        for idx in selected_indices:
            row = table_df.iloc[idx]
            where_parts = []
            for col in key_cols:
                val = row[col]
                if col in CATEGORICAL_KEY_FIELDS:
                    where_parts.append(f'"{col}" = {_sql_quote(str(val))}')
                else:
                    where_parts.append(f'"{col}" = {int(val)}')
            where_sql = " AND ".join(where_parts)
            raw_rows = con.execute(
                f"SELECT journey_id, r FROM aligned_train WHERE {where_sql}"
            ).fetchall()
            r_vals = np.array([float(x[1]) for x in raw_rows], dtype=np.float64)
            j_vals = {int(x[0]) for x in raw_rows}

            exp_sc = int(r_vals.size)
            exp_jc = int(len(j_vals))
            exp_med = float(np.quantile(r_vals, 0.50, method="linear"))
            exp_mean = float(np.mean(r_vals))
            exp_q25 = float(np.quantile(r_vals, 0.25, method="linear"))
            exp_q75 = float(np.quantile(r_vals, 0.75, method="linear"))

            if exp_sc != int(row["sample_count"]) or exp_jc != int(row["journey_count"]):
                raise RoleBError(
                    f"Independent recomputation count mismatch at {level} row {idx}: "
                    f"parquet=({int(row['sample_count'])}, {int(row['journey_count'])}), "
                    f"recomputed=({exp_sc}, {exp_jc})."
                )
            diffs = [
                abs(exp_med - float(row["median_change"])),
                abs(exp_mean - float(row["mean_change"])),
                abs(exp_q25 - float(row["q25"])),
                abs(exp_q75 - float(row["q75"])),
            ]
            local_max = max(diffs)
            max_diff = max(max_diff, local_max)
            if local_max > abs_tol:
                raise RoleBError(
                    f"Independent recomputation stat mismatch at {level} row {idx}: "
                    f"max_abs_diff={local_max:.3e} > {abs_tol}."
                )
            checked_details.append(
                {
                    "sample_count": exp_sc,
                    "journey_count": exp_jc,
                    "even_sized": bool(exp_sc % 2 == 0),
                    "duplicate_journey_rows": bool(exp_sc > exp_jc),
                    "max_abs_diff": local_max,
                }
            )

        report["levels"][level] = {
            "groups_checked": len(selected_indices),
            "even_sized_checked": sum(1 for d in checked_details if d["even_sized"]),
            "dup_journey_checked": sum(1 for d in checked_details if d["duplicate_journey_rows"]),
            "max_abs_diff": max_diff,
            "passed": True,
        }
    return report


def _reference_h4_formula(
    level_stats: Mapping[str, tuple[int, float] | None],
    *,
    current_delay_min: float,
    min_support: int = FROZEN_MIN_SUPPORT,
    k: float = FROZEN_K,
) -> tuple[float, float, str, int, str, bool]:
    """Independent scalar reference implementation of canonical H4 shrinkage."""
    correction = 0.0
    used: list[str] = []
    selected_jc = 0
    for level in ("L5", "L4", "L3", "L2", "L1"):
        stat = level_stats.get(level)
        if stat is None:
            continue
        n_j, m_val = stat
        if n_j < min_support:
            continue
        correction = (n_j * m_val + k * correction) / (n_j + k)
        used.append(level)
        selected_jc = n_j
    selected_level = used[-1] if used else "baseline"
    baseline_fallback = len(used) == 0
    return (
        float(correction),
        float(current_delay_min + correction),
        selected_level,
        int(selected_jc),
        ",".join(used),
        baseline_fallback,
    )


class H4CandidatePredictor:
    """Verified batch and single-row H4_s1_k10 predictor wrapper for Stage C and audits.

    Wraps canonical `HistoricalPredictor` with:
      - Cryptographic verification of `approved_manifest_sha256` before and after load
      - Verification of `manifest["training_rows"]` (enforcing original 3,108,366 row gate
        when `approved_manifest_sha256 == ORIGINAL_H4_MANIFEST_SHA256`, or verifying the
        declared candidate training_rows & dataset_id for fresh fits)
      - Explicit frozen H4_s1_k10 settings (`variant="H4"`, `min_support=1`, `k=10.0`) by default
    """

    def __init__(
        self,
        model_dir: str | Path,
        *,
        approved_manifest_sha256: str,
        expected_dataset_id: str | None = None,
        expected_training_rows: int | None = None,
    ) -> None:
        self._model_dir = assert_path_permitted(Path(model_dir)).resolve()
        manifest_path = self._model_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Model manifest not found: {manifest_path}")

        actual_sha = sha256_file(manifest_path).lower()
        if actual_sha != approved_manifest_sha256.lower():
            raise RoleBError(
                f"Manifest SHA-256 mismatch for {self._model_dir}: "
                f"expected {approved_manifest_sha256.lower()}, got {actual_sha}."
            )

        is_original = actual_sha == ORIGINAL_H4_MANIFEST_SHA256
        validate_published_model_dir(self._model_dir)
        self._predictor = HistoricalPredictor(
            model_dir=self._model_dir,
            require_production_training_rows=is_original,
        )
        if self._predictor.model_identity.lower() != approved_manifest_sha256.lower():
            raise RoleBError(
                f"Loaded HistoricalPredictor identity {self._predictor.model_identity} != "
                f"{approved_manifest_sha256}."
            )

        manifest = self._predictor.manifest
        if expected_training_rows is not None and int(manifest["training_rows"]) != int(
            expected_training_rows
        ):
            raise RoleBError(
                f"Manifest training_rows={manifest['training_rows']} != expected {expected_training_rows}."
            )
        if expected_dataset_id is not None:
            actual_ds = manifest.get("dataset_id") or manifest.get("adapter_metadata", {}).get(
                "dataset_id"
            )
            if actual_ds != expected_dataset_id:
                raise RoleBError(
                    f"Manifest dataset_id={actual_ds!r} != expected {expected_dataset_id!r}."
                )

        self._is_original = is_original

    @property
    def model_dir(self) -> Path:
        return self._model_dir

    @property
    def model_identity(self) -> str:
        return self._predictor.model_identity

    @property
    def manifest(self) -> dict[str, Any]:
        return self._predictor.manifest

    @property
    def table_row_counts(self) -> dict[str, int]:
        return self._predictor.table_row_counts

    @property
    def is_original_december_h4(self) -> bool:
        return self._is_original

    def lookup_batch(self, features: pd.DataFrame) -> pd.DataFrame:
        return self._predictor.lookup_batch(features)

    def predict_from_lookups(
        self,
        lookups: pd.DataFrame,
        *,
        variant: str = FROZEN_VARIANT,
        min_support: int = FROZEN_MIN_SUPPORT,
        k: float = FROZEN_K,
    ) -> pd.DataFrame:
        return self._predictor.predict_from_lookups(
            lookups, variant=variant, min_support=min_support, k=k
        )

    def predict_batch(
        self,
        features: pd.DataFrame,
        *,
        variant: str = FROZEN_VARIANT,
        min_support: int = FROZEN_MIN_SUPPORT,
        k: float = FROZEN_K,
    ) -> pd.DataFrame:
        """Predict batch using frozen H4_s1_k10 settings explicitly."""
        return self._predictor.predict_batch(
            features, variant=variant, min_support=min_support, k=k
        )

    def predict_one(
        self,
        record: Mapping[str, Any] | pd.Series | pd.DataFrame,
        *,
        variant: str = FROZEN_VARIANT,
        min_support: int = FROZEN_MIN_SUPPORT,
        k: float = FROZEN_K,
    ) -> dict[str, Any]:
        """Predict single record using frozen H4_s1_k10 settings explicitly."""
        return self._predictor.predict_one(
            record, variant=variant, min_support=min_support, k=k
        )


def load_candidate_predictor(
    model_dir: str | Path,
    *,
    approved_manifest_sha256: str,
    expected_dataset_id: str | None = None,
    expected_training_rows: int | None = None,
) -> H4CandidatePredictor:
    """Convenience entrypoint for Stage C and Stage D to load verified F1, F2, or FINAL models."""
    return H4CandidatePredictor(
        model_dir=model_dir,
        approved_manifest_sha256=approved_manifest_sha256,
        expected_dataset_id=expected_dataset_id,
        expected_training_rows=expected_training_rows,
    )


def _run_reload_probe_parity(
    output_dir: Path,
    *,
    approved_manifest_sha256: str,
    expected_dataset_id: str,
    expected_training_rows: int,
    abs_tol: float = 1e-11,
) -> dict[str, Any]:
    """Reload published model and verify batch vs single vs independent H4 formula parity on probes."""
    predictor = load_candidate_predictor(
        output_dir,
        approved_manifest_sha256=approved_manifest_sha256,
        expected_dataset_id=expected_dataset_id,
        expected_training_rows=expected_training_rows,
    )

    # Construct deterministic feature probes:
    # 1. Exact hit at L1 (pulled from first row of L1.parquet if non-empty)
    # 2. Missing train_no (disables L1 & L2, tests L3/L4/L5 path)
    # 3. Missing train_type_normalized & stations (tests L5-only path)
    # 4. Unseen synthetic keys with extreme delay/duration to exercise fallback or L5
    l1_df = pq.read_table(output_dir / "L1.parquet").to_pandas()
    l4_df = pq.read_table(output_dir / "L4.parquet").to_pandas()
    l5_df = pq.read_table(output_dir / "L5.parquet").to_pandas()

    def _representative_delay(bucket: int) -> float:
        reps = (-5.0, 0.0, 15.0, 30.0, 60.0, 120.0, 240.0)
        return reps[min(max(int(bucket), 0), len(reps) - 1)]

    def _representative_duration(bucket: int) -> float:
        reps = (10.0, 30.0, 60.0, 120.0, 240.0, 480.0)
        return reps[min(max(int(bucket), 0), len(reps) - 1)]

    probes: list[dict[str, Any]] = []
    if len(l1_df) > 0:
        r0 = l1_df.iloc[0]
        d0 = _representative_delay(int(r0["delay_bucket"]))
        dur0 = _representative_duration(int(l5_df.iloc[0]["duration_bucket"])) if len(l5_df) > 0 else 45.0
        tt0 = str(l4_df.iloc[0]["train_type_normalized"]) if len(l4_df) > 0 else "EXP"
        probes.append(
            {
                "sample_id": 900_000_000_001,
                "journey_id": 900_000,
                "trigger_id": 900_000_000,
                "destination_event_id": 900_000_001,
                "train_no": str(r0["train_no"]),
                "train_type_normalized": tt0,
                "current_station_code": str(r0["current_station_code"]),
                "destination_station_code": str(r0["destination_station_code"]),
                "current_delay_min": d0,
                "scheduled_segment_duration_min": dur0,
                "current_zone": "NR",
                "destination_zone": "NR",
            }
        )
        # Same stations/delay but null train_no (L1/L2 skipped, L3/L4/L5 active)
        probes.append(
            {
                "sample_id": 900_000_000_002,
                "journey_id": 900_001,
                "trigger_id": 900_001_000,
                "destination_event_id": 900_001_001,
                "train_no": None,
                "train_type_normalized": tt0,
                "current_station_code": str(r0["current_station_code"]),
                "destination_station_code": str(r0["destination_station_code"]),
                "current_delay_min": d0,
                "scheduled_segment_duration_min": dur0,
                "current_zone": "NR",
                "destination_zone": "NR",
            }
        )
    # Probe 3: all categorical keys null -> only L5 eligible (if bucket exists)
    d_l5 = _representative_delay(int(l5_df.iloc[0]["delay_bucket"])) if len(l5_df) > 0 else 15.0
    u_l5 = _representative_duration(int(l5_df.iloc[0]["duration_bucket"])) if len(l5_df) > 0 else 60.0
    probes.append(
        {
            "sample_id": 900_000_000_003,
            "journey_id": 900_002,
            "trigger_id": 900_002_000,
            "destination_event_id": 900_002_001,
            "train_no": None,
            "train_type_normalized": None,
            "current_station_code": None,
            "destination_station_code": None,
            "current_delay_min": d_l5,
            "scheduled_segment_duration_min": u_l5,
            "current_zone": None,
            "destination_zone": None,
        }
    )
    # Probe 4: unseen train/stations + exact boundary values (delay=60.0, dur=240.0)
    probes.append(
        {
            "sample_id": 900_000_000_004,
            "journey_id": 900_003,
            "trigger_id": 900_003_000,
            "destination_event_id": 900_003_001,
            "train_no": "__UNSEEN_TRAIN_99999__",
            "train_type_normalized": "__UNSEEN_TYPE__",
            "current_station_code": "__UNSEEN_A__",
            "destination_station_code": "__UNSEEN_B__",
            "current_delay_min": 60.0,
            "scheduled_segment_duration_min": 240.0,
            "current_zone": "NR",
            "destination_zone": "WR",
        }
    )

    probe_df = pd.DataFrame(probes)
    probe_df["delay_bucket"] = get_delay_buckets(probe_df["current_delay_min"])
    probe_df["duration_bucket"] = get_duration_buckets(probe_df["scheduled_segment_duration_min"])
    for col in ("train_no", "train_type_normalized", "current_station_code", "destination_station_code", "current_zone", "destination_zone"):
        probe_df[col] = probe_df[col].astype("string")
    probe_df = probe_df[list(FEATURE_COLUMNS)]

    lookups = predictor.lookup_batch(probe_df)
    batch_preds = predictor.predict_batch(
        probe_df, variant=FROZEN_VARIANT, min_support=FROZEN_MIN_SUPPORT, k=FROZEN_K
    )

    max_batch_vs_single = 0.0
    max_batch_vs_formula = 0.0
    for i in range(len(probe_df)):
        row_dict = {
            c: (None if pd.isna(probe_df.iloc[i][c]) else probe_df.iloc[i][c])
            for c in FEATURE_COLUMNS
        }
        # Convert numpy scalars to native python scalars for predict_one
        for id_c in ("sample_id", "journey_id", "trigger_id", "destination_event_id"):
            row_dict[id_c] = int(row_dict[id_c])
        row_dict["delay_bucket"] = int(row_dict["delay_bucket"])
        row_dict["duration_bucket"] = int(row_dict["duration_bucket"])
        row_dict["current_delay_min"] = float(row_dict["current_delay_min"])
        row_dict["scheduled_segment_duration_min"] = float(row_dict["scheduled_segment_duration_min"])

        single_pred = predictor.predict_one(
            row_dict, variant=FROZEN_VARIANT, min_support=FROZEN_MIN_SUPPORT, k=FROZEN_K
        )
        b_row = batch_preds.iloc[i]
        l_row = lookups.iloc[i]

        level_stats: dict[str, tuple[int, float] | None] = {}
        for lvl in LEVELS:
            jc = int(l_row[f"{lvl}_journey_count"])
            mc = float(l_row[f"{lvl}_median_change"])
            level_stats[lvl] = (jc, mc) if jc > 0 and math.isfinite(mc) else None

        f_chg, f_del, f_lvl, f_jc, f_used, f_fb = _reference_h4_formula(
            level_stats,
            current_delay_min=float(row_dict["current_delay_min"]),
            min_support=FROZEN_MIN_SUPPORT,
            k=FROZEN_K,
        )

        diff_single = max(
            abs(float(b_row["predicted_change_min"]) - float(single_pred["predicted_change_min"])),
            abs(float(b_row["predicted_delay_min"]) - float(single_pred["predicted_delay_min"])),
        )
        diff_formula = max(
            abs(float(b_row["predicted_change_min"]) - f_chg),
            abs(float(b_row["predicted_delay_min"]) - f_del),
        )
        max_batch_vs_single = max(max_batch_vs_single, diff_single)
        max_batch_vs_formula = max(max_batch_vs_formula, diff_formula)

        if (
            diff_single > abs_tol
            or diff_formula > abs_tol
            or str(b_row["selected_level"]) != str(single_pred["selected_level"])
            or str(b_row["selected_level"]) != f_lvl
            or int(b_row["selected_journey_count"]) != f_jc
            or str(b_row["levels_used"]) != f_used
            or bool(b_row["baseline_fallback"]) != f_fb
        ):
            raise RoleBError(
                f"Reload probe parity failure at probe {i}: "
                f"batch={b_row.to_dict()}, single={single_pred}, formula={(f_chg, f_del, f_lvl, f_jc, f_used, f_fb)}"
            )

    return {
        "probes_checked": len(probe_df),
        "max_abs_diff_batch_vs_single": max_batch_vs_single,
        "max_abs_diff_batch_vs_formula": max_batch_vs_formula,
        "passed": True,
    }


def _check_existing_candidate_immutable(
    output_dir: Path,
    staged_dir: Path,
    staged_manifest_bytes: bytes,
) -> bool:
    """Return True if output_dir already holds an identical verified model; raise on conflict."""
    if not output_dir.exists():
        return False

    existing_entries = sorted(p.name for p in output_dir.iterdir())
    if not existing_entries:
        return False

    expected_entries = sorted(ARTIFACT_FILENAMES)
    if existing_entries != expected_entries:
        raise FileExistsError(
            f"Refusing to overwrite conflicting non-empty output_dir {output_dir}: "
            f"found {existing_entries}, expected {expected_entries}."
        )

    existing_manifest_bytes = (output_dir / "manifest.json").read_bytes()
    if existing_manifest_bytes != staged_manifest_bytes:
        raise FileExistsError(
            f"Refusing to overwrite existing candidate at {output_dir}: "
            f"existing manifest SHA-256={sha256_bytes(existing_manifest_bytes)} != "
            f"new manifest SHA-256={sha256_bytes(staged_manifest_bytes)}."
        )

    for level in LEVELS:
        if sha256_file(output_dir / f"{level}.parquet") != sha256_file(staged_dir / f"{level}.parquet"):
            raise FileExistsError(
                f"Refusing to overwrite conflicting {level}.parquet at {output_dir}."
            )

    validate_published_model_dir(output_dir)
    return True


def fit_h4_candidate(
    *,
    phase: str,
    cohort_spec: CohortPhaseSpec,
    output_dir: Path,
    v22_release_root: Path | None = None,
    upstream_hashes: Mapping[str, str] | None = None,
    dataset_id: str | None = None,
    model_role: str | None = None,
    fit_start_inclusive_ist: str | None = None,
    fit_end_exclusive_ist: str | None = None,
    scratch_dir: Path | None = None,
    memory_limit: str = DEFAULT_MEMORY_LIMIT,
    threads: int = DEFAULT_THREADS,
    role_local_root: Path | None = None,
) -> CandidateFitResult:
    """Fit, validate, audit, and atomically publish one fresh H4 candidate (F2train or FINAL)."""
    if threads < 1:
        raise RoleBError(f"threads must be >= 1, got {threads}")

    output_dir = assert_path_permitted(Path(output_dir))
    assert_not_original_artifact_path(output_dir)
    assert_within_role_b_local(output_dir, role_local_root=role_local_root)

    phase_defaults = PHASE_WINDOWS_IST.get(phase, {})
    eff_start = (
        fit_start_inclusive_ist
        or cohort_spec.fit_start_inclusive_ist
        or phase_defaults.get("fit_start_inclusive_ist")
    )
    eff_end = (
        fit_end_exclusive_ist
        or cohort_spec.fit_end_exclusive_ist
        or phase_defaults.get("fit_end_exclusive_ist")
    )
    eff_dataset_id = dataset_id or phase_defaults.get("dataset_id") or f"{EXPERIMENT_ID}__{phase}"
    eff_model_role = model_role or phase_defaults.get("model_role") or phase

    started = time.perf_counter()
    peak_rss = _current_rss_mb()

    def _track_rss() -> None:
        nonlocal peak_rss
        cur = _current_rss_mb()
        if cur is not None and (peak_rss is None or cur > peak_rss):
            peak_rss = cur

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staged_dir = Path(
        tempfile.mkdtemp(prefix=f".staging_{output_dir.name}_", dir=output_dir.parent)
    )
    if scratch_dir is not None:
        Path(scratch_dir).mkdir(parents=True, exist_ok=True)
        duckdb_tmp_cm = tempfile.TemporaryDirectory(prefix=f"roleb_{phase}_", dir=Path(scratch_dir))
    else:
        duckdb_tmp_cm = tempfile.TemporaryDirectory(prefix=f"roleb_{phase}_", dir=output_dir.parent)

    reused_existing = False
    try:
        with duckdb_tmp_cm as tmp_root:
            tmp_root_path = Path(tmp_root)
            db_path = tmp_root_path / f"{phase}.duckdb"
            spill_dir = tmp_root_path / "spill"
            spill_dir.mkdir(parents=True, exist_ok=True)

            con = duckdb.connect(database=str(db_path))
            try:
                con.execute(f"PRAGMA memory_limit={_sql_quote(memory_limit)}")
                con.execute(f"PRAGMA threads={int(threads)}")
                con.execute(f"PRAGMA temp_directory={_sql_quote(spill_dir.resolve().as_posix())}")
                con.execute("PRAGMA preserve_insertion_order=false")

                fit_meta = _build_aligned_fit_table(
                    con,
                    phase=phase,
                    spec=cohort_spec,
                    v22_release_root=v22_release_root,
                    fit_start_inclusive_ist=eff_start,
                    fit_end_exclusive_ist=eff_end,
                )
                _track_rss()

                total_rows = int(fit_meta["training_rows"])
                distinct_journeys = int(fit_meta["distinct_journeys"])
                null_key_exclusions = _collect_null_key_exclusions(con, total_rows)

                files_meta: dict[str, dict[str, Any]] = {}
                group_size_summary: dict[str, dict[str, Any]] = {}
                group_counts: dict[str, int] = {}
                file_hashes: dict[str, str] = {}
                file_sizes: dict[str, int] = {}

                for level in LEVELS:
                    table_path = staged_dir / f"{level}.parquet"
                    _aggregate_level_to_parquet(con, level, table_path)
                    _track_rss()

                    usable_rows = null_key_exclusions[level]["usable_rows"]
                    checked = validate_lookup_table_file(
                        table_path,
                        level,
                        expected_usable_rows=usable_rows,
                    )
                    files_meta[level] = {
                        "path": f"{level}.parquet",
                        "rows": checked["rows"],
                        "sha256": checked["sha256"],
                    }
                    group_counts[level] = checked["rows"]
                    file_hashes[f"{level}.parquet"] = checked["sha256"]
                    file_sizes[f"{level}.parquet"] = checked["size_bytes"]
                    group_size_summary[level] = {
                        "groups": checked["rows"],
                        "sum_sample_count": checked["sum_sample_count"],
                        "min_journey_count": checked["min_journey_count"],
                        "median_journey_count": checked["median_journey_count"],
                        "max_journey_count": checked["max_journey_count"],
                        "max_sample_count": checked["max_sample_count"],
                        "singleton_journey_groups": checked["singleton_journey_groups"],
                        "journey_count_ge_3_groups": checked["journey_count_ge_3_groups"],
                        "journey_count_ge_10_groups": checked["journey_count_ge_10_groups"],
                        "size_bytes": checked["size_bytes"],
                    }

                independent_audit = _independent_recompute_spotcheck(con, staged_dir)
                _track_rss()
            finally:
                con.close()

        manifest: dict[str, Any] = {
            "contract_version": HISTORICAL_CONTRACT_VERSION,
            "release": RELEASE_NAME,
            "split": TRAINING_SPLIT,
            "dataset_id": eff_dataset_id,
            "experiment_id": EXPERIMENT_ID,
            "phase": phase,
            "model_role": eff_model_role,
            "frozen_config": {
                "config_id": FROZEN_CONFIG_ID,
                "variant": FROZEN_VARIANT,
                "min_support": FROZEN_MIN_SUPPORT,
                "k": FROZEN_K,
            },
            "training_rows": total_rows,
            "distinct_journeys": distinct_journeys,
            "keys": {level: list(KEYS[level]) for level in LEVELS},
            "delay_edges": list(DELAY_EDGES),
            "duration_edges": list(DURATION_EDGES),
            "files": files_meta,
            "estimator": {
                "point_estimator": "group_median_of_target_delay_change_min",
                "target_definition": "r = target_arrival_delay_min - current_delay_min",
                "residual_abs_tolerance_min": RESIDUAL_ABS_TOL_MIN,
                "quantile_method": "duckdb_quantile_cont_linear_interpolation",
                "quantile_index_formula": "(N - 1) * p",
                "quartiles": {"q25": 0.25, "median_change": 0.50, "q75": 0.75},
                "support_unit": "distinct_journey_id",
                "min_support_applied_at_training": 1,
                "smoothing_applied_at_training": False,
                "outlier_removal_applied_at_training": False,
                "parquet_compression": "ZSTD",
                "row_ordering": "ascending_by_level_keys",
            },
            "window_bounds_ist": {
                "timezone": "Asia/Kolkata",
                "fit_start_inclusive_ist": eff_start,
                "fit_end_exclusive_ist": eff_end,
                "observed_min_prediction_timestamp_ist": fit_meta[
                    "observed_min_prediction_timestamp_ist"
                ],
                "observed_max_prediction_timestamp_ist": fit_meta[
                    "observed_max_prediction_timestamp_ist"
                ],
                "observed_min_destination_reported_at_ist": fit_meta[
                    "observed_min_destination_reported_at_ist"
                ],
                "observed_max_destination_reported_at_ist": fit_meta[
                    "observed_max_destination_reported_at_ist"
                ],
            },
            "cohort_membership": {
                "sample_id_sha256": fit_meta["sample_id_sha256"],
                "journey_id_sha256": fit_meta["journey_id_sha256"],
                "source_mode": fit_meta["source_mode"],
                "source_file_count": fit_meta["source_file_count"],
                "membership_sha256": cohort_spec.membership_sha256,
            },
            "upstream_hashes": dict(sorted((upstream_hashes or {}).items())),
            "runtime_config": {
                "memory_limit": memory_limit,
                "threads": threads,
            },
            "dependencies": dependency_versions(),
            "null_key_exclusions": null_key_exclusions,
            "group_size_summary": group_size_summary,
            "adapter_metadata": {
                "adapter_contract_version": ADAPTER_CONTRACT_VERSION,
                "dataset_id": eff_dataset_id,
                "fixture_mode": False,
                "is_original_december_h4": False,
                "original_h4_manifest_sha256_reference": ORIGINAL_H4_MANIFEST_SHA256,
                "deviations_from_stock_trainer": list(DOCUMENTED_DEVIATIONS),
            },
        }

        manifest_bytes = canonical_json_bytes(manifest)
        staged_manifest_sha = sha256_bytes(manifest_bytes)
        if staged_manifest_sha == ORIGINAL_H4_MANIFEST_SHA256:
            raise RoleBError(
                "Fresh candidate manifest SHA-256 collided with original December H4 manifest SHA-256."
            )

        (staged_dir / "manifest.json").write_bytes(manifest_bytes)
        validate_published_model_dir(staged_dir)

        if _check_existing_candidate_immutable(output_dir, staged_dir, manifest_bytes):
            reused_existing = True
            shutil.rmtree(staged_dir, ignore_errors=True)
        else:
            if output_dir.exists():
                output_dir.rmdir()
            os.replace(staged_dir, output_dir)
            validate_published_model_dir(output_dir)

        manifest_path = output_dir / "manifest.json"
        model_identity = sha256_file(manifest_path)
        file_hashes["manifest.json"] = model_identity
        file_sizes["manifest.json"] = manifest_path.stat().st_size

        reload_parity = _run_reload_probe_parity(
            output_dir,
            approved_manifest_sha256=model_identity,
            expected_dataset_id=eff_dataset_id,
            expected_training_rows=total_rows,
        )
        _track_rss()
    except BaseException:
        if staged_dir.exists():
            shutil.rmtree(staged_dir, ignore_errors=True)
        raise

    total_artifact_bytes = sum((output_dir / name).stat().st_size for name in ARTIFACT_FILENAMES)
    elapsed = time.perf_counter() - started

    return CandidateFitResult(
        phase=phase,
        dataset_id=eff_dataset_id,
        model_role=eff_model_role,
        output_dir=output_dir,
        manifest_path=manifest_path,
        model_identity=model_identity,
        training_rows=total_rows,
        distinct_journeys=distinct_journeys,
        sample_id_sha256=fit_meta["sample_id_sha256"],
        journey_id_sha256=fit_meta["journey_id_sha256"],
        fit_start_inclusive_ist=str(eff_start),
        fit_end_exclusive_ist=str(eff_end),
        observed_min_prediction_timestamp_ist=fit_meta["observed_min_prediction_timestamp_ist"],
        observed_max_prediction_timestamp_ist=fit_meta["observed_max_prediction_timestamp_ist"],
        observed_min_destination_reported_at_ist=fit_meta["observed_min_destination_reported_at_ist"],
        observed_max_destination_reported_at_ist=fit_meta["observed_max_destination_reported_at_ist"],
        group_counts=group_counts,
        null_key_exclusions=null_key_exclusions,
        file_hashes=file_hashes,
        file_sizes=file_sizes,
        total_artifact_bytes=total_artifact_bytes,
        reused_existing=reused_existing,
        runtime_seconds=elapsed,
        peak_rss_mb=peak_rss,
        independent_audit=independent_audit,
        reload_parity=reload_parity,
        manifest=manifest,
    )
