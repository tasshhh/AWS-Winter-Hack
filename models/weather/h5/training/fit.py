"""Fit H5-A and H5-B weather lookup tables (L5W..L1W) using bounded-memory DuckDB.

CLI entrypoint:
    python -m models.weather.h5.training.fit \
        --inputs-dir models/weather/local/inputs/h5_v1 \
        --h4-dir models/historical/artifacts/v1 \
        --output-dir models/weather/local/artifacts/h5_v1
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import logging
import os
import platform
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import psutil
import pyarrow as pa
import pyarrow.parquet as pq

from .contract import (
    CATEGORICAL_KEY_FIELDS,
    CONFIG_NAMES,
    CONFIGS,
    CONTRACT_VERSION,
    DEFAULT_H4_DIR,
    DEFAULT_INPUTS_DIR,
    DEFAULT_OUTPUT_DIR,
    DELAY_EDGES,
    DURATION_EDGES,
    H4_PARITY_MEDIAN_ABS_TOL,
    KEYS,
    LEVELS_ORDER,
    MIN_WEATHER_SUPPORT_AT_INFERENCE,
    RELEASE_NAME,
    RUN_ID,
    SHRINKAGE_K,
    STAGE_NAME,
    UPSTREAM_INPUTS_STAGE,
    canonical_json_bytes,
    sha256_file,
    weather_table_relpath,
)
from .validation import (
    H4ValidationSummary,
    H5TrainingValidationError,
    InputsValidationSummary,
    assert_not_production_artifact_path,
    validate_h4_reference,
    validate_inputs_stage,
    validate_published_artifacts_dir,
    validate_weather_table_file,
)

LOGGER = logging.getLogger(__name__)

DEFAULT_MEMORY_LIMIT = "2GB"
DEFAULT_THREADS = max(1, min(4, os.cpu_count() or 1))
DEFAULT_SPOT_CHECK_SAMPLES = 5


@dataclass(frozen=True)
class FitResult:
    """Summary returned by fit() after verification and atomic publication."""

    output_dir: Path
    manifest_path: Path
    manifest_sha256: str
    reused_existing: bool
    runtime_seconds: float
    peak_rss_mb: float
    total_table_bytes: int
    total_artifact_bytes: int
    h4_parity: dict[str, dict[str, Any]]
    table_stats: dict[str, dict[str, Any]]
    manifest: dict[str, Any]


def _sql_quote(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"


def _sql_file_list(paths: list[Path]) -> str:
    return "[" + ", ".join(_sql_quote(p.resolve().as_posix()) for p in paths) + "]"


def _select_cast_expression(col: str) -> str:
    if col in CATEGORICAL_KEY_FIELDS:
        return f'CAST("{col}" AS VARCHAR) AS "{col}"'
    if col in ("delay_bucket", "duration_bucket"):
        return f'CAST("{col}" AS TINYINT) AS "{col}"'
    raise ValueError(f"Unexpected key column {col!r}")


def _dependency_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "duckdb": duckdb.__version__,
        "pyarrow": pa.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "psutil": psutil.__version__,
    }


def _current_peak_rss_mb() -> float:
    proc = psutil.Process(os.getpid())
    mem = proc.memory_info()
    peak = getattr(mem, "peak_wset", mem.rss)
    return round(float(peak) / (1024.0 * 1024.0), 2)


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _build_aligned_train_table(
    con: duckdb.DuckDBPyConnection,
    inputs_summary: InputsValidationSummary,
) -> None:
    """Create a single disk-backed train join table reused across H4 parity, H5-A, and H5-B."""
    feature_paths = [p.path for p in inputs_summary.feature_partitions]
    label_paths = [p.path for p in inputs_summary.label_partitions]

    features_sql = _sql_file_list(feature_paths)
    labels_sql = _sql_file_list(label_paths)

    con.execute(
        f"""
        CREATE TABLE aligned_train AS
        SELECT
            CAST(f.sample_id AS BIGINT) AS sample_id,
            CAST(f.journey_id AS VARCHAR) AS journey_id,
            CAST(f.train_no AS VARCHAR) AS train_no,
            CAST(f.train_type_normalized AS VARCHAR) AS train_type_normalized,
            CAST(f.current_station_code AS VARCHAR) AS current_station_code,
            CAST(f.destination_station_code AS VARCHAR) AS destination_station_code,
            CAST(f.delay_bucket AS TINYINT) AS delay_bucket,
            CAST(f.duration_bucket AS TINYINT) AS duration_bucket,
            CAST(f.journey_date AS DATE) AS journey_date,
            CAST(f.fog_a AS TINYINT) AS fog_a,
            CAST(f.fog_b AS TINYINT) AS fog_b,
            CAST(l.target_delay_change_min AS DOUBLE) AS r
        FROM read_parquet({features_sql}) AS f
        INNER JOIN read_parquet({labels_sql}) AS l
            ON f.sample_id = l.sample_id
        """
    )

    row_count, distinct_j, distinct_d = con.execute(
        "SELECT COUNT(*), COUNT(DISTINCT journey_id), COUNT(DISTINCT journey_date) FROM aligned_train"
    ).fetchone()
    if int(row_count) != inputs_summary.total_rows:
        raise H5TrainingValidationError(
            f"Aligned DuckDB train join row count={int(row_count)} != validated {inputs_summary.total_rows}."
        )
    if int(distinct_j) != inputs_summary.distinct_journeys:
        raise H5TrainingValidationError(
            f"Aligned DuckDB distinct journeys={int(distinct_j)} != validated {inputs_summary.distinct_journeys}."
        )
    if int(distinct_d) != inputs_summary.distinct_dates:
        raise H5TrainingValidationError(
            f"Aligned DuckDB distinct dates={int(distinct_d)} != validated {inputs_summary.distinct_dates}."
        )


def _compute_ordinary_scratch_and_verify_h4_parity(
    con: duckdb.DuckDBPyConnection,
    h4_summary: H4ValidationSummary,
    scratch_root: Path,
) -> dict[str, dict[str, Any]]:
    """Recompute ordinary L5..L1 in scratch and verify exact parity against frozen H4 tables."""
    parity_report: dict[str, dict[str, Any]] = {}
    ordinary_dir = scratch_root / "ordinary_parity"
    ordinary_dir.mkdir(parents=True, exist_ok=True)

    for level in LEVELS_ORDER:
        keys = KEYS[level]
        select_keys = ", ".join(_select_cast_expression(col) for col in keys)
        group_cols = ", ".join(f'"{col}"' for col in keys)
        order_cols = ", ".join(f'"{col}" ASC' for col in keys)
        join_on = " AND ".join(f'o."{col}" = h."{col}"' for col in keys)

        scratch_parquet = ordinary_dir / f"{level}.parquet"
        table_name = f"ordinary_{level}"

        con.execute(
            f"""
            CREATE TABLE {table_name} AS
            SELECT
                {select_keys},
                CAST(COUNT(*) AS BIGINT) AS sample_count,
                CAST(COUNT(DISTINCT journey_id) AS BIGINT) AS journey_count,
                CAST(COUNT(DISTINCT journey_date) AS BIGINT) AS date_count,
                CAST(quantile_cont(r, 0.50) AS DOUBLE) AS median_change
            FROM aligned_train
            GROUP BY {group_cols}
            ORDER BY {order_cols}
            """
        )
        con.execute(
            f"""
            COPY (SELECT * FROM {table_name} ORDER BY {order_cols})
            TO {_sql_quote(scratch_parquet.resolve().as_posix())}
            (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )

        h4_parquet = _sql_quote(h4_summary.table_paths[level].resolve().as_posix())
        h4_view = f"frozen_h4_{level}"
        con.execute(f"CREATE VIEW {h4_view} AS SELECT * FROM read_parquet({h4_parquet})")

        ord_groups = int(con.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0])
        h4_groups = int(con.execute(f"SELECT COUNT(*) FROM {h4_view}").fetchone()[0])

        missing_in_ord = int(
            con.execute(
                f"""
                SELECT COUNT(*)
                FROM {h4_view} AS h
                ANTI JOIN {table_name} AS o ON {join_on}
                """
            ).fetchone()[0]
        )
        extra_in_ord = int(
            con.execute(
                f"""
                SELECT COUNT(*)
                FROM {table_name} AS o
                ANTI JOIN {h4_view} AS h ON {join_on}
                """
            ).fetchone()[0]
        )

        (
            sample_count_mismatches,
            journey_count_mismatches,
            median_mismatches,
            max_abs_median_diff,
        ) = con.execute(
            f"""
            SELECT
                COALESCE(SUM(CASE WHEN o.sample_count <> h.sample_count THEN 1 ELSE 0 END), 0),
                COALESCE(SUM(CASE WHEN o.journey_count <> h.journey_count THEN 1 ELSE 0 END), 0),
                COALESCE(SUM(CASE WHEN ABS(o.median_change - h.median_change) > {H4_PARITY_MEDIAN_ABS_TOL} THEN 1 ELSE 0 END), 0),
                COALESCE(MAX(ABS(o.median_change - h.median_change)), 0.0)
            FROM {table_name} AS o
            INNER JOIN {h4_view} AS h ON {join_on}
            """
        ).fetchone()

        level_parity = {
            "ordinary_groups": ord_groups,
            "h4_groups": h4_groups,
            "missing_in_recomputed": missing_in_ord,
            "extra_in_recomputed": extra_in_ord,
            "sample_count_mismatches": int(sample_count_mismatches),
            "journey_count_mismatches": int(journey_count_mismatches),
            "median_mismatches_over_tol": int(median_mismatches),
            "max_abs_median_diff": float(max_abs_median_diff),
            "median_abs_tol": H4_PARITY_MEDIAN_ABS_TOL,
            "passed": (
                ord_groups == h4_groups
                and missing_in_ord == 0
                and extra_in_ord == 0
                and int(sample_count_mismatches) == 0
                and int(journey_count_mismatches) == 0
                and int(median_mismatches) == 0
            ),
        }
        parity_report[level] = level_parity

        if not level_parity["passed"]:
            raise H5TrainingValidationError(
                f"H4 parity check FAILED at level {level}: {level_parity}. "
                "Withholding H5 outputs per H5-v1 fail-closed contract."
            )

        LOGGER.info(
            "H4 parity verified at %s: groups=%d, max_abs_median_diff=%.3e",
            level,
            ord_groups,
            float(max_abs_median_diff),
        )

    return parity_report


def _fit_weather_table(
    con: duckdb.DuckDBPyConnection,
    config_name: str,
    level: str,
    dest_path: Path,
) -> None:
    """Aggregate one weather lookup table with exact DuckDB quantile_cont(r, 0.50)."""
    weather_col = CONFIGS[config_name]["weather_column"]
    keys = KEYS[level]
    select_keys = ", ".join(_select_cast_expression(col) for col in keys)
    group_cols = ", ".join([*(f'"{col}"' for col in keys), f'"{weather_col}"'])
    order_cols = ", ".join([*(f'"{col}" ASC' for col in keys), '"weather_bucket" ASC'])

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    con.execute(
        f"""
        COPY (
            SELECT
                {select_keys},
                CAST("{weather_col}" AS TINYINT) AS weather_bucket,
                CAST(COUNT(*) AS BIGINT) AS sample_count,
                CAST(COUNT(DISTINCT journey_id) AS BIGINT) AS journey_count,
                CAST(COUNT(DISTINCT journey_date) AS BIGINT) AS date_count,
                CAST(quantile_cont(r, 0.50) AS DOUBLE) AS median_change
            FROM aligned_train
            WHERE "{weather_col}" IS NOT NULL
            GROUP BY {group_cols}
            ORDER BY {order_cols}
        ) TO {_sql_quote(dest_path.resolve().as_posix())}
        (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 100000)
        """
    )


def _verify_parent_child_consistency(
    con: duckdb.DuckDBPyConnection,
    config_name: str,
    level: str,
    table_path: Path,
    expected_eligible_rows: int,
) -> dict[str, Any]:
    """Verify every weather key has an ordinary parent, row sums match eligible rows, and nw <= n."""
    keys = KEYS[level]
    weather_col = CONFIGS[config_name]["weather_column"]
    join_on = " AND ".join(f'w."{col}" = o."{col}"' for col in keys)
    group_cols = ", ".join(f'"{col}"' for col in keys)
    w_parquet = _sql_quote(table_path.resolve().as_posix())
    ord_table = f"ordinary_{level}"

    orphan_keys = int(
        con.execute(
            f"""
            SELECT COUNT(*)
            FROM read_parquet({w_parquet}) AS w
            ANTI JOIN {ord_table} AS o ON {join_on}
            """
        ).fetchone()[0]
    )
    if orphan_keys > 0:
        raise H5TrainingValidationError(
            f"{config_name}/{level}W: {orphan_keys} weather key(s) do not exist in ordinary parent {level}."
        )

    journey_exceeds_parent = int(
        con.execute(
            f"""
            SELECT COUNT(*)
            FROM read_parquet({w_parquet}) AS w
            INNER JOIN {ord_table} AS o ON {join_on}
            WHERE w.journey_count > o.journey_count
               OR w.sample_count > o.sample_count
               OR w.date_count > o.date_count
            """
        ).fetchone()[0]
    )
    if journey_exceeds_parent > 0:
        raise H5TrainingValidationError(
            f"{config_name}/{level}W: {journey_exceeds_parent} weather group(s) exceed parent counts."
        )

    # Verify per-parent sum of category sample_counts equals eligible rows in that parent.
    parent_row_sum_mismatches = int(
        con.execute(
            f"""
            WITH w_sum AS (
                SELECT {group_cols}, SUM(sample_count) AS w_samples
                FROM read_parquet({w_parquet})
                GROUP BY {group_cols}
            ),
            elig AS (
                SELECT {group_cols}, COUNT(*) AS elig_samples
                FROM aligned_train
                WHERE "{weather_col}" IS NOT NULL
                GROUP BY {group_cols}
            )
            SELECT COUNT(*)
            FROM w_sum AS w
            FULL OUTER JOIN elig AS e
              ON {" AND ".join(f'w."{c}" = e."{c}"' for c in keys)}
            WHERE w.w_samples IS DISTINCT FROM e.elig_samples
            """
        ).fetchone()[0]
    )
    if parent_row_sum_mismatches > 0:
        raise H5TrainingValidationError(
            f"{config_name}/{level}W: {parent_row_sum_mismatches} parent key(s) disagree between "
            "sum of weather category sample_count and eligible train rows."
        )

    # Check total sample sum across categories and parent coverage.
    total_w_samples, distinct_parents = con.execute(
        f"""
        SELECT
            COALESCE(SUM(sample_count), 0),
            COUNT(DISTINCT ({group_cols}))
        FROM read_parquet({w_parquet})
        """
    ).fetchone()
    if int(total_w_samples) != expected_eligible_rows:
        raise H5TrainingValidationError(
            f"{config_name}/{level}W: total weather sample_count={int(total_w_samples)} != "
            f"expected eligible rows={expected_eligible_rows}."
        )

    # Track how often distinct journeys appear in multiple weather categories for the same parent
    # (illustrating why distinct journey counts are not additive across categories).
    non_additive_parents, non_additive_eligible_parents = con.execute(
        f"""
        WITH w_sum AS (
            SELECT {group_cols}, SUM(journey_count) AS sum_nw
            FROM read_parquet({w_parquet})
            GROUP BY {group_cols}
        ),
        elig AS (
            SELECT {group_cols}, COUNT(DISTINCT journey_id) AS elig_n
            FROM aligned_train
            WHERE "{weather_col}" IS NOT NULL
            GROUP BY {group_cols}
        )
        SELECT
            COALESCE(SUM(CASE WHEN w.sum_nw > o.journey_count THEN 1 ELSE 0 END), 0),
            COALESCE(SUM(CASE WHEN w.sum_nw > e.elig_n THEN 1 ELSE 0 END), 0)
        FROM w_sum AS w
        INNER JOIN {ord_table} AS o ON {join_on}
        INNER JOIN elig AS e ON {" AND ".join(f'w."{c}" = e."{c}"' for c in keys)}
        """
    ).fetchone()

    return {
        "orphan_keys": orphan_keys,
        "journey_exceeds_parent": journey_exceeds_parent,
        "parent_row_sum_mismatches": parent_row_sum_mismatches,
        "total_weather_samples": int(total_w_samples),
        "distinct_ordinary_parents_covered": int(distinct_parents),
        "parents_with_sum_nw_gt_parent_n": int(non_additive_parents),
        "parents_with_sum_nw_gt_eligible_parent_n": int(non_additive_eligible_parents),
    }


def _compute_table_diagnostics(
    con: duckdb.DuckDBPyConnection,
    config_name: str,
    level: str,
    table_path: Path,
    checked: dict[str, Any],
    consistency: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute support quantiles, single-date concentration, small-group counts, and fog-clear associations."""
    w_parquet = _sql_quote(table_path.resolve().as_posix())
    keys = KEYS[level]
    join_on = " AND ".join(f'c."{col}" = f."{col}"' for col in keys)

    def _agg_row(where_sql: str, bucket_label: str) -> dict[str, Any]:
        row = con.execute(
            f"""
            SELECT
                COUNT(*) AS groups,
                COALESCE(SUM(sample_count), 0) AS total_samples,
                COALESCE(MIN(journey_count), 0) AS nw_min,
                COALESCE(quantile_cont(journey_count, 0.25), 0.0) AS nw_p25,
                COALESCE(quantile_cont(journey_count, 0.50), 0.0) AS nw_p50,
                COALESCE(quantile_cont(journey_count, 0.75), 0.0) AS nw_p75,
                COALESCE(quantile_cont(journey_count, 0.90), 0.0) AS nw_p90,
                COALESCE(MAX(journey_count), 0) AS nw_max,
                COALESCE(SUM(CASE WHEN journey_count = 1 THEN 1 ELSE 0 END), 0) AS nw_eq_1_groups,
                COALESCE(SUM(CASE WHEN journey_count = 2 THEN 1 ELSE 0 END), 0) AS nw_eq_2_groups,
                COALESCE(SUM(CASE WHEN journey_count >= {MIN_WEATHER_SUPPORT_AT_INFERENCE} THEN 1 ELSE 0 END), 0) AS nw_ge_3_groups,
                COALESCE(SUM(CASE WHEN journey_count >= 10 THEN 1 ELSE 0 END), 0) AS nw_ge_10_groups,
                COALESCE(SUM(CASE WHEN journey_count >= {MIN_WEATHER_SUPPORT_AT_INFERENCE} THEN sample_count ELSE 0 END), 0) AS nw_ge_3_samples,
                COALESCE(SUM(CASE WHEN date_count = 1 THEN 1 ELSE 0 END), 0) AS single_date_groups,
                COALESCE(SUM(CASE WHEN date_count = 1 THEN sample_count ELSE 0 END), 0) AS single_date_samples,
                COALESCE(SUM(CASE WHEN journey_count >= {MIN_WEATHER_SUPPORT_AT_INFERENCE} AND date_count = 1 THEN 1 ELSE 0 END), 0) AS nw_ge_3_single_date_groups,
                COALESCE(SUM(CASE WHEN journey_count >= {MIN_WEATHER_SUPPORT_AT_INFERENCE} AND date_count = 1 THEN sample_count ELSE 0 END), 0) AS nw_ge_3_single_date_samples,
                COALESCE(quantile_cont(date_count, 0.50), 0.0) AS date_count_p50,
                COALESCE(MAX(date_count), 0) AS date_count_max
            FROM read_parquet({w_parquet})
            WHERE {where_sql}
            """
        ).fetchone()
        (
            groups,
            total_samples,
            nw_min,
            nw_p25,
            nw_p50,
            nw_p75,
            nw_p90,
            nw_max,
            nw_1,
            nw_2,
            nw_ge_3,
            nw_ge_10,
            nw_ge_3_samples,
            sd_groups,
            sd_samples,
            nw3_sd_groups,
            nw3_sd_samples,
            dc_p50,
            dc_max,
        ) = row
        groups = int(groups)
        total_samples = int(total_samples)
        nw_ge_3 = int(nw_ge_3)
        nw_ge_3_samples = int(nw_ge_3_samples)
        return {
            "config": config_name,
            "level": level,
            "weather_bucket": bucket_label,
            "table_bytes": checked["bytes"] if bucket_label == "ALL" else "",
            "groups": groups,
            "total_samples": total_samples,
            "nw_min": int(nw_min),
            "nw_p25": round(float(nw_p25), 4),
            "nw_p50": round(float(nw_p50), 4),
            "nw_p75": round(float(nw_p75), 4),
            "nw_p90": round(float(nw_p90), 4),
            "nw_max": int(nw_max),
            "nw_eq_1_groups": int(nw_1),
            "nw_eq_2_groups": int(nw_2),
            "nw_lt_3_groups": int(nw_1) + int(nw_2),
            "nw_ge_3_groups": nw_ge_3,
            "nw_ge_3_group_frac": round(nw_ge_3 / groups, 6) if groups > 0 else 0.0,
            "nw_ge_10_groups": int(nw_ge_10),
            "nw_ge_3_samples": nw_ge_3_samples,
            "nw_ge_3_sample_frac": round(nw_ge_3_samples / total_samples, 6) if total_samples > 0 else 0.0,
            "single_date_groups": int(sd_groups),
            "single_date_group_frac": round(int(sd_groups) / groups, 6) if groups > 0 else 0.0,
            "single_date_samples": int(sd_samples),
            "single_date_sample_frac": round(int(sd_samples) / total_samples, 6) if total_samples > 0 else 0.0,
            "nw_ge_3_single_date_groups": int(nw3_sd_groups),
            "nw_ge_3_single_date_group_frac": round(int(nw3_sd_groups) / nw_ge_3, 6) if nw_ge_3 > 0 else 0.0,
            "nw_ge_3_single_date_samples": int(nw3_sd_samples),
            "nw_ge_3_single_date_sample_frac": round(int(nw3_sd_samples) / nw_ge_3_samples, 6) if nw_ge_3_samples > 0 else 0.0,
            "date_count_p50": round(float(dc_p50), 4),
            "date_count_max": int(dc_max),
        }

    overall = _agg_row("TRUE", "ALL")
    csv_rows: list[dict[str, Any]] = [overall]
    per_bucket: dict[str, dict[str, Any]] = {}
    for wb in CONFIGS[config_name]["allowed_values"]:
        b_row = _agg_row(f"weather_bucket = {int(wb)}", str(wb))
        per_bucket[str(wb)] = b_row
        csv_rows.append(b_row)

    # Paired associations: fitted median differences (fog - clear) in otherwise equal ordinary contexts
    # where BOTH clear (0) and fog bucket have nw >= 3. Marked strictly as observational associations.
    clear_b = int(CONFIGS[config_name]["clear_bucket"])
    paired_associations: dict[str, dict[str, Any]] = {}
    for fog_b in CONFIGS[config_name]["fog_buckets"]:
        pair_row = con.execute(
            f"""
            WITH clear_tbl AS (
                SELECT * FROM read_parquet({w_parquet})
                WHERE weather_bucket = {clear_b} AND journey_count >= {MIN_WEATHER_SUPPORT_AT_INFERENCE}
            ),
            fog_tbl AS (
                SELECT * FROM read_parquet({w_parquet})
                WHERE weather_bucket = {int(fog_b)} AND journey_count >= {MIN_WEATHER_SUPPORT_AT_INFERENCE}
            ),
            paired AS (
                SELECT
                    (f.median_change - c.median_change) AS diff_min,
                    f.sample_count AS fog_samples,
                    c.sample_count AS clear_samples
                FROM clear_tbl AS c
                INNER JOIN fog_tbl AS f ON {join_on}
            )
            SELECT
                COUNT(*) AS paired_contexts,
                COALESCE(SUM(fog_samples), 0) AS paired_fog_samples,
                COALESCE(AVG(diff_min), 0.0) AS mean_diff_min,
                COALESCE(quantile_cont(diff_min, 0.25), 0.0) AS p25_diff_min,
                COALESCE(quantile_cont(diff_min, 0.50), 0.0) AS median_diff_min,
                COALESCE(quantile_cont(diff_min, 0.75), 0.0) AS p75_diff_min,
                COALESCE(SUM(diff_min * fog_samples) / NULLIF(SUM(fog_samples), 0), 0.0) AS fog_sample_weighted_mean_diff_min,
                COALESCE(SUM(CASE WHEN diff_min > 0 THEN 1 ELSE 0 END), 0) AS positive_diff_contexts
            FROM paired
            """
        ).fetchone()
        p_cnt = int(pair_row[0])
        paired_associations[f"bucket_{fog_b}_minus_bucket_{clear_b}"] = {
            "paired_contexts": p_cnt,
            "paired_fog_samples": int(pair_row[1]),
            "mean_diff_min": round(float(pair_row[2]), 6) if p_cnt > 0 else None,
            "p25_diff_min": round(float(pair_row[3]), 6) if p_cnt > 0 else None,
            "median_diff_min": round(float(pair_row[4]), 6) if p_cnt > 0 else None,
            "p75_diff_min": round(float(pair_row[5]), 6) if p_cnt > 0 else None,
            "fog_sample_weighted_mean_diff_min": round(float(pair_row[6]), 6) if p_cnt > 0 else None,
            "positive_diff_frac": round(int(pair_row[7]) / p_cnt, 6) if p_cnt > 0 else None,
        }

    summary = {
        "rows": checked["rows"],
        "bytes": checked["bytes"],
        "sha256": checked["sha256"],
        "overall": overall,
        "per_bucket": per_bucket,
        "consistency": consistency,
        "paired_fog_minus_clear_associations": paired_associations,
    }
    return summary, csv_rows


def _independent_raw_row_spot_check(
    inputs_summary: InputsValidationSummary,
    staged_dir: Path,
    samples_per_table: int = DEFAULT_SPOT_CHECK_SAMPLES,
) -> dict[str, Any]:
    """Independently recompute deterministic sample groups directly from raw train Parquet files."""
    targets: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for cfg in CONFIG_NAMES:
        for level in LEVELS_ORDER:
            t_path = staged_dir / weather_table_relpath(cfg, level)
            tbl = pq.read_table(t_path)
            n = int(tbl.num_rows)
            if n == 0:
                targets[(cfg, level)] = []
                continue
            indices = sorted(
                {
                    int(round(i * (n - 1) / max(1, min(samples_per_table, n) - 1)))
                    for i in range(min(samples_per_table, n))
                }
            )
            keys = KEYS[level]
            selected: list[dict[str, Any]] = []
            for idx in indices:
                key_tuple = tuple(tbl[col][idx].as_py() for col in keys)
                wb = int(tbl["weather_bucket"][idx].as_py())
                selected.append(
                    {
                        "row_index": idx,
                        "key": key_tuple,
                        "weather_bucket": wb,
                        "expected_sample_count": int(tbl["sample_count"][idx].as_py()),
                        "expected_journey_count": int(tbl["journey_count"][idx].as_py()),
                        "expected_date_count": int(tbl["date_count"][idx].as_py()),
                        "expected_median_change": float(tbl["median_change"][idx].as_py()),
                        "matched_sample_ids": [],
                        "matched_journeys": set(),
                        "matched_dates": set(),
                    }
                )
            targets[(cfg, level)] = selected

    # Build fast lookup map per (cfg, level) -> (key_tuple + (wb,)) -> target dict
    lookup: dict[tuple[str, str], dict[tuple[Any, ...], dict[str, Any]]] = {}
    for k, items in targets.items():
        lookup[k] = {item["key"] + (item["weather_bucket"],): item for item in items}

    needed_sample_ids: set[int] = set()
    needed_feat_cols = [
        "sample_id",
        "journey_id",
        "train_no",
        "train_type_normalized",
        "current_station_code",
        "destination_station_code",
        "delay_bucket",
        "duration_bucket",
        "journey_date",
        "fog_a",
        "fog_b",
    ]

    # Single streaming pass over raw feature partitions to collect matching sample_ids/journeys/dates.
    for part in inputs_summary.feature_partitions:
        df = pq.read_table(part.path, columns=needed_feat_cols).to_pandas()
        for cfg in CONFIG_NAMES:
            w_col = CONFIGS[cfg]["weather_column"]
            valid_mask = df[w_col].notna()
            if not bool(valid_mask.any()):
                continue
            valid_df = df.loc[valid_mask].copy()
            valid_df[w_col] = valid_df[w_col].astype(np.int8)
            for level in LEVELS_ORDER:
                t_map = lookup[(cfg, level)]
                if not t_map:
                    continue
                keys = list(KEYS[level])
                sel_rows = [
                    {**{col: val for col, val in zip(keys, item["key"])}, w_col: int(item["weather_bucket"])}
                    for item in targets[(cfg, level)]
                ]
                sel_df = pd.DataFrame(sel_rows)
                for col in keys:
                    if col in ("delay_bucket", "duration_bucket"):
                        sel_df[col] = sel_df[col].astype(np.int8)
                        valid_df[col] = valid_df[col].astype(np.int8)
                    else:
                        sel_df[col] = sel_df[col].astype(valid_df[col].dtype)
                sel_df[w_col] = sel_df[w_col].astype(np.int8)
                matched = valid_df.merge(sel_df, on=keys + [w_col], how="inner")
                if matched.empty:
                    continue
                for group_vals, grp in matched.groupby(keys + [w_col], sort=False):
                    if not isinstance(group_vals, tuple):
                        group_vals = (group_vals,)
                    g_key = tuple(
                        int(v) if col in ("delay_bucket", "duration_bucket") else str(v)
                        for col, v in zip(keys, group_vals[:-1])
                    ) + (int(group_vals[-1]),)
                    rec = t_map[g_key]
                    sids = grp["sample_id"].astype(np.int64).tolist()
                    rec["matched_sample_ids"].extend(sids)
                    rec["matched_journeys"].update(grp["journey_id"].astype(str).tolist())
                    rec["matched_dates"].update(grp["journey_date"].tolist())
                    needed_sample_ids.update(sids)

    # Single pass over raw label partitions to fetch r only for matched sample_ids.
    sid_to_r: dict[int, float] = {}
    if needed_sample_ids:
        needed_arr = np.fromiter(needed_sample_ids, dtype=np.int64)
        needed_arr.sort()
        for part in inputs_summary.label_partitions:
            lbl_tbl = pq.read_table(part.path)
            s_arr = lbl_tbl["sample_id"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
            pos = np.searchsorted(needed_arr, s_arr)
            in_bounds = pos < needed_arr.size
            mask = np.zeros(s_arr.size, dtype=bool)
            mask[in_bounds] = needed_arr[pos[in_bounds]] == s_arr[in_bounds]
            if np.any(mask):
                r_arr = lbl_tbl["target_delay_change_min"].to_numpy(zero_copy_only=False).astype(
                    np.float64, copy=False
                )
                for sid, rval in zip(s_arr[mask].tolist(), r_arr[mask].tolist()):
                    sid_to_r[int(sid)] = float(rval)

    total_checked = 0
    max_abs_err = 0.0
    per_table_checked: dict[str, int] = {}
    for cfg in CONFIG_NAMES:
        for level in LEVELS_ORDER:
            items = targets[(cfg, level)]
            per_table_checked[f"{cfg}/{level}W"] = len(items)
            for rec in items:
                sids = rec["matched_sample_ids"]
                actual_sc = len(sids)
                actual_jc = len(rec["matched_journeys"])
                actual_dc = len(rec["matched_dates"])
                r_vals = np.array([sid_to_r[sid] for sid in sids], dtype=np.float64)
                actual_med = float(np.quantile(r_vals, 0.5, method="linear"))
                err = abs(actual_med - rec["expected_median_change"])
                max_abs_err = max(max_abs_err, err)
                if (
                    actual_sc != rec["expected_sample_count"]
                    or actual_jc != rec["expected_journey_count"]
                    or actual_dc != rec["expected_date_count"]
                    or err > 1e-11
                ):
                    raise H5TrainingValidationError(
                        f"Independent raw-row spot check FAILED for {cfg}/{level}W key={rec['key']} "
                        f"wb={rec['weather_bucket']}: "
                        f"expected=(sc={rec['expected_sample_count']}, jc={rec['expected_journey_count']}, "
                        f"dc={rec['expected_date_count']}, med={rec['expected_median_change']}) vs "
                        f"raw=(sc={actual_sc}, jc={actual_jc}, dc={actual_dc}, med={actual_med})."
                    )
                total_checked += 1

    return {
        "total_groups_checked": total_checked,
        "per_table_checked": per_table_checked,
        "max_abs_median_diff": max_abs_err,
        "passed": True,
    }


def _write_support_summary_csv(csv_path: Path, rows: list[dict[str, Any]]) -> int:
    fieldnames = [
        "config",
        "level",
        "weather_bucket",
        "table_bytes",
        "groups",
        "total_samples",
        "nw_min",
        "nw_p25",
        "nw_p50",
        "nw_p75",
        "nw_p90",
        "nw_max",
        "nw_eq_1_groups",
        "nw_eq_2_groups",
        "nw_lt_3_groups",
        "nw_ge_3_groups",
        "nw_ge_3_group_frac",
        "nw_ge_10_groups",
        "nw_ge_3_samples",
        "nw_ge_3_sample_frac",
        "single_date_groups",
        "single_date_group_frac",
        "single_date_samples",
        "single_date_sample_frac",
        "nw_ge_3_single_date_groups",
        "nw_ge_3_single_date_group_frac",
        "nw_ge_3_single_date_samples",
        "nw_ge_3_single_date_sample_frac",
        "date_count_p50",
        "date_count_max",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    return len(rows)


def _render_training_report_md(
    *,
    inputs_summary: InputsValidationSummary,
    h4_summary: H4ValidationSummary,
    h4_parity: dict[str, dict[str, Any]],
    table_stats: dict[str, dict[str, Any]],
    spot_check: dict[str, Any],
    runtime_seconds: float,
    peak_rss_mb: float,
    memory_limit: str,
    threads: int,
    started_utc: str,
    completed_utc: str,
) -> str:
    audit = inputs_summary.audit
    lines: list[str] = [
        "# Fog Mode H5 Training Report (Contract H5-v1)",
        "",
        "## 1. Run Overview & Provenance",
        f"- **Contract / Release / Run ID**: `{CONTRACT_VERSION}` / `{RELEASE_NAME}` / `{inputs_summary.manifest.get('run_id')}`",
        f"- **Started (UTC)**: `{started_utc}` | **Completed (UTC)**: `{completed_utc}`",
        f"- **Runtime**: `{runtime_seconds:.2f}s` | **Peak RSS**: `{peak_rss_mb:.2f} MB`",
        f"- **DuckDB Settings**: `memory_limit={memory_limit}`, `threads={threads}`",
        f"- **Upstream Inputs Directory**: `{inputs_summary.inputs_dir}`",
        f"- **Upstream Inputs Manifest SHA-256**: `{inputs_summary.manifest_sha256}`",
        f"- **Data ID**: `{inputs_summary.data_id}`",
        f"- **Frozen H4 Directory**: `{h4_summary.h4_dir}`",
        f"- **Frozen H4 Manifest SHA-256**: `{h4_summary.manifest_sha256}`",
        "",
        "## 2. Training Input Reconciliation & Audit",
        f"- **Train Partitions**: `{audit['train_feature_partitions']}` feature partitions, `{audit['train_label_partitions']}` label partitions",
        f"- **Total Rows (Exact Bijection)**: `{audit['total_rows']:,}`",
        f"- **Distinct Journeys**: `{audit['distinct_journeys']:,}`",
        f"- **Distinct Journey Dates**: `{audit['distinct_dates']}` (`{audit['min_journey_date']}` to `{audit['max_journey_date']}`)",
        f"- **current_delay_min range**: `[{audit['current_delay_min_range'][0]:.3f}, {audit['current_delay_min_range'][1]:.3f}]` min",
        f"- **target_delay_change_min range**: `[{audit['target_delay_change_min_range'][0]:.3f}, {audit['target_delay_change_min_range'][1]:.3f}]` min",
        "",
        "### Weather Availability (Base Population Preserved; Nulls Excluded Per Configuration Only)",
        f"- **H5-A (`fog_a`)**: eligible=`{audit['fog_a']['eligible_rows']:,}`, null=`{audit['fog_a']['null_rows']:,}` (`{audit['fog_a']['null_fraction']*100:.2f}%`), categories=`{audit['fog_a']['category_counts']}`",
        f"- **H5-B (`fog_b`)**: eligible=`{audit['fog_b']['eligible_rows']:,}`, null=`{audit['fog_b']['null_rows']:,}` (`{audit['fog_b']['null_fraction']*100:.2f}%`), categories=`{audit['fog_b']['category_counts']}`",
        f"  - H5-B eligible rows with partial coverage (`0 < cov < 1`): `{audit['fog_b']['partial_coverage_eligible_rows']:,}`",
        f"  - H5-B eligible rows with full coverage (`cov == 1`): `{audit['fog_b']['full_coverage_eligible_rows']:,}`",
        f"- **Route Weather Coverage Distribution**: null=`{audit['route_weather_coverage']['null_rows']:,}`, zero=`{audit['route_weather_coverage']['zero_rows']:,}`, partial=`{audit['route_weather_coverage']['partial_rows']:,}`, full=`{audit['route_weather_coverage']['full_rows']:,}`",
        "",
        "## 3. Independent Ordinary-Group Parity vs Frozen H4",
        "| Level | Recomputed Groups | Frozen H4 Groups | Missing/Extra Keys | Sample Count Mismatches | Journey Count Mismatches | Max |Δ median| | Status |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for level in LEVELS_ORDER:
        p = h4_parity[level]
        lines.append(
            f"| {level} | {p['ordinary_groups']:,} | {p['h4_groups']:,} | "
            f"{p['missing_in_recomputed']}/{p['extra_in_recomputed']} | "
            f"{p['sample_count_mismatches']} | {p['journey_count_mismatches']} | "
            f"{p['max_abs_median_diff']:.3e} | {'PASS' if p['passed'] else 'FAIL'} |"
        )

    lines.extend(
        [
            "",
            "## 4. Fitted Weather Tables Summary (Support, Small Groups, Single-Date Concentration)",
            "_Small groups (`nw=1` and `nw=2`) are retained in the Parquet tables for diagnostics and flagged below; inference applies weather adjustments only when `nw >= 3`._",
            "",
            "| Table | Bytes | Groups | Eligible Samples | nw p25/p50/p75/p90/max | nw=1 / nw=2 | nw>=3 Groups (%) | Single-Date Groups (%) | Single-Date Sample Share (%) | nw>=3 Single-Date Sample Share (%) |",
            "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|",
        ]
    )
    for cfg in CONFIG_NAMES:
        for level in LEVELS_ORDER:
            key = f"{cfg}/{level}W"
            st = table_stats[key]
            ov = st["overall"]
            lines.append(
                f"| `{key}` | {st['bytes']:,} | {ov['groups']:,} | {ov['total_samples']:,} | "
                f"{ov['nw_p25']:.1f} / {ov['nw_p50']:.1f} / {ov['nw_p75']:.1f} / {ov['nw_p90']:.1f} / {ov['nw_max']:,} | "
                f"{ov['nw_eq_1_groups']:,} / {ov['nw_eq_2_groups']:,} | "
                f"{ov['nw_ge_3_groups']:,} ({ov['nw_ge_3_group_frac']*100:.1f}%) | "
                f"{ov['single_date_groups']:,} ({ov['single_date_group_frac']*100:.1f}%) | "
                f"{ov['single_date_sample_frac']*100:.2f}% | "
                f"{ov['nw_ge_3_single_date_sample_frac']*100:.2f}% |"
            )

    lines.extend(
        [
            "",
            "## 5. Parent-Child Consistency & Journey Non-Additivity",
            "| Table | Orphan Keys | Count Exceeds Parent | Parent Row Sum Mismatches | Distinct Parents Covered | Parents Where Σnw > Parent n |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for cfg in CONFIG_NAMES:
        for level in LEVELS_ORDER:
            key = f"{cfg}/{level}W"
            c = table_stats[key]["consistency"]
            lines.append(
                f"| `{key}` | {c['orphan_keys']} | {c['journey_exceeds_parent']} | "
                f"{c['parent_row_sum_mismatches']} | {c['distinct_ordinary_parents_covered']:,} | "
                f"{c['parents_with_sum_nw_gt_parent_n']:,} |"
            )

    lines.extend(
        [
            "",
            "## 6. Fitted Fog vs Clear Median Differences (Observational Associations Only)",
            "_Note: These paired differences compare fitted training `median_change` (`fog - clear`, in minutes) across identical ordinary keys where both clear (`weather_bucket=0`) and the fog category have `nw >= 3`. These are **observational training associations only**—do not select or tune configurations on these statistics._",
            "",
            "| Table | Comparison | Paired Contexts | Paired Fog Samples | Median Δ (min) | IQR [p25, p75] (min) | Fog-Sample-Weighted Mean Δ (min) | Contexts Δ > 0 (%) |",
            "|---|---|---:|---:|---:|---|---:|---:|",
        ]
    )
    for cfg in CONFIG_NAMES:
        for level in LEVELS_ORDER:
            key = f"{cfg}/{level}W"
            assoc_map = table_stats[key]["paired_fog_minus_clear_associations"]
            for comp_name, a in assoc_map.items():
                if a["paired_contexts"] == 0:
                    lines.append(f"| `{key}` | `{comp_name}` | 0 | 0 | N/A | N/A | N/A | N/A |")
                else:
                    lines.append(
                        f"| `{key}` | `{comp_name}` | {a['paired_contexts']:,} | {a['paired_fog_samples']:,} | "
                        f"{a['median_diff_min']:+.3f} | [{a['p25_diff_min']:+.3f}, {a['p75_diff_min']:+.3f}] | "
                        f"{a['fog_sample_weighted_mean_diff_min']:+.3f} | {a['positive_diff_frac']*100:.1f}% |"
                    )

    lines.extend(
        [
            "",
            "## 7. Independent Raw-Row Spot Check",
            f"- **Deterministic Groups Recomputed Directly From Raw Train Parquets**: `{spot_check['total_groups_checked']}`",
            f"- **Max |Δ median_change|**: `{spot_check['max_abs_median_diff']:.3e}` min",
            f"- **Status**: `{'PASS' if spot_check['passed'] else 'FAIL'}`",
            "",
        ]
    )
    return "\n".join(lines)


def _check_existing_output_for_reuse(
    output_dir: Path,
    inputs_summary: InputsValidationSummary,
    h4_summary: H4ValidationSummary,
    *,
    fixture_mode: bool,
) -> dict[str, Any] | None:
    """Reuse an already published output_dir ONLY if complete, verified, and identical in provenance.

    Fail closed with FileExistsError if output_dir exists and is non-empty but partial,
    corrupt, or produced from different upstream inputs / H4 / contract.
    """
    if not output_dir.exists():
        return None
    if not output_dir.is_dir():
        raise FileExistsError(f"Output path exists and is not a directory: {output_dir}")
    entries = list(output_dir.iterdir())
    if not entries:
        return None

    try:
        existing_manifest = validate_published_artifacts_dir(output_dir, fixture_mode=fixture_mode)
    except Exception as exc:
        raise FileExistsError(
            f"Refusing to overwrite existing non-empty or partial output directory {output_dir}: "
            f"existing validation failed ({exc})."
        ) from exc

    expected_run_id = str(inputs_summary.manifest.get("run_id", RUN_ID))
    upstream_match = (
        isinstance(existing_manifest.get("upstream"), dict)
        and existing_manifest["upstream"].get(UPSTREAM_INPUTS_STAGE) == inputs_summary.manifest_sha256
    )
    identity_match = (
        existing_manifest.get("status") == "complete"
        and existing_manifest.get("contract") == CONTRACT_VERSION
        and existing_manifest.get("release") == RELEASE_NAME
        and existing_manifest.get("run_id") == expected_run_id
        and existing_manifest.get("stage") == STAGE_NAME
        and existing_manifest.get("data_id") == inputs_summary.data_id
        and existing_manifest.get("h4_manifest_sha256") == h4_summary.manifest_sha256
        and upstream_match
    )
    if not identity_match:
        raise FileExistsError(
            f"Refusing to overwrite conflicting completed artifact directory at {output_dir}: "
            f"existing provenance/upstream does not match current inputs ({inputs_summary.manifest_sha256})."
        )

    LOGGER.info("Reusing complete, verified identical artifacts at %s", output_dir)
    return existing_manifest


def _publish_staged_directory(staged_dir: Path, output_dir: Path) -> None:
    """Atomically publish staged_dir to output_dir without destructive overwrites."""
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    if output_dir.exists():
        # Safe only when empty; non-empty was already checked/rejected before staging.
        output_dir.rmdir()
    os.replace(staged_dir, output_dir)


def fit(
    inputs_dir: str | Path = DEFAULT_INPUTS_DIR,
    h4_dir: str | Path = DEFAULT_H4_DIR,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    *,
    scratch_dir: str | Path | None = None,
    memory_limit: str = DEFAULT_MEMORY_LIMIT,
    threads: int = DEFAULT_THREADS,
    spot_check_samples: int = DEFAULT_SPOT_CHECK_SAMPLES,
    fixture_mode: bool = False,
) -> FitResult:
    """Validate dependencies, verify H4 parity, fit H5-A & H5-B tables, and atomically publish."""
    if threads < 1:
        raise ValueError(f"threads must be >= 1, got {threads}")

    started_wall = time.perf_counter()
    started_utc = _utc_now_iso()

    inputs_path = Path(inputs_dir).resolve()
    h4_path = Path(h4_dir).resolve()
    output_path = Path(output_dir).resolve()

    if fixture_mode:
        assert_not_production_artifact_path(output_path)

    # 1. Verify frozen H4 reference tables and manifest upfront.
    h4_summary = validate_h4_reference(h4_path, fixture_mode=fixture_mode)

    # 2. Verify input-preparation manifest, ancestry, and all train feature/label partitions.
    inputs_summary = validate_inputs_stage(inputs_path, h4_summary, fixture_mode=fixture_mode)

    # 3. Check existing output_dir for safe reuse or fail-closed overwrite protection.
    reused_manifest = _check_existing_output_for_reuse(
        output_path, inputs_summary, h4_summary, fixture_mode=fixture_mode
    )
    if reused_manifest is not None:
        manifest_path = output_path / "manifest.json"
        manifest_sha = sha256_file(manifest_path)
        table_bytes = sum(
            int(f["bytes"]) for f in reused_manifest["files"] if f["path"].endswith(".parquet")
        )
        total_bytes = sum(int(f["bytes"]) for f in reused_manifest["files"]) + manifest_path.stat().st_size
        return FitResult(
            output_dir=output_path,
            manifest_path=manifest_path,
            manifest_sha256=manifest_sha,
            reused_existing=True,
            runtime_seconds=time.perf_counter() - started_wall,
            peak_rss_mb=_current_peak_rss_mb(),
            total_table_bytes=table_bytes,
            total_artifact_bytes=total_bytes,
            h4_parity=reused_manifest.get("provenance", {}).get("h4_parity", {}),
            table_stats=reused_manifest.get("provenance", {}).get("table_stats", {}),
            manifest=reused_manifest,
        )

    # 4. Stage outputs in a unique sibling directory and use stage-local spill storage.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    staged_dir = Path(
        tempfile.mkdtemp(prefix=f".staging_{output_path.name}_", dir=output_path.parent)
    )

    spill_parent = Path(scratch_dir).resolve() if scratch_dir is not None else output_path.parent
    spill_parent.mkdir(parents=True, exist_ok=True)
    duckdb_temp_cm = tempfile.TemporaryDirectory(prefix=".h5_train_scratch_", dir=spill_parent)

    try:
        with duckdb_temp_cm as tmp_root:
            tmp_root_path = Path(tmp_root)
            db_path = tmp_root_path / "h5_train.duckdb"
            spill_dir = tmp_root_path / "spill"
            spill_dir.mkdir(parents=True, exist_ok=True)

            con = duckdb.connect(database=str(db_path))
            try:
                con.execute(f"PRAGMA memory_limit={_sql_quote(memory_limit)}")
                con.execute(f"PRAGMA threads={int(threads)}")
                con.execute(f"PRAGMA temp_directory={_sql_quote(spill_dir.resolve().as_posix())}")
                con.execute("PRAGMA preserve_insertion_order=false")

                # Build shared disk-backed train join table once.
                _build_aligned_train_table(con, inputs_summary)

                # Recompute ordinary groups in scratch and verify exact parity with frozen H4.
                h4_parity = _compute_ordinary_scratch_and_verify_h4_parity(
                    con, h4_summary, tmp_root_path
                )

                # Fit H5-A and H5-B tables (L5W..L1W) and verify rereads & parent-child invariants.
                table_stats: dict[str, dict[str, Any]] = {}
                csv_rows: list[dict[str, Any]] = []
                file_entries: list[dict[str, Any]] = []
                config_timings: dict[str, float] = {}

                for cfg in CONFIG_NAMES:
                    cfg_start = time.perf_counter()
                    w_col = CONFIGS[cfg]["weather_column"]
                    expected_eligible = int(inputs_summary.audit[w_col]["eligible_rows"])
                    for level in LEVELS_ORDER:
                        rel = weather_table_relpath(cfg, level)
                        dest_path = staged_dir / rel
                        _fit_weather_table(con, cfg, level, dest_path)

                        checked = validate_weather_table_file(
                            dest_path,
                            cfg,
                            level,
                            expected_eligible_rows=expected_eligible,
                        )
                        consistency = _verify_parent_child_consistency(
                            con, cfg, level, dest_path, expected_eligible
                        )
                        diag, level_csv_rows = _compute_table_diagnostics(
                            con, cfg, level, dest_path, checked, consistency
                        )
                        table_stats[f"{cfg}/{level}W"] = diag
                        csv_rows.extend(level_csv_rows)
                        file_entries.append(
                            {
                                "path": rel,
                                "bytes": checked["bytes"],
                                "sha256": checked["sha256"],
                                "rows": checked["rows"],
                            }
                        )
                    config_timings[cfg] = round(time.perf_counter() - cfg_start, 3)
            finally:
                con.close()

        # 5. Independent deterministic raw-row spot check across all 10 tables.
        spot_check = _independent_raw_row_spot_check(
            inputs_summary, staged_dir, samples_per_table=spot_check_samples
        )

        # 6. Write support_summary.csv and training_report.md into staged_dir.
        csv_path = staged_dir / "support_summary.csv"
        csv_row_count = _write_support_summary_csv(csv_path, csv_rows)
        file_entries.append(
            {
                "path": "support_summary.csv",
                "bytes": int(csv_path.stat().st_size),
                "sha256": sha256_file(csv_path),
                "rows": csv_row_count,
            }
        )

        completed_utc = _utc_now_iso()
        runtime_seconds = round(time.perf_counter() - started_wall, 3)
        peak_rss_mb = _current_peak_rss_mb()

        report_md = _render_training_report_md(
            inputs_summary=inputs_summary,
            h4_summary=h4_summary,
            h4_parity=h4_parity,
            table_stats=table_stats,
            spot_check=spot_check,
            runtime_seconds=runtime_seconds,
            peak_rss_mb=peak_rss_mb,
            memory_limit=memory_limit,
            threads=threads,
            started_utc=started_utc,
            completed_utc=completed_utc,
        )
        report_path = staged_dir / "training_report.md"
        report_path.write_text(report_md, encoding="utf-8", newline="\n")
        file_entries.append(
            {
                "path": "training_report.md",
                "bytes": int(report_path.stat().st_size),
                "sha256": sha256_file(report_path),
            }
        )

        # 7. Recheck frozen H4 files to prove they remained unmodified.
        h4_recheck = validate_h4_reference(h4_path, fixture_mode=fixture_mode)
        if h4_recheck.manifest_sha256 != h4_summary.manifest_sha256 or h4_recheck.table_sha256s != h4_summary.table_sha256s:
            raise H5TrainingValidationError("Frozen H4 dependency hashes changed during training!")

        # 8. Build and write manifest.json LAST (excluding its own digest).
        run_id_val = str(inputs_summary.manifest.get("run_id", RUN_ID))
        manifest_payload: dict[str, Any] = {
            "status": "complete",
            "contract": CONTRACT_VERSION,
            "release": RELEASE_NAME,
            "run_id": run_id_val,
            "stage": STAGE_NAME,
            "data_id": inputs_summary.data_id,
            "h4_manifest_sha256": h4_summary.manifest_sha256,
            "upstream": {
                UPSTREAM_INPUTS_STAGE: inputs_summary.manifest_sha256,
            },
            "files": file_entries,
            "config": {
                "configurations": {
                    cfg: {
                        "weather_column": CONFIGS[cfg]["weather_column"],
                        "allowed_values": list(CONFIGS[cfg]["allowed_values"]),
                        "description": CONFIGS[cfg]["description"],
                    }
                    for cfg in CONFIG_NAMES
                },
                "levels": list(LEVELS_ORDER),
                "keys": {lvl: list(KEYS[lvl]) for lvl in LEVELS_ORDER},
                "delay_edges": list(DELAY_EDGES),
                "duration_edges": list(DURATION_EDGES),
                "quantile_method": "duckdb_quantile_cont_linear_interpolation",
                "min_support_retained_at_training": 1,
                "min_support_applied_at_inference": MIN_WEATHER_SUPPORT_AT_INFERENCE,
                "shrinkage_k": SHRINKAGE_K,
                "parquet_compression": "ZSTD",
                "row_ordering": "ascending_by_ordinary_keys_then_weather_bucket",
            },
            "provenance": {
                "inputs_dir": str(inputs_summary.inputs_dir),
                "h4_dir": str(h4_summary.h4_dir),
                "h4_table_sha256s": h4_summary.table_sha256s,
                "h4_rechecked_at_end": True,
                "train_audit": inputs_summary.audit,
                "h4_parity": h4_parity,
                "spot_check": spot_check,
                "table_stats": table_stats,
                "fixture_mode": fixture_mode,
            },
            "versions": _dependency_versions(),
            "utc_times": {
                "started_utc": started_utc,
                "completed_utc": completed_utc,
            },
            "resources": {
                "runtime_seconds": runtime_seconds,
                "config_fit_seconds": config_timings,
                "peak_rss_mb": peak_rss_mb,
                "duckdb_memory_limit": memory_limit,
                "duckdb_threads": threads,
            },
        }

        staged_manifest_path = staged_dir / "manifest.json"
        staged_manifest_path.write_bytes(canonical_json_bytes(manifest_payload))

        # Verify staged directory end-to-end before atomic rename.
        validate_published_artifacts_dir(staged_dir, fixture_mode=fixture_mode)

        # Atomic rename into final output_dir and re-verify at final path.
        _publish_staged_directory(staged_dir, output_path)
        validate_published_artifacts_dir(output_path, fixture_mode=fixture_mode)
    except BaseException:
        if staged_dir.exists():
            shutil.rmtree(staged_dir, ignore_errors=True)
        raise

    final_manifest_path = output_path / "manifest.json"
    final_manifest_sha = sha256_file(final_manifest_path)
    total_table_bytes = sum(
        int(f["bytes"]) for f in file_entries if f["path"].endswith(".parquet")
    )
    total_artifact_bytes = sum(int(f["bytes"]) for f in file_entries) + final_manifest_path.stat().st_size

    return FitResult(
        output_dir=output_path,
        manifest_path=final_manifest_path,
        manifest_sha256=final_manifest_sha,
        reused_existing=False,
        runtime_seconds=runtime_seconds,
        peak_rss_mb=peak_rss_mb,
        total_table_bytes=total_table_bytes,
        total_artifact_bytes=total_artifact_bytes,
        h4_parity=h4_parity,
        table_stats=table_stats,
        manifest=manifest_payload,
    )


def fit_fixture(
    inputs_dir: str | Path,
    h4_dir: str | Path,
    output_dir: str | Path,
    *,
    scratch_dir: str | Path | None = None,
    memory_limit: str = DEFAULT_MEMORY_LIMIT,
    threads: int = DEFAULT_THREADS,
    spot_check_samples: int = DEFAULT_SPOT_CHECK_SAMPLES,
) -> FitResult:
    """Explicit synthetic fixture training entrypoint (refuses production artifact paths)."""
    return fit(
        inputs_dir=inputs_dir,
        h4_dir=h4_dir,
        output_dir=output_dir,
        scratch_dir=scratch_dir,
        memory_limit=memory_limit,
        threads=threads,
        spot_check_samples=spot_check_samples,
        fixture_mode=True,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m models.weather.h5.training.fit",
        description="Fit Fog Mode H5-A and H5-B lookup tables (L5W..L1W) under contract H5-v1.",
    )
    parser.add_argument(
        "--inputs-dir",
        type=Path,
        default=DEFAULT_INPUTS_DIR,
        help=f"Agent 1 published inputs directory (default: {DEFAULT_INPUTS_DIR}).",
    )
    parser.add_argument(
        "--h4-dir",
        type=Path,
        default=DEFAULT_H4_DIR,
        help=f"Frozen H4 artifacts directory (default: {DEFAULT_H4_DIR}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Agent 2 published artifacts directory (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--scratch-dir",
        type=Path,
        default=None,
        help="Optional scratch directory for DuckDB disk-backed database and spill storage.",
    )
    parser.add_argument(
        "--memory-limit",
        type=str,
        default=DEFAULT_MEMORY_LIMIT,
        help=f"DuckDB memory_limit setting (default: {DEFAULT_MEMORY_LIMIT}).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=DEFAULT_THREADS,
        help=f"DuckDB worker thread count (default: {DEFAULT_THREADS}).",
    )
    parser.add_argument(
        "--spot-check-samples",
        type=int,
        default=DEFAULT_SPOT_CHECK_SAMPLES,
        help=f"Number of deterministic groups per table to verify against raw train rows (default: {DEFAULT_SPOT_CHECK_SAMPLES}).",
    )
    parser.add_argument(
        "--fixture-mode",
        action="store_true",
        default=False,
        help="Explicit isolated synthetic fixture mode (refuses production artifacts directory).",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity (default: INFO).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    result = fit(
        inputs_dir=args.inputs_dir,
        h4_dir=args.h4_dir,
        output_dir=args.output_dir,
        scratch_dir=args.scratch_dir,
        memory_limit=args.memory_limit,
        threads=args.threads,
        spot_check_samples=args.spot_check_samples,
        fixture_mode=args.fixture_mode,
    )

    action = "Reused verified identical artifacts" if result.reused_existing else "Published verified artifacts"
    print(f"{action}: {result.output_dir}")
    print(f"Manifest path: {result.manifest_path}")
    print(f"Manifest SHA-256: {result.manifest_sha256}")
    print(f"Total table bytes (10 Parquet tables): {result.total_table_bytes:,}")
    print(f"Total artifact bytes (incl. CSV, report, manifest): {result.total_artifact_bytes:,}")
    print(f"Runtime: {result.runtime_seconds:.2f}s | Peak RSS: {result.peak_rss_mb:.2f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
