"""Bounded-memory DuckDB + PyArrow audit, materialization, diagnostics, and atomic publish for H5 input preparation."""

from __future__ import annotations

import csv
import gc
import json
import logging
import os
import platform
import shutil
import sys
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .contract import (
    CONTRACT_VERSION,
    DAY1_MAX_HORIZON_HOURS,
    DAY2_MAX_HORIZON_HOURS,
    DELAY_EDGES,
    DURATION_EDGES,
    EXPECTED_H4_MANIFEST_SHA256,
    EXPECTED_RELEASE_COUNTS,
    EXPECTED_STAGE3C_DATA_ID,
    FEATURE_COLUMNS,
    FEATURE_SCHEMA,
    H5_LEVELS,
    H5_LEVEL_BITS,
    H5_LEVEL_KEYS,
    LABEL_COLUMNS,
    LABEL_SCHEMA,
    MIN_WEATHER_JOURNEY_SUPPORT,
    POTENTIAL_FOG_MAX_DPD_C,
    POTENTIAL_FOG_MAX_WIND_KMH,
    POTENTIAL_FOG_MIN_RH_PCT,
    RELEASE_NAME,
    RESIDUAL_ABS_TOL_MIN,
    RUN_ID,
    SAFETY_MARGIN_HOURS,
    SHRINKAGE_K,
    STAGE_NAME,
    InputContractError,
    assert_not_forbidden_path,
    bucket_delay_array,
    bucket_duration_array,
    bucket_fog_a_array,
    bucket_fog_b_array,
    canonical_json_bytes,
    sha256_bytes,
    sha256_file,
    validate_feature_columns,
    verify_stage_manifest,
)
from .sources import (
    ResolvedSources,
    resolve_and_verify_sources,
    verify_source_immutability,
)

REQUIRED_CONTEXT_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "journey_id",
    "train_no",
    "journey_date",
    "train_type_normalized",
    "current_station_code",
    "destination_station_code",
    "current_zone",
    "destination_zone",
    "prediction_timestamp_ist",
    "current_scheduled_arrival_ist",
    "destination_scheduled_arrival_ist",
    "current_delay_min",
    "scheduled_segment_duration_min",
)


def _get_peak_rss_mb() -> float | None:
    try:
        import psutil  # type: ignore

        proc = psutil.Process(os.getpid())
        mem = proc.memory_info()
        val = getattr(mem, "peak_wset", None) or getattr(mem, "rss", None)
        return round(float(val) / (1024 * 1024), 2) if val else None
    except Exception:
        pass
    try:
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        hproc = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(hproc, ctypes.byref(counters), counters.cb):
            return round(float(counters.PeakWorkingSetSize) / (1024 * 1024), 2)
    except Exception:
        pass
    return None


def _sql_quote(path: str | Path) -> str:
    return str(path).replace("'", "''")


def _new_duckdb(memory_limit: str, threads: int, temp_dir: Path) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    con.execute(f"SET memory_limit = '{memory_limit}'")
    con.execute(f"SET threads = {int(threads)}")
    con.execute(f"SET temp_directory = '{_sql_quote(temp_dir)}'")
    con.execute("SET preserve_insertion_order = false")
    return con


def _check_context_columns(files: Sequence[Path], split: str) -> dict[str, Any]:
    first_cols = pq.read_schema(files[0]).names
    missing = [c for c in REQUIRED_CONTEXT_COLUMNS if c not in first_cols]
    if missing:
        raise InputContractError(f"[{split}] Context file {files[0]} missing required columns: {missing}")
    for f in files[1:]:
        cols = pq.read_schema(f).names
        if cols != first_cols:
            raise InputContractError(f"[{split}] Schema mismatch across context partitions: {files[0].name} vs {f.name}")
    has_24_col_fields = all(
        c in first_cols for c in ("train_type_normalized", "suspicious_arrival", "weather_mapping_valid")
    )
    return {
        "n_columns": len(first_cols),
        "columns": list(first_cols),
        "has_24col_v22_fields": has_24_col_fields,
        "has_destination_event_id": "destination_event_id" in first_cols,
    }


def _audit_membership_and_cross_split(
    con: duckdb.DuckDBPyConnection,
    sources: ResolvedSources,
    *,
    enforce_release_counts: bool,
    logger: logging.Logger,
) -> dict[str, Any]:
    """Verify global 1:1 sample_id membership, zero duplicates, zero cross-split overlap, and chronology."""
    train_ctx = [str(p) for p in sources.train_context_files]
    val_ctx = [str(p) for p in sources.validation_context_files]
    train_tgt = [str(p) for p in sources.train_target_files]

    split_reports: dict[str, Any] = {}
    for split, ctx_paths in (("train", train_ctx), ("validation", val_ctx)):
        ff_paths = [str(p) for p in sources.forecast_feature_files[split]]
        rf_paths = [str(p) for p in sources.route_feature_files[split]]

        ctx_stats = con.execute(
            """
            SELECT
                COUNT(*) AS n_rows,
                COUNT(DISTINCT sample_id) AS n_uniq_sample,
                SUM(CASE WHEN sample_id IS NULL THEN 1 ELSE 0 END) AS n_null_sample,
                COUNT(DISTINCT CAST(journey_id AS VARCHAR)) AS n_journeys,
                COUNT(DISTINCT CAST(train_no AS VARCHAR)) AS n_train_no,
                COUNT(DISTINCT CAST(journey_date AS DATE)) AS n_journey_dates,
                MIN(prediction_timestamp_ist) AS min_pred_ts_utc,
                MAX(prediction_timestamp_ist) AS max_pred_ts_utc,
                MIN(CAST(journey_date AS DATE)) AS min_journey_date,
                MAX(CAST(journey_date AS DATE)) AS max_journey_date,
                SUM(CASE WHEN journey_id IS NULL OR TRIM(CAST(journey_id AS VARCHAR)) = '' THEN 1 ELSE 0 END) AS bad_jid,
                SUM(CASE WHEN train_no IS NULL OR TRIM(CAST(train_no AS VARCHAR)) = '' THEN 1 ELSE 0 END) AS bad_tno,
                SUM(CASE WHEN train_no LIKE '0%' THEN 1 ELSE 0 END) AS leading_zero_train_no,
                SUM(CASE WHEN current_delay_min < 0 THEN 1 ELSE 0 END) AS negative_delay_rows,
                SUM(CASE WHEN current_delay_min = 0 THEN 1 ELSE 0 END) AS zero_delay_rows,
                MIN(current_delay_min) AS min_current_delay,
                MAX(current_delay_min) AS max_current_delay,
                MIN(scheduled_segment_duration_min) AS min_seg_dur,
                MAX(scheduled_segment_duration_min) AS max_seg_dur,
                SUM(CASE WHEN current_delay_min IS NULL OR NOT isfinite(current_delay_min) THEN 1 ELSE 0 END) AS nonfinite_delay,
                SUM(CASE WHEN scheduled_segment_duration_min IS NULL OR NOT isfinite(scheduled_segment_duration_min) OR scheduled_segment_duration_min < 0 THEN 1 ELSE 0 END) AS invalid_dur
            FROM read_parquet($1)
            """,
            [ctx_paths],
        ).fetchone()
        (
            n_rows,
            n_uniq_sample,
            n_null_sample,
            n_journeys,
            n_train_no,
            n_journey_dates,
            min_pred_ts_utc,
            max_pred_ts_utc,
            min_journey_date,
            max_journey_date,
            bad_jid,
            bad_tno,
            leading_zero_train_no,
            negative_delay_rows,
            zero_delay_rows,
            min_current_delay,
            max_current_delay,
            min_seg_dur,
            max_seg_dur,
            nonfinite_delay,
            invalid_dur,
        ) = ctx_stats

        if int(n_null_sample) > 0:
            raise InputContractError(f"[{split}] context contains {n_null_sample} null sample_id rows.")
        if int(n_rows) != int(n_uniq_sample):
            raise InputContractError(
                f"[{split}] duplicate sample_id in context: rows={n_rows}, unique={n_uniq_sample}."
            )
        if int(bad_jid) > 0 or int(bad_tno) > 0:
            raise InputContractError(f"[{split}] null/empty journey_id ({bad_jid}) or train_no ({bad_tno}).")
        if int(nonfinite_delay) > 0:
            raise InputContractError(f"[{split}] non-finite/null current_delay_min rows: {nonfinite_delay}.")
        if int(invalid_dur) > 0:
            raise InputContractError(f"[{split}] invalid/negative/non-finite scheduled_segment_duration_min: {invalid_dur}.")

        # Check exact 1:1 membership against forecast_features, route_features, and optional audit tables
        tables_to_check: list[tuple[str, list[str]]] = [
            ("forecast_features", ff_paths),
            ("route_features", rf_paths),
        ]
        if sources.forecast_audit_files[split]:
            tables_to_check.append(("audit/forecast_audit", [str(p) for p in sources.forecast_audit_files[split]]))
        if sources.route_audit_files[split]:
            tables_to_check.append(("audit/route_audit", [str(p) for p in sources.route_audit_files[split]]))
        if split == "train":
            tables_to_check.append(("targets/train", train_tgt))

        membership_diag: dict[str, Any] = {}
        for tbl_label, tbl_paths in tables_to_check:
            m = con.execute(
                """
                WITH c AS (SELECT CAST(sample_id AS BIGINT) AS sample_id FROM read_parquet($1)),
                     t AS (SELECT CAST(sample_id AS BIGINT) AS sample_id FROM read_parquet($2))
                SELECT
                    (SELECT COUNT(*) FROM t) AS t_rows,
                    (SELECT COUNT(DISTINCT sample_id) FROM t) AS t_uniq,
                    (SELECT COUNT(*) FROM t WHERE sample_id IS NULL) AS t_null,
                    (SELECT COUNT(*) FROM (SELECT sample_id FROM c EXCEPT SELECT sample_id FROM t)) AS missing_in_t,
                    (SELECT COUNT(*) FROM (SELECT sample_id FROM t EXCEPT SELECT sample_id FROM c)) AS unexpected_in_t
                """,
                [ctx_paths, tbl_paths],
            ).fetchone()
            t_rows, t_uniq, t_null, missing_in_t, unexpected_in_t = [int(x) for x in m]
            if t_null > 0:
                raise InputContractError(f"[{split}] {tbl_label} has {t_null} null sample_id rows.")
            if t_rows != t_uniq:
                raise InputContractError(
                    f"[{split}] {tbl_label} has duplicate sample_ids: rows={t_rows}, unique={t_uniq}."
                )
            if missing_in_t > 0 or unexpected_in_t > 0 or t_rows != int(n_rows):
                raise InputContractError(
                    f"[{split}] 1:1 membership mismatch for {tbl_label}: "
                    f"ctx_rows={n_rows}, tbl_rows={t_rows}, missing={missing_in_t}, unexpected={unexpected_in_t}."
                )
            membership_diag[tbl_label] = {
                "rows": t_rows,
                "unique_sample_ids": t_uniq,
                "missing_vs_context": missing_in_t,
                "unexpected_vs_context": unexpected_in_t,
                "exact_1to1": True,
            }

        if enforce_release_counts:
            exp = EXPECTED_RELEASE_COUNTS[split]
            if int(n_rows) != exp["pairs"]:
                raise InputContractError(f"[{split}] pairs count mismatch: {n_rows} != {exp['pairs']}")
            if int(n_journeys) != exp["journeys"]:
                raise InputContractError(f"[{split}] journeys count mismatch: {n_journeys} != {exp['journeys']}")
            if len(ctx_paths) != exp["partitions"]:
                raise InputContractError(f"[{split}] partitions mismatch: {len(ctx_paths)} != {exp['partitions']}")
            if "train_numbers" in exp and int(n_train_no) != exp["train_numbers"]:
                raise InputContractError(
                    f"[{split}] train_numbers mismatch: {n_train_no} != {exp['train_numbers']}"
                )
            # Chronology bounds in IST:
            # Train: 2025-12-01 00:00 IST (2025-11-30 18:30 UTC) .. < 2026-01-01 00:00 IST (2025-12-31 18:30 UTC)
            # Val:   2026-01-01 00:00 IST (2025-12-31 18:30 UTC) .. < 2026-01-16 00:00 IST (2026-01-15 18:30 UTC)
            if split == "train":
                lo = datetime(2025, 11, 30, 18, 30, 0, tzinfo=timezone.utc)
                hi = datetime(2025, 12, 31, 18, 30, 0, tzinfo=timezone.utc)
            else:
                lo = datetime(2025, 12, 31, 18, 30, 0, tzinfo=timezone.utc)
                hi = datetime(2026, 1, 15, 18, 30, 0, tzinfo=timezone.utc)
            min_utc = min_pred_ts_utc.astimezone(timezone.utc)
            max_utc = max_pred_ts_utc.astimezone(timezone.utc)
            if not (lo <= min_utc and max_utc < hi):
                raise InputContractError(
                    f"[{split}] prediction_timestamp_ist chronology out of bounds: "
                    f"[{min_utc.isoformat()}, {max_utc.isoformat()}] not in [{lo.isoformat()}, {hi.isoformat()})"
                )

        split_reports[split] = {
            "partitions": len(ctx_paths),
            "pairs": int(n_rows),
            "unique_sample_ids": int(n_uniq_sample),
            "journeys": int(n_journeys),
            "train_numbers": int(n_train_no),
            "journey_dates": int(n_journey_dates),
            "min_journey_date": str(min_journey_date),
            "max_journey_date": str(max_journey_date),
            "min_prediction_timestamp_utc": min_pred_ts_utc.astimezone(timezone.utc).isoformat(),
            "max_prediction_timestamp_utc": max_pred_ts_utc.astimezone(timezone.utc).isoformat(),
            "leading_zero_train_no_rows": int(leading_zero_train_no),
            "negative_delay_rows": int(negative_delay_rows),
            "zero_delay_rows": int(zero_delay_rows),
            "min_current_delay_min": float(min_current_delay),
            "max_current_delay_min": float(max_current_delay),
            "min_scheduled_segment_duration_min": float(min_seg_dur),
            "max_scheduled_segment_duration_min": float(max_seg_dur),
            "membership": membership_diag,
        }
        logger.info(
            "Verified %s membership 1:1 (%d pairs, %d journeys, %d train_nos, %d partitions)",
            split,
            n_rows,
            n_journeys,
            n_train_no,
            len(ctx_paths),
        )

    # Cross-split sample_id and journey_id zero-overlap check
    cross = con.execute(
        """
        SELECT
            (SELECT COUNT(*) FROM (
                SELECT CAST(sample_id AS BIGINT) AS sample_id FROM read_parquet($1)
                INTERSECT
                SELECT CAST(sample_id AS BIGINT) AS sample_id FROM read_parquet($2)
            )) AS sample_overlap,
            (SELECT COUNT(*) FROM (
                SELECT CAST(journey_id AS VARCHAR) AS journey_id FROM read_parquet($1)
                INTERSECT
                SELECT CAST(journey_id AS VARCHAR) AS journey_id FROM read_parquet($2)
            )) AS journey_overlap
        """,
        [train_ctx, val_ctx],
    ).fetchone()
    sample_overlap, journey_overlap = int(cross[0]), int(cross[1])
    if sample_overlap > 0 or journey_overlap > 0:
        raise InputContractError(
            f"Cross-split identity leakage detected: sample_overlap={sample_overlap}, journey_overlap={journey_overlap}."
        )

    # Train target alignment: destination_event_id + finite residual & sign identity
    ctx_cols_train = set(pq.read_schema(sources.train_context_files[0]).names)
    tgt_cols_train = set(pq.read_schema(sources.train_target_files[0]).names)
    check_dest_event = ("destination_event_id" in ctx_cols_train) and ("destination_event_id" in tgt_cols_train)
    has_arr_delay = "target_arrival_delay_min" in tgt_cols_train

    dest_expr = (
        "SUM(CASE WHEN COALESCE(CAST(c.destination_event_id AS VARCHAR), '__NULL__') "
        "!= COALESCE(CAST(t.destination_event_id AS VARCHAR), '__NULL__') THEN 1 ELSE 0 END)"
        if check_dest_event
        else "CAST(0 AS BIGINT)"
    )
    arr_nonfinite_expr = (
        "SUM(CASE WHEN t.target_arrival_delay_min IS NULL OR NOT isfinite(t.target_arrival_delay_min) THEN 1 ELSE 0 END)"
        if has_arr_delay
        else "CAST(0 AS BIGINT)"
    )
    resid_mismatch_expr = (
        f"SUM(CASE WHEN ABS(t.target_delay_change_min - (t.target_arrival_delay_min - c.current_delay_min)) > {RESIDUAL_ABS_TOL_MIN} THEN 1 ELSE 0 END)"
        if has_arr_delay
        else "CAST(0 AS BIGINT)"
    )
    max_resid_err_expr = (
        "MAX(ABS(t.target_delay_change_min - (t.target_arrival_delay_min - c.current_delay_min)))"
        if has_arr_delay
        else "CAST(0.0 AS DOUBLE)"
    )
    sign_mismatch_expr = (
        "SUM(CASE WHEN SIGN(t.target_delay_change_min) != SIGN(t.target_arrival_delay_min - c.current_delay_min) "
        f"AND ABS(t.target_arrival_delay_min - c.current_delay_min) > {RESIDUAL_ABS_TOL_MIN} THEN 1 ELSE 0 END)"
        if has_arr_delay
        else "CAST(0 AS BIGINT)"
    )

    tgt_check = con.execute(
        f"""
        SELECT
            COUNT(*) AS n_joined,
            {dest_expr} AS dest_event_mismatch,
            SUM(CASE WHEN t.target_delay_change_min IS NULL OR NOT isfinite(t.target_delay_change_min) THEN 1 ELSE 0 END) AS change_nonfinite,
            {arr_nonfinite_expr} AS arr_nonfinite,
            {resid_mismatch_expr} AS resid_mismatch,
            {max_resid_err_expr} AS max_resid_abs_err,
            {sign_mismatch_expr} AS sign_mismatch,
            MIN(t.target_delay_change_min) AS min_change,
            MAX(t.target_delay_change_min) AS max_change
        FROM read_parquet($1) c
        INNER JOIN read_parquet($2) t
            ON CAST(c.sample_id AS BIGINT) = CAST(t.sample_id AS BIGINT)
        """,
        [train_ctx, train_tgt],
    ).fetchone()
    (
        n_joined,
        dest_event_mismatch,
        change_nonfinite,
        arr_nonfinite,
        resid_mismatch,
        max_resid_abs_err,
        sign_mismatch,
        min_change,
        max_change,
    ) = tgt_check

    if int(n_joined) != split_reports["train"]["pairs"]:
        raise InputContractError(f"Train target join mismatch: joined={n_joined} != {split_reports['train']['pairs']}")
    if int(dest_event_mismatch) > 0:
        raise InputContractError(f"Train target destination_event_id mismatches: {dest_event_mismatch}")
    if int(change_nonfinite) > 0 or int(arr_nonfinite) > 0:
        raise InputContractError(
            f"Non-finite train target values: target_delay_change_min={change_nonfinite}, "
            f"target_arrival_delay_min={arr_nonfinite}"
        )
    if int(resid_mismatch) > 0 or int(sign_mismatch) > 0:
        raise InputContractError(
            f"Train target residual identity/sign violation: resid_mismatch={resid_mismatch}, "
            f"sign_mismatch={sign_mismatch}, max_abs_err={max_resid_abs_err}"
        )

    return {
        "splits": split_reports,
        "cross_split": {
            "sample_id_overlap": sample_overlap,
            "journey_id_overlap": journey_overlap,
        },
        "train_target_alignment": {
            "joined_rows": int(n_joined),
            "destination_event_id_checked": check_dest_event,
            "destination_event_id_mismatches": int(dest_event_mismatch),
            "target_arrival_delay_min_checked": has_arr_delay,
            "residual_abs_tolerance_min": RESIDUAL_ABS_TOL_MIN,
            "residual_mismatches": int(resid_mismatch),
            "residual_sign_mismatches": int(sign_mismatch),
            "max_residual_abs_error_min": float(max_resid_abs_err),
            "min_target_delay_change_min": float(min_change),
            "max_target_delay_change_min": float(max_change),
        },
    }


def _audit_weather_binding_and_eligibility(
    con: duckdb.DuckDBPyConnection,
    sources: ResolvedSources,
    logger: logging.Logger,
) -> dict[str, Any]:
    """Recheck Weather V2 snapshot binding, time eligibility, fog generating logic, and range rules."""
    has_crosswalk = sources.station_crosswalk_path is not None and sources.station_crosswalk_path.is_file()
    if has_crosswalk:
        cw_q = _sql_quote(sources.station_crosswalk_path)
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE _st_map AS
            SELECT
                CAST(station_code AS VARCHAR) AS station_code,
                NULLIF(TRIM(CAST(cell_id AS VARCHAR)), '') AS cell_id
            FROM read_csv_auto('{cw_q}', header=true, all_varchar=true)
            """
        )

    out: dict[str, Any] = {
        "source_model_expected": "icon_global",
        "era5_used": False,
        "nominal_safety_margin_hours": SAFETY_MARGIN_HOURS,
        "day1_max_horizon_hours": DAY1_MAX_HORIZON_HOURS,
        "day2_max_horizon_hours": DAY2_MAX_HORIZON_HOURS,
        "publication_timestamps_verified_per_forecast": False,
        "provenance_and_assumptions": [
            "Archived forecasts come from Open-Meteo Previous Runs API (DWD ICON Global 0.125-deg grid); no ERA5 reanalysis values are used.",
            "Open-Meteo Previous Runs does not expose independently verified per-value historical publication timestamps; nominal 24h (_previous_day1) and 48h (_previous_day2) offsets with a >=6h safety margin are assumed.",
            "Destination baseline ETA is max(prediction_timestamp_ist, destination_scheduled_arrival_ist + round(current_delay_min * 60s)) floored to UTC hour; k=1 for h<=18h, k=2 for 18h<h<=42h, else NULL.",
            "Route expected intermediate stop times use the static pre-winter Nov 2025 NTES public timetable and current arrival delay only (60-min duration guard, no realized downstream stops).",
            "Missing weather is preserved as NULL (unknown) and never reinterpreted as clear (0); zero fog (0) is preserved as an explicit weather category.",
        ],
        "splits": {},
    }

    for split in ("train", "validation"):
        ctx_paths = [str(p) for p in (sources.train_context_files if split == "train" else sources.validation_context_files)]
        ff_paths = [str(p) for p in sources.forecast_feature_files[split]]
        rf_paths = [str(p) for p in sources.route_feature_files[split]]
        fa_paths = [str(p) for p in sources.forecast_audit_files[split]]
        ra_paths = [str(p) for p in sources.route_audit_files[split]]

        # 1. Check forecast_features fog_a formula & value validity
        ff_cols = set(pq.read_schema(sources.forecast_feature_files[split][0]).names)
        can_recheck_pfog = {
            "dest_eta_dewpoint_depression_c",
            "dest_eta_relative_humidity_2m_pct",
            "dest_eta_wind_speed_10m_kmh",
            "dest_eta_potential_fog_flag",
        }.issubset(ff_cols)

        pfog_expr = (
            f"""
            SUM(CASE
                WHEN dest_eta_dewpoint_depression_c IS NULL
                  OR dest_eta_relative_humidity_2m_pct IS NULL
                  OR dest_eta_wind_speed_10m_kmh IS NULL
                THEN CASE WHEN dest_eta_potential_fog_flag IS NOT NULL THEN 1 ELSE 0 END
                WHEN dest_eta_dewpoint_depression_c < {POTENTIAL_FOG_MAX_DPD_C}
                 AND dest_eta_relative_humidity_2m_pct > {POTENTIAL_FOG_MIN_RH_PCT}
                 AND dest_eta_wind_speed_10m_kmh < {POTENTIAL_FOG_MAX_WIND_KMH}
                THEN CASE WHEN dest_eta_potential_fog_flag != 1 THEN 1 ELSE 0 END
                ELSE CASE WHEN dest_eta_potential_fog_flag != 0 THEN 1 ELSE 0 END
            END)
            """
            if can_recheck_pfog
            else "CAST(NULL AS BIGINT)"
        )

        ff_row = con.execute(
            f"""
            SELECT
                COUNT(*) AS n_rows,
                SUM(CASE WHEN dest_eta_potential_fog_flag IS NULL THEN 1 ELSE 0 END) AS fog_a_null,
                SUM(CASE WHEN dest_eta_potential_fog_flag = 0 THEN 1 ELSE 0 END) AS fog_a_0,
                SUM(CASE WHEN dest_eta_potential_fog_flag = 1 THEN 1 ELSE 0 END) AS fog_a_1,
                SUM(CASE WHEN dest_eta_potential_fog_flag IS NOT NULL AND dest_eta_potential_fog_flag NOT IN (0, 1) THEN 1 ELSE 0 END) AS fog_a_invalid,
                {pfog_expr} AS pfog_formula_mismatches
            FROM read_parquet($1)
            """,
            [ff_paths],
        ).fetchone()
        n_ff, fa_null, fa_0, fa_1, fa_bad, pfog_mis = ff_row
        if int(fa_bad) > 0:
            raise InputContractError(f"[{split}] dest_eta_potential_fog_flag has {fa_bad} values outside {{0, 1}}.")
        if pfog_mis is not None and int(pfog_mis) > 0:
            raise InputContractError(f"[{split}] dest_eta_potential_fog_flag formula mismatches: {pfog_mis}.")

        # 2. Check forecast_audit binding & time eligibility if audit tables exist
        fa_diag: dict[str, Any] = {"present": bool(fa_paths)}
        if fa_paths:
            cell_join_sql = (
                """
                LEFT JOIN _st_map sc ON CAST(fa.current_station_code AS VARCHAR) = sc.station_code
                LEFT JOIN _st_map sd ON CAST(fa.destination_station_code AS VARCHAR) = sd.station_code
                """
                if has_crosswalk
                else ""
            )
            cell_checks_sql = (
                """
                SUM(CASE WHEN COALESCE(sc.cell_id, '__NULL__') != COALESCE(fa.curr_cell_id, '__NULL__') THEN 1 ELSE 0 END) AS curr_cell_mismatch,
                SUM(CASE WHEN COALESCE(sd.cell_id, '__NULL__') != COALESCE(fa.dest_cell_id, '__NULL__') THEN 1 ELSE 0 END) AS dest_cell_mismatch,
                """
                if has_crosswalk
                else "CAST(NULL AS BIGINT) AS curr_cell_mismatch, CAST(NULL AS BIGINT) AS dest_cell_mismatch,"
            )
            fa_res = con.execute(
                f"""
                WITH ctx AS (
                    SELECT
                        CAST(sample_id AS BIGINT) AS sample_id,
                        current_station_code,
                        destination_station_code,
                        prediction_timestamp_ist AS t_pred_utc,
                        GREATEST(
                            prediction_timestamp_ist,
                            destination_scheduled_arrival_ist
                                + CAST(ROUND(current_delay_min * 60.0) AS BIGINT) * INTERVAL 1 SECOND
                        ) AS expected_eta_utc
                    FROM read_parquet($1)
                ),
                chk AS (
                    SELECT
                        c.sample_id,
                        c.t_pred_utc,
                        c.expected_eta_utc,
                        date_trunc('hour', c.expected_eta_utc) AS expected_eta_valid_utc,
                        CASE
                            WHEN epoch_us(date_trunc('hour', c.expected_eta_utc)) - epoch_us(c.t_pred_utc) <= 18 * 3600 * 1000000::BIGINT
                            THEN CAST(1 AS TINYINT)
                            WHEN epoch_us(date_trunc('hour', c.expected_eta_utc)) - epoch_us(c.t_pred_utc) <= 42 * 3600 * 1000000::BIGINT
                            THEN CAST(2 AS TINYINT)
                            ELSE CAST(NULL AS TINYINT)
                        END AS expected_eta_k,
                        fa.forecast_model,
                        fa.t_pred_utc AS aud_t_pred_utc,
                        fa.baseline_eta_utc AS aud_eta_utc,
                        fa.curr_cell_id,
                        fa.dest_cell_id,
                        fa.dest_eta_valid_time_utc,
                        fa.dest_eta_vintage_k,
                        fa.dest_eta_nominal_forecast_time_utc,
                        fa.dest_eta_safety_margin_h,
                        fa.dest_eta_horizon_h,
                        c.current_station_code,
                        c.destination_station_code
                    FROM ctx c
                    INNER JOIN read_parquet($2) fa ON c.sample_id = CAST(fa.sample_id AS BIGINT)
                )
                SELECT
                    COUNT(*) AS n_joined,
                    SUM(CASE WHEN COALESCE(fa.forecast_model, '') != 'icon_global' THEN 1 ELSE 0 END) AS bad_model,
                    SUM(CASE WHEN epoch_us(fa.t_pred_utc) != epoch_us(fa.aud_t_pred_utc) THEN 1 ELSE 0 END) AS t_pred_mismatch,
                    SUM(CASE WHEN epoch_us(fa.expected_eta_utc) != epoch_us(fa.aud_eta_utc) THEN 1 ELSE 0 END) AS baseline_eta_mismatch,
                    {cell_checks_sql}
                    SUM(CASE WHEN epoch_us(fa.expected_eta_valid_utc) != epoch_us(fa.dest_eta_valid_time_utc) THEN 1 ELSE 0 END) AS eta_valid_hour_mismatch,
                    SUM(CASE WHEN fa.dest_cell_id IS NOT NULL AND COALESCE(fa.dest_eta_vintage_k, -1) != COALESCE(fa.expected_eta_k, -1) THEN 1 ELSE 0 END) AS eta_k_mismatch,
                    SUM(CASE WHEN fa.dest_eta_vintage_k IS NOT NULL AND epoch_us(fa.dest_eta_nominal_forecast_time_utc) != epoch_us(fa.dest_eta_valid_time_utc - (fa.dest_eta_vintage_k * 24) * INTERVAL 1 HOUR) THEN 1 ELSE 0 END) AS eta_nominal_mismatch,
                    SUM(CASE WHEN fa.dest_eta_nominal_forecast_time_utc IS NOT NULL AND (epoch_us(fa.t_pred_utc) - epoch_us(fa.dest_eta_nominal_forecast_time_utc)) < 6 * 3600 * 1000000::BIGINT THEN 1 ELSE 0 END) AS eta_margin_violations,
                    SUM(CASE WHEN fa.dest_eta_vintage_k = 1 THEN 1 ELSE 0 END) AS n_eta_k1,
                    SUM(CASE WHEN fa.dest_eta_vintage_k = 2 THEN 1 ELSE 0 END) AS n_eta_k2,
                    SUM(CASE WHEN fa.dest_eta_vintage_k IS NULL THEN 1 ELSE 0 END) AS n_eta_knull,
                    MIN(fa.dest_eta_safety_margin_h) AS min_eta_margin_h,
                    MAX(fa.dest_eta_horizon_h) AS max_eta_horizon_h
                FROM chk fa
                {cell_join_sql}
                """,
                [ctx_paths, fa_paths],
            ).fetchone()
            (
                n_fa,
                bad_model,
                t_pred_mis,
                eta_mis,
                curr_cell_mis,
                dest_cell_mis,
                eta_valid_mis,
                eta_k_mis,
                eta_nom_mis,
                eta_margin_viol,
                n_k1,
                n_k2,
                n_knull,
                min_margin_h,
                max_horizon_h,
            ) = fa_res
            violations = {
                "bad_model": int(bad_model),
                "t_pred_mismatch": int(t_pred_mis),
                "baseline_eta_mismatch": int(eta_mis),
                "curr_cell_mismatch": None if curr_cell_mis is None else int(curr_cell_mis),
                "dest_cell_mismatch": None if dest_cell_mis is None else int(dest_cell_mis),
                "eta_valid_hour_mismatch": int(eta_valid_mis),
                "eta_k_mismatch": int(eta_k_mis),
                "eta_nominal_mismatch": int(eta_nom_mis),
                "eta_margin_violations": int(eta_margin_viol),
            }
            nonzero = {k: v for k, v in violations.items() if v is not None and v > 0}
            if nonzero:
                raise InputContractError(f"[{split}] Forecast audit binding/eligibility violations: {nonzero}")
            fa_diag.update(
                {
                    "rows_checked": int(n_fa),
                    "violations": violations,
                    "n_eta_k1": int(n_k1),
                    "n_eta_k2": int(n_k2),
                    "n_eta_knull": int(n_knull),
                    "min_eta_safety_margin_h": None if min_margin_h is None else float(min_margin_h),
                    "max_eta_horizon_h": None if max_horizon_h is None else float(max_horizon_h),
                }
            )

        # 3. Check route_features & route_audit
        rf_res = con.execute(
            """
            SELECT
                COUNT(*) AS n_rows,
                SUM(CASE WHEN route_fog_fraction IS NOT NULL AND NOT isfinite(route_fog_fraction) THEN 1 ELSE 0 END) AS frac_nonfinite,
                SUM(CASE WHEN route_weather_coverage IS NOT NULL AND NOT isfinite(route_weather_coverage) THEN 1 ELSE 0 END) AS cov_nonfinite,
                SUM(CASE WHEN route_fog_fraction < 0.0 OR route_fog_fraction > 1.0 THEN 1 ELSE 0 END) AS frac_oob,
                SUM(CASE WHEN route_weather_coverage < 0.0 OR route_weather_coverage > 1.0 THEN 1 ELSE 0 END) AS cov_oob,
                SUM(CASE WHEN route_fog_fraction IS NOT NULL AND (route_weather_coverage IS NULL OR route_weather_coverage <= 0.0) THEN 1 ELSE 0 END) AS frac_with_nonpos_cov,
                MIN(route_fog_fraction) AS min_frac,
                MAX(route_fog_fraction) AS max_frac,
                MIN(route_weather_coverage) AS min_cov,
                MAX(route_weather_coverage) AS max_cov
            FROM read_parquet($1)
            """,
            [rf_paths],
        ).fetchone()
        (
            n_rf,
            frac_nonfinite,
            cov_nonfinite,
            frac_oob,
            cov_oob,
            frac_with_nonpos_cov,
            min_frac,
            max_frac,
            min_cov,
            max_cov,
        ) = rf_res
        if any(int(x) > 0 for x in (frac_nonfinite, cov_nonfinite, frac_oob, cov_oob, frac_with_nonpos_cov)):
            raise InputContractError(
                f"[{split}] Invalid route weather values: frac_nonfinite={frac_nonfinite}, "
                f"cov_nonfinite={cov_nonfinite}, frac_oob={frac_oob}, cov_oob={cov_oob}, "
                f"frac_with_nonpos_cov={frac_with_nonpos_cov}"
            )

        ra_diag: dict[str, Any] = {"present": bool(ra_paths)}
        if ra_paths:
            ra_res = con.execute(
                """
                SELECT
                    COUNT(*) AS n_joined,
                    SUM(CASE WHEN COALESCE(ra.forecast_model, '') != 'icon_global' THEN 1 ELSE 0 END) AS bad_model,
                    SUM(CASE WHEN ra.route_agg_min_safety_margin_h IS NOT NULL AND ra.route_agg_min_safety_margin_h < 6.0 - 1e-4 THEN 1 ELSE 0 END) AS agg_margin_viol,
                    SUM(CASE WHEN ra.route_mid_safety_margin_h IS NOT NULL AND ra.route_mid_safety_margin_h < 6.0 - 1e-4 THEN 1 ELSE 0 END) AS mid_margin_viol,
                    SUM(CASE WHEN ra.route_n_resolved_stops = 0 AND rf.route_fog_fraction IS NOT NULL THEN 1 ELSE 0 END) AS zero_res_with_frac,
                    SUM(CASE WHEN ra.route_n_resolved_stops > 0 AND (rf.route_weather_coverage IS NULL OR rf.route_weather_coverage <= 0.0) THEN 1 ELSE 0 END) AS pos_res_nonpos_cov,
                    SUM(CASE WHEN ra.route_n_intermediate_stops > 0 AND ABS(rf.route_weather_coverage - (CAST(ra.route_n_resolved_stops AS DOUBLE) / ra.route_n_intermediate_stops)) > 1e-6 THEN 1 ELSE 0 END) AS cov_formula_mismatch,
                    MIN(ra.route_agg_min_safety_margin_h) AS min_agg_margin_h,
                    MIN(ra.route_mid_safety_margin_h) AS min_mid_margin_h
                FROM read_parquet($1) rf
                INNER JOIN read_parquet($2) ra
                    ON CAST(rf.sample_id AS BIGINT) = CAST(ra.sample_id AS BIGINT)
                """,
                [rf_paths, ra_paths],
            ).fetchone()
            (
                n_ra,
                ra_bad_model,
                agg_m_viol,
                mid_m_viol,
                zero_res_frac,
                pos_res_cov,
                cov_mis,
                min_agg_m,
                min_mid_m,
            ) = ra_res
            ra_violations = {
                "bad_model": int(ra_bad_model),
                "agg_margin_violations": int(agg_m_viol),
                "mid_margin_violations": int(mid_m_viol),
                "zero_resolved_with_fraction": int(zero_res_frac),
                "positive_resolved_nonpos_coverage": int(pos_res_cov),
                "coverage_formula_mismatch": int(cov_mis),
            }
            if any(v > 0 for v in ra_violations.values()):
                raise InputContractError(f"[{split}] Route audit violations: {ra_violations}")

            status_rows = con.execute(
                """
                SELECT
                    COALESCE(ra.route_match_status, 'NULL') AS status,
                    COUNT(*) AS rows,
                    SUM(CASE WHEN rf.route_weather_coverage = 1.0 THEN 1 ELSE 0 END) AS full_cov,
                    SUM(CASE WHEN rf.route_weather_coverage > 0.0 AND rf.route_weather_coverage < 1.0 THEN 1 ELSE 0 END) AS partial_cov,
                    SUM(CASE WHEN rf.route_weather_coverage = 0.0 THEN 1 ELSE 0 END) AS zero_cov,
                    SUM(CASE WHEN rf.route_weather_coverage IS NULL THEN 1 ELSE 0 END) AS null_cov
                FROM read_parquet($1) rf
                INNER JOIN read_parquet($2) ra
                    ON CAST(rf.sample_id AS BIGINT) = CAST(ra.sample_id AS BIGINT)
                GROUP BY 1
                ORDER BY 2 DESC, 1 ASC
                """,
                [rf_paths, ra_paths],
            ).fetchall()
            ra_diag.update(
                {
                    "rows_checked": int(n_ra),
                    "violations": ra_violations,
                    "min_agg_safety_margin_h": None if min_agg_m is None else float(min_agg_m),
                    "min_mid_safety_margin_h": None if min_mid_m is None else float(min_mid_m),
                    "route_match_status_breakdown": [
                        {
                            "status": str(r[0]),
                            "rows": int(r[1]),
                            "full_coverage_rows": int(r[2]),
                            "partial_coverage_rows": int(r[3]),
                            "zero_coverage_rows": int(r[4]),
                            "null_coverage_rows": int(r[5]),
                        }
                        for r in status_rows
                    ],
                }
            )

        out["splits"][split] = {
            "forecast_features": {
                "rows": int(n_ff),
                "fog_a_null": int(fa_null),
                "fog_a_0": int(fa_0),
                "fog_a_1": int(fa_1),
                "potential_fog_formula_checked": can_recheck_pfog,
                "potential_fog_formula_mismatches": None if pfog_mis is None else int(pfog_mis),
            },
            "forecast_audit": fa_diag,
            "route_features": {
                "rows": int(n_rf),
                "min_route_fog_fraction": None if min_frac is None else float(min_frac),
                "max_route_fog_fraction": None if max_frac is None else float(max_frac),
                "min_route_weather_coverage": None if min_cov is None else float(min_cov),
                "max_route_weather_coverage": None if max_cov is None else float(max_cov),
            },
            "route_audit": ra_diag,
        }
        logger.info("Verified %s weather snapshot binding & time eligibility (0 violations)", split)

    return out


def _materialize_split(
    con: duckdb.DuckDBPyConnection,
    split: str,
    context_files: Sequence[Path],
    forecast_files: Sequence[Path],
    route_files: Sequence[Path],
    route_audit_files: Sequence[Path],
    target_files: Sequence[Path] | None,
    staging_dir: Path,
    logger: logging.Logger,
) -> list[dict[str, Any]]:
    """Materialize partition Parquets strictly joined by sample_id (never row order) with exact Arrow schemas."""
    ff_paths = [str(p) for p in forecast_files]
    rf_paths = [str(p) for p in route_files]
    ra_paths = [str(p) for p in route_audit_files]

    # Load compact split-wide weather lookup table keyed by sample_id so shuffled partitions always align
    if ra_paths:
        con.execute(
            """
            CREATE OR REPLACE TEMP TABLE _weather_split AS
            SELECT
                CAST(ff.sample_id AS BIGINT) AS sample_id,
                ff.dest_eta_potential_fog_flag,
                CAST(rf.route_fog_fraction AS DOUBLE) AS route_fog_fraction,
                CAST(rf.route_weather_coverage AS DOUBLE) AS route_weather_coverage,
                CAST(ra.route_n_resolved_stops AS BIGINT) AS route_n_resolved_stops
            FROM read_parquet($1) ff
            INNER JOIN read_parquet($2) rf
                ON CAST(ff.sample_id AS BIGINT) = CAST(rf.sample_id AS BIGINT)
            INNER JOIN read_parquet($3) ra
                ON CAST(ff.sample_id AS BIGINT) = CAST(ra.sample_id AS BIGINT)
            """,
            [ff_paths, rf_paths, ra_paths],
        )
    else:
        con.execute(
            """
            CREATE OR REPLACE TEMP TABLE _weather_split AS
            SELECT
                CAST(ff.sample_id AS BIGINT) AS sample_id,
                ff.dest_eta_potential_fog_flag,
                CAST(rf.route_fog_fraction AS DOUBLE) AS route_fog_fraction,
                CAST(rf.route_weather_coverage AS DOUBLE) AS route_weather_coverage,
                CAST(NULL AS BIGINT) AS route_n_resolved_stops
            FROM read_parquet($1) ff
            INNER JOIN read_parquet($2) rf
                ON CAST(ff.sample_id AS BIGINT) = CAST(rf.sample_id AS BIGINT)
            """,
            [ff_paths, rf_paths],
        )

    if target_files is not None:
        tgt_paths = [str(p) for p in target_files]
        con.execute(
            """
            CREATE OR REPLACE TEMP TABLE _train_targets AS
            SELECT
                CAST(sample_id AS BIGINT) AS sample_id,
                CAST(target_delay_change_min AS DOUBLE) AS target_delay_change_min
            FROM read_parquet($1)
            """,
            [tgt_paths],
        )

    feat_dir = staging_dir / split / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir = staging_dir / split / "labels" if target_files is not None else None
    if lbl_dir is not None:
        lbl_dir.mkdir(parents=True, exist_ok=True)

    published_entries: list[dict[str, Any]] = []
    total_rows = 0

    for ctx_path in context_files:
        ctx_q = _sql_quote(ctx_path)
        part_name = f"part-{ctx_path.stem}.parquet"
        raw_tbl = con.sql(
            f"""
            SELECT
                CAST(c.sample_id AS BIGINT) AS sample_id,
                CAST(c.journey_id AS VARCHAR) AS journey_id,
                CAST(c.train_no AS VARCHAR) AS train_no,
                CAST(c.train_type_normalized AS VARCHAR) AS train_type_normalized,
                CAST(c.current_station_code AS VARCHAR) AS current_station_code,
                CAST(c.destination_station_code AS VARCHAR) AS destination_station_code,
                CAST(c.current_zone AS VARCHAR) AS current_zone,
                CAST(c.destination_zone AS VARCHAR) AS destination_zone,
                CAST(c.current_delay_min AS DOUBLE) AS current_delay_min,
                CAST(c.scheduled_segment_duration_min AS DOUBLE) AS scheduled_segment_duration_min,
                c.prediction_timestamp_ist AS prediction_timestamp_ist,
                CAST(c.journey_date AS DATE) AS journey_date,
                w.dest_eta_potential_fog_flag,
                w.route_fog_fraction,
                w.route_weather_coverage,
                w.route_n_resolved_stops
            FROM read_parquet('{ctx_q}') c
            INNER JOIN _weather_split w
                ON CAST(c.sample_id AS BIGINT) = w.sample_id
            ORDER BY CAST(c.sample_id AS BIGINT) ASC
            """
        ).to_arrow_table()

        expected_part_rows = int(pq.ParquetFile(ctx_path).metadata.num_rows)
        if raw_tbl.num_rows != expected_part_rows:
            raise InputContractError(
                f"[{split}] Partition {ctx_path.name} join dropped/duplicated rows: "
                f"expected={expected_part_rows}, got={raw_tbl.num_rows}"
            )

        # Build exact schema-validated Arrow columns
        sample_id_arr = raw_tbl["sample_id"].combine_chunks().cast(pa.int64())
        str_cols = {}
        for col in (
            "journey_id",
            "train_no",
            "train_type_normalized",
            "current_station_code",
            "destination_station_code",
            "current_zone",
            "destination_zone",
        ):
            arr = raw_tbl[col].combine_chunks().cast(pa.string())
            if arr.null_count > 0:
                raise InputContractError(f"[{split}] Partition {ctx_path.name} column {col} has {arr.null_count} nulls.")
            str_cols[col] = arr

        cur_delay_arr = raw_tbl["current_delay_min"].combine_chunks().cast(pa.float64())
        seg_dur_arr = raw_tbl["scheduled_segment_duration_min"].combine_chunks().cast(pa.float64())
        delay_bkt_arr = bucket_delay_array(cur_delay_arr)
        dur_bkt_arr = bucket_duration_array(seg_dur_arr)

        ts_raw = raw_tbl["prediction_timestamp_ist"].combine_chunks()
        if ts_raw.null_count > 0:
            raise InputContractError(f"[{split}] Partition {ctx_path.name} prediction_timestamp_ist has nulls.")
        if not pa.types.is_timestamp(ts_raw.type) or ts_raw.type.tz is None:
            raise InputContractError(
                f"[{split}] Partition {ctx_path.name} prediction_timestamp_ist must be timezone-aware, got {ts_raw.type}"
            )
        ts_ist_arr = ts_raw.cast(pa.timestamp("us", tz="Asia/Kolkata"))

        jdate_arr = raw_tbl["journey_date"].combine_chunks().cast(pa.date32())
        if jdate_arr.null_count > 0:
            raise InputContractError(f"[{split}] Partition {ctx_path.name} journey_date has nulls.")

        fog_a_arr = bucket_fog_a_array(raw_tbl["dest_eta_potential_fog_flag"])
        resolved_arg = raw_tbl["route_n_resolved_stops"] if ra_paths else None
        fog_b_arr, cov_arr = bucket_fog_b_array(
            raw_tbl["route_fog_fraction"],
            raw_tbl["route_weather_coverage"],
            resolved_arg,
        )

        arrays = [
            sample_id_arr,
            str_cols["journey_id"],
            str_cols["train_no"],
            str_cols["train_type_normalized"],
            str_cols["current_station_code"],
            str_cols["destination_station_code"],
            str_cols["current_zone"],
            str_cols["destination_zone"],
            cur_delay_arr,
            seg_dur_arr,
            delay_bkt_arr,
            dur_bkt_arr,
            ts_ist_arr,
            jdate_arr,
            fog_a_arr,
            fog_b_arr,
            cov_arr,
        ]
        validate_feature_columns(FEATURE_COLUMNS)
        feat_table = pa.Table.from_arrays(arrays, schema=FEATURE_SCHEMA)
        if not feat_table.schema.equals(FEATURE_SCHEMA, check_metadata=False):
            raise InputContractError(f"[{split}] Feature schema mismatch on {part_name}: {feat_table.schema}")

        feat_out = feat_dir / part_name
        pq.write_table(feat_table, feat_out, compression="zstd")
        published_entries.append(
            {
                "path": f"{split}/features/{part_name}",
                "bytes": feat_out.stat().st_size,
                "sha256": sha256_file(feat_out),
                "rows": int(feat_table.num_rows),
            }
        )
        total_rows += int(feat_table.num_rows)

        if lbl_dir is not None:
            lbl_raw = con.sql(
                f"""
                SELECT
                    CAST(c.sample_id AS BIGINT) AS sample_id,
                    CAST(t.target_delay_change_min AS DOUBLE) AS target_delay_change_min
                FROM read_parquet('{ctx_q}') c
                INNER JOIN _train_targets t
                    ON CAST(c.sample_id AS BIGINT) = t.sample_id
                ORDER BY CAST(c.sample_id AS BIGINT) ASC
                """
            ).to_arrow_table()
            if lbl_raw.num_rows != expected_part_rows:
                raise InputContractError(
                    f"[train] Label partition {part_name} row mismatch: expected={expected_part_rows}, got={lbl_raw.num_rows}"
                )
            sid_lbl = lbl_raw["sample_id"].combine_chunks().cast(pa.int64())
            if not sid_lbl.equals(sample_id_arr):
                raise InputContractError(f"[train] Label sample_id order/set mismatch with features on {part_name}")
            y_arr = lbl_raw["target_delay_change_min"].combine_chunks().cast(pa.float64())
            if y_arr.null_count > 0 or pc.any(pc.invert(pc.is_finite(y_arr))).as_py():
                raise InputContractError(f"[train] Non-finite or null target_delay_change_min on {part_name}")
            lbl_table = pa.Table.from_arrays([sid_lbl, y_arr], schema=LABEL_SCHEMA)
            lbl_out = lbl_dir / part_name
            pq.write_table(lbl_table, lbl_out, compression="zstd")
            published_entries.append(
                {
                    "path": f"train/labels/{part_name}",
                    "bytes": lbl_out.stat().st_size,
                    "sha256": sha256_file(lbl_out),
                    "rows": int(lbl_table.num_rows),
                }
            )

    con.execute("DROP TABLE IF EXISTS _weather_split")
    con.execute("DROP TABLE IF EXISTS _train_targets")
    gc.collect()
    logger.info("Materialized %s (%d partitions, %d rows)", split, len(context_files), total_rows)
    return published_entries


def _compute_coverage_and_shifts(
    con: duckdb.DuckDBPyConnection,
    staging_dir: Path,
    sources: ResolvedSources,
    logger: logging.Logger,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compute prevalence, coverage, null reasons, adjacent/partial coverage, and distribution shifts."""
    rows_out: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}

    for split in ("train", "validation"):
        feat_glob = _sql_quote(staging_dir / split / "features" / "part-*.parquet")
        ra_paths = [str(p) for p in sources.route_audit_files[split]]

        if ra_paths:
            ra_list_sql = "[" + ", ".join(f"'{_sql_quote(p)}'" for p in ra_paths) + "]"
            con.execute(
                f"""
                CREATE OR REPLACE TEMP VIEW _cov_view AS
                SELECT
                    f.*,
                    CAST(f.prediction_timestamp_ist AT TIME ZONE 'Asia/Kolkata' AS DATE) AS pred_ist_date,
                    ra.route_match_status,
                    ra.route_n_intermediate_stops,
                    ra.route_n_resolved_stops
                FROM read_parquet('{feat_glob}') f
                INNER JOIN read_parquet({ra_list_sql}) ra
                    ON f.sample_id = CAST(ra.sample_id AS BIGINT)
                """
            )
            adj_expr = "SUM(CASE WHEN route_match_status = 'matched_adjacent_no_intermediate' THEN 1 ELSE 0 END)"
        else:
            con.execute(
                f"""
                CREATE OR REPLACE TEMP VIEW _cov_view AS
                SELECT
                    f.*,
                    CAST(f.prediction_timestamp_ist AT TIME ZONE 'Asia/Kolkata' AS DATE) AS pred_ist_date,
                    CAST(NULL AS VARCHAR) AS route_match_status,
                    CAST(NULL AS BIGINT) AS route_n_intermediate_stops,
                    CAST(NULL AS BIGINT) AS route_n_resolved_stops
                FROM read_parquet('{feat_glob}') f
                """
            )
            adj_expr = "CAST(0 AS BIGINT)"

        def _query_slice(section: str, slice_key: str, group_expr: str) -> list[dict[str, Any]]:
            q = f"""
            SELECT
                {group_expr} AS slice_value,
                COUNT(*) AS rows,
                COUNT(DISTINCT journey_id) AS journeys,
                COUNT(DISTINCT journey_date) AS journey_dates,
                SUM(CASE WHEN fog_a IS NOT NULL THEN 1 ELSE 0 END) AS fog_a_valid,
                SUM(CASE WHEN fog_a IS NULL THEN 1 ELSE 0 END) AS fog_a_null,
                SUM(CASE WHEN fog_a = 0 THEN 1 ELSE 0 END) AS fog_a_0,
                SUM(CASE WHEN fog_a = 1 THEN 1 ELSE 0 END) AS fog_a_1,
                SUM(CASE WHEN fog_b IS NOT NULL THEN 1 ELSE 0 END) AS fog_b_valid,
                SUM(CASE WHEN fog_b IS NULL THEN 1 ELSE 0 END) AS fog_b_null,
                SUM(CASE WHEN fog_b = 0 THEN 1 ELSE 0 END) AS fog_b_0,
                SUM(CASE WHEN fog_b = 1 THEN 1 ELSE 0 END) AS fog_b_1,
                SUM(CASE WHEN fog_b = 2 THEN 1 ELSE 0 END) AS fog_b_2,
                SUM(CASE WHEN route_weather_coverage > 0.0 AND route_weather_coverage < 1.0 THEN 1 ELSE 0 END) AS partial_cov,
                SUM(CASE WHEN route_weather_coverage = 1.0 THEN 1 ELSE 0 END) AS full_cov,
                SUM(CASE WHEN route_weather_coverage = 0.0 THEN 1 ELSE 0 END) AS zero_cov,
                SUM(CASE WHEN route_weather_coverage IS NULL THEN 1 ELSE 0 END) AS null_cov,
                {adj_expr} AS adjacent_rows
            FROM _cov_view
            GROUP BY 1
            ORDER BY 1 ASC
            """
            res = con.execute(q).fetchall()
            out_list = []
            for r in res:
                n = int(r[1])
                fa_v = int(r[4])
                fb_v = int(r[8])
                rec = {
                    "section": section,
                    "split": split,
                    "slice_key": slice_key,
                    "slice_value": str(r[0]),
                    "rows": n,
                    "journeys": int(r[2]),
                    "journey_dates": int(r[3]),
                    "fog_a_valid": fa_v,
                    "fog_a_null": int(r[5]),
                    "fog_a_coverage_pct": round(100.0 * fa_v / n, 4) if n else 0.0,
                    "fog_a_0": int(r[6]),
                    "fog_a_1": int(r[7]),
                    "fog_a_1_rate_of_valid_pct": round(100.0 * int(r[7]) / fa_v, 4) if fa_v else None,
                    "fog_b_valid": fb_v,
                    "fog_b_null": int(r[9]),
                    "fog_b_coverage_pct": round(100.0 * fb_v / n, 4) if n else 0.0,
                    "fog_b_0": int(r[10]),
                    "fog_b_1": int(r[11]),
                    "fog_b_2": int(r[12]),
                    "fog_b_1_rate_of_valid_pct": round(100.0 * int(r[11]) / fb_v, 4) if fb_v else None,
                    "fog_b_2_rate_of_valid_pct": round(100.0 * int(r[12]) / fb_v, 4) if fb_v else None,
                    "partial_coverage_rows": int(r[13]),
                    "partial_coverage_pct": round(100.0 * int(r[13]) / n, 4) if n else 0.0,
                    "full_coverage_rows": int(r[14]),
                    "zero_coverage_rows": int(r[15]),
                    "null_coverage_rows": int(r[16]),
                    "adjacent_route_rows": int(r[17]),
                }
                out_list.append(rec)
                rows_out.append(rec)
            return out_list

        overall = _query_slice("overall", "all", "'all'")[0]
        by_dur = _query_slice("by_duration_bucket", "duration_bucket", "CAST(duration_bucket AS VARCHAR)")
        by_type = _query_slice("by_train_type", "train_type_normalized", "train_type_normalized")
        by_day = _query_slice("by_ist_day", "pred_ist_date", "CAST(pred_ist_date AS VARCHAR)")
        by_status = (
            _query_slice("by_route_match_status", "route_match_status", "COALESCE(route_match_status, 'NULL')")
            if ra_paths
            else []
        )

        # Partial coverage breakdown for fog_b
        partial_fog_b = con.execute(
            """
            SELECT
                COUNT(*) AS rows,
                SUM(CASE WHEN fog_b = 0 THEN 1 ELSE 0 END) AS b0,
                SUM(CASE WHEN fog_b = 1 THEN 1 ELSE 0 END) AS b1,
                SUM(CASE WHEN fog_b = 2 THEN 1 ELSE 0 END) AS b2,
                AVG(route_weather_coverage) AS mean_cov,
                MIN(route_weather_coverage) AS min_cov,
                MAX(route_weather_coverage) AS max_cov
            FROM _cov_view
            WHERE route_weather_coverage > 0.0 AND route_weather_coverage < 1.0
            """
        ).fetchone()

        summary[split] = {
            "overall": overall,
            "partial_coverage_detail": {
                "rows": int(partial_fog_b[0]),
                "fog_b_0": int(partial_fog_b[1] or 0),
                "fog_b_1": int(partial_fog_b[2] or 0),
                "fog_b_2": int(partial_fog_b[3] or 0),
                "mean_coverage": None if partial_fog_b[4] is None else round(float(partial_fog_b[4]), 6),
                "min_coverage": None if partial_fog_b[5] is None else round(float(partial_fog_b[5]), 6),
                "max_coverage": None if partial_fog_b[6] is None else round(float(partial_fog_b[6]), 6),
            },
            "by_duration_bucket": by_dur,
            "by_train_type": by_type,
            "by_ist_day_count": len(by_day),
            "by_ist_day": by_day,
            "by_route_match_status": by_status,
        }
        con.execute("DROP VIEW IF EXISTS _cov_view")

    logger.info("Computed coverage, null reasons, and train/validation distribution shifts (%d CSV rows)", len(rows_out))
    return rows_out, summary


def _compute_support_and_masks(
    con: duckdb.DuckDBPyConnection,
    staging_dir: Path,
    sources: ResolvedSources,
    logger: logging.Logger,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compute 5-level weather-conditioned support, date concentration, eligible masks, and overlap (no val labels)."""
    tr_glob = _sql_quote(staging_dir / "train" / "features" / "part-*.parquet")
    va_glob = _sql_quote(staging_dir / "validation" / "features" / "part-*.parquet")

    con.execute(f"CREATE OR REPLACE TEMP VIEW _tr_f AS SELECT * FROM read_parquet('{tr_glob}')")
    con.execute(f"CREATE OR REPLACE TEMP VIEW _va_f AS SELECT * FROM read_parquet('{va_glob}')")

    # 1. Verify ordinary H4 key counts against frozen H4 L1..L5.parquet
    h4_parity: dict[str, Any] = {}
    for lvl in H5_LEVELS:
        keys = H5_LEVEL_KEYS[lvl]
        key_cols = ", ".join(keys)
        join_cond = " AND ".join(f"a.{k} = b.{k}" for k in keys)
        h4_tbl = _sql_quote(sources.h4_dir / f"{lvl}.parquet")
        parity = con.execute(
            f"""
            WITH calc AS (
                SELECT {key_cols},
                       COUNT(*) AS sample_count,
                       COUNT(DISTINCT journey_id) AS journey_count
                FROM _tr_f
                GROUP BY {key_cols}
            ),
            h4 AS (
                SELECT {key_cols}, sample_count, journey_count
                FROM read_parquet('{h4_tbl}')
            )
            SELECT
                (SELECT COUNT(*) FROM calc) AS calc_groups,
                (SELECT COUNT(*) FROM h4) AS h4_groups,
                (SELECT COUNT(*) FROM calc a INNER JOIN h4 b ON {join_cond}) AS matched_groups,
                (SELECT COUNT(*) FROM calc a INNER JOIN h4 b ON {join_cond}
                 WHERE a.sample_count != b.sample_count OR a.journey_count != b.journey_count) AS count_mismatches
            """
        ).fetchone()
        calc_g, h4_g, match_g, cnt_mis = [int(x) for x in parity]
        if calc_g != h4_g or match_g != h4_g or cnt_mis != 0:
            raise InputContractError(
                f"Ordinary key parity mismatch vs frozen H4 {lvl}.parquet: "
                f"calc={calc_g}, h4={h4_g}, matched={match_g}, count_mismatches={cnt_mis}"
            )
        h4_parity[lvl] = {
            "groups": h4_g,
            "exact_match_with_h4": True,
        }

    # 2. Compute per-level weather-conditioned support for H5-A (fog_a) and H5-B (fog_b)
    support_rows: list[dict[str, Any]] = []
    level_summary: dict[str, dict[str, Any]] = {"H5-A": {}, "H5-B": {}}

    # We'll accumulate validation eligibility bits in a lightweight temp table keyed by sample_id
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE _va_masks AS
        SELECT
            sample_id,
            journey_id,
            fog_a,
            fog_b,
            CAST(0 AS INTEGER) AS mask_a,
            CAST(0 AS INTEGER) AS mask_b,
            CAST(0 AS INTEGER) AS ord_mask
        FROM _va_f
        """
    )

    for lvl in H5_LEVELS:
        keys = H5_LEVEL_KEYS[lvl]
        key_cols = ", ".join(keys)
        bit_val = 1 << H5_LEVEL_BITS[lvl]
        h4_tbl = _sql_quote(sources.h4_dir / f"{lvl}.parquet")
        join_ord = " AND ".join(f"v.{k} = h.{k}" for k in keys)

        # Update ordinary H4 presence mask
        con.execute(
            f"""
            UPDATE _va_masks
            SET ord_mask = ord_mask + {bit_val}
            WHERE sample_id IN (
                SELECT v.sample_id
                FROM _va_f v
                INNER JOIN read_parquet('{h4_tbl}') h ON {join_ord}
            )
            """
        )

        for model_name, weather_col, categories in (
            ("H5-A", "fog_a", (0, 1)),
            ("H5-B", "fog_b", (0, 1, 2)),
        ):
            mask_col = "mask_a" if model_name == "H5-A" else "mask_b"
            con.execute(
                f"""
                CREATE OR REPLACE TEMP TABLE _tr_grp AS
                SELECT
                    {key_cols},
                    {weather_col} AS weather_bucket,
                    COUNT(*) AS sample_count,
                    COUNT(DISTINCT journey_id) AS journey_count,
                    COUNT(DISTINCT journey_date) AS date_count
                FROM _tr_f
                WHERE {weather_col} IS NOT NULL
                GROUP BY {key_cols}, {weather_col}
                """
            )

            # Update validation eligibility mask: ordinary H4 exists AND weather_bucket non-null AND nw >= 3
            join_w = " AND ".join(f"v.{k} = g.{k}" for k in keys) + f" AND v.{weather_col} = g.weather_bucket"
            con.execute(
                f"""
                UPDATE _va_masks
                SET {mask_col} = {mask_col} + {bit_val}
                WHERE sample_id IN (
                    SELECT v.sample_id
                    FROM _va_f v
                    INNER JOIN read_parquet('{h4_tbl}') h ON {join_ord}
                    INNER JOIN _tr_grp g ON {join_w}
                    WHERE v.{weather_col} IS NOT NULL AND g.journey_count >= {MIN_WEATHER_JOURNEY_SUPPORT}
                )
                """
            )

            # Compute train group stats & validation match stats (overall + per weather bucket)
            bucket_filters: list[tuple[str, str, str]] = [("all", "TRUE", "TRUE")] + [
                (str(cat), f"weather_bucket = {cat}", f"v.{weather_col} = {cat}") for cat in categories
            ]

            lvl_cat_stats: dict[str, Any] = {}
            for cat_label, tr_cond, va_cond in bucket_filters:
                tr_row = con.execute(
                    f"""
                    SELECT
                        COUNT(*) AS train_groups,
                        SUM(sample_count) AS train_rows,
                        SUM(CASE WHEN journey_count BETWEEN 1 AND 2 THEN 1 ELSE 0 END) AS tr_grp_1_2,
                        SUM(CASE WHEN journey_count BETWEEN 3 AND 9 THEN 1 ELSE 0 END) AS tr_grp_3_9,
                        SUM(CASE WHEN journey_count >= 10 THEN 1 ELSE 0 END) AS tr_grp_ge10,
                        SUM(CASE WHEN journey_count BETWEEN 1 AND 2 THEN sample_count ELSE 0 END) AS tr_rows_1_2,
                        SUM(CASE WHEN journey_count BETWEEN 3 AND 9 THEN sample_count ELSE 0 END) AS tr_rows_3_9,
                        SUM(CASE WHEN journey_count >= 10 THEN sample_count ELSE 0 END) AS tr_rows_ge10,
                        SUM(CASE WHEN date_count = 1 THEN 1 ELSE 0 END) AS tr_grp_1_date,
                        SUM(CASE WHEN date_count <= 2 THEN 1 ELSE 0 END) AS tr_grp_le2_dates,
                        SUM(CASE WHEN date_count = 1 THEN sample_count ELSE 0 END) AS tr_rows_1_date,
                        MEDIAN(date_count) AS median_date_count,
                        QUANTILE_CONT(date_count, 0.9) AS p90_date_count,
                        MAX(date_count) AS max_date_count,
                        MEDIAN(journey_count) AS median_journey_count,
                        MAX(journey_count) AS max_journey_count
                    FROM _tr_grp
                    WHERE {tr_cond}
                    """
                ).fetchone()

                va_row = con.execute(
                    f"""
                    WITH m AS (
                        SELECT
                            v.sample_id,
                            v.journey_id,
                            v.{weather_col} AS wb,
                            CASE WHEN h.journey_count IS NOT NULL THEN 1 ELSE 0 END AS has_ord,
                            COALESCE(g.journey_count, 0) AS nw,
                            COALESCE(g.date_count, 0) AS tr_dc
                        FROM _va_f v
                        LEFT JOIN read_parquet('{h4_tbl}') h ON {join_ord}
                        LEFT JOIN _tr_grp g ON {join_w}
                        WHERE {va_cond}
                    )
                    SELECT
                        COUNT(*) AS val_rows,
                        COUNT(DISTINCT journey_id) AS val_journeys,
                        SUM(CASE WHEN wb IS NOT NULL THEN 1 ELSE 0 END) AS val_weather_nonnull,
                        SUM(has_ord) AS val_ord_present,
                        SUM(CASE WHEN wb IS NOT NULL AND nw = 0 THEN 1 ELSE 0 END) AS val_nw_0,
                        SUM(CASE WHEN wb IS NOT NULL AND nw BETWEEN 1 AND 2 THEN 1 ELSE 0 END) AS val_nw_1_2,
                        SUM(CASE WHEN wb IS NOT NULL AND nw BETWEEN 3 AND 9 THEN 1 ELSE 0 END) AS val_nw_3_9,
                        SUM(CASE WHEN wb IS NOT NULL AND nw >= 10 THEN 1 ELSE 0 END) AS val_nw_ge10,
                        SUM(CASE WHEN wb IS NOT NULL AND has_ord = 1 AND nw >= {MIN_WEATHER_JOURNEY_SUPPORT} THEN 1 ELSE 0 END) AS val_eligible,
                        COUNT(DISTINCT CASE WHEN wb IS NOT NULL AND has_ord = 1 AND nw >= {MIN_WEATHER_JOURNEY_SUPPORT} THEN journey_id END) AS val_eligible_journeys,
                        SUM(CASE WHEN wb IS NOT NULL AND has_ord = 1 AND nw >= {MIN_WEATHER_JOURNEY_SUPPORT} AND tr_dc <= 2 THEN 1 ELSE 0 END) AS val_eligible_le2_tr_dates
                    FROM m
                    """
                ).fetchone()

                tr_groups = int(tr_row[0] or 0)
                tr_rows_cnt = int(tr_row[1] or 0)
                va_rows = int(va_row[0] or 0)
                va_wnn = int(va_row[2] or 0)
                va_elig = int(va_row[8] or 0)

                rec = {
                    "model": model_name,
                    "level": lvl,
                    "weather_bucket": cat_label,
                    "train_groups": tr_groups,
                    "train_rows": tr_rows_cnt,
                    "train_groups_nw_1_2": int(tr_row[2] or 0),
                    "train_groups_nw_3_9": int(tr_row[3] or 0),
                    "train_groups_nw_ge10": int(tr_row[4] or 0),
                    "train_rows_nw_1_2": int(tr_row[5] or 0),
                    "train_rows_nw_3_9": int(tr_row[6] or 0),
                    "train_rows_nw_ge10": int(tr_row[7] or 0),
                    "train_groups_1_date": int(tr_row[8] or 0),
                    "train_groups_le2_dates": int(tr_row[9] or 0),
                    "train_rows_in_1_date_groups": int(tr_row[10] or 0),
                    "train_share_groups_1_date_pct": round(100.0 * int(tr_row[8] or 0) / tr_groups, 4) if tr_groups else None,
                    "train_median_date_count": None if tr_row[11] is None else float(tr_row[11]),
                    "train_p90_date_count": None if tr_row[12] is None else round(float(tr_row[12]), 4),
                    "train_max_date_count": None if tr_row[13] is None else int(tr_row[13]),
                    "train_median_journey_count": None if tr_row[14] is None else float(tr_row[14]),
                    "train_max_journey_count": None if tr_row[15] is None else int(tr_row[15]),
                    "val_rows": va_rows,
                    "val_journeys": int(va_row[1] or 0),
                    "val_weather_nonnull_rows": va_wnn,
                    "val_ordinary_h4_present_rows": int(va_row[3] or 0),
                    "val_nw_0_rows": int(va_row[4] or 0),
                    "val_nw_1_2_rows": int(va_row[5] or 0),
                    "val_nw_3_9_rows": int(va_row[6] or 0),
                    "val_nw_ge10_rows": int(va_row[7] or 0),
                    "val_eligible_rows": va_elig,
                    "val_eligible_pct_of_all": round(100.0 * va_elig / va_rows, 4) if va_rows else 0.0,
                    "val_eligible_pct_of_nonnull": round(100.0 * va_elig / va_wnn, 4) if va_wnn else None,
                    "val_eligible_journeys": int(va_row[9] or 0),
                    "val_eligible_le2_train_dates_rows": int(va_row[10] or 0),
                }
                support_rows.append(rec)
                lvl_cat_stats[cat_label] = rec

            level_summary[model_name][lvl] = lvl_cat_stats
            con.execute("DROP TABLE IF EXISTS _tr_grp")

    # 3. Eligible masks & H5-A / H5-B overlap on validation
    overlap_row = con.execute(
        """
        SELECT
            COUNT(*) AS total,
            SUM(CASE WHEN ord_mask = 0 THEN 1 ELSE 0 END) AS no_ord_m0_fallback,
            SUM(CASE WHEN mask_a > 0 THEN 1 ELSE 0 END) AS a_any_elig,
            SUM(CASE WHEN mask_b > 0 THEN 1 ELSE 0 END) AS b_any_elig,
            SUM(CASE WHEN mask_a > 0 AND mask_b > 0 THEN 1 ELSE 0 END) AS both_elig,
            SUM(CASE WHEN mask_a > 0 AND mask_b = 0 THEN 1 ELSE 0 END) AS only_a_elig,
            SUM(CASE WHEN mask_a = 0 AND mask_b > 0 THEN 1 ELSE 0 END) AS only_b_elig,
            SUM(CASE WHEN mask_a = 0 AND mask_b = 0 THEN 1 ELSE 0 END) AS neither_elig
        FROM _va_masks
        """
    ).fetchone()
    va_tot = int(overlap_row[0])
    per_level_overlap: dict[str, Any] = {}
    for lvl in H5_LEVELS:
        b = 1 << H5_LEVEL_BITS[lvl]
        r = con.execute(
            f"""
            SELECT
                SUM(CASE WHEN (mask_a & {b}) > 0 AND (mask_b & {b}) > 0 THEN 1 ELSE 0 END) AS both_elig,
                SUM(CASE WHEN (mask_a & {b}) > 0 AND (mask_b & {b}) = 0 THEN 1 ELSE 0 END) AS only_a,
                SUM(CASE WHEN (mask_a & {b}) = 0 AND (mask_b & {b}) > 0 THEN 1 ELSE 0 END) AS only_b,
                SUM(CASE WHEN (mask_a & {b}) = 0 AND (mask_b & {b}) = 0 THEN 1 ELSE 0 END) AS neither
            FROM _va_masks
            """
        ).fetchone()
        per_level_overlap[lvl] = {
            "both_eligible": int(r[0]),
            "only_h5_a_eligible": int(r[1]),
            "only_h5_b_eligible": int(r[2]),
            "neither_eligible": int(r[3]),
        }

    mask_dist_a = con.execute(
        "SELECT mask_a, COUNT(*) AS rows FROM _va_masks GROUP BY 1 ORDER BY 2 DESC, 1 ASC"
    ).fetchall()
    mask_dist_b = con.execute(
        "SELECT mask_b, COUNT(*) AS rows FROM _va_masks GROUP BY 1 ORDER BY 2 DESC, 1 ASC"
    ).fetchall()

    con.execute("DROP TABLE IF EXISTS _va_masks")
    con.execute("DROP VIEW IF EXISTS _tr_f")
    con.execute("DROP VIEW IF EXISTS _va_f")

    diag = {
        "h4_ordinary_key_parity": h4_parity,
        "min_weather_journey_support": MIN_WEATHER_JOURNEY_SUPPORT,
        "levels": level_summary,
        "validation_masks_and_overlap": {
            "validation_rows": va_tot,
            "no_ordinary_h4_history_m0_fallback_rows": int(overlap_row[1]),
            "h5_a_any_level_eligible_rows": int(overlap_row[2]),
            "h5_a_any_level_eligible_pct": round(100.0 * int(overlap_row[2]) / va_tot, 4) if va_tot else 0.0,
            "h5_b_any_level_eligible_rows": int(overlap_row[3]),
            "h5_b_any_level_eligible_pct": round(100.0 * int(overlap_row[3]) / va_tot, 4) if va_tot else 0.0,
            "both_a_and_b_eligible_rows": int(overlap_row[4]),
            "only_a_eligible_rows": int(overlap_row[5]),
            "only_b_eligible_rows": int(overlap_row[6]),
            "neither_eligible_rows": int(overlap_row[7]),
            "per_level_overlap": per_level_overlap,
            "mask_a_distribution": [{"mask": int(m), "rows": int(c)} for m, c in mask_dist_a],
            "mask_b_distribution": [{"mask": int(m), "rows": int(c)} for m, c in mask_dist_b],
        },
    }
    logger.info("Computed 5-level weather-conditioned support, date concentration, masks, and overlap")
    return support_rows, diag


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        path.write_text("", encoding="utf-8")
        return {"path": path.name, "bytes": 0, "sha256": sha256_file(path), "rows": 0}
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    return {
        "path": path.name,
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "rows": len(rows),
    }


def _render_input_report(
    *,
    sources: ResolvedSources,
    audit_payload: Mapping[str, Any],
) -> str:
    cov = audit_payload["coverage_summary"]
    tr_o = cov["train"]["overall"]
    va_o = cov["validation"]["overall"]
    sup = audit_payload["support_summary"]
    ov = sup["validation_masks_and_overlap"]

    lines: list[str] = [
        f"# Fog Mode H5 (`{CONTRACT_VERSION}`) — Input Preparation Audit & Diagnostics Report",
        "",
        "## 1. Release Identity & Source Provenance",
        f"- **Contract / Release / Run ID:** `{CONTRACT_VERSION}` / `{RELEASE_NAME}` / `{RUN_ID}`",
        f"- **Data ID:** `{sources.data_id}` (`{sources.data_id_binding_mode}`)",
        f"- **Permitted V2.2 Subset Digest:** `{sources.permitted_inventory_sha256}`",
        f"- **Frozen H4 Manifest SHA-256:** `{sources.h4_manifest_sha256}` (all L1–L5 table hashes verified)",
        f"- **V2.2 Root:** `{sources.v22_root}`",
        f"- **Weather V2 Root:** `{sources.weather_root}`",
        f"- **Weather V2 Inventory SHA-256:** `{sources.diagnostics['weather_v2']['weather_inventory_sha256']}`",
        "- **Sealed Data Compliance:** `test/`, `boundary_quarantine/`, and `targets/validation/` were never listed, globbed, read, or hashed.",
        "",
        "## 2. Membership, Alignment & Context Reconciliation",
        f"- **Train:** {tr_o['rows']:,} pairs, {tr_o['journeys']:,} journeys, {tr_o['journey_dates']} journey dates, {audit_payload['membership']['splits']['train']['partitions']} partitions.",
        f"- **Validation:** {va_o['rows']:,} pairs, {va_o['journeys']:,} journeys, {audit_payload['membership']['splits']['validation']['train_numbers']:,} train numbers, {va_o['journey_dates']} journey dates, {audit_payload['membership']['splits']['validation']['partitions']} partitions.",
        f"- **Global 1:1 Membership & Cross-Split Overlap:** 0 missing/unexpected/duplicate `sample_id`s across context, forecast_features, route_features, audit tables, and train targets; 0 cross-split `sample_id` or `journey_id` overlap.",
        f"- **Train Target Residual Check:** max `|target_delay_change_min - (target_arrival_delay_min - current_delay_min)|` = `{audit_payload['membership']['train_target_alignment']['max_residual_abs_error_min']:.2e}` min (0 mismatches, 0 sign mismatches, 0 `destination_event_id` mismatches).",
        f"- **21 vs 24 Column Context Reconciliation:** Local `V2.2/Release/context` contains {audit_payload['context_schema']['train']['n_columns']} columns (including `train_type_normalized`, `suspicious_arrival`, `weather_mapping_valid`). Weather V2 snapshot binding verified 0 mismatches across all {tr_o['rows'] + va_o['rows']:,} rows on `t_pred_utc`, `baseline_eta_utc`, and station grid cells.",
        "",
        "## 3. Weather Time Eligibility, Generating Logic & Caveats",
        "- **Forecast Source:** Open-Meteo Previous Runs API (`icon_global`, 0.125° grid). No ERA5 reanalysis used.",
        "- **Time Eligibility:** Verified 0 safety-margin violations (`>= 6.0h` nominal margin), 0 UTC floor-hour mismatches, 0 vintage `k` rule mismatches (`k=1` for `h<=18h`, `k=2` for `18h<h<=42h`), and 0 `dest_eta_potential_fog_flag` formula mismatches (`DPD < 2°C`, `RH > 90%`, `wind < 10 km/h`).",
        "- **Caveat (Provenance):** Open-Meteo Previous Runs does not expose per-value historical publication timestamps; nominal 24h/48h lead times with a 6h safety margin are assumed. Live future-hour population on the Previous Runs endpoint remains unverified.",
        "",
        "## 4. Weather Prevalence, Coverage & Train → Validation Winter Shift",
        "| Metric | Train (Dec 2025) | Validation (Jan 1–15 2026) |",
        "|---|---:|---:|",
        f"| Rows | {tr_o['rows']:,} | {va_o['rows']:,} |",
        f"| `fog_a` valid coverage | {tr_o['fog_a_valid']:,} ({tr_o['fog_a_coverage_pct']:.4f}%) | {va_o['fog_a_valid']:,} ({va_o['fog_a_coverage_pct']:.4f}%) |",
        f"| `fog_a = 0` (clear) | {tr_o['fog_a_0']:,} | {va_o['fog_a_0']:,} |",
        f"| `fog_a = 1` (potential fog) | {tr_o['fog_a_1']:,} ({tr_o['fog_a_1_rate_of_valid_pct']:.2f}%) | {va_o['fog_a_1']:,} ({va_o['fog_a_1_rate_of_valid_pct']:.2f}%) |",
        f"| `fog_b` valid coverage (`cov > 0`) | {tr_o['fog_b_valid']:,} ({tr_o['fog_b_coverage_pct']:.4f}%) | {va_o['fog_b_valid']:,} ({va_o['fog_b_coverage_pct']:.4f}%) |",
        f"| `fog_b = 0` (`frac == 0`) | {tr_o['fog_b_0']:,} | {va_o['fog_b_0']:,} |",
        f"| `fog_b = 1` (`0 < frac < 0.5`) | {tr_o['fog_b_1']:,} ({tr_o['fog_b_1_rate_of_valid_pct']:.2f}% of valid) | {va_o['fog_b_1']:,} ({va_o['fog_b_1_rate_of_valid_pct']:.2f}% of valid) |",
        f"| `fog_b = 2` (`0.5 <= frac <= 1`) | {tr_o['fog_b_2']:,} ({tr_o['fog_b_2_rate_of_valid_pct']:.2f}% of valid) | {va_o['fog_b_2']:,} ({va_o['fog_b_2_rate_of_valid_pct']:.2f}% of valid) |",
        f"| `fog_b` null (missing / zero cov) | {tr_o['fog_b_null']:,} (zero cov: {tr_o['zero_coverage_rows']:,}, null cov: {tr_o['null_coverage_rows']:,}) | {va_o['fog_b_null']:,} (zero cov: {va_o['zero_coverage_rows']:,}, null cov: {va_o['null_coverage_rows']:,}) |",
        f"| Adjacent routes (no intermediates) | {tr_o['adjacent_route_rows']:,} | {va_o['adjacent_route_rows']:,} |",
        f"| Partial route coverage (`0 < cov < 1`) | {tr_o['partial_coverage_rows']:,} ({tr_o['partial_coverage_pct']:.2f}%) | {va_o['partial_coverage_rows']:,} ({va_o['partial_coverage_pct']:.2f}%) |",
        "",
        "## 5. Five-Level Weather-Conditioned Support on Validation (No Labels Used)",
        f"- **Minimum weather journey support threshold:** `nw >= {MIN_WEATHER_JOURNEY_SUPPORT}` (ordinary H4 key parity verified 100% across L1–L5).",
        f"- **Validation eligibility overlap (any level):** Both A & B eligible = {ov['both_a_and_b_eligible_rows']:,}; Only A = {ov['only_a_eligible_rows']:,}; Only B = {ov['only_b_eligible_rows']:,}; Neither = {ov['neither_eligible_rows']:,}; No ordinary H4 history (M0 fallback) = {ov['no_ordinary_h4_history_m0_fallback_rows']:,}.",
        "",
        "| Model | Level | Train Groups | Train Grp `1–2` | Train Grp `3–9` | Train Grp `>=10` | Train Grp 1-Date % | Val `nw=0` | Val `nw=1–2` | Val `nw=3–9` | Val `nw>=10` | Val Eligible (`nw>=3` & H4) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model_name in ("H5-A", "H5-B"):
        for lvl in H5_LEVELS:
            s = sup["levels"][model_name][lvl]["all"]
            d1_pct = f"{s['train_share_groups_1_date_pct']:.2f}%" if s["train_share_groups_1_date_pct"] is not None else "N/A"
            lines.append(
                f"| {model_name} | {lvl} | {s['train_groups']:,} | {s['train_groups_nw_1_2']:,} | "
                f"{s['train_groups_nw_3_9']:,} | {s['train_groups_nw_ge10']:,} | {d1_pct} | "
                f"{s['val_nw_0_rows']:,} | {s['val_nw_1_2_rows']:,} | {s['val_nw_3_9_rows']:,} | "
                f"{s['val_nw_ge10_rows']:,} | {s['val_eligible_rows']:,} ({s['val_eligible_pct_of_all']:.2f}%) |"
            )

    lines.extend(
        [
            "",
            "See `coverage.csv` for duration-bucket, train-type, and daily IST shifts, and `support.csv` for per-category support and date concentration.",
            "",
        ]
    )
    return "\n".join(lines)


def _reread_verify_staging(staging_dir: Path, file_entries: Sequence[Mapping[str, Any]], logger: logging.Logger) -> None:
    """Reread every written Parquet file in staging to verify exact schema, non-corruption, and SHA-256."""
    for entry in file_entries:
        rel = entry["path"]
        p = staging_dir / rel
        if not p.is_file():
            raise InputContractError(f"Staging verification failed: missing {p}")
        if p.stat().st_size != entry["bytes"]:
            raise InputContractError(f"Staging byte mismatch on reread for {rel}")
        if sha256_file(p) != entry["sha256"]:
            raise InputContractError(f"Staging SHA-256 mismatch on reread for {rel}")
        if rel.endswith(".parquet"):
            pf = pq.ParquetFile(p)
            if int(pf.metadata.num_rows) != entry["rows"]:
                raise InputContractError(f"Staging row count mismatch on reread for {rel}")
            sch = pf.schema_arrow
            if "/features/" in rel:
                if not sch.equals(FEATURE_SCHEMA, check_metadata=False):
                    raise InputContractError(f"Reread feature schema mismatch on {rel}: {sch}")
            elif rel.startswith("train/labels/"):
                if not sch.equals(LABEL_SCHEMA, check_metadata=False):
                    raise InputContractError(f"Reread label schema mismatch on {rel}: {sch}")
    logger.info("Reread & schema-verified all %d staged output files", len(file_entries))


def run_inputs_pipeline(
    *,
    repo_root: Path,
    out_dir: Path,
    v22_root: Path | None = None,
    stage3c_audit_path: Path | None = None,
    h4_dir: Path | None = None,
    weather_root: Path | None = None,
    weather_extra_roots: Sequence[Path] = (),
    expected_data_id: str | None = EXPECTED_STAGE3C_DATA_ID,
    expected_h4_manifest_sha256: str | None = EXPECTED_H4_MANIFEST_SHA256,
    require_stage3c_audit: bool = True,
    enforce_release_counts: bool = True,
    memory_limit: str = "1.5GB",
    threads: int = 4,
) -> dict[str, Any]:
    """Execute input preparation end-to-end: audit sources, materialize inputs, compute diagnostics, and publish atomically."""
    started_utc = datetime.now(timezone.utc)
    t0 = time.perf_counter()

    repo_root = Path(repo_root).resolve()
    out_dir = Path(out_dir).resolve()
    assert_not_forbidden_path(out_dir)

    # First resolve & verify all frozen upstream sources
    sources = resolve_and_verify_sources(
        repo_root=repo_root,
        v22_root=v22_root,
        stage3c_audit_path=stage3c_audit_path,
        h4_dir=h4_dir,
        weather_root=weather_root,
        weather_extra_roots=weather_extra_roots,
        expected_data_id=expected_data_id,
        expected_h4_manifest_sha256=expected_h4_manifest_sha256,
        require_stage3c_audit=require_stage3c_audit,
    )

    # Check if an existing published stage already exists:
    # Reuse ONLY if complete, verified, and identical ancestry (data_id, h4_manifest_sha256, weather_inventory_sha256).
    # Never overwrite partial or conflicting outputs!
    if out_dir.exists():
        manifest_path = out_dir / "manifest.json"
        if not manifest_path.is_file():
            raise InputContractError(
                f"Existing output directory {out_dir} has no manifest.json (partial/corrupt output). "
                "Refusing to overwrite; inspect or remove it manually."
            )
        ver = verify_stage_manifest(
            out_dir,
            subset="all",
            expected_data_id=sources.data_id,
            expected_h4_manifest_sha256=sources.h4_manifest_sha256,
        )
        existing_weather_inv = (
            ver["manifest"].get("provenance", {}).get("weather_v2", {}).get("weather_inventory_sha256")
        )
        current_weather_inv = sources.diagnostics["weather_v2"]["weather_inventory_sha256"]
        if existing_weather_inv != current_weather_inv:
            raise InputContractError(
                f"Existing complete output at {out_dir} has conflicting Weather V2 inventory digest: "
                f"existing={existing_weather_inv} != current={current_weather_inv}. Refusing overwrite."
            )
        return {
            "reused": True,
            "stage_dir": str(out_dir),
            "manifest_path": ver["manifest_path"],
            "manifest_sha256": ver["manifest_sha256"],
            "data_id": sources.data_id,
            "h4_manifest_sha256": sources.h4_manifest_sha256,
            "verified_file_count": ver["verified_file_count"],
        }

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = out_dir.parent / f".{out_dir.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    staging_dir.mkdir(parents=True, exist_ok=False)

    # Set up isolated logger writing into staging_dir/run.log
    log_path = staging_dir / "run.log"
    logger = logging.getLogger(f"h5.agent1.{os.getpid()}.{uuid.uuid4().hex[:6]}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)sZ [%(levelname)s] %(message)s"))
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(logging.Formatter("[Agent1] %(message)s"))
    logger.addHandler(fh)
    logger.addHandler(sh)

    duck_tmp = Path(tempfile.mkdtemp(prefix="h5_agent1_duckdb_"))
    con: duckdb.DuckDBPyConnection | None = None
    try:
        logger.info("Starting Fog Mode H5 Agent 1 (contract=%s, release=%s, run_id=%s)", CONTRACT_VERSION, RELEASE_NAME, RUN_ID)
        logger.info("Resolved repo_root=%s, v22_root=%s, h4_dir=%s, weather_root=%s", repo_root, sources.v22_root, sources.h4_dir, sources.weather_root)
        logger.info("Verified data_id=%s (%s), h4_manifest_sha256=%s", sources.data_id, sources.data_id_binding_mode, sources.h4_manifest_sha256)

        ctx_schema_diag = {
            "train": _check_context_columns(sources.train_context_files, "train"),
            "validation": _check_context_columns(sources.validation_context_files, "validation"),
        }

        con = _new_duckdb(memory_limit=memory_limit, threads=threads, temp_dir=duck_tmp)

        membership_diag = _audit_membership_and_cross_split(
            con,
            sources,
            enforce_release_counts=enforce_release_counts,
            logger=logger,
        )

        weather_audit_diag = _audit_weather_binding_and_eligibility(con, sources, logger=logger)

        file_entries: list[dict[str, Any]] = []
        file_entries.extend(
            _materialize_split(
                con,
                "train",
                sources.train_context_files,
                sources.forecast_feature_files["train"],
                sources.route_feature_files["train"],
                sources.route_audit_files["train"],
                sources.train_target_files,
                staging_dir,
                logger,
            )
        )
        file_entries.extend(
            _materialize_split(
                con,
                "validation",
                sources.validation_context_files,
                sources.forecast_feature_files["validation"],
                sources.route_feature_files["validation"],
                sources.route_audit_files["validation"],
                None,
                staging_dir,
                logger,
            )
        )

        coverage_rows, coverage_summary = _compute_coverage_and_shifts(con, staging_dir, sources, logger)
        support_rows, support_summary = _compute_support_and_masks(con, staging_dir, sources, logger)

        con.close()
        con = None

        # Verify source immutability before writing final reports & manifest
        immutability_diag = verify_source_immutability(sources.source_snapshot)
        logger.info("Source immutability verified (%d source files unchanged)", immutability_diag["files_reverified"])

        cov_entry = _write_csv(staging_dir / "coverage.csv", coverage_rows)
        sup_entry = _write_csv(staging_dir / "support.csv", support_rows)
        file_entries.extend([cov_entry, sup_entry])

        audit_payload: dict[str, Any] = {
            "contract": CONTRACT_VERSION,
            "release": RELEASE_NAME,
            "run_id": RUN_ID,
            "stage": STAGE_NAME,
            "data_id": sources.data_id,
            "data_id_binding_mode": sources.data_id_binding_mode,
            "permitted_inventory_sha256": sources.permitted_inventory_sha256,
            "h4_manifest_sha256": sources.h4_manifest_sha256,
            "sources": sources.diagnostics,
            "context_schema": ctx_schema_diag,
            "membership": membership_diag,
            "weather_audit": weather_audit_diag,
            "coverage_summary": coverage_summary,
            "support_summary": support_summary,
            "source_immutability": immutability_diag,
        }
        audit_path = staging_dir / "audit.json"
        audit_bytes = canonical_json_bytes(audit_payload, pretty=True)
        audit_path.write_bytes(audit_bytes)
        file_entries.append(
            {
                "path": "audit.json",
                "bytes": len(audit_bytes),
                "sha256": sha256_bytes(audit_bytes),
            }
        )

        report_text = _render_input_report(sources=sources, audit_payload=audit_payload)
        report_path = staging_dir / "input_report.md"
        report_bytes = report_text.encode("utf-8")
        report_path.write_bytes(report_bytes)
        file_entries.append(
            {
                "path": "input_report.md",
                "bytes": len(report_bytes),
                "sha256": sha256_bytes(report_bytes),
            }
        )

        # Reread & verify all staged data/report files BEFORE writing manifest.json
        _reread_verify_staging(staging_dir, file_entries, logger)

        completed_utc = datetime.now(timezone.utc)
        elapsed_sec = round(time.perf_counter() - t0, 3)
        logger.info("Staging complete in %.3fs; flushing run.log and writing manifest.json last.", elapsed_sec)

        # Close log file handler so run.log is fully flushed before hashing
        fh.flush()
        fh.close()
        logger.removeHandler(fh)
        logger.removeHandler(sh)
        file_entries.append(
            {
                "path": "run.log",
                "bytes": log_path.stat().st_size,
                "sha256": sha256_file(log_path),
            }
        )

        # Sort file entries deterministically by relative path
        file_entries.sort(key=lambda e: e["path"])

        manifest_payload: dict[str, Any] = {
            "status": "complete",
            "contract": CONTRACT_VERSION,
            "release": RELEASE_NAME,
            "run_id": RUN_ID,
            "stage": STAGE_NAME,
            "data_id": sources.data_id,
            "h4_manifest_sha256": sources.h4_manifest_sha256,
            "upstream": {},
            "files": file_entries,
            "config": {
                "delay_edges": list(DELAY_EDGES),
                "duration_edges": list(DURATION_EDGES),
                "bucket_policy": "bisect_right",
                "min_weather_journey_support": MIN_WEATHER_JOURNEY_SUPPORT,
                "shrinkage_k": SHRINKAGE_K,
                "fog_a_source": "forecast_features.dest_eta_potential_fog_flag",
                "fog_b_source": "route_features.route_fog_fraction (0, (0,0.5), [0.5,1]) with route_weather_coverage > 0",
                "feature_columns": list(FEATURE_COLUMNS),
                "train_label_columns": list(LABEL_COLUMNS),
                "validation_labels_emitted": False,
                "enforce_release_counts": enforce_release_counts,
                "memory_limit": memory_limit,
                "threads": threads,
            },
            "provenance": {
                "repo_root": str(repo_root),
                "v22_root": str(sources.v22_root),
                "h4_dir": str(sources.h4_dir),
                "data_id_binding_mode": sources.data_id_binding_mode,
                "permitted_inventory_sha256": sources.permitted_inventory_sha256,
                "stage3c_audit_path": str(sources.stage3c_audit_path) if sources.stage3c_audit_path else None,
                "weather_v2": {
                    "selected_root": str(sources.weather_root),
                    "metadata_reference_roots": [str(r) for r in sources.weather_metadata_refs],
                    "weather_inventory_sha256": sources.diagnostics["weather_v2"]["weather_inventory_sha256"],
                },
                "source_immutability": immutability_diag,
            },
            "versions": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "duckdb": duckdb.__version__,
                "pyarrow": pa.__version__,
                "pandas": pd.__version__,
                "numpy": np.__version__,
            },
            "utc_times": {
                "started_at_utc": started_utc.isoformat(),
                "completed_at_utc": completed_utc.isoformat(),
                "duration_sec": elapsed_sec,
            },
            "resources": {
                "peak_rss_mb": _get_peak_rss_mb(),
                "duckdb_memory_limit": memory_limit,
                "duckdb_threads": threads,
                "disk_free_gb": round(shutil.disk_usage(out_dir.parent).free / (1024**3), 2),
            },
        }

        manifest_bytes = canonical_json_bytes(manifest_payload, pretty=True)
        manifest_path = staging_dir / "manifest.json"
        manifest_path.write_bytes(manifest_bytes)

        # Atomic rename into final published directory (never overwrites existing directory)
        os.rename(staging_dir, out_dir)

        # Final post-publish verification across all consumer subsets
        ver_all = verify_stage_manifest(
            out_dir,
            subset="all",
            expected_data_id=sources.data_id,
            expected_h4_manifest_sha256=sources.h4_manifest_sha256,
        )
        verify_stage_manifest(out_dir, subset="train", expected_data_id=sources.data_id)
        verify_stage_manifest(out_dir, subset="validation", expected_data_id=sources.data_id)

        return {
            "reused": False,
            "stage_dir": str(out_dir),
            "manifest_path": ver_all["manifest_path"],
            "manifest_sha256": ver_all["manifest_sha256"],
            "data_id": sources.data_id,
            "h4_manifest_sha256": sources.h4_manifest_sha256,
            "verified_file_count": ver_all["verified_file_count"],
            "duration_sec": elapsed_sec,
            "peak_rss_mb": manifest_payload["resources"]["peak_rss_mb"],
            "audit": audit_payload,
        }
    except Exception:
        if con is not None:
            try:
                con.close()
            except Exception:
                pass
        for handler in list(logger.handlers):
            try:
                handler.close()
            except Exception:
                pass
            logger.removeHandler(handler)
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        raise
    finally:
        shutil.rmtree(duck_tmp, ignore_errors=True)
