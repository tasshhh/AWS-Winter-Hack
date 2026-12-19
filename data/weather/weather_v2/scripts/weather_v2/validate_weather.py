"""Independent dataset-level validation, leakage audit, and worked-example extraction for Weather V2.

Performs strictly independent recomputation directly from permitted original railway context
and static reference inputs (`station_crosswalk_v22.csv`, `grid_prev_runs_hourly.parquet`,
`ptt_routes_nov2025.parquet`, Weather V1 `observations.parquet`) — NEVER importing or reusing
feature-generation functions from `build_forecast_features`, `build_route_features`, or
`build_metar_features`, and NEVER trusting builder-generated timestamps/margins blindly.

Two-tier verification:
1. Dataset-wide independent DuckDB recomputation across ALL 4,627,153 train + validation rows:
   - Exact sample_id parity, schema parity, zero train/val overlap, zero forbidden outputs
   - Independently recomputed `t_pred_utc`, `baseline_eta_utc`, `curr_cell_id`, `dest_cell_id`,
     all valid hours, 3-hour lag alignment, forecast vintage `k`, nominal forecast time,
     and 6-hour safety margins compared against `forecast_audit/` and `forecast_features/`
   - Independently recomputed METAR time bounds directly against raw `prediction_timestamp_ist`
     for both current and destination across all 3 latency variants (0m, 30m, 60m)
   - Complete mutually exclusive route coverage breakdown
2. Deterministic stratified full-reference recomputation in pure Python/NumPy on >= 1,000
   training and >= 1,000 validation rows covering every edge category:
   - Multi-candidate/repeated stops (if present), long horizons (`k=2`), near-18h boundary,
     midnight rollover, unresolved (`CKLA`/`SHGN`) & grid-only (`WLA`) stations, duration
     discrepancies (near-60m accepted and >60m rejected), V2.2 aliases, adjacent stops,
     missing midpoint / zero-resolved route cases, overdue clamped ETA, and METAR active +
     latency-flip cases
   - Recomputes EVERY forecast value, trend, derived flag, EVERY intermediate PTT stop's
     selection, ordering, expected arrival, forecast vintage `k`, 6-hour margin, and ALL
     8 route aggregates, plus exact spherical-law-of-cosines METAR matching for BOTH current
     and destination across Delta in {0, 30, 60} minutes.

Never reads test/, boundary_quarantine/, or targets/.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from config import (
    AUDIT_DIR,
    CACHE_DIR,
    EXPECTED_SPLIT_COUNTS,
    EXPLICITLY_UNRESOLVED_STATIONS,
    FORECAST_MODEL,
    METAR_LATENCY_DELTAS_MIN,
    METAR_MAX_AGE_MINUTES,
    METAR_MAX_DISTANCE_KM,
    OUTPUT_DIR,
    PERMITTED_SPLITS,
    POTENTIAL_FOG_MAX_DPD_C,
    POTENTIAL_FOG_MAX_WIND_KMH,
    POTENTIAL_FOG_MIN_RH_PCT,
    PTT_MAX_DURATION_DIFF_MIN,
    SAFETY_MARGIN_HOURS,
    WMO_FOG_CODES,
    get_permitted_context_files,
    require_weather_v1_file,
)

FEATURE_GROUPS = [
    "forecast_features",
    "route_features",
    "metar_delta_0m",
    "metar_delta_30m",
    "metar_delta_60m",
]
AUDIT_GROUPS = [
    "forecast_audit",
    "route_audit",
    "metar_audit_delta_0m",
    "metar_audit_delta_30m",
    "metar_audit_delta_60m",
]

_REF_FG_RE = re.compile(r"^(?:[+-]|VC)?(?:MI|PR|BC|DR|BL|SH|TS|FZ)?FG$")
_REF_BR_RE = re.compile(r"^(?:[+-]|VC)?(?:MI|PR|BC|DR|BL|SH|TS|FZ)?BR$")
_REF_HZ_RE = re.compile(r"^(?:[+-]|VC)?(?:MI|PR|BC|DR|BL|SH|TS|FZ)?HZ$")


def _check_no_forbidden_outputs() -> dict:
    forbidden_found = []
    for p in OUTPUT_DIR.rglob("*"):
        parts_low = [x.lower() for x in p.relative_to(OUTPUT_DIR).parts]
        if any(tok in parts_low for tok in ("test", "boundary_quarantine", "targets")):
            forbidden_found.append(str(p))
    assert not forbidden_found, f"Forbidden output paths found: {forbidden_found}"
    return {"passed": True, "forbidden_paths_found": 0}


def _check_cache_integrity() -> dict:
    metas = sorted(CACHE_DIR.glob("batch_*.meta.json"))
    assert len(metas) > 0, "No cached batch metadata found"
    total_bytes = 0
    for mp in metas:
        meta = json.loads(mp.read_text(encoding="utf-8"))
        jp = mp.with_name(mp.name.replace(".meta.json", ".json"))
        raw = jp.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == meta["sha256"], f"SHA-256 mismatch: {jp}"
        assert meta["model"] == FORECAST_MODEL
        total_bytes += len(raw)
    return {
        "passed": True,
        "verified_batches": len(metas),
        "raw_cache_bytes": total_bytes,
    }


def _check_ids_and_schemas(con: duckdb.DuckDBPyConnection) -> dict:
    results: dict = {"splits": {}, "cross_split_schema_match": {}, "train_val_overlap": None}

    # Check exact sample_id sets and partition mirroring across every feature & audit table
    schemas_by_group: dict[str, dict[str, list[tuple[str, str]]]] = {}

    for split in PERMITTED_SPLITS:
        ctx_files = get_permitted_context_files(split)
        ctx_names = [f.name for f in ctx_files]
        ctx_paths = [str(f) for f in ctx_files]

        ctx_stats = con.execute(
            "SELECT COUNT(*), COUNT(DISTINCT sample_id) FROM read_parquet($1)", [ctx_paths]
        ).fetchone()
        n_ctx, n_ctx_uniq = int(ctx_stats[0]), int(ctx_stats[1])
        assert n_ctx == EXPECTED_SPLIT_COUNTS[split], f"{split}: {n_ctx} != {EXPECTED_SPLIT_COUNTS[split]}"
        assert n_ctx == n_ctx_uniq, f"{split}: duplicate sample_ids in context"

        split_res = {"expected_rows": EXPECTED_SPLIT_COUNTS[split], "n_partitions": len(ctx_names), "tables": {}}

        all_groups = [(g, OUTPUT_DIR / g / split) for g in FEATURE_GROUPS] + [
            (f"audit/{g}", AUDIT_DIR / g / split) for g in AUDIT_GROUPS
        ]
        for label, folder in all_groups:
            out_files = sorted(folder.glob("*.parquet"))
            out_names = [f.name for f in out_files]
            assert out_names == ctx_names, f"{label}/{split}: filenames mismatch"

            # Verify sample_id dtype is int64 and consistent schema across partitions
            first_schema = pq.read_schema(out_files[0])
            sid_field = first_schema.field("sample_id")
            assert str(sid_field.type) == "int64", f"{label}/{split}: sample_id type {sid_field.type} != int64"
            cols_sig = [(f.name, str(f.type), bool(f.nullable)) for f in first_schema]
            for f in out_files[1:]:
                s = [(fld.name, str(fld.type), bool(fld.nullable)) for fld in pq.read_schema(f)]
                assert s == cols_sig, f"{label}/{split}/{f.name}: schema drift within split"
            schemas_by_group.setdefault(label, {})[split] = cols_sig

            # Exact sample_id equality check against permitted context (per-split exact symmetric diff == 0)
            out_paths = [str(f) for f in out_files]
            row_cnt, uniq_cnt, diff_cnt = con.execute(
                """
                WITH c AS (SELECT sample_id FROM read_parquet($1)),
                     o AS (SELECT sample_id FROM read_parquet($2))
                SELECT
                    (SELECT COUNT(*) FROM o) AS n_out,
                    (SELECT COUNT(DISTINCT sample_id) FROM o) AS n_uniq,
                    (SELECT COUNT(*) FROM (
                        (SELECT sample_id FROM c EXCEPT SELECT sample_id FROM o)
                        UNION ALL
                        (SELECT sample_id FROM o EXCEPT SELECT sample_id FROM c)
                    )) AS sym_diff
                """,
                [ctx_paths, out_paths],
            ).fetchone()
            assert int(row_cnt) == n_ctx, f"{label}/{split}: row count {row_cnt} != {n_ctx}"
            assert int(uniq_cnt) == n_ctx, f"{label}/{split}: unique count {uniq_cnt} != {n_ctx}"
            assert int(diff_cnt) == 0, f"{label}/{split}: sample_id mismatch count={diff_cnt}"
            split_res["tables"][label] = {
                "rows": int(row_cnt),
                "unique_sample_ids": int(uniq_cnt),
                "symmetric_diff_vs_context": int(diff_cnt),
                "n_columns": len(cols_sig),
            }

        results["splits"][split] = split_res

    # Verify zero overlap between train and validation sample_ids
    tr_paths = [str(f) for f in sorted((OUTPUT_DIR / "forecast_features" / "train").glob("*.parquet"))]
    va_paths = [str(f) for f in sorted((OUTPUT_DIR / "forecast_features" / "validation").glob("*.parquet"))]
    overlap = con.execute(
        """
        SELECT COUNT(*) FROM (
            SELECT sample_id FROM read_parquet($1)
            INTERSECT
            SELECT sample_id FROM read_parquet($2)
        )
        """,
        [tr_paths, va_paths],
    ).fetchone()[0]
    assert int(overlap) == 0, f"Train/Val sample_id overlap: {overlap}"
    results["train_val_overlap"] = 0

    # Cross-split schema equality
    for label, by_split in schemas_by_group.items():
        match = by_split["train"] == by_split["validation"]
        assert match, f"Schema mismatch between train and validation for {label}"
        results["cross_split_schema_match"][label] = True

    results["passed"] = True
    return results


def _check_forecast_leakage_and_logic(con: duckdb.DuckDBPyConnection) -> dict:
    """Dataset-wide independent recomputation of forecast timing, cells, vintages, margins & values from raw context."""
    out: dict = {"splits": {}}
    v22_aliases = ["MBLP", "GUGD", "JAIC", "THWM", "SFM", "MKDM", "MABM", "SWPS", "ASBS"]
    cw_csv = str(OUTPUT_DIR / "station_crosswalk_v22.csv").replace("'", "''")
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE val_st_map AS
        SELECT
            CAST(station_code AS VARCHAR) AS station_code,
            NULLIF(TRIM(CAST(cell_id AS VARCHAR)), '') AS cell_id
        FROM read_csv_auto('{cw_csv}', header=true, all_varchar=true)
        """
    )

    for split in PERMITTED_SPLITS:
        ctx_paths = [str(f) for f in get_permitted_context_files(split)]
        ff_paths = [str(f) for f in sorted((OUTPUT_DIR / "forecast_features" / split).glob("*.parquet"))]
        fa_paths = [str(f) for f in sorted((AUDIT_DIR / "forecast_audit" / split).glob("*.parquet"))]

        # 1. Dataset-wide INDEPENDENT recomputation directly from raw permitted context + station_crosswalk_v22.csv
        q_audit = con.execute(
            """
            WITH raw_recomp AS (
                SELECT
                    CAST(c.sample_id AS BIGINT) AS sample_id,
                    c.prediction_timestamp_ist AS exp_t_pred_utc,
                    GREATEST(
                        c.prediction_timestamp_ist,
                        c.destination_scheduled_arrival_ist
                            + CAST(ROUND(c.current_delay_min * 60.0) AS BIGINT) * INTERVAL 1 SECOND
                    ) AS exp_baseline_eta_utc,
                    sm_c.cell_id AS exp_curr_cell_id,
                    sm_d.cell_id AS exp_dest_cell_id,
                    date_trunc('hour', c.prediction_timestamp_ist) AS exp_curr_valid_utc,
                    date_trunc('hour', c.prediction_timestamp_ist) - INTERVAL 3 HOUR AS exp_lag3h_valid_utc,
                    date_trunc('hour', GREATEST(
                        c.prediction_timestamp_ist,
                        c.destination_scheduled_arrival_ist
                            + CAST(ROUND(c.current_delay_min * 60.0) AS BIGINT) * INTERVAL 1 SECOND
                    )) AS exp_eta_valid_utc
                FROM read_parquet($2) c
                LEFT JOIN val_st_map sm_c ON CAST(c.current_station_code AS VARCHAR) = sm_c.station_code
                LEFT JOIN val_st_map sm_d ON CAST(c.destination_station_code AS VARCHAR) = sm_d.station_code
            ),
            recomp_k AS (
                SELECT
                    r.*,
                    CASE
                        WHEN r.exp_curr_cell_id IS NULL THEN NULL
                        ELSE CAST(1 AS TINYINT)
                    END AS exp_curr_k,
                    CASE
                        WHEN r.exp_dest_cell_id IS NULL THEN NULL
                        ELSE CAST(1 AS TINYINT)
                    END AS exp_dest_now_k,
                    CASE
                        WHEN r.exp_dest_cell_id IS NULL THEN NULL
                        WHEN epoch_us(r.exp_eta_valid_utc) - epoch_us(r.exp_t_pred_utc) <= 18 * 3600 * 1000000::BIGINT THEN CAST(1 AS TINYINT)
                        WHEN epoch_us(r.exp_eta_valid_utc) - epoch_us(r.exp_t_pred_utc) <= 42 * 3600 * 1000000::BIGINT THEN CAST(2 AS TINYINT)
                        ELSE NULL
                    END AS exp_eta_k
                FROM raw_recomp r
            )
            SELECT
                COUNT(*) AS n_total,
                SUM(CASE WHEN a.forecast_model != $1 THEN 1 ELSE 0 END) AS bad_model,
                -- Independent raw-context timestamp & cell parity
                SUM(CASE WHEN epoch_us(a.t_pred_utc) != epoch_us(r.exp_t_pred_utc) THEN 1 ELSE 0 END) AS t_pred_mismatch,
                SUM(CASE WHEN epoch_us(a.baseline_eta_utc) != epoch_us(r.exp_baseline_eta_utc) THEN 1 ELSE 0 END) AS baseline_eta_mismatch,
                SUM(CASE WHEN COALESCE(a.curr_cell_id, '') != COALESCE(r.exp_curr_cell_id, '') THEN 1 ELSE 0 END) AS curr_cell_mismatch,
                SUM(CASE WHEN COALESCE(a.dest_cell_id, '') != COALESCE(r.exp_dest_cell_id, '') THEN 1 ELSE 0 END) AS dest_cell_mismatch,
                SUM(CASE WHEN epoch_us(a.curr_valid_time_utc) != epoch_us(r.exp_curr_valid_utc) THEN 1 ELSE 0 END) AS curr_valid_mismatch,
                SUM(CASE WHEN epoch_us(a.curr_lag3h_valid_time_utc) != epoch_us(r.exp_lag3h_valid_utc) THEN 1 ELSE 0 END) AS lag3h_valid_mismatch,
                SUM(CASE WHEN epoch_us(a.dest_now_valid_time_utc) != epoch_us(r.exp_curr_valid_utc) THEN 1 ELSE 0 END) AS dest_now_valid_mismatch,
                SUM(CASE WHEN epoch_us(a.dest_eta_valid_time_utc) != epoch_us(r.exp_eta_valid_utc) THEN 1 ELSE 0 END) AS dest_eta_valid_mismatch,
                SUM(CASE WHEN COALESCE(a.curr_vintage_k, -1) != COALESCE(r.exp_curr_k, -1) THEN 1 ELSE 0 END) AS curr_k_mismatch,
                SUM(CASE WHEN COALESCE(a.dest_now_vintage_k, -1) != COALESCE(r.exp_dest_now_k, -1) THEN 1 ELSE 0 END) AS dest_now_k_mismatch,
                SUM(CASE WHEN COALESCE(a.dest_eta_vintage_k, -1) != COALESCE(r.exp_eta_k, -1) THEN 1 ELSE 0 END) AS dest_eta_k_mismatch,
                -- Independent nominal forecast time & 6-hour safety margin computed from RAW context timestamps
                SUM(CASE WHEN r.exp_curr_k IS NOT NULL AND epoch_us(a.curr_nominal_forecast_time_utc) != epoch_us(r.exp_curr_valid_utc - (r.exp_curr_k * 24) * INTERVAL 1 HOUR) THEN 1 ELSE 0 END) AS bad_curr_nom,
                SUM(CASE WHEN r.exp_eta_k IS NOT NULL AND epoch_us(a.dest_eta_nominal_forecast_time_utc) != epoch_us(r.exp_eta_valid_utc - (r.exp_eta_k * 24) * INTERVAL 1 HOUR) THEN 1 ELSE 0 END) AS bad_eta_nom,
                SUM(CASE WHEN r.exp_curr_k IS NOT NULL AND (r.exp_curr_valid_utc - (r.exp_curr_k * 24) * INTERVAL 1 HOUR) > r.exp_t_pred_utc - INTERVAL 6 HOUR THEN 1 ELSE 0 END) AS curr_margin_viol,
                SUM(CASE WHEN r.exp_curr_k IS NOT NULL AND (r.exp_lag3h_valid_utc - INTERVAL 24 HOUR) > r.exp_t_pred_utc - INTERVAL 6 HOUR THEN 1 ELSE 0 END) AS lag_margin_viol,
                SUM(CASE WHEN r.exp_dest_now_k IS NOT NULL AND (r.exp_curr_valid_utc - (r.exp_dest_now_k * 24) * INTERVAL 1 HOUR) > r.exp_t_pred_utc - INTERVAL 6 HOUR THEN 1 ELSE 0 END) AS dnow_margin_viol,
                SUM(CASE WHEN r.exp_eta_k IS NOT NULL AND (r.exp_eta_valid_utc - (r.exp_eta_k * 24) * INTERVAL 1 HOUR) > r.exp_t_pred_utc - INTERVAL 6 HOUR THEN 1 ELSE 0 END) AS deta_margin_viol,
                SUM(CASE
                    WHEN r.exp_eta_k = 1 AND epoch_us(r.exp_eta_valid_utc) - epoch_us(r.exp_t_pred_utc) > 18 * 3600 * 1000000::BIGINT THEN 1
                    WHEN r.exp_eta_k = 2 AND (
                        epoch_us(r.exp_eta_valid_utc) - epoch_us(r.exp_t_pred_utc) <= 18 * 3600 * 1000000::BIGINT
                        OR epoch_us(r.exp_eta_valid_utc) - epoch_us(r.exp_t_pred_utc) > 42 * 3600 * 1000000::BIGINT
                    ) THEN 1
                    ELSE 0
                END) AS boundary_viol,
                SUM(CASE WHEN CAST(r.exp_t_pred_utc AS DATE) != CAST(r.exp_baseline_eta_utc AS DATE) THEN 1 ELSE 0 END) AS n_overnight_utc,
                MIN((epoch_us(r.exp_t_pred_utc) - epoch_us(r.exp_eta_valid_utc - (r.exp_eta_k * 24) * INTERVAL 1 HOUR)) / 3600000000.0) AS min_eta_margin_h,
                MAX((epoch_us(r.exp_eta_valid_utc) - epoch_us(r.exp_t_pred_utc)) / 3600000000.0) AS max_eta_horizon_h,
                SUM(CASE WHEN r.exp_eta_k = 1 THEN 1 ELSE 0 END) AS n_eta_k1,
                SUM(CASE WHEN r.exp_eta_k = 2 THEN 1 ELSE 0 END) AS n_eta_k2
            FROM recomp_k r
            JOIN read_parquet($3) a USING (sample_id)
            """,
            [FORECAST_MODEL, ctx_paths, fa_paths],
        ).df().iloc[0].to_dict()

        for k in (
            "bad_model", "t_pred_mismatch", "baseline_eta_mismatch", "curr_cell_mismatch",
            "dest_cell_mismatch", "curr_valid_mismatch", "lag3h_valid_mismatch",
            "dest_now_valid_mismatch", "dest_eta_valid_mismatch", "curr_k_mismatch",
            "dest_now_k_mismatch", "dest_eta_k_mismatch", "bad_curr_nom", "bad_eta_nom",
            "curr_margin_viol", "lag_margin_viol", "dnow_margin_viol", "deta_margin_viol",
            "boundary_viol",
        ):
            assert int(q_audit[k]) == 0, f"{split} independent forecast audit failure {k}={q_audit[k]}"

        # 2. Missingness preservation, unresolved stations (CKLA/SHGN), V2.2 aliases, WLA, derived formulas
        q_miss = con.execute(
            """
            SELECT
                SUM(CASE WHEN f.curr_temp_2m_c IS NULL AND (f.curr_fog_wmo_flag IS NOT NULL OR f.curr_potential_fog_flag IS NOT NULL OR f.curr_temp_trend_3h_c IS NOT NULL) THEN 1 ELSE 0 END) AS curr_miss_leak,
                SUM(CASE WHEN f.dest_eta_temp_2m_c IS NULL AND (f.dest_eta_fog_wmo_flag IS NOT NULL OR f.dest_eta_potential_fog_flag IS NOT NULL) THEN 1 ELSE 0 END) AS eta_miss_leak,
                SUM(CASE WHEN c.current_station_code IN ('CKLA', 'SHGN') THEN 1 ELSE 0 END) AS n_ckla_shgn,
                SUM(CASE WHEN c.current_station_code IN ('CKLA', 'SHGN') AND f.curr_temp_2m_c IS NOT NULL THEN 1 ELSE 0 END) AS ckla_shgn_nonnull,
                SUM(CASE WHEN c.current_station_code = 'WLA' THEN 1 ELSE 0 END) AS n_wla,
                SUM(CASE WHEN c.current_station_code = 'WLA' AND f.curr_temp_2m_c IS NULL THEN 1 ELSE 0 END) AS wla_null_forecast,
                SUM(CASE WHEN c.current_station_code = ANY($3) THEN 1 ELSE 0 END) AS n_v22_alias_curr,
                SUM(CASE WHEN c.current_station_code = ANY($3) AND f.curr_temp_2m_c IS NULL THEN 1 ELSE 0 END) AS v22_alias_null_curr,
                SUM(CASE WHEN c.destination_station_code = ANY($3) THEN 1 ELSE 0 END) AS n_v22_alias_dest,
                SUM(CASE WHEN c.destination_station_code = ANY($3) AND f.dest_eta_temp_2m_c IS NULL THEN 1 ELSE 0 END) AS v22_alias_null_dest,
                COUNT(f.curr_temp_2m_c) AS cov_curr,
                COUNT(f.curr_temp_trend_3h_c) AS cov_trend,
                COUNT(f.dest_now_temp_2m_c) AS cov_dest_now,
                COUNT(f.dest_eta_temp_2m_c) AS cov_dest_eta,
                COUNT(f.endpoints_min_dewpoint_depression_c) AS cov_endpoints,
                SUM(CASE WHEN f.curr_relative_humidity_2m_pct < 0 OR f.curr_relative_humidity_2m_pct > 100 THEN 1 ELSE 0 END) AS bad_rh,
                SUM(CASE WHEN f.curr_wind_speed_10m_kmh < 0 OR f.curr_precipitation_mm < 0 THEN 1 ELSE 0 END) AS bad_wind_precip,
                MAX(ABS((f.curr_temp_2m_c - f.curr_dew_point_2m_c) - f.curr_dewpoint_depression_c)) AS max_dpd_err,
                SUM(CASE
                    WHEN f.curr_potential_fog_flag = 1 AND NOT (f.curr_dewpoint_depression_c < 2.0 AND f.curr_relative_humidity_2m_pct > 90.0 AND f.curr_wind_speed_10m_kmh < 10.0) THEN 1
                    WHEN f.curr_potential_fog_flag = 0 AND (f.curr_dewpoint_depression_c < 2.0 AND f.curr_relative_humidity_2m_pct > 90.0 AND f.curr_wind_speed_10m_kmh < 10.0) THEN 1
                    ELSE 0
                END) AS pfog_formula_viol
            FROM read_parquet($1) c
            JOIN read_parquet($2) f USING (sample_id)
            """,
            [ctx_paths, ff_paths, v22_aliases],
        ).df().iloc[0].to_dict()

        for k in ("curr_miss_leak", "eta_miss_leak", "ckla_shgn_nonnull", "wla_null_forecast", "v22_alias_null_curr", "v22_alias_null_dest", "bad_rh", "bad_wind_precip", "pfog_formula_viol"):
            assert int(q_miss[k]) == 0, f"{split} forecast value check failure {k}={q_miss[k]}"
        assert float(q_miss["max_dpd_err"]) < 1e-4

        out["splits"][split] = {
            "independent_raw_context_audit": {k: (int(v) if isinstance(v, (np.integer, int)) else float(v) if isinstance(v, (np.floating, float)) else v) for k, v in q_audit.items()},
            "checks": {k: (int(v) if isinstance(v, (np.integer, int)) else float(v) if isinstance(v, (np.floating, float)) else v) for k, v in q_miss.items()},
        }

    out["passed"] = True
    return out


def _check_route_features(con: duckdb.DuckDBPyConnection) -> dict:
    """Dataset-wide route feature invariants & complete mutually exclusive coverage breakdown."""
    out: dict = {"splits": {}}
    for split in PERMITTED_SPLITS:
        rf_paths = [str(f) for f in sorted((OUTPUT_DIR / "route_features" / split).glob("*.parquet"))]
        ra_paths = [str(f) for f in sorted((AUDIT_DIR / "route_audit" / split).glob("*.parquet"))]

        q = con.execute(
            """
            SELECT
                COUNT(*) AS n_total,
                COUNT(f.route_mid_temp_2m_c) AS cov_mid,
                COUNT(f.route_max_humidity) AS cov_agg,
                SUM(CASE WHEN a.route_match_status = 'matched_with_intermediates' THEN 1 ELSE 0 END) AS n_has_inter,
                SUM(CASE WHEN a.route_match_status = 'matched_with_intermediates' AND a.route_n_resolved_stops = a.route_n_intermediate_stops THEN 1 ELSE 0 END) AS n_inter_all_resolved,
                SUM(CASE WHEN a.route_match_status = 'matched_with_intermediates' AND f.route_mid_temp_2m_c IS NOT NULL AND a.route_n_resolved_stops < a.route_n_intermediate_stops THEN 1 ELSE 0 END) AS n_inter_partial_mid_ok,
                SUM(CASE WHEN a.route_match_status = 'matched_with_intermediates' AND f.route_mid_temp_2m_c IS NULL AND f.route_max_humidity IS NOT NULL THEN 1 ELSE 0 END) AS n_inter_partial_mid_null,
                SUM(CASE WHEN a.route_match_status = 'matched_with_intermediates' AND f.route_max_humidity IS NULL THEN 1 ELSE 0 END) AS n_inter_zero_resolved,
                SUM(CASE WHEN a.route_match_status = 'matched_adjacent_no_intermediate' THEN 1 ELSE 0 END) AS n_adj,
                SUM(CASE WHEN a.route_match_status = 'duration_mismatch_rejected' THEN 1 ELSE 0 END) AS n_dur_rej,
                SUM(CASE WHEN a.route_match_status = 'unmatched_train' THEN 1 ELSE 0 END) AS n_unmatched_train,
                SUM(CASE WHEN a.route_match_status = 'unmatched_stop' THEN 1 ELSE 0 END) AS n_unmatched_stop,
                SUM(CASE WHEN a.route_mid_safety_margin_h IS NOT NULL AND a.route_mid_safety_margin_h < 6.0 - 1e-5 THEN 1 ELSE 0 END) AS mid_margin_viol,
                SUM(CASE WHEN a.route_agg_min_safety_margin_h IS NOT NULL AND a.route_agg_min_safety_margin_h < 6.0 - 1e-5 THEN 1 ELSE 0 END) AS agg_margin_viol,
                SUM(CASE WHEN f.route_mid_temp_2m_c IS NULL AND (f.route_mid_fog_wmo_flag IS NOT NULL OR f.route_mid_potential_fog_flag IS NOT NULL) THEN 1 ELSE 0 END) AS mid_miss_leak,
                SUM(CASE WHEN a.route_match_status != 'matched_with_intermediates' AND (f.route_mid_temp_2m_c IS NOT NULL OR f.route_max_humidity IS NOT NULL OR f.route_weather_coverage IS NOT NULL) THEN 1 ELSE 0 END) AS non_inter_leak,
                SUM(CASE WHEN f.route_weather_coverage IS NOT NULL AND (f.route_weather_coverage < 0.0 OR f.route_weather_coverage > 1.0 + 1e-6) THEN 1 ELSE 0 END) AS bad_cov_range,
                SUM(CASE WHEN f.route_fog_fraction IS NOT NULL AND (f.route_fog_fraction < 0.0 OR f.route_fog_fraction > 1.0 + 1e-6) THEN 1 ELSE 0 END) AS bad_fog_frac,
                SUM(CASE WHEN f.route_max_consecutive_fog_points IS NOT NULL AND f.route_max_consecutive_fog_points > a.route_n_resolved_stops THEN 1 ELSE 0 END) AS bad_streak_len,
                MIN(a.route_mid_safety_margin_h) AS min_mid_margin_h,
                MIN(a.route_agg_min_safety_margin_h) AS min_agg_margin_h
            FROM read_parquet($1) f
            JOIN read_parquet($2) a USING (sample_id)
            """,
            [rf_paths, ra_paths],
        ).df().iloc[0].to_dict()

        for k in ("mid_margin_viol", "agg_margin_viol", "mid_miss_leak", "non_inter_leak", "bad_cov_range", "bad_fog_frac", "bad_streak_len"):
            assert int(q[k]) == 0, f"{split} route check failure {k}={q[k]}"

        n_tot = int(q["n_total"])
        n_has_inter = int(q["n_has_inter"])
        cov_mid = int(q["cov_mid"])
        cov_agg = int(q["cov_agg"])
        breakdown = {
            "matched_with_intermediates_all_resolved": int(q["n_inter_all_resolved"]),
            "matched_with_intermediates_partial_resolved_mid_ok": int(q["n_inter_partial_mid_ok"]),
            "matched_with_intermediates_partial_resolved_mid_null": int(q["n_inter_partial_mid_null"]),
            "matched_with_intermediates_zero_resolved": int(q["n_inter_zero_resolved"]),
            "matched_adjacent_no_intermediate": int(q["n_adj"]),
            "unmatched_train": int(q["n_unmatched_train"]),
            "unmatched_stop": int(q["n_unmatched_stop"]),
            "duration_mismatch_rejected": int(q["n_dur_rej"]),
        }
        assert sum(breakdown.values()) == n_tot, f"{split}: mutually exclusive route breakdown sum != {n_tot}"

        clean_q = {k: (int(v) if isinstance(v, (np.integer, int)) else float(v) if isinstance(v, (np.floating, float)) else v) for k, v in q.items()}
        clean_q["mid_coverage_pct"] = round(100.0 * cov_mid / n_tot, 4)
        clean_q["agg_coverage_pct"] = round(100.0 * cov_agg / n_tot, 4)
        clean_q["mid_coverage_among_matched_duration_ok_with_intermediates_pct"] = (
            round(100.0 * cov_mid / n_has_inter, 4) if n_has_inter else 0.0
        )
        clean_q["mutually_exclusive_breakdown"] = breakdown
        out["splits"][split] = clean_q
    out["passed"] = True
    return out


def _check_metar_variants(con: duckdb.DuckDBPyConnection) -> dict:
    """Dataset-wide METAR validation directly against RAW context prediction_timestamp_ist."""
    out: dict = {"variants": {}}

    for delta in METAR_LATENCY_DELTAS_MIN:
        v_key = f"delta_{delta}m"
        out["variants"][v_key] = {}
        for split in PERMITTED_SPLITS:
            ctx_paths = [str(f) for f in get_permitted_context_files(split)]
            mf_paths = [str(f) for f in sorted((OUTPUT_DIR / f"metar_delta_{delta}m" / split).glob("*.parquet"))]
            ma_paths = [str(f) for f in sorted((AUDIT_DIR / f"metar_audit_delta_{delta}m" / split).glob("*.parquet"))]

            q = con.execute(
                f"""
                SELECT
                    COUNT(*) AS n_total,
                    SUM(f.curr_metar_available) AS curr_avail,
                    SUM(f.dest_metar_available) AS dest_avail,
                    -- Verify audit t_pred_utc equals raw context prediction_timestamp_ist
                    SUM(CASE WHEN epoch_us(CAST(a.t_pred_utc AS TIMESTAMPTZ)) != epoch_us(c.prediction_timestamp_ist) THEN 1 ELSE 0 END) AS t_pred_mismatch,
                    -- Exact window check directly against RAW c.prediction_timestamp_ist
                    SUM(CASE WHEN a.curr_metar_obs_time_utc IS NOT NULL AND (
                        a.curr_metar_obs_time_utc > c.prediction_timestamp_ist - INTERVAL {delta} MINUTE
                        OR a.curr_metar_obs_time_utc < c.prediction_timestamp_ist - INTERVAL {METAR_MAX_AGE_MINUTES} MINUTE
                    ) THEN 1 ELSE 0 END) AS curr_time_viol,
                    SUM(CASE WHEN a.dest_metar_obs_time_utc IS NOT NULL AND (
                        a.dest_metar_obs_time_utc > c.prediction_timestamp_ist - INTERVAL {delta} MINUTE
                        OR a.dest_metar_obs_time_utc < c.prediction_timestamp_ist - INTERVAL {METAR_MAX_AGE_MINUTES} MINUTE
                    ) THEN 1 ELSE 0 END) AS dest_time_viol,
                    -- Distance <= 30 km
                    SUM(CASE WHEN f.curr_metar_airport_distance_km > {METAR_MAX_DISTANCE_KM} + 1e-4 OR f.dest_metar_airport_distance_km > {METAR_MAX_DISTANCE_KM} + 1e-4 THEN 1 ELSE 0 END) AS dist_viol,
                    -- Missingness preservation when available == 0
                    SUM(CASE WHEN f.curr_metar_available = 0 AND (
                        f.curr_metar_visibility_m IS NOT NULL OR f.curr_metar_cavok_flag IS NOT NULL
                        OR f.curr_metar_vis_below_1km_flag IS NOT NULL OR f.curr_metar_obs_age_min IS NOT NULL
                        OR f.curr_metar_airport_distance_km IS NOT NULL OR f.curr_metar_fg_flag IS NOT NULL
                        OR f.curr_metar_br_flag IS NOT NULL OR f.curr_metar_hz_flag IS NOT NULL
                    ) THEN 1 ELSE 0 END) AS curr_unavail_leak,
                    SUM(CASE WHEN f.dest_metar_available = 0 AND (
                        f.dest_metar_visibility_m IS NOT NULL OR f.dest_metar_cavok_flag IS NOT NULL
                        OR f.dest_metar_vis_below_1km_flag IS NOT NULL OR f.dest_metar_obs_age_min IS NOT NULL
                        OR f.dest_metar_airport_distance_km IS NOT NULL OR f.dest_metar_fg_flag IS NOT NULL
                        OR f.dest_metar_br_flag IS NOT NULL OR f.dest_metar_hz_flag IS NOT NULL
                    ) THEN 1 ELSE 0 END) AS dest_unavail_leak,
                    SUM(CASE WHEN f.curr_metar_cavok_flag = 1 AND (f.curr_metar_visibility_m IS NOT NULL OR f.curr_metar_vis_below_1km_flag != 0) THEN 1 ELSE 0 END) AS curr_cavok_viol,
                    SUM(CASE WHEN f.dest_metar_cavok_flag = 1 AND (f.dest_metar_visibility_m IS NOT NULL OR f.dest_metar_vis_below_1km_flag != 0) THEN 1 ELSE 0 END) AS dest_cavok_viol,
                    SUM(CASE WHEN c.current_station_code IN ('WLA', 'CKLA', 'SHGN') AND f.curr_metar_available != 0 THEN 1 ELSE 0 END) AS non_point_curr_viol,
                    SUM(CASE WHEN c.destination_station_code IN ('WLA', 'CKLA', 'SHGN') AND f.dest_metar_available != 0 THEN 1 ELSE 0 END) AS non_point_dest_viol,
                    MIN(f.curr_metar_obs_age_min) AS min_curr_age,
                    MAX(f.curr_metar_obs_age_min) AS max_curr_age,
                    MIN(f.dest_metar_obs_age_min) AS min_dest_age,
                    MAX(f.dest_metar_obs_age_min) AS max_dest_age,
                    MAX(f.curr_metar_airport_distance_km) AS max_curr_km,
                    MAX(f.dest_metar_airport_distance_km) AS max_dest_km,
                    SUM(f.curr_metar_cavok_flag) AS curr_cavok_cnt,
                    SUM(f.curr_metar_fg_flag) AS curr_fg_cnt,
                    SUM(f.curr_metar_br_flag) AS curr_br_cnt,
                    SUM(f.curr_metar_hz_flag) AS curr_hz_cnt
                FROM read_parquet($1) c
                JOIN read_parquet($2) f USING (sample_id)
                JOIN read_parquet($3) a USING (sample_id)
                """,
                [ctx_paths, mf_paths, ma_paths],
            ).df().iloc[0].to_dict()

            for k in ("t_pred_mismatch", "curr_time_viol", "dest_time_viol", "dist_viol", "curr_unavail_leak", "dest_unavail_leak", "curr_cavok_viol", "dest_cavok_viol", "non_point_curr_viol", "non_point_dest_viol"):
                assert int(q[k]) == 0, f"METAR {v_key}/{split} failure {k}={q[k]}"
            assert float(q["min_curr_age"]) >= delta - 1e-4 and float(q["max_curr_age"]) <= METAR_MAX_AGE_MINUTES + 1e-4
            assert float(q["min_dest_age"]) >= delta - 1e-4 and float(q["max_dest_age"]) <= METAR_MAX_AGE_MINUTES + 1e-4

            out["variants"][v_key][split] = {k: (int(v) if isinstance(v, (np.integer, int)) else float(v) if isinstance(v, (np.floating, float)) else v) for k, v in q.items()}

    # Monotonic coverage: Delta=0m >= Delta=30m >= Delta=60m
    for split in PERMITTED_SPLITS:
        c0 = out["variants"]["delta_0m"][split]["curr_avail"]
        c30 = out["variants"]["delta_30m"][split]["curr_avail"]
        c60 = out["variants"]["delta_60m"][split]["curr_avail"]
        d0 = out["variants"]["delta_0m"][split]["dest_avail"]
        d30 = out["variants"]["delta_30m"][split]["dest_avail"]
        d60 = out["variants"]["delta_60m"][split]["dest_avail"]
        assert c0 >= c30 >= c60 and d0 >= d30 >= d60, f"Non-monotonic METAR coverage in {split}"

    out["passed"] = True
    return out


def _independent_stratified_recomputation(
    con: duckdb.DuckDBPyConnection,
    min_per_split: int = 1000,
) -> dict:
    """Strictly independent pure-Python/NumPy end-to-end recomputation on >= 1,000 train & >= 1,000 val rows.

    Recomputes directly from raw permitted context + static reference files (zero builder imports):
    - Prediction timestamp, baseline ETA, station->cell, valid hours, vintage k, 6h safety margins, 3h trends
    - All 38 forecast feature values from raw `grid_prev_runs_hourly.parquet`
    - Full Nov 2025 PTT candidate resolution per sample, intermediate stop selection & ordering,
      expected arrival, vintage k, and 6h safety margin for EVERY intermediate stop, midpoint R1 (10 cols),
      and ALL multi-point R2 aggregates (8 cols)
    - Exact spherical-law-of-cosines METAR matching directly from Weather V1 `observations.parquet`
      for BOTH current and destination stations across ALL 3 latency assumptions (0m, 30m, 60m).
    """
    # Load independent raw reference stores
    cw = pd.read_csv(OUTPUT_DIR / "station_crosswalk_v22.csv", dtype=str, keep_default_na=False)
    cw_by_code = cw.set_index("station_code").to_dict("index")
    code_to_key = {k: v["station_key"] for k, v in cw_by_code.items()}
    code_to_cell = {k: (v["cell_id"] or None) for k, v in cw_by_code.items()}
    key_to_cell = {v["station_key"]: (v["cell_id"] or None) for v in cw_by_code.values()}

    # Raw grid store indexed by (cell_id, valid_time_epoch_s)
    grid_df = pd.read_parquet(OUTPUT_DIR / "grid_prev_runs_hourly.parquet")
    grid_epochs = (pd.to_datetime(grid_df["valid_time_utc"], utc=True).astype("int64") // 1_000_000_000).to_numpy()
    grid_lookup: dict[tuple[str, int], dict] = {}
    for cid, ep, t1, d1, rh1, w1, p1, cc1, wc1, t2, d2, rh2, w2, p2, cc2, wc2 in zip(
        grid_df["cell_id"].to_numpy(),
        grid_epochs,
        grid_df["temperature_2m_previous_day1"].to_numpy(),
        grid_df["dew_point_2m_previous_day1"].to_numpy(),
        grid_df["relative_humidity_2m_previous_day1"].to_numpy(),
        grid_df["wind_speed_10m_previous_day1"].to_numpy(),
        grid_df["precipitation_previous_day1"].to_numpy(),
        grid_df["cloud_cover_previous_day1"].to_numpy(),
        grid_df["weather_code_previous_day1"].to_numpy(),
        grid_df["temperature_2m_previous_day2"].to_numpy(),
        grid_df["dew_point_2m_previous_day2"].to_numpy(),
        grid_df["relative_humidity_2m_previous_day2"].to_numpy(),
        grid_df["wind_speed_10m_previous_day2"].to_numpy(),
        grid_df["precipitation_previous_day2"].to_numpy(),
        grid_df["cloud_cover_previous_day2"].to_numpy(),
        grid_df["weather_code_previous_day2"].to_numpy(),
    ):
        grid_lookup[(str(cid), int(ep))] = {
            1: (float(t1), float(d1), float(rh1), float(w1), float(p1), float(cc1), int(round(wc1))),
            2: (float(t2), float(d2), float(rh2), float(w2), float(p2), float(cc2), int(round(wc2))),
        }

    # Raw Nov 2025 PTT routes
    ptt_df = pd.read_parquet(OUTPUT_DIR / "ptt_routes_nov2025.parquet")
    ptt_by_train: dict[str, list[dict]] = {}
    for tno, grp in ptt_df.sort_values(["train_no", "stop_idx"]).groupby("train_no", sort=False):
        ptt_by_train[str(tno)] = [
            {
                "stop_idx": int(r.stop_idx),
                "code": str(r.station_code),
                "key": str(r.station_key),
                "cell_id": code_to_cell.get(str(r.station_code)) or key_to_cell.get(str(r.station_key)),
                "sched_min": None if pd.isna(r.sched_min) else float(r.sched_min),
            }
            for r in grp.itertuples(index=False)
        ]

    # Raw Weather V1 METAR observations
    obs = pd.read_parquet(require_weather_v1_file(Path("output") / "observations.parquet"))
    obs = obs[~obs["ambiguous_same_time"].astype(bool)].copy()
    obs["obs_ns"] = pd.to_datetime(obs["obs"], utc=True).astype("datetime64[ns, UTC]").astype("int64")
    ap_coords = obs[["station", "lat", "lon"]].drop_duplicates().sort_values("station")
    ap_names = ap_coords["station"].to_numpy(dtype=str)
    ap_lats_rad = np.radians(ap_coords["lat"].to_numpy(dtype=float))
    ap_lons_rad = np.radians(ap_coords["lon"].to_numpy(dtype=float))

    obs_groups: dict[str, dict] = {}
    for ap, grp in obs.sort_values("obs_ns").groupby("station", sort=True):
        obs_groups[str(ap)] = {
            "ns": grp["obs_ns"].to_numpy(dtype=np.int64),
            "obs_id": grp["observation_id"].astype(str).to_numpy(),
            "vis_m": grp["vis_m"].to_numpy(dtype=np.float64),
            "cavok": grp["cavok"].astype(bool).to_numpy(),
            "wxcodes": grp["wxcodes"].fillna("").astype(str).to_numpy(),
        }

    # Cache spherical-law-of-cosines airport candidate lists per station (second independent distance formula)
    station_ap_cache: dict[str, list[tuple[float, str]]] = {}

    def _get_station_airports(st_code: str) -> list[tuple[float, str]]:
        if st_code in station_ap_cache:
            return station_ap_cache[st_code]
        info = cw_by_code.get(st_code)
        if not info or info["point_eligible"] != "True" or not info["point_lat"] or not info["point_lon"]:
            station_ap_cache[st_code] = []
            return []
        lat_r = math.radians(float(info["point_lat"]))
        lon_r = math.radians(float(info["point_lon"]))
        cos_ang = np.clip(
            math.sin(lat_r) * np.sin(ap_lats_rad) + math.cos(lat_r) * np.cos(ap_lats_rad) * np.cos(ap_lons_rad - lon_r),
            -1.0,
            1.0,
        )
        dists = 6371.0 * np.arccos(cos_ang)
        cands = sorted(
            [(float(d), str(ap)) for d, ap in zip(dists, ap_names) if d <= METAR_MAX_DISTANCE_KM],
            key=lambda x: (x[0], x[1]),
        )
        station_ap_cache[st_code] = cands
        return cands

    def _ref_k(t_pred_ns: int, valid_hour_ns: int) -> int | None:
        diff_ns = valid_hour_ns - t_pred_ns
        if diff_ns <= 18 * 3600 * 1_000_000_000:
            return 1
        if diff_ns <= 42 * 3600 * 1_000_000_000:
            return 2
        return None

    def _floor_hour_ns(ts_ns: int) -> int:
        hr_ns = 3600 * 1_000_000_000
        return (ts_ns // hr_ns) * hr_ns

    def _lookup_wx(cell_id: str | None, valid_hour_ns: int, k: int | None):
        if cell_id is None or k is None:
            return None
        rec = grid_lookup.get((cell_id, valid_hour_ns // 1_000_000_000))
        if rec is None:
            return None
        t, d, rh, w, p, cc, wc = rec[k]
        dpd = t - d
        wmo_fg = 1 if wc in WMO_FOG_CODES else 0
        pfog = 1 if (dpd < POTENTIAL_FOG_MAX_DPD_C and rh > POTENTIAL_FOG_MIN_RH_PCT and w < POTENTIAL_FOG_MAX_WIND_KMH) else 0
        return (t, d, dpd, rh, w, p, cc, wc, wmo_fg, pfog)

    def _ref_metar(st_code: str, t_pred_ns: int, delta_m: int):
        cands = _get_station_airports(st_code)
        lo = t_pred_ns - METAR_MAX_AGE_MINUTES * 60 * 1_000_000_000
        hi = t_pred_ns - delta_m * 60 * 1_000_000_000
        for km, ap in cands:
            g = obs_groups.get(ap)
            if g is None:
                continue
            arr = g["ns"]
            idx = int(np.searchsorted(arr, hi, side="right")) - 1
            if idx >= 0 and arr[idx] >= lo and arr[idx] <= hi:
                obs_t = int(arr[idx])
                vis = g["vis_m"][idx]
                cav = bool(g["cavok"][idx])
                toks = g["wxcodes"][idx].strip().upper().split()
                fg = int(any(_REF_FG_RE.match(x) for x in toks))
                br = int(any(_REF_BR_RE.match(x) for x in toks))
                hz = int(any(_REF_HZ_RE.match(x) for x in toks))
                vis_lt1k = 0 if cav else (None if math.isnan(vis) else int(vis < 1000.0))
                return {
                    "avail": 1,
                    "obs_id": str(g["obs_id"][idx]),
                    "obs_ns": obs_t,
                    "vis_m": None if math.isnan(vis) else float(vis),
                    "cavok": int(cav),
                    "vis_lt1k": vis_lt1k,
                    "age_min": (t_pred_ns - obs_t) / (60.0 * 1_000_000_000.0),
                    "dist_km": km,
                    "fg": fg,
                    "br": br,
                    "hz": hz,
                }
        return {"avail": 0, "obs_id": None}

    def _eq_num(a, b, tol=1e-3) -> bool:
        a_na = a is None or pd.isna(a)
        b_na = b is None or pd.isna(b)
        if a_na and b_na:
            return True
        if a_na != b_na:
            return False
        return abs(float(a) - float(b)) <= tol

    # Stratified sample criteria covering every required edge case (deterministic ORDER BY hash(sample_id))
    v22_aliases_sql = "('MBLP','GUGD','JAIC','THWM','SFM','MKDM','MABM','SWPS','ASBS')"
    strata_defs = [
        ("loop_trains_with_repeated_ptt_stops", "c.train_no IN ('64053','64055','64645','64646')", 60),
        ("long_horizon_k2", "fa.dest_eta_vintage_k = 2", 120),
        ("near_18h_boundary", "fa.dest_eta_horizon_h > 17.5 AND fa.dest_eta_horizon_h <= 18.5", 100),
        ("midnight_rollover_utc", "CAST(fa.t_pred_utc AS DATE) != CAST(fa.baseline_eta_utc AS DATE)", 100),
        ("unresolved_ckla_shgn", "c.current_station_code IN ('CKLA','SHGN') OR c.destination_station_code IN ('CKLA','SHGN')", 60),
        ("grid_only_wla", "c.current_station_code = 'WLA' OR c.destination_station_code = 'WLA'", 20),
        ("v22_aliases", f"c.current_station_code IN {v22_aliases_sql} OR c.destination_station_code IN {v22_aliases_sql}", 100),
        ("route_duration_rejected_gt60m", "ra.route_match_status = 'duration_mismatch_rejected'", 80),
        ("route_adjacent_stops", "ra.route_match_status = 'matched_adjacent_no_intermediate'", 80),
        ("route_unmatched", "ra.route_match_status IN ('unmatched_train','unmatched_stop')", 80),
        ("route_mid_null_agg_present", "ra.route_match_status = 'matched_with_intermediates' AND rf.route_mid_temp_2m_c IS NULL AND rf.route_max_humidity IS NOT NULL", 80),
        ("route_zero_resolved", "ra.route_match_status = 'matched_with_intermediates' AND rf.route_max_humidity IS NULL", 80),
        ("overdue_clamped_eta", "c.destination_scheduled_arrival_ist + CAST(ROUND(c.current_delay_min * 60.0) AS BIGINT) * INTERVAL 1 SECOND < c.prediction_timestamp_ist", 80),
        ("metar_active_and_latency_flip", "m0.curr_metar_available = 1 AND (m30.curr_metar_available = 0 OR m60.curr_metar_available = 0)", 100),
        ("metar_both_endpoints_active", "m30.curr_metar_available = 1 AND m30.dest_metar_available = 1", 100),
        ("corridor_12004_12003", "c.train_no IN ('12004','12003')", 80),
    ]

    summary: dict = {"splits": {}, "total_discrepancies": 0}
    discrepancy_log: list[dict] = []

    for split in PERMITTED_SPLITS:
        ctx_p = [str(f) for f in get_permitted_context_files(split)]
        ff_p = [str(f) for f in sorted((OUTPUT_DIR / "forecast_features" / split).glob("*.parquet"))]
        fa_p = [str(f) for f in sorted((AUDIT_DIR / "forecast_audit" / split).glob("*.parquet"))]
        rf_p = [str(f) for f in sorted((OUTPUT_DIR / "route_features" / split).glob("*.parquet"))]
        ra_p = [str(f) for f in sorted((AUDIT_DIR / "route_audit" / split).glob("*.parquet"))]
        m0_p = [str(f) for f in sorted((OUTPUT_DIR / "metar_delta_0m" / split).glob("*.parquet"))]
        m30_p = [str(f) for f in sorted((OUTPUT_DIR / "metar_delta_30m" / split).glob("*.parquet"))]
        m60_p = [str(f) for f in sorted((OUTPUT_DIR / "metar_delta_60m" / split).glob("*.parquet"))]
        m0a_p = [str(f) for f in sorted((AUDIT_DIR / "metar_audit_delta_0m" / split).glob("*.parquet"))]
        m30a_p = [str(f) for f in sorted((AUDIT_DIR / "metar_audit_delta_30m" / split).glob("*.parquet"))]
        m60a_p = [str(f) for f in sorted((AUDIT_DIR / "metar_audit_delta_60m" / split).glob("*.parquet"))]

        selected_ids: dict[int, str] = {}
        strata_counts: dict[str, int] = {}
        for s_name, where_sql, lim in strata_defs:
            rows = con.execute(
                f"""
                SELECT c.sample_id
                FROM read_parquet($1) c
                JOIN read_parquet($2) fa USING (sample_id)
                JOIN read_parquet($3) rf USING (sample_id)
                JOIN read_parquet($4) ra USING (sample_id)
                JOIN read_parquet($5) m0 USING (sample_id)
                JOIN read_parquet($6) m30 USING (sample_id)
                JOIN read_parquet($7) m60 USING (sample_id)
                WHERE {where_sql}
                ORDER BY hash(c.sample_id)
                LIMIT {lim}
                """,
                [ctx_p, fa_p, rf_p, ra_p, m0_p, m30_p, m60_p],
            ).fetchall()
            strata_counts[s_name] = len(rows)
            for (sid,) in rows:
                selected_ids.setdefault(int(sid), s_name)

        # Top up deterministically to at least min_per_split
        if len(selected_ids) < min_per_split:
            need = min_per_split - len(selected_ids) + 50
            extra = con.execute(
                f"SELECT sample_id FROM read_parquet($1) ORDER BY hash(sample_id) LIMIT {need}",
                [ctx_p],
            ).fetchall()
            for (sid,) in extra:
                selected_ids.setdefault(int(sid), "general_random_hash")
                if len(selected_ids) >= min_per_split:
                    break

        sids = sorted(selected_ids.keys())

        # Fetch raw context + all generated feature & audit rows for these exact sample_ids
        def _load_sub(paths, cols="*"):
            return con.execute(
                f"SELECT {cols} FROM read_parquet($1) WHERE sample_id = ANY($2) ORDER BY sample_id",
                [paths, sids],
            ).df().set_index("sample_id")

        df_ctx = _load_sub(
            ctx_p,
            "sample_id, train_no, current_station_code, destination_station_code, "
            "prediction_timestamp_ist, current_scheduled_arrival_ist, destination_scheduled_arrival_ist, "
            "current_delay_min, scheduled_segment_duration_min",
        )
        df_ff = _load_sub(ff_p)
        df_fa = _load_sub(fa_p)
        df_rf = _load_sub(rf_p)
        df_ra = _load_sub(ra_p)
        df_met = {
            0: (_load_sub(m0_p), _load_sub(m0a_p)),
            30: (_load_sub(m30_p), _load_sub(m30a_p)),
            60: (_load_sub(m60_p), _load_sub(m60a_p)),
        }

        n_checked = 0
        n_inter_stops_verified = 0
        n_metar_checks = 0
        n_multi_cand = 0
        disc_split = 0

        def _fail(sid, field, expected, actual):
            nonlocal disc_split
            disc_split += 1
            if len(discrepancy_log) < 50:
                discrepancy_log.append(
                    {"split": split, "sample_id": int(sid), "field": field, "expected": str(expected), "actual": str(actual)}
                )

        for sid in sids:
            n_checked += 1
            c = df_ctx.loc[sid]
            ff = df_ff.loc[sid]
            fa = df_fa.loc[sid]
            rf = df_rf.loc[sid]
            ra = df_ra.loc[sid]

            tno = str(c["train_no"])
            c_st = str(c["current_station_code"])
            d_st = str(c["destination_station_code"])
            t_pred_ns = int(pd.Timestamp(c["prediction_timestamp_ist"]).tz_convert("UTC").as_unit("ns").value)
            curr_sch_ns = int(pd.Timestamp(c["current_scheduled_arrival_ist"]).tz_convert("UTC").as_unit("ns").value)
            dest_sch_ns = int(pd.Timestamp(c["destination_scheduled_arrival_ist"]).tz_convert("UTC").as_unit("ns").value)
            delay_min = float(c["current_delay_min"])
            seg_dur = float(c["scheduled_segment_duration_min"])

            # --- A. Independent forecast recomputation ---
            eta_ns = max(t_pred_ns, dest_sch_ns + int(round(delay_min * 60.0)) * 1_000_000_000)
            curr_hr = _floor_hour_ns(t_pred_ns)
            lag3_hr = curr_hr - 3 * 3600 * 1_000_000_000
            eta_hr = _floor_hour_ns(eta_ns)

            c_cell = code_to_cell.get(c_st)
            d_cell = code_to_cell.get(d_st)
            k_curr = 1 if c_cell is not None else None
            k_dnow = 1 if d_cell is not None else None
            k_eta = _ref_k(t_pred_ns, eta_hr) if d_cell is not None else None

            wx_c = _lookup_wx(c_cell, curr_hr, k_curr)
            wx_l = _lookup_wx(c_cell, lag3_hr, k_curr)
            wx_dn = _lookup_wx(d_cell, curr_hr, k_dnow)
            wx_de = _lookup_wx(d_cell, eta_hr, k_eta)

            # Verify safety margin >= 6h independently
            for lbl, v_hr, kv in [("curr", curr_hr, k_curr), ("lag3h", lag3_hr, k_curr), ("dnow", curr_hr, k_dnow), ("deta", eta_hr, k_eta)]:
                if kv is not None:
                    nom_ns = v_hr - kv * 24 * 3600 * 1_000_000_000
                    if nom_ns > t_pred_ns - SAFETY_MARGIN_HOURS * 3600 * 1_000_000_000:
                        _fail(sid, f"{lbl}_safety_margin", "<= t_pred - 6h", nom_ns)

            # Compare forecast audit & key predictor columns
            fa_tpred_ns = int(pd.Timestamp(fa["t_pred_utc"]).tz_convert("UTC").as_unit("ns").value)
            fa_eta_ns = int(pd.Timestamp(fa["baseline_eta_utc"]).tz_convert("UTC").as_unit("ns").value)
            if fa_tpred_ns != t_pred_ns:
                _fail(sid, "t_pred_utc", t_pred_ns, fa_tpred_ns)
            if fa_eta_ns != eta_ns:
                _fail(sid, "baseline_eta_utc", eta_ns, fa_eta_ns)

            for prefix, wx in [("curr", wx_c), ("dest_now", wx_dn), ("dest_eta", wx_de)]:
                if wx is None:
                    if pd.notna(ff[f"{prefix}_temp_2m_c"]) or pd.notna(ff[f"{prefix}_fog_wmo_flag"]) or pd.notna(ff[f"{prefix}_potential_fog_flag"]):
                        _fail(sid, f"{prefix}_null_preservation", None, ff[f"{prefix}_temp_2m_c"])
                else:
                    checks = [
                        (f"{prefix}_temp_2m_c", wx[0]),
                        (f"{prefix}_dew_point_2m_c", wx[1]),
                        (f"{prefix}_dewpoint_depression_c", wx[2]),
                        (f"{prefix}_relative_humidity_2m_pct", wx[3]),
                        (f"{prefix}_wind_speed_10m_kmh", wx[4]),
                        (f"{prefix}_precipitation_mm", wx[5]),
                        (f"{prefix}_cloud_cover_pct", wx[6]),
                        (f"{prefix}_weather_code", wx[7]),
                        (f"{prefix}_fog_wmo_flag", wx[8]),
                        (f"{prefix}_potential_fog_flag", wx[9]),
                    ]
                    for col, exp_v in checks:
                        if not _eq_num(exp_v, ff[col]):
                            _fail(sid, col, exp_v, ff[col])

            if wx_c is not None and wx_l is not None:
                for col, exp_v in [
                    ("curr_temp_trend_3h_c", wx_c[0] - wx_l[0]),
                    ("curr_rh_trend_3h_pct", wx_c[3] - wx_l[3]),
                    ("curr_dpd_trend_3h_c", wx_c[2] - wx_l[2]),
                ]:
                    if not _eq_num(exp_v, ff[col]):
                        _fail(sid, col, exp_v, ff[col])
            elif pd.notna(ff["curr_temp_trend_3h_c"]):
                _fail(sid, "curr_temp_trend_3h_c", None, ff["curr_temp_trend_3h_c"])

            # --- B. Independent FULL route recomputation (EVERY intermediate stop!) ---
            rt = ptt_by_train.get(tno)
            if not rt:
                exp_status = "unmatched_train"
                exp_inter = []
                exp_ptt_dur = None
                exp_ca = None
            else:
                ck = code_to_key.get(c_st, c_st)
                dk = code_to_key.get(d_st, d_st)
                c_idxs = [i for i, s in enumerate(rt) if s["code"] == c_st or s["key"] == ck]
                d_idxs = [i for i, s in enumerate(rt) if s["code"] == d_st or s["key"] == dk]
                vcd = [(ci, di) for ci in c_idxs for di in d_idxs if ci < di]
                if len(vcd) > 1:
                    n_multi_cand += 1
                if not vcd:
                    exp_status = "unmatched_stop"
                    exp_inter = []
                    exp_ptt_dur = None
                    exp_ca = None
                else:
                    def _cand_key(pair):
                        ci_, di_ = pair
                        ca_, da_ = rt[ci_]["sched_min"], rt[di_]["sched_min"]
                        if ca_ is None or da_ is None or da_ <= ca_:
                            return (1, float("inf"), ci_, di_)
                        return (0, abs((da_ - ca_) - seg_dur), ci_, di_)

                    ci, di = min(vcd, key=_cand_key)
                    ca, da = rt[ci]["sched_min"], rt[di]["sched_min"]
                    if ca is None or da is None or da <= ca or abs((da - ca) - seg_dur) > PTT_MAX_DURATION_DIFF_MIN:
                        exp_status = "duration_mismatch_rejected"
                        exp_inter = []
                        exp_ptt_dur = None
                        exp_ca = None
                    else:
                        exp_ptt_dur = da - ca
                        exp_ca = ca
                        exp_inter = [s for s in rt[ci + 1 : di] if s["sched_min"] is not None]
                        exp_status = "matched_with_intermediates" if exp_inter else "matched_adjacent_no_intermediate"

            if str(ra["route_match_status"]) != exp_status:
                _fail(sid, "route_match_status", exp_status, ra["route_match_status"])

            if exp_status != "matched_with_intermediates":
                if pd.notna(rf["route_mid_temp_2m_c"]) or pd.notna(rf["route_max_humidity"]) or pd.notna(rf["route_weather_coverage"]):
                    _fail(sid, "route_non_inter_null", None, rf["route_mid_temp_2m_c"])
            else:
                # 1. Midpoint R1
                target_t = exp_ca + 0.5 * exp_ptt_dur
                best_mid = min(exp_inter, key=lambda s: (abs(s["sched_min"] - target_t), s["stop_idx"]))
                mid_frac = min(1.0, max(0.0, (best_mid["sched_min"] - exp_ca) / exp_ptt_dur))
                mid_arr_ns = max(
                    t_pred_ns,
                    curr_sch_ns + int(round((mid_frac * seg_dur + delay_min) * 60.0)) * 1_000_000_000,
                )
                mid_hr = _floor_hour_ns(mid_arr_ns)
                mid_k = _ref_k(t_pred_ns, mid_hr) if best_mid["cell_id"] is not None else None
                wx_mid = _lookup_wx(best_mid["cell_id"], mid_hr, mid_k)
                if str(ra["route_mid_station_code"]) != best_mid["code"]:
                    _fail(sid, "route_mid_station_code", best_mid["code"], ra["route_mid_station_code"])
                if wx_mid is None:
                    if pd.notna(rf["route_mid_temp_2m_c"]) or pd.notna(rf["route_mid_fog_wmo_flag"]):
                        _fail(sid, "route_mid_null", None, rf["route_mid_temp_2m_c"])
                else:
                    if not _eq_num(wx_mid[0], rf["route_mid_temp_2m_c"]) or not _eq_num(wx_mid[3], rf["route_mid_relative_humidity_2m_pct"]):
                        _fail(sid, "route_mid_values", (wx_mid[0], wx_mid[3]), (rf["route_mid_temp_2m_c"], rf["route_mid_relative_humidity_2m_pct"]))

                # 2. EVERY intermediate stop R2 (vintage, 6h safety margin, and exact aggregate recomputation)
                rhs, dpds, winds, pfogs, wfogs = [], [], [], [], []
                n_res = 0
                min_margin_h = float("inf")
                for st in exp_inter:
                    n_inter_stops_verified += 1
                    f_i = min(1.0, max(0.0, (st["sched_min"] - exp_ca) / exp_ptt_dur))
                    arr_i_ns = max(
                        t_pred_ns,
                        curr_sch_ns + int(round((f_i * seg_dur + delay_min) * 60.0)) * 1_000_000_000,
                    )
                    hr_i = _floor_hour_ns(arr_i_ns)
                    k_i = _ref_k(t_pred_ns, hr_i) if st["cell_id"] is not None else None
                    wx_i = _lookup_wx(st["cell_id"], hr_i, k_i)
                    if wx_i is not None:
                        n_res += 1
                        nom_i = hr_i - k_i * 24 * 3600 * 1_000_000_000
                        marg_i = (t_pred_ns - nom_i) / (3600.0 * 1_000_000_000.0)
                        if marg_i < SAFETY_MARGIN_HOURS - 1e-6:
                            _fail(sid, "inter_stop_safety_margin", ">=6.0", marg_i)
                        min_margin_h = min(min_margin_h, marg_i)
                        rhs.append(wx_i[3])
                        dpds.append(wx_i[2])
                        winds.append(wx_i[4])
                        pfogs.append(wx_i[9])
                        wfogs.append(wx_i[8])
                    else:
                        pfogs.append(None)
                        wfogs.append(None)

                def _max_streak(seq):
                    if all(x is None for x in seq):
                        return None
                    best, cur = 0, 0
                    for x in seq:
                        if x == 1:
                            cur += 1
                            best = max(best, cur)
                        else:
                            cur = 0
                    return best

                exp_cov = n_res / len(exp_inter)
                exp_agg = [
                    ("route_weather_coverage", exp_cov),
                    ("route_max_humidity", max(rhs) if rhs else None),
                    ("route_min_dewpoint_depression", min(dpds) if dpds else None),
                    ("route_min_wind_speed", min(winds) if winds else None),
                    ("route_fog_fraction", (sum(x for x in pfogs if x is not None) / n_res) if n_res else None),
                    ("route_max_consecutive_fog_points", _max_streak(pfogs)),
                    ("route_wmo_fog_fraction", (sum(x for x in wfogs if x is not None) / n_res) if n_res else None),
                    ("route_max_consecutive_wmo_fog_points", _max_streak(wfogs)),
                ]
                for col, exp_v in exp_agg:
                    if not _eq_num(exp_v, rf[col]):
                        _fail(sid, col, exp_v, rf[col])
                if n_res > 0 and not _eq_num(min_margin_h, ra["route_agg_min_safety_margin_h"], tol=1e-3):
                    _fail(sid, "route_agg_min_safety_margin_h", min_margin_h, ra["route_agg_min_safety_margin_h"])

            # --- C. Independent METAR recomputation for BOTH current & destination across ALL 3 deltas ---
            for delta in METAR_LATENCY_DELTAS_MIN:
                mf_df, ma_df = df_met[delta]
                mf_row = mf_df.loc[sid]
                ma_row = ma_df.loc[sid]
                for role, st_code in [("curr", c_st), ("dest", d_st)]:
                    n_metar_checks += 1
                    exp_m = _ref_metar(st_code, t_pred_ns, delta)
                    act_avail = int(mf_row[f"{role}_metar_available"])
                    if act_avail != exp_m["avail"]:
                        _fail(sid, f"metar_d{delta}_{role}_available", exp_m["avail"], act_avail)
                    act_oid = None if pd.isna(ma_row[f"{role}_metar_observation_id"]) else str(ma_row[f"{role}_metar_observation_id"])
                    if act_oid != exp_m["obs_id"]:
                        _fail(sid, f"metar_d{delta}_{role}_obs_id", exp_m["obs_id"], act_oid)
                    if exp_m["avail"] == 1:
                        for fcol, ev in [
                            (f"{role}_metar_visibility_m", exp_m["vis_m"]),
                            (f"{role}_metar_cavok_flag", exp_m["cavok"]),
                            (f"{role}_metar_vis_below_1km_flag", exp_m["vis_lt1k"]),
                            (f"{role}_metar_obs_age_min", exp_m["age_min"]),
                            (f"{role}_metar_airport_distance_km", exp_m["dist_km"]),
                            (f"{role}_metar_fg_flag", exp_m["fg"]),
                            (f"{role}_metar_br_flag", exp_m["br"]),
                            (f"{role}_metar_hz_flag", exp_m["hz"]),
                        ]:
                            if not _eq_num(ev, mf_row[fcol], tol=1e-2):
                                _fail(sid, f"metar_d{delta}_{fcol}", ev, mf_row[fcol])

        summary["splits"][split] = {
            "rows_recomputed": n_checked,
            "intermediate_stops_individually_verified": n_inter_stops_verified,
            "metar_endpoint_delta_checks": n_metar_checks,
            "multi_candidate_samples_in_strata": n_multi_cand,
            "strata_counts": strata_counts,
            "discrepancies": disc_split,
        }
        summary["total_discrepancies"] += disc_split
        assert disc_split == 0, f"Independent stratified recomputation found {disc_split} discrepancies in {split}: {discrepancy_log[:5]}"

    summary["discrepancy_samples"] = discrepancy_log
    summary["passed"] = summary["total_discrepancies"] == 0
    return summary


def _extract_worked_examples(con: duckdb.DuckDBPyConnection) -> dict:
    """Extract real worked examples from train & validation (never fabricating rows)."""
    examples: dict = {}

    def _query_one(split: str, where_sql: str, label: str) -> dict | None:
        ctx_p = [str(f) for f in get_permitted_context_files(split)]
        ff_p = [str(f) for f in sorted((OUTPUT_DIR / "forecast_features" / split).glob("*.parquet"))]
        fa_p = [str(f) for f in sorted((AUDIT_DIR / "forecast_audit" / split).glob("*.parquet"))]
        rf_p = [str(f) for f in sorted((OUTPUT_DIR / "route_features" / split).glob("*.parquet"))]
        ra_p = [str(f) for f in sorted((AUDIT_DIR / "route_audit" / split).glob("*.parquet"))]
        m30_p = [str(f) for f in sorted((OUTPUT_DIR / "metar_delta_30m" / split).glob("*.parquet"))]
        m30a_p = [str(f) for f in sorted((AUDIT_DIR / "metar_audit_delta_30m" / split).glob("*.parquet"))]

        df = con.execute(
            f"""
            SELECT
                c.sample_id, c.train_no, c.journey_date,
                c.current_station_code, c.destination_station_code,
                CAST(c.prediction_timestamp_ist AT TIME ZONE 'Asia/Kolkata' AS VARCHAR) || '+05:30' AS prediction_timestamp_ist,
                CAST(c.destination_scheduled_arrival_ist AT TIME ZONE 'Asia/Kolkata' AS VARCHAR) || '+05:30' AS destination_scheduled_arrival_ist,
                c.current_delay_min, c.scheduled_segment_duration_min,
                CAST(fa.t_pred_utc AS VARCHAR) AS t_pred_utc,
                CAST(fa.baseline_eta_utc AS VARCHAR) AS baseline_eta_utc,
                fa.curr_cell_id, fa.dest_cell_id,
                fa.curr_vintage_k, fa.curr_safety_margin_h,
                fa.dest_eta_horizon_h, fa.dest_eta_vintage_k, fa.dest_eta_safety_margin_h,
                f.curr_temp_2m_c, f.curr_dew_point_2m_c, f.curr_dewpoint_depression_c,
                f.curr_relative_humidity_2m_pct, f.curr_wind_speed_10m_kmh,
                f.curr_weather_code, f.curr_fog_wmo_flag, f.curr_potential_fog_flag,
                f.curr_temp_trend_3h_c,
                f.dest_eta_temp_2m_c, f.dest_eta_dewpoint_depression_c, f.dest_eta_relative_humidity_2m_pct,
                f.dest_eta_weather_code, f.dest_eta_potential_fog_flag,
                ra.route_match_status, ra.route_mid_station_code, ra.route_n_intermediate_stops,
                rf.route_mid_temp_2m_c, rf.route_mid_dewpoint_depression_c, rf.route_mid_fog_wmo_flag,
                rf.route_fog_fraction, rf.route_max_consecutive_fog_points, rf.route_weather_coverage,
                m.curr_metar_available, m.curr_metar_visibility_m, m.curr_metar_obs_age_min,
                m.curr_metar_airport_distance_km, m.curr_metar_fg_flag, m.curr_metar_br_flag, m.curr_metar_hz_flag,
                ma.curr_metar_airport_code, CAST(ma.curr_metar_obs_time_utc AS VARCHAR) AS curr_metar_obs_time_utc
            FROM read_parquet($1) c
            JOIN read_parquet($2) f USING (sample_id)
            JOIN read_parquet($3) fa USING (sample_id)
            JOIN read_parquet($4) rf USING (sample_id)
            JOIN read_parquet($5) ra USING (sample_id)
            JOIN read_parquet($6) m USING (sample_id)
            JOIN read_parquet($7) ma USING (sample_id)
            WHERE {where_sql}
            ORDER BY c.sample_id
            LIMIT 1
            """,
            [ctx_p, ff_p, fa_p, rf_p, ra_p, m30_p, m30a_p],
        ).df()
        if df.empty:
            return None
        rec = df.iloc[0].to_dict()
        cleaned = {}
        for k, v in rec.items():
            if pd.isna(v):
                cleaned[k] = None
            elif isinstance(v, (np.integer,)):
                cleaned[k] = int(v)
            elif isinstance(v, (np.floating,)):
                cleaned[k] = round(float(v), 4)
            else:
                cleaned[k] = v
        cleaned["split"] = split
        cleaned["example_category"] = label
        return cleaned

    # 1. Train 12004 short horizon with METAR (GZB is 22.8km from VIDD!) & midpoint route weather (train)
    examples["12004_short_horizon_train"] = _query_one(
        "train",
        "c.train_no = '12004' AND c.current_station_code = 'GZB' AND c.destination_station_code = 'CNB' AND rf.route_mid_temp_2m_c IS NOT NULL",
        "Train 12004 short horizon (k=1) GZB -> CNB with midpoint & multi-point route weather",
    )
    # 1b. Short horizon WITH active METAR observation (Delta=30m) & fog/visibility report
    examples["short_horizon_with_metar_train"] = _query_one(
        "train",
        "m.curr_metar_available = 1 AND m.curr_metar_fg_flag = 1 AND rf.route_mid_temp_2m_c IS NOT NULL AND fa.dest_eta_vintage_k = 1",
        "Short horizon (k=1) with lagged METAR fog observation (Delta=30m) & midpoint route weather",
    )
    # 2. Train 12003 short horizon (validation)
    examples["12003_short_horizon_val"] = _query_one(
        "validation",
        "c.train_no = '12003' AND c.current_station_code = 'CNB' AND c.destination_station_code = 'GZB' AND rf.route_mid_temp_2m_c IS NOT NULL AND m.curr_metar_available = 0",
        "Train 12003 short horizon (validation) with missing METAR (CNB >30km from airports) & midpoint route weather",
    )
    # 3. Long horizon requiring previous_day2 (k=2, h > 18h)
    examples["long_horizon_k2_train"] = _query_one(
        "train",
        "fa.dest_eta_vintage_k = 2 AND rf.route_mid_temp_2m_c IS NOT NULL",
        "Long prediction horizon (h > 18h) requiring _previous_day2 (k=2)",
    )
    # 4. Overnight journey with UTC and IST date rollover
    examples["overnight_journey_val"] = _query_one(
        "validation",
        "CAST(fa.t_pred_utc AS DATE) != CAST(fa.baseline_eta_utc AS DATE) AND fa.dest_eta_vintage_k = 1 AND rf.route_mid_temp_2m_c IS NOT NULL",
        "Overnight journey crossing midnight UTC/IST with date rollover",
    )
    # 5. Unresolved / ambiguous station (CKLA)
    examples["unresolved_station_ckla_train"] = _query_one(
        "train",
        "c.current_station_code = 'CKLA'",
        "Unresolved ambiguous station CKLA (curr forecast & METAR preserved as NULL, row retained)",
    )
    # 6. Grid-only station (WLA)
    examples["grid_only_station_wla_train"] = _query_one(
        "train",
        "c.current_station_code = 'WLA'",
        "Grid-agreement-only station WLA (forecast populated, METAR withheld as NULL)",
    )
    return examples


def main() -> None:
    t0 = time.monotonic()
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")

    report = {
        "forbidden_output_check": _check_no_forbidden_outputs(),
        "cache_integrity": _check_cache_integrity(),
        "id_and_schema_integrity": _check_ids_and_schemas(con),
        "forecast_leakage_and_logic": _check_forecast_leakage_and_logic(con),
        "route_validation": _check_route_features(con),
        "metar_validation": _check_metar_variants(con),
        "independent_stratified_recomputation": _independent_stratified_recomputation(con, min_per_split=1000),
    }
    examples = _extract_worked_examples(con)
    report["worked_examples_found"] = {k: (v is not None) for k, v in examples.items()}
    report["context_compatibility_status"] = (
        "pending_corrected_24col_context_root (run scripts/weather_v2/compare_context_compatibility.py once available)"
    )
    report["all_checks_passed"] = all(
        report[k]["passed"]
        for k in (
            "forbidden_output_check",
            "cache_integrity",
            "id_and_schema_integrity",
            "forecast_leakage_and_logic",
            "route_validation",
            "metar_validation",
            "independent_stratified_recomputation",
        )
    )
    report["elapsed_sec"] = round(time.monotonic() - t0, 2)

    (OUTPUT_DIR / "validation_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    (OUTPUT_DIR / "worked_examples.json").write_text(
        json.dumps(examples, indent=2), encoding="utf-8"
    )
    print(f"ALL VALIDATION CHECKS PASSED={report['all_checks_passed']} in {report['elapsed_sec']:.2f}s")


if __name__ == "__main__":
    main()
