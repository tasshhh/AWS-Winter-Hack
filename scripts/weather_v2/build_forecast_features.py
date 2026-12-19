"""Phase 3: Build point-in-time archived forecast features (Groups A, B, C, D, E) and audit tables.

Vectorized via DuckDB over the reusable `grid_prev_runs_hourly.parquet` store and
`station_crosswalk_v22.csv`. Mirrors permitted train and validation context filenames.

Point-in-time forecast vintage rule:
- t_pred_utc = prediction_timestamp_ist converted to UTC
- baseline_eta_utc = GREATEST(t_pred_utc, destination_scheduled_arrival_utc + current_delay_min)
- For each required valid hour t_valid = date_trunc('hour', ts_utc):
    h_ns = epoch_ns(t_valid) - epoch_ns(t_pred_utc)
    if h_ns <= 18 hours -> k = 1 (_previous_day1)
    elif h_ns <= 42 hours -> k = 2 (_previous_day2)
    else -> k = NULL (leave features missing)
- Guarantees nominal_forecast_time = t_valid - 24*k hours <= t_pred_utc - 6 hours
  with exact integer-nanosecond boundary precision (no floating-point edge drift).
"""
from __future__ import annotations

import json
import time

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from config import (
    AUDIT_DIR,
    FORECAST_MODEL,
    OUTPUT_DIR,
    PERMITTED_SPLITS,
    POTENTIAL_FOG_MAX_DPD_C,
    POTENTIAL_FOG_MAX_WIND_KMH,
    POTENTIAL_FOG_MIN_RH_PCT,
    get_permitted_context_files,
)


def _init_duckdb() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    crosswalk_csv = str(OUTPUT_DIR / "station_crosswalk_v22.csv").replace("'", "''")
    grid_parquet = str(OUTPUT_DIR / "grid_prev_runs_hourly.parquet").replace("'", "''")

    con.execute(
        f"""
        CREATE TEMP TABLE st_map AS
        SELECT
            CAST(station_code AS VARCHAR) AS station_code,
            NULLIF(TRIM(CAST(cell_id AS VARCHAR)), '') AS cell_id,
            CAST(grid_ok AS BOOLEAN) AS grid_ok
        FROM read_csv_auto('{crosswalk_csv}', header=true, all_varchar=true)
        """
    )
    # Build normalized (cell_id, valid_time_utc, k) lookup table from grid_prev_runs_hourly.parquet
    con.execute(
        f"""
        CREATE TEMP TABLE grid_k AS
        SELECT
            cell_id,
            valid_time_utc,
            CAST(1 AS TINYINT) AS k,
            CAST(temperature_2m_previous_day1 AS FLOAT) AS temp_2m_c,
            CAST(dew_point_2m_previous_day1 AS FLOAT) AS dew_point_2m_c,
            CAST(temperature_2m_previous_day1 - dew_point_2m_previous_day1 AS FLOAT) AS dpd_c,
            CAST(relative_humidity_2m_previous_day1 AS FLOAT) AS rh_2m_pct,
            CAST(wind_speed_10m_previous_day1 AS FLOAT) AS wind_10m_kmh,
            CAST(precipitation_previous_day1 AS FLOAT) AS precip_mm,
            CAST(cloud_cover_previous_day1 AS FLOAT) AS cloud_cover_pct,
            CAST(ROUND(weather_code_previous_day1) AS SMALLINT) AS weather_code,
            CASE
                WHEN weather_code_previous_day1 IS NULL THEN CAST(NULL AS TINYINT)
                WHEN CAST(ROUND(weather_code_previous_day1) AS SMALLINT) IN (45, 48) THEN CAST(1 AS TINYINT)
                ELSE CAST(0 AS TINYINT)
            END AS fog_wmo_flag,
            CASE
                WHEN temperature_2m_previous_day1 IS NULL
                  OR dew_point_2m_previous_day1 IS NULL
                  OR relative_humidity_2m_previous_day1 IS NULL
                  OR wind_speed_10m_previous_day1 IS NULL
                THEN CAST(NULL AS TINYINT)
                WHEN (temperature_2m_previous_day1 - dew_point_2m_previous_day1) < {POTENTIAL_FOG_MAX_DPD_C}
                 AND relative_humidity_2m_previous_day1 > {POTENTIAL_FOG_MIN_RH_PCT}
                 AND wind_speed_10m_previous_day1 < {POTENTIAL_FOG_MAX_WIND_KMH}
                THEN CAST(1 AS TINYINT)
                ELSE CAST(0 AS TINYINT)
            END AS potential_fog_flag
        FROM read_parquet('{grid_parquet}')
        UNION ALL
        SELECT
            cell_id,
            valid_time_utc,
            CAST(2 AS TINYINT) AS k,
            CAST(temperature_2m_previous_day2 AS FLOAT) AS temp_2m_c,
            CAST(dew_point_2m_previous_day2 AS FLOAT) AS dew_point_2m_c,
            CAST(temperature_2m_previous_day2 - dew_point_2m_previous_day2 AS FLOAT) AS dpd_c,
            CAST(relative_humidity_2m_previous_day2 AS FLOAT) AS rh_2m_pct,
            CAST(wind_speed_10m_previous_day2 AS FLOAT) AS wind_10m_kmh,
            CAST(precipitation_previous_day2 AS FLOAT) AS precip_mm,
            CAST(cloud_cover_previous_day2 AS FLOAT) AS cloud_cover_pct,
            CAST(ROUND(weather_code_previous_day2) AS SMALLINT) AS weather_code,
            CASE
                WHEN weather_code_previous_day2 IS NULL THEN CAST(NULL AS TINYINT)
                WHEN CAST(ROUND(weather_code_previous_day2) AS SMALLINT) IN (45, 48) THEN CAST(1 AS TINYINT)
                ELSE CAST(0 AS TINYINT)
            END AS fog_wmo_flag,
            CASE
                WHEN temperature_2m_previous_day2 IS NULL
                  OR dew_point_2m_previous_day2 IS NULL
                  OR relative_humidity_2m_previous_day2 IS NULL
                  OR wind_speed_10m_previous_day2 IS NULL
                THEN CAST(NULL AS TINYINT)
                WHEN (temperature_2m_previous_day2 - dew_point_2m_previous_day2) < {POTENTIAL_FOG_MAX_DPD_C}
                 AND relative_humidity_2m_previous_day2 > {POTENTIAL_FOG_MIN_RH_PCT}
                 AND wind_speed_10m_previous_day2 < {POTENTIAL_FOG_MAX_WIND_KMH}
                THEN CAST(1 AS TINYINT)
                ELSE CAST(0 AS TINYINT)
            END AS potential_fog_flag
        FROM read_parquet('{grid_parquet}')
        """
    )
    return con


def process_partition(
    con: duckdb.DuckDBPyConnection,
    src_path: str,
    feat_out_path: str,
    aud_out_path: str,
) -> dict:
    src_q = src_path.replace("'", "''")
    feat_q = feat_out_path.replace("'", "''")
    aud_q = aud_out_path.replace("'", "''")

    # Compute exact keys & point-in-time vintage selection per partition
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE part_joined AS
        WITH ctx AS (
            SELECT
                CAST(sample_id AS BIGINT) AS sample_id,
                CAST(current_station_code AS VARCHAR) AS curr_st,
                CAST(destination_station_code AS VARCHAR) AS dest_st,
                prediction_timestamp_ist AS t_pred_utc,
                GREATEST(
                    prediction_timestamp_ist,
                    destination_scheduled_arrival_ist
                        + CAST(ROUND(current_delay_min * 60.0) AS BIGINT) * INTERVAL 1 SECOND
                ) AS baseline_eta_utc
            FROM read_parquet('{src_q}')
        ),
        keys AS (
            SELECT
                c.sample_id,
                c.t_pred_utc,
                c.baseline_eta_utc,
                sm_c.cell_id AS curr_cell_id,
                sm_d.cell_id AS dest_cell_id,
                date_trunc('hour', c.t_pred_utc) AS curr_valid_time_utc,
                date_trunc('hour', c.t_pred_utc) - INTERVAL 3 HOUR AS curr_lag3h_valid_time_utc,
                date_trunc('hour', c.t_pred_utc) AS dest_now_valid_time_utc,
                date_trunc('hour', c.baseline_eta_utc) AS dest_eta_valid_time_utc,
                CAST(1 AS TINYINT) AS curr_k,
                CAST(1 AS TINYINT) AS curr_lag3h_k,
                CAST(1 AS TINYINT) AS dest_now_k,
                -- Exact microsecond boundary check for k = max(1, ceil((h + 6)/24))
                CASE
                    WHEN epoch_us(date_trunc('hour', c.baseline_eta_utc)) - epoch_us(c.t_pred_utc) <= 18 * 3600 * 1000000::BIGINT
                    THEN CAST(1 AS TINYINT)
                    WHEN epoch_us(date_trunc('hour', c.baseline_eta_utc)) - epoch_us(c.t_pred_utc) <= 42 * 3600 * 1000000::BIGINT
                    THEN CAST(2 AS TINYINT)
                    ELSE CAST(NULL AS TINYINT)
                END AS dest_eta_k
            FROM ctx c
            LEFT JOIN st_map sm_c ON c.curr_st = sm_c.station_code
            LEFT JOIN st_map sm_d ON c.dest_st = sm_d.station_code
        )
        SELECT
            k.sample_id,
            -- Group A: Current station at prediction time
            gc.temp_2m_c AS curr_temp_2m_c,
            gc.dew_point_2m_c AS curr_dew_point_2m_c,
            gc.dpd_c AS curr_dewpoint_depression_c,
            gc.rh_2m_pct AS curr_relative_humidity_2m_pct,
            gc.wind_10m_kmh AS curr_wind_speed_10m_kmh,
            gc.precip_mm AS curr_precipitation_mm,
            gc.cloud_cover_pct AS curr_cloud_cover_pct,
            gc.weather_code AS curr_weather_code,
            gc.fog_wmo_flag AS curr_fog_wmo_flag,

            -- Group B: Current station 3-hour forecast trends (t minus t-3h, both previous_day1)
            CAST(gc.temp_2m_c - gcl.temp_2m_c AS FLOAT) AS curr_temp_trend_3h_c,
            CAST(gc.rh_2m_pct - gcl.rh_2m_pct AS FLOAT) AS curr_rh_trend_3h_pct,
            CAST(gc.dpd_c - gcl.dpd_c AS FLOAT) AS curr_dpd_trend_3h_c,

            -- Group C: Destination station at prediction time
            gdn.temp_2m_c AS dest_now_temp_2m_c,
            gdn.dew_point_2m_c AS dest_now_dew_point_2m_c,
            gdn.dpd_c AS dest_now_dewpoint_depression_c,
            gdn.rh_2m_pct AS dest_now_relative_humidity_2m_pct,
            gdn.wind_10m_kmh AS dest_now_wind_speed_10m_kmh,
            gdn.precip_mm AS dest_now_precipitation_mm,
            gdn.cloud_cover_pct AS dest_now_cloud_cover_pct,
            gdn.weather_code AS dest_now_weather_code,
            gdn.fog_wmo_flag AS dest_now_fog_wmo_flag,

            -- Group D: Destination station at baseline ETA (vintage k selected independently)
            gde.temp_2m_c AS dest_eta_temp_2m_c,
            gde.dew_point_2m_c AS dest_eta_dew_point_2m_c,
            gde.dpd_c AS dest_eta_dewpoint_depression_c,
            gde.rh_2m_pct AS dest_eta_relative_humidity_2m_pct,
            gde.wind_10m_kmh AS dest_eta_wind_speed_10m_kmh,
            gde.precip_mm AS dest_eta_precipitation_mm,
            gde.cloud_cover_pct AS dest_eta_cloud_cover_pct,
            gde.weather_code AS dest_eta_weather_code,
            gde.fog_wmo_flag AS dest_eta_fog_wmo_flag,

            -- Group E: Derived atmospheric & provisional potential-fog indicators
            gc.potential_fog_flag AS curr_potential_fog_flag,
            gdn.potential_fog_flag AS dest_now_potential_fog_flag,
            gde.potential_fog_flag AS dest_eta_potential_fog_flag,
            CASE
                WHEN gc.dpd_c IS NOT NULL AND gdn.dpd_c IS NOT NULL AND gde.dpd_c IS NOT NULL
                THEN CAST(LEAST(gc.dpd_c, gdn.dpd_c, gde.dpd_c) AS FLOAT)
                ELSE CAST(NULL AS FLOAT)
            END AS endpoints_min_dewpoint_depression_c,
            CASE
                WHEN gc.rh_2m_pct IS NOT NULL AND gdn.rh_2m_pct IS NOT NULL AND gde.rh_2m_pct IS NOT NULL
                THEN CAST(GREATEST(gc.rh_2m_pct, gdn.rh_2m_pct, gde.rh_2m_pct) AS FLOAT)
                ELSE CAST(NULL AS FLOAT)
            END AS endpoints_max_relative_humidity_pct,
            CASE
                WHEN gc.wind_10m_kmh IS NOT NULL AND gdn.wind_10m_kmh IS NOT NULL AND gde.wind_10m_kmh IS NOT NULL
                THEN CAST(LEAST(gc.wind_10m_kmh, gdn.wind_10m_kmh, gde.wind_10m_kmh) AS FLOAT)
                ELSE CAST(NULL AS FLOAT)
            END AS endpoints_min_wind_speed_kmh,
            CASE
                WHEN gc.potential_fog_flag = 1 OR gdn.potential_fog_flag = 1 OR gde.potential_fog_flag = 1
                THEN CAST(1 AS TINYINT)
                WHEN gc.potential_fog_flag = 0 AND gdn.potential_fog_flag = 0 AND gde.potential_fog_flag = 0
                THEN CAST(0 AS TINYINT)
                ELSE CAST(NULL AS TINYINT)
            END AS endpoints_any_potential_fog_flag,
            CASE
                WHEN gc.fog_wmo_flag = 1 OR gdn.fog_wmo_flag = 1 OR gde.fog_wmo_flag = 1
                THEN CAST(1 AS TINYINT)
                WHEN gc.fog_wmo_flag = 0 AND gdn.fog_wmo_flag = 0 AND gde.fog_wmo_flag = 0
                THEN CAST(0 AS TINYINT)
                ELSE CAST(NULL AS TINYINT)
            END AS endpoints_any_wmo_fog_flag,

            -- Audit columns (written to separate audit parquet)
            k.t_pred_utc,
            k.baseline_eta_utc,
            k.curr_cell_id,
            k.dest_cell_id,
            k.curr_valid_time_utc,
            CASE WHEN gc.cell_id IS NOT NULL THEN k.curr_k ELSE NULL END AS curr_vintage_k,
            CASE WHEN gc.cell_id IS NOT NULL THEN k.curr_valid_time_utc - (k.curr_k * 24) * INTERVAL 1 HOUR ELSE NULL END AS curr_nominal_forecast_time_utc,
            CASE WHEN gc.cell_id IS NOT NULL THEN CAST((epoch_us(k.t_pred_utc) - epoch_us(k.curr_valid_time_utc - (k.curr_k * 24) * INTERVAL 1 HOUR)) / 3600000000.0 AS FLOAT) ELSE NULL END AS curr_safety_margin_h,
            k.curr_lag3h_valid_time_utc,
            CASE WHEN gcl.cell_id IS NOT NULL THEN k.curr_lag3h_k ELSE NULL END AS curr_lag3h_vintage_k,
            CASE WHEN gcl.cell_id IS NOT NULL THEN k.curr_lag3h_valid_time_utc - (k.curr_lag3h_k * 24) * INTERVAL 1 HOUR ELSE NULL END AS curr_lag3h_nominal_forecast_time_utc,
            k.dest_now_valid_time_utc,
            CASE WHEN gdn.cell_id IS NOT NULL THEN k.dest_now_k ELSE NULL END AS dest_now_vintage_k,
            CASE WHEN gdn.cell_id IS NOT NULL THEN k.dest_now_valid_time_utc - (k.dest_now_k * 24) * INTERVAL 1 HOUR ELSE NULL END AS dest_now_nominal_forecast_time_utc,
            CASE WHEN gdn.cell_id IS NOT NULL THEN CAST((epoch_us(k.t_pred_utc) - epoch_us(k.dest_now_valid_time_utc - (k.dest_now_k * 24) * INTERVAL 1 HOUR)) / 3600000000.0 AS FLOAT) ELSE NULL END AS dest_now_safety_margin_h,
            k.dest_eta_valid_time_utc,
            CAST((epoch_us(k.dest_eta_valid_time_utc) - epoch_us(k.t_pred_utc)) / 3600000000.0 AS FLOAT) AS dest_eta_horizon_h,
            CASE WHEN gde.cell_id IS NOT NULL THEN k.dest_eta_k ELSE NULL END AS dest_eta_vintage_k,
            CASE WHEN gde.cell_id IS NOT NULL THEN k.dest_eta_valid_time_utc - (k.dest_eta_k * 24) * INTERVAL 1 HOUR ELSE NULL END AS dest_eta_nominal_forecast_time_utc,
            CASE WHEN gde.cell_id IS NOT NULL THEN CAST((epoch_us(k.t_pred_utc) - epoch_us(k.dest_eta_valid_time_utc - (k.dest_eta_k * 24) * INTERVAL 1 HOUR)) / 3600000000.0 AS FLOAT) ELSE NULL END AS dest_eta_safety_margin_h,
            CAST('{FORECAST_MODEL}' AS VARCHAR) AS forecast_model
        FROM keys k
        LEFT JOIN grid_k gc
            ON k.curr_cell_id = gc.cell_id
           AND k.curr_valid_time_utc = gc.valid_time_utc
           AND k.curr_k = gc.k
        LEFT JOIN grid_k gcl
            ON k.curr_cell_id = gcl.cell_id
           AND k.curr_lag3h_valid_time_utc = gcl.valid_time_utc
           AND k.curr_lag3h_k = gcl.k
        LEFT JOIN grid_k gdn
            ON k.dest_cell_id = gdn.cell_id
           AND k.dest_now_valid_time_utc = gdn.valid_time_utc
           AND k.dest_now_k = gdn.k
        LEFT JOIN grid_k gde
            ON k.dest_cell_id = gde.cell_id
           AND k.dest_eta_valid_time_utc = gde.valid_time_utc
           AND k.dest_eta_k = gde.k
        """
    )

    # Write strict predictor-only sidecar parquet with uniform nullable schema across all partitions
    feat_tbl = con.execute(
        """
        SELECT
            sample_id,
            curr_temp_2m_c,
            curr_dew_point_2m_c,
            curr_dewpoint_depression_c,
            curr_relative_humidity_2m_pct,
            curr_wind_speed_10m_kmh,
            curr_precipitation_mm,
            curr_cloud_cover_pct,
            curr_weather_code,
            curr_fog_wmo_flag,
            curr_temp_trend_3h_c,
            curr_rh_trend_3h_pct,
            curr_dpd_trend_3h_c,
            dest_now_temp_2m_c,
            dest_now_dew_point_2m_c,
            dest_now_dewpoint_depression_c,
            dest_now_relative_humidity_2m_pct,
            dest_now_wind_speed_10m_kmh,
            dest_now_precipitation_mm,
            dest_now_cloud_cover_pct,
            dest_now_weather_code,
            dest_now_fog_wmo_flag,
            dest_eta_temp_2m_c,
            dest_eta_dew_point_2m_c,
            dest_eta_dewpoint_depression_c,
            dest_eta_relative_humidity_2m_pct,
            dest_eta_wind_speed_10m_kmh,
            dest_eta_precipitation_mm,
            dest_eta_cloud_cover_pct,
            dest_eta_weather_code,
            dest_eta_fog_wmo_flag,
            curr_potential_fog_flag,
            dest_now_potential_fog_flag,
            dest_eta_potential_fog_flag,
            endpoints_min_dewpoint_depression_c,
            endpoints_max_relative_humidity_pct,
            endpoints_min_wind_speed_kmh,
            endpoints_any_potential_fog_flag,
            endpoints_any_wmo_fog_flag
        FROM part_joined
        """
    ).to_arrow_table()
    uniform_feat_schema = pa.schema(
        [pa.field(f.name, f.type, nullable=(f.name != "sample_id")) for f in feat_tbl.schema]
    )
    pq.write_table(
        feat_tbl.cast(uniform_feat_schema),
        feat_out_path,
        compression="zstd",
        compression_level=5,
    )

    # Write separate audit & provenance sidecar parquet with uniform nullable schema
    aud_tbl = con.execute(
        """
        SELECT
            sample_id,
            t_pred_utc,
            baseline_eta_utc,
            curr_cell_id,
            dest_cell_id,
            curr_valid_time_utc,
            curr_vintage_k,
            curr_nominal_forecast_time_utc,
            curr_safety_margin_h,
            curr_lag3h_valid_time_utc,
            curr_lag3h_vintage_k,
            curr_lag3h_nominal_forecast_time_utc,
            dest_now_valid_time_utc,
            dest_now_vintage_k,
            dest_now_nominal_forecast_time_utc,
            dest_now_safety_margin_h,
            dest_eta_valid_time_utc,
            dest_eta_horizon_h,
            dest_eta_vintage_k,
            dest_eta_nominal_forecast_time_utc,
            dest_eta_safety_margin_h,
            forecast_model
        FROM part_joined
        """
    ).to_arrow_table()
    uniform_aud_schema = pa.schema(
        [pa.field(f.name, f.type, nullable=(f.name != "sample_id")) for f in aud_tbl.schema]
    )
    pq.write_table(
        aud_tbl.cast(uniform_aud_schema),
        aud_out_path,
        compression="zstd",
        compression_level=5,
    )

    row = con.execute(
        """
        SELECT
            COUNT(*) AS n_rows,
            COUNT(curr_temp_2m_c) AS n_curr_ok,
            COUNT(curr_temp_trend_3h_c) AS n_trend_ok,
            COUNT(dest_now_temp_2m_c) AS n_dest_now_ok,
            COUNT(dest_eta_temp_2m_c) AS n_dest_eta_ok,
            SUM(CASE WHEN dest_eta_vintage_k = 1 THEN 1 ELSE 0 END) AS n_eta_k1,
            SUM(CASE WHEN dest_eta_vintage_k = 2 THEN 1 ELSE 0 END) AS n_eta_k2,
            SUM(CASE WHEN dest_eta_vintage_k IS NULL THEN 1 ELSE 0 END) AS n_eta_knull,
            MIN(curr_safety_margin_h) AS min_curr_margin_h,
            MIN(dest_now_safety_margin_h) AS min_dest_now_margin_h,
            MIN(dest_eta_safety_margin_h) AS min_dest_eta_margin_h,
            MAX(dest_eta_horizon_h) AS max_eta_horizon_h
        FROM part_joined
        """
    ).fetchone()
    return {
        "n_rows": int(row[0]),
        "n_curr_ok": int(row[1]),
        "n_trend_ok": int(row[2]),
        "n_dest_now_ok": int(row[3]),
        "n_dest_eta_ok": int(row[4]),
        "n_eta_k1": int(row[5] or 0),
        "n_eta_k2": int(row[6] or 0),
        "n_eta_knull": int(row[7] or 0),
        "min_curr_margin_h": float(row[8]) if row[8] is not None else None,
        "min_dest_now_margin_h": float(row[9]) if row[9] is not None else None,
        "min_dest_eta_margin_h": float(row[10]) if row[10] is not None else None,
        "max_eta_horizon_h": float(row[11]) if row[11] is not None else None,
    }


def main() -> None:
    t0 = time.monotonic()
    con = _init_duckdb()
    summary: dict[str, dict] = {}

    for split in PERMITTED_SPLITS:
        ctx_files = get_permitted_context_files(split)
        feat_dir = OUTPUT_DIR / "forecast_features" / split
        aud_dir = AUDIT_DIR / "forecast_audit" / split
        feat_dir.mkdir(parents=True, exist_ok=True)
        aud_dir.mkdir(parents=True, exist_ok=True)

        agg = {
            "n_files": len(ctx_files),
            "n_rows": 0,
            "n_curr_ok": 0,
            "n_trend_ok": 0,
            "n_dest_now_ok": 0,
            "n_dest_eta_ok": 0,
            "n_eta_k1": 0,
            "n_eta_k2": 0,
            "n_eta_knull": 0,
            "min_curr_margin_h": 1e9,
            "min_dest_now_margin_h": 1e9,
            "min_dest_eta_margin_h": 1e9,
            "max_eta_horizon_h": -1e9,
        }
        for fpath in ctx_files:
            st = process_partition(
                con,
                str(fpath),
                str(feat_dir / fpath.name),
                str(aud_dir / fpath.name),
            )
            for k in ("n_rows", "n_curr_ok", "n_trend_ok", "n_dest_now_ok", "n_dest_eta_ok", "n_eta_k1", "n_eta_k2", "n_eta_knull"):
                agg[k] += st[k]
            for k in ("min_curr_margin_h", "min_dest_now_margin_h", "min_dest_eta_margin_h"):
                if st[k] is not None:
                    agg[k] = min(agg[k], st[k])
            if st["max_eta_horizon_h"] is not None:
                agg["max_eta_horizon_h"] = max(agg["max_eta_horizon_h"], st["max_eta_horizon_h"])

        n = agg["n_rows"]
        agg["curr_coverage_pct"] = round(100.0 * agg["n_curr_ok"] / n, 4)
        agg["trend_coverage_pct"] = round(100.0 * agg["n_trend_ok"] / n, 4)
        agg["dest_now_coverage_pct"] = round(100.0 * agg["n_dest_now_ok"] / n, 4)
        agg["dest_eta_coverage_pct"] = round(100.0 * agg["n_dest_eta_ok"] / n, 4)
        summary[split] = agg
        print(
            f"Forecast features [{split:10s}]: rows={n:,} | curr={agg['curr_coverage_pct']:.3f}% "
            f"| dest_now={agg['dest_now_coverage_pct']:.3f}% | dest_eta={agg['dest_eta_coverage_pct']:.3f}% "
            f"| k1={agg['n_eta_k1']:,}, k2={agg['n_eta_k2']:,} | min_eta_margin={agg['min_dest_eta_margin_h']:.4f}h",
            flush=True,
        )

    elapsed = round(time.monotonic() - t0, 2)
    out = {"elapsed_sec": elapsed, "forecast_model": FORECAST_MODEL, "splits": summary}
    (OUTPUT_DIR / "forecast_build_summary.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    print(f"Finished forecast features in {elapsed:.2f}s", flush=True)


if __name__ == "__main__":
    main()
