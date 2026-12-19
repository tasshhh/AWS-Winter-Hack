"""Read-only forecast safety-margin sensitivity diagnostic across {3h, 6h, 9h, 12h}.

Strictly reads:
- Permitted train & validation railway context (NEVER test, boundary_quarantine, or targets)
- Existing cached Weather V2 grid_prev_runs_hourly.parquet, station_crosswalk_v22.csv,
  and ptt_routes_nov2025.parquet.

Does NOT modify any existing Weather V2 sidecars. Writes strictly to:
- safety_margin_sensitivity.csv
- safety_margin_sensitivity_summary.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import duckdb
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "weather_v2"))

from config import (  # noqa: E402
    OUTPUT_DIR,
    PERMITTED_SPLITS,
    POTENTIAL_FOG_MAX_DPD_C,
    POTENTIAL_FOG_MAX_WIND_KMH,
    POTENTIAL_FOG_MIN_RH_PCT,
    PTT_MAX_DURATION_DIFF_MIN,
    get_permitted_context_files,
)
from build_route_features import build_static_ptt_candidate_tables  # noqa: E402

INV_ROOT = Path(__file__).resolve().parents[1]
MARGINS_H = (3, 6, 9, 12)


def main() -> None:
    t0 = time.monotonic()
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")

    cw_csv = str(OUTPUT_DIR / "station_crosswalk_v22.csv").replace("'", "''")
    grid_pq = str(OUTPUT_DIR / "grid_prev_runs_hourly.parquet").replace("'", "''")

    con.execute(
        f"""
        CREATE TEMP TABLE st_map AS
        SELECT
            CAST(station_code AS VARCHAR) AS station_code,
            NULLIF(TRIM(CAST(cell_id AS VARCHAR)), '') AS cell_id
        FROM read_csv_auto('{cw_csv}', header=true, all_varchar=true)
        """
    )

    con.execute(
        f"""
        CREATE TEMP TABLE grid_k AS
        SELECT
            cell_id, valid_time_utc, CAST(1 AS TINYINT) AS k,
            CAST(temperature_2m_previous_day1 AS DOUBLE) AS temp_c,
            CAST(dew_point_2m_previous_day1 AS DOUBLE) AS dew_c,
            CAST(temperature_2m_previous_day1 - dew_point_2m_previous_day1 AS DOUBLE) AS dpd_c,
            CAST(relative_humidity_2m_previous_day1 AS DOUBLE) AS rh_pct,
            CAST(wind_speed_10m_previous_day1 AS DOUBLE) AS wind_kmh,
            CAST(precipitation_previous_day1 AS DOUBLE) AS precip_mm,
            CAST(cloud_cover_previous_day1 AS DOUBLE) AS cloud_pct,
            CASE WHEN CAST(ROUND(weather_code_previous_day1) AS SMALLINT) IN (45, 48) THEN 1 ELSE 0 END AS wmo_fg,
            CASE WHEN (temperature_2m_previous_day1 - dew_point_2m_previous_day1) < {POTENTIAL_FOG_MAX_DPD_C}
                  AND relative_humidity_2m_previous_day1 > {POTENTIAL_FOG_MIN_RH_PCT}
                  AND wind_speed_10m_previous_day1 < {POTENTIAL_FOG_MAX_WIND_KMH}
                 THEN 1 ELSE 0 END AS pfog
        FROM read_parquet('{grid_pq}')
        UNION ALL
        SELECT
            cell_id, valid_time_utc, CAST(2 AS TINYINT) AS k,
            CAST(temperature_2m_previous_day2 AS DOUBLE) AS temp_c,
            CAST(dew_point_2m_previous_day2 AS DOUBLE) AS dew_c,
            CAST(temperature_2m_previous_day2 - dew_point_2m_previous_day2 AS DOUBLE) AS dpd_c,
            CAST(relative_humidity_2m_previous_day2 AS DOUBLE) AS rh_pct,
            CAST(wind_speed_10m_previous_day2 AS DOUBLE) AS wind_kmh,
            CAST(precipitation_previous_day2 AS DOUBLE) AS precip_mm,
            CAST(cloud_cover_previous_day2 AS DOUBLE) AS cloud_pct,
            CASE WHEN CAST(ROUND(weather_code_previous_day2) AS SMALLINT) IN (45, 48) THEN 1 ELSE 0 END AS wmo_fg,
            CASE WHEN (temperature_2m_previous_day2 - dew_point_2m_previous_day2) < {POTENTIAL_FOG_MAX_DPD_C}
                  AND relative_humidity_2m_previous_day2 > {POTENTIAL_FOG_MIN_RH_PCT}
                  AND wind_speed_10m_previous_day2 < {POTENTIAL_FOG_MAX_WIND_KMH}
                 THEN 1 ELSE 0 END AS pfog
        FROM read_parquet('{grid_pq}')
        """
    )

    crosswalk_df = pd.read_csv(OUTPUT_DIR / "station_crosswalk_v22.csv", dtype=str, keep_default_na=False)
    ptt_df = pd.read_parquet(OUTPUT_DIR / "ptt_routes_nov2025.parquet")

    rows: list[dict] = []

    for split in PERMITTED_SPLITS:
        ctx_paths = [str(f) for f in get_permitted_context_files(split)]

        triplets = con.execute(
            """
            SELECT DISTINCT
                CAST(train_no AS VARCHAR) AS train_no,
                CAST(current_station_code AS VARCHAR) AS curr_code,
                CAST(destination_station_code AS VARCHAR) AS dest_code
            FROM read_parquet($1)
            """,
            [ctx_paths],
        ).df()
        meta_df, _ = build_static_ptt_candidate_tables(ptt_df, crosswalk_df, triplets)
        con.register("_s_meta", meta_df)
        con.execute("CREATE OR REPLACE TEMP TABLE s_cand_meta AS SELECT * FROM _s_meta")
        con.unregister("_s_meta")

        con.execute(
            """
            CREATE OR REPLACE TEMP TABLE split_dest_eta AS
            SELECT
                CAST(c.sample_id AS BIGINT) AS sample_id,
                c.prediction_timestamp_ist AS t_pred_utc,
                date_trunc('hour', GREATEST(
                    c.prediction_timestamp_ist,
                    c.destination_scheduled_arrival_ist
                        + CAST(ROUND(c.current_delay_min * 60.0) AS BIGINT) * INTERVAL 1 SECOND
                )) AS valid_utc,
                sm.cell_id,
                epoch_us(date_trunc('hour', GREATEST(
                    c.prediction_timestamp_ist,
                    c.destination_scheduled_arrival_ist
                        + CAST(ROUND(c.current_delay_min * 60.0) AS BIGINT) * INTERVAL 1 SECOND
                ))) - epoch_us(c.prediction_timestamp_ist) AS h_us
            FROM read_parquet($1) c
            LEFT JOIN st_map sm ON CAST(c.destination_station_code AS VARCHAR) = sm.station_code
            """,
            [ctx_paths],
        )

        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE split_route_mid AS
            WITH ranked AS (
                SELECT
                    CAST(c.sample_id AS BIGINT) AS sample_id,
                    c.prediction_timestamp_ist AS t_pred_utc,
                    c.current_scheduled_arrival_ist AS curr_sch_utc,
                    CAST(c.current_delay_min AS DOUBLE) AS current_delay_min,
                    CAST(c.scheduled_segment_duration_min AS DOUBLE) AS seg_dur_min,
                    m.route_match_status AS base_status,
                    m.ptt_seg_dur_min,
                    m.mid_cell_id,
                    m.mid_frac,
                    ROW_NUMBER() OVER (
                        PARTITION BY c.sample_id
                        ORDER BY
                            CASE WHEN m.ptt_seg_dur_min IS NOT NULL AND m.ptt_seg_dur_min > 0 THEN 0 ELSE 1 END,
                            COALESCE(ABS(m.ptt_seg_dur_min - c.scheduled_segment_duration_min), 1e18),
                            COALESCE(m.ci, 2147483647),
                            COALESCE(m.di, 2147483647)
                    ) AS rn
                FROM read_parquet($1) c
                LEFT JOIN s_cand_meta m
                    ON CAST(c.train_no AS VARCHAR) = m.train_no
                   AND CAST(c.current_station_code AS VARCHAR) = m.curr_code
                   AND CAST(c.destination_station_code AS VARCHAR) = m.dest_code
            ),
            resolved AS (
                SELECT
                    sample_id,
                    t_pred_utc,
                    CASE
                        WHEN base_status = 'matched_with_intermediates'
                         AND ABS(ptt_seg_dur_min - seg_dur_min) <= {PTT_MAX_DURATION_DIFF_MIN}
                         AND mid_cell_id IS NOT NULL
                        THEN mid_cell_id ELSE NULL
                    END AS cell_id,
                    CASE
                        WHEN base_status = 'matched_with_intermediates'
                         AND ABS(ptt_seg_dur_min - seg_dur_min) <= {PTT_MAX_DURATION_DIFF_MIN}
                         AND mid_cell_id IS NOT NULL
                        THEN date_trunc('hour', GREATEST(
                            t_pred_utc,
                            curr_sch_utc + CAST(ROUND((mid_frac * seg_dur_min + current_delay_min) * 60.0) AS BIGINT) * INTERVAL 1 SECOND
                        )) ELSE NULL
                    END AS valid_utc
                FROM ranked
                WHERE rn = 1
            )
            SELECT
                sample_id,
                t_pred_utc,
                valid_utc,
                cell_id,
                CASE WHEN valid_utc IS NOT NULL THEN epoch_us(valid_utc) - epoch_us(t_pred_utc) ELSE NULL END AS h_us
            FROM resolved
            """,
            [ctx_paths],
        )

        for scope, tbl in [("dest_eta", "split_dest_eta"), ("route_mid", "split_route_mid")]:
            for m_h in MARGINS_H:
                lim1_us = (24 - m_h) * 3600 * 1_000_000
                lim2_us = (48 - m_h) * 3600 * 1_000_000
                base1_us = (24 - 6) * 3600 * 1_000_000
                base2_us = (48 - 6) * 3600 * 1_000_000

                q = con.execute(
                    f"""
                    WITH calc AS (
                        SELECT
                            sample_id,
                            cell_id,
                            valid_utc,
                            CASE
                                WHEN cell_id IS NULL THEN NULL
                                WHEN h_us <= {lim1_us}::BIGINT THEN CAST(1 AS TINYINT)
                                WHEN h_us <= {lim2_us}::BIGINT THEN CAST(2 AS TINYINT)
                                ELSE CAST(3 AS TINYINT)
                            END AS k_new,
                            CASE
                                WHEN cell_id IS NULL THEN NULL
                                WHEN h_us <= {base1_us}::BIGINT THEN CAST(1 AS TINYINT)
                                WHEN h_us <= {base2_us}::BIGINT THEN CAST(2 AS TINYINT)
                                ELSE CAST(3 AS TINYINT)
                            END AS k_base
                        FROM {tbl}
                    ),
                    joined AS (
                        SELECT
                            c.k_new,
                            c.k_base,
                            c.cell_id,
                            gn.temp_c AS n_temp, gb.temp_c AS b_temp,
                            gn.dew_c AS n_dew, gb.dew_c AS b_dew,
                            gn.dpd_c AS n_dpd, gb.dpd_c AS b_dpd,
                            gn.rh_pct AS n_rh, gb.rh_pct AS b_rh,
                            gn.wind_kmh AS n_wind, gb.wind_kmh AS b_wind,
                            gn.precip_mm AS n_precip, gb.precip_mm AS b_precip,
                            gn.cloud_pct AS n_cloud, gb.cloud_pct AS b_cloud,
                            gn.wmo_fg AS n_wmo_fg, gb.wmo_fg AS b_wmo_fg,
                            gn.pfog AS n_pfog, gb.pfog AS b_pfog
                        FROM calc c
                        LEFT JOIN grid_k gn ON c.cell_id = gn.cell_id AND c.valid_utc = gn.valid_time_utc AND c.k_new = gn.k
                        LEFT JOIN grid_k gb ON c.cell_id = gb.cell_id AND c.valid_utc = gb.valid_time_utc AND c.k_base = gb.k
                    )
                    SELECT
                        COUNT(*) AS n_total,
                        COUNT(cell_id) AS n_eligible_with_cell,
                        SUM(CASE WHEN k_new = 1 THEN 1 ELSE 0 END) AS n_day1,
                        SUM(CASE WHEN k_new = 2 THEN 1 ELSE 0 END) AS n_day2,
                        SUM(CASE WHEN k_new = 3 THEN 1 ELSE 0 END) AS n_unavailable_gt_day2,
                        SUM(CASE WHEN k_new IS NOT NULL AND k_new != k_base THEN 1 ELSE 0 END) AS n_vintage_changed_vs_6h,
                        SUM(CASE WHEN k_new IN (1, 2) AND n_temp IS NOT NULL THEN 1 ELSE 0 END) AS n_covered,
                        AVG(CASE WHEN k_new != k_base AND n_temp IS NOT NULL AND b_temp IS NOT NULL THEN ABS(n_temp - b_temp) END) AS changed_mae_temp_c,
                        AVG(CASE WHEN k_new != k_base AND n_dew IS NOT NULL AND b_dew IS NOT NULL THEN ABS(n_dew - b_dew) END) AS changed_mae_dew_c,
                        AVG(CASE WHEN k_new != k_base AND n_dpd IS NOT NULL AND b_dpd IS NOT NULL THEN ABS(n_dpd - b_dpd) END) AS changed_mae_dpd_c,
                        AVG(CASE WHEN k_new != k_base AND n_rh IS NOT NULL AND b_rh IS NOT NULL THEN ABS(n_rh - b_rh) END) AS changed_mae_rh_pct,
                        AVG(CASE WHEN k_new != k_base AND n_wind IS NOT NULL AND b_wind IS NOT NULL THEN ABS(n_wind - b_wind) END) AS changed_mae_wind_kmh,
                        AVG(CASE WHEN k_new != k_base AND n_cloud IS NOT NULL AND b_cloud IS NOT NULL THEN ABS(n_cloud - b_cloud) END) AS changed_mae_cloud_pct,
                        SUM(CASE WHEN k_new != k_base AND n_wmo_fg IS NOT NULL AND b_wmo_fg IS NOT NULL AND n_wmo_fg != b_wmo_fg THEN 1 ELSE 0 END) AS n_wmo_fog_flips,
                        SUM(CASE WHEN k_new != k_base AND n_pfog IS NOT NULL AND b_pfog IS NOT NULL AND n_pfog != b_pfog THEN 1 ELSE 0 END) AS n_pfog_flips
                    FROM joined
                    """
                ).df().iloc[0].to_dict()

                n_tot = int(q["n_total"])
                n_elig = int(q["n_eligible_with_cell"])
                n_d1 = int(q["n_day1"] or 0)
                n_d2 = int(q["n_day2"] or 0)
                n_unav = int(q["n_unavailable_gt_day2"] or 0)
                n_chg = int(q["n_vintage_changed_vs_6h"] or 0)
                n_cov = int(q["n_covered"] or 0)

                def _r(v):
                    return None if (v is None or pd.isna(v)) else round(float(v), 4)

                rows.append(
                    {
                        "split": split,
                        "scope": scope,
                        "safety_margin_h": m_h,
                        "day1_max_horizon_h": 24 - m_h,
                        "day2_max_horizon_h": 48 - m_h,
                        "n_total": n_tot,
                        "n_eligible_with_cell": n_elig,
                        "n_day1": n_d1,
                        "pct_day1_of_total": round(100.0 * n_d1 / n_tot, 4),
                        "n_day2": n_d2,
                        "pct_day2_of_total": round(100.0 * n_d2 / n_tot, 4),
                        "n_unavailable_gt_day2": n_unav,
                        "pct_unavailable_of_total": round(100.0 * n_unav / n_tot, 4),
                        "n_covered": n_cov,
                        "coverage_pct_of_total": round(100.0 * n_cov / n_tot, 4),
                        "n_vintage_changed_vs_6h": n_chg,
                        "pct_vintage_changed_vs_6h": round(100.0 * n_chg / n_tot, 4),
                        "changed_mae_temp_c": _r(q["changed_mae_temp_c"]),
                        "changed_mae_dew_c": _r(q["changed_mae_dew_c"]),
                        "changed_mae_dpd_c": _r(q["changed_mae_dpd_c"]),
                        "changed_mae_rh_pct": _r(q["changed_mae_rh_pct"]),
                        "changed_mae_wind_kmh": _r(q["changed_mae_wind_kmh"]),
                        "changed_mae_cloud_pct": _r(q["changed_mae_cloud_pct"]),
                        "n_wmo_fog_flips": int(q["n_wmo_fog_flips"] or 0),
                        "pct_wmo_fog_flips_of_changed": round(100.0 * int(q["n_wmo_fog_flips"] or 0) / n_chg, 4) if n_chg else 0.0,
                        "n_pfog_flips": int(q["n_pfog_flips"] or 0),
                        "pct_pfog_flips_of_changed": round(100.0 * int(q["n_pfog_flips"] or 0) / n_chg, 4) if n_chg else 0.0,
                    }
                )

    df = pd.DataFrame(rows)
    df.to_csv(INV_ROOT / "safety_margin_sensitivity.csv", index=False)
    elapsed = round(time.monotonic() - t0, 2)
    (INV_ROOT / "safety_margin_sensitivity_summary.json").write_text(
        json.dumps({"elapsed_sec": elapsed, "margins_evaluated_h": list(MARGINS_H), "rows": rows}, indent=2),
        encoding="utf-8",
    )
    print(f"Safety margin sensitivity completed in {elapsed:.2f}s:")
    print(
        df[
            [
                "split", "scope", "safety_margin_h", "n_day1", "n_day2",
                "n_unavailable_gt_day2", "n_vintage_changed_vs_6h",
                "pct_vintage_changed_vs_6h", "changed_mae_temp_c",
                "n_wmo_fog_flips", "n_pfog_flips",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
