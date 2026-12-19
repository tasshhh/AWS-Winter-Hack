"""Phase 4: Build weather along the remaining railway route (midpoint + multi-point aggregates).

Strictly uses the pre-winter November 2025 NTES Public Timetable snapshot
(`ptt_routes_nov2025.parquet` extracted from `indianrailways-gtfs.tar.gz`) —
never uses realised downstream stops, actual arrivals, or post-winter schedules.

Outputs:
- output/route_features/{train,validation}/<part>.parquet
  - Group R1 (single midpoint intermediate station): `route_mid_*`
  - Group R2 (multi-point remaining intermediate route aggregates): `route_*`
- output/audit/route_audit/{train,validation}/<part>.parquet

Methodology:
1. Build candidate ordered station pairs (ci < di) purely from the static Nov 2025 NTES PTT
   and V2.2 station crosswalk — NEVER combining training and validation statistics or computing
   cross-split medians.
2. For each individual sample, resolve its candidate timetable segment using ONLY that sample's
   own `scheduled_segment_duration_min`:
   - If exactly one valid ordered pair (ci < di) exists, use it directly.
   - If multiple ordered pairs exist (repeated stops on loop routes), pick the candidate with
     minimum `|ptt_seg_dur_min - scheduled_segment_duration_min|`, tie-broken deterministically
     by `(ci, di)`.
3. Guard against stale/re-routed timetables: reject route match if
   `|ptt_seg_dur - scheduled_segment_duration_min| > 60 min` or `ptt_seg_dur <= 0`.
4. For every intermediate stop i (ci < i < di) with valid scheduled time:
   - Compute fractional schedule position f_i = (sched_min[i] - sched_min[ci]) / ptt_seg_dur
     (clamped to [0, 1]), so scheduled_arrival_i = current_scheduled_arrival_ist + f_i * scheduled_segment_duration_min.
   - Compute expected_arrival_i = GREATEST(t_pred_utc, scheduled_arrival_i + current_delay_min).
   - Apply the identical point-in-time forecast vintage rule (6-hour minimum nominal safety margin).
5. Group R1 (midpoint): select the actual intermediate stop i* minimizing
   `|sched_min[i] - (sched_min[ci] + 0.5 * ptt_seg_dur)|` (tie-break: earlier stop).
   If i* has a resolved V1 grid cell, populate `route_mid_*`; else retain row with missing midpoint weather.
6. Group R2 (multi-point route): aggregate all ordered intermediate stops ci < i < di equally weighted
   by stop, tracking `route_weather_coverage = n_resolved / n_total_intermediate`,
   `route_max_humidity`, `route_min_dewpoint_depression`, `route_min_wind_speed`,
   `route_fog_fraction` (provisional potential-fog), `route_max_consecutive_fog_points`
   (broken by unresolved/missing stops), plus WMO 45/48 counterparts.
"""
from __future__ import annotations

import json
import time

import duckdb
import numpy as np
import pandas as pd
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
    PTT_MAX_DURATION_DIFF_MIN,
    get_permitted_context_files,
)


def select_candidate_segment_for_sample(
    candidates: list[dict],
    sample_seg_dur_min: float,
) -> dict | None:
    """Select the timetable segment for a single sample using only its own scheduled_segment_duration_min.

    - If there is exactly one candidate, return it directly.
    - If multiple candidates exist, select the candidate minimizing
      |ptt_seg_dur_min - sample_seg_dur_min|, with deterministic tie-breaking by (ci, di).
      Candidates with invalid/non-positive ptt_seg_dur_min are ranked after valid candidates.
    """
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]

    def _score(cand: dict) -> tuple[int, float, int, int]:
        dur = cand.get("ptt_seg_dur_min")
        if dur is None or (isinstance(dur, float) and np.isnan(dur)) or dur <= 0:
            return (1, float("inf"), int(cand["ci"]), int(cand["di"]))
        return (0, abs(float(dur) - float(sample_seg_dur_min)), int(cand["ci"]), int(cand["di"]))

    return min(candidates, key=_score)


def build_static_ptt_candidate_tables(
    ptt_df: pd.DataFrame,
    crosswalk_df: pd.DataFrame,
    triplets_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build purely static candidate timetable segment tables for a set of unique (train_no, curr, dest) triplets.

    Zero cross-split aggregation or combined train+validation statistics are used.
    Every ordered pair (ci < di) in the static Nov 2025 NTES PTT receives a unique `candidate_id`,
    so each individual sample selects its own best candidate using its own `scheduled_segment_duration_min`.

    Returns:
      cand_meta_df: 1 row per static candidate (or 1 unmatched row per unmatched triplet).
      cand_stops_df: 1 row per (candidate_id, inter_order) for all ordered intermediate stops.
    """
    code_to_key = dict(zip(crosswalk_df["station_code"], crosswalk_df["station_key"]))
    code_to_cell = dict(zip(crosswalk_df["station_code"], crosswalk_df["cell_id"]))
    key_to_cell = dict(zip(crosswalk_df["station_key"], crosswalk_df["cell_id"]))

    ptt_by_train: dict[str, list[dict]] = {}
    for tno, grp in ptt_df.groupby("train_no", sort=False):
        stops = []
        for r in grp.itertuples(index=False):
            code = str(r.station_code)
            key = str(r.station_key)
            cell = code_to_cell.get(code, "") or key_to_cell.get(key, "")
            sched_m = None if pd.isna(r.sched_min) else float(r.sched_min)
            stops.append(
                {
                    "stop_idx": int(r.stop_idx),
                    "code": code,
                    "key": key,
                    "cell_id": cell if cell else None,
                    "sched_min": sched_m,
                }
            )
        ptt_by_train[str(tno)] = stops

    meta_rows: list[dict] = []
    stop_rows: list[dict] = []
    next_cand_id = 1

    for row in triplets_df.itertuples(index=False):
        tno = str(row.train_no)
        c_code = str(row.curr_code)
        d_code = str(row.dest_code)
        rt = ptt_by_train.get(tno)

        if not rt:
            meta_rows.append(
                {
                    "candidate_id": 0,
                    "train_no": tno,
                    "curr_code": c_code,
                    "dest_code": d_code,
                    "n_candidates": 0,
                    "ci": -1,
                    "di": -1,
                    "route_match_status": "unmatched_train",
                    "ptt_seg_dur_min": np.nan,
                    "n_inter_stops": 0,
                    "mid_station_code": None,
                    "mid_station_key": None,
                    "mid_cell_id": None,
                    "mid_frac": np.nan,
                }
            )
            continue

        c_key = code_to_key.get(c_code, c_code)
        d_key = code_to_key.get(d_code, d_code)
        c_idxs = [i for i, st in enumerate(rt) if st["code"] == c_code or st["key"] == c_key]
        d_idxs = [i for i, st in enumerate(rt) if st["code"] == d_code or st["key"] == d_key]
        valid_cd = [(ci, di) for ci in c_idxs for di in d_idxs if ci < di]

        if not valid_cd:
            meta_rows.append(
                {
                    "candidate_id": 0,
                    "train_no": tno,
                    "curr_code": c_code,
                    "dest_code": d_code,
                    "n_candidates": 0,
                    "ci": -1,
                    "di": -1,
                    "route_match_status": "unmatched_stop",
                    "ptt_seg_dur_min": np.nan,
                    "n_inter_stops": 0,
                    "mid_station_code": None,
                    "mid_station_key": None,
                    "mid_cell_id": None,
                    "mid_frac": np.nan,
                }
            )
            continue

        n_cands = len(valid_cd)
        for ci, di in valid_cd:
            cand_id = next_cand_id
            next_cand_id += 1
            ca, da = rt[ci]["sched_min"], rt[di]["sched_min"]
            if ca is None or da is None or da <= ca:
                meta_rows.append(
                    {
                        "candidate_id": cand_id,
                        "train_no": tno,
                        "curr_code": c_code,
                        "dest_code": d_code,
                        "n_candidates": n_cands,
                        "ci": int(ci),
                        "di": int(di),
                        "route_match_status": "duration_mismatch_rejected",
                        "ptt_seg_dur_min": np.nan,
                        "n_inter_stops": 0,
                        "mid_station_code": None,
                        "mid_station_key": None,
                        "mid_cell_id": None,
                        "mid_frac": np.nan,
                    }
                )
                continue

            ptt_dur = da - ca
            inter = [st for st in rt[ci + 1 : di] if st["sched_min"] is not None]
            if not inter:
                meta_rows.append(
                    {
                        "candidate_id": cand_id,
                        "train_no": tno,
                        "curr_code": c_code,
                        "dest_code": d_code,
                        "n_candidates": n_cands,
                        "ci": int(ci),
                        "di": int(di),
                        "route_match_status": "matched_adjacent_no_intermediate",
                        "ptt_seg_dur_min": ptt_dur,
                        "n_inter_stops": 0,
                        "mid_station_code": None,
                        "mid_station_key": None,
                        "mid_cell_id": None,
                        "mid_frac": np.nan,
                    }
                )
                continue

            # Select true midpoint intermediate stop closest to 0.5 * ptt_dur (tie-break: earlier stop)
            target_t = ca + 0.5 * ptt_dur
            best_mid = min(inter, key=lambda st: (abs(st["sched_min"] - target_t), st["stop_idx"]))
            mid_frac = min(1.0, max(0.0, (best_mid["sched_min"] - ca) / ptt_dur))

            meta_rows.append(
                {
                    "candidate_id": cand_id,
                    "train_no": tno,
                    "curr_code": c_code,
                    "dest_code": d_code,
                    "n_candidates": n_cands,
                    "ci": int(ci),
                    "di": int(di),
                    "route_match_status": "matched_with_intermediates",
                    "ptt_seg_dur_min": ptt_dur,
                    "n_inter_stops": len(inter),
                    "mid_station_code": best_mid["code"],
                    "mid_station_key": best_mid["key"],
                    "mid_cell_id": best_mid["cell_id"],
                    "mid_frac": mid_frac,
                }
            )

            for order_idx, st in enumerate(inter):
                frac = min(1.0, max(0.0, (st["sched_min"] - ca) / ptt_dur))
                stop_rows.append(
                    {
                        "candidate_id": cand_id,
                        "inter_order": order_idx,
                        "inter_cell_id": st["cell_id"],
                        "inter_frac": frac,
                    }
                )

    meta_df = pd.DataFrame(meta_rows)
    stops_df = pd.DataFrame(
        stop_rows,
        columns=["candidate_id", "inter_order", "inter_cell_id", "inter_frac"],
    )
    return meta_df, stops_df


def _setup_duckdb_grid() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    grid_parquet = str(OUTPUT_DIR / "grid_prev_runs_hourly.parquet").replace("'", "''")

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


def register_split_candidates(
    con: duckdb.DuckDBPyConnection,
    split: str,
    ptt_df: pd.DataFrame,
    crosswalk_df: pd.DataFrame,
) -> tuple[int, int]:
    """Build and register static PTT candidate tables strictly for one split at a time (no cross-split reads)."""
    split_files = [str(f) for f in get_permitted_context_files(split)]
    triplets = con.execute(
        """
        SELECT DISTINCT
            CAST(train_no AS VARCHAR) AS train_no,
            CAST(current_station_code AS VARCHAR) AS curr_code,
            CAST(destination_station_code AS VARCHAR) AS dest_code
        FROM read_parquet($1)
        ORDER BY 1, 2, 3
        """,
        [split_files],
    ).df()

    meta_df, stops_df = build_static_ptt_candidate_tables(ptt_df, crosswalk_df, triplets)
    con.register("_cand_meta_df", meta_df)
    con.register("_cand_stops_df", stops_df)
    con.execute("CREATE OR REPLACE TEMP TABLE cand_meta AS SELECT * FROM _cand_meta_df")
    con.execute("CREATE OR REPLACE TEMP TABLE cand_stops AS SELECT * FROM _cand_stops_df")
    con.unregister("_cand_meta_df")
    con.unregister("_cand_stops_df")
    return len(meta_df), len(stops_df)


def process_partition(
    con: duckdb.DuckDBPyConnection,
    src_path: str,
    feat_out_path: str,
    aud_out_path: str,
) -> dict:
    src_q = src_path.replace("'", "''")

    # Resolve candidate timetable segment per individual sample using ONLY that sample's
    # own scheduled_segment_duration_min (deterministic tie-break by (ci, di)).
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE part_ctx AS
        WITH raw_ctx AS (
            SELECT
                CAST(sample_id AS BIGINT) AS sample_id,
                CAST(train_no AS VARCHAR) AS train_no,
                CAST(current_station_code AS VARCHAR) AS curr_code,
                CAST(destination_station_code AS VARCHAR) AS dest_code,
                prediction_timestamp_ist AS t_pred_utc,
                current_scheduled_arrival_ist AS curr_sch_utc,
                CAST(current_delay_min AS DOUBLE) AS current_delay_min,
                CAST(scheduled_segment_duration_min AS DOUBLE) AS seg_dur_min
            FROM read_parquet('{src_q}')
        ),
        ranked AS (
            SELECT
                c.*,
                m.candidate_id,
                COALESCE(m.n_candidates, 0) AS n_candidates,
                m.route_match_status AS base_status,
                m.ptt_seg_dur_min,
                m.n_inter_stops AS base_n_inter,
                m.mid_station_code AS base_mid_code,
                m.mid_station_key AS base_mid_key,
                m.mid_cell_id AS base_mid_cell,
                m.mid_frac AS base_mid_frac,
                ROW_NUMBER() OVER (
                    PARTITION BY c.sample_id
                    ORDER BY
                        CASE WHEN m.ptt_seg_dur_min IS NOT NULL AND m.ptt_seg_dur_min > 0 THEN 0 ELSE 1 END,
                        COALESCE(ABS(m.ptt_seg_dur_min - c.seg_dur_min), 1e18),
                        COALESCE(m.ci, 2147483647),
                        COALESCE(m.di, 2147483647)
                ) AS rn
            FROM raw_ctx c
            LEFT JOIN cand_meta m
                ON c.train_no = m.train_no
               AND c.curr_code = m.curr_code
               AND c.dest_code = m.dest_code
        )
        SELECT
            sample_id,
            train_no,
            curr_code,
            dest_code,
            t_pred_utc,
            curr_sch_utc,
            current_delay_min,
            seg_dur_min,
            candidate_id,
            n_candidates,
            CASE
                WHEN base_status IS NULL THEN 'unmatched_train'
                WHEN base_status IN ('matched_with_intermediates', 'matched_adjacent_no_intermediate')
                 AND ABS(ptt_seg_dur_min - seg_dur_min) > {PTT_MAX_DURATION_DIFF_MIN}
                THEN 'duration_mismatch_rejected'
                ELSE base_status
            END AS route_match_status,
            CASE
                WHEN base_status = 'matched_with_intermediates'
                 AND ABS(ptt_seg_dur_min - seg_dur_min) <= {PTT_MAX_DURATION_DIFF_MIN}
                THEN CAST(base_n_inter AS SMALLINT)
                ELSE CAST(0 AS SMALLINT)
            END AS n_inter_stops,
            CASE
                WHEN base_status = 'matched_with_intermediates'
                 AND ABS(ptt_seg_dur_min - seg_dur_min) <= {PTT_MAX_DURATION_DIFF_MIN}
                THEN base_mid_code ELSE NULL
            END AS mid_station_code,
            CASE
                WHEN base_status = 'matched_with_intermediates'
                 AND ABS(ptt_seg_dur_min - seg_dur_min) <= {PTT_MAX_DURATION_DIFF_MIN}
                THEN base_mid_key ELSE NULL
            END AS mid_station_key,
            CASE
                WHEN base_status = 'matched_with_intermediates'
                 AND ABS(ptt_seg_dur_min - seg_dur_min) <= {PTT_MAX_DURATION_DIFF_MIN}
                THEN base_mid_cell ELSE NULL
            END AS mid_cell_id,
            CASE
                WHEN base_status = 'matched_with_intermediates'
                 AND ABS(ptt_seg_dur_min - seg_dur_min) <= {PTT_MAX_DURATION_DIFF_MIN}
                THEN base_mid_frac ELSE NULL
            END AS mid_frac
        FROM ranked
        WHERE rn = 1
        """
    )

    # Multi-point remaining route aggregation (Group R2) over all ordered intermediate stops
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE part_route_agg AS
        WITH expanded AS (
            SELECT
                p.sample_id,
                p.t_pred_utc,
                s.inter_order,
                s.inter_cell_id,
                GREATEST(
                    p.t_pred_utc,
                    p.curr_sch_utc
                        + CAST(ROUND((s.inter_frac * p.seg_dur_min + p.current_delay_min) * 60.0) AS BIGINT) * INTERVAL 1 SECOND
                ) AS exp_arr_utc
            FROM part_ctx p
            JOIN cand_stops s
                ON p.candidate_id = s.candidate_id
            WHERE p.route_match_status = 'matched_with_intermediates'
        ),
        with_k AS (
            SELECT
                e.sample_id,
                e.t_pred_utc,
                e.inter_order,
                e.inter_cell_id,
                date_trunc('hour', e.exp_arr_utc) AS valid_time_utc,
                CASE
                    WHEN epoch_us(date_trunc('hour', e.exp_arr_utc)) - epoch_us(e.t_pred_utc) <= 18 * 3600 * 1000000::BIGINT
                    THEN CAST(1 AS TINYINT)
                    WHEN epoch_us(date_trunc('hour', e.exp_arr_utc)) - epoch_us(e.t_pred_utc) <= 42 * 3600 * 1000000::BIGINT
                    THEN CAST(2 AS TINYINT)
                    ELSE CAST(NULL AS TINYINT)
                END AS k
            FROM expanded e
        ),
        joined AS (
            SELECT
                w.sample_id,
                w.inter_order,
                g.rh_2m_pct,
                g.dpd_c,
                g.wind_10m_kmh,
                g.potential_fog_flag,
                g.fog_wmo_flag,
                CASE WHEN g.cell_id IS NOT NULL THEN 1 ELSE 0 END AS is_resolved,
                CASE
                    WHEN g.cell_id IS NOT NULL
                    THEN (epoch_us(w.t_pred_utc) - epoch_us(w.valid_time_utc - (w.k * 24) * INTERVAL 1 HOUR)) / 3600000000.0
                    ELSE NULL
                END AS safety_margin_h
            FROM with_k w
            LEFT JOIN grid_k g
                ON w.inter_cell_id = g.cell_id
               AND w.valid_time_utc = g.valid_time_utc
               AND w.k = g.k
        ),
        -- Compute consecutive fog run IDs via gap-and-island along ordered inter_order
        -- Missing/unresolved stops have potential_fog_flag IS NULL, so COALESCE(..., 0) = 0 breaks streaks.
        streaks AS (
            SELECT
                sample_id,
                inter_order,
                rh_2m_pct,
                dpd_c,
                wind_10m_kmh,
                potential_fog_flag,
                fog_wmo_flag,
                is_resolved,
                safety_margin_h,
                SUM(CASE WHEN COALESCE(potential_fog_flag, 0) = 0 THEN 1 ELSE 0 END)
                    OVER (PARTITION BY sample_id ORDER BY inter_order ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS pfog_grp,
                SUM(CASE WHEN COALESCE(fog_wmo_flag, 0) = 0 THEN 1 ELSE 0 END)
                    OVER (PARTITION BY sample_id ORDER BY inter_order ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS wfog_grp
            FROM joined
        ),
        pfog_runs AS (
            SELECT sample_id, pfog_grp, COUNT(*) AS run_len
            FROM streaks
            WHERE potential_fog_flag = 1
            GROUP BY 1, 2
        ),
        pfog_max AS (
            SELECT sample_id, CAST(MAX(run_len) AS SMALLINT) AS max_consec_pfog
            FROM pfog_runs
            GROUP BY 1
        ),
        wfog_runs AS (
            SELECT sample_id, wfog_grp, COUNT(*) AS run_len
            FROM streaks
            WHERE fog_wmo_flag = 1
            GROUP BY 1, 2
        ),
        wfog_max AS (
            SELECT sample_id, CAST(MAX(run_len) AS SMALLINT) AS max_consec_wfog
            FROM wfog_runs
            GROUP BY 1
        ),
        base_agg AS (
            SELECT
                sample_id,
                CAST(COUNT(*) AS SMALLINT) AS n_total_stops,
                CAST(SUM(is_resolved) AS SMALLINT) AS n_resolved_stops,
                CAST(MAX(rh_2m_pct) AS FLOAT) AS route_max_humidity,
                CAST(MIN(dpd_c) AS FLOAT) AS route_min_dewpoint_depression,
                CAST(MIN(wind_10m_kmh) AS FLOAT) AS route_min_wind_speed,
                CAST(AVG(CAST(potential_fog_flag AS DOUBLE)) AS FLOAT) AS route_fog_fraction,
                CAST(AVG(CAST(fog_wmo_flag AS DOUBLE)) AS FLOAT) AS route_wmo_fog_fraction,
                CAST(SUM(is_resolved)::DOUBLE / NULLIF(COUNT(*), 0) AS FLOAT) AS route_weather_coverage,
                CAST(MIN(safety_margin_h) AS FLOAT) AS route_agg_min_safety_margin_h
            FROM joined
            GROUP BY 1
        )
        SELECT
            b.sample_id,
            b.n_resolved_stops,
            b.route_max_humidity,
            b.route_min_dewpoint_depression,
            b.route_min_wind_speed,
            b.route_fog_fraction,
            CASE
                WHEN b.n_resolved_stops > 0 THEN COALESCE(pm.max_consec_pfog, CAST(0 AS SMALLINT))
                ELSE CAST(NULL AS SMALLINT)
            END AS route_max_consecutive_fog_points,
            b.route_wmo_fog_fraction,
            CASE
                WHEN b.n_resolved_stops > 0 THEN COALESCE(wm.max_consec_wfog, CAST(0 AS SMALLINT))
                ELSE CAST(NULL AS SMALLINT)
            END AS route_max_consecutive_wmo_fog_points,
            b.route_weather_coverage,
            b.route_agg_min_safety_margin_h
        FROM base_agg b
        LEFT JOIN pfog_max pm ON b.sample_id = pm.sample_id
        LEFT JOIN wfog_max wm ON b.sample_id = wm.sample_id
        """
    )

    # Combine midpoint station features (Group R1) + route aggregates (Group R2) + audit columns
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE part_final AS
        WITH mid_keys AS (
            SELECT
                p.*,
                CASE
                    WHEN p.mid_frac IS NOT NULL
                    THEN GREATEST(
                        p.t_pred_utc,
                        p.curr_sch_utc
                            + CAST(ROUND((p.mid_frac * p.seg_dur_min + p.current_delay_min) * 60.0) AS BIGINT) * INTERVAL 1 SECOND
                    )
                    ELSE NULL
                END AS mid_exp_arr_utc
            FROM part_ctx p
        ),
        mid_v AS (
            SELECT
                m.*,
                date_trunc('hour', m.mid_exp_arr_utc) AS mid_valid_time_utc,
                CASE
                    WHEN m.mid_exp_arr_utc IS NULL THEN CAST(NULL AS TINYINT)
                    WHEN epoch_us(date_trunc('hour', m.mid_exp_arr_utc)) - epoch_us(m.t_pred_utc) <= 18 * 3600 * 1000000::BIGINT
                    THEN CAST(1 AS TINYINT)
                    WHEN epoch_us(date_trunc('hour', m.mid_exp_arr_utc)) - epoch_us(m.t_pred_utc) <= 42 * 3600 * 1000000::BIGINT
                    THEN CAST(2 AS TINYINT)
                    ELSE CAST(NULL AS TINYINT)
                END AS mid_k
            FROM mid_keys m
        )
        SELECT
            v.sample_id,
            -- Group R1: Midpoint intermediate station
            gm.temp_2m_c AS route_mid_temp_2m_c,
            gm.dew_point_2m_c AS route_mid_dew_point_2m_c,
            gm.dpd_c AS route_mid_dewpoint_depression_c,
            gm.rh_2m_pct AS route_mid_relative_humidity_2m_pct,
            gm.wind_10m_kmh AS route_mid_wind_speed_10m_kmh,
            gm.precip_mm AS route_mid_precipitation_mm,
            gm.cloud_cover_pct AS route_mid_cloud_cover_pct,
            gm.weather_code AS route_mid_weather_code,
            gm.fog_wmo_flag AS route_mid_fog_wmo_flag,
            gm.potential_fog_flag AS route_mid_potential_fog_flag,

            -- Group R2: Multi-point remaining route aggregates
            a.route_max_humidity,
            a.route_min_dewpoint_depression,
            a.route_min_wind_speed,
            a.route_fog_fraction,
            a.route_max_consecutive_fog_points,
            a.route_wmo_fog_fraction,
            a.route_max_consecutive_wmo_fog_points,
            a.route_weather_coverage,

            -- Audit columns
            v.route_match_status,
            v.n_inter_stops AS route_n_intermediate_stops,
            COALESCE(a.n_resolved_stops, CAST(0 AS SMALLINT)) AS route_n_resolved_stops,
            v.mid_station_code AS route_mid_station_code,
            v.mid_station_key AS route_mid_station_key,
            v.mid_cell_id AS route_mid_cell_id,
            v.mid_exp_arr_utc AS route_mid_expected_arrival_utc,
            v.mid_valid_time_utc AS route_mid_valid_time_utc,
            CASE
                WHEN v.mid_valid_time_utc IS NOT NULL
                THEN CAST((epoch_us(v.mid_valid_time_utc) - epoch_us(v.t_pred_utc)) / 3600000000.0 AS FLOAT)
                ELSE NULL
            END AS route_mid_horizon_h,
            CASE WHEN gm.cell_id IS NOT NULL THEN v.mid_k ELSE NULL END AS route_mid_vintage_k,
            CASE
                WHEN gm.cell_id IS NOT NULL
                THEN v.mid_valid_time_utc - (v.mid_k * 24) * INTERVAL 1 HOUR
                ELSE NULL
            END AS route_mid_nominal_forecast_time_utc,
            CASE
                WHEN gm.cell_id IS NOT NULL
                THEN CAST((epoch_us(v.t_pred_utc) - epoch_us(v.mid_valid_time_utc - (v.mid_k * 24) * INTERVAL 1 HOUR)) / 3600000000.0 AS FLOAT)
                ELSE NULL
            END AS route_mid_safety_margin_h,
            a.route_agg_min_safety_margin_h,
            CAST('{FORECAST_MODEL}' AS VARCHAR) AS forecast_model
        FROM mid_v v
        LEFT JOIN grid_k gm
            ON v.mid_cell_id = gm.cell_id
           AND v.mid_valid_time_utc = gm.valid_time_utc
           AND v.mid_k = gm.k
        LEFT JOIN part_route_agg a
            ON v.sample_id = a.sample_id
        """
    )

    feat_tbl = con.execute(
        """
        SELECT
            sample_id,
            route_mid_temp_2m_c,
            route_mid_dew_point_2m_c,
            route_mid_dewpoint_depression_c,
            route_mid_relative_humidity_2m_pct,
            route_mid_wind_speed_10m_kmh,
            route_mid_precipitation_mm,
            route_mid_cloud_cover_pct,
            route_mid_weather_code,
            route_mid_fog_wmo_flag,
            route_mid_potential_fog_flag,
            route_max_humidity,
            route_min_dewpoint_depression,
            route_min_wind_speed,
            route_fog_fraction,
            route_max_consecutive_fog_points,
            route_wmo_fog_fraction,
            route_max_consecutive_wmo_fog_points,
            route_weather_coverage
        FROM part_final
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

    aud_tbl = con.execute(
        """
        SELECT
            sample_id,
            route_match_status,
            route_n_intermediate_stops,
            route_n_resolved_stops,
            route_mid_station_code,
            route_mid_station_key,
            route_mid_cell_id,
            route_mid_expected_arrival_utc,
            route_mid_valid_time_utc,
            route_mid_horizon_h,
            route_mid_vintage_k,
            route_mid_nominal_forecast_time_utc,
            route_mid_safety_margin_h,
            route_agg_min_safety_margin_h,
            forecast_model
        FROM part_final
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
            COUNT(route_mid_temp_2m_c) AS n_mid_ok,
            COUNT(route_max_humidity) AS n_agg_ok,
            SUM(CASE WHEN route_match_status = 'matched_with_intermediates' THEN 1 ELSE 0 END) AS n_has_inter,
            SUM(CASE WHEN route_match_status = 'matched_with_intermediates' AND route_n_resolved_stops = route_n_intermediate_stops THEN 1 ELSE 0 END) AS n_inter_all_resolved,
            SUM(CASE WHEN route_match_status = 'matched_with_intermediates' AND route_mid_temp_2m_c IS NOT NULL AND route_n_resolved_stops < route_n_intermediate_stops THEN 1 ELSE 0 END) AS n_inter_partial_mid_ok,
            SUM(CASE WHEN route_match_status = 'matched_with_intermediates' AND route_mid_temp_2m_c IS NULL AND route_max_humidity IS NOT NULL THEN 1 ELSE 0 END) AS n_inter_partial_mid_null,
            SUM(CASE WHEN route_match_status = 'matched_with_intermediates' AND route_max_humidity IS NULL THEN 1 ELSE 0 END) AS n_inter_zero_resolved,
            SUM(CASE WHEN route_match_status = 'matched_adjacent_no_intermediate' THEN 1 ELSE 0 END) AS n_adj,
            SUM(CASE WHEN route_match_status = 'duration_mismatch_rejected' THEN 1 ELSE 0 END) AS n_dur_rej,
            SUM(CASE WHEN route_match_status = 'unmatched_train' THEN 1 ELSE 0 END) AS n_unmatched_train,
            SUM(CASE WHEN route_match_status = 'unmatched_stop' THEN 1 ELSE 0 END) AS n_unmatched_stop,
            (SELECT SUM(CASE WHEN n_candidates > 1 THEN 1 ELSE 0 END) FROM part_ctx) AS n_multi_candidate_samples,
            MIN(route_mid_safety_margin_h) AS min_mid_margin_h,
            MIN(route_agg_min_safety_margin_h) AS min_agg_margin_h
        FROM part_final
        """
    ).fetchone()
    return {
        "n_rows": int(row[0]),
        "n_mid_ok": int(row[1]),
        "n_agg_ok": int(row[2]),
        "n_has_inter": int(row[3] or 0),
        "n_inter_all_resolved": int(row[4] or 0),
        "n_inter_partial_mid_ok": int(row[5] or 0),
        "n_inter_partial_mid_null": int(row[6] or 0),
        "n_inter_zero_resolved": int(row[7] or 0),
        "n_adj": int(row[8] or 0),
        "n_dur_rej": int(row[9] or 0),
        "n_unmatched_train": int(row[10] or 0),
        "n_unmatched_stop": int(row[11] or 0),
        "n_unmatched": int((row[10] or 0) + (row[11] or 0)),
        "n_multi_candidate_samples": int(row[12] or 0),
        "min_mid_margin_h": float(row[13]) if row[13] is not None else None,
        "min_agg_margin_h": float(row[14]) if row[14] is not None else None,
    }


def main() -> None:
    t0 = time.monotonic()
    con = _setup_duckdb_grid()
    crosswalk_df = pd.read_csv(OUTPUT_DIR / "station_crosswalk_v22.csv", dtype=str, keep_default_na=False)
    ptt_df = pd.read_parquet(OUTPUT_DIR / "ptt_routes_nov2025.parquet")

    summary: dict[str, dict] = {}
    sum_keys = (
        "n_rows",
        "n_mid_ok",
        "n_agg_ok",
        "n_has_inter",
        "n_inter_all_resolved",
        "n_inter_partial_mid_ok",
        "n_inter_partial_mid_null",
        "n_inter_zero_resolved",
        "n_adj",
        "n_dur_rej",
        "n_unmatched_train",
        "n_unmatched_stop",
        "n_unmatched",
        "n_multi_candidate_samples",
    )

    for split in PERMITTED_SPLITS:
        n_cands, n_stops = register_split_candidates(con, split, ptt_df, crosswalk_df)
        print(
            f"Prepared split-isolated static Nov 2025 PTT lookup [{split}]: "
            f"{n_cands:,} candidate rows, {n_stops:,} intermediate stop links",
            flush=True,
        )

        ctx_files = get_permitted_context_files(split)
        feat_dir = OUTPUT_DIR / "route_features" / split
        aud_dir = AUDIT_DIR / "route_audit" / split
        feat_dir.mkdir(parents=True, exist_ok=True)
        aud_dir.mkdir(parents=True, exist_ok=True)

        agg: dict = {"n_files": len(ctx_files), **{k: 0 for k in sum_keys}, "min_mid_margin_h": 1e9, "min_agg_margin_h": 1e9}
        for fpath in ctx_files:
            st = process_partition(
                con,
                str(fpath),
                str(feat_dir / fpath.name),
                str(aud_dir / fpath.name),
            )
            for k in sum_keys:
                agg[k] += st[k]
            for k in ("min_mid_margin_h", "min_agg_margin_h"):
                if st[k] is not None:
                    agg[k] = min(agg[k], st[k])

        n = agg["n_rows"]
        agg["mid_coverage_pct"] = round(100.0 * agg["n_mid_ok"] / n, 4)
        agg["agg_coverage_pct"] = round(100.0 * agg["n_agg_ok"] / n, 4)
        agg["mid_coverage_among_matched_duration_ok_with_intermediates_pct"] = (
            round(100.0 * agg["n_mid_ok"] / agg["n_has_inter"], 4) if agg["n_has_inter"] else 0.0
        )
        agg["mutually_exclusive_breakdown"] = {
            "matched_with_intermediates_all_resolved": agg["n_inter_all_resolved"],
            "matched_with_intermediates_partial_resolved_mid_ok": agg["n_inter_partial_mid_ok"],
            "matched_with_intermediates_partial_resolved_mid_null": agg["n_inter_partial_mid_null"],
            "matched_with_intermediates_zero_resolved": agg["n_inter_zero_resolved"],
            "matched_adjacent_no_intermediate": agg["n_adj"],
            "unmatched_train": agg["n_unmatched_train"],
            "unmatched_stop": agg["n_unmatched_stop"],
            "duration_mismatch_rejected": agg["n_dur_rej"],
        }
        assert sum(agg["mutually_exclusive_breakdown"].values()) == n, "Route breakdown does not sum to split total"
        summary[split] = agg
        print(
            f"Route features [{split:10s}]: rows={n:,} | mid={agg['mid_coverage_pct']:.2f}% "
            f"(among matched+dur_ok+with_inter: {agg['mid_coverage_among_matched_duration_ok_with_intermediates_pct']:.2f}%) "
            f"| agg={agg['agg_coverage_pct']:.2f}% | multi_cand={agg['n_multi_candidate_samples']:,} "
            f"| adj={agg['n_adj']:,} | dur_rej={agg['n_dur_rej']:,} | unmatched={agg['n_unmatched']:,} "
            f"| min_margin(mid/agg)={agg['min_mid_margin_h']:.3f}h/{agg['min_agg_margin_h']:.3f}h",
            flush=True,
        )

    elapsed = round(time.monotonic() - t0, 2)
    out = {
        "elapsed_sec": elapsed,
        "forecast_model": FORECAST_MODEL,
        "route_selection_policy": "per_sample_scheduled_segment_duration_min_static_ptt_only_no_cross_split_median",
        "duration_guard_threshold_min": PTT_MAX_DURATION_DIFF_MIN,
        "splits": summary,
    }
    (OUTPUT_DIR / "route_build_summary.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    print(f"Finished route features in {elapsed:.2f}s", flush=True)


if __name__ == "__main__":
    main()
