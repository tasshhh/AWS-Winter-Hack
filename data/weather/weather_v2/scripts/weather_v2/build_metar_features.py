"""Phase 5: Build lagged METAR observation features for Delta in {0, 30, 60} minutes.

Reads strictly from:
- Permitted train & validation context directories (read-only)
- Weather V1 static output/observations.parquet (17,345 historical METAR reports, read-only)
- Weather V2 output/airport_links_v22.csv (<= 30 km links for point_eligible stations only)

Selection rule (deterministic, matching Weather V1):
- Only point_eligible stations (excludes WLA, CKLA, SHGN)
- Only non-ambiguous historical observations (ambiguous_same_time == False)
- Strict window: t_pred - 90 min <= observation_time <= t_pred - Delta
  (max observation age stays fixed at 90 minutes regardless of Delta)
- Nearest eligible airport within 30 km with a valid observation in window,
  tie-broken deterministically by (distance_km, airport_code)
- Evaluated at prediction timestamp t_pred for BOTH current and destination stations
  (never uses future observations at expected ETA)
- Missing visibility / CAVOK / missing observations are strictly preserved as NULL/NaN.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from config import (
    AUDIT_DIR,
    METAR_LATENCY_DELTAS_MIN,
    METAR_MAX_AGE_MINUTES,
    OUTPUT_DIR,
    PERMITTED_SPLITS,
    get_permitted_context_files,
    require_weather_v1_file,
)

NS_PER_MIN = 60 * 1_000_000_000

_FG_TOKEN_RE = re.compile(r"^(?:[+-]|VC)?(?:MI|PR|BC|DR|BL|SH|TS|FZ)?FG$")
_BR_TOKEN_RE = re.compile(r"^(?:[+-]|VC)?(?:MI|PR|BC|DR|BL|SH|TS|FZ)?BR$")
_HZ_TOKEN_RE = re.compile(r"^(?:[+-]|VC)?(?:MI|PR|BC|DR|BL|SH|TS|FZ)?HZ$")


def parse_wx_phenomena(wxcodes: object) -> tuple[int, int, int]:
    """Return (fg, br, hz) binary indicators from IEM METAR wxcodes string.

    Preserves distinct FG (including MIFG/BCFG/PRFG/FZFG/VCFG), BR (mist), and HZ (haze).
    """
    if wxcodes is None or (isinstance(wxcodes, float) and np.isnan(wxcodes)):
        return (0, 0, 0)
    tokens = str(wxcodes).strip().upper().split()
    if not tokens:
        return (0, 0, 0)
    fg = int(any(_FG_TOKEN_RE.match(t) for t in tokens))
    br = int(any(_BR_TOKEN_RE.match(t) for t in tokens))
    hz = int(any(_HZ_TOKEN_RE.match(t) for t in tokens))
    return (fg, br, hz)


def prepare_observations() -> dict[str, dict]:
    """Load non-ambiguous Weather V1 METAR observations indexed by airport ICAO."""
    obs_path = require_weather_v1_file(Path("output") / "observations.parquet")
    obs = pd.read_parquet(obs_path)
    obs = obs[~obs["ambiguous_same_time"].astype(bool)].copy()
    obs["obs_utc"] = pd.to_datetime(obs["obs"], utc=True).astype("datetime64[ns, UTC]")
    obs = obs.sort_values(["station", "obs_utc"]).reset_index(drop=True)

    wx_flags = [parse_wx_phenomena(v) for v in obs["wxcodes"]]
    obs["fg_flag"] = np.array([x[0] for x in wx_flags], dtype=np.int8)
    obs["br_flag"] = np.array([x[1] for x in wx_flags], dtype=np.int8)
    obs["hz_flag"] = np.array([x[2] for x in wx_flags], dtype=np.int8)

    # Visibility < 1000 m indicator:
    # - 1 if numeric vis_m < 1000
    # - 0 if numeric vis_m >= 1000 OR cavok == True (CAVOK => visibility >= 10,000 m)
    # - -1 sentinel for unparsed/missing visibility (converted to NULL)
    vis = obs["vis_m"].to_numpy(dtype=np.float64)
    cavok = obs["cavok"].astype(bool).to_numpy()
    vis_lt_1k = np.full(len(obs), -1, dtype=np.int8)
    valid_num = ~np.isnan(vis)
    vis_lt_1k[valid_num] = (vis[valid_num] < 1000.0).astype(np.int8)
    vis_lt_1k[cavok] = 0
    obs["vis_lt_1k"] = vis_lt_1k

    by_airport: dict[str, dict] = {}
    for ap, grp in obs.groupby("station", sort=True):
        by_airport[str(ap)] = {
            "epochs_ns": grp["obs_utc"].astype("int64").to_numpy(),
            "vis_m": grp["vis_m"].to_numpy(dtype=np.float32),
            "cavok": grp["cavok"].astype(bool).to_numpy(dtype=np.int8),
            "vis_lt_1k": grp["vis_lt_1k"].to_numpy(dtype=np.int8),
            "fg": grp["fg_flag"].to_numpy(dtype=np.int8),
            "br": grp["br_flag"].to_numpy(dtype=np.int8),
            "hz": grp["hz_flag"].to_numpy(dtype=np.int8),
            "obs_id": grp["observation_id"].astype(str).to_numpy(),
            "vis_flag": grp["visibility_flag"].astype(str).to_numpy(),
            "wxcodes": grp["wxcodes"].fillna("").astype(str).to_numpy(),
        }
    return by_airport


def load_station_airport_map() -> dict[str, list[tuple[float, str]]]:
    """Return deterministic station_code -> sorted list of (distance_km, airport_code)."""
    links = pd.read_csv(OUTPUT_DIR / "airport_links_v22.csv")
    mapping: dict[str, list[tuple[float, str]]] = {}
    for st, grp in links.groupby("station_code", sort=False):
        ordered = sorted(
            [(float(r.distance_km), str(r.airport_code)) for r in grp.itertuples(index=False)],
            key=lambda x: (x[0], x[1]),
        )
        mapping[str(st)] = ordered
    return mapping


def match_metar_vectorized(
    station_codes: np.ndarray,
    t_pred_ns: np.ndarray,
    delta_min: int,
    station_airports: dict[str, list[tuple[float, str]]],
    obs_by_airport: dict[str, dict],
) -> tuple[dict[str, pa.Array], dict[str, pa.Array]]:
    """Select nearest eligible airport observation in [t_pred - 90m, t_pred - Delta]."""
    n = len(t_pred_ns)
    delta_ns = int(delta_min) * NS_PER_MIN
    max_age_ns = int(METAR_MAX_AGE_MINUTES) * NS_PER_MIN
    upper_ns = t_pred_ns - delta_ns
    lower_ns = t_pred_ns - max_age_ns

    avail = np.zeros(n, dtype=np.int8)
    vis_m = np.full(n, np.nan, dtype=np.float32)
    cavok = np.full(n, -1, dtype=np.int8)
    vis_lt_1k = np.full(n, -1, dtype=np.int8)
    age_min = np.full(n, np.nan, dtype=np.float32)
    dist_km = np.full(n, np.nan, dtype=np.float32)
    fg = np.full(n, -1, dtype=np.int8)
    br = np.full(n, -1, dtype=np.int8)
    hz = np.full(n, -1, dtype=np.int8)

    # Audit arrays
    ap_out = np.full(n, None, dtype=object)
    obs_id_out = np.full(n, None, dtype=object)
    obs_ns_out = np.full(n, -1, dtype=np.int64)
    vis_flag_out = np.full(n, None, dtype=object)
    wxcodes_out = np.full(n, None, dtype=object)

    # Group indices by station_code for fast vectorized binary search
    idx_series = pd.Series(np.arange(n, dtype=np.int64))
    grouped = idx_series.groupby(station_codes, sort=False).indices

    for st_code, positions in grouped.items():
        candidates = station_airports.get(str(st_code))
        if not candidates:
            continue
        pos = np.asarray(positions, dtype=np.int64)
        remaining_mask = np.ones(len(pos), dtype=bool)

        for km, ap_code in candidates:
            if not remaining_mask.any():
                break
            ap_data = obs_by_airport.get(ap_code)
            if ap_data is None:
                continue
            epochs = ap_data["epochs_ns"]
            if len(epochs) == 0:
                continue
            sub_pos = pos[remaining_mask]
            sub_upper = upper_ns[sub_pos]
            sub_lower = lower_ns[sub_pos]

            idx_right = np.searchsorted(epochs, sub_upper, side="right") - 1
            valid_idx = idx_right >= 0
            if not valid_idx.any():
                continue
            safe_idx = np.clip(idx_right, 0, len(epochs) - 1)
            obs_t = epochs[safe_idx]
            hit = valid_idx & (obs_t >= sub_lower) & (obs_t <= sub_upper)
            if not hit.any():
                continue

            hit_pos = sub_pos[hit]
            hit_obs_idx = safe_idx[hit]
            hit_obs_t = obs_t[hit]

            avail[hit_pos] = 1
            vis_m[hit_pos] = ap_data["vis_m"][hit_obs_idx]
            cavok[hit_pos] = ap_data["cavok"][hit_obs_idx]
            vis_lt_1k[hit_pos] = ap_data["vis_lt_1k"][hit_obs_idx]
            age_min[hit_pos] = ((t_pred_ns[hit_pos] - hit_obs_t) / float(NS_PER_MIN)).astype(np.float32)
            dist_km[hit_pos] = np.float32(km)
            fg[hit_pos] = ap_data["fg"][hit_obs_idx]
            br[hit_pos] = ap_data["br"][hit_obs_idx]
            hz[hit_pos] = ap_data["hz"][hit_obs_idx]

            ap_out[hit_pos] = ap_code
            obs_id_out[hit_pos] = ap_data["obs_id"][hit_obs_idx]
            obs_ns_out[hit_pos] = hit_obs_t
            vis_flag_out[hit_pos] = ap_data["vis_flag"][hit_obs_idx]
            wxcodes_out[hit_pos] = ap_data["wxcodes"][hit_obs_idx]

            # Update remaining_mask
            rem_indices = np.flatnonzero(remaining_mask)
            remaining_mask[rem_indices[hit]] = False

    def nullable_int8(arr: np.ndarray) -> pa.Array:
        return pa.array(arr, type=pa.int8(), mask=(arr < 0))

    def nullable_float32(arr: np.ndarray) -> pa.Array:
        return pa.array(arr, type=pa.float32(), mask=np.isnan(arr))

    obs_ts_arr = pa.array(
        obs_ns_out,
        type=pa.timestamp("ns", tz="UTC"),
        mask=(obs_ns_out < 0),
    )

    features = {
        "available": pa.array(avail, type=pa.int8()),
        "visibility_m": nullable_float32(vis_m),
        "cavok_flag": nullable_int8(cavok),
        "vis_below_1km_flag": nullable_int8(vis_lt_1k),
        "obs_age_min": nullable_float32(age_min),
        "airport_distance_km": nullable_float32(dist_km),
        "fg_flag": nullable_int8(fg),
        "br_flag": nullable_int8(br),
        "hz_flag": nullable_int8(hz),
    }
    audit = {
        "airport_code": pa.array(ap_out, type=pa.string()),
        "observation_id": pa.array(obs_id_out, type=pa.string()),
        "obs_time_utc": obs_ts_arr,
        "visibility_flag": pa.array(vis_flag_out, type=pa.string()),
        "wxcodes": pa.array(wxcodes_out, type=pa.string()),
    }
    return features, audit


def build_all_metar_variants() -> dict:
    t_start = time.monotonic()
    obs_by_airport = prepare_observations()
    station_airports = load_station_airport_map()

    stats: dict[str, dict] = {}
    for delta_min in METAR_LATENCY_DELTAS_MIN:
        stats[f"delta_{delta_min}m"] = {}

    for split in PERMITTED_SPLITS:
        ctx_files = get_permitted_context_files(split)
        for delta_min in METAR_LATENCY_DELTAS_MIN:
            out_dir = OUTPUT_DIR / f"metar_delta_{delta_min}m" / split
            aud_dir = AUDIT_DIR / f"metar_audit_delta_{delta_min}m" / split
            out_dir.mkdir(parents=True, exist_ok=True)
            aud_dir.mkdir(parents=True, exist_ok=True)

            tot_rows = 0
            curr_avail_cnt = 0
            dest_avail_cnt = 0
            curr_vis_num_cnt = 0
            dest_vis_num_cnt = 0
            curr_lt1k_cnt = 0
            dest_lt1k_cnt = 0
            curr_fg_cnt = 0
            dest_fg_cnt = 0

            for fpath in ctx_files:
                ctx = pd.read_parquet(
                    fpath,
                    columns=[
                        "sample_id",
                        "current_station_code",
                        "destination_station_code",
                        "prediction_timestamp_ist",
                    ],
                )
                sample_ids = ctx["sample_id"].to_numpy(dtype=np.int64)
                t_pred_utc = pd.to_datetime(ctx["prediction_timestamp_ist"], utc=True).astype(
                    "datetime64[ns, UTC]"
                )
                t_pred_ns = t_pred_utc.astype("int64").to_numpy()
                curr_st = ctx["current_station_code"].astype(str).to_numpy()
                dest_st = ctx["destination_station_code"].astype(str).to_numpy()

                c_feat, c_aud = match_metar_vectorized(
                    curr_st, t_pred_ns, delta_min, station_airports, obs_by_airport
                )
                d_feat, d_aud = match_metar_vectorized(
                    dest_st, t_pred_ns, delta_min, station_airports, obs_by_airport
                )

                feat_table = pa.table(
                    {
                        "sample_id": pa.array(sample_ids, type=pa.int64()),
                        **{f"curr_metar_{k}": v for k, v in c_feat.items()},
                        **{f"dest_metar_{k}": v for k, v in d_feat.items()},
                    }
                )
                pq.write_table(
                    feat_table,
                    out_dir / fpath.name,
                    compression="zstd",
                    compression_level=5,
                )

                aud_table = pa.table(
                    {
                        "sample_id": pa.array(sample_ids, type=pa.int64()),
                        "t_pred_utc": pa.array(t_pred_ns, type=pa.timestamp("ns", tz="UTC")),
                        **{f"curr_metar_{k}": v for k, v in c_aud.items()},
                        **{f"dest_metar_{k}": v for k, v in d_aud.items()},
                    }
                )
                pq.write_table(
                    aud_table,
                    aud_dir / fpath.name,
                    compression="zstd",
                    compression_level=5,
                )

                tot_rows += len(ctx)
                curr_avail_cnt += int(pa.compute.sum(c_feat["available"]).as_py() or 0)
                dest_avail_cnt += int(pa.compute.sum(d_feat["available"]).as_py() or 0)
                curr_vis_num_cnt += int(len(ctx) - c_feat["visibility_m"].null_count)
                dest_vis_num_cnt += int(len(ctx) - d_feat["visibility_m"].null_count)
                curr_lt1k_cnt += int(pa.compute.sum(c_feat["vis_below_1km_flag"]).as_py() or 0)
                dest_lt1k_cnt += int(pa.compute.sum(d_feat["vis_below_1km_flag"]).as_py() or 0)
                curr_fg_cnt += int(pa.compute.sum(c_feat["fg_flag"]).as_py() or 0)
                dest_fg_cnt += int(pa.compute.sum(d_feat["fg_flag"]).as_py() or 0)

            stats[f"delta_{delta_min}m"][split] = {
                "total_samples": tot_rows,
                "curr_metar_available": curr_avail_cnt,
                "curr_metar_coverage_pct": round(100.0 * curr_avail_cnt / tot_rows, 4),
                "curr_visibility_numeric": curr_vis_num_cnt,
                "curr_vis_below_1km": curr_lt1k_cnt,
                "curr_fg_count": curr_fg_cnt,
                "dest_metar_available": dest_avail_cnt,
                "dest_metar_coverage_pct": round(100.0 * dest_avail_cnt / tot_rows, 4),
                "dest_visibility_numeric": dest_vis_num_cnt,
                "dest_vis_below_1km": dest_lt1k_cnt,
                "dest_fg_count": dest_fg_cnt,
            }
            print(
                f"METAR Delta={delta_min:2d}m [{split:10s}]: rows={tot_rows:,}, "
                f"curr={curr_avail_cnt:,} ({100.0*curr_avail_cnt/tot_rows:.2f}%), "
                f"dest={dest_avail_cnt:,} ({100.0*dest_avail_cnt/tot_rows:.2f}%)",
                flush=True,
            )

    elapsed = round(time.monotonic() - t_start, 2)
    summary = {"elapsed_sec": elapsed, "variants": stats}
    (OUTPUT_DIR / "metar_build_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"Finished all METAR variants in {elapsed:.2f}s", flush=True)
    return summary


if __name__ == "__main__":
    build_all_metar_variants()
