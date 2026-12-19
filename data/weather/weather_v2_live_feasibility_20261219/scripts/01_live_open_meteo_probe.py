"""Empirical live probe of Open-Meteo Previous Runs (Option A) vs Standard Forecast API (Option B).

Strictly respects the 10-request Open-Meteo cap (uses 2 batched requests across 10 representative
cells from station_crosswalk_v22.csv, plus optional 3rd call only if forecast_days=3 stops short of +42h).
Persists verbatim raw JSON responses, SHA-256 hashes, UTC/IST timestamps, and weighted usage estimates.
Produces:
- live_forecast_coverage.csv
- forecast_offset_comparison.csv
- coordinate_consistency.csv
- live_probe_summary.json
- raw_responses/open_meteo_*.{json,meta.json}
- raw_responses/open_meteo_requests.jsonl
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parents[4]
W2_OUT = REPO_ROOT / "data" / "weather" / "weather_v2_forecasts_20261219" / "output"
INV_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = INV_ROOT / "raw_responses"

IST = timezone(timedelta(hours=5, minutes=30))

PREVIOUS_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
STANDARD_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
MODEL = "icon_global"

BASE_VARS = [
    "temperature_2m",
    "dew_point_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "precipitation",
    "cloud_cover",
    "weather_code",
]
PREV_RUNS_VARS = [f"{v}_previous_day1" for v in BASE_VARS] + [f"{v}_previous_day2" for v in BASE_VARS]

# Prioritized corridor stations (LJN is absent from station_crosswalk_v22.csv; LKO is included as
# nearby Lucknow reference without aliasing LJN->LKO) + 3 geographically distinct regional stations
TARGET_STATIONS = [
    "NDLS",  # Delhi NCR (12004/12003)
    "GZB",   # Ghaziabad (12004/12003)
    "ALJN",  # Aligarh (12004/12003)
    "TDL",   # Tundla (12004/12003)
    "ETW",   # Etawah (12004/12003)
    "CNB",   # Kanpur Central (12004/12003)
    "LKO",   # Lucknow NR (nearby reference; LJN explicitly flagged absent from crosswalk)
    "ASR",   # Amritsar (NW Punjab border)
    "BSB",   # Varanasi (eastern corridor edge)
    "PTTN",  # Pattan / Kashmir Valley (high-elevation ~1581m northernmost corner)
]

HORIZONS_H = [-3, 0, 1, 3, 6, 12, 18, 19, 24, 30, 32, 36, 42]


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(math.sqrt(min(1.0, max(0.0, a))))


def estimate_weighted_units(n_locations: int, n_days: int, n_vars: int) -> float:
    """Legacy discounted Open-Meteo estimate (discounts <14d requests; unconfirmed by provider)."""
    return round(float(n_locations) * (float(n_days) / 14.0) * max(1.0, float(n_vars) / 10.0), 3)


def estimate_weighted_units_conservative(n_locations: int, n_days: int, n_vars: int) -> float:
    """Conservative Open-Meteo weighted estimate flooring time factor at >=1.0 for <=14d requests.

    Based on cached Open-Meteo pricing FAQ ('Requests for data covering more than 10 weather
    variables or extending over a period of more than 2 weeks for a single location are
    considered multiple API calls'): does not assume sub-14-day discounting.
    """
    if n_locations <= 0 or n_days <= 0 or n_vars <= 0:
        return 0.0
    return round(float(n_locations) * max(1.0, float(n_days) / 14.0) * max(1.0, float(n_vars) / 10.0), 3)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def required_vintage_k(t_pred_utc: datetime, valid_utc: datetime) -> int | None:
    h_sec = (valid_utc - t_pred_utc).total_seconds()
    if h_sec <= 18 * 3600:
        return 1
    if h_sec <= 42 * 3600:
        return 2
    return None


def potential_fog(temp: float | None, dew: float | None, rh: float | None, wind: float | None) -> int | None:
    if any(v is None for v in (temp, dew, rh, wind)):
        return None
    return int(((temp - dew) < 2.0) and (rh > 90.0) and (wind < 10.0))


def wmo_fog(wc: float | int | None) -> int | None:
    if wc is None:
        return None
    return int(int(round(wc)) in (45, 48))


def load_probe_locations() -> tuple[pd.DataFrame, list[str]]:
    cw = pd.read_csv(W2_OUT / "station_crosswalk_v22.csv", dtype=str, keep_default_na=False)
    rc = pd.read_csv(W2_OUT / "returned_coordinates_v2.csv")
    missing_from_crosswalk = [
        s for s in ["NDLS", "GZB", "ALJN", "TDL", "ETW", "CNB", "LJN"] if s not in set(cw["station_code"])
    ]

    sub = cw[cw["station_code"].isin(TARGET_STATIONS)].copy()
    sub["order"] = sub["station_code"].map({s: i for i, s in enumerate(TARGET_STATIONS)})
    sub = sub.sort_values("order").drop(columns=["order"]).reset_index(drop=True)
    for col in ("point_lat", "point_lon", "forecast_grid_lat", "forecast_grid_lon"):
        sub[col] = pd.to_numeric(sub[col], errors="coerce")
    sub = sub.merge(
        rc[["cell_id", "returned_lat", "returned_lon", "displacement_km", "elevation_m"]].rename(
            columns={
                "returned_lat": "hist_returned_lat",
                "returned_lon": "hist_returned_lon",
                "displacement_km": "hist_displacement_km",
                "elevation_m": "hist_elevation_m",
            }
        ),
        on="cell_id",
        how="left",
    )
    return sub, missing_from_crosswalk


def do_request(
    session: requests.Session,
    label: str,
    url: str,
    params: dict,
    n_locations: int,
    n_days: int,
    n_vars: int,
    request_log: list[dict],
) -> tuple[object, dict]:
    t_req_utc = datetime.now(timezone.utc)
    t0 = time.monotonic()
    resp = session.get(url, params=params, timeout=60)
    elapsed_s = round(time.monotonic() - t0, 3)
    t_resp_utc = datetime.now(timezone.utc)
    raw = resp.content
    digest = sha256_bytes(raw)
    est_w = estimate_weighted_units(n_locations, n_days, n_vars)
    est_w_cons = estimate_weighted_units_conservative(n_locations, n_days, n_vars)

    raw_path = RAW_DIR / f"{label}.json"
    meta_path = RAW_DIR / f"{label}.meta.json"
    raw_path.write_bytes(raw)

    meta = {
        "label": label,
        "endpoint": url,
        "request_url": resp.url,
        "params": params,
        "request_time_utc": t_req_utc.isoformat(),
        "request_time_ist": t_req_utc.astimezone(IST).isoformat(),
        "response_time_utc": t_resp_utc.isoformat(),
        "response_time_ist": t_resp_utc.astimezone(IST).isoformat(),
        "http_status": resp.status_code,
        "elapsed_sec": elapsed_s,
        "response_bytes": len(raw),
        "sha256": digest,
        "response_headers_subset": {
            k: resp.headers.get(k)
            for k in ("Date", "Content-Type", "Server", "CF-RAY", "X-Cache")
            if resp.headers.get(k) is not None
        },
        "n_locations": n_locations,
        "n_days": n_days,
        "n_variables": n_vars,
        "estimated_weighted_units": est_w,
        "estimated_weighted_units_conservative": est_w_cons,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    request_log.append(meta)

    resp.raise_for_status()
    payload = json.loads(raw.decode("utf-8"))
    return payload, meta


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    locs, missing_from_cw = load_probe_locations()
    session = requests.Session()
    session.headers.update({"User-Agent": "FogMode-WeatherV2-LiveFeasibilityAudit/1.0"})
    request_log: list[dict] = []

    lats = ",".join(f"{v:.3f}" for v in locs["forecast_grid_lat"])
    lons = ",".join(f"{v:.3f}" for v in locs["forecast_grid_lon"])

    # 1. Probe Open-Meteo Previous Runs (Option A) with exact requested params: past_days=1, forecast_days=3
    prev_params = {
        "latitude": lats,
        "longitude": lons,
        "hourly": ",".join(PREV_RUNS_VARS),
        "past_days": 1,
        "forecast_days": 3,
        "models": MODEL,
        "timezone": "UTC",
        "temperature_unit": "celsius",
        "wind_speed_unit": "kmh",
        "precipitation_unit": "mm",
    }
    prev_payload, prev_meta = do_request(
        session,
        "open_meteo_previous_runs_live_fd3",
        PREVIOUS_RUNS_URL,
        prev_params,
        n_locations=len(locs),
        n_days=4,
        n_vars=len(PREV_RUNS_VARS),
        request_log=request_log,
    )
    prev_items = prev_payload if isinstance(prev_payload, list) else [prev_payload]
    assert len(prev_items) == len(locs)

    # Check whether forecast_days=3 covers base_hour_utc + 42h; if not, make 1 follow-up call with forecast_days=4
    t_req_utc = datetime.fromisoformat(prev_meta["request_time_utc"])
    base_hour_utc = t_req_utc.replace(minute=0, second=0, microsecond=0)
    returned_times_fd3 = [datetime.fromisoformat(t).replace(tzinfo=timezone.utc) for t in prev_items[0]["hourly"]["time"]]
    need_max_utc = base_hour_utc + timedelta(hours=max(HORIZONS_H))
    extra_prev_meta = None
    if max(returned_times_fd3) < need_max_utc:
        prev_params_fd4 = dict(prev_params, forecast_days=4)
        prev_payload, extra_prev_meta = do_request(
            session,
            "open_meteo_previous_runs_live_fd4",
            PREVIOUS_RUNS_URL,
            prev_params_fd4,
            n_locations=len(locs),
            n_days=5,
            n_vars=len(PREV_RUNS_VARS),
            request_log=request_log,
        )
        prev_items = prev_payload if isinstance(prev_payload, list) else [prev_payload]

    # 2. Immediately probe Standard Open-Meteo Forecast API (Option B) for exact same 10 cells
    std_fd = 4 if extra_prev_meta is not None else 3
    std_params = {
        "latitude": lats,
        "longitude": lons,
        "hourly": ",".join(BASE_VARS),
        "past_days": 1,
        "forecast_days": std_fd,
        "models": MODEL,
        "timezone": "UTC",
        "temperature_unit": "celsius",
        "wind_speed_unit": "kmh",
        "precipitation_unit": "mm",
    }
    std_payload, std_meta = do_request(
        session,
        f"open_meteo_standard_forecast_live_fd{std_fd}",
        STANDARD_FORECAST_URL,
        std_params,
        n_locations=len(locs),
        n_days=1 + std_fd,
        n_vars=len(BASE_VARS),
        request_log=request_log,
    )
    std_items = std_payload if isinstance(std_payload, list) else [std_payload]
    assert len(std_items) == len(locs)

    # 3. Query Open-Meteo static meta.json (free metadata, tracked transparently)
    meta_domains = {}
    for dom in ("dwd_icon", "dwd_icon_global_native"):
        m_url = f"https://api.open-meteo.com/data/{dom}/static/meta.json"
        m_payload, _ = do_request(
            session,
            f"open_meteo_meta_{dom}",
            m_url,
            {},
            n_locations=0,
            n_days=0,
            n_vars=0,
            request_log=request_log,
        )
        meta_domains[dom] = m_payload

    with (RAW_DIR / "open_meteo_requests.jsonl").open("w", encoding="utf-8") as f:
        for rec in request_log:
            f.write(json.dumps(rec) + "\n")

    coord_rows = []
    coverage_rows = []
    compare_rows = []

    for loc, p_item, s_item in zip(locs.itertuples(index=False), prev_items, std_items):
        p_ret_lat, p_ret_lon, p_elev = float(p_item["latitude"]), float(p_item["longitude"]), float(p_item["elevation"])
        s_ret_lat, s_ret_lon, s_elev = float(s_item["latitude"]), float(s_item["longitude"]), float(s_item["elevation"])

        d_prev_vs_hist = haversine_km(p_ret_lat, p_ret_lon, float(loc.hist_returned_lat), float(loc.hist_returned_lon))
        d_std_vs_hist = haversine_km(s_ret_lat, s_ret_lon, float(loc.hist_returned_lat), float(loc.hist_returned_lon))
        d_prev_vs_std = haversine_km(p_ret_lat, p_ret_lon, s_ret_lat, s_ret_lon)
        d_station_vs_live_prev = haversine_km(float(loc.point_lat), float(loc.point_lon), p_ret_lat, p_ret_lon)

        coord_rows.append(
            {
                "station_code": loc.station_code,
                "cell_id": loc.cell_id,
                "requested_lat": float(loc.forecast_grid_lat),
                "requested_lon": float(loc.forecast_grid_lon),
                "hist_returned_lat": float(loc.hist_returned_lat),
                "hist_returned_lon": float(loc.hist_returned_lon),
                "hist_elevation_m": float(loc.hist_elevation_m),
                "live_prev_returned_lat": p_ret_lat,
                "live_prev_returned_lon": p_ret_lon,
                "live_prev_elevation_m": p_elev,
                "live_std_returned_lat": s_ret_lat,
                "live_std_returned_lon": s_ret_lon,
                "live_std_elevation_m": s_elev,
                "disp_live_prev_vs_hist_km": round(d_prev_vs_hist, 4),
                "disp_live_std_vs_hist_km": round(d_std_vs_hist, 4),
                "disp_live_prev_vs_std_km": round(d_prev_vs_std, 4),
                "elev_diff_live_prev_vs_hist_m": round(p_elev - float(loc.hist_elevation_m), 2),
                "disp_station_vs_live_prev_km": round(d_station_vs_live_prev, 4),
                "prev_units_match": p_item.get("hourly_units", {}).get("temperature_2m_previous_day1") == "\N{DEGREE SIGN}C",
                "std_units_match": s_item.get("hourly_units", {}).get("temperature_2m") == "\N{DEGREE SIGN}C",
            }
        )

        p_hourly = p_item["hourly"]
        p_time_idx = {datetime.fromisoformat(t).replace(tzinfo=timezone.utc): i for i, t in enumerate(p_hourly["time"])}
        s_hourly = s_item["hourly"]
        s_time_idx = {datetime.fromisoformat(t).replace(tzinfo=timezone.utc): i for i, t in enumerate(s_hourly["time"])}

        for h_offset in HORIZONS_H:
            valid_utc = base_hour_utc + timedelta(hours=h_offset)
            req_k = required_vintage_k(t_req_utc, valid_utc)
            nom_ref_k = (valid_utc - timedelta(hours=24 * req_k)) if req_k is not None else None
            nom_margin_h = round((t_req_utc - nom_ref_k).total_seconds() / 3600.0, 4) if nom_ref_k is not None else None

            nom_ref_d1 = valid_utc - timedelta(hours=24)
            nom_ref_d2 = valid_utc - timedelta(hours=48)
            d1_ref_in_past = nom_ref_d1 <= t_req_utc
            d2_ref_in_past = nom_ref_d2 <= t_req_utc

            pi = p_time_idx.get(valid_utc)
            si = s_time_idx.get(valid_utc)

            if pi is None:
                d1_missing = list(BASE_VARS)
                d2_missing = list(BASE_VARS)
                d1_populated = False
                d2_populated = False
                d1_vals = {v: None for v in BASE_VARS}
                d2_vals = {v: None for v in BASE_VARS}
            else:
                d1_vals = {v: p_hourly[f"{v}_previous_day1"][pi] for v in BASE_VARS}
                d2_vals = {v: p_hourly[f"{v}_previous_day2"][pi] for v in BASE_VARS}
                d1_missing = [v for v in BASE_VARS if d1_vals[v] is None]
                d2_missing = [v for v in BASE_VARS if d2_vals[v] is None]
                d1_populated = len(d1_missing) == 0
                d2_populated = len(d2_missing) == 0

            req_populated = (d1_populated if req_k == 1 else d2_populated) if req_k in (1, 2) else False
            unexpected = []
            if d1_populated and not d1_ref_in_past:
                unexpected.append("day1_populated_despite_future_nominal_ref_time")
            if not d1_populated and d1_ref_in_past:
                unexpected.append("day1_null_despite_past_nominal_ref_time")
            if d2_populated and not d2_ref_in_past:
                unexpected.append("day2_populated_despite_future_nominal_ref_time")
            if not d2_populated and d2_ref_in_past:
                unexpected.append("day2_null_despite_past_nominal_ref_time")
            if pi is None:
                unexpected.append("timestamp_absent_from_response")

            coverage_rows.append(
                {
                    "station_code": loc.station_code,
                    "cell_id": loc.cell_id,
                    "request_time_utc": t_req_utc.isoformat(),
                    "request_time_ist": t_req_utc.astimezone(IST).isoformat(),
                    "requested_horizon_h": h_offset,
                    "valid_time_utc": valid_utc.isoformat(),
                    "valid_time_ist": valid_utc.astimezone(IST).isoformat(),
                    "required_vintage_k": req_k,
                    "required_offset": f"previous_day{req_k}" if req_k else None,
                    "nominal_ref_time_utc": nom_ref_k.isoformat() if nom_ref_k else None,
                    "nominal_safety_margin_h": nom_margin_h,
                    "day1_nominal_ref_in_past": d1_ref_in_past,
                    "day2_nominal_ref_in_past": d2_ref_in_past,
                    "previous_day1_populated": d1_populated,
                    "previous_day2_populated": d2_populated,
                    "day1_missing_vars": ",".join(d1_missing),
                    "day2_missing_vars": ",".join(d2_missing),
                    "exact_training_feature_reproducible": req_populated and (nom_margin_h is not None and nom_margin_h >= 6.0),
                    "unexpected_behaviour": ";".join(unexpected),
                }
            )

            s_vals = {v: (s_hourly[v][si] if si is not None else None) for v in BASE_VARS}
            a_vals = d1_vals if req_k == 1 else (d2_vals if req_k == 2 else {v: None for v in BASE_VARS})

            a_dpd = (a_vals["temperature_2m"] - a_vals["dew_point_2m"]) if (a_vals["temperature_2m"] is not None and a_vals["dew_point_2m"] is not None) else None
            b_dpd = (s_vals["temperature_2m"] - s_vals["dew_point_2m"]) if (s_vals["temperature_2m"] is not None and s_vals["dew_point_2m"] is not None) else None

            a_wmo_fg = wmo_fog(a_vals["weather_code"])
            b_wmo_fg = wmo_fog(s_vals["weather_code"])
            a_pfog = potential_fog(a_vals["temperature_2m"], a_vals["dew_point_2m"], a_vals["relative_humidity_2m"], a_vals["wind_speed_10m"])
            b_pfog = potential_fog(s_vals["temperature_2m"], s_vals["dew_point_2m"], s_vals["relative_humidity_2m"], s_vals["wind_speed_10m"])

            def _diff(x, y):
                return round(float(x) - float(y), 4) if (x is not None and y is not None) else None

            compare_rows.append(
                {
                    "station_code": loc.station_code,
                    "cell_id": loc.cell_id,
                    "requested_horizon_h": h_offset,
                    "valid_time_utc": valid_utc.isoformat(),
                    "option_a_vintage_k": req_k,
                    "option_a_populated": req_populated,
                    "option_b_populated": all(s_vals[v] is not None for v in BASE_VARS),
                    "a_temp_c": a_vals["temperature_2m"],
                    "b_temp_c": s_vals["temperature_2m"],
                    "diff_temp_c": _diff(a_vals["temperature_2m"], s_vals["temperature_2m"]),
                    "a_dewpoint_c": a_vals["dew_point_2m"],
                    "b_dewpoint_c": s_vals["dew_point_2m"],
                    "diff_dewpoint_c": _diff(a_vals["dew_point_2m"], s_vals["dew_point_2m"]),
                    "a_dpd_c": round(a_dpd, 4) if a_dpd is not None else None,
                    "b_dpd_c": round(b_dpd, 4) if b_dpd is not None else None,
                    "diff_dpd_c": _diff(a_dpd, b_dpd),
                    "a_rh_pct": a_vals["relative_humidity_2m"],
                    "b_rh_pct": s_vals["relative_humidity_2m"],
                    "diff_rh_pct": _diff(a_vals["relative_humidity_2m"], s_vals["relative_humidity_2m"]),
                    "a_wind_kmh": a_vals["wind_speed_10m"],
                    "b_wind_kmh": s_vals["wind_speed_10m"],
                    "diff_wind_kmh": _diff(a_vals["wind_speed_10m"], s_vals["wind_speed_10m"]),
                    "a_precip_mm": a_vals["precipitation"],
                    "b_precip_mm": s_vals["precipitation"],
                    "diff_precip_mm": _diff(a_vals["precipitation"], s_vals["precipitation"]),
                    "a_cloud_pct": a_vals["cloud_cover"],
                    "b_cloud_pct": s_vals["cloud_cover"],
                    "diff_cloud_pct": _diff(a_vals["cloud_cover"], s_vals["cloud_cover"]),
                    "a_wmo_code": a_vals["weather_code"],
                    "b_wmo_code": s_vals["weather_code"],
                    "wmo_code_changed": (a_vals["weather_code"] != s_vals["weather_code"]) if (a_vals["weather_code"] is not None and s_vals["weather_code"] is not None) else None,
                    "a_wmo_fog_flag": a_wmo_fg,
                    "b_wmo_fog_flag": b_wmo_fg,
                    "wmo_fog_flag_changed": (a_wmo_fg != b_wmo_fg) if (a_wmo_fg is not None and b_wmo_fg is not None) else None,
                    "a_potential_fog_flag": a_pfog,
                    "b_potential_fog_flag": b_pfog,
                    "potential_fog_flag_changed": (a_pfog != b_pfog) if (a_pfog is not None and b_pfog is not None) else None,
                }
            )

    cov_df = pd.DataFrame(coverage_rows)
    cmp_df = pd.DataFrame(compare_rows)
    coord_df = pd.DataFrame(coord_rows)

    cov_df.to_csv(INV_ROOT / "live_forecast_coverage.csv", index=False)
    cmp_df.to_csv(INV_ROOT / "forecast_offset_comparison.csv", index=False)
    coord_df.to_csv(INV_ROOT / "coordinate_consistency.csv", index=False)

    # Full hourly scan of previous_day1 & previous_day2 non-null extents
    p0_hourly = prev_items[0]["hourly"]
    p0_times = [datetime.fromisoformat(t).replace(tzinfo=timezone.utc) for t in p0_hourly["time"]]
    d1_nonnull_hours = [t for i, t in enumerate(p0_times) if p0_hourly["temperature_2m_previous_day1"][i] is not None]
    d2_nonnull_hours = [t for i, t in enumerate(p0_times) if p0_hourly["temperature_2m_previous_day2"][i] is not None]
    d1_null_hours = [t for i, t in enumerate(p0_times) if p0_hourly["temperature_2m_previous_day1"][i] is None]
    d2_null_hours = [t for i, t in enumerate(p0_times) if p0_hourly["temperature_2m_previous_day2"][i] is None]

    # Option A vs Option B discrepancy stats across populated pairs
    valid_cmp = cmp_df[cmp_df["option_a_populated"] & cmp_df["option_b_populated"]]
    diff_stats = {}
    for col in ("diff_temp_c", "diff_dewpoint_c", "diff_dpd_c", "diff_rh_pct", "diff_wind_kmh", "diff_precip_mm", "diff_cloud_pct"):
        s = valid_cmp[col].dropna()
        if not s.empty:
            diff_stats[col] = {
                "n": int(len(s)),
                "mae": round(float(s.abs().mean()), 4),
                "mean_signed_a_minus_b": round(float(s.mean()), 4),
                "p95_abs": round(float(s.abs().quantile(0.95)), 4),
                "max_abs": round(float(s.abs().max()), 4),
            }

    summary = {
        "request_time_utc": t_req_utc.isoformat(),
        "request_time_ist": t_req_utc.astimezone(IST).isoformat(),
        "base_hour_utc": base_hour_utc.isoformat(),
        "stations_probed": TARGET_STATIONS,
        "requested_stations_absent_from_crosswalk": missing_from_cw,
        "http_requests_made": len(request_log),
        "open_meteo_forecast_api_calls": sum(1 for r in request_log if r["n_locations"] > 0),
        "open_meteo_meta_api_calls": sum(1 for r in request_log if r["n_locations"] == 0),
        "total_estimated_weighted_units_discounted_legacy": round(sum(r["estimated_weighted_units"] for r in request_log), 3),
        "total_estimated_weighted_units_conservative": round(sum(r["estimated_weighted_units_conservative"] for r in request_log), 3),
        "full_returned_time_range_utc": [p0_times[0].isoformat(), p0_times[-1].isoformat()],
        "day1_nonnull_range_utc": [d1_nonnull_hours[0].isoformat(), d1_nonnull_hours[-1].isoformat()] if d1_nonnull_hours else [],
        "day1_null_count_in_response": len(d1_null_hours),
        "day1_first_null_utc": d1_null_hours[0].isoformat() if d1_null_hours else None,
        "day2_nonnull_range_utc": [d2_nonnull_hours[0].isoformat(), d2_nonnull_hours[-1].isoformat()] if d2_nonnull_hours else [],
        "day2_null_count_in_response": len(d2_null_hours),
        "day2_first_null_utc": d2_null_hours[0].isoformat() if d2_null_hours else None,
        "meta_domains": meta_domains,
        "coordinate_displacement_summary": {
            "max_disp_live_prev_vs_hist_km": float(coord_df["disp_live_prev_vs_hist_km"].max()),
            "max_disp_live_std_vs_hist_km": float(coord_df["disp_live_std_vs_hist_km"].max()),
            "max_elev_diff_live_vs_hist_m": float(coord_df["elev_diff_live_prev_vs_hist_m"].abs().max()),
        },
        "option_a_vs_b_discrepancy_summary": {
            "n_comparable_station_horizons": int(len(valid_cmp)),
            "n_wmo_code_changed": int(valid_cmp["wmo_code_changed"].sum()) if not valid_cmp.empty else 0,
            "n_wmo_fog_flag_changed": int(valid_cmp["wmo_fog_flag_changed"].sum()) if not valid_cmp.empty else 0,
            "n_potential_fog_flag_changed": int(valid_cmp["potential_fog_flag_changed"].sum()) if not valid_cmp.empty else 0,
            "continuous_variable_diffs": diff_stats,
        },
        "horizon_summary": cov_df.groupby("requested_horizon_h").agg(
            valid_time_utc=("valid_time_utc", "first"),
            required_k=("required_vintage_k", "first"),
            nominal_margin_h=("nominal_safety_margin_h", "first"),
            n_stations=("station_code", "size"),
            n_day1_populated=("previous_day1_populated", "sum"),
            n_day2_populated=("previous_day2_populated", "sum"),
            n_reproducible=("exact_training_feature_reproducible", "sum"),
            unexpected=("unexpected_behaviour", lambda s: ";".join(sorted(set(x for x in s if x)))),
        ).reset_index().to_dict("records"),
    }
    (INV_ROOT / "live_probe_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
