"""Generate output/feature_contract_v2.json documenting every Weather V2 table and column."""
from __future__ import annotations

import json

from config import (
    ACQUISITION_END_DATE,
    ACQUISITION_START_DATE,
    FORECAST_MODEL,
    GRID_RESOLUTION_DEG,
    LIVE_FORECAST_ENDPOINT,
    METAR_LATENCY_DELTAS_MIN,
    METAR_MAX_AGE_MINUTES,
    METAR_MAX_DISTANCE_KM,
    OUTPUT_DIR,
    POTENTIAL_FOG_MAX_DPD_C,
    POTENTIAL_FOG_MAX_WIND_KMH,
    POTENTIAL_FOG_MIN_RH_PCT,
    PREVIOUS_RUNS_ENDPOINT,
    SAFETY_MARGIN_HOURS,
)


def _forecast_col(
    name: str,
    dtype: str,
    unit: str,
    definition: str,
    group: str,
    experiment_min: str,
    timing: str,
    missing_rule: str = "NULL when station has no resolved grid cell (e.g. CKLA/SHGN), required horizon > 42h, or underlying forecast variable is null.",
) -> dict:
    return {
        "name": name,
        "dtype": dtype,
        "unit": unit,
        "definition": definition,
        "source": f"Open-Meteo Previous Runs ({FORECAST_MODEL}, {GRID_RESOLUTION_DEG}-deg grid)",
        "missing_value_convention": missing_rule,
        "forecast_timing_assumption": timing,
        "metar_latency_assumption": "not_applicable",
        "feature_group": group,
        "experiment_introduced_at": experiment_min,
        "role": "predictor",
        "live_inference_method": (
            f"PREFERRED (lead-time parity, future-hour live population UNVERIFIED): Query "
            f"{PREVIOUS_RUNS_ENDPOINT}?models={FORECAST_MODEL}&timezone=UTC&temperature_unit=celsius"
            f"&wind_speed_unit=kmh&precipitation_unit=mm&past_days=1&forecast_days=3 requesting "
            f"_previous_day1 (h<=18h) and _previous_day2 (18h<h<=42h) at the station's {GRID_RESOLUTION_DEG}-deg cell. "
            f"FALLBACK (NOT identical inputs — shorter lead-time distribution shift vs training): Query "
            f"{LIVE_FORECAST_ENDPOINT}?models={FORECAST_MODEL}&timezone=UTC&past_hours=6&forecast_days=3."
        ),
    }


def _metar_col(name: str, dtype: str, unit: str, definition: str, location_role: str) -> dict:
    return {
        "name": name,
        "dtype": dtype,
        "unit": unit,
        "definition": definition,
        "source": "Weather V1 historical IEM ASOS/METAR observations (13 airports, <=30 km, point_eligible stations only)",
        "missing_value_convention": (
            "0 or 1 always populated for *_metar_available; NULL for all other METAR columns when no eligible "
            "observation exists in [t_pred - 90m, t_pred - Delta] or station is not point_eligible (WLA/CKLA/SHGN). "
            "For CAVOK, visibility_m is NULL while cavok_flag=1 and vis_below_1km_flag=0."
        ),
        "forecast_timing_assumption": "not_applicable",
        "metar_latency_assumption": (
            "Sensitivity variants Delta in {0, 30 (primary), 60} minutes with fixed 90-minute maximum age: "
            "t_pred - 90m <= observation_time <= t_pred - Delta. Evaluated at t_pred for both current and "
            "destination stations (never at future ETA). Latency assumptions are sensitivity experiments, not proof of receipt time."
        ),
        "feature_group": f"METAR_{location_role.upper()}",
        "experiment_introduced_at": "W5 (primary Delta=30m) / W6 (latency sensitivity 0m/30m/60m)",
        "role": "predictor",
        "live_inference_method": (
            "Query live NOAA Aviation Weather / IEM METAR feed for nearest reporting airport within 30 km "
            "at prediction time t_pred, accepting only reports already received with observation age <= 90 min."
        ),
    }


def build_contract() -> dict:
    t_pred_timing = (
        "Valid hour = floor_hour(t_pred_utc); vintage k=1 (_previous_day1, nominal forecast time = valid_time - 24h <= t_pred - 6h). "
        "Assumed nominal offset; Open-Meteo Previous Runs does not expose per-value historical publication timestamps."
    )
    trend_timing = (
        "Difference between archived _previous_day1 forecast at floor_hour(t_pred_utc) and floor_hour(t_pred_utc) - 3h. "
        "Represents archived forecast trend, not observed atmospheric change."
    )
    eta_timing = (
        "Valid hour = floor_hour(baseline_eta_utc) where baseline_eta = max(t_pred, dest_scheduled_arrival + current_delay_min). "
        "Vintage k = max(1, ceil((h + 6)/24)) with h = (t_valid - t_pred) in exact microseconds: "
        "h <= 18h uses _previous_day1 (k=1), 18h < h <= 42h uses _previous_day2 (k=2), h > 42h is NULL. "
        "Guarantees nominal_forecast_time = t_valid - 24*k <= t_pred - 6h."
    )
    route_timing = (
        "Route stops derived strictly from pre-winter November 2025 NTES Public Timetable (indianrailways-gtfs.tar.gz). "
        "For intermediate stop i between current and destination: expected_arrival_i = max(t_pred, scheduled_arrival_i + current_delay_min). "
        "Same point-in-time vintage selection k in {1, 2} enforcing nominal_forecast_time <= t_pred - 6h."
    )

    forecast_predictors = [
        # Group A: Current station at prediction time (W2)
        _forecast_col("curr_temp_2m_c", "float32", "degC", "Archived 2m air temperature forecast at current station at floor_hour(t_pred_utc)", "Group_A_Current_At_Tpred", "W2", t_pred_timing),
        _forecast_col("curr_dew_point_2m_c", "float32", "degC", "Archived 2m dew point temperature forecast at current station at floor_hour(t_pred_utc)", "Group_A_Current_At_Tpred", "W2", t_pred_timing),
        _forecast_col("curr_dewpoint_depression_c", "float32", "degC", "curr_temp_2m_c - curr_dew_point_2m_c at current station", "Group_A_Current_At_Tpred", "W2", t_pred_timing),
        _forecast_col("curr_relative_humidity_2m_pct", "float32", "%", "Archived 2m relative humidity forecast at current station", "Group_A_Current_At_Tpred", "W2", t_pred_timing),
        _forecast_col("curr_wind_speed_10m_kmh", "float32", "km/h", "Archived 10m wind speed forecast at current station", "Group_A_Current_At_Tpred", "W2", t_pred_timing),
        _forecast_col("curr_precipitation_mm", "float32", "mm", "Archived hourly precipitation forecast at current station", "Group_A_Current_At_Tpred", "W2", t_pred_timing),
        _forecast_col("curr_cloud_cover_pct", "float32", "%", "Archived total cloud cover forecast at current station", "Group_A_Current_At_Tpred", "W2", t_pred_timing),
        _forecast_col("curr_weather_code", "int16 (nullable)", "WMO code", "Archived WMO weather interpretation code forecast at current station", "Group_A_Current_At_Tpred", "W2", t_pred_timing),
        _forecast_col("curr_fog_wmo_flag", "int8 (nullable)", "binary {0,1}", "1 if curr_weather_code in {45, 48}, 0 if non-null and not fog code, NULL if missing", "Group_A_Current_At_Tpred", "W2", t_pred_timing),
        # Group B: Current station 3h forecast trends (W2)
        _forecast_col("curr_temp_trend_3h_c", "float32", "degC", "3-hour archived forecast temperature change: T(t) - T(t-3h) at current station", "Group_B_Current_Trend_3h", "W2", trend_timing),
        _forecast_col("curr_rh_trend_3h_pct", "float32", "pct points", "3-hour archived forecast relative humidity change: RH(t) - RH(t-3h) at current station", "Group_B_Current_Trend_3h", "W2", trend_timing),
        _forecast_col("curr_dpd_trend_3h_c", "float32", "degC", "3-hour archived forecast dew-point depression change: DPD(t) - DPD(t-3h) at current station", "Group_B_Current_Trend_3h", "W2", trend_timing),
        # Group C: Destination station at prediction time (W3)
        _forecast_col("dest_now_temp_2m_c", "float32", "degC", "Archived 2m temperature forecast at destination station at floor_hour(t_pred_utc)", "Group_C_Dest_At_Tpred", "W3", t_pred_timing),
        _forecast_col("dest_now_dew_point_2m_c", "float32", "degC", "Archived 2m dew point forecast at destination station at floor_hour(t_pred_utc)", "Group_C_Dest_At_Tpred", "W3", t_pred_timing),
        _forecast_col("dest_now_dewpoint_depression_c", "float32", "degC", "dest_now_temp_2m_c - dest_now_dew_point_2m_c", "Group_C_Dest_At_Tpred", "W3", t_pred_timing),
        _forecast_col("dest_now_relative_humidity_2m_pct", "float32", "%", "Archived 2m relative humidity forecast at destination station at prediction time", "Group_C_Dest_At_Tpred", "W3", t_pred_timing),
        _forecast_col("dest_now_wind_speed_10m_kmh", "float32", "km/h", "Archived 10m wind speed forecast at destination station at prediction time", "Group_C_Dest_At_Tpred", "W3", t_pred_timing),
        _forecast_col("dest_now_precipitation_mm", "float32", "mm", "Archived hourly precipitation forecast at destination station at prediction time", "Group_C_Dest_At_Tpred", "W3", t_pred_timing),
        _forecast_col("dest_now_cloud_cover_pct", "float32", "%", "Archived cloud cover forecast at destination station at prediction time", "Group_C_Dest_At_Tpred", "W3", t_pred_timing),
        _forecast_col("dest_now_weather_code", "int16 (nullable)", "WMO code", "Archived WMO weather code at destination station at prediction time", "Group_C_Dest_At_Tpred", "W3", t_pred_timing),
        _forecast_col("dest_now_fog_wmo_flag", "int8 (nullable)", "binary {0,1}", "1 if dest_now_weather_code in {45, 48}, 0 otherwise, NULL if missing", "Group_C_Dest_At_Tpred", "W3", t_pred_timing),
        # Group D: Destination station at baseline ETA (W3)
        _forecast_col("dest_eta_temp_2m_c", "float32", "degC", "Archived 2m temperature forecast at destination station at floor_hour(baseline_eta_utc)", "Group_D_Dest_At_ETA", "W3", eta_timing),
        _forecast_col("dest_eta_dew_point_2m_c", "float32", "degC", "Archived 2m dew point forecast at destination station at floor_hour(baseline_eta_utc)", "Group_D_Dest_At_ETA", "W3", eta_timing),
        _forecast_col("dest_eta_dewpoint_depression_c", "float32", "degC", "dest_eta_temp_2m_c - dest_eta_dew_point_2m_c", "Group_D_Dest_At_ETA", "W3", eta_timing),
        _forecast_col("dest_eta_relative_humidity_2m_pct", "float32", "%", "Archived 2m relative humidity forecast at destination station at baseline ETA", "Group_D_Dest_At_ETA", "W3", eta_timing),
        _forecast_col("dest_eta_wind_speed_10m_kmh", "float32", "km/h", "Archived 10m wind speed forecast at destination station at baseline ETA", "Group_D_Dest_At_ETA", "W3", eta_timing),
        _forecast_col("dest_eta_precipitation_mm", "float32", "mm", "Archived hourly precipitation forecast at destination station at baseline ETA", "Group_D_Dest_At_ETA", "W3", eta_timing),
        _forecast_col("dest_eta_cloud_cover_pct", "float32", "%", "Archived cloud cover forecast at destination station at baseline ETA", "Group_D_Dest_At_ETA", "W3", eta_timing),
        _forecast_col("dest_eta_weather_code", "int16 (nullable)", "WMO code", "Archived WMO weather code at destination station at baseline ETA", "Group_D_Dest_At_ETA", "W3", eta_timing),
        _forecast_col("dest_eta_fog_wmo_flag", "int8 (nullable)", "binary {0,1}", "1 if dest_eta_weather_code in {45, 48}, 0 otherwise, NULL if missing", "Group_D_Dest_At_ETA", "W3", eta_timing),
        # Group E: Derived atmospheric & experimental potential-fog indicators
        _forecast_col("curr_potential_fog_flag", "int8 (nullable)", "binary {0,1}", f"Provisional experimental potential-fog indicator at current station: DPD < {POTENTIAL_FOG_MAX_DPD_C}C & RH > {POTENTIAL_FOG_MIN_RH_PCT}% & wind < {POTENTIAL_FOG_MAX_WIND_KMH} km/h. Not confirmed fog.", "Group_E_Derived_Current", "W2", t_pred_timing),
        _forecast_col("dest_now_potential_fog_flag", "int8 (nullable)", "binary {0,1}", "Provisional experimental potential-fog indicator at destination at prediction time. Not confirmed fog.", "Group_E_Derived_Endpoints", "W3", t_pred_timing),
        _forecast_col("dest_eta_potential_fog_flag", "int8 (nullable)", "binary {0,1}", "Provisional experimental potential-fog indicator at destination at baseline ETA. Not confirmed fog.", "Group_E_Derived_Endpoints", "W3", eta_timing),
        _forecast_col("endpoints_min_dewpoint_depression_c", "float32", "degC", "Minimum dew-point depression across {curr_tpred, dest_tpred, dest_eta}; NULL if any endpoint is missing", "Group_E_Derived_Endpoints", "W3", eta_timing),
        _forecast_col("endpoints_max_relative_humidity_pct", "float32", "%", "Maximum relative humidity across {curr_tpred, dest_tpred, dest_eta}; NULL if any endpoint is missing", "Group_E_Derived_Endpoints", "W3", eta_timing),
        _forecast_col("endpoints_min_wind_speed_kmh", "float32", "km/h", "Minimum 10m wind speed across {curr_tpred, dest_tpred, dest_eta}; NULL if any endpoint is missing", "Group_E_Derived_Endpoints", "W3", eta_timing),
        _forecast_col("endpoints_any_potential_fog_flag", "int8 (nullable)", "binary {0,1}", "Three-valued OR of potential_fog_flag across {curr_tpred, dest_tpred, dest_eta}: 1 if any=1, 0 iff all three=0, else NULL", "Group_E_Derived_Endpoints", "W3", eta_timing),
        _forecast_col("endpoints_any_wmo_fog_flag", "int8 (nullable)", "binary {0,1}", "Three-valued OR of fog_wmo_flag across {curr_tpred, dest_tpred, dest_eta}: 1 if any=1, 0 iff all three=0, else NULL", "Group_E_Derived_Endpoints", "W3", eta_timing),
    ]

    route_missing = (
        "NULL when train/segment is absent from Nov 2025 NTES PTT, segment duration differs from PTT by >60 min, "
        "current and destination are adjacent stops (0 intermediate stops), or midpoint/all intermediate stops lack a resolved V1 grid cell."
    )
    route_predictors = [
        # Group R1: Single midpoint intermediate station
        _forecast_col("route_mid_temp_2m_c", "float32", "degC", "Archived 2m temperature forecast at midpoint intermediate railway station at expected arrival", "Group_R1_Route_Midpoint", "W4", route_timing, route_missing),
        _forecast_col("route_mid_dew_point_2m_c", "float32", "degC", "Archived 2m dew point forecast at midpoint intermediate station at expected arrival", "Group_R1_Route_Midpoint", "W4", route_timing, route_missing),
        _forecast_col("route_mid_dewpoint_depression_c", "float32", "degC", "route_mid_temp_2m_c - route_mid_dew_point_2m_c at midpoint intermediate station", "Group_R1_Route_Midpoint", "W4", route_timing, route_missing),
        _forecast_col("route_mid_relative_humidity_2m_pct", "float32", "%", "Archived 2m relative humidity forecast at midpoint intermediate station", "Group_R1_Route_Midpoint", "W4", route_timing, route_missing),
        _forecast_col("route_mid_wind_speed_10m_kmh", "float32", "km/h", "Archived 10m wind speed forecast at midpoint intermediate station", "Group_R1_Route_Midpoint", "W4", route_timing, route_missing),
        _forecast_col("route_mid_precipitation_mm", "float32", "mm", "Archived precipitation forecast at midpoint intermediate station", "Group_R1_Route_Midpoint", "W4", route_timing, route_missing),
        _forecast_col("route_mid_cloud_cover_pct", "float32", "%", "Archived cloud cover forecast at midpoint intermediate station", "Group_R1_Route_Midpoint", "W4", route_timing, route_missing),
        _forecast_col("route_mid_weather_code", "int16 (nullable)", "WMO code", "Archived WMO weather code at midpoint intermediate station", "Group_R1_Route_Midpoint", "W4", route_timing, route_missing),
        _forecast_col("route_mid_fog_wmo_flag", "int8 (nullable)", "binary {0,1}", "1 if route_mid_weather_code in {45, 48}, 0 otherwise, NULL if missing", "Group_R1_Route_Midpoint", "W4", route_timing, route_missing),
        _forecast_col("route_mid_potential_fog_flag", "int8 (nullable)", "binary {0,1}", "Provisional experimental potential-fog indicator at midpoint intermediate station", "Group_R1_Route_Midpoint", "W4", route_timing, route_missing),
        # Group R2: Multi-point remaining route aggregates (optional selectable subgroup)
        _forecast_col("route_max_humidity", "float32", "%", "Maximum 2m relative humidity across all resolved ordered intermediate stops along remaining route", "Group_R2_Route_MultiPoint", "W4 (optional subgroup)", route_timing, route_missing),
        _forecast_col("route_min_dewpoint_depression", "float32", "degC", "Minimum dew-point depression across all resolved ordered intermediate stops along remaining route", "Group_R2_Route_MultiPoint", "W4 (optional subgroup)", route_timing, route_missing),
        _forecast_col("route_min_wind_speed", "float32", "km/h", "Minimum 10m wind speed across all resolved ordered intermediate stops along remaining route", "Group_R2_Route_MultiPoint", "W4 (optional subgroup)", route_timing, route_missing),
        _forecast_col("route_fog_fraction", "float32", "fraction [0,1]", "Equal-weight fraction of resolved intermediate stops meeting provisional potential-fog criteria (DPD<2C, RH>90%, wind<10km/h)", "Group_R2_Route_MultiPoint", "W4 (optional subgroup)", route_timing, route_missing),
        _forecast_col("route_max_consecutive_fog_points", "int16 (nullable)", "stop count", "Maximum consecutive ordered intermediate stops meeting provisional potential-fog criteria (unresolved stops break streaks)", "Group_R2_Route_MultiPoint", "W4 (optional subgroup)", route_timing, route_missing),
        _forecast_col("route_wmo_fog_fraction", "float32", "fraction [0,1]", "Equal-weight fraction of resolved intermediate stops with WMO weather code 45 or 48", "Group_R2_Route_MultiPoint", "W4 (optional subgroup)", route_timing, route_missing),
        _forecast_col("route_max_consecutive_wmo_fog_points", "int16 (nullable)", "stop count", "Maximum consecutive ordered intermediate stops with WMO weather code 45 or 48 (unresolved stops break streaks)", "Group_R2_Route_MultiPoint", "W4 (optional subgroup)", route_timing, route_missing),
        _forecast_col("route_weather_coverage", "float32", "fraction [0,1]", "Fraction of total ordered intermediate stops on Nov 2025 PTT segment that resolved to a valid V1 forecast cell", "Group_R2_Route_MultiPoint", "W4 (optional subgroup)", route_timing, route_missing),
    ]

    metar_predictors = []
    for prefix, loc_label in [("curr", "current"), ("dest", "destination")]:
        metar_predictors.extend([
            _metar_col(f"{prefix}_metar_available", "int8", "binary {0,1}", f"1 if an eligible airport METAR observation within {METAR_MAX_DISTANCE_KM} km exists in [t_pred - {METAR_MAX_AGE_MINUTES}m, t_pred - Delta] for {loc_label} station, else 0", loc_label),
            _metar_col(f"{prefix}_metar_visibility_m", "float32", "metres", f"Numeric horizontal visibility in metres from nearest eligible airport METAR for {loc_label} station (0=below 50m; 9999=>=10,000m; NULL when CAVOK or unavailable)", loc_label),
            _metar_col(f"{prefix}_metar_cavok_flag", "int8 (nullable)", "binary {0,1}", f"1 if matched METAR reports CAVOK (>=10,000m visibility), 0 if matched non-CAVOK, NULL if unavailable", loc_label),
            _metar_col(f"{prefix}_metar_vis_below_1km_flag", "int8 (nullable)", "binary {0,1}", f"1 if matched METAR visibility < 1000m, 0 if >= 1000m or CAVOK, NULL if unavailable or unparsed", loc_label),
            _metar_col(f"{prefix}_metar_obs_age_min", "float32", "minutes", f"Actual observation age (t_pred_utc - observation_time_utc) in minutes, strictly within [Delta, {METAR_MAX_AGE_MINUTES}]", loc_label),
            _metar_col(f"{prefix}_metar_airport_distance_km", "float32", "km", f"Haversine distance in km between {loc_label} railway station and matched reporting airport (<= {METAR_MAX_DISTANCE_KM} km)", loc_label),
            _metar_col(f"{prefix}_metar_fg_flag", "int8 (nullable)", "binary {0,1}", f"1 if matched METAR wxcodes reports fog (FG, MIFG, BCFG, PRFG, FZFG, VCFG), 0 if matched without FG, NULL if unavailable", loc_label),
            _metar_col(f"{prefix}_metar_br_flag", "int8 (nullable)", "binary {0,1}", f"1 if matched METAR wxcodes reports mist (BR), 0 if matched without BR, NULL if unavailable", loc_label),
            _metar_col(f"{prefix}_metar_hz_flag", "int8 (nullable)", "binary {0,1}", f"1 if matched METAR wxcodes reports haze (HZ), 0 if matched without HZ, NULL if unavailable", loc_label),
        ])

    contract = {
        "schema_version": "weather_v2.0",
        "release_name": "weather_v2_forecasts_20261219",
        "join_key": {
            "name": "sample_id",
            "dtype": "int64",
            "role": "identifier_only",
            "rule": "Join key only — never a model predictor. Exact 1:1 preservation of permitted train (3,108,366) and validation (1,518,787) context sample_ids.",
        },
        "approved_railway_features_unchanged": [
            "train_no",
            "train_type_normalized",
            "current_station_code",
            "destination_station_code",
            "current_delay_min",
            "scheduled_segment_duration_min",
            "current_zone",
            "destination_zone",
        ],
        "prohibited_from_ml_predictors": [
            "sample_id",
            "All tables under output/audit/ (raw timestamps, cell_ids, airport ICAO codes, observation_ids, vintage k, safety margins, nominal forecast times, match status strings)",
            "Any ERA5 retrospective reanalysis values (excluded; no W7 experiment)",
            "Any target table columns or post-prediction actuals",
            "Any sealed test or boundary_quarantine records (never read or generated)",
        ],
        "data_sources": {
            "archived_forecasts": {
                "endpoint": PREVIOUS_RUNS_ENDPOINT,
                "model": FORECAST_MODEL,
                "grid_resolution_deg": GRID_RESOLUTION_DEG,
                "window_utc": [ACQUISITION_START_DATE, ACQUISITION_END_DATE],
                "offsets_collected": ["_previous_day1 (nominal 24h)", "_previous_day2 (nominal 48h)"],
                "safety_margin_hours": SAFETY_MARGIN_HOURS,
                "timing_caveat": (
                    "Archived forecast features under explicit nominal lead-time assumptions. "
                    "Open-Meteo Previous Runs does not expose independently verified per-value historical publication timestamps."
                ),
                "live_inference_policy": {
                    "preferred_endpoint": PREVIOUS_RUNS_ENDPOINT,
                    "preferred_request": (
                        f"{PREVIOUS_RUNS_ENDPOINT}?latitude=<cell_lat>&longitude=<cell_lon>"
                        f"&models={FORECAST_MODEL}&timezone=UTC&temperature_unit=celsius"
                        f"&wind_speed_unit=kmh&precipitation_unit=mm&past_days=1&forecast_days=3"
                        "&hourly=<7_base_vars>_previous_day1,<7_base_vars>_previous_day2"
                    ),
                    "preferred_rationale": "Preserves the exact nominal 24h (_previous_day1) and 48h (_previous_day2) forecast offsets used during training.",
                    "live_future_hour_availability_verified": False,
                    "unverified_note": (
                        "Whether Open-Meteo Previous Runs populates _previous_day1 / _previous_day2 in real time "
                        "for future valid hours (t_valid > now) is UNVERIFIED and must be tested before live deployment."
                    ),
                    "fallback_ordinary_forecast_endpoint": LIVE_FORECAST_ENDPOINT,
                    "fallback_warning": (
                        "Using the latest ordinary Forecast API (api.open-meteo.com/v1/forecast) does NOT produce "
                        "identical inputs: it supplies shorter-lead (0-18h) runs with different forecast error variance "
                        "and introduces train-serving lead-time shift."
                    ),
                },
            },
            "airport_metar": {
                "source": "Weather V1 output/observations.parquet (Iowa Environmental Mesonet ASOS archive, 13 reporting airports, 17,345 reports)",
                "latency_variants_min": list(METAR_LATENCY_DELTAS_MIN),
                "primary_latency_min": 30,
                "max_observation_age_min": METAR_MAX_AGE_MINUTES,
                "max_airport_distance_km": METAR_MAX_DISTANCE_KM,
                "timing_caveat": (
                    "IEM records observation valid time, not historical dissemination receipt time. "
                    "Delta=0m/30m/60m are latency sensitivity experiments, not proof of receipt timestamps."
                ),
            },
            "static_route_timetable": {
                "source": "Pre-winter November 2025 NTES Public Timetable snapshot (Fog_Mode_Expanded/Expanded/inputs/indianrailways-gtfs.tar.gz)",
                "duration_guard_min": 60.0,
            },
        },
        "experiment_feature_matrix": {
            "W0": {"description": "Railway-only baseline (8 approved V2.2 railway features)", "weather_tables": [], "weather_groups": []},
            "W1": {"description": "W0 + calendar features (outside Weather V2 scope)", "weather_tables": [], "weather_groups": []},
            "W2": {
                "description": "W1 + current-station atmospheric forecasts",
                "weather_tables": ["output/forecast_features/{split}/"],
                "weather_groups": ["Group_A_Current_At_Tpred", "Group_B_Current_Trend_3h", "Group_E_Derived_Current"],
                "columns": [c["name"] for c in forecast_predictors if c["experiment_introduced_at"] == "W2"],
            },
            "W3": {
                "description": "W2 + destination atmospheric forecasts (at t_pred and baseline ETA) + endpoint summaries",
                "weather_tables": ["output/forecast_features/{split}/"],
                "weather_groups": [
                    "Group_A_Current_At_Tpred", "Group_B_Current_Trend_3h", "Group_E_Derived_Current",
                    "Group_C_Dest_At_Tpred", "Group_D_Dest_At_ETA", "Group_E_Derived_Endpoints",
                ],
                "columns": [c["name"] for c in forecast_predictors],
            },
            "W4": {
                "description": "W3 + route weather along remaining railway journey (R1 midpoint alone or R1+R2 multi-point)",
                "weather_tables": ["output/forecast_features/{split}/", "output/route_features/{split}/"],
                "weather_groups": [
                    "Group_A_Current_At_Tpred", "Group_B_Current_Trend_3h", "Group_E_Derived_Current",
                    "Group_C_Dest_At_Tpred", "Group_D_Dest_At_ETA", "Group_E_Derived_Endpoints",
                    "Group_R1_Route_Midpoint", "Group_R2_Route_MultiPoint",
                ],
                "midpoint_only_columns": [c["name"] for c in route_predictors if c["feature_group"] == "Group_R1_Route_Midpoint"],
                "multipoint_columns": [c["name"] for c in route_predictors if c["feature_group"] == "Group_R2_Route_MultiPoint"],
            },
            "W5": {
                "description": "W4 + lagged METAR observations (primary Delta=30m)",
                "weather_tables": [
                    "output/forecast_features/{split}/",
                    "output/route_features/{split}/",
                    "output/metar_delta_30m/{split}/",
                ],
                "columns": [c["name"] for c in metar_predictors],
            },
            "W6": {
                "description": "METAR latency sensitivity across Delta=0m, 30m, 60m",
                "weather_tables": [
                    "output/metar_delta_0m/{split}/",
                    "output/metar_delta_30m/{split}/",
                    "output/metar_delta_60m/{split}/",
                ],
                "columns": [c["name"] for c in metar_predictors],
            },
        },
        "tables": {
            "output/forecast_features/{split}/*.parquet": {
                "join_key": "sample_id",
                "predictor_count": len(forecast_predictors),
                "columns": forecast_predictors,
            },
            "output/route_features/{split}/*.parquet": {
                "join_key": "sample_id",
                "predictor_count": len(route_predictors),
                "columns": route_predictors,
            },
            "output/metar_delta_{0,30,60}m/{split}/*.parquet": {
                "join_key": "sample_id",
                "predictor_count": len(metar_predictors),
                "columns": metar_predictors,
            },
            "output/audit/forecast_audit/{split}/*.parquet": {
                "role": "audit_only",
                "never_ml_predictor": True,
                "columns": [
                    "sample_id", "t_pred_utc", "baseline_eta_utc", "curr_cell_id", "dest_cell_id",
                    "curr_valid_time_utc", "curr_vintage_k", "curr_nominal_forecast_time_utc", "curr_safety_margin_h",
                    "curr_lag3h_valid_time_utc", "curr_lag3h_vintage_k", "curr_lag3h_nominal_forecast_time_utc",
                    "dest_now_valid_time_utc", "dest_now_vintage_k", "dest_now_nominal_forecast_time_utc", "dest_now_safety_margin_h",
                    "dest_eta_valid_time_utc", "dest_eta_horizon_h", "dest_eta_vintage_k", "dest_eta_nominal_forecast_time_utc", "dest_eta_safety_margin_h",
                    "forecast_model",
                ],
            },
            "output/audit/route_audit/{split}/*.parquet": {
                "role": "audit_only",
                "never_ml_predictor": True,
                "columns": [
                    "sample_id", "route_match_status", "route_n_intermediate_stops", "route_n_resolved_stops",
                    "route_mid_station_code", "route_mid_station_key", "route_mid_cell_id",
                    "route_mid_expected_arrival_utc", "route_mid_valid_time_utc", "route_mid_horizon_h",
                    "route_mid_vintage_k", "route_mid_nominal_forecast_time_utc", "route_mid_safety_margin_h",
                    "route_agg_min_safety_margin_h", "forecast_model",
                ],
            },
            "output/audit/metar_audit_delta_{0,30,60}m/{split}/*.parquet": {
                "role": "audit_only",
                "never_ml_predictor": True,
                "columns": [
                    "sample_id", "t_pred_utc",
                    "curr_metar_airport_code", "curr_metar_observation_id", "curr_metar_obs_time_utc",
                    "curr_metar_visibility_flag", "curr_metar_wxcodes",
                    "dest_metar_airport_code", "dest_metar_observation_id", "dest_metar_obs_time_utc",
                    "dest_metar_visibility_flag", "dest_metar_wxcodes",
                ],
            },
        },
    }
    return contract


def main() -> None:
    contract = build_contract()
    out_path = OUTPUT_DIR / "feature_contract_v2.json"
    out_path.write_text(json.dumps(contract, indent=2), encoding="utf-8")
    print(
        f"Wrote {out_path} "
        f"(forecast={contract['tables']['output/forecast_features/{split}/*.parquet']['predictor_count']}, "
        f"route={contract['tables']['output/route_features/{split}/*.parquet']['predictor_count']}, "
        f"metar={contract['tables']['output/metar_delta_{0,30,60}m/{split}/*.parquet']['predictor_count']} predictors)"
    )


if __name__ == "__main__":
    main()
