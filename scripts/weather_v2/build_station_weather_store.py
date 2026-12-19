"""Build V2.2 station crosswalk, required 0.125-deg cell registry, and static Nov 2025 PTT store.

Reads strictly from:
- Permitted train & validation context directories (read-only)
- V2.2/Release/review/weather_crosswalk.csv (station alias mappings)
- Weather V1 static output/station_crosswalk.csv and output/observations.parquet (read-only)
- Pre-winter Nov 2025 NTES PTT archive indianrailways-gtfs.tar.gz (read-only)

Never reads test/, boundary_quarantine/, or targets/.
"""
from __future__ import annotations

import hashlib
import json
import math
import tarfile
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from config import (
    ACQUISITION_END_DATE,
    ACQUISITION_START_DATE,
    CORRIDOR_12004_STATIONS,
    EXPLICITLY_UNRESOLVED_STATIONS,
    GRID_RESOLUTION_DEG,
    METAR_MAX_DISTANCE_KM,
    NOV2025_NTES_PTT_TAR,
    OUTPUT_DIR,
    PERMITTED_SPLITS,
    REPO_ROOT,
    REQUIRED_CONTEXT_COLUMNS,
    V22_COLUMN_POLICY_JSON,
    V22_WEATHER_CROSSWALK_CSV,
    WEATHER_V1_ROOT,
    format_cell_id,
    get_permitted_context_files,
    require_weather_v1_file,
    snap_to_grid,
)


def haversine_km(lat1: float, lon1: float, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    r = 6371.0
    p1 = math.radians(lat1)
    p2 = np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def load_v22_aliases() -> dict[str, str]:
    """Load authoritative V2.2 station_code -> station_key mappings from weather_crosswalk.csv."""
    xw = pd.read_csv(V22_WEATHER_CROSSWALK_CSV, dtype=str, keep_default_na=False)
    aliases = dict(zip(xw["station_code"].str.strip(), xw["station_key"].str.strip()))
    # MSKT -> KTHU is also declared in V2.2/Release/code/lookup.py; include if not present
    aliases.setdefault("MSKT", "KTHU")
    return aliases


def _hhmm_day_to_min(hhmm: object, day_cnt: object) -> float | None:
    if hhmm is None or day_cnt is None:
        return None
    text = str(hhmm).strip()
    if ":" not in text:
        return None
    parts = text.split(":")
    try:
        h, m = int(parts[0]), int(parts[1])
        d = int(day_cnt)
    except ValueError:
        return None
    return float((d - 1) * 1440 + h * 60 + m)


def inspect_permitted_context() -> tuple[dict, pd.DataFrame, set[str]]:
    """Audit permitted train & validation context schemas, time bounds, and unique stations."""
    con = duckdb.connect()
    policy = json.loads(V22_COLUMN_POLICY_JSON.read_text(encoding="utf-8"))
    policy_cols = list(policy["tables"]["prediction_context.parquet"].keys())

    audit = {
        "policy_expected_columns": policy_cols,
        "policy_column_count": len(policy_cols),
        "splits": {},
    }

    station_rows = []
    trains_seen: set[str] = set()

    for split in PERMITTED_SPLITS:
        files = get_permitted_context_files(split)
        file_list = [str(f) for f in files]
        first_schema = con.execute(
            f"DESCRIBE SELECT * FROM read_parquet('{file_list[0]}')"
        ).df()
        actual_cols = first_schema["column_name"].tolist()
        missing_req = [c for c in REQUIRED_CONTEXT_COLUMNS if c not in actual_cols]
        if missing_req:
            raise ValueError(f"Split {split} missing required context columns: {missing_req}")
        missing_vs_policy = [c for c in policy_cols if c not in actual_cols]

        stats = con.execute(
            """
            WITH base AS (
                SELECT
                    sample_id,
                    journey_id,
                    train_no,
                    prediction_timestamp_ist,
                    destination_scheduled_arrival_ist,
                    current_delay_min,
                    GREATEST(
                        prediction_timestamp_ist,
                        destination_scheduled_arrival_ist
                            + CAST(ROUND(current_delay_min * 60.0) AS BIGINT) * INTERVAL 1 SECOND
                    ) AS baseline_eta
                FROM read_parquet($1)
            )
            SELECT
                COUNT(*) AS n_rows,
                COUNT(DISTINCT sample_id) AS n_unique_sample_ids,
                COUNT(DISTINCT journey_id) AS n_journeys,
                COUNT(DISTINCT train_no) AS n_trains,
                MIN(prediction_timestamp_ist AT TIME ZONE 'UTC') AS min_pred_utc,
                MAX(prediction_timestamp_ist AT TIME ZONE 'UTC') AS max_pred_utc,
                MIN(baseline_eta AT TIME ZONE 'UTC') AS min_eta_utc,
                MAX(baseline_eta AT TIME ZONE 'UTC') AS max_eta_utc,
                MAX(EXTRACT(EPOCH FROM (baseline_eta - prediction_timestamp_ist)) / 3600.0) AS max_horizon_h
            FROM base
            """,
            [file_list],
        ).df().iloc[0]

        audit["splits"][split] = {
            "n_files": len(files),
            "actual_column_count": len(actual_cols),
            "actual_columns": actual_cols,
            "missing_vs_column_policy": missing_vs_policy,
            "n_rows": int(stats["n_rows"]),
            "n_unique_sample_ids": int(stats["n_unique_sample_ids"]),
            "n_journeys": int(stats["n_journeys"]),
            "n_trains": int(stats["n_trains"]),
            "min_pred_utc": str(pd.Timestamp(stats["min_pred_utc"]).tz_localize("UTC")),
            "max_pred_utc": str(pd.Timestamp(stats["max_pred_utc"]).tz_localize("UTC")),
            "min_eta_utc": str(pd.Timestamp(stats["min_eta_utc"]).tz_localize("UTC")),
            "max_eta_utc": str(pd.Timestamp(stats["max_eta_utc"]).tz_localize("UTC")),
            "max_horizon_hours": float(stats["max_horizon_h"]),
        }

        curr_df = con.execute(
            f"""
            SELECT current_station_code AS station_code, COUNT(*) AS n_{split}_curr
            FROM read_parquet($1) GROUP BY 1
            """,
            [file_list],
        ).df()
        dest_df = con.execute(
            f"""
            SELECT destination_station_code AS station_code, COUNT(*) AS n_{split}_dest
            FROM read_parquet($1) GROUP BY 1
            """,
            [file_list],
        ).df()
        station_rows.append(curr_df)
        station_rows.append(dest_df)

        t_df = con.execute(
            "SELECT DISTINCT train_no FROM read_parquet($1)", [file_list]
        ).df()
        trains_seen.update(t_df["train_no"].astype(str).tolist())

    # Merge station counts across splits and roles
    merged = station_rows[0]
    for df in station_rows[1:]:
        merged = merged.merge(df, on="station_code", how="outer")
    for col in merged.columns:
        if col != "station_code":
            merged[col] = merged[col].fillna(0).astype("int64")

    # Verify acquisition window covers min_pred_utc - 3h through max_eta_utc
    min_req = min(
        pd.Timestamp(audit["splits"][s]["min_pred_utc"]) - pd.Timedelta(hours=3)
        for s in PERMITTED_SPLITS
    ).floor("h")
    max_req = max(
        pd.Timestamp(audit["splits"][s]["max_eta_utc"]) for s in PERMITTED_SPLITS
    ).floor("h")
    win_start = pd.Timestamp(ACQUISITION_START_DATE, tz="UTC")
    win_end = pd.Timestamp(ACQUISITION_END_DATE, tz="UTC") + pd.Timedelta(hours=23)
    assert win_start <= min_req, f"Acquisition start {win_start} after min required {min_req}"
    assert win_end >= max_req, f"Acquisition end {win_end} before max required {max_req}"
    audit["required_weather_window"] = {
        "min_required_valid_hour_utc": str(min_req),
        "max_required_valid_hour_utc": str(max_req),
        "acquisition_start_utc": str(win_start),
        "acquisition_end_utc": str(win_end),
    }
    return audit, merged, trains_seen


def extract_nov2025_ptt_routes(needed_trains: set[str], aliases: dict[str, str]) -> pd.DataFrame:
    """Parse pre-winter November 2025 NTES PTT routes for permitted train numbers."""
    rows: list[dict] = []
    with tarfile.open(NOV2025_NTES_PTT_TAR, "r:gz") as tf:
        for member in tf:
            if not (
                member.isfile()
                and "/cache-data/" in member.name
                and "/searches/" not in member.name
                and member.name.endswith(".json")
            ):
                continue
            train_no = Path(member.name).stem
            if train_no not in needed_trains:
                continue
            payload = json.load(tf.extractfile(member))
            prof = (payload.get("pd") or {}).get("trainServiceProfile") or {}
            ptt = prof.get("vTrainServiceSchedulePTT") or []
            if not ptt:
                continue
            valid_from = str(prof.get("validFrom") or "")
            valid_to = str(prof.get("validTo") or "")
            for idx, stop in enumerate(ptt):
                code = str(stop.get("station") or "").strip()
                if not code:
                    continue
                arr_min = _hhmm_day_to_min(
                    stop.get("pttArrivalTimeHHMM"), stop.get("pttArrivalDayCount")
                )
                dep_min = _hhmm_day_to_min(
                    stop.get("pttDepartureTimeHHMM"), stop.get("pttDepartureDayCount")
                )
                sched_min = arr_min if arr_min is not None else dep_min
                rows.append(
                    {
                        "train_no": train_no,
                        "stop_idx": int(idx),
                        "serial_number": int(stop.get("serialNumber") or (idx + 1)),
                        "station_code": code,
                        "station_key": aliases.get(code, code),
                        "arr_min": arr_min,
                        "dep_min": dep_min,
                        "sched_min": sched_min,
                        "distance_from_source_km": float(stop.get("distanceFromSource") or 0.0),
                        "valid_from": valid_from,
                        "valid_to": valid_to,
                    }
                )
    df = pd.DataFrame(rows)
    df = df.sort_values(["train_no", "stop_idx"]).reset_index(drop=True)
    return df


def build_station_crosswalk_and_cells(
    active_stations: pd.DataFrame,
    ptt_routes: pd.DataFrame,
    aliases: dict[str, str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build station_crosswalk_v22.csv, cell_registry_v2.csv, and airport_links_v22.csv."""
    v1_sc_path = require_weather_v1_file(Path("output") / "station_crosswalk.csv")
    v1_sc = pd.read_csv(v1_sc_path, dtype=str, keep_default_na=False)
    for c in ["point_lat", "point_lon", "grid_lat", "grid_lon"]:
        v1_sc[c] = pd.to_numeric(v1_sc[c], errors="coerce")
    v1_sc["grid_ok_bool"] = v1_sc["grid_ok"].eq("True")
    v1_sc["point_eligible_bool"] = v1_sc["point_eligible"].eq("True")
    v1_map = v1_sc.set_index("code")

    # Collect all intermediate stations appearing on permitted PTT segments
    ptt_station_codes = set(ptt_routes["station_code"].unique())

    # Union of all V1 directory stations + all active V2.2 context station codes (preserving raw codes)
    all_raw_codes = sorted(
        set(v1_sc["code"].tolist())
        | set(active_stations["station_code"].tolist())
        | set(aliases.keys())
    )
    active_idx = active_stations.set_index("station_code")

    rows: list[dict] = []
    for raw_code in all_raw_codes:
        station_key = aliases.get(raw_code, raw_code)
        is_alias = raw_code != station_key
        in_v1 = station_key in v1_map.index
        in_active_ctx = raw_code in active_idx.index
        in_ptt = (raw_code in ptt_station_codes) or (station_key in ptt_station_codes)

        tr_c = int(active_idx.at[raw_code, "n_train_curr"]) if in_active_ctx else 0
        tr_d = int(active_idx.at[raw_code, "n_train_dest"]) if in_active_ctx else 0
        va_c = int(active_idx.at[raw_code, "n_validation_curr"]) if in_active_ctx else 0
        va_d = int(active_idx.at[raw_code, "n_validation_dest"]) if in_active_ctx else 0

        if not in_v1 or raw_code in EXPLICITLY_UNRESOLVED_STATIONS or station_key in EXPLICITLY_UNRESOLVED_STATIONS:
            loc_status = (
                str(v1_map.at[station_key, "location_status"])
                if in_v1
                else "missing_from_v1_directory"
            )
            rows.append(
                {
                    "station_code": raw_code,
                    "station_key": station_key,
                    "is_v22_alias": is_alias,
                    "in_v1_directory": in_v1,
                    "active_in_train_val": in_active_ctx,
                    "used_in_ptt_routes": in_ptt,
                    "train_curr_samples": tr_c,
                    "train_dest_samples": tr_d,
                    "val_curr_samples": va_c,
                    "val_dest_samples": va_d,
                    "grid_ok": False,
                    "point_eligible": False,
                    "point_lat": np.nan,
                    "point_lon": np.nan,
                    "era5_grid_lat": np.nan,
                    "era5_grid_lon": np.nan,
                    "forecast_grid_lat": np.nan,
                    "forecast_grid_lon": np.nan,
                    "cell_id": "",
                    "coord_basis": "unresolved",
                    "location_status": loc_status,
                }
            )
            continue

        v1_row = v1_map.loc[station_key]
        grid_ok = bool(v1_row["grid_ok_bool"])
        point_elig = bool(v1_row["point_eligible_bool"])
        p_lat = float(v1_row["point_lat"]) if pd.notna(v1_row["point_lat"]) else np.nan
        p_lon = float(v1_row["point_lon"]) if pd.notna(v1_row["point_lon"]) else np.nan
        e_lat = float(v1_row["grid_lat"]) if pd.notna(v1_row["grid_lat"]) else np.nan
        e_lon = float(v1_row["grid_lon"]) if pd.notna(v1_row["grid_lon"]) else np.nan
        loc_status = str(v1_row["location_status"])

        if grid_ok and point_elig and pd.notna(p_lat) and pd.notna(p_lon):
            f_lat = snap_to_grid(p_lat, GRID_RESOLUTION_DEG)
            f_lon = snap_to_grid(p_lon, GRID_RESOLUTION_DEG)
            cell_id = format_cell_id(f_lat, f_lon)
            basis = "point_snapped_0.125deg"
        elif grid_ok and pd.notna(e_lat) and pd.notna(e_lon):
            # e.g. WLA: grid_agreement_only — never invent a point coordinate; use accepted grid cell
            f_lat = snap_to_grid(e_lat, GRID_RESOLUTION_DEG)
            f_lon = snap_to_grid(e_lon, GRID_RESOLUTION_DEG)
            cell_id = format_cell_id(f_lat, f_lon)
            basis = "grid_agreement_only_0.25deg"
        else:
            f_lat, f_lon, cell_id, basis = np.nan, np.nan, "", "unresolved"
            grid_ok = False

        rows.append(
            {
                "station_code": raw_code,
                "station_key": station_key,
                "is_v22_alias": is_alias,
                "in_v1_directory": True,
                "active_in_train_val": in_active_ctx,
                "used_in_ptt_routes": in_ptt,
                "train_curr_samples": tr_c,
                "train_dest_samples": tr_d,
                "val_curr_samples": va_c,
                "val_dest_samples": va_d,
                "grid_ok": grid_ok,
                "point_eligible": point_elig,
                "point_lat": p_lat,
                "point_lon": p_lon,
                "era5_grid_lat": e_lat,
                "era5_grid_lon": e_lon,
                "forecast_grid_lat": f_lat,
                "forecast_grid_lon": f_lon,
                "cell_id": cell_id,
                "coord_basis": basis,
                "location_status": loc_status,
            }
        )

    crosswalk = pd.DataFrame(rows)
    assert not crosswalk["station_code"].duplicated().any()
    assert crosswalk.loc[
        crosswalk["station_code"].isin(EXPLICITLY_UNRESOLVED_STATIONS), "cell_id"
    ].eq("").all()

    # Determine required forecast cells strictly from permitted train+val context + PTT intermediates
    required_stations = crosswalk[
        crosswalk["grid_ok"] & (crosswalk["active_in_train_val"] | crosswalk["used_in_ptt_routes"])
    ].copy()

    corridor_keys = {aliases.get(c, c) for c in CORRIDOR_12004_STATIONS}
    cell_groups = []
    for cell_id, grp in required_stations.groupby("cell_id", sort=True):
        f_lat = float(grp["forecast_grid_lat"].iloc[0])
        f_lon = float(grp["forecast_grid_lon"].iloc[0])
        total_mentions = int(
            grp["train_curr_samples"].sum()
            + grp["train_dest_samples"].sum()
            + grp["val_curr_samples"].sum()
            + grp["val_dest_samples"].sum()
        )
        is_12004 = bool(
            grp["station_code"].isin(CORRIDOR_12004_STATIONS).any()
            or grp["station_key"].isin(corridor_keys).any()
        )
        cell_groups.append(
            {
                "cell_id": cell_id,
                "requested_lat": f_lat,
                "requested_lon": f_lon,
                "priority_12004": is_12004,
                "n_stations": int(grp["station_key"].nunique()),
                "total_train_val_mentions": total_mentions,
                "sample_stations": ",".join(sorted(grp["station_code"].unique())[:8]),
            }
        )

    cell_reg = pd.DataFrame(cell_groups).sort_values(
        ["priority_12004", "total_train_val_mentions", "cell_id"],
        ascending=[False, False, True],
    ).reset_index(drop=True)
    cell_reg["priority_rank"] = np.arange(len(cell_reg), dtype="int64")

    # Build deterministic station_code -> eligible airport links (<= 30 km, point_eligible only)
    # Using exact Weather V1 historical reporting airports from observations.parquet
    obs = pd.read_parquet(require_weather_v1_file(Path("output") / "observations.parquet"))
    airports = obs[["station", "lat", "lon"]].drop_duplicates().sort_values("station")
    assert not airports["station"].duplicated().any(), "Airport coordinates must be unique per ICAO"

    elig_st = crosswalk[
        crosswalk["point_eligible"]
        & crosswalk["point_lat"].notna()
        & crosswalk["point_lon"].notna()
    ].reset_index(drop=True)

    link_rows: list[dict] = []
    st_lats = elig_st["point_lat"].to_numpy(dtype=float)
    st_lons = elig_st["point_lon"].to_numpy(dtype=float)
    for ap in airports.itertuples(index=False):
        km = haversine_km(float(ap.lat), float(ap.lon), st_lats, st_lons)
        hits = np.flatnonzero(km <= METAR_MAX_DISTANCE_KM)
        for idx in hits:
            link_rows.append(
                {
                    "station_code": str(elig_st.at[idx, "station_code"]),
                    "station_key": str(elig_st.at[idx, "station_key"]),
                    "airport_code": str(ap.station),
                    "distance_km": float(km[idx]),
                }
            )
    airport_links_v22 = pd.DataFrame(link_rows).sort_values(
        ["station_code", "distance_km", "airport_code"]
    ).reset_index(drop=True)

    return crosswalk, cell_reg, airport_links_v22


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    aliases = load_v22_aliases()
    context_audit, active_stations, needed_trains = inspect_permitted_context()
    ptt_routes = extract_nov2025_ptt_routes(needed_trains, aliases)
    crosswalk, cell_reg, airport_links = build_station_crosswalk_and_cells(
        active_stations, ptt_routes, aliases
    )

    crosswalk.to_csv(OUTPUT_DIR / "station_crosswalk_v22.csv", index=False)
    cell_reg.to_csv(OUTPUT_DIR / "cell_registry_v2.csv", index=False)
    airport_links.to_csv(OUTPUT_DIR / "airport_links_v22.csv", index=False)
    ptt_routes.to_parquet(
        OUTPUT_DIR / "ptt_routes_nov2025.parquet",
        compression="zstd",
        index=False,
    )

    ptt_sha256 = hashlib.sha256(NOV2025_NTES_PTT_TAR.read_bytes()).hexdigest()
    try:
        ptt_rel = NOV2025_NTES_PTT_TAR.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        ptt_rel = NOV2025_NTES_PTT_TAR.name
    summary = {
        "context_audit": context_audit,
        "v22_aliases": aliases,
        "ptt_archive": {
            "path": ptt_rel,
            "sha256": ptt_sha256,
            "trains_needed": len(needed_trains),
            "trains_with_ptt": int(ptt_routes["train_no"].nunique()),
            "total_ptt_stop_rows": int(len(ptt_routes)),
        },
        "station_summary": {
            "total_crosswalk_rows": int(len(crosswalk)),
            "active_in_train_val": int(crosswalk["active_in_train_val"].sum()),
            "active_resolved_grid_ok": int(
                (crosswalk["active_in_train_val"] & crosswalk["grid_ok"]).sum()
            ),
            "active_unresolved": sorted(
                crosswalk.loc[
                    crosswalk["active_in_train_val"] & ~crosswalk["grid_ok"], "station_code"
                ].tolist()
            ),
            "active_grid_only_no_point": sorted(
                crosswalk.loc[
                    crosswalk["active_in_train_val"]
                    & crosswalk["grid_ok"]
                    & ~crosswalk["point_eligible"],
                    "station_code",
                ].tolist()
            ),
            "required_0125deg_cells": int(len(cell_reg)),
            "stations_within_30km_of_reporting_airport": int(
                airport_links["station_code"].nunique()
            ),
            "active_stations_within_30km_of_reporting_airport": int(
                airport_links[
                    airport_links["station_code"].isin(
                        crosswalk.loc[crosswalk["active_in_train_val"], "station_code"]
                    )
                ]["station_code"].nunique()
            ),
        },
    }
    (OUTPUT_DIR / "station_store_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary["station_summary"], indent=2))
    print("Required window:", json.dumps(context_audit["required_weather_window"], indent=2))


if __name__ == "__main__":
    main()
