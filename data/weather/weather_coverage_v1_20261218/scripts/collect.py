"""Preserved-input inventory and resumable, free-only weather acquisition."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "input" / "Weather"
CACHE = ROOT / "cache"
OUT = ROOT / "output"
FIELDS = [
    "temperature_2m", "dew_point_2m", "relative_humidity_2m",
    "wind_speed_10m", "precipitation",
]
UNITS = dict(zip(FIELDS, ["\N{DEGREE SIGN}C", "\N{DEGREE SIGN}C", "%", "km/h", "mm"]))
KEYS = ["train_no", "date", "reconstructed_seq", "station_code"]
HALTS = ["NDLS", "GZB", "ALJN", "TDL", "ETW", "PHD", "CNB", "ON", "LJN"]
SOURCES = {
    "era5_docs": "https://open-meteo.com/en/docs/historical-weather-api",
    "forecast_docs": "https://open-meteo.com/en/docs/historical-forecast-api",
    "single_runs_docs": "https://open-meteo.com/en/docs/single-runs-api",
    "model_updates": "https://open-meteo.com/en/docs/model-updates",
    "free_api_terms": "https://open-meteo.com/en/pricing",
    "iem_download": "https://mesonet.agron.iastate.edu/request/download.phtml",
    "iem_dataset": "https://mesonet.agron.iastate.edu/info/datasets/metar.html",
    "iem_api": "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?help",
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def cell_id(lat, lon):
    return f"era5-v1:{lat:.2f}:{lon:.2f}"


def distance(lat1, lon1, lat2, lon2):
    a, b = np.radians(lat1), np.radians(lat2)
    h = np.sin((a-b)/2)**2 + np.cos(a)*np.cos(b)*np.sin(np.radians(lon1-lon2)/2)**2
    return 12742 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def valid_point(lat, lon):
    return pd.notna(lat) and pd.notna(lon) and 6 <= lat <= 38 and 67 <= lon <= 99


def read_stations():
    s = pd.read_csv(INPUT / "weather_stations_final.csv", keep_default_na=False)
    for col in ["lat", "lon", "grid_lat", "grid_lon", "ptt_lat", "ptt_lon",
                "gtfs_lat", "gtfs_lon", "observed_lat", "observed_lon", "coord_gap_km"]:
        s[col] = pd.to_numeric(s[col], errors="coerce")
    assert not s.code.duplicated().any()
    return s


def window(t):
    times = t.reported_at_ist.dt.tz_convert("UTC")
    lo = min(pd.Timestamp("2025-11-30", tz="UTC"), times.min().floor("D"))
    hi = max(pd.Timestamp("2026-02-04", tz="UTC"), times.max().floor("D"))
    return pd.date_range(lo, hi + pd.Timedelta(hours=23), freq="h").as_unit("ns")


def verify_inputs():
    expected = json.loads((ROOT / "input_hashes.json").read_text(encoding="utf-8"))
    for record in expected["files"]:
        assert sha(ROOT / record["path"]) == record["sha256"], record["path"]


def parse_response(data, coords, name, dates=None):
    data = data if isinstance(data, list) else [data]
    assert len(data) == len(coords), f"{name}: wrong response count"
    frames, locations = [], []
    for d, (lat, lon) in zip(data, coords, strict=True):
        assert d["utc_offset_seconds"] == 0, name
        assert all(d["hourly_units"][v] == UNITS[v] for v in FIELDS), name
        delta = float(distance(lat, lon, d["latitude"], d["longitude"]))
        # Quarter-degree requested cells must return that exact ERA5 cell.
        assert abs(lat-d["latitude"]) < 1e-5 and abs(lon-d["longitude"]) < 1e-5, (
            name, lat, lon, d["latitude"], d["longitude"])
        frame = pd.DataFrame(d["hourly"])
        frame["hour"] = pd.to_datetime(frame.pop("time"), utc=True).astype("datetime64[ns, UTC]")
        assert not frame.hour.duplicated().any()
        if dates:
            expected = pd.date_range(dates[0], pd.Timestamp(dates[1]) +
                                     pd.Timedelta(hours=23), freq="h", tz="UTC").as_unit("ns")
            assert pd.DatetimeIndex(frame.hour).equals(expected), name
        frame["cell_id"] = cell_id(lat, lon)
        frame["source_file"] = name
        frames.append(frame)
        locations.append(dict(cell_id=cell_id(lat, lon), requested_lat=lat,
                              requested_lon=lon, returned_lat=d["latitude"],
                              returned_lon=d["longitude"], displacement_km=delta,
                              elevation_m=d.get("elevation"), source_file=name))
    return pd.concat(frames, ignore_index=True), locations


def legacy():
    points = pd.read_csv(INPUT / "wx" / "era5_points.csv")
    points["cell_id"] = [cell_id(a, b) for a, b in zip(points.latitude, points.longitude)]
    assert not points.cell_id.duplicated().any()
    old = pd.read_parquet(INPUT / "wx" / "era5.parquet").merge(
        points[["era5_id", "cell_id"]], on="era5_id", validate="m:1")
    assert not old.duplicated(["cell_id", "hour"]).any()
    raw, locations = [], []
    for path in sorted((INPUT / "wx" / "cache").glob("era5*.json")):
        params = parse_qs(urlparse(Path(str(path)+".url").read_text(encoding="utf-8")).query)
        assert params["models"] == ["era5"]
        assert params["hourly"][0].split(",") == FIELDS
        coords = list(zip(map(float, params["latitude"][0].split(",")),
                          map(float, params["longitude"][0].split(","))))
        frame, places = parse_response(
            json.loads(path.read_text(encoding="utf-8")), coords, path.relative_to(ROOT).as_posix(),
            (params["start_date"][0], params["end_date"][0]))
        raw.append(frame)
        locations.extend(places)
    raw = pd.concat(raw, ignore_index=True)
    idx = ["cell_id", "hour"]
    pd.testing.assert_frame_equal(
        old.set_index(idx)[FIELDS].sort_index(),
        raw.set_index(idx)[FIELDS].sort_index(), check_dtype=False)
    return raw, points, locations


def all_weather():
    frames = []
    old, points, locations = legacy()
    frames.append(old)
    for meta in sorted((CACHE / "era5").glob("*.meta.json")):
        m = json.loads(meta.read_text(encoding="utf-8"))
        path = meta.with_name(meta.name.replace(".meta.json", ".json"))
        assert sha(path) == m["sha256"], path
        frame, places = parse_response(json.loads(path.read_text(encoding="utf-8")), m["coordinates"],
                                       path.relative_to(ROOT).as_posix(),
                                       (m["start_date"], m["end_date"]))
        frames.append(frame)
        locations.extend(places)
    df = pd.concat(frames, ignore_index=True)
    # Never overwrite a nonmissing legacy value, including after a re-download.
    df = df.groupby(["cell_id", "hour"], sort=False, as_index=False).first()
    df["model"] = "era5"
    df["variable_version"] = "v1_celsius_kmh_mm_nearest_default_elevation"
    return df, old, points, pd.DataFrame(locations)


def inventory():
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    verify_inputs()
    t = pd.read_parquet(INPUT / "trigger_weather_keys.parquet")
    assert str(t.reported_at_ist.dt.tz) == "Asia/Kolkata"
    assert t[KEYS].notna().all().all() and not t.duplicated(KEYS).any()
    s = read_stations()
    assert set(t.station_code) <= set(s.code)
    counts = t.groupby("station_code").size()
    assert s.code.map(counts).fillna(0).astype(int).equals(s.triggers)
    hours = window(t)
    s["cell_id"] = [
        cell_id(a, b) if ok and valid_point(a, b) else None
        for a, b, ok in zip(s.grid_lat, s.grid_lon, s.grid_ok)]
    s["point_eligible"] = [
        valid_point(a, b) and not review
        for a, b, review in zip(s.lat, s.lon, s.coord_review)]
    s["point_lat"] = s.lat.where(s.point_eligible)
    s["point_lon"] = s.lon.where(s.point_eligible)
    s["location_status"] = np.select(
        [s.cell_id.isna(), s.coord_review],
        ["unresolved_no_assignment", "grid_agreement_only"],
        default="supplied_decision_accepted_not_independently_surveyed")
    s.to_csv(OUT / "station_crosswalk.csv", index=False)
    s[s.coord_review | s.cell_id.isna()].to_csv(OUT / "location_review_queue.csv", index=False)
    s[(s.coord_review | s.cell_id.isna()) & s.triggers.eq(0)].to_csv(
        OUT / "inactive_location_review_queue.csv", index=False)
    candidates = []
    for row in s[s.code.isin(["CKLA", "SHGN"])].itertuples():
        for prefix in ["", "ptt_", "gtfs_", "observed_"]:
            lat, lon = getattr(row, prefix+"lat"), getattr(row, prefix+"lon")
            assert valid_point(lat, lon)
            a, b = round(lat*4)/4, round(lon*4)/4
            candidates.append(dict(station_code=row.code, source=prefix or "reference",
                                   point_lat=lat, point_lon=lon, grid_lat=a, grid_lon=b,
                                   cell_id=cell_id(a,b), association="unresolved"))
    c = pd.DataFrame(candidates)
    c.to_csv(OUT / "candidate_cells.csv", index=False)
    for code in ["SRBH", "KRKH"]:
        row = s.set_index("code").loc[code]
        assert row.point_eligible and valid_point(row.point_lat, row.point_lon)
        assert (row.grid_lat, row.grid_lon) != (1, 1)
    assert s.set_index("code").loc["WLA", "location_status"] == "grid_agreement_only"
    grids = pd.concat([s.dropna(subset=["cell_id"])[["cell_id", "grid_lat", "grid_lon"]],
                       c[["cell_id", "grid_lat", "grid_lon"]]]).drop_duplicates("cell_id")
    old, points, _ = legacy()
    a = t[KEYS+["reported_at_ist"]].merge(
        s[["code", "cell_id"]], left_on="station_code", right_on="code", validate="m:1")
    a["hour"] = a.reported_at_ist.dt.tz_convert("UTC").dt.floor("h")
    a = a.merge(old[["cell_id", "hour"]+FIELDS], on=["cell_id","hour"],
                how="left", validate="m:1")
    missing = a[FIELDS].isna().any(axis=1)
    miss_count = a[missing].groupby("cell_id").size()
    grids["missing_triggers_before"] = grids.cell_id.map(miss_count).fillna(0).astype(int)
    grids["active_triggers"] = grids.cell_id.map(a.groupby("cell_id").size()).fillna(0).astype(int)
    grids["priority_12004"] = grids.cell_id.isin(s[s.code.isin(HALTS)].cell_id)
    grids["conflict_candidate"] = grids.cell_id.isin(c.cell_id)
    grids = grids.sort_values(
        ["priority_12004", "missing_triggers_before", "active_triggers", "cell_id"],
        ascending=[False, False, False, True]).reset_index(drop=True)
    grids["priority_rank"] = np.arange(len(grids))
    grids.to_csv(OUT / "grid_registry.csv", index=False)
    provisional = pd.read_csv(INPUT / "weather_grids.csv")
    known = set(zip(provisional.grid_lat, provisional.grid_lon))
    previous = set(zip(points.latitude, points.longitude))
    active = set(zip(provisional.loc[provisional.triggers.gt(0),"grid_lat"],
                     provisional.loc[provisional.triggers.gt(0),"grid_lon"]))
    stats = dict(trigger_rows=len(t), unique_trigger_keys=len(t[KEYS].drop_duplicates()),
                 station_codes=t.station_code.nunique(), directory_stations=len(s),
                 train_numbers=t.train_no.nunique(), start_date_min=t.date.min(),
                 start_date_max=t.date.max(), cutoff_min=str(t.reported_at_ist.min()),
                 cutoff_max=str(t.reported_at_ist.max()), window_start=str(hours.min()),
                 window_end=str(hours.max()), window_hours=len(hours),
                 provisional_known_cells=len(known), provisional_active_cells=len(active),
                 legacy_cells=len(previous), absent_known_cells=len(known-previous),
                 absent_active_cells=len(active-previous), planned_cells=len(grids),
                 ambiguous_trigger_rows=int(t.station_code.isin(c.station_code).sum()),
                 before_complete_era5_triggers=int((~missing).sum()),
                 before_missing_by_feature=a[FIELDS].isna().sum().to_dict(),
                 legacy_hour_rows=len(old), legacy_missing_variables=old[FIELDS].isna().sum().to_dict(),
                 input_split_counts=t.split.value_counts().to_dict(),
                 report_date_differs_from_train_date=int(
                     (t.reported_at_ist.dt.strftime("%Y-%m-%d") != t.date).sum()),
                 february_report_rows=int((t.reported_at_ist.dt.month == 2).sum()),
                 openweather_env_present=any(os.environ.get(k) for k in [
                     "OPENWEATHER_API_KEY", "OPENWEATHERMAP_API_KEY", "OWM_API_KEY"]),
                 openweather_calls=0)
    write_json(OUT / "inventory.json", stats)
    print(json.dumps(stats, default=str), flush=True)
    return s, t, grids, hours


def request(name, url, params=None, metadata=None, pace=2.0):
    path = CACHE / name
    meta = path.with_suffix(".meta.json")
    if path.exists() and meta.exists():
        m = json.loads(meta.read_text(encoding="utf-8"))
        assert sha(path) == m["sha256"], path
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        record = dict(name=name, attempt=attempt+1, started_at=str(pd.Timestamp.now(tz="UTC")))
        try:
            response = requests.get(url, params=params, timeout=(15, 150))
            record.update(url=response.url, status=response.status_code, bytes=len(response.content))
            if not response.ok:
                record["error"] = response.text[:400]
            if response.ok:
                if path.suffix == ".json":
                    response.json()
                tmp = Path(str(path)+".tmp")
                tmp.write_bytes(response.content)
                tmp.replace(path)
                m = dict(metadata or {})
                m.update(url=response.url, status=response.status_code,
                         retrieved_at=str(pd.Timestamp.now(tz="UTC")), sha256=sha(path),
                         bytes=path.stat().st_size)
                write_json(meta, m)
                record["success"] = True
            else:
                record["success"] = False
        except (requests.RequestException, ValueError) as exc:
            record.update(success=False, error=str(exc), status=None)
        with (CACHE / "requests.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(record)+"\n")
        print(f"{name}: attempt {attempt+1}, status {record.get('status')}", flush=True)
        if record["success"]:
            time.sleep(pace)
            return path
        if record.get("status") not in [None, 429, 500, 502, 503, 504]:
            break
        delay = 30 * 2**attempt
        if record.get("status") == 429:
            header = response.headers.get("Retry-After", "")
            if header.isdigit():
                delay = max(delay, int(header))
        time.sleep(delay)
    return None


def missing_plan(grids, hours, weather):
    complete = weather[weather[FIELDS].notna().all(axis=1)]
    available = {k:set(v.hour) for k,v in complete.groupby("cell_id")}
    plan = []
    for row in grids.itertuples():
        missing = [h for h in hours if h not in available.get(row.cell_id, set())]
        days = sorted({h.strftime("%Y-%m-%d") for h in missing})
        groups = []
        for day in days:
            if not groups or pd.Timestamp(day)-pd.Timestamp(groups[-1][-1]) != pd.Timedelta(days=1):
                groups.append([])
            groups[-1].append(day)
        for group in groups:
            plan.append(dict(cell_id=row.cell_id, grid_lat=row.grid_lat, grid_lon=row.grid_lon,
                             start_date=group[0], end_date=group[-1],
                             missing_hours=sum(group[0] <= h.strftime("%Y-%m-%d") <= group[-1]
                                               for h in missing),
                             priority_rank=row.priority_rank,
                             priority_12004=row.priority_12004))
    return plan


def download_era5(grids, hours):
    weather, _, _, _ = all_weather()
    plan = missing_plan(grids, hours, weather)
    if not (OUT / "initial_download_plan.json").exists():
        write_json(OUT / "initial_download_plan.json", plan)
    batches = []
    for row in plan:
        if (not batches or len(batches[-1]) >= 8 or
            (row["start_date"], row["end_date"]) !=
            (batches[-1][0]["start_date"], batches[-1][0]["end_date"])):
            batches.append([])
        batches[-1].append(row)
    for batch in batches:
        coords = [(r["grid_lat"],r["grid_lon"]) for r in batch]
        start, end = batch[0]["start_date"], batch[0]["end_date"]
        identity = dict(coordinates=coords, start_date=start, end_date=end,
                        model="era5", variables=FIELDS, variable_version="v1")
        name = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
        days = (pd.Timestamp(end)-pd.Timestamp(start)).days+1
        weighted_calls = len(coords)*max(1, days/14)
        path = request(f"era5/{name}.json", "https://archive-api.open-meteo.com/v1/archive",
                       dict(latitude=",".join(str(c[0]) for c in coords),
                            longitude=",".join(str(c[1]) for c in coords),
                            start_date=start, end_date=end, hourly=",".join(FIELDS),
                            models="era5", cell_selection="nearest", timezone="UTC",
                            temperature_unit="celsius", wind_speed_unit="kmh",
                            precipitation_unit="mm"), identity,
                       pace=max(2.0, weighted_calls*0.25))
        if path:
            parse_response(json.loads(path.read_text(encoding="utf-8")), coords,
                           path.relative_to(ROOT).as_posix(), (start,end))
        else:
            print("Persistent API failure: checkpoint retained; stopping ERA5 batch loop.", flush=True)
            break
    weather, old, points, locations = all_weather()
    pending = missing_plan(grids, hours, weather)
    write_json(OUT / "pending_downloads.json", pending)
    weather.to_parquet(OUT / "grid_hourly.parquet", index=False)
    old.to_parquet(OUT / "legacy_grid_hourly.parquet", index=False)
    points.to_csv(OUT / "legacy_id_crosswalk.csv", index=False)
    locations.to_csv(OUT / "returned_coordinates.csv", index=False)
    print(f"ERA5: {len(weather)} cell-hours; {sum(p['missing_hours'] for p in pending)} missing", flush=True)


def download_observations(s, hours):
    catalogue = request("iem/india_airports.json",
                        "https://mesonet.agron.iastate.edu/geojson/network/IN__ASOS.geojson")
    if catalogue is None:
        write_json(OUT / "observation_download_gap.json", {"reason":"airport catalogue unavailable"})
        return
    sites = []
    for f in json.loads(catalogue.read_text(encoding="utf-8"))["features"]:
        lon, lat = f["geometry"]["coordinates"]
        sites.append(dict(station=f["id"], airport_lat=lat, airport_lon=lon,
                          name=f["properties"]["sname"],
                          archive_begin=f["properties"].get("archive_begin"),
                          archive_end=f["properties"].get("archive_end")))
    sites = pd.DataFrame(sites)
    selected = []
    links = []
    for site in sites.itertuples():
        d = distance(s.point_lat, s.point_lon, site.airport_lat, site.airport_lon)
        close = s[d.le(30) & s.point_eligible]
        if len(close):
            selected.append(site.station)
            for idx, row in close.iterrows():
                links.append(dict(station_code=row.code, station=site.station, km=float(d[idx]),
                                  active_triggers=int(row.triggers)))
    sites["within_30km_of_eligible_directory_station"] = sites.station.isin(selected)
    sites.to_csv(OUT / "airport_catalogue_review.csv", index=False)
    pd.DataFrame(links).to_csv(OUT / "airport_candidate_links.csv", index=False)
    old = pd.read_parquet(INPUT / "wx" / "observations.parquet")
    old_codes = set(old.station)
    selected = sorted(set(selected) | old_codes)
    former_request = parse_qs(urlparse((INPUT/"wx"/"cache"/"iem.csv.url").read_text(encoding="utf-8")).query)
    former_codes = set(former_request["station"])
    groups = [
        (sorted(set(selected)-former_codes), hours.min(), hours.max()+pd.Timedelta(hours=1)),
        (sorted(set(selected)&former_codes), pd.Timestamp("2026-02-03",tz="UTC"),
         hours.max()+pd.Timedelta(hours=1)),
    ]
    for codes, start, end in groups:
        if not codes or start >= end:
            continue
        params = dict(station=codes, data=["vsby","wxcodes","tmpc","dwpc","sknt","metar"],
                      sts=start.isoformat(), ets=end.isoformat(), tz="Etc/UTC",
                      format="onlycomma", latlon="yes", elev="no", missing="M", trace="T",
                      direct="no", report_type=[3,4])
        token = hashlib.sha256(json.dumps(params,sort_keys=True).encode()).hexdigest()[:20]
        request(f"iem/observations_{token}.csv",
                "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py", params,
                dict(stations=codes, start_inclusive=str(start), end_exclusive=str(end)))
    write_json(OUT / "observation_requests.json", {
        "selected_codes":selected, "previously_requested_codes":sorted(former_codes),
        "new_corridor_codes":sorted(set(selected)-former_codes),
        "selection":"all valid directory points within 30 km; no targets or split filtering",
        "latency":"Observation time is not a verified historical receipt/publication time."})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true", help="Never contact a server")
    args = parser.parse_args()
    s,t,grids,hours = inventory()
    if not args.offline:
        for name,url in SOURCES.items():
            request(f"sources/{name}.html", url, pace=1)
        download_era5(grids,hours)
        download_observations(s,hours)
    else:
        weather, old, points, locations = all_weather()
        weather.to_parquet(OUT/"grid_hourly.parquet",index=False)
        old.to_parquet(OUT/"legacy_grid_hourly.parquet",index=False)
        points.to_csv(OUT/"legacy_id_crosswalk.csv",index=False)
        locations.to_csv(OUT/"returned_coordinates.csv",index=False)
        write_json(OUT/"pending_downloads.json", missing_plan(grids,hours,weather))
    verify_inputs()


if __name__ == "__main__":
    main()
