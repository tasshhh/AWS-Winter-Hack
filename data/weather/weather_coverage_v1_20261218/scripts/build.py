"""Build retrospective and observation audits, never prediction-time claims."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from collect import (ROOT, INPUT, CACHE, OUT, FIELDS, KEYS, HALTS, SOURCES,
                     distance, sha, verify_inputs, window, write_json)

OBS_COLUMNS = [
    "observation_id", "station", "obs", "receipt_at_utc", "retrieved_at_utc",
    "vis_m", "visibility_flag", "visibility_lower_m", "visibility_upper_m",
    "cavok", "wxcodes", "tmpc", "dwpc", "sknt", "metar",
]


def visibility(raw):
    if not isinstance(raw, str) or not raw.strip():
        return (np.nan, "missing", np.nan, np.nan, False)
    primary = re.split(r"\b(?:TEMPO|BECMG|RMK)\b", raw)[0]
    if re.search(r"\bCAVOK\b", primary):
        return (np.nan, "cavok_at_least_10000", 10000.0, np.nan, True)
    match = re.search(
        r"\b(?:\d{3}|VRB)\d{2,3}(?:G\d{2,3})?(?:KT|MPS|KMH|K|T)\s+"
        r"(?:\d{3}V\d{3}\s+)?(\d{4})(?:NDV)?\b", primary)
    if not match:
        return (np.nan, "unparsed", np.nan, np.nan, False)
    value = int(match[1])
    if value == 9999:
        return (9999.0, "at_least_10000", 10000.0, np.nan, False)
    if value == 0:
        return (0.0, "below_50", 0.0, 50.0, False)
    return (float(value), "reported_metres", float(value), float(value), False)


def load_observations():
    original = pd.read_parquet(INPUT/"wx"/"observations.parquet")
    old = original.copy()
    old["source_file"] = "input/Weather/wx/observations.parquet"
    old["retrieved_at_utc"] = pd.NaT
    frames = [old]
    for path in sorted((CACHE/"iem").glob("observations_*.csv")):
        meta = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))
        assert sha(path) == meta["sha256"]
        df = pd.read_csv(path, na_values=["M"], keep_default_na=False,
                         dtype={"station":str, "metar":str, "wxcodes":str})
        assert {"station","valid","metar","lat","lon"} <= set(df.columns), path
        if df.empty:
            continue
        df["obs"] = pd.to_datetime(df.valid, utc=True).astype("datetime64[ns, UTC]")
        df["source_file"] = path.relative_to(ROOT).as_posix()
        df["retrieved_at_utc"] = pd.Timestamp(meta["retrieved_at"])
        frames.append(df)
    raw = pd.concat(frames, ignore_index=True)
    raw["obs"] = pd.to_datetime(raw.obs, utc=True).astype("datetime64[ns, UTC]")
    raw["retrieved_at_utc"] = pd.to_datetime(raw.retrieved_at_utc, utc=True).astype(
        "datetime64[ns, UTC]")
    assert raw.station.notna().all() and raw.obs.notna().all()
    raw["receipt_at_utc"] = pd.Series(pd.NaT, index=raw.index, dtype="datetime64[ns, UTC]")
    parsed = pd.DataFrame([visibility(v) for v in raw.metar], index=raw.index,
                          columns=["vis_m","visibility_flag","visibility_lower_m",
                                   "visibility_upper_m","cavok"])
    raw = raw.drop(columns=["vis_m","cavok"], errors="ignore").join(parsed)
    for col in ["tmpc","dwpc","sknt","lat","lon"]:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")
    assert raw[["lat","lon"]].notna().all().all()
    conflicts = raw.groupby(["station","obs"]).metar.nunique().gt(1)
    bad = set(conflicts[conflicts].index)
    raw["ambiguous_same_time"] = [(s,t) in bad for s,t in zip(raw.station,raw.obs)]
    raw[raw.ambiguous_same_time].to_csv(OUT/"observation_conflicts.csv",index=False)
    all_obs = raw.drop_duplicates(["station","obs"], keep="first").copy()
    all_obs["observation_id"] = (
        "iem:"+all_obs.station+":"+all_obs.obs.dt.strftime("%Y%m%dT%H%M%SZ"))
    assert not all_obs.observation_id.duplicated().any()
    all_obs["prediction_time_available"] = False
    all_obs.to_parquet(OUT/"observations.parquet",index=False)
    all_obs[all_obs.visibility_flag.isin(["unparsed","missing"])].to_csv(
        OUT/"visibility_parse_review.csv",index=False)
    baseline = all_obs[all_obs.source_file.eq("input/Weather/wx/observations.parquet")].copy()
    # Verify that this parser preserves each legacy METAR's original numeric result.
    b = baseline.set_index(["station","obs"]).vis_m.sort_index()
    a = original.set_index(["station","obs"]).vis_m.sort_index()
    pd.testing.assert_series_equal(a,b,check_dtype=False)
    return all_obs, baseline


def airport_links(s, obs):
    coords = obs[["station","lat","lon"]].drop_duplicates()
    assert not coords.station.duplicated().any(), "Airport coordinates vary: review before joining"
    links = []
    for row in coords.itertuples():
        km = distance(s.point_lat, s.point_lon, row.lat, row.lon)
        for idx in s.index[km.le(30) & s.point_eligible]:
            links.append(dict(station_code=s.at[idx,"code"], station=row.station, km=float(km[idx])))
    return pd.DataFrame(links, columns=["station_code","station","km"])


def asof_observations(keys, links, obs):
    columns = ["_row_id","km"]+OBS_COLUMNS
    eligible = obs[~obs.ambiguous_same_time]
    candidates = keys[["_row_id","station_code","cutoff_utc"]].merge(
        links, on="station_code", how="inner", validate="m:m")
    if candidates.empty or eligible.empty:
        return pd.DataFrame(columns=columns)
    matches = pd.merge_asof(
        candidates.sort_values("cutoff_utc"),
        eligible[OBS_COLUMNS].sort_values("obs"),
        left_on="cutoff_utc", right_on="obs", by="station",
        tolerance=pd.Timedelta(minutes=90), direction="backward",
        allow_exact_matches=True)
    matches = matches.dropna(subset=["obs"]).sort_values(
        ["_row_id","km","station"]).drop_duplicates("_row_id")
    return matches[columns]


def safe_keys(t):
    keys = t[KEYS+["reported_at_ist"]].copy()
    keys["_row_id"] = np.arange(len(keys))
    keys["trigger_id"] = keys[KEYS].astype(str).agg("|".join, axis=1)
    assert not keys.trigger_id.duplicated().any()
    keys["cutoff_utc"] = keys.reported_at_ist.dt.tz_convert("UTC")
    keys["hour"] = keys.cutoff_utc.dt.floor("h")
    return keys


def era_join(keys, s, weather):
    x = keys.merge(s[["code","cell_id","location_status"]],
                   left_on="station_code",right_on="code",how="left",validate="m:1")
    x = x.merge(weather[["cell_id","hour"]+FIELDS],
                on=["cell_id","hour"],how="left",validate="m:1")
    return x.drop(columns="code")


def coverage_metrics(era, observations):
    result = era[FIELDS].notna().copy()
    result["era5_complete"] = result[FIELDS].all(axis=1)
    ob = observations.set_index("_row_id").reindex(era._row_id)
    result["observation_event"] = ob.obs.notna().to_numpy()
    result["observed_visibility_numeric"] = ob.vis_m.notna().to_numpy()
    result["observed_visibility_valid"] = (
        ob.visibility_flag.notna() & ~ob.visibility_flag.isin(["unparsed","missing"])).to_numpy()
    result["prediction_time_available"] = False
    return result


def coverage_table(t, s, before, after):
    meta = t[KEYS+["split"]].merge(s[["code","NR","NCR","delhi_ncr"]],
                                left_on="station_code",right_on="code",validate="m:1")
    groups = [("union","NR_or_NCR_or_Delhi_NCR", np.ones(len(meta), dtype=bool))]
    for region in ["NR","NCR","delhi_ncr"]:
        groups.append(("region_overlapping",region,meta[region].to_numpy()))
    for value,idx in meta.groupby("split").indices.items():
        groups.append(("split",value,idx))
    for value,idx in meta.groupby("station_code").indices.items():
        groups.append(("station",value,idx))
    for code in HALTS:
        groups.append(("12004_station",code,
                       (meta.train_no.eq("12004") & meta.station_code.eq(code)).to_numpy()))
    rows = []
    for dimension,group,mask in groups:
        selected = meta.iloc[mask]
        for label,metric in [("before",before),("after",after)]:
            subset = metric.iloc[mask]
            for feature in metric.columns:
                available = subset[feature].to_numpy()
                count = int(available.sum())
                rows.append(dict(dimension=dimension,group=group,phase=label,feature=feature,
                                 total_triggers=len(selected),covered_triggers=count,
                                 coverage_pct=100*count/len(selected) if len(selected) else None,
                                 total_stations=selected.station_code.nunique(),
                                 covered_stations=selected.loc[available,"station_code"].nunique()))
    table = pd.DataFrame(rows)
    table.to_csv(OUT/"coverage.csv",index=False)
    for dimension in table.dimension.unique():
        table[table.dimension.eq(dimension)].to_csv(OUT/f"coverage_{dimension}.csv",index=False)
    return table


def station_hours(s, hours, weather, obs, links):
    path = OUT/"station_hourly.parquet"
    schema = pa.schema([
        ("station_code",pa.string()), ("hour",pa.timestamp("ns",tz="UTC")),
        ("cell_id",pa.string()), ("location_status",pa.string()),
        *[(v,pa.float64()) for v in FIELDS],
        ("observation_id",pa.string()), ("observation_time_utc",pa.timestamp("ns",tz="UTC")),
        ("observed_visibility_m",pa.float64()), ("visibility_flag",pa.string()),
        ("airport_distance_km",pa.float64()), ("prediction_time_available",pa.bool_()),
    ])
    with pq.ParquetWriter(path,schema,compression="zstd") as writer:
        for offset in range(0,len(s),64):
            part = s.iloc[offset:offset+64]
            base = pd.MultiIndex.from_product([part.code,hours],names=["station_code","hour"]).to_frame(index=False)
            base["_row_id"] = np.arange(len(base))
            base["cutoff_utc"] = base.hour
            data = era_join(base,part,weather)
            selected = asof_observations(base,links,obs)
            data = data.merge(selected[["_row_id","observation_id","obs","vis_m","visibility_flag","km"]],
                              how="left",on="_row_id",validate="1:1")
            data = data.rename(columns={"obs":"observation_time_utc","vis_m":"observed_visibility_m",
                                        "km":"airport_distance_km"})
            data["prediction_time_available"] = False
            writer.write_table(pa.Table.from_pandas(data[schema.names],schema=schema,preserve_index=False))


def halt_review(s, keys, before, after, weather, hours):
    rows = []
    indexed = s.set_index("code")
    for order,code in enumerate(HALTS,1):
        mask = keys.train_no.eq("12004") & keys.station_code.eq(code)
        present = code in indexed.index
        row = indexed.loc[code] if present else None
        cell = row.cell_id if present else None
        grid = weather[weather.cell_id.eq(cell) & weather.hour.isin(hours)]
        note = ("No 12004 trigger in supplied inventory; no trigger fabricated."
                if not mask.any() else "Supplied trigger rows preserved.")
        if not present:
            note += " Absent from supplied regional directory; LJN is not LKO. No location inferred."
        rows.append(dict(station_code=code,public_halt_order=order,
                         evidence="supplementary/Timetable_Corrections.md; pinned November 2025 PTT audit",
                         independent_official_schedule_verification=False,
                         directory_present=present,cell_id=cell,
                         grid_lat=row.grid_lat if present else None,
                         grid_lon=row.grid_lon if present else None,
                         point_lat=row.point_lat if present else None,
                         point_lon=row.point_lon if present else None,
                         location_decision=row.decision if present else "not in supplied directory",
                         reference_ptt_gap_km=row.coord_gap_km if present else None,
                         triggers=int(mask.sum()),
                         before_complete=int(before.loc[mask,"era5_complete"].sum()),
                         after_complete=int(after.loc[mask,"era5_complete"].sum()),
                         complete_cached_hours=int(grid[FIELDS].notna().all(axis=1).sum()),
                         required_window_hours=len(hours),note=note))
    review = pd.DataFrame(rows)
    review.to_csv(OUT/"12004_halt_review.csv",index=False)
    return review


def main():
    verify_inputs()
    t = pd.read_parquet(INPUT/"trigger_weather_keys.parquet")
    s = pd.read_csv(OUT/"station_crosswalk.csv",keep_default_na=False)
    s["cell_id"] = s.cell_id.replace("",None)
    for col in ["point_lat","point_lon","grid_lat","grid_lon","coord_gap_km"]:
        s[col] = pd.to_numeric(s[col],errors="coerce")
    weather = pd.read_parquet(OUT/"grid_hourly.parquet")
    old_weather = pd.read_parquet(OUT/"legacy_grid_hourly.parquet")
    obs,old_obs = load_observations()
    links = airport_links(s,obs)
    links.to_csv(OUT/"airport_links.csv",index=False)
    old_links = airport_links(s,old_obs)
    keys = safe_keys(t)
    retrospective = era_join(keys,s,weather)
    previous = era_join(keys,s,old_weather)
    old_selected = asof_observations(keys,old_links,old_obs)
    selected = asof_observations(keys,links,obs)
    before = coverage_metrics(previous,old_selected)
    after = coverage_metrics(retrospective,selected)
    before.insert(0,"trigger_id",keys.trigger_id)
    after.insert(0,"trigger_id",keys.trigger_id)
    before.to_parquet(OUT/"coverage_before_by_trigger.parquet",index=False)
    after.to_parquet(OUT/"coverage_after_by_trigger.parquet",index=False)
    before = before.drop(columns="trigger_id")
    after = after.drop(columns="trigger_id")
    retrospective["retrospective_only"] = True
    retrospective["prediction_time_available"] = False
    retrospective.drop(columns=["_row_id","reported_at_ist","cutoff_utc"]+KEYS).to_parquet(
        OUT/"retrospective_audit.parquet",index=False)
    observed = keys.merge(selected,how="left",on="_row_id",validate="1:1")
    observed["observation_age_minutes"] = (observed.cutoff_utc-observed.obs).dt.total_seconds()/60
    observed["prediction_time_available"] = False
    observed["availability_status"] = np.where(observed.obs.notna(),
                                              "observation_time_only_receipt_unknown",
                                              "no_eligible_observation")
    observed["missing_reason"] = np.select(
        [~observed.station_code.isin(s[s.point_eligible].code),
         ~observed.station_code.isin(links.station_code),
         observed.obs.isna(),
         observed.vis_m.isna() & observed.cavok.eq(True),
         observed.vis_m.isna()],
        ["location_unresolved_or_grid_only","no_reporting_airport_within_30km",
         "no_observation_within_90min","cavok_numeric_missing_by_design",
         "visibility_missing_or_unparsed"],default="")
    observed.drop(columns=["_row_id","reported_at_ist","cutoff_utc","hour"]+KEYS).to_parquet(
        OUT/"observed_visibility_audit.parquet",index=False)
    lookup = keys.merge(retrospective[["_row_id","cell_id","location_status"]],on="_row_id",validate="1:1")
    lookup = lookup.merge(selected[["_row_id","observation_id"]],on="_row_id",how="left",validate="1:1")
    lookup["era5_complete"] = after.era5_complete.to_numpy()
    lookup["observed_visibility_valid"] = after.observed_visibility_valid.to_numpy()
    lookup["prediction_time_available"] = False
    lookup["station_hour_key"] = lookup.station_code+"|"+lookup.hour.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    lookup.drop(columns="_row_id").to_parquet(OUT/"trigger_lookup.parquet",index=False)
    audit = keys[["trigger_id"]].copy()
    audit[["split","source_batch","j"]] = t[["split","source_batch","j"]]
    audit.to_parquet(OUT/"trigger_metadata_audit.parquet",index=False)
    causal = pd.DataFrame({"trigger_id":keys.trigger_id})
    for field in FIELDS+["observed_visibility_m"]:
        causal[field] = np.nan
    causal["prediction_time_available"] = False
    causal.to_parquet(OUT/"causal_features.parquet",index=False)
    unresolved = lookup[~lookup.era5_complete].copy()
    unresolved["reason"] = np.where(unresolved.cell_id.isna(),"station_grid_unresolved","weather_hour_or_variable_missing")
    unresolved.drop(columns="_row_id").to_parquet(OUT/"unresolved_trigger_records.parquet",index=False)
    pd.DataFrame(columns=KEYS+["reason"]).to_csv(OUT/"excluded_trigger_records.csv",index=False)
    coverage = coverage_table(t,s,before,after)
    hours = window(t)
    halts = halt_review(s,keys,before,after,weather,hours)
    station_hours(s,hours,weather,obs,links)
    available_cells = weather.groupby("cell_id").size()
    candidates = pd.read_csv(OUT/"candidate_cells.csv")
    candidates["cached_hours"] = candidates.cell_id.map(available_cells).fillna(0).astype(int)
    candidates.to_csv(OUT/"candidate_cells.csv",index=False)
    samples = retrospective[retrospective.train_no.eq("12004")].head(1)
    samples.to_csv(OUT/"example_12004.csv",index=False)
    retrospective[retrospective.station_code.eq("CKLA")].head(1).to_csv(
        OUT/"example_missing_location.csv",index=False)
    observed[observed.obs.isna()].head(1).to_csv(OUT/"example_missing_observation.csv",index=False)
    counts = dict(
        trigger_rows=len(t), station_hour_rows=pq.ParquetFile(OUT/"station_hourly.parquet").metadata.num_rows,
        grid_cell_hours=len(weather), grid_cells=weather.cell_id.nunique(),
        required_hours=len(hours), observations_before=len(old_obs),observations_after=len(obs),
        airports_before=old_obs.station.nunique(),airports_after=obs.station.nunique(),
        observed_visibility_flags=obs.visibility_flag.value_counts().to_dict(),
        before={c:int(before[c].sum()) for c in before.columns},
        after={c:int(after[c].sum()) for c in after.columns},
        before_stations={c:int(t.loc[before[c],"station_code"].nunique()) for c in before.columns},
        after_stations={c:int(t.loc[after[c],"station_code"].nunique()) for c in after.columns},
        missing_observation_reasons=observed.missing_reason.value_counts().to_dict(),
        airport_distance_km=observed.km.dropna().describe().to_dict(),
        observation_age_minutes=observed.observation_age_minutes.dropna().describe().to_dict(),
        unresolved_trigger_rows=len(unresolved),excluded_trigger_rows=0,
        legacy_visibility_values_unchanged=True,causal_values_populated=0,
        station_point_assessment="Supplied decisions accepted; exact points not independently surveyed.",
        receipt_times="Unknown; archive retrieval time is not historical receipt time.",
    )
    write_json(OUT/"summary.json",counts)
    write_json(OUT/"feature_contract.json",{
        "causal_feature_file":"causal_features.parquet",
        "allowed_predictor_columns":FIELDS+["observed_visibility_m"],
        "join_only_column":"trigger_id",
        "never_predictors":["train_no","date","reconstructed_seq","station_code","j","source_batch",
                            "split","downstream_pairs","pair","trigger_id"],
        "causal_gap":"No per-record historical publication/receipt evidence. All causal values missing.",
        "audit_only":["retrospective_audit.parquet","observed_visibility_audit.parquet",
                      "station_hourly.parquet","grid_hourly.parquet"],
        "visibility":"No humidity/GFS imputation. Low visibility is not confirmed fog.",
        "source_urls":SOURCES})
    verify_inputs()
    print(json.dumps(counts,default=str),flush=True)


if __name__ == "__main__":
    main()
