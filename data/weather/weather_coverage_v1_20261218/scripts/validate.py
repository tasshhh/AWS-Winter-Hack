"""Independent output reload: does not import the collection/build implementations."""
import hashlib
import json
from pathlib import Path
import re
import unittest

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
I, O = ROOT/"input"/"Weather", ROOT/"output"
FIELDS = ["temperature_2m","dew_point_2m","relative_humidity_2m","wind_speed_10m","precipitation"]
KEYS = ["train_no","date","reconstructed_seq","station_code"]


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def values_equal(a,b):
    np.testing.assert_allclose(np.asarray(a,dtype=float),np.asarray(b,dtype=float),
                               rtol=0,atol=0,equal_nan=True)


def independent_distances(lat,lon,airports):
    a,b = np.radians(lat),np.radians(airports.lat.to_numpy())
    dlon = np.radians(airports.lon.to_numpy()-lon)
    return 6371*np.arccos(np.clip(np.sin(a)*np.sin(b)+np.cos(a)*np.cos(b)*np.cos(dlon),-1,1))


def independent_observation_choice(frame, stations, obs):
    """Binary search each airport, then choose the nearest eligible report."""
    stations = stations.set_index("code")
    airports = obs[["station","lat","lon"]].drop_duplicates()
    result = np.full(len(frame),-1,dtype=np.int64)
    chosen_km = np.full(len(frame),np.nan)
    groups = {k:v.sort_values("obs") for k,v in obs[~obs.ambiguous_same_time].groupby("station")}
    cutoff = frame.cutoff_utc.astype("datetime64[ns, UTC]").astype("int64").to_numpy()
    for code,positions in frame.groupby("station_code",sort=False).indices.items():
        if code not in stations.index:
            continue
        row = stations.loc[code]
        if row.coord_review or pd.isna(row.lat) or pd.isna(row.lon):
            continue
        if not (6 <= row.lat <= 38 and 67 <= row.lon <= 99):
            continue
        distances = independent_distances(row.lat,row.lon,airports)
        candidates = sorted([(float(d),str(st)) for d,st in zip(distances,airports.station)
                             if d <= 30.0])
        for km,airport in candidates:
            if airport not in groups:
                continue
            records = groups[airport]
            epochs = records.obs.astype("datetime64[ns, UTC]").astype("int64").to_numpy()
            points = np.searchsorted(epochs,cutoff[positions],side="right")-1
            safe_points = np.clip(points,0,len(epochs)-1)
            ages = cutoff[positions]-epochs[safe_points]
            eligible = (points >= 0) & (ages >= 0) & (ages <= 90*60*1_000_000_000)
            eligible &= result[positions] < 0
            target = positions[eligible]
            result[target] = records.index.to_numpy()[safe_points[eligible]]
            chosen_km[target] = km
    return result,chosen_km


def independent_visibility(raw):
    if not isinstance(raw,str) or not raw.strip():
        return np.nan,"missing"
    tokens = re.split(r"\s+",raw.strip())
    primary = []
    for token in tokens:
        if token in {"TEMPO","BECMG","RMK"}:
            break
        primary.append(token)
    if "CAVOK" in primary:
        return np.nan,"cavok_at_least_10000"
    for n,token in enumerate(primary):
        if not re.fullmatch(r"(?:[0-9]{3}|VRB)[0-9]{2,3}(?:G[0-9]{2,3})?(?:KT|MPS|KMH|K|T)",token):
            continue
        remaining = primary[n+1:]
        if remaining and re.fullmatch(r"\d{3}V\d{3}",remaining[0]):
            remaining = remaining[1:]
        if remaining and re.fullmatch(r"\d{4}(?:NDV)?",remaining[0]):
            v = int(remaining[0][:4])
            return v,("at_least_10000" if v==9999 else "below_50" if v==0 else "reported_metres")
    return np.nan,"unparsed"


def main():
    checks = []
    manifest = load_json(ROOT/"input_hashes.json")
    for item in manifest["files"]:
        data = (ROOT/item["path"]).read_bytes()
        assert len(data)==item["bytes"]
        assert hashlib.sha256(data).hexdigest()==item["sha256"]
    checks.append("All original input bytes and SHA-256 hashes preserved")
    t = pd.read_parquet(I/"trigger_weather_keys.parquet")
    stations = pd.read_csv(I/"weather_stations_final.csv",keep_default_na=False)
    for c in ["lat","lon","grid_lat","grid_lon"]:
        stations[c] = pd.to_numeric(stations[c],errors="coerce")
    lookup = pd.read_parquet(O/"trigger_lookup.parquet")
    assert len(lookup)==len(t) and not lookup.duplicated(KEYS).any()
    pd.testing.assert_frame_equal(t[KEYS+["reported_at_ist"]],
                                  lookup[KEYS+["reported_at_ist"]],check_dtype=True)
    cutoff = t.reported_at_ist.dt.tz_convert("UTC")
    pd.testing.assert_series_equal(lookup.cutoff_utc,cutoff,check_names=False)
    pd.testing.assert_series_equal(lookup.hour,cutoff.dt.floor("h"),check_names=False)
    assert lookup.train_no.str.startswith("0").sum()==t.train_no.str.startswith("0").sum()
    assert all(c not in lookup for c in ["j","downstream_pairs","split","source_batch"])
    checks.append("Every original key, string train number and nanosecond IST cutoff retained")
    cross = pd.read_csv(O/"station_crosswalk.csv",keep_default_na=False)
    assert cross.code.tolist()==stations.code.tolist()
    mapping = {}
    for row in stations.itertuples():
        if row.grid_ok and pd.notna(row.grid_lat) and pd.notna(row.grid_lon):
            mapping[row.code]=f"era5-v1:{row.grid_lat:.2f}:{row.grid_lon:.2f}"
    expected_cells = t.station_code.map(mapping).fillna("")
    assert expected_cells.tolist()==lookup.cell_id.fillna("").tolist()
    assert lookup[lookup.station_code.isin(["CKLA","SHGN"])].cell_id.isna().all()
    for code in ["SRBH","KRKH"]:
        row = cross.set_index("code").loc[code]
        assert float(row.point_lat)>6 and float(row.point_lon)>67
    assert not bool(cross.set_index("code").loc["WLA","point_eligible"])
    checks.append("Unresolved cells unassigned; (1,1) rejected; WLA point joins withheld")
    weather = pd.read_parquet(O/"grid_hourly.parquet")
    assert not weather.duplicated(["cell_id","hour"]).any()
    assert weather.model.eq("era5").all()
    assert weather.variable_version.nunique()==1
    registry = pd.read_csv(O/"grid_registry.csv")
    start = min(pd.Timestamp("2025-11-30",tz="UTC"),cutoff.min().floor("D"))
    end = max(pd.Timestamp("2026-02-04",tz="UTC"),cutoff.max().floor("D"))+pd.Timedelta(hours=23)
    hours = pd.date_range(start,end,freq="h").as_unit("ns")
    required = pd.MultiIndex.from_product([registry.cell_id,hours],names=["cell_id","hour"])
    all_grid = weather.set_index(["cell_id","hour"])[FIELDS]
    required_grid = all_grid.reindex(required)
    pending_count = int(required_grid.isna().any(axis=1).sum())
    pending = load_json(O/"pending_downloads.json")
    assert sum(p["missing_hours"] for p in pending)==pending_count
    original = pd.read_parquet(I/"wx"/"era5.parquet")
    points = pd.read_csv(I/"wx"/"era5_points.csv")
    idmap = {r.era5_id:f"era5-v1:{r.latitude:.2f}:{r.longitude:.2f}" for r in points.itertuples()}
    original["cell_id"] = original.era5_id.map(idmap)
    old_grid = original.set_index(["cell_id","hour"])[FIELDS]
    values_equal(all_grid.reindex(old_grid.index),old_grid)
    initial_plan=load_json(O/"initial_download_plan.json")
    missing_before=int(old_grid.reindex(required).isna().any(axis=1).sum())
    assert sum(r["missing_hours"] for r in initial_plan)==missing_before
    for row in initial_plan:
        interval=pd.date_range(row["start_date"],pd.Timestamp(row["end_date"])+
                               pd.Timedelta(hours=23),freq="h",tz="UTC").as_unit("ns")
        planned=pd.MultiIndex.from_product([[row["cell_id"]],interval],names=["cell_id","hour"])
        assert old_grid.reindex(planned).isna().any(axis=1).sum()==row["missing_hours"]
    assert (weather.relative_humidity_2m.dropna().between(0,100)).all()
    assert weather.wind_speed_10m.dropna().ge(0).all()
    assert weather.precipitation.dropna().ge(0).all()
    for path in (ROOT/"cache"/"era5").glob("*.meta.json"):
        m = load_json(path)
        data_path=path.with_name(path.name.replace(".meta.json",".json"))
        assert hashlib.sha256(data_path.read_bytes()).hexdigest()==m["sha256"]
        response=load_json(data_path)
        response=response if isinstance(response,list) else [response]
        assert len(response)==len(m["coordinates"])
        for item,coordinate in zip(response,m["coordinates"],strict=True):
            assert abs(item["latitude"]-coordinate[0])<1e-5
            assert abs(item["longitude"]-coordinate[1])<1e-5
            assert item["utc_offset_seconds"]==0
            assert item["hourly_units"]=={
                "time":"iso8601","temperature_2m":"\N{DEGREE SIGN}C",
                "dew_point_2m":"\N{DEGREE SIGN}C","relative_humidity_2m":"%",
                "wind_speed_10m":"km/h","precipitation":"mm"}
            frame=pd.DataFrame(item["hourly"])
            frame["hour"]=pd.to_datetime(frame.time,utc=True).astype("datetime64[ns, UTC]")
            frame["cell_id"]=f"era5-v1:{coordinate[0]:.2f}:{coordinate[1]:.2f}"
            idx=pd.MultiIndex.from_frame(frame[["cell_id","hour"]])
            values_equal(all_grid.reindex(idx),frame[FIELDS])
    checks.append("All ERA5 raw responses, coordinates, units, old values, unique hours and pending intervals checked")
    index=pd.MultiIndex.from_arrays([lookup.cell_id,lookup.hour],names=["cell_id","hour"])
    expected_retrospective=all_grid.reindex(index).reset_index(drop=True)
    expected_before=old_grid.reindex(index).reset_index(drop=True)
    retrospective=pd.read_parquet(O/"retrospective_audit.parquet")
    values_equal(retrospective[FIELDS],expected_retrospective)
    assert retrospective.retrospective_only.all()
    assert not retrospective.prediction_time_available.any()
    assert (lookup.hour<=cutoff).all()
    assert (cutoff-lookup.hour<pd.Timedelta(hours=1)).all()
    checks.append("Every retrospective trigger value recomputed by independent coordinate/hour indexing")
    obs=pd.read_parquet(O/"observations.parquet")
    assert not obs.duplicated(["station","obs"]).any()
    assert obs.receipt_at_utc.isna().all() and not obs.prediction_time_available.any()
    for source,records in obs.groupby("source_file"):
        path=ROOT/source
        if path.suffix==".parquet":
            raw=pd.read_parquet(path)
        else:
            raw=pd.read_csv(path,na_values=["M"],keep_default_na=False)
            raw["obs"]=pd.to_datetime(raw.valid,utc=True).astype("datetime64[ns, UTC]")
        raw=raw.drop_duplicates(["station","obs"],keep="first").set_index(["station","obs"])
        reference=raw.reindex(pd.MultiIndex.from_frame(records[["station","obs"]]))
        assert records.metar.tolist()==reference.metar.tolist()
        values_equal(records[["lat","lon"]],reference[["lat","lon"]])
    decoded=[independent_visibility(raw) for raw in obs.metar]
    values_equal(obs.vis_m,[p[0] for p in decoded])
    assert obs.visibility_flag.tolist()==[p[1] for p in decoded]
    assert obs.loc[obs.cavok,"vis_m"].isna().all()
    assert obs.loc[obs.visibility_flag.eq("at_least_10000"),"visibility_lower_m"].eq(10000).all()
    assert obs.loc[obs.visibility_flag.eq("below_50"),"visibility_upper_m"].eq(50).all()
    baseline=obs[obs.source_file.eq("input/Weather/wx/observations.parquet")]
    assert len(baseline)==len(pd.read_parquet(I/"wx"/"observations.parquet"))
    query=pd.DataFrame({"station_code":t.station_code,"cutoff_utc":cutoff})
    chosen,distances=independent_observation_choice(query,stations,obs)
    chosen_before,_=independent_observation_choice(query,stations,baseline)
    expected_obs=obs.reindex(chosen).reset_index(drop=True)
    expected_obs_before=obs.reindex(chosen_before).reset_index(drop=True)
    observed=pd.read_parquet(O/"observed_visibility_audit.parquet")
    assert observed.observation_id.fillna("").tolist()==expected_obs.observation_id.fillna("").tolist()
    values_equal(observed.vis_m,expected_obs.vis_m)
    np.testing.assert_allclose(observed.km,distances,atol=1e-7,rtol=0,equal_nan=True)
    matched=observed.obs.notna()
    assert (observed.loc[matched,"obs"]<=cutoff[matched]).all()
    assert (cutoff[matched]-observed.loc[matched,"obs"]<=pd.Timedelta(minutes=90)).all()
    assert observed.loc[matched,"km"].le(30).all()
    checks.append("Every trigger METAR independently selected by binary search and a second distance formula")
    expected_metrics={}
    for phase,era,observations in [("before",expected_before,expected_obs_before),
                                   ("after",expected_retrospective,expected_obs)]:
        metrics=era.notna()
        metrics["era5_complete"]=metrics[FIELDS].all(axis=1)
        metrics["observation_event"]=observations.obs.notna()
        metrics["observed_visibility_numeric"]=observations.vis_m.notna()
        metrics["observed_visibility_valid"]=observations.visibility_flag.notna() & ~observations.visibility_flag.isin(["unparsed","missing"])
        metrics["prediction_time_available"]=False
        actual=pd.read_parquet(O/f"coverage_{phase}_by_trigger.parquet").drop(columns="trigger_id")
        pd.testing.assert_frame_equal(metrics,actual,check_dtype=True)
        expected_metrics[phase]=metrics
    summary=load_json(O/"summary.json")
    for phase,metrics in expected_metrics.items():
        assert summary[phase]=={c:int(v) for c,v in metrics.sum().items()}
        assert summary[phase+"_stations"]=={
            c:int(t.loc[metrics[c],"station_code"].nunique()) for c in metrics.columns}
    assert summary["trigger_rows"]==len(t)
    assert summary["grid_cell_hours"]==len(weather)
    assert summary["observations_after"]==len(obs)
    for name in ["retrospective_audit.parquet","observed_visibility_audit.parquet",
                 "trigger_metadata_audit.parquet"]:
        exported=pd.read_parquet(O/name)
        assert not exported.trigger_id.duplicated().any()
        assert exported.trigger_id.tolist()==lookup.trigger_id.tolist()
        joined=exported[["trigger_id"]].merge(
            lookup[["trigger_id"]+KEYS+["reported_at_ist"]],on="trigger_id",validate="1:1")
        pd.testing.assert_frame_equal(joined[KEYS+["reported_at_ist"]],
                                      t[KEYS+["reported_at_ist"]])
    table=pd.read_csv(O/"coverage.csv",keep_default_na=False)
    regions=stations.set_index("code")
    grouping={"union":{"NR_or_NCR_or_Delhi_NCR":np.arange(len(t))},
              "split":t.groupby("split").indices,"station":t.groupby("station_code").indices,
              "region_overlapping":{r:np.flatnonzero(t.station_code.map(regions[r]).to_numpy())
                                    for r in ["NR","NCR","delhi_ncr"]},
              "12004_station":{code:np.flatnonzero(t.train_no.eq("12004") & t.station_code.eq(code))
                               for code in ["NDLS","GZB","ALJN","TDL","ETW","PHD","CNB","ON","LJN"]}}
    for (dimension,group,phase),rows in table.groupby(["dimension","group","phase"]):
        positions=grouping[dimension][group]
        metrics=expected_metrics[phase].iloc[positions]
        codes=t.station_code.iloc[positions]
        for row in rows.itertuples():
            good=metrics[row.feature].to_numpy()
            assert row.total_triggers==len(positions)
            assert row.covered_triggers==int(good.sum())
            assert row.total_stations==codes.nunique()
            assert row.covered_stations==codes[good].nunique()
            if len(positions):
                assert abs(float(row.coverage_pct)-100*good.sum()/len(positions))<1e-9
    checks.append("All before/after feature, station, split, overlapping-region and 12004 coverage counts recomputed")
    causal=pd.read_parquet(O/"causal_features.parquet")
    assert causal.trigger_id.tolist()==lookup.trigger_id.tolist()
    assert causal[FIELDS+["observed_visibility_m"]].isna().all().all()
    assert not causal.prediction_time_available.any()
    assert not {"downstream_pairs","split","source_batch","j","train_no","station_code"} & set(causal)
    audit=pd.read_parquet(O/"trigger_metadata_audit.parquet")
    pd.testing.assert_frame_equal(audit[["split","source_batch","j"]],t[["split","source_batch","j"]])
    unresolved=pd.read_parquet(O/"unresolved_trigger_records.parquet")
    assert set(unresolved.trigger_id)==set(lookup.loc[~expected_metrics["after"].era5_complete,"trigger_id"])
    assert pd.read_csv(O/"excluded_trigger_records.csv").empty
    checks.append("Causal feature values all withheld, audit fields isolated, no rows or splits excluded/changed")
    seen={}
    station_file=pq.ParquetFile(O/"station_hourly.parquet")
    for batch in station_file.iter_batches(batch_size=120000):
        data=batch.to_pandas()
        assert not data.duplicated(["station_code","hour"]).any()
        expected=data.station_code.map(mapping).fillna("")
        assert data.cell_id.fillna("").tolist()==expected.tolist()
        idx=pd.MultiIndex.from_arrays([data.cell_id,data.hour],names=["cell_id","hour"])
        values_equal(data[FIELDS],all_grid.reindex(idx))
        query=pd.DataFrame({"station_code":data.station_code,"cutoff_utc":data.hour})
        selected,_=independent_observation_choice(query,stations,obs)
        expected=obs.reindex(selected).observation_id.fillna("").tolist()
        assert data.observation_id.fillna("").tolist()==expected
        assert not data.prediction_time_available.any()
        for code,group in data.groupby("station_code"):
            times=set(group.hour)
            assert not seen.get(code,set()) & times
            seen.setdefault(code,set()).update(times)
    assert set(seen)==set(stations.code)
    assert all(times==set(hours) for times in seen.values())
    checks.append("Every station-hour row and its weather/observation pointers independently rechecked")
    candidates=pd.read_csv(O/"candidate_cells.csv")
    for row in candidates.itertuples():
        actual=weather[weather.cell_id.eq(row.cell_id)]
        assert row.cached_hours==len(actual)
    suite=unittest.defaultTestLoader.discover(str(ROOT/"scripts"),pattern="test_weather.py")
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    assert result.wasSuccessful()
    checks.append(f"{result.testsRun} focused boundary/missingness/key regression tests passed")
    report={
        "status":"passed",
        "method":"Independent implementation and output reload, not an external human review.",
        "trigger_rows":len(t),"grid_cell_hours":len(weather),
        "station_hour_rows":station_file.metadata.num_rows,
        "unresolved_trigger_rows":len(unresolved),"missing_planned_cell_hours":pending_count,
        "before":{c:int(v) for c,v in expected_metrics["before"].sum().items()},
        "after":{c:int(v) for c,v in expected_metrics["after"].sum().items()},
        "checks":checks,"unit_tests":result.testsRun}
    (O/"independent_validation.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
