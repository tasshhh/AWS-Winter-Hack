import unittest

import numpy as np
import pandas as pd

from build import OBS_COLUMNS, airport_links, asof_observations, era_join, safe_keys, visibility
from collect import FIELDS, KEYS, cell_id, missing_plan, valid_point


def observations(times, stations=None):
    n = len(times)
    df = pd.DataFrame({c:[None]*n for c in OBS_COLUMNS})
    df["obs"] = pd.to_datetime(times,utc=True,format="ISO8601").astype("datetime64[ns, UTC]")
    df["station"] = stations or ["A"]*n
    df["observation_id"] = [f"obs{i}" for i in range(n)]
    df["ambiguous_same_time"] = False
    return df


def keys(times, codes=None):
    return pd.DataFrame({"_row_id":range(len(times)),
                         "cutoff_utc":pd.to_datetime(times,utc=True,format="ISO8601").astype("datetime64[ns, UTC]"),
                         "station_code":codes or ["RAIL"]*len(times)})


class ObservationSelection(unittest.TestCase):
    def test_radius_includes_30km_and_excludes_just_outside(self):
        source = pd.DataFrame({
            "station":["IN","OUT"],"lat":[28+np.degrees(30/6371),28+np.degrees(30.0001/6371)],
            "lon":[77.0,77.0]})
        directory = pd.DataFrame({"code":["RAIL"],"point_lat":[28.0],"point_lon":[77.0],
                                  "point_eligible":[True]})
        self.assertEqual(airport_links(directory,source).station.tolist(),["IN"])

    def test_exact_and_90_minute_boundaries_and_nanosecond_cutoff(self):
        source = observations(["2026-01-01T10:00:00Z"])
        queries = keys(["2026-01-01T10:00:00Z","2026-01-01T11:30:00Z",
                        "2026-01-01T11:30:00.000000001Z","2026-01-01T09:59:59Z"])
        links = pd.DataFrame({"station_code":["RAIL"],"station":["A"],"km":[30.0]})
        actual = asof_observations(queries,links,source)
        self.assertEqual(actual._row_id.tolist(),[0,1])

    def test_nearest_with_eligible_report_not_nearest_without_report(self):
        source = observations(["2026-01-01T08:00:00Z","2026-01-01T09:30:00Z"],["A","B"])
        links = pd.DataFrame({"station_code":["RAIL","RAIL"],"station":["A","B"],"km":[5.0,12.0]})
        actual = asof_observations(keys(["2026-01-01T10:00:00Z"]),links,source)
        self.assertEqual(actual.station.tolist(),["B"])

    def test_choose_nearest_not_latest_and_never_fill_missing_visibility(self):
        source = observations(["2026-01-01T09:00:00Z","2026-01-01T09:59:00Z"],["A","B"])
        source.loc[1,"vis_m"] = 100
        links = pd.DataFrame({"station_code":["RAIL","RAIL"],"station":["A","B"],"km":[5.0,12.0]})
        actual = asof_observations(keys(["2026-01-01T10:00:00Z"]),links,source)
        self.assertEqual(actual.station.tolist(),["A"])
        self.assertTrue(pd.isna(actual.vis_m.iloc[0]))

    def test_multiple_trains_same_station_overnight_and_missing_location(self):
        source = observations(["2026-01-01T23:30:00Z"])
        queries = keys(["2026-01-02T00:15:00Z"]*3,["RAIL","RAIL","MISSING"])
        links = pd.DataFrame({"station_code":["RAIL"],"station":["A"],"km":[10.0]})
        self.assertEqual(asof_observations(queries,links,source)._row_id.tolist(),[0,1])

    def test_same_time_conflict_not_eligible(self):
        source = observations(["2026-01-01T10:00:00Z"])
        source["ambiguous_same_time"] = True
        links = pd.DataFrame({"station_code":["RAIL"],"station":["A"],"km":[5.0]})
        self.assertTrue(asof_observations(keys(["2026-01-01T10:00:00Z"]),links,source).empty)


class VisibilityAndKeys(unittest.TestCase):
    def test_visibility_sentinels_and_cavok(self):
        self.assertEqual(visibility("VIDP 010000Z 00000KT 0000 FG")[1:4],("below_50",0,50))
        self.assertEqual(visibility("VIDP 010000Z 00000KT 9999 NSC")[1:4],
                         ("at_least_10000",10000,np.nan))
        value,flag,lower,upper,cavok = visibility("VIDP 010000Z 00000KT CAVOK")
        self.assertTrue(np.isnan(value) and np.isnan(upper) and cavok)
        self.assertEqual(lower,10000)
        self.assertEqual(flag,"cavok_at_least_10000")

    def test_metric_visibility_threshold_and_weather_not_fog_inference(self):
        self.assertEqual(visibility("VIDP 010000Z 12003KT 1000 HZ")[0],1000)
        self.assertEqual(visibility("VIDP 010000Z 12003KT 0900 BR")[0],900)
        self.assertEqual(visibility("VIDP 010000Z 12003K 1000 HZ")[0],1000)
        self.assertEqual(visibility("VIDP 010000Z VRB02KT 090V180 9999NDV")[1],"at_least_10000")
        self.assertEqual(visibility("VIDP 010000Z 00000KT 2000 TEMPO CAVOK")[0],2000)
        self.assertEqual(visibility("missing report")[1],"unparsed")

    def test_report_time_not_train_date_and_audit_columns_excluded(self):
        source = pd.DataFrame({
            "train_no":["01025"],"date":["2026-01-31"],"station_code":["ON"],
            "reconstructed_seq":pd.Series([4],dtype="Int64"),
            "reported_at_ist":pd.to_datetime(["2026-02-03T11:46:25.815335+05:30"]).tz_convert("Asia/Kolkata"),
            "split":["test"],"j":["private"],"source_batch":["test"],"downstream_pairs":[999]})
        actual = safe_keys(source)
        self.assertEqual(actual.train_no.iloc[0],"01025")
        self.assertEqual(actual.hour.iloc[0],pd.Timestamp("2026-02-03T06:00:00Z"))
        self.assertFalse({"split","j","source_batch","downstream_pairs"} & set(actual.columns))

    def test_no_grid_mapping_no_row_loss(self):
        base = keys(["2026-01-01T10:01:00Z","2026-01-01T10:01:00Z"],["RAIL","MISSING"])
        base["hour"] = base.cutoff_utc.dt.floor("h")
        s = pd.DataFrame({"code":["RAIL","MISSING"],"cell_id":["era5-v1:28.00:77.00",None],
                          "location_status":["accepted","unresolved"]})
        weather = pd.DataFrame({"cell_id":["era5-v1:28.00:77.00"],
                                "hour":pd.to_datetime(["2026-01-01T10:00:00Z"]).astype("datetime64[ns, UTC]"),
                                **{f:[1.0] for f in FIELDS}})
        result = era_join(base,s,weather)
        self.assertEqual(len(result),2)
        self.assertTrue(result.loc[1,FIELDS].isna().all())
        with self.assertRaises(pd.errors.MergeError):
            era_join(base,s,pd.concat([weather,weather]))

    def test_invalid_point_and_namespaced_identity(self):
        self.assertFalse(valid_point(1,1))
        self.assertTrue(valid_point(28.89515,76.4653351))
        self.assertNotEqual(cell_id(28.5,77),cell_id(28.5,77.25))
        self.assertTrue(cell_id(28.5,77).startswith("era5-v1:"))

    def test_only_missing_contiguous_intervals(self):
        hours = pd.date_range("2026-01-01",periods=72,freq="h",tz="UTC").as_unit("ns")
        grid = pd.DataFrame({"cell_id":["X"],"grid_lat":[28.0],"grid_lon":[77.0],
                             "priority_rank":[0],"priority_12004":[True]})
        weather = pd.DataFrame({"cell_id":["X"]*24,"hour":hours[24:48],
                                **{f:[1.0]*24 for f in FIELDS}})
        plan = missing_plan(grid,hours,weather)
        self.assertEqual([(r["start_date"],r["end_date"],r["missing_hours"]) for r in plan],
                         [("2026-01-01","2026-01-01",24),("2026-01-03","2026-01-03",24)])

    def test_missing_variable_requires_only_its_incomplete_day(self):
        hours = pd.date_range("2026-01-01",periods=48,freq="h",tz="UTC").as_unit("ns")
        grid = pd.DataFrame({"cell_id":["X"],"grid_lat":[28.0],"grid_lon":[77.0],
                             "priority_rank":[0],"priority_12004":[True]})
        weather = pd.DataFrame({"cell_id":["X"]*48,"hour":hours,**{f:[1.0]*48 for f in FIELDS}})
        weather.loc[30,"temperature_2m"] = np.nan
        plan = missing_plan(grid,hours,weather)
        self.assertEqual([(r["start_date"],r["end_date"],r["missing_hours"]) for r in plan],
                         [("2026-01-02","2026-01-02",1)])


if __name__ == "__main__":
    unittest.main(verbosity=2)
