"""Normalise each fetched source into one stop-level table per source.

    py scripts/timetable/normalize.py [source ...]

Writes data/timetable/normalized/<source>.parquet. One row is one train calling at, or
passing, NDLS, GZB, UMB, LDH or LKO: one row per timetable entry for published sources
and one row per run for observed sources. arr_min and dep_min are clock minutes
(0-1439); arr_day and dep_day count days after the origin date. Sources are never
merged or used to fill each other's gaps.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import tarfile
import zipfile
from datetime import datetime

import numpy as np
import pandas as pd

from common import (LOCAL_MASTER, NORM, RAW, SOURCE_META, STATIONS, clock_to_min, days_to_mask,
                    rollover, write_parquet)

S = set(STATIONS)
AMBIGUOUS_LUCKNOW = "LKO/LJN?"
COLUMNS = ["source", "timetable_class", "train_no", "station_code", "variant", "run_date", "status",
           "role", "stop_kind", "arr_min", "dep_min", "arr_day", "dep_day", "origin_mask",
           "valid_from", "valid_to", "valid_mmdd", "train_type", "note"]
NUMERIC = ("arr_min", "dep_min", "arr_day", "dep_day")


def _role(i: int, n: int) -> str:
    return "origin" if i == 0 else "terminal" if i == n - 1 else "intermediate"


def _split(total):
    """Total minutes after origin midnight -> (clock minutes, day offset)."""
    if total is None or total != total:
        return None, None
    return int(total) % 1440, int(total) // 1440


def _clean(v):
    return None if v is None or v != v else int(v)


def _finish(df: pd.DataFrame, source: str) -> pd.DataFrame:
    for c in COLUMNS:
        if c not in df:
            df[c] = None
    df = df[COLUMNS].copy()
    df["source"] = source
    df["timetable_class"] = SOURCE_META[source]["timetable_class"]
    for c in COLUMNS:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64") if c in NUMERIC else df[c].astype("string")
    return df.sort_values(["station_code", "train_no", "run_date", "variant"]).reset_index(drop=True)


def ntes_2025_11() -> pd.DataFrame:
    def parse_date(s):
        try:
            return datetime.strptime(s.strip(), "%d-%b-%Y").date().isoformat()
        except (AttributeError, ValueError):
            return None

    rows = []
    with tarfile.open(RAW / "ntes_cache_2025_11" / "indianrailways-gtfs.tar.gz") as tf:
        for m in tf:
            if not (m.isfile() and "/cache-data/" in m.name and "/searches/" not in m.name and m.name.endswith(".json")):
                continue
            j = json.load(tf.extractfile(m))
            p = ((j or {}).get("pd") or {}).get("trainServiceProfile")
            if not p:
                continue
            ptt = p.get("vTrainServiceSchedulePTT") or []
            wtt = p.get("vTrainServiceScheduleWTT") or []
            base = dict(train_no=p["trainNo"], origin_mask=days_to_mask(p.get("daysOfRunFromSourceNumeric")),
                        valid_from=parse_date(p.get("validFrom")), valid_to=parse_date(p.get("validTo")),
                        train_type=p.get("trainType"))
            for i, x in enumerate(ptt):
                if x["station"] not in S:
                    continue
                a, d = clock_to_min(x.get("pttArrivalTimeHHMM")), clock_to_min(x.get("pttDepartureTimeHHMM"))
                rows.append(dict(base, station_code=x["station"], variant="PTT", role=_role(i, len(ptt)),
                                 stop_kind="halt", arr_min=a, dep_min=d,
                                 arr_day=None if a is None else x["pttArrivalDayCount"] - 1,
                                 dep_day=None if d is None else x["pttDepartureDayCount"] - 1))
            # The working timetable adds points the train passes or stops at without a public halt.
            public = {x["station"] for x in ptt}
            clocks = []
            for x in wtt:
                clocks += [clock_to_min(x.get("WTT_STA")), clock_to_min(x.get("WTT_STD"))]
            rolled = rollover(clocks)
            for k, x in enumerate(wtt):
                if x["station"] not in S or x["station"] in public:
                    continue
                (a, ad), (d, dd) = _split(rolled[2 * k]), _split(rolled[2 * k + 1])
                kind = "pass" if a is None or d is None or rolled[2 * k] == rolled[2 * k + 1] else "technical"
                rows.append(dict(base, station_code=x["station"], variant="WTT", role=_role(k, len(wtt)),
                                 stop_kind=kind, arr_min=a, dep_min=d, arr_day=ad, dep_day=dd,
                                 note="working timetable only"))
    return pd.DataFrame(rows)


def ntes_gtfs_2026_08() -> pd.DataFrame:
    with zipfile.ZipFile(RAW / "ntes_gtfs_2026_08" / "gtfs.zip") as z:
        st = pd.read_csv(z.open("stop_times.txt"), dtype=str,
                         usecols=["trip_id", "arrival_time", "departure_time", "stop_id", "stop_sequence"])
        trips = pd.read_csv(z.open("trips.txt"), dtype=str, usecols=["trip_id", "service_id"])
        cal = pd.read_csv(z.open("calendar.txt"), dtype=str)
    st["q"] = st.stop_sequence.astype(int)
    st = st.join(st.groupby("trip_id").q.agg(["min", "max"]), on="trip_id")
    st = st[st.stop_id.isin(S)].merge(trips, on="trip_id", how="left")
    days = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
    cal["origin_mask"] = cal[days].agg("".join, axis=1)
    for c in ("start_date", "end_date"):
        cal[c] = pd.to_datetime(cal[c], format="%Y%m%d").dt.strftime("%Y-%m-%d")
    st = st.merge(cal[["service_id", "origin_mask", "start_date", "end_date"]], on="service_id", how="left")
    arr = [_split(clock_to_min(v)) for v in st.arrival_time]
    dep = [_split(clock_to_min(v)) for v in st.departure_time]
    return pd.DataFrame({
        "train_no": st.trip_id.values, "station_code": st.stop_id.values,
        "role": np.where(st.q == st["min"], "origin", np.where(st.q == st["max"], "terminal", "intermediate")),
        "stop_kind": "halt", "arr_min": [a for a, _ in arr], "arr_day": [d for _, d in arr],
        "dep_min": [a for a, _ in dep], "dep_day": [d for _, d in dep],
        "origin_mask": st.origin_mask.values, "valid_from": st.start_date.values, "valid_to": st.end_date.values,
        "note": "GTFS sets arrival = departure at the origin and terminal",
    })


def tag_2026() -> pd.DataFrame:
    tag = json.loads(gzip.decompress((RAW / "tag_2026" / "tag2026.json.gz").read_bytes()))
    rows = []
    for t in tag["trains"]:
        stops, valid = t["stops"], t.get("valid")
        variant = "all-year" if not valid else ("monsoon" if valid["from"] == "06-10" else "regular")
        for i, (code, name, arr, dep, day, _km) in enumerate(stops):
            # TAG prints a shared column for Lucknow (NR, LKO) and Lucknow Jn. (NER, LJN); the
            # parser leaves its code null, so these rows are kept apart rather than guessed.
            ambiguous = code is None and re.sub(r"[\s/]", "", (name or "").lower()) == "lucknowlucknowjn."
            if code not in S and not ambiguous:
                continue
            a, d = clock_to_min(arr), clock_to_min(dep)
            first = None if day is None else day - 1  # day of arrival, or of departure at the origin
            rows.append(dict(
                train_no=t["n"], station_code=code if code in S else AMBIGUOUS_LUCKNOW, variant=variant,
                role=_role(i, len(stops)), stop_kind="halt", arr_min=a, dep_min=d,
                arr_day=first if a is not None else None,
                dep_day=None if first is None or d is None else first + (1 if a is not None and d < a else 0),
                origin_mask=days_to_mask(t.get("days")),
                valid_mmdd=f"{valid['from']}..{valid['to']}" if valid else None,
                train_type=t.get("type"), note=f"TAG station name: {name}" if ambiguous else None))
    return pd.DataFrame(rows)


def railgrid_2026_12() -> pd.DataFrame:
    routes = json.loads(gzip.decompress((RAW / "railgrid_2026_12" / "routes.json.gz").read_bytes()))
    recs = json.loads((RAW / "railgrid_2026_12" / "train-running-days.json").read_text(encoding="utf-8"))["records"]
    rows = []
    for train, stops in routes.items():
        rec = recs.get(train) or {}
        if rec.get("train_status") != "ACTIVE":
            continue
        for x in stops:
            if x["code"] not in S:
                continue
            a, d = clock_to_min(x.get("arr")), clock_to_min(x.get("dep"))
            rows.append(dict(
                train_no=train, station_code=x["code"], stop_kind="halt",
                role={"ORIGIN": "origin", "DESTINATION": "terminal"}.get(x["type"], "intermediate"),
                arr_min=a, dep_min=d, arr_day=x.get("day") if a is not None else None,
                dep_day=x.get("dep_day") if d is not None else None,
                origin_mask=days_to_mask(rec.get("operating_days")), note=rec.get("operating_days_status")))
    return pd.DataFrame(rows)


def _pjay(folder: str) -> pd.DataFrame:
    frames = []
    for p in sorted((RAW / folder).glob("*.parquet")):
        d = pd.read_parquet(p, columns=["train_number", "category", "start_date", "status", "seq", "station_code",
                                        "scheduled_arrival", "scheduled_departure"])
        for c in ("train_number", "category", "status", "station_code"):
            d[c] = d[c].astype("string")
        # A run is stored whole in the file of the day it finished, so its first and last
        # stops are known before keeping only the five stations.
        d = d.join(d.groupby(["train_number", "start_date"]).seq.agg(["min", "max"]), on=["train_number", "start_date"])
        frames.append(d[d.station_code.isin(S)])
    d = pd.concat(frames, ignore_index=True)
    start = pd.to_datetime(d.start_date)
    out = pd.DataFrame({
        "train_no": d.train_number, "station_code": d.station_code, "run_date": d.start_date,
        "status": d.status, "train_type": d.category.replace("", pd.NA), "stop_kind": "halt",
        "role": np.where(d.seq == d["min"], "origin", np.where(d.seq == d["max"], "terminal", "intermediate")),
    })
    for k, col in (("arr", "scheduled_arrival"), ("dep", "scheduled_departure")):
        ts = d[col].dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
        out[f"{k}_min"] = ts.dt.hour * 60 + ts.dt.minute
        out[f"{k}_day"] = (ts.dt.normalize() - start).dt.days
    return out


def pjay_hist() -> pd.DataFrame:
    return _pjay("pjay_hist")


def pjay_curr() -> pd.DataFrame:
    return _pjay("pjay_curr")


def yadav_runs() -> pd.DataFrame:
    d = pd.read_parquet(RAW / "yadav_runs" / "extract.parquet")
    start = pd.to_datetime(d.date)
    out = pd.DataFrame({
        "train_no": d.train_no, "station_code": d.station_code, "run_date": d.date, "train_type": d.train_type,
        "role": np.where(d.station_code == d.run_origin, "origin",
                         np.where(d.station_code == d.run_terminal, "terminal", "intermediate")),
        "stop_kind": np.where(d.halts_here == "1", "halt", "pass"),
        "note": np.where(d.seq.isna(), "blank seq in source", None),
    })
    for k, name in (("arr", "arrival"), ("dep", "departure")):
        out[f"{k}_min"] = [clock_to_min(v) for v in d[f"sch_{name}"]]
        day = pd.to_datetime(d[f"sch_{name}_date"], format="%d %b %Y", errors="coerce")
        out[f"{k}_day"] = (day - start).dt.days
    return out


def local_schedule() -> pd.DataFrame:
    d = pd.read_parquet(LOCAL_MASTER / "schedule.parquet", columns=["train_no", "date", "station_code", "sch_arrival_ist"])
    d["ts"] = d.sch_arrival_ist.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    d = d.join(d.groupby(["train_no", "date"]).ts.agg(["min", "max"]), on=["train_no", "date"])
    d = d[d.station_code.isin(S)]
    return pd.DataFrame({
        "train_no": d.train_no, "station_code": d.station_code, "run_date": d.date, "stop_kind": "halt",
        "role": np.where(d.ts == d["min"], "origin", np.where(d.ts == d["max"], "terminal", "intermediate")),
        "arr_min": d.ts.dt.hour * 60 + d.ts.dt.minute,
        "arr_day": (d.ts.dt.normalize() - pd.to_datetime(d.date)).dt.days,
        "note": "source has scheduled arrival only",
    })


def datameet_2016() -> pd.DataFrame:
    d = pd.DataFrame(json.loads((RAW / "datameet_2016" / "schedules.json").read_text(encoding="utf-8")))
    d = d[d.station_code.isin(S)]
    a = pd.array([clock_to_min(v) for v in d.arrival], dtype="Int64")
    dp = pd.array([clock_to_min(v) for v in d.departure], dtype="Int64")
    day = pd.array(d.day.values, dtype="Int64") - 1
    # No stop sequence and no running days; arrival == departure can be a halt or a pass.
    return pd.DataFrame({
        "train_no": d.train_number.str.zfill(5).values, "station_code": d.station_code.values,
        "role": "unknown", "stop_kind": "unknown", "arr_min": a, "dep_min": dp,
        "arr_day": pd.array(np.where(pd.isna(a), pd.NA, day), dtype="Int64"),
        "dep_day": pd.array(np.where(pd.isna(dp), pd.NA, day + ((dp < a).fillna(False)).astype("Int64")), dtype="Int64"),
    })


def ogd_2017() -> pd.DataFrame:
    o = pd.read_csv(RAW / "ogd_2017" / "Train_details_22122017.csv", dtype=str)
    o = o[o.SEQ.str.fullmatch(r"\d+", na=False)].copy()  # 5 rows have shifted columns
    o["q"] = o.SEQ.astype(int)
    o["train"] = o["Train No"].str.zfill(5)
    o = o.sort_values(["train", "q"])
    o = o.join(o.groupby("train").q.agg(["min", "max"]), on="train")
    o["a"] = [clock_to_min(v) for v in o["Arrival time"]]
    o["d"] = [clock_to_min(v) for v in o["Departure Time"]]
    # 00:00:00 is printed for the origin arrival and terminal departure.
    o.loc[(o.q == o["min"]) & (o["Arrival time"] == "00:00:00"), "a"] = None
    o.loc[(o.q == o["max"]) & (o["Departure Time"] == "00:00:00"), "d"] = None
    rows = []
    for train, g in o.groupby("train", sort=False):
        clocks = []
        for a, d in zip(g.a, g.d):
            clocks += [_clean(a), _clean(d)]
        rolled = rollover(clocks)
        for k, (code, q, lo, hi) in enumerate(zip(g["Station Code"], g.q, g["min"], g["max"])):
            if code not in S:
                continue
            (a, ad), (d, dd) = _split(rolled[2 * k]), _split(rolled[2 * k + 1])
            rows.append(dict(train_no=train, station_code=code, stop_kind="halt", arr_min=a, dep_min=d,
                             arr_day=ad, dep_day=dd,
                             role="origin" if q == lo else "terminal" if q == hi else "intermediate"))
    return pd.DataFrame(rows)


BUILDERS = {
    "ntes_2025_11": ntes_2025_11, "ntes_gtfs_2026_08": ntes_gtfs_2026_08, "tag_2026": tag_2026,
    "railgrid_2026_12": railgrid_2026_12, "pjay_hist": pjay_hist, "yadav_runs": yadav_runs,
    "pjay_curr": pjay_curr, "datameet_2016": datameet_2016, "ogd_2017": ogd_2017,
    "local_schedule": local_schedule,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sources", nargs="*", help=", ".join(BUILDERS))
    args = ap.parse_args()
    unknown = set(args.sources) - set(BUILDERS)
    if unknown:
        ap.error(f"unknown source(s): {', '.join(sorted(unknown))}")
    for name in args.sources or BUILDERS:
        df = _finish(BUILDERS[name](), name)
        write_parquet(df, NORM / f"{name}.parquet")
        print(f"{name}: {len(df):,} rows, {df.train_no.nunique():,} trains", flush=True)


if __name__ == "__main__":
    main()
