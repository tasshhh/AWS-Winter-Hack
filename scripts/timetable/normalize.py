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
from functools import lru_cache

import numpy as np
import pandas as pd

from common import (AMBIGUOUS_NO_TIME, AMBIGUOUS_PASS, CONFIRMED_HALT, CONFIRMED_PASS, INFERRED_PASS,
                    LISTED_UNFLAGGED, LOCAL_MASTER, LOCAL_V1_ROWS, NORM, NTES_ARCHIVE, RAW, SOURCE_META,
                    STATIONS, TECHNICAL_STOP, UNASSIGNED, clock_to_min, days_to_mask, rollover, write_parquet)

S = set(STATIONS)
AMBIGUOUS_LUCKNOW = "LKO/LJN?"
COLUMNS = ["source", "timetable_class", "train_no", "station_code", "variant", "run_date", "status",
           "role", "stop_status", "pass_rule", "review_flag", "arr_min", "dep_min", "arr_day", "dep_day",
           "origin_mask", "valid_from", "valid_to", "valid_mmdd", "train_type", "note"]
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


def flagged_status(role: str, halt: bool | None) -> str:
    """Status of one listed point. halt is True when the source flags a public halt, False when
    it flags a non-halt, and None when it carries no such flag. Origins and terminals are public
    stops by definition, so they are never pass-through."""
    if role in ("origin", "terminal") or halt is True:
        return CONFIRMED_HALT
    if halt is False:
        return CONFIRMED_PASS
    return LISTED_UNFLAGGED


def wtt_status(arr_total, dep_total) -> str:
    """Working-timetable points that are not public stops carry no halt flag. A single time, or a
    departure before the arrival, gives no usable pair of times. Equal times do not show whether the
    train stops; inferred_pass_check decides whether such a point is an inferred pass."""
    if arr_total is None or dep_total is None or dep_total < arr_total:
        return AMBIGUOUS_NO_TIME
    if arr_total == dep_total:
        return AMBIGUOUS_PASS
    return TECHNICAL_STOP


# pass_rule outcomes for an intermediate point with equal scheduled times. Only "inferred_pass" changes
# the stop status; the others record why the rule could not be applied.
PASS_RULE_OUTCOMES = ("inferred_pass", "in_ptt", "not_in_wtt", "no_ptt", "no_wtt", "no_ntes_profile",
                      "outside_ntes_validity")


def inferred_pass_check(role, equal_times, station, ref: dict | None, on_date: str | None = None) -> str | None:
    """Decision rule 3. An intermediate point is an inferred pass when its scheduled arrival and departure
    are identical, the station appears in the train's NTES working timetable (WTT), and it is absent from
    the train's available public timetable (PTT). Origins and destinations are excluded. Returns None
    when the rule does not apply (not intermediate, or times differ or are missing)."""
    if role != "intermediate" or equal_times is not True:
        return None
    if not ref:
        return "no_ntes_profile"
    if not ref["ptt"]:
        return "no_ptt"
    if on_date is not None and ((ref["valid_from"] and on_date < ref["valid_from"])
                                or (ref["valid_to"] and on_date > ref["valid_to"])):
        return "outside_ntes_validity"
    if station in ref["ptt"]:
        return "in_ptt"
    if not ref["wtt"]:
        return "no_wtt"
    if station not in ref["wtt"]:
        return "not_in_wtt"
    return "inferred_pass"


def gtfs_halt_flag(pickup, drop_off) -> bool | None:
    """GTFS: regular pickup or drop-off (0) marks a passenger stop; no pickup and no drop-off (1) does not."""
    p, q = str(pickup), str(drop_off)
    if "0" in (p, q):
        return True
    if p == "1" and q == "1":
        return False
    return None


def _finish(df: pd.DataFrame, source: str) -> pd.DataFrame:
    if "stop_status" not in df:
        df["stop_status"] = [flagged_status(r, None) for r in df.role]
    for c in COLUMNS:
        if c not in df:
            df[c] = None
    df = df[COLUMNS].copy()
    df["source"] = source
    df["timetable_class"] = SOURCE_META[source]["timetable_class"]
    for c in COLUMNS:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64") if c in NUMERIC else df[c].astype("string")
    return df.sort_values(["station_code", "train_no", "run_date", "variant"]).reset_index(drop=True)


def _parse_ntes_date(s):
    try:
        return datetime.strptime(s.strip(), "%d-%b-%Y").date().isoformat()
    except (AttributeError, ValueError):
        return None


def _ntes_profiles():
    """Every train profile in the pinned NTES archive, all zones, streamed from the raw tar.gz."""
    with tarfile.open(NTES_ARCHIVE) as tf:
        for m in tf:
            if not (m.isfile() and "/cache-data/" in m.name and "/searches/" not in m.name and m.name.endswith(".json")):
                continue
            p = ((json.load(tf.extractfile(m)) or {}).get("pd") or {}).get("trainServiceProfile")
            if p:
                yield p


def ntes_2025_11() -> pd.DataFrame:
    rows = []
    for p in _ntes_profiles():
        ptt = p.get("vTrainServiceSchedulePTT") or []
        wtt = p.get("vTrainServiceScheduleWTT") or []
        base = dict(train_no=p["trainNo"], origin_mask=days_to_mask(p.get("daysOfRunFromSourceNumeric")),
                    valid_from=_parse_ntes_date(p.get("validFrom")), valid_to=_parse_ntes_date(p.get("validTo")),
                    train_type=p.get("trainType"))
        for i, x in enumerate(ptt):
            if x["station"] not in S:
                continue
            a, d = clock_to_min(x.get("pttArrivalTimeHHMM")), clock_to_min(x.get("pttDepartureTimeHHMM"))
            # pttStoppage is the source's own stop flag. A zero stop time does not change it.
            stoppage = x.get("pttStoppage")
            role = _role(i, len(ptt))
            rows.append(dict(base, station_code=x["station"], variant="PTT", role=role,
                             stop_status=flagged_status(role, None if stoppage is None else stoppage != 0),
                             arr_min=a, dep_min=d,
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
            role = _role(k, len(wtt))
            status = wtt_status(rolled[2 * k], rolled[2 * k + 1])
            # The point is in this profile's WTT and absent from its PTT by construction.
            rule = None
            if status == AMBIGUOUS_PASS:
                rule = inferred_pass_check(role, True, x["station"],
                                           {"ptt": public, "wtt": {y["station"] for y in wtt},
                                            "valid_from": None, "valid_to": None})
                if rule == "inferred_pass":
                    status = INFERRED_PASS
            rows.append(dict(base, station_code=x["station"], variant="WTT", role=role, stop_status=status,
                             pass_rule=rule, arr_min=a, dep_min=d, arr_day=ad, dep_day=dd,
                             note="working timetable only"))
    return pd.DataFrame(rows)


@lru_cache(maxsize=1)
def ntes_reference() -> dict[str, dict]:
    """Per NTES train: PTT and WTT station sets, route origin and terminal (first and last PTT station),
    the origin's PTT arrival and departure clock strings, and validity dates. Used to identify local
    origins and terminals and to apply the inferred-pass rule; no time value is copied into a source."""
    ref: dict[str, dict] = {}
    for p in _ntes_profiles():
        ptt = p.get("vTrainServiceSchedulePTT") or []
        wtt = p.get("vTrainServiceScheduleWTT") or []
        ref[p["trainNo"]] = {
            "ptt": frozenset(x["station"] for x in ptt), "wtt": frozenset(x["station"] for x in wtt),
            "origin": ptt[0]["station"] if ptt else None, "terminal": ptt[-1]["station"] if ptt else None,
            "origin_ptt_arrival": ptt[0].get("pttArrivalTimeHHMM") if ptt else None,
            "origin_ptt_departure": ptt[0].get("pttDepartureTimeHHMM") if ptt else None,
            "valid_from": _parse_ntes_date(p.get("validFrom")), "valid_to": _parse_ntes_date(p.get("validTo")),
        }
    return ref


def apply_inferred_pass(out: pd.DataFrame, equal_times, ref: dict[str, dict], dates) -> pd.DataFrame:
    """Set pass_rule and the resulting stop status. equal_times is True only when the source's own
    scheduled arrival and departure are identical (same clock and same day), and None when unknown.

    inferred_pass: the rule holds. Equal-time intermediate rows the PTT does not list but the rule cannot
    confirm (no WTT, or absent from it too) become ambiguous passing points: the absence from the public
    timetable contradicts a halt, and nothing confirms a pass. Rows the PTT lists keep their status, so a
    zero dwell at a public halt stays a halt."""
    rule = [inferred_pass_check(r, None if e is None or e != e else bool(e), s, ref.get(t), d)
            for r, e, s, t, d in zip(out.role, equal_times, out.station_code, out.train_no, dates)]
    rule = pd.Series(rule, index=out.index, dtype="object")
    if "stop_status" not in out:
        out["stop_status"] = [flagged_status(r, None) for r in out.role]
    out["pass_rule"] = rule
    out.loc[rule.eq("inferred_pass").to_numpy(), "stop_status"] = INFERRED_PASS
    out.loc[rule.isin(["no_wtt", "not_in_wtt"]).to_numpy(), "stop_status"] = AMBIGUOUS_PASS
    return out


def ntes_gtfs_2026_08() -> pd.DataFrame:
    with zipfile.ZipFile(RAW / "ntes_gtfs_2026_08" / "gtfs.zip") as z:
        st = pd.read_csv(z.open("stop_times.txt"), dtype=str,
                         usecols=["trip_id", "arrival_time", "departure_time", "stop_id", "stop_sequence",
                                  "pickup_type", "drop_off_type"])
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
    roles = np.where(st.q == st["min"], "origin", np.where(st.q == st["max"], "terminal", "intermediate"))
    return pd.DataFrame({
        "train_no": st.trip_id.values, "station_code": st.stop_id.values, "role": roles,
        "stop_status": [flagged_status(r, gtfs_halt_flag(p, q)) for r, p, q in
                        zip(roles, st.pickup_type.values, st.drop_off_type.values)],
        "arr_min": [a for a, _ in arr], "arr_day": [d for _, d in arr],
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
                role=_role(i, len(stops)), arr_min=a, dep_min=d,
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
            role = {"ORIGIN": "origin", "DESTINATION": "terminal"}.get(x["type"], "intermediate")
            # RailGrid gives a halt duration for scheduled halts; a missing value is not a pass flag.
            rows.append(dict(
                train_no=train, station_code=x["code"], role=role,
                stop_status=flagged_status(role, True if x.get("halt") else None),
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
        "status": d.status, "train_type": d.category.replace("", pd.NA),
        "role": np.where(d.seq == d["min"], "origin", np.where(d.seq == d["max"], "terminal", "intermediate")),
    })
    for k, col in (("arr", "scheduled_arrival"), ("dep", "scheduled_departure")):
        ts = d[col].dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
        out[f"{k}_min"] = ts.dt.hour * 60 + ts.dt.minute
        out[f"{k}_day"] = (ts.dt.normalize() - start).dt.days
    return out


def pjay_hist() -> pd.DataFrame:
    # Same period as the NTES 2025-11 snapshot, so its PTT and WTT are the corresponding timetables.
    out = _pjay("pjay_hist")
    equal = (out.arr_min == out.dep_min) & (out.arr_day == out.dep_day)
    equal = equal.astype(object).where(out.arr_min.notna() & out.dep_min.notna(), None)
    return apply_inferred_pass(out, equal, ntes_reference(), out.run_date)


def pjay_curr() -> pd.DataFrame:
    # December 2026: no corresponding working timetable is available, so the inferred-pass rule is not applied.
    return _pjay("pjay_curr")


def blank_seq_classes(d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Classify Yadav rows with a blank seq against the sequenced row of the same run and station.

    echo: same four scheduled time fields (observation columns may differ); conflict: different times;
    single: no sequenced row. Rows with a seq are in none of the three."""
    key = ["train_no", "date", "station_code"]
    times = ["sch_arrival", "sch_arrival_date", "sch_departure", "sch_departure_date"]
    valid = d.loc[d.seq.notna()].drop_duplicates(key)[key + times]
    m = d[key + times].reset_index(drop=True).merge(valid, on=key, how="left", suffixes=("", "_v"))
    blank = d.seq.isna().to_numpy()
    has_valid = m.sch_arrival_v.notna().to_numpy()
    same_times = np.logical_and.reduce([(m[c] == m[c + "_v"]).fillna(False).to_numpy(bool) for c in times])
    return blank & has_valid & same_times, blank & has_valid & ~same_times, blank & ~has_valid


def yadav_runs() -> pd.DataFrame:
    d = pd.read_parquet(RAW / "yadav_runs" / "extract.parquet").reset_index(drop=True)
    start = pd.to_datetime(d.date)
    echo, conflict, single = blank_seq_classes(d)
    out = pd.DataFrame({
        "train_no": d.train_no, "station_code": d.station_code, "run_date": d.date, "train_type": d.train_type,
        "role": np.where(d.station_code == d.run_origin, "origin",
                         np.where(d.station_code == d.run_terminal, "terminal", "intermediate")),
        "note": np.select([echo, conflict, single],
                          ["blank seq in source; repeats the sequenced row (dropped as duplicate when dated)",
                           "blank seq in source; times conflict with the sequenced row",
                           "blank seq in source; no sequenced row for this run and station"], default=None),
        "review_flag": np.select([echo, conflict, single],
                                 ["blank_seq_echo", "blank_seq_time_conflict", "blank_seq_no_sequenced_row"],
                                 default=None),
    })
    # halts_here is the source's own flag: "1" halt, "0" pass-through.
    out["stop_status"] = [flagged_status(r, {"1": True, "0": False}.get(h)) for r, h in zip(out.role, d.halts_here)]
    for k, name in (("arr", "arrival"), ("dep", "departure")):
        out[f"{k}_min"] = [clock_to_min(v) for v in d[f"sch_{name}"]]
        day = pd.to_datetime(d[f"sch_{name}_date"], format="%d %b %Y", errors="coerce")
        out[f"{k}_day"] = (day - start).dt.days
    equal = ((d.sch_arrival == d.sch_departure) & (d.sch_arrival_date == d.sch_departure_date)
             & d.sch_arrival.notna() & d.sch_arrival_date.notna())
    return apply_inferred_pass(out, equal.astype(object).where(d.sch_arrival.notna(), None), ntes_reference(), d.date)


def _origin_station(v) -> str | None:
    return v.get("origin") if isinstance(v, dict) else v


def _terminal_station(v) -> str | None:
    return v.get("terminal") if isinstance(v, dict) else None


def local_schedule_rows(d: pd.DataFrame, ref: dict) -> pd.DataFrame:
    """d holds train_no, date, station_code and ts (one naive IST timestamp per call) for every
    station of each run, and optionally equal_times (True when the run's scheduled arrival and departure
    at that call are identical, None when unknown). Roles are taken from the whole run before the five
    stations are kept. ref maps train_no to its NTES reference (ntes_reference) or to its origin station.

    The local source stores one scheduled timestamp per call, under an arrival column, and no departure.
    A run's timestamp at its NTES route origin is that train's scheduled departure, and is kept as an
    origin. This holds for the earliest timestamp of a multi-call run and for the only timestamp of a
    single-call run. No actual (observed) time is ever read or inferred here. Other timestamps are
    arrivals; no departure is recorded for them. A run whose earliest timestamp is at a station other than
    the NTES origin starts mid-route, so it is an arrival. A single-call run at its NTES route terminal is a
    terminal arrival; a single-call run elsewhere has no inferable role and is not counted as a movement.
    An origin whose clock differs from the NTES PTT departure keeps the local value and is flagged
    (review_flag); both values are in metrics/local_origin_disagreements.csv."""
    d = d.join(d.groupby(["train_no", "date"]).ts.agg(["min", "max", "size"]), on=["train_no", "date"])
    d = d[d.station_code.isin(S)].copy()
    at_route_origin = np.array([_origin_station(ref.get(t)) == s for t, s in zip(d.train_no, d.station_code)], dtype=bool)
    at_route_terminal = np.array([_terminal_station(ref.get(t)) == s for t, s in zip(d.train_no, d.station_code)], dtype=bool)
    single = (d["size"] == 1).to_numpy()
    first = (d.ts == d["min"]).to_numpy()
    last = (d.ts == d["max"]).to_numpy()
    origin = at_route_origin & (first | single)
    unknown = single & ~at_route_origin & ~at_route_terminal
    mid_route_start = first & ~at_route_origin & ~single
    terminal = (last & ~origin & ~single) | (single & ~at_route_origin & at_route_terminal)
    role = np.select([origin, unknown, terminal], ["origin", "unknown", "terminal"], default="intermediate")
    clock = (d.ts.dt.hour * 60 + d.ts.dt.minute).to_numpy()
    day = (d.ts.dt.normalize() - pd.to_datetime(d.date)).dt.days.to_numpy()
    ntes_dep = np.array([clock_to_min(v.get("origin_ptt_departure")) if isinstance(v, dict) else None
                         for v in (ref.get(t) for t in d.train_no)], dtype=object)
    disagree = origin & np.array([n is not None and n != c for n, c in zip(ntes_dep, clock)], dtype=bool)
    note = np.select(
        [origin, unknown, mid_route_start],
        ["origin: scheduled timestamp used as scheduled departure (run starts at NTES route origin)",
         "single-call run away from the NTES origin and terminal: role not inferable",
         "run starts mid-route (not the NTES origin): arrival only"],
        default="arrival only; departure not recorded")
    v1_blank = d["v1_seq_missing"].fillna(False).to_numpy(bool) if "v1_seq_missing" in d else np.zeros(len(d), bool)
    out = pd.DataFrame({
        "train_no": d.train_no.to_numpy(), "station_code": d.station_code.to_numpy(),
        "run_date": d.date.to_numpy(), "role": role,
        "stop_status": np.select([unknown, np.isin(role, ["origin", "terminal"])], [UNASSIGNED, CONFIRMED_HALT],
                                 default=LISTED_UNFLAGGED),
        "review_flag": np.select([disagree, v1_blank], ["origin_time_disagrees_with_ntes_ptt", "v1_blank_seq"],
                                 default=None),
        "arr_min": np.where(origin, np.nan, clock), "dep_min": np.where(origin, clock, np.nan),
        "arr_day": np.where(origin, np.nan, day), "dep_day": np.where(origin, day, np.nan),
        "note": note,
    })
    equal = d["equal_times"].to_numpy() if "equal_times" in d else [None] * len(d)
    refs = {t: v for t, v in ref.items() if isinstance(v, dict)}
    return apply_inferred_pass(out, equal, refs, d.date.to_numpy())


def local_v1_rows(d: pd.DataFrame) -> pd.DataFrame:
    """For each local timestamp, from V1's row for the same train, run date, station and scheduled arrival:
    equal_times (True when V1's scheduled departure is identical in clock and date, False when it differs,
    None when V1 has no single answer) and v1_seq_missing (True when V1's sequence is blank). V1
    (data/out/a.parquet) is read-only and optional; without it the inferred-pass rule is not applied to
    local rows and nothing is flagged."""
    if not LOCAL_V1_ROWS.exists():
        return pd.DataFrame({"equal_times": [None] * len(d), "v1_seq_missing": [False] * len(d)}, index=d.index)
    a = pd.read_parquet(LOCAL_V1_ROWS, columns=["train_no", "date", "station_code", "seq", "sch_arrival",
                                                "sch_arrival_date", "sch_departure", "sch_departure_date"])
    a = a.drop_duplicates()
    a["ts"] = pd.to_datetime(a.sch_arrival_date + " " + a.sch_arrival, format="%d %b %Y %H:%M", errors="coerce")
    a["eq"] = (a.sch_arrival == a.sch_departure) & (a.sch_arrival_date == a.sch_departure_date)
    k = ["train_no", "date", "station_code", "ts"]
    g = a.groupby(k).agg(eq_min=("eq", "min"), eq_max=("eq", "max"), seq_any=("seq", lambda s: s.notna().any()))
    m = d[k].join(g, on=k)
    eq = m.eq_min.where(m.eq_min == m.eq_max)
    return pd.DataFrame({"equal_times": eq.astype(object).where(eq.notna(), None),
                         "v1_seq_missing": m.seq_any.eq(False).to_numpy()}, index=d.index)


def local_schedule() -> pd.DataFrame:
    d = pd.read_parquet(LOCAL_MASTER / "schedule.parquet", columns=["train_no", "date", "station_code", "sch_arrival_ist"])
    d["ts"] = d.sch_arrival_ist.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    d = d.join(local_v1_rows(d))
    return local_schedule_rows(d, ntes_reference())





def datameet_2016() -> pd.DataFrame:
    d = pd.DataFrame(json.loads((RAW / "datameet_2016" / "schedules.json").read_text(encoding="utf-8")))
    d = d[d.station_code.isin(S)]
    a = pd.array([clock_to_min(v) for v in d.arrival], dtype="Int64")
    dp = pd.array([clock_to_min(v) for v in d.departure], dtype="Int64")
    day = pd.array(d.day.values, dtype="Int64") - 1
    # No stop sequence and no running days, so roles are unknown. Equal arrival and departure
    # does not show whether the train stops, so it is ambiguous.
    def status_of(x, y):
        # As wtt_status: a point with either time missing has no comparable pair of times.
        if pd.isna(x) or pd.isna(y):
            return AMBIGUOUS_NO_TIME
        return AMBIGUOUS_PASS if x == y else LISTED_UNFLAGGED

    status = [status_of(x, y) for x, y in zip(a, dp)]
    return pd.DataFrame({
        "train_no": d.train_number.str.zfill(5).values, "station_code": d.station_code.values,
        "role": "unknown", "stop_status": status, "arr_min": a, "dep_min": dp,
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
            rows.append(dict(train_no=train, station_code=code, arr_min=a, dep_min=d,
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
