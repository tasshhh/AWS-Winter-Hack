"""Compute station metrics from data/timetable/normalized/*.parquet.

    py scripts/timetable/compute_metrics.py

Each source is measured on its own applicability period (common.SOURCE_META):
published timetables are expanded to dates through their running days and validity,
observed sources are counted on the dates their runs reached the station. Results go
to data/timetable/metrics/*.csv and inferred timetables to data/timetable/station_timetables/.
"""
from __future__ import annotations

from datetime import date, timedelta
from itertools import combinations

import numpy as np
import pandas as pd

from common import (AMBIGUOUS_NO_TIME, AMBIGUOUS_PASS, CALL_STATUSES, CONFIRMED_HALT, CONFIRMED_PASS,
                    INFERRED_PASS, LISTED_UNFLAGGED, METRICS, NORM, SOURCE_META, STATIONS, TECHNICAL_STOP,
                    TIMETABLES, UNASSIGNED, WEEKDAYS)

ORDER = list(SOURCE_META)
MOVES = ("arrival", "departure", "through")
CALLS = ("arrival", "departure")
AMBIGUOUS_EVENT = "ambiguous_pass"  # counted separately; not a movement
INFERRED_EVENT = "inferred_pass"    # counted separately; not a movement and never a confirmed pass
DWELL_STATUSES = (CONFIRMED_HALT, LISTED_UNFLAGGED, TECHNICAL_STOP)
# Public timetable calls compared in time agreement. Technical stops are working-timetable only.
PUBLIC_STATUSES = (CONFIRMED_HALT, LISTED_UNFLAGGED)
DATED_COLS = ["train_no", "station_code", "origin_date", "station_date", "event", "minute", "hour", "day", "role",
              "stop_status"]
# Decision 4: one comparison per train, journey origin date, station date, station code and event type.
AGREE_KEY = ["train_no", "origin_date", "station_date", "station_code", "event"]
# Annotation columns that never make two otherwise identical rows different records.
ANNOTATIONS = ("note", "review_flag", "pass_rule")
# Sources whose records can carry a confirmed pass-through flag. Missing flags never count as passes.
PASS_FLAG_SOURCES = ("ntes_2025_11", "ntes_gtfs_2026_08", "yadav_runs")
# Sources to which the inferred-pass rule is applied: the corresponding NTES PTT and WTT exist only for
# the Dec 2025 - Jan 2026 period.
INFERRED_PASS_SOURCES = ("ntes_2025_11", "pjay_hist", "yadav_runs", "local_schedule")


def load() -> dict[str, pd.DataFrame]:
    return {s: pd.read_parquet(NORM / f"{s}.parquet") for s in ORDER if (NORM / f"{s}.parquet").exists()}


def events(df: pd.DataFrame) -> pd.DataFrame:
    """Movements of each row, by what the source states about the point (common.STOP_STATUSES).

    A call (confirmed halt, technical stop, or a listed point) gives an arrival unless it is the
    origin, and a departure unless it is the terminal. A confirmed pass-through gives one 'through'
    movement. An inferred pass and an ambiguous passing point give no movement; each is kept as its own
    event so it can be counted separately. A zero dwell alone never makes a point a pass-through."""
    st = df.stop_status.fillna("")
    not_origin = (df.role != "origin").fillna(False).astype(bool)
    not_terminal = (df.role != "terminal").fillna(False).astype(bool)
    call = st.isin(CALL_STATUSES).astype(bool)
    through = (st == CONFIRMED_PASS).astype(bool) & not_origin & not_terminal
    ambiguous = (st == AMBIGUOUS_PASS).astype(bool)
    inferred = (st == INFERRED_PASS).astype(bool)
    has_time = df.arr_min.notna() | df.dep_min.notna()
    parts = []
    for kind, use, mn, day in (
        ("through", through & has_time, df.arr_min.fillna(df.dep_min), df.arr_day.fillna(df.dep_day)),
        (INFERRED_EVENT, inferred & has_time, df.arr_min.fillna(df.dep_min), df.arr_day.fillna(df.dep_day)),
        (AMBIGUOUS_EVENT, ambiguous & has_time, df.arr_min.fillna(df.dep_min), df.arr_day.fillna(df.dep_day)),
        ("arrival", call & not_origin & df.arr_min.notna(), df.arr_min, df.arr_day),
        ("departure", call & not_terminal & df.dep_min.notna(), df.dep_min, df.dep_day),
    ):
        e = df[use].copy()
        e["event"], e["minute"], e["day"] = kind, mn[use], day[use]
        parts.append(e)
    e = pd.concat(parts, ignore_index=True)
    return e[e.minute.notna()]


def period_dates(source: str) -> list[date]:
    p = SOURCE_META[source]["period"]
    return [p[0] + timedelta(days=i) for i in range((p[1] - p[0]).days + 1)] if p else []


def in_mmdd(origin: pd.Series, window: pd.Series) -> np.ndarray:
    mmdd = origin.dt.strftime("%m-%d").astype(object).values
    out = np.ones(len(origin), dtype=bool)
    for i, w in enumerate(window.astype(object).values):
        if isinstance(w, str):
            lo, hi = w[:5], w[-5:]
            out[i] = (lo <= mmdd[i] <= hi) if lo <= hi else (mmdd[i] >= lo or mmdd[i] <= hi)
    return out


def dated_entries(source: str, df: pd.DataFrame) -> pd.DataFrame:
    """Each timetable entry (published) or observed row on each station date of the source's period
    when it applies. Published entries are checked against their running days and validity on the
    date the train started (origin_date). station_date is the date of the entry's arrival, or of its
    departure when it has no arrival. An entry is kept when its arrival or its departure falls in the
    period, so a departure on the first day after an arrival the evening before is not lost."""
    dates = period_dates(source)
    if not dates:
        return pd.DataFrame(columns=list(df.columns) + ["origin_date", "station_date"])
    lo, hi = pd.Timestamp(dates[0]), pd.Timestamp(dates[-1])
    # Rows that differ only in annotations (e.g. a blank-seq echo of a sequenced row) are one record.
    d = df.drop_duplicates(subset=[c for c in df.columns if c not in ANNOTATIONS]).copy()
    d["anchor"] = d.arr_day.fillna(d.dep_day)
    if SOURCE_META[source]["kind"] == "observed":
        d["origin_date"] = pd.to_datetime(d.run_date)
        d["station_date"] = d.origin_date + pd.to_timedelta(d.anchor.fillna(0).astype(int), unit="D")
    else:
        # An entry with no day offset cannot be placed on a date. It is dropped from both the listed
        # trains and the movements, so the two counts stay consistent (station_summary reports it).
        d = d[d.origin_mask.notna() & d.anchor.notna()]
        span = int(max(0, (d.dep_day - d.arr_day).max(skipna=True) or 0)) if len(d) else 0
        grid = pd.date_range(lo - pd.Timedelta(days=span), hi)
        d = d.merge(pd.DataFrame({"station_date": grid}), how="cross")
        d["origin_date"] = d.station_date - pd.to_timedelta(d.anchor.astype(int), unit="D")
        bit = np.array([m[w] == "1" for m, w in zip(d.origin_mask, d.origin_date.dt.day_of_week)], dtype=bool)
        ok = bit & in_mmdd(d.origin_date, d.valid_mmdd)
        ok &= (d.valid_from.isna() | (d.origin_date >= pd.to_datetime(d.valid_from))).to_numpy(bool)
        ok &= (d.valid_to.isna() | (d.origin_date <= pd.to_datetime(d.valid_to))).to_numpy(bool)
        d = d[ok]
    in_window = np.zeros(len(d), dtype=bool)
    for col in ("arr_day", "dep_day"):
        at = d.origin_date + pd.to_timedelta(d[col].astype("float"), unit="D")
        in_window |= ((at >= lo) & (at <= hi)).fillna(False).to_numpy(bool)
    no_day = (d.arr_day.isna() & d.dep_day.isna()).to_numpy(bool)
    in_window |= no_day & ((d.station_date >= lo) & (d.station_date <= hi)).to_numpy(bool)
    d = d[in_window]
    return d.drop(columns="anchor").reset_index(drop=True)


def dated_events(source: str, entries: pd.DataFrame) -> pd.DataFrame:
    """Movements on each station date. Each event takes its own day offset from the origin date, so
    a departure after midnight lands on the following station date."""
    dates = period_dates(source)
    if not dates or not len(entries):
        return pd.DataFrame(columns=DATED_COLS)
    e = events(entries)
    e = e[e.day.notna()].copy()
    e["station_date"] = e.origin_date + pd.to_timedelta(e.day.astype(int), unit="D")
    lo, hi = pd.Timestamp(dates[0]), pd.Timestamp(dates[-1])
    e = e[(e.station_date >= lo) & (e.station_date <= hi)].copy()
    e["hour"] = (e.minute // 60).astype(int)
    return e


def agreement_events(ev: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Public arrival and departure events keyed by AGREE_KEY. Technical stops are excluded. Events with
    the same key and time are one event. When a key still has more than one time (a repeated visit on
    the same journey, or two timetable variants), every event with that key is excluded rather than
    paired arbitrarily. Returns (comparable events, excluded repeated events)."""
    if not len(ev):
        cols = AGREE_KEY + ["minute"]
        return pd.DataFrame(columns=cols), pd.DataFrame(columns=cols)
    x = ev[ev.event.isin(CALLS) & ev.stop_status.isin(PUBLIC_STATUSES)][AGREE_KEY + ["minute"]]
    x = x.drop_duplicates()
    rep = x.duplicated(AGREE_KEY, keep=False)
    return x[~rep].reset_index(drop=True), x[rep].reset_index(drop=True)


def agreement(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Events of a and b matched on AGREE_KEY, one to one, with the absolute difference in minutes.
    The station date is part of the key, so clock minutes are compared directly."""
    x = a[AGREE_KEY + ["minute"]].merge(b[AGREE_KEY + ["minute"]], on=AGREE_KEY, validate="1:1",
                                        suffixes=("_a", "_b"))
    x["diff"] = (x.minute_a.astype(float) - x.minute_b.astype(float)).abs()
    return x


def agreement_rows(a: str, b: str, comparable: dict, repeated: dict) -> list[dict]:
    """Compare two sources over the station dates both of their periods cover, per station and event type."""
    ma, mb = SOURCE_META[a], SOURCE_META[b]
    start, end = max(ma["period"][0], mb["period"][0]), min(ma["period"][1], mb["period"][1])
    if start > end:
        return []
    lo, hi = pd.Timestamp(start), pd.Timestamp(end)

    def window(f):
        return f[(f.station_date >= lo) & (f.station_date <= hi)] if len(f) else f

    fa, fb = window(comparable[a]), window(comparable[b])
    ra, rb = window(repeated[a]), window(repeated[b])
    both = agreement(fa, fb)
    keys = fa[AGREE_KEY].merge(fb[AGREE_KEY], on=AGREE_KEY, how="outer", indicator=True)
    rows = []
    for st in STATIONS:
        for event in CALLS:
            x = both[(both.station_code == st) & (both.event == event)]
            k = keys[(keys.station_code == st) & (keys.event == event)]
            diff = x["diff"]
            n = len(x)
            rows.append({
                "period": f"{start}..{end}", "source_a": a, "class_a": ma["timetable_class"],
                "source_b": b, "class_b": mb["timetable_class"], "station": st, "event": event,
                "matched_events": n, "common_trains": int(x.train_no.nunique()),
                "events_only_in_a": int((k["_merge"] == "left_only").sum()),
                "events_only_in_b": int((k["_merge"] == "right_only").sum()),
                "repeated_events_excluded_a": int(((ra.station_code == st) & (ra.event == event)).sum()) if len(ra) else 0,
                "repeated_events_excluded_b": int(((rb.station_code == st) & (rb.event == event)).sum()) if len(rb) else 0,
                "exact_match_share": round(float(diff.eq(0).mean()), 4) if n else None,
                "within_5_min_share": round(float(diff.le(5).mean()), 4) if n else None,
                "within_15_min_share": round(float(diff.le(15).mean()), 4) if n else None,
                "median_abs_diff_min": float(diff.median()) if n else None,
                "max_abs_diff_min": float(diff.max()) if n else None,
            })
    return rows


def base(source: str, station: str) -> dict:
    m = SOURCE_META[source]
    p = m["period"]
    return {"source": source, "timetable_class": m["timetable_class"], "station": station,
            "period": f"{p[0]}..{p[1]}" if p else "none (out of period)"}


def compute(data: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    out = {k: [] for k in ("station_summary", "hourly_movements", "dwell", "missing_fields", "duplicates",
                           "weekday_availability", "pass_through", "daily_counts", "train_overlap",
                           "time_agreement", "review_flags")}
    train_sets: dict[tuple[str, str], set] = {}
    comparable: dict[str, pd.DataFrame] = {}
    repeated: dict[str, pd.DataFrame] = {}
    for source, df in data.items():
        meta = SOURCE_META[source]
        observed = meta["kind"] == "observed"
        ent = dated_entries(source, df)
        ev = dated_events(source, ent)
        comparable[source], repeated[source] = agreement_events(ev)
        ndays = len(period_dates(source))
        stations = list(STATIONS) + sorted(set(df.station_code) - set(STATIONS))
        for st in stations:
            d = df[df.station_code == st]
            e = ev[ev.station_code == st] if len(ev) else ev
            en = ent[ent.station_code == st]
            b = base(source, st)
            # Trains listed at the station on an applicable date, whatever their status there.
            in_period = set(en.train_no)
            train_sets[(source, st)] = in_period if ndays else set(d.train_no)
            unknown_days = 0 if observed else d.loc[d.origin_mask.isna(), "train_no"].nunique()
            # Movements exclude inferred and ambiguous passes; trains calling are arrivals or departures only.
            mv = e[e.event.isin(MOVES)] if len(e) else e
            calls = mv[mv.event.isin(CALLS)].drop_duplicates(["train_no", "station_date"]) if len(mv) else mv
            counts = mv.event.value_counts() if len(mv) else pd.Series(dtype=int)
            n_inferred = int((e.event == INFERRED_EVENT).sum()) if len(e) else 0
            n_ambiguous = int((e.event == AMBIGUOUS_EVENT).sum()) if len(e) else 0
            out["station_summary"].append(b | {
                "rows": len(d), "unique_trains_any_validity": d.train_no.nunique(),
                "unique_trains_in_period": len(in_period) if ndays else None,
                "unique_trains_with_movement": int(mv.train_no.nunique()) if ndays and len(mv) else None,
                "trains_unknown_running_days": unknown_days,
                "entries_without_day_offset": int((d.arr_day.isna() & d.dep_day.isna()).sum()) if not observed else 0,
                "days_in_period": ndays or None,
                "avg_daily_train_calls": round(len(calls) / ndays, 2) if ndays else None,
                "avg_daily_arrivals": round(counts.get("arrival", 0) / ndays, 2) if ndays else None,
                "avg_daily_departures": round(counts.get("departure", 0) / ndays, 2) if ndays else None,
                "avg_daily_through": round(counts.get("through", 0) / ndays, 2) if ndays else None,
                "avg_daily_movements": round(len(mv) / ndays, 2) if ndays else None,
                "avg_daily_inferred_passes": round(n_inferred / ndays, 2) if ndays else None,
                "avg_daily_ambiguous_passing_points": round(n_ambiguous / ndays, 2) if ndays else None,
            })
            if ndays and len(e):
                h = e.groupby(["hour", "event"]).size().unstack(fill_value=0).reindex(range(24), fill_value=0)
                for hr, r in h.iterrows():
                    moves = sum(r.get(k, 0) for k in MOVES)
                    out["hourly_movements"].append(b | {"hour": hr} | {
                        f"avg_daily_{k}": round(r.get(k, 0) / ndays, 2) for k in ("arrival", "departure", "through")}
                        | {"avg_daily_movements": round(moves / ndays, 2),
                           "avg_daily_inferred_pass": round(r.get(INFERRED_EVENT, 0) / ndays, 2),
                           "avg_daily_ambiguous_pass": round(r.get(AMBIGUOUS_EVENT, 0) / ndays, 2)})
            if ndays and len(mv):
                # Every date in the period is listed; a date with no call has zero trains.
                daily = calls.groupby("station_date").agg(trains=("train_no", "nunique"))
                daily = daily.reindex(pd.to_datetime(period_dates(source)), fill_value=0)
                daily["weekday"] = daily.index.day_of_week
                wk = daily.groupby("weekday").trains.agg(["mean", "size"])
                row = b | {f"{WEEKDAYS[i]}_avg_trains": round(wk.loc[i, "mean"], 1) if i in wk.index else None for i in range(7)}
                row["min_daily_trains"], row["max_daily_trains"] = int(daily.trains.min()), int(daily.trains.max())
                row["dates_with_no_call"] = int((daily.trains == 0).sum())
                ndates = calls.groupby("train_no").station_date.nunique()
                wdays = calls.groupby("train_no").station_date.agg(lambda s: s.dt.day_of_week.nunique())
                row["trains_on_all_7_weekdays"] = int((wdays == 7).sum())
                row["trains_on_some_weekdays"] = int((wdays < 7).sum())
                row["trains_seen_on_1_date_only"] = int((ndates == 1).sum())
                if not observed:
                    masks = d[d.train_no.isin(in_period)].drop_duplicates("train_no").origin_mask
                    row["trains_daily_mask"] = int((masks == "1111111").sum())
                out["weekday_availability"].append(row)
                for dt, r in daily.iterrows():
                    out["daily_counts"].append(b | {"station_date": dt.date().isoformat(), "trains": int(r.trains)})
            # Missing fields by role
            for role, g in d.groupby("role"):
                out["missing_fields"].append(b | {
                    "role": role, "rows": len(g), "arr_missing": int(g.arr_min.isna().sum()),
                    "dep_missing": int(g.dep_min.isna().sum()), "both_missing": int((g.arr_min.isna() & g.dep_min.isna()).sum()),
                    "arr_equals_dep": int(((g.arr_day * 1440 + g.arr_min) == (g.dep_day * 1440 + g.dep_min)).fillna(False).sum()),
                    "expected_missing": {"origin": "arrival", "terminal": "departure"}.get(role, "none")})
            # Duplicates
            key = ["train_no", "station_code", "run_date"] if observed else ["train_no", "station_code", "variant"]
            dup_key = d.duplicated(key, keep=False)
            content = [c for c in d.columns if c not in ANNOTATIONS]
            out["duplicates"].append(b | {
                "rows": len(d), "exact_duplicate_rows": int(d.duplicated().sum()),
                "duplicate_rows_ignoring_annotations": int(d.duplicated(subset=content).sum()),
                "key": "+".join(key), "rows_sharing_key": int(dup_key.sum()),
                "trains_with_repeated_key": d.loc[dup_key, "train_no"].nunique(),
                "duplicate_rows_differing_times": int((d[dup_key].drop_duplicates(key + ["arr_min", "dep_min"]).duplicated(key)).sum())})
            # Dwell over distinct timetable entries, so frequent runs do not dominate. Only call statuses
            # count: an equal-time passing point is not a zero-length stop.
            u = d[d.role.isin(["intermediate", "unknown"]) & d.stop_status.isin(DWELL_STATUSES)].drop_duplicates(
                ["train_no", "variant", "arr_min", "dep_min", "arr_day", "dep_day"])
            dwell = (u.dep_day * 1440 + u.dep_min) - (u.arr_day * 1440 + u.arr_min)
            dwell = dwell.fillna((u.dep_min - u.arr_min) % 1440).dropna().astype(float)
            out["dwell"].append(b | {
                "entries_with_both_times": len(dwell), "trains": u.loc[dwell.index, "train_no"].nunique(),
                "median_min": dwell.median(), "mean_min": round(dwell.mean(), 1) if len(dwell) else None,
                "p90_min": dwell.quantile(.9) if len(dwell) else None, "max_min": dwell.max(),
                "zero_dwell": int((dwell == 0).sum()), "over_30_min": int((dwell > 30).sum()),
                "negative": int((dwell < 0).sum())})
            # Pass-through: only a source that flags non-halts can show a confirmed pass. Zero dwell never
            # counts. Inferred passes (decision rule 3) are kept apart from confirmed passes and from halts.
            status = d.stop_status.fillna("")
            en_status = en.stop_status.fillna("")
            rule = d.pass_rule.fillna("") if "pass_rule" in d else pd.Series("", index=d.index)
            out["pass_through"].append(b | {
                "pass_flag_source": source in PASS_FLAG_SOURCES,
                "inferred_pass_rule_applied": source in INFERRED_PASS_SOURCES,
                "confirmed_halt_rows": int((status == CONFIRMED_HALT).sum()),
                "confirmed_pass_rows": int((status == CONFIRMED_PASS).sum()),
                "confirmed_pass_trains": d.loc[status == CONFIRMED_PASS, "train_no"].nunique(),
                "confirmed_pass_trains_in_period": en.loc[en_status == CONFIRMED_PASS, "train_no"].nunique(),
                "inferred_pass_rows": int((status == INFERRED_PASS).sum()),
                "inferred_pass_trains": d.loc[status == INFERRED_PASS, "train_no"].nunique(),
                "inferred_pass_trains_in_period": en.loc[en_status == INFERRED_PASS, "train_no"].nunique(),
                "equal_time_rows_listed_in_ptt": int((rule == "in_ptt").sum()),
                "equal_time_rows_no_wtt": int((rule == "no_wtt").sum()),
                "equal_time_rows_not_in_wtt": int((rule == "not_in_wtt").sum()),
                "equal_time_rows_no_ntes_profile": int(rule.isin(["no_ntes_profile", "no_ptt"]).sum()),
                "technical_stop_rows": int((status == TECHNICAL_STOP).sum()),
                "listed_unflagged_rows": int((status == LISTED_UNFLAGGED).sum()),
                "ambiguous_passing_point_rows": int((status == AMBIGUOUS_PASS).sum()),
                "ambiguous_no_time_rows": int((status == AMBIGUOUS_NO_TIME).sum()),
                "unassigned_role_rows": int((status == UNASSIGNED).sum()),
                "avg_daily_through_in_period": round(counts.get("through", 0) / ndays, 2) if ndays else None,
                "avg_daily_inferred_passes_in_period": round(n_inferred / ndays, 2) if ndays else None})
            if "review_flag" in d:
                for flag, g in d[d.review_flag.notna()].groupby("review_flag"):
                    out["review_flags"].append(b | {"review_flag": flag, "rows": len(g),
                                                    "trains": g.train_no.nunique()})

    # Overlap with the local dataset and between sources in the same class.
    for st in STATIONS:
        local = train_sets.get(("local_schedule", st), set())
        for source in data:
            s = train_sets.get((source, st), set())
            out["train_overlap"].append(base(source, st) | {
                "trains": len(s), "also_in_local_dataset": len(s & local),
                "local_share_of_source_trains": round(len(s & local) / len(s), 3) if s else None,
                "source_trains_missing_from_local": len(s - local),
                "local_trains_missing_from_source": len(local - s)})
    # Agreement between every pair of sources whose periods overlap, on the overlapping station dates
    # only. Sources of different classes are compared for validation; they are never merged.
    dated = [s for s in data if SOURCE_META[s]["period"]]
    for a, b2 in combinations(dated, 2):
        out["time_agreement"] += agreement_rows(a, b2, comparable, repeated)
    frames = {k: pd.DataFrame(v) for k, v in out.items()}
    if frames["review_flags"].empty:
        frames["review_flags"] = pd.DataFrame(columns=["source", "timetable_class", "station", "period",
                                                       "review_flag", "rows", "trains"])
    return frames


def inferred_timetables(data: dict[str, pd.DataFrame]) -> None:
    """Class 3: per train and station, the modal scheduled times over observed runs."""
    for source, df in data.items():
        if SOURCE_META[source]["timetable_class"] != "3-inferred-from-observations":
            continue
        lo, hi = (pd.Timestamp(x) for x in SOURCE_META[source]["period"])
        e = df.assign(station_date=pd.to_datetime(df.run_date) + pd.to_timedelta(
            df.arr_day.fillna(df.dep_day).fillna(0).astype(int), unit="D"))
        e = e[(e.station_date >= lo) & (e.station_date <= hi)]
        cols = ["arr_min", "dep_min", "arr_day", "dep_day"]
        e["key"] = e[cols[0]].astype("string").fillna("")
        for c in cols[1:]:
            e["key"] = e["key"] + "|" + e[c].astype("string").fillna("")
        g = e.groupby(["station_code", "train_no"])
        first = g.key.agg(lambda s: s.value_counts().index[0])
        top = e[e.key == e.join(first.rename("top"), on=["station_code", "train_no"]).top].drop_duplicates(["station_code", "train_no"])
        top = top.set_index(["station_code", "train_no"])
        res = pd.DataFrame({
            "role": g.role.agg(lambda s: s.mode().iloc[0]), "stop_status": g.stop_status.agg(lambda s: s.mode().iloc[0]),
            "arr": top.arr_min.map(lambda v: None if pd.isna(v) else f"{int(v) // 60:02d}:{int(v) % 60:02d}"),
            "dep": top.dep_min.map(lambda v: None if pd.isna(v) else f"{int(v) // 60:02d}:{int(v) % 60:02d}"),
            "arr_day": top.arr_day, "dep_day": top.dep_day,
            "schedule_variants": g.key.nunique(), "runs": g.size(), "dates_observed": g.station_date.nunique(),
            "first_date": g.station_date.min().dt.date, "last_date": g.station_date.max().dt.date,
            "weekdays_observed": g.station_date.agg(lambda s: "".join("1" if i in set(s.dt.day_of_week) else "0" for i in range(7))),
            "statuses": g.status.agg(lambda s: ";".join(f"{k}:{v}" for k, v in s.value_counts().items())),
        }).reset_index()
        res.insert(0, "timetable_class", SOURCE_META[source]["timetable_class"])
        res.insert(0, "source", source)
        TIMETABLES.mkdir(parents=True, exist_ok=True)
        res.to_csv(TIMETABLES / f"inferred_{source}.csv", index=False)


def main() -> None:
    data = load()
    METRICS.mkdir(parents=True, exist_ok=True)
    for name, df in compute(data).items():
        df.to_csv(METRICS / f"{name}.csv", index=False)
        print(f"metrics/{name}.csv: {len(df)} rows")
    inferred_timetables(data)


if __name__ == "__main__":
    main()
