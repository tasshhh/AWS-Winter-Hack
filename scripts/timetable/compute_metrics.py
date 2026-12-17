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

from common import METRICS, NORM, SOURCE_META, STATIONS, TIMETABLES, WEEKDAYS

ORDER = list(SOURCE_META)


def load() -> dict[str, pd.DataFrame]:
    return {s: pd.read_parquet(NORM / f"{s}.parquet") for s in ORDER if (NORM / f"{s}.parquet").exists()}


def events(df: pd.DataFrame) -> pd.DataFrame:
    """Station movements of each row: origin departs, terminal arrives, a pass or a
    zero-dwell call is one 'through' movement, any other halt arrives and departs."""
    arr = df.arr_day * 1440 + df.arr_min
    dep = df.dep_day * 1440 + df.dep_min
    through = (df.stop_kind == "pass") | ((df.role != "origin") & (df.role != "terminal") & (arr == dep).fillna(False))
    parts = []
    for kind, use, mn, day in (
        ("through", through, df.arr_min.fillna(df.dep_min), df.arr_day.fillna(df.dep_day)),
        ("arrival", ~through & (df.role != "origin") & df.arr_min.notna(), df.arr_min, df.arr_day),
        ("departure", ~through & (df.role != "terminal") & df.dep_min.notna(), df.dep_min, df.dep_day),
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


def dated_events(source: str, df: pd.DataFrame) -> pd.DataFrame:
    """One row per movement on each station date in the source's period."""
    dates = period_dates(source)
    if not dates:
        return pd.DataFrame()
    e = events(df.drop_duplicates())
    e = e[e.day.notna()]
    if SOURCE_META[source]["kind"] == "observed":
        e = e.assign(station_date=pd.to_datetime(e.run_date) + pd.to_timedelta(e.day.astype(int), unit="D"))
    else:
        e = e[e.origin_mask.notna()]
        e = e.merge(pd.DataFrame({"station_date": pd.to_datetime(dates)}), how="cross")
        origin = e.station_date - pd.to_timedelta(e.day.astype(int), unit="D")
        bit = np.array([m[w] for m, w in zip(e.origin_mask, origin.dt.day_of_week)]) == "1"
        ok = bit & in_mmdd(origin, e.valid_mmdd)
        ok &= (e.valid_from.isna() | (origin >= pd.to_datetime(e.valid_from))).to_numpy(bool)
        ok &= (e.valid_to.isna() | (origin <= pd.to_datetime(e.valid_to))).to_numpy(bool)
        e = e[ok]
    lo, hi = pd.Timestamp(dates[0]), pd.Timestamp(dates[-1])
    e = e[(e.station_date >= lo) & (e.station_date <= hi)].copy()
    e["hour"] = (e.minute // 60).astype(int)
    return e


def base(source: str, station: str) -> dict:
    m = SOURCE_META[source]
    p = m["period"]
    return {"source": source, "timetable_class": m["timetable_class"], "station": station,
            "period": f"{p[0]}..{p[1]}" if p else "none (out of period)"}


def compute(data: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    out = {k: [] for k in ("station_summary", "hourly_movements", "dwell", "missing_fields", "duplicates",
                           "weekday_availability", "pass_through", "daily_counts", "train_overlap",
                           "time_agreement")}
    train_sets: dict[tuple[str, str], set] = {}
    modal: dict[str, pd.DataFrame] = {}
    for source, df in data.items():
        meta = SOURCE_META[source]
        observed = meta["kind"] == "observed"
        ev = dated_events(source, df)
        ndays = len(period_dates(source))
        stations = list(STATIONS) + sorted(set(df.station_code) - set(STATIONS))
        for st in stations:
            d = df[df.station_code == st]
            e = ev[ev.station_code == st] if len(ev) else ev
            b = base(source, st)
            in_period = set(e.train_no) if len(e) else set()
            train_sets[(source, st)] = in_period if ndays else set(d.train_no)
            unknown_days = 0 if observed else d.loc[d.origin_mask.isna(), "train_no"].nunique()
            counts = e.event.value_counts() if len(e) else pd.Series(dtype=int)
            calls = e.drop_duplicates(["train_no", "station_date"]) if len(e) else e
            out["station_summary"].append(b | {
                "rows": len(d), "unique_trains_any_validity": d.train_no.nunique(),
                "unique_trains_in_period": len(in_period) if ndays else None,
                "trains_unknown_running_days": unknown_days,
                "days_in_period": ndays or None,
                "avg_daily_train_calls": round(len(calls) / ndays, 2) if ndays else None,
                "avg_daily_arrivals": round(counts.get("arrival", 0) / ndays, 2) if ndays else None,
                "avg_daily_departures": round(counts.get("departure", 0) / ndays, 2) if ndays else None,
                "avg_daily_through": round(counts.get("through", 0) / ndays, 2) if ndays else None,
                "avg_daily_movements": round(len(e) / ndays, 2) if ndays else None,
            })
            if ndays and len(e):
                h = e.groupby(["hour", "event"]).size().unstack(fill_value=0).reindex(range(24), fill_value=0)
                for hr, r in h.iterrows():
                    out["hourly_movements"].append(b | {"hour": hr} | {
                        f"avg_daily_{k}": round(r.get(k, 0) / ndays, 2) for k in ("arrival", "departure", "through")}
                        | {"avg_daily_movements": round(r.sum() / ndays, 2)})
                daily = calls.groupby("station_date").agg(trains=("train_no", "nunique"))
                daily["weekday"] = daily.index.day_of_week
                wk = daily.groupby("weekday").trains.agg(["mean", "size"])
                row = b | {f"{WEEKDAYS[i]}_avg_trains": round(wk.loc[i, "mean"], 1) if i in wk.index else None for i in range(7)}
                row["min_daily_trains"], row["max_daily_trains"] = int(daily.trains.min()), int(daily.trains.max())
                ndates = calls.groupby("train_no").station_date.nunique()
                wdays = calls.groupby("train_no").station_date.agg(lambda s: s.dt.day_of_week.nunique())
                row["trains_on_all_7_weekdays"] = int((wdays == 7).sum())
                row["trains_on_some_weekdays"] = int((wdays < 7).sum())
                row["trains_seen_on_1_date_only"] = int((ndates == 1).sum())
                if not observed:
                    masks = d[d.train_no.isin(in_period)].drop_duplicates("train_no").origin_mask
                    row["trains_daily_mask"] = int((masks == "1111111").sum())
                out["weekday_availability"].append(row)
                if observed:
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
            out["duplicates"].append(b | {
                "rows": len(d), "exact_duplicate_rows": int(d.duplicated().sum()),
                "key": "+".join(key), "rows_sharing_key": int(dup_key.sum()),
                "trains_with_repeated_key": d.loc[dup_key, "train_no"].nunique(),
                "duplicate_rows_differing_times": int((d[dup_key].drop_duplicates(key + ["arr_min", "dep_min"]).duplicated(key)).sum())})
            # Dwell over distinct timetable entries, so frequent runs do not dominate.
            u = d[d.role.isin(["intermediate", "unknown"]) & (d.stop_kind != "pass")].drop_duplicates(
                ["train_no", "variant", "arr_min", "dep_min", "arr_day", "dep_day"])
            dwell = (u.dep_day * 1440 + u.dep_min) - (u.arr_day * 1440 + u.arr_min)
            dwell = dwell.fillna((u.dep_min - u.arr_min) % 1440).dropna().astype(float)
            out["dwell"].append(b | {
                "entries_with_both_times": len(dwell), "trains": u.loc[dwell.index, "train_no"].nunique(),
                "median_min": dwell.median(), "mean_min": round(dwell.mean(), 1) if len(dwell) else None,
                "p90_min": dwell.quantile(.9) if len(dwell) else None, "max_min": dwell.max(),
                "zero_dwell": int((dwell == 0).sum()), "over_30_min": int((dwell > 30).sum()),
                "negative": int((dwell < 0).sum())})
            # Pass-through
            out["pass_through"].append(b | {
                "source_records_pass_through": source in ("ntes_2025_11", "yadav_runs"),
                "pass_rows": int((d.stop_kind == "pass").sum()), "pass_trains": d.loc[d.stop_kind == "pass", "train_no"].nunique(),
                "technical_stop_rows": int((d.stop_kind == "technical").sum()),
                "unknown_kind_rows": int((d.stop_kind == "unknown").sum()),
                "avg_daily_through_in_period": round(counts.get("through", 0) / ndays, 2) if ndays else None})
        # Modal scheduled times per train and station for agreement checks.
        d0 = df[df.station_code.isin(STATIONS)]
        k = d0.assign(t=d0.arr_min.fillna(d0.dep_min), td=d0.dep_min.fillna(d0.arr_min))
        modal[source] = k.groupby(["train_no", "station_code"]).agg(
            t=("t", lambda s: s.mode().iloc[0] if s.notna().any() else np.nan),
            td=("td", lambda s: s.mode().iloc[0] if s.notna().any() else np.nan)).reset_index()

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
    groups = {}
    for s in data:
        groups.setdefault(SOURCE_META[s]["period"], []).append(s)
    for period, members in groups.items():
        if not period:
            continue
        for a, b2 in combinations(members, 2):
            m = modal[a].merge(modal[b2], on=["train_no", "station_code"], suffixes=("_a", "_b"))
            for st in STATIONS:
                x = m[m.station_code == st].dropna(subset=["t_a", "t_b"])
                diff = np.minimum((x.t_a - x.t_b).abs() % 1440, 1440 - (x.t_a - x.t_b).abs() % 1440)
                out["time_agreement"].append({
                    "period": f"{period[0]}..{period[1]}", "source_a": a, "class_a": SOURCE_META[a]["timetable_class"],
                    "source_b": b2, "class_b": SOURCE_META[b2]["timetable_class"], "station": st,
                    "common_trains": len(x), "exact_match_share": round((diff == 0).mean(), 3) if len(x) else None,
                    "within_5_min_share": round((diff <= 5).mean(), 3) if len(x) else None,
                    "within_15_min_share": round((diff <= 15).mean(), 3) if len(x) else None,
                    "median_abs_diff_min": diff.median() if len(x) else None,
                    "trains_only_in_a": len(train_sets[(a, st)] - train_sets[(b2, st)]),
                    "trains_only_in_b": len(train_sets[(b2, st)] - train_sets[(a, st)])})
    return {k: pd.DataFrame(v) for k, v in out.items()}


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
            "role": g.role.agg(lambda s: s.mode().iloc[0]), "stop_kind": g.stop_kind.agg(lambda s: s.mode().iloc[0]),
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
