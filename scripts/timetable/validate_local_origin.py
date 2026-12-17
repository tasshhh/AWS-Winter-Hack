"""Check the local origin rule against the NTES archive (Nov 2025 snapshot).

    py scripts/timetable/validate_local_origin.py

The local schedule stores one scheduled timestamp per call. normalize.py treats a run's timestamp at its
NTES route origin as that train's scheduled departure. This script tests that assumption on every local
run (all stations, not only the five) by comparing local timestamps with NTES time-of-day values at the
route origin (departure) and the route terminal (arrival). Dates are not compared because the NTES
snapshot is a single timetable; only time of day is tested. Where V1's row-level file is available, the
origin rows are also checked against its sequence numbers (seq 0 = origin).

Writes data/timetable/metrics/local_origin_check.csv and local_origin_disagreements.csv. The latter lists
every origin row whose local scheduled time differs from the NTES PTT departure, with both values kept;
those rows are flagged for investigation (review_flag in the normalized local table), not corrected.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from common import LOCAL_MASTER, LOCAL_V1_ROWS, METRICS, NTES_DIR, STATIONS, circular_gap, clock_to_min, min_to_clock

S = set(STATIONS)


def ntes_endpoints() -> pd.DataFrame:
    """Route origin (station, PTT arrival and departure) and route terminal (station, arrival) per NTES train,
    read from the extracted archive in data/timetable/ntes_2025_11/cache-data/."""
    rows = []
    for p in sorted((NTES_DIR / "cache-data").glob("*.json")):
        prof = ((json.loads(p.read_text(encoding="utf-8")) or {}).get("pd") or {}).get("trainServiceProfile") or {}
        ptt = prof.get("vTrainServiceSchedulePTT") or []
        if not ptt:
            continue
        first, last = ptt[0], ptt[-1]
        rows.append({"train_no": prof["trainNo"], "origin_station": first["station"],
                     "origin_ptt_arrival": first.get("pttArrivalTimeHHMM"),
                     "origin_ptt_departure": first.get("pttDepartureTimeHHMM"),
                     "origin_dep_min": clock_to_min(first.get("pttDepartureTimeHHMM")),
                     "terminal_station": last["station"],
                     "terminal_arr_min": clock_to_min(last.get("pttArrivalTimeHHMM"))})
    return pd.DataFrame(rows)


def v1_origin_rows(d: pd.DataFrame) -> pd.DataFrame:
    """V1's scheduled arrival/departure, sequence and halt flag for each local timestamp, when V1 is available."""
    cols = ["v1_seq", "v1_sch_arrival", "v1_sch_departure", "v1_halts_here"]
    if not LOCAL_V1_ROWS.exists():
        return pd.DataFrame({c: [None] * len(d) for c in cols}, index=d.index)
    a = pd.read_parquet(LOCAL_V1_ROWS, columns=["train_no", "date", "station_code", "seq", "halts_here",
                                                "sch_arrival", "sch_arrival_date", "sch_departure"]).drop_duplicates()
    a["ts"] = pd.to_datetime(a.sch_arrival_date + " " + a.sch_arrival, format="%d %b %Y %H:%M", errors="coerce")
    a = a.drop_duplicates(["train_no", "date", "station_code", "ts"])
    m = d[["train_no", "date", "station_code", "ts"]].merge(a, on=["train_no", "date", "station_code", "ts"], how="left")
    m.index = d.index
    return m.rename(columns={"seq": "v1_seq", "sch_arrival": "v1_sch_arrival", "sch_departure": "v1_sch_departure",
                             "halts_here": "v1_halts_here"})[cols]


def compare(name: str, scope: str, local_min: pd.Series, ntes_min: pd.Series) -> dict:
    ok = local_min.notna() & ntes_min.notna()
    gap = circular_gap(local_min[ok], ntes_min[ok])
    n = len(gap)
    return {"check": name, "scope": scope, "comparisons": n,
            "exact_share": round(float((gap == 0).mean()), 4) if n else None,
            "within_5_min_share": round(float((gap <= 5).mean()), 4) if n else None,
            "within_15_min_share": round(float((gap <= 15).mean()), 4) if n else None,
            "median_abs_diff_min": float(np.median(gap)) if n else None, "note": ""}


def main() -> None:
    ends = ntes_endpoints()
    d = pd.read_parquet(LOCAL_MASTER / "schedule.parquet", columns=["train_no", "date", "station_code", "sch_arrival_ist"])
    d["ts"] = d.sch_arrival_ist.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    d["clock"] = d.ts.dt.hour * 60 + d.ts.dt.minute
    d = d.merge(ends, on="train_no", how="left")
    d["at_origin"] = d.station_code == d.origin_station
    d["at_terminal"] = d.station_code == d.terminal_station
    earliest = d.ts == d.groupby(["train_no", "date"]).ts.transform("min")

    rows = []
    for scope, keep in (("all stations", np.ones(len(d), dtype=bool)),
                        ("five stations", d.station_code.isin(S).to_numpy())):
        x = d[keep]
        o, t = x[x.at_origin], x[x.at_terminal]
        rows.append(compare("local timestamp at NTES route origin vs NTES origin departure", scope, o.clock, o.origin_dep_min))
        rows.append(compare("local timestamp at NTES route terminal vs NTES terminal arrival", scope, t.clock, t.terminal_arr_min))

    starts = d[earliest].drop_duplicates(["train_no", "date"])
    runs = d.drop_duplicates(["train_no", "date"])
    rows.append({"check": "run start (earliest local timestamp) at NTES route origin", "scope": "all runs",
                 "comparisons": len(starts), "exact_share": round(float(starts.at_origin.mean()), 4),
                 "within_5_min_share": None, "within_15_min_share": None, "median_abs_diff_min": None,
                 "note": f"runs={len(runs)}; containing NTES origin={int(d.groupby(['train_no','date']).at_origin.any().sum())}; "
                         f"starting at NTES origin={int(starts.at_origin.sum())}; starting elsewhere={int((~starts.at_origin).sum())}"})

    o = d[d.at_origin & d.origin_dep_min.notna()].copy()
    o = o.join(v1_origin_rows(o))
    if o.v1_seq.notna().any():
        rows.append({"check": "V1 sequence at NTES-origin timestamps is 0", "scope": "all stations",
                     "comparisons": int(o.v1_seq.notna().sum()), "exact_share": round(float((o.v1_seq == 0).mean()), 4),
                     "within_5_min_share": None, "within_15_min_share": None, "median_abs_diff_min": None,
                     "note": "cross-check only; V1 sequence is not used to assign roles"})
    o["abs_diff_min"] = circular_gap(o.clock, o.origin_dep_min.astype(int))
    dis = o[o.abs_diff_min > 0].copy()
    dis["local_sch_time"] = dis.clock.map(min_to_clock)
    dis["signed_diff_min"] = dis.clock - dis.origin_dep_min.astype(int)
    dis["in_five_stations"] = dis.station_code.isin(S)
    dis["review_flag"] = "origin_time_disagrees_with_ntes_ptt"
    dis = dis[["train_no", "date", "station_code", "in_five_stations", "local_sch_time", "origin_ptt_departure",
               "origin_ptt_arrival", "v1_sch_arrival", "v1_sch_departure", "v1_seq", "signed_diff_min",
               "abs_diff_min", "review_flag"]].rename(columns={
                   "local_sch_time": "local_scheduled_time", "origin_ptt_departure": "ntes_ptt_departure",
                   "origin_ptt_arrival": "ntes_ptt_arrival"}).sort_values(["train_no", "date"])
    rows.append({"check": "origin timetable disagreements flagged for investigation", "scope": "all stations",
                 "comparisons": len(o), "exact_share": None, "within_5_min_share": None, "within_15_min_share": None,
                 "median_abs_diff_min": None,
                 "note": f"rows={len(dis)}; trains={dis.train_no.nunique()}; five-station rows={int(dis.in_five_stations.sum())}"})

    out = pd.DataFrame(rows)
    METRICS.mkdir(parents=True, exist_ok=True)
    out.to_csv(METRICS / "local_origin_check.csv", index=False)
    dis.to_csv(METRICS / "local_origin_disagreements.csv", index=False)
    print(out.to_string(index=False))
    print(dis.groupby(["train_no", "station_code", "local_scheduled_time", "ntes_ptt_departure"]).size().to_string())


if __name__ == "__main__":
    main()
