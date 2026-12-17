"""Compare the consolidated metrics with both earlier implementations.

    py scripts/timetable/compare_implementations.py

Inputs (all read-only):
  metrics_pre_consolidation/          this pipeline's metrics before consolidation
  independent_review/.../metrics/     the independent implementation's metrics (import_review.py)
  metrics/                            consolidated metrics
Writes metrics/consolidation_comparison.csv and metrics/consolidation_agreement.csv. Values are copied,
not recomputed, so each column shows what that implementation reported.
"""
from __future__ import annotations

import pandas as pd

from common import METRICS, REVIEW_IMPORT, STATIONS

PRE = METRICS.parent / "metrics_pre_consolidation"
IND = REVIEW_IMPORT / "data" / "timetable" / "metrics"
SOURCES = ("ntes_2025_11", "yadav_runs", "pjay_hist", "local_schedule")
# metric -> (pre-consolidation column, independent column, consolidated column)
SUMMARY = {
    "unique_trains_in_period": ("unique_trains_in_period",) * 3,
    "avg_daily_train_calls": ("avg_daily_train_calls",) * 3,
    "avg_daily_arrivals": ("avg_daily_arrivals",) * 3,
    "avg_daily_departures": ("avg_daily_departures",) * 3,
    "avg_daily_confirmed_through": ("avg_daily_through",) * 3,
    "avg_daily_equal_time_wtt_points": ("avg_daily_ambiguous_passing_points", "avg_daily_working_points",
                                        "avg_daily_inferred_passes"),
}


def summary() -> pd.DataFrame:
    frames = {k: pd.read_csv(p / "station_summary.csv").set_index(["source", "station"])
              for k, p in (("pre", PRE), ("independent", IND), ("consolidated", METRICS))}
    rows = []
    for source in SOURCES:
        for st in STATIONS:
            for metric, cols in SUMMARY.items():
                vals = {}
                for (k, f), col in zip(frames.items(), cols):
                    vals[k] = f.loc[(source, st), col] if (source, st) in f.index and col in f.columns else None
                rows.append({"source": source, "station": st, "metric": metric} | vals
                            | {"consolidated_minus_pre": _diff(vals["consolidated"], vals["pre"]),
                               "consolidated_minus_independent": _diff(vals["consolidated"], vals["independent"])})
    return pd.DataFrame(rows)


def _diff(a, b):
    return None if a is None or b is None or pd.isna(a) or pd.isna(b) else round(float(a) - float(b), 2)


def agreement() -> pd.DataFrame:
    pre = pd.read_csv(PRE / "time_agreement.csv")
    pre = pd.concat([
        pre.assign(event=ev).rename(columns={f"{ev}_comparable": "n", f"{ev}_exact_share": "exact"})
        [["source_a", "source_b", "station", "event", "n", "exact"]] for ev in ("arrival", "departure")])
    ind = pd.read_csv(IND / "time_agreement.csv").rename(columns={"matched_events": "n", "exact_match_share": "exact"})
    con = pd.read_csv(METRICS / "time_agreement.csv").rename(columns={"matched_events": "n", "exact_match_share": "exact"})
    k = ["source_a", "source_b", "station", "event"]
    m = con[k + ["n", "exact", "repeated_events_excluded_a", "repeated_events_excluded_b"]].merge(
        ind[k + ["n", "exact"]], on=k, how="outer", suffixes=("", "_independent")).merge(
        pre.rename(columns={"n": "n_pre", "exact": "exact_pre"}), on=k, how="left")
    m = m.rename(columns={"n": "matched_consolidated", "exact": "exact_consolidated",
                          "n_independent": "matched_independent", "exact_independent": "exact_independent",
                          "n_pre": "matched_pre_key_train_station_date", "exact_pre": "exact_pre"})
    m["matched_differs_from_independent"] = m.matched_consolidated.fillna(-1) != m.matched_independent.fillna(-1)
    return m


def main() -> None:
    s = summary()
    s.to_csv(METRICS / "consolidation_comparison.csv", index=False)
    a = agreement()
    a.to_csv(METRICS / "consolidation_agreement.csv", index=False)
    changed = s[(s.consolidated_minus_pre.fillna(0) != 0) | (s.consolidated_minus_independent.fillna(0) != 0)]
    print(f"summary rows {len(s)}; differing from pre or independent {len(changed)}")
    print(f"agreement rows {len(a)}; matched count differs from independent {int(a.matched_differs_from_independent.sum())}")


if __name__ == "__main__":
    main()
