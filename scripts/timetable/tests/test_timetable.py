"""Regression tests combined from both timetable implementations.

    py -m unittest discover -s scripts/timetable/tests

Unit tests use synthetic rows only. OutputTests check the generated metrics and are skipped when an
output file is absent. Where the two implementations asserted contradictory behaviour, the tests follow
the consolidation decisions (see docs/timetable/README.md, "Consolidation"):

1. Local origin timestamps are scheduled departures when the call is the NTES route origin
   (the independent version asserted 'presence' with no departure). Actual times are never used.
3. Equal-time WTT-only intermediate points are inferred passes, separate from confirmed passes
   (the independent version called them 'working_point'; this version previously called them ambiguous).
4. Agreement matches train, journey origin date, station date, station code and event type.
"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import (AMBIGUOUS_NO_TIME, AMBIGUOUS_PASS, CONFIRMED_HALT, CONFIRMED_PASS, INFERRED_PASS,  # noqa: E402
                    LISTED_UNFLAGGED, METRICS, NTES_SHA256, TECHNICAL_STOP, UNASSIGNED, clock_to_min, days_to_mask,
                    rollover, shift_mask)
from compute_metrics import (agreement, agreement_events, dated_entries, dated_events, events,  # noqa: E402
                             in_mmdd)
from normalize import (_finish, apply_inferred_pass, blank_seq_classes, flagged_status,  # noqa: E402
                       inferred_pass_check, local_schedule_rows, wtt_status)
from ntes_archive import install  # noqa: E402


def _frame(rows):
    df = pd.DataFrame(rows)
    for c in ("arr_min", "dep_min", "arr_day", "dep_day"):
        if c not in df:
            df[c] = None
    return df.astype({c: "Int64" for c in ("arr_min", "dep_min", "arr_day", "dep_day")})


def _ref(ptt, wtt, valid_from=None, valid_to=None, origin=None, terminal=None, origin_dep=None):
    return {"ptt": frozenset(ptt), "wtt": frozenset(wtt), "origin": origin, "terminal": terminal,
            "origin_ptt_arrival": None, "origin_ptt_departure": origin_dep,
            "valid_from": valid_from, "valid_to": valid_to}


def _row(**kw):
    """A published timetable entry (from the independent tests): daily, 10:00 -> 10:05, intermediate halt."""
    return dict(dict(train_no="00001", station_code="NDLS", role="intermediate", stop_status=CONFIRMED_HALT,
                     origin_mask="1111111", arr_min=600, dep_min=605, arr_day=0, dep_day=0), **kw)


def _published(*rows):
    return _finish(pd.DataFrame(rows), "ntes_2025_11")


def _comparable(*rows):
    return agreement_events(dated_events("ntes_2025_11", dated_entries("ntes_2025_11", _published(*rows))))[0]


class HelperTests(unittest.TestCase):
    def test_clock_to_min_handles_gtfs_hours_and_blanks(self):
        self.assertEqual(clock_to_min("36:25:00"), 36 * 60 + 25)
        self.assertEqual(clock_to_min("06.10"), 370)
        self.assertIsNone(clock_to_min("None"))
        self.assertIsNone(clock_to_min("12:75"))

    def test_days_to_mask(self):
        self.assertEqual(days_to_mask("DAILY"), "1111111")
        self.assertEqual(days_to_mask(["MON", "FRI"]), "1000100")
        self.assertEqual(days_to_mask(["Monday", "Sunday"]), "1000001")
        self.assertIsNone(days_to_mask(["XYZ"]))

    def test_shift_mask_moves_weekdays_forward(self):
        self.assertEqual(shift_mask("0000001", 1), "1000000")  # Sunday origin reaches on Monday
        self.assertEqual(shift_mask("1000000", 9), "0010000")

    def test_rollover_adds_days_after_midnight(self):
        self.assertEqual(rollover([1380, 1390, 10, None, 5]), [1380, 1390, 1450, None, 2885])

    def test_in_mmdd_wraps_the_year(self):
        origin = pd.Series(pd.to_datetime(["2026-12-15", "2026-07-01", "2026-07-01"]))
        window = pd.Series(["11-01..06-09", "11-01..06-09", None])
        self.assertEqual(in_mmdd(origin, window).tolist(), [True, False, True])


class StatusTests(unittest.TestCase):
    def test_origin_and_terminal_are_never_pass_through(self):
        self.assertEqual(flagged_status("origin", False), CONFIRMED_HALT)
        self.assertEqual(flagged_status("terminal", None), CONFIRMED_HALT)
        self.assertEqual(flagged_status("intermediate", False), CONFIRMED_PASS)
        self.assertEqual(flagged_status("intermediate", None), LISTED_UNFLAGGED)

    def test_wtt_times(self):
        # Both versions: equal times need further evidence, distinct times are a technical stop,
        # missing or reversed times are unusable.
        self.assertEqual(wtt_status(600, 600), AMBIGUOUS_PASS)
        self.assertEqual(wtt_status(600, 605), TECHNICAL_STOP)
        self.assertEqual(wtt_status(None, 605), AMBIGUOUS_NO_TIME)
        self.assertEqual(wtt_status(605, 600), AMBIGUOUS_NO_TIME)


class InferredPassTests(unittest.TestCase):
    """Decision 3: equal times, in WTT, absent from the available PTT, intermediate only."""
    REF = _ref(ptt={"NDLS", "LKO"}, wtt={"NDLS", "GZB", "LKO"}, valid_from="2025-11-01", valid_to="2026-06-30")

    def test_rule_holds(self):
        self.assertEqual(inferred_pass_check("intermediate", True, "GZB", self.REF), "inferred_pass")

    def test_origins_and_destinations_are_excluded(self):
        self.assertIsNone(inferred_pass_check("origin", True, "GZB", self.REF))
        self.assertIsNone(inferred_pass_check("terminal", True, "GZB", self.REF))

    def test_each_condition_is_required(self):
        self.assertIsNone(inferred_pass_check("intermediate", False, "GZB", self.REF))
        self.assertIsNone(inferred_pass_check("intermediate", None, "GZB", self.REF))
        self.assertEqual(inferred_pass_check("intermediate", True, "NDLS", self.REF), "in_ptt")
        self.assertEqual(inferred_pass_check("intermediate", True, "UMB", self.REF), "not_in_wtt")
        self.assertEqual(inferred_pass_check("intermediate", True, "GZB", None), "no_ntes_profile")
        self.assertEqual(inferred_pass_check("intermediate", True, "GZB", _ref({"NDLS"}, set())), "no_wtt")
        self.assertEqual(inferred_pass_check("intermediate", True, "GZB", self.REF, "2026-07-01"),
                         "outside_ntes_validity")

    def test_zero_dwell_public_halt_stays_a_halt(self):
        out = pd.DataFrame({"train_no": ["1", "1"], "station_code": ["NDLS", "GZB"], "role": ["intermediate"] * 2,
                            "stop_status": [CONFIRMED_HALT, CONFIRMED_HALT]})
        out = apply_inferred_pass(out, [True, True], {"1": self.REF}, ["2025-12-01"] * 2)
        self.assertEqual(out.stop_status.tolist(), [CONFIRMED_HALT, INFERRED_PASS])
        self.assertEqual(out.pass_rule.tolist(), ["in_ptt", "inferred_pass"])

    def test_unconfirmed_equal_time_off_ptt_row_is_ambiguous(self):
        out = pd.DataFrame({"train_no": ["2"], "station_code": ["GZB"], "role": ["intermediate"],
                            "stop_status": [CONFIRMED_HALT]})
        out = apply_inferred_pass(out, [True], {"2": _ref({"NDLS"}, set())}, ["2025-12-01"])
        self.assertEqual(out.stop_status.tolist(), [AMBIGUOUS_PASS])

    def test_inferred_pass_is_not_a_movement_or_a_confirmed_pass(self):
        e = events(_frame({"role": ["intermediate"], "stop_status": [INFERRED_PASS], "arr_min": [650],
                           "dep_min": [650], "arr_day": [0], "dep_day": [0]}))
        self.assertEqual(e.event.tolist(), ["inferred_pass"])


class YadavBlankSeqTests(unittest.TestCase):
    def test_echo_counts_as_blank_seq_but_matches_sequenced_times(self):
        # An echo differs from its sequenced row only in observation columns (here act_arrival).
        d = pd.DataFrame({
            "train_no": ["1", "1", "2", "3", "3"], "date": ["2025-12-01"] * 5,
            "station_code": ["GZB"] * 5, "seq": [5, None, None, 4, None],
            "sch_arrival": ["10:00", "10:00", "11:00", "12:00", "12:05"],
            "sch_arrival_date": ["1 Dec 2025"] * 5,
            "sch_departure": ["10:02", "10:02", "11:02", "12:02", "12:07"],
            "sch_departure_date": ["1 Dec 2025"] * 5,
            "act_arrival": ["10:05", "10:20", None, None, None]})
        echo, conflict, single = blank_seq_classes(d)
        self.assertEqual(echo.tolist(), [False, True, False, False, False])
        self.assertEqual(single.tolist(), [False, False, True, False, False])
        self.assertEqual(conflict.tolist(), [False, False, False, False, True])
        self.assertEqual(int((echo | conflict | single).sum()), int(d.seq.isna().sum()))

    def test_echo_is_counted_once_when_dated(self):
        row = {"source": "yadav_runs", "train_no": "1", "station_code": "GZB", "run_date": "2025-12-01",
               "role": "intermediate", "stop_status": CONFIRMED_HALT, "arr_min": 600, "dep_min": 602,
               "arr_day": 0, "dep_day": 0}
        d = _finish(pd.DataFrame([row, row | {"review_flag": "blank_seq_echo", "note": "echo"}]), "yadav_runs")
        self.assertEqual(len(dated_entries("yadav_runs", d)), 1)


class EventTests(unittest.TestCase):
    def test_events_follow_the_stop_status(self):
        df = _frame({
            "role": ["origin", "intermediate", "intermediate", "terminal", "intermediate", "intermediate"],
            "stop_status": [CONFIRMED_HALT, CONFIRMED_HALT, CONFIRMED_PASS, CONFIRMED_HALT,
                            AMBIGUOUS_PASS, LISTED_UNFLAGGED],
            "arr_min": [None, 1435, 600, 700, 650, 800], "dep_min": [100, 5, 600, None, 650, 800],
            "arr_day": [None, 0, 0, 1, 0, 0], "dep_day": [0, 1, 0, None, 0, 0],
        })
        e = events(df)
        self.assertEqual(sorted(e.event), ["ambiguous_pass", "arrival", "arrival", "arrival", "departure",
                                           "departure", "departure", "through"])
        self.assertEqual(e.loc[e.event == "departure"].minute.tolist(), [100, 5, 800])

    def test_zero_dwell_public_halt_gives_arrival_and_departure(self):
        # From the independent tests.
        self.assertEqual(events(_published(_row(dep_min=600))).event.tolist(), ["arrival", "departure"])

    def test_pass_requires_explicit_flag(self):
        self.assertEqual(events(_published(_row(stop_status=CONFIRMED_PASS))).event.tolist(), ["through"])
        self.assertNotIn("through", set(events(_published(_row(stop_status=AMBIGUOUS_PASS, dep_min=600))).event))

    def test_single_call_unassigned_run_is_not_a_movement(self):
        df = _frame({"role": ["unknown"], "stop_status": [UNASSIGNED], "arr_min": [480], "dep_min": [None],
                     "arr_day": [0], "dep_day": [None]})
        self.assertEqual(len(events(df)), 0)


class LocalOriginTests(unittest.TestCase):
    """Decision 1: the local schedule stores one scheduled timestamp per call. Only a run's NTES route origin
    gives a (scheduled) departure; no actual time is read."""

    def _run(self, train, rows):
        return pd.DataFrame([{"train_no": train, "date": "2025-12-01", "station_code": s, "ts": pd.Timestamp(t)}
                             for s, t in rows])

    def test_timestamp_at_route_origin_is_departure_and_others_stay_arrivals(self):
        d = self._run("11111", [("NDLS", "2025-12-01 06:00"), ("LKO", "2025-12-01 14:30"),
                                ("BCT", "2025-12-01 20:10")])
        out = local_schedule_rows(d, {"11111": "NDLS"}).set_index("station_code")
        self.assertEqual(out.loc["NDLS", "role"], "origin")
        self.assertEqual(out.loc["NDLS", "dep_min"], 6 * 60)
        self.assertTrue(np.isnan(out.loc["NDLS", "arr_min"]))
        self.assertEqual(out.loc["LKO", "role"], "intermediate")
        self.assertTrue(np.isnan(out.loc["LKO", "dep_min"]))

    def test_origin_gives_departure_not_arrival(self):
        # Replaces the independent 'presence only' assertion (decision 1).
        d = self._run("11111", [("NDLS", "2025-12-01 06:00"), ("LKO", "2025-12-01 14:30")])
        e = events(_frame(local_schedule_rows(d, {"11111": "NDLS"}).query("station_code == 'NDLS'")))
        self.assertEqual(e.event.tolist(), ["departure"])

    def test_run_starting_mid_route_gives_no_departure(self):
        d = self._run("22222", [("NDLS", "2025-12-01 09:00"), ("LKO", "2025-12-01 13:00")])
        out = local_schedule_rows(d, {"22222": "BCT"}).set_index("station_code")
        self.assertTrue(out.dep_min.isna().all())
        self.assertEqual(out.loc["NDLS", "stop_status"], LISTED_UNFLAGGED)
        self.assertEqual(out.loc["LKO", "role"], "terminal")

    def test_single_call_run(self):
        d = self._run("33333", [("NDLS", "2025-12-01 09:00")])
        self.assertEqual(local_schedule_rows(d, {"33333": "BCT"}).stop_status.tolist(), [UNASSIGNED])
        ref = {"33333": _ref({"BCT", "NDLS"}, set(), origin="BCT", terminal="NDLS")}
        out = local_schedule_rows(d, ref)
        self.assertEqual(out.role.tolist(), ["terminal"])
        self.assertTrue(out.dep_min.isna().all())

    def test_origin_disagreeing_with_ntes_is_flagged_and_keeps_local_value(self):
        d = self._run("44444", [("NDLS", "2025-12-01 06:00"), ("LKO", "2025-12-01 14:30")])
        ref = {"44444": _ref({"NDLS", "LKO"}, set(), origin="NDLS", terminal="LKO", origin_dep="06:05")}
        out = local_schedule_rows(d, ref).set_index("station_code")
        self.assertEqual(out.loc["NDLS", "review_flag"], "origin_time_disagrees_with_ntes_ptt")
        self.assertEqual(out.loc["NDLS", "dep_min"], 6 * 60)
        ref["44444"]["origin_ptt_departure"] = "06:00"
        self.assertTrue(pd.isna(local_schedule_rows(d, ref).set_index("station_code").loc["NDLS", "review_flag"]))

    def test_inferred_pass_applies_to_local_rows_only_with_equal_times(self):
        d = self._run("55555", [("NDLS", "2025-12-01 06:00"), ("GZB", "2025-12-01 06:40"),
                                ("LKO", "2025-12-01 14:30")])
        d["equal_times"] = [None, True, None]
        ref = {"55555": _ref({"NDLS", "LKO"}, {"NDLS", "GZB", "LKO"}, origin="NDLS", terminal="LKO")}
        out = local_schedule_rows(d, ref).set_index("station_code")
        self.assertEqual(out.loc["GZB", "stop_status"], INFERRED_PASS)
        d["equal_times"] = [None, None, None]
        self.assertEqual(local_schedule_rows(d, ref).set_index("station_code").loc["GZB", "stop_status"],
                         LISTED_UNFLAGGED)


class ApplicableDateTests(unittest.TestCase):
    def _entry(self, valid_to):
        return pd.DataFrame([{
            "train_no": "1", "station_code": "NDLS", "role": "intermediate", "stop_status": CONFIRMED_HALT,
            "arr_min": 600, "dep_min": 610, "arr_day": 0, "dep_day": 0, "origin_mask": "1000000",
            "valid_from": "2025-12-01", "valid_to": valid_to, "valid_mmdd": None}])

    def test_published_entry_counts_only_on_running_days_inside_validity(self):
        # Monday-only train in Dec 2025 - Jan 2026: 1 and 8 Dec are Mondays inside the window.
        ent = dated_entries("ntes_2025_11", self._entry("2025-12-08"))
        self.assertEqual(ent.station_date.dt.strftime("%Y-%m-%d").tolist(), ["2025-12-01", "2025-12-08"])
        ent = dated_entries("ntes_2025_11", self._entry("2025-12-07"))
        self.assertEqual(ent.station_date.dt.strftime("%Y-%m-%d").tolist(), ["2025-12-01"])

    def test_departure_on_first_day_after_arrival_the_evening_before_is_kept(self):
        # Daily, arrives 23:55 on day 0, departs 00:05 on day 1. The run arriving on 30 Nov departs on 1 Dec.
        e = _published(_row(arr_min=1435, dep_min=5, arr_day=0, dep_day=1))
        ev = dated_events("ntes_2025_11", dated_entries("ntes_2025_11", e))
        first = ev[ev.station_date == pd.Timestamp("2025-12-01")]
        self.assertEqual(sorted(first.event), ["arrival", "departure"])
        self.assertEqual(len(ev[ev.event == "departure"]), 62)
        self.assertEqual(len(ev[ev.event == "arrival"]), 62)


class AgreementTests(unittest.TestCase):
    """Decision 4, combining the agreement tests of both implementations."""

    def test_arrivals_and_departures_are_compared_separately(self):
        x = agreement(_comparable(_row()), _comparable(_row(dep_min=615)))
        self.assertEqual(len(x), 124)  # 62 dates x 2 event types
        self.assertEqual(x.groupby("event")["diff"].max().to_dict(), {"arrival": 0, "departure": 10})

    def test_key_includes_origin_date_and_station_date(self):
        a = _comparable(_row(valid_to="2025-11-30", arr_day=1, dep_day=1))
        self.assertEqual(len(a), 2)
        self.assertEqual(str(a.origin_date.iloc[0].date()), "2025-11-30")
        self.assertEqual(str(a.station_date.iloc[0].date()), "2025-12-01")

    def test_no_match_across_runs(self):
        # Same station date, different journey origin date: never compared.
        self.assertTrue(agreement(_comparable(_row(arr_day=1, dep_day=1)), _comparable(_row())).empty)

    def test_disjoint_validity_gives_no_comparison(self):
        self.assertTrue(agreement(_comparable(_row(valid_to="2025-12-31")),
                                  _comparable(_row(valid_from="2026-01-01"))).empty)

    def test_repeated_visits_are_excluded_not_cross_matched(self):
        self.assertTrue(_comparable(_row(), _row(arr_min=720, dep_min=725)).empty)

    def test_identical_rows_are_one_event(self):
        self.assertEqual(len(_comparable(_row(), _row())), 124)

    def test_technical_stops_are_not_public_times(self):
        self.assertTrue(_comparable(_row(stop_status=TECHNICAL_STOP)).empty)

    def test_inferred_passes_are_not_compared(self):
        self.assertTrue(_comparable(_row(stop_status=INFERRED_PASS, dep_min=600)).empty)


class ArchiveTests(unittest.TestCase):
    def test_existing_archive_is_never_replaced(self):
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder) / "archive.tar.gz"
            dest.write_bytes(b"original")
            with self.assertRaises(SystemExit):
                install(dest)
            self.assertEqual(dest.read_bytes(), b"original")

    def test_unverified_source_is_not_copied(self):
        with tempfile.TemporaryDirectory() as folder:
            src, dest = Path(folder) / "src.tar.gz", Path(folder) / "sub" / "dest.tar.gz"
            src.write_bytes(b"not the archive")
            with self.assertRaises(SystemExit):
                install(dest, src)
            self.assertFalse(dest.exists())
            self.assertEqual(len(NTES_SHA256), 64)


def _metrics(name):
    path = METRICS / f"{name}.csv"
    if not path.exists():
        raise unittest.SkipTest(f"{path} not generated")
    return pd.read_csv(path, dtype={"train_no": str})


class OutputTests(unittest.TestCase):
    """Checks on the generated metrics (both implementations had equivalents)."""

    def test_local_counts_and_origin_departures(self):
        s = _metrics("station_summary")
        local = s[s.source == "local_schedule"].set_index("station")
        self.assertEqual(local.unique_trains_in_period.to_dict(), dict(NDLS=49, GZB=39, UMB=35, LDH=26, LKO=57))
        # Decision 1: scheduled origin departures exist at NDLS, UMB and LKO only.
        self.assertGreater(local.loc["NDLS", "avg_daily_departures"], 0)
        self.assertEqual(local.loc["GZB", "avg_daily_departures"], 0)
        self.assertEqual(local.loc["LDH", "avg_daily_departures"], 0)

    def test_no_confirmed_pass_and_inferred_passes_kept_apart(self):
        s = _metrics("station_summary").set_index(["source", "station"])
        self.assertTrue((s.avg_daily_through.fillna(0) == 0).all())
        self.assertEqual(s.loc[("ntes_2025_11", "GZB"), "avg_daily_inferred_passes"], 71.32)
        p = _metrics("pass_through").set_index(["source", "station"])
        self.assertEqual(int(p.loc[("ntes_2025_11", "GZB"), "inferred_pass_rows"]), 176)
        self.assertEqual(int(p.loc[("ntes_2025_11", "GZB"), "inferred_pass_trains"]), 175)
        self.assertEqual(int(p.confirmed_pass_rows.sum()), 0)

    def test_origin_disagreements_flagged_with_both_values(self):
        d = _metrics("local_origin_disagreements")
        self.assertEqual(len(d), 210)
        self.assertEqual(d.train_no.nunique(), 7)
        self.assertTrue(d.local_scheduled_time.notna().all() and d.ntes_ptt_departure.notna().all())
        self.assertTrue((d.abs_diff_min > 0).all())

    def test_agreement_uses_full_key_and_separate_events(self):
        a = _metrics("time_agreement")
        self.assertEqual(set(a.event), {"arrival", "departure"})
        local_dep = a[((a.source_a == "local_schedule") | (a.source_b == "local_schedule")) & (a.event == "departure")]
        self.assertGreater(local_dep.matched_events.sum(), 0)

    def test_retrieval_evidence(self):
        e = _metrics("retrieval_evidence")
        self.assertTrue(e.train_no.is_unique)
        self.assertEqual(e.listing_status.value_counts().to_dict(), {"present": 1054, "absent": 500})
        both = e[e.independent_http_status.notna()]
        self.assertEqual(len(both), 1054)
        self.assertTrue(both.sha256_agrees.astype(bool).all())
        self.assertTrue((e.loc[e.listing_status == "absent", "http_status"] == 404).all())


if __name__ == "__main__":
    unittest.main()
