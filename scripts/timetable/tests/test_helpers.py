"""Unit tests for timetable helpers: py -m unittest discover scripts/timetable/tests"""
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import clock_to_min, days_to_mask, rollover, shift_mask  # noqa: E402
from compute_metrics import events, in_mmdd  # noqa: E402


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

    def test_events_split_halts_terminals_and_passes(self):
        df = pd.DataFrame({
            "role": ["origin", "intermediate", "intermediate", "terminal", "intermediate"],
            "stop_kind": ["halt", "halt", "pass", "halt", "halt"],
            "arr_min": [None, 1435, 600, 700, 800], "dep_min": [100, 5, 600, None, 800],
            "arr_day": [None, 0, 0, 1, 0], "dep_day": [0, 1, 0, None, 0],
        }).astype({c: "Int64" for c in ("arr_min", "dep_min", "arr_day", "dep_day")})
        e = events(df)
        self.assertEqual(sorted(e.event), ["arrival", "arrival", "departure", "departure", "through", "through"])
        self.assertEqual(e.loc[e.event == "departure"].minute.tolist(), [100, 5])

    def test_in_mmdd_wraps_the_year(self):
        origin = pd.Series(pd.to_datetime(["2026-12-15", "2026-07-01", "2026-07-01"]))
        window = pd.Series(["11-01..06-09", "11-01..06-09", None])
        self.assertEqual(in_mmdd(origin, window).tolist(), [True, False, True])


if __name__ == "__main__":
    unittest.main()
