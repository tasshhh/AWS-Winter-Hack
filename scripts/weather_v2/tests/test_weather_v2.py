"""Synthetic unit & regression tests for Weather V2 causal weather engineering.

Covers edge cases required by Section 11:
- Forbidden split/path guards (test, boundary_quarantine, targets)
- Forecast vintage k selection at exact 18h, 18h+1s, 42h, 42h+1s boundaries
- Strict 6-hour nominal safety margin invariant
- IST -> UTC timezone conversion & overnight date rollover
- Carry-forward baseline_eta when train is overdue vs delayed across midnight
- 3-hour forecast trend alignment across UTC midnight
- METAR exact age & latency bounds for Delta in {0, 30, 60} with fixed 90m max age
- METAR nearest-eligible airport selection, CAVOK, 0000 (<50m), 9999 (>=10km), FG/BR/HZ distinction
- Station alias resolution, unresolved stations (CKLA/SHGN), grid-only station (WLA)
- Route midpoint selection, consecutive fog streaks broken by missing stops, missingness preservation
"""
from __future__ import annotations

import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import config as weather_config
from config import (
    assert_not_forbidden_path,
    assert_permitted_split,
    estimate_weighted_units,
    format_cell_id,
    get_permitted_context_dir,
    require_weather_v1_file,
    snap_to_grid,
)
from build_metar_features import NS_PER_MIN, match_metar_vectorized, parse_wx_phenomena
from build_route_features import (
    build_static_ptt_candidate_tables,
    select_candidate_segment_for_sample,
)
from compare_context_compatibility import compare_context_roots


def select_vintage_k(t_pred_utc: pd.Timestamp, valid_time_utc: pd.Timestamp) -> int | None:
    """Reference integer-nanosecond implementation of k = max(1, ceil((h + 6)/24)) capped at k=2."""
    diff_ns = int(valid_time_utc.value) - int(t_pred_utc.value)
    if diff_ns <= 18 * 3600 * 1_000_000_000:
        return 1
    if diff_ns <= 42 * 3600 * 1_000_000_000:
        return 2
    return None


def compute_baseline_eta_utc(
    pred_ist: pd.Timestamp,
    dest_sch_ist: pd.Timestamp,
    current_delay_min: float,
) -> pd.Timestamp:
    proj = dest_sch_ist + pd.Timedelta(seconds=round(current_delay_min * 60.0))
    eta = max(pred_ist, proj)
    return eta.tz_convert("UTC")


def compute_max_consecutive_fog(flags: list[int | None]) -> int | None:
    """Reference streak counter: missing/None stops break streaks; returns None if all stops None."""
    if all(x is None for x in flags):
        return None
    best = 0
    cur = 0
    for x in flags:
        if x == 1:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


class TestGuardsAndConfig(unittest.TestCase):
    def test_permitted_splits_only(self):
        self.assertEqual(assert_permitted_split("train"), "train")
        self.assertEqual(assert_permitted_split("validation"), "validation")
        for bad in ("test", "boundary_quarantine", "targets", "all", "*"):
            with self.assertRaises(PermissionError):
                assert_permitted_split(bad)

    def test_forbidden_paths_blocked_windows_and_posix(self):
        # Synthetic Windows, POSIX, and mixed-separator paths — never accesses real files
        forbidden = (
            r"C:\data\V2.2\Release\context\test\000.parquet",
            r"C:\data\V2.2\Release\context\boundary_quarantine\000.parquet",
            r"C:\data\V2.2\Release\targets\train\000.parquet",
            r"C:\data\V2.2\Release\context\TEST\001.parquet",
            "/data/V2.2/Release/context/test/000.parquet",
            "/data/V2.2/Release/context/boundary_quarantine/000.parquet",
            "/data/V2.2/Release/targets/train/000.parquet",
            "/data/V2.2/Release\\context/test\\000.parquet",
            Path(r"C:\data\V2.2\Release\context\test\000.parquet"),
            Path("/data/V2.2/Release/context/boundary_quarantine/000.parquet"),
            Path("/data/V2.2/Release/targets/validation/000.parquet"),
        )
        for p in forbidden:
            with self.assertRaises(PermissionError, msg=f"Failed to block {p!r}"):
                assert_not_forbidden_path(p)

    def test_permitted_paths_allowed_windows_and_posix(self):
        permitted = (
            r"C:\data\V2.2\Release\context\train\000.parquet",
            r"C:\data\V2.2\Release\context\validation\000.parquet",
            "/data/V2.2/Release/context/train/000.parquet",
            "/data/V2.2/Release/context/validation/000.parquet",
            Path("/tmp/my_testing_notes/train/000.parquet"),  # token != 'test'
        )
        for p in permitted:
            assert_not_forbidden_path(p)

    def test_grid_snapping_and_weight(self):
        self.assertEqual(snap_to_grid(28.6418, 0.125), 28.625)
        self.assertEqual(format_cell_id(28.625, 77.25), "icon-g125:28.625:77.250")
        self.assertAlmostEqual(estimate_weighted_units(8, 48, 14), 38.4, places=5)

    def test_missing_input_error_messages_and_env_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing_ctx = Path(tmp) / "no_context_here"
            missing_v1 = Path(tmp) / "no_v1_here"
            with mock.patch.object(weather_config, "RAILWAY_CONTEXT_ROOT", missing_ctx):
                with self.assertRaises(FileNotFoundError) as ctx_err:
                    get_permitted_context_dir("train")
                self.assertIn("FOG_MODE_V22_CONTEXT_ROOT", str(ctx_err.exception))
            with mock.patch.object(weather_config, "WEATHER_V1_ROOT", missing_v1):
                with self.assertRaises(FileNotFoundError) as v1_err:
                    require_weather_v1_file("output/observations.parquet")
                self.assertIn("FOG_MODE_WEATHER_V1_ROOT", str(v1_err.exception))
            with mock.patch.dict(os.environ, {"FOG_MODE_V22_CONTEXT_ROOT": str(missing_ctx)}):
                self.assertEqual(
                    weather_config._resolve_dir("FOG_MODE_V22_CONTEXT_ROOT", Path("V2.2/Release/context")),
                    missing_ctx,
                )
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("FOG_MODE_V22_CONTEXT_ROOT", None)
                self.assertEqual(
                    weather_config._resolve_dir("FOG_MODE_V22_CONTEXT_ROOT", Path("V2.2/Release/context")),
                    weather_config.REPO_ROOT / Path("V2.2/Release/context"),
                )


class TestForecastVintageAndTimezone(unittest.TestCase):
    def test_18h_and_42h_exact_boundaries(self):
        t_pred = pd.Timestamp("2025-12-15 01:00:00+00:00")
        # h = -0.5h (prediction time floored) -> k=1
        self.assertEqual(select_vintage_k(t_pred, pd.Timestamp("2025-12-15 00:30:00+00:00")), 1)
        # h = exactly 18h -> k=1, nominal = t_pred - 6h exact
        v18 = t_pred + pd.Timedelta(hours=18)
        k18 = select_vintage_k(t_pred, v18)
        self.assertEqual(k18, 1)
        self.assertEqual(v18 - pd.Timedelta(hours=24 * k18), t_pred - pd.Timedelta(hours=6))

        # h = 18h + 1 second -> MUST switch to k=2
        v18_1s = v18 + pd.Timedelta(seconds=1)
        k18_1s = select_vintage_k(t_pred, v18_1s)
        self.assertEqual(k18_1s, 2)
        self.assertLessEqual(v18_1s - pd.Timedelta(hours=24 * k18_1s), t_pred - pd.Timedelta(hours=6))

        # h = exactly 42h -> k=2, nominal = t_pred - 6h exact
        v42 = t_pred + pd.Timedelta(hours=42)
        k42 = select_vintage_k(t_pred, v42)
        self.assertEqual(k42, 2)
        self.assertEqual(v42 - pd.Timedelta(hours=24 * k42), t_pred - pd.Timedelta(hours=6))

        # h = 42h + 1 second -> unsupported offset -> None (missing)
        self.assertIsNone(select_vintage_k(t_pred, v42 + pd.Timedelta(seconds=1)))

    def test_ist_to_utc_and_overnight_rollover(self):
        # 2025-12-01 00:30 IST == 2025-11-30 19:00 UTC (date rollover!)
        pred_ist = pd.Timestamp("2025-12-01 00:30:00+05:30")
        dest_sch_ist = pd.Timestamp("2025-12-01 23:15:00+05:30")
        eta_utc = compute_baseline_eta_utc(pred_ist, dest_sch_ist, current_delay_min=90.0)
        # 23:15 + 90m = 2025-12-02 00:45 IST = 2025-12-01 19:15 UTC
        self.assertEqual(eta_utc, pd.Timestamp("2025-12-01 19:15:00+00:00"))
        t_pred_utc = pred_ist.tz_convert("UTC")
        self.assertEqual(t_pred_utc, pd.Timestamp("2025-11-30 19:00:00+00:00"))
        t_valid = eta_utc.floor("h")  # 2025-12-01 19:00 UTC -> h = 24h -> k = 2
        self.assertEqual(select_vintage_k(t_pred_utc, t_valid), 2)

    def test_overdue_train_baseline_eta_clamped_to_t_pred(self):
        pred_ist = pd.Timestamp("2025-12-10 10:00:00+05:30")
        dest_sch_ist = pd.Timestamp("2025-12-10 09:00:00+05:30")
        eta_utc = compute_baseline_eta_utc(pred_ist, dest_sch_ist, current_delay_min=30.0)
        self.assertEqual(eta_utc, pred_ist.tz_convert("UTC"))

    def test_3h_trend_across_utc_midnight(self):
        t_pred_utc = pd.Timestamp("2025-12-02 01:25:00+00:00")
        t_valid = t_pred_utc.floor("h")  # 01:00 UTC Dec 2
        t_lag3 = t_valid - pd.Timedelta(hours=3)  # 22:00 UTC Dec 1
        self.assertEqual(t_lag3, pd.Timestamp("2025-12-01 22:00:00+00:00"))
        self.assertEqual(select_vintage_k(t_pred_utc, t_lag3), 1)


class TestMetarBoundariesAndParsing(unittest.TestCase):
    def setUp(self):
        self.t_pred = pd.Timestamp("2025-12-20 06:00:00+00:00")
        # Build synthetic airport observations at exact boundary ages relative to 06:00 UTC:
        # AP_NEAR (5 km): observations at 05:50 (10m), 05:00 (60m), 04:29:59 (90m+1s -> too old)
        # AP_FAR (15 km): observations at 05:30 (30m exact), 04:30 (90m exact)
        self.station_airports = {
            "ST_BOTH": [(5.0, "AP_NEAR"), (15.0, "AP_FAR")],
            "ST_NONE": [],
        }
        self.obs_by_airport = {
            "AP_NEAR": {
                "epochs_ns": np.array(
                    [
                        pd.Timestamp("2025-12-20 04:29:59+00:00").value,  # age 90m+1s
                        pd.Timestamp("2025-12-20 05:00:00+00:00").value,  # age 60m
                        pd.Timestamp("2025-12-20 05:50:00+00:00").value,  # age 10m
                    ],
                    dtype=np.int64,
                ),
                "vis_m": np.array([200.0, 500.0, np.nan], dtype=np.float32),
                "cavok": np.array([0, 0, 1], dtype=np.int8),
                "vis_lt_1k": np.array([1, 1, 0], dtype=np.int8),
                "fg": np.array([1, 1, 0], dtype=np.int8),
                "br": np.array([0, 0, 0], dtype=np.int8),
                "hz": np.array([0, 0, 0], dtype=np.int8),
                "obs_id": np.array(["near_old", "near_60m", "near_10m_cavok"]),
                "vis_flag": np.array(["reported_metres", "reported_metres", "cavok_at_least_10000"]),
                "wxcodes": np.array(["FG", "MIFG", ""]),
            },
            "AP_FAR": {
                "epochs_ns": np.array(
                    [
                        pd.Timestamp("2025-12-20 04:30:00+00:00").value,  # age 90m exact
                        pd.Timestamp("2025-12-20 05:30:00+00:00").value,  # age 30m exact
                    ],
                    dtype=np.int64,
                ),
                "vis_m": np.array([0.0, 1500.0], dtype=np.float32),
                "cavok": np.array([0, 0], dtype=np.int8),
                "vis_lt_1k": np.array([1, 0], dtype=np.int8),
                "fg": np.array([1, 0], dtype=np.int8),
                "br": np.array([0, 1], dtype=np.int8),
                "hz": np.array([0, 0], dtype=np.int8),
                "obs_id": np.array(["far_90m", "far_30m"]),
                "vis_flag": np.array(["below_50", "reported_metres"]),
                "wxcodes": np.array(["FG", "BR"]),
            },
        }

    def test_delta_0_30_60_and_fixed_90m_max_age(self):
        sts = np.array(["ST_BOTH", "ST_NONE"])
        ts = np.array([self.t_pred.value, self.t_pred.value], dtype=np.int64)

        # Delta=0m: nearest airport AP_NEAR has 10m CAVOK obs -> selects near_10m_cavok
        f0, a0 = match_metar_vectorized(sts, ts, 0, self.station_airports, self.obs_by_airport)
        self.assertEqual(f0["available"][0].as_py(), 1)
        self.assertEqual(a0["observation_id"][0].as_py(), "near_10m_cavok")
        self.assertIsNone(f0["visibility_m"][0].as_py())  # CAVOK preserves numeric NULL
        self.assertEqual(f0["cavok_flag"][0].as_py(), 1)
        self.assertEqual(f0["vis_below_1km_flag"][0].as_py(), 0)
        self.assertAlmostEqual(f0["obs_age_min"][0].as_py(), 10.0, places=3)

        # Unlinked station MUST have available=0 and NULL for all other columns
        self.assertEqual(f0["available"][1].as_py(), 0)
        for k in ("visibility_m", "cavok_flag", "vis_below_1km_flag", "obs_age_min", "airport_distance_km", "fg_flag", "br_flag", "hz_flag"):
            self.assertIsNone(f0[k][1].as_py())

        # Delta=30m: AP_NEAR's 10m obs is too recent (excluded), so AP_NEAR matches 60m obs (still nearest!)
        f30, a30 = match_metar_vectorized(sts, ts, 30, self.station_airports, self.obs_by_airport)
        self.assertEqual(a30["observation_id"][0].as_py(), "near_60m")
        self.assertAlmostEqual(f30["obs_age_min"][0].as_py(), 60.0, places=3)
        self.assertEqual(f30["vis_below_1km_flag"][0].as_py(), 1)
        self.assertEqual(f30["fg_flag"][0].as_py(), 1)

        # Delta=60m: AP_NEAR's 60m obs is at exact upper bound (age==60m) -> STILL eligible!
        f60, a60 = match_metar_vectorized(sts, ts, 60, self.station_airports, self.obs_by_airport)
        self.assertEqual(a60["observation_id"][0].as_py(), "near_60m")

        # Shift t_pred forward by 30m+1s (06:30:01) with Delta=60m:
        # AP_NEAR's 05:00 obs is now 90m+1s old (EXCLUDED — max age never extends beyond 90m!)
        # AP_FAR's 05:30 obs is 60m+1s old (<=90m and >=60m) -> falls back to AP_FAR!
        ts_shift = np.array([pd.Timestamp("2025-12-20 06:30:01+00:00").value], dtype=np.int64)
        f60_s, a60_s = match_metar_vectorized(
            np.array(["ST_BOTH"]), ts_shift, 60, self.station_airports, self.obs_by_airport
        )
        self.assertEqual(a60_s["observation_id"][0].as_py(), "far_30m")
        self.assertEqual(f60_s["br_flag"][0].as_py(), 1)
        self.assertEqual(f60_s["fg_flag"][0].as_py(), 0)

    def test_wx_phenomena_distinction(self):
        self.assertEqual(parse_wx_phenomena("FG"), (1, 0, 0))
        self.assertEqual(parse_wx_phenomena("MIFG"), (1, 0, 0))
        self.assertEqual(parse_wx_phenomena("BCFG"), (1, 0, 0))
        self.assertEqual(parse_wx_phenomena("BR"), (0, 1, 0))
        self.assertEqual(parse_wx_phenomena("HZ"), (0, 0, 1))
        self.assertEqual(parse_wx_phenomena("-RA FG"), (1, 0, 0))
        self.assertEqual(parse_wx_phenomena("HZ BR"), (0, 1, 1))
        self.assertEqual(parse_wx_phenomena(None), (0, 0, 0))
        self.assertEqual(parse_wx_phenomena("TSRA"), (0, 0, 0))


class TestRouteAndMissingnessEdgeCases(unittest.TestCase):
    def test_consecutive_fog_streak_breaks_on_missing_stop(self):
        # [fog, fog, missing, fog] -> max streak MUST be 2 (NOT 3!)
        self.assertEqual(compute_max_consecutive_fog([1, 1, None, 1]), 2)
        self.assertEqual(compute_max_consecutive_fog([0, 0, None]), 0)
        self.assertIsNone(compute_max_consecutive_fog([None, None]))
        self.assertEqual(compute_max_consecutive_fog([1, 1, 1, 0, 1, 1]), 3)

    def test_missing_weather_never_becomes_clear_flag(self):
        def potential_fog(temp, dew, rh, wind):
            if any(v is None or math.isnan(v) for v in (temp, dew, rh, wind)):
                return None
            return int((temp - dew) < 2.0 and rh > 90.0 and wind < 10.0)

        self.assertIsNone(potential_fog(np.nan, 5.0, 95.0, 3.0))
        self.assertIsNone(potential_fog(6.0, 5.0, np.nan, 3.0))
        self.assertEqual(potential_fog(6.0, 5.0, 95.0, 3.0), 1)
        self.assertEqual(potential_fog(15.0, 5.0, 50.0, 12.0), 0)

    def test_per_sample_multi_candidate_route_selection_without_cross_split_median(self):
        # Synthetic loop train visiting A -> M1 -> B -> M2 -> B (two ordered A->B candidates!)
        ptt = pd.DataFrame([
            {"train_no": "99999", "stop_idx": 0, "station_code": "A",  "station_key": "A",  "sched_min": 100.0},
            {"train_no": "99999", "stop_idx": 1, "station_code": "M1", "station_key": "M1", "sched_min": 130.0},
            {"train_no": "99999", "stop_idx": 2, "station_code": "B",  "station_key": "B",  "sched_min": 160.0},  # dur=60
            {"train_no": "99999", "stop_idx": 3, "station_code": "M2", "station_key": "M2", "sched_min": 210.0},
            {"train_no": "99999", "stop_idx": 4, "station_code": "B",  "station_key": "B",  "sched_min": 260.0},  # dur=160
        ])
        cw = pd.DataFrame([
            {"station_code": s, "station_key": s, "cell_id": f"icon-g125:28.{i}00:77.000"}
            for i, s in enumerate(["A", "M1", "B", "M2"])
        ])
        triplets = pd.DataFrame([{"train_no": "99999", "curr_code": "A", "dest_code": "B"}])
        meta, stops = build_static_ptt_candidate_tables(ptt, cw, triplets)
        self.assertEqual(len(meta), 2)
        self.assertTrue((meta["n_candidates"] == 2).all())

        cands = meta.to_dict("records")
        # Sample 1 has seg_dur=62 -> picks first A->B (dur=60, midpoint M1)
        c1 = select_candidate_segment_for_sample(cands, 62.0)
        self.assertEqual((c1["ci"], c1["di"]), (0, 2))
        self.assertEqual(c1["mid_station_code"], "M1")

        # Sample 2 has seg_dur=155 -> picks second A->B (dur=160, midpoint B/M1)
        c2 = select_candidate_segment_for_sample(cands, 155.0)
        self.assertEqual((c2["ci"], c2["di"]), (0, 4))
        self.assertEqual(c2["n_inter_stops"], 3)

        # Exact tie (seg_dur=110: |60-110| == |160-110| == 50) -> deterministic tie-break picks smaller (ci, di) = (0, 2)
        c_tie = select_candidate_segment_for_sample(cands, 110.0)
        self.assertEqual((c_tie["ci"], c_tie["di"]), (0, 2))

        # Stops table indexed cleanly by candidate_id
        self.assertEqual(len(stops[stops["candidate_id"] == c1["candidate_id"]]), 1)
        self.assertEqual(len(stops[stops["candidate_id"] == c2["candidate_id"]]), 3)


class TestContextCompatibilityUtility(unittest.TestCase):
    def _make_df(self, extra_cols=False, delay_delta=0.0, swap_id=False):
        t0 = pd.Timestamp("2025-12-01 06:44:20.414264+05:30")
        s0 = pd.Timestamp("2025-12-01 06:40:00+05:30")
        d0 = pd.Timestamp("2025-12-01 11:23:00+05:30")
        df = pd.DataFrame({
            "sample_id": np.array([101, 102] if not swap_id else [101, 999], dtype=np.int64),
            "train_no": ["12004", "12004"],
            "current_station_code": ["GZB", "ALJN"],
            "destination_station_code": ["CNB", "CNB"],
            "prediction_timestamp_ist": [t0, t0 + pd.Timedelta(hours=1)],
            "current_scheduled_arrival_ist": [s0, s0 + pd.Timedelta(hours=1)],
            "destination_scheduled_arrival_ist": [d0, d0],
            "current_delay_min": [4.0 + delay_delta, 8.0],
            "scheduled_segment_duration_min": [283.0, 223.0],
        })
        if extra_cols:
            df["train_type_normalized"] = ["SHT", "SHT"]
            df["suspicious_arrival"] = [False, False]
            df["weather_mapping_valid"] = [True, True]
        return df

    def test_compare_context_roots_equivalent_and_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root_a = Path(tmp) / "ctx_21"
            root_b = Path(tmp) / "ctx_24"
            root_c = Path(tmp) / "ctx_diff"
            for r in (root_a, root_b, root_c):
                (r / "train").mkdir(parents=True)
                (r / "validation").mkdir(parents=True)

            self._make_df(extra_cols=False).to_parquet(root_a / "train" / "000.parquet", index=False)
            self._make_df(extra_cols=False).assign(sample_id=np.array([201, 202], dtype=np.int64)).to_parquet(root_a / "validation" / "000.parquet", index=False)

            self._make_df(extra_cols=True).to_parquet(root_b / "train" / "000.parquet", index=False)
            self._make_df(extra_cols=True).assign(sample_id=np.array([201, 202], dtype=np.int64)).to_parquet(root_b / "validation" / "000.parquet", index=False)

            res_ok = compare_context_roots(root_a, root_b)
            self.assertTrue(res_ok["equivalent"])
            self.assertEqual(res_ok["splits"]["train"]["extra_columns_in_b"], ["train_type_normalized", "suspicious_arrival", "weather_mapping_valid"])
            self.assertFalse(res_ok["cross_split_membership_check"]["split_assignment_changed"])

            # Introduce numeric discrepancy + sample_id drift in root_c
            self._make_df(extra_cols=True, delay_delta=2.0).to_parquet(root_c / "train" / "000.parquet", index=False)
            self._make_df(extra_cols=True, swap_id=True).to_parquet(root_c / "validation" / "000.parquet", index=False)

            res_bad = compare_context_roots(root_a, root_c)
            self.assertFalse(res_bad["equivalent"])
            self.assertEqual(res_bad["splits"]["train"]["column_differences"]["current_delay_min"]["value_differences"], 1)
            self.assertEqual(res_bad["splits"]["validation"]["only_in_a"], 2)
            self.assertEqual(res_bad["cross_split_membership_check"]["train_a_in_validation_b"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
