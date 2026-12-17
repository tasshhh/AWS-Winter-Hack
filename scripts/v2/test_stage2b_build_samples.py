"""Unit and benchmark test suite for Stage 2B (Build one row per prediction).

All expected benchmark counts live strictly here (never hardcoded in runtime code):
  - Step 1 / 1a: 158,306 obs, 64,264 X, 64,399 Y, 6,894 journeys, 1:1 key map, shuffle invariance
  - Step 1b: 5,768 candidates across 139 trains (5,761 unsequenced, 0 in X/Y);
             4,645 inferred, 1,008 missing timetable evidence, 97 unmatched WTT, 18 in PTT;
             12004: 60 AMS + 1 CPB; 15705 BNY on 2026-01-12 is WTT-only and inside 0 accepted pairs
  - Step 2: B01 = 485,702; rejected (y.a <= x.t) = 249; B02 = 485,453;
            58,243 distinct triggers, 58,299 distinct destinations, 5,750 journeys, 60,535 overdue (y.s <= x.t)
  - Steps 3-6: exact allowlist schemas, column_policy.json coverage & default-deny, identities <= 1e-8 min (rtol=0)
  - Step 7: 12004 nested-loop parity (60 GZB->ON), 2025-12-01 exact values (+4, +8, +4, 5 non-NR halts),
            stale 12371 BOY absent from X, reloaded 4 sample tables + 2 obs-level auxiliary tables
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts" / "v2"))

import stage2b_build_samples as s2b  # noqa: E402


class TestStage2BUnitLogic(unittest.TestCase):
    def test_canonical_ids_and_shuffle_invariance(self) -> None:
        df = pd.DataFrame(
            {
                "train_no": ["12004", "12004", "01234"],
                "date": ["2025-12-01", "2025-12-01", "2025-12-02"],
                "station_code": ["GZB", "AMS", "NDLS"],
                "original_seq": [8.0, np.nan, 0.0],
                "raw_csv_row_index": [10, 18, 0],
            }
        )
        c1 = s2b.build_canonical_keys(df)
        self.assertEqual(
            c1["observation_id"].tolist(),
            ["12004|2025-12-01|GZB|8", "12004|2025-12-01|AMS|NA", "01234|2025-12-02|NDLS|0"],
        )
        self.assertEqual(c1["journey_id"].tolist(), ["12004|2025-12-01", "12004|2025-12-01", "01234|2025-12-02"])

        # Shuffled row order must map to identical canonical IDs per raw key
        shuf = df.iloc[[2, 0, 1]].reset_index(drop=True)
        c2 = s2b.build_canonical_keys(shuf)
        m = c1.merge(c2, on=["train_no", "date", "raw_csv_row_index"], suffixes=("_1", "_2"))
        self.assertTrue((m["observation_id_1"] == m["observation_id_2"]).all())
        self.assertTrue((m["journey_id_1"] == m["journey_id_2"]).all())

    def test_non_integral_original_seq_raises_under_require(self) -> None:
        bad = pd.DataFrame(
            {
                "train_no": ["12004"],
                "date": ["2025-12-01"],
                "station_code": ["GZB"],
                "original_seq": [8.5],
            }
        )
        with self.assertRaises(ValueError):
            s2b.build_canonical_keys(bad)

    def test_circular_minute_diff(self) -> None:
        self.assertEqual(s2b._circular_minute_diff("12:47", "12:29"), 18.0)
        self.assertEqual(s2b._circular_minute_diff("00:05", "23:55"), 10.0)
        self.assertEqual(s2b._circular_minute_diff("23:55", "00:05"), -10.0)

    def test_sample_id_sha256_format(self) -> None:
        tid = "12004|2025-12-01|GZB|8"
        did = "12004|2025-12-01|ON|72"
        sid = s2b.sha256_hex_utf8(f"{tid}->{did}")
        self.assertEqual(len(sid), 64)
        self.assertEqual(sid, sid.lower())


class TestStage2BPublishedOutputsAndBenchmarks(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.samples_dir = s2b.STAGE2B_SAMPLES_DIR
        cls.meta_dir = s2b.STAGE2B_META_DIR

        cls.ctx = pd.read_parquet(cls.samples_dir / "prediction_context.parquet")
        cls.tgt = pd.read_parquet(cls.samples_dir / "prediction_targets.parquet")
        cls.rc = pd.read_parquet(cls.samples_dir / "route_context.parquet")
        cls.aud = pd.read_parquet(cls.samples_dir / "prediction_audit.parquet")
        cls.km = pd.read_parquet(cls.samples_dir / "stage2a_key_map.parquet")
        cls.pt = pd.read_parquet(cls.samples_dir / "pass_through_audit.parquet")
        cls.rej = pd.read_parquet(cls.samples_dir / "rejected_time_pairs.parquet")
        cls.policy = json.loads((cls.meta_dir / "column_policy.json").read_text(encoding="utf-8"))
        cls.summary = json.loads((cls.meta_dir / "stage2b_summary.json").read_text(encoding="utf-8"))

        cls.obs_2a = pd.read_parquet(s2b.STAGE2A_OBS_PATH)
        cls.x_2a = pd.read_parquet(s2b.STAGE2A_TRIG_PATH)
        cls.y_2a = pd.read_parquet(s2b.STAGE2A_DEST_PATH)

    def test_step1_and_1a_expected_counts(self) -> None:
        self.assertEqual(len(self.obs_2a), 158306)
        self.assertEqual(len(self.x_2a), 64264)
        self.assertEqual(len(self.y_2a), 64399)
        self.assertEqual(len(self.km), 158306)
        self.assertEqual(self.km["observation_id"].nunique(), 158306)
        self.assertEqual(self.km["journey_id"].nunique(), 6894)
        self.assertEqual(self.km["stage2a_journey_id"].nunique(), 6894)
        self.assertNotIn("sample_id", self.km.columns)

    def test_step1b_pass_through_benchmarks(self) -> None:
        self.assertEqual(len(self.pt), 5768)
        self.assertEqual(self.pt["train_no"].nunique(), 139)
        self.assertEqual(int(self.pt["original_seq"].isna().sum()), 5761)
        self.assertEqual(int(self.pt["reconstructed_seq"].isna().sum()), 5761)
        self.assertNotIn("sample_id", self.pt.columns)

        cls_counts = self.pt["classification"].value_counts().to_dict()
        self.assertEqual(cls_counts.get("inferred_pass_through"), 4645)
        self.assertEqual(cls_counts.get("missing_timetable_evidence"), 1008)
        self.assertEqual(cls_counts.get("unmatched_wtt_code"), 97)
        self.assertEqual(cls_counts.get("present_in_ptt"), 18)

        # Zero candidates in X or Y
        km_map = self.km.set_index("stage2a_obs_id")["observation_id"]
        x_canon_ids = set(self.x_2a["obs_id"].map(km_map).tolist())
        y_canon_ids = set(self.y_2a["obs_id"].map(km_map).tolist())
        pt_ids = set(self.pt["observation_id"].tolist())
        self.assertTrue(pt_ids.isdisjoint(x_canon_ids))
        self.assertTrue(pt_ids.isdisjoint(y_canon_ids))

        # Train 12004: 60 AMS and 1 CPB
        pt_12004 = self.pt.loc[self.pt["train_no"] == "12004"]
        self.assertEqual(int((pt_12004["station_code"] == "AMS").sum()), 60)
        self.assertEqual(int((pt_12004["station_code"] == "CPB").sum()), 1)
        self.assertTrue(bool(pt_12004["inferred_pass_through"].all()))

        # Train 15705 BNY on 2026-01-12: sequenced equal-time with halts_here=1, WTT-only, inside 0 accepted pairs
        bny = self.pt.loc[
            (self.pt["train_no"] == "15705") & (self.pt["journey_date"] == "2026-01-12") & (self.pt["station_code"] == "BNY")
        ]
        self.assertEqual(len(bny), 1)
        self.assertEqual(int(bny.iloc[0]["halts_here"]), 1)
        self.assertTrue(bool(bny.iloc[0]["inferred_pass_through"]))
        self.assertEqual(int(bny.iloc[0]["ptt_match_count"]), 0)
        self.assertEqual(int(bny.iloc[0]["wtt_match_count"]), 1)
        bny_seq = int(bny.iloc[0]["reconstructed_seq"])

        j15 = self.ctx.merge(self.rc[["sample_id", "current_reconstructed_seq", "destination_reconstructed_seq"]], on="sample_id")
        j15 = j15.loc[j15["journey_id"] == "15705|2026-01-12"]
        spanning_bny = j15.loc[(j15["current_reconstructed_seq"] < bny_seq) & (bny_seq < j15["destination_reconstructed_seq"])]
        self.assertEqual(len(spanning_bny), 0)

    def test_step2_pair_waterfall_benchmarks(self) -> None:
        pw = self.summary["pair_waterfall"]
        self.assertEqual(pw["B01_downstream_pairs_before_time_check"], 485702)
        self.assertEqual(pw["rejected_y_a_le_x_t"], 249)
        self.assertEqual(len(self.rej), 249)
        self.assertEqual(pw["B02_valid_pairs"], 485453)
        self.assertEqual(len(self.ctx), 485453)
        self.assertEqual(len(self.tgt), 485453)
        self.assertEqual(len(self.rc), 485453)
        self.assertEqual(len(self.aud), 485453)
        self.assertEqual(self.ctx["trigger_id"].nunique(), 58243)
        self.assertEqual(self.ctx["destination_event_id"].nunique(), 58299)
        self.assertEqual(self.ctx["journey_id"].nunique(), 5750)
        self.assertEqual(
            int((self.ctx["destination_scheduled_arrival_ist"] <= self.ctx["prediction_timestamp_ist"]).sum()),
            60535,
        )

    def test_schemas_identities_and_policy(self) -> None:
        self.assertEqual(list(self.ctx.columns), s2b.PREDICTION_CONTEXT_ALLOWLIST)
        self.assertEqual(list(self.tgt.columns), s2b.PREDICTION_TARGETS_ALLOWLIST)
        self.assertEqual(list(self.rc.columns), s2b.ROUTE_CONTEXT_COLUMNS)

        # Same unique 485,453 sample IDs across all 4 tables
        s_ctx = set(self.ctx["sample_id"])
        self.assertEqual(len(s_ctx), 485453)
        self.assertEqual(s_ctx, set(self.tgt["sample_id"]))
        self.assertEqual(s_ctx, set(self.rc["sample_id"]))
        self.assertEqual(s_ctx, set(self.aud["sample_id"]))

        # Exact identities atol=1e-8, rtol=0
        m = self.ctx.merge(self.tgt, on="sample_id", validate="one_to_one").merge(
            self.rc, on="sample_id", validate="one_to_one"
        )
        self.assertTrue(
            np.allclose(
                m["current_delay_min"] + m["target_delay_change_min"],
                m["target_arrival_delay_min"],
                rtol=0.0,
                atol=1e-8,
            )
        )
        self.assertTrue(
            np.allclose(
                m["scheduled_remaining_min"] + m["target_arrival_delay_min"],
                m["actual_remaining_min"],
                rtol=0.0,
                atol=1e-8,
            )
        )
        # Strict time ordering x.a <= x.t < y.a <= y.t and x.i < y.i
        self.assertTrue((m["current_reconstructed_seq"] < m["destination_reconstructed_seq"]).all())
        self.assertTrue((m["current_actual_arrival_ist"] <= m["prediction_timestamp_ist"]).all())
        self.assertTrue((m["prediction_timestamp_ist"] < m["destination_actual_arrival_ist"]).all())
        self.assertTrue((m["destination_actual_arrival_ist"] <= m["destination_reported_at_ist"]).all())
        self.assertFalse(self.tgt.isna().any().any())

        # Every column of all 7 tables has a valid role in column_policy.json
        valid_roles = set(self.policy["valid_roles"])
        for tname, df in [
            ("prediction_context.parquet", self.ctx),
            ("prediction_targets.parquet", self.tgt),
            ("route_context.parquet", self.rc),
            ("prediction_audit.parquet", self.aud),
            ("stage2a_key_map.parquet", self.km),
            ("pass_through_audit.parquet", self.pt),
            ("rejected_time_pairs.parquet", self.rej),
        ]:
            t_pol = self.policy["tables"][tname]
            self.assertEqual(set(t_pol.keys()), set(df.columns), f"Policy keys mismatch for {tname}")
            self.assertTrue(set(t_pol.values()).issubset(valid_roles))

    def test_train_12004_60_samples_and_dec01_exact_values(self) -> None:
        m = self.ctx.merge(self.tgt, on="sample_id", validate="one_to_one").merge(
            self.rc, on="sample_id", validate="one_to_one"
        )
        t12 = m.loc[m["train_no"] == "12004"]
        self.assertEqual(len(t12), 60)
        self.assertTrue((t12["current_station_code"] == "GZB").all())
        self.assertTrue((t12["destination_station_code"] == "ON").all())

        d1 = t12.loc[t12["journey_date"] == "2025-12-01"]
        self.assertEqual(len(d1), 1)
        r = d1.iloc[0]
        self.assertEqual(str(r["current_scheduled_arrival_ist"]), "2025-12-01 06:40:00+05:30")
        self.assertEqual(str(r["current_actual_arrival_ist"]), "2025-12-01 06:44:00+05:30")
        self.assertEqual(str(r["prediction_timestamp_ist"]), "2025-12-01 06:44:20.414264+05:30")
        self.assertEqual(str(r["destination_scheduled_arrival_ist"]), "2025-12-01 11:54:00+05:30")
        self.assertEqual(str(r["destination_actual_arrival_ist"]), "2025-12-01 12:02:00+05:30")
        self.assertAlmostEqual(float(r["current_delay_min"]), 4.0, places=8)
        self.assertAlmostEqual(float(r["target_arrival_delay_min"]), 8.0, places=8)
        self.assertAlmostEqual(float(r["target_delay_change_min"]), 4.0, places=8)
        self.assertEqual(int(r["intermediate_scheduled_halts"]), 5)
        self.assertEqual(int(r["intermediate_non_nr_halts"]), 5)
        self.assertEqual(int(r["intermediate_unknown_zone_halts"]), 0)

    def test_stale_12371_boy_absent_from_triggers(self) -> None:
        boy_row = self.km.loc[
            (self.km["train_no"] == "12371") & (self.km["date"] == "2026-01-12") & (self.km["station_code"] == "BOY")
        ]
        self.assertEqual(len(boy_row), 1)
        boy_id = str(boy_row.iloc[0]["observation_id"])
        km_map = self.km.set_index("stage2a_obs_id")["observation_id"]
        x_canon_ids = set(self.x_2a["obs_id"].map(km_map).tolist())
        y_canon_ids = set(self.y_2a["obs_id"].map(km_map).tolist())
        # BOY must be absent from X and present in Y
        self.assertNotIn(boy_id, x_canon_ids)
        self.assertIn(boy_id, y_canon_ids)
        self.assertEqual(int((self.ctx["trigger_id"] == boy_id).sum()), 0)
        # On 12371 2026-01-12, its sole upstream NR trigger BSB reported at 19:56:47 > BOY arrival 19:51:00
        self.assertEqual(int((self.ctx["destination_event_id"] == boy_id).sum()), 0)
        self.assertEqual(int((self.rej["destination_event_id"] == boy_id).sum()), 1)
        # Confirm stale rows overall were NOT removed from Y and appear as accepted destinations
        self.assertGreater(int(self.aud["destination_was_stale_trigger"].sum()), 0)


if __name__ == "__main__":
    unittest.main()
