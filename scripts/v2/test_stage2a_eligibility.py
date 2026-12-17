"""Comprehensive unit and integration tests for Stage 2A (Fog_Mode_Stage_2A).

Covers:
  - Exact whole-token A08 matching (rejects partial substring matches and ignores duplicate_shadow_quarantined)
  - First-failure precedence (A01 -> A09)
  - Synthetic stale tie: z.t == x.t MUST mark x stale; z.t == x.t + 1s MUST NOT mark x stale
  - Non-NR / terminal / otherwise ineligible witnesses in full R qualify to mark x stale
  - Unreported rows (reported == 0) NEVER infer staleness even with timestamps
  - Highest z.i witness selection when multiple downstream witnesses qualify
  - Origin cutoff rules (verified dep <= t vs > t vs arrival-only vs scheduled-only; never copying arrival into departure)
  - Terminal A04-A09 omitting A03 and Stage 2B time rule (target a > trigger t)
  - Full reloaded Parquet invariant verification on data/v2/stage2/eligibility/
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts" / "v2"))

import stage2a_eligibility as s2a  # noqa: E402


def _ts(iso_str: str | None) -> pd.Timestamp:
    if iso_str is None:
        return pd.NaT
    return pd.Timestamp(iso_str)


def _make_row(
    obs_id: int,
    train_no: str = "99999",
    date: str = "2026-01-10",
    seq: int | None = 2,
    station_code: str = "GZB",
    station_name: str = "GHAZIABAD JN.",
    railway_zone: str = "NR",
    is_nr_zone: bool = True,
    halt_class: str = "confirmed_scheduled_halt",
    reported: int = 1,
    origin_dep_status: str | None = None,
    has_zone_disagreement: bool = False,
    dq_flags: str = "",
    sch_arr: str | None = "2026-01-10T10:00:00+05:30",
    rel_arr: str | None = "2026-01-10T10:05:00+05:30",
    act_arr: str | None = None,
    rep_at: str | None = "2026-01-10T10:07:00+05:30",
    sch_dep: str | None = "2026-01-10T10:02:00+05:30",
    rel_dep: str | None = "2026-01-10T10:08:00+05:30",
    act_dep: str | None = None,
    is_origin: bool = False,
) -> dict:
    return {
        "obs_id": obs_id,
        "train_no": train_no,
        "date": date,
        "raw_csv_row_index": obs_id,
        "station_code": station_code,
        "station_name": station_name,
        "original_seq": float(seq) if seq is not None else np.nan,
        "reconstructed_seq": seq,
        "railway_zone": railway_zone,
        "is_nr_zone": is_nr_zone,
        "halt_class": halt_class,
        "reported": reported,
        "is_origin": is_origin,
        "origin_departure_status": origin_dep_status,
        "has_reference_zone_disagreement": has_zone_disagreement,
        "dq_flags": dq_flags,
        "sch_arrival_ist": _ts(sch_arr),
        "reliable_act_arrival_ist": _ts(rel_arr),
        "act_arrival_ist": _ts(act_arr if act_arr is not None else rel_arr),
        "reported_at_ist": _ts(rep_at),
        "sch_departure_ist": _ts(sch_dep),
        "reliable_act_departure_ist": _ts(rel_dep),
        "act_departure_ist": _ts(act_dep if act_dep is not None else rel_dep),
    }


def _build_df(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df["reconstructed_seq"] = df["reconstructed_seq"].astype("Int64")
    for col in [
        "sch_arrival_ist",
        "reliable_act_arrival_ist",
        "act_arrival_ist",
        "reported_at_ist",
        "sch_departure_ist",
        "reliable_act_departure_ist",
        "act_departure_ist",
    ]:
        df[col] = pd.to_datetime(df[col], utc=True).dt.tz_convert("Asia/Kolkata")
    return df


class TestStage2AUnitRules(unittest.TestCase):
    def test_a08_exact_whole_token_matching(self) -> None:
        self.assertFalse(s2a.has_duplicate_conflict_token(""))
        self.assertFalse(s2a.has_duplicate_conflict_token(None))
        self.assertFalse(s2a.has_duplicate_conflict_token(np.nan))
        self.assertFalse(s2a.has_duplicate_conflict_token("duplicate_shadow_quarantined"))
        self.assertFalse(s2a.has_duplicate_conflict_token("report_before_act_departure;duplicate_shadow_quarantined"))
        # Partial or superstring tokens must NOT match
        self.assertFalse(s2a.has_duplicate_conflict_token("duplicate_shadow_schedule_conflict_extra"))
        self.assertFalse(s2a.has_duplicate_conflict_token("my_duplicate_shadow_seq_conflict"))
        # Exact whole tokens MUST match
        self.assertTrue(s2a.has_duplicate_conflict_token("duplicate_shadow_schedule_conflict"))
        self.assertTrue(s2a.has_duplicate_conflict_token("duplicate_shadow_seq_conflict"))
        self.assertTrue(
            s2a.has_duplicate_conflict_token(
                "duplicate_shadow_quarantined;duplicate_shadow_schedule_conflict;report_before_act_departure"
            )
        )
        self.assertTrue(
            s2a.has_duplicate_conflict_token("missing_distance_km; duplicate_shadow_seq_conflict ")
        )

    def test_first_failure_precedence(self) -> None:
        rows = [
            # Fails A01 (and A02, A03, A05, A06) -> first_failure must be A01
            _make_row(0, seq=None, halt_class="uncertain_station_entry", reported=0, rel_arr=None, rep_at=None),
            # Origin i==1 -> fails A02
            _make_row(1, seq=1, station_code="NDLS", is_origin=True, origin_dep_status="verified_actual_departure"),
            # Non-NR intermediate -> fails A04 (even if also unreported A05)
            _make_row(2, seq=2, station_code="CNB", railway_zone="NCR", is_nr_zone=False, reported=0, halt_class="unreported_scheduled_halt", rel_arr=None, rep_at=None),
            # NR intermediate failing A06 (t < a) AND A07 -> first_failure must be A06
            _make_row(3, seq=3, station_code="ON", rel_arr="2026-01-10T11:00:00+05:30", rep_at="2026-01-10T10:59:00+05:30", has_zone_disagreement=True),
            # NR intermediate passing A01-A07, failing A08
            _make_row(4, seq=4, station_code="LKO", dq_flags="duplicate_shadow_quarantined;duplicate_shadow_schedule_conflict"),
            # NR intermediate passing A01-A08, failing A09 (journey in hard set)
            _make_row(5, seq=5, station_code="BE"),
            # Terminal i==6 -> fails A03
            _make_row(6, seq=6, station_code="ASR"),
        ]
        df = _build_df(rows)
        hard_set = {"99999_2026-01-10"}
        out, _, global_dup = s2a.compute_eligibility_flags(df, hard_set)
        self.assertEqual(global_dup, 1)
        expected_ff = ["A01", "A02", "A04", "A06", "A08", "A09", "A03"]
        self.assertEqual(out["first_failure"].tolist(), expected_ff)
        self.assertFalse(out["eligible_destination"].any())

    def test_synthetic_stale_tie_exact_vs_plus_one_second(self) -> None:
        """Exact specification test: z.t == x.t MUST mark x stale; z.t == x.t + 1s MUST NOT."""
        # Journey 1: exact tie z.t == x.t -> x MUST be stale
        rows_tie = [
            _make_row(10, train_no="80001", seq=1, station_code="NDLS", is_origin=True, origin_dep_status="verified_actual_departure",
                      sch_arr="2026-01-10T06:00:00+05:30", rel_arr="2026-01-10T06:00:00+05:30", rep_at="2026-01-10T06:01:00+05:30"),
            _make_row(11, train_no="80001", seq=2, station_code="GZB",
                      sch_arr="2026-01-10T06:30:00+05:30", rel_arr="2026-01-10T06:35:00+05:30", rep_at="2026-01-10T07:10:00+05:30"),
            _make_row(12, train_no="80001", seq=3, station_code="MB",
                      sch_arr="2026-01-10T07:00:00+05:30", rel_arr="2026-01-10T07:05:00+05:30", rep_at="2026-01-10T07:10:00+05:30"),  # z.t == x.t
            _make_row(13, train_no="80001", seq=4, station_code="LKO",
                      sch_arr="2026-01-10T09:00:00+05:30", rel_arr=None, rep_at=None, reported=0, halt_class="unreported_scheduled_halt"),
        ]
        # Journey 2: z.t is 1 second LATER than x.t -> x MUST NOT be stale
        rows_plus1s = [
            _make_row(20, train_no="80002", seq=1, station_code="NDLS", is_origin=True, origin_dep_status="verified_actual_departure",
                      sch_arr="2026-01-10T06:00:00+05:30", rel_arr="2026-01-10T06:00:00+05:30", rep_at="2026-01-10T06:01:00+05:30"),
            _make_row(21, train_no="80002", seq=2, station_code="GZB",
                      sch_arr="2026-01-10T06:30:00+05:30", rel_arr="2026-01-10T06:35:00+05:30", rep_at="2026-01-10T07:10:00+05:30"),
            _make_row(22, train_no="80002", seq=3, station_code="MB",
                      sch_arr="2026-01-10T07:00:00+05:30", rel_arr="2026-01-10T07:05:00+05:30", rep_at="2026-01-10T07:10:01+05:30"),  # z.t == x.t + 1s
            _make_row(23, train_no="80002", seq=4, station_code="LKO",
                      sch_arr="2026-01-10T09:00:00+05:30", rel_arr=None, rep_at=None, reported=0, halt_class="unreported_scheduled_halt"),
        ]
        df = _build_df(rows_tie + rows_plus1s)
        chron = pd.DataFrame(columns=["train_no", "date", "issue_type"])
        tables, _ = s2a.build_stage2a_tables(df, chron)
        obs = tables["observation_eligibility.parquet"].set_index("obs_id")

        # obs_id 11 (exact tie): MUST be stale, MUST remain eligible_destination, MUST NOT be eligible_trigger
        self.assertTrue(bool(obs.loc[11, "eligible_destination"]))
        self.assertTrue(bool(obs.loc[11, "stale"]))
        self.assertFalse(bool(obs.loc[11, "eligible_trigger"]))
        self.assertEqual(int(obs.loc[11, "stale_witness_obs_id"]), 12)

        # obs_id 21 (+1 second): MUST NOT be stale, MUST be both eligible_destination and eligible_trigger
        self.assertTrue(bool(obs.loc[21, "eligible_destination"]))
        self.assertFalse(bool(obs.loc[21, "stale"]))
        self.assertTrue(bool(obs.loc[21, "eligible_trigger"]))
        self.assertTrue(pd.isna(obs.loc[21, "stale_witness_obs_id"]))

    def test_stale_witness_non_nr_terminal_highest_seq_and_unreported_rejected(self) -> None:
        """Non-NR and terminal stops in full R qualify as witnesses; highest z.i is chosen; unreported rows never qualify."""
        rows = [
            _make_row(100, train_no="80003", seq=1, station_code="NDLS", is_origin=True, origin_dep_status="verified_actual_departure",
                      sch_arr="2026-01-10T06:00:00+05:30", rel_arr="2026-01-10T06:00:00+05:30", rep_at="2026-01-10T06:01:00+05:30"),
            # Candidate x at seq=2 reported late at 12:00
            _make_row(101, train_no="80003", seq=2, station_code="GZB",
                      sch_arr="2026-01-10T06:30:00+05:30", rel_arr="2026-01-10T06:35:00+05:30", rep_at="2026-01-10T12:00:00+05:30"),
            # Qualifying non-NR witness at seq=3 reported at 08:00
            _make_row(102, train_no="80003", seq=3, station_code="CNB", railway_zone="NCR", is_nr_zone=False,
                      sch_arr="2026-01-10T07:50:00+05:30", rel_arr="2026-01-10T07:55:00+05:30", rep_at="2026-01-10T08:00:00+05:30"),
            # Qualifying terminal witness at seq=4 reported at 11:30 (higher z.i -> MUST win!)
            _make_row(103, train_no="80003", seq=4, station_code="LJN", railway_zone="NER", is_nr_zone=False,
                      sch_arr="2026-01-10T11:00:00+05:30", rel_arr="2026-01-10T11:20:00+05:30", rep_at="2026-01-10T11:30:00+05:30"),

            # Second journey: only downstream row is unreported (even if timestamps were injected) -> MUST NOT make x stale
            _make_row(200, train_no="80004", seq=1, station_code="NDLS", is_origin=True, origin_dep_status="verified_actual_departure",
                      sch_arr="2026-01-10T06:00:00+05:30", rel_arr="2026-01-10T06:00:00+05:30", rep_at="2026-01-10T06:01:00+05:30"),
            _make_row(201, train_no="80004", seq=2, station_code="GZB",
                      sch_arr="2026-01-10T06:30:00+05:30", rel_arr="2026-01-10T06:35:00+05:30", rep_at="2026-01-10T12:00:00+05:30"),
            _make_row(202, train_no="80004", seq=3, station_code="ON", reported=0, halt_class="unreported_scheduled_halt",
                      sch_arr="2026-01-10T09:00:00+05:30", rel_arr="2026-01-10T09:00:00+05:30", rep_at="2026-01-10T09:05:00+05:30"),
        ]
        df = _build_df(rows)
        chron = pd.DataFrame(columns=["train_no", "date", "issue_type"])
        tables, _ = s2a.build_stage2a_tables(df, chron)
        obs = tables["observation_eligibility.parquet"].set_index("obs_id")
        stale = tables["stale_triggers.parquet"].set_index("obs_id")

        # obs_id 101: stale with 2 witnesses, highest z.i witness = 103 (LJN, seq=4, NER terminal)
        self.assertTrue(bool(obs.loc[101, "stale"]))
        self.assertEqual(int(obs.loc[101, "stale_witness_count"]), 2)
        self.assertEqual(int(obs.loc[101, "stale_witness_obs_id"]), 103)
        self.assertEqual(str(stale.loc[101, "stale_witness_station_code"]), "LJN")
        self.assertEqual(int(stale.loc[101, "stale_witness_reconstructed_seq"]), 4)

        # obs_id 201: downstream unreported row must NOT mark it stale
        self.assertFalse(bool(obs.loc[201, "stale"]))
        self.assertTrue(bool(obs.loc[201, "eligible_trigger"]))

    def test_origin_and_terminal_audit_rules(self) -> None:
        """Verify origin cutoff rules, terminal A04-A09 omitting A03, and Stage 2B target.a > trigger.t."""
        rows = [
            # Journey A: verified departure with dep <= t (has cutoff), one downstream E dest with a > t, one NR terminal passing A04-A09
            _make_row(300, train_no="80010", seq=1, station_code="NDLS", is_origin=True,
                      origin_dep_status="verified_actual_departure",
                      sch_arr="2026-01-10T06:00:00+05:30", rel_arr="2026-01-10T06:00:00+05:30",
                      sch_dep="2026-01-10T06:00:00+05:30", rel_dep="2026-01-10T06:05:00+05:30",
                      rep_at="2026-01-10T06:06:00+05:30"),
            _make_row(301, train_no="80010", seq=2, station_code="GZB",
                      sch_arr="2026-01-10T06:30:00+05:30", rel_arr="2026-01-10T06:35:00+05:30",
                      rep_at="2026-01-10T06:36:00+05:30"),
            # Terminal ASR with reliable arrival at 08:00 (> 06:36 trigger t) passing A04-A09
            _make_row(302, train_no="80010", seq=3, station_code="ASR",
                      sch_arr="2026-01-10T07:50:00+05:30", rel_arr="2026-01-10T08:00:00+05:30",
                      rep_at="2026-01-10T08:02:00+05:30"),

            # Journey B: verified departure with dep > t (NO cutoff), arrival-only check, and terminal with a <= trigger.t (must NOT pair!)
            _make_row(400, train_no="80011", seq=1, station_code="NDLS", is_origin=True,
                      origin_dep_status="verified_actual_departure",
                      sch_arr="2026-01-10T06:00:00+05:30", rel_arr="2026-01-10T06:00:00+05:30",
                      sch_dep="2026-01-10T06:00:00+05:30", rel_dep="2026-01-10T06:10:00+05:30",
                      rep_at="2026-01-10T06:05:00+05:30"),  # dep > t
            # Trigger whose t (09:00) is >= terminal a (08:00), and terminal reported at 09:05 so trigger is NOT stale
            _make_row(401, train_no="80011", seq=2, station_code="GZB",
                      sch_arr="2026-01-10T06:30:00+05:30", rel_arr="2026-01-10T06:35:00+05:30",
                      rep_at="2026-01-10T09:00:00+05:30"),
            _make_row(402, train_no="80011", seq=3, station_code="ASR",
                      sch_arr="2026-01-10T07:50:00+05:30", rel_arr="2026-01-10T08:00:00+05:30",
                      rep_at="2026-01-10T09:05:00+05:30"),
        ]
        df = _build_df(rows)
        chron = pd.DataFrame(columns=["train_no", "date", "issue_type"])
        tables, _ = s2a.build_stage2a_tables(df, chron)

        orig = tables["origin_eligibility_audit.parquet"].set_index("obs_id")
        term = tables["terminal_eligibility_audit.parquet"].set_index("obs_id")
        obs = tables["observation_eligibility.parquet"].set_index("obs_id")

        # Origins & terminals are NEVER in E
        self.assertFalse(bool(obs.loc[300, "eligible_destination"]))
        self.assertFalse(bool(obs.loc[302, "eligible_destination"]))

        # Journey A origin has cutoff -> 1 hypothetical downstream E pair (obs_id 301)
        self.assertTrue(bool(orig.loc[300, "has_explicit_cutoff"]))
        self.assertEqual(int(orig.loc[300, "hypothetical_downstream_e_pairs"]), 1)
        # Journey B origin has dep > t -> cutoff unavailable
        self.assertFalse(bool(orig.loc[400, "has_explicit_cutoff"]))
        self.assertTrue(pd.isna(orig.loc[400, "hypothetical_downstream_e_pairs"]))

        # Journey A terminal passes A04-A09 and gets 1 hypothetical pair from trigger 301 (08:00 > 06:36)
        self.assertTrue(bool(term.loc[302, "passes_terminal_A04_A09"]))
        self.assertEqual(int(term.loc[302, "hypothetical_primary_trigger_pairs_A04_A09"]), 1)
        # Journey B terminal passes A04-A09 but target a (08:00) <= trigger t (09:00) -> 0 pairs!
        self.assertTrue(bool(term.loc[402, "passes_terminal_A04_A09"]))
        self.assertEqual(int(term.loc[402, "hypothetical_primary_trigger_pairs_A04_A09"]), 0)


class TestStage2AReloadedOutputs(unittest.TestCase):
    def test_reloaded_stage2a_parquets_and_boy_evidence(self) -> None:
        elig_dir = s2a.STAGE2_ELIG_DIR
        for fn in s2a.PARQUET_FILENAMES:
            self.assertTrue((elig_dir / fn).exists(), f"Missing output parquet: {fn}")

        obs = pd.read_parquet(elig_dir / "observation_eligibility.parquet")
        trig = pd.read_parquet(elig_dir / "eligible_primary_triggers.parquet")
        dest = pd.read_parquet(elig_dir / "eligible_primary_destinations.parquet")
        stale = pd.read_parquet(elig_dir / "stale_triggers.parquet")
        excl = pd.read_parquet(elig_dir / "excluded_observations.parquet")
        orig = pd.read_parquet(elig_dir / "origin_eligibility_audit.parquet")
        term = pd.read_parquet(elig_dir / "terminal_eligibility_audit.parquet")

        # Exact specification counts
        self.assertEqual(len(obs), 158306)
        self.assertEqual(len(dest), 64399)
        self.assertEqual(len(trig), 64264)
        self.assertEqual(len(stale), 135)
        self.assertEqual(len(excl), 93907)
        self.assertEqual(len(excl) + len(dest), len(obs))
        self.assertEqual(len(orig), 6894)
        self.assertEqual(len(term), 6894)

        # Subset & partition assertions
        self.assertTrue(set(trig["obs_id"]).issubset(set(dest["obs_id"])))
        self.assertTrue(set(stale["obs_id"]).issubset(set(dest["obs_id"])))
        self.assertTrue(set(trig["obs_id"]).isdisjoint(set(stale["obs_id"])))
        self.assertTrue(set(stale["obs_id"]).isdisjoint(set(excl["obs_id"])))
        self.assertTrue(set(orig["obs_id"]).isdisjoint(set(dest["obs_id"])))
        self.assertTrue(set(term["obs_id"]).isdisjoint(set(dest["obs_id"])))

        # Train 12371 on 2026-01-12 BOY must be stale with witness MBDP
        boy = stale.loc[
            (stale["train_no"] == "12371")
            & (stale["date"] == "2026-01-12")
            & (stale["station_code"] == "BOY")
        ]
        self.assertEqual(len(boy), 1)
        self.assertEqual(str(boy.iloc[0]["stale_witness_station_code"]), "MBDP")
        self.assertTrue(bool(boy.iloc[0]["eligible_destination"]))
        self.assertFalse(bool(boy.iloc[0]["eligible_trigger"]))
        self.assertLessEqual(boy.iloc[0]["stale_witness_reported_at_ist"], boy.iloc[0]["reported_at_ist"])

        # Origin & terminal exact counts
        orig_counts = orig["origin_departure_status"].value_counts().to_dict()
        self.assertEqual(orig_counts["verified_actual_departure"], 3418)
        self.assertEqual(orig_counts["reported_origin_arrival_only_dep_missing"], 1936)
        self.assertEqual(orig_counts["scheduled_departure_only"], 1517)
        self.assertEqual(orig_counts["unreported_apparent_departure_unverified"], 23)
        # Never copied arrival into departure on arrival-only origins
        self.assertTrue(
            orig.loc[orig["origin_departure_status"] == "reported_origin_arrival_only_dep_missing", "reliable_act_departure_ist"]
            .isna()
            .all()
        )
        self.assertEqual(int(term["has_reliable_arrival"].sum()), 424)
        self.assertEqual(int((~term["has_reliable_arrival"]).sum()), 6470)


if __name__ == "__main__":
    unittest.main()
