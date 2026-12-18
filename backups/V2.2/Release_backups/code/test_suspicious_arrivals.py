"""Focused tests for suspicious arrival quality flagging and audit separation."""
import json
from pathlib import Path
import tempfile
import pandas as pd

from audit_suspicious_arrivals import flag_suspicious_observation_df, run_audit
from lookup import root
from materialize import flag_suspicious_arrival


def test_context_flag_formula_and_boundaries():
    df = pd.DataFrame(
        {
            "current_delay_min": [-130.0, -30.1, -30.0, -30.1, -29.9, 15.0],
            "reporting_latency_min": [200.0, 30.1, 30.1, 30.0, 60.0, 90.0],
        }
    )
    flagged = flag_suspicious_arrival(df)
    assert flagged.tolist() == [True, True, False, False, False, False]
    # Original rows are preserved intact.
    assert len(df) == 6


def test_observation_timestamp_check_matches_formula():
    tz = "Asia/Kolkata"
    obs = pd.DataFrame(
        {
            "sch_arrival_ist": pd.to_datetime(
                ["2025-12-10 10:00:00", "2025-12-10 10:00:00", "2025-12-10 10:00:00", "2025-12-10 10:00:00"],
                utc=False,
            ).tz_localize(tz),
            "reliable_act_arrival_ist": pd.to_datetime(
                ["2025-12-10 07:30:00", "2025-12-10 09:30:00", "2025-12-10 09:29:00", "2025-12-10 09:29:00"],
                utc=False,
            ).tz_localize(tz),
            "reported_at_ist": pd.to_datetime(
                ["2025-12-10 11:00:00", "2025-12-10 10:30:00", "2025-12-10 09:59:00", "2025-12-10 10:00:00"],
                utc=False,
            ).tz_localize(tz),
        }
    )
    # Row 0: delay=-150, latency=210 -> True
    # Row 1: delay=-30,  latency=60  -> False (strict < -30)
    # Row 2: delay=-31,  latency=30  -> False (strict > 30)
    # Row 3: delay=-31,  latency=31  -> True
    assert flag_suspicious_observation_df(obs).tolist() == [True, False, False, True]


def test_audit_pipeline_counts_trigger_and_destination_without_deleting():
    tz = "Asia/Kolkata"
    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        (tmp_root / "stage2a").mkdir()
        (tmp_root / "stage2b").mkdir()
        out_dir = tmp_root / "review"

        stage2a = pd.DataFrame(
            {
                "observation_id": ["o1", "o2", "o3", "o4"],
                "event_key": [1001, 1002, 2001, 2002],
                "journey_key": [1, 1, 2, 2],
                "journey_id": ["12004|2025-12-01", "12004|2025-12-01", "12004|2025-12-02", "12004|2025-12-02"],
                "train_no": ["12004", "12004", "12004", "12004"],
                "date": ["2025-12-01", "2025-12-01", "2025-12-02", "2025-12-02"],
                "station_code": ["GZB", "CNB", "GZB", "CNB"],
                "station_key": ["GZB", "CNB", "GZB", "CNB"],
                "railway_zone": ["NR", "NCR", "NR", "NCR"],
                "in_scope": [True, True, True, True],
                "eligible_trigger": [True, False, True, False],
                "eligible_destination": [True, True, True, True],
                # o1: normal trigger; o2: suspicious destination (delay=-140, latency=160)
                # o3: suspicious trigger (delay=-45, latency=45); o4: normal destination
                "sch_arrival_ist": pd.to_datetime(
                    [
                        "2025-12-01 06:30:00",
                        "2025-12-01 11:20:00",
                        "2025-12-02 06:30:00",
                        "2025-12-02 11:20:00",
                    ]
                ).tz_localize(tz),
                "reliable_act_arrival_ist": pd.to_datetime(
                    [
                        "2025-12-01 06:35:00",
                        "2025-12-01 09:00:00",
                        "2025-12-02 05:45:00",
                        "2025-12-02 11:25:00",
                    ]
                ).tz_localize(tz),
                "reported_at_ist": pd.to_datetime(
                    [
                        "2025-12-01 06:40:00",
                        "2025-12-01 11:40:00",
                        "2025-12-02 06:30:00",
                        "2025-12-02 11:30:00",
                    ]
                ).tz_localize(tz),
            }
        )
        stage2b = pd.DataFrame(
            {
                "sample_id": [1001002, 2001002],
                "trigger_key": [1001, 2001],
                "destination_key": [1002, 2002],
                "journey_key": [1, 2],
                "split": ["train", "validation"],
            }
        )
        stage2a.to_parquet(tmp_root / "stage2a" / "sample.parquet", index=False)
        stage2b.to_parquet(tmp_root / "stage2b" / "sample.parquet", index=False)

        obs_summary, pair_summary, flagged_obs = run_audit(tmp_root, out_dir)

        obs_map = obs_summary.set_index("cohort")
        assert int(obs_map.loc["all_stage2a_observations", "total_observations"]) == 4
        assert int(obs_map.loc["all_stage2a_observations", "suspicious_observations"]) == 2
        assert int(obs_map.loc["all_stage2a_observations", "affected_journeys"]) == 2
        assert int(obs_map.loc["eligible_triggers", "suspicious_observations"]) == 1
        assert int(obs_map.loc["eligible_destinations", "suspicious_observations"]) == 2

        all_pairs = pair_summary.set_index("split").loc["ALL"]
        assert int(all_pairs["total_pairs"]) == 2
        assert int(all_pairs["trigger_suspicious_pairs"]) == 1
        assert int(all_pairs["destination_suspicious_pairs"]) == 1
        assert int(all_pairs["either_suspicious_pairs"]) == 2
        assert int(all_pairs["trigger_affected_journeys"]) == 1
        assert int(all_pairs["destination_affected_journeys"]) == 1
        assert int(all_pairs["either_affected_journeys"]) == 2
        assert set(flagged_obs["observation_id"]) == {"o2", "o3"}
        # Stage2a/2b inputs remain untouched.
        assert len(pd.read_parquet(tmp_root / "stage2a" / "sample.parquet")) == 4
        assert len(pd.read_parquet(tmp_root / "stage2b" / "sample.parquet")) == 2


def test_column_policy_keeps_destination_flags_out_of_context():
    policy = json.loads((root / "column_policy.json").read_text(encoding="utf-8"))
    ctx_cols = policy["tables"]["prediction_context.parquet"]
    prohibited = {c for vals in policy["denylist_prohibited_categories"].values() for c in vals}

    assert "suspicious_arrival" in ctx_cols
    assert "destination_suspicious_arrival" not in ctx_cols
    assert "either_suspicious_arrival" not in ctx_cols
    assert "destination_suspicious_arrival" in prohibited
    assert "either_suspicious_arrival" in prohibited
    assert not (set(ctx_cols) & prohibited)


if __name__ == "__main__":
    test_context_flag_formula_and_boundaries()
    test_observation_timestamp_check_matches_formula()
    test_audit_pipeline_counts_trigger_and_destination_without_deleting()
    test_column_policy_keeps_destination_flags_out_of_context()
    print("4 suspicious arrival checks passed")
