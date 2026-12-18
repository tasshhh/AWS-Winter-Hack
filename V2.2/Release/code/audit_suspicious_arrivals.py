"""Audit suspicious early arrivals paired with high reporting latency.

Checks observations (all stage2a rows, eligible triggers, and eligible destinations)
and stage2b prediction pairs for:
  delay_min < -30 AND reporting_latency_min > 30
where:
  delay_min = (reliable_act_arrival_ist - sch_arrival_ist) in minutes
  reporting_latency_min = (reported_at_ist - reliable_act_arrival_ist) in minutes

Preserves all original records (never deletes or modifies stage2a/stage2b/stage2c).
Destination-derived flags are written strictly to review/ audit outputs and excluded
from model input tables (context).
"""
from lookup import *
import duckdb

EARLY_DELAY_THRESHOLD_MIN = -30.0
REPORTING_LATENCY_THRESHOLD_MIN = 30.0


def flag_suspicious_observation_df(df):
    """Compute observation-level suspicious_arrival without mutating or dropping rows."""
    delay_min = (df["reliable_act_arrival_ist"] - df["sch_arrival_ist"]).dt.total_seconds() / 60.0
    reporting_latency_min = (df["reported_at_ist"] - df["reliable_act_arrival_ist"]).dt.total_seconds() / 60.0
    return (delay_min < EARLY_DELAY_THRESHOLD_MIN) & (reporting_latency_min > REPORTING_LATENCY_THRESHOLD_MIN)


def run_audit(release_root=root, output_dir=audit):
    """Run non-destructive suspicious-arrival audit over Stage 2A/2B tables."""
    release_root = Path(release_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)

    con = duckdb.connect()
    q = con.execute
    q("set threads=3; set memory_limit='4GB'; set TimeZone='Asia/Kolkata'")
    stage2a_glob = (release_root / "stage2a" / "*.parquet").as_posix()
    stage2b_glob = (release_root / "stage2b" / "*.parquet").as_posix()
    q(f"create view a as select * from read_parquet('{stage2a_glob}')")
    q(f"create view b as select * from read_parquet('{stage2b_glob}')")

    # Observation-level suspicious arrival check (all rows, eligible triggers, eligible destinations).
    obs_cte = f"""
    with obs as (
        select
            observation_id,
            event_key,
            journey_key,
            journey_id,
            train_no,
            date,
            station_code,
            station_key,
            railway_zone,
            in_scope,
            eligible_trigger,
            eligible_destination,
            sch_arrival_ist,
            reliable_act_arrival_ist,
            reported_at_ist,
            date_diff('microsecond', sch_arrival_ist, reliable_act_arrival_ist) / 60000000.0 as delay_min,
            date_diff('microsecond', reliable_act_arrival_ist, reported_at_ist) / 60000000.0 as reporting_latency_min
        from a
    ),
    flagged as (
        select
            *,
            coalesce(
                delay_min < {EARLY_DELAY_THRESHOLD_MIN}
                and reporting_latency_min > {REPORTING_LATENCY_THRESHOLD_MIN},
                false
            ) as suspicious_arrival
        from obs
    )
    """

    obs_summary = q(
        obs_cte
        + """
        select
            'all_stage2a_observations' as cohort,
            count(*) as total_observations,
            coalesce(sum(suspicious_arrival::int), 0)::bigint as suspicious_observations,
            count(distinct journey_id) as total_journeys,
            count(distinct case when suspicious_arrival then journey_id end) as affected_journeys,
            count(distinct case when suspicious_arrival then train_no end) as affected_trains
        from flagged
        union all
        select
            'eligible_triggers' as cohort,
            count(*) as total_observations,
            coalesce(sum(suspicious_arrival::int), 0)::bigint as suspicious_observations,
            count(distinct journey_id) as total_journeys,
            count(distinct case when suspicious_arrival then journey_id end) as affected_journeys,
            count(distinct case when suspicious_arrival then train_no end) as affected_trains
        from flagged
        where eligible_trigger
        union all
        select
            'eligible_destinations' as cohort,
            count(*) as total_observations,
            coalesce(sum(suspicious_arrival::int), 0)::bigint as suspicious_observations,
            count(distinct journey_id) as total_journeys,
            count(distinct case when suspicious_arrival then journey_id end) as affected_journeys,
            count(distinct case when suspicious_arrival then train_no end) as affected_trains
        from flagged
        where eligible_destination
        """
    ).df()

    pair_summary = q(
        obs_cte
        + """
        , pairs as (
            select
                b.sample_id,
                b.journey_key,
                b.split,
                b.trigger_key,
                b.destination_key,
                x.suspicious_arrival as trigger_suspicious_arrival,
                y.suspicious_arrival as destination_suspicious_arrival
            from b
            join flagged x on b.trigger_key = x.event_key
            join flagged y on b.destination_key = y.event_key
        )
        select
            coalesce(split, 'ALL') as split,
            count(*) as total_pairs,
            coalesce(sum(trigger_suspicious_arrival::int), 0)::bigint as trigger_suspicious_pairs,
            coalesce(sum(destination_suspicious_arrival::int), 0)::bigint as destination_suspicious_pairs,
            coalesce(sum((trigger_suspicious_arrival or destination_suspicious_arrival)::int), 0)::bigint as either_suspicious_pairs,
            coalesce(sum((trigger_suspicious_arrival and destination_suspicious_arrival)::int), 0)::bigint as both_suspicious_pairs,
            count(distinct case when trigger_suspicious_arrival then trigger_key end) as trigger_suspicious_observations,
            count(distinct case when destination_suspicious_arrival then destination_key end) as destination_suspicious_observations,
            count(distinct journey_key) as total_journeys,
            count(distinct case when trigger_suspicious_arrival then journey_key end) as trigger_affected_journeys,
            count(distinct case when destination_suspicious_arrival then journey_key end) as destination_affected_journeys,
            count(distinct case when trigger_suspicious_arrival or destination_suspicious_arrival then journey_key end) as either_affected_journeys
        from pairs
        group by grouping sets ((split), ())
        order by case when split is null then 1 else 0 end, split
        """
    ).df()

    flagged_obs = q(
        obs_cte
        + """
        select
            observation_id,
            event_key,
            journey_key,
            journey_id,
            train_no,
            date,
            station_code,
            station_key,
            railway_zone,
            in_scope,
            eligible_trigger,
            eligible_destination,
            sch_arrival_ist,
            reliable_act_arrival_ist,
            reported_at_ist,
            delay_min,
            reporting_latency_min,
            suspicious_arrival
        from flagged
        where suspicious_arrival
        order by delay_min asc, reporting_latency_min desc, observation_id asc
        """
    ).df()

    # Keep destination-derived audit flags strictly in review/ (audit_only).
    obs_summary.to_csv(output_dir / "suspicious_arrivals_observations.csv", index=False)
    pair_summary.to_csv(output_dir / "suspicious_arrivals_pairs.csv", index=False)
    save(flagged_obs, output_dir / "suspicious_arrival_observations.parquet")

    return obs_summary, pair_summary, flagged_obs


if __name__ == "__main__":
    obs_summary, pair_summary, flagged_obs = run_audit()
    print("=== Suspicious arrival observation audit (audit_only; no records deleted) ===")
    print(obs_summary.to_string(index=False))
    print("\n=== Suspicious arrival pair audit (trigger vs destination; audit_only) ===")
    print(pair_summary.to_string(index=False))
    print(f"\nSaved {len(flagged_obs)} flagged observations to {audit / 'suspicious_arrival_observations.parquet'}")
