"""Stage 2A (Fog_Mode_Stage_2A): Observation Eligibility, Stale Triggers & Special-Case Audits.

Reads Stage 1 outputs read-only:
  - data/v2/stage1/routes_reconstructed.parquet  (full R, 158,306 rows)
  - data/v2/stage1/chronology_issues.parquet     (hard chronology error set)

Writes 7 Parquet tables under data/v2/stage2/eligibility/:
  1. observation_eligibility.parquet
  2. eligible_primary_triggers.parquet
  3. eligible_primary_destinations.parquet
  4. stale_triggers.parquet
  5. excluded_observations.parquet
  6. origin_eligibility_audit.parquet
  7. terminal_eligibility_audit.parquet

Writes metadata under data/v2/metadata/stage2/:
  - stage2a_summary.json
  - SHA256SUMS.stage2a  (repository-relative forward-slash paths for all new Stage 2A files)

Strict guarantees:
  - Never modifies any V1 or Stage 1 file.
  - Never copies arrival into departure or fabricates timestamps.
  - Never adds origins or terminals to primary set E.
  - Never starts Stage 2B or creates primary trigger-target pair tables.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
STAGE1_DIR = REPO_ROOT / "data" / "v2" / "stage1"
STAGE1_ROUTES_PATH = STAGE1_DIR / "routes_reconstructed.parquet"
STAGE1_CHRONOLOGY_PATH = STAGE1_DIR / "chronology_issues.parquet"

STAGE2_ELIG_DIR = REPO_ROOT / "data" / "v2" / "stage2" / "eligibility"
STAGE2_META_DIR = REPO_ROOT / "data" / "v2" / "metadata" / "stage2"
STAGE2A_REPORT_PATH = REPO_ROOT / "docs" / "v2_stage2a_eligibility.md"
STAGE2A_SCRIPT_PATH = REPO_ROOT / "scripts" / "v2" / "stage2a_eligibility.py"
STAGE2A_TEST_PATH = REPO_ROOT / "scripts" / "v2" / "test_stage2a_eligibility.py"

PARQUET_FILENAMES = [
    "observation_eligibility.parquet",
    "eligible_primary_triggers.parquet",
    "eligible_primary_destinations.parquet",
    "stale_triggers.parquet",
    "excluded_observations.parquet",
    "origin_eligibility_audit.parquet",
    "terminal_eligibility_audit.parquet",
]

DUPLICATE_CONFLICT_TOKENS = frozenset(
    {
        "duplicate_shadow_schedule_conflict",
        "duplicate_shadow_seq_conflict",
    }
)

HARD_CHRONOLOGY_ISSUE_TYPES = frozenset(
    {
        "non_monotonic_scheduled_arrival",
        "non_monotonic_actual_arrival",
        "non_monotonic_distance_km",
        "report_before_act_arrival",
    }
)

NAMED_TERMINAL_STATIONS = ["NDLS", "DLI", "ANVT", "NZM", "LJN", "LKO", "ASR"]

RULE_CODES = ["A01", "A02", "A03", "A04", "A05", "A06", "A07", "A08", "A09"]

RULE_DESCRIPTIONS = {
    "A01": "i (reconstructed_seq) is present",
    "A02": "i > 1 (non-origin stop)",
    "A03": "i < last_seq (non-terminal stop)",
    "A04": "NR or NCR or Delhi-NCR",
    "A05": "halt_class == 'confirmed_scheduled_halt' and reported == 1",
    "A06": "a (reliable_act_arrival_ist), s (sch_arrival_ist), and t (reported_at_ist) are present and t >= a",
    "A07": "has_reference_zone_disagreement is False",
    "A08": "neither duplicate_shadow_schedule_conflict nor duplicate_shadow_seq_conflict whole token in dq_flags",
    "A09": "journey_id is outside the hard chronology error set",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def has_duplicate_conflict_token(dq_flags_value: Any) -> bool:
    """Return True iff dq_flags contains an exact semicolon-delimited duplicate conflict token."""
    if pd.isna(dq_flags_value):
        return False
    text = str(dq_flags_value).strip()
    if not text:
        return False
    tokens = {tok.strip() for tok in text.split(";") if tok.strip()}
    return bool(DUPLICATE_CONFLICT_TOKENS.intersection(tokens))


def extract_hard_journeys(chronology_df: pd.DataFrame) -> set[str]:
    """Return set of journey_id strings ('{train_no}_{date}') having hard chronology errors."""
    if chronology_df.empty:
        return set()
    hard_mask = chronology_df["issue_type"].isin(HARD_CHRONOLOGY_ISSUE_TYPES)
    sub = chronology_df.loc[hard_mask]
    return set(sub["train_no"].astype(str) + "_" + sub["date"].astype(str))


def compute_eligibility_flags(
    routes_df: pd.DataFrame,
    hard_journeys: set[str],
) -> tuple[pd.DataFrame, list[dict[str, Any]], int]:
    """Compute independent A01-A09 flags, sequential waterfall, first_failure, and E.

    Returns:
      - enriched DataFrame (one row per input observation, index preserved as obs_id)
      - waterfall breakdown list (sequential + independent counts per rule)
      - global duplicate conflict count across full R
    """
    df = routes_df.copy()
    if "obs_id" not in df.columns:
        df["obs_id"] = np.arange(len(df), dtype=np.int64)
    df["journey_id"] = df["train_no"].astype(str) + "_" + df["date"].astype(str)

    # Compute last_seq per journey from valid reconstructed_seq values
    last_seq_by_journey = df.groupby("journey_id", sort=False)["reconstructed_seq"].max()
    df["last_seq"] = df["journey_id"].map(last_seq_by_journey).astype("Int64")
    df["is_terminal"] = (
        df["reconstructed_seq"].notna()
        & df["last_seq"].notna()
        & (df["reconstructed_seq"] == df["last_seq"])
    )

    seq_i = df["reconstructed_seq"]
    a = df["reliable_act_arrival_ist"]
    s = df["sch_arrival_ist"]
    t = df["reported_at_ist"]

    has_dup_conflict = df["dq_flags"].map(has_duplicate_conflict_token).astype(bool)
    global_dup_conflict_count = int(has_dup_conflict.sum())

    pass_map: dict[str, pd.Series] = {
        "A01": seq_i.notna().astype(bool),
        "A02": (seq_i.notna() & (seq_i > 1)).fillna(False).astype(bool),
        "A03": (seq_i.notna() & df["last_seq"].notna() & (seq_i < df["last_seq"])).fillna(False).astype(bool),
        "A04": df["in_scope"].fillna(False).astype(bool),
        "A05": ((df["halt_class"] == "confirmed_scheduled_halt") & (df["reported"] == 1)).fillna(False).astype(bool),
        "A06": (a.notna() & s.notna() & t.notna() & (t >= a)).fillna(False).astype(bool),
        "A07": (df["has_reference_zone_disagreement"] == False).fillna(False).astype(bool),
        "A08": (~has_dup_conflict).astype(bool),
        "A09": (~df["journey_id"].isin(hard_journeys)).astype(bool),
    }

    for code in RULE_CODES:
        df[f"pass_{code}"] = pass_map[code]

    # Sequential waterfall and first_failure (in strict A01 -> A09 precedence)
    surviving = pd.Series(True, index=df.index, dtype=bool)
    first_failure = pd.Series(pd.NA, index=df.index, dtype="string")
    waterfall: list[dict[str, Any]] = []

    for code in RULE_CODES:
        mask = pass_map[code]
        before_n = int(surviving.sum())
        newly_failed = surviving & (~mask)
        first_failure.loc[newly_failed] = code
        surviving = surviving & mask
        after_n = int(surviving.sum())
        waterfall.append(
            {
                "code": code,
                "rule": RULE_DESCRIPTIONS[code],
                "before": before_n,
                "removed_at_step": before_n - after_n,
                "remaining": after_n,
                "independent_pass": int(mask.sum()),
                "independent_fail": int((~mask).sum()),
            }
        )

    df["first_failure"] = first_failure
    df["eligible_destination"] = surviving.astype(bool)
    return df, waterfall, global_dup_conflict_count


def detect_stale_observations(
    full_r: pd.DataFrame,
    candidate_mask: pd.Series,
    cutoff_col: str = "reported_at_ist",
) -> pd.DataFrame:
    """Detect stale triggers among candidate rows using qualifying witnesses z in FULL R.

    A witness z in full_r qualifies for candidate x iff:
      - same journey_id
      - z.reconstructed_seq is present and z.reconstructed_seq > x.reconstructed_seq
      - z.reported == 1 (never infer staleness from an unreported row)
      - z.reliable_act_arrival_ist is present and z.reported_at_ist is present
      - z.reliable_act_arrival_ist <= z.reported_at_ist <= x[cutoff_col]

    Returns a DataFrame indexed by candidate obs_id (only stale candidates) with:
      - stale_witness_count
      - stale_witness_obs_id (witness with highest z.reconstructed_seq; deterministic tiebreak by highest obs_id)
      - stale_witness_station_code
      - stale_witness_station_name
      - stale_witness_railway_zone
      - stale_witness_reconstructed_seq
      - stale_witness_act_arrival_ist
      - stale_witness_reported_at_ist
    """
    empty_cols = [
        "obs_id",
        "stale_witness_count",
        "stale_witness_obs_id",
        "stale_witness_station_code",
        "stale_witness_station_name",
        "stale_witness_railway_zone",
        "stale_witness_reconstructed_seq",
        "stale_witness_act_arrival_ist",
        "stale_witness_reported_at_ist",
    ]

    candidates = full_r.loc[
        candidate_mask & full_r["reconstructed_seq"].notna() & full_r[cutoff_col].notna(),
        ["obs_id", "journey_id", "reconstructed_seq", cutoff_col],
    ].copy()
    if candidates.empty:
        return pd.DataFrame(columns=empty_cols)

    # Qualifying z rows from FULL R (including non-NR, terminal, and otherwise ineligible stops,
    # strictly excluding unreported stops and missing/inconsistent timestamps)
    z_qual_mask = (
        full_r["reconstructed_seq"].notna()
        & (full_r["reported"] == 1)
        & full_r["reliable_act_arrival_ist"].notna()
        & full_r["reported_at_ist"].notna()
        & (full_r["reliable_act_arrival_ist"] <= full_r["reported_at_ist"])
    )
    witnesses = full_r.loc[
        z_qual_mask,
        [
            "obs_id",
            "journey_id",
            "reconstructed_seq",
            "station_code",
            "station_name",
            "railway_zone",
            "reliable_act_arrival_ist",
            "reported_at_ist",
        ],
    ].copy()
    if witnesses.empty:
        return pd.DataFrame(columns=empty_cols)

    joined = candidates.merge(witnesses, on="journey_id", suffixes=("_x", "_z"))
    x_cutoff_col = f"{cutoff_col}_x" if f"{cutoff_col}_x" in joined.columns else cutoff_col
    z_rep_col = "reported_at_ist_z" if "reported_at_ist_z" in joined.columns else "reported_at_ist"

    matched = joined.loc[
        (joined["reconstructed_seq_z"] > joined["reconstructed_seq_x"])
        & (joined[z_rep_col] <= joined[x_cutoff_col])
    ].copy()
    if matched.empty:
        return pd.DataFrame(columns=empty_cols)

    counts = matched.groupby("obs_id_x", sort=False).size().rename("stale_witness_count")
    # Select witness with highest z.reconstructed_seq (deterministic secondary tiebreak on z.obs_id)
    best = (
        matched.sort_values(
            ["obs_id_x", "reconstructed_seq_z", "obs_id_z"],
            ascending=[True, False, False],
        )
        .drop_duplicates(subset=["obs_id_x"], keep="first")
        .copy()
    )
    best = best.merge(counts.reset_index(), on="obs_id_x", how="left")

    out = pd.DataFrame(
        {
            "obs_id": best["obs_id_x"].astype("int64").reset_index(drop=True),
            "stale_witness_count": best["stale_witness_count"].astype("int64").reset_index(drop=True),
            "stale_witness_obs_id": best["obs_id_z"].astype("int64").reset_index(drop=True),
            "stale_witness_station_code": best["station_code"].astype("string").reset_index(drop=True),
            "stale_witness_station_name": best["station_name"].astype("string").reset_index(drop=True),
            "stale_witness_railway_zone": best["railway_zone"].astype("string").reset_index(drop=True),
            "stale_witness_reconstructed_seq": best["reconstructed_seq_z"].astype("Int64").reset_index(drop=True),
            "stale_witness_act_arrival_ist": best["reliable_act_arrival_ist"].reset_index(drop=True),
            "stale_witness_reported_at_ist": best[z_rep_col].reset_index(drop=True),
        }
    )
    return out


def build_origin_audit(
    obs_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Audit all i == 1 origins separately without adding any to primary set E."""
    origins = obs_df.loc[obs_df["reconstructed_seq"] == 1].copy().reset_index(drop=True)

    status = origins["origin_departure_status"].astype("string")
    dep = origins["reliable_act_departure_ist"]
    arr = origins["reliable_act_arrival_ist"]
    rep_t = origins["reported_at_ist"]

    # Verified departure vs t split (never equate dep <= t with proof of publication; never copy arrival into departure)
    ver_split = pd.Series(pd.NA, index=origins.index, dtype="string")
    is_ver = status == "verified_actual_departure"
    ver_split.loc[is_ver & rep_t.isna()] = "t_missing"
    ver_split.loc[is_ver & rep_t.notna() & dep.notna() & (dep <= rep_t)] = "departure_le_t"
    ver_split.loc[is_ver & rep_t.notna() & dep.notna() & (dep > rep_t)] = "departure_gt_t"
    origins["verified_departure_vs_t"] = ver_split

    # Explicit cutoff availability:
    # Use t ONLY for arrival-only rows with a <= t and for verified departures with observed departure <= t.
    cutoff_ver = is_ver & rep_t.notna() & dep.notna() & (dep <= rep_t)
    cutoff_arr_only = (
        (status == "reported_origin_arrival_only_dep_missing")
        & arr.notna()
        & rep_t.notna()
        & (arr <= rep_t)
    )
    has_explicit_cutoff = (cutoff_ver | cutoff_arr_only).astype(bool)
    origins["has_explicit_cutoff"] = has_explicit_cutoff
    origins["cutoff_timestamp_ist"] = rep_t.where(has_explicit_cutoff, pd.NaT)

    # Explicit cutoff group / unavailability reason
    cutoff_group = pd.Series(pd.NA, index=origins.index, dtype="string")
    unavail_reason = pd.Series(pd.NA, index=origins.index, dtype="string")
    limitation_note = pd.Series("", index=origins.index, dtype="string")

    cutoff_group.loc[cutoff_ver] = "verified_actual_departure_dep_le_t"
    limitation_note.loc[cutoff_ver] = (
        "Hypothetical only: observed departure <= reported_at_ist, which does not prove departure was published at reported_at_ist; excluded from primary E (A02)."
    )

    cutoff_group.loc[cutoff_arr_only] = "reported_origin_arrival_only_a_le_t"
    limitation_note.loc[cutoff_arr_only] = (
        "Hypothetical only: arrival/detection timestamp observed with a <= t but actual departure is missing (never copied from arrival); excluded from primary E (A02)."
    )

    m_ver_gt = is_ver & rep_t.notna() & dep.notna() & (dep > rep_t)
    cutoff_group.loc[m_ver_gt] = "verified_actual_departure_dep_gt_t"
    unavail_reason.loc[m_ver_gt] = "unavailable: verified actual departure occurred after reported_at_ist (future-departure leakage)"
    limitation_note.loc[m_ver_gt] = (
        "No valid departure-time cutoff at reported_at_ist because act_departure > reported_at_ist; excluded from primary E."
    )

    m_ver_tmiss = is_ver & rep_t.isna()
    cutoff_group.loc[m_ver_tmiss] = "verified_actual_departure_t_missing"
    unavail_reason.loc[m_ver_tmiss] = "unavailable: reported_at_ist is missing"
    limitation_note.loc[m_ver_tmiss] = "No reporting cutoff timestamp available; excluded from primary E."

    m_arr_only_bad = (status == "reported_origin_arrival_only_dep_missing") & (~cutoff_arr_only)
    cutoff_group.loc[m_arr_only_bad] = "reported_origin_arrival_only_no_valid_cutoff"
    unavail_reason.loc[m_arr_only_bad] = "unavailable: arrival-only origin fails a <= t or missing timestamp"
    limitation_note.loc[m_arr_only_bad] = "Arrival-only origin lacks valid a <= t cutoff; excluded from primary E."

    m_sched = status == "scheduled_departure_only"
    cutoff_group.loc[m_sched] = "scheduled_departure_only"
    unavail_reason.loc[m_sched] = "unavailable: unreported origin (scheduled departure only; no observed departure or reported_at_ist)"
    limitation_note.loc[m_sched] = "Unreported origin with no live cutoff timestamp; excluded from primary E."

    m_unver = status == "unreported_apparent_departure_unverified"
    cutoff_group.loc[m_unver] = "unreported_apparent_departure_unverified"
    unavail_reason.loc[m_unver] = "unavailable: unreported origin with unverified apparent departure and missing reported_at_ist"
    limitation_note.loc[m_unver] = "Unreported origin; apparent departure withheld as unverified; excluded from primary E."

    origins["origin_audit_group"] = cutoff_group
    origins["cutoff_unavailable_reason"] = unavail_reason
    origins["limitation_note"] = limitation_note

    # Run the SAME stale check against full R for origins that have an explicit cutoff
    orig_cutoff_obs_ids = set(origins.loc[has_explicit_cutoff, "obs_id"].tolist())
    stale_mask_in_r = obs_df["obs_id"].isin(orig_cutoff_obs_ids)
    orig_stale_df = detect_stale_observations(obs_df, stale_mask_in_r, cutoff_col="reported_at_ist")

    # Drop primary-table stale columns before merging origin-specific stale check
    origins = origins.drop(columns=["stale_witness_obs_id", "stale_witness_count"], errors="ignore")
    origins = origins.merge(
        orig_stale_df[["obs_id", "stale_witness_count", "stale_witness_obs_id"]],
        on="obs_id",
        how="left",
    )
    origins["is_stale_origin"] = origins["stale_witness_obs_id"].notna().astype(bool)
    origins["stale_witness_count"] = origins["stale_witness_count"].fillna(0).astype("int64")
    origins["stale_witness_obs_id"] = origins["stale_witness_obs_id"].astype("Int64")

    # Hypothetical downstream E pair counts for non-stale origins with an explicit cutoff:
    # same journey, later sequence (dest.i > origin.i), destination a > origin t.
    valid_orig = origins.loc[origins["has_explicit_cutoff"] & (~origins["is_stale_origin"])]
    dest_e = obs_df.loc[
        obs_df["eligible_destination"],
        ["obs_id", "journey_id", "reconstructed_seq", "reliable_act_arrival_ist"],
    ]

    if not valid_orig.empty and not dest_e.empty:
        pairs = valid_orig[["obs_id", "journey_id", "reconstructed_seq", "cutoff_timestamp_ist"]].merge(
            dest_e,
            on="journey_id",
            suffixes=("_orig", "_dest"),
        )
        pairs = pairs.loc[
            (pairs["reconstructed_seq_dest"] > pairs["reconstructed_seq_orig"])
            & (pairs["reliable_act_arrival_ist"] > pairs["cutoff_timestamp_ist"])
        ]
        pair_counts = pairs.groupby("obs_id_orig", sort=False).size().rename("hypothetical_downstream_e_pairs")
        origins = origins.merge(pair_counts.reset_index().rename(columns={"obs_id_orig": "obs_id"}), on="obs_id", how="left")
    else:
        origins["hypothetical_downstream_e_pairs"] = np.nan

    # Unavailable groups stay NA for hypothetical count; valid non-stale cutoff rows with 0 matches get 0; stale cutoff rows get 0
    origins["hypothetical_downstream_e_pairs"] = origins["hypothetical_downstream_e_pairs"].astype("Int64")
    origins.loc[origins["has_explicit_cutoff"] & origins["hypothetical_downstream_e_pairs"].isna(), "hypothetical_downstream_e_pairs"] = 0

    # Also indicate whether the origin passes A04-A09 (omitting A02) for descriptive context
    origins["passes_A04_to_A09"] = (
        origins["pass_A04"]
        & origins["pass_A05"]
        & origins["pass_A06"]
        & origins["pass_A07"]
        & origins["pass_A08"]
        & origins["pass_A09"]
    ).astype(bool)

    audit_cols = [
        "obs_id",
        "journey_id",
        "train_no",
        "date",
        "raw_csv_row_index",
        "station_code",
        "station_name",
        "railway_zone",
        "is_nr_zone",
        "original_seq",
        "reconstructed_seq",
        "last_seq",
        "halt_class",
        "reported",
        "origin_departure_status",
        "verified_departure_vs_t",
        "origin_audit_group",
        "sch_departure_ist",
        "reliable_act_arrival_ist",
        "reliable_act_departure_ist",
        "reported_at_ist",
        "has_explicit_cutoff",
        "cutoff_timestamp_ist",
        "cutoff_unavailable_reason",
        "is_stale_origin",
        "stale_witness_obs_id",
        "stale_witness_count",
        "passes_A04_to_A09",
        "hypothetical_downstream_e_pairs",
        "dq_flags",
        "limitation_note",
    ]
    origins_out = origins[audit_cols].copy()

    # Build summary stats per group
    group_summary: list[dict[str, Any]] = []
    for grp_name, g in origins_out.groupby("origin_audit_group", sort=True):
        has_co = bool(g["has_explicit_cutoff"].any())
        group_summary.append(
            {
                "origin_audit_group": str(grp_name),
                "rows": int(len(g)),
                "nr_zone_rows": int(g["is_nr_zone"].sum()),
                "passes_A04_to_A09_rows": int(g["passes_A04_to_A09"].sum()),
                "has_explicit_cutoff": has_co,
                "stale_rows": int(g["is_stale_origin"].sum()),
                "non_stale_cutoff_rows": int((g["has_explicit_cutoff"] & (~g["is_stale_origin"])).sum()),
                "hypothetical_downstream_e_pairs_all_zones": (
                    int(g["hypothetical_downstream_e_pairs"].sum()) if has_co else None
                ),
                "hypothetical_downstream_e_pairs_nr_origins_only": (
                    int(g.loc[g["is_nr_zone"], "hypothetical_downstream_e_pairs"].sum()) if has_co else None
                ),
                "hypothetical_downstream_e_pairs_nr_A04_A09_origins": (
                    int(g.loc[g["passes_A04_to_A09"], "hypothetical_downstream_e_pairs"].sum()) if has_co else None
                ),
                "unavailable_reason": (
                    None if has_co else str(g["cutoff_unavailable_reason"].dropna().iloc[0])
                ),
            }
        )

    summary = {
        "total_origins": int(len(origins_out)),
        "by_origin_departure_status": {
            ("MISSING" if pd.isna(k) else str(k)): int(v)
            for k, v in origins_out["origin_departure_status"].value_counts(dropna=False).items()
        },
        "verified_departure_split": {
            "total": int((origins_out["origin_departure_status"] == "verified_actual_departure").sum()),
            "departure_le_t": int((origins_out["verified_departure_vs_t"] == "departure_le_t").sum()),
            "departure_gt_t": int((origins_out["verified_departure_vs_t"] == "departure_gt_t").sum()),
            "t_missing": int((origins_out["verified_departure_vs_t"] == "t_missing").sum()),
        },
        "explicit_cutoff_rows_total": int(origins_out["has_explicit_cutoff"].sum()),
        "stale_among_cutoff_origins": int(origins_out["is_stale_origin"].sum()),
        "hypothetical_downstream_e_pairs_total_all_zones": int(
            origins_out["hypothetical_downstream_e_pairs"].dropna().sum()
        ),
        "hypothetical_downstream_e_pairs_total_nr_origins": int(
            origins_out.loc[origins_out["is_nr_zone"], "hypothetical_downstream_e_pairs"].dropna().sum()
        ),
        "by_audit_group": group_summary,
    }
    return origins_out, summary


def build_terminal_audit(
    obs_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Audit all i == last_seq terminals separately without adding them to E."""
    terminals = obs_df.loc[obs_df["is_terminal"]].copy().reset_index(drop=True)

    has_rel_arr = terminals["reliable_act_arrival_ist"].notna()
    is_unrep = terminals["reported"] == 0
    is_unrep_echo = (
        is_unrep
        & terminals["act_arrival_ist"].notna()
        & terminals["sch_arrival_ist"].notna()
        & (terminals["act_arrival_ist"] == terminals["sch_arrival_ist"])
    )
    is_unrep_apparent_diff = (
        is_unrep
        & terminals["act_arrival_ist"].notna()
        & (~is_unrep_echo)
    )
    is_unrep_blank = is_unrep & terminals["act_arrival_ist"].isna()
    is_rep_invalid = (terminals["reported"] == 1) & (~has_rel_arr)

    arr_status = pd.Series(pd.NA, index=terminals.index, dtype="string")
    arr_status.loc[has_rel_arr] = "reliable_arrival"
    arr_status.loc[is_unrep_echo] = "missing_unreported_schedule_echo"
    arr_status.loc[is_unrep_apparent_diff] = "missing_unreported_apparent_actual_differs"
    arr_status.loc[is_unrep_blank] = "missing_unreported_blank_actual"
    arr_status.loc[is_rep_invalid] = "missing_reported_invalid_timestamp"

    terminals["terminal_arrival_status"] = arr_status
    terminals["has_reliable_arrival"] = has_rel_arr.astype(bool)
    terminals["is_schedule_echo"] = is_unrep_echo.astype(bool)

    # Apply A04-A09 to terminals, omitting A03
    term_rules = ["A04", "A05", "A06", "A07", "A08", "A09"]
    t_cur = pd.Series(True, index=terminals.index, dtype=bool)
    term_first_fail = pd.Series(pd.NA, index=terminals.index, dtype="string")
    term_waterfall: list[dict[str, Any]] = []
    for code in term_rules:
        mask = terminals[f"pass_{code}"].astype(bool)
        before_n = int(t_cur.sum())
        newly_failed = t_cur & (~mask)
        term_first_fail.loc[newly_failed] = code
        t_cur = t_cur & mask
        after_n = int(t_cur.sum())
        term_waterfall.append(
            {
                "code": code,
                "before": before_n,
                "removed_at_step": before_n - after_n,
                "remaining": after_n,
                "independent_pass": int(mask.sum()),
                "independent_fail": int((~mask).sum()),
            }
        )

    terminals["terminal_first_failure_A04_A09"] = term_first_fail
    terminals["passes_terminal_A04_A09"] = t_cur.astype(bool)

    # Hypothetical primary-trigger -> terminal pairs using Stage 2B time rule (target a > trigger t),
    # same journey and later sequence (terminal.i > trigger.i).
    primary_triggers = obs_df.loc[
        obs_df["eligible_trigger"],
        ["obs_id", "journey_id", "reconstructed_seq", "reported_at_ist"],
    ]

    rel_terms = terminals.loc[
        terminals["has_reliable_arrival"],
        ["obs_id", "journey_id", "reconstructed_seq", "reliable_act_arrival_ist", "passes_terminal_A04_A09"],
    ]

    if not primary_triggers.empty and not rel_terms.empty:
        tp = primary_triggers.merge(rel_terms, on="journey_id", suffixes=("_tr", "_tm"))
        tp = tp.loc[
            (tp["reconstructed_seq_tm"] > tp["reconstructed_seq_tr"])
            & (tp["reliable_act_arrival_ist"] > tp["reported_at_ist"])
        ]
        all_rel_counts = tp.groupby("obs_id_tm", sort=False).size().rename("hypothetical_primary_trigger_pairs_any_reliable")
        elig_counts = (
            tp.loc[tp["passes_terminal_A04_A09"]]
            .groupby("obs_id_tm", sort=False)
            .size()
            .rename("hypothetical_primary_trigger_pairs_A04_A09")
        )
        terminals = terminals.merge(
            all_rel_counts.reset_index().rename(columns={"obs_id_tm": "obs_id"}),
            on="obs_id",
            how="left",
        )
        terminals = terminals.merge(
            elig_counts.reset_index().rename(columns={"obs_id_tm": "obs_id"}),
            on="obs_id",
            how="left",
        )
    else:
        terminals["hypothetical_primary_trigger_pairs_any_reliable"] = np.nan
        terminals["hypothetical_primary_trigger_pairs_A04_A09"] = np.nan

    terminals["hypothetical_primary_trigger_pairs_any_reliable"] = (
        terminals["hypothetical_primary_trigger_pairs_any_reliable"].fillna(0).astype("int64")
    )
    terminals["hypothetical_primary_trigger_pairs_A04_A09"] = (
        terminals["hypothetical_primary_trigger_pairs_A04_A09"].fillna(0).astype("int64")
    )

    limitation = pd.Series("", index=terminals.index, dtype="string")
    limitation.loc[terminals["passes_terminal_A04_A09"]] = (
        "Hypothetical terminal destination passing A04-A09 (omitting A03); excluded from primary E because 93.85% of terminals lack reliable arrivals (severe station/train selection bias)."
    )
    limitation.loc[terminals["has_reliable_arrival"] & (~terminals["passes_terminal_A04_A09"])] = (
        "Reliable terminal arrival failing A04-A09 (non-NR zone or duplicate conflict); excluded from primary E."
    )
    limitation.loc[terminals["is_schedule_echo"]] = (
        "Unreported terminal schedule echo (raw act_arrival == sch_arrival, reported == 0); reliable_act_arrival_ist is NaT; excluded from primary E."
    )
    limitation.loc[~terminals["has_reliable_arrival"] & (~terminals["is_schedule_echo"])] = (
        "Unreported terminal missing actual arrival; reliable_act_arrival_ist is NaT; excluded from primary E."
    )
    terminals["limitation_note"] = limitation

    audit_cols = [
        "obs_id",
        "journey_id",
        "train_no",
        "date",
        "raw_csv_row_index",
        "station_code",
        "station_name",
        "railway_zone",
        "is_nr_zone",
        "original_seq",
        "reconstructed_seq",
        "last_seq",
        "halt_class",
        "reported",
        "sch_arrival_ist",
        "act_arrival_ist",
        "reliable_act_arrival_ist",
        "reported_at_ist",
        "terminal_arrival_status",
        "has_reliable_arrival",
        "is_schedule_echo",
        "pass_A04",
        "pass_A05",
        "pass_A06",
        "pass_A07",
        "pass_A08",
        "pass_A09",
        "terminal_first_failure_A04_A09",
        "passes_terminal_A04_A09",
        "hypothetical_primary_trigger_pairs_any_reliable",
        "hypothetical_primary_trigger_pairs_A04_A09",
        "dq_flags",
        "limitation_note",
    ]
    terminals_out = terminals[audit_cols].copy()

    # Named stations report
    named_report: list[dict[str, Any]] = []
    for st in NAMED_TERMINAL_STATIONS:
        sub = terminals_out.loc[terminals_out["station_code"] == st]
        named_report.append(
            {
                "station_code": st,
                "railway_zone": str(sub["railway_zone"].iloc[0]) if len(sub) else None,
                "total_terminal_rows": int(len(sub)),
                "reliable_arrivals": int(sub["has_reliable_arrival"].sum()),
                "missing_reliable_arrivals": int((~sub["has_reliable_arrival"]).sum()),
                "schedule_echoes": int(sub["is_schedule_echo"].sum()),
                "passes_terminal_A04_A09": int(sub["passes_terminal_A04_A09"].sum()),
                "hypothetical_pairs_A04_A09": int(sub["hypothetical_primary_trigger_pairs_A04_A09"].sum()),
                "hypothetical_pairs_any_reliable": int(sub["hypothetical_primary_trigger_pairs_any_reliable"].sum()),
            }
        )

    # All (train_no, station_code) combinations with >= 1 reliable terminal arrival
    rel_by_train_station = (
        terminals_out.loc[terminals_out["has_reliable_arrival"]]
        .groupby(["train_no", "station_code", "station_name", "railway_zone"], dropna=False)
        .agg(
            reliable_arrivals=("obs_id", "size"),
            passes_terminal_A04_A09=("passes_terminal_A04_A09", "sum"),
            hypothetical_pairs_any_reliable=("hypothetical_primary_trigger_pairs_any_reliable", "sum"),
            hypothetical_pairs_A04_A09=("hypothetical_primary_trigger_pairs_A04_A09", "sum"),
        )
        .reset_index()
        .sort_values(["train_no", "station_code"])
    )
    rel_train_station_list = [
        {
            "train_no": str(r["train_no"]),
            "station_code": str(r["station_code"]),
            "station_name": None if pd.isna(r["station_name"]) else str(r["station_name"]),
            "railway_zone": str(r["railway_zone"]),
            "reliable_arrivals": int(r["reliable_arrivals"]),
            "passes_terminal_A04_A09": int(r["passes_terminal_A04_A09"]),
            "hypothetical_pairs_any_reliable": int(r["hypothetical_pairs_any_reliable"]),
            "hypothetical_pairs_A04_A09": int(r["hypothetical_pairs_A04_A09"]),
        }
        for _, r in rel_by_train_station.iterrows()
    ]

    # Top terminal stations overall (including all named stations)
    by_station = (
        terminals_out.groupby(["station_code", "station_name", "railway_zone"], dropna=False)
        .agg(
            total_terminal_rows=("obs_id", "size"),
            reliable_arrivals=("has_reliable_arrival", "sum"),
            schedule_echoes=("is_schedule_echo", "sum"),
            passes_terminal_A04_A09=("passes_terminal_A04_A09", "sum"),
            hypothetical_pairs_A04_A09=("hypothetical_primary_trigger_pairs_A04_A09", "sum"),
        )
        .reset_index()
        .sort_values(["total_terminal_rows", "station_code"], ascending=[False, True])
    )
    top_stations_list = [
        {
            "station_code": str(r["station_code"]),
            "station_name": None if pd.isna(r["station_name"]) else str(r["station_name"]),
            "railway_zone": str(r["railway_zone"]),
            "total_terminal_rows": int(r["total_terminal_rows"]),
            "reliable_arrivals": int(r["reliable_arrivals"]),
            "schedule_echoes": int(r["schedule_echoes"]),
            "passes_terminal_A04_A09": int(r["passes_terminal_A04_A09"]),
            "hypothetical_pairs_A04_A09": int(r["hypothetical_pairs_A04_A09"]),
        }
        for _, r in by_station.head(20).iterrows()
    ]

    summary = {
        "total_terminals": int(len(terminals_out)),
        "reliable_arrivals": int(terminals_out["has_reliable_arrival"].sum()),
        "missing_reliable_arrivals": int((~terminals_out["has_reliable_arrival"]).sum()),
        "unreported_schedule_echoes": int(terminals_out["is_schedule_echo"].sum()),
        "by_terminal_arrival_status": {
            ("MISSING" if pd.isna(k) else str(k)): int(v)
            for k, v in terminals_out["terminal_arrival_status"].value_counts(dropna=False).items()
        },
        "waterfall_A04_to_A09_omitting_A03": term_waterfall,
        "passes_terminal_A04_A09_total": int(terminals_out["passes_terminal_A04_A09"].sum()),
        "hypothetical_primary_trigger_to_terminal_pairs": {
            "to_A04_A09_eligible_nr_terminals": int(
                terminals_out["hypothetical_primary_trigger_pairs_A04_A09"].sum()
            ),
            "distinct_A04_A09_terminals_with_pairs": int(
                (terminals_out["hypothetical_primary_trigger_pairs_A04_A09"] > 0).sum()
            ),
            "to_any_reliable_terminal": int(
                terminals_out["hypothetical_primary_trigger_pairs_any_reliable"].sum()
            ),
            "distinct_any_reliable_terminals_with_pairs": int(
                (terminals_out["hypothetical_primary_trigger_pairs_any_reliable"] > 0).sum()
            ),
        },
        "named_stations_report": named_report,
        "reliable_terminals_by_train_and_station": rel_train_station_list,
        "top_20_terminal_stations": top_stations_list,
    }
    return terminals_out, summary


def build_stage2a_tables(
    routes_df: pd.DataFrame,
    chronology_df: pd.DataFrame,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Run complete Stage 2A eligibility pipeline in memory and return all 7 tables + summary dict."""
    hard_journeys = extract_hard_journeys(chronology_df)
    obs_df, waterfall, global_dup_conflict_count = compute_eligibility_flags(routes_df, hard_journeys)

    # Stale trigger detection on E using full R
    stale_witness_df = detect_stale_observations(
        obs_df,
        candidate_mask=obs_df["eligible_destination"],
        cutoff_col="reported_at_ist",
    )

    obs_df = obs_df.merge(
        stale_witness_df[["obs_id", "stale_witness_obs_id", "stale_witness_count"]],
        on="obs_id",
        how="left",
    )
    obs_df["stale"] = obs_df["stale_witness_obs_id"].notna().astype(bool)
    obs_df["stale_witness_obs_id"] = obs_df["stale_witness_obs_id"].astype("Int64")
    obs_df["stale_witness_count"] = obs_df["stale_witness_count"].fillna(0).astype("int64")
    obs_df["eligible_trigger"] = (obs_df["eligible_destination"] & (~obs_df["stale"])).astype(bool)

    # Assemble clean observation_eligibility schema keeping original a/s/t column names
    obs_elig_cols = [
        "obs_id",
        "journey_id",
        "train_no",
        "date",
        "raw_csv_row_index",
        "station_code",
        "station_name",
        "original_seq",
        "reconstructed_seq",
        "last_seq",
        "is_origin",
        "is_terminal",
        "railway_zone",
        "is_nr_zone",
        "halt_class",
        "reported",
        "origin_departure_status",
        "has_reference_zone_disagreement",
        "dq_flags",
        "reliable_act_arrival_ist",
        "sch_arrival_ist",
        "reported_at_ist",
        "act_arrival_ist",
        "reliable_act_departure_ist",
        "sch_departure_ist",
        "act_departure_ist",
        "pass_A01",
        "pass_A02",
        "pass_A03",
        "pass_A04",
        "pass_A05",
        "pass_A06",
        "pass_A07",
        "pass_A08",
        "pass_A09",
        "first_failure",
        "eligible_destination",
        "stale",
        "eligible_trigger",
        "stale_witness_obs_id",
        "stale_witness_count",
    ]
    observation_eligibility = obs_df[obs_elig_cols].copy().reset_index(drop=True)

    # Exact filtered subsets
    eligible_primary_triggers = (
        observation_eligibility.loc[observation_eligibility["eligible_trigger"]].copy().reset_index(drop=True)
    )
    eligible_primary_destinations = (
        observation_eligibility.loc[observation_eligibility["eligible_destination"]].copy().reset_index(drop=True)
    )

    # Stale triggers table with full witness details
    stale_base = observation_eligibility.loc[
        observation_eligibility["stale"],
        [
            "obs_id",
            "journey_id",
            "train_no",
            "date",
            "raw_csv_row_index",
            "station_code",
            "station_name",
            "railway_zone",
            "original_seq",
            "reconstructed_seq",
            "last_seq",
            "reliable_act_arrival_ist",
            "sch_arrival_ist",
            "reported_at_ist",
            "eligible_destination",
            "eligible_trigger",
        ],
    ]
    stale_triggers = (
        stale_base.merge(stale_witness_df, on="obs_id", how="inner")
        .sort_values("obs_id")
        .reset_index(drop=True)
    )

    # Excluded observations: failing A01-A09, excluding stale-only cases
    excluded_observations = (
        observation_eligibility.loc[~observation_eligibility["eligible_destination"]]
        .copy()
        .reset_index(drop=True)
    )

    # Special-case audits (origins & terminals)
    origin_audit, origin_summary = build_origin_audit(observation_eligibility)
    terminal_audit, terminal_summary = build_terminal_audit(observation_eligibility)

    # BOY evidence on train 12371 on 2026-01-12
    boy_rows = stale_triggers.loc[
        (stale_triggers["train_no"] == "12371")
        & (stale_triggers["date"] == "2026-01-12")
        & (stale_triggers["station_code"] == "BOY")
    ]
    boy_evidence = None
    if len(boy_rows) == 1:
        r = boy_rows.iloc[0]
        boy_evidence = {
            "obs_id": int(r["obs_id"]),
            "journey_id": str(r["journey_id"]),
            "station_code": str(r["station_code"]),
            "station_name": str(r["station_name"]),
            "reconstructed_seq": int(r["reconstructed_seq"]),
            "reliable_act_arrival_ist": str(r["reliable_act_arrival_ist"]),
            "reported_at_ist": str(r["reported_at_ist"]),
            "eligible_destination": bool(r["eligible_destination"]),
            "eligible_trigger": bool(r["eligible_trigger"]),
            "stale_witness_obs_id": int(r["stale_witness_obs_id"]),
            "stale_witness_station_code": str(r["stale_witness_station_code"]),
            "stale_witness_station_name": str(r["stale_witness_station_name"]),
            "stale_witness_railway_zone": str(r["stale_witness_railway_zone"]),
            "stale_witness_reconstructed_seq": int(r["stale_witness_reconstructed_seq"]),
            "stale_witness_act_arrival_ist": str(r["stale_witness_act_arrival_ist"]),
            "stale_witness_reported_at_ist": str(r["stale_witness_reported_at_ist"]),
            "stale_witness_count": int(r["stale_witness_count"]),
        }

    # Stale trigger breakdown
    e_obs_set = set(eligible_primary_destinations["obs_id"].tolist())
    stale_summary = {
        "stale_trigger_count": int(len(stale_triggers)),
        "eligible_trigger_count": int(len(eligible_primary_triggers)),
        "eligible_destination_count": int(len(eligible_primary_destinations)),
        "witness_zones": stale_triggers["stale_witness_railway_zone"].value_counts().to_dict(),
        "witness_outside_E_count": int((~stale_triggers["stale_witness_obs_id"].isin(e_obs_set)).sum()),
        "witness_non_nr_count": int((stale_triggers["stale_witness_railway_zone"] != "NR").sum()),
        "witness_count_distribution": {
            str(k): int(v) for k, v in stale_triggers["stale_witness_count"].value_counts().sort_index().items()
        },
        "boy_12371_2026_01_12_evidence": boy_evidence,
    }

    tables = {
        "observation_eligibility.parquet": observation_eligibility,
        "eligible_primary_triggers.parquet": eligible_primary_triggers,
        "eligible_primary_destinations.parquet": eligible_primary_destinations,
        "stale_triggers.parquet": stale_triggers,
        "excluded_observations.parquet": excluded_observations,
        "origin_eligibility_audit.parquet": origin_audit,
        "terminal_eligibility_audit.parquet": terminal_audit,
    }

    summary = {
        "stage": "Fog_Mode_Stage_2A",
        "total_observations_R": int(len(observation_eligibility)),
        "total_journeys_R": int(observation_eligibility["journey_id"].nunique()),
        "hard_chronology_journeys_count": int(len(hard_journeys)),
        "hard_chronology_journeys": sorted(hard_journeys),
        "global_duplicate_conflict_count": int(global_dup_conflict_count),
        "waterfall_sequential_and_independent": waterfall,
        "first_failure_counts": {
            ("NONE_PASSED" if pd.isna(k) else str(k)): int(v)
            for k, v in observation_eligibility["first_failure"].value_counts(dropna=False).items()
        },
        "partition_check": {
            "eligible_destinations_E": int(len(eligible_primary_destinations)),
            "excluded_observations": int(len(excluded_observations)),
            "sum_E_plus_excluded": int(len(eligible_primary_destinations) + len(excluded_observations)),
            "matches_R": bool(len(eligible_primary_destinations) + len(excluded_observations) == len(observation_eligibility)),
            "eligible_triggers": int(len(eligible_primary_triggers)),
            "stale_triggers": int(len(stale_triggers)),
            "sum_triggers_plus_stale": int(len(eligible_primary_triggers) + len(stale_triggers)),
            "matches_E": bool(len(eligible_primary_triggers) + len(stale_triggers) == len(eligible_primary_destinations)),
        },
        "stale_triggers_summary": stale_summary,
        "origin_audit_summary": origin_summary,
        "terminal_audit_summary": terminal_summary,
    }
    return tables, summary


def reload_and_validate_parquets(elig_dir: Path, expected_summary: dict[str, Any]) -> dict[str, Any]:
    """Reload every written Parquet from disk and assert IDs, counts, and invariants."""
    reloaded = {name: pd.read_parquet(elig_dir / name) for name in PARQUET_FILENAMES}

    obs = reloaded["observation_eligibility.parquet"]
    trig = reloaded["eligible_primary_triggers.parquet"]
    dest = reloaded["eligible_primary_destinations.parquet"]
    stale = reloaded["stale_triggers.parquet"]
    excl = reloaded["excluded_observations.parquet"]
    orig = reloaded["origin_eligibility_audit.parquet"]
    term = reloaded["terminal_eligibility_audit.parquet"]

    checks: list[dict[str, Any]] = []

    def check(name: str, condition: bool, detail: str) -> None:
        checks.append({"check": name, "passed": bool(condition), "detail": detail})
        if not condition:
            raise AssertionError(f"Reload validation failed [{name}]: {detail}")

    # 1. Exact expected row counts
    check("obs_row_count", len(obs) == 158306, f"len(obs)={len(obs)}")
    check("dest_row_count", len(dest) == 64399, f"len(dest)={len(dest)}")
    check("trig_row_count", len(trig) == 64264, f"len(trig)={len(trig)}")
    check("stale_row_count", len(stale) == 135, f"len(stale)={len(stale)}")
    check("excl_row_count", len(excl) == 93907, f"len(excl)={len(excl)}")
    check("orig_row_count", len(orig) == 6894, f"len(orig)={len(orig)}")
    check("term_row_count", len(term) == 6894, f"len(term)={len(term)}")

    # 2. Unique obs_id & partition identities
    check("obs_id_unique", obs["obs_id"].is_unique, "obs_id unique in observation_eligibility")
    check("excl_plus_dest_eq_obs", len(excl) + len(dest) == len(obs), f"{len(excl)}+{len(dest)}=={len(obs)}")
    check(
        "excl_dest_disjoint_union",
        set(excl["obs_id"]).isdisjoint(set(dest["obs_id"]))
        and (set(excl["obs_id"]) | set(dest["obs_id"])) == set(obs["obs_id"]),
        "excluded U eligible_destinations == full R and disjoint",
    )

    # 3. Triggers subset of destinations & stale remain destinations
    trig_ids = set(trig["obs_id"])
    dest_ids = set(dest["obs_id"])
    stale_ids = set(stale["obs_id"])
    check("triggers_subset_of_destinations", trig_ids.issubset(dest_ids), "all triggers in E")
    check("stale_subset_of_destinations", stale_ids.issubset(dest_ids), "all 135 stale in E")
    check(
        "triggers_plus_stale_eq_destinations",
        trig_ids.isdisjoint(stale_ids) and (trig_ids | stale_ids) == dest_ids,
        "triggers U stale == E and disjoint",
    )
    check(
        "no_stale_in_excluded",
        stale_ids.isdisjoint(set(excl["obs_id"])),
        "stale-only cases absent from excluded_observations",
    )

    # 4. Filtered subsets match observation_eligibility identically
    check(
        "trig_exact_subset_cols",
        list(trig.columns) == list(obs.columns)
        and trig["eligible_trigger"].all()
        and trig["eligible_destination"].all()
        and (~trig["stale"]).all(),
        "eligible_primary_triggers is exact filtered subset",
    )
    check(
        "dest_exact_subset_cols",
        list(dest.columns) == list(obs.columns) and dest["eligible_destination"].all(),
        "eligible_primary_destinations is exact filtered subset",
    )

    # 5. Origins and terminals excluded from E
    check("origins_excluded_from_E", set(orig["obs_id"]).isdisjoint(dest_ids), "0 origins in E")
    check("terminals_excluded_from_E", set(term["obs_id"]).isdisjoint(dest_ids), "0 terminals in E")

    # 6. BOY check on train 12371 2026-01-12
    boy = stale.loc[
        (stale["train_no"] == "12371")
        & (stale["date"] == "2026-01-12")
        & (stale["station_code"] == "BOY")
    ]
    check(
        "boy_12371_stale_witness_mbdp",
        len(boy) == 1 and str(boy.iloc[0]["stale_witness_station_code"]) == "MBDP",
        f"BOY rows={len(boy)}, witness={boy.iloc[0]['stale_witness_station_code'] if len(boy) else None}",
    )

    # 7. Exact waterfall counts against specification
    expected_remaining = {
        "A01": 151619,
        "A02": 144725,
        "A03": 137831,
        "A04": 71608,
        "A05": 65519,
        "A06": 65515,
        "A07": 64675,
        "A08": 64626,
        "A09": 64399,
    }
    wf_map = {item["code"]: item for item in expected_summary["waterfall_sequential_and_independent"]}
    for code, exp_rem in expected_remaining.items():
        actual_rem = wf_map[code]["remaining"]
        check(f"waterfall_{code}", actual_rem == exp_rem, f"{code}: actual={actual_rem}, expected={exp_rem}")
    check("A08_removes_49", wf_map["A08"]["removed_at_step"] == 49, f"A08 removed={wf_map['A08']['removed_at_step']}")
    check(
        "global_dup_conflict_205",
        expected_summary["global_duplicate_conflict_count"] == 205,
        f"global_dup_conflict={expected_summary['global_duplicate_conflict_count']}",
    )

    # 8. Special-case expected counts
    orig_st = orig["origin_departure_status"].value_counts().to_dict()
    check(
        "origin_status_counts",
        orig_st.get("verified_actual_departure") == 3418
        and orig_st.get("reported_origin_arrival_only_dep_missing") == 1936
        and orig_st.get("scheduled_departure_only") == 1517
        and orig_st.get("unreported_apparent_departure_unverified") == 23,
        f"origin counts={orig_st}",
    )
    check(
        "terminal_reliable_424_missing_6470",
        int(term["has_reliable_arrival"].sum()) == 424 and int((~term["has_reliable_arrival"]).sum()) == 6470,
        f"reliable={int(term['has_reliable_arrival'].sum())}, missing={int((~term['has_reliable_arrival']).sum())}",
    )

    return {
        "all_passed": all(c["passed"] for c in checks),
        "checks_passed": sum(1 for c in checks if c["passed"]),
        "checks_total": len(checks),
        "checks": checks,
    }


def write_stage2a_checksums(include_report: bool = True) -> Path:
    """Write SHA256SUMS.stage2a with repository-relative forward-slash paths for all Stage 2A files."""
    files_to_hash: list[Path] = [
        STAGE2A_SCRIPT_PATH,
        STAGE2A_TEST_PATH,
        STAGE2_META_DIR / "stage2a_summary.json",
    ]
    if include_report and STAGE2A_REPORT_PATH.exists():
        files_to_hash.append(STAGE2A_REPORT_PATH)
    for fname in PARQUET_FILENAMES:
        files_to_hash.append(STAGE2_ELIG_DIR / fname)

    lines: list[str] = []
    for p in sorted(files_to_hash, key=lambda x: x.relative_to(REPO_ROOT).as_posix()):
        if not p.exists():
            raise FileNotFoundError(f"Expected Stage 2A file missing for checksum: {p}")
        rel = p.relative_to(REPO_ROOT).as_posix()
        lines.append(f"{sha256_file(p)}  {rel}")

    sums_path = STAGE2_META_DIR / "SHA256SUMS.stage2a"
    sums_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sums_path


def run_unit_tests() -> dict[str, Any]:
    """Run scripts/v2/test_stage2a_eligibility.py with unittest and return structured results."""
    if not STAGE2A_TEST_PATH.exists():
        return {"ran": False, "reason": "test file not yet present"}
    cmd = [sys.executable, "-m", "unittest", "discover", "-s", str(STAGE2A_TEST_PATH.parent), "-p", STAGE2A_TEST_PATH.name, "-v"]
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
    return {
        "ran": True,
        "command": " ".join(cmd),
        "returncode": int(proc.returncode),
        "passed": proc.returncode == 0,
        "stderr_tail": proc.stderr.strip().splitlines()[-15:],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Stage 2A (Fog_Mode_Stage_2A): Observation eligibility, stale triggers, and origin/terminal audits."
    )
    parser.add_argument(
        "--update-checksums-only",
        action="store_true",
        help="Recompute SHA256SUMS.stage2a (and refresh summary test/artifact hashes) without rebuilding Parquets.",
    )
    parser.add_argument(
        "--skip-tests",
        action="store_true",
        help="Skip invoking the unit test suite at the end of execution.",
    )
    args = parser.parse_args()

    STAGE2_ELIG_DIR.mkdir(parents=True, exist_ok=True)
    STAGE2_META_DIR.mkdir(parents=True, exist_ok=True)

    summary_path = STAGE2_META_DIR / "stage2a_summary.json"

    if args.update_checksums_only:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if not args.skip_tests:
            summary["unit_tests"] = run_unit_tests()
            if summary["unit_tests"].get("ran") and not summary["unit_tests"].get("passed"):
                print("ERROR: Unit tests failed!", file=sys.stderr)
                return 1
        summary["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
        # Refresh output file checksums recorded inside summary
        artifact_meta: dict[str, Any] = {}
        for p in sorted(
            [STAGE2A_SCRIPT_PATH, STAGE2A_TEST_PATH]
            + ([STAGE2A_REPORT_PATH] if STAGE2A_REPORT_PATH.exists() else [])
            + [STAGE2_ELIG_DIR / fn for fn in PARQUET_FILENAMES],
            key=lambda x: x.relative_to(REPO_ROOT).as_posix(),
        ):
            rel = p.relative_to(REPO_ROOT).as_posix()
            artifact_meta[rel] = {"bytes": int(p.stat().st_size), "sha256": sha256_file(p)}
        summary["output_artifacts"] = artifact_meta
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        sums_path = write_stage2a_checksums(include_report=True)
        print(f"Refreshed {summary_path} and {sums_path}")
        return 0

    t0 = time.monotonic()
    print("1/5 Reading Stage 1 inputs (read-only)...")
    routes_df = pd.read_parquet(STAGE1_ROUTES_PATH)
    chronology_df = pd.read_parquet(STAGE1_CHRONOLOGY_PATH)
    input_hashes = {
        STAGE1_ROUTES_PATH.relative_to(REPO_ROOT).as_posix(): {
            "bytes": int(STAGE1_ROUTES_PATH.stat().st_size),
            "sha256": sha256_file(STAGE1_ROUTES_PATH),
        },
        STAGE1_CHRONOLOGY_PATH.relative_to(REPO_ROOT).as_posix(): {
            "bytes": int(STAGE1_CHRONOLOGY_PATH.stat().st_size),
            "sha256": sha256_file(STAGE1_CHRONOLOGY_PATH),
        },
    }

    print("2/5 Computing A01-A09 eligibility, stale triggers, and origin/terminal audits...")
    tables, summary = build_stage2a_tables(routes_df, chronology_df)

    print("3/5 Writing 7 Parquet tables under data/v2/stage2/eligibility/...")
    parquet_meta: dict[str, Any] = {}
    for fname, tdf in tables.items():
        out_path = STAGE2_ELIG_DIR / fname
        tdf.to_parquet(out_path, index=False)
        rel = out_path.relative_to(REPO_ROOT).as_posix()
        parquet_meta[rel] = {
            "rows": int(len(tdf)),
            "cols": int(len(tdf.columns)),
            "bytes": int(out_path.stat().st_size),
            "sha256": sha256_file(out_path),
        }
        print(f"    wrote {rel}: {len(tdf):,} x {len(tdf.columns)} ({out_path.stat().st_size:,} bytes)")

    print("4/5 Reloading Parquets from disk and asserting IDs & invariants...")
    reload_validation = reload_and_validate_parquets(STAGE2_ELIG_DIR, summary)
    print(f"    Reload checks: {reload_validation['checks_passed']}/{reload_validation['checks_total']} passed.")

    unit_test_res = {"ran": False} if args.skip_tests else run_unit_tests()
    if unit_test_res.get("ran"):
        print(f"    Unit tests: passed={unit_test_res['passed']} (rc={unit_test_res['returncode']})")
        if not unit_test_res["passed"]:
            print("\n".join(unit_test_res.get("stderr_tail", [])), file=sys.stderr)
            return 1

    print("5/5 Writing stage2a_summary.json and SHA256SUMS.stage2a...")
    artifact_meta = dict(parquet_meta)
    for extra in [STAGE2A_SCRIPT_PATH, STAGE2A_TEST_PATH, STAGE2A_REPORT_PATH]:
        if extra.exists():
            rel = extra.relative_to(REPO_ROOT).as_posix()
            artifact_meta[rel] = {
                "bytes": int(extra.stat().st_size),
                "sha256": sha256_file(extra),
            }

    full_summary = {
        **summary,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "reproduction_command": "py scripts/v2/stage2a_eligibility.py",
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "pyarrow": pyarrow.__version__,
        },
        "inputs": input_hashes,
        "reload_validation": reload_validation,
        "unit_tests": unit_test_res,
        "output_artifacts": artifact_meta,
    }
    summary_path.write_text(json.dumps(full_summary, indent=2) + "\n", encoding="utf-8")
    sums_path = write_stage2a_checksums(include_report=STAGE2A_REPORT_PATH.exists())
    print(f"Done in {full_summary['elapsed_seconds']}s. Summary: {summary_path} | Checksums: {sums_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit("V2.1 helper module only. Use run.py instead.")
    raise SystemExit(main())
