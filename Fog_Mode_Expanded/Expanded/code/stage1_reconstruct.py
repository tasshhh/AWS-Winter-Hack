"""Stage 1: Complete Route Reconstruction and Station Reconciliation (V2).

Reads unmodified raw CSVs for all 158 trains from data/v2/raw/trains/ and pinned
station-zone reference files from data/v2/raw/reference/, then produces:
  - data/v2/stage1/stations_reconciled.parquet
  - data/v2/stage1/routes_reconstructed.parquet   (all zones preserved)
  - data/v2/stage1/routes_nr_focus.parquet        (NR focus applied AFTER reconstruction)
  - data/v2/stage1/quarantine.parquet             (duplicate/unresolved conflicts with explicit reasons)
  - data/v2/stage1/chronology_issues.parquet      (all chronological/timestamp anomalies)
  - data/v2/metadata/stage1_summary.json          (full before-vs-after V1 vs V2 stats + Train 12004)

Strict guarantees:
  - Never modifies any V1 file.
  - Never fabricates or silently imputes actual timestamps, zones, or names.
  - Strict disjoint partition: len(routes_reconstructed) + len(quarantine) == post_exact_dedup_rows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
V1_OUT_DIR = REPO_ROOT / "data" / "out"
V2_ROOT = REPO_ROOT / "data" / "v2"
V2_RAW_TRAINS_DIR = V2_ROOT / "raw" / "trains"
V2_RAW_REF_DIR = V2_ROOT / "raw" / "reference"
V2_STAGE1_DIR = V2_ROOT / "stage1"
V2_META_DIR = V2_ROOT / "metadata"

WINTER_START = "2025-12-01"
WINTER_END = "2026-01-31"

STRING_COLS = {
    "date": str,
    "train_no": str,
    "train_name": str,
    "train_type": str,
    "station_code": str,
    "sch_arrival": str,
    "sch_arrival_date": str,
    "sch_departure": str,
    "sch_departure_date": str,
    "act_arrival": str,
    "act_arrival_date": str,
    "act_departure": str,
    "act_departure_date": str,
    "platform": str,
    "reported_at": str,
}

# Known Indian Railways station code renames / legacy aliases for explicit annotation only
# (raw station_code is NEVER silently overwritten).
KNOWN_CODE_ALIASES: dict[str, str] = {
    "PRYJ": "Renamed from ALD (Allahabad Jn -> Prayagraj Jn)",
    "ALD": "Legacy code for PRYJ (Prayagraj Jn)",
    "VGLJ": "Renamed from JHS (Jhansi Jn -> Virangana Lakshmibai Jhansi Jn)",
    "VGLB": "Renamed from JHS (variant code for Virangana Lakshmibai Jhansi Jn)",
    "JHS": "Legacy code for VGLJ (Virangana Lakshmibai Jhansi Jn)",
    "DDU": "Renamed from MGS (Mughal Sarai Jn -> Pt. DD Upadhyaya Jn)",
    "MGS": "Legacy code for DDU (Pt. DD Upadhyaya Jn)",
    "PCOI": "Renamed from COI (Chheoki -> Prayagraj Chheoki)",
    "COI": "Legacy code for PCOI (Prayagraj Chheoki)",
    "AYC": "Renamed from FD (Faizabad Jn -> Ayodhya Cantt)",
    "FD": "Legacy code for AYC (Ayodhya Cantt)",
    "AY": "Ayodhya Dham Jn (formerly Ayodhya)",
    "MBDP": "Renamed from PBH (Pratapgarh Jn -> Maa Belha Devi Dham Pratapgarh Jn)",
    "PBH": "Legacy code for MBDP (Maa Belha Devi Dham Pratapgarh Jn)",
    "MCTM": "Renamed from UHP (Udhampur -> Martyr Captain Tushar Mahajan)",
    "UHP": "Legacy code for MCTM (Martyr Captain Tushar Mahajan)",
    "SBTJ": "Renamed from BTJ (Bishnathganj -> Shanidev Dham Bishnathganj)",
    "NDPM": "Renamed from HBD (Hoshangabad -> Narmadapuram)",
    "BSBS": "Renamed from MUV (Manduadih -> Banaras)",
    "MUV": "Legacy code for BSBS (Banaras)",
}

# Normalize RSTGCN shortened zone tokens to standard IR zone abbreviations
RSTGCN_ZONE_NORMALIZE = {
    "NE": "NER",
    "ECO": "ECOR",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_ist_datetime(date_col: pd.Series, time_col: pd.Series) -> pd.Series:
    """Combine 'DD Mon YYYY' and 'HH:MM' into tz-aware Asia/Kolkata timestamps."""
    d = date_col.fillna("").astype(str).str.strip()
    t = time_col.fillna("").astype(str).str.strip()
    valid = (d != "") & (t != "")
    combined = pd.Series(pd.NA, index=date_col.index, dtype="object")
    combined.loc[valid] = d.loc[valid] + " " + t.loc[valid] + " +0530"
    dt_utc = pd.to_datetime(combined, format="%d %b %Y %H:%M %z", errors="coerce", utc=True)
    return dt_utc.dt.tz_convert("Asia/Kolkata")


def build_station_directory(observed_codes: list[str]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Reconcile all observed station codes against pinned all-India references.

    Precedence:
      1. Official IR Zone-Category Passenger Station List (ir_zone_category_list_cleaned)
      2. CRIS Geocoded Station Master (stations_final.csv)
      3. RSTGCN stations_zones_mapping.json (zone only)
      4. V1 out/a.parquet NR metadata (cross-check only; never fabricates unknown stations)

    Any station not found in any authoritative reference receives railway_zone='UNKNOWN'
    and station_name=None with metadata_source='UNMATCHED'.
    """
    ir_df = pd.read_csv(
        V2_RAW_REF_DIR / "Railway_station_zone-category_wise_list_CLEANED.csv", dtype=str
    )
    cris_df = pd.read_csv(V2_RAW_REF_DIR / "stations_final.csv", dtype=str)
    rst_raw: dict[str, str] = json.loads(
        (V2_RAW_REF_DIR / "rstgcn_stations_zones_mapping.json").read_text(encoding="utf-8")
    )

    v1_a = pd.read_parquet(V1_OUT_DIR / "a.parquet", columns=["station_code", "name", "division", "category_nr"])
    v1_nr_lookup = (
        v1_a.assign(code=v1_a["station_code"].str.strip().str.upper())
        .drop_duplicates("code")
        .set_index("code")[["name", "division", "category_nr"]]
        .to_dict("index")
    )

    ir_df["code"] = ir_df["Station Code"].str.strip().str.upper()
    ir_df["zone_clean"] = ir_df["Zone"].str.strip().str.upper()
    ir_df["name_clean"] = ir_df["Station Name"].str.strip()
    ir_df["div_clean"] = ir_df["Division"].str.strip()
    ir_df["cat_clean"] = ir_df["Station Category"].str.strip()
    # Keep first clean row per code, noting any multi-row codes in IR list
    ir_multi_codes = set(ir_df.loc[ir_df.duplicated("code", keep=False), "code"].unique())
    ir_lookup = ir_df.drop_duplicates("code").set_index("code").to_dict("index")

    cris_df["code"] = cris_df["sttncode"].str.strip().str.upper()
    cris_df["zone_clean"] = cris_df["railway"].str.strip().str.upper()
    cris_df["name_clean"] = cris_df["sttnname"].str.strip()
    cris_df["div_clean"] = cris_df["division"].str.strip()
    cris_lookup = cris_df.drop_duplicates("code").set_index("code").to_dict("index")

    rst_lookup = {
        k.strip().upper(): RSTGCN_ZONE_NORMALIZE.get(v.strip().upper(), v.strip().upper())
        for k, v in rst_raw.items()
    }

    rows: list[dict[str, Any]] = []
    zone_conflicts: list[dict[str, Any]] = []

    for code in sorted(set(observed_codes)):
        in_ir = code in ir_lookup
        in_cris = code in cris_lookup
        in_rst = code in rst_lookup
        in_v1_nr = code in v1_nr_lookup

        ir_zone = ir_lookup[code]["zone_clean"] if in_ir else None
        cris_zone = cris_lookup[code]["zone_clean"] if in_cris else None
        rst_zone = rst_lookup[code] if in_rst else None

        if in_ir:
            station_name = ir_lookup[code]["name_clean"]
            railway_zone = ir_zone
            division = ir_lookup[code]["div_clean"]
            station_category = ir_lookup[code]["cat_clean"]
            ref_lat = float(cris_lookup[code]["lat"]) if (in_cris and pd.notna(cris_lookup[code].get("lat"))) else np.nan
            ref_lon = float(cris_lookup[code]["lon"]) if (in_cris and pd.notna(cris_lookup[code].get("lon"))) else np.nan
            source = "IR_OFFICIAL_2022"
        elif in_cris:
            station_name = cris_lookup[code]["name_clean"]
            railway_zone = cris_zone
            division = cris_lookup[code]["div_clean"]
            station_category = None
            ref_lat = float(cris_lookup[code]["lat"]) if pd.notna(cris_lookup[code].get("lat")) else np.nan
            ref_lon = float(cris_lookup[code]["lon"]) if pd.notna(cris_lookup[code].get("lon")) else np.nan
            source = "CRIS_STATIONS_FINAL"
        elif in_rst:
            station_name = None
            railway_zone = rst_zone
            division = None
            station_category = None
            ref_lat = np.nan
            ref_lon = np.nan
            source = "RSTGCN_ZONE_ONLY"
        else:
            station_name = None
            railway_zone = "UNKNOWN"
            division = None
            station_category = None
            ref_lat = np.nan
            ref_lon = np.nan
            source = "UNMATCHED"

        # Check cross-reference zone disagreement (IR vs CRIS or IR vs RST)
        distinct_ref_zones = {z for z in [ir_zone, cris_zone, rst_zone] if z}
        has_zone_conflict = len(distinct_ref_zones) > 1
        conflict_note = None
        if has_zone_conflict:
            conflict_note = f"IR={ir_zone}, CRIS={cris_zone}, RSTGCN={rst_zone}"
            zone_conflicts.append(
                {
                    "station_code": code,
                    "selected_zone": railway_zone,
                    "ir_zone": ir_zone,
                    "cris_zone": cris_zone,
                    "rstgcn_zone": rst_zone,
                    "in_v1_nr": in_v1_nr,
                }
            )
        if code in ir_multi_codes:
            conflict_note = (conflict_note + "; " if conflict_note else "") + "code_appears_multiple_times_in_IR_list"

        rows.append(
            {
                "station_code": code,
                "station_name": station_name,
                "railway_zone": railway_zone,
                "division": division,
                "station_category": station_category,
                "is_nr_zone": railway_zone == "NR",
                "in_v1_nr_list": in_v1_nr,
                "metadata_source": source,
                "ref_lat": ref_lat,
                "ref_lon": ref_lon,
                "has_reference_zone_disagreement": has_zone_conflict,
                "reference_zone_note": conflict_note,
                "code_alias_note": KNOWN_CODE_ALIASES.get(code),
            }
        )

    stations_df = pd.DataFrame(rows)
    summary = {
        "total_observed_stations": len(stations_df),
        "by_metadata_source": stations_df["metadata_source"].value_counts().to_dict(),
        "by_railway_zone": stations_df["railway_zone"].value_counts().to_dict(),
        "nr_stations_total": int(stations_df["is_nr_zone"].sum()),
        "nr_stations_in_v1": int((stations_df["is_nr_zone"] & stations_df["in_v1_nr_list"]).sum()),
        "nr_stations_newly_recovered_vs_v1": sorted(
            stations_df.loc[stations_df["is_nr_zone"] & ~stations_df["in_v1_nr_list"], "station_code"].tolist()
        ),
        "unmatched_station_codes": sorted(
            stations_df.loc[stations_df["metadata_source"] == "UNMATCHED", "station_code"].tolist()
        ),
        "zone_disagreements_across_references": zone_conflicts,
    }
    return stations_df, summary


def load_winter_raw_corpus() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load all 158 raw train CSVs from data/v2/raw/trains/ and slice winter window."""
    train_files = sorted(V2_RAW_TRAINS_DIR.glob("*.csv"))
    if not train_files:
        raise FileNotFoundError(f"No train CSVs found in {V2_RAW_TRAINS_DIR}. Run stage1_download.py first.")

    winter_frames: list[pd.DataFrame] = []
    all_year_rows = 0
    trains_with_winter = 0
    zero_winter_trains: list[dict[str, Any]] = []

    for csv_path in train_files:
        df = pd.read_csv(csv_path, dtype=STRING_COLS, low_memory=False)
        all_year_rows += len(df)
        mask = (df["date"] >= WINTER_START) & (df["date"] <= WINTER_END)
        w = df.loc[mask].copy()
        if w.empty:
            zero_winter_trains.append(
                {
                    "train_no": csv_path.stem,
                    "all_year_rows": int(len(df)),
                    "min_date": str(df["date"].min()) if len(df) else None,
                    "max_date": str(df["date"].max()) if len(df) else None,
                }
            )
        else:
            trains_with_winter += 1
            # Record original 1-based line position within the raw train CSV for provenance
            w["raw_csv_row_index"] = w.index.astype("int64")
            winter_frames.append(w)

    winter_raw = pd.concat(winter_frames, ignore_index=True)
    # Normalize station_code whitespace/case safely while preserving raw values (all already uppercase)
    winter_raw["station_code"] = winter_raw["station_code"].str.strip().str.upper()
    winter_raw["train_no"] = winter_raw["train_no"].str.strip()

    load_info = {
        "raw_train_files_scanned": len(train_files),
        "all_year_total_rows": int(all_year_rows),
        "trains_with_winter_rows": int(trains_with_winter),
        "zero_winter_trains": zero_winter_trains,
        "winter_raw_rows": int(len(winter_raw)),
        "winter_unique_runs": int(winter_raw.groupby(["train_no", "date"]).ngroups),
        "winter_unique_stations": int(winter_raw["station_code"].nunique()),
    }
    return winter_raw, load_info


def classify_and_quarantine_duplicates(df_dedup: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Investigate every post-dedup duplicate (train_no, date, station_code) group.

    Policy (zero silent mutation):
      - Groups with exactly 1 verified reported=1 row (with non-null seq) and >=1 reported=0
        shadow row(s): retain the verified reported=1 row with explicit dq_flags indicating a
        shadow duplicate was quarantined (and whether its schedule or seq conflicted), and
        quarantine the reported=0 shadow row(s) with explicit quarantine_reason.
      - Groups with NO reported=1 row (all reported=0) or >1 reported=1 rows: genuine unresolved
        conflict; quarantine ALL rows in the group with explicit quarantine_reason.
    """
    dup_mask = df_dedup.duplicated(subset=["train_no", "date", "station_code"], keep=False)
    clean_indices: list[int] = df_dedup.index[~dup_mask].tolist()
    quarantine_records: list[tuple[int, str]] = []
    surviving_flags: dict[int, list[str]] = {}
    conflict_counts: dict[str, int] = {}

    dup_df = df_dedup.loc[dup_mask]
    total_dup_groups = 0

    for (train_no, jdate, st), grp in dup_df.groupby(["train_no", "date", "station_code"], sort=False):
        total_dup_groups += 1
        rep1 = grp[(grp["reported"] == 1) & grp["seq"].notna()]
        rep0 = grp[~grp.index.isin(rep1.index)]

        if len(rep1) == 1 and len(rep0) >= 1:
            keeper_idx = int(rep1.index[0])
            keeper = rep1.iloc[0]
            clean_indices.append(keeper_idx)
            k_flags = ["duplicate_shadow_quarantined"]

            for s_idx, shadow in rep0.iterrows():
                same_sch = (
                    shadow["sch_arrival_ist"] == keeper["sch_arrival_ist"]
                    and shadow["sch_departure_ist"] == keeper["sch_departure_ist"]
                )
                is_sch_echo = (
                    pd.notna(shadow["act_arrival_ist"])
                    and shadow["act_arrival_ist"] == shadow["sch_arrival_ist"]
                )
                if pd.isna(shadow["seq"]):
                    if same_sch:
                        reason = "duplicate_missing_seq_ghost_same_schedule"
                    else:
                        reason = "duplicate_missing_seq_ghost_schedule_conflict"
                        k_flags.append("duplicate_shadow_schedule_conflict")
                elif shadow["seq"] == keeper["seq"]:
                    if same_sch and is_sch_echo:
                        reason = "duplicate_unreported_schedule_echo_same_seq"
                    elif not same_sch and is_sch_echo:
                        reason = "duplicate_unreported_schedule_conflict_same_seq"
                        k_flags.append("duplicate_shadow_schedule_conflict")
                    else:
                        reason = "duplicate_unreported_same_seq_shadow"
                        if not same_sch:
                            k_flags.append("duplicate_shadow_schedule_conflict")
                else:
                    reason = "duplicate_unreported_different_seq_shadow"
                    k_flags.append("duplicate_shadow_seq_conflict")
                    if not same_sch:
                        k_flags.append("duplicate_shadow_schedule_conflict")

                quarantine_records.append((int(s_idx), reason))
                conflict_counts[reason] = conflict_counts.get(reason, 0) + 1

            surviving_flags[keeper_idx] = sorted(set(k_flags))
        else:
            # Unresolved conflict: either 0 reported=1 rows or >=2 reported=1 rows
            n_seq_na = int(grp["seq"].isna().sum())
            n_uniq_seq = int(grp["seq"].dropna().nunique())
            same_sch = (
                grp["sch_arrival_ist"].nunique(dropna=False) == 1
                and grp["sch_departure_ist"].nunique(dropna=False) == 1
            )
            if len(rep1) >= 2:
                reason = "unresolved_duplicate_multiple_reported_rows"
            elif n_seq_na > 0:
                reason = "unresolved_duplicate_both_unreported_missing_seq_collision"
            elif n_uniq_seq > 1:
                reason = "unresolved_duplicate_both_unreported_different_seq"
            elif same_sch:
                reason = "unresolved_duplicate_both_unreported_same_seq_same_schedule"
            else:
                reason = "unresolved_duplicate_both_unreported_same_seq_schedule_conflict"

            for idx in grp.index:
                quarantine_records.append((int(idx), reason))
                conflict_counts[reason] = conflict_counts.get(reason, 0) + 1

    clean_indices.sort()
    routes_df = df_dedup.loc[clean_indices].copy()
    routes_df["dup_resolution_flags"] = routes_df.index.map(lambda i: surviving_flags.get(int(i), []))

    q_idx = [r[0] for r in quarantine_records]
    q_reasons = [r[1] for r in quarantine_records]
    quarantine_df = df_dedup.loc[q_idx].copy()
    quarantine_df["quarantine_reason"] = q_reasons
    quarantine_df["halt_class"] = "duplicate_station_entry"

    stats = {
        "duplicate_train_date_station_groups": int(total_dup_groups),
        "duplicate_rows_involved": int(len(dup_df)),
        "surviving_reported_rows_flagged": int(len(surviving_flags)),
        "quarantined_rows_total": int(len(quarantine_df)),
        "quarantine_reasons_breakdown": dict(sorted(conflict_counts.items(), key=lambda kv: -kv[1])),
    }
    return routes_df, quarantine_df, stats


def assign_halt_class_and_origins(df: pd.DataFrame) -> pd.DataFrame:
    """Assign halt_class, origin_departure_status, reliable actuals, and row-level dq_flags."""
    out = df.copy()

    # Halt classification (distinct categories for clean route rows; duplicates are in quarantine)
    is_seq_na = out["seq"].isna()
    is_halt = out["halts_here"] == 1
    is_rep = out["reported"] == 1

    halt_class = np.where(
        is_seq_na,
        "uncertain_station_entry",
        np.where(
            ~is_halt,
            "non_stopping_pass_through",
            np.where(is_rep, "confirmed_scheduled_halt", "unreported_scheduled_halt"),
        ),
    )
    out["halt_class"] = pd.Series(halt_class, index=out.index, dtype="string")

    # Origin identification & departure status
    out["is_origin"] = out["seq"].notna() & (out["seq"] == 0)

    rep_before_arr = is_rep & out["reported_at_ist"].notna() & out["act_arrival_ist"].notna() & (
        out["reported_at_ist"] < out["act_arrival_ist"]
    )
    rep_before_dep = is_rep & out["reported_at_ist"].notna() & out["act_departure_ist"].notna() & (
        out["reported_at_ist"] < out["act_departure_ist"]
    )
    act_dep_before_arr = out["act_arrival_ist"].notna() & out["act_departure_ist"].notna() & (
        out["act_departure_ist"] < out["act_arrival_ist"]
    )
    sch_dep_before_arr = out["sch_arrival_ist"].notna() & out["sch_departure_ist"].notna() & (
        out["sch_departure_ist"] < out["sch_arrival_ist"]
    )

    # Reliable actual timestamps (ZERO silent imputation; unreported rows stay NaT;
    # reported_at < act_arrival also withheld from reliable_act_arrival_ist)
    reliable_arr_ok = is_rep & out["act_arrival_ist"].notna() & ~rep_before_arr
    reliable_dep_ok = is_rep & out["act_departure_ist"].notna() & ~act_dep_before_arr

    out["reliable_act_arrival_ist"] = out["act_arrival_ist"].where(reliable_arr_ok, pd.NaT)
    out["reliable_act_departure_ist"] = out["act_departure_ist"].where(reliable_dep_ok, pd.NaT)

    # Signed delays computed ONLY from reliable actuals (no silent clamping or imputation)
    out["calc_arrival_delay_min"] = (
        (out["reliable_act_arrival_ist"] - out["sch_arrival_ist"]).dt.total_seconds() / 60.0
    )
    out["calc_departure_delay_min"] = (
        (out["reliable_act_departure_ist"] - out["sch_departure_ist"]).dt.total_seconds() / 60.0
    )
    out["reporting_latency_min"] = (
        (out["reported_at_ist"] - out["reliable_act_arrival_ist"]).dt.total_seconds() / 60.0
    )

    # Origin departure status
    orig_status = pd.Series(pd.NA, index=out.index, dtype="string")
    m_orig = out["is_origin"]
    orig_status.loc[m_orig & is_rep & out["reliable_act_departure_ist"].notna()] = "verified_actual_departure"
    orig_status.loc[
        m_orig & is_rep & out["reliable_act_departure_ist"].isna() & out["reliable_act_arrival_ist"].notna()
    ] = "reported_origin_arrival_only_dep_missing"
    orig_status.loc[
        m_orig & is_rep & out["reliable_act_departure_ist"].isna() & out["reliable_act_arrival_ist"].isna()
    ] = "missing_departure_info"
    orig_status.loc[m_orig & ~is_rep & out["act_departure_ist"].notna()] = "unreported_apparent_departure_unverified"
    orig_status.loc[
        m_orig & ~is_rep & out["act_departure_ist"].isna() & out["sch_departure_ist"].notna()
    ] = "scheduled_departure_only"
    orig_status.loc[
        m_orig & ~is_rep & out["act_departure_ist"].isna() & out["sch_departure_ist"].isna()
    ] = "missing_departure_info"
    out["origin_departure_status"] = orig_status

    # Store boolean flags for vectorized auditing
    out["flag_missing_seq"] = is_seq_na
    out["flag_missing_distance_km"] = out["distance_km"].isna()
    out["flag_unknown_station_zone"] = out["railway_zone"] == "UNKNOWN"
    out["flag_unreported_apparent_actual"] = (~is_rep) & (
        out["act_arrival_ist"].notna() | out["act_departure_ist"].notna()
    )
    out["flag_report_before_act_arrival"] = rep_before_arr
    out["flag_report_before_act_departure"] = rep_before_dep
    out["flag_act_dep_before_act_arr"] = act_dep_before_arr
    out["flag_sch_dep_before_sch_arr"] = sch_dep_before_arr
    out["flag_extreme_early_lt_minus30"] = out["calc_arrival_delay_min"].notna() & (
        out["calc_arrival_delay_min"] < -30.0
    )
    out["flag_extreme_delay_gt_720"] = out["calc_arrival_delay_min"].notna() & (
        out["calc_arrival_delay_min"] > 720.0
    )
    return out


def reconstruct_route_sequences_and_audit(routes_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Reconstruct contiguous stop sequences per journey, compute full-route context,
    apply post-reconstruction NR tags, and audit chronological consistency.
    """
    df = routes_df.copy()
    df["original_seq"] = df["seq"]

    # Sort deterministically:
    # For valid-seq stops, primary order is original_seq, secondary sch_arrival_ist.
    # For missing-seq uncertain stops, place chronologically by sch_arrival_ist for route_display_order,
    # while keeping reconstructed_seq strictly for non-null original_seq stops (1..N) so uncertain
    # missing-seq entries never corrupt confirmed/unreported route stop numbering.
    df["_sort_sch"] = df["sch_arrival_ist"].fillna(pd.Timestamp("2099-01-01T00:00:00+05:30"))
    df["_sort_is_uncertain"] = df["original_seq"].isna().astype(int)

    # First assign reconstructed_seq on valid-seq rows only (1..N per journey)
    valid_mask = df["original_seq"].notna()
    valid_ordered = (
        df.loc[valid_mask]
        .sort_values(["train_no", "date", "original_seq", "_sort_sch", "station_code"])
    )
    reconstructed_seq = valid_ordered.groupby(["train_no", "date"], sort=False).cumcount() + 1
    df["reconstructed_seq"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
    df.loc[valid_ordered.index, "reconstructed_seq"] = reconstructed_seq.astype("Int64").values

    # Compute display order across ALL retained rows of each journey (places seq=NaN stops by sch_arrival_ist)
    df = df.sort_values(
        ["train_no", "date", "_sort_sch", "_sort_is_uncertain", "original_seq", "station_code"],
        na_position="last",
    ).copy()
    df["route_display_order"] = (df.groupby(["train_no", "date"], sort=False).cumcount() + 1).astype("Int64")

    # Compute route-level summary columns on valid-seq stops (all zones preserved!)
    valid_only = df.loc[df["reconstructed_seq"].notna()].sort_values(["train_no", "date", "reconstructed_seq"]).copy()

    run_totals = valid_only.groupby(["train_no", "date"], sort=False).agg(
        total_route_stops=("reconstructed_seq", "size"),
        total_route_confirmed_halts=("halt_class", lambda s: int((s == "confirmed_scheduled_halt").sum())),
        total_route_unreported_halts=("halt_class", lambda s: int((s == "unreported_scheduled_halt").sum())),
        journey_nr_stop_count=("is_nr_zone", lambda s: int(s.sum())),
        journey_zone_count=("railway_zone", "nunique"),
    )
    run_totals["journey_touches_nr"] = run_totals["journey_nr_stop_count"] > 0

    # Previous and next stop along the COMPLETE multi-zone reconstructed route
    same_prev = (valid_only["train_no"] == valid_only["train_no"].shift(1)) & (
        valid_only["date"] == valid_only["date"].shift(1)
    )
    same_next = (valid_only["train_no"] == valid_only["train_no"].shift(-1)) & (
        valid_only["date"] == valid_only["date"].shift(-1)
    )

    valid_only["prev_route_station_code"] = valid_only["station_code"].shift(1).where(same_prev, pd.NA)
    valid_only["prev_route_station_zone"] = valid_only["railway_zone"].shift(1).where(same_prev, pd.NA)
    valid_only["next_route_station_code"] = valid_only["station_code"].shift(-1).where(same_next, pd.NA)
    valid_only["next_route_station_zone"] = valid_only["railway_zone"].shift(-1).where(same_next, pd.NA)

    # Also compute next NR stop and how many non-NR intermediate stops lie in between (applied AFTER full reconstruction)
    next_nr_code = pd.Series(pd.NA, index=valid_only.index, dtype="object")
    non_nr_skipped = pd.Series(pd.NA, index=valid_only.index, dtype="Int64")

    # Same next-NR context using a grouped suffix scan.
    gids=[valid_only.train_no,valid_only.date]
    pos=valid_only.reconstructed_seq.where(valid_only.is_nr_zone).groupby(gids).bfill().groupby(gids).shift(-1)
    next_nr_code=valid_only.station_code.where(valid_only.is_nr_zone).groupby(gids).bfill().groupby(gids).shift(-1)
    non_nr_skipped=(pos-valid_only.reconstructed_seq-1).astype('Int64')
    valid_only["next_nr_station_code"] = next_nr_code.astype("string")
    valid_only["non_nr_stops_to_next_nr"] = non_nr_skipped

    # Chronological consistency checks on valid-seq reconstructed routes
    chronology_records: list[dict[str, Any]] = []

    # 1. Non-monotonic scheduled arrival along reconstructed_seq
    non_mono_sch_mask = same_prev & (valid_only["sch_arrival_ist"] < valid_only["sch_arrival_ist"].shift(1))
    valid_only["flag_non_monotonic_scheduled_arrival"] = non_mono_sch_mask
    for idx in valid_only.index[non_mono_sch_mask]:
        pos = valid_only.index.get_loc(idx)
        prev_r = valid_only.iloc[pos - 1]
        cur_r = valid_only.iloc[pos]
        diff_min = (cur_r["sch_arrival_ist"] - prev_r["sch_arrival_ist"]).total_seconds() / 60.0
        chronology_records.append(
            {
                "train_no": cur_r["train_no"],
                "date": cur_r["date"],
                "issue_type": "non_monotonic_scheduled_arrival",
                "from_seq": int(prev_r["reconstructed_seq"]),
                "from_station_code": prev_r["station_code"],
                "to_seq": int(cur_r["reconstructed_seq"]),
                "to_station_code": cur_r["station_code"],
                "from_timestamp_ist": str(prev_r["sch_arrival_ist"]),
                "to_timestamp_ist": str(cur_r["sch_arrival_ist"]),
                "delta_min": round(float(diff_min), 3),
            }
        )

    # 2. Non-monotonic reliable actual arrival & retrospective report_at > next reliable actual arrival
    rep_valid = valid_only.loc[valid_only["reliable_act_arrival_ist"].notna()].copy()
    same_prev_r = (rep_valid["train_no"] == rep_valid["train_no"].shift(1)) & (
        rep_valid["date"] == rep_valid["date"].shift(1)
    )
    non_mono_act_mask = same_prev_r & (
        rep_valid["reliable_act_arrival_ist"] < rep_valid["reliable_act_arrival_ist"].shift(1)
    )
    rep_after_next_act_mask = same_prev_r & (
        rep_valid["reported_at_ist"].shift(1) > rep_valid["reliable_act_arrival_ist"]
    )

    valid_only["flag_non_monotonic_actual_arrival"] = False
    valid_only.loc[rep_valid.index[non_mono_act_mask], "flag_non_monotonic_actual_arrival"] = True

    valid_only["flag_report_after_next_stop_arrival"] = False
    # Flag the earlier stop whose reported_at fired AFTER the next stop's actual arrival
    for idx in rep_valid.index[non_mono_act_mask]:
        pos = rep_valid.index.get_loc(idx)
        prev_r = rep_valid.iloc[pos - 1]
        cur_r = rep_valid.iloc[pos]
        diff_min = (cur_r["reliable_act_arrival_ist"] - prev_r["reliable_act_arrival_ist"]).total_seconds() / 60.0
        chronology_records.append(
            {
                "train_no": cur_r["train_no"],
                "date": cur_r["date"],
                "issue_type": "non_monotonic_actual_arrival",
                "from_seq": int(prev_r["reconstructed_seq"]),
                "from_station_code": prev_r["station_code"],
                "to_seq": int(cur_r["reconstructed_seq"]),
                "to_station_code": cur_r["station_code"],
                "from_timestamp_ist": str(prev_r["reliable_act_arrival_ist"]),
                "to_timestamp_ist": str(cur_r["reliable_act_arrival_ist"]),
                "delta_min": round(float(diff_min), 3),
            }
        )

    for idx in rep_valid.index[rep_after_next_act_mask]:
        pos = rep_valid.index.get_loc(idx)
        prev_idx = rep_valid.index[pos - 1]
        prev_r = rep_valid.iloc[pos - 1]
        cur_r = rep_valid.iloc[pos]
        valid_only.loc[prev_idx, "flag_report_after_next_stop_arrival"] = True
        diff_min = (prev_r["reported_at_ist"] - cur_r["reliable_act_arrival_ist"]).total_seconds() / 60.0
        chronology_records.append(
            {
                "train_no": cur_r["train_no"],
                "date": cur_r["date"],
                "issue_type": "report_after_next_stop_arrival",
                "from_seq": int(prev_r["reconstructed_seq"]),
                "from_station_code": prev_r["station_code"],
                "to_seq": int(cur_r["reconstructed_seq"]),
                "to_station_code": cur_r["station_code"],
                "from_timestamp_ist": str(prev_r["reported_at_ist"]),
                "to_timestamp_ist": str(cur_r["reliable_act_arrival_ist"]),
                "delta_min": round(float(diff_min), 3),
            }
        )

    # 3. Point-level reported_at < act_arrival anomalies
    for _, cur_r in valid_only.loc[valid_only["flag_report_before_act_arrival"]].iterrows():
        diff_min = (cur_r["reported_at_ist"] - cur_r["act_arrival_ist"]).total_seconds() / 60.0
        chronology_records.append(
            {
                "train_no": cur_r["train_no"],
                "date": cur_r["date"],
                "issue_type": "report_before_act_arrival",
                "from_seq": int(cur_r["reconstructed_seq"]),
                "from_station_code": cur_r["station_code"],
                "to_seq": int(cur_r["reconstructed_seq"]),
                "to_station_code": cur_r["station_code"],
                "from_timestamp_ist": str(cur_r["reported_at_ist"]),
                "to_timestamp_ist": str(cur_r["act_arrival_ist"]),
                "delta_min": round(float(diff_min), 3),
            }
        )

    # 4. Distance non-monotonicity (> 1 km drop along reconstructed_seq)
    dist_valid = valid_only.loc[valid_only["distance_km"].notna()].copy()
    same_prev_d = (dist_valid["train_no"] == dist_valid["train_no"].shift(1)) & (
        dist_valid["date"] == dist_valid["date"].shift(1)
    )
    non_mono_dist_mask = same_prev_d & (dist_valid["distance_km"] < dist_valid["distance_km"].shift(1) - 1.0)
    valid_only["flag_non_monotonic_distance"] = False
    valid_only.loc[dist_valid.index[non_mono_dist_mask], "flag_non_monotonic_distance"] = True
    for idx in dist_valid.index[non_mono_dist_mask]:
        pos = dist_valid.index.get_loc(idx)
        prev_r = dist_valid.iloc[pos - 1]
        cur_r = dist_valid.iloc[pos]
        chronology_records.append(
            {
                "train_no": cur_r["train_no"],
                "date": cur_r["date"],
                "issue_type": "non_monotonic_distance_km",
                "from_seq": int(prev_r["reconstructed_seq"]),
                "from_station_code": prev_r["station_code"],
                "to_seq": int(cur_r["reconstructed_seq"]),
                "to_station_code": cur_r["station_code"],
                "from_timestamp_ist": f"{prev_r['distance_km']:.3f} km",
                "to_timestamp_ist": f"{cur_r['distance_km']:.3f} km",
                "delta_min": round(float(cur_r["distance_km"] - prev_r["distance_km"]), 3),
            }
        )

    # Merge route-context and chronology flags back onto df
    context_cols = [
        "prev_route_station_code",
        "prev_route_station_zone",
        "next_route_station_code",
        "next_route_station_zone",
        "next_nr_station_code",
        "non_nr_stops_to_next_nr",
        "flag_non_monotonic_scheduled_arrival",
        "flag_non_monotonic_actual_arrival",
        "flag_report_after_next_stop_arrival",
        "flag_non_monotonic_distance",
    ]
    for col in context_cols:
        if col.startswith("flag_"):
            df[col] = False
        elif col == "non_nr_stops_to_next_nr":
            df[col] = pd.Series(pd.NA, index=df.index, dtype="Int64")
        else:
            df[col] = pd.Series(pd.NA, index=df.index, dtype="string")
        df.loc[valid_only.index, col] = valid_only[col]

    df = df.merge(run_totals.reset_index(), on=["train_no", "date"], how="left")

    # Assemble human-readable semicolon-delimited dq_flags column
    flag_specs = [
        ("flag_missing_seq", "missing_seq"),
        ("flag_missing_distance_km", "missing_distance_km"),
        ("flag_unknown_station_zone", "unknown_station_zone"),
        ("flag_unreported_apparent_actual", "unreported_apparent_actual"),
        ("flag_report_before_act_arrival", "report_before_act_arrival"),
        ("flag_report_before_act_departure", "report_before_act_departure"),
        ("flag_act_dep_before_act_arr", "act_dep_before_act_arr"),
        ("flag_sch_dep_before_sch_arr", "sch_dep_before_sch_arr"),
        ("flag_non_monotonic_scheduled_arrival", "non_monotonic_scheduled_arrival"),
        ("flag_non_monotonic_actual_arrival", "non_monotonic_actual_arrival"),
        ("flag_report_after_next_stop_arrival", "report_after_next_stop_arrival"),
        ("flag_non_monotonic_distance", "non_monotonic_distance"),
        ("flag_extreme_early_lt_minus30", "extreme_early_lt_minus30"),
        ("flag_extreme_delay_gt_720", "extreme_delay_gt_720"),
    ]

    # Build dq_flags efficiently
    flag_lists: list[list[str]] = [[] for _ in range(len(df))]
    for i, extra in enumerate(df["dup_resolution_flags"].tolist()):
        if extra:
            flag_lists[i].extend(extra)
    for col, tag in flag_specs:
        arr = df[col].fillna(False).to_numpy()
        for i in np.flatnonzero(arr):
            flag_lists[int(i)].append(tag)

    df["dq_flags"] = pd.Series(
        [";".join(fl) if fl else "" for fl in flag_lists], index=df.index, dtype="string"
    )
    df["has_any_dq_flag"] = df["dq_flags"] != ""

    # Midnight crossing counts
    jdate_dt = pd.to_datetime(df["date"], format="%Y-%m-%d", errors="coerce")
    sch_day_offset = (df["sch_arrival_ist"].dt.tz_localize(None).dt.normalize() - jdate_dt).dt.days
    act_day_offset = (df["reliable_act_arrival_ist"].dt.tz_localize(None).dt.normalize() - jdate_dt).dt.days
    sch_crosses_midnight_runs = int(
        df.loc[sch_day_offset > 0].groupby(["train_no", "date"]).ngroups
    )
    act_crosses_midnight_runs = int(
        df.loc[act_day_offset > 0].groupby(["train_no", "date"]).ngroups
    )

    chronology_df = pd.DataFrame(chronology_records)
    if chronology_df.empty:
        chronology_df = pd.DataFrame(
            columns=[
                "train_no", "date", "issue_type", "from_seq", "from_station_code",
                "to_seq", "to_station_code", "from_timestamp_ist", "to_timestamp_ist", "delta_min",
            ]
        )

    chron_summary = {
        "total_issue_events": int(len(chronology_df)),
        "by_issue_type_events": chronology_df["issue_type"].value_counts().to_dict(),
        "by_issue_type_journeys": {
            itype: int(g.groupby(["train_no", "date"]).ngroups)
            for itype, g in chronology_df.groupby("issue_type")
        } if len(chronology_df) else {},
        "distinct_journeys_with_any_chronology_issue": int(
            chronology_df.groupby(["train_no", "date"]).ngroups
        ) if len(chronology_df) else 0,
        "distinct_journeys_with_hard_order_error": int(
            chronology_df.loc[
                chronology_df["issue_type"].isin(
                    ["non_monotonic_scheduled_arrival", "non_monotonic_actual_arrival", "report_before_act_arrival", "non_monotonic_distance_km"]
                )
            ].groupby(["train_no", "date"]).ngroups
        ) if len(chronology_df) else 0,
        "journeys_spanning_midnight_scheduled": sch_crosses_midnight_runs,
        "journeys_spanning_midnight_reliable_actual": act_crosses_midnight_runs,
        "sch_day_offset_distribution": {str(int(k)): int(v) for k, v in sch_day_offset.dropna().value_counts().sort_index().items()},
        "reliable_act_day_offset_distribution": {str(int(k)): int(v) for k, v in act_day_offset.dropna().value_counts().sort_index().items()},
    }

    df = df.drop(columns=["_sort_sch", "_sort_is_uncertain", "dup_resolution_flags"])
    return df, chronology_df, chron_summary


