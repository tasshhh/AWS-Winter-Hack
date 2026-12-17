"""Standalone Independent Validator for Complete Stage 2 Outputs (2A, 2B, 2C).

CRITICAL ISOLATION GUARANTEE:
  - Must NEVER import ``stage2c_temporal_split.py`` or any split-assignment helper.
  - Reads Stage 1, Stage 2A, Stage 2B, and the target splits directory directly from disk.
  - Takes ``--splits-dir`` so it validates temporary staged files before publication AND
    final published files under ``data/v2/stage2/splits/`` afterwards.
  - All checks use explicit ``if not ...: raise ValueError(...)`` so they still run under
    ``python -O``.

Usage:
    py scripts/v2/validate_stage2.py --splits-dir data/v2/stage2/splits
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
V2_ROOT = REPO_ROOT / "data" / "v2"
STAGE1_SUMS_PATH = V2_ROOT / "metadata" / "SHA256SUMS.stage1"
STAGE1_ROUTES_PATH = V2_ROOT / "stage1" / "routes_reconstructed.parquet"

STAGE2_META_DIR = V2_ROOT / "metadata" / "stage2"
STAGE2A_SUMS_PATH = STAGE2_META_DIR / "SHA256SUMS.stage2a"
STAGE2B_SUMS_PATH = STAGE2_META_DIR / "SHA256SUMS.stage2b"

STAGE2A_ELIG_DIR = V2_ROOT / "stage2" / "eligibility"
STAGE2B_SAMPLES_DIR = V2_ROOT / "stage2" / "samples"
DEFAULT_SPLITS_DIR = V2_ROOT / "stage2" / "splits"

B1_IST = pd.Timestamp("2026-01-01 00:00:00", tz="Asia/Kolkata")
B2_IST = pd.Timestamp("2026-01-16 00:00:00", tz="Asia/Kolkata")

EXPECTED_CONTEXT_ALLOWLIST = [
    "sample_id",
    "journey_id",
    "trigger_id",
    "destination_event_id",
    "train_no",
    "journey_date",
    "train_type",
    "current_station_code",
    "destination_station_code",
    "current_zone",
    "destination_zone",
    "current_original_seq",
    "destination_original_seq",
    "prediction_timestamp_ist",
    "current_scheduled_arrival_ist",
    "current_actual_arrival_ist",
    "destination_scheduled_arrival_ist",
    "current_delay_min",
    "reporting_latency_min",
    "scheduled_remaining_min",
    "scheduled_segment_duration_min",
]

EXPECTED_TARGETS_ALLOWLIST = [
    "sample_id",
    "destination_event_id",
    "destination_actual_arrival_ist",
    "destination_reported_at_ist",
    "target_arrival_delay_min",
    "target_delay_change_min",
    "actual_remaining_min",
]

FORBIDDEN_CONTEXT_SUBSTRINGS_OR_NAMES = {
    "departed",
    "act_departure",
    "act_departure_date",
    "act_departure_ist",
    "reliable_act_departure_ist",
    "delay_departure_min",
    "calc_departure_delay_min",
    "origin_departure_status",
    "destination_actual_arrival_ist",
    "destination_reported_at_ist",
    "target_arrival_delay_min",
    "target_delay_change_min",
    "actual_remaining_min",
    "actual_dwell_min",
    "realised_segment_duration_min",
    "dq_flags",
    "current_dq_flags",
    "destination_dq_flags",
    "platform",
    "lat",
    "lng",
    "stale",
    "stale_witness_obs_id",
    "stale_witness_count",
}

SPLIT_NAMES = ["train", "validation", "test", "boundary_quarantine"]
IDENTITY_ATOL = 1e-8


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_utf8(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def verify_checksum_manifest_with_crlf_diag(manifest_path: Path, base_dir: Path) -> dict[str, Any]:
    """Verify every hash strictly on raw bytes; if a script mismatches, diagnose CRLF vs LF in memory only."""
    require(manifest_path.exists(), f"Checksum manifest missing: {manifest_path}")
    verified: dict[str, dict[str, Any]] = {}
    failures: list[dict[str, Any]] = []

    for raw_line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        require(len(parts) == 2, f"Malformed line in {manifest_path}: {raw_line!r}")
        expected_sha, rel_path = parts[0].lower(), parts[1]
        target = base_dir / rel_path
        if not target.exists():
            failures.append({"path": rel_path, "reason": "MISSING", "expected": expected_sha, "actual": None})
            continue
        raw = target.read_bytes()
        actual_sha = sha256_bytes(raw)
        if actual_sha != expected_sha:
            diag: dict[str, Any] = {
                "path": rel_path,
                "reason": "HASH_MISMATCH",
                "expected": expected_sha,
                "actual": actual_sha,
            }
            if target.suffix.lower() in {".py", ".md", ".json", ".txt"}:
                lf_sha = sha256_bytes(raw.replace(b"\r\n", b"\n"))
                crlf_sha = sha256_bytes(raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
                diag["crlf_vs_lf_explains_mismatch"] = (lf_sha == expected_sha) or (crlf_sha == expected_sha)
                diag["in_memory_lf_sha256"] = lf_sha
                diag["in_memory_crlf_sha256"] = crlf_sha
            failures.append(diag)
        else:
            verified[rel_path] = {"bytes": len(raw), "sha256": actual_sha}

    if failures:
        raise ValueError(
            f"Upstream manifest verification FAILED for {manifest_path}: {json.dumps(failures[:5], indent=2)}"
        )

    return {
        "manifest": manifest_path.relative_to(REPO_ROOT).as_posix(),
        "files_verified": len(verified),
        "passed": True,
    }


def _check_tz_kolkata(series: pd.Series, name: str) -> None:
    tz = getattr(series.dt, "tz", None)
    require(tz is not None and str(tz) == "Asia/Kolkata", f"Timestamp column {name} is missing Asia/Kolkata tz (got {tz})")
    require(not bool(series.isna().any()), f"Timestamp column {name} contains nulls")


def check_context_allowlist_and_policy(
    ctx: pd.DataFrame,
    tgt: pd.DataFrame,
    rc: pd.DataFrame,
    aud: pd.DataFrame,
    column_policy: dict[str, Any],
) -> None:
    """Reject any schema drift, forbidden columns in context, or unapproved route roles."""
    forbidden_found = [c for c in ctx.columns if c in FORBIDDEN_CONTEXT_SUBSTRINGS_OR_NAMES]
    require(not forbidden_found, f"Forbidden column(s) found in prediction_context: {forbidden_found}")
    require(list(ctx.columns) == EXPECTED_CONTEXT_ALLOWLIST, f"prediction_context allowlist mismatch: {list(ctx.columns)}")
    require(list(tgt.columns) == EXPECTED_TARGETS_ALLOWLIST, f"prediction_targets allowlist mismatch: {list(tgt.columns)}")

    valid_roles = set(column_policy["valid_roles"])
    for tname, df in [
        ("prediction_context.parquet", ctx),
        ("prediction_targets.parquet", tgt),
        ("route_context.parquet", rc),
        ("prediction_audit.parquet", aud),
    ]:
        require(tname in column_policy["tables"], f"{tname} missing from column_policy.json")
        t_pol = column_policy["tables"][tname]
        require(set(t_pol.keys()) == set(df.columns), f"column_policy key mismatch for {tname}")
        require(set(t_pol.values()).issubset(valid_roles), f"Invalid role in column_policy for {tname}")

    # Route columns must remain outside approved model inputs
    rc_roles = column_policy["tables"]["route_context.parquet"]
    for col, role in rc_roles.items():
        if col != "sample_id":
            require(
                role in {"route_availability_validation_required", "audit_only", "prohibited_model_input"},
                f"route_context column {col} improperly approved as {role}",
            )


def check_sample_manifest_and_boundaries(
    sample_manifest: pd.DataFrame,
    journey_manifest: pd.DataFrame,
    train_ids: pd.DataFrame,
    val_ids: pd.DataFrame,
    test_ids: pd.DataFrame,
    bq_df: pd.DataFrame,
    ctx: pd.DataFrame,
    tgt: pd.DataFrame,
    check_full_range_unclipped: bool = True,
) -> dict[str, Any]:
    """Independently check split uniqueness, 6 pairwise disjointness intersections, and timestamp bounds."""
    # Unique sample IDs across split manifest & exact reconstruction of Stage 2B
    require(sample_manifest["sample_id"].is_unique, "Duplicated sample_id detected in sample_split_manifest")
    require(not bool(sample_manifest[["sample_id", "journey_id", "trigger_id", "destination_event_id", "split"]].isna().any().any()),
            "Missing keys or split in sample_split_manifest")
    require(journey_manifest["journey_id"].is_unique, "Duplicated journey_id in journey_split_manifest")

    # Every journey must map to exactly one split in sample_split_manifest
    j_splits = sample_manifest.groupby("journey_id", sort=False)["split"].nunique()
    bad_j = j_splits[j_splits > 1]
    require(len(bad_j) == 0, f"Journey assigned to multiple splits: {bad_j.index.tolist()[:5]}")

    # Check the four individual ID/quarantine files reconstruct Stage 2B exactly
    id_sets_by_split = {
        "train": set(train_ids["sample_id"].tolist()),
        "validation": set(val_ids["sample_id"].tolist()),
        "test": set(test_ids["sample_id"].tolist()),
        "boundary_quarantine": set(bq_df["sample_id"].tolist()),
    }
    require(train_ids["sample_id"].is_unique, "Duplicated sample_id in train_sample_ids")
    require(val_ids["sample_id"].is_unique, "Duplicated sample_id in validation_sample_ids")
    require(test_ids["sample_id"].is_unique, "Duplicated sample_id in test_sample_ids")
    require(bq_df["sample_id"].is_unique, "Duplicated sample_id in boundary_quarantine")

    stage2b_ids = set(ctx["sample_id"].tolist())
    union_ids = set().union(*id_sets_by_split.values())
    require(union_ids == stage2b_ids, f"Union of 4 split ID sets != Stage 2B (diff={len(union_ids ^ stage2b_ids)})")
    require(
        sum(len(s) for s in id_sets_by_split.values()) == len(stage2b_ids),
        "Sum of 4 split ID counts != Stage 2B sample count (overlap exists)",
    )

    for sp in SPLIT_NAMES:
        m_ids = set(sample_manifest.loc[sample_manifest["split"] == sp, "sample_id"].tolist())
        require(m_ids == id_sets_by_split[sp], f"Split file for {sp} does not match sample_split_manifest")

    # Join sample_manifest with source Stage 2B timestamps independently
    src = ctx[
        [
            "sample_id",
            "journey_id",
            "trigger_id",
            "destination_event_id",
            "current_actual_arrival_ist",
            "current_scheduled_arrival_ist",
            "prediction_timestamp_ist",
            "destination_scheduled_arrival_ist",
            "current_delay_min",
            "scheduled_remaining_min",
        ]
    ].merge(
        tgt[
            [
                "sample_id",
                "destination_event_id",
                "destination_actual_arrival_ist",
                "destination_reported_at_ist",
                "target_arrival_delay_min",
                "target_delay_change_min",
                "actual_remaining_min",
            ]
        ],
        on="sample_id",
        suffixes=("", "_tgt"),
        validate="one_to_one",
    )
    require(bool((src["destination_event_id"] == src["destination_event_id_tgt"]).all()), "destination_event_id mismatch")

    joined = src.merge(
        sample_manifest[["sample_id", "journey_id", "trigger_id", "destination_event_id", "split"]],
        on="sample_id",
        suffixes=("", "_man"),
        validate="one_to_one",
    )
    require(len(joined) == len(ctx), "sample_split_manifest join size mismatch")
    require(bool((joined["journey_id"] == joined["journey_id_man"]).all()), "journey_id mismatch vs manifest")
    require(bool((joined["trigger_id"] == joined["trigger_id_man"]).all()), "trigger_id mismatch vs manifest")
    require(bool((joined["destination_event_id"] == joined["destination_event_id_man"]).all()), "destination_event_id mismatch vs manifest")

    # Check all 6 pairwise intersections across sample_id, journey_id, trigger_id, destination_event_id
    pairwise_overlaps: dict[str, dict[str, int]] = {}
    split_entity_sets: dict[str, dict[str, set[str]]] = {}
    for sp in SPLIT_NAMES:
        sub = joined.loc[joined["split"] == sp]
        split_entity_sets[sp] = {
            "sample_id": set(sub["sample_id"].tolist()),
            "journey_id": set(sub["journey_id"].tolist()),
            "trigger_id": set(sub["trigger_id"].tolist()),
            "destination_event_id": set(sub["destination_event_id"].tolist()),
        }

    for sp1, sp2 in itertools.combinations(SPLIT_NAMES, 2):
        key = f"{sp1}__vs__{sp2}"
        ov: dict[str, int] = {}
        for col in ["sample_id", "journey_id", "trigger_id", "destination_event_id"]:
            cnt = len(split_entity_sets[sp1][col] & split_entity_sets[sp2][col])
            ov[col] = cnt
            require(cnt == 0, f"Non-empty intersection for {key} on {col}: {cnt}")
        pairwise_overlaps[key] = ov

    # Independent boundary & extrema checks directly from source timestamps
    tr_sub = joined.loc[joined["split"] == "train"]
    va_sub = joined.loc[joined["split"] == "validation"]
    te_sub = joined.loc[joined["split"] == "test"]
    bq_sub = joined.loc[joined["split"] == "boundary_quarantine"]

    require(bool((tr_sub["destination_reported_at_ist"] < B1_IST).all()), "Train label >= B1 detected")
    require(bool((va_sub["prediction_timestamp_ist"] >= B1_IST).all()), "Validation prediction < B1 detected")
    require(bool((va_sub["destination_reported_at_ist"] < B2_IST).all()), "Validation label >= B2 detected")
    require(bool((te_sub["prediction_timestamp_ist"] >= B2_IST).all()), "Test prediction < B2 detected")

    # Independent recomputation of journey extrema & split membership directly from Stage 2B
    j_recomp = joined.groupby("journey_id", sort=True).agg(
        first_t=("prediction_timestamp_ist", "min"),
        last_t=("destination_reported_at_ist", "max"),
        sample_count=("sample_id", "size"),
        destination_count=("destination_event_id", "nunique"),
        assigned_split=("split", "first"),
    ).reset_index()
    require(bool((j_recomp["first_t"] < j_recomp["last_t"]).all()), "Journey with first_t >= last_t")

    # Verify every quarantined journey genuinely straddles B1 or B2
    bq_j = j_recomp.loc[j_recomp["assigned_split"] == "boundary_quarantine"]
    straddles_b1 = (bq_j["first_t"] < B1_IST) & (bq_j["last_t"] >= B1_IST)
    straddles_b2 = (bq_j["first_t"] < B2_IST) & (bq_j["last_t"] >= B2_IST)
    require(bool((straddles_b1 | straddles_b2).all()), "Quarantined journey does not straddle B1 or B2")

    # Independently verify journey_split_manifest matches recomputed extrema
    jm_cmp = journey_manifest.merge(j_recomp, on="journey_id", suffixes=("_man", "_rec"), validate="one_to_one")
    require(len(jm_cmp) == len(j_recomp), "journey_split_manifest journey count mismatch")
    require(bool((jm_cmp["first_t_man"] == jm_cmp["first_t_rec"]).all()), "journey_split_manifest first_t mismatch")
    require(bool((jm_cmp["last_t_man"] == jm_cmp["last_t_rec"]).all()), "journey_split_manifest last_t mismatch")
    require(bool((jm_cmp["sample_count_man"] == jm_cmp["sample_count_rec"]).all()), "journey_split_manifest sample_count mismatch")
    require(bool((jm_cmp["destination_count_man"] == jm_cmp["destination_count_rec"]).all()), "journey_split_manifest destination_count mismatch")
    require(bool((jm_cmp["split"] == jm_cmp["assigned_split"]).all()), "journey_split_manifest split mismatch")

    # Check strict time ordering & signed target recomputation from source timestamps
    require(bool((joined["current_actual_arrival_ist"] <= joined["prediction_timestamp_ist"]).all()), "x.a <= x.t violated")
    require(bool((joined["prediction_timestamp_ist"] < joined["destination_actual_arrival_ist"]).all()), "x.t < y.a violated")
    require(bool((joined["destination_actual_arrival_ist"] <= joined["destination_reported_at_ist"]).all()), "y.a <= y.t violated")

    recomp_curr = (joined["current_actual_arrival_ist"] - joined["current_scheduled_arrival_ist"]).dt.total_seconds() / 60.0
    recomp_targ = (joined["destination_actual_arrival_ist"] - joined["destination_scheduled_arrival_ist"]).dt.total_seconds() / 60.0
    recomp_chg = recomp_targ - recomp_curr
    recomp_srem = (joined["destination_scheduled_arrival_ist"] - joined["prediction_timestamp_ist"]).dt.total_seconds() / 60.0
    recomp_arem = (joined["destination_actual_arrival_ist"] - joined["prediction_timestamp_ist"]).dt.total_seconds() / 60.0

    require(bool(np.allclose(recomp_curr, joined["current_delay_min"], rtol=0.0, atol=IDENTITY_ATOL)), "current_delay_min mismatch vs timestamps")
    require(bool(np.allclose(recomp_targ, joined["target_arrival_delay_min"], rtol=0.0, atol=IDENTITY_ATOL)), "target_arrival_delay_min corrupted vs timestamps")
    require(bool(np.allclose(recomp_chg, joined["target_delay_change_min"], rtol=0.0, atol=IDENTITY_ATOL)), "target_delay_change_min mismatch vs timestamps")
    require(bool(np.allclose(recomp_srem, joined["scheduled_remaining_min"], rtol=0.0, atol=IDENTITY_ATOL)), "scheduled_remaining_min mismatch vs timestamps")
    require(bool(np.allclose(recomp_arem, joined["actual_remaining_min"], rtol=0.0, atol=IDENTITY_ATOL)), "actual_remaining_min mismatch vs timestamps")
    require(bool(np.allclose(joined["current_delay_min"] + joined["target_delay_change_min"], joined["target_arrival_delay_min"], rtol=0.0, atol=IDENTITY_ATOL)), "Identity 1 failed")
    require(bool(np.allclose(joined["scheduled_remaining_min"] + joined["target_arrival_delay_min"], joined["actual_remaining_min"], rtol=0.0, atol=IDENTITY_ATOL)), "Identity 2 failed")
    # Confirm no target clipping on full corpus (negative and >12h targets remain intact)
    if check_full_range_unclipped:
        require(bool((joined["target_arrival_delay_min"] < 0).any()), "No negative target delays — unexpected clipping")
        require(bool((joined["target_arrival_delay_min"] > 720).any()), "No severe >720m target delays — unexpected clipping")

    source_extrema = {}
    for sp, sub in [("train", tr_sub), ("validation", va_sub), ("test", te_sub), ("boundary_quarantine", bq_sub)]:
        source_extrema[sp] = {
            "samples": int(len(sub)),
            "journeys": int(sub["journey_id"].nunique()),
            "min_prediction_timestamp_ist": str(sub["prediction_timestamp_ist"].min()),
            "max_prediction_timestamp_ist": str(sub["prediction_timestamp_ist"].max()),
            "min_destination_reported_at_ist": str(sub["destination_reported_at_ist"].min()),
            "max_destination_reported_at_ist": str(sub["destination_reported_at_ist"].max()),
        }

    return {
        "pairwise_overlaps": pairwise_overlaps,
        "source_extrema": source_extrema,
    }


def validate_key_conversion_and_upstream_membership(
    ctx: pd.DataFrame,
    tgt: pd.DataFrame,
    rc: pd.DataFrame,
    aud: pd.DataFrame,
    km: pd.DataFrame,
    pt: pd.DataFrame,
    rej: pd.DataFrame,
    obs_2a: pd.DataFrame,
    x_2a: pd.DataFrame,
    y_2a: pd.DataFrame,
    R: pd.DataFrame,
) -> dict[str, Any]:
    """Independently re-execute Step 1a key conversion, 2A pair re-enumeration, and min-downstream-t staleness."""
    # 1a.1 Match every 2A observation to key_map by (train_no, date, raw_csv_row_index)
    join_keys = ["train_no", "date", "raw_csv_row_index"]
    obs_2a = obs_2a.copy()
    obs_2a["train_no"] = obs_2a["train_no"].astype(str)
    obs_2a["date"] = obs_2a["date"].astype(str)
    km = km.copy()
    km["train_no"] = km["train_no"].astype(str)
    km["date"] = km["date"].astype(str)

    m = obs_2a.merge(km, on=join_keys, how="inner", suffixes=("_2a", "_km"), validate="one_to_one")
    require(len(m) == len(obs_2a) == len(km), f"Key map 1:1 join failed: {len(m)} vs {len(obs_2a)} vs {len(km)}")
    require(bool((m["station_code_2a"] == m["station_code_km"]).all()), "station_code mismatch in key_map")
    seq_eq = (m["original_seq_2a"].isna() & m["original_seq_km"].isna()) | (m["original_seq_2a"] == m["original_seq_km"])
    require(bool(seq_eq.all()), "original_seq mismatch in key_map")
    require(bool((m["obs_id"] == m["stage2a_obs_id"]).all()), "stage2a_obs_id != obs_id")
    expected_legacy_jid = m["train_no"] + "_" + m["date"]
    require(bool((m["stage2a_journey_id"] == expected_legacy_jid).all()), "stage2a_journey_id != train_no + '_' + date")

    # 1a.2 Independently reconstruct canonical journey_id & observation_id
    recomp_jid = m["train_no"] + "|" + m["date"]
    seq_non_null = m["original_seq_2a"].dropna()
    require(bool(((seq_non_null % 1) == 0).all()), "Non-integral original_seq in 2A")
    seq_str = m["original_seq_2a"].map(lambda v: "NA" if pd.isna(v) else str(int(v)))
    recomp_oid = recomp_jid + "|" + m["station_code_2a"].astype(str) + "|" + seq_str
    require(bool((m["journey_id_km"] == recomp_jid).all()), "Canonical journey_id mismatch vs reconstruction")
    require(bool((m["observation_id"] == recomp_oid).all()), "Canonical observation_id mismatch vs reconstruction")
    require(m["observation_id"].is_unique, "Canonical observation_id not unique")
    jid_bijection = m[["stage2a_journey_id", "journey_id_km"]].drop_duplicates()
    require(
        len(jid_bijection) == m["journey_id_km"].nunique() == m["stage2a_journey_id"].nunique(),
        "Legacy and canonical journey_id do not form a bijection",
    )

    # 1a.3 Map trigger_id and destination_event_id separately; verify SHA-256 sample_id; re-enumerate pairs from 2A
    obs_id_to_canon = m.set_index("obs_id")["observation_id"].to_dict()
    x_canon_set = {obs_id_to_canon[int(v)] for v in x_2a["obs_id"].tolist()}
    y_canon_set = {obs_id_to_canon[int(v)] for v in y_2a["obs_id"].tolist()}

    require(set(ctx["trigger_id"].tolist()).issubset(x_canon_set), "trigger_id outside approved 2A triggers")
    require(set(ctx["destination_event_id"].tolist()).issubset(y_canon_set), "destination_event_id outside approved 2A destinations")

    recomp_sids = [
        sha256_utf8(f"{tr}->{de}")
        for tr, de in zip(ctx["trigger_id"].tolist(), ctx["destination_event_id"].tolist())
    ]
    require(recomp_sids == ctx["sample_id"].tolist(), "sample_id SHA-256 mismatch in prediction_context")

    # Independently re-enumerate downstream pairs from 2A X and Y
    x_enum = x_2a[["obs_id", "journey_id", "reconstructed_seq", "reported_at_ist"]].copy()
    x_enum["trigger_id"] = x_enum["obs_id"].map(obs_id_to_canon)
    y_enum = y_2a[["obs_id", "journey_id", "reconstructed_seq", "reliable_act_arrival_ist", "reported_at_ist"]].copy()
    y_enum["destination_event_id"] = y_enum["obs_id"].map(obs_id_to_canon)

    enum_pairs = x_enum.merge(y_enum, on="journey_id", suffixes=("_x", "_y"))
    enum_pairs = enum_pairs.loc[enum_pairs["reconstructed_seq_x"] < enum_pairs["reconstructed_seq_y"]].copy()
    enum_pairs["sample_id"] = [
        sha256_utf8(f"{tr}->{de}")
        for tr, de in zip(enum_pairs["trigger_id"].tolist(), enum_pairs["destination_event_id"].tolist())
    ]
    enum_rej = enum_pairs.loc[enum_pairs["reliable_act_arrival_ist"] <= enum_pairs["reported_at_ist_x"]]
    enum_acc = enum_pairs.loc[enum_pairs["reliable_act_arrival_ist"] > enum_pairs["reported_at_ist_x"]]

    require(set(enum_acc["sample_id"]) == set(ctx["sample_id"]), "Re-enumerated accepted pairs != Stage 2B prediction_context")
    require(set(enum_rej["sample_id"]) == set(rej["sample_id"]), "Re-enumerated rejected pairs != Stage 2B rejected_time_pairs")

    # Also verify timestamps match on both accepted and rejected sets
    acc_ts = enum_acc[["sample_id", "reported_at_ist_x", "reliable_act_arrival_ist"]].merge(
        ctx[["sample_id", "prediction_timestamp_ist"]].merge(
            tgt[["sample_id", "destination_actual_arrival_ist"]], on="sample_id", validate="one_to_one"
        ),
        on="sample_id",
        validate="one_to_one",
    )
    require(bool((acc_ts["reported_at_ist_x"] == acc_ts["prediction_timestamp_ist"]).all()), "Accepted pair prediction_timestamp_ist mismatch vs 2A")
    require(bool((acc_ts["reliable_act_arrival_ist"] == acc_ts["destination_actual_arrival_ist"]).all()), "Accepted pair destination_actual_arrival_ist mismatch vs 2A")

    rej_ts = enum_rej[["sample_id", "reported_at_ist_x", "reliable_act_arrival_ist"]].merge(
        rej[["sample_id", "prediction_timestamp_ist", "destination_actual_arrival_ist"]],
        on="sample_id",
        validate="one_to_one",
    )
    require(bool((rej_ts["reported_at_ist_x"] == rej_ts["prediction_timestamp_ist"]).all()), "Rejected pair prediction_timestamp_ist mismatch vs 2A")
    require(bool((rej_ts["reliable_act_arrival_ist"] == rej_ts["destination_actual_arrival_ist"]).all()), "Rejected pair destination_actual_arrival_ist mismatch vs 2A")

    # 1a.4 Zero stale triggers; count destinations that were stale as triggers
    stale_canon_set = set(m.loc[m["stale"], "observation_id"].tolist())
    require(set(ctx["trigger_id"]).isdisjoint(stale_canon_set), "Stale trigger found in accepted samples!")
    stale_as_dest_count = int(ctx["destination_event_id"].isin(stale_canon_set).sum())
    require(stale_as_dest_count == int(aud["destination_was_stale_trigger"].sum()), "audit destination_was_stale_trigger mismatch")

    # 1a.5 Pass-through audit checks
    require(pt["observation_id"].is_unique, "Duplicate observation_id in pass_through_audit")
    pt_ids = set(pt["observation_id"].tolist())
    require(pt_ids.isdisjoint(x_canon_set) and pt_ids.isdisjoint(y_canon_set), "Pass-through candidate found in primary X or Y")
    unk_zone_paths = int((~rc["zone_path_complete"]).sum())

    # 6. Independent stale recomputation using suffix minimum of qualifying downstream report time in full all-zone Stage 1 R!
    R_full = R.copy()
    R_full["train_no"] = R_full["train_no"].astype(str)
    R_full["date"] = R_full["date"].astype(str)
    R_full["journey_id"] = R_full["train_no"] + "|" + R_full["date"]
    r_valid = R_full.loc[R_full["reconstructed_seq"].notna()].sort_values(["journey_id", "reconstructed_seq"]).copy()

    # Qualifying downstream report: reported == 1, reliable_act_arrival_ist present, reported_at_ist present, a <= t
    qual_mask = (
        (r_valid["reported"] == 1)
        & r_valid["reliable_act_arrival_ist"].notna()
        & r_valid["reported_at_ist"].notna()
        & (r_valid["reliable_act_arrival_ist"] <= r_valid["reported_at_ist"])
    )
    r_valid["qual_t"] = r_valid["reported_at_ist"].where(qual_mask, pd.NaT)

    # Compute strictly downstream minimum qualifying report time per (journey_id, reconstructed_seq) via reverse cumulative min
    min_downstream_t_map: dict[tuple[str, int], pd.Timestamp] = {}
    for jid, grp in r_valid.groupby("journey_id", sort=False):
        seqs = grp["reconstructed_seq"].to_numpy(dtype=np.int64)
        qts = grp["qual_t"].tolist()
        running_min: pd.Timestamp = pd.NaT
        for k in range(len(seqs) - 1, -1, -1):
            min_downstream_t_map[(jid, int(seqs[k]))] = running_min
            cur_qt = qts[k]
            if pd.notna(cur_qt):
                if pd.isna(running_min) or cur_qt < running_min:
                    running_min = cur_qt

    # Check every trigger in ctx: must NOT have min_downstream_t <= prediction_timestamp_ist
    trig_check = ctx[["sample_id", "journey_id", "prediction_timestamp_ist"]].merge(
        rc[["sample_id", "current_reconstructed_seq", "destination_reconstructed_seq"]],
        on="sample_id",
        validate="one_to_one",
    )
    require(bool((trig_check["current_reconstructed_seq"] < trig_check["destination_reconstructed_seq"]).all()), "x.i < y.i failed")

    distinct_trigs = trig_check[["journey_id", "current_reconstructed_seq", "prediction_timestamp_ist"]].drop_duplicates()
    stale_violations = 0
    for jid, seq_i, pred_t in zip(
        distinct_trigs["journey_id"].tolist(),
        distinct_trigs["current_reconstructed_seq"].tolist(),
        distinct_trigs["prediction_timestamp_ist"].tolist(),
    ):
        md_t = min_downstream_t_map.get((jid, int(seq_i)), pd.NaT)
        if pd.notna(md_t) and md_t <= pred_t:
            stale_violations += 1
    require(stale_violations == 0, f"Independent suffix-min stale check found {stale_violations} stale trigger violations!")

    return {
        "key_map_rows": int(len(km)),
        "canonical_journeys": int(m["journey_id_km"].nunique()),
        "re_enumerated_B01_pairs": int(len(enum_pairs)),
        "re_enumerated_rejected": int(len(enum_rej)),
        "re_enumerated_B02_accepted": int(len(enum_acc)),
        "stale_trigger_violations_in_X": 0,
        "independent_suffix_min_stale_violations": stale_violations,
        "samples_with_stale_destination": stale_as_dest_count,
        "pass_through_candidates": int(len(pt)),
        "pass_through_classifications": pt["classification"].value_counts().to_dict(),
        "incomplete_unknown_zone_paths": unk_zone_paths,
    }


def run_in_memory_negative_mutation_tests(
    sample_manifest: pd.DataFrame,
    journey_manifest: pd.DataFrame,
    train_ids: pd.DataFrame,
    val_ids: pd.DataFrame,
    test_ids: pd.DataFrame,
    bq_df: pd.DataFrame,
    ctx: pd.DataFrame,
    tgt: pd.DataFrame,
    rc: pd.DataFrame,
    aud: pd.DataFrame,
    column_policy: dict[str, Any],
) -> list[dict[str, Any]]:
    """Run all 5 required in-memory negative mutation tests on small copies (never modifying disk)."""
    results: list[dict[str, Any]] = []

    def _expect_fail(name: str, expected_substr: str, fn) -> None:
        try:
            fn()
        except ValueError as exc:
            msg = str(exc)
            matched = expected_substr.lower() in msg.lower()
            require(matched, f"Negative test {name} raised wrong error: {msg!r} (expected substring {expected_substr!r})")
            results.append({"test": name, "passed": True, "caught_error": msg})
            return
        raise AssertionError(f"Negative test {name} FAILED to reject corrupted copy!")

    # Use a small valid slice across all 4 splits so the mutation tests run in milliseconds
    keep_j = []
    for sp in SPLIT_NAMES:
        js = journey_manifest.loc[journey_manifest["split"] == sp, "journey_id"].head(2).tolist()
        keep_j.extend(js)
    keep_j_set = set(keep_j)

    sm = sample_manifest.loc[sample_manifest["journey_id"].isin(keep_j_set)].copy().reset_index(drop=True)
    jm = journey_manifest.loc[journey_manifest["journey_id"].isin(keep_j_set)].copy().reset_index(drop=True)
    s_set = set(sm["sample_id"].tolist())
    tr = train_ids.loc[train_ids["sample_id"].isin(s_set)].copy().reset_index(drop=True)
    va = val_ids.loc[val_ids["sample_id"].isin(s_set)].copy().reset_index(drop=True)
    te = test_ids.loc[test_ids["sample_id"].isin(s_set)].copy().reset_index(drop=True)
    bq = bq_df.loc[bq_df["sample_id"].isin(s_set)].copy().reset_index(drop=True)
    cx = ctx.loc[ctx["sample_id"].isin(s_set)].copy().reset_index(drop=True)
    tg = tgt.loc[tgt["sample_id"].isin(s_set)].copy().reset_index(drop=True)
    r_sub = rc.loc[rc["sample_id"].isin(s_set)].copy().reset_index(drop=True)
    a_sub = aud.loc[aud["sample_id"].isin(s_set)].copy().reset_index(drop=True)

    # Confirm baseline small slice passes cleanly
    check_sample_manifest_and_boundaries(sm, jm, tr, va, te, bq, cx, tg, check_full_range_unclipped=False)
    check_context_allowlist_and_policy(cx, tg, r_sub, a_sub, column_policy)

    # 1. Duplicated sample ID
    def _mut_dup_sid() -> None:
        sm_bad = pd.concat([sm, sm.iloc[[0]]], ignore_index=True)
        check_sample_manifest_and_boundaries(sm_bad, jm, tr, va, te, bq, cx, tg, check_full_range_unclipped=False)

    _expect_fail("1_duplicated_sample_id", "Duplicated sample_id", _mut_dup_sid)

    # 2. Journey assigned to two splits
    def _mut_journey_two_splits() -> None:
        sm_bad = sm.copy()
        # Pick a journey with >= 2 samples in train and flip one row's split to validation
        j_counts = sm_bad.loc[sm_bad["split"] == "train", "journey_id"].value_counts()
        target_j = str(j_counts[j_counts >= 2].index[0])
        flip_idx = sm_bad.index[(sm_bad["journey_id"] == target_j) & (sm_bad["split"] == "train")][0]
        sm_bad.loc[flip_idx, "split"] = "validation"
        check_sample_manifest_and_boundaries(sm_bad, jm, tr, va, te, bq, cx, tg, check_full_range_unclipped=False)

    _expect_fail("2_journey_assigned_to_two_splits", "Journey assigned to multiple splits", _mut_journey_two_splits)

    # 3. Forbidden departed column in context
    def _mut_forbidden_departed() -> None:
        cx_bad = cx.copy()
        cx_bad["departed"] = 1
        check_context_allowlist_and_policy(cx_bad, tg, r_sub, a_sub, column_policy)

    _expect_fail("3_forbidden_departed_column", "Forbidden column", _mut_forbidden_departed)

    # 4. Destination arriving exactly at cutoff (y.a == x.t)
    def _mut_dest_at_cutoff() -> None:
        tg_bad = tg.copy()
        sid0 = str(cx.iloc[0]["sample_id"])
        cutoff_t = cx.iloc[0]["prediction_timestamp_ist"]
        tg_bad.loc[tg_bad["sample_id"] == sid0, "destination_actual_arrival_ist"] = cutoff_t
        check_sample_manifest_and_boundaries(sm, jm, tr, va, te, bq, cx, tg_bad, check_full_range_unclipped=False)

    _expect_fail("4_destination_arriving_at_cutoff", "x.t < y.a violated", _mut_dest_at_cutoff)

    # 5. One corrupted target
    def _mut_corrupted_target() -> None:
        tg_bad = tg.copy()
        tg_bad.loc[0, "target_arrival_delay_min"] = float(tg_bad.loc[0, "target_arrival_delay_min"]) + 5.0
        check_sample_manifest_and_boundaries(sm, jm, tr, va, te, bq, cx, tg_bad, check_full_range_unclipped=False)

    _expect_fail("5_corrupted_target", "target_arrival_delay_min corrupted", _mut_corrupted_target)

    return results


def run_full_validation(splits_dir: Path, write_json: Path | None = None) -> dict[str, Any]:
    t0 = time.monotonic()

    # 1. Verify upstream checksum manifests
    s1_chk = verify_checksum_manifest_with_crlf_diag(STAGE1_SUMS_PATH, V2_ROOT)
    s2a_chk = verify_checksum_manifest_with_crlf_diag(STAGE2A_SUMS_PATH, REPO_ROOT)
    s2b_chk = verify_checksum_manifest_with_crlf_diag(STAGE2B_SUMS_PATH, REPO_ROOT)

    # 2. Load Stage 2B sample & auxiliary tables + column policy
    ctx = pd.read_parquet(STAGE2B_SAMPLES_DIR / "prediction_context.parquet")
    tgt = pd.read_parquet(STAGE2B_SAMPLES_DIR / "prediction_targets.parquet")
    rc = pd.read_parquet(STAGE2B_SAMPLES_DIR / "route_context.parquet")
    aud = pd.read_parquet(STAGE2B_SAMPLES_DIR / "prediction_audit.parquet")
    km = pd.read_parquet(STAGE2B_SAMPLES_DIR / "stage2a_key_map.parquet")
    pt = pd.read_parquet(STAGE2B_SAMPLES_DIR / "pass_through_audit.parquet")
    rej = pd.read_parquet(STAGE2B_SAMPLES_DIR / "rejected_time_pairs.parquet")
    column_policy = json.loads((STAGE2_META_DIR / "column_policy.json").read_text(encoding="utf-8"))

    # Check timestamps are Asia/Kolkata tz-aware and non-null
    _check_tz_kolkata(ctx["prediction_timestamp_ist"], "prediction_context.prediction_timestamp_ist")
    _check_tz_kolkata(ctx["current_scheduled_arrival_ist"], "prediction_context.current_scheduled_arrival_ist")
    _check_tz_kolkata(ctx["current_actual_arrival_ist"], "prediction_context.current_actual_arrival_ist")
    _check_tz_kolkata(ctx["destination_scheduled_arrival_ist"], "prediction_context.destination_scheduled_arrival_ist")
    _check_tz_kolkata(tgt["destination_actual_arrival_ist"], "prediction_targets.destination_actual_arrival_ist")
    _check_tz_kolkata(tgt["destination_reported_at_ist"], "prediction_targets.destination_reported_at_ist")
    require(not bool(tgt.isna().any().any()), "Missing values in prediction_targets")

    # 3. Load Stage 2A & Stage 1 tables
    obs_2a = pd.read_parquet(STAGE2A_ELIG_DIR / "observation_eligibility.parquet")
    x_2a = pd.read_parquet(STAGE2A_ELIG_DIR / "eligible_primary_triggers.parquet")
    y_2a = pd.read_parquet(STAGE2A_ELIG_DIR / "eligible_primary_destinations.parquet")
    R = pd.read_parquet(STAGE1_ROUTES_PATH)

    # 4. Load split manifests from --splits-dir
    journey_manifest = pd.read_parquet(splits_dir / "journey_split_manifest.parquet")
    sample_manifest = pd.read_parquet(splits_dir / "sample_split_manifest.parquet")
    train_ids = pd.read_parquet(splits_dir / "train_sample_ids.parquet")
    val_ids = pd.read_parquet(splits_dir / "validation_sample_ids.parquet")
    test_ids = pd.read_parquet(splits_dir / "test_sample_ids.parquet")
    bq_df = pd.read_parquet(splits_dir / "boundary_quarantine.parquet")

    # Verify exact column allowlists on sample ID manifests
    require(list(train_ids.columns) == ["sample_id"], f"train_sample_ids extra cols: {list(train_ids.columns)}")
    require(list(val_ids.columns) == ["sample_id"], f"validation_sample_ids extra cols: {list(val_ids.columns)}")
    require(list(test_ids.columns) == ["sample_id"], f"test_sample_ids extra cols: {list(test_ids.columns)}")

    # 5. Policy & allowlist check
    check_context_allowlist_and_policy(ctx, tgt, rc, aud, column_policy)

    # 6. Split manifest, 6 pairwise overlaps, and source-timestamp boundary/identity checks
    split_val = check_sample_manifest_and_boundaries(
        sample_manifest=sample_manifest,
        journey_manifest=journey_manifest,
        train_ids=train_ids,
        val_ids=val_ids,
        test_ids=test_ids,
        bq_df=bq_df,
        ctx=ctx,
        tgt=tgt,
    )

    # 7. Step 1a key conversion, 2A pair re-enumeration, and independent suffix-min staleness
    upstream_val = validate_key_conversion_and_upstream_membership(
        ctx=ctx,
        tgt=tgt,
        rc=rc,
        aud=aud,
        km=km,
        pt=pt,
        rej=rej,
        obs_2a=obs_2a,
        x_2a=x_2a,
        y_2a=y_2a,
        R=R,
    )

    # 8. Five in-memory negative mutation tests
    neg_tests = run_in_memory_negative_mutation_tests(
        sample_manifest=sample_manifest,
        journey_manifest=journey_manifest,
        train_ids=train_ids,
        val_ids=val_ids,
        test_ids=test_ids,
        bq_df=bq_df,
        ctx=ctx,
        tgt=tgt,
        rc=rc,
        aud=aud,
        column_policy=column_policy,
    )

    result = {
        "validator": "scripts/v2/validate_stage2.py",
        "independent_of_stage2c_splitter": True,
        "validated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "splits_dir": splits_dir.resolve().relative_to(REPO_ROOT).as_posix()
        if splits_dir.resolve().is_relative_to(REPO_ROOT)
        else str(splits_dir.resolve()),
        "reproduction_command": f"py scripts/v2/validate_stage2.py --splits-dir {DEFAULT_SPLITS_DIR.relative_to(REPO_ROOT).as_posix()}",
        "environment": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "pyarrow": pyarrow.__version__,
        },
        "upstream_checksums": {
            "stage1": s1_chk,
            "stage2a": s2a_chk,
            "stage2b": s2b_chk,
        },
        "split_boundary_and_overlap_validation": split_val,
        "upstream_key_and_stale_validation": upstream_val,
        "in_memory_negative_mutation_tests": neg_tests,
        "all_checks_passed": True,
        "epistemic_caveat": (
            "Passing this audit verifies structural, causal-ordering, key-conversion, and mathematical consistency "
            "against recorded Stage 1/2A/2B timestamps. It does NOT independently prove upstream NTES publication "
            "latencies or unversioned schedule revisions."
        ),
    }

    if write_json is not None:
        write_json.parent.mkdir(parents=True, exist_ok=True)
        write_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Standalone independent validator for complete Stage 2 outputs (2A, 2B, 2C)."
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=DEFAULT_SPLITS_DIR,
        help="Directory containing Stage 2C split manifests to validate (supports temp staging or final path).",
    )
    parser.add_argument(
        "--write-json",
        type=Path,
        default=None,
        help="Optional path to write stage2_validation_results.json.",
    )
    args = parser.parse_args()

    res = run_full_validation(splits_dir=args.splits_dir, write_json=args.write_json)
    print(
        f"[PASS] validate_stage2.py on {res['splits_dir']} in {res['elapsed_seconds']}s: "
        f"6/6 pairwise overlaps == 0, {len(res['in_memory_negative_mutation_tests'])}/5 negative tests caught, "
        f"suffix-min stale violations == {res['upstream_key_and_stale_validation']['independent_suffix_min_stale_violations']}."
    )
    if args.write_json:
        print(f"Wrote validation results to {args.write_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
