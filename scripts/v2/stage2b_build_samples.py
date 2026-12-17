"""Fog Mode | Stage 2B | Build one row per prediction.

Executes Steps 1 through 8 in exact numbered order, keeping all V1, Stage 1,
and Stage 2A artifacts strictly read-only. Never assigns train/val/test splits,
never fetches data over the network, never computes historical feature priors,
and never writes silent fixes.

All runtime validations use explicit ``if not ...: raise ValueError(...)`` checks
so every invariant is enforced even under ``python -O``. Expected benchmark counts
are kept out of runtime code and live strictly in ``scripts/v2/test_stage2b_build_samples.py``.

Usage:
    py scripts/v2/stage2b_build_samples.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

# Read-only upstream paths
V2_ROOT = REPO_ROOT / "data" / "v2"
STAGE1_SUMS_PATH = V2_ROOT / "metadata" / "SHA256SUMS.stage1"
STAGE1_ROUTES_PATH = V2_ROOT / "stage1" / "routes_reconstructed.parquet"

STAGE2A_SUMS_PATH = V2_ROOT / "metadata" / "stage2" / "SHA256SUMS.stage2a"
STAGE2A_ELIG_DIR = V2_ROOT / "stage2" / "eligibility"
STAGE2A_OBS_PATH = STAGE2A_ELIG_DIR / "observation_eligibility.parquet"
STAGE2A_TRIG_PATH = STAGE2A_ELIG_DIR / "eligible_primary_triggers.parquet"
STAGE2A_DEST_PATH = STAGE2A_ELIG_DIR / "eligible_primary_destinations.parquet"
STAGE2A_STALE_PATH = STAGE2A_ELIG_DIR / "stale_triggers.parquet"

NTES_ARCHIVE_PATH = REPO_ROOT / "data" / "timetable" / "raw" / "ntes_cache_2025_11" / "indianrailways-gtfs.tar.gz"
NTES_EXTRACTED_DIR = REPO_ROOT / "data" / "timetable" / "ntes_2025_11"
NTES_EXPECTED_ARCHIVE_SHA256 = "db3537e78010d13ea445655f795102c9216d5322a1b368267ccd00e9424426d3"
NTES_CACHE_PREFIX = "indianrailways-gtfs-e163cec65e68851a8053be647fdf720258ffc873/cache-data/"

# Stage 2B publish targets
STAGE2B_SAMPLES_DIR = V2_ROOT / "stage2" / "samples"
STAGE2B_META_DIR = V2_ROOT / "metadata" / "stage2"
STAGE2B_SCRIPT_PATH = REPO_ROOT / "scripts" / "v2" / "stage2b_build_samples.py"
STAGE2B_TEST_PATH = REPO_ROOT / "scripts" / "v2" / "test_stage2b_build_samples.py"
STAGE2B_REPORT_PATH = REPO_ROOT / "docs" / "v2_stage2b_prediction_samples.md"

SAMPLE_PARQUETS = [
    "prediction_context.parquet",
    "prediction_targets.parquet",
    "route_context.parquet",
    "prediction_audit.parquet",
]
AUX_PARQUETS = [
    "stage2a_key_map.parquet",
    "pass_through_audit.parquet",
    "rejected_time_pairs.parquet",
]
ALL_STAGE2B_PARQUETS = SAMPLE_PARQUETS + AUX_PARQUETS

PREDICTION_CONTEXT_ALLOWLIST = [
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

PREDICTION_TARGETS_ALLOWLIST = [
    "sample_id",
    "destination_event_id",
    "destination_actual_arrival_ist",
    "destination_reported_at_ist",
    "target_arrival_delay_min",
    "target_delay_change_min",
    "actual_remaining_min",
]

ROUTE_CONTEXT_COLUMNS = [
    "sample_id",
    "current_reconstructed_seq",
    "destination_reconstructed_seq",
    "intermediate_scheduled_halts",
    "intermediate_non_nr_halts",
    "intermediate_unknown_zone_halts",
    "zone_transition_count",
    "zone_path_complete",
    "current_distance_km",
    "destination_distance_km",
    "remaining_distance_km",
    "route_context_quality",
]

DUPLICATE_CONFLICT_TOKENS = frozenset(
    {
        "duplicate_shadow_schedule_conflict",
        "duplicate_shadow_seq_conflict",
    }
)

IDENTITY_ATOL_MIN = 1e-8


def require(condition: bool, message: str) -> None:
    """Explicit runtime invariant check that remains active under python -O."""
    if not condition:
        raise ValueError(message)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_hex_utf8(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def verify_checksum_manifest(manifest_path: Path, base_dir: Path) -> dict[str, Any]:
    """Verify every line in a SHA256SUMS manifest relative to base_dir."""
    require(manifest_path.exists(), f"Checksum manifest missing: {manifest_path}")
    verified: dict[str, dict[str, Any]] = {}
    failures: list[str] = []
    for raw_line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        require(len(parts) == 2, f"Malformed checksum line in {manifest_path}: {raw_line!r}")
        expected_sha, rel_path = parts
        target = base_dir / rel_path
        if not target.exists():
            failures.append(f"MISSING: {rel_path}")
            continue
        actual_sha = sha256_file(target)
        if actual_sha != expected_sha.lower():
            failures.append(f"MISMATCH: {rel_path} (expected={expected_sha}, actual={actual_sha})")
            continue
        verified[rel_path] = {
            "bytes": int(target.stat().st_size),
            "sha256": actual_sha,
        }
    require(not failures, f"Checksum verification failed for {manifest_path}: {failures[:5]}")
    return {
        "manifest": manifest_path.relative_to(REPO_ROOT).as_posix(),
        "base_dir": base_dir.relative_to(REPO_ROOT).as_posix() if base_dir != REPO_ROOT else ".",
        "files_verified": len(verified),
        "files": verified,
    }


def log_checkpoint(
    checkpoints: list[dict[str, Any]],
    step: str,
    input_rows: int | None,
    output_rows: int | None,
    expected_value: Any,
    measured_value: Any,
    passed: bool,
    note: str = "",
) -> None:
    entry = {
        "step": step,
        "input_rows": input_rows,
        "output_rows": output_rows,
        "expected_value": expected_value,
        "measured_value": measured_value,
        "status": "PASS" if passed else "FAIL",
        "note": note,
    }
    checkpoints.append(entry)
    print(
        f"  [{entry['status']}] {step}: in={input_rows}, out={output_rows}, "
        f"expected={expected_value}, measured={measured_value}"
        + (f" ({note})" if note else "")
    )
    require(passed, f"Checkpoint {step} failed: expected={expected_value}, measured={measured_value} ({note})")


def _tz_is_kolkata(series: pd.Series) -> bool:
    tz = getattr(series.dt, "tz", None)
    return tz is not None and str(tz) == "Asia/Kolkata"


def _has_dup_conflict_token(val: Any) -> bool:
    if pd.isna(val):
        return False
    toks = {t.strip() for t in str(val).split(";") if t.strip()}
    return bool(DUPLICATE_CONFLICT_TOKENS.intersection(toks))


# ---------------------------------------------------------------------------
# STEP 1 — Load and check the approved inputs
# ---------------------------------------------------------------------------
def step1_load_and_check_inputs(checkpoints: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify Stage 1 and Stage 2A checksums, load R, obs, X, Y, and validate joins."""
    stage1_check = verify_checksum_manifest(STAGE1_SUMS_PATH, V2_ROOT)
    stage2a_check = verify_checksum_manifest(STAGE2A_SUMS_PATH, REPO_ROOT)
    log_checkpoint(
        checkpoints,
        step="1.verify_checksums",
        input_rows=None,
        output_rows=stage1_check["files_verified"] + stage2a_check["files_verified"],
        expected_value="all Stage 1 and Stage 2A checksums valid",
        measured_value=f"stage1={stage1_check['files_verified']}, stage2a={stage2a_check['files_verified']}",
        passed=True,
    )

    obs = pd.read_parquet(STAGE2A_OBS_PATH)
    X = pd.read_parquet(STAGE2A_TRIG_PATH)
    Y = pd.read_parquet(STAGE2A_DEST_PATH)
    stale_2a = pd.read_parquet(STAGE2A_STALE_PATH)
    R = pd.read_parquet(STAGE1_ROUTES_PATH)

    # Preserve train_no as string across all tables
    for name, df in [("obs", obs), ("X", X), ("Y", Y), ("R", R)]:
        df["train_no"] = df["train_no"].astype(str)
        df["date"] = df["date"].astype(str)
        df["station_code"] = df["station_code"].astype(str)
        for ts_col in ["reliable_act_arrival_ist", "sch_arrival_ist", "reported_at_ist"]:
            if ts_col in df.columns:
                require(_tz_is_kolkata(df[ts_col]), f"{name}.{ts_col} is not Asia/Kolkata tz-aware")

    # Unique obs_id verification & exact membership against approval booleans
    require(obs["obs_id"].is_unique, "obs.obs_id is not unique")
    require(X["obs_id"].is_unique, "X.obs_id is not unique")
    require(Y["obs_id"].is_unique, "Y.obs_id is not unique")

    obs_trig_ids = set(obs.loc[obs["eligible_trigger"], "obs_id"].tolist())
    obs_dest_ids = set(obs.loc[obs["eligible_destination"], "obs_id"].tolist())
    obs_stale_ids = set(obs.loc[obs["stale"], "obs_id"].tolist())
    x_ids = set(X["obs_id"].tolist())
    y_ids = set(Y["obs_id"].tolist())

    require(x_ids == obs_trig_ids, "X obs_id set does not match obs[eligible_trigger]")
    require(y_ids == obs_dest_ids, "Y obs_id set does not match obs[eligible_destination]")
    require(x_ids.isdisjoint(obs_stale_ids), "X contains stale triggers")
    require(obs_stale_ids.issubset(y_ids), "Y is missing stale destination rows")
    require(not bool(X["stale"].any()), "X has stale == True rows")

    # Join additional source fields from R onto obs on (train_no, date, raw_csv_row_index)
    join_keys = ["train_no", "date", "raw_csv_row_index"]
    require(not R.duplicated(subset=join_keys).any(), "R has duplicate (train_no, date, raw_csv_row_index) keys")
    require(not obs.duplicated(subset=join_keys).any(), "obs has duplicate (train_no, date, raw_csv_row_index) keys")

    r_extra_cols = [
        "train_no",
        "date",
        "raw_csv_row_index",
        "station_code",
        "train_name",
        "train_type",
        "halts_here",
        "distance_km",
        "division",
        "metadata_source",
        "total_route_stops",
        "flag_unknown_station_zone",
        "flag_non_monotonic_scheduled_arrival",
        "flag_non_monotonic_actual_arrival",
        "flag_report_after_next_stop_arrival",
        "flag_non_monotonic_distance",
        "flag_report_before_act_arrival",
        "flag_report_before_act_departure",
        "flag_act_dep_before_act_arr",
        "flag_unreported_apparent_actual",
        "flag_extreme_early_lt_minus30",
        "flag_extreme_delay_gt_720",
    ]
    obs_joined = obs.merge(
        R[r_extra_cols],
        on=join_keys,
        how="inner",
        suffixes=("", "_R"),
        validate="one_to_one",
    )
    require(len(obs_joined) == len(obs) == len(R), f"1:1 join mismatch: obs_joined={len(obs_joined)}, obs={len(obs)}, R={len(R)}")
    require(bool((obs_joined["station_code"] == obs_joined["station_code_R"]).all()), "station_code mismatch between obs and R")
    obs_joined = obs_joined.drop(columns=["station_code_R"])

    log_checkpoint(
        checkpoints,
        step="1.load_and_check_inputs",
        input_rows=len(R),
        output_rows=len(obs_joined),
        expected_value="1:1 obs<->R match; X==eligible_trigger (0 stale); Y==eligible_destination (keeps stale)",
        measured_value=f"obs={len(obs_joined)}, X={len(X)}, Y={len(Y)}, stale_in_Y={len(obs_stale_ids)}",
        passed=True,
    )

    return {
        "stage1_checksums": stage1_check,
        "stage2a_checksums": stage2a_check,
        "obs_full": obs_joined,
        "R_raw": R,
        "X_raw": X,
        "Y_raw": Y,
        "stale_2a": stale_2a,
    }


# ---------------------------------------------------------------------------
# STEP 1a — Normalize identifiers in memory before any pairing
# ---------------------------------------------------------------------------
def build_canonical_keys(df: pd.DataFrame) -> pd.DataFrame:
    """Compute canonical journey_id and observation_id purely from immutable source fields."""
    out = df.copy()
    orig_non_null = out["original_seq"].dropna()
    require(bool(((orig_non_null % 1) == 0).all()), "Non-integral original_seq encountered")
    out["journey_id"] = out["train_no"].astype(str) + "|" + out["date"].astype(str)
    seq_token = out["original_seq"].map(lambda v: "NA" if pd.isna(v) else str(int(v)))
    out["observation_id"] = out["journey_id"] + "|" + out["station_code"].astype(str) + "|" + seq_token
    return out


def step1a_normalize_identifiers(
    obs_full: pd.DataFrame,
    X_raw: pd.DataFrame,
    Y_raw: pd.DataFrame,
    checkpoints: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build deterministic canonical IDs, verify 1:1 mapping & shuffle invariance, and attach to X and Y."""
    df = obs_full.copy()
    df = df.rename(columns={"obs_id": "stage2a_obs_id", "journey_id": "stage2a_journey_id"})

    expected_s2a_jid = df["train_no"].astype(str) + "_" + df["date"].astype(str)
    require(bool((df["stage2a_journey_id"] == expected_s2a_jid).all()), "stage2a_journey_id != train_no + '_' + date")

    df = build_canonical_keys(df)

    n_obs = len(df)
    n_unique_obs_id = int(df["observation_id"].nunique())
    n_unique_jid = int(df["journey_id"].nunique())
    n_unique_s2a_jid = int(df["stage2a_journey_id"].nunique())
    require(n_unique_obs_id == n_obs, f"observation_id not unique: {n_unique_obs_id} vs {n_obs}")

    # Verify 1:1 map between stage2a_journey_id and canonical journey_id
    jid_pairs = df[["stage2a_journey_id", "journey_id"]].drop_duplicates()
    require(
        len(jid_pairs) == n_unique_jid == n_unique_s2a_jid,
        f"Journey ID systems do not map 1:1: pairs={len(jid_pairs)}, canon={n_unique_jid}, s2a={n_unique_s2a_jid}",
    )

    # Shuffle invariance check: shuffling row order must produce identical canonical IDs per source key
    shuffled = df[["train_no", "date", "raw_csv_row_index", "station_code", "original_seq"]].sample(
        frac=1.0, random_state=20251201
    ).reset_index(drop=True)
    shuffled = build_canonical_keys(shuffled)
    check_shuf = df[["train_no", "date", "raw_csv_row_index", "journey_id", "observation_id"]].merge(
        shuffled[["train_no", "date", "raw_csv_row_index", "journey_id", "observation_id"]],
        on=["train_no", "date", "raw_csv_row_index"],
        suffixes=("_orig", "_shuf"),
        validate="one_to_one",
    )
    require(
        bool((check_shuf["journey_id_orig"] == check_shuf["journey_id_shuf"]).all())
        and bool((check_shuf["observation_id_orig"] == check_shuf["observation_id_shuf"]).all()),
        "Canonical IDs failed shuffle-invariance test",
    )

    # Build stage2a_key_map.parquet (sorted by stable keys)
    key_map = (
        df[
            [
                "stage2a_obs_id",
                "stage2a_journey_id",
                "observation_id",
                "journey_id",
                "train_no",
                "date",
                "station_code",
                "original_seq",
                "raw_csv_row_index",
            ]
        ]
        .sort_values(["train_no", "date", "raw_csv_row_index", "stage2a_obs_id"])
        .reset_index(drop=True)
    )

    # Attach canonical keys to X and Y by (train_no, date, raw_csv_row_index) and validate equality
    join_keys = ["train_no", "date", "raw_csv_row_index"]
    attach_cols = [
        "train_no",
        "date",
        "raw_csv_row_index",
        "stage2a_obs_id",
        "stage2a_journey_id",
        "observation_id",
        "journey_id",
        "station_code",
        "original_seq",
        "train_type",
        "distance_km",
        "halts_here",
        "flag_unknown_station_zone",
        "flag_non_monotonic_scheduled_arrival",
        "flag_non_monotonic_actual_arrival",
        "flag_report_after_next_stop_arrival",
        "flag_non_monotonic_distance",
        "flag_report_before_act_arrival",
        "flag_report_before_act_departure",
        "flag_act_dep_before_act_arr",
        "flag_unreported_apparent_actual",
        "flag_extreme_early_lt_minus30",
        "flag_extreme_delay_gt_720",
    ]

    def _attach_and_verify(sub_raw: pd.DataFrame, label: str) -> pd.DataFrame:
        sub = sub_raw.rename(columns={"obs_id": "stage2a_obs_id_in", "journey_id": "stage2a_journey_id_in"})
        merged = sub.merge(
            df[attach_cols],
            on=join_keys,
            how="inner",
            suffixes=("_in", ""),
            validate="one_to_one",
        )
        require(len(merged) == len(sub_raw), f"{label} key attachment lost/multiplied rows")
        require(bool((merged["station_code_in"] == merged["station_code"]).all()), f"{label} station_code mismatch")
        # Null-safe original_seq check
        seq_eq = (merged["original_seq_in"].isna() & merged["original_seq"].isna()) | (
            merged["original_seq_in"] == merged["original_seq"]
        )
        require(bool(seq_eq.all()), f"{label} original_seq mismatch")
        require(bool((merged["stage2a_obs_id_in"] == merged["stage2a_obs_id"]).all()), f"{label} stage2a_obs_id mismatch")
        require(bool((merged["stage2a_journey_id_in"] == merged["stage2a_journey_id"]).all()), f"{label} stage2a_journey_id mismatch")
        merged = merged.drop(
            columns=["station_code_in", "original_seq_in", "stage2a_obs_id_in", "stage2a_journey_id_in"]
        )
        return merged

    X_canon = _attach_and_verify(X_raw, "X")
    Y_canon = _attach_and_verify(Y_raw, "Y")

    log_checkpoint(
        checkpoints,
        step="1a.normalize_identifiers",
        input_rows=n_obs,
        output_rows=len(key_map),
        expected_value="100% unique observation_id, 1:1 journey_id map, shuffle invariant, X/Y attached",
        measured_value=f"obs_ids={n_unique_obs_id}, journeys={n_unique_jid}, X={len(X_canon)}, Y={len(Y_canon)}",
        passed=True,
    )
    return {
        "obs_canon": df,
        "key_map": key_map,
        "X_canon": X_canon,
        "Y_canon": Y_canon,
    }


# ---------------------------------------------------------------------------
# STEP 1b — Audit inferred pass-throughs across all trains (local NTES snapshot)
# ---------------------------------------------------------------------------
def _locate_ntes_source() -> tuple[str, Path, dict[str, Any]]:
    """Locate existing local November 2025 NTES snapshot (archive or extracted dir). Never fetches."""
    if NTES_ARCHIVE_PATH.exists():
        actual_sha = sha256_file(NTES_ARCHIVE_PATH)
        require(
            actual_sha == NTES_EXPECTED_ARCHIVE_SHA256,
            f"NTES archive SHA-256 mismatch: expected={NTES_EXPECTED_ARCHIVE_SHA256}, actual={actual_sha}",
        )
        prov = {
            "mode": "tar_gz_archive",
            "path": NTES_ARCHIVE_PATH.relative_to(REPO_ROOT).as_posix(),
            "bytes": int(NTES_ARCHIVE_PATH.stat().st_size),
            "sha256": actual_sha,
            "cache_prefix": NTES_CACHE_PREFIX,
        }
        return "archive", NTES_ARCHIVE_PATH, prov

    if NTES_EXTRACTED_DIR.exists():
        cache_dir = NTES_EXTRACTED_DIR / "cache-data"
        if not cache_dir.exists():
            matches = list(NTES_EXTRACTED_DIR.rglob("cache-data"))
            cache_dir = matches[0] if matches else NTES_EXTRACTED_DIR
        require(cache_dir.exists(), f"Extracted NTES cache-data directory not found under {NTES_EXTRACTED_DIR}")
        prov = {
            "mode": "extracted_directory",
            "path": cache_dir.relative_to(REPO_ROOT).as_posix(),
        }
        return "directory", cache_dir, prov

    raise FileNotFoundError(
        f"Local NTES snapshot not found at {NTES_ARCHIVE_PATH} or {NTES_EXTRACTED_DIR}. Refusing to fetch."
    )


def _hhmm_to_minutes(hhmm: str | None) -> int | None:
    if not hhmm:
        return None
    s = str(hhmm).strip()
    if len(s) != 5 or s[2] != ":":
        return None
    try:
        return int(s[:2]) * 60 + int(s[3:])
    except ValueError:
        return None


def _circular_minute_diff(src_hhmm: str | None, wtt_hhmm: str | None) -> float:
    """Signed minute difference (source - WTT) wrapped to [-720, +720] minutes."""
    m1 = _hhmm_to_minutes(src_hhmm)
    m2 = _hhmm_to_minutes(wtt_hhmm)
    if m1 is None or m2 is None:
        return np.nan
    diff = (m1 - m2 + 720) % 1440 - 720
    return float(diff)


def step1b_audit_pass_throughs(
    obs_canon: pd.DataFrame,
    X_canon: pd.DataFrame,
    Y_canon: pd.DataFrame,
    checkpoints: list[dict[str, Any]],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Audit equal scheduled arrival/departure non-endpoint candidates against local NTES snapshot."""
    mode, src_path, ntes_prov = _locate_ntes_source()

    cand_mask = (
        obs_canon["sch_arrival_ist"].notna()
        & obs_canon["sch_departure_ist"].notna()
        & (obs_canon["sch_arrival_ist"] == obs_canon["sch_departure_ist"])
        & (~obs_canon["is_origin"])
        & (~obs_canon["is_terminal"])
    )
    cands = obs_canon.loc[cand_mask].copy()

    x_obs_ids = set(X_canon["observation_id"].tolist())
    y_obs_ids = set(Y_canon["observation_id"].tolist())
    in_x = cands.loc[cands["observation_id"].isin(x_obs_ids), "observation_id"].tolist()
    in_y = cands.loc[cands["observation_id"].isin(y_obs_ids), "observation_id"].tolist()
    require(len(in_x) == 0 and len(in_y) == 0, f"Pass-through candidates found in X/Y: in_x={in_x[:5]}, in_y={in_y[:5]}")

    cand_trains = sorted(cands["train_no"].unique().tolist())

    # Load per-train NTES JSON payloads once
    train_profiles: dict[str, dict[str, Any]] = {}
    extracted_file_hashes: dict[str, str] = {}

    if mode == "archive":
        with tarfile.open(src_path, "r:gz") as tf:
            member_set = set(tf.getnames())
            for tno in cand_trains:
                mem = f"{NTES_CACHE_PREFIX}{tno}.json"
                if mem not in member_set:
                    train_profiles[tno] = {"_status": "missing_file", "_member": mem}
                    continue
                raw_bytes = tf.extractfile(mem).read()
                train_profiles[tno] = {
                    "_status": "ok",
                    "_member": mem,
                    "_json_sha256": hashlib.sha256(raw_bytes).hexdigest(),
                    "_obj": json.loads(raw_bytes.decode("utf-8")),
                }
    else:
        for tno in cand_trains:
            p = src_path / f"{tno}.json"
            if not p.exists():
                train_profiles[tno] = {"_status": "missing_file", "_member": p.name}
                continue
            raw_bytes = p.read_bytes()
            sha = hashlib.sha256(raw_bytes).hexdigest()
            extracted_file_hashes[p.relative_to(REPO_ROOT).as_posix()] = sha
            train_profiles[tno] = {
                "_status": "ok",
                "_member": p.relative_to(REPO_ROOT).as_posix(),
                "_json_sha256": sha,
                "_obj": json.loads(raw_bytes.decode("utf-8")),
            }
        ntes_prov["extracted_file_count"] = len(extracted_file_hashes)
        ntes_prov["extracted_file_hashes_sha256"] = sha256_hex_utf8(
            json.dumps(extracted_file_hashes, sort_keys=True)
        )

    audit_rows: list[dict[str, Any]] = []
    for _, row in cands.iterrows():
        tno = str(row["train_no"])
        jdate_str = str(row["date"])
        jdate_ts = pd.Timestamp(jdate_str)
        st = str(row["station_code"]).strip().upper()
        src_hhmm = pd.Timestamp(row["sch_arrival_ist"]).strftime("%H:%M")

        pinfo = train_profiles[tno]
        inferred = False
        classification = "unresolved"
        reason = ""
        profile_train_no: str | None = None
        valid_from_str: str | None = None
        valid_to_str: str | None = None
        profile_date_valid: bool | None = None
        days_of_run: str | None = None
        days_of_run_numeric: str | None = None
        service_weekday_discrepancy: bool | None = None
        ptt_len = 0
        wtt_len = 0
        ptt_match_count = 0
        wtt_match_count = 0
        wtt_serial_number: int | None = None
        wtt_sta: str | None = None
        wtt_std: str | None = None
        wtt_kms: float = np.nan
        time_diff_vs_wtt_sta_min: float = np.nan
        time_diff_vs_wtt_std_min: float = np.nan
        wtt_time_diff_flag = False

        if pinfo["_status"] != "ok":
            reason = "missing_timetable_evidence:missing_train_file"
        else:
            obj = pinfo["_obj"]
            pd_section = obj.get("pd") if isinstance(obj, dict) else None
            tsp = pd_section.get("trainServiceProfile") if isinstance(pd_section, dict) else None

            if isinstance(tsp, list):
                # Reject ambiguous multiple profiles
                if len(tsp) == 1 and isinstance(tsp[0], dict):
                    tsp = tsp[0]
                else:
                    tsp = None
                    reason = "ambiguous_profile_list"
            elif not isinstance(tsp, dict):
                tsp = None
                reason = "missing_timetable_evidence:missing_profile"

            if tsp is not None:
                profile_train_no = str(tsp.get("trainNo", "")).strip()
                valid_from_str = str(tsp.get("validFrom", "")).strip() or None
                valid_to_str = str(tsp.get("validTo", "")).strip() or None
                days_of_run = str(tsp.get("daysOfRunFromSource", "")).strip() or None
                days_of_run_numeric = str(tsp.get("daysOfRunFromSourceNumeric", "")).strip() or None

                if days_of_run_numeric and len(days_of_run_numeric) == 7 and set(days_of_run_numeric).issubset({"0", "1"}):
                    # Confirmed Mon=0..Sun=6 encoding (e.g. 11449 Tue='0100000', 12171 Mon,Thu='1001000')
                    service_weekday_discrepancy = days_of_run_numeric[jdate_ts.weekday()] != "1"

                vf = pd.to_datetime(valid_from_str, format="%d-%b-%Y", errors="coerce")
                vt = pd.to_datetime(valid_to_str, format="%d-%b-%Y", errors="coerce")
                ptt = tsp.get("vTrainServiceSchedulePTT")
                wtt = tsp.get("vTrainServiceScheduleWTT")
                ptt_len = len(ptt) if isinstance(ptt, list) else 0
                wtt_len = len(wtt) if isinstance(wtt, list) else 0

                if profile_train_no != tno:
                    reason = f"train_identity_mismatch:{profile_train_no}"
                elif pd.isna(vf) or pd.isna(vt):
                    profile_date_valid = False
                    reason = "invalid_profile_dates"
                elif not (vf <= jdate_ts <= vt):
                    profile_date_valid = False
                    reason = "journey_date_outside_valid_range"
                else:
                    profile_date_valid = True
                    # Do NOT equate absent/empty PTT with station absence from an available PTT
                    if ptt_len == 0:
                        reason = "missing_timetable_evidence:missing_or_empty_ptt"
                    elif wtt_len == 0:
                        reason = "missing_timetable_evidence:missing_or_empty_wtt"
                    else:
                        ptt_matches = [
                            x for x in ptt if str(x.get("station", "")).strip().upper() == st
                        ]
                        wtt_matches = [
                            (idx, x)
                            for idx, x in enumerate(wtt)
                            if str(x.get("station", "")).strip().upper() == st
                        ]
                        ptt_match_count = len(ptt_matches)
                        wtt_match_count = len(wtt_matches)

                        if ptt_match_count > 0:
                            classification = "present_in_ptt"
                            reason = "station_present_in_ptt"
                        elif wtt_match_count == 0:
                            classification = "unmatched_wtt_code"
                            reason = "station_absent_from_ptt_and_wtt"
                        elif wtt_match_count > 1:
                            classification = "unresolved"
                            reason = f"repeated_wtt_occurrence:{wtt_match_count}"
                        else:
                            wtt_idx, wtt_entry = wtt_matches[0]
                            wtt_serial_number = (
                                int(wtt_entry["serialNumber"])
                                if wtt_entry.get("serialNumber") is not None
                                else None
                            )
                            wtt_sta = str(wtt_entry.get("WTT_STA", "")).strip() or None
                            wtt_std = str(wtt_entry.get("WTT_STD", "")).strip() or None
                            try:
                                wtt_kms = float(wtt_entry["kms"]) if wtt_entry.get("kms") is not None else np.nan
                            except (TypeError, ValueError):
                                wtt_kms = np.nan

                            if wtt_idx == 0 or wtt_idx == (wtt_len - 1):
                                classification = "unresolved"
                                reason = "wtt_endpoint_not_interior"
                            else:
                                inferred = True
                                classification = "inferred_pass_through"
                                reason = "unique_interior_wtt_only_equal_source_schedule"
                                time_diff_vs_wtt_sta_min = _circular_minute_diff(src_hhmm, wtt_sta)
                                time_diff_vs_wtt_std_min = _circular_minute_diff(src_hhmm, wtt_std)
                                wtt_time_diff_flag = bool(
                                    (pd.notna(time_diff_vs_wtt_sta_min) and abs(time_diff_vs_wtt_sta_min) > 0)
                                    or (pd.notna(time_diff_vs_wtt_std_min) and abs(time_diff_vs_wtt_std_min) > 0)
                                    or (wtt_sta != wtt_std)
                                )

        if classification == "unresolved" and reason.startswith("missing_timetable_evidence:"):
            classification = "missing_timetable_evidence"

        audit_rows.append(
            {
                "observation_id": str(row["observation_id"]),
                "journey_id": str(row["journey_id"]),
                "stage2a_obs_id": int(row["stage2a_obs_id"]),
                "train_no": tno,
                "journey_date": jdate_str,
                "raw_csv_row_index": int(row["raw_csv_row_index"]),
                "station_code": st,
                "station_name": None if pd.isna(row["station_name"]) else str(row["station_name"]),
                "railway_zone": str(row["railway_zone"]),
                "original_seq": row["original_seq"],
                "reconstructed_seq": row["reconstructed_seq"],
                "halts_here": int(row["halts_here"]),
                "halt_class": str(row["halt_class"]),
                "reported": int(row["reported"]),
                "source_sch_arrival_ist": row["sch_arrival_ist"],
                "source_sch_departure_ist": row["sch_departure_ist"],
                "source_sch_hhmm": src_hhmm,
                "inferred_pass_through": bool(inferred),
                "classification": classification,
                "reason": reason,
                "timetable_source_mode": ntes_prov["mode"],
                "timetable_member": pinfo["_member"],
                "timetable_json_sha256": pinfo.get("_json_sha256"),
                "profile_train_no": profile_train_no,
                "profile_valid_from": valid_from_str,
                "profile_valid_to": valid_to_str,
                "profile_date_valid": profile_date_valid,
                "days_of_run_from_source": days_of_run,
                "days_of_run_numeric": days_of_run_numeric,
                "service_weekday_discrepancy": service_weekday_discrepancy,
                "ptt_stop_count": int(ptt_len),
                "wtt_stop_count": int(wtt_len),
                "ptt_match_count": int(ptt_match_count),
                "wtt_match_count": int(wtt_match_count),
                "wtt_serial_number": wtt_serial_number,
                "wtt_sta_hhmm": wtt_sta,
                "wtt_std_hhmm": wtt_std,
                "wtt_kms": wtt_kms,
                "source_minus_wtt_sta_min": time_diff_vs_wtt_sta_min,
                "source_minus_wtt_std_min": time_diff_vs_wtt_std_min,
                "wtt_timing_differs_from_source": bool(wtt_time_diff_flag),
            }
        )

    pt_df = (
        pd.DataFrame(audit_rows)
        .sort_values(["train_no", "journey_date", "raw_csv_row_index", "observation_id"])
        .reset_index(drop=True)
    )
    pt_df["reconstructed_seq"] = pt_df["reconstructed_seq"].astype("Int64")
    pt_df["wtt_serial_number"] = pt_df["wtt_serial_number"].astype("Int64")
    for c in ["source_sch_arrival_ist", "source_sch_departure_ist"]:
        pt_df[c] = pd.to_datetime(pt_df[c], utc=True).dt.tz_convert("Asia/Kolkata")

    # Never assign reconstructed_seq to an unsequenced row
    unseq_mask = pt_df["original_seq"].isna()
    require(bool(pt_df.loc[unseq_mask, "reconstructed_seq"].isna().all()), "Unsequenced row gained reconstructed_seq")

    class_counts = pt_df["classification"].value_counts().to_dict()
    weekday_disc_count = int(pt_df["service_weekday_discrepancy"].fillna(False).sum())
    t12004_counts = (
        pt_df.loc[pt_df["train_no"] == "12004"]
        .groupby(["station_code", "classification"])
        .size()
        .to_dict()
    )
    bny_rows = pt_df.loc[
        (pt_df["train_no"] == "15705") & (pt_df["journey_date"] == "2026-01-12") & (pt_df["station_code"] == "BNY")
    ]
    bny_detail = None
    if len(bny_rows) == 1:
        br = bny_rows.iloc[0]
        bny_detail = {
            "observation_id": str(br["observation_id"]),
            "reconstructed_seq": int(br["reconstructed_seq"]),
            "halts_here": int(br["halts_here"]),
            "inferred_pass_through": bool(br["inferred_pass_through"]),
            "classification": str(br["classification"]),
            "reason": str(br["reason"]),
            "wtt_sta_hhmm": str(br["wtt_sta_hhmm"]),
            "wtt_std_hhmm": str(br["wtt_std_hhmm"]),
            "source_sch_hhmm": str(br["source_sch_hhmm"]),
        }

    pt_summary = {
        "ntes_provenance": ntes_prov,
        "candidate_observations": int(len(pt_df)),
        "candidate_trains": int(pt_df["train_no"].nunique()),
        "candidates_without_sequence": int(pt_df["original_seq"].isna().sum()),
        "candidates_with_sequence": int(pt_df["original_seq"].notna().sum()),
        "candidates_in_X": len(in_x),
        "candidates_in_Y": len(in_y),
        "classification_counts": class_counts,
        "reason_counts": pt_df["reason"].value_counts().to_dict(),
        "service_weekday_discrepancies": weekday_disc_count,
        "wtt_timing_differs_from_source_count": int(pt_df["wtt_timing_differs_from_source"].sum()),
        "train_12004_breakdown": {f"{k[0]}|{k[1]}": int(v) for k, v in t12004_counts.items()},
        "train_15705_2026_01_12_BNY": bny_detail,
    }

    log_checkpoint(
        checkpoints,
        step="1b.audit_pass_throughs",
        input_rows=len(obs_canon),
        output_rows=len(pt_df),
        expected_value="0 candidates in X/Y; local NTES snapshot verified; unsequenced rows keep NaN seq",
        measured_value=f"cands={len(pt_df)}, trains={pt_summary['candidate_trains']}, inferred={class_counts.get('inferred_pass_through', 0)}, missing_tt={class_counts.get('missing_timetable_evidence', 0)}, unmatched={class_counts.get('unmatched_wtt_code', 0)}, ptt={class_counts.get('present_in_ptt', 0)}",
        passed=True,
    )
    return pt_df, pt_summary


# ---------------------------------------------------------------------------
# STEP 2 — Enumerate downstream pairs, then check time
# ---------------------------------------------------------------------------
def step2_enumerate_and_filter_pairs(
    X_canon: pd.DataFrame,
    Y_canon: pd.DataFrame,
    checkpoints: list[dict[str, Any]],
) -> dict[str, Any]:
    """Inner join X to Y on canonical journey_id with x.i < y.i, reject y.a <= x.t, build canonical pair index."""
    x_cols = [
        "observation_id",
        "stage2a_obs_id",
        "journey_id",
        "train_no",
        "date",
        "train_type",
        "raw_csv_row_index",
        "station_code",
        "railway_zone",
        "original_seq",
        "reconstructed_seq",
        "distance_km",
        "sch_arrival_ist",
        "reliable_act_arrival_ist",
        "reported_at_ist",
        "dq_flags",
        "has_reference_zone_disagreement",
        "flag_report_after_next_stop_arrival",
        "flag_report_before_act_departure",
        "flag_extreme_early_lt_minus30",
        "flag_extreme_delay_gt_720",
    ]
    y_cols = [
        "observation_id",
        "stage2a_obs_id",
        "journey_id",
        "train_no",
        "date",
        "raw_csv_row_index",
        "station_code",
        "railway_zone",
        "original_seq",
        "reconstructed_seq",
        "distance_km",
        "sch_arrival_ist",
        "reliable_act_arrival_ist",
        "reported_at_ist",
        "dq_flags",
        "has_reference_zone_disagreement",
        "stale",
        "flag_report_after_next_stop_arrival",
        "flag_report_before_act_departure",
        "flag_extreme_early_lt_minus30",
        "flag_extreme_delay_gt_720",
    ]

    joined = X_canon[x_cols].merge(
        Y_canon[y_cols],
        on="journey_id",
        how="inner",
        suffixes=("_x", "_y"),
    )
    pairs_b01 = joined.loc[joined["reconstructed_seq_x"] < joined["reconstructed_seq_y"]].copy()

    require(bool((pairs_b01["train_no_x"] == pairs_b01["train_no_y"]).all()), "train_no mismatch in X-Y join")
    require(bool((pairs_b01["date_x"] == pairs_b01["date_y"]).all()), "journey date mismatch in X-Y join")

    # Missing timestamps are an upstream failure
    for col in [
        "reliable_act_arrival_ist_x",
        "sch_arrival_ist_x",
        "reported_at_ist_x",
        "reliable_act_arrival_ist_y",
        "sch_arrival_ist_y",
        "reported_at_ist_y",
    ]:
        require(not bool(pairs_b01[col].isna().any()), f"Missing timestamp in upstream pairs: {col}")

    b01_count = int(len(pairs_b01))
    log_checkpoint(
        checkpoints,
        step="2.B01_enumerate_downstream_pairs",
        input_rows=len(X_canon),
        output_rows=b01_count,
        expected_value="all downstream pairs x.i < y.i with matching train_no and date",
        measured_value=b01_count,
        passed=True,
    )

    # Time check: reject y.a <= x.t
    rejected_mask = pairs_b01["reliable_act_arrival_ist_y"] <= pairs_b01["reported_at_ist_x"]
    rejected_raw = pairs_b01.loc[rejected_mask].copy()
    valid = pairs_b01.loc[~rejected_mask].copy()

    # Build canonical sample_id = lowercase SHA-256(UTF-8(trigger_id + "->" + destination_event_id))
    def _attach_sample_id(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["trigger_id"] = out["observation_id_x"].astype(str)
        out["destination_event_id"] = out["observation_id_y"].astype(str)
        out["sample_id"] = [
            sha256_hex_utf8(f"{tr}->{de}")
            for tr, de in zip(out["trigger_id"].tolist(), out["destination_event_id"].tolist())
        ]
        return out

    rejected_raw = _attach_sample_id(rejected_raw)
    valid = _attach_sample_id(valid)

    # Assert uniqueness of ordered ID pair and sample_id
    require(not valid.duplicated(subset=["trigger_id", "destination_event_id"]).any(), "Duplicate ordered (trigger_id, destination_event_id)")
    require(valid["sample_id"].is_unique, "Duplicate sample_id in valid pairs")

    # Sort deterministically by stable canonical keys
    valid = valid.sort_values(
        ["train_no_x", "date_x", "reconstructed_seq_x", "reconstructed_seq_y", "sample_id"]
    ).reset_index(drop=True)

    rejected_pairs = (
        rejected_raw[
            [
                "sample_id",
                "journey_id",
                "trigger_id",
                "destination_event_id",
                "train_no_x",
                "date_x",
                "station_code_x",
                "station_code_y",
                "reconstructed_seq_x",
                "reconstructed_seq_y",
                "reported_at_ist_x",
                "reliable_act_arrival_ist_y",
                "reported_at_ist_y",
            ]
        ]
        .rename(
            columns={
                "train_no_x": "train_no",
                "date_x": "journey_date",
                "station_code_x": "current_station_code",
                "station_code_y": "destination_station_code",
                "reconstructed_seq_x": "current_reconstructed_seq",
                "reconstructed_seq_y": "destination_reconstructed_seq",
                "reported_at_ist_x": "prediction_timestamp_ist",
                "reliable_act_arrival_ist_y": "destination_actual_arrival_ist",
                "reported_at_ist_y": "destination_reported_at_ist",
            }
        )
        .copy()
    )
    rejected_pairs["actual_remaining_min"] = (
        (rejected_pairs["destination_actual_arrival_ist"] - rejected_pairs["prediction_timestamp_ist"]).dt.total_seconds()
        / 60.0
    )
    rejected_pairs["rejection_reason"] = "destination_actual_arrival_le_prediction_timestamp"
    rejected_pairs = rejected_pairs.sort_values(
        ["train_no", "journey_date", "current_reconstructed_seq", "destination_reconstructed_seq", "sample_id"]
    ).reset_index(drop=True)

    b02_count = int(len(valid))
    distinct_triggers = int(valid["trigger_id"].nunique())
    distinct_destinations = int(valid["destination_event_id"].nunique())
    distinct_journeys = int(valid["journey_id"].nunique())
    overdue_count = int((valid["sch_arrival_ist_y"] <= valid["reported_at_ist_x"]).sum())

    log_checkpoint(
        checkpoints,
        step="2.B02_time_filter_valid_pairs",
        input_rows=b01_count,
        output_rows=b02_count,
        expected_value="strict y.a > x.t; unique ordered ID pairs & sample_id",
        measured_value=f"valid={b02_count}, rejected={len(rejected_pairs)}, triggers={distinct_triggers}, dests={distinct_destinations}, journeys={distinct_journeys}, overdue_y_s_le_x_t={overdue_count}",
        passed=True,
    )

    return {
        "pair_index": valid,
        "rejected_time_pairs": rejected_pairs,
        "b01_count": b01_count,
        "b02_count": b02_count,
        "rejected_count": int(len(rejected_pairs)),
        "distinct_triggers": distinct_triggers,
        "distinct_destinations": distinct_destinations,
        "distinct_journeys": distinct_journeys,
        "overdue_y_s_le_x_t": overdue_count,
    }


# ---------------------------------------------------------------------------
# STEP 3 — Build prediction_context.parquet using exact allowlist
# ---------------------------------------------------------------------------
def step3_build_prediction_context(
    pair_index: pd.DataFrame,
    checkpoints: list[dict[str, Any]],
) -> pd.DataFrame:
    """Build prediction_context strictly conforming to the 21-column allowlist."""
    p = pair_index
    x_s = p["sch_arrival_ist_x"]
    x_a = p["reliable_act_arrival_ist_x"]
    x_t = p["reported_at_ist_x"]
    y_s = p["sch_arrival_ist_y"]

    ctx = pd.DataFrame(
        {
            "sample_id": p["sample_id"].astype("string"),
            "journey_id": p["journey_id"].astype("string"),
            "trigger_id": p["trigger_id"].astype("string"),
            "destination_event_id": p["destination_event_id"].astype("string"),
            "train_no": p["train_no_x"].astype("string"),
            "journey_date": p["date_x"].astype("string"),
            "train_type": p["train_type"].astype("string"),
            "current_station_code": p["station_code_x"].astype("string"),
            "destination_station_code": p["station_code_y"].astype("string"),
            "current_zone": p["railway_zone_x"].astype("string"),
            "destination_zone": p["railway_zone_y"].astype("string"),
            "current_original_seq": p["original_seq_x"].astype("int64"),
            "destination_original_seq": p["original_seq_y"].astype("int64"),
            "prediction_timestamp_ist": x_t,
            "current_scheduled_arrival_ist": x_s,
            "current_actual_arrival_ist": x_a,
            "destination_scheduled_arrival_ist": y_s,
            "current_delay_min": (x_a - x_s).dt.total_seconds() / 60.0,
            "reporting_latency_min": (x_t - x_a).dt.total_seconds() / 60.0,
            "scheduled_remaining_min": (y_s - x_t).dt.total_seconds() / 60.0,
            "scheduled_segment_duration_min": (y_s - x_s).dt.total_seconds() / 60.0,
        }
    )

    require(list(ctx.columns) == PREDICTION_CONTEXT_ALLOWLIST, f"prediction_context schema drift: {list(ctx.columns)}")
    require(len(ctx) == len(pair_index), "prediction_context row count mismatch")

    log_checkpoint(
        checkpoints,
        step="3.build_prediction_context",
        input_rows=len(pair_index),
        output_rows=len(ctx),
        expected_value=f"exact 21-column allowlist ({len(PREDICTION_CONTEXT_ALLOWLIST)} cols)",
        measured_value=f"rows={len(ctx)}, cols={len(ctx.columns)}",
        passed=True,
    )
    return ctx


# ---------------------------------------------------------------------------
# STEP 4 — Build prediction_targets.parquet
# ---------------------------------------------------------------------------
def step4_build_prediction_targets(
    pair_index: pd.DataFrame,
    prediction_context: pd.DataFrame,
    checkpoints: list[dict[str, Any]],
) -> pd.DataFrame:
    """Build prediction_targets with exact 7-column schema and verify shared destination consistency."""
    p = pair_index.merge(
        prediction_context[["sample_id", "current_delay_min", "prediction_timestamp_ist", "destination_scheduled_arrival_ist"]],
        on="sample_id",
        how="inner",
        validate="one_to_one",
    )
    y_a = p["reliable_act_arrival_ist_y"]
    y_t = p["reported_at_ist_y"]
    y_s = p["destination_scheduled_arrival_ist"]
    x_t = p["prediction_timestamp_ist"]

    target_arrival_delay = (y_a - y_s).dt.total_seconds() / 60.0
    target_delay_change = target_arrival_delay - p["current_delay_min"]
    actual_remaining = (y_a - x_t).dt.total_seconds() / 60.0

    tgt = pd.DataFrame(
        {
            "sample_id": p["sample_id"].astype("string"),
            "destination_event_id": p["destination_event_id"].astype("string"),
            "destination_actual_arrival_ist": y_a,
            "destination_reported_at_ist": y_t,
            "target_arrival_delay_min": target_arrival_delay,
            "target_delay_change_min": target_delay_change,
            "actual_remaining_min": actual_remaining,
        }
    )

    require(list(tgt.columns) == PREDICTION_TARGETS_ALLOWLIST, f"prediction_targets schema drift: {list(tgt.columns)}")
    require(not bool(tgt.isna().any().any()), "Missing values found in prediction_targets")

    # Verify per destination_event_id consistency of actual arrival, schedule, report, and absolute target
    check_df = tgt[["destination_event_id", "destination_actual_arrival_ist", "destination_reported_at_ist", "target_arrival_delay_min"]].copy()
    check_df["destination_scheduled_arrival_ist"] = y_s.values
    grp_nu = check_df.groupby("destination_event_id", sort=False).nunique(dropna=False)
    for col in [
        "destination_actual_arrival_ist",
        "destination_scheduled_arrival_ist",
        "destination_reported_at_ist",
        "target_arrival_delay_min",
    ]:
        max_nu = int(grp_nu[col].max())
        require(max_nu == 1, f"Shared destination_event_id has inconsistent {col} across triggers (max nunique={max_nu})")

    log_checkpoint(
        checkpoints,
        step="4.build_prediction_targets",
        input_rows=len(pair_index),
        output_rows=len(tgt),
        expected_value="exact 7-column schema, 0 missing targets, destination outcome invariants hold",
        measured_value=f"rows={len(tgt)}, distinct_dest_events={int(tgt['destination_event_id'].nunique())}",
        passed=True,
    )
    return tgt


# ---------------------------------------------------------------------------
# STEP 5 — Build route_context.parquet separately (all zones in R via prefix sums)
# ---------------------------------------------------------------------------
def step5_build_route_context(
    pair_index: pd.DataFrame,
    obs_canon: pd.DataFrame,
    pass_through_audit: pd.DataFrame,
    checkpoints: list[dict[str, Any]],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute full-route segment halt counts, zone transitions, distances, and quality flags via O(N) per-journey prefix arrays."""
    # Map pass-through audit classifications by observation_id
    inferred_pt_ids = set(
        pass_through_audit.loc[pass_through_audit["inferred_pass_through"], "observation_id"].tolist()
    )
    unresolved_eq_ids = set(
        pass_through_audit.loc[~pass_through_audit["inferred_pass_through"], "observation_id"].tolist()
    )

    # Order all valid-sequence rows in R by (journey_id, reconstructed_seq) before any NR filtering
    valid_r = (
        obs_canon.loc[obs_canon["reconstructed_seq"].notna()]
        .sort_values(["journey_id", "reconstructed_seq"])
        .copy()
    )

    # Precompute row-level indicators on valid-sequence R
    zone_series = valid_r["railway_zone"].fillna("UNKNOWN").astype(str)
    is_unknown_zone = (zone_series == "UNKNOWN") | (zone_series == "")
    is_known_non_nr = (~is_unknown_zone) & (zone_series != "NR")

    is_inferred_pt = valid_r["observation_id"].isin(inferred_pt_ids)
    is_unresolved_eq = valid_r["observation_id"].isin(unresolved_eq_ids)
    is_explicit_pt = valid_r["halt_class"] == "non_stopping_pass_through"

    # Raw passenger halt indicator vs excluding inferred_pass_through (to measure changed halt counts)
    raw_halt = (valid_r["halts_here"] == 1) & (~is_explicit_pt)
    clean_halt = raw_halt & (~is_inferred_pt)

    has_dup_conflict = valid_r["dq_flags"].map(_has_dup_conflict_token).astype(bool)
    has_sched_issue = valid_r["flag_non_monotonic_scheduled_arrival"].fillna(False).astype(bool)

    valid_r["_raw_halt"] = raw_halt.astype(np.int64)
    valid_r["_clean_halt"] = clean_halt.astype(np.int64)
    valid_r["_non_nr_halt"] = (clean_halt & is_known_non_nr).astype(np.int64)
    valid_r["_unk_zone_halt"] = (clean_halt & is_unknown_zone).astype(np.int64)
    valid_r["_unk_zone_any"] = is_unknown_zone.astype(np.int64)
    valid_r["_unresolved_eq"] = is_unresolved_eq.astype(np.int64)
    valid_r["_dup_conflict"] = has_dup_conflict.astype(np.int64)
    valid_r["_sched_issue"] = has_sched_issue.astype(np.int64)
    valid_r["_zone_clean"] = zone_series

    # Build per-journey prefix arrays indexed by 1..last_seq (1-based position = reconstructed_seq)
    journey_prefixes: dict[str, dict[str, np.ndarray]] = {}
    for jid, grp in valid_r.groupby("journey_id", sort=False):
        seqs = grp["reconstructed_seq"].to_numpy(dtype=np.int64)
        n = len(seqs)
        require(np.array_equal(seqs, np.arange(1, n + 1, dtype=np.int64)), f"Non-contiguous reconstructed_seq in {jid}")

        zones = grp["_zone_clean"].to_numpy()
        unk_any = grp["_unk_zone_any"].to_numpy(dtype=np.int64)

        # Adjacent known-zone transitions along edges k -> k+1 (length n-1; never bridge unknown zones)
        edge_known_trans = np.zeros(n, dtype=np.int64)  # prefix sum over edges: edge_known_trans[pos] = transitions in 1..pos
        for k in range(1, n):
            is_trans = (
                unk_any[k - 1] == 0
                and unk_any[k] == 0
                and zones[k - 1] != zones[k]
            )
            edge_known_trans[k] = edge_known_trans[k - 1] + (1 if is_trans else 0)

        def _pfx(col: str) -> np.ndarray:
            arr = grp[col].to_numpy(dtype=np.int64)
            out = np.zeros(n + 1, dtype=np.int64)
            out[1:] = np.cumsum(arr)
            return out

        journey_prefixes[jid] = {
            "raw_halt": _pfx("_raw_halt"),
            "clean_halt": _pfx("_clean_halt"),
            "non_nr_halt": _pfx("_non_nr_halt"),
            "unk_zone_halt": _pfx("_unk_zone_halt"),
            "unk_zone_any": _pfx("_unk_zone_any"),
            "unresolved_eq": _pfx("_unresolved_eq"),
            "dup_conflict": _pfx("_dup_conflict"),
            "sched_issue": _pfx("_sched_issue"),
            "edge_trans": edge_known_trans,  # indexed by 0-based seq-1
        }

    # Evaluate every pair in O(1) using prefix sums
    n_pairs = len(pair_index)
    inter_raw_halts = np.empty(n_pairs, dtype=np.int64)
    inter_halts = np.empty(n_pairs, dtype=np.int64)
    inter_non_nr = np.empty(n_pairs, dtype=np.int64)
    inter_unk_zone = np.empty(n_pairs, dtype=np.int64)
    zone_trans = np.empty(n_pairs, dtype=np.int64)
    zone_complete = np.empty(n_pairs, dtype=bool)
    qual_strings: list[str] = [""] * n_pairs

    jids = pair_index["journey_id"].tolist()
    xi_arr = pair_index["reconstructed_seq_x"].to_numpy(dtype=np.int64)
    yi_arr = pair_index["reconstructed_seq_y"].to_numpy(dtype=np.int64)
    dist_x = pair_index["distance_km_x"].to_numpy(dtype=np.float64)
    dist_y = pair_index["distance_km_y"].to_numpy(dtype=np.float64)

    rem_dist = np.full(n_pairs, np.nan, dtype=np.float64)
    samples_with_changed_halt_count = 0
    bny_inside_count = 0
    missing_dist_count = 0
    neg_dist_count = 0
    incomplete_zone_path_count = 0
    seg_conflict_count = 0
    seg_unresolved_eq_count = 0

    for idx in range(n_pairs):
        jid = jids[idx]
        xi = int(xi_arr[idx])
        yi = int(yi_arr[idx])
        px = journey_prefixes[jid]

        # Strictly between x.i and y.i means 1-based positions [xi + 1 .. yi - 1]
        # In prefix sum pfx (where pfx[k] = sum of 1..k), sum(xi+1 .. yi-1) = pfx[yi - 1] - pfx[xi]
        lo_strict = xi
        hi_strict = yi - 1
        r_h = int(px["raw_halt"][hi_strict] - px["raw_halt"][lo_strict])
        c_h = int(px["clean_halt"][hi_strict] - px["clean_halt"][lo_strict])
        nn_h = int(px["non_nr_halt"][hi_strict] - px["non_nr_halt"][lo_strict])
        uz_h = int(px["unk_zone_halt"][hi_strict] - px["unk_zone_halt"][lo_strict])

        inter_raw_halts[idx] = r_h
        inter_halts[idx] = c_h
        inter_non_nr[idx] = nn_h
        inter_unk_zone[idx] = uz_h
        if r_h != c_h:
            samples_with_changed_halt_count += 1

        if jid == "15705|2026-01-12" and xi < 15 < yi:
            bny_inside_count += 1

        # Inclusive valid-sequence path [xi .. yi]: unknown zones, conflicts, unresolved equal-time
        unk_incl = int(px["unk_zone_any"][yi] - px["unk_zone_any"][xi - 1])
        unres_strict = int(px["unresolved_eq"][hi_strict] - px["unresolved_eq"][lo_strict])
        dup_incl = int(px["dup_conflict"][yi] - px["dup_conflict"][xi - 1])
        sch_incl = int(px["sched_issue"][yi] - px["sched_issue"][xi - 1])

        # Adjacent known-zone transitions along edges xi->xi+1 .. yi-1->yi
        z_tr = int(px["edge_trans"][yi - 1] - px["edge_trans"][xi - 1])
        zone_trans[idx] = z_tr
        z_comp = unk_incl == 0
        zone_complete[idx] = z_comp

        flags: list[str] = []
        dx = dist_x[idx]
        dy = dist_y[idx]
        if np.isnan(dx) or np.isnan(dy):
            flags.append("missing_distance_km")
            missing_dist_count += 1
        else:
            diff_d = dy - dx
            if diff_d < 0:
                flags.append("negative_distance_diff")
                neg_dist_count += 1
            else:
                rem_dist[idx] = diff_d

        if not z_comp:
            flags.append("incomplete_zone_path_unknown_zone")
            incomplete_zone_path_count += 1
        if unres_strict > 0:
            flags.append("unresolved_equal_time_in_segment")
            seg_unresolved_eq_count += 1
        if dup_incl > 0:
            flags.append("duplicate_conflict_in_segment")
            seg_conflict_count += 1
        if sch_incl > 0:
            flags.append("schedule_order_conflict_in_segment")

        qual_strings[idx] = ";".join(flags) if flags else "ok"

    rc = pd.DataFrame(
        {
            "sample_id": pair_index["sample_id"].astype("string"),
            "current_reconstructed_seq": pair_index["reconstructed_seq_x"].astype("int64"),
            "destination_reconstructed_seq": pair_index["reconstructed_seq_y"].astype("int64"),
            "intermediate_scheduled_halts": inter_halts,
            "intermediate_non_nr_halts": inter_non_nr,
            "intermediate_unknown_zone_halts": inter_unk_zone,
            "zone_transition_count": zone_trans,
            "zone_path_complete": zone_complete,
            "current_distance_km": dist_x,
            "destination_distance_km": dist_y,
            "remaining_distance_km": rem_dist,
            "route_context_quality": pd.Series(qual_strings, dtype="string"),
        }
    )

    require(list(rc.columns) == ROUTE_CONTEXT_COLUMNS, f"route_context schema drift: {list(rc.columns)}")
    require(bny_inside_count == 0, f"15705 BNY on 2026-01-12 appeared inside {bny_inside_count} accepted pairs")

    rc_summary = {
        "rows": int(len(rc)),
        "samples_with_changed_halt_count_from_inferred_pt": int(samples_with_changed_halt_count),
        "bny_15705_2026_01_12_inside_accepted_pairs": int(bny_inside_count),
        "missing_distance_samples": int(missing_dist_count),
        "negative_distance_diff_samples": int(neg_dist_count),
        "incomplete_zone_path_samples": int(incomplete_zone_path_count),
        "unresolved_equal_time_in_segment_samples": int(seg_unresolved_eq_count),
        "duplicate_conflict_in_segment_samples": int(seg_conflict_count),
        "route_context_quality_counts": rc["route_context_quality"].value_counts().to_dict(),
    }

    log_checkpoint(
        checkpoints,
        step="5.build_route_context",
        input_rows=len(pair_index),
        output_rows=len(rc),
        expected_value="full-zone prefix counts; unsequenced & inferred PT excluded; 15705 BNY spans 0 accepted pairs",
        measured_value=f"rows={len(rc)}, changed_halts={samples_with_changed_halt_count}, unk_zone_paths={incomplete_zone_path_count}, seg_conflicts={seg_conflict_count}, miss_dist={missing_dist_count}",
        passed=True,
    )
    return rc, rc_summary


# ---------------------------------------------------------------------------
# STEP 6 — Build prediction_audit.parquet and column_policy.json
# ---------------------------------------------------------------------------
def step6_build_audit_and_column_policy(
    pair_index: pd.DataFrame,
    route_context: pd.DataFrame,
    checkpoints: list[dict[str, Any]],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build prediction_audit.parquet and strict role-keyed column_policy.json."""
    p = pair_index.merge(
        route_context[["sample_id", "route_context_quality", "zone_path_complete", "intermediate_unknown_zone_halts"]],
        on="sample_id",
        how="inner",
        validate="one_to_one",
    )

    audit = pd.DataFrame(
        {
            "sample_id": p["sample_id"].astype("string"),
            "train_no": p["train_no_x"].astype("string"),
            "journey_date": p["date_x"].astype("string"),
            "current_raw_csv_row_index": p["raw_csv_row_index_x"].astype("int64"),
            "destination_raw_csv_row_index": p["raw_csv_row_index_y"].astype("int64"),
            "current_original_seq": p["original_seq_x"].astype("int64"),
            "destination_original_seq": p["original_seq_y"].astype("int64"),
            "current_stage2a_obs_id": p["stage2a_obs_id_x"].astype("int64"),
            "destination_stage2a_obs_id": p["stage2a_obs_id_y"].astype("int64"),
            "current_dq_flags": p["dq_flags_x"].fillna("").astype("string"),
            "destination_dq_flags": p["dq_flags_y"].fillna("").astype("string"),
            "current_has_duplicate_shadow": p["dq_flags_x"].fillna("").str.contains("duplicate_shadow_quarantined").astype(bool),
            "destination_has_duplicate_shadow": p["dq_flags_y"].fillna("").str.contains("duplicate_shadow_quarantined").astype(bool),
            "destination_was_stale_trigger": p["stale"].astype(bool),
            "current_report_after_next_stop_arrival": p["flag_report_after_next_stop_arrival_x"].fillna(False).astype(bool),
            "destination_report_after_next_stop_arrival": p["flag_report_after_next_stop_arrival_y"].fillna(False).astype(bool),
            "current_report_before_act_departure": p["flag_report_before_act_departure_x"].fillna(False).astype(bool),
            "destination_report_before_act_departure": p["flag_report_before_act_departure_y"].fillna(False).astype(bool),
            "current_extreme_delay_or_early": (
                p["flag_extreme_delay_gt_720_x"].fillna(False) | p["flag_extreme_early_lt_minus30_x"].fillna(False)
            ).astype(bool),
            "destination_extreme_delay_or_early": (
                p["flag_extreme_delay_gt_720_y"].fillna(False) | p["flag_extreme_early_lt_minus30_y"].fillna(False)
            ).astype(bool),
            "timetable_assumption_note": pd.Series(
                ["recorded_schedules_as_of_assumption;reported_at_availability_proxy"] * len(p), dtype="string"
            ),
            "route_context_caveat": p["route_context_quality"].astype("string"),
            "route_unapproved_for_training": pd.Series([True] * len(p), dtype=bool),
        }
    )

    valid_roles = [
        "identifier_only",
        "prediction_time_available",
        "schedule_assumption_required",
        "route_availability_validation_required",
        "target_only",
        "audit_only",
        "prohibited_model_input",
    ]

    column_policy: dict[str, Any] = {
        "schema_version": "stage2b_column_policy_v1",
        "default_unclassified_policy": "DENIED (prohibited_model_input; no automatic numeric-column selection)",
        "valid_roles": valid_roles,
        "denylist_prohibited_categories": {
            "departure_fields": [
                "act_departure",
                "act_departure_date",
                "act_departure_ist",
                "reliable_act_departure_ist",
                "delay_departure_min",
                "calc_departure_delay_min",
                "departed",
                "origin_departure_status",
            ],
            "downstream_actuals": [
                "destination_actual_arrival_ist",
                "destination_reported_at_ist",
                "target_arrival_delay_min",
                "target_delay_change_min",
                "actual_remaining_min",
            ],
            "realised_durations_and_dwell": [
                "actual_dwell_min",
                "realised_segment_duration_min",
                "actual_remaining_min",
            ],
            "raw_volatile_station_fields": [
                "platform",
                "lat",
                "lng",
            ],
            "retrospective_flags_and_journey_aggregates": [
                "dq_flags",
                "current_dq_flags",
                "destination_dq_flags",
                "flag_report_after_next_stop_arrival",
                "flag_report_before_act_departure",
                "destination_was_stale_trigger",
                "total_route_confirmed_halts",
                "total_route_unreported_halts",
                "stale",
                "stale_witness_obs_id",
                "stale_witness_count",
            ],
        },
        "tables": {
            "prediction_context.parquet": {
                "sample_id": "identifier_only",
                "journey_id": "identifier_only",
                "trigger_id": "identifier_only",
                "destination_event_id": "identifier_only",
                "train_no": "prediction_time_available",
                "journey_date": "prediction_time_available",
                "train_type": "schedule_assumption_required",
                "current_station_code": "prediction_time_available",
                "destination_station_code": "schedule_assumption_required",
                "current_zone": "prediction_time_available",
                "destination_zone": "schedule_assumption_required",
                "current_original_seq": "schedule_assumption_required",
                "destination_original_seq": "schedule_assumption_required",
                "prediction_timestamp_ist": "prediction_time_available",
                "current_scheduled_arrival_ist": "schedule_assumption_required",
                "current_actual_arrival_ist": "prediction_time_available",
                "destination_scheduled_arrival_ist": "schedule_assumption_required",
                "current_delay_min": "schedule_assumption_required",
                "reporting_latency_min": "prediction_time_available",
                "scheduled_remaining_min": "schedule_assumption_required",
                "scheduled_segment_duration_min": "schedule_assumption_required",
            },
            "prediction_targets.parquet": {
                "sample_id": "identifier_only",
                "destination_event_id": "identifier_only",
                "destination_actual_arrival_ist": "target_only",
                "destination_reported_at_ist": "target_only",
                "target_arrival_delay_min": "target_only",
                "target_delay_change_min": "target_only",
                "actual_remaining_min": "target_only",
            },
            "route_context.parquet": {
                "sample_id": "identifier_only",
                "current_reconstructed_seq": "route_availability_validation_required",
                "destination_reconstructed_seq": "route_availability_validation_required",
                "intermediate_scheduled_halts": "route_availability_validation_required",
                "intermediate_non_nr_halts": "route_availability_validation_required",
                "intermediate_unknown_zone_halts": "route_availability_validation_required",
                "zone_transition_count": "route_availability_validation_required",
                "zone_path_complete": "route_availability_validation_required",
                "current_distance_km": "route_availability_validation_required",
                "destination_distance_km": "route_availability_validation_required",
                "remaining_distance_km": "route_availability_validation_required",
                "route_context_quality": "audit_only",
            },
            "prediction_audit.parquet": {
                col: ("identifier_only" if col == "sample_id" else "audit_only")
                for col in audit.columns
            },
            "stage2a_key_map.parquet": {
                "stage2a_obs_id": "audit_only",
                "stage2a_journey_id": "audit_only",
                "observation_id": "identifier_only",
                "journey_id": "identifier_only",
                "train_no": "audit_only",
                "date": "audit_only",
                "station_code": "audit_only",
                "original_seq": "audit_only",
                "raw_csv_row_index": "audit_only",
            },
            "pass_through_audit.parquet": {
                "observation_id": "identifier_only",
                "journey_id": "identifier_only",
                "stage2a_obs_id": "audit_only",
                "train_no": "audit_only",
                "journey_date": "audit_only",
                "raw_csv_row_index": "audit_only",
                "station_code": "audit_only",
                "station_name": "audit_only",
                "railway_zone": "audit_only",
                "original_seq": "audit_only",
                "reconstructed_seq": "audit_only",
                "halts_here": "audit_only",
                "halt_class": "audit_only",
                "reported": "audit_only",
                "source_sch_arrival_ist": "audit_only",
                "source_sch_departure_ist": "audit_only",
                "source_sch_hhmm": "audit_only",
                "inferred_pass_through": "audit_only",
                "classification": "audit_only",
                "reason": "audit_only",
                "timetable_source_mode": "audit_only",
                "timetable_member": "audit_only",
                "timetable_json_sha256": "audit_only",
                "profile_train_no": "audit_only",
                "profile_valid_from": "audit_only",
                "profile_valid_to": "audit_only",
                "profile_date_valid": "audit_only",
                "days_of_run_from_source": "audit_only",
                "days_of_run_numeric": "audit_only",
                "service_weekday_discrepancy": "audit_only",
                "ptt_stop_count": "audit_only",
                "wtt_stop_count": "audit_only",
                "ptt_match_count": "audit_only",
                "wtt_match_count": "audit_only",
                "wtt_serial_number": "audit_only",
                "wtt_sta_hhmm": "audit_only",
                "wtt_std_hhmm": "audit_only",
                "wtt_kms": "audit_only",
                "source_minus_wtt_sta_min": "audit_only",
                "source_minus_wtt_std_min": "audit_only",
                "wtt_timing_differs_from_source": "audit_only",
            },
            "rejected_time_pairs.parquet": {
                "sample_id": "identifier_only",
                "journey_id": "identifier_only",
                "trigger_id": "identifier_only",
                "destination_event_id": "identifier_only",
                "train_no": "audit_only",
                "journey_date": "audit_only",
                "current_station_code": "audit_only",
                "destination_station_code": "audit_only",
                "current_reconstructed_seq": "audit_only",
                "destination_reconstructed_seq": "audit_only",
                "prediction_timestamp_ist": "audit_only",
                "destination_actual_arrival_ist": "prohibited_model_input",
                "destination_reported_at_ist": "prohibited_model_input",
                "actual_remaining_min": "prohibited_model_input",
                "rejection_reason": "audit_only",
            },
        },
    }

    log_checkpoint(
        checkpoints,
        step="6.build_audit_and_column_policy",
        input_rows=len(pair_index),
        output_rows=len(audit),
        expected_value="audit table built; every column across all 7 tables classified under explicit policy",
        measured_value=f"audit_rows={len(audit)}, audit_cols={len(audit.columns)}, policy_tables={len(column_policy['tables'])}",
        passed=True,
    )
    return audit, column_policy


# ---------------------------------------------------------------------------
# STEP 7 — Run comprehensive pre-publish validation & sample traces
# ---------------------------------------------------------------------------
def _trace_record(row: pd.Series) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in row.items():
        if pd.isna(v):
            out[k] = None
        elif isinstance(v, (pd.Timestamp,)):
            out[k] = str(v)
        elif isinstance(v, (np.integer,)):
            out[k] = int(v)
        elif isinstance(v, (np.floating,)):
            out[k] = round(float(v), 6)
        elif isinstance(v, (np.bool_,)):
            out[k] = bool(v)
        else:
            out[k] = str(v)
    return out


def validate_four_sample_tables(
    ctx: pd.DataFrame,
    tgt: pd.DataFrame,
    rc: pd.DataFrame,
    audit: pd.DataFrame,
    X_canon: pd.DataFrame,
    Y_canon: pd.DataFrame,
    rejected_pairs: pd.DataFrame,
    stale_2a: pd.DataFrame,
    obs_canon: pd.DataFrame,
    column_policy: dict[str, Any],
) -> dict[str, Any]:
    """Validate all invariants across the four sample tables, nested-loop 12004 parity, and 7 traces."""
    # 1. Exact same unique sample_id set across all 4 tables, no join multiplication
    s_ctx = set(ctx["sample_id"].tolist())
    s_tgt = set(tgt["sample_id"].tolist())
    s_rc = set(rc["sample_id"].tolist())
    s_aud = set(audit["sample_id"].tolist())

    require(ctx["sample_id"].is_unique, "ctx sample_id not unique")
    require(tgt["sample_id"].is_unique, "tgt sample_id not unique")
    require(rc["sample_id"].is_unique, "rc sample_id not unique")
    require(audit["sample_id"].is_unique, "audit sample_id not unique")
    require(s_ctx == s_tgt == s_rc == s_aud, "sample_id mismatch across the four sample tables")

    # 2. Exact allowlist schema checks & column policy coverage
    require(list(ctx.columns) == PREDICTION_CONTEXT_ALLOWLIST, "ctx columns differ from allowlist")
    require(list(tgt.columns) == PREDICTION_TARGETS_ALLOWLIST, "tgt columns differ from allowlist")
    require(list(rc.columns) == ROUTE_CONTEXT_COLUMNS, "rc columns differ from expected schema")
    for tname, df_check in [
        ("prediction_context.parquet", ctx),
        ("prediction_targets.parquet", tgt),
        ("route_context.parquet", rc),
        ("prediction_audit.parquet", audit),
    ]:
        pol_cols = set(column_policy["tables"][tname].keys())
        df_cols = set(df_check.columns)
        require(pol_cols == df_cols, f"column_policy mismatch for {tname}: diff={pol_cols ^ df_cols}")

    # 3. Join all four by sample_id (never relying on row order)
    full = (
        ctx.merge(tgt, on="sample_id", how="inner", suffixes=("", "_tgt"), validate="one_to_one")
        .merge(rc, on="sample_id", how="inner", validate="one_to_one")
        .merge(audit[["sample_id", "route_context_caveat"]], on="sample_id", how="inner", validate="one_to_one")
    )
    require(len(full) == len(ctx), "Join multiplication across 4 tables")
    require(bool((full["destination_event_id"] == full["destination_event_id_tgt"]).all()), "destination_event_id mismatch")

    # 4. Approved endpoint membership, sequence ordering, time ordering x.a <= x.t < y.a <= y.t, no missing targets
    x_id_set = set(X_canon["observation_id"].tolist())
    y_id_set = set(Y_canon["observation_id"].tolist())
    require(set(full["trigger_id"].tolist()).issubset(x_id_set), "trigger_id not in approved X")
    require(set(full["destination_event_id"].tolist()).issubset(y_id_set), "destination_event_id not in approved Y")
    require(bool((full["current_reconstructed_seq"] < full["destination_reconstructed_seq"]).all()), "x.i < y.i violated")
    require(bool((full["current_actual_arrival_ist"] <= full["prediction_timestamp_ist"]).all()), "x.a <= x.t violated")
    require(bool((full["prediction_timestamp_ist"] < full["destination_actual_arrival_ist"]).all()), "x.t < y.a violated")
    require(bool((full["destination_actual_arrival_ist"] <= full["destination_reported_at_ist"]).all()), "y.a <= y.t violated")
    require(not bool(tgt.isna().any().any()), "Missing values in prediction_targets")

    # 5. Exact algebraic identities with atol=1e-8 min and rtol=0
    id1_err = np.abs((full["current_delay_min"] + full["target_delay_change_min"]) - full["target_arrival_delay_min"])
    id2_err = np.abs((full["scheduled_remaining_min"] + full["target_arrival_delay_min"]) - full["actual_remaining_min"])
    max_id1_err = float(id1_err.max())
    max_id2_err = float(id2_err.max())
    require(bool(np.allclose(full["current_delay_min"] + full["target_delay_change_min"], full["target_arrival_delay_min"], rtol=0.0, atol=IDENTITY_ATOL_MIN)), f"Identity 1 failed: max_err={max_id1_err}")
    require(bool(np.allclose(full["scheduled_remaining_min"] + full["target_arrival_delay_min"], full["actual_remaining_min"], rtol=0.0, atol=IDENTITY_ATOL_MIN)), f"Identity 2 failed: max_err={max_id2_err}")

    # 6. Independent nested-loop enumeration for Train 12004
    x_12004 = X_canon.loc[X_canon["train_no"] == "12004"].to_dict("records")
    y_12004 = Y_canon.loc[Y_canon["train_no"] == "12004"].to_dict("records")
    nested_ids: set[str] = set()
    for xr in x_12004:
        for yr in y_12004:
            if xr["journey_id"] != yr["journey_id"]:
                continue
            if int(xr["reconstructed_seq"]) >= int(yr["reconstructed_seq"]):
                continue
            if yr["reliable_act_arrival_ist"] <= xr["reported_at_ist"]:
                continue
            nested_ids.add(sha256_hex_utf8(f"{xr['observation_id']}->{yr['observation_id']}"))

    main_12004 = full.loc[full["train_no"] == "12004"]
    main_12004_ids = set(main_12004["sample_id"].tolist())
    require(nested_ids == main_12004_ids, f"12004 nested-loop mismatch: nested={len(nested_ids)}, main={len(main_12004_ids)}")

    # Train 12004 on 2025-12-01 GZB -> ON trace
    t12004_dec01 = main_12004.loc[main_12004["journey_date"] == "2025-12-01"]
    require(len(t12004_dec01) == 1, f"Expected 1 sample for 12004 on 2025-12-01, got {len(t12004_dec01)}")
    r12 = t12004_dec01.iloc[0]
    t12004_dec01_trace = _trace_record(r12)

    # 7. Seven diagnostic traces (smallest sample_id breaks ties; empty category shows 0)
    trace_cols = [
        "sample_id",
        "journey_id",
        "trigger_id",
        "destination_event_id",
        "train_no",
        "journey_date",
        "current_station_code",
        "destination_station_code",
        "current_reconstructed_seq",
        "destination_reconstructed_seq",
        "current_scheduled_arrival_ist",
        "current_actual_arrival_ist",
        "prediction_timestamp_ist",
        "destination_scheduled_arrival_ist",
        "destination_actual_arrival_ist",
        "destination_reported_at_ist",
        "current_delay_min",
        "target_arrival_delay_min",
        "target_delay_change_min",
        "scheduled_remaining_min",
        "actual_remaining_min",
        "intermediate_scheduled_halts",
        "intermediate_non_nr_halts",
        "current_distance_km",
        "destination_distance_km",
        "remaining_distance_km",
        "route_context_quality",
    ]

    def _pick_trace(sub_df: pd.DataFrame, sort_col: str | None = None, ascending: bool = True) -> dict[str, Any]:
        if sub_df.empty:
            return {"count": 0, "trace": None}
        if sort_col is not None:
            ordered = sub_df.sort_values([sort_col, "sample_id"], ascending=[ascending, True])
        else:
            ordered = sub_df.sort_values("sample_id", ascending=True)
        return {"count": int(len(sub_df)), "trace": _trace_record(ordered.iloc[0][trace_cols])}

    midnight_mask = (
        full["prediction_timestamp_ist"].dt.date != full["destination_actual_arrival_ist"].dt.date
    )
    overdue_mask = full["destination_scheduled_arrival_ist"] <= full["prediction_timestamp_ist"]
    missing_dist_mask = full["remaining_distance_km"].isna()

    # Stale 12371 BOY trace — confirm absent from X
    boy_obs = obs_canon.loc[
        (obs_canon["train_no"] == "12371")
        & (obs_canon["date"] == "2026-01-12")
        & (obs_canon["station_code"] == "BOY")
    ]
    require(len(boy_obs) == 1, f"Expected 1 BOY obs for 12371 on 2026-01-12, found {len(boy_obs)}")
    boy_id = str(boy_obs.iloc[0]["observation_id"])
    boy_in_x = boy_id in x_id_set
    boy_in_y = boy_id in y_id_set
    require(not boy_in_x, "Stale 12371 BOY trigger unexpectedly present in X")

    boy_stale_row = stale_2a.loc[
        (stale_2a["train_no"] == "12371")
        & (stale_2a["date"] == "2026-01-12")
        & (stale_2a["station_code"] == "BOY")
    ].iloc[0]
    boy_as_dest_count = int((full["destination_event_id"] == boy_id).sum())

    rej_trace = (
        {
            "count": int(len(rejected_pairs)),
            "trace": _trace_record(rejected_pairs.sort_values("sample_id").iloc[0]),
        }
        if len(rejected_pairs)
        else {"count": 0, "trace": None}
    )

    traces = {
        "max_target_delay": _pick_trace(full, sort_col="target_arrival_delay_min", ascending=False),
        "greatest_recovery": _pick_trace(full, sort_col="target_delay_change_min", ascending=True),
        "midnight_crossing": _pick_trace(full.loc[midnight_mask]),
        "overdue_schedule": _pick_trace(full.loc[overdue_mask]),
        "missing_distance": _pick_trace(full.loc[missing_dist_mask]),
        "rejected_time_pair": rej_trace,
        "stale_12371_boy": {
            "observation_id": boy_id,
            "stage2a_obs_id": int(boy_stale_row["obs_id"]),
            "present_in_X": bool(boy_in_x),
            "present_in_Y": bool(boy_in_y),
            "samples_as_trigger": int((full["trigger_id"] == boy_id).sum()),
            "samples_as_destination": boy_as_dest_count,
            "actual_arrival_ist": str(boy_stale_row["reliable_act_arrival_ist"]),
            "reported_at_ist": str(boy_stale_row["reported_at_ist"]),
            "witness_station_code": str(boy_stale_row["stale_witness_station_code"]),
            "witness_reported_at_ist": str(boy_stale_row["stale_witness_reported_at_ist"]),
        },
    }

    # Distribution quantiles (min / p05 / median / p95 / max) for report
    def _quant(s: pd.Series) -> dict[str, Any]:
        clean = s.dropna()
        if clean.empty:
            return {"count": 0, "missing": int(s.isna().sum())}
        return {
            "count": int(len(clean)),
            "missing": int(s.isna().sum()),
            "min": round(float(clean.min()), 4),
            "p05": round(float(clean.quantile(0.05)), 4),
            "median": round(float(clean.median()), 4),
            "p95": round(float(clean.quantile(0.95)), 4),
            "max": round(float(clean.max()), 4),
        }

    distributions = {
        "current_delay_min": _quant(full["current_delay_min"]),
        "target_arrival_delay_min": _quant(full["target_arrival_delay_min"]),
        "target_delay_change_min": _quant(full["target_delay_change_min"]),
        "reporting_latency_min": _quant(full["reporting_latency_min"]),
        "scheduled_remaining_min": _quant(full["scheduled_remaining_min"]),
        "scheduled_segment_duration_min": _quant(full["scheduled_segment_duration_min"]),
        "actual_remaining_min": _quant(full["actual_remaining_min"]),
        "remaining_distance_km": _quant(full["remaining_distance_km"]),
        "intermediate_scheduled_halts": _quant(full["intermediate_scheduled_halts"]),
        "intermediate_non_nr_halts": _quant(full["intermediate_non_nr_halts"]),
        "samples_per_train": _quant(full.groupby("train_no").size()),
        "samples_per_journey": _quant(full.groupby("journey_id").size()),
        "samples_per_trigger": _quant(full.groupby("trigger_id").size()),
        "samples_per_destination_event": _quant(full.groupby("destination_event_id").size()),
    }

    missing_counts = {
        "prediction_context": {c: int(ctx[c].isna().sum()) for c in ctx.columns},
        "prediction_targets": {c: int(tgt[c].isna().sum()) for c in tgt.columns},
        "route_context": {c: int(rc[c].isna().sum()) for c in rc.columns},
        "prediction_audit": {c: int(audit[c].isna().sum()) for c in audit.columns},
    }

    return {
        "sample_count": int(len(full)),
        "identity1_max_abs_err_min": max_id1_err,
        "identity2_max_abs_err_min": max_id2_err,
        "train_12004_nested_loop_parity": {
            "nested_loop_count": int(len(nested_ids)),
            "main_join_count": int(len(main_12004_ids)),
            "exact_set_match": True,
            "station_pairs": {
                f"{k[0]}->{k[1]}": int(v)
                for k, v in main_12004.groupby(["current_station_code", "destination_station_code"]).size().items()
            },
            "dec01_2025_trace": t12004_dec01_trace,
        },
        "traces": traces,
        "distributions": distributions,
        "missing_counts": missing_counts,
    }


def step7_run_prepublish_validation(
    tables: dict[str, pd.DataFrame],
    X_canon: pd.DataFrame,
    Y_canon: pd.DataFrame,
    stale_2a: pd.DataFrame,
    obs_canon: pd.DataFrame,
    column_policy: dict[str, Any],
    checkpoints: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run all Step 7 invariants before publishing outputs."""
    val = validate_four_sample_tables(
        ctx=tables["prediction_context.parquet"],
        tgt=tables["prediction_targets.parquet"],
        rc=tables["route_context.parquet"],
        audit=tables["prediction_audit.parquet"],
        X_canon=X_canon,
        Y_canon=Y_canon,
        rejected_pairs=tables["rejected_time_pairs.parquet"],
        stale_2a=stale_2a,
        obs_canon=obs_canon,
        column_policy=column_policy,
    )
    log_checkpoint(
        checkpoints,
        step="7.prepublish_validation",
        input_rows=val["sample_count"],
        output_rows=val["sample_count"],
        expected_value="4-table ID parity, identities <= 1e-8 min (rtol=0), 12004 nested-loop parity, BOY absent from X",
        measured_value=f"samples={val['sample_count']}, id1_err={val['identity1_max_abs_err_min']:.2e}, id2_err={val['identity2_max_abs_err_min']:.2e}, 12004={val['train_12004_nested_loop_parity']['main_join_count']}",
        passed=True,
    )
    return val


# ---------------------------------------------------------------------------
# STEP 8 — Stage in temp dir, validate, publish, reload, checksum
# ---------------------------------------------------------------------------
def write_stage2b_checksums(include_report: bool = True) -> Path:
    """Write data/v2/metadata/stage2/SHA256SUMS.stage2b using repository-relative paths."""
    files_to_hash: list[Path] = [
        STAGE2B_SCRIPT_PATH,
        STAGE2B_META_DIR / "column_policy.json",
        STAGE2B_META_DIR / "stage2b_summary.json",
    ]
    if STAGE2B_TEST_PATH.exists():
        files_to_hash.append(STAGE2B_TEST_PATH)
    if include_report and STAGE2B_REPORT_PATH.exists():
        files_to_hash.append(STAGE2B_REPORT_PATH)
    for fname in ALL_STAGE2B_PARQUETS:
        files_to_hash.append(STAGE2B_SAMPLES_DIR / fname)

    lines: list[str] = []
    for p in sorted(files_to_hash, key=lambda x: x.relative_to(REPO_ROOT).as_posix()):
        require(p.exists(), f"Missing Stage 2B file for checksum: {p}")
        rel = p.relative_to(REPO_ROOT).as_posix()
        lines.append(f"{sha256_file(p)}  {rel}")

    sums_path = STAGE2B_META_DIR / "SHA256SUMS.stage2b"
    sums_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sums_path


def run_unit_tests() -> dict[str, Any]:
    if not STAGE2B_TEST_PATH.exists():
        return {"ran": False, "reason": "test script not yet present"}
    cmd = [
        sys.executable,
        "-m",
        "unittest",
        "discover",
        "-s",
        str(STAGE2B_TEST_PATH.parent),
        "-p",
        STAGE2B_TEST_PATH.name,
        "-v",
    ]
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
    return {
        "ran": True,
        "command": " ".join(cmd),
        "returncode": int(proc.returncode),
        "passed": proc.returncode == 0,
        "stderr_tail": proc.stderr.strip().splitlines()[-20:],
    }


def step8_stage_publish_and_reload(
    tables: dict[str, pd.DataFrame],
    column_policy: dict[str, Any],
    summary_payload: dict[str, Any],
    X_canon: pd.DataFrame,
    Y_canon: pd.DataFrame,
    stale_2a: pd.DataFrame,
    obs_canon: pd.DataFrame,
    checkpoints: list[dict[str, Any]],
    allow_overwrite: bool = False,
) -> dict[str, Any]:
    """Write all outputs to a temp staging directory, validate reloaded copies, then publish atomically."""
    # Guard against silently overwriting a previously approved different run
    existing_published = [
        p for p in ([STAGE2B_SAMPLES_DIR / fn for fn in ALL_STAGE2B_PARQUETS] + [STAGE2B_META_DIR / "SHA256SUMS.stage2b"])
        if p.exists()
    ]
    if existing_published and not allow_overwrite:
        raise FileExistsError(
            f"Refusing to overwrite previously published Stage 2B outputs ({len(existing_published)} files exist). "
            f"Pass --allow-overwrite only if intentionally rebuilding an unapproved run."
        )

    STAGE2B_SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    STAGE2B_META_DIR.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="stage2b_staging_", dir=str(V2_ROOT / "stage2")) as tmp_root_str:
        tmp_root = Path(tmp_root_str)
        tmp_samples = tmp_root / "samples"
        tmp_meta = tmp_root / "meta"
        tmp_samples.mkdir(parents=True, exist_ok=True)
        tmp_meta.mkdir(parents=True, exist_ok=True)

        # Write all 7 Parquets to temp directory
        for fname in ALL_STAGE2B_PARQUETS:
            tables[fname].to_parquet(tmp_samples / fname, index=False)

        (tmp_meta / "column_policy.json").write_text(
            json.dumps(column_policy, indent=2) + "\n", encoding="utf-8"
        )

        # Reload from temp directory and validate BEFORE publishing
        rel_ctx = pd.read_parquet(tmp_samples / "prediction_context.parquet")
        rel_tgt = pd.read_parquet(tmp_samples / "prediction_targets.parquet")
        rel_rc = pd.read_parquet(tmp_samples / "route_context.parquet")
        rel_aud = pd.read_parquet(tmp_samples / "prediction_audit.parquet")
        rel_km = pd.read_parquet(tmp_samples / "stage2a_key_map.parquet")
        rel_pt = pd.read_parquet(tmp_samples / "pass_through_audit.parquet")
        rel_rej = pd.read_parquet(tmp_samples / "rejected_time_pairs.parquet")

        _ = validate_four_sample_tables(
            ctx=rel_ctx,
            tgt=rel_tgt,
            rc=rel_rc,
            audit=rel_aud,
            X_canon=X_canon,
            Y_canon=Y_canon,
            rejected_pairs=rel_rej,
            stale_2a=stale_2a,
            obs_canon=obs_canon,
            column_policy=column_policy,
        )

        # Check the two observation-level auxiliary tables
        require(len(rel_km) == len(obs_canon) and rel_km["observation_id"].is_unique, "Reloaded stage2a_key_map failed observation-level check")
        require(rel_pt["observation_id"].is_unique and set(rel_pt["observation_id"]).issubset(set(rel_km["observation_id"])), "Reloaded pass_through_audit failed observation-level check")
        require(set(rel_pt["observation_id"]).isdisjoint(set(X_canon["observation_id"])), "Reloaded pass_through_audit overlaps X")
        require(set(rel_pt["observation_id"]).isdisjoint(set(Y_canon["observation_id"])), "Reloaded pass_through_audit overlaps Y")
        require("sample_id" not in rel_km.columns and "sample_id" not in rel_pt.columns, "Auxiliary observation tables must not contain sample_id")

        # Publish validated files into final destinations
        for fname in ALL_STAGE2B_PARQUETS:
            shutil.move(str(tmp_samples / fname), str(STAGE2B_SAMPLES_DIR / fname))
        shutil.move(str(tmp_meta / "column_policy.json"), str(STAGE2B_META_DIR / "column_policy.json"))

    # Final reload verification from published directory
    pub_ctx = pd.read_parquet(STAGE2B_SAMPLES_DIR / "prediction_context.parquet")
    pub_tgt = pd.read_parquet(STAGE2B_SAMPLES_DIR / "prediction_targets.parquet")
    pub_rc = pd.read_parquet(STAGE2B_SAMPLES_DIR / "route_context.parquet")
    pub_aud = pd.read_parquet(STAGE2B_SAMPLES_DIR / "prediction_audit.parquet")
    pub_km = pd.read_parquet(STAGE2B_SAMPLES_DIR / "stage2a_key_map.parquet")
    pub_pt = pd.read_parquet(STAGE2B_SAMPLES_DIR / "pass_through_audit.parquet")
    pub_rej = pd.read_parquet(STAGE2B_SAMPLES_DIR / "rejected_time_pairs.parquet")

    pub_val = validate_four_sample_tables(
        ctx=pub_ctx,
        tgt=pub_tgt,
        rc=pub_rc,
        audit=pub_aud,
        X_canon=X_canon,
        Y_canon=Y_canon,
        rejected_pairs=pub_rej,
        stale_2a=stale_2a,
        obs_canon=obs_canon,
        column_policy=column_policy,
    )
    require(len(pub_km) == len(obs_canon) and pub_km["observation_id"].is_unique, "Published key_map check failed")
    require(pub_pt["observation_id"].is_unique, "Published pass_through_audit check failed")

    log_checkpoint(
        checkpoints,
        step="8.publish_and_reload_verify",
        input_rows=len(pub_ctx),
        output_rows=len(ALL_STAGE2B_PARQUETS),
        expected_value="temp-staged, published cleanly, reloaded & verified (4 sample + 2 obs aux + 1 rejected)",
        measured_value=f"sample_rows={len(pub_ctx)}, key_map={len(pub_km)}, pt_audit={len(pub_pt)}, rejected={len(pub_rej)}",
        passed=True,
    )

    artifact_meta: dict[str, Any] = {}
    for fname in ALL_STAGE2B_PARQUETS:
        p = STAGE2B_SAMPLES_DIR / fname
        df_tmp = tables[fname]
        artifact_meta[p.relative_to(REPO_ROOT).as_posix()] = {
            "rows": int(len(df_tmp)),
            "cols": int(len(df_tmp.columns)),
            "bytes": int(p.stat().st_size),
            "sha256": sha256_file(p),
        }
    for extra in [
        STAGE2B_META_DIR / "column_policy.json",
        STAGE2B_SCRIPT_PATH,
        STAGE2B_TEST_PATH,
        STAGE2B_REPORT_PATH,
    ]:
        if extra.exists():
            artifact_meta[extra.relative_to(REPO_ROOT).as_posix()] = {
                "bytes": int(extra.stat().st_size),
                "sha256": sha256_file(extra),
            }

    summary_payload["checkpoints"] = checkpoints
    summary_payload["reloaded_published_validation"] = {
        "passed": True,
        "sample_count": pub_val["sample_count"],
        "identity1_max_abs_err_min": pub_val["identity1_max_abs_err_min"],
        "identity2_max_abs_err_min": pub_val["identity2_max_abs_err_min"],
    }
    summary_payload["output_artifacts"] = artifact_meta

    summary_path = STAGE2B_META_DIR / "stage2b_summary.json"
    summary_path.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
    sums_path = write_stage2b_checksums(include_report=STAGE2B_REPORT_PATH.exists())
    return {"summary_path": summary_path, "sums_path": sums_path}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Stage 2B: Build one row per prediction with strict provenance, audits, and zero splits."
    )
    parser.add_argument(
        "--allow-overwrite",
        action="store_true",
        help="Allow rebuilding if Stage 2B outputs already exist (refused by default to protect approved runs).",
    )
    parser.add_argument(
        "--update-checksums-only",
        action="store_true",
        help="Refresh stage2b_summary.json test/artifact hashes and SHA256SUMS.stage2b after writing the report.",
    )
    parser.add_argument(
        "--skip-tests",
        action="store_true",
        help="Skip executing scripts/v2/test_stage2b_build_samples.py after publishing.",
    )
    args = parser.parse_args()

    summary_path = STAGE2B_META_DIR / "stage2b_summary.json"
    if args.update_checksums_only:
        require(summary_path.exists(), f"Summary missing: {summary_path}")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if not args.skip_tests:
            test_res = run_unit_tests()
            summary["unit_tests"] = test_res
            require(bool(test_res.get("passed", False)), f"Unit tests failed: {test_res.get('stderr_tail')}")
        summary["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
        artifact_meta = summary.get("output_artifacts", {})
        for extra in [
            STAGE2B_META_DIR / "column_policy.json",
            STAGE2B_SCRIPT_PATH,
            STAGE2B_TEST_PATH,
            STAGE2B_REPORT_PATH,
        ]:
            if extra.exists():
                artifact_meta[extra.relative_to(REPO_ROOT).as_posix()] = {
                    "bytes": int(extra.stat().st_size),
                    "sha256": sha256_file(extra),
                }
        for fname in ALL_STAGE2B_PARQUETS:
            p = STAGE2B_SAMPLES_DIR / fname
            rel = p.relative_to(REPO_ROOT).as_posix()
            prev = artifact_meta.get(rel, {})
            artifact_meta[rel] = {
                "rows": prev.get("rows"),
                "cols": prev.get("cols"),
                "bytes": int(p.stat().st_size),
                "sha256": sha256_file(p),
            }
        summary["output_artifacts"] = dict(sorted(artifact_meta.items()))
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        sums_path = write_stage2b_checksums(include_report=True)
        print(f"Refreshed {summary_path} and {sums_path}")
        return 0

    t0 = time.monotonic()
    checkpoints: list[dict[str, Any]] = []
    print("=== Fog Mode | Stage 2B | Build one row per prediction ===")

    # Step 1
    s1 = step1_load_and_check_inputs(checkpoints)

    # Step 1a
    s1a = step1a_normalize_identifiers(
        obs_full=s1["obs_full"],
        X_raw=s1["X_raw"],
        Y_raw=s1["Y_raw"],
        checkpoints=checkpoints,
    )

    # Step 1b
    pt_audit, pt_summary = step1b_audit_pass_throughs(
        obs_canon=s1a["obs_canon"],
        X_canon=s1a["X_canon"],
        Y_canon=s1a["Y_canon"],
        checkpoints=checkpoints,
    )

    # Step 2
    s2 = step2_enumerate_and_filter_pairs(
        X_canon=s1a["X_canon"],
        Y_canon=s1a["Y_canon"],
        checkpoints=checkpoints,
    )

    # Step 3
    pred_ctx = step3_build_prediction_context(s2["pair_index"], checkpoints)

    # Step 4
    pred_tgt = step4_build_prediction_targets(s2["pair_index"], pred_ctx, checkpoints)

    # Step 5
    route_ctx, rc_summary = step5_build_route_context(
        pair_index=s2["pair_index"],
        obs_canon=s1a["obs_canon"],
        pass_through_audit=pt_audit,
        checkpoints=checkpoints,
    )

    # Step 6
    pred_audit, column_policy = step6_build_audit_and_column_policy(
        pair_index=s2["pair_index"],
        route_context=route_ctx,
        checkpoints=checkpoints,
    )

    tables = {
        "prediction_context.parquet": pred_ctx,
        "prediction_targets.parquet": pred_tgt,
        "route_context.parquet": route_ctx,
        "prediction_audit.parquet": pred_audit,
        "stage2a_key_map.parquet": s1a["key_map"],
        "pass_through_audit.parquet": pt_audit,
        "rejected_time_pairs.parquet": s2["rejected_time_pairs"],
    }

    # Step 7
    val_summary = step7_run_prepublish_validation(
        tables=tables,
        X_canon=s1a["X_canon"],
        Y_canon=s1a["Y_canon"],
        stale_2a=s1["stale_2a"],
        obs_canon=s1a["obs_canon"],
        column_policy=column_policy,
        checkpoints=checkpoints,
    )

    # Step 8
    summary_payload: dict[str, Any] = {
        "stage": "Fog_Mode_Stage_2B",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "reproduction_command": "py scripts/v2/stage2b_build_samples.py",
        "environment": {
            "python": platform.python_version(),
            "executable": sys.executable,
            "platform": platform.platform(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "pyarrow": pyarrow.__version__,
        },
        "input_verification": {
            "stage1": s1["stage1_checksums"],
            "stage2a": s1["stage2a_checksums"],
            "ntes_snapshot": pt_summary["ntes_provenance"],
        },
        "pair_waterfall": {
            "B01_downstream_pairs_before_time_check": s2["b01_count"],
            "rejected_y_a_le_x_t": s2["rejected_count"],
            "B02_valid_pairs": s2["b02_count"],
            "distinct_trigger_observations": s2["distinct_triggers"],
            "distinct_destination_observations": s2["distinct_destinations"],
            "distinct_journeys": s2["distinct_journeys"],
            "overdue_destination_schedule_y_s_le_x_t": s2["overdue_y_s_le_x_t"],
        },
        "pass_through_audit_summary": pt_summary,
        "route_context_summary": rc_summary,
        "validation": val_summary,
        "unit_tests": {"ran": False},
    }

    pub_paths = step8_stage_publish_and_reload(
        tables=tables,
        column_policy=column_policy,
        summary_payload=summary_payload,
        X_canon=s1a["X_canon"],
        Y_canon=s1a["Y_canon"],
        stale_2a=s1["stale_2a"],
        obs_canon=s1a["obs_canon"],
        checkpoints=checkpoints,
        allow_overwrite=args.allow_overwrite,
    )

    if not args.skip_tests and STAGE2B_TEST_PATH.exists():
        test_res = run_unit_tests()
        summary_payload["unit_tests"] = test_res
        summary_path.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
        write_stage2b_checksums(include_report=STAGE2B_REPORT_PATH.exists())
        print(f"  Unit tests: passed={test_res['passed']} (rc={test_res['returncode']})")
        require(bool(test_res["passed"]), f"Unit tests failed: {test_res.get('stderr_tail')}")

    print(f"Stage 2B completed in {round(time.monotonic() - t0, 2)}s. Summary: {pub_paths['summary_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
