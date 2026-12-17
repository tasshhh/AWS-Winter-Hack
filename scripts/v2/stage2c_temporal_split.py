"""Fog Mode | Stage 2C | Split whole journeys and verify time boundaries.

Executes Steps 1 through 8 in exact numbered order:
  1.  Verify Stage 1, 2A, and 2B checksums (with in-memory CRLF/LF diagnostic on mismatch),
      load Stage 2B four sample tables, and assemble the minimum split input.
  1a. Validate 2A -> 2B key conversion, pair re-enumeration, stale-trigger absence,
      and pass-through audit before using any split.
  2.  Reduce to one record per journey (first_t, last_t, sample_count, destination_count).
  3.  Run 7 synthetic boundary unit tests at B1/B2 ± 1 microsecond, then assign whole journeys.
  4.  Map journey split assignment back to all samples (validated many-to-one join).
  5.  Stage 6 manifest Parquets into a temp directory, validate via standalone
      scripts/v2/validate_stage2.py (subprocess — zero shared imports), then publish
      atomically into data/v2/stage2/splits/.
  6.  Independently validate final disk outputs via standalone validate_stage2.py.
  7.  Produce descriptive coverage reports per split (including quarantine).
  7a. Produce separate retrospective diagnostics (lead seconds, hypothetical pub delays,
      train/dest concentration, >24h delays, 15558 LKO->AY calendar trace).
  8.  Write stage2c_summary.json, stage2_validation_results.json, and SHA256SUMS.stage2c.

All runtime checks use explicit ``if not ...: raise ValueError(...)`` so they still execute
under ``python -O``. Expected benchmark counts live strictly in tests.

Usage:
    py scripts/v2/stage2c_temporal_split.py
    py scripts/v2/validate_stage2.py --splits-dir data/v2/stage2/splits
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import tempfile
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
STAGE2C_SPLITS_DIR = V2_ROOT / "stage2" / "splits"

STAGE2C_SCRIPT_PATH = REPO_ROOT / "scripts" / "v2" / "stage2c_temporal_split.py"
VALIDATE_SCRIPT_PATH = REPO_ROOT / "scripts" / "v2" / "validate_stage2.py"
STAGE2C_TEST_PATH = REPO_ROOT / "scripts" / "v2" / "test_stage2c_and_validate.py"
STAGE2C_REPORT_PATH = REPO_ROOT / "docs" / "v2_stage2c_temporal_validation.md"
STAGE2_DATA_DICT_PATH = STAGE2_META_DIR / "stage2_data_dictionary.md"

B1_IST = pd.Timestamp("2026-01-01 00:00:00", tz="Asia/Kolkata")
B2_IST = pd.Timestamp("2026-01-16 00:00:00", tz="Asia/Kolkata")

SPLIT_ORDER = ["train", "validation", "test", "boundary_quarantine"]

SPLIT_MANIFEST_FILES = [
    "journey_split_manifest.parquet",
    "sample_split_manifest.parquet",
    "train_sample_ids.parquet",
    "validation_sample_ids.parquet",
    "test_sample_ids.parquet",
    "boundary_quarantine.parquet",
]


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
    require(passed, f"Checkpoint {step} failed: expected={expected_value}, measured={measured_value}")


def verify_manifest_strict(manifest_path: Path, base_dir: Path) -> dict[str, Any]:
    """Verify raw SHA-256 hashes; expose failures first and run in-memory CRLF vs LF check on text/script mismatch."""
    require(manifest_path.exists(), f"Checksum manifest not found: {manifest_path}")
    verified: dict[str, dict[str, Any]] = {}
    failures: list[dict[str, Any]] = []

    for raw_line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        require(len(parts) == 2, f"Malformed checksum line in {manifest_path}: {raw_line!r}")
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
                diag["crlf_vs_lf_alone_explains_mismatch"] = (lf_sha == expected_sha) or (crlf_sha == expected_sha)
                diag["in_memory_lf_sha256"] = lf_sha
                diag["in_memory_crlf_sha256"] = crlf_sha
            failures.append(diag)
        else:
            verified[rel_path] = {"bytes": len(raw), "sha256": actual_sha}

    if failures:
        raise ValueError(f"Manifest verification FAILED for {manifest_path}: {json.dumps(failures[:5], indent=2)}")

    return {
        "manifest": manifest_path.relative_to(REPO_ROOT).as_posix(),
        "base_dir": base_dir.relative_to(REPO_ROOT).as_posix() if base_dir != REPO_ROOT else ".",
        "files_verified": len(verified),
        "files": verified,
    }


def _assert_kolkata_nonnull(series: pd.Series, col_name: str) -> None:
    tz = getattr(series.dt, "tz", None)
    require(tz is not None and str(tz) == "Asia/Kolkata", f"{col_name} must be Asia/Kolkata tz-aware (got {tz})")
    require(not bool(series.isna().any()), f"{col_name} has missing timestamps")


# ---------------------------------------------------------------------------
# STEP 1 — Verify upstream checksums & assemble minimum split input
# ---------------------------------------------------------------------------
def step1_verify_and_assemble_input(checkpoints: list[dict[str, Any]]) -> dict[str, Any]:
    s1_chk = verify_manifest_strict(STAGE1_SUMS_PATH, V2_ROOT)
    s2a_chk = verify_manifest_strict(STAGE2A_SUMS_PATH, REPO_ROOT)
    s2b_chk = verify_manifest_strict(STAGE2B_SUMS_PATH, REPO_ROOT)

    log_checkpoint(
        checkpoints,
        step="1.verify_upstream_checksums",
        input_rows=None,
        output_rows=s1_chk["files_verified"] + s2a_chk["files_verified"] + s2b_chk["files_verified"],
        expected_value="all Stage 1, 2A, and 2B manifests verified cleanly",
        measured_value=f"stage1={s1_chk['files_verified']}, stage2a={s2a_chk['files_verified']}, stage2b={s2b_chk['files_verified']}",
        passed=True,
    )

    ctx = pd.read_parquet(STAGE2B_SAMPLES_DIR / "prediction_context.parquet")
    tgt = pd.read_parquet(STAGE2B_SAMPLES_DIR / "prediction_targets.parquet")
    rc = pd.read_parquet(STAGE2B_SAMPLES_DIR / "route_context.parquet")
    aud = pd.read_parquet(STAGE2B_SAMPLES_DIR / "prediction_audit.parquet")

    ctx["train_no"] = ctx["train_no"].astype(str)
    for name, df in [("ctx", ctx), ("tgt", tgt), ("rc", rc), ("aud", aud)]:
        require(df["sample_id"].is_unique, f"{name}.sample_id not unique")
        require(not bool(df["sample_id"].isna().any()), f"{name}.sample_id contains nulls")

    s_ctx = set(ctx["sample_id"].tolist())
    require(s_ctx == set(tgt["sample_id"].tolist()), "ctx vs tgt sample_id mismatch")
    require(s_ctx == set(rc["sample_id"].tolist()), "ctx vs rc sample_id mismatch")
    require(s_ctx == set(aud["sample_id"].tolist()), "ctx vs aud sample_id mismatch")

    joined = ctx.merge(tgt, on="sample_id", how="inner", suffixes=("", "_tgt"), validate="one_to_one")
    require(len(joined) == len(ctx), "ctx<->tgt 1:1 join size mismatch")
    require(bool((joined["destination_event_id"] == joined["destination_event_id_tgt"]).all()), "destination_event_id disagrees across ctx and tgt")
    require(not bool(joined[["sample_id", "journey_id", "trigger_id", "destination_event_id"]].isna().any().any()), "Missing keys in split input")

    _assert_kolkata_nonnull(joined["prediction_timestamp_ist"], "prediction_timestamp_ist")
    _assert_kolkata_nonnull(joined["destination_reported_at_ist"], "destination_reported_at_ist")
    _assert_kolkata_nonnull(joined["destination_actual_arrival_ist"], "destination_actual_arrival_ist")
    _assert_kolkata_nonnull(joined["destination_scheduled_arrival_ist"], "destination_scheduled_arrival_ist")

    split_input = joined[
        [
            "sample_id",
            "journey_id",
            "trigger_id",
            "destination_event_id",
            "prediction_timestamp_ist",
            "destination_reported_at_ist",
        ]
    ].copy()

    log_checkpoint(
        checkpoints,
        step="1.assemble_minimum_split_input",
        input_rows=len(ctx),
        output_rows=len(split_input),
        expected_value="4 sample tables share exact unique sample_id set; tz-aware non-null timestamps",
        measured_value=f"samples={len(split_input)}, journeys={int(split_input['journey_id'].nunique())}, dest_events={int(split_input['destination_event_id'].nunique())}",
        passed=True,
    )

    return {
        "upstream_checksums": {"stage1": s1_chk, "stage2a": s2a_chk, "stage2b": s2b_chk},
        "ctx": ctx,
        "tgt": tgt,
        "rc": rc,
        "aud": aud,
        "split_input": split_input,
    }


# ---------------------------------------------------------------------------
# STEP 1a — Validate 2A -> 2B key conversion before using any split
# ---------------------------------------------------------------------------
def step1a_validate_key_conversion(
    ctx: pd.DataFrame,
    tgt: pd.DataFrame,
    rc: pd.DataFrame,
    aud: pd.DataFrame,
    checkpoints: list[dict[str, Any]],
) -> dict[str, Any]:
    km = pd.read_parquet(STAGE2B_SAMPLES_DIR / "stage2a_key_map.parquet")
    pt = pd.read_parquet(STAGE2B_SAMPLES_DIR / "pass_through_audit.parquet")
    rej = pd.read_parquet(STAGE2B_SAMPLES_DIR / "rejected_time_pairs.parquet")

    obs_2a = pd.read_parquet(STAGE2A_ELIG_DIR / "observation_eligibility.parquet")
    x_2a = pd.read_parquet(STAGE2A_ELIG_DIR / "eligible_primary_triggers.parquet")
    y_2a = pd.read_parquet(STAGE2A_ELIG_DIR / "eligible_primary_destinations.parquet")

    for df in [km, obs_2a]:
        df["train_no"] = df["train_no"].astype(str)
        df["date"] = df["date"].astype(str)
        df["station_code"] = df["station_code"].astype(str)

    join_keys = ["train_no", "date", "raw_csv_row_index"]
    m = obs_2a.merge(km, on=join_keys, how="inner", suffixes=("_2a", "_km"), validate="one_to_one")
    require(len(m) == len(obs_2a) == len(km), f"2A<->key_map 1:1 join mismatch: {len(m)} vs {len(obs_2a)} vs {len(km)}")
    require(bool((m["station_code_2a"] == m["station_code_km"]).all()), "station_code mismatch in key_map")
    seq_eq = (m["original_seq_2a"].isna() & m["original_seq_km"].isna()) | (m["original_seq_2a"] == m["original_seq_km"])
    require(bool(seq_eq.all()), "original_seq mismatch in key_map")
    require(bool((m["obs_id"] == m["stage2a_obs_id"]).all()), "stage2a_obs_id != obs_id")
    require(bool((m["stage2a_journey_id"] == (m["train_no"] + "_" + m["date"])).all()), "stage2a_journey_id != train_no + '_' + date")

    # Independent reconstruction of canonical keys
    recomp_jid = m["train_no"] + "|" + m["date"]
    seq_nn = m["original_seq_2a"].dropna()
    require(bool(((seq_nn % 1) == 0).all()), "Non-integral original_seq in 2A")
    seq_str = m["original_seq_2a"].map(lambda v: "NA" if pd.isna(v) else str(int(v)))
    recomp_oid = recomp_jid + "|" + m["station_code_2a"] + "|" + seq_str
    require(bool((m["journey_id_km"] == recomp_jid).all()), "journey_id mismatch vs canonical formula")
    require(bool((m["observation_id"] == recomp_oid).all()), "observation_id mismatch vs canonical formula")
    require(m["observation_id"].is_unique, "Canonical observation_id not unique")
    bij = m[["stage2a_journey_id", "journey_id_km"]].drop_duplicates()
    require(len(bij) == m["journey_id_km"].nunique() == m["stage2a_journey_id"].nunique(), "Journey ID bijection failed")

    # Map trigger_id and destination_event_id separately & verify SHA-256 sample_id
    obs_to_canon = m.set_index("obs_id")["observation_id"].to_dict()
    x_set = {obs_to_canon[int(v)] for v in x_2a["obs_id"].tolist()}
    y_set = {obs_to_canon[int(v)] for v in y_2a["obs_id"].tolist()}
    require(set(ctx["trigger_id"].tolist()).issubset(x_set), "trigger_id not in approved 2A X")
    require(set(ctx["destination_event_id"].tolist()).issubset(y_set), "destination_event_id not in approved 2A Y")

    recomp_sids = [
        sha256_utf8(f"{tr}->{de}")
        for tr, de in zip(ctx["trigger_id"].tolist(), ctx["destination_event_id"].tolist())
    ]
    require(recomp_sids == ctx["sample_id"].tolist(), "sample_id SHA-256 mismatch")

    # Independently enumerate downstream pairs from 2A and compare accepted + rejected sets + timestamps
    x_e = x_2a[["obs_id", "journey_id", "reconstructed_seq", "reported_at_ist"]].copy()
    x_e["trigger_id"] = x_e["obs_id"].map(obs_to_canon)
    y_e = y_2a[["obs_id", "journey_id", "reconstructed_seq", "reliable_act_arrival_ist", "reported_at_ist"]].copy()
    y_e["destination_event_id"] = y_e["obs_id"].map(obs_to_canon)

    ep = x_e.merge(y_e, on="journey_id", suffixes=("_x", "_y"))
    ep = ep.loc[ep["reconstructed_seq_x"] < ep["reconstructed_seq_y"]].copy()
    ep["sample_id"] = [
        sha256_utf8(f"{tr}->{de}")
        for tr, de in zip(ep["trigger_id"].tolist(), ep["destination_event_id"].tolist())
    ]
    ep_rej = ep.loc[ep["reliable_act_arrival_ist"] <= ep["reported_at_ist_x"]]
    ep_acc = ep.loc[ep["reliable_act_arrival_ist"] > ep["reported_at_ist_x"]]

    require(set(ep_acc["sample_id"]) == set(ctx["sample_id"]), "Re-enumerated accepted pair set != ctx")
    require(set(ep_rej["sample_id"]) == set(rej["sample_id"]), "Re-enumerated rejected pair set != rej")

    acc_ts = ep_acc[["sample_id", "reported_at_ist_x", "reliable_act_arrival_ist"]].merge(
        ctx[["sample_id", "prediction_timestamp_ist"]].merge(
            tgt[["sample_id", "destination_actual_arrival_ist"]], on="sample_id", validate="one_to_one"
        ),
        on="sample_id",
        validate="one_to_one",
    )
    require(bool((acc_ts["reported_at_ist_x"] == acc_ts["prediction_timestamp_ist"]).all()), "Accepted prediction_timestamp_ist mismatch")
    require(bool((acc_ts["reliable_act_arrival_ist"] == acc_ts["destination_actual_arrival_ist"]).all()), "Accepted destination_actual_arrival_ist mismatch")

    rej_ts = ep_rej[["sample_id", "reported_at_ist_x", "reliable_act_arrival_ist"]].merge(
        rej[["sample_id", "prediction_timestamp_ist", "destination_actual_arrival_ist"]],
        on="sample_id",
        validate="one_to_one",
    )
    require(bool((rej_ts["reported_at_ist_x"] == rej_ts["prediction_timestamp_ist"]).all()), "Rejected prediction_timestamp_ist mismatch")
    require(bool((rej_ts["reliable_act_arrival_ist"] == rej_ts["destination_actual_arrival_ist"]).all()), "Rejected destination_actual_arrival_ist mismatch")

    # Confirm zero stale triggers and count stale destinations
    stale_set = set(m.loc[m["stale"], "observation_id"].tolist())
    require(set(ctx["trigger_id"].tolist()).isdisjoint(stale_set), "Stale trigger present in Stage 2B triggers")
    stale_dest_samples = int(ctx["destination_event_id"].isin(stale_set).sum())
    require(stale_dest_samples == int(aud["destination_was_stale_trigger"].sum()), "audit stale destination flag mismatch")

    # Pass-through audit & unknown-zone paths check
    require(pt["observation_id"].is_unique, "Duplicate observation_id in pass_through_audit")
    pt_set = set(pt["observation_id"].tolist())
    require(pt_set.isdisjoint(x_set) and pt_set.isdisjoint(y_set), "Pass-through candidate is a primary endpoint")
    unk_paths = int((~rc["zone_path_complete"]).sum())

    summary_1a = {
        "key_map_rows": int(len(km)),
        "canonical_journeys": int(m["journey_id_km"].nunique()),
        "re_enumerated_candidate_pairs": int(len(ep)),
        "re_enumerated_rejected_pairs": int(len(ep_rej)),
        "re_enumerated_accepted_pairs": int(len(ep_acc)),
        "stale_triggers_in_samples": 0,
        "samples_with_stale_destination": stale_dest_samples,
        "pass_through_candidates": int(len(pt)),
        "pass_through_classifications": pt["classification"].value_counts().to_dict(),
        "unknown_zone_paths": unk_paths,
    }

    log_checkpoint(
        checkpoints,
        step="1a.validate_2a_to_2b_key_conversion",
        input_rows=len(obs_2a),
        output_rows=len(ep_acc),
        expected_value="1:1 key bijection, exact 2A pair & timestamp match, 0 stale triggers, 0 PT in X/Y",
        measured_value=f"km={len(km)}, B01={len(ep)}, rej={len(ep_rej)}, B02={len(ep_acc)}, stale_dest={stale_dest_samples}, pt={len(pt)}, unk_paths={unk_paths}",
        passed=True,
    )
    return summary_1a


# ---------------------------------------------------------------------------
# STEP 2 — Reduce to one record per journey
# ---------------------------------------------------------------------------
def step2_reduce_to_journeys(
    split_input: pd.DataFrame,
    checkpoints: list[dict[str, Any]],
) -> pd.DataFrame:
    journeys = (
        split_input.groupby("journey_id", sort=True)
        .agg(
            first_t=("prediction_timestamp_ist", "min"),
            last_t=("destination_reported_at_ist", "max"),
            sample_count=("sample_id", "size"),
            destination_count=("destination_event_id", "nunique"),
        )
        .reset_index()
    )
    require(journeys["journey_id"].is_unique, "Duplicate journey_id after reduction")
    require(bool((journeys["first_t"] < journeys["last_t"]).all()), "Journey violates first_t < last_t")
    require(int(journeys["sample_count"].sum()) == len(split_input), "Journey sample_count sum != total samples")

    log_checkpoint(
        checkpoints,
        step="2.reduce_to_one_record_per_journey",
        input_rows=len(split_input),
        output_rows=len(journeys),
        expected_value="1 row per journey_id, all first_t < last_t",
        measured_value=f"journeys={len(journeys)}, sum_samples={int(journeys['sample_count'].sum())}",
        passed=True,
    )
    return journeys


# ---------------------------------------------------------------------------
# STEP 3 — Synthetic boundary unit tests, then assign entire journeys
# ---------------------------------------------------------------------------
def classify_journey_interval(
    first_t: pd.Timestamp,
    last_t: pd.Timestamp,
    b1: pd.Timestamp = B1_IST,
    b2: pd.Timestamp = B2_IST,
) -> tuple[str, str | None]:
    """Apply exact Stage 2C split branches in order and record spanned boundary for quarantine."""
    if last_t < b1:
        return "train", None
    elif first_t >= b1 and last_t < b2:
        return "validation", None
    elif first_t >= b2:
        return "test", None
    else:
        spans_b1 = (first_t < b1) and (last_t >= b1)
        spans_b2 = (first_t < b2) and (last_t >= b2)
        if spans_b1 and spans_b2:
            return "boundary_quarantine", "spans_B1_and_B2"
        elif spans_b1:
            return "boundary_quarantine", "spans_B1"
        elif spans_b2:
            return "boundary_quarantine", "spans_B2"
        else:
            raise ValueError(f"Unexpected boundary_quarantine interval: first_t={first_t}, last_t={last_t}")


def run_synthetic_boundary_unit_tests() -> list[dict[str, Any]]:
    """Run the 7 mandatory microsecond boundary unit tests BEFORE touching real journeys."""
    u = pd.Timedelta(microseconds=1)
    cases = [
        ("B1 - 2u .. B1 - u", B1_IST - 2 * u, B1_IST - u, "train", None),
        ("B1 - u .. B1", B1_IST - u, B1_IST, "boundary_quarantine", "spans_B1"),
        ("B1 .. B1 + u", B1_IST, B1_IST + u, "validation", None),
        ("B2 - 2u .. B2 - u", B2_IST - 2 * u, B2_IST - u, "validation", None),
        ("B2 - u .. B2", B2_IST - u, B2_IST, "boundary_quarantine", "spans_B2"),
        ("B2 .. B2 + u", B2_IST, B2_IST + u, "test", None),
        ("B1 - u .. B2 + u", B1_IST - u, B2_IST + u, "boundary_quarantine", "spans_B1_and_B2"),
    ]
    results: list[dict[str, Any]] = []
    for label, ft, lt, exp_split, exp_reason in cases:
        got_split, got_reason = classify_journey_interval(ft, lt)
        passed = (got_split == exp_split) and (got_reason == exp_reason)
        results.append(
            {
                "case": label,
                "first_t": str(ft),
                "last_t": str(lt),
                "expected_split": exp_split,
                "measured_split": got_split,
                "expected_reason": exp_reason,
                "measured_reason": got_reason,
                "passed": passed,
            }
        )
        require(passed, f"Synthetic boundary test failed for {label}: got ({got_split}, {got_reason})")
    return results


def step3_test_and_assign_journeys(
    journeys: pd.DataFrame,
    checkpoints: list[dict[str, Any]],
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    boundary_tests = run_synthetic_boundary_unit_tests()
    log_checkpoint(
        checkpoints,
        step="3.synthetic_boundary_tests",
        input_rows=len(boundary_tests),
        output_rows=len(boundary_tests),
        expected_value="7/7 synthetic B1/B2 ± 1us boundary tests pass",
        measured_value=f"{sum(1 for t in boundary_tests if t['passed'])}/{len(boundary_tests)} passed",
        passed=True,
    )

    out = journeys.copy()
    splits: list[str] = []
    reasons: list[str | None] = []
    for ft, lt in zip(out["first_t"].tolist(), out["last_t"].tolist()):
        sp, rsn = classify_journey_interval(ft, lt)
        splits.append(sp)
        reasons.append(rsn)

    out["split"] = pd.Series(splits, dtype="string")
    out["boundary_reason"] = pd.Series(reasons, dtype="string")
    out = out.sort_values(["journey_id"]).reset_index(drop=True)

    feb_completions = int((out["last_t"] >= pd.Timestamp("2026-02-01 00:00:00", tz="Asia/Kolkata")).sum())
    counts = out["split"].value_counts().to_dict()
    log_checkpoint(
        checkpoints,
        step="3.assign_whole_journeys",
        input_rows=len(journeys),
        output_rows=len(out),
        expected_value="every journey assigned exactly one split; Feb completions preserved",
        measured_value=f"{counts}, feb_completions={feb_completions}",
        passed=True,
    )
    return out, boundary_tests


# ---------------------------------------------------------------------------
# STEP 4 — Map journey assignment back to samples
# ---------------------------------------------------------------------------
def step4_map_splits_to_samples(
    split_input: pd.DataFrame,
    journey_manifest: pd.DataFrame,
    checkpoints: list[dict[str, Any]],
) -> pd.DataFrame:
    sample_manifest = split_input[["sample_id", "journey_id", "trigger_id", "destination_event_id"]].merge(
        journey_manifest[["journey_id", "split"]],
        on="journey_id",
        how="inner",
        validate="many_to_one",
    )
    require(len(sample_manifest) == len(split_input), "Sample split mapping row count mismatch")
    require(not bool(sample_manifest["split"].isna().any()), "Unassigned sample split detected")
    require(sample_manifest["sample_id"].is_unique, "Duplicate sample_id after split mapping")

    sample_manifest = sample_manifest.sort_values(["split", "journey_id", "sample_id"]).reset_index(drop=True)

    log_checkpoint(
        checkpoints,
        step="4.map_journey_splits_to_samples",
        input_rows=len(split_input),
        output_rows=len(sample_manifest),
        expected_value="validated many-to-one join; every sample receives exactly one split",
        measured_value=sample_manifest["split"].value_counts().to_dict(),
        passed=True,
    )
    return sample_manifest


# ---------------------------------------------------------------------------
# STEP 5 & 6 — Stage manifests in temp dir, validate independently, publish & revalidate
# ---------------------------------------------------------------------------
def _invoke_standalone_validator(splits_dir: Path, write_json: Path | None = None) -> dict[str, Any]:
    cmd = [sys.executable, str(VALIDATE_SCRIPT_PATH), "--splits-dir", str(splits_dir)]
    if write_json is not None:
        cmd.extend(["--write-json", str(write_json)])
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Standalone validator FAILED on {splits_dir} (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return {
        "command": " ".join(cmd),
        "returncode": int(proc.returncode),
        "stdout": proc.stdout.strip(),
    }


def step5_and_6_stage_validate_and_publish(
    journey_manifest: pd.DataFrame,
    sample_manifest: pd.DataFrame,
    checkpoints: list[dict[str, Any]],
    allow_overwrite: bool = False,
) -> dict[str, Any]:
    existing = [
        p for p in ([STAGE2C_SPLITS_DIR / fn for fn in SPLIT_MANIFEST_FILES] + [STAGE2_META_DIR / "SHA256SUMS.stage2c"])
        if p.exists()
    ]
    if existing and not allow_overwrite:
        raise FileExistsError(
            f"Refusing to overwrite previously published Stage 2C outputs ({len(existing)} files exist). "
            f"Pass --allow-overwrite only if intentionally rebuilding an unapproved run."
        )

    train_ids = (
        sample_manifest.loc[sample_manifest["split"] == "train", ["sample_id"]]
        .sort_values("sample_id")
        .reset_index(drop=True)
    )
    val_ids = (
        sample_manifest.loc[sample_manifest["split"] == "validation", ["sample_id"]]
        .sort_values("sample_id")
        .reset_index(drop=True)
    )
    test_ids = (
        sample_manifest.loc[sample_manifest["split"] == "test", ["sample_id"]]
        .sort_values("sample_id")
        .reset_index(drop=True)
    )
    bq_df = (
        sample_manifest.loc[sample_manifest["split"] == "boundary_quarantine", ["sample_id", "journey_id"]]
        .merge(
            journey_manifest[["journey_id", "first_t", "last_t", "boundary_reason"]],
            on="journey_id",
            how="inner",
            validate="many_to_one",
        )
        .sort_values(["journey_id", "sample_id"])
        .reset_index(drop=True)
    )

    manifests = {
        "journey_split_manifest.parquet": journey_manifest,
        "sample_split_manifest.parquet": sample_manifest,
        "train_sample_ids.parquet": train_ids,
        "validation_sample_ids.parquet": val_ids,
        "test_sample_ids.parquet": test_ids,
        "boundary_quarantine.parquet": bq_df,
    }

    STAGE2C_SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    STAGE2_META_DIR.mkdir(parents=True, exist_ok=True)

    # Write to temp staging dir and validate with standalone validate_stage2.py BEFORE publishing
    with tempfile.TemporaryDirectory(prefix="stage2c_staging_", dir=str(V2_ROOT / "stage2")) as tmp_str:
        tmp_splits = Path(tmp_str) / "splits"
        tmp_splits.mkdir(parents=True, exist_ok=True)
        for fname, df in manifests.items():
            df.to_parquet(tmp_splits / fname, index=False)

        staged_val = _invoke_standalone_validator(tmp_splits)
        log_checkpoint(
            checkpoints,
            step="5.stage_and_prepublish_independent_validate",
            input_rows=len(sample_manifest),
            output_rows=len(SPLIT_MANIFEST_FILES),
            expected_value="standalone validate_stage2.py passes on temp staging directory",
            measured_value=staged_val["stdout"],
            passed=True,
        )

        # Publish atomically from validated staging dir into final data/v2/stage2/splits/
        for fname in SPLIT_MANIFEST_FILES:
            shutil.move(str(tmp_splits / fname), str(STAGE2C_SPLITS_DIR / fname))

    # Step 6: Independently validate FINAL published paths and write stage2_validation_results.json
    val_json_path = STAGE2_META_DIR / "stage2_validation_results.json"
    final_val = _invoke_standalone_validator(STAGE2C_SPLITS_DIR, write_json=val_json_path)
    log_checkpoint(
        checkpoints,
        step="6.independent_validate_published_outputs",
        input_rows=len(sample_manifest),
        output_rows=len(SPLIT_MANIFEST_FILES),
        expected_value="standalone validate_stage2.py passes on final data/v2/stage2/splits/",
        measured_value=final_val["stdout"],
        passed=True,
    )

    return {
        "manifests": manifests,
        "staged_validation": staged_val,
        "final_validation": final_val,
        "validation_results_path": val_json_path,
    }


# ---------------------------------------------------------------------------
# STEP 7 & 7a — Descriptive coverage reports & retrospective diagnostics
# ---------------------------------------------------------------------------
def _quantiles(series: pd.Series) -> dict[str, Any]:
    clean = series.dropna()
    if clean.empty:
        return {"count": 0, "missing": int(series.isna().sum())}
    return {
        "count": int(len(clean)),
        "missing": int(series.isna().sum()),
        "min": round(float(clean.min()), 4),
        "p05": round(float(clean.quantile(0.05)), 4),
        "median": round(float(clean.median()), 4),
        "p95": round(float(clean.quantile(0.95)), 4),
        "max": round(float(clean.max()), 4),
    }


def _scheduled_remaining_buckets(s: pd.Series) -> dict[str, int]:
    b = {
        "<=0": int((s <= 0).sum()),
        "(0,30]": int(((s > 0) & (s <= 30)).sum()),
        "(30,60]": int(((s > 30) & (s <= 60)).sum()),
        "(60,120]": int(((s > 60) & (s <= 120)).sum()),
        "(120,240]": int(((s > 120) & (s <= 240)).sum()),
        "(240,360]": int(((s > 240) & (s <= 360)).sum()),
        ">360": int((s > 360).sum()),
    }
    require(sum(b.values()) == len(s), f"Scheduled remaining buckets sum {sum(b.values())} != {len(s)}")
    return b


def step7_and_7a_coverage_and_retrospective_diagnostics(
    ctx: pd.DataFrame,
    tgt: pd.DataFrame,
    rc: pd.DataFrame,
    sample_manifest: pd.DataFrame,
    journey_manifest: pd.DataFrame,
    checkpoints: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    full = (
        ctx.merge(tgt, on="sample_id", suffixes=("", "_tgt"), validate="one_to_one")
        .merge(rc, on="sample_id", validate="one_to_one")
        .merge(sample_manifest[["sample_id", "split"]], on="sample_id", validate="one_to_one")
    )
    full["overdue"] = full["destination_scheduled_arrival_ist"] <= full["prediction_timestamp_ist"]
    full["pred_day_ist"] = full["prediction_timestamp_ist"].dt.strftime("%Y-%m-%d")
    full["curr_train_st"] = full["train_no"].astype(str) + "|" + full["current_station_code"].astype(str)
    full["dest_train_st"] = full["train_no"].astype(str) + "|" + full["destination_station_code"].astype(str)
    full["known_cross_zone"] = full["zone_transition_count"] > 0

    # Training sets for unseen-in-training checks (separate per endpoint!)
    tr_df = full.loc[full["split"] == "train"]
    tr_trains = set(tr_df["train_no"].unique().tolist())
    tr_curr_st = set(tr_df["current_station_code"].unique().tolist())
    tr_dest_st = set(tr_df["destination_station_code"].unique().tolist())
    tr_curr_ts = set(tr_df["curr_train_st"].unique().tolist())
    tr_dest_ts = set(tr_df["dest_train_st"].unique().tolist())

    per_split: dict[str, Any] = {}
    for sp in SPLIT_ORDER:
        sub = full.loc[full["split"] == sp]
        buckets = _scheduled_remaining_buckets(sub["scheduled_remaining_min"])

        unseen_vs_train = None
        if sp in {"validation", "test"}:
            unseen_vs_train = {
                "trains_unseen_in_train": int(len(set(sub["train_no"].unique()) - tr_trains)),
                "current_stations_unseen_in_train": int(len(set(sub["current_station_code"].unique()) - tr_curr_st)),
                "destination_stations_unseen_in_train": int(len(set(sub["destination_station_code"].unique()) - tr_dest_st)),
                "current_train_station_combos_unseen_in_train": int(len(set(sub["curr_train_st"].unique()) - tr_curr_ts)),
                "destination_train_station_combos_unseen_in_train": int(len(set(sub["dest_train_st"].unique()) - tr_dest_ts)),
                "samples_with_unseen_current_train_station": int((~sub["curr_train_st"].isin(tr_curr_ts)).sum()),
                "samples_with_unseen_destination_train_station": int((~sub["dest_train_st"].isin(tr_dest_ts)).sum()),
            }

        per_split[sp] = {
            "samples": int(len(sub)),
            "triggers": int(sub["trigger_id"].nunique()),
            "destination_events": int(sub["destination_event_id"].nunique()),
            "journeys": int(sub["journey_id"].nunique()),
            "trains": int(sub["train_no"].nunique()),
            "current_stations": int(sub["current_station_code"].nunique()),
            "destination_stations": int(sub["destination_station_code"].nunique()),
            "current_train_station_combos": int(sub["curr_train_st"].nunique()),
            "destination_train_station_combos": int(sub["dest_train_st"].nunique()),
            "overdue_schedules": int(sub["overdue"].sum()),
            "train_12004_samples": int((sub["train_no"] == "12004").sum()),
            "min_prediction_timestamp_ist": str(sub["prediction_timestamp_ist"].min()),
            "max_prediction_timestamp_ist": str(sub["prediction_timestamp_ist"].max()),
            "min_destination_reported_at_ist": str(sub["destination_reported_at_ist"].min()),
            "max_destination_reported_at_ist": str(sub["destination_reported_at_ist"].max()),
            "unseen_in_training": unseen_vs_train,
            "missing_remaining_distance": int(sub["remaining_distance_km"].isna().sum()),
            "known_cross_zone_segments": int(sub["known_cross_zone"].sum()),
            "current_early_lt_minus30": int((sub["current_delay_min"] < -30).sum()),
            "target_early_lt_minus30": int((sub["target_arrival_delay_min"] < -30).sum()),
            "current_delay_gt_720": int((sub["current_delay_min"] > 720).sum()),
            "target_delay_gt_720": int((sub["target_arrival_delay_min"] > 720).sum()),
            "scheduled_remaining_buckets": buckets,
            "samples_per_ist_prediction_day": {
                str(k): int(v) for k, v in sub["pred_day_ist"].value_counts().sort_index().items()
            },
            "samples_per_train_quantiles": _quantiles(sub.groupby("train_no").size()),
            "samples_per_journey_quantiles": _quantiles(sub.groupby("journey_id").size()),
            "samples_per_destination_event_quantiles": _quantiles(sub.groupby("destination_event_id").size()),
            "quantiles": {
                "current_delay_min": _quantiles(sub["current_delay_min"]),
                "target_arrival_delay_min": _quantiles(sub["target_arrival_delay_min"]),
                "target_delay_change_min": _quantiles(sub["target_delay_change_min"]),
                "scheduled_remaining_min": _quantiles(sub["scheduled_remaining_min"]),
                "actual_remaining_min_retrospective_only": _quantiles(sub["actual_remaining_min"]),
            },
        }

    # Excluding boundary_quarantine totals
    non_q = full.loc[full["split"] != "boundary_quarantine"]
    non_q_summary = {
        "samples": int(len(non_q)),
        "triggers": int(non_q["trigger_id"].nunique()),
        "destination_events": int(non_q["destination_event_id"].nunique()),
        "journeys": int(non_q["journey_id"].nunique()),
        "trains": int(non_q["train_no"].nunique()),
        "current_stations": int(non_q["current_station_code"].nunique()),
        "destination_stations": int(non_q["destination_station_code"].nunique()),
        "overdue_schedules": int(non_q["overdue"].sum()),
        "train_12004_gzb_to_on_samples": int(
            ((non_q["train_no"] == "12004") & (non_q["current_station_code"] == "GZB") & (non_q["destination_station_code"] == "ON")).sum()
        ),
        "quarantined_journeys_by_boundary": journey_manifest.loc[
            journey_manifest["split"] == "boundary_quarantine", "boundary_reason"
        ].value_counts().to_dict(),
        "february_2026_completions_preserved": int(
            (journey_manifest["last_t"] >= pd.Timestamp("2026-02-01 00:00:00", tz="Asia/Kolkata")).sum()
        ),
    }

    coverage_report = {
        "per_split": per_split,
        "excluding_boundary_quarantine": non_q_summary,
    }

    log_checkpoint(
        checkpoints,
        step="7.descriptive_coverage_reports",
        input_rows=len(full),
        output_rows=len(per_split),
        expected_value="all 4 splits covered, bucket sums verified, separate endpoint unseen counts computed",
        measured_value=f"non_quarantine_samples={non_q_summary['samples']}, journeys={non_q_summary['journeys']}, dest_stations={non_q_summary['destination_stations']}",
        passed=True,
    )

    # Step 7a: Separate retrospective diagnostics (diagnostic only — never drops samples or selects inputs)
    full["lead_seconds"] = (full["destination_actual_arrival_ist"] - full["prediction_timestamp_ist"]).dt.total_seconds()

    def _lead_stats(df_sub: pd.DataFrame) -> dict[str, Any]:
        ls = df_sub["lead_seconds"]
        n = len(df_sub)
        return {
            "total_samples": int(n),
            "lt_1s": int(((ls > 0) & (ls < 1.0)).sum()),
            "lt_60s_precision_sensitive": int(((ls > 0) & (ls < 60.0)).sum()),
            "lt_300s": int(((ls > 0) & (ls < 300.0)).sum()),
            "lt_900s": int(((ls > 0) & (ls < 900.0)).sum()),
            "positive_after_1min_pub_delay": int((ls > 60.0).sum()),
            "positive_after_5min_pub_delay": int((ls > 300.0).sum()),
            "positive_after_15min_pub_delay": int((ls > 900.0).sum()),
        }

    min_lead_idx = full["lead_seconds"].idxmin()
    r_min = full.loc[min_lead_idx]
    min_lead_detail = {
        "lead_seconds": round(float(r_min["lead_seconds"]), 6),
        "sample_id": str(r_min["sample_id"]),
        "train_no": str(r_min["train_no"]),
        "journey_id": str(r_min["journey_id"]),
        "journey_date": str(r_min["journey_date"]),
        "current_station_code": str(r_min["current_station_code"]),
        "destination_station_code": str(r_min["destination_station_code"]),
        "split": str(r_min["split"]),
        "prediction_timestamp_ist": str(r_min["prediction_timestamp_ist"]),
        "destination_actual_arrival_ist": str(r_min["destination_actual_arrival_ist"]),
    }

    # Concentration by train & destination event (before boundary exclusion)
    train_counts = full["train_no"].value_counts()
    top10_trains = [
        {"train_no": str(tno), "samples": int(cnt), "share_pct": round(cnt / len(full) * 100.0, 3)}
        for tno, cnt in train_counts.head(10).items()
    ]
    c_13009 = int(train_counts.get("13009", 0))
    c_13010 = int(train_counts.get("13010", 0))

    dest_counts = full["destination_event_id"].value_counts()
    dest_station_counts = full["destination_station_code"].value_counts()
    top10_dest_stations = [
        {"station_code": str(st), "samples": int(cnt), "share_pct": round(cnt / len(full) * 100.0, 3)}
        for st, cnt in dest_station_counts.head(10).items()
    ]

    # Absolute arrival delays > 24h (> 1440 min) by unique event and by sample
    gt24_curr = full["current_delay_min"].abs() > 1440.0
    gt24_targ = full["target_arrival_delay_min"].abs() > 1440.0
    gt24_any = gt24_curr | gt24_targ

    # Trace calendar dates for 15558 LKO -> AY on 2026-01-06 from full Stage 1 R
    R = pd.read_parquet(STAGE1_ROUTES_PATH)
    R["train_no"] = R["train_no"].astype(str)
    R["date"] = R["date"].astype(str)
    r_15558 = R.loc[(R["train_no"] == "15558") & (R["date"] == "2026-01-06")].sort_values("route_display_order")
    trace_15558_stops = [
        {
            "reconstructed_seq": None if pd.isna(r["reconstructed_seq"]) else int(r["reconstructed_seq"]),
            "station_code": str(r["station_code"]),
            "railway_zone": str(r["railway_zone"]),
            "reported": int(r["reported"]),
            "sch_arrival_date": str(r["sch_arrival_date"]),
            "sch_arrival": str(r["sch_arrival"]),
            "act_arrival_date": None if pd.isna(r["act_arrival_date"]) else str(r["act_arrival_date"]),
            "act_arrival": None if pd.isna(r["act_arrival"]) else str(r["act_arrival"]),
            "reported_at_ist": None if pd.isna(r["reported_at_ist"]) else str(r["reported_at_ist"]),
            "calc_arrival_delay_min": None if pd.isna(r["calc_arrival_delay_min"]) else float(r["calc_arrival_delay_min"]),
        }
        for _, r in r_15558.iterrows()
    ]
    s_15558 = full.loc[
        (full["journey_id"] == "15558|2026-01-06")
        & (full["current_station_code"] == "LKO")
        & (full["destination_station_code"] == "AY")
    ].iloc[0]

    retrospective_diag = {
        "purpose_note": (
            "Retrospective audit diagnostics only. Never used to drop samples, change split membership, "
            "or select features/thresholds/models."
        ),
        "lead_seconds_all_before_quarantine": _lead_stats(full),
        "lead_seconds_by_split": {sp: _lead_stats(full.loc[full["split"] == sp]) for sp in SPLIT_ORDER},
        "minimum_recorded_lead": min_lead_detail,
        "concentration_before_quarantine": {
            "train_13009_samples": c_13009,
            "train_13010_samples": c_13010,
            "trains_13009_plus_13010_samples": c_13009 + c_13010,
            "trains_13009_plus_13010_share_pct": round((c_13009 + c_13010) / len(full) * 100.0, 3),
            "top_10_trains": top10_trains,
            "top_10_destination_stations": top10_dest_stations,
            "samples_per_destination_event_quantiles_all": _quantiles(dest_counts),
        },
        "delays_gt_24h_1440m": {
            "target_abs_delay_gt_1440_samples": int(gt24_targ.sum()),
            "target_abs_delay_gt_1440_unique_dest_events": int(full.loc[gt24_targ, "destination_event_id"].nunique()),
            "current_abs_delay_gt_1440_samples": int(gt24_curr.sum()),
            "current_abs_delay_gt_1440_unique_trigger_events": int(full.loc[gt24_curr, "trigger_id"].nunique()),
            "either_abs_delay_gt_1440_samples": int(gt24_any.sum()),
            "trace_15558_2026_01_06_LKO_to_AY": {
                "sample_id": str(s_15558["sample_id"]),
                "split": str(s_15558["split"]),
                "current_scheduled_arrival_ist": str(s_15558["current_scheduled_arrival_ist"]),
                "current_actual_arrival_ist": str(s_15558["current_actual_arrival_ist"]),
                "prediction_timestamp_ist": str(s_15558["prediction_timestamp_ist"]),
                "destination_scheduled_arrival_ist": str(s_15558["destination_scheduled_arrival_ist"]),
                "destination_actual_arrival_ist": str(s_15558["destination_actual_arrival_ist"]),
                "destination_reported_at_ist": str(s_15558["destination_reported_at_ist"]),
                "current_delay_min": float(s_15558["current_delay_min"]),
                "target_arrival_delay_min": float(s_15558["target_arrival_delay_min"]),
                "full_journey_calendar_trace": trace_15558_stops,
            },
        },
    }

    log_checkpoint(
        checkpoints,
        step="7a.retrospective_diagnostics",
        input_rows=len(full),
        output_rows=len(full),
        expected_value="exact lead seconds, pub-delay stress check, concentration, >24h trace computed without modifying samples",
        measured_value=f"min_lead={min_lead_detail['lead_seconds']}s, lt60s={retrospective_diag['lead_seconds_all_before_quarantine']['lt_60s_precision_sensitive']}, 13009+13010={c_13009 + c_13010}",
        passed=True,
    )
    return coverage_report, retrospective_diag


# ---------------------------------------------------------------------------
# STEP 8 — Checksums & summary refresh
# ---------------------------------------------------------------------------
def write_stage2c_checksums(include_docs: bool = True) -> Path:
    files_to_hash: list[Path] = [
        STAGE2C_SCRIPT_PATH,
        VALIDATE_SCRIPT_PATH,
        STAGE2_META_DIR / "stage2c_summary.json",
        STAGE2_META_DIR / "stage2_validation_results.json",
    ]
    if STAGE2C_TEST_PATH.exists():
        files_to_hash.append(STAGE2C_TEST_PATH)
    if include_docs and STAGE2_DATA_DICT_PATH.exists():
        files_to_hash.append(STAGE2_DATA_DICT_PATH)
    if include_docs and STAGE2C_REPORT_PATH.exists():
        files_to_hash.append(STAGE2C_REPORT_PATH)
    for fname in SPLIT_MANIFEST_FILES:
        files_to_hash.append(STAGE2C_SPLITS_DIR / fname)

    lines: list[str] = []
    for p in sorted(files_to_hash, key=lambda x: x.relative_to(REPO_ROOT).as_posix()):
        require(p.exists(), f"Missing Stage 2C artifact for checksum: {p}")
        rel = p.relative_to(REPO_ROOT).as_posix()
        lines.append(f"{sha256_file(p)}  {rel}")

    sums_path = STAGE2_META_DIR / "SHA256SUMS.stage2c"
    sums_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sums_path


def run_unit_tests() -> dict[str, Any]:
    if not STAGE2C_TEST_PATH.exists():
        return {"ran": False, "reason": "test script not yet present"}
    cmd = [
        sys.executable,
        "-m",
        "unittest",
        "discover",
        "-s",
        str(STAGE2C_TEST_PATH.parent),
        "-p",
        STAGE2C_TEST_PATH.name,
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


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Stage 2C: Whole-journey temporal split and independent Stage 2 validation."
    )
    parser.add_argument(
        "--allow-overwrite",
        action="store_true",
        help="Allow rebuilding if Stage 2C split outputs already exist.",
    )
    parser.add_argument(
        "--update-checksums-only",
        action="store_true",
        help="Refresh stage2c_summary.json artifact/test entries and SHA256SUMS.stage2c after writing docs.",
    )
    parser.add_argument(
        "--skip-tests",
        action="store_true",
        help="Skip running test_stage2c_and_validate.py.",
    )
    args = parser.parse_args()

    summary_path = STAGE2_META_DIR / "stage2c_summary.json"
    if args.update_checksums_only:
        require(summary_path.exists(), f"Missing summary: {summary_path}")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        # Rerun standalone validator on final paths and refresh stage2_validation_results.json
        val_json_path = STAGE2_META_DIR / "stage2_validation_results.json"
        final_val = _invoke_standalone_validator(STAGE2C_SPLITS_DIR, write_json=val_json_path)
        summary["final_standalone_validation_rerun"] = final_val
        if not args.skip_tests and STAGE2C_TEST_PATH.exists():
            test_res = run_unit_tests()
            summary["unit_tests"] = test_res
            require(bool(test_res["passed"]), f"Unit tests failed: {test_res.get('stderr_tail')}")
        summary["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
        art: dict[str, Any] = {}
        for fname in SPLIT_MANIFEST_FILES:
            p = STAGE2C_SPLITS_DIR / fname
            art[p.relative_to(REPO_ROOT).as_posix()] = {"bytes": int(p.stat().st_size), "sha256": sha256_file(p)}
        for extra in [
            STAGE2C_SCRIPT_PATH,
            VALIDATE_SCRIPT_PATH,
            STAGE2C_TEST_PATH,
            val_json_path,
            STAGE2_DATA_DICT_PATH,
            STAGE2C_REPORT_PATH,
        ]:
            if extra.exists():
                art[extra.relative_to(REPO_ROOT).as_posix()] = {
                    "bytes": int(extra.stat().st_size),
                    "sha256": sha256_file(extra),
                }
        summary["output_artifacts"] = dict(sorted(art.items()))
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        sums_path = write_stage2c_checksums(include_docs=True)
        print(f"Refreshed {summary_path}, {val_json_path}, and {sums_path}")
        return 0

    t0 = time.monotonic()
    checkpoints: list[dict[str, Any]] = []
    print("=== Fog Mode | Stage 2C | Split whole journeys and verify time boundaries ===")

    # Step 1
    s1 = step1_verify_and_assemble_input(checkpoints)

    # Step 1a
    s1a = step1a_validate_key_conversion(s1["ctx"], s1["tgt"], s1["rc"], s1["aud"], checkpoints)

    # Step 2
    journeys = step2_reduce_to_journeys(s1["split_input"], checkpoints)

    # Step 3
    journey_manifest, boundary_tests = step3_test_and_assign_journeys(journeys, checkpoints)

    # Step 4
    sample_manifest = step4_map_splits_to_samples(s1["split_input"], journey_manifest, checkpoints)

    # Steps 5 & 6
    pub = step5_and_6_stage_validate_and_publish(
        journey_manifest=journey_manifest,
        sample_manifest=sample_manifest,
        checkpoints=checkpoints,
        allow_overwrite=args.allow_overwrite,
    )

    # Steps 7 & 7a
    coverage_report, retro_diag = step7_and_7a_coverage_and_retrospective_diagnostics(
        ctx=s1["ctx"],
        tgt=s1["tgt"],
        rc=s1["rc"],
        sample_manifest=sample_manifest,
        journey_manifest=journey_manifest,
        checkpoints=checkpoints,
    )

    # Step 8
    art_meta: dict[str, Any] = {}
    for fname in SPLIT_MANIFEST_FILES:
        p = STAGE2C_SPLITS_DIR / fname
        df_tmp = pub["manifests"][fname]
        art_meta[p.relative_to(REPO_ROOT).as_posix()] = {
            "rows": int(len(df_tmp)),
            "cols": int(len(df_tmp.columns)),
            "bytes": int(p.stat().st_size),
            "sha256": sha256_file(p),
        }
    for extra in [
        STAGE2C_SCRIPT_PATH,
        VALIDATE_SCRIPT_PATH,
        STAGE2C_TEST_PATH,
        pub["validation_results_path"],
        STAGE2_DATA_DICT_PATH,
        STAGE2C_REPORT_PATH,
    ]:
        if extra.exists():
            art_meta[extra.relative_to(REPO_ROOT).as_posix()] = {
                "bytes": int(extra.stat().st_size),
                "sha256": sha256_file(extra),
            }

    summary_payload: dict[str, Any] = {
        "stage": "Fog_Mode_Stage_2C",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "reproduction_commands": [
            "py scripts/v2/stage2c_temporal_split.py",
            "py scripts/v2/validate_stage2.py --splits-dir data/v2/stage2/splits",
        ],
        "boundaries_ist": {
            "B1": str(B1_IST),
            "B2": str(B2_IST),
        },
        "environment": {
            "python": platform.python_version(),
            "executable": sys.executable,
            "platform": platform.platform(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "pyarrow": pyarrow.__version__,
        },
        "upstream_checksums": s1["upstream_checksums"],
        "step1a_key_conversion": s1a,
        "synthetic_boundary_tests": boundary_tests,
        "coverage_report": coverage_report,
        "retrospective_diagnostics_7a": retro_diag,
        "standalone_validation": {
            "staged": pub["staged_validation"],
            "final": pub["final_validation"],
        },
        "checkpoints": checkpoints,
        "output_artifacts": dict(sorted(art_meta.items())),
        "unit_tests": {"ran": False},
    }

    summary_path.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
    sums_path = write_stage2c_checksums(include_docs=True)

    if not args.skip_tests and STAGE2C_TEST_PATH.exists():
        test_res = run_unit_tests()
        summary_payload["unit_tests"] = test_res
        summary_path.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
        sums_path = write_stage2c_checksums(include_docs=True)
        print(f"  Unit tests: passed={test_res['passed']} (rc={test_res['returncode']})")
        require(bool(test_res["passed"]), f"Unit tests failed: {test_res.get('stderr_tail')}")

    print(f"Stage 2C completed in {round(time.monotonic() - t0, 2)}s. Summary: {summary_path} | Checksums: {sums_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
