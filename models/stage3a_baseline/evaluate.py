"""Stage 3A deterministic baseline evaluation pipeline.

Sequentially processes matched Parquet files for `train` and `validation` splits
(never touching `test` or `boundary_quarantine`, and strictly read-only on all
dataset files), verifies one-to-one `sample_id` / `destination_event_id` matching
and the identity `error == target_delay_change_min`, computes overall and subgroup
evaluation metrics, and writes CSV outputs to `results/`.

Data source resolution (read-only):
  1. If `<release_dir>/context/<split>/*.parquet` and `<release_dir>/targets/<split>/*.parquet`
     exist, reads each matched context/target Parquet pair sequentially.
  2. Otherwise, falls back to reading `<release_dir>/stage2a/<shard>.parquet` and
     `<release_dir>/stage2b/<shard>.parquet` shard-by-shard in memory to construct
     the exact context/target tables without writing to the dataset directory.
"""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from baseline import (
    DELAY_CHANGE_TARGET,
    INPUT_FEATURE,
    PREDICTION_TARGET,
    PersistenceBaselineModel,
)


ALLOWED_SPLITS = ("train", "validation")
EXCLUDED_SPLITS = ("test", "boundary_quarantine")
ALL_KNOWN_SPLITS = ALLOWED_SPLITS + EXCLUDED_SPLITS
ACCURACY_THRESHOLDS_MIN = (5, 10, 15, 30, 60)
ERROR_TOLERANCE = 1e-6


class IntegrityError(ValueError):
    """Raised when global dataset, membership, or split-isolation invariants fail."""


def _timestamps_to_utc_ns(series: pd.Series, column_name: str, source_label: str) -> np.ndarray:
    """Convert a pandas timestamp Series to consistent UTC-instant `datetime64[ns]`.

    Works identically across pandas 2.x and 3.x without re-localising already
    timezone-aware timestamps, without truncating sub-minute precision, and
    without adding or subtracting timezone offsets.
    """
    if isinstance(series.dtype, pd.DatetimeTZDtype):
        arr = series.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy(dtype="datetime64[ns]")
    elif pd.api.types.is_datetime64_any_dtype(series.dtype):
        arr = series.to_numpy(dtype="datetime64[ns]")
    else:
        raise IntegrityError(
            f"[{source_label}] Column '{column_name}' must be datetime-like, got {series.dtype}"
        )
    return arr


def compute_membership_fingerprint(sample_ids: np.ndarray | list[int] | list[str]) -> str:
    """Compute canonical SHA-256 fingerprint for unique sample ID membership.

    For integer IDs: sort numerically ascending, encode decimal UTF-8 + LF per ID.
    For string IDs: preserve exact strings, sort lexicographically, encode UTF-8 + LF.
    Never routes IDs through floating-point types.
    """
    arr = np.asarray(sample_ids)
    if arr.size == 0:
        return hashlib.sha256(b"").hexdigest()

    h = hashlib.sha256()
    if np.issubdtype(arr.dtype, np.integer):
        sorted_ids = np.sort(arr.astype(np.int64, copy=False))
        if sorted_ids.size > 1 and bool(np.any(sorted_ids[1:] == sorted_ids[:-1])):
            raise IntegrityError("Cannot fingerprint duplicate integer sample_ids")
        # Chunked string encoding keeps memory bounded for millions of IDs
        chunk_size = 200_000
        for start in range(0, sorted_ids.size, chunk_size):
            chunk = sorted_ids[start : start + chunk_size]
            payload = ("\n".join(str(int(v)) for v in chunk) + "\n").encode("utf-8")
            h.update(payload)
        return h.hexdigest()

    if np.issubdtype(arr.dtype, np.floating):
        raise IntegrityError(
            f"sample_id must not use floating-point dtype ({arr.dtype})"
        )

    str_ids = sorted(str(v) for v in arr.tolist())
    for i in range(1, len(str_ids)):
        if str_ids[i] == str_ids[i - 1]:
            raise IntegrityError("Cannot fingerprint duplicate string sample_ids")
    chunk_size = 200_000
    for start in range(0, len(str_ids), chunk_size):
        chunk = str_ids[start : start + chunk_size]
        h.update(("\n".join(chunk) + "\n").encode("utf-8"))
    return h.hexdigest()


def _extract_exact_sample_ids(series: pd.Series, source_label: str) -> np.ndarray:
    """Validate and extract sample_id without null values or float coercion."""
    if series.isna().any():
        null_count = int(series.isna().sum())
        raise IntegrityError(
            f"[{source_label}] Found {null_count} null sample_id value(s)"
        )
    if pd.api.types.is_float_dtype(series.dtype):
        raise IntegrityError(
            f"[{source_label}] sample_id has floating-point dtype {series.dtype}; "
            "integer or exact string IDs are required"
        )
    if pd.api.types.is_integer_dtype(series.dtype):
        return series.to_numpy(dtype=np.int64, copy=False)
    arr = series.to_numpy(copy=False)
    if arr.dtype == object:
        # Reject python floats smuggled inside object columns
        if any(isinstance(v, (float, np.floating)) for v in arr):
            raise IntegrityError(
                f"[{source_label}] Object sample_id column contains floating-point values"
            )
        if all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in arr):
            return np.array([int(v) for v in arr], dtype=np.int64)
        return np.array([str(v) for v in arr], dtype=object)
    return arr.astype(str)


@dataclass
class AuthoritativeSplitAuthority:
    """Upstream expected membership and metadata derived from Stage 2B and Stage 2C.

    Authority mapping in V2.2/Release:
      - `stage2c/journeys.parquet`: authoritative whole-journey split assignment
        (`journey_key`, `journey_id`, `split`, `samples`, `triggers`, `outcomes`).
      - `stage2b/*.parquet`: authoritative pair index (`sample_id`, `trigger_key`,
        `destination_key`, `journey_key`, `split`).
      - `stage2a/*.parquet`: authoritative observation directory (`event_key`,
        `observation_id`, `journey_key`, `journey_id`, eligibility flags).
    """

    available: bool
    source_description: str
    expected_sample_ids: dict[str, np.ndarray] = field(default_factory=dict)
    expected_fingerprints: dict[str, str] = field(default_factory=dict)
    expected_sample_counts: dict[str, int] = field(default_factory=dict)
    expected_journey_counts: dict[str, int] = field(default_factory=dict)
    expected_journey_ids: dict[str, set[str]] = field(default_factory=dict)
    expected_sample_to_meta: dict[str, pd.DataFrame] = field(default_factory=dict)
    stage2b_vs_stage2c_mismatches: int = 0
    cross_split_sample_overlaps: int = 0
    cross_split_journey_overlaps: int = 0
    cross_split_observation_overlaps: int = 0
    excluded_split_counts: dict[str, int] = field(default_factory=dict)
    excluded_journey_counts: dict[str, int] = field(default_factory=dict)
    stage2a_event_to_obs: dict[int, str] | None = None
    stage2a_event_to_journey_id: dict[int, str] | None = None


def load_upstream_authority(
    release_dir: Path,
    evaluated_splits: tuple[str, ...] = ALLOWED_SPLITS,
) -> AuthoritativeSplitAuthority:
    """Load authoritative upstream membership and split-isolation metadata (read-only).

    Reads only ID/split metadata columns from `stage2c/journeys.parquet`,
    `stage2b/*.parquet`, and (when present) ID/key columns from `stage2a/*.parquet`.
    Never reads or materialises target delay values for `test` or `boundary_quarantine`.
    """
    stage2b_dir = release_dir / "stage2b"
    stage2c_path = release_dir / "stage2c" / "journeys.parquet"
    stage2a_dir = release_dir / "stage2a"

    has_2b = stage2b_dir.is_dir() and any(stage2b_dir.glob("*.parquet"))
    has_2c = stage2c_path.is_file()
    if not has_2b and not has_2c:
        return AuthoritativeSplitAuthority(
            available=False,
            source_description="none (context/targets only; no stage2b/stage2c upstream tables present)",
        )

    journey_split_map: dict[int, str] = {}
    journey_id_map: dict[int, str] = {}
    journey_expected_samples: dict[int, int] = {}
    stage2c_split_journeys: dict[str, set[str]] = {}
    stage2c_split_sample_sums: dict[str, int] = {}

    if has_2c:
        jdf = pd.read_parquet(
            stage2c_path,
            columns=["journey_key", "journey_id", "split", "samples"],
        )
        if jdf["journey_key"].isna().any() or jdf["journey_id"].isna().any() or jdf["split"].isna().any():
            raise IntegrityError("Null key or split detected in stage2c/journeys.parquet")
        if not jdf["journey_key"].is_unique:
            raise IntegrityError("Duplicate journey_key detected in stage2c/journeys.parquet")
        if not jdf["journey_id"].is_unique:
            raise IntegrityError("Duplicate journey_id detected in stage2c/journeys.parquet")

        jkeys = jdf["journey_key"].to_numpy(dtype=np.int64, copy=False)
        jids = jdf["journey_id"].astype(str).to_numpy()
        jsplits = jdf["split"].astype(str).to_numpy()
        jsamples = jdf["samples"].to_numpy(dtype=np.int64, copy=False)
        for jk, jid, sp, sc in zip(jkeys, jids, jsplits, jsamples):
            ik = int(jk)
            journey_split_map[ik] = sp
            journey_id_map[ik] = jid
            journey_expected_samples[ik] = int(sc)
            stage2c_split_journeys.setdefault(sp, set()).add(jid)
            stage2c_split_sample_sums[sp] = stage2c_split_sample_sums.get(sp, 0) + int(sc)

    if not has_2b:
        return AuthoritativeSplitAuthority(
            available=False,
            source_description="stage2c/journeys.parquet only (no stage2b pair index)",
            expected_journey_counts={sp: len(v) for sp, v in stage2c_split_journeys.items()},
            expected_journey_ids=stage2c_split_journeys,
            excluded_split_counts={
                sp: stage2c_split_sample_sums.get(sp, 0) for sp in EXCLUDED_SPLITS
            },
            excluded_journey_counts={
                sp: len(stage2c_split_journeys.get(sp, set())) for sp in EXCLUDED_SPLITS
            },
        )

    # Read ID/split metadata across all stage2b shards (never reading targets)
    split_sample_chunks: dict[str, list[np.ndarray]] = {}
    split_meta_chunks: dict[str, list[pd.DataFrame]] = {sp: [] for sp in evaluated_splits}
    split_journey_keys: dict[str, set[int]] = {}
    split_obs_keys: dict[str, set[int]] = {}
    journey_observed_counts: dict[int, int] = {}
    stage2b_vs_2c_mismatches = 0

    for shard_path in sorted(stage2b_dir.glob("*.parquet")):
        import pyarrow.parquet as pq

        bcols = ["sample_id", "trigger_key", "destination_key", "split"]
        avail_cols = set(pq.read_schema(shard_path).names)
        if "journey_key" in avail_cols:
            bcols.append("journey_key")
        bdf = pd.read_parquet(shard_path, columns=bcols)
        if bdf.empty:
            continue
        if bdf["split"].isna().any():
            raise IntegrityError(f"[stage2b/{shard_path.name}] Null split assignment")
        sids = _extract_exact_sample_ids(bdf["sample_id"], f"stage2b/{shard_path.name}")
        if np.unique(sids).size != sids.size:
            raise IntegrityError(
                f"[stage2b/{shard_path.name}] Duplicate sample_id inside stage2b shard"
            )
        tkeys = bdf["trigger_key"].to_numpy(dtype=np.int64, copy=False)
        dkeys = bdf["destination_key"].to_numpy(dtype=np.int64, copy=False)
        splits_col = bdf["split"].astype(str).to_numpy()
        jkeys_col = (
            bdf["journey_key"].to_numpy(dtype=np.int64, copy=False)
            if "journey_key" in bdf.columns
            else None
        )

        if has_2c and jkeys_col is not None:
            # Verify stage2b split matches authoritative stage2c journey split
            for jk, sp in zip(jkeys_col, splits_col):
                ik = int(jk)
                expected_sp = journey_split_map.get(ik)
                if expected_sp is None or expected_sp != sp:
                    stage2b_vs_2c_mismatches += 1
                journey_observed_counts[ik] = journey_observed_counts.get(ik, 0) + 1

        for sp in np.unique(splits_col):
            mask = splits_col == sp
            split_sample_chunks.setdefault(sp, []).append(sids[mask])
            if jkeys_col is not None:
                split_journey_keys.setdefault(sp, set()).update(
                    int(v) for v in np.unique(jkeys_col[mask])
                )
            obs_set = split_obs_keys.setdefault(sp, set())
            obs_set.update(int(v) for v in np.unique(tkeys[mask]))
            obs_set.update(int(v) for v in np.unique(dkeys[mask]))
            if sp in split_meta_chunks:
                meta_dict: dict[str, np.ndarray] = {
                    "sample_id": sids[mask],
                    "trigger_key": tkeys[mask],
                    "destination_key": dkeys[mask],
                }
                if jkeys_col is not None:
                    meta_dict["journey_key"] = jkeys_col[mask]
                split_meta_chunks[sp].append(pd.DataFrame(meta_dict))

    if stage2b_vs_2c_mismatches > 0:
        raise IntegrityError(
            f"Stage 2B vs Stage 2C split/journey mismatch on {stage2b_vs_2c_mismatches} rows"
        )
    if has_2c and journey_observed_counts:
        for jk, exp_cnt in journey_expected_samples.items():
            obs_cnt = journey_observed_counts.get(jk, 0)
            if obs_cnt != exp_cnt:
                raise IntegrityError(
                    f"Stage 2C sample count mismatch for journey_key={jk}: "
                    f"stage2c={exp_cnt}, stage2b={obs_cnt}"
                )

    # Check global sample uniqueness and cross-split isolation across ALL splits
    all_split_names = sorted(split_sample_chunks.keys())
    per_split_sorted_ids: dict[str, np.ndarray] = {}
    for sp in all_split_names:
        merged = (
            np.concatenate(split_sample_chunks[sp])
            if len(split_sample_chunks[sp]) > 1
            else split_sample_chunks[sp][0]
        )
        merged_sorted = np.sort(merged)
        if merged_sorted.size > 1 and bool(np.any(merged_sorted[1:] == merged_sorted[:-1])):
            dup_mask = merged_sorted[1:] == merged_sorted[:-1]
            dup_vals = np.unique(merged_sorted[1:][dup_mask])
            raise IntegrityError(
                f"Upstream stage2b duplicate sample_id in split '{sp}': "
                f"count={dup_vals.size}, first_five={dup_vals[:5].tolist()}"
            )
        per_split_sorted_ids[sp] = merged_sorted

    cross_sample_overlaps = 0
    cross_journey_overlaps = 0
    cross_obs_overlaps = 0
    for i in range(len(all_split_names)):
        for j in range(i + 1, len(all_split_names)):
            s1, s2 = all_split_names[i], all_split_names[j]
            ov_s = np.intersect1d(
                per_split_sorted_ids[s1], per_split_sorted_ids[s2], assume_unique=True
            )
            if ov_s.size > 0:
                cross_sample_overlaps += int(ov_s.size)
                raise IntegrityError(
                    f"Cross-split sample_id overlap between '{s1}' and '{s2}': "
                    f"count={ov_s.size}, first_five={ov_s[:5].tolist()}"
                )
            ov_j = split_journey_keys.get(s1, set()) & split_journey_keys.get(s2, set())
            if ov_j:
                cross_journey_overlaps += len(ov_j)
                raise IntegrityError(
                    f"Cross-split journey_key overlap between '{s1}' and '{s2}': "
                    f"count={len(ov_j)}, first_five={sorted(ov_j)[:5]}"
                )
            ov_o = split_obs_keys.get(s1, set()) & split_obs_keys.get(s2, set())
            if ov_o:
                cross_obs_overlaps += len(ov_o)
                raise IntegrityError(
                    f"Cross-split observation (event_key) overlap between '{s1}' and '{s2}': "
                    f"count={len(ov_o)}, first_five={sorted(ov_o)[:5]}"
                )

    # Load stage2a event_key -> (observation_id, journey_id) map ONLY for evaluated splits' keys
    stage2a_event_to_obs: dict[int, str] | None = None
    stage2a_event_to_jid: dict[int, str] | None = None
    needed_event_keys: set[int] = set()
    for sp in evaluated_splits:
        needed_event_keys.update(split_obs_keys.get(sp, set()))

    if stage2a_dir.is_dir() and any(stage2a_dir.glob("*.parquet")) and needed_event_keys:
        stage2a_event_to_obs = {}
        stage2a_event_to_jid = {}
        needed_arr = np.fromiter(needed_event_keys, dtype=np.int64, count=len(needed_event_keys))
        needed_arr.sort()
        seen_global_obs: set[str] = set()
        for shard_path in sorted(stage2a_dir.glob("*.parquet")):
            adf = pd.read_parquet(
                shard_path,
                columns=["event_key", "observation_id", "journey_id"],
            )
            adf = adf[adf["event_key"].notna()]
            if adf.empty:
                continue
            eks = adf["event_key"].to_numpy(dtype=np.int64, copy=False)
            pos = np.searchsorted(needed_arr, eks)
            in_needed = (pos < needed_arr.size) & (
                needed_arr[np.minimum(pos, needed_arr.size - 1)] == eks
            )
            if not bool(np.any(in_needed)):
                continue
            sub_eks = eks[in_needed]
            sub_oids = adf["observation_id"].astype(str).to_numpy()[in_needed]
            sub_jids = adf["journey_id"].astype(str).to_numpy()[in_needed]
            for ek, oid, jid in zip(sub_eks, sub_oids, sub_jids):
                iek = int(ek)
                if iek in stage2a_event_to_obs:
                    raise IntegrityError(
                        f"Duplicate event_key={iek} across stage2a shards"
                    )
                if oid in seen_global_obs:
                    raise IntegrityError(
                        f"Duplicate observation_id='{oid}' across stage2a shards"
                    )
                seen_global_obs.add(oid)
                stage2a_event_to_obs[iek] = oid
                stage2a_event_to_jid[iek] = jid

        if len(stage2a_event_to_obs) != len(needed_event_keys):
            missing_ek = sorted(needed_event_keys - set(stage2a_event_to_obs.keys()))
            raise IntegrityError(
                f"Unresolved stage2b event_keys in stage2a: count={len(missing_ek)}, "
                f"first_five={missing_ek[:5]}"
            )

    expected_sample_ids: dict[str, np.ndarray] = {}
    expected_fingerprints: dict[str, str] = {}
    expected_sample_counts: dict[str, int] = {}
    expected_journey_counts: dict[str, int] = {}
    expected_journey_ids: dict[str, set[str]] = {}
    expected_sample_to_meta: dict[str, pd.DataFrame] = {}

    for sp in evaluated_splits:
        s_ids = per_split_sorted_ids.get(sp, np.empty(0, dtype=np.int64))
        expected_sample_ids[sp] = s_ids
        expected_sample_counts[sp] = int(s_ids.size)
        expected_fingerprints[sp] = compute_membership_fingerprint(s_ids)
        if has_2c:
            expected_journey_ids[sp] = set(stage2c_split_journeys.get(sp, set()))
            expected_journey_counts[sp] = len(expected_journey_ids[sp])
        else:
            expected_journey_counts[sp] = len(split_journey_keys.get(sp, set()))
        if split_meta_chunks.get(sp):
            mdf = pd.concat(split_meta_chunks[sp], ignore_index=True)
            expected_sample_to_meta[sp] = mdf.set_index("sample_id")

    excluded_counts = {
        sp: int(per_split_sorted_ids[sp].size) if sp in per_split_sorted_ids else 0
        for sp in EXCLUDED_SPLITS
    }
    excluded_jcounts = {
        sp: len(stage2c_split_journeys.get(sp, set()))
        if has_2c
        else len(split_journey_keys.get(sp, set()))
        for sp in EXCLUDED_SPLITS
    }

    desc = (
        "stage2c/journeys.parquet + stage2b/*.parquet + stage2a/*.parquet (key metadata only)"
        if has_2c
        else "stage2b/*.parquet + stage2a/*.parquet (key metadata only)"
    )
    return AuthoritativeSplitAuthority(
        available=True,
        source_description=desc,
        expected_sample_ids=expected_sample_ids,
        expected_fingerprints=expected_fingerprints,
        expected_sample_counts=expected_sample_counts,
        expected_journey_counts=expected_journey_counts,
        expected_journey_ids=expected_journey_ids,
        expected_sample_to_meta=expected_sample_to_meta,
        stage2b_vs_stage2c_mismatches=stage2b_vs_2c_mismatches,
        cross_split_sample_overlaps=cross_sample_overlaps,
        cross_split_journey_overlaps=cross_journey_overlaps,
        cross_split_observation_overlaps=cross_obs_overlaps,
        excluded_split_counts=excluded_counts,
        excluded_journey_counts=excluded_jcounts,
        stage2a_event_to_obs=stage2a_event_to_obs,
        stage2a_event_to_journey_id=stage2a_event_to_jid,
    )

# Bucket definitions covering the full signed range of current_delay_min
DELAY_BUCKET_SPECS: tuple[tuple[str, float, float], ...] = (
    ("early_lt_-30", -np.inf, -30.0),
    ("early_-30_to_0", -30.0, 0.0),
    ("on_time_0", 0.0, 0.0),
    ("minor_0_to_15", 0.0, 15.0),
    ("moderate_15_to_30", 15.0, 30.0),
    ("delay_30_to_60", 30.0, 60.0),
    ("heavy_60_to_120", 60.0, 120.0),
    ("severe_120_to_240", 120.0, 240.0),
    ("extreme_gt_240", 240.0, np.inf),
)

# Bucket definitions for scheduled_segment_duration_min (> 0)
DURATION_BUCKET_SPECS: tuple[tuple[str, float, float], ...] = (
    ("0_to_30", 0.0, 30.0),
    ("30_to_60", 30.0, 60.0),
    ("60_to_120", 60.0, 120.0),
    ("120_to_240", 120.0, 240.0),
    ("240_to_360", 240.0, 360.0),
    ("360_to_720", 360.0, 720.0),
    ("gt_720", 720.0, np.inf),
)

# Signed error histogram bins (minutes) for error_distribution.csv
SIGNED_ERROR_EDGES = np.array(
    [
        -np.inf,
        -120.0,
        -60.0,
        -30.0,
        -15.0,
        -10.0,
        -5.0,
        0.0,
        5.0,
        10.0,
        15.0,
        30.0,
        60.0,
        120.0,
        240.0,
        np.inf,
    ],
    dtype=np.float64,
)
SIGNED_ERROR_LABELS = (
    "(-inf, -120]",
    "(-120, -60]",
    "(-60, -30]",
    "(-30, -15]",
    "(-15, -10]",
    "(-10, -5]",
    "(-5, 0)",
    "0",
    "(0, 5]",
    "(5, 10]",
    "(10, 15]",
    "(15, 30]",
    "(30, 60]",
    "(60, 120]",
    "(120, 240]",
    "(240, +inf)",
)

ABSOLUTE_ERROR_LABELS = (
    "0",
    "(0, 5]",
    "(5, 10]",
    "(10, 15]",
    "(15, 30]",
    "(30, 60]",
    "(60, 120]",
    "(120, 240]",
    "(240, +inf)",
)


def assign_delay_buckets(current_delay: np.ndarray) -> np.ndarray:
    """Assign each current_delay_min value to a mutually exclusive delay bucket."""
    cd = np.asarray(current_delay, dtype=np.float64)
    conditions = [
        cd < -30.0,
        (cd >= -30.0) & (cd < 0.0),
        cd == 0.0,
        (cd > 0.0) & (cd <= 15.0),
        (cd > 15.0) & (cd <= 30.0),
        (cd > 30.0) & (cd <= 60.0),
        (cd > 60.0) & (cd <= 120.0),
        (cd > 120.0) & (cd <= 240.0),
        cd > 240.0,
    ]
    choices = [name for name, _, _ in DELAY_BUCKET_SPECS]
    return np.select(conditions, choices, default="unknown")


def assign_duration_buckets(duration_min: np.ndarray) -> np.ndarray:
    """Assign each scheduled_segment_duration_min value to a duration bucket."""
    dur = np.asarray(duration_min, dtype=np.float64)
    conditions = [
        dur <= 30.0,
        (dur > 30.0) & (dur <= 60.0),
        (dur > 60.0) & (dur <= 120.0),
        (dur > 120.0) & (dur <= 240.0),
        (dur > 240.0) & (dur <= 360.0),
        (dur > 360.0) & (dur <= 720.0),
        dur > 720.0,
    ]
    choices = [name for name, _, _ in DURATION_BUCKET_SPECS]
    return np.select(conditions, choices, default="unknown")


def compute_metrics_from_errors(
    errors: np.ndarray,
    abs_errors: np.ndarray | None = None,
    sq_errors: np.ndarray | None = None,
) -> dict[str, float | int]:
    """Compute the full set of Stage 3A metrics from signed error arrays."""
    err = np.asarray(errors, dtype=np.float64)
    n = int(err.size)
    if n == 0:
        raise ValueError("Cannot compute metrics on an empty error array")
    abse = np.abs(err) if abs_errors is None else np.asarray(abs_errors, dtype=np.float64)
    sqe = np.square(err) if sq_errors is None else np.asarray(sq_errors, dtype=np.float64)

    p50, p75, p90, p95 = np.percentile(abse, [50, 75, 90, 95])
    metrics: dict[str, float | int] = {
        "n_samples": n,
        "mae_min": float(np.mean(abse)),
        "rmse_min": float(np.sqrt(np.mean(sqe))),
        "median_ae_min": float(p50),
        "bias_min": float(np.mean(err)),
        "p50_ae_min": float(p50),
        "p75_ae_min": float(p75),
        "p90_ae_min": float(p90),
        "p95_ae_min": float(p95),
    }
    for k in ACCURACY_THRESHOLDS_MIN:
        metrics[f"acc_within_{k}m_pct"] = float(np.mean(abse <= k) * 100.0)
    return metrics


@dataclass
class StreamingMetricAccumulator:
    """Streaming accumulator supporting exact overall and bucketed metrics."""

    n: int = 0
    sum_error: float = 0.0
    sum_abs_error: float = 0.0
    sum_sq_error: float = 0.0
    within_counts: dict[int, int] = field(
        default_factory=lambda: {k: 0 for k in ACCURACY_THRESHOLDS_MIN}
    )
    error_chunks: list[np.ndarray] = field(default_factory=list)
    abs_error_chunks: list[np.ndarray] = field(default_factory=list)
    retain_errors: bool = True

    def update(self, error: np.ndarray, abs_error: np.ndarray, sq_error: np.ndarray) -> None:
        count = int(error.size)
        if count == 0:
            return
        self.n += count
        self.sum_error += float(np.sum(error, dtype=np.float64))
        self.sum_abs_error += float(np.sum(abs_error, dtype=np.float64))
        self.sum_sq_error += float(np.sum(sq_error, dtype=np.float64))
        for k in ACCURACY_THRESHOLDS_MIN:
            self.within_counts[k] += int(np.count_nonzero(abs_error <= k))
        if self.retain_errors:
            # float32 keeps exact integer-minute values up to 16M while halving RAM
            self.error_chunks.append(error.astype(np.float32, copy=True))
            self.abs_error_chunks.append(abs_error.astype(np.float32, copy=True))

    def finalize(self) -> dict[str, float | int]:
        if self.n == 0:
            raise ValueError("Cannot finalize an empty accumulator")
        metrics: dict[str, float | int] = {
            "n_samples": self.n,
            "mae_min": self.sum_abs_error / self.n,
            "rmse_min": float(np.sqrt(self.sum_sq_error / self.n)),
            "bias_min": self.sum_error / self.n,
        }
        if self.retain_errors:
            all_abse = (
                np.concatenate(self.abs_error_chunks)
                if len(self.abs_error_chunks) > 1
                else self.abs_error_chunks[0]
            )
            p50, p75, p90, p95 = np.percentile(all_abse, [50, 75, 90, 95])
            metrics["median_ae_min"] = float(p50)
            metrics["p50_ae_min"] = float(p50)
            metrics["p75_ae_min"] = float(p75)
            metrics["p90_ae_min"] = float(p90)
            metrics["p95_ae_min"] = float(p95)
        for k in ACCURACY_THRESHOLDS_MIN:
            metrics[f"acc_within_{k}m_pct"] = (self.within_counts[k] / self.n) * 100.0
        return metrics


def _ordered_metric_columns(extra_cols: list[str], include_percentiles: bool = True) -> list[str]:
    metric_cols = ["n_samples", "mae_min", "rmse_min"]
    if include_percentiles:
        metric_cols.append("median_ae_min")
    metric_cols.append("bias_min")
    if include_percentiles:
        metric_cols.extend(["p50_ae_min", "p75_ae_min", "p90_ae_min", "p95_ae_min"])
    metric_cols.extend(f"acc_within_{k}m_pct" for k in ACCURACY_THRESHOLDS_MIN)
    return extra_cols + metric_cols


def join_and_verify_context_target(
    ctx: pd.DataFrame,
    tgt: pd.DataFrame,
    source_label: str = "",
) -> pd.DataFrame:
    """Join context and target DataFrames on `sample_id` with strict integrity checks.

    Verifies:
      - Required columns are present in context and target tables.
      - `sample_id` has no null values, is not floating-point, and is unique in both tables.
      - Exact one-to-one `sample_id` matching between context and target tables.
      - `destination_event_id` matches identically for every joined row.
      - Zero missing values in required delay and key fields.
    """
    required_ctx = {
        "sample_id",
        "journey_id",
        "destination_event_id",
        "train_no",
        "current_station_code",
        "destination_station_code",
        INPUT_FEATURE,
        "scheduled_segment_duration_min",
    }
    required_tgt = {
        "sample_id",
        "destination_event_id",
        PREDICTION_TARGET,
        DELAY_CHANGE_TARGET,
    }
    missing_ctx = required_ctx - set(ctx.columns)
    if missing_ctx:
        raise KeyError(f"[{source_label}] Context table missing columns: {sorted(missing_ctx)}")
    missing_tgt = required_tgt - set(tgt.columns)
    if missing_tgt:
        raise KeyError(f"[{source_label}] Target table missing columns: {sorted(missing_tgt)}")

    if len(ctx) != len(tgt):
        raise IntegrityError(
            f"[{source_label}] Row count mismatch between context ({len(ctx)}) "
            f"and targets ({len(tgt)})"
        )

    ctx_ids = _extract_exact_sample_ids(ctx["sample_id"], f"{source_label}:context")
    tgt_ids = _extract_exact_sample_ids(tgt["sample_id"], f"{source_label}:targets")

    if np.unique(ctx_ids).size != ctx_ids.size:
        raise IntegrityError(f"[{source_label}] Duplicate sample_id detected in context table")
    if np.unique(tgt_ids).size != tgt_ids.size:
        raise IntegrityError(f"[{source_label}] Duplicate sample_id detected in target table")

    if ctx["journey_id"].isna().any():
        raise IntegrityError(f"[{source_label}] Missing journey_id values in context table")
    if ctx["destination_event_id"].isna().any() or tgt["destination_event_id"].isna().any():
        raise IntegrityError(f"[{source_label}] Missing destination_event_id values")

    joined = ctx.merge(
        tgt,
        on="sample_id",
        how="inner",
        validate="one_to_one",
        suffixes=("_ctx", "_tgt"),
    )
    if len(joined) != len(ctx):
        raise IntegrityError(
            f"[{source_label}] One-to-one sample_id match failed: "
            f"joined {len(joined)} rows vs expected {len(ctx)}"
        )

    dest_match = joined["destination_event_id_ctx"].astype(str) == joined[
        "destination_event_id_tgt"
    ].astype(str)
    if not bool(dest_match.all()):
        mismatches = int((~dest_match).sum())
        raise IntegrityError(
            f"[{source_label}] destination_event_id mismatch on {mismatches} joined rows"
        )

    joined["destination_event_id"] = joined["destination_event_id_ctx"]
    joined = joined.drop(columns=["destination_event_id_ctx", "destination_event_id_tgt"])

    for col in (INPUT_FEATURE, PREDICTION_TARGET, DELAY_CHANGE_TARGET, "scheduled_segment_duration_min"):
        if joined[col].isna().any():
            raise IntegrityError(f"[{source_label}] Missing values found in required column '{col}'")

    return joined


def _materialize_shard_from_stage2(
    release_dir: Path,
    shard_name: str,
    split: str,
) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """Build exact context & target DataFrames in memory from Stage 2A/2B shards (read-only).

    Restricts timestamp/outcome materialisation strictly to the event keys required by
    `split` (`train` or `validation`), never computing delays for excluded splits.
    """
    if split not in ALLOWED_SPLITS:
        raise IntegrityError(
            f"Refusing to materialise disallowed split '{split}' from Stage 2A/2B"
        )

    stage2b_path = release_dir / "stage2b" / shard_name
    stage2a_path = release_dir / "stage2a" / shard_name

    pairs = pd.read_parquet(
        stage2b_path,
        columns=["sample_id", "trigger_key", "destination_key", "split"],
    )
    if pairs["split"].isna().any():
        raise IntegrityError(f"[stage2b/{shard_name}] Null split values detected")
    pairs = pairs[pairs["split"] == split]
    if pairs.empty:
        return None

    sample_ids = _extract_exact_sample_ids(pairs["sample_id"], f"stage2b/{shard_name}")
    needed_keys = np.unique(
        np.concatenate(
            [
                pairs["trigger_key"].to_numpy(dtype=np.int64, copy=False),
                pairs["destination_key"].to_numpy(dtype=np.int64, copy=False),
            ]
        )
    )

    ev = pd.read_parquet(
        stage2a_path,
        columns=[
            "event_key",
            "observation_id",
            "journey_id",
            "train_no",
            "station_code",
            "sch_arrival_ist",
            "reliable_act_arrival_ist",
            "reported_at_ist",
            "eligible_destination",
            "eligible_trigger",
        ],
    )
    ev = ev[ev["eligible_destination"]]
    # Restrict rows strictly to the event keys belonging to the evaluated split
    ev = ev[ev["event_key"].isin(needed_keys)].set_index("event_key")
    if not ev.index.is_unique:
        raise IntegrityError(
            f"[stage2a/{shard_name}] Non-unique event_key among eligible destinations"
        )

    trig_idx = ev.index.get_indexer(pairs["trigger_key"].to_numpy(dtype=np.int64, copy=False))
    dest_idx = ev.index.get_indexer(pairs["destination_key"].to_numpy(dtype=np.int64, copy=False))
    if (trig_idx < 0).any() or (dest_idx < 0).any():
        raise IntegrityError(
            f"[{shard_name}] Unresolved trigger_key or destination_key in stage2a"
        )

    if not bool(ev["eligible_trigger"].to_numpy()[trig_idx].all()):
        raise IntegrityError(f"[{shard_name}] Non-eligible trigger referenced in stage2b")

    trig_journey = ev["journey_id"].to_numpy()[trig_idx]
    dest_journey = ev["journey_id"].to_numpy()[dest_idx]
    if not bool((trig_journey == dest_journey).all()):
        raise IntegrityError(f"[{shard_name}] Trigger and destination journey_id mismatch")

    scheduled = _timestamps_to_utc_ns(ev["sch_arrival_ist"], "sch_arrival_ist", shard_name)
    actual = _timestamps_to_utc_ns(
        ev["reliable_act_arrival_ist"], "reliable_act_arrival_ist", shard_name
    )
    reported = _timestamps_to_utc_ns(ev["reported_at_ist"], "reported_at_ist", shard_name)

    s = scheduled[trig_idx]
    now = actual[trig_idx]
    t = reported[trig_idx]
    ds = scheduled[dest_idx]
    da = actual[dest_idx]
    dt = reported[dest_idx]

    for label, arr in (
        ("trigger sch_arrival_ist", s),
        ("trigger reliable_act_arrival_ist", now),
        ("trigger reported_at_ist", t),
        ("destination sch_arrival_ist", ds),
        ("destination reliable_act_arrival_ist", da),
        ("destination reported_at_ist", dt),
    ):
        if bool(np.isnat(arr).any()):
            missing_n = int(np.count_nonzero(np.isnat(arr)))
            raise IntegrityError(
                f"[{shard_name}] Missing timestamp(s) in required column '{label}' ({missing_n} rows)"
            )

    if not bool(((now <= t) & (t < da) & (da <= dt)).all()):
        raise IntegrityError(
            f"[{shard_name}] Chronology invariant violated (now <= t < da <= dt)"
        )

    one_min = np.timedelta64(1, "m")
    current_delay_min = (now - s) / one_min
    target_arrival_delay_min = (da - ds) / one_min
    target_delay_change_min = target_arrival_delay_min - current_delay_min
    scheduled_segment_duration_min = (ds - s) / one_min

    trig_event_ids = ev["observation_id"].to_numpy()[trig_idx]
    dest_event_ids = ev["observation_id"].to_numpy()[dest_idx]

    ctx = pd.DataFrame(
        {
            "sample_id": sample_ids,
            "journey_id": trig_journey,
            "trigger_id": trig_event_ids,
            "destination_event_id": dest_event_ids,
            "train_no": ev["train_no"].to_numpy()[trig_idx],
            "current_station_code": ev["station_code"].to_numpy()[trig_idx],
            "destination_station_code": ev["station_code"].to_numpy()[dest_idx],
            "current_delay_min": current_delay_min.astype(np.float64),
            "scheduled_segment_duration_min": scheduled_segment_duration_min.astype(np.float64),
        }
    )
    tgt = pd.DataFrame(
        {
            "sample_id": sample_ids,
            "destination_event_id": dest_event_ids,
            "target_arrival_delay_min": target_arrival_delay_min.astype(np.float64),
            "target_delay_change_min": target_delay_change_min.astype(np.float64),
        }
    )
    return ctx, tgt


def iter_split_batches(
    release_dir: Path,
    split: str,
) -> Iterator[tuple[str, pd.DataFrame, pd.DataFrame]]:
    """Yield `(source_label, context_df, target_df)` sequentially per Parquet file for `split`."""
    if split not in ALLOWED_SPLITS:
        raise ValueError(
            f"Unsupported split '{split}'. Stage 3A only evaluates {ALLOWED_SPLITS} "
            "(test and boundary_quarantine are strictly excluded)."
        )

    ctx_dir = release_dir / "context" / split
    tgt_dir = release_dir / "targets" / split

    if ctx_dir.is_dir() and tgt_dir.is_dir():
        import pyarrow.parquet as pq

        ctx_files = sorted(ctx_dir.glob("*.parquet"))
        tgt_files = sorted(tgt_dir.glob("*.parquet"))
        ctx_names = [p.name for p in ctx_files]
        tgt_names = [p.name for p in tgt_files]
        if not ctx_files:
            raise FileNotFoundError(f"No context Parquet files found in {ctx_dir}")
        if ctx_names != tgt_names:
            raise IntegrityError(
                f"Context and target file mismatch for split '{split}': "
                f"only_in_context={sorted(set(ctx_names) - set(tgt_names))}, "
                f"only_in_targets={sorted(set(tgt_names) - set(ctx_names))}"
            )

        base_ctx_cols = [
            "sample_id",
            "journey_id",
            "destination_event_id",
            "train_no",
            "current_station_code",
            "destination_station_code",
            INPUT_FEATURE,
            "scheduled_segment_duration_min",
        ]
        tgt_cols = [
            "sample_id",
            "destination_event_id",
            PREDICTION_TARGET,
            DELAY_CHANGE_TARGET,
        ]
        for ctx_path, tgt_path in zip(ctx_files, tgt_files):
            avail_ctx = set(pq.read_schema(ctx_path).names)
            ctx_cols = list(base_ctx_cols)
            if "trigger_id" in avail_ctx:
                ctx_cols.insert(2, "trigger_id")
            ctx_df = pd.read_parquet(ctx_path, columns=ctx_cols)
            tgt_df = pd.read_parquet(tgt_path, columns=tgt_cols)
            yield f"{split}/{ctx_path.name}", ctx_df, tgt_df
        return

    stage2a_dir = release_dir / "stage2a"
    stage2b_dir = release_dir / "stage2b"
    if not (stage2a_dir.is_dir() and stage2b_dir.is_dir()):
        raise FileNotFoundError(
            f"Neither context/targets nor stage2a/stage2b found under {release_dir}"
        )

    shard_files = sorted(stage2b_dir.glob("*.parquet"))
    if not shard_files:
        raise FileNotFoundError(f"No stage2b Parquet files found in {stage2b_dir}")

    for shard_path in shard_files:
        res = _materialize_shard_from_stage2(release_dir, shard_path.name, split)
        if res is not None:
            ctx_df, tgt_df = res
            yield f"{split}/{shard_path.name}", ctx_df, tgt_df


def _build_error_distribution_rows(
    split: str,
    all_errors: np.ndarray,
    all_abs_errors: np.ndarray,
) -> list[dict[str, object]]:
    """Build signed-error and absolute-error histogram rows for `error_distribution.csv`."""
    n = int(all_errors.size)
    rows: list[dict[str, object]] = []

    signed_masks = [
        all_errors <= -120.0,
        (all_errors > -120.0) & (all_errors <= -60.0),
        (all_errors > -60.0) & (all_errors <= -30.0),
        (all_errors > -30.0) & (all_errors <= -15.0),
        (all_errors > -15.0) & (all_errors <= -10.0),
        (all_errors > -10.0) & (all_errors <= -5.0),
        (all_errors > -5.0) & (all_errors < 0.0),
        all_errors == 0.0,
        (all_errors > 0.0) & (all_errors <= 5.0),
        (all_errors > 5.0) & (all_errors <= 10.0),
        (all_errors > 10.0) & (all_errors <= 15.0),
        (all_errors > 15.0) & (all_errors <= 30.0),
        (all_errors > 30.0) & (all_errors <= 60.0),
        (all_errors > 60.0) & (all_errors <= 120.0),
        (all_errors > 120.0) & (all_errors <= 240.0),
        all_errors > 240.0,
    ]
    cum_count = 0
    for idx, (label, mask) in enumerate(zip(SIGNED_ERROR_LABELS, signed_masks)):
        cnt = int(np.count_nonzero(mask))
        cum_count += cnt
        rows.append(
            {
                "split": split,
                "distribution_type": "signed_error_min",
                "bin_order": idx,
                "bin_label": label,
                "count": cnt,
                "pct_of_split": (cnt / n) * 100.0,
                "cumulative_pct": (cum_count / n) * 100.0,
            }
        )
    if cum_count != n:
        raise IntegrityError(f"[{split}] Signed error histogram count {cum_count} != {n}")

    abs_masks = [
        all_abs_errors == 0.0,
        (all_abs_errors > 0.0) & (all_abs_errors <= 5.0),
        (all_abs_errors > 5.0) & (all_abs_errors <= 10.0),
        (all_abs_errors > 10.0) & (all_abs_errors <= 15.0),
        (all_abs_errors > 15.0) & (all_abs_errors <= 30.0),
        (all_abs_errors > 30.0) & (all_abs_errors <= 60.0),
        (all_abs_errors > 60.0) & (all_abs_errors <= 120.0),
        (all_abs_errors > 120.0) & (all_abs_errors <= 240.0),
        all_abs_errors > 240.0,
    ]
    cum_abs = 0
    for idx, (label, mask) in enumerate(zip(ABSOLUTE_ERROR_LABELS, abs_masks)):
        cnt = int(np.count_nonzero(mask))
        cum_abs += cnt
        rows.append(
            {
                "split": split,
                "distribution_type": "absolute_error_min",
                "bin_order": idx,
                "bin_label": label,
                "count": cnt,
                "pct_of_split": (cnt / n) * 100.0,
                "cumulative_pct": (cum_abs / n) * 100.0,
            }
        )
    if cum_abs != n:
        raise IntegrityError(f"[{split}] Absolute error histogram count {cum_abs} != {n}")

    return rows


def _aggregate_group_chunk(
    group_frame: pd.DataFrame,
    group_cols: list[str],
    error: np.ndarray,
    abs_error: np.ndarray,
    sq_error: np.ndarray,
) -> pd.DataFrame:
    """Aggregate additive group stats for one Parquet file chunk."""
    work = group_frame[group_cols].copy()
    work["_n"] = 1
    work["_sum_err"] = error
    work["_sum_abs"] = abs_error
    work["_sum_sq"] = sq_error
    for k in ACCURACY_THRESHOLDS_MIN:
        work[f"_w{k}"] = (abs_error <= k).astype(np.int64)
    return work.groupby(group_cols, sort=False, observed=True).sum()


def _finalize_group_table(
    split: str,
    group_parts: list[pd.DataFrame],
    group_cols: list[str],
    abs_error_by_group: dict[tuple, list[np.ndarray]] | None = None,
) -> pd.DataFrame:
    """Combine chunk-level group sums into final metric DataFrame."""
    combined = pd.concat(group_parts, axis=0)
    agg = combined.groupby(level=list(range(len(group_cols))), sort=False).sum()

    n = agg["_n"].to_numpy(dtype=np.int64)
    mae = agg["_sum_abs"].to_numpy(dtype=np.float64) / n
    rmse = np.sqrt(agg["_sum_sq"].to_numpy(dtype=np.float64) / n)
    bias = agg["_sum_err"].to_numpy(dtype=np.float64) / n

    out = agg.index.to_frame(index=False)
    out.insert(0, "split", split)
    out["n_samples"] = n
    out["mae_min"] = mae
    out["rmse_min"] = rmse

    if abs_error_by_group is not None:
        p50s = np.empty(len(out), dtype=np.float64)
        p75s = np.empty(len(out), dtype=np.float64)
        p90s = np.empty(len(out), dtype=np.float64)
        p95s = np.empty(len(out), dtype=np.float64)
        keys = agg.index.tolist()
        for i, key in enumerate(keys):
            key_tuple = key if isinstance(key, tuple) else (key,)
            chunks = abs_error_by_group[key_tuple]
            arr = np.concatenate(chunks) if len(chunks) > 1 else chunks[0]
            q50, q75, q90, q95 = np.percentile(arr, [50, 75, 90, 95])
            p50s[i] = q50
            p75s[i] = q75
            p90s[i] = q90
            p95s[i] = q95
        out["median_ae_min"] = p50s
        out["bias_min"] = bias
        out["p50_ae_min"] = p50s
        out["p75_ae_min"] = p75s
        out["p90_ae_min"] = p90s
        out["p95_ae_min"] = p95s
    else:
        out["bias_min"] = bias

    for k in ACCURACY_THRESHOLDS_MIN:
        out[f"acc_within_{k}m_pct"] = (agg[f"_w{k}"].to_numpy(dtype=np.float64) / n) * 100.0

    return out


def compute_journey_equal_mae(
    journey_abs_error_sum: dict[str, float],
    journey_sample_count: dict[str, int],
    expected_n_samples: int,
) -> float:
    """Compute inverse journey-size weighted MAE globally across all journeys.

    For each journey j with N_j eligible samples in the split:
        journey_mae_j = (sum_{i in j} |error_i|) / N_j
        journey_equal_mae = mean_j(journey_mae_j)
    which is algebraically identical to sum(w_i * |error_i|) / sum(w_i) with w_i = 1 / N_j.
    """
    if not journey_sample_count:
        raise IntegrityError("Cannot compute journey_equal_mae_min with zero journeys")
    if set(journey_abs_error_sum.keys()) != set(journey_sample_count.keys()):
        raise IntegrityError("Journey accumulator key mismatch between sums and counts")

    total_samples = sum(journey_sample_count.values())
    if total_samples != expected_n_samples:
        raise IntegrityError(
            f"Journey accumulator sample total ({total_samples}) != n_samples ({expected_n_samples})"
        )

    n_journeys = len(journey_sample_count)
    journey_maes = np.empty(n_journeys, dtype=np.float64)
    total_weight = 0.0
    for idx, (jid, cnt) in enumerate(journey_sample_count.items()):
        if cnt <= 0:
            raise IntegrityError(f"Non-positive sample count ({cnt}) for journey '{jid}'")
        # Each sample in journey j has weight 1 / cnt, so sum of weights per journey == 1.0
        journey_weight_sum = cnt * (1.0 / cnt)
        if not np.isclose(journey_weight_sum, 1.0, atol=1e-12, rtol=0.0):
            raise IntegrityError(
                f"Journey weight sum check failed for '{jid}': {journey_weight_sum}"
            )
        total_weight += journey_weight_sum
        journey_maes[idx] = journey_abs_error_sum[jid] / float(cnt)

    if not np.isclose(total_weight, float(n_journeys), atol=1e-9, rtol=0.0):
        raise IntegrityError(
            f"Total inverse journey-size weight ({total_weight}) != n_journeys ({n_journeys})"
        )

    return float(np.mean(journey_maes, dtype=np.float64))


def _verify_split_against_authority(
    split: str,
    evaluated_sample_ids: np.ndarray,
    evaluated_journeys: set[str],
    evaluated_dest_map: dict[int, str],
    evaluated_journey_map: dict[int, str],
    evaluated_trigger_map: dict[int, str],
    authority: AuthoritativeSplitAuthority,
) -> dict[str, object]:
    """Verify evaluated split membership and key mappings against upstream authority."""
    evaluated_sorted = np.sort(evaluated_sample_ids)
    fingerprint = compute_membership_fingerprint(evaluated_sorted)

    report: dict[str, object] = {
        "split": split,
        "evaluated_samples": int(evaluated_sorted.size),
        "evaluated_journeys": len(evaluated_journeys),
        "evaluated_fingerprint_sha256": fingerprint,
        "authority_available": authority.available,
        "authority_source": authority.source_description,
        "expected_samples": None,
        "expected_fingerprint_sha256": None,
        "missing_ids_count": 0,
        "unexpected_ids_count": 0,
        "fingerprint_match": None,
        "mapping_mismatches": 0,
    }

    if not authority.available:
        return report

    expected_sorted = authority.expected_sample_ids.get(split)
    if expected_sorted is None:
        raise IntegrityError(f"Split '{split}' not present in upstream authority")

    missing = np.setdiff1d(expected_sorted, evaluated_sorted, assume_unique=True)
    unexpected = np.setdiff1d(evaluated_sorted, expected_sorted, assume_unique=True)
    if missing.size > 0 or unexpected.size > 0:
        raise IntegrityError(
            f"[{split}] Sample membership mismatch against upstream authority: "
            f"missing={missing.size} (first_five={missing[:5].tolist()}), "
            f"unexpected={unexpected.size} (first_five={unexpected[:5].tolist()})"
        )

    expected_fp = authority.expected_fingerprints[split]
    if fingerprint != expected_fp:
        raise IntegrityError(
            f"[{split}] Membership SHA-256 fingerprint mismatch: "
            f"evaluated={fingerprint} != expected={expected_fp}"
        )

    if split in authority.expected_journey_ids:
        exp_jids = authority.expected_journey_ids[split]
        missing_j = exp_jids - evaluated_journeys
        unexpected_j = evaluated_journeys - exp_jids
        if missing_j or unexpected_j:
            raise IntegrityError(
                f"[{split}] Journey membership mismatch against stage2c/journeys.parquet: "
                f"missing={len(missing_j)} ({sorted(missing_j)[:5]}), "
                f"unexpected={len(unexpected_j)} ({sorted(unexpected_j)[:5]})"
            )

    # Verify per-sample destination, trigger, and journey mapping against stage2a/stage2b
    meta_df = authority.expected_sample_to_meta.get(split)
    if meta_df is not None and authority.stage2a_event_to_obs is not None:
        ev_to_obs = authority.stage2a_event_to_obs
        ev_to_jid = authority.stage2a_event_to_journey_id or {}

        meta_sids = meta_df.index.to_numpy(dtype=np.int64, copy=False)
        meta_tkeys = meta_df["trigger_key"].to_numpy(dtype=np.int64, copy=False)
        meta_dkeys = meta_df["destination_key"].to_numpy(dtype=np.int64, copy=False)

        dest_mismatches = 0
        trig_mismatches = 0
        journey_mismatches = 0
        has_triggers = bool(evaluated_trigger_map)

        for sid, tk, dk in zip(meta_sids, meta_tkeys, meta_dkeys):
            isid = int(sid)
            exp_dest = ev_to_obs[int(dk)]
            if evaluated_dest_map.get(isid) != exp_dest:
                dest_mismatches += 1
            exp_jid = ev_to_jid.get(int(dk))
            if exp_jid is not None and evaluated_journey_map.get(isid) != exp_jid:
                journey_mismatches += 1
            if has_triggers:
                exp_trig = ev_to_obs[int(tk)]
                if evaluated_trigger_map.get(isid) != exp_trig:
                    trig_mismatches += 1

        total_map_err = dest_mismatches + trig_mismatches + journey_mismatches
        if total_map_err > 0:
            raise IntegrityError(
                f"[{split}] Upstream key mapping mismatch: "
                f"destination_event_id={dest_mismatches}, "
                f"trigger_id={trig_mismatches}, "
                f"journey_id={journey_mismatches}"
            )

    report["expected_samples"] = int(expected_sorted.size)
    report["expected_fingerprint_sha256"] = expected_fp
    report["fingerprint_match"] = True
    return report


def evaluate_split(
    release_dir: Path,
    split: str,
    model: PersistenceBaselineModel,
    tolerance: float = ERROR_TOLERANCE,
    authority: AuthoritativeSplitAuthority | None = None,
) -> dict[str, pd.DataFrame | dict[str, object]]:
    """Evaluate Stage 3A baseline sequentially over all files in `split`.

    Enforces:
      - Strict prediction input isolation (model.predict receives only `current_delay_min`
        extracted from context before attaching target columns).
      - Global sample_id uniqueness across all shards.
      - Exact membership and key-mapping verification against upstream authority when available.
      - Global inverse journey-size weighted MAE (`journey_equal_mae_min`).
    """
    overall_acc = StreamingMetricAccumulator(retain_errors=True)
    delay_accs: dict[str, StreamingMetricAccumulator] = {
        name: StreamingMetricAccumulator(retain_errors=True)
        for name, _, _ in DELAY_BUCKET_SPECS
    }
    duration_accs: dict[str, StreamingMetricAccumulator] = {
        name: StreamingMetricAccumulator(retain_errors=True)
        for name, _, _ in DURATION_BUCKET_SPECS
    }

    train_parts: list[pd.DataFrame] = []
    train_abs_errors: dict[tuple[str], list[np.ndarray]] = {}
    pair_parts: list[pd.DataFrame] = []

    # Global journey accumulators (float64 sum of |error| and exact integer count per journey)
    journey_abs_error_sum: dict[str, float] = {}
    journey_sample_count: dict[str, int] = {}

    # Global uniqueness, cross-split isolation, and membership verification trackers
    if authority is None:
        authority = load_upstream_authority(release_dir, evaluated_splits=(split,))

    seen_sample_ids: set[int | str] = set()
    sample_id_chunks: list[np.ndarray] = []
    evaluated_dest_map: dict[int, str] = {}
    evaluated_journey_map: dict[int, str] = {}
    evaluated_trigger_map: dict[int, str] = {}
    evaluated_obs_ids: set[str] = set()

    files_processed = 0
    max_identity_diff = 0.0

    for source_label, ctx_df, tgt_df in iter_split_batches(release_dir, split):
        # Validate context sample_ids and generate predictions strictly from context-only input
        # BEFORE attaching target columns to prevent any possibility of target leakage.
        if INPUT_FEATURE not in ctx_df.columns:
            raise KeyError(
                f"[{source_label}] Context table missing required feature '{INPUT_FEATURE}'"
            )
        if ctx_df[INPUT_FEATURE].isna().any():
            raise IntegrityError(
                f"[{source_label}] Missing values found in context feature '{INPUT_FEATURE}'"
            )
        ctx_sample_ids = _extract_exact_sample_ids(ctx_df["sample_id"], f"{source_label}:context")
        if np.unique(ctx_sample_ids).size != ctx_sample_ids.size:
            raise IntegrityError(
                f"[{source_label}] Duplicate sample_id detected inside context shard"
            )

        X_pred = ctx_df[[INPUT_FEATURE]].copy()
        ctx_predicted = model.predict(X_pred)
        if len(ctx_predicted) != len(ctx_df):
            raise IntegrityError(
                f"[{source_label}] Prediction length ({len(ctx_predicted)}) != context length ({len(ctx_df)})"
            )
        pred_frame = pd.DataFrame(
            {
                "sample_id": ctx_sample_ids,
                "_predicted_delay_min": np.asarray(ctx_predicted, dtype=np.float64),
            }
        )

        # Now join context and targets with strict 1:1 verification, then attach context-only predictions
        joined = join_and_verify_context_target(ctx_df, tgt_df, source_label=source_label)
        joined = joined.merge(pred_frame, on="sample_id", how="inner", validate="one_to_one")
        if len(joined) != len(ctx_df):
            raise IntegrityError(
                f"[{source_label}] Alignment failure attaching context-only predictions"
            )
        files_processed += 1

        # Global uniqueness check across shards
        shard_ids = _extract_exact_sample_ids(joined["sample_id"], source_label)
        shard_id_list = shard_ids.tolist()
        if np.unique(shard_ids).size != shard_ids.size:
            raise IntegrityError(
                f"[{source_label}] Duplicate sample_id inside joined shard"
            )
        overlap = [sid for sid in shard_id_list if sid in seen_sample_ids]
        if overlap:
            raise IntegrityError(
                f"Duplicate sample_id across shards in split '{split}' "
                f"(shard='{source_label}', count={len(overlap)}, first_five={overlap[:5]})"
            )
        seen_sample_ids.update(shard_id_list)
        sample_id_chunks.append(shard_ids)

        dest_list = joined["destination_event_id"].astype(str).tolist()
        journey_list = joined["journey_id"].astype(str).tolist()
        evaluated_obs_ids.update(dest_list)
        has_trigger_col = "trigger_id" in joined.columns
        trig_list = joined["trigger_id"].astype(str).tolist() if has_trigger_col else []
        if has_trigger_col:
            evaluated_obs_ids.update(trig_list)

        if authority is not None and authority.available:
            for sid, did, jid in zip(shard_id_list, dest_list, journey_list):
                isid = int(sid) if isinstance(sid, (int, np.integer)) else sid
                evaluated_dest_map[isid] = did
                evaluated_journey_map[isid] = jid
            if has_trigger_col:
                for sid, tid in zip(shard_id_list, trig_list):
                    isid = int(sid) if isinstance(sid, (int, np.integer)) else sid
                    evaluated_trigger_map[isid] = tid

        actual = joined[PREDICTION_TARGET].to_numpy(dtype=np.float64, copy=False)
        predicted = joined["_predicted_delay_min"].to_numpy(dtype=np.float64, copy=False)
        error, abs_error, sq_error = model.compute_errors(actual, predicted)

        target_delay_change = joined[DELAY_CHANGE_TARGET].to_numpy(dtype=np.float64, copy=False)
        identity_diff = float(np.max(np.abs(error - target_delay_change))) if error.size else 0.0
        if identity_diff > tolerance:
            raise IntegrityError(
                f"[{source_label}] Identity check failed: "
                f"max|error - target_delay_change_min| = {identity_diff:.3e} > {tolerance:.3e}"
            )
        if identity_diff > max_identity_diff:
            max_identity_diff = identity_diff

        overall_acc.update(error, abs_error, sq_error)

        # Global journey-equal MAE accumulation (float64 sum of |error| and count per journey_id)
        j_work = pd.DataFrame(
            {
                "journey_id": joined["journey_id"].astype(str),
                "_abs_err": abs_error.astype(np.float64, copy=False),
            }
        )
        j_grouped = j_work.groupby("journey_id", sort=False)["_abs_err"].agg(["sum", "count"])
        for jid, row in j_grouped.iterrows():
            s_jid = str(jid)
            journey_abs_error_sum[s_jid] = journey_abs_error_sum.get(s_jid, 0.0) + float(row["sum"])
            journey_sample_count[s_jid] = journey_sample_count.get(s_jid, 0) + int(row["count"])

        # Delay buckets
        delay_labels = assign_delay_buckets(joined[INPUT_FEATURE].to_numpy(dtype=np.float64))
        for bucket_name in delay_accs:
            mask = delay_labels == bucket_name
            if np.any(mask):
                delay_accs[bucket_name].update(error[mask], abs_error[mask], sq_error[mask])

        # Duration buckets
        duration_labels = assign_duration_buckets(
            joined["scheduled_segment_duration_min"].to_numpy(dtype=np.float64)
        )
        for bucket_name in duration_accs:
            mask = duration_labels == bucket_name
            if np.any(mask):
                duration_accs[bucket_name].update(error[mask], abs_error[mask], sq_error[mask])

        # Per-train metrics (retain per-train abs errors for exact percentiles)
        train_parts.append(_aggregate_group_chunk(joined, ["train_no"], error, abs_error, sq_error))
        train_codes = joined["train_no"].to_numpy()
        order = np.argsort(train_codes, kind="mergesort")
        sorted_trains = train_codes[order]
        sorted_abse = abs_error[order].astype(np.float32, copy=False)
        uniq_trains, start_idx = np.unique(sorted_trains, return_index=True)
        end_idx = np.append(start_idx[1:], len(sorted_trains))
        for tno, s_i, e_i in zip(uniq_trains, start_idx, end_idx):
            train_abs_errors.setdefault((str(tno),), []).append(sorted_abse[s_i:e_i].copy())

        # Station-pair metrics (additive exact metrics; avoids storing 60k tiny lists per split)
        pair_parts.append(
            _aggregate_group_chunk(
                joined,
                ["current_station_code", "destination_station_code"],
                error,
                abs_error,
                sq_error,
            )
        )

    if files_processed == 0 or overall_acc.n == 0:
        raise RuntimeError(f"No samples processed for split '{split}'")

    if len(seen_sample_ids) != overall_acc.n:
        raise IntegrityError(
            f"[{split}] Unique sample_id count ({len(seen_sample_ids)}) != "
            f"processed sample count ({overall_acc.n})"
        )

    all_sample_ids = (
        np.concatenate(sample_id_chunks) if len(sample_id_chunks) > 1 else sample_id_chunks[0]
    )
    distinct_journeys = set(journey_sample_count.keys())

    # Verify split membership and mappings against upstream authority (if available)
    integrity_report = _verify_split_against_authority(
        split=split,
        evaluated_sample_ids=all_sample_ids,
        evaluated_journeys=distinct_journeys,
        evaluated_dest_map=evaluated_dest_map,
        evaluated_journey_map=evaluated_journey_map,
        evaluated_trigger_map=evaluated_trigger_map,
        authority=authority,
    )

    journey_equal_mae_min = compute_journey_equal_mae(
        journey_abs_error_sum=journey_abs_error_sum,
        journey_sample_count=journey_sample_count,
        expected_n_samples=overall_acc.n,
    )

    overall_metrics = overall_acc.finalize()
    overall_metrics["split"] = split
    overall_metrics["files_processed"] = files_processed
    overall_metrics["n_journeys"] = len(distinct_journeys)
    overall_metrics["journey_equal_mae_min"] = journey_equal_mae_min
    overall_metrics["max_identity_diff_min"] = max_identity_diff

    all_errors = (
        np.concatenate(overall_acc.error_chunks)
        if len(overall_acc.error_chunks) > 1
        else overall_acc.error_chunks[0]
    )
    all_abs_errors = (
        np.concatenate(overall_acc.abs_error_chunks)
        if len(overall_acc.abs_error_chunks) > 1
        else overall_acc.abs_error_chunks[0]
    )

    # Overall table row: preserve every previous column and append journey_equal_mae_min
    overall_cols = (
        _ordered_metric_columns(
            ["split", "files_processed", "n_journeys"], include_percentiles=True
        )
        + ["max_identity_diff_min", "journey_equal_mae_min"]
    )
    overall_df = pd.DataFrame([overall_metrics])[overall_cols]

    # Delay bucket table
    delay_rows = []
    for idx, (bucket_name, _, _) in enumerate(DELAY_BUCKET_SPECS):
        acc = delay_accs[bucket_name]
        if acc.n == 0:
            continue
        row = acc.finalize()
        row["split"] = split
        row["bucket_order"] = idx
        row["delay_bucket"] = bucket_name
        row["pct_of_split"] = (acc.n / overall_acc.n) * 100.0
        delay_rows.append(row)
    delay_df = pd.DataFrame(delay_rows)[
        _ordered_metric_columns(
            ["split", "bucket_order", "delay_bucket", "pct_of_split"],
            include_percentiles=True,
        )
    ]

    # Duration bucket table
    duration_rows = []
    for idx, (bucket_name, _, _) in enumerate(DURATION_BUCKET_SPECS):
        acc = duration_accs[bucket_name]
        if acc.n == 0:
            continue
        row = acc.finalize()
        row["split"] = split
        row["bucket_order"] = idx
        row["duration_bucket"] = bucket_name
        row["pct_of_split"] = (acc.n / overall_acc.n) * 100.0
        duration_rows.append(row)
    duration_df = pd.DataFrame(duration_rows)[
        _ordered_metric_columns(
            ["split", "bucket_order", "duration_bucket", "pct_of_split"],
            include_percentiles=True,
        )
    ]

    # Train-level table
    train_df = _finalize_group_table(
        split, train_parts, ["train_no"], abs_error_by_group=train_abs_errors
    )
    train_df = train_df.sort_values(["n_samples", "train_no"], ascending=[False, True]).reset_index(
        drop=True
    )
    train_df = train_df[_ordered_metric_columns(["split", "train_no"], include_percentiles=True)]

    # Station-pair table
    pair_df = _finalize_group_table(
        split,
        pair_parts,
        ["current_station_code", "destination_station_code"],
        abs_error_by_group=None,
    )
    pair_df = pair_df.sort_values(
        ["n_samples", "current_station_code", "destination_station_code"],
        ascending=[False, True, True],
    ).reset_index(drop=True)
    pair_df = pair_df[
        _ordered_metric_columns(
            ["split", "current_station_code", "destination_station_code"],
            include_percentiles=False,
        )
    ]

    # Error distribution table
    dist_df = pd.DataFrame(_build_error_distribution_rows(split, all_errors, all_abs_errors))

    return {
        "overall": overall_df,
        "delay_buckets": delay_df,
        "duration_buckets": duration_df,
        "train_metrics": train_df,
        "station_pair_metrics": pair_df,
        "error_distribution": dist_df,
        "integrity": integrity_report,
        "_sample_ids": all_sample_ids,
        "_journey_ids": distinct_journeys,
        "_observation_ids": evaluated_obs_ids,
    }


def _verify_cross_split_isolation(
    split_sample_ids: dict[str, np.ndarray],
    split_journey_ids: dict[str, set[str]],
    split_observation_ids: dict[str, set[str]],
) -> dict[str, int]:
    """Verify evaluated splits share zero sample_ids, journey_ids, or observation_ids."""
    names = sorted(split_sample_ids.keys())
    sample_overlaps = 0
    journey_overlaps = 0
    obs_overlaps = 0

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            s1, s2 = names[i], names[j]
            ov_samples = np.intersect1d(
                np.sort(split_sample_ids[s1]),
                np.sort(split_sample_ids[s2]),
                assume_unique=True,
            )
            if ov_samples.size > 0:
                sample_overlaps += int(ov_samples.size)
                raise IntegrityError(
                    f"Cross-split sample_id overlap between '{s1}' and '{s2}': "
                    f"count={ov_samples.size}, first_five={ov_samples[:5].tolist()}"
                )
            ov_journeys = split_journey_ids[s1] & split_journey_ids[s2]
            if ov_journeys:
                journey_overlaps += len(ov_journeys)
                raise IntegrityError(
                    f"Cross-split journey_id overlap between '{s1}' and '{s2}': "
                    f"count={len(ov_journeys)}, first_five={sorted(ov_journeys)[:5]}"
                )
            ov_obs = split_observation_ids[s1] & split_observation_ids[s2]
            if ov_obs:
                obs_overlaps += len(ov_obs)
                raise IntegrityError(
                    f"Cross-split observation_id overlap between '{s1}' and '{s2}': "
                    f"count={len(ov_obs)}, first_five={sorted(ov_obs)[:5]}"
                )

    return {
        "cross_split_sample_overlaps": sample_overlaps,
        "cross_split_journey_overlaps": journey_overlaps,
        "cross_split_observation_overlaps": obs_overlaps,
    }


def run_evaluation(
    release_dir: Path,
    results_dir: Path,
    splits: tuple[str, ...] = ALLOWED_SPLITS,
    return_integrity: bool = False,
) -> dict[str, pd.DataFrame] | tuple[dict[str, pd.DataFrame], dict[str, object]]:
    """Run Stage 3A evaluation across `splits` and save all six CSV result files."""
    for split in splits:
        if split not in ALLOWED_SPLITS:
            raise ValueError(f"Split '{split}' is not allowed in Stage 3A evaluation")

    authority = load_upstream_authority(release_dir, evaluated_splits=splits)

    model = PersistenceBaselineModel()
    model.fit()

    collected: dict[str, list[pd.DataFrame]] = {
        "overall": [],
        "delay_buckets": [],
        "duration_buckets": [],
        "train_metrics": [],
        "station_pair_metrics": [],
        "error_distribution": [],
    }
    split_sample_ids: dict[str, np.ndarray] = {}
    split_journey_ids: dict[str, set[str]] = {}
    split_obs_ids: dict[str, set[str]] = {}
    integrity_by_split: dict[str, object] = {}

    for split in splits:
        split_out = evaluate_split(release_dir, split, model, authority=authority)
        for key in collected:
            collected[key].append(split_out[key])  # type: ignore[arg-type]
        split_sample_ids[split] = split_out["_sample_ids"]  # type: ignore[assignment]
        split_journey_ids[split] = split_out["_journey_ids"]  # type: ignore[assignment]
        split_obs_ids[split] = split_out["_observation_ids"]  # type: ignore[assignment]
        integrity_by_split[split] = split_out["integrity"]

    cross_split = _verify_cross_split_isolation(
        split_sample_ids=split_sample_ids,
        split_journey_ids=split_journey_ids,
        split_observation_ids=split_obs_ids,
    )

    results_dir.mkdir(parents=True, exist_ok=True)

    outputs = {
        "overall_metrics.csv": pd.concat(collected["overall"], ignore_index=True),
        "delay_buckets.csv": pd.concat(collected["delay_buckets"], ignore_index=True),
        "duration_buckets.csv": pd.concat(collected["duration_buckets"], ignore_index=True),
        "train_metrics.csv": pd.concat(collected["train_metrics"], ignore_index=True),
        "station_pair_metrics.csv": pd.concat(collected["station_pair_metrics"], ignore_index=True),
        "error_distribution.csv": pd.concat(collected["error_distribution"], ignore_index=True),
    }

    for filename, df in outputs.items():
        df.to_csv(results_dir / filename, index=False)

    if return_integrity:
        summary: dict[str, object] = {
            "authority_available": authority.available,
            "authority_source": authority.source_description,
            "stage2b_vs_stage2c_mismatches": authority.stage2b_vs_stage2c_mismatches,
            "upstream_cross_split_sample_overlaps": authority.cross_split_sample_overlaps,
            "upstream_cross_split_journey_overlaps": authority.cross_split_journey_overlaps,
            "upstream_cross_split_observation_overlaps": authority.cross_split_observation_overlaps,
            "evaluated_cross_split": cross_split,
            "excluded_split_counts": authority.excluded_split_counts,
            "excluded_journey_counts": authority.excluded_journey_counts,
            "splits": integrity_by_split,
        }
        return outputs, summary

    return outputs


def default_release_dir() -> Path:
    """Resolve the repository's read-only V2.2 Release directory."""
    repo_root = Path(__file__).resolve().parents[2]
    return repo_root / "V2.2" / "Release"


def default_results_dir() -> Path:
    """Resolve the default `modelling/stage3a_baseline/results` directory."""
    return Path(__file__).resolve().parent / "results"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Stage 3A deterministic persistence baseline evaluation (read-only on data)."
    )
    parser.add_argument(
        "--release-dir",
        type=Path,
        default=default_release_dir(),
        help="Path to V2.2/Release directory containing context/targets or stage2a/stage2b.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=default_results_dir(),
        help="Output directory for Stage 3A CSV evaluation tables.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=list(ALLOWED_SPLITS),
        choices=list(ALLOWED_SPLITS),
        help="Splits to evaluate (only train and validation are permitted).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    outputs, integrity = run_evaluation(
        release_dir=args.release_dir,
        results_dir=args.results_dir,
        splits=tuple(args.splits),
        return_integrity=True,
    )
    print("Stage 3A baseline evaluation complete.")
    print(outputs["overall_metrics.csv"].to_string(index=False))
    print("\nIntegrity verification summary:")
    for sp, rep in integrity["splits"].items():  # type: ignore[union-attr]
        print(
            f"  [{sp}] samples={rep['evaluated_samples']}, "
            f"journeys={rep['evaluated_journeys']}, "
            f"sha256={rep['evaluated_fingerprint_sha256']}, "
            f"authority_match={rep['fingerprint_match']}"
        )
    print(
        "  Cross-split overlaps (evaluated):",
        integrity["evaluated_cross_split"],
    )
    if integrity["authority_available"]:
        print(
            "  Excluded upstream counts (metadata only, unscored):",
            integrity["excluded_split_counts"],
        )


if __name__ == "__main__":
    main()
