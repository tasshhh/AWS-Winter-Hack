"""Full bounded-memory H5-v1 validation inference pipeline and atomic publisher (Agent 3)."""

from __future__ import annotations

import json
import math
import os
import platform
import shutil
import sys
import time
import tracemalloc
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

try:
    import psutil
except Exception:  # pragma: no cover
    psutil = None  # type: ignore[assignment]

from models.weather.h5.inference.contract import (
    CONTRACT_VERSION,
    DATA_ID_EXPECTED,
    EXPECTED_VALIDATION_JOURNEYS,
    EXPECTED_VALIDATION_PARTITIONS,
    EXPECTED_VALIDATION_ROWS,
    EXPECTED_VALIDATION_TRAINS,
    H4_CANONICAL_ABS_TOL_MIN,
    H4_K,
    H4_MANIFEST_SHA256_EXPECTED,
    H4_MIN_SUPPORT,
    LEVEL_ORDER,
    LEVEL_TO_BIT,
    PREDICTION_OUTPUT_COLUMNS,
    PREDICTION_OUTPUT_SPEC,
    RELEASE_NAME,
    RUN_ID,
    STAGE_NAME,
    WEATHER_K,
    WEATHER_MIN_SUPPORT,
    canonical_json_bytes,
    sha256_file,
)
from models.weather.h5.inference.predictor import H5Predictor
from models.weather.h5.inference.validator import (
    VerifiedFileEntry,
    VerifiedUpstreamStage,
    arrow_type_matches,
    validate_feature_dataframe_values,
    validate_validation_feature_parquet_schema,
    verify_h4_manifest_hash,
    verify_inputs_stage,
)

OUTPUT_ARROW_SCHEMA = pa.schema(
    [
        pa.field("sample_id", pa.int64(), nullable=False),
        pa.field("m0", pa.float64(), nullable=False),
        pa.field("h4", pa.float64(), nullable=False),
        pa.field("h5_a", pa.float64(), nullable=False),
        pa.field("h5_b", pa.float64(), nullable=False),
        pa.field("mask_a", pa.uint8(), nullable=False),
        pa.field("mask_b", pa.uint8(), nullable=False),
        pa.field("l1_support", pa.int64(), nullable=False),
    ]
)

CHANGED_ABS_EPS = 1e-12


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _rss_mb() -> float | None:
    if psutil is None:
        return None
    try:
        return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)
    except Exception:
        return None


def _package_versions() -> dict[str, str]:
    versions: dict[str, str] = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "pyarrow": pa.__version__,
    }
    if psutil is not None:
        versions["psutil"] = getattr(psutil, "__version__", "unknown")
    return versions


def _mask_bits_label(mask: int) -> str:
    if mask == 0:
        return "none"
    parts = [level for level in LEVEL_ORDER if mask & (1 << LEVEL_TO_BIT[level])]
    return ",".join(parts)


class _VariantDiagnosticsAccumulator:
    """Streaming accumulator for H5-A / H5-B inference diagnostics across partitions."""

    def __init__(self, variant: str, feature_col: str) -> None:
        self.variant = variant
        self.feature_col = feature_col
        self.total_rows: int = 0
        self.weather_present_rows: int = 0
        self.weather_missing_rows: int = 0
        self.weather_category_counts: dict[str, int] = {}

        # Mask histogram (0..31).
        self.mask_counts = np.zeros(32, dtype=np.int64)
        self.level_eligible_counts: dict[str, int] = {lvl: 0 for lvl in LEVEL_ORDER}

        # Distinguishing unavailable weather vs eligible-zero-change vs changed predictions.
        self.eligible_any_rows: int = 0
        self.ineligible_rows: int = 0
        self.ineligible_missing_weather_rows: int = 0
        self.ineligible_present_weather_rows: int = 0
        self.eligible_zero_change_rows: int = 0
        self.changed_rows: int = 0
        self.zero_mask_max_h4_diff: float = 0.0

        # Exact absolute diffs stored in compact float64 chunks for exact quantiles (1.52M floats ~ 12 MB).
        self._abs_diff_chunks: list[np.ndarray] = []
        self._eligible_abs_diff_chunks: list[np.ndarray] = []
        self.gt_1_min: int = 0
        self.gt_5_min: int = 0
        self.gt_15_min: int = 0

        # Route coverage breakdown (used for H5-B partial vs full coverage reporting).
        self.coverage_zero_or_null: int = 0
        self.coverage_partial: int = 0
        self.coverage_full: int = 0
        self.partial_cov_eligible: int = 0
        self.full_cov_eligible: int = 0

    def update(
        self,
        *,
        h4: np.ndarray,
        h5: np.ndarray,
        mask: np.ndarray,
        weather_series: pd.Series,
        coverage: np.ndarray,
    ) -> None:
        n = len(h4)
        self.total_rows += n

        present = weather_series.notna().to_numpy(dtype=bool)
        n_present = int(np.sum(present))
        self.weather_present_rows += n_present
        self.weather_missing_rows += n - n_present

        if n_present > 0:
            vals, cnts = np.unique(
                weather_series.iloc[np.flatnonzero(present)].to_numpy(dtype=np.int8, copy=False),
                return_counts=True,
            )
            for v, c in zip(vals.tolist(), cnts.tolist()):
                key = str(int(v))
                self.weather_category_counts[key] = self.weather_category_counts.get(key, 0) + int(c)

        # Coverage breakdown.
        cov_valid = ~np.isnan(coverage)
        is_full = cov_valid & (coverage >= 1.0 - 1e-12)
        is_partial = cov_valid & (coverage > 0.0) & (~is_full)
        is_zero_null = ~is_full & ~is_partial
        self.coverage_full += int(np.sum(is_full))
        self.coverage_partial += int(np.sum(is_partial))
        self.coverage_zero_or_null += int(np.sum(is_zero_null))

        # Mask counts & per-level eligibility.
        self.mask_counts += np.bincount(mask.astype(np.int64), minlength=32)
        for lvl in LEVEL_ORDER:
            bit = np.uint8(1 << LEVEL_TO_BIT[lvl])
            self.level_eligible_counts[lvl] += int(np.sum((mask & bit) != 0))

        elig = mask != 0
        inelig = ~elig
        n_elig = int(np.sum(elig))
        self.eligible_any_rows += n_elig
        self.ineligible_rows += n - n_elig
        self.ineligible_missing_weather_rows += int(np.sum(inelig & (~present)))
        self.ineligible_present_weather_rows += int(np.sum(inelig & present))
        self.partial_cov_eligible += int(np.sum(is_partial & elig))
        self.full_cov_eligible += int(np.sum(is_full & elig))

        abs_diff = np.abs(h5 - h4)
        if np.any(inelig):
            zdiff = float(np.max(abs_diff[inelig]))
            if zdiff > self.zero_mask_max_h4_diff:
                self.zero_mask_max_h4_diff = zdiff

        changed = elig & (abs_diff > CHANGED_ABS_EPS)
        elig_zero_change = elig & (abs_diff <= CHANGED_ABS_EPS)
        self.changed_rows += int(np.sum(changed))
        self.eligible_zero_change_rows += int(np.sum(elig_zero_change))

        self.gt_1_min += int(np.sum(abs_diff > 1.0))
        self.gt_5_min += int(np.sum(abs_diff > 5.0))
        self.gt_15_min += int(np.sum(abs_diff > 15.0))

        self._abs_diff_chunks.append(abs_diff.astype(np.float64, copy=True))
        if n_elig > 0:
            self._eligible_abs_diff_chunks.append(abs_diff[elig].astype(np.float64, copy=True))

    def finalize(self) -> dict[str, Any]:
        total = max(self.total_rows, 1)
        all_diffs = (
            np.concatenate(self._abs_diff_chunks)
            if self._abs_diff_chunks
            else np.empty(0, dtype=np.float64)
        )
        elig_diffs = (
            np.concatenate(self._eligible_abs_diff_chunks)
            if self._eligible_abs_diff_chunks
            else np.empty(0, dtype=np.float64)
        )

        def _dist_stats(arr: np.ndarray) -> dict[str, float]:
            if len(arr) == 0:
                return {
                    "mean": 0.0,
                    "p50": 0.0,
                    "p90": 0.0,
                    "p95": 0.0,
                    "max": 0.0,
                }
            q50, q90, q95 = np.quantile(arr, [0.50, 0.90, 0.95])
            return {
                "mean": float(np.mean(arr)),
                "p50": float(q50),
                "p90": float(q90),
                "p95": float(q95),
                "max": float(np.max(arr)),
            }

        nonzero_masks: dict[str, dict[str, Any]] = {}
        for m_val in range(32):
            cnt = int(self.mask_counts[m_val])
            if cnt > 0:
                nonzero_masks[str(m_val)] = {
                    "mask": m_val,
                    "levels": _mask_bits_label(m_val),
                    "rows": cnt,
                    "share": cnt / total,
                }

        level_elig: dict[str, dict[str, Any]] = {}
        for lvl in LEVEL_ORDER:
            cnt = int(self.level_eligible_counts[lvl])
            level_elig[lvl] = {
                "bit": LEVEL_TO_BIT[lvl],
                "rows": cnt,
                "share": cnt / total,
            }

        elig_denom = max(self.eligible_any_rows, 1)
        return {
            "variant": self.variant,
            "feature_col": self.feature_col,
            "total_rows": self.total_rows,
            "weather_availability": {
                "present_rows": self.weather_present_rows,
                "present_share": self.weather_present_rows / total,
                "missing_rows": self.weather_missing_rows,
                "missing_share": self.weather_missing_rows / total,
                "category_counts": dict(sorted(self.weather_category_counts.items())),
            },
            "route_coverage_strata": {
                "zero_or_null_rows": self.coverage_zero_or_null,
                "zero_or_null_share": self.coverage_zero_or_null / total,
                "partial_rows": self.coverage_partial,
                "partial_share": self.coverage_partial / total,
                "partial_eligible_rows": self.partial_cov_eligible,
                "partial_eligible_share_within_partial": (
                    self.partial_cov_eligible / self.coverage_partial
                    if self.coverage_partial > 0
                    else 0.0
                ),
                "full_rows": self.coverage_full,
                "full_share": self.coverage_full / total,
                "full_eligible_rows": self.full_cov_eligible,
                "full_eligible_share_within_full": (
                    self.full_cov_eligible / self.coverage_full if self.coverage_full > 0 else 0.0
                ),
            },
            "eligibility_breakdown": {
                "eligible_any_level_rows": self.eligible_any_rows,
                "eligible_any_level_share": self.eligible_any_rows / total,
                "eligible_changed_rows": self.changed_rows,
                "eligible_changed_share": self.changed_rows / total,
                "eligible_zero_change_rows": self.eligible_zero_change_rows,
                "eligible_zero_change_share": self.eligible_zero_change_rows / total,
                "ineligible_total_rows": self.ineligible_rows,
                "ineligible_total_share": self.ineligible_rows / total,
                "ineligible_due_to_missing_weather_rows": self.ineligible_missing_weather_rows,
                "ineligible_due_to_missing_weather_share": self.ineligible_missing_weather_rows / total,
                "ineligible_with_present_weather_insufficient_support_rows": self.ineligible_present_weather_rows,
                "ineligible_with_present_weather_insufficient_support_share": (
                    self.ineligible_present_weather_rows / total
                ),
                "zero_mask_max_abs_diff_vs_h4": self.zero_mask_max_h4_diff,
            },
            "level_eligibility": level_elig,
            "mask_distribution": nonzero_masks,
            "abs_adjustment_all_rows_min": {
                **_dist_stats(all_diffs),
                "gt_1_min_rows": self.gt_1_min,
                "gt_1_min_share": self.gt_1_min / total,
                "gt_5_min_rows": self.gt_5_min,
                "gt_5_min_share": self.gt_5_min / total,
                "gt_15_min_rows": self.gt_15_min,
                "gt_15_min_share": self.gt_15_min / total,
            },
            "abs_adjustment_eligible_rows_min": {
                **_dist_stats(elig_diffs),
                "gt_1_min_share_of_eligible": (
                    int(np.sum(elig_diffs > 1.0)) / elig_denom if len(elig_diffs) > 0 else 0.0
                ),
                "gt_5_min_share_of_eligible": (
                    int(np.sum(elig_diffs > 5.0)) / elig_denom if len(elig_diffs) > 0 else 0.0
                ),
                "gt_15_min_share_of_eligible": (
                    int(np.sum(elig_diffs > 15.0)) / elig_denom if len(elig_diffs) > 0 else 0.0
                ),
            },
        }


def _collect_trace_candidates(
    df: pd.DataFrame,
    preds: pd.DataFrame,
    collected: dict[str, dict[str, Any]],
) -> None:
    """Select deterministic representative rows for per-level inference traces.

    Prioritizes trains 12004 and 12003 where available, plus diverse examples spanning
    high/low L1 support, partial/full coverage, changed H5-A/H5-B, zero-mask fallback,
    and negative current delay.
    """
    train_no = df["train_no"]
    mask_a = preds["mask_a"].to_numpy(dtype=np.uint8, copy=False)
    mask_b = preds["mask_b"].to_numpy(dtype=np.uint8, copy=False)
    l1_sup = preds["l1_support"].to_numpy(dtype=np.int64, copy=False)
    h4 = preds["h4"].to_numpy(dtype=np.float64, copy=False)
    h5_a = preds["h5_a"].to_numpy(dtype=np.float64, copy=False)
    h5_b = preds["h5_b"].to_numpy(dtype=np.float64, copy=False)
    delay = df["current_delay_min"].to_numpy(dtype=np.float64, copy=False)
    cov = df["route_weather_coverage"].to_numpy(dtype=np.float64, na_value=np.nan)

    def _pick(slot: str, cond: np.ndarray, rank_score: np.ndarray | None = None) -> None:
        if slot in collected:
            return
        idxs = np.flatnonzero(cond)
        if len(idxs) == 0:
            return
        if rank_score is not None:
            chosen_idx = int(idxs[int(np.argmax(rank_score[idxs]))])
        else:
            chosen_idx = int(idxs[0])
        row_dict = df.iloc[chosen_idx].to_dict()
        # Convert pandas/numpy scalars to clean native types for trace_one.
        clean: dict[str, Any] = {}
        for k, v in row_dict.items():
            if pd.isna(v):
                clean[k] = None
            elif isinstance(v, (np.integer,)):
                clean[k] = int(v)
            elif isinstance(v, (np.floating,)):
                clean[k] = float(v)
            elif hasattr(v, "isoformat"):
                clean[k] = v.isoformat()
            else:
                clean[k] = v
        collected[slot] = clean

    diff_a = np.abs(h5_a - h4)
    diff_b = np.abs(h5_b - h4)
    diff_max = np.maximum(diff_a, diff_b)

    is_12004 = train_no.eq("12004").fillna(False).to_numpy(dtype=bool)
    is_12003 = train_no.eq("12003").fillna(False).to_numpy(dtype=bool)

    _pick("train_12004_active_weather", is_12004 & ((mask_a != 0) | (mask_b != 0)), diff_max)
    _pick("train_12004_any", is_12004, l1_sup.astype(np.float64))
    _pick("train_12003_active_weather", is_12003 & ((mask_a != 0) | (mask_b != 0)), diff_max)
    _pick("train_12003_any", is_12003, l1_sup.astype(np.float64))

    _pick(
        "both_a_and_b_all_levels",
        (mask_a == 31) & (mask_b == 31) & (diff_a > 0.5) & (diff_b > 0.5),
        diff_a + diff_b,
    )
    _pick(
        "partial_coverage_h5_b",
        (~np.isnan(cov)) & (cov > 0.0) & (cov < 1.0) & (mask_b != 0) & (diff_b > 0.5),
        diff_b,
    )
    _pick(
        "no_l1_support_coarse_fallback",
        (l1_sup == 0) & ((mask_a != 0) | (mask_b != 0)),
        diff_max,
    )
    _pick(
        "negative_delay_with_weather",
        (delay < 0.0) & ((mask_a != 0) | (mask_b != 0)),
        diff_max,
    )
    _pick(
        "zero_mask_fallback_both",
        (mask_a == 0) & (mask_b == 0),
        l1_sup.astype(np.float64),
    )


def _select_scalar_check_rows(
    df: pd.DataFrame,
    preds: pd.DataFrame,
    *,
    per_partition_quota: int = 8,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Deterministically sample diverse rows from a partition for scalar vs vectorized verification."""
    n = len(df)
    if n == 0:
        return []
    mask_a = preds["mask_a"].to_numpy(dtype=np.uint8, copy=False)
    mask_b = preds["mask_b"].to_numpy(dtype=np.uint8, copy=False)
    l1_sup = preds["l1_support"].to_numpy(dtype=np.int64, copy=False)
    delay = df["current_delay_min"].to_numpy(dtype=np.float64, copy=False)

    candidate_idxs: list[int] = []
    buckets = [
        np.flatnonzero((mask_a != 0) & (mask_b != 0)),
        np.flatnonzero((mask_a != 0) & (mask_b == 0)),
        np.flatnonzero((mask_a == 0) & (mask_b != 0)),
        np.flatnonzero((mask_a == 0) & (mask_b == 0)),
        np.flatnonzero(l1_sup == 0),
        np.flatnonzero(l1_sup >= 10),
        np.flatnonzero(delay < 0.0),
        np.array([0, n - 1], dtype=np.int64),
    ]
    seen: set[int] = set()
    for idxs in buckets:
        for idx in idxs[:2].tolist():
            iv = int(idx)
            if 0 <= iv < n and iv not in seen:
                seen.add(iv)
                candidate_idxs.append(iv)
            if len(candidate_idxs) >= per_partition_quota:
                break
        if len(candidate_idxs) >= per_partition_quota:
            break

    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for idx in candidate_idxs:
        f_row = {
            col: (None if pd.isna(df.iloc[idx][col]) else df.iloc[idx][col])
            for col in (
                "sample_id",
                "train_no",
                "train_type_normalized",
                "current_station_code",
                "destination_station_code",
                "current_zone",
                "destination_zone",
                "current_delay_min",
                "scheduled_segment_duration_min",
                "delay_bucket",
                "duration_bucket",
                "fog_a",
                "fog_b",
                "route_weather_coverage",
            )
        }
        p_row = {col: preds.iloc[idx][col] for col in PREDICTION_OUTPUT_COLUMNS}
        pairs.append((f_row, p_row))
    return pairs


def _check_existing_complete_stage(
    output_dir: Path,
    *,
    expected_data_id: str,
    expected_h4_sha: str,
    expected_inputs_sha: str,
    expected_artifacts_sha: str,
    expected_run_id: str,
) -> dict[str, Any] | None:
    """Return verified existing manifest if output_dir already holds an identical complete run.

    Raises RuntimeError if output_dir exists with partial, mismatched, or corrupted contents
    (never silently overwrites).
    """
    if not output_dir.exists():
        return None
    manifest_path = output_dir / "manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError(
            f"Output directory {output_dir} already exists without manifest.json. "
            "Refusing to overwrite partial or unmanaged directory."
        )
    try:
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(
            f"Existing manifest at {manifest_path} is unreadable/corrupt: {exc}"
        ) from exc

    if (
        existing.get("status") != "complete"
        or existing.get("contract") != CONTRACT_VERSION
        or existing.get("release") != RELEASE_NAME
        or existing.get("run_id") != expected_run_id
        or existing.get("stage") != STAGE_NAME
        or existing.get("data_id") != expected_data_id
        or existing.get("h4_manifest_sha256") != expected_h4_sha
        or existing.get("upstream", {}).get("inputs") != expected_inputs_sha
        or existing.get("upstream", {}).get("artifacts") != expected_artifacts_sha
    ):
        raise RuntimeError(
            f"Existing published stage at {output_dir} does not match current upstream inputs/config. "
            "Refusing to overwrite."
        )

    # Verify every declared file in existing manifest before reusing.
    files = existing.get("files", [])
    if not isinstance(files, list) or len(files) == 0:
        raise RuntimeError(f"Existing manifest at {manifest_path} has empty files list.")
    for entry in files:
        fpath = (output_dir / entry["path"]).resolve()
        if not fpath.is_file():
            raise RuntimeError(f"Existing published file missing: {fpath}")
        if fpath.stat().st_size != entry["bytes"]:
            raise RuntimeError(f"Existing published file size mismatch: {fpath}")
        if sha256_file(fpath) != entry["sha256"]:
            raise RuntimeError(f"Existing published file SHA-256 mismatch: {fpath}")

    return existing


def _render_inference_report(
    *,
    summary: dict[str, Any],
    traces: list[dict[str, Any]],
) -> str:
    """Render concise, evidence-grounded Markdown report (inference_report.md)."""
    pop = summary["population"]
    res = summary["resources"]
    a = summary["models"]["H5-A"]
    b = summary["models"]["H5-B"]
    checks = summary["verification"]

    lines: list[str] = [
        "# Fog Mode H5-v1 Inference Report (Agent 3)",
        "",
        "## 1. Run Identity & Lineage",
        f"- **Contract / Release / Run ID**: `{summary['contract']}` / `{summary['release']}` / `{summary['run_id']}`",
        f"- **Data ID**: `{summary['data_id']}`",
        f"- **H4 Manifest SHA-256**: `{summary['h4_manifest_sha256']}`",
        f"- **Inputs Manifest SHA-256 (Agent 1)**: `{summary['upstream']['inputs']}`",
        f"- **Artifacts Manifest SHA-256 (Agent 2)**: `{summary['upstream']['artifacts']}`",
        f"- **UTC Window**: `{res['started_utc']}` -> `{res['completed_utc']}` (`{res['duration_seconds']:.2f}s`)",
        f"- **Peak Memory**: tracemalloc `{res['tracemalloc_peak_mb']:.2f} MB`, RSS `{res['rss_mb_end']}` MB",
        "",
        "## 2. Validation Population & Verification",
        f"- **Partitions scored**: `{pop['partitions']}`",
        f"- **Total rows**: `{pop['rows']:,}` (unique `sample_id`: `{pop['unique_sample_ids']:,}`)",
        f"- **Distinct journeys**: `{pop['distinct_journeys']:,}`",
        f"- **Distinct train numbers**: `{pop['distinct_trains']:,}`",
        f"- **L1 ordinary support == 0**: `{pop['l1_support_zero_rows']:,}` (`{pop['l1_support_zero_share']:.4%}`)",
        f"- **Canonical H4_s1_k10 vs no-weather branch**: verified across all rows (tolerance `1e-9` min; zero-mask max diff H5-A `{a['eligibility_breakdown']['zero_mask_max_abs_diff_vs_h4']:.3e}`, H5-B `{b['eligibility_breakdown']['zero_mask_max_abs_diff_vs_h4']:.3e}`)",
        f"- **Scalar vs vectorized cross-check**: `{checks['scalar_vs_vectorized_rows']}` sampled rows, max abs diff `{checks['scalar_vs_vectorized_max_abs_diff']:.3e}` min",
        f"- **Dependency hashes rechecked at end**: `{checks['dependencies_reverified_at_end']}`",
        "",
        "## 3. Weather Eligibility & Prediction Shift Summary",
        "",
        "| Metric | H5-A (`fog_a`) | H5-B (`fog_b`) |",
        "|---|---:|---:|",
        f"| Weather present | {a['weather_availability']['present_rows']:,} ({a['weather_availability']['present_share']:.2%}) | {b['weather_availability']['present_rows']:,} ({b['weather_availability']['present_share']:.2%}) |",
        f"| Weather missing (null) | {a['weather_availability']['missing_rows']:,} ({a['weather_availability']['missing_share']:.2%}) | {b['weather_availability']['missing_rows']:,} ({b['weather_availability']['missing_share']:.2%}) |",
        f"| Eligible (mask != 0) | {a['eligibility_breakdown']['eligible_any_level_rows']:,} ({a['eligibility_breakdown']['eligible_any_level_share']:.2%}) | {b['eligibility_breakdown']['eligible_any_level_rows']:,} ({b['eligibility_breakdown']['eligible_any_level_share']:.2%}) |",
        f"| Eligible & changed (|diff| > 1e-12) | {a['eligibility_breakdown']['eligible_changed_rows']:,} ({a['eligibility_breakdown']['eligible_changed_share']:.2%}) | {b['eligibility_breakdown']['eligible_changed_rows']:,} ({b['eligibility_breakdown']['eligible_changed_share']:.2%}) |",
        f"| Eligible with zero change | {a['eligibility_breakdown']['eligible_zero_change_rows']:,} ({a['eligibility_breakdown']['eligible_zero_change_share']:.2%}) | {b['eligibility_breakdown']['eligible_zero_change_rows']:,} ({b['eligibility_breakdown']['eligible_zero_change_share']:.2%}) |",
        f"| Unavailable weather (mask == 0, weather null) | {a['eligibility_breakdown']['ineligible_due_to_missing_weather_rows']:,} ({a['eligibility_breakdown']['ineligible_due_to_missing_weather_share']:.2%}) | {b['eligibility_breakdown']['ineligible_due_to_missing_weather_rows']:,} ({b['eligibility_breakdown']['ineligible_due_to_missing_weather_share']:.2%}) |",
        f"| Present weather but nw < 3 / unseen (mask == 0) | {a['eligibility_breakdown']['ineligible_with_present_weather_insufficient_support_rows']:,} ({a['eligibility_breakdown']['ineligible_with_present_weather_insufficient_support_share']:.2%}) | {b['eligibility_breakdown']['ineligible_with_present_weather_insufficient_support_rows']:,} ({b['eligibility_breakdown']['ineligible_with_present_weather_insufficient_support_share']:.2%}) |",
        f"| |H5 - H4| Mean (all rows, min) | {a['abs_adjustment_all_rows_min']['mean']:.4f} | {b['abs_adjustment_all_rows_min']['mean']:.4f} |",
        f"| |H5 - H4| P50 / P90 / P95 (all rows, min) | {a['abs_adjustment_all_rows_min']['p50']:.4f} / {a['abs_adjustment_all_rows_min']['p90']:.4f} / {a['abs_adjustment_all_rows_min']['p95']:.4f} | {b['abs_adjustment_all_rows_min']['p50']:.4f} / {b['abs_adjustment_all_rows_min']['p90']:.4f} / {b['abs_adjustment_all_rows_min']['p95']:.4f} |",
        f"| |H5 - H4| Mean / P50 / P90 / P95 (eligible rows, min) | {a['abs_adjustment_eligible_rows_min']['mean']:.4f} / {a['abs_adjustment_eligible_rows_min']['p50']:.4f} / {a['abs_adjustment_eligible_rows_min']['p90']:.4f} / {a['abs_adjustment_eligible_rows_min']['p95']:.4f} | {b['abs_adjustment_eligible_rows_min']['mean']:.4f} / {b['abs_adjustment_eligible_rows_min']['p50']:.4f} / {b['abs_adjustment_eligible_rows_min']['p90']:.4f} / {b['abs_adjustment_eligible_rows_min']['p95']:.4f} |",
        f"| Share |H5 - H4| > 1 min (all rows) | {a['abs_adjustment_all_rows_min']['gt_1_min_share']:.2%} | {b['abs_adjustment_all_rows_min']['gt_1_min_share']:.2%} |",
        f"| Share |H5 - H4| > 5 min (all rows) | {a['abs_adjustment_all_rows_min']['gt_5_min_share']:.2%} | {b['abs_adjustment_all_rows_min']['gt_5_min_share']:.2%} |",
        f"| Share |H5 - H4| > 15 min (all rows) | {a['abs_adjustment_all_rows_min']['gt_15_min_share']:.2%} | {b['abs_adjustment_all_rows_min']['gt_15_min_share']:.2%} |",
        "",
        "### H5-B Route Weather Coverage Strata",
        f"- **Full coverage (`coverage == 1.0`)**: `{b['route_coverage_strata']['full_rows']:,}` (`{b['route_coverage_strata']['full_share']:.2%}`), eligible within stratum: `{b['route_coverage_strata']['full_eligible_rows']:,}` (`{b['route_coverage_strata']['full_eligible_share_within_full']:.2%}`)",
        f"- **Partial coverage (`0 < coverage < 1`)**: `{b['route_coverage_strata']['partial_rows']:,}` (`{b['route_coverage_strata']['partial_share']:.2%}`), eligible within stratum: `{b['route_coverage_strata']['partial_eligible_rows']:,}` (`{b['route_coverage_strata']['partial_eligible_share_within_partial']:.2%}`)",
        f"- **Zero or null coverage**: `{b['route_coverage_strata']['zero_or_null_rows']:,}` (`{b['route_coverage_strata']['zero_or_null_share']:.2%}`)",
        "",
        "## 4. Per-Level Eligibility",
        "",
        "| Level (Bit) | H5-A Eligible Rows (%) | H5-B Eligible Rows (%) |",
        "|---|---:|---:|",
    ]
    for lvl in LEVEL_ORDER:
        la = a["level_eligibility"][lvl]
        lb = b["level_eligibility"][lvl]
        lines.append(
            f"| `{lvl}` (bit {la['bit']}) | {la['rows']:,} ({la['share']:.2%}) | {lb['rows']:,} ({lb['share']:.2%}) |"
        )

    lines.extend(["", "## 5. Top Mask Distributions", ""])
    for variant, mdata in (("H5-A", a), ("H5-B", b)):
        lines.append(f"### {variant} Masks")
        lines.append("| Mask | Levels | Rows | Share |")
        lines.append("|---:|---|---:|---:|")
        ranked = sorted(
            mdata["mask_distribution"].values(), key=lambda x: x["rows"], reverse=True
        )[:12]
        for item in ranked:
            lines.append(
                f"| `{item['mask']}` | `{item['levels']}` | {item['rows']:,} | {item['share']:.2%} |"
            )
        lines.append("")

    lines.extend(["## 6. Per-Level Inference Traces", ""])
    lines.append(
        "_Note: Traces show strictly prediction-time inputs, ordinary H4 statistics (`n`, `m`), "
        "weather statistics (`nw`, `mw`), adjusted medians, and running corrections `c`. "
        "No validation targets or passenger outcomes are inspected or inferred._"
    )
    lines.append("")
    for tr in traces:
        meta = tr["sample_meta"]
        pred = tr["trace"]["prediction"]
        lines.append(
            f"### Trace `{tr['slot']}` — sample_id `{meta['sample_id']}` "
            f"(train `{meta['train_no']}`, `{meta['current_station_code']} -> {meta['destination_station_code']}`)"
        )
        lines.append(
            f"- Inputs: `current_delay_min={meta['current_delay_min']}`, "
            f"`scheduled_segment_duration_min={meta['scheduled_segment_duration_min']}`, "
            f"`delay_bucket={tr['trace']['delay_bucket']}`, `duration_bucket={tr['trace']['duration_bucket']}`, "
            f"`fog_a={meta['fog_a']}`, `fog_b={meta['fog_b']}`, `route_weather_coverage={meta['route_weather_coverage']}`"
        )
        lines.append(
            f"- Outputs: `m0={pred['m0']:.4f}`, `h4={pred['h4']:.4f}`, "
            f"`h5_a={pred['h5_a']:.4f}` (mask `{pred['mask_a']}`), "
            f"`h5_b={pred['h5_b']:.4f}` (mask `{pred['mask_b']}`), `l1_support={pred['l1_support']}`"
        )
        lines.append("")
        lines.append(
            "| Level | n | m | H4 c | A: nw | A: mw | A: adj | A: c | B: nw | B: mw | B: adj | B: c |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for lv in tr["trace"]["levels"]:
            m_str = "-" if lv["m"] is None else f"{lv['m']:.3f}"
            sa = lv["H5-A"]
            sb = lv["H5-B"]
            amw = "-" if sa["mw"] is None else f"{sa['mw']:.3f}"
            aadj = "-" if sa["adjusted_median"] is None else f"{sa['adjusted_median']:.3f}"
            bmw = "-" if sb["mw"] is None else f"{sb['mw']:.3f}"
            badj = "-" if sb["adjusted_median"] is None else f"{sb['adjusted_median']:.3f}"
            lines.append(
                f"| `{lv['level']}` | {lv['n']} | {m_str} | {lv['h4_c_after']:.3f} | "
                f"{sa['nw']}{'*' if sa['eligible'] else ''} | {amw} | {aadj} | {sa['c_after']:.3f} | "
                f"{sb['nw']}{'*' if sb['eligible'] else ''} | {bmw} | {badj} | {sb['c_after']:.3f} |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def run_inference_stage(
    *,
    inputs_dir: str | Path,
    artifacts_dir: str | Path,
    h4_dir: str | Path,
    output_dir: str | Path,
    expected_data_id: str | None = DATA_ID_EXPECTED,
    expected_h4_manifest_sha256: str | None = H4_MANIFEST_SHA256_EXPECTED,
    expected_run_id: str = RUN_ID,
    require_production_expectations: bool = True,
    chunk_size: int = 250_000,
) -> dict[str, Any]:
    """Run Agent 3's full H5-v1 validation inference stage and publish atomically.

    Publishes into ``output_dir`` via a unique temporary sibling directory, verifies
    every written Parquet file by re-reading schema, row counts, and SHA-256, writes
    ``manifest.json`` last, and atomically renames into place. Re-verifies upstream
    dependency hashes at the end.
    """
    started_utc = _utc_now_iso()
    t0 = time.perf_counter()
    tracemalloc.start()
    rss_start = _rss_mb()

    inputs_path = Path(inputs_dir).resolve()
    artifacts_path = Path(artifacts_dir).resolve()
    h4_path = Path(h4_dir).resolve()
    out_path = Path(output_dir).resolve()

    try:
        # 1. Verify H4 manifest SHA-256 directly.
        h4_manifest_sha = verify_h4_manifest_hash(
            h4_path,
            expected_h4_manifest_sha256=expected_h4_manifest_sha256,
        )

        # 2. Verify Agent 1 inputs manifest and ONLY validation/features/part-*.parquet files.
        inputs_stage: VerifiedUpstreamStage = verify_inputs_stage(
            inputs_path,
            expected_data_id=expected_data_id,
            expected_h4_manifest_sha256=h4_manifest_sha,
            expected_run_id=expected_run_id,
            require_production_partitions=require_production_expectations,
        )

        # 3. Load H5Predictor (verifies H4 tables, Agent 2 artifacts manifest, ancestry against
        #    Agent 1's inputs manifest SHA-256, H4 SHA match, and all 10 weather tables).
        predictor = H5Predictor(
            h4_dir=h4_path,
            artifacts_dir=artifacts_path,
            expected_data_id=inputs_stage.data_id,
            expected_h4_manifest_sha256=h4_manifest_sha,
            expected_inputs_manifest_sha256=inputs_stage.manifest_sha256,
            expected_run_id=expected_run_id,
            require_production_h4_rows=require_production_expectations,
        )
        artifacts_stage = predictor.artifacts_stage

        # Verify consistent data_id across direct and indirect dependencies.
        if inputs_stage.data_id != artifacts_stage.data_id:
            raise ValueError(
                f"data_id mismatch between inputs ({inputs_stage.data_id}) "
                f"and artifacts ({artifacts_stage.data_id})."
            )

        # Check whether an identical complete run already exists at output_dir.
        reused = _check_existing_complete_stage(
            out_path,
            expected_data_id=inputs_stage.data_id,
            expected_h4_sha=h4_manifest_sha,
            expected_inputs_sha=inputs_stage.manifest_sha256,
            expected_artifacts_sha=artifacts_stage.manifest_sha256,
            expected_run_id=expected_run_id,
        )
        if reused is not None:
            return {
                "reused": True,
                "output_dir": str(out_path),
                "manifest_path": str(out_path / "manifest.json"),
                "manifest_sha256": sha256_file(out_path / "manifest.json"),
                "manifest": reused,
            }

        # Prepare unique temporary sibling directory for atomic publish.
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_dir = out_path.parent / f".{out_path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex[:10]}"
        val_out_dir = tmp_dir / "validation"
        val_out_dir.mkdir(parents=True, exist_ok=False)

        try:
            # Sort validation partitions deterministically by relative path.
            part_entries: list[VerifiedFileEntry] = [
                inputs_stage.files_by_rel[k] for k in sorted(inputs_stage.files_by_rel.keys())
            ]

            seen_sample_ids: set[int] = set()
            seen_journeys: set[str] = set()
            seen_trains: set[str] = set()
            total_rows = 0
            l1_zero_rows = 0

            diag_a = _VariantDiagnosticsAccumulator("H5-A", "fog_a")
            diag_b = _VariantDiagnosticsAccumulator("H5-B", "fog_b")
            trace_candidates: dict[str, dict[str, Any]] = {}
            scalar_check_count = 0
            scalar_check_max_diff = 0.0

            written_files: list[dict[str, Any]] = []

            for part_entry in part_entries:
                arrow_in = validate_validation_feature_parquet_schema(
                    part_entry.abs_path,
                    expected_rows=part_entry.rows,
                )
                df_in = arrow_in.to_pandas()
                df_norm = validate_feature_dataframe_values(
                    df_in,
                    require_exact_schema_order=True,
                    source_label=part_entry.rel_path,
                )

                # Track cross-partition uniqueness of sample_id and population counts.
                part_sids = df_norm["sample_id"].to_numpy(dtype=np.int64, copy=False)
                prev_seen_len = len(seen_sample_ids)
                seen_sample_ids.update(int(x) for x in part_sids.tolist())
                if len(seen_sample_ids) != prev_seen_len + len(part_sids):
                    raise ValueError(
                        f"Duplicate sample_id detected across validation partitions at {part_entry.rel_path}."
                    )

                seen_journeys.update(df_norm["journey_id"].unique().tolist())
                seen_trains.update(df_norm["train_no"].dropna().unique().tolist())

                # Score partition in bounded memory.
                preds = predictor.predict_batch(df_norm, chunk_size=chunk_size)
                if len(preds) != len(df_norm):
                    raise RuntimeError(
                        f"Prediction row count mismatch on {part_entry.rel_path}: "
                        f"in={len(df_norm)}, out={len(preds)}."
                    )
                if not np.array_equal(
                    preds["sample_id"].to_numpy(dtype=np.int64, copy=False), part_sids
                ):
                    raise RuntimeError(
                        f"Prediction sample_id alignment mismatch on {part_entry.rel_path}."
                    )

                # Scalar vs vectorized cross-check on a reproducible sample per partition.
                for f_row, p_row in _select_scalar_check_rows(df_norm, preds):
                    scalar_res = predictor.predict_one(f_row)
                    scalar_check_count += 1
                    for float_col in ("m0", "h4", "h5_a", "h5_b"):
                        diff = abs(float(scalar_res[float_col]) - float(p_row[float_col]))
                        if diff > scalar_check_max_diff:
                            scalar_check_max_diff = diff
                        if diff > H4_CANONICAL_ABS_TOL_MIN:
                            raise RuntimeError(
                                f"Scalar vs vectorized mismatch on {part_entry.rel_path} "
                                f"sample_id={f_row['sample_id']} col={float_col}: "
                                f"scalar={scalar_res[float_col]!r}, vec={p_row[float_col]!r}."
                            )
                    for int_col in ("mask_a", "mask_b", "l1_support"):
                        if int(scalar_res[int_col]) != int(p_row[int_col]):
                            raise RuntimeError(
                                f"Scalar vs vectorized integer mismatch on {part_entry.rel_path} "
                                f"sample_id={f_row['sample_id']} col={int_col}: "
                                f"scalar={scalar_res[int_col]!r}, vec={p_row[int_col]!r}."
                            )

                # Update diagnostics.
                total_rows += len(preds)
                l1_zero_rows += int(
                    np.sum(preds["l1_support"].to_numpy(dtype=np.int64, copy=False) == 0)
                )
                cov_arr = df_norm["route_weather_coverage"].to_numpy(
                    dtype=np.float64, na_value=np.nan
                )
                diag_a.update(
                    h4=preds["h4"].to_numpy(dtype=np.float64, copy=False),
                    h5=preds["h5_a"].to_numpy(dtype=np.float64, copy=False),
                    mask=preds["mask_a"].to_numpy(dtype=np.uint8, copy=False),
                    weather_series=df_norm["fog_a"],
                    coverage=cov_arr,
                )
                diag_b.update(
                    h4=preds["h4"].to_numpy(dtype=np.float64, copy=False),
                    h5=preds["h5_b"].to_numpy(dtype=np.float64, copy=False),
                    mask=preds["mask_b"].to_numpy(dtype=np.uint8, copy=False),
                    weather_series=df_norm["fog_b"],
                    coverage=cov_arr,
                )
                _collect_trace_candidates(df_norm, preds, trace_candidates)

                # Write prediction partition preserving partition filename (validation/part-*.parquet).
                out_part_name = Path(part_entry.rel_path).name
                out_part_rel = f"validation/{out_part_name}"
                out_part_abs = val_out_dir / out_part_name

                out_arrow = pa.Table.from_arrays(
                    [
                        pa.array(preds["sample_id"].to_numpy(dtype=np.int64), type=pa.int64()),
                        pa.array(preds["m0"].to_numpy(dtype=np.float64), type=pa.float64()),
                        pa.array(preds["h4"].to_numpy(dtype=np.float64), type=pa.float64()),
                        pa.array(preds["h5_a"].to_numpy(dtype=np.float64), type=pa.float64()),
                        pa.array(preds["h5_b"].to_numpy(dtype=np.float64), type=pa.float64()),
                        pa.array(preds["mask_a"].to_numpy(dtype=np.uint8), type=pa.uint8()),
                        pa.array(preds["mask_b"].to_numpy(dtype=np.uint8), type=pa.uint8()),
                        pa.array(preds["l1_support"].to_numpy(dtype=np.int64), type=pa.int64()),
                    ],
                    schema=OUTPUT_ARROW_SCHEMA,
                )
                pq.write_table(out_arrow, out_part_abs, compression="ZSTD")

                # Re-read verification of written Parquet file.
                reread = pq.read_table(out_part_abs)
                if reread.num_rows != len(preds):
                    raise RuntimeError(
                        f"Re-read row mismatch on {out_part_rel}: wrote {len(preds)}, read {reread.num_rows}."
                    )
                if list(reread.column_names) != list(PREDICTION_OUTPUT_COLUMNS):
                    raise RuntimeError(
                        f"Re-read column mismatch on {out_part_rel}: {reread.column_names}."
                    )
                for col, logical in PREDICTION_OUTPUT_SPEC:
                    if not arrow_type_matches(reread.schema.field(col).type, logical):
                        raise RuntimeError(
                            f"Re-read Arrow dtype mismatch on {out_part_rel}.{col}: "
                            f"{reread.schema.field(col).type}."
                        )
                if not np.array_equal(
                    reread.column("sample_id").to_numpy(zero_copy_only=False), part_sids
                ):
                    raise RuntimeError(f"Re-read sample_id mismatch on {out_part_rel}.")

                written_files.append(
                    {
                        "path": out_part_rel,
                        "bytes": out_part_abs.stat().st_size,
                        "sha256": sha256_file(out_part_abs),
                        "rows": int(reread.num_rows),
                    }
                )

            # Enforce production population counts when running full release.
            if require_production_expectations:
                if len(part_entries) != EXPECTED_VALIDATION_PARTITIONS:
                    raise ValueError(
                        f"Expected {EXPECTED_VALIDATION_PARTITIONS} partitions, scored {len(part_entries)}."
                    )
                if total_rows != EXPECTED_VALIDATION_ROWS:
                    raise ValueError(
                        f"Expected {EXPECTED_VALIDATION_ROWS} validation rows, scored {total_rows}."
                    )
                if len(seen_journeys) != EXPECTED_VALIDATION_JOURNEYS:
                    raise ValueError(
                        f"Expected {EXPECTED_VALIDATION_JOURNEYS} validation journeys, observed {len(seen_journeys)}."
                    )
                if len(seen_trains) != EXPECTED_VALIDATION_TRAINS:
                    raise ValueError(
                        f"Expected {EXPECTED_VALIDATION_TRAINS} validation trains, observed {len(seen_trains)}."
                    )

            # Compute full per-level traces on collected representative rows.
            traces_payload: list[dict[str, Any]] = []
            for slot in sorted(trace_candidates.keys()):
                sample_meta = trace_candidates[slot]
                scoring_input = {
                    k: sample_meta[k]
                    for k in (
                        "sample_id",
                        "train_no",
                        "train_type_normalized",
                        "current_station_code",
                        "destination_station_code",
                        "current_zone",
                        "destination_zone",
                        "current_delay_min",
                        "scheduled_segment_duration_min",
                        "delay_bucket",
                        "duration_bucket",
                        "fog_a",
                        "fog_b",
                        "route_weather_coverage",
                    )
                }
                trace_res = predictor.trace_one(scoring_input)
                traces_payload.append(
                    {
                        "slot": slot,
                        "sample_meta": sample_meta,
                        "trace": trace_res,
                    }
                )

            # Re-verify upstream dependency hashes at end before writing diagnostics and manifest.
            h4_sha_end = verify_h4_manifest_hash(h4_path, expected_h4_manifest_sha256=h4_manifest_sha)
            inputs_sha_end = sha256_file(inputs_stage.manifest_path)
            artifacts_sha_end = sha256_file(artifacts_stage.manifest_path)
            if (
                h4_sha_end != h4_manifest_sha
                or inputs_sha_end != inputs_stage.manifest_sha256
                or artifacts_sha_end != artifacts_stage.manifest_sha256
            ):
                raise RuntimeError("Upstream manifest hash changed during inference execution.")

            for rel, entry in sorted(artifacts_stage.files_by_rel.items()):
                if sha256_file(entry.abs_path) != entry.sha256:
                    raise RuntimeError(f"Weather table hash changed during execution: {rel}")
            for level, fmeta in predictor.h4_predictor.manifest["files"].items():
                h4_table_path = (h4_path / fmeta["path"]).resolve()
                if sha256_file(h4_table_path) != fmeta["sha256"].lower():
                    raise RuntimeError(f"H4 table hash changed during execution: {level}")

            _, peak_bytes = tracemalloc.get_traced_memory()
            completed_utc = _utc_now_iso()
            elapsed_s = time.perf_counter() - t0
            rss_end = _rss_mb()

            diag_a_final = diag_a.finalize()
            diag_b_final = diag_b.finalize()

            diagnostics_summary: dict[str, Any] = {
                "contract": CONTRACT_VERSION,
                "release": RELEASE_NAME,
                "run_id": expected_run_id,
                "stage": STAGE_NAME,
                "data_id": inputs_stage.data_id,
                "h4_manifest_sha256": h4_manifest_sha,
                "upstream": {
                    "inputs": inputs_stage.manifest_sha256,
                    "artifacts": artifacts_stage.manifest_sha256,
                },
                "population": {
                    "partitions": len(part_entries),
                    "rows": total_rows,
                    "unique_sample_ids": len(seen_sample_ids),
                    "distinct_journeys": len(seen_journeys),
                    "distinct_trains": len(seen_trains),
                    "l1_support_zero_rows": l1_zero_rows,
                    "l1_support_zero_share": l1_zero_rows / max(total_rows, 1),
                },
                "weather_tables": predictor.weather_table_summary(),
                "models": {
                    "H5-A": diag_a_final,
                    "H5-B": diag_b_final,
                },
                "verification": {
                    "h4_canonical_tolerance_min": H4_CANONICAL_ABS_TOL_MIN,
                    "scalar_vs_vectorized_rows": scalar_check_count,
                    "scalar_vs_vectorized_max_abs_diff": scalar_check_max_diff,
                    "dependencies_reverified_at_end": True,
                },
                "resources": {
                    "started_utc": started_utc,
                    "completed_utc": completed_utc,
                    "duration_seconds": round(elapsed_s, 3),
                    "tracemalloc_peak_mb": round(peak_bytes / (1024 * 1024), 2),
                    "rss_mb_start": rss_start,
                    "rss_mb_end": rss_end,
                },
            }

            # Write diagnostic JSONs and Markdown report.
            summary_path = tmp_dir / "diagnostics_summary.json"
            summary_path.write_bytes(canonical_json_bytes(diagnostics_summary))
            written_files.append(
                {
                    "path": "diagnostics_summary.json",
                    "bytes": summary_path.stat().st_size,
                    "sha256": sha256_file(summary_path),
                    "rows": None,
                }
            )

            traces_path = tmp_dir / "example_traces.json"
            traces_path.write_bytes(canonical_json_bytes({"traces": traces_payload}))
            written_files.append(
                {
                    "path": "example_traces.json",
                    "bytes": traces_path.stat().st_size,
                    "sha256": sha256_file(traces_path),
                    "rows": len(traces_payload),
                }
            )

            report_md = _render_inference_report(
                summary=diagnostics_summary,
                traces=traces_payload,
            )
            report_path = tmp_dir / "inference_report.md"
            report_path.write_text(report_md, encoding="utf-8", newline="\n")
            written_files.append(
                {
                    "path": "inference_report.md",
                    "bytes": report_path.stat().st_size,
                    "sha256": sha256_file(report_path),
                    "rows": None,
                }
            )

            # Write manifest.json last (excluding its own digest).
            manifest_payload: dict[str, Any] = {
                "status": "complete",
                "contract": CONTRACT_VERSION,
                "release": RELEASE_NAME,
                "run_id": expected_run_id,
                "stage": STAGE_NAME,
                "data_id": inputs_stage.data_id,
                "h4_manifest_sha256": h4_manifest_sha,
                "upstream": {
                    "inputs": inputs_stage.manifest_sha256,
                    "artifacts": artifacts_stage.manifest_sha256,
                },
                "files": written_files,
                "config": {
                    "h4_variant": "H4_s1_k10",
                    "h4_min_support": H4_MIN_SUPPORT,
                    "h4_k": H4_K,
                    "weather_min_support": WEATHER_MIN_SUPPORT,
                    "weather_k": WEATHER_K,
                    "level_order": list(LEVEL_ORDER),
                    "mask_bit_mapping": {lvl: LEVEL_TO_BIT[lvl] for lvl in LEVEL_ORDER},
                    "h4_canonical_abs_tol_min": H4_CANONICAL_ABS_TOL_MIN,
                    "chunk_size": chunk_size,
                    "parquet_compression": "ZSTD",
                },
                "provenance": {
                    "agent": "Agent 3 (Inference)",
                    "inputs_dir": str(inputs_path),
                    "artifacts_dir": str(artifacts_path),
                    "h4_dir": str(h4_path),
                    "output_dir": str(out_path),
                    "python_executable": sys.executable,
                    "platform": platform.platform(),
                },
                "versions": _package_versions(),
                "utc_times": {
                    "started_utc": started_utc,
                    "completed_utc": completed_utc,
                },
                "resources": {
                    "duration_seconds": round(elapsed_s, 3),
                    "tracemalloc_peak_mb": round(peak_bytes / (1024 * 1024), 2),
                    "rss_mb_start": rss_start,
                    "rss_mb_end": rss_end,
                },
                "population": diagnostics_summary["population"],
            }

            manifest_tmp_path = tmp_dir / "manifest.json"
            manifest_tmp_path.write_bytes(canonical_json_bytes(manifest_payload))
            manifest_sha = sha256_file(manifest_tmp_path)

            # Atomic rename into final output_dir (refuse if destination appeared concurrently).
            if out_path.exists():
                raise RuntimeError(
                    f"Destination {out_path} appeared concurrently before atomic publish."
                )
            os.rename(tmp_dir, out_path)

            final_manifest_path = out_path / "manifest.json"
            final_manifest_sha = sha256_file(final_manifest_path)
            if final_manifest_sha != manifest_sha:
                raise RuntimeError("Manifest SHA-256 changed after atomic rename.")

            return {
                "reused": False,
                "output_dir": str(out_path),
                "manifest_path": str(final_manifest_path),
                "manifest_sha256": final_manifest_sha,
                "manifest": manifest_payload,
                "diagnostics": diagnostics_summary,
                "traces": traces_payload,
            }
        except Exception:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise
    finally:
        if tracemalloc.is_tracing():
            tracemalloc.stop()
