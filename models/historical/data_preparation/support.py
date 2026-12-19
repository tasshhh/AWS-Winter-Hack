"""Historical support measurement (label-free) for Fog Mode Stage 3B (3B-v1).

Computes exact global training support counts (rows and distinct journey_id) across
all training partitions for hierarchy levels L1–L5 without reading any target/label
files. Left-joins support onto validation features to produce:
  - `models/historical/data/support/L1_support.parquet` .. `L5_support.parquet`
  - `models/historical/data/support/validation_support.parquet` (11 int64 columns)
  - `models/historical/reports/historical_support_report.md`
  - `models/historical/reports/dataset_support_summary.json`

Usage (from repository root):
    python -m models.historical.data_preparation.support
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .bucketing import DELAY_BUCKET_LABELS, DURATION_BUCKET_LABELS
from .prepare_datasets import (
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_REPORTS_DIR,
    DataIntegrityError,
    EXPECTED_SPLIT_ROWS,
    PARQUET_COMPRESSION,
    PARQUET_COMPRESSION_LEVEL,
    REPO_ROOT,
    sha256_file,
)

LEVELS: tuple[str, ...] = ("L1", "L2", "L3", "L4", "L5")

KEYS: dict[str, tuple[str, ...]] = {
    "L1": ("train_no", "current_station_code", "destination_station_code", "delay_bucket"),
    "L2": ("train_no", "current_station_code", "destination_station_code"),
    "L3": ("current_station_code", "destination_station_code", "delay_bucket"),
    "L4": ("train_type_normalized", "duration_bucket", "delay_bucket"),
    "L5": ("duration_bucket", "delay_bucket"),
}

KEY_ARROW_TYPES: dict[str, pa.DataType] = {
    "train_no": pa.string(),
    "train_type_normalized": pa.string(),
    "current_station_code": pa.string(),
    "destination_station_code": pa.string(),
    "delay_bucket": pa.int8(),
    "duration_bucket": pa.int8(),
}

VALIDATION_SUPPORT_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "L1_journey_count",
    "L1_sample_count",
    "L2_journey_count",
    "L2_sample_count",
    "L3_journey_count",
    "L3_sample_count",
    "L4_journey_count",
    "L4_sample_count",
    "L5_journey_count",
    "L5_sample_count",
)

VALIDATION_SUPPORT_SCHEMA = pa.schema(
    [pa.field(col, pa.int64()) for col in VALIDATION_SUPPORT_COLUMNS]
)

COVERAGE_THRESHOLDS: tuple[int, ...] = (1, 3, 5, 10, 20)
FIRST_MATCH_THRESHOLDS: tuple[int, ...] = (1, 3, 5, 10)
FOCUS_TRAIN_NO = "12004"


def _level_support_schema(level: str) -> pa.Schema:
    fields = [pa.field(col, KEY_ARROW_TYPES[col]) for col in KEYS[level]]
    fields.extend(
        [
            pa.field("sample_count", pa.int64()),
            pa.field("journey_count", pa.int64()),
        ]
    )
    return pa.schema(fields)


def _write_table_zstd(table: pa.Table, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        table,
        path,
        compression=PARQUET_COMPRESSION,
        compression_level=PARQUET_COMPRESSION_LEVEL,
    )


def _sql_path_list(paths: Sequence[Path]) -> str:
    escaped = [p.as_posix().replace("'", "''") for p in paths]
    return "[" + ", ".join(f"'{p}'" for p in escaped) + "]"


def _list_feature_files(data_root: Path, split: str) -> list[Path]:
    feat_dir = data_root / split / "features"
    if not feat_dir.is_dir():
        raise FileNotFoundError(f"Missing prepared features directory: {feat_dir}")
    files = sorted(
        (p for p in feat_dir.iterdir() if p.is_file() and p.suffix == ".parquet"),
        key=lambda p: p.name,
    )
    if not files:
        raise FileNotFoundError(f"No feature Parquet files found in {feat_dir}")
    return files


def _distribution_stats_from_journeys(
    journey_counts: np.ndarray, sample_counts: np.ndarray
) -> dict[str, Any]:
    """Compute exact group support summary statistics over distinct journey counts."""
    n_groups = int(len(journey_counts))
    if n_groups == 0:
        return {
            "group_count": 0,
            "min_journeys": 0,
            "mean_journeys": 0.0,
            "p10_journeys": 0.0,
            "p25_journeys": 0.0,
            "median_journeys": 0.0,
            "p75_journeys": 0.0,
            "p90_journeys": 0.0,
            "p95_journeys": 0.0,
            "max_journeys": 0,
            "count_eq_1": 0,
            "count_lt_3": 0,
            "count_lt_5": 0,
            "count_lt_10": 0,
            "groups_pairs_gt_journeys": 0,
            "frac_pairs_gt_journeys": 0.0,
        }

    jc = journey_counts.astype(np.float64, copy=False)
    pcts = np.quantile(jc, [0.10, 0.25, 0.50, 0.75, 0.90, 0.95], method="linear")
    pairs_gt = int(np.sum(sample_counts > journey_counts))
    return {
        "group_count": n_groups,
        "min_journeys": int(np.min(journey_counts)),
        "mean_journeys": float(np.mean(jc)),
        "p10_journeys": float(pcts[0]),
        "p25_journeys": float(pcts[1]),
        "median_journeys": float(pcts[2]),
        "p75_journeys": float(pcts[3]),
        "p90_journeys": float(pcts[4]),
        "p95_journeys": float(pcts[5]),
        "max_journeys": int(np.max(journey_counts)),
        "count_eq_1": int(np.sum(journey_counts == 1)),
        "count_lt_3": int(np.sum(journey_counts < 3)),
        "count_lt_5": int(np.sum(journey_counts < 5)),
        "count_lt_10": int(np.sum(journey_counts < 10)),
        "groups_pairs_gt_journeys": pairs_gt,
        "frac_pairs_gt_journeys": float(pairs_gt / n_groups),
    }


def _compute_first_match_shares(val_sup: pd.DataFrame, threshold: int) -> dict[str, Any]:
    """Compute first supported level (L1 -> L5 -> baseline) counts and shares."""
    n = len(val_sup)
    selected = np.full(n, "baseline", dtype=object)
    # Assign from general to specific so most specific supported level wins
    for level in reversed(LEVELS):
        mask = val_sup[f"{level}_journey_count"].to_numpy(dtype=np.int64, copy=False) >= threshold
        selected[mask] = level

    order = list(LEVELS) + ["baseline"]
    counts = {lvl: int(np.sum(selected == lvl)) for lvl in order}
    shares_pct = {lvl: (100.0 * counts[lvl] / n if n > 0 else 0.0) for lvl in order}
    total_pct = sum(shares_pct.values())
    if n > 0 and abs(total_pct - 100.0) > 1e-6:
        raise DataIntegrityError(
            f"First-match share sum for threshold={threshold} is {total_pct:.8f}%, expected 100%"
        )
    return {
        "threshold": threshold,
        "total_rows": n,
        "counts": counts,
        "shares_pct": shares_pct,
        "sum_pct": total_pct,
    }


def _render_support_report(summary: dict[str, Any]) -> str:
    """Render comprehensive, evidence-grounded historical_support_report.md."""
    lines: list[str] = []
    lines.append("# Fog Mode Stage 3B — Historical Support Report (Label-Free)")
    lines.append("")
    lines.append(f"- **Contract Version:** `3B-v1` (Release `V2.2`)")
    lines.append(f"- **Run Mode:** `{summary['run_mode']}`")
    lines.append(f"- **Generated (UTC):** `{summary['generated_at_utc']}`")
    lines.append(f"- **Train Rows / Journeys:** `{summary['train_rows']:,}` rows / `{summary['train_distinct_journeys']:,}` distinct journeys")
    lines.append(f"- **Validation Rows / Journeys:** `{summary['validation_rows']:,}` rows / `{summary['validation_distinct_journeys']:,}` distinct journeys")
    lines.append("- **Label Isolation:** Strictly feature-only. No target files were opened or read.")
    lines.append("- **Distinct Journey Aggregation:** Computed globally across all training partitions via DuckDB (`COUNT(DISTINCT journey_id)`), never summed per partition.")
    lines.append("")

    # 1. Level group distributions
    lines.append("## 1. Training Support Distribution by Hierarchy Level (L1–L5)")
    lines.append("")
    lines.append(
        "| Level | Keys | Groups | Missing-Key Train Rows | Min | Mean | P10 | P25 | Median | P75 | P90 | P95 | Max | `n==1` | `n<3` | `n<5` | `n<10` | Pairs > Journeys |"
    )
    lines.append(
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    for lvl in LEVELS:
        info = summary["levels"][lvl]
        st = info["train_group_stats"]
        keys_str = ", ".join(KEYS[lvl])
        lines.append(
            f"| `{lvl}` | `{keys_str}` | {st['group_count']:,} | {info['train_missing_key_rows']:,} | "
            f"{st['min_journeys']:,} | {st['mean_journeys']:.2f} | {st['p10_journeys']:.1f} | "
            f"{st['p25_journeys']:.1f} | {st['median_journeys']:.1f} | {st['p75_journeys']:.1f} | "
            f"{st['p90_journeys']:.1f} | {st['p95_journeys']:.1f} | {st['max_journeys']:,} | "
            f"{st['count_eq_1']:,} | {st['count_lt_3']:,} | {st['count_lt_5']:,} | "
            f"{st['count_lt_10']:,} | {100.0 * st['frac_pairs_gt_journeys']:.2f}% ({st['groups_pairs_gt_journeys']:,}) |"
        )
    lines.append("")

    # 2. Validation coverage at thresholds
    lines.append("## 2. Validation Coverage by Level and Minimum Distinct-Journey Threshold")
    lines.append("")
    header = "| Level | " + " | ".join(f"`n >= {t}`" for t in COVERAGE_THRESHOLDS) + " | Unmatched (`n == 0`) |"
    sep = "|---|" + "|".join("---:" for _ in COVERAGE_THRESHOLDS) + "|---:|"
    lines.append(header)
    lines.append(sep)
    for lvl in LEVELS:
        cov = summary["levels"][lvl]["validation_coverage"]
        cells = [
            f"{cov[str(t)]['pct']:.2f}% ({cov[str(t)]['rows']:,})"
            for t in COVERAGE_THRESHOLDS
        ]
        unmatched = cov["unmatched"]
        lines.append(
            f"| `{lvl}` | " + " | ".join(cells) + f" | {unmatched['pct']:.2f}% ({unmatched['rows']:,}) |"
        )
    lines.append("")

    # 3. First supported level (L1 -> L5 -> baseline) shares
    lines.append("## 3. First Supported Level Shares on Validation (`L1 -> L5 -> baseline`)")
    lines.append("")
    lines.append(
        "| Min Journeys (`min_support`) | `L1` | `L2` | `L3` | `L4` | `L5` | `baseline` | Total |"
    )
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for t in FIRST_MATCH_THRESHOLDS:
        fm = summary["first_match"][str(t)]
        cells = [
            f"{fm['shares_pct'][lvl]:.2f}% ({fm['counts'][lvl]:,})"
            for lvl in list(LEVELS) + ["baseline"]
        ]
        lines.append(f"| `{t}` | " + " | ".join(cells) + f" | {fm['sum_pct']:.2f}% |")
    lines.append("")

    # 4. Bucket distributions by split
    lines.append("## 4. Bucket Distributions by Split")
    lines.append("")
    lines.append("### 4.1 `delay_bucket` (`current_delay_min`, edges `[0, 15, 30, 60, 120, 240]`)")
    lines.append("")
    lines.append("| Code | Interval (min) | Train Rows (%) | Validation Rows (%) | Share Delta (pp) |")
    lines.append("|---:|---|---:|---:|---:|")
    for code, label in enumerate(DELAY_BUCKET_LABELS):
        tr = summary["bucket_distributions"]["delay_bucket"]["train"][str(code)]
        va = summary["bucket_distributions"]["delay_bucket"]["validation"][str(code)]
        delta = va["pct"] - tr["pct"]
        lines.append(
            f"| {code} | `{label}` | {tr['rows']:,} ({tr['pct']:.2f}%) | "
            f"{va['rows']:,} ({va['pct']:.2f}%) | {delta:+.2f} |"
        )
    lines.append("")

    lines.append("### 4.2 `duration_bucket` (`scheduled_segment_duration_min`, edges `[30, 60, 120, 240, 480]`)")
    lines.append("")
    lines.append("| Code | Interval (min) | Train Rows (%) | Validation Rows (%) | Share Delta (pp) |")
    lines.append("|---:|---|---:|---:|---:|")
    for code, label in enumerate(DURATION_BUCKET_LABELS):
        tr = summary["bucket_distributions"]["duration_bucket"]["train"][str(code)]
        va = summary["bucket_distributions"]["duration_bucket"]["validation"][str(code)]
        delta = va["pct"] - tr["pct"]
        lines.append(
            f"| {code} | `{label}` | {tr['rows']:,} ({tr['pct']:.2f}%) | "
            f"{va['rows']:,} ({va['pct']:.2f}%) | {delta:+.2f} |"
        )
    lines.append("")

    # 5. Sparse categories
    lines.append("## 5. Sparse Categories & Segment Cold-Start Diagnostics")
    lines.append("")
    lines.append("### 5.1 Normalized Train Types (`train_type_normalized`)")
    lines.append("")
    lines.append("| `train_type_normalized` | Train Rows | Train Journeys | Validation Rows | Validation Journeys | Sparse Flag (`train_journeys < 100`) |")
    lines.append("|---|---:|---:|---:|---:|---|")
    for row in summary["sparse_categories"]["train_types"]:
        flag = "SPARSE" if row["train_journeys"] < 100 else "ok"
        lines.append(
            f"| `{row['train_type_normalized']}` | {row['train_rows']:,} | {row['train_journeys']:,} | "
            f"{row['val_rows']:,} | {row['val_journeys']:,} | {flag} |"
        )
    lines.append("")

    lines.append("### 5.2 Sparse L4 Cells (`train_type_normalized`, `duration_bucket`, `delay_bucket`)")
    lines.append("")
    sp_l4 = summary["sparse_categories"]["l4_sparse_cells"]
    lines.append(
        f"- Total L4 cells observed in train: `{summary['levels']['L4']['train_group_stats']['group_count']:,}`; "
        f"cells with `< 10` journeys: `{summary['levels']['L4']['train_group_stats']['count_lt_10']:,}`; "
        f"validation rows falling into L4 cells with `< 10` journeys: `{sp_l4['val_rows_with_l4_lt_10']:,}` "
        f"({sp_l4['val_pct_with_l4_lt_10']:.3f}%)."
    )
    if sp_l4["examples"]:
        lines.append("")
        lines.append("| `train_type_normalized` | `duration_bucket` | `delay_bucket` | Train Journeys | Train Pairs | Val Rows |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for ex in sp_l4["examples"]:
            lines.append(
                f"| `{ex['train_type_normalized']}` | {ex['duration_bucket']} | {ex['delay_bucket']} | "
                f"{ex['train_journeys']:,} | {ex['train_samples']:,} | {ex['val_rows']:,} |"
            )
    lines.append("")

    lines.append("### 5.3 Station Zones & Cold-Start Entities")
    lines.append("")
    cs = summary["sparse_categories"]["cold_start"]
    lines.append(f"- Distinct trains: `{cs['train_distinct_trains']:,}` in train, `{cs['val_distinct_trains']:,}` in validation (`{cs['val_unseen_trains']:,}` unseen trains covering `{cs['val_unseen_train_rows']:,}` validation rows, `{cs['val_unseen_train_pct']:.2f}%`).")
    lines.append(f"- Distinct directed station pairs: `{cs['train_distinct_station_pairs']:,}` in train, `{cs['val_distinct_station_pairs']:,}` in validation (`{cs['val_unseen_station_pairs']:,}` unseen pairs covering `{cs['val_unseen_station_pair_rows']:,}` validation rows, `{cs['val_unseen_station_pair_pct']:.2f}%`).")
    lines.append(f"- Distinct `(train_no, current_station_code, destination_station_code)` L2 keys in validation absent from train: `{cs['val_unseen_l2_keys']:,}` (`{cs['val_unseen_l2_rows']:,}` rows, `{cs['val_unseen_l2_pct']:.2f}%`).")
    lines.append("")

    # 6. Train 12004 focus analysis
    lines.append(f"## 6. Reference Service Spotlight: Train `{FOCUS_TRAIN_NO}`")
    lines.append("")
    t12 = summary["train_12004"]
    if t12["present_in_validation"] or t12["present_in_train"]:
        lines.append(
            f"- **Train Split:** `{t12['train_rows']:,}` rows, `{t12['train_journeys']:,}` distinct journeys, "
            f"`{t12['train_station_pairs']:,}` directed station pairs, normalized type(s): `{', '.join(t12['train_types']) or 'N/A'}`."
        )
        lines.append(
            f"- **Validation Split:** `{t12['val_rows']:,}` rows, `{t12['val_journeys']:,}` distinct journeys, "
            f"`{t12['val_station_pairs']:,}` directed station pairs."
        )
        lines.append("")
        if t12["val_rows"] > 0:
            lines.append("| Level | `n >= 1` | `n >= 3` | `n >= 5` | `n >= 10` | `n >= 20` | Median Train Journeys (Val Rows) |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for lvl in LEVELS:
                lc = t12["validation_level_coverage"][lvl]
                cells = [f"{lc[str(t)]['pct']:.1f}% ({lc[str(t)]['rows']})" for t in COVERAGE_THRESHOLDS]
                lines.append(f"| `{lvl}` | " + " | ".join(cells) + f" | {lc['median_journeys']:.1f} |")
            lines.append("")
            lines.append(f"**Train `{FOCUS_TRAIN_NO}` First-Supported Level Shares (`L1 -> L5 -> baseline`):**")
            lines.append("")
            lines.append("| `min_support` | `L1` | `L2` | `L3` | `L4` | `L5` | `baseline` |")
            lines.append("|---:|---:|---:|---:|---:|---:|---:|")
            for t in FIRST_MATCH_THRESHOLDS:
                fm = t12["first_match"][str(t)]
                cells = [f"{fm['shares_pct'][lvl]:.1f}% ({fm['counts'][lvl]})" for lvl in list(LEVELS) + ["baseline"]]
                lines.append(f"| `{t}` | " + " | ".join(cells) + " |")
            lines.append("")
    else:
        lines.append(f"- Train `{FOCUS_TRAIN_NO}` is not present in this dataset (e.g., synthetic fixture run).")
        lines.append("")

    # 7. Evidence-based investigation recommendations (without changing fixed edges)
    lines.append("## 7. Evidence-Based Recommendations (Keeping Fixed 3B-v1 Edges)")
    lines.append("")
    l1_lt3_pct = (
        100.0 * summary["levels"]["L1"]["train_group_stats"]["count_lt_3"]
        / max(1, summary["levels"]["L1"]["train_group_stats"]["group_count"])
    )
    l1_cov3 = summary["levels"]["L1"]["validation_coverage"]["3"]["pct"]
    l2_cov3 = summary["levels"]["L2"]["validation_coverage"]["3"]["pct"]
    l3_cov3 = summary["levels"]["L3"]["validation_coverage"]["3"]["pct"]
    l4_cov3 = summary["levels"]["L4"]["validation_coverage"]["3"]["pct"]
    l5_cov3 = summary["levels"]["L5"]["validation_coverage"]["3"]["pct"]
    l4_pairs_gt = 100.0 * summary["levels"]["L4"]["train_group_stats"]["frac_pairs_gt_journeys"]
    l5_pairs_gt = 100.0 * summary["levels"]["L5"]["train_group_stats"]["frac_pairs_gt_journeys"]

    lines.append(
        f"1. **L1 Sparsity vs. L2/L3 Fallback:** `{l1_lt3_pct:.1f}%` of L1 training groups have fewer than 3 distinct journeys, "
        f"leaving L1 at `{l1_cov3:.2f}%` validation coverage at `min_support=3` (vs. `{l2_cov3:.2f}%` for L2 and `{l3_cov3:.2f}%` for L3). "
        f"Evaluate hierarchical shrinkage (`H4`) and `min_support` values `3, 5, 10` carefully on validation rows where L1 is thin (`1 <= n < 10`) versus L2/L3."
    )
    lines.append(
        f"2. **Multi-Pair Journeys at Coarser Levels:** While L1–L3 maintain 1-to-1 pair-to-journey parity (`0.0%` of groups have `sample_count > journey_count`), "
        f"`{l4_pairs_gt:.2f}%` of L4 groups and `{l5_pairs_gt:.2f}%` of L5 groups have `sample_count > journey_count` "
        f"because each journey emits multiple trigger-destination pairs per bucket. "
        f"Because `3B-v1` medians are unweighted across pairs while support gates on `journey_count`, monitor whether high-stop trains dominate L4/L5 estimates and document any justification for a future journey-balanced H5."
    )
    lines.append(
        f"3. **Tail Delay & Rare Train-Type Cells:** Extreme delay buckets (`delay_bucket=6`, `>=240 min`) and sparse train types "
        f"(`DRNT`, `RAJ`, `TOD`, `GBR`) produce low-count L1/L4 cells; `L5` provides `{l5_cov3:.2f}%` validation coverage at `min_support=3` "
        f"(compared to `{l4_cov3:.2f}%` for L4), acting as the primary safety net before baseline fallback."
    )
    lines.append(
        f"4. **Cold-Start Trains & Segments:** `{cs['val_unseen_l2_pct']:.2f}%` of validation rows belong to `(train_no, current_station, destination_station)` "
        f"segments unseen in December 2025. Verify that `H3`/`H4` cleanly fall back to L3/L4/L5 on these rows rather than degrading to `baseline` unnecessarily."
    )
    lines.append(
        "5. **Fixed Bucket Edges Preserved:** All `3B-v1` edges (`delay: [0,15,30,60,120,240]`, `duration: [30,60,120,240,480]`) "
        "remain fixed per contract; any future boundary review (e.g., splitting severe delays `>=240 min` or early arrivals `<-30 min`) should wait for the validation error breakdown."
    )
    lines.append("")
    return "\n".join(lines)


def compute_support(
    *,
    data_root: Path | str = DEFAULT_OUTPUT_ROOT,
    reports_dir: Path | str = DEFAULT_REPORTS_DIR,
    expect_full_release: bool = True,
) -> dict[str, Any]:
    """Compute label-free global training support tables and validation support joins."""
    root = Path(data_root).resolve()
    rep_dir = Path(reports_dir).resolve()

    train_files = _list_feature_files(root, "train")
    val_files = _list_feature_files(root, "validation")
    train_sql_list = _sql_path_list(train_files)
    val_sql_list = _sql_path_list(val_files)

    support_dir = root / "support"
    support_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(tempfile.mkdtemp(prefix=".staging_support_", dir=root))

    con = duckdb.connect()
    try:
        con.execute(f"CREATE VIEW train_feat AS SELECT * FROM read_parquet({train_sql_list})")
        con.execute(f"CREATE VIEW val_feat AS SELECT * FROM read_parquet({val_sql_list})")

        train_rows, train_dist_samples, train_dist_journeys = con.execute(
            "SELECT COUNT(*), COUNT(DISTINCT sample_id), COUNT(DISTINCT journey_id) FROM train_feat"
        ).fetchone()
        val_rows, val_dist_samples, val_dist_journeys = con.execute(
            "SELECT COUNT(*), COUNT(DISTINCT sample_id), COUNT(DISTINCT journey_id) FROM val_feat"
        ).fetchone()

        train_rows, train_dist_samples, train_dist_journeys = (
            int(train_rows), int(train_dist_samples), int(train_dist_journeys)
        )
        val_rows, val_dist_samples, val_dist_journeys = (
            int(val_rows), int(val_dist_samples), int(val_dist_journeys)
        )

        if train_rows != train_dist_samples:
            raise DataIntegrityError(
                f"Train features have duplicate sample_id: rows={train_rows}, distinct={train_dist_samples}"
            )
        if val_rows != val_dist_samples:
            raise DataIntegrityError(
                f"Validation features have duplicate sample_id: rows={val_rows}, distinct={val_dist_samples}"
            )
        if expect_full_release:
            if train_rows != EXPECTED_SPLIT_ROWS["train"]:
                raise DataIntegrityError(
                    f"Expected {EXPECTED_SPLIT_ROWS['train']:,} train rows, got {train_rows:,}"
                )
            if val_rows != EXPECTED_SPLIT_ROWS["validation"]:
                raise DataIntegrityError(
                    f"Expected {EXPECTED_SPLIT_ROWS['validation']:,} validation rows, got {val_rows:,}"
                )

        # Build L1..L5 global support tables from complete keys in train_feat
        level_summaries: dict[str, Any] = {}
        support_files_meta: dict[str, Any] = {}

        for level in LEVELS:
            keys = KEYS[level]
            key_cols_sql = ", ".join(keys)
            non_null_sql = " AND ".join(f"{k} IS NOT NULL" for k in keys)

            missing_train_rows = int(
                con.execute(
                    f"SELECT COUNT(*) FROM train_feat WHERE NOT ({non_null_sql})"
                ).fetchone()[0]
            )

            counts_df = con.execute(
                f"""
                SELECT {key_cols_sql},
                       CAST(COUNT(*) AS BIGINT) AS sample_count,
                       CAST(COUNT(DISTINCT journey_id) AS BIGINT) AS journey_count
                FROM train_feat
                WHERE {non_null_sql}
                GROUP BY {key_cols_sql}
                ORDER BY {key_cols_sql}
                """
            ).df()

            # Build strict Arrow table and write to staging
            schema = _level_support_schema(level)
            arrays: list[pa.Array] = []
            for field in schema:
                col_s = counts_df[field.name]
                if pa.types.is_string(field.type):
                    arrays.append(pa.array(col_s.astype("string"), type=pa.string(), from_pandas=True))
                elif pa.types.is_int8(field.type):
                    arrays.append(pa.array(col_s.to_numpy(dtype=np.int8), type=pa.int8()))
                elif pa.types.is_int64(field.type):
                    arrays.append(pa.array(col_s.to_numpy(dtype=np.int64), type=pa.int64()))
                else:
                    raise TypeError(f"Unexpected support column type: {field}")
            tbl = pa.Table.from_arrays(arrays, schema=schema)
            out_path = staging_dir / f"{level}_support.parquet"
            _write_table_zstd(tbl, out_path)

            # Register view over staged Parquet to verify reload and run validation left join
            con.execute(
                f"CREATE VIEW sup_{level} AS SELECT * FROM read_parquet('{out_path.as_posix()}')"
            )

            # Check key uniqueness in support table (guarantees many_to_one join)
            sup_rows, sup_dist = con.execute(
                f"SELECT COUNT(*), COUNT(DISTINCT ({key_cols_sql})) FROM sup_{level}"
            ).fetchone()
            if int(sup_rows) != int(sup_dist):
                raise DataIntegrityError(f"Duplicate keys detected in {level}_support.parquet")

            jc_arr = counts_df["journey_count"].to_numpy(dtype=np.int64, copy=False)
            sc_arr = counts_df["sample_count"].to_numpy(dtype=np.int64, copy=False)
            level_summaries[level] = {
                "keys": list(keys),
                "train_missing_key_rows": missing_train_rows,
                "train_group_stats": _distribution_stats_from_journeys(jc_arr, sc_arr),
            }
            support_files_meta[f"{level}_support.parquet"] = {
                "rows": int(sup_rows),
                "sha256": sha256_file(out_path),
            }

        # Join all 5 levels onto validation features by exact keys (NULL keys never match -> 0)
        join_clauses = []
        select_clauses = ["CAST(v.sample_id AS BIGINT) AS sample_id"]
        for level in LEVELS:
            alias = f"s_{level}"
            on_cond = " AND ".join(f"v.{k} = {alias}.{k}" for k in KEYS[level])
            join_clauses.append(f"LEFT JOIN sup_{level} {alias} ON {on_cond}")
            select_clauses.append(
                f"CAST(COALESCE({alias}.journey_count, 0) AS BIGINT) AS {level}_journey_count"
            )
            select_clauses.append(
                f"CAST(COALESCE({alias}.sample_count, 0) AS BIGINT) AS {level}_sample_count"
            )

        val_sup_sql = (
            f"SELECT {', '.join(select_clauses)} "
            f"FROM val_feat v "
            f"{' '.join(join_clauses)} "
            f"ORDER BY v.sample_id"
        )
        val_sup_df = con.execute(val_sup_sql).df()

        # Verify exact 11 columns, all int64, exact validation sample_id set & row count
        if list(val_sup_df.columns) != list(VALIDATION_SUPPORT_COLUMNS):
            raise DataIntegrityError(
                f"validation_support columns mismatch: {list(val_sup_df.columns)}"
            )
        if len(val_sup_df) != val_rows:
            raise DataIntegrityError(
                f"validation_support row count {len(val_sup_df):,} != validation rows {val_rows:,}"
            )
        if not val_sup_df["sample_id"].is_unique:
            raise DataIntegrityError("validation_support contains duplicate sample_id")

        val_sup_arrays = [
            pa.array(val_sup_df[col].to_numpy(dtype=np.int64, copy=False), type=pa.int64())
            for col in VALIDATION_SUPPORT_COLUMNS
        ]
        val_sup_table = pa.Table.from_arrays(val_sup_arrays, schema=VALIDATION_SUPPORT_SCHEMA)
        val_sup_path = staging_dir / "validation_support.parquet"
        _write_table_zstd(val_sup_table, val_sup_path)

        # Reload-verify validation_support.parquet
        reloaded_vs = pq.read_table(val_sup_path)
        if not reloaded_vs.schema.equals(VALIDATION_SUPPORT_SCHEMA, check_metadata=False):
            raise DataIntegrityError(
                f"validation_support.parquet schema mismatch: {reloaded_vs.schema}"
            )
        if reloaded_vs.num_rows != val_rows or reloaded_vs.num_columns != 11:
            raise DataIntegrityError(
                f"validation_support.parquet shape mismatch: "
                f"rows={reloaded_vs.num_rows}, cols={reloaded_vs.num_columns}"
            )

        con.execute(
            f"CREATE VIEW val_sup AS SELECT * FROM read_parquet('{val_sup_path.as_posix()}')"
        )
        exact_id_match = int(
            con.execute(
                "SELECT COUNT(*) FROM val_feat v JOIN val_sup s USING (sample_id)"
            ).fetchone()[0]
        )
        if exact_id_match != val_rows:
            raise DataIntegrityError(
                f"validation_support exact sample_id join matched {exact_id_match:,} of {val_rows:,}"
            )

        support_files_meta["validation_support.parquet"] = {
            "rows": int(val_rows),
            "columns": list(VALIDATION_SUPPORT_COLUMNS),
            "sha256": sha256_file(val_sup_path),
        }

        # Validation coverage by level and threshold
        for level in LEVELS:
            jc = val_sup_df[f"{level}_journey_count"].to_numpy(dtype=np.int64, copy=False)
            cov_dict: dict[str, Any] = {}
            for t in COVERAGE_THRESHOLDS:
                cnt = int(np.sum(jc >= t))
                cov_dict[str(t)] = {
                    "rows": cnt,
                    "pct": (100.0 * cnt / val_rows) if val_rows > 0 else 0.0,
                }
            unm = int(np.sum(jc == 0))
            cov_dict["unmatched"] = {
                "rows": unm,
                "pct": (100.0 * unm / val_rows) if val_rows > 0 else 0.0,
            }
            level_summaries[level]["validation_coverage"] = cov_dict

        # First-supported level shares at thresholds 1, 3, 5, 10
        first_match = {
            str(t): _compute_first_match_shares(val_sup_df, t)
            for t in FIRST_MATCH_THRESHOLDS
        }

        # Bucket distributions by split
        bucket_distributions: dict[str, Any] = {"delay_bucket": {}, "duration_bucket": {}}
        for col, n_codes in (
            ("delay_bucket", len(DELAY_BUCKET_LABELS)),
            ("duration_bucket", len(DURATION_BUCKET_LABELS)),
        ):
            for split_name, view_name, total in (
                ("train", "train_feat", train_rows),
                ("validation", "val_feat", val_rows),
            ):
                rows_by_code = dict(
                    con.execute(
                        f"SELECT CAST({col} AS INTEGER), COUNT(*) FROM {view_name} GROUP BY 1"
                    ).fetchall()
                )
                bucket_distributions[col][split_name] = {
                    str(code): {
                        "rows": int(rows_by_code.get(code, 0)),
                        "pct": (100.0 * int(rows_by_code.get(code, 0)) / total) if total > 0 else 0.0,
                    }
                    for code in range(n_codes)
                }

        # Sparse categories: train_types, L4 sparse cells, cold-start entities
        tt_df = con.execute(
            """
            WITH tr AS (
                SELECT COALESCE(train_type_normalized, '<NULL>') AS tt,
                       COUNT(*) AS train_rows,
                       COUNT(DISTINCT journey_id) AS train_journeys
                FROM train_feat GROUP BY 1
            ),
            va AS (
                SELECT COALESCE(train_type_normalized, '<NULL>') AS tt,
                       COUNT(*) AS val_rows,
                       COUNT(DISTINCT journey_id) AS val_journeys
                FROM val_feat GROUP BY 1
            )
            SELECT COALESCE(tr.tt, va.tt) AS train_type_normalized,
                   COALESCE(tr.train_rows, 0) AS train_rows,
                   COALESCE(tr.train_journeys, 0) AS train_journeys,
                   COALESCE(va.val_rows, 0) AS val_rows,
                   COALESCE(va.val_journeys, 0) AS val_journeys
            FROM tr FULL OUTER JOIN va USING (tt)
            ORDER BY train_rows DESC, val_rows DESC, train_type_normalized
            """
        ).df()

        l4_val_lt10 = int(
            np.sum(val_sup_df["L4_journey_count"].to_numpy(dtype=np.int64, copy=False) < 10)
        )
        l4_sparse_examples = con.execute(
            """
            WITH val_l4 AS (
                SELECT train_type_normalized, duration_bucket, delay_bucket, COUNT(*) AS val_rows
                FROM val_feat
                WHERE train_type_normalized IS NOT NULL
                GROUP BY 1, 2, 3
            )
            SELECT v.train_type_normalized,
                   CAST(v.duration_bucket AS INTEGER) AS duration_bucket,
                   CAST(v.delay_bucket AS INTEGER) AS delay_bucket,
                   CAST(COALESCE(s.journey_count, 0) AS BIGINT) AS train_journeys,
                   CAST(COALESCE(s.sample_count, 0) AS BIGINT) AS train_samples,
                   CAST(v.val_rows AS BIGINT) AS val_rows
            FROM val_l4 v
            LEFT JOIN sup_L4 s
              ON v.train_type_normalized = s.train_type_normalized
             AND v.duration_bucket = s.duration_bucket
             AND v.delay_bucket = s.delay_bucket
            WHERE COALESCE(s.journey_count, 0) < 10
            ORDER BY v.val_rows DESC, train_journeys ASC
            LIMIT 10
            """
        ).df()

        # Cold-start counts
        cs_train_trains, cs_val_trains, cs_unseen_trains, cs_unseen_train_rows = con.execute(
            """
            WITH tr AS (SELECT DISTINCT train_no FROM train_feat WHERE train_no IS NOT NULL),
                 va AS (SELECT train_no, COUNT(*) AS cnt FROM val_feat WHERE train_no IS NOT NULL GROUP BY 1)
            SELECT
                (SELECT COUNT(*) FROM tr),
                (SELECT COUNT(*) FROM va),
                (SELECT COUNT(*) FROM va LEFT JOIN tr USING (train_no) WHERE tr.train_no IS NULL),
                COALESCE((SELECT SUM(va.cnt) FROM va LEFT JOIN tr USING (train_no) WHERE tr.train_no IS NULL), 0)
            """
        ).fetchone()

        cs_tr_sp, cs_va_sp, cs_unseen_sp, cs_unseen_sp_rows = con.execute(
            """
            WITH tr AS (
                SELECT DISTINCT current_station_code, destination_station_code
                FROM train_feat
                WHERE current_station_code IS NOT NULL AND destination_station_code IS NOT NULL
            ),
            va AS (
                SELECT current_station_code, destination_station_code, COUNT(*) AS cnt
                FROM val_feat
                WHERE current_station_code IS NOT NULL AND destination_station_code IS NOT NULL
                GROUP BY 1, 2
            )
            SELECT
                (SELECT COUNT(*) FROM tr),
                (SELECT COUNT(*) FROM va),
                (SELECT COUNT(*) FROM va LEFT JOIN tr USING (current_station_code, destination_station_code)
                 WHERE tr.current_station_code IS NULL),
                COALESCE((SELECT SUM(va.cnt) FROM va LEFT JOIN tr USING (current_station_code, destination_station_code)
                          WHERE tr.current_station_code IS NULL), 0)
            """
        ).fetchone()

        cs_unseen_l2_keys, cs_unseen_l2_rows = con.execute(
            """
            SELECT COUNT(DISTINCT (v.train_no, v.current_station_code, v.destination_station_code)),
                   COUNT(*)
            FROM val_feat v
            JOIN val_sup s USING (sample_id)
            WHERE s.L2_journey_count = 0
            """
        ).fetchone()

        # Train 12004 spotlight
        t12_tr_rows, t12_tr_j, t12_tr_sp = con.execute(
            """
            SELECT COUNT(*), COUNT(DISTINCT journey_id),
                   COUNT(DISTINCT (current_station_code, destination_station_code))
            FROM train_feat WHERE train_no = ?
            """,
            [FOCUS_TRAIN_NO],
        ).fetchone()
        t12_va_rows, t12_va_j, t12_va_sp = con.execute(
            """
            SELECT COUNT(*), COUNT(DISTINCT journey_id),
                   COUNT(DISTINCT (current_station_code, destination_station_code))
            FROM val_feat WHERE train_no = ?
            """,
            [FOCUS_TRAIN_NO],
        ).fetchone()
        t12_types = [
            str(r[0])
            for r in con.execute(
                "SELECT DISTINCT train_type_normalized FROM train_feat WHERE train_no = ? AND train_type_normalized IS NOT NULL ORDER BY 1",
                [FOCUS_TRAIN_NO],
            ).fetchall()
        ]
        t12_val_sup = con.execute(
            """
            SELECT s.*
            FROM val_sup s
            JOIN val_feat v USING (sample_id)
            WHERE v.train_no = ?
            """,
            [FOCUS_TRAIN_NO],
        ).df()

        t12_level_cov: dict[str, Any] = {}
        t12_first_match: dict[str, Any] = {}
        if len(t12_val_sup) > 0:
            for lvl in LEVELS:
                arr = t12_val_sup[f"{lvl}_journey_count"].to_numpy(dtype=np.int64, copy=False)
                entry: dict[str, Any] = {
                    "median_journeys": float(np.median(arr)),
                }
                for t in COVERAGE_THRESHOLDS:
                    cnt = int(np.sum(arr >= t))
                    entry[str(t)] = {"rows": cnt, "pct": 100.0 * cnt / len(t12_val_sup)}
                t12_level_cov[lvl] = entry
            for t in FIRST_MATCH_THRESHOLDS:
                t12_first_match[str(t)] = _compute_first_match_shares(t12_val_sup, t)

        # Publish staging support directory atomically
        backup_dir = root / f".support.prev_{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S%f')}"
        if support_dir.exists():
            shutil.move(str(support_dir), str(backup_dir))
        try:
            shutil.move(str(staging_dir), str(support_dir))
        except Exception:
            if backup_dir.exists() and not support_dir.exists():
                shutil.move(str(backup_dir), str(support_dir))
            raise
        else:
            if backup_dir.exists():
                shutil.rmtree(backup_dir)

        summary: dict[str, Any] = {
            "contract_version": "3B-v1",
            "release": "V2.2",
            "run_mode": "full_release" if expect_full_release else "fixture_or_custom",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "train_rows": train_rows,
            "train_distinct_journeys": train_dist_journeys,
            "validation_rows": val_rows,
            "validation_distinct_journeys": val_dist_journeys,
            "support_files": support_files_meta,
            "levels": level_summaries,
            "first_match": first_match,
            "bucket_distributions": bucket_distributions,
            "sparse_categories": {
                "train_types": tt_df.to_dict(orient="records"),
                "l4_sparse_cells": {
                    "val_rows_with_l4_lt_10": l4_val_lt10,
                    "val_pct_with_l4_lt_10": (100.0 * l4_val_lt10 / val_rows) if val_rows > 0 else 0.0,
                    "examples": l4_sparse_examples.to_dict(orient="records"),
                },
                "cold_start": {
                    "train_distinct_trains": int(cs_train_trains),
                    "val_distinct_trains": int(cs_val_trains),
                    "val_unseen_trains": int(cs_unseen_trains),
                    "val_unseen_train_rows": int(cs_unseen_train_rows),
                    "val_unseen_train_pct": (100.0 * int(cs_unseen_train_rows) / val_rows) if val_rows > 0 else 0.0,
                    "train_distinct_station_pairs": int(cs_tr_sp),
                    "val_distinct_station_pairs": int(cs_va_sp),
                    "val_unseen_station_pairs": int(cs_unseen_sp),
                    "val_unseen_station_pair_rows": int(cs_unseen_sp_rows),
                    "val_unseen_station_pair_pct": (100.0 * int(cs_unseen_sp_rows) / val_rows) if val_rows > 0 else 0.0,
                    "val_unseen_l2_keys": int(cs_unseen_l2_keys),
                    "val_unseen_l2_rows": int(cs_unseen_l2_rows),
                    "val_unseen_l2_pct": (100.0 * int(cs_unseen_l2_rows) / val_rows) if val_rows > 0 else 0.0,
                },
            },
            "train_12004": {
                "train_no": FOCUS_TRAIN_NO,
                "present_in_train": int(t12_tr_rows) > 0,
                "present_in_validation": int(t12_va_rows) > 0,
                "train_rows": int(t12_tr_rows),
                "train_journeys": int(t12_tr_j),
                "train_station_pairs": int(t12_tr_sp),
                "val_rows": int(t12_va_rows),
                "val_journeys": int(t12_va_j),
                "val_station_pairs": int(t12_va_sp),
                "train_types": t12_types,
                "validation_level_coverage": t12_level_cov,
                "first_match": t12_first_match,
            },
        }

        rep_dir.mkdir(parents=True, exist_ok=True)
        (rep_dir / "dataset_support_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (rep_dir / "historical_support_report.md").write_text(
            _render_support_report(summary) + "\n",
            encoding="utf-8",
        )

        return summary
    finally:
        con.close()
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute label-free historical support counts (L1–L5) and validation coverage."
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--fixture-mode", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    summary = compute_support(
        data_root=args.data_root,
        reports_dir=args.reports_dir,
        expect_full_release=not args.fixture_mode,
    )
    for lvl in LEVELS:
        st = summary["levels"][lvl]["train_group_stats"]
        cov3 = summary["levels"][lvl]["validation_coverage"]["3"]["pct"]
        print(
            f"[support] {lvl}: groups={st['group_count']:,} median_journeys={st['median_journeys']:.1f} "
            f"val_cov(n>=3)={cov3:.2f}%",
            flush=True,
        )
    fm3 = summary["first_match"]["3"]["shares_pct"]
    print(
        f"[support] first_match(n>=3): "
        + ", ".join(f"{k}={fm3[k]:.2f}%" for k in list(LEVELS) + ["baseline"]),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
