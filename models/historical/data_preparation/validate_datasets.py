"""Independent validation suite for prepared Stage 3B Parquet datasets (3B-v1).

Verifies:
  - Allowlisted splits only (`train`, `validation`).
  - Exact Arrow schemas and dtypes on every features and targets partition.
  - Exact 1-to-1 sample_id uniqueness and alignment per partition and globally.
  - Optional keyed pre/post comparison against source V2.2 context/targets.
  - Target residual identity (`target_delay_change_min == target_arrival_delay_min - current_delay_min`).
  - Bucket parity with `bucketing.py`.
  - Cross-split disjointness of both `sample_id` and `journey_id`.
  - Optional `dataset_manifest.json` SHA-256 and row-count verification.

Usage (from repository root):
    python -m models.historical.data_preparation.validate_datasets
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .bucketing import get_delay_buckets, get_duration_buckets
from .prepare_datasets import (
    ALLOWED_SPLITS,
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_REPORTS_DIR,
    DEFAULT_SOURCE_ROOT,
    DataIntegrityError,
    EXPECTED_SPLIT_ROWS,
    EXPECTED_TOTAL_ROWS,
    FEATURE_ARROW_SCHEMA,
    FEATURE_COLUMNS,
    FLOAT_FEATURE_COLUMNS,
    STRING_FEATURE_COLUMNS,
    TARGET_ARROW_SCHEMA,
    TARGET_COLUMNS,
    TARGET_IDENTITY_ATOL,
    decode_v22_int64_ids,
    normalize_train_type_series,
    require_allowed_split,
    sha256_file,
)


def _compare_partition_against_source(
    prep_feat: pd.DataFrame,
    prep_tgt: pd.DataFrame,
    src_ctx_path: Path,
    src_tgt_path: Path,
) -> None:
    """Confirm exact pre/post ID sets and unchanged feature/target values by keyed join."""
    src_ctx = pd.read_parquet(src_ctx_path)
    src_tgt = pd.read_parquet(src_tgt_path)

    if len(src_ctx) != len(prep_feat) or len(src_tgt) != len(prep_tgt):
        raise DataIntegrityError(
            f"{src_ctx_path.name}: row count mismatch against source "
            f"(src_ctx={len(src_ctx)}, prep_feat={len(prep_feat)}, "
            f"src_tgt={len(src_tgt)}, prep_tgt={len(prep_tgt)})"
        )

    src_ids, _ = decode_v22_int64_ids(src_ctx)
    src_expected = pd.DataFrame(
        {
            "sample_id": src_ids["sample_id"],
            "journey_id": src_ids["journey_id"],
            "trigger_id": src_ids["trigger_id"],
            "destination_event_id": src_ids["destination_event_id"],
            "train_no": src_ctx["train_no"].astype("string"),
            "train_type_normalized": (
                normalize_train_type_series(src_ctx["train_type"])
                if "train_type" in src_ctx.columns
                else normalize_train_type_series(src_ctx["train_type_normalized"])
            ),
            "current_station_code": src_ctx["current_station_code"].astype("string"),
            "destination_station_code": src_ctx["destination_station_code"].astype("string"),
            "current_delay_min": src_ctx["current_delay_min"].to_numpy(dtype=np.float64),
            "scheduled_segment_duration_min": src_ctx[
                "scheduled_segment_duration_min"
            ].to_numpy(dtype=np.float64),
            "current_zone": src_ctx["current_zone"].astype("string"),
            "destination_zone": src_ctx["destination_zone"].astype("string"),
        }
    )
    for col in STRING_FEATURE_COLUMNS:
        s = src_expected[col].astype("string")
        src_expected[col] = s.mask(s.str.strip() == "", pd.NA)

    src_f = src_expected.set_index("sample_id").sort_index()
    got_f = prep_feat.set_index("sample_id").sort_index()
    if not src_f.index.equals(got_f.index):
        raise DataIntegrityError(f"{src_ctx_path.name}: prepared sample_id set != source context")

    for col in src_f.columns:
        if col in FLOAT_FEATURE_COLUMNS:
            if not np.array_equal(
                src_f[col].to_numpy(dtype=np.float64),
                got_f[col].to_numpy(dtype=np.float64),
            ):
                raise DataIntegrityError(f"{src_ctx_path.name}: feature {col!r} differs from source")
        elif col in STRING_FEATURE_COLUMNS:
            if not src_f[col].astype("string").equals(got_f[col].astype("string")):
                raise DataIntegrityError(f"{src_ctx_path.name}: string feature {col!r} differs from source")
        else:
            if not np.array_equal(src_f[col].to_numpy(), got_f[col].to_numpy()):
                raise DataIntegrityError(f"{src_ctx_path.name}: ID column {col!r} differs from source")

    src_t = src_tgt[["sample_id", "target_arrival_delay_min", "target_delay_change_min"]].set_index("sample_id").sort_index()
    got_t = prep_tgt.set_index("sample_id").sort_index()
    if not src_t.index.equals(got_t.index):
        raise DataIntegrityError(f"{src_tgt_path.name}: prepared target sample_id set != source")
    for col in ("target_arrival_delay_min", "target_delay_change_min"):
        if not np.array_equal(
            src_t[col].to_numpy(dtype=np.float64),
            got_t[col].to_numpy(dtype=np.float64),
        ):
            raise DataIntegrityError(f"{src_tgt_path.name}: target {col!r} differs from source")


def validate_datasets(
    *,
    data_root: Path | str = DEFAULT_OUTPUT_ROOT,
    source_root: Path | str | None = DEFAULT_SOURCE_ROOT,
    manifest_path: Path | str | None = DEFAULT_REPORTS_DIR / "dataset_manifest.json",
    splits: Sequence[str] = ALLOWED_SPLITS,
    expect_full_release: bool = True,
) -> dict[str, Any]:
    """Validate prepared feature/target partitions end-to-end and return summary dict."""
    root = Path(data_root).resolve()
    src_root = Path(source_root).resolve() if source_root is not None else None
    validated_splits = tuple(require_allowed_split(s) for s in splits)

    manifest_data: dict[str, Any] | None = None
    manifest_file = Path(manifest_path).resolve() if manifest_path is not None else None
    if manifest_file is not None and manifest_file.is_file():
        manifest_data = json.loads(manifest_file.read_text(encoding="utf-8"))

    summary: dict[str, Any] = {
        "data_root": str(root),
        "splits": {},
        "cross_split": {},
        "manifest_verified": False,
        "source_parity_verified": src_root is not None,
    }

    for split in validated_splits:
        feat_dir = root / split / "features"
        tgt_dir = root / split / "targets"
        if not feat_dir.is_dir():
            raise FileNotFoundError(f"Missing prepared features directory: {feat_dir}")
        if not tgt_dir.is_dir():
            raise FileNotFoundError(f"Missing prepared targets directory: {tgt_dir}")

        feat_names = sorted(p.name for p in feat_dir.iterdir() if p.is_file() and p.suffix == ".parquet")
        tgt_names = sorted(p.name for p in tgt_dir.iterdir() if p.is_file() and p.suffix == ".parquet")
        if feat_names != tgt_names:
            raise DataIntegrityError(
                f"Split '{split}' filename mismatch: "
                f"only_in_features={sorted(set(feat_names) - set(tgt_names))}, "
                f"only_in_targets={sorted(set(tgt_names) - set(feat_names))}"
            )
        if not feat_names:
            raise DataIntegrityError(f"Split '{split}' has no Parquet files")

        manifest_part_map: dict[str, dict[str, Any]] = {}
        if manifest_data is not None and split in manifest_data.get("splits", {}):
            for p_meta in manifest_data["splits"][split].get("partitions", []):
                manifest_part_map[p_meta["filename"]] = p_meta
            if sorted(manifest_part_map.keys()) != feat_names:
                raise DataIntegrityError(
                    f"Manifest partition list mismatch for split '{split}'"
                )

        nulls_feat = {c: 0 for c in FEATURE_COLUMNS}
        nulls_tgt = {c: 0 for c in TARGET_COLUMNS}
        max_resid = 0.0
        total_rows = 0

        for fname in feat_names:
            f_path = feat_dir / fname
            t_path = tgt_dir / fname

            f_table = pq.read_table(f_path)
            t_table = pq.read_table(t_path)
            if not f_table.schema.equals(FEATURE_ARROW_SCHEMA, check_metadata=False):
                raise DataIntegrityError(f"{f_path}: Arrow schema mismatch: {f_table.schema}")
            if not t_table.schema.equals(TARGET_ARROW_SCHEMA, check_metadata=False):
                raise DataIntegrityError(f"{t_path}: Arrow schema mismatch: {t_table.schema}")

            f_df = f_table.to_pandas()
            t_df = t_table.to_pandas()

            if len(f_df) != len(t_df):
                raise DataIntegrityError(f"{fname}: row mismatch features={len(f_df)} vs targets={len(t_df)}")
            if f_df["sample_id"].isna().any() or not f_df["sample_id"].is_unique:
                raise DataIntegrityError(f"{fname}: null or duplicate sample_id in features")
            if t_df["sample_id"].isna().any() or not t_df["sample_id"].is_unique:
                raise DataIntegrityError(f"{fname}: null or duplicate sample_id in targets")

            # Keyed join verification (never assumes row order)
            merged = f_df[
                ["sample_id", "current_delay_min", "scheduled_segment_duration_min", "delay_bucket", "duration_bucket"]
            ].merge(t_df, on="sample_id", how="inner", validate="1:1", sort=False)
            if len(merged) != len(f_df):
                raise DataIntegrityError(f"{fname}: sample_id mismatch between features and targets")

            # Numeric finiteness & non-negativity
            for col in ("current_delay_min", "scheduled_segment_duration_min", "target_arrival_delay_min", "target_delay_change_min"):
                arr = merged[col].to_numpy(dtype=np.float64, copy=False)
                if not np.all(np.isfinite(arr)):
                    raise DataIntegrityError(f"{fname}: non-finite values in {col}")
            if np.any(merged["scheduled_segment_duration_min"].to_numpy(dtype=np.float64) < 0.0):
                raise DataIntegrityError(f"{fname}: negative scheduled_segment_duration_min")

            # Bucket parity
            exp_delay_b = get_delay_buckets(merged["current_delay_min"])
            exp_dur_b = get_duration_buckets(merged["scheduled_segment_duration_min"])
            if not np.array_equal(merged["delay_bucket"].to_numpy(dtype=np.int8), exp_delay_b):
                raise DataIntegrityError(f"{fname}: delay_bucket mismatch with bucketing.py")
            if not np.array_equal(merged["duration_bucket"].to_numpy(dtype=np.int8), exp_dur_b):
                raise DataIntegrityError(f"{fname}: duration_bucket mismatch with bucketing.py")

            # Target residual check
            diff = np.abs(
                merged["target_delay_change_min"].to_numpy(dtype=np.float64)
                - (
                    merged["target_arrival_delay_min"].to_numpy(dtype=np.float64)
                    - merged["current_delay_min"].to_numpy(dtype=np.float64)
                )
            )
            part_max_resid = float(np.max(diff)) if len(diff) else 0.0
            if part_max_resid > TARGET_IDENTITY_ATOL:
                raise DataIntegrityError(
                    f"{fname}: target residual {part_max_resid:.3e} > {TARGET_IDENTITY_ATOL}"
                )
            max_resid = max(max_resid, part_max_resid)

            # Optional source parity check
            if src_root is not None:
                _compare_partition_against_source(
                    f_df,
                    t_df,
                    src_root / "context" / split / fname,
                    src_root / "targets" / split / fname,
                )

            # Optional manifest SHA-256 and row check
            if fname in manifest_part_map:
                meta = manifest_part_map[fname]
                if int(meta["rows"]) != len(f_df):
                    raise DataIntegrityError(
                        f"{fname}: manifest rows={meta['rows']} != actual {len(f_df)}"
                    )
                if meta["features_sha256"] != sha256_file(f_path):
                    raise DataIntegrityError(f"{fname}: features SHA-256 mismatch against manifest")
                if meta["targets_sha256"] != sha256_file(t_path):
                    raise DataIntegrityError(f"{fname}: targets SHA-256 mismatch against manifest")

            for c in FEATURE_COLUMNS:
                nulls_feat[c] += int(f_df[c].isna().sum())
            for c in TARGET_COLUMNS:
                nulls_tgt[c] += int(t_df[c].isna().sum())
            total_rows += len(f_df)

        summary["splits"][split] = {
            "partition_count": len(feat_names),
            "rows": total_rows,
            "max_target_identity_abs_diff": max_resid,
            "null_counts_features": nulls_feat,
            "null_counts_targets": nulls_tgt,
        }

    # Global cross-partition uniqueness and cross-split disjointness via DuckDB
    con = duckdb.connect()
    try:
        for split in validated_splits:
            f_glob = str((root / split / "features" / "*.parquet").as_posix())
            t_glob = str((root / split / "targets" / "*.parquet").as_posix())
            f_cnt, f_dist_s, f_dist_j = con.execute(
                f"SELECT COUNT(*), COUNT(DISTINCT sample_id), COUNT(DISTINCT journey_id) "
                f"FROM read_parquet('{f_glob}')"
            ).fetchone()
            t_cnt, t_dist_s = con.execute(
                f"SELECT COUNT(*), COUNT(DISTINCT sample_id) FROM read_parquet('{t_glob}')"
            ).fetchone()
            if f_cnt != f_dist_s or t_cnt != t_dist_s or f_cnt != t_cnt:
                raise DataIntegrityError(
                    f"Split '{split}' global uniqueness failed: "
                    f"f_cnt={f_cnt}, f_dist={f_dist_s}, t_cnt={t_cnt}, t_dist={t_dist_s}"
                )
            if expect_full_release and split in EXPECTED_SPLIT_ROWS:
                if f_cnt != EXPECTED_SPLIT_ROWS[split]:
                    raise DataIntegrityError(
                        f"Split '{split}' row count {f_cnt:,} != expected {EXPECTED_SPLIT_ROWS[split]:,}"
                    )
            summary["splits"][split]["distinct_sample_ids"] = int(f_dist_s)
            summary["splits"][split]["distinct_journeys"] = int(f_dist_j)

        if "train" in validated_splits and "validation" in validated_splits:
            tr_glob = str((root / "train" / "features" / "*.parquet").as_posix())
            va_glob = str((root / "validation" / "features" / "*.parquet").as_posix())
            s_ov = int(
                con.execute(
                    f"SELECT COUNT(*) FROM ("
                    f"SELECT DISTINCT sample_id FROM read_parquet('{tr_glob}') "
                    f"INTERSECT SELECT DISTINCT sample_id FROM read_parquet('{va_glob}'))"
                ).fetchone()[0]
            )
            j_ov = int(
                con.execute(
                    f"SELECT COUNT(*) FROM ("
                    f"SELECT DISTINCT journey_id FROM read_parquet('{tr_glob}') "
                    f"INTERSECT SELECT DISTINCT journey_id FROM read_parquet('{va_glob}'))"
                ).fetchone()[0]
            )
            if s_ov > 0 or j_ov > 0:
                raise DataIntegrityError(
                    f"Cross-split leakage detected: sample_id_overlap={s_ov}, journey_id_overlap={j_ov}"
                )
            summary["cross_split"] = {
                "sample_id_overlap": s_ov,
                "journey_id_overlap": j_ov,
                "verified": True,
            }

        if expect_full_release and set(validated_splits) == set(ALLOWED_SPLITS):
            combined = sum(summary["splits"][s]["rows"] for s in validated_splits)
            if combined != EXPECTED_TOTAL_ROWS:
                raise DataIntegrityError(
                    f"Combined rows {combined:,} != expected {EXPECTED_TOTAL_ROWS:,}"
                )
            summary["combined_rows"] = combined
    finally:
        con.close()

    if manifest_data is not None:
        summary["manifest_verified"] = True

    return summary


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate prepared Stage 3B Parquet datasets against 3B-v1 contract."
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--skip-source-check", action="store_true")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_REPORTS_DIR / "dataset_manifest.json",
    )
    parser.add_argument("--splits", nargs="+", choices=list(ALLOWED_SPLITS), default=list(ALLOWED_SPLITS))
    parser.add_argument("--fixture-mode", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    result = validate_datasets(
        data_root=args.data_root,
        source_root=None if args.skip_source_check else args.source_root,
        manifest_path=args.manifest if args.manifest.is_file() else None,
        splits=args.splits,
        expect_full_release=not args.fixture_mode,
    )
    for split, info in result["splits"].items():
        print(
            f"[validate_datasets] PASS split={split} partitions={info['partition_count']} "
            f"rows={info['rows']:,} journeys={info['distinct_journeys']:,} "
            f"max_resid={info['max_target_identity_abs_diff']:.3e}",
            flush=True,
        )
    print(
        f"[validate_datasets] PASS cross_split={result['cross_split']} "
        f"manifest_verified={result['manifest_verified']} "
        f"source_parity={result['source_parity_verified']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
