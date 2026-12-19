"""Standalone read-only railway context compatibility comparator (train & validation only).

Compares two locally materialized V2.2 context roots across the exact 9 fields consumed by
Weather V2 feature generation to determine whether generated weather sidecars remain
bit-for-bit equivalent across 21-column vs 24-column context materializations.

Strictly forbids reading test/, boundary_quarantine/, or targets/ under either root.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import duckdb

from config import PERMITTED_SPLITS, assert_not_forbidden_path

WEATHER_EQUIVALENCE_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "train_no",
    "current_station_code",
    "destination_station_code",
    "prediction_timestamp_ist",
    "current_scheduled_arrival_ist",
    "destination_scheduled_arrival_ist",
    "current_delay_min",
    "scheduled_segment_duration_min",
)


def _list_split_files(root: Path, split: str) -> list[Path]:
    assert_not_forbidden_path(root)
    folder = root / split
    assert_not_forbidden_path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Split directory not found: {folder}")
    files = sorted(folder.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files found in: {folder}")
    for f in files:
        assert_not_forbidden_path(f)
    return files


def compare_context_roots(root_a: Path, root_b: Path, float_tol: float = 1e-9) -> dict:
    """Compare two context roots across train & validation strictly on the 9 Weather V2 columns."""
    assert_not_forbidden_path(root_a)
    assert_not_forbidden_path(root_b)

    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")

    report: dict = {
        "root_a": str(root_a),
        "root_b": str(root_b),
        "compared_columns": list(WEATHER_EQUIVALENCE_COLUMNS),
        "float_tolerance": float_tol,
        "splits": {},
        "cross_split_membership_check": {},
        "equivalent": True,
    }

    split_ids_a: dict[str, list[str]] = {}
    split_ids_b: dict[str, list[str]] = {}

    for split in PERMITTED_SPLITS:
        files_a = _list_split_files(root_a, split)
        files_b = _list_split_files(root_b, split)
        paths_a = [str(f) for f in files_a]
        paths_b = [str(f) for f in files_b]
        split_ids_a[split] = paths_a
        split_ids_b[split] = paths_b

        cols_a = con.execute("DESCRIBE SELECT * FROM read_parquet($1)", [paths_a[0]]).df()["column_name"].tolist()
        cols_b = con.execute("DESCRIBE SELECT * FROM read_parquet($1)", [paths_b[0]]).df()["column_name"].tolist()
        missing_a = [c for c in WEATHER_EQUIVALENCE_COLUMNS if c not in cols_a]
        missing_b = [c for c in WEATHER_EQUIVALENCE_COLUMNS if c not in cols_b]
        if missing_a or missing_b:
            raise ValueError(f"[{split}] Missing required columns: root_a={missing_a}, root_b={missing_b}")

        # Exact counts, duplicates, and membership symmetric difference
        m_row = con.execute(
            """
            WITH a AS (SELECT CAST(sample_id AS BIGINT) AS sample_id FROM read_parquet($1)),
                 b AS (SELECT CAST(sample_id AS BIGINT) AS sample_id FROM read_parquet($2))
            SELECT
                (SELECT COUNT(*) FROM a) AS rows_a,
                (SELECT COUNT(DISTINCT sample_id) FROM a) AS uniq_a,
                (SELECT COUNT(*) FROM b) AS rows_b,
                (SELECT COUNT(DISTINCT sample_id) FROM b) AS uniq_b,
                (SELECT COUNT(*) FROM (SELECT sample_id FROM a EXCEPT SELECT sample_id FROM b)) AS only_in_a,
                (SELECT COUNT(*) FROM (SELECT sample_id FROM b EXCEPT SELECT sample_id FROM a)) AS only_in_b
            """,
            [paths_a, paths_b],
        ).fetchone()

        rows_a, uniq_a, rows_b, uniq_b, only_in_a, only_in_b = [int(x) for x in m_row]
        dups_a = rows_a - uniq_a
        dups_b = rows_b - uniq_b

        # Per-column null differences & value differences across matched sample_ids
        col_diffs: dict[str, dict] = {}
        string_cols = ("train_no", "current_station_code", "destination_station_code")
        ts_cols = (
            "prediction_timestamp_ist",
            "current_scheduled_arrival_ist",
            "destination_scheduled_arrival_ist",
        )
        num_cols = ("current_delay_min", "scheduled_segment_duration_min")

        select_parts = []
        for c in string_cols:
            select_parts.append(f"SUM(CASE WHEN (a.{c} IS NULL) != (b.{c} IS NULL) THEN 1 ELSE 0 END) AS null_diff_{c}")
            select_parts.append(
                f"SUM(CASE WHEN a.{c} IS NOT NULL AND b.{c} IS NOT NULL AND CAST(a.{c} AS VARCHAR) != CAST(b.{c} AS VARCHAR) THEN 1 ELSE 0 END) AS val_diff_{c}"
            )
        for c in ts_cols:
            select_parts.append(f"SUM(CASE WHEN (a.{c} IS NULL) != (b.{c} IS NULL) THEN 1 ELSE 0 END) AS null_diff_{c}")
            select_parts.append(
                f"SUM(CASE WHEN a.{c} IS NOT NULL AND b.{c} IS NOT NULL AND epoch_us(a.{c}) != epoch_us(b.{c}) THEN 1 ELSE 0 END) AS val_diff_{c}"
            )
        for c in num_cols:
            select_parts.append(f"SUM(CASE WHEN (a.{c} IS NULL) != (b.{c} IS NULL) THEN 1 ELSE 0 END) AS null_diff_{c}")
            select_parts.append(
                f"SUM(CASE WHEN a.{c} IS NOT NULL AND b.{c} IS NOT NULL AND ABS(CAST(a.{c} AS DOUBLE) - CAST(b.{c} AS DOUBLE)) > {float_tol} THEN 1 ELSE 0 END) AS val_diff_{c}"
            )

        diff_df = con.execute(
            f"""
            SELECT COUNT(*) AS n_joined, {", ".join(select_parts)}
            FROM read_parquet($1) a
            INNER JOIN read_parquet($2) b
                ON CAST(a.sample_id AS BIGINT) = CAST(b.sample_id AS BIGINT)
            """,
            [paths_a, paths_b],
        ).df().iloc[0]

        n_joined = int(diff_df["n_joined"])
        any_col_diff = False
        for c in string_cols + ts_cols + num_cols:
            raw_nd = diff_df[f"null_diff_{c}"]
            raw_vd = diff_df[f"val_diff_{c}"]
            nd = 0 if raw_nd is None or (isinstance(raw_nd, float) and raw_nd != raw_nd) else int(raw_nd)
            vd = 0 if raw_vd is None or (isinstance(raw_vd, float) and raw_vd != raw_vd) else int(raw_vd)
            col_diffs[c] = {"null_differences": nd, "value_differences": vd}
            if nd > 0 or vd > 0:
                any_col_diff = True

        partition_filenames_match = [f.name for f in files_a] == [f.name for f in files_b]
        split_ok = (
            dups_a == 0
            and dups_b == 0
            and only_in_a == 0
            and only_in_b == 0
            and rows_a == rows_b
            and not any_col_diff
        )
        if not split_ok:
            report["equivalent"] = False

        report["splits"][split] = {
            "files_a": len(files_a),
            "files_b": len(files_b),
            "partition_filenames_match": partition_filenames_match,
            "schema_columns_a": cols_a,
            "schema_columns_b": cols_b,
            "extra_columns_in_b": [c for c in cols_b if c not in cols_a],
            "extra_columns_in_a": [c for c in cols_a if c not in cols_b],
            "rows_a": rows_a,
            "rows_b": rows_b,
            "duplicates_a": dups_a,
            "duplicates_b": dups_b,
            "only_in_a": only_in_a,
            "only_in_b": only_in_b,
            "joined_sample_ids": n_joined,
            "column_differences": col_diffs,
            "split_equivalent": split_ok,
        }

    # Check if any sample_id moved between train and validation across root_a and root_b
    tr_a_to_va_b = int(
        con.execute(
            """
            SELECT COUNT(*) FROM (
                SELECT CAST(sample_id AS BIGINT) AS sample_id FROM read_parquet($1)
                INTERSECT
                SELECT CAST(sample_id AS BIGINT) AS sample_id FROM read_parquet($2)
            )
            """,
            [split_ids_a["train"], split_ids_b["validation"]],
        ).fetchone()[0]
    )
    va_a_to_tr_b = int(
        con.execute(
            """
            SELECT COUNT(*) FROM (
                SELECT CAST(sample_id AS BIGINT) AS sample_id FROM read_parquet($1)
                INTERSECT
                SELECT CAST(sample_id AS BIGINT) AS sample_id FROM read_parquet($2)
            )
            """,
            [split_ids_a["validation"], split_ids_b["train"]],
        ).fetchone()[0]
    )
    report["cross_split_membership_check"] = {
        "train_a_in_validation_b": tr_a_to_va_b,
        "validation_a_in_train_b": va_a_to_tr_b,
        "split_assignment_changed": (tr_a_to_va_b + va_a_to_tr_b) > 0,
    }
    if tr_a_to_va_b > 0 or va_a_to_tr_b > 0:
        report["equivalent"] = False

    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Read-only compatibility comparator for two V2.2 railway context roots (train & validation only)."
    )
    parser.add_argument("--root-a", required=True, type=Path, help="First context root (containing train/ and validation/)")
    parser.add_argument("--root-b", required=True, type=Path, help="Second context root (containing train/ and validation/)")
    parser.add_argument("--float-tol", type=float, default=1e-9, help="Absolute tolerance for numeric columns")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    res = compare_context_roots(args.root_a, args.root_b, float_tol=args.float_tol)
    text = json.dumps(res, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(f"Wrote compatibility report to {args.out}")
    else:
        print(text)
    if not res["equivalent"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
