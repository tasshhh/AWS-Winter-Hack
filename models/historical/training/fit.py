"""Fit frozen Stage 3B historical lookup tables (L1-L5) using DuckDB.

CLI entrypoint:
    python -m models.historical.training.fit --data-root models/historical/data --output-dir models/historical/artifacts/v1
"""

from __future__ import annotations

import argparse
import logging
import os
import platform
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa

from .contract import (
    CATEGORICAL_KEY_FIELDS,
    CONTRACT_VERSION,
    DELAY_EDGES,
    DURATION_EDGES,
    KEYS,
    LEVELS,
    RELEASE_NAME,
    RESIDUAL_ABS_TOL_MIN,
    TRAINING_SPLIT,
    canonical_json_bytes,
    sha256_bytes,
    sha256_file,
)
from .validation import (
    InputValidationSummary,
    TrainingValidationError,
    assert_not_production_artifact_path,
    validate_lookup_table_file,
    validate_published_model_dir,
    validate_training_partitions,
)

LOGGER = logging.getLogger(__name__)

DEFAULT_MEMORY_LIMIT = "4GB"
DEFAULT_THREADS = max(1, min(4, os.cpu_count() or 1))
ARTIFACT_FILENAMES: tuple[str, ...] = tuple(f"{level}.parquet" for level in LEVELS) + ("manifest.json",)


@dataclass(frozen=True)
class FitResult:
    """Summary returned by fit() after verifying and publishing the model directory."""

    output_dir: Path
    manifest_path: Path
    model_identity: str
    training_rows: int
    distinct_journeys: int
    partition_count: int
    group_counts: dict[str, int]
    null_key_exclusions: dict[str, dict[str, Any]]
    total_artifact_bytes: int
    reused_existing: bool
    runtime_seconds: float
    manifest: dict[str, Any]


def _sql_quote(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"


def _sql_file_list(paths: list[Path]) -> str:
    return "[" + ", ".join(_sql_quote(p.resolve().as_posix()) for p in paths) + "]"


def _key_present_predicate(keys: tuple[str, ...]) -> str:
    clauses: list[str] = []
    for col in keys:
        if col in CATEGORICAL_KEY_FIELDS:
            clauses.append(f'("{col}" IS NOT NULL AND length(trim("{col}")) > 0)')
        else:
            clauses.append(f'("{col}" IS NOT NULL)')
    return " AND ".join(clauses)


def _select_cast_expression(col: str) -> str:
    if col in CATEGORICAL_KEY_FIELDS:
        return f'CAST("{col}" AS VARCHAR) AS "{col}"'
    if col in ("delay_bucket", "duration_bucket"):
        return f'CAST("{col}" AS TINYINT) AS "{col}"'
    raise ValueError(f"Unexpected key column {col!r}")


def _dependency_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "duckdb": duckdb.__version__,
        "pyarrow": pa.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
    }


def _collect_null_key_exclusions(
    con: duckdb.DuckDBPyConnection,
    total_rows: int,
) -> dict[str, dict[str, Any]]:
    exclusions: dict[str, dict[str, Any]] = {}
    for level in LEVELS:
        keys = KEYS[level]
        predicate = _key_present_predicate(keys)
        usable_rows = int(
            con.execute(f"SELECT COUNT(*) FROM aligned_train WHERE {predicate}").fetchone()[0]
        )
        excluded_rows = total_rows - usable_rows
        by_field: dict[str, int] = {}
        for col in keys:
            if col in CATEGORICAL_KEY_FIELDS:
                missing = int(
                    con.execute(
                        f'SELECT COUNT(*) FROM aligned_train '
                        f'WHERE "{col}" IS NULL OR length(trim("{col}")) = 0'
                    ).fetchone()[0]
                )
            else:
                missing = int(
                    con.execute(f'SELECT COUNT(*) FROM aligned_train WHERE "{col}" IS NULL').fetchone()[0]
                )
            by_field[col] = missing
        exclusions[level] = {
            "usable_rows": usable_rows,
            "excluded_rows": excluded_rows,
            "missing_by_field": by_field,
        }
        if excluded_rows > 0:
            LOGGER.info(
                "Level %s: excluded %d / %d rows due to missing categorical keys (%s); retained %d rows.",
                level,
                excluded_rows,
                total_rows,
                by_field,
                usable_rows,
            )
    return exclusions


def _build_aligned_training_view(
    con: duckdb.DuckDBPyConnection,
    summary: InputValidationSummary,
) -> None:
    """Create a disk-backed aligned training table containing only approved keys, IDs, and r."""
    feature_paths = [p.features_path for p in summary.pairs]
    target_paths = [p.targets_path for p in summary.pairs]

    features_sql = _sql_file_list(feature_paths)
    targets_sql = _sql_file_list(target_paths)

    con.execute(
        f"""
        CREATE TABLE aligned_train AS
        SELECT
            CAST(f.sample_id AS BIGINT) AS sample_id,
            CAST(f.journey_id AS BIGINT) AS journey_id,
            CAST(f.train_no AS VARCHAR) AS train_no,
            CAST(f.train_type_normalized AS VARCHAR) AS train_type_normalized,
            CAST(f.current_station_code AS VARCHAR) AS current_station_code,
            CAST(f.destination_station_code AS VARCHAR) AS destination_station_code,
            CAST(f.delay_bucket AS TINYINT) AS delay_bucket,
            CAST(f.duration_bucket AS TINYINT) AS duration_bucket,
            CAST(t.target_delay_change_min AS DOUBLE) AS r
        FROM read_parquet({features_sql}) AS f
        INNER JOIN read_parquet({targets_sql}) AS t
            ON f.sample_id = t.sample_id
        """
    )

    joined_rows = int(con.execute("SELECT COUNT(*) FROM aligned_train").fetchone()[0])
    if joined_rows != summary.total_rows:
        raise TrainingValidationError(
            f"Aligned training join produced {joined_rows} rows, expected {summary.total_rows}."
        )


def _aggregate_level_to_parquet(
    con: duckdb.DuckDBPyConnection,
    level: str,
    dest_path: Path,
) -> None:
    keys = KEYS[level]
    predicate = _key_present_predicate(keys)
    select_keys = ", ".join(_select_cast_expression(col) for col in keys)
    group_cols = ", ".join(f'"{col}"' for col in keys)
    order_cols = ", ".join(f'"{col}" ASC' for col in keys)

    # DuckDB exact continuous quantile: index = (N - 1) * p with linear interpolation.
    query = f"""
        COPY (
            SELECT
                {select_keys},
                CAST(COUNT(*) AS BIGINT) AS sample_count,
                CAST(COUNT(DISTINCT journey_id) AS BIGINT) AS journey_count,
                CAST(quantile_cont(r, 0.50) AS DOUBLE) AS median_change,
                CAST(avg(r) AS DOUBLE) AS mean_change,
                CAST(quantile_cont(r, 0.25) AS DOUBLE) AS q25,
                CAST(quantile_cont(r, 0.75) AS DOUBLE) AS q75
            FROM aligned_train
            WHERE {predicate}
            GROUP BY {group_cols}
            ORDER BY {order_cols}
        ) TO {_sql_quote(dest_path.resolve().as_posix())}
        (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 100000)
    """
    con.execute(query)


def _build_manifest_payload(
    summary: InputValidationSummary,
    files_meta: dict[str, dict[str, Any]],
    null_key_exclusions: dict[str, dict[str, Any]],
    group_size_summary: dict[str, dict[str, Any]],
    memory_limit: str,
    threads: int,
) -> dict[str, Any]:
    return {
        "contract_version": CONTRACT_VERSION,
        "release": RELEASE_NAME,
        "split": TRAINING_SPLIT,
        "training_rows": summary.total_rows,
        "distinct_journeys": summary.distinct_journeys,
        "keys": {level: list(KEYS[level]) for level in LEVELS},
        "delay_edges": list(DELAY_EDGES),
        "duration_edges": list(DURATION_EDGES),
        "files": files_meta,
        "estimator": {
            "point_estimator": "group_median_of_target_delay_change_min",
            "target_definition": "r = target_arrival_delay_min - current_delay_min",
            "residual_abs_tolerance_min": RESIDUAL_ABS_TOL_MIN,
            "quantile_method": "duckdb_quantile_cont_linear_interpolation",
            "quantile_index_formula": "(N - 1) * p",
            "quartiles": {"q25": 0.25, "median_change": 0.50, "q75": 0.75},
            "support_unit": "distinct_journey_id",
            "min_support_applied_at_training": 1,
            "smoothing_applied_at_training": False,
            "outlier_removal_applied_at_training": False,
            "parquet_compression": "ZSTD",
            "row_ordering": "ascending_by_level_keys",
        },
        "runtime_config": {
            "memory_limit": memory_limit,
            "threads": threads,
        },
        "dependencies": _dependency_versions(),
        "source_partitions": [
            {
                "filename": pair.filename,
                "rows": pair.rows,
                "features_path": f"{TRAINING_SPLIT}/features/{pair.filename}",
                "targets_path": f"{TRAINING_SPLIT}/targets/{pair.filename}",
                "features_sha256": pair.features_sha256,
                "targets_sha256": pair.targets_sha256,
            }
            for pair in summary.pairs
        ],
        "training_manifest_verified": summary.manifest_verified,
        "null_key_exclusions": null_key_exclusions,
        "group_size_summary": group_size_summary,
    }


def _check_existing_output_matches(
    output_dir: Path,
    staged_dir: Path,
    staged_manifest_bytes: bytes,
) -> bool:
    """Return True if output_dir already holds an identical verified model; raise on conflict."""
    if not output_dir.exists():
        return False

    existing_entries = sorted(p.name for p in output_dir.iterdir())
    if not existing_entries:
        return False

    expected_entries = sorted(ARTIFACT_FILENAMES)
    if existing_entries != expected_entries:
        raise FileExistsError(
            f"Refusing to overwrite conflicting non-empty output_dir {output_dir}: "
            f"found entries {existing_entries}, expected {expected_entries}."
        )

    existing_manifest_path = output_dir / "manifest.json"
    existing_manifest_bytes = existing_manifest_path.read_bytes()
    if existing_manifest_bytes != staged_manifest_bytes:
        raise FileExistsError(
            f"Refusing to overwrite conflicting model artifact at {output_dir}: "
            f"existing manifest SHA-256={sha256_bytes(existing_manifest_bytes)} != "
            f"new manifest SHA-256={sha256_bytes(staged_manifest_bytes)}."
        )

    for level in LEVELS:
        existing_file = output_dir / f"{level}.parquet"
        staged_file = staged_dir / f"{level}.parquet"
        if sha256_file(existing_file) != sha256_file(staged_file):
            raise FileExistsError(
                f"Refusing to overwrite conflicting table {existing_file}: file digest mismatch."
            )

    # Re-validate the existing directory end-to-end before reusing it.
    validate_published_model_dir(output_dir)
    return True


def _publish_staged_directory(staged_dir: Path, output_dir: Path) -> None:
    """Atomically publish the staged directory into output_dir without destructive overwrites."""
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    if output_dir.exists():
        # Guaranteed empty here because _check_existing_output_matches ran first.
        output_dir.rmdir()
    os.replace(staged_dir, output_dir)


def fit(
    data_root: str | Path,
    output_dir: str | Path,
    *,
    scratch_dir: str | Path | None = None,
    memory_limit: str = DEFAULT_MEMORY_LIMIT,
    threads: int = DEFAULT_THREADS,
    fixture_mode: bool = False,
) -> FitResult:
    """Fit frozen L1-L5 historical lookup tables from data_root/train/ and publish output_dir.

    Production safeguards are active by default (fixture_mode=False): requires the
    canonical reports/dataset_manifest.json, full bidirectional inventory & SHA-256 parity,
    and frozen V2.2 release totals before aggregation, reuse, or publication.

    Use fit_fixture() (or pass fixture_mode=True explicitly) only for isolated synthetic
    fixtures; fixture runs are prohibited from writing to production artifact paths.
    """
    if threads < 1:
        raise ValueError(f"threads must be >= 1, got {threads}")

    started = time.perf_counter()
    data_root_path = Path(data_root)
    output_dir_path = Path(output_dir)

    if fixture_mode:
        assert_not_production_artifact_path(output_dir_path)

    summary = validate_training_partitions(data_root_path, fixture_mode=fixture_mode)

    output_dir_path.parent.mkdir(parents=True, exist_ok=True)
    staged_dir = Path(
        tempfile.mkdtemp(prefix=f".staging_{output_dir_path.name}_", dir=output_dir_path.parent)
    )

    if scratch_dir is not None:
        Path(scratch_dir).mkdir(parents=True, exist_ok=True)
        duckdb_temp_cm = tempfile.TemporaryDirectory(prefix="stage3b_duckdb_", dir=Path(scratch_dir))
    else:
        duckdb_temp_cm = tempfile.TemporaryDirectory(prefix="stage3b_duckdb_")

    reused_existing = False
    try:
        with duckdb_temp_cm as tmp_root:
            tmp_root_path = Path(tmp_root)
            db_path = tmp_root_path / "train_fit.duckdb"
            spill_dir = tmp_root_path / "spill"
            spill_dir.mkdir(parents=True, exist_ok=True)

            con = duckdb.connect(database=str(db_path))
            try:
                con.execute(f"PRAGMA memory_limit={_sql_quote(memory_limit)}")
                con.execute(f"PRAGMA threads={int(threads)}")
                con.execute(f"PRAGMA temp_directory={_sql_quote(spill_dir.resolve().as_posix())}")
                con.execute("PRAGMA preserve_insertion_order=false")

                _build_aligned_training_view(con, summary)
                null_key_exclusions = _collect_null_key_exclusions(con, summary.total_rows)

                files_meta: dict[str, dict[str, Any]] = {}
                group_size_summary: dict[str, dict[str, Any]] = {}
                group_counts: dict[str, int] = {}

                for level in LEVELS:
                    table_path = staged_dir / f"{level}.parquet"
                    _aggregate_level_to_parquet(con, level, table_path)

                    usable_rows = null_key_exclusions[level]["usable_rows"]
                    checked = validate_lookup_table_file(
                        table_path,
                        level,
                        expected_usable_rows=usable_rows,
                    )
                    files_meta[level] = {
                        "path": f"{level}.parquet",
                        "rows": checked["rows"],
                        "sha256": checked["sha256"],
                    }
                    group_counts[level] = checked["rows"]
                    group_size_summary[level] = {
                        "groups": checked["rows"],
                        "sum_sample_count": checked["sum_sample_count"],
                        "min_journey_count": checked["min_journey_count"],
                        "median_journey_count": checked["median_journey_count"],
                        "max_journey_count": checked["max_journey_count"],
                        "max_sample_count": checked["max_sample_count"],
                        "singleton_journey_groups": checked["singleton_journey_groups"],
                        "journey_count_ge_3_groups": checked["journey_count_ge_3_groups"],
                        "journey_count_ge_10_groups": checked["journey_count_ge_10_groups"],
                        "size_bytes": checked["size_bytes"],
                    }
            finally:
                con.close()

        manifest = _build_manifest_payload(
            summary=summary,
            files_meta=files_meta,
            null_key_exclusions=null_key_exclusions,
            group_size_summary=group_size_summary,
            memory_limit=memory_limit,
            threads=threads,
        )
        manifest_bytes = canonical_json_bytes(manifest)
        staged_manifest_path = staged_dir / "manifest.json"
        staged_manifest_path.write_bytes(manifest_bytes)

        # Validate the entire staged artifact directory before publishing.
        validate_published_model_dir(staged_dir)

        if _check_existing_output_matches(output_dir_path, staged_dir, manifest_bytes):
            reused_existing = True
            shutil.rmtree(staged_dir, ignore_errors=True)
            LOGGER.info("Reused identical verified artifact at %s", output_dir_path)
        else:
            _publish_staged_directory(staged_dir, output_dir_path)
            validate_published_model_dir(output_dir_path)
            LOGGER.info("Published verified model directory at %s", output_dir_path)
    except BaseException:
        if staged_dir.exists():
            shutil.rmtree(staged_dir, ignore_errors=True)
        raise

    manifest_path = output_dir_path / "manifest.json"
    model_identity = sha256_file(manifest_path)
    total_artifact_bytes = sum((output_dir_path / name).stat().st_size for name in ARTIFACT_FILENAMES)
    elapsed = time.perf_counter() - started

    return FitResult(
        output_dir=output_dir_path,
        manifest_path=manifest_path,
        model_identity=model_identity,
        training_rows=summary.total_rows,
        distinct_journeys=summary.distinct_journeys,
        partition_count=len(summary.pairs),
        group_counts=group_counts,
        null_key_exclusions=null_key_exclusions,
        total_artifact_bytes=total_artifact_bytes,
        reused_existing=reused_existing,
        runtime_seconds=elapsed,
        manifest=manifest,
    )


def fit_fixture(
    data_root: str | Path,
    output_dir: str | Path,
    *,
    scratch_dir: str | Path | None = None,
    memory_limit: str = DEFAULT_MEMORY_LIMIT,
    threads: int = DEFAULT_THREADS,
) -> FitResult:
    """Explicit isolated synthetic fixture training entrypoint.

    Never auto-inferred from small datasets or missing manifests, and refuses to publish
    into models/historical/artifacts/.
    """
    return fit(
        data_root=data_root,
        output_dir=output_dir,
        scratch_dir=scratch_dir,
        memory_limit=memory_limit,
        threads=threads,
        fixture_mode=True,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m models.historical.training.fit",
        description="Fit Stage 3B historical lookup tables (L1-L5) from prepared training Parquet files.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="Root directory containing prepared train/features/*.parquet and train/targets/*.parquet.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Target directory to publish L1.parquet..L5.parquet and manifest.json.",
    )
    parser.add_argument(
        "--scratch-dir",
        type=Path,
        default=None,
        help="Optional scratch directory for DuckDB disk-backed database and spill files.",
    )
    parser.add_argument(
        "--memory-limit",
        type=str,
        default=DEFAULT_MEMORY_LIMIT,
        help=f"DuckDB memory_limit setting (default: {DEFAULT_MEMORY_LIMIT}).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=DEFAULT_THREADS,
        help=f"DuckDB worker thread count (default: {DEFAULT_THREADS}).",
    )
    parser.add_argument(
        "--fixture-mode",
        action="store_true",
        default=False,
        help=(
            "Explicit isolated synthetic fixture mode (skips canonical manifest requirement and "
            "V2.2 release totals; refuses to write inside models/historical/artifacts/)."
        ),
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity (default: INFO).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    result = fit(
        data_root=args.data_root,
        output_dir=args.output_dir,
        scratch_dir=args.scratch_dir,
        memory_limit=args.memory_limit,
        threads=args.threads,
        fixture_mode=args.fixture_mode,
    )

    action = "Reused existing verified artifact" if result.reused_existing else "Published new artifact"
    print(f"{action}: {result.output_dir}")
    print(f"Model identity (manifest SHA-256): {result.model_identity}")
    print(
        f"Training rows: {result.training_rows:,} "
        f"(distinct journeys: {result.distinct_journeys:,}, partitions: {result.partition_count})"
    )
    print(
        "Group counts: "
        + ", ".join(f"{level}={result.group_counts[level]:,}" for level in LEVELS)
    )
    print(f"Artifact size: {result.total_artifact_bytes:,} bytes")
    print(f"Runtime: {result.runtime_seconds:.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
