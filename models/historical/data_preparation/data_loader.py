"""Deterministic data loading and bounded streaming batch generation (3B-v1).

Exposes:
  - load_features(split, data_root=...) -> pd.DataFrame
  - load_targets(split, data_root=...) -> pd.DataFrame
  - get_dataset_info(split, data_root=...) -> dict[str, Any]
  - generate_batches(split, batch_size=100000, include_targets=False, data_root=...) -> Iterator[dict[str, pd.DataFrame | None]]

All entry points enforce allowlisted splits (`train`, `validation`) before touching
any filesystem path. Feature-only mode never opens target directories or target files.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .prepare_datasets import (
    ALLOWED_SPLITS,
    BUCKET_COLUMNS,
    DEFAULT_OUTPUT_ROOT,
    DataIntegrityError,
    FEATURE_ARROW_SCHEMA,
    FEATURE_COLUMNS,
    ID_COLUMNS,
    PREDICTOR_COLUMNS,
    TARGET_ARROW_SCHEMA,
    TARGET_COLUMNS,
    require_allowed_split,
)

FEATURE_PAYLOAD_COLUMNS: tuple[str, ...] = PREDICTOR_COLUMNS + BUCKET_COLUMNS


def _list_parquet_files(directory: Path, label: str) -> list[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Missing {label} directory: {directory}")
    files = sorted(
        (p for p in directory.iterdir() if p.is_file() and p.suffix == ".parquet"),
        key=lambda p: p.name,
    )
    if not files:
        raise FileNotFoundError(f"No Parquet files found in {label} directory: {directory}")
    return files


def _validate_arrow_schema(
    actual: pa.Schema, expected: pa.Schema, path: Path
) -> None:
    if not actual.equals(expected, check_metadata=False):
        raise DataIntegrityError(
            f"Schema mismatch in {path}: expected {expected.names} with exact types, "
            f"got {[(f.name, str(f.type)) for f in actual]}"
        )


def _read_feature_partition(path: Path) -> pd.DataFrame:
    table = pq.read_table(path)
    _validate_arrow_schema(table.schema, FEATURE_ARROW_SCHEMA, path)
    df = table.to_pandas()
    if df["sample_id"].isna().any() or not df["sample_id"].is_unique:
        raise DataIntegrityError(f"Feature partition {path.name} has null or duplicate sample_id")
    return df


def _read_target_partition(path: Path) -> pd.DataFrame:
    table = pq.read_table(path)
    _validate_arrow_schema(table.schema, TARGET_ARROW_SCHEMA, path)
    df = table.to_pandas()
    if df["sample_id"].isna().any() or not df["sample_id"].is_unique:
        raise DataIntegrityError(f"Target partition {path.name} has null or duplicate sample_id")
    return df


def _align_partition_pair(feat_path: Path, tgt_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read and align one (features, targets) partition pair 1-to-1 by sample_id.

    Preserves deterministic feature partition row order while reordering targets
    via an explicit keyed join (never assumes target row order matches features).
    """
    feat_df = _read_feature_partition(feat_path)
    tgt_df = _read_target_partition(tgt_path)

    if len(feat_df) != len(tgt_df):
        raise DataIntegrityError(
            f"Row count mismatch for partition {feat_path.name}: "
            f"features={len(feat_df)} vs targets={len(tgt_df)}"
        )

    feat_ids = feat_df["sample_id"].to_numpy(dtype=np.int64, copy=False)
    tgt_indexed = tgt_df.set_index("sample_id")
    if not tgt_indexed.index.is_unique:
        raise DataIntegrityError(f"Target partition {tgt_path.name} has duplicate sample_id")

    missing_in_tgt = set(feat_ids) - set(tgt_indexed.index.to_numpy(dtype=np.int64, copy=False))
    if missing_in_tgt:
        raise DataIntegrityError(
            f"Partition {feat_path.name}: {len(missing_in_tgt)} sample_id(s) missing from targets"
        )

    aligned_tgt = tgt_indexed.loc[feat_ids].reset_index()
    aligned_tgt = aligned_tgt[list(TARGET_COLUMNS)]

    if not np.array_equal(
        feat_df["sample_id"].to_numpy(dtype=np.int64, copy=False),
        aligned_tgt["sample_id"].to_numpy(dtype=np.int64, copy=False),
    ):
        raise DataIntegrityError(f"Partition {feat_path.name}: post-alignment sample_id mismatch")

    return feat_df, aligned_tgt


def _resolve_split_dirs(
    split: str,
    data_root: Path | str = DEFAULT_OUTPUT_ROOT,
    *,
    include_targets: bool,
) -> tuple[list[Path], list[Path] | None]:
    """Resolve sorted feature (and optionally matched target) Parquet paths."""
    require_allowed_split(split)
    split_dir = Path(data_root) / split
    feat_files = _list_parquet_files(split_dir / "features", f"{split}/features")

    if not include_targets:
        return feat_files, None

    tgt_files = _list_parquet_files(split_dir / "targets", f"{split}/targets")
    feat_names = [p.name for p in feat_files]
    tgt_names = [p.name for p in tgt_files]
    if feat_names != tgt_names:
        only_f = sorted(set(feat_names) - set(tgt_names))
        only_t = sorted(set(tgt_names) - set(feat_names))
        raise DataIntegrityError(
            f"Filename mismatch in split '{split}': only_in_features={only_f}, only_in_targets={only_t}"
        )
    return feat_files, tgt_files


def load_features(
    split: str,
    *,
    data_root: Path | str = DEFAULT_OUTPUT_ROOT,
) -> pd.DataFrame:
    """Load all prepared feature partitions for an allowlisted split into one DataFrame.

    Never opens target files.

    Returns:
        pandas.DataFrame with the exact 14 contract columns (`FEATURE_COLUMNS`) in
        deterministic sorted-filename and partition row order.
    """
    feat_files, _ = _resolve_split_dirs(split, data_root=data_root, include_targets=False)
    frames = [_read_feature_partition(p) for p in feat_files]
    combined = pd.concat(frames, ignore_index=True)
    if not combined["sample_id"].is_unique:
        raise DataIntegrityError(f"Duplicate sample_id across feature partitions in split '{split}'")
    return combined


def load_targets(
    split: str,
    *,
    data_root: Path | str = DEFAULT_OUTPUT_ROOT,
) -> pd.DataFrame:
    """Load all prepared target partitions for an allowlisted split into one DataFrame.

    Returns:
        pandas.DataFrame with the exact 3 contract columns (`TARGET_COLUMNS`) in
        deterministic sorted-filename and partition row order.
    """
    require_allowed_split(split)
    tgt_files = _list_parquet_files(Path(data_root) / split / "targets", f"{split}/targets")
    frames = [_read_target_partition(p) for p in tgt_files]
    combined = pd.concat(frames, ignore_index=True)
    if not combined["sample_id"].is_unique:
        raise DataIntegrityError(f"Duplicate sample_id across target partitions in split '{split}'")
    return combined


def get_dataset_info(
    split: str,
    *,
    data_root: Path | str = DEFAULT_OUTPUT_ROOT,
    include_targets_check: bool = True,
) -> dict[str, Any]:
    """Return metadata summary for an allowlisted prepared split.

    Uses Parquet footers and DuckDB for fast, memory-bounded distinct counts.

    Returns:
        dict with keys:
          - split (str)
          - data_root (str)
          - partition_count (int)
          - partition_names (list[str])
          - total_rows (int)
          - distinct_sample_ids (int)
          - distinct_journeys (int)
          - feature_columns (list[str])
          - target_columns (list[str])
          - targets_available (bool)
          - partition_row_counts (dict[str, int])
    """
    feat_files, _ = _resolve_split_dirs(split, data_root=data_root, include_targets=False)
    part_rows: dict[str, int] = {}
    for p in feat_files:
        pf = pq.ParquetFile(p)
        _validate_arrow_schema(pf.schema_arrow, FEATURE_ARROW_SCHEMA, p)
        part_rows[p.name] = int(pf.metadata.num_rows)

    feat_glob = [str(p.as_posix()) for p in feat_files]
    con = duckdb.connect()
    try:
        total_rows, distinct_samples, distinct_journeys = con.execute(
            "SELECT COUNT(*), COUNT(DISTINCT sample_id), COUNT(DISTINCT journey_id) "
            "FROM read_parquet(?)",
            [feat_glob],
        ).fetchone()
    finally:
        con.close()

    if int(total_rows) != int(distinct_samples):
        raise DataIntegrityError(
            f"Duplicate sample_id detected across split '{split}': "
            f"rows={total_rows}, distinct={distinct_samples}"
        )

    tgt_dir = Path(data_root) / split / "targets"
    targets_available = False
    if include_targets_check and tgt_dir.is_dir():
        tgt_names = sorted(
            p.name for p in tgt_dir.iterdir() if p.is_file() and p.suffix == ".parquet"
        )
        targets_available = tgt_names == [p.name for p in feat_files]

    return {
        "split": split,
        "data_root": str(Path(data_root).resolve()),
        "partition_count": len(feat_files),
        "partition_names": [p.name for p in feat_files],
        "total_rows": int(total_rows),
        "distinct_sample_ids": int(distinct_samples),
        "distinct_journeys": int(distinct_journeys),
        "feature_columns": list(FEATURE_COLUMNS),
        "target_columns": list(TARGET_COLUMNS),
        "targets_available": targets_available,
        "partition_row_counts": part_rows,
    }


def _emit_batch_dict(
    feat_chunk: pd.DataFrame,
    tgt_chunk: pd.DataFrame | None,
) -> dict[str, pd.DataFrame | None]:
    feat_reset = feat_chunk.reset_index(drop=True)
    identifiers = feat_reset[list(ID_COLUMNS)].copy()
    features = feat_reset[list(FEATURE_PAYLOAD_COLUMNS)].copy()
    targets = tgt_chunk.reset_index(drop=True)[list(TARGET_COLUMNS)].copy() if tgt_chunk is not None else None
    return {
        "identifiers": identifiers,
        "features": features,
        "targets": targets,
    }


def generate_batches(
    split: str,
    batch_size: int = 100_000,
    include_targets: bool = False,
    *,
    data_root: Path | str = DEFAULT_OUTPUT_ROOT,
) -> Iterator[dict[str, pd.DataFrame | None]]:
    """Stream aligned batches across sorted partitions with a bounded buffer.

    Args:
        split: Allowlisted split name (`"train"` or `"validation"`).
        batch_size: Positive integer maximum number of rows per yielded batch.
        include_targets: When False (default), target directories/files are NEVER
            opened and `"targets"` is `None`. When True, targets are matched
            partition-locally by `sample_id` (row-order independent).
        data_root: Prepared data root directory (default: `models/historical/data`).

    Yields:
        dict with keys:
          - `"identifiers"`: DataFrame with 4 ID columns (`ID_COLUMNS`), RangeIndex 0..n-1
          - `"features"`: DataFrame with 10 feature columns (`PREDICTOR_COLUMNS + BUCKET_COLUMNS`),
            aligned row-for-row with `"identifiers"`
          - `"targets"`: DataFrame with 3 target columns (`TARGET_COLUMNS`) aligned
            row-for-row with `"identifiers"` when `include_targets=True`, else `None`.
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")

    feat_files, tgt_files = _resolve_split_dirs(
        split, data_root=data_root, include_targets=include_targets
    )

    feat_buffer: list[pd.DataFrame] = []
    tgt_buffer: list[pd.DataFrame] = []
    buffered_rows = 0

    for idx, feat_path in enumerate(feat_files):
        if include_targets:
            assert tgt_files is not None
            part_feat, part_tgt = _align_partition_pair(feat_path, tgt_files[idx])
        else:
            part_feat = _read_feature_partition(feat_path)
            part_tgt = None

        n_part = len(part_feat)
        offset = 0

        while offset < n_part:
            needed = batch_size - buffered_rows
            take = min(needed, n_part - offset)
            end = offset + take

            feat_slice = part_feat.iloc[offset:end]
            feat_buffer.append(feat_slice)
            if include_targets and part_tgt is not None:
                tgt_buffer.append(part_tgt.iloc[offset:end])

            buffered_rows += take
            offset = end

            if buffered_rows == batch_size:
                batch_feat = (
                    feat_buffer[0]
                    if len(feat_buffer) == 1
                    else pd.concat(feat_buffer, ignore_index=True)
                )
                batch_tgt = None
                if include_targets:
                    batch_tgt = (
                        tgt_buffer[0]
                        if len(tgt_buffer) == 1
                        else pd.concat(tgt_buffer, ignore_index=True)
                    )
                yield _emit_batch_dict(batch_feat, batch_tgt)
                feat_buffer.clear()
                tgt_buffer.clear()
                buffered_rows = 0

    if buffered_rows > 0:
        batch_feat = (
            feat_buffer[0]
            if len(feat_buffer) == 1
            else pd.concat(feat_buffer, ignore_index=True)
        )
        batch_tgt = None
        if include_targets:
            batch_tgt = (
                tgt_buffer[0]
                if len(tgt_buffer) == 1
                else pd.concat(tgt_buffer, ignore_index=True)
            )
        yield _emit_batch_dict(batch_feat, batch_tgt)
