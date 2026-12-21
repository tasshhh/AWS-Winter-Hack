"""Immutable read-only cohort adapter for downstream Roles B, C, and D.

Provides hash-verified access to `local/index.parquet`, physical journey ID mappings,
exact projected DuckDB queries, and bounded streaming batch iterators returning
separately ordered H4 feature frames (14 columns, zero target leakage) and label frames.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .contract import (
    COHORT_NAMES,
    DEFAULT_MEMORY_LIMIT,
    DEFAULT_READY_PATH,
    DEFAULT_THREADS,
    DELAY_EDGES,
    DURATION_EDGES,
    H4_FEATURE_COLUMNS,
    INDEX_COLUMNS,
    IST_TZ_NAME,
    LABEL_COLUMNS,
    PERMITTED_SPLITS,
    PROHIBITED_FEATURE_COLUMNS,
    REPO_ROOT,
    CohortContractError,
    assert_cohort_allowed,
    assert_path_allowed,
    bucket_array_int8,
    sha256_file,
)


def _sql_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _sql_file_list(paths: Sequence[Path]) -> str:
    return "[" + ", ".join(_sql_quote(p.resolve().as_posix()) for p in paths) + "]"


def _normalize_optional_string(series: pd.Series) -> pd.Series:
    out = series.astype("string")
    return out.mask(out.str.strip() == "", pd.NA)


def _format_feature_batch(df: pd.DataFrame) -> pd.DataFrame:
    """Enforce exact 14-column H4 feature schema & dtypes without altering missing-value policy."""
    prohibited_present = sorted(set(df.columns) & PROHIBITED_FEATURE_COLUMNS)
    if prohibited_present:
        raise CohortContractError(
            f"Prohibited target/audit column(s) leaked into feature batch: {prohibited_present}"
        )

    current_delay = df["current_delay_min"].to_numpy(dtype=np.float64, copy=False)
    sched_dur = df["scheduled_segment_duration_min"].to_numpy(dtype=np.float64, copy=False)
    if not np.all(np.isfinite(current_delay)):
        raise CohortContractError("Feature batch contains non-finite current_delay_min")
    if not np.all(np.isfinite(sched_dur)) or np.any(sched_dur < 0.0):
        raise CohortContractError("Feature batch contains non-finite or negative scheduled_segment_duration_min")

    delay_bucket = bucket_array_int8(current_delay, DELAY_EDGES)
    duration_bucket = bucket_array_int8(sched_dur, DURATION_EDGES)

    out = pd.DataFrame(
        {
            "sample_id": df["sample_id"].to_numpy(dtype=np.int64, copy=False),
            "journey_id": df["journey_id"].to_numpy(dtype=np.int64, copy=False),
            "trigger_id": df["trigger_id"].to_numpy(dtype=np.int64, copy=False),
            "destination_event_id": df["destination_event_id"].to_numpy(dtype=np.int64, copy=False),
            "train_no": _normalize_optional_string(df["train_no"]),
            "train_type_normalized": _normalize_optional_string(df["train_type_normalized"]),
            "current_station_code": _normalize_optional_string(df["current_station_code"]),
            "destination_station_code": _normalize_optional_string(df["destination_station_code"]),
            "current_delay_min": current_delay,
            "scheduled_segment_duration_min": sched_dur,
            "current_zone": _normalize_optional_string(df["current_zone"]),
            "destination_zone": _normalize_optional_string(df["destination_zone"]),
            "delay_bucket": delay_bucket,
            "duration_bucket": duration_bucket,
        },
        columns=list(H4_FEATURE_COLUMNS),
    )
    return out


def _format_label_batch(df: pd.DataFrame) -> pd.DataFrame:
    """Enforce exact separate label schema & dtypes."""
    arr_delay = df["target_arrival_delay_min"].to_numpy(dtype=np.float64, copy=False)
    chg_delay = df["target_delay_change_min"].to_numpy(dtype=np.float64, copy=False)
    if not np.all(np.isfinite(arr_delay)) or not np.all(np.isfinite(chg_delay)):
        raise CohortContractError("Label batch contains non-finite target values")

    dest_ts = pd.to_datetime(df["destination_reported_at_ist"], utc=True).dt.tz_convert(IST_TZ_NAME)
    return pd.DataFrame(
        {
            "sample_id": df["sample_id"].to_numpy(dtype=np.int64, copy=False),
            "target_arrival_delay_min": arr_delay,
            "target_delay_change_min": chg_delay,
            "destination_reported_at_ist": dest_ts,
        },
        columns=list(LABEL_COLUMNS),
    )


class CohortAdapter:
    """Read-only hash-verified consumer interface over Stage A's published cohorts."""

    def __init__(
        self,
        ready_path: Path | str = DEFAULT_READY_PATH,
        *,
        repo_root: Path | str = REPO_ROOT,
        verify_source_hashes: bool = False,
        memory_limit: str = DEFAULT_MEMORY_LIMIT,
        threads: int = DEFAULT_THREADS,
    ) -> None:
        self._ready_path = assert_path_allowed(Path(ready_path))
        self._repo_root = Path(repo_root).resolve()
        self._memory_limit = memory_limit
        self._threads = int(threads)

        if not self._ready_path.is_file():
            raise FileNotFoundError(
                f"Agent A readiness marker not found: {self._ready_path}. "
                "Wait for Role A to publish COHORTS.ready.json before consuming."
            )

        self._ready: dict[str, Any] = json.loads(self._ready_path.read_text(encoding="utf-8"))
        if self._ready.get("status") != "PASS":
            raise CohortContractError(
                f"Upstream COHORTS.ready.json status is {self._ready.get('status')!r}, expected 'PASS'."
            )

        self._index_path = self._resolve_repo_path(self._ready["index_path"])
        self._source_manifest_path = self._resolve_repo_path(self._ready["source_manifest_path"])

        self._verify_published_hashes()
        self._source_manifest: dict[str, Any] = json.loads(
            self._source_manifest_path.read_text(encoding="utf-8")
        )
        self._context_files: dict[str, list[Path]] = {}
        self._target_files: dict[str, list[Path]] = {}

        for sp in PERMITTED_SPLITS:
            entries = self._source_manifest["splits"][sp]
            c_list: list[Path] = []
            t_list: list[Path] = []
            for entry in entries:
                cp = self._resolve_repo_path(entry["context_path"])
                tp = self._resolve_repo_path(entry["targets_path"])
                if verify_source_hashes:
                    if sha256_file(cp) != entry["context_sha256"]:
                        raise CohortContractError(f"Source context hash mismatch: {cp}")
                    if sha256_file(tp) != entry["targets_sha256"]:
                        raise CohortContractError(f"Source targets hash mismatch: {tp}")
                c_list.append(cp)
                t_list.append(tp)
            self._context_files[sp] = c_list
            self._target_files[sp] = t_list

    def _resolve_repo_path(self, rel_path: str) -> Path:
        p = Path(rel_path)
        full = p if p.is_absolute() else (self._repo_root / p)
        return assert_path_allowed(full)

    def _verify_published_hashes(self) -> None:
        if not self._index_path.is_file():
            raise FileNotFoundError(f"Published index.parquet missing: {self._index_path}")
        if sha256_file(self._index_path) != self._ready["index_sha256"]:
            raise CohortContractError(
                f"index.parquet SHA-256 mismatch against {self._ready_path}"
            )
        if not self._source_manifest_path.is_file():
            raise FileNotFoundError(
                f"Published source_manifest.json missing: {self._source_manifest_path}"
            )
        if sha256_file(self._source_manifest_path) != self._ready["source_manifest_sha256"]:
            raise CohortContractError(
                f"source_manifest.json SHA-256 mismatch against {self._ready_path}"
            )

    @property
    def ready_path(self) -> Path:
        return self._ready_path

    @property
    def index_path(self) -> Path:
        return self._index_path

    @property
    def source_manifest_path(self) -> Path:
        return self._source_manifest_path

    def verify_ready(self) -> dict[str, Any]:
        """Re-verify output hashes and return a shallow copy of COHORTS.ready.json."""
        self._verify_published_hashes()
        return dict(self._ready)

    def get_cohort_metadata(self, cohort: str) -> dict[str, Any]:
        cname = assert_cohort_allowed(cohort)
        return dict(self._ready["cohorts"][cname])

    def _all_context_paths(self) -> list[Path]:
        return [p for sp in PERMITTED_SPLITS for p in self._context_files[sp]]

    def _all_target_paths(self) -> list[Path]:
        return [p for sp in PERMITTED_SPLITS for p in self._target_files[sp]]

    def _connect(self) -> duckdb.DuckDBPyConnection:
        con = duckdb.connect()
        con.execute(f"SET memory_limit={_sql_quote(self._memory_limit)};")
        con.execute(f"SET threads={self._threads};")
        con.execute(f"SET TimeZone={_sql_quote(IST_TZ_NAME)};")
        return con

    def get_index(
        self,
        cohort: str | None = None,
        *,
        columns: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        """Return rows from index.parquet (optionally filtered to one cohort), ordered by sample_id."""
        sel_cols = list(INDEX_COLUMNS) if columns is None else list(columns)
        unknown = [c for c in sel_cols if c not in INDEX_COLUMNS]
        if unknown:
            raise CohortContractError(f"Unknown index column(s): {unknown}")
        where_clause = ""
        if cohort is not None:
            cname = assert_cohort_allowed(cohort)
            where_clause = f"WHERE {cname} = TRUE"
        cols_sql = ", ".join(f'"{c}"' for c in sel_cols)
        con = self._connect()
        try:
            return con.execute(
                f"""
                SELECT {cols_sql}
                FROM read_parquet({_sql_quote(self._index_path.resolve().as_posix())})
                {where_clause}
                ORDER BY sample_id ASC
                """
            ).df()
        finally:
            con.close()

    def get_physical_journey_mapping(self, cohort: str | None = None) -> pd.DataFrame:
        """Return distinct 1:1 physical journey mapping (journey_key <-> journey_id) ordered by journey_key."""
        where_clause = ""
        if cohort is not None:
            cname = assert_cohort_allowed(cohort)
            where_clause = f"WHERE {cname} = TRUE"
        con = self._connect()
        try:
            return con.execute(
                f"""
                SELECT DISTINCT
                    journey_key,
                    journey_id,
                    train_no,
                    journey_date,
                    original_split,
                    journey_min_pred_ist,
                    journey_max_dest_rep_ist
                FROM read_parquet({_sql_quote(self._index_path.resolve().as_posix())})
                {where_clause}
                ORDER BY journey_key ASC
                """
            ).df()
        finally:
            con.close()

    def build_projected_feature_sql(self, cohort: str) -> str:
        """Exact projected DuckDB SQL for H4 features only (never opens target parquet files)."""
        cname = assert_cohort_allowed(cohort)
        idx_sql = _sql_quote(self._index_path.resolve().as_posix())
        ctx_sql = _sql_file_list(self._all_context_paths())
        return f"""
        SELECT
            CAST(idx.sample_id AS BIGINT) AS sample_id,
            CAST(idx.journey_key AS BIGINT) AS journey_id,
            CAST(idx.trigger_key AS BIGINT) AS trigger_id,
            CAST(idx.destination_event_key AS BIGINT) AS destination_event_id,
            CAST(c.train_no AS VARCHAR) AS train_no,
            CAST(c.train_type_normalized AS VARCHAR) AS train_type_normalized,
            CAST(c.current_station_code AS VARCHAR) AS current_station_code,
            CAST(c.destination_station_code AS VARCHAR) AS destination_station_code,
            CAST(c.current_delay_min AS DOUBLE) AS current_delay_min,
            CAST(c.scheduled_segment_duration_min AS DOUBLE) AS scheduled_segment_duration_min,
            CAST(c.current_zone AS VARCHAR) AS current_zone,
            CAST(c.destination_zone AS VARCHAR) AS destination_zone
        FROM read_parquet({idx_sql}) AS idx
        INNER JOIN read_parquet({ctx_sql}) AS c
            ON idx.sample_id = c.sample_id
        WHERE idx.{cname} = TRUE
        ORDER BY idx.sample_id ASC
        """.strip()

    def build_projected_label_sql(self, cohort: str) -> str:
        """Exact projected DuckDB SQL for separately ordered target labels."""
        cname = assert_cohort_allowed(cohort)
        idx_sql = _sql_quote(self._index_path.resolve().as_posix())
        tgt_sql = _sql_file_list(self._all_target_paths())
        return f"""
        SELECT
            CAST(idx.sample_id AS BIGINT) AS sample_id,
            CAST(t.target_arrival_delay_min AS DOUBLE) AS target_arrival_delay_min,
            CAST(t.target_delay_change_min AS DOUBLE) AS target_delay_change_min,
            t.destination_reported_at_ist
        FROM read_parquet({idx_sql}) AS idx
        INNER JOIN read_parquet({tgt_sql}) AS t
            ON idx.sample_id = t.sample_id
        WHERE idx.{cname} = TRUE
        ORDER BY idx.sample_id ASC
        """.strip()

    def iter_features_batches(
        self,
        cohort: str,
        *,
        batch_size: int = 100_000,
    ) -> Iterator[pd.DataFrame]:
        """Stream ordered H4 feature batches (14 columns) for `cohort`. Never opens target files."""
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
        cname = assert_cohort_allowed(cohort)
        expected_rows = int(self._ready["cohorts"][cname]["rows"])
        sql = self.build_projected_feature_sql(cname)

        con = self._connect()
        emitted = 0
        try:
            reader = con.sql(sql).to_arrow_reader(batch_size=batch_size)
            for rb in reader:
                if rb.num_rows == 0:
                    continue
                batch_df = _format_feature_batch(rb.to_pandas())
                emitted += len(batch_df)
                yield batch_df
        finally:
            con.close()

        if emitted != expected_rows:
            raise CohortContractError(
                f"Feature stream row mismatch for {cname}: emitted {emitted}, expected {expected_rows}"
            )

    def iter_labels_batches(
        self,
        cohort: str,
        *,
        batch_size: int = 100_000,
    ) -> Iterator[pd.DataFrame]:
        """Stream ordered target label batches for `cohort` (separate from features)."""
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
        cname = assert_cohort_allowed(cohort)
        expected_rows = int(self._ready["cohorts"][cname]["rows"])
        sql = self.build_projected_label_sql(cname)

        con = self._connect()
        emitted = 0
        try:
            reader = con.sql(sql).to_arrow_reader(batch_size=batch_size)
            for rb in reader:
                if rb.num_rows == 0:
                    continue
                batch_df = _format_label_batch(rb.to_pandas())
                emitted += len(batch_df)
                yield batch_df
        finally:
            con.close()

        if emitted != expected_rows:
            raise CohortContractError(
                f"Label stream row mismatch for {cname}: emitted {emitted}, expected {expected_rows}"
            )

    def iter_aligned_batches(
        self,
        cohort: str,
        *,
        batch_size: int = 100_000,
        include_targets: bool = False,
    ) -> Iterator[dict[str, pd.DataFrame | None]]:
        """Stream aligned, separately structured feature & (optional) label batches ordered by sample_id.

        When `include_targets=False`, target Parquet files are NEVER opened and `batch['labels']` is None.
        """
        if not include_targets:
            for feat_df in self.iter_features_batches(cohort, batch_size=batch_size):
                yield {"features": feat_df, "labels": None}
            return

        # Open two independent ordered streams (both ORDER BY idx.sample_id ASC) and verify 1:1 batch alignment.
        feat_iter = self.iter_features_batches(cohort, batch_size=batch_size)
        lbl_iter = self.iter_labels_batches(cohort, batch_size=batch_size)

        feat_buf: list[pd.DataFrame] = []
        lbl_buf: list[pd.DataFrame] = []
        feat_len = 0
        lbl_len = 0
        feat_done = False
        lbl_done = False

        while True:
            while feat_len < batch_size and not feat_done:
                try:
                    chunk = next(feat_iter)
                    feat_buf.append(chunk)
                    feat_len += len(chunk)
                except StopIteration:
                    feat_done = True
            while lbl_len < batch_size and not lbl_done:
                try:
                    chunk = next(lbl_iter)
                    lbl_buf.append(chunk)
                    lbl_len += len(chunk)
                except StopIteration:
                    lbl_done = True

            if feat_len == 0 and lbl_len == 0:
                break
            take = min(batch_size, feat_len, lbl_len)
            if take == 0:
                raise CohortContractError(
                    f"Aligned stream exhausted unevenly for {cohort}: feat_len={feat_len}, lbl_len={lbl_len}"
                )

            f_all = feat_buf[0] if len(feat_buf) == 1 else pd.concat(feat_buf, ignore_index=True)
            l_all = lbl_buf[0] if len(lbl_buf) == 1 else pd.concat(lbl_buf, ignore_index=True)

            f_out = f_all.iloc[:take].reset_index(drop=True)
            l_out = l_all.iloc[:take].reset_index(drop=True)

            if not np.array_equal(
                f_out["sample_id"].to_numpy(dtype=np.int64, copy=False),
                l_out["sample_id"].to_numpy(dtype=np.int64, copy=False),
            ):
                raise CohortContractError(f"Aligned batch sample_id order mismatch in {cohort}")

            f_rem = f_all.iloc[take:]
            l_rem = l_all.iloc[take:]
            feat_buf = [f_rem] if len(f_rem) > 0 else []
            lbl_buf = [l_rem] if len(l_rem) > 0 else []
            feat_len = len(f_rem)
            lbl_len = len(l_rem)

            yield {"features": f_out, "labels": l_out}

    def load_cohort_features(self, cohort: str) -> pd.DataFrame:
        """Materialize all 14 H4 feature columns for `cohort` ordered by sample_id (never opens targets)."""
        parts = list(self.iter_features_batches(cohort, batch_size=250_000))
        if not parts:
            return pd.DataFrame(columns=list(H4_FEATURE_COLUMNS))
        return pd.concat(parts, ignore_index=True)

    def load_cohort_labels(self, cohort: str) -> pd.DataFrame:
        """Materialize separate label columns for `cohort` ordered by sample_id."""
        parts = list(self.iter_labels_batches(cohort, batch_size=250_000))
        if not parts:
            return pd.DataFrame(columns=list(LABEL_COLUMNS))
        return pd.concat(parts, ignore_index=True)


def load_cohort_adapter(
    ready_path: Path | str = DEFAULT_READY_PATH,
    *,
    repo_root: Path | str = REPO_ROOT,
    verify_source_hashes: bool = False,
) -> CohortAdapter:
    """Convenience factory for downstream Roles B, C, and D."""
    return CohortAdapter(
        ready_path=ready_path,
        repo_root=repo_root,
        verify_source_hashes=verify_source_hashes,
    )
