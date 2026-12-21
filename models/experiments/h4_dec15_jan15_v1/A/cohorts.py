"""Core cohort construction, leakage audit, reconciliation, and atomic publishing for Stage A."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import duckdb
import numpy as np
import pandas as pd
import psutil
import pyarrow as pa
import pyarrow.parquet as pq

from .contract import (
    COHORT_NAMES,
    COHORT_WINDOWS,
    COHORT_WINDOWS_IST,
    CONTRACT_VERSION,
    DEFAULT_LOCAL_DIR,
    DEFAULT_MEMORY_LIMIT,
    DEFAULT_THREADS,
    DEFAULT_V22_RELEASE_ROOT,
    DELAY_EDGES,
    DURATION_EDGES,
    EXPECTED_REPLAY_SCORE_COUNTS,
    EXPECTED_SPLIT_POPULATION,
    EXPERIMENT_ID,
    H4_FEATURE_ARROW_SCHEMA,
    H4_PREDICTOR_COLUMNS,
    INDEX_ARROW_SCHEMA,
    INDEX_COLUMNS,
    IST_TZ_NAME,
    LABEL_ARROW_SCHEMA,
    ORIGINAL_COMPARISON_PARQUET_SHA256,
    ORIGINAL_H4_MANIFEST_SHA256,
    ORIGINAL_IMMUTABLE_ARTIFACTS,
    PERMITTED_SPLITS,
    PROHIBITED_FEATURE_COLUMNS,
    RELEASE_NAME,
    REPO_ROOT,
    RESIDUAL_IDENTITY_ATOL,
    ROLE,
    ROLE_DIR,
    STAGE,
    TRAIN_TYPE_NORMALIZATION_MAP,
    CohortContractError,
    assert_path_allowed,
    assert_split_allowed,
    atomic_write_bytes,
    canonical_json_bytes,
    relative_posix,
    schema_to_list,
    sha256_file,
    sha256_int64_le,
    sha256_string_set,
    utc_now_iso,
    validate_int64_arrow_column,
    validate_ist_arrow_column,
)


REQUIRED_CONTEXT_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "journey_id",
    "trigger_id",
    "destination_event_id",
    "train_no",
    "journey_date",
    "train_type",
    "train_type_normalized",
    "current_station_code",
    "destination_station_code",
    "current_zone",
    "destination_zone",
    "prediction_timestamp_ist",
    "current_actual_arrival_ist",
    "current_delay_min",
    "scheduled_segment_duration_min",
)

REQUIRED_TARGET_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "destination_event_id",
    "destination_actual_arrival_ist",
    "destination_reported_at_ist",
    "target_arrival_delay_min",
    "target_delay_change_min",
)


@dataclass(frozen=True)
class BuildConfig:
    """Configuration for Stage A cohort construction and audit."""

    v22_release_root: Path = DEFAULT_V22_RELEASE_ROOT
    output_dir: Path = DEFAULT_LOCAL_DIR
    repo_root: Path = REPO_ROOT
    fixture_mode: bool = False
    verify_production_expectations: bool = True
    memory_limit: str = DEFAULT_MEMORY_LIMIT
    threads: int = DEFAULT_THREADS
    overwrite: bool = False
    h4_manifest_path: Path | None = None
    h4_run_manifest_path: Path | None = None
    h6_comparison_parquet_path: Path | None = None
    h6_input_audit_path: Path | None = None
    bucket_config_path: Path | None = None
    column_policy_path: Path | None = None

    def resolved_h4_manifest(self) -> Path:
        return self.h4_manifest_path or (
            self.repo_root / "models" / "historical" / "artifacts" / "v1" / "manifest.json"
        )

    def resolved_h4_run_manifest(self) -> Path:
        return self.h4_run_manifest_path or (
            self.repo_root / "models" / "historical" / "results" / "run_manifest.json"
        )

    def resolved_h6_comparison(self) -> Path:
        return self.h6_comparison_parquet_path or (
            self.repo_root
            / "models"
            / "gradient_boosting"
            / "local"
            / "evaluation"
            / "g1_g4_v1"
            / "comparison.parquet"
        )

    def resolved_h6_audit(self) -> Path:
        return self.h6_input_audit_path or (
            self.repo_root / "models" / "uncertainty" / "local" / "h6_v1" / "input_audit.json"
        )

    def resolved_bucket_config(self) -> Path:
        return self.bucket_config_path or (
            self.repo_root / "models" / "historical" / "data_preparation" / "bucket_config.json"
        )

    def resolved_column_policy(self) -> Path:
        return self.column_policy_path or (self.v22_release_root / "column_policy.json")


def _sql_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _sql_file_list(paths: Sequence[Path]) -> str:
    return "[" + ", ".join(_sql_quote(p.resolve().as_posix()) for p in paths) + "]"


def _collect_environment_metadata(repo_root: Path) -> dict[str, Any]:
    """Discover git HEAD, dirty paths, Python/library versions, RAM, and free disk."""
    vm = psutil.virtual_memory()
    disk = psutil.disk_usage(str(repo_root))
    head = None
    dirty_paths: list[str] = []
    try:
        head = (
            subprocess.check_output(
                ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
        )
        status_out = subprocess.check_output(
            ["git", "-C", str(repo_root), "--no-pager", "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        dirty_paths = [line for line in status_out.splitlines() if line.strip()]
    except Exception:
        pass

    return {
        "repo_root": str(repo_root.resolve()),
        "git_head": head,
        "initial_dirty_paths": dirty_paths,
        "python_executable": sys.executable,
        "versions": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "duckdb": duckdb.__version__,
            "pyarrow": pa.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "psutil": psutil.__version__,
        },
        "resources_start": {
            "total_ram_mb": round(vm.total / (1024 * 1024), 2),
            "available_ram_mb": round(vm.available / (1024 * 1024), 2),
            "free_disk_gb": round(disk.free / (1024**3), 2),
        },
    }


def _verify_column_policy_and_buckets(config: BuildConfig) -> dict[str, Any]:
    """Validate H4 predictor allowlist against V2.2 column_policy.json and bucket_config.json."""
    info: dict[str, Any] = {
        "column_policy_verified": False,
        "bucket_config_verified": False,
    }
    policy_path = config.resolved_column_policy()
    if policy_path.is_file():
        assert_path_allowed(policy_path)
        policy = json.loads(policy_path.read_text(encoding="utf-8"))
        allowlist = list(policy.get("ml_feature_allowlist", {}).get("columns", []))
        if allowlist != list(H4_PREDICTOR_COLUMNS):
            raise CohortContractError(
                f"column_policy.json ml_feature_allowlist {allowlist} != {list(H4_PREDICTOR_COLUMNS)}"
            )
        ctx_roles = policy.get("tables", {}).get("prediction_context.parquet", {})
        allowed_roles = set(policy.get("ml_feature_allowlist", {}).get("allowed_roles", []))
        denied = {
            c
            for grp in policy.get("denylist_prohibited_categories", {}).values()
            for c in grp
        }
        for col in H4_PREDICTOR_COLUMNS:
            if col in PROHIBITED_FEATURE_COLUMNS or col in denied:
                raise CohortContractError(f"Prohibited column in H4_PREDICTOR_COLUMNS: {col}")
            role = ctx_roles.get(col)
            if role not in allowed_roles:
                raise CohortContractError(
                    f"Predictor {col!r} has disallowed role {role!r} in {policy_path}"
                )
        info["column_policy_verified"] = True
        info["column_policy_sha256"] = sha256_file(policy_path)
        info["predictor_roles"] = {c: ctx_roles[c] for c in H4_PREDICTOR_COLUMNS}

    bucket_path = config.resolved_bucket_config()
    if bucket_path.is_file():
        assert_path_allowed(bucket_path)
        bcfg = json.loads(bucket_path.read_text(encoding="utf-8"))
        delay_edges = tuple(float(x) for x in bcfg["buckets"]["delay_bucket"]["edges"])
        dur_edges = tuple(float(x) for x in bcfg["buckets"]["duration_bucket"]["edges"])
        if delay_edges != DELAY_EDGES or dur_edges != DURATION_EDGES:
            raise CohortContractError(
                f"bucket_config.json edges mismatch: delay={delay_edges}, duration={dur_edges}"
            )
        if bcfg.get("interval_policy") != "lower_inclusive_right_insertion_bisect_right":
            raise CohortContractError(
                f"Unexpected bucket_config.json interval_policy: {bcfg.get('interval_policy')!r}"
            )
        info["bucket_config_verified"] = True
        info["bucket_config_sha256"] = sha256_file(bucket_path)

    return info


def discover_and_validate_permitted_partitions(
    v22_release_root: Path,
    *,
    repo_root: Path = REPO_ROOT,
) -> dict[str, list[dict[str, Any]]]:
    """Explicitly enumerate ONLY context/{train,validation} and targets/{train,validation}.

    Validates before reading any rows:
      - No forbidden split token in any path.
      - Exact bidirectional filename parity between context and targets.
      - Canonical signed int64 Arrow schema on `sample_id` BEFORE casting.
      - Timezone-aware Arrow timestamps on prediction/arrival/report columns.
      - Computes per-file SHA-256 hashes and Parquet footer row counts.
    """
    assert_path_allowed(v22_release_root)
    inventory: dict[str, list[dict[str, Any]]] = {}

    for split in PERMITTED_SPLITS:
        assert_split_allowed(split)
        ctx_dir = assert_path_allowed(v22_release_root / "context" / split)
        tgt_dir = assert_path_allowed(v22_release_root / "targets" / split)
        if not ctx_dir.is_dir():
            raise FileNotFoundError(f"Missing permitted context directory: {ctx_dir}")
        if not tgt_dir.is_dir():
            raise FileNotFoundError(f"Missing permitted targets directory: {tgt_dir}")

        ctx_files = sorted(
            (p for p in ctx_dir.iterdir() if p.is_file() and p.suffix == ".parquet"),
            key=lambda p: p.name,
        )
        tgt_files = sorted(
            (p for p in tgt_dir.iterdir() if p.is_file() and p.suffix == ".parquet"),
            key=lambda p: p.name,
        )
        ctx_names = [p.name for p in ctx_files]
        tgt_names = [p.name for p in tgt_files]
        if not ctx_names:
            raise CohortContractError(f"No Parquet partitions found in {ctx_dir}")
        if ctx_names != tgt_names:
            only_c = sorted(set(ctx_names) - set(tgt_names))
            only_t = sorted(set(tgt_names) - set(ctx_names))
            raise CohortContractError(
                f"Partition filename mismatch in split '{split}': "
                f"only_in_context={only_c}, only_in_targets={only_t}"
            )

        split_entries: list[dict[str, Any]] = []
        for ctx_p, tgt_p in zip(ctx_files, tgt_files):
            assert_path_allowed(ctx_p)
            assert_path_allowed(tgt_p)

            pf_ctx = pq.ParquetFile(ctx_p)
            try:
                ctx_schema = pf_ctx.schema_arrow
                ctx_rows = int(pf_ctx.metadata.num_rows)
            finally:
                pf_ctx.close()
            pf_tgt = pq.ParquetFile(tgt_p)
            try:
                tgt_schema = pf_tgt.schema_arrow
                tgt_rows = int(pf_tgt.metadata.num_rows)
            finally:
                pf_tgt.close()

            missing_ctx = [c for c in REQUIRED_CONTEXT_COLUMNS if c not in ctx_schema.names]
            if missing_ctx:
                raise CohortContractError(
                    f"{ctx_p.name} ({split}/context) missing required columns: {missing_ctx}"
                )
            missing_tgt = [c for c in REQUIRED_TARGET_COLUMNS if c not in tgt_schema.names]
            if missing_tgt:
                raise CohortContractError(
                    f"{tgt_p.name} ({split}/targets) missing required columns: {missing_tgt}"
                )

            # Assert canonical signed int64 sample_id BEFORE any casting.
            validate_int64_arrow_column(ctx_schema.field("sample_id"), f"{split}/context/{ctx_p.name}")
            validate_int64_arrow_column(tgt_schema.field("sample_id"), f"{split}/targets/{tgt_p.name}")

            # Assert timezone-aware timestamp semantics BEFORE conversion.
            validate_ist_arrow_column(
                ctx_schema.field("prediction_timestamp_ist"), f"{split}/context/{ctx_p.name}"
            )
            validate_ist_arrow_column(
                ctx_schema.field("current_actual_arrival_ist"), f"{split}/context/{ctx_p.name}"
            )
            validate_ist_arrow_column(
                tgt_schema.field("destination_actual_arrival_ist"), f"{split}/targets/{tgt_p.name}"
            )
            validate_ist_arrow_column(
                tgt_schema.field("destination_reported_at_ist"), f"{split}/targets/{tgt_p.name}"
            )

            if ctx_rows != tgt_rows:
                raise CohortContractError(
                    f"Partition row mismatch in {split}/{ctx_p.name}: context={ctx_rows} vs targets={tgt_rows}"
                )

            split_entries.append(
                {
                    "filename": ctx_p.name,
                    "split": split,
                    "rows": ctx_rows,
                    "context_path": relative_posix(ctx_p, repo_root),
                    "targets_path": relative_posix(tgt_p, repo_root),
                    "context_abs": str(ctx_p.resolve()),
                    "targets_abs": str(tgt_p.resolve()),
                    "context_sha256": sha256_file(ctx_p),
                    "targets_sha256": sha256_file(tgt_p),
                    "context_bytes": int(ctx_p.stat().st_size),
                    "targets_bytes": int(tgt_p.stat().st_size),
                }
            )
        inventory[split] = split_entries

    return inventory


def _reconcile_manifest_partitions(
    inventory: Mapping[str, list[dict[str, Any]]],
    config: BuildConfig,
) -> dict[str, Any]:
    """Reconcile actual train/validation partitions against H4 manifest & run_manifest."""
    result: dict[str, Any] = {
        "train_partitions": len(inventory["train"]),
        "validation_partitions": len(inventory["validation"]),
        "partitions_in_train_only": sorted(
            {e["filename"] for e in inventory["train"]}
            - {e["filename"] for e in inventory["validation"]}
        ),
        "partitions_in_validation_only": sorted(
            {e["filename"] for e in inventory["validation"]}
            - {e["filename"] for e in inventory["train"]}
        ),
        "h4_manifest_reconciled": None,
        "h4_run_manifest_reconciled": None,
    }

    h4_manifest_path = config.resolved_h4_manifest()
    if h4_manifest_path.is_file():
        manifest_sha = sha256_file(h4_manifest_path)
        manifest = json.loads(h4_manifest_path.read_text(encoding="utf-8"))
        expected_parts = {p["filename"]: int(p["rows"]) for p in manifest.get("source_partitions", [])}
        actual_parts = {e["filename"]: int(e["rows"]) for e in inventory["train"]}
        exact_match = expected_parts == actual_parts
        result["h4_manifest_sha256"] = manifest_sha
        result["h4_manifest_matches_original_sha256"] = manifest_sha == ORIGINAL_H4_MANIFEST_SHA256
        result["h4_manifest_expected_rows"] = int(manifest.get("training_rows", -1))
        result["h4_manifest_expected_journeys"] = int(manifest.get("distinct_journeys", -1))
        result["h4_manifest_expected_partitions"] = len(expected_parts)
        result["h4_manifest_reconciled"] = exact_match
        if config.verify_production_expectations and not exact_match:
            raise CohortContractError(
                "Train partition inventory does not match original H4 manifest.json source_partitions."
            )

    run_manifest_path = config.resolved_h4_run_manifest()
    if run_manifest_path.is_file():
        run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
        expected_val = {p["filename"]: int(p["rows"]) for p in run_manifest.get("input_inventory", [])}
        actual_val = {e["filename"]: int(e["rows"]) for e in inventory["validation"]}
        exact_match = expected_val == actual_val
        result["h4_run_manifest_sha256"] = sha256_file(run_manifest_path)
        result["h4_run_manifest_expected_rows"] = int(run_manifest.get("validation_rows", -1))
        result["h4_run_manifest_expected_journeys"] = int(run_manifest.get("validation_journeys", -1))
        result["h4_run_manifest_expected_partitions"] = len(expected_val)
        result["h4_run_manifest_reconciled"] = exact_match
        if config.verify_production_expectations and not exact_match:
            raise CohortContractError(
                "Validation partition inventory does not match models/historical/results/run_manifest.json."
            )

    return result


def _classify_window_sql(lo_expr: str, hi_expr: str, start_ist: str, end_ist: str) -> tuple[str, str]:
    """Return SQL boolean membership expression and deterministic exclusion reason expression."""
    s = f"TIMESTAMPTZ {_sql_quote(start_ist)}"
    e = f"TIMESTAMPTZ {_sql_quote(end_ist)}"
    flag_sql = f"(({lo_expr}) >= {s} AND ({hi_expr}) < {e})"
    reason_sql = (
        f"CASE "
        f"WHEN ({lo_expr}) >= {s} AND ({hi_expr}) < {e} THEN 'included' "
        f"WHEN ({hi_expr}) < {s} THEN 'before_window_start' "
        f"WHEN ({lo_expr}) >= {e} THEN 'after_window_end' "
        f"WHEN ({lo_expr}) < {s} AND ({hi_expr}) >= {e} THEN 'spans_entire_window' "
        f"WHEN ({lo_expr}) < {s} AND ({hi_expr}) >= {s} AND ({hi_expr}) < {e} THEN 'crosses_window_start' "
        f"WHEN ({lo_expr}) >= {s} AND ({lo_expr}) < {e} AND ({hi_expr}) >= {e} THEN 'crosses_window_end' "
        f"ELSE 'excluded_other' END"
    )
    return flag_sql, reason_sql


def _collect_original_artifact_hashes(repo_root: Path) -> dict[str, dict[str, Any]]:
    hashes: dict[str, dict[str, Any]] = {}
    for rel in ORIGINAL_IMMUTABLE_ARTIFACTS:
        p = repo_root / rel
        if p.is_file():
            hashes[rel] = {
                "sha256": sha256_file(p),
                "size_bytes": int(p.stat().st_size),
            }
        else:
            hashes[rel] = {"missing": True}
    return hashes


def _reconcile_h6_membership(
    con: duckdb.DuckDBPyConnection,
    config: BuildConfig,
) -> dict[str, Any]:
    """Reconcile F1score, F2score, and Jan 8 crossers by exact sample_id against H6 comparison.parquet."""
    comp_path = config.resolved_h6_comparison()
    if not comp_path.is_file():
        return {"available": False, "path": str(comp_path)}

    assert_path_allowed(comp_path)
    comp_sha = sha256_file(comp_path)
    comp_sql = _sql_quote(comp_path.resolve().as_posix())

    pf_comp = pq.ParquetFile(comp_path)
    try:
        comp_jid_is_int = pa.types.is_integer(pf_comp.schema_arrow.field("journey_id").type)
    finally:
        pf_comp.close()

    jid_cmp_expr = (
        "CAST(c.journey_id AS BIGINT) != v.journey_key"
        if comp_jid_is_int
        else "CAST(c.journey_id AS VARCHAR) != v.journey_id"
    )

    # Validate exact 1:1 sample_id parity between H6 comparison.parquet and validation index rows.
    parity = con.execute(
        f"""
        WITH comp AS (
            SELECT CAST(sample_id AS BIGINT) AS sample_id, journey_id
            FROM read_parquet({comp_sql})
        ),
        val_idx AS (
            SELECT sample_id, journey_id, journey_key, f1_score, f2_score,
                   (journey_min_pred_ist < TIMESTAMPTZ '2026-01-08T00:00:00+05:30'
                    AND journey_max_dest_rep_ist >= TIMESTAMPTZ '2026-01-08T00:00:00+05:30') AS crosses_jan8
            FROM index_full
            WHERE original_split = 'validation'
        )
        SELECT
            (SELECT COUNT(*) FROM comp) AS comp_rows,
            (SELECT COUNT(DISTINCT sample_id) FROM comp) AS comp_distinct_sids,
            (SELECT COUNT(*) FROM val_idx) AS val_rows,
            (SELECT COUNT(*) FROM comp c INNER JOIN val_idx v ON c.sample_id = v.sample_id) AS matched_rows,
            (SELECT COUNT(*) FROM comp c INNER JOIN val_idx v ON c.sample_id = v.sample_id WHERE {jid_cmp_expr}) AS jid_mismatches,
            (SELECT COUNT(*) FROM comp c INNER JOIN val_idx v ON c.sample_id = v.sample_id WHERE v.f1_score) AS f1_score_matched,
            (SELECT COUNT(DISTINCT v.journey_id) FROM comp c INNER JOIN val_idx v ON c.sample_id = v.sample_id WHERE v.f1_score) AS f1_score_journeys,
            (SELECT COUNT(*) FROM comp c INNER JOIN val_idx v ON c.sample_id = v.sample_id WHERE v.f2_score) AS f2_score_matched,
            (SELECT COUNT(DISTINCT v.journey_id) FROM comp c INNER JOIN val_idx v ON c.sample_id = v.sample_id WHERE v.f2_score) AS f2_score_journeys,
            (SELECT COUNT(*) FROM comp c INNER JOIN val_idx v ON c.sample_id = v.sample_id WHERE v.crosses_jan8) AS jan8_crosser_matched,
            (SELECT COUNT(DISTINCT v.journey_id) FROM comp c INNER JOIN val_idx v ON c.sample_id = v.sample_id WHERE v.crosses_jan8) AS jan8_crosser_journeys
        """
    ).fetchone()

    (
        comp_rows,
        comp_distinct_sids,
        val_rows,
        matched_rows,
        jid_mismatches,
        f1_rows,
        f1_journeys,
        f2_rows,
        f2_journeys,
        x_rows,
        x_journeys,
    ) = [int(x) for x in parity]

    reconciled = (
        comp_rows == comp_distinct_sids == val_rows == matched_rows
        and jid_mismatches == 0
        and f1_rows == EXPECTED_REPLAY_SCORE_COUNTS["f1_score"]["pairs"]
        and f1_journeys == EXPECTED_REPLAY_SCORE_COUNTS["f1_score"]["journeys"]
        and f2_rows == EXPECTED_REPLAY_SCORE_COUNTS["f2_score"]["pairs"]
        and f2_journeys == EXPECTED_REPLAY_SCORE_COUNTS["f2_score"]["journeys"]
        and x_rows == EXPECTED_REPLAY_SCORE_COUNTS["jan8_crossers_in_validation"]["pairs"]
        and x_journeys == EXPECTED_REPLAY_SCORE_COUNTS["jan8_crossers_in_validation"]["journeys"]
    )
    if config.verify_production_expectations and not reconciled:
        raise CohortContractError(
            f"H6 comparison.parquet membership reconciliation failed: "
            f"comp={comp_rows}, val={val_rows}, matched={matched_rows}, jid_mismatches={jid_mismatches}, "
            f"f1=({f1_rows},{f1_journeys}), f2=({f2_rows},{f2_journeys}), jan8_x=({x_rows},{x_journeys})"
        )

    h6_audit_info: dict[str, Any] = {}
    audit_path = config.resolved_h6_audit()
    if audit_path.is_file():
        audit_data = json.loads(audit_path.read_text(encoding="utf-8"))
        tsplit = audit_data.get("temporal_split", {})
        h6_audit_info = {
            "path": relative_posix(audit_path, config.repo_root),
            "sha256": sha256_file(audit_path),
            "calibration_pairs": tsplit.get("calibration", {}).get("pairs"),
            "calibration_journeys": tsplit.get("calibration", {}).get("journeys"),
            "evaluation_pairs": tsplit.get("evaluation", {}).get("pairs"),
            "evaluation_journeys": tsplit.get("evaluation", {}).get("journeys"),
            "excluded_pairs": tsplit.get("excluded", {}).get("pairs"),
            "excluded_journeys": tsplit.get("excluded", {}).get("journeys"),
            "exact_match_with_cohorts": (
                tsplit.get("calibration", {}).get("pairs") == f1_rows
                and tsplit.get("calibration", {}).get("journeys") == f1_journeys
                and tsplit.get("evaluation", {}).get("pairs") == f2_rows
                and tsplit.get("evaluation", {}).get("journeys") == f2_journeys
                and tsplit.get("excluded", {}).get("pairs") == x_rows
                and tsplit.get("excluded", {}).get("journeys") == x_journeys
            ),
        }

    return {
        "available": True,
        "comparison_parquet_path": relative_posix(comp_path, config.repo_root),
        "comparison_parquet_sha256": comp_sha,
        "matches_expected_comparison_sha256": comp_sha == ORIGINAL_COMPARISON_PARQUET_SHA256,
        "comparison_rows": comp_rows,
        "validation_rows": val_rows,
        "exact_sample_id_matches": matched_rows,
        "journey_id_mismatches": jid_mismatches,
        "f1_score_reconciled": {"pairs": f1_rows, "journeys": f1_journeys},
        "f2_score_reconciled": {"pairs": f2_rows, "journeys": f2_journeys},
        "jan8_crossers_reconciled": {"pairs": x_rows, "journeys": x_journeys},
        "reconciled": reconciled,
        "h6_input_audit": h6_audit_info,
    }


def _verify_staged_index_parquet(
    staged_index_path: Path,
    expected_total_rows: int,
    expected_cohorts: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Independently reload staged index.parquet and verify schema, order, hashes, and fold causality."""
    pf = pq.ParquetFile(staged_index_path)
    try:
        actual_schema = pf.schema_arrow
        num_rows = int(pf.metadata.num_rows)
    finally:
        pf.close()
    if not actual_schema.equals(INDEX_ARROW_SCHEMA, check_metadata=False):
        raise CohortContractError(
            f"Staged index.parquet schema mismatch:\nactual={actual_schema}\nexpected={INDEX_ARROW_SCHEMA}"
        )
    if num_rows != expected_total_rows:
        raise CohortContractError(
            f"Staged index.parquet row count {num_rows} != expected {expected_total_rows}"
        )

    # Read minimal verification columns via PyArrow/NumPy to keep peak RAM bounded.
    table = pq.read_table(
        staged_index_path,
        columns=[
            "sample_id",
            "journey_key",
            "prediction_timestamp_ist",
            "destination_reported_at_ist",
            "f1_train",
            "f1_score",
            "f2_train",
            "f2_score",
            "final_train",
        ],
    )
    for col_name in table.column_names:
        if table[col_name].null_count != 0:
            raise CohortContractError(
                f"Staged index.parquet column {col_name!r} has {table[col_name].null_count} null(s)"
            )

    sids = table["sample_id"].to_numpy(zero_copy_only=False)
    if sids.dtype != np.int64:
        raise CohortContractError(f"Staged index sample_id dtype is {sids.dtype}, expected int64")
    if sids.size > 1 and not bool(np.all(sids[:-1] < sids[1:])):
        raise CohortContractError("Staged index.parquet sample_id is not strictly ascending & unique")

    jkeys = table["journey_key"].to_numpy(zero_copy_only=False)
    pred_ns = table["prediction_timestamp_ist"].to_numpy(zero_copy_only=False).astype("datetime64[us]")
    dest_ns = table["destination_reported_at_ist"].to_numpy(zero_copy_only=False).astype("datetime64[us]")

    # Verify per-cohort counts and sorted int64 LE hashes match reported metadata.
    for cname in COHORT_NAMES:
        mask = table[cname].to_numpy(zero_copy_only=False).astype(bool)
        c_sids = sids[mask]
        c_jkeys = jkeys[mask]
        if int(c_sids.size) != int(expected_cohorts[cname]["rows"]):
            raise CohortContractError(
                f"Reloaded {cname} row count {c_sids.size} != {expected_cohorts[cname]['rows']}"
            )
        if sha256_int64_le(c_sids) != expected_cohorts[cname]["sample_id_sha256"]:
            raise CohortContractError(f"Reloaded {cname} sample_id_sha256 mismatch")
        if sha256_int64_le(c_jkeys) != expected_cohorts[cname]["journey_key_sha256"]:
            raise CohortContractError(f"Reloaded {cname} journey_key_sha256 mismatch")

    # Independent fold causality assertions: every scored trigger strictly follows ALL reports used in its fold fit.
    causality: dict[str, Any] = {}
    for fold_name, train_col, score_col in (
        ("F1", "f1_train", "f1_score"),
        ("F2", "f2_train", "f2_score"),
    ):
        tr_mask = table[train_col].to_numpy(zero_copy_only=False).astype(bool)
        sc_mask = table[score_col].to_numpy(zero_copy_only=False).astype(bool)
        if bool(np.any(tr_mask & sc_mask)):
            raise CohortContractError(f"{fold_name}: sample_id overlap between {train_col} and {score_col}")

        tr_j = set(np.unique(jkeys[tr_mask]).tolist())
        sc_j = set(np.unique(jkeys[sc_mask]).tolist())
        if tr_j & sc_j:
            raise CohortContractError(
                f"{fold_name}: physical journey overlap ({len(tr_j & sc_j)}) between {train_col} and {score_col}"
            )

        if np.any(tr_mask) and np.any(sc_mask):
            max_tr_report = dest_ns[tr_mask].max()
            min_sc_trigger = pred_ns[sc_mask].min()
            if not (min_sc_trigger > max_tr_report):
                raise CohortContractError(
                    f"{fold_name}: causality violation! min_score_trigger={min_sc_trigger} <= max_train_report={max_tr_report}"
                )
            gap_seconds = float((min_sc_trigger - max_tr_report) / np.timedelta64(1, "s"))
        else:
            gap_seconds = None

        causality[fold_name] = {
            "zero_sample_overlap": True,
            "zero_journey_overlap": True,
            "every_score_trigger_follows_all_fit_reports": True,
            "min_score_minus_max_fit_report_seconds": gap_seconds,
        }

    return {
        "schema_verified": True,
        "strictly_ascending_unique_sample_id": True,
        "zero_nulls_in_verified_columns": True,
        "fold_causality_verified": causality,
    }


def _render_report_md(
    stats: Mapping[str, Any],
    ready: Mapping[str, Any],
) -> str:
    """Render concise human-readable Markdown audit report for Stage A."""
    lines: list[str] = [
        "# Stage A — Cohort Construction & Leakage Audit Report",
        "",
        f"- **Run ID:** `{ready['run_id']}`",
        f"- **Contract:** `{ready['contract_version']}` (`{ready['release']}`)",
        f"- **Status:** `{ready['status']}`",
        f"- **Generated (UTC):** `{ready['generated_at_utc']}`",
        f"- **Git HEAD:** `{ready['repo']['git_head']}`",
        "",
        "## 1. Permitted Split Inventory & Partition Reconciliation",
        "",
        "Strictly read-only over `V2.2/Release/{context,targets}/{train,validation}`. "
        "`test` and `boundary_quarantine` were never enumerated, opened, hashed, or counted.",
        "",
        "| Split | Partitions | Pairs | Distinct Journeys | Distinct Trains | Earliest Trigger (IST) | Latest Report (IST) |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for sp in PERMITTED_SPLITS:
        s = stats["splits"][sp]
        lines.append(
            f"| `{sp}` | {s['partitions']} | {s['rows']:,} | {s['journeys']:,} | {s['trains']:,} "
            f"| `{s['min_prediction_timestamp_ist']}` | `{s['max_destination_reported_at_ist']}` |"
        )
    rec = stats["partition_reconciliation"]
    lines.extend(
        [
            "",
            f"- Partition difference: `train` has **{rec['train_partitions']}** partitions and `validation` has "
            f"**{rec['validation_partitions']}** partitions (`{', '.join(rec['partitions_in_train_only'])}` has zero validation rows).",
            f"- Reconciled with original H4 `manifest.json`: `{rec['h4_manifest_reconciled']}` "
            f"(SHA-256 match: `{rec.get('h4_manifest_matches_original_sha256')}`).",
            f"- Reconciled with original `run_manifest.json`: `{rec['h4_run_manifest_reconciled']}`.",
            "",
            "## 2. ID Integrity, Physical Journey Key & Leakage Audit",
            "",
        ]
    )
    integ = stats["integrity_audit"]
    lines.extend(
        [
            f"- Canonical signed `int64` `sample_id` verified pre-cast across all {rec['train_partitions'] + rec['validation_partitions']} partition pairs: **PASS**.",
            f"- Total permitted rows: **{integ['total_rows']:,}**, unique `sample_id`: **{integ['distinct_sample_ids']:,}**, nulls: **0**, collisions: **0**.",
            f"- Physical journey key: `journey_id = train_no || '|' || journey_date` (never `train_no` alone); "
            f"strict 1:1 bijection with `journey_key = sample_id // 1_000_000` across all **{integ['distinct_journey_ids']:,}** journeys.",
            f"- Multi-date train check: **{integ['trains_with_multiple_journeys']:,}** of **{integ['distinct_trains']:,}** trains run on multiple dates "
            f"(max **{integ['max_journeys_per_train']}** distinct journeys for a single `train_no`).",
            f"- Cross-split journey leakage (`train` ∩ `validation`): **{integ['cross_split_journey_overlap']}** journeys.",
            f"- Per-row chronology (`current_actual_arrival <= prediction_timestamp < destination_actual_arrival <= destination_reported_at`): "
            f"**{integ['chronology_violations']}** violations.",
            f"- Target identity `|target_delay_change_min - (target_arrival_delay_min - current_delay_min)|`: "
            f"max abs diff = `{integ['max_target_change_abs_diff']}`.",
            f"- Nulls in 8 allowlisted model predictors: `{json.dumps(integ['predictor_null_or_blank_counts'])}`.",
            "",
            "## 3. Whole-Journey Cohorts & Boundary Exclusions",
            "",
            "For window `[start, end)` in `Asia/Kolkata`, membership requires `min(prediction_timestamp_ist) >= start` "
            "AND `max(destination_reported_at_ist) < end` over the full eligible journey.",
            "",
            "| Cohort | Window `[start, end)` IST | Days | Pairs | Journeys | Trains | From `train` | From `validation` | Sorted `sample_id` SHA-256 (prefix) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for cname in COHORT_NAMES:
        c = stats["cohorts"][cname]
        sb = c["original_split_breakdown"]
        lines.append(
            f"| `{cname}` | `[{c['window_start_ist'][:10]}, {c['window_end_exclusive_ist'][:10]})` | {c['calendar_days']} "
            f"| {c['rows']:,} | {c['journeys']:,} | {c['trains']:,} "
            f"| {sb['train']['rows']:,} ({sb['train']['journeys']:,}j) "
            f"| {sb['validation']['rows']:,} ({sb['validation']['journeys']:,}j) "
            f"| `{c['sample_id_sha256'][:16]}...` |"
        )

    lines.extend(
        [
            "",
            "### Boundary-Crossing Exclusions",
            "",
            "| Midnight Cutoff (IST) | Crossing Journeys | Crossing Pairs | Notes |",
            "|---|---:|---:|---|",
        ]
    )
    for b in stats["boundary_crossings"]:
        lines.append(
            f"| `{b['cutoff_ist']}` | {b['journeys']:,} | {b['pairs']:,} | {b['note']} |"
        )

    h6 = stats["h6_reconciliation"]
    lines.extend(
        [
            "",
            "## 4. Original H4 & H6 Reconciliation",
            "",
            f"- `f1_train` vs original December H4 manifest: **exact identity** "
            f"({stats['cohorts']['f1_train']['rows']:,} pairs / {stats['cohorts']['f1_train']['journeys']:,} journeys, "
            f"100% of `original_split == 'train'`).",
            f"- H6 `comparison.parquet` exact `sample_id` reconciliation: `{h6.get('reconciled')}` "
            f"(F1 score = {h6.get('f1_score_reconciled', {}).get('pairs', 0):,} / {h6.get('f1_score_reconciled', {}).get('journeys', 0):,}; "
            f"F2 score = {h6.get('f2_score_reconciled', {}).get('pairs', 0):,} / {h6.get('f2_score_reconciled', {}).get('journeys', 0):,}; "
            f"Jan 8 crossers = {h6.get('jan8_crossers_reconciled', {}).get('pairs', 0):,} / {h6.get('jan8_crossers_reconciled', {}).get('journeys', 0):,}).",
            "",
            "## 5. Independent Fold Causality Assertions",
            "",
        ]
    )
    for fold_name, fc in ready["fold_leakage_checks"]["staged_reload_causality"].items():
        gap_s = fc["min_score_minus_max_fit_report_seconds"]
        gap_str = f"{gap_s:.2f}s" if gap_s is not None else "N/A"
        lines.append(
            f"- **{fold_name}:** zero sample overlap (`{fc['zero_sample_overlap']}`), "
            f"zero journey overlap (`{fc['zero_journey_overlap']}`), "
            f"every scored trigger follows all fit reports (`{fc['every_score_trigger_follows_all_fit_reports']}`, "
            f"min gap = `{gap_str}`)."
        )

    lines.extend(
        [
            "",
            "## 6. Daily Counts (`f2_train` and `final_train`, by trigger date IST)",
            "",
            "| Trigger Date (IST) | `f2_train` Pairs | `f2_train` Journeys | `final_train` Pairs | `final_train` Journeys |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    f2_days = {r["trigger_date_ist"]: r for r in stats["daily_counts"]["f2_train"]}
    fin_days = {r["trigger_date_ist"]: r for r in stats["daily_counts"]["final_train"]}
    all_days = sorted(set(f2_days.keys()) | set(fin_days.keys()))
    for day in all_days:
        r2 = f2_days.get(day, {"rows": 0, "journeys": 0})
        rf = fin_days.get(day, {"rows": 0, "journeys": 0})
        lines.append(
            f"| `{day}` | {r2['rows']:,} | {r2['journeys']:,} | {rf['rows']:,} | {rf['journeys']:,} |"
        )

    lines.extend(
        [
            "",
            "## 7. Downstream Consumer Access (Roles B, C, D)",
            "",
            "```python",
            "from models.experiments.h4_dec15_jan15_v1.A.adapter import load_cohort_adapter",
            "",
            "adapter = load_cohort_adapter()  # validates COHORTS.ready.json & output SHA-256 hashes",
            "for feat_df in adapter.iter_features_batches('f1_score', batch_size=100_000):",
            "    # Exact 14 H4 feature columns, sorted ascending by sample_id; targets never opened.",
            "    ...",
            "for batch in adapter.iter_aligned_batches('f2_train', batch_size=100_000, include_targets=True):",
            "    feat_df, label_df = batch['features'], batch['labels']",
            "```",
            "",
            "## 8. Reproduction Commands",
            "",
            "```powershell",
            *ready["reproduction_commands"],
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def build_review_zip(
    zip_path: Path,
    *,
    role_dir: Path = ROLE_DIR,
    local_dir: Path = DEFAULT_LOCAL_DIR,
) -> dict[str, Any]:
    """Create a compact review ZIP of Stage A's code, reports, provenance, and tests.

    Excludes raw data, parquet files, model binaries, prediction/residual rows, caches, and credentials.
    """
    include_files: list[tuple[Path, str]] = []
    # Code, README, .gitignore, tests under R/A/ (excluding local/ and __pycache__/)
    for p in sorted(role_dir.rglob("*")):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(role_dir).parts
        if any(part in ("local", "__pycache__", ".pytest_cache") for part in rel_parts):
            continue
        if p.suffix in (".pyc", ".pyo", ".parquet", ".zip", ".npz", ".cbm", ".env"):
            continue
        include_files.append((p, (Path("A") / p.relative_to(role_dir)).as_posix()))

    # Compact JSON/MD reports and provenance from local/ (excluding index.parquet and zip itself)
    for name in ("COHORTS.ready.json", "cohort_stats.json", "cohort_report.md", "source_manifest.json"):
        lp = local_dir / name
        if lp.is_file():
            include_files.append((lp, (Path("A/local") / name).as_posix()))

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = zip_path.parent / f".{zip_path.name}.staging.{os.getpid()}.tmp"
    try:
        with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
            for src, arcname in include_files:
                zf.write(src, arcname=arcname)
        os.replace(tmp_zip, zip_path)
    except BaseException:
        if tmp_zip.exists():
            tmp_zip.unlink(missing_ok=True)
        raise

    return {
        "path": relative_posix(zip_path),
        "sha256": sha256_file(zip_path),
        "size_bytes": int(zip_path.stat().st_size),
        "member_count": len(include_files),
        "members": [arc for _, arc in include_files],
    }


def build_cohorts(config: BuildConfig | None = None) -> dict[str, Any]:
    """Execute full Stage A cohort construction, audit, staged verification, and atomic publish."""
    cfg = config or BuildConfig()
    t0 = time.perf_counter()
    proc = psutil.Process(os.getpid())
    peak_rss_bytes = proc.memory_info().rss

    def _track_rss() -> None:
        nonlocal peak_rss_bytes
        rss = proc.memory_info().rss
        if rss > peak_rss_bytes:
            peak_rss_bytes = rss

    assert_path_allowed(cfg.v22_release_root)
    assert_path_allowed(cfg.output_dir)

    ready_path = cfg.output_dir / "COHORTS.ready.json"
    if ready_path.is_file() and not cfg.overwrite:
        existing = json.loads(ready_path.read_text(encoding="utf-8"))
        if existing.get("status") == "PASS":
            # Verify existing outputs intact and leave unchanged.
            for out_meta in existing.get("outputs", {}).values():
                op = cfg.repo_root / out_meta["path"]
                if not op.is_file() or sha256_file(op) != out_meta["sha256"]:
                    raise CohortContractError(
                        f"Existing published artifact {out_meta['path']} failed hash check; "
                        "rerun with --overwrite to rebuild cleanly."
                    )
            return {
                "reused_existing": True,
                "ready_path": str(ready_path),
                "ready": existing,
            }

    run_id = f"{EXPERIMENT_ID}_{ROLE}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    env_meta = _collect_environment_metadata(cfg.repo_root)
    policy_check = _verify_column_policy_and_buckets(cfg)
    original_hashes = _collect_original_artifact_hashes(cfg.repo_root)
    inventory = discover_and_validate_permitted_partitions(
        cfg.v22_release_root, repo_root=cfg.repo_root
    )
    part_reconciliation = _reconcile_manifest_partitions(inventory, cfg)
    _track_rss()

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(tempfile.mkdtemp(prefix=f".staging_{run_id}_", dir=cfg.output_dir))
    duck_tmp_dir = staging_dir / "duckdb_tmp"
    duck_tmp_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    try:
        con.execute(f"SET memory_limit={_sql_quote(cfg.memory_limit)};")
        con.execute(f"SET threads={int(cfg.threads)};")
        con.execute(f"SET temp_directory={_sql_quote(duck_tmp_dir.as_posix())};")
        con.execute(f"SET TimeZone={_sql_quote(IST_TZ_NAME)};")

        # Build union views per split preserving source partition filename via filename=true.
        union_parts: list[str] = []
        split_join_audit: dict[str, dict[str, Any]] = {}
        for split in PERMITTED_SPLITS:
            entries = inventory[split]
            ctx_paths = [Path(e["context_abs"]) for e in entries]
            tgt_paths = [Path(e["targets_abs"]) for e in entries]
            ctx_sql = _sql_file_list(ctx_paths)
            tgt_sql = _sql_file_list(tgt_paths)

            # Verify per-split context & target ID uniqueness, non-nulls, and 1:1 parity BEFORE join.
            c_tot, c_dist, c_nn = con.execute(
                f"SELECT COUNT(*), COUNT(DISTINCT sample_id), COUNT(sample_id) FROM read_parquet({ctx_sql})"
            ).fetchone()
            t_tot, t_dist, t_nn = con.execute(
                f"SELECT COUNT(*), COUNT(DISTINCT sample_id), COUNT(sample_id) FROM read_parquet({tgt_sql})"
            ).fetchone()
            if c_nn != c_tot or t_nn != t_tot:
                raise CohortContractError(
                    f"Split '{split}' contains null sample_id (ctx={c_tot - c_nn}, tgt={t_tot - t_nn})"
                )
            if c_dist != c_tot or t_dist != t_tot:
                raise CohortContractError(
                    f"Split '{split}' contains duplicate sample_id (ctx={c_tot - c_dist}, tgt={t_tot - t_dist})"
                )
            if c_tot != t_tot:
                raise CohortContractError(
                    f"Split '{split}' context/target row count mismatch: ctx={c_tot} vs tgt={t_tot}"
                )

            matched = int(
                con.execute(
                    f"""
                    SELECT COUNT(*)
                    FROM read_parquet({ctx_sql}) c
                    INNER JOIN read_parquet({tgt_sql}) t
                        ON c.sample_id = t.sample_id
                    """
                ).fetchone()[0]
            )
            if matched != int(c_tot):
                raise CohortContractError(
                    f"Split '{split}' failed exact 1:1 sample_id join: expected {c_tot}, matched {matched}"
                )

            split_join_audit[split] = {
                "context_rows": int(c_tot),
                "target_rows": int(t_tot),
                "matched_rows": matched,
                "partitions": len(entries),
            }

            union_parts.append(
                f"""
                SELECT
                    {_sql_quote(split)} AS original_split,
                    regexp_extract(replace(c.filename, '\\', '/'), '[^/]+$') AS source_partition,
                    c.sample_id,
                    c.journey_id,
                    c.trigger_id,
                    c.destination_event_id AS ctx_destination_event_id,
                    t.destination_event_id AS tgt_destination_event_id,
                    c.train_no,
                    c.journey_date,
                    c.train_type,
                    c.train_type_normalized,
                    c.current_station_code,
                    c.destination_station_code,
                    c.current_zone,
                    c.destination_zone,
                    c.current_delay_min,
                    c.scheduled_segment_duration_min,
                    c.current_actual_arrival_ist,
                    c.prediction_timestamp_ist,
                    t.destination_actual_arrival_ist,
                    t.destination_reported_at_ist,
                    t.target_arrival_delay_min,
                    t.target_delay_change_min
                FROM read_parquet({ctx_sql}, filename=true) c
                INNER JOIN read_parquet({tgt_sql}) t
                    ON c.sample_id = t.sample_id
                """
            )

        con.execute("CREATE TEMP VIEW permitted_all AS " + " UNION ALL ".join(union_parts))

        # Comprehensive integrity, ID bijection, chronology, missing-value & target availability audit.
        audit_row = con.execute(
            f"""
            SELECT
                COUNT(*) AS total_rows,
                COUNT(DISTINCT sample_id) AS distinct_sample_ids,
                COUNT(DISTINCT journey_id) AS distinct_journey_ids,
                COUNT(DISTINCT sample_id // 1000000) AS distinct_journey_keys,
                COUNT(DISTINCT trigger_id) AS distinct_trigger_ids,
                COUNT(DISTINCT sample_id // 1000) AS distinct_trigger_keys,
                COUNT(DISTINCT ctx_destination_event_id) AS distinct_dest_ids,
                COUNT(DISTINCT (sample_id // 1000000) * 1000 + (sample_id % 1000)) AS distinct_dest_keys,
                COUNT(DISTINCT train_no) AS distinct_trains,
                SUM(CASE WHEN sample_id < 0 THEN 1 ELSE 0 END) AS negative_sample_ids,
                SUM(CASE WHEN journey_id IS NULL OR length(trim(journey_id)) = 0 THEN 1 ELSE 0 END) AS bad_journey_id,
                SUM(CASE WHEN train_no IS NULL OR length(trim(train_no)) = 0 THEN 1 ELSE 0 END) AS bad_train_no,
                SUM(CASE WHEN journey_date IS NULL OR length(trim(journey_date)) = 0 THEN 1 ELSE 0 END) AS bad_journey_date,
                SUM(CASE WHEN journey_id != train_no || '|' || journey_date THEN 1 ELSE 0 END) AS journey_id_format_mismatch,
                SUM(CASE WHEN ctx_destination_event_id IS NULL OR tgt_destination_event_id IS NULL
                              OR ctx_destination_event_id != tgt_destination_event_id THEN 1 ELSE 0 END) AS dest_event_mismatch,
                SUM(CASE WHEN current_actual_arrival_ist IS NULL
                              OR prediction_timestamp_ist IS NULL
                              OR destination_actual_arrival_ist IS NULL
                              OR destination_reported_at_ist IS NULL THEN 1 ELSE 0 END) AS missing_timestamps,
                SUM(CASE WHEN NOT (
                        current_actual_arrival_ist <= prediction_timestamp_ist
                        AND prediction_timestamp_ist < destination_actual_arrival_ist
                        AND destination_actual_arrival_ist <= destination_reported_at_ist
                    ) THEN 1 ELSE 0 END) AS chronology_violations,
                SUM(CASE WHEN current_delay_min IS NULL OR NOT isfinite(current_delay_min) THEN 1 ELSE 0 END) AS bad_current_delay,
                SUM(CASE WHEN scheduled_segment_duration_min IS NULL
                              OR NOT isfinite(scheduled_segment_duration_min)
                              OR scheduled_segment_duration_min < 0 THEN 1 ELSE 0 END) AS bad_duration,
                SUM(CASE WHEN target_arrival_delay_min IS NULL OR NOT isfinite(target_arrival_delay_min) THEN 1 ELSE 0 END) AS bad_target_arrival,
                SUM(CASE WHEN target_delay_change_min IS NULL OR NOT isfinite(target_delay_change_min) THEN 1 ELSE 0 END) AS bad_target_change,
                MAX(ABS(target_delay_change_min - (target_arrival_delay_min - current_delay_min))) AS max_target_change_diff,
                SUM(CASE WHEN train_type_normalized IS NULL OR length(trim(train_type_normalized)) = 0 THEN 1 ELSE 0 END) AS null_train_type_norm,
                SUM(CASE WHEN current_station_code IS NULL OR length(trim(current_station_code)) = 0 THEN 1 ELSE 0 END) AS null_curr_stn,
                SUM(CASE WHEN destination_station_code IS NULL OR length(trim(destination_station_code)) = 0 THEN 1 ELSE 0 END) AS null_dest_stn,
                SUM(CASE WHEN current_zone IS NULL OR length(trim(current_zone)) = 0 THEN 1 ELSE 0 END) AS null_curr_zone,
                SUM(CASE WHEN destination_zone IS NULL OR length(trim(destination_zone)) = 0 THEN 1 ELSE 0 END) AS null_dest_zone
            FROM permitted_all
            """
        ).fetchone()

        (
            total_rows,
            distinct_sample_ids,
            distinct_journey_ids,
            distinct_journey_keys,
            distinct_trigger_ids,
            distinct_trigger_keys,
            distinct_dest_ids,
            distinct_dest_keys,
            distinct_trains,
            negative_sample_ids,
            bad_journey_id,
            bad_train_no,
            bad_journey_date,
            journey_id_format_mismatch,
            dest_event_mismatch,
            missing_timestamps,
            chronology_violations,
            bad_current_delay,
            bad_duration,
            bad_target_arrival,
            bad_target_change,
            max_target_change_diff,
            null_train_type_norm,
            null_curr_stn,
            null_dest_stn,
            null_curr_zone,
            null_dest_zone,
        ) = audit_row

        total_rows = int(total_rows)
        if int(distinct_sample_ids) != total_rows:
            raise CohortContractError(
                f"Cross-split duplicate sample_id detected: total={total_rows}, distinct={distinct_sample_ids}"
            )
        if int(negative_sample_ids) > 0:
            raise CohortContractError(f"Detected {negative_sample_ids} negative sample_id(s)")
        if int(bad_journey_id) > 0 or int(bad_train_no) > 0 or int(bad_journey_date) > 0:
            raise CohortContractError(
                f"Missing/blank physical journey key fields: journey_id={bad_journey_id}, "
                f"train_no={bad_train_no}, journey_date={bad_journey_date}"
            )
        if int(journey_id_format_mismatch) > 0:
            raise CohortContractError(
                f"{journey_id_format_mismatch} row(s) have journey_id != train_no || '|' || journey_date"
            )
        if int(dest_event_mismatch) > 0:
            raise CohortContractError(
                f"{dest_event_mismatch} row(s) have context/target destination_event_id mismatch"
            )
        if int(missing_timestamps) > 0:
            raise CohortContractError(f"{missing_timestamps} row(s) have missing IST timestamps")
        if int(chronology_violations) > 0:
            raise CohortContractError(
                f"{chronology_violations} row(s) violate per-row chronology "
                "(current_actual <= prediction_timestamp < dest_actual <= dest_reported)"
            )
        if int(bad_current_delay) > 0 or int(bad_duration) > 0:
            raise CohortContractError(
                f"Invalid numeric predictors: current_delay={bad_current_delay}, duration={bad_duration}"
            )
        if int(bad_target_arrival) > 0 or int(bad_target_change) > 0:
            raise CohortContractError(
                f"Unavailable/non-finite target labels: arrival={bad_target_arrival}, change={bad_target_change}"
            )
        if max_target_change_diff is not None and float(max_target_change_diff) > RESIDUAL_IDENTITY_ATOL:
            raise CohortContractError(
                f"target_delay_change_min identity violated: max_abs_diff={max_target_change_diff}"
            )

        # Verify strict global 1:1 bijection between string IDs and int64 keys decoded from sample_id.
        bijection_pairs = con.execute(
            """
            SELECT
                (SELECT COUNT(*) FROM (SELECT DISTINCT journey_id, sample_id // 1000000 AS jk FROM permitted_all)) AS j_pairs,
                (SELECT COUNT(*) FROM (SELECT DISTINCT trigger_id, sample_id // 1000 AS tk FROM permitted_all)) AS t_pairs,
                (SELECT COUNT(*) FROM (SELECT DISTINCT ctx_destination_event_id, (sample_id // 1000000) * 1000 + (sample_id % 1000) AS dk FROM permitted_all)) AS d_pairs
            """
        ).fetchone()
        j_pairs, t_pairs, d_pairs = [int(x) for x in bijection_pairs]
        if not (int(distinct_journey_ids) == int(distinct_journey_keys) == j_pairs):
            raise CohortContractError(
                f"Non-bijective journey_id <-> journey_key mapping: "
                f"ids={distinct_journey_ids}, keys={distinct_journey_keys}, pairs={j_pairs}"
            )
        if not (int(distinct_trigger_ids) == int(distinct_trigger_keys) == t_pairs):
            raise CohortContractError(
                f"Non-bijective trigger_id <-> trigger_key mapping: "
                f"ids={distinct_trigger_ids}, keys={distinct_trigger_keys}, pairs={t_pairs}"
            )
        if not (int(distinct_dest_ids) == int(distinct_dest_keys) == d_pairs):
            raise CohortContractError(
                f"Non-bijective destination_event_id <-> destination_event_key mapping: "
                f"ids={distinct_dest_ids}, keys={distinct_dest_keys}, pairs={d_pairs}"
            )

        # Verify train_type -> train_type_normalized consistency (preserving V2.2 missing-value policy).
        tt_pairs = con.execute(
            """
            SELECT DISTINCT train_type, train_type_normalized
            FROM permitted_all
            """
        ).fetchall()
        for raw_tt, norm_tt in tt_pairs:
            raw_s = None if raw_tt is None or str(raw_tt).strip() == "" else str(raw_tt).strip().upper()
            expected_norm = None if raw_s is None else TRAIN_TYPE_NORMALIZATION_MAP.get(raw_s, raw_s)
            actual_norm = None if norm_tt is None or str(norm_tt).strip() == "" else str(norm_tt).strip()
            if expected_norm != actual_norm:
                raise CohortContractError(
                    f"train_type_normalized disagreement: raw={raw_tt!r}, expected={expected_norm!r}, actual={norm_tt!r}"
                )

        # Check cross-split physical journey overlap & multi-date train_no behavior.
        cross_split_overlap = int(
            con.execute(
                """
                SELECT COUNT(*) FROM (
                    SELECT journey_id
                    FROM permitted_all
                    GROUP BY journey_id
                    HAVING COUNT(DISTINCT original_split) > 1
                )
                """
            ).fetchone()[0]
        )
        if cross_split_overlap > 0:
            raise CohortContractError(
                f"Leakage detected: {cross_split_overlap} physical journey(s) appear in multiple original splits!"
            )

        multi_date_trains, max_journeys_per_train = [
            int(x)
            for x in con.execute(
                """
                SELECT
                    SUM(CASE WHEN n_j > 1 THEN 1 ELSE 0 END),
                    COALESCE(MAX(n_j), 0)
                FROM (
                    SELECT train_no, COUNT(DISTINCT journey_id) AS n_j
                    FROM permitted_all
                    GROUP BY train_no
                )
                """
            ).fetchone()
        ]

        # Compute whole-journey bounds BEFORE any row filtering.
        con.execute(
            """
            CREATE TEMP TABLE journey_bounds AS
            SELECT
                journey_id,
                CAST(sample_id // 1000000 AS BIGINT) AS journey_key,
                MIN(train_no) AS train_no,
                MIN(journey_date) AS journey_date,
                MIN(original_split) AS original_split,
                COUNT(*) AS n_pairs,
                MIN(prediction_timestamp_ist) AS journey_min_pred_ist,
                MAX(destination_reported_at_ist) AS journey_max_dest_rep_ist
            FROM permitted_all
            GROUP BY journey_id, CAST(sample_id // 1000000 AS BIGINT)
            """
        )

        # Verify lo < hi on every whole journey (impossible chronology check at journey level).
        bad_j_bounds = int(
            con.execute(
                "SELECT COUNT(*) FROM journey_bounds WHERE NOT (journey_min_pred_ist < journey_max_dest_rep_ist)"
            ).fetchone()[0]
        )
        if bad_j_bounds > 0:
            raise CohortContractError(
                f"{bad_j_bounds} journey(s) have impossible whole-journey bounds (lo >= hi)"
            )

        # Per-split summary and production expectation check.
        split_stats: dict[str, dict[str, Any]] = {}
        for sp in PERMITTED_SPLITS:
            row = con.execute(
                f"""
                SELECT
                    COUNT(*) AS rows,
                    COUNT(DISTINCT journey_id) AS journeys,
                    COUNT(DISTINCT train_no) AS trains,
                    MIN(prediction_timestamp_ist) AS min_pred,
                    MAX(prediction_timestamp_ist) AS max_pred,
                    MIN(destination_reported_at_ist) AS min_dest_rep,
                    MAX(destination_reported_at_ist) AS max_dest_rep,
                    MIN(journey_date) AS min_jdate,
                    MAX(journey_date) AS max_jdate
                FROM permitted_all
                WHERE original_split = {_sql_quote(sp)}
                """
            ).fetchone()
            sp_rows, sp_journeys, sp_trains = int(row[0]), int(row[1]), int(row[2])
            split_stats[sp] = {
                "partitions": len(inventory[sp]),
                "rows": sp_rows,
                "journeys": sp_journeys,
                "trains": sp_trains,
                "min_prediction_timestamp_ist": row[3].isoformat() if row[3] is not None else None,
                "max_prediction_timestamp_ist": row[4].isoformat() if row[4] is not None else None,
                "min_destination_reported_at_ist": row[5].isoformat() if row[5] is not None else None,
                "max_destination_reported_at_ist": row[6].isoformat() if row[6] is not None else None,
                "min_journey_date": row[7],
                "max_journey_date": row[8],
            }
            if cfg.verify_production_expectations and not cfg.fixture_mode:
                exp = EXPECTED_SPLIT_POPULATION[sp]
                if (
                    sp_rows != exp["pairs"]
                    or sp_journeys != exp["journeys"]
                    or len(inventory[sp]) != exp["partitions"]
                ):
                    raise CohortContractError(
                        f"Split '{sp}' population mismatch: got pairs={sp_rows}, journeys={sp_journeys}, "
                        f"partitions={len(inventory[sp])}; expected {dict(exp)}"
                    )

        # Construct full deterministic fold index table sorted ascending by sample_id.
        flag_exprs: list[str] = []
        reason_exprs: list[str] = []
        for w in COHORT_WINDOWS:
            f_sql, r_sql = _classify_window_sql(
                "jb.journey_min_pred_ist",
                "jb.journey_max_dest_rep_ist",
                w.start_ist,
                w.end_exclusive_ist,
            )
            flag_exprs.append(f"{f_sql} AS {w.name}")
            reason_exprs.append(f"{r_sql} AS {w.name}_reason")

        con.execute(
            f"""
            CREATE TEMP TABLE index_full AS
            SELECT
                CAST(p.sample_id AS BIGINT) AS sample_id,
                CAST(p.journey_id AS VARCHAR) AS journey_id,
                CAST(p.sample_id // 1000000 AS BIGINT) AS journey_key,
                CAST(p.sample_id // 1000 AS BIGINT) AS trigger_key,
                CAST((p.sample_id // 1000000) * 1000 + (p.sample_id % 1000) AS BIGINT) AS destination_event_key,
                CAST(p.train_no AS VARCHAR) AS train_no,
                CAST(p.journey_date AS VARCHAR) AS journey_date,
                CAST(p.original_split AS VARCHAR) AS original_split,
                CAST(p.source_partition AS VARCHAR) AS source_partition,
                p.prediction_timestamp_ist,
                p.destination_reported_at_ist,
                jb.journey_min_pred_ist,
                jb.journey_max_dest_rep_ist,
                {", ".join(flag_exprs)},
                {", ".join(reason_exprs)}
            FROM permitted_all p
            INNER JOIN journey_bounds jb
                ON p.journey_id = jb.journey_id
            ORDER BY p.sample_id ASC
            """
        )
        _track_rss()

        # Export index_full to staged Arrow-exact ZSTD Parquet.
        staged_index_path = staging_dir / "index.parquet"
        raw_duck_parquet = staging_dir / "_duck_index_raw.parquet"
        con.execute(
            f"""
            COPY (
                SELECT {", ".join(INDEX_COLUMNS)}
                FROM index_full
                ORDER BY sample_id ASC
            ) TO {_sql_quote(raw_duck_parquet.as_posix())}
            (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 250000)
            """
        )
        # Re-cast Arrow metadata strictly to INDEX_ARROW_SCHEMA (non-nullable fields, exact tz=Asia/Kolkata)
        # streaming row-group by row-group to keep memory bounded.
        pf_raw = pq.ParquetFile(raw_duck_parquet)
        try:
            with pq.ParquetWriter(
                staged_index_path,
                INDEX_ARROW_SCHEMA,
                compression="zstd",
                compression_level=5,
            ) as writer:
                for rg_idx in range(pf_raw.num_row_groups):
                    rg_tbl = pf_raw.read_row_group(rg_idx)
                    cast_cols: list[pa.Array] = []
                    for field in INDEX_ARROW_SCHEMA:
                        col = rg_tbl[field.name]
                        if col.null_count != 0:
                            raise CohortContractError(
                                f"Null encountered in index column {field.name!r} row group {rg_idx}"
                            )
                        cast_cols.append(col.cast(field.type))
                    writer.write_table(pa.Table.from_arrays(cast_cols, schema=INDEX_ARROW_SCHEMA))
        finally:
            pf_raw.close()
        raw_duck_parquet.unlink()
        _track_rss()

        # Compute per-cohort metrics, membership hashes (sorted int64 LE), exclusion breakdowns, and daily counts.
        cohort_stats: dict[str, dict[str, Any]] = {}
        daily_counts: dict[str, list[dict[str, Any]]] = {}

        for w in COHORT_WINDOWS:
            cname = w.name
            c_row = con.execute(
                f"""
                SELECT
                    COUNT(*) AS rows,
                    COUNT(DISTINCT journey_id) AS journeys,
                    COUNT(DISTINCT train_no) AS trains,
                    MIN(prediction_timestamp_ist) AS min_pred,
                    MAX(prediction_timestamp_ist) AS max_pred,
                    MIN(destination_reported_at_ist) AS min_dest_rep,
                    MAX(destination_reported_at_ist) AS max_dest_rep
                FROM index_full
                WHERE {cname}
                """
            ).fetchone()

            # Split breakdown
            sb_rows = con.execute(
                f"""
                SELECT original_split, COUNT(*) AS rows, COUNT(DISTINCT journey_id) AS journeys
                FROM index_full
                WHERE {cname}
                GROUP BY original_split
                """
            ).fetchall()
            sb_map = {
                sp: {"rows": 0, "journeys": 0} for sp in PERMITTED_SPLITS
            }
            for sp, r_cnt, j_cnt in sb_rows:
                sb_map[str(sp)] = {"rows": int(r_cnt), "journeys": int(j_cnt)}

            # Exclusion reason breakdown
            reason_rows = con.execute(
                f"""
                SELECT {cname}_reason, COUNT(*) AS rows, COUNT(DISTINCT journey_id) AS journeys
                FROM index_full
                GROUP BY {cname}_reason
                ORDER BY {cname}_reason
                """
            ).fetchall()
            reason_map = {
                str(r[0]): {"rows": int(r[1]), "journeys": int(r[2])} for r in reason_rows
            }

            # Deterministic membership hashes (sorted int64 little-endian sample_ids & journey_keys, plus UTF-8 journey_ids).
            sid_arrow = con.sql(
                f"SELECT sample_id FROM index_full WHERE {cname} ORDER BY sample_id ASC"
            ).to_arrow_table()
            sid_arr = sid_arrow["sample_id"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
            sid_sha = sha256_int64_le(sid_arr)

            jk_arrow = con.sql(
                f"SELECT DISTINCT journey_key, journey_id FROM index_full WHERE {cname} ORDER BY journey_key ASC"
            ).to_arrow_table()
            jk_arr = jk_arrow["journey_key"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
            jk_sha = sha256_int64_le(jk_arr)
            jid_sha = sha256_string_set(jk_arrow["journey_id"].to_pylist())

            cohort_stats[cname] = {
                "window_start_ist": w.start_ist,
                "window_end_exclusive_ist": w.end_exclusive_ist,
                "calendar_days": w.calendar_days,
                "description": w.description,
                "rows": int(c_row[0]),
                "journeys": int(c_row[1]),
                "trains": int(c_row[2]),
                "min_prediction_timestamp_ist": c_row[3].isoformat() if c_row[3] is not None else None,
                "max_prediction_timestamp_ist": c_row[4].isoformat() if c_row[4] is not None else None,
                "min_destination_reported_at_ist": c_row[5].isoformat() if c_row[5] is not None else None,
                "max_destination_reported_at_ist": c_row[6].isoformat() if c_row[6] is not None else None,
                "sample_id_sha256": sid_sha,
                "journey_key_sha256": jk_sha,
                "journey_id_sha256": jid_sha,
                "original_split_breakdown": sb_map,
                "membership_and_exclusion_reasons": reason_map,
            }

            # Daily counts by trigger date (Asia/Kolkata).
            day_rows = con.execute(
                f"""
                SELECT
                    strftime(prediction_timestamp_ist, '%Y-%m-%d') AS trigger_date_ist,
                    COUNT(*) AS rows,
                    COUNT(DISTINCT journey_id) AS journeys
                FROM index_full
                WHERE {cname}
                GROUP BY 1
                ORDER BY 1 ASC
                """
            ).fetchall()
            daily_counts[cname] = [
                {"trigger_date_ist": str(d[0]), "rows": int(d[1]), "journeys": int(d[2])}
                for d in day_rows
            ]

        # Enforce expected replay score counts in production mode.
        if cfg.verify_production_expectations and not cfg.fixture_mode:
            for sc_name in ("f1_score", "f2_score"):
                exp = EXPECTED_REPLAY_SCORE_COUNTS[sc_name]
                got = cohort_stats[sc_name]
                if got["rows"] != exp["pairs"] or got["journeys"] != exp["journeys"]:
                    raise CohortContractError(
                        f"Cohort {sc_name} mismatch: got pairs={got['rows']}, journeys={got['journeys']}; "
                        f"expected pairs={exp['pairs']}, journeys={exp['journeys']}"
                    )

        # Check f1_train exact identity vs original_split == 'train'.
        f1_vs_orig_diff = int(
            con.execute(
                "SELECT COUNT(*) FROM index_full WHERE f1_train != (original_split = 'train')"
            ).fetchone()[0]
        )
        if cfg.verify_production_expectations and not cfg.fixture_mode and f1_vs_orig_diff != 0:
            raise CohortContractError(
                f"f1_train disagrees with original_split='train' on {f1_vs_orig_diff} row(s)"
            )

        # Boundary-crossing breakdown at every key midnight cutoff.
        cutoffs = [
            ("2025-12-01T00:00:00+05:30", "Start of V2.2 December window (no November data)"),
            ("2025-12-07T00:00:00+05:30", "Start of F2 training window [Dec 7, Jan 8)"),
            ("2025-12-15T00:00:00+05:30", "Start of FINAL training window [Dec 15, Jan 16)"),
            ("2026-01-01T00:00:00+05:30", "V2.2 train/validation cutoff (quarantined in original release)"),
            ("2026-01-08T00:00:00+05:30", "F1/F2 replay cutoff (excluded from F1score, F2train, F2score; internal to FINAL)"),
            ("2026-01-16T00:00:00+05:30", "V2.2 validation/test cutoff (quarantined in original release)"),
        ]
        boundary_crossings: list[dict[str, Any]] = []
        for cutoff_ist, note in cutoffs:
            bc = con.execute(
                f"""
                SELECT COUNT(*), COALESCE(SUM(n_pairs), 0)
                FROM journey_bounds
                WHERE journey_min_pred_ist < TIMESTAMPTZ {_sql_quote(cutoff_ist)}
                  AND journey_max_dest_rep_ist >= TIMESTAMPTZ {_sql_quote(cutoff_ist)}
                """
            ).fetchone()
            boundary_crossings.append(
                {
                    "cutoff_ist": cutoff_ist,
                    "journeys": int(bc[0]),
                    "pairs": int(bc[1]),
                    "note": note,
                }
            )

        # Reconcile H6 comparison.parquet membership by sample_id.
        h6_reconciliation = (
            _reconcile_h6_membership(con, cfg)
            if not cfg.fixture_mode
            else {"available": False, "fixture_mode": True}
        )
    except BaseException:
        con.close()
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise
    else:
        con.close()

    # Independently reload and verify staged index.parquet before publishing anything.
    staged_verification = _verify_staged_index_parquet(
        staged_index_path,
        expected_total_rows=total_rows,
        expected_cohorts=cohort_stats,
    )
    _track_rss()

    # Prepare source_manifest.json (relative paths only — no machine-local absolute paths).
    source_manifest = {
        "contract_version": CONTRACT_VERSION,
        "release": RELEASE_NAME,
        "run_id": run_id,
        "generated_at_utc": utc_now_iso(),
        "permitted_splits": list(PERMITTED_SPLITS),
        "forbidden_splits_untouched": ["test", "boundary_quarantine"],
        "v22_release_root_rel": relative_posix(cfg.v22_release_root, cfg.repo_root),
        "splits": {
            sp: [
                {
                    "filename": e["filename"],
                    "rows": e["rows"],
                    "context_path": e["context_path"],
                    "targets_path": e["targets_path"],
                    "context_sha256": e["context_sha256"],
                    "targets_sha256": e["targets_sha256"],
                    "context_bytes": e["context_bytes"],
                    "targets_bytes": e["targets_bytes"],
                }
                for e in inventory[sp]
            ]
            for sp in PERMITTED_SPLITS
        },
        "original_immutable_artifacts": original_hashes,
    }
    staged_source_manifest = staging_dir / "source_manifest.json"
    staged_source_manifest.write_bytes(canonical_json_bytes(source_manifest))

    # Build comprehensive cohort_stats.json
    elapsed_sec = round(time.perf_counter() - t0, 3)
    peak_rss_mb = round(peak_rss_bytes / (1024 * 1024), 2)

    stats_payload: dict[str, Any] = {
        "contract_version": CONTRACT_VERSION,
        "role": ROLE,
        "stage": STAGE,
        "run_id": run_id,
        "generated_at_utc": utc_now_iso(),
        "release": RELEASE_NAME,
        "fixture_mode": cfg.fixture_mode,
        "environment": env_meta,
        "policy_and_buckets": policy_check,
        "partition_reconciliation": part_reconciliation,
        "split_join_audit": split_join_audit,
        "splits": split_stats,
        "integrity_audit": {
            "total_rows": total_rows,
            "distinct_sample_ids": int(distinct_sample_ids),
            "distinct_journey_ids": int(distinct_journey_ids),
            "distinct_journey_keys": int(distinct_journey_keys),
            "distinct_trigger_ids": int(distinct_trigger_ids),
            "distinct_destination_event_ids": int(distinct_dest_ids),
            "distinct_trains": int(distinct_trains),
            "trains_with_multiple_journeys": multi_date_trains,
            "max_journeys_per_train": max_journeys_per_train,
            "id_bijection_verified": True,
            "physical_journey_key_definition": "train_no || '|' || journey_date (bijective with int64 journey_key = sample_id // 1_000_000)",
            "cross_split_journey_overlap": cross_split_overlap,
            "chronology_violations": int(chronology_violations),
            "missing_timestamps": int(missing_timestamps),
            "max_target_change_abs_diff": float(max_target_change_diff) if max_target_change_diff is not None else 0.0,
            "predictor_null_or_blank_counts": {
                "train_no": int(bad_train_no),
                "train_type_normalized": int(null_train_type_norm),
                "current_station_code": int(null_curr_stn),
                "destination_station_code": int(null_dest_stn),
                "current_delay_min": int(bad_current_delay),
                "scheduled_segment_duration_min": int(bad_duration),
                "current_zone": int(null_curr_zone),
                "destination_zone": int(null_dest_zone),
            },
            "f1_train_diff_vs_original_train_split_rows": f1_vs_orig_diff,
        },
        "cohorts": cohort_stats,
        "boundary_crossings": boundary_crossings,
        "daily_counts": daily_counts,
        "h6_reconciliation": h6_reconciliation,
        "staged_index_verification": staged_verification,
        "runtime": {
            "elapsed_seconds": elapsed_sec,
            "peak_rss_mb": peak_rss_mb,
            "duckdb_memory_limit": cfg.memory_limit,
            "duckdb_threads": cfg.threads,
        },
    }
    staged_stats_path = staging_dir / "cohort_stats.json"
    staged_stats_path.write_bytes(canonical_json_bytes(stats_payload))

    # Build final COHORTS.ready.json payload (report.md references ready metadata, so construct ready after hashes).
    index_sha = sha256_file(staged_index_path)
    source_manifest_sha = sha256_file(staged_source_manifest)
    stats_sha = sha256_file(staged_stats_path)

    repro_commands = [
        "py -3.14 -m unittest discover -s models/experiments/h4_dec15_jan15_v1/A/tests -v",
        "py -3.14 -m models.experiments.h4_dec15_jan15_v1.A.run",
    ]

    dest_index = cfg.output_dir / "index.parquet"
    dest_source_manifest = cfg.output_dir / "source_manifest.json"
    dest_stats = cfg.output_dir / "cohort_stats.json"
    dest_report = cfg.output_dir / "cohort_report.md"

    ready_payload: dict[str, Any] = {
        "status": "PASS",
        "contract_version": CONTRACT_VERSION,
        "role": ROLE,
        "stage": STAGE,
        "run_id": run_id,
        "generated_at_utc": utc_now_iso(),
        "release": RELEASE_NAME,
        "fixture_mode": cfg.fixture_mode,
        "permitted_splits": list(PERMITTED_SPLITS),
        "forbidden_splits_untouched": ["test", "boundary_quarantine"],
        "repo": {
            "root": env_meta["repo_root"],
            "git_head": env_meta["git_head"],
            "initial_dirty_paths": env_meta["initial_dirty_paths"],
        },
        "upstream_hashes": {
            "source_manifest_sha256": source_manifest_sha,
            "original_immutable_artifacts": original_hashes,
        },
        "index_path": relative_posix(dest_index, cfg.repo_root),
        "index_sha256": index_sha,
        "source_manifest_path": relative_posix(dest_source_manifest, cfg.repo_root),
        "source_manifest_sha256": source_manifest_sha,
        "outputs": {
            "index.parquet": {
                "path": relative_posix(dest_index, cfg.repo_root),
                "sha256": index_sha,
                "size_bytes": int(staged_index_path.stat().st_size),
            },
            "source_manifest.json": {
                "path": relative_posix(dest_source_manifest, cfg.repo_root),
                "sha256": source_manifest_sha,
                "size_bytes": int(staged_source_manifest.stat().st_size),
            },
            "cohort_stats.json": {
                "path": relative_posix(dest_stats, cfg.repo_root),
                "sha256": stats_sha,
                "size_bytes": int(staged_stats_path.stat().st_size),
            },
        },
        "schema": {
            "index_parquet": schema_to_list(INDEX_ARROW_SCHEMA),
            "h4_features_projection": schema_to_list(H4_FEATURE_ARROW_SCHEMA),
            "labels_projection": schema_to_list(LABEL_ARROW_SCHEMA),
            "physical_journey_id_mapping": {
                "string_column": "journey_id",
                "int64_column": "journey_key",
                "formula": "journey_key = sample_id // 1_000_000 <-> journey_id = train_no || '|' || journey_date",
                "bijection_verified": True,
            },
        },
        "splits": split_stats,
        "cohorts": cohort_stats,
        "fold_leakage_checks": {
            "cross_split_journey_overlap": cross_split_overlap,
            "chronology_violations": int(chronology_violations),
            "f1_train_matches_original_h4_manifest": (
                f1_vs_orig_diff == 0 and bool(part_reconciliation.get("h4_manifest_reconciled", True))
            ),
            "h6_membership_reconciled": bool(h6_reconciliation.get("reconciled", False)),
            "staged_reload_causality": staged_verification["fold_causality_verified"],
        },
        "adapter": {
            "module": "models.experiments.h4_dec15_jan15_v1.A.adapter",
            "factory": "load_cohort_adapter",
            "class": "CohortAdapter",
            "methods": [
                "verify_ready",
                "get_cohort_metadata",
                "get_index",
                "get_physical_journey_mapping",
                "build_projected_feature_sql",
                "build_projected_label_sql",
                "iter_features_batches",
                "iter_labels_batches",
                "iter_aligned_batches",
            ],
        },
        "versions": env_meta["versions"],
        "runtime": {
            "elapsed_seconds": elapsed_sec,
            "peak_rss_mb": peak_rss_mb,
            "available_ram_mb_start": env_meta["resources_start"]["available_ram_mb"],
            "free_disk_gb_start": env_meta["resources_start"]["free_disk_gb"],
        },
        "reproduction_commands": repro_commands,
    }

    report_md = _render_report_md(stats_payload, ready_payload)
    staged_report_path = staging_dir / "cohort_report.md"
    staged_report_path.write_text(report_md, encoding="utf-8")
    report_sha = sha256_file(staged_report_path)

    ready_payload["outputs"]["cohort_report.md"] = {
        "path": relative_posix(dest_report, cfg.repo_root),
        "sha256": report_sha,
        "size_bytes": int(staged_report_path.stat().st_size),
    }

    # Publish all data/report outputs atomically first; write COHORTS.ready.json STRICTLY LAST.
    try:
        os.replace(staged_index_path, dest_index)
        os.replace(staged_source_manifest, dest_source_manifest)
        os.replace(staged_stats_path, dest_stats)
        os.replace(staged_report_path, dest_report)

        # Post-publish SHA-256 verification before releasing PASS marker.
        for fname, meta in ready_payload["outputs"].items():
            published_p = cfg.output_dir / fname
            if not published_p.is_file() or sha256_file(published_p) != meta["sha256"]:
                raise CohortContractError(f"Post-publish hash verification failed for {published_p}")

        atomic_write_bytes(ready_path, canonical_json_bytes(ready_payload))
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)

    return {
        "reused_existing": False,
        "ready_path": str(ready_path),
        "ready": ready_payload,
        "stats": stats_payload,
    }
