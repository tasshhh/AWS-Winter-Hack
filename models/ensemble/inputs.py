"""Input loading, strict preflight integrity validation, and optional safe enrichment.

Consumes the existing frozen Stage 3C comparison artifact:
    models/gradient_boosting/local/evaluation/g1_g4_v1/comparison.parquet
along with its evaluation manifest, leaderboard, and Stage 3B/3C provenance manifests.

Never accesses, lists, globs, reads, or touches `test`, `boundary_quarantine`, or `train`
data partitions. Never silently drops malformed or missing records.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from models.ensemble.config import (
    ALLOWED_SPLIT,
    BENCHMARK_REFERENCES,
    BENCHMARK_TOLERANCE,
    COMPARISON_REQUIRED_COLUMNS,
    CONTRACT_VERSION,
    EXPECTED_G1_EXPERIMENT,
    EXPECTED_G1_RUN_ID,
    EXPECTED_G4_EXPERIMENT,
    EXPECTED_G4_RUN_ID,
    EXPECTED_H4_CONFIG_ID,
    EXPECTED_H4_K,
    EXPECTED_H4_MIN_SUPPORT,
    EXPECTED_H4_VARIANT,
    FORBIDDEN_SPLITS,
    HISTORICAL_SERVICE_EXPECTATIONS,
    IDENTITY_TOLERANCE,
    LEADERBOARD_TOLERANCE,
    MODEL_COLUMN_MAP,
    RELEASE_NAME,
    STAGE3B_DELAY_EDGES,
    EnsembleConfig,
    is_valid_sha256,
)
from models.ensemble.metrics import (
    GroupIndex,
    build_group_index,
    compute_full_metrics,
    sha256_file,
)


class InputIntegrityError(ValueError):
    """Raised when any required manifest, hash, schema, alignment, or metric check fails."""


def _assert_path_not_forbidden(path: Path) -> None:
    parts_lower = {p.lower() for p in path.parts}
    for forbidden in FORBIDDEN_SPLITS:
        if forbidden in parts_lower:
            raise InputIntegrityError(
                f"Forbidden split segment {forbidden!r} encountered in path: {path}"
            )


def _load_json_strict(path: Path, *, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise InputIntegrityError(f"Missing required {label}: {path}")

    def _reject_nonfinite(token: str) -> Any:
        raise InputIntegrityError(f"Non-finite JSON token {token!r} in {label}: {path}")

    try:
        payload = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite)
    except InputIntegrityError:
        raise
    except Exception as exc:
        raise InputIntegrityError(f"Invalid JSON in {label} ({path}): {exc}") from exc
    if not isinstance(payload, dict):
        raise InputIntegrityError(f"{label} ({path}) must be a JSON object")
    return payload


@dataclass
class LoadedInputs:
    """Validated dataset, precomputed group index, optional enrichment, and audit record."""

    df: pd.DataFrame
    group_index: GroupIndex
    audit: dict[str, Any]
    enrichment_status: dict[str, Any]
    temporal_columns_available: bool
    train_categories: dict[str, str] | None


def _verify_eval_manifest(
    eval_manifest: Mapping[str, Any],
    *,
    config: EnsembleConfig,
    comparison_path: Path,
) -> dict[str, Any]:
    """Verify Stage 3C comparison manifest identity, completion status, hashes, and H4/G1/G4 provenance."""
    if eval_manifest.get("contract_version") != CONTRACT_VERSION:
        raise InputIntegrityError(
            f"Evaluation manifest contract_version={eval_manifest.get('contract_version')!r}; "
            f"expected {CONTRACT_VERSION!r}"
        )
    if eval_manifest.get("status") != "complete":
        raise InputIntegrityError(
            f"Evaluation manifest status={eval_manifest.get('status')!r}; expected 'complete'. "
            "Refusing to consume an incomplete Stage 3C evaluation."
        )
    if eval_manifest.get("release") != RELEASE_NAME:
        raise InputIntegrityError(
            f"Evaluation manifest release={eval_manifest.get('release')!r}; expected {RELEASE_NAME!r}"
        )
    if eval_manifest.get("split") != ALLOWED_SPLIT:
        raise InputIntegrityError(
            f"Evaluation manifest split={eval_manifest.get('split')!r}; expected {ALLOWED_SPLIT!r}"
        )

    data_id = eval_manifest.get("data_id")
    if not is_valid_sha256(data_id):
        raise InputIntegrityError(f"Evaluation manifest data_id is not a valid SHA-256: {data_id!r}")
    if config.verify_expected_hashes and config.expected_data_id is not None:
        if data_id != config.expected_data_id:
            raise InputIntegrityError(
                f"Evaluation manifest data_id={data_id!r} != expected {config.expected_data_id!r}"
            )

    # Verify H4 identity in evaluation manifest (strictly H4_s1_k10, never default s3).
    h4_ident = eval_manifest.get("selected_h4_identity")
    if not isinstance(h4_ident, Mapping):
        raise InputIntegrityError("Evaluation manifest missing 'selected_h4_identity'")
    sel_cfg = h4_ident.get("selected_config")
    if not isinstance(sel_cfg, Mapping):
        raise InputIntegrityError("Evaluation manifest missing 'selected_h4_identity.selected_config'")

    if sel_cfg.get("config_id") != EXPECTED_H4_CONFIG_ID:
        raise InputIntegrityError(
            f"Wrong H4 configuration in evaluation manifest: config_id={sel_cfg.get('config_id')!r}; "
            f"expected {EXPECTED_H4_CONFIG_ID!r} (do not use default support-3 H4)."
        )
    if sel_cfg.get("variant") != EXPECTED_H4_VARIANT:
        raise InputIntegrityError(
            f"Wrong H4 variant: {sel_cfg.get('variant')!r}; expected {EXPECTED_H4_VARIANT!r}"
        )
    if sel_cfg.get("min_support") != EXPECTED_H4_MIN_SUPPORT or not math.isclose(
        float(sel_cfg.get("k", -1.0)), EXPECTED_H4_K, rel_tol=0.0, abs_tol=1e-12
    ):
        raise InputIntegrityError(
            f"Wrong H4 hyperparameters: min_support={sel_cfg.get('min_support')!r}, k={sel_cfg.get('k')!r}; "
            f"expected min_support={EXPECTED_H4_MIN_SUPPORT}, k={EXPECTED_H4_K}"
        )
    h4_sha = sel_cfg.get("model_manifest_sha256")
    if not is_valid_sha256(h4_sha):
        raise InputIntegrityError(f"Invalid H4 model_manifest_sha256: {h4_sha!r}")
    if config.verify_expected_hashes and config.expected_h4_model_sha256 is not None:
        if h4_sha != config.expected_h4_model_sha256:
            raise InputIntegrityError(
                f"H4 model_manifest_sha256={h4_sha!r} != expected {config.expected_h4_model_sha256!r}"
            )

    # Verify G1 and G4 run inventory.
    run_inv = eval_manifest.get("run_inventory")
    if not isinstance(run_inv, list):
        raise InputIntegrityError("Evaluation manifest missing 'run_inventory' list")
    runs_by_id = {str(r.get("run_id")): r for r in run_inv if isinstance(r, Mapping)}
    for req_run, req_exp, exp_m_sha, exp_p_sha in (
        (
            EXPECTED_G1_RUN_ID,
            EXPECTED_G1_EXPERIMENT,
            config.expected_g1_model_sha256,
            config.expected_g1_prediction_sha256,
        ),
        (
            EXPECTED_G4_RUN_ID,
            EXPECTED_G4_EXPERIMENT,
            config.expected_g4_model_sha256,
            config.expected_g4_prediction_sha256,
        ),
    ):
        if req_run not in runs_by_id:
            raise InputIntegrityError(
                f"Evaluation manifest run_inventory missing required run {req_run!r}"
            )
        rec = runs_by_id[req_run]
        if rec.get("experiment") != req_exp:
            raise InputIntegrityError(
                f"Run {req_run!r} experiment={rec.get('experiment')!r}; expected {req_exp!r}"
            )
        if rec.get("data_id") != data_id:
            raise InputIntegrityError(
                f"Run {req_run!r} data_id={rec.get('data_id')!r} != manifest data_id={data_id!r}"
            )
        m_sha = rec.get("model_sha256")
        p_sha = rec.get("prediction_sha256")
        if not is_valid_sha256(m_sha) or not is_valid_sha256(p_sha):
            raise InputIntegrityError(
                f"Run {req_run!r} has invalid SHA-256 digest(s): model={m_sha!r}, pred={p_sha!r}"
            )
        if config.verify_expected_hashes:
            if exp_m_sha is not None and m_sha != exp_m_sha:
                raise InputIntegrityError(
                    f"Run {req_run!r} model_sha256={m_sha!r} != expected {exp_m_sha!r}"
                )
            if exp_p_sha is not None and p_sha != exp_p_sha:
                raise InputIntegrityError(
                    f"Run {req_run!r} prediction_sha256={p_sha!r} != expected {exp_p_sha!r}"
                )

    # Verify comparison.parquet SHA-256 against manifest output_hashes (and optional strict override).
    actual_comp_sha = sha256_file(comparison_path)
    out_hashes = eval_manifest.get("output_hashes")
    manifest_comp_sha = (
        out_hashes.get("comparison.parquet") if isinstance(out_hashes, Mapping) else None
    )
    if manifest_comp_sha is None:
        checks = eval_manifest.get("checks")
        if isinstance(checks, Mapping) and isinstance(checks.get("comparison_parquet"), Mapping):
            manifest_comp_sha = checks["comparison_parquet"].get("sha256")
    if not is_valid_sha256(manifest_comp_sha):
        raise InputIntegrityError(
            f"Evaluation manifest missing valid SHA-256 for comparison.parquet: {manifest_comp_sha!r}"
        )
    if actual_comp_sha != manifest_comp_sha:
        raise InputIntegrityError(
            f"comparison.parquet SHA-256 mismatch: file={actual_comp_sha} != manifest={manifest_comp_sha}. "
            "The comparison artifact may be corrupted or modified."
        )
    if config.verify_expected_hashes and config.expected_comparison_sha256 is not None:
        if actual_comp_sha != config.expected_comparison_sha256:
            raise InputIntegrityError(
                f"comparison.parquet SHA-256={actual_comp_sha} != expected {config.expected_comparison_sha256}"
            )

    return {
        "contract_version": eval_manifest.get("contract_version"),
        "release": eval_manifest.get("release"),
        "comparison_id": eval_manifest.get("comparison_id"),
        "status": eval_manifest.get("status"),
        "split": eval_manifest.get("split"),
        "data_id": data_id,
        "comparison_parquet_sha256": actual_comp_sha,
        "h4_config_id": sel_cfg.get("config_id"),
        "h4_model_manifest_sha256": h4_sha,
        "runs": {
            EXPECTED_G1_RUN_ID: {
                "experiment": runs_by_id[EXPECTED_G1_RUN_ID].get("experiment"),
                "weight_mode": runs_by_id[EXPECTED_G1_RUN_ID].get("weight_mode"),
                "model_sha256": runs_by_id[EXPECTED_G1_RUN_ID].get("model_sha256"),
                "prediction_sha256": runs_by_id[EXPECTED_G1_RUN_ID].get("prediction_sha256"),
            },
            EXPECTED_G4_RUN_ID: {
                "experiment": runs_by_id[EXPECTED_G4_RUN_ID].get("experiment"),
                "weight_mode": runs_by_id[EXPECTED_G4_RUN_ID].get("weight_mode"),
                "model_sha256": runs_by_id[EXPECTED_G4_RUN_ID].get("model_sha256"),
                "prediction_sha256": runs_by_id[EXPECTED_G4_RUN_ID].get("prediction_sha256"),
            },
        },
    }


def _verify_auxiliary_manifests(
    config: EnsembleConfig,
    manifest_summary: Mapping[str, Any],
) -> dict[str, Any]:
    """Cross-check Stage 3B selected_config.json and Stage 3C training/inference manifests if present."""
    checks: dict[str, Any] = {}

    # 1. Stage 3B selected_config.json
    sel_path = Path(config.historical_root) / "results" / "selected_config.json"
    if sel_path.is_file():
        sel = _load_json_strict(sel_path, label="Stage 3B selected_config.json")
        selected = sel.get("selected", {})
        if selected.get("config_id") != EXPECTED_H4_CONFIG_ID:
            raise InputIntegrityError(
                f"Stage 3B selected_config.json config_id={selected.get('config_id')!r} != {EXPECTED_H4_CONFIG_ID!r}"
            )
        if sel.get("model_manifest_sha256") != manifest_summary["h4_model_manifest_sha256"]:
            raise InputIntegrityError(
                f"Stage 3B selected_config.json model_manifest_sha256={sel.get('model_manifest_sha256')!r} "
                f"!= evaluation manifest {manifest_summary['h4_model_manifest_sha256']!r}"
            )
        checks["stage3b_selected_config"] = {
            "checked": True,
            "path": str(sel_path),
            "config_id": selected.get("config_id"),
            "model_manifest_sha256": sel.get("model_manifest_sha256"),
        }
    else:
        checks["stage3b_selected_config"] = {"checked": False, "reason": f"Not present at {sel_path}"}

    # 2. Frozen H4 model manifest file hash (if local artifacts/v1/manifest.json exists)
    h4_manifest_path = Path(config.historical_root) / "artifacts" / "v1" / "manifest.json"
    if h4_manifest_path.is_file():
        actual_h4_sha = sha256_file(h4_manifest_path)
        if actual_h4_sha != manifest_summary["h4_model_manifest_sha256"]:
            raise InputIntegrityError(
                f"Frozen H4 artifacts/v1/manifest.json SHA-256={actual_h4_sha} "
                f"!= expected {manifest_summary['h4_model_manifest_sha256']}"
            )
        checks["h4_model_manifest_file"] = {
            "checked": True,
            "path": str(h4_manifest_path),
            "sha256": actual_h4_sha,
        }
    else:
        checks["h4_model_manifest_file"] = {"checked": False, "reason": f"Not present at {h4_manifest_path}"}

    # 3. Stage 3C G1 and G4 training + inference manifests (if local gb_local_root exists)
    gb_root = Path(config.gb_local_root)
    for run_id in (EXPECTED_G1_RUN_ID, EXPECTED_G4_RUN_ID):
        exp_info = manifest_summary["runs"][run_id]
        t_path = gb_root / "training" / run_id / "manifest.json"
        i_path = gb_root / "inference" / run_id / "manifest.json"
        if t_path.is_file():
            tm = _load_json_strict(t_path, label=f"training manifest ({run_id})")
            if tm.get("status") != "complete":
                raise InputIntegrityError(f"Training manifest {t_path} status={tm.get('status')!r} != 'complete'")
            if tm.get("model_sha256") != exp_info["model_sha256"]:
                raise InputIntegrityError(
                    f"Training manifest {run_id} model_sha256={tm.get('model_sha256')!r} "
                    f"!= eval manifest {exp_info['model_sha256']!r}"
                )
            if tm.get("data_id") != manifest_summary["data_id"]:
                raise InputIntegrityError(
                    f"Training manifest {run_id} data_id={tm.get('data_id')!r} != {manifest_summary['data_id']!r}"
                )
            checks[f"training_manifest_{run_id}"] = {"checked": True, "path": str(t_path)}
        else:
            checks[f"training_manifest_{run_id}"] = {"checked": False, "reason": f"Not present at {t_path}"}

        if i_path.is_file():
            im = _load_json_strict(i_path, label=f"inference manifest ({run_id})")
            if im.get("status") != "complete":
                raise InputIntegrityError(f"Inference manifest {i_path} status={im.get('status')!r} != 'complete'")
            if im.get("prediction_sha256") != exp_info["prediction_sha256"]:
                raise InputIntegrityError(
                    f"Inference manifest {run_id} prediction_sha256={im.get('prediction_sha256')!r} "
                    f"!= eval manifest {exp_info['prediction_sha256']!r}"
                )
            if im.get("model_sha256") != exp_info["model_sha256"]:
                raise InputIntegrityError(
                    f"Inference manifest {run_id} model_sha256={im.get('model_sha256')!r} "
                    f"!= eval manifest {exp_info['model_sha256']!r}"
                )
            checks[f"inference_manifest_{run_id}"] = {"checked": True, "path": str(i_path)}
        else:
            checks[f"inference_manifest_{run_id}"] = {"checked": False, "reason": f"Not present at {i_path}"}

    return checks


def _validate_comparison_table(
    comparison_path: Path,
    *,
    config: EnsembleConfig,
) -> tuple[pd.DataFrame, GroupIndex, dict[str, Any]]:
    """Load comparison.parquet and validate schema, dtypes, uniqueness, finiteness, and population."""
    _assert_path_not_forbidden(comparison_path)
    if not comparison_path.is_file():
        raise InputIntegrityError(f"Missing required comparison.parquet: {comparison_path}")

    pf = pq.ParquetFile(comparison_path)
    arrow_schema = pf.schema_arrow
    cols = list(arrow_schema.names)

    missing_cols = [c for c in COMPARISON_REQUIRED_COLUMNS if c not in cols]
    if missing_cols:
        raise InputIntegrityError(
            f"comparison.parquet ({comparison_path}) missing required column(s): {missing_cols}. "
            f"Found columns: {cols}"
        )

    # Explicitly reject accidental consumption of unselected default H4 column.
    if "H4_predicted_delay_min" in cols and "H4_s1_k10_predicted_delay_min" not in cols:
        raise InputIntegrityError(
            "comparison.parquet contains unselected 'H4_predicted_delay_min' instead of 'H4_s1_k10_predicted_delay_min'."
        )

    sample_id_type = arrow_schema.field("sample_id").type
    if sample_id_type != pa.int64():
        raise InputIntegrityError(
            f"sample_id must be int64 in comparison.parquet, got {sample_id_type}"
        )

    journey_id_type = arrow_schema.field("journey_id").type
    if not pa.types.is_integer(journey_id_type):
        raise InputIntegrityError(
            f"journey_id must be an integer type in comparison.parquet, got {journey_id_type}"
        )

    train_no_type = arrow_schema.field("train_no").type
    if not (pa.types.is_string(train_no_type) or pa.types.is_large_string(train_no_type) or pa.types.is_string_view(train_no_type)):
        raise InputIntegrityError(
            f"train_no must be stored as a string type to preserve leading zeros, got {train_no_type}"
        )

    # Read required columns via PyArrow to preserve exact string types (including leading zeros).
    table = pq.read_table(comparison_path, columns=list(COMPARISON_REQUIRED_COLUMNS))
    df = table.to_pandas()

    if len(df) == 0:
        raise InputIntegrityError("comparison.parquet contains 0 rows")

    # Strict null and dtype checks.
    for col in COMPARISON_REQUIRED_COLUMNS:
        null_cnt = int(df[col].isna().sum())
        if null_cnt > 0:
            raise InputIntegrityError(
                f"Column {col!r} in comparison.parquet contains {null_cnt} null/missing value(s). "
                "Never drop records silently."
            )

    sample_ids = df["sample_id"].to_numpy(dtype=np.int64)
    if sample_ids.size != int(np.unique(sample_ids).size):
        dup_cnt = int(sample_ids.size - np.unique(sample_ids).size)
        raise InputIntegrityError(
            f"comparison.parquet contains {dup_cnt} duplicate sample_id value(s)."
        )

    journey_ids = df["journey_id"].to_numpy(dtype=np.int64)
    # Preserve train_no strictly as string (never cast to int).
    df["train_no"] = df["train_no"].astype(str)
    if (df["train_no"].str.len() == 0).any():
        raise InputIntegrityError("train_no contains empty string value(s)")
    has_leading_zero = bool(df["train_no"].str.startswith("0").any())

    numeric_cols = (
        "actual_delay_min",
        "M0_predicted_delay_min",
        "H4_s1_k10_predicted_delay_min",
        "g1_v1",
        "g4_v1",
    )
    for col in numeric_cols:
        arr = df[col].to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            bad = int(np.count_nonzero(~np.isfinite(arr)))
            raise InputIntegrityError(
                f"Column {col!r} contains {bad} non-finite (NaN/Inf) value(s)."
            )
        df[col] = arr

    # Detect accidental double-addition of current_delay_min (target reconstruction error):
    # If G1 or G4 had current_delay_min added twice, their mean would jump by ~mean(M0) and
    # MAE would blow up relative to M0; we also verify exact leaderboard reconciliation below.
    group_index = build_group_index(journey_ids, df["train_no"].to_numpy(dtype=object))

    pop_actual = {
        "pairs": int(group_index.n_samples),
        "journeys": int(group_index.n_journeys),
        "trains": int(group_index.n_trains),
    }
    if config.verify_production_population and config.expected_population is not None:
        for key, exp_val in config.expected_population.items():
            if pop_actual[key] != int(exp_val):
                raise InputIntegrityError(
                    f"Population mismatch on {key}: actual={pop_actual[key]:,} != expected={int(exp_val):,}. "
                    "Possible accidental population filtering or wrong split."
                )

    schema_audit = {
        "columns": cols,
        "sample_id_type": str(sample_id_type),
        "journey_id_type": str(journey_id_type),
        "train_no_type": str(train_no_type),
        "train_no_leading_zeros_present": has_leading_zero,
        "population": pop_actual,
    }
    return df, group_index, schema_audit


def _reconcile_individual_models(
    df: pd.DataFrame,
    group_index: GroupIndex,
    *,
    leaderboard_path: Path,
    config: EnsembleConfig,
) -> dict[str, Any]:
    """Reconcile M0, H4_s1_k10, g1_v1, and g4_v1 against leaderboard.csv and frozen benchmarks."""
    if not leaderboard_path.is_file():
        raise InputIntegrityError(f"Missing required Stage 3C leaderboard.csv: {leaderboard_path}")
    lb = pd.read_csv(leaderboard_path)
    if "run_id" not in lb.columns:
        raise InputIntegrityError(f"leaderboard.csv ({leaderboard_path}) missing 'run_id' column")
    lb_by_run = {str(r["run_id"]): r for _, r in lb.iterrows()}

    actual = df["actual_delay_min"].to_numpy(dtype=np.float64)
    reconciliation: dict[str, Any] = {"leaderboard_checks": {}, "benchmark_checks": {}}

    for model_key, col_name in MODEL_COLUMN_MAP.items():
        if model_key not in lb_by_run:
            raise InputIntegrityError(
                f"leaderboard.csv ({leaderboard_path}) missing expected run_id={model_key!r}"
            )
        pred = df[col_name].to_numpy(dtype=np.float64)
        m = compute_full_metrics(actual, pred, group_index=group_index)
        lb_row = lb_by_run[model_key]

        model_lb_checks: dict[str, Any] = {}
        for metric_name in ("pair_mae", "journey_mae", "train_mae", "rmse", "bias", "p50_ae", "p90_ae", "p95_ae"):
            if metric_name not in lb_row or pd.isna(lb_row[metric_name]):
                continue
            expected_val = float(lb_row[metric_name])
            actual_val = float(m[metric_name])
            diff = abs(actual_val - expected_val)
            if diff > LEADERBOARD_TOLERANCE:
                raise InputIntegrityError(
                    f"Leaderboard reconciliation failed for {model_key!r} metric {metric_name!r}: "
                    f"computed={actual_val:.10f}, leaderboard={expected_val:.10f}, "
                    f"abs_diff={diff:.3e} > tol={LEADERBOARD_TOLERANCE:.1e}. "
                    "Check target reconstruction, alignment, or modified comparison artifact."
                )
            model_lb_checks[metric_name] = {
                "computed": actual_val,
                "leaderboard": expected_val,
                "abs_diff": diff,
                "within_tolerance": True,
            }
        reconciliation["leaderboard_checks"][model_key] = model_lb_checks

        # Cross-check frozen V2.2 benchmark constants when running on full production population.
        if config.verify_production_population and model_key in BENCHMARK_REFERENCES:
            bm_checks: dict[str, Any] = {}
            for bm_metric, bm_expected in BENCHMARK_REFERENCES[model_key].items():
                actual_val = float(m[bm_metric])
                diff = abs(actual_val - bm_expected)
                if diff > BENCHMARK_TOLERANCE:
                    raise InputIntegrityError(
                        f"Frozen V2.2 benchmark mismatch for {model_key!r} {bm_metric!r}: "
                        f"computed={actual_val:.10f}, expected={bm_expected:.10f}, "
                        f"abs_diff={diff:.3e} > tol={BENCHMARK_TOLERANCE:.1e}"
                    )
                bm_checks[bm_metric] = {
                    "computed": actual_val,
                    "expected": bm_expected,
                    "abs_diff": diff,
                    "within_tolerance": True,
                }
            reconciliation["benchmark_checks"][model_key] = bm_checks

    # Reconcile historical H4-vs-M0 train-service regression counts on production population.
    if config.verify_production_population:
        a_m0 = np.abs(actual - df["M0_predicted_delay_min"].to_numpy(dtype=np.float64))
        a_h4 = np.abs(actual - df["H4_s1_k10_predicted_delay_min"].to_numpy(dtype=np.float64))
        m0_t = group_index.train_means(a_m0)
        h4_t = group_index.train_means(a_h4)
        jt = pd.DataFrame({"t": group_index.train_codes, "j": group_index.journey_codes})
        j_per_t = jt.groupby("t", sort=False)["j"].nunique()
        jc = np.zeros(group_index.n_trains, dtype=np.int64)
        jc[j_per_t.index.to_numpy(dtype=np.int64)] = j_per_t.to_numpy(dtype=np.int64)

        h4_worse = (h4_t - m0_t) > IDENTITY_TOLERANCE
        h4_worse_ge10 = h4_worse & (jc >= 10)
        n_worse = int(np.count_nonzero(h4_worse))
        n_ge10 = int(np.count_nonzero(jc >= 10))
        n_worse_ge10 = int(np.count_nonzero(h4_worse_ge10))

        exp = HISTORICAL_SERVICE_EXPECTATIONS
        if (
            group_index.n_trains != exp["total_trains"]
            or n_worse != exp["h4_worse_than_m0_trains"]
            or n_ge10 != exp["trains_ge10_journeys"]
            or n_worse_ge10 != exp["h4_worse_than_m0_trains_ge10"]
        ):
            raise InputIntegrityError(
                "Historical service-level regression cohort mismatch: "
                f"trains={group_index.n_trains} (exp {exp['total_trains']}), "
                f"h4_worse={n_worse} (exp {exp['h4_worse_than_m0_trains']}), "
                f"trains_ge10={n_ge10} (exp {exp['trains_ge10_journeys']}), "
                f"h4_worse_ge10={n_worse_ge10} (exp {exp['h4_worse_than_m0_trains_ge10']})."
            )
        reconciliation["historical_service_cohorts"] = {
            "total_trains": group_index.n_trains,
            "h4_worse_than_m0_trains": n_worse,
            "trains_ge10_journeys": n_ge10,
            "h4_worse_than_m0_trains_ge10": n_worse_ge10,
            "verified": True,
        }

    return reconciliation


def _enrich_from_validation_context(
    df: pd.DataFrame,
    *,
    config: EnsembleConfig,
) -> tuple[pd.DataFrame, dict[str, Any], bool, dict[str, str] | None]:
    """Safely join optional subgroup features, L1 support, and validation timestamps by sample_id.

    Explicitly reads ONLY `V2.2/Release/context/validation/*.parquet`,
    `V2.2/Release/targets/validation/*.parquet`, and frozen H4 `L1.parquet` (or
    `validation_support.parquet`). Never touches train, test, or boundary_quarantine.
    Verifies exact 1-to-1 sample_id bijection and actual/M0 parity before accepting any join.
    """
    status: dict[str, Any] = {
        "context_enrichment": {"status": "not_checked"},
        "target_timestamp_enrichment": {"status": "not_checked"},
        "l1_support_enrichment": {"status": "not_checked"},
    }
    temporal_ok = False
    train_categories: dict[str, str] | None = None

    ctx_dir = Path(config.v22_release_root) / "context" / ALLOWED_SPLIT
    tgt_dir = Path(config.v22_release_root) / "targets" / ALLOWED_SPLIT
    _assert_path_not_forbidden(ctx_dir)
    _assert_path_not_forbidden(tgt_dir)

    ctx_files = sorted(ctx_dir.glob("*.parquet")) if ctx_dir.is_dir() else []
    tgt_files = sorted(tgt_dir.glob("*.parquet")) if tgt_dir.is_dir() else []

    if not ctx_files:
        msg = f"V2.2 validation context parquets not found under {ctx_dir}"
        status["context_enrichment"] = {"status": "unavailable", "reason": msg}
        if not config.allow_missing_enrichment:
            raise InputIntegrityError(msg)
        return df, status, False, None

    con = duckdb.connect(":memory:")
    try:
        base_ids = df[["sample_id", "journey_id", "train_no", "actual_delay_min", "M0_predicted_delay_min"]]
        con.register("_comp_base", base_ids)

        # Detect whether V2.2 context stores native int64 journey_id or raw string journey_id
        # (e.g. '04688|2026-01-01'), matching Stage 3C pipeline.py's decoded_from_sample_id rule:
        #   decoded journey_id = sample_id // 1_000_000 (for non-negative int64 sample_id).
        sample_pf = pq.ParquetFile(ctx_files[0])
        ctx_jid_type = sample_pf.schema_arrow.field("journey_id").type
        native_int_jid = pa.types.is_integer(ctx_jid_type)

        ctx_glob = str((ctx_dir / "*.parquet").resolve()).replace("'", "''")
        if native_int_jid:
            jid_expr = "CAST(journey_id AS BIGINT) AS journey_id"
            raw_jid_expr = "CAST(journey_id AS VARCHAR) AS raw_journey_id"
        else:
            jid_expr = "CAST(sample_id // 1000000 AS BIGINT) AS journey_id"
            raw_jid_expr = "CAST(journey_id AS VARCHAR) AS raw_journey_id"

        con.execute(
            f"""
            CREATE TEMP TABLE _val_ctx AS
            SELECT
                CAST(sample_id AS BIGINT) AS sample_id,
                {jid_expr},
                {raw_jid_expr},
                TRIM(CAST(train_no AS VARCHAR)) AS train_no,
                UPPER(TRIM(CAST(train_type_normalized AS VARCHAR))) AS train_type_normalized,
                UPPER(TRIM(CAST(current_station_code AS VARCHAR))) AS current_station_code,
                UPPER(TRIM(CAST(destination_station_code AS VARCHAR))) AS destination_station_code,
                UPPER(TRIM(CAST(current_zone AS VARCHAR))) AS current_zone,
                UPPER(TRIM(CAST(destination_zone AS VARCHAR))) AS destination_zone,
                CAST(current_delay_min AS DOUBLE) AS current_delay_min,
                CAST(scheduled_segment_duration_min AS DOUBLE) AS scheduled_segment_duration_min,
                prediction_timestamp_ist
            FROM read_parquet('{ctx_glob}')
            """
        )

        # Strict bidirectional 1:1 alignment + identity check against comparison.parquet.
        # When context stores raw string journey_id, also verify 1:1 bijection between
        # decoded int64 journey_id and raw_journey_id.
        chk = con.execute(
            f"""
            SELECT
                (SELECT COUNT(*) FROM _val_ctx) AS n_ctx,
                (SELECT COUNT(DISTINCT sample_id) FROM _val_ctx) AS n_ctx_dist,
                (SELECT COUNT(*) FROM _comp_base b LEFT JOIN _val_ctx c ON b.sample_id = c.sample_id WHERE c.sample_id IS NULL) AS missing,
                (SELECT COUNT(*) FROM _val_ctx c LEFT JOIN _comp_base b ON c.sample_id = b.sample_id WHERE b.sample_id IS NULL) AS extra,
                (SELECT COUNT(*) FROM _comp_base b INNER JOIN _val_ctx c ON b.sample_id = c.sample_id
                 WHERE b.journey_id != c.journey_id
                    OR b.train_no != c.train_no
                    OR ABS(b.M0_predicted_delay_min - c.current_delay_min) > {IDENTITY_TOLERANCE}
                ) AS mismatches,
                (SELECT COUNT(DISTINCT journey_id) FROM _val_ctx) AS dist_int_j,
                (SELECT COUNT(DISTINCT raw_journey_id) FROM _val_ctx) AS dist_raw_j,
                (SELECT COUNT(*) FROM (SELECT DISTINCT journey_id, raw_journey_id FROM _val_ctx)) AS dist_pair_j
            """
        ).fetchone()
        n_ctx, n_ctx_dist, missing, extra, mismatches, dist_int_j, dist_raw_j, dist_pair_j = (
            int(x) for x in chk
        )
        if n_ctx != n_ctx_dist or missing > 0 or extra > 0 or mismatches > 0:
            raise InputIntegrityError(
                f"Validation context enrichment failed exact 1:1 alignment with comparison.parquet: "
                f"n_ctx={n_ctx}, distinct={n_ctx_dist}, missing={missing}, extra={extra}, parity_mismatches={mismatches}"
            )
        if not (dist_int_j == dist_raw_j == dist_pair_j):
            raise InputIntegrityError(
                f"Validation context journey_id bijection failed: "
                f"distinct_int={dist_int_j}, distinct_raw={dist_raw_j}, distinct_pairs={dist_pair_j}"
            )

        ctx_df = con.execute(
            """
            SELECT
                b.sample_id,
                c.train_type_normalized,
                c.current_station_code,
                c.destination_station_code,
                c.current_zone,
                c.destination_zone,
                c.current_delay_min,
                c.scheduled_segment_duration_min,
                c.prediction_timestamp_ist
            FROM _comp_base b
            INNER JOIN _val_ctx c ON b.sample_id = c.sample_id
            """
        ).df()
        # Reindex strictly by comparison sample_id order.
        ctx_df = ctx_df.set_index("sample_id").reindex(df["sample_id"].to_numpy()).reset_index()
        for col in (
            "train_type_normalized",
            "current_station_code",
            "destination_station_code",
            "current_zone",
            "destination_zone",
            "current_delay_min",
            "scheduled_segment_duration_min",
            "prediction_timestamp_ist",
        ):
            df[col] = ctx_df[col].to_numpy()

        # Train-no -> modal train_type_normalized mapping for Experiment H reporting.
        t_cat = (
            df[["train_no", "train_type_normalized"]]
            .drop_duplicates(subset=["train_no"])
            .set_index("train_no")["train_type_normalized"]
            .astype(str)
            .to_dict()
        )
        train_categories = t_cat

        status["context_enrichment"] = {
            "status": "verified",
            "source_dir": str(ctx_dir),
            "partition_count": len(ctx_files),
            "rows_matched": n_ctx,
            "journey_id_mode": "native_int64" if native_int_jid else "decoded_from_sample_id",
            "journey_id_bijection_verified": True,
            "columns_added": [
                "train_type_normalized",
                "current_station_code",
                "destination_station_code",
                "current_zone",
                "destination_zone",
                "current_delay_min",
                "scheduled_segment_duration_min",
                "prediction_timestamp_ist",
            ],
        }

        # Optional validation target timestamps for strict Experiment E boundary causality.
        if tgt_files:
            tgt_glob = str((tgt_dir / "*.parquet").resolve()).replace("'", "''")
            con.execute(
                f"""
                CREATE TEMP TABLE _val_tgt AS
                SELECT
                    CAST(sample_id AS BIGINT) AS sample_id,
                    CAST(target_arrival_delay_min AS DOUBLE) AS target_arrival_delay_min,
                    destination_reported_at_ist
                FROM read_parquet('{tgt_glob}')
                """
            )
            t_chk = con.execute(
                f"""
                SELECT
                    (SELECT COUNT(*) FROM _val_tgt) AS n_t,
                    (SELECT COUNT(DISTINCT sample_id) FROM _val_tgt) AS n_t_dist,
                    (SELECT COUNT(*) FROM _comp_base b LEFT JOIN _val_tgt t ON b.sample_id = t.sample_id WHERE t.sample_id IS NULL) AS missing,
                    (SELECT COUNT(*) FROM _val_tgt t LEFT JOIN _comp_base b ON t.sample_id = b.sample_id WHERE b.sample_id IS NULL) AS extra,
                    (SELECT COUNT(*) FROM _comp_base b INNER JOIN _val_tgt t ON b.sample_id = t.sample_id
                     WHERE ABS(b.actual_delay_min - t.target_arrival_delay_min) > {IDENTITY_TOLERANCE}
                    ) AS target_mismatches
                """
            ).fetchone()
            n_t, n_t_dist, t_miss, t_extra, t_mm = (int(x) for x in t_chk)
            if n_t != n_t_dist or t_miss > 0 or t_extra > 0 or t_mm > 0:
                raise InputIntegrityError(
                    f"Validation target timestamp enrichment failed exact 1:1 parity: "
                    f"n={n_t}, distinct={n_t_dist}, missing={t_miss}, extra={t_extra}, target_mismatches={t_mm}"
                )
            tgt_df = con.execute(
                """
                SELECT b.sample_id, t.destination_reported_at_ist
                FROM _comp_base b
                INNER JOIN _val_tgt t ON b.sample_id = t.sample_id
                """
            ).df()
            tgt_df = tgt_df.set_index("sample_id").reindex(df["sample_id"].to_numpy()).reset_index()
            df["destination_reported_at_ist"] = tgt_df["destination_reported_at_ist"].to_numpy()
            temporal_ok = True
            status["target_timestamp_enrichment"] = {
                "status": "verified",
                "source_dir": str(tgt_dir),
                "partition_count": len(tgt_files),
                "rows_matched": n_t,
            }
        else:
            status["target_timestamp_enrichment"] = {
                "status": "unavailable",
                "reason": f"Validation target parquets not found under {tgt_dir}",
            }

        # Optional L1 historical support: prefer precomputed validation_support.parquet, else lookup in frozen L1.parquet.
        sup_path = Path(config.historical_root) / "data" / "support" / "validation_support.parquet"
        l1_table_path = Path(config.historical_root) / "artifacts" / "v1" / "L1.parquet"
        if sup_path.is_file():
            sup_sql = str(sup_path.resolve()).replace("'", "''")
            con.execute(
                f"CREATE TEMP TABLE _l1_sup AS SELECT CAST(sample_id AS BIGINT) AS sample_id, "
                f"CAST(L1_journey_count AS BIGINT) AS l1_journey_count FROM read_parquet('{sup_sql}')"
            )
            s_chk = con.execute(
                """
                SELECT
                    (SELECT COUNT(*) FROM _l1_sup),
                    (SELECT COUNT(DISTINCT sample_id) FROM _l1_sup),
                    (SELECT COUNT(*) FROM _comp_base b LEFT JOIN _l1_sup s ON b.sample_id = s.sample_id WHERE s.sample_id IS NULL),
                    (SELECT COUNT(*) FROM _l1_sup s LEFT JOIN _comp_base b ON s.sample_id = b.sample_id WHERE b.sample_id IS NULL)
                """
            ).fetchone()
            if s_chk[0] != s_chk[1] or s_chk[2] > 0 or s_chk[3] > 0:
                raise InputIntegrityError(f"validation_support.parquet alignment failed: {s_chk}")
            s_df = con.execute(
                "SELECT b.sample_id, s.l1_journey_count FROM _comp_base b INNER JOIN _l1_sup s ON b.sample_id = s.sample_id"
            ).df()
            s_df = s_df.set_index("sample_id").reindex(df["sample_id"].to_numpy()).reset_index()
            df["l1_journey_count"] = s_df["l1_journey_count"].to_numpy(dtype=np.int64)
            status["l1_support_enrichment"] = {
                "status": "verified",
                "source": "validation_support.parquet",
                "path": str(sup_path),
            }
        elif l1_table_path.is_file():
            # Compute Stage 3B delay_bucket via exact right-side insertion on STAGE3B_DELAY_EDGES.
            edges = np.asarray(STAGE3B_DELAY_EDGES, dtype=np.float64)
            delay_bucket = np.searchsorted(
                edges, df["current_delay_min"].to_numpy(dtype=np.float64), side="right"
            ).astype(np.int64)
            key_df = pd.DataFrame(
                {
                    "sample_id": df["sample_id"].to_numpy(dtype=np.int64),
                    "train_no": df["train_no"].astype(str),
                    "current_station_code": df["current_station_code"].astype(str),
                    "destination_station_code": df["destination_station_code"].astype(str),
                    "delay_bucket": delay_bucket,
                }
            )
            con.register("_l1_keys", key_df)
            l1_sql = str(l1_table_path.resolve()).replace("'", "''")
            l1_res = con.execute(
                f"""
                SELECT
                    k.sample_id,
                    COALESCE(CAST(l.journey_count AS BIGINT), 0) AS l1_journey_count
                FROM _l1_keys k
                LEFT JOIN read_parquet('{l1_sql}') l
                  ON k.train_no = CAST(l.train_no AS VARCHAR)
                 AND k.current_station_code = CAST(l.current_station_code AS VARCHAR)
                 AND k.destination_station_code = CAST(l.destination_station_code AS VARCHAR)
                 AND k.delay_bucket = CAST(l.delay_bucket AS BIGINT)
                """
            ).df()
            l1_res = l1_res.set_index("sample_id").reindex(df["sample_id"].to_numpy()).reset_index()
            df["l1_journey_count"] = l1_res["l1_journey_count"].to_numpy(dtype=np.int64)
            status["l1_support_enrichment"] = {
                "status": "verified",
                "source": "frozen_h4_L1_table_lookup",
                "path": str(l1_table_path),
            }
        else:
            status["l1_support_enrichment"] = {
                "status": "unavailable",
                "reason": f"Neither {sup_path} nor {l1_table_path} found.",
            }
    finally:
        con.close()

    return df, status, temporal_ok, train_categories


def load_and_validate_inputs(
    config: EnsembleConfig,
    *,
    load_enrichment: bool = True,
) -> LoadedInputs:
    """Execute full preflight validation and load verified validation comparison inputs."""
    eval_dir = Path(config.evaluation_dir)
    _assert_path_not_forbidden(eval_dir)

    manifest_path = eval_dir / "manifest.json"
    leaderboard_path = eval_dir / "leaderboard.csv"
    comparison_path = eval_dir / "comparison.parquet"

    eval_manifest = _load_json_strict(manifest_path, label="Stage 3C evaluation manifest")
    manifest_summary = _verify_eval_manifest(
        eval_manifest,
        config=config,
        comparison_path=comparison_path,
    )
    aux_checks = _verify_auxiliary_manifests(config, manifest_summary)
    df, group_index, schema_audit = _validate_comparison_table(comparison_path, config=config)
    reconciliation = _reconcile_individual_models(
        df,
        group_index,
        leaderboard_path=leaderboard_path,
        config=config,
    )

    enrichment_status: dict[str, Any] = {"skipped": not load_enrichment}
    temporal_ok = False
    train_categories: dict[str, str] | None = None
    if load_enrichment:
        df, enrichment_status, temporal_ok, train_categories = _enrich_from_validation_context(
            df, config=config
        )

    audit = {
        "status": "passed",
        "evaluation_dir": str(eval_dir),
        "manifest_summary": manifest_summary,
        "auxiliary_manifests": aux_checks,
        "comparison_schema": schema_audit,
        "reconciliation": reconciliation,
        "enrichment": enrichment_status,
        "temporal_robustness_ready": temporal_ok,
        "forbidden_splits_untouched": list(FORBIDDEN_SPLITS),
    }

    return LoadedInputs(
        df=df,
        group_index=group_index,
        audit=audit,
        enrichment_status=enrichment_status,
        temporal_columns_available=temporal_ok,
        train_categories=train_categories,
    )
