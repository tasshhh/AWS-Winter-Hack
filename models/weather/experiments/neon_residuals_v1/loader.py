"""Memory-bounded, fail-closed validation input loader with global 1:1 ID proofs."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from contract import (
    BENCHMARK_H4_JOURNEY_MAE,
    BENCHMARK_H4_PAIR_MAE,
    BENCHMARK_M0_PAIR_MAE,
    BENCHMARK_MAE_TOL,
    EXPECTED_H4_MANIFEST_SHA256,
    EXPECTED_IST_DATES,
    EXPECTED_STAGE3C_COMPARISON_SHA256,
    EXPECTED_STAGE3C_DATA_ID,
    EXPECTED_VALIDATION_JOURNEYS,
    EXPECTED_VALIDATION_PARTITIONS,
    EXPECTED_VALIDATION_ROWS,
    EXPECTED_VALIDATION_TRAINS,
    EXPECTED_WEATHER_COVERAGE,
    FLOAT32_EQ_TOL,
    IDENTITY_TOL,
    SPOT_CHECK_SAMPLE_ID,
    ContractError,
    assert_not_forbidden_path,
    is_string_arrow_type,
    sha256_file,
    verify_h4_artifacts,
    verify_h5_stage_manifest,
)
from metrics import compute_group_mae, encode_int_codes

# Projected columns only (never load all 74 weather predictors)
FORECAST_PROJECT_COLS = (
    "sample_id",
    "curr_fog_wmo_flag",
    "curr_potential_fog_flag",
    "dest_eta_fog_wmo_flag",
    "dest_eta_potential_fog_flag",
    "endpoints_any_potential_fog_flag",
    "endpoints_any_wmo_fog_flag",
)

ROUTE_PROJECT_COLS = (
    "sample_id",
    "route_mid_temp_2m_c",
    "route_mid_fog_wmo_flag",
    "route_mid_potential_fog_flag",
    "route_max_humidity",
    "route_min_dewpoint_depression",
    "route_min_wind_speed",
    "route_fog_fraction",
    "route_max_consecutive_fog_points",
    "route_wmo_fog_fraction",
    "route_max_consecutive_wmo_fog_points",
    "route_weather_coverage",
)

METAR_PROJECT_COLS = (
    "sample_id",
    "curr_metar_available",
    "curr_metar_visibility_m",
    "curr_metar_cavok_flag",
    "curr_metar_fg_flag",
    "dest_metar_available",
    "dest_metar_visibility_m",
    "dest_metar_cavok_flag",
    "dest_metar_fg_flag",
)

H5_INPUT_PROJECT_COLS = (
    "sample_id",
    "journey_id",
    "train_no",
    "current_station_code",
    "destination_station_code",
    "current_zone",
    "destination_zone",
    "current_delay_min",
    "scheduled_segment_duration_min",
    "prediction_timestamp_ist",
    "fog_a",
    "fog_b",
    "route_weather_coverage",
)

H5_PRED_PROJECT_COLS = (
    "sample_id",
    "m0",
    "h4",
    "h5_a",
    "h5_b",
    "mask_a",
    "mask_b",
)

TARGET_PROJECT_COLS = (
    "sample_id",
    "target_arrival_delay_min",
    "target_delay_change_min",
)


@dataclass
class ValidationDataset:
    """Narrow, globally sample_id-sorted float64/int arrays for the validation split."""

    sample_id: np.ndarray  # int64 sorted ascending
    journey_codes: np.ndarray  # int32
    n_journeys: int
    train_no: np.ndarray  # object/str array preserving leading zeros
    train_codes: np.ndarray  # int32
    n_trains: int
    date_codes: np.ndarray  # int16 (local IST prediction date)
    date_labels: tuple[str, ...]
    ist_block_6h: np.ndarray  # int8 in {0, 1, 2, 3}
    current_delay_min: np.ndarray  # float64
    scheduled_segment_duration_min: np.ndarray  # float64
    actual_arrival_delay_min: np.ndarray  # float64
    m0_pred: np.ndarray  # float64
    h4_pred: np.ndarray  # float64
    h5_a_pred: np.ndarray | None  # float64
    h5_b_pred: np.ndarray | None  # float64
    fog_a: np.ndarray  # float64 (0, 1, or NaN)
    fog_b: np.ndarray  # float64 (0, 1, 2, or NaN)
    h5_route_weather_coverage: np.ndarray  # float64
    has_raw_weather: bool
    # Raw weather arrays (None if raw weather sidecars absent)
    curr_fog_wmo_flag: np.ndarray | None
    curr_potential_fog_flag: np.ndarray | None
    dest_eta_fog_wmo_flag: np.ndarray | None
    dest_eta_potential_fog_flag: np.ndarray | None
    route_mid_temp_2m_c: np.ndarray | None
    route_max_humidity: np.ndarray | None
    route_min_dewpoint_depression: np.ndarray | None
    route_min_wind_speed: np.ndarray | None
    route_fog_fraction: np.ndarray | None
    route_max_consecutive_fog_points: np.ndarray | None
    route_wmo_fog_fraction: np.ndarray | None
    route_max_consecutive_wmo_fog_points: np.ndarray | None
    route_weather_coverage: np.ndarray | None
    curr_metar_available: np.ndarray | None
    curr_metar_visibility_m: np.ndarray | None
    curr_metar_cavok_flag: np.ndarray | None
    curr_metar_fg_flag: np.ndarray | None
    dest_metar_available: np.ndarray | None
    dest_metar_visibility_m: np.ndarray | None
    dest_metar_cavok_flag: np.ndarray | None
    dest_metar_fg_flag: np.ndarray | None
    input_audit: dict[str, Any]
    input_fingerprint_sha256: str


def _list_parquet_files(directory: Path, *, label: str) -> list[Path]:
    directory = directory.resolve()
    assert_not_forbidden_path(directory, label=label)
    if not directory.is_dir():
        raise ContractError(f"{label} directory not found: {directory}")
    files = sorted(p.resolve() for p in directory.glob("*.parquet") if p.is_file())
    if not files:
        raise ContractError(f"No parquet files found in {label}: {directory}")
    for f in files:
        assert_not_forbidden_path(f, label=f"{label} file")
    return files


def _hash_file_list(files: Sequence[Path]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for p in sorted(files, key=lambda x: x.name):
        entries.append(
            {
                "name": p.name,
                "path": str(p),
                "bytes": int(p.stat().st_size),
                "sha256": sha256_file(p),
            }
        )
    return entries


def _check_int64_key_type(schema: pa.Schema, col: str, path: Path) -> None:
    if col not in schema.names:
        raise ContractError(f"Missing required key column {col!r} in {path}")
    dtype = schema.field(col).type
    if not pa.types.is_int64(dtype):
        raise ContractError(f"Unsafe key dtype for {col!r} in {path}: got {dtype}, required int64")


def _check_unique_sorted_ids(ids: np.ndarray, *, label: str) -> tuple[np.ndarray, np.ndarray]:
    """Verify int64 IDs are unique (no duplicates) and return (order, sorted_ids)."""
    if ids.dtype != np.int64:
        raise ContractError(f"{label} sample_id dtype must be int64, got {ids.dtype}")
    order = np.argsort(ids, kind="mergesort")
    sorted_ids = ids[order]
    if sorted_ids.size > 1 and bool(np.any(sorted_ids[1:] == sorted_ids[:-1])):
        dup_mask = sorted_ids[1:] == sorted_ids[:-1]
        dup_count = int(np.count_nonzero(dup_mask))
        first_dup = int(sorted_ids[1:][dup_mask][0])
        raise ContractError(
            f"{label} contains {dup_count} duplicate sample_id(s), e.g. {first_dup}"
        )
    return order, sorted_ids


def _assert_exact_bijection(
    base_sorted_ids: np.ndarray,
    other_sorted_ids: np.ndarray,
    *,
    base_label: str,
    other_label: str,
) -> None:
    """Prove exact global 1:1 ID bijection before any join; report both anti-joins on mismatch."""
    if base_sorted_ids.shape == other_sorted_ids.shape and np.array_equal(
        base_sorted_ids, other_sorted_ids
    ):
        return
    only_in_base = np.setdiff1d(base_sorted_ids, other_sorted_ids, assume_unique=True)
    only_in_other = np.setdiff1d(other_sorted_ids, base_sorted_ids, assume_unique=True)
    raise ContractError(
        f"Exact 1:1 sample_id bijection failed between {base_label} (n={base_sorted_ids.size}) "
        f"and {other_label} (n={other_sorted_ids.size}): "
        f"missing_from_{other_label}={only_in_base.size} "
        f"(samples={only_in_base[:5].tolist()}), "
        f"extra_in_{other_label}={only_in_other.size} "
        f"(samples={only_in_other[:5].tolist()})"
    )


def _arrow_col_to_float64_nullable(arr: pa.ChunkedArray | pa.Array) -> np.ndarray:
    """Convert numeric Arrow column (possibly nullable float32/float64/int) to float64 with NaN for nulls."""
    return arr.to_pandas().to_numpy(dtype=np.float64, na_value=np.nan, copy=True)


def _read_projected_table(
    files: Sequence[Path],
    columns: Sequence[str],
    *,
    label: str,
    schema_validator: Any = None,
) -> pa.Table:
    tables: list[pa.Table] = []
    for p in files:
        sc = pq.read_schema(p)
        _check_int64_key_type(sc, "sample_id", p)
        missing = [c for c in columns if c not in sc.names]
        if missing:
            raise ContractError(f"{label} file {p} missing required columns: {missing}")
        if schema_validator is not None:
            schema_validator(sc, p)
        tbl = pq.read_table(p, columns=list(columns))
        if tbl["sample_id"].null_count > 0:
            raise ContractError(
                f"{label} file {p} contains {tbl['sample_id'].null_count} null sample_id(s)"
            )
        tables.append(tbl)
    return pa.concat_tables(tables, promote_options="default")


def _validate_h5_input_schema(schema: pa.Schema, path: Path) -> None:
    for str_col in ("journey_id", "train_no"):
        if not is_string_arrow_type(schema.field(str_col).type):
            raise ContractError(
                f"H5 input {path}: {str_col!r} must be string (preserving leading zeros), "
                f"got {schema.field(str_col).type}"
            )
    ts_type = schema.field("prediction_timestamp_ist").type
    if not (pa.types.is_timestamp(ts_type) and ts_type.tz is not None):
        raise ContractError(
            f"H5 input {path}: prediction_timestamp_ist must be timezone-aware timestamp, got {ts_type}"
        )
    if str(ts_type.tz) not in {"Asia/Kolkata", "+05:30", "UTC"}:
        raise ContractError(
            f"H5 input {path}: unknown timezone semantics for prediction_timestamp_ist: {ts_type.tz!r}"
        )
    for num_col in ("current_delay_min", "scheduled_segment_duration_min", "route_weather_coverage"):
        dt = schema.field(num_col).type
        if not (pa.types.is_floating(dt) or pa.types.is_integer(dt)):
            raise ContractError(f"H5 input {path}: {num_col!r} must be numeric, got {dt}")


def _validate_target_schema(schema: pa.Schema, path: Path) -> None:
    for col in ("target_arrival_delay_min", "target_delay_change_min"):
        dt = schema.field(col).type
        if not pa.types.is_floating(dt):
            raise ContractError(f"Target file {path}: {col!r} must be floating, got {dt}")


def _resolve_weather_root(
    *,
    repo_root: Path,
    h5_inputs_info: dict[str, Any] | None,
    weather_root_override: Path | None,
) -> tuple[Path | None, dict[str, Any]]:
    """Locate weather_v2 root containing output/feature_contract_v2.json and validation parquet shards."""
    meta: dict[str, Any] = {
        "candidates_checked": [],
        "selected_root": None,
        "has_raw_weather_shards": False,
        "metadata_copy_match": None,
    }

    candidates: list[Path] = []
    if weather_root_override is not None:
        candidates.append(weather_root_override.resolve())
    else:
        candidates.append(
            (repo_root / "data" / "weather" / "weather_v2" / "data" / "weather" / "weather_v2_forecasts_20261219").resolve()
        )
        candidates.append((repo_root / "data" / "weather" / "weather_v2_forecasts_20261219").resolve())
        if h5_inputs_info is not None:
            prov_w = (h5_inputs_info.get("provenance") or {}).get("weather_v2") or {}
            sel = prov_w.get("selected_root")
            if sel:
                candidates.append(Path(sel).resolve())

    # Deduplicate preserving order
    seen: set[Path] = set()
    uniq_candidates: list[Path] = []
    for c in candidates:
        if c not in seen:
            seen.add(c)
            uniq_candidates.append(c)

    contract_roots: list[Path] = []
    shard_roots: list[Path] = []

    for c in uniq_candidates:
        out = c / "output"
        fc = out / "feature_contract_v2.json"
        has_fc = fc.is_file()
        has_ff = (out / "forecast_features" / "validation").is_dir() and any(
            (out / "forecast_features" / "validation").glob("*.parquet")
        )
        has_rf = (out / "route_features" / "validation").is_dir() and any(
            (out / "route_features" / "validation").glob("*.parquet")
        )
        has_mf = (out / "metar_delta_30m" / "validation").is_dir() and any(
            (out / "metar_delta_30m" / "validation").glob("*.parquet")
        )
        meta["candidates_checked"].append(
            {
                "root": str(c),
                "has_feature_contract": has_fc,
                "has_forecast_validation": has_ff,
                "has_route_validation": has_rf,
                "has_metar_delta_30m_validation": has_mf,
            }
        )
        if has_fc:
            contract_roots.append(c)
        if has_fc and has_ff and has_rf and has_mf:
            shard_roots.append(c)

    # If multiple copies carry metadata, verify identity of contract/validation_report/worked_examples
    if len(contract_roots) >= 2:
        ref = contract_roots[0] / "output"
        all_match = True
        copy_hashes: dict[str, dict[str, str]] = {}
        for cr in contract_roots:
            copy_hashes[str(cr)] = {}
            for fn in ("feature_contract_v2.json", "validation_report.json", "worked_examples.json"):
                fp = cr / "output" / fn
                if fp.is_file():
                    copy_hashes[str(cr)][fn] = sha256_file(fp)
        ref_hashes = copy_hashes[str(contract_roots[0])]
        for cr in contract_roots[1:]:
            for fn, h in ref_hashes.items():
                if copy_hashes[str(cr)].get(fn) != h:
                    all_match = False
        meta["metadata_copy_match"] = all_match
        meta["metadata_copy_hashes"] = copy_hashes
        if not all_match:
            raise ContractError("Multiple weather_v2 copies exist with mismatching contract/report metadata")

    if shard_roots:
        chosen = shard_roots[0]
        meta["selected_root"] = str(chosen)
        meta["has_raw_weather_shards"] = True
        return chosen, meta

    if contract_roots:
        meta["selected_root"] = str(contract_roots[0])
        meta["has_raw_weather_shards"] = False
        return contract_roots[0], meta

    return None, meta


def _verify_comparison_parquet(
    *,
    comparison_path: Path | None,
    base_sorted_ids: np.ndarray,
    actual_sorted: np.ndarray,
    m0_sorted: np.ndarray,
    h4_sorted: np.ndarray | None,
    mode: str,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Verify Stage 3C comparison.parquet (SHA-256, bijection, truth/M0/H4 parity)."""
    if comparison_path is None:
        return None, {"status": "omitted", "reason": "not_provided"}
    comparison_path = comparison_path.resolve()
    assert_not_forbidden_path(comparison_path, label="comparison_parquet")
    if not comparison_path.is_file():
        return None, {"status": "missing", "path": str(comparison_path)}

    actual_sha = sha256_file(comparison_path)
    if mode == "production" and actual_sha != EXPECTED_STAGE3C_COMPARISON_SHA256:
        return None, {
            "status": "invalid_hash",
            "path": str(comparison_path),
            "sha256": actual_sha,
            "expected_sha256": EXPECTED_STAGE3C_COMPARISON_SHA256,
        }

    req = (
        "sample_id",
        "actual_delay_min",
        "M0_predicted_delay_min",
        "H4_s1_k10_predicted_delay_min",
    )
    sc = pq.read_schema(comparison_path)
    _check_int64_key_type(sc, "sample_id", comparison_path)
    missing = [c for c in req if c not in sc.names]
    if missing:
        return None, {
            "status": "invalid_schema",
            "path": str(comparison_path),
            "sha256": actual_sha,
            "missing_columns": missing,
        }

    tbl = pq.read_table(comparison_path, columns=list(req))
    if tbl["sample_id"].null_count > 0:
        return None, {"status": "null_ids", "path": str(comparison_path), "sha256": actual_sha}

    c_ids = tbl["sample_id"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    order, c_ids_s = _check_unique_sorted_ids(c_ids, label="comparison.parquet")
    try:
        _assert_exact_bijection(
            base_sorted_ids, c_ids_s, base_label="validation_base", other_label="comparison.parquet"
        )
    except ContractError as exc:
        return None, {
            "status": "bijection_mismatch",
            "path": str(comparison_path),
            "sha256": actual_sha,
            "detail": str(exc),
        }

    c_act = _arrow_col_to_float64_nullable(tbl["actual_delay_min"])[order]
    c_m0 = _arrow_col_to_float64_nullable(tbl["M0_predicted_delay_min"])[order]
    c_h4 = _arrow_col_to_float64_nullable(tbl["H4_s1_k10_predicted_delay_min"])[order]

    if not (np.all(np.isfinite(c_act)) and np.all(np.isfinite(c_m0)) and np.all(np.isfinite(c_h4))):
        return None, {
            "status": "nonfinite_values",
            "path": str(comparison_path),
            "sha256": actual_sha,
        }

    diff_act = float(np.max(np.abs(c_act - actual_sorted)))
    diff_m0 = float(np.max(np.abs(c_m0 - m0_sorted)))
    diff_h4 = float(np.max(np.abs(c_h4 - h4_sorted))) if h4_sorted is not None else 0.0

    if max(diff_act, diff_m0, diff_h4) > IDENTITY_TOL:
        return None, {
            "status": "parity_mismatch",
            "path": str(comparison_path),
            "sha256": actual_sha,
            "max_diff_actual": diff_act,
            "max_diff_m0": diff_m0,
            "max_diff_h4": diff_h4,
        }

    return c_h4, {
        "status": "verified",
        "path": str(comparison_path),
        "sha256": actual_sha,
        "expected_sha256": EXPECTED_STAGE3C_COMPARISON_SHA256 if mode == "production" else None,
        "rows": int(c_ids_s.size),
        "max_diff_actual": diff_act,
        "max_diff_m0": diff_m0,
        "max_diff_h4": diff_h4,
    }


def load_and_verify_validation_data(
    *,
    repo_root: Path,
    h4_dir: Path,
    h5_inputs_dir: Path,
    h5_predictions_dir: Path | None,
    targets_dir: Path,
    context_dir: Path | None = None,
    weather_root: Path | None = None,
    comparison_path: Path | None = None,
    mode: str = "production",
    expected_h4_manifest_sha256: str | None = EXPECTED_H4_MANIFEST_SHA256,
    expected_data_id: str | None = EXPECTED_STAGE3C_DATA_ID,
) -> ValidationDataset:
    """Load and cryptographically/structurally verify all validation inputs."""
    if mode not in {"production", "fixture"}:
        raise ContractError(f"mode must be 'production' or 'fixture', got {mode!r}")

    repo_root = repo_root.resolve()
    h4_dir = h4_dir.resolve()
    h5_inputs_dir = h5_inputs_dir.resolve()
    targets_dir = targets_dir.resolve()

    fingerprint_items: list[tuple[str, str]] = []

    # 1. Verify frozen H4 manifest and L1..L5 hashes
    h4_info = verify_h4_artifacts(
        h4_dir,
        expected_manifest_sha256=expected_h4_manifest_sha256 if mode == "production" else None,
    )
    fingerprint_items.append(("h4_manifest", h4_info["manifest_sha256"]))

    # 2. Verify H5 inputs manifest & validation/features shards
    h5_inputs_info = verify_h5_stage_manifest(
        h5_inputs_dir,
        expected_stage="inputs",
        allowed_prefixes=("validation/features/",),
        expected_h4_manifest_sha256=h4_info["manifest_sha256"],
        expected_data_id=expected_data_id if mode == "production" else None,
    )
    fingerprint_items.append(("h5_inputs_manifest", h5_inputs_info["manifest_sha256"]))
    for f in h5_inputs_info["consumed_files"]:
        fingerprint_items.append((f"h5_inputs:{f['rel_path']}", f["sha256"]))

    # 3. Verify H5 predictions manifest if present (optional fallback to verified comparison.parquet)
    h5_preds_info: dict[str, Any] | None = None
    if h5_predictions_dir is not None and (h5_predictions_dir / "manifest.json").is_file():
        h5_preds_info = verify_h5_stage_manifest(
            h5_predictions_dir,
            expected_stage="predictions",
            allowed_prefixes=("validation/",),
            expected_h4_manifest_sha256=h4_info["manifest_sha256"],
            expected_data_id=expected_data_id if mode == "production" else None,
        )
        # Verify upstream link from predictions to inputs manifest
        up_inp = (h5_preds_info.get("upstream") or {}).get("inputs")
        if up_inp and up_inp != h5_inputs_info["manifest_sha256"]:
            raise ContractError(
                f"H5 predictions upstream inputs digest mismatch: "
                f"{up_inp} != {h5_inputs_info['manifest_sha256']}"
            )
        fingerprint_items.append(("h5_preds_manifest", h5_preds_info["manifest_sha256"]))
        for f in h5_preds_info["consumed_files"]:
            fingerprint_items.append((f"h5_preds:{f['rel_path']}", f["sha256"]))

    # 4. Load H5 validation features (projected columns)
    inp_paths = [Path(f["abs_path"]) for f in h5_inputs_info["consumed_files"]]
    if mode == "production" and len(inp_paths) != EXPECTED_VALIDATION_PARTITIONS:
        raise ContractError(
            f"Expected {EXPECTED_VALIDATION_PARTITIONS} H5 validation input partitions, got {len(inp_paths)}"
        )

    inp_tbl = _read_projected_table(
        inp_paths,
        H5_INPUT_PROJECT_COLS,
        label="h5_inputs",
        schema_validator=_validate_h5_input_schema,
    )
    raw_ids = inp_tbl["sample_id"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    inp_order, sorted_ids = _check_unique_sorted_ids(raw_ids, label="h5_inputs")
    n_rows = int(sorted_ids.size)

    # Extract H5 input columns in sorted sample_id order
    journey_arr = inp_tbl["journey_id"].to_pandas().to_numpy(dtype=object)[inp_order]
    train_arr = inp_tbl["train_no"].to_pandas().to_numpy(dtype=object)[inp_order]
    curr_delay = _arrow_col_to_float64_nullable(inp_tbl["current_delay_min"])[inp_order]
    sched_dur = _arrow_col_to_float64_nullable(inp_tbl["scheduled_segment_duration_min"])[inp_order]
    fog_a = _arrow_col_to_float64_nullable(inp_tbl["fog_a"])[inp_order]
    fog_b = _arrow_col_to_float64_nullable(inp_tbl["fog_b"])[inp_order]
    h5_cov = _arrow_col_to_float64_nullable(inp_tbl["route_weather_coverage"])[inp_order]

    # Spot-check metadata for sample 1200331003008 if present
    curr_stn_col = inp_tbl["current_station_code"].to_pandas().to_numpy(dtype=object)[inp_order]
    dest_stn_col = inp_tbl["destination_station_code"].to_pandas().to_numpy(dtype=object)[inp_order]

    if pd.isna(journey_arr).any() or pd.isna(train_arr).any():
        raise ContractError("Null journey_id or train_no detected in H5 validation inputs")
    if not (np.all(np.isfinite(curr_delay)) and np.all(np.isfinite(sched_dur))):
        raise ContractError("Non-finite current_delay_min or scheduled_segment_duration_min in H5 inputs")

    # Local IST timestamp handling
    ts_series = inp_tbl["prediction_timestamp_ist"].to_pandas().iloc[inp_order]
    if ts_series.isna().any():
        raise ContractError("Null prediction_timestamp_ist detected in H5 inputs")
    if ts_series.dt.tz is None:
        raise ContractError("prediction_timestamp_ist lost timezone information")
    ts_ist = ts_series.dt.tz_convert("Asia/Kolkata")
    date_strs = ts_ist.dt.strftime("%Y-%m-%d").to_numpy(dtype=object)
    ist_hours = ts_ist.dt.hour.to_numpy(dtype=np.int8)
    ist_block_6h = (ist_hours // 6).astype(np.int8)

    # Encode journeys, trains, and sorted IST dates
    journey_codes, n_journeys = encode_int_codes(journey_arr)
    train_codes, n_trains = encode_int_codes(train_arr)
    uniq_dates = sorted(set(str(x) for x in np.unique(date_strs)))
    date_to_code = {d: i for i, d in enumerate(uniq_dates)}
    date_codes = np.array([date_to_code[str(x)] for x in date_strs], dtype=np.int16)

    del inp_tbl, ts_series, ts_ist, date_strs, ist_hours, journey_arr

    if mode == "production":
        if n_rows != EXPECTED_VALIDATION_ROWS:
            raise ContractError(f"Expected {EXPECTED_VALIDATION_ROWS} validation rows, got {n_rows}")
        if n_journeys != EXPECTED_VALIDATION_JOURNEYS:
            raise ContractError(
                f"Expected {EXPECTED_VALIDATION_JOURNEYS} validation journeys, got {n_journeys}"
            )
        if n_trains != EXPECTED_VALIDATION_TRAINS:
            raise ContractError(
                f"Expected {EXPECTED_VALIDATION_TRAINS} validation trains, got {n_trains}"
            )
        if tuple(uniq_dates) != EXPECTED_IST_DATES:
            raise ContractError(
                f"Expected IST dates {EXPECTED_IST_DATES[0]}..{EXPECTED_IST_DATES[-1]} (15 dates), "
                f"got {uniq_dates}"
            )

    # 5. Load V2.2 validation targets and prove exact 1:1 bijection
    target_files = _list_parquet_files(targets_dir, label="targets_validation")
    if mode == "production" and len(target_files) != EXPECTED_VALIDATION_PARTITIONS:
        raise ContractError(
            f"Expected {EXPECTED_VALIDATION_PARTITIONS} target validation partitions, got {len(target_files)}"
        )
    target_hashes = _hash_file_list(target_files)
    for th in target_hashes:
        fingerprint_items.append((f"targets:{th['name']}", th["sha256"]))

    tgt_tbl = _read_projected_table(
        target_files,
        TARGET_PROJECT_COLS,
        label="targets_validation",
        schema_validator=_validate_target_schema,
    )
    tgt_ids_raw = tgt_tbl["sample_id"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    tgt_order, tgt_ids_sorted = _check_unique_sorted_ids(tgt_ids_raw, label="targets_validation")
    _assert_exact_bijection(
        sorted_ids, tgt_ids_sorted, base_label="h5_inputs", other_label="targets_validation"
    )

    actual_delay = _arrow_col_to_float64_nullable(tgt_tbl["target_arrival_delay_min"])[tgt_order]
    target_change = _arrow_col_to_float64_nullable(tgt_tbl["target_delay_change_min"])[tgt_order]
    del tgt_tbl

    if not (np.all(np.isfinite(actual_delay)) and np.all(np.isfinite(target_change))):
        raise ContractError("Non-finite target_arrival_delay_min or target_delay_change_min in targets")

    # Anti-substitution gate: verify target_arrival_delay_min - current_delay_min == target_delay_change_min
    target_change_diff = float(np.max(np.abs((actual_delay - curr_delay) - target_change)))
    if target_change_diff > IDENTITY_TOL:
        raise ContractError(
            f"Swapped/inconsistent truth check failed: max |(target_arrival_delay_min - current_delay_min) "
            f"- target_delay_change_min| = {target_change_diff:.3e} > {IDENTITY_TOL:.1e}"
        )
    # Also confirm negative delays are preserved if present in population
    n_negative_actual = int(np.count_nonzero(actual_delay < 0.0))

    # 6. Load H5 predictions (m0, h4, h5_a, h5_b) if present, else fallback to comparison.parquet
    m0_pred: np.ndarray
    h4_pred: np.ndarray
    h5_a_pred: np.ndarray | None = None
    h5_b_pred: np.ndarray | None = None
    h4_source = "h5_predictions"

    if h5_preds_info is not None:
        pred_paths = [Path(f["abs_path"]) for f in h5_preds_info["consumed_files"]]
        if mode == "production" and len(pred_paths) != EXPECTED_VALIDATION_PARTITIONS:
            raise ContractError(
                f"Expected {EXPECTED_VALIDATION_PARTITIONS} prediction partitions, got {len(pred_paths)}"
            )
        pred_tbl = _read_projected_table(pred_paths, H5_PRED_PROJECT_COLS, label="h5_predictions")
        pred_ids_raw = pred_tbl["sample_id"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        pred_order, pred_ids_sorted = _check_unique_sorted_ids(pred_ids_raw, label="h5_predictions")
        _assert_exact_bijection(
            sorted_ids, pred_ids_sorted, base_label="h5_inputs", other_label="h5_predictions"
        )
        m0_pred = _arrow_col_to_float64_nullable(pred_tbl["m0"])[pred_order]
        h4_pred = _arrow_col_to_float64_nullable(pred_tbl["h4"])[pred_order]
        h5_a_pred = _arrow_col_to_float64_nullable(pred_tbl["h5_a"])[pred_order]
        h5_b_pred = _arrow_col_to_float64_nullable(pred_tbl["h5_b"])[pred_order]
        del pred_tbl

        if not (np.all(np.isfinite(m0_pred)) and np.all(np.isfinite(h4_pred))):
            raise ContractError("Null or non-finite m0 or h4 prediction detected in h5_predictions")
        if not (np.all(np.isfinite(h5_a_pred)) and np.all(np.isfinite(h5_b_pred))):
            raise ContractError("Null or non-finite h5_a or h5_b prediction detected in h5_predictions")

        m0_curr_diff = float(np.max(np.abs(m0_pred - curr_delay)))
        if m0_curr_diff > IDENTITY_TOL:
            raise ContractError(
                f"M0 parity failed: max |m0 - current_delay_min| = {m0_curr_diff:.3e} > {IDENTITY_TOL:.1e}"
            )
    else:
        # Fallback: obtain H4 from verified comparison.parquet; m0 = current_delay_min
        m0_pred = curr_delay.copy()
        m0_curr_diff = 0.0
        comp_h4, comp_audit_fb = _verify_comparison_parquet(
            comparison_path=comparison_path,
            base_sorted_ids=sorted_ids,
            actual_sorted=actual_delay,
            m0_sorted=m0_pred,
            h4_sorted=None,
            mode=mode,
        )
        if comp_h4 is None:
            raise ContractError(
                f"H5 predictions missing and comparison.parquet fallback failed: {comp_audit_fb}"
            )
        h4_pred = comp_h4
        h4_source = "comparison_parquet_fallback"

    # 7. Verify optional comparison.parquet independently
    comp_h4_check, comparison_audit = _verify_comparison_parquet(
        comparison_path=comparison_path,
        base_sorted_ids=sorted_ids,
        actual_sorted=actual_delay,
        m0_sorted=m0_pred,
        h4_sorted=h4_pred,
        mode=mode,
    )
    del comp_h4_check
    if comparison_audit.get("status") == "verified":
        fingerprint_items.append(("comparison_parquet", comparison_audit["sha256"]))

    # 8. Verify benchmark MAE parity (M0 pair MAE, H4 pair MAE, H4 journey MAE)
    m0_pair_mae = float(np.mean(np.abs(actual_delay - m0_pred)))
    h4_abs_err = np.abs(actual_delay - h4_pred)
    h4_pair_mae = float(np.mean(h4_abs_err))
    h4_journey_mae = compute_group_mae(h4_abs_err, journey_codes)
    del h4_abs_err

    benchmark_parity = {
        "m0_pair_mae_measured": m0_pair_mae,
        "m0_pair_mae_expected": BENCHMARK_M0_PAIR_MAE if mode == "production" else None,
        "m0_pair_mae_abs_diff": abs(m0_pair_mae - BENCHMARK_M0_PAIR_MAE) if mode == "production" else None,
        "h4_pair_mae_measured": h4_pair_mae,
        "h4_pair_mae_expected": BENCHMARK_H4_PAIR_MAE if mode == "production" else None,
        "h4_pair_mae_abs_diff": abs(h4_pair_mae - BENCHMARK_H4_PAIR_MAE) if mode == "production" else None,
        "h4_journey_mae_measured": h4_journey_mae,
        "h4_journey_mae_expected": BENCHMARK_H4_JOURNEY_MAE if mode == "production" else None,
        "h4_journey_mae_abs_diff": abs(h4_journey_mae - BENCHMARK_H4_JOURNEY_MAE) if mode == "production" else None,
        "tolerance_min": BENCHMARK_MAE_TOL,
        "passed": True,
    }
    if mode == "production":
        if (
            abs(m0_pair_mae - BENCHMARK_M0_PAIR_MAE) > BENCHMARK_MAE_TOL
            or abs(h4_pair_mae - BENCHMARK_H4_PAIR_MAE) > BENCHMARK_MAE_TOL
            or abs(h4_journey_mae - BENCHMARK_H4_JOURNEY_MAE) > BENCHMARK_MAE_TOL
        ):
            benchmark_parity["passed"] = False
            raise ContractError(
                "Frozen benchmark MAE parity failed: "
                f"M0={m0_pair_mae:.8f} (exp {BENCHMARK_M0_PAIR_MAE:.8f}), "
                f"H4_pair={h4_pair_mae:.8f} (exp {BENCHMARK_H4_PAIR_MAE:.8f}), "
                f"H4_journey={h4_journey_mae:.8f} (exp {BENCHMARK_H4_JOURNEY_MAE:.8f})"
            )

    # 9. Recover weather_v2 raw validation features (projected columns only)
    resolved_wroot, weather_meta = _resolve_weather_root(
        repo_root=repo_root,
        h5_inputs_info=h5_inputs_info,
        weather_root_override=weather_root,
    )
    has_raw_weather = bool(weather_meta["has_raw_weather_shards"] and resolved_wroot is not None)

    curr_fog_wmo_flag = None
    curr_potential_fog_flag = None
    dest_eta_fog_wmo_flag = None
    dest_eta_potential_fog_flag = None
    route_mid_temp_2m_c = None
    route_max_humidity = None
    route_min_dewpoint_depression = None
    route_min_wind_speed = None
    route_fog_fraction = None
    route_max_consecutive_fog_points = None
    route_wmo_fog_fraction = None
    route_max_consecutive_wmo_fog_points = None
    route_weather_coverage = None
    curr_metar_available = None
    curr_metar_visibility_m = None
    curr_metar_cavok_flag = None
    curr_metar_fg_flag = None
    dest_metar_available = None
    dest_metar_visibility_m = None
    dest_metar_cavok_flag = None
    dest_metar_fg_flag = None

    weather_coverage_audit: dict[str, Any] = {}
    weather_hashes: dict[str, list[dict[str, Any]]] = {}

    if has_raw_weather and resolved_wroot is not None:
        wout = resolved_wroot / "output"
        for fn in ("feature_contract_v2.json", "validation_report.json", "worked_examples.json"):
            fp = wout / fn
            if fp.is_file():
                fingerprint_items.append((f"weather_meta:{fn}", sha256_file(fp)))

        # 9a. forecast_features/validation
        ff_files = _list_parquet_files(wout / "forecast_features" / "validation", label="forecast_features")
        if mode == "production" and len(ff_files) != EXPECTED_VALIDATION_PARTITIONS:
            raise ContractError(
                f"Expected {EXPECTED_VALIDATION_PARTITIONS} forecast_features partitions, got {len(ff_files)}"
            )
        weather_hashes["forecast_features"] = _hash_file_list(ff_files)
        for fh in weather_hashes["forecast_features"]:
            fingerprint_items.append((f"forecast:{fh['name']}", fh["sha256"]))

        ff_tbl = _read_projected_table(ff_files, FORECAST_PROJECT_COLS, label="forecast_features")
        ff_ids_raw = ff_tbl["sample_id"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        ff_order, ff_ids_s = _check_unique_sorted_ids(ff_ids_raw, label="forecast_features")
        _assert_exact_bijection(
            sorted_ids, ff_ids_s, base_label="h5_inputs", other_label="forecast_features"
        )
        curr_fog_wmo_flag = _arrow_col_to_float64_nullable(ff_tbl["curr_fog_wmo_flag"])[ff_order]
        curr_potential_fog_flag = _arrow_col_to_float64_nullable(ff_tbl["curr_potential_fog_flag"])[ff_order]
        dest_eta_fog_wmo_flag = _arrow_col_to_float64_nullable(ff_tbl["dest_eta_fog_wmo_flag"])[ff_order]
        dest_eta_potential_fog_flag = _arrow_col_to_float64_nullable(ff_tbl["dest_eta_potential_fog_flag"])[ff_order]
        del ff_tbl

        # Verify shared field consistency: fog_a == dest_eta_potential_fog_flag
        fog_a_mismatch = int(
            np.count_nonzero(
                ~(
                    (np.isnan(fog_a) & np.isnan(dest_eta_potential_fog_flag))
                    | (fog_a == dest_eta_potential_fog_flag)
                )
            )
        )
        if fog_a_mismatch > 0:
            raise ContractError(
                f"Inconsistent shared field: fog_a != dest_eta_potential_fog_flag on {fog_a_mismatch} rows"
            )

        # 9b. route_features/validation
        rf_files = _list_parquet_files(wout / "route_features" / "validation", label="route_features")
        if mode == "production" and len(rf_files) != EXPECTED_VALIDATION_PARTITIONS:
            raise ContractError(
                f"Expected {EXPECTED_VALIDATION_PARTITIONS} route_features partitions, got {len(rf_files)}"
            )
        weather_hashes["route_features"] = _hash_file_list(rf_files)
        for rh in weather_hashes["route_features"]:
            fingerprint_items.append((f"route:{rh['name']}", rh["sha256"]))

        rf_tbl = _read_projected_table(rf_files, ROUTE_PROJECT_COLS, label="route_features")
        rf_ids_raw = rf_tbl["sample_id"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        rf_order, rf_ids_s = _check_unique_sorted_ids(rf_ids_raw, label="route_features")
        _assert_exact_bijection(
            sorted_ids, rf_ids_s, base_label="h5_inputs", other_label="route_features"
        )
        route_mid_temp_2m_c = _arrow_col_to_float64_nullable(rf_tbl["route_mid_temp_2m_c"])[rf_order]
        route_max_humidity = _arrow_col_to_float64_nullable(rf_tbl["route_max_humidity"])[rf_order]
        route_min_dewpoint_depression = _arrow_col_to_float64_nullable(
            rf_tbl["route_min_dewpoint_depression"]
        )[rf_order]
        route_min_wind_speed = _arrow_col_to_float64_nullable(rf_tbl["route_min_wind_speed"])[rf_order]
        route_fog_fraction = _arrow_col_to_float64_nullable(rf_tbl["route_fog_fraction"])[rf_order]
        route_max_consecutive_fog_points = _arrow_col_to_float64_nullable(
            rf_tbl["route_max_consecutive_fog_points"]
        )[rf_order]
        route_wmo_fog_fraction = _arrow_col_to_float64_nullable(rf_tbl["route_wmo_fog_fraction"])[rf_order]
        route_max_consecutive_wmo_fog_points = _arrow_col_to_float64_nullable(
            rf_tbl["route_max_consecutive_wmo_fog_points"]
        )[rf_order]
        route_weather_coverage = _arrow_col_to_float64_nullable(rf_tbl["route_weather_coverage"])[rf_order]
        del rf_tbl

        # Verify shared field consistency: route_weather_coverage between H5 inputs and route_features
        cov_both_nan = np.isnan(h5_cov) & np.isnan(route_weather_coverage)
        cov_both_fin = np.isfinite(h5_cov) & np.isfinite(route_weather_coverage)
        cov_close = np.zeros(n_rows, dtype=bool)
        cov_close[cov_both_nan] = True
        cov_close[cov_both_fin] = np.abs(h5_cov[cov_both_fin] - route_weather_coverage[cov_both_fin]) <= FLOAT32_EQ_TOL
        cov_mismatch = int(np.count_nonzero(~cov_close))
        if cov_mismatch > 0:
            raise ContractError(
                f"Inconsistent shared field: route_weather_coverage differs between H5 inputs and route_features on {cov_mismatch} rows"
            )

        # Verify fog_b matches documented H5 encoding: 0 (frac==0), 1 (0<frac<0.5), 2 (frac>=0.5) when cov>0, else null
        expected_fog_b = np.full(n_rows, np.nan, dtype=np.float64)
        valid_rf = np.isfinite(route_fog_fraction) & np.isfinite(route_weather_coverage) & (route_weather_coverage > 0.0)
        expected_fog_b[valid_rf & (route_fog_fraction == 0.0)] = 0.0
        expected_fog_b[valid_rf & (route_fog_fraction > 0.0) & (route_fog_fraction < 0.5)] = 1.0
        expected_fog_b[valid_rf & (route_fog_fraction >= 0.5)] = 2.0
        fog_b_mismatch = int(
            np.count_nonzero(
                ~((np.isnan(fog_b) & np.isnan(expected_fog_b)) | (fog_b == expected_fog_b))
            )
        )
        if fog_b_mismatch > 0:
            raise ContractError(
                f"Inconsistent shared field: H5 fog_b disagrees with route_fog_fraction bucket on {fog_b_mismatch} rows"
            )

        # 9c. metar_delta_30m/validation
        mf_files = _list_parquet_files(wout / "metar_delta_30m" / "validation", label="metar_delta_30m")
        if mode == "production" and len(mf_files) != EXPECTED_VALIDATION_PARTITIONS:
            raise ContractError(
                f"Expected {EXPECTED_VALIDATION_PARTITIONS} metar_delta_30m partitions, got {len(mf_files)}"
            )
        weather_hashes["metar_delta_30m"] = _hash_file_list(mf_files)
        for mh in weather_hashes["metar_delta_30m"]:
            fingerprint_items.append((f"metar30:{mh['name']}", mh["sha256"]))

        mf_tbl = _read_projected_table(mf_files, METAR_PROJECT_COLS, label="metar_delta_30m")
        mf_ids_raw = mf_tbl["sample_id"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        mf_order, mf_ids_s = _check_unique_sorted_ids(mf_ids_raw, label="metar_delta_30m")
        _assert_exact_bijection(
            sorted_ids, mf_ids_s, base_label="h5_inputs", other_label="metar_delta_30m"
        )
        curr_metar_available = _arrow_col_to_float64_nullable(mf_tbl["curr_metar_available"])[mf_order]
        curr_metar_visibility_m = _arrow_col_to_float64_nullable(mf_tbl["curr_metar_visibility_m"])[mf_order]
        curr_metar_cavok_flag = _arrow_col_to_float64_nullable(mf_tbl["curr_metar_cavok_flag"])[mf_order]
        curr_metar_fg_flag = _arrow_col_to_float64_nullable(mf_tbl["curr_metar_fg_flag"])[mf_order]
        dest_metar_available = _arrow_col_to_float64_nullable(mf_tbl["dest_metar_available"])[mf_order]
        dest_metar_visibility_m = _arrow_col_to_float64_nullable(mf_tbl["dest_metar_visibility_m"])[mf_order]
        dest_metar_cavok_flag = _arrow_col_to_float64_nullable(mf_tbl["dest_metar_cavok_flag"])[mf_order]
        dest_metar_fg_flag = _arrow_col_to_float64_nullable(mf_tbl["dest_metar_fg_flag"])[mf_order]
        del mf_tbl

        # Verify contract null semantics on METAR: unavailable must have NULL visibility/cavok/fg
        curr_unavail_leak = int(
            np.count_nonzero(
                (curr_metar_available != 1.0)
                & (
                    np.isfinite(curr_metar_visibility_m)
                    | np.isfinite(curr_metar_cavok_flag)
                    | np.isfinite(curr_metar_fg_flag)
                )
            )
        )
        dest_unavail_leak = int(
            np.count_nonzero(
                (dest_metar_available != 1.0)
                & (
                    np.isfinite(dest_metar_visibility_m)
                    | np.isfinite(dest_metar_cavok_flag)
                    | np.isfinite(dest_metar_fg_flag)
                )
            )
        )
        if curr_unavail_leak > 0 or dest_unavail_leak > 0:
            raise ContractError(
                f"METAR null rule violation: unavailable rows carry non-null fields "
                f"(curr={curr_unavail_leak}, dest={dest_unavail_leak})"
            )

        # Coverage checks against brief/contract expectations
        measured_cov = {
            "curr_forecast_rows": int(np.count_nonzero(np.isfinite(curr_potential_fog_flag))),
            "dest_eta_forecast_rows": int(np.count_nonzero(np.isfinite(dest_eta_potential_fog_flag))),
            "route_aggregate_rows": int(np.count_nonzero(np.isfinite(route_fog_fraction))),
            "route_midpoint_rows": int(np.count_nonzero(np.isfinite(route_mid_temp_2m_c))),
            "curr_metar_rows": int(np.count_nonzero(curr_metar_available == 1.0)),
            "dest_metar_rows": int(np.count_nonzero(dest_metar_available == 1.0)),
        }
        weather_coverage_audit = {
            "measured": measured_cov,
            "expected": EXPECTED_WEATHER_COVERAGE if mode == "production" else None,
            "matches_expected": (measured_cov == EXPECTED_WEATHER_COVERAGE) if mode == "production" else None,
            "curr_metar_unavail_leak": curr_unavail_leak,
            "dest_metar_unavail_leak": dest_unavail_leak,
            "fog_a_vs_dest_eta_mismatches": fog_a_mismatch,
            "fog_b_vs_route_frac_mismatches": fog_b_mismatch,
            "route_coverage_h5_vs_raw_mismatches": cov_mismatch,
        }
        if mode == "production" and measured_cov != EXPECTED_WEATHER_COVERAGE:
            raise ContractError(
                f"Weather coverage count mismatch vs contract: measured={measured_cov}, expected={EXPECTED_WEATHER_COVERAGE}"
            )

    # 10. Spot-check sample 1200331003008 if present
    spot_idx = int(np.searchsorted(sorted_ids, SPOT_CHECK_SAMPLE_ID))
    spot_check: dict[str, Any] = {"sample_id": SPOT_CHECK_SAMPLE_ID, "present": False}
    if spot_idx < n_rows and int(sorted_ids[spot_idx]) == SPOT_CHECK_SAMPLE_ID:
        spot_check = {
            "sample_id": SPOT_CHECK_SAMPLE_ID,
            "present": True,
            "train_no": str(train_arr[spot_idx]),
            "current_station_code": str(curr_stn_col[spot_idx]),
            "destination_station_code": str(dest_stn_col[spot_idx]),
            "current_delay_min": float(curr_delay[spot_idx]),
            "scheduled_segment_duration_min": float(sched_dur[spot_idx]),
            "actual_arrival_delay_min": float(actual_delay[spot_idx]),
            "h4_pred_min": float(h4_pred[spot_idx]),
            "h4_residual_min": float(actual_delay[spot_idx] - h4_pred[spot_idx]),
            "curr_potential_fog_flag": (
                None
                if curr_potential_fog_flag is None or np.isnan(curr_potential_fog_flag[spot_idx])
                else int(curr_potential_fog_flag[spot_idx])
            ),
            "dest_eta_potential_fog_flag": (
                None
                if dest_eta_potential_fog_flag is None or np.isnan(dest_eta_potential_fog_flag[spot_idx])
                else int(dest_eta_potential_fog_flag[spot_idx])
            ),
            "route_fog_fraction": (
                None
                if route_fog_fraction is None or np.isnan(route_fog_fraction[spot_idx])
                else float(route_fog_fraction[spot_idx])
            ),
            "route_weather_coverage": (
                None
                if route_weather_coverage is None or np.isnan(route_weather_coverage[spot_idx])
                else float(route_weather_coverage[spot_idx])
            ),
        }
        expected_ok = (
            spot_check["train_no"] == "12003"
            and spot_check["current_station_code"] == "CNB"
            and spot_check["destination_station_code"] == "GZB"
            and abs(spot_check["current_delay_min"] - 21.0) <= 1e-6
            and spot_check["curr_potential_fog_flag"] == 0
            and spot_check["dest_eta_potential_fog_flag"] == 0
            and spot_check["route_fog_fraction"] is not None
            and abs(spot_check["route_fog_fraction"] - 0.25) <= 1e-6
            and spot_check["route_weather_coverage"] is not None
            and abs(spot_check["route_weather_coverage"] - 1.0) <= 1e-6
        )
        spot_check["matches_brief_expectation"] = bool(expected_ok)
        if mode == "production" and has_raw_weather and not expected_ok:
            raise ContractError(f"Spot-check sample {SPOT_CHECK_SAMPLE_ID} failed expectation: {spot_check}")

    del curr_stn_col, dest_stn_col

    # Compute deterministic fingerprint over all consumed input hashes
    fp_hasher = hashlib.sha256()
    for key, val in sorted(fingerprint_items):
        fp_hasher.update(f"{key}={val}\n".encode("utf-8"))
    input_fingerprint_sha256 = fp_hasher.hexdigest()

    input_audit: dict[str, Any] = {
        "mode": mode,
        "h4_source": h4_source,
        "h4_artifacts": h4_info,
        "h5_inputs": {
            "manifest_path": h5_inputs_info["manifest_path"],
            "manifest_sha256": h5_inputs_info["manifest_sha256"],
            "run_id": h5_inputs_info["run_id"],
            "data_id": h5_inputs_info["data_id"],
            "partitions": len(h5_inputs_info["consumed_files"]),
            "consumed_files": h5_inputs_info["consumed_files"],
        },
        "h5_predictions": (
            {
                "manifest_path": h5_preds_info["manifest_path"],
                "manifest_sha256": h5_preds_info["manifest_sha256"],
                "run_id": h5_preds_info["run_id"],
                "data_id": h5_preds_info["data_id"],
                "partitions": len(h5_preds_info["consumed_files"]),
                "consumed_files": h5_preds_info["consumed_files"],
            }
            if h5_preds_info is not None
            else {"status": "absent_used_comparison_fallback"}
        ),
        "targets_validation": {
            "dir": str(targets_dir),
            "partitions": len(target_files),
            "files": target_hashes,
            "max_target_change_identity_diff": target_change_diff,
            "negative_actual_delay_rows": n_negative_actual,
        },
        "comparison_parquet": comparison_audit,
        "weather_v2": {
            "resolution": weather_meta,
            "coverage_audit": weather_coverage_audit,
            "partition_hashes": weather_hashes,
        },
        "population": {
            "rows": n_rows,
            "distinct_journeys": n_journeys,
            "distinct_trains": n_trains,
            "ist_dates": list(uniq_dates),
            "n_ist_dates": len(uniq_dates),
            "m0_curr_delay_max_diff": m0_curr_diff,
        },
        "benchmark_parity": benchmark_parity,
        "spot_check_1200331003008": spot_check,
        "input_fingerprint_sha256": input_fingerprint_sha256,
    }

    return ValidationDataset(
        sample_id=sorted_ids,
        journey_codes=journey_codes,
        n_journeys=n_journeys,
        train_no=train_arr,
        train_codes=train_codes,
        n_trains=n_trains,
        date_codes=date_codes,
        date_labels=tuple(uniq_dates),
        ist_block_6h=ist_block_6h,
        current_delay_min=curr_delay,
        scheduled_segment_duration_min=sched_dur,
        actual_arrival_delay_min=actual_delay,
        m0_pred=m0_pred,
        h4_pred=h4_pred,
        h5_a_pred=h5_a_pred,
        h5_b_pred=h5_b_pred,
        fog_a=fog_a,
        fog_b=fog_b,
        h5_route_weather_coverage=h5_cov,
        has_raw_weather=has_raw_weather,
        curr_fog_wmo_flag=curr_fog_wmo_flag,
        curr_potential_fog_flag=curr_potential_fog_flag,
        dest_eta_fog_wmo_flag=dest_eta_fog_wmo_flag,
        dest_eta_potential_fog_flag=dest_eta_potential_fog_flag,
        route_mid_temp_2m_c=route_mid_temp_2m_c,
        route_max_humidity=route_max_humidity,
        route_min_dewpoint_depression=route_min_dewpoint_depression,
        route_min_wind_speed=route_min_wind_speed,
        route_fog_fraction=route_fog_fraction,
        route_max_consecutive_fog_points=route_max_consecutive_fog_points,
        route_wmo_fog_fraction=route_wmo_fog_fraction,
        route_max_consecutive_wmo_fog_points=route_max_consecutive_wmo_fog_points,
        route_weather_coverage=route_weather_coverage,
        curr_metar_available=curr_metar_available,
        curr_metar_visibility_m=curr_metar_visibility_m,
        curr_metar_cavok_flag=curr_metar_cavok_flag,
        curr_metar_fg_flag=curr_metar_fg_flag,
        dest_metar_available=dest_metar_available,
        dest_metar_visibility_m=dest_metar_visibility_m,
        dest_metar_cavok_flag=dest_metar_cavok_flag,
        dest_metar_fg_flag=dest_metar_fg_flag,
        input_audit=input_audit,
        input_fingerprint_sha256=input_fingerprint_sha256,
    )
