"""Frozen H5-v1 weather-adjusted hierarchical shrinkage predictor (inference).

Loads frozen H4 (3B-v1, s=1, k=10) once alongside the training stage's 10 weather tables
(H5-A and H5-B, L5W..L1W), validates all hashes, lineage, schemas, keys, and
ordinary-group membership, then provides:
- ``predict_one``: pure scalar scoring (no target, file, or network dependencies)
- ``predict_batch``: bounded-memory vectorized scoring reusing H4's public
  ``lookup_batch`` and ``predict_from_lookups``/``predict_batch`` APIs
- ``trace_one``: per-level diagnostic trace showing n, m, nw, mw, adjusted median,
  and running correction c across L5 -> L4 -> L3 -> L2 -> L1.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from models.historical.inference.predictor import (
    FEATURE_COLUMNS as H4_FEATURE_COLUMNS,
    HistoricalPredictor,
)
from models.weather.h5.inference.contract import (
    DATA_ID_EXPECTED,
    DELAY_EDGES,
    DURATION_EDGES,
    H4_CANONICAL_ABS_TOL_MIN,
    H4_K,
    H4_MANIFEST_SHA256_EXPECTED,
    H4_MIN_SUPPORT,
    KEY_LOGICAL_TYPES,
    LEVEL_KEYS,
    LEVEL_ORDER,
    LEVEL_TO_BIT,
    LEVEL_WEATHER_FILE,
    PREDICTION_OUTPUT_COLUMNS,
    PROHIBITED_INPUT_COLUMNS,
    RUN_ID,
    VARIANT_CONFIG,
    VARIANTS,
    WEATHER_K,
    WEATHER_MIN_SUPPORT,
    bucket_array,
    bucket_scalar,
)
from models.weather.h5.inference.validator import (
    VerifiedUpstreamStage,
    load_and_validate_weather_table,
    verify_artifacts_stage,
    verify_h4_manifest_hash,
)

# Minimum columns needed by H5Predictor.predict_one / predict_batch.
REQUIRED_SCORING_COLUMNS: tuple[str, ...] = (
    "train_no",
    "train_type_normalized",
    "current_station_code",
    "destination_station_code",
    "current_zone",
    "destination_zone",
    "current_delay_min",
    "scheduled_segment_duration_min",
)

ALLOWED_SCORING_COLUMNS: frozenset[str] = frozenset(
    {
        "sample_id",
        "journey_id",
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
        "prediction_timestamp_ist",
        "journey_date",
        "fog_a",
        "fog_b",
        "route_weather_coverage",
    }
)


def _normalize_optional_string(value: Any, name: str) -> str | None:
    if value is None or value is pd.NA or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, str):
        return None if value.strip() == "" else value
    raise ValueError(f"Field {name!r} must be string or null, got {type(value).__name__} ({value!r}).")


def _normalize_string_series_fast(series: pd.Series, name: str) -> pd.Series:
    if len(series) == 0:
        return pd.Series([], dtype="string", index=series.index)
    dtype = series.dtype
    if pd.api.types.is_string_dtype(dtype) and dtype != object:
        s = series.astype("string")
        blank = s.str.strip().eq("").fillna(False)
        if blank.any():
            s = s.mask(blank, pd.NA)
        return s
    out: list[str | None] = []
    for item in series.tolist():
        out.append(_normalize_optional_string(item, name))
    return pd.Series(out, dtype="string", index=series.index)


def _parse_weather_scalar(value: Any, name: str) -> int | None:
    """Parse a scalar weather category for predict_one.

    Returns an int8 category or None. Rejects corrupt types (booleans, strings,
    non-integer floats, infinities). Unseen integer categories are returned as int
    so they fall back naturally (no table match) without failing.
    """
    if value is None or value is pd.NA:
        return None
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"Weather field {name!r} cannot be boolean ({value!r}).")
    if isinstance(value, (int, np.integer)):
        iv = int(value)
        if iv < -128 or iv > 127:
            raise ValueError(f"Weather field {name!r} out of int8 range: {iv}.")
        return iv
    if isinstance(value, (float, np.floating)):
        fv = float(value)
        if math.isnan(fv):
            return None
        if not math.isfinite(fv) or math.floor(fv) != fv:
            raise ValueError(f"Weather field {name!r} must be integer or null, got {value!r}.")
        iv = int(fv)
        if iv < -128 or iv > 127:
            raise ValueError(f"Weather field {name!r} out of int8 range: {iv}.")
        return iv
    raise ValueError(
        f"Weather field {name!r} must be int8 or null, got {type(value).__name__} ({value!r})."
    )


def _parse_weather_series(series: pd.Series, name: str) -> pd.Series:
    """Parse a batch weather category Series into nullable pandas Int8.

    Rejects corrupt types; allows unseen int8 categories so they fall back cleanly
    to no weather match during scoring.
    """
    if len(series) == 0:
        return pd.Series([], dtype="Int8", index=series.index)
    if pd.api.types.is_bool_dtype(series.dtype):
        raise ValueError(f"Weather column {name!r} cannot be boolean.")
    if isinstance(series.dtype, pd.Int8Dtype) or series.dtype == np.int8:
        return series.astype("Int8")
    if pd.api.types.is_integer_dtype(series.dtype):
        non_null = series.dropna().to_numpy(dtype=np.int64, copy=False)
        if np.any((non_null < -128) | (non_null > 127)):
            raise ValueError(f"Weather column {name!r} has values outside int8 range.")
        return series.astype("Int8")
    if pd.api.types.is_float_dtype(series.dtype):
        arr = series.to_numpy(dtype=np.float64, na_value=np.nan)
        non_null = arr[~np.isnan(arr)]
        if not np.all(np.isfinite(non_null)):
            raise ValueError(f"Weather column {name!r} contains infinite values.")
        if np.any(np.floor(non_null) != non_null):
            raise ValueError(f"Weather column {name!r} contains non-integer floats.")
        if np.any((non_null < -128) | (non_null > 127)):
            raise ValueError(f"Weather column {name!r} has values outside int8 range.")
        return pd.Series(
            [pd.NA if np.isnan(v) else int(v) for v in arr],
            dtype="Int8",
            index=series.index,
        )
    parsed = [
        pd.NA if (v := _parse_weather_scalar(item, name)) is None else v
        for item in series.tolist()
    ]
    return pd.Series(parsed, dtype="Int8", index=series.index)


def _parse_coverage_scalar(value: Any) -> float | None:
    if value is None or value is pd.NA:
        return None
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"route_weather_coverage cannot be boolean ({value!r}).")
    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(
            f"route_weather_coverage must be float64 or null, got {type(value).__name__} ({value!r})."
        )
    fv = float(value)
    if math.isnan(fv):
        return None
    if not math.isfinite(fv) or fv < 0.0 or fv > 1.0:
        raise ValueError(f"route_weather_coverage must be finite in [0, 1], got {fv!r}.")
    return fv


def _build_h4_feature_frame(
    sample_ids: np.ndarray,
    train_no: pd.Series,
    train_type: pd.Series,
    curr_stn: pd.Series,
    dest_stn: pd.Series,
    curr_zone: pd.Series,
    dest_zone: pd.Series,
    current_delay: np.ndarray,
    sched_duration: np.ndarray,
    delay_bucket: np.ndarray,
    duration_bucket: np.ndarray,
) -> pd.DataFrame:
    """Build the exact 14-column DataFrame required by HistoricalPredictor.lookup_batch.

    H4's contract validates ``journey_id``, ``trigger_id``, ``destination_event_id`` as
    int64 IDs for contract integrity only (never used for estimation). Input preparation stores
    ``journey_id`` as a string and omits trigger/destination event IDs, so we pass
    deterministic zero int64 placeholders for those three unused audit-ID columns while
    preserving exact ``sample_id``, all 8 approved predictors, and both bucket columns.
    """
    n_rows = len(sample_ids)
    zeros = np.zeros(n_rows, dtype=np.int64)
    return pd.DataFrame(
        {
            "sample_id": pd.Series(sample_ids, dtype="int64"),
            "journey_id": pd.Series(zeros, dtype="int64"),
            "trigger_id": pd.Series(zeros, dtype="int64"),
            "destination_event_id": pd.Series(zeros, dtype="int64"),
            "train_no": train_no.reset_index(drop=True),
            "train_type_normalized": train_type.reset_index(drop=True),
            "current_station_code": curr_stn.reset_index(drop=True),
            "destination_station_code": dest_stn.reset_index(drop=True),
            "current_delay_min": pd.Series(current_delay, dtype="float64"),
            "scheduled_segment_duration_min": pd.Series(sched_duration, dtype="float64"),
            "current_zone": curr_zone.reset_index(drop=True),
            "destination_zone": dest_zone.reset_index(drop=True),
            "delay_bucket": pd.Series(delay_bucket, dtype="int8"),
            "duration_bucket": pd.Series(duration_bucket, dtype="int8"),
        },
        columns=list(H4_FEATURE_COLUMNS),
    )


def _empty_prediction_output() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "sample_id": pd.Series([], dtype="int64"),
            "m0": pd.Series([], dtype="float64"),
            "h4": pd.Series([], dtype="float64"),
            "h5_a": pd.Series([], dtype="float64"),
            "h5_b": pd.Series([], dtype="float64"),
            "mask_a": pd.Series([], dtype="uint8"),
            "mask_b": pd.Series([], dtype="uint8"),
            "l1_support": pd.Series([], dtype="int64"),
        },
        columns=list(PREDICTION_OUTPUT_COLUMNS),
    )


class H5Predictor:
    """Frozen H5-v1 inference engine (M0, canonical H4_s1_k10, H5-A, H5-B).

    Parameters
    ----------
    h4_dir:
        Path to frozen H4 artifacts directory containing manifest.json and L1..L5.parquet.
    artifacts_dir:
        Path to the training stage's published H5 artifacts directory containing manifest.json,
        H5-A/L5W..L1W.parquet, and H5-B/L5W..L1W.parquet.
    expected_data_id:
        Expected dataset identity string (default: Stage 3C production data_id).
        Set to None only for synthetic fixtures via :meth:`from_fixture`.
    expected_h4_manifest_sha256:
        Expected SHA-256 of H4 manifest.json (default: production H4 manifest hash).
    expected_inputs_manifest_sha256:
        Optional SHA-256 of the input-preparation stage's inputs manifest.json to verify consistent ancestry.
    expected_run_id:
        Expected run_id in the training stage's manifest (default: ``h5_v1``).
    require_production_h4_rows:
        Passed through to ``HistoricalPredictor`` (True for production, False for fixtures).
    """

    def __init__(
        self,
        h4_dir: str | Path,
        artifacts_dir: str | Path,
        *,
        expected_data_id: str | None = DATA_ID_EXPECTED,
        expected_h4_manifest_sha256: str | None = H4_MANIFEST_SHA256_EXPECTED,
        expected_inputs_manifest_sha256: str | None = None,
        expected_run_id: str | None = RUN_ID,
        require_production_h4_rows: bool = True,
    ) -> None:
        self._h4_dir = Path(h4_dir).resolve()
        self._artifacts_dir = Path(artifacts_dir).resolve()

        # 1. Verify H4 manifest SHA-256 on disk and load H4 once via its public class.
        self._h4_manifest_sha256 = verify_h4_manifest_hash(
            self._h4_dir,
            expected_h4_manifest_sha256=expected_h4_manifest_sha256,
        )
        self._h4 = HistoricalPredictor(
            self._h4_dir,
            require_production_training_rows=require_production_h4_rows,
        )
        if self._h4.model_identity.lower() != self._h4_manifest_sha256:
            raise ValueError(
                "H4 manifest digest changed during loading: "
                f"expected {self._h4_manifest_sha256}, loaded {self._h4.model_identity}."
            )

        # 2. Verify training artifacts manifest, H4 dependency match, ancestry, and file hashes.
        self._artifacts_stage: VerifiedUpstreamStage = verify_artifacts_stage(
            self._artifacts_dir,
            expected_data_id=expected_data_id,
            expected_h4_manifest_sha256=self._h4_manifest_sha256,
            expected_inputs_manifest_sha256=expected_inputs_manifest_sha256,
            expected_run_id=expected_run_id,
        )

        # 3. Load and validate all 10 weather tables against schema, keys, domains, counts,
        #    medians, and ordinary H4 table membership.
        self._weather_tables: dict[str, dict[str, pd.DataFrame]] = {v: {} for v in VARIANTS}
        self._weather_lookup_frames: dict[str, dict[str, pd.DataFrame]] = {v: {} for v in VARIANTS}
        self._weather_single_indexes: dict[
            str, dict[str, dict[tuple[Any, ...], tuple[int, float]]]
        ] = {v: {} for v in VARIANTS}
        self._ordinary_single_indexes: dict[str, dict[tuple[Any, ...], tuple[int, float]]] = {}

        # Read H4 ordinary tables once for weather-key membership validation and scalar lookups.
        ordinary_tables: dict[str, pd.DataFrame] = {}
        for level in LEVEL_ORDER:
            # Access validated table loaded by HistoricalPredictor.
            ord_df = self._h4._tables[level]  # noqa: SLF001 - validated read-only reference
            ordinary_tables[level] = ord_df
            self._ordinary_single_indexes[level] = self._h4._single_indexes[level]  # noqa: SLF001

        for variant in VARIANTS:
            subdir = VARIANT_CONFIG[variant]["subdir"]
            for level in LEVEL_ORDER:
                rel_path = f"{subdir}/{LEVEL_WEATHER_FILE[level]}"
                entry = self._artifacts_stage.files_by_rel[rel_path]
                wdf = load_and_validate_weather_table(
                    variant=variant,
                    level=level,
                    entry=entry,
                    ordinary_table=ordinary_tables[level],
                )
                self._weather_tables[variant][level] = wdf

                key_cols = list(LEVEL_KEYS[level])
                lkp = wdf[key_cols + ["weather_bucket", "journey_count", "median_change"]].copy()
                lkp = lkp.rename(
                    columns={
                        "journey_count": "_w_journey_count",
                        "median_change": "_w_median_change",
                    }
                )
                self._weather_lookup_frames[variant][level] = lkp
                self._weather_single_indexes[variant][level] = self._build_weather_index(
                    level, wdf
                )

    @classmethod
    def from_fixture(
        cls,
        h4_dir: str | Path,
        artifacts_dir: str | Path,
        *,
        expected_data_id: str | None = None,
        expected_h4_manifest_sha256: str | None = None,
        expected_inputs_manifest_sha256: str | None = None,
        expected_run_id: str | None = RUN_ID,
    ) -> "H5Predictor":
        """Load H5Predictor against a synthetic test fixture (all integrity checks active)."""
        return cls(
            h4_dir=h4_dir,
            artifacts_dir=artifacts_dir,
            expected_data_id=expected_data_id,
            expected_h4_manifest_sha256=expected_h4_manifest_sha256,
            expected_inputs_manifest_sha256=expected_inputs_manifest_sha256,
            expected_run_id=expected_run_id,
            require_production_h4_rows=False,
        )

    @property
    def h4_dir(self) -> Path:
        return self._h4_dir

    @property
    def artifacts_dir(self) -> Path:
        return self._artifacts_dir

    @property
    def h4_manifest_sha256(self) -> str:
        return self._h4_manifest_sha256

    @property
    def artifacts_stage(self) -> VerifiedUpstreamStage:
        return self._artifacts_stage

    @property
    def data_id(self) -> str:
        return self._artifacts_stage.data_id

    @property
    def h4_predictor(self) -> HistoricalPredictor:
        return self._h4

    def weather_table_summary(self) -> dict[str, dict[str, dict[str, int]]]:
        """Return group counts and eligible (nw>=3) group counts for all 10 weather tables."""
        out: dict[str, dict[str, dict[str, int]]] = {}
        for variant in VARIANTS:
            out[variant] = {}
            for level in LEVEL_ORDER:
                wdf = self._weather_tables[variant][level]
                jc = wdf["journey_count"].to_numpy(dtype=np.int64, copy=False)
                out[variant][level] = {
                    "rows": int(len(wdf)),
                    "eligible_groups_ge_3": int(np.sum(jc >= WEATHER_MIN_SUPPORT)),
                    "ineligible_groups_lt_3": int(np.sum(jc < WEATHER_MIN_SUPPORT)),
                }
        return out

    @staticmethod
    def _build_weather_index(
        level: str, df: pd.DataFrame
    ) -> dict[tuple[Any, ...], tuple[int, float]]:
        if len(df) == 0:
            return {}
        key_cols = LEVEL_KEYS[level]
        col_lists = [
            df[col].tolist() if KEY_LOGICAL_TYPES[col] == "string" else df[col].astype(int).tolist()
            for col in key_cols
        ]
        wb_list = df["weather_bucket"].astype(int).tolist()
        jc_list = df["journey_count"].tolist()
        mc_list = df["median_change"].tolist()
        index: dict[tuple[Any, ...], tuple[int, float]] = {}
        for idx in range(len(df)):
            key = tuple(col_list[idx] for col_list in col_lists) + (wb_list[idx],)
            index[key] = (int(jc_list[idx]), float(mc_list[idx]))
        return index

    def _validate_single_record(
        self, record: Mapping[str, Any] | pd.Series | pd.DataFrame
    ) -> dict[str, Any]:
        if isinstance(record, pd.DataFrame):
            if len(record) != 1:
                raise ValueError(
                    f"predict_one requires a 1-row DataFrame, got {len(record)} rows."
                )
            rec = {c: record.iloc[0][c] for c in record.columns}
        elif isinstance(record, pd.Series):
            rec = record.to_dict()
        elif isinstance(record, Mapping):
            rec = dict(record)
        else:
            raise TypeError(
                f"predict_one expects Mapping, Series, or 1-row DataFrame, got {type(record).__name__}."
            )

        keys_set = set(rec.keys())
        prohibited = sorted(keys_set & PROHIBITED_INPUT_COLUMNS)
        if prohibited:
            raise ValueError(f"Prohibited columns in predict_one input: {prohibited}")
        unexpected = sorted(keys_set - ALLOWED_SCORING_COLUMNS)
        if unexpected:
            raise ValueError(f"Unexpected columns in predict_one input: {unexpected}")
        missing = sorted(set(REQUIRED_SCORING_COLUMNS) - keys_set)
        if missing:
            raise ValueError(f"Missing required columns in predict_one input: {missing}")

        has_sample_id = "sample_id" in rec
        sample_id_val: int | None = None
        if has_sample_id:
            raw_sid = rec["sample_id"]
            if isinstance(raw_sid, (bool, np.bool_)) or not isinstance(raw_sid, (int, np.integer)):
                raise ValueError(f"sample_id must be signed int64, got {raw_sid!r}.")
            sample_id_val = int(raw_sid)
            if sample_id_val < -(2**63) or sample_id_val > (2**63 - 1):
                raise ValueError(f"sample_id overflows int64: {sample_id_val}")

        raw_delay = rec["current_delay_min"]
        if isinstance(raw_delay, (bool, np.bool_)) or not isinstance(
            raw_delay, (int, float, np.integer, np.floating)
        ):
            raise ValueError(f"current_delay_min must be a finite number, got {raw_delay!r}.")
        current_delay = float(raw_delay)
        if not math.isfinite(current_delay):
            raise ValueError(f"current_delay_min must be finite, got {raw_delay!r}.")

        raw_dur = rec["scheduled_segment_duration_min"]
        if isinstance(raw_dur, (bool, np.bool_)) or not isinstance(
            raw_dur, (int, float, np.integer, np.floating)
        ):
            raise ValueError(
                f"scheduled_segment_duration_min must be a finite number, got {raw_dur!r}."
            )
        sched_dur = float(raw_dur)
        if not math.isfinite(sched_dur) or sched_dur < 0.0:
            raise ValueError(
                f"scheduled_segment_duration_min must be finite and >= 0, got {raw_dur!r}."
            )

        delay_b = bucket_scalar(current_delay, DELAY_EDGES)
        dur_b = bucket_scalar(sched_dur, DURATION_EDGES)

        if "delay_bucket" in rec and rec["delay_bucket"] is not None:
            raw_db = rec["delay_bucket"]
            if isinstance(raw_db, (bool, np.bool_)) or not isinstance(raw_db, (int, np.integer)):
                raise ValueError(f"delay_bucket must be integer, got {raw_db!r}.")
            if int(raw_db) != delay_b:
                raise ValueError(
                    f"delay_bucket mismatch: delay={current_delay!r} expects {delay_b}, got {int(raw_db)}."
                )
        if "duration_bucket" in rec and rec["duration_bucket"] is not None:
            raw_ub = rec["duration_bucket"]
            if isinstance(raw_ub, (bool, np.bool_)) or not isinstance(raw_ub, (int, np.integer)):
                raise ValueError(f"duration_bucket must be integer, got {raw_ub!r}.")
            if int(raw_ub) != dur_b:
                raise ValueError(
                    f"duration_bucket mismatch: duration={sched_dur!r} expects {dur_b}, got {int(raw_ub)}."
                )

        train_no = _normalize_optional_string(rec["train_no"], "train_no")
        train_type = _normalize_optional_string(
            rec["train_type_normalized"], "train_type_normalized"
        )
        curr_stn = _normalize_optional_string(rec["current_station_code"], "current_station_code")
        dest_stn = _normalize_optional_string(
            rec["destination_station_code"], "destination_station_code"
        )
        curr_zone = _normalize_optional_string(rec["current_zone"], "current_zone")
        dest_zone = _normalize_optional_string(rec["destination_zone"], "destination_zone")

        fog_a = _parse_weather_scalar(rec.get("fog_a"), "fog_a")
        fog_b = _parse_weather_scalar(rec.get("fog_b"), "fog_b")
        cov = _parse_coverage_scalar(rec.get("route_weather_coverage"))
        if fog_b is not None and "route_weather_coverage" in rec and (cov is None or cov <= 0.0):
            raise ValueError(
                f"Invalid H5-B input: non-null fog_b={fog_b} with route_weather_coverage={cov!r}."
            )

        return {
            "has_sample_id": has_sample_id,
            "sample_id": sample_id_val,
            "train_no": train_no,
            "train_type_normalized": train_type,
            "current_station_code": curr_stn,
            "destination_station_code": dest_stn,
            "current_zone": curr_zone,
            "destination_zone": dest_zone,
            "current_delay_min": current_delay,
            "scheduled_segment_duration_min": sched_dur,
            "delay_bucket": delay_b,
            "duration_bucket": dur_b,
            "fog_a": fog_a,
            "fog_b": fog_b,
            "route_weather_coverage": cov,
        }

    def trace_one(
        self, record: Mapping[str, Any] | pd.Series | pd.DataFrame
    ) -> dict[str, Any]:
        """Score a single record and return full per-level trace for H4, H5-A, and H5-B."""
        p = self._validate_single_record(record)
        current_delay = p["current_delay_min"]
        m0 = current_delay

        # Canonical H4_s1_k10 via public HistoricalPredictor.predict_one.
        h4_req: dict[str, Any] = {
            "train_no": p["train_no"],
            "train_type_normalized": p["train_type_normalized"],
            "current_station_code": p["current_station_code"],
            "destination_station_code": p["destination_station_code"],
            "current_zone": p["current_zone"],
            "destination_zone": p["destination_zone"],
            "current_delay_min": current_delay,
            "scheduled_segment_duration_min": p["scheduled_segment_duration_min"],
            "delay_bucket": p["delay_bucket"],
            "duration_bucket": p["duration_bucket"],
        }
        if p["has_sample_id"]:
            h4_req["sample_id"] = p["sample_id"]
        h4_canonical = float(
            self._h4.predict_one(h4_req, variant="H4", min_support=H4_MIN_SUPPORT, k=H4_K)[
                "predicted_delay_min"
            ]
        )

        # Traverse L5 -> L4 -> L3 -> L2 -> L1 for no-weather branch, H5-A, and H5-B.
        c_h4 = 0.0
        c_a = 0.0
        c_b = 0.0
        mask_a = 0
        mask_b = 0
        l1_support = 0
        levels_trace: list[dict[str, Any]] = []

        for level in LEVEL_ORDER:
            key_cols = LEVEL_KEYS[level]
            ord_key = tuple(p[c] for c in key_cols)
            ord_stat = (
                None if any(v is None for v in ord_key) else self._ordinary_single_indexes[level].get(ord_key)
            )

            if ord_stat is None or ord_stat[0] < H4_MIN_SUPPORT:
                levels_trace.append(
                    {
                        "level": level,
                        "ordinary_present": False,
                        "n": 0,
                        "m": None,
                        "h4_c_after": c_h4,
                        "H5-A": {
                            "weather_bucket": p["fog_a"],
                            "nw": 0,
                            "mw": None,
                            "eligible": False,
                            "adjusted_median": None,
                            "c_after": c_a,
                        },
                        "H5-B": {
                            "weather_bucket": p["fog_b"],
                            "nw": 0,
                            "mw": None,
                            "eligible": False,
                            "adjusted_median": None,
                            "c_after": c_b,
                        },
                    }
                )
                continue

            n_ord, m_ord = ord_stat
            if level == "L1":
                l1_support = int(n_ord)

            w_outer = n_ord / (n_ord + H4_K)
            c_h4 = w_outer * m_ord + (1.0 - w_outer) * c_h4

            bit = 1 << LEVEL_TO_BIT[level]
            variant_steps: dict[str, dict[str, Any]] = {}

            for variant, fog_val, c_prev in (
                ("H5-A", p["fog_a"], c_a),
                ("H5-B", p["fog_b"], c_b),
            ):
                nw = 0
                mw: float | None = None
                eligible = False
                adjusted = m_ord

                if fog_val is not None:
                    w_stat = self._weather_single_indexes[variant][level].get(ord_key + (fog_val,))
                    if w_stat is not None:
                        nw, mw = w_stat
                        if nw >= WEATHER_MIN_SUPPORT:
                            eligible = True
                            adjusted = m_ord + (nw / (nw + WEATHER_K)) * (mw - m_ord)

                c_next = w_outer * adjusted + (1.0 - w_outer) * c_prev
                if variant == "H5-A":
                    c_a = c_next
                    if eligible:
                        mask_a |= bit
                else:
                    c_b = c_next
                    if eligible:
                        mask_b |= bit

                variant_steps[variant] = {
                    "weather_bucket": fog_val,
                    "nw": int(nw),
                    "mw": None if mw is None else float(mw),
                    "eligible": bool(eligible),
                    "adjusted_median": float(adjusted),
                    "c_after": float(c_next),
                }

            levels_trace.append(
                {
                    "level": level,
                    "ordinary_present": True,
                    "n": int(n_ord),
                    "m": float(m_ord),
                    "outer_w": float(w_outer),
                    "h4_c_after": float(c_h4),
                    "H5-A": variant_steps["H5-A"],
                    "H5-B": variant_steps["H5-B"],
                }
            )

        h4_noweather = current_delay + c_h4
        if abs(h4_noweather - h4_canonical) > H4_CANONICAL_ABS_TOL_MIN:
            raise RuntimeError(
                f"No-weather branch diverged from canonical H4_s1_k10: "
                f"canonical={h4_canonical!r}, noweather={h4_noweather!r}, "
                f"diff={abs(h4_noweather - h4_canonical)!r}."
            )

        h5_a = current_delay + c_a
        h5_b = current_delay + c_b
        for name, val in (("m0", m0), ("h4", h4_canonical), ("h5_a", h5_a), ("h5_b", h5_b)):
            if not math.isfinite(val):
                raise RuntimeError(f"Non-finite prediction produced for {name}: {val!r}")

        if mask_a == 0 and abs(h5_a - h4_canonical) > H4_CANONICAL_ABS_TOL_MIN:
            raise RuntimeError(
                f"Zero-mask H5-A != H4: h5_a={h5_a!r}, h4={h4_canonical!r}."
            )
        if mask_b == 0 and abs(h5_b - h4_canonical) > H4_CANONICAL_ABS_TOL_MIN:
            raise RuntimeError(
                f"Zero-mask H5-B != H4: h5_b={h5_b!r}, h4={h4_canonical!r}."
            )

        prediction: dict[str, Any] = {}
        if p["has_sample_id"]:
            prediction["sample_id"] = int(p["sample_id"])
        prediction.update(
            {
                "m0": float(m0),
                "h4": float(h4_canonical),
                "h5_a": float(h5_a),
                "h5_b": float(h5_b),
                "mask_a": int(mask_a),
                "mask_b": int(mask_b),
                "l1_support": int(l1_support),
            }
        )
        return {
            "prediction": prediction,
            "current_delay_min": float(current_delay),
            "delay_bucket": int(p["delay_bucket"]),
            "duration_bucket": int(p["duration_bucket"]),
            "fog_a": p["fog_a"],
            "fog_b": p["fog_b"],
            "route_weather_coverage": p["route_weather_coverage"],
            "levels": levels_trace,
        }

    def predict_one(
        self, record: Mapping[str, Any] | pd.Series | pd.DataFrame
    ) -> dict[str, Any]:
        """Score a single sample record with no target, file, or network dependencies."""
        return self.trace_one(record)["prediction"]

    def predict_batch(
        self,
        features: pd.DataFrame,
        *,
        chunk_size: int = 250_000,
    ) -> pd.DataFrame:
        """Score a batch of rows in bounded memory, preserving sample order and unique IDs.

        Uses ``HistoricalPredictor.lookup_batch`` and ``HistoricalPredictor.predict_from_lookups``
        (with ``min_support=1, k=10.0``) for canonical H4, verifies the no-weather branch
        against canonical H4 on every single row within ``1e-9`` minutes, and computes
        H5-A and H5-B with exact bitmasks and ``l1_support``.
        """
        if not isinstance(features, pd.DataFrame):
            raise TypeError(
                f"features must be a pandas DataFrame, got {type(features).__name__}."
            )
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
            raise ValueError(f"chunk_size must be a positive integer, got {chunk_size!r}.")

        cols = list(features.columns)
        if len(cols) != len(set(cols)):
            raise ValueError("features DataFrame contains duplicate column names.")
        prohibited = sorted(set(cols) & PROHIBITED_INPUT_COLUMNS)
        if prohibited:
            raise ValueError(f"Prohibited columns present in features: {prohibited}")
        unexpected = sorted(set(cols) - ALLOWED_SCORING_COLUMNS)
        if unexpected:
            raise ValueError(f"Unexpected columns present in features: {unexpected}")
        missing = sorted((set(REQUIRED_SCORING_COLUMNS) | {"sample_id"}) - set(cols))
        if missing:
            raise ValueError(f"features DataFrame missing required columns: {missing}")

        n_rows = len(features)
        if n_rows == 0:
            return _empty_prediction_output()

        # Verify unique signed int64 sample_ids across the full batch before chunking.
        sid_series = features["sample_id"]
        if pd.api.types.is_bool_dtype(sid_series.dtype) or sid_series.isna().any():
            raise ValueError("features['sample_id'] must be non-null int64.")
        if not pd.api.types.is_integer_dtype(sid_series.dtype) or pd.api.types.is_unsigned_integer_dtype(
            sid_series.dtype
        ):
            raise ValueError(
                f"features['sample_id'] must be signed integer, got {sid_series.dtype}."
            )
        all_sids = sid_series.to_numpy(dtype=np.int64, copy=False)
        if len(np.unique(all_sids)) != n_rows:
            raise ValueError("features['sample_id'] contains duplicate IDs.")

        if n_rows <= chunk_size:
            return self._score_chunk(features)

        parts: list[pd.DataFrame] = []
        for start in range(0, n_rows, chunk_size):
            end = min(start + chunk_size, n_rows)
            parts.append(self._score_chunk(features.iloc[start:end]))

        out = pd.concat(parts, ignore_index=True)
        if len(out) != n_rows or not np.array_equal(
            out["sample_id"].to_numpy(dtype=np.int64, copy=False), all_sids
        ):
            raise RuntimeError("Batch concatenation failed sample_id order preservation.")
        return out

    def _score_chunk(self, chunk: pd.DataFrame) -> pd.DataFrame:
        n_rows = len(chunk)
        sample_ids = chunk["sample_id"].to_numpy(dtype=np.int64, copy=True)

        if pd.api.types.is_bool_dtype(chunk["current_delay_min"].dtype):
            raise ValueError("current_delay_min cannot be boolean.")
        current_delay = chunk["current_delay_min"].to_numpy(dtype=np.float64, na_value=np.nan)
        if not np.all(np.isfinite(current_delay)):
            raise ValueError("current_delay_min contains NaN or infinite values.")

        if pd.api.types.is_bool_dtype(chunk["scheduled_segment_duration_min"].dtype):
            raise ValueError("scheduled_segment_duration_min cannot be boolean.")
        sched_dur = chunk["scheduled_segment_duration_min"].to_numpy(
            dtype=np.float64, na_value=np.nan
        )
        if not np.all(np.isfinite(sched_dur)) or np.any(sched_dur < 0.0):
            raise ValueError("scheduled_segment_duration_min must be finite and >= 0.")

        exp_delay_b = bucket_array(current_delay, DELAY_EDGES)
        if "delay_bucket" in chunk.columns:
            if pd.api.types.is_bool_dtype(chunk["delay_bucket"].dtype) or chunk["delay_bucket"].isna().any():
                raise ValueError("delay_bucket must be non-null int8.")
            if not pd.api.types.is_integer_dtype(chunk["delay_bucket"].dtype):
                raise ValueError(f"delay_bucket must be integer, got {chunk['delay_bucket'].dtype}.")
            delay_b = chunk["delay_bucket"].to_numpy(dtype=np.int8, copy=False)
            if not np.array_equal(delay_b, exp_delay_b):
                bad = int(np.flatnonzero(delay_b != exp_delay_b)[0])
                raise ValueError(
                    f"delay_bucket mismatch at chunk row {bad}: delay={current_delay[bad]!r} "
                    f"expects {int(exp_delay_b[bad])}, got {int(delay_b[bad])}."
                )
        else:
            delay_b = exp_delay_b

        exp_dur_b = bucket_array(sched_dur, DURATION_EDGES)
        if "duration_bucket" in chunk.columns:
            if pd.api.types.is_bool_dtype(chunk["duration_bucket"].dtype) or chunk["duration_bucket"].isna().any():
                raise ValueError("duration_bucket must be non-null int8.")
            if not pd.api.types.is_integer_dtype(chunk["duration_bucket"].dtype):
                raise ValueError(
                    f"duration_bucket must be integer, got {chunk['duration_bucket'].dtype}."
                )
            dur_b = chunk["duration_bucket"].to_numpy(dtype=np.int8, copy=False)
            if not np.array_equal(dur_b, exp_dur_b):
                bad = int(np.flatnonzero(dur_b != exp_dur_b)[0])
                raise ValueError(
                    f"duration_bucket mismatch at chunk row {bad}: duration={sched_dur[bad]!r} "
                    f"expects {int(exp_dur_b[bad])}, got {int(dur_b[bad])}."
                )
        else:
            dur_b = exp_dur_b

        train_no = _normalize_string_series_fast(chunk["train_no"], "train_no").reset_index(
            drop=True
        )
        train_type = _normalize_string_series_fast(
            chunk["train_type_normalized"], "train_type_normalized"
        ).reset_index(drop=True)
        curr_stn = _normalize_string_series_fast(
            chunk["current_station_code"], "current_station_code"
        ).reset_index(drop=True)
        dest_stn = _normalize_string_series_fast(
            chunk["destination_station_code"], "destination_station_code"
        ).reset_index(drop=True)
        curr_zone = _normalize_string_series_fast(
            chunk["current_zone"], "current_zone"
        ).reset_index(drop=True)
        dest_zone = _normalize_string_series_fast(
            chunk["destination_zone"], "destination_zone"
        ).reset_index(drop=True)

        fog_a = (
            _parse_weather_series(chunk["fog_a"], "fog_a").reset_index(drop=True)
            if "fog_a" in chunk.columns
            else pd.Series([pd.NA] * n_rows, dtype="Int8")
        )
        fog_b = (
            _parse_weather_series(chunk["fog_b"], "fog_b").reset_index(drop=True)
            if "fog_b" in chunk.columns
            else pd.Series([pd.NA] * n_rows, dtype="Int8")
        )

        if "route_weather_coverage" in chunk.columns:
            if pd.api.types.is_bool_dtype(chunk["route_weather_coverage"].dtype):
                raise ValueError("route_weather_coverage cannot be boolean.")
            cov = chunk["route_weather_coverage"].to_numpy(dtype=np.float64, na_value=np.nan)
            cov_valid = ~np.isnan(cov)
            if np.any(~np.isfinite(cov[cov_valid])) or np.any(
                (cov[cov_valid] < 0.0) | (cov[cov_valid] > 1.0)
            ):
                raise ValueError("route_weather_coverage must be finite in [0, 1].")
            fog_b_present = fog_b.notna().to_numpy(dtype=bool)
            if np.any(fog_b_present & (~cov_valid | (cov <= 0.0))):
                bad = int(np.flatnonzero(fog_b_present & (~cov_valid | (cov <= 0.0)))[0])
                raise ValueError(
                    f"H5-B coverage violation at chunk row {bad}: "
                    f"fog_b={fog_b.iloc[bad]!r} with coverage={cov[bad]!r}."
                )

        # Build exact 14-column frame for frozen HistoricalPredictor public API.
        h4_features = _build_h4_feature_frame(
            sample_ids=sample_ids,
            train_no=train_no,
            train_type=train_type,
            curr_stn=curr_stn,
            dest_stn=dest_stn,
            curr_zone=curr_zone,
            dest_zone=dest_zone,
            current_delay=current_delay,
            sched_duration=sched_dur,
            delay_bucket=delay_b,
            duration_bucket=dur_b,
        )

        # Call H4 public APIs: lookup_batch + predict_from_lookups (H4_s1_k10, NOT default s=3).
        lookups = self._h4.lookup_batch(h4_features)
        h4_pred_df = self._h4.predict_from_lookups(
            lookups, variant="H4", min_support=H4_MIN_SUPPORT, k=H4_K
        )
        if len(lookups) != n_rows or not np.array_equal(
            lookups["sample_id"].to_numpy(dtype=np.int64, copy=False), sample_ids
        ):
            raise RuntimeError("H4 lookup_batch altered row count or sample_id order.")
        if len(h4_pred_df) != n_rows or not np.array_equal(
            h4_pred_df["sample_id"].to_numpy(dtype=np.int64, copy=False), sample_ids
        ):
            raise RuntimeError("H4 predict_from_lookups altered row count or sample_id order.")

        h4_canonical = h4_pred_df["predicted_delay_min"].to_numpy(dtype=np.float64, copy=True)
        l1_support = lookups["L1_journey_count"].to_numpy(dtype=np.int64, copy=True)

        # Prepare working key columns for vectorized weather table joins.
        work_keys = pd.DataFrame(
            {
                "_row_pos": np.arange(n_rows, dtype=np.int64),
                "train_no": train_no,
                "train_type_normalized": train_type,
                "current_station_code": curr_stn,
                "destination_station_code": dest_stn,
                "delay_bucket": pd.Series(delay_b, dtype="int8"),
                "duration_bucket": pd.Series(dur_b, dtype="int8"),
            }
        )

        # Independent no-weather branch + H5-A + H5-B across L5 -> L4 -> L3 -> L2 -> L1.
        c_noweather = np.zeros(n_rows, dtype=np.float64)
        c_by_variant: dict[str, np.ndarray] = {
            "H5-A": np.zeros(n_rows, dtype=np.float64),
            "H5-B": np.zeros(n_rows, dtype=np.float64),
        }
        mask_by_variant: dict[str, np.ndarray] = {
            "H5-A": np.zeros(n_rows, dtype=np.uint8),
            "H5-B": np.zeros(n_rows, dtype=np.uint8),
        }
        weather_series_by_variant: dict[str, pd.Series] = {
            "H5-A": fog_a,
            "H5-B": fog_b,
        }

        for level in LEVEL_ORDER:
            n_ord = lookups[f"{level}_journey_count"].to_numpy(dtype=np.int64, copy=False)
            m_ord = lookups[f"{level}_median_change"].to_numpy(dtype=np.float64, copy=False)
            ord_active = n_ord >= H4_MIN_SUPPORT
            if not np.any(ord_active):
                continue

            ord_pos = np.flatnonzero(ord_active)
            n_f = n_ord[ord_pos].astype(np.float64)
            w_outer = n_f / (n_f + H4_K)
            m_active = m_ord[ord_pos]

            # Update independent no-weather branch.
            c_noweather[ord_pos] = w_outer * m_active + (1.0 - w_outer) * c_noweather[ord_pos]

            bit = np.uint8(1 << LEVEL_TO_BIT[level])
            key_cols = list(LEVEL_KEYS[level])

            for variant in VARIANTS:
                w_series = weather_series_by_variant[variant]
                w_table = self._weather_lookup_frames[variant][level]
                adjusted = m_active.copy()

                if len(w_table) > 0:
                    w_notna_on_active = w_series.iloc[ord_pos].notna().to_numpy(dtype=bool)
                    if np.any(w_notna_on_active):
                        local_idx = np.flatnonzero(w_notna_on_active)
                        row_pos_sub = ord_pos[local_idx]
                        sub = work_keys.iloc[row_pos_sub][["_row_pos"] + key_cols].copy()
                        sub["weather_bucket"] = (
                            w_series.iloc[row_pos_sub].to_numpy(dtype=np.int8, copy=False)
                        )
                        merged = sub.merge(
                            w_table,
                            on=key_cols + ["weather_bucket"],
                            how="left",
                            sort=False,
                            validate="many_to_one",
                        )
                        if len(merged) != len(sub):
                            raise RuntimeError(
                                f"Weather left join for {variant}/{level} changed row count "
                                f"from {len(sub)} to {len(merged)}."
                            )
                        if not np.array_equal(
                            merged["_row_pos"].to_numpy(dtype=np.int64, copy=False),
                            row_pos_sub,
                        ):
                            merged = merged.sort_values("_row_pos", kind="mergesort")

                        matched = merged["_w_journey_count"].notna().to_numpy(dtype=bool)
                        if np.any(matched):
                            nw = np.zeros(len(merged), dtype=np.int64)
                            nw[matched] = merged.loc[matched, "_w_journey_count"].to_numpy(
                                dtype=np.int64, copy=False
                            )
                            eligible = nw >= WEATHER_MIN_SUPPORT
                            if np.any(eligible):
                                nw_e = nw[eligible].astype(np.float64)
                                mw_e = merged.loc[eligible, "_w_median_change"].to_numpy(
                                    dtype=np.float64, copy=False
                                )
                                elig_local = local_idx[eligible]
                                m_e = m_active[elig_local]
                                adjusted[elig_local] = m_e + (nw_e / (nw_e + WEATHER_K)) * (
                                    mw_e - m_e
                                )
                                mask_by_variant[variant][ord_pos[elig_local]] |= bit

                c_vec = c_by_variant[variant]
                c_vec[ord_pos] = w_outer * adjusted + (1.0 - w_outer) * c_vec[ord_pos]

        # Verify no-weather branch matches canonical H4_s1_k10 on every single row within 1e-9 min.
        h4_noweather = current_delay + c_noweather
        max_h4_diff = float(np.max(np.abs(h4_noweather - h4_canonical)))
        if not math.isfinite(max_h4_diff) or max_h4_diff > H4_CANONICAL_ABS_TOL_MIN:
            bad = int(np.argmax(np.abs(h4_noweather - h4_canonical)))
            raise RuntimeError(
                f"No-weather branch diverged from canonical H4_s1_k10: "
                f"max_abs_diff={max_h4_diff!r} at sample_id={int(sample_ids[bad])}, "
                f"canonical={h4_canonical[bad]!r}, noweather={h4_noweather[bad]!r}."
            )

        m0 = current_delay.copy()
        h5_a = current_delay + c_by_variant["H5-A"]
        h5_b = current_delay + c_by_variant["H5-B"]
        mask_a = mask_by_variant["H5-A"]
        mask_b = mask_by_variant["H5-B"]

        # Require finite outputs for all four predictions.
        for col_name, arr in (("m0", m0), ("h4", h4_canonical), ("h5_a", h5_a), ("h5_b", h5_b)):
            if not np.all(np.isfinite(arr)):
                raise RuntimeError(f"Non-finite values produced in output column {col_name!r}.")

        # Verify every zero-mask row equals canonical H4 within 1e-9 minutes.
        zero_a = mask_a == 0
        if np.any(zero_a):
            diff_a = float(np.max(np.abs(h5_a[zero_a] - h4_canonical[zero_a])))
            if diff_a > H4_CANONICAL_ABS_TOL_MIN:
                raise RuntimeError(
                    f"Zero-mask H5-A fallback mismatch vs H4: max_abs_diff={diff_a!r}."
                )
        zero_b = mask_b == 0
        if np.any(zero_b):
            diff_b = float(np.max(np.abs(h5_b[zero_b] - h4_canonical[zero_b])))
            if diff_b > H4_CANONICAL_ABS_TOL_MIN:
                raise RuntimeError(
                    f"Zero-mask H5-B fallback mismatch vs H4: max_abs_diff={diff_b!r}."
                )

        return pd.DataFrame(
            {
                "sample_id": pd.Series(sample_ids, dtype="int64"),
                "m0": pd.Series(m0, dtype="float64"),
                "h4": pd.Series(h4_canonical, dtype="float64"),
                "h5_a": pd.Series(h5_a, dtype="float64"),
                "h5_b": pd.Series(h5_b, dtype="float64"),
                "mask_a": pd.Series(mask_a, dtype="uint8"),
                "mask_b": pd.Series(mask_b, dtype="uint8"),
                "l1_support": pd.Series(l1_support, dtype="int64"),
            },
            columns=list(PREDICTION_OUTPUT_COLUMNS),
        )
