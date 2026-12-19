"""Lightweight stdlib-only SQLite predictor for Fog Mode Stage 3B H4 (contract 3B-v1).

Mirrors `models.historical.inference.predictor.HistoricalPredictor.predict_one`
bit-for-bit using only the Python standard library (`sqlite3`, `bisect`, `json`,
`hashlib`, `math`) so AWS Lambda can serve H4 without `numpy`, `pandas`, or `pyarrow`.

Reads a read-only SQLite database compiled from the frozen L1-L5 Parquet artifacts
and `manifest.json` by `backend/scripts/convert_h4_to_sqlite.py`.
"""
from __future__ import annotations

from bisect import bisect_right
import hashlib
import hmac
import json
import math
from pathlib import Path
import sqlite3
import threading
from typing import Any, Mapping

CONTRACT_VERSION = "3B-v1"
RELEASE_NAME = "V2.2"
TRAINING_SPLIT = "train"
EXPECTED_TRAINING_ROWS = 3_108_366
SCHEMA_FORMAT = "h4_sqlite_v1"

# Trusted external checksums for the approved V2.2 H4_s1_k10 artifacts.
# Never rely solely on metadata stored inside the SQLite file itself.
APPROVED_MANIFEST_SHA256 = "fe262467bc763770b7e58019a7baf91f545353b569346d51021af1b66d170428"
APPROVED_SQLITE_SHA256 = "df9dd2f3f712243752e7ee295acec4909161be3c49659389fb88d57a0078c96a"

DELAY_EDGES: tuple[float, ...] = (0.0, 15.0, 30.0, 60.0, 120.0, 240.0)
DURATION_EDGES: tuple[float, ...] = (30.0, 60.0, 120.0, 240.0, 480.0)

LEVELS: tuple[str, ...] = ("L1", "L2", "L3", "L4", "L5")
KEYS: dict[str, tuple[str, ...]] = {
    "L1": ("train_no", "current_station_code", "destination_station_code", "delay_bucket"),
    "L2": ("train_no", "current_station_code", "destination_station_code"),
    "L3": ("current_station_code", "destination_station_code", "delay_bucket"),
    "L4": ("train_type_normalized", "duration_bucket", "delay_bucket"),
    "L5": ("duration_bucket", "delay_bucket"),
}

VARIANTS: tuple[str, ...] = ("M0", "H1", "H2", "H3", "H4")
VARIANT_LEVEL_ORDER: dict[str, tuple[str, ...]] = {
    "M0": (),
    "H1": ("L2",),
    "H2": ("L1",),
    "H3": ("L1", "L2", "L3", "L4", "L5"),
    "H4": ("L5", "L4", "L3", "L2", "L1"),
}

DEFAULT_MIN_SUPPORT: int = 3
DEFAULT_K: float = 10.0

ID_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "journey_id",
    "trigger_id",
    "destination_event_id",
)

APPROVED_PREDICTOR_COLUMNS: tuple[str, ...] = (
    "train_no",
    "train_type_normalized",
    "current_station_code",
    "destination_station_code",
    "current_delay_min",
    "scheduled_segment_duration_min",
    "current_zone",
    "destination_zone",
)

FEATURE_COLUMNS: tuple[str, ...] = (
    *ID_COLUMNS,
    *APPROVED_PREDICTOR_COLUMNS,
    "delay_bucket",
    "duration_bucket",
)

PROHIBITED_COLUMNS: frozenset[str] = frozenset(
    {
        "target_arrival_delay_min",
        "target_delay_change_min",
        "destination_actual_arrival_ist",
        "destination_reported_at_ist",
        "actual_remaining_min",
        "realised_segment_duration_min",
        "actual_dwell_min",
        "split",
        "dq_flags",
        "current_dq_flags",
        "destination_dq_flags",
        "stale",
        "stale_witness_obs_id",
        "stale_witness_count",
        "destination_was_stale_trigger",
        "flag_report_after_next_stop_arrival",
        "flag_report_before_act_departure",
        "act_departure",
        "act_departure_date",
        "act_departure_ist",
        "reliable_act_departure_ist",
        "delay_departure_min",
        "calc_departure_delay_min",
        "departed",
        "origin_departure_status",
        "platform",
        "lat",
        "lng",
    }
)

_LEVEL_QUERIES: dict[str, str] = {
    "L1": (
        "SELECT journey_count, median_change FROM L1 "
        "WHERE train_no=? AND current_station_code=? AND destination_station_code=? AND delay_bucket=?"
    ),
    "L2": (
        "SELECT journey_count, median_change FROM L2 "
        "WHERE train_no=? AND current_station_code=? AND destination_station_code=?"
    ),
    "L3": (
        "SELECT journey_count, median_change FROM L3 "
        "WHERE current_station_code=? AND destination_station_code=? AND delay_bucket=?"
    ),
    "L4": (
        "SELECT journey_count, median_change FROM L4 "
        "WHERE train_type_normalized=? AND duration_bucket=? AND delay_bucket=?"
    ),
    "L5": (
        "SELECT journey_count, median_change FROM L5 "
        "WHERE duration_bucket=? AND delay_bucket=?"
    ),
}


def _edge_sequences_equal(actual: Any, expected: tuple[float, ...]) -> bool:
    if not isinstance(actual, list) or len(actual) != len(expected):
        return False
    for a, e in zip(actual, expected):
        if isinstance(a, bool) or not isinstance(a, (int, float)):
            return False
        if not math.isfinite(float(a)) or float(a) != float(e):
            return False
    return True


def _is_int_scalar(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    # Accept numpy integer subclasses if a caller passes one without importing numpy
    return type(value).__module__ == "numpy" and isinstance(value, (int,)) or (
        hasattr(value, "__index__") and not isinstance(value, (bool, float))
    )


def _is_real_scalar(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return True
    return type(value).__module__ == "numpy" and hasattr(value, "__float__") and not isinstance(value, bool)


def _normalize_string_value(value: Any, column_name: str) -> str | None:
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if type(value).__name__ == "NAType":  # pandas.NA without importing pandas
        return None
    if isinstance(value, str):
        return None if value.strip() == "" else value
    raise ValueError(
        f"Column {column_name!r} requires string or null values, got {type(value).__name__} ({value!r})."
    )


def _validate_variant(variant: Any) -> str:
    if not isinstance(variant, str) or variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; expected one of {VARIANTS}.")
    return variant


def _validate_min_support(min_support: Any) -> int:
    if isinstance(min_support, bool) or isinstance(min_support, float):
        raise ValueError(f"min_support must be a positive integer, got {min_support!r}.")
    if not _is_int_scalar(min_support):
        raise ValueError(f"min_support must be a positive integer, got {type(min_support).__name__}.")
    val = int(min_support)
    if val <= 0:
        raise ValueError(f"min_support must be >= 1, got {val}.")
    return val


def _validate_k(k: Any) -> float:
    if isinstance(k, bool) or not _is_real_scalar(k):
        raise ValueError(f"k must be a positive finite number, got {k!r}.")
    val = float(k)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"k must be positive and finite, got {k!r}.")
    return val


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file's raw bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_expected_sha256(value: str | None, *, label: str = "expected_sqlite_sha256") -> str:
    """Validate and normalize a 64-character lowercase hex SHA-256 digest."""
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a 64-character hex SHA-256 string, got {type(value).__name__}.")
    cleaned = value.strip().lower()
    if len(cleaned) != 64:
        raise ValueError(f"{label} must be a 64-character hex SHA-256 string, got length {len(cleaned)}.")
    try:
        int(cleaned, 16)
    except ValueError as exc:
        raise ValueError(f"{label} is not valid hexadecimal: {value!r}") from exc
    return cleaned


class SQLiteHistoricalPredictor:
    """Read-only SQLite H4 predictor compatible with `HistoricalPredictor.predict_one`.

    In production mode (`require_production_training_rows=True`), verifies the complete
    SQLite file's raw bytes against an external trusted SHA-256 (`expected_sqlite_sha256`,
    defaulting to `APPROVED_SQLITE_SHA256`) BEFORE opening the database, then verifies
    the embedded canonical manifest and lookup table schemas/row counts.
    """

    def __init__(
        self,
        sqlite_path: str | Path,
        *,
        require_production_training_rows: bool = True,
        expected_sqlite_sha256: str | None = APPROVED_SQLITE_SHA256,
    ) -> None:
        self._sqlite_path = Path(sqlite_path).resolve()
        if not self._sqlite_path.is_file():
            raise FileNotFoundError(f"SQLite H4 model artifact not found: {self._sqlite_path}")
        self._require_production_training_rows = bool(require_production_training_rows)

        # Verify full SQLite file bytes against an external trusted SHA-256 before opening SQLite.
        self._sqlite_sha256 = sha256_file(self._sqlite_path)
        if self._require_production_training_rows:
            if not expected_sqlite_sha256:
                raise ValueError(
                    "Production SQLite H4 loading requires an external expected_sqlite_sha256 "
                    "(never trust checksums stored only inside the database)."
                )
            expected_clean = normalize_expected_sha256(expected_sqlite_sha256, label="expected_sqlite_sha256")
            if not hmac.compare_digest(self._sqlite_sha256, expected_clean):
                raise ValueError(
                    f"SQLite artifact SHA-256 mismatch for {self._sqlite_path.name}: "
                    f"expected {expected_clean}, got {self._sqlite_sha256}."
                )
        elif expected_sqlite_sha256 is not None:
            expected_clean = normalize_expected_sha256(expected_sqlite_sha256, label="expected_sqlite_sha256")
            if not hmac.compare_digest(self._sqlite_sha256, expected_clean):
                raise ValueError(
                    f"SQLite artifact SHA-256 mismatch for {self._sqlite_path.name}: "
                    f"expected {expected_clean}, got {self._sqlite_sha256}."
                )

        self._uri = f"file:{self._sqlite_path.as_posix()}?mode=ro"
        self._local = threading.local()
        self._connections: list[sqlite3.Connection] = []
        self._conn_lock = threading.Lock()

        try:
            con = self._get_connection()
            self._model_sha256, self._manifest = self._load_and_validate_metadata(con)
            self._delay_edges: tuple[float, ...] = tuple(float(x) for x in self._manifest["delay_edges"])
            self._duration_edges: tuple[float, ...] = tuple(float(x) for x in self._manifest["duration_edges"])
            self._validate_tables_exist(con)
        except Exception:
            self.close()
            raise

    @classmethod
    def from_fixture(
        cls,
        sqlite_path: str | Path,
        *,
        expected_sqlite_sha256: str | None = None,
    ) -> "SQLiteHistoricalPredictor":
        """Load a synthetic SQLite fixture (skips the 3,108,366 row gate; optional expected_sqlite_sha256)."""
        return cls(
            sqlite_path=sqlite_path,
            require_production_training_rows=False,
            expected_sqlite_sha256=expected_sqlite_sha256,
        )

    def _get_connection(self) -> sqlite3.Connection:
        con = getattr(self._local, "con", None)
        if con is not None:
            return con
        con = sqlite3.connect(self._uri, uri=True)
        con.execute("PRAGMA query_only = ON")
        con.execute("PRAGMA cache_size = -8000")
        self._local.con = con
        with self._conn_lock:
            self._connections.append(con)
        return con

    def close(self) -> None:
        with self._conn_lock:
            for con in self._connections:
                try:
                    con.close()
                except Exception:  # noqa: BLE001
                    pass
            self._connections.clear()
        if hasattr(self._local, "con"):
            delattr(self._local, "con")

    @property
    def sqlite_path(self) -> Path:
        return self._sqlite_path

    @property
    def sqlite_sha256(self) -> str:
        """SHA-256 hex digest of the complete verified SQLite artifact file."""
        return self._sqlite_sha256

    @property
    def model_identity(self) -> str:
        """SHA-256 hex digest of the canonical frozen manifest.json."""
        return self._model_sha256

    @property
    def manifest(self) -> dict[str, Any]:
        return json.loads(json.dumps(self._manifest))

    @property
    def delay_edges(self) -> tuple[float, ...]:
        return self._delay_edges

    @property
    def duration_edges(self) -> tuple[float, ...]:
        return self._duration_edges

    def _load_and_validate_metadata(self, con: sqlite3.Connection) -> tuple[str, dict[str, Any]]:
        try:
            meta = dict(con.execute("SELECT key, value FROM meta").fetchall())
        except sqlite3.DatabaseError as exc:
            raise ValueError(f"SQLite artifact missing or corrupt meta table: {exc}") from exc

        if meta.get("schema_format") != SCHEMA_FORMAT:
            raise ValueError(
                f"Unsupported SQLite schema_format: expected {SCHEMA_FORMAT!r}, got {meta.get('schema_format')!r}"
            )
        manifest_text = meta.get("manifest_json")
        declared_sha = meta.get("manifest_sha256")
        if not isinstance(manifest_text, str) or not isinstance(declared_sha, str):
            raise ValueError("SQLite meta table missing manifest_json or manifest_sha256.")

        actual_sha = hashlib.sha256(manifest_text.encode("utf-8")).hexdigest()
        if actual_sha.lower() != declared_sha.lower():
            raise ValueError(
                f"SQLite manifest SHA-256 mismatch: declared {declared_sha}, computed {actual_sha}."
            )

        try:
            manifest = json.loads(manifest_text)
        except Exception as exc:
            raise ValueError(f"Invalid manifest_json in SQLite artifact: {exc}") from exc
        if not isinstance(manifest, dict):
            raise ValueError("Manifest JSON root must be an object.")

        for req in ("contract_version", "release", "split", "training_rows", "keys", "delay_edges", "duration_edges", "files"):
            if req not in manifest:
                raise ValueError(f"Manifest missing required field {req!r}.")

        if manifest["contract_version"] != CONTRACT_VERSION:
            raise ValueError(
                f"Incompatible contract_version: expected {CONTRACT_VERSION!r}, got {manifest['contract_version']!r}"
            )
        if manifest["release"] != RELEASE_NAME:
            raise ValueError(f"Incompatible release: expected {RELEASE_NAME!r}, got {manifest['release']!r}")
        if manifest["split"] != TRAINING_SPLIT:
            raise ValueError(f"Incompatible split: expected {TRAINING_SPLIT!r}, got {manifest['split']!r}")

        training_rows = manifest["training_rows"]
        if isinstance(training_rows, bool) or not isinstance(training_rows, int) or training_rows <= 0:
            raise ValueError(f"Invalid manifest training_rows: {training_rows!r}")
        if self._require_production_training_rows and training_rows != EXPECTED_TRAINING_ROWS:
            raise ValueError(
                f"Production model requires training_rows == {EXPECTED_TRAINING_ROWS}, got {training_rows}."
            )

        keys = manifest["keys"]
        if not isinstance(keys, dict) or set(keys.keys()) != set(LEVELS):
            raise ValueError(f"Manifest keys must define exactly {LEVELS}.")
        for level in LEVELS:
            if not isinstance(keys[level], list) or tuple(keys[level]) != KEYS[level]:
                raise ValueError(f"Manifest keys mismatch for {level}: got {keys[level]!r}.")

        if not _edge_sequences_equal(manifest["delay_edges"], DELAY_EDGES):
            raise ValueError(f"Manifest delay_edges mismatch: got {manifest['delay_edges']!r}.")
        if not _edge_sequences_equal(manifest["duration_edges"], DURATION_EDGES):
            raise ValueError(f"Manifest duration_edges mismatch: got {manifest['duration_edges']!r}.")

        return actual_sha, manifest

    def _validate_tables_exist(self, con: sqlite3.Connection) -> None:
        tables = {
            row[0]
            for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        missing = [lvl for lvl in LEVELS if lvl not in tables]
        if missing:
            raise ValueError(f"SQLite artifact missing required lookup tables: {missing}")

        files_meta = self._manifest.get("files") or {}
        for level in LEVELS:
            cols = [row[1] for row in con.execute(f"PRAGMA table_info({level})").fetchall()]
            expected_cols = [*KEYS[level], "journey_count", "median_change"]
            if cols[: len(expected_cols)] != expected_cols:
                raise ValueError(
                    f"SQLite table {level} columns mismatch: expected prefix {expected_cols}, got {cols}"
                )
            expected_rows = (files_meta.get(level) or {}).get("rows")
            if isinstance(expected_rows, int) and not isinstance(expected_rows, bool):
                actual_rows = int(con.execute(f"SELECT COUNT(*) FROM {level}").fetchone()[0])
                if actual_rows != expected_rows:
                    raise ValueError(
                        f"SQLite table {level} row count mismatch: manifest declares {expected_rows}, "
                        f"table contains {actual_rows}."
                    )

    def predict_one(
        self,
        features: Mapping[str, Any],
        variant: str = "H4",
        min_support: int = DEFAULT_MIN_SUPPORT,
        k: float = DEFAULT_K,
    ) -> dict[str, Any]:
        """Predict destination arrival delay for a single 8-predictor or 14-column record."""
        variant_val = _validate_variant(variant)
        min_support_val = _validate_min_support(min_support)
        k_val = _validate_k(k)

        # Support Mapping (plus pandas Series / 1-row DataFrame duck-typed without importing pandas)
        if type(features).__name__ == "DataFrame" and hasattr(features, "iloc") and hasattr(features, "columns"):
            if len(features) != 1:
                raise ValueError(f"predict_one requires a single-row DataFrame, got {len(features)} rows.")
            record = {col: features.iloc[0][col] for col in features.columns}
        elif type(features).__name__ == "Series" and hasattr(features, "to_dict"):
            record = features.to_dict()
        elif isinstance(features, Mapping):
            record = dict(features)
        else:
            raise TypeError(
                "predict_one expects a Mapping, pandas Series, or 1-row DataFrame, "
                f"got {type(features).__name__}."
            )

        keys_set = set(record.keys())
        prohibited = sorted(keys_set & PROHIBITED_COLUMNS)
        if prohibited:
            raise ValueError(f"Prohibited target or audit fields found in request: {prohibited}")
        unexpected = sorted(keys_set - set(FEATURE_COLUMNS))
        if unexpected:
            raise ValueError(f"Unexpected fields found in request: {unexpected}")
        missing_core = sorted(set(APPROVED_PREDICTOR_COLUMNS) - keys_set)
        if missing_core:
            raise ValueError(f"Single request is missing required predictor fields: {missing_core}")

        has_sample_id = "sample_id" in record
        sample_id_val = 0
        for id_col in ID_COLUMNS:
            if id_col in record:
                raw_id = record[id_col]
                if not _is_int_scalar(raw_id):
                    raise ValueError(f"Field {id_col!r} must be an int64 integer, got {raw_id!r}.")
                iv = int(raw_id)
                if iv < -(2**63) or iv > (2**63 - 1):
                    raise ValueError(f"Field {id_col!r} overflows int64: {iv}")
                if id_col == "sample_id":
                    sample_id_val = iv

        raw_delay = record["current_delay_min"]
        if not _is_real_scalar(raw_delay):
            raise ValueError(f"current_delay_min must be a finite number, got {raw_delay!r}.")
        current_delay = float(raw_delay)
        if not math.isfinite(current_delay):
            raise ValueError(f"current_delay_min must be finite, got {raw_delay!r}.")

        raw_duration = record["scheduled_segment_duration_min"]
        if not _is_real_scalar(raw_duration):
            raise ValueError(
                f"scheduled_segment_duration_min must be a finite non-negative number, got {raw_duration!r}."
            )
        scheduled_duration = float(raw_duration)
        if not math.isfinite(scheduled_duration) or scheduled_duration < 0.0:
            raise ValueError(
                f"scheduled_segment_duration_min must be finite and >= 0, got {raw_duration!r}."
            )

        expected_delay_b = int(bisect_right(self._delay_edges, current_delay))
        expected_dur_b = int(bisect_right(self._duration_edges, scheduled_duration))

        if "delay_bucket" in record:
            raw_db = record["delay_bucket"]
            if not _is_int_scalar(raw_db):
                raise ValueError(f"delay_bucket must be an integer, got {raw_db!r}.")
            if int(raw_db) != expected_delay_b:
                raise ValueError(
                    f"delay_bucket mismatch: current_delay_min={current_delay!r} "
                    f"expects {expected_delay_b}, got {int(raw_db)}."
                )
        if "duration_bucket" in record:
            raw_ub = record["duration_bucket"]
            if not _is_int_scalar(raw_ub):
                raise ValueError(f"duration_bucket must be an integer, got {raw_ub!r}.")
            if int(raw_ub) != expected_dur_b:
                raise ValueError(
                    f"duration_bucket mismatch: scheduled_segment_duration_min={scheduled_duration!r} "
                    f"expects {expected_dur_b}, got {int(raw_ub)}."
                )

        train_no = _normalize_string_value(record["train_no"], "train_no")
        train_type = _normalize_string_value(record["train_type_normalized"], "train_type_normalized")
        curr_stn = _normalize_string_value(record["current_station_code"], "current_station_code")
        dest_stn = _normalize_string_value(record["destination_station_code"], "destination_station_code")
        _normalize_string_value(record["current_zone"], "current_zone")
        _normalize_string_value(record["destination_zone"], "destination_zone")

        field_values: dict[str, Any] = {
            "train_no": train_no,
            "train_type_normalized": train_type,
            "current_station_code": curr_stn,
            "destination_station_code": dest_stn,
            "delay_bucket": expected_delay_b,
            "duration_bucket": expected_dur_b,
        }

        con = self._get_connection()
        correction = 0.0
        used: list[str] = []
        selected_jc = 0

        for level in VARIANT_LEVEL_ORDER[variant_val]:
            key_cols = KEYS[level]
            key_tuple = tuple(field_values[c] for c in key_cols)
            if any(v is None for v in key_tuple):
                continue
            row = con.execute(_LEVEL_QUERIES[level], key_tuple).fetchone()
            if row is None:
                continue
            n_j = int(row[0])
            med = float(row[1])
            if n_j < min_support_val:
                continue
            used.append(level)
            selected_jc = n_j
            if variant_val != "H4":
                correction = med
                break
            w = n_j / (n_j + k_val)
            correction = w * med + (1.0 - w) * correction

        chosen = used[-1] if used else "baseline"
        baseline_fb = len(used) == 0
        predicted_delay = current_delay + correction

        result: dict[str, Any] = {}
        if has_sample_id:
            result["sample_id"] = sample_id_val
        result.update(
            {
                "variant": variant_val,
                "min_support": min_support_val,
                "k": k_val,
                "predicted_change_min": float(correction),
                "predicted_delay_min": float(predicted_delay),
                "selected_level": chosen,
                "selected_journey_count": int(selected_jc),
                "levels_used": ",".join(used),
                "baseline_fallback": bool(baseline_fb),
            }
        )
        return result
