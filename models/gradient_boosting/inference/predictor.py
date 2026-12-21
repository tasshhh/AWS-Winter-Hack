"""Single-request and batched CatBoost delay inference and IST ETA calculation.

Implements the Stage 3C contract (3C-v1) for inference:
- Loads and verifies frozen CatBoostRegressor models and manifests once.
- Uses a single vectorized scoring path for both batched and single predictions.
- Computes timezone-aware Asia/Kolkata ETAs without using schedule timestamps as features.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import datetime, timedelta
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

CONTRACT_VERSION = "3C-v1"
RELEASE_NAME = "V2.2"
EXPECTED_VALIDATION_ROWS = 1_518_787

CAT_FEATURES: tuple[str, ...] = (
    "train_no",
    "train_type_normalized",
    "current_station_code",
    "destination_station_code",
    "current_zone",
    "destination_zone",
)
NUM_FEATURES: tuple[str, ...] = (
    "current_delay_min",
    "scheduled_segment_duration_min",
)
FEATURES: tuple[str, ...] = CAT_FEATURES + NUM_FEATURES
CAT_FEATURE_INDICES: tuple[int, ...] = tuple(range(len(CAT_FEATURES)))
IDS: tuple[str, ...] = (
    "sample_id",
    "journey_id",
    "trigger_id",
    "destination_event_id",
)
LABELS: tuple[str, ...] = (
    "target_arrival_delay_min",
    "target_delay_change_min",
)
PRED_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "predicted_change_min",
    "predicted_delay_min",
)

# Closed Stage 3C experiment registry: experiment -> (target_mode, loss_function, weight_mode)
EXPERIMENTS: dict[str, tuple[str, str, str]] = {
    "G1": ("change", "MAE", "pair"),
    "G2": ("direct", "MAE", "pair"),
    "G3": ("change", "RMSE", "pair"),
    "G4": ("change", "MAE", "sqrt_journey"),
    "G5": ("change", "MAE", "equal_journey"),
}

IST_ZONE = ZoneInfo("Asia/Kolkata")
_RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")

_REQUIRED_MANIFEST_FIELDS: frozenset[str] = frozenset(
    {
        "contract_version",
        "status",
        "release",
        "experiment",
        "run_id",
        "data_id",
        "target_mode",
        "weight_mode",
        "loss_function",
        "features",
        "cat_features",
        "model_sha256",
        "model_file",
        "best_iteration",
        "tree_count",
        "params",
        "seed",
        "versions",
        "validation_mae",
    }
)


class PredictionArtifactError(ValueError):
    """Raised when a model directory, manifest, or model binary fails verification."""


class PredictionInputError(ValueError):
    """Raised when inference inputs violate schema, dtype, finiteness, or alignment rules."""


def validate_run_id(run_id: str) -> str:
    """Validate that run_id is a safe single directory name."""
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("run_id must be a non-empty string")
    if run_id in {".", ".."} or "/" in run_id or "\\" in run_id:
        raise ValueError(f"run_id must be a single safe directory name, got {run_id!r}")
    if not _RUN_ID_PATTERN.fullmatch(run_id):
        raise ValueError(
            f"run_id {run_id!r} contains disallowed characters; expected pattern {_RUN_ID_PATTERN.pattern}"
        )
    return run_id


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_prepare_features(
    prepare_features_fn: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
) -> Callable[[pd.DataFrame], pd.DataFrame]:
    """Resolve the input-preparation stage's prepare_features callable unless an explicit test double is injected."""
    if prepare_features_fn is not None:
        return prepare_features_fn
    try:
        from models.gradient_boosting.inputs.pipeline import prepare_features
    except ImportError as exc:
        raise RuntimeError(
            "Agent 1's feature preparation module "
            "'models.gradient_boosting.inputs.pipeline.prepare_features' is unavailable. "
            "Ensure Agent 1's inputs package is present before running inference."
        ) from exc
    return prepare_features


def _default_catboost_loader(model_path: Path) -> Any:
    """Load a CatBoostRegressor from a verified .cbm file without writing side files."""
    try:
        from catboost import CatBoostRegressor
    except ImportError as exc:
        raise RuntimeError(
            "The 'catboost' package is not installed in this Python environment. "
            "Install CatBoost into the Stage 3C environment to load .cbm models."
        ) from exc

    model = CatBoostRegressor(allow_writing_files=False)
    try:
        model.load_model(str(model_path), format="cbm")
    except Exception as exc:
        raise PredictionArtifactError(
            f"Failed to load CatBoost model binary at {model_path}: {exc}"
        ) from exc
    return model


def _load_json_strict(path: Path, *, label: str) -> dict[str, Any]:
    """Read UTF-8 JSON while rejecting NaN/Infinity tokens and non-object payloads."""
    if not path.is_file():
        raise PredictionArtifactError(f"Missing required {label} file: {path}")

    def _reject_non_finite(token: str) -> Any:
        raise PredictionArtifactError(f"Non-finite JSON constant {token!r} in {label}: {path}")

    try:
        raw_text = path.read_text(encoding="utf-8")
        data = json.loads(raw_text, parse_constant=_reject_non_finite)
    except PredictionArtifactError:
        raise
    except Exception as exc:
        raise PredictionArtifactError(f"Failed to parse {label} JSON at {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise PredictionArtifactError(f"{label} at {path} must be a JSON object")
    return data


def _is_non_bool_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_real(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float, np.number)):
        return math.isfinite(float(value))
    return False


def _ensure_within_directory(base_dir: Path, candidate: Path) -> Path:
    """Verify candidate resolves strictly inside base_dir (blocks path traversal/symlinks)."""
    resolved_base = base_dir.resolve()
    resolved_candidate = candidate.resolve()
    try:
        resolved_candidate.relative_to(resolved_base)
    except ValueError as exc:
        raise PredictionArtifactError(
            f"Artifact path {candidate} resolves outside model directory {resolved_base}"
        ) from exc
    if resolved_candidate == resolved_base:
        raise PredictionArtifactError(f"Artifact path must point to a file inside {resolved_base}")
    return resolved_candidate


def _extract_model_schema(model: Any) -> tuple[list[str] | None, list[int] | None]:
    """Extract feature names and categorical feature indices from a loaded CatBoost model."""
    feature_names: list[str] | None = None
    cat_indices: list[int] | None = None

    raw_names = getattr(model, "feature_names_", None)
    if raw_names is not None:
        feature_names = [str(name) for name in raw_names]

    get_cat = getattr(model, "get_cat_feature_indices", None)
    if callable(get_cat):
        raw_indices = get_cat()
        if raw_indices is not None:
            cat_indices = [int(idx) for idx in raw_indices]

    return feature_names, cat_indices


def _validate_manifest_and_model_path(
    model_dir: Path,
    manifest: dict[str, Any],
) -> tuple[Path, dict[str, Any]]:
    """Validate every Stage 3C manifest invariant before loading model.cbm."""
    missing = sorted(_REQUIRED_MANIFEST_FIELDS.difference(manifest.keys()))
    if missing:
        raise PredictionArtifactError(
            f"Model manifest is missing required fields: {missing}"
        )

    if manifest["contract_version"] != CONTRACT_VERSION:
        raise PredictionArtifactError(
            f"Unsupported contract_version {manifest['contract_version']!r}; expected {CONTRACT_VERSION!r}"
        )
    if manifest["status"] != "complete":
        raise PredictionArtifactError(
            f"Model manifest status is {manifest['status']!r}; only 'complete' artifacts may be loaded"
        )
    if manifest["release"] != RELEASE_NAME:
        raise PredictionArtifactError(
            f"Unsupported release {manifest['release']!r}; expected {RELEASE_NAME!r}"
        )

    experiment = manifest["experiment"]
    if not isinstance(experiment, str) or experiment not in EXPERIMENTS:
        raise PredictionArtifactError(
            f"Unknown experiment {experiment!r}; allowed: {sorted(EXPERIMENTS)}"
        )

    expected_target_mode, expected_loss, expected_weight_mode = EXPERIMENTS[experiment]
    target_mode = manifest["target_mode"]
    loss_function = manifest["loss_function"]
    weight_mode = manifest["weight_mode"]
    if target_mode not in {"change", "direct"}:
        raise PredictionArtifactError(f"Unexpected target_mode {target_mode!r}")
    if (target_mode, loss_function, weight_mode) != (
        expected_target_mode,
        expected_loss,
        expected_weight_mode,
    ):
        raise PredictionArtifactError(
            f"Manifest settings for {experiment} do not match contract: "
            f"got (target_mode={target_mode!r}, loss_function={loss_function!r}, weight_mode={weight_mode!r}), "
            f"expected ({expected_target_mode!r}, {expected_loss!r}, {expected_weight_mode!r})"
        )

    run_id = manifest["run_id"]
    try:
        validate_run_id(run_id)
    except ValueError as exc:
        raise PredictionArtifactError(f"Invalid manifest run_id: {exc}") from exc

    data_id = manifest["data_id"]
    if not isinstance(data_id, str) or not _SHA256_PATTERN.fullmatch(data_id):
        raise PredictionArtifactError(
            f"Manifest data_id must be a 64-char lowercase SHA-256 hex digest, got {data_id!r}"
        )

    features = manifest["features"]
    cat_features = manifest["cat_features"]
    if not isinstance(features, list) or tuple(features) != FEATURES:
        raise PredictionArtifactError(
            f"Manifest features {features!r} do not match required ordered FEATURES {list(FEATURES)!r}"
        )
    if not isinstance(cat_features, list) or tuple(cat_features) != CAT_FEATURES:
        raise PredictionArtifactError(
            f"Manifest cat_features {cat_features!r} do not match required CAT_FEATURES {list(CAT_FEATURES)!r}"
        )

    model_file = manifest["model_file"]
    if not isinstance(model_file, str) or model_file != "model.cbm":
        raise PredictionArtifactError(
            f"Manifest model_file must be 'model.cbm', got {model_file!r}"
        )
    if Path(model_file).is_absolute() or "/" in model_file or "\\" in model_file:
        raise PredictionArtifactError(f"Manifest model_file must be a plain filename: {model_file!r}")

    model_path = _ensure_within_directory(model_dir, model_dir / model_file)
    if not model_path.is_file():
        raise PredictionArtifactError(f"Model binary not found inside model_dir: {model_path}")

    expected_sha = manifest["model_sha256"]
    if not isinstance(expected_sha, str) or not _SHA256_PATTERN.fullmatch(expected_sha):
        raise PredictionArtifactError(
            f"Manifest model_sha256 must be a 64-char lowercase hex digest, got {expected_sha!r}"
        )
    actual_sha = sha256_file(model_path)
    if actual_sha != expected_sha:
        raise PredictionArtifactError(
            f"Model digest mismatch for {model_path}: expected {expected_sha}, got {actual_sha}"
        )

    best_iteration = manifest["best_iteration"]
    tree_count = manifest["tree_count"]
    if not _is_non_bool_int(best_iteration) or best_iteration < 0:
        raise PredictionArtifactError(
            f"Manifest best_iteration must be a non-negative integer, got {best_iteration!r}"
        )
    if not _is_non_bool_int(tree_count) or tree_count < 1:
        raise PredictionArtifactError(
            f"Manifest tree_count must be a positive integer, got {tree_count!r}"
        )
    if best_iteration >= tree_count:
        raise PredictionArtifactError(
            f"Manifest best_iteration ({best_iteration}) must be < tree_count ({tree_count})"
        )

    if not isinstance(manifest["params"], dict):
        raise PredictionArtifactError("Manifest params must be a JSON object")
    if not _is_non_bool_int(manifest["seed"]):
        raise PredictionArtifactError("Manifest seed must be an integer")
    if not isinstance(manifest["versions"], dict):
        raise PredictionArtifactError("Manifest versions must be a JSON object")
    if not _is_finite_real(manifest["validation_mae"]):
        raise PredictionArtifactError(
            f"Manifest validation_mae must be a finite number, got {manifest['validation_mae']!r}"
        )

    return model_path, manifest


def _validate_loaded_model(model: Any, manifest: dict[str, Any]) -> None:
    """Verify loaded model feature names, cat indices, and tree count match manifest."""
    if not callable(getattr(model, "predict", None)):
        raise PredictionArtifactError("Loaded model object does not implement predict()")

    model_feature_names, model_cat_indices = _extract_model_schema(model)
    if model_feature_names is None:
        raise PredictionArtifactError(
            "Loaded CatBoost model does not expose feature_names_; cannot verify feature schema"
        )
    if tuple(model_feature_names) != FEATURES:
        raise PredictionArtifactError(
            f"Loaded model feature names {model_feature_names!r} do not match required {list(FEATURES)!r}"
        )

    if model_cat_indices is None:
        raise PredictionArtifactError(
            "Loaded CatBoost model does not expose get_cat_feature_indices(); cannot verify categorical indices"
        )
    if tuple(model_cat_indices) != CAT_FEATURE_INDICES:
        raise PredictionArtifactError(
            f"Loaded model categorical feature indices {model_cat_indices!r} "
            f"do not match required {list(CAT_FEATURE_INDICES)!r}"
        )

    tree_count_getter = getattr(model, "tree_count_", None)
    if tree_count_getter is not None:
        if not _is_non_bool_int(tree_count_getter) or tree_count_getter != manifest["tree_count"]:
            raise PredictionArtifactError(
                f"Loaded model tree_count_ ({tree_count_getter!r}) does not match "
                f"manifest tree_count ({manifest['tree_count']!r})"
            )


def _validate_range_index(index: pd.Index, *, name: str) -> None:
    """Require an exact 0..N-1 step-1 RangeIndex."""
    if not isinstance(index, pd.RangeIndex):
        raise PredictionInputError(
            f"{name} must use a standard RangeIndex(0, N, 1), got {type(index).__name__}"
        )
    if index.start != 0 or index.step != 1:
        raise PredictionInputError(
            f"{name} RangeIndex must start at 0 with step 1, got RangeIndex({index.start}, {index.stop}, {index.step})"
        )


def _validate_raw_feature_frame(X: pd.DataFrame) -> None:
    """Validate strict 8-column feature DataFrame contract before calling prepare_features."""
    if not isinstance(X, pd.DataFrame):
        raise PredictionInputError(f"X must be a pandas DataFrame, got {type(X).__name__}")
    _validate_range_index(X.index, name="X")
    if X.columns.has_duplicates:
        dupes = X.columns[X.columns.duplicated()].tolist()
        raise PredictionInputError(f"X contains duplicate column names: {dupes}")

    col_set = set(X.columns)
    expected_set = set(FEATURES)
    if col_set != expected_set:
        extra = sorted(col_set - expected_set)
        missing = sorted(expected_set - col_set)
        details: list[str] = []
        if missing:
            details.append(f"missing={missing}")
        if extra:
            details.append(f"unexpected={extra}")
        raise PredictionInputError(
            f"X must contain exactly the eight approved predictor columns ({', '.join(details)})"
        )


def _validate_prepared_feature_frame(frame: pd.DataFrame, *, expected_len: int) -> None:
    """Verify prepare_features output preserves strict column order, length, types, and finiteness."""
    if not isinstance(frame, pd.DataFrame):
        raise PredictionInputError(
            f"prepare_features returned {type(frame).__name__}, expected pandas DataFrame"
        )
    if len(frame) != expected_len:
        raise PredictionInputError(
            f"prepare_features changed row count from {expected_len} to {len(frame)}"
        )
    _validate_range_index(frame.index, name="prepared X")
    if frame.columns.has_duplicates or tuple(frame.columns) != FEATURES:
        raise PredictionInputError(
            f"prepare_features must return exact ordered columns {list(FEATURES)}, got {list(frame.columns)}"
        )

    if len(frame) == 0:
        return

    for col in CAT_FEATURES:
        series = frame[col]
        if series.isna().any():
            raise PredictionInputError(f"Categorical feature {col!r} contains missing values")
        # Ensure string representation without silent NaN/None/empty strings
        for val in series:
            if not isinstance(val, str) or val == "":
                raise PredictionInputError(
                    f"Categorical feature {col!r} must contain non-empty strings, got {val!r}"
                )

    for col in NUM_FEATURES:
        series = frame[col]
        if pd.api.types.is_bool_dtype(series.dtype):
            raise PredictionInputError(f"Numeric feature {col!r} cannot be boolean")
        try:
            values = series.to_numpy(dtype="float64", copy=False)
        except (TypeError, ValueError) as exc:
            raise PredictionInputError(
                f"Numeric feature {col!r} could not be converted to float64: {exc}"
            ) from exc
        if not np.isfinite(values).all():
            raise PredictionInputError(f"Numeric feature {col!r} contains NaN or infinite values")


def _validate_ids_frame(ids: pd.DataFrame, *, expected_len: int) -> np.ndarray:
    """Validate IDS DataFrame alignment, exact schema, exact int64 dtypes, and unique sample_id."""
    if not isinstance(ids, pd.DataFrame):
        raise PredictionInputError(f"ids must be a pandas DataFrame, got {type(ids).__name__}")
    _validate_range_index(ids.index, name="ids")
    if len(ids) != expected_len:
        raise PredictionInputError(
            f"Row count mismatch between X ({expected_len}) and ids ({len(ids)})"
        )
    if ids.columns.has_duplicates:
        dupes = ids.columns[ids.columns.duplicated()].tolist()
        raise PredictionInputError(f"ids contains duplicate column names: {dupes}")
    if tuple(ids.columns) != IDS:
        raise PredictionInputError(
            f"ids must have exact ordered columns {list(IDS)}, got {list(ids.columns)}"
        )

    for col in IDS:
        series = ids[col]
        if series.dtype != np.dtype("int64"):
            raise PredictionInputError(
                f"ID column {col!r} must have dtype int64 (no float/object coercion), got {series.dtype}"
            )

    sample_ids = ids["sample_id"].to_numpy(dtype=np.int64, copy=True)
    if len(sample_ids) > 0:
        if not ids["sample_id"].is_unique:
            raise PredictionInputError("ids['sample_id'] contains duplicate values")
    return sample_ids


def _as_float64_vector(raw: Any, *, expected_len: int) -> np.ndarray:
    """Validate model output is a 1D finite float64 vector matching expected length."""
    arr = np.asarray(raw)
    if arr.dtype == np.dtype("bool"):
        raise PredictionArtifactError("Model returned boolean predictions instead of float64")
    if arr.ndim == 2 and arr.shape == (expected_len, 1):
        arr = arr.reshape(expected_len)
    if arr.ndim != 1:
        raise PredictionArtifactError(
            f"Model predictions must be 1D, got shape {arr.shape}"
        )
    if len(arr) != expected_len:
        raise PredictionArtifactError(
            f"Model returned {len(arr)} predictions for {expected_len} input rows"
        )
    try:
        vec = arr.astype(np.float64, copy=False)
    except (TypeError, ValueError) as exc:
        raise PredictionArtifactError(f"Model predictions are not numeric: {exc}") from exc
    if not np.isfinite(vec).all():
        raise PredictionArtifactError("Model produced non-finite (NaN or Inf) predictions")
    return vec


def compute_eta_ist(
    scheduled_arrival_ist: datetime | str | None,
    predicted_delay_min: float,
) -> str | None:
    """Compute ISO 8601 IST ETA from a timezone-aware scheduled destination arrival.

    The schedule timestamp is optional output metadata and never enters model features.
    Naive timestamps are rejected unambiguously.
    """
    if scheduled_arrival_ist is None:
        return None
    if not _is_finite_real(predicted_delay_min):
        raise PredictionInputError(
            f"predicted_delay_min must be finite, got {predicted_delay_min!r}"
        )

    if isinstance(scheduled_arrival_ist, str):
        text = scheduled_arrival_ist.strip()
        if not text:
            raise PredictionInputError("scheduled_arrival_ist cannot be an empty string")
        if "T" not in text and " " not in text:
            raise PredictionInputError(
                f"scheduled_arrival_ist must include both date and time with timezone offset, got {scheduled_arrival_ist!r}"
            )
        try:
            dt = datetime.fromisoformat(text)
        except ValueError as exc:
            raise PredictionInputError(
                f"Invalid ISO 8601 scheduled_arrival_ist {scheduled_arrival_ist!r}: {exc}"
            ) from exc
    elif isinstance(scheduled_arrival_ist, pd.Timestamp):
        if pd.isna(scheduled_arrival_ist):
            raise PredictionInputError("scheduled_arrival_ist cannot be NaT")
        dt = scheduled_arrival_ist.to_pydatetime()
    elif isinstance(scheduled_arrival_ist, datetime):
        dt = scheduled_arrival_ist
    else:
        raise PredictionInputError(
            f"scheduled_arrival_ist must be a timezone-aware datetime or ISO 8601 string, "
            f"got {type(scheduled_arrival_ist).__name__}"
        )

    if dt.tzinfo is None or dt.utcoffset() is None:
        raise PredictionInputError(
            "scheduled_arrival_ist must be timezone-aware (naive datetimes are rejected)"
        )

    scheduled_ist = dt.astimezone(IST_ZONE)
    eta_dt = scheduled_ist + timedelta(minutes=float(predicted_delay_min))
    return eta_dt.isoformat()


class DelayPredictor:
    """Verified CatBoost delay predictor for Fog Mode Stage 3C models (G1-G5)."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        prepare_features_fn: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
        model_loader: Callable[[Path], Any] | None = None,
    ) -> None:
        resolved_dir = Path(model_dir)
        if not resolved_dir.is_dir():
            raise PredictionArtifactError(f"Model directory does not exist: {resolved_dir}")

        manifest_path = _ensure_within_directory(resolved_dir, resolved_dir / "manifest.json")
        raw_manifest = _load_json_strict(manifest_path, label="model manifest")
        model_path, manifest = _validate_manifest_and_model_path(resolved_dir, raw_manifest)

        # Ensure feature preparation dependency is resolvable up front
        prepare_fn = _resolve_prepare_features(prepare_features_fn)

        loader = _default_catboost_loader if model_loader is None else model_loader
        model = loader(model_path)
        _validate_loaded_model(model, manifest)

        self._model_dir = resolved_dir.resolve()
        self._model_path = model_path
        self._manifest = dict(manifest)
        self._model = model
        self._prepare_features = prepare_fn

        self._experiment: str = str(manifest["experiment"])
        self._run_id: str = str(manifest["run_id"])
        self._target_mode: str = str(manifest["target_mode"])
        self._weight_mode: str = str(manifest["weight_mode"])
        self._loss_function: str = str(manifest["loss_function"])
        self._model_sha256: str = str(manifest["model_sha256"])
        self._data_id: str = str(manifest["data_id"])
        self._release: str = str(manifest["release"])
        self._contract_version: str = str(manifest["contract_version"])

    @property
    def model_dir(self) -> Path:
        return self._model_dir

    @property
    def model_sha256(self) -> str:
        return self._model_sha256

    @property
    def run_id(self) -> str:
        return self._run_id

    @property
    def target_mode(self) -> str:
        return self._target_mode

    @property
    def experiment(self) -> str:
        return self._experiment

    @property
    def data_id(self) -> str:
        return self._data_id

    @property
    def weight_mode(self) -> str:
        return self._weight_mode

    @property
    def loss_function(self) -> str:
        return self._loss_function

    @property
    def release(self) -> str:
        return self._release

    @property
    def contract_version(self) -> str:
        return self._contract_version

    @property
    def manifest(self) -> dict[str, Any]:
        return json.loads(json.dumps(self._manifest))

    def score_features(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Single prediction path converting validated 8-column X to (change, arrival)."""
        _validate_raw_feature_frame(X)
        try:
            frame = self._prepare_features(X)
        except PredictionInputError:
            raise
        except Exception as exc:
            raise PredictionInputError(f"Feature preparation failed: {exc}") from exc

        _validate_prepared_feature_frame(frame, expected_len=len(X))

        if len(frame) == 0:
            empty = np.empty(0, dtype=np.float64)
            return empty, empty.copy()

        d = frame["current_delay_min"].to_numpy(dtype="float64", copy=False)
        raw = _as_float64_vector(
            self._model.predict(frame, prediction_type="RawFormulaVal"),
            expected_len=len(frame),
        )

        if self._target_mode == "change":
            change = raw
            arrival = d + raw
        elif self._target_mode == "direct":
            arrival = raw
            change = raw - d
        else:
            raise PredictionArtifactError(f"Unknown target_mode {self._target_mode!r}")

        if not (np.isfinite(change).all() and np.isfinite(arrival).all()):
            raise PredictionArtifactError("Derived predictions contain non-finite values")
        if not np.allclose(arrival, d + change, atol=1e-8, rtol=0.0):
            raise PredictionArtifactError(
                "Internal arithmetic invariant failed: predicted_delay_min != current_delay_min + predicted_change_min"
            )
        return change, arrival

    def predict_batch(self, X: pd.DataFrame, ids: pd.DataFrame) -> pd.DataFrame:
        """Score an aligned batch and return exact PRED DataFrame preserving request order."""
        _validate_raw_feature_frame(X)
        sample_ids = _validate_ids_frame(ids, expected_len=len(X))

        change, arrival = self.score_features(X)

        pred = pd.DataFrame(
            {
                "sample_id": pd.Series(sample_ids, dtype="int64"),
                "predicted_change_min": pd.Series(change, dtype="float64"),
                "predicted_delay_min": pd.Series(arrival, dtype="float64"),
            },
            index=pd.RangeIndex(len(sample_ids)),
        )
        return pred

    def predict_one(
        self,
        record: Mapping[str, Any],
        *,
        scheduled_arrival_ist: datetime | str | None = None,
    ) -> dict[str, Any]:
        """Score one request mapping through score_features and attach optional IST ETA."""
        if not isinstance(record, Mapping):
            raise PredictionInputError(
                f"record must be a mapping of the eight approved features, got {type(record).__name__}"
            )

        keys = set(record.keys())
        expected = set(FEATURES)
        if keys != expected:
            missing = sorted(expected - keys)
            extra = sorted(keys - expected)
            details: list[str] = []
            if missing:
                details.append(f"missing={missing}")
            if extra:
                details.append(f"unexpected={extra}")
            raise PredictionInputError(
                f"record must contain exactly the eight approved predictor fields ({', '.join(details)})"
            )

        # Validate single-record field types before constructing the 1-row DataFrame
        row: dict[str, Any] = {}
        for col in CAT_FEATURES:
            val = record[col]
            if val is None or (isinstance(val, float) and math.isnan(val)):
                raise PredictionInputError(f"Missing categorical field {col!r}")
            if not isinstance(val, str):
                raise PredictionInputError(
                    f"Categorical field {col!r} must be a string (to preserve leading zeros), got {type(val).__name__}"
                )
            if val == "":
                raise PredictionInputError(f"Categorical field {col!r} cannot be empty")
            row[col] = val

        for col in NUM_FEATURES:
            val = record[col]
            if not _is_finite_real(val):
                raise PredictionInputError(
                    f"Numeric field {col!r} must be a finite real number, got {val!r}"
                )
            row[col] = float(val)

        # Validate scheduled_arrival_ist early if provided so malformed schedules fail cleanly
        one_row_df = pd.DataFrame({col: [row[col]] for col in FEATURES}, index=pd.RangeIndex(1))
        change_arr, arrival_arr = self.score_features(one_row_df)

        pred_change = float(change_arr[0])
        pred_delay = float(arrival_arr[0])
        eta_iso = compute_eta_ist(scheduled_arrival_ist, pred_delay)

        return {
            "experiment": self._experiment,
            "run_id": self._run_id,
            "predicted_change_min": pred_change,
            "predicted_delay_min": pred_delay,
            "eta_ist": eta_iso,
        }
