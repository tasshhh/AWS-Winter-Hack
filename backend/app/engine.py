"""Prediction interface. Implementations are pluggable and independent of any trained model.

BaselineEngine carries the latest observed delay forward. It is a baseline, not an ML model,
and is labelled as such in every response. TrainedModelEngine wraps the canonical Stage 3B
HistoricalPredictor (H4_s1_k10, contract 3B-v1, dataset V2.2) behind the modular PredictionEngine
interface so future models can replace H4 without changing the API or frontend.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
import math
import os
from pathlib import Path
import sys
import threading
from typing import Any, Mapping

from .errors import ModelUnavailable
from .features import ModelMetadata, build_h4_features, load_model_metadata
from .h4_sqlite import APPROVED_MANIFEST_SHA256, APPROVED_SQLITE_SHA256, SQLiteHistoricalPredictor
from .registry import Stop, Train
from .timeutil import ist_datetime

# Approved Stage 3B H4 model configuration (models/historical/results/selected_config.json)
APPROVED_CONFIG_NAME = "H4_s1_k10"
APPROVED_VARIANT = "H4"
APPROVED_MIN_SUPPORT = 1
APPROVED_K = 10.0
APPROVED_CONTRACT_VERSION = "3B-v1"
APPROVED_DATASET_RELEASE = "V2.2"
APPROVED_MODEL_IDENTITY = APPROVED_MANIFEST_SHA256

_REPO_ROOT = Path(__file__).resolve().parents[2]
_BACKEND_ROOT = Path(__file__).resolve().parents[1]

_PREDICTOR_CACHE_LOCK = threading.Lock()
_PREDICTOR_CACHE: dict[tuple[str, bool, str | None, str | None], Any] = {}


def clear_predictor_cache() -> None:
    """Clear cached predictor instances (primarily for tests)."""
    with _PREDICTOR_CACHE_LOCK:
        for pred in _PREDICTOR_CACHE.values():
            closer = getattr(pred, "close", None)
            if callable(closer):
                closer()
        _PREDICTOR_CACHE.clear()


def _resolve_model_path(model_path: str) -> Path:
    raw = Path(model_path)
    if raw.is_absolute():
        return raw.resolve()
    for candidate in (raw, _REPO_ROOT / raw, _BACKEND_ROOT / raw):
        if candidate.exists():
            return candidate.resolve()
    return (_REPO_ROOT / raw).resolve()


def _is_sqlite_path(path: Path) -> bool:
    return path.is_file() or path.suffix.lower() in (".sqlite", ".sqlite3", ".db")


def _import_historical_predictor():
    repo_str = str(_REPO_ROOT)
    if repo_str not in sys.path and (_REPO_ROOT / "models" / "historical").is_dir():
        sys.path.insert(0, repo_str)
    try:
        from models.historical.inference.predictor import HistoricalPredictor
    except Exception as exc:  # noqa: BLE001 - missing numpy/pandas/pyarrow or models package
        raise ModelUnavailable(
            f"Canonical HistoricalPredictor could not be imported: {exc}"
        ) from exc
    return HistoricalPredictor


def _resolve_expected_sqlite_sha256(
    explicit: str | None,
    *,
    require_production_training_rows: bool,
) -> str | None:
    """Resolve the trusted external expected SHA-256 for SQLite serving.

    Precedence:
      1. Explicit caller argument (if provided).
      2. `FOG_MODEL_SHA256` environment variable (trusted deployment override; fails closed if invalid).
      3. Built-in `APPROVED_SQLITE_SHA256` when `require_production_training_rows=True`, else `None`.
    """
    if explicit is not None:
        return explicit
    env_sha = os.environ.get("FOG_MODEL_SHA256", "").strip()
    if env_sha:
        return env_sha
    return APPROVED_SQLITE_SHA256 if require_production_training_rows else None


def _load_cached_predictor(
    model_path: str,
    *,
    require_production_training_rows: bool = True,
    expected_model_identity: str | None = APPROVED_MODEL_IDENTITY,
    expected_sqlite_sha256: str | None = None,
):
    resolved = _resolve_model_path(model_path)
    effective_sqlite_sha = (
        _resolve_expected_sqlite_sha256(
            expected_sqlite_sha256,
            require_production_training_rows=require_production_training_rows,
        )
        if _is_sqlite_path(resolved)
        else None
    )
    cache_key = (
        str(resolved),
        bool(require_production_training_rows),
        expected_model_identity,
        effective_sqlite_sha,
    )
    with _PREDICTOR_CACHE_LOCK:
        cached = _PREDICTOR_CACHE.get(cache_key)
        if cached is not None:
            return cached

    if _is_sqlite_path(resolved):
        try:
            predictor = (
                SQLiteHistoricalPredictor(resolved, expected_sqlite_sha256=effective_sqlite_sha)
                if require_production_training_rows
                else SQLiteHistoricalPredictor.from_fixture(resolved, expected_sqlite_sha256=effective_sqlite_sha)
            )
        except Exception as exc:  # noqa: BLE001 - FileNotFoundError, ValueError, sqlite3.DatabaseError
            raise ModelUnavailable(f"Failed to load SQLite H4 artifact from {resolved}: {exc}") from exc
    else:
        HistoricalPredictor = _import_historical_predictor()
        try:
            if require_production_training_rows:
                predictor = HistoricalPredictor(model_dir=resolved)
            else:
                predictor = HistoricalPredictor.from_fixture(model_dir=resolved)
        except Exception as exc:  # noqa: BLE001 - FileNotFoundError, ValueError, corrupt parquet/manifest
            raise ModelUnavailable(f"Failed to load H4 model artifacts from {resolved}: {exc}") from exc

    if expected_model_identity and predictor.model_identity != expected_model_identity:
        closer = getattr(predictor, "close", None)
        if callable(closer):
            closer()
        raise ModelUnavailable(
            f"Model manifest identity mismatch: expected {expected_model_identity}, "
            f"got {predictor.model_identity}."
        )

    with _PREDICTOR_CACHE_LOCK:
        existing = _PREDICTOR_CACHE.get(cache_key)
        if existing is not None:
            closer = getattr(predictor, "close", None)
            if callable(closer):
                closer()
            return existing
        _PREDICTOR_CACHE[cache_key] = predictor
        return predictor


@dataclass(frozen=True)
class PredictionContext:
    train: Train
    last_index: int
    current_delay_min: float  # latest observed delay (departure if departed): baseline carry-forward only
    as_of: datetime
    candidate_stops: tuple[tuple[int, Stop], ...]  # future stops where a prediction is allowed
    # Actual arrival minus scheduled arrival at the last observed halt. This is what the training
    # pipeline's current_delay_min means; a trained engine must use this, not current_delay_min.
    current_arrival_delay_min: float | None = None
    # Exact IST scheduled arrival timestamps (from provider halts or origin_date + sched_min).
    current_scheduled_arrival: datetime | None = None
    candidate_scheduled_arrivals: Mapping[int, datetime | None] | None = None
    raw_train_type: str | None = None


@dataclass(frozen=True)
class StopPrediction:
    stop_index: int
    delay_min: float
    scheduled_segment_duration_min: float | None = None
    model_identity: str | None = None
    model_config_name: str | None = None
    model_variant: str | None = None
    model_min_support: int | None = None
    model_k: float | None = None


@dataclass(frozen=True)
class EngineResult:
    method: str  # "baseline_carry_forward" | "trained_model"
    model_version: str | None
    predictions: tuple[StopPrediction, ...]
    interval_available: bool = False
    diagnostics: tuple[str, ...] = ()
    stop_fallbacks: tuple[tuple[int, str], ...] = ()


class PredictionEngine(ABC):
    method: str

    @abstractmethod
    def predict(self, ctx: PredictionContext) -> EngineResult: ...


class BaselineEngine(PredictionEngine):
    method = "baseline_carry_forward"

    def predict(self, ctx: PredictionContext) -> EngineResult:
        return EngineResult(
            self.method,
            None,
            tuple(StopPrediction(i, ctx.current_delay_min) for i, _ in ctx.candidate_stops),
        )


class TrainedModelEngine(PredictionEngine):
    """Canonical Stage 3B H4 predictor wrapped in the pluggable PredictionEngine interface."""

    method = "trained_model"

    def __init__(
        self,
        model_path: str = "",
        *,
        variant: str = APPROVED_VARIANT,
        min_support: int = APPROVED_MIN_SUPPORT,
        k: float = APPROVED_K,
        config_name: str = APPROVED_CONFIG_NAME,
        require_production_training_rows: bool = True,
        expected_model_identity: str | None = APPROVED_MODEL_IDENTITY,
        expected_sqlite_sha256: str | None = None,
        metadata: ModelMetadata | None = None,
        predictor: Any | None = None,
    ):
        self.model_path = model_path.strip() if isinstance(model_path, str) else str(model_path)
        self.variant = variant
        self.min_support = min_support
        self.k = float(k)
        self.config_name = config_name
        self.require_production_training_rows = require_production_training_rows
        self.expected_model_identity = expected_model_identity if require_production_training_rows else None
        self.expected_sqlite_sha256 = expected_sqlite_sha256
        self._metadata = metadata
        self._predictor = predictor

    def _get_metadata(self) -> ModelMetadata:
        if self._metadata is None:
            try:
                self._metadata = load_model_metadata()
            except Exception as exc:  # noqa: BLE001
                raise ModelUnavailable(f"Failed to load canonical V2.2 model metadata: {exc}") from exc
        return self._metadata

    def _get_predictor(self):
        if self._predictor is not None:
            return self._predictor
        if not self.model_path:
            raise ModelUnavailable("No approved model artifact is configured (FOG_MODEL_PATH is empty).")
        self._predictor = _load_cached_predictor(
            self.model_path,
            require_production_training_rows=self.require_production_training_rows,
            expected_model_identity=self.expected_model_identity,
            expected_sqlite_sha256=self.expected_sqlite_sha256,
        )
        return self._predictor

    def is_available(self) -> bool:
        """Return True if the configured model artifact can be loaded and validated."""
        try:
            self._get_predictor()
            self._get_metadata()
            return True
        except ModelUnavailable:
            return False

    def model_version_label(self, predictor: Any) -> str:
        identity = getattr(predictor, "model_identity", None)
        short_id = str(identity)[:12] if identity else "unknown"
        return f"{self.config_name}:{short_id}"

    def _scheduled_arrivals(
        self, ctx: PredictionContext, stop_idx: int, dest_stop: Stop
    ) -> tuple[datetime | None, datetime | None]:
        """Resolve (current_scheduled_arrival, destination_scheduled_arrival) for segment duration."""
        if ctx.candidate_scheduled_arrivals is not None:
            return ctx.current_scheduled_arrival, ctx.candidate_scheduled_arrivals.get(stop_idx)
        # Fallback for direct callers that did not supply explicit timestamp maps.
        # Origin (last_index == 0) has no scheduled arrival in V2.2.
        if ctx.last_index <= 0:
            return None, None
        curr_stop = ctx.train.stops[ctx.last_index]
        base_day = ctx.as_of.date()
        return (
            ist_datetime(base_day, curr_stop.sched_min),
            ist_datetime(base_day, dest_stop.sched_min),
        )

    def predict(self, ctx: PredictionContext) -> EngineResult:
        predictor = self._get_predictor()
        metadata = self._get_metadata()

        if ctx is None or not ctx.candidate_stops:
            raise ModelUnavailable("No candidate stops provided for trained model prediction.")

        current_stop = ctx.train.stops[ctx.last_index]
        observed_identity = getattr(predictor, "model_identity", None)
        observed_identity_str = observed_identity if isinstance(observed_identity, str) else None
        predictions: list[StopPrediction] = []
        stop_fallbacks: list[tuple[int, str]] = []
        diagnostics: list[str] = []

        for stop_idx, dest_stop in ctx.candidate_stops:
            curr_sched_arr, dest_sched_arr = self._scheduled_arrivals(ctx, stop_idx, dest_stop)
            features, feat_err = build_h4_features(
                train_no=ctx.train.number,
                current_station_code=current_stop.code,
                destination_station_code=dest_stop.code,
                current_arrival_delay_min=ctx.current_arrival_delay_min,
                current_scheduled_arrival=curr_sched_arr,
                destination_scheduled_arrival=dest_sched_arr,
                metadata=metadata,
                raw_train_type=ctx.raw_train_type,
            )
            if features is None:
                stop_fallbacks.append((stop_idx, f"{dest_stop.code}: {feat_err}"))
                continue

            try:
                out = predictor.predict_one(
                    features,
                    variant=self.variant,
                    min_support=self.min_support,
                    k=self.k,
                )
            except Exception as exc:  # noqa: BLE001
                stop_fallbacks.append((stop_idx, f"{dest_stop.code}: H4 inference failed ({exc})"))
                continue

            if out.get("baseline_fallback"):
                stop_fallbacks.append(
                    (stop_idx, f"{dest_stop.code}: H4 found no supported level across L1-L5 (baseline_fallback=True).")
                )
                continue

            pred_delay = out.get("predicted_delay_min")
            if pred_delay is None or not math.isfinite(float(pred_delay)):
                stop_fallbacks.append((stop_idx, f"{dest_stop.code}: H4 returned non-finite delay."))
                continue

            pred_delay_f = float(pred_delay)
            predictions.append(
                StopPrediction(
                    stop_idx,
                    pred_delay_f,
                    scheduled_segment_duration_min=float(features["scheduled_segment_duration_min"]),
                    model_identity=observed_identity_str,
                    model_config_name=self.config_name,
                    model_variant=self.variant,
                    model_min_support=self.min_support,
                    model_k=self.k,
                )
            )
            diagnostics.append(
                f"H4({current_stop.code}->{dest_stop.code}): level={out.get('selected_level')}, "
                f"levels_used={out.get('levels_used')}, n={out.get('selected_journey_count')}, "
                f"change={float(out.get('predicted_change_min', 0.0)):+.2f}m, "
                f"delay={pred_delay_f:.2f}m"
            )

        if not predictions:
            reasons = "; ".join(reason for _, reason in stop_fallbacks) or "No valid H4 predictions produced."
            raise ModelUnavailable(reasons)

        version = self.model_version_label(predictor)
        identity = getattr(predictor, "model_identity", None)
        sqlite_sha = getattr(predictor, "sqlite_sha256", None)
        sha_note = f", sqlite_sha256={sqlite_sha}" if sqlite_sha else ""
        header_diag = (
            f"Model {self.config_name} (backend={type(predictor).__name__}, variant={self.variant}, "
            f"min_support={self.min_support}, k={self.k:g}, contract={APPROVED_CONTRACT_VERSION}, "
            f"release={APPROVED_DATASET_RELEASE}, identity={identity}{sha_note})."
        )
        return EngineResult(
            method=self.method,
            model_version=version,
            predictions=tuple(predictions),
            interval_available=False,
            diagnostics=(header_diag, *diagnostics),
            stop_fallbacks=tuple(stop_fallbacks),
        )
