"""Prediction interface. Implementations are pluggable and independent of any trained model.

BaselineEngine carries the latest observed delay forward. It is a baseline, not an ML model,
and is labelled as such in every response. TrainedModelEngine is a deliberate placeholder: the
approved feature schema and artifact format are owned by the model team (see the provisional
allowlist in PR #3) and are not invented here.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime

from .errors import ModelUnavailable
from .registry import Stop, Train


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


@dataclass(frozen=True)
class StopPrediction:
    stop_index: int
    delay_min: float


@dataclass(frozen=True)
class EngineResult:
    method: str  # "baseline_carry_forward" | "trained_model"
    model_version: str | None
    predictions: tuple[StopPrediction, ...]
    interval_available: bool = False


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
    method = "trained_model"

    def __init__(self, model_path: str = ""):
        self.model_path = model_path

    def predict(self, ctx: PredictionContext) -> EngineResult:
        if not self.model_path:
            raise ModelUnavailable("No approved model artifact is configured (FOG_MODEL_PATH is empty).")
        raise ModelUnavailable(
            "Model artifact loading is not implemented: the approved feature schema and artifact "
            "format have not been provided by the model team."
        )
