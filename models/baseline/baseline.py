"""Stage 3A deterministic persistence baseline model for train arrival delay prediction.

Mathematical formulation:
    Let S_i = scheduled arrival at current station,
        A_i = actual arrival at current station,
        S_j = scheduled arrival at destination,
        A_j = actual arrival at destination.
    Current delay:                D_i = A_i - S_i
    Predicted destination delay:  D_hat_j = D_i   (identity function f(x) = x)
    Predicted delay change:       Delta_hat = 0
    Predicted destination arrival: A_hat_j = S_j + D_i
    Prediction error:             e_j = D_j - D_hat_j = D_j - D_i
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


INPUT_FEATURE = "current_delay_min"
PREDICTION_TARGET = "target_arrival_delay_min"
DELAY_CHANGE_TARGET = "target_delay_change_min"


@dataclass(frozen=True)
class BaselineModelSpec:
    """Immutable specification metadata for the Stage 3A deterministic baseline."""

    stage: str = "Stage 3A"
    model_type: str = "Deterministic baseline"
    input_feature: str = INPUT_FEATURE
    prediction_target: str = PREDICTION_TARGET
    prediction_function: str = "Identity function, f(x) = x"
    predicted_delay_change: float = 0.0
    trainable_parameters: int = 0
    hyperparameters: None = None
    training_procedure: None = None
    loss_function: None = None
    primary_evaluation_metric: str = "MAE"
    optimiser: None = None
    learning_rate: None = None
    epochs: None = None
    feature_scaling: None = None
    regularisation: None = None
    batch_processing: str = "File-wise or chunk-wise"
    computational_complexity: str = "O(N)"


class PersistenceBaselineModel:
    """Deterministic carry-forward baseline assuming zero additional delay change.

    Implements f(x) = x on `current_delay_min` with zero trainable parameters.
    """

    spec = BaselineModelSpec()

    def fit(self, X: Any = None, y: Any = None) -> "PersistenceBaselineModel":
        """No-op fit method for API compatibility; model has 0 trainable parameters."""
        return self

    def predict(self, current_delay: pd.DataFrame | pd.Series | np.ndarray) -> np.ndarray:
        """Predict destination arrival delay (minutes) as f(x) = x.

        Args:
            current_delay: DataFrame containing `current_delay_min`, or 1-D array-like
                of current delays in minutes.

        Returns:
            1-D float64 NumPy array of predicted destination arrival delays in minutes.
        """
        if isinstance(current_delay, pd.DataFrame):
            if INPUT_FEATURE not in current_delay.columns:
                raise KeyError(
                    f"Input DataFrame missing required feature column '{INPUT_FEATURE}'"
                )
            values = current_delay[INPUT_FEATURE].to_numpy(dtype=np.float64, copy=True)
        else:
            values = np.asarray(current_delay, dtype=np.float64).copy()
            if values.ndim != 1:
                raise ValueError(
                    f"Expected 1-D array of current delays, got shape {values.shape}"
                )

        if np.isnan(values).any():
            raise ValueError("Input current_delay_min contains NaN values")
        return values

    def predict_delay_change(
        self, current_delay: pd.DataFrame | pd.Series | np.ndarray
    ) -> np.ndarray:
        """Predict delay change between current and destination stations (always 0.0)."""
        preds = self.predict(current_delay)
        return np.zeros_like(preds, dtype=np.float64)

    def predict_arrival_time(
        self,
        destination_scheduled_arrival: pd.Series,
        current_delay: pd.DataFrame | pd.Series | np.ndarray,
    ) -> pd.Series:
        """Compute predicted destination arrival timestamp A_hat_j = S_j + D_i."""
        delay_min = self.predict(current_delay)
        if len(destination_scheduled_arrival) != len(delay_min):
            raise ValueError(
                "Length mismatch between destination_scheduled_arrival "
                f"({len(destination_scheduled_arrival)}) and current_delay ({len(delay_min)})"
            )
        return destination_scheduled_arrival + pd.to_timedelta(delay_min, unit="m")

    def compute_errors(
        self,
        actual_delay: pd.Series | np.ndarray,
        predicted_delay: pd.Series | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute signed error (y - y_hat), absolute error, and squared error."""
        actual = np.asarray(actual_delay, dtype=np.float64)
        predicted = np.asarray(predicted_delay, dtype=np.float64)
        if actual.shape != predicted.shape:
            raise ValueError(
                f"Shape mismatch between actual {actual.shape} and predicted {predicted.shape}"
            )
        if np.isnan(actual).any() or np.isnan(predicted).any():
            raise ValueError("Actual or predicted delay arrays contain NaN values")
        error = actual - predicted
        abs_error = np.abs(error)
        sq_error = np.square(error)
        return error, abs_error, sq_error
