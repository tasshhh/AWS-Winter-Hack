"""Fog Mode H5-v1 inference package (Agent 3)."""

from models.weather.h5.inference.contract import (
    CONTRACT_VERSION,
    DATA_ID_EXPECTED,
    H4_MANIFEST_SHA256_EXPECTED,
    RELEASE_NAME,
    RUN_ID,
    STAGE_NAME,
)
from models.weather.h5.inference.predictor import H5Predictor

__all__ = [
    "CONTRACT_VERSION",
    "DATA_ID_EXPECTED",
    "H4_MANIFEST_SHA256_EXPECTED",
    "H5Predictor",
    "RELEASE_NAME",
    "RUN_ID",
    "STAGE_NAME",
]
