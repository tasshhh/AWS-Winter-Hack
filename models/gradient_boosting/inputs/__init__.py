"""Fog Mode Stage 3C • Input preparation: inputs, journey weights, and CatBoost Pools."""

from typing import Any

__all__ = [
    "ALLOWED_SPLITS",
    "CAT",
    "CONTRACT_VERSION",
    "DataIntegrityError",
    "FEATURES",
    "FORBIDDEN_SPLITS",
    "IDS",
    "LABELS",
    "NUM",
    "RELEASE_NAME",
    "build_pools",
    "compute_journey_weights",
    "iter_batches",
    "prepare_features",
    "verify_data",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from . import pipeline

        return getattr(pipeline, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

