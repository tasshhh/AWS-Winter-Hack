"""Stage 3B training package for fitting L1-L5 historical lookup tables."""

from typing import Any

from .contract import (
    CONTRACT_VERSION,
    DELAY_EDGES,
    DURATION_EDGES,
    EXPECTED_RUN_MODE,
    EXPECTED_TRAINING_JOURNEYS,
    EXPECTED_TRAINING_PARTITIONS,
    EXPECTED_TRAINING_ROWS,
    FEATURE_COLUMNS,
    FEATURE_TYPES,
    KEYS,
    LEVELS,
    PRODUCTION_ARTIFACTS_ROOT,
    RELEASE_NAME,
    RELEASE_TRAINING_EXPECTATIONS,
    RESIDUAL_ABS_TOL_MIN,
    STAT_COLUMNS,
    TARGET_COLUMNS,
    TARGET_TYPES,
    TRAINING_SPLIT,
)


def __getattr__(name: str) -> Any:
    if name in ("fit", "fit_fixture", "FitResult"):
        from . import fit as _fit_module

        return getattr(_fit_module, name)
    if name in (
        "InputValidationSummary",
        "TrainingValidationError",
        "validate_training_partitions",
        "require_release_manifest",
    ):
        from . import validation as _validation_module

        return getattr(_validation_module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CONTRACT_VERSION",
    "DELAY_EDGES",
    "DURATION_EDGES",
    "EXPECTED_RUN_MODE",
    "EXPECTED_TRAINING_JOURNEYS",
    "EXPECTED_TRAINING_PARTITIONS",
    "EXPECTED_TRAINING_ROWS",
    "FEATURE_COLUMNS",
    "FEATURE_TYPES",
    "FitResult",
    "InputValidationSummary",
    "KEYS",
    "LEVELS",
    "PRODUCTION_ARTIFACTS_ROOT",
    "RELEASE_NAME",
    "RELEASE_TRAINING_EXPECTATIONS",
    "RESIDUAL_ABS_TOL_MIN",
    "STAT_COLUMNS",
    "TARGET_COLUMNS",
    "TARGET_TYPES",
    "TRAINING_SPLIT",
    "TrainingValidationError",
    "fit",
    "fit_fixture",
    "require_release_manifest",
    "validate_training_partitions",
]
