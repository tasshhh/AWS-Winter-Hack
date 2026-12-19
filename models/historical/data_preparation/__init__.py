"""Stage 3B data preparation, batch loading, validation, and support diagnostics."""

from __future__ import annotations

import importlib
from typing import Any

from .bucketing import (
    BUCKET_CONFIG_PATH,
    DELAY_BUCKET_LABELS,
    DELAY_EDGES,
    DURATION_BUCKET_LABELS,
    DURATION_EDGES,
    add_bucket_columns,
    get_delay_bucket,
    get_delay_buckets,
    get_duration_bucket,
    get_duration_buckets,
    load_bucket_config,
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ALLOWED_SPLITS": (".prepare_datasets", "ALLOWED_SPLITS"),
    "CONTRACT_VERSION": (".prepare_datasets", "CONTRACT_VERSION"),
    "FEATURE_COLUMNS": (".prepare_datasets", "FEATURE_COLUMNS"),
    "ID_COLUMNS": (".prepare_datasets", "ID_COLUMNS"),
    "PREDICTOR_COLUMNS": (".prepare_datasets", "PREDICTOR_COLUMNS"),
    "TARGET_COLUMNS": (".prepare_datasets", "TARGET_COLUMNS"),
    "TRAIN_TYPE_NORMALIZATION_MAP": (".prepare_datasets", "TRAIN_TYPE_NORMALIZATION_MAP"),
    "DataIntegrityError": (".prepare_datasets", "DataIntegrityError"),
    "normalize_train_type_series": (".prepare_datasets", "normalize_train_type_series"),
    "prepare_datasets": (".prepare_datasets", "prepare_datasets"),
    "generate_batches": (".data_loader", "generate_batches"),
    "get_dataset_info": (".data_loader", "get_dataset_info"),
    "load_features": (".data_loader", "load_features"),
    "load_targets": (".data_loader", "load_targets"),
    "KEYS": (".support", "KEYS"),
    "LEVELS": (".support", "LEVELS"),
    "VALIDATION_SUPPORT_COLUMNS": (".support", "VALIDATION_SUPPORT_COLUMNS"),
    "compute_support": (".support", "compute_support"),
    "validate_datasets": (".validate_datasets", "validate_datasets"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        module_name, attr_name = _LAZY_EXPORTS[name]
        module = importlib.import_module(module_name, __name__)
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BUCKET_CONFIG_PATH",
    "DELAY_BUCKET_LABELS",
    "DELAY_EDGES",
    "DURATION_BUCKET_LABELS",
    "DURATION_EDGES",
    "add_bucket_columns",
    "get_delay_bucket",
    "get_delay_buckets",
    "get_duration_bucket",
    "get_duration_buckets",
    "load_bucket_config",
    *_LAZY_EXPORTS.keys(),
]
