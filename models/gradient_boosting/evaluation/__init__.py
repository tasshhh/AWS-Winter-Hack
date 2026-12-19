"""Fog Mode Stage 3C (contract 3C-v1) • Agent 4 evaluation package."""

from __future__ import annotations

from typing import Any

from models.gradient_boosting.evaluation.metrics import (
    BENCHMARK_POPULATION,
    BENCHMARK_REFERENCES,
    CAT,
    CONTRACT_VERSION,
    DEFAULT_BOOTSTRAP_REPLICATES,
    DEFAULT_BOOTSTRAP_SEED,
    DELAY_BUCKET_LABELS,
    DELAY_EDGES,
    DURATION_BUCKET_LABELS,
    DURATION_EDGES,
    EXPECTED_H4_MODEL_SHA256,
    EXPERIMENT_ORDER,
    EXPERIMENT_REGISTRY,
    FEATURES,
    HISTORICAL_AUDIT_EXPECTATIONS,
    IDENTITY_TOLERANCE,
    IDS,
    LABELS,
    NUM,
    REGRESSION_TOLERANCE,
    RELEASE_NAME,
    PairedBootstrapResult,
    bucket_delay,
    bucket_duration,
    classify_delta,
    classify_journey_pair_bin,
    classify_l1_support_bin,
    classify_service_journey_bin,
    classify_signed_error_regime,
    compute_aggregate_metrics,
    compute_gain,
    compute_paired_journey_bootstrap,
    compute_signed_errors,
    rank_leaderboard,
)


def __getattr__(name: str) -> Any:
    if name in {"EvaluationBlockerError", "EvaluationContractError", "evaluate_runs"}:
        from models.gradient_boosting.evaluation import evaluate as _eval_mod

        return getattr(_eval_mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "BENCHMARK_POPULATION",
    "BENCHMARK_REFERENCES",
    "CAT",
    "CONTRACT_VERSION",
    "DEFAULT_BOOTSTRAP_REPLICATES",
    "DEFAULT_BOOTSTRAP_SEED",
    "DELAY_BUCKET_LABELS",
    "DELAY_EDGES",
    "DURATION_BUCKET_LABELS",
    "DURATION_EDGES",
    "EXPECTED_H4_MODEL_SHA256",
    "EXPERIMENT_ORDER",
    "EXPERIMENT_REGISTRY",
    "EvaluationBlockerError",
    "EvaluationContractError",
    "FEATURES",
    "HISTORICAL_AUDIT_EXPECTATIONS",
    "IDENTITY_TOLERANCE",
    "IDS",
    "LABELS",
    "NUM",
    "PairedBootstrapResult",
    "REGRESSION_TOLERANCE",
    "RELEASE_NAME",
    "bucket_delay",
    "bucket_duration",
    "classify_delta",
    "classify_journey_pair_bin",
    "classify_l1_support_bin",
    "classify_service_journey_bin",
    "classify_signed_error_regime",
    "compute_aggregate_metrics",
    "compute_gain",
    "compute_paired_journey_bootstrap",
    "compute_signed_errors",
    "evaluate_runs",
    "rank_leaderboard",
]
