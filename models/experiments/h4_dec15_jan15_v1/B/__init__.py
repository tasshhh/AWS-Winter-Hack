"""Stage B: Fresh H4 retraining adapter, verification, and handoff for h4_dec15_jan15_v1."""

from __future__ import annotations

from .adapter import (
    CandidateFitResult,
    H4CandidatePredictor,
    fit_h4_candidate,
    load_candidate_predictor,
)
from .contract import (
    FROZEN_CONFIG_ID,
    FROZEN_K,
    FROZEN_MIN_SUPPORT,
    FROZEN_VARIANT,
    ORIGINAL_H4_MANIFEST_SHA256,
)

__all__ = [
    "CandidateFitResult",
    "FROZEN_CONFIG_ID",
    "FROZEN_K",
    "FROZEN_MIN_SUPPORT",
    "FROZEN_VARIANT",
    "H4CandidatePredictor",
    "ORIGINAL_H4_MANIFEST_SHA256",
    "fit_h4_candidate",
    "load_candidate_predictor",
]
