"""Stage A: Cohort construction, leakage audit, and immutable data adapter."""

from .adapter import CohortAdapter, load_cohort_adapter
from .contract import (
    COHORT_NAMES,
    COHORT_WINDOWS_IST,
    CONTRACT_VERSION,
    FORBIDDEN_PATH_TOKENS,
    H4_FEATURE_COLUMNS,
    H4_PREDICTOR_COLUMNS,
    INDEX_COLUMNS,
    LABEL_COLUMNS,
    PERMITTED_SPLITS,
    CohortContractError,
    assert_path_allowed,
    sha256_file,
    sha256_int64_le,
    sha256_string_set,
)

__all__ = [
    "COHORT_NAMES",
    "COHORT_WINDOWS_IST",
    "CONTRACT_VERSION",
    "FORBIDDEN_PATH_TOKENS",
    "H4_FEATURE_COLUMNS",
    "H4_PREDICTOR_COLUMNS",
    "INDEX_COLUMNS",
    "LABEL_COLUMNS",
    "PERMITTED_SPLITS",
    "CohortAdapter",
    "CohortContractError",
    "assert_path_allowed",
    "load_cohort_adapter",
    "sha256_file",
    "sha256_int64_le",
    "sha256_string_set",
]
