"""Configuration, frozen contract constants, and schemas for Stage 3C Ensemble Investigation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping
import re

CONTRACT_VERSION = "3C-v1"
ENSEMBLE_CONTRACT_VERSION = "3C-ensemble-v1"
RELEASE_NAME = "V2.2"
ALLOWED_SPLIT = "validation"
FORBIDDEN_SPLITS: tuple[str, ...] = ("test", "boundary_quarantine", "train")

# Frozen V2.2 / Stage 3C-v1 provenance expectations (verified from local manifests).
EXPECTED_DATA_ID = "987c977bef815ff2b7515afabe5b8152138c98b619ed49d48f9f38008eeec2bc"

EXPECTED_H4_CONFIG_ID = "H4_s1_k10"
EXPECTED_H4_VARIANT = "H4"
EXPECTED_H4_MIN_SUPPORT = 1
EXPECTED_H4_K = 10.0
EXPECTED_H4_MODEL_SHA256 = "fe262467bc763770b7e58019a7baf91f545353b569346d51021af1b66d170428"

EXPECTED_G1_RUN_ID = "g1_v1"
EXPECTED_G1_EXPERIMENT = "G1"
EXPECTED_G1_MODEL_SHA256 = "74b0dc2955cab2068c687d3f3798e867a46fc67c36462b2487b7aef7463b3ecf"
EXPECTED_G1_PREDICTION_SHA256 = "83f5355870461086e64684aba7151c36e6f414c5b2518c08dcfdd53abb0cd48a"

EXPECTED_G4_RUN_ID = "g4_v1"
EXPECTED_G4_EXPERIMENT = "G4"
EXPECTED_G4_MODEL_SHA256 = "433f62602793bd8923effd2b284174bfc69cffe8a928c8a57d10f3dd428d4d63"
EXPECTED_G4_PREDICTION_SHA256 = "c2dfefadc22fa64c65f8d50e43b504a690930d714c83185b2df6345ab5d164ab"

EXPECTED_COMPARISON_ID = "g1_g4_v1"
EXPECTED_COMPARISON_PARQUET_SHA256 = (
    "46c156b77fe237664641aed6a6b3bd8ac0e0599708d6bfd92d1c2fa81843c800"
)

EXPECTED_POPULATION: Mapping[str, int] = {
    "pairs": 1_518_787,
    "journeys": 15_702,
    "trains": 1_683,
}

# Exact historical/Stage 3C reference figures for preflight reconciliation.
BENCHMARK_REFERENCES: Mapping[str, Mapping[str, float]] = {
    "M0": {
        "pair_mae": 28.25351020,
        "journey_mae": 21.36725216,
        "bias": 19.61707863,
    },
    "H4_s1_k10": {
        "pair_mae": 19.73518360,
        "journey_mae": 15.86856194,
        "bias": 4.26485705,
    },
    "g1_v1": {
        "pair_mae": 19.93714317,
    },
}

HISTORICAL_SERVICE_EXPECTATIONS: Mapping[str, Any] = {
    "total_trains": 1_683,
    "h4_worse_than_m0_trains": 254,
    "trains_ge10_journeys": 923,
    "h4_worse_than_m0_trains_ge10": 76,
    "train_12004_pairs": 315,
    "train_12004_journeys": 15,
}

COMPARISON_REQUIRED_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "journey_id",
    "train_no",
    "actual_delay_min",
    "M0_predicted_delay_min",
    "H4_s1_k10_predicted_delay_min",
    "g1_v1",
    "g4_v1",
)

BASE_MODELS: tuple[str, ...] = ("H4_s1_k10", "g1_v1", "g4_v1")
MODEL_DISPLAY_NAMES: Mapping[str, str] = {
    "M0": "M0 (Carry-Forward)",
    "H4_s1_k10": "H4 (H4_s1_k10)",
    "g1_v1": "G1 (g1_v1)",
    "g4_v1": "G4 (g4_v1)",
}
MODEL_COLUMN_MAP: Mapping[str, str] = {
    "M0": "M0_predicted_delay_min",
    "H4_s1_k10": "H4_s1_k10_predicted_delay_min",
    "g1_v1": "g1_v1",
    "g4_v1": "g4_v1",
}

# Numerical tolerances (minutes).
IDENTITY_TOLERANCE = 1e-8
TIE_TOLERANCE = 1e-8
REGRESSION_TOLERANCE = 1e-8
BENCHMARK_TOLERANCE = 1e-6
LEADERBOARD_TOLERANCE = 1e-6

# Evaluation quantiles and thresholds.
QUANTILE_PROBS: tuple[float, ...] = (0.50, 0.90, 0.95, 0.99)
WITHIN_THRESHOLDS_MIN: tuple[float, ...] = (5.0, 10.0, 15.0, 30.0)

# Small subgroup flagging thresholds.
SMALL_GROUP_JOURNEY_THRESHOLD = 10
SMALL_GROUP_PAIR_THRESHOLD = 100
MIN_CORRELATION_SUBGROUP_PAIRS = 100
MIN_CORRELATION_SUBGROUP_JOURNEYS = 10

# Train category grouping (Section 15).
PRIMARY_TRAIN_CATEGORIES: tuple[str, ...] = ("EMU", "PAS", "MEX", "SUF", "SHT", "RAJ")
TRAIN_CATEGORY_ORDER: tuple[str, ...] = ("EMU", "PAS", "MEX", "SUF", "SHT", "RAJ", "Other")

# Delay and duration subgroup orderings (Section 15).
CURRENT_DELAY_GROUP_ORDER: tuple[str, ...] = (
    "<=0 (early or on time)",
    "1-15 min",
    "16-30 min",
    "31-60 min",
    "61-120 min",
    ">120 min",
)
SEVERE_DELAY_ORDER: tuple[str, ...] = ("delay_ge_120", "delay_lt_120")
DURATION_GROUP_ORDER: tuple[str, ...] = (
    "<30 min",
    "30-59 min",
    "60-119 min",
    "120-239 min",
    ">=240 min",
)
LONG_DURATION_ORDER: tuple[str, ...] = ("duration_ge_240", "duration_lt_240")
L1_SUPPORT_BINS: tuple[str, ...] = ("0", "1-2", "3-5", "6-10", "11-20", "21+")
ZERO_SUPPORT_ORDER: tuple[str, ...] = ("zero_l1_support", "nonzero_l1_support")
JOURNEY_PAIR_BINS: tuple[str, ...] = ("1", "2-10", "11-50", "51-100", "101+")
SERVICE_JOURNEY_BINS: tuple[str, ...] = ("1-2", "3-9", ">=10")

# Stage 3B L1 delay edges (used only to look up L1 support in frozen L1.parquet).
STAGE3B_DELAY_EDGES: tuple[float, ...] = (0.0, 15.0, 30.0, 60.0, 120.0, 240.0)

# Temporal robustness default cutoff (IST): Jan 1-7 early, Jan 8-15 late.
DEFAULT_TEMPORAL_CUTOFF_IST = "2026-01-08T00:00:00+05:30"

# Defaults for search and bootstrap.
DEFAULT_WEIGHT_STEP = 0.05
DEFAULT_BOOTSTRAP_REPLICATES = 1_000
DEFAULT_BOOTSTRAP_SEED = 42
DEFAULT_EXPERIMENT_ID = "h4_g1_g4_v1"

# Practical significance interpretation bands (pair MAE gain vs H4 in minutes).
PRACTICAL_GAIN_BANDS: tuple[tuple[float, str], ...] = (
    (0.0, "regression (<0s)"),
    (0.10, "below_6s (<0.10 min)"),
    (0.25, "6_to_15s (0.10-0.25 min)"),
    (0.50, "15_to_30s (0.25-0.50 min)"),
    (1.00, "30_to_60s (0.50-1.00 min)"),
)

SAFE_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
SHA256_HEX_PATTERN = re.compile(r"^[0-9a-f]{64}$")

REPO_ROOT = Path(__file__).resolve().parents[2]
ENSEMBLE_ROOT = Path(__file__).resolve().parent
DEFAULT_EVALUATION_DIR = (
    REPO_ROOT / "models" / "gradient_boosting" / "local" / "evaluation" / EXPECTED_COMPARISON_ID
)
DEFAULT_GB_LOCAL_ROOT = REPO_ROOT / "models" / "gradient_boosting" / "local"
DEFAULT_HISTORICAL_ROOT = REPO_ROOT / "models" / "historical"
DEFAULT_V22_RELEASE_ROOT = REPO_ROOT / "V2.2" / "Release"
DEFAULT_OUTPUT_ROOT = ENSEMBLE_ROOT / "local" / "evaluation"


def classify_practical_gain_band(gain_min: float) -> str:
    """Classify pair MAE gain (in minutes) into the descriptive interpretation band."""
    if gain_min < 0.0:
        return "regression (<0s)"
    if gain_min < 0.10:
        return "below_6s (<0.10 min)"
    if gain_min < 0.25:
        return "6_to_15s (0.10-0.25 min)"
    if gain_min < 0.50:
        return "15_to_30s (0.25-0.50 min)"
    if gain_min < 1.00:
        return "30_to_60s (0.50-1.00 min)"
    return "at_least_60s (>=1.00 min)"


def validate_safe_name(value: str, label: str) -> str:
    """Validate that an experiment identifier is a safe single directory name."""
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a non-empty string, got {value!r}")
    if "/" in value or "\\" in value or ".." in value or value in {".", ".."}:
        raise ValueError(f"{label} must not contain path separators or '..': {value!r}")
    if not SAFE_NAME_PATTERN.match(value):
        raise ValueError(
            f"{label} {value!r} does not match allowed pattern {SAFE_NAME_PATTERN.pattern}"
        )
    return value


def is_valid_sha256(value: Any) -> bool:
    return isinstance(value, str) and bool(SHA256_HEX_PATTERN.match(value))


@dataclass(frozen=True)
class EnsembleConfig:
    """Runtime configuration for a Stage 3C ensemble evaluation run."""

    experiment_id: str = DEFAULT_EXPERIMENT_ID
    mode: str = "full"  # "preflight" | "quick" | "fixed" | "full"
    evaluation_dir: Path = DEFAULT_EVALUATION_DIR
    gb_local_root: Path = DEFAULT_GB_LOCAL_ROOT
    historical_root: Path = DEFAULT_HISTORICAL_ROOT
    v22_release_root: Path = DEFAULT_V22_RELEASE_ROOT
    output_dir: Path | None = None

    # Optional experiment toggles (derived from mode unless explicitly overridden).
    run_weight_search: bool = True
    weight_step: float = DEFAULT_WEIGHT_STEP
    run_temporal_robustness: bool = True
    temporal_cutoff_ist: str = DEFAULT_TEMPORAL_CUTOFF_IST
    run_subgroups: bool = True
    run_service_regressions: bool = True
    run_bootstrap: bool = True
    bootstrap_replicates: int = DEFAULT_BOOTSTRAP_REPLICATES
    seed: int = DEFAULT_BOOTSTRAP_SEED
    generate_plots: bool = True

    # Integrity / expectation overrides (used for synthetic test fixtures).
    verify_production_population: bool = True
    verify_expected_hashes: bool = True
    expected_data_id: str | None = EXPECTED_DATA_ID
    expected_h4_model_sha256: str | None = EXPECTED_H4_MODEL_SHA256
    expected_g1_model_sha256: str | None = EXPECTED_G1_MODEL_SHA256
    expected_g1_prediction_sha256: str | None = EXPECTED_G1_PREDICTION_SHA256
    expected_g4_model_sha256: str | None = EXPECTED_G4_MODEL_SHA256
    expected_g4_prediction_sha256: str | None = EXPECTED_G4_PREDICTION_SHA256
    expected_comparison_sha256: str | None = None  # Verified against manifest; override if strict
    expected_population: Mapping[str, int] | None = field(
        default_factory=lambda: dict(EXPECTED_POPULATION)
    )
    allow_missing_enrichment: bool = True

    def resolved_output_dir(self) -> Path:
        if self.output_dir is not None:
            return Path(self.output_dir)
        safe_id = validate_safe_name(self.experiment_id, "experiment_id")
        return DEFAULT_OUTPUT_ROOT / safe_id
