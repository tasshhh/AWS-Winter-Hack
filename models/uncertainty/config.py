"""Frozen contract constants, bucket definitions, and configuration for H6 uncertainty."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping
import json

EXPERIMENT_CONTRACT_VERSION = "H6-v1"
RELEASE_NAME = "V2.2"
ALLOWED_SPLIT = "validation"
FORBIDDEN_SPLITS: tuple[str, ...] = ("test", "boundary_quarantine", "train")

# Verified read-only production input expectations.
EXPECTED_COMPARISON_PARQUET_SHA256 = (
    "46c156b77fe237664641aed6a6b3bd8ac0e0599708d6bfd92d1c2fa81843c800"
)
EXPECTED_H4_MANIFEST_SHA256 = (
    "fe262467bc763770b7e58019a7baf91f545353b569346d51021af1b66d170428"
)
EXPECTED_H4_CONFIG = {
    "config_id": "H4_s1_k10",
    "variant": "H4",
    "min_support": 1,
    "k": 10.0,
}

EXPECTED_POPULATION: Mapping[str, int] = {
    "pairs": 1_518_787,
    "journeys": 15_702,
    "trains": 1_683,
}

EXPECTED_H4_BENCHMARK: Mapping[str, float] = {
    "pair_mae_min": 19.73518360,
    "journey_mae_min": 15.86856194,
    "train_mae_min": 19.67288900,
    "signed_bias_min": 4.26485705,
    "p90_ae_min": 48.63692593,
}
BENCHMARK_TOLERANCE_MIN = 1e-6

# Temporal split contract (IST).
DEFAULT_TEMPORAL_CUTOFF_IST = "2026-01-08T00:00:00+05:30"
EXPECTED_TEMPORAL_SPLIT: Mapping[str, Mapping[str, int]] = {
    "calibration": {"pairs": 677_745, "journeys": 7_222},
    "evaluation": {"pairs": 798_640, "journeys": 8_274},
    "excluded": {"pairs": 42_402, "journeys": 206},
}

# Historical duration bucket definition (matches models/historical/data_preparation/bucket_config.json).
DURATION_EDGES: tuple[float, ...] = (30.0, 60.0, 120.0, 240.0, 480.0)
DURATION_BUCKET_CODES: tuple[int, ...] = (0, 1, 2, 3, 4, 5)
DURATION_BUCKET_LABELS: tuple[str, ...] = (
    "[0, 30)",
    "[30, 60)",
    "[60, 120)",
    "[120, 240)",
    "[240, 480)",
    "[480, +inf)",
)
DURATION_BUCKET_DESCRIPTIONS: tuple[str, ...] = (
    "Under 30 min",
    "30 to <60 min",
    "60 to <120 min",
    "120 to <240 min",
    "240 to <480 min",
    ">=480 min",
)

# U0 fixed reference assumption.
U0_MEAN_MIN = 0.0
U0_STD_MIN = 30.0

# U1 empirical distribution defaults.
# Minimum support rule defined prior to evaluation:
# A duration bucket must have at least 100 calibration pairs AND at least 20 distinct
# calibration journeys to use its bucket-specific empirical residual distribution;
# otherwise it falls back to the pooled calibration residual distribution.
DEFAULT_MIN_BUCKET_SAMPLES = 100
DEFAULT_MIN_BUCKET_JOURNEYS = 20

# Quantiles, intervals, margins, and Monte Carlo settings.
REPORTED_QUANTILES: tuple[float, ...] = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
QUANTILE_METHOD = "linear"

# Central prediction intervals: (name, nominal_coverage, alpha, lower_q, upper_q)
INTERVAL_SPECS: tuple[tuple[str, float, float, float, float], ...] = (
    ("central_50", 0.50, 0.50, 0.25, 0.75),
    ("central_80", 0.80, 0.20, 0.10, 0.90),
    ("central_90", 0.90, 0.10, 0.05, 0.95),
)

DEADLINE_MARGINS_MIN: tuple[float, ...] = (0.0, 15.0, 30.0, 45.0, 60.0, 90.0)

DEFAULT_MC_SIMULATIONS = 10_000
DEFAULT_MC_SEED = 42

# Repository paths.
REPO_ROOT = Path(__file__).resolve().parents[2]
UNCERTAINTY_ROOT = Path(__file__).resolve().parent
DEFAULT_COMPARISON_PARQUET = (
    REPO_ROOT
    / "models"
    / "gradient_boosting"
    / "local"
    / "evaluation"
    / "g1_g4_v1"
    / "comparison.parquet"
)
DEFAULT_ALT_COMPARISON_PARQUET = (
    REPO_ROOT
    / "models"
    / "historical"
    / "evaluation"
    / "outputs_corrected"
    / "comparison.parquet"
)
DEFAULT_H4_MANIFEST_PATH = (
    REPO_ROOT / "models" / "historical" / "artifacts" / "v1" / "manifest.json"
)
DEFAULT_SELECTED_CONFIG_PATH = (
    REPO_ROOT / "models" / "historical" / "results" / "selected_config.json"
)
DEFAULT_BUCKET_CONFIG_PATH = (
    REPO_ROOT
    / "models"
    / "historical"
    / "data_preparation"
    / "bucket_config.json"
)
DEFAULT_V22_RELEASE_ROOT = REPO_ROOT / "V2.2" / "Release"
DEFAULT_OUTPUT_DIR = UNCERTAINTY_ROOT / "local" / "h6_v1"
DEFAULT_BUNDLE_ZIP_PATH = UNCERTAINTY_ROOT / "local" / "h6_uncertainty_results_v1.zip"


def verify_bucket_config_matches(path: Path | str = DEFAULT_BUCKET_CONFIG_PATH) -> dict[str, Any]:
    """Load the repository bucket_config.json and verify exact duration bucket parity."""
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    dur = cfg.get("buckets", {}).get("duration_bucket", {})
    edges = tuple(float(x) for x in dur.get("edges", []))
    labels = tuple(str(x) for x in dur.get("labels", []))
    if edges != DURATION_EDGES:
        raise ValueError(
            f"Duration bucket edges mismatch: expected {DURATION_EDGES}, got {edges}"
        )
    if labels != DURATION_BUCKET_LABELS:
        raise ValueError(
            f"Duration bucket labels mismatch: expected {DURATION_BUCKET_LABELS}, got {labels}"
        )
    if cfg.get("interval_policy") != "lower_inclusive_right_insertion_bisect_right":
        raise ValueError(
            f"Unexpected interval_policy in {cfg_path}: {cfg.get('interval_policy')!r}"
        )
    return cfg


@dataclass(frozen=True)
class UncertaintyExperimentConfig:
    """Runtime configuration for the H6 preliminary uncertainty experiment."""

    experiment_id: str = "h6_v1"
    model_name: str = "H4_s1_k10"
    comparison_parquet: Path = DEFAULT_COMPARISON_PARQUET
    prediction_column: str = "H4_s1_k10_predicted_delay_min"
    h4_manifest_path: Path = DEFAULT_H4_MANIFEST_PATH
    selected_config_path: Path = DEFAULT_SELECTED_CONFIG_PATH
    bucket_config_path: Path = DEFAULT_BUCKET_CONFIG_PATH
    v22_release_root: Path = DEFAULT_V22_RELEASE_ROOT
    output_dir: Path = DEFAULT_OUTPUT_DIR
    bundle_zip_path: Path = DEFAULT_BUNDLE_ZIP_PATH

    temporal_cutoff_ist: str = DEFAULT_TEMPORAL_CUTOFF_IST
    min_bucket_samples: int = DEFAULT_MIN_BUCKET_SAMPLES
    min_bucket_journeys: int = DEFAULT_MIN_BUCKET_JOURNEYS
    mc_simulations: int = DEFAULT_MC_SIMULATIONS
    mc_seed: int = DEFAULT_MC_SEED
    generate_plots: bool = True

    verify_production_hashes: bool = True
    verify_production_population: bool = True
    expected_comparison_sha256: str | None = EXPECTED_COMPARISON_PARQUET_SHA256
    expected_h4_manifest_sha256: str | None = EXPECTED_H4_MANIFEST_SHA256
    expected_population: Mapping[str, int] | None = field(
        default_factory=lambda: dict(EXPECTED_POPULATION)
    )
    expected_temporal_split: Mapping[str, Mapping[str, int]] | None = field(
        default_factory=lambda: {k: dict(v) for k, v in EXPECTED_TEMPORAL_SPLIT.items()}
    )
