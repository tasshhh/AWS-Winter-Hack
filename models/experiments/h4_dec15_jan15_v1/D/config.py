"""Frozen constants, paths, and policy rules for Stage D (H6 calibration & release audit)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

EXPERIMENT_ID = "h4_dec15_jan15_v1"
CONTRACT_VERSION = "H6-audit-v1"
RELEASE_NAME = "V2.2"

# Permitted V2.2 splits ONLY. Never enumerate, read, hash, count, fit, or score forbidden splits.
PERMITTED_SPLITS: tuple[str, ...] = ("train", "validation")
FORBIDDEN_PATH_TOKENS: tuple[str, ...] = ("test", "boundary_quarantine")

# Timezone and chronological cutoffs (Asia/Kolkata, midnight boundaries, end exclusive).
IST_TZ = "Asia/Kolkata"
F1_START_IST = "2026-01-01T00:00:00+05:30"
F1_END_IST = "2026-01-08T00:00:00+05:30"
F2_TRAIN_START_IST = "2025-12-07T00:00:00+05:30"
F2_TRAIN_END_IST = "2026-01-08T00:00:00+05:30"
F2_SCORE_START_IST = "2026-01-08T00:00:00+05:30"
F2_SCORE_END_IST = "2026-01-16T00:00:00+05:30"
FINAL_TRAIN_START_IST = "2025-12-15T00:00:00+05:30"
FINAL_TRAIN_END_IST = "2026-01-16T00:00:00+05:30"

# Frozen H4 settings (never search or tune).
FROZEN_H4_CONFIG_ID = "H4_s1_k10"
FROZEN_H4_VARIANT = "H4"
FROZEN_H4_MIN_SUPPORT = 1
FROZEN_H4_K = 10.0

# Original production artifact hashes (must remain immutable before and after).
ORIGINAL_H4_MANIFEST_SHA256 = (
    "fe262467bc763770b7e58019a7baf91f545353b569346d51021af1b66d170428"
)
ORIGINAL_H4_FILE_SHA256: Mapping[str, str] = {
    "models/historical/artifacts/v1/manifest.json": ORIGINAL_H4_MANIFEST_SHA256,
    "models/historical/artifacts/v1/L1.parquet": (
        "db38a2e032f664c3167b1f7efb6ed4f366fd71d7d132187912f024818018e499"
    ),
    "models/historical/artifacts/v1/L2.parquet": (
        "d3c4aeb2c8cf174ee0e34afbfbf5a9cf4a7540d96454dbaa5e78c5adc0782774"
    ),
    "models/historical/artifacts/v1/L3.parquet": (
        "cc4a5589d040b092916604dc851044ba4ddac21d160f2dfd459f91cd9ec9e748"
    ),
    "models/historical/artifacts/v1/L4.parquet": (
        "0ff73dfb1d87a87f5ccca2677073944e74c25d0827ad0ee80f6b9ed1c2cc090c"
    ),
    "models/historical/artifacts/v1/L5.parquet": (
        "36018ca38b448b300f17a35ee0a0a7794c93c13a85b168078b0a202f7ea31e2b"
    ),
}
ORIGINAL_H6_FILE_SHA256: Mapping[str, str] = {
    "models/uncertainty/local/h6_v1/manifest.json": (
        "07117b3d6b10b4edd7f3791cbffe4ab1398e62ec526f67f8330acd6708e37058"
    ),
    "models/uncertainty/local/h6_v1/calibrated_u1/u1_distribution_metadata.json": (
        "72cff2a37edaf56de32df6d6fe63388b807826cfff3da72bb54753508025ef3e"
    ),
    "models/uncertainty/local/h6_v1/calibrated_u1/u1_empirical_distributions.npz": (
        "4609b5bb77b9b019aa86f8afb57877c94a9a4807814e3b9779ed3dc73d3f8bbb"
    ),
}
ORIGINAL_COMPARISON_PARQUET_REL = (
    "models/gradient_boosting/local/evaluation/g1_g4_v1/comparison.parquet"
)
ORIGINAL_COMPARISON_PARQUET_SHA256 = (
    "46c156b77fe237664641aed6a6b3bd8ac0e0599708d6bfd92d1c2fa81843c800"
)
CONTINUITY_EXPECTED_CENTRAL_80_COVERAGE = 0.7912
CONTINUITY_COVERAGE_TOL = 0.005

# Duration bucketing (matches models/historical/data_preparation/bucket_config.json).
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

# Current delay buckets (matches bucket_config.json for subgroup breakdown).
DELAY_EDGES: tuple[float, ...] = (0.0, 15.0, 30.0, 60.0, 120.0, 240.0)
DELAY_BUCKET_CODES: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6)
DELAY_BUCKET_LABELS: tuple[str, ...] = (
    "(-inf, 0)",
    "[0, 15)",
    "[15, 30)",
    "[30, 60)",
    "[60, 120)",
    "[120, 240)",
    "[240, +inf)",
)

# U0 and U1 specifications.
U0_MEAN_MIN = 0.0
U0_STD_MIN = 30.0
MIN_BUCKET_SAMPLES = 100
MIN_BUCKET_JOURNEYS = 20
QUANTILE_METHOD = "linear"
REPORTED_QUANTILES: tuple[float, ...] = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)

# Central prediction intervals: (name, nominal, alpha, q_lo, q_hi)
INTERVAL_SPECS: tuple[tuple[str, float, float, float, float], ...] = (
    ("central_50", 0.50, 0.50, 0.25, 0.75),
    ("central_80", 0.80, 0.20, 0.10, 0.90),
    ("central_90", 0.90, 0.10, 0.05, 0.95),
)

# Full margin grid required by Stage D specification (includes negative and positive margins).
DEADLINE_MARGINS_MIN: tuple[float, ...] = (
    -90.0,
    -60.0,
    -30.0,
    -15.0,
    -5.0,
    0.0,
    15.0,
    30.0,
    45.0,
    60.0,
    90.0,
)

# Audit and verification defaults.
RANDOM_SPOTCHECK_SEED = 20260116
RANDOM_SPOTCHECK_SAMPLE_SIZE = 250
RESIDUAL_TOL_MIN = 1e-9
RESIDUAL_RTOL = 0.0
PREDICTION_SPOTCHECK_TOL_MIN = 1e-6

# Expected verified V2.2 cohort populations (real mode gate).
EXPECTED_COHORT_POPULATIONS: Mapping[str, Mapping[str, int]] = {
    "f1_train": {"rows": 3_108_366, "journeys": 32_033},
    "f1_score": {"rows": 677_745, "journeys": 7_222},
    "f2_train": {"rows": 3_176_728, "journeys": 33_147},
    "f2_score": {"rows": 798_640, "journeys": 8_274},
    "final_train": {"rows": 3_204_220, "journeys": 33_272},
}
EXPECTED_COMBINED_OOF: Mapping[str, int] = {
    "rows": 1_476_385,
    "journeys": 15_496,
}

# Exact required upstream readiness markers (all four required for real execution).
REQUIRED_UPSTREAM_MARKERS: Mapping[str, str] = {
    "A_COHORTS": "A/local/COHORTS.ready.json",
    "B_REPLAY": "B/local/REPLAY.ready.json",
    "B_FINAL": "B/local/FINAL.ready.json",
    "C_RESIDUALS": "C/local/RESIDUALS.ready.json",
}

# Long-segment underprediction flag thresholds.
LONG_SEGMENT_BUCKET_CODES: tuple[int, ...] = (4, 5)
LONG_SEGMENT_POSITIVE_BIAS_FLAG_MIN = 5.0
LONG_SEGMENT_UPPER_MISS_EXCESS_FLAG = 0.03
LONG_SEGMENT_EXCEEDANCE_GAP_FLAG = -0.03

# Repository layout.
ROLE_D_DIR = Path(__file__).resolve().parent
EXPERIMENT_ROOT = ROLE_D_DIR.parent
REPO_ROOT = ROLE_D_DIR.parents[3]
ORIGINAL_H4_DIR = REPO_ROOT / "models" / "historical" / "artifacts" / "v1"
BUCKET_CONFIG_PATH = (
    REPO_ROOT / "models" / "historical" / "data_preparation" / "bucket_config.json"
)
V22_RELEASE_ROOT = REPO_ROOT / "V2.2" / "Release"


@dataclass(frozen=True)
class RoleDPaths:
    """Isolated paths for Stage D execution (all writes stay strictly under role_d_dir)."""

    repo_root: Path = REPO_ROOT
    experiment_root: Path = EXPERIMENT_ROOT
    role_d_dir: Path = ROLE_D_DIR

    @property
    def local_dir(self) -> Path:
        return self.role_d_dir / "local"

    @property
    def replay_dir(self) -> Path:
        return self.local_dir / "replay"

    @property
    def final_dir(self) -> Path:
        return self.local_dir / "final"

    @property
    def audit_ready_path(self) -> Path:
        return self.local_dir / "AUDIT.ready.json"

    @property
    def review_zip_path(self) -> Path:
        return self.local_dir / "agent_d_review_bundle.zip"
