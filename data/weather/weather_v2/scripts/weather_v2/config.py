"""Configuration and strict read-only data guards for Weather V2 pipeline.

All external railway context and Weather V1 inputs are accessed strictly read-only.
Access to test/, boundary_quarantine/, and targets/ is explicitly forbidden.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

# Repository root (contains scripts/weather_v2/config.py)
REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve_dir(env_var: str, local_rel: Path) -> Path:
    """Resolve an input directory via explicit environment variable override or repository-relative path."""
    override = os.environ.get(env_var)
    if override:
        return Path(override)
    return REPO_ROOT / local_rel


RAILWAY_CONTEXT_ROOT = _resolve_dir(
    "FOG_MODE_V22_CONTEXT_ROOT",
    Path("V2.2/Release/context"),
)

WEATHER_V1_ROOT = _resolve_dir(
    "FOG_MODE_WEATHER_V1_ROOT",
    Path("data/weather/weather_coverage_v1_20261218"),
)

V22_RELEASE_ROOT = REPO_ROOT / "V2.2" / "Release"
V22_WEATHER_CROSSWALK_CSV = V22_RELEASE_ROOT / "review" / "weather_crosswalk.csv"
V22_COLUMN_POLICY_JSON = V22_RELEASE_ROOT / "column_policy.json"

# Strictly pre-winter November 2025 NTES public timetable archive (no Dec 2026 routes.json.gz)
NOV2025_NTES_PTT_TAR = (
    REPO_ROOT / "Fog_Mode_Expanded" / "Expanded" / "inputs" / "indianrailways-gtfs.tar.gz"
)

# Output versioned release inside this repository
RELEASE_NAME = "weather_v2_forecasts_20261219"
RELEASE_ROOT = REPO_ROOT / "data" / "weather" / RELEASE_NAME
CACHE_DIR = RELEASE_ROOT / "cache" / "previous_runs"
OUTPUT_DIR = RELEASE_ROOT / "output"
AUDIT_DIR = OUTPUT_DIR / "audit"

# Strictly permitted splits (test and boundary_quarantine are sealed and forbidden)
PERMITTED_SPLITS: tuple[str, ...] = ("train", "validation")
FORBIDDEN_PATH_TOKENS: tuple[str, ...] = ("test", "boundary_quarantine", "targets")

# Expected verified sample counts (from V2.2 Release README)
EXPECTED_SPLIT_COUNTS: dict[str, int] = {
    "train": 3_108_366,
    "validation": 1_518_787,
}
EXPECTED_JOURNEY_COUNTS: dict[str, int] = {
    "train": 32_033,
    "validation": 15_702,
}

# Context columns required by Weather V2 (all prediction-time or schedule-assumption fields)
REQUIRED_CONTEXT_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "journey_id",
    "train_no",
    "journey_date",
    "current_station_code",
    "destination_station_code",
    "prediction_timestamp_ist",
    "current_scheduled_arrival_ist",
    "destination_scheduled_arrival_ist",
    "current_delay_min",
    "scheduled_remaining_min",
    "scheduled_segment_duration_min",
)

# Open-Meteo Previous Runs API settings (selected in Phase 1 pilot)
PREVIOUS_RUNS_ENDPOINT = "https://previous-runs-api.open-meteo.com/v1/forecast"
LIVE_FORECAST_ENDPOINT = "https://api.open-meteo.com/v1/forecast"
FORECAST_MODEL = "icon_global"
GRID_RESOLUTION_DEG = 0.125
CELL_ID_PREFIX = "icon-g125"

# Required UTC date window covering train + validation (incl. -3h trend lag & ETA padding)
# Earliest train t_pred: 2025-11-30 18:55 UTC (need -3h => 15:00 UTC)
# Latest validation baseline_eta: 2026-01-15 19:07 UTC (pad through 2026-01-16 23:00 UTC)
ACQUISITION_START_DATE = "2025-11-30"
ACQUISITION_END_DATE = "2026-01-16"
ACQUISITION_DAYS = 48

BASE_WEATHER_VARS: tuple[str, ...] = (
    "temperature_2m",
    "dew_point_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "precipitation",
    "cloud_cover",
    "weather_code",
)
FORECAST_OFFSETS: tuple[int, ...] = (1, 2)  # _previous_day1 (24h), _previous_day2 (48h)

EXPECTED_UNITS: dict[str, str] = {
    "temperature_2m": "\N{DEGREE SIGN}C",
    "dew_point_2m": "\N{DEGREE SIGN}C",
    "relative_humidity_2m": "%",
    "wind_speed_10m": "km/h",
    "precipitation": "mm",
    "cloud_cover": "%",
    "weather_code": "wmo code",
}

# Forecast point-in-time safety margin and horizon limits
SAFETY_MARGIN_HOURS = 6
MAX_OFFSET_DAYS = 2  # supports h <= 42h (day1: h <= 18h, day2: 18h < h <= 42h)

# Provisional potential-fog experimental thresholds
POTENTIAL_FOG_MAX_DPD_C = 2.0
POTENTIAL_FOG_MIN_RH_PCT = 90.0
POTENTIAL_FOG_MAX_WIND_KMH = 10.0
WMO_FOG_CODES: tuple[int, ...] = (45, 48)

# METAR selection parameters
METAR_MAX_DISTANCE_KM = 30.0
METAR_MAX_AGE_MINUTES = 90
METAR_LATENCY_DELTAS_MIN: tuple[int, ...] = (0, 30, 60)

# Route timetable consistency guard (max allowed deviation vs scheduled_segment_duration_min)
PTT_MAX_DURATION_DIFF_MIN = 60.0

# Priority corridor stations (12004 / 12003)
CORRIDOR_12004_STATIONS: tuple[str, ...] = (
    "NDLS", "GZB", "ALJN", "TDL", "ETW", "PHD", "CNB", "ON",
)

# V2.2 unresolved stations that must never be arbitrarily assigned
EXPLICITLY_UNRESOLVED_STATIONS: frozenset[str] = frozenset({"CKLA", "SHGN"})

# Batch & rate-limit settings (conservative relative to Open-Meteo free tier:
# 600 weighted calls/min, 5,000/hour, 10,000/day)
MAX_COORDS_PER_REQUEST = 8
REQUEST_MIN_INTERVAL_SEC = 4.6
HTTP_TIMEOUT_SEC = 60
MAX_RETRIES = 6


def assert_permitted_split(split: str) -> str:
    if split not in PERMITTED_SPLITS:
        raise PermissionError(
            f"Forbidden or unknown split {split!r}. Only {PERMITTED_SPLITS} are permitted."
        )
    return split


def assert_not_forbidden_path(path: Path | str) -> Path:
    """Block forbidden railway path segments across both Windows and POSIX separators."""
    raw = str(path)
    p = Path(path)
    # Split on both '/' and '\' so Windows paths are still parsed correctly on Linux/macOS
    split_tokens = [tok.lower() for tok in re.split(r"[\\/]+", raw) if tok]
    native_tokens = [tok.lower() for tok in p.parts if tok]
    all_tokens = set(split_tokens) | set(native_tokens)
    for token in FORBIDDEN_PATH_TOKENS:
        if token in all_tokens:
            raise PermissionError(
                f"Access to forbidden railway path component {token!r} blocked: {raw}"
            )
    return p


def get_permitted_context_dir(split: str) -> Path:
    assert_permitted_split(split)
    path = RAILWAY_CONTEXT_ROOT / split
    assert_not_forbidden_path(path)
    if not path.is_dir():
        raise FileNotFoundError(
            f"Permitted railway context directory not found for split={split!r}: {path}. "
            f"Materialize V2.2/Release/context/{split} inside the repository or set the "
            f"FOG_MODE_V22_CONTEXT_ROOT environment variable to a directory containing train/ and validation/."
        )
    return path


def get_permitted_context_files(split: str) -> list[Path]:
    folder = get_permitted_context_dir(split)
    files = sorted(folder.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(
            f"No parquet files found in {folder}. "
            f"Verify V2.2/Release/context/{split} is populated or set FOG_MODE_V22_CONTEXT_ROOT."
        )
    for f in files:
        assert_not_forbidden_path(f)
    return files


def require_weather_v1_file(rel_path: str | Path) -> Path:
    """Resolve a required read-only Weather V1 file with an actionable error if missing."""
    path = WEATHER_V1_ROOT / rel_path
    assert_not_forbidden_path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Required Weather V1 input not found: {path}. "
            f"Ensure data/weather/weather_coverage_v1_20261218 is present in the repository "
            f"or set FOG_MODE_WEATHER_V1_ROOT."
        )
    return path


def format_cell_id(lat: float, lon: float) -> str:
    return f"{CELL_ID_PREFIX}:{lat:.3f}:{lon:.3f}"


def snap_to_grid(val: float, step: float = GRID_RESOLUTION_DEG) -> float:
    return round(round(val / step) * step, 6)


def estimate_weighted_units(n_locations: int, n_days: int, n_variables: int) -> float:
    """Conservative Open-Meteo weighted API call estimate."""
    return float(n_locations) * (float(n_days) / 14.0) * max(1.0, float(n_variables) / 10.0)
