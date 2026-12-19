from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

DATA_MODES = ("fixture", "live_baseline", "live_ml")
DEFAULT_ALLOWED_TRAIN_RANGES_STR = "11000-15999,19000-22999,54000-55999,64000-64999"


def parse_train_ranges(raw: str) -> tuple[tuple[int, int], ...]:
    """Parse comma-separated 5-digit inclusive train-number ranges like '11000-15999,19000-22999'."""
    text = (raw or "").strip()
    if not text:
        return ()
    ranges: list[tuple[int, int]] = []
    for part in text.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            lo_s, sep, hi_s = token.partition("-")
            if not sep or "-" in hi_s:
                raise ValueError(f"Invalid train range {token!r}; expected 'start-end'.")
            lo_s, hi_s = lo_s.strip(), hi_s.strip()
        else:
            lo_s = hi_s = token
        if not (lo_s.isdigit() and hi_s.isdigit() and len(lo_s) == 5 and len(hi_s) == 5):
            raise ValueError(f"Invalid train range {token!r}; endpoints must be 5-digit numbers.")
        lo, hi = int(lo_s), int(hi_s)
        if lo > hi:
            raise ValueError(f"Invalid train range {token!r}; start must be <= end.")
        ranges.append((lo, hi))
    return tuple(ranges)


DEFAULT_ALLOWED_TRAIN_RANGES = parse_train_ranges(DEFAULT_ALLOWED_TRAIN_RANGES_STR)


def is_train_in_allowed_ranges(train_number: str, ranges: tuple[tuple[int, int], ...]) -> bool:
    if not (isinstance(train_number, str) and len(train_number) == 5 and train_number.isdigit()):
        return False
    n = int(train_number)
    return any(lo <= n <= hi for lo, hi in ranges)


def format_train_ranges(ranges: tuple[tuple[int, int], ...]) -> str:
    return ", ".join(f"{lo:05d}-{hi:05d}" for lo, hi in ranges)


def _load_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, sep, value = line.partition("=")
        if sep:
            values[name.strip()] = value.strip().strip('"').strip("'")
    return values


@dataclass(frozen=True)
class Settings:
    data_mode: str = "fixture"
    railradar_api_key: str = field(default="", repr=False)
    openweather_api_key: str = field(default="", repr=False)
    monthly_quota: int = 500
    # Self-imposed monthly cap for weather requests (separate from the railway quota). Cached 30 min per station.
    weather_monthly_cap: int = 5000
    weather_ttl_s: int = 1800
    quota_reserve: int = 150
    quota_mode: str = "development"
    # The provider's billing period starts on this day of the month (account owner's final statement: 17th).
    # Usage already consumed in the period starting `quota_seed_period` before our counter existed.
    quota_reset_day: int = 17
    quota_seed_used: int = 0  # deployment default (6) comes from the environment; see .env.example
    quota_seed_period: str = ""
    cors_origins: tuple[str, ...] = ("http://localhost:5173", "http://127.0.0.1:5173")
    model_path: str = ""
    h6_enabled: bool = False
    h6_path: str = ""
    provisional_sigma_min: float = 30.0
    demo_probabilities: bool = True
    cache_dir: str = ".cache"
    status_ttl_s: int = 300
    schedule_ttl_s: int = 86400
    negative_lookup_ttl_s: int = 3600  # negative cache (1 h) for not-found / cancelled / no-route lookups
    allowed_train_ranges: tuple[tuple[int, int], ...] = DEFAULT_ALLOWED_TRAIN_RANGES
    connection_window_min: int = 180  # live-monitor a connecting train only this long before departure
    alert_margin_step_min: float = 15.0  # heuristic-only dedup: re-alert on this margin change
    # Storage: "memory" (local development) or "dynamodb" (AWS). The table must already exist.
    storage: str = "memory"
    dynamodb_table: str = ""
    aws_region: str = "ap-south-1"
    # Scheduled-halt-duration departure approximation is unvalidated; keep off until the model team signs off.
    dwell_approximation_validated: bool = False
    # Observation freshness: provider's own last-update timestamp, not our fetch time.
    observation_max_age_min: int = 30
    future_tolerance_min: int = 5
    # Tracking: after the primary train arrives but the connection is still uncertain, keep monitoring for
    # at most this long (measured from the later of the arrival and the connecting departure time).
    monitor_window_min: int = 60
    # HARD caps on the calls this app may spend itself (0 = no app-level cap). Counted across all Lambdas.
    app_rail_call_cap: int = 0
    app_weather_call_cap: int = 0
    # A retry of "start tracking" whose first attempt is still running waits up to this long for it to finish.
    idempotency_wait_s: float = 15.0
    # One request must finish well inside the API Lambda timeout (29 s). Optional steps get small caps so that
    # a slow weather or connecting-train lookup can never cost the passenger an otherwise valid railway prediction.
    request_budget_s: float = 24.0
    primary_budget_s: float = 18.0
    lookup_budget_s: float = 15.0
    weather_budget_s: float = 4.0
    connection_budget_s: float = 8.0

    def __post_init__(self):
        # Simulated probabilities exist only in fixture mode, whatever the flag says.
        if self.demo_probabilities and self.data_mode != "fixture":
            object.__setattr__(self, "demo_probabilities", False)

    @classmethod
    def from_env(cls, env_file: Path | None = None) -> "Settings":
        file_values = _load_env_file(env_file or Path(__file__).resolve().parents[1] / ".env")

        def get(name: str, default: str = "") -> str:
            return os.environ.get(name, file_values.get(name, default)).strip()

        mode = get("FOG_DATA_MODE", "fixture") or "fixture"
        if mode not in DATA_MODES:
            raise ValueError(f"FOG_DATA_MODE must be one of {DATA_MODES}")
        demo_flag = get("FOG_DEMO_PROBABILITIES")
        demo = (mode == "fixture") if demo_flag == "" else demo_flag.lower() in ("1", "true", "yes")
        origins = tuple(
            o.strip()
            for o in get("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
            if o.strip()
        )
        storage = get("FOG_STORAGE", "memory") or "memory"
        if storage not in ("memory", "dynamodb"):
            raise ValueError("FOG_STORAGE must be 'memory' or 'dynamodb'")
        if storage == "dynamodb" and not get("FOG_DYNAMODB_TABLE"):
            raise ValueError("FOG_DYNAMODB_TABLE is required when FOG_STORAGE=dynamodb")
        return cls(
            storage=storage,
            dynamodb_table=get("FOG_DYNAMODB_TABLE"),
            aws_region=get("AWS_REGION", get("AWS_DEFAULT_REGION", "ap-south-1")) or "ap-south-1",
            data_mode=mode,
            railradar_api_key=get("RAILRADAR_API_KEY"),
            openweather_api_key=get("OPENWEATHER_API_KEY"),
            monthly_quota=int(get("RAIL_MONTHLY_QUOTA", "500")),
            weather_monthly_cap=int(get("WEATHER_MONTHLY_CAP", "5000")),
            weather_ttl_s=int(get("WEATHER_TTL_S", "1800")),
            quota_reserve=int(get("RAIL_QUOTA_RESERVE", "150")),
            quota_mode=get("FOG_QUOTA_MODE", "development"),
            quota_reset_day=int(get("RAIL_QUOTA_RESET_DAY", "17")),
            quota_seed_used=int(get("RAIL_QUOTA_SEED_USED", "6")),
            quota_seed_period=get("RAIL_QUOTA_SEED_PERIOD", "2026-12-17"),
            cors_origins=origins,
            model_path=get("FOG_MODEL_PATH"),
            h6_enabled=get("FOG_H6_ENABLED").lower() in ("1", "true", "yes"),
            h6_path=get("FOG_H6_PATH"),
            provisional_sigma_min=float(get("FOG_PROVISIONAL_SIGMA_MIN", "30")),
            demo_probabilities=demo,
            cache_dir=get("FOG_CACHE_DIR", ".cache"),
            schedule_ttl_s=int(get("FOG_SCHEDULE_TTL_S", "86400")),
            negative_lookup_ttl_s=int(get("FOG_NEGATIVE_LOOKUP_TTL_S", "3600")),
            allowed_train_ranges=parse_train_ranges(
                get("FOG_ALLOWED_TRAIN_RANGES", DEFAULT_ALLOWED_TRAIN_RANGES_STR)
            ),
            connection_window_min=int(get("FOG_CONNECTION_WINDOW_MIN", "180")),
            alert_margin_step_min=float(get("FOG_ALERT_MARGIN_STEP_MIN", "15")),
            dwell_approximation_validated=get("FOG_DWELL_APPROX_VALIDATED").lower() in ("1", "true", "yes"),
            observation_max_age_min=int(get("FOG_OBSERVATION_MAX_AGE_MIN", "30")),
            future_tolerance_min=int(get("FOG_FUTURE_TOLERANCE_MIN", "5")),
            monitor_window_min=int(get("FOG_MONITOR_WINDOW_MIN", "60")),
            request_budget_s=float(get("FOG_REQUEST_BUDGET_S", "24")),
            primary_budget_s=float(get("FOG_PRIMARY_BUDGET_S", "18")),
            lookup_budget_s=float(get("FOG_LOOKUP_BUDGET_S", "15")),
            weather_budget_s=float(get("FOG_WEATHER_BUDGET_S", "4")),
            connection_budget_s=float(get("FOG_CONNECTION_BUDGET_S", "8")),
            app_rail_call_cap=int(get("FOG_APP_RAIL_CALL_CAP", "0")),
            app_weather_call_cap=int(get("FOG_APP_WEATHER_CALL_CAP", "0")),
        )
