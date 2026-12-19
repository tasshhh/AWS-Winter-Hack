"""Canonical V2.2 feature construction for the Fog Mode H4 historical delay predictor.

Constructs the 8 approved predictors defined in `V2.2/Release/column_policy.json`:
  - train_no
  - train_type_normalized
  - current_station_code
  - destination_station_code
  - current_delay_min             (arrival delay at the latest observed halt; never departure delay)
  - scheduled_segment_duration_min ((destination_scheduled_arrival - current_scheduled_arrival) in minutes)
  - current_zone
  - destination_zone

Rules enforced here:
  - Uses canonical V2.2 train type normalization and railway zone mappings (`app/data/model_metadata.json`).
  - Keeps LJN (NER) and LKO (NR) strictly distinct; never aliases them.
  - Never uses future observations, actual destination arrivals, provider forecasts, or departure delays.
  - Never silently invents missing feature values; returns an explicit diagnostic reason instead.
"""
from __future__ import annotations

import datetime as dt
import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from .timeutil import minutes_between

_DATA_DIR = Path(__file__).resolve().parent / "data"
MODEL_METADATA_PATH = _DATA_DIR / "model_metadata.json"

APPROVED_FEATURE_COLUMNS: tuple[str, ...] = (
    "train_no",
    "train_type_normalized",
    "current_station_code",
    "destination_station_code",
    "current_delay_min",
    "scheduled_segment_duration_min",
    "current_zone",
    "destination_zone",
)

TRAIN_TYPE_NORMALIZATION_MAP: dict[str, str] = {
    "MAIL/EXPRESS": "MEX",
    "SUPERFAST": "SUF",
    "EMU - DELHI": "EMU",
}

CANONICAL_TRAIN_TYPES: frozenset[str] = frozenset(
    {"DRNT", "EMU", "GBR", "JSH", "MEX", "PAS", "RAJ", "SHT", "SUB", "SUF", "TOD"}
)

ZONE_NORMALIZATION_MAP: dict[str, str] = {
    "NE": "NER",
}


def normalize_train_type(raw: str | None) -> str | None:
    """Normalize a raw V2.2 train_type string to its canonical code without inventing unknowns."""
    if raw is None:
        return None
    text = str(raw).strip().upper()
    if not text:
        return None
    mapped = TRAIN_TYPE_NORMALIZATION_MAP.get(text, text)
    return mapped if mapped in CANONICAL_TRAIN_TYPES else None


def normalize_zone(raw: str | None) -> str | None:
    """Normalize a railway zone code (e.g. NE -> NER); returns None for blank/UNKNOWN."""
    if raw is None:
        return None
    text = str(raw).strip().upper()
    if not text or text == "UNKNOWN":
        return None
    return ZONE_NORMALIZATION_MAP.get(text, text)


@dataclass(frozen=True)
class ModelMetadata:
    train_types: dict[str, str]
    station_zones: dict[str, str]

    @classmethod
    def from_file(cls, path: Path | None = None) -> "ModelMetadata":
        src = path or MODEL_METADATA_PATH
        raw = json.loads(src.read_text(encoding="utf-8"))
        train_types = {
            str(k).strip(): str(v).strip().upper()
            for k, v in (raw.get("train_types") or {}).items()
            if str(k).strip() and str(v).strip()
        }
        station_zones = {}
        for k, v in (raw.get("station_zones") or {}).items():
            code = str(k).strip().upper()
            zone = normalize_zone(v)
            if code and zone:
                station_zones[code] = zone
        return cls(train_types=train_types, station_zones=station_zones)

    def train_type_for(self, train_no: str, raw_train_type: str | None = None) -> str | None:
        key = str(train_no).strip()
        if not key:
            return None
        found = self.train_types.get(key)
        if found is not None:
            return found
        return normalize_train_type(raw_train_type)

    def zone_for(self, station_code: str) -> str | None:
        code = str(station_code).strip().upper()
        if not code:
            return None
        return self.station_zones.get(code)


@lru_cache(maxsize=4)
def load_model_metadata(path: str | None = None) -> ModelMetadata:
    return ModelMetadata.from_file(Path(path) if path else None)


def scheduled_segment_duration_min(
    current_scheduled_arrival: dt.datetime | None,
    destination_scheduled_arrival: dt.datetime | None,
) -> float | None:
    """Compute scheduled_segment_duration_min identically to V2.2 materialize.py.

    Uses `(destination_scheduled_arrival_ist - current_scheduled_arrival_ist).total_seconds() / 60.0`,
    which naturally handles overnight and multi-day journeys. Returns None if either timestamp is
    missing, non-finite, or negative (never clamps or invents durations).
    """
    if current_scheduled_arrival is None or destination_scheduled_arrival is None:
        return None
    if (
        current_scheduled_arrival.tzinfo is None
        or current_scheduled_arrival.utcoffset() is None
        or destination_scheduled_arrival.tzinfo is None
        or destination_scheduled_arrival.utcoffset() is None
    ):
        return None
    duration = float(minutes_between(destination_scheduled_arrival, current_scheduled_arrival))
    if not math.isfinite(duration) or duration < 0.0:
        return None
    return duration


def build_h4_features(
    *,
    train_no: str,
    current_station_code: str,
    destination_station_code: str,
    current_arrival_delay_min: float | None,
    current_scheduled_arrival: dt.datetime | None,
    destination_scheduled_arrival: dt.datetime | None,
    metadata: ModelMetadata,
    raw_train_type: str | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Build the 8 approved H4 predictors or return (None, reason) when any input is unavailable.

    Never fabricates missing metadata or substitutes departure delay for arrival delay.
    """
    tn = str(train_no).strip()
    if not tn:
        return None, "Missing train_no."

    curr_code = str(current_station_code).strip().upper()
    dest_code = str(destination_station_code).strip().upper()
    if not curr_code or not dest_code:
        return None, "Missing current or destination station code."

    if current_arrival_delay_min is None or isinstance(current_arrival_delay_min, bool):
        return None, "Missing arrival delay at the latest observed halt (H4 requires arrival delay)."
    try:
        delay = float(current_arrival_delay_min)
    except (TypeError, ValueError):
        return None, f"Invalid current_arrival_delay_min: {current_arrival_delay_min!r}."
    if not math.isfinite(delay):
        return None, f"Non-finite current_arrival_delay_min: {current_arrival_delay_min!r}."

    duration = scheduled_segment_duration_min(current_scheduled_arrival, destination_scheduled_arrival)
    if duration is None:
        return (
            None,
            f"Missing or invalid scheduled arrival timestamps for segment {curr_code}->{dest_code}.",
        )

    train_type = metadata.train_type_for(tn, raw_train_type=raw_train_type)
    if train_type is None:
        return None, f"Missing canonical train_type_normalized for train {tn}."

    curr_zone = metadata.zone_for(curr_code)
    if curr_zone is None:
        return None, f"Missing canonical railway zone for current station {curr_code}."

    dest_zone = metadata.zone_for(dest_code)
    if dest_zone is None:
        return None, f"Missing canonical railway zone for destination station {dest_code}."

    return (
        {
            "train_no": tn,
            "train_type_normalized": train_type,
            "current_station_code": curr_code,
            "destination_station_code": dest_code,
            "current_delay_min": delay,
            "scheduled_segment_duration_min": duration,
            "current_zone": curr_zone,
            "destination_zone": dest_zone,
        },
        None,
    )
