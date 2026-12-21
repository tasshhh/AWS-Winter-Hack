"""Supported trains and stations (data-driven).

Live-mode static inventory lives in two JSON files under `app/data/`; adding a train needs no code change:
  * `trains.json`   - halts and schedule times per train (recorded from a provider response).
  * `ml_pairs.json` - verified (current station, destination) pairs from the V2.2 coverage review.
See `backend/docs/ADDING_TRAINS.md` for the procedure.

The fixture-mode demo trains are copied from the frontend mock (frontend/src/mock/trains.js). They are
NOT a verified timetable and have no model pair coverage.

Stop coverage:
  "ml"                      - intermediate stop on a train with verified pairs in `ml_pairs.json`
  "baseline_only"           - intermediate stop without verified `ml_pairs.json` coverage (does not guarantee
                              carry-forward: in `live_ml` mode `service._h4_pair_eligible` may still attempt H4
                              under scoped NR/NCR generalization; inspect the response prediction `basis`)
  "terminal_carry_forward"  - terminal station: the previous prediction (or observed delay) is carried forward
  "none"                    - outside our scope: no prediction (set per stop via an optional "coverage" key)

For incoming trains, `service._h4_pair_eligible` checks verified pairs (`Train.pair_supported`) first and can
also attempt H4 on intermediate `ml` or `baseline_only` stops past the origin when the train has a canonical
type in `model_metadata.json` and both stations are in `NR` or `NCR`. Connecting-train model support remains
restricted to verified `ml_pairs` in `connection_estimator.py`.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

COVERAGE = ("ml", "baseline_only", "terminal_carry_forward", "none")

_DATA_DIR = Path(__file__).resolve().parent / "data"
TRAINS_PATH = _DATA_DIR / "trains.json"
ML_PAIRS_PATH = _DATA_DIR / "ml_pairs.json"

_NAMES = {
    "NDLS": "New Delhi", "GZB": "Ghaziabad", "ALJN": "Aligarh", "CNB": "Kanpur Central",
    "LKO": "Lucknow", "UMB": "Ambala Cantt", "CDG": "Chandigarh", "PNP": "Panipat",
    "KUN": "Karnal", "MTJ": "Mathura", "AGC": "Agra Cantt", "GWL": "Gwalior",
    "VGLJ": "Jhansi", "BSB": "Varanasi", "PRYJ": "Prayagraj", "DLI": "Old Delhi",
    "MB": "Moradabad", "BE": "Bareilly",
}


@dataclass(frozen=True)
class Stop:
    code: str
    name: str
    sched_min: int  # scheduled arrival (departure at the origin), minutes after origin-date midnight IST
    coverage: str
    dep_min: int | None = None  # scheduled departure, same basis; None for a terminus or when unknown

    @property
    def boarding_min(self) -> int:
        """When a passenger boards here: the departure time, else the arrival time."""
        return self.dep_min if self.dep_min is not None else self.sched_min


@dataclass(frozen=True)
class Train:
    number: str
    name: str
    stops: tuple[Stop, ...]
    fixture_delay_min: int
    verified_current_timetable: bool = False
    schedule_source: str = "frontend_demo_mock"
    # Verified (current station, destination) pairs for the model, or None when there are none.
    ml_pairs: frozenset[tuple[str, str]] | None = None

    @property
    def coverage_verified(self) -> bool:
        return bool(self.ml_pairs)

    def pair_supported(self, current: str, destination: str) -> bool:
        return bool(self.ml_pairs) and (current, destination) in self.ml_pairs

    def destination_in_pairs(self, destination: str) -> bool:
        return bool(self.ml_pairs) and any(d == destination for _, d in self.ml_pairs)

    def index_of(self, code: str) -> int | None:
        for i, stop in enumerate(self.stops):
            if stop.code == code:
                return i
        return None

    def boarding_day_offset(self, index: int) -> int:
        """Days after the origin date on which passengers board at stop `index` (overnight trains)."""
        return self.stops[index].boarding_min // 1440

    def to_cache_dict(self) -> dict:
        """Serialize a dynamic/discovered Train to plain JSON-compatible primitives for cache storage."""
        return {
            "number": self.number,
            "name": self.name,
            "source": self.schedule_source,
            "verified_current_timetable": self.verified_current_timetable,
            "stops": [
                {
                    "code": s.code,
                    "name": s.name,
                    "sched_min": s.sched_min,
                    "dep_min": s.dep_min,
                    "coverage": s.coverage,
                }
                for s in self.stops
            ],
        }

    @classmethod
    def from_cache_dict(cls, raw: dict) -> "Train":
        """Reconstruct and validate a cached dynamic Train."""
        number = str(raw["number"]).strip()
        name = str(raw.get("name") or number).strip() or number
        source = str(raw.get("source") or "railradar_live_discovered")
        verified = bool(raw.get("verified_current_timetable", False))
        stops: list[Stop] = []
        for item in raw["stops"]:
            cov = str(item["coverage"])
            if cov not in COVERAGE:
                raise ValueError(f"Train {number} stop {item.get('code')}: unknown coverage {cov!r}")
            dep = item.get("dep_min")
            stops.append(Stop(
                code=str(item["code"]).strip().upper(),
                name=str(item.get("name") or item["code"]).strip(),
                sched_min=int(item["sched_min"]),
                coverage=cov,
                dep_min=None if dep is None else int(dep),
            ))
        _validate_stops(number, stops)
        return cls(number, name, tuple(stops), 0, verified, source, None)


def _train(number, name, codes, times, delay):
    codes = codes.split()
    stops = tuple(
        Stop(c, _NAMES[c], times[i], "terminal_carry_forward" if i == len(codes) - 1 else "ml")
        for i, c in enumerate(codes)
    )
    return Train(number, name, stops, delay)


_DEMO_TRAINS = (
    _train("12004", "Lucknow Shatabdi Express", "NDLS GZB ALJN CNB LKO", [600, 642, 715, 840, 930], 60),
    _train("12003", "New Delhi Shatabdi Express", "LKO CNB ALJN GZB NDLS", [930, 990, 1170, 1240, 1295], 40),
    _train("12005", "Kalka Shatabdi Express", "NDLS PNP KUN UMB CDG", [1035, 1100, 1130, 1190, 1230], 20),
    _train("22436", "Varanasi Vande Bharat Express", "NDLS CNB PRYJ BSB", [360, 615, 750, 840], 25),
    _train("12002", "Rani Kamalapati Shatabdi Express", "NDLS MTJ AGC GWL VGLJ", [360, 440, 480, 550, 630], 35),
    _train("12230", "Lucknow Mail", "NDLS GZB MB BE LKO", [1320, 1360, 1490, 1580, 1810], 55),
    _train("12046", "New Delhi Shatabdi Express", "CDG UMB KUN PNP NDLS", [720, 760, 815, 850, 940], 0),
)

# Illustrative forecast copied from the frontend mock; labelled as demo wherever returned.
DEMO_FORECAST = {
    "ALJN": ("Fog", 12), "CNB": ("Haze", 16), "LKO": ("Mist", 15), "NDLS": ("Haze", 13),
    "GZB": ("Fog", 11), "UMB": ("Mist", 10), "CDG": ("Clear", 14), "PNP": ("Fog", 9),
    "KUN": ("Mist", 10), "MB": ("Fog", 9), "BE": ("Mist", 12), "PRYJ": ("Clear", 18),
    "BSB": ("Haze", 17), "AGC": ("Haze", 16), "MTJ": ("Clear", 14), "GWL": ("Mist", 15),
    "VGLJ": ("Clear", 19),
}


def _validate_stops(number: str, stops: list[Stop]) -> None:
    """Reject inventory data that would silently produce wrong predictions."""
    if len(stops) < 2:
        raise ValueError(f"Train {number}: needs at least two stops")
    codes = [s.code for s in stops]
    if len(set(codes)) != len(codes):
        raise ValueError(f"Train {number}: duplicate station code")
    previous = -1
    for s in stops:
        for minute in (s.sched_min, s.dep_min):
            if minute is None:
                continue
            if minute < previous:
                raise ValueError(f"Train {number}: times go backwards at {s.code}")
            previous = minute


class Registry:
    def __init__(self, trains: tuple[Train, ...] = _DEMO_TRAINS):
        self._trains = {t.number: t for t in trains}
        self._names: dict[str, str] = {}
        for t in trains:
            for s in t.stops:
                self._names[s.code] = s.name

    @classmethod
    def from_files(cls, trains_path: Path | None = None, pairs_path: Path | None = None) -> "Registry":
        """Load the live-mode inventory from JSON (see module docstring).

        Station codes are the provider's own (Lucknow Jn is LJN here). LJN and LKO are distinct stations
        in the project's station directory (different zones), so they are never aliased.
        """
        data = json.loads((trains_path or TRAINS_PATH).read_text(encoding="utf-8"))
        pairs_file = pairs_path or ML_PAIRS_PATH
        pairs = json.loads(pairs_file.read_text(encoding="utf-8")).get("trains", {}) if pairs_file.is_file() else {}
        trains = []
        for number, t in data.items():
            if number.startswith("_"):
                continue
            ml_pairs = frozenset((a, b) for a, b in pairs.get(number, [])) or None
            halts = t["stops"]
            stops = []
            for i, h in enumerate(halts):
                last = i == len(halts) - 1
                default = "terminal_carry_forward" if last else ("ml" if ml_pairs else "baseline_only")
                cov = h.get("coverage", default)
                if cov not in COVERAGE:
                    raise ValueError(f"Train {number} stop {h['code']}: unknown coverage {cov!r}")
                first = h["arr"] if h["arr"] is not None else h["dep"]
                stops.append(Stop(h["code"], h["name"], first, cov, h.get("dep")))
            _validate_stops(number, stops)
            trains.append(Train(number, t["name"], tuple(stops), 0, False, t["source"], ml_pairs))
        return cls(tuple(trains))

    def trains(self) -> list[Train]:
        return list(self._trains.values())

    def get(self, number: str) -> Train | None:
        return self._trains.get(number)

    def search(self, query: str) -> list[Train]:
        q = query.strip().lower()
        return [t for t in self._trains.values() if q in f"{t.number} {t.name}".lower()]

    def station_name(self, code: str) -> str | None:
        return self._names.get(code)

    def stations(self) -> dict[str, str]:
        return dict(sorted(self._names.items()))

    def resolve_station(self, text: str) -> str | None:
        """Accept a station code or (case-insensitive) name; return the canonical code."""
        t = text.strip()
        if t.upper() in self._names:
            return t.upper()
        for code, name in self._names.items():
            if name.lower() == t.lower():
                return code
        return None
