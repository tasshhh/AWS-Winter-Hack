"""Supported trains and stations.

The seven trains below are copied from the frontend demo mock (frontend/src/mock/trains.js)
so the existing UI keeps working. They are NOT a verified current timetable and NOT derived
from the V2.2 coverage review. Replace `_DEMO_TRAINS` with a loader over verified coverage
when the data team provides one; nothing else depends on the literal data.

Stop coverage:
  "ml"                      - model/baseline predictions are allowed here
  "baseline_only"           - model coverage unverified: only the labelled carry-forward baseline
  "terminal_carry_forward"  - terminal without model coverage: carry the previous prediction
  "none"                    - outside our scope: no prediction is returned
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

COVERAGE = ("ml", "baseline_only", "terminal_carry_forward", "none")

_RECORDED_PATH = Path(__file__).resolve().parent / "data" / "recorded_trains.json"

# Verified destination coverage per train. Source: V2.2/Release/review/12004.csv (destination
# column; training-period samples exist for these stations). Only 12004 is verified so far.
_ML_DESTINATIONS = {"12004": frozenset({"ALJN", "CNB", "ETW", "ON", "PHD", "TDL"})}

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
    sched_min: int  # minutes after midnight IST of the origin date (>=1440 means next day)
    coverage: str


@dataclass(frozen=True)
class Train:
    number: str
    name: str
    stops: tuple[Stop, ...]
    fixture_delay_min: int
    verified_current_timetable: bool = False
    schedule_source: str = "frontend_demo_mock"
    # True only when `coverage` was derived from the V2.2 coverage review for this train.
    coverage_verified: bool = False

    def index_of(self, code: str) -> int | None:
        for i, stop in enumerate(self.stops):
            if stop.code == code:
                return i
        return None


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


class Registry:
    def __init__(self, trains: tuple[Train, ...] = _DEMO_TRAINS):
        self._trains = {t.number: t for t in trains}
        self._names: dict[str, str] = {}
        for t in trains:
            for s in t.stops:
                self._names[s.code] = s.name

    @classmethod
    def recorded(cls, path: Path | None = None) -> "Registry":
        """Trains whose halts were taken from recorded RailRadar responses (live modes).

        Station codes are the provider's own (e.g. Lucknow Jn is LJN here). LJN and LKO are
        distinct stations in the project's station directory (different zones), so they are
        never aliased.
        """
        data = json.loads((path or _RECORDED_PATH).read_text(encoding="utf-8"))
        trains = []
        for number, t in data.items():
            halts = t["stops"]
            dest_cov = _ML_DESTINATIONS.get(number)
            stops = []
            for i, h in enumerate(halts):
                last = i == len(halts) - 1
                if last:
                    cov = "terminal_carry_forward"
                elif dest_cov is None:
                    cov = "baseline_only"  # model coverage unverified: carry-forward baseline only
                else:
                    cov = "ml" if h["code"] in dest_cov and i > 0 else "none"
                stops.append(Stop(h["code"], h["name"], h["arr"] if h["arr"] is not None else h["dep"], cov))
            trains.append(Train(number, t["name"], tuple(stops), 0, False, t["source"], dest_cov is not None))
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

    def resolve_station(self, text: str) -> str | None:
        """Accept a station code or (case-insensitive) name; return the canonical code."""
        t = text.strip()
        if t.upper() in self._names:
            return t.upper()
        for code, name in self._names.items():
            if name.lower() == t.lower():
                return code
        return None
