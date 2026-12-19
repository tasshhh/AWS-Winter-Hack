import json
from datetime import date
from pathlib import Path

import pytest

from app.errors import ProviderUnavailable
from app.providers.railradar_parser import parse_live_status

RAW = json.loads((Path(__file__).parent / "fixtures" / "railradar_live_12004_20261218.json").read_text("utf-8"))
D = date(2026, 12, 18)


def test_parses_recorded_response():
    s = parse_live_status(RAW, "12004", D)
    assert (s.last_station_code, s.delay_min) == ("LJN", -3.0)  # provider uses LJN, not the mock's LKO
    assert s.last_reported_at.isoformat() == "2026-12-18T12:57:00+05:30"
    assert s.as_of.isoformat() == "2026-12-18T12:57:57+05:30"


def test_uses_departure_delay_once_departed():
    raw = json.loads(json.dumps(RAW))
    for st in raw["data"]["route"]:
        if st["stationCode"] == "LJN":
            st["provenance"] = None
    s = parse_live_status(raw, "12004", D)
    assert (s.last_station_code, s.delay_min) == ("ON", 0.0)
    assert s.last_reported_at.isoformat() == "2026-12-18T11:56:00+05:30"


@pytest.mark.parametrize("mutate", [
    lambda r: r["data"].update(trainNumber="12003"),
    lambda r: r["data"].update(startDate="2026-12-17"),
    lambda r: r.update(success=False),
    lambda r: r.pop("data"),
    lambda r: [s.update(provenance=None) for s in r["data"]["route"]],
])
def test_mismatch_or_malformed_response_is_rejected(mutate):
    raw = json.loads(json.dumps(RAW))
    mutate(raw)
    with pytest.raises(ProviderUnavailable):
        parse_live_status(raw, "12004", D)
