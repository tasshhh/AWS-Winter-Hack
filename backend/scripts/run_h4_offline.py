"""Exercise the integrated Fog Mode backend with the genuine frozen H4 predictor offline.

Reads recorded RailRadar JSON responses (zero live railway/weather API calls, zero AWS calls)
and runs them through the real backend `parse_live_status` -> `predict_journey` pipeline in
`live_ml` mode. Designed as a lightweight offline harness that plugs into the existing
`RailProvider` protocol without duplicating the separate replay-provider work.

Examples (from repository root):
    backend\\.venv\\Scripts\\python backend\\scripts\\run_h4_offline.py ^
        --recording backend\\tests\\fixtures\\railradar_live_12003_inprogress_20261218.json ^
        --model-dir models\\historical\\artifacts\\v1 ^
        --boarding LJN --destination NDLS

    backend\\.venv\\Scripts\\python backend\\scripts\\run_h4_offline.py ^
        --recording backend\\tests\\fixtures\\railradar_live_12004_20261218.json ^
        --model-dir models\\historical\\artifacts\\v1 ^
        --at-station GZB --boarding NDLS --destination LJN
"""
from __future__ import annotations

import argparse
import asyncio
from copy import deepcopy
import datetime as dt
import json
from pathlib import Path
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = REPO_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.config import Settings
from app.deps import build_services
from app.providers.base import Provenance, ReplayHint, RunStatus, Sourced
from app.providers.railradar_parser import parse_live_status
from app.registry import Registry
from app.schemas import PredictionRequest
from app.service import predict_journey
from app.timeutil import to_ist


def slice_recording_at_station(raw: dict, at_station: str) -> dict:
    """Return a copy of a recorded RailRadar payload truncated to observed halts <= at_station.

    Uses only real recorded timestamps from the file; never fabricates observations.
    """
    code = at_station.strip().upper()
    sliced = deepcopy(raw)
    route = sliced["data"]["route"]
    target_seq = None
    target_ts = None
    for stop in route:
        if stop.get("isHalt") and stop.get("stationCode") == code:
            if stop.get("provenance") != "observed":
                raise ValueError(f"Station {code} was not observed in the recording.")
            target_seq = stop["sequence"]
            target_ts = stop.get("actualDeparture") or stop.get("actualArrival")
            break
    if target_seq is None:
        raise ValueError(f"Halt {code} not found in recorded route.")

    for stop in route:
        if stop["sequence"] > target_seq:
            stop["provenance"] = None
            stop["actualArrival"] = None
            stop["actualDeparture"] = None
            stop["delayArrival"] = None
            stop["delayDeparture"] = None
            if stop.get("status") == "departed":
                stop["status"] = "upcoming"
    if target_ts:
        sliced["data"]["lastUpdatedAt"] = target_ts
    sliced["data"]["status"] = "running"
    return sliced


class RecordedObservationRailProvider:
    """Minimal offline RailProvider backed by a single recorded RailRadar JSON payload."""

    def __init__(self, raw_payload: dict, clock_now: dt.datetime):
        self._raw = raw_payload
        self._clock_now = clock_now

    async def get_run_status(
        self, train_number: str, origin_date: dt.date, replay: ReplayHint | None = None
    ) -> Sourced[RunStatus]:
        status = parse_live_status(self._raw, train_number, origin_date)
        return Sourced(
            status,
            Provenance(
                mode="live",
                source="recorded_offline_fixture",
                freshness="fetched",
                fetched_at=self._clock_now,
                expires_at=self._clock_now + dt.timedelta(seconds=300),
                detail="Offline replay from recorded RailRadar JSON (zero live API calls).",
            ),
        )


def run_offline_prediction(
    *,
    recording_path: Path,
    model_dir: Path,
    boarding: str,
    destination: str,
    at_station: str | None = None,
) -> dict:
    raw = json.loads(recording_path.read_text(encoding="utf-8"))
    if at_station:
        raw = slice_recording_at_station(raw, at_station)

    data = raw["data"]
    train_number = data["trainNumber"]
    origin_date = dt.date.fromisoformat(data["startDate"])
    obs_time = to_ist(dt.datetime.fromisoformat(data["lastUpdatedAt"]))
    clock_now = obs_time + dt.timedelta(minutes=2)

    settings = Settings(
        data_mode="live_ml",
        model_path=str(model_dir),
        cache_dir=tempfile.mkdtemp(prefix="fog-h4-offline-"),
    )
    registry = Registry.from_files()
    rail = RecordedObservationRailProvider(raw, clock_now)
    services = build_services(settings, registry=registry, rail=rail, clock=lambda: clock_now)

    req = PredictionRequest(
        train_number=train_number,
        origin_date=origin_date,
        boarding_station=boarding,
        destination_station=destination,
    )
    resp = asyncio.run(predict_journey(req, services))
    return resp.model_dump(mode="json")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Fog Mode H4 predictions offline on recorded railway JSON.")
    parser.add_argument("--recording", required=True, type=Path, help="Path to recorded RailRadar JSON fixture.")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=REPO_ROOT / "models" / "historical" / "artifacts" / "v1",
        help="Path to frozen H4 artifact directory (containing manifest.json and L1-L5.parquet).",
    )
    parser.add_argument("--boarding", required=True, help="Boarding station code (e.g. NDLS, LJN).")
    parser.add_argument("--destination", required=True, help="Destination station code (e.g. CNB, GZB, LJN, NDLS).")
    parser.add_argument(
        "--at-station",
        default=None,
        help="Optional observed halt code to slice a completed recording back to mid-journey.",
    )
    args = parser.parse_args()

    out = run_offline_prediction(
        recording_path=args.recording,
        model_dir=args.model_dir,
        boarding=args.boarding,
        destination=args.destination,
        at_station=args.at_station,
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
