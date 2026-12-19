"""Local-only E2E harness: real fixture/memory FastAPI with a controllable clock.

Run after stopping the ordinary fixture server. No provider, assessment or
storage logic is replaced. Never use this test host as a production server.
"""
import datetime as dt
import os
from pathlib import Path
import sys

for name, value in {
    "FOG_DATA_MODE": "fixture", "FOG_STORAGE": "memory",
    "RAILRADAR_API_KEY": "", "OPENWEATHER_API_KEY": "", "FOG_MODEL_PATH": "",
    "AWS_EC2_METADATA_DISABLED": "true",
}.items():
    os.environ[name] = value

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))

from fastapi import Query
import uvicorn
from app.config import Settings
from app.deps import build_services
from app.main import create_app

base = dt.datetime.fromisoformat("2026-12-19T12:00:00+05:30")
offset = dt.timedelta()
services = build_services(Settings(data_mode="fixture", storage="memory", cache_dir=".cache-test"),
                          clock=lambda: base + offset)
app = create_app(services)


@app.post("/__test__/clock")
async def set_clock(minutes: int = Query(0, ge=0, le=10000)):
    global offset
    offset = dt.timedelta(minutes=minutes)
    return {"test_harness": "fixture-clock-only", "now": services.clock().isoformat()}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
