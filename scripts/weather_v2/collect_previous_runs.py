"""Phase 2: Resumable Open-Meteo Previous Runs collector for Weather V2.

Acquires hourly archived forecasts (`_previous_day1` and `_previous_day2`) from
https://previous-runs-api.open-meteo.com/v1/forecast using the explicitly
selected `icon_global` model across all unique required 0.125-deg cells derived
strictly from permitted training + validation records and Nov 2025 NTES PTT routes.

Features:
- Batch coordinate requests (<= 8 coords/request)
- Raw JSON response caching with SHA-256 checksums and metadata sidecars
- Append-only JSONL attempt log (requests.jsonl)
- Conservative free-tier weighted-call pacing + Retry-After & exponential backoff
- Coordinate displacement checks and hourly unit verification
- Resumable execution and --offline cache-only rebuild mode
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from config import (
    ACQUISITION_DAYS,
    ACQUISITION_END_DATE,
    ACQUISITION_START_DATE,
    BASE_WEATHER_VARS,
    CACHE_DIR,
    EXPECTED_UNITS,
    FORECAST_MODEL,
    FORECAST_OFFSETS,
    HTTP_TIMEOUT_SEC,
    MAX_COORDS_PER_REQUEST,
    MAX_RETRIES,
    OUTPUT_DIR,
    PREVIOUS_RUNS_ENDPOINT,
    REQUEST_MIN_INTERVAL_SEC,
    estimate_weighted_units,
)


def hourly_variable_names() -> list[str]:
    names: list[str] = []
    for k in FORECAST_OFFSETS:
        for var in BASE_WEATHER_VARS:
            names.append(f"{var}_previous_day{k}")
    return names


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(math.sqrt(min(1.0, max(0.0, a))))


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def append_request_log(record: dict) -> None:
    log_path = CACHE_DIR / "requests.jsonl"
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")


def load_cached_cells() -> dict[str, Path]:
    """Scan existing verified batch caches and return cell_id -> meta path mapping."""
    covered: dict[str, Path] = {}
    if not CACHE_DIR.is_dir():
        return covered
    for meta_path in sorted(CACHE_DIR.glob("batch_*.meta.json")):
        json_path = meta_path.with_name(meta_path.name.replace(".meta.json", ".json"))
        if not json_path.is_file():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            meta.get("model") != FORECAST_MODEL
            or meta.get("start_date") != ACQUISITION_START_DATE
            or meta.get("end_date") != ACQUISITION_END_DATE
        ):
            continue
        actual_sha = sha256_bytes(json_path.read_bytes())
        if actual_sha != meta.get("sha256"):
            raise ValueError(f"Cache SHA-256 mismatch for {json_path}")
        for cell in meta.get("requested_cells", []):
            covered[cell["cell_id"]] = meta_path
    return covered


def next_batch_number() -> int:
    existing = sorted(CACHE_DIR.glob("batch_*.meta.json"))
    if not existing:
        return 0
    nums = []
    for p in existing:
        stem = p.name.replace("batch_", "").replace(".meta.json", "")
        if stem.isdigit():
            nums.append(int(stem))
    return (max(nums) + 1) if nums else 0


def validate_batch_payload(payload: object, requested_cells: list[dict], hourly_vars: list[str]) -> list[dict]:
    items = payload if isinstance(payload, list) else [payload]
    if len(items) != len(requested_cells):
        raise ValueError(
            f"Response length {len(items)} != requested cells {len(requested_cells)}"
        )
    expected_units = {"time": "iso8601"}
    for k in FORECAST_OFFSETS:
        for var in BASE_WEATHER_VARS:
            expected_units[f"{var}_previous_day{k}"] = EXPECTED_UNITS[var]

    for item, req in zip(items, requested_cells, strict=True):
        if item.get("utc_offset_seconds") != 0:
            raise ValueError(f"Non-UTC response for {req['cell_id']}: {item.get('utc_offset_seconds')}")
        units = item.get("hourly_units", {})
        for col, exp_u in expected_units.items():
            if units.get(col) != exp_u:
                raise ValueError(
                    f"Unit mismatch for {req['cell_id']} {col}: got {units.get(col)!r}, expected {exp_u!r}"
                )
        hourly = item.get("hourly", {})
        times = hourly.get("time", [])
        if len(times) != ACQUISITION_DAYS * 24:
            raise ValueError(
                f"Unexpected hour count for {req['cell_id']}: {len(times)} != {ACQUISITION_DAYS * 24}"
            )
        for col in hourly_vars:
            if col not in hourly or len(hourly[col]) != len(times):
                raise ValueError(f"Missing or mismatched variable {col} for {req['cell_id']}")
        disp = haversine_km(req["requested_lat"], req["requested_lon"], float(item["latitude"]), float(item["longitude"]))
        if disp > 50.0:
            raise ValueError(
                f"Excessive coordinate displacement {disp:.2f} km for {req['cell_id']} "
                f"(req=({req['requested_lat']},{req['requested_lon']}), ret=({item['latitude']},{item['longitude']}))"
            )
    return items


def fetch_batch(
    session: requests.Session,
    batch_idx: int,
    requested_cells: list[dict],
    hourly_vars: list[str],
) -> Path:
    params = {
        "latitude": ",".join(f"{c['requested_lat']:.3f}" for c in requested_cells),
        "longitude": ",".join(f"{c['requested_lon']:.3f}" for c in requested_cells),
        "start_date": ACQUISITION_START_DATE,
        "end_date": ACQUISITION_END_DATE,
        "hourly": ",".join(hourly_vars),
        "timezone": "UTC",
        "temperature_unit": "celsius",
        "wind_speed_unit": "kmh",
        "precipitation_unit": "mm",
        "models": FORECAST_MODEL,
    }
    est_weight = estimate_weighted_units(len(requested_cells), ACQUISITION_DAYS, len(hourly_vars))
    batch_id = f"batch_{batch_idx:04d}"

    for attempt in range(1, MAX_RETRIES + 1):
        t0 = time.monotonic()
        attempt_ts = datetime.now(timezone.utc).isoformat()
        try:
            resp = session.get(PREVIOUS_RUNS_ENDPOINT, params=params, timeout=HTTP_TIMEOUT_SEC)
            elapsed = round(time.monotonic() - t0, 3)
            status = resp.status_code
            retry_after_hdr = resp.headers.get("Retry-After")

            if status == 200:
                raw_bytes = resp.content
                payload = json.loads(raw_bytes.decode("utf-8"))
                validate_batch_payload(payload, requested_cells, hourly_vars)
                digest = sha256_bytes(raw_bytes)
                json_path = CACHE_DIR / f"{batch_id}.json"
                meta_path = CACHE_DIR / f"{batch_id}.meta.json"
                tmp_json = CACHE_DIR / f"{batch_id}.json.tmp"
                tmp_json.write_bytes(raw_bytes)
                tmp_json.replace(json_path)

                meta = {
                    "batch_id": batch_id,
                    "endpoint": PREVIOUS_RUNS_ENDPOINT,
                    "request_url": resp.url,
                    "model": FORECAST_MODEL,
                    "start_date": ACQUISITION_START_DATE,
                    "end_date": ACQUISITION_END_DATE,
                    "hourly_vars": hourly_vars,
                    "requested_cells": requested_cells,
                    "retrieved_at_utc": attempt_ts,
                    "http_status": status,
                    "elapsed_sec": elapsed,
                    "sha256": digest,
                    "bytes": len(raw_bytes),
                    "estimated_weighted_units": est_weight,
                    "attempt": attempt,
                }
                meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
                append_request_log(
                    {
                        "batch_id": batch_id,
                        "attempt": attempt,
                        "timestamp_utc": attempt_ts,
                        "http_status": status,
                        "success": True,
                        "elapsed_sec": elapsed,
                        "n_cells": len(requested_cells),
                        "estimated_weighted_units": est_weight,
                        "sha256": digest,
                        "error": None,
                    }
                )
                return meta_path

            # Non-200 handling
            err_msg = resp.text[:300]
            append_request_log(
                {
                    "batch_id": batch_id,
                    "attempt": attempt,
                    "timestamp_utc": attempt_ts,
                    "http_status": status,
                    "success": False,
                    "elapsed_sec": elapsed,
                    "n_cells": len(requested_cells),
                    "estimated_weighted_units": 0.0,
                    "retry_after": retry_after_hdr,
                    "error": err_msg,
                }
            )
            if status in (429, 500, 502, 503, 504) and attempt < MAX_RETRIES:
                backoff = min(120.0, 5.0 * (2 ** (attempt - 1)))
                if retry_after_hdr is not None:
                    try:
                        backoff = max(backoff, float(retry_after_hdr))
                    except ValueError:
                        pass
                if status == 429:
                    backoff = max(backoff, 62.0)  # clear 1-minute window on 429
                print(
                    f"[{batch_id}] HTTP {status} (attempt {attempt}/{MAX_RETRIES}); sleeping {backoff:.1f}s...",
                    flush=True,
                )
                time.sleep(backoff)
                continue
            raise RuntimeError(f"Persistent HTTP {status} for {batch_id}: {err_msg}")

        except requests.RequestException as exc:
            elapsed = round(time.monotonic() - t0, 3)
            append_request_log(
                {
                    "batch_id": batch_id,
                    "attempt": attempt,
                    "timestamp_utc": attempt_ts,
                    "http_status": None,
                    "success": False,
                    "elapsed_sec": elapsed,
                    "n_cells": len(requested_cells),
                    "estimated_weighted_units": 0.0,
                    "error": repr(exc),
                }
            )
            if attempt < MAX_RETRIES:
                backoff = min(90.0, 5.0 * (2 ** (attempt - 1)))
                print(
                    f"[{batch_id}] Network error {exc!r} (attempt {attempt}/{MAX_RETRIES}); sleeping {backoff:.1f}s...",
                    flush=True,
                )
                time.sleep(backoff)
                continue
            raise

    raise RuntimeError(f"Exhausted retries for {batch_id}")


def build_grid_parquet_and_reports(cell_reg: pd.DataFrame, hourly_vars: list[str]) -> dict:
    """Verify all cached batches, deduplicate, and materialize grid_prev_runs_hourly.parquet."""
    required_ids = set(cell_reg["cell_id"].tolist())
    frames: list[pd.DataFrame] = []
    coord_rows: list[dict] = []
    seen_cells: set[str] = set()

    for meta_path in sorted(CACHE_DIR.glob("batch_*.meta.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            meta.get("model") != FORECAST_MODEL
            or meta.get("start_date") != ACQUISITION_START_DATE
            or meta.get("end_date") != ACQUISITION_END_DATE
        ):
            continue
        json_path = meta_path.with_name(meta_path.name.replace(".meta.json", ".json"))
        raw = json_path.read_bytes()
        assert sha256_bytes(raw) == meta["sha256"], f"SHA-256 mismatch on {json_path}"
        payload = json.loads(raw.decode("utf-8"))
        items = validate_batch_payload(payload, meta["requested_cells"], hourly_vars)

        for item, req in zip(items, meta["requested_cells"], strict=True):
            cid = req["cell_id"]
            if cid not in required_ids or cid in seen_cells:
                continue
            seen_cells.add(cid)
            ret_lat = float(item["latitude"])
            ret_lon = float(item["longitude"])
            disp_km = haversine_km(req["requested_lat"], req["requested_lon"], ret_lat, ret_lon)
            coord_rows.append(
                {
                    "cell_id": cid,
                    "forecast_model": FORECAST_MODEL,
                    "requested_lat": req["requested_lat"],
                    "requested_lon": req["requested_lon"],
                    "returned_lat": ret_lat,
                    "returned_lon": ret_lon,
                    "displacement_km": disp_km,
                    "elevation_m": float(item.get("elevation", np.nan)),
                    "source_batch": meta["batch_id"],
                    "source_sha256": meta["sha256"],
                }
            )
            h = item["hourly"]
            df = pd.DataFrame(
                {
                    "cell_id": cid,
                    "valid_time_utc": pd.to_datetime(h["time"], utc=True).astype("datetime64[ns, UTC]"),
                    "forecast_model": FORECAST_MODEL,
                    **{col: pd.to_numeric(h[col], errors="coerce").astype("float64") for col in hourly_vars},
                }
            )
            frames.append(df)

    if not frames:
        raise RuntimeError("No verified cached batches found to build grid_prev_runs_hourly.parquet")

    grid = pd.concat(frames, ignore_index=True)
    grid = grid.sort_values(["cell_id", "valid_time_utc"]).drop_duplicates(
        ["cell_id", "valid_time_utc"], keep="first"
    ).reset_index(drop=True)
    assert not grid.duplicated(["cell_id", "valid_time_utc"]).any()

    grid_path = OUTPUT_DIR / "grid_prev_runs_hourly.parquet"
    grid.to_parquet(grid_path, compression="zstd", compression_level=5, index=False)

    coord_df = pd.DataFrame(coord_rows).sort_values("cell_id").reset_index(drop=True)
    coord_df.to_csv(OUTPUT_DIR / "returned_coordinates_v2.csv", index=False)

    # Summarize request log
    log_path = CACHE_DIR / "requests.jsonl"
    attempts = []
    if log_path.is_file():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                attempts.append(json.loads(line))
    n_attempts = len(attempts)
    n_success = sum(1 for a in attempts if a.get("success"))
    n_fail = n_attempts - n_success
    n_429 = sum(1 for a in attempts if a.get("http_status") == 429)
    n_retries = sum(1 for a in attempts if int(a.get("attempt", 1)) > 1)
    est_weight_total = sum(float(a.get("estimated_weighted_units", 0.0)) for a in attempts if a.get("success"))

    # Per-variable & per-offset missingness
    total_cell_hours = len(grid)
    var_coverage = {}
    for col in hourly_vars:
        n_nonnull = int(grid[col].notna().sum())
        n_null = int(grid[col].isna().sum())
        var_coverage[col] = {
            "non_null": n_nonnull,
            "missing": n_null,
            "coverage_pct": round(100.0 * n_nonnull / total_cell_hours, 4) if total_cell_hours else 0.0,
        }

    missing_cells = sorted(required_ids - seen_cells)
    report = {
        "endpoint": PREVIOUS_RUNS_ENDPOINT,
        "forecast_model": FORECAST_MODEL,
        "start_date_utc": ACQUISITION_START_DATE,
        "end_date_utc": ACQUISITION_END_DATE,
        "hours_per_cell": ACQUISITION_DAYS * 24,
        "cells_required": len(required_ids),
        "cells_acquired": len(seen_cells),
        "cells_missing": missing_cells,
        "total_grid_rows": total_cell_hours,
        "http_accounting": {
            "total_attempts": n_attempts,
            "successes": n_success,
            "failures": n_fail,
            "http_429_count": n_429,
            "retry_attempts": n_retries,
            "estimated_weighted_units_successful": round(est_weight_total, 2),
        },
        "returned_coordinate_displacement_km": {
            "mean": round(float(coord_df["displacement_km"].mean()), 3) if len(coord_df) else None,
            "median": round(float(coord_df["displacement_km"].median()), 3) if len(coord_df) else None,
            "max": round(float(coord_df["displacement_km"].max()), 3) if len(coord_df) else None,
        },
        "variable_coverage": var_coverage,
    }
    (OUTPUT_DIR / "collection_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect Open-Meteo Previous Runs forecasts.")
    parser.add_argument("--offline", action="store_true", help="Rebuild parquet from verified cache only.")
    parser.add_argument("--max-batches", type=int, default=None, help="Optional cap on batches per run.")
    parser.add_argument("--interval-sec", type=float, default=REQUEST_MIN_INTERVAL_SEC)
    args = parser.parse_args()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    cell_reg = pd.read_csv(OUTPUT_DIR / "cell_registry_v2.csv")
    hourly_vars = hourly_variable_names()
    covered = load_cached_cells()
    pending_df = cell_reg[~cell_reg["cell_id"].isin(covered)].reset_index(drop=True)

    print(
        f"Cells required={len(cell_reg)}, already cached={len(covered)}, pending={len(pending_df)}",
        flush=True,
    )

    if not args.offline and len(pending_df) > 0:
        session = requests.Session()
        session.headers.update({"User-Agent": "FogMode-WeatherV2-ResearchCollector/1.0"})
        batch_idx = next_batch_number()
        batches_run = 0
        last_req_ts = 0.0

        total_pending_batches = math.ceil(len(pending_df) / MAX_COORDS_PER_REQUEST)
        for offset in range(0, len(pending_df), MAX_COORDS_PER_REQUEST):
            if args.max_batches is not None and batches_run >= args.max_batches:
                break
            chunk = pending_df.iloc[offset : offset + MAX_COORDS_PER_REQUEST]
            req_cells = [
                {
                    "cell_id": str(r.cell_id),
                    "requested_lat": float(r.requested_lat),
                    "requested_lon": float(r.requested_lon),
                }
                for r in chunk.itertuples(index=False)
            ]
            # Conservative pacing
            wait = args.interval_sec - (time.monotonic() - last_req_ts)
            if last_req_ts > 0 and wait > 0:
                time.sleep(wait)
            last_req_ts = time.monotonic()
            fetch_batch(session, batch_idx, req_cells, hourly_vars)
            batch_idx += 1
            batches_run += 1
            if batches_run % 10 == 0 or batches_run == total_pending_batches:
                done_cells = len(covered) + min(len(pending_df), batches_run * MAX_COORDS_PER_REQUEST)
                print(
                    f"Progress: {batches_run}/{total_pending_batches} batches "
                    f"({done_cells}/{len(cell_reg)} cells cached)",
                    flush=True,
                )

    report = build_grid_parquet_and_reports(cell_reg, hourly_vars)
    print(
        f"Materialized grid_prev_runs_hourly.parquet: {report['cells_acquired']}/{report['cells_required']} cells, "
        f"{report['total_grid_rows']:,} rows, weighted_units={report['http_accounting']['estimated_weighted_units_successful']}",
        flush=True,
    )
    if report["cells_missing"] and args.max_batches is None:
        raise RuntimeError(f"Still missing {len(report['cells_missing'])} cells after collection")


if __name__ == "__main__":
    main()
