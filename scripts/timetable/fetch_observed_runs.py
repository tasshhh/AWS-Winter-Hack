"""Extract observed runs at the five stations from yadavsaurabh/indian-railways-runs.

The dataset holds one CSV per train (12,935 files, 34.7 GB). Scanning everything is
not practical, so the candidate list is every train number that any other fetched
source places at NDLS, GZB, UMB, LDH or LKO. Trains that appear only in this dataset
are therefore missed; docs/timetable records that limitation.

Each CSV is streamed and filtered to runs whose origin date lies in 2025-11-24..2026-02-01.
Each run's origin, terminal and pass-through row count are recorded, then only rows at
the five stations are appended to raw/yadav_runs/extract.parquet. Full CSVs are not
kept; their SHA-256 and size are recorded in raw/yadav_runs/files.json.

Run fetch_sources.py first.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import tarfile
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests

from common import RAW, STATIONS, USER_AGENT, now_utc
from fetch_sources import YADAV_REV

OUT = RAW / "yadav_runs"
BASE = f"https://huggingface.co/datasets/yadavsaurabh/indian-railways-runs/resolve/{YADAV_REV}"
FIRST_ORIGIN, LAST_ORIGIN = "2025-11-24", "2026-02-01"


def candidate_trains() -> list[str]:
    s = set(STATIONS)
    cand: set[str] = set()
    tag = json.loads(gzip.decompress((RAW / "tag_2026" / "tag2026.json.gz").read_bytes()))
    cand |= {t["n"] for t in tag["trains"] if any(x[0] in s for x in t["stops"])}
    rg = json.loads(gzip.decompress((RAW / "railgrid_2026_12" / "routes.json.gz").read_bytes()))
    cand |= {k for k, v in rg.items() if any(x["code"] in s for x in v)}
    with zipfile.ZipFile(RAW / "ntes_gtfs_2026_08" / "gtfs.zip") as z:
        st = pd.read_csv(z.open("stop_times.txt"), dtype=str, usecols=["trip_id", "stop_id"])
    cand |= set(st.loc[st.stop_id.isin(s), "trip_id"])
    for folder in ("pjay_hist", "pjay_curr"):
        for p in sorted((RAW / folder).glob("*.parquet")):
            d = pd.read_parquet(p, columns=["train_number", "station_code"])
            cand |= set(d.loc[d.station_code.isin(s), "train_number"].astype(str))
    with tarfile.open(RAW / "ntes_cache_2025_11" / "indianrailways-gtfs.tar.gz") as tf:
        for m in tf:
            if not (m.isfile() and "/cache-data/" in m.name and "/searches/" not in m.name):
                continue
            j = json.load(tf.extractfile(m))
            p = ((j or {}).get("pd") or {}).get("trainServiceProfile")
            if p and any(x["station"] in s for x in (p.get("vTrainServiceSchedulePTT") or []) + (p.get("vTrainServiceScheduleWTT") or [])):
                cand.add(p["trainNo"])
    return sorted(c for c in cand if len(c) == 5 and c.isdigit())


def fetch_one(session: requests.Session, train: str) -> tuple[dict, pd.DataFrame | None]:
    folder = "trains" if train[0] in "01234" else "trains_1"
    url = f"{BASE}/{folder}/{train}.csv"
    for attempt in range(5):
        try:
            r = session.get(url, headers={"User-Agent": USER_AGENT}, timeout=180)
            if r.status_code == 404:
                return {"url": url, "http_status": 404, "retrieved_at_utc": now_utc()}, None
            r.raise_for_status()
            break
        except requests.RequestException:
            if attempt == 4:
                raise
    body = r.content
    info = {"url": url, "http_status": r.status_code, "bytes": len(body),
            "sha256": hashlib.sha256(body).hexdigest(), "etag": r.headers.get("ETag"),
            "retrieved_at_utc": now_utc()}
    d = pd.read_csv(io.BytesIO(body), dtype=str, keep_default_na=False, na_values=[""])
    info["rows_total"] = len(d)
    info["pass_rows_total"] = int((d.halts_here == "0").sum())
    d = d[d.date.between(FIRST_ORIGIN, LAST_ORIGIN)]
    # Rows of a run are in route order, so the first and last rows of a date are the
    # run's origin and terminal. Record them before keeping only the five stations.
    runs = d.groupby("date", sort=False).agg(
        run_origin=("station_code", "first"), run_terminal=("station_code", "last"),
        run_rows=("station_code", "size"),
        run_pass_rows=("halts_here", lambda s: int((s == "0").sum())))
    d = d[d.station_code.isin(STATIONS)].join(runs, on="date")
    info["rows_kept"] = len(d)
    return info, d


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cand = candidate_trains()
    print(f"{len(cand)} candidate train numbers", flush=True)
    files: dict[str, dict] = {}
    frames = []
    session = requests.Session()
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(fetch_one, session, t): t for t in cand}
        for i, fut in enumerate(as_completed(futs), 1):
            info, d = fut.result()
            files[futs[fut]] = info
            if d is not None and len(d):
                frames.append(d)
            if i % 100 == 0:
                print(f"{i}/{len(cand)}", flush=True)
    out = pd.concat(frames, ignore_index=True).sort_values(["train_no", "date", "station_code"])
    out.to_parquet(OUT / "extract.parquet", index=False)
    meta = {"dataset": "yadavsaurabh/indian-railways-runs", "revision": YADAV_REV,
            "origin_date_filter": [FIRST_ORIGIN, LAST_ORIGIN], "stations": list(STATIONS),
            "candidates": len(cand), "found": sum(v["http_status"] == 200 for v in files.values()),
            "rows_kept": len(out), "files": dict(sorted(files.items()))}
    (OUT / "files.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(f"found {meta['found']} of {len(cand)}; kept {len(out):,} rows", flush=True)


if __name__ == "__main__":
    main()
