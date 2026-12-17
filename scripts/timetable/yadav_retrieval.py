"""Explain why 500 of the 1,554 candidate yadavsaurabh train files were not retrieved.

    py scripts/timetable/yadav_retrieval.py

Reads only saved outputs: raw/yadav_runs/files.json (HTTP status per candidate), raw/yadav_runs/tree_listing.json
(file names in the pinned revision), and the other fetched sources. Writes metrics/yadav_retrieval.csv.
No upstream reason is documented, so the rows state what the files show, not why the 404s occur.
"""
from __future__ import annotations

import gzip
import json
import zipfile
from collections import Counter

import pandas as pd

from common import METRICS, RAW


def main() -> None:
    meta = json.loads((RAW / "yadav_runs" / "files.json").read_text(encoding="utf-8"))
    listing = json.loads((RAW / "yadav_runs" / "tree_listing.json").read_text(encoding="utf-8"))
    in_trains = set(listing["trains"])
    in_trains_1 = set(listing["trains_1"])
    files = meta["files"]
    cands = sorted(files)
    found = [c for c in cands if files[c].get("http_status") == 200]
    missing = [c for c in cands if files[c].get("http_status") != 200]

    def listed(c: str) -> bool:
        return f"{c}.csv" in in_trains or f"{c}.csv" in in_trains_1

    def folder_ok(c: str) -> bool:
        # The repository splits numbers: first digit 0-4 -> trains/, 5-9 -> trains_1/.
        expected = in_trains if c[0] in "01234" else in_trains_1
        return f"{c}.csv" in expected

    rows = [
        {"group": "candidates requested", "count": len(cands), "detail": f"revision {meta['revision']}"},
        {"group": "HTTP 200 (retrieved)", "count": len(found), "detail": ""},
        {"group": "HTTP 404 (not retrieved)", "count": len(missing),
         "detail": "; ".join(f"HTTP {k}: {v}" for k, v in Counter(str(files[c].get("http_status")) for c in missing).items())},
        {"group": "404 candidates present in the pinned listing", "count": sum(listed(c) for c in missing),
         "detail": "0 means the listing and the HTTP responses agree"},
        {"group": "retrieved candidates absent from the pinned listing", "count": sum(not listed(c) for c in found),
         "detail": ""},
        {"group": "retrieved candidates in the folder the first-digit rule predicts", "count": sum(folder_ok(c) for c in found),
         "detail": f"of {len(found)}"},
    ]

    tag_trains = {t["n"] for t in json.loads(gzip.decompress((RAW / "tag_2026" / "tag2026.json.gz").read_bytes()))["trains"]}
    rg_records = json.loads((RAW / "railgrid_2026_12" / "train-running-days.json").read_text(encoding="utf-8"))["records"]
    rg_active = {k for k, v in rg_records.items() if v.get("train_status") == "ACTIVE"}
    rg_historical = {k for k, v in rg_records.items() if v.get("train_status") == "HISTORICAL"}
    with zipfile.ZipFile(RAW / "ntes_gtfs_2026_08" / "gtfs.zip") as z:
        gtfs_trips = set(pd.read_csv(z.open("trips.txt"), dtype=str, usecols=["trip_id"]).trip_id)
    for label, group in (("404 candidates", missing), ("retrieved candidates", found)):
        s = set(group)
        rows += [
            {"group": f"{label}: ACTIVE in RailGrid 2026-12", "count": len(s & rg_active), "detail": f"of {len(s)}"},
            {"group": f"{label}: HISTORICAL in RailGrid 2026-12", "count": len(s & rg_historical), "detail": f"of {len(s)}"},
            {"group": f"{label}: in TAG 2026", "count": len(s & tag_trains), "detail": f"of {len(s)}"},
            {"group": f"{label}: a trip in GTFS 2026-08", "count": len(s & gtfs_trips), "detail": f"of {len(s)}"},
        ]
    rows.append({"group": "404 candidates in at least one of TAG 2026, GTFS 2026-08 or RailGrid ACTIVE",
                 "count": len(set(missing) & (tag_trains | gtfs_trips | rg_active)), "detail": f"of {len(missing)}"})

    out = pd.DataFrame(rows)
    METRICS.mkdir(parents=True, exist_ok=True)
    out.to_csv(METRICS / "yadav_retrieval.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
