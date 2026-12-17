"""Per-file retrieval evidence for the yadavsaurabh candidates, and checksum verification of all inputs.

    py scripts/timetable/retrieval_evidence.py

Run import_review.py first. Writes:

metrics/retrieval_evidence.csv  one row per candidate train number (1,554): the path requested, whether
    the pinned revision's listing contains it, this pipeline's original response (HTTP status, bytes,
    SHA-256, rows kept, time) and the independent rerun's response for the same file. The two
    retrievals are compared field by field. An empty independent field means that run did not request
    the file (it requested only listed files). No cause is stated for absent files.
metrics/input_checksums.csv  every input the independent run hashed, recomputed here. raw/ inputs are
    also checked against source_manifest.json.
"""
from __future__ import annotations

import json

import pandas as pd

from common import DATA, LOCAL_MASTER, LOCAL_V1_ROWS, METRICS, RAW, REVIEW_IMPORT, load_manifest, sha256_file

REVIEW_METRICS = REVIEW_IMPORT / "data" / "timetable" / "metrics"


def evidence() -> pd.DataFrame:
    meta = json.loads((RAW / "yadav_runs" / "files.json").read_text(encoding="utf-8"))
    listing = json.loads((RAW / "yadav_runs" / "tree_listing.json").read_text(encoding="utf-8"))
    listed = {f"trains/{n}" for n in listing["trains"]} | {f"trains_1/{n}" for n in listing["trains_1"]}
    by_number = {p.split("/")[1][:-4]: p for p in listed if p.endswith(".csv")}
    rows = []
    for no, info in sorted(meta["files"].items()):
        path = ("trains/" if no[0] in "01234" else "trains_1/") + no + ".csv"
        rows.append({
            "train_no": no, "requested_path": path,
            "listing_status": "present" if path in listed else "other_path" if no in by_number else "absent",
            "revision": meta["revision"],
            "http_status": info.get("http_status"), "bytes": info.get("bytes"), "sha256": info.get("sha256"),
            "rows_total": info.get("rows_total"), "rows_kept": info.get("rows_kept"),
            "retrieved_at_utc": info.get("retrieved_at_utc"),
        })
    d = pd.DataFrame(rows)
    r = pd.read_csv(REVIEW_METRICS / "retrieval_evidence.csv", dtype=str).rename(columns={
        "index_status": "independent_listing_status", "recheck_http": "independent_http_status",
        "bytes": "independent_bytes", "kept": "independent_rows_kept", "sha256": "independent_sha256",
        "retrieved_at_utc": "independent_retrieved_at_utc"})
    d = d.merge(r, on="train_no", how="outer", indicator="in_both", validate="1:1")
    for c in ("http_status", "bytes", "rows_total", "rows_kept", "independent_http_status", "independent_bytes",
              "independent_rows_kept"):
        d[c] = pd.to_numeric(d[c], errors="coerce").astype("Int64")
    both = d.independent_http_status.notna()
    d["listing_agrees"] = d.listing_status == d.independent_listing_status
    d["sha256_agrees"] = pd.array([None] * len(d), dtype="boolean")
    d.loc[both, "sha256_agrees"] = (d.sha256 == d.independent_sha256)[both]
    d["bytes_agree"] = pd.array([None] * len(d), dtype="boolean")
    d.loc[both, "bytes_agree"] = (d.bytes == d.independent_bytes)[both]
    d["rows_kept_agree"] = pd.array([None] * len(d), dtype="boolean")
    d.loc[both, "rows_kept_agree"] = (d.rows_kept == d.independent_rows_kept)[both]
    d["in_both"] = d.in_both.astype(str)
    return d


def input_checksums() -> pd.DataFrame:
    manifest = load_manifest()["files"]
    inputs = pd.read_csv(REVIEW_IMPORT / "inputs.csv", dtype=str)
    named = {"schedule.parquet": LOCAL_MASTER / "schedule.parquet", "a.parquet": LOCAL_V1_ROWS,
             # The independent run's revision API response; this pipeline keeps tree_listing.json instead.
             "yadav_index.json": None}
    rows = []
    for rec in inputs.itertuples():
        path = named[rec.input] if rec.input in named else RAW / rec.input
        exists = path is not None and path.is_file()
        digest = sha256_file(path) if exists else None
        m = manifest.get(f"raw/{rec.input}")
        rows.append({
            "input": rec.input, "path": None if path is None else str(path.relative_to(DATA) if path.is_relative_to(DATA) else path),
            "present_here": exists, "bytes_here": path.stat().st_size if exists else None, "sha256_here": digest,
            "independent_bytes": int(rec.bytes), "independent_sha256": rec.sha256,
            "matches_independent": None if digest is None else digest == rec.sha256,
            "manifest_sha256": m["sha256"] if m else None,
            "matches_manifest": None if not m or digest is None else digest == m["sha256"],
        })
    return pd.DataFrame(rows)


def main() -> None:
    METRICS.mkdir(parents=True, exist_ok=True)
    e = evidence()
    e.to_csv(METRICS / "retrieval_evidence.csv", index=False)
    c = input_checksums()
    c.to_csv(METRICS / "input_checksums.csv", index=False)
    both = e[e.independent_http_status.notna()]
    print(f"candidates {len(e)}; listing {e.listing_status.value_counts().to_dict()}; "
          f"listing agrees {int(e.listing_agrees.sum())}; requested by both {len(both)}; "
          f"sha256 agrees {int(both.sha256_agrees.sum())}; bytes agree {int(both.bytes_agree.sum())}; "
          f"rows kept agree {int(both.rows_kept_agree.sum())}")
    print(f"inputs {len(c)}; present {int(c.present_here.sum())}; match independent "
          f"{int(c.matches_independent.fillna(False).sum())}; match manifest {int(c.matches_manifest.fillna(False).sum())}")


if __name__ == "__main__":
    main()
