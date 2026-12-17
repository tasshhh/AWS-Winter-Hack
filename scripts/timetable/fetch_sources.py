"""Download pinned public timetable and observed-run sources into data/timetable/raw.

Every URL is pinned to an immutable revision where the host allows it. Each file is
recorded in data/timetable/source_manifest.json with its SHA-256 and retrieval time.
Existing files are reused unless --refresh is given.

    py scripts/timetable/fetch_sources.py            # all sources
    py scripts/timetable/fetch_sources.py pjay_curr  # one source
"""
from __future__ import annotations

import argparse
from datetime import date, timedelta

import requests

from common import RAW, http_download, load_manifest, save_manifest, sha256_file

DATAMEET_REV = "e0c538a1e41ae5eace454d2818902e1065608e16"
NEO_NTES_CACHE_REV = "e163cec65e68851a8053be647fdf720258ffc873"   # NTES cache, "Update data to 9 Nov" 2025
NEO_GTFS_2026_REV = "b340b7048e99c18330ad333e8210d61161ac7a43"    # "Update GTFS August 2026"
TAG_PARSE_REV = "d08724fbbdd128d661fd4c0e0c4fa8f2da1d3793"        # railways-mcp tag2026.json.gz
RAILGRID_REV = "52a1dba64e392fcf7f55eb14fb82fe6b643c7ddd"
PJAY_REV = "6a0c261774b710db3fe2287701ccfce67466f54f"
YADAV_REV = "d131017ee61b65681a1908025b93813169e8fb8f"


def _days(start: date, end: date):
    d = start
    while d <= end:
        yield d
        d += timedelta(days=1)


def _pjay(config: str, start: date, end: date):
    base = f"https://huggingface.co/datasets/pjay-in/indian-railways-delays/resolve/{PJAY_REV}/"
    for d in _days(start, end):
        path = f"{config}/{d:%Y/%m}/{d:%Y-%m-%d}.parquet"
        yield base + path, f"{d:%Y-%m-%d}.parquet"


SOURCES = {
    "datameet_2016": [
        (f"https://raw.githubusercontent.com/datameet/railways/{DATAMEET_REV}/schedules.json", "schedules.json"),
        (f"https://raw.githubusercontent.com/datameet/railways/{DATAMEET_REV}/README.md", "README.md"),
    ],
    # data.gov.in resource "Indian Railways Time Table for trains available for reservation as on 01.11.2017".
    "ogd_2017": [
        ("https://data.gov.in/sites/default/files/dataurl10012018/Train_details_22122017.csv", "Train_details_22122017.csv"),
    ],
    "ntes_cache_2025_11": [
        (f"https://codeload.github.com/Neo2308/indianrailways-gtfs/tar.gz/{NEO_NTES_CACHE_REV}", "indianrailways-gtfs.tar.gz"),
    ],
    "ntes_gtfs_2026_08": [
        (f"https://raw.githubusercontent.com/Neo2308/indianrailways-gtfs/{NEO_GTFS_2026_REV}/gtfs/gtfs.zip", "gtfs.zip"),
    ],
    "tag_2026": [
        (f"https://raw.githubusercontent.com/shubhamyadav8901/railways-mcp/{TAG_PARSE_REV}/data/tag2026.json.gz", "tag2026.json.gz"),
        (f"https://raw.githubusercontent.com/shubhamyadav8901/railways-mcp/{TAG_PARSE_REV}/scripts/tag/excluded_trains.csv", "excluded_trains.csv"),
        (f"https://raw.githubusercontent.com/shubhamyadav8901/railways-mcp/{TAG_PARSE_REV}/scripts/tag/README.md", "README.md"),
    ],
    "railgrid_2026_12": [
        (f"https://raw.githubusercontent.com/134shubhamyadav/railgrid-india/{RAILGRID_REV}/data/processed/routes.json.gz", "routes.json.gz"),
        (f"https://raw.githubusercontent.com/134shubhamyadav/railgrid-india/{RAILGRID_REV}/datasets/running-days/train-running-days.json", "train-running-days.json"),
        (f"https://raw.githubusercontent.com/134shubhamyadav/railgrid-india/{RAILGRID_REV}/datasets/data-sources.json", "data-sources.json"),
    ],
    # Completion-day files. Runs touching a station on day D finish on D or later.
    "pjay_hist": list(_pjay("2025-02-08_2026-02-07", date(2025, 12, 1), date(2026, 2, 7))),
    "pjay_curr": list(_pjay("data", date(2026, 12, 1), date(2026, 12, 16))),
    "pjay_readme": [
        (f"https://huggingface.co/datasets/pjay-in/indian-railways-delays/resolve/{PJAY_REV}/README.md", "README.md"),
    ],
    "yadav_readme": [
        (f"https://huggingface.co/datasets/yadavsaurabh/indian-railways-runs/resolve/{YADAV_REV}/README.md", "README.md"),
    ],
}


def fetch(name: str, refresh: bool, session: requests.Session, manifest: dict) -> None:
    for url, fname in SOURCES[name]:
        dest = RAW / name / fname
        key = dest.relative_to(RAW.parent).as_posix()
        if dest.exists() and not refresh and key in manifest["files"]:
            if manifest["files"][key].get("sha256") != sha256_file(dest):
                raise SystemExit(f"{key}: checksum differs from manifest; rerun with --refresh")
            continue
        info = http_download(url, dest, session)
        info["source"] = name
        manifest["files"][key] = info
        print(f"{key}: HTTP {info['http_status']} {info.get('bytes', 0):,} bytes", flush=True)
        save_manifest(manifest)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sources", nargs="*", help=", ".join(SOURCES))
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    unknown = set(args.sources) - set(SOURCES)
    if unknown:
        ap.error(f"unknown source(s): {', '.join(sorted(unknown))}")
    manifest = load_manifest()
    session = requests.Session()
    for name in args.sources or SOURCES:
        fetch(name, args.refresh, session, manifest)
    save_manifest(manifest)


if __name__ == "__main__":
    main()
