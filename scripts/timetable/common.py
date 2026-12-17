"""Shared constants and helpers for the station timetable investigation."""
from __future__ import annotations

import hashlib
import json
import os
import time
from datetime import date, datetime, timezone
from pathlib import Path

import requests
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "timetable"
RAW = DATA / "raw"
NORM = DATA / "normalized"
METRICS = DATA / "metrics"
MANIFEST = DATA / "source_manifest.json"

# The existing project inputs are read-only. They are not tracked in git, so the
# directory can be overridden when running from a worktree.
LOCAL_MASTER = Path(os.environ.get("TIMETABLE_LOCAL_MASTER_DIR", ROOT / "data" / "master" / "data"))
# V1 row-level output (same provenance as schedule.parquet, with scheduled departures). Optional and
# read-only: used only to test equal scheduled times for the inferred-pass rule and to cross-check origins.
LOCAL_V1_ROWS = Path(os.environ.get("TIMETABLE_LOCAL_V1_ROWS", LOCAL_MASTER.parents[1] / "out" / "a.parquet"))
# Frozen copy of the independent implementation's evidence (see import_review.py).
REVIEW_IMPORT = DATA / "independent_review"

STATIONS = ("NDLS", "GZB", "UMB", "LDH", "LKO")
WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
USER_AGENT = "AWS-Winter-Hack timetable research (read-only; contact repo owner)"

# Timetable classes requested by the brief. They are never merged.
CLASS_HIST = "1-historical-published"      # published timetable applicable to Dec 2025 - Jan 2026
CLASS_CURR = "2-current-published"         # published timetable applicable to Dec 2026
CLASS_OBS = "3-inferred-from-observations"  # reconstructed from observed runs
CLASS_REF = "0-reference-out-of-period"     # published, but for an unrelated period
CLASS_LOCAL = "local-existing-dataset"

# What a source states about a point. Only CONFIRMED_HALT is a public passenger halt.
CONFIRMED_HALT = "confirmed_halt"            # the source flags a public halt
LISTED_UNFLAGGED = "listed_unflagged"        # listed in the source, with no halt or pass flag
TECHNICAL_STOP = "technical_stop"            # working-timetable point with a positive stop duration, no public halt
CONFIRMED_PASS = "confirmed_pass_through"    # the source flags a non-halt point
# Intermediate point with equal scheduled arrival and departure that appears in the NTES working
# timetable (WTT) and is absent from the same train's available public timetable (PTT). Kept apart
# from confirmed passes and from passenger halts; it produces no arrival or departure.
INFERRED_PASS = "inferred_pass"
AMBIGUOUS_PASS = "ambiguous_passing_point"   # equal times, no halt evidence, and the inferred-pass rule cannot be applied
AMBIGUOUS_NO_TIME = "ambiguous_no_time"      # working-timetable point with fewer than two usable times
UNASSIGNED = "unassigned_role"               # local single-call run: the role of the call cannot be inferred
STOP_STATUSES = (CONFIRMED_HALT, LISTED_UNFLAGGED, TECHNICAL_STOP, CONFIRMED_PASS, INFERRED_PASS,
                 AMBIGUOUS_PASS, AMBIGUOUS_NO_TIME, UNASSIGNED)
# Statuses that produce arrival and departure movements. A listed, unflagged point counts as a call
# because the source lists the train there; this is an assumption and is reported separately.
CALL_STATUSES = (CONFIRMED_HALT, LISTED_UNFLAGGED, TECHNICAL_STOP)

# Unfiltered NTES archive extracted for the V2 pipeline (see ntes_archive.py).
NTES_DIR = DATA / "ntes_2025_11"
NTES_ARCHIVE = RAW / "ntes_cache_2025_11" / "indianrailways-gtfs.tar.gz"
NTES_REVISION = "e163cec65e68851a8053be647fdf720258ffc873"
NTES_SHA256 = "db3537e78010d13ea445655f795102c9216d5322a1b368267ccd00e9424426d3"

PERIOD_HIST = (date(2025, 12, 1), date(2026, 1, 31))
PERIOD_CURR = (date(2026, 12, 1), date(2026, 12, 31))
# Observations for December 2026 end with the newest completed runs in the pinned
# pjay-in revision (files up to 2026-12-16). Later station dates are incomplete.
PERIOD_CURR_OBSERVED = (date(2026, 12, 1), date(2026, 12, 13))

NORM_DIR = NORM
TIMETABLES = DATA / "station_timetables"

# kind: "published" timetables are expanded to dates from running days and validity;
# "observed" sources already have one row per run and origin date.
SOURCE_META = {
    "ntes_2025_11": dict(
        timetable_class=CLASS_HIST, kind="published", period=PERIOD_HIST, as_of="2025-11-09",
        label="NTES train schedules (UMANG/CRIS API cache in Neo2308/indianrailways-gtfs e163cec)"),
    "ntes_gtfs_2026_08": dict(
        timetable_class=CLASS_CURR, kind="published", period=PERIOD_CURR, as_of="2026-08-30",
        label="GTFS generated from NTES (Neo2308/indianrailways-gtfs b340b70)"),
    "tag_2026": dict(
        timetable_class=CLASS_CURR, kind="published", period=PERIOD_CURR, as_of="2026-01",
        label="Trains at a Glance 2026, parsed by shubhamyadav8901/railways-mcp d08724f"),
    "railgrid_2026_12": dict(
        timetable_class=CLASS_CURR, kind="published", period=PERIOD_CURR, as_of="2026-11-25",
        label="RailGrid India eRail scrape (134shubhamyadav/railgrid-india 52a1dba)"),
    "pjay_hist": dict(
        timetable_class=CLASS_OBS, kind="observed", period=PERIOD_HIST, as_of=None,
        label="pjay-in/indian-railways-delays config 2025-02-08_2026-02-07 (Kaggle rxydenxd)"),
    "yadav_runs": dict(
        timetable_class=CLASS_OBS, kind="observed", period=PERIOD_HIST, as_of=None,
        label="yadavsaurabh/indian-railways-runs d131017 (whereismytrain.in cache)"),
    "pjay_curr": dict(
        timetable_class=CLASS_OBS, kind="observed", period=PERIOD_CURR_OBSERVED, as_of=None,
        label="pjay-in/indian-railways-delays config 2026-10-10_ (NTES, collected after each run)"),
    "datameet_2016": dict(
        timetable_class=CLASS_REF, kind="published", period=None, as_of="2016",
        label="datameet/railways schedules.json e0c538a"),
    "ogd_2017": dict(
        timetable_class=CLASS_REF, kind="published", period=None, as_of="2017-11-01",
        label="data.gov.in timetable of reservable trains as on 01.11.2017"),
    "local_schedule": dict(
        timetable_class=CLASS_LOCAL, kind="observed", period=PERIOD_HIST, as_of=None,
        label="data/master/data/schedule.parquet (existing project input, read-only)"),
}


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_manifest() -> dict:
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text(encoding="utf-8"))
    return {"generated_by": "scripts/timetable/fetch_sources.py", "files": {}}


def save_manifest(manifest: dict) -> None:
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    manifest["files"] = dict(sorted(manifest["files"].items()))
    MANIFEST.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def http_download(url: str, dest: Path, session: requests.Session | None = None,
                  retries: int = 5, timeout: int = 180) -> dict:
    """Stream url to dest and return provenance. A 404 is returned, not raised."""
    session = session or requests.Session()
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    for attempt in range(retries):
        try:
            with session.get(url, headers={"User-Agent": USER_AGENT}, stream=True, timeout=timeout) as r:
                if r.status_code == 404:
                    return {"url": url, "http_status": 404, "retrieved_at_utc": now_utc()}
                if r.status_code in (429, 500, 502, 503, 504):
                    raise requests.HTTPError(f"HTTP {r.status_code}", response=r)
                r.raise_for_status()
                h = hashlib.sha256()
                n = 0
                with open(tmp, "wb") as f:
                    # iter_content removes any Content-Encoding, so the hash is of the decoded body.
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                        h.update(chunk)
                        n += len(chunk)
                tmp.replace(dest)
                return {
                    "url": url,
                    # Redirect targets can carry expiring signed query strings; keep the path only.
                    "final_url": r.url.split("?")[0] if r.url != url else None,
                    "http_status": r.status_code,
                    "bytes": n,
                    "sha256": h.hexdigest(),
                    "etag": r.headers.get("ETag"),
                    "last_modified": r.headers.get("Last-Modified"),
                    "retrieved_at_utc": now_utc(),
                }
        except requests.RequestException:
            if attempt == retries - 1:
                raise
            time.sleep(min(60, 3 * 2 ** attempt))
    raise RuntimeError("unreachable")


def clock_to_min(value) -> int | None:
    """Parse HH:MM, HH:MM:SS or HH.MM into minutes. Hours >= 24 are kept (GTFS)."""
    if value is None:
        return None
    s = str(value).strip()
    if s in {"", "None", "none", "nan", "NaN", "NaT", "--", "-", "NA", "<NA>"}:
        return None
    s = s.replace(".", ":")
    parts = s.split(":")
    if len(parts) < 2 or not parts[0].isdigit() or not parts[1].isdigit():
        return None
    h, m = int(parts[0]), int(parts[1])
    if m > 59:
        return None
    return h * 60 + m


def min_to_clock(minutes) -> str | None:
    if minutes is None or minutes != minutes:
        return None
    m = int(minutes) % 1440
    return f"{m // 60:02d}:{m % 60:02d}"


def days_to_mask(days) -> str | None:
    """Convert DAILY, 'MON,TUE', ['MON', ...] or a 7-digit string to a Monday-first mask."""
    if days is None:
        return None
    if isinstance(days, str):
        s = days.strip().upper()
        if not s:
            return None
        if len(s) == 7 and set(s) <= {"0", "1"}:
            return s
        if s == "DAILY":
            return "1111111"
        days = [d for d in s.replace(" ", "").split(",") if d]
    names = [d[:3].upper() for d in days]
    if not names:
        return None
    idx = {w.upper(): i for i, w in enumerate(WEEKDAYS)}
    if any(n not in idx for n in names):
        return None
    bits = ["0"] * 7
    for n in names:
        bits[idx[n]] = "1"
    return "".join(bits)


def shift_mask(mask: str | None, offset_days) -> str | None:
    """Weekdays at a station reached offset_days after an origin running on mask."""
    if mask is None or offset_days is None or offset_days != offset_days:
        return None
    k = int(offset_days) % 7
    return "".join(mask[(d - k) % 7] for d in range(7))


def mask_count(mask: str | None) -> int | None:
    return None if mask is None else mask.count("1")


def rollover(clocks) -> list[int | None]:
    """Offsets for clock minutes in route order, adding a day whenever time goes back."""
    out: list[int | None] = []
    day, prev = 0, None
    for c in clocks:
        if c is None:
            out.append(None)
            continue
        v = c + day * 1440
        while prev is not None and v < prev:
            day += 1
            v += 1440
        out.append(v)
        prev = v
    return out


def circular_gap(a, b):
    """Vectorised circular_diff over arrays of clock minutes (0-1439)."""
    d = np.abs(np.asarray(a, dtype=int) - np.asarray(b, dtype=int)) % 1440
    return np.minimum(d, 1440 - d)


def write_parquet(df, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
