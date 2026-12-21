# Fog Mode | Timetable correction report
17 December 2026 • Historical source audit • Five-station measurements, national reference archive

## Scope and archive provenance
This report preserves the 17 December 2026 five-station timetable reconciliation audit (originally produced in an external `timetable_review` package alongside a separate acquisition worktree). Its findings on origin handling, halt classification, and Yadav file retrieval remain valid historical evidence.

For the current tracked timetable scripts and workflow in this repository, see [docs/timetable/README.md](README.md) and [docs/timetable/ntes_archive.md](ntes_archive.md). The expected local path for the archived November 2025 NTES tarball is:

    data\timetable\raw\ntes_cache_2025_11\indianrailways-gtfs.tar.gz

To install or verify that archive using the tracked script in this repository, run `py scripts/timetable/ntes_archive.py --install-from "<path>"` and `py scripts/timetable/ntes_archive.py --verify` from the repository root.

## Archive identity and structure
[Neo2308/indianrailways-gtfs revision](https://github.com/Neo2308/indianrailways-gtfs/commit/e163cec65e68851a8053be647fdf720258ffc873) • [original GitHub archive](https://codeload.github.com/Neo2308/indianrailways-gtfs/tar.gz/e163cec65e68851a8053be647fdf720258ffc873)

The revision was committed 29 November 2025 UTC. Its title describes data updated to 9 November. Treat that as the publisher's snapshot label. It does not establish the capture time of each train. This is a third-party cache derived from NTES. No completeness guarantee or permission for public redistribution was established.

    Revision  e163cec65e68851a8053be647fdf720258ffc873
    Bytes     48894747
    SHA-256   db3537e78010d13ea445655f795102c9216d5322a1b368267ccd00e9424426d3
    Member    indianrailways-gtfs-e163cec65e68851a8053be647fdf720258ffc873/cache-data/12004.json

The archive is byte-for-byte unfiltered. Excluding search responses, the scan found 10,509 train JSON members, 5 without a usable profile, 10,504 usable profiles, 10,503 nonempty public timetables (204,586 rows) and 4,099 nonempty working timetables (550,813 rows). Keep train numbers as strings. Read pd.trainServiceProfile and use its trainNo, daysOfRunFromSourceNumeric, validFrom and validTo. The two schedule arrays are vTrainServiceSchedulePTT and vTrainServiceScheduleWTT. Use snapshot.profiles(path) to stream raw dictionaries without extracting files.

PTT records include station, serialNumber, sameStationRepeatSeq, srNoWTT, zone, division, distanceFromSource, arrival and departure day counts and HHMM times. WTT records include station, serialNumber, kms, WTT_STA and WTT_STD. Do not flatten away repeated visits. Prefer the PTT occurrence for a bookable halt. An absent WTT is unknown. For 12004 the nine PTT points are NDLS, GZB, ALJN, TDL, ETW, PHD, CNB, ON and LJN. Of 80 WTT points, CPB (11:44) and AMS (12:29) are working-only equal-clock points. Neither is a public stop in this snapshot. Preserve the NDLS departure at 06:10 as scheduled only.

## Changes and evidence
The comparison covers station dates 1 December 2025 through 31 January 2026 in IST. The first two columns count unique train numbers with a station occurrence, not distinct trains per day. The remaining columns show exact scheduled-time agreement between the pinned NTES-derived snapshot and Yadav records, with matched event counts.

| Station | Local before | Local after | Snapshot | Arrivals | Departures |
|---|---:|---:|---:|---:|---:|
| NDLS | 31 | 49 | 327 | 96.08% (8,168) | 99.79% (8,289) |
| GZB | 39 | 39 | 437 | 96.76% (8,454) | 98.20% (8,379) |
| UMB | 33 | 35 | 276 | 98.19% (7,948) | 97.67% (7,863) |
| LDH | 26 | 26 | 236 | 95.29% (5,393) | 95.81% (5,443) |
| LKO | 43 | 57 | 298 | 93.59% (5,506) | 94.77% (5,450) |

**Origins.** First or last retained NR station can be an intermediate halt. Match the supplied local schedule against out/a.parquet by train, origin day, code and scheduled time. Use sequence 0 to establish an origin and positive sequence for known non-origins. Count origin and unresolved timestamp-only entries as presence, without assigning a direction. All local departures remain unavailable. Without the role reference file local events are presence only. The previous count excluded 18, 2 and 14 train numbers at NDLS, UMB and LKO respectively. These are 34 station/train combinations, not necessarily 34 distinct trains.

**Halt classification.** Public schedule membership supports a scheduled halt. An explicit pass flag supports a pass. A WTT-only positive dwell is a technical-stop candidate. Equal clocks at a WTT-only point produce a separate working-point count requiring further evidence. Blank working times remain unresolved. Ambiguous Yadav intermediate calls with equal clocks or missing sequence are excluded from through movements. Working-only points per day are 0.15, 71.32, 2.29, 6.37 and 0 in the table's order. No direct pass flags are available at these stations in the rechecked extract. Yadav GZB previously counted 7.47 through movements per day. It now counts zero explicit passes. This does not imply zero traffic passing GZB. Technical calls have arrival/departure movements but are excluded from public time agreement. Raw field, dwell and classification audits cover all supplied entries. Only dated counts and agreement use operating windows.

**Agreement.** The earlier modal figure used one time per train, including entries outside validity. At GZB it was 89.8% for the NTES–Yadav comparison. New rates compare separate arrival and departure events on the same source run date, same station date, train, code and direction. Running days and validity apply on the origin day. Ambiguous repeated events are excluded. Missing comparison data remains blank. The methods have different denominators. Date filtering does not repair stale service calendars. A status like cancelled can retain a scheduled time. No figures here measure actual running performance.

## Why 500 files were absent
Rebuilt the original union of 1,554 five-digit candidates using all 84 pinned Pjay daily files, NTES snapshot, August GTFS, TAG and RailGrid. Checked the complete [Yadav revision index](https://huggingface.co/api/datasets/yadavsaurabh/indian-railways-runs/revision/d131017ee61b65681a1908025b93813169e8fb8f). Of 12,935 indexed CSVs, 1,054 matched requested paths, none matched only another path, and 500 numbers had no CSV. Of the absent numbers, 310 start with zero. This does not identify their service type or explain publisher omissions.

All 1,054 listed files returned HTTP 200 on this rerun, totalling 2,472,567,092 bytes. The filter retained 52,619 station records from 895 files. The other 159 downloaded successfully but contributed no rows to the five-station and origin-date filter. Original per-request logs from the user's machine were unavailable. Empty HTTP cells for absent files mean not requested in this rerun. Per-number evidence and hashes are in data/timetable/metrics/retrieval_evidence.csv. The original fetch_one only returned a failed entry for HTTP 404, with other persistent HTTP failures raising exceptions. The exact original server responses cannot be independently certified.

## Limits
The 2025 snapshot precedes the winter window. Temporary diversions, service changes and fog cancellations may be absent. WTT-only equal times cannot establish physical pass-through or platform occupation. Public station matching in the five-station normalizer still uses station codes when excluding WTT duplicates, so check repeated visits against raw sequence numbers in route reconstruction. The candidate selection uses multiple years and is suitable for this source audit only. No 2026 feed should define what was known in December 2025. Historical profiles may not represent complete passenger or freight traffic. Missing values are unknown. LKO and LJN remain separate.

## Historical external-package reproduction notes
The commands below are preserved as **external-package instructions** from the original standalone `timetable_review` bundle; `check_archive.py`, `snapshot.py`, `reconcile.py`, and `scripts/timetable/finalize.py` are not present in this repository (and the weather `finalize.py` scripts under `data/weather/` are unrelated). For the current tracked timetable pipeline (`fetch_sources.py`, `fetch_observed_runs.py`, `ntes_archive.py`, `normalize.py`, `compute_metrics.py`, `report.py`), follow [docs/timetable/README.md](README.md).

In the original isolated `timetable_review` bundle, an independent recheck used the sibling `data/master/data/schedule.parquet` and `data/out/a.parquet` (overridable via `TIMETABLE_LOCAL_MASTER_DIR`), verified `inputs.csv` checksums (especially the unversioned 2017 `Train_details_22122017.csv`), and ran:

    # Historical commands from the external timetable_review package (absent scripts noted above):
    py -m pip install pandas==2.2.3 numpy requests pyarrow
    py scripts/timetable/fetch_sources.py
    py scripts/timetable/reconcile.py --collect
    py scripts/timetable/normalize.py
    py scripts/timetable/compute_metrics.py
    py scripts/timetable/report.py
    py scripts/timetable/finalize.py
    py -B -m unittest discover -s scripts/timetable/tests -v

For local review in that package, the test command used included outputs without downloading data, and `snapshot.py` read national profiles. Normalized metric outputs intentionally remain five-station scoped. The package excludes downloaded raw sources and station-level extracts. Inputs and archive are preserved separately. No V2 routines, congestion features or modelling steps are part of this work.
