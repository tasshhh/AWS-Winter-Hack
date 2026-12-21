# Station timetable sources: NDLS, GZB, UMB, LDH, LKO

> **Scope note.** This document records an early five-station timetable source comparison (`NDLS`, `GZB`, `UMB`, `LDH`, `LKO`) against the early 131-train local schedule extract (`data/master/data/schedule.parquet`). Its `8.6%`–`23.5%` overlap figures measure that early local extract and do not describe current live train-lookup coverage (`POST /api/v1/trains/lookup`) or H4 model eligibility; see [backend/docs/FRONTEND_INTEGRATION.md](../../backend/docs/FRONTEND_INTEGRATION.md) and [docs/research-history.md](../research-history.md).

## Why

`data/master/data/schedule.parquet` holds 131 trains that call at these five stations, selected
for the delay model. Each complete source lists about 2 to 11 times as many trains at a station. For
the complete sources, the local file contains **8.6 % to 23.5 %** of the trains at each station
(`metrics/train_overlap.csv`; defined below). `pjay_hist` reaches 29 to 43 % only because it keeps
clean runs alone. The local file cannot estimate total station traffic.

## Terms

- **Share of trains (local coverage).** For one source and station: the distinct trains that call
  at that station in the period, and the share of them that also appear in `schedule.parquet`.
  It measures how many trains the local file represents, not how many train movements.
  Example: NTES 2025-11 at NDLS has 327 trains, of which 49 (15.0 %) are in the local file.
- **Stop status.** Every listed point gets one status (`scripts/timetable/common.py`):
  - *confirmed halt*: a public stop. Origins and terminals always count. NTES `pttStoppage` ≠ 0,
    Yadav `halts_here` = 1, RailGrid halt present, GTFS pickup or drop-off type 0.
  - *confirmed pass-through*: the source flags a non-halt (Yadav `halts_here` = 0, NTES `pttStoppage` = 0).
  - *inferred pass*: an intermediate point whose scheduled arrival and departure are identical, that
    appears in the train's NTES working timetable (WTT), and is absent from its available public timetable
    (PTT). Origins and destinations are excluded. Kept apart from confirmed passes and from halts; it is
    not counted as a movement. Applied to the Dec 2025 – Jan 2026 sources (NTES 2025-11, Yadav, pjay_hist,
    local), the only period with a matching WTT.
  - *technical stop*: working-timetable point, not a public stop, with distinct arrival and departure.
  - *ambiguous passing point*: equal times and absent from the PTT, but the WTT cannot confirm a pass
    (the train has no WTT). Counted as neither a halt nor a pass.
  - *ambiguous no time*: fewer than two usable times.
  - *listed, unflagged*: listed with no halt or pass flag (local, TAG, pjay, OGD). Counted as calls, an assumption.
  - *unassigned role*: a single-call local run away from its NTES origin and terminal.
- **Pass-through train.** A train a source flags as passing a station without a public halt. It
  occupies the track but takes no passengers. No source flags a confirmed pass-through at these five
  stations. Inferred passes are reported separately. A zero dwell at a PTT-listed halt stays a halt.

## Corrections (first pass)

1. **Origin undercounting.** The local file stores one scheduled timestamp per call and no departure, so
   origins dropped out of event counts. A run's timestamp at its NTES route origin is now its scheduled
   departure.
   Against the NTES archive, all 1,318 five-station origin timestamps match NTES departure times exactly;
   across all stations 95.1 % match exactly (99.3 % within 5 minutes). Every run containing its NTES origin
   starts there (4,240 of 4,240). The 2,654 runs (38.5 %) that do not contain their origin in the file
   start elsewhere; their first timestamp stays an arrival. Local NDLS trains in period rise from 31 to 49.
   GZB and LDH still have no local departures: no local train has its NTES origin at either station.
   See `metrics/local_origin_check.csv`.
2. **Pass-through.** Equal arrival and departure no longer means pass-through. Before, the NTES working
   timetable gave 175 GZB pass-throughs, all of them equal-time points with no halt flag. After
   consolidation they are inferred passes (176 rows; 175 GZB, 16 LDH, 4 UMB, 1 NDLS trains), not confirmed
   passes. Three non-public points with distinct times are technical stops (UMB 1, LKO 2). No source has a
   confirmed pass-through at these stations.
3. **Agreement.** Comparisons use only station dates both sources cover, and arrivals and departures are
   compared separately. Previously, modal times over all dates were compared, which mixed dates the
   sources did not share. The key is now train, journey origin date, station date, station code and event
   type (see Consolidation). Across 120 source-pair × station × event rows (114 with at least 20 matched
   events), arrivals match exactly in 87.8–100 % and departures in 76.7–100 %. The weakest are TAG
   departures at GZB against pjay 2026-12 (76.7 %) and RailGrid (77.5 %).
4. **Yadav retrieval.** 500 of 1,554 candidate files return HTTP 404. All 500 are absent from the pinned
   revision's file listing, and all 1,054 retrieved files are in it, so the listing and the HTTP responses
   agree. The reason the revision omits them is not documented, so none is stated here. 299 of the 500 are
   ACTIVE in RailGrid 2026-12 (`metrics/yadav_retrieval.csv`).
5. **NTES archive for V2.** The complete, unfiltered November 2025 archive is unpacked to
   `data/timetable/ntes_2025_11/` (11,543 files, all zones). See [ntes_archive.md](ntes_archive.md).

## Consolidation with the independent implementation

A second, independently corrected implementation (`data\timetable_review`)
was compared with this one and merged into this pipeline. Its 33 files were verified against its own
`SHA256SUMS` and copied unchanged to `data/timetable/independent_review/` (`import_review.py`); the source
folder was only read. This pipeline's metrics before consolidation are kept in
`data/timetable/metrics_pre_consolidation/`. Three-way comparisons are in
`metrics/consolidation_comparison.csv` and `metrics/consolidation_agreement.csv`.

| Topic | This pipeline (before) | Independent | Consolidated (decision) |
|---|---|---|---|
| Local origin | NTES route origin timestamp = scheduled departure | Origin from V1 `seq` 0; counted as presence, no departure | 1. NTES rule kept. Only scheduled times are used; actual times are never read. V1 `seq` 0 agrees on 4,240 of 4,240 origins (cross-check only). |
| Origin disagreements | Not flagged | Not reported | 2. 210 origin rows (7 trains, none at the five stations) whose local time differs from the NTES PTT departure are flagged; both values are kept in `metrics/local_origin_disagreements.csv`. |
| Equal-time WTT-only points | Ambiguous passing point | Working point | 3. Inferred pass: equal scheduled times, in the WTT, absent from the PTT, intermediate only. Separate status and event. |
| Yadav equal-time rows at GZB | Counted as halts | Excluded as unknown | 3. 464 rows meet the rule (inferred pass); 84 lack a WTT and are ambiguous. Equal times at PTT-listed stations remain halts. |
| Agreement key | train, station, station date | train, origin date, station, station date, event | 4. Independent key; arrivals and departures are separate rows; repeated visits excluded; all pairs with overlapping periods. |
| Retrieval evidence | Summary counts | Per-file HTTP, bytes, SHA-256 | 5. Per-file evidence for both retrievals (`metrics/retrieval_evidence.csv`); input checksums re-verified (`metrics/input_checksums.csv`). |
| NTES archive | Extracted, checksum checked | Verified install without overwrite | 7. Both: `ntes_archive.py --verify` re-hashes all 11,543 extracted files; `--install-from` never overwrites. |

Three further corrections came out of the comparison:

- **Period boundary.** A published entry was dated only by its arrival day, so a departure just after
  midnight on 1 Dec (from an arrival on 30 Nov) was dropped. Entries are now kept when either event falls
  in the period. Departures rise by at most 0.03 per day and movements by at most 0.04 per day in any
  source and station.
- **Local single-call runs.** 7 NDLS rows (trains 12001, 12397) are single-call runs at their NTES route
  terminal. They were unassigned; they are now terminal arrivals (+0.09 local NDLS arrivals per day). This
  matches the independent version.
- **Yadav blank-sequence rows.** The extract has 1,604 rows with a blank `seq` (GZB 1,236, NDLS 366,
  UMB 1, LKO 1). 130 of them (GZB, 5 trains) have the same four scheduled time fields as the sequenced row
  of the same run and station; only observation columns differ. They are flagged `blank_seq_echo` and
  counted once with that row. The other 1,474 have no sequenced row for their run and station and are
  flagged `blank_seq_no_sequenced_row` but kept. The local file's 170 GZB rows with a blank V1 sequence
  are flagged `v1_blank_seq`. See `metrics/review_flags.csv`.

The decisions changed these figures (average per day, Dec 2025 – Jan 2026):

| Source, station | Metric | Before | Independent | Consolidated |
|---|---|---:|---:|---:|
| NTES 2025-11, GZB | equal-time WTT points (now inferred passes) | 71.32 | 71.32 | 71.32 |
| NTES 2025-11, GZB | train calls | 202.47 | 273.79 | 202.47 |
| Yadav, GZB | arrivals / departures | 154.39 / 152.95 | 137.50 / 136.06 | 145.13 / 143.69 |
| Yadav, GZB | inferred passes | 0 | 0 | 6.35 |
| Yadav, NDLS | arrivals / departures | 139.00 / 140.16 | 133.85 / 135.26 | 139.00 / 140.18 |
| Local, NDLS | departures | 15.60 | 0 | 15.60 |
| Local, UMB / LKO | departures | 1.74 / 3.92 | 0 / 0 | 1.74 / 3.92 |
| Local, GZB | arrivals (inferred passes) | 25.50 (0) | 22.77 (0) | 23.84 (1.66) |

Remaining differences from the independent implementation, and why:

- NTES train calls at GZB, UMB and LDH: the independent version counted working points as calls; inferred
  passes are not calls.
- Yadav NDLS (+5.2 arrivals/day): the independent version excluded 329 blank-sequence rows (origin dates
  in Dec–Jan) and other ambiguous rows; here they have no sequenced row, are PTT-listed halts, and are kept
  and flagged.
- Yadav GZB (+7.6 arrivals/day): the independent version excluded every blank-sequence or equal-time
  intermediate row; here only inferred passes (464) and ambiguous rows (84) are excluded, and 488 GZB
  blank-sequence rows with distinct times stay as flagged halts.
- Local GZB (+1.07 arrivals/day): the independent version had no role for 170 blank-sequence rows; here 104
  are inferred passes and 66 remain arrivals (flagged).
- Local departures: decision 1.
- Agreement: 20 of 120 rows have more matched events than the independent version: local departures
  (decision 1), local GZB arrivals, and Yadav NDLS and GZB (the rows above). Exact-match shares differ by
  at most 0.0024.

## Timetable classes (never merged)

| Class | Meaning | Sources |
|---|---|---|
| 1 historical published | Timetable applicable to Dec 2025 – Jan 2026 | `ntes_2025_11` |
| 2 current published | Timetable applicable to Dec 2026 | `ntes_gtfs_2026_08`, `tag_2026`, `railgrid_2026_12` |
| 3 inferred from observations | Scheduled times seen on actual runs | `pjay_hist`, `yadav_runs` (Dec 2025 – Jan 2026); `pjay_curr` (1–13 Dec 2026) |
| 0 reference | Published, unrelated period | `datameet_2016`, `ogd_2017` |
| local | Existing project input | `local_schedule` |

Each source keeps its own `source` and `timetable_class` columns. Gaps in one source are never
filled from another. Cross-source comparisons (`time_agreement.csv`) are for validation only.

## Sources

See [sources.md](sources.md) for every source tried, including the ones that failed.

| Source | Class | What it is | As of | Halts | Pass-through | Running days | Licence |
|---|---|---|---|---|---|---|---|
| `ntes_2025_11` | 1 | NTES train profiles (public PTT and working WTT) cached from the UMANG/CRIS API, [Neo2308/indianrailways-gtfs@e163cec](https://github.com/Neo2308/indianrailways-gtfs/tree/e163cec65e68851a8053be647fdf720258ffc873) | 9 Nov 2025 | yes | no confirmed flags; inferred passes from the WTT (4,099 of 10,504 trains) | yes, plus validFrom/validTo | none stated |
| `ntes_gtfs_2026_08` | 2 | GTFS built from NTES, same repo @b340b70 | 30 Aug 2026 | yes | no | yes, with calendar windows | none stated |
| `tag_2026` | 2 | Trains at a Glance 2026 (Railway Board) parsed by [railways-mcp@d08724f](https://github.com/shubhamyadav8901/railways-mcp) | Jan 2026 edition | main halts only | no | yes (87 trains null) | Apache-2.0 (parser) |
| `railgrid_2026_12` | 2 | eRail scrape, [railgrid-india@52a1dba](https://github.com/134shubhamyadav/railgrid-india); ACTIVE trains only | 25 Nov 2026 | yes | no | yes | MIT code; eRail data "flagged for legal review" by its author |
| `pjay_hist` | 3 | [pjay-in/indian-railways-delays](https://huggingface.co/datasets/pjay-in/indian-railways-delays) config `2025-02-08_2026-02-07` (Kaggle rxydenxd) | runs | yes | no | observed | CC-BY-4.0 / MIT upstream |
| `yadav_runs` | 3 | [yadavsaurabh/indian-railways-runs](https://huggingface.co/datasets/yadavsaurabh/indian-railways-runs)@d131017 (whereismytrain.in cache) | runs | yes | `halts_here` = 1 on all five-station rows; none flagged | observed | GPL-3.0 |
| `pjay_curr` | 3 | pjay-in config `2026-10-10_` (NTES, collected after each run) | runs | yes | no | observed, incl. cancellations | CC-BY-4.0 |
| `datameet_2016` | 0 | [datameet/railways](https://github.com/datameet/railways) `schedules.json` | 2016 | mixed | indistinguishable | no | none stated |
| `ogd_2017` | 0 | data.gov.in "Train time table as on 01.11.2017" | Nov 2017 | yes | no | no | NDSAP/GODL |

Every file is pinned to a commit or dataset revision. URLs, SHA-256 and retrieval time are in
`data/timetable/source_manifest.json`.

## Results (trains with a call on a date in the period)

| Source | Class | NDLS | GZB | UMB | LDH | LKO |
|---|---|---|---|---|---|---|
| ntes_2025_11 | 1 | 327 | 437* | 276 | 236 | 298 |
| ntes_gtfs_2026_08 | 2 | 277 | 257 | 221 | 172 | 239 |
| tag_2026 | 2 | 208 | 86 | 193 | 163 | 149† |
| railgrid_2026_12 | 2 | 410 | 406 | 373 | 273 | 373 |
| pjay_hist | 3 | 168 | 111 | 115 | 91 | 133 |
| yadav_runs | 3 | 304 | 275 | 239 | 183 | 243 |
| pjay_curr | 3 | 334 | 300 | 295 | 233 | 292 |
| local_schedule | local | 49 | 39 | 35 | 26 | 57 |

\* includes 148 GZB trains whose only GZB entry in the period is an inferred pass (equal-time WTT point absent from the PTT; 175 trains over the whole archive). They occupy the line but are not counted as calls or movements.
† 82 more TAG trains print "Lucknow/ Lucknow Jn." and cannot be assigned to LKO or LJN; reported as `LKO/LJN?`.

Average distinct trains per day, average arrivals, departures and through movements, hourly
profiles, dwell, missing fields, duplicates, weekday spread and pass-through counts are in
[results.md](results.md) and `data/timetable/metrics/*.csv`.

## Findings

1. **Best source per class.**
   - Class 1: `ntes_2025_11` is the only published timetable found for Dec 2025 – Jan 2026 with
     every train, running days and validity dates. It was captured on 9 Nov 2025, before the
     period, so changes made in Dec 2025 – Jan 2026 (fog cancellations, new specials) are missing.
   - Class 2: no single source is complete. `ntes_gtfs_2026_08` is official-derived but three months
     old and misses winter specials. `railgrid_2026_12` is newer and larger but is a third-party
     scrape that may keep expired specials as ACTIVE. `tag_2026` omits about 46 % of halts (GZB
     especially) and should not be used for traffic counts.
   - Class 3: `pjay_curr` (NTES, all trains incl. cancelled runs) is the most complete observed
     record, but only for 1–13 Dec 2026. For Dec 2025 – Jan 2026 `yadav_runs` is the best observed
     source; only 1,054 of 1,554 candidate files could be retrieved (500 are absent from the pinned revision),
     so trains unique to it are missed. `pjay_hist` keeps only clean runs and is incomplete.
2. **Agreement.** Where sources share a train and period, scheduled arrivals and departures are compared
   separately on the key train, journey origin date, station date, station code and event
   (`time_agreement.csv`). Across the 114 rows with matches, arrivals are exact in at least 87.8 % and
   within 15 minutes in at least 97.4 %; departures are exact in at least 76.7 % and within 15 minutes in
   at least 96.8 %.
3. **Dwell.** Median scheduled dwell is consistent: NDLS 15, LDH 10, LKO 10, UMB 5, GZB 2 minutes.
4. **Pass-through.** No source has a confirmed pass-through train at these five stations. NTES 2025-11
   has inferred passes (equal-time WTT points absent from the PTT): about 71 per day at GZB, 6 at LDH,
   2 at UMB, 0.15 at NDLS. Yadav has 464 inferred-pass rows at GZB (6.35 per day) and 84 equal-time GZB
   rows that stay ambiguous because the train has no WTT. Three technical stops have distinct times. The
   working timetable covers only 39 % of NTES trains, so inferred passes are a lower bound. Freight is
   absent from every source.
5. **Missing fields.** Origin arrivals and terminal departures are blank or repeated by design. GTFS
   repeats one time at the origin and terminal. yadavsaurabh sets arrival = departure at the origin
   and terminal, and at 548 intermediate GZB rows (464 inferred passes, 84 ambiguous). The local schedule
   has one timestamp per call; a departure is recorded only at a run's NTES route origin.
6. **Duplicates.** yadavsaurabh repeats rows exactly (some runs are stored twice): NDLS 597, GZB 352,
   UMB 276, LDH 185, LKO 216. Ignoring note and flag columns, GZB has 477. They are removed before
   counting. NTES 2025-11 lists one train twice at GZB and at LKO (two rows with the same train, station
   and variant).
7. **Weekdays.** Daily train counts vary by 4 to 10 % across the week at every station. 30 to 60 % of
   trains at each station do not run daily.

## Limitations

- No official machine-readable timetable could be downloaded. TAG PDFs at
  `indianrailways.gov.in/railwayboard/uploads/directorate/coaching/TAG_2026/` return 404/403; IRCTC
  sells TAG as an e-book. NTES terms forbid building a database by systematic downloading, so NTES
  was not crawled; only existing public snapshots were used.
- Published sources are expanded to dates from running days and validity windows; temporary
  cancellations, diversions and rescheduling are not reflected.
- Station codes are kept as given. LKO (Lucknow Charbagh NR) and LJN (Lucknow Jn. NER) are separate
  stations; only LKO is counted. ANVT, DEE, DLI, DSA and other Delhi terminals are not counted as NDLS.
- The local origin rule uses the NTES archive to identify each route origin (not to fill times). Its
  departure figures are validated at 100 % exact for five-station origins but 95.1 % across all stations.
- 2,654 of 6,894 local runs (38.5 %) do not include their NTES origin in `schedule.parquet`. Their
  first timestamp is kept as an arrival, so local departures are under-recorded for these runs.
- 210 local origin rows (7 trains: 12138, 12481, 14233, 14601, 14632, 14633, 14634; none at the five
  stations) differ from the NTES PTT origin departure by −5, +5 or +20 minutes. V1 `sch_departure` equals
  the local value in every case. Both values are kept and flagged; the cause is not known.
- The inferred-pass rule needs the NTES 2025-11 WTT, so it applies only to Dec 2025 – Jan 2026 sources.
  Current (Dec 2026) sources have no matching WTT; their equal-time points keep their own status.
  pjay_hist has no equal-time intermediates at these stations.
- 1,474 Yadav rows (GZB 1,106, NDLS 366) have a blank sequence and no sequenced row for the same run and
  station. They are kept as halts and flagged; 488 GZB rows among them have distinct times. Whether they
  are real calls is not confirmed.
- The NTES snapshot is dated 9 Nov 2025 and is used as the Dec 2025 – Jan 2026 published timetable.
  Changes after that date are not represented.
- `yadav_runs` origin dates were filtered to 24 Nov 2025 – 1 Feb 2026 so runs reaching a station in
  the period from an earlier origin are included.

## Reproduce

```powershell
$env:TIMETABLE_LOCAL_MASTER_DIR = "<path to data/master/data>"   # read-only inputs
$env:TIMETABLE_LOCAL_V1_ROWS = "<path to data/out/a.parquet>"   # optional; V1 seq cross-check, read-only
py scripts/timetable/fetch_sources.py        # ~200 MB into data/timetable/raw/
py scripts/timetable/fetch_observed_runs.py  # streams ~2.5 GB, keeps 52,619 rows
py scripts/timetable/ntes_archive.py         # unpacks the NTES archive (needs fetch_sources.py first)
py scripts/timetable/ntes_archive.py --verify
py scripts/timetable/import_review.py --source "<path to independent timetable_review>"
py scripts/timetable/normalize.py
py scripts/timetable/compute_metrics.py
py scripts/timetable/validate_local_origin.py
py scripts/timetable/retrieval_evidence.py
py scripts/timetable/yadav_retrieval.py
py scripts/timetable/compare_implementations.py
py scripts/timetable/report.py
py -m unittest discover -s scripts/timetable/tests
```

`import_review.py`, `retrieval_evidence.py` and `compare_implementations.py` need the independent
implementation's files; the other steps do not.

`raw/`, `normalized/`, `station_timetables/` and `ntes_2025_11/` are gitignored because several upstream licences
do not clearly permit redistribution.
