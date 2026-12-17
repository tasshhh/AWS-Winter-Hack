# Station timetable sources: NDLS, GZB, UMB, LDH, LKO

## Why

`data/master/data/schedule.parquet` holds 131 trains that call at these five stations, selected
for the delay model. Each complete source lists about 6 to 13 times as many trains at a station. For
the complete sources, the local file contains **7.6 % to 17.7 %** of the trains at each station
(`metrics/train_overlap.csv`; defined below). `pjay_hist` reaches 32 % only because it keeps
clean runs alone. The local file cannot estimate total station traffic.

## Terms

- **Share of trains (local coverage).** For one source and station: the distinct trains that call
  at that station in the period, and the share of them that also appear in `schedule.parquet`.
  It measures how many trains the local file represents, not how many train movements.
  Example: NTES 2025-11 at NDLS has 327 trains, of which 31 (9.5 %) are in the local file.
- **Pass-through train.** A train that goes through a station without a public (passenger) halt.
  It takes no passengers, but it still occupies the track, platform or block section, so it
  competes for capacity. Only the NTES working timetable lists these points: GZB 175 trains,
  LDH 16, UMB 4, NDLS 1, LKO 0 (`pass_through.csv`). The other sources list halts only.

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
| `ntes_2025_11` | 1 | NTES train profiles (public PTT and working WTT) cached from the UMANG/CRIS API, [Neo2308/indianrailways-gtfs@e163cec](https://github.com/Neo2308/indianrailways-gtfs/tree/e163cec65e68851a8053be647fdf720258ffc873) | 9 Nov 2025 | yes | yes, WTT for 4,099 of 10,504 trains | yes, plus validFrom/validTo | none stated |
| `ntes_gtfs_2026_08` | 2 | GTFS built from NTES, same repo @b340b70 | 30 Aug 2026 | yes | no | yes, with calendar windows | none stated |
| `tag_2026` | 2 | Trains at a Glance 2026 (Railway Board) parsed by [railways-mcp@d08724f](https://github.com/shubhamyadav8901/railways-mcp) | Jan 2026 edition | main halts only | no | yes (87 trains null) | Apache-2.0 (parser) |
| `railgrid_2026_12` | 2 | eRail scrape, [railgrid-india@52a1dba](https://github.com/134shubhamyadav/railgrid-india); ACTIVE trains only | 25 Nov 2026 | yes | no | yes | MIT code; eRail data "flagged for legal review" by its author |
| `pjay_hist` | 3 | [pjay-in/indian-railways-delays](https://huggingface.co/datasets/pjay-in/indian-railways-delays) config `2025-02-08_2026-02-07` (Kaggle rxydenxd) | runs | yes | no | observed | CC-BY-4.0 / MIT upstream |
| `yadav_runs` | 3 | [yadavsaurabh/indian-railways-runs](https://huggingface.co/datasets/yadavsaurabh/indian-railways-runs)@d131017 (whereismytrain.in cache) | runs | yes | field exists; none at these stations | observed | GPL-3.0 |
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
| local_schedule | local | 31 | 39 | 33 | 26 | 43 |

\* includes 175 trains that only pass GZB in the working timetable.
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
     source; it was extracted only for 1,554 candidate trains seen at the stations in other sources,
     so trains unique to it are missed. `pjay_hist` keeps only clean runs and is incomplete.
2. **Agreement.** Where sources share a train and period, the modal scheduled time matches exactly
   for 91–99 % of trains and within 15 minutes for 98–100 % (`time_agreement.csv`).
3. **Dwell.** Median scheduled dwell is consistent: NDLS 15, LDH 10, LKO 10, UMB 5, GZB 2 minutes.
4. **Pass-through.** Only the NTES working timetable records trains passing without a public halt:
   about 71 per day at GZB, 6 at LDH, 2 at UMB and almost none at NDLS and LKO in Dec 2025 – Jan 2026.
   The WTT exists for only 39 % of trains, so this is a lower bound. Freight is absent from every source.
5. **Missing fields.** Origin arrivals and terminal departures are blank or repeated by design. GTFS
   repeats one time at the origin and terminal. yadavsaurabh sets arrival = departure at the origin
   and terminal, and also at 548 intermediate GZB rows. The local schedule has arrivals only.
6. **Duplicates.** yadavsaurabh repeats 597 NDLS rows exactly (some runs are stored twice); they are
   removed before counting. NTES 2025-11 lists one train twice at GZB and at LKO (two rows with the
   same train, station and variant).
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
- `yadav_runs` origin dates were filtered to 24 Nov 2025 – 1 Feb 2026 so runs reaching a station in
  the period from an earlier origin are included.

## Reproduce

```powershell
$env:TIMETABLE_LOCAL_MASTER_DIR = "<path to data/master/data>"   # read-only inputs
py scripts/timetable/fetch_sources.py        # ~200 MB into data/timetable/raw/
py scripts/timetable/fetch_observed_runs.py  # streams ~2.5 GB, keeps 52,619 rows
py scripts/timetable/normalize.py
py scripts/timetable/compute_metrics.py
py scripts/timetable/report.py
py -m unittest discover -s scripts/timetable/tests
```

`raw/`, `normalized/` and `station_timetables/` are gitignored because several upstream licences
do not clearly permit redistribution.
