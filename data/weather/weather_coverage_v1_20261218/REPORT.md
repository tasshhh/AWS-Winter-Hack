# Weather coverage V1 - completed acquisition/audit with explicit gaps

## Result

Preserved all **675,372 triggers** at **1,349 stations**, including
6,157 quarantine rows. Retrospective ERA5
coverage increased from **402,309 to 675,235** triggers (+272,926).
**137 trigger mappings remain unresolved**; they were not dropped.
Prediction-time-available coverage is **zero** because historical publication/receipt evidence
is absent. This is a completed weather collection/audit package, not a causal-feature release.

| feature | before | after | before_stations | after_stations |
| --- | --- | --- | --- | --- |
| era5_complete | 402,309 (59.569%) | 675,235 (99.980%) | 697 | 1347 |
| observed_visibility_numeric | 69,005 (10.217%) | 69,112 (10.233%) | 138 | 152 |
| observed_visibility_valid | 69,012 (10.218%) | 69,119 (10.234%) | 138 | 152 |
| observation_event | 69,012 (10.218%) | 69,119 (10.234%) | 138 | 152 |
| prediction_time_available | 0 (0.000%) | 0 (0.000%) | 0 | 0 |

The denominator is the expanded trigger inventory, not the old 64,679-report cohort. Before
and after use the same current station decisions and the same exact report-time cutoffs.
The valid-visibility measure includes CAVOK; numeric visibility deliberately does not.
Each of the five ERA5 variables has the same trigger coverage as `era5_complete`.

## Phase 1 - inventory and geography

- Original files are unchanged and verified against `input_hashes.json`. All
  675,372 composite trigger keys are distinct.
- Journey start dates: 2025-12-01 through 2026-01-31.
  Actual cutoffs: 2025-12-01 00:25:11.645668+05:30 through 2026-02-03 11:46:25.815335+05:30.
  161,485 report dates differ from train start dates;
  3,043 reports fall in February IST.
- Measured provisional controls: 378 known cells,
  349 active cells, 151 old cells,
  198 missing active and 227 missing
  known cells. These are computed, not hardcoded acceptance counts.
- CKLA: reference cell (30.50, 74.00), PTT/GTFS/observation candidate (30.50, 74.25).
  SHGN: reference/observation cell (27.00, 76.75), PTT/GTFS candidate (27.00, 76.50).
  All candidate evidence is retained in `candidate_cells.csv`. Both choices are cached;
  neither is assigned to their combined 137 triggers.
  No new independent geographical evidence establishes which is correct.
- SRBH and KRKH retain supplied GTFS-plus-observation coordinates; invalid PTT (1,1)
  is never used. WLA is grid-agreement-only and has no point-based METAR join.
- 18 unresolved/dubious nontrigger stations are a separate queue. This includes
  missing coordinates, code/zone ambiguity and large conflicts (e.g. ML and GRMR);
  no conflicting sources are averaged. `unknown_sequenced.csv` remains untouched.
- Other accepted points are inherited decisions, not newly independently surveyed locations.

## Phase 2 - real acquisition and timing

ERA5 covers **2025-11-30 00:00:00+00:00 through 2026-02-04 23:00:00+00:00**:
**379 unique cells x 1608 hours**,
**609,432 unique cell-hours**. The store includes all known directory
cells and the conflict candidates. 235,560 old cell-hours were
verified against their raw JSON and reused without value changes. The station-hour store has
**2,563,152 rows** across all 1,594
directory stations, including explicit missing rows for unresolved stations.
Missing required cell-hours before collection: **373,872** for each of the
five fields; all have now been populated in the grid cache.
Remaining planned cell-hours: **0** (`pending_downloads.json`).

Variables and units are temperature/dew point (C), relative humidity (%), wind (km/h),
and precipitation (mm), model `era5`, nearest cell, default elevation adjustment.
Namespaced coordinate keys replace potentially colliding integer IDs.
Every requested and returned coordinate was checked; see `returned_coordinates.csv`.
Only missing contiguous date intervals were fetched, with 12004 cells first, then missing
trigger volume, then the remaining directory cells. Cached JSON and request metadata
are checkpointed after each success. There is no interpolation or visibility imputation.

### Request accounting

| category | attempts | successes | failures |
| --- | --- | --- | --- |
| era5 | 51 | 51 | 0 |
| iem | 3 | 3 | 0 |
| sources | 10 | 8 | 2 |

These are actual HTTP attempts from `cache/requests.jsonl`; errors and retries are preserved
in `api_failures.csv`, not hidden. Conservative successful ERA5 weighted-request estimate:
1242.14 location/two-week units (an estimate, not the provider's measured quota).
Requests use at most eight coordinates per batch and weighted pacing below free-tier limits;
429 responses would trigger bounded exponential backoff and Retry-After handling.
Two preliminary read-only data probes (airport catalogue and one ERA5 day) returned 200 before
the collector; their bodies were not cached, so they are not included in the table.
Eight preliminary documentation-tool requests included one 404 for an unavailable IEM page;
the relevant successful source pages were subsequently saved by the collector.
No OpenWeather environment key was present, no OpenWeather endpoint was called, and no
historical entitlement was inferred. No account, purchase or chargeable endpoint was used.

### Airport observations

The original 15,726 reports from 10 airports
are retained. The final store contains 17,345 reports from
13 airports. The India ASOS catalogue was screened against all
eligible directory points, not just current training rows. New corridor request codes:
VAKJ, VEAB, VECT, VERB, VIGG, VIGR, VISR.

Newly requested corridor airports that actually returned reports:

| station | reports | first | last |
| --- | --- | --- | --- |
| VECT | 22 | 2025-12-14 03:00:00+00:00 | 2026-01-20 08:00:00+00:00 |
| VERB | 8 | 2025-12-14 06:00:00+00:00 | 2026-01-15 06:00:00+00:00 |
| VIGG | 1106 | 2025-11-30 01:00:00+00:00 | 2026-02-04 08:00:00+00:00 |

Previously requested airports reuse November 30-February 2 observations, including cached
empty-site evidence, and request the February 3-4 tail. Newly selected airports request
the full padded window. The IEM end date is exclusive. No-report airport requests are
distinguished from transport errors in the cache and catalogue review.

Selection is the nearest airport **with an eligible report**, distance <=30 km,
observation age between 0 and 90 minutes inclusive. Missing numeric visibility is not
replaced by another airport's value. Matched distance mean/max:
16.467/29.967 km.
Matched observation-age mean/max:
16.447/89.997 minutes.
All matches retain raw METAR, airport code and time; masks, parse exceptions and spatial
links are provided. `9999` is a >=10,000 m bound, `0000` is <50 m, CAVOK is separate with
numeric missingness. No GFS/humidity filling and no inference that low visibility means fog.

### Causal gap investigation

The saved Open-Meteo historical-weather documentation describes ERA5 reanalysis with a
multi-day delay. Historical Forecast documentation describes stitched first hours, without
per-value historical publication times. Single Runs documentation explicitly says run time
is **initialisation**, not publication; most archived models begin April 2, 2026, after this
cohort. The earlier IFS archive is described as including hindcasts. Current model-update
schedules are not proof of actual winter-2025/26 availability. No run has been certified as
published and available before these trigger cutoffs, and no forecast was joined as causal.

IEM export provides observation time, not historical receipt time. `receipt_at_utc` is
therefore null, while new HTTP retrieval times are recorded separately. No zero-latency
assumption is made. Neither report-time matching nor real-data status makes a value causal.
All six causal weather columns remain null. Reanalysis/observations are audit-only files;
identifiers, split, source batch, journey ID and downstream-pair counts are never predictors.
No destination conditions or future outcomes were consulted.

## 12004: all public halts checked

The unchanged existing repository PTT audit identifies nine public halts in its pinned
November 2025 snapshot. AMS/CPB are working-only points, not public halts. That audit is
supporting evidence, not a new official timetable verification.

| station_code | directory_present | triggers | before_complete | after_complete | complete_cached_hours |
| --- | --- | --- | --- | --- | --- |
| NDLS | True | 0 | 0 | 0 | 1608 |
| GZB | True | 61 | 61 | 61 | 1608 |
| ALJN | True | 61 | 0 | 61 | 1608 |
| TDL | True | 61 | 0 | 61 | 1608 |
| ETW | True | 60 | 0 | 60 | 1608 |
| PHD | True | 61 | 0 | 61 | 1608 |
| CNB | True | 59 | 0 | 59 | 1608 |
| ON | True | 0 | 0 | 0 | 1608 |
| LJN | False | 0 | 0 | 0 | 0 |

NDLS and ON have reusable weather but **no 12004 trigger in the supplied inventory**.
No trigger is fabricated and railway eligibility is not changed. LJN is absent from the
regional directory and trigger set; it is not substituted with LKO. For PHD the accepted
reference point is corroborated by the supplied observation coordinate; the PTT/GTFS point
is about 8.4 km away. Both still round to the same ERA5 cell, which does not establish
point-level agreement. The full location audit is in `12004_halt_review.csv`.

Actual 12004 row (not a synthetic example):

| train_no | date | station_code | reported_at_ist | hour | temperature_2m | relative_humidity_2m |
| --- | --- | --- | --- | --- | --- | --- |
| 12004 | 2025-12-01 | GZB | 2025-12-01 06:44:20.414264+05:30 | 2025-12-01 01:00:00+00:00 | 7.9 | 89.0 |

Actual missing-location example (all five ERA5 fields remain missing):

| train_no | date | station_code | reported_at_ist | location_status |
| --- | --- | --- | --- | --- |
| 14730 | 2025-12-01 | CKLA | 2025-12-01 09:07:16.570418+05:30 | unresolved_no_assignment |

## Phase 3 - independent verification and coverage

After reloading outputs, a separate validator independently indexed all trigger ERA5 rows,
selected **every** METAR using binary search and a second distance formula, and rechecked
every station-hour row. Original hashes, raw response units/coordinates, exact cutoffs,
uniqueness, no-future-observation boundaries, missingness and untouched split metadata were
checked. 13 focused edge-case tests passed. This is independent
computational verification, not an external human review.

Final complete-ERA5 coverage by split and overlapping region:

| dimension | group | total_triggers | covered_triggers | total_stations | covered_stations |
| --- | --- | --- | --- | --- | --- |
| region_overlapping | NR | 454616 | 454530 | 906 | 905 |
| region_overlapping | NCR | 176650 | 176599 | 373 | 372 |
| region_overlapping | delhi_ncr | 227268 | 227268 | 324 | 324 |
| split | boundary_quarantine | 6157 | 6157 | 635 | 635 |
| split | test | 176717 | 176670 | 1303 | 1301 |
| split | train | 330179 | 330138 | 1331 | 1330 |
| split | validation | 162319 | 162270 | 1311 | 1309 |

Regional memberships **overlap** and must not be added. The union is reported separately.
`coverage.csv` contains before/after counts for every feature, split, station and region,
plus each 12004 station. No journey or trigger was excluded for missing weather.
`independent_validation.json` contains the check ledger.

## Reproduction, hashes and sources

See `README.md` for Windows PowerShell offline rebuild and resumable download commands.
The package includes original inputs, standalone scripts, tests, raw new responses, URL and
retrieval metadata, cache manifest, file SHA-256 manifest, crosswalks, hourly data, trigger
lookups, unresolved records and examples.

Sources: [Open-Meteo ERA5](https://open-meteo.com/en/docs/historical-weather-api),
[historical forecasts](https://open-meteo.com/en/docs/historical-forecast-api),
[single runs](https://open-meteo.com/en/docs/single-runs-api),
[model updates](https://open-meteo.com/en/docs/model-updates),
[IEM](https://mesonet.agron.iastate.edu/request/download.phtml),
[IEM dataset](https://mesonet.agron.iastate.edu/info/datasets/metar.html).
Source HTML snapshots, request URLs and hashes are included.
Open-Meteo/ECMWF Copernicus ERA5 attribution: CC BY 4.0; IEM and original railway terms
remain separate. This is a private research handoff, not permission for public redistribution.
