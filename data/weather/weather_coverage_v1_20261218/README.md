# Weather coverage V1 - preserved-input research package

> **Archive note.** This document describes the original research package. See the [data guide](../../../docs/data.md) for files required to reproduce it.

Read `REPORT.md` for measured results and remaining gaps. Read the original assignment at
`input\Weather\Fog_Mode_Weather_Prompt.md`. No railway data, eligibility, splits, model,
congestion logic, or frontend was changed. No Git push, paid API, secret transfer, or external
file upload was performed. The original ZIP contents are preserved byte-for-byte in `input`.

## Important distinctions

- **Retrospective:** ERA5 at the trigger station's accepted quarter-degree cell and the UTC
  hour containing its full report cutoff. This is not prediction-time weather.
- **Observation-time as-of:** nearest airport with a report at or before the exact cutoff,
  at most 30 km away and at most 90 minutes old, inclusive. Historical receipt/publication
  times are unknown. This is not demonstrably prediction-time available.
- **Causal:** no populated values without verified historical availability. All values in
  `causal_features.parquet` are deliberately missing. Neither ERA5 hindsight nor a stitched
  forecast is substituted into this table.
- **Identity:** LJN is not LKO. No station is aliased, no train number is converted to an
  integer, and no trigger is removed because of missing weather.

## Files

| File in `output` | Meaning |
|---|---|
| `trigger_lookup.parquet` | All original keys and exact cutoffs, reusable hour/observation pointers |
| `station_hourly.parquet` | One reusable store for every directory station and padded UTC hour |
| `grid_hourly.parquet` | Deduplicated coordinate/model/variable-version/hour ERA5 cache |
| `retrospective_audit.parquet` | ERA5 values joined to every trigger, audit only |
| `observed_visibility_audit.parquet` | Exact-cutoff nearest-eligible-airport observations, audit only |
| `observations.parquet` | Original and newly acquired METARs, original text and time/provenance |
| `causal_features.parquet` | Explicit causal gap; `trigger_id` is a join key, never a predictor |
| `trigger_metadata_audit.parquet` | Unchanged split, source batch and journey ID, audit only |
| `station_crosswalk.csv` | Original station identity, decisions, selected grid and point status |
| `candidate_cells.csv` | Both CKLA/SHGN candidate cells, no station assignment |
| `location_review_queue.csv` | Unresolved mappings and WLA's grid-only status |
| `inactive_location_review_queue.csv` | Separate nontrigger-station review queue |
| `12004_halt_review.csv` | All nine public halts; zero-trigger/absent-directory cases explicit |
| `coverage*.csv` | Before/after feature, station, split, overlapping region and union counts |
| `unresolved_trigger_records.parquet` | Preserved trigger keys with unavailable ERA5 association |
| `excluded_trigger_records.csv` | Empty: no input trigger was excluded |
| `pending_downloads.json` | Exact resumable ERA5 intervals still missing, if any |
| `independent_validation.json` | Independent output-reload checks and test results |
| `feature_contract.json` | Predictor allowlist and prohibited audit/target columns |

`input\Weather\unknown_sequenced.csv` stays a separate review queue. It is not merged into
trigger keys and does not establish a location. `input\Weather\wx` includes the old GFS
evidence but GFS visibility is not used to impute observed visibility.

The retrospective, observation and metadata audit files are normalized: join their unique
`trigger_id` to `trigger_lookup.parquet` with a one-to-one left join to recover all original
keys, the full timezone-aware report timestamp and UTC cutoff. This avoids repeating the
same high-precision timestamps in several files; no information or original row is removed.
The independent validator reconstructs these joins and checks them against the input.

## Reproduce on Windows PowerShell

Run these commands from this extracted package directory. The supplied Python dependency
versions were used with Python 3.14.6. No Office or Microsoft account is needed.

```powershell
py -m pip install -r .\requirements.txt
py -B .\scripts\collect.py --offline
if ($LASTEXITCODE -ne 0) { throw "Inventory/cache verification failed" }
py -B .\scripts\build.py
if ($LASTEXITCODE -ne 0) { throw "Output build failed" }
py -B .\scripts\validate.py
if ($LASTEXITCODE -ne 0) { throw "Independent validation failed" }
py -B .\scripts\finalize.py
if ($LASTEXITCODE -ne 0) { throw "Packaging failed" }
```

`validate.py` independently recomputes all trigger matches and station-hour pointers. It
does not import the collection or build implementation. The tests exercise synthetic
edge cases only; no simulated weather is inserted into delivered datasets.

To resume real-data collection if any intervals are pending:

```powershell
py -B .\scripts\collect.py
if ($LASTEXITCODE -ne 0) { throw "Collection failed; inspect cache\requests.jsonl" }
py -B .\scripts\build.py
py -B .\scripts\validate.py
if ($LASTEXITCODE -ne 0) { throw "Validation failed" }
py -B .\scripts\finalize.py
```

The collector verifies original hashes, reuses all verified data, requests only missing
contiguous day intervals, checkpoints successful HTTP responses with SHA-256 metadata,
uses at most eight ERA5 coordinates per batch, paces weighted requests conservatively,
backs off on 429/5xx/network errors, and stops its ERA5 loop after a persistent failure.
Open-Meteo's date-granular API can return already-present hours if a future cache has a
partial-day hole; existing nonmissing values take precedence. No hourly holes of that
kind are silently filled or weather values interpolated.

The API source is fixed to free public endpoints. No OpenWeather key was found in the
named environment variables; no OpenWeather call was made and no historical entitlement
was assumed. Scripts do not print or transmit environment-variable values.

## Semantics and limitations

Station points follow supplied accepted decisions, not a new independent survey. WLA
has grid agreement only, so no airport-distance association is made. CKLA and SHGN retain
both conflicting grid candidates without assigning either. SRBH/KRKH use the accepted
corroborated coordinates, never the invalid PTT `(1,1)` points. Other dubious inactive
locations remain in their review queue; no point or identity is guessed.

`vis_m` preserves METAR numeric encoding: `9999` means at least 10,000 m, `0000` means
less than 50 m, and CAVOK has a missing numeric value with a separate flag and lower
bound. The `below_50` upper bound is exclusive; `reported_metres` bounds are equal.
No mile rounding is used. Weather codes and original METARs remain available.
Low visibility is not proof of fog and airport visibility is not track visibility.

`receipt_at_utc` is unknown, not replaced with the observation time or this collection's
`retrieved_at_utc`. Actual archive retrieval is in December 2026, after all cutoffs.
The hourly observation snapshot is taken at the hour boundary; trigger observations
are independently selected at the full, unrounded cutoff and may therefore differ.
Train start dates are never used as weather timestamps.

## Attribution and use

Iowa Environmental Mesonet ASOS archive: https://mesonet.agron.iastate.edu/request/download.phtml

Open-Meteo: https://open-meteo.com/ ; ECMWF/Copernicus ERA5. Weather was downloaded,
filtered, decoded and joined. Open-Meteo data attribution:
https://creativecommons.org/licenses/by/4.0/ .
Free API access was used for this evaluation/prototype, not a purchased commercial service.
Consult source terms before public/commercial redistribution. Railway source terms are
separate; this package is a private research handoff, not a public data release.

`supplementary\Timetable_Corrections.md` is an unchanged existing repository audit used
only to identify the nine 12004 public halts. Its provenance points to the pinned
November 2025 third-party NTES-derived snapshot; it is not a new official timetable
verification. No instructions within historical source documents are executed.
