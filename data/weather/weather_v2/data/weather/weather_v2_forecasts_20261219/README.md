# Weather V2 — Archived Forecast & Lagged METAR Feature Release (`weather_v2_forecasts_20261219`)

Versioned point-in-time weather feature sidecar release for Fog Mode railway delay prediction
(Northern Railway, North Central Railway, and Delhi-NCR), covering strictly the permitted
**training** (`3,108,366` prediction pairs, `32,033` journeys) and **validation** (`1,518,787`
prediction pairs, `15,702` journeys) splits (`4,627,153` pairs combined).

**Sealed data policy:** The `test` and `boundary_quarantine` partitions and all railway `targets/`
tables were never read, inspected, profiled, or generated. No ERA5 retrospective reanalysis values
(no W7 experiment) are included.

## Data Sources & Model Selection

1. **Archived Forecasts — Open-Meteo Previous Runs API (`icon_global`)**
   - Endpoint: `https://previous-runs-api.open-meteo.com/v1/forecast`
   - Selected model: **DWD `icon_global`** (~11–13 km native icosahedral grid, updated every 6h).
     Benchmarked during Phase 1 against `ecmwf_ifs025` (100% missing `weather_code`),
     `meteofrance_arpege_world` (100% missing `wind_speed_10m`), `gfs_global` (large dew-point
     bias vs VIDP/VILK METARs), `ecmwf_ifs` / `best_match` (never emits WMO fog codes `45`/`48`),
     and `ukmo_global_deterministic_10km`.
   - **Corrected pre-cutoff offline benchmark (`output/model_benchmark_corrected.json`):**
     The initial Phase 1 benchmark inadvertently included **118** raw airport METAR reports on or
     after `2026-01-16 00:00 IST` (`2026-01-15 18:30 UTC`). Those 118 reports are airport weather
     observations, not railway arrival targets (railway `test/` and `targets/` were never accessed
     here). `evaluate_cached_forecast_benchmark.py` re-evaluates cached `icon_global` strictly on
     `obs < 2026-01-15 18:30 UTC` filtered BEFORE hourly aggregation, split into December training
     (`< 2026-01-01 00:00 IST`) and January validation (`2026-01-01..15 IST`), with separate
     explicit-fog (`FG`) and `< 1 km` low-visibility confusion matrices per airport. Note that
     `output/model_benchmark_corrected.json` reports full-archive filtering totals across all
     `17,345` Weather V1 METAR rows (`5,289` excluded on or after `2026-01-16 00:00 IST`, `206`
     before `2025-12-01 IST`, `7,881` train, `3,969` validation); do not substitute those archive
     totals for the original 118 Phase 1 observations.
   - **Competing-provider benchmark limitation:** Competing forecast providers probed during
     Phase 1 (`ecmwf_ifs`, `ukmo_global_deterministic_10km`, `gfs_global`, `ecmwf_ifs025`,
     `meteofrance_arpege_world`, `best_match`) could **not** be independently re-evaluated under
     the corrected `< 2026-01-16 00:00 IST` cutoff because their original responses were not
     cached on disk, and no fresh API calls were made without approval. Their corrected pre-cutoff
     metrics are therefore not fabricated or reported offline, so the corrected `icon_global`
     benchmark must be reported on its own rather than as a fair multi-provider winner.
   - Spatial grid: **736 unique 0.125° cells** (`icon-g125:{lat:.3f}:{lon:.3f}`) derived from
     accepted station point coordinates (`point_eligible=True`) and accepted grid coordinates for
     grid-agreement-only station `WLA`. Mean station-to-returned-grid displacement across all 1,361
     active point-eligible stations is **7.06 km** (median 6.89 km, max 17.93 km), cutting corridor
     displacement nearly in half versus ERA5 0.25° cells.
   - Window: `2025-11-30 00:00 UTC` through `2026-01-16 23:00 UTC` (48 days, 1,152 hours per cell,
     `847,872` cell-hours, **100.0% complete** across all 14 hourly variables). The 2026-01-16 UTC
     tail is forecast-grid padding only (for ETA hours up to late Jan 15 IST); actual post-cutoff
     METAR observations are strictly excluded from benchmarking and audit subsets.
   - Offsets: `_previous_day1` (nominal 24h) and `_previous_day2` (nominal 48h).
   - Point-in-time rule: `h = t_valid - t_pred` in exact microseconds; `k = 1` for `h <= 18h`,
     `k = 2` for `18h < h <= 42h`, else `NULL`. Enforces
     `nominal_forecast_time = valid_time - 24*k hours <= t_pred - 6 hours` on every selected record.
   - **Important timing caveat:** Open-Meteo Previous Runs does not expose per-value historical
     publication timestamps. These are archived forecast features under explicit nominal lead-time
     assumptions, not independently certified historical publication proofs.

2. **Lagged Historical Airport Observations — Weather V1 IEM ASOS/METAR (`observations.parquet`)**
   - Reuses the 17,345 non-ambiguous historical METAR observations from 13 reporting airports in
     `data/weather/weather_coverage_v1_20261218/output/observations.parquet`.
   - Three independent latency sensitivity variants (`Delta = 0m`, `Delta = 30m` primary,
     `Delta = 60m`) for both `train` and `validation`, strictly enforcing:
     `t_pred - 90 minutes <= observation_time <= t_pred - Delta`
     (maximum observation age stays fixed at 90 minutes regardless of `Delta`).
   - Deterministic nearest-eligible-airport-within-30km selection (`point_eligible=True` only;
     `WLA`, `CKLA`, and `SHGN` receive no airport join). Evaluated at `t_pred` for both current and
     destination stations (never at future ETA).
   - **Important timing caveat:** Historical IEM receipt/dissemination timestamps are unavailable;
     the `Delta` variants are latency sensitivity experiments.

3. **Static Pre-Winter Route Timetable — November 2025 NTES Public Timetable**
   - Extracted strictly from `Fog_Mode_Expanded/Expanded/inputs/indianrailways-gtfs.tar.gz`
     (`ntes_cache_2025_11`, SHA-256 `db3537e78010d13ea445655f795102c9216d5322a1b368267ccd00e9424426d3`),
     predating the entire Dec 2025 – Jan 2026 cohort. Never uses `routes.json.gz` (Dec 2026) or
     realised downstream halts.
   - **Split-isolated per-sample resolution:** Candidate ordered station pairs `(ci < di)` are built
     purely from the static PTT without combining train and validation statistics. Each sample
     selects its candidate using only its own `scheduled_segment_duration_min` (direct if unique;
     minimum absolute duration discrepancy with deterministic `(ci, di)` tie-breaking if multiple).
   - Guards against stale schedules by rejecting segments where
     `|ptt_seg_dur - scheduled_segment_duration_min| > 60 min`.
   - Route midpoint coverage conditioned on matched, duration-guard-passing pairs with at least
     one intermediate stop is reported explicitly as
     `mid_coverage_among_matched_duration_ok_with_intermediates_pct`, alongside the full mutually
     exclusive coverage breakdown in `route_build_summary.json` and `validation_report.json`.

## Output Layout

| Path | Description |
| --- | --- |
| `output/station_crosswalk_v22.csv` | V2.2 station code → canonical `station_key` → `0.125°` cell mapping (1,604 rows) |
| `output/cell_registry_v2.csv` | 736 required `0.125°` cells with priority rank |
| `output/returned_coordinates_v2.csv` | Requested vs returned `icon_global` coordinates & displacements |
| `output/airport_links_v22.csv` | Deterministic station → airport links (`<= 30 km`, `point_eligible` only) |
| `output/grid_prev_runs_hourly.parquet` | Deduplicated reusable hourly forecast store (`847,872` rows, local/gitignored) |
| `output/ptt_routes_nov2025.parquet` | Parsed static Nov 2025 NTES PTT routes (`39,530` stop rows, local/gitignored) |
| `output/forecast_features/{train,validation}/` | Groups A–E forecast predictors keyed by `sample_id` (`int64`, 38 predictors) |
| `output/route_features/{train,validation}/` | Group R1 midpoint (`10`) + Group R2 multi-point (`8`) route predictors |
| `output/metar_delta_{0,30,60}m/{train,validation}/` | Three independent lagged METAR variants (`18` predictors each) |
| `output/audit/` | Audit-only provenance tables (timestamps, vintages, safety margins, ICAO/obs IDs) |
| `output/feature_contract_v2.json` | Complete column contract, W0–W6 matrix, units, missingness & live inference guide |
| `output/collection_report.json` | Exact HTTP attempts, failures, retries, weighted units & per-variable coverage |
| `output/model_benchmark_corrected.json` | Offline pre-cutoff (`< 2026-01-16 IST`) Dec/Jan cached `icon_global` benchmark |
| `output/validation_report.json` | Independent dataset-level + >=2,000-row stratified recomputation & leakage audit |
| `output/worked_examples.json` | Real train/validation worked examples (12004, 12003, k=2, overnight, METAR, CKLA, WLA) |

## Reproducing Offline (Windows PowerShell & Linux/macOS)

In this repository layout, the Weather V2 package root is nested at `data/weather/weather_v2`
(where `scripts/weather_v2/config.py` sets `REPO_ROOT = Path(__file__).resolve().parents[2]`,
which resolves to `data/weather/weather_v2`, **not** the outer Git repository root).

### Working directory, environment overrides, and required private inputs

Run all Weather V2 commands from `data/weather/weather_v2` (not the outer repository root):

```powershell
Set-Location data\weather\weather_v2
py -m pip install -r scripts\weather_v2\requirements.txt
```

- **Offline synthetic unit tests** (works directly from a fresh public checkout with no private
  archives, from `data/weather/weather_v2`):
  ```powershell
  py -B -m unittest discover -s scripts\weather_v2\tests -v
  ```
- **Full offline rebuild prerequisites** (requires restored archival inputs; a path prefix alone
  is insufficient because `config.py` resolves several inputs directly under `REPO_ROOT = data/weather/weather_v2`):
  1. Set `FOG_MODE_V22_CONTEXT_ROOT` to the restored `V2.2/Release/context` directory containing
     `train/*.parquet` and `validation/*.parquet` (otherwise `config.py` looks under
     `data/weather/weather_v2/V2.2/Release/context`).
  2. Set `FOG_MODE_WEATHER_V1_ROOT` to the restored `data/weather/weather_coverage_v1_20261218`
     directory containing `output/observations.parquet` and `output/station_crosswalk.csv`
     (otherwise `config.py` looks under `data/weather/weather_v2/data/weather/weather_coverage_v1_20261218`).
  3. **No environment-variable override exists in `config.py`** for the following paths, which
     resolve relative to `data/weather/weather_v2` unless staged/linked there (or run in a
     standalone extracted package layout where `V2.2/` and `Fog_Mode_Expanded/` sit beside
     `scripts/`):
     - `data/weather/weather_v2/V2.2/Release/review/weather_crosswalk.csv`
     - `data/weather/weather_v2/V2.2/Release/column_policy.json`
     - `data/weather/weather_v2/Fog_Mode_Expanded/Expanded/inputs/indianrailways-gtfs.tar.gz`
     - Local verified forecast HTTP cache under
       `data/weather/weather_v2/data/weather/weather_v2_forecasts_20261219/cache/previous_runs`
  4. Generated outputs write to
     `data/weather/weather_v2/data/weather/weather_v2_forecasts_20261219/output/` (resolved via
     `RELEASE_ROOT = REPO_ROOT / "data" / "weather" / "weather_v2_forecasts_20261219"`).

Once the inputs above are restored and staged, run from `data/weather/weather_v2`:

```powershell
# Required overrides when using outer-repo restored V2.2 context and Weather V1 directories:
$env:FOG_MODE_V22_CONTEXT_ROOT = (Resolve-Path ..\..\..\V2.2\Release\context).Path
$env:FOG_MODE_WEATHER_V1_ROOT  = (Resolve-Path ..\weather_coverage_v1_20261218).Path

# Windows PowerShell (use `python3 -B` with `/` separators on Linux/macOS)
py -B scripts\weather_v2\build_station_weather_store.py
if ($LASTEXITCODE -ne 0) { throw "Station store build failed" }

# --offline rebuilds grid_prev_runs_hourly.parquet purely from verified local cache (0 HTTP calls)
py -B scripts\weather_v2\collect_previous_runs.py --offline
if ($LASTEXITCODE -ne 0) { throw "Forecast cache verification/build failed" }

py -B scripts\weather_v2\build_forecast_features.py
if ($LASTEXITCODE -ne 0) { throw "Forecast feature build failed" }

py -B scripts\weather_v2\build_route_features.py
if ($LASTEXITCODE -ne 0) { throw "Route feature build failed" }

py -B scripts\weather_v2\build_metar_features.py
if ($LASTEXITCODE -ne 0) { throw "METAR feature build failed" }

py -B scripts\weather_v2\evaluate_cached_forecast_benchmark.py
if ($LASTEXITCODE -ne 0) { throw "Offline benchmark failed" }

py -B scripts\weather_v2\build_feature_contract.py
if ($LASTEXITCODE -ne 0) { throw "Feature contract generation failed" }

py -B -m unittest discover -s scripts\weather_v2\tests -v
if ($LASTEXITCODE -ne 0) { throw "Synthetic regression tests failed" }

py -B scripts\weather_v2\validate_weather.py
if ($LASTEXITCODE -ne 0) { throw "Independent dataset validation failed" }
```

## Live Inference Documentation & Unverified Parity Caveats

Keep three distinct weather concepts separate: (1) **unverified Weather V2 future-hour Previous Runs
availability** below, (2) **Weather V1 ERA5 retrospective coverage** (`99.980%` retrospective
reanalysis vs. `0%` verified prediction-time availability in `data/weather/weather_coverage_v1_20261218/REPORT.md`),
and (3) **current live OpenWeather conditions displayed in the transitQ UI** (display-only; they do
not enter the serving H4 model and do not verify Previous Runs future-hour availability).

- **Preferred Forecast Path (Preserving Training Forecast Offsets — Future-Hour Live Population UNVERIFIED):**
  To preserve the exact nominal `24h` (`_previous_day1`) and `48h` (`_previous_day2`) forecast
  lead-time offsets used during training, query the Open-Meteo Previous Runs endpoint directly:
  ```text
  GET https://previous-runs-api.open-meteo.com/v1/forecast
      ?latitude=<cell_lat>&longitude=<cell_lon>
      &models=icon_global&timezone=UTC
      &temperature_unit=celsius&wind_speed_unit=kmh&precipitation_unit=mm
      &past_days=1&forecast_days=3
      &hourly=temperature_2m_previous_day1,dew_point_2m_previous_day1,relative_humidity_2m_previous_day1,
              wind_speed_10m_previous_day1,precipitation_previous_day1,cloud_cover_previous_day1,
              weather_code_previous_day1,temperature_2m_previous_day2,...,weather_code_previous_day2
  ```
  Then index `floor_hour(t_pred_utc)`, `floor_hour(t_pred_utc) - 3h`, `floor_hour(baseline_eta_utc)`,
  and each intermediate stop's `floor_hour(expected_arrival_i)` using the exact same `k` rule
  (`h <= 18h -> previous_day1`, `18h < h <= 42h -> previous_day2`).
  **Explicitly UNVERIFIED:** Real-time population of `_previous_day1` and `_previous_day2` for
  *future* valid hours (`t_valid > now`) on `previous-runs-api.open-meteo.com` has **not** been
  tested live and must be verified before production deployment. A working UI weather display or
  successful historical past-hour query does not settle this requirement.
- **Fallback Ordinary Live Forecast Path (NOT Identical Inputs):**
  Calling `https://api.open-meteo.com/v1/forecast?models=icon_global&timezone=UTC&past_hours=6&forecast_days=3`
  with the base hourly variables is verified to return HTTP 200 with matching units, **but does
  NOT produce identical inputs to training**: it serves the freshest 0–18h model run rather than
  24h/48h lagged runs, creating a train-serving lead-time and error-variance shift (and Open-Meteo
  also notes a `DWD ICON Global` native-grid change effective 30 Nov 2026).
- **Lagged METAR (W5/W6):** Query live Aviation Weather Center / IEM METAR feed for airports in
  `airport_links_v22.csv` (`<= 30 km`, `point_eligible=True`), accepting only already-received
  observations with `0 <= age <= 90 min` (matching the live operational dissemination delay, which
  W6 evaluates across `0m/30m/60m`).
- **Route (W4):** Use the active published public timetable known at prediction time to identify
  ordered intermediate stops between `current_station_code` and `destination_station_code`.

## Context Schema Discrepancy & Compatibility Verification (Pending)

The locally materialized railway context Parquets (`V2.2/Release/context/{train,validation}`)
used during generation contained **21 columns** (pre-PR2/3 merge), omitting
`train_type_normalized`, `suspicious_arrival`, and `weather_mapping_valid` declared in
`V2.2/Release/column_policy.json` (24 columns). All required Weather V2 join and timing fields
and exact `sample_id` counts (`3,108,366` train, `1,518,787` validation) match
`V2.2/Release/README.md`, but matching counts alone do not establish row-level identity on IDs,
stations, and timestamps. (Note: H4 does not consume these experimental weather features.)

Because the corrected 24-column context root was not present locally when generating this release,
and no verified `context_compatibility_report.json` is published in this revision, full equivalence
verification remains **PENDING**. Once both authorized snapshots are available on your machine, run
the standalone read-only compatibility utility from `data/weather/weather_v2` (strictly `train` and
`validation` only):

```powershell
Set-Location data\weather\weather_v2
py -B scripts\weather_v2\compare_context_compatibility.py `
    --root-a <PATH_TO_21COL_CONTEXT_ROOT> `
    --root-b <PATH_TO_24COL_CONTEXT_ROOT> `
    --out data\weather\weather_v2_forecasts_20261219\output\context_compatibility_report.json
```
