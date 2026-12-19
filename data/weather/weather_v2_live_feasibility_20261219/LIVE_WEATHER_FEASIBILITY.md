# Weather V2 Live Forecast Availability, Consistency & Inference Feasibility Report

**Investigation Date:** 2026-12-19 (`02:36:07 UTC` / `08:06:07 IST`)  
**Worktree Location:** `data/weather/weather_v2_live_feasibility_20261219/`  
**Scope:** Empirical live verification of Open-Meteo Previous Runs (`icon_global`) vs. Standard Live Forecast API, geographical/model consistency across the Nov 30, 2026 ICON native-grid cutover, Option A vs. Option B comparison, and readiness for ML training and live backend integration.

---

## 1. Live Previous Runs Availability Probe (Empirical Verification)

### 1.1 Request Accounting & Probed Locations

We executed **3 Open-Meteo Forecast/Previous-Runs HTTP requests** and **2 free metadata calls** (well within the 10-request budget; **0 retries, 0 failures**). All verbatim raw JSON payloads, HTTP headers, SHA-256 checksums, and UTC/IST timestamps are preserved locally in `raw_responses/` (gitignored).

**Weighted-usage accounting note:** Open-Meteo's cached pricing FAQ (`free_api_terms.html`) states that *"Requests for data covering more than 10 weather variables or extending over a period of more than 2 weeks for a single location are considered multiple API calls"*, using fractional counts (e.g., 2 weeks × 15 vars = 1.5 calls), **without** confirming whether requests shorter than 14 days are discounted below `1.0`. We therefore report both the legacy sub-14-day discounted formula (`locs × (days/14) × max(1, vars/10)`) and the **conservative floored estimate** (`locs × max(1, days/14) × max(1, vars/10)`):

| Request Label | Endpoint | Scope | HTTP | Weighted Est. (Conservative) | Weighted Est. (Discounted `<14d`) | UTC Request Time |
|---|---|---|---:|---:|---:|---|
| `open_meteo_previous_runs_live_fd3` | `previous-runs-api.open-meteo.com/v1/forecast` | 10 cells × 4d (`past_days=1, forecast_days=3`) × 14 vars | 200 | **14.000** | 4.000 | `2026-12-19T02:36:07Z` |
| `open_meteo_standard_forecast_live_fd3` | `api.open-meteo.com/v1/forecast` | 10 cells × 4d (`past_days=1, forecast_days=3`) × 7 vars | 200 | **10.000** | 2.857 | `2026-12-19T02:36:08Z` |
| `open_meteo_previous_runs_ndls_fd8_boundary` | `previous-runs-api.open-meteo.com/v1/forecast` | 1 cell (NDLS) × 9d (`past_days=1, forecast_days=8`) × 4 vars | 200 | **1.000** | 0.643 | `2026-12-19T02:40:21Z` |
| `open_meteo_meta_dwd_icon` | `api.open-meteo.com/data/dwd_icon/static/meta.json` | Domain metadata (free, uncounted) | 200 | 0.000 | 0.000 | `2026-12-19T02:36:09Z` |
| `open_meteo_meta_dwd_icon_global_native` | `api.open-meteo.com/data/dwd_icon_global_native/static/meta.json` | Domain metadata (free, uncounted) | 200 | 0.000 | 0.000 | `2026-12-19T02:36:09Z` |
| **Total** | | **3 forecast calls + 2 metadata calls** | | **25.000** | **7.500** | |

**Probed cells (10 stations from `station_crosswalk_v22.csv`):**
- Priority corridor: `NDLS`, `GZB`, `ALJN`, `TDL`, `ETW`, `CNB` (`12004`/`12003`), plus `LKO` (nearby Lucknow reference — **`LJN` is explicitly absent from `station_crosswalk_v22.csv` and the V1 regional directory and is NEVER aliased to `LKO`**).
- Regional diversity: `ASR` (NW Punjab), `BSB` (Eastern UP), `PTTN` (Kashmir Valley, 1,581 m elevation).

### 1.2 Live Horizon Coverage Matrix (`live_forecast_coverage.csv`)

Base UTC hour at request time (`2026-12-19 02:36:07 UTC` / `08:06:07 IST`): **`2026-12-19 02:00 UTC`**.  
`past_days=1, forecast_days=3` returned **`96` hourly timestamps** (`2026-12-18 00:00 UTC` through `2026-12-21 23:00 UTC`), covering `-3h` through `+42h` with **zero missing variables across all 10 stations (`130 / 130` station-horizon pairs populated)**.

| Horizon | Valid Time (UTC) | Valid Time (IST) | Pipeline Offset (`k`) | Nominal Safety Margin | `day1` Populated | `day2` Populated | Missing Vars | Training Formula Reproducible? | Live Behaviour Note |
|---:|---|---|---|---:|---:|---:|---|---|---|
| `-3h` | `2026-12-18 23:00` | `2026-12-19 04:30` | `previous_day1` (`k=1`) | `+27.60h` | 10/10 | 10/10 | None | **YES** | True lagged run (`!= std`) |
| `0h` | `2026-12-19 02:00` | `2026-12-19 07:30` | `previous_day1` (`k=1`) | `+24.60h` | 10/10 | 10/10 | None | **YES** | True lagged run (`!= std`) |
| `+1h` | `2026-12-19 03:00` | `2026-12-19 08:30` | `previous_day1` (`k=1`) | `+23.60h` | 10/10 | 10/10 | None | **YES** | True lagged run (`!= std`) |
| `+3h` | `2026-12-19 05:00` | `2026-12-19 10:30` | `previous_day1` (`k=1`) | `+21.60h` | 10/10 | 10/10 | None | **YES** | True lagged run (`!= std`) |
| `+6h` | `2026-12-19 08:00` | `2026-12-19 13:30` | `previous_day1` (`k=1`) | `+18.60h` | 10/10 | 10/10 | None | **YES** | True lagged run (`!= std`) |
| `+12h` | `2026-12-19 14:00` | `2026-12-19 19:30` | `previous_day1` (`k=1`) | `+12.60h` | 10/10 | 10/10 | None | **YES** | True lagged run (`!= std`) |
| `+18h` | `2026-12-19 20:00` | `2026-12-20 01:30` | `previous_day1` (`k=1`) | `+6.60h` | 10/10 | 10/10 | None | **YES** | **`day1 == std` (`>= last_run + 24h`)** — see §1.3 |
| `+19h` | `2026-12-19 21:00` | `2026-12-20 02:30` | `previous_day2` (`k=2`) | `+29.60h` | 10/10 | 10/10 | None | **YES** | Switches cleanly to `day2` (`!= std`) |
| `+24h` | `2026-12-20 02:00` | `2026-12-20 07:30` | `previous_day2` (`k=2`) | `+24.60h` | 10/10 | 10/10 | None | **YES** | True lagged run (`!= std`) |
| `+30h` | `2026-12-20 08:00` | `2026-12-20 13:30` | `previous_day2` (`k=2`) | `+18.60h` | 10/10* | 10/10 | None | **YES** | `day2 != std` (*`day1` unused; ref in future) |
| `+32h` | `2026-12-20 10:00` | `2026-12-20 15:30` | `previous_day2` (`k=2`) | `+16.60h` | 10/10* | 10/10 | None | **YES** | `day2 != std` (*`day1` unused; ref in future) |
| `+36h` | `2026-12-20 14:00` | `2026-12-20 19:30` | `previous_day2` (`k=2`) | `+12.60h` | 10/10* | 10/10 | None | **YES** | `day2 != std` (*`day1` unused; ref in future) |
| `+42h` | `2026-12-20 20:00` | `2026-12-21 01:30` | `previous_day2` (`k=2`) | `+6.60h` | 10/10* | 10/10 | None | **YES** | **`day2 == std` (`>= last_run + 48h`)** — see §1.3 |

### 1.3 Critical Discovery: Exact Live Mechanics of `previous_day1` and `previous_day2`

Our `forecast_days=8` boundary probe (`open_meteo_previous_runs_ndls_fd8_boundary.json`) combined with Open-Meteo's open-source `Sources/App/Helper/OmFileSplitter.swift` (lines 369, 451–458) explains an unexpected behaviour that would otherwise look suspicious:

- Why was `previous_day1` populated even at `+30h..+42h` (where `valid_time - 24h > t_req`)?
- Because whenever Open-Meteo ingests a 6-hourly `icon_global` run initialized at `R` (here `R = 2026-12-18 18:00 UTC`, available at `22:02:28 UTC`), it writes every forecast hour `t_valid >= R + 24*k` into the `_previous_day{k}` chunk file (`if tArray < previousDay * 86400 / dtSeconds { continue }`)!
- Therefore, at live request time `2026-12-19 02:36 UTC`:
  - `previous_day1` holds **prior archived runs** for all `t_valid < R + 24h = 2026-12-19 18:00 UTC` (`-3h..+15h`: genuinely distinct from `day0`), and holds the **already-published `18:00Z` run `R`** for `t_valid >= 2026-12-19 18:00 UTC` (through the end of ICON's 180h forecast horizon at `2026-12-26 00:00 UTC`). It is **NEVER** future data — every single value came from a run already published hours earlier (`22:02Z`), and for `t_valid >= R + 24h` the forecast lead time is simply `>= 24h` (`t_valid - R >= 24h`)!
  - `previous_day2` holds **prior archived runs** for all `t_valid < R + 48h = 2026-12-20 18:00 UTC` (`-3h..+39h`: genuinely distinct from `day0`), and holds run `R` (at lead `>= 48h`) for `t_valid >= 2026-12-20 18:00 UTC`.
- **No future nominal reference time is ever selected by our `k` rule:** For every horizon `h <= 18h`, `valid_time - 24h <= t_pred - 6h < t_pred`; for `18h < h <= 42h`, our pipeline switches to `k=2`, guaranteeing `valid_time - 48h <= t_pred - 6h < t_pred`.
- **Empirical availability & remaining operational variation:** We empirically verified that the required `previous_day1` and `previous_day2` offsets are populated for **all 130 tested station-horizon combinations** (`10` stations × `13` horizons from `-3h` through `+42h`) with zero missing variables. However, this does **not** guarantee 100% bit-for-bit historical-to-live parity: provider model updates, upstream publication delays, multi-server eventual consistency, local cache freshness windows, and operational changes at DWD or Open-Meteo remain possible sources of variation.
- **Publication-window edge case (`00Z/06Z/12Z/18Z` cycles):** If a live request occurs `~0–4.2h` after a 6-hourly initialization `R_new` (before `R_new` finishes publishing at `R_new + ~4.1h`), `previous_day1` at horizons `h ∈ [14h..18h]` temporarily holds the slightly older `R_new - 6h` run (`24–30h` lead) instead of `R_new`, which is still strictly causal and within 6h of training lead time.

---

## 2. Geographical & Model Consistency Audit (Nov 30, 2026 Native Grid Transition)

We audited Open-Meteo's official source repository (`open-meteo/open-meteo`), specifically **PR #1993** (`1cd0eaa1`, merged `2026-10-03`) and **PR #2371** (`fee8be5a`, merged `2026-11-30T11:17:15Z`), plus `meta.json` and our cached historical `returned_coordinates_v2.csv`:

| Dimension | Historical Training Period (Dec 2025 – Jan 2026) | Live Inference (Dec 2026) | Measured / Documented Difference |
|---|---|---|---|
| **Native Forecast Grid** | Originally ingested on regular `0.125°` lat-lon grid (`IconDomains.icon`, `2879×1441`); later served/mapped on `dwd_icon` / `dwd_icon_global_native` icosahedral mesh | Native icosahedral `dwd_icon_global_native` (`~13 km` R03B07, preferred since `2026-11-30` PR #2371) | **CRITICAL FINDING:** Both `api.open-meteo.com/data/dwd_icon/static/meta.json` and `dwd_icon_global_native/static/meta.json` now report `GEOGCRS["ICON Native Grid"]`, AND our historical Dec 2025–Jan 2026 collection was downloaded on **`2026-12-19`** (AFTER the Nov 30, 2026 cutover), so our cached historical `returned_coordinates_v2.csv` ALREADY returned native icosahedral cell centers (e.g., NDLS `28.686640, 77.218990`, NOT regular `28.625, 77.250`)! |
| **Returned Coordinates (10 cells)** | e.g., NDLS `(28.686640, 77.218990)`, PTTN `(34.083374, 74.605760)` | Identical to 6 decimal places on both Previous Runs and Standard Forecast API | **Max displacement = `0.0000 km`** across all 10 probed cells |
| **Elevation Handling** | e.g., NDLS `209.0 m`, PTTN `1581.0 m`, BSB `80.0 m` (`isElevationCorrectable=true` for `temperature_2m`) | Identical to 0.0 m across all 10 cells | **Max elevation diff = `0.0 m`** |
| **Variables & Units** | `°C`, `°C`, `%`, `km/h`, `mm`, `%`, `wmo code` (7 base vars) | Identical units & definitions on both endpoints (`visibility` removed only from ICON-D2-RUC in PR #2371; never used by Weather V2) | **0 unit or schema differences** |
| **WMO `weather_code`** | DWD native post-processed `ww` single-level field (emits `0–3, 45, 48, 51–67, 71–77, 80–86, 95`) | Identical (`IconDownloadDomains.swift:358` maps `weather_code -> ("ww", "single-level")`) | **Same diagnostic algorithm** (live probe emitted WMO fog code `45` at `ALJN`, `TDL`, `ETW`, `CNB`, `LKO`, `BSB`) |
| **Update Frequency** | 6-hourly (`00Z, 06Z, 12Z, 18Z`; `update_interval_seconds = 21600`) | 6-hourly (`update_interval_seconds = 21600`) | **Unchanged** |

**Nuance on underlying model physics (distinguishing identical API definitions from identical NWP behaviour):**
- Even though our returned coordinates (`0.0 km` diff), elevation (`0.0 m` diff), units, and API paths are **100% identical** between our cached Dec 2025–Jan 2026 training pull and Dec 2026 live inference, **underlying DWD ICON Global NWP physics and assimilation evolve over a 12-month span** (DWD operational ICON upgrades, plus the transition from historical regridded `IconDomains.icon` archive files to live `IconNativeDomains.iconNative` files on Nov 30, 2026 — note `ForecastapiController.swift:1607` chains `.domain(IconDomains.icon)` and `.domain(IconNativeDomains.iconNative)`).
- Thus, **feature definitions, coordinates, and lead-time semantics match cleanly**, while modest year-over-year NWP model drift between Winter 2025/26 and Winter 2026/27 remains a normal operational caveat (monitored via live residual tracking).

---

## 3. Option A (Previous Runs) vs. Option B (Standard Live Forecast API) Comparison

Across all **130 paired `(station, horizon)` points** (`10` stations × `13` horizons from `-3h` to `+42h`), both Option A (`previous-runs-api`, using our exact `k` vintage rule) and Option B (`api.open-meteo.com/v1/forecast`, latest `18:00Z` run) returned 100% non-null values.

### 3.1 Measured Discrepancies (`forecast_offset_comparison.csv`)

| Variable | All Horizons (`n=130`) MAE | Max Abs Diff | Near-Term `-3..+15h` (`n=60`, `day1 != std`) MAE | Medium `19..40h` (`n=50`, `day2 != std`) MAE | At `18h` & `42h` (`n=20`, `== last_run`) MAE |
|---|---:|---:|---:|---:|---:|
| **Cloud cover (%)** | **18.71%** | **100.0%** | 15.80% | **29.74%** | 0.00% |
| **Relative humidity (%)** | **3.28%** | **17.0%** | 4.42% | 3.24% | 0.00% |
| **Wind speed (km/h)** | **0.85** | **3.70** | 1.16 | 0.82 | 0.00 |
| **Dew-point depression (°C)** | **0.64** | **3.60** | 0.84 | 0.65 | 0.00 |
| **Temperature (°C)** | **0.58** | **2.90** | 0.69 | 0.69 | 0.00 |
| **Dew point (°C)** | **0.46** | **1.80** | 0.64 | 0.44 | 0.00 |
| **Precipitation (mm)** | 0.009 | 0.60 | — | — | 0.00 |

**Discrete weather & fog flag flips (Option A vs. Option B across `n=130`):**
- **WMO `weather_code` changed:** **`51 / 130` (`39.2%`)** (`19/60` at `-3..+15h`, `32/50` at `19..40h`).
- **WMO fog flag (`45/48`) flipped:** **`8 / 130` (`6.2%`)** (Option A flagged `1` fog hour vs. Option B flagged `9`; `6/60 = 10.0%` flipped in the critical `-3..+15h` operating window!).
- **Provisional `potential_fog_flag` flipped:** **`17 / 130` (`13.1%`)** (Option A flagged `18` vs. Option B flagged `29`; `11/60 = 18.3%` flipped in `-3..+15h`!).

*(Note: Disagreement alone does not establish which option is more accurate on future unobserved hours; rather, it proves **Option B does NOT produce identical inputs to our Option A training features**, especially for cloud cover, RH, and binary fog flags.)*

### 3.2 Architectural Verdict: Use **Option A** — Do NOT Auto-Fallback to Option B

Because Option A (`previous-runs-api.open-meteo.com/v1/forecast` with `past_days=1, forecast_days=3, models=icon_global`) **empirically populated all 130 tested station-horizon combinations (`-3h..+42h`) with zero extra archive engineering**, Option A is our primary live forecast source. Because Option B produces materially different inputs (`10–18%` fog-flag flips, `18.7%` cloud MAE), **Option B must NOT be used as an automatic fallback for the weather-enhanced model**.

**Approved internal fallback sequence:**
1. **Weather-enhanced model** using cached **Open-Meteo Previous Runs (`Option A`)** + lagged METARs.
2. **Railway-only gradient boosting model (W0/W1)** if Previous Runs cache is unavailable, stale, or incompatible.
3. **Carry-forward baseline** (`V2.2/Release/code/fallback.py`) if ML inference is unavailable or unreliable.

| Option | Training–Inference Correspondence | API Cost (27 Demo Cells, 4d, 14 vars) | Complexity | Decision |
|---|---|---|---|---|
| **Option A (`previous-runs-api` + cell cache)** | **Closest available** — preserves `k ∈ {1, 2}` offset definitions | Conservative: `37.8` weighted units/refresh (`453.6/day` at 2h refresh, `4.5%` of 10k free tier); Discounted `<14d`: `10.8/refresh` (`129.6/day`) | **Low** (4 batched GETs/refresh) | **PRIMARY RECOMMENDED** |
| **Option B (`api.open-meteo.com` latest run)** | **Incompatible** — `10–18%` fog-flag flips, `18.7%` cloud MAE, shorter-lead shift | Conservative: `27.0/refresh`; Discounted: `7.7/refresh` | Low | **DO NOT use as automatic fallback** |
| **Self-hosted 24–48h run archive (DynamoDB/S3)** | Independent of Previous Runs API uptime | Same as Option B | **Medium–High** (48h warm-up + snapshot versioning) | Overkill for hackathon MVP; defer post-hackathon |

---

## 4. Final Decision Table

| # | Area | Classification | Evidence & Rationale |
|---:|---|---|---|
| 1 | **Live Previous Runs availability** | **VERIFIED** | Live probe (`2026-12-19T02:36Z`) returned HTTP 200 with 100% populated values across all 130 tested station-horizon combinations (10 stations × 13 horizons `-3h..+42h` × 14 vars). Provider updates, publication delays, cache freshness, and operational changes remain possible sources of variation. |
| 2 | **Standard live forecast compatibility** | **PARTIALLY AVAILABLE** | Schema, units, coordinates (`0.0 km`), and elevation (`0.0 m`) match, **but** values diverge materially from training offsets (`18.7%` cloud MAE, `3.3%` RH MAE, `10%` WMO fog & `18.3%` potential-fog flips at `-3..+15h`). Excluded as automatic fallback for the weather-enhanced model. |
| 3 | **Historical forecast timing reliability** | **SUPPORTED WITH ASSUMPTIONS** | Exact per-record Dec 2025–Jan 2026 publication timestamps cannot be recovered from Open-Meteo. However, `OmFileSplitter.swift` proves `_previous_day{k}` can only be written by runs with `run_init <= t_valid - 24k` (actual init `floor_6h(t_valid - 24k)`, `24–29h` prior), and live `meta.json` measures `init -> API availability = 4.04h` (`+10m` multi-server sync ≈ `4.2h`). |
| 4 | **Six-hour safety margin** | **SUPPORTED WITH ASSUMPTIONS** | Under `OmFileSplitter` + `4.2h` measured ingestion latency, a `6h` nominal margin gives `6–11h` from actual `run_init` (`~1.8–6.8h` buffer after publication). Read-only sensitivity on destination ETA and route midpoint shows tightening to `9h` changes only `1.21%` of `dest_eta` rows and `0.0007%` of `route_mid` rows with `0` coverage loss (multi-point route aggregates were not separately recomputed per margin). |
| 5 | **METAR historical receipt availability** | **UNAVAILABLE** | Neither IEM ASOS archives (`receipt_at_utc` 100% null across 12,056 pre-B2 rows), IEM live currents JSON, nor public NOAA archives expose historical dissemination receipt timestamps for Indian airports. |
| 6 | **Thirty-minute METAR latency assumption** | **SUPPORTED WITH ASSUMPTIONS** | Present-day NOAA AWC live probe (`n=400` reports hitting AWC's 400-record cap, spanning **28 hours** from `2026-12-17 22:30 UTC` to `2026-12-19 02:30 UTC` across 11 of 13 Indian airports) directly measured `receiptTime - obsTime`: median `5.54 min`, p90 `20.55 min`, p95 `28.40 min`, **`96.25% <= 30 min`** (`99.50% <= 60 min`; `COR` median `18.67 min`). A 28h present-day sample cannot prove Dec 2025–Jan 2026 network conditions, so W6 (`0/30/60m`) sensitivity remains necessary. |
| 7 | **Geographic consistency** | **VERIFIED** | Across all 10 probed cells (including 1,581 m Kashmir Valley `PTTN`), live Previous Runs and Standard Forecast returned **`0.0000 km` coordinate displacement and `0.0 m` elevation difference** vs. cached historical `returned_coordinates_v2.csv`. Note: `LJN` remains absent from the crosswalk (not aliased to `LKO`). |
| 8 | **Availability of all 74 weather predictors during inference** | **SUPPORTED WITH ASSUMPTIONS** *(supported in principle; end-to-end live pipeline pending)* | All required live upstream data sources (Option A Previous Runs for 38 forecast + 18 route predictors, active published timetable, and AWC METAR JSON for 18 METAR predictors) are available in principle, **pending actual end-to-end live feature construction and validation against training-time definitions**. Distinguishes upstream data availability from a built and verified inference pipeline. |
| 9 | **Readiness for weather-enhanced model training** | **VERIFIED** | Existing Weather V2 train/val sidecars (`3,108,366` + `1,518,787` rows) are audited, leakage-guarded, and aligned with Option A live offset semantics. Ready to start W0–W6 training without rebuilding existing Parquets. |
| 10 | **Readiness for live backend integration** | **SUPPORTED WITH ASSUMPTIONS** | Architecture & handoff ready (`WEATHER_BACKEND_HANDOFF.md`: Option A cell cache + AWC METAR with `Delta=30m` & `receipt_time <= t_pred` + internal fallback to W0/W1 railway-only model then carry-forward baseline), pending end-to-end feature-builder implementation & validation and subject to Open-Meteo free-tier SLA. |
