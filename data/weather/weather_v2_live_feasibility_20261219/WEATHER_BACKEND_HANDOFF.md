# Weather V2 Live Inference & Backend Integration Handoff

**Audience:** FastAPI Backend & ML Modelling Agents (`AWS-Winter-Hack`)  
**Architecture Context:** FastAPI + AWS Lambda + DynamoDB + EventBridge + SNS (no backend code modified here)  
**Feature Contract Source of Truth:** `data/weather/weather_v2_forecasts_20261219/output/feature_contract_v2.json`

---

## 1. Recommended Live Weather Architecture (Zero Per-Passenger API Calls)

**Core Rule:** Never call Open-Meteo or NOAA AWC on the passenger request hot path. Refresh a small **cell-level forecast cache** and **13-airport METAR cache** on an **EventBridge schedule** (Lambda → DynamoDB / in-memory FastAPI TTL cache), shared across all passengers, trains, and routes.

```text
EventBridge (every 60–120 min) ──▶ Lambda Weather Refresher ──▶ DynamoDB (`weather_cell_cache`)
   └─ Batched Open-Meteo Previous Runs (<= 8 cells/req)          key: cell_id#valid_hour_utc

EventBridge (every 15 min)     ──▶ Lambda METAR Refresher   ──▶ DynamoDB (`metar_airport_cache`)
   └─ Single AWC JSON GET (all 13 ICAO airports)                 key: icao#obs_time_utc

FastAPI /predict ──▶ Read cached cells & METARs (O(1) batch get) ──▶ Assemble 74 Weather V2 features
   └─ Internal fallback chain:
        1. Weather-enhanced model (Previous Runs cache + lagged METARs)
        2. Railway-only gradient boosting model (W0/W1)
        3. Carry-forward baseline (`V2.2/Release/code/fallback.py`)
```

---

## 2. Forecast API Specification (Option A — Previous Runs)

### 2.1 Primary Endpoint & Parameters (Empirically Verified Live `2026-12-19`)
```text
GET https://previous-runs-api.open-meteo.com/v1/forecast
  latitude           = <comma-separated 0.125-deg cell lats, max 8 per batch>
  longitude          = <comma-separated 0.125-deg cell lons, max 8 per batch>
  models             = icon_global
  timezone           = UTC
  temperature_unit   = celsius
  wind_speed_unit    = kmh
  precipitation_unit = mm
  past_days          = 1
  forecast_days      = 3
  hourly             = temperature_2m_previous_day1,dew_point_2m_previous_day1,
                       relative_humidity_2m_previous_day1,wind_speed_10m_previous_day1,
                       precipitation_previous_day1,cloud_cover_previous_day1,
                       weather_code_previous_day1,
                       temperature_2m_previous_day2,dew_point_2m_previous_day2,
                       relative_humidity_2m_previous_day2,wind_speed_10m_previous_day2,
                       precipitation_previous_day2,cloud_cover_previous_day2,
                       weather_code_previous_day2
```
- **Units verified:** `°C`, `°C`, `%`, `km/h`, `mm`, `%`, `wmo code`.
- **No automatic fallback to ordinary latest Forecast API (`api.open-meteo.com/v1/forecast`):** Because the ordinary forecast API produces materially different inputs vs. training offsets (`10–18%` fog-flag flips, `18.7%` cloud MAE), do **NOT** automatically feed standard live forecasts into the weather-enhanced model. If Previous Runs forecasts are unavailable or stale, fall back internally to the **railway-only gradient boosting model**, then to the **carry-forward baseline**.
- **Operational variation note:** Live availability of the required offsets was verified across all 130 tested station-horizon combinations, but provider model updates, publication delays, cache freshness, and operational changes remain possible sources of variation; end-to-end live feature construction must be validated against training-time definitions before production launch.

### 2.2 Coordinate Resolution & Station Identity
1. Load `data/weather/weather_v2_forecasts_20261219/output/station_crosswalk_v22.csv` at startup.
2. Preserve raw railway `station_code` for railway ML features; map to `cell_id` (`icon-g125:{lat:.3f}:{lon:.3f}`) via `station_crosswalk_v22.csv` (already includes all 9 V2.2 aliases: `MBLP, GUGD, JAIC, THWM, SFM, MKDM, MABM, SWPS, ASBS`).
3. **Never fabricate locations:** If `cell_id` is empty (`CKLA`, `SHGN`, or out-of-directory stations like `LJN`), leave all forecast predictors for that slot as `NULL`/`NaN`. For `WLA` (`grid_agreement_only`), populate forecast predictors from its `cell_id` but withhold METAR (`*_metar_available = 0`, all other METAR features `NULL`).

### 2.3 Timezone, Horizon & Forecast Vintage Selection (Exact Training Parity)
Given a live prediction request with:
- `t_pred_utc`: reliable railway report timestamp `reported_at_ist` converted to UTC (timezone-aware).
- `curr_sch_utc`, `dest_sch_utc`: current and destination scheduled arrivals converted to UTC.
- `current_delay_min`: observed delay at current station (`reliable_act_arrival - current_scheduled_arrival`, in minutes).
- `scheduled_segment_duration_min`: `(dest_sch_utc - curr_sch_utc)` in minutes.

Compute:
```python
baseline_eta_utc = max(t_pred_utc, dest_sch_utc + timedelta(seconds=round(current_delay_min * 60)))

def select_vintage_k(t_pred_utc: datetime, valid_hour_utc: datetime) -> int | None:
    h_sec = (valid_hour_utc - t_pred_utc).total_seconds()
    if h_sec <= 18 * 3600:
        return 1   # _previous_day1  (guarantees valid_hour - 24h <= t_pred - 6h)
    if h_sec <= 42 * 3600:
        return 2   # _previous_day2  (guarantees valid_hour - 48h <= t_pred - 6h)
    return None    # leave features NULL
```

### 2.4 Feature Extraction Rules (All 74 Predictors)

| Feature Group | Lookup Cell & Valid Hour (`floor_hour(ts_utc)`) | Vintage `k` | Notes |
|---|---|---|---|
| **Group A — Current @ `t_pred` (9)** | `(curr_cell_id, floor_hour(t_pred_utc))` | `1` | `dpd = temp - dew_point`; `fog_wmo_flag = int(wmo in {45, 48})` |
| **Group B — Current 3h Trends (3)** | `val(curr_cell, t_hr, k=1) - val(curr_cell, t_hr - 3h, k=1)` | `1` | Computed for `temp_2m`, `relative_humidity_2m`, `dewpoint_depression` (available via `past_days=1`) |
| **Group C — Dest @ `t_pred` (9)** | `(dest_cell_id, floor_hour(t_pred_utc))` | `1` | Same 9 atmospheric fields |
| **Group D — Dest @ Baseline ETA (9)** | `(dest_cell_id, floor_hour(baseline_eta_utc))` | `select_vintage_k(t_pred_utc, eta_hr)` | `1` if `h <= 18h`, `2` if `18h < h <= 42h`, else `NULL` |
| **Group E — Derived Endpoints (8)** | Across `{Group A, Group C, Group D}` | — | `potential_fog_flag = int(dpd < 2.0 and rh > 90.0 and wind < 10.0)` (NULL if any input NULL); `endpoints_min_dpd`, `endpoints_max_rh`, `endpoints_min_wind`, three-valued OR `endpoints_any_potential_fog_flag`, `endpoints_any_wmo_fog_flag` |
| **Group R1 — Route Midpoint (10)** | Active published public timetable stops `ci < i < di` between `curr` and `dest` (reject if `\|tt_seg_dur - seg_dur\| > 60m`). Pick stop `i*` closest to `0.5 * tt_seg_dur`. `exp_arr = max(t_pred_utc, curr_sch_utc + f_i * seg_dur + delay)` | `select_vintage_k(t_pred_utc, floor_hour(exp_arr))` | NULL if adjacent (`0` intermediates), unmatched, rejected, or `i*` has no `cell_id` |
| **Group R2 — Multi-Point Route (8)** | Every ordered intermediate stop `ci < i < di` at its own `exp_arr_i` and `k_i` | per-stop `k_i` | Equal-weight over resolved stops; unresolved stops break consecutive fog streaks; `route_weather_coverage = n_resolved / n_total` |
| **Groups W5/W6 — METAR (18)** | Nearest airport in `airport_links_v22.csv` (`<= 30 km`, `point_eligible=True`) for **both** `curr` and `dest` at `t_pred_utc` (NEVER at future ETA) | — | See §3 below |

---

## 3. Live METAR Retrieval & Selection Specification

- **Recommended Endpoint:** `GET https://aviationweather.gov/api/data/metar?ids=VIDP,VIDD,VILK,VIAR,VEBN,VILD,VISM,VIDN,VIGG,VECT,VERB,VIJP,VIPT&format=json&hours=3`
- **Selection Rule (Deterministic — Matching Primary `Delta = 30 min` Training Variant):**
  1. For a weather-enhanced model trained on the primary `Delta = 30 min` METAR variant, enforce the **exact same feature-selection window during initial live inference**:
     ```text
     t_pred_utc - 90 minutes <= obs_time_utc <= t_pred_utc - 30 minutes
     ```
     **AND** additionally enforce operational availability at the cutoff:
     ```text
     receipt_time_utc <= t_pred_utc   (and already ingested into our application cache by t_pred_utc)
     ```
     Only use reports actually received and available to our application by `t_pred_utc`. Retain the `Delta = 0 min` and `Delta = 60 min` windows strictly for subsequent sensitivity experiments (W6).
  2. Iterate linked airports from `airport_links_v22.csv` ordered by `(distance_km ASC, airport_code ASC)` and take the **first airport with a valid observation satisfying both rules**, selecting its **latest** eligible `obs_time_utc` in the window.
  3. **Visibility & wx parsing (must match Weather V1/V2):**
     - `CAVOK`: `visibility_m = NULL`, `cavok_flag = 1`, `vis_below_1km_flag = 0`.
     - Numeric `vis_m` in metres (`0000 -> 0.0`, `9999 -> 9999.0`; convert AWC statute miles only if raw METAR parsing is not used — **prefer parsing `rawOb` with the exact regex from Weather V1 `build.py` so metres match training identically!**).
     - `fg_flag`, `br_flag`, `hz_flag` parsed from `wxString` / raw METAR tokens (`FG/MIFG/BCFG/PRFG/FZFG/VCFG`, `BR`, `HZ`).
     - If no airport in 30 km has an eligible report: `*_metar_available = 0`, **all other 8 METAR features for that endpoint = `NULL`** (never impute from forecasts).

---

## 4. Caching, Refresh Cadence & API Budget (10–15 Train Demo)

- **Measured cell count for 14 major NR/NCR trains** (`12003, 12004, 12015, 12016, 12225, 12226, 12301, 12302, 12417, 12418, 12423, 12424, 12555, 12556`): **77 unique stops → only `27` unique `0.125°` cells** (even 20–30 trains typically cover ~35–60 cells!).
- **Recommended Cache Keys & TTLs (DynamoDB):**
  - **Forecast table:** PK = `cell_id` (e.g. `icon-g125:28.625:77.250`), SK = `valid_hour_utc` (ISO-8601), attributes = 14 hourly values + `fetched_at_utc`, DynamoDB TTL = `48h`.
  - **Refresh interval:** Every **60–120 minutes** via EventBridge (or triggered 15 min after `api.open-meteo.com/data/dwd_icon_global_native/static/meta.json` advances `last_run_availability_time`, which updates every 6 hours!).
  - **Demo API cost (27 cells, 4 batches of <= 8 cells, `past_days=1, forecast_days=3` = 4 days, 14 vars):**
    - *Conservative estimate (no sub-14-day discounting: `locs × max(1, days/14) × max(1, vars/10)`):* **`37.8` weighted units/refresh** → refreshed every 2 hours (12×/day) = **`48` HTTP requests / `453.6` weighted units per day** (**`4.5%`** of Open-Meteo's 10,000/day free-tier limit). *(If refreshing all 736 regional cells 4×/day: `4,121.6` conservative weighted units/day — still within 10k/day.)*
    - *Legacy discounted `<14d` estimate (`locs × (days/14) × max(1, vars/10)` — unconfirmed by provider):* `10.8` weighted units/refresh (`129.6/day` at 2h refresh).
  - **METAR table:** PK = `icao`, SK = `obs_time_utc`, attributes include `receipt_time_utc` + `ingested_at_utc`, TTL = `4h`. Refreshed every **15 minutes** via **1 single batched AWC HTTP GET** (`96` requests/day, zero API key; `hours=3` stays well below AWC's 400-record response cap).

---

## 5. Error, Timeout & Graceful Degradation Contract

1. **HTTP timeouts & retries:** Set `timeout = 10s` in background refresher Lambda with exponential backoff (`2s, 4s, 8s`) and HTTP 429 `Retry-After` respect. Keep previous DynamoDB values valid for up to **12 hours** on refresher failure (`stale_cache` metric emitted to CloudWatch/SNS).
2. **Missing-feature representation:** Pass `np.nan` / `NULL` natively to LightGBM / XGBoost / CatBoost — **never replace missing weather with zeros or climatology**.
3. **Approved internal fallback sequence (strict order):**
   - **Tier 1 (Primary):** Weather-enhanced gradient boosting model using cached **Open-Meteo Previous Runs** + lagged METARs (`Delta = 30 min`, `receipt_time <= t_pred`).
   - **Tier 2 (Weather unavailable/stale/incompatible):** **Railway-only gradient boosting model (W0/W1)** — never automatically substitute the ordinary latest forecast API (`api.open-meteo.com/v1/forecast`) into Tier 1.
   - **Tier 3 (ML unavailable/unreliable/out-of-scope):** **Carry-forward baseline** (`V2.2/Release/code/fallback.py`).
   - Keep tier selection internal to the prediction pipeline and log `prediction_tier` in internal telemetry without altering external response structure.
