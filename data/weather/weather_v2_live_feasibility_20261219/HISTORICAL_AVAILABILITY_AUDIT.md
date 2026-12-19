# Historical Forecast Publication Timing, Safety-Margin Sensitivity & METAR Latency Audit

**Investigation Date:** 2026-12-19  
**Scope:** Empirical and primary-source verification of (1) how Open-Meteo constructs `previous_day1` / `previous_day2` and whether our 6-hour safety margin is defensible, (2) read-only safety-margin sensitivity across `{3h, 6h, 9h, 12h}` on all 4,627,153 permitted train+validation rows, and (3) empirical dissemination latency of Indian airport METARs.

---

## 1. Historical Forecast Publication Timestamps (Primary-Source Evidence)

### 1.1 Exact Internal Construction of `previous_day1` and `previous_day2`

By inspecting Open-Meteo's open-source Swift server implementation (`github.com/open-meteo/open-meteo`, commit `6d3fdb12`):
- **`Sources/App/Helper/Writer/GenericVariableHandle.swift` (L58, L125–140):** After downloading a forecast run initialized at UTC timestamp `run` (`00Z, 06Z, 12Z, 18Z` for `icon_global`), Open-Meteo first updates the primary (`previousDay=0`) time-series chunks and immediately runs a second pass (`onlyGeneratePreviousDays: true`) writing `previousDay ∈ 1..7`.
- **`Sources/App/Helper/OmFileSplitter.swift` (L369, L451–458):**
  ```swift
  let skip = previousDay * 86400 / time.dtSeconds   // 24 for day1, 48 for day2 (dtSeconds=3600)
  for (tFile, tArray) in zip(reader.offsets.file, reader.offsets.array) {
      if tArray < reader.skip { continue }          // NEVER writes lead < 24*k hours!
      if data[...].isNaN { continue }
      fileData[nTimePerFile * l + tFile] = data[...] // Overwrites with newest run having lead >= 24*k
  }
  ```
- **What this proves about the 9 specific questions:**
  1. **Internal meaning of `previous_day1`:** It is a chunked archive where each valid hour `t_valid` is overwritten by successive forecast runs **strictly as long as `t_valid - run_init >= 24h`**. Once a newer run has `t_valid - run_init < 24h`, `tArray < 24` skips that hour and leaves the earlier run permanently frozen.
  2. **Guaranteed run initialization bound:** Because `icon_global` runs 6-hourly (`00Z, 06Z, 12Z, 18Z`), the run frozen in `previous_day{k}` for valid hour `t_valid` is **necessarily initialized at `run_init <= floor_6h(t_valid - 24*k)`** — i.e., **between `24*k` and `24*k + 5` hours BEFORE `t_valid`** (assuming no missed run; a missed run makes `run_init` even earlier/older, never newer!).
  3. **Handling of 6-hourly update cycles:** Each 6-hourly run advances the frozen boundary by 6 hours (`00Z` freezes `00..05Z` of day `d+k`, `06Z` freezes `06..11Z`, etc.).
  4. **ICON Global operational init → publication latency (DWD + Open-Meteo):**
     - *Empirically measured present-day (`api.open-meteo.com/data/dwd_icon/static/meta.json` & `dwd_icon_global_native/static/meta.json`):*
       - `last_run_initialisation_time`: `2026-12-18 18:00:00 UTC`
       - `last_run_modification_time`: `2026-12-18 22:02:28 UTC` (**+242.5 min = 4.04 hours**)
       - `last_run_availability_time`: `2026-12-18 22:02:28 UTC` (**+242.5 min = 4.04 hours**)
     - *Officially documented multi-server sync delay (`open-meteo.com/en/docs/model-updates`):* Open-Meteo recommends adding **+10 minutes** after `last_run_availability_time` for eventual consistency across redundant servers → **total typical init → API availability ≈ `4.2 hours`** (consistent with DWD's operational ICON-Global release schedule of ~3–3.5h after run init plus Open-Meteo download/conversion).
  5. **Additional Open-Meteo processing latency for `previous_day{k}`:** `GenericVariableHandle.swift` runs `onlyGeneratePreviousDays: true` immediately after the primary chunk conversion in the same ingestion job (adding minutes, not hours).
  6. **Backfilling / retrospective replacement:** `OmFileSplitter.swift` writes sequentially as runs arrive; Open-Meteo docs note historical coverage may occasionally be reconstructed/backfilled on request, and **no audit log proves whether any single Dec 2025–Jan 2026 chunk was backfilled**. However, backfilling from a specific upstream ICON run still enforces `tArray >= 24*k`, preserving `run_init <= t_valid - 24*k` (it cannot leak future atmosphere, only obscure whether that historical run had experienced a multi-hour DWD operational outage).
  7. **Recoverability of exact Dec 2025–Jan 2026 publication/ingestion timestamps:** **NOT RECOVERABLE.** `OmFileSplitter.swift:483` only began storing `forecast_reference_time` inside `.om` files in commit `2518fbfb` (`2026-11-25`, 10 months after our winter cohort), and neither the Previous Runs JSON API nor `meta.json` exposes per-hour historical publication timestamps.
  8. **Is our 6-hour nominal buffer defensible?** **YES, with one well-characterized tail caveat:**
     - Nominal constraint: `t_valid - 24*k <= t_pred - 6h`.
     - Actual run initialization: `run_init <= floor_6h(t_valid - 24*k) <= t_pred - 6h` (on average `t_pred - 8.5h`, range `6.0h` to `11.0h` before `t_pred`!).
     - Subtracting measured `~4.2h` init→availability latency leaves **`+1.8h` to `+6.8h` of real publication headroom** under normal DWD/Open-Meteo operation.
     - *Residual risk:* Only if DWD or Open-Meteo experienced a **> 1.8h delay beyond normal 4.2h** (i.e., total init→API lag > 6h) *and* a prediction occurred near the exact `h = 18h` boundary on an exact 6-hourly hour (`00/06/12/18Z`) could a `6h`-margin sample have been published slightly after `t_pred`. Across `dest_eta`, only **`0.82%` of train+val samples** even have `15h < h <= 18h`, and **0%** of current-station or `dest_now` samples (`margin >= 24h`) are ever near this boundary.
  9. **Would an alternative safety margin materially improve confidence?** Increasing the safety margin from `6h` to `9h` gives **`~4.8h–9.8h` post-publication headroom** (surviving even a severe 5-hour DWD outage!) at a very small cost (`1.22%` of `dest_eta` rows shift `day1 -> day2`; `0.0007%` of `route_mid` rows; **0% coverage loss**). See §2 below.

### 1.2 Epistemic Classification Summary

| Evidence Tier | Specific Facts |
|---|---|
| **Independently verified historical timestamps** | None available for Dec 2025–Jan 2026 forecast publication or IEM METAR receipt. |
| **Verified open-source implementation mechanics** | `OmFileSplitter.swift:369,451-458` enforces `skip = 24*k` hours, guaranteeing `run_init <= floor_6h(t_valid - 24*k)` for every stored `previous_day{k}` value. |
| **Officially documented operational schedules** | ICON Global updates every 6h (`update_interval_seconds=21600`); Open-Meteo recommends `+10 min` post-availability buffer for redundant server sync. |
| **Empirically measured present-day availability** | Live `meta.json` (`2026-12-18 18:00Z` run): `init -> availability = 4.04 hours` (`242.5 min`). Live AWC METARs (`n=400`, 28h span `2026-12-17 22:30Z..2026-12-19 02:30Z` capped at AWC's 400-record limit): median `5.54 min`, p95 `28.40 min`, `96.25% <= 30 min`. |
| **Conservative engineering assumptions** | Historical Dec 2025–Jan 2026 ICON publication latency was similar to present-day `~4.2h` (covered by `6h` nominal / `6–11h` actual init buffer), and historical METAR receipt lag resembled present-day AWC distribution (covered by `30m` primary + `0/30/60m` W6 sweep). |
| **Information that remains unknown** | Whether any individual Dec 2025–Jan 2026 ICON run suffered a multi-hour DWD/Open-Meteo outage, whether any chunk was backfilled, and exact historical receipt timestamps of IEM Indian METARs. |

---

## 2. Forecast Safety-Margin Sensitivity (`safety_margin_sensitivity.csv`)

Read-only evaluation covering **destination ETA (`dest_eta`) and route midpoint (`route_mid`) forecasts** across all 3,108,366 train + 1,518,787 validation rows (`02_safety_margin_sensitivity.py`; zero existing files modified, zero test/target access).  
*(Scope note: Multi-point route aggregates — Group R2 — were **not** independently recomputed at every safety margin; because every intermediate stop precedes the destination ETA, destination ETA bounds the worst-case horizon impact.)*

| Split | Scope | Safety Margin | `day1` Max `h` | `day1` Rows (`%`) | `day2` Rows (`%`) | Unavailable (`> day2`) | Changed vs. `6h` (`%`) | Changed Temp MAE (°C) | WMO Fog Flips | Potential-Fog Flips |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Train** | `dest_eta` | `3h` | `21h` | 3,091,519 (99.46%) | 16,847 (0.54%) | **0** | 22,336 (0.72%) | 0.614 | 1,575 | 2,111 |
| **Train** | `dest_eta` | **`6h` (current)** | **`18h`** | **3,069,183 (98.74%)** | **39,183 (1.26%)** | **0** | **0 (0.00%)** | — | 0 | 0 |
| **Train** | `dest_eta` | `9h` | `15h` | 3,031,350 (97.52%) | 77,016 (2.48%) | **0** | 37,833 (1.22%) | 0.637 | 2,870 | 3,434 |
| **Train** | `dest_eta` | `12h` | `12h` | 2,960,963 (95.26%) | 147,403 (4.74%) | **0** | 108,220 (3.48%) | 0.641 | 8,546 | 10,640 |
| **Validation** | `dest_eta` | `3h` | `21h` | 1,510,829 (99.48%) | 7,958 (0.52%) | **0** | 10,632 (0.70%) | 0.682 | 1,478 | 581 |
| **Validation** | `dest_eta` | **`6h` (current)** | **`18h`** | **1,500,197 (98.78%)** | **18,590 (1.22%)** | **0** | **0 (0.00%)** | — | 0 | 0 |
| **Validation** | `dest_eta` | `9h` | `15h` | 1,481,919 (97.57%) | 36,868 (2.43%) | **0** | 18,278 (1.20%) | 0.674 | 2,311 | 1,249 |
| **Validation** | `dest_eta` | `12h` | `12h` | 1,447,109 (95.28%) | 71,678 (4.72%) | **0** | 53,088 (3.50%) | 0.681 | 6,684 | 4,460 |
| **Train** | `route_mid` | `3h` / **`6h`** | `21h` / `18h` | 2,723,951 (87.63%) | 0 (0.00%) | **0** | 0 (0.00%) | — | 0 | 0 |
| **Train** | `route_mid` | `9h` | `15h` | 2,723,928 (87.63%) | 23 (0.001%) | **0** | 23 (0.0007%) | 0.596 | 0 | 1 |
| **Train** | `route_mid` | `12h` | `12h` | 2,719,614 (87.49%) | 4,337 (0.14%) | **0** | 4,337 (0.14%) | 0.657 | 245 | 386 |
| **Validation** | `route_mid` | `3h` / **`6h`** | `21h` / `18h` | 1,317,751 (86.76%) | 0 (0.00%) | **0** | 0 (0.00%) | — | 0 | 0 |
| **Validation** | `route_mid` | `9h` | `15h` | 1,317,741 (86.76%) | 10 (0.001%) | **0** | 10 (0.0007%) | 0.720 | 2 | 3 |
| **Validation** | `route_mid` | `12h` | `12h` | 1,315,666 (86.63%) | 2,085 (0.14%) | **0** | 2,085 (0.14%) | 0.673 | 194 | 218 |

**Key conclusions:**
1. **Zero coverage loss at ANY tested margin (`3h..12h`)** — even at `12h` (`day2` max horizon `36h`), every single train and validation sample (max ETA horizon `31.15h`) stays within `day1`/`day2` (`0` rows require `day3`).
2. **Current `6h` margin is defensible and need NOT force a dataset rebuild now:** Only `1.21%` of `dest_eta` rows and `0.0007%` of `route_mid` rows differ between `6h` and `9h` (with modest `~0.65 °C` MAE on that 1.2% slice), and under `OmFileSplitter` mechanics `6h` nominal already provides `6–11h` from actual `run_init` (`~1.8–6.8h` past `4.2h` typical availability). If you ever rebuild post-hackathon for ultra-strict audit safety, moving to `9h` costs essentially nothing (`0%` coverage loss, `1.2%` of rows shifted to `day2`).

---

## 3. METAR Dissemination Latency Investigation (`metar_latency_investigation.csv`)

### 3.1 Historical Receipt-Timestamp Recoverability

- **Weather V1 IEM archive (`observations.parquet`, `n=12,056` pre-B2 rows):** `receipt_at_utc` is **100% null**. IEM's ASOS/METAR download CGI (`asos.py`) and live currents API (`api/1/currents.json`, probed in `iem_currents_vidp.json`) expose only observation valid time (`valid` / `utc_valid`), never network receipt time.
- **Public archives checked (NOAA NCEI ISD, IEM ASOS, Ogimet, AWC):** None provide downloadable historical `receiptTime` archives for Indian ICAO stations in Dec 2025–Jan 2026 (NOAA AWC retains `receiptTime` in its live operational API only for recent rolling windows — hours/days, not year-old archives).
- **Conclusion:** Historical METAR receipt timestamps for Dec 2025–Jan 2026 are **UNAVAILABLE** from public free sources.

### 3.2 Empirical Live Measurement via NOAA Aviation Weather Center (`aviationweather.gov/api/data/metar`)

We executed **2 AWC API calls** (requesting `hours=24` and `hours=48` across all 13 Weather V1 Indian airports) plus **1 IEM live JSON probe** (total **3 of 5 METAR budget**). Crucially, AWC returns **both `obsTime` (METAR observation timestamp) and `receiptTime` (exact UTC timestamp when NOAA AWC's gateway ingested the WMO GTS/AFTN bulletin)** — allowing direct measurement of dissemination latency (`receiptTime - obsTime`) without subtracting request time!

**Coverage window caveat:** Although the second AWC request specified `hours=48`, the response hit **AWC's 400-record API response limit**, so the returned `n = 400` observations actually span **28.0 hours** (`2026-12-17 22:30:00 UTC` through `2026-12-19 02:30:00 UTC`) across 11 of 13 Indian airports (`VERB` and `VILD` returned 0 reports in this window). It is **not** a complete 48-hour window.

**Measured `receiptTime - obsTime` across `n = 400` live reports (28.0h actual span, `2026-12-17 22:30Z..2026-12-19 02:30Z`, 11 of 13 airports reporting):**

| Group | `n` | Min | p25 | Median | Mean | p75 | p90 | p95 | Max | `<= 10m` | `<= 15m` | `<= 30m` | `<= 60m` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **All returned reports (28h span, 400-record cap, 11 airports)** | **400** | 0.36m | 4.51m | **5.54m** | 11.26m | 18.44m | 20.55m | **28.40m** | 240.64m* | 63.0% | 67.5% | **96.25%** | **99.50%** |
| **24h subset — Routine METAR (non-COR)** | 331 | 0.36m | 4.40m | **5.52m** | 10.28m | 18.28m | 20.55m | 28.39m | 58.75m | 65.6% | 71.0% | **96.68%** | **100.0%** |
| **24h subset — `COR` (corrected)** | 8 | 5.71m | 18.47m | **18.67m** | 17.56m | 19.28m | 20.72m | 20.89m | 21.07m | 12.5% | 12.5% | **100.0%** | **100.0%** |
| **28h returned sample — `SPECI`** | 0 | — | — | — | — | — | — | — | — | — | — | — | — |
| **VIDP (Delhi IGI, 24h)** | 48 | 2.20m | 2.40m | **5.35m** | 7.57m | 5.54m | 18.48m | 18.52m | 48.23m | 81.3% | 81.3% | **97.92%** | 100.0% |
| **VILK (Lucknow, 24h)** | 47 | 2.21m | 3.55m | **5.85m** | 11.67m | 18.60m | 20.71m | 24.97m | 32.29m | 51.1% | 51.1% | **97.87%** | 100.0% |
| **VIAR (Amritsar, 24h)** | 48 | 2.60m | 4.60m | **5.54m** | 9.87m | 12.08m | 20.67m | 24.84m | 38.32m | 62.5% | 81.3% | **97.92%** | 100.0% |
| **VEBN (Varanasi, 24h)** | 24 | 4.36m | 5.41m | **5.48m** | 12.39m | 13.03m | 28.56m | 37.03m | 58.75m | 70.8% | 75.0% | **91.67%** | 100.0% |
| **VIDD (Safdarjung, 24h)** | 32 | 2.28m | 4.46m | **6.59m** | 13.44m | 20.46m | 28.42m | 43.87m | 58.62m | 68.8% | 68.8% | **90.62%** | 100.0% |

*\*One outlier out of 400 reports (`VIDP 180100Z`) had `receiptTime - obsTime = 240.64 min` (delayed retransmission/late bulletin), and one (`VILK 180100Z`) had `62.35 min`; 398/400 arrived within 60 min.*

**Notable operational pattern:**
- Indian airports follow a **30-minute routine METAR cycle** (`:00` and `:30` — confirmed by `99.68%` of our 12,056 pre-B2 Weather V1 historical rows falling on `:00`/`:30`, with `0` `SPECI`-prefixed reports and `134` `COR` reports).
- Bimodal AWC receipt clusters appear around **~4–6 min** (direct GTS transmission) and **~18–21 min** (including 8 of 9 `COR` corrected reports across the 28h sample, whose 24h median lag is `18.67 min` vs `5.52 min` for routine non-COR METARs — showing that corrected reports arrive ~13 min later!).
- **Assessment of our `Delta = 30 min` primary assumption:** **Strongly supported as a conservative primary choice.** `30 minutes` exceeds the **95th percentile (`28.40 min`)** of live Indian METAR dissemination latency in the 28h AWC sample, covers **96.25% of all returned reports** and **100% of 24h `COR` reports** (8/9 in the 28h sample; the 9th was `33.08 min`), while avoiding the coverage drop of `60 min`. Because a 28h present-day sample cannot prove historical Dec 2025–Jan 2026 network conditions, retaining the **W6 sensitivity experiment (`Delta ∈ {0, 30, 60}m`)** remains essential.
