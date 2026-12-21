# Fog Mode V2 — Stage 2C: Whole-Journey Temporal Split & Independent Stage 2 Validation

> **Historical study.** This document records the earlier 158-train Northern Railway pipeline at Stage 2C (`485,453` pairs across `5,750` journeys, including `126,490` earlier test-split pairs). Its split counts, retrospective lead checks, and `93.85%` missing terminal-label diagnostics describe that earlier cohort and do **not** represent V2.2 split counts or V2.2 test scoring. For released splits see [V2.2/Release/README.md](../V2.2/Release/README.md); for the serving model and current evaluation see [models/README.md](../models/README.md) and [docs/research-history.md](research-history.md).

**Project:** Fog Mode — Indian Railways Delay Prediction (Northern Railway focus)  
**Stage:** Stage 2C — Whole-journey temporal splitting (`B1 = 2026-01-01 00:00:00+05:30`, `B2 = 2026-01-16 00:00:00+05:30`) and standalone independent validation of complete Stage 2 outputs (`2A`, `2B`, `2C`). *(Historical stage status at Stage 2C completion: no models were trained or evaluated here; Stage 3 modeling subsequently ran on the superseding V2.2 release in [models/README.md](../models/README.md).)*
**Scripts:** `scripts/v2/stage2c_temporal_split.py`, `scripts/v2/validate_stage2.py` *(zero imports from splitter)*, `scripts/v2/test_stage2c_and_validate.py`  
**Reproduction commands:**
```powershell
py scripts/v2/stage2c_temporal_split.py
py scripts/v2/validate_stage2.py --splits-dir data/v2/stage2/splits
```
**Environment:** Python `3.14.6` · Windows-11 · pandas `3.1.1` · numpy `2.5.4` · pyarrow `26.0.1`

---

## 1. Upstream Checksum Verification & Step 1a Key Conversion Audit

All upstream checksum manifests passed 100% on raw bytes before split assignment:
- V1 `data/SHA256SUMS`: `82 / 82` passed (read-only verification).
- Stage 1 `data/v2/metadata/SHA256SUMS.stage1`: `6 / 6` passed (relative to `data/v2/`).
- Stage 2A `data/v2/metadata/stage2/SHA256SUMS.stage2a`: `11 / 11` passed (relative to repo root).
- Stage 2B `data/v2/metadata/stage2/SHA256SUMS.stage2b`: `12 / 12` passed (relative to repo root).

**Step 1a independent verification:**
- 1:1 key map verified across all `158,306` Stage 2A observations and `6,894` journeys (bijection between legacy `train_no_date` and canonical `train_no|date`).
- Independent downstream pair re-enumeration from Stage 2A matched Stage 2B identically on IDs and timestamps: `485,702` candidate pairs (`B01`), `249` rejected (`y.a <= x.t`), `485,453` accepted (`B02`).
- Confirmed **`0`** stale triggers in `X` (both via 2A flag and independent suffix-minimum downstream report check on full all-zone Stage 1 `R`), **`637`** samples targeting destinations that were stale as triggers (retained in `Y`, flagged audit-only), **`5,768`** unique pass-through audit candidates (`4,645` inferred, `1,008` missing timetable evidence, `97` unmatched WTT, `18` PTT; `0` in `X`/`Y`), and **`11,351`** accepted segments crossing an `UNKNOWN` zone.

---

## 2. Boundary Definition, Synthetic Unit Tests & Split Counts

Temporal boundaries in `Asia/Kolkata` (`+05:30`) applied to whole journeys `(first_t = min(prediction_timestamp_ist), last_t = max(destination_reported_at_ist))` without rounding to dates:
- `train`: `last_t < B1` (`2026-01-01 00:00:00+05:30`)
- `validation`: `first_t >= B1` and `last_t < B2` (`2026-01-16 00:00:00+05:30`)
- `test`: `first_t >= B2` (preserves all `51` February 2026 completions of January starts)
- `boundary_quarantine`: any journey straddling `B1` (`28` journeys) or `B2` (`29` journeys); `0` straddle both.

### 2.1 Synthetic Microsecond Boundary Tests (`7 / 7 PASS`, Executed Before Real Data)

| Case (`u = 1 µs`) | `first_t` | `last_t` | Expected | Measured | Status |
|---|---|---|---|---|---|
| `B1 - 2u .. B1 - u` | `2025-12-31 23:59:59.999998+05:30` | `2025-12-31 23:59:59.999999+05:30` | `train` | `train` | PASS |
| `B1 - u .. B1` | `2025-12-31 23:59:59.999999+05:30` | `2026-01-01 00:00:00+05:30` | `boundary_quarantine` (`spans_B1`) | `boundary_quarantine` (`spans_B1`) | PASS |
| `B1 .. B1 + u` | `2026-01-01 00:00:00+05:30` | `2026-01-01 00:00:00.000001+05:30` | `validation` | `validation` | PASS |
| `B2 - 2u .. B2 - u` | `2026-01-15 23:59:59.999998+05:30` | `2026-01-15 23:59:59.999999+05:30` | `validation` | `validation` | PASS |
| `B2 - u .. B2` | `2026-01-15 23:59:59.999999+05:30` | `2026-01-16 00:00:00+05:30` | `boundary_quarantine` (`spans_B2`) | `boundary_quarantine` (`spans_B2`) | PASS |
| `B2 .. B2 + u` | `2026-01-16 00:00:00+05:30` | `2026-01-16 00:00:00.000001+05:30` | `test` | `test` | PASS |
| `B1 - u .. B2 + u` | `2025-12-31 23:59:59.999999+05:30` | `2026-01-16 00:00:00.000001+05:30` | `boundary_quarantine` (`spans_B1_and_B2`) | `boundary_quarantine` (`spans_B1_and_B2`) | PASS |

### 2.2 Measured Split Table & Exact Source Timestamp Ranges

| Split | Samples | Triggers | Destination Events | Journeys | Trains | Overdue (`y.s <= x.t`) | Train `12004` | Min Prediction Time (IST) | Max Label Report Time (IST) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **train** | **235,402** | 28,349 | **28,371** | **2,814** | 134 | **30,708** | **29** | `2025-12-01 03:26:51.864562+05:30` | `2025-12-31 23:45:42.309072+05:30` |
| **validation** | **114,233** | 13,876 | **13,894** | **1,375** | 136 | **14,595** | **15** | `2026-01-01 00:04:20.112964+05:30` | `2026-01-15 23:56:00.224403+05:30` |
| **test** | **126,490** | 15,162 | **15,174** | **1,504** | 137 | **13,878** | **16** | `2026-01-16 00:00:01.881173+05:30` | `2026-02-02 09:36:33.120677+05:30` |
| **boundary_quarantine** | **9,328** | 856 | **860** | **57** | 39 | **1,354** | **0** | `2025-12-30 17:56:51.017739+05:30` | `2026-01-16 19:10:03.179401+05:30` |
| **Total (All Stage 2B)** | **485,453** | **58,243** | **58,299** | **5,750** | **137** | **60,535** | **60** | `2025-12-01 03:26:51.864562+05:30` | `2026-02-02 09:36:33.120677+05:30` |
| **Excl. Quarantine** | **476,125** | **57,387** | **57,439** | **5,693** | **137** | **59,181** | **60** | — | — |

*(Excluding quarantine: `292` current stations, **`282`** destination stations, **`60`** train `12004` `GZB → ON` samples.)*

### 2.3 All Six Pairwise Split Intersections (Standalone Validator)

| Pairwise Comparison | `sample_id` | `journey_id` | `trigger_id` | `destination_event_id` | Status |
|---|---:|---:|---:|---:|---|
| `train` vs `validation` | **0** | **0** | **0** | **0** | PASS |
| `train` vs `test` | **0** | **0** | **0** | **0** | PASS |
| `train` vs `boundary_quarantine` | **0** | **0** | **0** | **0** | PASS |
| `validation` vs `test` | **0** | **0** | **0** | **0** | PASS |
| `validation` vs `boundary_quarantine` | **0** | **0** | **0** | **0** | PASS |
| `test` vs `boundary_quarantine` | **0** | **0** | **0** | **0** | PASS |

### 2.4 Standalone Validator (`validate_stage2.py`) & Negative Mutation Tests (`5 / 5 Caught`)

`validate_stage2.py` (strictly zero imports from `stage2c_temporal_split.py`) passed on both the temporary staging directory and the final `data/v2/stage2/splits/` directory:
- Verified exact 4-file reconstruction of Stage 2B (`235,402 + 114,233 + 126,490 + 9,328 = 485,453`), `train.last_t < B1`, `B1 <= validation.first_t` & `validation.last_t < B2`, `test.first_t >= B2`, and every quarantined journey straddling `B1` or `B2`.
- Recomputed both signed targets from source timestamps (`atol = 1e-8`, `rtol = 0`), confirmed no missing targets and no clipping, verified context allowlist and `column_policy.json`, and confirmed `0` stale trigger violations via independent suffix-minimum downstream report time across all-zone Stage 1 `R`.
- **All 5 in-memory negative mutation tests caught for the exact intended reason:**
  1. `1_duplicated_sample_id` → caught `Duplicated sample_id detected in sample_split_manifest`
  2. `2_journey_assigned_to_two_splits` → caught `Journey assigned to multiple splits`
  3. `3_forbidden_departed_column` → caught `Forbidden column(s) found in prediction_context: ['departed']`
  4. `4_destination_arriving_at_cutoff` → caught `x.t < y.a violated`
  5. `5_corrupted_target` → caught `target_arrival_delay_min corrupted vs timestamps`

---

## 3. Descriptive Coverage Reports Per Split

### 3.1 Station Coverage, Unseen Combinations & Edge Flags

| Metric | `train` | `validation` | `test` | `boundary_quarantine` |
|---|---:|---:|---:|---:|
| IST prediction days covered | 31 (`Dec 1–31`) | 15 (`Jan 1–15`) | 18 (`Jan 16–Feb 2`) | 5 (`Dec 30–Jan 16`) |
| Current / Destination stations | `292` / `282` | `276` / `266` | `276` / `266` | `167` / `163` |
| Current / Dest train–station combos | `1,420` / `1,418` | `1,432` / `1,431` | `1,441` / `1,440` | `586` / `590` |
| Trains unseen in `train` | — | `2` | `3` | — |
| Current / Dest stations unseen in `train` | — | `0` / `0` | `0` / `0` | — |
| Current / Dest train–station combos unseen in `train` | — | `42` (`1,511` samples) / `44` (`990` samples) | `51` (`1,690` samples) / `53` (`1,097` samples) | — |
| Missing `remaining_distance_km` | `0` | `0` | `0` | `0` |
| Known cross-zone segments (`zone_transition_count > 0`) | `3,571` | `1,768` | `2,044` | `194` |
| Early arrivals `< -30` min (current / target) | `322` / `257` | `203` / `146` | `150` / `152` | `0` / `0` |
| Severe delays `> 720` min (current / target) | `33` / `161` | `20` / `29` | `21` / `95` | `0` / `0` |

### 3.2 Signed `scheduled_remaining_min` Buckets (Verified Sum == Split Total)

| Split | `<=0` | `(0,30]` | `(30,60]` | `(60,120]` | `(120,240]` | `(240,360]` | `>360` | Sum |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **train** | 30,708 | 27,116 | 24,764 | 38,699 | 48,915 | 26,936 | 38,264 | **235,402** |
| **validation** | 14,595 | 12,975 | 12,006 | 18,434 | 23,003 | 12,878 | 20,342 | **114,233** |
| **test** | 13,878 | 14,357 | 13,140 | 20,343 | 25,805 | 14,856 | 24,111 | **126,490** |
| **boundary_quarantine** | 1,354 | 591 | 610 | 1,016 | 1,727 | 1,338 | 2,692 | **9,328** |

### 3.3 Quantiles Per Split (`min / p05 / median / p95 / max`)

| Metric | `train` | `validation` | `test` | `boundary_quarantine` |
|---|---|---|---|---|
| `current_delay_min` | `-169 / -4 / 18 / 160 / 1276` | `-103 / -5 / 18 / 146 / 1463` | `-83 / -5 / 16 / 127 / 1122` | `-27 / -4 / 31 / 193 / 622` |
| `target_arrival_delay_min` | `-71 / -2 / 33 / 205 / 1162` | `-113 / -2 / 34 / 207 / 1441` | `-136 / -2 / 31 / 176 / 1092` | `-26 / 3 / 78 / 261 / 626` |
| `target_delay_change_min` | `-189 / -25 / 9 / 101 / 593` | `-136 / -26 / 10 / 103 / 518` | `-164 / -25 / 9 / 93 / 560` | `-126 / -25 / 24 / 173 / 621` |
| `scheduled_remaining_min` | `-1101.5 / -54.3 / 113.7 / 641.3 / 1408.5` | `-1302.2 / -47.0 / 116.4 / 674.4 / 1408.0` | `-949.2 / -33.3 / 125.3 / 687.1 / 1407.1` | `-614.1 / -105.5 / 192.9 / 799.9 / 1383.1` |
| `actual_remaining_min` *(retrospective audit only)* | `0.09 / 18.5 / 158.4 / 738.5 / 1831.7` | `0.015 / 18.8 / 161.9 / 763.0 / 1684.0` | `0.18 / 19.1 / 166.7 / 767.2 / 1858.1` | `2.36 / 30.4 / 271.3 / 954.0 / 1879.1` |
| Samples per journey | `1 / 1 / 45 / 300 / 780` | `1 / 1 / 45 / 300 / 780` | `1 / 1 / 36 / 300 / 780` | `1 / 2.6 / 91 / 703 / 780` |
| Samples per destination event | `1 / 1 / 6 / 22 / 39` | `1 / 1 / 7 / 22 / 39` | `1 / 1 / 7 / 22 / 39` | `1 / 1 / 9 / 28 / 39` |

*(Full per-IST-prediction-day counts are preserved in `data/v2/metadata/stage2/stage2c_summary.json`. These diagnostics describe the earlier 485,453-pair NR cohort—including its `126,490` test-split pairs—strictly for integrity and coverage; they are never used for feature, threshold, or model selection and do not establish V2.2 test scoring.)*

---

## 4. Separate Retrospective Diagnostics (Step 7a — Audit Only, Earlier 485,453-Pair NR Study)

### 4.1 Exact Lead Seconds (`destination_actual_arrival_ist - prediction_timestamp_ist`) & Publication-Delay Stress Check

Because arrival labels have **1-minute resolution** (`:00` seconds) while `prediction_timestamp_ist` has microsecond precision, sub-minute lead intervals (`0 < seconds < 60`) are **precision-sensitive**.

| Scope | Total | `0 < s < 1` | `0 < s < 60` *(precision-sensitive)* | `0 < s < 300` | `0 < s < 900` | Still `> 0` after `+1m` delay | Still `> 0` after `+5m` delay | Still `> 0` after `+15m` delay |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **All (pre-quarantine)** | **485,453** | **1** | **51** | **1,173** | **15,605** | 485,402 (99.99%) | 484,280 (99.76%) | 469,848 (96.79%) |
| `train` | 235,402 | 0 | 26 | 580 | 7,864 | 235,376 | 234,822 | 227,538 |
| `validation` | 114,233 | 1 | 13 | 272 | 3,680 | 114,220 | 113,961 | 110,553 |
| `test` | 126,490 | 0 | 12 | 317 | 3,933 | 126,478 | 126,173 | 122,557 |
| `boundary_quarantine` | 9,328 | 0 | 0 | 4 | 128 | 9,328 | 9,324 | 9,200 |

- **Minimum recorded lead:** **`0.887154` seconds** on train `14738`, journey `14738|2026-01-04`, `SPZ → ISM` (`validation`, `sample_id=59eb3c6abcc294c1...`, `x.t = 2026-01-04 21:19:59.112846+05:30`, `y.a = 2026-01-04 21:20:00+05:30`). No samples are dropped based on future arrival times.

### 4.2 Concentration & `> 24`-Hour Delay Trace (`15558|2026-01-06 LKO → AY`)

- **Train concentration (before quarantine):** Trains **`13009`** (`39,668`, `8.17%`) and **`13010`** (`37,005`, `7.62%`) together account for **`76,673` samples (`15.79%`)** because their 40-stop NR corridors yield up to `780` pairs per journey (`C(40, 2)`). Top destination stations: `UMB` (`8,805`), `SPN` (`7,727`), `LKO` (`7,374`), `MB` (`7,062`), `BE` (`6,685`).
- **Absolute arrival delays `> 24` hours (`> 1,440` min):** Exactly **`1`** sample, **`1`** unique trigger event, and **`1`** unique destination event across all `485,453` pairs — `sample_id=c9df9f83dd2163b0...` on **`15558|2026-01-06` (`LKO → AY`, `validation`)**:
  - Full-journey calendar trace from Stage 1 `R` confirms a **genuine continuous ~20–26.5 hr progressive delay**, NOT a 1-day scraper jump:
    - Origin `ANVT`: scheduled `06 Jan 15:10` → actual `07 Jan 11:15` (`+1,205` min)
    - `ALJN` (`+1,387`), `TDL` (`+1,390`), `ETW` (`+1,403`), `CNB` (`+1,462`)
    - Trigger `LKO`: scheduled `06 Jan 22:10` → actual `07 Jan 22:33` (`+1,463` min, reported `07 Jan 22:47:10.63`)
    - Destination `AY`: scheduled `07 Jan 01:05` → actual `08 Jan 01:06` (`+1,441` min, reported `08 Jan 01:06:58.07`)
    - Continues monotonically through `MUR`, `BST`, `GKP` (`+1,460`), `BUG`, `RXL`, `SMI`, to `KML` (`08 Jan 13:30`, `+1,594` min).
  - Kept untouched per policy (never trim outliers without a separately approved source correction).

---

## 5. Limitations, Remaining Assumptions & Stage 3+ Join Contracts

### 5.1 Key Limitations & Epistemic Assumptions
1. **Correlated, non-independent samples:** `485,453` examples share `5,750` journeys and `58,299` destination events; per-sample unweighted loss/MAE overweights long multi-stop NR trains (`13009`/`13010` = `15.8%`).
2. **Missing terminal labels (`93.85%` in this 485,453-pair NR study):** Major NR hubs (`NDLS`, `DLI`, `ANVT`, `NZM`, `LKO`) have `0` reliable terminal arrivals (100% unreported schedule echoes); Stage 2 primary sets evaluate **intermediate** NR stops only.
3. **Origin ambiguity (`seq == 0`):** Excluded from primary set `E` because `66.9%` of verified origin departures occur after `reported_at_ist` and `1,936` reported origins lack `act_departure`.
4. **Two-month winter scope (`Dec 2025 – Jan 2026`):** Covers one winter fog season (`62` start dates); seasonal generalization across monsoon/summer or other years is unverified.
5. **Unverified timetable revisions & publication latencies:** Passing this audit proves structural, key, and mathematical consistency against recorded timestamps, **NOT** that `sch_arrival_ist` reflects an immutable versioned timetable or that `reported_at_ist` equals exact external consumer publication time. `route_context.parquet` remains unapproved for training until timetable availability is verified.

### 5.2 Future Stage 3+ Join & Cutoff Contracts
- **Split membership:** Join strictly by `sample_id` to `train_sample_ids.parquet`, `validation_sample_ids.parquet`, or `test_sample_ids.parquet` (exclude `boundary_quarantine.parquet` from train/val/test).
- **Historical delay priors / aggregates:** Join by `(train_no, station_code)` (and direction/route key where appropriate) using ONLY historical events whose **`destination_reported_at_ist < prediction_timestamp_ist`** (and strictly from training split when fitting static encoders/priors).
- **Weather observations & forecast vintages:** Join by `(station_code, prediction_timestamp_ist)` (for current stop) or `(destination_station_code, expected_arrival_time)` using ONLY weather observations or forecast model runs whose **issuance/publication timestamp `<= prediction_timestamp_ist`**.
- **Congestion / network state inputs:** Join by `(station_code or corridor_segment, prediction_timestamp_ist)` using ONLY peer-train reports whose **`reported_at_ist <= prediction_timestamp_ist`** (preserving all zones from Stage 1 `R` and pass-through audit metadata outside primary labels).

### 5.3 Recommended Evaluation Hierarchy (No Model Performance Computed Here)
To counter sample correlation and train-length concentration in future modeling stages, report all future metrics across four complementary granularities:
1. **Per-sample** (overall unweighted over `sample_id`).
2. **Per-journey** (aggregate error per `journey_id` first, then average across journeys so `13009`/`13010` do not dominate `12004`).
3. **Per-destination-event** (aggregate error per `destination_event_id` first so destinations with 39 upstream triggers receive equal weight to destinations with 1).
4. **By scheduled horizon bucket** (`<=0`, `(0,30]`, `(30,60]`, `(60,120]`, `(120,240]`, `(240,360]`, `>360` min `scheduled_remaining_min`), plus extreme-delay and unseen train–station slices.

**Historical milestone:** Stage 2C of the earlier 158-train NR pipeline stopped here. For the superseding V2.2 release and Stage 3 modeling outcomes, see [V2.2/Release/README.md](../V2.2/Release/README.md) and [models/README.md](../models/README.md).
