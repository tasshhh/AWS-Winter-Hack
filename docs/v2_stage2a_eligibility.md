# Fog Mode V2 — Stage 2A: Observation Eligibility, Stale Triggers & Special-Case Audits (`Fog_Mode_Stage_2A`)

> **Historical study.** This document records the earlier 158-train Northern Railway pipeline at Stage 2A (`485,453`-pair study). Its sample counts and stage status describe that run. For the released dataset splits see [V2.2/Release/README.md](../V2.2/Release/README.md); for the serving model and current evaluation see [models/README.md](../models/README.md) and [docs/research-history.md](research-history.md).

**Project:** Fog Mode — Indian Railways Delay Prediction (Northern Railway focus)  
**Stage:** Stage 2A (`Fog_Mode_Stage_2A`) — Primary observation eligibility (`A01`–`A09`), stale trigger removal, and separate origin/terminal audits. *(Historical stage status at Stage 2A completion: Stage 2B trigger–destination pairing had not yet started; subsequently completed in [v2_stage2b_prediction_samples.md](v2_stage2b_prediction_samples.md).)*
**Scripts:** `scripts/v2/stage2a_eligibility.py`, `scripts/v2/test_stage2a_eligibility.py`  
**Reproduction command:** `py scripts/v2/stage2a_eligibility.py`  
**Environment:** Python `3.14.6` · pandas `3.1.1` · numpy `2.5.4` · pyarrow `26.0.1`

---

## 1. Read-Only Inputs & Output Artifacts

### 1.1 Stage 1 Inputs (Verified Untouched)
- `data/v2/stage1/routes_reconstructed.parquet` (`158,306` rows across `6,894` journeys, `13,803,983` bytes, SHA-256 `bb5d9072f8ccaae1a2a3f09ddc58af6725963854c131272b9977068b99fdce04`)
- `data/v2/stage1/chronology_issues.parquet` (`965` events, `15` distinct hard-chronology journeys, `47,158` bytes, SHA-256 `01cffaf590201b5127057bea2b60e96f89d1d80e703381616a15147ab89885e0`)

### 1.2 Stage 2A Output Tables (`data/v2/stage2/eligibility/`) & Metadata (`data/v2/metadata/stage2/`)

| Path | Rows × Cols | Description |
|---|---:|---|
| `data/v2/stage2/eligibility/observation_eligibility.parquet` | `158,306` × `41` | Master table: one row per `R` observation with keys, sequences, original `a`/`s`/`t` timestamps, independent `pass_A01`–`pass_A09` flags, `first_failure`, `eligible_destination`, `stale`, `eligible_trigger`, and witness ID |
| `data/v2/stage2/eligibility/eligible_primary_triggers.parquet` | `64,264` × `41` | Exact filtered subset (`eligible_trigger == True`) |
| `data/v2/stage2/eligibility/eligible_primary_destinations.parquet` | `64,399` × `41` | Exact filtered subset (`eligible_destination == True`, i.e., set `E`) |
| `data/v2/stage2/eligibility/stale_triggers.parquet` | `135` × `24` | All `135` stale rows in `E` paired with highest-`z.i` witness details (`obs_id`, station, zone, sequence, arrival & report timestamps, witness count) |
| `data/v2/stage2/eligibility/excluded_observations.parquet` | `93,907` × `41` | Rows failing `A01`–`A09`, excluding stale-only cases (`93,907 + 64,399 = 158,306`) |
| `data/v2/stage2/eligibility/origin_eligibility_audit.parquet` | `6,894` × `31` | Separate audit of all `i == 1` origins with verified-departure vs `t` split, cutoff status, stale check, hypothetical downstream `E` pair counts, and limitations |
| `data/v2/stage2/eligibility/terminal_eligibility_audit.parquet` | `6,894` × `33` | Separate audit of all `i == last_seq` terminals with reliable/echo classification, `A04`–`A09` flags (omitting `A03`), hypothetical primary-trigger→terminal pair counts, and limitations |
| `data/v2/metadata/stage2/stage2a_summary.json` | — | Input hashes, environment versions, reload & unit test results, sequential + independent counts, BOY evidence, origin & terminal breakdowns |
| `data/v2/metadata/stage2/SHA256SUMS.stage2a` | — | Repository-relative SHA-256 checksums for all Stage 2A scripts, tests, report, summary, and Parquets |

---

## 2. Column Definitions (`observation_eligibility.parquet`)

| Column(s) | Type | Definition |
|---|---|---|
| `obs_id` | `int64` | Deterministic unique key `0..158,305` matching the 0-based row position in `routes_reconstructed.parquet` (`R`) |
| `journey_id` | `str` | `{train_no}_{date}` uniquely identifying each train run |
| `train_no`, `date`, `raw_csv_row_index` | `str`, `str`, `int64` | Train identifier, journey origin date (`YYYY-MM-DD`), and raw CSV line index |
| `station_code`, `station_name` | `str` | Reconciled station code and name |
| `original_seq`, `reconstructed_seq`, `last_seq` | `float64`, `Int64`, `Int64` | Raw route sequence, contiguous reconstructed stop index `i` (`1..last_seq`), and journey final sequence `last_seq` |
| `is_origin`, `is_terminal` | `bool` | `reconstructed_seq == 1` and `reconstructed_seq == last_seq` |
| `railway_zone`, `is_nr_zone` | `str`, `bool` | Reconciled railway zone and Northern Railway indicator |
| `halt_class`, `reported`, `origin_departure_status` | `string`, `int64`, `string` | Stage 1 halt classification, live-report indicator, and origin departure evidence category |
| `has_reference_zone_disagreement`, `dq_flags` | `bool`, `string` | Cross-reference zone disagreement indicator and semicolon-delimited Stage 1 data-quality tokens |
| `reliable_act_arrival_ist` (`a`), `sch_arrival_ist` (`s`), `reported_at_ist` (`t`) | `datetime64[us, Asia/Kolkata]` | Original Stage 1 IST timestamps used in `A06` and stale checks (`act_arrival_ist`, `reliable_act_departure_ist`, `sch_departure_ist`, `act_departure_ist` also retained under original names) |
| `pass_A01` .. `pass_A09` | `bool` | Independent evaluation of each rule `A01`–`A09` across all `158,306` rows of `R` |
| `first_failure` | `string` (nullable) | First rule failed in strict `A01 → A09` order (`<NA>` for all `64,399` rows in `E`) |
| `eligible_destination` | `bool` | `True` iff all `A01`–`A09` pass (set `E`, `64,399` rows) |
| `stale` | `bool` | `True` iff row is in `E` and has at least one qualifying downstream witness `z` in full `R` (`135` rows) |
| `eligible_trigger` | `bool` | `eligible_destination AND NOT stale` (`64,264` rows) |
| `stale_witness_obs_id`, `stale_witness_count` | `Int64`, `int64` | Witness `obs_id` with highest `z.i` (`<NA>` when not stale) and total qualifying witness count |

---

## 3. Primary Eligibility Waterfall (`A01`–`A09`)

Both **sequential waterfall** counts (applied in order `A01 → A09`) and **independent** pass/fail counts (each rule evaluated standalone across all `158,306` rows of `R`) are recorded below:

| Code | Keep When | Sequential Before | Removed at Step | Sequential Remaining | Independent Pass (of 158,306) | Independent Fail (of 158,306) |
|---|---|---:|---:|---:|---:|---:|
| **A01** | `i` (`reconstructed_seq`) is present | 158,306 | 6,687 | **151,619** | 151,619 | 6,687 |
| **A02** | `i > 1` (exclude origins) | 151,619 | 6,894 | **144,725** | 144,725 | 13,581 |
| **A03** | `i < last_seq` (exclude terminals) | 144,725 | 6,894 | **137,831** | 144,725 | 13,581 |
| **A04** | `railway_zone == 'NR'` and `is_nr_zone == True` | 137,831 | 66,223 | **71,608** | 84,780 | 73,526 |
| **A05** | `halt_class == 'confirmed_scheduled_halt'` and `reported == 1` | 71,608 | 6,089 | **65,519** | 134,104 | 24,202 |
| **A06** | `a`, `s`, and `t` are present and `t >= a` | 65,519 | 4 | **65,515** | 134,100 | 24,206 |
| **A07** | `has_reference_zone_disagreement == False` | 65,515 | 840 | **64,675** | 157,429 | 877 |
| **A08** | Neither `duplicate_shadow_schedule_conflict` nor `duplicate_shadow_seq_conflict` whole token present | 64,675 | **49** | **64,626** | 158,101 | **205** |
| **A09** | `journey_id` is outside the 15-journey hard chronology set | 64,626 | 227 | **64,399** | 157,664 | 642 |

**Verified Checks:**
- **Set `E` (`eligible_destination == True`):** **`64,399`** rows (`100%` of `A01`–`A09` survivors; no requirement for an earlier trigger).
- **Excluded (`excluded_observations.parquet`):** **`93,907`** rows (`93,907 + 64,399 = 158,306`; stale-only cases are NOT in `excluded_observations`).
- **A08 verification:** Whole semicolon-delimited token matching removes exactly **`49`** rows at step A08; global conflict token count across all of `R` is exactly **`205`** (`duplicate_shadow_quarantined` without conflict is intentionally NOT excluded).
- **A09 hard set (`15` journeys):** `11123_2025-12-31`, `12426_2025-12-06`, `12426_2026-01-08`, `12627_2026-01-02`, `13237_2025-12-02`, `13237_2025-12-27`, `14235_2026-01-18`, `14631_2026-01-17`, `14674_2025-12-30`, `14738_2025-12-13`, `16318_2025-12-01`, `16318_2025-12-08`, `16318_2025-12-15`, `16318_2025-12-22`, `16318_2025-12-29`.

---

## 4. Stale Trigger Removal & Train `12371` (`2026-01-12`) `BOY` Evidence

For each observation `x` in `E` (`64,399` rows), we search the **full `R`** (`158,306` rows — including non-NR, terminal, and otherwise ineligible stops, while strictly requiring `z.reported == 1` so unreported rows never infer staleness) for any witness `z` on the same `journey_id` with:
- `z.i > x.i`
- `z.a` (`reliable_act_arrival_ist`) and `z.t` (`reported_at_ist`) non-missing
- `z.a <= z.t <= x.t`

When one or more witnesses match, `x` is marked `stale = True` and the witness with the **highest `z.i`** is saved.

| Metric | Measured Count |
|---|---:|
| Eligible primary destinations (`E`) | **64,399** |
| Stale triggers removed (`stale == True`) | **135** |
| Eligible primary triggers (`eligible_trigger = E AND NOT stale`) | **64,264** |
| Triggers that are destinations (`triggers ⊆ E`) | **64,264 / 64,264** (100%) |
| Stale triggers retained as destination candidates (`stale ⊆ E`) | **135 / 135** (100%) |
| Highest-`z.i` witnesses located **outside `E`** | **12** (incl. **3** non-NR: `2` `NWR`, `1` `ECR`) |
| Witness count per stale row (`1 / 2 / 3 / 4 / 5 / 14`) | `91 / 31 / 7 / 4 / 1 / 1` |

### 4.1 Verified Case Study: Train `12371` on `2026-01-12` (`BOY` vs. `MBDP`)

| Role | `obs_id` | Seq `i` | Station | Zone | `reliable_act_arrival_ist` (`a`) | `reported_at_ist` (`t`) | Eligibility |
|---|---:|---:|---|---|---|---|---|
| **Stale observation `x`** | `33373` | `10` | `BOY` (BHADOHI) | `NR` | `2026-01-12 19:51:00+05:30` | `2026-01-12 22:57:22.970735+05:30` | `eligible_destination = True`, `stale = True`, `eligible_trigger = False` |
| **Qualifying witness `z`** | `33374` | `11` | `MBDP` (MAA BELHA DEVI DHAM PRATAPGARH JN) | `NR` | `2026-01-12 21:00:00+05:30` | `2026-01-12 22:50:09.341140+05:30` | `z.i (11) > x.i (10)` and `z.a (21:00) <= z.t (22:50:09) <= x.t (22:57:22)` |

Because downstream `MBDP` had already arrived (`21:00`) and reported (`22:50:09`) more than 7 minutes **before** `BOY` filed its late report (`22:57:22`), `BOY` cannot serve as a fresh real-time trigger (`eligible_trigger = False`), yet its `19:51` arrival remains a valid historical destination (`eligible_destination = True`) for earlier upstream triggers (e.g., `BSB` at `seq=9`).

### 4.2 Synthetic Boundary Tie Verification (`test_synthetic_stale_tie_exact_vs_plus_one_second`)
Unit test `test_stage2a_eligibility.py` explicitly verifies both tie boundaries:
- When `z.t == x.t` (`07:10:00 == 07:10:00`), `x` **is** marked `stale = True`, `eligible_trigger = False`, `eligible_destination = True`.
- When `z.t == x.t + 1s` (`07:10:01 > 07:10:00`), `x` is **NOT** stale (`stale = False`, `eligible_trigger = True`).

---

## 5. Special-Case Audits (Excluded from Primary Set `E`)

### 5.1 Origin Station Audit (`origin_eligibility_audit.parquet`, `i == 1`, `6,894` Rows)

All `6,894` origins are audited separately and **never** added to `E` or saved as primary samples. Arrival timestamps are **never** copied into departure columns.

**Breakdown by `origin_departure_status`:**
- `verified_actual_departure`: **`3,418`**
  - `departure <= t`: **`1,133`** *(NOTE: `departure <= t` does NOT prove departure was published at `t`; reported descriptively as hypothetical only)*
  - `departure > t`: **`2,285`** *(unavailable: future-departure leakage relative to `t`)*
  - `t` missing: **`0`**
- `reported_origin_arrival_only_dep_missing`: **`1,936`** *(all `1,936` satisfy `a <= t`; actual departure is missing and NOT imputed from arrival)*
- `scheduled_departure_only`: **`1,517`** *(unavailable: unreported origin)*
- `unreported_apparent_departure_unverified`: **`23`** *(unavailable: unreported origin with unverified apparent departure)*

**Descriptive Hypothetical Downstream `E` Pair Counts (same journey, `dest.i > 1`, `dest.a > origin.t`, same stale check against full `R`):**

| Origin Audit Group | Rows | NR Rows | Cutoff Available? | Stale (of Cutoff) | Non-Stale Cutoff Rows | Hypothetical `Origin→E` Pairs (All Zones) | Hypothetical `Origin→E` Pairs (NR Origins) | Availability / Limitation |
|---|---:|---:|:---:|---:|---:|---:|---:|---|
| `verified_actual_departure_dep_le_t` | 1,133 | 523 | Yes (`t`) | 15 | 1,118 | 11,089 | 6,360 | Hypothetical only; `dep <= t` does not prove publication of departure at `t` |
| `reported_origin_arrival_only_a_le_t` | 1,936 | 1,361 | Yes (`t`) | 5 | 1,931 | 14,066 | 9,435 | Hypothetical only; actual departure missing (not copied from arrival) |
| `verified_actual_departure_dep_gt_t` | 2,285 | 1,389 | **No** | — | 0 | Unavailable | Unavailable | Verified actual departure occurred *after* `reported_at_ist` |
| `scheduled_departure_only` | 1,517 | 957 | **No** | — | 0 | Unavailable | Unavailable | Unreported origin; no live cutoff `t` |
| `unreported_apparent_departure_unverified` | 23 | 10 | **No** | — | 0 | Unavailable | Unavailable | Unreported origin; unverified apparent departure, no `t` |
| **Total** | **6,894** | **4,240** | `3,069` yes / `3,825` no | **20** | **3,049** | **25,155** | **15,795** | Never saved as primary samples |

### 5.2 Terminal Station Audit (`terminal_eligibility_audit.parquet`, `i == last_seq`, `6,894` Rows)

All `6,894` final stops (`i == last_seq`) are audited separately and **never** added to `E`.

- **Reliable arrivals:** **`424`** (`6.15%`)
- **Missing reliable arrivals:** **`6,470`** (`93.85%`):
  - **`6,469`** unreported schedule echoes (`reported == 0` with raw `act_arrival_ist == sch_arrival_ist`)
  - **`1`** unreported blank arrival (`13430` on `2026-01-17` at `BHW`, `ER`)

**Terminal Waterfall (`A04`–`A09`, omitting `A03`):**

| Code | Before | Removed | Remaining | Independent Pass | Independent Fail |
|---|---:|---:|---:|---:|---:|
| **A04** (`NR`) | 6,894 | 2,268 | **4,626** | 4,626 | 2,268 |
| **A05** (`confirmed_scheduled_halt` & `reported=1`) | 4,626 | 4,394 | **232** | 424 | 6,470 |
| **A06** (`a, s, t` present & `t >= a`) | 232 | 0 | **232** | 424 | 6,470 |
| **A07** (no zone disagreement) | 232 | 0 | **232** | 6,894 | 0 |
| **A08** (no duplicate conflict token) | 232 | 9 | **223** | 6,814 | 80 |
| **A09** (outside hard chronology set) | 223 | 0 | **223** | 6,879 | 15 |

*(The 9 terminals removed at A08 are all `16787` at `SVDK` carrying `duplicate_shadow_seq_conflict`.)*

**Hypothetical Primary-Trigger → Terminal Pairs (Stage 2B time rule `target a > trigger t`, same journey, `terminal.i > trigger.i`):**
- To **`A04`–`A09` eligible NR terminals (`223` rows):** **`3,544`** pairs across `223` terminal arrivals.
- To **any reliable terminal across all zones (`424` rows):** **`5,925`** pairs across `420` terminal arrivals.

**Required Named Terminal Stations Report:**

| Station | Zone | Total Terminal Rows | Reliable Arrivals | Missing Reliable Arrivals | Unreported Schedule Echoes | Passes `A04`–`A09` | Hypothetical Pairs (`A04`–`A09`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **NDLS** | `NR` | 1,099 | 0 | 1,099 | 1,099 | 0 | 0 |
| **DLI** | `NR` | 449 | 0 | 449 | 449 | 0 | 0 |
| **ANVT** | `NR` | 244 | 0 | 244 | 244 | 0 | 0 |
| **NZM** | `NR` | 181 | 0 | 181 | 181 | 0 | 0 |
| **LJN** | `NER` | 61 | 0 | 61 | 61 | 0 | 0 |
| **LKO** | `NR` | 247 | 0 | 247 | 247 | 0 | 0 |
| **ASR** | `NR` | 416 | **92** | 324 | 324 | **92** | **1,902** |

**Complete Train × Station Breakdown of All `424` Reliable Terminal Arrivals:**

| Train | Station | Station Name | Zone | Reliable Arrivals | Passes `A04`–`A09` | Hypothetical Pairs (Any Reliable) | Hypothetical Pairs (`A04`–`A09`) |
|---|---|---|---|---:|---:|---:|---:|
| `12318` | `ASN` | ASANSOL JN. | `ER` | 1 | 0 | 13 | 0 |
| `12318` | `KOAA` | KOLKATA | `ER` | 15 | 0 | 170 | 0 |
| `12357` | `ASR` | AMRITSAR JN. | `NR` | 2 | 2 | 20 | 20 |
| `12358` | `KOAA` | KOLKATA | `ER` | 3 | 0 | 30 | 0 |
| `12401` | `HW` | HARIDWAR JN. | `NR` | 8 | 8 | 40 | 40 |
| `12402` | `SWM` | SAWAI MADHOPUR JN. | `WCR` | 10 | 0 | 60 | 0 |
| `12555` | `BTI` | BATHINDA JN. | `NR` | 57 | 57 | 439 | 439 |
| `12555` | `SSA` | SIRSA | `NWR` | 1 | 0 | 8 | 0 |
| `12556` | `GKP` | GORAKHPUR JN. | `NER` | 56 | 0 | 428 | 0 |
| `12556` | `KLD` | KHALILABAD | `NER` | 1 | 0 | 8 | 0 |
| `13020` | `HWH` | HOWRAH | `ER` | 52 | 0 | 345 | 0 |
| `13430` | `MLDT` | MALDA TOWN | `ER` | 8 | 0 | 80 | 0 |
| `14229` | `YNRK` | YOG N RISHIKESH | `NR` | 24 | 24 | 384 | 384 |
| `14230` | `PRG` | PRAYAG JN. | `NR` | 6 | 6 | 86 | 86 |
| `14230` | `PYGS` | PRAYAGRAJ SANGAM | `NR` | 20 | 20 | 318 | 318 |
| `14673` | `ASR` | AMRITSAR JN. | `NR` | 34 | 34 | 843 | 843 |
| `14673` | `BEAS` | BEAS JN | `NR` | 1 | 1 | 24 | 24 |
| `15211` | `ASR` | AMRITSAR JN. | `NR` | 56 | 56 | 1,039 | 1,039 |
| `15744` | `BLGT` | BALURGHAT | `NFR` | 35 | 0 | 787 | 0 |
| `16031` | `SVDK` | SHRI MATA VAISHNO DEVI KATRA | `NR` | 15 | 15 | 351 | 351 |
| `16032` | `MAS` | CHENNAI CENTRAL | `SR` | 10 | 0 | 245 | 0 |
| `16787` | `SVDK` | SHRI MATA VAISHNO DEVI KATRA | `NR` | 9 | 0 | 207 | 0 |
| **Total** | — | — | — | **424** | **223** | **5,925** | **3,544** |

**Special-Case Limitations:**
1. **Terminals (`93.85%` missing):** Every Delhi/Lucknow major terminus (`NDLS`, `DLI`, `ANVT`, `NZM`, `LKO`, `LJN` — `2,281` combined terminal runs) has **zero** reliable arrivals (`100%` unreported schedule echoes). Only a tiny, non-representative subset of 17 trains (`223` NR terminal runs, heavily concentrated at `ASR`, `BTI`, `YNRK`, `PYGS`, `SVDK`) ever reports a terminal arrival. Including terminals in `E` would severely bias destination evaluation toward a handful of endpoints.
2. **Origins (`55.5%` lacking usable cutoff):** `66.9%` (`2,285 / 3,418`) of verified origin departures occurred *after* `reported_at_ist` (future-departure leakage), `1,540` origins are unreported, and `1,936` reported origins lack an actual departure timestamp entirely. Even for the `1,133` verified origins with `departure <= t`, `t` is the single stored report timestamp and does not prove that the departure event itself was published at `t`.

---

## 6. Validation & Test Results

- **Reloaded Parquet invariants (`reload_and_validate_parquets`):** **`32 / 32` passed** (all exact row counts, unique `obs_id`, disjoint `excluded ∪ E == R`, `triggers ⊆ E`, `stale ⊆ E`, `triggers ∪ stale == E`, zero origins/terminals in `E`, `BOY` witness `MBDP`, exact `A01`–`A09` counts, `A08` removes `49` / global `205`, origin `3,418/1,936/1,517/23`, terminal `424/6,470`).
- **Unit & Integration Test Suite (`scripts/v2/test_stage2a_eligibility.py`):** **`6 / 6` tests passed** (whole-token `A08` matching, `A01 → A09` precedence, synthetic stale tie `z.t == x.t` vs `+1s`, non-NR/terminal/highest-`z.i`/unreported witness checks, origin/terminal audit rules & Stage 2B time rule, and full reloaded Parquet verification).
- **Upstream Integrity:** V1 `data/SHA256SUMS` (`82/82`) and Stage 1 `data/v2/metadata/SHA256SUMS.stage1` (`6/6`) verified completely untouched.

**Historical milestone:** Stage 2A stopped here prior to [Stage 2B](v2_stage2b_prediction_samples.md). For the superseding three-region release, see [V2.2/Release/README.md](../V2.2/Release/README.md).
