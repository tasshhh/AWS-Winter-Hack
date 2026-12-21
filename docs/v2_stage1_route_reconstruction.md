# Fog Mode V2 — Stage 1: Complete Route Reconstruction & Station Reconciliation

> **Historical study.** This document records the earlier 158-train Northern Railway pipeline at Stage 1 (using archived source paths outside a public checkout). Its sample counts and stage boundaries describe that run. For the released dataset splits see [V2.2/Release/README.md](../V2.2/Release/README.md); for the serving model and current evaluation see [models/README.md](../models/README.md) and [docs/research-history.md](research-history.md).

**Project:** Fog Mode — Indian Railways Delay Prediction (Northern Railway focus)  
**Stage:** Stage 1 — Complete Route Reconstruction & Station Reconciliation (within Stage 1: no feature engineering, no model training/evaluation)
**Dataset Window:** Winter `2025-12-01` to `2026-01-31` inclusive (apples-to-apples with V1 `data/out/a.parquet`), backed by full multi-year unmodified raw CSVs preserved in `data/v2/raw/trains/`  
**Scripts:** `scripts/v2/stage1_download.py`, `scripts/v2/stage1_reconstruct.py`  
**V1 Integrity Check:** All 82 V1 artifacts verified against `data/SHA256SUMS` (`82 passed, 0 failed`), and Task 1 files (`data/raw/trains/12004.csv`, `data/metadata/12004.json`, `docs/train_12004_validation.md`) remain 100% untouched.

---

## 1. Provenance, Sources & Checksums

### 1.1 Raw Unfiltered Train Corpus (`data/v2/raw/trains/`)
- **Source:** [`yadavsaurabh/indian-railways-runs`](https://huggingface.co/datasets/yadavsaurabh/indian-railways-runs)
- **Pinned Revision:** `d131017ee61b65681a1908025b93813169e8fb8f` (every `/resolve/main/` URL from `data/manifest.json` pinned to `/resolve/d131017ee61b65681a1908025b93813169e8fb8f/`)
- **Completeness & Verification:** All **`158 / 158`** train CSVs downloaded (or byte-copied cleanly from verified `data/raw/trains/12004.csv`), achieving **`158 / 158` exact SHA-256 and byte-size matches** against `data/manifest.json`.
- **Total Raw Footprint (All Years):** `606,707,925` bytes (`606.71 MB`), `3,328,824` total stop rows across all 158 trains.
- **Winter Window (`2025-12-01` .. `2026-01-31`):** `156` active trains (`164,506` raw rows across `6,894` runs and `1,055` unique stations). Two manifest trains have **zero winter rows** (independently verified):
  - `12326` (`357` all-year rows, `2022-12-31` .. `2026-08-29`, none in winter 2025–2026)
  - `15934` (`1,187` all-year rows, `2022-12-09` .. `2026-08-28`, none in winter 2025–2026)
- **Provenance Manifests:** `data/v2/metadata/download_manifest.json` and `data/v2/metadata/SHA256SUMS`.

### 1.2 All-India Station-to-Zone & Name References (`data/v2/raw/reference/`)

| Reference File | Pinned Source / Revision | Bytes | SHA-256 (first 16 hex) | Role |
|---|---|---:|---|---|
| `Railway_station_zone-category_wise_list_CLEANED.csv` | `rishitachoudhury7/Indian_Railways_network` @ `14d825a3bc6b20e1e64360a4cfbb1931c5646824` | 577,421 | `e1872c2447c3194f` | Primary official IR zone/division/category list (8,441 unique codes, 16 zones) |
| `stations_final.csv` | `b24280-cmd/railway-station-tiering` @ `2dcf7b6f779673b127b1ceb9506dcae754941702` | 1,004,333 | `b5e71d853f53bcf2` | Secondary CRIS all-India station master (9,362 codes, includes recent renames & KRCL/MRK/HW) |
| `rstgcn_stations_zones_mapping.json` | Local `RSTGCN/Indian-Railway-Network-and-Delays.zip` (`sha256` recorded in manifest) | 66,202 | `b0864d086db01435` | Tertiary cross-check reference (4,735 station-to-zone mappings) |

### 1.3 Stage 1 Output Artifacts (`data/v2/stage1/` & `data/v2/metadata/`)

| File | Rows × Cols | Bytes | SHA-256 (first 16 hex) | Purpose |
|---|---:|---:|---|---|
| `data/v2/stage1/stations_reconciled.parquet` | `1,055` × `13` | 56,506 | Recorded in `SHA256SUMS.stage1` | Canonical all-zone station directory with provenance & conflict notes |
| `data/v2/stage1/routes_reconstructed.parquet` | `158,306` × `75` | 8,370,136 | Recorded in `SHA256SUMS.stage1` | Complete multi-zone reconstructed journeys (all 16 zones preserved) |
| `data/v2/stage1/routes_nr_focus.parquet` | `84,780` × `75` | 4,768,547 | Recorded in `SHA256SUMS.stage1` | NR geographical focus applied **after** full route reconstruction |
| `data/v2/stage1/quarantine.parquet` | `770` × `39` | 66,356 | Recorded in `SHA256SUMS.stage1` | Quarantined duplicate/unresolved conflict rows with explicit reasons |
| `data/v2/stage1/chronology_issues.parquet` | `965` × `10` | 30,275 | Recorded in `SHA256SUMS.stage1` | Complete log of chronological & timestamp ordering anomalies |
| `data/v2/metadata/stage1_summary.json` | — | — | Recorded in `SHA256SUMS.stage1` | Machine-readable before/after statistics & checksums |

**Partition invariant verified:** `164,506` raw winter rows − `5,430` exact duplicates = `159,076` post-dedup rows = `158,306` (`routes_reconstructed.parquet`) + `770` (`quarantine.parquet`). Zero rows silently lost.

---

## 2. Before-vs-After Statistics (All 158 Trains, Winter `2025-12-01` .. `2026-01-31`)

### 2.1 Corpus-Wide Comparison: V1 vs. V2 Stage 1

| Metric | V1 `out/a.parquet` (Pre-filtered NR) | V1 `out/reported.parquet` (Cleaned NR) | V2 `routes_reconstructed` (All Zones) | V2 `routes_nr_focus` (Post-Reconstruction NR) | Change / Recovery |
|---|---:|---:|---:|---:|---|
| Active Winter Trains (of 158) | 156 | 142 | **156** | **156** (`148` w/ confirmed halts) | **+14** trains vs V1 `reported` (`+6` with confirmed NR origins) |
| Journeys Reconstructed `(train_no, date)` | 6,894 | 6,010 | **6,894** | **6,894** | **+884** journeys vs V1 `reported` (100% of winter runs touch NR) |
| Total Stop Rows Retained | 87,085 | 64,679 | **158,306** (`151,619` valid `seq`) | **84,780** (`80,474` valid `seq`) | **+71,145** non-NR valid-`seq` stop rows recovered |
| Unique Stations | 358 | 292 | **1,055** | **365** | **+697** stations vs V1 `a` (`+690` non-NR/unknown + **7** newly reconciled NR stations) |
| Railway Zones Preserved | 1 (`NR` only) | 1 (`NR` only) | **15 IR zones + `UNKNOWN`** | `NR` (with adjacent non-NR context) | Full multi-zone corridor continuity preserved |
| Origin Stations (`seq == 0`) | 4,379 *(raw, uncleaned)* | **0** *(all dropped)* | **6,894** *(100% of runs)* | **4,240** *(NR origins)* | **+6,894** origins restored (`+4,240` NR origins vs `0` in V1 `reported`) |
| Exact Duplicate Rows Removed | 2,854 *(still inside `a.parquet`)* | Removed | **5,430** removed cleanly | **0** duplicates | All Jan 1–2 exact duplicates stripped before reconciliation |
| Ambiguous / Duplicate Conflicts Quarantined | Mixed in raw | 492 dropped | **770** explicitly quarantined | 0 duplicate keys | Strict `0` duplicate `(train, date, station)` keys in V2 |
| Unreliable `seq=NaN` Entries | Mixed in raw | Dropped | **6,687** explicitly classed `uncertain_station_entry` | **4,306** explicitly classed | Kept visible (`reconstructed_seq = NaN`, reliable actuals = `NaT`) |
| NR Stops with Cross-Zone Gap to Next NR Stop | Hidden (invisible) | Hidden (fake adjacency) | Tracked explicitly | **866** NR stops flagged (`non_nr_stops_to_next_nr > 0`) | Prevents cross-zone jumps from impersonating next-stop hops |

### 2.2 Five-Category Halt Classification (Post-Exact-Dedup `159,076` Rows)

Every post-dedup row across `routes_reconstructed.parquet` (`158,306`) and `quarantine.parquet` (`770`) is unambiguously assigned to one of the five required categories:

| Halt Class (`halt_class`) | Location | All-Zone Rows | Share | NR-Focus Rows | Definition |
|---|---|---:|---:|---:|---|
| `confirmed_scheduled_halt` | `routes_reconstructed` | **134,104** | 84.30% | 69,024 | `halts_here == 1`, valid non-null `seq`, `reported == 1` |
| `unreported_scheduled_halt` | `routes_reconstructed` | **17,509** | 11.01% | 11,448 | `halts_here == 1`, valid non-null `seq`, `reported == 0` |
| `uncertain_station_entry` | `routes_reconstructed` | **6,687** | 4.20% | 4,306 | `seq` is `NaN` (100% `reported == 0`, no distance, mostly `sch_arr == sch_dep`) |
| `duplicate_station_entry` | `quarantine` | **770** | 0.48% | *(in quarantine)* | Duplicate `(train_no, date, station_code)` collision rows quarantined with explicit reason |
| `non_stopping_pass_through` | `routes_reconstructed` | **6** | 0.004% | 2 | `halts_here == 0`, valid non-null `seq` (`12318 NBAE/RBH`, `12555 XX-BTIO`, `12556 JTB`, `14229 MWE`, `15211 MOW`) |
| **Total Post-Exact-Dedup** | **Disjoint Partition** | **159,076** | **100.00%** | **84,780** | `158,306 + 770 = 159,076` |

### 2.3 Origin Station Restoration (`seq == 0`, `6,894` Origins — 100% of Runs)

Every single winter journey (`6,894 / 6,894`) has an origin row (`seq == 0`). V1 `out/reported.parquet` dropped all origins via `seq > 0`. V2 restores all `6,894` origins and distinguishes departure evidence without silently copying `act_arrival` into `act_departure` (critical because across the `3,441` origin rows where *both* fields exist, `act_arrival` and `act_departure` differ on `2,700` rows — `act_arrival` marks initial detection/platform placement while `act_departure` marks actual departure):

| `origin_departure_status` | All-Zone Origins | NR-Zone Origins | `reliable_act_departure_ist` | Meaning |
|---|---:|---:|---|---|
| `verified_actual_departure` | **3,418** (49.58%) | **1,912** (45.09%) | Populated from `act_departure` | `reported == 1` and observed `act_departure` present |
| `reported_origin_arrival_only_dep_missing` | **1,936** (28.08%) | **1,361** (32.10%) | `NaT` (`reliable_act_arrival_ist` populated) | `reported == 1`, `act_arrival` observed, `act_departure` blank (e.g., `12004 NDLS`) |
| `scheduled_departure_only` | **1,517** (22.00%) | **957** (22.57%) | `NaT` | `reported == 0`, blank actuals; only `sch_departure` known |
| `unreported_apparent_departure_unverified` | **23** (0.33%) | **10** (0.24%) | `NaT` (flagged `unreported_apparent_actual`) | `reported == 0` with `departed == 1` and apparent actuals |
| `missing_departure_info` | **0** (0.00%) | **0** (0.00%) | `NaT` | No usable scheduled or actual departure |
| **Total Origins Restored** | **6,894** | **4,240** | — | Restores `6` NR-originating trains dropped from V1 `reported` (`12002, 12156, 12191, 12314, 12398, 12452`) |

---

## 3. Station Reconciliation Across All Zones (`1,055` Stations)

### 3.1 Coverage & Zone Distribution

- **Matched to authoritative all-India references:** **`1,041 / 1,055` (`98.67%`)**
  - `IR_OFFICIAL_2022`: `1,011` stations (primary)
  - `CRIS_STATIONS_FINAL`: `29` stations (secondary — notably captures post-2022 official renames and Southern Railway stations missing from the 2022 cleaned CSV)
  - `RSTGCN_ZONE_ONLY`: `1` station (`SBIB`, Sabarmati BG, `WR` — `station_name` left `None`, not fabricated)
  - `UNMATCHED` (`railway_zone = "UNKNOWN"`): **`14` stations** (`707` rows, `0.45%` of corpus) — kept explicitly as `UNKNOWN` with `flag_unknown_station_zone = True` rather than fabricating zones or names.

| Railway Zone | Unique Stations | Reconstructed Rows | Share of Rows |
|---|---:|---:|---:|
| **NR** (Northern) | 365 | 84,780 | 53.55% |
| **ECR** (East Central) | 116 | 13,979 | 8.83% |
| **NCR** (North Central) | 55 | 12,378 | 7.82% |
| **NER** (North Eastern) | 86 | 11,755 | 7.43% |
| **WCR** (West Central) | 62 | 10,433 | 6.59% |
| **NWR** (North Western) | 120 | 9,021 | 5.70% |
| **CR** (Central) | 44 | 4,168 | 2.63% |
| **ER** (Eastern) | 48 | 3,395 | 2.14% |
| **WR** (Western) | 28 | 3,166 | 2.00% |
| **SCR** (South Central) | 43 | 2,919 | 1.84% |
| **UNKNOWN** (Unmatched) | 14 | 707 | 0.45% |
| **SR** (Southern) | 35 | 526 | 0.33% |
| **SWR** (South Western) | 6 | 366 | 0.23% |
| **NFR** (Northeast Frontier) | 17 | 297 | 0.19% |
| **SER** (South Eastern) | 9 | 234 | 0.15% |
| **ECOR** (East Coast) | 7 | 182 | 0.11% |
| **Total** | **1,055** | **158,306** | **100.00%** |

### 3.2 Newly Recovered NR Stations & Renamed Codes Discovered
- **7 NR stations missed by V1's Dec-2022 NR list** were recovered via `CRIS_STATIONS_FINAL` (`969` winter NR stop rows!):
  - `ROZA` (Roza Jn, NR/MB, 344 rows)
  - `MBDP` (Maa Belha Devi Dham Pratapgarh Jn — renamed from `PBH`, NR/LKO, 278 rows)
  - `VVKP` (Vivekanandpuri, NR/DLI, 122 rows)
  - `SBTJ` (Shanidev Dham Bishnathganj — renamed from `BTJ`, NR/LKO, 121 rows)
  - `MCTM` (Martyr Captain Tushar Mahajan / Udhampur — renamed from `UHP`, NR/FZR, 86 rows)
  - `NNGL` (Naya Nangal, NR/UMB, 17 rows)
  - `PYLA` (Piyala Block Hut, NR/DLI, 1 row)
- **Major non-NR renamed codes reconciled cleanly** (raw codes preserved, aliases annotated in `code_alias_note`): `VGLJ` (Virangana Lakshmibai Jhansi, `NCR`, 1,182 rows, renamed from `JHS`), `NDPM` (Narmadapuram, `WCR`, 294 rows, renamed from `HBD`), `DDU` (`ECR`, 553 rows, renamed from `MGS`), `PRYJ` (`NCR`, 122 rows, renamed from `ALD`), `AYC` (`NR`, 686 rows, renamed from `FD`).
- **Reference zone disagreements flagged (`has_reference_zone_disagreement = True`):** Four boundary/interchange stations disagree between `IR_OFFICIAL_2022` and `CRIS_STATIONS_FINAL` (`SHG`: IR=`NR` vs CRIS=`NER`, 565 rows; `GRMR`: IR=`NR` vs CRIS=`NWR`, 242 rows; `ML`: IR=`NR` vs CRIS=`NFR`, 60 rows; `RBH`: IR=`ER` vs CRIS=`SECR`, 1 row). Official IR 2022 zone is retained as primary and all disagreements are explicitly flagged.
- **14 Unmatched Station Codes (`UNKNOWN`):**
  - `11` are `seq=NaN`, `reported=0` uncertain block-hut/cabin/unmatched entries (`DSAP` 270 rows, `PFMB` 95, `KTLN` 66, `DBSC` 61, `SUCH` 9, `SION` 6, `NPBR` 2, `CPYZ` 1, `DQV` 1, `DSBP` 1, `NWOC` 1).
  - `3` have valid `seq`: `SFM` (131 rows, 112 reported, coords `30.13°N, 75.81°E` — Punjab/NR corridor, renamed code not in 2022 IR/CRIS tables), `KRTP` (62 unreported rows on train `14053`), and `XX-BTIO` (1 pass-through row on train `12555`, Bathinda outer cabin). All 14 are preserved honestly as `railway_zone = "UNKNOWN"` for human/Stage-2 review.

---

## 4. Deduplication, Conflict Quarantine & Chronological Consistency

### 4.1 Exact Duplicate Removal
- **`5,430` exact duplicate rows removed** across **`136` trains**, exclusively on dates **`2026-01-01`** and **`2026-01-02`** (the same out-of-order year-boundary duplication artifact identified on Train `12004` in Task 1 affects 136 of the 156 active trains!).

### 4.2 Conflict Investigation & Quarantine (`770` Rows in `quarantine.parquet`)

Across all `159,076` post-dedup rows, `750` `(train_no, date, station_code)` duplicate groups (`1,500` rows) were found and investigated:

| Quarantine Reason (`quarantine_reason`) | Rows Quarantined | Disposition |
|---|---:|---|
| `duplicate_unreported_schedule_echo_same_seq` | 373 | `reported=0` identical-schedule echo shadow quarantined; verified `reported=1` kept & flagged (e.g., `12555 BTI`, `15211 ASR`, `15744 BLGT`, `14673 ASR`) |
| `duplicate_missing_seq_ghost_same_schedule` | 152 | `reported=0, seq=NaN` ghost colliding with valid `reported=1` stop quarantined (e.g., `15273 GZB`, `15274 RGH`, `14229 RWL`, `13429 GZB`) |
| `duplicate_unreported_schedule_conflict_same_seq` | 91 | `reported=0` same-`seq` shadow with conflicting schedule quarantined; kept `reported=1` flagged `duplicate_shadow_schedule_conflict` (`14804 JU`, `13020 HWH`, `12556 GKP`) |
| `duplicate_unreported_different_seq_shadow` | 60 | `reported=0` different-`seq` shadow quarantined; kept `reported=1` flagged `duplicate_shadow_seq_conflict` (`14054 SZM` `seq 62/63`, `16032 MAS` `450/451`, `16787 SVDK` `555..557`) |
| `duplicate_missing_seq_ghost_schedule_conflict` | 54 | `reported=0, seq=NaN` ghost with conflicting schedule quarantined; kept `reported=1` flagged (`15274 RGH`, `14054 NUR`, `14674 KJI`) |
| `unresolved_duplicate_both_unreported_same_seq_same_schedule` | 28 | **Both** rows quarantined (14 groups: neither row reported; no verified tie-breaker) |
| `unresolved_duplicate_both_unreported_same_seq_schedule_conflict` | 8 | **Both** rows quarantined (4 groups: conflicting schedules, neither reported) |
| `unresolved_duplicate_both_unreported_different_seq` | 2 | **Both** rows quarantined (`14054 SZM 2026-01-19`: `seq 62` vs `63`, both unreported) |
| `unresolved_duplicate_both_unreported_missing_seq_collision` | 2 | **Both** rows quarantined (`15273 GZB 2025-12-15`: `seq 150` vs `NaN`, both unreported) |
| **Total Quarantined** | **770** | **0** duplicate `(train_no, date, station_code)` keys remain in `routes_reconstructed.parquet` |

### 4.3 Chronological Consistency Audit (`chronology_issues.parquet`, `965` Events)

| Issue Type | Events | Distinct Journeys | Handling in Stage 1 |
|---|---:|---:|---|
| `non_monotonic_scheduled_arrival` | **5** | **5** | All 5 are train `16318` (`NCJ` `22:15` → terminus `CAPE` `22:00` on `2025-12-01, 08, 15, 22, 29`); flagged `non_monotonic_scheduled_arrival` |
| `non_monotonic_actual_arrival` | **0** | **0** | Verified `0` inversions across all `134,094` reliable actual arrivals along `reconstructed_seq` |
| `non_monotonic_distance_km` (>1 km drop) | **0** | **0** | Verified `0` distance inversions along `reconstructed_seq` |
| `report_before_act_arrival` | **10** | **10** | `reported_at < act_arrival` by `0.1`–`6.24` min (e.g., `11123 ON`, `12426 JAT`, `12627 BNC`, `13237 DNR`, `14631 HRW`); `reliable_act_arrival_ist` withheld (`NaT`) & flagged |
| `report_after_next_stop_arrival` | **950** | **448** | Retrospective report published *after* train arrived at next stop; flagged `report_after_next_stop_arrival` for Stage 2 horizon filtering |
| **Distinct journeys with hard order error** | — | **15** | `5` scheduled inversions + `10` report-before-arrival anomalies |
| **Distinct journeys with any chronology issue** | — | **458** | Mostly retrospective reporting lag (`448` journeys) |

**Midnight transitions across reconstructed routes:** `3,950 / 6,894` journeys (`57.3%`) span midnight on schedule (day offsets `0` to `+3`); `3,921` span midnight on reliable actual arrivals (day offsets `0` to `+4`). Zero rows have `sch_departure_ist < sch_arrival_ist`, and zero `reported == 1` rows have `act_departure_ist < act_arrival_ist` (all `6,141` `act_dep_before_act_arr` rows occur on `reported == 0` rows, primarily `uncertain_station_entry` `seq=NaN` rows).

### 4.4 Remaining Missing Information & Data-Quality Flags (`routes_reconstructed.parquet`, `158,306` Rows)

| Field / Quality Flag | Count | % of Rows | Notes |
|---|---:|---:|---|
| `flag_report_before_act_departure` | 95,869 | 60.56% | **Confirmed leakage hazard corpus-wide:** `reported_at < act_departure` on `71.5%` of reported stops; Stage 2/3 must exclude departure fields at arrival decision time |
| `reliable_act_departure_ist` missing | 33,511 | 21.17% | Unreported rows + reported origins/stops lacking `act_departure` |
| `delay_arrival_min` (raw source) missing | 33,247 | 21.00% | Includes source censoring on `<= 1` min reported arrivals; use `calc_arrival_delay_min` |
| `reliable_act_arrival_ist` / `calc_arrival_delay_min` missing | 24,206 | 15.29% | `17,509` unreported halts + `6,687` uncertain `seq=NaN` + `10` `report_before_act_arrival` |
| `reported_at_ist` missing | 24,196 | 15.28% | Exactly all `reported == 0` rows |
| `lat` / `lng` missing | 24,095 | 15.22% | Missing on unreported stops |
| `flag_unreported_apparent_actual` | 17,301 | 10.93% | `reported == 0` rows with unverified apparent actuals (withheld from `reliable_*`) |
| `distance_km` missing | 13,582 | 8.58% | `6,687` `seq=NaN` rows + `6,895` unreported valid-`seq` rows |
| `original_seq` missing (`uncertain_station_entry`) | 6,687 | 4.22% | Exactly 1 per run (minus 207 colliding ghosts quarantined) |
| `flag_act_dep_before_act_arr` | 6,141 | 3.88% | 100% on `reported == 0` rows |
| `platform` missing | 5,980 | 3.78% | Mostly `seq=NaN` and select minor halts |
| `station_name` missing / `railway_zone == UNKNOWN` | 768 / 707 | 0.49% / 0.45% | `14` unmatched codes (`707` rows) + `SBIB` (`61` rows, zone=`WR`, name=`None`) |
| `flag_extreme_delay_gt_720` / `flag_extreme_early_lt_minus30` | 520 / 317 | 0.33% / 0.20% | Flagged transparently for Stage 2 outlier policy |

---

## 5. Demonstration on Train `12004` (`SHATABDI EXPRESS`, `NDLS` → `LJN`)

### 5.1 Before (V1) vs. After (V2 Stage 1) Summary for Train `12004`

| Metric | V1 `out/a.parquet` | V1 `out/reported.parquet` | V2 `routes_reconstructed` | V2 `routes_nr_focus` |
|---|---:|---:|---:|---:|
| Winter Journeys (`2025-12-01`..`2026-01-31`) | 61 (`2025-12-31` absent) | 61 | **61** | **61** |
| Total Stop Rows | 252 *(incl. duplicates)* | 121 | **610** (`549` valid `seq` + `61` uncertain) | **244** (`183` valid `seq` + `61` uncertain) |
| Stations Preserved | 5 (`NDLS, GZB, ON, AMS, CPB`) | **2** (`GZB, ON` ONLY!) | **11** (`NDLS, GZB, ALJN, TDL, ETW, PHD, CNB, ON, AMS, CPB, LJN`) | **5** NR stations with full multi-zone context |
| Intermediate Non-NR Stops Recovered | 0 | 0 | **5 NCR halts** (`ALJN, TDL, ETW, PHD, CNB`) + **1 NER terminus** (`LJN`) | Referenced via `next_route_station_code` & `non_nr_stops_to_next_nr = 5` |
| Origins (`NDLS`, `seq == 0`) | 63 *(raw, duplicated)* | **0** *(dropped)* | **61** (`49` reported arrival-only, `12` scheduled-only) | **61** restored |
| Exact Duplicates Removed | 0 *(left in `a`)* | Removed | **20** rows removed (`2026-01-01`, `2026-01-02`) | **0** duplicates |
| Quarantined Conflicts | — | — | **0** | **0** |
| Chronology Issues Flagged | Unchecked | Unchecked | **3** `report_after_next_stop_arrival` (`2025-12-03 NDLS→GZB`, `2025-12-28 NDLS→GZB`, `2026-01-18 CNB→ON`) | Flagged |

**Why V1's pre-filtering broke Train `12004`:** In V1 `out/reported.parquet` on `2025-12-01`, Train `12004` had only two rows: `GZB (seq=8)` pointing directly to `next_station_code = ON (seq=72)` — a **433 km jump across 5 missing NCR stops (`ALJN, TDL, ETW, PHD, CNB`)**, with origin `NDLS` completely gone. In V2:
- `routes_reconstructed.parquet` preserves all 9 valid-`seq` stops (`reconstructed_seq` `1..9`) across `NR → NCR → NR → NER`, plus explicitly tags `AMS` (`seq=NaN`) as `uncertain_station_entry`.
- `routes_nr_focus.parquet` (applying NR focus *after* reconstruction) shows on `2025-12-01`:
  - `NDLS` (`reconstructed_seq=1/9`, `NR`): `next_route=GZB (NR)`, `next_nr=GZB`, `non_nr_stops_to_next_nr=0`
  - `GZB` (`reconstructed_seq=2/9`, `NR`): `prev_route=NDLS (NR)`, `next_route=ALJN (NCR)`, `next_nr=ON`, **`non_nr_stops_to_next_nr=5`**
  - `ON` (`reconstructed_seq=8/9`, `NR`): `prev_route=CNB (NCR)`, `next_route=LJN (NER)`, `next_nr=NaN`
  - `AMS` (`reconstructed_seq=NaN`, `NR`): `halt_class=uncertain_station_entry`

### 5.2 Reconstructed Journey: `2025-12-01` (Reference Run)

| Ord | OrigSeq | ReconSeq | Code | Station Name | Zone | NR? | Halt Class | Sch Arr | Rel Act Arr | Sch Dep | Rel Act Dep | Rep | Dist(km) | Origin Dep Status | DQ Flags |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0 | 1 | NDLS | NEW DELHI | NR | Y | confirmed_scheduled_halt | 01 Dec 06:10 | 01 Dec 06:14 | 01 Dec 06:10 | - | 1 | 0.3 | reported_origin_arrival_only_dep_missing | - |
| 2 | 8 | 2 | GZB | GHAZIABAD JN. | NR | Y | confirmed_scheduled_halt | 01 Dec 06:40 | 01 Dec 06:44 | 01 Dec 06:42 | 01 Dec 06:55 | 1 | 24.4 | - | report_before_act_departure |
| 3 | 26 | 3 | ALJN | ALIGARH JN. | NCR | N | confirmed_scheduled_halt | 01 Dec 07:47 | 01 Dec 07:58 | 01 Dec 07:49 | 01 Dec 08:03 | 1 | 130.5 | - | report_before_act_departure |
| 4 | 38 | 4 | TDL | TUNDLA JN. | NCR | N | confirmed_scheduled_halt | 01 Dec 08:45 | 01 Dec 08:46 | 01 Dec 08:47 | 01 Dec 08:51 | 1 | 208.9 | - | - |
| 5 | 48 | 5 | ETW | ETAWAH JN. | NCR | N | confirmed_scheduled_halt | 01 Dec 09:40 | 01 Dec 09:46 | 01 Dec 09:42 | 01 Dec 09:50 | 1 | 300.5 | - | report_before_act_departure |
| 6 | 55 | 6 | PHD | PHAPHUND | NCR | N | confirmed_scheduled_halt | 01 Dec 10:14 | 01 Dec 10:33 | 01 Dec 10:15 | 01 Dec 10:36 | 1 | 356.8 | - | - |
| 7 | 69 | 7 | CNB | KANPUR CENTRAL JN. | NCR | N | confirmed_scheduled_halt | 01 Dec 11:23 | 01 Dec 11:30 | 01 Dec 11:28 | 01 Dec 11:39 | 1 | 439.8 | - | report_before_act_departure |
| 8 | 72 | 8 | ON | UNNAO JN. | NR | Y | confirmed_scheduled_halt | 01 Dec 11:54 | 01 Dec 12:02 | 01 Dec 11:56 | 01 Dec 12:06 | 1 | 457.3 | - | report_before_act_departure |
| 9 | - | - | AMS | AMAUSI | NR | Y | uncertain_station_entry | 01 Dec 12:47 | - | 01 Dec 12:47 | - | 0 | - | - | missing_seq;missing_distance_km;unreported_apparent_actual;act_dep_before_act_arr |
| 10 | 82 | 9 | LJN | LUCKNOW JN. | NER | N | unreported_scheduled_halt | 01 Dec 13:00 | - | 01 Dec 13:00 | - | 0 | 512.2 | - | unreported_apparent_actual |

### 5.3 Reconstructed Journey: `2025-12-30` (Severely Delayed Run, Peak `+522` min at `PHD`)

| Ord | OrigSeq | ReconSeq | Code | Station Name | Zone | NR? | Halt Class | Sch Arr | Rel Act Arr | Sch Dep | Rel Act Dep | Rep | Dist(km) | Origin Dep Status | DQ Flags |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0 | 1 | NDLS | NEW DELHI | NR | Y | confirmed_scheduled_halt | 30 Dec 06:10 | 30 Dec 12:00 | 30 Dec 06:10 | - | 1 | 0.1 | reported_origin_arrival_only_dep_missing | - |
| 2 | 8 | 2 | GZB | GHAZIABAD JN. | NR | Y | confirmed_scheduled_halt | 30 Dec 06:40 | 30 Dec 12:36 | 30 Dec 06:42 | 30 Dec 12:43 | 1 | 24.5 | - | report_before_act_departure |
| 3 | 26 | 3 | ALJN | ALIGARH JN. | NCR | N | confirmed_scheduled_halt | 30 Dec 07:47 | 30 Dec 15:51 | 30 Dec 07:49 | 30 Dec 16:21 | 1 | 130.6 | - | report_before_act_departure |
| 4 | 38 | 4 | TDL | TUNDLA JN. | NCR | N | confirmed_scheduled_halt | 30 Dec 08:45 | 30 Dec 17:18 | 30 Dec 08:47 | 30 Dec 17:23 | 1 | 208.8 | - | report_before_act_departure |
| 5 | 48 | 5 | ETW | ETAWAH JN. | NCR | N | confirmed_scheduled_halt | 30 Dec 09:40 | 30 Dec 18:20 | 30 Dec 09:42 | 30 Dec 18:27 | 1 | 300.5 | - | report_before_act_departure |
| 6 | 55 | 6 | PHD | PHAPHUND | NCR | N | confirmed_scheduled_halt | 30 Dec 10:14 | 30 Dec 18:56 | 30 Dec 10:15 | 30 Dec 18:59 | 1 | 356.8 | - | report_before_act_departure |
| 7 | 69 | 7 | CNB | KANPUR CENTRAL JN. | NCR | N | confirmed_scheduled_halt | 30 Dec 11:23 | 30 Dec 19:55 | 30 Dec 11:28 | 30 Dec 20:05 | 1 | 439.7 | - | report_before_act_departure |
| 8 | 72 | 8 | ON | UNNAO JN. | NR | Y | confirmed_scheduled_halt | 30 Dec 11:54 | 30 Dec 20:24 | 30 Dec 11:56 | 30 Dec 20:28 | 1 | 457.4 | - | - |
| 9 | - | - | AMS | AMAUSI | NR | Y | uncertain_station_entry | 30 Dec 12:47 | - | 30 Dec 12:47 | - | 0 | - | - | missing_seq;missing_distance_km;unreported_apparent_actual;act_dep_before_act_arr |
| 10 | 82 | 9 | LJN | LUCKNOW JN. | NER | N | unreported_scheduled_halt | 30 Dec 13:00 | - | 30 Dec 13:00 | - | 0 | 512.2 | - | unreported_apparent_actual |

*(Notice how V2 withholds the bogus `13:00` schedule-echo actual at `LJN` and the interpolated `AMS` actual from `Rel Act Arr`/`Rel Act Dep` while preserving raw fields and explicit DQ flags.)*

### 5.4 Reconstructed Journey: `2026-01-18` (Missing Intermediate Halt & Retrospective Report Run)

| Ord | OrigSeq | ReconSeq | Code | Station Name | Zone | NR? | Halt Class | Sch Arr | Rel Act Arr | Sch Dep | Rel Act Dep | Rep | Dist(km) | Origin Dep Status | DQ Flags |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0 | 1 | NDLS | NEW DELHI | NR | Y | confirmed_scheduled_halt | 18 Jan 06:10 | 18 Jan 06:11 | 18 Jan 06:10 | - | 1 | 0.4 | reported_origin_arrival_only_dep_missing | - |
| 2 | 8 | 2 | GZB | GHAZIABAD JN. | NR | Y | confirmed_scheduled_halt | 18 Jan 06:40 | 18 Jan 06:55 | 18 Jan 06:42 | 18 Jan 07:03 | 1 | 24.3 | - | - |
| 3 | 26 | 3 | ALJN | ALIGARH JN. | NCR | N | confirmed_scheduled_halt | 18 Jan 07:47 | 18 Jan 09:16 | 18 Jan 07:49 | 18 Jan 09:22 | 1 | 130.3 | - | - |
| 4 | 38 | 4 | TDL | TUNDLA JN. | NCR | N | confirmed_scheduled_halt | 18 Jan 08:45 | 18 Jan 10:16 | 18 Jan 08:47 | 18 Jan 10:23 | 1 | 208.7 | - | report_before_act_departure |
| 5 | 48 | 5 | ETW | ETAWAH JN. | NCR | N | unreported_scheduled_halt | 18 Jan 09:40 | - | 18 Jan 09:42 | - | 0 | - | - | missing_distance_km |
| 6 | 55 | 6 | PHD | PHAPHUND | NCR | N | confirmed_scheduled_halt | 18 Jan 10:14 | 18 Jan 11:59 | 18 Jan 10:15 | - | 1 | 356.7 | - | - |
| 7 | 69 | 7 | CNB | KANPUR CENTRAL JN. | NCR | N | confirmed_scheduled_halt | 18 Jan 11:23 | 18 Jan 13:02 | 18 Jan 11:28 | 18 Jan 13:13 | 1 | 439.9 | - | report_after_next_stop_arrival |
| 8 | 72 | 8 | ON | UNNAO JN. | NR | Y | confirmed_scheduled_halt | 18 Jan 11:54 | 18 Jan 13:36 | 18 Jan 11:56 | - | 1 | 457.5 | - | - |
| 9 | - | - | AMS | AMAUSI | NR | Y | uncertain_station_entry | 18 Jan 12:47 | - | 18 Jan 12:47 | - | 0 | - | - | missing_seq;missing_distance_km;unreported_apparent_actual;act_dep_before_act_arr |
| 10 | 82 | 9 | LJN | LUCKNOW JN. | NER | N | unreported_scheduled_halt | 18 Jan 13:00 | - | 18 Jan 13:00 | - | 0 | 512.2 | - | unreported_apparent_actual |

---

## 6. Observations vs. Assumptions

### Observations (Directly Measured)
1. All `158` raw CSVs matched `data/manifest.json` SHA-256 and byte counts (`158 / 158`); `156` trains had winter rows (`12326` and `15934` had `0`).
2. `5,430` exact duplicate rows occurred across `136` trains exclusively on `2026-01-01` and `2026-01-02`.
3. `750` duplicate `(train_no, date, station_code)` groups existed post-dedup (`730` one-reported/one-unreported pairs; `20` both-unreported pairs), resulting in `770` quarantined rows and `0` remaining duplicate keys.
4. `6,894 / 6,894` winter runs contain a `seq == 0` origin row; across `3,441` origin rows with both `act_arrival` and `act_departure`, the two timestamps differ on `2,700` rows (`78.5%`).
5. `95,869` reported stops (`71.5%`) have `reported_at_ist < act_departure_ist`, `10` have `reported_at_ist < act_arrival_ist`, and `950` consecutive reported pairs (`448` runs) have `reported_at(i) > reliable_act_arrival(i+1)`.
6. `5` runs of train `16318` contain a scheduled arrival inversion (`NCJ 22:15 → CAPE 22:00`), whereas `0` reliable actual arrival inversions and `0` >1 km distance drops occur along `reconstructed_seq`.
7. `1,041 / 1,055` stations reconcile across the 3 pinned references, including `7` NR stations absent from V1's Dec-2022 NR list (`ROZA, MBDP, VVKP, SBTJ, MCTM, NNGL, PYLA`), leaving `14` unmatched codes marked `UNKNOWN`.

### Assumptions & Decisions Requiring Stage 2 Confirmation
1. **Unreported duplicate shadows:** In the `730` `(reported=1, reported=0)` duplicate groups, Stage 1 retains the verified `reported=1` stop (with `duplicate_shadow_quarantined` flags) and quarantines the `reported=0` shadow. For the `91` groups where the shadow had a differing `sch_arrival` and `60` where it had a differing `seq`, Stage 2 should confirm whether `reported=1`'s schedule reflects the active timetable.
2. **Boundary station zone precedence:** Where `IR_OFFICIAL_2022` and `CRIS_STATIONS_FINAL` disagree on zone (`SHG, GRMR, ML, RBH`), Stage 1 uses `IR_OFFICIAL_2022` (matching V1's NR definition) and flags `has_reference_zone_disagreement = True`.
3. **Origin `act_arrival` semantics when `act_departure` is blank (`1,936` origins, e.g., `12004 NDLS`):** Stage 1 keeps `reliable_act_departure_ist = NaT` and records `origin_departure_status = reported_origin_arrival_only_dep_missing` rather than assuming `act_arrival == act_departure`. Stage 2 should decide whether `reliable_act_arrival_ist` at `seq == 0` is admissible as an origin status trigger when `act_departure` is absent.
4. **Unmatched station codes (`SFM`, `KRTP`, `XX-BTIO`, and 11 `seq=NaN` entries):** Kept as `railway_zone = "UNKNOWN"`. Notably, `SFM` (`131` rows, `112` reported, Punjab coordinates) is geographically inside Northern Railway; if Stage 2 wishes to include `SFM` in the NR focus, an authoritative official code source should be pinned first rather than hardcoding it manually.
5. **Winter-only Stage 1 tables:** Full multi-year raw CSVs (`3.33M` rows) are preserved unmodified in `data/v2/raw/trains/`, while `data/v2/stage1/*.parquet` covers `2025-12-01`..`2026-01-31` for direct apples-to-apples comparison against V1. The script can be parameterized for wider windows in later stages without re-downloading.
