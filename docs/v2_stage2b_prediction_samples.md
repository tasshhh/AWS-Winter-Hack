# Fog Mode V2 — Stage 2B: Prediction Samples (`Build one row per prediction`)

> **Historical study.** This document records the earlier 158-train Northern Railway pipeline at Stage 2B (`485,453` pairs across `5,750` journeys). Its sample counts and stage status describe that run. For the released dataset splits see [V2.2/Release/README.md](../V2.2/Release/README.md); for the serving model and current evaluation see [models/README.md](../models/README.md) and [docs/research-history.md](research-history.md).

**Project:** Fog Mode — Indian Railways Delay Prediction (Northern Railway focus)  
**Stage:** Stage 2B — Primary trigger–destination prediction example construction. *(Historical stage status at Stage 2B completion: no train/validation/test splits were assigned in Stage 2B; Stage 2C was subsequently completed in [v2_stage2c_temporal_validation.md](v2_stage2c_temporal_validation.md).)*
**Scripts:** `scripts/v2/stage2b_build_samples.py`, `scripts/v2/test_stage2b_build_samples.py`  
**Reproduction command:** `py scripts/v2/stage2b_build_samples.py`  
**Environment:** Python `3.14.6` · Windows-11 · pandas `3.1.1` · numpy `2.5.4` · pyarrow `26.0.1`

> **Important Statistical Dependence Note:** These `485,453` prediction examples **share journeys, triggers, and destination outcomes** (`5,750` journeys, `58,243` distinct triggers, `58,299` distinct destination events — median `7` triggers per destination event, max `39`; median `45` samples per journey, max `780`). **Do not describe or treat them as independent journeys.**

---

## 1. Verified Read-Only Inputs

All upstream manifests were verified before loading; zero V1, Stage 1, or Stage 2A files were modified.

| Upstream Input | Bytes | SHA-256 |
|---|---:|---|
| `data/v2/stage1/routes_reconstructed.parquet` (verified via `SHA256SUMS.stage1`, `6/6`) | 13,803,983 | `bb5d9072f8ccaae1a2a3f09ddc58af6725963854c131272b9977068b99fdce04` |
| `data/v2/stage2/eligibility/observation_eligibility.parquet` (verified via `SHA256SUMS.stage2a`, `11/11`) | 7,712,782 | `b7664b95124313850e54505b3ab774e7eaad528860162c3f70400517f6116d8f` |
| `data/v2/stage2/eligibility/eligible_primary_triggers.parquet` (`X`) | 3,966,366 | `5eda1a4d9a527d6d0534c15a884a005a0575796a1a8e04fd70c351c9ca5075b3` |
| `data/v2/stage2/eligibility/eligible_primary_destinations.parquet` (`Y`) | 3,974,619 | `e89271e56a49ed21213740c6e451f454c82c4b35654a7a15e3d0be0285af5f59` |
| `data/v2/stage2/eligibility/stale_triggers.parquet` | 29,288 | `a15efdecbd37d04c9afce4511bd4b0ab736cad6c78db1f41938fd7d8d656ad33` |
| `data/timetable/raw/ntes_cache_2025_11/indianrailways-gtfs.tar.gz` (local Nov-2025 NTES snapshot) | 48,894,747 | `db3537e78010d13ea445655f795102c9216d5322a1b368267ccd00e9424426d3` |

---

## 2. Output Artifacts & Data Dictionary

Published atomically from a temporary staging directory into `data/v2/stage2/samples/` and `data/v2/metadata/stage2/`:

| Artifact Path | Rows × Cols | Scope / Key | Policy Note |
|---|---:|---|---|
| `data/v2/stage2/samples/prediction_context.parquet` | `485,453` × `21` | `sample_id` | Strict 21-column allowlist; join keys + prediction-time / schedule-assumption inputs |
| `data/v2/stage2/samples/prediction_targets.parquet` | `485,453` × `7` | `sample_id` | Exact 7-column outcome table (`target_only` + IDs) |
| `data/v2/stage2/samples/route_context.parquet` | `485,453` × `12` | `sample_id` | Full-route multi-zone context (`route_availability_validation_required`; **unapproved for training** pending timetable availability verification) |
| `data/v2/stage2/samples/prediction_audit.parquet` | `485,453` × `23` | `sample_id` | Provenance, DQ flags, chronology & route caveats (`audit_only`, strictly outside features) |
| `data/v2/stage2/samples/stage2a_key_map.parquet` | `158,306` × `9` | `observation_id` | 1:1 map between unchanged Stage 2A positional IDs and canonical Stage 2B IDs |
| `data/v2/stage2/samples/pass_through_audit.parquet` | `5,768` × `41` | `observation_id` | Snapshot-based NTES PTT/WTT audit of equal-schedule non-endpoint candidates (outside prediction context) |
| `data/v2/stage2/samples/rejected_time_pairs.parquet` | `249` × `15` | `sample_id` | Downstream pairs rejected because `y.a <= x.t` (`destination_actual_arrival_le_prediction_timestamp`) |
| `data/v2/metadata/stage2/column_policy.json` | 7 tables | Table × Column | Explicit role per column + denylist; default-deny for unclassified columns |
| `data/v2/metadata/stage2/stage2b_summary.json` | — | — | Checkpoints, waterfall, traces, quantiles, input/output hashes, test results |
| `data/v2/metadata/stage2/SHA256SUMS.stage2b` | 12 files | Repo-relative | Checksums covering all 7 Parquets, `column_policy.json`, `stage2b_summary.json`, scripts, tests, and this report |

### 2.1 Canonical Identifiers & Exact Formulas

All timestamps are timezone-aware `Asia/Kolkata` at full source microsecond precision. Let `i = reconstructed_seq`, `s = sch_arrival_ist`, `a = reliable_act_arrival_ist`, `t = reported_at_ist`, with `x` = trigger and `y` = destination:

- `journey_id = train_no + "|" + YYYY-MM-DD` (original journey start date; train numbers preserved as strings).
- `observation_id = journey_id + "|" + station_code + "|" + original_seq_int` (base-10 integer string, or literal `"NA"` when `original_seq` is missing).
- `trigger_id = x.observation_id`, `destination_event_id = y.observation_id`.
- `sample_id = sha256_hex_lowercase(UTF-8(trigger_id + "->" + destination_event_id))`.
- All durations are signed exact `total_seconds() / 60.0` (fractional seconds and midnight crossings preserved; never integer-truncated, clipped, or filled):
  - `current_delay_min = (x.a - x.s) / 60`
  - `reporting_latency_min = (x.t - x.a) / 60`
  - `scheduled_remaining_min = (y.s - x.t) / 60`
  - `scheduled_segment_duration_min = (y.s - x.s) / 60`
  - `target_arrival_delay_min = (y.a - y.s) / 60`
  - `target_delay_change_min = target_arrival_delay_min - current_delay_min`
  - `actual_remaining_min = (y.a - x.t) / 60`
- **Verified algebraic identities** (`rtol = 0`, `atol = 1e-8` min):
  - `max |(current_delay_min + target_delay_change_min) - target_arrival_delay_min| = 0.00e+00` min
  - `max |(scheduled_remaining_min + target_arrival_delay_min) - actual_remaining_min| = 2.27e-13` min

### 2.2 Key Table Column Definitions (`prediction_context`, `prediction_targets`, `route_context`, `prediction_audit`)

- **`prediction_context.parquet` (21 columns, exact allowlist):** `sample_id`, `journey_id`, `trigger_id`, `destination_event_id` (`identifier_only`); `train_no`, `journey_date`, `current_station_code`, `current_zone`, `prediction_timestamp_ist`, `current_actual_arrival_ist`, `reporting_latency_min` (`prediction_time_available`); `train_type`, `destination_station_code`, `destination_zone`, `current_original_seq`, `destination_original_seq`, `current_scheduled_arrival_ist`, `destination_scheduled_arrival_ist`, `current_delay_min`, `scheduled_remaining_min`, `scheduled_segment_duration_min` (`schedule_assumption_required`). Explicitly excludes actual departures, `departed`, actual dwell, raw platforms, `lat`/`lng`, destination actuals, future reports, full-journey reporting aggregates, and retrospective flags.
- **`prediction_targets.parquet` (7 columns):** `sample_id`, `destination_event_id` (`identifier_only`); `destination_actual_arrival_ist`, `destination_reported_at_ist`, `target_arrival_delay_min`, `target_delay_change_min`, `actual_remaining_min` (`target_only`).
- **`route_context.parquet` (12 columns, unapproved for training until timetable availability is verified):** `sample_id` (`identifier_only`); `current_reconstructed_seq`, `destination_reconstructed_seq`, `intermediate_scheduled_halts` (strictly between `x.i` and `y.i`, `halts_here = 1`, excluding unsequenced, explicit pass-throughs, and `inferred_pass_through = True`), `intermediate_non_nr_halts` (known zones ≠ `NR`), `intermediate_unknown_zone_halts` (`UNKNOWN`/missing zones), `zone_transition_count` (adjacent known-zone changes along inclusive `[x.i..y.i]`, never bridging `UNKNOWN`), `zone_path_complete` (`bool`, `False` when any `UNKNOWN` zone occurs on `[x.i..y.i]`), `current_distance_km`, `destination_distance_km`, `remaining_distance_km` (`destination - current` when both present and `>= 0`, else null) (`route_availability_validation_required`); `route_context_quality` (`audit_only`).
- **`prediction_audit.parquet` (23 columns):** `sample_id` (`identifier_only`) plus `train_no`, `journey_date`, endpoint `raw_csv_row_index`, `original_seq`, `stage2a_obs_id`, endpoint `dq_flags`, duplicate-shadow indicators, `destination_was_stale_trigger` (`637` accepted samples), chronology indicators, `timetable_assumption_note`, `route_context_caveat`, and `route_unapproved_for_training = True` (`audit_only`).

---

## 3. Logged Step Checkpoints & Pair Waterfall

### 3.1 Step Checkpoints (Steps 1 → 8)

| Step | Input Rows | Output Rows | Measured Result | Status |
|---|---:|---:|---|---|
| `1.verify_checksums` | — | 17 | `stage1=6/6`, `stage2a=11/11` verified | PASS |
| `1.load_and_check_inputs` | 158,306 | 158,306 | `obs=158,306`, `X=64,264` (`0` stale), `Y=64,399` (`135` stale retained), 1:1 join with `R` | PASS |
| `1a.normalize_identifiers` | 158,306 | 158,306 | `158,306` unique `observation_id`, `6,894` `journey_id` (1:1 map, shuffle invariant) | PASS |
| `1b.audit_pass_throughs` | 158,306 | 5,768 | `5,768` candidates / `139` trains (`0` in `X`/`Y`): `4,645` inferred, `1,008` missing WTT, `97` unmatched, `18` PTT | PASS |
| `2.B01_enumerate_downstream_pairs` | 64,264 | 485,702 | `485,702` downstream pairs (`x.i < y.i`) before time check | PASS |
| `2.B02_time_filter_valid_pairs` | 485,702 | 485,453 | `249` rejected (`y.a <= x.t`), `485,453` valid pairs, `60,535` overdue (`y.s <= x.t`) | PASS |
| `3.build_prediction_context` | 485,453 | 485,453 | Exact `21`-column allowlist | PASS |
| `4.build_prediction_targets` | 485,453 | 485,453 | Exact `7`-column schema, `0` missing, shared-destination invariants hold | PASS |
| `5.build_route_context` | 485,453 | 485,453 | `0` changed halt counts, `11,351` incomplete-zone paths, `0` missing/negative distances, `0` segment conflicts | PASS |
| `6.build_audit_and_column_policy` | 485,453 | 485,453 | `23` audit cols; all `7` tables fully classified in `column_policy.json` | PASS |
| `7.prepublish_validation` | 485,453 | 485,453 | `id1_err=0.00e+00`, `id2_err=2.27e-13`, `12004` nested-loop `60==60`, `BOY` absent from `X` | PASS |
| `8.publish_and_reload_verify` | 485,453 | 7 tables | Temp-staged, published cleanly, reloaded & verified | PASS |

### 3.2 Pair Waterfall & Distinct Entity Counts

| Stage / Metric | Measured Count |
|---|---:|
| Eligible triggers (`X`) / destinations (`Y`) | `64,264` / `64,399` |
| **B01 — Downstream pairs (`x.i < y.i`, same journey)** | **485,702** |
| Rejected time pairs (`y.a <= x.t`, saved in `rejected_time_pairs.parquet`) | **249** |
| **B02 — Valid primary prediction pairs (`y.a > x.t`)** | **485,453** |
| Distinct trains represented | **137** |
| Distinct journeys represented | **5,750** |
| Distinct trigger observations (`trigger_id`) | **58,243** |
| Distinct destination observations (`destination_event_id`) | **58,299** |
| Valid pairs with overdue destination schedule (`y.s <= x.t`) | **60,535** (`12.47%`) |
| Valid pairs crossing midnight (`date(x.t) != date(y.a)`) | **94,387** (`19.44%`) |
| Valid pairs whose destination was a Stage 2A stale trigger (`Y \ X`) | **637** (`0.13%`) |

### 3.3 Step 1b Snapshot Pass-Through Audit Summary (`pass_through_audit.parquet`)

*(Snapshot-based inferences from local Nov-2025 NTES `trainServiceProfile` PTT/WTT arrays; never used to assign `reconstructed_seq`, impute times, add endpoints, or drop pairs.)*

- **Candidates:** `5,768` non-origin, non-terminal rows with `sch_arrival_ist == sch_departure_ist` across `139` trains (`5,761` without sequence, `7` sequenced; `0` in `X`, `0` in `Y`).
- **Classification breakdown:**
  - `inferred_pass_through` (`unique_interior_wtt_only_equal_source_schedule`): **`4,645`**
  - `missing_timetable_evidence` (`missing_or_empty_wtt` across 27 trains): **`1,008`**
  - `unmatched_wtt_code` (`station_absent_from_ptt_and_wtt`): **`97`**
  - `present_in_ptt` (`station_present_in_ptt`): **`18`**
- **Service weekday discrepancies (recorded separately):** **`0`** across all `5,768` candidates.
- **WTT vs. source timing differences flagged (never rewritten):** `4,556 / 4,645` inferred rows differ in `HH:MM` from WTT `WTT_STA`/`WTT_STD`.
- **Train `12004` check:** **`60`** `AMS` rows + **`1`** `CPB` row (all `61` unsequenced and classified `inferred_pass_through`; never counted as passenger halts).
- **Train `15705` `BNY` on `2026-01-12` check:** `15705|2026-01-12|BNY|118` (`reconstructed_seq=15`, `halts_here=1`, `source=22:38`, `WTT_STA=WTT_STD=22:35`, `PTT=0`, `WTT=1`) is WTT-only (`inferred_pass_through = True`) and lies strictly inside **`0`** accepted pairs (journey `15705|2026-01-12` has `0` accepted NR pairs). Consequently, **`0`** accepted samples had a changed passenger halt count due to `inferred_pass_through = True`.

### 3.4 Route Context Quality Breakdown (`route_context.parquet`)

| `route_context_quality` | Samples | Share |
|---|---:|---:|
| `ok` | 474,102 | 97.66% |
| `incomplete_zone_path_unknown_zone` | 11,351 | 2.34% |
| `missing_distance_km` / `negative_distance_diff` / `unresolved_equal_time_in_segment` / `duplicate_conflict_in_segment` / `schedule_order_conflict_in_segment` | **0** each | 0.00% |

---

## 4. Train `12004` Verification & Sample Traces

### 4.1 Independent Nested-Loop Parity for Train `12004`
- Independent nested-loop enumeration over `X` and `Y` for train `12004` yielded **`60`** `sample_id` values — an **exact 100% set match** with the main join (`60` `GZB → ON` samples).
- **Train `12004` on `2025-12-01` (`GZB → ON`):**
  - `sample_id`: `578b4d1479b32b629b846ffde07be862661fdef116121f53f5962745a8509aad`
  - `trigger_id`: `12004|2025-12-01|GZB|8` → `destination_event_id`: `12004|2025-12-01|ON|72`
  - `x.s = 2025-12-01 06:40:00+05:30`, `x.a = 2025-12-01 06:44:00+05:30`, `x.t = 2025-12-01 06:44:20.414264+05:30`
  - `y.s = 2025-12-01 11:54:00+05:30`, `y.a = 2025-12-01 12:02:00+05:30`, `y.t = 2025-12-01 12:02:56.575917+05:30`
  - `current_delay_min = +4.0`, `target_arrival_delay_min = +8.0`, `target_delay_change_min = +4.0`, `reporting_latency_min = 0.340238`, `scheduled_remaining_min = 309.659762`, `actual_remaining_min = 317.659762`
  - `intermediate_scheduled_halts = 5`, `intermediate_non_nr_halts = 5` (`ALJN, TDL, ETW, PHD, CNB`, all `NCR`), `intermediate_unknown_zone_halts = 0`, `zone_transition_count = 2` (`NR → NCR → NR`), `remaining_distance_km = 432.915` km.

### 4.2 Seven Required Diagnostic Traces (Smallest `sample_id` Breaks Ties)

| Category | Category Count | `sample_id` (or `observation_id`) | Journey & Pair | Key Timestamps (IST) & Measured Values |
|---|---:|---|---|---|
| **1. Maximum target delay** | 485,453 | `c9df9f83dd2163b0...` | `15558\|2026-01-06` `LKO (6) → AY (7)` | `x.a = 07 Jan 22:33`, `x.t = 07 Jan 22:47:10`, `y.s = 07 Jan 01:05`, `y.a = 08 Jan 01:06`; `curr=+1,463.0`, **`target=+1,441.0`**, `change=-22.0`, `sched_rem=-1,302.18`, `act_rem=+138.82` min |
| **2. Greatest recovery** | 485,453 | `9f7f252b488c891d...` | `15116\|2025-12-28` `HPU (4) → JNU (15)` | `x.a = 28 Dec 17:51`, `x.t = 28 Dec 17:56:20`, `y.s = 29 Dec 08:00`, `y.a = 29 Dec 07:12`; `curr=+141.0`, `target=-48.0`, **`change=-189.0`**, `act_rem=+795.65` min, `10` inter halts |
| **3. Midnight crossing** | 94,387 | `000031e85d97bc94...` | `14054\|2025-12-14` `KART (6) → NUR (21)` | `x.t = 14 Dec 22:52:33`, `y.s = 15 Dec 03:46`, `y.a = 15 Dec 04:14`; `curr=+7.0`, `target=+28.0`, `change=+21.0`, `sched_rem=+293.45`, `act_rem=+321.45` min, `14` inter halts |
| **4. Overdue schedule (`y.s <= x.t`)** | 60,535 | `0000f8382c17301a...` | `14674\|2026-01-18` `SIR (10) → RPJ (11)` | `x.t = 18 Jan 23:27:32`, `y.s = 18 Jan 17:18`, `y.a = 18 Jan 23:49`; `curr=+387.0`, `target=+391.0`, **`sched_rem=-369.54`**, `act_rem=+21.46` min |
| **5. Missing distance** | **0** | *(empty category — 0 samples)* | — | All `485,453` valid pairs have non-null `current_distance_km`, `destination_distance_km`, and nonnegative `remaining_distance_km` (`min = 0.134` km) |
| **6. Rejected time pair (`y.a <= x.t`)** | 249 | `0071853139526005...` | `16031\|2026-01-18` `OKA (48) → NZM (49)` | `x.t = 19 Jan 20:13:22.65`, `y.a = 19 Jan 20:11:00`, `y.t = 19 Jan 20:18:49.93`; **`act_rem=-2.3775` min** (rejected: `destination_actual_arrival_le_prediction_timestamp`) |
| **7. Stale `12371` `BOY` trigger** | 0 in `X` | `12371\|2026-01-12\|BOY\|164` (`obs_id=33373`) | Absent from `X` (`0` trigger samples); present in `Y` | `a = 12 Jan 19:51:00`, `t = 12 Jan 22:57:22.97`; witness `MBDP` (`t = 12 Jan 22:50:09.34`). Only upstream NR trigger `BSB` reported `19:56:47` (`> 19:51`), so `BSB→BOY` was rejected (`-5.79` min) in `rejected_time_pairs.parquet` (`0` valid dest pairs for `BOY`, while `637` valid samples target other stale rows in `Y`) |

---

## 5. Distributions & Missing Counts (`485,453` Valid Samples)

### 5.1 Missing Value Counts Across All Four Sample Tables
- `prediction_context.parquet`: **`0` missing** across all `21` columns.
- `prediction_targets.parquet`: **`0` missing** across all `7` columns.
- `route_context.parquet`: **`0` missing** across all `12` columns (including `remaining_distance_km`).
- `prediction_audit.parquet`: **`0` missing** across all `23` columns.

### 5.2 Distribution Quantiles (`min / p05 / median / p95 / max`)

| Metric | Count | Min | p05 | Median | p95 | Max |
|---|---:|---:|---:|---:|---:|---:|
| `current_delay_min` | 485,453 | -169.0 | -5.0 | 18.0 | 150.0 | 1,463.0 |
| `target_arrival_delay_min` | 485,453 | -136.0 | -2.0 | 33.0 | 200.0 | 1,441.0 |
| `target_delay_change_min` | 485,453 | -189.0 | -25.0 | 9.0 | 101.0 | 621.0 |
| `reporting_latency_min` | 485,453 | 0.0012 | 0.1921 | 1.9167 | 12.7929 | 261.7191 |
| `scheduled_remaining_min` | 485,453 | -1,302.1771 | -47.4372 | 118.3140 | 665.8421 | 1,408.4553 |
| `scheduled_segment_duration_min` | 485,453 | 5.0 | 20.0 | 153.0 | 707.0 | 1,411.0 |
| `actual_remaining_min` | 485,453 | 0.0148 | 18.8149 | 162.9200 | 757.9131 | 1,879.1497 |
| `remaining_distance_km` | 485,453 | 0.1340 | 15.4160 | 126.1310 | 564.9258 | 1,107.2430 |
| `intermediate_scheduled_halts` | 485,453 | 0 | 0 | 5 | 20 | 39 |
| `intermediate_non_nr_halts` | 485,453 | 0 | 0 | 0 | 0 | 9 |
| **Samples per train** | 137 trains | 8 | 54.0 | 1,313 | 12,319.4 | 39,668 |
| **Samples per journey** | 5,750 journeys | 1 | 1.0 | 45 | 300.0 | 780 |
| **Samples per trigger (`trigger_id`)** | 58,243 triggers | 1 | 1.0 | 7 | 22.0 | 39 |
| **Samples per destination event** | 58,299 dests | 1 | 1.0 | 7 | 22.0 | 39 |

---

## 6. Test & Integrity Verification

- **Unit & benchmark test suite (`py -O -m unittest discover -s scripts/v2 -p test_stage2b_build_samples.py -v`):** **`10 / 10` passed (`0` failures)** — executed with `-O` to confirm all runtime `require(...)` checks run without `assert` elimination.
- **Checksums verified:**
  - V1 `data/SHA256SUMS`: `82 / 82` passed.
  - Stage 1 `data/v2/metadata/SHA256SUMS.stage1`: `6 / 6` passed.
  - Stage 2A `data/v2/metadata/stage2/SHA256SUMS.stage2a`: `11 / 11` passed.
  - Stage 2B `data/v2/metadata/stage2/SHA256SUMS.stage2b`: **`12 / 12` passed** (all 7 Parquets, `column_policy.json`, `stage2b_summary.json`, `stage2b_build_samples.py`, `test_stage2b_build_samples.py`, and `docs/v2_stage2b_prediction_samples.md`).

**Historical milestone:** Stage 2B stopped here prior to [Stage 2C](v2_stage2c_temporal_validation.md). For the superseding three-region release, see [V2.2/Release/README.md](../V2.2/Release/README.md).
