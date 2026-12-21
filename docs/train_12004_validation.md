# Train 12004 Independent Dataset Validation Report

> **Historical pilot study.** This document records the initial single-train winter pilot for service `12004` (`NDLS`–`LJN`). For the released three-region dataset see [V2.2/Release/README.md](../V2.2/Release/README.md); for the serving model and current evaluation see [models/README.md](../models/README.md) and [docs/research-history.md](research-history.md).

**Project:** Fog Mode — Indian Railways Delay Prediction (Northern Railway focus)  
**Scope:** Independent download, inspection, journey validation, and leakage audit of train `12004` (`SHATABDI EXPRESS`, New Delhi `NDLS` → Lucknow Jn `LJN`)  
**Dataset source:** [`yadavsaurabh/indian-railways-runs`](https://huggingface.co/datasets/yadavsaurabh/indian-railways-runs)  
**Dataset revision:** `d131017ee61b65681a1908025b93813169e8fb8f`  
**Inspection script:** `scripts/inspect_train.py`  
**Raw file:** `data/raw/trains/12004.csv` (unmodified HTTP response bytes)  
**Metadata sidecar:** `data/metadata/12004.json`

---

## 1. Download & Provenance

| Field | Measured Value |
|---|---|
| Source URL | `https://huggingface.co/datasets/yadavsaurabh/indian-railways-runs/resolve/d131017ee61b65681a1908025b93813169e8fb8f/trains/12004.csv` |
| Dataset Revision | `d131017ee61b65681a1908025b93813169e8fb8f` |
| HTTP Status / Content-Type | `200` / `text/plain; charset=utf-8` |
| ETag | `W/"9d1eb6af7c201667c1f27176edb377af254e34f5"` |
| Downloaded At (UTC) | `2026-12-17T04:44:11.775157+00:00` |
| File Size (bytes) | `2,205,811` |
| SHA-256 Checksum | `98406916edeca894f61f8d7f338e24496a6978bcd8a100dd9b89778baad7710f` |
| CSV Structure Validation | Valid UTF-8 CSV; 24 header columns, `12,529` data rows, 0 ragged rows |

---

## 2. Full Dataset Inspection (`2020-01-12` to `2026-09-01`)

### 2.1 High-Level Summary

| Metric | Measured Value |
|---|---|
| Train Number / Name / Type | `12004` / `SHATABDI EXPRESS` / `SHT` |
| Total Rows × Columns | `12,529` × `24` |
| Earliest Journey Start Date (`date`) | `2020-01-12` |
| Latest Journey Start Date (`date`) | `2026-09-01` |
| Unique Journey Dates | `1,246` |
| Unique Station Codes | `23` (`AJ, ALJN, AMS, BKHA, BPU, CNB, CNJ, CNJO, CPB, ETW, GZB, JJK, JTU, LJN, MKG, NDLS, ON, PHD, PJY, PNKD, POF, SIC, TDL`) |
| Exact Duplicate Rows (extra / total involved) | `70` extra (`140` involved across 7 dates: `2024-01-01..03`, `2025-01-01..02`, `2026-01-01..02`) |
| Duplicate `(train_no, date, station_code, seq)` Keys (extra / involved) | `917` extra (`1,824` involved) — `910` extra on non-null `seq` (`1,810` involved) |
| Duplicate `(train_no, date, station_code)` Keys (extra / involved) | `917` extra (`1,824` involved) |
| Reported vs. Unreported Rows (`reported`) | `9,215` reported (`73.55%`) / `3,314` unreported (`26.45%`) |
| Scheduled Halts vs. Pass-Through (`halts_here`) | `12,164` halts (`97.09%`) / `365` pass-through (`2.91%`) |

**Yearly coverage (observed):**

| Year | Rows | Unique Dates | Date Span | Reported | Unreported |
|---|---:|---:|---|---:|---:|
| 2020 | 190 | 19 | `2020-01-12` .. `2020-03-20` | 125 | 65 |
| 2021 | 100 | 10 | `2021-11-19` .. `2021-12-31` | 63 | 37 |
| 2022 | 1,209 | 121 | `2022-01-07` .. `2022-12-30` | 786 | 423 |
| 2023 | 1,410 | 141 | `2023-01-02` .. `2023-12-31` | 995 | 415 |
| 2024 | 3,690 | 366 | `2024-01-01` .. `2024-12-31` | 2,859 | 831 |
| 2025 | 3,640 | 362 | `2025-01-01` .. `2025-12-30` | 2,808 | 832 |
| 2026 | 2,290 | 227 | `2026-01-01` .. `2026-09-01` | 1,579 | 711 |

*(Note: The 2020-03-21 to 2021-11-18 gap matches the pandemic suspension window noted in the dataset card; sparse sampling also persists through 2022–2023 before near-daily coverage starts in 2024.)*

### 2.2 Schema, Inferred Dtypes, and Missing Values (Including Empty Strings)

Loaded with `train_no`, `station_code`, `platform`, and date/time fields preserved as strings (`pandas 3.1.1` string dtype `str`). Every missing value in the raw CSV is an empty string (`""`); zero whitespace-only cells were found.

| Column | Dtype | Pandas NA | Empty String | Whitespace-Only | Total Missing | Missing % |
|---|---|---:|---:|---:|---:|---:|
| `date` | `str` | 0 | 0 | 0 | 0 | 0.00% |
| `train_no` | `str` | 0 | 0 | 0 | 0 | 0.00% |
| `train_name` | `str` | 0 | 0 | 0 | 0 | 0.00% |
| `train_type` | `str` | 0 | 0 | 0 | 0 | 0.00% |
| `seq` | `float64` | 1,253 | 1,253 | 0 | 1,253 | 10.00% |
| `station_code` | `str` | 0 | 0 | 0 | 0 | 0.00% |
| `halts_here` | `int64` | 0 | 0 | 0 | 0 | 0.00% |
| `sch_arrival` | `str` | 0 | 0 | 0 | 0 | 0.00% |
| `sch_arrival_date` | `str` | 0 | 0 | 0 | 0 | 0.00% |
| `sch_departure` | `str` | 0 | 0 | 0 | 0 | 0.00% |
| `sch_departure_date` | `str` | 0 | 0 | 0 | 0 | 0.00% |
| `act_arrival` | `str` | 428 | 428 | 0 | 428 | 3.42% |
| `act_arrival_date` | `str` | 428 | 428 | 0 | 428 | 3.42% |
| `act_departure` | `str` | 1,357 | 1,357 | 0 | 1,357 | 10.83% |
| `act_departure_date` | `str` | 1,357 | 1,357 | 0 | 1,357 | 10.83% |
| `delay_arrival_min` | `float64` | 5,229 | 5,229 | 0 | 5,229 | 41.74% |
| `delay_departure_min` | `float64` | 2,381 | 2,381 | 0 | 2,381 | 19.00% |
| `platform` | `str` | 1,496 | 1,496 | 0 | 1,496 | 11.94% |
| `distance_km` | `float64` | 1,681 | 1,681 | 0 | 1,681 | 13.42% |
| `lat` | `float64` | 3,313 | 3,313 | 0 | 3,313 | 26.44% |
| `lng` | `float64` | 3,313 | 3,313 | 0 | 3,313 | 26.44% |
| `departed` | `int64` | 0 | 0 | 0 | 0 | 0.00% |
| `reported` | `int64` | 0 | 0 | 0 | 0 | 0.00% |
| `reported_at` | `str` | 3,314 | 3,314 | 0 | 3,314 | 26.45% |

*(Note: `platform` contains 13 distinct string values: `01`, `03`, `1`, `12`, `2`, `3`, `4`, `5`, `56`, `6`, `7`, `8`, `9` — zero-padded variants like `01`/`1` coexist, confirming `platform` must remain a string.)*

### 2.3 Duplicate Key Breakdown

- **Exact duplicates (70 extra rows / 140 involved):** Seven complete 10-row journeys (`2024-01-01`, `2024-01-02`, `2024-01-03`, `2025-01-01`, `2025-01-02`, `2026-01-01`, `2026-01-02`) appear twice verbatim. Remarkably, the first copies of these January 1–3 runs are interleaved out of chronological order inside rows 850–939 (between `2022-08-29` and `2022-09-07`), while the second copies appear in chronological order in their respective years.
- **Non-exact duplicate `(train_no, date, station_code, seq)` keys (847 extra rows / 1,684 involved):**
  - **`LJN` (`seq=82`, 1,680 rows involved across 845 unique dates):** From `2020-01-12` through `2025-07-20`, almost every journey contains **two distinct `LJN` rows with `seq=82`**: one holding the operational stop (`sch_arrival` `12:45`, `12:50`, or `12:55`, with observed arrival/delay and `reported=1` from `2023-09-07` to `2025-07-20`), followed by a second synthetic/placeholder terminus row (`sch_arrival=13:00`, `act_arrival=13:00`, `delay_arrival_min=0.0`, `reported=0`). From `2025-07-21` onward (including the entire winter 2025–2026 window), only the single unreported `13:00` placeholder `LJN` row remains.
  - **`ON` (`seq=72`, 4 rows involved on `2022-08-29` and `2022-09-01`):** Each of those two dates has one `halts_here=0, reported=1` pass-through row (`sch_arrival=11:45`) and one `halts_here=1, reported=0` scheduled-halt placeholder row (`sch_arrival=11:54`).

---

## 3. Journey Validation Tables

All timestamps are Indian Standard Time (`+05:30`). `Calc Arr Delay` is independently computed as `(act_arrival_dt - sch_arrival_dt)` in minutes.

### 3.1 Complete Journey: `2025-12-01` (Required Reference Journey)

Rows: `10` | Reported: `8` | Unreported: `2` | Scheduled Halts: `10` | Pass-through: `0`

| Seq | Station | Halt | Sch Arr | Act Arr | Sch Dep | Act Dep | Src Arr Delay | Calc Arr Delay | Reported | Reported At | Platform | Dist (km) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | NDLS | 1 | 01 Dec 2025 06:10 | 01 Dec 2025 06:14 | 01 Dec 2025 06:10 | - | 4.0 | 4.0 | 1 | 2025-12-01T06:18:10.286847+05:30 | 9 | 0.3 |
| 8 | GZB | 1 | 01 Dec 2025 06:40 | 01 Dec 2025 06:44 | 01 Dec 2025 06:42 | 01 Dec 2025 06:55 | 4.0 | 4.0 | 1 | 2025-12-01T06:44:20.414264+05:30 | 2 | 24.4 |
| 26 | ALJN | 1 | 01 Dec 2025 07:47 | 01 Dec 2025 07:58 | 01 Dec 2025 07:49 | 01 Dec 2025 08:03 | 11.0 | 11.0 | 1 | 2025-12-01T07:58:53.346977+05:30 | 2 | 130.5 |
| 38 | TDL | 1 | 01 Dec 2025 08:45 | 01 Dec 2025 08:46 | 01 Dec 2025 08:47 | 01 Dec 2025 08:51 | - | 1.0 | 1 | 2025-12-01T08:51:24.177880+05:30 | 5 | 208.9 |
| 48 | ETW | 1 | 01 Dec 2025 09:40 | 01 Dec 2025 09:46 | 01 Dec 2025 09:42 | 01 Dec 2025 09:50 | 6.0 | 6.0 | 1 | 2025-12-01T09:46:49.347864+05:30 | 3 | 300.5 |
| 55 | PHD | 1 | 01 Dec 2025 10:14 | 01 Dec 2025 10:33 | 01 Dec 2025 10:15 | 01 Dec 2025 10:36 | 19.0 | 19.0 | 1 | 2025-12-01T10:36:40.256365+05:30 | 2 | 356.8 |
| 69 | CNB | 1 | 01 Dec 2025 11:23 | 01 Dec 2025 11:30 | 01 Dec 2025 11:28 | 01 Dec 2025 11:39 | 7.0 | 7.0 | 1 | 2025-12-01T11:32:50.956080+05:30 | 9 | 439.8 |
| 72 | ON | 1 | 01 Dec 2025 11:54 | 01 Dec 2025 12:02 | 01 Dec 2025 11:56 | 01 Dec 2025 12:06 | 8.0 | 8.0 | 1 | 2025-12-01T12:02:56.575917+05:30 | 1 | 457.3 |
| - | AMS | 1 | 01 Dec 2025 12:47 | 01 Dec 2025 12:48 | 01 Dec 2025 12:47 | 01 Dec 2025 12:47 | - | 1.0 | 0 | - | - | - |
| 82 | LJN | 1 | 01 Dec 2025 13:00 | 01 Dec 2025 13:00 | 01 Dec 2025 13:00 | 01 Dec 2025 13:00 | 0.0 | 0.0 | 0 | - | 6 | 512.2 |

**Notable details on `2025-12-01`:**
- Origin `NDLS` (`seq=0`) stores its departure time in `act_arrival` (`06:14`) and leaves `act_departure` blank.
- `TDL` (`seq=38`) has `Calc Arr Delay = 1.0` min, yet `Src Arr Delay` is blank.
- At `GZB`, `ALJN`, `ETW`, `CNB`, and `ON`, `reported_at` is **earlier** than `act_departure` (e.g., `GZB` reported at `06:44:20`, while `act_departure` is `06:55`, 10.66 minutes later).
- `AMS` has missing `seq`, `platform`, `distance_km`, and `reported=0`, yet contains `act_arrival = 12:48` (1 min after `12:47` `act_departure`).
- Terminus `LJN` has `reported=0` with `act_arrival == sch_arrival == 13:00` and `delay_arrival_min = 0.0`.

### 3.2 Severely Delayed Journey: `2025-12-30` (Peak Reported Delay: `522.0` min / 8 h 42 m)

Selected as the winter journey with the highest reported-stop arrival delay.  
Rows: `10` | Reported: `8` | Unreported: `2` | Scheduled Halts: `10` | Pass-through: `0`

| Seq | Station | Halt | Sch Arr | Act Arr | Sch Dep | Act Dep | Src Arr Delay | Calc Arr Delay | Reported | Reported At | Platform | Dist (km) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | NDLS | 1 | 30 Dec 2025 06:10 | 30 Dec 2025 12:00 | 30 Dec 2025 06:10 | - | 350.0 | 350.0 | 1 | 2025-12-30T12:01:03.810695+05:30 | 9 | 0.1 |
| 8 | GZB | 1 | 30 Dec 2025 06:40 | 30 Dec 2025 12:36 | 30 Dec 2025 06:42 | 30 Dec 2025 12:43 | 356.0 | 356.0 | 1 | 2025-12-30T12:36:58.440741+05:30 | 2 | 24.5 |
| 26 | ALJN | 1 | 30 Dec 2025 07:47 | 30 Dec 2025 15:51 | 30 Dec 2025 07:49 | 30 Dec 2025 16:21 | 484.0 | 484.0 | 1 | 2025-12-30T15:51:51.740923+05:30 | 2 | 130.6 |
| 38 | TDL | 1 | 30 Dec 2025 08:45 | 30 Dec 2025 17:18 | 30 Dec 2025 08:47 | 30 Dec 2025 17:23 | 513.0 | 513.0 | 1 | 2025-12-30T17:20:19.280932+05:30 | 5 | 208.8 |
| 48 | ETW | 1 | 30 Dec 2025 09:40 | 30 Dec 2025 18:20 | 30 Dec 2025 09:42 | 30 Dec 2025 18:27 | 520.0 | 520.0 | 1 | 2025-12-30T18:20:59.028467+05:30 | 3 | 300.5 |
| 55 | PHD | 1 | 30 Dec 2025 10:14 | 30 Dec 2025 18:56 | 30 Dec 2025 10:15 | 30 Dec 2025 18:59 | 522.0 | 522.0 | 1 | 2025-12-30T18:56:51.218895+05:30 | 2 | 356.8 |
| 69 | CNB | 1 | 30 Dec 2025 11:23 | 30 Dec 2025 19:55 | 30 Dec 2025 11:28 | 30 Dec 2025 20:05 | 512.0 | 512.0 | 1 | 2025-12-30T20:00:22.357115+05:30 | 9 | 439.7 |
| 72 | ON | 1 | 30 Dec 2025 11:54 | 30 Dec 2025 20:24 | 30 Dec 2025 11:56 | 30 Dec 2025 20:28 | 510.0 | 510.0 | 1 | 2025-12-30T20:28:17.328425+05:30 | 1 | 457.4 |
| - | AMS | 1 | 30 Dec 2025 12:47 | 30 Dec 2025 21:18 | 30 Dec 2025 12:47 | 30 Dec 2025 12:47 | - | 511.0 | 0 | - | - | - |
| 82 | LJN | 1 | 30 Dec 2025 13:00 | 30 Dec 2025 13:00 | 30 Dec 2025 13:00 | 30 Dec 2025 13:00 | 0.0 | 0.0 | 0 | - | 6 | 512.2 |

**Notable details on `2025-12-30`:**
- The train departed `NDLS` nearly 6 hours late (`+350` min), then lost another 2+ hours between `GZB` and `ALJN` (`+356` → `+484` min) and stayed >8.5 hours late through `ON` (`+510` min).
- This journey shows that unreported `LJN` (`13:00`, `0.0` min delay) is an **unreported schedule-echo placeholder** matching scheduled times rather than an observed arrival: the train passed `ON` at `20:24` and estimated `AMS` at `21:18` (`+511` min), making an actual `13:00` arrival at `LJN` physically impossible; unreported rows are therefore excluded from reliable arrival targets.
- Similarly, `AMS` (`reported=0`) shows `act_arrival = 21:18` (`+511` min) alongside `act_departure = 12:47` (the raw scheduled time, 8 h 31 m *before* arrival).
- At `ALJN`, `reported_at` is `15:51:51` while `act_departure` is `16:21` (29.1 min later), illustrating severe future-departure leakage if `act_departure` is treated as known at `reported_at`.

### 3.3 Journey with Missing & Unreported Records: `2026-01-18`

Selected from deduplicated winter journeys as the run combining a missing intermediate actual arrival (`ETW`), missing actual departures (`NDLS`, `ETW`, `PHD`, `ON`), missing `seq` (`AMS`), unreported stops (`ETW`, `AMS`, `LJN`), and severe reporting latency (`CNB`, `ON`).  
Rows: `10` | Reported: `7` | Unreported: `3` | Scheduled Halts: `10` | Pass-through: `0`

| Seq | Station | Halt | Sch Arr | Act Arr | Sch Dep | Act Dep | Src Arr Delay | Calc Arr Delay | Reported | Reported At | Platform | Dist (km) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | NDLS | 1 | 18 Jan 2026 06:10 | 18 Jan 2026 06:11 | 18 Jan 2026 06:10 | - | - | 1.0 | 1 | 2026-01-18T06:20:27.527711+05:30 | 9 | 0.4 |
| 8 | GZB | 1 | 18 Jan 2026 06:40 | 18 Jan 2026 06:55 | 18 Jan 2026 06:42 | 18 Jan 2026 07:03 | 15.0 | 15.0 | 1 | 2026-01-18T07:03:13.419845+05:30 | 2 | 24.3 |
| 26 | ALJN | 1 | 18 Jan 2026 07:47 | 18 Jan 2026 09:16 | 18 Jan 2026 07:49 | 18 Jan 2026 09:22 | 89.0 | 89.0 | 1 | 2026-01-18T09:22:22.140320+05:30 | 2 | 130.3 |
| 38 | TDL | 1 | 18 Jan 2026 08:45 | 18 Jan 2026 10:16 | 18 Jan 2026 08:47 | 18 Jan 2026 10:23 | 91.0 | 91.0 | 1 | 2026-01-18T10:16:11.811291+05:30 | 5 | 208.7 |
| 48 | ETW | 1 | 18 Jan 2026 09:40 | - | 18 Jan 2026 09:42 | - | - | - | 0 | - | 3 | - |
| 55 | PHD | 1 | 18 Jan 2026 10:14 | 18 Jan 2026 11:59 | 18 Jan 2026 10:15 | - | 105.0 | 105.0 | 1 | 2026-01-18T12:00:50.623567+05:30 | 2 | 356.7 |
| 69 | CNB | 1 | 18 Jan 2026 11:23 | 18 Jan 2026 13:02 | 18 Jan 2026 11:28 | 18 Jan 2026 13:13 | 99.0 | 99.0 | 1 | 2026-01-18T14:07:01.537316+05:30 | 9 | 439.9 |
| 72 | ON | 1 | 18 Jan 2026 11:54 | 18 Jan 2026 13:36 | 18 Jan 2026 11:56 | - | 102.0 | 102.0 | 1 | 2026-01-18T15:18:34.621404+05:30 | 1 | 457.5 |
| - | AMS | 1 | 18 Jan 2026 12:47 | 18 Jan 2026 14:44 | 18 Jan 2026 12:47 | 18 Jan 2026 12:47 | - | 117.0 | 0 | - | - | - |
| 82 | LJN | 1 | 18 Jan 2026 13:00 | 18 Jan 2026 13:00 | 18 Jan 2026 13:00 | 18 Jan 2026 13:00 | 0.0 | 0.0 | 0 | - | 6 | 512.2 |

**Notable details on `2026-01-18`:**
- Intermediate scheduled halt `ETW` (`seq=48`) has `reported=0` and completely blank `act_arrival`, `act_departure`, `delay_arrival_min`, and `distance_km`. In a next-stop prediction task triggered at `TDL`, the target (`ETW`) has an unavailable outcome — skipping ahead to `PHD` would leak future availability.
- `PHD` and `ON` are `reported=1` with valid `act_arrival`, but blank `act_departure` (and `departed=0`).
- `CNB` was reported at `14:07:01` (`65.0` min after `13:02` arrival and `31.0` min **after** the train had already arrived at the next stop `ON` at `13:36`), while `ON` was reported `102.6` min after its arrival (the maximum reporting latency in the entire 12,529-row dataset).

---

## 4. Detailed Edge-Case & Leakage Analysis

In each subsection below, **Observations** state directly measured facts from `data/raw/trains/12004.csv`, while **Assumptions / Interpretations** state inferred causes or operational implications that cannot be verified solely from this CSV.

### 4.1 Non-Contiguous and Missing Sequence Numbers
- **Observations:**
  - `seq` is missing on `1,253` rows (`10.00%` of the full dataset; `63` / `10.00%` in winter) — exactly 1 row per journey copy (`1,246` unique dates + `7` duplicated dates = `1,253`). These rows are almost exclusively `AMS` (`1,122`), `POF` (`90`), `CNJ` (`27`), `CPB` (`8`), plus 6 rare pass-through/halt rows (`BPU`, `ON`, `PJY`, `PNKD`, `SIC`). Every single missing-`seq` row has `reported=0`, blank `distance_km`, and blank `platform`.
  - Non-null `seq` values are always integers (`0` to `82`) and are **never contiguous** in any of the `1,246` journeys. In winter 2025–2026, the standard stop sequence is `0 (NDLS), 8 (GZB), 26 (ALJN), 38 (TDL), 48 (ETW), 55 (PHD), 69 (CNB), 72 (ON), NaN (AMS), 82 (LJN)`.
  - `seq` is `0` on all `1,253` `NDLS` origin rows. Earlier timetables also shifted station sequence numbers (`ALJN` was `25` or `26`, `TDL` `37` or `38`, `ETW` `47` or `48`).
  - `7` journeys in the full dataset (`2` in winter) show non-monotonic `seq` solely because exact duplicate copies of the full journey were concatenated (`2024-01-01..03`, `2025-01-01..02`, `2026-01-01..02`).
- **Assumptions / Interpretations:**
  - The large integer gaps (`0 → 8 → 26 → ... → 82`) reflect the full railway route's intermediate pass-through stations that the Shatabdi does not stop at, rather than missing data.
  - Because `seq=0` is the valid origin (`NDLS`), filtering `seq > 0` (as done in some downstream audits) drops all origin departures. Ordering stops requires combining `seq` with `sch_arrival_dt` (or timetable order) to place missing-`seq` rows like `AMS`.

### 4.2 Midnight and Date Transitions
- **Observations:**
  - Train `12004` is a daytime service (`06:10` to `13:00` IST). Every row (`12,529 / 12,529`) has `sch_arrival_date == date` and `sch_departure_date == date` (day offset `0`). Zero scheduled or actual stop-level dwells cross midnight (`sch_dep_date > sch_arr_date` = `0`; `act_dep_date > act_arr_date` = `0`).
  - In the full dataset, `11` rows across `5` dates (`2022-10-02`, `2022-12-23`, `2023-01-13`, `2023-01-21`, `2023-05-09`) have `act_arrival_date == date + 1 day`, producing `calc_delay_arr_min` between `+1,435` and `+1,466` minutes (~24 hours). On each of those 5 dates, all preceding halts (`NDLS` through `CNB`) are blank/unreported, and only a single pass-through station (`AJ`, `JJK`, `PNKD`, `JTU`, `CNJO`) is reported ~24 hours after scheduled time (`12:02`, `10:54`, `11:38`, `12:23`, `11:13` the next day).
  - In the winter subset (`2025-12-01` to `2026-01-31`), **zero** rows cross midnight (`act_arr_day_offset = 0` for all `617` rows with actual arrival; max delay is `522` min, arriving around `20:24`–`21:18` IST).
  - `501` rows in the full dataset (`56` in winter) have `act_departure < act_arrival`. **100% of these 501 rows have `reported=0`** (mostly `AMS`: 431, `POF`: 30, `CNJ`: 27, `CPB`: 8), caused by an interpolated/delayed `act_arrival` paired with an unshifted `sch_departure` copied into `act_departure`.
- **Assumptions / Interpretations:**
  - The 5 ~24-hour (`+1,435` to `+1,466` min) next-day rows in 2022–2023 strongly resemble a **1-day date-attribution artifact** in the upstream live-status scraper (attributing the next day's on-time run to the prior day's journey) rather than true 24-hour Shatabdi delays, though independent verification against official NTES logs would be required to confirm.

### 4.3 Negative and Zero Delays
- **Observations:**
  - **Source `delay_arrival_min`:** Out of `7,300` non-null values, `30` are **negative** (`-12.0` to `-1.0` min, all at `LJN` with `reported=0` between `2020-03-20` and `2023-03-11`), `1,478` are `0.0`, and `5,792` are positive. This directly contradicts the dataset card statement *"Delays are never negative."*
  - **Independently calculated `calc_delay_arr_min`:** Out of `12,101` computable rows, `3,045` (`25.16%`) are negative (`-30.0` to `-1.0` min), `2,230` (`18.43%`) are `0.0`, and `6,826` (`56.41%`) are positive. On reported halts (`9,035` rows), delays range from `-19.0` to `+595.0` min (median `+4.0` min); in winter reported halts (`490` raw / `474` deduplicated), delays range from `-15.0` to `+522.0` min (median `+22.5` raw / `+23.5` dedup).
  - **Crucial suppression rule on reported rows:** Across all `9,215` reported rows (`reported=1`), **every single row with `calc_delay_arr_min <= 1.0` minute (`3,529 / 3,529`, including `2,297` negative, `718` zero, and `514` at `+1.0` min) has `delay_arrival_min = NaN`** (`0` exceptions). Only `19` reported rows with `calc_delay_arr_min >= 2.0` min lack `delay_arrival_min`. In winter, `80 / 80` reported rows with missing `delay_arrival_min` have `calc_delay_arr_min <= 1.0`.
- **Assumptions / Interpretations:**
  - Dropping rows where `delay_arrival_min` is null — or imputing null `delay_arrival_min` with `0` — introduces severe bias: dropping removes **100% of on-time, early, and 1-minute-late reported arrivals**, inflating mean/median delay (`source_quantiles` median `6.0` vs. `calc_quantiles` median `2.0` overall, and `25.5` vs. `22.5` in winter), while zero-imputation erases early arrivals (`-15` to `-1` min). Always compute signed delay directly from `act_arrival_dt - sch_arrival_dt`.

### 4.4 Disagreement Between Calculated and Supplied Delays
- **Observations:**
  - **Arrival delay:** Where both `delay_arrival_min` and `calc_delay_arr_min` are present (`7,300` rows full; `474` rows winter), there are **`0` disagreements** (`max |diff| = 0.0`). The divergence between supplied and calculated arrival delay is purely **coverage/censoring**: `4,801` rows (`143` in winter) have a computable `calc_delay_arr_min` while `delay_arrival_min` is missing (primarily the `<= 1` min suppression on reported rows and the `1,122` unreported `AMS` rows).
  - **Departure delay:** Where both `delay_departure_min` and `calc_delay_dep_min` are present (`10,148` rows full; `543` rows winter), there are **`838` disagreements** in the full dataset (`0` in winter):
    - `396` rows are early departures (`calc_delay_dep_min < 0`) clamped to `0.0` in `delay_departure_min` (at `LJN`, `BKHA`, `MKG`).
    - `442` rows are non-clamping disagreements, **100% at terminus `LJN`** (both `reported=0` and `reported=1`), where `act_departure` is late (`+2` to `+500+` min) yet `delay_departure_min` is hard-coded to `0.0`.
- **Assumptions / Interpretations:**
  - At terminus `LJN`, departure is not a real operational event, so upstream appears to force `delay_departure_min = 0.0` regardless of `act_departure - sch_departure`. Neither `delay_arrival_min` nor `delay_departure_min` should be trusted over timestamp-derived signed delays.

### 4.5 Reports Occurring Before Actual Arrival & Reporting Latency
- **Observations:**
  - After fixing timestamp parsing with `format="ISO8601"` (4 `LJN` rows omit fractional seconds, e.g., `2023-10-28T12:58:55+05:30`), all `9,215 / 9,215` reported rows have valid `reported_at` and `act_arrival` timestamps.
  - **Reports before actual arrival (`reported_at < act_arrival`):** **`0` rows** in both the full dataset (`0 / 9,215`) and winter subset (`0 / 490`). Every reported arrival has `reported_at > act_arrival` (note that `act_arrival` is truncated to minute resolution `HH:MM`, while `reported_at` has second/microsecond precision).
  - **Reporting latency (`reported_at - act_arrival`, minutes):**
    - Full dataset (`n = 9,215`): min `0.002`, p25 `0.634`, **median `1.416`**, mean `3.031`, p75 `4.208`, p90 `7.497`, p95 `10.688`, p99 `17.761`, max `102.577` min.
    - Winter subset (`n = 490`): min `0.033`, p25 `0.839`, **median `2.320`**, mean `4.115`, p75 `5.406`, p90 `8.986`, p95 `12.134`, p99 `22.771`, max `102.577` min.
  - **Delayed retrospective reporting across consecutive stops:** On deduplicated runs, `4` stop pairs across the full dataset (`3` in winter: `2025-12-03 NDLS→GZB` by `+0.2` min, `2025-12-28 NDLS→GZB` by `+1.1` min, and `2026-01-18 CNB→ON` by `+31.03` min) have `reported_at(stop_i) > act_arrival(stop_{i+1})`.
- **Assumptions / Interpretations:**
  - Latency of 0.6–5.4 min (IQR) is broadly consistent with crowdsourced/GPS live-status updates, while the long right tail (up to `102.6` min) means an arrival event can be published *after* the train has already reached the next station. Any prediction triggered at `reported_at(stop_i)` must reject targets where `act_arrival(target) <= reported_at(stop_i)` (already-arrived outcomes).
  - Because `act_arrival` has 1-minute precision (`:00` seconds assumed) whereas `reported_at` has microsecond precision, small latencies under 1 minute (`0.002`–`0.999` min) may partly reflect minute-level rounding of `act_arrival`.

### 4.6 Unreported Rows Containing Apparent Actual Times
- **Observations:**
  - Of `3,314` unreported rows (`reported=0`) in the full dataset, **`2,886` (`87.09%`) contain non-null `act_arrival` and `act_departure`**, `1,633` contain `delay_arrival_min`, and `2,886` contain `delay_departure_min` (with `0` having `reported_at`, and `1` row — `2025-09-14 GZB` — having `departed=1`).
  - In winter, **`127 / 140` (`90.71%`)** unreported rows contain apparent actual times (`64` equal to `sch_arrival`, `63` differing from `sch_arrival`).
  - Three distinct mechanisms explain these `2,886` rows:
    1. **Schedule-echo placeholders (`1,512` rows where `act_arrival == sch_arrival`):** Dominated by `LJN` (`1,273` rows, `13:00` / `0.0` delay — including `63` winter rows where the train was actually hours late), plus `ON` (`39`), `AMS` (`33`), `CNB` (`31`), and `27–28` each at `GZB/ALJN/TDL/ETW/PHD` (likely cancelled/untracked runs filled with timetable values).
    2. **Unreported `AMS`/`POF`/`CNJ`/`CPB` rows with non-scheduled `act_arrival` (`1,220` rows):** `AMS` (`1,089` rows), `POF` (`89`), `CNJ` (`27`), `CPB` (`8`), etc. have `act_arrival != sch_arrival` (tracking the upstream delay closely, e.g., `2025-12-30 AMS` `act_arrival=21:18`, `+511` min vs `ON` `+510` min), while `act_departure` remains frozen at `sch_departure` (`12:47`), creating `act_departure < act_arrival` whenever the train is late.
    3. **Pre-Sep-2023 `LJN` operational rows (`154` rows):** Between `2020-01-12` and `2023-03-23`, the first `LJN` row (`12:45`/`12:50`) had `reported=0` with non-zero actual arrival delays (including all `30` negative source delays).
  - The remaining `428` unreported rows (`13` in winter: `12` at `NDLS`, `1` at `ETW` on `2026-01-18`) have blank `act_arrival` and `act_departure`.
- **Assumptions / Interpretations:**
  - Unreported rows with apparent `act_arrival` are **not verified observations**: `LJN` (`13:00`, `0.0` delay) is demonstrably wrong on delayed runs, and `AMS` appears to be an upstream-interpolated ETA (missing `seq`, `lat`, `lng`, `distance_km`, `platform`, and `reported_at`). Treating unreported rows as either features or ground-truth targets will corrupt training and evaluation (especially giving `LJN` a bogus `0.0`-minute target delay on every winter run).

### 4.7 Could Actual Departure Be Available at `reported_at`? & Data Leakage Analysis
- **Observations:**
  - Among `8,286` reported rows with both `reported_at` and `act_departure` in the full dataset, **`6,125` (`73.92%`) have `reported_at < act_departure`** (`5,961 / 8,106` = `73.54%` on reported halts).
  - In the winter subset, **`330 / 435` (`75.86%`)** reported rows with `act_departure` have `reported_at < act_departure` (median `reported_at - act_departure = -3.13` min; up to `-44.05` min in winter and `-169.11` min overall).
  - Moreover, on `6,049` of those `6,125` rows (`330 / 330` in winter), **`departed == 1` even though `reported_at < act_departure`**!
  - On `NDLS` (origin), `821 / 904` reported rows have `act_departure = NaN` and `departed = 0`, storing the departure timestamp in `act_arrival`.
  - `distance_km` varies slightly across runs for the same station (e.g., `GZB`: `24.300` to `28.276` km, `467` unique values; `ALJN`: `130.301` to `135.767` km, `438` unique values), while unreported stops (`AMS`) have blank `distance_km`, `lat`, `lng`.
- **Assumptions / Interpretations (Critical Leakage Findings):**
  1. **Direct Future-Departure Leakage (`act_departure`, `delay_departure_min`, `departed`):** Because the upstream dataset is harvested from a retrospective/final `live_status` snapshot per journey, `reported_at` records the **arrival** report timestamp, whereas `act_departure`, `delay_departure_min`, and `departed=1` were filled in **after the train later departed** (3–44 minutes in the future in 75.9% of winter rows). Using `act_departure`, `delay_departure_min`, dwell duration (`act_departure - act_arrival`), or `departed` as predictors at arrival time `reported_at` is **certain data leakage**.
  2. **Retrospective `reported_at` vs. Downstream Arrival Leakage:** In `3` winter stop pairs (`2025-12-03 NDLS→GZB`, `2025-12-28 NDLS→GZB`, `2026-01-18 CNB→ON`), `reported_at` at stop `i` is already later than `act_arrival` at stop `i+1`. Features or weather lookups anchored to `reported_at` without filtering `act_arrival(target) > decision_time` would predict an event that has already occurred.
  3. **Duplicate-Journey Split / Metric Leakage:** Exact duplicates of `2026-01-01` and `2026-01-02` (both in the winter window, right on the Dec 31 / Jan 1 boundary!) would double-count those runs in validation/metrics if not deduplicated first.
  4. **Target-Selection Leakage (Skipping Missing Stops):** As seen on `2026-01-18` (missing `ETW`) and on every winter run (unreported `AMS` and `LJN`), selecting the "next reported stop" rather than the "next scheduled halt" leaks whether downstream stops will report.
  5. **GPS-Derived `distance_km` / `lat` / `lng` Leakage:** Per-run fluctuations in `distance_km` (and `lat`/`lng` only existing when `reported=1`) reflect the live GPS fix where the report fired, not a static timetable constant. Station coordinates and inter-station distances must be frozen from training-period medians or static route metadata, not taken raw from test-row GPS fixes.

---

## 5. Winter Subset Statistics (`2025-12-01` to `2026-01-31` Inclusive)

No Northern Railway station filter was applied; all stops on the `NDLS → LJN` route are included.

### 5.1 Structural Summary

| Metric | Raw Winter Subset | After Exact Deduplication |
|---|---:|---:|
| Total Rows × Columns | `630` × `24` | `610` × `24` |
| Date Range | `2025-12-01` .. `2026-01-31` | `2025-12-01` .. `2026-01-31` |
| Unique Journey Dates | `61` of `62` calendar days (`2025-12-31` missing) | `61` of `62` calendar days |
| Unique Station Codes (`11`) | `ALJN, AMS, CNB, CPB, ETW, GZB, LJN, NDLS, ON, PHD, TDL` | Same `11` (`CPB` replaces `AMS` on `2025-12-03` only) |
| Exact Duplicate Rows (extra / involved) | `20` / `40` (`2026-01-01`, `2026-01-02`) | `0` / `0` |
| Duplicate `(train_no, date, station_code, seq)` (extra / involved) | `20` / `40` | `0` / `0` |
| Reported / Unreported Rows | `490` (`77.78%`) / `140` (`22.22%`) | `474` (`77.70%`) / `136` (`22.30%`) |
| Scheduled Halts / Pass-Through | `630` (`100.0%`) / `0` (`0.0%`) | `610` (`100.0%`) / `0` (`0.0%`) |

*(Note: Train 12004 runs daily, so `2025-12-31` is a missing journey date in the archive — either not harvested or cancelled; this cannot be distinguished from the CSV alone.)*

### 5.2 Winter Missing Values Per Column (Raw `n = 630`)

| Column | Dtype | Total Missing (All Empty Strings) | Missing % |
|---|---|---:|---:|
| `date`, `train_no`, `train_name`, `train_type`, `station_code`, `halts_here`, `sch_*`, `departed`, `reported` | various | 0 | 0.00% |
| `seq` | `float64` | 63 | 10.00% |
| `platform` | `str` | 63 | 10.00% |
| `act_arrival` / `act_arrival_date` | `str` | 13 | 2.06% |
| `act_departure` / `act_departure_date` | `str` | 68 | 10.79% |
| `distance_km` | `float64` | 76 | 12.06% |
| `delay_departure_min` | `float64` | 87 | 13.81% |
| `lat` / `lng` / `reported_at` | `float64`/`str` | 140 | 22.22% |
| `delay_arrival_min` | `float64` | 156 | 24.76% |

### 5.3 Winter Delay & Timing Profile

- **Unreported breakdown (raw `140` rows):** `63` `LJN` (`13:00`, `0.0` placeholder), `62` `AMS` (interpolated arrival, unshifted departure), `12` `NDLS` (blank actuals), `1` `ETW` (`2026-01-18`, blank actuals), `1` `CPB` (`2025-12-03`, no `seq`), `1` `ON` (`2025-12-03`, `0.0` schedule-echo).
- **Reported halts arrival delay (`calc_delay_arr_min`):**
  - Raw (`n = 490`): min `-15.0`, p25 `+4.0`, **median `+22.5`**, mean `+71.56`, p75 `+98.75`, p90 `+185.1`, p95 `+345.3`, max `+522.0` min.
  - Deduplicated (`n = 474`): min `-15.0`, **median `+23.5`**, mean `+73.14`, p90 `+195.7`, p95 `+348.7`, max `+522.0` min; `179` stops (`37.8%`) ≥ 60 min, `51` (`10.8%`) ≥ 180 min, `18` (`3.8%`) ≥ 360 min.
  - Winter delays are dramatically heavier than the all-year baseline (`median +22.5` vs. `+4.0` min; `mean +71.56` vs. `+15.30` min), consistent with severe North Indian winter fog season effects (top severe winter runs: `2025-12-30` `+522` min, `2025-12-28` `+459` min, `2025-12-04` `+390` min, `2025-12-27` `+352` min, `2025-12-29` `+350` min).
- **Winter arrival/departure delay disagreements:** `0` where both source and calculated values exist (`474` arrival pairs, `543` departure pairs), because the legacy `LJN` reported row disappeared after `2025-07-20`; however, `80` reported rows (`75` deduplicated) still have blank `delay_arrival_min` whenever `calc_delay_arr_min <= 1.0`.
- **Winter reporting latency (`reported_at - act_arrival`, `n = 490`):** min `0.033`, median `2.320`, mean `4.115`, p90 `8.986`, p95 `12.134`, max `102.577` min (`0` before arrival).
- **Winter future-departure leakage:** `330 / 435` (`75.86%`) reported rows with `act_departure` have `reported_at < act_departure` (all `330` also marked `departed=1`).

---

## 6. Recommendations for Subsequent Preprocessing

1. **Enforce strict string types & ISO-8601 parsing at load time:**
   - Read `train_no`, `station_code`, `platform`, and all date/time columns as strings.
   - Parse `reported_at` with `format="ISO8601"` and `utc=True` → `Asia/Kolkata` so rows without fractional seconds do not coerce to `NaT`.
2. **Deduplicate before any grouping, splitting, or ordering:**
   - First drop exact duplicate rows (resolves the Jan 1–3 out-of-order duplicate blocks, including `2026-01-01` and `2026-01-02`).
   - Next check `(train_no, date, station_code, seq)` conflicts: if analyzing historical pre-July-2025 data, resolve the `LJN` double-row pattern by discarding the unreported `13:00` schedule-echo row rather than blind `drop_duplicates(keep="first")`.
3. **Require `reported == 1` for both observed features and ground-truth labels:**
   - Never treat `reported == 0` rows as real observations or targets, even when `act_arrival` or `delay_arrival_min == 0.0` is populated (`LJN` `13:00` and `AMS` interpolated times are unverified/erroneous).
   - Note that for train `12004` in winter 2025–2026, **`LJN` has `0` reported arrivals**, so the last usable reported stop in winter is `ON` (Unnao Jn, `seq=72`).
4. **Always compute signed arrival delay from timestamps:**
   - Compute `signed_arrival_delay_min = (act_arrival_dt - sch_arrival_dt) / 60s`.
   - Do **not** filter on `delay_arrival_min.notna()` (drops 100% of `<= 1` min arrivals) and do **not** impute blank `delay_arrival_min` with `0` (destroys early arrivals).
5. **Eliminate future-departure and retrospective-timing leakage:**
   - **Exclude** `act_departure`, `act_departure_date`, `delay_departure_min`, `departed`, and observed dwell time from arrival-time predictors (in 75.9% of winter rows, departure happened *after* `reported_at`).
   - Anchor the prediction decision time to `reported_at` (not `act_arrival`), and drop any `(origin_stop, target_stop)` example where `act_arrival(target) <= reported_at(origin_stop)` (3 winter pairs on train 12004).
   - Define the next-stop target from the **next scheduled halt** (not the next reported stop) and mark missing target outcomes (`ETW` on `2026-01-18`, `LJN` throughout winter) as unavailable rather than skipping over them.
6. **Handle origin rows, `seq` gaps, static geometry, and outlier guards explicitly:**
   - Decide explicitly whether origin `NDLS` (`seq=0`, `act_arrival` = actual departure, `act_departure = NaN`) is included as a departure trigger or excluded (if using `seq > 0`, document that origins are excluded).
   - Order stops by `(sch_arrival_dt, seq)` rather than assuming contiguous `seq`.
   - Freeze static station coordinates and inter-station distances from training-split medians rather than using per-run GPS `distance_km`/`lat`/`lng`.
   - Flag extreme >12-hour (`>720` min) delays on sparse historical runs (like the 5 `~1,440` min next-day rows in 2022–2023) for date-attribution review before training on multi-year history.
   - Split chronologically by whole `(train_no, date)` journeys so stops from the same run never span train/validation/test sets.
