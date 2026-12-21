# Stage 3A — Deterministic Persistence Baseline Evaluation Report

> **Archive note.** This historical Stage 3A report records the `M0` persistence baseline (`V2.2/Release`). Its Stage 3B future-work proposal was subsequently implemented in [models/historical/README.md](../historical/README.md). The large `results/station_pair_metrics.csv` breakdown is archived outside public Git; see the [data guide](../../docs/data.md) and [research history](../../docs/research-history.md).

**Dataset:** Fog Mode V2.2 (`V2.2/Release`, read-only)  
**Splits evaluated:** `train` (`2025-12-01` – `2025-12-31` IST) and `validation` (`2026-01-01` – `2026-01-15` IST)  
**Excluded splits:** `test` (`1,679,399` samples, `17,020` journeys — reserved for final scoring) and `boundary_quarantine` (`79,978` samples, `419` journeys — excluded from training and evaluation)  
**Runtime environment:** Python `3.14.6`, pandas `3.1.1`, NumPy `2.5.4`, PyArrow `26.0.1` (cross-version timestamp compatibility verified for pandas `2.2.3` / `3.x`)  
**Scripts:** `models/baseline/baseline.py`, `models/baseline/evaluate.py`
**Tests:** `models/baseline/tests/test_baseline.py` (`27/27` passed both normally and under `py -O`)

### Reproduction Commands

```powershell
py -m unittest discover -s models/baseline/tests -v
py -O -m unittest discover -s models/baseline/tests -v
py models/baseline/evaluate.py
```

---

## 1. Mathematical Formulation, Input Isolation & Model Specification

Let:
- $S_i$: Scheduled arrival at current station (`current_scheduled_arrival_ist`)
- $A_i$: Actual arrival at current station (`current_actual_arrival_ist`)
- $S_j$: Scheduled arrival at destination (`destination_scheduled_arrival_ist`)
- $A_j$: Actual arrival at destination (`destination_actual_arrival_ist`)

Then:
- **Current delay:** $D_i = A_i - S_i$ (`current_delay_min`)
- **Predicted destination delay:** $\hat{D}_j = D_i$ (identity function $f(x) = x$, predicting zero delay change)
- **Predicted destination arrival:** $\hat{A}_j = S_j + D_i$
- **Signed prediction error:** $e_j = D_j - \hat{D}_j = D_j - D_i = \text{target\_delay\_change\_min}$ (positive error means the train arrived later than predicted)

**Prediction Input Isolation:** In `evaluate.py::evaluate_split()`, predictions are computed strictly from the context-only single-column DataFrame `X_pred = ctx_df[["current_delay_min"]].copy()` **before** attaching target columns. `PersistenceBaselineModel.predict()` never receives `target_arrival_delay_min`, `target_delay_change_min`, destination actual arrivals, future reports, or any future-derived feature. This isolation is enforced and verified by unit test `test_predict_receives_only_current_delay_min_and_is_target_invariant`.

### Inverse Journey-Size Weighted MAE (`journey_equal_mae_min`)

To complement ordinary sample-level MAE without modifying predictions or introducing resampling/weighted training, Stage 3A reports `journey_equal_mae_min` independently for `train` and `validation`. For each journey $j$ with $N_j$ eligible prediction samples in the evaluated split, each sample $i \in j$ receives weight $w_i = 1 / N_j$:

$$
\text{journey\_equal\_mae} = \frac{\sum_{i=1}^{N} w_i \, |e_i|}{\sum_{i=1}^{N} w_i} = \frac{1}{|\mathcal{J}|} \sum_{j \in \mathcal{J}} \left( \frac{1}{N_j} \sum_{i \in j} |e_i| \right)
$$

- **Evaluation-only scope:** Weighting affects evaluation reporting only (`journey_equal_mae_min` in `overall_metrics.csv`). Ordinary sample-level MAE remains the primary metric; no sample is removed, resampled, or re-predicted, and no weighted training is performed.
- **Global aggregation:** Per-journey absolute error sums and counts are accumulated in `float64` globally across all shards before dividing, ensuring journeys spanning multiple shards are aggregated exactly and signed errors never cancel. Both algebraic formulations were independently verified with DuckDB (`max diff = 3.55e-15`, $\sum w_i = |\mathcal{J}|$).

| Component | Stage 3A Specification |
| --- | --- |
| Model type | Deterministic baseline |
| Input feature | `current_delay_min` (strictly isolated context-only input) |
| Prediction target | `target_arrival_delay_min` |
| Prediction function | Identity function, $f(x) = x$ |
| Predicted delay change | Always `0.0` |
| Trainable parameters | `0` |
| Hyperparameters | None |
| Training procedure | None (`fit()` is an explicit no-op) |
| Loss function for optimisation | None |
| Primary evaluation metric | Sample-weighted MAE (`mae_min`); companion metric `journey_equal_mae_min` |
| Optimiser / LR / Epochs | None / None / None |
| Feature scaling / Regularisation | None / None |
| Batch processing | File-wise sequential over matched Parquet shards |
| Computational complexity | $O(N)$ |

---

## 2. Timestamp Conversion, Upstream Authority & Global Integrity Verification

### 2.1 Cross-Version Timestamp Conversion (`evaluate.py::_timestamps_to_utc_ns`)

In `_materialize_shard_from_stage2()`, timezone-aware `Asia/Kolkata` pandas Series (`sch_arrival_ist`, `reliable_act_arrival_ist`, `reported_at_ist`) are converted explicitly to UTC-instant NumPy `datetime64[ns]` arrays via `.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy(dtype="datetime64[ns]")` before indexing and timedelta arithmetic (`(a - b) / np.timedelta64(1, "m")`). This avoids pandas 2.2.3 object-array failures while preserving exact absolute instants, sub-minute precision, midnight crossings, negative delays, explicit `NaT` rejection, and the strict chronology invariant `now <= t < da <= dt`.

### 2.2 Authoritative Upstream Split Structure (`V2.2/Release`)

Inspection of `V2.2/Release` established the exact upstream authority (no separate sample-level manifest exists in `stage2c`):
- **`stage2c/journeys.parquet`** (`65,174` unique `journey_key` / `journey_id` rows): authoritative whole-journey split assignment (`split`, `samples`, `triggers`, `outcomes`).
- **`stage2b/*.parquet`** (`40` shards, `6,386,530` unique `int64` `sample_id` rows): authoritative pair index (`sample_id`, `trigger_key`, `destination_key`, `journey_key`, `split`), verified with `0` mismatches against `stage2c/journeys.parquet`.
- **`stage2a/*.parquet`** (`40` shards, `1,787,116` observations, `1,708,754` unique non-null `event_key` values): authoritative observation directory mapping `event_key` $\leftrightarrow$ globally unique `observation_id` and `journey_id`.

Note on storage reads and excluded splits: Because `V2.2/Release` in this worktree stores observations in shared per-shard `stage2a/*.parquet` and `stage2b/*.parquet` files (with `context/` and `targets/` gitignored), `load_upstream_authority()` reads ID/split metadata from `stage2b` and `stage2c` (verifying excluded metadata counts: `test = 1,679,399` samples / `17,020` journeys; `boundary_quarantine = 79,978` samples / `419` journeys), and `_materialize_shard_from_stage2()` filters `stage2a` rows strictly to `needed_keys` for `train` or `validation` before computing any timestamp differences or targets. No `test` or `boundary_quarantine` targets are materialised or scored.

### 2.3 Global Integrity & Membership Fingerprint Verification

All production integrity checks raise explicit `IntegrityError` exceptions (never Python `assert`), so `py -O` cannot disable them.

| Check | Expected | Observed | Status |
| --- | --- | --- | --- |
| Stage 2B vs Stage 2C split/count mismatches | `0` | `0` | PASS |
| Global duplicate `sample_id` (`train` / `validation`) | `0` / `0` | `0` / `0` | PASS |
| Missing `sample_id` vs authority (`train` / `validation`) | `0` / `0` | `0` / `0` | PASS |
| Unexpected `sample_id` vs authority (`train` / `validation`) | `0` / `0` | `0` / `0` | PASS |
| Key mapping mismatches (`destination_event_id`, `trigger_id`, `journey_id`) | `0` | `0` | PASS |
| Cross-split `sample_id` overlap (all 4 splits & evaluated splits) | `0` | `0` | PASS |
| Cross-split `journey_id` / `journey_key` overlap (all 4 splits & evaluated splits) | `0` | `0` | PASS |
| Cross-split observation (`event_key` / `observation_id`) overlap | `0` | `0` | PASS |
| `train` sample / journey count | `3,108,366` / `32,033` | `3,108,366` / `32,033` | PASS |
| `validation` sample / journey count | `1,518,787` / `15,702` | `1,518,787` / `15,702` | PASS |
| Excluded `test` / `boundary_quarantine` metadata counts (unscored) | `1,679,399` / `79,978` | `1,679,399` / `79,978` | PASS |
| Identity check $\max \lvert e_j - \text{target\_delay\_change\_min}\rvert$ | `0.0` ($\le 10^{-6}$) | `0.0` (`train`), `0.0` (`validation`) | PASS |

### 2.4 Canonical Sample Membership SHA-256 Fingerprints

Canonical representation for `int64` `sample_id`: sorted numerically ascending, each encoded as decimal UTF-8 followed by one `\n` byte (`0x0a`), fed sequentially to SHA-256. Stage 3B+ models must match these exact fingerprints to guarantee identical evaluation sets:

| Split | Samples ($N$) | Evaluated SHA-256 | Authoritative Upstream SHA-256 | Match |
| --- | ---: | --- | --- | --- |
| `train` | 3,108,366 | `dbd562581c01f7cc31867b90337513d6393db0bd364756c2e3ad98e9687e3c52` | `dbd562581c01f7cc31867b90337513d6393db0bd364756c2e3ad98e9687e3c52` | Exact (`True`) |
| `validation` | 1,518,787 | `15f45f38231f51113dd01343d0f1a944a31bd2019fdde22a69af39f2a7f976bd` | `15f45f38231f51113dd01343d0f1a944a31bd2019fdde22a69af39f2a7f976bd` | Exact (`True`) |

### 2.5 Limitations of Independent Data Verification

1. **No byte-level SHA-256 manifest exists for `V2.2/Release` Parquets:** `Fog_Mode_Expanded/Expanded/SHA256SUMS` covers raw inputs, not `V2.2/Release/stage2a|2b|2c/*.parquet`; upstream file integrity is audited via internal cross-table consistency (`stage2c` vs `stage2b` vs `stage2a` and `V2.2/Release/review/validation.log`), not an external Parquet byte manifest.
2. **Stage 2A/2B fallback self-consistency scope:** When `context/` and `targets/` directories are absent in this worktree, `evaluate.py` materialises evaluation rows directly from `stage2a`/`stage2b`, so membership comparison against `stage2b`+`stage2c` verifies cross-stage consistency (`stage2c/journeys.parquet` vs `stage2b/*.parquet` vs `stage2a/*.parquet`) and evaluator faithfulness rather than an external third store. Independent verification was additionally confirmed via DuckDB SQL directly over `stage2a`/`stage2b`. When pre-materialised `context/` and `targets/` Parquets are present, `evaluate.py` independently validates them against `stage2a`/`stage2b`/`stage2c`.

---

## 3. Overall Evaluation Results

*Primary metric: sample-weighted MAE (`mae_min`). Companion metric: inverse journey-size weighted MAE (`journey_equal_mae_min`). Bias is Mean Signed Error $\frac{1}{N}\sum_{i=1}^{N}(y_i - \hat{y}_i)$, where positive values mean actual destination delay exceeds the carried-forward current delay.*

| Metric | `train` | `validation` |
| --- | ---: | ---: |
| Shards processed | 40 | 39 |
| Journeys | 32,033 | 15,702 |
| Samples ($N$) | 3,108,366 | 1,518,787 |
| **Ordinary MAE (`mae_min`, min)** | **29.671914** | **28.253510** |
| **Journey-equal MAE (`journey_equal_mae_min`, min)** | **22.955681** | **21.367252** |
| RMSE (min) | 52.488178 | 48.125961 |
| Median AE / P50 (min) | 15.00 | 15.00 |
| Mean Signed Error / Bias (min) | +20.859176 | +19.617079 |
| P75 Absolute Error (min) | 36.00 | 35.00 |
| P90 Absolute Error (min) | 72.00 | 69.00 |
| P95 Absolute Error (min) | 107.00 | 102.00 |
| Accuracy within $\pm 5$ min | 25.85% | 26.04% |
| Accuracy within $\pm 10$ min | 40.30% | 40.60% |
| Accuracy within $\pm 15$ min | 50.75% | 51.13% |
| Accuracy within $\pm 30$ min | 70.35% | 70.94% |
| Accuracy within $\pm 60$ min | 86.98% | 87.68% |
| Max identity discrepancy (min) | 0.0 | 0.0 |

### Key Overall Findings
1. **Strong positive drift (downstream delay accumulation):** Mean signed bias is `+20.86` min (`train`) and `+19.62` min (`validation`), with `69.86%` (`train`) and `70.67%` (`validation`) of samples having $e_j > 0$ (actual delay grew further downstream), versus `27.26%` / `26.39%` recovering ($e_j < 0$) and `2.88%` / `2.94%` exact ($e_j = 0$).
2. **Sample-level vs. journey-equal MAE gap:** `journey_equal_mae_min` (`22.96` min train, `21.37` min validation) is ~`6.7–6.9` min lower than ordinary sample-level MAE (`29.67` / `28.25` min), confirming that unweighted per-sample averages place substantially more weight on long, multi-stop journeys (which generate $O(K^2)$ pairs and include longer prediction horizons).
3. **Heavy right tail:** RMSE (`48.13` min on validation) is `1.70×` MAE (`28.25` min), and P95 absolute error reaches `102.0` min (`validation`) and `107.0` min (`train`). Possible contributing explanations (hypotheses requiring Stage 3B+ / weather-joined investigation rather than causal conclusions from persistence errors alone) include winter fog slowdowns, corridor congestion, and multi-hour knock-on delays.
4. **Passenger-relevant accuracy:** Barely half of predictions fall within $\pm 15$ min (`51.13%` validation) and ~`71%` within $\pm 30$ min; over `12.3%` of validation predictions are off by more than one hour.
5. **Split stability:** Validation errors are slightly lower than training errors (`28.25` vs `29.67` min MAE; `21.37` vs `22.96` min journey-equal MAE) with very close percentiles and accuracy thresholds.

---

## 4. Subgroup Analysis

### 4.1 By Current Delay Bucket (`results/delay_buckets.csv`)

Validation breakdown (`N = 1,518,787`):

| Delay Bucket (`current_delay_min`) | Share | Samples | MAE (min) | RMSE (min) | Median AE | Bias (min) | P90 AE | $\pm 15$ min | $\pm 30$ min |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `early_lt_-30` ($<-30$) | 0.14% | 2,097 | 79.95 | 97.83 | 62.0 | +79.79 | 155.0 | 1.48% | 8.73% |
| `early_-30_to_0` ($[-30, 0)$) | 5.96% | 90,483 | 36.80 | 57.36 | 22.0 | +35.33 | 88.0 | 38.19% | 60.64% |
| `on_time_0` ($= 0$) | 1.30% | 19,773 | 26.87 | 47.12 | 13.0 | +24.95 | 66.8 | 53.90% | 72.16% |
| `minor_0_to_15` ($(0, 15]$) | 29.26% | 444,322 | 24.42 | 43.69 | 11.0 | +20.97 | 61.0 | 58.20% | 75.75% |
| `moderate_15_to_30` ($(15, 30]$) | 18.83% | 286,044 | 24.45 | 42.31 | 13.0 | +17.81 | 59.0 | 55.27% | 76.33% |
| `delay_30_to_60` ($(30, 60]$) | 20.33% | 308,731 | 26.61 | 44.55 | 15.0 | +15.68 | 61.0 | 50.23% | 71.68% |
| `heavy_60_to_120` ($(60, 120]$) | 15.37% | 233,465 | 30.15 | 48.63 | 17.0 | +15.15 | 72.0 | 46.97% | 67.26% |
| `severe_120_to_240` ($(120, 240]$) | 6.70% | 101,794 | 40.65 | 63.88 | 24.0 | +20.96 | 99.0 | 38.24% | 57.13% |
| `extreme_gt_240` ($>240$) | 2.11% | 32,078 | 51.34 | 81.91 | 28.0 | +31.56 | 127.0 | 34.49% | 52.27% |

**Interpretation:**
- **Early arrivals regress sharply toward schedule:** Carrying forward a negative delay (especially `<-30` min, where trains generally hold until scheduled departure and where `suspicious_arrival` data artifacts are known to occur) produces a large positive bias (`+79.79` min, validation MAE `79.95` min).
- **U-shaped error profile:** Persistence is most accurate for minor-to-moderate current delays (`0–30` min, MAE `~24.4` min) and degrades for both early reports and severe/extreme delays (`>120` min, MAE `40.65–51.34` min). Possible explanations for the right-hand degradation include compounding corridor congestion, priority-dispatching losses, or adverse winter weather (hypotheses to test in later stages rather than proven causes).

### 4.2 By Scheduled Segment Duration Bucket (`results/duration_buckets.csv`)

Validation breakdown (`N = 1,518,787`):

| Duration Bucket (`scheduled_segment_duration_min`) | Share | Samples | MAE (min) | RMSE (min) | Median AE | Bias (min) | P90 AE | $\pm 15$ min | $\pm 30$ min |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0_to_30` ($(0, 30]$) | 16.95% | 257,369 | 6.69 | 11.56 | 4.0 | +5.17 | 16.0 | 89.34% | 96.99% |
| `30_to_60` ($(30, 60]$) | 15.85% | 240,727 | 13.75 | 20.24 | 9.0 | +9.91 | 31.0 | 69.39% | 89.61% |
| `60_to_120` ($(60, 120]$) | 20.81% | 316,093 | 21.36 | 30.07 | 15.0 | +14.43 | 48.0 | 50.75% | 76.43% |
| `120_to_240` ($(120, 240]$) | 19.70% | 299,162 | 30.51 | 42.51 | 22.0 | +19.00 | 67.0 | 37.63% | 62.30% |
| `240_to_360` ($(240, 360]$) | 8.86% | 134,509 | 40.03 | 57.26 | 27.0 | +25.95 | 92.0 | 31.38% | 53.96% |
| `360_to_720` ($(360, 720]$) | 12.50% | 189,816 | 55.66 | 80.65 | 36.0 | +40.90 | 134.0 | 26.33% | 44.64% |
| `gt_720` ($>720$) | 5.34% | 81,111 | 74.60 | 104.32 | 52.0 | +56.43 | 170.0 | 17.83% | 33.15% |

**Interpretation:**
- **Near-linear error growth with horizon:** Validation MAE grows monotonically by more than `11×` from `6.69` min (`<=30` min segments, `89.34%` within $\pm 15$ min) to `74.60` min (`>12` hr segments, `17.83%` within $\pm 15$ min).
- **Primary candidate predictor for Stage 3B *(historical proposal — subsequently implemented in [models/historical/README.md](../historical/README.md))*:** Because both MAE and positive bias scale cleanly with `scheduled_segment_duration_min`, horizon-aware delay-change models are well positioned to address the systematic `+19.6` min validation bias.

### 4.3 Train-Level & Station-Pair Highlights (`train_metrics.csv`, `station_pair_metrics.csv`)

- **Coverage:** `1,705` distinct trains and `59,829` distinct `(current_station_code, destination_station_code)` pairs in `train`; `1,683` trains and `59,161` station pairs in `validation`.
- **High-volume trains (validation):** Multi-stop long-corridor services dominate unweighted sample counts — e.g., `14030` (`22,071` samples, MAE `27.32` min), `13307` (`20,020`, MAE `35.78` min), `13308` (`19,292`, MAE `50.92` min), `13151` (`16,152`, MAE `37.45` min), and `18238` (`15,843`, MAE `37.53` min).
- **High-error trains ($N \ge 100$, validation):** Long-haul express trains traversing NCR/NR corridors exhibit the worst persistence MAE (`12371`: `112.22` min, bias `+110.33`; `11801`: `111.52` min; `22130`: `107.10` min) — potentially reflecting longer exposure to winter weather or trunk-route congestion — whereas short-distance passenger/DEMU/MEMU runs exhibit very low error (`64113`: `2.00` min; `54787`: `2.25` min; `74019`: `2.71` min — all `100%` within $\pm 15$ min).
- **High-error station pairs ($N \ge 100$, validation):** Long trunk corridors show substantial downstream delay accumulation — e.g., `NDLS → VGLJ` (`96.89` min MAE, bias `+92.06`), `ALJN → FTP` (`82.87` min), `NDLS → GWL` (`82.06` min), `PRYJ → ALJN` (`78.76` min), and reference corridor `GZB → CNB` (`73.78` min MAE on `171` validation samples; `115.61` min on `355` training samples).
- **Reference train `12004`:** Achieves `32.31` min MAE (bias `+28.57`, `N = 624`) on `train` and `27.31` min MAE (bias `+25.76`, `N = 315`, `53.33%` within $\pm 15$ min) on `validation`.

---

## 5. Error Distribution Summary (`results/error_distribution.csv`)

| Signed Error Bin (`actual - predicted`, min) | `train` Count | `train` Share | `validation` Count | `validation` Share |
| --- | ---: | ---: | ---: | ---: |
| $(-\infty, -60]$ (large recovery) | 30,622 | 0.99% | 16,250 | 1.07% |
| $(-60, -15]$ (moderate recovery) | 286,057 | 9.20% | 132,323 | 8.71% |
| $(-15, 0)$ (small recovery) | 530,622 | 17.07% | 252,269 | 16.61% |
| $0$ (exact match) | 89,620 | 2.88% | 44,598 | 2.94% |
| $(0, 15]$ (small accumulation) | 939,243 | 30.22% | 471,368 | 31.04% |
| $(15, 60]$ (moderate accumulation) | 856,541 | 27.56% | 430,441 | 28.34% |
| $(60, 120]$ (heavy accumulation) | 254,417 | 8.18% | 120,147 | 7.91% |
| $(120, +\infty)$ (severe accumulation) | 121,244 | 3.90% | 51,391 | 3.38% |

---

## 6. Test Suite & Regression Verification Against Pre-Audit Benchmark

- **Unit & integration tests:** Expanded from `9` to `27` tests covering timestamp compatibility (`Asia/Kolkata`, midnight crossings, negative delays, fractional minutes, invalid chronology, missing timestamps), global integrity (in-shard duplicates, cross-shard duplicates, substituted IDs with fixed counts, missing/unexpected IDs, corrupted destination mappings, cross-split journey overlap, split assignment mismatches, null IDs, row/shard order invariance, shared legitimate destination/journey rows), inverse journey-size weighted MAE (exact 2-journey example, multi-shard journey accumulation, signed-error non-cancellation), and strict prediction input isolation (`current_delay_min` only, target perturbation and target shuffle invariance, no-op `fit()`).
- **Test runs:** `27/27 PASS` via `py -m unittest discover -s models/baseline/tests -v` and `27/27 PASS` via `py -O -m unittest discover -s models/baseline/tests -v`.
- **Regression comparison against preserved original CSVs (atol = `1e-8`, rtol = `0`):**

| Output File | Rows | Max Abs Diff (Previous Columns) | Byte-Identical to Original | Intended Change |
| --- | ---: | ---: | --- | --- |
| `overall_metrics.csv` | 2 | `0.000e+00` | No (new column added) | Added `journey_equal_mae_min` |
| `delay_buckets.csv` | 18 | `0.000e+00` | Yes (`f0eafa8d...`) | None |
| `duration_buckets.csv` | 14 | `0.000e+00` | Yes (`2c7ec53c...`) | None |
| `train_metrics.csv` | 3,388 | `0.000e+00` | Yes (`4bba584e...`) | None |
| `station_pair_metrics.csv` | 118,990 | `0.000e+00` | Yes (`021f77de...`) | None |
| `error_distribution.csv` | 50 | `0.000e+00` | Yes (`476221e7...`) | None |

---

## 7. Output Artifacts

All Stage 3A files live exclusively under `models/baseline/`:

- `baseline.py` — Deterministic persistence model (`PersistenceBaselineModel`, 0 trainable parameters, $f(x) = x$).
- `evaluate.py` — Sequential file-wise evaluation pipeline with read-only dataset access, cross-version `datetime64[ns]` timestamp conversion, global integrity/membership verification, SHA-256 fingerprinting, strict prediction input isolation, and global `journey_equal_mae_min`.
- `tests/test_baseline.py` — `27`-test unit and integration suite verified under normal and `-O` execution.
- `results/overall_metrics.csv` — Overall metrics (including `journey_equal_mae_min`) for `train` and `validation` (SHA-256 `7fab01591b2ea81e2de10e7f073b24ce75b7ca50cdc41a88c6de68f0bb054827`).
- `results/delay_buckets.csv` — Stratified metrics across 9 `current_delay_min` buckets.
- `results/duration_buckets.csv` — Stratified metrics across 7 `scheduled_segment_duration_min` buckets.
- `results/train_metrics.csv` — Per-train metrics (`train_no`) with exact percentiles.
- `results/station_pair_metrics.csv` — Per-station-pair metrics (`current_station_code`, `destination_station_code`; archived separately outside public Git per `docs/data.md`).
- `results/error_distribution.csv` — Signed and absolute error histograms with cumulative distributions.
- `REPORT.md` — This evaluation report.
