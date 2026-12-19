# Option B (SQLite H4 Serving) — Full Validation Equivalence Report

**VERDICT: PASS**  
**Scope:** Evaluation-only audit in isolated `tasshhh-h4-backend-integration` worktree (`experiments/h4_sqlite_equivalence/`). Production backend serving code, datasets, original artifacts, frontend, and AWS infra were NOT modified.

---

## 1. Approved Model & Artifact Checksum Verification (Before vs After)

- **Model:** `H4_s1_k10` (`variant="H4"`, `min_support=1`, `k=10.0`, contract `3B-v1`, dataset `V2.2`)
- **Manifest identity (`model_identity`):** `fe262467bc763770b7e58019a7baf91f545353b569346d51021af1b66d170428`
- **All 6 frozen artifact SHA-256 digests identical before and after experiment:** `True`

| File | Size (bytes) | SHA-256 (Before == After) |
|---|---:|---|
| `L1.parquet` | 4,254,263 | `db38a2e032f664c3167b1f7efb6ed4f366fd71d7d132187912f024818018e499` |
| `L2.parquet` | 1,220,130 | `d3c4aeb2c8cf174ee0e34afbfbf5a9cf4a7540d96454dbaa5e78c5adc0782774` |
| `L3.parquet` | 2,464,759 | `cc4a5589d040b092916604dc851044ba4ddac21d160f2dfd459f91cd9ec9e748` |
| `L4.parquet` | 8,586 | `0ff73dfb1d87a87f5ccca2677073944e74c25d0827ad0ee80f6b9ed1c2cc090c` |
| `L5.parquet` | 2,483 | `36018ca38b448b300f17a35ee0a0a7794c93c13a85b168078b0a202f7ea31e2b` |
| `manifest.json` | 19,576 | `fe262467bc763770b7e58019a7baf91f545353b569346d51021af1b66d170428` |

---

## 2. L1–L5 Parquet → SQLite Conversion Integrity

Full lossless schema preserved (`KEYS[level]` + all 6 stats: `sample_count`, `journey_count`, `median_change`, `mean_change`, `q25`, `q75`, plus `meta` storing exact `manifest.json` and SHA-256). No rounding, quantisation, pruning, or approximation applied.

| Level | Parquet Rows | SQLite Rows | Leading-Zero `train_no` (PQ / SQL) | Key Mismatches | Int Stat Mismatches | Float64 Exact Mismatches | Max Float64 Abs Diff | Column Storage Types |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `L1` | 578,180 | 578,180 | 1,472 / 1,472 | 0 | 0 | 0 | `0.0` | text / integer / real |
| `L2` | 141,412 | 141,412 | 413 / 413 | 0 | 0 | 0 | `0.0` | text / integer / real |
| `L3` | 283,554 | 283,554 | 0 / 0 | 0 | 0 | 0 | `0.0` | text / integer / real |
| `L4` | 417 | 417 | 0 / 0 | 0 | 0 | 0 | `0.0` | text / integer / real |
| `L5` | 42 | 42 | 0 / 0 | 0 | 0 | 0 | `0.0` | integer / real |
| **Total** | **1,003,605** | **1,003,605** | **1,885 / 1,885** | **0** | **0** | **0** | **`0.0`** | — |

---

## 3. Full V2.2 Validation-Set Prediction Equivalence (1,518,787 Pairs)

Evaluated across all 39 V2.2 validation partitions (`V2.2/Release/context/validation/*.parquet` + `targets/validation/*.parquet`), aligned 1-to-1 by `sample_id` against canonical `HistoricalPredictor`, the experimental SQLite H4 predictor, and saved `H4_s1_k10_predicted_delay_min` validation predictions (`models/gradient_boosting/local/evaluation/g1_g4_v1/comparison.parquet`).

| Equivalence Metric | Canonical H4 vs SQLite H4 | SQLite H4 vs Saved H4 (`sample_id` aligned) |
|---|---:|---:|
| Expected samples / journeys | 1,518,787 / 15,702 | 1,518,787 / 15,702 |
| Evaluated samples / journeys | 1,518,787 / 15,702 | 1,518,787 / 15,702 |
| Missing / duplicate / unmatched `sample_id`s | 0 / 0 / 0 | 0 / 0 / 0 |
| Exactly identical predictions (`==`) | **1,518,787** (100%) | **1,518,787** (100%) |
| Differing predictions | **0** | **0** |
| Maximum absolute prediction difference | **`0.0`** | **`0.0`** |
| Mean absolute prediction difference | **`0.0`** | **`0.0`** |
| 99th-percentile absolute prediction difference | **`0.0`** | **`0.0`** |
| Selected hierarchy level mismatches | **0** | — |
| Support count (`selected_journey_count`) mismatches | **0** | — |
| `levels_used` mismatches | **0** | — |
| Fallback behaviour (`baseline_fallback`) mismatches | **0** | — |
| `predict_one` vs batched SQLite spot-check (2,000 rows) | **0** mismatches | — |
| Mismatch records | `[]` (none) | `[]` (none) |

---

## 4. Accuracy Comparison (Established V2.2 Definitions)

Error sign convention: `e = target_arrival_delay_min - predicted_delay_min` (positive = arrived later than predicted). Quantiles use continuous linear interpolation (`method="linear"` == DuckDB `quantile_cont`).

| Metric | Original H4 (min) | SQLite H4 (min) | Difference |
|---|---:|---:|---:|
| Overall MAE (`n = 1,518,787`) | `19.735183597` | `19.735183597` | `0.0` |
| RMSE | `35.106860739` | `35.106860739` | `0.0` |
| Median absolute error | `9.777397008` | `9.777397008` | `0.0` |
| 90th-percentile absolute error | `48.636925933` | `48.636925933` | `0.0` |
| 95th-percentile absolute error | `72.552825897` | `72.552825897` | `0.0` |
| Mean signed error (Bias) | `+4.264857045` | `+4.264857045` | `0.0` |
| Journey-equal MAE (`15,702` journeys) | `15.868561937` | `15.868561937` | `0.0` |
| Inter-city express MAE (`MEX,SUF,SHT,RAJ,DRNT,GBR,JSH`, `n = 823,611`) | `26.010691629` | `26.010691629` | `0.0` |
| Inter-city express MAE (`MEX+SUF` only, `n = 807,468`) | `26.280578177` | `26.280578177` | `0.0` |
| Long-horizon MAE (`scheduled_segment_duration_min >= 240`, `n = 407,261`) | `39.756784850` | `39.756784850` | `0.0` |
| Severe-delay MAE (`current_delay_min >= 120`, `n = 135,739`) | `30.796603014` | `30.796603014` | `0.0` |

### Subgroup Breakdowns (All Slices: `mae_diff = 0.0`, `max_pred_abs_diff = 0.0`)

- **By train category (11 categories):** `DRNT` (59, `48.157`), `EMU` (437,569, `11.616`), `GBR` (1,664, `25.288`), `JSH` (10,606, `10.195`), `MEX` (680,903, `25.687`), `PAS` (247,939, `13.142`), `RAJ` (526, `28.522`), `SHT` (3,288, `10.313`), `SUB` (8,648, `19.405`), `SUF` (126,565, `29.474`), `TOD` (1,020, `40.933`) — **all diffs `0.0`**.
- **By prediction horizon (`duration_bucket`):** `<30` (`4.656`), `[30,60)` (`8.784`), `[60,120)` (`13.530`), `[120,240)` (`20.462`), `[240,480)` (`31.685`), `>=480` (`49.280`) — **all diffs `0.0`**.
- **By current delay (`delay_bucket`):** `<0` (`22.153`), `[0,15)` (`16.889`), `[15,30)` (`17.471`), `[30,60)` (`19.050`), `[60,120)` (`21.459`), `[120,240)` (`29.742`), `>=240` (`34.161`) — **all diffs `0.0`**.
- **By selected hierarchy level:** `L1` (1,409,628, `19.279`), `L2` (71,336, `26.728`), `L3` (16,789, `22.548`), `L4` (21,034, `24.354`) — **all diffs `0.0`** (`L5` and `baseline` have 0 validation rows at `min_support=1`, and were explicitly verified in Edge Cases below).

---

## 5. Edge-Case Equivalence Verification

- **26 / 26 prediction cases:** exact dict match (`abs_diff = 0.0`, identical `selected_level`, `levels_used`, `selected_journey_count`, `baseline_fallback`), covering:
  - Early (`-15`), punctual (`0`), delayed (`135`);
  - Overnight (`12230` `GZB→LKO`, `450 min`);
  - Leading-zero `train_no` (`L1` hit preserving leading `'0'`);
  - Low-support singleton (`journey_count == 1`);
  - Every hierarchy level: `L1`, `L2`, `L3`, `L4`, `L5`, and complete miss (`baseline`, `baseline_fallback=True`);
  - Exact bucket boundaries (`delay ∈ {0, 15, 30, 60, 120, 240}`, `duration ∈ {0, 30, 60, 120, 240, 480}`);
  - Null and whitespace-only categorical keys (skipping incomplete levels and falling back to `L5` identically);
  - Recorded observations for `12003` (`ALJN→GZB`: `14.885978...`) and `12004` multi-destination (`GZB→ALJN/TDL/ETW/PHD/CNB/ON`: all 6 exact).
- **10 / 10 invalid-input error parity cases:** identical exception types (`ValueError` / `TypeError`) for missing fields, `NaN`/`Inf` delay, negative duration, boolean delay, integer `train_no`, prohibited target column, extra column, mismatched bucket, and wrong input type.

---

## 6. Runtime, Memory & Size Measurements (Isolated Child Processes)

| Metric | Canonical Parquet (`HistoricalPredictor`) | Experimental SQLite (Full 6-Stat Schema, stdlib only) |
|---|---:|---:|
| Extra runtime dependencies | `numpy`, `pandas`, `pyarrow` (`212.54 MB`) | **None (`0 MB`, Python stdlib `sqlite3`)** |
| Import + cold load time | `2,121.6 ms + 3,252.4 ms` (**`5,374.0 ms`**) | `0.0 ms + 2.87 ms` (**`2.87 ms`**) |
| Process RSS / Peak RSS | **`595.64 MB` / `638.60 MB`** | **`17.02 MB` / `17.02 MB`** |
| Single-destination latency (warm) | `0.186 ms` | `0.754 ms` |
| 6-destination latency (warm) | `1.140 ms` | `4.449 ms` |
| Artifact size (full 6 stats vs inference-only 2 stats) | `7.601 MB` (Zstd Parquet) | `40.375 MB` raw / `13.988 MB` zipped (all 6 stats); `22.67 MB` raw / `7.18 MB` zipped (if storing only `journey_count` + `median_change`) |

---

## 7. Recommendation

**PASS — Approve Option B (SQLite-based H4 serving) for adoption in the backend.**

Every single one of the **1,518,787** V2.2 validation pairs, all **1,003,605** lookup table rows across `L1`–`L5`, and all **36** edge/error cases achieved **bitwise-identical (`0.0` absolute difference)** predictions, levels, support counts, and fallback behaviour compared to both the canonical `HistoricalPredictor` and the saved H4 validation predictions, while cutting memory from `638.6 MB` to `17.0 MB`, cutting cold start from `5.37 s` to `2.87 ms`, and eliminating `212.5 MB` of `numpy`/`pandas`/`pyarrow` Lambda dependencies.

---

## 8. Reproducible Command & Outputs

- **Script:** `experiments/h4_sqlite_equivalence/evaluate_sqlite_equivalence.py`
- **Machine-readable summary:** `experiments/h4_sqlite_equivalence/outputs/summary.json`
- **Reproduce:**
```powershell
cd C:\Users\tanis\.copilot\copilot-worktrees\AWS-Winter-Hack\tasshhh-h4-backend-integration
backend\.venv\Scripts\python experiments\h4_sqlite_equivalence\evaluate_sqlite_equivalence.py `
  --model-dir C:\Users\tanis\AWS-Winter-Hack\models\historical\artifacts\v1 `
  --val-context-dir C:\Users\tanis\AWS-Winter-Hack\V2.2\Release\context\validation `
  --val-targets-dir C:\Users\tanis\AWS-Winter-Hack\V2.2\Release\targets\validation `
  --saved-comparison C:\Users\tanis\AWS-Winter-Hack\models\gradient_boosting\local\evaluation\g1_g4_v1\comparison.parquet `
  --output-dir experiments\h4_sqlite_equivalence\outputs
```
