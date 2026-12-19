# Fog Mode • Stage 3B Historical Evaluation (`models/historical/evaluation/`)

Reproducible validation evaluator, model comparator, and hyperparameter selector for Fog Mode Stage 3B (`3B-v1` contract, V2.2 validation split `Jan 1–15, 2026 IST`).

## Scope & Safeguards

- **Validation split only:** Reads only `<data-root>/validation/{features,targets}/*.parquet`. Never reads or globs `train`, `test`, or `boundary_quarantine`.
- **No fitting or rule changes:** Never learns parameters from validation and never modifies frozen tables or prediction rules.
- **Frozen 33-configuration grid:**
  - `M0`: 1 run (carry-forward baseline, `min_support=3`, `k=10` recorded placeholders)
  - `H1`, `H2`, `H3`: `min_support in [1, 3, 5, 10]` with `k=10` placeholder (12 runs)
  - `H4`: `min_support in [1, 3, 5, 10]` × `k in [2, 5, 10, 20, 50]` (20 runs)
  - Total = `33` unique configurations (defaults deduplicated).
- **Exact streaming metrics:** Additive sums/counts streamed partition-by-partition, per-journey absolute error sums aggregated globally across partitions (so journeys split across files are never double-counted), and disk-backed exact continuous linear quantiles (`DuckDB quantile_cont`).

## Error & Metric Conventions

- Signed error: $e = y - \hat{y}$ (`target_arrival_delay_min - predicted_delay_min`), matching Stage 3A. Positive bias means the train arrived later than predicted; negative bias means it arrived earlier than predicted.
- **MAE:** $\frac{1}{N}\sum |e_i|$
- **Bias:** $\frac{1}{N}\sum e_i$
- **RMSE:** $\sqrt{\frac{1}{N}\sum e_i^2}$
- **Median, p90, p95 absolute error:** Continuous linear quantiles of $|e|$ computed globally across all rows.
- **Within 5, 10, 15 min:** Inclusive fraction with $|e| \le \tau$.
- **Journey MAE:** Equal weight per unique `journey_id` across all validation partitions.
- **Fallback rate & coverage:** Mean of `baseline_fallback` and $1 - \text{fallback\_rate}$. A supported zero correction has `baseline_fallback=False`.
- **Gain vs M0:** $\text{MAE}(M_0) - \text{MAE}(\text{candidate})$ in minutes; percentage gain is $100 \times \text{gain} / \text{MAE}(M_0)$ (undefined / `NaN` if $\text{MAE}(M_0) = 0$).
- **Mandatory support verification (production):** Production runs automatically discover `<data-root>/support/validation_support.parquet` (or `--validation-support`) and require a complete 5-level (`L1`–`L5`) `sample_id`-exact, valid non-negative `int64` count match with zero differences before any evaluation outputs are published.
- **Tie-breaking order:** Lower unrounded pair MAE → lower p90 absolute error → simpler variant (`M0 → H1 → H2 → H3 → H4`) → smaller `min_support` → smaller `k`. If no historical configuration beats `M0`, `M0` is retained.
- **Paired 95% validation CI:** Whole-journey bootstrap (`1,000` replicates, seed `42`) resampling per-journey $\sum(|e_0| - |e_{\text{cand}}|)$ and row counts. Accounts for within-journey correlation only; validation-selected results are exploratory estimates and do not guarantee test performance.

## Integration Command (Real V2.2 Release Run)

Required inputs

1. `models/historical/data/validation/{features,targets}/*.parquet` (1,518,787 unique `sample_id`s)
2. `models/historical/artifacts/v1/{manifest.json,L1.parquet..L5.parquet}`
3. `models/historical/inference/predictor.py` exposing `HistoricalPredictor` with `lookup_batch` and `predict_from_lookups`

Run from the repository root:

```powershell
py -m models.historical.evaluation.run --output-dir models/historical/evaluation/outputs_new --model-dir models/historical/artifacts/v1 --data-root models/historical/data
```

(Or `python -m models.historical.evaluation.run --model-dir models/historical/artifacts/v1 --data-root models/historical/data` where `python` is on `PATH`.)

Optional flags:
- `--output-dir` (default: `models/historical/evaluation/outputs`)
- `--stage3a-raw-predictions` (optional per-sample Stage 3A Parquet/CSV for `1e-8` parity check)
- `--stage3a-overall-csv` (default: `modelling/stage3a_baseline/results/overall_metrics.csv`; reports `unverified` if unavailable)
- `--validation-support` (default auto-discovery: `<data-root>/support/validation_support.parquet`; required in production)
- `--bootstrap-replicates` (default: `1000`)
- `--bootstrap-seed` (default: `42`)

## Outputs (`models/historical/evaluation/outputs/`)

| File | Contents |
|---|---|
| `leaderboard.csv` | One row per configuration (33 rows), all metrics, sample/journey counts, gains vs M0, and rank |
| `subgroup_metrics.csv` | Matched metrics and paired M0 gains sliced by delay bucket, duration bucket, train type, train `12004`, L1 journey support bins (`0`, `1-2`, `3-5`, `6-10`, `11-20`, `21+`), and mutually exclusive first-eligible level at `min_support=3` |
| `comparison.parquet` | Evaluation-only per-sample `sample_id`, `journey_id`, `target_arrival_delay_min`, `M0`/`H1`/`H2`/`H3`/`H4` default predictions, and `selected_predicted_delay_min` (checked for 1-to-1 full coverage and exact MAE parity) |
| `selected_config.json` | Selected configuration, tie-breaking rule, recomputed MAE check, best historical candidate, and paired journey bootstrap 95% CI |
| `run_manifest.json` | Exact settings, model manifest SHA-256, input partition inventory & hashes, scoring conventions, Stage 3A parity, and support cross-check status |
| `validation_report.md` | Structured report with default comparison, tuned comparison, breakdowns, paired CI, worst regressions, parity status, recommendation, and limitations |

## Running Unit & Fixture Tests

```powershell
py -m unittest discover -s models/historical/tests -p "test_evaluation.py" -v
```
