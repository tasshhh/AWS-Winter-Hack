# Fog Mode Stage 3C • Evaluation (`models/gradient_boosting/evaluation/`)

Evaluation stage component under contract `3C-v1` (release `V2.2`). Compares frozen CatBoost runs (`G1`–`G5`) against carry-forward (`M0`) and the selected historical shrinkage predictor (`H4_s1_k10`) on identical unweighted validation requests.

## Responsibilities & Boundaries

- Streams input-preparation validation batches (`iter_batches("validation", include_targets=True)`) and verifies `sample_id` / `journey_id` / `trigger_id` / `destination_event_id` integer identities, finiteness, and `target_delay_change_min == target_arrival_delay_min - current_delay_min`.
- Strictly verifies training manifests (`model.cbm` SHA-256, `experiment`, `target_mode`, `loss_function`, `weight_mode`, `features`, `data_id`, `status="complete"`) and inference manifests (`predictions.parquet` SHA-256, schema, row count, `split="validation"`, `status="complete"`).
- Aligns predictions strictly by `int64 sample_id` with bidirectional set checks (never by position) and verifies `current_delay_min + predicted_change_min == predicted_delay_min` within `1e-8` minutes.
- Verifies `H4_s1_k10` via `outputs_corrected/comparison.parquet` column `selected_predicted_delay_min` (explicitly rejecting `H4_predicted_delay_min`, which is the default support-3 experiment) and checks `selected_config.json` and model SHA-256 `fe262467bc763770b7e58019a7baf91f545353b569346d51021af1b66d170428`. Falls back to scoring current features with frozen `HistoricalPredictor.predict_batch(..., variant="H4", min_support=1, k=10)` only when `comparison.parquet` is absent and the verified frozen model exists. Never refits H4.
- Never trains, tunes, resplits, drops difficult rows, derives per-train fallback rules from validation outcomes, or touches `test` / `boundary_quarantine`.
- Publishes atomically from a temporary sibling staging directory after independent reload verification, writing `manifest.json` last and refusing conflicting overwrites.

## Metric Definitions

- Signed error: `e_i = target_arrival_delay_min - predicted_delay_min`, `a_i = abs(e_i)`. Positive bias means the train arrived later than predicted.
- `pair_mae = mean(a)`
- `journey_mae = mean(group_mean(a, journey_id))`
- `train_mae = mean(group_mean(a, train_no))` (preserving `train_no` as strings, including leading zeros)
- `rmse = sqrt(mean(e**2))`, `bias = mean(e)`
- `p50_ae`, `p90_ae`, `p95_ae`: exact pooled continuous linear quantiles (`quantile_cont` / `np.quantile(..., method="linear")`)
- `within_5_min`, `within_10_min`, `within_15_min`: `mean(a <= k)`
- `gain = reference_mae - candidate_mae`, `gain_pct = 100 * gain / reference_mae` (`None` if `reference_mae == 0`)
- Ranking tie-breakers: unrounded `pair_mae`, `p90_ae`, `journey_mae`, `experiment`, `run_id` (M0 and `H4_s1_k10` remain eligible). Separate winners are flagged for pair, journey, and train-number MAE.
- Paired 95% bootstrap intervals: aggregate `(abs(e_ref) - abs(e_cand))` and row counts per `journey_id`, resample whole journeys with replacement (`1,000` replicates, seed `42`), divide resampled total gain by resampled row count, and take 2.5% and 97.5% linear percentiles.

## CLI Usage

Run from the repository root:

```powershell
py -m models.gradient_boosting.evaluation.evaluate --runs g1_v1 --comparison-id initial_v1
```

Multiple runs:

```powershell
py -m models.gradient_boosting.evaluation.evaluate --runs g1_v1 g4_v1 g5_v1 g2_v1 g3_v1 --comparison-id full_3c_v1
```

Outputs are published under `models/gradient_boosting/local/evaluation/<comparison_id>/`:

- `leaderboard.csv`
- `per_train.csv`
- `regressions.csv`
- `subgroup_metrics.csv`
- `weighting.csv`
- `comparison.parquet`
- `intervals.csv`
- `validation_report.md`
- `manifest.json`

## Tests

Run the evaluation fixture test suite from the repository root:

```powershell
py -m unittest discover -s models/gradient_boosting/tests -p test_evaluation.py -v
```
