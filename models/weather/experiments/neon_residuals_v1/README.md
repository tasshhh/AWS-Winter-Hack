# Weather Residual Diagnostic (`models/weather/experiments/neon_residuals_v1`)

> **Archived diagnostic.** Directory and run identifier `neon_residuals_v1` are retained as historical experiment identifiers; see [models/README.md](../../../README.md) and [docs/research-history.md](../../../../docs/research-history.md).

Offline exploratory diagnostic assessing whether archived forecast weather and lagged airport METAR observations explain frozen `H4_s1_k10` (December 2025, contract `3B-v1`) validation residuals on the V2.2 January 1–15, 2026 IST split (1,518,787 pairs, 15,702 journeys, 1,683 trains).

> **Exploratory only.** January validation already informed H4 selection and prior research. This diagnostic does not retrain models, select ensemble weights, modify H6, touch official `test` or `boundary_quarantine` partitions, or establish causality.

## Usage

Run from `models/weather/experiments/neon_residuals_v1/`:

```powershell
$env:PYTHONDONTWRITEBYTECODE = "1"
python -B run.py --repo-root ../../../.. --run-id neon_residuals_v1
```

### Explicit Path Overrides (for moved inputs)

| Flag | Default (relative to `--repo-root`) |
|---|---|
| `--h4-dir` | `models/historical/artifacts/v1` |
| `--h5-inputs-dir` | `models/weather/local/inputs/h5_v1` |
| `--h5-predictions-dir` | `models/weather/local/predictions/h5_v1` |
| `--targets-dir` | `V2.2/Release/targets/validation` |
| `--weather-root` | Auto-resolved from `data/weather/weather_v2/data/weather/weather_v2_forecasts_20261219`, `data/weather/weather_v2_forecasts_20261219`, or the verified `selected_root` recorded in `models/weather/local/inputs/h5_v1/manifest.json` |
| `--comparison-path` | `models/gradient_boosting/local/evaluation/g1_g4_v1/comparison.parquet` |
| `--output-base-dir` | `models/weather/experiments/neon_residuals_v1/local` |

## Running Synthetic Tests

```powershell
python -B -m unittest discover -s tests -v
```

## Outputs (`local/<run-id>/`)

- `coverage.csv`: Population, forecast, route coverage, and METAR Delta=30m availability counts.
- `residual_groups.csv`: Frozen 1-D subgroup residual metrics, primary exposure crosses (`duration`, `>=240m`, `current_delay`), endpoint vs intermediate fog, meteorology extrema, METAR visibility/FG, and trains `12003`/`12004`.
- `matched_contrasts.csv`: Exact matched stratification (`train_no x duration_bucket x delay_bucket x 6h_IST_block`, plus IST date and `>=240m` variants) with `min(n_high, n_zero)` stratum mass weighting.
- `daily_sensitivity.csv`: Per-IST-date high-minus-zero effects and exact leave-one-IST-date-out (LODO) contrasts.
- `report.md`: Decision-first summary with strongest contrast, strongest counterexample, limitations, and reversal criteria.
- `input_audit.json`, `summary.json`, `manifest.json`: Cryptographic hashes, schema/unit metadata, independent recomputation checks, and atomic-publish manifest.
- `local/<run-id>_review.zip`: Compact diagnostic archive (source, tests, README, aggregate CSVs/JSON/report, manifest only).
