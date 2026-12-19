# Historical Inference (Fog Mode • Stage 3B • Contract `3B-v1`)

This package implements the frozen-table lookup, fallback, and shrinkage predictor for Fog Mode Stage 3B. It consumes only the frozen `L1.parquet`–`L5.parquet` tables and `manifest.json`, and never reads targets, test data, boundary quarantine, or live APIs.

## Public API

Import from repository root:

```python
from models.historical.inference.predictor import HistoricalPredictor

model = HistoricalPredictor(model_dir="models/historical/artifacts/v1")

# Single-step batch prediction (composes lookup_batch + predict_from_lookups)
out = model.predict_batch(features, variant="H4", min_support=1, k=10)

# Reusable 5-join lookup for tuning many (variant, min_support, k) configurations
lookups = model.lookup_batch(features)
out_h3 = model.predict_from_lookups(lookups, variant="H3", min_support=3, k=10)
out_h4 = model.predict_from_lookups(lookups, variant="H4", min_support=5, k=20)

# Single-request prediction (accepts 14 prepared features OR the 8 approved predictors)
pred = model.predict_one(record, variant="H4", min_support=1, k=10)
```

For tiny synthetic test fixtures (which do not have `training_rows == 3,108,366`), use the isolated fixture loader:

```python
fixture_model = HistoricalPredictor.from_fixture(model_dir=fixture_dir)
```

All schema, SHA-256, path-containment, duplicate-key, count, finiteness, and quartile checks remain strictly enabled in both production and fixture loaders.

### Model Identity

`model.model_identity` returns the lowercase SHA-256 hex digest of `manifest.json`.

### Variants

| Variant | Rule |
|---|---|
| `M0` | Correction `0.0` (`predicted_delay_min == current_delay_min`, even for early trains) |
| `H1` | `L2` only |
| `H2` | `L1` only |
| `H3` | First supported level (`journey_count >= min_support`) in order `L1 -> L2 -> L3 -> L4 -> L5` |
| `H4` | Start at `c = 0.0`, blend supported levels in order `L5 -> L4 -> L3 -> L2 -> L1` via `w = n / (n + k)`, `c = w * median_change + (1 - w) * c` |

H4 is a deterministic shrinkage heuristic over overlapping hierarchy levels, not a Bayesian posterior or confidence score. Scheduled ETA display and stale-report policies remain outside this raw delay scorer.

### Batch Output Schema

`predict_batch` and `predict_from_lookups` return one row per input sample, in exact input order:

- `sample_id` (`int64`)
- `variant` (`string`)
- `min_support` (`int64`)
- `k` (`float64`)
- `predicted_change_min` (`float64`)
- `predicted_delay_min` (`float64`)
- `selected_level` (`string`; `"baseline"` when no level qualifies)
- `selected_journey_count` (`int64`; `0` on baseline fallback)
- `levels_used` (`string`; comma-separated contributing levels in application order, `""` on baseline)
- `baseline_fallback` (`bool`)

## Optional Partitioned Validation Predictions CLI

Generate partitioned validation predictions on disk for a single configuration (reads validation features only, never targets):

```powershell
py -m models.historical.inference.predict_validation --variant H4 --min-support 1 --k 10
```

Outputs are written to `models/historical/inference/outputs/H4_s1_k10/` with original partition filenames (Zstandard Parquet) and a sidecar `manifest.json` recording the model manifest SHA-256, partition hashes, and row counts. Other configurations write to analogous isolated folders (`<variant>_s<min_support>_k<k>`).

For evaluation, import `HistoricalPredictor` directly and reuse `lookup_batch()` across configurations instead of writing every tuning run to disk.

## Tests

Run the unit and integration test suite from the repository root:

```powershell
py -m unittest discover -s models/historical/tests -p "test_inference.py" -v
```
