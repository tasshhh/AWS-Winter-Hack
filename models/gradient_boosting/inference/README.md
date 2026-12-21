# Fog Mode Stage 3C • Inference & ETA (`models/gradient_boosting/inference`)

The inference stage owns single-request scoring, batched scoring, IST ETA calculation, and label-free validation prediction generation under Stage 3C contract `3C-v1`.

## Owned Files
- `inference/__init__.py`
- `inference/predictor.py` — `DelayPredictor`, single scoring path (`score_features`), `predict_batch`, `predict_one`, and `compute_eta_ist`
- `inference/predict_validation.py` — CLI & runner generating `predictions.parquet`, `inference_report.md`, and `manifest.json`
- `tests/test_inference.py` — comprehensive unit & integration test suite

## Public API
```python
from models.gradient_boosting.inference.predictor import DelayPredictor

p = DelayPredictor(model_dir)
pred_df = p.predict_batch(X, ids)
one_res = p.predict_one(record, scheduled_arrival_ist="2026-01-08T23:40:00+05:30")
```

### Read-Only Metadata on `DelayPredictor`
- `p.model_sha256`
- `p.run_id`
- `p.target_mode` (`"change"` for G1/G3/G4/G5, `"direct"` for G2)
- `p.experiment` (`"G1"`..`"G5"`)
- `p.data_id`, `p.loss_function`, `p.weight_mode`

### Prediction Math
- Change models (`G1`, `G3`, `G4`, `G5`): `predicted_change_min = raw`, `predicted_delay_min = d + raw`
- Direct model (`G2`): `predicted_delay_min = raw`, `predicted_change_min = raw - d`
- Never clips negative delays, never rounds, never reweights, never adds `d` twice, and never falls back to M0/H4.
- `scheduled_arrival_ist` is optional output metadata only; naive datetimes are rejected. Valid timezone-aware inputs are converted to `Asia/Kolkata`, shifted by `timedelta(minutes=predicted_delay_min)`, and formatted as ISO 8601 with offset.

## Production Validation Scoring Command
Run from repository root after the input preparation audit (`local/inputs/audit.json`) and the training stage's frozen model (`local/training/<run_id>/`) are complete:

```powershell
py -m models.gradient_boosting.inference.predict_validation --run-id g1_v1
```

## Published Output Contract (`local/inference/<run_id>/`)
Published atomically (staging sibling directory -> rename -> `manifest.json` written last), refusing overwrites:
1. `predictions.parquet` (Zstd Parquet, exact schema, no targets/features/weights):
   - `sample_id`: `int64` (non-null, unique, exact order & bidirectional parity with validation input stream; 1,518,787 rows in production)
   - `predicted_change_min`: `float64` (non-null, finite)
   - `predicted_delay_min`: `float64` (non-null, finite)
2. `manifest.json`:
   - `contract_version`: `"3C-v1"`
   - `status`: `"complete"`
   - `release`: `"V2.2"`
   - `run_id`, `experiment`, `data_id`, `model_sha256`, `prediction_sha256`, `rows`, `split` (`"validation"`)
3. `inference_report.md`:
   - Separate model load time, end-to-end scoring time, throughput, measured peak memory, warm single-request p50/p95 latency, sample size, and CPU settings.

## Running Tests
```powershell
py -m unittest discover -s models/gradient_boosting/tests -p test_inference.py -v
```
