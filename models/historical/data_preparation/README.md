# Fog Mode Stage 3B — Data Preparation (`3B-v1`)

This package owns the Stage 3B data pipeline: preparing verified `train` and `validation` Parquet partitions from `V2.2/Release`, providing reusable bucketing and bounded batch-streaming loaders, and computing label-free historical support counts for levels `L1`–`L5`.

## Split & Leakage Policy

- **Allowed splits:** `train` (December 2025, `3,108,366` pairs) and `validation` (Jan 1–15, 2026 IST, `1,518,787` pairs). Combined: `4,627,153` pairs.
- **Forbidden splits:** `test` and `boundary_quarantine` are never opened or globbed.
- **Label isolation:** `support.py` and `generate_batches(..., include_targets=False)` never open target files.

## Files

| File | Purpose |
|---|---|
| `bucket_config.json` | Versioned `3B-v1` bucket edges, units, lower-inclusive `bisect_right` policy, and minimum duration `0`. |
| `bucketing.py` | Scalar (`get_delay_bucket`, `get_duration_bucket`) and vectorized (`get_delay_buckets`, `get_duration_buckets`) `int8` bucket functions. |
| `prepare_datasets.py` | Joins `V2.2/Release/context/{train,validation}` and `targets/{train,validation}`, normalizes `train_type_normalized`, decodes verified 1-to-1 `int64` IDs, derives buckets, stages, verifies, and publishes Zstd Parquet files plus `dataset_manifest.json` and `dataset_preparation_report.md`. |
| `validate_datasets.py` | Independent end-to-end validator checking Arrow schemas, keyed source parity, target residual identity, bucket parity, cross-partition uniqueness, cross-split disjointness, and manifest SHA-256 digests. |
| `data_loader.py` | Exposes `load_features`, `load_targets`, `get_dataset_info`, and bounded streaming `generate_batches`. |
| `support.py` | Computes exact global training `sample_count` and `COUNT(DISTINCT journey_id)` across all partitions via DuckDB (`L1_support.parquet`..`L5_support.parquet`, `validation_support.parquet`), plus `historical_support_report.md` and `dataset_support_summary.json`. |

## Output Layout

- `models/historical/data/{train,validation}/features/<partition>.parquet` — 14 columns (`int64` IDs, `string` categoricals preserving leading zeros, `float64` continuous inputs, `int8` buckets).
- `models/historical/data/{train,validation}/targets/<partition>.parquet` — 3 columns (`int64 sample_id`, `float64 target_arrival_delay_min`, `float64 target_delay_change_min`).
- `models/historical/data/support/{L1..L5}_support.parquet` and `validation_support.parquet` (11 `int64` columns).
- `models/historical/reports/dataset_manifest.json`, `dataset_preparation_report.md`, `dataset_support_summary.json`, `historical_support_report.md`.

## Commands (from repository root)

Use `py` on Windows (or `python` where available on PATH):

```powershell
# 1. Prepare train and validation datasets from V2.2/Release
py -m models.historical.data_preparation.prepare_datasets

# 2. Independently validate prepared partitions, source parity, and manifest SHA-256
py -m models.historical.data_preparation.validate_datasets

# 3. Compute label-free historical support counts and report
py -m models.historical.data_preparation.support

# 4. Run unit & synthetic-fixture tests
py -m unittest models.historical.tests.test_data_preparation -v
```

For synthetic fixture runs outside full-release row counts, pass `--fixture-mode` along with custom `--source-root`, `--output-root`, and `--reports-dir`.
