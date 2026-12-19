# Stage 3B Historical Lookup Training (`models/historical/training/`)

Training for Fog Mode Stage 3B (contract `3B-v1`, release `V2.2`). Fits frozen historical lookup tables `L1.parquet` through `L5.parquet` plus `manifest.json` from prepared December 2025 training partitions only.

## Module layout

- `contract.py` — frozen `3B-v1` constants (`KEYS`, `DELAY_EDGES`, `DURATION_EDGES`, feature/target/output schemas, `bisect_right` bucketing, SHA-256 helpers, and grouped V2.2 production release expectations: `40` partitions, `3,108,366` rows, `32,033` distinct journeys, `run_mode="full_release"`).
- `validation.py` — strict production preflight validator (active by default) requiring the canonical `<data_root>/../reports/dataset_manifest.json`, bidirectional partition inventory & SHA-256 digest parity, independent V2.2 release total enforcement, exact schema/key/bucket/`r = y - d` (`1e-8` tol) checks, read-back verification, and a standalone validation-only CLI.
- `fit.py` — disk-backed DuckDB global aggregation (`fit(data_root, output_dir, ...)` in production mode by default, explicit isolated `fit_fixture(...)` / `--fixture-mode` blocked from writing inside `models/historical/artifacts/`), atomic staging/publication, identical-artifact reuse, and conflict refusal.

## CLI usage

### Validation-only production preflight (no fitting)

```powershell
py -m models.historical.training.validation --data-root models/historical/data
```

### Production training fit

Run from the repository root after preparing `models/historical/data/train/{features,targets}/*.parquet` and `models/historical/reports/dataset_manifest.json`:

```powershell
python -m models.historical.training.fit --data-root models/historical/data --output-dir models/historical/artifacts/v1
```

On Windows with the Python launcher:

```powershell
py -m models.historical.training.fit --data-root models/historical/data --output-dir models/historical/artifacts/v1
```

### Optional CLI flags

- `--scratch-dir PATH` — directory for DuckDB's temporary disk-backed database and spill files (default: system temp directory).
- `--memory-limit LIMIT` — DuckDB `memory_limit` pragma (default: `4GB`).
- `--threads N` — DuckDB worker threads (default: `min(4, cpu_count)`).
- `--fixture-mode` — explicit isolated synthetic fixture mode (skips canonical manifest requirement and V2.2 release totals; refuses to publish into `models/historical/artifacts/`). Never auto-inferred.
- `--log-level {DEBUG,INFO,WARNING,ERROR}` — logging verbosity (default: `INFO`).

## Statistical and boundary guarantees

- Reads **only** `<data_root>/train/features/*.parquet` and `<data_root>/train/targets/*.parquet`. Never scans `validation/`, `test/`, or `boundary_quarantine/`.
- Never applies support thresholds, shrinkage/smoothing, rounding, random sampling, weights, or outlier removal during training; emits every observed complete group (including singletons with `journey_count = 1`).
- Computes global exact statistics across all training partitions using DuckDB `quantile_cont(r, p)` (continuous linear interpolation at index `(N - 1) * p`), `avg(r)`, `COUNT(*)` (`sample_count`), and `COUNT(DISTINCT journey_id)` (`journey_count`).
- Logs rows omitted per level due to missing or empty categorical keys while retaining each row for every level whose keys are complete.
- Writes Zstandard-compressed (`ZSTD`) Parquet tables deterministically sorted ascending by each level's key columns, writes `manifest.json` last after verifying all SHA-256 digests, and atomically publishes the directory. Re-running against identical inputs reuses the verified artifact; conflicting target directories raise `FileExistsError`.

## Running tests

From the repository root:

```powershell
py -m unittest -v models.historical.tests.test_training
```

## Reloading artifacts

After real training finishes, load the frozen artifact directory directly:

```python
from models.historical.inference.predictor import HistoricalPredictor

model = HistoricalPredictor(model_dir="models/historical/artifacts/v1")
```

Artifact contents under `models/historical/artifacts/v1/`:
- `L1.parquet` … `L5.parquet` (ordered `KEYS[level]` columns + `int64 sample_count, journey_count` + `float64 median_change, mean_change, q25, q75`, ZSTD compressed, sorted by keys).
- `manifest.json` (`contract_version="3B-v1"`, `release="V2.2"`, `split="train"`, `training_rows`, `keys`, `delay_edges`, `duration_edges`, `files`, `estimator`, `dependencies`, `source_partitions`, `null_key_exclusions`, `group_size_summary`). The SHA-256 digest of `manifest.json` is the model identity.
