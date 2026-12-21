# Fog Mode H5-v1 Inference (`models/weather/h5/inference`)

Inference stage for contract `H5-v1` (release `V2.2`, run `h5_v1`).

## Scope & Contract
- Loads frozen `H4` (`H4_s1_k10`, contract `3B-v1`, `min_support=1`, `k=10`) once from `models/historical/artifacts/v1/` and reuses its public `lookup_batch` / `predict_from_lookups` / `predict_one` APIs.
- Consumes input-preparation validation features (`validation/features/part-*.parquet` only — never opens train files or any labels/targets) and the training stage's 10 weather tables (`H5-A/L5W..L1W.parquet`, `H5-B/L5W..L1W.parquet`).
- Verifies manifest status, contract, release, `data_id`, `h4_manifest_sha256`, upstream ancestry, file sizes, SHA-256 digests, schemas, unique keys, category domains, counts, finite medians, and ordinary H4 group membership before scoring, and re-verifies dependency hashes at the end.
- Computes `m0`, canonical `h4`, `h5_a`, `h5_b`, `mask_a`, `mask_b` (bits `0..4` = `L5, L4, L3, L2, L1`), and `l1_support` for every validation row.
- Publishes atomically via a unique temporary sibling directory into `models/weather/local/predictions/h5_v1/` (writing `manifest.json` last after re-read verification).

## Reproducibility Commands

Run from repository root with `PYTHONDONTWRITEBYTECODE=1`:

### 1. Deterministic Synthetic Test Suite
```powershell
$env:PYTHONDONTWRITEBYTECODE = "1"
python -m unittest discover -s models/weather/h5/inference/tests -p "test_*.py" -v
```

### 2. Full Production Validation Inference Run
```powershell
$env:PYTHONDONTWRITEBYTECODE = "1"
python -m models.weather.h5.inference.cli `
  --inputs-dir models/weather/local/inputs/h5_v1 `
  --artifacts-dir models/weather/local/artifacts/h5_v1 `
  --h4-dir models/historical/artifacts/v1 `
  --output-dir models/weather/local/predictions/h5_v1
```

Explicit absolute paths may be supplied to `--inputs-dir`, `--artifacts-dir`, `--h4-dir`, and `--output-dir` when consuming producer outputs from isolated directories.

## Published Outputs
- `validation/part-*.parquet` — exact schema `(sample_id: int64, m0: float64, h4: float64, h5_a: float64, h5_b: float64, mask_a: uint8, mask_b: uint8, l1_support: int64)`
- `diagnostics_summary.json` — eligibility, masks, adjustment distributions, coverage strata, and verification checks
- `example_traces.json` — per-level traces (`n`, `m`, `nw`, `mw`, adjusted median, running `c`) including `12004` and `12003` where present
- `inference_report.md` — human-readable summary report
- `manifest.json` — stage manifest (`status="complete"`, excluding its own digest)
