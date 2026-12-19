# Fog Mode H5 — Agent 2 (Training)

Fits the two independent weather lookup table families (**H5-A** and **H5-B**, levels `L5W` through `L1W`) under shared contract **H5-v1** (`V2.2` December 2025 training split), after verifying Agent 1's training handoff and confirming exact ordinary-group parity against the frozen H4 (`3B-v1`) tables.

## Owned Territory
- Code & tests: `models/weather/h5/training/`
- Published stage artifacts: `models/weather/local/artifacts/h5_v1/`
  - `H5-A/L5W.parquet` .. `H5-A/L1W.parquet`
  - `H5-B/L5W.parquet` .. `H5-B/L1W.parquet`
  - `support_summary.csv`
  - `training_report.md`
  - `manifest.json`

## Dependencies
See `requirements.txt`. Uses read-only upstream inputs from Agent 1 (`models/weather/local/inputs/h5_v1/`) and frozen H4 reference tables (`models/historical/artifacts/v1/`). Never reads validation, test, or `boundary_quarantine`.

## Reproducibility Commands

Run unit & synthetic integration tests (with bytecode writes disabled):

```powershell
$env:PYTHONDONTWRITEBYTECODE = "1"
& "C:\Users\tanis\AppData\Local\Python\bin\python.exe" -m unittest discover -s models\weather\h5\training\tests -v
```

Run production H5-A and H5-B training (supports explicit absolute paths when cross-checkout handoffs are used):

```powershell
$env:PYTHONDONTWRITEBYTECODE = "1"
& "C:\Users\tanis\AppData\Local\Python\bin\python.exe" -m models.weather.h5.training.fit `
  --inputs-dir models\weather\local\inputs\h5_v1 `
  --h4-dir models\historical\artifacts\v1 `
  --output-dir models\weather\local\artifacts\h5_v1 `
  --memory-limit 2GB `
  --threads 4
```

## Safeguards
- Verifies frozen H4 manifest SHA-256 (`fe262467bc763770b7e58019a7baf91f545353b569346d51021af1b66d170428`) and all five H4 Parquet table digests before and after training.
- Verifies Agent 1's `manifest.json` (`status="complete"`, `contract="H5-v1"`, `release="V2.2"`, `data_id`, ancestry `h4_manifest_sha256`), bidirectional train partition inventory, schemas, `sample_id` uniqueness and exact feature/label bijection, bucket edges, finite labels, weather domains, and `route_weather_coverage` consistency.
- Independently recomputes ordinary `L5..L1` tables in isolated scratch and fails closed if any key, row count, distinct journey count, or continuous median disagrees with frozen H4.
- Retains `nw=1` and `nw=2` groups for diagnostics (flagged in `support_summary.csv` and `training_report.md`); inference applies weather adjustments only for `nw >= 3`.
- Publishes atomically via a unique sibling staging directory, writes `manifest.json` last, verifies rereads and independent raw-row spot checks, and refuses to overwrite partial or conflicting outputs.
