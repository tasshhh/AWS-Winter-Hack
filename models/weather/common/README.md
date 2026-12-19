# Fog Mode H5 (`H5-v1`) — Agent 1 (`models/weather/common`)

Agent 1 prepares, audits, and publishes the frozen `H5-v1` local inputs stage under `models/weather/local/inputs/h5_v1/`.

## Responsibilities
- Cryptographically verify permitted `V2.2/Release` files (`column_policy.json`, `code/features.py`, `context/train`, `targets/train`, `context/validation`) against Stage 3C `data_id` (`987c977bef815ff2b7515afabe5b8152138c98b619ed49d48f9f38008eeec2bc`). Never touches `test/`, `boundary_quarantine/`, or `targets/validation/`.
- Cryptographically verify frozen H4 (`models/historical/artifacts/v1/manifest.json` SHA-256 `fe262467bc763770b7e58019a7baf91f545353b569346d51021af1b66d170428` and `L1.parquet`..`L5.parquet`).
- Resolve `weather_v2_forecasts_20261219` via explicit roots, reject conflicting copies, verify 1:1 `sample_id` membership, snapshot binding, time eligibility (`icon_global`, >=6h nominal safety margin, UTC floor hour, `k=1` <=18h / `k=2` <=42h), and generating fog logic.
- Materialize exact `H5-v1` feature and training-label Parquets joined strictly by `sample_id`:
  - `train/features/part-*.parquet` (17 columns, Arrow schema enforced)
  - `train/labels/part-*.parquet` (`sample_id`, `target_delay_change_min`)
  - `validation/features/part-*.parquet` (17 columns; **no validation labels**)
- Publish diagnostics (`coverage.csv`, `support.csv`, `audit.json`, `input_report.md`, `run.log`) and write `manifest.json` last via atomic sibling rename.

## Reproducibility Commands (Windows PowerShell)

```powershell
$env:PYTHONDONTWRITEBYTECODE = "1"
$py = "C:\Users\tanis\AppData\Local\Python\pythoncore-3.14-64\python.exe"

# 1. Run synthetic unit & integration tests (isolated scratch)
& $py -B -m unittest discover -s models\weather\common\tests -v

# 2. Run full local production inputs stage
& $py -B -m models.weather.common `
    --repo-root C:\Users\tanis\AWS-Winter-Hack `
    --weather-root C:\Users\tanis\.copilot\copilot-worktrees\AWS-Winter-Hack\tasshhh-fantastic-invention\data\weather\weather_v2_forecasts_20261219 `
    --out-dir C:\Users\tanis\AWS-Winter-Hack\models\weather\local\inputs\h5_v1 `
    --memory-limit 1.5GB `
    --threads 4

# 3. Verify published stage manifest (full, Agent 2 train subset, or Agent 3/4 validation subset)
& $py -B -m models.weather.common --verify-only --verify-subset all
& $py -B -m models.weather.common --verify-only --verify-subset train
& $py -B -m models.weather.common --verify-only --verify-subset validation
```

## Downstream Consumer Interfaces
- **Agent 2 (Training):** Consume `train/features/part-*.parquet` and `train/labels/part-*.parquet`, verified with `verify_stage_manifest(stage_dir, subset="train")`.
- **Agent 3 (Inference) & Agent 4 (Evaluation):** Consume `validation/features/part-*.parquet`, verified with `verify_stage_manifest(stage_dir, subset="validation")` (no train files or validation labels in validation handoffs).
