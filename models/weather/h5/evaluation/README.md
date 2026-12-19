# Fog Mode H5-v1 — Agent 4 Evaluation (`models/weather/h5/evaluation`)

Comparative validation evaluator for **H5-A** (destination ETA potential-fog flag) and **H5-B** (route fog fraction) against frozen **H4** (`H4_s1_k10`) and carry-forward **M0** (plus optional verified Stage 3C **E1** = `(H4 + g1_v1) / 2` as a separate reference) on the V2.2 validation split (January 1–15, 2026 IST).

## Guardrails & Scope
- Strictly read-only on upstream artifacts; never trains, tunes, modifies frozen models/datasets, or touches `test/` or `boundary_quarantine/`.
- Enforces contract `H5-v1`: manifest SHA-256 verification, upstream lineage consistency, global `int64` `sample_id` bijection, schema/range checks, `M0 == current_delay_min`, target sign invariance, honest weather eligibility (`null -> mask == 0`), exact fallback parity (`mask == 0 -> h5 == h4`), and frozen H4/M0 benchmark parity.
- Publishes atomically via a temporary sibling directory with `manifest.json` written last. Reuses an existing output directory only when complete, hash-verified, and identical; fails closed on partial or conflicting runs.
- **Exploratory caveat:** H4 was selected on this same V2.2 validation split. Results are exploratory, forecast flags are not verified fog, and no test generalisation or causal fog effect is claimed. H4 remains deployed by default.

## Reproducibility Command

Run from repository root (`C:\Users\tanis\AWS-Winter-Hack`) with bytecode writes disabled:

```powershell
$env:PYTHONDONTWRITEBYTECODE = "1"
C:\Users\tanis\AppData\Local\Python\pythoncore-3.14-64\python.exe -m models.weather.h5.evaluation.evaluate
```

To point at explicit handoff paths (e.g., from isolated checkouts):

```powershell
$env:PYTHONDONTWRITEBYTECODE = "1"
C:\Users\tanis\AppData\Local\Python\pythoncore-3.14-64\python.exe -m models.weather.h5.evaluation.evaluate `
  --inputs-dir "C:\abs\path\to\inputs\h5_v1" `
  --predictions-dir "C:\abs\path\to\predictions\h5_v1" `
  --targets-dir "C:\abs\path\to\V2.2\Release\targets\validation" `
  --h4-dir "C:\abs\path\to\models\historical\artifacts\v1" `
  --stage3c-comparison "C:\abs\path\to\models\gradient_boosting\local\evaluation\g1_g4_v1\comparison.parquet" `
  --output-dir "C:\abs\path\to\models\weather\local\evaluation\h5_v1"
```

## Running Tests

```powershell
$env:PYTHONDONTWRITEBYTECODE = "1"
C:\Users\tanis\AppData\Local\Python\pythoncore-3.14-64\python.exe -m unittest discover -s models\weather\h5\evaluation\tests -v
```

## Published Deliverables (`models/weather/local/evaluation/h5_v1/`)
- `input_audit.json` — upstream hashes, lineage, population, identity, eligibility, benchmark parity, E1 & METAR audits
- `leaderboard.csv` — pair/journey/train MAE, RMSE, bias, P50/P90/P95/P99, within 5/10/15/30 min, underpred >15/30/60 min, gains in min/sec/%
- `subgroup_metrics.csv` — all prespecified disjoint partitions, fog × `>=240` min cross-tabs, A vs B entire & common coverage, trains `12004` & `12003`, contributions
- `per_train.csv` — all 1,683 services with denominators, MAE, gains, statuses, activation & fog rates
- `regressions.csv` — improved/tied/worse counts, recoveries and new losses vs M0 (all & `>=10` journeys), largest gains/losses with denominators
- `activation.csv` — activation (`mask > 0`) vs numerical change (`|h5-h4| > 1e-8`), fallback parity, per-level bits, and exact bitmask distribution
- `intervals.csv` — paired journey-clustered 95% percentile bootstrap intervals (1,000 common draws, seed 42) for both pair gain and journey gain
- `daily_sensitivity.csv` — per-IST-date gains and leave-one-day-out sensitivity
- `plots/*.png` — concise diagnostic charts
- `report.md` & `summary.json` — complete narrative report, independent reload reconciliation, and operational recommendation
- `manifest.json` — stage manifest (written last; SHA-256 reported separately)
- `../h5_v1_review.zip` — compact text/CSV/JSON/MD/SHA256SUMS review bundle (zero raw rows, datasets, secrets, or binaries)
