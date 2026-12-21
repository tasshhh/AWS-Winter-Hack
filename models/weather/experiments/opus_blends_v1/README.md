# Weather Blend Comparison (`opus_blends_v1`)

> **Archived comparison.** Directory and experiment identifier `opus_blends_v1` are retained as historical experiment identifiers; see [models/README.md](../../../README.md) and [docs/research-history.md](../../../../docs/research-history.md).

Offline arithmetic blend comparison evaluating whether a small linear correction from frozen H5 weather predictions (`H5-A`, `H5-B`) improves the frozen December 2025 `H4_s1_k10` serving model (and separately the verified `E1 = (H4 + G1)/2` reference) on V2.2 validation (Jan 1–15, 2026 IST).

> **Exploratory stability check only.** January 2026 validation already informed upstream H4 configuration selection (33 configs) and later research. Outputs here are not an independent test, proof of causality, calibrated passenger risk, or deployment approval. `H4_s1_k10` remains the serving choice.

## What This Experiment Does

- Uses **frozen predictions only** (no fitting, retraining, weather retrieval, inference reruns, learned gates, optimisation, or H6 work).
- Evaluates the predeclared linear blend grid $P = B + \alpha (W - B)$ for $B \in \{\text{H4}, \text{E1}\}$, $W \in \{\text{H5-A}, \text{H5-B}\}$, $\alpha \in \{0, 0.05, 0.10, 0.20, 0.25, 0.40, 0.50, 1\}$.
- Enforces a whole-journey chronological split in `Asia/Kolkata`:
  - **Selection window:** `[2026-01-01 00:00 IST, 2026-01-08 00:00 IST)` with both predictions and `destination_reported_at_ist` strictly before Jan 8.
  - **Late evaluation window:** `[2026-01-08 00:00 IST, 2026-01-16 00:00 IST)`.
  - Journeys crossing Jan 8 midnight or with late labels are excluded from both windows (zero shared sample or journey IDs) and retained in the full 15-day descriptive benchmark.
- Locks the single best `(variant, alpha)` per reference on Jan 1–7 to `selection.json` **before** computing late-window or full-window grid metrics.
- Runs the critical **E1 attribution control** $C = E1 + \alpha (H4 - E1)$ so $P - C = \alpha (W - H4)$, separating non-weather H4/G1 reweighting from genuine weather signal.
- Computes paired whole-journey bootstrap 95% confidence intervals (1,000 draws with replacement, seed 42, common draws across comparisons), daily sensitivity + leave-one-date-out ranges, per-train regressions, and disjoint subgroup slices reconciled to total absolute error.

## Running

From `models/weather/experiments/opus_blends_v1/`:

```powershell
$env:PYTHONDONTWRITEBYTECODE="1"
python -B run.py --repo-root ../../../.. --run-id opus_v1
```

### Explicit Path Overrides (for Moved Inputs)

All input directories default to standard paths under `--repo-root` and can be overridden explicitly:

- `--inputs-dir PATH`: H5 inputs stage directory (`models/weather/local/inputs/h5_v1`)
- `--predictions-dir PATH`: H5 predictions stage directory (`models/weather/local/predictions/h5_v1`)
- `--targets-dir PATH`: V2.2 validation targets (`V2.2/Release/targets/validation`)
- `--context-dir PATH`: V2.2 validation context (`V2.2/Release/context/validation`)
- `--h4-dir PATH`: Frozen December 2025 H4 artifacts (`models/historical/artifacts/v1`)
- `--artifacts-dir PATH`: H5 artifacts stage directory (`models/weather/local/artifacts/h5_v1`)
- `--h5-eval-dir PATH`: H5 evaluation reference directory (`models/weather/local/evaluation/h5_v1`)
- `--comparison-path PATH`: Stage 3C `comparison.parquet` (`models/gradient_boosting/local/evaluation/g1_g4_v1/comparison.parquet`)
- `--omit-comparison`: Explicitly omit the E1 arm
- `--output-root PATH`: Override `local/` output directory

## Running Synthetic Tests

From `models/weather/experiments/opus_blends_v1/`:

```powershell
$env:PYTHONDONTWRITEBYTECODE="1"
python -B -m unittest discover -s tests -v
```

## Outputs (`local/<run-id>/`)

- `selection.json`: Early-window locked decisions written before late/full evaluation
- `grid.csv`: Early, late, and full-window metrics across the entire predeclared grid
- `locked_comparisons.csv`: Locked choices vs own reference, vs H4, and E1 vs Control C
- `daily_sensitivity.csv`: Per-date IST gains and leave-one-date-out range on Jan 8–15
- `slices.csv`: Disjoint subgroup slices reconciled to overall late absolute error
- `per_train.csv`: Per-train metrics, improved/tied/worse counts, worst regressions, and trains `12003`/`12004`
- `intervals.csv`: 1,000-draw whole-journey paired bootstrap 95% CIs
- `report.md`: Plain-English decision and evidence tables
- `input_audit.json`, `summary.json`, `manifest.json`: Full lineage, hashes, schema, verification, and timing
- `local/<run-id>_review.zip`: Compact diagnostic archive (source, tests, README, aggregate reports, and manifest only)
