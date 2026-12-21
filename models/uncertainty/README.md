# Fog Mode — H6 Preliminary Uncertainty Experiment (`models/uncertainty/`)

[Read the H6 validation results and limitations](results/uncertainty_report.md)

Lightweight, reusable uncertainty calibration and evaluation module comparing Fog Mode's provisional fixed Gaussian uncertainty baseline (**U0**: `Residual ~ Normal(0, 30 min)`) against duration-conditioned empirical residual distributions (**U1**) built from historical `H4_s1_k10` validation errors.

This module is **read-only** with respect to all existing models, datasets, and evaluation artifacts, **never modifies H4's point predictions**, and **never accesses `test` or `boundary_quarantine` splits**.

---

## 1. Directory Layout

```text
models/uncertainty/
├── .gitignore              # Keeps local/ outputs, .npz residual arrays, and .zip bundles out of git
├── __init__.py             # Public reusable API exports
├── README.md               # This file (reproduction commands & design notes)
├── config.py               # Frozen H6 contract constants, SHA-256 hashes, bucket edges, thresholds
├── bucketing.py            # Duration bucketing aligned with Stage 3B bucket_config.json (bisect_right)
├── inputs.py               # Stage A: SHA-256 audit, exact int64 sample_id joins, temporal split
├── models.py               # Stage B: U0 GaussianBaselineModel & U1 EmpiricalDurationModel
├── evaluation.py           # Stage C: intervals, interval scores, deadline probabilities, Brier, Monte Carlo
├── reporting.py            # Diagnostic plots, markdown report, manifest.json, compact review ZIP
├── run.py                  # CLI entry point
├── tests/
│   ├── __init__.py
│   └── test_uncertainty.py # Deterministic synthetic tests (unittest compatible)
└── local/                  # Gitignored runtime outputs
    ├── h6_v1/              # Audit JSON, CSVs, plots, report, manifest, and local calibrated U1 .npz
    └── h6_uncertainty_results_v1.zip
```

---

## 2. Method Summary

- **Residual sign convention:** `residual = actual_delay_min - predicted_delay_min` (positive = train arrived later than predicted).
- **Chronological split (journey-intact, cutoff `2026-01-08 00:00:00 IST`):**
  - **Calibration (Jan 1–7 IST):** journeys with `max(destination_reported_at_ist) < cutoff`.
  - **Evaluation (Jan 8–15 IST):** journeys with `min(prediction_timestamp_ist) >= cutoff`.
  - **Excluded:** boundary-crossing journeys.
- **U0 (reference):** Fixed `Normal(mean=0, std=30 min)` applied identically to all predictions.
- **U1 (empirical):** Calibrated strictly on calibration residuals grouped by `scheduled_segment_duration_min` using Stage 3B's six lower-inclusive duration buckets (`[0,30)`, `[30,60)`, `[60,120)`, `[120,240)`, `[240,480)`, `[480,+inf)`).
  - **Pre-specified minimum support rule:** A bucket uses its own empirical calibration distribution iff it has at least `100` calibration pairs **and** at least `20` distinct calibration journeys; otherwise it falls back to pooled calibration residuals.
  - **Unmodified point predictions:** `Estimated delay quantile = predicted_delay + residual_quantile`.
  - **Exact empirical exceedance:** `P(residual > M)` computed directly via `np.searchsorted` on sorted calibration residuals.
- **Weather-model (`H5-A`/`H5-B`) recalibration compatibility (not deployed):** `EmpiricalDurationModel.fit(...)`, `load_calibrated_u1(...)`, `prediction_intervals(...)`, `deadline_exceedance_prob(...)`, and `sample_residuals(...)` are point-model agnostic and could be recalibrated offline on residuals from the weather-adjusted `H5-A`/`H5-B` research family (`models/weather/h5/`, distinct from Stage 3B's deferred journey-balanced `H5` idea). Recalibration compatibility is a code capability only; H5 is not deployed in the serving backend, and H6 U1 serves calibrated `H4_s1_k10` residuals when enabled.

---

## 3. Exact Reproduction Commands (Windows PowerShell)

Run from the repository root:

### 3.1 Run deterministic synthetic unit tests

```powershell
py -3 -m unittest discover -s models\uncertainty\tests -v
```

### 3.2 Run the full H6 local experiment and build the compact results ZIP

```powershell
py -3 -m models.uncertainty.run
```

Optional CLI flags (all have verified production defaults):

```powershell
py -3 -m models.uncertainty.run `
  --comparison-parquet models\gradient_boosting\local\evaluation\g1_g4_v1\comparison.parquet `
  --prediction-column H4_s1_k10_predicted_delay_min `
  --h4-manifest models\historical\artifacts\v1\manifest.json `
  --output-dir models\uncertainty\local\h6_v1 `
  --bundle-zip models\uncertainty\local\h6_uncertainty_results_v1.zip `
  --mc-simulations 10000 `
  --mc-seed 42
```

---

## 4. Reusable Python API Example

```python
from models.uncertainty import load_calibrated_u1

u1 = load_calibrated_u1("models/uncertainty/local/h6_v1/calibrated_u1")

# Central 80% prediction interval around H4 (or future recalibrated H5) point predictions
lo, hi = u1.prediction_intervals(
    predicted_delay_min=[12.0, 45.0],
    scheduled_durations_min=[25.0, 300.0],
    lower_q=0.10,
    upper_q=0.90,
)

# Exact empirical probability that residual exceeds a 30-minute margin
p_exceed = u1.deadline_exceedance_prob(
    margin_min=30.0,
    scheduled_durations_min=[25.0, 300.0],
)

# Monte Carlo residual draws for a 300-minute segment
draws = u1.sample_residuals(n_simulations=10_000, duration_min=300.0, seed=42)
```

---

## 5. Review Bundle Contents

The compact ZIP (`models/uncertainty/local/h6_uncertainty_results_v1.zip`) contains only lightweight review files (no large `.npz` residual arrays and no source `.parquet` datasets):

- `README.md`
- `input_audit.json`
- `residual_summary.csv`
- `interval_evaluation.csv`
- `probability_evaluation.csv`
- `monte_carlo_comparison.csv`
- `uncertainty_report.md`
- `manifest.json`
- `plots/residual_quantiles_by_duration.png`
- `plots/interval_coverage_and_score_90.png`
- `plots/deadline_exceedance_calibration.png`
