# transitQ prediction models

A passenger needs to know when the train will reach a particular station and how much time remains for a transfer. The backend first estimates arrival, then evaluates the passenger’s deadline if one was entered.

## Follow a prediction

| Component | Role | Evidence |
| --- | --- | --- |
| M0 | Carries the last observed delay forward. This is also the reference for validation. | [Baseline report](baseline/REPORT.md) |
| H4 | Estimates how delay changes before a downstream stop. In `live_ml` mode with a verified model, the backend checks verified station pairs in `ml_pairs.json` first and can also attempt H4 on intermediate `ml` or `baseline_only` stops past the origin when the train type is known in `model_metadata.json` and both stations are in `NR` or `NCR`. Terminals use carry-forward projection where supported, and missing artifacts fall back to carry-forward. Connecting-train support is checked separately. | [Selected configuration](historical/results/selected_config.json) · [Backend engine](../backend/app/engine.py) · [SQLite parity](../experiments/h4_sqlite_equivalence/outputs/equivalence_report.md) |
| H6 U1 | Uses historical H4 errors grouped by scheduled travel duration to estimate a range and the chance of arriving after a fixed cutoff. | [Validation and limitations](uncertainty/results/uncertainty_report.md) · [Serving code](../backend/app/h6_u1.py) |

## How much did H4 help?

On the [V2.2 held-out test](../docs/evaluation/v2.2/README.md) (`1,679,399` pairs, `17,020` journeys, `1,689` trains, January 16–February 3, 2026 IST), H4 reduced pair-weighted mean absolute error from **26.86 to 19.70 minutes** (**26.66% reduction**, 95% journey-clustered CI 25.43–27.86%; 7.16 min gain, CI 6.73–7.59 min). Giving each of the 17,020 journeys equal weight reduced error from 20.08 to **15.56 minutes**. At eight hours or more remaining (`221,166` held-out pairs), H4 MAE was **48.13 minutes** (vs. 60.70 min for M0), compared with 4.70 minutes under 30 minutes remaining. We evaluated the original frozen H4 and U1 once; future model changes need a fresh evaluation period.

### Earlier model selection (validation split)

The [historical validation study](historical/results/validation_report.md) trained on `3,108,366` December 2025 pairs (`32,033` journeys) and selected `H4_s1_k10` from 33 configurations on `1,518,787` validation pairs from `15,702` journeys (`January 1–15, 2026 IST`). Pair-weighted mean absolute error fell from 28.25 to **19.74 minutes** (**30.15% reduction**). Giving each journey equal weight yields 15.87 minutes for H4 (vs. 21.37 min for M0). These are validation results; longer journeys can contribute more pairs.

| Remaining scheduled duration | Validation pairs | M0 mean absolute error | H4 mean absolute error | H4 90th-percentile error |
| --- | ---: | ---: | ---: | ---: |
| Under 30 minutes | 247,182 | 6.54 min | 4.66 min | 10.95 min |
| At least 8 hours | 186,826 | 66.81 min | 49.28 min | 112.17 min |

Even with the improvement (17.53 min average gain on validation; 12.57 min on held-out test at eight hours or more remaining), long journeys still have substantial error (`49.28` min validation MAE / `112.17` min p90 AE; `48.13` min held-out MAE). That horizon-dependent error is why transitQ shows an arrival range alongside the predicted arrival and lets passengers check refreshed reports as the train progresses. Because shorter and longer horizon bins contain different observations, comparing them does not prove that refreshing the same journey improves accuracy or prevents missed connections. [Compare all validation duration groups](historical/results/subgroup_metrics.csv) · [Held-out duration breakdown](../docs/evaluation/v2.2/README.md).

## What the range means

H6 uses the 10th and 90th percentiles of historical errors. Keep the held-out test and earlier validation results distinct:

- **Held-out test (January 16–February 3, 2026 IST):** H6’s nominal 80% interval covered **79.25%** of arrivals with a mean width of **61.50 minutes** (vs. 86.03% and 76.89 minutes for fixed Gaussian U0). At a 30-minute margin, predicted risk was **10.81%** against **11.08%** observed (**−0.27** percentage-point gap overall; **−2.39** points at eight hours or more remaining, 23.34% vs. 25.73%). Overall, H6 underestimated risk at five of the six pooled margins (`0`, `15`, `30`, `45`, `60` min), slightly overestimated at `90` min (`+0.06` percentage points), underestimated at all six margins for segments of eight hours or more, and achieved lower overall Brier scores than U0 at all six held-out margins. See [docs/evaluation/v2.2/README.md](../docs/evaluation/v2.2/README.md).
- **Earlier validation study (January 8–15, 2026 IST; calibrated January 1–7):** The nominal 80% interval covered 79.12% of the `798,640` evaluation pairs (`8,274` journeys, mean width 59.53 minutes). At a 30-minute margin, estimated late arrival averaged 10.49% against an observed 13.07% (a 2.58 percentage-point gap, rising to 9.02 points at eight hours or more). In that validation study, all six pooled U1 rows in [probability_evaluation.csv](uncertainty/results/probability_evaluation.csv) underestimated late arrival, U1 had a worse Brier score than U0 at zero slack, and H4 selection overlapped the evaluation period.

Both studies assessed hypothetical fixed deadlines rather than observed passenger transfers. For a connection, subtract the transfer buffer from the departure used in the assessment. For an appointment, subtract travel time from the appointment time. Changing priority can change the alert tier while the probability remains the same. The [frontend guide](../frontend/README.md) explains which modes display simulated or empirical risk.

## Research and reproduction

- Investigated model families include [gradient boosting](gradient_boosting/evaluation/README.md) (`G1`–`G5`), [ensemble experiments](ensemble/README.md) (`H4 + G1 + G4`), [weather-adjusted lookup models](weather/h5/evaluation/README.md) (`H5-A`/`H5-B`), and the weather diagnostics ([Weather residual diagnostic](weather/experiments/neon_residuals_v1/README.md) and [Weather blend comparison](weather/experiments/opus_blends_v1/README.md)). Current OpenWeather conditions at stations ahead are displayed separately from the eight H4 inputs.
- The archived Dec 15 – Jan 15 replay separates [cohorts](experiments/h4_dec15_jan15_v1/A/README.md), [fitting](experiments/h4_dec15_jan15_v1/B/README.md), [residuals](experiments/h4_dec15_jan15_v1/C/README.md) and [calibration](experiments/h4_dec15_jan15_v1/D/README.md). Keep its results separate from the original H4 and U1 estimates.
- See the [research history guide](../docs/research-history.md) for frozen or checksum-pinned studies and terminology notes (including the two meanings of `H5`). See the [research archive guide](../docs/data.md) before rebuilding datasets. For offline checks or private artifact acceptance, follow the [test instructions](../docs/testing.md). The standalone demo runs without these assets.
