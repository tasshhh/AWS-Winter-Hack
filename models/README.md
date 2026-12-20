# transitQ prediction models

A passenger needs to know when the train will reach a particular station and how much time remains for a transfer. The backend first estimates arrival, then evaluates the passenger’s deadline if one was entered.

## Follow a prediction

| Component | Role | Evidence |
| --- | --- | --- |
| M0 | Carries the last observed delay forward. This is also the reference for validation. | [Baseline report](baseline/REPORT.md) |
| H4 | Estimates how delay changes before a downstream stop. The backend uses verified station pairs and the packaged model when available. | [Selected configuration](historical/results/selected_config.json) · [Backend engine](../backend/app/engine.py) · [SQLite parity](../experiments/h4_sqlite_equivalence/outputs/equivalence_report.md) |
| H6 U1 | Uses historical H4 errors grouped by scheduled travel duration to estimate a range and the chance of arriving after a fixed cutoff. | [Validation and limitations](uncertainty/results/uncertainty_report.md) · [Serving code](../backend/app/h6_u1.py) |

## How much did H4 help?

On the [V2.2 held-out test](../docs/evaluation/v2.2/README.md), H4 reduced pair-weighted mean absolute error from **26.86 to 19.70 minutes** (26.66%). Giving each of the 17,020 journeys equal weight reduced error from 20.08 to 15.56 minutes. We evaluated the original frozen H4 and U1 once. Future model changes need a fresh evaluation period.

### Earlier model selection

The [historical validation study](historical/results/validation_report.md) selected `H4_s1_k10` from 33 configurations. On 1,518,787 station pairs from 15,702 journeys, pair-weighted mean absolute error fell from 28.25 to **19.74 minutes** (30.15%). Giving each journey equal weight yields 15.87 minutes for H4. These are validation results. Longer journeys can contribute more pairs.

| Remaining scheduled duration | Validation pairs | M0 mean absolute error | H4 mean absolute error |
| --- | ---: | ---: | ---: |
| Under 30 minutes | 247,182 | 6.54 min | 4.66 min |
| At least 8 hours | 186,826 | 66.81 min | 49.28 min |

Even with the improvement, long journeys still have substantial error. [Compare all duration groups](historical/results/subgroup_metrics.csv).

## What the range means

H6 uses the 10th and 90th percentiles of historical errors. On the held-out test, its nominal 80% interval covered 79.25% of arrivals. H6 underestimated deadline risk at all six margins for segments with eight or more scheduled hours remaining.

In the earlier January 8–15 validation study, the interval covered 79.12% of the evaluation pairs. At a 30-minute margin, estimated late arrival averaged 10.49% against an observed 13.07%. The study assessed hypothetical deadlines rather than observed passenger transfers. H4 selection overlapped the evaluation period.

For a connection, subtract the transfer buffer from the departure used in the assessment. For an appointment, subtract travel time from the appointment time. Changing priority can change the alert tier while the probability remains the same. The [frontend guide](../frontend/README.md) explains which modes display simulated or empirical risk.

## Research and reproduction

- Compare [gradient boosting](gradient_boosting/evaluation/README.md), [ensemble experiments](ensemble/README.md) and [weather features](weather/h5/evaluation/README.md). Current conditions at stations ahead are displayed separately from the eight H4 inputs.
- The later replay separates [cohorts](experiments/h4_dec15_jan15_v1/A/README.md), [fits](experiments/h4_dec15_jan15_v1/B/README.md), [residuals](experiments/h4_dec15_jan15_v1/C/README.md) and [calibration](experiments/h4_dec15_jan15_v1/D/README.md). Keep its results separate from the original H4 and U1 estimates.
- See the [research archive guide](../docs/data.md) before rebuilding datasets. For offline checks or private artifact acceptance, follow the [test instructions](../docs/testing.md). The standalone demo runs without these assets.
