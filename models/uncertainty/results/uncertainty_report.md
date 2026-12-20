# TransitQ · H6 arrival uncertainty

The nominal **80% arrival range covered 79.12%** of 798,640 evaluated station pairs. It averaged 59.53 minutes wide, compared with 76.89 minutes for the fixed Gaussian baseline. The empirical model underestimated deadline risk at every tested margin overall.

## Study design

We kept the [H4 point estimate](../../historical/results/validation_report.md) fixed and measured actual arrival delay minus predicted delay. U0 uses a zero-mean Gaussian error with a 30-minute standard deviation. U1 uses the observed distribution of errors in six scheduled travel duration groups. Its central 80% range adds the 10th and 90th percentiles to the predicted arrival time.

| January 2026, IST | Pairs | Journeys |
|---|---:|---:|
| Calibration, Jan 1–7 | 677,745 | 7,222 |
| Evaluation, Jan 8–15 | 798,640 | 8,274 |
| Excluded across the Jan 8 boundary | 42,402 | 206 |

The split kept journeys intact. H4_s1_k10 was selected using the broader January 1–15 validation period, so these results may be optimistic. Pairs within a journey are correlated. This is a pair-weighted validation study, with no independent test-set claim.

## Arrival ranges

Lower interval scores reward narrow ranges while penalizing misses. U1 improved the overall score at each level. U0 was closer to the nominal 90% coverage overall, but its coverage varied substantially with duration.

| Target | U0 coverage | U1 coverage | U0 score | U1 score |
|---|---:|---:|---:|---:|
| 50% | 70.49% | 47.88% | 76.00 | 67.24 |
| 80% | 85.67% | 79.12% | 128.06 | 102.41 |
| 90% | 90.08% | 89.60% | 174.97 | 129.74 |

![H4 residual spread grows with remaining scheduled duration](plots/residual_quantiles_by_duration.png)

![Additional diagnostic for 90% intervals by duration](plots/interval_coverage_and_score_90.png)

[Residual summaries](residual_summary.csv) · [Interval scores and coverage](interval_evaluation.csv)

## Fixed deadlines

For a deadline 30 minutes after the predicted arrival, U1 estimated a 10.49% chance of arriving late. The observed rate was 13.07%. For journeys with at least 480 scheduled minutes remaining, the gap at that margin reached 9.02 percentage points.

U1 improved the Brier score over U0 at 15, 30, 45, 60 and 90 minutes. It performed worse at zero minutes. The study evaluates hypothetical deadlines relative to H4. Actual missed connections also depend on the departing train and transfer time. The short calibration window and duration-only grouping limit how well these rates generalize.

![Predicted and observed deadline exceedances and Brier scores](plots/deadline_exceedance_calibration.png)

[Probability results](probability_evaluation.csv) · [Monte Carlo comparison](monte_carlo_comparison.csv)

The [backend implementation](../../../backend/app/h6_u1.py) counts calibration errors strictly greater than the available margin. The simulation comparison used 10,000 draws per group with seed 42 to check that calculation. It does not validate passenger outcomes.

Source experiment H6-v1, generated 19 December 2026. The original manifest digest matches the [exporter's expected input](../../../backend/scripts/export_h6.py). CSV line endings are normalized to LF. The model arrays and original machine-specific audit files remain local.
