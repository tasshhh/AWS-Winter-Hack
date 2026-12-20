# transitQ | Held-out winter evaluation

**An arrival prediction came within 15 minutes of the actual arrival 61.71% of the time, up from 52.19% when carrying the latest delay forward.** That is about 95 more predictions within 15 minutes per 1,000 observation–destination pairs. A single journey contributes multiple predictions.

From January 16 through February 3, 2026 (IST), the test covered **1,679,399 pairs from 17,020 journeys across 1,689 trains** in the Northern Railway, North Central Railway and Delhi NCR study area. This offline study used the frozen local serving artifacts. It measures prediction quality on a later winter period. It does not establish live AWS performance or passenger outcomes.

## How much closer were the arrival predictions?

M0 assumes the train keeps its last observed delay to the destination. H4 estimates how much of that delay it will gain or recover. Both methods used the same pairs.

| Measure | M0 carry-forward | H4 historical |
| --- | ---: | ---: |
| Mean absolute error, each pair weighted equally | 26.86 min | **19.70 min** |
| Mean absolute error, each journey weighted equally | 20.08 min | **15.56 min** |
| Mean signed error, actual minus predicted | +17.88 min | +2.54 min |
| Median absolute error | 14.00 min | 10.03 min |
| 90th percentile absolute error | 65.00 min | 48.12 min |
| 95th percentile absolute error | 95.00 min | 71.56 min |
| Absolute error at most 15 minutes | 52.19% | 61.71% |

The primary result was **7.16 minutes less mean absolute error** (95% confidence interval 6.73–7.59 minutes), a **26.66% reduction** (25.43–27.86%). Positive signed error means a train arrived later than predicted. Giving each journey the same weight reduces the influence of journeys that contribute many station pairs.

## How far ahead can passengers rely on the estimate?

H4 improved average error in all six duration groups. With eight hours or more remaining it saved 12.57 minutes of absolute error on average, yet the remaining error was still 48.13 minutes. H6 accounted for much of that uncertainty by widening its arrival range.

| Scheduled time left | Pairs | M0 MAE | H4 MAE | H6 coverage | Mean range width |
| --- | ---: | ---: | ---: | ---: | ---: |
| Under 30 min | 264,215 | 6.49 min | 4.70 min | 78.82% | 13.61 min |
| 30 to <60 min | 262,035 | 13.25 min | 8.78 min | 78.74% | 26.21 min |
| 1 to <2 h | 346,029 | 20.53 min | 13.40 min | 79.12% | 40.88 min |
| 2 to <4 h | 334,474 | 28.40 min | 19.85 min | 79.97% | 62.84 min |
| 4 to <8 h | 251,480 | 39.34 min | 30.30 min | 79.22% | 94.60 min |
| 8 h or more | 221,166 | 60.70 min | 48.13 min | 79.52% | 153.11 min |

H6 U1 adds the 10th and 90th percentiles of historical H4 errors for the duration group to the H4 ETA. The comparison method U0 assumes normally distributed errors with mean zero and standard deviation 30 minutes. Both keep the same ETA.

| Nominal 80% arrival range | Inside | Earlier than range | Later than range | Mean width |
| --- | ---: | ---: | ---: | ---: |
| H6 U1 | 79.25% | 10.44% | 10.31% | 61.50 min |
| Fixed Gaussian U0 | 86.03% | 5.52% | 8.45% | 76.89 min |

The empirical range was 15.40 minutes narrower on average and closer to 80% coverage. For the longest segments, the fixed range covered only 55.45% of arrivals. H6 covered 79.52% by widening the range to 153.11 minutes. Width is the full time between the two endpoints.

## What does deadline risk mean?

For an ETA of 17:30 and a cutoff of 18:00, a train arriving at 18:00 meets the deadline. An arrival at 18:01 exceeds it. We tested six such margins after the H4 ETA. Each probability is the historical fraction of errors strictly larger than the margin in the relevant duration group.

| Margin | U1 forecast | Observed | Gap in percentage points | U1 Brier | U0 Brier |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 min | 45.25% | 46.51% | -1.27 | 0.248936 | 0.250000 |
| 15 min | 19.02% | 19.90% | -0.87 | 0.151450 | 0.171383 |
| 30 min | 10.81% | 11.08% | -0.27 | 0.092304 | 0.100805 |
| 45 min | 6.78% | 6.96% | -0.19 | 0.060615 | 0.064788 |
| 60 min | 4.51% | 4.68% | -0.18 | 0.041949 | 0.045216 |
| 90 min | 2.44% | 2.38% | +0.06 | 0.022055 | 0.023697 |

Gap equals forecast minus observed frequency, calculated before rounding. Brier score averages the squared difference between a probability and the binary outcome. Lower is better. U1 scored lower at all six margins overall. The comparison is descriptive. No confidence interval was computed for the Brier differences.

**Why the overall average needs context.** At 30 minutes the overall gap was −0.27 percentage points. Across 221,166 pairs with at least eight hours remaining, the forecast was 23.34% against 25.73% observed, a gap of −2.39 points. U1 underestimated risk at every tested margin in this group. Near-target interval coverage can coexist with a biased estimate at a specific cutoff.

These are hypothetical deadlines. Measuring missed connections would require onward departures and passenger transfer outcomes. A passenger with a tight connection should allow extra time, especially early in a long trip.

## Where the models struggled

- **Severe delays.** Among 200,310 pairs whose actual destination delay reached 120 minutes, H4 MAE was 52.40 minutes and arrivals averaged 41.10 minutes later than predicted. We identified this subgroup after arrival. Its bias cannot directly supply a correction at prediction time.
- **Changes across days.** On January 24–27 the H4 improvement fell to roughly 14–18% and trains arrived earlier than predicted on average. On February 3 H4 performed worse by 26.61 minutes, but that date contained only 105 pairs from one journey.
- **Limited calibration history.** U1 pools one week of errors by scheduled duration. It gives the same deadline probability to trips in the same duration group at the same margin. The study does not isolate the cause of the long-trip gap.

We kept the four-day hackathon model frozen. A correction chosen after seeing this test would need a new evaluation period. A follow-up could compare rolling calibration windows and groups based on current delay, pooling sparse groups back into the duration averages. Select changes on earlier time windows, then check coverage, range width and Brier scores on a later untouched period, especially for trips over eight hours. The current evidence establishes no benefit for those proposed changes.

## How the evaluation was separated from development

| Stage | IST period | Pairs | Journeys | Purpose |
| --- | --- | ---: | ---: | --- |
| H4 training | December 2025 | 3,108,366 | 32,033 | Fit historical lookup tables |
| H4 validation | January 1–15, 2026 | 1,518,787 | 15,702 | Select H4_s1_k10 |
| H6 calibration | January 1–7 | 677,745 | 7,222 | Collect H4 errors |
| H6 validation | January 8–15 | 798,640 | 8,274 | Assess the empirical distribution |
| Joint test | January 16–February 3 | 1,679,399 | 17,020 | Evaluate the original frozen pair once |

The two H6 windows are subsets of H4 validation. They exclude journeys crossing their internal boundary. Do not add them to the split totals. The run checked test journeys against 47,735 development journeys, excluded boundary quarantine and recorded zero overlap. The later December 15–January 15 replay model was outside this evaluation.

H4 validation MAE fell from 28.25 to 19.74 minutes (30.15%). On test the baseline improved to 26.86 while H4 stayed close to 19.70, explaining the smaller relative gain. Earlier H6 validation coverage was 79.12% with a mean width of 59.53 minutes. H4 selection overlapped that earlier study. Use the later test numbers for the headline.

### Statistical and integrity checks

1. The evaluator checked artifact identities, reproduced validation and generated predictions from prediction-time context before joining outcomes by unique sample ID. It checked chronology and recorded zero substitutions of M0 for H4.
2. The primary estimate averages absolute errors over pairs. For each of 2,000 paired bootstrap replicates, the evaluator sampled 17,020 journeys with replacement and carried all their pairs into both models. It recomputed the relative gain using each replicate’s M0 error. Intervals use the 2.5th and 97.5th percentiles with linear interpolation, PCG64 seed 42. Journeys on the same train or date may share disruptions.
3. The run log records 74 DuckDB checks on saved scores and 19 post-run file checks. Repository and local records cannot rule out unlogged activity elsewhere. The V2.2 test has been used. Reserve fresh data for future model selection claims.

## Verify the published tables

From the repository root, run `python docs/evaluation/v2.2/verify.py` with Python 3.9 or later. It uses the standard library and the included aggregate files only. It verifies checksums after normalizing Windows line endings, recomputes gains, reconciles duration and daily totals, checks interval tails and reconstructs Brier scores from bucket frequencies. The aggregate files cannot reproduce per-journey resampling or prove the absence of leakage.

[Point metrics](point_metrics.csv) · [Arrival intervals](uncertainty_intervals.csv) · [Deadline probabilities](uncertainty_exceedance.csv) · [Bootstrap summary](bootstrap_summary.json) · [Checksums](SHA256SUMS)

### Run identity

- Run `official_20261220T222002Z` on repository base [e1d6229](https://github.com/tasshhh/AWS-Winter-Hack/tree/e1d62298a0fd426e38a52f3f7d2a37790409e0b9). The local evaluator was untracked at run time.
- Review archive SHA-256 `588920fd93d9ef05c5d243ab74f8c9671a627e48c13d74f8029a7aeb3200d200`.
- H4 SQLite SHA-256 `df9dd2f3f712243752e7ee295acec4909161be3c49659389fb88d57a0078c96a`.
- H4 manifest SHA-256 `fe262467bc763770b7e58019a7baf91f545353b569346d51021af1b66d170428`.
- H6 U1 binary SHA-256 `209605489a5a5596bc34d10304685122f52e82dca3707208656208a17dcb2390`.
