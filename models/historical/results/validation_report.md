# Fog Mode • Stage 3B Historical Correction Validation Report

**RUN MODE: V2.2 VALIDATION SPLIT (EXPLORATORY VALIDATION SELECTION — TEST UNTOUCHED)**

- **Contract version:** `3B-v1`
- **Release:** `V2.2`
- **Model manifest SHA-256:** `fe262467bc763770b7e58019a7baf91f545353b569346d51021af1b66d170428`
- **Validation rows / journeys:** `1,518,787` / `15,702`
- **Configurations evaluated:** `33` (frozen 33-config grid)
- **Error sign convention:** `e = target_arrival_delay_min - predicted_delay_min` (positive bias = arrived later than predicted; negative bias = arrived earlier than predicted)

---

## 1. Default Comparison (M0 and H1–H4 at `min_support=3`, `k=10`)

| Variant | Rank | MAE (m) | Gain (m) | Gain % | Bias (m) | RMSE (m) | Med AE | p90 AE | p95 AE | <=5m | <=10m | <=15m | Journey MAE | Fallback |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M0 | 33 | 28.2535 | 0.0000 | +0.00% | 19.6171 | 48.1260 | 15.00 | 69.00 | 102.00 | 26.04% | 40.60% | 51.13% | 21.3673 | 100.00% |
| H1 | 21 | 20.6163 | 7.6372 | +27.03% | 4.7755 | 36.5804 | 10.00 | 51.00 | 76.00 | 33.90% | 50.34% | 61.51% | 16.6921 | 2.92% |
| H2 | 30 | 22.2018 | 6.0517 | +21.42% | 7.1045 | 40.0084 | 10.50 | 55.00 | 84.00 | 33.42% | 49.57% | 60.41% | 17.7316 | 19.44% |
| H3 | 25 | 20.8609 | 7.3926 | +26.17% | 3.4651 | 37.4273 | 10.00 | 52.00 | 78.00 | 34.29% | 50.71% | 61.69% | 16.7824 | 0.00% |
| H4 | 2 | 19.7876 | 8.4660 | +29.96% | 4.5149 | 35.2649 | 9.79 | 48.74 | 72.69 | 32.94% | 50.60% | 62.23% | 15.9173 | 0.00% |

---

## 2. Tuned Comparison (Best Configuration per Variant & Overall Winner)

*All validation-selected results are exploratory estimates on validation only; do not extrapolate as test performance.*

| Variant | Best Config | min_support | k | Overall Rank | MAE (m) | Gain (m) | Gain % | Bias (m) | p90 AE | Journey MAE | Fallback |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M0 | M0 | 3 | 10.0 | 33 | 28.2535 | 0.0000 | +0.00% | 19.6171 | 69.00 | 21.3673 | 100.00% |
| H1 | H1_s1_k10 | 1 | 10.0 | 19 | 20.5864 | 7.6671 | +27.14% | 4.6558 | 51.00 | 16.6734 | 2.49% |
| H2 | H2_s1_k10 | 1 | 10.0 | 29 | 22.1542 | 6.0993 | +21.59% | 3.2165 | 55.00 | 17.7452 | 7.19% |
| H3 | H3_s10_k10 | 10 | 10.0 | 17 | 20.5377 | 7.7158 | +27.31% | 4.6896 | 51.00 | 16.6553 | 0.00% |
| H4 | H4_s1_k10 | 1 | 10.0 | 1 | 19.7352 | 8.5183 | +30.15% | 4.2649 | 48.64 | 15.8686 | 0.00% |

**Overall validation winner:** `H4_s1_k10` (variant=`H4`, `min_support=1`, `k=10.0`, MAE=`19.7352` min, gain vs M0=`8.5183` min / `+30.15%`).

---

## 3. Research Questions & Diagnostic Breakdowns

### 3.1 By Delay Bucket (`H4_s1_k10`)

| Bin | Rows | Journeys | MAE | M0 MAE | Gain | Bias | p90 AE | Fallback |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0:<0 (early) | 92,580 | 4,787 | 22.153 | 37.779 | 15.626 | 7.917 | 54.05 | 0.00% |
| 1:[0, 15) | 438,791 | 9,626 | 16.889 | 24.583 | 7.694 | 5.167 | 40.86 | 0.00% |
| 2:[15, 30) | 296,381 | 8,410 | 17.471 | 24.314 | 6.843 | 3.987 | 42.32 | 0.00% |
| 3:[30, 60) | 316,439 | 7,656 | 19.050 | 26.493 | 7.443 | 3.642 | 46.40 | 0.00% |
| 4:[60, 120) | 238,857 | 4,806 | 21.459 | 30.083 | 8.624 | 2.901 | 53.26 | 0.00% |
| 5:[120, 240) | 103,342 | 1,992 | 29.742 | 40.559 | 10.817 | 2.770 | 72.90 | 0.00% |
| 6:>=240 | 32,397 | 629 | 34.161 | 51.249 | 17.088 | 5.059 | 84.23 | 0.00% |

### 3.2 By Scheduled Duration Bucket (`H4_s1_k10`)

| Bin | Rows | Journeys | MAE | M0 MAE | Gain | Bias | p90 AE | Fallback |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0:<30 | 247,182 | 12,395 | 4.656 | 6.537 | 1.881 | 1.718 | 10.95 | 0.00% |
| 1:[30, 60) | 243,405 | 13,247 | 8.784 | 13.517 | 4.733 | 2.355 | 19.68 | 0.00% |
| 2:[60, 120) | 319,147 | 13,206 | 13.530 | 21.191 | 7.661 | 2.765 | 29.68 | 0.00% |
| 3:[120, 240) | 301,792 | 11,070 | 20.462 | 30.426 | 9.964 | 3.977 | 44.74 | 0.00% |
| 4:[240, 480) | 220,435 | 6,267 | 31.685 | 43.453 | 11.768 | 7.450 | 71.13 | 0.00% |
| 5:>=480 | 186,826 | 2,911 | 49.280 | 66.806 | 17.525 | 9.391 | 112.17 | 0.00% |

### 3.3 By L1 Journey Support Bin (`H4_s1_k10`)

| Bin | Rows | Journeys | MAE | M0 MAE | Gain | Bias | p90 AE | Fallback |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 109,159 | 3,982 | 25.627 | 33.371 | 7.743 | 8.573 | 63.00 | 0.00% |
| 1-2 | 186,104 | 7,119 | 25.907 | 34.561 | 8.654 | 3.609 | 63.02 | 0.00% |
| 3-5 | 288,129 | 9,672 | 22.932 | 32.174 | 9.242 | 3.864 | 56.42 | 0.00% |
| 6-10 | 431,059 | 10,403 | 18.633 | 27.276 | 8.643 | 4.101 | 45.18 | 0.00% |
| 11-20 | 410,418 | 8,859 | 15.466 | 23.486 | 8.020 | 3.829 | 37.51 | 0.00% |
| 21+ | 93,918 | 3,301 | 14.565 | 23.099 | 8.534 | 4.441 | 34.06 | 0.00% |

### 3.4 Mutually Exclusive First Eligible Level at `min_support=3` (H3 vs H4 on identical subsets)

| First Eligible (s=3) | Rows | Journeys | M0 MAE | H3 (s=3) MAE | H4 (s=3,k=10) MAE | H4 Gain over H3 |
| --- | --- | --- | --- | --- | --- | --- |
| L1 | 1,223,524 | 13,991 | 26.838 | 19.325 | 18.271 | 1.055 |
| L2 | 250,942 | 7,830 | 34.597 | 27.574 | 26.330 | 1.244 |
| L3 | 19,450 | 687 | 27.714 | 23.061 | 21.802 | 1.259 |
| L4 | 24,806 | 592 | 34.243 | 26.927 | 26.799 | 0.128 |
| L5 | 65 | 12 | 67.862 | 35.862 | 35.929 | -0.068 |
| baseline | 0 | 0 | undefined | undefined | undefined | undefined |

### 3.5 By Train Type (`H4_s1_k10`)

| Bin | Rows | Journeys | MAE | M0 MAE | Gain | Bias | p90 AE | Fallback |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DRNT | 59 | 25 | 48.157 | 86.915 | 38.758 | 13.871 | 115.06 | 0.00% |
| EMU | 437,569 | 4,297 | 11.616 | 19.350 | 7.734 | 2.109 | 28.05 | 0.00% |
| GBR | 1,664 | 98 | 25.288 | 43.505 | 18.217 | -3.765 | 62.67 | 0.00% |
| JSH | 10,606 | 208 | 10.195 | 13.342 | 3.146 | 1.700 | 23.60 | 0.00% |
| MEX | 680,903 | 4,904 | 25.687 | 34.810 | 9.123 | 4.774 | 63.26 | 0.00% |
| PAS | 247,939 | 2,327 | 13.142 | 18.784 | 5.642 | 3.307 | 33.56 | 0.00% |
| RAJ | 526 | 276 | 28.522 | 35.992 | 7.470 | 13.212 | 79.42 | 0.00% |
| SHT | 3,288 | 329 | 10.313 | 13.589 | 3.276 | 4.165 | 25.41 | 0.00% |
| SUB | 8,648 | 46 | 19.405 | 29.716 | 10.312 | 7.919 | 44.58 | 0.00% |
| SUF | 126,565 | 3,142 | 29.474 | 43.473 | 13.999 | 10.862 | 75.81 | 0.00% |
| TOD | 1,020 | 50 | 40.933 | 42.009 | 1.075 | 7.587 | 93.76 | 0.00% |

### 3.6 Reference Service `12004` (`H4_s1_k10`)

| Bin | Rows | Journeys | MAE | M0 MAE | Gain | Bias | p90 AE | Fallback |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 12004 | 315 | 15 | 20.207 | 27.308 | 7.101 | 10.475 | 56.16 | 0.00% |
| other_trains | 1,518,472 | 15,687 | 19.735 | 28.254 | 8.519 | 4.264 | 48.64 | 0.00% |

---

## 4. Paired Journey-Clustered 95% Validation Bootstrap Interval

- **Compared candidate:** `H4_s1_k10` vs `M0`
- **Point MAE gain (`MAE(M0) - MAE(candidate)`):** `8.5183` min
- **95% percentile CI (2.5%, 97.5%):** `[8.1131, 8.9348]` min
- **Resampling design:** `1,000` replicates, seed `42`, resampling `15,702` whole journeys (`1,518,787` rows).
- **Caveat:** Accounts for within-journey correlation only. Because the candidate was selected on this same validation split, the interval is exploratory and can be optimistic.

---

## 5. Worst Subgroup Regressions

No subgroup regressions (`gain_vs_m0_min < 0`) observed across the evaluated aggregate slices for `H4_s1_k10`.

---

## 6. Baseline Parity & Support Cross-Check

- **Stage 3A raw prediction parity status:** `not_available`
- **Stage 3A summary CSV parity status:** `exact_match` (checked=`True`)
  - No Stage 3A per-sample raw prediction file exists in modelling/stage3a_baseline/ (Stage 3A stores aggregated CSV reports only).
  - Direct sign parity: both Stage 3A and Stage 3B define signed error as actual_delay_min - predicted_delay_min (positive bias = arrived later than predicted).

| Metric | Eval M0 | Stage 3A (val) | Abs Diff |
| --- | --- | --- | --- |
| n_samples | 1,518,787 | 1,518,787 | — |
| n_journeys | 15,702 | 15,702 | — |
| mae_min | 28.253510 | 28.253510 | 0.00000000 |
| rmse_min | 48.125961 | 48.125961 | 0.00000000 |
| bias_min | 19.617079 | 19.617079 | 0.00000000 |
| median_ae_min | 15.000000 | 15.000000 | 0.00000000 |
| p90_ae_min | 69.000000 | 69.000000 | 0.00000000 |
| p95_ae_min | 102.000000 | 102.000000 | 0.00000000 |
| within_5_min | 0.260432 | 0.260432 | 0.00000000 |
| within_10_min | 0.405987 | 0.405987 | 0.00000000 |
| within_15_min | 0.511345 | 0.511345 | 0.00000000 |

- **`validation_support.parquet` cross-check:** `exact_match` (checked=`True`, required=`True`, levels_compared=`['L1', 'L2', 'L3', 'L4', 'L5']`, path=`models\historical\data\support\validation_support.parquet`)

---

## 7. Practical Recommendation & Limitations

- **Recommendation:** Candidate `H4_s1_k10` improves validation pair MAE over `M0` by `8.5183` min (`+30.15%`) with 95% journey-clustered CI `[8.1131, 8.9348]` min. Treat this as an exploratory validation selection pending a single untouched test-split evaluation.
- **Limitations:**
  - Validation selection and interval estimation use the same validation split (`Jan 1–15, 2026 IST`), so selected gains may be optimistically biased.
  - No weather, live congestion, timetable change detection, or real-time publication latency adjustments are included in Stage 3B.
  - Bucket boundaries remain fixed per contract `3B-v1`; journey-balanced `H5` statistics are deferred.
  - Test split and `boundary_quarantine` were strictly excluded and remain untouched.
