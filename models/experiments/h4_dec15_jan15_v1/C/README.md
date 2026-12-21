# Stage C — Honest H4 Replay Residuals (`h4_dec15_jan15_v1`)

> **Archived study.** Isolated Stage C (residuals) implementation under `models/experiments/h4_dec15_jan15_v1/C/`; see [models/README.md](../../../README.md) and [docs/research-history.md](../../../../docs/research-history.md).

## Responsibilities

- Verify upstream readiness markers `../A/local/COHORTS.ready.json` and `../B/local/REPLAY.ready.json` (status `PASS` and exact SHA-256 of every referenced artifact).
- Score only `F1score` and `F2score` using the matched approved historical H4 model (`variant="H4"`, `min_support=1`, `k=10.0`). Never use `FINAL`, never switch predictors mid-fold, never substitute `comparison.parquet` for fresh `F2` output.
- Enforce per-fold sample/journey disjointness, chronological causality (`max(fit_reported_at) < fold_start <= min(score_trigger_at)`), strict feature allowlist (zero target leakage), post-prediction 1:1 target join on `int64 sample_id`, float64 unrounded signed residuals (`actual_delay_min - predicted_delay_min`), and canonical internal fallback integrity.
- Verify `F1` parity against `comparison.parquet` (`46c156b77fe237664641aed6a6b3bd8ac0e0599708d6bfd92d1c2fa81843c800`) within `1e-6` min.
- Score original December H4 and M0 carry-forward on identical `F2` features into a separate file (`local/f2_reference_predictions.parquet`), never pooled with replay errors in `local/oof.parquet`.
- Report exploratory paired MAE, bias, RMSE, P90/P95 AE, fallback, journey-equal MAE, by IST date and duration bucket (including `>=480`).
- Publish `local/RESIDUALS.ready.json` last after atomic staging and validation so Stage B (`FINAL` fit) and Stage D (H6 calibration) can verify residual completion before running.

## Commands (run from repository root)

### Synthetic & invariant test suite

```powershell
py -m unittest discover -s models/experiments/h4_dec15_jan15_v1/C/tests -v
```

### Check upstream readiness

```powershell
py -m models.experiments.h4_dec15_jan15_v1.C.run --check-only
```

### Execute Stage C real replay run (after COHORTS and REPLAY pass)

```powershell
py -m models.experiments.h4_dec15_jan15_v1.C.run
```
