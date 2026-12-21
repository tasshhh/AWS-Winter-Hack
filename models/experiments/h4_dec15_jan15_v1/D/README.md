# Stage D — H6 Calibration and Independent Release Audit (`h4_dec15_jan15_v1`)

> **Archived study.** Isolated Stage D (calibration and audit) implementation under `models/experiments/h4_dec15_jan15_v1/D/`; see [models/README.md](../../../README.md) and [docs/research-history.md](../../../../docs/research-history.md).

All generated outputs are written under `D/local/` (gitignored via `D/.gitignore`).
No original repository files, production H4/H6 artifacts, or forbidden V2.2 partitions (`test`, `boundary_quarantine`) are ever modified or accessed.

## Modules

- `config.py` — Frozen constants, IST window bounds, bucket edges, 11-margin grid `[-90, -60, -30, -15, -5, 0, 15, 30, 45, 60, 90]`, original H4/H6 SHA-256 digests, and isolated path layout.
- `u1_model.py` — `GaussianBaselineU0` (`Normal(0, 30)`), `DurationEmpiricalU1` (6 duration buckets, `>=100` pairs AND `>=20` journeys rule with pooled fallback, linear quantiles, exact `searchsorted(..., side='right')` exceedance, sorted float64 arrays, SHA-256 array/file checksums, strict `IdentityBinding`, atomic staged save/load).
- `metrics.py` — Pair-weighted and journey-equal interval metrics (coverage, width, lower/upper tail misses, Winkler/Gneiting-Raftery interval score), exceedance metrics (Brier, observed frequency, predicted-minus-observed gap), breakdowns overall / duration / IST day / current delay bucket, and long-segment underprediction flagging.
- `audit.py` — Forbidden-path guard, original artifact pre/post hash verification, upstream `*.ready.json` PASS + recursive digest verification, stage-specific H4 identity checks, fold chronology / zero-overlap / residual recomputation audits, and fixed-seed canonical `HistoricalPredictor` (`H4_s1_k10`) spot-checking.
- `reporting.py` — Separate verdicts (`data_integrity`, `empirical_calibration`, `deployment_readiness`), Markdown audit report, frozen proposed official test protocol (requiring separate authorization), atomic JSON/text publishing, and compact diagnostic archive builder.
- `run_audit.py` — CLI entry point (`--mode check`, `--mode run`, `--mode package-code`).
- `tests/test_agent_d.py` — Comprehensive deterministic synthetic unit and end-to-end tests (filename preserved as a historical test identifier).

## Commands (from repository root)

Run synthetic unit and integration tests:

```powershell
py -3.14 -m unittest discover -s models/experiments/h4_dec15_jan15_v1/D/tests -v
```

Check whether upstream A, B, and C PASS readiness markers exist with matching digests:

```powershell
py -3.14 -m models.experiments.h4_dec15_jan15_v1.D.run_audit --mode check
```

Run real Stage 1 + Stage 2 H6 calibration and release audit (only after A, B final, and C PASS markers exist):

```powershell
py -3.14 -m models.experiments.h4_dec15_jan15_v1.D.run_audit --mode run
```

Package compact code/report/test review ZIP:

```powershell
py -3.14 -m models.experiments.h4_dec15_jan15_v1.D.run_audit --mode package-code
```
