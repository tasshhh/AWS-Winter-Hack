# Stage B — Fresh H4 Model Fits (`F2train` & `FINAL`)

> **Archived study.** Isolated Stage B (fitting) implementation under `models/experiments/h4_dec15_jan15_v1/B/`; see [models/README.md](../../../README.md) and [docs/research-history.md](../../../../docs/research-history.md).

## Scope & Frozen Design
- **Model family**: Frozen `H4_s1_k10` (`variant="H4"`, `min_support=1`, `k=10.0`). Explicit arguments always passed (canonical default support is `3`).
- **Original F1 model**: Verified frozen December H4 at `models/historical/artifacts/v1` (manifest SHA-256 `fe262467bc763770b7e58019a7baf91f545353b569346d51021af1b66d170428`, 3,108,366 rows, 32,033 distinct journeys, strictly before `2026-01-01T00:00:00+05:30`). Never modified, overwritten, or silently replaced.
- **Fresh candidates**:
  1. `F2train` (`[2025-12-07T00:00:00+05:30, 2026-01-08T00:00:00+05:30)`) → published atomically to `local/F2train/` and handed off via `local/REPLAY.ready.json`.
  2. `FINAL` (`[2025-12-15T00:00:00+05:30, 2026-01-16T00:00:00+05:30)`) → depends on Stage C completing `RESIDUALS.ready.json` (`status: PASS`, or an explicit slot-release marker so Stage C and `FINAL` do not compete for memory), published atomically to `local/FINAL/` and handed off via `local/FINAL.ready.json` while keeping `REPLAY` and original H4/H6 artifacts immutable.
- **Never performed by Stage B**: Scoring `FINAL` on January, generating `FINAL` residuals for H6, converting to SQLite, modifying original files/hashes, or promoting to production.

## Documented Deviations from Stock `models/historical/training/fit.py`
1. Uses Stage A's verified cohort membership (`COHORTS.ready.json`) over explicitly permitted `V2.2/Release/{context,targets}/{train,validation}` splits instead of the hardcoded 40-partition / 3,108,366-row December-only `dataset_manifest.json` gate.
2. Publishes immutable candidates under `models/experiments/h4_dec15_jan15_v1/B/local/<phase>/` with explicit fresh `dataset_id` and manifest SHA-256; never writes into `models/historical/artifacts/` and never uses `fixture_mode` for real fits.
3. Enriches `manifest.json` with `dataset_id`, `phase`, `model_role`, `window_bounds_ist`, `cohort_membership` (`sample_id_sha256`, `journey_id_sha256`), `upstream_hashes`, and `adapter_metadata` while preserving 100% of canonical 3B-v1 `L1..L5` table schemas, ZSTD Parquet compression, ascending key sort order, `quantile_cont(r, 0.50)`, distinct `journey_id` support, null-key exclusions, and `validate_published_model_dir`.
4. Reloads fresh candidate models via `H4CandidatePredictor` / `load_candidate_predictor` with explicit `approved_manifest_sha256`, `expected_dataset_id`, and `expected_training_rows` validation instead of `HistoricalPredictor`'s hardcoded December-only 3,108,366 row gate.

## Batch Inference Wrapper for Stage C
```python
from models.experiments.h4_dec15_jan15_v1.B.adapter import load_candidate_predictor

predictor = load_candidate_predictor(
    model_dir="models/experiments/h4_dec15_jan15_v1/B/local/F2train",  # or models/historical/artifacts/v1 for F1
    approved_manifest_sha256="<approved_hash_from_REPLAY_ready_json>",
)
preds = predictor.predict_batch(features_df, variant="H4", min_support=1, k=10.0)
```

## Commands (run from repository root)
```powershell
# Run Stage B synthetic & parity test suite (note: 3 of 6 tests require gitignored models/historical/artifacts/v1 locally)
py -3.14 -m unittest discover -s models/experiments/h4_dec15_jan15_v1/B/tests -v

# Verify original December H4 provenance and pre-Jan1 availability
py -3.14 -m models.experiments.h4_dec15_jan15_v1.B.pipeline verify-original

# Check upstream readiness (Stage A's COHORTS.ready.json and Stage C's RESIDUALS.ready.json)
py -3.14 -m models.experiments.h4_dec15_jan15_v1.B.pipeline status

# Fit F2train and publish REPLAY.ready.json (requires Stage A's COHORTS.ready.json PASS)
py -3.14 -m models.experiments.h4_dec15_jan15_v1.B.pipeline fit-replay

# Fit FINAL and publish FINAL.ready.json (requires REPLAY PASS + Stage C RESIDUALS PASS or slot-release marker)
py -3.14 -m models.experiments.h4_dec15_jan15_v1.B.pipeline fit-final

# Optional: package code, reports, provenance, and tests into a compact diagnostic ZIP
py -3.14 -m models.experiments.h4_dec15_jan15_v1.B.pipeline review-zip
```
