# Stage A — Cohort Construction & Leakage Audit (`h4_dec15_jan15_v1`)

> **Archived study.** This directory implements Stage A (cohorts and leakage audit) of the archived `h4_dec15_jan15_v1` replay study; see [models/README.md](../../../README.md) and [docs/research-history.md](../../../../docs/research-history.md).

Stage A constructs the immutable whole-journey fold index, runs the leakage and schema audit over V2.2 `train` and `validation` splits only, reconciles original H4/H6 identities, and exposes a single hash-verified consumer interface (`CohortAdapter`) for downstream stages **B** (fitting), **C** (residuals), and **D** (calibration).

## Hard Boundaries

- **Permitted splits only:** `V2.2/Release/context/{train,validation}` and `V2.2/Release/targets/{train,validation}`.
- **Forbidden splits:** `test` and `boundary_quarantine` are never enumerated, read, hashed, or counted; any path referencing them raises `CohortContractError`.
- **Whole-journey causality:** Bounds `lo = min(prediction_timestamp_ist)` and `hi = max(destination_reported_at_ist)` are computed over the complete eligible journey before any filtering. Window `[start, end)` (IST midnight boundaries, end exclusive) includes a journey iff `lo >= start` and `hi < end`.
- **Physical journey key:** `journey_id = train_no || '|' || journey_date` (never `train_no` alone), verified in strict 1:1 bijection with `journey_key = sample_id // 1_000_000`.
- **No model fitting:** Stage A never fits H4 or H6 models and never edits original repository files.

## Cohort Windows (`Asia/Kolkata`, `[start, end)`)

| Flag | Window (IST) | Calendar Days | Purpose |
|---|---|---:|---|
| `f1_train` | `[2025-12-01, 2026-01-01)` | 31 | Original December H4 training identity check |
| `f1_score` | `[2026-01-01, 2026-01-08)` | 7 | Fold 1 replay score (reconciled to H6 calibration) |
| `f2_train` | `[2025-12-07, 2026-01-08)` | 32 | Fold 2 replay training |
| `f2_score` | `[2026-01-08, 2026-01-16)` | 8 | Fold 2 replay score (reconciled to H6 evaluation) |
| `final_train` | `[2025-12-15, 2026-01-16)` | 32 | FINAL H4 candidate training (`Dec 15 – Jan 15` inclusive) |

## Generated Outputs (`local/`, git-ignored)

- `local/index.parquet`: All 4,627,153 permitted rows sorted ascending by canonical signed `int64` `sample_id`, with `journey_id`, `journey_key`, `trigger_key`, `destination_event_key`, `train_no`, `journey_date`, `original_split`, `source_partition`, IST timestamps, whole-journey bounds, 5 boolean cohort flags, and 5 exclusion reason columns.
- `local/source_manifest.json`: Relative paths, row counts, and SHA-256 hashes of all 40 `train` + 39 `validation` context/target partition pairs plus original immutable H4/H6 artifacts.
- `local/cohort_stats.json`: Full machine-readable audit, daily counts, boundary exclusions, and H4/H6 reconciliations.
- `local/cohort_report.md`: Concise human-readable audit report.
- `local/COHORTS.ready.json`: Published **strictly last** with `status: "PASS"`, output SHA-256 hashes, sorted int64 LE cohort membership hashes, schema, fold causality proofs, versions, and reproduction commands.
- `local/agent_a_review_bundle.zip`: Optional compact summary archive (code, tests, README, JSON/MD reports; excludes raw data and Parquet rows; filename retained for compatibility).

## Downstream Interface for Stages B, C, and D

All downstream stages verify `COHORTS.ready.json` and consume exact projected features and labels via `CohortAdapter`:

```python
from models.experiments.h4_dec15_jan15_v1.A.adapter import load_cohort_adapter

# Verifies COHORTS.ready.json status == "PASS" and SHA-256 of index.parquet & source_manifest.json.
adapter = load_cohort_adapter()

# 1. Feature-only streaming (14 canonical H4 columns, ordered ascending by sample_id; targets NEVER opened):
for feat_df in adapter.iter_features_batches("f1_score", batch_size=100_000):
    # Columns: sample_id, journey_id (int64), trigger_id (int64), destination_event_id (int64),
    #          train_no, train_type_normalized, current_station_code, destination_station_code,
    #          current_delay_min, scheduled_segment_duration_min, current_zone, destination_zone,
    #          delay_bucket (int8), duration_bucket (int8)
    ...

# 2. Separate label streaming (ordered ascending by sample_id):
for label_df in adapter.iter_labels_batches("f1_score", batch_size=100_000):
    # Columns: sample_id, target_arrival_delay_min, target_delay_change_min, destination_reported_at_ist
    ...

# 3. Aligned feature + separate label batches (for training F2/FINAL in Stage B or residual computation in Stage C):
for batch in adapter.iter_aligned_batches("f2_train", batch_size=100_000, include_targets=True):
    feat_df = batch["features"]
    label_df = batch["labels"]

# 4. Physical string journey_id <-> int64 journey_key mapping and index timestamps:
jmap = adapter.get_physical_journey_mapping("f1_score")
idx = adapter.get_index("f1_score", columns=["sample_id", "journey_id", "prediction_timestamp_ist", "destination_reported_at_ist"])
```

## Reproduction Commands (from repository root)

```powershell
# Run synthetic & contract unit tests
py -3.14 -m unittest discover -s models/experiments/h4_dec15_jan15_v1/A/tests -v

# Build cohorts, run leakage audit, and publish COHORTS.ready.json
py -3.14 -m models.experiments.h4_dec15_jan15_v1.A.run
```
