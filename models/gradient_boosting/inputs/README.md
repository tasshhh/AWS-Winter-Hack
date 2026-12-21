# Fog Mode Stage 3C • Input Preparation (`inputs`)

Shared input integrity audit, feature preparation, deterministic batch streaming, global journey weights, and CatBoost Pool builder for contract `3C-v1` (release `V2.2`).

## Public Python API

Import from `models.gradient_boosting.inputs.pipeline`:

- `verify_data(...) -> dict`: Read-only audit of `V2.2/Release/{context,targets}/{train,validation}`, release `column_policy.json`, and `code/features.py`. Verifies 24-column context and 7-column target schemas, exact partition filename pairing, unique/matching `int64` `sample_id`, raw `destination_event_id` agreement before decoding, global raw↔`int64` ID bijections, train/validation sample and journey disjointness, IST chronology cutoffs, `train_type_normalized` canonical mapping, `target_delay_change_min == target_arrival_delay_min - current_delay_min` (`atol=1e-8`), optional keyed parity against `models/historical/data/`, and global training journey weights.
- `prepare_features(frame) -> pd.DataFrame`: Validates and returns a fresh DataFrame with the exact 8 contract columns in order (`CAT + NUM`) and `RangeIndex`:
  - `CAT`: `train_no`, `train_type_normalized`, `current_station_code`, `destination_station_code`, `current_zone`, `destination_zone` (non-empty strings preserving leading zeros).
  - `NUM`: `current_delay_min`, `scheduled_segment_duration_min` (finite `float64`; negative early delays allowed, negative scheduled durations rejected).
- `iter_batches(split, *, include_targets=False, batch_size=100000, ...)`: Streams aligned `{"ids", "X", "y"}` dicts across sorted partitions with strict split allowlist (`train`, `validation`). Feature-only mode never opens target directories or files. Confirms active source files match the completed `local/inputs/audit.json` inventory before reading.
- `build_pools(*, target_mode, weight_mode, ...) -> dict`: Builds one weighted `train_pool` and one unweighted `validation_pool` for a single experiment (`target_mode` in `{"change", "direct"}`, `weight_mode` in `{"pair", "sqrt_journey", "equal_journey"}`), using preallocated buffers and string interning. Returns `{"train_pool", "validation_pool", "data_id", "diagnostics"}`.

## CLI & Verification

Run from the repository root:

```powershell
py -m models.gradient_boosting.inputs.pipeline --audit
py -m unittest discover -s models/gradient_boosting/tests -p test_inputs.py -v
```

### Published local outputs (`models/gradient_boosting/local/inputs/`)

Written to a process-specific temporary sibling directory first, then published atomically with `audit.json` last (refusing conflicting `data_id` overwrites):

- `audit.md`: Human-readable audit report listing exact files read, split counts, chronology bounds, top-decile concentration (with rounding rule), and weight summaries.
- `weights.csv`: Global weight diagnostics for `pair`, `sqrt_journey`, and `equal_journey` (`weight_mode, pairs, journeys, min_weight, mean_weight, max_weight, total_weight, min_journey_total, max_journey_total, effective_sample_size`).
- `audit.json`: Completion manifest (`contract_version="3C-v1"`, `status="complete"`, `release="V2.2"`, `data_id`, `features`, `cat_features`, `splits`, `inventory`).

## Sealing & Boundaries

- Never accesses, lists, or globs `test` or `boundary_quarantine`.
- Never modifies `V2.2/Release` or Stage 3A/3B outputs.
- Computes training journey counts `N_j` globally across all training partitions; validation rows always receive unit weight.
- Does not install packages or fit production models.
