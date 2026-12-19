# Stage 3C Training Module (`models/gradient_boosting/training`)

CatBoost training, verification, and atomic model publication for Fog Mode Stage 3C (`contract 3C-v1`, release `V2.2`).

## Closed Experiment Registry (`experiments.py`)

Only five experiments are registered in priority order (`G1` first, then `G4 -> G5 -> G2 -> G3`). Mismatched overrides are rejected.

| Experiment | `target_mode` | `loss_function` | `weight_mode` | `eval_metric` | Purpose |
|---|---|---|---|---|---|
| `G1` | `change` | `MAE` | `pair` | `MAE` | Main reference |
| `G4` | `change` | `MAE` | `sqrt_journey` | `MAE` | Partial journey balancing (`1 / sqrt(N_j)` normalized) |
| `G5` | `change` | `MAE` | `equal_journey` | `MAE` | Equal total influence per journey (`1 / N_j` normalized) |
| `G2` | `direct` | `MAE` | `pair` | `MAE` | Isolate target choice (`y` instead of `r = y - d`) |
| `G3` | `change` | `RMSE` | `pair` | `MAE` | Isolate tail penalty (weighted RMSE train, unweighted MAE selection) |

Shared fixed initial hyperparameters (not tuned optima):
- `iterations=1000`, `depth=6`, `learning_rate=0.05`, `l2_leaf_reg=3`, `random_seed=42`
- `task_type="CPU"`, `grow_policy="SymmetricTree"`, `allow_writing_files=False`
- `early_stopping_rounds=75`, `use_best_model=True`, default CPU thread cap `4` (configurable via `--threads`)

## Objective Notes

- For `G1`, `G4`, `G5`, and `G2`, CatBoost optimizes weighted MAE: $\frac{\sum_i w_i |t_i - F(X_i)|}{\sum_i w_i}$.
- For `G3`, CatBoost optimizes weighted RMSE: $\sqrt{\frac{\sum_i w_i (t_i - F(X_i))^2}{\sum_i w_i}}$, while model selection and early stopping still use unweighted validation `MAE`.
- Weights are passed once through the training `Pool` (normalized to global mean `1.0`). Validation always uses unweighted unit weights.
- `learning_curve.csv` records `train_objective` (weighted training loss) alongside `validation_mae` (unweighted pair validation MAE) for every executed iteration, including post-best rounds before early stopping.

## Input Verification & Publication Guarantees (`train.py`)

Before fitting:
1. Validates `run_id` is a safe single directory name and refuses to overwrite an existing `local/training/<run_id>/`.
2. Loads and checks `local/inputs/audit.json` (`contract_version="3C-v1"`, `status="complete"`, `release="V2.2"`, exact 8-feature order and 6 categorical indices, canonical `data_id == sha256(inventory)`, exact V2.2 train/validation row/journey/partition counts, and rejects fixture audits).
3. Calls `verify_data()` when available to confirm active on-disk inputs still match `audit.json`.
4. Calls `build_pools(target_mode=..., weight_mode=...)` and validates matching `data_id`, counts, feature names, categorical indices, finite labels, positive finite weights, mean-1.0 normalization for non-pair weights, and unweighted validation.
5. Fits once (`model.fit(...)` called exactly once per run; no chunked refitting, `init_model`, or resumed checkpoints).
6. Verifies `best_iteration >= 0`, `tree_count_ == best_iteration + 1`, finite validation predictions, recomputed validation MAE vs logged best score, `PredictionValuesChange` importance across all 8 features, and `model.cbm` reload parity within `1e-8` absolute tolerance.
7. Stages all outputs (`model.cbm`, `learning_curve.csv`, `feature_importance.csv`, `training_report.md`, and `manifest.json` written last) in a process-specific temporary sibling directory before atomic `os.rename()` to `local/training/<run_id>/`.

## Commands

Run from repository root (`C:\Users\tanis\AWS-Winter-Hack`):

```powershell
# Unit and integration tests (uses synthetic fixtures and isolated temp directories)
py -m unittest discover -s models/gradient_boosting/tests -p test_training.py -v

# Production run for G1 (execute only upon explicit coordinator instruction after Agent 1 audit & CatBoost install)
py -m models.gradient_boosting.training.train --experiment G1 --run-id g1_v1
```

## Published Output Layout (`local/training/<run_id>/`)

- `model.cbm`: Native CatBoost binary model, reload-verified against a fixed validation batch (`atol=1e-8`).
- `learning_curve.csv`: `iteration_zero_based,train_objective,validation_mae,is_best`.
- `feature_importance.csv`: `feature,importance,rank,method` (`PredictionValuesChange`, model reliance only).
- `training_report.md`: Summary of inputs, resource usage, best iteration, tree count, overfit diagnostics, and limitations.
- `manifest.json`: Written last after all checks pass; finite JSON only (`allow_nan=False`). Required shared fields:
  `contract_version`, `status`, `release`, `experiment`, `run_id`, `data_id`, `target_mode`, `weight_mode`, `loss_function`, `features`, `cat_features`, `model_sha256`, `model_file`, `best_iteration`, `tree_count`, `params`, `seed`, `versions`, `validation_mae`, plus counts, weighting diagnostics, reload verification, environment, `git_head`, `data_audit_sha256`, `file_digests`, `timings`, and `memory`.
