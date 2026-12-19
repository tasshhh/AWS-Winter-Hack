# Fog Mode • Stage 3C Supplementary Experiment: H4 + G1 + G4 Ensemble & Error Complementarity Investigation

This module evaluates whether our already-trained Stage 3B historical model (`H4_s1_k10`) and Stage 3C railway-only CatBoost models (`g1_v1` and `g4_v1`) make sufficiently different errors on the V2.2 **validation** split for an ensemble to deliver a meaningful improvement over `H4_s1_k10` alone.

It **never trains any model**, never modifies existing predictions or datasets, and **never accesses the sealed `test` or `boundary_quarantine` splits**.

---

## 1. What This Experiment Does and Why

Our Stage 3B historical model (`H4_s1_k10`, validation Pair MAE ≈ `19.735 min`) currently outperforms standalone railway-only CatBoost models `G1` (`19.937 min`) and `G4` (`19.986 min`). Before deciding whether to drop railway-only CatBoost models or keep them in an ensemble, we run nine structured diagnostics (Experiments A–I):

| Experiment | Purpose |
|---|---|
| **A — Error correlation** | Measures Pearson & Spearman correlations of signed residuals (`e = actual - pred`) and absolute residuals (`|e|`), plus prediction disagreement (`|pred_A - pred_B|`). |
| **B — Complementarity** | Measures win/loss/tie rates, opposite-sign error cancellation, when actual delay lies between predictions, and 3-way mutually exclusive wins. |
| **C — Predefined ensembles (E1–E10)** | Evaluates 10 fixed blends (equal averages, H4-weighted blends, and elementwise median) on full metrics (Pair/Journey/Train MAE, RMSE, Bias, P50/P90/P95/P99 AE, Within 5/10/15/30 min). |
| **D — Convex weight search** | Exploratory validation-tuned simplex grid search (`w_H + w_1 + w_4 = 1`, default step `0.05` = 231 combinations) to test how much headroom exists and whether it is practically distinguishable from `H4`. |
| **E — Temporal robustness** | Tunes convex weights only on early validation journeys (Jan 1–7 IST, `max destination_reported_at_ist < 2026-01-08 00:00 IST`), excludes boundary-crossing journeys, and evaluates frozen weights on late journeys (Jan 8–15 IST). |
| **F — Oracle diagnostic** | Computes non-deployable per-sample, per-journey, and per-train discrete selection bounds among `{H4, G1, G4}` to quantify maximum complementary signal. |
| **G — Subgroup analysis** | Compares candidates across train categories, current delay buckets, severe delay (`>=120 min`), scheduled duration buckets, railway zones, historical L1 support (including zero support), journey pair counts, regular services (`>=10` journeys), trains `12004` & `12003`, and top station pairs. |
| **H — Service-level regressions** | Verifies the 254 train-level (and 76 regular-service) `H4` regressions vs `M0`, checks how many each ensemble recovers, and counts any new regressions introduced. |
| **I — Statistical uncertainty** | Computes paired journey-clustered 95% percentile bootstrap intervals (`1,000` replicates, seed `42`) for both pair-weighted and equal-journey gains over `H4`. |

---

## 2. Folder Structure & Where to Place the Code

All code lives inside the repository under `models/ensemble/` (separate from `models/historical/` and `models/gradient_boosting/`, which remain untouched):

```text
C:\Users\tanis\AWS-Winter-Hack\
└── models\
    └── ensemble\
        ├── .gitignore          # Keeps local/ outputs and ZIPs out of git
        ├── __init__.py
        ├── README.md           # This guide
        ├── requirements.txt
        ├── config.py           # Contract constants, expected SHA-256 hashes, config
        ├── inputs.py           # Preflight integrity checks, leaderboard parity, safe enrichment
        ├── metrics.py          # Exact metrics, group indexing, linear quantiles
        ├── correlations.py     # Experiment A
        ├── blends.py           # Experiments C & D (E1–E10 & convex grid search)
        ├── diagnostics.py      # Experiments B, E, F, G, H
        ├── bootstrap.py        # Experiment I (paired journey-clustered bootstrap)
        ├── reporting.py        # CSV/JSON writers, matplotlib plots, atomic publish, ZIP packager
        ├── run.py              # CLI entry point
        ├── tests\
        │   ├── __init__.py
        │   └── test_ensemble.py  # Synthetic fixture unit & integration tests
        └── local\              # Gitignored production outputs
            └── evaluation\
                └── h4_g1_g4_v1\
```

If you received these files outside your checkout, place the `ensemble\` folder directly inside `C:\Users\tanis\AWS-Winter-Hack\models\`.

---

## 3. Required Existing Local Artifacts

### Mandatory (experiment stops if missing or modified)

| File | Verified Purpose / Expected Identity |
|---|---|
| `models\gradient_boosting\local\evaluation\g1_g4_v1\comparison.parquet` | Validation comparison predictions (`1,518,787` rows, `15,702` journeys, `1,683` trains; SHA-256 `46c156b77fe237664641aed6a6b3bd8ac0e0599708d6bfd92d1c2fa81843c800`). |
| `models\gradient_boosting\local\evaluation\g1_g4_v1\manifest.json` | Must have `status="complete"`, `data_id=987c977bef815ff2b7515afabe5b8152138c98b619ed49d48f9f38008eeec2bc`, `H4_s1_k10`, `g1_v1`, and `g4_v1`. |
| `models\gradient_boosting\local\evaluation\g1_g4_v1\leaderboard.csv` | Used to reconcile individual `M0`, `H4_s1_k10`, `g1_v1`, and `g4_v1` metrics within `1e-6` min. |

### Strongly Recommended (cross-checked when present; enables full Experiment E & G)

- `models\historical\results\selected_config.json` (H4 manifest SHA-256 `fe262467bc763770b7e58019a7baf91f545353b569346d51021af1b66d170428`)
- `models\historical\artifacts\v1\manifest.json` & `L1.parquet` (L1 historical support lookup)
- `models\gradient_boosting\local\training\{g1_v1,g4_v1}\manifest.json`
- `models\gradient_boosting\local\inference\{g1_v1,g4_v1}\manifest.json`
- `V2.2\Release\context\validation\*.parquet` (39 partitions — provides train category, duration, zones, station codes, and `prediction_timestamp_ist`)
- `V2.2\Release\targets\validation\*.parquet` (39 partitions — provides `destination_reported_at_ist` for Experiment E's strict journey causality cutoff)

> **Sealed data guarantee:** `V2.2\Release\context\test`, `V2.2\Release\targets\test`, and `boundary_quarantine` are never listed, globbed, or read.

---

## 4. Setup & Verification in Windows PowerShell (VS Code)

Open a **PowerShell** terminal in VS Code and move to the repository root:

```powershell
Set-Location C:\Users\tanis\AWS-Winter-Hack
```

### 4.1 Verify you are in the right checkout and check required artifacts

```powershell
git status --short
Test-Path models\gradient_boosting\local\evaluation\g1_g4_v1\comparison.parquet
Test-Path models\gradient_boosting\local\evaluation\g1_g4_v1\manifest.json
Test-Path models\gradient_boosting\local\evaluation\g1_g4_v1\leaderboard.csv
Test-Path V2.2\Release\context\validation
Test-Path V2.2\Release\targets\validation
```

All five `Test-Path` commands should return `True`.

### 4.2 Inspect Python and installed package versions

```powershell
py --version
py -c "import numpy, pandas, pyarrow, duckdb, scipy, matplotlib, psutil; print('numpy', numpy.__version__, '| pandas', pandas.__version__, '| pyarrow', pyarrow.__version__, '| duckdb', duckdb.__version__, '| scipy', scipy.__version__, '| matplotlib', matplotlib.__version__)"
```

### 4.3 Optional: Create or activate a virtual environment and install dependencies

Your host Python 3.14.6 environment already has all required packages installed. If you prefer an isolated `.venv` or if any package above is missing:

```powershell
# Only run if you want a new virtual environment:
py -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install missing dependencies if needed:
py -m pip install -r models\ensemble\requirements.txt
```

---

## 5. Step-by-Step Execution Commands

Always run these commands from `C:\Users\tanis\AWS-Winter-Hack`.

### Step 1 — Run the synthetic automated test suite (safe, takes ~3 seconds)

```powershell
py -m unittest discover -s models/ensemble/tests -v
```

Confirm all tests end with `OK`.

### Step 2 — Run preflight validation on your local Stage 3C artifacts

Verifies all hashes, manifests, schemas, `sample_id` uniqueness, leading-zero `train_no` preservation, population counts (`1,518,787` pairs / `15,702` journeys / `1,683` trains), and exact metric parity with `leaderboard.csv` without writing any output files:

```powershell
py -m models.ensemble.run --preflight
```

Look for `[ensemble] Preflight PASSED ... temporal_ready=True`.

### Step 3 — Choose an execution mode

#### Option A: Lightweight quick check (Experiments A, B, C, F only — fastest)

```powershell
py -m models.ensemble.run --mode quick --experiment-id h4_g1_g4_quick_v1
```

#### Option B: Full predefined ensemble investigation without weight search (Experiments A, B, C, F, G, H, I)

```powershell
py -m models.ensemble.run --mode fixed --bootstrap 1000 --seed 42 --experiment-id h4_g1_g4_fixed_v1
```

#### Option C (Recommended): Everything in one command — Full Experiments A–I

Runs correlations, complementarity, E1–E10, exploratory convex weight search (`step=0.05` → 231 combinations), temporal robustness (Jan 1–7 vs Jan 8–15 IST), oracle bounds, full subgroup breakdown, service-level regressions, 1,000-replicate paired journey-clustered bootstrap, plots, and Markdown report:

```powershell
py -m models.ensemble.run --mode full --weight-step 0.05 --bootstrap 1000 --seed 42
```

*(Outputs are written atomically to `models\ensemble\local\evaluation\h4_g1_g4_v1\`.)*

#### Optional: Finer exploratory weight search (not enabled by default)

```powershell
py -m models.ensemble.run --mode full --weight-step 0.02 --bootstrap 1000 --seed 42 --experiment-id h4_g1_g4_fine002_v1
```

*(Note: `--weight-step 0.02` evaluates 1,326 combinations instead of 231 and will take ~5–6× longer.)*

#### Optional: Run bootstrap-only sensitivity with more replicates

```powershell
py -m models.ensemble.run --mode fixed --bootstrap 2000 --seed 42 --experiment-id h4_g1_g4_boot2000_v1
```

---

## 6. Monitoring Progress, Resource Estimates & Completion Checks

### Realistic Resource Estimate (assumptions stated explicitly)

Assuming your Windows 11 laptop with 16 logical CPUs, SSD storage, and 1,518,787 validation rows (all operations are CPU-only NumPy/DuckDB/PyArrow with `O(N)` memory — no `samples × weights` matrix is ever allocated):

- **Peak RAM:** ~1.2–2.2 GB (loading `comparison.parquet` + enrichment columns + single reusable float64 prediction buffer of ~12 MB).
- **Estimated wall-clock time (`--mode full --weight-step 0.05 --bootstrap 1000`):**
  - Stage 1 (preflight + enrichment): ~10–25 seconds.
  - Stages 2–4 (Experiments A, B, C): ~15–30 seconds.
  - Stage 5 (Experiment D, 231 simplex points): ~35–90 seconds (prints progress every 25 points).
  - Stage 6 (Experiment E temporal + Experiment F oracle): ~40–100 seconds.
  - Stage 7 (Experiment G subgroups + Experiment H regressions): ~30–60 seconds.
  - Stage 8 (Experiment I, 1,000 paired journey bootstrap replicates over 15,702 journeys): ~5–15 seconds.
  - **Total rough estimate:** ~2 to 5 minutes for `--mode full` at step `0.05`. *(These are analytical engineering estimates, not measured production timings.)*

### Monitoring Progress

The script prints timestamped stage progress directly to your PowerShell console (`Stage 1/8` through `Stage 8/8`, plus `weight search progress: 25/231 ... 231/231`). You can monitor RAM usage in Task Manager if desired.

### Identifying Successful Completion vs Interrupted / Partial Outputs

- **Success:** The command exits with code `0`, prints `Completed successfully in ...s`, and writes `manifest.json` **last** with `"status": "complete"` after an atomic directory rename. Verify with:

```powershell
Get-Content models\ensemble\local\evaluation\h4_g1_g4_v1\manifest.json | Select-String '"status"'
```

- **Interrupted / partial run:** Because all writes happen in a hidden sibling folder named `.staging_<experiment_id>_*` before atomic rename, an interrupted run will **never** leave a half-written `h4_g1_g4_v1` directory with a complete `manifest.json`. If a crash occurs mid-run, check for leftover `.staging_*` directories under `models\ensemble\local\evaluation\` and delete them before rerunning.
- **Overwrite protection:** Re-running with an existing `--experiment-id` intentionally raises `OutputOverwriteError` to protect completed results. Pick a new `--experiment-id` (e.g., `--experiment-id h4_g1_g4_v2`) if you want a fresh run.

---

## 7. Output Files Saved

Every completed run writes to `models\ensemble\local\evaluation\<experiment_id>\`:

- `manifest.json` — Software versions, config, input/output SHA-256 digests, runtime, seed, status.
- `input_audit.json` — Preflight verification record & leaderboard reconciliation diffs.
- `summary.json` — Structured top-level findings.
- `analysis_report.md` — Human-readable summary report.
- `leaderboard.csv` — Ranked comparison of M0, H4, G1, G4, E1–E10, and shortlisted tuned weights.
- `fixed_ensemble_results.csv` — Detailed metrics for M0, H4, G1, G4, and E1–E10.
- `signed_error_pearson.csv`, `signed_error_spearman.csv` — Experiment A signed residual matrices.
- `absolute_error_pearson.csv`, `absolute_error_spearman.csv` — Experiment A absolute residual matrices.
- `prediction_disagreement.csv`, `subgroup_correlations.csv` — Experiment A disagreement & subgroup correlations.
- `complementarity.csv` — Experiment B pairwise & 3-way mutually exclusive breakdown.
- `weight_search.csv`, `weight_search_top10.csv` — Experiment D simplex grid & top-10 table.
- `temporal_robustness.csv` — Experiment E early-to-late validation robustness table.
- `oracle_diagnostics.csv` — Experiment F theoretical discrete-selection oracle bounds.
- `subgroup_metrics.csv` — Experiment G full subgroup breakdown with small-group flags.
- `per_train.csv`, `service_regressions.csv`, `service_largest_changes.csv` — Experiment H service-level audit.
- `bootstrap_intervals.csv` — Experiment I paired journey-clustered 95% CIs.
- `practical_decision_summary.csv` — Section 18 practical significance summary.
- `plots\*.png` — Six readable, non-truncated visualisations (correlation heatmaps, MAE comparison, gain in seconds with CIs, simplex weight heatmap, subgroup gains).

---

## 8. Packaging Outputs to Return for Phase 2 Interpretation

Run this built-in command to create a compact, clean ZIP containing **only** the small `.csv`, `.json`, `.md`, and `.png` outputs (automatically excluding `.parquet`, `.cbm`, and private files):

```powershell
py -m models.ensemble.run --package-zip models\ensemble\local\evaluation\h4_g1_g4_v1
```

This creates:

```text
models\ensemble\local\evaluation\h4_g1_g4_v1_results_bundle.zip
```

### Files to Return for Phase 2 Interpretation

Upload the generated `h4_g1_g4_v1_results_bundle.zip` (or, at minimum, share `summary.json`, `manifest.json`, `input_audit.json`, `leaderboard.csv`, `signed_error_pearson.csv`, `signed_error_spearman.csv`, `absolute_error_pearson.csv`, `prediction_disagreement.csv`, `complementarity.csv`, `fixed_ensemble_results.csv`, `weight_search_top10.csv`, `temporal_robustness.csv`, `oracle_diagnostics.csv`, `subgroup_metrics.csv`, `service_regressions.csv`, `service_largest_changes.csv`, `bootstrap_intervals.csv`, `practical_decision_summary.csv`, and `analysis_report.md`).

### Large Artifacts You Should NEVER Upload

- Do **not** upload `comparison.parquet` or any `V2.2\Release\*.parquet` file.
- Do **not** upload `model.cbm` CatBoost binaries or `predictions.parquet`.
- Do **not** upload `.env`, credentials, or anything from `test` / `boundary_quarantine`.

---

## 9. Troubleshooting Common Errors

| Error | Likely Cause & Fix |
|---|---|
| `InputIntegrityError: Missing required comparison.parquet` | Verify you are running from `C:\Users\tanis\AWS-Winter-Hack` and that `models\gradient_boosting\local\evaluation\g1_g4_v1\comparison.parquet` exists. |
| `InputIntegrityError: comparison.parquet SHA-256 mismatch` | The local `comparison.parquet` does not match `g1_g4_v1\manifest.json`. Do not bypass this check — investigate whether the file was modified or copied partially. |
| `InputIntegrityError: Wrong H4 configuration` | The manifest points to an unselected H4 configuration (e.g. `H4_s3_k10`) rather than `H4_s1_k10`. |
| `OutputOverwriteError: Refusing to overwrite completed experiment` | Pick a new `--experiment-id` (e.g. `--experiment-id h4_g1_g4_v2`) so prior verified results are preserved. |
| `ModuleNotFoundError: No module named 'scipy'` (or `matplotlib`) | Run `py -m pip install -r models\ensemble\requirements.txt`. |
| Temporal robustness says `unavailable` | `V2.2\Release\context\validation\*.parquet` or `V2.2\Release\targets\validation\*.parquet` was not found at the default path. Pass `--v22-release-root <path>` if stored elsewhere. |
