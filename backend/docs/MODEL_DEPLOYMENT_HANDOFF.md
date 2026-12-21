# Deploying the H4 model on AWS Lambda

This document provides exact artifact details, conversion commands, **full-file SHA-256 integrity verification**, environment configuration, and measured runtime/package metrics for deploying the approved Stage 3B historical delay predictor (**H4**) in the Fog Mode backend using the **approved Option B SQLite serving format**.

For deployment steps and runtime settings, see the [AWS guide](../infra/DEPLOY.md).

---

## 1. Approved Model Identity & Reference Artifacts

| Field | Value |
|---|---|
| Configuration | `H4_s1_k10` |
| Variant / Support / Shrinkage | `H4`, `min_support = 1`, `k = 10.0` |
| Contract version / Dataset | `3B-v1` / `V2.2` (train split: 3,108,366 rows, 32,033 journeys) |
| Validation MAE (Jan 1–15, 2026 IST selection period) | `19.7352` min (vs carry-forward `M0` `28.2535` min; `-30.15%`; see [held-out test results](../../docs/evaluation/v2.2/README.md): `19.70` min vs `M0` `26.86` min, `-26.66%` on Jan 16–Feb 3, 2026 IST) |
| Canonical manifest SHA-256 (`model_identity`) | `fe262467bc763770b7e58019a7baf91f545353b569346d51021af1b66d170428` |
| **Approved compiled SQLite SHA-256 (`h4_v1.sqlite`)** | **`df9dd2f3f712243752e7ee295acec4909161be3c49659389fb88d57a0078c96a`** |

Original frozen Parquet artifacts (`models\historical\artifacts\v1\`, gitignored, preserved unchanged as the canonical reference):

| File | Rows | Size (bytes) | SHA-256 |
|---|---:|---:|---|
| `L1.parquet` | 578,180 | 4,254,263 | `db38a2e032f664c3167b1f7efb6ed4f366fd71d7d132187912f024818018e499` |
| `L2.parquet` | 141,412 | 1,220,130 | `d3c4aeb2c8cf174ee0e34afbfbf5a9cf4a7540d96454dbaa5e78c5adc0782774` |
| `L3.parquet` | 283,554 | 2,464,759 | `cc4a5589d040b092916604dc851044ba4ddac21d160f2dfd459f91cd9ec9e748` |
| `L4.parquet` | 417 | 8,586 | `0ff73dfb1d87a87f5ccca2677073944e74c25d0827ad0ee80f6b9ed1c2cc090c` |
| `L5.parquet` | 42 | 2,483 | `36018ca38b448b300f17a35ee0a0a7794c93c13a85b168078b0a202f7ea31e2b` |
| `manifest.json` | — | 19,576 | `fe262467bc763770b7e58019a7baf91f545353b569346d51021af1b66d170428` |
| **Total** | **1,003,605** | **7,969,797 (7.60 MB)** | — |

---

## 2. Approved AWS Serving Format & Cryptographic Integrity Enforcement

`backend/app/engine.py` (`TrainedModelEngine`) automatically selects:
- **`app.h4_sqlite.SQLiteHistoricalPredictor`** when `FOG_MODEL_PATH` points to a `.sqlite` / `.sqlite3` / `.db` file (uses **Python 3.12 stdlib only**: `sqlite3`, `bisect`, `json`, `hashlib`, `hmac`, `math`; zero `numpy`, `pandas`, or `pyarrow` imports at runtime).
- **Canonical `models.historical.inference.predictor.HistoricalPredictor`** when `FOG_MODEL_PATH` points to the frozen Parquet directory (`models/historical/artifacts/v1`).

### Full-File Integrity Verification (Audit Hardening)
Checksum metadata stored *inside* the SQLite database is **never** treated as sufficient proof of lookup-table integrity. Before opening the SQLite database in production mode, `SQLiteHistoricalPredictor` enforces:
1. **External full-file SHA-256 verification:** Computes `sha256_file(sqlite_path)` over the complete raw `.sqlite` file bytes and compares it via constant-time `hmac.compare_digest` against the external trusted expected hash:
   - Default pinned hash: `APPROVED_SQLITE_SHA256 = "df9dd2f3f712243752e7ee295acec4909161be3c49659389fb88d57a0078c96a"` (in `backend/app/h4_sqlite.py`).
   - Optional deployment override: `FOG_MODEL_SHA256` environment variable (if set, must be a valid 64-char hex SHA-256 matching the file; malformed or mismatched values fail closed).
2. **Embedded manifest & table checks (defense-in-depth):** Validates `schema_format == "h4_sqlite_v1"`, `contract_version == "3B-v1"`, `release == "V2.2"`, `training_rows == 3,108,366`, canonical manifest SHA-256 (`fe262467...`), required lookup table schemas, and exact per-table row counts against `manifest["files"][L1..L5]["rows"]`.
3. **Process-level caching:** Verified predictors are cached in `_PREDICTOR_CACHE` keyed by `(resolved_path, require_production_training_rows, expected_model_identity, effective_sqlite_sha)` so full-file SHA-256 hashing executes **once per cold load**, not per prediction.
4. **Fail-closed behaviour:** Any missing, corrupted, row-deleted, lookup-modified, or hash-mismatched artifact raises `ModelUnavailable` internally → `GET /health` returns `"model_available": false` and `/api/v1/predictions` silently falls back to `baseline_carry_forward` with zero technical chatter in passenger `warnings[]`.

### Reproducible Build Step (Offline, Before Packaging Lambda ZIP)

Run on the build machine from the repository root (uses `pyarrow`/`pandas`/`numpy` at build time only; none of them are packaged into Lambda):

```powershell
backend\.venv\Scripts\python backend\scripts\convert_h4_to_sqlite.py `
  --source-dir models\historical\artifacts\v1 `
  --output backend\dist\h4_v1.sqlite
```

What this script does:
- Validates all 5 frozen Parquet files and `manifest.json` via canonical `HistoricalPredictor`.
- Compiles a deterministic read-only `WITHOUT ROWID` SQLite database (`schema_format = "h4_sqlite_v1"`) with `meta` (`manifest_sha256`, `manifest_json`) and `L1`–`L5` keyed tables (`KEYS[level]`, `journey_count`, `median_change`), preserving all 1,885 leading-zero `train_no` strings and exact IEEE-754 float64 values.
- Asserts that the compiled file matches `APPROVED_SQLITE_SHA256` (`df9dd2f3...`), verifies 100% row count, key, `journey_count`, and float64 `median_change` parity across all `1,003,605` rows, writes `backend\dist\h4_v1.sqlite` atomically, and writes a **separate companion checksum file** `backend\dist\h4_v1.sqlite.sha256`.
- **Actual measured conversion output:**
  - Exact compiled SQLite path (local build): `backend\dist\h4_v1.sqlite` (sidecar: `backend\dist\h4_v1.sqlite.sha256`)
  - File size: **`23,769,088` bytes (`22.67 MB`)** raw
  - Complete SQLite SHA-256: **`df9dd2f3f712243752e7ee295acec4909161be3c49659389fb88d57a0078c96a`** (deterministic across repeated builds)
  - Full V2.2 validation equivalence (`1,518,787` pairs in `experiments/h4_sqlite_equivalence/outputs/summary.json`, plus `10,304` direct `predict_one` checks across all 39 validation partitions on the hardened loader): **`0.0` max abs diff, `0` differing predictions, `0` level/support/fallback mismatches**.

---

## 3. Packaging and environment configuration (`backend/infra/build_lambda.ps1` and `app.yaml`)

**No new pip dependencies are required in `build_lambda.ps1`.** Keep the exact 5 existing runtime packages (`fastapi`, `pydantic`, `httpx`, `tzdata`, `mangum`; `boto3` and `sqlite3` are built into the AWS Lambda Python 3.12 runtime).

### Step 1 — Bundle `h4_v1.sqlite` inside the Lambda ZIP
Pass `-ModelPath` to `backend\infra\build_lambda.ps1` after verifying the file hash against `h4_v1.sqlite.sha256`:
- Stage path: `$stage\models\h4_v1.sqlite` → runtime path inside Lambda: `/var/task/models/h4_v1.sqlite`
- Do **not** rely on any hash stored inside the SQLite file; verify the file hash externally during build (`(Get-FileHash backend\dist\h4_v1.sqlite -Algorithm SHA256).Hash.ToLower() -eq 'df9dd2f3f712243752e7ee295acec4909161be3c49659389fb88d57a0078c96a'`) and optionally pin `FOG_MODEL_SHA256` in Lambda env vars.
- Tracked metadata already inside `backend/app/data/` (`model_metadata.json` `189 KiB`, `ml_pairs.json`, `trains.json`, `station_coords.json`) is automatically copied with `app/`.

### Step 2 — Lambda Environment Variables (`fogmode-api` and `fogmode-monitor`)

| Environment Variable | Value | Notes |
|---|---|---|
| `FOG_DATA_MODE` | `live_ml` *(when switching from `fixture`)* | Activates `TrainedModelEngine`. The backend checks verified pairs in `ml_pairs.json` first and can also attempt H4 on intermediate `ml` or `baseline_only` stops past the origin when the train type is known in `model_metadata.json` and both stations are in `NR` or `NCR`. Terminals remain carry-forward projections where supported, missing artifacts fall back to carry-forward, and connecting-train support stays separate (`connection_estimator.py`). Use the response prediction `basis` to identify what was served. |
| `FOG_MODEL_PATH` | `/var/task/models/h4_v1.sqlite` | Points to the bundled read-only SQLite file. |
| `FOG_MODEL_SHA256` | `df9dd2f3f712243752e7ee295acec4909161be3c49659389fb88d57a0078c96a` *(optional; pinned by default in code)* | Explicit trusted external SHA-256 verified against the complete SQLite bytes on cold load. |
| `FOG_DWELL_APPROX_VALIDATED` | `false` *(default — do not enable)* | Connecting-train dwell approximation remains unvalidated. |

### Step 3 — Lambda Sizing (`python3.12`, `x86_64`)

Keep the existing `backend/infra/app.yaml` settings:
- **Package type:** Standard **ZIP** (no Container Image / ECR needed)
- **Runtime:** `python3.12` (`x86_64`)
- **MemorySize:** **`512` MB** (existing setting has **>400 MB headroom**)
- **Timeout:** Existing `29 s` (`fogmode-api`) / `120 s` (`fogmode-monitor`)

---

## 4. Measured Package Sizes, Memory & Latency (Actual vs Estimated)

### A. Actual Measurements — Python 3.12 `manylinux2014_x86_64` Lambda Bundle
Built directly using `pip install --platform manylinux2014_x86_64 --implementation cp --python-version 3.12 --only-binary=:all:` with the exact dependencies from `backend/infra/build_lambda.ps1` + `backend/app/` + compiled `h4_v1.sqlite`:

| Component | Actual Measured Size | AWS Lambda Limit | Status |
|---|---:|---:|---|
| Python 3.12 deps (`fastapi`, `pydantic`, `httpx`, `tzdata`, `mangum`) + `backend/app/` (unzipped) | `11.26 MB` (`11,804,810 B`) | — | — |
| `h4_v1.sqlite` (raw, uncompressed) | `22.67 MB` (`23,769,088 B`) | — | — |
| **Complete Lambda bundle unzipped** | **`33.93 MB` (`35,573,898 B`)** | `250 MB` | **PASS (13.6% of limit)** |
| Lambda ZIP without model (`compresslevel=9`) | `3.87 MB` (`4,058,704 B`) | — | — |
| **Complete Lambda ZIP with `h4_v1.sqlite`** | **`11.05 MB` (`11,587,916 B`)** | `50 MB` direct upload | **PASS (22.1% of limit)** |

### B. Actual Measurements — Local Isolated Runtime Memory & Latency (Windows Python 3.14, Zero `numpy`/`pandas`/`pyarrow`)

Measured in a clean child process running the hardened `SQLiteHistoricalPredictor` (`heavy_modules_imported == []`), compared against canonical Parquet `HistoricalPredictor`:

| Metric | Actual: Canonical Parquet (`HistoricalPredictor`) | Actual: Hardened SQLite (`SQLiteHistoricalPredictor`) |
|---|---:|---:|
| Extra runtime dependencies | `numpy`, `pandas`, `pyarrow` (`212.54 MB`) | **`0 MB` (Python stdlib `sqlite3` + `hashlib`)** |
| Standalone cold full-file SHA-256 only | — | **`23.60 ms`** |
| Standalone cold verify (SHA-256 + manifest + row counts + open) | `5,374 ms` (`2,122 ms` import + `3,252 ms` load) | **`49.59 ms`** (`0 ms` extra import) |
| Standalone process RSS / Peak | `595.6 MB` / `638.6 MB` | **`30.89 MB` / `30.93 MB`** |
| Warm `predict_one` 1-dest / 6-dest latency | `0.186 ms` / `1.140 ms` | **`0.397 ms` / `2.423 ms`** |
| FastAPI + SQLite RSS / Peak after cold request | `658.2 MB` / `666.1 MB` | **`~62–92 MB`** *(includes FastAPI + 8 MB SQLite page cache)* |

### C. Estimates for Live AWS Lambda (`python3.12`, Linux `x86_64`, `512 MB` RAM)
*These estimates require verification against AWS CloudWatch logs for the deployed version.*
- **Estimated Linux Lambda peak RSS (warm):** `~85–120 MB` (Python 3.12 + `boto3` + `fastapi` + `mangum` + SQLite 8 MB page cache; well inside `512 MB`).
- **Estimated Lambda cold-start handler init (including 22.7 MB full-file SHA-256 + manifest/row-count check):** `~350–700 ms` total (SQLite SHA-256 + open itself is `~50–120 ms` on 512 MB Lambda vCPU).
- **Estimated warm H4 inference overhead per request (1–6 destinations):** `~2–15 ms` (zero re-hashing on warm requests).

---

## 5. Verification Procedure & Expected Health Behaviour

1. **Build & verify artifact locally:**
   ```powershell
   backend\.venv\Scripts\python backend\scripts\convert_h4_to_sqlite.py `
     --source-dir models\historical\artifacts\v1 `
     --output backend\dist\h4_v1.sqlite
   ```
   Confirm:
   - `model_identity == "fe262467bc763770b7e58019a7baf91f545353b569346d51021af1b66d170428"`
   - `sqlite_sha256 == "df9dd2f3f712243752e7ee295acec4909161be3c49659389fb88d57a0078c96a"`
   - `backend\dist\h4_v1.sqlite.sha256` contains `df9dd2f3f712243752e7ee295acec4909161be3c49659389fb88d57a0078c96a  h4_v1.sqlite`
2. **Package ZIP:** Run `backend\infra\build_lambda.ps1 -ModelPath backend\dist\h4_v1.sqlite` and verify the ZIP is ~11 MB.
3. **Expected `GET /health` behaviour:**
   - When `FOG_DATA_MODE=fixture` or `live_baseline`: `"model_available": false` (model not invoked).
   - When `FOG_DATA_MODE=live_ml` and `FOG_MODEL_PATH=/var/task/models/h4_v1.sqlite` passes full-file SHA-256 + manifest verification: `"model_available": true`.
   - When `FOG_DATA_MODE=live_ml` and the artifact is missing, modified, corrupted, or fails `FOG_MODEL_SHA256` / `APPROVED_SQLITE_SHA256`: `"model_available": false`, and `/api/v1/predictions` silently falls back to `baseline_carry_forward` (`debug.effective_mode == "live_baseline"`, `debug.prediction_fallback_reason` records the SHA-256 mismatch).
4. **Expected `debug.model_version` on verified predictions:** `"H4_s1_k10:fe262467bc76"` (with full `identity=fe262467...` and `sqlite_sha256=df9dd2f3...` in `debug.diagnostics`).
5. **Keep `FOG_DWELL_APPROX_VALIDATED=false`** until the connecting-train halt approximation is independently validated.

---

## 6. Notes for Future Model Swaps

All H4-specific logic is isolated behind `PredictionEngine` (`TrainedModelEngine` in `backend/app/engine.py`), `backend/app/h4_sqlite.py`, and `backend/app/features.py`. Replacing H4 later with gradient boosting, ensembles, or weather-aware models requires only implementing a new `PredictionEngine` subclass with no API schema or frontend changes.
