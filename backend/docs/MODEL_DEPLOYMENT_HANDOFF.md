# H4 Model Deployment Handoff (for AWS Lambda / Sonnet)

This document provides exact artifact details, conversion commands, environment configuration, and measured runtime/package metrics for deploying the approved Stage 3B historical delay predictor (**H4**) in the Fog Mode backend (`tasshhh-h4-backend-integration`) using the **approved Option B SQLite serving format**.

**No AWS infrastructure (`backend/infra/*`), frontend code, datasets, or original model artifacts were modified, and nothing was deployed.**

---

## 1. Approved Model Identity & Reference Artifacts

| Field | Value |
|---|---|
| Configuration | `H4_s1_k10` |
| Variant / Support / Shrinkage | `H4`, `min_support = 1`, `k = 10.0` |
| Contract version / Dataset | `3B-v1` / `V2.2` (train split: 3,108,366 rows, 32,033 journeys) |
| Validation MAE | `19.7352` min (vs carry-forward `M0` `28.2535` min; `-30.15%`) |
| Canonical manifest SHA-256 (`model_identity`) | `fe262467bc763770b7e58019a7baf91f545353b569346d51021af1b66d170428` |

Original frozen Parquet artifacts (`models/historical/artifacts/v1/`, gitignored, preserved unchanged as the canonical reference):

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

## 2. Approved AWS Serving Format: Option B (Read-Only SQLite)

`backend/app/engine.py` (`TrainedModelEngine`) automatically selects:
- **`app.h4_sqlite.SQLiteHistoricalPredictor`** when `FOG_MODEL_PATH` points to a `.sqlite` / `.sqlite3` / `.db` file (uses **Python 3.12 stdlib only**: `sqlite3`, `bisect`, `json`, `hashlib`, `math`; zero `numpy`, `pandas`, or `pyarrow` imports at runtime).
- **Canonical `models.historical.inference.predictor.HistoricalPredictor`** when `FOG_MODEL_PATH` points to the frozen Parquet directory (`models/historical/artifacts/v1`).

Both loaders enforce the same `3B-v1` contract, `V2.2` training-row gate (`3,108,366`), and exact manifest SHA-256 identity (`fe262467bc763770b7e58019a7baf91f545353b569346d51021af1b66d170428`), cache the loaded predictor once per process, and fail closed silently to carry-forward baseline if missing or corrupt.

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
- Verifies 100% row count, key, `journey_count`, and float64 `median_change` parity across all `1,003,605` rows before atomically writing `h4_v1.sqlite`.
- **Actual measured conversion output:**
  - File size: **`23,769,088` bytes (`22.67 MB`)** raw
  - Build + verify time: **`11.36 s`**
  - Full V2.2 validation equivalence (`1,518,787` pairs, `experiments/h4_sqlite_equivalence/outputs/summary.json`): **`0.0` max abs diff, `0` differing predictions, `0` level/support/fallback mismatches**.

---

## 3. Packaging & Environment Instructions for Sonnet (`backend/infra/build_lambda.ps1` & `app.yaml`)

**No new pip dependencies are required in `build_lambda.ps1`.** Keep the exact 5 existing runtime packages (`fastapi`, `pydantic`, `httpx`, `tzdata`, `mangum`; `boto3` and `sqlite3` are built into the AWS Lambda Python 3.12 runtime).

### Step 1 — Bundle `h4_v1.sqlite` inside the Lambda ZIP
In `backend/infra/build_lambda.ps1` (Sonnet's scope), copy the compiled SQLite artifact into the staged package:
- Stage path: `$stage\models\h4_v1.sqlite` → runtime path inside Lambda: `/var/task/models/h4_v1.sqlite`
- Tracked metadata already inside `backend/app/data/` (`model_metadata.json` `205 KB`, `ml_pairs.json`, `trains.json`, `station_coords.json`) is automatically copied with `app/`.

*(Alternative: host `h4_v1.sqlite` in private S3 and download once to `/tmp/h4_v1.sqlite` on cold start; however, at only `11.05 MB` total zipped, bundling in the Lambda ZIP is simpler, avoids S3 cold-start latency, and requires no new IAM permissions.)*

### Step 2 — Lambda Environment Variables (`fogmode-api` and `fogmode-monitor`)

| Environment Variable | Value | Notes |
|---|---|---|
| `FOG_DATA_MODE` | `live_ml` | Activates `TrainedModelEngine` for verified pairs in `ml_pairs.json` (unverified pairs and terminals preserve carry-forward rules). |
| `FOG_MODEL_PATH` | `/var/task/models/h4_v1.sqlite` | Points to the bundled read-only SQLite file (or `/tmp/h4_v1.sqlite` if fetched from S3). |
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

Measured in a clean child process running the real FastAPI app + `TrainedModelEngine` + `SQLiteHistoricalPredictor` (`heavy_modules_imported == []`), compared against canonical Parquet `HistoricalPredictor`:

| Metric | Actual: Canonical Parquet (`HistoricalPredictor`) | Actual: Approved SQLite (`SQLiteHistoricalPredictor`) |
|---|---:|---:|
| Extra runtime dependencies | `numpy`, `pandas`, `pyarrow` (`212.54 MB`) | **`0 MB` (Python stdlib `sqlite3`)** |
| Standalone cold import + load | `5,374 ms` (`2,122 ms` import + `3,252 ms` load) | **`2.87 ms`** (`0 ms` extra import) |
| Standalone process RSS / Peak | `595.6 MB` / `638.6 MB` | **`15.9–17.0 MB`** |
| FastAPI + SQLite RSS before first request | — | `56.84 MB` |
| FastAPI + SQLite RSS / Peak after cold request | `658.2 MB` / `666.1 MB` | **`62.38 MB` / `62.43 MB`** |
| FastAPI + SQLite RSS / Peak after 200 warm requests | — | **`91.49 MB` / `91.54 MB`** *(includes 8 MB SQLite page cache + FastAPI/TestClient heap)* |
| Cold FastAPI `POST /api/v1/predictions` (1 dest) | `2,189.3 ms` | **`56.64 ms`** |
| Warm FastAPI `POST /api/v1/predictions` (1 dest, `12003`) | `9.14 ms` mean / `8.82 ms` p50 / `10.74 ms` p95 | **`6.30 ms` mean / `6.11 ms` p50 / `8.54 ms` p95** |
| Warm FastAPI `POST /api/v1/predictions` (6 dests + terminal, `12004`) | `9.50 ms` mean / `9.33 ms` p50 / `11.67 ms` p95 | **`8.85 ms` mean / `8.63 ms` p50 / `11.22 ms` p95** |

### C. Estimates for Live AWS Lambda (`python3.12`, Linux `x86_64`, `512 MB` RAM)
*Engineering estimates only until observed in AWS CloudWatch Logs after Sonnet's deployment (no AWS deployment was executed here):*
- **Estimated Linux Lambda peak RSS (warm):** `~85–120 MB` (Python 3.12 + `boto3` + `fastapi` + `mangum` + SQLite 8 MB page cache; well inside `512 MB`).
- **Estimated Lambda cold-start handler init (excluding API Gateway / DynamoDB network I/O):** `~300–600 ms` total (Python + FastAPI + Mangum import; SQLite open itself is `<10 ms`).
- **Estimated warm H4 inference overhead per request (1–6 destinations):** `~2–15 ms` on 512 MB Lambda vCPU.

---

## 5. Verification Checklist Before Enabling `FOG_DATA_MODE=live_ml` in AWS

1. Run `convert_h4_to_sqlite.py` against frozen `models/historical/artifacts/v1/` and confirm `model_identity == "fe262467bc763770b7e58019a7baf91f545353b569346d51021af1b66d170428"`.
2. After deploying, verify `GET /health` returns `"data_mode": "live_ml"` and `"model_available": true`.
3. Confirm CloudWatch cold-start max memory used stays comfortably below `512 MB`.
4. Keep `FOG_DWELL_APPROX_VALIDATED=false` until the connecting-train halt approximation is independently validated.

---

## 6. Notes for Future Model Swaps

All H4-specific logic is isolated behind `PredictionEngine` (`TrainedModelEngine` in `backend/app/engine.py`), `backend/app/h4_sqlite.py`, and `backend/app/features.py`. Replacing H4 later with gradient boosting, ensembles, or weather-aware models requires only implementing a new `PredictionEngine` subclass with no API schema or frontend changes.
