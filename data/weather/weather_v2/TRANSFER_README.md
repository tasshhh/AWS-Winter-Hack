# Fog Mode Weather V2 Transfer Archive (`Fog_Mode_Weather_V2_Transfer.zip`)

Complete transferable bundle for the `weather_v2_forecasts_20261219` causal weather feature release
(archived DWD `icon_global` Open-Meteo Previous Runs forecasts + static Nov 2025 NTES PTT route
weather + lagged Weather V1 METAR observations for Delta in {0m, 30m, 60m}, covering strictly
permitted `train` [3,108,366 rows] and `validation` [1,518,787 rows] splits).

No sealed `test/`, `boundary_quarantine/`, or `targets/` data, credentials, or caches are included.

---

## 1. Where to Extract

Extract this archive directly into the **root directory of your `tasshhh/AWS-Winter-Hack` checkout**
so that its repository-relative layout lands at:

- `scripts/weather_v2/` (complete pipeline, tests, requirements, and context comparison utility)
- `data/weather/weather_v2_forecasts_20261219/` (docs, reports, crosswalks, all 92 raw forecast cache
  batches + metadata, hourly forecast store, PTT route store, all train/validation sidecar Parquets,
  and all separated audit Parquets)

Example (PowerShell from repo root):
```powershell
Expand-Archive -Path Fog_Mode_Weather_V2_Transfer.zip -DestinationPath . -Force
```
Example (Linux/macOS from repo root):
```bash
unzip -o Fog_Mode_Weather_V2_Transfer.zip -d .
```

*(You may delete `TRANSFER_README.md` from your repo root after extraction so it stays untracked.)*

---

## 2. Existing Repository Dependencies Required

All static upstream inputs are already Git-tracked in `tasshhh/AWS-Winter-Hack` (`origin/main`):
- `V2.2/Release/review/weather_crosswalk.csv`
- `V2.2/Release/column_policy.json`
- `data/weather/weather_coverage_v1_20261218/output/station_crosswalk.csv`
- `data/weather/weather_coverage_v1_20261218/output/observations.parquet`
- `Fog_Mode_Expanded/Expanded/inputs/indianrailways-gtfs.tar.gz` (Nov 2025 NTES PTT)

Local-only (gitignored) input required on the destination machine:
- Materialized V2.2 railway prediction context Parquets for **train** (40 files) and **validation**
  (39 files) under `V2.2/Release/context/{train,validation}` (or a custom directory configured below).

Install Python dependencies (validated on Python 3.14.6; compatible with Python 3.12+):
```powershell
py -m pip install -r scripts\weather_v2\requirements.txt
# Linux/macOS: python3 -m pip install -r scripts/weather_v2/requirements.txt
```

---

## 3. Configuring the Railway Context Path

By default, `scripts/weather_v2/config.py` resolves repository-relative paths:
- `V2.2/Release/context`
- `data/weather/weather_coverage_v1_20261218`

If your locally materialized railway context (or Weather V1) resides outside the checkout, set the
explicit environment variable override before running scripts:

```powershell
# PowerShell
$env:FOG_MODE_V22_CONTEXT_ROOT = "<PATH_TO_V22_CONTEXT_ROOT>"
# Optional if Weather V1 is external:
# $env:FOG_MODE_WEATHER_V1_ROOT = "<PATH_TO_WEATHER_V1_ROOT>"
```
```bash
# Linux/macOS
export FOG_MODE_V22_CONTEXT_ROOT="/path/to/V2.2/Release/context"
```

---

## 4. Running the 21-vs-24-Column Context Compatibility Comparison

Before using these weather sidecars with a newly materialized 24-column context on your second
device, verify bit-for-bit equivalence on the 9 Weather V2 context fields across `train` and
`validation` using the standalone read-only comparator:

```powershell
py -B scripts\weather_v2\compare_context_compatibility.py `
    --root-a <PATH_TO_21COL_CONTEXT_ROOT> `
    --root-b <PATH_TO_24COL_CONTEXT_ROOT> `
    --out data\weather\weather_v2_forecasts_20261219\output\context_compatibility_report.json
```
Exit code `0` and `"equivalent": true` confirms all `sample_id`s, split assignments, timestamps,
stations, delays, and scheduled segment durations match identically (meaning no weather rebuild is
required). If you only have the 24-column context on the second device, Step 5's `validate_weather.py`
will independently verify every single `sample_id`, timestamp, and feature value directly against
that 24-column context.

---

## 5. Verifying the Transferred Weather Release (Offline ? 0 API Calls)

Run from the repository root:
```powershell
# 1. Cross-platform synthetic regression tests (15 tests)
py -B -m unittest discover -s scripts\weather_v2\tests -v

# 2. Verify SHA-256 hashes of all 92 raw Open-Meteo cache batches (0 HTTP calls)
py -B scripts\weather_v2\collect_previous_runs.py --offline

# 3. Run full independent dataset-level & 2,508-row stratified validation against your local context
py -B scripts\weather_v2\validate_weather.py
```
Expected: `Ran 15 tests ... OK` and `ALL VALIDATION CHECKS PASSED=True` with `0` discrepancies.

---

## 6. Using the Generated Sidecars for Model Training (W0?W6)

Every sidecar folder mirrors the exact 40 `train/` and 39 `validation/` partition filenames of
`V2.2/Release/context/{split}/` and joins **1:1 on `sample_id` (`int64`)**:

- **W0 / W1:** Railway 8-feature allowlist (`V2.2/Release/code/features.py`) [+ calendar features]
- **W2:** Join `output/forecast_features/{split}/<part>.parquet` (select W2 column list from
  `output/feature_contract_v2.json` ? 13 current-station + 3h trend + derived predictors)
- **W3:** Join `output/forecast_features/{split}/<part>.parquet` (all 38 forecast predictors)
- **W4:** Also join `output/route_features/{split}/<part>.parquet` (10 midpoint R1 + 8 optional R2
  multi-point route predictors)
- **W5:** Also join `output/metar_delta_30m/{split}/<part>.parquet` (18 primary lagged METAR predictors)
- **W6:** Swap `metar_delta_30m/` with `metar_delta_0m/` and `metar_delta_60m/` for latency sensitivity

**Important rules:**
- Never feed `sample_id` or anything under `output/audit/` into ML predictors.
- Preserve `NULL` / `NaN` values natively in tree models (never impute missing METAR visibility from
  forecasts or treat missing weather as clear sky).
- Consult `data/weather/weather_v2_forecasts_20261219/output/feature_contract_v2.json` for exact
  column lists, data types, units, and live-inference parity caveats.
