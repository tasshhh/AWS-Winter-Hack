# transitQ

**Indian Railways arrival-delay, 80% arrival-range, and connection/commitment risk prediction — built for the AWS Winter Hackathon (17–20 Dec 2026).**

**[Live App — transitQ](https://preview.dk120pxjdv85j.amplifyapp.com/)**

> `transitQ` is an independent, end-to-end ML and AWS serverless application, distinct from any existing rail "fog mode" listing on third-party sites.

## What it does

- **Live train lookup** by 5-digit train number via `POST /api/v1/trains/lookup`, range-gated to approved Indian Railways blocks (`11000-15999`, `19000-22999`, `54000-55999`, `64000-64999`) before any provider call, plus a curated quick-select inventory.
- **Predicts destination arrival delay** (not just the current delay), shows an empirical **80% historical arrival range** (`q10–q90`, IST), and assesses onward **connecting-train** or **personal-commitment** miss risk with explicit assumptions (transfer buffer, departure source).
- **Tracks one journey per browser origin** with cross-tab Web Locks, idempotent session creation (`Idempotency-Key`), server-owned monitoring deadlines (`monitoring.final_by`), and honest fail-closed degradation when data or models are out of scope.

## AWS serverless architecture

```
  Browser
    |
    v
  AWS Amplify Hosting ── React + Vite single-file UI
    |  HTTPS (exact-origin CORS)
    v
  API Gateway HTTP API ── throttled 10 req/s, burst 20
    |
    v
  Lambda fogmode-api ─────────────┐   Python 3.12, FastAPI via Mangum
  (29 s timeout, 24 s budget)     │   H4 SQLite + H6 U1 binary bundled in the ZIP
    |          |                  │
    |          v                  v
    |   RailRadar / OpenWeather   DynamoDB fogmode-state
    |   (live modes only)         single-flight cache, locks, atomic quota
    |                             & caps, 24 h sliding tracking sessions
    |                                 ^
  EventBridge rate(10 minutes) ──> Lambda fogmode-monitor (120 s)
```

| Component | Role |
| --- | --- |
| Amplify Hosting | Static single-file React/Vite UI (publicly accessible preview) |
| HTTP API Gateway | Public API, throttled 10 req/s, burst 20 |
| Lambda `fogmode-api` | FastAPI app: lookup, predictions, tracking; 29 s timeout, 24 s request budget with clean JSON 503s |
| Lambda `fogmode-monitor` | EventBridge `rate(10 minutes)` re-assessment of active sessions; alerts stored on the session |
| DynamoDB `fogmode-state` | Cache, single-flight locks, atomic quota counters, sessions, alerts, idempotency keys (TTL on) |
| RailRadar / OpenWeather | Live running status & schedules; next-stop and destination weather (display only) |

Everything sits in the AWS Free Tier at this scale: no paid NAT, no ECR container image, no Secrets Manager, no SNS.

## ML pipeline, benchmarks & engineering highlights

All numbers below are taken from tracked files in this repository.

- **Dataset (`V2.2`):** 1,787,116 observations → 6,306,552 usable prediction pairs across 64,755 journeys. Chronological whole-journey splits (Jan 1 / Jan 16 2026 IST cutoffs), boundary quarantine, an 8-feature allowlist, Northern Railway / North Central Railway / Delhi-NCR scope. → [V2.2 release](V2.2/Release/README.md)
- **Point delay model (`H4_s1_k10`):** hierarchical, shrunk historical-median predictor. On 1,518,787 Jan 1–15 validation pairs it cuts MAE by **30.15%** versus carry-forward (`M0`): **28.25 → 19.74 min**; median absolute error **15.00 → 9.78 min**. → [Historical model](models/historical/README.md)

  | Predictor | MAE | Median AE | P90 AE | Bias |
  |---|---:|---:|---:|---:|
  | Carry-forward (M0) | 28.25 | 15.00 | 69.00 | +19.62 |
  | Historical (H4_s1_k10) | 19.74 | 9.78 | 48.64 | +4.26 |

- **Scientific honesty (rejected models):** evaluated standalone CatBoost `G1`/`G4` (19.94–19.99 min validation MAE), an `H4 + G1 + G4` ensemble, and weather-residual models (`H5-A`/`H5-B`: slightly worse than H4 by 7.7–8.9s), and kept `H4` as the default rather than shipping added complexity without clear gain. → [Ensemble](models/ensemble/README.md) · [H5 evaluation](models/weather/h5/evaluation/README.md)
- **Empirical uncertainty (`H6 U1`):** 677,745 sorted calibration residuals across 6 scheduled-duration buckets (`h6_u1_v1.bin`, 5,421,960 bytes ≈ 5.42 MB) serve 80% arrival intervals and fixed-deadline exceedance probabilities using only the Python stdlib (`array` + `bisect_right`).
- **Zero-dependency Lambda serving:** `H4` compiled to a 22.67 MB read-only SQLite file with `0.0` max abs diff versus the Parquet reference across all 1,518,787 validation pairs. No `numpy` / `pandas` / `pyarrow` at runtime, ~50 ms cold verify, full-file SHA-256 checked before load, and fail-closed fallback to labelled carry-forward. Complete Lambda ZIP: 11.05 MB. → [Deployment handoff](backend/docs/MODEL_DEPLOYMENT_HANDOFF.md)

## Privacy, security & cost guardrails

For privacy and API-quota safety, the **public repository defaults keep every live feature switched off**:

| Default (template / repo) | Effect |
| --- | --- |
| `DataMode=fixture` | Simulated railway data; zero railway or weather requests |
| `H6Enabled=0` | No H6 intervals or empirical probabilities |
| `MonitorState=DISABLED` | No scheduled background monitor |
| Empty `NoEcho` API keys | `RailRadarApiKey` / `OpenWeatherApiKey` are never committed |

The live AWS deployment opts in explicitly through CloudFormation parameter overrides plus Lambda packaging: `DataMode=live_ml`, `H6Enabled=1` with the bundled H6 binary, provider keys passed from a local, uncommitted `.env`, and monitoring as the owner decides.

Additional guardrails:

- Hard app-level provider caps shared by all Lambdas via atomic DynamoDB counters (template defaults `AppRailCallCap=70`, `AppWeatherCallCap=200`).
- 24 h shared schedule cache for looked-up trains, 5-minute shared live-response cache, and 1 h negative caching of unsupported/cancelled lookups.
- Exact-origin CORS allowlist, one least-privilege IAM role, 7-day log retention, and the weather key kept out of logs.

## Development codename

`transitQ` was developed under the internal codename **Fog Mode**. Internal AWS resource names (`fogmode-app`, `fogmode-data`, `fogmode-state`, `fogmode-api`, `fogmode-monitor`), environment variables (`FOG_*`), browser storage keys (`fog-mode.*`), and historical dataset paths (`Fog_Mode_Expanded/`) intentionally keep the original identifier for deployment and checksum stability.

## Repository map

| Task | Location | Use |
| --- | --- | --- |
| Prepare railway inputs | [V2.2/Release](V2.2/Release/README.md) | Stage 2A observations, 2B prediction pairs and 2C journey splits |
| Select input columns | [Column policy](V2.2/Release/column_policy.json) | Exclude targets, identifiers and audit fields from model features |
| Check coverage | [Release review](V2.2/Release/review/) | Validation log, service gaps and weather keys |
| Rebuild railway data | [Expanded](Fog_Mode_Expanded/Expanded/) | Archived inputs and reconstruction code. Restore missing sources first |
| Inspect historical weather | [Weather V1 report](data/weather/weather_coverage_v1_20261218/REPORT.md) | Preserved inputs, collection cache and audit outputs |
| Historical delay model | [models/historical](models/historical/README.md) | H4 training, evaluation and validation results |
| Review timetable logic | [Timetable docs](docs/timetable/) | See also scripts/timetable and data/timetable |
| Trace earlier work | [Earlier V2 scripts](scripts/v2/) and [reports](docs/) | Northern Railway snapshot. Keep its IDs separate from V2.2 |
| Deploy the backend | [backend/infra/DEPLOY.md](backend/infra/DEPLOY.md) | Build, deploy and verify the two CloudFormation stacks |
| Integrate a client | [Frontend integration](backend/docs/FRONTEND_INTEGRATION.md) | API contract, tracking, lookup and error codes |
| Run the UI | [Frontend](frontend/README.md) | Standalone demo and backend fixture/live modes |

## Local quickstart

Frontend standalone demo (no backend, no API keys; Node 24):

```sh
cd frontend
npm ci
npm run dev        # Windows with restricted execution policy: npm.cmd run dev
```

Check your data checkout and the committed V2.2 release (read-only manifest check, then verifier):

```sh
python scripts/check_data_layout.py
python V2.2/Release/code/materialize.py
python V2.2/Release/code/verify.py
```

Historical model tests:

```sh
python -m pip install -r models/historical/requirements.txt
python -m unittest discover -s models/historical/tests -v
```

For backend-connected frontend modes see [frontend/README.md](frontend/README.md); for building and deploying the Lambda package see [backend/infra/DEPLOY.md](backend/infra/DEPLOY.md).
