# Fog Mode backend: handoff (19 Dec 2026, ~23:30 IST)

Written for a fresh agent that knows nothing about this project. Read it fully before touching anything.
Branch for the next piece of work: `tasshhh-any-train-lookup` (created from `main` at `eba7701`, nothing built on it yet).

## 1. What Fog Mode is

Hackathon entry (WeMakeDevs x AWS Winter Hackathon, 17-20 Dec 2026). It predicts how late an Indian Railways train will
be at the passenger's destination (not just how late it is now), mainly for Northern Railway / Delhi in winter fog, and warns
the passenger when a **connection** or a **personal commitment** (appointment) is at risk. The judges see a prerecorded
video plus the hosted site, so a reliable, honest, demonstrable product matters more than production polish.

Parts: **frontend** (React/Vite in `frontend/`, owned by other sessions, do not edit unless asked), **backend**
(`backend/`, Python 3.12 / FastAPI on AWS Lambda; this document), **H4 model** (a historical-median delay predictor built by a
separate model team; the backend only serves it), **data/ML pipeline** (`V2.2/`, `Fog_Mode_Expanded/`, `models/`; never touch).

## 2. Where things stand right now

| Area | State |
|---|---|
| Frontend | Done for the MVP. Protected Amplify preview https://preview.dk120pxjdv85j.amplifyapp.com (password, app `dk120pxjdv85j`, branch `preview`, job 3 SUCCEED 23:04 IST) runs against the live backend. One live no-commitment test passed (12454 NDLS->SBDR), session deleted. |
| Backend | Deployed and **live**: API https://mr88plo228.execute-api.ap-south-1.amazonaws.com, `/health` = `live_ml`, `model_available: true`, `demo_probabilities: false`. Code = `main` `eba7701`; Lambda `CodeSha256` `TJOnyPtesfkH9mUx1N8QudQikz6ai+Rf4qf+U9cSbKI=` on both functions. |
| H4 model | Bundled in the Lambda ZIP (`models/h4_v1.sqlite`, 23,769,088 B, sha256 `df9dd2f3f712243752e7ee295acec4909161be3c49659389fb88d57a0078c96a`, manifest identity `fe262467bc763770b7e58019a7baf91f545353b569346d51021af1b66d170428`), loaded with stdlib `sqlite3`, full-file SHA-256 check at load, fails closed to the carry-forward baseline. Used only for verified (current station, destination) pairs. |
| 10-minute monitor | **DISABLED** on purpose (owner decision). Alerts therefore refresh only when the app fetches a session. |
| SNS / email / SMS / push | Intentionally dropped. Browser push is a stretch goal. Do not implement SNS. |
| Offline tests | 315 pass on `main` (`eba7701`). 293 pass without the two numpy-based H4 test files. |
| Live inventory | 8 trains only (recorded from real provider responses): 12004, 12003, 12398, 12420, 12419, 12454, 12302, 12034. Any other number returns `unsupported_train`. **The next task changes this.** |

## 3. Backend architecture (what exists in `backend/app/`)

- `main.py` routes: `/health`, `/api/v1/trains`, `/api/v1/trains/{no}`, `/api/v1/stations`, `/api/v1/predictions`,
  `/api/v1/connections/assessments`, `/api/v1/tracking` (POST/GET/DELETE with `Idempotency-Key`), `/api/v1/usage`,
  V1.3 legacy adapter (fixture only). Pure-ASGI request-budget middleware.
- `service.py` `predict_journey`: finds the last OBSERVED halt, builds delays (H4 for verified pairs, otherwise labelled
  carry-forward), destination/overdue/completed logic, weather (next stop + destination only), commitment assessment, alerts.
- `connection_estimator.py`: connecting-train departure estimate (live lookup only for inventory trains inside a 180-min window).
- `risk.py`, `monitoring.py`, `monitor.py`, `tracking.py`: heuristic risk levels (provisional 30-min sigma, NOT calibrated),
  per-session alert de-duplication, server-side stopping rule, 24 h sliding sessions, Idempotency-Key lifecycle.
- `providers/`: `railradar.py` + `railradar_parser.py` (live), `openweather.py`, `fixture.py` (demo data).
- `quota.py`: `QuotaTracker` (billing period starts the **17th**, owner-confirmed, do not question) + `CappedQuota`
  (hard app-level cap; reserve is atomic and shared by all Lambdas through DynamoDB; refused calls are not counted).
- `cache.py`: single-flight cache with DynamoDB lock; running runs cached 5 min, completed 6 h, cancelled 1 h.
- `budget.py`: request time budget (24 s whole request + 2 s hard stop; primary 18 s; weather 4 s; connecting train 8 s).
- `registry.py` + `data/{trains,ml_pairs,station_coords,model_metadata}.json`: the supported-train inventory. `trains.json`
  stores stops as minutes after origin-date midnight IST; `ml_pairs.json` holds verified pairs (`train>0 and validation>0` in
  `V2.2/Release/review/pair_support.parquet`).
- `engine.py`, `h4_sqlite.py`, `features.py`: H4 serving (owned by the model agent; do not change the maths).
- `storage/dynamo.py`: one DynamoDB table `fogmode-state` (cache, locks, quota counters, tracking sessions, alerts, idempotency
  keys). boto3 client timeouts connect 2 s / read 4 s.

Modes (`FOG_DATA_MODE`): `fixture` (simulated, zero provider calls, 7 frontend-mock trains), `live_baseline`, `live_ml`.

## 4. AWS facts (account 102199089037, region ap-south-1, profile `fogmode`)

- Stacks: `fogmode-data` (DynamoDB `fogmode-state`, 10/10 provisioned, TTL on) and `fogmode-app` (`backend/infra/app.yaml`):
  Lambdas `fogmode-api` (29 s, 512 MB, python3.12 x86_64) and `fogmode-monitor` (120 s), HTTP API throttled 10 req/s burst 20,
  EventBridge rule `fogmode-monitor-every-10-min` (DISABLED), one least-privilege role, 7-day log groups.
- Settings now: `DataMode=live_ml`, `MonitorState=DISABLED`, `ModelPath=/var/task/models/h4_v1.sqlite`,
  `AppRailCallCap=50`, `AppWeatherCallCap=200`, `CorsOrigins=http://localhost:5173,http://127.0.0.1:5173,https://preview.dk120pxjdv85j.amplifyapp.com`.
  Provider keys are NoEcho stack parameters (`RailRadarApiKey`, `OpenWeatherApiKey`) stored as Lambda env vars; read them from
  `backend/.env` of the main worktree; never print or commit them.
- **Deploy rule (important):** `app.yaml` has a placeholder inline handler, so any stack update can reset the code to a 503
  stub. Always pass ALL parameters explicitly and always follow with `aws lambda update-function-code` for BOTH functions, then verify
  `CodeSha256` = base64(SHA-256 of the ZIP). Exact commands: `backend/infra/DEPLOY.md`.
- Build: `backend\infra\build_lambda.ps1 -ModelPath backend\dist\h4_v1.sqlite -ModelSha256 <..> -ModelIdentity <..>`. It validates
  the model first, never deletes the model, refuses a model path inside `dist\package`, and verifies the model inside the ZIP is
  byte-identical. Use `powershell -NoProfile -ExecutionPolicy Bypass -File ...` (scripts are blocked by default).

## 5. Rules and decisions the owner set (do not relitigate)

1. **Never call RailRadar or OpenWeather without asking the owner first, every single time, one call at a time. Never count
   loosely.** An unapproved repeat call earlier upset the owner. Offline tests with mocked transports are fine.
2. Railway budget: 500/month plan; owner's own cap of 30 manual calls (10 used, see ledger) plus the **app cap 50** for calls
   made by the deployed app (1 used by the live test). Weather cap 200 (owner raised it from 15). Do not change caps without asking.
3. Billing period starts on the 17th (final). Quota reset 2027-01-17.
4. Don't touch `frontend/`, the ML/preprocessing pipeline, `models/`, `V2.2/`, `Fog_Mode_Expanded/`, `data/`.
5. Don't merge to `main`, deploy, or change AWS without explicit approval each time. Push only to branches.
6. Stay inside the AWS free tier. No custom domain, no WAF, no Secrets Manager, no SNS (accepted for the MVP).
7. Accepted MVP limitations (do not report as bugs): heuristic risk levels; dwell approximation off; no API auth (protection =
   exact-origin CORS + throttling + caps); fixture demo trains aren't a verified timetable; keyed replay of an already-active
   session re-runs the assessment (409 cancelled/not-started doesn't drop it) and finished-key replay can show the initial
   prediction as final; synchronous DynamoDB calls can overrun the deadline (owner chose to skip).
8. The owner wants plain-language explanations and a question BEFORE any decision. Keep replies short.

## 6. API call ledger and quota

`backend/docs/API_CALL_LEDGER.md` lists the 10 manual railway calls (12004, 12003 x2, 12398, 12454, 12420, 12302, 12034 x2,
12419) and 1 weather call. Live provider counter (from `/api/v1/usage`, no provider call) after the live test: used 14 of 500,
app cap used 1 of 50. The provider's count (14) is higher than the ledger's 10 manual + 1 app = 11: some calls were made by other
sessions or the owner, which the ledger can't see. Treat the provider's own counter as the truth. Update the ledger for every call.

## 7. Environment and gotchas

- Windows, PowerShell 5.1 (no `&&`, no heredocs). Python 3.14 locally; Lambda is 3.12 (stdlib only for the model).
- A throwaway worktree at `%TEMP%\fog-merge-main` was used for builds (its `backend\.venv` is a junction to the main worktree's
  venv `C:\Users\tanis\.copilot\copilot-worktrees\AWS-Winter-Hack\tasshhh-solid-funicular\backend\.venv`). Make your own worktree/clone;
  do not rely on the TEMP one.
- Run tests: `cd backend; python -m pytest -q -p no:cacheprovider .` The two `test_h4_*` files need numpy/pandas/pyarrow
  (a venv exists at `%TEMP%\fog-analysis-venv`; put its `Lib\site-packages` on `PYTHONPATH`). moto concurrency tests can hang: use a timeout.
- AWS CLI needs PATH refreshed each shell call: `$env:Path=[Environment]::GetEnvironmentVariable('Path','Machine')+';'+[Environment]::GetEnvironmentVariable('Path','User')`.
- `git push` sometimes fails with "remote-https is not a git command" when PATH was altered; rerun in a clean shell.
- Commit with `git -c core.autocrlf=true commit` and the trailer `Co-authored-by: Copilot App <223556219+Copilot@users.noreply.github.com>`.
- Never commit `.env`, venvs, ZIPs, `backend/dist`, caches.
- An offline replay-provider experiment exists only as a local commit `ac8f0d5` on local branch `tasshhh-fog-mode-replay` (worktree `...\tasshhh-replay`); it is paused, not pushed, not in main. Its `Recording.to_train()` idea (build a registry `Train` from a provider response) is relevant to the next task.

## 8. Next task: let passengers type any train number

Goal (owner): instead of choosing from the 8-train dropdown, a passenger types a 5-digit train number; the backend makes a
RailRadar call, learns the train's route/schedule from the response, and produces a prediction.

My understanding of what that involves (design notes, nothing built):

1. **Where the data comes from.** `GET trains/{no}/live?date=` already returns the full halt list with scheduled times
   (even for not-started runs and future dates; cancelled runs return no route; confirmed in the fixtures). So one call can
   both discover the route and give the live status. A typo'd or non-running number costs a call too: cache negative results
   (e.g. 1 h) and validate format first.
2. **Dynamic registry.** Today `Registry.from_files()` is static. Needed: build a `Train` from a provider response (minutes after
   origin midnight, halts only, correct day offsets for overnight trains), cache it (DynamoDB, ~24 h) and look it up before
   falling back to `unsupported_train`. `parse_live_status` + `service.py` already work off the provider's halts and schedule.
3. **Model coverage.** `ml_pairs.json` covers only the 8 trains. A new train has no verified pairs, so it gets the labelled
   carry-forward baseline (an accepted, honest outcome) unless verified pairs are shipped for it. `V2.2/Release/review/pair_support.parquet`
   has ~149k verified pairs for ~2,000 trains; it cannot be read inside Lambda as-is (no pandas). Option: a compact precomputed
   file (sqlite/json) of verified pairs, bundled in the ZIP. This needs the model agent's OK and is optional for the first cut.
4. **Weather.** `station_coords.json` has 44 stations only; unknown stations simply get no weather (provider coords exist in
   responses: `train.source/destination lat/lng` and maybe per-stop; check before relying).
5. **Cost/abuse.** Every new train/date = 1 railway call against the app cap of 50, the API has no auth, and a bot could drain
   it in seconds. Needs: strict input validation, a per-day cap for *new discovery* calls (separate from the 50), negative
   caching, and probably a lower request budget for discovery. Decide the cap with the owner.
6. **Frontend contract.** The frontend currently loads inventory from `/api/v1/trains`. A free-text field needs a way to ask the
   backend (e.g. `GET /api/v1/trains/{no}` that may trigger discovery, or a `POST /api/v1/trains/lookup`) and clear errors:
   `unsupported_train`, `train_cancelled`, `train_not_started`, `date_out_of_range`, quota/cap reached. Coordinate with the
   frontend session (name: "Fog Mode integration plan" / hosting session); document in `FRONTEND_INTEGRATION.md`.
7. **Dates.** Live window is today-2d..tomorrow (`date_out_of_range`). Overnight trains: `boarding_date` resolves to `origin_date`
   with the stop's day offset.

Questions to ask the owner before coding (they want to decide each): per-day cap for discovery calls; whether unknown trains may
use baseline only or whether to ship verified pairs; whether to restrict to a train-number allow-list (e.g. Northern Railway
ranges) to limit waste; development approach below.

## 9. Fixture vs live while developing (my recommendation)

Do **not** switch the deployed backend back to fixture: the live site is working, the hosted frontend is built for live and would
reject a fixture backend, and a flip means two redeploys for no gain. Develop and test the new feature **offline**: mocked
provider transports with the existing recordings (`backend/tests/fixtures/railradar_live_*.json`) cost zero quota; add a recording
of one *new* train only after the owner approves that single call. Deploy to AWS only when the feature is tested, merged with approval,
and the frontend is ready. If a live check is wanted, ask for exactly one call at a time.

## 10. Useful references in the repo

`backend/docs/FRONTEND_INTEGRATION.md` (contract incl. addendum), `DYNAMODB.md`, `ADDING_TRAINS.md`, `API_CALL_LEDGER.md`,
`MODEL_DEPLOYMENT_HANDOFF.md`, `backend/infra/DEPLOY.md`, `backend/tests/` (315 tests; `test_request_budget.py`,
`test_audit_fixes.py`, `test_caps.py`, `test_packaging.py` show the newest patterns).

## 11. Decisions made on 19 Dec 23:57 (owner + model agent), for the any-train-lookup work

1. **When H4 may be used for a newly typed train** (owner chose the recommended rule): use H4 only when ALL hold: the train is in
   `model_metadata.json` with a canonical type; both the current and destination stations have zones in the metadata AND those
   zones are inside the validated scope (Northern Railway `NR`, North Central Railway `NCR`, Delhi-NCR; note e.g. `LJN` is `NER`
   and is NOT in scope); the current stop is not the origin and the destination is not the terminal (existing rules stay).
   Everything else gets the labelled carry-forward estimate. Do not run H4 on pan-India corridors outside that scope.
   The existing `ml_pairs.json` gate stays as the first-choice path for the 8 known trains; the new rule extends it to
   unverified pairs inside the scope. Confirm the exact zone set against `model_metadata.json` `station_zones` before coding.
2. **No confidence label** in the API or UI (owner decision). `selected_level` / `selected_journey_count` stay internal in
   `debug.diagnostics` (already emitted by `engine.py`). Never expose them as confidence or accuracy.
3. Model agent's facts (session "H4 backend integration"): H4 validation (1,518,787 pairs, MAE 19.7352 vs 28.2535 carry-forward)
   included 109,159 pairs with no train-specific history (L1=0) and still beat carry-forward (25.63 vs 33.37) inside NR/NCR/Delhi-NCR;
   `L5`-only selections are unvalidated at the approved setting; L4 carries a +15.75 min bias. H4 is a heuristic, not calibrated.
4. Still undecided (ask the owner before coding): the per-day cap for NEW train-discovery railway calls (separate from the app cap of 50),
   whether to restrict typed numbers to an allow-list, and the frontend endpoint shape.
5. Do not change `engine.py`, `h4_sqlite.py`, `features.py` or any model file; only the pair gate in `service.py` and the registry change.

### Owner decisions, 20 Dec 00:05 IST
- **App railway call cap: 70** (was 50). Change it in `app.yaml` default `AppRailCallCap` and at the next deployment only; the deployed value is still 50 until then. No separate per-day discovery cap (owner: the app cap is the limit). Weather cap stays 200.
- **Typed train numbers are limited to these ranges only** (anything else is rejected BEFORE any provider call, with a clear message):
  `11000-15999`, `19000-22999` (express/superfast), plus `54000-55999` and `64000-64999` (passenger). Basis: blocks in which the model has
  history (V2.2 `pair_support.parquet`, read-only). Configure as a setting (e.g. `FOG_ALLOWED_TRAIN_RANGES`), default exactly the list above.
- Inventory trains (the 8 recorded ones) always remain allowed even if outside these ranges.
