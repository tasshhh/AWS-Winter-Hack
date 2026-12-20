# transitQ frontend and backend integration

Run `npm ci`, then `npm run dev` from this directory using Node 24. On Windows with restricted PowerShell execution policy, use `npm.cmd` instead. `npm test`, `npm run lint` and `npm run build` validate and bundle the app. Vite defaults to localhost:5173; pass `-- --port 5173 --strictPort` to choose the port explicitly. No AWS account or API keys belong in the frontend.

## Standalone demo (default)

With no environment overrides, the seven-train demo runs without service calls. Run `npm run build` before opening `dist/index.html` offline. Use a consistent localhost URL for browser storage. For a shared demo across modes, choose **12004, New Delhi (NDLS) to Kanpur Central (CNB)**.

The standalone and backend fixture replays use five illustrative stops for 12004 and 12003, including Lucknow Charbagh (LKO). The recorded routes use nine stops and Lucknow Junction (LJN). These are different stations. Use each inventory’s own times and station codes. The [backend guide](../backend/docs/FRONTEND_INTEGRATION.md) describes live schedule lookup.

Try train 12004 from New Delhi to Kanpur Central, 12003 for recovery or 12230 overnight. Times are IST. Sample runs, dates, halts, delays, weather and estimates are illustrative and unsuitable for travel planning. The selected date labels a replay starting at search time, including past and future dates. The replay advances every 10 minutes and now retains its final simulated arrival and commitment result. Stop tracking freezes the demo; New search alone retains it. Replacing an active demo requires confirmation. A submitted search saves the demo trip in `fog-mode.demo.v1`; the existing `fog-mode.demo.alerts.v1` history key remains separate.

## Onward commitments

Choose a connecting train (automatically 5/5), personal commitment (1–5), or no commitment. The demo sample button fills only the train fields. Enter dates/times in IST and travel/transfer buffer in minutes. Defaults: 15 minutes for same-station connections, 30 minutes for personal commitments; editable. Different-station transfers require fresh entry of the total buffer, including travel between stations and time to board. Changing the destination or connecting station to a different-station transfer clears the buffer; the existing required field must be filled again. There is no confirmation checkbox. Unchanged pairs and changes back to a same-station transfer preserve the current entry. No maps or navigation are implied.

The demo runs 4,000 reproducibly seeded synthetic arrival samples with an assumed 30-minute normal residual standard deviation. The miss probability is the fraction arriving after the commitment date/time minus the buffer; priority only selects alert thresholds. These are illustrative, not calibrated predictions. Warnings/critical thresholds in percent by priority: 1: 60/85, 2: 45/75, 3: 30/60, 4: 20/45, 5: 10/30. The UI keeps the last five alerts and alerts on a level change or a 10-point change relative to the last notification when risk is elevated. Reassess every 600 seconds while the app is open. Browser storage preserves the trip and deduplication history for the latest trip. No actual Railway API calls, push, SMS or background monitoring are made.

## Backend fixture and live integration

Copy `.env.example` to `.env.local` and restart Vite, or set environment variables before starting/building:

| Variable | Default | Meaning |
| --- | --- | --- |
| `VITE_JOURNEY_MODE` | `standalone` | `standalone` or `backend`; no automatic fallback |
| `VITE_API_BASE` | `http://127.0.0.1:8000` | Service URL, configurable independently of Vite's port |
| `VITE_BACKEND_MODE` | `fixture` | Expected server mode: `fixture` or `live` |

The monitoring window is configured **on the backend** with `FOG_MONITOR_WINDOW_MIN` (default 60 minutes), not a client-side guess. The frontend displays the returned `monitoring.final_by` and follows the server's final state.

The service chooses the actual mode through `data_mode` (`fixture`, `live_baseline`, `live_ml`). The frontend validates this against the configured expectation both when loading inventory and when accepting an assessment. Changing browser configuration does not turn fixtures into live data. Mode mismatches are blocked; the last result and cancellation handle remain available. Backend builds must be served over HTTP(S), not `file://`.

**Development safety:** use offline mocked HTTP responses (as in `test-fixtures/backend.js`) or an independently verified local backend with `FOG_DATA_MODE=fixture` and `FOG_STORAGE=memory`. Frontend mode alone does not prove which storage the server uses. Do not connect an unverified service or call live railway/AWS endpoints for frontend development.

- Inventory uses `GET /api/v1/trains?include_stops=true`, including the returned ordered stops. Requests send station codes, never demo indices. `LKO` and `LJN` remain distinct. The boarding picker is the passenger's boarding date; the backend resolves the train's origin date, including overnight runs.
- Destination choices accept `ml`, `baseline_only` and `terminal_carry_forward`; `none`, missing and unrecognized coverage are not guessed to be supported. The default is the last eligible downstream stop. Boarding choices are not filtered by coverage. No downstream choice produces an explicit passenger message and blocks submission.
- Live boarding dates use IST today and the selected stop's **departure-based `boarding_day_offset`**, shifting the origin window (today minus two through today plus one) to the passenger's boarding day. Bounds refresh on focus/visibility and every minute, and are checked again at submission. Station changes never silently change the selected date. Missing offset metadata blocks live submission with a reload message. Fixture and standalone replay retain their existing broad date range.
- Connections accept manual five-digit train numbers and 1–8 character station codes outside the primary inventory. `GET /api/v1/stations?q=` supplies suggestions, not a restriction. The backend decides assessment availability.
- `POST /api/v1/tracking` sends exactly `train_number`, `boarding_date`, `boarding_station`, `destination_station`, `commitment`. A personal commitment uses `buffer_minutes` and `priority`; a connection uses `buffer_minutes`, `connecting_train`, `connecting_station` and no priority field. No client ID, replay start, origin date or indices are sent.
- The backend result path never calls demo risk, Monte Carlo, alert thresholds or deduplication. ISO dates/times display in IST with their calendar day. Missing data stays unavailable; overdue stops are not shown as future ETAs. Simulated percentages are hidden outside fixture mode, and live empirical risk is shown only when validated under the H6 contract below. Fixture percentages are explicitly labelled demo.
- `alerts.new` supplies current notices; `alerts.recent` supplies history, including unknown-outcome responses. Persisted notices are cleared so reload does not replay them. Debug/model fields, raw errors, arbitrary advice and warning strings are discarded before persistence/rendering. Safe fixed passenger wording is selected from server-provided risk levels and structured flags; no risk is calculated locally.

### H6 arrival range and empirical commitment risk (`live_ml`)

When the backend returns an eligible `live_ml` assessment (`supported: true`, `stale: false`, `journey_status: "in_progress"`, `destination.prediction_status: "available"`, `destination.actual_arrival: null`, valid `destination.model_arrival`):

- **Historical 80% arrival range:** `passengerAssessment()` accepts `destination.prediction_interval` only when `method === "h6_u1_duration"`, `nominal_coverage === 0.8`, and `lower <= upper` are valid ISO timestamps (including journeys without a commitment). The Predicted arrival card keeps the primary ETA prominent and displays the nearest-minute IST range (`HH:MM–HH:MM IST`, or `D Mon, HH:MM–D Mon, HH:MM IST` on IST midnight rollover) without clipping past lower bounds; when `lower` precedes `generated_at`/`prediction_as_of`, it notes that the historical lower bound is in the past.
- **Empirical commitment risk:** `passengerAssessment()` accepts whole-integer `miss_probability_percent` (`0..100`) only when `data_mode === "live_ml"`, `available === true`, `risk_level` is active (`normal`/`warning`/`critical`), `probability_kind === "h6_empirical_fixed_deadline"`, matching `risk_basis` (when present on raw server payloads; never projected onto the returned object), valid `latest_safe_station_arrival`, and for connections an active `departure_state` (not `departed`/`unconfirmed`) with valid `departure.used`. Displayed values format `0` as `<1%` and `100` as `>99%`, keep server-owned risk tiers untouched, tailor copy separately for connections vs. personal commitments, and fail closed to existing fallback copy on `live_baseline`, stale, completed, settled, or malformed payloads.
- **Historical alert estimates:** `alerts.new` and `alerts.recent` retain validated integer probabilities only when paired with a valid timestamp `at` and a mode-appropriate `probability_kind` (`h6_empirical_fixed_deadline` for `live_ml`, `demo_simulated` for `fixture`), rendering historical estimates alongside each alert timestamp.

### Train number lookup

Backend-live mode keeps the supported-train dropdown and adds a separate five-digit
field with **Look up train**. Typing, focus and Enter in the field never perform
lookup or submit a journey; activate the button (mouse or keyboard) explicitly.
Each activation sends at most one `POST /api/v1/trains/lookup` with only
`{"train_number":"12309"}`. The first lookup deliberately omits the optional origin
date and never supplies a tracking idempotency key. Backend ranges remain
authoritative; a five-digit number is not a guarantee of support.

The request is serialized, disabled in flight, times out after 35 seconds and is
never automatically retried. Editing the number or journey while it is pending
invalidates its result; leaving the form aborts its transport. Aborting cannot
undo a server request already received. A later deliberate retry may spend
another provider call. This UI does not promise free tracking on different dates
or outside the backend's status-cache window.

Successful `ScheduleOut` responses are checked for matching train identity,
station names/codes, unique ordered stops, coverage and boarding offsets before
being selected and added without duplicate train numbers. No eligible downstream
destination blocks tracking. Invalid responses and safe fixed error messages
leave the prior selection intact; raw warning/error diagnostics are not rendered.
Lookup does not create, cancel, replace or persist a tracking session. Passengers
keep their selected boarding date, with departure-offset live bounds applied once
the stops are available. Tracking still sends the original `boarding_date` payload.
No alternative-origin-date retry UI was added.

Standalone remains the separate seven-train offline demo; backend-fixture also
retains its seven-train inventory without exposing network lookup. The new feature
is only enabled in backend-live mode after its inventory has loaded successfully.

The [lookup tests](integration/lookup.spec.js) use an illustrative 12309 schedule based on the recorded 12420 route. Run `npm.cmd run test:lookup` and `npm.cmd run test:live` with the local Vite configuration in the [testing guide](../docs/testing.md). These tests intercept provider-facing requests in the browser.

### Tracking and recovery

One backend journey is coordinated across tabs on the same browser profile **and origin** with Web Locks and `fog-mode.backend.tracking.v1`. Use a consistent hostname/port: localhost and 127.0.0.1 are separate browser origins. Storage or Web Locks failure blocks new tracking rather than risking duplicate sessions. Demo storage is not reused.

Each genuinely new tracking operation gets a random UUID `Idempotency-Key`. The immutable request and key are saved together before POST. Lost responses, timeouts, reloads and explicit **Retry tracking** use that same saved pair. All requests wait up to 35 seconds: the 29-second Lambda / 30-second HTTP Gateway limit plus transport margin. `409 request_in_progress` retries at most twice (after 1 and 2 seconds); exhaustion preserves the operation for a later retry. Network and temporary errors wait for an explicit retry or reload instead of looping. Non-JSON gateway503/504 responses remain ambiguous, never definitive rejections.

Structured `409 train_cancelled` and `409 train_not_started` get distinct passenger messages. Definitive rejection of initial creation without a known handle clears the rejected operation without retrying; a corrected request receives a fresh key. Structured date-range errors behave similarly. Refresh rejection pauses automatic polling but retains the existing assessment, handle, key and safe cancellation. The actual date-range contract is also handled: HTTP200 `supported:false` / `unsupported_reason.code=date_out_of_range` closes tracking and shows date guidance, without polling or DELETE.

If the original creation response was lost, a later rejection cannot establish whether a session exists. Keep the key, request and stop intent until the service supplies a handle or final state.

The [backend request budget](../backend/app/budget.py) limits the whole request to 24 seconds by default. The browser allows 35 seconds. A timeout can still leave an operation unresolved. Retry with the original key.

Once a handle is known, reload restores via `GET /api/v1/tracking/{id}`. A confirmed `404 tracking_session_not_found` retries POST with the **same key**, allowing the backend to distinguish expiry from a stopped or finished journey. `409 tracking_stopped` is final and never silently starts a new session. Replayed final responses remain final. A key/body conflict pauses recovery and replacement without changing the saved operation. Legacy saved sessions without keys can still refresh by handle; legacy *ambiguous* creations without a handle remain blocked because a new key cannot make an old unknown POST safe.

New search does not cancel. Submitting a replacement requires explicit confirmation and successful cancellation before a fresh keyed POST. An ambiguous keyed creation is recovered first so it can be cancelled. Stop intent is persisted before recovery/DELETE; an interrupted stop is retried as a stop after reload, never as a missing-session restart. Failed cancellation retains the result and recovery record. Explicit Stop tracking retains the result. Unsupported sessions are not persisted (the backend closes them).

While visible, the page refreshes on the server's `refresh_after_seconds` (minimum 60 seconds), serializes overlapping requests, and refreshes when returning to the tab. No background delivery is promised.

Server-owned stopping policy:

- Every tracking POST/GET supplies `monitoring.state`, `reason`, `final_by`, `session_closed`. The frontend does not infer finality from arrival time or commitment risk. Missing monitoring metadata blocks acceptance while preserving a cancellation handle.
- `state=final` stops polling and persists the final result. No cleanup GET/DELETE or recreation is performed. This includes `journey_completed`, `commitment_assessed` and `connection_outcome_established`.
- `expires_at` is storage metadata, not a frontend stopping deadline.
- `active/connection_uncertain` keeps polling even after primary arrival; its server-provided deadline is shown. `final/monitoring_window_ended` stops and retains an explicitly unconfirmed outcome. No missed/feasible outcome is invented.
- A theoretically feasible transfer never claims the passenger boarded. Browser suspension is not background monitoring.

The backend's pre-departure `monitoring_window_minutes` is not reused as a stopping timeout. SNS has intentionally been dropped. The frontend does not promise background notifications.

### Local run and verification

From the repository root, start the backend in one PowerShell window (no `.env` copy is needed):

```powershell
Set-Location backend
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:FOG_DATA_MODE = "fixture"
$env:FOG_STORAGE = "memory"
$env:RAILRADAR_API_KEY = ""
$env:OPENWEATHER_API_KEY = ""
$env:FOG_MODEL_PATH = ""
$env:AWS_EC2_METADATA_DISABLED = "true"
$env:CORS_ORIGINS = "http://localhost:5173,http://127.0.0.1:5173"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In a second window, from the repository root:

```powershell
Set-Location frontend
npm.cmd ci
$env:VITE_JOURNEY_MODE = "backend"
$env:VITE_BACKEND_MODE = "fixture"
$env:VITE_API_BASE = "http://127.0.0.1:8000"
npm.cmd run dev -- --host localhost --port 5173 --strictPort
```

Open `http://localhost:5173`. Stop only your own servers with Ctrl+C. Keep the hostname consistent for shared tracking storage.

| Check | Command (frontend directory unless noted) | Coverage |
| --- | --- | --- |
| Offline frontend | `npm.cmd test` | Demo/commitment regressions, projection, keyed recovery, bounded retries, stop intent, mocked final/uncertain states |
| Lint / build | `npm.cmd run lint`; `npm.cmd run build` | React source / single-file production bundle |
| Real HTTP | `npm.cmd run test:api` | Requires verified fixture/memory backend on 8000; inventory, priorities 1–5, connections, overnight dates, alerts, replay, stop, failures |
| Browser service contract | `npx.cmd playwright install chromium`; `npm.cmd run test:browser` | Requires backend; **stop Vite first** so the isolated native-ES-module test host can own localhost:5173. Actual browser CORS, Web Locks, storage, lost real response recovery; injected409 is labelled separately. This is not React-app E2E |
| React app E2E | `npm.cmd run test:e2e` | Requires actual backend and Vite app in backend mode; form/results, priorities, transfers, tabs, replacement, fault recovery, desktop/mobile screenshots, restoration, 600-second timer with real GET. Also runs against `npm.cmd exec vite -- preview --host localhost --port 5173 --strictPort` after a backend-mode build |
| Clock-controlled fixture E2E | `npm.cmd run test:fixture-clock` | With the ordinary backend stopped, run `backend\.venv\Scripts\python.exe frontend\integration\fixture_clock_server.py` from the repository root. Real FastAPI fixture/memory logic with only its clock controlled, on8000; app remains on5173. Covers final arrival/commitment and bounded uncertain monitoring. Test host only, not a production command |
| Standalone offline E2E | `npm.cmd run test:standalone` | Build with `VITE_JOURNEY_MODE=standalone` first; opens `dist/index.html` using `file://` in an offline browser context. Tests restoration, stop and final demo replay with no HTTP requests |
| Mocked live inventory E2E | `npm.cmd run test:live` | Start Vite with backend/live and API base `http://127.0.0.1:8000`. All API responses are intercepted; non-local traffic is blocked. Eight-train metadata comes from checked-out backend `app/data/trains.json` and `ml_pairs.json`, mirroring registry coverage/offset rules. Includes desktop/tablet/mobile, long-distance tails, structured rejections, dates, commitments and missing weather. No live provider calls |
| Backend offline | From backend, install `requirements-test.txt` in the test environment and run `python -m pytest -q -rs tests` | Includes H4 test dependencies. Missing local artifacts produce explicit skips. |
| H6 and lookup | `npm.cmd run test:h6` and `npm.cmd run test:lookup` | Mocked API responses. See [test setup](../docs/testing.md) for Vite mode and private acceptance. |

For deterministic browser checks, stop the ordinary local API first. From `frontend/` run `..\backend\.venv\Scripts\python.exe integration\fixture_clock_server.py`. The local clock starts at noon IST on 19 December 2026. Start Vite in backend fixture mode in a second terminal and run `npm.cmd run test:e2e` followed by `npm.cmd run test:fixture-clock` in a third. A normal wall clock can settle the recorded journey before a test starts. Keep the clock harness local.

App screenshots go into ignored `frontend/test-results`, or the directory named by `FOG_EVIDENCE_DIR`. The timer test advances only the browser clock, not fixture data or backend decisions. Browser tests use fresh isolated profiles, not user browser data.

**Fixture replay limitation.** A same-key replay after a completed GET can retain final monitoring while returning the initial journey assessment. Check the monitoring state before enabling refresh or stop controls.

Fixture replay does not reproduce live observed connecting departures. Server clock controls verify fixture finality and an unconfirmed connection window; confirmed-departure outcomes, unavailable live data and mode drift retain offline mock coverage. Transport loss/503/409 injections are distinguished from ordinary fixture responses in the tests and handoff. No live-provider, AWS, model, SNS or EventBridge integration is included.

## Credits

Photo credits are archival illustrations, separate from the selected journey. See Photo credits in the app and PHOTOS.md for attribution. Source Sans 3 is bundled under its included OFL. React, Motion, Tailwind CSS, Vite and Lucide are installed via npm. Design references include Almost Human Tech's filmstrip. OpenAI ChatGPT/Codex assisted with design and implementation. No generated imagery is bundled.

