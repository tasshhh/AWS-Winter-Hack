# Fog Mode · Filmstrip B · frontend V1.4 milestone 1

Run `npm ci`, then `npm run dev` from this directory using Node 24. On Windows with restricted PowerShell execution policy, use `npm.cmd` instead. `npm test`, `npm run lint` and `npm run build` validate and bundle the app. Vite defaults to localhost:5173; pass `-- --port 5173 --strictPort` to choose the port explicitly. No AWS account or API keys belong in the frontend.

## Standalone demo (default)

With no environment configuration, the original seven-train demo runs without any service calls. Open the default `dist/index.html` directly for an offline preview. Use a consistent localhost URL for dependable browser storage. The filmstrip, bundled photographs, typography, reduced-motion support and historical HTML samples remain unchanged.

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

**Development safety:** use offline mocked HTTP responses (as in `test-fixtures/backend.js`) or an independently verified local backend with `FOG_DATA_MODE=fixture` and `FOG_STORAGE=memory`. The backend at `ebf2bc0` implements both memory and DynamoDB storage; frontend mode alone does not prove which storage the server uses. Do not connect an unverified service or call live railway/AWS endpoints for frontend development.

The initial contract was checked against backend commit `ebf2bc00eb69df46556d0e1251a524c323034b3e`, specifically `FRONTEND_INTEGRATION.md`, `ADDING_TRAINS.md`, schemas, inventory and tracking handlers. During implementation the backend owner supplied `cd7953e1f930a14ef94757786bc239046337dfaf`; its monitoring and failure-cleanup contract was rechecked and adopted. **Backend integration now expects that revision or later.** This worktree does not include or modify the backend branch.

- Inventory uses `GET /api/v1/trains?include_stops=true`, including the returned ordered stops. Requests send station codes, never demo indices. `LKO` and `LJN` remain distinct. The boarding picker is the passenger's boarding date; the backend resolves the train's origin date, including overnight runs.
- Connections accept manual five-digit train numbers and 1–8 character station codes outside the primary inventory. `GET /api/v1/stations?q=` supplies suggestions, not a restriction. The backend decides assessment availability.
- `POST /api/v1/tracking` sends exactly `train_number`, `boarding_date`, `boarding_station`, `destination_station`, `commitment`. A personal commitment uses `buffer_minutes` and `priority`; a connection uses `buffer_minutes`, `connecting_train`, `connecting_station` and no priority field. No client ID, replay start, origin date or indices are sent.
- The backend result path never calls demo risk, Monte Carlo, alert thresholds or deduplication. ISO dates/times display in IST with their calendar day. Missing data stays unavailable; overdue stops are not shown as future ETAs. Live percentages are always hidden, even if a server mistakenly sends a simulated percentage. Fixture percentages are explicitly labelled demo.
- `alerts.new` supplies current notices; `alerts.recent` supplies history, including unknown-outcome responses. Persisted notices are cleared so reload does not replay them. Debug/model fields, raw errors, arbitrary advice and warning strings are discarded before persistence/rendering. Safe fixed passenger wording is selected from server-provided risk levels and structured flags; no risk is calculated locally.

The passenger-copy follow-up removes timetable/entry disclaimers, the blanket unverified-information notice, routine pending-departure/entered-time prose and delivery-channel explanatory notes. Actual stale-data notices, unavailable values, errors, server-owned risk/outcomes and demo/live labels remain. Removing explanatory copy does not enable or promise background notifications.

### Tracking and recovery

One backend journey is coordinated across tabs on the same browser profile **and origin** with Web Locks and `fog-mode.backend.tracking.v1`. Use a consistent hostname/port: localhost and 127.0.0.1 are separate browser origins. Storage or Web Locks failure blocks new tracking rather than risking duplicate sessions. Demo storage is not reused.

Reload restores via `GET /api/v1/tracking/{id}`, not POST. Only a confirmed `404 tracking_session_not_found` for a non-final session allows recreation. Other failures retain the last result and request. A creation request is recorded before POST. Structured backend POST errors (including 500/503) can be retried explicitly: `cd7953e` guarantees cleanup before returning them. An ambiguous timeout, lost response or proxy/network failure is **not retried automatically**, including after reload. The backend owner confirmed there is no idempotency key or create-recovery endpoint, so the user cannot safely cancel/recreate an ambiguous request without a handle. Recovery/idempotency remains a follow-up; no speculative contract is implemented.

New search does not cancel. Submitting a replacement requires explicit confirmation and successful DELETE of the previous session before a new POST. Failed cancellation retains the previous recovery record and result. Explicit Stop tracking sends DELETE and retains the result. Unsupported sessions are not persisted (the backend closes them).

While visible, the page refreshes on the server's `refresh_after_seconds` (minimum 60 seconds), serializes overlapping requests, and refreshes when returning to the tab. No background delivery is promised.

Server-owned stopping policy:

- Every tracking POST/GET supplies `monitoring.state`, `reason`, `final_by`, `session_closed`. The frontend does not infer finality from arrival time or commitment risk. Missing monitoring metadata blocks acceptance while preserving a cancellation handle.
- `state=final` stops polling and persists the final result. No cleanup GET/DELETE or recreation is performed. This includes `journey_completed`, `commitment_assessed` and `connection_outcome_established`.
- `active/connection_uncertain` keeps polling even after primary arrival; its server-provided deadline is shown. `final/monitoring_window_ended` stops and retains an explicitly unconfirmed outcome. No missed/feasible outcome is invented.
- A theoretically feasible transfer never claims the passenger boarded. Browser suspension is not background monitoring.

The backend's pre-departure `monitoring_window_minutes` is not reused as a stopping timeout. SNS and EventBridge remain mandatory for the final MVP but are not implemented or advertised here.

### Validation and known backend dependencies

`npm test` includes the original demo/commitment tests plus offline request, sanitization, inventory, persistence, cancellation, replacement, cross-tab exclusion, unavailable/unsupported responses, mode drift and bounded-finalization tests. Tests use no real backend, railway service or AWS.

The owner reports all six audited contract corrections resolved in `cd7953e`: stop departure/boarding metadata, uncovered destinations, passenger-safe warnings, fixture-only probabilities, unknown-outcome alert history and failed POST cleanup. `destination.prediction_status` now distinguishes available/overdue/completed/unavailable; the UI follows it. These contracts are exercised through offline mocks, not a real backend in this milestone.

Next integration gate: run against a verified local fixture/memory server at `cd7953e` or later. Fixture replay does not simulate connecting-train live status; connection-uncertain/final monitoring states must continue to use offline mocks. Lost-POST idempotency/recovery, real live-provider validation, AWS deployment and SNS/EventBridge delivery remain future work requiring approval.

## Credits

Photo credits are archival illustrations, separate from the selected journey. See Photo credits in the app and PHOTOS.md for attribution. Source Sans 3 is bundled under its included OFL. React, Motion, Tailwind CSS, Vite and Lucide are installed via npm. Design references include Almost Human Tech's filmstrip. OpenAI ChatGPT/Codex assisted with design and implementation. No generated imagery is bundled.

