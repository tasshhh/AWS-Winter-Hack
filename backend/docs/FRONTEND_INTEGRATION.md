# Fog Mode backend: frontend integration guide (for frontend V1.4)

Status: written against the backend on branch `tasshhh-fog-mode-backend-audit`. All JSON below was produced by
the real app (fixture mode, or an offline mocked run for the connection example). Fields marked **planned** are
not implemented yet.

## 1. Run it locally

```powershell
cd backend
py -3.14 -m venv .venv                         # once
.venv\Scripts\python -m pip install -r requirements.txt   # once
copy .env.example .env                          # once; keys stay server-side
.venv\Scripts\python -m uvicorn app.main:app --port 8000
```

- Interactive API docs: <http://127.0.0.1:8000/docs>. Health: `GET /health`.
- `FOG_DATA_MODE` in `backend/.env` selects the mode (default `fixture`):
  - `fixture`: simulated railway data, zero API quota, 7 demo trains. **Use this for all frontend development.**
  - `live_baseline`: real RailRadar data (limited quota, 8 recorded trains) with a carry-forward estimate.
  - `live_ml`: same, with the trained model once one is approved (not available yet; it falls back silently).
- CORS allows `http://localhost:5173` and `http://127.0.0.1:5173` (Vite default). Add others via `CORS_ORIGINS`.
  A page opened from `file://` (e.g. `dist/index.html`) is **blocked** by CORS; serve it from localhost.
- Suggested frontend config: one `API_BASE` (e.g. `import.meta.env.VITE_API_BASE ?? "http://127.0.0.1:8000"`).
  Never put railway or weather keys in frontend code.

## 2. Rules the frontend must follow

1. **Use station codes everywhere.** Never send list positions. Take codes from the inventory endpoints.
2. **Do not hardcode trains or stations.** The inventory differs per mode (see §8). In live mode Lucknow Jn is
   `LJN`, in the fixture inventory it is `LKO`; they are different stations and are never aliased.
3. **All timestamps are ISO-8601 with `+05:30`.** Show them in IST. Compare instants, not `HH:MM` strings.
4. **Do not run your own Monte Carlo, thresholds or alert dedup.** Render what the backend returns.
5. **Never display `debug`.** It holds internal technical information (prediction method, model version, fallback
   reasons, risk heuristics, how a departure time was estimated, quota). It is for logs and evaluation only.
6. **`warnings[]` is passenger-facing and safe to show verbatim.** It contains only things a passenger needs: stale or
   missing railway data, unavailable estimates, a wrong-looking entered time, and demo-data labels. It never mentions
   models, methods, heuristics, uncertainty, carry-forward estimates or API quota; those are in `debug.diagnostics`.
   Show `stale` and null/unavailable states as they are. Never replace missing values with guesses.

## 3. Endpoints

| Purpose | Method and path |
|---|---|
| Train search / dropdown | `GET /api/v1/trains?q=&include_stops=true` |
| Passenger halts for one train | `GET /api/v1/trains/{train_number}` |
| Station search | `GET /api/v1/stations?q=` |
| One-off prediction | `POST /api/v1/predictions` |
| Connection assessment (same body, requires `commitment.type = "connection"`) | `POST /api/v1/connections/assessments` |
| Start tracking (returns first assessment) | `POST /api/v1/tracking` |
| Refresh tracking (every 10 min) | `GET /api/v1/tracking/{session_id}` |
| Stop tracking | `DELETE /api/v1/tracking/{session_id}` (204) |
| Quota / cache counters (dev only; reachable but shows counts only) | `GET /api/v1/usage` |
| Old V1.3 index payload (fixture mode only, to be removed) | `POST /api/v1/frontend/v13/predictions` |

Recommended flow for V1.4: load `GET /api/v1/trains?include_stops=true` once, fill the dropdowns, then
`POST /api/v1/tracking` on submit, store `session_id`, and `GET /api/v1/tracking/{id}` every `refresh_after_seconds`
(600) while the app is open.

### 3.1 Train search: `GET /api/v1/trains?q=12004&include_stops=true`

```json
{
  "data_mode": "fixture",
  "inventory_source": "frontend_demo_mock",
  "trains": [{
    "number": "12004", "name": "Lucknow Shatabdi Express",
    "origin":   {"code": "NDLS", "name": "New Delhi"},
    "terminus": {"code": "LKO",  "name": "Lucknow"},
    "stops": 5, "timetable_source": "frontend_demo_mock",
    "verified_current_timetable": false, "model_coverage_verified": false
  }],
  "warnings": ["Timetable is demonstration data copied from the frontend mock; not a verified current schedule."],
  "stops": {"12004": [
    {"station": {"code": "NDLS", "name": "New Delhi"}, "scheduled_minutes_from_origin_midnight": 600,
     "day_offset": 0, "scheduled_time_ist": "10:00", "coverage": "ml"},
    {"station": {"code": "LKO", "name": "Lucknow"}, "scheduled_minutes_from_origin_midnight": 930,
     "day_offset": 0, "scheduled_time_ist": "15:30", "scheduled_departure_ist": null, "boarding_day_offset": 0,
     "coverage": "terminal_carry_forward"}
  ]}
}
```

- `stops` is present only with `include_stops=true`. `q` matches number or name, case-insensitive.
- `coverage` per stop: `ml` (a prediction is allowed here), `baseline_only` (model coverage not verified; only the
  carry-forward estimate), `terminal_carry_forward` (terminal outside model coverage: the previous delay is carried
  forward), `none` (outside our scope: no prediction, the backend returns `supported: false` if chosen as destination).
- `day_offset` is the day of the scheduled **arrival** relative to the origin date; `boarding_day_offset` is the day a passenger **boards** (the departure time) and is what `boarding_date` is resolved with (overnight trains). `scheduled_departure_ist` is `null` for a terminus (and, in fixture mode only, for every stop: the frontend mock has no departure times).
- `GET /api/v1/trains/{train_number}` returns `{train, stops[], warnings[]}` for one train (404 `unsupported_train`).

### 3.2 Prediction / tracking request body

```json
{
  "train_number": "12004",
  "boarding_date": "2026-12-18",
  "boarding_station": "NDLS",
  "destination_station": "CNB",
  "commitment": {"type": "personal", "date": "2026-12-18", "time": "15:30", "buffer_minutes": 15, "priority": 5}
}
```

Commitment variants (all dates/times IST, `time` is `HH:MM`, `buffer_minutes` 0-1440):

```json
{"type": "none"}
{"type": "personal",   "date": "2026-12-18", "time": "15:30", "buffer_minutes": 30, "priority": 3}
{"type": "connection", "date": "2026-12-18", "time": "21:40", "buffer_minutes": 15,
 "connecting_train": "12003", "connecting_station": "GZB"}
```

- Connections are always priority 5 (do not send `priority`). `connecting_station` may be a code or a station name;
  prefer the code.
- Extra/unknown fields are rejected (422). `POST /api/v1/predictions` also accepts optional `session_id`
  (see §5); `POST /api/v1/tracking` does not (the server creates it).

### 3.3 Dates: boarding date vs origin date (overnight trains)

Send **exactly one** of:

- `boarding_date`: the date the passenger boards at `boarding_station` (what the date picker means). Recommended.
- `origin_date`: the date the train left its origin station.

The backend resolves the other using the boarding stop's `boarding_day_offset` (its departure day) and returns both (`origin_date`, `boarding_date`), plus
`journey_id = "<train>-<origin_date>"`. Example (12230 leaves NDLS 22:00 on the 18th and reaches MB after midnight):
`boarding_station=MB, boarding_date=2026-12-19` resolves to `origin_date=2026-12-18`.
Sending both or neither is a 422. Commitment `date` may not be earlier than the journey date.

## 4. Response: `PredictionResponse`

Same object for `/predictions`, `/connections/assessments`, and inside tracking as `assessment`. Trimmed real output:

```json
{
  "supported": true,
  "train_number": "12004", "train_name": "Lucknow Shatabdi Express",
  "journey_id": "12004-2026-12-18", "origin_date": "2026-12-18", "boarding_date": "2026-12-18",
  "boarding_station": {"code": "NDLS", "name": "New Delhi"},
  "destination_station": {"code": "CNB", "name": "Kanpur Central"},
  "generated_at": "2026-12-18T12:00:00+05:30",
  "prediction_as_of": "2026-12-18T11:42:00+05:30",
  "data_mode": "fixture",
  "journey_status": "in_progress",
  "current": {
    "last_station": {"code": "GZB", "name": "Ghaziabad"},
    "last_reported_at": "2026-12-18T11:42:00+05:30",
    "delay_minutes": 60.0, "arrival_delay_minutes": 60.0, "departure_delay_minutes": null, "delay_basis": "arrival"
  },
  "destination": {
    "station": {"code": "CNB", "name": "Kanpur Central"},
    "scheduled_arrival": "2026-12-18T14:00:00+05:30",
    "carry_forward_arrival": "2026-12-18T15:00:00+05:30",
    "predicted_arrival": "2026-12-18T15:00:00+05:30", "predicted_delay_minutes": 60.0,
    "model_arrival": null, "provider_estimated_arrival": null, "actual_arrival": null,
    "prediction_interval": null, "unavailable_reason": null
  },
  "predictions": [
    {"station": {"code": "ALJN", "name": "Aligarh"}, "scheduled_arrival": "2026-12-18T11:55:00+05:30",
     "predicted_arrival": "2026-12-18T12:55:00+05:30", "predicted_delay_minutes": 60.0,
     "state": "upcoming", "basis": "baseline_carry_forward", "prediction_interval": null}
  ],
  "weather": {"source": {"mode": "fixture", "source": "demo_forecast", "freshness": "simulated"},
              "points": [{"station": {"code": "ALJN", "name": "Aligarh"}, "sky": "Fog", "temperature_c": 12.0, "visibility_m": null}]},
  "railway_source": {"mode": "fixture", "source": "fixture_replay", "freshness": "simulated",
                     "last_observation_at": null, "observation_age_minutes": null},
  "commitment": { "...see 4.2..." : null },
  "alerts":     { "...see 4.3..." : null },
  "stale": false, "refresh_after_seconds": 600,
  "warnings": ["Demonstration data; not live railway information.", "Timetable is demonstration data, not a verified current schedule."],
  "debug": {"...never display; internal diagnostics for logs and evaluation...": null}
}
```

### 4.1 Which fields to show

| UI element | Field | Notes |
|---|---|---|
| Predicted arrival | `destination.predicted_arrival` | `null` when unavailable; show `destination.unavailable_reason` instead |
| Scheduled arrival | `destination.scheduled_arrival` | |
| "At current delay" | `destination.carry_forward_arrival` | Scheduled plus latest observed delay |
| Current delay / last station | `current.delay_minutes`, `current.last_station`, `current.last_reported_at` | |
| Delay per upcoming stop | `predictions[]` | `state: "overdue"` means the predicted time already passed: show "overdue", not a time |
| Completed journey | `journey_status == "completed"`, `destination.actual_arrival` | Actual **arrival** (never the departure time) |
| Provider's own ETA (optional) | `destination.provider_estimated_arrival` | Comparison only; it is not our prediction |
| Weather ahead | `weather.points[]` | Fixture only for now; live mode returns `[]` plus a warning. `visibility_m` is never invented |
| Freshness | `stale`, `railway_source.observation_age_minutes`, `railway_source.freshness` | `stale: true` when the provider's own last update is older than 30 min |
| Data labels | `data_mode`, `warnings[]` | Show demo/live labels and warnings verbatim (they are already passenger-safe) |

`prediction_interval` is always `null` until validated uncertainty exists; do not draw uncertainty bands.
`delay_basis` says whether `delay_minutes` came from the last arrival or departure event; arrival and departure
delays are returned separately.

### 4.2 `commitment` (present when `commitment.type != "none"`)

```json
{
  "type": "connection", "available": true, "unavailable_reason": null, "priority": 5,
  "commitment_time": "2026-12-18T21:40:00+05:30", "buffer_minutes": 15,
  "latest_safe_station_arrival": "2026-12-18T21:33:00+05:30",
  "predicted_arrival": "2026-12-18T21:15:00+05:30", "margin_minutes": 18.0,
  "risk_level": "warning", "connection_status": "pending", "actual_arrival": null,
  "risk_basis": "heuristic_margin_provisional_sigma", "calibrated": false, "sigma_minutes": 30.0,
  "thresholds": {"warning_percent": 10, "critical_percent": 30,
                 "warning_margin_minutes": 38.4, "critical_margin_minutes": 15.7, "basis": "heuristic"},
  "miss_probability_percent": 27, "probability_kind": "demo_simulated",
  "advice": "Keep an eye on the journey and prepare alternatives.",
  "connection": {
    "train_number": "12003",
    "boarding_station": {"code": "GZB", "name": "Ghaziabad"}, "boarding_station_text": "GZB",
    "departure": {
      "passenger_entered": "2026-12-18T21:40:00+05:30",
      "departure_state": "pending",
      "entered_time_suspect": false, "entered_time_difference_minutes": null, "already_departed": false,
      "scheduled": "2026-12-18T21:40:00+05:30", "scheduled_source": "railradar", "scheduled_verified": false,
      "live_estimate": "2026-12-18T21:48:00+05:30", "live_estimate_basis": "provider_predicted",
      "live_estimate_note": "The railway's predicted departure.", "connecting_delay_minutes": 26.0,
      "used": "2026-12-18T21:48:00+05:30", "used_source": "live_estimate",
      "live_check": "performed", "monitoring_window_minutes": 180,
      "model_support": {"supported": false, "reason": "Model coverage for this train has not been verified."},
      "status_source": {"mode": "live", "source": "railradar", "freshness": "fetched",
                        "last_observation_at": "2026-12-18T20:58:12+05:30", "observation_age_minutes": 1.8}
    }
  }
}
```

- **`risk_level`**: forecasts are `normal` | `warning` | `critical`; `unknown` means the outcome cannot be established
  (show `unavailable_reason`; see the cases below). Settled outcomes are final and carry no forecast:
  `feasible` (arrived by the latest safe time), `infeasible` (arrived after it, but before the connecting train left;
  personal commitments use the same two) and `missed` (connections only: the connecting train had already left before
  our train arrived). A definitive outcome is only returned on reliable evidence: an observed arrival, or fresh
  primary-train data that postdates an observed departure. Stale, overdue or insufficient primary-train data gives
  `unknown`, never `missed`. **`feasible` means the transfer or commitment was theoretically possible. It does not confirm
  the passenger boarded the connecting train or attended**, so never word it as "you made it"; the backend advice text
  already says so, use it.
- **Estimate, not a guarantee.** `risk_level` comes from `margin_minutes` (latest safe arrival minus predicted arrival)
  and the priority thresholds. Priority only picks thresholds; it never changes the arrival estimate. The risk method
  is not explained to passengers (no "heuristic", "provisional" or "model" wording in the UI or in `warnings`); present
  it as an estimate. `calibrated` is `false` (machine-readable) until the model team provides validated uncertainty;
  use it to decide whether to ever show a percentage, not as text to display.
- **`miss_probability_percent`** is `null` unless `probability_kind == "demo_simulated"` (fixture mode). When present,
  label it "demo". It is never shown after a model fallback, and live modes return `null`.
- Connection departure, in order of preference (`departure.used_source` / `live_estimate_basis` tell you which; do not
  show these labels to passengers, show `live_estimate_note` instead):
  1. `live_estimate` with basis `trained_model_dwell_approx` (off until the approximation is validated),
  2. `live_estimate` with basis `provider_predicted` / `observed_departure` / `carry_forward_delay`,
  3. `passenger_entered` (fallback, when live data is missing, stale, too early, rejected, or on a different date).
- **`departure.departure_state`** says how firmly the connecting departure is known:
  `not_checked` (using the entered time), `pending` (a live estimate still in the future), `departed` (the railway
  **observed** the train leaving), `unconfirmed` (the estimate or the provider says it should have left, but the railway
  has not confirmed it; this includes a provider "departed" flag with no observed departure time, even if a calculated
  estimate is still in the future, and an entered departure time that has already passed when we have no reliable live
  information about the train: stale, unavailable, rejected or not available). For `unconfirmed` the backend returns `risk_level: "unknown"` and an `unavailable_reason`
  ("could not be confirmed"); show that and suggest checking the train status. Never turn it into feasible or missed
  yourself. `commitment.connection_status` mirrors it (`pending` | `departed` | `unconfirmed`).
- `live_check`: `performed`, `not_yet_due` (we only query the railway `monitoring_window_minutes` before departure, to
  save quota; show `live_estimate_note`), `unavailable`, `not_attempted`.
- **`entered_time_suspect: true`** means the passenger's time differs from the railway's schedule by more than 30
  minutes (and the train, station and date match). Show a clear "please check the departure time you entered" message
  (the same text is in `warnings`). The warning states which time is actually used: "The railway's time is being used"
  when `used_source == "live_estimate"`, or "Your entered time is being used for now" when the railway data was too old
  or unavailable (`used_source == "passenger_entered"`). Never both. `scheduled_verified` is `false` until a verified
  timetable exists.
- **`already_departed: true`** (`departure_state: "departed"`, an observed departure): show that the connecting train has
  left. The outcome is `feasible` if our train arrived by the latest safe time, `infeasible` if it arrived inside the
  buffer but before the departure, and `missed` if it arrived after the train left. If our train has not arrived yet,
  `missed` is returned only when the primary train was actually **observed** at a station after the connecting
  train left and still has not reached the destination. A freshly refreshed response (`railway_source.last_observation_at`, the provider's lastUpdatedAt) is not
  evidence; the last confirmed observation (`current.last_reported_at`) must postdate the departure. Otherwise
  the outcome is `unknown` ("cannot yet tell whether your train arrived before it did"). No forecast is computed.
- `commitment_time` is always what the passenger entered; `latest_safe_station_arrival` follows the time actually used.

### 4.3 `alerts`

```json
{"tracking_session": "trk_0503...", "deduplicated": true,
 "new":    [{"level": "critical", "probability_percent": 31, "probability_kind": "demo_simulated",
             "message": "Critical risk: Consider a backup plan now.", "at": "2026-12-18T12:00:00+05:30"}],
 "recent": [ "...up to 5 latest..." ]}
```

- `new` = alerts raised by **this** request: show as the toast/banner. `recent` = history for the list.
- Alert levels: `warning`, `critical`, `infeasible`, `missed` (these four raise an alert), `normal` (risk eased) and `feasible` (never alerts on its own, and moving from `normal` to `feasible` raises nothing). Settled levels alert once per session.
- Deduplication is server-side per session: alert on level change; while elevated, re-alert if the probability moves
  by 10+ points (when a probability exists) or the margin moves by 15+ minutes (heuristic-only). Do not add your own.
- `message` is passenger-ready text. It never mentions models or methods; do not add any.
- `unknown` outcomes never raise a **new** alert, but the existing history is **kept**: `alerts.recent` still lists earlier
  alerts (with `new: []`), so an alert the passenger already saw does not vanish when the risk later cannot be assessed.

## 5. Session IDs

- **Generated by the server**: `POST /api/v1/tracking` returns `session_id` (`trk_` + 32 hex chars), `replayed`, `expires_at`
  (24 h, sliding: each refresh extends it) and the first `assessment` (`new_session: true`).
- **Persist** `session_id` (and the request body) in `localStorage`. After a page refresh call
  `GET /api/v1/tracking/{session_id}` instead of creating a new session, so alert history and deduplication survive.
- New journey or changed inputs: `DELETE` the old session (best effort), then `POST` a new one.
- On **404 `tracking_session_not_found`** (expired, or the backend restarted: sessions are in memory for now) POST
  again with the stored body. One alert may repeat in that case; that is expected.
- Unsupported journeys are not stored: the POST returns 200 with `assessment.supported: false`, a throwaway
  `session_id` and `monitoring: {state: "final", reason: "unsupported", session_closed: true}`; do not persist it.
- **Failed creation leaves nothing behind.** If the first assessment fails (503, 500, anything), the session is deleted
  before the error is returned, so there is no `session_id` to keep and nothing is polled later. Just retry the POST.
- One-off `POST /api/v1/predictions` without `session_id` is stateless (every elevated level alerts). Prefer tracking.

### 5.0 Safe retry of "Start tracking": `Idempotency-Key` (optional)

Send a fresh random key **once per Start-Tracking click** (e.g. `crypto.randomUUID()`, 16-128 chars of letters, digits, `-`, `_`) in the
`Idempotency-Key` header of `POST /api/v1/tracking`, and **reuse the same key for every retry of that click** (timeout, network
drop, lost response). **A genuinely new journey needs a new key.** Persist the key with the pending request so a retry after a
reload can reuse it, and discard it once you hold a response.

| Situation | Response |
|---|---|
| First attempt | 200, `new_session: true, replayed: false` |
| Retry after the first succeeded | 200, the **same** `session_id`, `new_session: false, replayed: true` |
| Retry while the first is still running | The backend **waits** (up to ~25 s) for it and then returns its session; if it is still running: `409 request_in_progress` (retry with the same key). A retry never gets a session the original could still discard |
| First attempt failed (503/500/validation) | Nothing is stored; the same key simply works again |
| Passenger **stopped** tracking (`DELETE`), then an earlier request is retried | `409 tracking_stopped`: stopping stays effective. Start a new journey with a **new key** |
| Journey finished (`monitoring.final`), then a retry | 200, `replayed: true`, the final result, `session_closed: true`; it is not restarted |
| Same key, different body | `409 idempotency_key_conflict` |
| Malformed key | `422 invalid_request` |

How it stays consistent: a session created with a key is **invisible** (cannot be refreshed or monitored) until its first
assessment succeeded and the backend has atomically registered it; only then does it exist and the key point at it. A slow or
failing original request can only discard its own unregistered attempt, never a session a retry received. If the original
never finishes, its claim expires after 90 s and a retry takes over; the stale original can no longer register anything.
Keys live for the session lifetime (24 h). Without the header every POST is a new session.

### 5.1 Stopping rule: `monitoring` (new, additive)

Every tracking response (`POST` and `GET`) now has `monitoring: {state, reason, final_by, session_closed}`. **The server
decides when tracking ends; do not infer it.** When `state == "final"` the backend has already closed the session
(`session_closed: true`; it consumes no more railway quota). Stop polling, **keep and keep showing the last result**
you hold, and do not delete or recreate the session. A later `GET` of a closed session returns 404, which you should
treat as "finished", not as an error, if you already hold a `final` result.

| `state` | `reason` | When |
|---|---|---|
| `active` | `journey_in_progress` | Destination not reached yet |
| `active` | `connection_uncertain` | Primary train arrived (or the connecting train apparently left) but the connection outcome is not established. Bounded: `final_by` says when monitoring will end at the latest |
| `final` | `journey_completed` | Destination reached, no commitment |
| `final` | `commitment_assessed` | Destination reached, personal commitment has its final outcome (`feasible` / `infeasible`) |
| `final` | `connection_outcome_established` | The connecting train's departure was **observed** and the outcome is settled (`feasible` / `infeasible` / `missed`) |
| `final` | `monitoring_window_ended` | Connection still uncertain when the window ran out (`FOG_MONITOR_WINDOW_MIN`, default 60 min, measured from the later of the connecting departure and the primary arrival). Show the last result with its "could not be confirmed" wording |
| `final` | `unsupported` | Journey cannot be assessed |

Manual stop: `DELETE /api/v1/tracking/{id}` cancels the session and its alert state on the backend (204, idempotent). The stop is remembered against its `Idempotency-Key`, so a delayed retry cannot restart it.
Existing fields are unchanged, so this is not a breaking change; ignoring `monitoring` keeps the old behaviour except that
a finished session now returns 404 on the next refresh.

## 6. Updates, refresh and errors

- **Refresh:** poll `GET /api/v1/tracking/{id}` every `refresh_after_seconds` (600) while the app is visible. More
  frequent polling is pointless: the backend caches railway data for 5 minutes and shares it across all users.
  Do not poll per component; one call returns everything.
- **Errors** always look like:

```json
{"error": {"code": "invalid_request", "message": "Invalid request.",
           "details": [{"field": "train_number", "message": "Value error, Train number must be five digits."}]}}
```

| HTTP | `error.code` | Meaning / UI |
|---|---|---|
| 422 | `invalid_request` | Bad or incomplete input. Show `details[].field` + `message` next to the field |
| 404 | `unsupported_train`, `tracking_session_not_found` | Unknown train; restart tracking |
| 503 | `provider_unavailable`, `quota_exhausted`, `provider_data_invalid`, `provider_mapping_unverified` | Railway data unavailable. Show "live data unavailable, retrying" and keep the last good result labelled with its time |
| 409 | `legacy_adapter_disabled` | Old V1.3 payload used outside fixture mode |
| 500 | `internal_error` | Generic message only |

- **200 with `supported: false`** is not an error: `unsupported_reason.code` is `unsupported_train`,
  `station_not_on_route`, `invalid_direction` (destination not after boarding) or **`destination_not_covered`** (the
  train is supported but we give no predictions for that destination: a stop with `coverage: "none"`; decided before
  any railway request). No prediction is ever fabricated.
- **200 with `supported: true` but no arrival** is a different case: `destination.prediction_status` says why:
  `available`, `overdue` (the predicted time already passed), `completed` (`actual_arrival` known), or `unavailable`
  (supported journey, no arrival could be established right now; show `destination.unavailable_reason`, keep polling).
- **Passenger-safe messages.** `warnings`, `error.message` and `*.warning` never contain provider, quota, cache or
  exception text. 503 bodies carry one generic sentence; use `error.code` for logic. Technical detail is only in
  `debug.diagnostics` (never display it).
- `miss_probability_percent` / `probability_kind: "demo_simulated"` appear **only in fixture mode**, whatever the
  backend flag says; in live modes they are always `null`.
- Never show stack traces; the backend never sends them.

## 7. Background monitoring (implemented) and notifications (not implemented)

- An EventBridge rule runs a Lambda **every 10 minutes**. It re-assesses every active tracking session with the same code
  the app uses, so an alert that arises while the passenger's app is closed is stored on **that session only**. Nobody else
  sees it. The monitor never creates, extends or deletes sessions and never sends anything to anyone.
- **What the frontend does:** keep polling `GET /api/v1/tracking/{id}` while the app is open. On open or refresh, treat
  `alerts.recent` entries newer than the last one you displayed as missed alerts and show them (the monitor's alerts are
  already deduplicated, so `alerts.new` will be empty for them). There is no push, email or SMS yet, and **no `notify`
  field**: do not send one.
- When a journey reaches its final state the monitor stops re-assessing it (no more railway requests); the next GET still
  returns the final result with `monitoring.state: "final"` and then closes the session, as described in 5.1.
- Browser push (Web Push + service worker) is a possible later stretch goal; it would add a subscription endpoint and would
  not change the shapes above.

## 8. Supported train inventory and how it expands

| Mode | Inventory | Source |
|---|---|---|
| `fixture` | 12004, 12003, 12005, 22436, 12002, 12230, 12046 (5 stops each, 4 for 22436) | Copied from the frontend mock; `verified_current_timetable: false` |
| `live_baseline` / `live_ml` | 12004, 12003, 12398, 12420, 12419, 12454, 12302, 12034 | Halts recorded from real RailRadar responses (provider station codes such as `LJN`); data lives in `backend/app/data/trains.json`. Other train numbers return `unsupported_train`. |

- **12004 and 12003** are approved for integration testing and have `model_coverage_verified: true`. Model eligibility is
  decided per **(current station, destination) pair** from the V2.2 coverage review (21 verified pairs each, in
  `backend/app/data/ml_pairs.json`), not per station: a station can be a valid destination from one position and not
  from another. Pairs outside that list get the carry-forward estimate; the terminus carries the previous delay forward.
  Fixture-mode trains have no model coverage.
- Rule for trains reaching beyond our scope: model predictions only to the last in-scope station; for an in-scope
  terminus without data, the delay is carried forward from the penultimate prediction, and an observed delay
  always takes precedence over a prediction.
- Expansion: roughly 10-15 trains (plus backups) will be added near the demo by editing two JSON files
  (see `backend/docs/ADDING_TRAINS.md`); no backend code changes. `/api/v1/trains` then lists them and the frontend
  just renders the inventory it receives. Trains outside the list return 404/`supported: false`.
- The frontend should handle a train disappearing from the inventory (stale cached list) by refetching it.

## 9. Compatibility note for the old V1.3 payload

`POST /api/v1/frontend/v13/predictions` accepts `{id, date, from, to, start, commitment}` with stop **indices**, in
fixture mode only. It validates input (422 on bad payloads), rejects `to <= from`, and returns `supported: false` for an
out-of-range index. Indices are positions in the frontend **mock** stop list, so they are honoured only for trains
whose stops are that mock list: a live timetable has different stops (index 3 of 12004 is CNB in the mock but TDL in
the live timetable), so a valid-looking index can never resolve to a different station. It will be deleted once V1.4 ships.

## 10. Checklist for V1.4

- [ ] Replace `src/mock/trains.js` and `src/services/journey.js` with an async adapter on the endpoints above.
- [ ] Populate train and station dropdowns from `GET /api/v1/trains?include_stops=true`; send codes only.
- [ ] Send `boarding_date`; render `origin_date` / `boarding_date` from the response.
- [ ] Create, persist, refresh and delete a tracking session (§5); handle 404 by recreating.
- [ ] Remove the client-side Monte Carlo (`demoRisk`), thresholds and alert dedup; render `commitment` and `alerts`.
- [ ] Render states: `risk_level` (`feasible`/`infeasible`/`missed`/`unknown`), `departure_state` (`unconfirmed`), `already_departed`, `entered_time_suspect`, `overdue`,
      `journey_status: "completed"`, `stale`, `warnings`, and 422/503 errors.
- [ ] Label demo data (`data_mode`, `probability_kind`), show `warnings[]` verbatim, and never display `debug` or any method/heuristic/model wording.

## Addendum: behaviour added after the first version of this document

- **Live weather** (live_baseline/live_ml with a key): weather.points[] holds the NEXT stop and the destination only (sky, temperature, visibility if the provider gives it). It is display-only.
- **live_ml**: the H4 historical model is used for verified (current station, destination) pairs; every other stop gets the labelled carry-forward estimate. `/health` shows `model_available`.
- **Sessions** are stored in DynamoDB (24 h sliding expiry). The 10-minute background monitor may be switched off; then alerts are produced only when the app fetches the session.
- **New error codes**: `409 train_cancelled` and `409 train_not_started` (the railway says so; show the message as it is, it is not an outage), `503 provider_rate_limited` (try again later), `409 idempotency_key_conflict`, `409 request_in_progress`, `409 tracking_stopped`, `503 quota_exhausted` (shown to the passenger as the generic 'temporarily unavailable').
- **unsupported_reason.code = date_out_of_range** (live modes only): live data exists for journeys from two days ago to tomorrow.
- **monitoring.reason**: `journey_completed` is also used when a personal commitment could not be assessed because the railway never reported the arrival; `commitment_assessed` means the outcome is settled.
- A connecting train that is not in the supported set (static inventory or already-cached discovered trains) is never looked up live; the passenger-entered departure time is used.

## Addendum 2: any-train lookup (`POST /api/v1/trains/lookup`)

Passengers can type a 5-digit train number outside the 8-train dropdown. Because discovering a new train spends **1 railway call** against the app cap (70 at next deploy), discovery is triggered **only** by an explicit `POST` action:

- **`POST /api/v1/trains/lookup`** with `{"train_number": "12309"}` (optional `"date": "YYYY-MM-DD"`, IST origin date, defaults to today IST).
  - Returns the same `ScheduleOut` shape (`{train, stops[], warnings[]}`) as `GET /api/v1/trains/{train_number}`.
  - Static inventory trains (the 8 recorded trains, or 7 demo trains in fixture mode) return immediately with **0 provider calls**, even if outside the configured ranges.
  - Typed numbers in live modes must fall inside the approved ranges (`11000-15999`, `19000-22999`, `54000-55999`, `64000-64999`, configurable via `FOG_ALLOWED_TRAIN_RANGES`). Numbers outside those ranges are rejected with `404 unsupported_train` **before** any provider call.
  - Discovered schedules are cached for 24 h (shared across all users/Lambdas), and the underlying live response is cached in the shared 5-min live cache so an immediate `POST /api/v1/tracking` or `POST /api/v1/predictions` for the same date reuses it with **0 extra railway calls**.
  - Out-of-window dates (outside today-2d..tomorrow IST) return `400 date_out_of_range` before any provider call (dates outside `2020-01-01..2100-12-31` return `422 invalid_request`).
  - Strictly **1 railway call** per lookup (no silent retry on another date). Negative results (provider 404 -> `404 unsupported_train`, cancelled with no route -> `409 train_cancelled`, valid response with no usable route -> `404 unsupported_train`) are cached per `(train_number, date)` for 1 h. Transient 5xx / 429 / timeouts / malformed upstream responses return `503` and are not negative-cached.
- **`GET /api/v1/trains/{train_number}`** stays strictly **read-only**: it serves static inventory trains plus any already-cached discovered train, and never spends a railway call.
- **Model eligibility on newly typed trains**: in `live_ml` mode, the H4 historical model is used only when the train is in `model_metadata.json` with a canonical type, both the current and destination stations are in the validated Northern / North Central Railway scope (`NR` / `NCR`; e.g. `LJN` is `NER` and stays excluded), and neither stop is the origin or terminal. Every other stop receives the labelled carry-forward estimate. No confidence label is exposed in the API or UI.
