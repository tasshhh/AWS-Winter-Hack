# DynamoDB state, quota and capacity

One table, `fogmode-state` (see `backend/infra/data.yaml`). Provisioned 10 RCU / 10 WCU, inside the always-free 25/25.

## Items

| pk | sk | purpose |
|---|---|---|
| `CACHE#<key>` | `V` | provider response, **gzip** Binary + metadata; kept 24 h past expiry for stale fallback |
| `LOCK#fetch:<key>` | `L` | short-lived fetch lock (`owner`, `state` held/failed, `expires_ms`) |
| `QUOTA#<period start>` | `COUNT` | railway requests used in the billing period |
| `TRACK#<id>` | `META` / `ALERTS` | tracking session and alert de-duplication state |
| `ACTIVE` | `<id>` | index of live sessions for the 10-minute monitor |
| `IDEM#<key>` | `K` | idempotency claim: `state` (creating/active/failed/stopped/finished), `session_id`, 90 s lease, request; TTL = session lifetime |

Expiry is always checked in code. DynamoDB TTL deletion is lazy cleanup only.

## Duplicate-call protection

1. In one process, concurrent callers share one task.
2. Across Lambda instances, a conditional `PutItem` takes `LOCK#...` (succeeds only if absent or expired). The winner fetches; the others poll the cache and use its result.
3. Crashed owner: the lock expires after 20 s and is taken over. Only the owner can release it.
4. Failed fetch: the owner marks the lock `failed` for 15 s; waiters stop waiting immediately and use stale data (or get one clear error) instead of each spending a request on a provider that is down.
5. A quota refusal happens before any request and leaves no cooldown.
6. **Lost lock cannot overwrite newer data.** The cache write is one DynamoDB transaction: a ConditionCheck that the lock item is still `owner == us AND state == held AND expires_ms > now`, plus the Put (only if no newer `fetched_at` is stored). If the lock was lost, nothing is written and the caller serves the newer result instead. There is no separate check-then-write step.
7. **Provider HTTP 429** (`ProviderRateLimited`, distinct from our own local `QuotaExhausted`) puts the shared lock into `failed` for the `Retry-After` duration (seconds or HTTP date; default 15 s, capped at 10 min), so simultaneous requests make one upstream call and the rest fall back to stale data or one clear error.
8. **Stale age is enforced in code:** expired data is served as a fallback only within 24 h of its expiry (`max_stale_s`), regardless of when DynamoDB TTL physically deletes it.

## Tracking sessions

The session item and its `ACTIVE` index row change together in single transactions: create (session must not exist), refresh (conditional on the session existing and being unexpired, so a refresh that raced with a delete or expiry cannot recreate it), and delete (session first, then index row and alerts). Index rows whose session is gone are skipped and cleaned in `list_active()`.

Idempotent creation: `begin` is a conditional write (one attempt wins; a retry during a live lease gets `in_progress`); `confirm` is ONE transaction (claim creating->active only if this attempt still owns it + session item + ACTIVE row), so a session never exists unless it was registered, and a stale or failed attempt cannot delete or overwrite a retry's session; `stop`/`finish` is ONE transaction (claim -> stopped/finished + delete session + index row), so a delayed retry cannot restart a stopped journey.

## Quota

* Billing-period key: the provider period starting on the reset day (default 17th, `RAIL_QUOTA_RESET_DAY`, the account owner's final statement). The current period runs 17 Dec 2026 to 16 Jan 2027; the next starts 17 Jan 2027.
* Reserve before every request: one conditional `UpdateItem` (`used < limit`), so simultaneous Lambdas cannot overshoot. In `development` mode the last 150 are held back for the demo.
* Given back only when the request never reached the provider (connection failure). Timeouts after sending, HTTP errors and 429 stay counted, as the provider counts them.
* After each response the counter is raised (never lowered) to the provider's own count from `X-RateLimit-Remaining-Month`.
* Seed example: `RAIL_QUOTA_SEED_USED=6` for period `RAIL_QUOTA_SEED_PERIOD=2026-12-17` (shown in `backend/.env.example`) is a dated seed example for that billing period, applied as `max(existing, 6)`. It never lowers a higher counter, never applies to another period, and does not indicate current live usage.

## Measured sizes (recorded real responses)

| item | raw JSON | gzip | stored item (all attributes) | WCU/write | RCU/read (strong / eventual) |
|---|---|---|---|---|---|
| 12004 | 33,273 B | 3,289 B | 3,469 B | 4 | 1 / 0.5 |
| 12003 | 33,463 B | 3,427 B | 3,607 B | 4 | 1 / 0.5 |

Uncompressed they would cost ~33 WCU per write, so a 5 WCU table could not store them at all.

## Load model (capacity example)

Scheduled monitoring polls only **actively tracked journeys** when the EventBridge schedule is enabled (`MonitorState` defaults to `DISABLED` in `backend/infra/app.yaml`); static inventory trains are never polled in the background. Separate from scheduled monitoring, an uncached explicit train lookup (`POST /api/v1/trains/lookup`, see `backend/app/discovery.py`) or one-off prediction can also spend railway provider quota.

When scheduled monitoring is enabled, each tracked journey is reassessed every 10 minutes, and journeys on the same run share one cache entry (5-minute TTL). Connecting trains are checked only within `FOG_CONNECTION_WINDOW_MIN` of departure (default 180 min, configurable in `backend/app/config.py`).

Illustrative capacity example assuming **15 simultaneous distinct tracked runs**: 15 fetches per 10 minutes, each ~12 WCU (fenced cache transaction 8 + lock 2 + quota 2), averaging ~0.3 WCU/s against 10 provisioned WCU. The configured monthly railway API budget (`RAIL_MONTHLY_QUOTA=500` by default — a configured budget, not a live remaining balance) is the binding limit rather than DynamoDB: 15 runs × 6/hour × 6 hours = 540 requests exceeds a 500-call budget, so enabled monitoring must be limited to the demo window and few sessions.
