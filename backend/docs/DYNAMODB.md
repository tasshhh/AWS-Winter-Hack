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

* Billing-period key: the provider period starting on the reset day (default 18th, `RAIL_QUOTA_RESET_DAY`). Period of 18 Dec 2026 runs to 17 Jan 2027; the next starts 18 Jan.
* **The 18th is the account owner's statement; it is not verified by anything in this repository or by any recorded response** (headers only carry the remaining count). Confirm on the provider dashboard. If wrong, change `RAIL_QUOTA_RESET_DAY` (1-28) and `RAIL_QUOTA_SEED_PERIOD`.
* Reserve before every request: one conditional `UpdateItem` (`used < limit`), so simultaneous Lambdas cannot overshoot. In `development` mode the last 150 are held back for the demo.
* Given back only when the request never reached the provider (connection failure). Timeouts after sending, HTTP errors and 429 stay counted, as the provider counts them.
* After each response the counter is raised (never lowered) to the provider's own count from `X-RateLimit-Remaining-Month`.
* Seed: `RAIL_QUOTA_SEED_USED=6` for period `RAIL_QUOTA_SEED_PERIOD=2026-12-18`, applied as `max(existing, 6)`. It can never lower a higher counter and never applies to another period.

## Measured sizes (recorded real responses)

| item | raw JSON | gzip | stored item (all attributes) | WCU/write | RCU/read (strong / eventual) |
|---|---|---|---|---|---|
| 12004 | 33,273 B | 3,289 B | 3,469 B | 4 | 1 / 0.5 |
| 12003 | 33,463 B | 3,427 B | 3,607 B | 4 | 1 / 0.5 |

Uncompressed they would cost ~33 WCU per write, so a 5 WCU table could not store them at all.

## Load model

Only **actively tracked journeys** call the railway API; the 10–15 supported trains are not polled.
Each tracked journey is reassessed every 10 minutes, and journeys on the same run share one cache entry (5-minute TTL). The connecting train is looked up only within 180 min of its departure.
Worst case for 15 distinct tracked runs: 15 fetches per 10 minutes, each ~12 WCU (fenced cache transaction 8 + lock 2 + quota 2). That averages ~0.3 WCU/s against 10 provisioned. The railway API budget is the binding limit, not DynamoDB: 15 runs × 6/hour × hours monitored (a 6 h window is 540 requests) exceeds 500/month, so monitoring must be limited to the demo window and few sessions.
