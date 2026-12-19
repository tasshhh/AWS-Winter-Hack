# Railway API call ledger

Hard cap for this project: **30 calls**. Every call needs the owner's individual approval first.
Provider counter (`x-ratelimit-remaining-month`, 500/month) is the cross-check.

| # | Date (IST) | Request | Approved | Purpose | Saved as | Provider remaining |
|---|---|---|---|---|---|---|
| 1 | 2026-12-18 | `trains/12004/live?date=2026-12-18` | yes | first integration check | `tests/fixtures/railradar_live_12004_20261218.json` | n/a |
| 2 | 2026-12-18 | `trains/12003/live?date=2026-12-18` | yes | first integration check | (superseded by #3) | n/a |
| 3 | 2026-12-18 | `trains/12003/live?date=2026-12-18` | no (repeat call, counted anyway) | repeat of #2 | `tests/fixtures/railradar_live_12003_inprogress_20261218.json` | n/a |
| 4 | 2026-12-19 15:50 | `trains/12398/live?date=2026-12-19` | yes | inventory expansion | `tests/fixtures/railradar_live_12398_inprogress_20261219.json` | 493 |
| 5 | 2026-12-19 15:59 | `trains/12454/live?date=2026-12-19` | yes | inventory expansion (run not started yet) | `tests/fixtures/railradar_live_12454_notstarted_20261219.json` | 492 |
| 6 | 2026-12-19 16:06 | `trains/12420/live?date=2026-12-19` | yes | inventory expansion | `tests/fixtures/railradar_live_12420_inprogress_20261219.json` | 491 |
| 7 | 2026-12-19 16:09 | `trains/12302/live?date=2026-12-19` | yes | inventory expansion (run not started yet) | `tests/fixtures/railradar_live_12302_notstarted_20261219.json` | 490 |
| 8 | 2026-12-19 16:13 | `trains/12034/live?date=2026-12-19` | yes | inventory expansion; **returned status cancelled, no route, so no inventory data** | `tests/fixtures/railradar_live_12034_cancelled_20261219.json` | 489 |
| 9 | 2026-12-19 16:19 | `trains/12034/live?date=2026-12-21` | yes (date chosen by owner) | inventory expansion; future-date schedule returned, nothing observed yet | `tests/fixtures/railradar_live_12034_notstarted_20261221.json` | 488 |
| 10 | 2026-12-19 16:21 | `trains/12419/live?date=2026-12-19` | yes | inventory expansion (completed run: delay peaked 49 min, recovered to +1 at NDLS) | `tests/fixtures/railradar_live_12419_completed_20261219.json` | 487 |
| 11 | 2026-12-20 02:03 | `trains/between/NDLS/CNB?date=2026-12-20` | yes (owner approved this single call) | learn the trains-between response for the alternatives idea (27 trains, no live delay fields) | session files: `rr_between_NDLS_CNB_20261220.json` (not in repo) | 481 |

**Used: 11 of 30. Remaining: 19.** No weather calls made.

## OpenWeather calls (separate limit; owner approves each call)

| # | Date (IST) | Request | Approved | Purpose | Saved as |
|---|---|---|---|---|---|
| W1 | 2026-12-19 16:40 | `weather?lat=28.6418&lon=77.22&units=metric` (NDLS) | yes (1 call) | confirm response format | `tests/fixtures/openweather_current_NDLS_20261219.json` |

**Weather used: 1. Approved and still unspent: 0.**
