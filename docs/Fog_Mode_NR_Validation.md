# Fog Mode | Winter master dataset review
17 December 2026 • Northern Railway • Historical internal research pilot

> **Historical study.** This 17 December 2026 internal pilot evaluated an early Northern Railway next-stop extract (`57,066` eligible rows, `23.9` min median horizon) stored in a separate research package (`master/data/`). Its dataset paths and next-experiment proposals describe that earlier stage. For the released three-region dataset see [V2.2/Release/README.md](../V2.2/Release/README.md); for the serving model and later weather studies see [models/README.md](../models/README.md) and [docs/research-history.md](research-history.md).

**Historical pilot decision (17 Dec 2026).** Proceed with a rail-only benchmark and a separate ECMWF weather experiment. In that archived package, `master/data/features.parquet` and `labels.parquet` join one-to-one by `row_id`. Keep `row_id`, split, dates and outcomes outside predictors. The master table holds future outcomes and retrospective fields for auditing. The ZIP was rebuilt in a fresh folder, checksums passed, and the master and feature files matched byte for byte.

## From reports to predictions

We selected the next scheduled NR halt in the available run extract before checking if its arrival was reported. This replaces selecting the next successfully observed stop, which could move the target when an update was missing. The 4,551 unreported source rows without sequence numbers still had schedule times and were considered for scheduling. The selection assumes the archived schedule was knowable, which cannot be confirmed without a versioned timetable.

| Disposition | Rows |
|---|---:|
| Current arrival reports | 64,679 |
| No later NR halt in extract | 1,578 |
| Target outcome unavailable | 4,761 |
| Already arrived by decision time | 282 |
| Outcomes crossing split boundaries | 992 |
| **Eligible** | **57,066** |

The earlier 58,342 examples used the next observed stop. The schedule rule reduced the count by 284 before the boundary purge. There are 137 train numbers across 5,687 runs, 290 current stations and 279 destination stations. Median prediction horizon is 23.9 minutes. This is a next-stop test. It does not validate long-distance final-arrival prediction. At 27,494 eligible reports, the scheduled destination time had already passed or coincided with decision time. Keep negative remaining times. Current or target delay exceeds 12 hours in 57 examples. Review them before trimming.

| Origin dates (IST) | Rows | With airport visibility | Below 1 km |
|---|---:|---:|---:|
| Train • Dec 1–31 | 28,473 | 2,611 | 836 |
| Validation • Jan 1–15 | 13,751 | 1,360 | 317 |
| Test • Jan 16–31 | 14,842 | 1,459 | 223 |

No duplicated prediction keys or runs shared between splits. Labels in earlier splits are reported before the next split begins. Carrying forward current delay gives **10.08 minutes mean absolute error on training rows only**. No trained model or test accuracy is claimed. The cohort was selected partly for weather coverage, so it is not representative of all NR traffic.

## Weather evidence

Added 7 ERA5 fields and obtained 235,560 hourly rows each for ERA5 expansion, GFS and ECMWF IFS at 151 requested points. The 12 ERA5 fields cover each current report. They are retrospective. The forecast archive uses nominal 24-hour lead times. Every eligible row has all five ECMWF variables for the current location and destination. Destination time uses schedule plus current signed delay, bounded at the report time and rounded to the nearest hour. Exact publication delays and archived revisions are unknown. Station positions come from full-period medians.

**December airport check.** Compared exact UTC hours at six airports with the nearest requested grid point within 30 km. Relative humidity is estimated from measured air temperature and dew point using the Magnus approximation. Wind has 2,614 comparisons and other fields have 2,613. The values below are mean absolute errors. These are point-to-grid comparisons with uneven airport representation. Precipitation was not independently validated.

| Variable | ECMWF IFS | GFS | ERA5 retrospective |
|---|---:|---:|---:|
| Temperature °C | 1.40 | 3.98 | 1.16 |
| Dew point °C | 1.34 | 10.93 | 1.18 |
| Humidity, percentage points | 8.07 | 49.30 | 6.36 |
| Wind km/h | 2.88 | 3.31 | 3.47 |

Seven additional airport codes returned 2,886 reports, including padding. None added a match within 30 km and 90 minutes. The combined archive holds 18,612 observations. All 64,679 railway events still have just 6,660 airport visibility matches. Among eligible examples 5,430 matches reuse 3,304 distinct airport readings. Missing visibility stays unknown. Low visibility is not proof of fog. Weather fields from the two forecast systems are separate. GFS is excluded from the default feature file.

## Source reconciliation and historical next experiment

The primary winter extract has 87,085 rows with 2,854 exact repeats. The comparison extract has 380,429 rows. Among 61,191 unique common stops, arrival times differ by over 15 minutes at 3,374 and over an hour at 177. Keep source B for audit only. The archive includes disagreements, missing counts, scripts, URL sidecars, precise timings and a data dictionary. Public redistribution rights for the underlying third-party sources remain unresolved.

*Historical next-step proposal (17 Dec 2026 — subsequently superseded by the V2.2 release, Stage 3B `H4_s1_k10`, and Weather V1/V2/H5 studies; see [models/README.md](../models/README.md)):* Run the rail-only and weather-enhanced variants on identical rows. Compare overall MAE, accuracy on severe delays and low-visibility subsets, and error by horizon. Select using validation only. Check timetable availability and live data latency before passenger-facing use.

Sources include [Open-Meteo Previous Runs](https://open-meteo.com/en/docs/previous-runs-api), [historical weather](https://open-meteo.com/en/docs/historical-weather-api), [IEM](https://mesonet.agron.iastate.edu/request/download.phtml), [rail A](https://huggingface.co/datasets/yadavsaurabh/indian-railways-runs) and [rail B](https://huggingface.co/datasets/pjay-in/indian-railways-delays). Full package attribution was recorded in the package-only `master/README.md` (not tracked in this repository; see [docs/data.md](data.md) for current source records).
