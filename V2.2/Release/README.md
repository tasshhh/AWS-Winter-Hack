# Fog Mode V2.2 | Railway preprocessing

> **Archive note.** This document describes the original research package. See the [data guide](../../docs/data.md) for files required to reproduce it.
18 December 2026 • Private research dataset

## Opening the files
Use the full ZIP alone, or extract all four Compact ZIPs into the same directory. The compact sets each contain part of the Release folder. Keep separate from the repository. The full ZIP includes ready-to-use context and targets. For the compact set only, from the folder containing Release, run the following in PowerShell.

    py -m pip install pandas numpy pyarrow duckdb
    py Release/code/materialize.py
    py Release/code/verify.py

Use Python 3.12 with pandas 2.2.3, NumPy, PyArrow 26 and DuckDB 2.0 for the tested environment. Keep Python assertions enabled. The verifier checks the data without training a model. Rebuilding from the source archive is optional and requires Expanded/ alongside Release/. Run lookup.py, build.py, materialize.py, coverage.py and verify.py under Release/code in that order on a separate working copy. Do not substitute the earlier NR-only eligibility file. The verification log records the original checks. The earlier expanded archive supplies its own input checksums.

## Tables
- stage2a contains all 1,787,116 observations with rule outcomes and separate trigger and destination eligibility. Original station codes and raw `train_type` remain intact. `station_key` maps code changes to reference codes, and `train_type_normalized` maps inconsistent train category labels (`MAIL/EXPRESS` -> `MEX`, `SUPERFAST` -> `SUF`, `EMU - DELHI` -> `EMU`). Scope is Northern Railway, North Central Railway or geographic Delhi-NCR. Preserve full journeys and both in-scope endpoints across temporary exits. Exclude actual origin, terminal, uncertain sequences, unreported arrivals, conflicting records and hard chronology failures. A10 checks equal-time intermediate stops against dated public timetables. Stale reports cannot be triggers.
- stage2b contains the pair index. stage2c/journeys.parquet assigns whole runs by earliest prediction and latest destination report, with Jan 1 and Jan 16 2026 IST cutoffs. Exclude boundary_quarantine from training and evaluation. The sample-level assignment is in stage2b and the split folders.
- context and targets contain matched Parquet files by split. Read matching filenames in batches. Join one-to-one by sample_id, checking destination_event_id. V2.2 uses snapshot-specific integer IDs derived from train, start date and reconstructed positions. Never mix earlier IDs. Store as 64-bit integers. Rebuild affected IDs when route sequences change. Do not use IDs as model features.
- The materialized prediction context contains 24 fields, including train_type_normalized, weather_mapping_valid and suspicious_arrival. The target table contains seven fields.
- The suspicious_arrival quality flag identifies observations with current_delay_min < -30 and reporting_latency_min > 30. Original observations are preserved. Destination-derived suspicious arrival flags are restricted to audit outputs.
- The provisional ML feature allowlist is defined in column_policy.json and code/features.py. Use select_features(df) to construct the model input matrix.
- The eight approved ML features are train_no, train_type_normalized, current_station_code, destination_station_code, current_delay_min, scheduled_segment_duration_min, current_zone and destination_zone.
- Identifiers, reporting latency, scheduled remaining time, destination outcomes, quality flags and observed futureweather are excluded from the initial model inputs.
- Timetable assumptions and live feature availability require independent deployment validation.
- review/trains.csv covers all 3,378 service numbers across sources. Filter structural=True for the 2,044 comparable winter services. review/gaps.csv identifies missing service and station coverage. review/scheduled_pairs.parquet records the directional matches. Counts describe coverage with at least one example, not sufficient accuracy. The matched_and_validated_data column means examples exist in both training and validation. It is not a model score.

## Measurements
There are 750,161 eligible triggers, 754,127 eligible destinations and 3,966 stale trigger exclusions. 6,572 pairs failed the destination time test. Of 6,386,530 accepted pairs, 3,108,366 belong to training, 1,518,787 to validation, 1,679,399 to test and 79,978 to boundary quarantine. 6,306,552 usable pairs share 64,755 journeys. No new model fitting or test scoring took place.

Of 184,133 winter schedule pairs, 139,304 have a matching training example. 926 trains cover every scheduled intermediate pair, 746 cover some and 372 lack a match. The missing group contains 117 absent source files, 162 without retained winter rows, 52 with no acceptable pair and 41 without a training-period pair. No synthetic records or moved cutoffs. Service 12004 retains 1,268 pairs across 61 runs, including all 21 direct intermediate combinations. New Delhi is a boarding point. Use a reliable current report such as Ghaziabad for Kanpur. Coverage ends at Unnao. LJN is outside scope.

## Fallback selection
code/fallback.py is a standalone helper, with eight checks in test_fallback.py. It requires the caller to check route, station order, current report freshness and model reliability. ML is disabled by default. Carry forward a reliable observed delay when ML is unavailable or unreliable. Otherwise label the schedule clearly. Do not give an outdated ETA for a train already overdue. In-scope actual terminals use a labelled projection. Out-of-scope selections get no prediction. This helper is not connected to the frontend.

## Weather
Use review/weather_keys.parquet as the current complete weather request list. All 675,372 earlier keys remain and 3,046 are new. The update contains 678,418 unique records including quarantine. Use station_key for location matching and station_code for raw identity. `weather_mapping_valid` flags whether a station has a resolved weather grid mapping (preferring the authoritative `grid_ok` status from `station_crosswalk.csv` / `weather_stations_final.csv` where available, falling back to `~isin(["CKLA", "SHGN"])`), while retaining all CKLA and SHGN rows for railway-only predictions. Copilot supplied a report for the older cohort. The actual updated weather files were unavailable here. Weather has not been joined or approved for live prediction.

## Scope limits and provenance
Source references and collection methodology are in the expanded archive. The 2025 public timetable may omit service changes. 1,969 eligible destination observations had no stop match in the dated profile and 7,916 lacked a dated profile. They have reported historical arrivals but need schedule checks before use on a live route. Conflicting codes or missing timetables can limit inference. No claim of exhaustive network coverage.

The Lucknow division mapping follows Northern Railway circular NR-NRHQ0CD(SCM)/1802/2024 on eight renamed stations. See https://getapi.indiatvnews.com/doc/change-in-name-of-8-stations-of-lko-division-1-.pdf . Other location checks use the supplied IR/CRIS directories, NTES snapshot, GTFS and recorded stop coordinates. All original codes and exclusions remain traceable. Railway histories use yadavsaurabh/indian-railways-runs revision d131017ee61b65681a1908025b93813169e8fb8f. Keep private pending redistribution review.
