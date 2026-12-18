# Fog Mode | Railway delay prediction

Start with [V2.2 railway data](V2.2/Release/README.md) and the
[weather coverage report](data/weather/weather_coverage_v1_20261218/REPORT.md).
The two releases have different trigger inventories.

## Data map

| Task | Location | Use |
| --- | --- | --- |
| Prepare railway inputs | [V2.2/Release](V2.2/Release/) | Stage 2A observations, 2B prediction pairs and 2C journey splits |
| Select input columns | [Column policy](V2.2/Release/column_policy.json) | Exclude targets, identifiers and audit fields from model features |
| Check coverage | [Release review](V2.2/Release/review/) | Validation log, service gaps and weather keys |
| Rebuild railway data | [Expanded](Fog_Mode_Expanded/Expanded/) | Archived inputs and reconstruction code. Restore missing sources first |
| Inspect historical weather | [Weather V1](data/weather/weather_coverage_v1_20261218/) | Preserved inputs, collection cache and audit outputs |
| Review timetable logic | [Timetable docs](docs/timetable/) | See also scripts/timetable and data/timetable |
| Trace earlier work | [Earlier V2 scripts](scripts/v2/) and [reports](docs/) | Northern Railway snapshot. Keep its IDs separate from V2.2 |
| Run the UI | [Frontend](frontend/README.md) | Demo and mock predictions |

## Check your checkout

From the repository root run `python scripts/check_data_layout.py` (Windows also supports `py`).
This read-only check compares manifest paths with Git's index and the local filesystem.
It checks filenames only. Use the original SHA-256 manifests for byte verification.

At aaad0aa9 the Expanded manifest lists 4,863 files. Git omits 135 Parquet files
and one ZIP. For a source rebuild restore the private recovery archive at the repo
root or extract the original Expanded folder under Fog_Mode_Expanded. Keep these
inputs local. Git line-ending conversion can change the checksum of stations_final.csv.

## Generate model tables from the committed release

Use the [tested dependencies](V2.2/Release/README.md) in a separate working copy.
The following commands write or refresh local tables and run the release verifier.

    python V2.2/Release/code/materialize.py
    python V2.2/Release/code/verify.py

Match context and targets by split and filename, then join one-to-one by sample_id
and check destination_event_id. Exclude boundary_quarantine. Reserve test for final scoring.
For a full source rebuild follow the release instructions after restoring Expanded.

## Weather handoff

V2.2 lists 678,418 weather keys, including 3,046 additions beyond the 675,372
triggers in Weather V1. Reconcile the key sets against review/weather_keys.parquet
and review/weather_delta.parquet before joining. The weather report documents
zero triggers with verified prediction-time availability. Keep retrospective
ERA5 and observation-time audit fields out of live prediction features.

Keep each new weather snapshot in its own versioned directory. Preserve the
original manifests, document its railway release and record the join coverage.
