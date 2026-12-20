# Research data and reproduction

The public checkout includes application code, offline examples, methodology and aggregate results. Large input records, intermediate tables and caches are maintained separately. A recorded source license applies to the indicated source. Permissions for a combined package need separate review.

## What works from a checkout

- Run the [frontend demo](../frontend/README.md) or use the local backend in fixture mode. Keep backend/app/data intact. Live H4 and H6 also need verified model assets.
- Inspect the [column policy](../V2.2/Release/column_policy.json), [split summary](../V2.2/Release/review/splits.csv), [H4 validation](../models/historical/results/validation_report.md), [H6 evaluation](../models/uncertainty/results/uncertainty_report.md) and [weather analysis](../data/weather/weather_coverage_v1_20261218/REPORT.md).
- The layout checker inventories paths. Missing local research tables are expected on a fresh checkout. Materialization, full release verification, historical weather reruns and metadata regeneration require restored inputs.

## Source register

| Source and use | Terms and handling |
|---|---|
| [Railway runs](https://huggingface.co/datasets/yadavsaurabh/indian-railways-runs), revision d131017e, filtered winter observations | Catalog lists GPL-3.0. Keep filtered rows, their per-train metadata and mixed V2.2 tables in the research archive. |
| [NTES cache and GTFS](https://github.com/Neo2308/indianrailways-gtfs), revisions e163cec and b340b70 | No express redistribution license identified for these snapshots. Keep timetable payloads local. |
| [Railway delays](https://huggingface.co/datasets/pjay-in/indian-railways-delays), revision 6a0c2617, and [RailGrid](https://github.com/134shubhamyadav/railgrid-india), revision 52a1dba | The delay dataset card lists CC BY 4.0. Separate upstream terms apply to the RailGrid source data. Used for coverage comparisons. |
| Station references from Indian_Railways_network, railway-station-tiering and RSTGCN | Combined and normalized into station and zone lookups. See [Expanded provenance](../Fog_Mode_Expanded/Expanded/README.md) and the [source manifest](../data/timetable/source_manifest.json). Review each source before redistributing raw inputs. |
| [Open-Meteo](https://open-meteo.com/en/terms), ECMWF/Copernicus ERA5 and observation sources | Open-Meteo data attribution under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Historical data were filtered and joined to railway records. See the [weather guide](../data/weather/weather_coverage_v1_20261218/README.md) for individual sources. API access conditions and downstream data terms differ. |
| [RailRadar](https://railradar.in/terms) and [OpenWeather](https://openweathermap.org/terms) | Operational providers. Check plan permissions separately for public test recordings, attribution and derived inventories. Avoid publishing new raw responses without review. |

## Restoring research inputs

Use an isolated checkout of the source revision recorded with the authorized archive. Compare the restored files with the archive SHA-256 list. The archive preserves the tracked working copies, including local line endings. It does not replace the original upstream manifests.

- Expanded uses inputs, coverage, winter records and screen markers. The pre-cleanup checkout already lacked 136 listed entries. Obtain those separately for full reconstruction.
- V2.2 needs stage2a, stage2b, stage2c and review data before running [materialize and verify](../V2.2/Release/README.md). Keep split assignments intact. Restore the Expanded station directory to regenerate coordinates and model metadata.
- Weather V1 requires the input, cache, supplementary and output trees. Retain the original manifest. For stations_final.csv, cache_manifest.csv and station_crosswalk.csv, the original hashes match CRLF record endings with LF inside quoted fields. The verifier checks this in memory without changing the files.
- The [baseline report](../models/baseline/REPORT.md) summarizes the large archived station-pair breakdown. Keep the original results for comparison.

## Verify the archive

From the repository root run `python scripts/verify_research_hashes.py`. It reports exact matches, matches after reconstructing line endings, missing entries and unresolved differences separately. Missing files are expected in a public checkout. The script returns a nonzero status for unresolved differences. Use `--require-complete` to also fail on absent files. A match after conversion explains the digest difference without certifying the working copy as byte-identical.

The archived station_pair_metrics.csv stays at its original path under `models/Baseline Evaluation Model/results/`. New evaluations use `models/baseline/results/`. Historical run manifests retain their original path labels. Weather V2 paths are preserved for existing feature loaders. See the [weather workflow](../data/weather/weather_v2/data/weather/weather_v2_forecasts_20261219/README.md).
