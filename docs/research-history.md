# Research history and protected archival records

This companion guide documents frozen, checksum-pinned, or superseded research artifacts preserved in the repository. It explains their historical scope, separates archived private bundles from published summaries, and records terminology changes without altering pinned files or historical numerical results.

For the current serving application, see the [repository README](../README.md), the [backend guide](../backend/README.md), and the [model overview](../models/README.md). For research archive restoration and checksum checks, see the [data guide](data.md).

## 1. Checksum-pinned and frozen historical files

The files below are covered by repository SHA-256 manifests or generated run manifests and are intentionally kept byte-identical to their original records. Do not modify them or regenerate manifests to accommodate prose clarifications.

### `Fog_Mode_Expanded/Expanded/README.md` (pinned in `Fog_Mode_Expanded/Expanded/SHA256SUMS`)

- **Scope of privacy labels:** The labels *"Private workspace"* (line 2) and *"Keep private"* (line 55) apply to the full third-party research bundle (downloaded raw train histories, timetable snapshots, and intermediate tables) that remains outside public Git. The tracked README itself is a public feasibility summary; its redistribution warning remains in force for the underlying third-party data.
- **Superseded feasibility counts:** Its earlier feasibility screen reported `6,330,203` pairs (`1,664,568` test pairs) and `675,372` unique trigger weather keys. Those counts were superseded by the released `V2.2/Release` build (`6,306,552` usable pairs across `64,755` journeys — `3,108,366` training, `1,518,787` validation, `1,679,399` test — plus `79,978` quarantined pairs and `678,418` weather keys). See [V2.2/Release/README.md](../V2.2/Release/README.md) and [V2.2/Release/review/splits.csv](../V2.2/Release/review/splits.csv).

### `data/weather/weather_coverage_v1_20261218/` (pinned in `FILES.sha256` and `package_manifest.json`)

- **Protected files:** `README.md`, `REPORT.md`, `scripts/finalize.py`, `input_hashes.json`, `package_manifest.json`, `FILES.sha256`, and the remaining tracked scripts and manifests under this directory are checksum-pinned and verified by `scripts/verify_research_hashes.py`.
- **Scope of handoff and redistribution labels:** Statements such as *"private research handoff, not a public data release"* (`README.md`, lines 127–128) and *"private research handoff, not permission for public redistribution"* (`REPORT.md`, line 216; `scripts/finalize.py`, line 278) refer to the combined archival package containing third-party railway and weather inputs. The tracked README, summary report, and scripts are published in this repository for transparency, while raw inputs and caches stay outside public Git and require separate source-term review before redistribution.
- **External archival input reference:** `input/Weather/Fog_Mode_Weather_Prompt.md` (referenced in `README.md` line 4, `FILES.sha256` line 127, `input_hashes.json` line 5, and `package_manifest.json` line 633) is an external archival input from the original package that is absent from a public checkout. Its manifest entries are retained verbatim for archive integrity.
- **Reproduction prerequisites:** The PowerShell commands in `README.md` (lines 55–68) assume an extracted copy of the full Weather V1 archive (including `input/`, `cache/`, `supplementary/`, and `output/`). See [docs/data.md](data.md) for restoration and hash-verification steps.
- **Retrospective vs. prediction-time distinction:** Weather V1's `99.980%` ERA5 trigger coverage (`675,235 / 675,372` triggers) is retrospective reanalysis coverage, while verified prediction-time availability is `0%` because historical publication timestamps are absent. Both facts hold simultaneously and are distinct from both the later Weather V2 archived-forecast study (`data/weather/weather_v2/`) and the live OpenWeather conditions displayed in the app UI (which do not enter H4).

### `models/historical/results/validation_report.md` (tracked with `models/historical/results/run_manifest.json`)

- **Frozen Stage 3B validation output:** This report was generated on 19 December 2026 (`run_manifest.json`) during Stage 3B validation selection over `1,518,787` pairs from `15,702` journeys (`January 1–15, 2026 IST`). `H4_s1_k10` reduced validation pair MAE by `30.15%` (`28.2535` to `19.7352` min) across the 33-configuration grid.
- **Test-status scope:** Its *"TEST UNTOUCHED"* banner (line 3) and exclusion statements (lines 157, 162) describe what that Stage 3B validation run accessed. The original frozen `H4_s1_k10` and `H6 U1` artifacts were subsequently evaluated once on the held-out V2.2 test split (`1,679,399` pairs, `17,020` journeys, `1,689` trains, January 16–February 3, 2026 IST; H4 MAE `19.70` min vs M0 `26.86` min, `-26.66%`); see [docs/evaluation/v2.2/README.md](evaluation/v2.2/README.md). Future model changes require a fresh evaluation period.
- **Disambiguating "H5":** Line 161 mentions *"journey-balanced `H5` statistics are deferred"*. In Stage 3B, `H5` referred to a deferred journey-balanced historical variant. Later weather research under `models/weather/h5/` reused the label **H5** (`H5-A`, `H5-B`, contract `H5-v1`) for weather-adjusted hierarchical lookup tables. The two uses are distinct; neither is deployed in the serving backend.

## 2. Earlier Northern Railway and timetable studies

| Document | Historical study scope | Superseded by / current reference |
|---|---|---|
| [train_12004_validation.md](train_12004_validation.md) | Single-service winter pilot for train `12004` (`NDLS`–`LJN`), documenting unreported schedule-echo rows and timestamp leakage checks. | [V2.2/Release/README.md](../V2.2/Release/README.md) |
| [Fog_Mode_NR_Validation.md](Fog_Mode_NR_Validation.md) | 17 Dec 2026 internal NR next-stop pilot (`57,066` eligible rows, `23.9` min median horizon) referencing a package-only `master/README.md`. | [V2.2/Release/README.md](../V2.2/Release/README.md) and [models/README.md](../models/README.md) |
| [v2_stage1_route_reconstruction.md](v2_stage1_route_reconstruction.md), [v2_stage2a_eligibility.md](v2_stage2a_eligibility.md), [v2_stage2b_prediction_samples.md](v2_stage2b_prediction_samples.md), [v2_stage2c_temporal_validation.md](v2_stage2c_temporal_validation.md) | Earlier 158-train Northern Railway pipeline (`485,453` pairs across `5,750` journeys; `126,490` earlier test-split pairs; `93.85%` missing terminal labels). Closing "not started" / "ready for next stage" notes record stage boundaries at the time each report was written. | [V2.2/Release/README.md](../V2.2/Release/README.md) (`6,306,552` usable pairs) and [models/README.md](../models/README.md) |
| [timetable/README.md](timetable/README.md), [timetable/Timetable_Corrections.md](timetable/Timetable_Corrections.md), [timetable/ntes_archive.md](timetable/ntes_archive.md), [timetable/sources.md](timetable/sources.md) | Early five-station timetable source comparison (`NDLS`, `GZB`, `UMB`, `LDH`, `LKO`; `8.6%`–`23.5%` overlap for the early 131-train local schedule) and NTES Nov 2025 archive documentation. Separate from live nationwide lookup (`POST /api/v1/trains/lookup`) and H4 model eligibility. | [backend/docs/FRONTEND_INTEGRATION.md](../backend/docs/FRONTEND_INTEGRATION.md) and [backend/docs/ADDING_TRAINS.md](../backend/docs/ADDING_TRAINS.md) |

## 3. Model research lineage and preserved experiment identifiers

All historical modeling studies, code, and test modules are preserved as reproducible research records:

- **Stage 3A persistence baseline (`M0`):** [models/baseline/REPORT.md](../models/baseline/REPORT.md) (`28.2535` min validation MAE; `21.3673` min journey-equal MAE). Its future Stage 3B proposal was realized in [models/historical/README.md](../models/historical/README.md).
- **Stage 3B historical shrinkage (`H1`–`H4`, serving winner `H4_s1_k10`):** [models/historical/README.md](../models/historical/README.md) and [experiments/h4_sqlite_equivalence/outputs/equivalence_report.md](../experiments/h4_sqlite_equivalence/outputs/equivalence_report.md) (bitwise SQLite parity across all `1,518,787` validation pairs).
- **Stage 3C gradient boosting (`G1`–`G5`, CatBoost):** `models/gradient_boosting/` (stages: input preparation, training, inference, evaluation).
- **Stage 3C ensemble study (`H4 + G1 + G4`):** [models/ensemble/README.md](../models/ensemble/README.md).
- **Weather-adjusted lookup studies (`H5-A`, `H5-B`, contract `H5-v1`):** `models/weather/common/` and `models/weather/h5/` (stages: input preparation, training, inference, evaluation), plus archived Weather V2 features in `data/weather/weather_v2/`.
- **H6 empirical arrival uncertainty (`U0`, `U1`):** [models/uncertainty/README.md](../models/uncertainty/README.md) and [models/uncertainty/results/uncertainty_report.md](../models/uncertainty/results/uncertainty_report.md).
- **Archived H4 Dec 15 – Jan 15 replay study (`models/experiments/h4_dec15_jan15_v1/`):** Four sequential stages retained under their original directory names (`A` cohorts and leakage audit, `B` fresh H4 model fits, `C` replay residual regeneration, `D` H6 calibration and release audit). Historical directory names, test filenames (`test_role_b.py`, `test_role_c.py`, `test_agent_d.py`), readiness markers (`COHORTS.ready.json`, `REPLAY.ready.json`, `RESIDUALS.ready.json`, `FINAL.ready.json`), and review-bundle filenames are kept for import and audit stability.
- **Archived weather exploratory diagnostics (`models/weather/experiments/`):**
  - *Weather residual diagnostic* (`models/weather/experiments/neon_residuals_v1/`, `test_neon_residuals.py`)
  - *Weather blend comparison* (`models/weather/experiments/opus_blends_v1/`, `test_opus_blends.py`)
  Directory, experiment, run, and test identifiers (`neon_residuals_v1`, `opus_blends_v1`) are preserved as historical experiment identifiers; they do not by themselves establish which tools were used.
- **Legacy naming and machine-specific fallbacks:** Internal identifiers such as `Fog Mode`, `FOG_*`, and `fog-mode.*` are retained for deployment and saved-session compatibility. In `scripts/v2/stage1_download.py`, `RSTGCN_ZIP_PATH` overrides an optional local archive whose default fallback points to a machine-specific `.copilot/repos/RSTGCN/` path preserved for backward compatibility.
