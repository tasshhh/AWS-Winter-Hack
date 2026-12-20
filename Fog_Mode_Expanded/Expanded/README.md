# Fog Mode • Three-region railway coverage

> **Archive note.** This document describes the original research package. See the [data guide](../../docs/data.md) for files required to reproduce it.
18 December 2026 · Evidence and feasibility screen · Private workspace

## What this establishes
The November 2025 NTES public timetable snapshot supplies a reference population for departures from 1 December 2025 through 31 January 2026. Use the union of Northern Railway, North Central Railway and Delhi National Capital Region. A train need not originate inside this area. Include only in-scope intermediate passenger stops as direct prediction points. Retain the full route, including temporary exits. Exclude origins and true terminals from direct ML. Count each ordered train, current station and destination combination once. A training match means at least one compatible example by train number and endpoint codes. It cannot establish reliability, train identity through renumbering, real-time input availability or actual model performance.

| Winter reference population | Count |
|---|---:|
| Scheduled train numbers with at least one in-scope passenger call | 2,338 |
| Fewer than two in-scope intermediate calls | 294 |
| At least two such calls | 2,044 |
| All scheduled intermediate pairs seen in training | 883 |
| Some pairs seen | 789 |
| No pair seen | 372 |
| Train numbers with any match | 1,672 |
| At least one matched pair seen in both training and validation | 1,615 |
| Matched train numbers with at least five training journeys across their observed routes | 1,323 |
| Unique scheduled directed pairs | 184,133 |
| Matched pairs in training | 137,699 |
| Matched pairs in both training and validation | 132,724 |

The original 158 files covered 149 train numbers with at least one matching direct training pair. Now 1,672 of 2,044 structurally eligible winter trains have a match (81.8%). 883 of 2,044 have examples for the entire direct route (43.2%). Pair coverage is 74.8%. This is a snapshot census. A train may have only one historical example. Current operations, additions, cancellations, exceptions, unmatched aliases and timetable changes limit these numbers. Do not advertise universal coverage. No model was fitted. No test performance was evaluated.

| Area, overlapping | Structurally eligible trains touching area | Trains with a match anywhere on route |
|---|---:|---:|
| Northern Railway | 1,692 | 1,388 |
| North Central Railway | 1,004 | 865 |
| Delhi-NCR | 1,075 | 916 |

A total of 449 winter train numbers touch the union without touching NR. The 1,470 distinct in-scope public timetable station codes are drawn from a wider 1,594-code candidate directory that also contains operational points. Station membership uses two district and zone tables, plus timetable evidence and legacy records. The NCRPB constituent list includes Delhi and specified districts of Haryana, UP and Rajasthan. Historical district labels predate certain boundary changes. Review split districts and ambiguous codes before claiming exhaustive boundaries. Unknown zone and coordinate flags are separate. For example NPBR gained timetable zone evidence but was unsequenced in the earlier data.

## Remaining gaps
Of the 372 unmatched structurally eligible services, 117 have no CSV in the pinned train catalog, 162 have no retained winter rows, 52 supplied rows without an accepted pair, and 41 have pairs outside training only. Independent arrival records touch 105 of these services but lack the historical report timestamps required to reproduce this trigger rule. Never replace a report timestamp with actual arrival. Obtain dated report logs for these services. Resolve the 22 unknown sequenced codes in coverage/unknown_sequenced.csv by service and date, including renamed stations. Verify train numbers and route changes, especially 25036. The old timetable has zero eligible intermediate calls there while the observed route yields pairs. Review special services and avoid assuming every current-only train ran last winter. Additional recording periods may help sparse trains. The 294 trains without two eligible intermediate calls need a separate product fallback policy.

## How to use the outputs
1. Start with coverage/inventory.csv. Import train numbers as text to preserve leading zeros. Filter winter_timetable and structural to True. Use roster_check and matched_training_pairs for exact timetable evidence. Status is a broader observed-data screen. It may disagree with the timetable. coverage/gaps.csv includes partial and unmatched structural routes.
2. coverage/schedule_vs_history.parquet is indexed by train, current, destination. Positive train, validation and test columns count distinct runs in each split. coverage/pair_support.parquet includes additional observed combinations without a scheduled match. coverage/scheduled_runs.parquet derives nominal service dates from the origin weekday mask and validity only. coverage/winter_routes.parquet preserves the full public schedule for each in-scope service. Reported station and service coverage is based on train numbers and station codes. A schedule match does not establish a dated route-version match.
3. coverage/union.csv also checks dated public GTFS, RailGrid active calls, and two pjay arrival periods. Those sources identify additional candidates only. The wider inventory has 3,378 numbers across different periods. Do not treat this as the December 2026 active train total. There are 2,483 files in the pinned train catalog for the union. We reused 158 and collected 2,325 more, including 2,033 from the winter roster and 292 from supplementary evidence. coverage/retrieval.csv contains original and winter subset digests. Original downloads total 5,066,604,156 bytes for the additional files. winter/ retains their 1,690,727 winter rows as filtered gzip CSVs with adjacent metadata.
4. screen/ holds compressed, reconstructed observation columns for additional trains. raw_csv_row_index is local to the winter slice on these trains. Original V2.1 indices remain unchanged in original/. Do not join different versions by positional ID. Use train number, date, reconstructed sequence and code for the screened trigger. Do not feed identifiers, outcome counts, actual destination data, split membership or audit flags into ML.
5. The wider screen found 6,330,203 pairs across 65,174 runs including 78,751 boundary-quarantined pairs. The counts span profiles outside the winter snapshot as well. They include 3,081,435 training, 1,505,449 validation and 1,664,568 test pairs. These are feasibility counts, not a release of the final ML context and targets. The train-level screen counts 1,705 services with any training pair, of which 33 lack a matching scheduled winter pair. The stricter matched count is 1,672. Original train 12004 retains 624 training pairs with all 21 intermediate combinations represented in both training and validation. No origin trigger should be inferred for NDLS.
6. Weather work should use coverage/trigger_weather_keys.parquet, coverage/weather_stations_final.csv and coverage/weather_grids.csv. Earlier weather tables are intermediate evidence. There are 675,372 unique trigger keys including quarantine. CKLA and SHGN have 137 triggers requiring grid review. The 349 known active cells have 198 missing coordinate keys in the old cache, plus time gaps. The separate weather handoff includes the earlier weather cache. Historical dates extend into February 2026. Retrospective ERA5 is distinct from causal forecast inputs.

## Reproduction and limitations
The code uses Python 3.12, pandas 2.2, numpy, requests and pyarrow. All current checks can be reviewed offline. From the extracted folder run python code/verify.py to independently count valid pairs by ordered time matrix and verify the whole-journey split. It reads the screened endpoints and does not independently recertify source classifications. Check coverage/independent_checks.txt. The original 158 pair counts matched by train and split. The supplied original/observation_eligibility.parquet is the V2.1 three-region variant.

To rebuild in a separate copy with empty coverage/, screen/ and unchanged inputs, run code/parse.py, inventory.py, extend.py, screen.py, summarize.py, finalize.py and verify.py in that order using Python. Never carry .done markers across changed input hashes or rule versions. The two stage helper modules are imports only. collect.py is only for restoring missing train downloads from the pinned catalog. fetch.py is only for missing pjay or GTFS files. Avoid network work when earlier inputs pass checksums.

The screen preserves Stage 1 sequence, duplicate and hard chronology rules on additional files with a vectorized next-NR annotation. It computes full-journey last sequence and checks downstream reports for staleness across all zones. New equal-time intermediate candidates without a public stop match are conservatively withheld. This is not a full WTT versus PTT classification audit. Before model release, verify unresolved equal-time points, conflict records, actual versioned schedules and aliases, then rebuild canonical context and target tables and revalidate causal features. Predictor report must strictly precede reliable destination arrival. Whole runs crossing Jan 1 or Jan 16 2026 00:00 IST are quarantined. Other services lacking report timestamps were not merged as artificial triggers.

## Data sources
- Neo2308/indianrailways-gtfs on GitHub, public PTT cache e163cec65e68851a8053be647fdf720258ffc873 and GTFS b340b7048e99c18330ad333e8210d61161ac7a43. The PTT screen applies published origin running days and profile dates and omits PEXP and TRST classes. It cannot reconstruct all day-specific exceptions.
- Hugging Face yadavsaurabh/indian-railways-runs d131017ee61b65681a1908025b93813169e8fb8f, GPL-3.0 as declared in its catalog. Both trains/ and trains_1/ were searched.
- Hugging Face pjay-in/indian-railways-delays 6a0c261774b710db3fe2287701ccfce67466f54f, historical completion dates through Feb 7, 2026 and December 2026 snapshot. Arrival-presence evidence is separate from training. RailGrid 134shubhamyadav/railgrid-india 52a1dba64e392fcf7f55eb14fb82fe6b643c7ddd supplies an additional active-service list.
- IR station zone-category directory via rishitachoudhury7/Indian_Railways_network, CRIS reference via b24280-cmd/railway-station-tiering, prior RSTGCN zone cross-check, https://ncrpb.nic.in/ncrconstituent.html and project scripts from https://github.com/tasshhh/AWS-Winter-Hack.
- Keep private. This bundle contains third-party data with independent terms. No public redistribution clearance is implied.
