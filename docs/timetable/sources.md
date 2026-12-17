# Sources evaluated

| Source | Result | Used as |
|---|---|---|
| [datameet/railways](https://github.com/datameet/railways) | Downloaded. 2016 snapshot, no running days, no stop order; arrival = departure for 75 % of rows, so halts and passes cannot be told apart. | Class 0 reference |
| [yadavsaurabh/indian-railways-runs](https://huggingface.co/datasets/yadavsaurabh/indian-railways-runs) | 12,935 CSVs, 34.7 GB. 1,054 of 1,554 candidate files retrieved (2.5 GB). The other 500 return 404: they are absent from the pinned revision (`metrics/yadav_retrieval.csv`). `halts_here` is 1 on every five-station row. | Class 3, Dec 2025 – Jan 2026 |
| [pjay-in/indian-railways-delays](https://huggingface.co/datasets/pjay-in/indian-railways-delays) historical config | Downloaded completion days 1 Dec 2025 – 7 Feb 2026. Clean runs only; one timetable snapshot. | Class 3, Dec 2025 – Jan 2026 |
| pjay-in current config | Downloaded completion days 1–16 Dec 2026. All runs incl. cancelled and diverted; 14–16 Dec incomplete. | Class 3, 1–13 Dec 2026 |
| NTES cache in [Neo2308/indianrailways-gtfs@e163cec](https://github.com/Neo2308/indianrailways-gtfs/tree/e163cec65e68851a8053be647fdf720258ffc873) | 10,504 train profiles (5 null) with PTT, WTT for 4,099, running days, validity. | Class 1 |
| NTES archive, all zones, unfiltered: Neo2308/indianrailways-gtfs@e163cec (`indianrailways-gtfs.tar.gz`, SHA-256 `db3537e7…`) | Unpacked in full to `data/timetable/ntes_2025_11/`; 11,543 files. See [ntes_archive.md](ntes_archive.md). | Class 1; V2 pipeline |
| GTFS in Neo2308/indianrailways-gtfs@b340b70 | 10,594 trips, halts only, calendar windows. Feed dated 30 Aug 2026. | Class 2 |
| TAG 2026 parse in [railways-mcp@d08724f](https://github.com/shubhamyadav8901/railways-mcp) | 3,578 entries, main halts only, 188 trains excluded, Lucknow names ambiguous. | Class 2 |
| [railgrid-india@52a1dba](https://github.com/134shubhamyadav/railgrid-india) | 17,551 trains (15,318 ACTIVE) from an eRail scrape of 25 Nov 2026. Redistribution not confirmed by its author. | Class 2 |
| data.gov.in "Train time table as on 01.11.2017" | Downloaded; 5 malformed rows dropped. No newer OGD timetable found. | Class 0 reference |
| Railway Board TAG 2025/2026 PDFs | HTTP 404/403, not in the Wayback Machine. | Not available |
| IRCTC TAG e-book | Paid. | Not used |
| NTES / enquiry.indianrail.gov.in | Terms forbid building a database by systematic download. | Not crawled |
| Kaggle, MobilityDatabase, other GitHub repos (RailGrid inputs, prasenjit-27, sanh2o) | Mirrors of the sources above. | Not used |
