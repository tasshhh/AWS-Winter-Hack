# NTES November 2025 archive (unfiltered, all zones)

For the V2 route reconstruction. The archive holds every NTES train profile in the snapshot (public
PTT and working WTT, all stations, all zones). It was not filtered to the five stations.

## Location

| Item | Value |
|---|---|
| Extracted folder | `data\timetable\ntes_2025_11\` in the timetable worktree (`C:\Users\tanis\.copilot\copilot-worktrees\AWS-Winter-Hack\tasshhh-potential-sniffle\`) |
| Original archive (unmodified) | `data\timetable\raw\ntes_cache_2025_11\indianrailways-gtfs.tar.gz` (same worktree) |
| Archive size | 48,894,747 bytes |
| Archive SHA-256 | `db3537e78010d13ea445655f795102c9216d5322a1b368267ccd00e9424426d3` (matches `data/timetable/source_manifest.json`; re-verified after extraction) |
| Source | https://github.com/Neo2308/indianrailways-gtfs |
| Source revision | `e163cec65e68851a8053be647fdf720258ffc873` ("Update data to 9 Nov (#5)", 29 Nov 2025) |
| Snapshot date | NTES data as of 9 Nov 2025 (from the commit title) |
| Licence | None stated in the repository |

Both folders are git-ignored by `data/timetable/.gitignore`. Only the scripts and this document are tracked.

## Structure

The archive's single top folder (`indianrailways-gtfs-e163cec.../`) is removed. Every member is
extracted; nothing is dropped.

| Path (under `ntes_2025_11\`) | Files | Content |
|---|---|---|
| `cache-data\NNNNN.json` | 10,509 | One train per file. 10,504 have a `trainServiceProfile`; 5 have none. |
| `cache-data\searches\NNN.json` | 1,003 | Search responses (keys `pd`, `rc`, `rd`, `rs`); some are null. |
| `gtfs\gtfs.zip` and `gtfs\gtfs\*.txt` | 8 | GTFS feed as shipped in the repository. |
| `types\*.go` | 7 | Go type definitions from the repository. |
| root `*.go`, `go.mod`, `go.sum`, `README.md` | 16 | Fetcher and writer source from the repository. |

Total: 11,543 files, 526,216,238 bytes.

Fields the V2 pipeline needs in each train profile:

- `trainNo`, `validFrom`, `validTo`, `daysOfRunFromSourceNumeric` (7-digit Monday-first running mask)
- `vTrainServiceSchedulePTT`: public stops in order, with `station`, `pttArrivalTimeHHMM`,
  `pttDepartureTimeHHMM`, `pttArrivalDayCount`, `pttDepartureDayCount`, `pttStoppage`, `distanceFromSource`.
- `vTrainServiceScheduleWTT`: working-timetable points, including non-public ones, with `station`,
  `WTT_STA`, `WTT_STD`, `kms`, `serialNumber`. Present for 4,099 trains.

`trains_index.csv` lists each train with its file path, validity, running mask and point counts.
`inventory.csv` lists every extracted file with its archive member name, size and SHA-256.
`ARCHIVE_INFO.json` records the checksums and counts above.

## Using it from the main project directory

The main checkout (`C:\Users\tanis\AWS-Winter-Hack`, branch `main`) does not contain these files. They
were created in the timetable worktree, so the paths above are the way in. Nothing was copied into the
main checkout, and no V2 file was touched.

Read a train from Python:

```python
import json
from pathlib import Path

ROOT = Path(r"C:\Users\tanis\.copilot\copilot-worktrees\AWS-Winter-Hack\tasshhh-potential-sniffle\data\timetable\ntes_2025_11")
profile = json.loads((ROOT / "cache-data" / "00001.json").read_text(encoding="utf-8"))["pd"]["trainServiceProfile"]
for stop in profile["vTrainServiceSchedulePTT"]:
    print(stop["station"], stop["pttArrivalTimeHHMM"], stop["pttDepartureTimeHHMM"])
```

To rebuild the folder, from the worktree root (the archive must already be at the path above):

```powershell
py scripts/timetable/ntes_archive.py --force
```

The script checks the archive's SHA-256 against `source_manifest.json` and refuses to run on a mismatch.

To check the archive and every extracted file without writing anything:

```powershell
py scripts/timetable/ntes_archive.py --verify
```

This re-hashes the archive, compares the SHA-256 of each of the 11,543 extracted files with
`inventory.csv`, checks that every archive member is in the inventory, and exits non-zero on any missing
or changed file. Files added to the folder after extraction are not detected.

If `raw/ntes_cache_2025_11/indianrailways-gtfs.tar.gz` is absent, a copy obtained elsewhere can be
installed:

```powershell
py scripts/timetable/ntes_archive.py --install-from "<path to indianrailways-gtfs.tar.gz>"
```

The copy is made only when the destination is absent and the source's SHA-256 matches the pinned value.
An existing archive is never replaced.

## Limits

- The snapshot is dated 9 Nov 2025, before the Dec 2025 – Jan 2026 period. Changes made after 9 Nov
  are not in it.
- Trains absent from the cache are absent from the archive. Only 4,099 of 10,504 profiles have
  working-timetable points.
- No licence is stated in the repository, and NTES terms forbid building a database by systematic
  download. The archive is not redistributed; it stays local and git-ignored.
