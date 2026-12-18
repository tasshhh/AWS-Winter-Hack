# Adding trains (and the future bulk-inventory plan)

The backend's live-mode inventory is two JSON files under `backend/app/data/`. Adding a train needs **no code
change**, only data.

| File | Holds | Read by |
|---|---|---|
| `trains.json` | Halts and schedule times per train | `Registry.from_files()` |
| `ml_pairs.json` | Verified `(current, destination)` pairs the model may predict, per train | `Registry.from_files()` |

## Add one train (hackathon procedure, about 15 minutes each)

1. **Get its halts.** Preferred: ask for approval to spend **one** RailRadar call (`trains/{no}/live?date=...`),
   save the response under `backend/tests/fixtures/`, and copy the passenger halts into `trains.json` (this is how
   12004 and 12003 were added). Alternative with no API call: take the halts from the static timetable in
   `Fog_Mode_Expanded/Expanded/inputs/routes.json.gz`, but **only the halt rows with `halt != null` plus origin and
   destination**, and note that the static file lists only a subset of halts for Shatabdis (see the caveats below).
2. **Write the entry** in `trains.json`:

   ```json
   "12345": {
     "name": "Train Name",
     "source": "railradar_recorded_20261218",
     "stops": [
       {"code": "NDLS", "name": "New Delhi",  "arr": null, "dep": 370},
       {"code": "GZB",  "name": "Ghaziabad",  "arr": 400,  "dep": 402},
       {"code": "LJN",  "name": "Lucknow Jn", "arr": 780,  "dep": null}
     ]
   }
   ```

   Times are **minutes after midnight IST of the origin date** (so 25:10 is `1510`); `arr` is `null` at the origin
   and `dep` is `null` at the terminus. An optional `"coverage"` per stop overrides the default
   (`ml` when the train has verified pairs, else `baseline_only`; the last stop is `terminal_carry_forward`).
   The loader rejects duplicate stations and times that go backwards.
3. **Add its verified pairs** to `ml_pairs.json` (omit the train if it has none; it then gets the carry-forward
   baseline only). A pair belongs only if the V2.2 `review/pair_support.parquet` row has `train > 0` and
   `validation > 0`.
4. Run `backend\.venv\Scripts\python -m pytest -q`; `/api/v1/trains` now lists the train.

Use **provider** station codes (Lucknow Jn is `LJN`). `LJN` and `LKO` are different stations in the project's station
directory and are never aliased.

## Why pair-level coverage is mandatory

The model was trained and validated on specific `(current station, destination)` pairs. A station that is a valid
destination from one position may have no examples from another, and a prediction for an unverified pair would be an
extrapolation. The backend therefore sends only verified pairs to the model and gives every other pair the labelled
carry-forward estimate. For 12004, `GZB->CNB` is verified; `NDLS->CNB` is not (the origin is never a trigger) and
`CNB->GZB` is not (opposite direction).

## Future: generating the inventory from existing data (documented, not implemented)

Planned approach, to be built only if the demo needs more than about 15 trains:

- **Candidate trains**: `V2.2/Release/review/trains.csv` (`structural == True`, 2,044 winter services) joined with
  `review/pair_support.parquet` (149,099 verified pairs). Rank by pair count and `matched_and_validated_data`.
- **Station sequence and scheduled times**: `Fog_Mode_Expanded/Expanded/inputs/routes.json.gz` (17,551 trains), then
  filter to passenger halts using the Stage 1/2A pass-through rule from the data team (do not redefine it here).
- **Verified pairs**: generate `ml_pairs.json` directly from `pair_support.parquet` (`train > 0 and validation > 0`).
- **Live status**: fetched on demand per run through the shared cache; nothing is queried in advance. The inventory is
  static schedule data; only running status uses the API quota.

Caveats found while checking (so they are not rediscovered):

- The static `routes.json.gz` entries for 12004 and 12003 flag only 3 of the 9 live halts as halts (`halt != null`), and
  12003's static arrival at NDLS is 22:25 while the live feed shows 22:35. A bulk-generated inventory therefore needs the
  halt-classification rule applied and a reconciliation against a current source before it is used as a *current* schedule.
  The V2.2 README also warns that the 2025 public timetable may omit service changes.
- Historical timetable data is not automatically the current operational timetable. Keep `verified_current_timetable: false`
  until a current source confirms it.
- `trains.csv` train numbers are zero-padded in some files (`01025`); the API uses five-digit numbers.
