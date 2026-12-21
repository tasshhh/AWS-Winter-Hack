# Adding trains to the transitQ inventory

For a single journey, use [explicit schedule lookup](FRONTEND_INTEGRATION.md#12-explicit-train-lookup). For a permanent dropdown entry, maintain the two files below and check station coordinates. A discovered schedule alone does not qualify a station pair for H4.

| File | Holds | Read by |
|---|---|---|
| `trains.json` | Halts and schedule times per train | `Registry.from_files()` |
| `ml_pairs.json` | Verified `(current, destination)` pairs the model may predict, per train | `Registry.from_files()` |

## Add a single train

1. **Verify the passenger halts.** Use an authorized schedule source. Check the order, service date, overnight offsets and station codes. Keep raw responses private unless cleared for distribution. Historical archives may omit intermediate stops.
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
   Note that `baseline_only` marks a stop as lacking verified pair entries, not as a guarantee of carry-forward (see
   the eligibility rule below).
   The loader rejects duplicate stations and times that go backwards.
3. **Add its verified pairs** to `ml_pairs.json` (omit the train if it has none; verified pairs provide first-choice
   direct support, while unlisted trains may still qualify under the scoped `NR`/`NCR` rule below). A pair belongs
   in `ml_pairs.json` only if the V2.2 `review/pair_support.parquet` row has `train > 0` and `validation > 0`.
4. Check `backend/app/data/station_coords.json` for new stops. Consuming the tracked `station_coords.json` and
   `model_metadata.json` files needs no archive, while regenerating them with `backend/scripts/make_station_coords.py`
   or `backend/scripts/make_model_metadata.py` requires restoring the archived Expanded station directory and V2.2
   `stage2a` Parquet files (see [data and reproduction](../../docs/data.md#restoring-research-inputs)). Review changes
   before publishing.
5. Run the [offline backend tests](../../docs/testing.md) and inspect the recorded inventory locally. Fixture mode
   always uses its own seven demo routes.

Use **provider** station codes (Lucknow Jn is `LJN`). `LJN` and `LKO` are different stations in the project's station
directory and are never aliased.

## Incoming-train H4 eligibility vs. verified pairs

The backend first checks verified station pairs in `ml_pairs.json` (where `stop.coverage == "ml"`). It can also
attempt H4 for an intermediate destination marked `ml` or `baseline_only` when the latest observation is past the
origin, the train has a canonical type in `model_metadata.json`, and both the current and destination stations are in
`NR` or `NCR` (`_h4_pair_eligible` in `backend/app/service.py`). A successful lookup alone does not guarantee an H4
estimate, and a missing or invalid model artifact still falls back to carry-forward. Use the returned prediction
`basis` in the response to identify what was served.

- **Verified pair example:** On train `12004`, an observation at `GZB` for a passenger bound for `CNB` uses verified
  support (`GZB->CNB` is listed in `ml_pairs.json`), while `NDLS->CNB` (origin trigger) and `CNB->GZB` (reverse
  direction) are not eligible for H4.
- **Scoped generalization example:** An unlisted intermediate pair (even on a stop marked `baseline_only`, such as on
  a newly discovered train) may still qualify for H4 when the observation is past the origin, the train is in
  `model_metadata.json`, and both stations are in `NR` or `NCR` (whereas `LJN` is in `NER` and stays excluded).
- **Terminals and missing artifacts:** A terminal stop (`terminal_carry_forward`) remains a carry-forward projection
  where supported, and any unavailable model falls back to `baseline_carry_forward`.
- **Connecting trains are separate:** Connecting-train model support is checked strictly against verified `ml_pairs`
  coverage in `backend/app/connection_estimator.py` (and the dwell approximation remains disabled by default); the
  incoming-train `NR`/`NCR` generalization rule does not extend to connecting trains.

## Historical timetable caveats

The following sources are useful for cross-checking the recorded inventory. Restore them from the [research archive](../../docs/data.md) before use.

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
