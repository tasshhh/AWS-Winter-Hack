"""Write the measured handoff, hash every artifact, and reload the resulting ZIP."""
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
O=ROOT/"output"


def load(name):
    return json.loads((O/name).read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(frame,columns):
    lines=["| "+" | ".join(columns)+" |","| "+" | ".join(["---"]*len(columns))+" |"]
    for row in frame[columns].itertuples(index=False,name=None):
        lines.append("| "+" | ".join("" if pd.isna(v) else str(v).replace("|","/") for v in row)+" |")
    return "\n".join(lines)


def included():
    return sorted(p for p in ROOT.rglob("*") if p.is_file() and
                  "__pycache__" not in p.parts and ".venv" not in p.parts and
                  not p.name.endswith(".tmp"))


def main():
    validation=load("independent_validation.json")
    assert validation["status"]=="passed"
    summary,inventory=load("summary.json"),load("inventory.json")
    requests=[json.loads(line) for line in (ROOT/"cache"/"requests.jsonl").read_text(
        encoding="utf-8").splitlines()]
    api_log=pd.DataFrame(requests)
    api_log["category"]=api_log.name.str.split("/").str[0]
    request_counts=api_log.groupby("category").agg(
        attempts=("success","size"),successes=("success","sum"))
    request_counts["failures"]=request_counts.attempts-request_counts.successes
    request_counts.reset_index().to_csv(O/"request_counts.csv",index=False)
    api_log.to_csv(O/"request_log.csv",index=False)
    failed=api_log[~api_log.success]
    failed.to_csv(O/"api_failures.csv",index=False)
    cache=[]
    for path in included():
        if "cache" not in path.parts or path.suffix==".jsonl" or path.name.endswith((".meta.json",".url")):
            continue
        meta=path.with_suffix(".meta.json")
        legacy_url=Path(str(path)+".url")
        source={}
        if meta.exists():
            source=json.loads(meta.read_text(encoding="utf-8"))
        elif legacy_url.exists():
            source={"url":legacy_url.read_text(encoding="utf-8"),
                    "retrieved_at":None,"status":"preserved_legacy"}
        cache.append(dict(path=path.relative_to(ROOT).as_posix(),sha256=digest(path),
                          bytes=path.stat().st_size,url=source.get("url"),
                          retrieved_at=source.get("retrieved_at"),status=source.get("status"),
                          original=path.is_relative_to(ROOT/"input")))
    pd.DataFrame(cache).to_csv(ROOT/"cache_manifest.csv",index=False)
    total=summary["trigger_rows"]
    overall=[]
    for feature in ["era5_complete","observed_visibility_numeric","observed_visibility_valid",
                    "observation_event","prediction_time_available"]:
        a,b=summary["before"][feature],summary["after"][feature]
        overall.append(dict(feature=feature,before=f"{a:,} ({100*a/total:.3f}%)",
                            after=f"{b:,} ({100*b/total:.3f}%)",
                            before_stations=summary["before_stations"][feature],
                            after_stations=summary["after_stations"][feature]))
    coverage=pd.read_csv(O/"coverage.csv")
    subset=coverage[(coverage.phase=="after") & (coverage.feature=="era5_complete") &
                    coverage.dimension.isin(["split","region_overlapping"])]
    halt=pd.read_csv(O/"12004_halt_review.csv",keep_default_na=False)
    sample=pd.read_csv(O/"example_12004.csv",keep_default_na=False,dtype={"train_no":str})
    missing=pd.read_csv(O/"example_missing_location.csv",keep_default_na=False,dtype={"train_no":str})
    pending=load("pending_downloads.json")
    pending_hours=sum(p["missing_hours"] for p in pending)
    initially_missing=sum(p["missing_hours"] for p in load("initial_download_plan.json"))
    new_requests=load("observation_requests.json")
    observations=pd.read_parquet(O/"observations.parquet")
    airports=observations.groupby("station").agg(reports=("station","size"),first=("obs","min"),last=("obs","max"))
    airports.reset_index().to_csv(O/"airport_observation_counts.csv",index=False)
    new_codes=set(new_requests["new_corridor_codes"])
    new_counts=airports[airports.index.isin(new_codes)].reset_index()
    request_units=0.0
    for path in (ROOT/"cache"/"era5").glob("*.meta.json"):
        m=json.loads(path.read_text(encoding="utf-8"))
        days=(pd.Timestamp(m["end_date"])-pd.Timestamp(m["start_date"])).days+1
        request_units+=len(m["coordinates"])*max(1,days/14)
    before=summary["before"]["era5_complete"]
    after=summary["after"]["era5_complete"]
    review=pd.read_csv(O/"inactive_location_review_queue.csv")
    report=f"""# Weather coverage V1 - completed acquisition/audit with explicit gaps

## Result

Preserved all **{total:,} triggers** at **{inventory['station_codes']:,} stations**, including
{inventory['input_split_counts']['boundary_quarantine']:,} quarantine rows. Retrospective ERA5
coverage increased from **{before:,} to {after:,}** triggers (+{after-before:,}).
**{summary['unresolved_trigger_rows']:,} trigger mappings remain unresolved**; they were not dropped.
Prediction-time-available coverage is **zero** because historical publication/receipt evidence
is absent. This is a completed weather collection/audit package, not a causal-feature release.

{table(pd.DataFrame(overall),['feature','before','after','before_stations','after_stations'])}

The denominator is the expanded trigger inventory, not the old 64,679-report cohort. Before
and after use the same current station decisions and the same exact report-time cutoffs.
The valid-visibility measure includes CAVOK; numeric visibility deliberately does not.
Each of the five ERA5 variables has the same trigger coverage as `era5_complete`.

## Phase 1 - inventory and geography

- Original files are unchanged and verified against `input_hashes.json`. All
  {inventory['unique_trigger_keys']:,} composite trigger keys are distinct.
- Journey start dates: {inventory['start_date_min']} through {inventory['start_date_max']}.
  Actual cutoffs: {inventory['cutoff_min']} through {inventory['cutoff_max']}.
  {inventory['report_date_differs_from_train_date']:,} report dates differ from train start dates;
  {inventory['february_report_rows']:,} reports fall in February IST.
- Measured provisional controls: {inventory['provisional_known_cells']} known cells,
  {inventory['provisional_active_cells']} active cells, {inventory['legacy_cells']} old cells,
  {inventory['absent_active_cells']} missing active and {inventory['absent_known_cells']} missing
  known cells. These are computed, not hardcoded acceptance counts.
- CKLA: reference cell (30.50, 74.00), PTT/GTFS/observation candidate (30.50, 74.25).
  SHGN: reference/observation cell (27.00, 76.75), PTT/GTFS candidate (27.00, 76.50).
  All candidate evidence is retained in `candidate_cells.csv`. Both choices are cached;
  neither is assigned to their combined {inventory['ambiguous_trigger_rows']} triggers.
  No new independent geographical evidence establishes which is correct.
- SRBH and KRKH retain supplied GTFS-plus-observation coordinates; invalid PTT (1,1)
  is never used. WLA is grid-agreement-only and has no point-based METAR join.
- {len(review)} unresolved/dubious nontrigger stations are a separate queue. This includes
  missing coordinates, code/zone ambiguity and large conflicts (e.g. ML and GRMR);
  no conflicting sources are averaged. `unknown_sequenced.csv` remains untouched.
- Other accepted points are inherited decisions, not newly independently surveyed locations.

## Phase 2 - real acquisition and timing

ERA5 covers **{inventory['window_start']} through {inventory['window_end']}**:
**{summary['grid_cells']} unique cells x {inventory['window_hours']} hours**,
**{summary['grid_cell_hours']:,} unique cell-hours**. The store includes all known directory
cells and the conflict candidates. {inventory['legacy_hour_rows']:,} old cell-hours were
verified against their raw JSON and reused without value changes. The station-hour store has
**{summary['station_hour_rows']:,} rows** across all {inventory['directory_stations']:,}
directory stations, including explicit missing rows for unresolved stations.
Missing required cell-hours before collection: **{initially_missing:,}** for each of the
five fields; all have now been populated in the grid cache.
Remaining planned cell-hours: **{pending_hours:,}** (`pending_downloads.json`).

Variables and units are temperature/dew point (C), relative humidity (%), wind (km/h),
and precipitation (mm), model `era5`, nearest cell, default elevation adjustment.
Namespaced coordinate keys replace potentially colliding integer IDs.
Every requested and returned coordinate was checked; see `returned_coordinates.csv`.
Only missing contiguous date intervals were fetched, with 12004 cells first, then missing
trigger volume, then the remaining directory cells. Cached JSON and request metadata
are checkpointed after each success. There is no interpolation or visibility imputation.

### Request accounting

{table(request_counts.reset_index(),['category','attempts','successes','failures'])}

These are actual HTTP attempts from `cache/requests.jsonl`; errors and retries are preserved
in `api_failures.csv`, not hidden. Conservative successful ERA5 weighted-request estimate:
{request_units:.2f} location/two-week units (an estimate, not the provider's measured quota).
Requests use at most eight coordinates per batch and weighted pacing below free-tier limits;
429 responses would trigger bounded exponential backoff and Retry-After handling.
Two preliminary read-only data probes (airport catalogue and one ERA5 day) returned 200 before
the collector; their bodies were not cached, so they are not included in the table.
Eight preliminary documentation-tool requests included one 404 for an unavailable IEM page;
the relevant successful source pages were subsequently saved by the collector.
No OpenWeather environment key was present, no OpenWeather endpoint was called, and no
historical entitlement was inferred. No account, purchase or chargeable endpoint was used.

### Airport observations

The original {summary['observations_before']:,} reports from {summary['airports_before']} airports
are retained. The final store contains {summary['observations_after']:,} reports from
{summary['airports_after']} airports. The India ASOS catalogue was screened against all
eligible directory points, not just current training rows. New corridor request codes:
{', '.join(new_requests['new_corridor_codes']) or '(none)'}.

Newly requested corridor airports that actually returned reports:

{table(new_counts,['station','reports','first','last'])}

Previously requested airports reuse November 30-February 2 observations, including cached
empty-site evidence, and request the February 3-4 tail. Newly selected airports request
the full padded window. The IEM end date is exclusive. No-report airport requests are
distinguished from transport errors in the cache and catalogue review.

Selection is the nearest airport **with an eligible report**, distance <=30 km,
observation age between 0 and 90 minutes inclusive. Missing numeric visibility is not
replaced by another airport's value. Matched distance mean/max:
{summary['airport_distance_km']['mean']:.3f}/{summary['airport_distance_km']['max']:.3f} km.
Matched observation-age mean/max:
{summary['observation_age_minutes']['mean']:.3f}/{summary['observation_age_minutes']['max']:.3f} minutes.
All matches retain raw METAR, airport code and time; masks, parse exceptions and spatial
links are provided. `9999` is a >=10,000 m bound, `0000` is <50 m, CAVOK is separate with
numeric missingness. No GFS/humidity filling and no inference that low visibility means fog.

### Causal gap investigation

The saved Open-Meteo historical-weather documentation describes ERA5 reanalysis with a
multi-day delay. Historical Forecast documentation describes stitched first hours, without
per-value historical publication times. Single Runs documentation explicitly says run time
is **initialisation**, not publication; most archived models begin April 2, 2026, after this
cohort. The earlier IFS archive is described as including hindcasts. Current model-update
schedules are not proof of actual winter-2025/26 availability. No run has been certified as
published and available before these trigger cutoffs, and no forecast was joined as causal.

IEM export provides observation time, not historical receipt time. `receipt_at_utc` is
therefore null, while new HTTP retrieval times are recorded separately. No zero-latency
assumption is made. Neither report-time matching nor real-data status makes a value causal.
All six causal weather columns remain null. Reanalysis/observations are audit-only files;
identifiers, split, source batch, journey ID and downstream-pair counts are never predictors.
No destination conditions or future outcomes were consulted.

## 12004: all public halts checked

The unchanged existing repository PTT audit identifies nine public halts in its pinned
November 2025 snapshot. AMS/CPB are working-only points, not public halts. That audit is
supporting evidence, not a new official timetable verification.

{table(halt,['station_code','directory_present','triggers','before_complete','after_complete','complete_cached_hours'])}

NDLS and ON have reusable weather but **no 12004 trigger in the supplied inventory**.
No trigger is fabricated and railway eligibility is not changed. LJN is absent from the
regional directory and trigger set; it is not substituted with LKO. For PHD the accepted
reference point is corroborated by the supplied observation coordinate; the PTT/GTFS point
is about 8.4 km away. Both still round to the same ERA5 cell, which does not establish
point-level agreement. The full location audit is in `12004_halt_review.csv`.

Actual 12004 row (not a synthetic example):

{table(sample,['train_no','date','station_code','reported_at_ist','hour','temperature_2m','relative_humidity_2m'])}

Actual missing-location example (all five ERA5 fields remain missing):

{table(missing,['train_no','date','station_code','reported_at_ist','location_status'])}

## Phase 3 - independent verification and coverage

After reloading outputs, a separate validator independently indexed all trigger ERA5 rows,
selected **every** METAR using binary search and a second distance formula, and rechecked
every station-hour row. Original hashes, raw response units/coordinates, exact cutoffs,
uniqueness, no-future-observation boundaries, missingness and untouched split metadata were
checked. {validation['unit_tests']} focused edge-case tests passed. This is independent
computational verification, not an external human review.

Final complete-ERA5 coverage by split and overlapping region:

{table(subset,['dimension','group','total_triggers','covered_triggers','total_stations','covered_stations'])}

Regional memberships **overlap** and must not be added. The union is reported separately.
`coverage.csv` contains before/after counts for every feature, split, station and region,
plus each 12004 station. No journey or trigger was excluded for missing weather.
`independent_validation.json` contains the check ledger.

## Reproduction, hashes and sources

See `README.md` for Windows PowerShell offline rebuild and resumable download commands.
The package includes original inputs, standalone scripts, tests, raw new responses, URL and
retrieval metadata, cache manifest, file SHA-256 manifest, crosswalks, hourly data, trigger
lookups, unresolved records and examples.

Sources: [Open-Meteo ERA5](https://open-meteo.com/en/docs/historical-weather-api),
[historical forecasts](https://open-meteo.com/en/docs/historical-forecast-api),
[single runs](https://open-meteo.com/en/docs/single-runs-api),
[model updates](https://open-meteo.com/en/docs/model-updates),
[IEM](https://mesonet.agron.iastate.edu/request/download.phtml),
[IEM dataset](https://mesonet.agron.iastate.edu/info/datasets/metar.html).
Source HTML snapshots, request URLs and hashes are included.
Open-Meteo/ECMWF Copernicus ERA5 attribution: CC BY 4.0; IEM and original railway terms
remain separate. This is a private research handoff, not permission for public redistribution.
"""
    (ROOT/"REPORT.md").write_text(report,encoding="utf-8")
    (O/"source_evidence.json").write_text(json.dumps({
        "preliminary_data_probes":2,"preliminary_documentation_tool_requests":8,
        "preliminary_documentation_404":1,"collector_attempts":len(requests),
        "collector_failed_attempts":len(failed),"era5_weighted_units_estimate":request_units,
        "fees_incurred":0,"openweather_calls":0,"causal_availability_certified":False
    },indent=2),encoding="utf-8")
    files=[p for p in included() if p.name not in ["package_manifest.json","FILES.sha256"]]
    manifest=[dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=digest(p))
              for p in files]
    (ROOT/"package_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    hashes=[f"{digest(p)}  {p.relative_to(ROOT).as_posix()}" for p in included()
            if p.name!="FILES.sha256"]
    (ROOT/"FILES.sha256").write_text("\n".join(hashes)+"\n",encoding="utf-8")
    archive=ROOT.with_suffix(".zip")
    with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for path in included():
            z.write(path,(Path(ROOT.name)/path.relative_to(ROOT)).as_posix())
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert len(z.infolist())==len(included())
        for path in included():
            data=z.read((Path(ROOT.name)/path.relative_to(ROOT)).as_posix())
            assert hashlib.sha256(data).hexdigest()==digest(path),path
    archive_hash=digest(archive)
    Path(str(archive)+".sha256").write_text(f"{archive_hash}  {archive.name}\n",encoding="utf-8")
    print(json.dumps({"archive":str(archive),"bytes":archive.stat().st_size,
                      "sha256":archive_hash,"files":len(included()),
                      "zip_reloaded_and_all_members_hash_checked":True},indent=2))


if __name__=="__main__":
    main()
