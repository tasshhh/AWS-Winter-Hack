"""Add weather_mapping_valid to stage2a/*.parquet while keeping all railway-only rows."""
from lookup import *


def apply_weather_mapping_flag():
    authoritative = load_authoritative_weather_mapping()
    assert authoritative is not None, "Authoritative weather mapping file not found"

    total_rows = 0
    invalid_rows = 0
    trig_total = 0
    trig_invalid = 0
    station_summary = []

    for path in sorted((root / "stage2a").glob("*.parquet")):
        df = pd.read_parquet(path)
        add_weather_mapping_valid(df, station_col="station_code", authoritative=authoritative)
        cols = [c for c in df.columns if c != "weather_mapping_valid"]
        idx = cols.index("station_key") + 1
        cols.insert(idx, "weather_mapping_valid")
        df = df[cols]
        save(df, path)

        total_rows += len(df)
        invalid_rows += int((~df["weather_mapping_valid"]).sum())
        trig = df[df["eligible_trigger"]]
        trig_total += len(trig)
        trig_invalid += int((~trig["weather_mapping_valid"]).sum())
        bad = df[~df["weather_mapping_valid"]]
        if len(bad):
            station_summary.append(
                bad[["station_code", "station_key", "eligible_trigger", "eligible_destination"]]
            )

    print(f"stage2a total observations preserved: {total_rows}")
    print(f"stage2a weather_mapping_valid == True:  {total_rows - invalid_rows}")
    print(f"stage2a weather_mapping_valid == False: {invalid_rows}")
    print(f"eligible triggers preserved:            {trig_total}")
    print(f"eligible triggers weather valid == True:  {trig_total - trig_invalid}")
    print(f"eligible triggers weather valid == False: {trig_invalid}")
    if station_summary:
        s = pd.concat(station_summary, ignore_index=True)
        g = s.groupby(["station_code", "station_key"], as_index=False).agg(
            observations=("eligible_trigger", "size"),
            eligible_triggers=("eligible_trigger", "sum"),
            eligible_destinations=("eligible_destination", "sum"),
        )
        print("\nStations with weather_mapping_valid == False:")
        print(g.sort_values(["eligible_triggers", "observations"], ascending=False).to_string(index=False))


if __name__ == "__main__":
    apply_weather_mapping_flag()
