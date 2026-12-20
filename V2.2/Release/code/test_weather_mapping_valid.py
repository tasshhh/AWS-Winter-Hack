"""Focused checks for weather_mapping_valid using authoritative status and CKLA/SHGN fallback."""
import pandas as pd
from lookup import (
    add_weather_mapping_valid,
    load_authoritative_weather_mapping,
    unresolved_weather_stations,
)


def test_authoritative_and_fallback():
    assert unresolved_weather_stations == ["CKLA", "SHGN"]

    # 1. Authoritative mapping loaded from station_crosswalk.csv / weather_stations_final.csv
    #    when the archived research crosswalk is present locally; otherwise verify fallback logic.
    auth = load_authoritative_weather_mapping()
    if auth is not None:
        assert auth.loc["CKLA"] == False
        assert auth.loc["SHGN"] == False
        assert auth.loc["GZB"] == True
        assert auth.loc["WLA"] == True
        assert auth.loc["SHG"] == False  # unresolved non-trigger station in authoritative crosswalk

        # 2. Prefer authoritative status wherever available (including alias canonicalization and unresolved non-triggers),
        #    and fall back to ~isin(unresolved_weather_stations) for stations absent from the crosswalk.
        df = pd.DataFrame(
            {
                "current_station_code": ["GZB", "CKLA", "SHGN", "SHG", "MBLP", "OUT_OF_DIR"],
            }
        )
        out = add_weather_mapping_valid(df.copy(), authoritative=auth)
        assert len(out) == len(df), "Must retain all railway rows (never drop CKLA/SHGN)"
        assert list(out["weather_mapping_valid"]) == [True, False, False, False, True, True]
    else:
        print("Note: archived weather crosswalk not present; skipping authoritative crosswalk check")

    # 3. Authoritative status overrides fallback if a station were later resolved in the crosswalk
    resolved_auth = pd.Series({"CKLA": True, "SHGN": False, "GZB": True})
    out_resolved = add_weather_mapping_valid(
        pd.DataFrame({"current_station_code": ["CKLA", "SHGN", "GZB"]}),
        authoritative=resolved_auth,
    )
    assert list(out_resolved["weather_mapping_valid"]) == [True, False, True]

    # 4. Fallback when authoritative mapping has no entry (or is empty) matches ~isin(["CKLA", "SHGN"])
    out_empty_auth = add_weather_mapping_valid(
        pd.DataFrame({"current_station_code": ["GZB", "CKLA", "SHGN", "SHG"]}),
        authoritative=pd.Series(dtype=bool),
    )
    assert list(out_empty_auth["weather_mapping_valid"]) == [True, False, False, True]


if __name__ == "__main__":
    test_authoritative_and_fallback()
    print("weather_mapping_valid checks passed")
