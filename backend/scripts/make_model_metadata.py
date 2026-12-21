"""Regenerate canonical V2.2 model metadata (train types and railway station zones) for offline/live H4 inference.

Consuming the bundled `backend/app/data/model_metadata.json` at runtime requires no research archive.
Regenerating it with this script reads archived research inputs that are outside public Git (restore per
`docs/data.md`; no test targets, no live API calls):
  - V2.2/Release/stage2a/*.parquet (archived; canonical train_no -> train_type_normalized and V2.2 station zones)
  - Fog_Mode_Expanded/Expanded/coverage/station_directory.csv (archived; station_code -> railway_zone)
  - V2.2/Release/code/lookup.py + build.py alias/zone rules (LJN=NER and LKO=NR kept strictly distinct;
    NE -> NER; NR circular renamed stations -> NR).

Usage (from repository root, after restoring archived inputs):
    py backend/scripts/make_model_metadata.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
STAGE2A_DIR = ROOT / "V2.2" / "Release" / "stage2a"
STATION_DIRECTORY = ROOT / "Fog_Mode_Expanded" / "Expanded" / "coverage" / "station_directory.csv"
OUT = ROOT / "backend" / "app" / "data" / "model_metadata.json"

TRAIN_TYPE_NORMALIZATION_MAP: dict[str, str] = {
    "MAIL/EXPRESS": "MEX",
    "SUPERFAST": "SUF",
    "EMU - DELHI": "EMU",
}

ZONE_NORMALIZATION_MAP: dict[str, str] = {
    "NE": "NER",
}

# Canonical NR alias-update stations from V2.2/Release/code/lookup.py & build.py
NR_ALIAS_STATIONS: frozenset[str] = frozenset(
    {
        "JAIC", "GUGD", "MKDM", "SWPS", "MBLP", "MABM", "ASBS", "THWM", "MSKT", "SFM",
        "BAKK", "DUGA", "SWKE",
    }
)


def normalize_train_type(raw: str | None) -> str | None:
    if raw is None:
        return None
    s = str(raw).strip().upper()
    if not s:
        return None
    return TRAIN_TYPE_NORMALIZATION_MAP.get(s, s)


def normalize_zone(raw: str | None) -> str | None:
    if raw is None:
        return None
    s = str(raw).strip().upper()
    if not s or s == "UNKNOWN":
        return None
    return ZONE_NORMALIZATION_MAP.get(s, s)


def build_metadata() -> dict:
    # 1. Station zones from station_directory.csv + V2.2 build.py NR alias rules
    station_zones: dict[str, str] = {}
    with STATION_DIRECTORY.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            code = row["code"].strip().upper()
            zone = normalize_zone(row.get("zone"))
            if code and zone:
                station_zones[code] = zone
    for code in NR_ALIAS_STATIONS:
        station_zones[code] = "NR"

    # Cross-verify against V2.2 stage2a eligible observations (never touching targets or test labels)
    train_types: dict[str, str] = {}
    conflicts_train: list[tuple[str, str, str]] = []
    conflicts_zone: list[tuple[str, str, str]] = []

    for path in sorted(STAGE2A_DIR.glob("*.parquet")):
        tbl = pq.read_table(
            path,
            columns=[
                "train_no",
                "train_type_normalized",
                "station_code",
                "railway_zone",
                "eligible_trigger",
                "eligible_destination",
            ],
        )
        df = tbl.to_pandas()
        # Train types across all observations
        for tn, ttn in df[["train_no", "train_type_normalized"]].drop_duplicates().itertuples(index=False):
            tn_s = str(tn).strip()
            ttn_s = normalize_train_type(ttn)
            if not tn_s or not ttn_s:
                continue
            prev = train_types.get(tn_s)
            if prev is not None and prev != ttn_s:
                conflicts_train.append((tn_s, prev, ttn_s))
            train_types[tn_s] = ttn_s

        # Station zones on eligible rows (trigger or destination)
        elig = df[df["eligible_trigger"] | df["eligible_destination"]]
        for st, zn in elig[["station_code", "railway_zone"]].drop_duplicates().itertuples(index=False):
            st_s = str(st).strip().upper()
            zn_s = normalize_zone(zn)
            if not st_s or not zn_s:
                continue
            prev = station_zones.get(st_s)
            if prev is not None and prev != zn_s:
                conflicts_zone.append((st_s, prev, zn_s))
            station_zones[st_s] = zn_s

    if conflicts_train:
        raise RuntimeError(f"Conflicting train_type_normalized entries: {conflicts_train[:10]}")
    if conflicts_zone:
        raise RuntimeError(f"Conflicting station zone entries: {conflicts_zone[:10]}")

    # Explicit invariant: LJN and LKO must remain distinct with NER and NR respectively.
    assert station_zones.get("LJN") == "NER", f"Unexpected LJN zone: {station_zones.get('LJN')}"
    assert station_zones.get("LKO") == "NR", f"Unexpected LKO zone: {station_zones.get('LKO')}"

    return {
        "_meta": {
            "release": "V2.2",
            "contract_version": "3B-v1",
            "sources": [
                "V2.2/Release/stage2a/*.parquet",
                "Fog_Mode_Expanded/Expanded/coverage/station_directory.csv",
                "V2.2/Release/code/lookup.py",
                "V2.2/Release/code/build.py",
            ],
            "note": "Canonical train_type_normalized and station railway_zone mappings. LJN (NER) and LKO (NR) are distinct and never aliased.",
        },
        "train_type_normalization_map": TRAIN_TYPE_NORMALIZATION_MAP,
        "zone_normalization_map": ZONE_NORMALIZATION_MAP,
        "train_types": dict(sorted(train_types.items())),
        "station_zones": dict(sorted(station_zones.items())),
    }


def main() -> None:
    payload = build_metadata()
    OUT.write_text(json.dumps(payload, indent=1, sort_keys=False) + "\n", encoding="utf-8")
    print(
        f"Wrote {OUT} ({OUT.stat().st_size:,} bytes): "
        f"{len(payload['train_types'])} trains, {len(payload['station_zones'])} stations"
    )


if __name__ == "__main__":
    main()
