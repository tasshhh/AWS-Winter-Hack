"""Preserve and unpack the complete, unfiltered NTES archive (Nov 2025 snapshot) for the V2 pipeline.

    py scripts/timetable/ntes_archive.py                      # unpack (refuses if the folder exists)
    py scripts/timetable/ntes_archive.py --verify             # check archive and every extracted file
    py scripts/timetable/ntes_archive.py --install-from PATH  # copy a verified archive into raw/ if absent

Reads data/timetable/raw/ntes_cache_2025_11/indianrailways-gtfs.tar.gz after checking its SHA-256
against the pinned value (also in source_manifest.json), and writes every member to
data/timetable/ntes_2025_11/ with all zones and all stations kept. The archive's single top-level
folder is dropped from the output paths; inventory.csv keeps the original member name. The raw archive
is never modified or replaced: --install-from copies only when the destination is absent and the source
matches the pinned checksum, and reuses a byte-identical existing file (from the independent
implementation's snapshot.py).

Outputs (in data/timetable/ntes_2025_11/, git-ignored):
  inventory.csv     every extracted file: archive member, extracted path, bytes, sha256
  trains_index.csv  one row per cache-data train profile: PTT/WTT point counts and first/last station
  ARCHIVE_INFO.json archive checksum, source revision and counts
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import tarfile
from pathlib import Path, PurePosixPath

from common import DATA, NTES_ARCHIVE, NTES_DIR, NTES_REVISION, NTES_SHA256, STATIONS, load_manifest, sha256_file

ARCHIVE = NTES_ARCHIVE
ARCHIVE_KEY = ARCHIVE.relative_to(DATA).as_posix()
REVISION = NTES_REVISION
S = set(STATIONS)


def install(dest: Path = ARCHIVE, source: Path | None = None) -> Path:
    """Ensure dest holds the pinned archive. Copy source only when dest is absent and source matches the
    pinned SHA-256. Never overwrite: a differing existing dest stops with an error and is left unchanged."""
    if not dest.exists():
        if source is None or not Path(source).is_file() or sha256_file(Path(source)) != NTES_SHA256:
            raise SystemExit("Missing or unverified source archive. Nothing copied.")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(source, "rb") as src, dest.open("xb") as out:
            shutil.copyfileobj(src, out)
    if sha256_file(dest) != NTES_SHA256:
        raise SystemExit(f"Existing archive {dest} differs from the pinned checksum. Retained unchanged.")
    return dest.resolve()


def profiles(path: Path = ARCHIVE):
    """Stream (member name, raw trainServiceProfile dict or None) for every train file, all zones, without
    extracting anything."""
    with tarfile.open(path, "r:gz") as tf:
        for m in tf:
            if not m.isfile() or "/cache-data/" not in m.name or "/searches/" in m.name or not m.name.endswith(".json"):
                continue
            yield m.name, ((json.load(tf.extractfile(m)) or {}).get("pd") or {}).get("trainServiceProfile")


def verify_extraction(out: Path = NTES_DIR) -> dict:
    """Re-hash every extracted file against inventory.csv, and confirm the inventory covers every archive member."""
    with open(out / "inventory.csv", newline="", encoding="utf-8") as f:
        inv = list(csv.DictReader(f))
    bad = [r["path"] for r in inv if not (out / r["path"]).is_file() or sha256_file(out / r["path"]) != r["sha256"]]
    with tarfile.open(ARCHIVE) as tf:
        members = {m.name for m in tf.getmembers() if m.isfile()}
    missing = sorted(members - {r["archive_member"] for r in inv})
    return {"files_checked": len(inv), "mismatched": bad, "archive_members_not_extracted": missing,
            "ok": not bad and not missing}


def safe_relative(name: str) -> PurePosixPath:
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts or any(("\\" in part or ":" in part) for part in p.parts):
        raise ValueError(f"unsafe archive member: {name}")
    return p


def extract(out: Path) -> list[dict]:
    rows = []
    with tarfile.open(ARCHIVE) as tf:
        members = tf.getmembers()
        tops = {PurePosixPath(m.name).parts[0] for m in members}
        if len(tops) != 1:
            raise SystemExit(f"expected one top-level folder in the archive, found {sorted(tops)}")
        for m in members:
            if m.isdir():
                continue
            if not m.isfile():
                raise SystemExit(f"unsupported archive member type: {m.name}")
            rel = PurePosixPath(*safe_relative(m.name).parts[1:])
            dest = out.joinpath(*rel.parts)
            dest.parent.mkdir(parents=True, exist_ok=True)
            h = hashlib.sha256()
            n = 0
            with tf.extractfile(m) as src, open(dest, "wb") as f:
                for chunk in iter(lambda: src.read(1 << 20), b""):
                    f.write(chunk)
                    h.update(chunk)
                    n += len(chunk)
            rows.append({"archive_member": m.name, "path": rel.as_posix(), "bytes": n, "sha256": h.hexdigest()})
    return rows


def train_index(inventory: list[dict]) -> list[dict]:
    out = []
    for r in inventory:
        p = r["path"]
        if not (p.startswith("cache-data/") and not p.startswith("cache-data/searches/") and p.endswith(".json")):
            continue
        j = json.loads((NTES_DIR / p).read_text(encoding="utf-8"))
        prof = ((j or {}).get("pd") or {}).get("trainServiceProfile") or {}
        ptt = prof.get("vTrainServiceSchedulePTT") or []
        wtt = prof.get("vTrainServiceScheduleWTT") or []
        out.append({
            "train_no": Path(p).stem, "path": p, "has_profile": bool(prof),
            "validFrom": prof.get("validFrom"), "validTo": prof.get("validTo"),
            "daysOfRunFromSourceNumeric": prof.get("daysOfRunFromSourceNumeric"),
            "ptt_points": len(ptt), "wtt_points": len(wtt),
            "first_ptt_station": ptt[0]["station"] if ptt else None,
            "last_ptt_station": ptt[-1]["station"] if ptt else None,
            "ptt_points_at_five_stations": sum(x["station"] in S for x in ptt),
            "wtt_points_at_five_stations": sum(x["station"] in S for x in wtt),
        })
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="replace an existing extraction (the raw archive is never replaced)")
    ap.add_argument("--verify", action="store_true", help="verify the archive and the extraction; write nothing")
    ap.add_argument("--install-from", type=Path, help="copy a verified archive into raw/ when it is absent")
    args = ap.parse_args()

    install(ARCHIVE, args.install_from)
    entry = load_manifest()["files"].get(ARCHIVE_KEY)
    digest = sha256_file(ARCHIVE)
    if not entry or digest != entry["sha256"] or digest != NTES_SHA256:
        raise SystemExit(f"checksum mismatch for {ARCHIVE}: got {digest}")
    if args.verify:
        result = verify_extraction()
        print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in result.items()}))
        raise SystemExit(0 if result["ok"] else 1)
    if args.install_from:
        print(f"archive verified at {ARCHIVE}")
        return
    if NTES_DIR.exists():
        if not args.force:
            raise SystemExit(f"{NTES_DIR} exists; rerun with --force to replace it")
        shutil.rmtree(NTES_DIR)
    NTES_DIR.mkdir(parents=True)

    inventory = extract(NTES_DIR)
    trains = train_index(inventory)
    write_csv(NTES_DIR / "inventory.csv", inventory)
    write_csv(NTES_DIR / "trains_index.csv", trains)
    info = {
        "archive": ARCHIVE_KEY,
        "archive_sha256": digest,
        "archive_bytes": ARCHIVE.stat().st_size,
        "source": "https://github.com/Neo2308/indianrailways-gtfs",
        "source_revision": REVISION,
        "extracted_files": len(inventory),
        "extracted_bytes": sum(r["bytes"] for r in inventory),
        "train_profiles": sum(t["has_profile"] for t in trains),
        "train_files": len(trains),
        "search_files": sum(r["path"].startswith("cache-data/searches/") for r in inventory),
        "filtered": False,
    }
    (NTES_DIR / "ARCHIVE_INFO.json").write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
    print(f"extracted {len(inventory):,} files to {NTES_DIR} ({info['train_profiles']:,} train profiles)")


if __name__ == "__main__":
    main()
