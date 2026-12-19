"""Helpers for build_lambda.ps1 (standard library only; no AWS access, no network).

  python verify_package.py model <sqlite> [--sha256 HEX] [--identity HEX] [--forbid-under DIR]
      Checks that <sqlite> is a real SQLite file with the H4 `meta` table, prints its SHA-256 and manifest identity
      as JSON, and fails if an expected value is given and differs. With --forbid-under it also fails when the model
      lives inside DIR (the staging folder the build wipes). Run BEFORE anything is deleted.
  python verify_package.py zip <zip> <sqlite>
      Checks that the ZIP contains models/h4_v1.sqlite and that it is byte-for-byte identical to <sqlite>.
  python verify_package.py zip <zip>
      Checks that the ZIP contains NO model (a build without -ModelPath).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import sys
import zipfile
from pathlib import Path

ENTRY = "models/h4_v1.sqlite"
MAGIC = b"SQLite format 3\x00"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _inside(path: Path, folder: Path) -> bool:
    try:
        Path(os.path.normcase(path.resolve())).relative_to(Path(os.path.normcase(folder.resolve())))
        return True
    except ValueError:
        return False


def check_model(path: Path, sha256: str | None, identity: str | None, forbid_under: Path | None = None) -> dict:
    if not path.is_file():
        raise SystemExit(f"model file not found: {path}")
    if forbid_under is not None and _inside(path, forbid_under):
        raise SystemExit(
            f"the model is inside the build staging folder ({forbid_under}), which every build deletes and recreates: "
            f"it would be destroyed. Keep the model OUTSIDE that folder (for example backend\\dist\\h4_v1.sqlite). "
            f"Nothing was changed.")
    if path.stat().st_size == 0:
        raise SystemExit(f"model file is empty: {path}")
    with path.open("rb") as f:
        if f.read(16) != MAGIC:
            raise SystemExit(f"not a SQLite database: {path}")
    try:
        con = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
        try:
            meta = dict(con.execute("SELECT key, value FROM meta").fetchall())
        finally:
            con.close()
    except sqlite3.Error as exc:
        raise SystemExit(f"model is not a readable H4 database ({type(exc).__name__}): {path}")
    manifest = meta.get("manifest_sha256")
    if not manifest:
        raise SystemExit("model has no manifest_sha256 in its meta table")
    actual = sha256_file(path)
    if sha256 and actual.lower() != sha256.lower():
        raise SystemExit(f"model SHA-256 mismatch: expected {sha256}, file is {actual}")
    if identity and manifest.lower() != identity.lower():
        raise SystemExit(f"model identity mismatch: expected {identity}, file reports {manifest}")
    return {"path": str(path), "size_bytes": path.stat().st_size, "sha256": actual, "model_identity": manifest}


def check_zip(zip_path: Path, model: Path | None) -> dict:
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        bad = [n for n in names if "\\" in n]
        if bad:
            raise SystemExit(f"zip contains backslash paths (Linux cannot import them): {bad[:3]}")
        if model is None:
            if any(n.startswith("models/") for n in names):
                raise SystemExit("zip contains a model although none was requested")
            return {"zip": str(zip_path), "model": None, "entries": len(names)}
        if ENTRY not in names:
            raise SystemExit(f"zip does not contain {ENTRY}")
        h = hashlib.sha256()
        with z.open(ENTRY) as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    packaged, source = h.hexdigest(), sha256_file(model)
    if packaged != source:
        raise SystemExit(f"packaged model differs from the source: zip {packaged}, source {source}")
    return {"zip": str(zip_path), "model": ENTRY, "model_sha256": packaged, "identical_to_source": True,
            "entries": len(names)}


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("model")
    m.add_argument("path", type=Path)
    m.add_argument("--sha256")
    m.add_argument("--identity")
    m.add_argument("--forbid-under", type=Path, help="fail if the model lives inside this folder (the staging dir)")
    z = sub.add_parser("zip")
    z.add_argument("zip", type=Path)
    z.add_argument("model", type=Path, nargs="?")
    a = ap.parse_args()
    out = check_model(a.path, a.sha256, a.identity, a.forbid_under) if a.cmd == "model" else check_zip(a.zip, a.model)
    print(json.dumps(out))


if __name__ == "__main__":
    sys.exit(main())
