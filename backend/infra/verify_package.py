"""Helpers for build_lambda.ps1 (standard library only; no AWS access, no network).

  python verify_package.py model <sqlite> [--sha256 HEX] [--identity HEX] [--forbid-under DIR]
      Checks that <sqlite> is a real SQLite file with the H4 `meta` table, prints its SHA-256 and manifest identity
      as JSON, and fails if an expected value is given and differs. With --forbid-under it also fails when the model
      lives inside DIR (the staging folder the build wipes). Run BEFORE anything is deleted.
  python verify_package.py h6 <bin> [--sha256 HEX] [--forbid-under DIR]
      Checks that <bin> is the expected 5,421,960-byte H6 U1 binary matching the approved SHA-256 (or --sha256),
      prints its SHA-256 and size as JSON, and fails if inside --forbid-under DIR.
  python verify_package.py zip <zip> [<sqlite>] [--h6 <bin>]
      Checks that the ZIP contains exactly the requested model/H6 entries under models/, byte-for-byte identical to
      their sources, and no unexpected models/* entries or backslash paths.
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
H6_ENTRY = "models/h6_u1_v1.bin"
H6_SIZE = 5421960
H6_DEFAULT_SHA256 = "209605489a5a5596bc34d10304685122f52e82dca3707208656208a17dcb2390"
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


def check_h6(path: Path, sha256: str | None = None, forbid_under: Path | None = None) -> dict:
    if not path.is_file():
        raise SystemExit(f"H6 file not found: {path}")
    if forbid_under is not None and _inside(path, forbid_under):
        raise SystemExit(
            f"the H6 asset is inside the build staging folder ({forbid_under}), which every build deletes and "
            f"recreates: it would be destroyed. Keep the H6 asset OUTSIDE that folder. Nothing was changed.")
    size = path.stat().st_size
    if size != H6_SIZE:
        raise SystemExit(f"H6 file size mismatch: expected {H6_SIZE} bytes, file is {size} bytes")
    expected = (sha256 or H6_DEFAULT_SHA256).lower()
    actual = sha256_file(path)
    if actual.lower() != expected:
        raise SystemExit(f"H6 SHA-256 mismatch: expected {expected}, file is {actual}")
    return {"path": str(path), "size_bytes": size, "sha256": actual}


def _zip_entry_sha256(z: zipfile.ZipFile, entry: str) -> str:
    h = hashlib.sha256()
    with z.open(entry) as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_zip(zip_path: Path, model: Path | None, h6: Path | None = None) -> dict:
    expected_models: set[str] = set()
    if model is not None:
        expected_models.add(ENTRY)
    if h6 is not None:
        expected_models.add(H6_ENTRY)

    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        bad = [n for n in names if "\\" in n]
        if bad:
            raise SystemExit(f"zip contains backslash paths (Linux cannot import them): {bad[:3]}")
        found_models = [n for n in names if n.startswith("models/") and not n.endswith("/")]
        unexpected = [n for n in found_models if n not in expected_models]
        if unexpected:
            raise SystemExit(f"zip contains unexpected model asset(s): {unexpected}")

        out: dict = {"zip": str(zip_path), "model": None, "entries": len(names)}
        if model is not None:
            if ENTRY not in names:
                raise SystemExit(f"zip does not contain {ENTRY}")
            packaged, source = _zip_entry_sha256(z, ENTRY), sha256_file(model)
            if packaged != source:
                raise SystemExit(f"packaged model differs from the source: zip {packaged}, source {source}")
            out.update({"model": ENTRY, "model_sha256": packaged, "identical_to_source": True})

        if h6 is not None:
            if H6_ENTRY not in names:
                raise SystemExit(f"zip does not contain {H6_ENTRY}")
            packaged_h6, source_h6 = _zip_entry_sha256(z, H6_ENTRY), sha256_file(h6)
            if packaged_h6 != source_h6:
                raise SystemExit(f"packaged H6 differs from the source: zip {packaged_h6}, source {source_h6}")
            out.update({"h6": H6_ENTRY, "h6_sha256": packaged_h6, "h6_identical_to_source": True})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("model")
    m.add_argument("path", type=Path)
    m.add_argument("--sha256")
    m.add_argument("--identity")
    m.add_argument("--forbid-under", type=Path, help="fail if the model lives inside this folder (the staging dir)")
    h = sub.add_parser("h6")
    h.add_argument("path", type=Path)
    h.add_argument("--sha256")
    h.add_argument("--forbid-under", type=Path, help="fail if the H6 asset lives inside this folder (the staging dir)")
    z = sub.add_parser("zip")
    z.add_argument("zip", type=Path)
    z.add_argument("model", type=Path, nargs="?")
    z.add_argument("--h6", type=Path, default=None, help="expected bundled H6 U1 binary")
    a = ap.parse_args()
    if a.cmd == "model":
        out = check_model(a.path, a.sha256, a.identity, a.forbid_under)
    elif a.cmd == "h6":
        out = check_h6(a.path, a.sha256, a.forbid_under)
    else:
        out = check_zip(a.zip, a.model, a.h6)
    print(json.dumps(out))


if __name__ == "__main__":
    sys.exit(main())
