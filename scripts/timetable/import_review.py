"""Freeze a verified copy of the independent implementation's evidence inside this pipeline.

    py scripts/timetable/import_review.py [--source PATH]

The independent implementation (default: <main checkout>/data/timetable_review, override with --source or
TIMETABLE_REVIEW_DIR) ships a SHA256SUMS list. Every listed file is checked against it before anything is
copied; a mismatch stops the import and nothing is written. Verified files are copied unchanged to
data/timetable/independent_review/ with IMPORT_INFO.json (source path, per-file SHA-256). The source
folder is only read. Existing copies are kept unless they are byte-identical; a differing copy stops the
import.

The copy is evidence for retrieval_evidence.py and the before/after comparison. Its scripts are kept for
reference only; the consolidated pipeline does not import them.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from common import REVIEW_IMPORT, ROOT, now_utc, sha256_file

DEFAULT_SOURCE = Path(os.environ.get("TIMETABLE_REVIEW_DIR", Path.home() / "AWS-Winter-Hack" / "data" / "timetable_review"))


def read_sums(folder: Path) -> dict[str, str]:
    sums = {}
    for line in (folder / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, name = line.split(None, 1)
            sums[name.strip()] = digest
    return sums


def verify(folder: Path) -> dict[str, str]:
    sums = read_sums(folder)
    bad = [n for n, h in sums.items() if not (folder / n).is_file() or sha256_file(folder / n) != h]
    if bad:
        raise SystemExit(f"checksum mismatch or missing file in {folder}: {bad}. Nothing copied.")
    return sums


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    args = ap.parse_args()
    src = args.source.resolve()
    sums = verify(src)
    files = sorted(sums) + ["SHA256SUMS"]
    for name in files:
        dest = REVIEW_IMPORT / name
        if dest.exists() and sha256_file(dest) != sha256_file(src / name):
            raise SystemExit(f"{dest} exists and differs from the source. Inspect it; nothing replaced.")
    for name in files:
        dest = REVIEW_IMPORT / name
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src / name, dest)
    info = {"source": str(src), "verified_at_utc": now_utc(), "files_verified": len(sums),
            "files": {n: sums[n] for n in sorted(sums)}, "sha256sums_sha256": sha256_file(src / "SHA256SUMS")}
    (REVIEW_IMPORT / "IMPORT_INFO.json").write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
    print(f"verified {len(sums)} files against SHA256SUMS; copy in {REVIEW_IMPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
