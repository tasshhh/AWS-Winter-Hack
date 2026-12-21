"""Stage 1 Download: Retrieve all 158 unfiltered train CSVs and station references.

Downloads unmodified raw bytes for all 158 trains listed in data/manifest.json
from the pinned Hugging Face dataset revision, verifies every SHA-256 checksum
and byte size against manifest.json, copies verified local 12004.csv cleanly if
its checksum matches (never modifying V1 files), and fetches pinned all-India
station-to-zone/name reference files into data/v2/raw/reference/.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import io
import json
import os
import shutil
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
V1_MANIFEST_PATH = REPO_ROOT / "data" / "manifest.json"
V1_TRAIN_12004_PATH = REPO_ROOT / "data" / "raw" / "trains" / "12004.csv"

V2_ROOT = REPO_ROOT / "data" / "v2"
V2_RAW_TRAINS_DIR = V2_ROOT / "raw" / "trains"
V2_RAW_REF_DIR = V2_ROOT / "raw" / "reference"
V2_META_DIR = V2_ROOT / "metadata"

HF_DATASET_REPO = "https://huggingface.co/datasets/yadavsaurabh/indian-railways-runs"
HF_DATASET_REVISION = "d131017ee61b65681a1908025b93813169e8fb8f"

# Override the optional local archive with RSTGCN_ZIP_PATH.
# The `.copilot/repos/RSTGCN/...` default below is a machine-specific fallback retained for backward compatibility.
RSTGCN_ZIP_PATH = Path(
    os.environ.get("RSTGCN_ZIP_PATH")
    or Path.home() / ".copilot" / "repos" / "RSTGCN" / "Indian-Railway-Network-and-Delays.zip"
).expanduser()
RSTGCN_MEMBER_ZONES = "Indian-Railway-Network-and-Delays/stations_zones_mapping.json"

PINNED_REFERENCES = [
    {
        "id": "ir_zone_category_list_cleaned",
        "filename": "Railway_station_zone-category_wise_list_CLEANED.csv",
        "repo": "https://github.com/rishitachoudhury7/Indian_Railways_network",
        "revision": "14d825a3bc6b20e1e64360a4cfbb1931c5646824",
        "url": (
            "https://raw.githubusercontent.com/rishitachoudhury7/Indian_Railways_network/"
            "14d825a3bc6b20e1e64360a4cfbb1931c5646824/Railway_station_zone-category_wise_list_CLEANED.csv"
        ),
        "description": "Indian Railways official zone/division/category passenger station list (all zones).",
    },
    {
        "id": "cris_stations_final",
        "filename": "stations_final.csv",
        "repo": "https://github.com/b24280-cmd/railway-station-tiering",
        "revision": "2dcf7b6f779673b127b1ceb9506dcae754941702",
        "url": (
            "https://raw.githubusercontent.com/b24280-cmd/railway-station-tiering/"
            "2dcf7b6f779673b127b1ceb9506dcae754941702/stations_final.csv"
        ),
        "description": "All-India geocoded station master with station code, name, railway zone, and division.",
    },
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    total = 0
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
            total += len(chunk)
    return h.hexdigest(), total


def quick_validate_csv_header(path: Path) -> dict[str, Any]:
    """Verify UTF-8 header and count non-empty lines without modifying file."""
    with path.open("rb") as fh:
        first_chunk = fh.read(4096)
    if not first_chunk:
        raise ValueError(f"{path.name}: empty file")
    stripped = first_chunk.lstrip()
    if stripped.startswith(b"<!DOCTYPE") or stripped.startswith(b"<html"):
        raise ValueError(f"{path.name}: HTML payload instead of CSV")

    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if not header or len(header) != 24:
            raise ValueError(f"{path.name}: unexpected header column count {len(header) if header else 0}")
        row_count = 0
        for row in reader:
            if row:
                row_count += 1
    return {"column_count": len(header), "data_row_count": row_count, "header": header}


def pin_hf_url(manifest_url: str) -> str:
    if "/resolve/main/" in manifest_url:
        return manifest_url.replace("/resolve/main/", f"/resolve/{HF_DATASET_REVISION}/", 1)
    return manifest_url


def download_one_train(
    filename: str,
    entry: dict[str, Any],
    timeout: int,
    max_retries: int,
    force: bool,
) -> dict[str, Any]:
    train_no = filename[:-4]
    expected_sha = entry["sha256"]
    expected_bytes = int(entry["bytes"])
    pinned_url = pin_hf_url(entry["url"])
    dest = V2_RAW_TRAINS_DIR / filename

    # Reuse already verified V2 file if present and not forcing
    if dest.exists() and not force:
        actual_sha, actual_bytes = sha256_file(dest)
        if actual_sha == expected_sha and actual_bytes == expected_bytes:
            csv_info = quick_validate_csv_header(dest)
            return {
                "train_no": train_no,
                "filename": filename,
                "file_path": str(dest.relative_to(REPO_ROOT)).replace("\\", "/"),
                "source_url": pinned_url,
                "manifest_original_url": entry["url"],
                "dataset_repo": HF_DATASET_REPO,
                "dataset_revision": HF_DATASET_REVISION,
                "acquisition_mode": "reused_v2_verified",
                "downloaded_at_utc": datetime.fromtimestamp(dest.stat().st_mtime, tz=timezone.utc).isoformat(),
                "http_status_code": None,
                "bytes": actual_bytes,
                "expected_bytes": expected_bytes,
                "sha256": actual_sha,
                "expected_sha256": expected_sha,
                "manifest_sha256_match": True,
                "manifest_bytes_match": True,
                "data_row_count": csv_info["data_row_count"],
                "column_count": csv_info["column_count"],
            }

    # Copy verified existing local 12004.csv cleanly without modifying V1
    if filename == "12004.csv" and V1_TRAIN_12004_PATH.exists() and not force:
        local_sha, local_bytes = sha256_file(V1_TRAIN_12004_PATH)
        if local_sha == expected_sha and local_bytes == expected_bytes:
            shutil.copy2(V1_TRAIN_12004_PATH, dest)
            copied_sha, copied_bytes = sha256_file(dest)
            csv_info = quick_validate_csv_header(dest)
            return {
                "train_no": train_no,
                "filename": filename,
                "file_path": str(dest.relative_to(REPO_ROOT)).replace("\\", "/"),
                "source_url": pinned_url,
                "manifest_original_url": entry["url"],
                "dataset_repo": HF_DATASET_REPO,
                "dataset_revision": HF_DATASET_REVISION,
                "acquisition_mode": "copied_verified_local_12004",
                "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
                "http_status_code": 200,
                "bytes": copied_bytes,
                "expected_bytes": expected_bytes,
                "sha256": copied_sha,
                "expected_sha256": expected_sha,
                "manifest_sha256_match": copied_sha == expected_sha,
                "manifest_bytes_match": copied_bytes == expected_bytes,
                "data_row_count": csv_info["data_row_count"],
                "column_count": csv_info["column_count"],
            }

    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            with requests.get(
                pinned_url,
                timeout=timeout,
                stream=True,
                headers={"User-Agent": "fog-mode-v2-stage1-downloader/1.0"},
            ) as resp:
                resp.raise_for_status()
                tmp = dest.with_suffix(".csv.part")
                h = hashlib.sha256()
                size = 0
                with tmp.open("wb") as fh:
                    for chunk in resp.iter_content(chunk_size=1024 * 256):
                        if chunk:
                            fh.write(chunk)
                            h.update(chunk)
                            size += len(chunk)
                tmp.replace(dest)
                actual_sha = h.hexdigest()
                downloaded_at_utc = datetime.now(timezone.utc).isoformat()
                csv_info = quick_validate_csv_header(dest)
                return {
                    "train_no": train_no,
                    "filename": filename,
                    "file_path": str(dest.relative_to(REPO_ROOT)).replace("\\", "/"),
                    "source_url": pinned_url,
                    "final_url": resp.url,
                    "manifest_original_url": entry["url"],
                    "dataset_repo": HF_DATASET_REPO,
                    "dataset_revision": HF_DATASET_REVISION,
                    "acquisition_mode": "downloaded_hf_pinned",
                    "downloaded_at_utc": downloaded_at_utc,
                    "http_status_code": resp.status_code,
                    "content_type": resp.headers.get("Content-Type"),
                    "etag": resp.headers.get("ETag"),
                    "bytes": size,
                    "expected_bytes": expected_bytes,
                    "sha256": actual_sha,
                    "expected_sha256": expected_sha,
                    "manifest_sha256_match": actual_sha == expected_sha,
                    "manifest_bytes_match": size == expected_bytes,
                    "data_row_count": csv_info["data_row_count"],
                    "column_count": csv_info["column_count"],
                }
        except Exception as exc:
            last_err = exc
            if attempt < max_retries:
                time.sleep(min(2.0 * attempt, 8.0))

    raise RuntimeError(f"Failed to download {filename} from {pinned_url}: {last_err}")


def download_references(timeout: int, force: bool) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    V2_RAW_REF_DIR.mkdir(parents=True, exist_ok=True)

    for ref in PINNED_REFERENCES:
        dest = V2_RAW_REF_DIR / ref["filename"]
        if dest.exists() and not force:
            sha, size = sha256_file(dest)
            results.append(
                {
                    "id": ref["id"],
                    "filename": ref["filename"],
                    "file_path": str(dest.relative_to(REPO_ROOT)).replace("\\", "/"),
                    "repo": ref["repo"],
                    "revision": ref["revision"],
                    "source_url": ref["url"],
                    "description": ref["description"],
                    "acquisition_mode": "reused_v2_existing",
                    "downloaded_at_utc": datetime.fromtimestamp(dest.stat().st_mtime, tz=timezone.utc).isoformat(),
                    "http_status_code": None,
                    "bytes": size,
                    "sha256": sha,
                }
            )
            continue

        resp = requests.get(
            ref["url"],
            timeout=timeout,
            headers={"User-Agent": "fog-mode-v2-stage1-downloader/1.0"},
        )
        resp.raise_for_status()
        raw = resp.content
        if not raw or raw.lstrip().startswith(b"<!DOCTYPE"):
            raise ValueError(f"Reference {ref['filename']} returned empty or HTML payload.")
        dest.write_bytes(raw)
        results.append(
            {
                "id": ref["id"],
                "filename": ref["filename"],
                "file_path": str(dest.relative_to(REPO_ROOT)).replace("\\", "/"),
                "repo": ref["repo"],
                "revision": ref["revision"],
                "source_url": ref["url"],
                "final_url": resp.url,
                "description": ref["description"],
                "acquisition_mode": "downloaded_github_pinned",
                "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
                "http_status_code": resp.status_code,
                "content_type": resp.headers.get("Content-Type"),
                "bytes": len(raw),
                "sha256": sha256_bytes(raw),
            }
        )

    # Extract local RSTGCN stations_zones_mapping.json as an unmodified cross-check reference
    if RSTGCN_ZIP_PATH.exists():
        dest_json = V2_RAW_REF_DIR / "rstgcn_stations_zones_mapping.json"
        with zipfile.ZipFile(RSTGCN_ZIP_PATH, "r") as zf:
            raw_json = zf.read(RSTGCN_MEMBER_ZONES)
        dest_json.write_bytes(raw_json)
        zip_sha, zip_size = sha256_file(RSTGCN_ZIP_PATH)
        results.append(
            {
                "id": "rstgcn_stations_zones_mapping",
                "filename": dest_json.name,
                "file_path": str(dest_json.relative_to(REPO_ROOT)).replace("\\", "/"),
                "source_archive": RSTGCN_ZIP_PATH.name,
                "source_archive_sha256": zip_sha,
                "source_archive_bytes": zip_size,
                "archive_member": RSTGCN_MEMBER_ZONES,
                "description": "KoyenaChowdhury/RSTGCN station-to-zone mapping (cross-check reference).",
                "acquisition_mode": "extracted_local_archive",
                "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
                "bytes": len(raw_json),
                "sha256": sha256_bytes(raw_json),
            }
        )

    return results


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Stage 1: Download & verify all 158 unfiltered train CSVs and station references into data/v2/."
    )
    parser.add_argument("--workers", type=int, default=8, help="Parallel download workers (default: 8).")
    parser.add_argument("--timeout", type=int, default=90, help="HTTP timeout in seconds (default: 90).")
    parser.add_argument("--retries", type=int, default=4, help="Retries per train file (default: 4).")
    parser.add_argument("--force", action="store_true", help="Force re-download even if verified file exists.")
    args = parser.parse_args()

    if not V1_MANIFEST_PATH.exists():
        print(f"ERROR: Manifest not found at {V1_MANIFEST_PATH}", file=sys.stderr)
        return 1

    V2_RAW_TRAINS_DIR.mkdir(parents=True, exist_ok=True)
    V2_RAW_REF_DIR.mkdir(parents=True, exist_ok=True)
    V2_META_DIR.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(V1_MANIFEST_PATH.read_text(encoding="utf-8"))
    train_entries = sorted(
        ((k, v) for k, v in manifest.items() if k.endswith(".csv") and k[:-4].isdigit()),
        key=lambda kv: kv[0],
    )
    print(f"Found {len(train_entries)} train CSVs in {V1_MANIFEST_PATH}.")

    t0 = time.monotonic()
    train_results: list[dict[str, Any]] = []
    errors: list[str] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        future_map = {
            pool.submit(download_one_train, fname, entry, args.timeout, args.retries, args.force): fname
            for fname, entry in train_entries
        }
        done_count = 0
        for fut in concurrent.futures.as_completed(future_map):
            fname = future_map[fut]
            done_count += 1
            try:
                res = fut.result()
                train_results.append(res)
                if done_count % 25 == 0 or done_count == len(train_entries):
                    elapsed = time.monotonic() - t0
                    print(f"  [{done_count:>3}/{len(train_entries)}] completed ({elapsed:.1f}s)")
            except Exception as exc:
                errors.append(f"{fname}: {exc}")
                print(f"  ERROR {fname}: {exc}", file=sys.stderr)

    train_results.sort(key=lambda r: r["train_no"])

    print("Downloading & verifying station reference files...")
    ref_results = download_references(timeout=args.timeout, force=args.force)
    for r in ref_results:
        print(f"  ref {r['filename']}: {r['bytes']:,} bytes, sha256={r['sha256'][:16]}...")

    sha_mismatches = [r["filename"] for r in train_results if not r["manifest_sha256_match"]]
    byte_mismatches = [r["filename"] for r in train_results if not r["manifest_bytes_match"]]

    download_manifest = {
        "stage": "v2_stage1_download",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "hf_dataset_repo": HF_DATASET_REPO,
        "hf_dataset_revision": HF_DATASET_REVISION,
        "v1_manifest_source": str(V1_MANIFEST_PATH.relative_to(REPO_ROOT)).replace("\\", "/"),
        "v1_manifest_sha256": sha256_file(V1_MANIFEST_PATH)[0],
        "summary": {
            "expected_train_files": len(train_entries),
            "downloaded_or_verified_train_files": len(train_results),
            "failed_train_files": len(errors),
            "sha256_matches": sum(1 for r in train_results if r["manifest_sha256_match"]),
            "sha256_mismatches": sha_mismatches,
            "byte_mismatches": byte_mismatches,
            "total_train_bytes": sum(r["bytes"] for r in train_results),
            "total_train_data_rows_all_years": sum(r["data_row_count"] for r in train_results),
            "reference_files_count": len(ref_results),
        },
        "errors": errors,
        "references": ref_results,
        "trains": train_results,
    }

    manifest_out = V2_META_DIR / "download_manifest.json"
    manifest_out.write_text(json.dumps(download_manifest, indent=2) + "\n", encoding="utf-8")

    # Write SHA256SUMS relative to data/v2/
    checksum_lines: list[str] = []
    for r in ref_results:
        rel = Path(r["file_path"]).relative_to("data/v2").as_posix()
        checksum_lines.append(f"{r['sha256']}  {rel}")
    for r in train_results:
        rel = Path(r["file_path"]).relative_to("data/v2").as_posix()
        checksum_lines.append(f"{r['sha256']}  {rel}")
    sha_out = V2_META_DIR / "SHA256SUMS"
    sha_out.write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")

    print("\n=== DOWNLOAD SUMMARY ===")
    print(json.dumps(download_manifest["summary"], indent=2))
    print(f"Wrote {manifest_out} and {sha_out}")

    if errors or sha_mismatches or byte_mismatches:
        print("ERROR: Some files failed or mismatched manifest checksums!", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
