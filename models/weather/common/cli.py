"""Command-line interface for Fog Mode H5 input preparation (models.weather.common)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from .contract import (
    EXPECTED_H4_MANIFEST_SHA256,
    EXPECTED_STAGE3C_DATA_ID,
    verify_stage_manifest,
)
from .pipeline import run_inputs_pipeline


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def build_parser() -> argparse.ArgumentParser:
    repo = _default_repo_root()
    p = argparse.ArgumentParser(
        prog="python -B -m models.weather.common",
        description="Fog Mode H5 (H5-v1) Agent 1 — Prepare, audit, and publish local inputs.",
    )
    p.add_argument("--repo-root", type=Path, default=repo, help="Repository root path.")
    p.add_argument("--v22-root", type=Path, default=None, help="Explicit path to V2.2/Release directory.")
    p.add_argument(
        "--stage3c-audit",
        type=Path,
        default=None,
        help="Explicit path to models/gradient_boosting/local/inputs/audit.json.",
    )
    p.add_argument("--h4-dir", type=Path, default=None, help="Explicit path to models/historical/artifacts/v1/.")
    p.add_argument(
        "--weather-root",
        type=Path,
        default=None,
        help="Explicit path to materialized weather_v2_forecasts_20261219 directory.",
    )
    p.add_argument(
        "--weather-extra-root",
        type=Path,
        action="append",
        default=[],
        help="Additional explicit weather release root(s) to check for conflicting copies.",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Published stage output directory (default: <repo-root>/models/weather/local/inputs/h5_v1).",
    )
    p.add_argument("--memory-limit", type=str, default="1.5GB", help="DuckDB memory limit (default: 1.5GB).")
    p.add_argument("--threads", type=int, default=4, help="DuckDB worker threads (default: 4).")
    p.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify an existing published inputs stage directory and exit.",
    )
    p.add_argument(
        "--verify-subset",
        choices=("all", "train", "validation"),
        default="all",
        help="Subset to verify with --verify-only (default: all).",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()
    out_dir = (
        args.out_dir.resolve()
        if args.out_dir is not None
        else (repo_root / "models" / "weather" / "local" / "inputs" / "h5_v1").resolve()
    )

    if args.verify_only:
        res = verify_stage_manifest(
            out_dir,
            subset=args.verify_subset,
            expected_data_id=EXPECTED_STAGE3C_DATA_ID,
            expected_h4_manifest_sha256=EXPECTED_H4_MANIFEST_SHA256,
        )
        print(
            json.dumps(
                {
                    "status": "verified",
                    "stage_dir": str(out_dir),
                    "manifest_path": res["manifest_path"],
                    "manifest_sha256": res["manifest_sha256"],
                    "subset": res["subset"],
                    "verified_file_count": res["verified_file_count"],
                },
                indent=2,
            )
        )
        return 0

    res = run_inputs_pipeline(
        repo_root=repo_root,
        out_dir=out_dir,
        v22_root=args.v22_root,
        stage3c_audit_path=args.stage3c_audit,
        h4_dir=args.h4_dir,
        weather_root=args.weather_root,
        weather_extra_roots=args.weather_extra_root,
        memory_limit=args.memory_limit,
        threads=args.threads,
    )
    printable = {k: v for k, v in res.items() if k != "audit"}
    print(json.dumps(printable, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
