"""CLI entrypoint for Stage A cohort construction, audit, and review bundle packaging.

Usage (from repository root):
    py -3.14 -m models.experiments.h4_dec15_jan15_v1.A.run
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .cohorts import BuildConfig, build_cohorts, build_review_zip
from .contract import (
    DEFAULT_LOCAL_DIR,
    DEFAULT_MEMORY_LIMIT,
    DEFAULT_REVIEW_ZIP_PATH,
    DEFAULT_THREADS,
    DEFAULT_V22_RELEASE_ROOT,
    REPO_ROOT,
    ROLE_DIR,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Agent A: Construct whole-journey V2.2 cohorts, audit leakage, and publish COHORTS.ready.json."
    )
    parser.add_argument(
        "--v22-release-root",
        type=Path,
        default=DEFAULT_V22_RELEASE_ROOT,
        help="Path to V2.2/Release root (default: V2.2/Release).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_LOCAL_DIR,
        help="Output directory under R/A/local/.",
    )
    parser.add_argument(
        "--memory-limit",
        type=str,
        default=DEFAULT_MEMORY_LIMIT,
        help="DuckDB memory limit (default: 3GB).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=DEFAULT_THREADS,
        help="DuckDB thread limit (default: 4).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Rebuild and replace existing published outputs.",
    )
    parser.add_argument(
        "--fixture-mode",
        action="store_true",
        help="Disable full-release V2.2 row-count assertions for synthetic tests.",
    )
    parser.add_argument(
        "--skip-review-zip",
        action="store_true",
        help="Skip packaging local/agent_a_review_bundle.zip.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = BuildConfig(
        v22_release_root=args.v22_release_root,
        output_dir=args.output_dir,
        repo_root=REPO_ROOT,
        fixture_mode=args.fixture_mode,
        verify_production_expectations=not args.fixture_mode,
        memory_limit=args.memory_limit,
        threads=args.threads,
        overwrite=args.overwrite,
    )
    result = build_cohorts(cfg)

    zip_info = None
    if not args.skip_review_zip:
        zip_path = (
            DEFAULT_REVIEW_ZIP_PATH
            if args.output_dir.resolve() == DEFAULT_LOCAL_DIR.resolve()
            else (args.output_dir / "agent_a_review_bundle.zip")
        )
        zip_info = build_review_zip(zip_path, role_dir=ROLE_DIR, local_dir=args.output_dir)

    summary = {
        "status": result["ready"]["status"],
        "reused_existing": result["reused_existing"],
        "run_id": result["ready"]["run_id"],
        "ready_path": result["ready_path"],
        "index_sha256": result["ready"]["index_sha256"],
        "cohorts": {
            k: {
                "rows": v["rows"],
                "journeys": v["journeys"],
                "sample_id_sha256": v["sample_id_sha256"],
            }
            for k, v in result["ready"]["cohorts"].items()
        },
        "runtime": result["ready"]["runtime"],
        "review_zip": zip_info,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
