"""CLI entry point for Fog Mode H5-v1 inference stage (Agent 3)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from models.weather.h5.inference.contract import (
    DATA_ID_EXPECTED,
    H4_MANIFEST_SHA256_EXPECTED,
    RUN_ID,
)
from models.weather.h5.inference.runner import run_inference_stage


def _repo_root() -> Path:
    # models/weather/h5/inference/cli.py -> repo root is 4 levels up.
    return Path(__file__).resolve().parents[4]


def build_parser() -> argparse.ArgumentParser:
    root = _repo_root()
    default_w_local = root / "models" / "weather" / "local"
    parser = argparse.ArgumentParser(
        prog="python -m models.weather.h5.inference.cli",
        description="Run Fog Mode H5-v1 frozen inference (M0, H4_s1_k10, H5-A, H5-B) on validation features.",
    )
    parser.add_argument(
        "--inputs-dir",
        type=Path,
        default=default_w_local / "inputs" / RUN_ID,
        help="Path to Agent 1 published inputs stage directory (contains manifest.json & validation/features/).",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=default_w_local / "artifacts" / RUN_ID,
        help="Path to Agent 2 published H5 artifacts directory (contains manifest.json, H5-A/, H5-B/).",
    )
    parser.add_argument(
        "--h4-dir",
        type=Path,
        default=root / "models" / "historical" / "artifacts" / "v1",
        help="Path to frozen H4 artifacts directory (contains manifest.json & L1..L5.parquet).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_w_local / "predictions" / RUN_ID,
        help="Destination stage directory for published predictions, diagnostics, report, and manifest.",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=RUN_ID,
        help=f"Run identifier matching upstream manifests (default: {RUN_ID}).",
    )
    parser.add_argument(
        "--expected-data-id",
        type=str,
        default=DATA_ID_EXPECTED,
        help="Expected upstream data_id (pass empty string only with --fixture-mode).",
    )
    parser.add_argument(
        "--expected-h4-sha",
        type=str,
        default=H4_MANIFEST_SHA256_EXPECTED,
        help="Expected H4 manifest.json SHA-256 (pass empty string only with --fixture-mode).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=250_000,
        help="Max rows per in-memory vectorized scoring chunk (default: 250000).",
    )
    parser.add_argument(
        "--fixture-mode",
        action="store_true",
        help="Relax V2.2 production row/partition/train count gates for small synthetic test fixtures.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    expected_data_id = args.expected_data_id.strip() or None
    expected_h4_sha = args.expected_h4_sha.strip() or None
    if not args.fixture_mode and (expected_data_id is None or expected_h4_sha is None):
        parser.error("Production mode requires non-empty --expected-data-id and --expected-h4-sha.")

    result = run_inference_stage(
        inputs_dir=args.inputs_dir,
        artifacts_dir=args.artifacts_dir,
        h4_dir=args.h4_dir,
        output_dir=args.output_dir,
        expected_data_id=expected_data_id,
        expected_h4_manifest_sha256=expected_h4_sha,
        expected_run_id=args.run_id,
        require_production_expectations=not args.fixture_mode,
        chunk_size=args.chunk_size,
    )

    summary_out = {
        "reused": result["reused"],
        "output_dir": result["output_dir"],
        "manifest_path": result["manifest_path"],
        "manifest_sha256": result["manifest_sha256"],
        "population": result["manifest"].get("population"),
        "resources": result["manifest"].get("resources"),
    }
    print(json.dumps(summary_out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
