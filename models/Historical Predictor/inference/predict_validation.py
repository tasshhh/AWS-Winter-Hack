"""CLI to generate optional partitioned validation predictions for Stage 3B.

Reads ONLY prepared validation feature partitions under
``models/historical/data/validation/features/*.parquet`` (never targets, test, or
boundary_quarantine), runs :class:`HistoricalPredictor`, writes Zstandard Parquet
predictions using original filenames under an isolated configuration directory,
and writes a sidecar ``manifest.json`` recording the model SHA-256 identity and
partition checksums.

Example:
    python -m models.historical.inference.predict_validation --variant H4 --min-support 3 --k 10
"""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from models.historical.inference.predictor import (
    CONTRACT_VERSION,
    DEFAULT_K,
    DEFAULT_MIN_SUPPORT,
    HistoricalPredictor,
    PREDICTION_OUTPUT_COLUMNS,
    PROHIBITED_COLUMNS,
    VARIANTS,
    _validate_k,
    _validate_min_support,
    _validate_variant,
    sha256_file,
)

DEFAULT_MODEL_DIR = Path("models/historical/artifacts/v1")
DEFAULT_VALIDATION_FEATURES_DIR = Path("models/historical/data/validation/features")
DEFAULT_OUTPUT_ROOT = Path("models/historical/inference/outputs")
EXPECTED_VALIDATION_ROWS = 1_518_787

PREDICTION_ARROW_SCHEMA = pa.schema(
    [
        pa.field("sample_id", pa.int64(), nullable=False),
        pa.field("variant", pa.string(), nullable=False),
        pa.field("min_support", pa.int64(), nullable=False),
        pa.field("k", pa.float64(), nullable=False),
        pa.field("predicted_change_min", pa.float64(), nullable=False),
        pa.field("predicted_delay_min", pa.float64(), nullable=False),
        pa.field("selected_level", pa.string(), nullable=False),
        pa.field("selected_journey_count", pa.int64(), nullable=False),
        pa.field("levels_used", pa.string(), nullable=False),
        pa.field("baseline_fallback", pa.bool_(), nullable=False),
    ]
)


def format_config_slug(variant: str, min_support: int, k: float) -> str:
    """Build a deterministic, filesystem-safe directory slug for a config."""
    v = _validate_variant(variant)
    s = _validate_min_support(min_support)
    kf = _validate_k(k)
    if kf.is_integer():
        k_str = str(int(kf))
    else:
        k_str = f"{kf:g}".replace(".", "p").replace("-", "m").replace("+", "")
    return f"{v}_s{s}_k{k_str}"


def _reject_disallowed_features_dir(features_dir: Path) -> None:
    """Refuse paths that point to targets, test, or boundary_quarantine."""
    parts = {p.lower() for p in features_dir.resolve().parts}
    forbidden_parts = {"targets", "test", "boundary_quarantine"}
    found = sorted(parts & forbidden_parts)
    if found:
        raise ValueError(
            f"Refusing to read features from forbidden split/directory component(s): {found} "
            f"({features_dir})"
        )


def _write_predictions_parquet(df: pd.DataFrame, dest_path: Path) -> None:
    ordered = df[list(PREDICTION_OUTPUT_COLUMNS)]
    table = pa.Table.from_pandas(
        ordered,
        schema=PREDICTION_ARROW_SCHEMA,
        preserve_index=False,
    )
    pq.write_table(table, dest_path, compression="zstd")


def predict_validation_directory(
    *,
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    features_dir: str | Path = DEFAULT_VALIDATION_FEATURES_DIR,
    output_dir: str | Path | None = None,
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
    variant: str = "H4",
    min_support: int = DEFAULT_MIN_SUPPORT,
    k: float = DEFAULT_K,
    fixture_mode: bool = False,
) -> dict[str, Any]:
    """Run batch inference across all prepared validation feature partitions.

    Returns the sidecar manifest dictionary written to ``<output_dir>/manifest.json``.
    """
    variant_val = _validate_variant(variant)
    min_support_val = _validate_min_support(min_support)
    k_val = _validate_k(k)

    features_path = Path(features_dir)
    _reject_disallowed_features_dir(features_path)
    if not features_path.is_dir():
        raise FileNotFoundError(
            f"Prepared validation features directory not found: {features_path}"
        )

    parquet_files = sorted(features_path.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(
            f"No prepared validation feature Parquet files found in {features_path}"
        )

    slug = format_config_slug(variant_val, min_support_val, k_val)
    target_dir = Path(output_dir) if output_dir is not None else (Path(output_root) / slug)
    target_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    if fixture_mode:
        predictor = HistoricalPredictor.from_fixture(model_dir=model_dir)
    else:
        predictor = HistoricalPredictor(model_dir=model_dir)
    load_seconds = time.perf_counter() - t0

    seen_sample_ids: set[int] = set()
    total_rows = 0
    fallback_rows = 0
    level_counts: dict[str, int] = {}
    file_entries: list[dict[str, Any]] = []

    t_pred_start = time.perf_counter()
    for src_file in parquet_files:
        # Read Parquet metadata/schema first to reject any target/prohibited columns loudly
        schema = pq.read_schema(src_file)
        prohibited = sorted(set(schema.names) & PROHIBITED_COLUMNS)
        if prohibited:
            raise ValueError(
                f"Prohibited target/audit column(s) {prohibited} found in {src_file}"
            )

        features_df = pq.read_table(src_file).to_pandas()
        preds_df = predictor.predict_batch(
            features_df,
            variant=variant_val,
            min_support=min_support_val,
            k=k_val,
        )

        # Verify exact 1:1 row and sample_id alignment for this partition
        if len(preds_df) != len(features_df):
            raise RuntimeError(
                f"Row count mismatch on {src_file.name}: "
                f"features={len(features_df)}, predictions={len(preds_df)}"
            )
        src_ids = features_df["sample_id"].to_numpy(dtype=np.int64, copy=False)
        pred_ids = preds_df["sample_id"].to_numpy(dtype=np.int64, copy=False)
        if not np.array_equal(src_ids, pred_ids):
            raise RuntimeError(
                f"sample_id alignment mismatch on {src_file.name}."
            )

        # Verify global sample_id uniqueness across all partitions
        prev_seen = len(seen_sample_ids)
        seen_sample_ids.update(int(x) for x in pred_ids.tolist())
        if len(seen_sample_ids) != prev_seen + len(pred_ids):
            raise ValueError(
                f"Duplicate sample_id detected across validation partitions at {src_file.name}."
            )

        dest_file = target_dir / src_file.name
        _write_predictions_parquet(preds_df, dest_file)

        file_rows = len(preds_df)
        total_rows += file_rows
        fallback_rows += int(preds_df["baseline_fallback"].sum())
        for lvl, cnt in preds_df["selected_level"].value_counts().items():
            level_counts[str(lvl)] = level_counts.get(str(lvl), 0) + int(cnt)

        file_entries.append(
            {
                "filename": src_file.name,
                "rows": file_rows,
                "input_sha256": sha256_file(src_file),
                "output_sha256": sha256_file(dest_file),
            }
        )

    predict_seconds = time.perf_counter() - t_pred_start

    if not fixture_mode and total_rows != EXPECTED_VALIDATION_ROWS:
        raise ValueError(
            f"Validation row count mismatch: expected {EXPECTED_VALIDATION_ROWS}, "
            f"processed {total_rows}. Pass --fixture-mode for small synthetic fixtures."
        )

    if len(seen_sample_ids) != total_rows:
        raise RuntimeError(
            f"Unique sample_id count ({len(seen_sample_ids)}) != total_rows ({total_rows})."
        )

    sidecar: dict[str, Any] = {
        "contract_version": CONTRACT_VERSION,
        "split": "validation",
        "fixture_mode": bool(fixture_mode),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_dir": str(predictor.model_dir),
        "model_manifest_sha256": predictor.model_identity,
        "config": {
            "variant": variant_val,
            "min_support": min_support_val,
            "k": k_val,
            "slug": slug,
        },
        "total_rows": total_rows,
        "unique_sample_ids": len(seen_sample_ids),
        "baseline_fallback_rows": fallback_rows,
        "selected_level_counts": dict(sorted(level_counts.items())),
        "timings_seconds": {
            "model_load": round(load_seconds, 4),
            "prediction_and_write": round(predict_seconds, 4),
        },
        "files": file_entries,
    }

    manifest_path = target_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(sidecar, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    return sidecar


def _parse_int_strict(raw: str) -> int:
    try:
        val = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Expected integer, got {raw!r}."
        ) from exc
    return val


def _parse_float_strict(raw: str) -> float:
    try:
        val = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Expected number, got {raw!r}."
        ) from exc
    if not math.isfinite(val):
        raise argparse.ArgumentTypeError(f"Expected finite number, got {raw!r}.")
    return val


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m models.historical.inference.predict_validation",
        description=(
            "Generate optional partitioned validation predictions from prepared "
            "validation features using frozen Stage 3B lookup tables."
        ),
    )
    parser.add_argument(
        "--variant",
        type=str,
        default="H4",
        choices=list(VARIANTS),
        help="Model variant to run (default: H4).",
    )
    parser.add_argument(
        "--min-support",
        dest="min_support",
        type=_parse_int_strict,
        default=DEFAULT_MIN_SUPPORT,
        help="Minimum distinct journey_count threshold (positive integer, default: 3).",
    )
    parser.add_argument(
        "--k",
        type=_parse_float_strict,
        default=DEFAULT_K,
        help="Shrinkage constant k > 0 for H4 (echoed on all variants, default: 10).",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_MODEL_DIR,
        help=f"Path to frozen artifact directory (default: {DEFAULT_MODEL_DIR}).",
    )
    parser.add_argument(
        "--features-dir",
        type=Path,
        default=DEFAULT_VALIDATION_FEATURES_DIR,
        help=(
            "Path to prepared validation features directory "
            f"(default: {DEFAULT_VALIDATION_FEATURES_DIR})."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Optional explicit output directory. Defaults to "
            "models/historical/inference/outputs/<variant>_s<min_support>_k<k>."
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help=f"Root directory for default isolated output paths (default: {DEFAULT_OUTPUT_ROOT}).",
    )
    parser.add_argument(
        "--fixture-mode",
        action="store_true",
        help="Allow synthetic fixture model/validation row counts (never use for release scoring).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    sidecar = predict_validation_directory(
        model_dir=args.model_dir,
        features_dir=args.features_dir,
        output_dir=args.output_dir,
        output_root=args.output_root,
        variant=args.variant,
        min_support=args.min_support,
        k=args.k,
        fixture_mode=args.fixture_mode,
    )
    print(
        f"Wrote {sidecar['total_rows']} validation predictions across "
        f"{len(sidecar['files'])} partition(s) for {sidecar['config']['slug']} "
        f"(model_manifest_sha256={sidecar['model_manifest_sha256']})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
