"""Validation-split batch inference runner for Fog Mode Stage 3C.

Streams validation features without target files, scores via DelayPredictor,
verifies bidirectional exact ID coverage and reloaded Parquet integrity,
and publishes atomically into local/inference/<run_id>/.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator, Mapping
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import tempfile
import time
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .predictor import (
    CAT_FEATURES,
    CONTRACT_VERSION,
    EXPECTED_VALIDATION_ROWS,
    FEATURES,
    IDS,
    PRED_COLUMNS,
    RELEASE_NAME,
    DelayPredictor,
    PredictionArtifactError,
    PredictionInputError,
    sha256_file,
    validate_run_id,
)

DEFAULT_BATCH_SIZE = 100_000
DEFAULT_LATENCY_WARMUP = 20
DEFAULT_LATENCY_SAMPLES = 200

_PRED_ARROW_SCHEMA = pa.schema(
    [
        pa.field("sample_id", pa.int64(), nullable=False),
        pa.field("predicted_change_min", pa.float64(), nullable=False),
        pa.field("predicted_delay_min", pa.float64(), nullable=False),
    ]
)


def _default_gradient_boosting_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _resolve_iter_batches(
    iter_batches_fn: Callable[..., Iterator[dict[str, Any]]] | None = None,
) -> Callable[..., Iterator[dict[str, Any]]]:
    if iter_batches_fn is not None:
        return iter_batches_fn
    try:
        from models.gradient_boosting.inputs.pipeline import iter_batches
    except ImportError as exc:
        raise RuntimeError(
            "Agent 1's batch iterator 'models.gradient_boosting.inputs.pipeline.iter_batches' "
            "is unavailable. Ensure Agent 1's inputs package is present before scoring."
        ) from exc
    return iter_batches


def _load_json_strict(path: Path, *, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise PredictionArtifactError(f"Missing required {label}: {path}")

    def _reject(token: str) -> Any:
        raise PredictionArtifactError(f"Non-finite JSON token {token!r} in {label}: {path}")

    try:
        payload = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject)
    except PredictionArtifactError:
        raise
    except Exception as exc:
        raise PredictionArtifactError(f"Invalid JSON in {label} ({path}): {exc}") from exc
    if not isinstance(payload, dict):
        raise PredictionArtifactError(f"{label} ({path}) must be a JSON object")
    return payload


def _canonical_json_sha256(obj: Any) -> str:
    encoded = json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _verify_active_audit(
    audit_path: Path,
    *,
    expected_data_id: str,
    expected_rows: int | None = None,
) -> dict[str, Any]:
    """Verify the input-preparation stage's completed audit exists and matches the model's data_id."""
    audit = _load_json_strict(audit_path, label="Agent 1 inputs audit")
    if audit.get("contract_version") != CONTRACT_VERSION:
        raise PredictionArtifactError(
            f"Audit contract_version {audit.get('contract_version')!r} != {CONTRACT_VERSION!r}"
        )
    if audit.get("status") != "complete":
        raise PredictionArtifactError(
            f"Audit status is {audit.get('status')!r}; expected 'complete'"
        )
    if audit.get("release") != RELEASE_NAME:
        raise PredictionArtifactError(
            f"Audit release {audit.get('release')!r} != {RELEASE_NAME!r}"
        )
    if list(audit.get("features") or []) != list(FEATURES):
        raise PredictionArtifactError(
            f"Audit features {audit.get('features')!r} != {list(FEATURES)!r}"
        )
    if list(audit.get("cat_features") or []) != list(CAT_FEATURES):
        raise PredictionArtifactError(
            f"Audit cat_features {audit.get('cat_features')!r} != {list(CAT_FEATURES)!r}"
        )
    audit_data_id = audit.get("data_id")
    if audit_data_id != expected_data_id:
        raise PredictionArtifactError(
            f"Active inputs data_id ({audit_data_id!r}) does not match model manifest data_id ({expected_data_id!r})"
        )
    if "inventory" in audit and audit["inventory"] is not None:
        recomputed_id = _canonical_json_sha256(audit["inventory"])
        if recomputed_id != audit_data_id:
            raise PredictionArtifactError(
                f"Audit inventory digest ({recomputed_id}) does not match audit data_id ({audit_data_id})"
            )
    if expected_rows is not None:
        splits = audit.get("splits")
        if isinstance(splits, Mapping) and isinstance(splits.get("validation"), Mapping):
            val_meta = splits["validation"]
            for key in ("pairs", "rows", "row_count", "pair_count"):
                if key in val_meta and val_meta[key] is not None:
                    if int(val_meta[key]) != expected_rows:
                        raise PredictionArtifactError(
                            f"Audit validation {key} ({val_meta[key]}) != expected {expected_rows}"
                        )
                    break
    return audit


def _get_process_memory_bytes() -> tuple[int | None, int | None]:
    """Return (rss_bytes, peak_rss_bytes) using psutil when available."""
    try:
        import psutil
    except ImportError:
        return None, None
    proc = psutil.Process(os.getpid())
    info = proc.memory_info()
    rss = int(info.rss)
    peak = int(getattr(info, "peak_wset", getattr(info, "rss", rss)))
    return rss, peak


def _read_cpu_settings(predictor: DelayPredictor) -> dict[str, Any]:
    params = predictor.manifest.get("params", {})
    return {
        "cpu_count_logical": os.cpu_count(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "model_task_type": params.get("task_type"),
        "model_thread_count": params.get("thread_count"),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
    }


class _StreamIdLedger:
    """Memory-bounded exact ID tracker backed by a raw int64 temp file + chunked hash."""

    def __init__(self, temp_dir: Path) -> None:
        self._path = temp_dir / "_input_sample_ids.int64.bin"
        self._handle = self._path.open("wb")
        self._count = 0
        self._order_sha256 = hashlib.sha256()

    @property
    def count(self) -> int:
        return self._count

    @property
    def order_sha256(self) -> str:
        return self._order_sha256.hexdigest()

    def append(self, sample_ids: np.ndarray) -> None:
        arr = np.asarray(sample_ids, dtype="<i8")
        if arr.ndim != 1:
            raise PredictionInputError("sample_id batch must be 1D int64")
        raw_bytes = arr.tobytes()
        self._handle.write(raw_bytes)
        self._order_sha256.update(raw_bytes)
        self._count += len(arr)

    def finalize_and_load_sorted(self) -> np.ndarray:
        """Close stream file and return sorted unique-checked int64 array (~12MB at 1.52M rows)."""
        self._handle.close()
        ids = np.fromfile(self._path, dtype="<i8")
        if len(ids) != self._count:
            raise PredictionArtifactError(
                f"Input ID ledger length mismatch: wrote {self._count}, read {len(ids)}"
            )
        ids.sort()
        if len(ids) > 1 and np.any(ids[1:] == ids[:-1]):
            raise PredictionInputError(
                "Duplicate sample_id detected across validation input batches"
            )
        return ids

    def close(self) -> None:
        if not self._handle.closed:
            self._handle.close()
        if self._path.exists():
            self._path.unlink()


def _verify_reloaded_parquet(
    parquet_path: Path,
    *,
    expected_rows: int,
    input_sorted_ids: np.ndarray,
    expected_order_sha256: str,
) -> tuple[str, int]:
    """Reload written Parquet, verify schema/types/finiteness/exact order/bidirectional IDs."""
    pf = pq.ParquetFile(parquet_path)
    schema = pf.schema_arrow
    actual_names = list(schema.names)
    if tuple(actual_names) != PRED_COLUMNS:
        raise PredictionArtifactError(
            f"Reloaded Parquet columns {actual_names!r} != required {list(PRED_COLUMNS)!r}"
        )

    expected_types = {
        "sample_id": pa.int64(),
        "predicted_change_min": pa.float64(),
        "predicted_delay_min": pa.float64(),
    }
    for col, exp_type in expected_types.items():
        actual_type = schema.field(col).type
        if actual_type != exp_type:
            raise PredictionArtifactError(
                f"Reloaded Parquet column {col!r} has type {actual_type}, expected {exp_type}"
            )

    total_rows = 0
    order_hash = hashlib.sha256()
    emitted_chunks: list[np.ndarray] = []

    for rg_idx in range(pf.num_row_groups):
        table = pf.read_row_group(rg_idx)
        sids = table["sample_id"].to_numpy(zero_copy_only=False)
        p_chg = table["predicted_change_min"].to_numpy(zero_copy_only=False)
        p_del = table["predicted_delay_min"].to_numpy(zero_copy_only=False)

        if sids.dtype != np.dtype("int64"):
            raise PredictionArtifactError(f"Reloaded sample_id dtype is {sids.dtype}, expected int64")
        if p_chg.dtype != np.dtype("float64") or p_del.dtype != np.dtype("float64"):
            raise PredictionArtifactError("Reloaded prediction columns must be float64")
        if table["sample_id"].null_count or table["predicted_change_min"].null_count or table["predicted_delay_min"].null_count:
            raise PredictionArtifactError("Reloaded predictions contain null values")
        if not (np.isfinite(p_chg).all() and np.isfinite(p_del).all()):
            raise PredictionArtifactError("Reloaded predictions contain non-finite values")

        sids_le = np.asarray(sids, dtype="<i8")
        order_hash.update(sids_le.tobytes())
        emitted_chunks.append(sids_le.copy())
        total_rows += len(sids_le)

    if total_rows != expected_rows:
        raise PredictionArtifactError(
            f"Reloaded Parquet row count {total_rows} != expected {expected_rows}"
        )

    if order_hash.hexdigest() != expected_order_sha256:
        raise PredictionArtifactError(
            "Reloaded Parquet sample_id ordering does not match input stream order"
        )

    emitted_ids = (
        np.concatenate(emitted_chunks) if emitted_chunks else np.empty(0, dtype="<i8")
    )
    emitted_ids.sort()
    if len(emitted_ids) > 1 and np.any(emitted_ids[1:] == emitted_ids[:-1]):
        raise PredictionArtifactError("Reloaded Parquet contains duplicate sample_id values")

    if len(emitted_ids) != len(input_sorted_ids) or not np.array_equal(emitted_ids, input_sorted_ids):
        raise PredictionArtifactError(
            "Bidirectional sample_id coverage check failed between input stream and reloaded Parquet"
        )

    digest = sha256_file(parquet_path)
    return digest, total_rows


def _measure_single_request_latency(
    predictor: DelayPredictor,
    sample_record: dict[str, Any],
    *,
    warmup_calls: int = DEFAULT_LATENCY_WARMUP,
    measured_calls: int = DEFAULT_LATENCY_SAMPLES,
) -> dict[str, Any]:
    """Measure warm single-request latency in milliseconds using perf_counter."""
    if measured_calls < 1:
        raise ValueError("measured_calls must be >= 1")
    for _ in range(max(0, warmup_calls)):
        predictor.predict_one(sample_record)

    timings_ms = np.empty(measured_calls, dtype=np.float64)
    for idx in range(measured_calls):
        t0 = time.perf_counter()
        predictor.predict_one(sample_record)
        timings_ms[idx] = (time.perf_counter() - t0) * 1000.0

    return {
        "warmup_calls": int(warmup_calls),
        "sample_size": int(measured_calls),
        "p50_ms": float(np.percentile(timings_ms, 50)),
        "p95_ms": float(np.percentile(timings_ms, 95)),
        "mean_ms": float(np.mean(timings_ms)),
        "min_ms": float(np.min(timings_ms)),
        "max_ms": float(np.max(timings_ms)),
    }


def _render_inference_report(
    *,
    predictor: DelayPredictor,
    manifest: dict[str, Any],
    metrics: dict[str, Any],
    cpu_settings: dict[str, Any],
) -> str:
    latency = metrics["single_request_latency"]
    peak_mb = (
        f"{metrics['peak_memory_bytes'] / (1024 * 1024):.2f} MiB"
        if metrics["peak_memory_bytes"] is not None
        else "unavailable (psutil not installed)"
    )
    rss_mb = (
        f"{metrics['end_rss_bytes'] / (1024 * 1024):.2f} MiB"
        if metrics["end_rss_bytes"] is not None
        else "unavailable"
    )
    lines = [
        f"# Stage 3C Validation Inference Report — {predictor.run_id}",
        "",
        "## Artifact Metadata",
        f"- **Contract version:** `{manifest['contract_version']}`",
        f"- **Status:** `{manifest['status']}`",
        f"- **Release:** `{manifest['release']}`",
        f"- **Experiment:** `{manifest['experiment']}` (target_mode=`{predictor.target_mode}`, loss=`{predictor.loss_function}`, weight_mode=`{predictor.weight_mode}`)",
        f"- **Run ID:** `{manifest['run_id']}`",
        f"- **Split:** `{manifest['split']}`",
        f"- **Rows scored:** `{manifest['rows']:,}`",
        f"- **Data ID:** `{manifest['data_id']}`",
        f"- **Model SHA-256:** `{manifest['model_sha256']}`",
        f"- **Predictions SHA-256:** `{manifest['prediction_sha256']}`",
        f"- **Generated UTC:** `{metrics['generated_utc']}`",
        "",
        "## Runtime & Throughput Measurements",
        f"- **Model load & verify time:** `{metrics['load_time_sec']:.4f} s`",
        f"- **End-to-end validation scoring & write time:** `{metrics['scoring_time_sec']:.4f} s`",
        f"- **Throughput:** `{metrics['throughput_rows_per_sec']:,.1f} rows/s`",
        f"- **Measured peak memory:** `{peak_mb}` (end RSS: `{rss_mb}`)",
        f"- **Batch size:** `{metrics['batch_size']:,}` across `{metrics['batches_processed']}` batches",
        "",
        "## Representative Single-Request Latency (Warm)",
        f"- **Warm-up calls:** `{latency['warmup_calls']}`",
        f"- **Measured sample size:** `{latency['sample_size']}`",
        f"- **p50 latency:** `{latency['p50_ms']:.3f} ms`",
        f"- **p95 latency:** `{latency['p95_ms']:.3f} ms`",
        f"- **Mean / Min / Max:** `{latency['mean_ms']:.3f} / {latency['min_ms']:.3f} / {latency['max_ms']:.3f} ms`",
        "",
        "## CPU & Environment Settings",
        f"- **Logical CPUs:** `{cpu_settings['cpu_count_logical']}`",
        f"- **Model task_type:** `{cpu_settings['model_task_type']}`",
        f"- **Model thread_count:** `{cpu_settings['model_thread_count']}`",
        f"- **OMP_NUM_THREADS:** `{cpu_settings['omp_num_threads']}`",
        f"- **Python:** `{cpu_settings['python_version']}`",
        f"- **Platform:** `{cpu_settings['platform']}`",
        "",
        "> Note: Measurements reflect this run only. Never extrapolate fixture timings to production.",
        "",
    ]
    return "\n".join(lines)


def _write_json_strict(path: Path, payload: dict[str, Any]) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8")


def run_validation_inference(
    run_id: str,
    *,
    gradient_boosting_root: str | Path | None = None,
    training_dir: str | Path | None = None,
    inference_dir: str | Path | None = None,
    audit_path: str | Path | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    expected_rows: int = EXPECTED_VALIDATION_ROWS,
    verify_audit: bool = True,
    latency_warmup: int = DEFAULT_LATENCY_WARMUP,
    latency_samples: int = DEFAULT_LATENCY_SAMPLES,
    iter_batches_fn: Callable[..., Iterator[dict[str, Any]]] | None = None,
    prepare_features_fn: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
    model_loader: Callable[[Path], Any] | None = None,
) -> Path:
    """Run label-free validation inference for one frozen run_id and publish atomically.

    Refuses conflicting overwrites if target_dir already exists.
    Writes predictions.parquet, inference_report.md, and manifest.json (published last).
    """
    validate_run_id(run_id)
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
    if not isinstance(expected_rows, int) or isinstance(expected_rows, bool) or expected_rows < 1:
        raise ValueError(f"expected_rows must be a positive integer, got {expected_rows!r}")

    gb_root = (
        _default_gradient_boosting_root()
        if gradient_boosting_root is None
        else Path(gradient_boosting_root)
    )
    resolved_training_dir = (
        gb_root / "local" / "training" if training_dir is None else Path(training_dir)
    )
    resolved_inference_dir = (
        gb_root / "local" / "inference" if inference_dir is None else Path(inference_dir)
    )
    resolved_audit_path = (
        gb_root / "local" / "inputs" / "audit.json" if audit_path is None else Path(audit_path)
    )

    model_dir = resolved_training_dir / run_id
    output_dir = resolved_inference_dir / run_id
    if output_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing inference output directory: {output_dir}"
        )

    resolved_inference_dir.mkdir(parents=True, exist_ok=True)
    iter_fn = _resolve_iter_batches(iter_batches_fn)

    # 1. Load and verify model once (timed separately)
    t_load_start = time.perf_counter()
    predictor = DelayPredictor(
        model_dir,
        prepare_features_fn=prepare_features_fn,
        model_loader=model_loader,
    )
    load_time_sec = time.perf_counter() - t_load_start

    if predictor.run_id != run_id:
        raise PredictionArtifactError(
            f"Model manifest run_id {predictor.run_id!r} does not match requested --run-id {run_id!r}"
        )

    if verify_audit:
        _verify_active_audit(
            resolved_audit_path,
            expected_data_id=predictor.data_id,
            expected_rows=expected_rows,
        )

    # 2. Stream validation batches into a sibling temp directory (no target reading)
    staging_dir = Path(
        tempfile.mkdtemp(prefix=f".staging_{run_id}_", dir=str(resolved_inference_dir))
    )
    ledger: _StreamIdLedger | None = None
    writer: pq.ParquetWriter | None = None
    published = False
    try:
        ledger = _StreamIdLedger(staging_dir)
        parquet_path = staging_dir / "predictions.parquet"
        writer = pq.ParquetWriter(
            parquet_path,
            schema=_PRED_ARROW_SCHEMA,
            compression="zstd",
            use_dictionary=False,
        )

        sample_record: dict[str, Any] | None = None
        batches_processed = 0
        peak_rss_observed: int | None = None

        t_score_start = time.perf_counter()
        for batch in iter_fn("validation", include_targets=False, batch_size=batch_size):
            if not isinstance(batch, Mapping):
                raise PredictionInputError(
                    f"iter_batches yielded {type(batch).__name__}, expected dict"
                )
            if batch.get("y") is not None:
                raise PredictionInputError(
                    "Validation inference received non-None targets 'y'; target access is forbidden"
                )
            X = batch.get("X")
            ids = batch.get("ids")
            if X is None or ids is None:
                raise PredictionInputError("Batch missing required 'X' or 'ids' frame")

            pred = predictor.predict_batch(X, ids)

            # Verify exact same order and IDs between input batch and predictions
            in_ids = ids["sample_id"].to_numpy(dtype=np.int64, copy=False)
            out_ids = pred["sample_id"].to_numpy(dtype=np.int64, copy=False)
            if len(in_ids) != len(out_ids) or not np.array_equal(in_ids, out_ids):
                raise PredictionArtifactError(
                    "Predicted sample_id ordering does not match input batch IDs"
                )

            if len(pred) > 0:
                if sample_record is None:
                    first_row = X.iloc[0]
                    sample_record = {
                        col: (
                            str(first_row[col])
                            if col in CAT_FEATURES
                            else float(first_row[col])
                        )
                        for col in FEATURES
                    }

                ledger.append(in_ids)
                table = pa.Table.from_arrays(
                    [
                        pa.array(out_ids, type=pa.int64()),
                        pa.array(
                            pred["predicted_change_min"].to_numpy(dtype=np.float64, copy=False),
                            type=pa.float64(),
                        ),
                        pa.array(
                            pred["predicted_delay_min"].to_numpy(dtype=np.float64, copy=False),
                            type=pa.float64(),
                        ),
                    ],
                    schema=_PRED_ARROW_SCHEMA,
                )
                writer.write_table(table)

            batches_processed += 1
            rss, peak = _get_process_memory_bytes()
            candidate_peak = peak if peak is not None else rss
            if candidate_peak is not None:
                peak_rss_observed = (
                    candidate_peak
                    if peak_rss_observed is None
                    else max(peak_rss_observed, candidate_peak)
                )

        writer.close()
        writer = None
        scoring_time_sec = time.perf_counter() - t_score_start

        if ledger.count == 0:
            raise PredictionInputError(
                "Validation input stream yielded 0 rows; empty production input is a hard failure"
            )
        if ledger.count != expected_rows:
            raise PredictionArtifactError(
                f"Validation row count mismatch: expected {expected_rows}, received {ledger.count}"
            )

        # 3. Reload Parquet, verify bidirectional ID coverage, row count, and SHA-256
        input_sorted_ids = ledger.finalize_and_load_sorted()
        prediction_sha256, reloaded_rows = _verify_reloaded_parquet(
            parquet_path,
            expected_rows=expected_rows,
            input_sorted_ids=input_sorted_ids,
            expected_order_sha256=ledger.order_sha256,
        )
        ledger.close()
        ledger = None

        # 4. Measure representative warm single-request latency
        assert sample_record is not None
        latency_stats = _measure_single_request_latency(
            predictor,
            sample_record,
            warmup_calls=latency_warmup,
            measured_calls=latency_samples,
        )

        end_rss, end_peak = _get_process_memory_bytes()
        for val in (end_rss, end_peak):
            if val is not None:
                peak_rss_observed = (
                    val if peak_rss_observed is None else max(peak_rss_observed, val)
                )

        manifest = {
            "contract_version": CONTRACT_VERSION,
            "status": "complete",
            "release": RELEASE_NAME,
            "run_id": predictor.run_id,
            "experiment": predictor.experiment,
            "data_id": predictor.data_id,
            "model_sha256": predictor.model_sha256,
            "prediction_sha256": prediction_sha256,
            "rows": int(reloaded_rows),
            "split": "validation",
        }

        throughput = float(reloaded_rows / scoring_time_sec) if scoring_time_sec > 0 else 0.0
        metrics = {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "load_time_sec": float(load_time_sec),
            "scoring_time_sec": float(scoring_time_sec),
            "throughput_rows_per_sec": throughput,
            "peak_memory_bytes": peak_rss_observed,
            "end_rss_bytes": end_rss,
            "batch_size": int(batch_size),
            "batches_processed": int(batches_processed),
            "single_request_latency": latency_stats,
        }
        cpu_settings = _read_cpu_settings(predictor)
        report_text = _render_inference_report(
            predictor=predictor,
            manifest=manifest,
            metrics=metrics,
            cpu_settings=cpu_settings,
        )
        (staging_dir / "inference_report.md").write_text(report_text, encoding="utf-8")

        # 5. Publish directory cleanly, then write completion manifest.json last
        if output_dir.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing inference output directory: {output_dir}"
            )

        staging_dir.rename(output_dir)
        published = True

        # Write manifest.json last via temp file + atomic replace inside output_dir
        manifest_tmp = output_dir / ".manifest.json.tmp"
        _write_json_strict(manifest_tmp, manifest)
        manifest_tmp.replace(output_dir / "manifest.json")

        # Final post-publish sanity check: only the three contracted files exist
        actual_files = sorted(p.name for p in output_dir.iterdir())
        expected_files = ["inference_report.md", "manifest.json", "predictions.parquet"]
        if actual_files != expected_files:
            raise PredictionArtifactError(
                f"Published inference directory contains unexpected files: {actual_files}"
            )

        return output_dir
    finally:
        if writer is not None:
            try:
                writer.close()
            except Exception:
                pass
        if ledger is not None:
            try:
                ledger.close()
            except Exception:
                pass
        if not published and staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Fog Mode Stage 3C label-free validation inference for one frozen model run."
    )
    parser.add_argument(
        "--run-id",
        required=True,
        help="Single safe run directory name under local/training/<run_id> (e.g. g1_v1).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Validation streaming batch size (default: {DEFAULT_BATCH_SIZE}).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    output_dir = run_validation_inference(
        args.run_id,
        batch_size=args.batch_size,
    )
    print(f"Published validation predictions to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
