"""CatBoost training, validation, and atomic publication for Fog Mode Stage 3C."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np

from models.gradient_boosting.training.experiments import (
    CAT_FEATURES,
    CAT_FEATURE_INDICES,
    CONTRACT_VERSION,
    DEFAULT_CPU_THREADS,
    DEFAULT_EARLY_STOPPING_ROUNDS,
    DEFAULT_VERBOSE,
    EXPERIMENT_ORDER,
    FEATURES,
    RELEASE_NAME,
    ExperimentSpec,
    get_experiment,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
G_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AUDIT_PATH = G_ROOT / "local" / "inputs" / "audit.json"
DEFAULT_OUTPUT_ROOT = G_ROOT / "local" / "training"

EXPECTED_PRODUCTION_COUNTS: Mapping[str, Mapping[str, int]] = {
    "train": {"rows": 3_108_366, "journeys": 32_033, "partitions": 40},
    "validation": {"rows": 1_518_787, "journeys": 15_702, "partitions": 39},
}

RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
RELOAD_PARITY_ATOL = 1e-8
RELOAD_BATCH_LIMIT = 2048
VALIDATION_MAE_RECOMPUTE_ATOL = 1e-5
VALIDATION_MAE_RECOMPUTE_RTOL = 1e-5
WEIGHT_MEAN_ATOL = 1e-6
UNIT_WEIGHT_ATOL = 1e-9
MEMORY_SAMPLE_INTERVAL_SEC = 0.05


class TrainingValidationError(ValueError):
    """Raised when inputs, audit records, weights, pools, or outputs fail contract checks."""


class TrainingResourceError(RuntimeError):
    """Raised when training fails due to memory or resource constraints."""


def validate_run_id(run_id: str) -> str:
    """Validate that run_id is a safe single directory name."""
    if not isinstance(run_id, str) or not run_id:
        raise TrainingValidationError(f"run_id must be a non-empty string, got {run_id!r}")
    if "/" in run_id or "\\" in run_id or ".." in run_id or run_id in {".", ".."}:
        raise TrainingValidationError(
            f"run_id must be a single safe directory name without path separators: {run_id!r}"
        )
    if not RUN_ID_PATTERN.match(run_id):
        raise TrainingValidationError(
            f"run_id {run_id!r} does not match allowed pattern {RUN_ID_PATTERN.pattern}"
        )
    return run_id


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_canonical_json(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _ensure_json_finite(value: Any, path: str = "root") -> Any:
    """Validate recursively that JSON-bound structures contain only finite numbers."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if not math.isfinite(fval):
            raise TrainingValidationError(f"Non-finite floating value at {path}: {value!r}")
        return fval
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise TrainingValidationError(f"Non-string JSON key at {path}: {k!r}")
            result[k] = _ensure_json_finite(v, f"{path}.{k}")
        return result
    if isinstance(value, (list, tuple)):
        return [_ensure_json_finite(item, f"{path}[{idx}]") for idx, item in enumerate(value)]
    if isinstance(value, np.ndarray):
        return _ensure_json_finite(value.tolist(), path)
    raise TrainingValidationError(
        f"Unsupported non-JSON-serializable type {type(value).__name__} at {path}"
    )


def _dump_json_strict(path: Path, payload: Mapping[str, Any]) -> None:
    clean = _ensure_json_finite(payload)
    text = json.dumps(clean, indent=2, sort_keys=False, ensure_ascii=False, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8")


def _extract_split_count(split_info: Any, split_name: str) -> int:
    if not isinstance(split_info, Mapping):
        raise TrainingValidationError(
            f"Audit splits.{split_name} must be a mapping, got {type(split_info).__name__}"
        )
    for key in ("rows", "row_count", "pairs", "pair_count", "n_rows"):
        if key in split_info:
            raw = split_info[key]
            if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
                raise TrainingValidationError(
                    f"Audit splits.{split_name}.{key} must be a positive int, got {raw!r}"
                )
            return raw
    raise TrainingValidationError(
        f"Audit splits.{split_name} missing row count field (expected one of rows/row_count/pairs)"
    )


def _extract_optional_split_int(split_info: Mapping[str, Any], keys: tuple[str, ...]) -> int | None:
    for key in keys:
        if key in split_info and split_info[key] is not None:
            raw = split_info[key]
            if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
                raise TrainingValidationError(f"Audit field {key} must be a positive int, got {raw!r}")
            return raw
    return None


def _compute_data_id_from_inventory(inventory: Any) -> str:
    return _sha256_canonical_json(inventory)


def verify_input_audit(
    audit_path: Path,
    *,
    expected_counts: Mapping[str, Mapping[str, int]] | None = EXPECTED_PRODUCTION_COUNTS,
    require_production_path: bool = True,
    verify_data_fn: Callable[[], Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Load and strictly validate input preparation's local/inputs/audit.json and active inventory."""
    audit_path = Path(audit_path)
    if not audit_path.is_file():
        raise TrainingValidationError(
            f"Missing required input audit file at {audit_path}. "
            "Run Agent 1 verification before training."
        )

    audit_sha256 = _sha256_file(audit_path)
    try:
        raw_text = audit_path.read_text(encoding="utf-8")
        audit = json.loads(raw_text)
    except Exception as exc:
        raise TrainingValidationError(f"Corrupt JSON in input audit {audit_path}: {exc}") from exc

    if not isinstance(audit, Mapping):
        raise TrainingValidationError("Input audit JSON must be an object.")

    _ensure_json_finite(audit, "audit")

    if audit.get("contract_version") != CONTRACT_VERSION:
        raise TrainingValidationError(
            f"Audit contract_version mismatch: got {audit.get('contract_version')!r}, "
            f"expected {CONTRACT_VERSION!r}"
        )
    if audit.get("status") != "complete":
        raise TrainingValidationError(
            f"Input audit is not complete (status={audit.get('status')!r}); refusing to train."
        )
    if audit.get("release") != RELEASE_NAME:
        raise TrainingValidationError(
            f"Audit release mismatch: got {audit.get('release')!r}, expected {RELEASE_NAME!r}"
        )

    if audit.get("is_fixture") is True or str(audit.get("source_kind", "")).lower() == "fixture":
        if require_production_path:
            raise TrainingValidationError("Refusing to run production training on fixture audit data.")

    features = audit.get("features")
    if list(features or []) != list(FEATURES):
        raise TrainingValidationError(
            f"Audit features mismatch: got {features!r}, expected {list(FEATURES)!r}"
        )
    cat_features = audit.get("cat_features")
    if list(cat_features or []) != list(CAT_FEATURES):
        raise TrainingValidationError(
            f"Audit cat_features mismatch: got {cat_features!r}, expected {list(CAT_FEATURES)!r}"
        )
    if "cat_feature_indices" in audit and list(audit["cat_feature_indices"]) != list(CAT_FEATURE_INDICES):
        raise TrainingValidationError(
            f"Audit cat_feature_indices mismatch: got {audit['cat_feature_indices']!r}, "
            f"expected {list(CAT_FEATURE_INDICES)!r}"
        )

    data_id = audit.get("data_id")
    if not isinstance(data_id, str) or not re.fullmatch(r"[0-9a-f]{64}", data_id):
        raise TrainingValidationError(
            f"Audit data_id must be a 64-char lowercase SHA-256 hex string, got {data_id!r}"
        )

    if "inventory" not in audit or audit["inventory"] is None:
        raise TrainingValidationError("Audit is missing required 'inventory' field.")
    recomputed_data_id = _compute_data_id_from_inventory(audit["inventory"])
    if recomputed_data_id != data_id:
        raise TrainingValidationError(
            "Audit data_id does not match canonical SHA-256 of audit.inventory "
            f"({recomputed_data_id} != {data_id}); audit is stale or corrupt."
        )

    splits = audit.get("splits")
    if not isinstance(splits, Mapping) or "train" not in splits or "validation" not in splits:
        raise TrainingValidationError("Audit splits must contain both 'train' and 'validation'.")

    train_rows = _extract_split_count(splits["train"], "train")
    val_rows = _extract_split_count(splits["validation"], "validation")

    if expected_counts is not None:
        exp_train = expected_counts.get("train", {})
        exp_val = expected_counts.get("validation", {})
        if "rows" in exp_train and train_rows != exp_train["rows"]:
            raise TrainingValidationError(
                f"Audit train row count mismatch: got {train_rows}, expected {exp_train['rows']}"
            )
        if "rows" in exp_val and val_rows != exp_val["rows"]:
            raise TrainingValidationError(
                f"Audit validation row count mismatch: got {val_rows}, expected {exp_val['rows']}"
            )
        train_journeys = _extract_optional_split_int(
            splits["train"], ("journeys", "journey_count", "n_journeys")
        )
        if "journeys" in exp_train and train_journeys is not None and train_journeys != exp_train["journeys"]:
            raise TrainingValidationError(
                f"Audit train journey count mismatch: got {train_journeys}, expected {exp_train['journeys']}"
            )
        val_journeys = _extract_optional_split_int(
            splits["validation"], ("journeys", "journey_count", "n_journeys")
        )
        if "journeys" in exp_val and val_journeys is not None and val_journeys != exp_val["journeys"]:
            raise TrainingValidationError(
                f"Audit validation journey count mismatch: got {val_journeys}, expected {exp_val['journeys']}"
            )
        train_parts = _extract_optional_split_int(
            splits["train"], ("partitions", "partition_count", "n_partitions")
        )
        if "partitions" in exp_train and train_parts is not None and train_parts != exp_train["partitions"]:
            raise TrainingValidationError(
                f"Audit train partition count mismatch: got {train_parts}, expected {exp_train['partitions']}"
            )
        val_parts = _extract_optional_split_int(
            splits["validation"], ("partitions", "partition_count", "n_partitions")
        )
        if "partitions" in exp_val and val_parts is not None and val_parts != exp_val["partitions"]:
            raise TrainingValidationError(
                f"Audit validation partition count mismatch: got {val_parts}, expected {exp_val['partitions']}"
            )

    if verify_data_fn is not None:
        live_audit = verify_data_fn()
        if not isinstance(live_audit, Mapping):
            raise TrainingValidationError("verify_data() must return a mapping.")
        if live_audit.get("status") != "complete":
            raise TrainingValidationError(
                f"Live verify_data() status is not complete: {live_audit.get('status')!r}"
            )
        live_data_id = live_audit.get("data_id")
        if live_data_id != data_id:
            raise TrainingValidationError(
                f"Active inputs changed since audit.json was published: live data_id={live_data_id!r} "
                f"!= audit data_id={data_id!r}"
            )
        if "inventory" in live_audit and _compute_data_id_from_inventory(live_audit["inventory"]) != data_id:
            raise TrainingValidationError(
                "Live verify_data() inventory digest conflicts with audit.json data_id."
            )

    return {
        "audit": dict(audit),
        "audit_path": str(audit_path),
        "audit_sha256": audit_sha256,
        "data_id": data_id,
        "train_rows": train_rows,
        "validation_rows": val_rows,
    }


def _pool_num_rows(pool: Any) -> int:
    if hasattr(pool, "num_row"):
        return int(pool.num_row())
    if hasattr(pool, "shape"):
        return int(pool.shape[0])
    raise TrainingValidationError(f"Pool object {type(pool).__name__} does not expose num_row()")


def _pool_num_cols(pool: Any) -> int:
    if hasattr(pool, "num_col"):
        return int(pool.num_col())
    if hasattr(pool, "shape"):
        return int(pool.shape[1])
    raise TrainingValidationError(f"Pool object {type(pool).__name__} does not expose num_col()")


def _pool_feature_names(pool: Any) -> list[str]:
    if hasattr(pool, "get_feature_names"):
        names = pool.get_feature_names()
        return [str(n) for n in names]
    raise TrainingValidationError(f"Pool object {type(pool).__name__} does not expose get_feature_names()")


def _pool_cat_feature_indices(pool: Any) -> list[int]:
    if hasattr(pool, "get_cat_feature_indices"):
        return [int(i) for i in pool.get_cat_feature_indices()]
    raise TrainingValidationError(
        f"Pool object {type(pool).__name__} does not expose get_cat_feature_indices()"
    )


def _pool_labels(pool: Any) -> np.ndarray:
    if not hasattr(pool, "get_label"):
        raise TrainingValidationError(f"Pool object {type(pool).__name__} does not expose get_label()")
    raw = pool.get_label()
    if raw is None:
        raise TrainingValidationError("Pool labels are None; supervised labels are required.")
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim != 1:
        raise TrainingValidationError(f"Pool labels must be 1D, got shape {arr.shape}")
    return arr


def _pool_weights(pool: Any) -> np.ndarray:
    if not hasattr(pool, "get_weight"):
        raise TrainingValidationError(f"Pool object {type(pool).__name__} does not expose get_weight()")
    raw = pool.get_weight()
    if raw is None:
        return np.array([], dtype=np.float64)
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim > 1:
        raise TrainingValidationError(f"Pool weights must be 1D, got shape {arr.shape}")
    return arr


def _summarize_weights(weights: np.ndarray, n_rows: int) -> dict[str, Any]:
    if weights.size == 0:
        return {
            "explicit_weights": False,
            "count": n_rows,
            "mean": 1.0,
            "min": 1.0,
            "max": 1.0,
            "std": 0.0,
            "sum": float(n_rows),
            "effective_sample_size": float(n_rows),
        }
    total = float(np.sum(weights))
    sq_total = float(np.sum(np.square(weights)))
    ess = (total * total) / sq_total if sq_total > 0.0 else 0.0
    return {
        "explicit_weights": True,
        "count": int(weights.size),
        "mean": float(np.mean(weights)),
        "min": float(np.min(weights)),
        "max": float(np.max(weights)),
        "std": float(np.std(weights)),
        "sum": total,
        "effective_sample_size": float(ess),
    }


def _validate_single_pool(
    pool: Any,
    *,
    split_name: str,
    expected_rows: int,
    weight_mode: str,
) -> dict[str, Any]:
    n_rows = _pool_num_rows(pool)
    n_cols = _pool_num_cols(pool)
    if n_rows != expected_rows:
        raise TrainingValidationError(
            f"{split_name}_pool row count mismatch: got {n_rows}, expected {expected_rows}"
        )
    if n_cols != len(FEATURES):
        raise TrainingValidationError(
            f"{split_name}_pool column count mismatch: got {n_cols}, expected {len(FEATURES)}"
        )

    names = _pool_feature_names(pool)
    if names != list(FEATURES):
        raise TrainingValidationError(
            f"{split_name}_pool feature order mismatch: got {names!r}, expected {list(FEATURES)!r}"
        )

    cat_indices = _pool_cat_feature_indices(pool)
    if cat_indices != list(CAT_FEATURE_INDICES):
        raise TrainingValidationError(
            f"{split_name}_pool categorical feature indices mismatch: "
            f"got {cat_indices!r}, expected {list(CAT_FEATURE_INDICES)!r}"
        )

    labels = _pool_labels(pool)
    if labels.shape[0] != n_rows:
        raise TrainingValidationError(
            f"{split_name}_pool label count {labels.shape[0]} != row count {n_rows}"
        )
    if not np.all(np.isfinite(labels)):
        bad = int(np.sum(~np.isfinite(labels)))
        raise TrainingValidationError(
            f"{split_name}_pool contains {bad} non-finite label value(s)."
        )

    weights = _pool_weights(pool)
    if weights.size != 0:
        if weights.shape[0] != n_rows:
            raise TrainingValidationError(
                f"{split_name}_pool weight count {weights.shape[0]} != row count {n_rows}"
            )
        if not np.all(np.isfinite(weights)):
            bad = int(np.sum(~np.isfinite(weights)))
            raise TrainingValidationError(
                f"{split_name}_pool contains {bad} non-finite weight value(s)."
            )
        if np.any(weights <= 0.0):
            bad = int(np.sum(weights <= 0.0))
            raise TrainingValidationError(
                f"{split_name}_pool contains {bad} non-positive weight value(s)."
            )

    if split_name == "validation":
        if weights.size != 0 and not np.allclose(weights, 1.0, atol=UNIT_WEIGHT_ATOL, rtol=0.0):
            raise TrainingValidationError(
                "validation_pool must be unweighted (empty or all unit weights 1.0); "
                f"got min={float(np.min(weights))}, max={float(np.max(weights))}"
            )
    else:
        if weight_mode == "pair":
            if weights.size != 0 and not np.allclose(weights, 1.0, atol=WEIGHT_MEAN_ATOL, rtol=0.0):
                raise TrainingValidationError(
                    "train_pool with weight_mode='pair' must have uniform unit weights; "
                    f"got min={float(np.min(weights))}, max={float(np.max(weights))}"
                )
        else:
            if weights.size != n_rows:
                raise TrainingValidationError(
                    f"train_pool with weight_mode='{weight_mode}' must provide explicit weights "
                    f"for all {n_rows} rows."
                )
            mean_w = float(np.mean(weights))
            if not math.isclose(mean_w, 1.0, abs_tol=WEIGHT_MEAN_ATOL, rel_tol=0.0):
                raise TrainingValidationError(
                    f"train_pool weights for weight_mode='{weight_mode}' must be normalized to "
                    f"global mean 1.0; got mean={mean_w:.12f}"
                )

    return {
        "rows": n_rows,
        "cols": n_cols,
        "feature_names": names,
        "cat_feature_indices": cat_indices,
        "label_stats": {
            "mean": float(np.mean(labels)),
            "std": float(np.std(labels)),
            "min": float(np.min(labels)),
            "max": float(np.max(labels)),
        },
        "weight_stats": _summarize_weights(weights, n_rows),
    }


def validate_pools_bundle(
    pools: Mapping[str, Any],
    *,
    spec: ExperimentSpec,
    audit_info: Mapping[str, Any],
    require_production_path: bool = True,
) -> dict[str, Any]:
    """Validate build_pools() output against audit metadata and experiment contract."""
    if not isinstance(pools, Mapping):
        raise TrainingValidationError(f"build_pools() must return a mapping, got {type(pools).__name__}")
    required_keys = {"train_pool", "validation_pool", "data_id", "diagnostics"}
    missing = sorted(required_keys - set(pools.keys()))
    if missing:
        raise TrainingValidationError(f"build_pools() missing required keys: {missing}")

    if pools["data_id"] != audit_info["data_id"]:
        raise TrainingValidationError(
            f"Pool data_id mismatch with audit.json: pool={pools['data_id']!r}, "
            f"audit={audit_info['data_id']!r}"
        )

    diagnostics = pools["diagnostics"]
    if not isinstance(diagnostics, Mapping):
        raise TrainingValidationError("build_pools()['diagnostics'] must be a JSON-safe mapping.")
    clean_diag = _ensure_json_finite(diagnostics, "pools.diagnostics")

    if require_production_path and clean_diag.get("is_fixture") is True:
        raise TrainingValidationError("Refusing to run production training on fixture pools.")

    if "target_mode" in clean_diag and clean_diag["target_mode"] != spec.target_mode:
        raise TrainingValidationError(
            f"Pool diagnostics target_mode mismatch: got {clean_diag['target_mode']!r}, "
            f"expected {spec.target_mode!r}"
        )
    if "weight_mode" in clean_diag and clean_diag["weight_mode"] != spec.weight_mode:
        raise TrainingValidationError(
            f"Pool diagnostics weight_mode mismatch: got {clean_diag['weight_mode']!r}, "
            f"expected {spec.weight_mode!r}"
        )
    if "features" in clean_diag and list(clean_diag["features"]) != list(FEATURES):
        raise TrainingValidationError(
            f"Pool diagnostics features mismatch: got {clean_diag['features']!r}, expected {list(FEATURES)!r}"
        )
    if "cat_features" in clean_diag and list(clean_diag["cat_features"]) != list(CAT_FEATURES):
        raise TrainingValidationError(
            f"Pool diagnostics cat_features mismatch: got {clean_diag['cat_features']!r}, "
            f"expected {list(CAT_FEATURES)!r}"
        )

    train_summary = _validate_single_pool(
        pools["train_pool"],
        split_name="train",
        expected_rows=int(audit_info["train_rows"]),
        weight_mode=spec.weight_mode,
    )
    val_summary = _validate_single_pool(
        pools["validation_pool"],
        split_name="validation",
        expected_rows=int(audit_info["validation_rows"]),
        weight_mode="pair",
    )

    return {
        "train": train_summary,
        "validation": val_summary,
        "pool_diagnostics": clean_diag,
    }


class _MemoryMonitor:
    """Measure process peak memory using OS high-water mark when available, plus sampled RSS."""

    def __init__(self, sample_interval_sec: float = MEMORY_SAMPLE_INTERVAL_SEC) -> None:
        self._sample_interval_sec = sample_interval_sec
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._sampled_peak_bytes: int = 0
        self._start_rss_bytes: int | None = None
        self._end_rss_bytes: int | None = None
        self._os_peak_bytes: int | None = None
        self._method: str = "unavailable"
        self._psutil_proc: Any = None
        try:
            import psutil

            self._psutil_proc = psutil.Process(os.getpid())
        except Exception:
            self._psutil_proc = None

    def _read_rss_and_peak(self) -> tuple[int | None, int | None, str]:
        if self._psutil_proc is not None:
            info = self._psutil_proc.memory_info()
            rss = int(info.rss)
            peak_wset = getattr(info, "peak_wset", None)
            if peak_wset is not None:
                return rss, int(peak_wset), "os_high_water_mark_win32_peak_wset"
            return rss, None, "sampled_rss_psutil"
        try:
            import resource

            usage = resource.getrusage(resource.RUSAGE_SELF)
            peak = int(usage.ru_maxrss)
            if sys.platform != "darwin":
                peak *= 1024
            return None, peak, "os_high_water_mark_ru_maxrss"
        except Exception:
            return None, None, "unavailable"

    def _sampler_loop(self) -> None:
        while not self._stop_event.wait(self._sample_interval_sec):
            rss, peak, _ = self._read_rss_and_peak()
            if rss is not None and rss > self._sampled_peak_bytes:
                self._sampled_peak_bytes = rss
            if peak is not None and (self._os_peak_bytes is None or peak > self._os_peak_bytes):
                self._os_peak_bytes = peak

    def start(self) -> None:
        rss, peak, method = self._read_rss_and_peak()
        self._method = method
        self._start_rss_bytes = rss
        if rss is not None:
            self._sampled_peak_bytes = rss
        if peak is not None:
            self._os_peak_bytes = peak
        if self._psutil_proc is not None:
            self._thread = threading.Thread(target=self._sampler_loop, daemon=True)
            self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        rss, peak, method = self._read_rss_and_peak()
        self._end_rss_bytes = rss
        if rss is not None and rss > self._sampled_peak_bytes:
            self._sampled_peak_bytes = rss
        if peak is not None and (self._os_peak_bytes is None or peak > self._os_peak_bytes):
            self._os_peak_bytes = peak
        if method != "unavailable":
            self._method = method

        effective_peak = (
            self._os_peak_bytes
            if self._os_peak_bytes is not None
            else (self._sampled_peak_bytes if self._sampled_peak_bytes > 0 else None)
        )
        return {
            "measurement_method": self._method,
            "is_os_high_water_mark": self._os_peak_bytes is not None,
            "peak_memory_bytes": effective_peak,
            "peak_memory_mb": round(effective_peak / (1024 * 1024), 3) if effective_peak is not None else None,
            "sampled_peak_rss_bytes": self._sampled_peak_bytes if self._sampled_peak_bytes > 0 else None,
            "sampled_peak_rss_mb": (
                round(self._sampled_peak_bytes / (1024 * 1024), 3)
                if self._sampled_peak_bytes > 0
                else None
            ),
            "start_rss_mb": (
                round(self._start_rss_bytes / (1024 * 1024), 3)
                if self._start_rss_bytes is not None
                else None
            ),
            "end_rss_mb": (
                round(self._end_rss_bytes / (1024 * 1024), 3)
                if self._end_rss_bytes is not None
                else None
            ),
        }


def _git_head() -> str | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        return proc.stdout.strip() or None
    except Exception:
        return None


def _collect_versions() -> dict[str, Any]:
    packages = ("catboost", "pandas", "numpy", "pyarrow", "duckdb", "psutil")
    versions: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    return versions


def _resolve_catboost_regressor_cls(regressor_cls: Any | None) -> Any:
    if regressor_cls is not None:
        return regressor_cls
    try:
        from catboost import CatBoostRegressor
    except ImportError as exc:
        raise RuntimeError(
            "catboost is not installed in the active Python environment "
            f"({sys.executable}, Python {platform.python_version()}). "
            "Install dependencies from models/gradient_boosting/requirements.txt in a compatible environment."
        ) from exc
    return CatBoostRegressor


def _resolve_default_build_pools() -> Callable[..., Mapping[str, Any]]:
    try:
        from models.gradient_boosting.inputs.pipeline import build_pools
    except ImportError as exc:
        raise RuntimeError(
            "Agent 1's models.gradient_boosting.inputs.pipeline.build_pools is not available yet."
        ) from exc
    return build_pools


def _resolve_default_verify_data() -> Callable[[], Mapping[str, Any]] | None:
    try:
        from models.gradient_boosting.inputs.pipeline import verify_data
    except ImportError:
        return None
    return verify_data


def _extract_learning_curve(
    evals_result: Mapping[str, Mapping[str, list[float]]],
    *,
    spec: ExperimentSpec,
    best_iteration: int,
) -> list[dict[str, Any]]:
    if not isinstance(evals_result, Mapping):
        raise TrainingValidationError("model.get_evals_result() must return a mapping.")
    learn_metrics = evals_result.get("learn")
    val_metrics = evals_result.get("validation")
    if val_metrics is None:
        val_metrics = evals_result.get("validation_0")
    if not isinstance(learn_metrics, Mapping) or not isinstance(val_metrics, Mapping):
        raise TrainingValidationError(
            f"get_evals_result() missing 'learn' or 'validation' keys: {list(evals_result.keys())}"
        )

    train_series = learn_metrics.get(spec.loss_function)
    if train_series is None:
        raise TrainingValidationError(
            f"Training objective '{spec.loss_function}' missing from learn evals_result keys "
            f"{list(learn_metrics.keys())}. Ensure G3 trains with RMSE and MAE is eval_metric."
        )
    val_series = val_metrics.get("MAE")
    if val_series is None:
        raise TrainingValidationError(
            f"Validation metric 'MAE' missing from validation evals_result keys {list(val_metrics.keys())}."
        )
    if len(train_series) != len(val_series) or len(train_series) == 0:
        raise TrainingValidationError(
            f"Inconsistent learning curve lengths: learn={len(train_series)}, validation={len(val_series)}"
        )
    if best_iteration < 0 or best_iteration >= len(val_series):
        raise TrainingValidationError(
            f"best_iteration={best_iteration} out of bounds for {len(val_series)} executed iterations."
        )

    rows: list[dict[str, Any]] = []
    for idx, (tr_val, va_val) in enumerate(zip(train_series, val_series)):
        tr_f = float(tr_val)
        va_f = float(va_val)
        if not (math.isfinite(tr_f) and math.isfinite(va_f)):
            raise TrainingValidationError(
                f"Non-finite learning curve metric at iteration {idx}: train={tr_val!r}, val={va_val!r}"
            )
        rows.append(
            {
                "iteration_zero_based": idx,
                "train_objective": tr_f,
                "validation_mae": va_f,
                "is_best": idx == best_iteration,
            }
        )
    return rows


def _extract_feature_importance(model: Any, train_pool: Any) -> list[dict[str, Any]]:
    raw = model.get_feature_importance(data=train_pool, type="PredictionValuesChange")
    values = np.asarray(raw, dtype=np.float64)
    if values.ndim != 1 or values.shape[0] != len(FEATURES):
        raise TrainingValidationError(
            f"Feature importance must return {len(FEATURES)} values, got shape {values.shape}"
        )
    if not np.all(np.isfinite(values)):
        raise TrainingValidationError("Feature importance contains non-finite values.")

    order = sorted(range(len(FEATURES)), key=lambda i: (-float(values[i]), i))
    ranks = {idx: rank for rank, idx in enumerate(order, start=1)}
    rows = [
        {
            "feature": FEATURES[idx],
            "importance": float(values[idx]),
            "rank": ranks[idx],
            "method": "PredictionValuesChange",
        }
        for idx in order
    ]
    return rows


def _extract_resolved_params(model: Any, requested_params: Mapping[str, Any]) -> dict[str, Any]:
    resolved: dict[str, Any] = {}
    if hasattr(model, "get_all_params"):
        try:
            all_params = model.get_all_params()
            if isinstance(all_params, Mapping):
                resolved = dict(all_params)
        except Exception:
            resolved = {}
    if not resolved and hasattr(model, "get_params"):
        params = model.get_params()
        if isinstance(params, Mapping):
            resolved = dict(params)

    # Record requested parameters alongside resolved ones so categorical/bootstrap defaults are captured.
    merged = dict(requested_params)
    merged.update(resolved)
    return _ensure_json_finite(merged, "params")


def _slice_pool_for_reload_check(pool: Any, max_rows: int = RELOAD_BATCH_LIMIT) -> Any:
    n_rows = _pool_num_rows(pool)
    count = min(n_rows, max_rows)
    if count < n_rows and hasattr(pool, "slice"):
        return pool.slice(list(range(count)))
    return pool


def _verify_reload_parity(
    *,
    model: Any,
    model_path: Path,
    validation_pool: Any,
    regressor_cls: Any,
    expected_tree_count: int,
) -> dict[str, Any]:
    check_pool = _slice_pool_for_reload_check(validation_pool)
    before_preds = np.asarray(model.predict(check_pool), dtype=np.float64)
    if not np.all(np.isfinite(before_preds)):
        raise TrainingValidationError("Pre-reload predictions on check batch contain non-finite values.")

    reloaded = regressor_cls()
    reloaded.load_model(str(model_path), format="cbm")

    reloaded_features = [str(f) for f in getattr(reloaded, "feature_names_", [])]
    if reloaded_features != list(FEATURES):
        raise TrainingValidationError(
            f"Reloaded model feature_names_ mismatch: got {reloaded_features!r}, expected {list(FEATURES)!r}"
        )

    reloaded_trees = int(reloaded.tree_count_)
    if reloaded_trees != expected_tree_count:
        raise TrainingValidationError(
            f"Reloaded model tree_count_ mismatch: got {reloaded_trees}, expected {expected_tree_count}"
        )

    after_preds = np.asarray(reloaded.predict(check_pool), dtype=np.float64)
    if after_preds.shape != before_preds.shape or not np.all(np.isfinite(after_preds)):
        raise TrainingValidationError("Reloaded model predictions shape/finiteness check failed.")

    max_abs_diff = float(np.max(np.abs(before_preds - after_preds))) if before_preds.size > 0 else 0.0
    if max_abs_diff > RELOAD_PARITY_ATOL:
        raise TrainingValidationError(
            f"Reloaded model prediction parity failed: max_abs_diff={max_abs_diff:.3e} > {RELOAD_PARITY_ATOL:.1e}"
        )

    return {
        "rows_checked": int(before_preds.shape[0]),
        "max_abs_diff": max_abs_diff,
        "tolerance": RELOAD_PARITY_ATOL,
        "reloaded_feature_names": reloaded_features,
        "reloaded_tree_count": reloaded_trees,
    }


def _write_learning_curve_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = ["iteration_zero_based", "train_objective", "validation_mae", "is_best"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_feature_importance_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = ["feature", "importance", "rank", "method"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _build_training_report(
    *,
    spec: ExperimentSpec,
    run_id: str,
    audit_info: Mapping[str, Any],
    pool_validation: Mapping[str, Any],
    best_iteration: int,
    tree_count: int,
    executed_iterations: int,
    logged_best_val_mae: float,
    recomputed_val_mae: float,
    mae_gap: float,
    learning_curve: list[dict[str, Any]],
    feature_importance: list[dict[str, Any]],
    timings: Mapping[str, float],
    memory: Mapping[str, Any],
    reload_check: Mapping[str, Any],
    thread_count: int,
) -> str:
    best_train_obj = learning_curve[best_iteration]["train_objective"]
    final_train_obj = learning_curve[-1]["train_objective"]
    final_val_mae = learning_curve[-1]["validation_mae"]
    post_best_rounds = executed_iterations - 1 - best_iteration
    early_stopped = executed_iterations < spec.iterations

    if final_val_mae > logged_best_val_mae and final_train_obj < best_train_obj:
        overfit_note = (
            f"Validation MAE rose from {logged_best_val_mae:.6f} at best iteration {best_iteration} "
            f"to {final_val_mae:.6f} by iteration {executed_iterations - 1} while training "
            f"{spec.loss_function} decreased from {best_train_obj:.6f} to {final_train_obj:.6f}; "
            f"use_best_model=True truncated the saved ensemble to {tree_count} trees."
        )
    elif post_best_rounds > 0:
        overfit_note = (
            f"Executed {post_best_rounds} post-best round(s) after best iteration {best_iteration}; "
            f"use_best_model=True retained the {tree_count}-tree ensemble from iteration {best_iteration}."
        )
    else:
        overfit_note = (
            f"Best validation MAE occurred on the final executed iteration ({best_iteration}); "
            "validation improvement had not plateaued before the iteration limit."
        )

    weight_desc = (
        "unweighted pair rows (uniform weight 1.0)"
        if spec.weight_mode == "pair"
        else f"journey-reweighted rows ({spec.weight_mode}, normalized to global mean 1.0)"
    )

    lines = [
        f"# Stage 3C CatBoost Training Report — {spec.name} (`{run_id}`)",
        "",
        "## Experiment Configuration",
        f"- **Contract / Release:** `{CONTRACT_VERSION}` / `{RELEASE_NAME}`",
        f"- **Experiment:** `{spec.name}` ({spec.purpose})",
        f"- **Target mode:** `{spec.target_mode}`",
        f"- **Training loss:** `{spec.loss_function}` on {weight_desc}",
        "- **Validation selection metric:** Unweighted pair `MAE`",
        f"- **CPU thread budget:** `{thread_count}` (`task_type=CPU`, `grow_policy=SymmetricTree`, `allow_writing_files=False`)",
        f"- **Seed:** `{spec.random_seed}`",
        "",
        "## Input Verification",
        f"- **Data ID:** `{audit_info['data_id']}`",
        f"- **Audit SHA-256:** `{audit_info['audit_sha256']}`",
        f"- **Training rows:** {pool_validation['train']['rows']:,}",
        f"- **Validation rows:** {pool_validation['validation']['rows']:,} (unweighted unit weights verified)",
        f"- **Training weight stats:** mean={pool_validation['train']['weight_stats']['mean']:.6f}, "
        f"min={pool_validation['train']['weight_stats']['min']:.6f}, "
        f"max={pool_validation['train']['weight_stats']['max']:.6f}, "
        f"ESS={pool_validation['train']['weight_stats']['effective_sample_size']:.1f}",
        "",
        "## Optimization & Early Stopping",
        f"- **Executed iterations:** {executed_iterations} (limit: {spec.iterations}, early stopping: {spec.early_stopping_rounds}, stopped early: {early_stopped})",
        f"- **Best iteration (0-based):** {best_iteration}",
        f"- **Retained tree count:** {tree_count}",
        f"- **Post-best rounds executed:** {post_best_rounds}",
        f"- **Training `{spec.loss_function}` at best iteration (weighted):** {best_train_obj:.6f}",
        f"- **Logged best validation MAE (unweighted):** {logged_best_val_mae:.6f}",
        f"- **Recomputed validation MAE on retained model:** {recomputed_val_mae:.6f} (|diff|={mae_gap:.3e})",
        f"- **Overfit / selection note:** {overfit_note}",
        "",
        "## Reload & Serialization Parity",
        f"- **Reloaded batch rows checked:** {reload_check['rows_checked']}",
        f"- **Max |before - after|:** {reload_check['max_abs_diff']:.3e} (tolerance: {reload_check['tolerance']:.1e})",
        f"- **Reloaded feature count / order verified:** {len(reload_check['reloaded_feature_names'])} features",
        "",
        "## Resource Usage",
        f"- **Pool load time:** {timings['load_seconds']:.3f} s",
        f"- **Fit time:** {timings['fit_seconds']:.3f} s",
        f"- **Validation predict time:** {timings['predict_seconds']:.3f} s",
        f"- **Total wall time:** {timings['total_seconds']:.3f} s",
        f"- **Peak process memory:** {memory['peak_memory_mb']} MB (`{memory['measurement_method']}`)",
        "",
        "## Feature Reliance (`PredictionValuesChange`)",
        "Feature importance reflects model reliance on the training pool, not causal effect.",
        "",
        "| Rank | Feature | Importance |",
        "|---:|---|---:|",
    ]
    for row in feature_importance:
        lines.append(f"| {row['rank']} | `{row['feature']}` | {row['importance']:.6f} |")

    lines.extend(
        [
            "",
            "## Limitations & Notes",
            "- Hyperparameters are fixed Stage 3C initial values, not tuned optima.",
            "- Training loss in `learning_curve.csv` reflects the experiment's weighted training objective "
            f"(`{spec.loss_function}` with `{spec.weight_mode}` weights), whereas `validation_mae` is always unweighted pair MAE.",
            "- Validation targets were used only for monitoring, early stopping, and validation MAE recomputation; no test or boundary_quarantine data was touched.",
            "",
        ]
    )
    return "\n".join(lines)


def _train_internal(
    experiment: str,
    run_id: str,
    *,
    thread_count: int = DEFAULT_CPU_THREADS,
    verbose: int | bool = DEFAULT_VERBOSE,
    audit_path: Path = DEFAULT_AUDIT_PATH,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    build_pools_fn: Callable[..., Mapping[str, Any]] | None = None,
    verify_data_fn: Callable[[], Mapping[str, Any]] | None = None,
    regressor_cls: Any | None = None,
    expected_counts: Mapping[str, Mapping[str, int]] | None = EXPECTED_PRODUCTION_COUNTS,
    require_production_path: bool = True,
    max_iterations_override: int | None = None,
    early_stopping_override: int | None = None,
    target_mode_override: str | None = None,
    loss_function_override: str | None = None,
    weight_mode_override: str | None = None,
) -> Path:
    total_start = time.perf_counter()
    spec = get_experiment(
        experiment,
        target_mode=target_mode_override,
        loss_function=loss_function_override,
        weight_mode=weight_mode_override,
    )
    safe_run_id = validate_run_id(run_id)

    if max_iterations_override is not None and require_production_path:
        raise TrainingValidationError(
            "Overriding iterations is forbidden on production runs; use the closed registry."
        )
    if early_stopping_override is not None and require_production_path:
        raise TrainingValidationError(
            "Overriding early_stopping_rounds is forbidden on production runs; use the closed registry."
        )

    effective_iterations = (
        spec.iterations if max_iterations_override is None else int(max_iterations_override)
    )
    effective_early_stopping = (
        spec.early_stopping_rounds
        if early_stopping_override is None
        else int(early_stopping_override)
    )
    if effective_early_stopping < 1:
        raise TrainingValidationError(
            f"early_stopping_rounds must be >= 1, got {effective_early_stopping}"
        )

    cb_params = spec.build_catboost_params(
        thread_count=thread_count,
        iterations=effective_iterations,
    )

    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    final_dir = output_root / safe_run_id
    if final_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output directory {final_dir}. Supply a fresh run_id."
        )

    resolved_verify_fn = verify_data_fn
    if resolved_verify_fn is None and require_production_path:
        resolved_verify_fn = _resolve_default_verify_data()

    audit_info = verify_input_audit(
        Path(audit_path),
        expected_counts=expected_counts,
        require_production_path=require_production_path,
        verify_data_fn=resolved_verify_fn,
    )

    resolved_build_pools = (
        build_pools_fn if build_pools_fn is not None else _resolve_default_build_pools()
    )
    resolved_regressor_cls = _resolve_catboost_regressor_cls(regressor_cls)

    memory_monitor = _MemoryMonitor()
    memory_monitor.start()

    try:
        load_start = time.perf_counter()
        pools = resolved_build_pools(
            target_mode=spec.target_mode,
            weight_mode=spec.weight_mode,
        )
        load_seconds = time.perf_counter() - load_start

        pool_validation = validate_pools_bundle(
            pools,
            spec=spec,
            audit_info=audit_info,
            require_production_path=require_production_path,
        )

        train_pool = pools["train_pool"]
        validation_pool = pools["validation_pool"]

        model = resolved_regressor_cls(**cb_params)

        fit_start = time.perf_counter()
        model.fit(
            train_pool,
            eval_set=validation_pool,
            early_stopping_rounds=effective_early_stopping,
            use_best_model=True,
            verbose=verbose,
        )
        fit_seconds = time.perf_counter() - fit_start

        best_iteration = int(model.get_best_iteration())
        tree_count = int(model.tree_count_)
        if best_iteration < 0:
            raise TrainingValidationError(f"Invalid negative best_iteration: {best_iteration}")
        if tree_count != best_iteration + 1:
            raise TrainingValidationError(
                f"Expected tree_count_ == best_iteration + 1 with use_best_model=True; "
                f"got tree_count_={tree_count}, best_iteration={best_iteration}"
            )

        evals_result = model.get_evals_result()
        learning_curve = _extract_learning_curve(
            evals_result,
            spec=spec,
            best_iteration=best_iteration,
        )
        logged_best_val_mae = float(learning_curve[best_iteration]["validation_mae"])

        predict_start = time.perf_counter()
        val_preds = np.asarray(model.predict(validation_pool), dtype=np.float64)
        predict_seconds = time.perf_counter() - predict_start

        val_labels = _pool_labels(validation_pool)
        if val_preds.shape != val_labels.shape:
            raise TrainingValidationError(
                f"Validation prediction shape {val_preds.shape} != label shape {val_labels.shape}"
            )
        if not np.all(np.isfinite(val_preds)):
            bad = int(np.sum(~np.isfinite(val_preds)))
            raise TrainingValidationError(
                f"Validation predictions contain {bad} non-finite value(s)."
            )

        recomputed_val_mae = float(np.mean(np.abs(val_labels - val_preds)))
        mae_gap = abs(recomputed_val_mae - logged_best_val_mae)
        mae_tol = VALIDATION_MAE_RECOMPUTE_ATOL + VALIDATION_MAE_RECOMPUTE_RTOL * max(
            1.0, abs(logged_best_val_mae)
        )
        if mae_gap > mae_tol:
            raise TrainingValidationError(
                f"Recomputed validation MAE ({recomputed_val_mae:.8f}) diverges from logged best "
                f"validation MAE ({logged_best_val_mae:.8f}) by {mae_gap:.3e} > tolerance {mae_tol:.3e}"
            )

        feature_importance = _extract_feature_importance(model, train_pool)
        resolved_params = _extract_resolved_params(model, cb_params)
    except MemoryError as exc:
        mem_snapshot = memory_monitor.stop()
        raise TrainingResourceError(
            f"Memory limit exceeded during {spec.name} ({safe_run_id}): "
            f"peak_memory_mb={mem_snapshot['peak_memory_mb']} "
            f"({mem_snapshot['measurement_method']})"
        ) from exc
    except Exception:
        memory_monitor.stop()
        raise

    memory_stats = memory_monitor.stop()
    total_seconds = time.perf_counter() - total_start
    timings = {
        "load_seconds": round(load_seconds, 6),
        "fit_seconds": round(fit_seconds, 6),
        "predict_seconds": round(predict_seconds, 6),
        "total_seconds": round(total_seconds, 6),
    }

    # Stage all artifacts in a process-specific temporary sibling directory before atomic publication.
    stage_dir = Path(
        tempfile.mkdtemp(prefix=f".tmp_{safe_run_id}_{os.getpid()}_", dir=str(output_root))
    )
    try:
        model_path = stage_dir / "model.cbm"
        model.save_model(str(model_path), format="cbm")

        reload_check = _verify_reload_parity(
            model=model,
            model_path=model_path,
            validation_pool=validation_pool,
            regressor_cls=resolved_regressor_cls,
            expected_tree_count=tree_count,
        )

        learning_curve_path = stage_dir / "learning_curve.csv"
        _write_learning_curve_csv(learning_curve_path, learning_curve)

        feature_importance_path = stage_dir / "feature_importance.csv"
        _write_feature_importance_csv(feature_importance_path, feature_importance)

        report_path = stage_dir / "training_report.md"
        report_text = _build_training_report(
            spec=spec,
            run_id=safe_run_id,
            audit_info=audit_info,
            pool_validation=pool_validation,
            best_iteration=best_iteration,
            tree_count=tree_count,
            executed_iterations=len(learning_curve),
            logged_best_val_mae=logged_best_val_mae,
            recomputed_val_mae=recomputed_val_mae,
            mae_gap=mae_gap,
            learning_curve=learning_curve,
            feature_importance=feature_importance,
            timings=timings,
            memory=memory_stats,
            reload_check=reload_check,
            thread_count=thread_count,
        )
        report_path.write_text(report_text, encoding="utf-8")

        model_sha256 = _sha256_file(model_path)
        file_digests = {
            "model.cbm": model_sha256,
            "learning_curve.csv": _sha256_file(learning_curve_path),
            "feature_importance.csv": _sha256_file(feature_importance_path),
            "training_report.md": _sha256_file(report_path),
        }

        manifest: dict[str, Any] = {
            "contract_version": CONTRACT_VERSION,
            "status": "complete",
            "release": RELEASE_NAME,
            "experiment": spec.name,
            "run_id": safe_run_id,
            "data_id": audit_info["data_id"],
            "target_mode": spec.target_mode,
            "weight_mode": spec.weight_mode,
            "loss_function": spec.loss_function,
            "eval_metric": spec.eval_metric,
            "features": list(FEATURES),
            "cat_features": list(CAT_FEATURES),
            "cat_feature_indices": list(CAT_FEATURE_INDICES),
            "model_sha256": model_sha256,
            "model_file": "model.cbm",
            "best_iteration": best_iteration,
            "tree_count": tree_count,
            "executed_iterations": len(learning_curve),
            "early_stopping_rounds": effective_early_stopping,
            "params": resolved_params,
            "seed": spec.random_seed,
            "versions": _collect_versions(),
            "validation_mae": recomputed_val_mae,
            "validation_mae_check": {
                "logged_best_validation_mae": logged_best_val_mae,
                "recomputed_validation_mae": recomputed_val_mae,
                "abs_diff": mae_gap,
                "tolerance": mae_tol,
            },
            "counts": {
                "train_rows": pool_validation["train"]["rows"],
                "validation_rows": pool_validation["validation"]["rows"],
            },
            "weighting_diagnostics": {
                "train": pool_validation["train"]["weight_stats"],
                "validation": pool_validation["validation"]["weight_stats"],
                "pool_diagnostics": pool_validation["pool_diagnostics"],
            },
            "reload_verification": reload_check,
            "environment": {
                "cpu_count": os.cpu_count(),
                "thread_count": thread_count,
                "platform": platform.platform(),
                "machine": platform.machine(),
                "python_executable": sys.executable,
            },
            "git_head": _git_head(),
            "data_audit_sha256": audit_info["audit_sha256"],
            "file_digests": file_digests,
            "timings": timings,
            "memory": memory_stats,
            "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        }

        # Write completion manifest last after all artifacts and checks pass.
        manifest_path = stage_dir / "manifest.json"
        _dump_json_strict(manifest_path, manifest)

        if final_dir.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing output directory {final_dir} during publish."
            )
        os.rename(stage_dir, final_dir)
    except Exception:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise

    return final_dir


def train_one(
    experiment: str,
    run_id: str,
    *,
    thread_count: int = DEFAULT_CPU_THREADS,
    verbose: int | bool = DEFAULT_VERBOSE,
) -> Path:
    """Train and atomically publish one Stage 3C experiment under local/training/<run_id>/."""
    return _train_internal(
        experiment=experiment,
        run_id=run_id,
        thread_count=thread_count,
        verbose=verbose,
        audit_path=DEFAULT_AUDIT_PATH,
        output_root=DEFAULT_OUTPUT_ROOT,
        expected_counts=EXPECTED_PRODUCTION_COUNTS,
        require_production_path=True,
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train a single Fog Mode Stage 3C CatBoost experiment and publish verified "
            "artifacts under models/gradient_boosting/local/training/<run_id>/."
        )
    )
    parser.add_argument(
        "--experiment",
        required=True,
        choices=list(EXPERIMENT_ORDER),
        help="Explicit registered Stage 3C experiment to run (one per command; no implicit sweep).",
    )
    parser.add_argument(
        "--run-id",
        required=True,
        help="Safe single directory name for this run (e.g. g1_v1). Must not already exist.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=DEFAULT_CPU_THREADS,
        help=f"CPU thread cap for CatBoost (default: {DEFAULT_CPU_THREADS}).",
    )
    parser.add_argument(
        "--verbose",
        type=int,
        default=DEFAULT_VERBOSE,
        help=f"CatBoost logging period in iterations (default: {DEFAULT_VERBOSE}; 0 disables).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    model_dir = train_one(
        args.experiment,
        args.run_id,
        thread_count=args.threads,
        verbose=args.verbose,
    )
    print(f"Published verified CatBoost run to {model_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
