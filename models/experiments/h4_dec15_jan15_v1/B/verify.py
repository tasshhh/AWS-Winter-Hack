"""Verification of original H4 provenance, Stage A cohorts, and Stage C coordination."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import duckdb
import pyarrow.parquet as pq

from models.historical.inference.predictor import HistoricalPredictor
from models.historical.training.validation import validate_published_model_dir

from .contract import (
    DEFAULT_BUCKET_CONFIG_PATH,
    DEFAULT_COHORTS_READY_PATH,
    DEFAULT_C_SLOT_RELEASE_PATH,
    DEFAULT_MEMORY_LIMIT,
    DEFAULT_ORIGINAL_H4_DIR,
    DEFAULT_RESIDUALS_READY_PATH,
    DEFAULT_SELECTED_CONFIG_PATH,
    DEFAULT_THREADS,
    DEFAULT_V22_RELEASE_ROOT,
    DELAY_EDGES,
    DURATION_EDGES,
    F1_FIT_END_EXCLUSIVE_IST,
    FROZEN_CONFIG_ID,
    FROZEN_K,
    FROZEN_MIN_SUPPORT,
    FROZEN_VARIANT,
    HISTORICAL_CONTRACT_VERSION,
    KEYS,
    LEVELS,
    ORIGINAL_EXPECTED_JOURNEYS,
    ORIGINAL_EXPECTED_PARTITIONS,
    ORIGINAL_EXPECTED_ROWS,
    ORIGINAL_H4_FILE_SHA256,
    ORIGINAL_H4_MANIFEST_SHA256,
    ORIGINAL_H6_FILE_SHA256,
    RELEASE_NAME,
    REPO_ROOT,
    RoleBError,
    TRAINING_SPLIT,
    assert_path_permitted,
    explicit_permitted_split_files,
    is_hex_sha256,
    relative_posix,
    sha256_file,
)


@dataclass(frozen=True)
class OriginalH4Verification:
    """Verified provenance and integrity of the frozen original December H4 model (F1)."""

    model_dir: Path
    manifest_path: Path
    manifest_sha256: str
    file_hashes: dict[str, str]
    table_row_counts: dict[str, int]
    training_rows: int
    distinct_journeys: int
    partition_count: int
    config_verified: dict[str, Any]
    december_availability: dict[str, Any]
    original_h6_hashes: dict[str, dict[str, Any]]
    passed: bool


@dataclass(frozen=True)
class CohortPhaseSpec:
    """Resolved specification for one training phase (F2train or FINAL) from Stage A."""

    phase: str
    membership_path: Path | None
    membership_sha256: str | None
    membership_column: str | None
    features_path: Path | None
    features_sha256: str | None
    targets_path: Path | None
    targets_sha256: str | None
    expected_rows: int | None
    expected_journeys: int | None
    expected_sample_id_sha256: str | None
    expected_journey_id_sha256: str | None
    fit_start_inclusive_ist: str | None
    fit_end_exclusive_ist: str | None
    expected_journey_str_sha256: str | None = None


@dataclass(frozen=True)
class VerifiedCohortsUpstream:
    """Verified COHORTS.ready.json from Stage A."""

    ready_path: Path
    ready_sha256: str
    payload: dict[str, Any]
    verified_digests: dict[str, str]
    phases: dict[str, CohortPhaseSpec]
    f1_score_meta: dict[str, Any] | None
    f2_score_meta: dict[str, Any] | None


@dataclass(frozen=True)
class HeavySlotStatus:
    """Status of Stage C's heavy job slot before B fits FINAL."""

    allowed: bool
    reason: str
    source_path: Path | None
    source_sha256: str | None
    source_stage: str | None


def _resolve_repo_path(
    raw_path: str | Path,
    *,
    repo_root: Path,
    marker_dir: Path,
) -> Path:
    p = Path(raw_path)
    candidates: list[Path] = []
    if p.is_absolute():
        candidates.append(p)
    else:
        candidates.extend(
            [
                repo_root / p,
                marker_dir / p,
                marker_dir.parent / p,
            ]
        )
    for cand in candidates:
        assert_path_permitted(cand)
        if cand.exists():
            return cand.resolve()
    raise FileNotFoundError(
        f"Referenced upstream path does not exist: {raw_path!r} "
        f"(checked {[str(c) for c in candidates]})"
    )


def verify_original_artifacts_immutable(
    *,
    repo_root: Path = REPO_ROOT,
    original_h4_dir: Path = DEFAULT_ORIGINAL_H4_DIR,
) -> dict[str, Any]:
    """Verify SHA-256 digests of all original H4 and H6 files have not changed."""
    h4_dir = assert_path_permitted(original_h4_dir).resolve()
    results: dict[str, dict[str, Any]] = {}
    all_ok = True

    for filename, expected_sha in ORIGINAL_H4_FILE_SHA256.items():
        path = h4_dir / filename
        exists = path.is_file()
        actual = sha256_file(path) if exists else None
        ok = bool(exists and actual == expected_sha)
        if not ok:
            all_ok = False
        results[relative_posix(path, repo_root)] = {
            "exists": exists,
            "expected_sha256": expected_sha,
            "actual_sha256": actual,
            "match": ok,
        }

    for rel_path, expected_sha in ORIGINAL_H6_FILE_SHA256.items():
        path = assert_path_permitted(repo_root / rel_path)
        exists = path.is_file()
        actual = sha256_file(path) if exists else None
        ok = bool(exists and actual == expected_sha)
        if not ok:
            all_ok = False
        results[rel_path] = {
            "exists": exists,
            "expected_sha256": expected_sha,
            "actual_sha256": actual,
            "match": ok,
        }

    return {"all_match": all_ok, "files": results}


def verify_original_h4_and_december_provenance(
    *,
    original_h4_dir: Path = DEFAULT_ORIGINAL_H4_DIR,
    selected_config_path: Path = DEFAULT_SELECTED_CONFIG_PATH,
    bucket_config_path: Path = DEFAULT_BUCKET_CONFIG_PATH,
    v22_release_root: Path = DEFAULT_V22_RELEASE_ROOT,
    repo_root: Path = REPO_ROOT,
    memory_limit: str = DEFAULT_MEMORY_LIMIT,
    threads: int = DEFAULT_THREADS,
    check_december_source: bool = True,
) -> OriginalH4Verification:
    """Strictly verify original H4 v1 hash, config, tables, and December pre-Jan1 availability.

    Raises RoleBError on any failure; never silently replaces F1.
    """
    h4_dir = assert_path_permitted(original_h4_dir).resolve()
    manifest_path = h4_dir / "manifest.json"
    if not manifest_path.is_file():
        raise RoleBError(f"Original H4 manifest not found: {manifest_path}")

    actual_manifest_sha = sha256_file(manifest_path).lower()
    if actual_manifest_sha != ORIGINAL_H4_MANIFEST_SHA256:
        raise RoleBError(
            f"Original H4 manifest SHA-256 mismatch: expected {ORIGINAL_H4_MANIFEST_SHA256}, "
            f"got {actual_manifest_sha}. Stopping F1 handoff."
        )

    # Verify every file digest in models/historical/artifacts/v1 against frozen reference hashes.
    file_hashes: dict[str, str] = {}
    for fname, expected_sha in ORIGINAL_H4_FILE_SHA256.items():
        fpath = h4_dir / fname
        if not fpath.is_file():
            raise RoleBError(f"Original H4 artifact file missing: {fpath}")
        digest = sha256_file(fpath).lower()
        if digest != expected_sha:
            raise RoleBError(
                f"Original H4 file checksum mismatch for {fname}: "
                f"expected {expected_sha}, got {digest}."
            )
        file_hashes[fname] = digest

    # Run canonical Stage 3B directory validator and HistoricalPredictor production loader.
    manifest = validate_published_model_dir(h4_dir)
    predictor = HistoricalPredictor(model_dir=h4_dir, require_production_training_rows=True)
    if predictor.model_identity.lower() != ORIGINAL_H4_MANIFEST_SHA256:
        raise RoleBError(
            f"HistoricalPredictor model_identity={predictor.model_identity} != "
            f"{ORIGINAL_H4_MANIFEST_SHA256}"
        )

    # Verify manifest metadata against frozen 3B-v1 contract.
    if manifest.get("contract_version") != HISTORICAL_CONTRACT_VERSION:
        raise RoleBError(f"Unexpected original contract_version: {manifest.get('contract_version')!r}")
    if manifest.get("release") != RELEASE_NAME:
        raise RoleBError(f"Unexpected original release: {manifest.get('release')!r}")
    if manifest.get("split") != TRAINING_SPLIT:
        raise RoleBError(f"Unexpected original split: {manifest.get('split')!r}")
    if int(manifest.get("training_rows", -1)) != ORIGINAL_EXPECTED_ROWS:
        raise RoleBError(
            f"Original training_rows={manifest.get('training_rows')} != {ORIGINAL_EXPECTED_ROWS}"
        )
    if int(manifest.get("distinct_journeys", -1)) != ORIGINAL_EXPECTED_JOURNEYS:
        raise RoleBError(
            f"Original distinct_journeys={manifest.get('distinct_journeys')} != {ORIGINAL_EXPECTED_JOURNEYS}"
        )
    if manifest.get("delay_edges") != list(DELAY_EDGES):
        raise RoleBError(f"Original delay_edges mismatch: {manifest.get('delay_edges')}")
    if manifest.get("duration_edges") != list(DURATION_EDGES):
        raise RoleBError(f"Original duration_edges mismatch: {manifest.get('duration_edges')}")
    if manifest.get("keys") != {lvl: list(KEYS[lvl]) for lvl in LEVELS}:
        raise RoleBError("Original manifest keys mismatch frozen KEYS.")

    # Verify selected_config.json and bucket_config.json match frozen H4_s1_k10.
    sel_cfg = json.loads(assert_path_permitted(selected_config_path).read_text(encoding="utf-8"))
    selected = sel_cfg.get("selected", {})
    if sel_cfg.get("model_manifest_sha256", "").lower() != ORIGINAL_H4_MANIFEST_SHA256:
        raise RoleBError("selected_config.json model_manifest_sha256 mismatch.")
    if selected.get("config_id") != FROZEN_CONFIG_ID:
        raise RoleBError(f"selected_config.json config_id={selected.get('config_id')!r} != {FROZEN_CONFIG_ID!r}")
    if selected.get("variant") != FROZEN_VARIANT:
        raise RoleBError(f"selected_config.json variant={selected.get('variant')!r} != {FROZEN_VARIANT!r}")
    if int(selected.get("min_support", -1)) != FROZEN_MIN_SUPPORT:
        raise RoleBError(
            f"selected_config.json min_support={selected.get('min_support')!r} != {FROZEN_MIN_SUPPORT}"
        )
    if float(selected.get("k", -1.0)) != FROZEN_K:
        raise RoleBError(f"selected_config.json k={selected.get('k')!r} != {FROZEN_K}")

    bucket_cfg = json.loads(assert_path_permitted(bucket_config_path).read_text(encoding="utf-8"))
    b_delay = bucket_cfg.get("buckets", {}).get("delay_bucket", {}).get("edges")
    b_dur = bucket_cfg.get("buckets", {}).get("duration_bucket", {}).get("edges")
    if b_delay != list(DELAY_EDGES) or b_dur != list(DURATION_EDGES):
        raise RoleBError(
            f"bucket_config.json edges mismatch: delay={b_delay}, duration={b_dur}"
        )

    config_verified = {
        "selected_config_sha256": sha256_file(selected_config_path),
        "bucket_config_sha256": sha256_file(bucket_config_path),
        "config_id": FROZEN_CONFIG_ID,
        "variant": FROZEN_VARIANT,
        "min_support": FROZEN_MIN_SUPPORT,
        "k": FROZEN_K,
        "delay_edges": list(DELAY_EDGES),
        "duration_edges": list(DURATION_EDGES),
    }

    # Verify original December membership & strict availability before 2026-01-01T00:00:00+05:30.
    source_parts = manifest.get("source_partitions", [])
    if len(source_parts) != ORIGINAL_EXPECTED_PARTITIONS:
        raise RoleBError(
            f"Original manifest source_partitions count={len(source_parts)} != "
            f"{ORIGINAL_EXPECTED_PARTITIONS}"
        )

    december_availability: dict[str, Any] = {
        "checked": False,
        "cutoff_exclusive_ist": F1_FIT_END_EXCLUSIVE_IST,
    }
    if check_december_source:
        ctx_files = explicit_permitted_split_files(v22_release_root, "train", "context")
        tgt_files = explicit_permitted_split_files(v22_release_root, "train", "targets")
        ctx_names = [p.name for p in ctx_files]
        tgt_names = [p.name for p in tgt_files]
        manifest_names = sorted(p["filename"] for p in source_parts)
        if ctx_names != tgt_names or ctx_names != manifest_names:
            raise RoleBError(
                "Original December train partition inventory does not match V2.2/Release/train."
            )

        manifest_rows_by_file = {p["filename"]: int(p["rows"]) for p in source_parts}
        for c_path, t_path in zip(ctx_files, tgt_files):
            c_rows = pq.ParquetFile(c_path).metadata.num_rows
            t_rows = pq.ParquetFile(t_path).metadata.num_rows
            exp_rows = manifest_rows_by_file[c_path.name]
            if c_rows != exp_rows or t_rows != exp_rows:
                raise RoleBError(
                    f"V2.2/Release train partition {c_path.name} row mismatch: "
                    f"manifest={exp_rows}, context={c_rows}, targets={t_rows}"
                )

        con = duckdb.connect()
        try:
            con.execute(f"PRAGMA memory_limit='{memory_limit}'")
            con.execute(f"PRAGMA threads={int(threads)}")
            row = con.execute(
                """
                SELECT
                    COUNT(*) AS n_rows,
                    COUNT(DISTINCT c.sample_id) AS n_distinct_samples,
                    COUNT(DISTINCT c.journey_id) AS n_journeys_str,
                    COUNT(DISTINCT (c.sample_id // 1000000)) AS n_journeys_int,
                    MIN(c.prediction_timestamp_ist) AS min_pred_ts,
                    MAX(c.prediction_timestamp_ist) AS max_pred_ts,
                    MIN(t.destination_reported_at_ist) AS min_dest_rep_ts,
                    MAX(t.destination_reported_at_ist) AS max_dest_rep_ts,
                    MAX(t.destination_actual_arrival_ist) AS max_dest_act_ts,
                    SUM(CASE WHEN c.prediction_timestamp_ist >= TIMESTAMPTZ '2026-01-01 00:00:00+05:30' THEN 1 ELSE 0 END) AS pred_ge_jan1,
                    SUM(CASE WHEN t.destination_reported_at_ist >= TIMESTAMPTZ '2026-01-01 00:00:00+05:30' THEN 1 ELSE 0 END) AS rep_ge_jan1,
                    SUM(CASE WHEN t.destination_actual_arrival_ist >= TIMESTAMPTZ '2026-01-01 00:00:00+05:30' THEN 1 ELSE 0 END) AS act_ge_jan1,
                    SUM(CASE WHEN c.prediction_timestamp_ist IS NULL OR t.destination_reported_at_ist IS NULL THEN 1 ELSE 0 END) AS null_ts,
                    SUM(CASE WHEN t.destination_reported_at_ist < c.prediction_timestamp_ist THEN 1 ELSE 0 END) AS inverted_ts
                FROM read_parquet($ctx) c
                INNER JOIN read_parquet($tgt) t ON c.sample_id = t.sample_id
                """,
                {
                    "ctx": [p.resolve().as_posix() for p in ctx_files],
                    "tgt": [p.resolve().as_posix() for p in tgt_files],
                },
            ).fetchone()
        finally:
            con.close()

        (
            n_rows,
            n_distinct_samples,
            n_journeys_str,
            n_journeys_int,
            min_pred_ts,
            max_pred_ts,
            min_dest_rep_ts,
            max_dest_rep_ts,
            max_dest_act_ts,
            pred_ge_jan1,
            rep_ge_jan1,
            act_ge_jan1,
            null_ts,
            inverted_ts,
        ) = row

        if int(n_rows) != ORIGINAL_EXPECTED_ROWS or int(n_distinct_samples) != ORIGINAL_EXPECTED_ROWS:
            raise RoleBError(
                f"December train join row mismatch: rows={n_rows}, distinct_samples={n_distinct_samples}, "
                f"expected={ORIGINAL_EXPECTED_ROWS}"
            )
        if int(n_journeys_str) != ORIGINAL_EXPECTED_JOURNEYS or int(n_journeys_int) != ORIGINAL_EXPECTED_JOURNEYS:
            raise RoleBError(
                f"December train journey count mismatch: str={n_journeys_str}, int={n_journeys_int}, "
                f"expected={ORIGINAL_EXPECTED_JOURNEYS}"
            )
        if int(pred_ge_jan1) != 0 or int(rep_ge_jan1) != 0 or int(act_ge_jan1) != 0:
            raise RoleBError(
                f"Original December train violates strict pre-Jan1 availability: "
                f"pred_ge_jan1={pred_ge_jan1}, rep_ge_jan1={rep_ge_jan1}, act_ge_jan1={act_ge_jan1}"
            )
        if int(null_ts) != 0:
            raise RoleBError(f"Original December train contains {null_ts} null timestamps.")

        december_availability = {
            "checked": True,
            "cutoff_exclusive_ist": F1_FIT_END_EXCLUSIVE_IST,
            "partitions": len(ctx_files),
            "rows": int(n_rows),
            "distinct_journeys_str": int(n_journeys_str),
            "distinct_journeys_int": int(n_journeys_int),
            "min_prediction_timestamp_ist": str(min_pred_ts),
            "max_prediction_timestamp_ist": str(max_pred_ts),
            "min_destination_reported_at_ist": str(min_dest_rep_ts),
            "max_destination_reported_at_ist": str(max_dest_rep_ts),
            "max_destination_actual_arrival_ist": str(max_dest_act_ts),
            "rows_on_or_after_jan1_pred": int(pred_ge_jan1),
            "rows_on_or_after_jan1_reported": int(rep_ge_jan1),
            "rows_on_or_after_jan1_actual": int(act_ge_jan1),
            "null_timestamp_rows": int(null_ts),
            "rows_reported_before_pred": int(inverted_ts),
            "strict_pre_jan1_verified": True,
        }

    h6_check = verify_original_artifacts_immutable(repo_root=repo_root, original_h4_dir=h4_dir)
    if not h6_check["all_match"]:
        raise RoleBError(f"Original artifact immutability check failed: {h6_check}")

    return OriginalH4Verification(
        model_dir=h4_dir,
        manifest_path=manifest_path,
        manifest_sha256=actual_manifest_sha,
        file_hashes=file_hashes,
        table_row_counts=predictor.table_row_counts,
        training_rows=int(manifest["training_rows"]),
        distinct_journeys=int(manifest["distinct_journeys"]),
        partition_count=len(source_parts),
        config_verified=config_verified,
        december_availability=december_availability,
        original_h6_hashes={
            k: v for k, v in h6_check["files"].items() if "uncertainty" in k
        },
        passed=True,
    )


def _verify_all_declared_hashes(
    payload: Mapping[str, Any],
    *,
    repo_root: Path,
    marker_dir: Path,
    verified_digests: dict[str, str],
) -> None:
    """Recursively verify every (path, sha256) pair declared in an upstream marker."""

    def _looks_like_file_key(name: str) -> bool:
        return (
            "/" in name
            or "\\" in name
            or name.endswith((".parquet", ".json", ".csv", ".md", ".npz"))
        )

    def _check_pair(raw_path: str, expected_sha: str, label: str) -> None:
        if not is_hex_sha256(expected_sha):
            raise RoleBError(f"Invalid SHA-256 for {label} ({raw_path!r}): {expected_sha!r}")
        resolved = _resolve_repo_path(raw_path, repo_root=repo_root, marker_dir=marker_dir)
        if resolved.is_dir():
            return
        if not resolved.is_file():
            raise RoleBError(f"Referenced digest target is not a file ({label}): {resolved}")
        actual = sha256_file(resolved).lower()
        if actual != expected_sha.lower():
            raise RoleBError(
                f"Upstream SHA-256 mismatch for {label} ({resolved}): "
                f"expected {expected_sha.lower()}, got {actual}"
            )
        verified_digests[str(resolved)] = actual

    def _walk(node: Any, prefix: str) -> None:
        if isinstance(node, Mapping):
            path_val = (
                node.get("path")
                or node.get("relative_path")
                or node.get("rel_path")
                or node.get("file")
            )
            sha_val = node.get("sha256")
            if isinstance(path_val, str) and isinstance(sha_val, str) and is_hex_sha256(sha_val):
                _check_pair(path_val, sha_val, prefix)

            for k, v in node.items():
                if k in (
                    "sample_id_sha256",
                    "journey_id_sha256",
                    "journey_key_sha256",
                    "membership_sha256",
                    "membership_digest",
                    "sorted_sample_ids_sha256",
                    "sorted_journey_ids_sha256",
                ):
                    continue
                if isinstance(k, str) and isinstance(v, str) and is_hex_sha256(v) and _looks_like_file_key(k):
                    _check_pair(k, v, f"{prefix}.{k}")
                elif isinstance(v, (Mapping, list)):
                    _walk(v, f"{prefix}.{k}")
        elif isinstance(node, list):
            for idx, item in enumerate(node):
                _walk(item, f"{prefix}[{idx}]")

    _walk(payload, "marker")


def _extract_first(mapping: Mapping[str, Any], keys: tuple[str, ...]) -> Any:
    for k in keys:
        if k in mapping and mapping[k] is not None:
            return mapping[k]
    return None


def _extract_path_and_sha(
    node: Any,
    fallback_sha: Any = None,
    *,
    repo_root: Path,
    marker_dir: Path,
    verified_digests: dict[str, str],
    label: str,
) -> tuple[Path | None, str | None]:
    raw_path: str | None = None
    expected_sha: str | None = None
    if isinstance(node, Mapping):
        rp = _extract_first(node, ("path", "relative_path", "rel_path", "file"))
        if isinstance(rp, str):
            raw_path = rp
        sh = _extract_first(node, ("sha256", "file_sha256", "digest"))
        if isinstance(sh, str):
            expected_sha = sh
    elif isinstance(node, str):
        raw_path = node
    if expected_sha is None and isinstance(fallback_sha, str):
        expected_sha = fallback_sha

    if raw_path is None:
        return None, None
    resolved = _resolve_repo_path(raw_path, repo_root=repo_root, marker_dir=marker_dir)
    if expected_sha is not None and resolved.is_file():
        actual = sha256_file(resolved).lower()
        if actual != expected_sha.lower():
            raise RoleBError(
                f"SHA-256 mismatch for {label} ({resolved}): "
                f"expected {expected_sha.lower()}, got {actual}"
            )
        verified_digests[str(resolved)] = actual
        return resolved, actual
    return resolved, (expected_sha.lower() if expected_sha else None)


def _find_phase_node(payload: Mapping[str, Any], candidates: tuple[str, ...]) -> Mapping[str, Any] | None:
    containers = [
        payload.get("cohorts"),
        payload.get("folds"),
        payload.get("phases"),
        payload.get("outputs"),
        payload,
    ]
    for container in containers:
        if not isinstance(container, Mapping):
            continue
        for key in candidates:
            val = container.get(key)
            if isinstance(val, Mapping):
                return val
    # Also check nested folds.F2.fit style
    folds = payload.get("folds") or payload.get("cohorts")
    if isinstance(folds, Mapping):
        if "F2train" in candidates or "F2_fit" in candidates:
            f2 = folds.get("F2") or folds.get("f2")
            if isinstance(f2, Mapping):
                fit_node = _extract_first(f2, ("fit", "train", "F2train", "F2_fit", "fit_cohort"))
                if isinstance(fit_node, Mapping):
                    return fit_node
        if "FINAL" in candidates:
            fin = folds.get("FINAL") or folds.get("final")
            if isinstance(fin, Mapping):
                fit_node = _extract_first(fin, ("fit", "train", "FINAL", "fit_cohort"))
                if isinstance(fit_node, Mapping):
                    return fit_node
                return fin
    return None


def verify_cohorts_ready(
    cohorts_ready_path: Path | str = DEFAULT_COHORTS_READY_PATH,
    *,
    repo_root: Path = REPO_ROOT,
) -> VerifiedCohortsUpstream:
    """Verify Stage A's COHORTS.ready.json status, digests, and F2train/FINAL cohort specs."""
    path = assert_path_permitted(Path(cohorts_ready_path))
    if not path.is_file():
        raise FileNotFoundError(f"Agent A readiness marker not found: {path}")

    ready_sha = sha256_file(path).lower()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RoleBError(f"Failed to parse {path}: {exc}") from exc

    if not isinstance(payload, dict):
        raise RoleBError(f"{path} root must be a JSON object.")

    status = str(payload.get("status", "")).upper()
    if status != "PASS":
        raise RoleBError(f"{path} has status={payload.get('status')!r}; expected 'PASS'.")

    stage = str(payload.get("stage", "")).upper()
    if stage and "COHORT" not in stage:
        raise RoleBError(f"{path} has unexpected stage={payload.get('stage')!r}; expected COHORTS.")

    verified_digests: dict[str, str] = {str(path.resolve()): ready_sha}
    _verify_all_declared_hashes(
        payload,
        repo_root=repo_root,
        marker_dir=path.parent,
        verified_digests=verified_digests,
    )

    # Optional global membership table if Stage A provides one combined index file.
    global_membership_node = _extract_first(
        payload,
        ("index_path", "cohort_index", "membership_index", "membership_path", "cohort_membership_path"),
    )
    global_membership_path, global_membership_sha = _extract_path_and_sha(
        global_membership_node,
        _extract_first(payload, ("index_sha256", "cohort_index_sha256", "membership_sha256")),
        repo_root=repo_root,
        marker_dir=path.parent,
        verified_digests=verified_digests,
        label="global_cohort_index",
    )

    phase_aliases: dict[str, tuple[str, ...]] = {
        "F2train": ("F2train", "F2_train", "F2_fit", "F2fit", "f2_train", "f2_fit", "f2train"),
        "FINAL": ("FINAL", "FINALtrain", "FINAL_train", "FINAL_fit", "final", "final_train", "final_fit"),
    }

    phases: dict[str, CohortPhaseSpec] = {}
    for phase_name, aliases in phase_aliases.items():
        node = _find_phase_node(payload, aliases)
        if node is None:
            raise RoleBError(
                f"COHORTS.ready.json missing phase specification for {phase_name!r} "
                f"(checked aliases {aliases})."
            )

        mem_node = _extract_first(
            node,
            ("cohort_path", "membership_path", "ids_path", "sample_ids_path", "path"),
        )
        mem_sha_fb = _extract_first(node, ("cohort_sha256", "membership_sha256", "ids_sha256", "sha256"))
        feat_node = _extract_first(node, ("features_path", "features", "context_path"))
        feat_sha_fb = _extract_first(node, ("features_sha256", "context_sha256"))
        tgt_node = _extract_first(node, ("targets_path", "targets", "labels_path"))
        tgt_sha_fb = _extract_first(node, ("targets_sha256", "labels_sha256"))

        mem_path, mem_sha = _extract_path_and_sha(
            mem_node,
            mem_sha_fb,
            repo_root=repo_root,
            marker_dir=path.parent,
            verified_digests=verified_digests,
            label=f"{phase_name}.membership",
        )
        feat_path, feat_sha = _extract_path_and_sha(
            feat_node,
            feat_sha_fb,
            repo_root=repo_root,
            marker_dir=path.parent,
            verified_digests=verified_digests,
            label=f"{phase_name}.features",
        )
        tgt_path, tgt_sha = _extract_path_and_sha(
            tgt_node,
            tgt_sha_fb,
            repo_root=repo_root,
            marker_dir=path.parent,
            verified_digests=verified_digests,
            label=f"{phase_name}.targets",
        )

        if mem_path is None and feat_path is None and global_membership_path is not None:
            mem_path = global_membership_path
            mem_sha = global_membership_sha

        if mem_path is None and (feat_path is None or tgt_path is None):
            raise RoleBError(
                f"COHORTS.ready.json phase {phase_name!r} provides neither a membership ID file "
                f"nor a (features_path, targets_path) pair."
            )

        expected_rows_raw = _extract_first(node, ("rows", "row_count", "sample_count", "n_samples"))
        expected_journeys_raw = _extract_first(
            node, ("journeys", "distinct_journeys", "journey_count", "n_journeys")
        )
        expected_sample_sha = _extract_first(
            node,
            ("sample_id_sha256", "sorted_sample_ids_sha256", "membership_digest", "sample_membership_sha256"),
        )
        # Distinguish int64 journey_key_sha256 from string journey_id_sha256 when both exist.
        raw_jkey_sha = _extract_first(
            node,
            ("journey_key_sha256", "sorted_journey_ids_sha256", "journey_membership_sha256"),
        )
        raw_jstr_sha = node.get("journey_id_sha256")
        if raw_jkey_sha is not None:
            expected_journey_sha = raw_jkey_sha
            expected_journey_str_sha = raw_jstr_sha
        else:
            expected_journey_sha = raw_jstr_sha
            expected_journey_str_sha = None
        fit_start = _extract_first(
            node, ("fit_start_inclusive_ist", "window_start_ist", "start_ist", "min_prediction_timestamp_ist")
        )
        fit_end = _extract_first(
            node,
            (
                "fit_end_exclusive_ist",
                "window_end_exclusive_ist",
                "window_end_ist",
                "end_ist",
                "cutoff_exclusive_ist",
            ),
        )
        mem_col = _extract_first(node, ("membership_column", "flag_column", "cohort_column"))
        if mem_col is None and global_membership_path is not None and mem_path == global_membership_path:
            default_flag_map = {"F2train": "f2_train", "FINAL": "final_train"}
            mem_col = default_flag_map.get(phase_name)

        phases[phase_name] = CohortPhaseSpec(
            phase=phase_name,
            membership_path=mem_path,
            membership_sha256=mem_sha,
            membership_column=str(mem_col) if mem_col else None,
            features_path=feat_path,
            features_sha256=feat_sha,
            targets_path=tgt_path,
            targets_sha256=tgt_sha,
            expected_rows=int(expected_rows_raw) if expected_rows_raw is not None else None,
            expected_journeys=int(expected_journeys_raw) if expected_journeys_raw is not None else None,
            expected_sample_id_sha256=(
                str(expected_sample_sha).lower()
                if isinstance(expected_sample_sha, str) and is_hex_sha256(expected_sample_sha)
                else None
            ),
            expected_journey_id_sha256=(
                str(expected_journey_sha).lower()
                if isinstance(expected_journey_sha, str) and is_hex_sha256(expected_journey_sha)
                else None
            ),
            expected_journey_str_sha256=(
                str(expected_journey_str_sha).lower()
                if isinstance(expected_journey_str_sha, str) and is_hex_sha256(expected_journey_str_sha)
                else None
            ),
            fit_start_inclusive_ist=str(fit_start) if fit_start else None,
            fit_end_exclusive_ist=str(fit_end) if fit_end else None,
        )

    f1_score = _find_phase_node(payload, ("F1score", "F1_score", "f1_score"))
    f2_score = _find_phase_node(payload, ("F2score", "F2_score", "f2_score"))

    return VerifiedCohortsUpstream(
        ready_path=path.resolve(),
        ready_sha256=ready_sha,
        payload=payload,
        verified_digests=verified_digests,
        phases=phases,
        f1_score_meta=dict(f1_score) if isinstance(f1_score, Mapping) else None,
        f2_score_meta=dict(f2_score) if isinstance(f2_score, Mapping) else None,
    )


def check_c_heavy_slot_released(
    *,
    residuals_ready_path: Path | str = DEFAULT_RESIDUALS_READY_PATH,
    slot_release_path: Path | str = DEFAULT_C_SLOT_RELEASE_PATH,
    repo_root: Path = REPO_ROOT,
) -> HeavySlotStatus:
    """Check whether Stage C has signaled RESIDUALS PASS or explicitly released its heavy job slot."""
    res_path = assert_path_permitted(Path(residuals_ready_path))
    if res_path.is_file():
        res_sha = sha256_file(res_path).lower()
        try:
            payload = json.loads(res_path.read_text(encoding="utf-8"))
        except Exception as exc:
            return HeavySlotStatus(
                allowed=False,
                reason=f"RESIDUALS.ready.json exists but is unreadable: {exc}",
                source_path=res_path,
                source_sha256=res_sha,
                source_stage=None,
            )
        status = str(payload.get("status", "")).upper()
        if status == "PASS":
            # Verify any declared output hashes in RESIDUALS.ready.json before consuming its signal.
            verified: dict[str, str] = {}
            _verify_all_declared_hashes(
                payload,
                repo_root=repo_root,
                marker_dir=res_path.parent,
                verified_digests=verified,
            )
            return HeavySlotStatus(
                allowed=True,
                reason="Role C published RESIDUALS.ready.json with status=PASS and verified digests.",
                source_path=res_path.resolve(),
                source_sha256=res_sha,
                source_stage=str(payload.get("stage", "RESIDUALS")),
            )
        return HeavySlotStatus(
            allowed=False,
            reason=f"RESIDUALS.ready.json has status={status!r}, not PASS.",
            source_path=res_path.resolve(),
            source_sha256=res_sha,
            source_stage=str(payload.get("stage", "RESIDUALS")),
        )

    slot_path = assert_path_permitted(Path(slot_release_path))
    if slot_path.is_file():
        slot_sha = sha256_file(slot_path).lower()
        try:
            payload = json.loads(slot_path.read_text(encoding="utf-8"))
        except Exception as exc:
            return HeavySlotStatus(
                allowed=False,
                reason=f"Slot release marker exists but is unreadable: {exc}",
                source_path=slot_path,
                source_sha256=slot_sha,
                source_stage=None,
            )
        released = bool(
            payload.get("released") is True
            or str(payload.get("status", "")).upper() in ("RELEASED", "PASS")
        )
        if released:
            return HeavySlotStatus(
                allowed=True,
                reason="Role C explicitly released heavy job slot.",
                source_path=slot_path.resolve(),
                source_sha256=slot_sha,
                source_stage="HEAVY_SLOT_RELEASED",
            )

    return HeavySlotStatus(
        allowed=False,
        reason=(
            f"Waiting for Role C heavy job slot: neither {res_path} (status=PASS) "
            f"nor {slot_path} (released=true) is present."
        ),
        source_path=None,
        source_sha256=None,
        source_stage=None,
    )
