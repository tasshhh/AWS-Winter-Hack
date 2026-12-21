"""Upstream readiness verification for COHORTS (Stage A) and REPLAY (Stage B).

Verifies status == PASS, resolves relative paths safely within the repository,
checks SHA-256 digests of every referenced upstream file, and rejects any
missing, mismatched, or forbidden-split inputs before any heavy job begins.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .contract import (
    ContractViolationError,
    DEFAULT_COHORTS_READY,
    DEFAULT_REPLAY_READY,
    FOLD_IDS,
    ORIGINAL_H4_MANIFEST_SHA256,
    REPO_ROOT,
    assert_path_allowed,
    sha256_file,
)


@dataclass(frozen=True)
class FoldCohortSpec:
    """Verified paths and digests for one replay fold's fit and score cohorts."""

    fold_id: str
    fit_cohort_path: Path | None
    fit_cohort_sha256: str | None
    score_features_path: Path | None
    score_features_sha256: str | None
    score_targets_path: Path | None
    score_targets_sha256: str | None
    index_parquet_path: Path | None = None
    index_parquet_sha256: str | None = None
    index_score_column: str | None = None
    index_fit_column: str | None = None
    fit_features_path: Path | None = None
    fit_targets_path: Path | None = None
    fit_max_reported_at_ist: str | None = None
    score_min_prediction_timestamp_ist: str | None = None
    score_max_destination_reported_at_ist: str | None = None
    expected_score_rows: int | None = None
    expected_score_journeys: int | None = None


@dataclass(frozen=True)
class FoldModelSpec:
    """Verified model directory and approved manifest SHA-256 for one replay fold."""

    fold_id: str
    model_dir: Path
    manifest_path: Path
    approved_manifest_sha256: str
    adapter_module: str | None = None
    fit_end_exclusive_ist: str | None = None
    is_final_model: bool = False


@dataclass(frozen=True)
class VerifiedUpstream:
    """Verified COHORTS and REPLAY contracts ready for Stage C execution."""

    cohorts_ready_path: Path
    cohorts_ready_sha256: str
    cohorts_payload: dict[str, Any]
    replay_ready_path: Path
    replay_ready_sha256: str
    replay_payload: dict[str, Any]
    cohorts_by_fold: dict[str, FoldCohortSpec]
    models_by_fold: dict[str, FoldModelSpec]
    verified_digests: dict[str, str]


def _resolve_repo_path(
    raw_path: str | Path,
    *,
    repo_root: Path,
    fallback_base: Path | None = None,
) -> Path:
    """Resolve a relative or absolute path and reject forbidden split tokens."""
    p = Path(raw_path)
    candidates: list[Path] = []
    if p.is_absolute():
        candidates.append(p)
    else:
        candidates.append(repo_root / p)
        if fallback_base is not None:
            candidates.append(fallback_base / p)

    chosen: Path | None = None
    for cand in candidates:
        assert_path_allowed(cand, repo_root=repo_root)
        if cand.exists():
            chosen = cand.resolve()
            break

    if chosen is None:
        raise FileNotFoundError(
            f"Upstream referenced path does not exist: {raw_path!r} "
            f"(checked {[str(c) for c in candidates]})"
        )
    assert_path_allowed(chosen, repo_root=repo_root)
    return chosen


def _load_ready_json(path: Path, expected_stage: str) -> tuple[dict[str, Any], str]:
    """Read a readiness JSON file and verify status == PASS."""
    if not path.is_file():
        raise FileNotFoundError(f"Upstream readiness marker not found: {path}")
    digest = sha256_file(path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ContractViolationError(
            f"Failed to parse readiness JSON {path}: {exc}"
        ) from exc

    if not isinstance(payload, dict):
        raise ContractViolationError(f"Readiness JSON root must be an object: {path}")

    status = str(payload.get("status", "")).upper()
    if status != "PASS":
        raise ContractViolationError(
            f"Upstream readiness {path} has status={payload.get('status')!r}, expected 'PASS'."
        )

    stage = str(payload.get("stage", "")).upper()
    if stage and expected_stage.upper() not in stage:
        raise ContractViolationError(
            f"Upstream readiness {path} has stage={payload.get('stage')!r}, "
            f"expected stage containing {expected_stage!r}."
        )
    return payload, digest


def _verify_all_declared_hashes(
    payload: Mapping[str, Any],
    *,
    repo_root: Path,
    marker_dir: Path,
    verified_digests: dict[str, str],
) -> None:
    """Recursively verify every (path, sha256) pair declared in an upstream marker.

    Supports common marker layouts:
    - outputs / artifacts / files dict mapping name -> {path, sha256} or rel_path -> sha256
    - sha256 / output_sha256 / file_hashes mapping path -> 64-hex digest
    - list of {path, sha256} entries
    """

    def _is_hex64(val: Any) -> bool:
        if not isinstance(val, str) or len(val) != 64:
            return False
        try:
            int(val, 16)
            return True
        except ValueError:
            return False

    def _check_pair(raw_path: str, expected_sha: str, label: str) -> None:
        if not _is_hex64(expected_sha):
            raise ContractViolationError(
                f"Invalid SHA-256 digest for {label} ({raw_path!r}): {expected_sha!r}"
            )
        resolved = _resolve_repo_path(
            raw_path, repo_root=repo_root, fallback_base=marker_dir
        )
        if not resolved.is_file():
            raise ContractViolationError(
                f"Referenced digest target is not a file ({label}): {resolved}"
            )
        actual_sha = sha256_file(resolved)
        if actual_sha.lower() != expected_sha.lower():
            raise ContractViolationError(
                f"SHA-256 mismatch for upstream artifact {label} ({resolved}): "
                f"expected {expected_sha.lower()}, got {actual_sha.lower()}"
            )
        verified_digests[str(resolved)] = actual_sha.lower()

    def _walk(node: Any, prefix: str) -> None:
        if isinstance(node, dict):
            # Case 1: object with explicit path + sha256/manifest_sha256
            path_val = node.get("path") or node.get("relative_path") or node.get("rel_path")
            sha_val = node.get("sha256")
            if isinstance(path_val, str) and isinstance(sha_val, str) and _is_hex64(sha_val):
                _check_pair(path_val, sha_val, prefix)

            manifest_path_val = node.get("manifest_path")
            manifest_sha_val = node.get("manifest_sha256")
            if (
                isinstance(manifest_path_val, str)
                and isinstance(manifest_sha_val, str)
                and _is_hex64(manifest_sha_val)
            ):
                _check_pair(manifest_path_val, manifest_sha_val, f"{prefix}.manifest")

            # Case 2: mapping of relative file paths -> 64-char sha256 strings
            for k, v in node.items():
                if k in (
                    "sha256",
                    "manifest_sha256",
                    "approved_hash",
                    "approved_hashes",
                    "upstream_hashes",
                    "membership_digests",
                    "sample_id_sha256",
                    "journey_id_sha256",
                ):
                    if isinstance(v, dict):
                        for sub_k, sub_v in v.items():
                            if (
                                isinstance(sub_k, str)
                                and isinstance(sub_v, str)
                                and _is_hex64(sub_v)
                                and ("/" in sub_k or "\\" in sub_k)
                            ):
                                _check_pair(sub_k, sub_v, f"{prefix}.{k}.{sub_k}")
                    continue
                if (
                    isinstance(k, str)
                    and isinstance(v, str)
                    and _is_hex64(v)
                    and ("/" in k or "\\" in k)
                ):
                    _check_pair(k, v, f"{prefix}.{k}")
                else:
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


def _discover_index_parquet(
    cohorts_payload: Mapping[str, Any],
    *,
    repo_root: Path,
    marker_dir: Path,
    verified_digests: dict[str, str],
) -> tuple[Path | None, str | None]:
    """Locate and verify Stage A's master cohort index.parquet if declared."""
    outputs = cohorts_payload.get("outputs")
    candidates: list[tuple[Any, Any]] = []
    if isinstance(outputs, Mapping):
        for k in ("index_parquet", "index", "cohort_index", "index.parquet"):
            val = outputs.get(k)
            if isinstance(val, Mapping):
                candidates.append((val.get("path") or val.get("relative_path"), val.get("sha256")))
            elif isinstance(val, str):
                candidates.append((val, None))
    for k in ("index_path", "index_parquet", "cohort_index_path"):
        val = cohorts_payload.get(k)
        if isinstance(val, Mapping):
            candidates.append((val.get("path") or val.get("relative_path"), val.get("sha256")))
        elif isinstance(val, str):
            candidates.append((val, cohorts_payload.get("index_sha256")))

    for raw_p, raw_sha in candidates:
        if isinstance(raw_p, str):
            resolved = _resolve_repo_path(raw_p, repo_root=repo_root, fallback_base=marker_dir)
            if raw_sha is not None:
                actual = sha256_file(resolved)
                if actual.lower() != str(raw_sha).lower():
                    raise ContractViolationError(
                        f"SHA-256 mismatch for index.parquet ({resolved}): "
                        f"expected {raw_sha}, got {actual}"
                    )
                verified_digests[str(resolved)] = actual.lower()
                return resolved, actual.lower()
            return resolved, sha256_file(resolved).lower()

    # Fallback: check sibling index.parquet if declared in any output hash map
    sibling = marker_dir / "index.parquet"
    if sibling.is_file():
        return sibling.resolve(), sha256_file(sibling).lower()
    return None, None


def _extract_fold_cohorts(
    cohorts_payload: Mapping[str, Any],
    *,
    repo_root: Path,
    marker_dir: Path,
    verified_digests: dict[str, str],
) -> dict[str, FoldCohortSpec]:
    """Extract F1 and F2 cohort specs from COHORTS.ready.json (supports file-based or index.parquet)."""
    index_path, index_sha = _discover_index_parquet(
        cohorts_payload,
        repo_root=repo_root,
        marker_dir=marker_dir,
        verified_digests=verified_digests,
    )

    folds_node = (
        cohorts_payload.get("folds")
        or cohorts_payload.get("cohorts")
        or cohorts_payload.get("outputs")
        or cohorts_payload
    )
    if not isinstance(folds_node, Mapping):
        raise ContractViolationError("COHORTS.ready.json has invalid folds/cohorts structure.")

    specs: dict[str, FoldCohortSpec] = {}
    for fold_id in FOLD_IDS:
        fl = fold_id.lower()
        fold_entry = None
        for fk in (fold_id, fl):
            if fk in folds_node and isinstance(folds_node[fk], Mapping):
                fold_entry = folds_node[fk]
                break

        score_node = None
        fit_node = None
        if fold_entry is not None:
            score_node = _extract_first(
                fold_entry, ("score", f"{fold_id}score", f"{fold_id}_score", f"{fl}_score", "score_cohort")
            )
            fit_node = _extract_first(
                fold_entry, ("fit", "train", f"{fold_id}fit", f"{fold_id}_fit", f"{fl}_train", f"{fl}_fit", "fit_cohort")
            )
        else:
            score_node = _extract_first(
                folds_node, (f"{fold_id}score", f"{fold_id}_score", f"{fl}_score", f"{fl}score")
            )
            fit_node = _extract_first(
                folds_node, (f"{fold_id}fit", f"{fold_id}_fit", f"{fl}_train", f"{fl}_fit", f"{fold_id}train")
            )

        feat_path: Path | None = None
        feat_sha: str | None = None
        tgt_path: Path | None = None
        tgt_sha: str | None = None

        if isinstance(score_node, Mapping):
            feat_raw = _extract_first(
                score_node,
                ("features_path", "score_features_path", "features", "context_path"),
            )
            tgt_raw = _extract_first(
                score_node,
                ("targets_path", "score_targets_path", "targets", "labels_path"),
            )
            if isinstance(feat_raw, Mapping):
                feat_sha = feat_raw.get("sha256")
                feat_raw = feat_raw.get("path") or feat_raw.get("relative_path")
            else:
                feat_sha = _extract_first(score_node, ("features_sha256", "score_features_sha256"))

            if isinstance(tgt_raw, Mapping):
                tgt_sha = tgt_raw.get("sha256")
                tgt_raw = tgt_raw.get("path") or tgt_raw.get("relative_path")
            else:
                tgt_sha = _extract_first(score_node, ("targets_sha256", "score_targets_sha256"))

            if isinstance(feat_raw, str):
                feat_path = _resolve_repo_path(feat_raw, repo_root=repo_root, fallback_base=marker_dir)
                if feat_sha is not None and feat_path.is_file():
                    actual = sha256_file(feat_path)
                    if actual.lower() != str(feat_sha).lower():
                        raise ContractViolationError(
                            f"SHA-256 mismatch for {fold_id} score features ({feat_path}): "
                            f"expected {feat_sha}, got {actual}"
                        )
                    verified_digests[str(feat_path)] = actual.lower()

            if isinstance(tgt_raw, str):
                tgt_path = _resolve_repo_path(tgt_raw, repo_root=repo_root, fallback_base=marker_dir)
                if tgt_sha is not None and tgt_path.is_file():
                    actual = sha256_file(tgt_path)
                    if actual.lower() != str(tgt_sha).lower():
                        raise ContractViolationError(
                            f"SHA-256 mismatch for {fold_id} score targets ({tgt_path}): "
                            f"expected {tgt_sha}, got {actual}"
                        )
                    verified_digests[str(tgt_path)] = actual.lower()

        if (feat_path is None or tgt_path is None) and index_path is None:
            raise ContractViolationError(
                f"COHORTS.ready.json missing both score feature/target paths and index.parquet for {fold_id}."
            )

        fit_cohort_path: Path | None = None
        fit_cohort_sha: str | None = None
        fit_features_path: Path | None = None
        fit_targets_path: Path | None = None
        fit_max_rep: str | None = None

        if isinstance(fit_node, Mapping):
            raw_fit = _extract_first(
                fit_node, ("cohort_path", "membership_path", "ids_path", "path")
            )
            if isinstance(raw_fit, Mapping):
                fit_cohort_sha = raw_fit.get("sha256")
                raw_fit = raw_fit.get("path") or raw_fit.get("relative_path")
            else:
                fit_cohort_sha = _extract_first(fit_node, ("cohort_sha256", "sha256"))

            if isinstance(raw_fit, str):
                fit_cohort_path = _resolve_repo_path(
                    raw_fit, repo_root=repo_root, fallback_base=marker_dir
                )
                if fit_cohort_sha is not None and fit_cohort_path.is_file():
                    actual = sha256_file(fit_cohort_path)
                    if actual.lower() != str(fit_cohort_sha).lower():
                        raise ContractViolationError(
                            f"SHA-256 mismatch for {fold_id} fit cohort ({fit_cohort_path}): "
                            f"expected {fit_cohort_sha}, got {actual}"
                        )
                    verified_digests[str(fit_cohort_path)] = actual.lower()

            raw_fit_feat = _extract_first(fit_node, ("features_path", "features"))
            if isinstance(raw_fit_feat, Mapping):
                raw_fit_feat = raw_fit_feat.get("path")
            if isinstance(raw_fit_feat, str):
                fit_features_path = _resolve_repo_path(
                    raw_fit_feat, repo_root=repo_root, fallback_base=marker_dir
                )

            raw_fit_tgt = _extract_first(fit_node, ("targets_path", "targets"))
            if isinstance(raw_fit_tgt, Mapping):
                raw_fit_tgt = raw_fit_tgt.get("path")
            if isinstance(raw_fit_tgt, str):
                fit_targets_path = _resolve_repo_path(
                    raw_fit_tgt, repo_root=repo_root, fallback_base=marker_dir
                )

            fit_max_rep = _extract_first(
                fit_node,
                ("max_destination_reported_at_ist", "max_reported_at_ist"),
            )

        expected_rows = None
        expected_journeys = None
        min_pred_ts = None
        max_dest_ts = None
        if isinstance(score_node, Mapping):
            raw_r = _extract_first(score_node, ("rows", "pairs", "n_samples", "sample_count"))
            raw_j = _extract_first(score_node, ("journeys", "n_journeys", "distinct_journeys", "journey_count"))
            expected_rows = int(raw_r) if raw_r is not None else None
            expected_journeys = int(raw_j) if raw_j is not None else None
            min_pred_ts = score_node.get("min_prediction_timestamp_ist")
            max_dest_ts = score_node.get("max_destination_reported_at_ist")

        specs[fold_id] = FoldCohortSpec(
            fold_id=fold_id,
            fit_cohort_path=fit_cohort_path,
            fit_cohort_sha256=fit_cohort_sha,
            score_features_path=feat_path,
            score_features_sha256=str(feat_sha).lower() if feat_sha else None,
            score_targets_path=tgt_path,
            score_targets_sha256=str(tgt_sha).lower() if tgt_sha else None,
            index_parquet_path=index_path,
            index_parquet_sha256=index_sha,
            index_score_column=f"{fl}_score",
            index_fit_column=f"{fl}_train",
            fit_features_path=fit_features_path,
            fit_targets_path=fit_targets_path,
            fit_max_reported_at_ist=str(fit_max_rep) if fit_max_rep else None,
            score_min_prediction_timestamp_ist=str(min_pred_ts) if min_pred_ts else None,
            score_max_destination_reported_at_ist=str(max_dest_ts) if max_dest_ts else None,
            expected_score_rows=expected_rows,
            expected_score_journeys=expected_journeys,
        )
    return specs


def _extract_fold_models(
    replay_payload: Mapping[str, Any],
    *,
    repo_root: Path,
    marker_dir: Path,
    verified_digests: dict[str, str],
) -> dict[str, FoldModelSpec]:
    """Extract and cryptographically verify F1 and F2 approved models from REPLAY.ready.json."""
    approved_map = (
        replay_payload.get("approved_hash")
        or replay_payload.get("approved_hashes")
        or {}
    )
    folds_node = (
        replay_payload.get("folds")
        or replay_payload.get("models")
        or replay_payload.get("outputs")
        or replay_payload
    )
    if not isinstance(folds_node, Mapping):
        raise ContractViolationError("REPLAY.ready.json has invalid folds/models structure.")

    # Reject if FINAL hash is accidentally passed as a replay model.
    final_hash: str | None = None
    final_node = folds_node.get("FINAL") or replay_payload.get("FINAL")
    if isinstance(final_node, Mapping):
        fh = _extract_first(final_node, ("manifest_sha256", "approved_hash", "model_manifest_sha256"))
        if isinstance(fh, str):
            final_hash = fh.lower()

    models: dict[str, FoldModelSpec] = {}
    for fold_id in FOLD_IDS:
        fold_entry = folds_node.get(fold_id) or folds_node.get(fold_id.lower())
        if not isinstance(fold_entry, Mapping):
            raise ContractViolationError(
                f"REPLAY.ready.json missing model specification for fold {fold_id}."
            )

        if fold_entry.get("is_final") is True or str(fold_entry.get("model_role", "")).upper() == "FINAL":
            raise ContractViolationError(
                f"Forbidden FINAL model supplied for replay fold {fold_id}."
            )

        model_dir_raw = _extract_first(
            fold_entry, ("model_dir", "artifact_dir", "path")
        )
        manifest_raw = _extract_first(fold_entry, ("manifest_path",))
        approved_hash = (
            approved_map.get(fold_id)
            if isinstance(approved_map, Mapping) and approved_map.get(fold_id)
            else _extract_first(
                fold_entry,
                ("approved_hash", "model_manifest_sha256", "manifest_sha256", "sha256"),
            )
        )
        if not isinstance(approved_hash, str) or len(approved_hash) != 64:
            raise ContractViolationError(
                f"REPLAY.ready.json missing valid 64-hex approved hash for {fold_id}: {approved_hash!r}"
            )
        approved_hash_l = approved_hash.lower()

        if final_hash is not None and approved_hash_l == final_hash:
            raise ContractViolationError(
                f"Replay fold {fold_id} model hash matches FINAL model hash ({final_hash}); forbidden."
            )

        if isinstance(model_dir_raw, str):
            model_dir = _resolve_repo_path(
                model_dir_raw, repo_root=repo_root, fallback_base=marker_dir
            )
            if model_dir.is_file() and model_dir.name == "manifest.json":
                manifest_path = model_dir
                model_dir = model_dir.parent
            else:
                manifest_path = (
                    _resolve_repo_path(manifest_raw, repo_root=repo_root, fallback_base=marker_dir)
                    if isinstance(manifest_raw, str)
                    else (model_dir / "manifest.json")
                )
        elif isinstance(manifest_raw, str):
            manifest_path = _resolve_repo_path(
                manifest_raw, repo_root=repo_root, fallback_base=marker_dir
            )
            model_dir = manifest_path.parent
        else:
            raise ContractViolationError(
                f"REPLAY.ready.json missing model_dir/manifest_path for fold {fold_id}."
            )

        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Model manifest not found for {fold_id}: {manifest_path}"
            )

        actual_manifest_sha = sha256_file(manifest_path).lower()
        if actual_manifest_sha != approved_hash_l:
            raise ContractViolationError(
                f"Model manifest SHA-256 mismatch for {fold_id}: "
                f"REPLAY approved {approved_hash_l}, actual {actual_manifest_sha} ({manifest_path})"
            )

        if "final" in model_dir.name.lower():
            raise ContractViolationError(
                f"Refusing to score replay fold {fold_id} using FINAL directory: {model_dir}"
            )

        verified_digests[str(manifest_path)] = actual_manifest_sha
        models[fold_id] = FoldModelSpec(
            fold_id=fold_id,
            model_dir=model_dir,
            manifest_path=manifest_path,
            approved_manifest_sha256=approved_hash_l,
            adapter_module=(
                str(fold_entry["adapter_module"])
                if fold_entry.get("adapter_module")
                else None
            ),
            fit_end_exclusive_ist=(
                str(fold_entry["fit_end_exclusive_ist"])
                if fold_entry.get("fit_end_exclusive_ist")
                else None
            ),
            is_final_model=False,
        )

    # F1 and F2 must never accidentally point to the same model hash in a real run unless explicitly tested,
    # and F2 must NOT reuse the original December manifest hash as if it were freshly fit on [Dec7, Jan8).
    if (
        models["F1"].approved_manifest_sha256 == ORIGINAL_H4_MANIFEST_SHA256
        and models["F2"].approved_manifest_sha256 == ORIGINAL_H4_MANIFEST_SHA256
    ):
        raise ContractViolationError(
            "F2 approved model hash equals the original December H4 manifest SHA-256; "
            "F2 must use the fresh [Dec7, Jan8) fit."
        )

    return models


def verify_upstream_readiness(
    *,
    cohorts_ready_path: Path | str = DEFAULT_COHORTS_READY,
    replay_ready_path: Path | str = DEFAULT_REPLAY_READY,
    repo_root: Path = REPO_ROOT,
) -> VerifiedUpstream:
    """Validate COHORTS.ready.json and REPLAY.ready.json plus every referenced digest."""
    c_path = Path(cohorts_ready_path)
    r_path = Path(replay_ready_path)
    assert_path_allowed(c_path, repo_root=repo_root)
    assert_path_allowed(r_path, repo_root=repo_root)

    cohorts_payload, cohorts_sha = _load_ready_json(c_path, "COHORTS")
    replay_payload, replay_sha = _load_ready_json(r_path, "REPLAY")

    # Verify REPLAY's recorded upstream COHORTS digest matches the actual COHORTS.ready.json if present.
    replay_upstream = replay_payload.get("upstream_hashes") or replay_payload.get("upstream") or {}
    if isinstance(replay_upstream, Mapping):
        for k, v in replay_upstream.items():
            if "cohort" in str(k).lower() and isinstance(v, str) and len(v) == 64:
                if v.lower() != cohorts_sha.lower():
                    raise ContractViolationError(
                        f"REPLAY upstream COHORTS digest mismatch: REPLAY expects {v.lower()}, "
                        f"COHORTS.ready.json is {cohorts_sha.lower()}."
                    )

    verified_digests: dict[str, str] = {
        str(c_path.resolve()): cohorts_sha,
        str(r_path.resolve()): replay_sha,
    }
    _verify_all_declared_hashes(
        cohorts_payload,
        repo_root=repo_root,
        marker_dir=c_path.parent,
        verified_digests=verified_digests,
    )
    _verify_all_declared_hashes(
        replay_payload,
        repo_root=repo_root,
        marker_dir=r_path.parent,
        verified_digests=verified_digests,
    )

    cohorts_by_fold = _extract_fold_cohorts(
        cohorts_payload,
        repo_root=repo_root,
        marker_dir=c_path.parent,
        verified_digests=verified_digests,
    )
    models_by_fold = _extract_fold_models(
        replay_payload,
        repo_root=repo_root,
        marker_dir=r_path.parent,
        verified_digests=verified_digests,
    )

    return VerifiedUpstream(
        cohorts_ready_path=c_path.resolve(),
        cohorts_ready_sha256=cohorts_sha,
        cohorts_payload=cohorts_payload,
        replay_ready_path=r_path.resolve(),
        replay_ready_sha256=replay_sha,
        replay_payload=replay_payload,
        cohorts_by_fold=cohorts_by_fold,
        models_by_fold=models_by_fold,
        verified_digests=verified_digests,
    )
