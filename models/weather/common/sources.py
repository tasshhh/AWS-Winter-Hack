"""Read-only source resolution, cryptographic verification, and immutability checks for H5 input preparation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from .contract import (
    EXPECTED_H4_MANIFEST_SHA256,
    EXPECTED_STAGE3C_DATA_ID,
    H5_LEVELS,
    SHA256_RE,
    InputContractError,
    assert_not_forbidden_path,
    canonical_json_bytes,
    sha256_bytes,
    sha256_file,
)

WEATHER_RELEASE_NAME = "weather_v2_forecasts_20261219"

WEATHER_METADATA_FILES: tuple[str, ...] = (
    "feature_contract_v2.json",
    "validation_report.json",
    "forecast_build_summary.json",
    "route_build_summary.json",
    "station_crosswalk_v22.csv",
    "cell_registry_v2.csv",
    "collection_report.json",
    "station_store_summary.json",
)


@dataclass(frozen=True)
class FileDigest:
    path: str
    rel_path: str
    bytes: int
    sha256: str


@dataclass
class ResolvedSources:
    repo_root: Path
    v22_root: Path
    h4_dir: Path
    weather_root: Path
    weather_metadata_refs: list[Path]
    stage3c_audit_path: Path | None
    data_id: str
    data_id_binding_mode: str
    permitted_inventory_sha256: str
    h4_manifest_sha256: str
    h4_manifest: dict[str, Any]
    train_context_files: list[Path]
    validation_context_files: list[Path]
    train_target_files: list[Path]
    forecast_feature_files: dict[str, list[Path]]
    route_feature_files: dict[str, list[Path]]
    forecast_audit_files: dict[str, list[Path]]
    route_audit_files: dict[str, list[Path]]
    station_crosswalk_path: Path | None
    column_policy: dict[str, Any]
    weather_metadata_digests: dict[str, FileDigest]
    source_snapshot: dict[str, tuple[int, str]] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _list_parquet_files(folder: Path, *, label: str) -> list[Path]:
    assert_not_forbidden_path(folder)
    if not folder.is_dir():
        raise InputContractError(f"Required directory missing ({label}): {folder}")
    files = sorted(folder.glob("*.parquet"))
    if not files:
        raise InputContractError(f"No Parquet files found in {label}: {folder}")
    for f in files:
        assert_not_forbidden_path(f)
    return files


def _record_file(
    path: Path,
    base: Path,
    snapshot: dict[str, tuple[int, str]],
) -> FileDigest:
    assert_not_forbidden_path(path)
    resolved = path.resolve()
    if not resolved.is_file():
        raise InputContractError(f"Required source file missing: {resolved}")
    size = resolved.stat().st_size
    digest = sha256_file(resolved)
    snapshot[str(resolved)] = (size, digest)
    try:
        rel = resolved.relative_to(base.resolve()).as_posix()
    except ValueError:
        rel = resolved.name
    return FileDigest(path=str(resolved), rel_path=rel, bytes=size, sha256=digest)


def _canonical_compact_sha256(obj: Mapping[str, Any]) -> str:
    return sha256_bytes(canonical_json_bytes(obj, pretty=False))


def verify_h4_artifacts(
    h4_dir: Path,
    *,
    expected_manifest_sha256: str | None = EXPECTED_H4_MANIFEST_SHA256,
    snapshot: dict[str, tuple[int, str]],
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Verify frozen H4 manifest.json and L1..L5.parquet digests."""
    h4_dir = Path(h4_dir).resolve()
    manifest_path = h4_dir / "manifest.json"
    if not manifest_path.is_file():
        raise InputContractError(f"H4 manifest not found: {manifest_path}")

    raw = manifest_path.read_bytes()
    actual_manifest_sha = sha256_bytes(raw)
    snapshot[str(manifest_path)] = (len(raw), actual_manifest_sha)

    if expected_manifest_sha256 is not None and actual_manifest_sha != expected_manifest_sha256:
        raise InputContractError(
            f"H4 manifest SHA-256 mismatch at {manifest_path}: "
            f"actual={actual_manifest_sha} != expected={expected_manifest_sha256}"
        )

    manifest = json.loads(raw.decode("utf-8"))
    files_map = manifest.get("files")
    if not isinstance(files_map, dict):
        raise InputContractError(f"H4 manifest missing 'files' dict: {manifest_path}")

    tables_diag: dict[str, Any] = {}
    for lvl in H5_LEVELS:
        entry = files_map.get(lvl)
        if not isinstance(entry, dict):
            raise InputContractError(f"H4 manifest missing level {lvl}: {manifest_path}")
        rel_path = entry.get("path")
        expected_sha = entry.get("sha256")
        if not isinstance(rel_path, str) or not isinstance(expected_sha, str) or not SHA256_RE.fullmatch(expected_sha):
            raise InputContractError(f"Malformed H4 manifest entry for {lvl}: {entry!r}")
        tbl_path = (h4_dir / rel_path).resolve()
        if not tbl_path.is_file():
            raise InputContractError(f"H4 table missing for {lvl}: {tbl_path}")
        tbl_size = tbl_path.stat().st_size
        tbl_sha = sha256_file(tbl_path)
        if tbl_sha != expected_sha:
            raise InputContractError(
                f"H4 table {lvl} SHA-256 mismatch at {tbl_path}: actual={tbl_sha} != manifest={expected_sha}"
            )
        snapshot[str(tbl_path)] = (tbl_size, tbl_sha)
        tables_diag[lvl] = {
            "path": str(tbl_path),
            "bytes": tbl_size,
            "sha256": tbl_sha,
            "manifest_rows": entry.get("rows"),
        }

    diag = {
        "h4_dir": str(h4_dir),
        "manifest_path": str(manifest_path),
        "manifest_bytes": len(raw),
        "manifest_sha256": actual_manifest_sha,
        "contract_version": manifest.get("contract_version"),
        "release": manifest.get("release"),
        "tables": tables_diag,
    }
    return actual_manifest_sha, manifest, diag


def _has_weather_parquets(root: Path) -> bool:
    out = root / "output"
    return (
        (out / "forecast_features" / "train").is_dir()
        and (out / "forecast_features" / "validation").is_dir()
        and (out / "route_features" / "train").is_dir()
        and (out / "route_features" / "validation").is_dir()
    )


def _compare_metadata_copies(root_a: Path, root_b: Path) -> dict[str, Any]:
    """Verify two weather release directories have identical metadata files; fail closed on conflict."""
    out_a = root_a / "output"
    out_b = root_b / "output"
    if not out_a.is_dir() or not out_b.is_dir():
        return {"compared": 0, "mismatches": []}
    files_a = {p.name: p for p in out_a.iterdir() if p.is_file() and p.suffix.lower() in {".json", ".csv"}}
    files_b = {p.name: p for p in out_b.iterdir() if p.is_file() and p.suffix.lower() in {".json", ".csv"}}
    shared = sorted(set(files_a) & set(files_b))
    mismatches: list[dict[str, Any]] = []
    for name in shared:
        sa = sha256_file(files_a[name])
        sb = sha256_file(files_b[name])
        if sa != sb:
            mismatches.append({"file": name, "sha_a": sa, "sha_b": sb})
    if mismatches:
        raise InputContractError(
            f"Conflicting Weather V2 copies detected between {root_a} and {root_b}: {mismatches}"
        )
    return {
        "root_a": str(root_a.resolve()),
        "root_b": str(root_b.resolve()),
        "shared_metadata_files_verified": len(shared),
        "mismatches": [],
    }


def resolve_weather_release(
    *,
    repo_root: Path,
    weather_root: Path | None = None,
    extra_roots: Sequence[Path] = (),
    snapshot: dict[str, tuple[int, str]],
) -> tuple[
    Path,
    list[Path],
    dict[str, list[Path]],
    dict[str, list[Path]],
    dict[str, list[Path]],
    dict[str, list[Path]],
    Path | None,
    dict[str, FileDigest],
    dict[str, Any],
]:
    """Resolve weather_v2_forecasts_20261219 from explicit roots and reject conflicting copies."""
    candidate_roots: list[Path] = []
    if weather_root is not None:
        candidate_roots.append(Path(weather_root).resolve())
    for rel in (
        Path("data") / "weather" / WEATHER_RELEASE_NAME,
        Path("data") / "weather" / "weather_v2" / "data" / "weather" / WEATHER_RELEASE_NAME,
    ):
        candidate_roots.append((repo_root / rel).resolve())
    for extra in extra_roots:
        candidate_roots.append(Path(extra).resolve())

    # Deduplicate while preserving order
    unique_candidates: list[Path] = []
    seen: set[str] = set()
    for c in candidate_roots:
        key = str(c).lower()
        if key not in seen:
            seen.add(key)
            unique_candidates.append(c)

    existing = [c for c in unique_candidates if c.is_dir()]
    materialized = [c for c in existing if _has_weather_parquets(c)]

    if not materialized:
        searched = [str(c) for c in unique_candidates]
        existing_str = [str(c) for c in existing]
        raise InputContractError(
            f"Materialized Weather V2 release ({WEATHER_RELEASE_NAME}) with output/forecast_features "
            f"and output/route_features not found. Searched explicit roots: {searched}. "
            f"Metadata-only roots present: {existing_str}. Pass --weather-root pointing to the "
            f"materialized release directory."
        )

    # Reject conflicting materialized copies if more than one exists
    if len(materialized) > 1:
        primary = materialized[0]
        for other in materialized[1:]:
            _compare_metadata_copies(primary, other)
            for sub in (
                "forecast_features/train",
                "forecast_features/validation",
                "route_features/train",
                "route_features/validation",
            ):
                fa = {p.name: p for p in sorted((primary / "output" / sub).glob("*.parquet"))}
                fb = {p.name: p for p in sorted((other / "output" / sub).glob("*.parquet"))}
                if set(fa.keys()) != set(fb.keys()):
                    raise InputContractError(
                        f"Conflicting materialized Weather V2 copies ({primary} vs {other}) in {sub}"
                    )
                for name in sorted(fa):
                    if sha256_file(fa[name]) != sha256_file(fb[name]):
                        raise InputContractError(
                            f"Conflicting Parquet file {sub}/{name} between {primary} and {other}"
                        )

    selected = materialized[0]
    metadata_refs = [c for c in existing if c != selected]
    cross_copy_checks = [_compare_metadata_copies(selected, ref) for ref in metadata_refs]

    out_dir = selected / "output"
    forecast_files = {
        "train": _list_parquet_files(out_dir / "forecast_features" / "train", label="forecast_features/train"),
        "validation": _list_parquet_files(
            out_dir / "forecast_features" / "validation", label="forecast_features/validation"
        ),
    }
    route_files = {
        "train": _list_parquet_files(out_dir / "route_features" / "train", label="route_features/train"),
        "validation": _list_parquet_files(out_dir / "route_features" / "validation", label="route_features/validation"),
    }

    forecast_audit_files: dict[str, list[Path]] = {"train": [], "validation": []}
    route_audit_files: dict[str, list[Path]] = {"train": [], "validation": []}
    for split in ("train", "validation"):
        fa_dir = out_dir / "audit" / "forecast_audit" / split
        ra_dir = out_dir / "audit" / "route_audit" / split
        if fa_dir.is_dir():
            forecast_audit_files[split] = _list_parquet_files(fa_dir, label=f"audit/forecast_audit/{split}")
        if ra_dir.is_dir():
            route_audit_files[split] = _list_parquet_files(ra_dir, label=f"audit/route_audit/{split}")

    metadata_digests: dict[str, FileDigest] = {}
    for name in WEATHER_METADATA_FILES:
        p = out_dir / name
        if p.is_file():
            metadata_digests[name] = _record_file(p, selected, snapshot)

    crosswalk_path = out_dir / "station_crosswalk_v22.csv"
    if not crosswalk_path.is_file():
        crosswalk_path = None

    # Record hashes of all consumed weather parquets
    parquet_digests: dict[str, dict[str, dict[str, Any]]] = {}
    for group_name, mapping in (
        ("forecast_features", forecast_files),
        ("route_features", route_files),
        ("audit/forecast_audit", forecast_audit_files),
        ("audit/route_audit", route_audit_files),
    ):
        parquet_digests[group_name] = {}
        for split, paths in mapping.items():
            parquet_digests[group_name][split] = {}
            for p in paths:
                fd = _record_file(p, selected, snapshot)
                parquet_digests[group_name][split][p.name] = {
                    "bytes": fd.bytes,
                    "sha256": fd.sha256,
                }

    weather_diag = {
        "selected_root": str(selected),
        "searched_roots": [str(c) for c in unique_candidates],
        "metadata_reference_roots": [str(r) for r in metadata_refs],
        "cross_copy_metadata_checks": cross_copy_checks,
        "metadata_files": {
            k: {"path": v.path, "bytes": v.bytes, "sha256": v.sha256}
            for k, v in metadata_digests.items()
        },
        "audit_tables_present": {
            "forecast_audit_train": len(forecast_audit_files["train"]),
            "forecast_audit_validation": len(forecast_audit_files["validation"]),
            "route_audit_train": len(route_audit_files["train"]),
            "route_audit_validation": len(route_audit_files["validation"]),
        },
        "parquet_inventory_digests": parquet_digests,
        "weather_inventory_sha256": _canonical_compact_sha256(
            {
                "release_name": WEATHER_RELEASE_NAME,
                "metadata": {k: v.sha256 for k, v in metadata_digests.items()},
                "parquets": {
                    g: {s: {fn: info["sha256"] for fn, info in files.items()} for s, files in splits.items()}
                    for g, splits in parquet_digests.items()
                },
            }
        ),
    }
    return (
        selected,
        metadata_refs,
        forecast_files,
        route_files,
        forecast_audit_files,
        route_audit_files,
        crosswalk_path,
        metadata_digests,
        weather_diag,
    )


def resolve_and_verify_sources(
    *,
    repo_root: Path,
    v22_root: Path | None = None,
    stage3c_audit_path: Path | None = None,
    h4_dir: Path | None = None,
    weather_root: Path | None = None,
    weather_extra_roots: Sequence[Path] = (),
    expected_data_id: str | None = EXPECTED_STAGE3C_DATA_ID,
    expected_h4_manifest_sha256: str | None = EXPECTED_H4_MANIFEST_SHA256,
    require_stage3c_audit: bool = True,
) -> ResolvedSources:
    """Resolve and cryptographically audit all permitted input-preparation frozen sources.

    Strictly avoids listing, globbing, reading, or hashing test/, boundary_quarantine/,
    or V2.2/Release/targets/validation/.
    """
    repo_root = Path(repo_root).resolve()
    v22_root = (Path(v22_root) if v22_root is not None else repo_root / "V2.2" / "Release").resolve()
    h4_dir = (
        Path(h4_dir) if h4_dir is not None else repo_root / "models" / "historical" / "artifacts" / "v1"
    ).resolve()
    if stage3c_audit_path is None:
        candidate_audit = repo_root / "models" / "gradient_boosting" / "local" / "inputs" / "audit.json"
        stage3c_audit_path = candidate_audit if candidate_audit.is_file() else None
    else:
        stage3c_audit_path = Path(stage3c_audit_path).resolve()

    assert_not_forbidden_path(v22_root)
    snapshot: dict[str, tuple[int, str]] = {}

    # 1. Verify permitted V2.2/Release inventory (NEVER touching targets/validation, test, or boundary_quarantine)
    policy_path = v22_root / "column_policy.json"
    policy_digest = _record_file(policy_path, v22_root, snapshot)
    column_policy = json.loads(policy_path.read_text(encoding="utf-8"))

    feature_selector_path = v22_root / "code" / "features.py"
    feature_selector_digest = (
        _record_file(feature_selector_path, v22_root, snapshot) if feature_selector_path.is_file() else None
    )

    train_ctx_files = _list_parquet_files(v22_root / "context" / "train", label="context/train")
    val_ctx_files = _list_parquet_files(v22_root / "context" / "validation", label="context/validation")
    train_tgt_files = _list_parquet_files(v22_root / "targets" / "train", label="targets/train")

    if [p.name for p in train_ctx_files] != [p.name for p in train_tgt_files]:
        raise InputContractError(
            f"Partition filename mismatch between context/train and targets/train: "
            f"{[p.name for p in train_ctx_files]} != {[p.name for p in train_tgt_files]}"
        )

    permitted_inv: dict[str, Any] = {
        "contract_version": "H5-v1-permitted-inputs",
        "release": "V2.2",
        "policy": {"path": "column_policy.json", "sha256": policy_digest.sha256},
        "splits": {
            "train": {
                "context": {},
                "targets": {},
            },
            "validation": {
                "context": {},
            },
        },
    }
    if feature_selector_digest is not None:
        permitted_inv["feature_selector"] = {
            "path": "code/features.py",
            "sha256": feature_selector_digest.sha256,
        }

    for p in train_ctx_files:
        fd = _record_file(p, v22_root, snapshot)
        permitted_inv["splits"]["train"]["context"][f"context/train/{p.name}"] = fd.sha256
    for p in train_tgt_files:
        fd = _record_file(p, v22_root, snapshot)
        permitted_inv["splits"]["train"]["targets"][f"targets/train/{p.name}"] = fd.sha256
    for p in val_ctx_files:
        fd = _record_file(p, v22_root, snapshot)
        permitted_inv["splits"]["validation"]["context"][f"context/validation/{p.name}"] = fd.sha256

    permitted_inventory_sha256 = _canonical_compact_sha256(permitted_inv)

    # 2. Verify binding against Stage 3C audit.json (never claiming identity based on counts!)
    stage3c_diag: dict[str, Any]
    if stage3c_audit_path is not None and stage3c_audit_path.is_file():
        audit_fd = _record_file(stage3c_audit_path, repo_root, snapshot)
        audit_obj = json.loads(stage3c_audit_path.read_text(encoding="utf-8"))
        audit_data_id = audit_obj.get("data_id")
        audit_inv = audit_obj.get("inventory")
        if not isinstance(audit_data_id, str) or not SHA256_RE.fullmatch(audit_data_id):
            raise InputContractError(f"Invalid data_id in Stage 3C audit {stage3c_audit_path}: {audit_data_id!r}")
        if not isinstance(audit_inv, dict):
            raise InputContractError(f"Missing inventory dict in Stage 3C audit {stage3c_audit_path}")
        recomputed_3c_id = _canonical_compact_sha256(audit_inv)
        if recomputed_3c_id != audit_data_id:
            raise InputContractError(
                f"Corrupt/stale Stage 3C audit {stage3c_audit_path}: "
                f"recomputed sha256(inventory)={recomputed_3c_id} != stored data_id={audit_data_id}"
            )
        if expected_data_id is not None and audit_data_id != expected_data_id:
            raise InputContractError(
                f"Stage 3C audit data_id mismatch: actual={audit_data_id} != expected={expected_data_id}"
            )

        # Verify EVERY permitted V2.2 file matches Stage 3C inventory byte-for-byte
        mismatches: list[str] = []
        exp_policy_sha = audit_inv.get("policy", {}).get("sha256")
        if exp_policy_sha != policy_digest.sha256:
            mismatches.append(f"column_policy.json: actual={policy_digest.sha256} != 3C={exp_policy_sha}")
        if feature_selector_digest is not None:
            exp_fs_sha = audit_inv.get("feature_selector", {}).get("sha256")
            if exp_fs_sha != feature_selector_digest.sha256:
                mismatches.append(f"code/features.py: actual={feature_selector_digest.sha256} != 3C={exp_fs_sha}")

        for split, kind in (("train", "context"), ("train", "targets"), ("validation", "context")):
            act_map = permitted_inv["splits"][split][kind]
            exp_map = audit_inv.get("splits", {}).get(split, {}).get(kind)
            if not isinstance(exp_map, dict):
                mismatches.append(f"Stage 3C audit missing splits.{split}.{kind}")
                continue
            if set(act_map.keys()) != set(exp_map.keys()):
                mismatches.append(
                    f"File list mismatch in {kind}/{split}: "
                    f"extra={sorted(set(act_map) - set(exp_map))}, missing={sorted(set(exp_map) - set(act_map))}"
                )
            for rel, act_sha in act_map.items():
                if exp_map.get(rel) != act_sha:
                    mismatches.append(f"{rel}: actual={act_sha} != 3C={exp_map.get(rel)}")
        if mismatches:
            raise InputContractError(
                f"Permitted V2.2 files do not match Stage 3C audit inventory ({len(mismatches)} mismatches): "
                f"{mismatches[:5]}"
            )

        data_id = audit_data_id
        data_id_binding_mode = "verified_permitted_files_against_stage3c_audit_json"
        stage3c_diag = {
            "audit_path": str(stage3c_audit_path),
            "audit_bytes": audit_fd.bytes,
            "audit_sha256": audit_fd.sha256,
            "data_id": data_id,
            "recomputed_from_inventory": recomputed_3c_id,
            "permitted_files_verified_count": (
                1
                + (1 if feature_selector_digest is not None else 0)
                + len(train_ctx_files)
                + len(train_tgt_files)
                + len(val_ctx_files)
            ),
            "validation_targets_untouched_by_agent1": True,
            "binding_note": (
                "All permitted Agent 1 V2.2 files (column_policy.json, code/features.py, "
                "context/train, targets/train, context/validation) matched Stage 3C audit.json "
                "SHA-256 digests 100%, and canonical sha256(audit.inventory) matched data_id. "
                "targets/validation was never listed, read, or hashed by Agent 1 (exclusive to Agent 4)."
            ),
        }
    else:
        if require_stage3c_audit:
            raise InputContractError(
                f"Required Stage 3C audit.json not found at {stage3c_audit_path}. "
                f"Cannot verify binding to expected data_id={expected_data_id}."
            )
        data_id = permitted_inventory_sha256
        data_id_binding_mode = "permitted_subset_inventory_sha256_synthetic_or_unbound"
        stage3c_diag = {
            "audit_path": None,
            "data_id": data_id,
            "permitted_inventory_sha256": permitted_inventory_sha256,
            "validation_targets_untouched_by_agent1": True,
        }

    # 3. Verify frozen H4 manifest and L1..L5 tables
    h4_manifest_sha256, h4_manifest, h4_diag = verify_h4_artifacts(
        h4_dir,
        expected_manifest_sha256=expected_h4_manifest_sha256,
        snapshot=snapshot,
    )

    # 4. Resolve and verify Weather V2 release
    (
        selected_weather_root,
        weather_metadata_refs,
        forecast_files,
        route_files,
        forecast_audit_files,
        route_audit_files,
        crosswalk_path,
        weather_metadata_digests,
        weather_diag,
    ) = resolve_weather_release(
        repo_root=repo_root,
        weather_root=weather_root,
        extra_roots=weather_extra_roots,
        snapshot=snapshot,
    )

    return ResolvedSources(
        repo_root=repo_root,
        v22_root=v22_root,
        h4_dir=h4_dir,
        weather_root=selected_weather_root,
        weather_metadata_refs=weather_metadata_refs,
        stage3c_audit_path=stage3c_audit_path,
        data_id=data_id,
        data_id_binding_mode=data_id_binding_mode,
        permitted_inventory_sha256=permitted_inventory_sha256,
        h4_manifest_sha256=h4_manifest_sha256,
        h4_manifest=h4_manifest,
        train_context_files=train_ctx_files,
        validation_context_files=val_ctx_files,
        train_target_files=train_tgt_files,
        forecast_feature_files=forecast_files,
        route_feature_files=route_files,
        forecast_audit_files=forecast_audit_files,
        route_audit_files=route_audit_files,
        station_crosswalk_path=crosswalk_path,
        column_policy=column_policy,
        weather_metadata_digests=weather_metadata_digests,
        source_snapshot=snapshot,
        diagnostics={
            "v22_root": str(v22_root),
            "permitted_inventory_sha256": permitted_inventory_sha256,
            "stage3c_binding": stage3c_diag,
            "h4": h4_diag,
            "weather_v2": weather_diag,
        },
    )


def verify_source_immutability(snapshot: Mapping[str, tuple[int, str]]) -> dict[str, Any]:
    """Re-hash every recorded source file and fail closed if any source changed during execution."""
    changed: list[dict[str, Any]] = []
    for path_str, (expected_bytes, expected_sha) in snapshot.items():
        p = Path(path_str)
        if not p.is_file():
            changed.append({"path": path_str, "reason": "missing"})
            continue
        act_bytes = p.stat().st_size
        act_sha = sha256_file(p)
        if act_bytes != expected_bytes or act_sha != expected_sha:
            changed.append(
                {
                    "path": path_str,
                    "expected_bytes": expected_bytes,
                    "actual_bytes": act_bytes,
                    "expected_sha256": expected_sha,
                    "actual_sha256": act_sha,
                }
            )
    if changed:
        raise InputContractError(
            f"Source immutability violation! {len(changed)} source files changed during run: {changed[:5]}"
        )
    return {
        "files_reverified": len(snapshot),
        "violations": 0,
        "immutable": True,
    }
