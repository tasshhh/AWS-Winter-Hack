"""Reproducibly compile frozen Stage 3B H4 Parquet tables into a read-only SQLite artifact.

Preserves the original frozen L1-L5 Parquet files and `manifest.json` unchanged,
validates them via the canonical `HistoricalPredictor`, writes a compact WITHOUT ROWID
SQLite database (22.7 MB raw / 7.2 MB zipped for V2.2) usable with Python's stdlib
`sqlite3` alone, and verifies 100% row, key, leading-zero, and float64 parity.

Usage (from repository root):
    backend\\.venv\\Scripts\\python backend\\scripts\\convert_h4_to_sqlite.py `
        --source-dir models\\historical\\artifacts\\v1 `
        --output backend\\dist\\h4_v1.sqlite
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import time
from typing import Any

import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = REPO_ROOT / "backend"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.engine import APPROVED_MODEL_IDENTITY
from app.h4_sqlite import CONTRACT_VERSION, KEYS, LEVELS, RELEASE_NAME, SCHEMA_FORMAT, SQLiteHistoricalPredictor
from models.historical.inference.predictor import HistoricalPredictor

_DDL: dict[str, str] = {
    "L1": (
        "CREATE TABLE L1 ("
        "train_no TEXT NOT NULL, "
        "current_station_code TEXT NOT NULL, "
        "destination_station_code TEXT NOT NULL, "
        "delay_bucket INTEGER NOT NULL, "
        "journey_count INTEGER NOT NULL, "
        "median_change REAL NOT NULL, "
        "PRIMARY KEY (train_no, current_station_code, destination_station_code, delay_bucket)"
        ") WITHOUT ROWID"
    ),
    "L2": (
        "CREATE TABLE L2 ("
        "train_no TEXT NOT NULL, "
        "current_station_code TEXT NOT NULL, "
        "destination_station_code TEXT NOT NULL, "
        "journey_count INTEGER NOT NULL, "
        "median_change REAL NOT NULL, "
        "PRIMARY KEY (train_no, current_station_code, destination_station_code)"
        ") WITHOUT ROWID"
    ),
    "L3": (
        "CREATE TABLE L3 ("
        "current_station_code TEXT NOT NULL, "
        "destination_station_code TEXT NOT NULL, "
        "delay_bucket INTEGER NOT NULL, "
        "journey_count INTEGER NOT NULL, "
        "median_change REAL NOT NULL, "
        "PRIMARY KEY (current_station_code, destination_station_code, delay_bucket)"
        ") WITHOUT ROWID"
    ),
    "L4": (
        "CREATE TABLE L4 ("
        "train_type_normalized TEXT NOT NULL, "
        "duration_bucket INTEGER NOT NULL, "
        "delay_bucket INTEGER NOT NULL, "
        "journey_count INTEGER NOT NULL, "
        "median_change REAL NOT NULL, "
        "PRIMARY KEY (train_type_normalized, duration_bucket, delay_bucket)"
        ") WITHOUT ROWID"
    ),
    "L5": (
        "CREATE TABLE L5 ("
        "duration_bucket INTEGER NOT NULL, "
        "delay_bucket INTEGER NOT NULL, "
        "journey_count INTEGER NOT NULL, "
        "median_change REAL NOT NULL, "
        "PRIMARY KEY (duration_bucket, delay_bucket)"
        ") WITHOUT ROWID"
    ),
}

_STRING_COLS = frozenset({"train_no", "train_type_normalized", "current_station_code", "destination_station_code"})
_INT_COLS = frozenset({"delay_bucket", "duration_bucket", "journey_count"})


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def convert_h4_artifacts_to_sqlite(
    source_dir: Path,
    output_path: Path,
    *,
    require_production_training_rows: bool = True,
    expected_model_identity: str | None = APPROVED_MODEL_IDENTITY,
    verify: bool = True,
) -> dict[str, Any]:
    """Validate frozen Parquet artifacts, compile SQLite DB atomically, and verify parity."""
    t0 = time.perf_counter()
    src = Path(source_dir).resolve()
    out = Path(output_path).resolve()

    # 1. Validate source artifacts strictly through canonical HistoricalPredictor
    canonical = (
        HistoricalPredictor(model_dir=src)
        if require_production_training_rows
        else HistoricalPredictor.from_fixture(model_dir=src)
    )
    if require_production_training_rows and expected_model_identity:
        if canonical.model_identity != expected_model_identity:
            raise ValueError(
                f"Source model identity mismatch: expected {expected_model_identity}, got {canonical.model_identity}"
            )

    manifest_bytes = (src / "manifest.json").read_bytes()
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    manifest_text = manifest_bytes.decode("utf-8")

    # 2. Write to staging file next to target, then replace atomically
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out.with_suffix(out.suffix + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    row_counts: dict[str, int] = {}
    con = sqlite3.connect(tmp_path)
    try:
        con.execute("PRAGMA page_size = 4096")
        con.execute("PRAGMA journal_mode = OFF")
        con.execute("PRAGMA synchronous = OFF")
        con.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL) WITHOUT ROWID")
        con.executemany(
            "INSERT INTO meta (key, value) VALUES (?, ?)",
            [
                ("schema_format", SCHEMA_FORMAT),
                ("contract_version", CONTRACT_VERSION),
                ("release", RELEASE_NAME),
                ("manifest_sha256", manifest_sha),
                ("manifest_json", manifest_text),
            ],
        )

        for level in LEVELS:
            con.execute(_DDL[level])
            cols = [*KEYS[level], "journey_count", "median_change"]
            df = pq.read_table(src / f"{level}.parquet", columns=cols).to_pandas()
            # Sort deterministically by primary key before inserting so SQLite output is reproducible
            df = df.sort_values(list(KEYS[level]), kind="mergesort").reset_index(drop=True)
            col_lists = [df[c].tolist() for c in cols]
            n_rows = len(df)
            rows = []
            for i in range(n_rows):
                rows.append(
                    tuple(
                        str(col_lists[j][i])
                        if cols[j] in _STRING_COLS
                        else (int(col_lists[j][i]) if cols[j] in _INT_COLS else float(col_lists[j][i]))
                        for j in range(len(cols))
                    )
                )
            placeholders = ",".join("?" for _ in cols)
            con.executemany(f"INSERT INTO {level} VALUES ({placeholders})", rows)
            row_counts[level] = n_rows
        con.commit()
        con.execute("VACUUM")
    finally:
        con.close()

    # 3. Verify conversion integrity before publishing
    if verify:
        _verify_sqlite_matches_parquet(src, tmp_path, require_production_training_rows)

    tmp_path.replace(out)
    elapsed_s = time.perf_counter() - t0
    return {
        "source_dir": str(src),
        "output_path": str(out),
        "model_identity": manifest_sha,
        "sqlite_sha256": _sha256_file(out),
        "size_bytes": out.stat().st_size,
        "row_counts": row_counts,
        "elapsed_s": round(elapsed_s, 3),
    }


def _verify_sqlite_matches_parquet(
    source_dir: Path,
    sqlite_path: Path,
    require_production_training_rows: bool,
) -> None:
    predictor = (
        SQLiteHistoricalPredictor(sqlite_path)
        if require_production_training_rows
        else SQLiteHistoricalPredictor.from_fixture(sqlite_path)
    )
    try:
        con = sqlite3.connect(f"file:{sqlite_path.as_posix()}?mode=ro", uri=True)
        try:
            for level in LEVELS:
                cols = [*KEYS[level], "journey_count", "median_change"]
                df = pq.read_table(source_dir / f"{level}.parquet", columns=cols).to_pandas()
                k_len = len(KEYS[level])
                sql_rows = con.execute(f"SELECT {', '.join(cols)} FROM {level}").fetchall()
                if len(sql_rows) != len(df):
                    raise ValueError(f"{level}: row count mismatch (parquet={len(df)}, sqlite={len(sql_rows)})")
                sql_map = {r[:k_len]: (r[k_len], r[k_len + 1]) for r in sql_rows}
                col_lists = [df[c].tolist() for c in cols]
                for i in range(len(df)):
                    key = tuple(
                        str(col_lists[j][i]) if cols[j] in _STRING_COLS else int(col_lists[j][i])
                        for j in range(k_len)
                    )
                    stat = sql_map.get(key)
                    if stat is None:
                        raise ValueError(f"{level}: missing key in SQLite: {key!r}")
                    if int(stat[0]) != int(col_lists[k_len][i]) or float(stat[1]) != float(col_lists[k_len + 1][i]):
                        raise ValueError(f"{level}: stat mismatch for key {key!r}")
        finally:
            con.close()
    finally:
        predictor.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert frozen H4 Parquet artifacts into read-only SQLite.")
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=REPO_ROOT / "models" / "historical" / "artifacts" / "v1",
        help="Directory containing frozen L1-L5.parquet and manifest.json.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination SQLite file path (e.g. backend/dist/h4_v1.sqlite).",
    )
    parser.add_argument(
        "--fixture-mode",
        action="store_true",
        help="Allow synthetic test fixtures (skips 3,108,366 row-count and production identity gates).",
    )
    parser.add_argument("--no-verify", action="store_true", help="Skip full row-by-row post-conversion verification.")
    args = parser.parse_args()

    result = convert_h4_artifacts_to_sqlite(
        source_dir=args.source_dir,
        output_path=args.output,
        require_production_training_rows=not args.fixture_mode,
        expected_model_identity=None if args.fixture_mode else APPROVED_MODEL_IDENTITY,
        verify=not args.no_verify,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
