"""Synthetic fixture tests for Agent 2 (H5-v1 training)."""

from __future__ import annotations

import datetime as dt
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from models.weather.h5.training.contract import (
    CONFIG_NAMES,
    CONTRACT_VERSION,
    DELAY_EDGES,
    DURATION_EDGES,
    KEYS,
    LEVELS_ORDER,
    RELEASE_NAME,
    bucket_array,
    canonical_json_bytes,
    sha256_file,
    weather_table_relpath,
)
from models.weather.h5.training.fit import fit_fixture
from models.weather.h5.training.validation import (
    H5TrainingValidationError,
    validate_published_artifacts_dir,
)


def _make_h4_fixture(
    h4_dir: Path,
    rows: list[dict[str, Any]],
    *,
    corrupt_level_median: str | None = None,
) -> tuple[str, dict[str, str]]:
    """Build a valid synthetic frozen H4 directory matching the synthetic train rows."""
    h4_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(":memory:")
    try:
        table = pa.table(
            {
                "sample_id": pa.array([r["sample_id"] for r in rows], type=pa.int64()),
                "journey_id": pa.array([r["journey_id"] for r in rows], type=pa.string()),
                "train_no": pa.array([r["train_no"] for r in rows], type=pa.string()),
                "train_type_normalized": pa.array([r["train_type_normalized"] for r in rows], type=pa.string()),
                "current_station_code": pa.array([r["current_station_code"] for r in rows], type=pa.string()),
                "destination_station_code": pa.array([r["destination_station_code"] for r in rows], type=pa.string()),
                "delay_bucket": pa.array([r["delay_bucket"] for r in rows], type=pa.int8()),
                "duration_bucket": pa.array([r["duration_bucket"] for r in rows], type=pa.int8()),
                "r": pa.array([r["r"] for r in rows], type=pa.float64()),
            }
        )
        con.register("src", table)

        files_meta: dict[str, Any] = {}
        table_shas: dict[str, str] = {}
        for level in LEVELS_ORDER:
            keys = KEYS[level]
            select_keys = ", ".join(f'"{c}"' for c in keys)
            order_cols = ", ".join(f'"{c}" ASC' for c in keys)
            offset = 5.0 if corrupt_level_median == level else 0.0
            dest = h4_dir / f"{level}.parquet"
            con.execute(
                f"""
                COPY (
                    SELECT
                        {select_keys},
                        CAST(COUNT(*) AS BIGINT) AS sample_count,
                        CAST(COUNT(DISTINCT journey_id) AS BIGINT) AS journey_count,
                        CAST(quantile_cont(r, 0.50) + {offset} AS DOUBLE) AS median_change,
                        CAST(avg(r) AS DOUBLE) AS mean_change,
                        CAST(quantile_cont(r, 0.25) AS DOUBLE) AS q25,
                        CAST(quantile_cont(r, 0.75) AS DOUBLE) AS q75
                    FROM src
                    GROUP BY {select_keys}
                    ORDER BY {order_cols}
                ) TO '{dest.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
                """
            )
            n_rows = int(pq.ParquetFile(dest).metadata.num_rows)
            sha = sha256_file(dest)
            table_shas[level] = sha
            files_meta[level] = {"path": f"{level}.parquet", "rows": n_rows, "sha256": sha}
    finally:
        con.close()

    manifest = {
        "contract_version": "3B-v1",
        "release": RELEASE_NAME,
        "split": "train",
        "training_rows": len(rows),
        "distinct_journeys": len({r["journey_id"] for r in rows}),
        "keys": {lvl: list(KEYS[lvl]) for lvl in LEVELS_ORDER},
        "delay_edges": list(DELAY_EDGES),
        "duration_edges": list(DURATION_EDGES),
        "files": files_meta,
    }
    mpath = h4_dir / "manifest.json"
    mpath.write_bytes(canonical_json_bytes(manifest))
    return sha256_file(mpath), table_shas


def _write_inputs_fixture(
    inputs_dir: Path,
    partitions: list[list[dict[str, Any]]],
    h4_manifest_sha256: str,
    *,
    label_partitions_override: list[list[dict[str, Any]]] | None = None,
    status: str = "complete",
    data_id: str = "synthetic_data_id_001",
    run_id: str = "h5_v1_synth",
) -> str:
    """Write a complete synthetic Agent 1 inputs directory with multiple partitions."""
    feat_dir = inputs_dir / "train" / "features"
    lbl_dir = inputs_dir / "train" / "labels"
    feat_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    tz_ist = dt.timezone(dt.timedelta(hours=5, minutes=30))
    files_list: list[dict[str, Any]] = []

    for idx, part_rows in enumerate(partitions):
        fname = f"part-{idx:03d}.parquet"
        f_path = feat_dir / fname
        f_table = pa.table(
            {
                "sample_id": pa.array([r["sample_id"] for r in part_rows], type=pa.int64()),
                "journey_id": pa.array([r["journey_id"] for r in part_rows], type=pa.string()),
                "train_no": pa.array([r["train_no"] for r in part_rows], type=pa.string()),
                "train_type_normalized": pa.array([r["train_type_normalized"] for r in part_rows], type=pa.string()),
                "current_station_code": pa.array([r["current_station_code"] for r in part_rows], type=pa.string()),
                "destination_station_code": pa.array([r["destination_station_code"] for r in part_rows], type=pa.string()),
                "current_zone": pa.array([r["current_zone"] for r in part_rows], type=pa.string()),
                "destination_zone": pa.array([r["destination_zone"] for r in part_rows], type=pa.string()),
                "current_delay_min": pa.array([r["current_delay_min"] for r in part_rows], type=pa.float64()),
                "scheduled_segment_duration_min": pa.array([r["scheduled_segment_duration_min"] for r in part_rows], type=pa.float64()),
                "delay_bucket": pa.array([r["delay_bucket"] for r in part_rows], type=pa.int8()),
                "duration_bucket": pa.array([r["duration_bucket"] for r in part_rows], type=pa.int8()),
                "prediction_timestamp_ist": pa.array(
                    [dt.datetime(r["journey_date"].year, r["journey_date"].month, r["journey_date"].day, 6, 0, tzinfo=tz_ist) for r in part_rows],
                    type=pa.timestamp("us", tz="Asia/Kolkata"),
                ),
                "journey_date": pa.array([r["journey_date"] for r in part_rows], type=pa.date32()),
                "fog_a": pa.array([r["fog_a"] for r in part_rows], type=pa.int8()),
                "fog_b": pa.array([r["fog_b"] for r in part_rows], type=pa.int8()),
                "route_weather_coverage": pa.array([r["route_weather_coverage"] for r in part_rows], type=pa.float64()),
            }
        )
        pq.write_table(f_table, f_path, compression="zstd")
        files_list.append(
            {
                "path": f"train/features/{fname}",
                "bytes": int(f_path.stat().st_size),
                "sha256": sha256_file(f_path),
                "rows": len(part_rows),
            }
        )

    lbl_parts = label_partitions_override if label_partitions_override is not None else partitions
    for idx, part_rows in enumerate(lbl_parts):
        fname = f"part-{idx:03d}.parquet"
        l_path = lbl_dir / fname
        # Reverse order intentionally in labels to verify join by sample_id (never row order).
        reversed_rows = list(reversed(part_rows))
        l_table = pa.table(
            {
                "sample_id": pa.array([r["sample_id"] for r in reversed_rows], type=pa.int64()),
                "target_delay_change_min": pa.array([r["r"] for r in reversed_rows], type=pa.float64()),
            }
        )
        pq.write_table(l_table, l_path, compression="zstd")
        files_list.append(
            {
                "path": f"train/labels/{fname}",
                "bytes": int(l_path.stat().st_size),
                "sha256": sha256_file(l_path),
                "rows": len(reversed_rows),
            }
        )

    manifest = {
        "status": status,
        "contract": CONTRACT_VERSION,
        "release": RELEASE_NAME,
        "run_id": run_id,
        "stage": "inputs",
        "data_id": data_id,
        "h4_manifest_sha256": h4_manifest_sha256,
        "upstream": {},
        "files": files_list,
        "config": {},
        "provenance": {},
        "versions": {},
        "utc_times": {},
        "resources": {},
    }
    mpath = inputs_dir / "manifest.json"
    mpath.write_bytes(canonical_json_bytes(manifest))
    return sha256_file(mpath)


def _row(
    sample_id: int,
    journey_id: str,
    train_no: str,
    train_type: str,
    curr_stn: str,
    dest_stn: str,
    d_min: float,
    dur_min: float,
    j_date: dt.date,
    fog_a: int | None,
    fog_b: int | None,
    cov: float | None,
    r: float,
) -> dict[str, Any]:
    db = int(bucket_array(np.array([d_min]), DELAY_EDGES)[0])
    durb = int(bucket_array(np.array([dur_min]), DURATION_EDGES)[0])
    return {
        "sample_id": sample_id,
        "journey_id": journey_id,
        "train_no": train_no,
        "train_type_normalized": train_type,
        "current_station_code": curr_stn,
        "destination_station_code": dest_stn,
        "current_zone": "NR",
        "destination_zone": "NCR",
        "current_delay_min": float(d_min),
        "scheduled_segment_duration_min": float(dur_min),
        "delay_bucket": db,
        "duration_bucket": durb,
        "journey_date": j_date,
        "fog_a": fog_a,
        "fog_b": fog_b,
        "route_weather_coverage": cov,
        "r": float(r),
    }


def _build_rich_synthetic_partitions() -> list[list[dict[str, Any]]]:
    """Construct two partitions exercising every mathematical & contract edge case."""
    d1 = dt.date(2025, 12, 1)
    d2 = dt.date(2025, 12, 2)
    d3 = dt.date(2025, 12, 3)

    # Group 1: train "01234" (leading zero preserved!), NDLS -> CNB, delay_bucket=2 (15..30), dur_bucket=2 (60..120)
    # Odd count for fog_a=1 across 3 journeys & 2 dates, with repeated journey_id J1 (two rows from J1 -> unweighted median across pairs!).
    # Values for fog_a=1: [10.0, 20.0, 50.0, 100.0, 110.0] -> odd N=5 -> exact median = 50.0; sample_count=5, journey_count=4 (J1,J2,J3,J4), date_count=2 (d1,d2)
    # Values for fog_a=0: [-10.0, 0.0, 4.0, 16.0] -> even N=4 -> exact continuous median = (0.0 + 4.0)/2 = 2.0; 3 journeys (J5,J6,J7), 3 dates (d1,d2,d3)
    # Also includes J1 appearing in fog_b=1 AND fog_b=2 -> tests journey non-additivity (sum nw > parent n)!
    p0 = [
        _row(101, "J1", "01234", "SF", "NDLS", "CNB", 20.0, 90.0, d1, 1, 1, 1.0, 10.0),
        _row(102, "J1", "01234", "SF", "NDLS", "CNB", 25.0, 90.0, d1, 1, 2, 0.5, 20.0),
        _row(103, "J2", "01234", "SF", "NDLS", "CNB", 15.0, 90.0, d1, 1, 2, 1.0, 50.0),
        _row(104, "J5", "01234", "SF", "NDLS", "CNB", 18.0, 90.0, d1, 0, 0, 1.0, -10.0),
        _row(105, "J6", "01234", "SF", "NDLS", "CNB", 22.0, 90.0, d2, 0, 0, 0.75, 0.0),
        # Unknown weather row (fog_a=None, fog_b=None, cov=0.0): must stay in ordinary H4 parity but excluded from weather tables!
        _row(106, "J8", "01234", "SF", "NDLS", "CNB", 20.0, 90.0, d3, None, None, 0.0, 5.0),
        # Direction reversal: CNB -> NDLS (distinct directional key from NDLS -> CNB!)
        # Small group nw=1 and nw=2 retained in tables!
        _row(107, "J9", "01234", "SF", "CNB", "NDLS", 20.0, 90.0, d1, 1, 1, 0.5, 33.0),
        _row(108, "J10", "01234", "SF", "CNB", "NDLS", -5.0, 20.0, d2, 0, None, None, -4.0),
    ]
    # Second partition holds remaining rows of the exact same groups to prove multi-partition exact aggregation (no median-of-medians).
    p1 = [
        _row(201, "J3", "01234", "SF", "NDLS", "CNB", 29.0, 90.0, d2, 1, 2, 1.0, 100.0),
        _row(202, "J4", "01234", "SF", "NDLS", "CNB", 16.0, 90.0, d2, 1, 1, 0.6, 110.0),
        _row(203, "J7", "01234", "SF", "NDLS", "CNB", 21.0, 90.0, d3, 0, 0, 1.0, 4.0),
        _row(204, "J7", "01234", "SF", "NDLS", "CNB", 24.0, 90.0, d3, 0, 0, 1.0, 16.0),
        # Second journey for CNB -> NDLS fog_a=1 so nw=2 (small group retained & flagged)
        _row(205, "J11", "01234", "SF", "CNB", "NDLS", 22.0, 90.0, d2, 1, 1, 1.0, 47.0),
    ]
    return [p0, p1]


class TestH5Training(unittest.TestCase):
    def test_end_to_end_exact_medians_counts_direction_unknown_weather_and_reuse(self) -> None:
        partitions = _build_rich_synthetic_partitions()
        all_rows = [r for p in partitions for r in p]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h4_dir = root / "h4"
            inputs_dir = root / "inputs"
            output_dir = root / "artifacts"

            h4_sha, _ = _make_h4_fixture(h4_dir, all_rows)
            inputs_sha = _write_inputs_fixture(inputs_dir, partitions, h4_sha)

            res = fit_fixture(inputs_dir, h4_dir, output_dir, memory_limit="512MB", threads=2)
            self.assertFalse(res.reused_existing)
            self.assertEqual(res.manifest["status"], "complete")
            self.assertEqual(res.manifest["upstream"]["inputs"], inputs_sha)
            self.assertEqual(res.manifest["h4_manifest_sha256"], h4_sha)
            self.assertNotIn("manifest.json", [f["path"] for f in res.manifest["files"]])

            # All 5 H4 parity checks passed.
            for lvl in LEVELS_ORDER:
                self.assertTrue(res.h4_parity[lvl]["passed"])

            # Verify L1W for H5-A:
            # 1) NDLS -> CNB, delay_bucket=2, fog_a=1: odd N=5 ([10,20,50,100,110]) -> median=50.0, sc=5, jc=4, dc=2
            # 2) NDLS -> CNB, delay_bucket=2, fog_a=0: even N=4 ([-10,0,4,16]) -> median=2.0, sc=4, jc=3, dc=3
            # 3) CNB -> NDLS (direction reversal!), delay_bucket=2, fog_a=1: N=2 ([33,47]) -> median=40.0, sc=2, jc=2, dc=2 (small group retained!)
            # 4) CNB -> NDLS, delay_bucket=0 (negative delay -5.0), fog_a=0: N=1 ([-4]) -> median=-4.0, sc=1, jc=1, dc=1 (nw=1 retained!)
            l1_a = pq.read_table(output_dir / weather_table_relpath("H5-A", "L1")).to_pandas()
            self.assertEqual(len(l1_a), 4)
            # Leading zero preserved on train_no
            self.assertTrue((l1_a["train_no"] == "01234").all())

            row_fog1 = l1_a[
                (l1_a["current_station_code"] == "NDLS")
                & (l1_a["destination_station_code"] == "CNB")
                & (l1_a["delay_bucket"] == 2)
                & (l1_a["weather_bucket"] == 1)
            ].iloc[0]
            self.assertEqual(int(row_fog1["sample_count"]), 5)
            self.assertEqual(int(row_fog1["journey_count"]), 4)
            self.assertEqual(int(row_fog1["date_count"]), 2)
            self.assertAlmostEqual(float(row_fog1["median_change"]), 50.0, places=12)

            row_fog0 = l1_a[
                (l1_a["current_station_code"] == "NDLS")
                & (l1_a["destination_station_code"] == "CNB")
                & (l1_a["delay_bucket"] == 2)
                & (l1_a["weather_bucket"] == 0)
            ].iloc[0]
            self.assertEqual(int(row_fog0["sample_count"]), 4)
            self.assertEqual(int(row_fog0["journey_count"]), 3)
            self.assertEqual(int(row_fog0["date_count"]), 3)
            self.assertAlmostEqual(float(row_fog0["median_change"]), 2.0, places=12)

            row_rev = l1_a[
                (l1_a["current_station_code"] == "CNB")
                & (l1_a["destination_station_code"] == "NDLS")
                & (l1_a["delay_bucket"] == 2)
                & (l1_a["weather_bucket"] == 1)
            ].iloc[0]
            self.assertEqual(int(row_rev["sample_count"]), 2)
            self.assertEqual(int(row_rev["journey_count"]), 2)
            self.assertAlmostEqual(float(row_rev["median_change"]), 40.0, places=12)

            # Verify unknown weather row (sample_id=106) was excluded from H5-A (12 eligible out of 13 total)
            # and both 106 & 108 were excluded from H5-B (11 eligible out of 13 total).
            self.assertEqual(int(l1_a["sample_count"].sum()), 12)
            l1_b = pq.read_table(output_dir / weather_table_relpath("H5-B", "L1")).to_pandas()
            self.assertEqual(int(l1_b["sample_count"].sum()), 11)

            # Verify non-additive journey count observed in H5-B/L1W (J1 appeared in both fog_b=1 and fog_b=2)
            self.assertGreaterEqual(
                res.table_stats["H5-B/L1W"]["consistency"]["parents_with_sum_nw_gt_eligible_parent_n"], 1
            )

            # Verify paired fog-clear association recorded for H5-A/L1W: 50.0 - 2.0 = +48.0 min
            assoc = res.table_stats["H5-A/L1W"]["paired_fog_minus_clear_associations"]["bucket_1_minus_bucket_0"]
            self.assertEqual(assoc["paired_contexts"], 1)
            self.assertAlmostEqual(assoc["median_diff_min"], 48.0, places=6)

            # Re-running against identical completed output_dir reuses verified output without overwriting.
            res2 = fit_fixture(inputs_dir, h4_dir, output_dir, memory_limit="512MB", threads=2)
            self.assertTrue(res2.reused_existing)
            self.assertEqual(res2.manifest_sha256, res.manifest_sha256)

            # End-to-end validator passes on published directory.
            validate_published_artifacts_dir(output_dir, fixture_mode=True)

    def test_mismatched_labels_fail_closed(self) -> None:
        partitions = _build_rich_synthetic_partitions()
        all_rows = [r for p in partitions for r in p]
        bad_labels = [partitions[0][:-1], partitions[1]]  # drop one label row

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h4_sha, _ = _make_h4_fixture(root / "h4", all_rows)
            _write_inputs_fixture(
                root / "inputs",
                partitions,
                h4_sha,
                label_partitions_override=bad_labels,
            )
            with self.assertRaises(H5TrainingValidationError):
                fit_fixture(root / "inputs", root / "h4", root / "out")
            self.assertFalse((root / "out").exists())

    def test_incomplete_upstream_manifest_fails_closed(self) -> None:
        partitions = _build_rich_synthetic_partitions()
        all_rows = [r for p in partitions for r in p]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h4_sha, _ = _make_h4_fixture(root / "h4", all_rows)
            _write_inputs_fixture(root / "inputs", partitions, h4_sha, status="in_progress")
            with self.assertRaises(H5TrainingValidationError):
                fit_fixture(root / "inputs", root / "h4", root / "out")

    def test_h4_parity_disagreement_withholds_outputs(self) -> None:
        partitions = _build_rich_synthetic_partitions()
        all_rows = [r for p in partitions for r in p]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h4_sha, _ = _make_h4_fixture(root / "h4", all_rows, corrupt_level_median="L3")
            _write_inputs_fixture(root / "inputs", partitions, h4_sha)
            with self.assertRaises(H5TrainingValidationError):
                fit_fixture(root / "inputs", root / "h4", root / "out")
            self.assertFalse((root / "out").exists())

    def test_overwrite_and_partial_output_safeguards(self) -> None:
        partitions = _build_rich_synthetic_partitions()
        all_rows = [r for p in partitions for r in p]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h4_sha, _ = _make_h4_fixture(root / "h4", all_rows)
            _write_inputs_fixture(root / "inputs", partitions, h4_sha, data_id="data_a")

            # Partial / stray file in output_dir must fail closed with FileExistsError.
            partial_dir = root / "partial_out"
            partial_dir.mkdir()
            (partial_dir / "partial.tmp").write_text("leftover", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                fit_fixture(root / "inputs", root / "h4", partial_dir)

            # Completed output from data_a must NOT be overwritten when inputs change to data_b.
            out_dir = root / "out"
            fit_fixture(root / "inputs", root / "h4", out_dir)
            _write_inputs_fixture(root / "inputs_b", partitions, h4_sha, data_id="data_b")
            with self.assertRaises(FileExistsError):
                fit_fixture(root / "inputs_b", root / "h4", out_dir)

    def test_invalid_fog_b_without_positive_coverage_fails_closed(self) -> None:
        partitions = _build_rich_synthetic_partitions()
        # Inject invalid row: fog_b=1 with coverage=0.0
        bad_partitions = [list(partitions[0]), list(partitions[1])]
        bad_row = dict(bad_partitions[0][0])
        bad_row["route_weather_coverage"] = 0.0
        bad_partitions[0][0] = bad_row
        all_rows = [r for p in bad_partitions for r in p]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h4_sha, _ = _make_h4_fixture(root / "h4", all_rows)
            _write_inputs_fixture(root / "inputs", bad_partitions, h4_sha)
            with self.assertRaises(H5TrainingValidationError):
                fit_fixture(root / "inputs", root / "h4", root / "out")

    def test_fixture_mode_refuses_production_artifact_path(self) -> None:
        partitions = _build_rich_synthetic_partitions()
        all_rows = [r for p in partitions for r in p]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h4_sha, _ = _make_h4_fixture(root / "h4", all_rows)
            _write_inputs_fixture(root / "inputs", partitions, h4_sha)
            prod_path = (
                Path(__file__).resolve().parents[3] / "local" / "artifacts" / "h5_v1_test_forbidden"
            )
            with self.assertRaises(H5TrainingValidationError):
                fit_fixture(root / "inputs", root / "h4", prod_path)

    def test_blank_key_string_and_cli_entrypoint(self) -> None:
        from models.weather.h5.training.fit import main as cli_main

        partitions = _build_rich_synthetic_partitions()
        bad_partitions = [list(partitions[0]), list(partitions[1])]
        bad_row = dict(bad_partitions[0][0])
        bad_row["train_no"] = "   "
        bad_partitions[0][0] = bad_row
        all_bad = [r for p in bad_partitions for r in p]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h4_bad_sha, _ = _make_h4_fixture(root / "h4_bad", all_bad)
            _write_inputs_fixture(root / "inputs_bad", bad_partitions, h4_bad_sha)
            with self.assertRaises(H5TrainingValidationError):
                fit_fixture(root / "inputs_bad", root / "h4_bad", root / "out_bad")

            all_ok = [r for p in partitions for r in p]
            h4_ok_sha, _ = _make_h4_fixture(root / "h4_ok", all_ok)
            _write_inputs_fixture(root / "inputs_ok", partitions, h4_ok_sha)
            rc = cli_main(
                [
                    "--inputs-dir",
                    str(root / "inputs_ok"),
                    "--h4-dir",
                    str(root / "h4_ok"),
                    "--output-dir",
                    str(root / "out_cli"),
                    "--memory-limit",
                    "512MB",
                    "--threads",
                    "2",
                    "--fixture-mode",
                ]
            )
            self.assertEqual(rc, 0)
            validate_published_artifacts_dir(root / "out_cli", fixture_mode=True)


if __name__ == "__main__":
    unittest.main()
