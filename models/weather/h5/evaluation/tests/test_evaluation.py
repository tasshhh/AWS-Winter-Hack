"""Unit and end-to-end synthetic fixture tests for Fog Mode H5-v1 Agent 4 Evaluation."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from models.weather.h5.evaluation.contract import (
    CONTRACT_VERSION,
    DELAY_EDGES,
    DURATION_EDGES,
    RELEASE_NAME,
    ContractError,
    PartialRunError,
    sha256_file,
    write_json_strict,
)
from models.weather.h5.evaluation.evaluate import run_evaluation
from models.weather.h5.evaluation.metrics import (
    classify_gain,
    compute_activation_diagnostics,
    compute_gain,
    compute_model_metrics,
    compute_paired_journey_bootstrap_batch,
    compute_per_train_and_regressions,
    encode_group_codes,
)

IST = timezone(timedelta(hours=5, minutes=30))


def _make_h4_fixture(h4_dir: Path) -> str:
    h4_dir.mkdir(parents=True, exist_ok=True)
    files_meta = {}
    for lvl in ("L1", "L2", "L3", "L4", "L5"):
        tbl = pa.table({"k": pa.array([1], type=pa.int64()), "median_change": pa.array([0.0], type=pa.float64())})
        p = h4_dir / f"{lvl}.parquet"
        pq.write_table(tbl, p)
        files_meta[lvl] = {"path": f"{lvl}.parquet", "rows": 1, "sha256": sha256_file(p)}
    manifest = {
        "contract_version": "3B-v1",
        "release": RELEASE_NAME,
        "split": "train",
        "files": files_meta,
    }
    return write_json_strict(h4_dir / "manifest.json", manifest)


def _write_synthetic_stage_fixture(
    root: Path,
    *,
    corrupt_duplicate_pred_id: bool = False,
    omit_target_id: bool = False,
    violate_fallback_parity: bool = False,
    violate_null_weather_mask: bool = False,
    include_stage3c: bool = True,
    corrupt_stage3c_parity: bool = False,
) -> dict[str, Path]:
    """Build a complete deterministic synthetic H5-v1 handoff fixture in isolated scratch."""
    h4_dir = root / "h4"
    inputs_dir = root / "inputs" / "h5_v1"
    preds_dir = root / "predictions" / "h5_v1"
    targets_dir = root / "targets" / "validation"
    output_dir = root / "evaluation" / "h5_v1"
    comp_path = root / "stage3c" / "comparison.parquet"

    h4_sha = _make_h4_fixture(h4_dir)
    (inputs_dir / "validation" / "features").mkdir(parents=True, exist_ok=True)
    (preds_dir / "validation").mkdir(parents=True, exist_ok=True)
    targets_dir.mkdir(parents=True, exist_ok=True)
    comp_path.parent.mkdir(parents=True, exist_ok=True)

    # Build 24 rows across 12 journeys and 3 trains (train "12004" has >=10 journeys to test >=10 cohort!)
    rows_feat = []
    rows_pred = []
    rows_tgt = []
    rows_comp = []

    sample_id = 100
    # Train 12004: 10 journeys (2 rows each = 20 rows) -> tests >=10 journeys cohort & focus train 12004
    # Train 12003: 2 journeys (1 row, 3 rows = 4 rows) -> unequal journey lengths & focus train 12003
    # Train 01001: 2 journeys (2 rows each = 4 rows) -> leading zero preservation
    journey_specs = (
        [("12004", f"J12004_{k:02d}", 2, k % 3) for k in range(10)]
        + [("12003", "J12003_00", 1, 0), ("12003", "J12003_01", 3, 1)]
        + [("01001", "J01001_00", 2, 2), ("01001", "J01001_01", 2, 0)]
    )

    for train_no, j_id, n_pairs, day_off in journey_specs:
        for p_idx in range(n_pairs):
            sample_id += 1
            cur_delay = float(10.0 * (p_idx + 1) + (120.0 if day_off == 2 else 0.0))
            dur = float(60.0 if p_idx % 2 == 0 else 300.0)
            d_bkt = int(np.searchsorted(np.asarray(DELAY_EDGES, dtype=np.float64), cur_delay, side="right"))
            u_bkt = int(np.searchsorted(np.asarray(DURATION_EDGES, dtype=np.float64), dur, side="right"))
            ts = datetime(2026, 1, 1 + day_off, 5 if p_idx == 0 else 14, 30, tzinfo=IST)

            # Vary weather states including missing, zero, partial, heavy
            if train_no == "01001" and p_idx == 1:
                fog_a_val = None
                fog_b_val = None
                cov_val = None
                mask_a_val = 0
                mask_b_val = 0
            elif day_off == 0:
                fog_a_val = 1
                fog_b_val = 2
                cov_val = 1.0
                mask_a_val = 17  # L5 + L1
                mask_b_val = 3   # L5 + L4
            elif day_off == 1:
                fog_a_val = 0
                fog_b_val = 1
                cov_val = 0.5
                mask_a_val = 1   # L5 active (we'll keep one active-unchanged case)
                mask_b_val = 1
            else:
                fog_a_val = 1
                fog_b_val = None
                cov_val = 0.0
                mask_a_val = 1
                mask_b_val = 0

            actual_delay = cur_delay + 20.0
            m0_val = cur_delay
            # Make H4 beat M0 on 12004 and 01001, but worse than M0 on 12003 (to test recovery vs M0!)
            if train_no == "12003":
                h4_val = cur_delay - 10.0  # |e_H4| = 30 vs |e_M0| = 20 -> H4 worse than M0
                h5_a_val = cur_delay + 15.0 if mask_a_val > 0 else h4_val  # |e_A| = 5 -> recovers vs M0!
                h5_b_val = h4_val if mask_b_val == 0 else cur_delay + 10.0
            else:
                h4_val = cur_delay + 14.0  # |e_H4| = 6 vs |e_M0| = 20
                if mask_a_val == 0:
                    h5_a_val = h4_val
                elif day_off == 1 and p_idx == 0:
                    h5_a_val = h4_val  # active mask > 0, numerically unchanged!
                else:
                    h5_a_val = cur_delay + 16.0  # |e_A| = 4 -> better than H4
                if mask_b_val == 0:
                    h5_b_val = h4_val
                else:
                    h5_b_val = cur_delay + 15.0  # |e_B| = 5

            g1_val = cur_delay + 18.0

            rows_feat.append(
                {
                    "sample_id": sample_id,
                    "journey_id": j_id,
                    "train_no": train_no,
                    "train_type_normalized": "SHATABDI" if train_no.startswith("12") else "EXPRESS",
                    "current_station_code": "NDLS",
                    "destination_station_code": "CNB",
                    "current_zone": "NR",
                    "destination_zone": "NCR",
                    "current_delay_min": cur_delay,
                    "scheduled_segment_duration_min": dur,
                    "delay_bucket": d_bkt,
                    "duration_bucket": u_bkt,
                    "prediction_timestamp_ist": ts,
                    "journey_date": date(2026, 1, 1 + day_off),
                    "fog_a": fog_a_val,
                    "fog_b": fog_b_val,
                    "route_weather_coverage": cov_val,
                }
            )
            rows_pred.append(
                {
                    "sample_id": sample_id,
                    "m0": m0_val,
                    "h4": h4_val,
                    "h5_a": h5_a_val,
                    "h5_b": h5_b_val,
                    "mask_a": mask_a_val,
                    "mask_b": mask_b_val,
                    "l1_support": 0 if train_no == "01001" else 12,
                }
            )
            rows_tgt.append(
                {
                    "sample_id": sample_id,
                    "target_arrival_delay_min": actual_delay,
                    "target_delay_change_min": actual_delay - cur_delay,
                }
            )
            rows_comp.append(
                {
                    "sample_id": sample_id,
                    "journey_id": sample_id,
                    "train_no": train_no,
                    "actual_delay_min": actual_delay + (5.0 if corrupt_stage3c_parity else 0.0),
                    "M0_predicted_delay_min": m0_val,
                    "H4_s1_k10_predicted_delay_min": h4_val,
                    "g1_v1": g1_val,
                    "g4_v1": g1_val,
                }
            )

    if violate_fallback_parity:
        # Perturb a row with mask_a == 0
        for r in rows_pred:
            if r["mask_a"] == 0:
                r["h5_a"] = r["h4"] + 0.25
                break
    if violate_null_weather_mask:
        for rf, rp in zip(rows_feat, rows_pred):
            if rf["fog_a"] is None:
                rp["mask_a"] = 1
                break
    if corrupt_duplicate_pred_id:
        rows_pred[-1]["sample_id"] = rows_pred[0]["sample_id"]
    if omit_target_id:
        rows_tgt.pop()

    # Deliberately reverse prediction row order to prove join is strictly by sample_id, not row order
    rows_pred_shuffled = list(reversed(rows_pred))

    feat_schema = pa.schema(
        [
            ("sample_id", pa.int64()),
            ("journey_id", pa.string()),
            ("train_no", pa.string()),
            ("train_type_normalized", pa.string()),
            ("current_station_code", pa.string()),
            ("destination_station_code", pa.string()),
            ("current_zone", pa.string()),
            ("destination_zone", pa.string()),
            ("current_delay_min", pa.float64()),
            ("scheduled_segment_duration_min", pa.float64()),
            ("delay_bucket", pa.int8()),
            ("duration_bucket", pa.int8()),
            ("prediction_timestamp_ist", pa.timestamp("us", tz="Asia/Kolkata")),
            ("journey_date", pa.date32()),
            ("fog_a", pa.int8()),
            ("fog_b", pa.int8()),
            ("route_weather_coverage", pa.float64()),
        ]
    )
    pred_schema = pa.schema(
        [
            ("sample_id", pa.int64()),
            ("m0", pa.float64()),
            ("h4", pa.float64()),
            ("h5_a", pa.float64()),
            ("h5_b", pa.float64()),
            ("mask_a", pa.uint8()),
            ("mask_b", pa.uint8()),
            ("l1_support", pa.int64()),
        ]
    )

    feat_part = inputs_dir / "validation" / "features" / "part-000.parquet"
    pq.write_table(pa.Table.from_pylist(rows_feat, schema=feat_schema), feat_part)
    pred_part = preds_dir / "validation" / "part-000.parquet"
    pq.write_table(pa.Table.from_pylist(rows_pred_shuffled, schema=pred_schema), pred_part)
    tgt_part = targets_dir / "000.parquet"
    pq.write_table(pa.Table.from_pylist(rows_tgt), tgt_part)

    if include_stage3c:
        pq.write_table(pa.Table.from_pylist(rows_comp), comp_path)

    data_id = "synthetic_data_id_0123456789abcdef"
    inputs_manifest = {
        "status": "complete",
        "contract": CONTRACT_VERSION,
        "release": RELEASE_NAME,
        "run_id": "h5_v1",
        "stage": "inputs",
        "data_id": data_id,
        "h4_manifest_sha256": h4_sha,
        "upstream": {},
        "files": [
            {
                "path": "validation/features/part-000.parquet",
                "bytes": feat_part.stat().st_size,
                "sha256": sha256_file(feat_part),
                "rows": len(rows_feat),
            }
        ],
    }
    in_sha = write_json_strict(inputs_dir / "manifest.json", inputs_manifest)

    preds_manifest = {
        "status": "complete",
        "contract": CONTRACT_VERSION,
        "release": RELEASE_NAME,
        "run_id": "h5_v1",
        "stage": "predictions",
        "data_id": data_id,
        "h4_manifest_sha256": h4_sha,
        "upstream": {"inputs": in_sha},
        "files": [
            {
                "path": "validation/part-000.parquet",
                "bytes": pred_part.stat().st_size,
                "sha256": sha256_file(pred_part),
                "rows": len(rows_pred_shuffled),
            }
        ],
    }
    write_json_strict(preds_dir / "manifest.json", preds_manifest)

    return {
        "h4_dir": h4_dir,
        "inputs_dir": inputs_dir,
        "predictions_dir": preds_dir,
        "targets_dir": targets_dir,
        "output_dir": output_dir,
        "comparison_path": comp_path if include_stage3c else None,
    }


class TestH5EvaluationMetrics(unittest.TestCase):
    def test_hand_computed_metrics_quantiles_and_unequal_journeys(self) -> None:
        # 5 rows across 2 journeys (lengths 1 and 4) and 2 trains (lengths 3 and 2)
        # actual - pred = [0, 10, -20, 40, 70] -> abs = [0, 10, 20, 40, 70]
        actual = np.array([10.0, 20.0, 10.0, 50.0, 100.0])
        pred = np.array([10.0, 10.0, 30.0, 10.0, 30.0])
        j_ids = np.array(["J1", "J2", "J2", "J2", "J2"], dtype=object)
        t_nos = np.array(["T1", "T1", "T1", "T2", "T2"], dtype=object)

        j_codes, _, j_cnt = encode_group_codes(j_ids)
        t_codes, _, t_cnt = encode_group_codes(t_nos)
        m = compute_model_metrics(actual, pred, j_codes, j_cnt, t_codes, t_cnt)

        self.assertAlmostEqual(m["pair_mae"], 28.0, places=12)
        # J1 mean abs = 0.0; J2 mean abs = (10+20+40+70)/4 = 35.0 -> journey_mae = 17.5
        self.assertAlmostEqual(m["journey_mae"], 17.5, places=12)
        # T1 mean abs = (0+10+20)/3 = 10.0; T2 mean abs = (40+70)/2 = 55.0 -> train_mae = 32.5
        self.assertAlmostEqual(m["train_mae"], 32.5, places=12)
        self.assertAlmostEqual(m["bias"], 20.0, places=12)  # (0+10-20+40+70)/5
        self.assertAlmostEqual(m["rmse"], np.sqrt((0 + 100 + 400 + 1600 + 4900) / 5.0), places=12)

        # Linear interpolation quantiles on sorted [0, 10, 20, 40, 70] (index = 4 * p)
        self.assertAlmostEqual(m["p50_ae"], 20.0, places=12)
        self.assertAlmostEqual(m["p90_ae"], 40.0 + 0.6 * (70.0 - 40.0), places=12)  # 58.0
        self.assertAlmostEqual(m["p95_ae"], 40.0 + 0.8 * (70.0 - 40.0), places=12)  # 64.0
        self.assertAlmostEqual(m["p99_ae"], 40.0 + 0.96 * (70.0 - 40.0), places=12)  # 68.8

        # Shares within 5/10/15/30 min & underpred >15/30/60 min
        self.assertAlmostEqual(m["within_5_min"], 1.0 / 5.0, places=12)
        self.assertAlmostEqual(m["within_10_min"], 2.0 / 5.0, places=12)
        self.assertAlmostEqual(m["within_15_min"], 2.0 / 5.0, places=12)
        self.assertAlmostEqual(m["within_30_min"], 3.0 / 5.0, places=12)
        self.assertAlmostEqual(m["underpred_gt_15_min"], 2.0 / 5.0, places=12)  # 40, 70
        self.assertAlmostEqual(m["underpred_gt_30_min"], 2.0 / 5.0, places=12)  # 40, 70
        self.assertAlmostEqual(m["underpred_gt_60_min"], 1.0 / 5.0, places=12)  # 70

        g_min, g_sec, g_pct = compute_gain(20.0, 19.5)
        self.assertAlmostEqual(g_min, 0.5, places=12)
        self.assertAlmostEqual(g_sec, 30.0, places=12)
        self.assertAlmostEqual(g_pct, 2.5, places=12)

    def test_tie_tolerance_1e8(self) -> None:
        self.assertEqual(classify_gain(0.0), "tied")
        self.assertEqual(classify_gain(9e-9), "tied")
        self.assertEqual(classify_gain(-9e-9), "tied")
        self.assertEqual(classify_gain(2e-8), "improved")
        self.assertEqual(classify_gain(-2e-8), "worse")

    def test_deterministic_bootstrap_common_draws_and_unequal_journeys(self) -> None:
        actual = np.array([10.0, 10.0, 10.0, 10.0, 10.0])
        h4 = np.array([0.0, 0.0, 0.0, 0.0, 0.0])     # ae = 10 everywhere
        h5_a = np.array([2.0, 6.0, 6.0, 6.0, 6.0])   # delta vs h4: J1=[2], J2=[6,6,6,6]
        h5_b = np.array([4.0, 2.0, 2.0, 2.0, 2.0])   # delta vs h4: J1=[4], J2=[2,2,2,2]
        j_ids = np.array(["J1", "J2", "J2", "J2", "J2"], dtype=object)

        comps = [("H5-A", "H4", h5_a, h4), ("H5-B", "H4", h5_b, h4), ("H5-A", "H5-B", h5_a, h5_b)]
        r1 = compute_paired_journey_bootstrap_batch(actual, comps, j_ids, n_replicates=200, seed=42)
        r2 = compute_paired_journey_bootstrap_batch(actual, comps, j_ids, n_replicates=200, seed=42)
        self.assertEqual(r1, r2)

        # Unequal journey lengths: point pair gain vs point journey gain differ
        # H5-A vs H4: pair gain = (2 + 24)/5 = 5.2; journey gain = (2 + 6)/2 = 4.0
        self.assertAlmostEqual(r1[0]["pair_gain_min"], 5.2, places=12)
        self.assertAlmostEqual(r1[0]["journey_gain_min"], 4.0, places=12)
        # Common draws identity: point_gain(A vs B) == point_gain(A vs H4) - point_gain(B vs H4)
        self.assertAlmostEqual(
            r1[2]["pair_gain_min"], r1[0]["pair_gain_min"] - r1[1]["pair_gain_min"], places=12
        )
        self.assertAlmostEqual(
            r1[2]["journey_gain_min"], r1[0]["journey_gain_min"] - r1[1]["journey_gain_min"], places=12
        )

    def test_cohort_recovery_and_unchanged_fallbacks(self) -> None:
        # 3 trains: T_REC (H4 worse than M0, H5-A recovers), T_NEWLOSS (H4 better than M0, H5-A becomes worse), T_TIE (exact tie)
        actual = np.array([20.0, 20.0, 20.0])
        m0 = np.array([10.0, 0.0, 10.0])       # ae_M0 = [10, 20, 10]
        h4 = np.array([5.0, 15.0, 12.0])       # ae_H4 = [15 (worse), 5 (better), 8 (better)]
        h5_a = np.array([15.0, -5.0, 12.0])    # ae_A  = [5 (recovered vs M0), 25 (new loss vs M0), 8 (tie)]
        h5_b = np.array([5.0, 15.0, 12.0])     # identical to H4
        mask_a = np.array([1, 1, 1], dtype=np.uint8)  # T_TIE is active but unchanged!
        mask_b = np.array([0, 0, 0], dtype=np.uint8)  # all fallback
        fog_a = pd.Series([1, 0, 1], dtype="Int8")
        fog_b = pd.Series([pd.NA, pd.NA, pd.NA], dtype="Int8")
        trains = np.array(["T_REC", "T_NEWLOSS", "T_TIE"], dtype=object)
        journeys = np.array(["J1", "J2", "J3"], dtype=object)
        dates = np.array(["2026-01-01", "2026-01-01", "2026-01-01"], dtype=object)

        _, _, reg_sum = compute_per_train_and_regressions(
            actual=actual,
            m0=m0,
            h4=h4,
            h5_a=h5_a,
            h5_b=h5_b,
            mask_a=mask_a,
            mask_b=mask_b,
            fog_a=fog_a,
            fog_b=fog_b,
            train_nos=trains,
            journey_ids=journeys,
            pred_dates=dates,
        )
        s_a = reg_sum["H5-A_vs_H4"]["all_services"]
        self.assertEqual(s_a["improved_services"], 1)
        self.assertEqual(s_a["tied_services"], 1)
        self.assertEqual(s_a["worse_services"], 1)
        self.assertEqual(s_a["h4_worse_than_m0"], 1)
        self.assertEqual(s_a["cand_worse_than_m0"], 1)
        self.assertEqual(s_a["recoveries_vs_m0"], 1)
        self.assertEqual(s_a["new_losses_vs_m0"], 1)

        _, act_sum = compute_activation_diagnostics(
            actual=actual,
            h4=h4,
            h5_a=h5_a,
            h5_b=h5_b,
            mask_a=mask_a,
            mask_b=mask_b,
            fog_a=fog_a,
            fog_b=fog_b,
        )
        self.assertEqual(act_sum["H5-A"]["active_mask_gt_0_pairs"], 3)
        self.assertEqual(act_sum["H5-A"]["active_changed_pairs"], 2)
        self.assertEqual(act_sum["H5-A"]["active_unchanged_pairs"], 1)
        self.assertEqual(act_sum["H5-B"]["fallback_mask_0_pairs"], 3)
        self.assertEqual(act_sum["H5-B"]["fallback_parity_violations"], 0)


class TestH5EvaluationPipeline(unittest.TestCase):
    def test_end_to_end_synthetic_and_reuse_and_partial_protection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _write_synthetic_stage_fixture(root, include_stage3c=True)
            res = run_evaluation(
                inputs_dir=fx["inputs_dir"],
                predictions_dir=fx["predictions_dir"],
                targets_dir=fx["targets_dir"],
                h4_dir=fx["h4_dir"],
                output_dir=fx["output_dir"],
                stage3c_comparison_path=fx["comparison_path"],
                mode="fixture",
                replicates=100,
                seed=42,
            )
            self.assertFalse(res["reused"])
            out = fx["output_dir"]

            expected_files = [
                "input_audit.json",
                "leaderboard.csv",
                "subgroup_metrics.csv",
                "per_train.csv",
                "regressions.csv",
                "activation.csv",
                "intervals.csv",
                "daily_sensitivity.csv",
                "report.md",
                "summary.json",
                "manifest.json",
            ]
            for name in expected_files:
                self.assertTrue((out / name).is_file(), f"Missing deliverable {name}")

            # Verify manifest structure and absence of self-digest
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "complete")
            self.assertEqual(manifest["contract"], CONTRACT_VERSION)
            self.assertEqual(manifest["stage"], "evaluation")
            self.assertNotIn("manifest.json", [f["path"] for f in manifest["files"]])

            # Verify summary reconciliation & E1 inclusion
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["reconciliation"]["all_reconciliations_passed"])
            self.assertTrue(summary["stage3c_e1"]["included"])
            self.assertIn("E1", summary["leaderboard"])

            # Verify leading zeroes preserved in per_train.csv
            pt = pd.read_csv(out / "per_train.csv", dtype={"train_no": str})
            self.assertIn("01001", set(pt["train_no"]))

            # Verify compact review ZIP has no raw rows, parquet files, or binaries
            zip_path = Path(res["review_zip"]["zip_path"])
            self.assertTrue(zip_path.is_file())
            with zipfile.ZipFile(zip_path, "r") as zf:
                names = set(zf.namelist())
                self.assertIn("report.md", names)
                self.assertIn("manifest.json", names)
                self.assertIn("SHA256SUMS.txt", names)
                for member in names:
                    self.assertFalse(member.endswith(".parquet"))
                    self.assertFalse(member.endswith(".png"))

            # Identical re-run should reuse without overwriting
            res2 = run_evaluation(
                inputs_dir=fx["inputs_dir"],
                predictions_dir=fx["predictions_dir"],
                targets_dir=fx["targets_dir"],
                h4_dir=fx["h4_dir"],
                output_dir=fx["output_dir"],
                stage3c_comparison_path=fx["comparison_path"],
                mode="fixture",
                replicates=100,
                seed=42,
            )
            self.assertTrue(res2["reused"])
            self.assertEqual(res2["manifest_sha256"], res["manifest_sha256"])

            # Different config against existing complete dir must fail closed (never overwrite)
            with self.assertRaises(PartialRunError):
                run_evaluation(
                    inputs_dir=fx["inputs_dir"],
                    predictions_dir=fx["predictions_dir"],
                    targets_dir=fx["targets_dir"],
                    h4_dir=fx["h4_dir"],
                    output_dir=fx["output_dir"],
                    stage3c_comparison_path=fx["comparison_path"],
                    mode="fixture",
                    replicates=200,
                    seed=42,
                )

            # Corrupting a published file must fail closed on reuse check
            (out / "report.md").write_text("tampered", encoding="utf-8")
            with self.assertRaises(PartialRunError):
                run_evaluation(
                    inputs_dir=fx["inputs_dir"],
                    predictions_dir=fx["predictions_dir"],
                    targets_dir=fx["targets_dir"],
                    h4_dir=fx["h4_dir"],
                    output_dir=fx["output_dir"],
                    stage3c_comparison_path=fx["comparison_path"],
                    mode="fixture",
                    replicates=100,
                    seed=42,
                )

    def test_partial_output_dir_without_manifest_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _write_synthetic_stage_fixture(root, include_stage3c=False)
            fx["output_dir"].mkdir(parents=True, exist_ok=True)
            (fx["output_dir"] / "partial.txt").write_text("incomplete", encoding="utf-8")
            with self.assertRaises(PartialRunError):
                run_evaluation(
                    inputs_dir=fx["inputs_dir"],
                    predictions_dir=fx["predictions_dir"],
                    targets_dir=fx["targets_dir"],
                    h4_dir=fx["h4_dir"],
                    output_dir=fx["output_dir"],
                    stage3c_comparison_path=None,
                    mode="fixture",
                    replicates=50,
                    seed=42,
                )

    def test_fail_closed_on_duplicate_and_omitted_ids_and_eligibility_defects(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _write_synthetic_stage_fixture(Path(td), corrupt_duplicate_pred_id=True)
            with self.assertRaises(ContractError):
                run_evaluation(
                    inputs_dir=fx["inputs_dir"],
                    predictions_dir=fx["predictions_dir"],
                    targets_dir=fx["targets_dir"],
                    h4_dir=fx["h4_dir"],
                    output_dir=fx["output_dir"],
                    mode="fixture",
                    replicates=20,
                )

        with tempfile.TemporaryDirectory() as td:
            fx = _write_synthetic_stage_fixture(Path(td), omit_target_id=True)
            with self.assertRaises(ContractError):
                run_evaluation(
                    inputs_dir=fx["inputs_dir"],
                    predictions_dir=fx["predictions_dir"],
                    targets_dir=fx["targets_dir"],
                    h4_dir=fx["h4_dir"],
                    output_dir=fx["output_dir"],
                    mode="fixture",
                    replicates=20,
                )

        with tempfile.TemporaryDirectory() as td:
            fx = _write_synthetic_stage_fixture(Path(td), violate_fallback_parity=True)
            with self.assertRaises(ContractError):
                run_evaluation(
                    inputs_dir=fx["inputs_dir"],
                    predictions_dir=fx["predictions_dir"],
                    targets_dir=fx["targets_dir"],
                    h4_dir=fx["h4_dir"],
                    output_dir=fx["output_dir"],
                    mode="fixture",
                    replicates=20,
                )

        with tempfile.TemporaryDirectory() as td:
            fx = _write_synthetic_stage_fixture(Path(td), violate_null_weather_mask=True)
            with self.assertRaises(ContractError):
                run_evaluation(
                    inputs_dir=fx["inputs_dir"],
                    predictions_dir=fx["predictions_dir"],
                    targets_dir=fx["targets_dir"],
                    h4_dir=fx["h4_dir"],
                    output_dir=fx["output_dir"],
                    mode="fixture",
                    replicates=20,
                )

    def test_inconsistent_stage3c_omits_e1_without_blocking_h4_comparison(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _write_synthetic_stage_fixture(
                Path(td), include_stage3c=True, corrupt_stage3c_parity=True
            )
            res = run_evaluation(
                inputs_dir=fx["inputs_dir"],
                predictions_dir=fx["predictions_dir"],
                targets_dir=fx["targets_dir"],
                h4_dir=fx["h4_dir"],
                output_dir=fx["output_dir"],
                stage3c_comparison_path=fx["comparison_path"],
                mode="fixture",
                replicates=50,
                seed=42,
            )
            summary = json.loads((Path(res["output_dir"]) / "summary.json").read_text(encoding="utf-8"))
            self.assertFalse(summary["stage3c_e1"]["included"])
            self.assertNotIn("E1", summary["leaderboard"])
            self.assertIn("H5-A", summary["leaderboard"])


if __name__ == "__main__":
    unittest.main()
