"""Comprehensive synthetic, parity, immutability, and handoff tests for Stage B."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from models.historical.data_preparation.bucketing import (
    get_delay_buckets,
    get_duration_buckets,
)
from models.historical.data_preparation.prepare_datasets import (
    FEATURE_ARROW_SCHEMA,
    TARGET_ARROW_SCHEMA,
    normalize_train_type_series,
)
from models.historical.inference.predictor import FEATURE_COLUMNS, HistoricalPredictor
from models.historical.training.fit import fit_fixture

from models.experiments.h4_dec15_jan15_v1.B.adapter import (
    _reference_h4_formula,
    fit_h4_candidate,
    load_candidate_predictor,
)
from models.experiments.h4_dec15_jan15_v1.B.contract import (
    DEFAULT_ORIGINAL_H4_DIR,
    FROZEN_K,
    FROZEN_MIN_SUPPORT,
    FROZEN_VARIANT,
    KEYS,
    LEVELS,
    ORIGINAL_H4_MANIFEST_SHA256,
    REPO_ROOT,
    RoleBError,
    assert_path_permitted,
    canonical_json_bytes,
    sha256_file,
    sha256_sorted_int64,
)
from models.experiments.h4_dec15_jan15_v1.B.pipeline import (
    build_review_zip,
    run_fit_final,
    run_fit_replay,
)
from models.experiments.h4_dec15_jan15_v1.B.verify import (
    CohortPhaseSpec,
    check_c_heavy_slot_released,
    verify_cohorts_ready,
    verify_original_artifacts_immutable,
    verify_original_h4_and_december_provenance,
)


def _make_synthetic_dataset(root: Path) -> tuple[pd.DataFrame, pd.DataFrame, Path, Path]:
    """Create rich synthetic V2.2-like context and targets with edge cases:
    - even-sized groups (2, 4 samples) for continuous linear quantile interpolation
    - duplicate journey contributions (same journey_id appearing multiple times in one group)
    - leading-zero train_no ('01025')
    - raw train_type normalization ('MAIL/EXPRESS'->'MEX', 'SUPERFAST'->'SUF', 'EMU - DELHI'->'EMU')
    - null / whitespace categorical keys (excluded at affected levels only)
    - exact delay & duration bucket boundary values (0, 15, 30, 60, 120, 240; 30, 60, 120, 240, 480)
    - negative current_delay_min (early arrival -> bucket 0)
    """
    rows = [
        # Group A: train 01025, NDLS->CNB, delay=15.0 (bucket 2), dur=120.0 (bucket 3), 4 rows across 2 journeys (even-sized + dup journey!)
        (1001001001, "01025|2025-12-10", "01025", "MAIL/EXPRESS", "NDLS", "CNB", 15.0, 120.0, 25.0, "2025-12-10T08:00:00+05:30", "2025-12-10T10:15:00+05:30"),
        (1001001002, "01025|2025-12-10", "01025", "MAIL/EXPRESS", "NDLS", "CNB", 15.0, 120.0, 35.0, "2025-12-10T08:10:00+05:30", "2025-12-10T10:25:00+05:30"),
        (1002001001, "01025|2025-12-11", "01025", "MAIL/EXPRESS", "NDLS", "CNB", 29.9, 120.0, 59.9, "2025-12-11T08:00:00+05:30", "2025-12-11T10:30:00+05:30"),
        (1002001002, "01025|2025-12-11", "01025", "MAIL/EXPRESS", "NDLS", "CNB", 20.0, 120.0, 60.0, "2025-12-11T08:05:00+05:30", "2025-12-11T10:40:00+05:30"),
        # Group B: train 01025, NDLS->CNB, delay=-5.0 (bucket 0), dur=0.0 (bucket 0), 2 rows across 2 journeys (even-sized)
        (1003001001, "01025|2025-12-12", "01025", "SUPERFAST", "NDLS", "CNB", -5.0, 0.0, -3.0, "2025-12-12T06:00:00+05:30", "2025-12-12T06:10:00+05:30"),
        (1004001001, "01025|2025-12-13", "01025", "SUPERFAST", "NDLS", "CNB", -1.0, 29.9, 7.0, "2025-12-13T06:00:00+05:30", "2025-12-13T06:35:00+05:30"),
        # Group C: reverse direction CNB->NDLS (must stay distinct from NDLS->CNB!), delay=60.0 (bucket 4), dur=240.0 (bucket 4)
        (1005001001, "12004|2025-12-14", "12004", "EMU - DELHI", "CNB", "NDLS", 60.0, 240.0, 40.0, "2025-12-14T11:00:00+05:30", "2025-12-14T15:00:00+05:30"),
        # Group D: null/whitespace train_no (excluded from L1/L2, included in L3/L4/L5)
        (1006001001, "99991|2025-12-15", "   ", "MEX", "NDLS", "CNB", 15.0, 120.0, 10.0, "2025-12-15T09:00:00+05:30", "2025-12-15T11:05:00+05:30"),
        # Group E: null train_type_normalized (excluded from L4, included in L1/L2/L3/L5)
        (1007001001, "12951|2025-12-16", "12951", None, "BCT", "NDLS", 240.0, 480.0, 300.0, "2025-12-16T05:00:00+05:30", "2025-12-16T14:00:00+05:30"),
        # Group F: null destination_station_code (excluded from L1/L2/L3, included in L4/L5)
        (1008001001, "12952|2025-12-17", "12952", "SUF", "BCT", "", 0.0, 30.0, 6.0, "2025-12-17T07:00:00+05:30", "2025-12-17T07:45:00+05:30"),
        # Group G: January 2026 rows inside [Dec15, Jan16) for FINAL-only contrast
        (1009001001, "01025|2026-01-10", "01025", "MAIL/EXPRESS", "NDLS", "CNB", 30.0, 60.0, 50.0, "2026-01-10T08:00:00+05:30", "2026-01-10T09:30:00+05:30"),
        (1010001001, "01025|2026-01-12", "01025", "MAIL/EXPRESS", "NDLS", "CNB", 120.0, 240.0, 180.0, "2026-01-12T08:00:00+05:30", "2026-01-12T13:00:00+05:30"),
    ]

    ctx_records = []
    tgt_records = []
    for (
        sid,
        jid_str,
        train_no,
        train_type,
        curr_stn,
        dest_stn,
        cur_delay,
        sched_dur,
        tgt_delay,
        pred_ts,
        rep_ts,
    ) in rows:
        trig_id = f"{jid_str}|{curr_stn}|1"
        dest_id = f"{jid_str}|{dest_stn}|2"
        ctx_records.append(
            {
                "sample_id": sid,
                "journey_id": jid_str,
                "trigger_id": trig_id,
                "destination_event_id": dest_id,
                "train_no": train_no,
                "train_type": train_type,
                "train_type_normalized": train_type,
                "current_station_code": curr_stn,
                "destination_station_code": dest_stn,
                "current_delay_min": float(cur_delay),
                "scheduled_segment_duration_min": float(sched_dur),
                "current_zone": "NR",
                "destination_zone": "NCR",
                "prediction_timestamp_ist": pd.Timestamp(pred_ts),
            }
        )
        tgt_records.append(
            {
                "sample_id": sid,
                "destination_event_id": dest_id,
                "destination_reported_at_ist": pd.Timestamp(rep_ts),
                "target_arrival_delay_min": float(tgt_delay),
                "target_delay_change_min": float(tgt_delay - cur_delay),
            }
        )

    ctx_df = pd.DataFrame(ctx_records)
    # Shuffle target order to verify 1-to-1 sample_id alignment regardless of row order!
    tgt_df = pd.DataFrame(tgt_records).iloc[::-1].reset_index(drop=True)

    ctx_path = root / "context.parquet"
    tgt_path = root / "targets.parquet"
    ctx_df.to_parquet(ctx_path, index=False)
    tgt_df.to_parquet(tgt_path, index=False)
    return ctx_df, tgt_df, ctx_path, tgt_path


def _write_canonical_fixture_data_root(
    ctx_df: pd.DataFrame,
    tgt_df: pd.DataFrame,
    data_root: Path,
) -> None:
    """Materialize the same synthetic rows into canonical Stage 3B train/{features,targets}/000.parquet."""
    train_feat_dir = data_root / "train" / "features"
    train_tgt_dir = data_root / "train" / "targets"
    train_feat_dir.mkdir(parents=True, exist_ok=True)
    train_tgt_dir.mkdir(parents=True, exist_ok=True)

    def _clean(s: pd.Series) -> pd.Series:
        out = s.astype("string")
        return out.mask(out.str.strip() == "", pd.NA)

    sids = ctx_df["sample_id"].to_numpy(dtype=np.int64)
    jids = (sids // 1_000_000).astype(np.int64)
    tids = (sids // 1_000).astype(np.int64)
    dids = (jids * 1_000 + (sids % 1_000)).astype(np.int64)

    feat_df = pd.DataFrame(
        {
            "sample_id": sids,
            "journey_id": jids,
            "trigger_id": tids,
            "destination_event_id": dids,
            "train_no": _clean(ctx_df["train_no"]),
            "train_type_normalized": normalize_train_type_series(ctx_df["train_type"]),
            "current_station_code": _clean(ctx_df["current_station_code"]),
            "destination_station_code": _clean(ctx_df["destination_station_code"]),
            "current_delay_min": ctx_df["current_delay_min"].to_numpy(dtype=np.float64),
            "scheduled_segment_duration_min": ctx_df["scheduled_segment_duration_min"].to_numpy(
                dtype=np.float64
            ),
            "current_zone": _clean(ctx_df["current_zone"]),
            "destination_zone": _clean(ctx_df["destination_zone"]),
            "delay_bucket": get_delay_buckets(ctx_df["current_delay_min"]),
            "duration_bucket": get_duration_buckets(ctx_df["scheduled_segment_duration_min"]),
        }
    )

    tgt_aligned = (
        tgt_df.set_index("sample_id")
        .loc[sids]
        .reset_index()[["sample_id", "target_arrival_delay_min", "target_delay_change_min"]]
    )

    f_arrays = []
    for field in FEATURE_ARROW_SCHEMA:
        col = feat_df[field.name]
        if pa.types.is_int64(field.type):
            f_arrays.append(pa.array(col.to_numpy(dtype=np.int64), type=pa.int64()))
        elif pa.types.is_int8(field.type):
            f_arrays.append(pa.array(col.to_numpy(dtype=np.int8), type=pa.int8()))
        elif pa.types.is_float64(field.type):
            f_arrays.append(pa.array(col.to_numpy(dtype=np.float64), type=pa.float64()))
        else:
            f_arrays.append(pa.array(col.astype("string"), type=pa.string(), from_pandas=True))
    pq.write_table(
        pa.Table.from_arrays(f_arrays, schema=FEATURE_ARROW_SCHEMA),
        train_feat_dir / "000.parquet",
        compression="zstd",
    )

    t_arrays = [
        pa.array(tgt_aligned["sample_id"].to_numpy(dtype=np.int64), type=pa.int64()),
        pa.array(tgt_aligned["target_arrival_delay_min"].to_numpy(dtype=np.float64), type=pa.float64()),
        pa.array(tgt_aligned["target_delay_change_min"].to_numpy(dtype=np.float64), type=pa.float64()),
    ]
    pq.write_table(
        pa.Table.from_arrays(t_arrays, schema=TARGET_ARROW_SCHEMA),
        train_tgt_dir / "000.parquet",
        compression="zstd",
    )


class TestRoleBAdapterAndCanonicalParity(unittest.TestCase):
    """Compare Stage B adapter directly against canonical Stage 3B trainer & independent math."""

    def test_exact_parity_against_canonical_fit_and_independent_stats(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ctx_df, tgt_df, ctx_path, tgt_path = _make_synthetic_dataset(root)

            # Restrict to F2train window [2025-12-07, 2026-01-08) (first 10 rows).
            f2_mask = ctx_df["prediction_timestamp_ist"] < pd.Timestamp("2026-01-08T00:00:00+05:30")
            f2_ctx = ctx_df.loc[f2_mask].reset_index(drop=True)
            f2_sids = f2_ctx["sample_id"].to_numpy(dtype=np.int64)
            f2_tgt = tgt_df[tgt_df["sample_id"].isin(set(f2_sids))].reset_index(drop=True)

            mem_path = root / "f2_ids.parquet"
            pd.DataFrame({"sample_id": f2_sids}).to_parquet(mem_path, index=False)

            # 1) Canonical stock fit_fixture on exact same rows
            canon_data = root / "canon_data"
            _write_canonical_fixture_data_root(f2_ctx, f2_tgt, canon_data)
            canon_out = root / "canon_out"
            canon_res = fit_fixture(canon_data, canon_out, memory_limit="1GB", threads=1)

            # 2) Stage B adapter selecting via membership IDs from full context/targets
            spec = CohortPhaseSpec(
                phase="F2train",
                membership_path=mem_path,
                membership_sha256=sha256_file(mem_path),
                membership_column=None,
                features_path=ctx_path,
                features_sha256=sha256_file(ctx_path),
                targets_path=tgt_path,
                targets_sha256=sha256_file(tgt_path),
                expected_rows=len(f2_sids),
                expected_journeys=int(len(np.unique(f2_sids // 1_000_000))),
                expected_sample_id_sha256=sha256_sorted_int64(f2_sids),
                expected_journey_id_sha256=sha256_sorted_int64(f2_sids // 1_000_000),
                fit_start_inclusive_ist="2025-12-07T00:00:00+05:30",
                fit_end_exclusive_ist="2026-01-08T00:00:00+05:30",
            )
            adapter_out = root / "local" / "F2train"
            res = fit_h4_candidate(
                phase="F2train",
                cohort_spec=spec,
                output_dir=adapter_out,
                memory_limit="1GB",
                threads=1,
                role_local_root=root / "local",
            )

            self.assertEqual(res.training_rows, canon_res.training_rows)
            self.assertEqual(res.distinct_journeys, canon_res.distinct_journeys)
            self.assertEqual(res.group_counts, canon_res.group_counts)
            self.assertNotEqual(res.model_identity, ORIGINAL_H4_MANIFEST_SHA256)

            # Verify every single L1..L5 table matches canonical fit_fixture row-for-row and value-for-value!
            for level in LEVELS:
                df_c = pq.read_table(canon_out / f"{level}.parquet").to_pandas()
                df_b = pq.read_table(adapter_out / f"{level}.parquet").to_pandas()
                pd.testing.assert_frame_equal(df_b, df_c, check_exact=False, rtol=0.0, atol=1e-12)

            # Explicitly check Group A (train 01025, NDLS->CNB, delay_bucket=2):
            # r values = [10.0, 20.0, 30.0, 40.0] across 2 distinct journeys (1001, 1002).
            # Even-sized continuous median = 25.0, q25 = 17.5, q75 = 32.5, mean = 25.0, sample_count=4, journey_count=2.
            l1 = pq.read_table(adapter_out / "L1.parquet").to_pandas()
            row_a = l1[
                (l1["train_no"] == "01025")
                & (l1["current_station_code"] == "NDLS")
                & (l1["destination_station_code"] == "CNB")
                & (l1["delay_bucket"] == 2)
            ]
            self.assertEqual(len(row_a), 1)
            self.assertEqual(int(row_a.iloc[0]["sample_count"]), 4)
            self.assertEqual(int(row_a.iloc[0]["journey_count"]), 2)
            self.assertAlmostEqual(float(row_a.iloc[0]["median_change"]), 25.0, places=12)
            self.assertAlmostEqual(float(row_a.iloc[0]["mean_change"]), 25.0, places=12)
            self.assertAlmostEqual(float(row_a.iloc[0]["q25"]), 17.5, places=12)
            self.assertAlmostEqual(float(row_a.iloc[0]["q75"]), 32.5, places=12)

            # Verify null-key exclusions:
            # 10 rows total:
            # - train_no blank on 1 row, dest_station blank on 1 row -> L1/L2 exclude 2 rows (8 usable)
            # - dest_station blank on 1 row -> L3 excludes 1 row (9 usable)
            # - train_type_normalized null on 1 row -> L4 excludes 1 row (9 usable)
            # - L5 uses only buckets -> 0 excluded (10 usable)
            self.assertEqual(res.null_key_exclusions["L1"]["excluded_rows"], 2)
            self.assertEqual(res.null_key_exclusions["L2"]["excluded_rows"], 2)
            self.assertEqual(res.null_key_exclusions["L3"]["excluded_rows"], 1)
            self.assertEqual(res.null_key_exclusions["L4"]["excluded_rows"], 1)
            self.assertEqual(res.null_key_exclusions["L5"]["excluded_rows"], 0)

            # Compare batch inference predictions between canonical HistoricalPredictor, Stage B wrapper,
            # and independent H4 formula across hit, partial-null, reverse-direction, and no-history rows!
            canon_pred = HistoricalPredictor.from_fixture(canon_out)
            b_pred = load_candidate_predictor(
                adapter_out,
                approved_manifest_sha256=res.model_identity,
                expected_dataset_id=res.dataset_id,
                expected_training_rows=res.training_rows,
            )

            probes = pd.DataFrame(
                [
                    # Full L5->L1 hit
                    (1, 10, 100, 101, "01025", "MEX", "NDLS", "CNB", 15.0, 120.0, "NR", "NCR"),
                    # Null train_no -> L5, L4, L3 only
                    (2, 11, 110, 111, None, "MEX", "NDLS", "CNB", 15.0, 120.0, "NR", "NCR"),
                    # No-history fallback: unseen bucket combination (delay_bucket=5 [120,240), duration_bucket=5 >=480)
                    (3, 12, 120, 121, "99999", "UNKNOWN", "AAA", "BBB", 150.0, 500.0, "WR", "SR"),
                    # Reverse direction check: NDLS->CNB must NOT match CNB->NDLS
                    (4, 13, 130, 131, "12004", "EMU", "NDLS", "CNB", 60.0, 240.0, "NR", "NCR"),
                ],
                columns=[
                    "sample_id",
                    "journey_id",
                    "trigger_id",
                    "destination_event_id",
                    "train_no",
                    "train_type_normalized",
                    "current_station_code",
                    "destination_station_code",
                    "current_delay_min",
                    "scheduled_segment_duration_min",
                    "current_zone",
                    "destination_zone",
                ],
            )
            probes["delay_bucket"] = get_delay_buckets(probes["current_delay_min"])
            probes["duration_bucket"] = get_duration_buckets(probes["scheduled_segment_duration_min"])
            for col in ("train_no", "train_type_normalized", "current_station_code", "destination_station_code", "current_zone", "destination_zone"):
                probes[col] = probes[col].astype("string")
            probes = probes[list(FEATURE_COLUMNS)]

            p_canon = canon_pred.predict_batch(
                probes, variant=FROZEN_VARIANT, min_support=FROZEN_MIN_SUPPORT, k=FROZEN_K
            )
            p_b = b_pred.predict_batch(
                probes, variant=FROZEN_VARIANT, min_support=FROZEN_MIN_SUPPORT, k=FROZEN_K
            )
            pd.testing.assert_frame_equal(p_b, p_canon, check_exact=False, rtol=0.0, atol=1e-12)

            # Probe 3 must trigger no-history carry-forward fallback
            fb_row = p_b[p_b["sample_id"] == 3].iloc[0]
            self.assertTrue(bool(fb_row["baseline_fallback"]))
            self.assertEqual(str(fb_row["selected_level"]), "baseline")
            self.assertEqual(float(fb_row["predicted_change_min"]), 0.0)
            self.assertEqual(float(fb_row["predicted_delay_min"]), 150.0)

            # Probe 1 independent formula verification
            lk = b_pred.lookup_batch(probes).iloc[0]
            stats_map = {
                lvl: (
                    (int(lk[f"{lvl}_journey_count"]), float(lk[f"{lvl}_median_change"]))
                    if int(lk[f"{lvl}_journey_count"]) > 0
                    else None
                )
                for lvl in LEVELS
            }
            exp_chg, exp_del, exp_lvl, exp_jc, exp_used, exp_fb = _reference_h4_formula(
                stats_map, current_delay_min=15.0, min_support=1, k=10.0
            )
            p1 = p_b.iloc[0]
            self.assertAlmostEqual(float(p1["predicted_change_min"]), exp_chg, places=12)
            self.assertAlmostEqual(float(p1["predicted_delay_min"]), exp_del, places=12)
            self.assertEqual(str(p1["selected_level"]), exp_lvl)
            self.assertEqual(int(p1["selected_journey_count"]), exp_jc)
            self.assertEqual(str(p1["levels_used"]), exp_used)
            self.assertEqual(bool(p1["baseline_fallback"]), exp_fb)

            # Idempotent rerun reuses identical candidate; conflicting rerun refuses overwrite.
            res2 = fit_h4_candidate(
                phase="F2train",
                cohort_spec=spec,
                output_dir=adapter_out,
                memory_limit="1GB",
                threads=1,
                role_local_root=root / "local",
            )
            self.assertTrue(res2.reused_existing)
            self.assertEqual(res2.model_identity, res.model_identity)

            # Attempt to overwrite with different dataset_id must raise FileExistsError
            with self.assertRaises(FileExistsError):
                fit_h4_candidate(
                    phase="F2train",
                    cohort_spec=spec,
                    output_dir=adapter_out,
                    dataset_id="different_dataset_id",
                    memory_limit="1GB",
                    threads=1,
                    role_local_root=root / "local",
                )


class TestRoleBGuardsAndEndToEndHandoff(unittest.TestCase):
    """Test safety guards, original H4 verification, and synthetic REPLAY -> FINAL handoff."""

    def test_forbidden_paths_and_original_artifact_protection(self) -> None:
        with self.assertRaises(RoleBError):
            assert_path_permitted(Path("V2.2/Release/context/test/000.parquet"))
        with self.assertRaises(RoleBError):
            assert_path_permitted(Path("V2.2/Release/context/boundary_quarantine/000.parquet"))

        # Original H4 artifacts must never be writable target
        dummy_spec = CohortPhaseSpec(
            phase="F2train",
            membership_path=None,
            membership_sha256=None,
            membership_column=None,
            features_path=None,
            features_sha256=None,
            targets_path=None,
            targets_sha256=None,
            expected_rows=None,
            expected_journeys=None,
            expected_sample_id_sha256=None,
            expected_journey_id_sha256=None,
            fit_start_inclusive_ist=None,
            fit_end_exclusive_ist=None,
        )
        with self.assertRaises(RoleBError):
            fit_h4_candidate(
                phase="F2train",
                cohort_spec=dummy_spec,
                output_dir=DEFAULT_ORIGINAL_H4_DIR,
            )

    def test_original_h4_verification_and_tamper_stops_handoff(self) -> None:
        # Real original H4 v1 must pass metadata & checksum verification
        ver = verify_original_h4_and_december_provenance(check_december_source=False)
        self.assertTrue(ver.passed)
        self.assertEqual(ver.manifest_sha256, ORIGINAL_H4_MANIFEST_SHA256)
        self.assertEqual(ver.training_rows, 3_108_366)
        self.assertEqual(ver.distinct_journeys, 32_033)

        # Tampered manifest copy must fail loudly and stop F1 handoff
        with tempfile.TemporaryDirectory() as tmp:
            fake_h4 = Path(tmp) / "v1_tampered"
            shutil.copytree(DEFAULT_ORIGINAL_H4_DIR, fake_h4)
            mpath = fake_h4 / "manifest.json"
            mpath.write_text(mpath.read_text(encoding="utf-8") + " ", encoding="utf-8")
            with self.assertRaises(RoleBError):
                verify_original_h4_and_december_provenance(
                    original_h4_dir=fake_h4, check_december_source=False
                )

    def test_synthetic_end_to_end_replay_slot_gate_and_final_handoff(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ctx_df, tgt_df, ctx_path, tgt_path = _make_synthetic_dataset(root)

            f2_mask = ctx_df["prediction_timestamp_ist"] < pd.Timestamp("2026-01-08T00:00:00+05:30")
            f2_sids = ctx_df.loc[f2_mask, "sample_id"].to_numpy(dtype=np.int64)
            fin_mask = ctx_df["prediction_timestamp_ist"] >= pd.Timestamp("2025-12-15T00:00:00+05:30")
            fin_sids = ctx_df.loc[fin_mask, "sample_id"].to_numpy(dtype=np.int64)

            a_local = root / "A" / "local"
            b_local = root / "B" / "local"
            c_local = root / "C" / "local"
            a_local.mkdir(parents=True)
            b_local.mkdir(parents=True)
            c_local.mkdir(parents=True)

            f2_mem = a_local / "f2_train_ids.parquet"
            fin_mem = a_local / "final_train_ids.parquet"
            pd.DataFrame({"sample_id": f2_sids}).to_parquet(f2_mem, index=False)
            pd.DataFrame({"sample_id": fin_sids}).to_parquet(fin_mem, index=False)

            cohorts_payload = {
                "status": "PASS",
                "stage": "COHORTS",
                "run_id": "A-SYNTH-TEST",
                "cohorts": {
                    "F2train": {
                        "membership_path": str(f2_mem),
                        "membership_sha256": sha256_file(f2_mem),
                        "features_path": str(ctx_path),
                        "features_sha256": sha256_file(ctx_path),
                        "targets_path": str(tgt_path),
                        "targets_sha256": sha256_file(tgt_path),
                        "rows": int(len(f2_sids)),
                        "journeys": int(len(np.unique(f2_sids // 1_000_000))),
                        "sample_id_sha256": sha256_sorted_int64(f2_sids),
                        "journey_id_sha256": sha256_sorted_int64(f2_sids // 1_000_000),
                        "fit_start_inclusive_ist": "2025-12-07T00:00:00+05:30",
                        "fit_end_exclusive_ist": "2026-01-08T00:00:00+05:30",
                    },
                    "FINAL": {
                        "membership_path": str(fin_mem),
                        "membership_sha256": sha256_file(fin_mem),
                        "features_path": str(ctx_path),
                        "features_sha256": sha256_file(ctx_path),
                        "targets_path": str(tgt_path),
                        "targets_sha256": sha256_file(tgt_path),
                        "rows": int(len(fin_sids)),
                        "journeys": int(len(np.unique(fin_sids // 1_000_000))),
                        "sample_id_sha256": sha256_sorted_int64(fin_sids),
                        "journey_id_sha256": sha256_sorted_int64(fin_sids // 1_000_000),
                        "fit_start_inclusive_ist": "2025-12-15T00:00:00+05:30",
                        "fit_end_exclusive_ist": "2026-01-16T00:00:00+05:30",
                    },
                },
            }
            cohorts_ready = a_local / "COHORTS.ready.json"
            cohorts_ready.write_bytes(canonical_json_bytes(cohorts_payload))

            # Verify A readiness parser
            up = verify_cohorts_ready(cohorts_ready, repo_root=REPO_ROOT)
            self.assertEqual(up.phases["F2train"].expected_rows, len(f2_sids))
            self.assertEqual(up.phases["FINAL"].expected_rows, len(fin_sids))

            # 1) Fit REPLAY (F2train) -> REPLAY.ready.json
            replay_res = run_fit_replay(
                cohorts_ready_path=cohorts_ready,
                local_dir=b_local,
                memory_limit="1GB",
                threads=1,
                check_december_source=False,
            )
            self.assertEqual(replay_res["status"], "PASS")
            self.assertEqual(replay_res["stage"], "REPLAY")
            self.assertEqual(replay_res["approved_hashes"]["F1"], ORIGINAL_H4_MANIFEST_SHA256)
            self.assertNotEqual(replay_res["approved_hashes"]["F2"], ORIGINAL_H4_MANIFEST_SHA256)
            replay_ready_path = b_local / "REPLAY.ready.json"
            self.assertTrue(replay_ready_path.is_file())
            replay_sha_before = sha256_file(replay_ready_path)

            # 2) Attempt FINAL before C signals RESIDUALS or releases slot -> MUST fail!
            res_ready = c_local / "RESIDUALS.ready.json"
            slot_rel = c_local / "HEAVY_SLOT_RELEASED.json"
            self.assertFalse(
                check_c_heavy_slot_released(
                    residuals_ready_path=res_ready, slot_release_path=slot_rel
                ).allowed
            )
            with self.assertRaises(RoleBError):
                run_fit_final(
                    cohorts_ready_path=cohorts_ready,
                    residuals_ready_path=res_ready,
                    c_slot_release_path=slot_rel,
                    local_dir=b_local,
                    memory_limit="1GB",
                    threads=1,
                )

            # 3) C signals RESIDUALS PASS -> FINAL runs and keeps REPLAY immutable!
            res_ready.write_bytes(
                canonical_json_bytes({"status": "PASS", "stage": "RESIDUALS", "run_id": "C-SYNTH"})
            )
            final_res = run_fit_final(
                cohorts_ready_path=cohorts_ready,
                residuals_ready_path=res_ready,
                c_slot_release_path=slot_rel,
                local_dir=b_local,
                memory_limit="1GB",
                threads=1,
            )
            self.assertEqual(final_res["status"], "PASS")
            self.assertEqual(final_res["stage"], "FINAL")
            self.assertEqual(sha256_file(replay_ready_path), replay_sha_before)
            self.assertNotEqual(
                final_res["final_model"]["manifest_sha256"],
                replay_res["approved_hashes"]["F2"],
            )
            self.assertNotEqual(
                final_res["final_model"]["manifest_sha256"],
                ORIGINAL_H4_MANIFEST_SHA256,
            )
            self.assertFalse(final_res["safety_guarantees"]["final_scored_on_january"])
            self.assertFalse(final_res["safety_guarantees"]["converted_to_deployed_sqlite"])

            # 4) Verify original H4 & H6 artifacts untouched
            immut = verify_original_artifacts_immutable()
            self.assertTrue(immut["all_match"])

            # 5) Verify review ZIP excludes *.parquet model binaries
            zip_out = build_review_zip(role_dir=Path(__file__).resolve().parents[1], dest_zip=root / "review.zip")
            with zipfile.ZipFile(zip_out, "r") as zf:
                names = zf.namelist()
            self.assertTrue(any(n.endswith("adapter.py") for n in names))
            self.assertTrue(any(n.endswith("test_role_b.py") for n in names))
            self.assertFalse(any(n.endswith(".parquet") for n in names))

    def test_rejects_window_violation_and_residual_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ctx_df, tgt_df, ctx_path, tgt_path = _make_synthetic_dataset(root)

            # 1) Include Jan 10 row inside an F2 window ending Jan 8 -> must raise RoleBError
            all_sids = ctx_df["sample_id"].to_numpy(dtype=np.int64)
            mem_all = root / "all_ids.parquet"
            pd.DataFrame({"sample_id": all_sids}).to_parquet(mem_all, index=False)
            spec_bad_win = CohortPhaseSpec(
                phase="F2train",
                membership_path=mem_all,
                membership_sha256=sha256_file(mem_all),
                membership_column=None,
                features_path=ctx_path,
                features_sha256=sha256_file(ctx_path),
                targets_path=tgt_path,
                targets_sha256=sha256_file(tgt_path),
                expected_rows=None,
                expected_journeys=None,
                expected_sample_id_sha256=None,
                expected_journey_id_sha256=None,
                fit_start_inclusive_ist="2025-12-07T00:00:00+05:30",
                fit_end_exclusive_ist="2026-01-08T00:00:00+05:30",
            )
            with self.assertRaises(RoleBError):
                fit_h4_candidate(
                    phase="F2train",
                    cohort_spec=spec_bad_win,
                    output_dir=root / "local" / "bad_win",
                    memory_limit="1GB",
                    threads=1,
                    role_local_root=root / "local",
                )

            # 2) Corrupt target_delay_change_min on an in-cohort row so it disagrees with target - current -> must raise RoleBError
            f2_sids = ctx_df.loc[
                ctx_df["prediction_timestamp_ist"] < pd.Timestamp("2026-01-08T00:00:00+05:30"),
                "sample_id",
            ].to_numpy(dtype=np.int64)
            bad_tgt = tgt_df.copy()
            bad_tgt.loc[bad_tgt["sample_id"] == int(f2_sids[0]), "target_delay_change_min"] += 5.0
            bad_tgt_path = root / "bad_targets.parquet"
            bad_tgt.to_parquet(bad_tgt_path, index=False)
            mem_f2 = root / "f2_ids.parquet"
            pd.DataFrame({"sample_id": f2_sids}).to_parquet(mem_f2, index=False)
            spec_bad_resid = CohortPhaseSpec(
                phase="F2train",
                membership_path=mem_f2,
                membership_sha256=sha256_file(mem_f2),
                membership_column=None,
                features_path=ctx_path,
                features_sha256=sha256_file(ctx_path),
                targets_path=bad_tgt_path,
                targets_sha256=sha256_file(bad_tgt_path),
                expected_rows=None,
                expected_journeys=None,
                expected_sample_id_sha256=None,
                expected_journey_id_sha256=None,
                fit_start_inclusive_ist="2025-12-07T00:00:00+05:30",
                fit_end_exclusive_ist="2026-01-08T00:00:00+05:30",
            )
            with self.assertRaises(RoleBError):
                fit_h4_candidate(
                    phase="F2train",
                    cohort_spec=spec_bad_resid,
                    output_dir=root / "local" / "bad_resid",
                    memory_limit="1GB",
                    threads=1,
                    role_local_root=root / "local",
                )

    def test_consumes_agent_a_combined_index_parquet_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ctx_df, tgt_df, _, _ = _make_synthetic_dataset(root)

            # Build miniature V2.2/Release/{context,targets}/{train,validation} layout
            v22_root = root / "V2.2" / "Release"
            train_mask = ctx_df["prediction_timestamp_ist"] < pd.Timestamp("2026-01-01T00:00:00+05:30")
            for split, mask in (("train", train_mask), ("validation", ~train_mask)):
                (v22_root / "context" / split).mkdir(parents=True, exist_ok=True)
                (v22_root / "targets" / split).mkdir(parents=True, exist_ok=True)
                c_part = ctx_df.loc[mask].reset_index(drop=True)
                s_set = set(c_part["sample_id"].tolist())
                t_part = tgt_df[tgt_df["sample_id"].isin(s_set)].reset_index(drop=True)
                c_part.to_parquet(v22_root / "context" / split / "000.parquet", index=False)
                t_part.to_parquet(v22_root / "targets" / split / "000.parquet", index=False)

            f2_mask = ctx_df["prediction_timestamp_ist"] < pd.Timestamp("2026-01-08T00:00:00+05:30")
            fin_mask = ctx_df["prediction_timestamp_ist"] >= pd.Timestamp("2025-12-15T00:00:00+05:30")
            sids = ctx_df["sample_id"].to_numpy(dtype=np.int64)
            jkeys = (sids // 1_000_000).astype(np.int64)

            a_local = root / "A" / "local"
            b_local = root / "B" / "local"
            a_local.mkdir(parents=True)
            b_local.mkdir(parents=True)

            idx_df = pd.DataFrame(
                {
                    "sample_id": sids,
                    "journey_key": jkeys,
                    "f2_train": f2_mask.to_numpy(dtype=bool),
                    "final_train": fin_mask.to_numpy(dtype=bool),
                }
            )
            idx_path = a_local / "index.parquet"
            idx_df.to_parquet(idx_path, index=False)

            f2_sids = sids[f2_mask.to_numpy(dtype=bool)]
            fin_sids = sids[fin_mask.to_numpy(dtype=bool)]

            cohorts_payload = {
                "status": "PASS",
                "stage": "COHORTS",
                "run_id": "A-COMBINED-INDEX-TEST",
                "index_path": str(idx_path),
                "index_sha256": sha256_file(idx_path),
                "cohorts": {
                    "f2_train": {
                        "rows": int(f2_sids.size),
                        "journeys": int(len(np.unique(f2_sids // 1_000_000))),
                        "sample_id_sha256": sha256_sorted_int64(f2_sids),
                        "journey_key_sha256": sha256_sorted_int64(f2_sids // 1_000_000),
                        "window_start_ist": "2025-12-07T00:00:00+05:30",
                        "window_end_exclusive_ist": "2026-01-08T00:00:00+05:30",
                    },
                    "final_train": {
                        "rows": int(fin_sids.size),
                        "journeys": int(len(np.unique(fin_sids // 1_000_000))),
                        "sample_id_sha256": sha256_sorted_int64(fin_sids),
                        "journey_key_sha256": sha256_sorted_int64(fin_sids // 1_000_000),
                        "window_start_ist": "2025-12-15T00:00:00+05:30",
                        "window_end_exclusive_ist": "2026-01-16T00:00:00+05:30",
                    },
                },
            }
            cohorts_ready = a_local / "COHORTS.ready.json"
            cohorts_ready.write_bytes(canonical_json_bytes(cohorts_payload))

            replay_res = run_fit_replay(
                cohorts_ready_path=cohorts_ready,
                local_dir=b_local,
                v22_release_root=v22_root,
                memory_limit="1GB",
                threads=1,
                check_december_source=False,
            )
            self.assertEqual(replay_res["status"], "PASS")
            self.assertEqual(replay_res["folds"]["F2"]["training_rows"], int(f2_sids.size))
            self.assertEqual(
                replay_res["folds"]["F2"]["sample_id_sha256"],
                sha256_sorted_int64(f2_sids),
            )


if __name__ == "__main__":
    unittest.main()
