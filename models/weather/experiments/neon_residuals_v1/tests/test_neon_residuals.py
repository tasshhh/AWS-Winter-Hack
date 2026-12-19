"""Synthetic unit and end-to-end integrity tests for neon_residuals_v1."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

EXP_DIR = Path(__file__).resolve().parents[1]
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from analysis import compute_daily_sensitivity_and_lodo
from contract import (
    ContractError,
    PartialRunError,
    sha256_file,
    write_json_strict,
)
from loader import ValidationDataset
from metrics import (
    compute_group_mae,
    compute_residual_stats,
    compute_residuals,
    duration_bucket_codes,
    metar_visibility_bucket_codes,
    primary_exposure_codes,
    route_fraction_bucket_codes,
    run_matched_stratification,
    weighted_quantile_step,
)
from run import run_diagnostic


def _build_synthetic_fixture(
    root: Path,
    *,
    shuffle_targets: bool = False,
    dup_plus_missing_target: bool = False,
    corrupt_h4_hash: bool = False,
    null_h4_pred: bool = False,
) -> dict[str, Path]:
    """Create a complete synthetic H4 + H5 inputs + H5 predictions + targets + weather_v2 fixture."""
    h4_dir = root / "h4"
    h5_inp_dir = root / "h5_inputs"
    h5_pred_dir = root / "h5_preds"
    targets_dir = root / "targets"
    w_root = root / "weather_v2"
    w_out = w_root / "output"
    for d in (
        h4_dir,
        h5_inp_dir / "validation" / "features",
        h5_pred_dir / "validation",
        targets_dir,
        w_out / "forecast_features" / "validation",
        w_out / "route_features" / "validation",
        w_out / "metar_delta_30m" / "validation",
    ):
        d.mkdir(parents=True, exist_ok=True)

    # Create dummy H4 L1..L5 parquets & valid manifest
    h4_files_meta = {}
    for lvl in ("L1", "L2", "L3", "L4", "L5"):
        p = h4_dir / f"{lvl}.parquet"
        pq.write_table(pa.table({"k": [1], "v": [0.0]}), p)
        h4_files_meta[lvl] = {"path": f"{lvl}.parquet", "rows": 1, "sha256": sha256_file(p)}
    if corrupt_h4_hash:
        h4_files_meta["L1"]["sha256"] = "0" * 64
    h4_manifest_path = h4_dir / "manifest.json"
    write_json_strict(
        h4_manifest_path,
        {
            "contract_version": "3B-v1",
            "release": "V2.2",
            "split": "train",
            "files": h4_files_meta,
        },
    )
    h4_manifest_sha = sha256_file(h4_manifest_path)

    # 8 rows split across 2 partitions (4 rows each)
    # Journeys: j1 (3 rows, abs err 10,10,10 -> MAE 10), j2 (1 row, abs err 50 -> MAE 50) -> unequal journey weights!
    sample_ids = np.array([101, 102, 103, 104, 201, 202, 203, 204], dtype=np.int64)
    journeys = ["J1", "J1", "J1", "J2", "J3", "J3", "J4", "J5"]
    trains = ["01234", "01234", "01234", "01234", "12003", "12003", "12004", "12004"]
    curr_delay = np.array([10.0, 10.0, 10.0, 10.0, 20.0, 20.0, -5.0, 30.0], dtype=np.float64)
    sched_dur = np.array([239.99, 240.0, 240.0, 240.0, 300.0, 300.0, 100.0, 100.0], dtype=np.float64)
    h4_pred = np.array([50.0, 50.0, 20.0, 10.0, 20.0, 20.0, 0.0, 30.0], dtype=np.float64)
    actual = np.array([85.0, 80.0, 30.0, 60.0, 25.0, 30.0, -10.0, 30.0], dtype=np.float64)
    # Residuals: +35 (severe), +30 (excluded), +10, +50 (severe), +5, +10, -10 (early), 0
    ts = pd.to_datetime(
        [
            "2026-01-01 07:00:00+05:30",
            "2026-01-01 07:30:00+05:30",
            "2026-01-02 07:00:00+05:30",
            "2026-01-02 07:30:00+05:30",
            "2026-01-01 08:00:00+05:30",
            "2026-01-02 08:00:00+05:30",
            "2026-01-01 08:30:00+05:30",
            "2026-01-02 08:30:00+05:30",
        ]
    ).tz_convert("Asia/Kolkata")
    route_frac = np.array([0.50, 0.0, 0.75, np.nan, 0.60, 0.0, 0.0, 0.80], dtype=np.float32)
    route_cov = np.array([1.0, 1.0, 1.0, np.nan, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    fog_a = np.array([1, 0, 1, 0, 1, 0, 0, 1], dtype=np.int8)
    fog_b_list = [2, 0, 2, None, 2, 0, 0, 2]

    inp_files_meta = []
    pred_files_meta = []

    for part_i, sl in enumerate((slice(0, 4), slice(4, 8))):
        # H5 inputs shard (explicit Arrow schema preserving nullable int8 & tz-aware timestamp)
        inp_tbl = pa.table(
            {
                "sample_id": pa.array(sample_ids[sl], type=pa.int64()),
                "journey_id": pa.array(journeys[sl], type=pa.string()),
                "train_no": pa.array(trains[sl], type=pa.string()),
                "current_station_code": pa.array(["NDLS"] * 4, type=pa.string()),
                "destination_station_code": pa.array(["CNB"] * 4, type=pa.string()),
                "current_zone": pa.array(["NR"] * 4, type=pa.string()),
                "destination_zone": pa.array(["NCR"] * 4, type=pa.string()),
                "current_delay_min": pa.array(curr_delay[sl], type=pa.float64()),
                "scheduled_segment_duration_min": pa.array(sched_dur[sl], type=pa.float64()),
                "prediction_timestamp_ist": pa.array(ts[sl], type=pa.timestamp("us", tz="Asia/Kolkata")),
                "fog_a": pa.array(fog_a[sl].tolist(), type=pa.int8()),
                "fog_b": pa.array(fog_b_list[sl], type=pa.int8()),
                "route_weather_coverage": pa.array(route_cov[sl].astype(np.float64), type=pa.float64()),
            }
        )
        inp_rel = f"validation/features/part-00{part_i}.parquet"
        inp_path = h5_inp_dir / inp_rel
        pq.write_table(inp_tbl, inp_path)
        inp_files_meta.append(
            {"path": inp_rel, "bytes": inp_path.stat().st_size, "sha256": sha256_file(inp_path), "rows": 4}
        )

        # H5 predictions shard
        h4_slice = h4_pred[sl].copy()
        if null_h4_pred and part_i == 0:
            h4_slice[0] = np.nan
        pred_tbl = pa.table(
            {
                "sample_id": pa.array(sample_ids[sl], type=pa.int64()),
                "m0": pa.array(curr_delay[sl], type=pa.float64()),
                "h4": pa.array(h4_slice, type=pa.float64()),
                "h5_a": pa.array(h4_slice, type=pa.float64()),
                "h5_b": pa.array(h4_slice, type=pa.float64()),
                "mask_a": pa.array(np.zeros(4, dtype=np.uint8), type=pa.uint8()),
                "mask_b": pa.array(np.zeros(4, dtype=np.uint8), type=pa.uint8()),
            }
        )
        pred_rel = f"validation/part-00{part_i}.parquet"
        pred_path = h5_pred_dir / pred_rel
        pq.write_table(pred_tbl, pred_path)
        pred_files_meta.append(
            {"path": pred_rel, "bytes": pred_path.stat().st_size, "sha256": sha256_file(pred_path), "rows": 4}
        )

        # Targets shard (optionally shuffled across/within partitions or dup+missing)
        t_idx = np.arange(sl.start, sl.stop)
        if shuffle_targets:
            t_idx = t_idx[::-1]
        t_sids = sample_ids[t_idx].copy()
        if dup_plus_missing_target and part_i == 0:
            # Replace second ID with first ID -> duplicate + missing with unchanged total count!
            t_sids[1] = t_sids[0]
        tgt_tbl = pa.table(
            {
                "sample_id": pa.array(t_sids, type=pa.int64()),
                "target_arrival_delay_min": pa.array(actual[t_idx], type=pa.float64()),
                "target_delay_change_min": pa.array(actual[t_idx] - curr_delay[t_idx], type=pa.float64()),
            }
        )
        tgt_name = f"00{1 - part_i if shuffle_targets else part_i}.parquet"
        pq.write_table(tgt_tbl, targets_dir / tgt_name)

        # Weather shards (explicit Arrow schema preserving nullable int8/int16)
        ff_tbl = pa.table(
            {
                "sample_id": pa.array(sample_ids[sl], type=pa.int64()),
                "curr_fog_wmo_flag": pa.array([0, 0, 1, 0], type=pa.int8()),
                "curr_potential_fog_flag": pa.array([0, 0, 1, 0], type=pa.int8()),
                "dest_eta_fog_wmo_flag": pa.array([1, 0, 1, 0], type=pa.int8()),
                "dest_eta_potential_fog_flag": pa.array(fog_a[sl].tolist(), type=pa.int8()),
                "endpoints_any_potential_fog_flag": pa.array(fog_a[sl].tolist(), type=pa.int8()),
                "endpoints_any_wmo_fog_flag": pa.array([1, 0, 1, 0], type=pa.int8()),
            }
        )
        pq.write_table(ff_tbl, w_out / "forecast_features" / "validation" / f"00{part_i}.parquet")

        rf_tbl = pa.table(
            {
                "sample_id": pa.array(sample_ids[sl], type=pa.int64()),
                "route_mid_temp_2m_c": pa.array([10.0, 12.0, 9.0, None], type=pa.float32()),
                "route_mid_fog_wmo_flag": pa.array([0, 0, 1, None], type=pa.int8()),
                "route_mid_potential_fog_flag": pa.array([1, 0, 1, None], type=pa.int8()),
                "route_max_humidity": pa.array([96.0, 75.0, 92.0, None], type=pa.float32()),
                "route_min_dewpoint_depression": pa.array([0.5, 5.0, 1.5, None], type=pa.float32()),
                "route_min_wind_speed": pa.array([4.0, 15.0, 8.0, None], type=pa.float32()),
                "route_fog_fraction": pa.array(route_frac[sl], type=pa.float32()),
                "route_max_consecutive_fog_points": pa.array(
                    [2 if np.isfinite(x) and x > 0 else (0 if np.isfinite(x) else None) for x in route_frac[sl]],
                    type=pa.int16(),
                ),
                "route_wmo_fog_fraction": pa.array(route_frac[sl], type=pa.float32()),
                "route_max_consecutive_wmo_fog_points": pa.array(
                    [1 if np.isfinite(x) and x > 0 else (0 if np.isfinite(x) else None) for x in route_frac[sl]],
                    type=pa.int16(),
                ),
                "route_weather_coverage": pa.array(route_cov[sl], type=pa.float32()),
            }
        )
        pq.write_table(rf_tbl, w_out / "route_features" / "validation" / f"00{part_i}.parquet")

        mf_tbl = pa.table(
            {
                "sample_id": pa.array(sample_ids[sl], type=pa.int64()),
                "curr_metar_available": pa.array([1, 1, 1, 0], type=pa.int8()),
                "curr_metar_visibility_m": pa.array([400.0, 3500.0, None, None], type=pa.float32()),
                "curr_metar_cavok_flag": pa.array([0, 0, 1, None], type=pa.int8()),
                "curr_metar_fg_flag": pa.array([1, 0, 0, None], type=pa.int8()),
                "dest_metar_available": pa.array([1, 0, 1, 0], type=pa.int8()),
                "dest_metar_visibility_m": pa.array([800.0, None, 4000.0, None], type=pa.float32()),
                "dest_metar_cavok_flag": pa.array([0, None, 0, None], type=pa.int8()),
                "dest_metar_fg_flag": pa.array([1, None, 0, None], type=pa.int8()),
            }
        )
        pq.write_table(mf_tbl, w_out / "metar_delta_30m" / "validation" / f"00{part_i}.parquet")

    write_json_strict(w_out / "feature_contract_v2.json", {"schema_version": "weather_v2.0"})
    write_json_strict(w_out / "validation_report.json", {"all_checks_passed": True})
    write_json_strict(w_out / "worked_examples.json", {})

    h5_inp_manifest = h5_inp_dir / "manifest.json"
    write_json_strict(
        h5_inp_manifest,
        {
            "status": "complete",
            "contract": "H5-v1",
            "release": "V2.2",
            "run_id": "h5_v1",
            "stage": "inputs",
            "data_id": "fixture_data_id",
            "h4_manifest_sha256": h4_manifest_sha,
            "upstream": {},
            "files": inp_files_meta,
            "provenance": {"weather_v2": {"selected_root": str(w_root)}},
        },
    )
    h5_inp_sha = sha256_file(h5_inp_manifest)

    write_json_strict(
        h5_pred_dir / "manifest.json",
        {
            "status": "complete",
            "contract": "H5-v1",
            "release": "V2.2",
            "run_id": "h5_v1",
            "stage": "predictions",
            "data_id": "fixture_data_id",
            "h4_manifest_sha256": h4_manifest_sha,
            "upstream": {"inputs": h5_inp_sha},
            "config": {"h4_variant": "H4_s1_k10", "h4_min_support": 1, "h4_k": 10.0},
            "files": pred_files_meta,
        },
    )

    return {
        "h4_dir": h4_dir,
        "h5_inputs_dir": h5_inp_dir,
        "h5_predictions_dir": h5_pred_dir,
        "targets_dir": targets_dir,
        "weather_root": w_root,
    }


class TestNeonResidualsSynthetic(unittest.TestCase):
    def test_residual_sign_severe_and_early_arrival(self) -> None:
        # actual=85, pred=50 -> +35 (severe); actual=80, pred=50 -> +30 (excluded); early arrival actual=-15, pred=-5 -> -10
        actual = np.array([85.0, 80.0, -15.0], dtype=np.float64)
        pred = np.array([50.0, 50.0, -5.0], dtype=np.float64)
        r = compute_residuals(actual, pred)
        np.testing.assert_allclose(r, [35.0, 30.0, -10.0])

        stats = compute_residual_stats(
            r,
            journey_codes=np.array([0, 1, 2], dtype=np.int32),
            train_codes=np.array([0, 0, 1], dtype=np.int32),
            date_codes=np.array([0, 0, 1], dtype=np.int16),
            total_population=3,
            table_name="t",
            group_label="g",
            sort_order=0,
        )
        self.assertEqual(stats["count_r_gt_30"], 1)  # +35 included, +30 strictly excluded
        self.assertAlmostEqual(stats["rate_r_gt_30"], 1.0 / 3.0)
        self.assertAlmostEqual(stats["mean_signed_residual_min"], (35.0 + 30.0 - 10.0) / 3.0)

    def test_exact_fraction_050_and_missing_vs_zero(self) -> None:
        frac = np.array([0.0, 0.50, np.nan], dtype=np.float64)
        cov = np.array([1.0, 1.0, np.nan], dtype=np.float64)

        f_codes, f_labels = route_fraction_bucket_codes(frac, cov, require_full_coverage=True)
        self.assertEqual(f_labels[f_codes[0]], "0")
        self.assertEqual(f_labels[f_codes[1]], "(0.25,0.50]")
        self.assertEqual(f_labels[f_codes[2]], "missing")

        p_codes, p_labels = primary_exposure_codes(frac, cov)
        self.assertEqual(p_labels[p_codes[0]], "full_cov_frac_0")
        self.assertEqual(p_labels[p_codes[1]], "full_cov_frac_ge_0.50")  # exact 0.50 enters >=0.50
        self.assertEqual(p_labels[p_codes[2]], "missing_or_no_intermediates")  # never merged with 0

    def test_duration_edge_239_99_vs_240(self) -> None:
        codes, labels = duration_bucket_codes(np.array([239.99, 240.0], dtype=np.float64))
        self.assertEqual(labels[codes[0]], "[120,240)m")
        self.assertEqual(labels[codes[1]], "[240,480)m")

    def test_metar_unavailable_vs_high_vis_and_cavok(self) -> None:
        avail = np.array([0, 1, 1, 1], dtype=np.float64)
        vis = np.array([np.nan, 4500.0, np.nan, 400.0], dtype=np.float64)
        cavok = np.array([np.nan, 0.0, 1.0, 0.0], dtype=np.float64)
        codes, labels = metar_visibility_bucket_codes(avail, vis, cavok)
        self.assertEqual(labels[codes[0]], "unavailable")
        self.assertEqual(labels[codes[1]], ">=3000m")
        self.assertEqual(labels[codes[2]], "cavok_ge_10000m")
        self.assertEqual(labels[codes[3]], "<500m")

    def test_unequal_journey_weights(self) -> None:
        # Journey 0 has 3 rows with |r|=10 (MAE=10); Journey 1 has 1 row with |r|=50 (MAE=50)
        # Pair MAE = (10+10+10+50)/4 = 20; Journey MAE = (10 + 50)/2 = 30
        abs_err = np.array([10.0, 10.0, 10.0, 50.0], dtype=np.float64)
        j_codes = np.array([0, 0, 0, 1], dtype=np.int32)
        self.assertAlmostEqual(float(np.mean(abs_err)), 20.0)
        self.assertAlmostEqual(compute_group_mae(abs_err, j_codes), 30.0)

    def test_matched_one_sided_stratum_known_weights_and_simpson_disappearance(self) -> None:
        # Stratum 0 (one-sided, only high): 2 rows with r=100 -> must be excluded!
        # Stratum 1 (unequal groups): 4 high (r=10), 1 zero (r=10) -> mass=min(4,1)=1; w_high=0.25 each, w_zero=1.0
        # Stratum 2 (unequal groups): 1 high (r=30), 4 zero (r=30) -> mass=min(1,4)=1; w_high=1.0, w_zero=0.25 each
        # Raw pooled mean: high=(200+40+30)/7 = 38.57 vs zero=(10+120)/5 = 26.0 -> apparent +12.57 effect!
        # Matched mean (strata 1 & 2, equal mass 1 each):
        #   high = (1*10 + 1*30)/2 = 20.0; zero = (1*10 + 1*30)/2 = 20.0 -> diff = 0.0 (apparent effect disappears!)
        r = np.array([100.0, 100.0, 10.0, 10.0, 10.0, 10.0, 10.0, 30.0, 30.0, 30.0, 30.0, 30.0])
        hi = np.array([True, True, True, True, True, True, False, True, False, False, False, False])
        lo = ~hi
        strata = np.array([0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2], dtype=np.int32)
        dates = np.zeros(r.size, dtype=np.int16)

        res = run_matched_stratification(
            residuals=r,
            high_mask=hi,
            zero_mask=lo,
            stratum_keys=(strata,),
            date_codes=dates,
            date_labels=("2026-01-01",),
            journey_codes=np.arange(r.size, dtype=np.int32),
            train_codes=strata,
            analysis_name="simpson_test",
        )
        self.assertEqual(res["total_strata"], 3)
        self.assertEqual(res["retained_strata"], 2)
        self.assertEqual(res["retained_high_pairs"], 5)
        self.assertEqual(res["retained_zero_pairs"], 5)
        self.assertAlmostEqual(res["total_matched_mass"], 2.0)
        self.assertGreater(res["raw_diff_mean_min"], 10.0)
        self.assertAlmostEqual(res["matched_diff_mean_min"], 0.0, places=10)
        self.assertAlmostEqual(res["matched_diff_mae_min"], 0.0, places=10)

        # Weighted quantile step check
        wq = weighted_quantile_step(np.array([10.0, 30.0]), np.array([1.0, 1.0]), 0.5)
        self.assertAlmostEqual(wq, 10.0)

    def test_no_overlap_null_handling(self) -> None:
        r = np.array([10.0, 20.0], dtype=np.float64)
        hi = np.array([True, False])
        lo = np.array([False, True])
        strata = np.array([0, 1], dtype=np.int32)
        res = run_matched_stratification(
            residuals=r,
            high_mask=hi,
            zero_mask=lo,
            stratum_keys=(strata,),
            date_codes=np.array([0, 0], dtype=np.int16),
            date_labels=("2026-01-01",),
            journey_codes=np.array([0, 1], dtype=np.int32),
            train_codes=strata,
            analysis_name="no_overlap",
        )
        self.assertEqual(res["retained_strata"], 0)
        self.assertIsNone(res["matched_diff_mean_min"])
        self.assertIsNone(res["matched_diff_median_min"])
        # Empty group stats return None metrics
        empty_stats = compute_residual_stats(
            np.array([], dtype=np.float64),
            np.array([], dtype=np.int32),
            np.array([], dtype=np.int32),
            np.array([], dtype=np.int16),
            total_population=10,
            table_name="t",
            group_label="empty",
            sort_order=0,
        )
        self.assertEqual(empty_stats["pairs"], 0)
        self.assertIsNone(empty_stats["pair_mae_min"])
        self.assertIsNone(empty_stats["rate_r_gt_30"])

    def test_single_influential_date_lodo(self) -> None:
        # 3 dates: Day 0 & Day 1 have 0 contrast (high=0, zero=0); Day 2 has huge contrast (high=100, zero=0)
        n = 12
        ds = ValidationDataset(
            sample_id=np.arange(n, dtype=np.int64),
            journey_codes=np.arange(n, dtype=np.int32),
            n_journeys=n,
            train_no=np.array(["10001"] * n, dtype=object),
            train_codes=np.zeros(n, dtype=np.int32),
            n_trains=1,
            date_codes=np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2], dtype=np.int16),
            date_labels=("2026-01-01", "2026-01-02", "2026-01-08"),
            ist_block_6h=np.zeros(n, dtype=np.int8),
            current_delay_min=np.zeros(n, dtype=np.float64),
            scheduled_segment_duration_min=np.full(n, 300.0, dtype=np.float64),
            actual_arrival_delay_min=np.zeros(n, dtype=np.float64),
            m0_pred=np.zeros(n, dtype=np.float64),
            h4_pred=np.zeros(n, dtype=np.float64),
            h5_a_pred=None,
            h5_b_pred=None,
            fog_a=np.zeros(n, dtype=np.float64),
            fog_b=np.zeros(n, dtype=np.float64),
            h5_route_weather_coverage=np.ones(n, dtype=np.float64),
            has_raw_weather=False,
            curr_fog_wmo_flag=None,
            curr_potential_fog_flag=None,
            dest_eta_fog_wmo_flag=None,
            dest_eta_potential_fog_flag=None,
            route_mid_temp_2m_c=None,
            route_max_humidity=None,
            route_min_dewpoint_depression=None,
            route_min_wind_speed=None,
            route_fog_fraction=None,
            route_max_consecutive_fog_points=None,
            route_wmo_fog_fraction=None,
            route_max_consecutive_wmo_fog_points=None,
            route_weather_coverage=None,
            curr_metar_available=None,
            curr_metar_visibility_m=None,
            curr_metar_cavok_flag=None,
            curr_metar_fg_flag=None,
            dest_metar_available=None,
            dest_metar_visibility_m=None,
            dest_metar_cavok_flag=None,
            dest_metar_fg_flag=None,
            input_audit={},
            input_fingerprint_sha256="x",
        )
        r = np.array([0, 0, 0, 0, 0, 0, 0, 0, 100, 100, 0, 0], dtype=np.float64)
        hi = np.array([True, True, False, False] * 3)
        lo = ~hi
        df, summary = compute_daily_sensitivity_and_lodo(ds, r, hi, lo)
        self.assertEqual(summary["lodo_ranges"]["diff_mean_signed_min"]["most_influential_date"], "2026-01-08")
        jan8_lodo_mean = float(df.loc[df["date_ist"] == "2026-01-08", "lodo_diff_mean_signed_min"].iloc[0])
        self.assertAlmostEqual(jan8_lodo_mean, 0.0)

    def test_end_to_end_shuffled_partitions_deterministic_rerun_and_interrupted_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fx1 = _build_synthetic_fixture(root / "fx1", shuffle_targets=False)
            fx2 = _build_synthetic_fixture(root / "fx2", shuffle_targets=True)
            out_base = root / "out"

            res1 = run_diagnostic(
                repo_root=root,
                run_id="run_clean",
                output_base_dir=out_base,
                h4_dir=fx1["h4_dir"],
                h5_inputs_dir=fx1["h5_inputs_dir"],
                h5_predictions_dir=fx1["h5_predictions_dir"],
                targets_dir=fx1["targets_dir"],
                weather_root=fx1["weather_root"],
                comparison_path=None,
                mode="fixture",
                create_review_zip=True,
                expected_h4_manifest_sha256=None,
                expected_data_id=None,
            )
            self.assertEqual(res1["status"], "complete")

            res2 = run_diagnostic(
                repo_root=root,
                run_id="run_shuffled",
                output_base_dir=out_base,
                h4_dir=fx2["h4_dir"],
                h5_inputs_dir=fx2["h5_inputs_dir"],
                h5_predictions_dir=fx2["h5_predictions_dir"],
                targets_dir=fx2["targets_dir"],
                weather_root=fx2["weather_root"],
                comparison_path=None,
                mode="fixture",
                create_review_zip=False,
                expected_h4_manifest_sha256=None,
                expected_data_id=None,
            )
            # CSV outputs must be byte-for-byte identical despite shuffled target partitions & rows
            for fn in ("coverage.csv", "residual_groups.csv", "matched_contrasts.csv", "daily_sensitivity.csv"):
                b1 = (out_base / "run_clean" / fn).read_bytes()
                b2 = (out_base / "run_shuffled" / fn).read_bytes()
                self.assertEqual(b1, b2, f"{fn} differed under shuffled partitions")

            # Deterministic rerun on exact same run_id + inputs reuses verified output cleanly
            res1_rerun = run_diagnostic(
                repo_root=root,
                run_id="run_clean",
                output_base_dir=out_base,
                h4_dir=fx1["h4_dir"],
                h5_inputs_dir=fx1["h5_inputs_dir"],
                h5_predictions_dir=fx1["h5_predictions_dir"],
                targets_dir=fx1["targets_dir"],
                weather_root=fx1["weather_root"],
                comparison_path=None,
                mode="fixture",
                create_review_zip=False,
                expected_h4_manifest_sha256=None,
                expected_data_id=None,
            )
            self.assertEqual(res1_rerun["status"], "reused_verified")

            # Interrupted/partial output directory (missing manifest.json) must fail closed
            partial_dir = out_base / "run_partial"
            partial_dir.mkdir(parents=True)
            (partial_dir / "coverage.csv").write_text("partial\n", encoding="utf-8")
            with self.assertRaises(PartialRunError):
                run_diagnostic(
                    repo_root=root,
                    run_id="run_partial",
                    output_base_dir=out_base,
                    h4_dir=fx1["h4_dir"],
                    h5_inputs_dir=fx1["h5_inputs_dir"],
                    h5_predictions_dir=fx1["h5_predictions_dir"],
                    targets_dir=fx1["targets_dir"],
                    weather_root=fx1["weather_root"],
                    comparison_path=None,
                    mode="fixture",
                    create_review_zip=False,
                    expected_h4_manifest_sha256=None,
                    expected_data_id=None,
                )

    def test_fail_closed_gates_dup_missing_invalid_hash_and_null_prediction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_base = root / "out"

            # 1. Duplicate + missing ID with unchanged row count
            fx_dup = _build_synthetic_fixture(root / "fx_dup", dup_plus_missing_target=True)
            with self.assertRaises(ContractError):
                run_diagnostic(
                    repo_root=root,
                    run_id="dup_test",
                    output_base_dir=out_base,
                    h4_dir=fx_dup["h4_dir"],
                    h5_inputs_dir=fx_dup["h5_inputs_dir"],
                    h5_predictions_dir=fx_dup["h5_predictions_dir"],
                    targets_dir=fx_dup["targets_dir"],
                    weather_root=fx_dup["weather_root"],
                    comparison_path=None,
                    mode="fixture",
                    create_review_zip=False,
                    expected_h4_manifest_sha256=None,
                    expected_data_id=None,
                )

            # 2. Invalid hash in H4 manifest
            fx_hash = _build_synthetic_fixture(root / "fx_hash", corrupt_h4_hash=True)
            with self.assertRaises(ContractError):
                run_diagnostic(
                    repo_root=root,
                    run_id="hash_test",
                    output_base_dir=out_base,
                    h4_dir=fx_hash["h4_dir"],
                    h5_inputs_dir=fx_hash["h5_inputs_dir"],
                    h5_predictions_dir=fx_hash["h5_predictions_dir"],
                    targets_dir=fx_hash["targets_dir"],
                    weather_root=fx_hash["weather_root"],
                    comparison_path=None,
                    mode="fixture",
                    create_review_zip=False,
                    expected_h4_manifest_sha256=None,
                    expected_data_id=None,
                )

            # 3. Null prediction in H5 predictions
            fx_null = _build_synthetic_fixture(root / "fx_null", null_h4_pred=True)
            with self.assertRaises(ContractError):
                run_diagnostic(
                    repo_root=root,
                    run_id="null_test",
                    output_base_dir=out_base,
                    h4_dir=fx_null["h4_dir"],
                    h5_inputs_dir=fx_null["h5_inputs_dir"],
                    h5_predictions_dir=fx_null["h5_predictions_dir"],
                    targets_dir=fx_null["targets_dir"],
                    weather_root=fx_null["weather_root"],
                    comparison_path=None,
                    mode="fixture",
                    create_review_zip=False,
                    expected_h4_manifest_sha256=None,
                    expected_data_id=None,
                )


if __name__ == "__main__":
    unittest.main()
