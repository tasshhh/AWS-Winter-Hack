"""Comprehensive synthetic unit and integration tests for opus_blends_v1."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

EXPERIMENT_DIR = Path(__file__).resolve().parents[1]
if str(EXPERIMENT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_DIR))

from gates import (
    CONTRACT_VERSION,
    GateError,
    PartialRunError,
    RELEASE_NAME,
    compute_chronological_split,
    sha256_file,
    write_json_strict,
)
from run import run_pipeline
from scoring import (
    blend_predictions,
    compute_e1_control,
    compute_metrics,
    compute_paired_journey_bootstrap,
    encode_groups,
    select_locked_winner,
)


def _write_parquet_shard(path: Path, df: pd.DataFrame, schema: pa.Schema) -> dict:
    table = pa.Table.from_pandas(df, schema=schema, preserve_index=False)
    pq.write_table(table, path)
    return {
        "bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
        "rows": int(len(df)),
    }


FEATURE_SCHEMA = pa.schema(
    [
        ("sample_id", pa.int64()),
        ("journey_id", pa.string()),
        ("train_no", pa.string()),
        ("prediction_timestamp_ist", pa.timestamp("us", tz="Asia/Kolkata")),
        ("current_delay_min", pa.float64()),
        ("scheduled_segment_duration_min", pa.float64()),
        ("fog_a", pa.int8()),
        ("fog_b", pa.int8()),
        ("route_weather_coverage", pa.float64()),
    ]
)

PRED_SCHEMA = pa.schema(
    [
        ("sample_id", pa.int64()),
        ("m0", pa.float64()),
        ("h4", pa.float64()),
        ("h5_a", pa.float64()),
        ("h5_b", pa.float64()),
        ("mask_a", pa.uint8()),
        ("mask_b", pa.uint8()),
    ]
)

TARGET_SCHEMA = pa.schema(
    [
        ("sample_id", pa.int64()),
        ("target_arrival_delay_min", pa.float64()),
        ("target_delay_change_min", pa.float64()),
        ("destination_reported_at_ist", pa.timestamp("us", tz="Asia/Kolkata")),
    ]
)

CONTEXT_SCHEMA = pa.schema(
    [
        ("sample_id", pa.int64()),
        ("journey_id", pa.string()),
        ("train_no", pa.string()),
        ("prediction_timestamp_ist", pa.timestamp("us", tz="Asia/Kolkata")),
        ("current_delay_min", pa.float64()),
        ("scheduled_segment_duration_min", pa.float64()),
    ]
)

COMP_SCHEMA = pa.schema(
    [
        ("sample_id", pa.int64()),
        ("journey_id", pa.int64()),
        ("train_no", pa.string()),
        ("actual_delay_min", pa.float64()),
        ("M0_predicted_delay_min", pa.float64()),
        ("H4_s1_k10_predicted_delay_min", pa.float64()),
        ("g1_v1", pa.float64()),
    ]
)


def build_synthetic_fixture(
    root: Path,
    *,
    shuffle_shards: bool = False,
    perturb_late_actual: float = 0.0,
    include_comparison: bool = True,
    wrong_units: bool = False,
    zero_mask_violation: bool = False,
    null_prediction: bool = False,
    dup_and_missing_id: bool = False,
    tamper_hash: bool = False,
) -> dict[str, Path]:
    """Create a complete miniature V2.2 + H5-v1 fixture on disk with controllable edge cases."""
    h4_dir = root / "models" / "historical" / "artifacts" / "v1"
    inputs_dir = root / "models" / "weather" / "local" / "inputs" / "h5_v1"
    preds_dir = root / "models" / "weather" / "local" / "predictions" / "h5_v1"
    targets_dir = root / "V2.2" / "Release" / "targets" / "validation"
    context_dir = root / "V2.2" / "Release" / "context" / "validation"
    comp_dir = root / "models" / "gradient_boosting" / "local" / "evaluation" / "g1_g4_v1"

    for d in (
        h4_dir,
        inputs_dir / "validation" / "features",
        preds_dir / "validation",
        targets_dir,
        context_dir,
        comp_dir,
    ):
        d.mkdir(parents=True, exist_ok=True)

    # H4 manifest
    h4_manifest = {
        "contract_version": "3B-v1",
        "release": RELEASE_NAME,
        "split": "train",
        "training_rows": 100,
    }
    h4_sha = write_json_strict(h4_dir / "manifest.json", h4_manifest)

    # Construct rows spanning:
    # - Early journeys (unequal pair counts: J1 has 3 rows, J2 has 1 row, J3 has 2 rows; includes negative delay & active-unchanged)
    # - Crossing journey J_CROSS (predictions Jan 7 23:00 and Jan 8 01:00)
    # - Late-label journey J_LATE_LBL (prediction Jan 7 23:30, reported Jan 8 00:05)
    # - Midnight boundary journey J_MID (prediction exactly 2026-01-08 00:00:00+05:30 -> belongs to LATE)
    # - Late journeys (J4, J5, J6 including trains 12003, 12004, leading-zero 01025, r==30 and r>30)
    rows = [
        # Early J1 (train 01025, 3 rows)
        dict(sid=101, jid="01025|2026-01-02", tno="01025", pts="2026-01-02 06:00:00+05:30", rts="2026-01-02 08:00:00+05:30", cur=-5.0, dur=120.0, fa=0, fb=0, cov=1.0, h4=-2.0, h5a=-1.0, h5b=1.0, ma=31, mb=31, g1=-3.0, act=0.0),
        dict(sid=102, jid="01025|2026-01-02", tno="01025", pts="2026-01-02 07:00:00+05:30", rts="2026-01-02 11:00:00+05:30", cur=10.0, dur=250.0, fa=1, fb=2, cov=0.5, h4=20.0, h5a=28.0, h5b=30.0, ma=31, mb=31, g1=22.0, act=25.0),
        dict(sid=103, jid="01025|2026-01-02", tno="01025", pts="2026-01-02 07:30:00+05:30", rts="2026-01-02 12:00:00+05:30", cur=130.0, dur=300.0, fa=1, fb=1, cov=1.0, h4=140.0, h5a=140.0, h5b=150.0, ma=16, mb=31, g1=138.0, act=145.0),
        # Early J2 (train 12004, 1 row; fallback mask_b=0)
        dict(sid=104, jid="12004|2026-01-03", tno="12004", pts="2026-01-03 09:00:00+05:30", rts="2026-01-03 10:30:00+05:30", cur=40.0, dur=90.0, fa=0, fb=None, cov=None, h4=40.0, h5a=44.0, h5b=40.0, ma=31, mb=0, g1=42.0, act=43.0),
        # Early J3 (train 12003, 2 rows)
        dict(sid=105, jid="12003|2026-01-05", tno="12003", pts="2026-01-05 14:00:00+05:30", rts="2026-01-05 18:00:00+05:30", cur=15.0, dur=240.0, fa=1, fb=2, cov=1.0, h4=20.0, h5a=30.0, h5b=35.0, ma=31, mb=31, g1=24.0, act=26.0),
        dict(sid=106, jid="12003|2026-01-05", tno="12003", pts="2026-01-05 15:00:00+05:30", rts="2026-01-05 19:00:00+05:30", cur=20.0, dur=260.0, fa=0, fb=0, cov=1.0, h4=22.0, h5a=22.0, h5b=24.0, ma=8, mb=8, g1=21.0, act=22.0),
        # Crossing journey (pred spans Jan 7 and Jan 8) -> EXCLUDED
        dict(sid=201, jid="12004|2026-01-07C", tno="12004", pts="2026-01-07 23:00:00+05:30", rts="2026-01-08 01:00:00+05:30", cur=50.0, dur=120.0, fa=1, fb=1, cov=1.0, h4=55.0, h5a=60.0, h5b=65.0, ma=31, mb=31, g1=56.0, act=90.0),
        dict(sid=202, jid="12004|2026-01-07C", tno="12004", pts="2026-01-08 00:30:00+05:30", rts="2026-01-08 02:30:00+05:30", cur=55.0, dur=120.0, fa=1, fb=1, cov=1.0, h4=60.0, h5a=65.0, h5b=70.0, ma=31, mb=31, g1=61.0, act=95.0),
        # Late-label journey (pred Jan 7 23:30, reported Jan 8 00:05) -> EXCLUDED
        dict(sid=203, jid="12003|2026-01-07L", tno="12003", pts="2026-01-07 23:30:00+05:30", rts="2026-01-08 00:05:00+05:30", cur=30.0, dur=35.0, fa=0, fb=0, cov=1.0, h4=32.0, h5a=34.0, h5b=35.0, ma=31, mb=31, g1=33.0, act=36.0),
        # Late J_MID (exact midnight 2026-01-08 00:00:00+05:30 -> LATE)
        dict(sid=301, jid="01025|2026-01-08", tno="01025", pts="2026-01-08 00:00:00+05:30", rts="2026-01-08 04:00:00+05:30", cur=-10.0, dur=240.0, fa=0, fb=0, cov=1.0, h4=-5.0, h5a=-3.0, h5b=-2.0, ma=31, mb=31, g1=-4.0, act=-4.0 + perturb_late_actual),
        # Late J4 (train 12004, 2 rows: exact r==30 and r>30 test)
        dict(sid=302, jid="12004|2026-01-09", tno="12004", pts="2026-01-09 06:00:00+05:30", rts="2026-01-09 10:00:00+05:30", cur=120.0, dur=240.0, fa=1, fb=2, cov=0.6, h4=130.0, h5a=135.0, h5b=140.0, ma=31, mb=31, g1=132.0, act=160.0 + perturb_late_actual),  # r_h4 == 30.0
        dict(sid=303, jid="12004|2026-01-09", tno="12004", pts="2026-01-09 07:00:00+05:30", rts="2026-01-09 11:00:00+05:30", cur=125.0, dur=260.0, fa=1, fb=2, cov=0.6, h4=135.0, h5a=145.0, h5b=150.0, ma=31, mb=31, g1=138.0, act=166.0 + perturb_late_actual),  # r_h4 == 31.0
        # Late J5 (train 12003, 2 rows; one fallback mask_b=0, one active-unchanged)
        dict(sid=304, jid="12003|2026-01-10", tno="12003", pts="2026-01-10 08:00:00+05:30", rts="2026-01-10 11:00:00+05:30", cur=20.0, dur=180.0, fa=0, fb=None, cov=None, h4=25.0, h5a=25.0, h5b=25.0, ma=16, mb=0, g1=26.0, act=27.0 + perturb_late_actual),
        dict(sid=305, jid="12003|2026-01-10", tno="12003", pts="2026-01-10 09:00:00+05:30", rts="2026-01-10 13:00:00+05:30", cur=30.0, dur=240.0, fa=1, fb=1, cov=1.0, h4=35.0, h5a=40.0, h5b=45.0, ma=31, mb=31, g1=36.0, act=42.0 + perturb_late_actual),
    ]

    if zero_mask_violation:
        # Row sid=104 has mb=0; make h5b differ from h4
        rows[3]["h5b"] = rows[3]["h4"] + 2.5

    if null_prediction:
        rows[0]["h5a"] = float("nan")

    full_df = pd.DataFrame(rows)
    full_df["pts"] = pd.to_datetime(full_df["pts"])
    full_df["rts"] = pd.to_datetime(full_df["rts"])

    # Split into 2 partitions; optionally shuffle partition order and internal row order
    part0 = full_df.iloc[:7].copy()
    part1 = full_df.iloc[7:].copy()
    if shuffle_shards:
        part0 = part0.iloc[::-1].reset_index(drop=True)
        part1 = part1.sample(frac=1.0, random_state=99).reset_index(drop=True)
        parts_feat = [("part-001.parquet", part1), ("part-000.parquet", part0)]
        parts_pred = [("part-000.parquet", part0.sample(frac=1.0, random_state=7)), ("part-001.parquet", part1)]
        parts_targ = [("001.parquet", part1.sample(frac=1.0, random_state=11)), ("000.parquet", part0)]
        parts_ctx = [("000.parquet", part0), ("001.parquet", part1.iloc[::-1])]
    else:
        parts_feat = [("part-000.parquet", part0), ("part-001.parquet", part1)]
        parts_pred = [("part-000.parquet", part0), ("part-001.parquet", part1)]
        parts_targ = [("000.parquet", part0), ("001.parquet", part1)]
        parts_ctx = [("000.parquet", part0), ("001.parquet", part1)]

    feat_entries = []
    for fname, pdf in parts_feat:
        fdf = pd.DataFrame(
            {
                "sample_id": pdf["sid"].astype(np.int64),
                "journey_id": pdf["jid"].astype(str),
                "train_no": pdf["tno"].astype(str),
                "prediction_timestamp_ist": pdf["pts"],
                "current_delay_min": pdf["cur"].astype(np.float64),
                "scheduled_segment_duration_min": pdf["dur"].astype(np.float64),
                "fog_a": pd.array(pdf["fa"], dtype="Int8"),
                "fog_b": pd.array(pdf["fb"], dtype="Int8"),
                "route_weather_coverage": pdf["cov"].astype(np.float64),
            }
        )
        meta = _write_parquet_shard(inputs_dir / "validation" / "features" / fname, fdf, FEATURE_SCHEMA)
        feat_entries.append({"path": f"validation/features/{fname}", **meta})

    data_id = "synthetic_data_id_0001"
    inputs_manifest = {
        "status": "complete",
        "contract": CONTRACT_VERSION,
        "release": RELEASE_NAME,
        "run_id": "h5_v1",
        "stage": "inputs",
        "data_id": data_id,
        "h4_manifest_sha256": h4_sha,
        "upstream": {},
        "files": feat_entries,
    }
    in_sha = write_json_strict(inputs_dir / "manifest.json", inputs_manifest)

    pred_entries = []
    for fname, pdf in parts_pred:
        p_sids = pdf["sid"].to_numpy(dtype=np.int64).copy()
        if dup_and_missing_id and fname == "part-000.parquet":
            # Replace second ID with first ID: same row count, 1 duplicate + 1 missing
            p_sids[1] = p_sids[0]
        pdf_out = pd.DataFrame(
            {
                "sample_id": p_sids,
                "m0": pdf["cur"].astype(np.float64),
                "h4": pdf["h4"].astype(np.float64),
                "h5_a": pdf["h5a"].astype(np.float64),
                "h5_b": pdf["h5b"].astype(np.float64),
                "mask_a": pdf["ma"].astype(np.uint8),
                "mask_b": pdf["mb"].astype(np.uint8),
            }
        )
        meta = _write_parquet_shard(preds_dir / "validation" / fname, pdf_out, PRED_SCHEMA)
        if tamper_hash and fname == "part-000.parquet":
            meta["sha256"] = "0" * 64
        pred_entries.append({"path": f"validation/{fname}", **meta})

    preds_manifest = {
        "status": "complete",
        "contract": CONTRACT_VERSION,
        "release": RELEASE_NAME,
        "run_id": "h5_v1",
        "stage": "predictions",
        "data_id": data_id,
        "h4_manifest_sha256": h4_sha,
        "upstream": {"inputs": in_sha},
        "config": {"h4_variant": "H4_s1_k10"},
        "files": pred_entries,
    }
    write_json_strict(preds_dir / "manifest.json", preds_manifest)

    for fname, pdf in parts_targ:
        chg = (pdf["act"] - pdf["cur"]).astype(np.float64)
        if wrong_units:
            chg = chg * 60.0  # seconds instead of minutes
        tdf = pd.DataFrame(
            {
                "sample_id": pdf["sid"].astype(np.int64),
                "target_arrival_delay_min": pdf["act"].astype(np.float64),
                "target_delay_change_min": chg,
                "destination_reported_at_ist": pdf["rts"],
            }
        )
        _write_parquet_shard(targets_dir / fname, tdf, TARGET_SCHEMA)

    for fname, pdf in parts_ctx:
        cdf = pd.DataFrame(
            {
                "sample_id": pdf["sid"].astype(np.int64),
                "journey_id": pdf["jid"].astype(str),
                "train_no": pdf["tno"].astype(str),
                "prediction_timestamp_ist": pdf["pts"],
                "current_delay_min": pdf["cur"].astype(np.float64),
                "scheduled_segment_duration_min": pdf["dur"].astype(np.float64),
            }
        )
        _write_parquet_shard(context_dir / fname, cdf, CONTEXT_SCHEMA)

    comp_path = comp_dir / "comparison.parquet"
    if include_comparison:
        comp_df = pd.DataFrame(
            {
                "sample_id": full_df["sid"].astype(np.int64),
                "journey_id": np.arange(len(full_df), dtype=np.int64),
                "train_no": full_df["tno"].astype(str),
                "actual_delay_min": full_df["act"].astype(np.float64),
                "M0_predicted_delay_min": full_df["cur"].astype(np.float64),
                "H4_s1_k10_predicted_delay_min": full_df["h4"].astype(np.float64),
                "g1_v1": full_df["g1"].astype(np.float64),
            }
        )
        if shuffle_shards:
            comp_df = comp_df.sample(frac=1.0, random_state=5).reset_index(drop=True)
        _write_parquet_shard(comp_path, comp_df, COMP_SCHEMA)

    return {
        "repo_root": root,
        "output_root": root / "out_local",
        "comparison_path": comp_path,
    }


class OpusBlendsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="opus_blends_test_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_01_endpoints_and_40_70_example(self) -> None:
        b = np.array([40.0, -10.0, 0.0], dtype=np.float64)
        w = np.array([70.0, 20.0, 15.0], dtype=np.float64)
        np.testing.assert_array_equal(blend_predictions(b, w, 0.0), b)
        np.testing.assert_array_equal(blend_predictions(b, w, 1.0), w)
        p010 = blend_predictions(b, w, 0.10)
        self.assertAlmostEqual(float(p010[0]), 43.0, places=12)
        self.assertAlmostEqual(float(p010[1]), -7.0, places=12)

    def test_02_e1_control_algebraic_identity(self) -> None:
        h4 = np.array([10.0, 40.0, -5.0])
        g1 = np.array([14.0, 30.0, -1.0])
        e1 = 0.5 * (h4 + g1)
        w = np.array([10.0, 70.0, 5.0])  # row 0 is fallback (w == h4)
        for alpha in (0.0, 0.05, 0.10, 0.25, 0.50, 1.0):
            p = blend_predictions(e1, w, alpha)
            c = compute_e1_control(e1, h4, alpha)
            np.testing.assert_allclose(p - c, alpha * (w - h4), atol=1e-12, rtol=0.0)
            # On fallback row 0 where W == H4, P must equal C exactly even though P != E1
            self.assertAlmostEqual(float(p[0]), float(c[0]), places=12)

    def test_03_tie_rule_and_alpha_zero_canonicalisation(self) -> None:
        candidates = [
            {"reference": "H4", "weather_variant": "H5-B", "alpha": 0.10, "candidate_id": "H4/H5-B/0.10", "pair_mae": 10.0, "gain_vs_own_ref_min": 0.0, "gain_vs_own_ref_sec": 0.0, "pair_count": 10, "journey_count": 2, "train_count": 1},
            {"reference": "H4", "weather_variant": "H5-A", "alpha": 0.10, "candidate_id": "H4/H5-A/0.10", "pair_mae": 10.0 + 5e-9, "gain_vs_own_ref_min": 0.0, "gain_vs_own_ref_sec": 0.0, "pair_count": 10, "journey_count": 2, "train_count": 1},
            {"reference": "H4", "weather_variant": "H5-B", "alpha": 0.05, "candidate_id": "H4/H5-B/0.05", "pair_mae": 10.0 + 8e-9, "gain_vs_own_ref_min": 0.0, "gain_vs_own_ref_sec": 0.0, "pair_count": 10, "journey_count": 2, "train_count": 1},
        ]
        # Smaller alpha wins within 1e-8
        w1 = select_locked_winner(candidates)
        self.assertEqual(w1["selected_id"], "H4/H5-B/0.05")
        # Same alpha tie -> H5-A before H5-B
        w2 = select_locked_winner(candidates[:2])
        self.assertEqual(w2["selected_id"], "H4/H5-A/0.10")
        # Alpha 0 within 1e-8 canonicalises to reference
        c_with_zero = candidates + [
            {"reference": "H4", "weather_variant": "none", "alpha": 0.0, "candidate_id": "H4", "pair_mae": 10.0 + 9e-9, "gain_vs_own_ref_min": 0.0, "gain_vs_own_ref_sec": 0.0, "pair_count": 10, "journey_count": 2, "train_count": 1},
        ]
        w3 = select_locked_winner(c_with_zero)
        self.assertEqual(w3["selected_id"], "H4")
        self.assertEqual(w3["alpha"], 0.0)
        self.assertEqual(w3["weather_variant"], "none")

    def test_04_unequal_journey_weights_strict_gt30_and_negative_delays(self) -> None:
        # Journey A has 3 rows with AE=10; Journey B has 1 row with AE=30 -> pair MAE=15, journey MAE=(10+30)/2=20
        actual = np.array([-20.0, 10.0, 10.0, 40.0], dtype=np.float64)
        pred = np.array([-10.0, 0.0, 0.0, 10.0], dtype=np.float64)  # r = [-10, +10, +10, +30.0]
        jids = np.array(["JA", "JA", "JA", "JB"], dtype=object)
        tnos = np.array(["01001", "01001", "01001", "01002"], dtype=object)
        jc, _, jcnt = encode_groups(jids)
        tc, _, tcnt = encode_groups(tnos)
        m = compute_metrics(actual, pred, jc, jcnt, tc, tcnt)
        self.assertAlmostEqual(m["pair_mae"], 15.0, places=12)
        self.assertAlmostEqual(m["journey_mae"], 20.0, places=12)
        # r == +30.0 must NOT count as strictly r > 30
        self.assertEqual(m["underpred_gt_30_count"], 0)
        # Perturb row 3 to r = 30.0001 -> must count as 1
        actual2 = actual.copy()
        actual2[3] = 40.0001
        m2 = compute_metrics(actual2, pred, jc, jcnt, tc, tcnt)
        self.assertEqual(m2["underpred_gt_30_count"], 1)

    def test_05_chronology_midnight_crossing_and_late_label(self) -> None:
        sids = np.array([1, 2, 3, 4, 5], dtype=np.int64)
        jids = np.array(["J_EARLY", "J_CROSS", "J_CROSS", "J_LATE_LBL", "J_MID"], dtype=object)
        pts = pd.to_datetime(
            [
                "2026-01-07 22:00:00+05:30",
                "2026-01-07 23:00:00+05:30",
                "2026-01-08 01:00:00+05:30",
                "2026-01-07 23:30:00+05:30",
                "2026-01-08 00:00:00+05:30",
            ]
        ).tz_convert("Asia/Kolkata").astype("datetime64[ns, Asia/Kolkata]").asi8
        rts = pd.to_datetime(
            [
                "2026-01-07 23:59:59+05:30",
                "2026-01-08 00:30:00+05:30",
                "2026-01-08 02:30:00+05:30",
                "2026-01-08 00:00:00+05:30",  # reported exactly at Jan 8 00:00 -> late label
                "2026-01-08 02:00:00+05:30",
            ]
        ).tz_convert("Asia/Kolkata").astype("datetime64[ns, Asia/Kolkata]").asi8

        res = compute_chronological_split(sample_ids=sids, journey_ids=jids, pred_ts_ns=pts, rep_ts_ns=rts)
        self.assertEqual(res["summary"]["early_journeys"], 1)
        self.assertEqual(res["summary"]["late_journeys"], 1)  # J_MID belongs to late
        self.assertEqual(res["summary"]["excluded_journeys"], 2)  # J_CROSS and J_LATE_LBL
        self.assertEqual(res["summary"]["exclusion_reasons"]["predictions_cross_jan8"]["journeys"], 1)
        self.assertEqual(res["summary"]["exclusion_reasons"]["late_label_after_jan8"]["journeys"], 1)
        self.assertEqual(res["summary"]["shared_sample_ids_early_vs_late"], 0)
        self.assertEqual(res["summary"]["shared_journey_ids_early_vs_late"], 0)

    def test_06_deterministic_bootstrap_and_identical_zero_interval(self) -> None:
        actual = np.array([10.0, 25.0, 30.0, 50.0, 12.0, 8.0])
        ref = np.array([12.0, 20.0, 25.0, 40.0, 15.0, 10.0])
        cand = np.array([11.0, 22.0, 26.0, 42.0, 14.0, 9.0])
        jids = np.array(["J1", "J1", "J2", "J3", "J3", "J3"], dtype=object)

        df1 = compute_paired_journey_bootstrap(
            actual=actual,
            comparisons=[
                ("cand_vs_ref", "C", "R", cand, ref),
                ("same_vs_same", "R", "R", ref, ref),
            ],
            journey_ids=jids,
            n_replicates=200,
            seed=42,
        )
        df2 = compute_paired_journey_bootstrap(
            actual=actual,
            comparisons=[
                ("cand_vs_ref", "C", "R", cand, ref),
                ("same_vs_same", "R", "R", ref, ref),
            ],
            journey_ids=jids,
            n_replicates=200,
            seed=42,
        )
        pd.testing.assert_frame_equal(df1, df2)
        same_row = df1[df1["comparison"] == "same_vs_same"].iloc[0]
        self.assertEqual(float(same_row["pair_gain_min"]), 0.0)
        self.assertEqual(float(same_row["pair_ci_low_min"]), 0.0)
        self.assertEqual(float(same_row["pair_ci_high_min"]), 0.0)
        self.assertEqual(float(same_row["journey_gain_min"]), 0.0)
        self.assertEqual(float(same_row["journey_ci_low_min"]), 0.0)
        self.assertEqual(float(same_row["journey_ci_high_min"]), 0.0)

    def test_07_e2e_synthetic_shuffled_invariant_selection_and_rerun(self) -> None:
        fx_a = build_synthetic_fixture(self.tmp / "a", shuffle_shards=False, perturb_late_actual=0.0)
        res_a = run_pipeline(
            repo_root=fx_a["repo_root"],
            run_id="syn_a",
            mode="synthetic",
            output_root=fx_a["output_root"],
            bootstrap_replicates=100,
        )
        self.assertEqual(res_a["status"], "complete")
        self.assertFalse(res_a["reused"])

        # Shuffled partitions + perturbed late labels -> selection.json decisions MUST be identical
        fx_b = build_synthetic_fixture(self.tmp / "b", shuffle_shards=True, perturb_late_actual=50.0)
        res_b = run_pipeline(
            repo_root=fx_b["repo_root"],
            run_id="syn_b",
            mode="synthetic",
            output_root=fx_b["output_root"],
            bootstrap_replicates=100,
        )
        sel_a = json.loads((fx_a["output_root"] / "syn_a" / "selection.json").read_text(encoding="utf-8"))
        sel_b = json.loads((fx_b["output_root"] / "syn_b" / "selection.json").read_text(encoding="utf-8"))
        self.assertEqual(sel_a["decisions"], sel_b["decisions"])

        # Verify nonzero mask with identical prediction reported separately from changed rows
        audit_a = json.loads((fx_a["output_root"] / "syn_a" / "input_audit.json").read_text(encoding="utf-8"))
        ma_a = audit_a["mask_and_adjustment_audit"]["H5-A"]
        self.assertGreater(ma_a["active_unchanged_pairs"], 0)
        self.assertGreater(ma_a["eligible_active_pairs"], ma_a["changed_pairs"])

        # Shuffled with zero perturbation -> exact deterministic grid parity
        fx_c = build_synthetic_fixture(self.tmp / "c", shuffle_shards=True, perturb_late_actual=0.0)
        run_pipeline(
            repo_root=fx_c["repo_root"],
            run_id="syn_c",
            mode="synthetic",
            output_root=fx_c["output_root"],
            bootstrap_replicates=100,
        )
        grid_a = pd.read_csv(fx_a["output_root"] / "syn_a" / "grid.csv")
        grid_c = pd.read_csv(fx_c["output_root"] / "syn_c" / "grid.csv")
        pd.testing.assert_frame_equal(grid_a, grid_c)

        # Deterministic rerun on same target_dir -> reuses verified identical run
        res_reuse = run_pipeline(
            repo_root=fx_a["repo_root"],
            run_id="syn_a",
            mode="synthetic",
            output_root=fx_a["output_root"],
            bootstrap_replicates=100,
        )
        self.assertTrue(res_reuse["reused"])

    def test_08_missing_e1_continues_h4_only(self) -> None:
        fx = build_synthetic_fixture(self.tmp / "no_e1", include_comparison=False)
        res = run_pipeline(
            repo_root=fx["repo_root"],
            run_id="syn_no_e1",
            mode="synthetic",
            output_root=fx["output_root"],
            bootstrap_replicates=50,
        )
        self.assertEqual(res["status"], "partial")
        sel = json.loads((fx["output_root"] / "syn_no_e1" / "selection.json").read_text(encoding="utf-8"))
        self.assertEqual(list(sel["decisions"].keys()), ["H4"])

    def test_09_wrong_units_rejected(self) -> None:
        fx = build_synthetic_fixture(self.tmp / "units", wrong_units=True)
        with self.assertRaises(GateError):
            run_pipeline(repo_root=fx["repo_root"], run_id="r", mode="synthetic", output_root=fx["output_root"])

    def test_10_zero_mask_parity_violation_rejected(self) -> None:
        fx = build_synthetic_fixture(self.tmp / "zmask", zero_mask_violation=True)
        with self.assertRaises(GateError):
            run_pipeline(repo_root=fx["repo_root"], run_id="r", mode="synthetic", output_root=fx["output_root"])

    def test_11_null_prediction_rejected(self) -> None:
        fx = build_synthetic_fixture(self.tmp / "nullp", null_prediction=True)
        with self.assertRaises(GateError):
            run_pipeline(repo_root=fx["repo_root"], run_id="r", mode="synthetic", output_root=fx["output_root"])

    def test_12_duplicate_plus_missing_id_same_row_count_rejected(self) -> None:
        fx = build_synthetic_fixture(self.tmp / "dupid", dup_and_missing_id=True)
        with self.assertRaises(GateError):
            run_pipeline(repo_root=fx["repo_root"], run_id="r", mode="synthetic", output_root=fx["output_root"])

    def test_13_invalid_hash_rejected(self) -> None:
        fx = build_synthetic_fixture(self.tmp / "badhash", tamper_hash=True)
        with self.assertRaises(GateError):
            run_pipeline(repo_root=fx["repo_root"], run_id="r", mode="synthetic", output_root=fx["output_root"])

    def test_14_interrupted_partial_output_never_overwritten(self) -> None:
        fx = build_synthetic_fixture(self.tmp / "partial")
        partial_dir = fx["output_root"] / "syn_partial"
        partial_dir.mkdir(parents=True, exist_ok=True)
        (partial_dir / "grid.csv").write_text("incomplete\n", encoding="utf-8")
        with self.assertRaises(PartialRunError):
            run_pipeline(
                repo_root=fx["repo_root"],
                run_id="syn_partial",
                mode="synthetic",
                output_root=fx["output_root"],
            )


if __name__ == "__main__":
    unittest.main()
