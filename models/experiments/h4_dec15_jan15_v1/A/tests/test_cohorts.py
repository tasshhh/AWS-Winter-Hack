"""Comprehensive synthetic and contract tests for Agent A (cohorts, leakage, boundaries, adapter)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from models.experiments.h4_dec15_jan15_v1.A.adapter import CohortAdapter, load_cohort_adapter
from models.experiments.h4_dec15_jan15_v1.A.cohorts import BuildConfig, build_cohorts, build_review_zip
from models.experiments.h4_dec15_jan15_v1.A.contract import (
    COHORT_NAMES,
    H4_FEATURE_COLUMNS,
    INDEX_ARROW_SCHEMA,
    IST_TZ_NAME,
    LABEL_COLUMNS,
    CohortContractError,
    assert_path_allowed,
    sha256_int64_le,
)

ORIGIN_DATE = pd.Timestamp("2025-12-01")


def _ts(iso_str: str) -> pd.Timestamp:
    return pd.Timestamp(iso_str).tz_convert(IST_TZ_NAME)


def _make_sample_row(
    *,
    train_no: str,
    journey_date: str,
    trig_seq: int,
    dest_seq: int,
    curr_actual_ist: str,
    pred_ist: str,
    dest_actual_ist: str,
    dest_rep_ist: str,
    current_delay_min: float = 10.0,
    sched_duration_min: float = 60.0,
    target_arrival_delay_min: float = 15.0,
    train_type: str = "MAIL/EXPRESS",
    train_type_normalized: str = "MEX",
    curr_stn: str = "NDLS",
    dest_stn: str = "CNB",
    curr_zone: str = "NR",
    dest_zone: str = "NCR",
    sample_id_override: int | None = None,
    dest_event_id_tgt_override: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    day_offset = int((pd.Timestamp(journey_date) - ORIGIN_DATE).days)
    journey_key = int(train_no) * 100 + day_offset
    trigger_key = journey_key * 1000 + trig_seq
    sample_id = (
        sample_id_override if sample_id_override is not None else trigger_key * 1000 + dest_seq
    )
    journey_id = f"{train_no}|{journey_date}"
    trigger_id = f"{journey_id}|{curr_stn}|{trig_seq}"
    dest_event_id = f"{journey_id}|{dest_stn}|{dest_seq}"

    curr_act = _ts(curr_actual_ist)
    pred = _ts(pred_ist)
    dest_act = _ts(dest_actual_ist)
    dest_rep = _ts(dest_rep_ist)

    ctx = {
        "sample_id": np.int64(sample_id),
        "journey_id": journey_id,
        "trigger_id": trigger_id,
        "destination_event_id": dest_event_id,
        "train_no": train_no,
        "journey_date": journey_date,
        "train_type": train_type,
        "train_type_normalized": train_type_normalized,
        "current_station_code": curr_stn,
        "destination_station_code": dest_stn,
        "current_zone": curr_zone,
        "destination_zone": dest_zone,
        "current_original_seq": np.int64(trig_seq),
        "destination_original_seq": np.int64(dest_seq),
        "prediction_timestamp_ist": pred,
        "current_scheduled_arrival_ist": curr_act - pd.Timedelta(minutes=current_delay_min),
        "current_actual_arrival_ist": curr_act,
        "destination_scheduled_arrival_ist": dest_act - pd.Timedelta(minutes=target_arrival_delay_min),
        "current_delay_min": float(current_delay_min),
        "reporting_latency_min": float((pred - curr_act).total_seconds() / 60.0),
        "suspicious_arrival": False,
        "scheduled_remaining_min": float((dest_act - pred).total_seconds() / 60.0 - target_arrival_delay_min),
        "scheduled_segment_duration_min": float(sched_duration_min),
        "weather_mapping_valid": True,
    }
    tgt = {
        "sample_id": np.int64(sample_id),
        "destination_event_id": dest_event_id_tgt_override or dest_event_id,
        "destination_actual_arrival_ist": dest_act,
        "destination_reported_at_ist": dest_rep,
        "target_arrival_delay_min": float(target_arrival_delay_min),
        "target_delay_change_min": float(target_arrival_delay_min - current_delay_min),
        "actual_remaining_min": float((dest_act - pred).total_seconds() / 60.0),
    }
    return ctx, tgt


def _write_synthetic_release(
    root: Path,
    train_pairs: list[tuple[dict[str, Any], dict[str, Any]]],
    val_pairs: list[tuple[dict[str, Any], dict[str, Any]]],
    *,
    sample_id_arrow_type: pa.DataType = pa.int64(),
    naive_timestamps: bool = False,
) -> Path:
    release = root / "V2.2" / "Release"
    for split, rows in (("train", train_pairs), ("validation", val_pairs)):
        ctx_dir = release / "context" / split
        tgt_dir = release / "targets" / split
        ctx_dir.mkdir(parents=True, exist_ok=True)
        tgt_dir.mkdir(parents=True, exist_ok=True)

        ctx_df = pd.DataFrame([c for c, _ in rows])
        tgt_df = pd.DataFrame([t for _, t in rows])
        if naive_timestamps:
            for col in ("prediction_timestamp_ist", "current_actual_arrival_ist"):
                ctx_df[col] = ctx_df[col].dt.tz_localize(None)
            for col in ("destination_actual_arrival_ist", "destination_reported_at_ist"):
                tgt_df[col] = tgt_df[col].dt.tz_localize(None)

        ctx_tbl = pa.Table.from_pandas(ctx_df, preserve_index=False)
        tgt_tbl = pa.Table.from_pandas(tgt_df, preserve_index=False)

        if sample_id_arrow_type != pa.int64():
            idx_c = ctx_tbl.schema.get_field_index("sample_id")
            idx_t = tgt_tbl.schema.get_field_index("sample_id")
            ctx_tbl = ctx_tbl.set_column(idx_c, "sample_id", ctx_tbl["sample_id"].cast(sample_id_arrow_type))
            tgt_tbl = tgt_tbl.set_column(idx_t, "sample_id", tgt_tbl["sample_id"].cast(sample_id_arrow_type))

        pq.write_table(ctx_tbl, ctx_dir / "000.parquet")
        pq.write_table(tgt_tbl, tgt_dir / "000.parquet")

    return release


class TestAgentACohorts(unittest.TestCase):
    """Test whole-journey cohort rules, boundary equality, leakage, ID validation, and adapter."""

    def test_boundaries_cross_midnight_delayed_reporting_and_multi_date_train(self) -> None:
        """Verify exact boundary equality, cross-midnight journeys, delayed reports, and same train on multiple dates."""
        train_rows: list[tuple[dict[str, Any], dict[str, Any]]] = []
        val_rows: list[tuple[dict[str, Any], dict[str, Any]]] = []

        # 1. Exact start equality on Dec 1 (00:00:00+05:30) -> in f1_train only
        train_rows.append(
            _make_sample_row(
                train_no="01001",
                journey_date="2025-12-01",
                trig_seq=1,
                dest_seq=2,
                curr_actual_ist="2025-12-01T00:00:00+05:30",
                pred_ist="2025-12-01T00:00:00+05:30",
                dest_actual_ist="2025-12-01T01:00:00+05:30",
                dest_rep_ist="2025-12-01T01:02:00+05:30",
            )
        )

        # 2. Cross-midnight crossing Dec 7 (lo Dec 6 23:59:59.999999, hi Dec 7 00:10) -> in f1_train, EXCLUDED from f2_train
        train_rows.append(
            _make_sample_row(
                train_no="01002",
                journey_date="2025-12-06",
                trig_seq=1,
                dest_seq=2,
                curr_actual_ist="2025-12-06T23:55:00+05:30",
                pred_ist="2025-12-06T23:59:59.999999+05:30",
                dest_actual_ist="2025-12-07T00:05:00+05:30",
                dest_rep_ist="2025-12-07T00:10:00+05:30",
            )
        )

        # 3. Exact start equality at Dec 7 00:00:00+05:30 -> included in f1_train AND f2_train, excluded from final_train
        train_rows.append(
            _make_sample_row(
                train_no="01003",
                journey_date="2025-12-07",
                trig_seq=1,
                dest_seq=2,
                curr_actual_ist="2025-12-07T00:00:00+05:30",
                pred_ist="2025-12-07T00:00:00+05:30",
                dest_actual_ist="2025-12-07T02:00:00+05:30",
                dest_rep_ist="2025-12-07T02:05:00+05:30",
            )
        )

        # 4. Cross-midnight crossing Dec 15 (lo Dec 14 23:30, hi Dec 15 00:30) -> in f1_train & f2_train, EXCLUDED from final_train
        train_rows.append(
            _make_sample_row(
                train_no="01004",
                journey_date="2025-12-14",
                trig_seq=1,
                dest_seq=2,
                curr_actual_ist="2025-12-14T23:25:00+05:30",
                pred_ist="2025-12-14T23:30:00+05:30",
                dest_actual_ist="2025-12-15T00:25:00+05:30",
                dest_rep_ist="2025-12-15T00:30:00+05:30",
            )
        )

        # 5. Exact start equality at Dec 15 00:00:00+05:30 AND end 1us before Jan 1 -> in f1_train, f2_train, final_train
        # Same train_no "01025" appears on multiple dates across train and validation!
        train_rows.append(
            _make_sample_row(
                train_no="01025",
                journey_date="2025-12-15",
                trig_seq=1,
                dest_seq=2,
                curr_actual_ist="2025-12-15T00:00:00+05:30",
                pred_ist="2025-12-15T00:00:00+05:30",
                dest_actual_ist="2025-12-15T02:00:00+05:30",
                dest_rep_ist="2025-12-15T02:01:00+05:30",
            )
        )
        # Same train_no "01025" on Dec 31 finishing 1us before Jan 1 -> in f1_train, f2_train, final_train
        train_rows.append(
            _make_sample_row(
                train_no="01025",
                journey_date="2025-12-31",
                trig_seq=1,
                dest_seq=2,
                curr_actual_ist="2025-12-31T22:00:00+05:30",
                pred_ist="2025-12-31T22:01:00+05:30",
                dest_actual_ist="2025-12-31T23:59:00+05:30",
                dest_rep_ist="2025-12-31T23:59:59.999999+05:30",
            )
        )

        # 6. Validation: exact start equality at Jan 1 00:00:00+05:30, cross-midnight Jan 1 -> Jan 2 -> in f1_score, f2_train, final_train
        # Also uses same train_no "01025" on a validation date!
        val_rows.append(
            _make_sample_row(
                train_no="01025",
                journey_date="2026-01-01",
                trig_seq=1,
                dest_seq=2,
                curr_actual_ist="2026-01-01T00:00:00+05:30",
                pred_ist="2026-01-01T00:00:00+05:30",
                dest_actual_ist="2026-01-02T01:00:00+05:30",
                dest_rep_ist="2026-01-02T01:05:00+05:30",
            )
        )

        # 7. Validation: exact end equality at Jan 8 00:00:00+05:30 (end exclusive!) -> EXCLUDED from f1_score & f2_train, INCLUDED in final_train
        val_rows.append(
            _make_sample_row(
                train_no="01007",
                journey_date="2026-01-07",
                trig_seq=1,
                dest_seq=2,
                curr_actual_ist="2026-01-07T22:00:00+05:30",
                pred_ist="2026-01-07T22:05:00+05:30",
                dest_actual_ist="2026-01-07T23:55:00+05:30",
                dest_rep_ist="2026-01-08T00:00:00+05:30",
            )
        )

        # 8. Validation: DELAYED REPORTING after Jan 8 cutoff!
        # Actual arrival is Jan 7 23:50 (before cutoff), but reported_at is Jan 8 00:20 (after cutoff).
        # Must be EXCLUDED from f1_score and f2_train (and f2_score since lo < Jan 8), INCLUDED in final_train!
        # Two rows in same journey: row 1 finishes before Jan 8, row 2 reports after Jan 8 -> WHOLE journey excluded from f1_score & f2_train!
        val_rows.append(
            _make_sample_row(
                train_no="01008",
                journey_date="2026-01-07",
                trig_seq=1,
                dest_seq=2,
                curr_actual_ist="2026-01-07T20:00:00+05:30",
                pred_ist="2026-01-07T20:05:00+05:30",
                dest_actual_ist="2026-01-07T21:00:00+05:30",
                dest_rep_ist="2026-01-07T21:05:00+05:30",
            )
        )
        val_rows.append(
            _make_sample_row(
                train_no="01008",
                journey_date="2026-01-07",
                trig_seq=1,
                dest_seq=3,
                curr_actual_ist="2026-01-07T20:00:00+05:30",
                pred_ist="2026-01-07T20:05:00+05:30",
                dest_actual_ist="2026-01-07T23:50:00+05:30",
                dest_rep_ist="2026-01-08T00:20:00+05:30",
            )
        )

        # 9. Validation: exact start equality at Jan 8 00:00:00+05:30 -> in f2_score AND final_train (same train_no "01025"!)
        val_rows.append(
            _make_sample_row(
                train_no="01025",
                journey_date="2026-01-08",
                trig_seq=1,
                dest_seq=2,
                curr_actual_ist="2026-01-08T00:00:00+05:30",
                pred_ist="2026-01-08T00:00:00+05:30",
                dest_actual_ist="2026-01-08T03:00:00+05:30",
                dest_rep_ist="2026-01-08T03:05:00+05:30",
            )
        )

        # 10. Validation: exact end equality at Jan 16 00:00:00+05:30 -> EXCLUDED from f2_score & final_train!
        val_rows.append(
            _make_sample_row(
                train_no="01010",
                journey_date="2026-01-15",
                trig_seq=1,
                dest_seq=2,
                curr_actual_ist="2026-01-15T22:00:00+05:30",
                pred_ist="2026-01-15T22:05:00+05:30",
                dest_actual_ist="2026-01-15T23:55:00+05:30",
                dest_rep_ist="2026-01-16T00:00:00+05:30",
            )
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            release = _write_synthetic_release(tmp_path, train_rows, val_rows)
            out_dir = tmp_path / "out_A"

            cfg = BuildConfig(
                v22_release_root=release,
                output_dir=out_dir,
                repo_root=tmp_path,
                fixture_mode=True,
                verify_production_expectations=False,
            )
            res = build_cohorts(cfg)
            ready = res["ready"]
            self.assertEqual(ready["status"], "PASS")

            # Verify exact journey memberships in index.parquet
            adapter = load_cohort_adapter(out_dir / "COHORTS.ready.json", repo_root=tmp_path, verify_source_hashes=True)
            idx = adapter.get_index()
            self.assertEqual(len(idx), len(train_rows) + len(val_rows))

            by_jid = idx.groupby("journey_id").first()
            # Same train_no "01025" appears on 4 distinct dates -> 4 distinct physical journeys!
            self.assertEqual(int((by_jid["train_no"] == "01025").sum()), 4)

            # 01001|2025-12-01 (lo == Dec 1 00:00)
            self.assertTrue(by_jid.loc["01001|2025-12-01", "f1_train"])
            self.assertFalse(by_jid.loc["01001|2025-12-01", "f2_train"])
            self.assertEqual(by_jid.loc["01001|2025-12-01", "f2_train_reason"], "before_window_start")

            # 01002|2025-12-06 (crosses Dec 7)
            self.assertTrue(by_jid.loc["01002|2025-12-06", "f1_train"])
            self.assertFalse(by_jid.loc["01002|2025-12-06", "f2_train"])
            self.assertEqual(by_jid.loc["01002|2025-12-06", "f2_train_reason"], "crosses_window_start")

            # 01003|2025-12-07 (lo == Dec 7 00:00)
            self.assertTrue(by_jid.loc["01003|2025-12-07", "f1_train"])
            self.assertTrue(by_jid.loc["01003|2025-12-07", "f2_train"])
            self.assertFalse(by_jid.loc["01003|2025-12-07", "final_train"])

            # 01004|2025-12-14 (crosses Dec 15)
            self.assertTrue(by_jid.loc["01004|2025-12-14", "f2_train"])
            self.assertFalse(by_jid.loc["01004|2025-12-14", "final_train"])
            self.assertEqual(by_jid.loc["01004|2025-12-14", "final_train_reason"], "crosses_window_start")

            # 01025|2025-12-15 and 01025|2025-12-31
            for jid in ("01025|2025-12-15", "01025|2025-12-31"):
                self.assertTrue(by_jid.loc[jid, "f1_train"])
                self.assertTrue(by_jid.loc[jid, "f2_train"])
                self.assertTrue(by_jid.loc[jid, "final_train"])

            # 01025|2026-01-01 (lo == Jan 1, cross-midnight Jan 1 -> Jan 2)
            self.assertFalse(by_jid.loc["01025|2026-01-01", "f1_train"])
            self.assertTrue(by_jid.loc["01025|2026-01-01", "f1_score"])
            self.assertTrue(by_jid.loc["01025|2026-01-01", "f2_train"])
            self.assertTrue(by_jid.loc["01025|2026-01-01", "final_train"])

            # 01007|2026-01-07 (hi == Jan 8 00:00 -> end exclusive!)
            self.assertFalse(by_jid.loc["01007|2026-01-07", "f1_score"])
            self.assertFalse(by_jid.loc["01007|2026-01-07", "f2_train"])
            self.assertFalse(by_jid.loc["01007|2026-01-07", "f2_score"])
            self.assertTrue(by_jid.loc["01007|2026-01-07", "final_train"])
            self.assertEqual(by_jid.loc["01007|2026-01-07", "f1_score_reason"], "crosses_window_end")

            # 01008|2026-01-07 (delayed report after Jan 8 cutoff -> ALL rows of journey excluded from f1_score & f2_train!)
            j01008 = idx[idx["journey_id"] == "01008|2026-01-07"]
            self.assertEqual(len(j01008), 2)
            self.assertFalse(bool(j01008["f1_score"].any()))
            self.assertFalse(bool(j01008["f2_train"].any()))
            self.assertFalse(bool(j01008["f2_score"].any()))
            self.assertTrue(bool(j01008["final_train"].all()))

            # 01025|2026-01-08 (lo == Jan 8 00:00 -> in f2_score and final_train)
            self.assertFalse(by_jid.loc["01025|2026-01-08", "f2_train"])
            self.assertTrue(by_jid.loc["01025|2026-01-08", "f2_score"])
            self.assertTrue(by_jid.loc["01025|2026-01-08", "final_train"])

            # 01010|2026-01-15 (hi == Jan 16 00:00 -> end exclusive!)
            self.assertFalse(by_jid.loc["01010|2026-01-15", "f2_score"])
            self.assertFalse(by_jid.loc["01010|2026-01-15", "final_train"])
            self.assertEqual(by_jid.loc["01010|2026-01-15", "final_train_reason"], "crosses_window_end")

            # Independent causality check: every scored trigger strictly follows ALL reports used in its fold fit!
            for tr_col, sc_col in (("f1_train", "f1_score"), ("f2_train", "f2_score")):
                tr_df = idx[idx[tr_col]]
                sc_df = idx[idx[sc_col]]
                self.assertEqual(len(set(tr_df["sample_id"]) & set(sc_df["sample_id"])), 0)
                self.assertEqual(len(set(tr_df["journey_id"]) & set(sc_df["journey_id"])), 0)
                self.assertGreater(
                    sc_df["prediction_timestamp_ist"].min(),
                    tr_df["destination_reported_at_ist"].max(),
                )

            # Verify adapter feature/label separation and ordering
            feat_df = adapter.load_cohort_features("f2_train")
            lbl_df = adapter.load_cohort_labels("f2_train")
            self.assertEqual(tuple(feat_df.columns), H4_FEATURE_COLUMNS)
            self.assertEqual(tuple(lbl_df.columns), LABEL_COLUMNS)
            self.assertNotIn("target_arrival_delay_min", feat_df.columns)
            self.assertNotIn("target_delay_change_min", feat_df.columns)
            self.assertTrue(np.array_equal(feat_df["sample_id"].to_numpy(), lbl_df["sample_id"].to_numpy()))
            self.assertEqual(
                sha256_int64_le(feat_df["sample_id"].to_numpy(dtype=np.int64)),
                ready["cohorts"]["f2_train"]["sample_id_sha256"],
            )

            # Verify aligned batches match load_cohort_features/labels
            batches = list(adapter.iter_aligned_batches("final_train", batch_size=2, include_targets=True))
            self.assertGreaterEqual(len(batches), 2)
            cat_f = pd.concat([b["features"] for b in batches], ignore_index=True)
            cat_l = pd.concat([b["labels"] for b in batches], ignore_index=True)
            self.assertTrue(np.array_equal(cat_f["sample_id"].to_numpy(), cat_l["sample_id"].to_numpy()))
            self.assertEqual(len(cat_f), ready["cohorts"]["final_train"]["rows"])

            # Verify feature-only mode NEVER opens target files (remove targets dir and stream features!)
            for p in (release / "targets").rglob("*.parquet"):
                p.unlink()
            feat_only = list(adapter.iter_features_batches("f1_score", batch_size=2))
            self.assertEqual(sum(len(b) for b in feat_only), ready["cohorts"]["f1_score"]["rows"])

            # Verify idempotent rerun preserves published artifacts
            res2 = build_cohorts(cfg)
            self.assertTrue(res2["reused_existing"])

    def test_rejects_duplicate_and_missing_sample_ids_without_pass_marker(self) -> None:
        r1 = _make_sample_row(
            train_no="02001",
            journey_date="2025-12-10",
            trig_seq=1,
            dest_seq=2,
            curr_actual_ist="2025-12-10T10:00:00+05:30",
            pred_ist="2025-12-10T10:01:00+05:30",
            dest_actual_ist="2025-12-10T11:00:00+05:30",
            dest_rep_ist="2025-12-10T11:05:00+05:30",
        )
        r_val = _make_sample_row(
            train_no="02001",
            journey_date="2026-01-03",
            trig_seq=1,
            dest_seq=2,
            curr_actual_ist="2026-01-03T10:00:00+05:30",
            pred_ist="2026-01-03T10:01:00+05:30",
            dest_actual_ist="2026-01-03T11:00:00+05:30",
            dest_rep_ist="2026-01-03T11:05:00+05:30",
        )

        # Duplicate sample_id inside train
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            release = _write_synthetic_release(tmp_path, [r1, r1], [r_val])
            out_dir = tmp_path / "out"
            cfg = BuildConfig(v22_release_root=release, output_dir=out_dir, repo_root=tmp_path, fixture_mode=True, verify_production_expectations=False)
            with self.assertRaises(CohortContractError):
                build_cohorts(cfg)
            self.assertFalse((out_dir / "COHORTS.ready.json").exists())

        # Cross-split sample_id collision
        r_val_collide = _make_sample_row(
            train_no="02002",
            journey_date="2026-01-03",
            trig_seq=1,
            dest_seq=2,
            curr_actual_ist="2026-01-03T10:00:00+05:30",
            pred_ist="2026-01-03T10:01:00+05:30",
            dest_actual_ist="2026-01-03T11:00:00+05:30",
            dest_rep_ist="2026-01-03T11:05:00+05:30",
            sample_id_override=int(r1[0]["sample_id"]),
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            release = _write_synthetic_release(tmp_path, [r1], [r_val_collide])
            out_dir = tmp_path / "out"
            cfg = BuildConfig(v22_release_root=release, output_dir=out_dir, repo_root=tmp_path, fixture_mode=True, verify_production_expectations=False)
            with self.assertRaises(CohortContractError):
                build_cohorts(cfg)
            self.assertFalse((out_dir / "COHORTS.ready.json").exists())

        # Missing target sample_id (mismatched IDs between context & targets)
        r_bad_tgt_ctx, r_bad_tgt_t = _make_sample_row(
            train_no="02003",
            journey_date="2025-12-11",
            trig_seq=1,
            dest_seq=2,
            curr_actual_ist="2025-12-11T10:00:00+05:30",
            pred_ist="2025-12-11T10:01:00+05:30",
            dest_actual_ist="2025-12-11T11:00:00+05:30",
            dest_rep_ist="2025-12-11T11:05:00+05:30",
        )
        r_bad_tgt_t = dict(r_bad_tgt_t)
        r_bad_tgt_t["sample_id"] = np.int64(int(r_bad_tgt_t["sample_id"]) + 999)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            release = _write_synthetic_release(tmp_path, [(r_bad_tgt_ctx, r_bad_tgt_t)], [r_val])
            out_dir = tmp_path / "out"
            cfg = BuildConfig(v22_release_root=release, output_dir=out_dir, repo_root=tmp_path, fixture_mode=True, verify_production_expectations=False)
            with self.assertRaises(CohortContractError):
                build_cohorts(cfg)
            self.assertFalse((out_dir / "COHORTS.ready.json").exists())

    def test_rejects_non_int64_sample_id_naive_timestamps_and_impossible_chronology(self) -> None:
        r_tr = _make_sample_row(
            train_no="03001",
            journey_date="2025-12-16",
            trig_seq=1,
            dest_seq=2,
            curr_actual_ist="2025-12-16T08:00:00+05:30",
            pred_ist="2025-12-16T08:05:00+05:30",
            dest_actual_ist="2025-12-16T09:00:00+05:30",
            dest_rep_ist="2025-12-16T09:05:00+05:30",
        )
        r_val = _make_sample_row(
            train_no="03001",
            journey_date="2026-01-05",
            trig_seq=1,
            dest_seq=2,
            curr_actual_ist="2026-01-05T08:00:00+05:30",
            pred_ist="2026-01-05T08:05:00+05:30",
            dest_actual_ist="2026-01-05T09:00:00+05:30",
            dest_rep_ist="2026-01-05T09:05:00+05:30",
        )

        # Non-int64 sample_id (float64) must fail pre-cast
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            release = _write_synthetic_release(tmp_path, [r_tr], [r_val], sample_id_arrow_type=pa.float64())
            cfg = BuildConfig(v22_release_root=release, output_dir=tmp_path / "out", repo_root=tmp_path, fixture_mode=True, verify_production_expectations=False)
            with self.assertRaises(CohortContractError):
                build_cohorts(cfg)

        # Naive timestamps must fail pre-conversion
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            release = _write_synthetic_release(tmp_path, [r_tr], [r_val], naive_timestamps=True)
            cfg = BuildConfig(v22_release_root=release, output_dir=tmp_path / "out", repo_root=tmp_path, fixture_mode=True, verify_production_expectations=False)
            with self.assertRaises(CohortContractError):
                build_cohorts(cfg)

        # Impossible chronology (destination_reported_at_ist < destination_actual_arrival_ist)
        r_bad_chrono = _make_sample_row(
            train_no="03002",
            journey_date="2025-12-16",
            trig_seq=1,
            dest_seq=2,
            curr_actual_ist="2025-12-16T08:00:00+05:30",
            pred_ist="2025-12-16T08:05:00+05:30",
            dest_actual_ist="2025-12-16T09:00:00+05:30",
            dest_rep_ist="2025-12-16T08:55:00+05:30",  # reported BEFORE actual arrival!
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            release = _write_synthetic_release(tmp_path, [r_bad_chrono], [r_val])
            cfg = BuildConfig(v22_release_root=release, output_dir=tmp_path / "out", repo_root=tmp_path, fixture_mode=True, verify_production_expectations=False)
            with self.assertRaises(CohortContractError):
                build_cohorts(cfg)

    def test_rejects_forbidden_splits_and_tampered_index_hash(self) -> None:
        for bad_path in (
            Path("V2.2/Release/context/test/000.parquet"),
            Path("V2.2/Release/targets/boundary_quarantine/000.parquet"),
            Path("foo/TEST/bar.parquet"),
        ):
            with self.assertRaises(CohortContractError):
                assert_path_allowed(bad_path)

        # Tampering with index.parquet must be caught by CohortAdapter
        r_tr = _make_sample_row(
            train_no="04001",
            journey_date="2025-12-18",
            trig_seq=1,
            dest_seq=2,
            curr_actual_ist="2025-12-18T10:00:00+05:30",
            pred_ist="2025-12-18T10:05:00+05:30",
            dest_actual_ist="2025-12-18T11:00:00+05:30",
            dest_rep_ist="2025-12-18T11:05:00+05:30",
        )
        r_val = _make_sample_row(
            train_no="04001",
            journey_date="2026-01-04",
            trig_seq=1,
            dest_seq=2,
            curr_actual_ist="2026-01-04T10:00:00+05:30",
            pred_ist="2026-01-04T10:05:00+05:30",
            dest_actual_ist="2026-01-04T11:00:00+05:30",
            dest_rep_ist="2026-01-04T11:05:00+05:30",
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            release = _write_synthetic_release(tmp_path, [r_tr], [r_val])
            out_dir = tmp_path / "out"
            cfg = BuildConfig(v22_release_root=release, output_dir=out_dir, repo_root=tmp_path, fixture_mode=True, verify_production_expectations=False)
            build_cohorts(cfg)

            # Corrupt index.parquet bytes
            idx_path = out_dir / "index.parquet"
            idx_path.write_bytes(idx_path.read_bytes() + b"corrupt")
            with self.assertRaises(CohortContractError):
                CohortAdapter(out_dir / "COHORTS.ready.json", repo_root=tmp_path)

    def test_rejects_null_and_negative_sample_ids_cross_split_journey_leakage_and_review_zip(self) -> None:
        r_tr = _make_sample_row(
            train_no="05001",
            journey_date="2025-12-20",
            trig_seq=1,
            dest_seq=2,
            curr_actual_ist="2025-12-20T10:00:00+05:30",
            pred_ist="2025-12-20T10:05:00+05:30",
            dest_actual_ist="2025-12-20T11:00:00+05:30",
            dest_rep_ist="2025-12-20T11:05:00+05:30",
        )
        r_val = _make_sample_row(
            train_no="05001",
            journey_date="2026-01-04",
            trig_seq=1,
            dest_seq=2,
            curr_actual_ist="2026-01-04T10:00:00+05:30",
            pred_ist="2026-01-04T10:05:00+05:30",
            dest_actual_ist="2026-01-04T11:00:00+05:30",
            dest_rep_ist="2026-01-04T11:05:00+05:30",
        )

        # 1. Negative sample_id rejected
        r_neg = _make_sample_row(
            train_no="05002",
            journey_date="2025-12-20",
            trig_seq=1,
            dest_seq=2,
            curr_actual_ist="2025-12-20T10:00:00+05:30",
            pred_ist="2025-12-20T10:05:00+05:30",
            dest_actual_ist="2025-12-20T11:00:00+05:30",
            dest_rep_ist="2025-12-20T11:05:00+05:30",
            sample_id_override=-42,
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            release = _write_synthetic_release(tmp_path, [r_neg], [r_val])
            cfg = BuildConfig(v22_release_root=release, output_dir=tmp_path / "out", repo_root=tmp_path, fixture_mode=True, verify_production_expectations=False)
            with self.assertRaises(CohortContractError):
                build_cohorts(cfg)

        # 2. Null sample_id in int64 column rejected
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            release = _write_synthetic_release(tmp_path, [r_tr], [r_val])
            ctx_p = release / "context" / "train" / "000.parquet"
            tbl = pq.read_table(ctx_p)
            idx_col = tbl.schema.get_field_index("sample_id")
            tbl = tbl.set_column(idx_col, "sample_id", pa.array([None], type=pa.int64()))
            pq.write_table(tbl, ctx_p)
            cfg = BuildConfig(v22_release_root=release, output_dir=tmp_path / "out", repo_root=tmp_path, fixture_mode=True, verify_production_expectations=False)
            with self.assertRaises(CohortContractError):
                build_cohorts(cfg)

        # 3. Same physical journey_id leaking across train and validation rejected
        r_leak_val = _make_sample_row(
            train_no="05001",
            journey_date="2025-12-20",
            trig_seq=2,
            dest_seq=3,
            curr_actual_ist="2025-12-20T11:00:00+05:30",
            pred_ist="2025-12-20T11:05:00+05:30",
            dest_actual_ist="2025-12-20T12:00:00+05:30",
            dest_rep_ist="2025-12-20T12:05:00+05:30",
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            release = _write_synthetic_release(tmp_path, [r_tr], [r_leak_val])
            cfg = BuildConfig(v22_release_root=release, output_dir=tmp_path / "out", repo_root=tmp_path, fixture_mode=True, verify_production_expectations=False)
            with self.assertRaises(CohortContractError):
                build_cohorts(cfg)

        # 4. Compact review ZIP excludes parquet/raw data and includes code, tests, reports
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            release = _write_synthetic_release(tmp_path, [r_tr], [r_val])
            out_dir = tmp_path / "out"
            cfg = BuildConfig(v22_release_root=release, output_dir=out_dir, repo_root=tmp_path, fixture_mode=True, verify_production_expectations=False)
            build_cohorts(cfg)
            zpath = out_dir / "review.zip"
            zinfo = build_review_zip(zpath, local_dir=out_dir)
            self.assertTrue(zpath.is_file())
            self.assertTrue(any(m.endswith("COHORTS.ready.json") for m in zinfo["members"]))
            self.assertTrue(any(m.endswith("test_cohorts.py") for m in zinfo["members"]))
            self.assertFalse(any(m.endswith(".parquet") for m in zinfo["members"]))


if __name__ == "__main__":
    unittest.main()
