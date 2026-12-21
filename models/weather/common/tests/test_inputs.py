"""Comprehensive synthetic unit and integration tests for Fog Mode H5 input preparation."""

from __future__ import annotations

import json
import math
import shutil
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from models.weather.common.contract import (
    DELAY_EDGES,
    DURATION_EDGES,
    FEATURE_COLUMNS,
    FEATURE_SCHEMA,
    H5_LEVELS,
    H5_LEVEL_KEYS,
    LABEL_SCHEMA,
    InputContractError,
    assert_not_forbidden_path,
    bucket_delay_array,
    bucket_delay_scalar,
    bucket_duration_array,
    bucket_duration_scalar,
    bucket_fog_a_array,
    bucket_fog_a_scalar,
    bucket_fog_b_array,
    bucket_fog_b_scalar,
    canonical_json_bytes,
    sha256_bytes,
    sha256_file,
    validate_feature_columns,
    verify_stage_manifest,
)
from models.weather.common.pipeline import run_inputs_pipeline

IST = ZoneInfo("Asia/Kolkata")


def _build_synthetic_fixture(
    root: Path,
    *,
    shuffle_weather_partitions: bool = False,
    mutate_future_targets: bool = False,
    conflicting_weather_copy: bool = False,
) -> dict[str, Path | str]:
    """Create a complete, deterministic, tiny synthetic V2.2 + H4 + Weather V2 fixture."""
    v22 = root / "V2.2" / "Release"
    h4 = root / "models" / "historical" / "artifacts" / "v1"
    wv2 = root / "data" / "weather" / "weather_v2_forecasts_20261219"
    wv2_out = wv2 / "output"
    audit3c_dir = root / "models" / "gradient_boosting" / "local" / "inputs"

    for p in [
        v22 / "code",
        v22 / "context" / "train",
        v22 / "context" / "validation",
        v22 / "targets" / "train",
        h4,
        wv2_out / "forecast_features" / "train",
        wv2_out / "forecast_features" / "validation",
        wv2_out / "route_features" / "train",
        wv2_out / "route_features" / "validation",
        wv2_out / "audit" / "forecast_audit" / "train",
        wv2_out / "audit" / "forecast_audit" / "validation",
        wv2_out / "audit" / "route_audit" / "train",
        wv2_out / "audit" / "route_audit" / "validation",
        audit3c_dir,
    ]:
        p.mkdir(parents=True, exist_ok=True)

    policy = {
        "schema_version": "2.2",
        "ml_feature_allowlist": {
            "columns": [
                "train_no",
                "train_type_normalized",
                "current_station_code",
                "destination_station_code",
                "current_delay_min",
                "scheduled_segment_duration_min",
                "current_zone",
                "destination_zone",
            ]
        },
    }
    (v22 / "column_policy.json").write_bytes(canonical_json_bytes(policy))
    (v22 / "code" / "features.py").write_text("feature_columns = []\n", encoding="utf-8")

    # Station crosswalk
    pd.DataFrame(
        [
            {"station_code": "NDLS", "cell_id": "icon-g125:28.625:77.250"},
            {"station_code": "CNB", "cell_id": "icon-g125:26.500:80.375"},
            {"station_code": "GZB", "cell_id": "icon-g125:28.625:77.500"},
        ]
    ).to_csv(wv2_out / "station_crosswalk_v22.csv", index=False)

    # Build 8 train rows across 2 partitions (covering midnight IST, negative delay, zero delay, leading zero train_no,
    # nw>=3 for fog_a=1 and fog_b=2, partial coverage, zero coverage, null coverage, k=1 and k=2)
    train_rows = [
        # Part 0 (4 rows)
        dict(
            sid=101, jid="01025|2025-12-01", dev="E101", tno="01025", jdate="2025-12-01",
            ttype="SUF", cs="NDLS", ds="CNB", cz="NR", dz="NCR",
            pred=datetime(2025, 12, 1, 0, 5, 0, tzinfo=IST),  # midnight IST rollover -> 2025-11-30 18:35 UTC
            csch=datetime(2025, 12, 1, 0, 0, 0, tzinfo=IST),
            dsch=datetime(2025, 12, 1, 5, 0, 0, tzinfo=IST),
            cdelay=-5.0, sdur=300.0, arr_delay=5.0,
            fog_a=1, dpd=1.0, rh=95.0, wind=5.0,
            rf_frac=0.6, rf_cov=0.5, r_status="matched_with_intermediates", r_inter=4, r_res=2,
        ),
        dict(
            sid=102, jid="01025|2025-12-02", dev="E102", tno="01025", jdate="2025-12-02",
            ttype="SUF", cs="NDLS", ds="CNB", cz="NR", dz="NCR",
            pred=datetime(2025, 12, 2, 1, 0, 0, tzinfo=IST),
            csch=datetime(2025, 12, 2, 1, 0, 0, tzinfo=IST),
            dsch=datetime(2025, 12, 2, 6, 0, 0, tzinfo=IST),
            cdelay=0.0, sdur=300.0, arr_delay=20.0,
            fog_a=1, dpd=0.5, rh=96.0, wind=4.0,
            rf_frac=0.5, rf_cov=1.0, r_status="matched_with_intermediates", r_inter=4, r_res=4,
        ),
        dict(
            sid=103, jid="01025|2025-12-03", dev="E103", tno="01025", jdate="2025-12-03",
            ttype="SUF", cs="NDLS", ds="CNB", cz="NR", dz="NCR",
            pred=datetime(2025, 12, 3, 2, 0, 0, tzinfo=IST),
            csch=datetime(2025, 12, 3, 1, 45, 0, tzinfo=IST),
            dsch=datetime(2025, 12, 3, 6, 45, 0, tzinfo=IST),
            cdelay=15.0, sdur=300.0, arr_delay=35.0,
            fog_a=1, dpd=1.5, rh=92.0, wind=8.0,
            rf_frac=1.0, rf_cov=1.0, r_status="matched_with_intermediates", r_inter=4, r_res=4,
        ),
        dict(
            sid=104, jid="01025|2025-12-04", dev="E104", tno="01025", jdate="2025-12-04",
            ttype="SUF", cs="NDLS", ds="CNB", cz="NR", dz="NCR",
            pred=datetime(2025, 12, 4, 2, 0, 0, tzinfo=IST),
            csch=datetime(2025, 12, 4, 1, 45, 0, tzinfo=IST),
            dsch=datetime(2025, 12, 4, 6, 45, 0, tzinfo=IST),
            cdelay=15.0, sdur=300.0, arr_delay=25.0,
            fog_a=0, dpd=5.0, rh=70.0, wind=12.0,
            rf_frac=0.0, rf_cov=1.0, r_status="matched_with_intermediates", r_inter=4, r_res=4,
        ),
        # Part 1 (4 rows)
        dict(
            sid=105, jid="01025|2025-12-05", dev="E105", tno="01025", jdate="2025-12-05",
            ttype="SUF", cs="NDLS", ds="CNB", cz="NR", dz="NCR",
            pred=datetime(2025, 12, 5, 2, 0, 0, tzinfo=IST),
            csch=datetime(2025, 12, 5, 1, 45, 0, tzinfo=IST),
            dsch=datetime(2025, 12, 5, 6, 45, 0, tzinfo=IST),
            cdelay=15.0, sdur=300.0, arr_delay=45.0,
            fog_a=1, dpd=0.8, rh=98.0, wind=3.0,
            rf_frac=0.25, rf_cov=1.0, r_status="matched_with_intermediates", r_inter=4, r_res=4,
        ),
        dict(
            sid=106, jid="01025|2025-12-06", dev="E106", tno="01025", jdate="2025-12-06",
            ttype="SUF", cs="NDLS", ds="CNB", cz="NR", dz="NCR",
            pred=datetime(2025, 12, 6, 2, 0, 0, tzinfo=IST),
            csch=datetime(2025, 12, 6, 1, 45, 0, tzinfo=IST),
            dsch=datetime(2025, 12, 6, 6, 45, 0, tzinfo=IST),
            cdelay=15.0, sdur=300.0, arr_delay=55.0,
            fog_a=1, dpd=0.9, rh=97.0, wind=4.0,
            rf_frac=None, rf_cov=None, r_status="matched_adjacent_no_intermediate", r_inter=0, r_res=0,
        ),
        dict(
            sid=107, jid="01025|2025-12-07", dev="E107", tno="01025", jdate="2025-12-07",
            ttype="SUF", cs="NDLS", ds="CNB", cz="NR", dz="NCR",
            pred=datetime(2025, 12, 7, 2, 0, 0, tzinfo=IST),
            csch=datetime(2025, 12, 7, 1, 45, 0, tzinfo=IST),
            dsch=datetime(2025, 12, 7, 23, 0, 0, tzinfo=IST),  # long horizon k=2 (> 18h)
            cdelay=15.0, sdur=1275.0, arr_delay=15.0,
            fog_a=0, dpd=6.0, rh=60.0, wind=15.0,
            rf_frac=None, rf_cov=0.0, r_status="matched_with_intermediates", r_inter=3, r_res=0,
        ),
        dict(
            sid=108, jid="12004|2025-12-08", dev="E108", tno="12004", jdate="2025-12-08",
            ttype="SHT", cs="NDLS", ds="GZB", cz="NR", dz="NR",
            pred=datetime(2025, 12, 8, 6, 10, 0, tzinfo=IST),
            csch=datetime(2025, 12, 8, 6, 10, 0, tzinfo=IST),
            dsch=datetime(2025, 12, 8, 6, 40, 0, tzinfo=IST),
            cdelay=0.0, sdur=30.0, arr_delay=0.0,
            fog_a=None, dpd=None, rh=None, wind=None,
            rf_frac=None, rf_cov=None, r_status="matched_adjacent_no_intermediate", r_inter=0, r_res=0,
        ),
    ]

    val_rows = [
        dict(
            sid=201, jid="01025|2026-01-01", dev="E201", tno="01025", jdate="2026-01-01",
            ttype="SUF", cs="NDLS", ds="CNB", cz="NR", dz="NCR",
            pred=datetime(2026, 1, 1, 2, 0, 0, tzinfo=IST),
            csch=datetime(2026, 1, 1, 1, 45, 0, tzinfo=IST),
            dsch=datetime(2026, 1, 1, 6, 45, 0, tzinfo=IST),
            cdelay=15.0, sdur=300.0, arr_delay=0.0,
            fog_a=1, dpd=1.0, rh=95.0, wind=5.0,
            rf_frac=0.75, rf_cov=1.0, r_status="matched_with_intermediates", r_inter=4, r_res=4,
        ),
        dict(
            sid=202, jid="01025|2026-01-02", dev="E202", tno="01025", jdate="2026-01-02",
            ttype="SUF", cs="NDLS", ds="CNB", cz="NR", dz="NCR",
            pred=datetime(2026, 1, 2, 2, 0, 0, tzinfo=IST),
            csch=datetime(2026, 1, 2, 1, 45, 0, tzinfo=IST),
            dsch=datetime(2026, 1, 2, 6, 45, 0, tzinfo=IST),
            cdelay=15.0, sdur=300.0, arr_delay=0.0,
            fog_a=0, dpd=4.0, rh=75.0, wind=11.0,
            rf_frac=None, rf_cov=None, r_status="matched_adjacent_no_intermediate", r_inter=0, r_res=0,
        ),
    ]

    if mutate_future_targets:
        for r in train_rows:
            r["arr_delay"] = r["arr_delay"] + 123.5

    def _to_tables(rows: list[dict], include_targets: bool):
        ctx_records = []
        tgt_records = []
        ff_records = []
        rf_records = []
        fa_records = []
        ra_records = []
        cell_map = {"NDLS": "icon-g125:28.625:77.250", "CNB": "icon-g125:26.500:80.375", "GZB": "icon-g125:28.625:77.500"}

        for r in rows:
            t_pred_utc = r["pred"].astimezone(timezone.utc)
            dsch_utc = r["dsch"].astimezone(timezone.utc)
            eta_utc = max(t_pred_utc, dsch_utc + timedelta(seconds=round(r["cdelay"] * 60.0)))
            eta_valid = eta_utc.replace(minute=0, second=0, microsecond=0)
            h_sec = (eta_valid - t_pred_utc).total_seconds()
            k = 1 if h_sec <= 18 * 3600 else (2 if h_sec <= 42 * 3600 else None)
            nom_utc = eta_valid - timedelta(hours=24 * k) if k is not None else None
            margin_h = (t_pred_utc - nom_utc).total_seconds() / 3600.0 if nom_utc is not None else None

            ctx_records.append(
                {
                    "sample_id": r["sid"],
                    "journey_id": r["jid"],
                    "trigger_id": f"T{r['sid']}",
                    "destination_event_id": r["dev"],
                    "train_no": r["tno"],
                    "journey_date": r["jdate"],
                    "train_type": r["ttype"],
                    "train_type_normalized": r["ttype"],
                    "current_station_code": r["cs"],
                    "destination_station_code": r["ds"],
                    "current_zone": r["cz"],
                    "destination_zone": r["dz"],
                    "current_original_seq": 1,
                    "destination_original_seq": 5,
                    "prediction_timestamp_ist": r["pred"],
                    "current_scheduled_arrival_ist": r["csch"],
                    "current_actual_arrival_ist": r["csch"] + timedelta(minutes=r["cdelay"]),
                    "destination_scheduled_arrival_ist": r["dsch"],
                    "current_delay_min": float(r["cdelay"]),
                    "reporting_latency_min": 5.0,
                    "suspicious_arrival": False,
                    "scheduled_remaining_min": (r["dsch"] - r["pred"]).total_seconds() / 60.0,
                    "scheduled_segment_duration_min": float(r["sdur"]),
                    "weather_mapping_valid": True,
                }
            )
            if include_targets:
                tgt_records.append(
                    {
                        "sample_id": r["sid"],
                        "destination_event_id": r["dev"],
                        "destination_actual_arrival_ist": r["dsch"] + timedelta(minutes=r["arr_delay"]),
                        "destination_reported_at_ist": r["dsch"] + timedelta(minutes=r["arr_delay"] + 5.0),
                        "target_arrival_delay_min": float(r["arr_delay"]),
                        "target_delay_change_min": float(r["arr_delay"] - r["cdelay"]),
                        "actual_remaining_min": (r["dsch"] - r["pred"]).total_seconds() / 60.0 + float(r["arr_delay"]),
                    }
                )
            ff_records.append(
                {
                    "sample_id": r["sid"],
                    "dest_eta_dewpoint_depression_c": r["dpd"],
                    "dest_eta_relative_humidity_2m_pct": r["rh"],
                    "dest_eta_wind_speed_10m_kmh": r["wind"],
                    "dest_eta_potential_fog_flag": r["fog_a"],
                }
            )
            rf_records.append(
                {
                    "sample_id": r["sid"],
                    "route_fog_fraction": r["rf_frac"],
                    "route_weather_coverage": r["rf_cov"],
                }
            )
            fa_records.append(
                {
                    "sample_id": r["sid"],
                    "t_pred_utc": t_pred_utc,
                    "baseline_eta_utc": eta_utc,
                    "curr_cell_id": cell_map[r["cs"]],
                    "dest_cell_id": cell_map[r["ds"]],
                    "dest_eta_valid_time_utc": eta_valid,
                    "dest_eta_horizon_h": float(h_sec / 3600.0),
                    "dest_eta_vintage_k": k,
                    "dest_eta_nominal_forecast_time_utc": nom_utc,
                    "dest_eta_safety_margin_h": margin_h,
                    "forecast_model": "icon_global",
                }
            )
            ra_records.append(
                {
                    "sample_id": r["sid"],
                    "route_match_status": r["r_status"],
                    "route_n_intermediate_stops": r["r_inter"],
                    "route_n_resolved_stops": r["r_res"],
                    "route_mid_safety_margin_h": 10.0 if r["r_res"] > 0 else None,
                    "route_agg_min_safety_margin_h": 8.0 if r["r_res"] > 0 else None,
                    "forecast_model": "icon_global",
                }
            )

        ff_schema = pa.schema(
            [
                ("sample_id", pa.int64()),
                ("dest_eta_dewpoint_depression_c", pa.float32()),
                ("dest_eta_relative_humidity_2m_pct", pa.float32()),
                ("dest_eta_wind_speed_10m_kmh", pa.float32()),
                ("dest_eta_potential_fog_flag", pa.int8()),
            ]
        )
        rf_schema = pa.schema(
            [
                ("sample_id", pa.int64()),
                ("route_fog_fraction", pa.float32()),
                ("route_weather_coverage", pa.float32()),
            ]
        )
        fa_schema = pa.schema(
            [
                ("sample_id", pa.int64()),
                ("t_pred_utc", pa.timestamp("us", tz="UTC")),
                ("baseline_eta_utc", pa.timestamp("us", tz="UTC")),
                ("curr_cell_id", pa.string()),
                ("dest_cell_id", pa.string()),
                ("dest_eta_valid_time_utc", pa.timestamp("us", tz="UTC")),
                ("dest_eta_horizon_h", pa.float32()),
                ("dest_eta_vintage_k", pa.int8()),
                ("dest_eta_nominal_forecast_time_utc", pa.timestamp("us", tz="UTC")),
                ("dest_eta_safety_margin_h", pa.float32()),
                ("forecast_model", pa.string()),
            ]
        )
        ra_schema = pa.schema(
            [
                ("sample_id", pa.int64()),
                ("route_match_status", pa.string()),
                ("route_n_intermediate_stops", pa.int16()),
                ("route_n_resolved_stops", pa.int16()),
                ("route_mid_safety_margin_h", pa.float32()),
                ("route_agg_min_safety_margin_h", pa.float32()),
                ("forecast_model", pa.string()),
            ]
        )
        return (
            pa.Table.from_pandas(pd.DataFrame(ctx_records), preserve_index=False),
            pa.Table.from_pandas(pd.DataFrame(tgt_records), preserve_index=False) if include_targets else None,
            pa.Table.from_pylist(ff_records, schema=ff_schema),
            pa.Table.from_pylist(rf_records, schema=rf_schema),
            pa.Table.from_pylist(fa_records, schema=fa_schema),
            pa.Table.from_pylist(ra_records, schema=ra_schema),
        )

    # Write 2 train partitions (optionally shuffling weather rows across partitions & order)
    tr_p0_rows = train_rows[:4]
    tr_p1_rows = train_rows[4:]
    c0, t0, ff0, rf0, fa0, ra0 = _to_tables(tr_p0_rows, True)
    c1, t1, ff1, rf1, fa1, ra1 = _to_tables(tr_p1_rows, True)
    pq.write_table(c0, v22 / "context" / "train" / "000.parquet")
    pq.write_table(c1, v22 / "context" / "train" / "001.parquet")
    if shuffle_weather_partitions:
        # Swap partitions and reverse row orders for targets & weather!
        pq.write_table(t1.take(list(range(t1.num_rows - 1, -1, -1))), v22 / "targets" / "train" / "000.parquet")
        pq.write_table(t0.take(list(range(t0.num_rows - 1, -1, -1))), v22 / "targets" / "train" / "001.parquet")
        pq.write_table(ff1.take([3, 1, 2, 0]), wv2_out / "forecast_features" / "train" / "000.parquet")
        pq.write_table(ff0.take([2, 0, 3, 1]), wv2_out / "forecast_features" / "train" / "001.parquet")
        pq.write_table(rf1.take([1, 3, 0, 2]), wv2_out / "route_features" / "train" / "000.parquet")
        pq.write_table(rf0.take([3, 2, 1, 0]), wv2_out / "route_features" / "train" / "001.parquet")
        pq.write_table(fa1, wv2_out / "audit" / "forecast_audit" / "train" / "000.parquet")
        pq.write_table(fa0, wv2_out / "audit" / "forecast_audit" / "train" / "001.parquet")
        pq.write_table(ra1, wv2_out / "audit" / "route_audit" / "train" / "000.parquet")
        pq.write_table(ra0, wv2_out / "audit" / "route_audit" / "train" / "001.parquet")
    else:
        pq.write_table(t0, v22 / "targets" / "train" / "000.parquet")
        pq.write_table(t1, v22 / "targets" / "train" / "001.parquet")
        pq.write_table(ff0, wv2_out / "forecast_features" / "train" / "000.parquet")
        pq.write_table(ff1, wv2_out / "forecast_features" / "train" / "001.parquet")
        pq.write_table(rf0, wv2_out / "route_features" / "train" / "000.parquet")
        pq.write_table(rf1, wv2_out / "route_features" / "train" / "001.parquet")
        pq.write_table(fa0, wv2_out / "audit" / "forecast_audit" / "train" / "000.parquet")
        pq.write_table(fa1, wv2_out / "audit" / "forecast_audit" / "train" / "001.parquet")
        pq.write_table(ra0, wv2_out / "audit" / "route_audit" / "train" / "000.parquet")
        pq.write_table(ra1, wv2_out / "audit" / "route_audit" / "train" / "001.parquet")

    # Write 1 validation partition (NO validation targets!)
    vc, _, vff, vrf, vfa, vra = _to_tables(val_rows, False)
    pq.write_table(vc, v22 / "context" / "validation" / "000.parquet")
    pq.write_table(vff, wv2_out / "forecast_features" / "validation" / "000.parquet")
    pq.write_table(vrf, wv2_out / "route_features" / "validation" / "000.parquet")
    pq.write_table(vfa, wv2_out / "audit" / "forecast_audit" / "validation" / "000.parquet")
    pq.write_table(vra, wv2_out / "audit" / "route_audit" / "validation" / "000.parquet")

    # Build matching synthetic H4 L1..L5.parquet & manifest.json from train_rows
    tr_df = pd.DataFrame(
        [
            {
                "journey_id": r["jid"],
                "train_no": r["tno"],
                "train_type_normalized": r["ttype"],
                "current_station_code": r["cs"],
                "destination_station_code": r["ds"],
                "delay_bucket": np.int8(bucket_delay_scalar(r["cdelay"])),
                "duration_bucket": np.int8(bucket_duration_scalar(r["sdur"])),
                "r": float(r["arr_delay"] - r["cdelay"]),
            }
            for r in train_rows
        ]
    )
    h4_files = {}
    for lvl in H5_LEVELS:
        keys = list(H5_LEVEL_KEYS[lvl])
        g = (
            tr_df.groupby(keys, sort=True)
            .agg(
                sample_count=("r", "count"),
                journey_count=("journey_id", "nunique"),
                median_change=("r", "median"),
                mean_change=("r", "mean"),
                q25=("r", lambda s: float(np.quantile(s, 0.25))),
                q75=("r", lambda s: float(np.quantile(s, 0.75))),
            )
            .reset_index()
        )
        tbl_path = h4 / f"{lvl}.parquet"
        pq.write_table(pa.Table.from_pandas(g, preserve_index=False), tbl_path)
        h4_files[lvl] = {"path": f"{lvl}.parquet", "rows": len(g), "sha256": sha256_file(tbl_path)}

    h4_manifest_bytes = canonical_json_bytes({"contract_version": "3B-v1", "release": "V2.2", "files": h4_files})
    (h4 / "manifest.json").write_bytes(h4_manifest_bytes)
    h4_sha = sha256_bytes(h4_manifest_bytes)

    # Build synthetic Stage 3C audit.json matching permitted V2.2 files
    inv = {
        "contract_version": "3C-v1",
        "release": "V2.2",
        "policy": {"path": "column_policy.json", "sha256": sha256_file(v22 / "column_policy.json")},
        "feature_selector": {"path": "code/features.py", "sha256": sha256_file(v22 / "code" / "features.py")},
        "splits": {
            "train": {
                "context": {
                    f"context/train/{p.name}": sha256_file(p) for p in sorted((v22 / "context" / "train").glob("*.parquet"))
                },
                "targets": {
                    f"targets/train/{p.name}": sha256_file(p) for p in sorted((v22 / "targets" / "train").glob("*.parquet"))
                },
            },
            "validation": {
                "context": {
                    f"context/validation/{p.name}": sha256_file(p)
                    for p in sorted((v22 / "context" / "validation").glob("*.parquet"))
                },
            },
        },
    }
    data_id = sha256_bytes(canonical_json_bytes(inv, pretty=False))
    audit3c_path = audit3c_dir / "audit.json"
    audit3c_path.write_bytes(canonical_json_bytes({"status": "complete", "data_id": data_id, "inventory": inv}))

    # Metadata JSON inside weather release
    (wv2_out / "validation_report.json").write_bytes(canonical_json_bytes({"all_checks_passed": True}))

    if conflicting_weather_copy:
        alt = root / "data" / "weather" / "weather_v2" / "data" / "weather" / "weather_v2_forecasts_20261219" / "output"
        alt.mkdir(parents=True, exist_ok=True)
        (alt / "validation_report.json").write_bytes(canonical_json_bytes({"all_checks_passed": False}))

    return {
        "repo_root": root,
        "v22_root": v22,
        "h4_dir": h4,
        "weather_root": wv2,
        "stage3c_audit": audit3c_path,
        "data_id": data_id,
        "h4_sha": h4_sha,
    }


class TestBucketingAndGuards(unittest.TestCase):
    def test_delay_bucket_edges_negatives_and_zeros(self) -> None:
        # Edges = [0, 15, 30, 60, 120, 240] using bisect_right
        cases = [
            (-100.0, 0),
            (-0.001, 0),
            (0.0, 1),
            (14.999, 1),
            (15.0, 2),
            (29.999, 2),
            (30.0, 3),
            (60.0, 4),
            (120.0, 5),
            (239.999, 5),
            (240.0, 6),
            (999.0, 6),
        ]
        for val, exp in cases:
            self.assertEqual(bucket_delay_scalar(val), exp, f"val={val}")
        arr = bucket_delay_array(pa.array([v for v, _ in cases], type=pa.float64()))
        self.assertEqual(arr.type, pa.int8())
        self.assertEqual(arr.to_pylist(), [e for _, e in cases])

    def test_duration_bucket_edges_and_negative_rejection(self) -> None:
        # Edges = [30, 60, 120, 240, 480]
        cases = [(0.0, 0), (29.9, 0), (30.0, 1), (60.0, 2), (120.0, 3), (240.0, 4), (480.0, 5), (1500.0, 5)]
        for val, exp in cases:
            self.assertEqual(bucket_duration_scalar(val), exp)
        arr = bucket_duration_array(pa.array([v for v, _ in cases], type=pa.float64()))
        self.assertEqual(arr.to_pylist(), [e for _, e in cases])
        with self.assertRaises(InputContractError):
            bucket_duration_scalar(-1.0)
        with self.assertRaises(InputContractError):
            bucket_duration_array(pa.array([10.0, -0.1], type=pa.float64()))

    def test_nonfinite_delay_and_duration_rejected(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(InputContractError):
                bucket_delay_scalar(bad)
            with self.assertRaises(InputContractError):
                bucket_duration_scalar(bad)
            with self.assertRaises(InputContractError):
                bucket_delay_array(pa.array([0.0, bad], type=pa.float64()))

    def test_fog_a_thresholds_unknown_clear_and_invalid(self) -> None:
        self.assertIsNone(bucket_fog_a_scalar(None))
        self.assertEqual(bucket_fog_a_scalar(0), 0)
        self.assertEqual(bucket_fog_a_scalar(1), 1)
        for bad in (-1, 2, 0.5, float("nan"), float("inf"), True, False):
            with self.assertRaises(InputContractError):
                bucket_fog_a_scalar(bad)

        arr = bucket_fog_a_array(pa.array([None, 0, 1, 0], type=pa.int8()))
        self.assertEqual(arr.type, pa.int8())
        self.assertEqual(arr.to_pylist(), [None, 0, 1, 0])

        with self.assertRaises(InputContractError):
            bucket_fog_a_array(pa.array([0, 2], type=pa.int8()))
        with self.assertRaises(InputContractError):
            bucket_fog_a_array(pa.array([0.0, float("nan")], type=pa.float64()))

    def test_fog_b_thresholds_unknown_clear_partial_zero_and_invalid(self) -> None:
        # Unknown vs clear vs partial vs high
        self.assertIsNone(bucket_fog_b_scalar(None, None))
        self.assertIsNone(bucket_fog_b_scalar(None, 1.0))
        self.assertIsNone(bucket_fog_b_scalar(0.0, None))
        self.assertIsNone(bucket_fog_b_scalar(0.0, 0.0))
        self.assertIsNone(bucket_fog_b_scalar(None, 0.0, resolved_stops=0))

        self.assertEqual(bucket_fog_b_scalar(0.0, 0.25, resolved_stops=1), 0)
        self.assertEqual(bucket_fog_b_scalar(1e-6, 0.5, resolved_stops=2), 1)
        self.assertEqual(bucket_fog_b_scalar(0.499999, 1.0, resolved_stops=4), 1)
        self.assertEqual(bucket_fog_b_scalar(0.5, 1.0, resolved_stops=4), 2)
        self.assertEqual(bucket_fog_b_scalar(1.0, 0.5, resolved_stops=2), 2)

        # NaN, Inf, out-of-range, contradictory resolved stops
        for f, c, rs in [
            (float("nan"), 1.0, 1),
            (0.2, float("nan"), 1),
            (float("inf"), 1.0, 1),
            (-0.01, 1.0, 1),
            (1.01, 1.0, 1),
            (0.2, -0.1, 1),
            (0.2, 1.1, 1),
            (0.2, 0.5, 0),
            (None, 0.5, 0),
        ]:
            with self.assertRaises(InputContractError):
                bucket_fog_b_scalar(f, c, resolved_stops=rs)

        fb, cov = bucket_fog_b_array(
            pa.array([None, None, 0.0, 0.001, 0.4999, 0.5, 1.0], type=pa.float32()),
            pa.array([None, 0.0, 0.5, 0.25, 1.0, 1.0, 0.5], type=pa.float32()),
            pa.array([0, 0, 2, 1, 4, 4, 2], type=pa.int16()),
        )
        self.assertEqual(fb.type, pa.int8())
        self.assertEqual(cov.type, pa.float64())
        self.assertEqual(fb.to_pylist(), [None, None, 0, 1, 1, 2, 2])

        # Vectorized IEEE NaN rejection
        with self.assertRaises(InputContractError):
            bucket_fog_b_array(
                pa.array([0.0, float("nan")], type=pa.float64()),
                pa.array([1.0, 1.0], type=pa.float64()),
            )

    def test_strict_feature_allowlist_and_forbidden_paths(self) -> None:
        self.assertEqual(validate_feature_columns(FEATURE_COLUMNS), FEATURE_COLUMNS)
        with self.assertRaises(InputContractError):
            validate_feature_columns(list(FEATURE_COLUMNS) + ["target_delay_change_min"])
        with self.assertRaises(InputContractError):
            validate_feature_columns(["delay_departure_min"] + list(FEATURE_COLUMNS[1:]))
        with self.assertRaises(InputContractError):
            validate_feature_columns(list(reversed(FEATURE_COLUMNS)))

        for bad_path in (
            r"C:\repo\V2.2\Release\context\test\000.parquet",
            r"C:\repo\V2.2\Release\context\boundary_quarantine\000.parquet",
            r"C:\repo\V2.2\Release\targets\validation\000.parquet",
            r"C:\repo\models\weather\local\inputs\h5_v1\validation\labels\part-000.parquet",
        ):
            with self.assertRaises(InputContractError):
                assert_not_forbidden_path(bad_path)


class TestSyntheticPipelineIntegration(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix="h5_agent1_test_"))

    def tearDown(self) -> None:
        shutil.rmtree(self._tmp, ignore_errors=True)

    def test_end_to_end_publish_shuffled_invariance_and_consumer_subsets(self) -> None:
        fx1 = _build_synthetic_fixture(self._tmp / "run1", shuffle_weather_partitions=False)
        out1 = self._tmp / "out1" / "h5_v1"
        res1 = run_inputs_pipeline(
            repo_root=fx1["repo_root"],
            out_dir=out1,
            expected_data_id=fx1["data_id"],
            expected_h4_manifest_sha256=fx1["h4_sha"],
            enforce_release_counts=False,
        )
        self.assertFalse(res1["reused"])
        self.assertTrue((out1 / "manifest.json").is_file())
        self.assertFalse((out1 / "validation" / "labels").exists())

        # Check leading-zero train_no, string journey_id, negative/zero delay, midnight IST, date32, nullable fog
        tf0 = pq.read_table(out1 / "train" / "features" / "part-000.parquet")
        self.assertTrue(tf0.schema.equals(FEATURE_SCHEMA, check_metadata=False))
        d0 = tf0.to_pydict()
        self.assertEqual(d0["sample_id"], [101, 102, 103, 104])
        self.assertEqual(d0["train_no"], ["01025", "01025", "01025", "01025"])
        self.assertEqual(d0["journey_id"], ["01025|2025-12-01", "01025|2025-12-02", "01025|2025-12-03", "01025|2025-12-04"])
        self.assertEqual(d0["current_delay_min"], [-5.0, 0.0, 15.0, 15.0])
        self.assertEqual(d0["delay_bucket"], [0, 1, 2, 2])
        self.assertEqual(d0["fog_a"], [1, 1, 1, 0])
        self.assertEqual(d0["fog_b"], [2, 2, 2, 0])
        self.assertEqual(d0["journey_date"][0], date(2025, 12, 1))
        self.assertEqual(d0["prediction_timestamp_ist"][0].tzinfo, IST)

        tf1 = pq.read_table(out1 / "train" / "features" / "part-001.parquet").to_pydict()
        self.assertEqual(tf1["fog_a"], [1, 1, 0, None])
        self.assertEqual(tf1["fog_b"], [1, None, None, None])

        # Idempotent reuse on identical rerun
        res1_again = run_inputs_pipeline(
            repo_root=fx1["repo_root"],
            out_dir=out1,
            expected_data_id=fx1["data_id"],
            expected_h4_manifest_sha256=fx1["h4_sha"],
            enforce_release_counts=False,
        )
        self.assertTrue(res1_again["reused"])
        self.assertEqual(res1_again["manifest_sha256"], res1["manifest_sha256"])

        # Consumer subset verification: inference/evaluation handoff without train files must pass subset="validation"!
        val_handoff = self._tmp / "val_handoff"
        shutil.copytree(out1, val_handoff)
        shutil.rmtree(val_handoff / "train")
        v_sub = verify_stage_manifest(val_handoff, subset="validation", expected_data_id=fx1["data_id"])
        self.assertGreater(v_sub["verified_file_count"], 0)
        with self.assertRaises(InputContractError):
            verify_stage_manifest(val_handoff, subset="all", expected_data_id=fx1["data_id"])

        # Shuffled partitions & shuffled row orders produce byte-identical feature tables!
        fx2 = _build_synthetic_fixture(self._tmp / "run2", shuffle_weather_partitions=True)
        out2 = self._tmp / "out2" / "h5_v1"
        run_inputs_pipeline(
            repo_root=fx2["repo_root"],
            out_dir=out2,
            expected_data_id=fx2["data_id"],
            expected_h4_manifest_sha256=fx2["h4_sha"],
            enforce_release_counts=False,
        )
        for rel in (
            "train/features/part-000.parquet",
            "train/features/part-001.parquet",
            "train/labels/part-000.parquet",
            "train/labels/part-001.parquet",
            "validation/features/part-000.parquet",
        ):
            self.assertEqual(
                pq.read_table(out1 / rel).to_pydict(),
                pq.read_table(out2 / rel).to_pydict(),
                f"Shuffled partition mismatch on {rel}",
            )

    def test_timestamp_and_feature_invariance_under_future_outcome_changes(self) -> None:
        fx_a = _build_synthetic_fixture(self._tmp / "inv_a", mutate_future_targets=False)
        fx_b = _build_synthetic_fixture(self._tmp / "inv_b", mutate_future_targets=True)
        out_a = self._tmp / "out_a" / "h5_v1"
        out_b = self._tmp / "out_b" / "h5_v1"
        run_inputs_pipeline(
            repo_root=fx_a["repo_root"],
            out_dir=out_a,
            expected_data_id=fx_a["data_id"],
            expected_h4_manifest_sha256=fx_a["h4_sha"],
            enforce_release_counts=False,
        )
        run_inputs_pipeline(
            repo_root=fx_b["repo_root"],
            out_dir=out_b,
            expected_data_id=fx_b["data_id"],
            expected_h4_manifest_sha256=fx_b["h4_sha"],
            enforce_release_counts=False,
        )
        for rel in (
            "train/features/part-000.parquet",
            "train/features/part-001.parquet",
            "validation/features/part-000.parquet",
        ):
            self.assertEqual(sha256_file(out_a / rel), sha256_file(out_b / rel), f"Feature changed on {rel}")
        # Labels SHOULD differ because future outcome changed
        self.assertNotEqual(
            sha256_file(out_a / "train/labels/part-000.parquet"),
            sha256_file(out_b / "train/labels/part-000.parquet"),
        )

    def test_reject_stale_identity_and_conflicting_weather_copies(self) -> None:
        fx = _build_synthetic_fixture(self._tmp / "stale")
        with self.assertRaises(InputContractError):
            run_inputs_pipeline(
                repo_root=fx["repo_root"],
                out_dir=self._tmp / "out_stale",
                expected_data_id="0" * 64,
                expected_h4_manifest_sha256=fx["h4_sha"],
                enforce_release_counts=False,
            )
        with self.assertRaises(InputContractError):
            run_inputs_pipeline(
                repo_root=fx["repo_root"],
                out_dir=self._tmp / "out_bad_h4",
                expected_data_id=fx["data_id"],
                expected_h4_manifest_sha256="f" * 64,
                enforce_release_counts=False,
            )

        fx_conflict = _build_synthetic_fixture(self._tmp / "conflict", conflicting_weather_copy=True)
        with self.assertRaises(InputContractError):
            run_inputs_pipeline(
                repo_root=fx_conflict["repo_root"],
                out_dir=self._tmp / "out_conflict",
                expected_data_id=fx_conflict["data_id"],
                expected_h4_manifest_sha256=fx_conflict["h4_sha"],
                enforce_release_counts=False,
            )

    def test_reject_duplicates_mismatched_ids_dest_event_and_residual(self) -> None:
        # 1. Duplicate sample_id in forecast_features
        fx = _build_synthetic_fixture(self._tmp / "dup_ff")
        ff0_path = fx["weather_root"] / "output" / "forecast_features" / "train" / "000.parquet"
        tbl = pq.read_table(ff0_path)
        pq.write_table(pa.concat_tables([tbl, tbl.slice(0, 1)]), ff0_path)
        with self.assertRaises(InputContractError):
            run_inputs_pipeline(
                repo_root=fx["repo_root"],
                out_dir=self._tmp / "out_dup_ff",
                expected_data_id=fx["data_id"],
                expected_h4_manifest_sha256=fx["h4_sha"],
                enforce_release_counts=False,
            )

        # 2. Missing/unexpected sample_id in route_features
        fx2 = _build_synthetic_fixture(self._tmp / "mis_rf")
        rf0_path = fx2["weather_root"] / "output" / "route_features" / "train" / "000.parquet"
        rtbl = pq.read_table(rf0_path)
        d = rtbl.to_pydict()
        d["sample_id"][0] = 999999
        pq.write_table(pa.Table.from_pydict(d, schema=rtbl.schema), rf0_path)
        with self.assertRaises(InputContractError):
            run_inputs_pipeline(
                repo_root=fx2["repo_root"],
                out_dir=self._tmp / "out_mis_rf",
                expected_data_id=fx2["data_id"],
                expected_h4_manifest_sha256=fx2["h4_sha"],
                enforce_release_counts=False,
            )

        # 3. Mismatched destination_event_id in targets/train (re-sign 3C audit so it reaches alignment check)
        fx3 = _build_synthetic_fixture(self._tmp / "mis_dev")
        t0_path = fx3["v22_root"] / "targets" / "train" / "000.parquet"
        ttbl = pq.read_table(t0_path)
        td = ttbl.to_pydict()
        td["destination_event_id"][0] = "WRONG_EVENT"
        pq.write_table(pa.Table.from_pydict(td, schema=ttbl.schema), t0_path)
        with self.assertRaises(InputContractError):
            run_inputs_pipeline(
                repo_root=fx3["repo_root"],
                out_dir=self._tmp / "out_mis_dev",
                stage3c_audit_path=None,
                require_stage3c_audit=False,
                expected_data_id=None,
                expected_h4_manifest_sha256=fx3["h4_sha"],
                enforce_release_counts=False,
            )

        # 4. Residual sign/value mismatch in targets/train
        fx4 = _build_synthetic_fixture(self._tmp / "bad_resid")
        t0_path4 = fx4["v22_root"] / "targets" / "train" / "000.parquet"
        ttbl4 = pq.read_table(t0_path4)
        td4 = ttbl4.to_pydict()
        td4["target_delay_change_min"][0] = -td4["target_delay_change_min"][0]
        pq.write_table(pa.Table.from_pydict(td4, schema=ttbl4.schema), t0_path4)
        with self.assertRaises(InputContractError):
            run_inputs_pipeline(
                repo_root=fx4["repo_root"],
                out_dir=self._tmp / "out_bad_resid",
                stage3c_audit_path=None,
                require_stage3c_audit=False,
                expected_data_id=None,
                expected_h4_manifest_sha256=fx4["h4_sha"],
                enforce_release_counts=False,
            )

    def test_refuse_overwrite_partial_output(self) -> None:
        fx = _build_synthetic_fixture(self._tmp / "partial")
        out_dir = self._tmp / "out_partial"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "stray.txt").write_text("partial", encoding="utf-8")
        with self.assertRaises(InputContractError):
            run_inputs_pipeline(
                repo_root=fx["repo_root"],
                out_dir=out_dir,
                expected_data_id=fx["data_id"],
                expected_h4_manifest_sha256=fx["h4_sha"],
                enforce_release_counts=False,
            )

    def test_reject_cross_split_journey_overlap_and_safety_margin_violation(self) -> None:
        # 1. Cross-split journey_id leakage
        fx = _build_synthetic_fixture(self._tmp / "xsplit")
        vctx = fx["v22_root"] / "context" / "validation" / "000.parquet"
        vtbl = pq.read_table(vctx)
        vd = vtbl.to_pydict()
        vd["journey_id"][0] = "01025|2025-12-01"  # exists in train!
        pq.write_table(pa.Table.from_pydict(vd, schema=vtbl.schema), vctx)
        with self.assertRaises(InputContractError):
            run_inputs_pipeline(
                repo_root=fx["repo_root"],
                out_dir=self._tmp / "out_xsplit",
                stage3c_audit_path=None,
                require_stage3c_audit=False,
                expected_data_id=None,
                expected_h4_manifest_sha256=fx["h4_sha"],
                enforce_release_counts=False,
            )

        # 2. Forecast safety margin < 6 hours (time eligibility violation)
        fx2 = _build_synthetic_fixture(self._tmp / "margin")
        fa0 = fx2["weather_root"] / "output" / "audit" / "forecast_audit" / "train" / "000.parquet"
        fatbl = pq.read_table(fa0)
        fd = fatbl.to_pydict()
        # Shift nominal forecast time to be only 2 hours before t_pred (violating >= 6h safety margin)
        fd["dest_eta_nominal_forecast_time_utc"][0] = fd["t_pred_utc"][0] - timedelta(hours=2)
        pq.write_table(pa.Table.from_pydict(fd, schema=fatbl.schema), fa0)
        with self.assertRaises(InputContractError):
            run_inputs_pipeline(
                repo_root=fx2["repo_root"],
                out_dir=self._tmp / "out_margin",
                expected_data_id=fx2["data_id"],
                expected_h4_manifest_sha256=fx2["h4_sha"],
                enforce_release_counts=False,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
