"""Offline corrected weather model benchmark using strictly pre-cutoff cached data.

Fixes the Phase 1 benchmark window leak (118 METAR observations on/after 2026-01-16 00:00 IST)
by filtering raw METAR observations on exact `obs_utc` BEFORE hourly aggregation:

- Training selection period (Dec 2025 IST):
    2025-12-01 00:00:00+05:30 <= obs < 2026-01-01 00:00:00+05:30
    (2025-11-30 18:30:00 UTC  <= obs < 2025-12-31 18:30:00 UTC)
- Validation assessment period (Jan 1-15 2026 IST):
    2026-01-01 00:00:00+05:30 <= obs < 2026-01-16 00:00:00+05:30
    (2025-12-31 18:30:00 UTC  <= obs < 2026-01-15 18:30:00 UTC)
- Sealed testing boundary (strictly excluded):
    obs >= 2026-01-16 00:00:00+05:30 (2026-01-15 18:30:00 UTC)

Distinguishes three ground-truth METAR event definitions per UTC hour:
1. `explicit_fg`: any report in the hour contains a METAR fog code (FG, MIFG, BCFG, PRFG, FZFG, VCFG)
2. `low_vis_lt_1km`: any report in the hour has numeric visibility < 1000 m
3. `combined_fg_or_lt_1km`: explicit_fg OR low_vis_lt_1km (matching original Phase 1 definition)

Honest limitation:
Only DWD `icon_global` was cached in `output/grid_prev_runs_hourly.parquet` (0.125-deg grid).
Competing models (`ecmwf_ifs`, `ukmo_global_deterministic_10km`, `gfs_global`) were queried
interactively during Phase 1 without persisting raw responses to disk, so their strictly
pre-cutoff recomputation cannot be performed offline without new API calls.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    FORECAST_MODEL,
    GRID_RESOLUTION_DEG,
    OUTPUT_DIR,
    POTENTIAL_FOG_MAX_DPD_C,
    POTENTIAL_FOG_MAX_WIND_KMH,
    POTENTIAL_FOG_MIN_RH_PCT,
    WMO_FOG_CODES,
    format_cell_id,
    require_weather_v1_file,
    snap_to_grid,
)

# Exact IST evaluation boundaries expressed in UTC
TRAIN_START_UTC = pd.Timestamp("2025-11-30 18:30:00+00:00")  # 2025-12-01 00:00:00+05:30
B1_VAL_START_UTC = pd.Timestamp("2025-12-31 18:30:00+00:00")  # 2026-01-01 00:00:00+05:30
B2_TEST_START_UTC = pd.Timestamp("2026-01-15 18:30:00+00:00")  # 2026-01-16 00:00:00+05:30

_FG_TOKEN_RE = re.compile(r"^(?:[+-]|VC)?(?:MI|PR|BC|DR|BL|SH|TS|FZ)?FG$")


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(math.sqrt(min(1.0, max(0.0, a))))


def _has_explicit_fg(wxcodes: object) -> bool:
    if wxcodes is None or (isinstance(wxcodes, float) and np.isnan(wxcodes)):
        return False
    tokens = str(wxcodes).strip().upper().split()
    return any(_FG_TOKEN_RE.match(tok) for tok in tokens)


def _confusion_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    yt = y_true.astype(bool)
    yp = y_pred.astype(bool)
    tp = int(np.sum(yp & yt))
    fp = int(np.sum(yp & ~yt))
    fn = int(np.sum(~yp & yt))
    tn = int(np.sum(~yp & ~yt))
    prec = round(tp / (tp + fp), 6) if (tp + fp) > 0 else None
    rec = round(tp / (tp + fn), 6) if (tp + fn) > 0 else None
    if prec is not None and rec is not None and (prec + rec) > 0:
        f1 = round(2.0 * prec * rec / (prec + rec), 6)
    elif (tp + fn) > 0:
        f1 = 0.0
    else:
        f1 = None
    return {
        "n": int(len(yt)),
        "actual_positive": tp + fn,
        "predicted_positive": tp + fp,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "precision": prec,
        "recall": rec,
        "f1": f1,
    }


def _evaluate_slice(df: pd.DataFrame) -> dict:
    if df.empty:
        return {"n_hours": 0}

    t_valid_1 = df["tmpc"].notna() & df["temperature_2m_previous_day1"].notna()
    t_valid_2 = df["tmpc"].notna() & df["temperature_2m_previous_day2"].notna()
    d_valid_1 = df["dwpc"].notna() & df["dew_point_2m_previous_day1"].notna()
    d_valid_2 = df["dwpc"].notna() & df["dew_point_2m_previous_day2"].notna()

    t_mae_d1 = round(float((df.loc[t_valid_1, "temperature_2m_previous_day1"] - df.loc[t_valid_1, "tmpc"]).abs().mean()), 4) if t_valid_1.any() else None
    t_mae_d2 = round(float((df.loc[t_valid_2, "temperature_2m_previous_day2"] - df.loc[t_valid_2, "tmpc"]).abs().mean()), 4) if t_valid_2.any() else None
    d_mae_d1 = round(float((df.loc[d_valid_1, "dew_point_2m_previous_day1"] - df.loc[d_valid_1, "dwpc"]).abs().mean()), 4) if d_valid_1.any() else None
    d_mae_d2 = round(float((df.loc[d_valid_2, "dew_point_2m_previous_day2"] - df.loc[d_valid_2, "dwpc"]).abs().mean()), 4) if d_valid_2.any() else None

    dpd1 = df["temperature_2m_previous_day1"] - df["dew_point_2m_previous_day1"]
    dpd2 = df["temperature_2m_previous_day2"] - df["dew_point_2m_previous_day2"]

    preds = {
        "wmo_45_48_day1": df["weather_code_previous_day1"].isin(WMO_FOG_CODES).to_numpy(),
        "wmo_45_48_day2": df["weather_code_previous_day2"].isin(WMO_FOG_CODES).to_numpy(),
        "potential_fog_day1": (
            (dpd1 < POTENTIAL_FOG_MAX_DPD_C)
            & (df["relative_humidity_2m_previous_day1"] > POTENTIAL_FOG_MIN_RH_PCT)
            & (df["wind_speed_10m_previous_day1"] < POTENTIAL_FOG_MAX_WIND_KMH)
        ).to_numpy(),
        "potential_fog_day2": (
            (dpd2 < POTENTIAL_FOG_MAX_DPD_C)
            & (df["relative_humidity_2m_previous_day2"] > POTENTIAL_FOG_MIN_RH_PCT)
            & (df["wind_speed_10m_previous_day2"] < POTENTIAL_FOG_MAX_WIND_KMH)
        ).to_numpy(),
    }

    events = {
        "explicit_fg": df["any_explicit_fg"].to_numpy(),
        "low_vis_lt_1km": df["any_low_vis_lt_1km"].to_numpy(),
        "combined_fg_or_lt_1km": df["any_combined_fg_or_lt_1km"].to_numpy(),
    }

    out = {
        "n_hours": int(len(df)),
        "n_raw_metar_reports": int(df["n_raw_reports"].sum()),
        "min_hour_utc": str(df["hour"].min()),
        "max_hour_utc": str(df["hour"].max()),
        "t_mae_day1_c": t_mae_d1,
        "t_mae_day2_c": t_mae_d2,
        "d_mae_day1_c": d_mae_d1,
        "d_mae_day2_c": d_mae_d2,
        "event_counts": {k: int(v.sum()) for k, v in events.items()},
        "confusion_matrices": {},
    }
    for ev_name, y_true in events.items():
        out["confusion_matrices"][ev_name] = {
            rule_name: _confusion_metrics(y_true, y_pred)
            for rule_name, y_pred in preds.items()
        }
    return out


def run_benchmark(
    obs_path: Path | None = None,
    grid_path: Path | None = None,
    ret_coords_path: Path | None = None,
    out_path: Path | None = None,
) -> dict:
    obs_path = obs_path or require_weather_v1_file(Path("output") / "observations.parquet")
    grid_path = grid_path or (OUTPUT_DIR / "grid_prev_runs_hourly.parquet")
    ret_coords_path = ret_coords_path or (OUTPUT_DIR / "returned_coordinates_v2.csv")
    out_path = out_path or (OUTPUT_DIR / "model_benchmark_corrected.json")

    obs = pd.read_parquet(obs_path)
    obs = obs[~obs["ambiguous_same_time"].astype(bool)].copy()
    obs["obs_utc"] = pd.to_datetime(obs["obs"], utc=True).astype("datetime64[ns, UTC]")

    # STRICT pre-cutoff filter BEFORE hourly aggregation
    n_total_obs = int(len(obs))
    n_before_train_start = int((obs["obs_utc"] < TRAIN_START_UTC).sum())
    n_on_or_after_b2 = int((obs["obs_utc"] >= B2_TEST_START_UTC).sum())

    obs_allowed = obs[
        (obs["obs_utc"] >= TRAIN_START_UTC) & (obs["obs_utc"] < B2_TEST_START_UTC)
    ].copy()
    assert (obs_allowed["obs_utc"] < B2_TEST_START_UTC).all(), "Post-cutoff METAR leaked into benchmark"

    # Assign period strictly by exact observation timestamp BEFORE hourly aggregation
    # Note: 2025-12-31 18:30 UTC splits the 18:00 UTC hour cleanly by period when grouping by (period, station, hour).
    obs_allowed["period"] = np.where(
        obs_allowed["obs_utc"] < B1_VAL_START_UTC,
        "train_dec_2025_ist",
        "validation_jan_1_15_2026_ist",
    )
    obs_allowed["hour"] = obs_allowed["obs_utc"].dt.floor("h")
    obs_allowed["explicit_fg"] = [_has_explicit_fg(v) for v in obs_allowed["wxcodes"]]
    obs_allowed["low_vis_lt_1km"] = obs_allowed["vis_m"].notna() & (obs_allowed["vis_m"] < 1000.0)
    obs_allowed["combined_fg_or_lt_1km"] = obs_allowed["explicit_fg"] | obs_allowed["low_vis_lt_1km"]

    obs_hr = (
        obs_allowed.groupby(["period", "station", "hour"], as_index=False)
        .agg(
            n_raw_reports=("observation_id", "size"),
            tmpc=("tmpc", "mean"),
            dwpc=("dwpc", "mean"),
            min_vis_m=("vis_m", "min"),
            any_explicit_fg=("explicit_fg", "any"),
            any_low_vis_lt_1km=("low_vis_lt_1km", "any"),
            any_combined_fg_or_lt_1km=("combined_fg_or_lt_1km", "any"),
        )
    )

    # Map each airport to its exact snapped 0.125-deg cached cell (only airports whose snapped cell exists in cache)
    grid = pd.read_parquet(grid_path)
    ret_df = pd.read_csv(ret_coords_path).set_index("cell_id")
    cached_cells = set(grid["cell_id"].unique())

    ap_coords = obs[["station", "lat", "lon"]].drop_duplicates().sort_values("station")
    airport_mapping = {}
    for r in ap_coords.itertuples(index=False):
        slat = snap_to_grid(float(r.lat), GRID_RESOLUTION_DEG)
        slon = snap_to_grid(float(r.lon), GRID_RESOLUTION_DEG)
        cid = format_cell_id(slat, slon)
        in_cache = cid in cached_cells
        disp_km = None
        if in_cache and cid in ret_df.index:
            disp_km = round(
                _haversine_km(
                    float(r.lat),
                    float(r.lon),
                    float(ret_df.at[cid, "returned_lat"]),
                    float(ret_df.at[cid, "returned_lon"]),
                ),
                3,
            )
        airport_mapping[str(r.station)] = {
            "airport_lat": float(r.lat),
            "airport_lon": float(r.lon),
            "snapped_0125_cell_id": cid,
            "in_cached_grid": in_cache,
            "airport_to_returned_grid_km": disp_km,
        }

    obs_hr["cell_id"] = obs_hr["station"].map(lambda s: airport_mapping[s]["snapped_0125_cell_id"])
    obs_hr["in_cache"] = obs_hr["station"].map(lambda s: airport_mapping[s]["in_cached_grid"])

    merged = obs_hr[obs_hr["in_cache"]].merge(
        grid,
        left_on=["cell_id", "hour"],
        right_on=["cell_id", "valid_time_utc"],
        how="inner",
    )

    periods = ["train_dec_2025_ist", "validation_jan_1_15_2026_ist"]
    primary_airports = ["VIDP", "VILK"]
    all_cached_airports = sorted(merged["station"].unique().tolist())

    icon_results = {
        "model": FORECAST_MODEL,
        "cached_on_disk": True,
        "grid_note": (
            "Evaluated offline from cached output/grid_prev_runs_hourly.parquet (0.125-deg snapped cell "
            "per airport, zero new API calls)."
        ),
        "primary_two_airports_VIDP_VILK": {},
        "all_cached_airports_pooled": {},
        "per_airport": {},
    }

    for per in periods:
        p_sub = merged[merged["period"] == per]
        p_prim = p_sub[p_sub["station"].isin(primary_airports)]
        icon_results["primary_two_airports_VIDP_VILK"][per] = _evaluate_slice(p_prim)
        icon_results["all_cached_airports_pooled"][per] = _evaluate_slice(p_sub)

    for ap in all_cached_airports:
        ap_res = {
            "mapping": airport_mapping[ap],
            "periods": {},
        }
        for per in periods:
            sub = merged[(merged["station"] == ap) & (merged["period"] == per)]
            ap_res["periods"][per] = _evaluate_slice(sub)
        icon_results["per_airport"][ap] = ap_res

    report = {
        "methodology": {
            "strict_pre_aggregation_timestamp_filter": True,
            "train_period_ist": "2025-12-01 00:00:00+05:30 to < 2026-01-01 00:00:00+05:30",
            "train_period_utc": f"{TRAIN_START_UTC.isoformat()} to < {B1_VAL_START_UTC.isoformat()}",
            "validation_period_ist": "2026-01-01 00:00:00+05:30 to < 2026-01-16 00:00:00+05:30",
            "validation_period_utc": f"{B1_VAL_START_UTC.isoformat()} to < {B2_TEST_START_UTC.isoformat()}",
            "testing_cutoff_excluded_ist": "2026-01-16 00:00:00+05:30",
            "testing_cutoff_excluded_utc": B2_TEST_START_UTC.isoformat(),
            "raw_metar_counts": {
                "total_non_ambiguous_v1": n_total_obs,
                "excluded_before_dec1_ist": n_before_train_start,
                "excluded_on_or_after_jan16_ist_sealed_test_period": n_on_or_after_b2,
                "retained_train_dec_ist": int((obs_allowed["period"] == "train_dec_2025_ist").sum()),
                "retained_validation_jan_1_15_ist": int((obs_allowed["period"] == "validation_jan_1_15_2026_ist").sum()),
            },
            "event_definitions": {
                "explicit_fg": "Any METAR in the UTC hour with wxcodes token matching FG/MIFG/BCFG/PRFG/FZFG/VCFG",
                "low_vis_lt_1km": "Any METAR in the UTC hour with numeric vis_m < 1000 m",
                "combined_fg_or_lt_1km": "explicit_fg OR low_vis_lt_1km",
            },
            "feature_thresholds_tuned": False,
            "railway_test_dataset_accessed": False,
        },
        "airport_cache_coverage": airport_mapping,
        "cached_models_evaluated_offline": {
            FORECAST_MODEL: icon_results,
        },
        "uncached_competing_models_limitation": {
            "models": ["ecmwf_ifs", "ukmo_global_deterministic_10km", "gfs_global", "ecmwf_ifs025", "meteofrance_arpege_world", "best_match"],
            "cached_on_disk": False,
            "status": "unavailable_offline_without_new_api_calls",
            "explanation": (
                "During Phase 1, competing forecast models were evaluated interactively via in-memory API calls "
                "without caching raw responses to disk. Because no new API calls are permitted without approval, "
                "their Dec-train / Jan-validation pre-cutoff metrics are NOT recomputed or fabricated here. "
                "The original unsplit Dec 1 - Jan 16 UTC Phase 1 transcript is preserved separately in the audit bundle "
                "with explicit disclosure of the 118 post-cutoff raw METARs (58 hours / 22 fog hours). "
                "Note that qualitative disqualifications observed in Phase 1 (ecmwf_ifs025 100% null weather_code; "
                "meteofrance_arpege_world 100% null wind_speed_10m; ecmwf_ifs/best_match and gfs_global emitting "
                "0/0 WMO fog codes 45/48; gfs_global ~10C dew-point bias) cannot be caused by the 58 post-cutoff hours, "
                "but full side-by-side Dec/Jan confusion matrices for competing models require explicit approval to re-query."
            ),
        },
    }

    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    report = run_benchmark()
    prim = report["cached_models_evaluated_offline"][FORECAST_MODEL]["primary_two_airports_VIDP_VILK"]
    for per, d in prim.items():
        cm_efg = d["confusion_matrices"]["explicit_fg"]["wmo_45_48_day1"]
        cm_vis = d["confusion_matrices"]["low_vis_lt_1km"]["wmo_45_48_day1"]
        cm_pf = d["confusion_matrices"]["combined_fg_or_lt_1km"]["potential_fog_day1"]
        print(
            f"[VIDP+VILK {per}] n_hr={d['n_hours']} (raw={d['n_raw_metar_reports']}) "
            f"T_MAE(d1/d2)={d['t_mae_day1_c']}/{d['t_mae_day2_c']}C D_MAE(d1/d2)={d['d_mae_day1_c']}/{d['d_mae_day2_c']}C | "
            f"WMO45->explicit_FG P={cm_efg['precision']} R={cm_efg['recall']} F1={cm_efg['f1']} | "
            f"WMO45->vis<1km P={cm_vis['precision']} R={cm_vis['recall']} F1={cm_vis['f1']} | "
            f"PFog->combined P={cm_pf['precision']} R={cm_pf['recall']} F1={cm_pf['f1']}"
        )


if __name__ == "__main__":
    main()
