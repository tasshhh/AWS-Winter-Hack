"""Empirical live METAR dissemination latency probe against NOAA Aviation Weather Center (AWC).

Strictly respects the 5-request METAR cap (uses 2 batched HTTP GET calls across all 13 Weather V1
Indian airports: 1 call for 24-hour JSON history containing `obsTime`, `receiptTime`, `reportTime`,
and `metarType`; 1 call to IEM live currents JSON to check timestamp fields exposed by IEM).
Also inspects historical Weather V1 METAR report intervals and SPECI/COR patterns read-only
(strictly < 2026-01-15 18:30 UTC).

Produces:
- metar_latency_investigation.csv
- metar_latency_summary.json
- raw_responses/awc_metar_*.{json,meta.json}
- raw_responses/iem_currents_*.{json,meta.json}
- raw_responses/metar_requests.jsonl
"""
from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parents[4]
V1_OBS = REPO_ROOT / "data" / "weather" / "weather_coverage_v1_20261218" / "output" / "observations.parquet"
INV_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = INV_ROOT / "raw_responses"
IST = timezone(timedelta(hours=5, minutes=30))

AIRPORTS_13 = [
    "VIDP", "VIDD", "VILK", "VIAR", "VEBN", "VILD", "VISM",
    "VIDN", "VIGG", "VECT", "VERB", "VIJP", "VIPT",
]
AWC_METAR_API = "https://aviationweather.gov/api/data/metar"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def parse_awc_ts(val) -> datetime | None:
    if val is None or val == "":
        return None
    if isinstance(val, (int, float)):
        return datetime.fromtimestamp(float(val), tz=timezone.utc)
    s = str(val).strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    elif " " in s and "+" not in s and "T" not in s:
        s = s.replace(" ", "T") + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
        return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
    except ValueError:
        return None


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": "FogMode-WeatherV2-MetarLatencyAudit/1.0"})

    request_log: list[dict] = []
    # Request 1: AWC JSON API with 24-hour window across all 13 Indian airports
    params_24h = {
        "ids": ",".join(AIRPORTS_13),
        "format": "json",
        "hours": 24,
    }
    t_req = datetime.now(timezone.utc)
    t0 = time.monotonic()
    resp = session.get(AWC_METAR_API, params=params_24h, timeout=30)
    elapsed = round(time.monotonic() - t0, 3)
    t_resp = datetime.now(timezone.utc)
    raw = resp.content
    (RAW_DIR / "awc_metar_24h_india13.json").write_bytes(raw)
    meta = {
        "label": "awc_metar_24h_india13",
        "endpoint": AWC_METAR_API,
        "request_url": resp.url,
        "params": params_24h,
        "request_time_utc": t_req.isoformat(),
        "request_time_ist": t_req.astimezone(IST).isoformat(),
        "response_time_utc": t_resp.isoformat(),
        "http_status": resp.status_code,
        "elapsed_sec": elapsed,
        "response_bytes": len(raw),
        "sha256": sha256_bytes(raw),
    }
    (RAW_DIR / "awc_metar_24h_india13.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    request_log.append(meta)
    resp.raise_for_status()
    records = json.loads(raw.decode("utf-8"))

    # Request 2: Inspect IEM live JSON current feed for VIDP to see exposed timestamp fields
    iem_url = "https://mesonet.agron.iastate.edu/api/1/currents.json"
    t_req2 = datetime.now(timezone.utc)
    t0_2 = time.monotonic()
    r2 = session.get(iem_url, params={"station": "VIDP"}, timeout=30)
    elapsed2 = round(time.monotonic() - t0_2, 3)
    t_resp2 = datetime.now(timezone.utc)
    raw2 = r2.content
    (RAW_DIR / "iem_currents_vidp.json").write_bytes(raw2)
    meta2 = {
        "label": "iem_currents_vidp",
        "endpoint": iem_url,
        "request_url": r2.url,
        "params": {"station": "VIDP"},
        "request_time_utc": t_req2.isoformat(),
        "request_time_ist": t_req2.astimezone(IST).isoformat(),
        "response_time_utc": t_resp2.isoformat(),
        "http_status": r2.status_code,
        "elapsed_sec": elapsed2,
        "response_bytes": len(raw2),
        "sha256": sha256_bytes(raw2),
    }
    (RAW_DIR / "iem_currents_vidp.meta.json").write_text(json.dumps(meta2, indent=2), encoding="utf-8")
    request_log.append(meta2)

    with (RAW_DIR / "metar_requests.jsonl").open("w", encoding="utf-8") as f:
        for rec in request_log:
            f.write(json.dumps(rec) + "\n")

    rows = []
    available_keys = sorted({k for r in records for k in r.keys()}) if records else []
    for r in records:
        icao = str(r.get("icaoId") or "")
        raw_ob = str(r.get("rawOb") or "")
        metar_type = str(r.get("metarType") or "")
        is_cor = " COR " in f" {raw_ob.upper()} " or raw_ob.upper().startswith(("METAR COR", "SPECI COR"))
        is_speci = metar_type.upper() == "SPECI" or raw_ob.upper().startswith("SPECI")
        obs_dt = parse_awc_ts(r.get("obsTime"))
        rcpt_dt = parse_awc_ts(r.get("receiptTime"))
        rep_dt = parse_awc_ts(r.get("reportTime"))

        rcpt_lag_min = round((rcpt_dt - obs_dt).total_seconds() / 60.0, 3) if (obs_dt and rcpt_dt) else None
        rep_diff_min = round((rep_dt - obs_dt).total_seconds() / 60.0, 3) if (obs_dt and rep_dt) else None

        rows.append(
            {
                "icao": icao,
                "metar_type": metar_type,
                "is_speci": is_speci,
                "is_cor": is_cor,
                "obs_time_utc": obs_dt.isoformat() if obs_dt else None,
                "receipt_time_utc": rcpt_dt.isoformat() if rcpt_dt else None,
                "report_time_utc": rep_dt.isoformat() if rep_dt else None,
                "receipt_minus_obs_min": rcpt_lag_min,
                "report_minus_obs_min": rep_diff_min,
                "visib": r.get("visib"),
                "wx_string": r.get("wxString"),
                "raw_metar": raw_ob,
            }
        )

    df = pd.DataFrame(rows).sort_values(["icao", "obs_time_utc"]).reset_index(drop=True)
    df.to_csv(INV_ROOT / "metar_latency_investigation.csv", index=False)

    def _quantiles(series: pd.Series) -> dict:
        s = series.dropna()
        if s.empty:
            return {"n": 0}
        return {
            "n": int(len(s)),
            "min_min": round(float(s.min()), 2),
            "p25_min": round(float(s.quantile(0.25)), 2),
            "median_min": round(float(s.median()), 2),
            "mean_min": round(float(s.mean()), 2),
            "p75_min": round(float(s.quantile(0.75)), 2),
            "p90_min": round(float(s.quantile(0.90)), 2),
            "p95_min": round(float(s.quantile(0.95)), 2),
            "max_min": round(float(s.max()), 2),
            "pct_le_10m": round(100.0 * float((s <= 10.0).mean()), 2),
            "pct_le_15m": round(100.0 * float((s <= 15.0).mean()), 2),
            "pct_le_30m": round(100.0 * float((s <= 30.0).mean()), 2),
            "pct_le_60m": round(100.0 * float((s <= 60.0).mean()), 2),
        }

    v1_df = pd.read_parquet(V1_OBS)
    v1_df["obs_utc"] = pd.to_datetime(v1_df["obs"], utc=True)
    v1_pre = v1_df[v1_df["obs_utc"] < pd.Timestamp("2026-01-15 18:30:00+00:00")].copy()
    v1_pre["is_speci"] = v1_pre["metar"].fillna("").str.upper().str.contains(r"\bSPECI\b", regex=True)
    v1_pre["is_cor"] = v1_pre["metar"].fillna("").str.upper().str.contains(r"\bCOR\b", regex=True)
    v1_pre["minute"] = v1_pre["obs_utc"].dt.minute

    v1_stats = {
        "n_pre_b2_obs": int(len(v1_pre)),
        "receipt_at_utc_nonnull": int(v1_pre["receipt_at_utc"].notna().sum()),
        "n_speci_tagged": int(v1_pre["is_speci"].sum()),
        "n_cor_tagged": int(v1_pre["is_cor"].sum()),
        "pct_on_00_or_30_min": round(100.0 * float(v1_pre["minute"].isin([0, 30]).mean()), 2),
        "n_off_schedule_minutes_likely_speci_or_delayed": int((~v1_pre["minute"].isin([0, 30])).sum()),
    }

    iem_keys = []
    if r2.status_code == 200:
        j2 = json.loads(raw2.decode("utf-8"))
        if isinstance(j2, dict) and j2.get("data"):
            iem_keys = sorted(j2["data"][0].keys())

    summary = {
        "http_requests_made": len(request_log),
        "awc_available_fields": available_keys,
        "iem_live_currents_fields": iem_keys,
        "awc_24h_total_reports": int(len(df)),
        "airports_queried": AIRPORTS_13,
        "airports_returning_reports": sorted(df["icao"].unique().tolist()) if not df.empty else [],
        "airports_with_zero_reports_in_24h": sorted(set(AIRPORTS_13) - set(df["icao"].unique())) if not df.empty else AIRPORTS_13,
        "overall_receipt_minus_obs": _quantiles(df["receipt_minus_obs_min"]) if not df.empty else {},
        "by_report_type": {
            "routine_METAR_non_COR": _quantiles(df.loc[(~df["is_speci"]) & (~df["is_cor"]), "receipt_minus_obs_min"]) if not df.empty else {},
            "SPECI": _quantiles(df.loc[df["is_speci"], "receipt_minus_obs_min"]) if not df.empty else {},
            "COR": _quantiles(df.loc[df["is_cor"], "receipt_minus_obs_min"]) if not df.empty else {},
        },
        "per_airport_receipt_minus_obs": {
            ap: _quantiles(grp["receipt_minus_obs_min"])
            for ap, grp in df.groupby("icao")
        } if not df.empty else {},
        "historical_v1_pre_b2_characteristics": v1_stats,
    }
    (INV_ROOT / "metar_latency_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
