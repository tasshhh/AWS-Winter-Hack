"""Independent validation and inspection of Indian Railways train 12004 CSV.

Downloads the pinned raw CSV for train 12004 from Hugging Face without modifying
the bytes, validates CSV structure, records provenance metadata, inspects the
full dataset and winter subset (2025-12-01..2026-01-31), and runs stop-level
journey validation and leakage diagnostics.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

TRAIN_NO = "12004"
DATASET_REPO = "https://huggingface.co/datasets/yadavsaurabh/indian-railways-runs"
DATASET_REVISION = "d131017ee61b65681a1908025b93813169e8fb8f"
PINNED_CSV_URL = (
    f"https://huggingface.co/datasets/yadavsaurabh/indian-railways-runs/"
    f"resolve/{DATASET_REVISION}/trains/{TRAIN_NO}.csv"
)

WINTER_START = "2025-12-01"
WINTER_END = "2026-01-31"
TARGET_JOURNEY_DATE = "2025-12-01"

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_PATH = REPO_ROOT / "data" / "raw" / "trains" / f"{TRAIN_NO}.csv"
DEFAULT_META_PATH = REPO_ROOT / "data" / "metadata" / f"{TRAIN_NO}.json"

KEY_COLUMNS = ["train_no", "date", "station_code", "seq"]
STRING_PRESERVE_COLS = {
    "train_no": str,
    "station_code": str,
    "platform": str,
    "date": str,
    "sch_arrival": str,
    "sch_arrival_date": str,
    "sch_departure": str,
    "sch_departure_date": str,
    "act_arrival": str,
    "act_arrival_date": str,
    "act_departure": str,
    "act_departure_date": str,
    "reported_at": str,
}


def validate_csv_bytes(raw_bytes: bytes) -> dict[str, Any]:
    """Validate that raw_bytes decodes as UTF-8 CSV with consistent columns."""
    if not raw_bytes:
        raise ValueError("Downloaded payload is empty (0 bytes).")

    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Payload is not valid UTF-8 text: {exc}") from exc

    stripped = text.lstrip()
    if stripped.startswith("<!DOCTYPE html") or stripped.startswith("<html"):
        raise ValueError("Downloaded payload appears to be HTML, not a CSV file.")

    reader = csv.reader(io.StringIO(text))
    try:
        header = next(reader)
    except StopIteration as exc:
        raise ValueError("CSV payload has no header row.") from exc

    if len(header) < 2:
        raise ValueError(f"CSV header has fewer than 2 columns: {header!r}")

    expected_cols = len(header)
    data_rows = 0
    bad_width_rows = 0
    for row in reader:
        if not row:
            continue
        data_rows += 1
        if len(row) != expected_cols:
            bad_width_rows += 1

    if data_rows == 0:
        raise ValueError("CSV header found, but file contains 0 data rows.")
    if bad_width_rows > 0:
        raise ValueError(
            f"CSV contains {bad_width_rows} rows whose column count differs from header ({expected_cols})."
        )

    return {
        "valid_csv": True,
        "header": header,
        "column_count": expected_cols,
        "data_row_count": data_rows,
    }


def download_raw_csv(
    url: str,
    dest_path: Path,
    meta_path: Path,
    timeout: int = 60,
    force: bool = False,
) -> dict[str, Any]:
    """Download pinned CSV bytes without modification and record metadata."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)

    if dest_path.exists() and not force:
        raw_bytes = dest_path.read_bytes()
        csv_check = validate_csv_bytes(raw_bytes)
        sha256 = hashlib.sha256(raw_bytes).hexdigest()
        existing_meta: dict[str, Any] = {}
        if meta_path.exists():
            try:
                existing_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                existing_meta = {}
        metadata = {
            "train_no": TRAIN_NO,
            "dataset_repo": DATASET_REPO,
            "dataset_revision": DATASET_REVISION,
            "source_url": url,
            "downloaded_at_utc": existing_meta.get(
                "downloaded_at_utc",
                datetime.fromtimestamp(dest_path.stat().st_mtime, tz=timezone.utc).isoformat(),
            ),
            "http_status_code": existing_meta.get("http_status_code"),
            "content_type": existing_meta.get("content_type"),
            "etag": existing_meta.get("etag"),
            "file_path": str(dest_path.relative_to(REPO_ROOT)).replace("\\", "/"),
            "file_size_bytes": len(raw_bytes),
            "sha256": sha256,
            "csv_validation": csv_check,
            "reused_existing_file": True,
        }
        return metadata

    try:
        response = requests.get(
            url,
            timeout=timeout,
            headers={"User-Agent": "fog-mode-train-12004-validator/1.0"},
        )
        response.raise_for_status()
    except requests.exceptions.Timeout as exc:
        raise RuntimeError(f"Download timed out after {timeout}s for {url}: {exc}") from exc
    except requests.exceptions.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else "unknown"
        raise RuntimeError(f"HTTP error {status} while downloading {url}: {exc}") from exc
    except requests.exceptions.RequestException as exc:
        raise RuntimeError(f"Network error while downloading {url}: {exc}") from exc

    raw_bytes = response.content
    csv_check = validate_csv_bytes(raw_bytes)
    downloaded_at_utc = datetime.now(timezone.utc).isoformat()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()

    dest_path.write_bytes(raw_bytes)

    metadata = {
        "train_no": TRAIN_NO,
        "dataset_repo": DATASET_REPO,
        "dataset_revision": DATASET_REVISION,
        "source_url": url,
        "final_url": response.url,
        "downloaded_at_utc": downloaded_at_utc,
        "http_status_code": response.status_code,
        "content_type": response.headers.get("Content-Type"),
        "etag": response.headers.get("ETag"),
        "file_path": str(dest_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "file_size_bytes": len(raw_bytes),
        "sha256": sha256,
        "csv_validation": csv_check,
        "reused_existing_file": False,
    }
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def load_dataframes(csv_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load both typed DataFrame (preserving IDs as str) and raw-string DataFrame.

    The raw-string frame keeps empty strings distinct from literal NA tokens so
    empty-string counts can be measured accurately.
    """
    df = pd.read_csv(
        csv_path,
        dtype=STRING_PRESERVE_COLS,
        keep_default_na=True,
        low_memory=False,
    )
    df_raw = pd.read_csv(
        csv_path,
        dtype=str,
        keep_default_na=False,
        na_filter=False,
        low_memory=False,
    )
    return df, df_raw


def combine_ist_datetime(date_col: pd.Series, time_col: pd.Series) -> pd.Series:
    """Combine 'DD Mon YYYY' and 'HH:MM' into timezone-aware IST timestamps."""
    d = date_col.fillna("").astype(str).str.strip()
    t = time_col.fillna("").astype(str).str.strip()
    valid = (d != "") & (t != "")
    combined = pd.Series(pd.NA, index=date_col.index, dtype="object")
    combined.loc[valid] = d.loc[valid] + " " + t.loc[valid] + " +0530"
    return pd.to_datetime(combined, format="%d %b %Y %H:%M %z", errors="coerce")


def enrich_timestamps(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with parsed IST timestamps and independently computed delays."""
    out = df.copy()
    out["sch_arr_dt"] = combine_ist_datetime(out["sch_arrival_date"], out["sch_arrival"])
    out["act_arr_dt"] = combine_ist_datetime(out["act_arrival_date"], out["act_arrival"])
    out["sch_dep_dt"] = combine_ist_datetime(out["sch_departure_date"], out["sch_departure"])
    out["act_dep_dt"] = combine_ist_datetime(out["act_departure_date"], out["act_departure"])
    out["reported_at_dt"] = pd.to_datetime(
        out["reported_at"], format="ISO8601", errors="coerce", utc=True
    ).dt.tz_convert("Asia/Kolkata")

    out["calc_delay_arr_min"] = (
        (out["act_arr_dt"] - out["sch_arr_dt"]).dt.total_seconds() / 60.0
    )
    out["calc_delay_dep_min"] = (
        (out["act_dep_dt"] - out["sch_dep_dt"]).dt.total_seconds() / 60.0
    )
    out["report_minus_act_arr_min"] = (
        (out["reported_at_dt"] - out["act_arr_dt"]).dt.total_seconds() / 60.0
    )
    out["report_minus_act_dep_min"] = (
        (out["reported_at_dt"] - out["act_dep_dt"]).dt.total_seconds() / 60.0
    )
    out["delay_arr_diff_min"] = out["calc_delay_arr_min"] - out["delay_arrival_min"]
    out["delay_dep_diff_min"] = out["calc_delay_dep_min"] - out["delay_departure_min"]
    return out


def compute_basic_stats(df: pd.DataFrame, df_raw: pd.DataFrame, label: str) -> dict[str, Any]:
    """Compute Step 2 / Step 4 structural and missingness statistics."""
    total_rows, total_cols = df.shape

    dates_clean = df["date"].dropna().astype(str).str.strip()
    dates_clean = dates_clean[dates_clean != ""]
    unique_dates = sorted(dates_clean.unique().tolist())

    stations_clean = df["station_code"].dropna().astype(str).str.strip()
    stations_clean = stations_clean[stations_clean != ""]
    unique_stations = sorted(stations_clean.unique().tolist())

    # Station order as typically observed by median seq (fallback alphabetical)
    station_seq_order = (
        df.groupby("station_code", dropna=True)["seq"]
        .agg(["count", "median", "min", "max"])
        .sort_values(["median", "min", "station_code"], na_position="last")
    )

    missing_summary: list[dict[str, Any]] = []
    for col in df.columns:
        null_count = int(df[col].isna().sum())
        raw_series = df_raw[col]
        empty_str_count = int((raw_series == "").sum())
        whitespace_only_count = int(((raw_series != "") & (raw_series.str.strip() == "")).sum())
        # Count of missing under pandas default NA OR raw empty/whitespace string
        is_missing_any = df[col].isna() | (raw_series.str.strip() == "")
        total_missing = int(is_missing_any.sum())
        missing_summary.append(
            {
                "column": col,
                "dtype": str(df[col].dtype),
                "pandas_na": null_count,
                "empty_string": empty_str_count,
                "whitespace_only": whitespace_only_count,
                "total_missing": total_missing,
                "missing_pct": round((total_missing / total_rows * 100.0), 4) if total_rows else 0.0,
            }
        )

    exact_dup_extra_rows = int(df_raw.duplicated(keep="first").sum())
    exact_dup_all_rows = int(df_raw.duplicated(keep=False).sum())

    # Duplicate keys using raw string representation so NaN seq values are handled explicitly
    key_dup_extra_all = int(df_raw.duplicated(subset=KEY_COLUMNS, keep="first").sum())
    key_dup_groups_all = int(df_raw.duplicated(subset=KEY_COLUMNS, keep=False).sum())

    non_null_seq_mask = df_raw["seq"].str.strip() != ""
    key_dup_extra_nonnull_seq = int(
        df_raw.loc[non_null_seq_mask].duplicated(subset=KEY_COLUMNS, keep="first").sum()
    )
    key_dup_groups_nonnull_seq = int(
        df_raw.loc[non_null_seq_mask].duplicated(subset=KEY_COLUMNS, keep=False).sum()
    )

    # Also check (train_no, date, station_code) duplicates regardless of seq
    tds_dup_extra = int(
        df_raw.duplicated(subset=["train_no", "date", "station_code"], keep="first").sum()
    )
    tds_dup_all = int(
        df_raw.duplicated(subset=["train_no", "date", "station_code"], keep=False).sum()
    )

    reported_counts = df["reported"].value_counts(dropna=False).to_dict()
    halts_counts = df["halts_here"].value_counts(dropna=False).to_dict()
    departed_counts = df["departed"].value_counts(dropna=False).to_dict()
    train_names = sorted(df["train_name"].dropna().unique().tolist())
    train_types = sorted(df["train_type"].dropna().unique().tolist())
    train_nos = sorted(df["train_no"].dropna().unique().tolist())

    return {
        "subset_label": label,
        "total_rows": total_rows,
        "total_columns": total_cols,
        "columns_and_dtypes": {col: str(df[col].dtype) for col in df.columns},
        "train_nos": train_nos,
        "train_names": train_names,
        "train_types": train_types,
        "earliest_date": unique_dates[0] if unique_dates else None,
        "latest_date": unique_dates[-1] if unique_dates else None,
        "unique_journey_dates_count": len(unique_dates),
        "unique_station_codes_count": len(unique_stations),
        "unique_station_codes": unique_stations,
        "station_seq_summary": {
            st: {
                "rows": int(row["count"]),
                "seq_median": None if pd.isna(row["median"]) else float(row["median"]),
                "seq_min": None if pd.isna(row["min"]) else float(row["min"]),
                "seq_max": None if pd.isna(row["max"]) else float(row["max"]),
            }
            for st, row in station_seq_order.iterrows()
        },
        "missing_per_column": missing_summary,
        "exact_duplicate_rows_extra": exact_dup_extra_rows,
        "exact_duplicate_rows_involved": exact_dup_all_rows,
        "duplicate_key_train_date_station_seq_extra": key_dup_extra_all,
        "duplicate_key_train_date_station_seq_involved": key_dup_groups_all,
        "duplicate_key_nonnull_seq_extra": key_dup_extra_nonnull_seq,
        "duplicate_key_nonnull_seq_involved": key_dup_groups_nonnull_seq,
        "duplicate_key_train_date_station_extra": tds_dup_extra,
        "duplicate_key_train_date_station_involved": tds_dup_all,
        "reported_count": int(reported_counts.get(1, 0)),
        "unreported_count": int(reported_counts.get(0, 0)),
        "reported_value_counts": {str(k): int(v) for k, v in reported_counts.items()},
        "scheduled_halts_count": int(halts_counts.get(1, 0)),
        "pass_through_count": int(halts_counts.get(0, 0)),
        "halts_here_value_counts": {str(k): int(v) for k, v in halts_counts.items()},
        "departed_value_counts": {str(k): int(v) for k, v in departed_counts.items()},
    }


def compute_diagnostics(df_enr: pd.DataFrame) -> dict[str, Any]:
    """Compute deep data-quality, timing, and leakage diagnostics."""
    n = len(df_enr)

    # 1. Sequence diagnostics
    seq_missing = int(df_enr["seq"].isna().sum())
    seq_non_integer = int(
        (df_enr["seq"].dropna() % 1 != 0).sum()
    )
    seq_zero_or_neg = int((df_enr["seq"].dropna() <= 0).sum())

    # Check contiguity per journey (date)
    journeys_total = int(df_enr["date"].nunique())
    journeys_with_missing_seq = 0
    journeys_non_contiguous_seq = 0
    journeys_non_monotonic_seq = 0
    seq_gap_examples: list[dict[str, Any]] = []
    for jdate, grp in df_enr.groupby("date", sort=True):
        s_raw = grp["seq"]
        if s_raw.isna().any():
            journeys_with_missing_seq += 1
        s_valid = s_raw.dropna().astype(int).tolist()
        if s_valid:
            if s_valid != sorted(s_valid):
                journeys_non_monotonic_seq += 1
            diffs = [b - a for a, b in zip(s_valid, s_valid[1:])]
            if any(d != 1 for d in diffs):
                journeys_non_contiguous_seq += 1
                if len(seq_gap_examples) < 5:
                    seq_gap_examples.append(
                        {"date": jdate, "seqs": s_valid[:15], "min": min(s_valid), "max": max(s_valid)}
                    )

    # 2. Midnight / date transitions
    # Compare stop dates vs journey start date
    jdate_dt = pd.to_datetime(df_enr["date"], format="%Y-%m-%d", errors="coerce")
    sch_arr_day_offset = (df_enr["sch_arr_dt"].dt.tz_localize(None).dt.normalize() - jdate_dt).dt.days
    act_arr_day_offset = (df_enr["act_arr_dt"].dt.tz_localize(None).dt.normalize() - jdate_dt).dt.days
    sch_dep_day_offset = (df_enr["sch_dep_dt"].dt.tz_localize(None).dt.normalize() - jdate_dt).dt.days
    act_dep_day_offset = (df_enr["act_dep_dt"].dt.tz_localize(None).dt.normalize() - jdate_dt).dt.days

    sch_arr_to_dep_crosses_midnight = int(
        (
            df_enr["sch_arr_dt"].notna()
            & df_enr["sch_dep_dt"].notna()
            & (df_enr["sch_dep_dt"].dt.date > df_enr["sch_arr_dt"].dt.date)
        ).sum()
    )
    act_arr_to_dep_crosses_midnight = int(
        (
            df_enr["act_arr_dt"].notna()
            & df_enr["act_dep_dt"].notna()
            & (df_enr["act_dep_dt"].dt.date > df_enr["act_arr_dt"].dt.date)
        ).sum()
    )
    sch_to_act_arr_crosses_midnight = int(
        (
            df_enr["sch_arr_dt"].notna()
            & df_enr["act_arr_dt"].notna()
            & (df_enr["act_arr_dt"].dt.date != df_enr["sch_arr_dt"].dt.date)
        ).sum()
    )
    act_dep_before_act_arr = int(
        (
            df_enr["act_arr_dt"].notna()
            & df_enr["act_dep_dt"].notna()
            & (df_enr["act_dep_dt"] < df_enr["act_arr_dt"])
        ).sum()
    )
    sch_dep_before_sch_arr = int(
        (
            df_enr["sch_arr_dt"].notna()
            & df_enr["sch_dep_dt"].notna()
            & (df_enr["sch_dep_dt"] < df_enr["sch_arr_dt"])
        ).sum()
    )

    # 3. Negative, zero, and positive delays (source vs calculated)
    src_arr = df_enr["delay_arrival_min"]
    calc_arr = df_enr["calc_delay_arr_min"]
    both_arr = src_arr.notna() & calc_arr.notna()
    diff_arr = (calc_arr - src_arr).loc[both_arr]

    disagree_arr_any = both_arr & ((calc_arr - src_arr).abs() > 1e-6)
    disagree_arr_gt1 = both_arr & ((calc_arr - src_arr).abs() > 1.0)
    disagree_due_to_early_clamping = disagree_arr_any & (calc_arr < 0) & (src_arr == 0)
    disagree_not_early_clamping = disagree_arr_any & ~disagree_due_to_early_clamping

    # Also check rows where calc exists but source is missing, and vice versa
    calc_arr_present_src_missing = int((calc_arr.notna() & src_arr.isna()).sum())
    src_arr_present_calc_missing = int((src_arr.notna() & calc_arr.isna()).sum())

    # Departure delay comparison
    src_dep = df_enr["delay_departure_min"]
    calc_dep = df_enr["calc_delay_dep_min"]
    both_dep = src_dep.notna() & calc_dep.notna()
    disagree_dep_any = both_dep & ((calc_dep - src_dep).abs() > 1e-6)
    disagree_dep_early_clamp = disagree_dep_any & (calc_dep < 0) & (src_dep == 0)
    disagree_dep_other = disagree_dep_any & ~disagree_dep_early_clamp

    # 4. Reporting timestamp vs actual arrival & actual departure
    rep_arr_mask = (df_enr["reported"] == 1) & df_enr["reported_at_dt"].notna() & df_enr["act_arr_dt"].notna()
    rep_minus_arr = df_enr.loc[rep_arr_mask, "report_minus_act_arr_min"]

    rep_before_arr_mask = rep_arr_mask & (df_enr["report_minus_act_arr_min"] < 0)
    rep_equal_arr_mask = rep_arr_mask & (df_enr["report_minus_act_arr_min"] == 0)
    rep_after_arr_mask = rep_arr_mask & (df_enr["report_minus_act_arr_min"] > 0)

    rep_dep_mask = (df_enr["reported"] == 1) & df_enr["reported_at_dt"].notna() & df_enr["act_dep_dt"].notna()
    rep_minus_dep = df_enr.loc[rep_dep_mask, "report_minus_act_dep_min"]
    rep_before_dep_mask = rep_dep_mask & (df_enr["report_minus_act_dep_min"] < 0)
    rep_equal_dep_mask = rep_dep_mask & (df_enr["report_minus_act_dep_min"] == 0)
    rep_after_dep_mask = rep_dep_mask & (df_enr["report_minus_act_dep_min"] > 0)

    # Breakdown by halts_here and departed for rep vs dep
    rep_dep_halts_mask = rep_dep_mask & (df_enr["halts_here"] == 1)
    rep_before_dep_halts = int((rep_dep_halts_mask & (df_enr["report_minus_act_dep_min"] < 0)).sum())
    rep_at_or_after_dep_halts = int((rep_dep_halts_mask & (df_enr["report_minus_act_dep_min"] >= 0)).sum())

    # 5. Unreported rows containing apparent actual times / delays / reported_at / departed
    unrep = df_enr["reported"] == 0
    unrep_with_act_arr = int((unrep & df_enr["act_arrival"].notna() & (df_enr["act_arrival"].astype(str).str.strip() != "")).sum())
    unrep_with_act_arr_date = int((unrep & df_enr["act_arrival_date"].notna() & (df_enr["act_arrival_date"].astype(str).str.strip() != "")).sum())
    unrep_with_act_dep = int((unrep & df_enr["act_departure"].notna() & (df_enr["act_departure"].astype(str).str.strip() != "")).sum())
    unrep_with_act_dep_date = int((unrep & df_enr["act_departure_date"].notna() & (df_enr["act_departure_date"].astype(str).str.strip() != "")).sum())
    unrep_with_delay_arr = int((unrep & df_enr["delay_arrival_min"].notna()).sum())
    unrep_with_delay_dep = int((unrep & df_enr["delay_departure_min"].notna()).sum())
    unrep_with_reported_at = int((unrep & df_enr["reported_at_dt"].notna()).sum())
    unrep_with_departed_1 = int((unrep & (df_enr["departed"] == 1)).sum())
    unrep_halts = int((unrep & (df_enr["halts_here"] == 1)).sum())
    unrep_pass = int((unrep & (df_enr["halts_here"] == 0)).sum())

    # Check if unreported rows with act_arrival actually equal sch_arrival (or differ)
    unrep_act_arr_df = df_enr.loc[unrep & df_enr["act_arr_dt"].notna() & df_enr["sch_arr_dt"].notna()]
    unrep_act_arr_eq_sch = int((unrep_act_arr_df["act_arr_dt"] == unrep_act_arr_df["sch_arr_dt"]).sum())
    unrep_act_arr_ne_sch = int((unrep_act_arr_df["act_arr_dt"] != unrep_act_arr_df["sch_arr_dt"]).sum())

    # Reported rows with missing actuals or missing reported_at
    rep = df_enr["reported"] == 1
    rep_missing_act_arr = int((rep & df_enr["act_arr_dt"].isna()).sum())
    rep_missing_act_dep = int((rep & df_enr["act_dep_dt"].isna()).sum())
    rep_missing_reported_at = int((rep & df_enr["reported_at_dt"].isna()).sum())
    rep_missing_delay_arr = int((rep & df_enr["delay_arrival_min"].isna()).sum())

    # 6. Check whether reported_at is constant within a journey or per-stop
    rep_at_unique_per_journey = (
        df_enr.loc[rep & df_enr["reported_at_dt"].notna()]
        .groupby("date")["reported_at"]
        .nunique()
    )

    # Check how often reported_at is later than subsequent stops' actual arrivals (retrospective snapshot check)
    # Within each journey, check if reported_at at stop i is AFTER act_arr at stop j > i
    retrospective_stop_pairs = 0
    journeys_with_monotonic_reported_at = 0
    journeys_with_non_monotonic_reported_at = 0
    for _, grp in df_enr.loc[rep & df_enr["reported_at_dt"].notna()].groupby("date"):
        grp_sorted = grp.sort_values(["seq", "distance_km"], na_position="last")
        times = grp_sorted["reported_at_dt"].tolist()
        if all(a <= b for a, b in zip(times, times[1:])):
            journeys_with_monotonic_reported_at += 1
        else:
            journeys_with_non_monotonic_reported_at += 1
        # Check if stop i's reported_at > next reported stop's act_arr_dt
        act_arrs = grp_sorted["act_arr_dt"].tolist()
        for idx in range(len(times) - 1):
            if pd.notna(act_arrs[idx + 1]) and times[idx] > act_arrs[idx + 1]:
                retrospective_stop_pairs += 1

    # Also check how many stop pairs have reported_at(i) > act_arr(next) AFTER exact dedup
    retrospective_stop_pairs_dedup = 0
    retrospective_stop_examples: list[dict[str, Any]] = []
    for jdate, grp in df_enr.loc[rep & df_enr["reported_at_dt"].notna()].groupby("date"):
        grp_sorted = grp.drop_duplicates().sort_values(["seq", "distance_km"], na_position="last")
        times = grp_sorted["reported_at_dt"].tolist()
        act_arrs = grp_sorted["act_arr_dt"].tolist()
        stations = grp_sorted["station_code"].tolist()
        for idx in range(len(times) - 1):
            if pd.notna(act_arrs[idx + 1]) and times[idx] > act_arrs[idx + 1]:
                retrospective_stop_pairs_dedup += 1
                if len(retrospective_stop_examples) < 10:
                    retrospective_stop_examples.append(
                        {
                            "date": jdate,
                            "stop_i": stations[idx],
                            "stop_next": stations[idx + 1],
                            "rep_minus_next_act_arr_min": round(
                                (times[idx] - act_arrs[idx + 1]).total_seconds() / 60.0, 2
                            ),
                        }
                    )

    # Check reported=1 rows where delay_arrival_min is missing vs calc_delay_arr_min
    rep_miss_src_arr = df_enr.loc[rep & src_arr.isna() & calc_arr.notna(), "calc_delay_arr_min"]
    rep_le1_total = int((rep & (calc_arr <= 1)).sum())
    rep_le1_src_nonnull = int((rep & (calc_arr <= 1) & src_arr.notna()).sum())

    # Check source negative delay_arrival_min breakdown
    src_neg_by_station_rep = {
        f"{st}|rep={r}": int(cnt)
        for (st, r), cnt in df_enr.loc[src_arr < 0]
        .groupby(["station_code", "reported"])
        .size()
        .items()
    }

    # Check departed flag vs reported_at < act_departure on reported rows
    rep_dep_departed_1_before = int(
        (rep_dep_mask & (df_enr["departed"] == 1) & (df_enr["report_minus_act_dep_min"] < 0)).sum()
    )
    rep_dep_departed_0_before = int(
        (rep_dep_mask & (df_enr["departed"] == 0) & (df_enr["report_minus_act_dep_min"] < 0)).sum()
    )

    # Check exact duplicate dates & non-exact duplicate key breakdown
    exact_dup_dates = sorted(df_enr.loc[df_enr.duplicated(keep=False), "date"].unique().tolist())
    dup_key_mask = df_enr.duplicated(subset=KEY_COLUMNS, keep=False)
    non_exact_dup_key_mask = dup_key_mask & ~df_enr.duplicated(keep=False)
    non_exact_dup_key_by_station = {
        str(k): int(v)
        for k, v in df_enr.loc[non_exact_dup_key_mask, "station_code"].value_counts().items()
    }
    non_clamp_examples = []
    if int(disagree_not_early_clamping.sum()) > 0:
        sample_df = df_enr.loc[disagree_not_early_clamping].head(10)
        for _, r in sample_df.iterrows():
            non_clamp_examples.append(
                {
                    "date": r["date"],
                    "seq": None if pd.isna(r["seq"]) else float(r["seq"]),
                    "station_code": r["station_code"],
                    "halts_here": int(r["halts_here"]),
                    "reported": int(r["reported"]),
                    "sch_arrival": f"{r['sch_arrival_date']} {r['sch_arrival']}",
                    "act_arrival": f"{r['act_arrival_date']} {r['act_arrival']}",
                    "delay_arrival_min": None if pd.isna(r["delay_arrival_min"]) else float(r["delay_arrival_min"]),
                    "calc_delay_arr_min": None if pd.isna(r["calc_delay_arr_min"]) else float(r["calc_delay_arr_min"]),
                    "diff_min": float(r["calc_delay_arr_min"] - r["delay_arrival_min"]),
                }
            )

    # Examples of reported_at < act_arrival
    rep_before_arr_examples = []
    if int(rep_before_arr_mask.sum()) > 0:
        sample_df = df_enr.loc[rep_before_arr_mask].sort_values("report_minus_act_arr_min").head(10)
        for _, r in sample_df.iterrows():
            rep_before_arr_examples.append(
                {
                    "date": r["date"],
                    "seq": None if pd.isna(r["seq"]) else float(r["seq"]),
                    "station_code": r["station_code"],
                    "halts_here": int(r["halts_here"]),
                    "act_arrival": f"{r['act_arrival_date']} {r['act_arrival']}",
                    "act_departure": f"{r['act_departure_date']} {r['act_departure']}",
                    "reported_at": str(r["reported_at"]),
                    "report_minus_act_arr_min": round(float(r["report_minus_act_arr_min"]), 3),
                }
            )

    # Quantiles helper
    def quant_stats(s: pd.Series) -> dict[str, Any]:
        s = s.dropna()
        if s.empty:
            return {"count": 0}
        return {
            "count": int(len(s)),
            "min": round(float(s.min()), 3),
            "p01": round(float(s.quantile(0.01)), 3),
            "p05": round(float(s.quantile(0.05)), 3),
            "p25": round(float(s.quantile(0.25)), 3),
            "median": round(float(s.median()), 3),
            "mean": round(float(s.mean()), 3),
            "p75": round(float(s.quantile(0.75)), 3),
            "p90": round(float(s.quantile(0.90)), 3),
            "p95": round(float(s.quantile(0.95)), 3),
            "p99": round(float(s.quantile(0.99)), 3),
            "max": round(float(s.max()), 3),
        }

    # Check if there are rows with extreme delays (e.g. > 720 min or < -60 min)
    extreme_neg_calc = int((calc_arr < -60).sum())
    extreme_pos_calc = int((calc_arr > 720).sum())

    return {
        "row_count": n,
        "duplicates_breakdown": {
            "exact_duplicate_dates": exact_dup_dates,
            "non_exact_duplicate_key_rows_by_station": non_exact_dup_key_by_station,
        },
        "sequence": {
            "missing_seq_rows": seq_missing,
            "non_integer_seq_rows": seq_non_integer,
            "zero_or_negative_seq_rows": seq_zero_or_neg,
            "journeys_total": journeys_total,
            "journeys_with_missing_seq": journeys_with_missing_seq,
            "journeys_non_contiguous_seq": journeys_non_contiguous_seq,
            "journeys_non_monotonic_seq": journeys_non_monotonic_seq,
            "non_contiguous_examples": seq_gap_examples,
        },
        "midnight_and_dates": {
            "sch_arr_day_offset_counts": {str(int(k)): int(v) for k, v in sch_arr_day_offset.dropna().value_counts().sort_index().items()},
            "act_arr_day_offset_counts": {str(int(k)): int(v) for k, v in act_arr_day_offset.dropna().value_counts().sort_index().items()},
            "sch_dep_day_offset_counts": {str(int(k)): int(v) for k, v in sch_dep_day_offset.dropna().value_counts().sort_index().items()},
            "act_dep_day_offset_counts": {str(int(k)): int(v) for k, v in act_dep_day_offset.dropna().value_counts().sort_index().items()},
            "sch_arr_to_dep_crosses_midnight": sch_arr_to_dep_crosses_midnight,
            "act_arr_to_dep_crosses_midnight": act_arr_to_dep_crosses_midnight,
            "sch_to_act_arr_different_calendar_date": sch_to_act_arr_crosses_midnight,
            "act_dep_before_act_arr": act_dep_before_act_arr,
            "sch_dep_before_sch_arr": sch_dep_before_sch_arr,
        },
        "delays_arrival": {
            "source_non_null": int(src_arr.notna().sum()),
            "source_negative": int((src_arr < 0).sum()),
            "source_negative_by_station_reported": src_neg_by_station_rep,
            "source_zero": int((src_arr == 0).sum()),
            "source_positive": int((src_arr > 0).sum()),
            "calc_non_null": int(calc_arr.notna().sum()),
            "calc_negative": int((calc_arr < 0).sum()),
            "calc_zero": int((calc_arr == 0).sum()),
            "calc_positive": int((calc_arr > 0).sum()),
            "calc_lt_minus_60": extreme_neg_calc,
            "calc_gt_720": extreme_pos_calc,
            "calc_present_source_missing": calc_arr_present_src_missing,
            "source_present_calc_missing": src_arr_present_calc_missing,
            "reported_calc_le_1_total": rep_le1_total,
            "reported_calc_le_1_source_non_null": rep_le1_src_nonnull,
            "reported_missing_source_calc_lt_0": int((rep_miss_src_arr < 0).sum()),
            "reported_missing_source_calc_eq_0": int((rep_miss_src_arr == 0).sum()),
            "reported_missing_source_calc_eq_1": int((rep_miss_src_arr == 1).sum()),
            "reported_missing_source_calc_gt_1": int((rep_miss_src_arr > 1).sum()),
            "both_present": int(both_arr.sum()),
            "disagree_any": int(disagree_arr_any.sum()),
            "disagree_gt_1min": int(disagree_arr_gt1.sum()),
            "disagree_early_clamping_to_zero": int(disagree_due_to_early_clamping.sum()),
            "disagree_other_than_early_clamping": int(disagree_not_early_clamping.sum()),
            "source_quantiles": quant_stats(src_arr),
            "calc_quantiles": quant_stats(calc_arr),
            "calc_quantiles_reported_halts": quant_stats(
                df_enr.loc[(df_enr["reported"] == 1) & (df_enr["halts_here"] == 1), "calc_delay_arr_min"]
            ),
            "non_clamping_disagreement_examples": non_clamp_examples,
        },
        "delays_departure": {
            "source_non_null": int(src_dep.notna().sum()),
            "source_negative": int((src_dep < 0).sum()),
            "source_zero": int((src_dep == 0).sum()),
            "source_positive": int((src_dep > 0).sum()),
            "calc_non_null": int(calc_dep.notna().sum()),
            "calc_negative": int((calc_dep < 0).sum()),
            "calc_zero": int((calc_dep == 0).sum()),
            "calc_positive": int((calc_dep > 0).sum()),
            "both_present": int(both_dep.sum()),
            "disagree_any": int(disagree_dep_any.sum()),
            "disagree_early_clamping_to_zero": int(disagree_dep_early_clamp.sum()),
            "disagree_other_than_early_clamping": int(disagree_dep_other.sum()),
        },
        "reporting_timing": {
            "reported_with_both_rep_and_act_arr": int(rep_arr_mask.sum()),
            "reported_before_act_arr": int(rep_before_arr_mask.sum()),
            "reported_equal_act_arr": int(rep_equal_arr_mask.sum()),
            "reported_after_act_arr": int(rep_after_arr_mask.sum()),
            "latency_rep_minus_act_arr_min": quant_stats(rep_minus_arr),
            "latency_rep_minus_act_arr_min_halts_only": quant_stats(
                df_enr.loc[rep_arr_mask & (df_enr["halts_here"] == 1), "report_minus_act_arr_min"]
            ),
            "reported_before_act_arr_examples": rep_before_arr_examples,
            "reported_with_both_rep_and_act_dep": int(rep_dep_mask.sum()),
            "reported_before_act_dep": int(rep_before_dep_mask.sum()),
            "reported_before_act_dep_departed_1": rep_dep_departed_1_before,
            "reported_before_act_dep_departed_0": rep_dep_departed_0_before,
            "reported_equal_act_dep": int(rep_equal_dep_mask.sum()),
            "reported_after_act_dep": int(rep_after_dep_mask.sum()),
            "reported_before_act_dep_halts": rep_before_dep_halts,
            "reported_at_or_after_act_dep_halts": rep_at_or_after_dep_halts,
            "latency_rep_minus_act_dep_min": quant_stats(rep_minus_dep),
            "latency_rep_minus_act_dep_min_halts_only": quant_stats(
                df_enr.loc[rep_dep_halts_mask, "report_minus_act_dep_min"]
            ),
            "unique_reported_at_per_journey_quantiles": quant_stats(rep_at_unique_per_journey),
            "journeys_monotonic_reported_at": journeys_with_monotonic_reported_at,
            "journeys_non_monotonic_reported_at": journeys_with_non_monotonic_reported_at,
            "stop_pairs_where_rep_at_after_next_stop_act_arr_raw": retrospective_stop_pairs,
            "stop_pairs_where_rep_at_after_next_stop_act_arr_dedup": retrospective_stop_pairs_dedup,
            "retrospective_stop_pair_examples": retrospective_stop_examples,
        },
        "unreported_and_missing_patterns": {
            "unreported_total": int(unrep.sum()),
            "unreported_halts": unrep_halts,
            "unreported_pass_through": unrep_pass,
            "unreported_with_act_arrival": unrep_with_act_arr,
            "unreported_with_act_arrival_date": unrep_with_act_arr_date,
            "unreported_with_act_departure": unrep_with_act_dep,
            "unreported_with_act_departure_date": unrep_with_act_dep_date,
            "unreported_with_delay_arrival_min": unrep_with_delay_arr,
            "unreported_with_delay_departure_min": unrep_with_delay_dep,
            "unreported_with_reported_at": unrep_with_reported_at,
            "unreported_with_departed_1": unrep_with_departed_1,
            "unreported_act_arr_equals_sch_arr": unrep_act_arr_eq_sch,
            "unreported_act_arr_differs_from_sch_arr": unrep_act_arr_ne_sch,
            "reported_total": int(rep.sum()),
            "reported_missing_act_arr": rep_missing_act_arr,
            "reported_missing_act_dep": rep_missing_act_dep,
            "reported_missing_reported_at": rep_missing_reported_at,
            "reported_missing_delay_arr": rep_missing_delay_arr,
        },
    }


def format_journey_table(df_journey: pd.DataFrame) -> str:
    """Format a single journey as a readable Markdown table with all required columns."""
    headers = [
        "Seq",
        "Station",
        "Halt",
        "Sch Arr",
        "Act Arr",
        "Sch Dep",
        "Act Dep",
        "Src Arr Delay",
        "Calc Arr Delay",
        "Reported",
        "Reported At",
        "Platform",
        "Dist (km)",
    ]

    def fmt_pair(d_val: Any, t_val: Any) -> str:
        d = "" if pd.isna(d_val) else str(d_val).strip()
        t = "" if pd.isna(t_val) else str(t_val).strip()
        if not d and not t:
            return "-"
        return f"{d} {t}".strip()

    def fmt_num(val: Any, decimals: int = 1) -> str:
        if pd.isna(val):
            return "-"
        f = float(val)
        if decimals == 0 and f.is_integer():
            return str(int(f))
        return f"{f:.{decimals}f}"

    def fmt_str(val: Any) -> str:
        if pd.isna(val):
            return "-"
        s = str(val).strip()
        return s if s else "-"

    rows_str: list[list[str]] = []
    # Preserve CSV row order (and show seq clearly)
    for _, r in df_journey.iterrows():
        rows_str.append(
            [
                fmt_num(r["seq"], 0),
                fmt_str(r["station_code"]),
                str(int(r["halts_here"])) if pd.notna(r["halts_here"]) else "-",
                fmt_pair(r["sch_arrival_date"], r["sch_arrival"]),
                fmt_pair(r["act_arrival_date"], r["act_arrival"]),
                fmt_pair(r["sch_departure_date"], r["sch_departure"]),
                fmt_pair(r["act_departure_date"], r["act_departure"]),
                fmt_num(r["delay_arrival_min"], 1),
                fmt_num(r["calc_delay_arr_min"], 1),
                str(int(r["reported"])) if pd.notna(r["reported"]) else "-",
                fmt_str(r["reported_at"]),
                fmt_str(r["platform"]),
                fmt_num(r["distance_km"], 1),
            ]
        )

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows_str:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def select_representative_journeys(df_enr: pd.DataFrame) -> dict[str, Any]:
    """Select:
    1) Target journey 2025-12-01
    2) One severely delayed journey (preferring winter 2025-12-01..2026-01-31)
    3) One journey containing missing or unreported records (preferring winter)
    """
    winter = df_enr[(df_enr["date"] >= WINTER_START) & (df_enr["date"] <= WINTER_END)]
    pool = winter if not winter.empty else df_enr

    # Severely delayed journey: highest max reported-stop calc_delay_arr_min in winter
    rep_pool = pool[(pool["reported"] == 1) & pool["calc_delay_arr_min"].notna()]
    severe_date = None
    severe_max_delay = None
    if not rep_pool.empty:
        by_date = (
            rep_pool.groupby("date")["calc_delay_arr_min"]
            .agg(["max", "median", "count"])
            .sort_values(["max", "median"], ascending=[False, False])
        )
        # Prefer a date different from TARGET_JOURNEY_DATE if possible
        candidates = [d for d in by_date.index if d != TARGET_JOURNEY_DATE]
        severe_date = candidates[0] if candidates else by_date.index[0]
        severe_max_delay = float(by_date.loc[severe_date, "max"])

    # Missing/unreported journey: deduplicate exact duplicate rows first so we pick a
    # genuinely incomplete/unreported journey rather than a doubled journey (e.g., Jan 1/2).
    pool_dedup = pool.drop_duplicates()
    unrep_stats = (
        pool_dedup.groupby("date")
        .agg(
            total_rows=("station_code", "size"),
            unreported=("reported", lambda s: int((s == 0).sum())),
            missing_seq=("seq", lambda s: int(s.isna().sum())),
            missing_act_arr=("act_arr_dt", lambda s: int(s.isna().sum())),
            missing_act_dep=("act_dep_dt", lambda s: int(s.isna().sum())),
            reported_rows=("reported", lambda s: int((s == 1).sum())),
        )
    )
    unrep_halts_series = (
        pool_dedup[(pool_dedup["reported"] == 0) & (pool_dedup["halts_here"] == 1)]
        .groupby("date")
        .size()
    )
    unrep_stats["unrep_halts"] = unrep_halts_series.reindex(unrep_stats.index, fill_value=0)
    unrep_with_act_series = (
        pool_dedup[(pool_dedup["reported"] == 0) & pool_dedup["act_arr_dt"].notna()]
        .groupby("date")
        .size()
    )
    unrep_stats["unrep_with_act"] = unrep_with_act_series.reindex(unrep_stats.index, fill_value=0)

    # Filter out 2025-12-01 and severe_date to get three distinct illustrative journeys
    excluded = {TARGET_JOURNEY_DATE, severe_date}
    cand_unrep = unrep_stats[
        (~unrep_stats.index.isin(excluded))
        & (unrep_stats["reported_rows"] > 0)
        & ((unrep_stats["unreported"] > 0) | (unrep_stats["missing_seq"] > 0) | (unrep_stats["missing_act_arr"] > 0))
    ].sort_values(
        ["missing_act_arr", "missing_act_dep", "unrep_halts", "missing_seq", "unreported"],
        ascending=[False, False, False, False, False],
    )
    missing_date = cand_unrep.index[0] if not cand_unrep.empty else None

    return {
        "target_date": TARGET_JOURNEY_DATE,
        "target_exists": bool((df_enr["date"] == TARGET_JOURNEY_DATE).any()),
        "severe_delay_date": severe_date,
        "severe_delay_max_calc_arr_min": severe_max_delay,
        "missing_unreported_date": missing_date,
        "missing_unreported_summary": (
            {k: int(v) for k, v in cand_unrep.loc[missing_date].items()}
            if missing_date is not None
            else None
        ),
    }


def print_section(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download, validate, and inspect Indian Railways train 12004 CSV."
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Re-download CSV from Hugging Face even if local file already exists.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=60,
        help="HTTP download timeout in seconds (default: 60).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write complete inspection results as JSON.",
    )
    args = parser.parse_args()

    print_section("STEP 1 — DOWNLOAD & PROVENANCE")
    try:
        metadata = download_raw_csv(
            url=PINNED_CSV_URL,
            dest_path=DEFAULT_RAW_PATH,
            meta_path=DEFAULT_META_PATH,
            timeout=args.timeout,
            force=args.force_download,
        )
    except Exception as exc:
        print(f"ERROR: Download/validation failed: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(metadata, indent=2))

    print_section("STEP 2 — FULL DATASET INSPECTION")
    df, df_raw = load_dataframes(DEFAULT_RAW_PATH)
    df_enr = enrich_timestamps(df)

    full_stats = compute_basic_stats(df, df_raw, "full_dataset")
    full_diag = compute_diagnostics(df_enr)

    print(f"Train number(s): {full_stats['train_nos']}")
    print(f"Train name(s):   {full_stats['train_names']}")
    print(f"Train type(s):   {full_stats['train_types']}")
    print(f"Rows x Columns:  {full_stats['total_rows']} x {full_stats['total_columns']}")
    print(f"Date range:      {full_stats['earliest_date']} .. {full_stats['latest_date']}")
    print(f"Unique dates:    {full_stats['unique_journey_dates_count']}")
    print(
        f"Unique stations ({full_stats['unique_station_codes_count']}): "
        + ", ".join(full_stats["unique_station_codes"])
    )
    print(f"Exact duplicate rows (extra / total involved): "
          f"{full_stats['exact_duplicate_rows_extra']} / {full_stats['exact_duplicate_rows_involved']}")
    print(f"Duplicate (train_no, date, station_code, seq) (extra / involved): "
          f"{full_stats['duplicate_key_train_date_station_seq_extra']} / "
          f"{full_stats['duplicate_key_train_date_station_seq_involved']}")
    print(f"Duplicate (train_no, date, station_code, seq) non-null seq only (extra / involved): "
          f"{full_stats['duplicate_key_nonnull_seq_extra']} / "
          f"{full_stats['duplicate_key_nonnull_seq_involved']}")
    print(f"Duplicate (train_no, date, station_code) (extra / involved): "
          f"{full_stats['duplicate_key_train_date_station_extra']} / "
          f"{full_stats['duplicate_key_train_date_station_involved']}")
    print(f"Reported vs Unreported:      {full_stats['reported_count']} reported, "
          f"{full_stats['unreported_count']} unreported (raw: {full_stats['reported_value_counts']})")
    print(f"Scheduled halts vs Pass-thru:{full_stats['scheduled_halts_count']} halts, "
          f"{full_stats['pass_through_count']} pass-through (raw: {full_stats['halts_here_value_counts']})")

    print("\nColumns, dtypes, and missingness (including empty strings):")
    print(f"{'Column':<22} {'Dtype':<10} {'PandasNA':>9} {'EmptyStr':>9} {'Whitespace':>10} {'TotalMiss':>10} {'Miss%':>8}")
    for m in full_stats["missing_per_column"]:
        print(
            f"{m['column']:<22} {m['dtype']:<10} {m['pandas_na']:>9} {m['empty_string']:>9} "
            f"{m['whitespace_only']:>10} {m['total_missing']:>10} {m['missing_pct']:>7.2f}%"
        )

    print_section("STEP 3 — JOURNEY VALIDATION & EDGE-CASE DIAGNOSTICS")
    selected = select_representative_journeys(df_enr)
    print("Selected journeys:", json.dumps(selected, indent=2))

    for label, jdate in [
        ("Target Journey (2025-12-01)", selected["target_date"]),
        ("Severely Delayed Journey", selected["severe_delay_date"]),
        ("Journey with Missing / Unreported Records", selected["missing_unreported_date"]),
    ]:
        print(f"\n--- {label}: {jdate} ---")
        if jdate is None:
            print("No matching journey found.")
            continue
        sub = df_enr[df_enr["date"] == jdate]
        if sub.empty:
            print(f"No rows found for date {jdate}.")
        else:
            print(f"Rows: {len(sub)} | Reported: {int((sub['reported']==1).sum())} | "
                  f"Unreported: {int((sub['reported']==0).sum())} | "
                  f"Halts: {int((sub['halts_here']==1).sum())} | "
                  f"Pass-through: {int((sub['halts_here']==0).sum())}")
            print(format_journey_table(sub))

    print("\nFull-dataset diagnostics summary:")
    print(json.dumps(full_diag, indent=2))

    print_section(f"STEP 4 — WINTER SUBSET ({WINTER_START} to {WINTER_END} inclusive)")
    winter_mask = (df["date"] >= WINTER_START) & (df["date"] <= WINTER_END)
    df_w = df.loc[winter_mask].copy()
    df_raw_w = df_raw.loc[winter_mask].copy()
    df_enr_w = df_enr.loc[winter_mask].copy()

    winter_stats = compute_basic_stats(df_w, df_raw_w, f"winter_{WINTER_START}_to_{WINTER_END}")
    winter_diag = compute_diagnostics(df_enr_w)

    print(f"Rows x Columns:  {winter_stats['total_rows']} x {winter_stats['total_columns']}")
    print(f"Date range:      {winter_stats['earliest_date']} .. {winter_stats['latest_date']}")
    print(f"Unique dates:    {winter_stats['unique_journey_dates_count']} (of 62 calendar days)")
    expected_dates = pd.date_range(WINTER_START, WINTER_END, freq="D").strftime("%Y-%m-%d").tolist()
    present_dates = set(df_w["date"].dropna().unique().tolist())
    missing_winter_dates = [d for d in expected_dates if d not in present_dates]
    print(f"Missing winter dates ({len(missing_winter_dates)}): {missing_winter_dates}")
    print(
        f"Unique stations ({winter_stats['unique_station_codes_count']}): "
        + ", ".join(winter_stats["unique_station_codes"])
    )
    print(f"Exact duplicate rows (extra / involved): "
          f"{winter_stats['exact_duplicate_rows_extra']} / {winter_stats['exact_duplicate_rows_involved']}")
    print(f"Duplicate (train_no, date, station_code, seq) (extra / involved): "
          f"{winter_stats['duplicate_key_train_date_station_seq_extra']} / "
          f"{winter_stats['duplicate_key_train_date_station_seq_involved']}")
    print(f"Reported vs Unreported:      {winter_stats['reported_count']} reported, "
          f"{winter_stats['unreported_count']} unreported")
    print(f"Scheduled halts vs Pass-thru:{winter_stats['scheduled_halts_count']} halts, "
          f"{winter_stats['pass_through_count']} pass-through")

    print("\nWinter missingness per column:")
    print(f"{'Column':<22} {'Dtype':<10} {'PandasNA':>9} {'EmptyStr':>9} {'Whitespace':>10} {'TotalMiss':>10} {'Miss%':>8}")
    for m in winter_stats["missing_per_column"]:
        print(
            f"{m['column']:<22} {m['dtype']:<10} {m['pandas_na']:>9} {m['empty_string']:>9} "
            f"{m['whitespace_only']:>10} {m['total_missing']:>10} {m['missing_pct']:>7.2f}%"
        )

    print("\nWinter diagnostics summary:")
    print(json.dumps(winter_diag, indent=2))

    if args.json_out is not None:
        payload = {
            "metadata": metadata,
            "full_stats": full_stats,
            "full_diagnostics": full_diag,
            "selected_journeys": selected,
            "winter_stats": winter_stats,
            "winter_missing_dates": missing_winter_dates,
            "winter_diagnostics": winter_diag,
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved JSON report to {args.json_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
