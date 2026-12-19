"""Concise headless matplotlib plots for H5 validation evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from models.weather.h5.evaluation.contract import PROVISIONAL_GAIN_BENCHMARK_SEC


def generate_plots(
    *,
    plots_dir: Path,
    leaderboard: pd.DataFrame,
    intervals: pd.DataFrame,
    subgroups: pd.DataFrame,
    daily: pd.DataFrame,
) -> list[str]:
    """Generate concise, diagnostic PNG charts and return relative paths."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    created: list[str] = []

    # Plot 1: Overall pair & journey MAE gains vs H4 with 95% journey-clustered CIs
    p1 = plots_dir / "overall_gains_ci.png"
    full_iv = intervals.loc[
        (intervals["scope"] == "entire_population")
        & (intervals["reference"] == "H4")
        & (intervals["candidate"].isin(["H5-A", "H5-B", "E1"]))
    ].copy()
    if len(full_iv) > 0:
        fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=140)
        y_pos = np.arange(len(full_iv))
        pair_pt = full_iv["pair_gain_sec"].to_numpy(dtype=float)
        pair_lo = pair_pt - full_iv["pair_ci_low_sec"].to_numpy(dtype=float)
        pair_hi = full_iv["pair_ci_high_sec"].to_numpy(dtype=float) - pair_pt

        j_pt = full_iv["journey_gain_sec"].to_numpy(dtype=float)
        j_lo = j_pt - full_iv["journey_ci_low_sec"].to_numpy(dtype=float)
        j_hi = full_iv["journey_ci_high_sec"].to_numpy(dtype=float) - j_pt

        ax.errorbar(
            pair_pt, y_pos - 0.12, xerr=[pair_lo, pair_hi], fmt="o", capsize=4, label="Pair MAE gain (95% CI)"
        )
        ax.errorbar(
            j_pt, y_pos + 0.12, xerr=[j_lo, j_hi], fmt="s", capsize=4, label="Journey MAE gain (95% CI)"
        )
        ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0, label="No gain vs H4 (0s)")
        ax.axvline(
            PROVISIONAL_GAIN_BENCHMARK_SEC,
            color="#b45309",
            linestyle=":",
            linewidth=1.3,
            label="Provisional 30s benchmark",
        )
        ax.set_yticks(y_pos)
        ax.set_yticklabels(full_iv["candidate"].tolist())
        ax.set_xlabel("MAE Gain vs H4 (seconds; positive = better than H4)")
        ax.set_title("H5-A & H5-B vs H4: Pair and Journey MAE Gain (95% Journey-Clustered CI)")
        ax.legend(loc="best", fontsize=8)
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        fig.savefig(p1)
        plt.close(fig)
        created.append(f"plots/{p1.name}")

    # Plot 2: Fog-state & long-duration subgroup gains (H5-A and H5-B vs H4)
    p2 = plots_dir / "subgroup_fog_duration_gains.png"
    fog_a_df = subgroups.loc[subgroups["dimension"] == "fog_a_state"].copy()
    fog_b_df = subgroups.loc[subgroups["dimension"] == "fog_b_state"].copy()
    dur_df = subgroups.loc[subgroups["dimension"] == "duration_bucket"].copy()
    if len(fog_a_df) > 0 and len(fog_b_df) > 0 and len(dur_df) > 0:
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=140)

        # Panel A: Fog-A states
        ax = axes[0]
        x = np.arange(len(fog_a_df))
        ax.bar(x - 0.18, fog_a_df["gain_h5_a_vs_h4_sec"].fillna(0.0), width=0.36, label="H5-A")
        ax.bar(x + 0.18, fog_a_df["gain_h5_b_vs_h4_sec"].fillna(0.0), width=0.36, label="H5-B")
        ax.axhline(0.0, color="black", linewidth=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(fog_a_df["subgroup"].tolist(), rotation=22, ha="right", fontsize=8)
        ax.set_ylabel("Pair MAE Gain vs H4 (sec)")
        ax.set_title("By Fog-A State")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)

        # Panel B: Fog-B states
        ax = axes[1]
        x = np.arange(len(fog_b_df))
        ax.bar(x - 0.18, fog_b_df["gain_h5_a_vs_h4_sec"].fillna(0.0), width=0.36, label="H5-A")
        ax.bar(x + 0.18, fog_b_df["gain_h5_b_vs_h4_sec"].fillna(0.0), width=0.36, label="H5-B")
        ax.axhline(0.0, color="black", linewidth=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(fog_b_df["subgroup"].tolist(), rotation=22, ha="right", fontsize=7.5)
        ax.set_title("By Fog-B Route State")
        ax.grid(axis="y", alpha=0.3)

        # Panel C: Duration buckets
        ax = axes[2]
        x = np.arange(len(dur_df))
        ax.bar(x - 0.18, dur_df["gain_h5_a_vs_h4_sec"].fillna(0.0), width=0.36, label="H5-A")
        ax.bar(x + 0.18, dur_df["gain_h5_b_vs_h4_sec"].fillna(0.0), width=0.36, label="H5-B")
        ax.axhline(0.0, color="black", linewidth=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(dur_df["subgroup"].tolist(), rotation=22, ha="right", fontsize=8)
        ax.set_title("By Duration Bucket")
        ax.grid(axis="y", alpha=0.3)

        fig.suptitle("Pair MAE Gain vs H4 (seconds) Across Fog States & Scheduled Duration", fontsize=11)
        fig.tight_layout()
        fig.savefig(p2)
        plt.close(fig)
        created.append(f"plots/{p2.name}")

    # Plot 3: Daily gain & Leave-One-Day-Out sensitivity by IST prediction date
    p3 = plots_dir / "daily_sensitivity.png"
    if len(daily) > 0:
        fig, axes = plt.subplots(2, 1, figsize=(9.5, 6.2), dpi=140, sharex=True)
        dates = [str(d) for d in daily["pred_date_ist"].tolist()]
        x = np.arange(len(dates))

        ax = axes[0]
        ax.bar(x - 0.18, daily["gain_h5_a_vs_h4_sec"].fillna(0.0), width=0.36, label="H5-A vs H4 (day)")
        ax.bar(x + 0.18, daily["gain_h5_b_vs_h4_sec"].fillna(0.0), width=0.36, label="H5-B vs H4 (day)")
        ax.axhline(0.0, color="black", linewidth=0.9)
        ax.set_ylabel("Daily Pair MAE Gain (sec)")
        ax.set_title("Daily Pair MAE Gain vs H4 by IST Prediction Date")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)

        ax = axes[1]
        ax.plot(x, daily["lodo_gain_h5_a_vs_h4_sec"], marker="o", label="H5-A Leave-One-Day-Out Gain")
        ax.plot(x, daily["lodo_gain_h5_b_vs_h4_sec"], marker="s", label="H5-B Leave-One-Day-Out Gain")
        ax.axhline(0.0, color="black", linestyle="--", linewidth=0.9)
        ax.axhline(
            PROVISIONAL_GAIN_BENCHMARK_SEC,
            color="#b45309",
            linestyle=":",
            linewidth=1.2,
            label="Provisional 30s benchmark",
        )
        ax.set_xticks(x)
        ax.set_xticklabels(dates, rotation=35, ha="right", fontsize=8)
        ax.set_ylabel("LODO Overall Gain (sec)")
        ax.set_title("Leave-One-Day-Out Overall Pair MAE Gain (Omitting Listed IST Date)")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)

        fig.tight_layout()
        fig.savefig(p3)
        plt.close(fig)
        created.append(f"plots/{p3.name}")

    return created
