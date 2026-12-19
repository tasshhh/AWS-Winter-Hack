"""Reporting, visualisations, Markdown report generation, and atomic publication.

Produces all required CSVs, JSON summaries, non-misleading matplotlib plots,
`analysis_report.md`, and `manifest.json` inside a sibling staging directory
before atomically publishing to the final output directory. Never silently
overwrites an existing completed experiment.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import shutil
import sys
import tempfile
from typing import Any, Mapping, Sequence
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from models.ensemble.config import (
    CONTRACT_VERSION,
    ENSEMBLE_CONTRACT_VERSION,
    RELEASE_NAME,
    classify_practical_gain_band,
)
from models.ensemble.metrics import ensure_json_finite, sha256_file, write_json_strict


class OutputOverwriteError(FileExistsError):
    """Raised when attempting to write to a directory containing a completed experiment."""


def check_output_dir_safe(output_dir: Path, *, allow_overwrite: bool = False) -> None:
    """Refuse to overwrite an existing completed (or non-empty) experiment directory."""
    out = Path(output_dir)
    if not out.exists():
        return
    manifest = out / "manifest.json"
    if manifest.is_file():
        try:
            payload = json.loads(manifest.read_text(encoding="utf-8"))
        except Exception:
            payload = {}
        if payload.get("status") == "complete" and not allow_overwrite:
            raise OutputOverwriteError(
                f"Refusing to overwrite completed experiment at {out}. "
                "Use a new --experiment-id or --output-dir to preserve prior results."
            )
    if any(out.iterdir()) and not allow_overwrite:
        raise OutputOverwriteError(
            f"Target output directory {out} already exists and is non-empty (may contain partial/interrupted files). "
            "Inspect or remove it manually, or choose a new --experiment-id."
        )


def collect_software_versions() -> dict[str, str]:
    """Record exact runtime software versions for manifest reproducibility."""
    versions: dict[str, str] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "executable": sys.executable,
    }
    for mod in ("numpy", "pandas", "pyarrow", "duckdb", "scipy", "matplotlib", "psutil"):
        try:
            m = __import__(mod)
            versions[mod] = str(getattr(m, "__version__", "unknown"))
        except ImportError:
            versions[mod] = "not_installed"
    return versions


# ---------------------------------------------------------------------------
# Visualisations (matplotlib Agg, zero truncated-axis deception)
# ---------------------------------------------------------------------------

def _plot_correlation_heatmap(
    matrix: pd.DataFrame,
    *,
    title: str,
    subtitle: str,
    output_path: Path,
) -> None:
    labels = [str(c) for c in matrix.columns]
    vals = matrix.to_numpy(dtype=np.float64)

    fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=150)
    masked = np.ma.masked_invalid(vals)
    cmap = plt.get_cmap("RdBu_r").with_extremes(bad="#d9d9d9")
    im = ax.imshow(masked, vmin=-1.0, vmax=1.0, cmap=cmap)

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=10)
    ax.set_yticklabels(labels, fontsize=10)

    for i in range(len(labels)):
        for j in range(len(labels)):
            v = vals[i, j]
            txt = "NaN" if not np.isfinite(v) else f"{v:.4f}"
            color = "white" if np.isfinite(v) and abs(v) >= 0.55 else "black"
            ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=10, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Correlation coefficient (scale fixed to [-1, +1])", fontsize=9)
    ax.set_title(f"{title}\n{subtitle}", fontsize=11, pad=12)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def _plot_candidate_mae_comparison(leaderboard: pd.DataFrame, output_path: Path) -> None:
    """Horizontal bar chart of Pair MAE starting strictly at 0.0 (untruncated axis)."""
    df = leaderboard.sort_values("pair_mae", ascending=True).reset_index(drop=True)
    y = np.arange(len(df))
    colors = []
    for _, r in df.iterrows():
        cat = str(r.get("category", ""))
        if r["candidate_id"] == "H4_s1_k10":
            colors.append("#1f77b4")
        elif cat == "baseline":
            colors.append("#7f7f7f")
        elif cat == "individual":
            colors.append("#ff7f0e")
        elif bool(r.get("is_exploratory_tuned", False)):
            colors.append("#9467bd")
        else:
            colors.append("#2ca02c")

    fig, ax = plt.subplots(figsize=(9.5, max(5.0, 0.42 * len(df))), dpi=150)
    ax.barh(y, df["pair_mae"].to_numpy(dtype=np.float64), color=colors, edgecolor="#333333", linewidth=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels(df["candidate_id"].astype(str), fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(left=0.0, right=float(df["pair_mae"].max()) * 1.15)
    ax.set_xlabel("Validation Pair MAE (minutes) — full axis from 0.0")
    ax.set_title("Validation Pair MAE Across Individual Models and Ensemble Candidates")
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    for idx, val in enumerate(df["pair_mae"].to_numpy(dtype=np.float64)):
        ax.text(val + float(df["pair_mae"].max()) * 0.01, idx, f"{val:.4f}", va="center", fontsize=8)

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def _plot_gain_vs_h4_seconds(
    leaderboard: pd.DataFrame,
    bootstrap_df: pd.DataFrame | None,
    output_path: Path,
) -> None:
    """Bar chart of Pair MAE gain over H4 in seconds (excludes M0 so ensemble scale stays legible)."""
    df = leaderboard.loc[~leaderboard["candidate_id"].isin(["M0", "H4_s1_k10"])].copy()
    if df.empty:
        return
    df = df.sort_values("gain_vs_h4_sec", ascending=False).reset_index(drop=True)
    y = np.arange(len(df))
    gains = df["gain_vs_h4_sec"].to_numpy(dtype=np.float64)
    colors = ["#2ca02c" if g > 0 else "#d62728" for g in gains]

    boot_map: dict[str, tuple[float, float]] = {}
    if bootstrap_df is not None and not bootstrap_df.empty:
        for _, br in bootstrap_df.iterrows():
            boot_map[str(br["candidate_id"])] = (
                float(br["pair_ci_low_sec"]),
                float(br["pair_ci_high_sec"]),
            )

    fig, ax = plt.subplots(figsize=(9.5, max(4.8, 0.44 * len(df))), dpi=150)
    ax.barh(y, gains, color=colors, alpha=0.85, edgecolor="#333333", linewidth=0.5)
    ax.axvline(0.0, color="black", linewidth=1.0)

    # Draw 95% bootstrap CI whiskers where available.
    for idx, cid in enumerate(df["candidate_id"].astype(str)):
        if cid in boot_map:
            lo, hi = boot_map[cid]
            ax.plot([lo, hi], [idx, idx], color="#111111", linewidth=1.6, marker="|", markersize=6)

    ax.set_yticks(y)
    ax.set_yticklabels(df["candidate_id"].astype(str), fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Pair MAE Improvement vs H4 (seconds; positive = better than H4, M0 omitted for scale)")
    ax.set_title("Improvement Over H4 in Seconds (with 95% Journey-Clustered Bootstrap CI where computed)")
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    span = max(1.0, float(np.max(np.abs(gains))) * 1.35)
    for idx, g in enumerate(gains):
        offset = span * 0.02 if g >= 0 else -span * 0.02
        ha = "left" if g >= 0 else "right"
        ax.text(g + offset, idx, f"{g:+.2f}s", va="center", ha=ha, fontsize=8)

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def _plot_weight_search_simplex(grid_df: pd.DataFrame, output_path: Path) -> None:
    """2-D barycentric simplex heatmap of validation-tuned convex weight search."""
    if grid_df is None or grid_df.empty:
        return
    wh = grid_df["w_H4"].to_numpy(dtype=np.float64)
    w1 = grid_df["w_G1"].to_numpy(dtype=np.float64)
    w4 = grid_df["w_G4"].to_numpy(dtype=np.float64)
    gains = grid_df["gain_vs_h4_sec"].to_numpy(dtype=np.float64)

    # Equilateral triangle projection:
    # H4 at top (0.5, sqrt(3)/2), G1 at bottom-left (0, 0), G4 at bottom-right (1, 0).
    h_tri = math.sqrt(3.0) / 2.0
    px = w4 + 0.5 * wh
    py = h_tri * wh

    fig, ax = plt.subplots(figsize=(7.6, 6.4), dpi=150)
    # Triangle boundary
    ax.plot([0.0, 1.0, 0.5, 0.0], [0.0, 0.0, h_tri, 0.0], color="#444444", linewidth=1.2)
    sc = ax.scatter(px, py, c=gains, cmap="viridis", s=55, edgecolors="#222222", linewidths=0.35)

    best_idx = int(np.argmax(gains))
    ax.scatter(
        [px[best_idx]],
        [py[best_idx]],
        s=150,
        facecolors="none",
        edgecolors="#d62728",
        linewidths=2.0,
        label=(
            f"Validation optimum: ({wh[best_idx]:.2f}, {w1[best_idx]:.2f}, {w4[best_idx]:.2f}) "
            f"[{gains[best_idx]:+.2f}s vs H4]"
        ),
    )

    ax.text(0.5, h_tri + 0.035, "H4 (1,0,0)", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.text(-0.02, -0.04, "G1 (0,1,0)", ha="left", va="top", fontsize=10, fontweight="bold")
    ax.text(1.02, -0.04, "G4 (0,0,1)", ha="right", va="top", fontsize=10, fontweight="bold")

    cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Pair MAE gain vs H4 (seconds; positive = improvement)", fontsize=9)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-0.08, 1.08)
    ax.set_ylim(-0.10, h_tri + 0.10)
    ax.axis("off")
    ax.set_title("Exploratory Validation-Tuned Convex Weight Search (H4 + G1 + G4)", fontsize=11, pad=10)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.08), frameon=True, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def _plot_subgroup_improvements(
    subgroup_df: pd.DataFrame,
    *,
    focus_candidate: str,
    output_path: Path,
) -> None:
    """Multi-panel subgroup gain vs H4 (seconds) for key operational cohorts."""
    if subgroup_df is None or subgroup_df.empty:
        return
    sub = subgroup_df.loc[subgroup_df["candidate_id"] == focus_candidate].copy()
    if sub.empty:
        return

    preferred_dims = [
        ("train_category", "Train Category"),
        ("current_delay_group", "Current Delay Bucket"),
        ("scheduled_duration_group", "Scheduled Duration"),
        ("l1_support_bin", "Historical L1 Support"),
    ]
    available_dims = [(d, t) for d, t in preferred_dims if d in set(sub["dimension"])]
    if not available_dims:
        available_dims = [("current_delay_group", "Current Delay Bucket")]

    n_panels = len(available_dims)
    ncols = 2 if n_panels > 1 else 1
    nrows = int(math.ceil(n_panels / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(11.5, 4.2 * nrows), dpi=150)
    axes_list = np.atleast_1d(axes).ravel().tolist()

    for ax, (dim, title) in zip(axes_list, available_dims):
        part = sub.loc[sub["dimension"] == dim].reset_index(drop=True)
        y = np.arange(len(part))
        gains = part["gain_vs_h4_sec"].to_numpy(dtype=np.float64)
        colors = ["#2ca02c" if g > 0 else "#d62728" for g in gains]
        ax.barh(y, gains, color=colors, alpha=0.85, edgecolor="#333333", linewidth=0.5)
        ax.axvline(0.0, color="black", linewidth=0.9)
        ax.set_yticks(y)
        labels = [
            f"{b}*" if bool(flg) else str(b)
            for b, flg in zip(part["bin"], part["small_group_flag"])
        ]
        ax.set_yticklabels(labels, fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlabel("Gain vs H4 (seconds)")
        ax.set_title(title, fontsize=10)
        ax.grid(axis="x", linestyle="--", alpha=0.35)

    for ax in axes_list[n_panels:]:
        ax.axis("off")

    fig.suptitle(
        f"Subgroup Pair MAE Improvement vs H4 for {focus_candidate} (* = small group flagged)",
        fontsize=12,
        y=0.99,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    fig.savefig(output_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Markdown report generation
# ---------------------------------------------------------------------------

def _df_to_markdown(df: pd.DataFrame, *, max_rows: int = 30) -> str:
    if df is None or df.empty:
        return "_No rows available._"
    sub = df.head(max_rows)
    cols = list(sub.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [header, sep]
    for _, r in sub.iterrows():
        cells: list[str] = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("NaN" if not math.isfinite(float(v)) else f"{float(v):.4f}")
            elif v is None or (isinstance(v, float) and math.isnan(v)):
                cells.append("—")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    if len(df) > max_rows:
        lines.append(f"\n_Showing first {max_rows} of {len(df)} rows; see full CSV artifact._")
    return "\n".join(lines)


def build_analysis_report_markdown(
    *,
    experiment_id: str,
    mode: str,
    audit: Mapping[str, Any],
    leaderboard: pd.DataFrame,
    fixed_results: pd.DataFrame,
    corr_signed_p: pd.DataFrame,
    corr_abs_p: pd.DataFrame,
    disagreement: pd.DataFrame,
    complementarity: pd.DataFrame,
    three_way: Mapping[str, Any],
    weight_search_summary: Mapping[str, Any] | None,
    weight_top10: pd.DataFrame | None,
    temporal_meta: Mapping[str, Any],
    temporal_df: pd.DataFrame,
    oracle_df: pd.DataFrame,
    subgroup_unavailable: Mapping[str, str],
    service_reg_summary: pd.DataFrame | None,
    bootstrap_df: pd.DataFrame | None,
    practical_table: pd.DataFrame,
    runtime_sec: float,
) -> str:
    """Compose a thorough, evidence-grounded Markdown report clearly separating measured/exploratory/unavailable items."""
    pop = audit["comparison_schema"]["population"]
    ms = audit["manifest_summary"]

    lines: list[str] = [
        f"# Fog Mode • Stage 3C Supplementary Ensemble Investigation (`{experiment_id}`)",
        "",
        "**SPLIT:** `V2.2 Validation (Jan 1–15, 2026 IST)` — **SEALED TEST & BOUNDARY_QUARANTINE UNTOUCHED**  ",
        f"**MODE:** `{mode}` • **Contract:** `{ENSEMBLE_CONTRACT_VERSION}` (upstream `{CONTRACT_VERSION}`) • **Runtime:** `{runtime_sec:.2f}s`",
        "",
        "> **Methodological Notice:** All results below are validation-split diagnostics. "
        "Base models (H4 configuration selection and CatBoost G1/G4 early stopping) already used "
        "this validation split. Exploratory convex weight-search optima are validation-tuned and must "
        "not be interpreted as unbiased test-set estimates. No model is automatically promoted.",
        "",
        "---",
        "",
        "## 1. Input Provenance & Preflight Verification",
        "",
        f"- **Data ID:** `{ms['data_id']}`",
        f"- **Comparison artifact:** `{audit['evaluation_dir']}\\comparison.parquet` (SHA-256: `{ms['comparison_parquet_sha256']}`)",
        f"- **Population verified:** `{pop['pairs']:,}` pairs • `{pop['journeys']:,}` journeys • `{pop['trains']:,}` train numbers",
        f"- **H4 incumbent:** `{ms['h4_config_id']}` (manifest SHA-256: `{ms['h4_model_manifest_sha256']}`)",
        f"- **G1 run:** `g1_v1` (model SHA-256: `{ms['runs']['g1_v1']['model_sha256']}`, predictions SHA-256: `{ms['runs']['g1_v1']['prediction_sha256']}`)",
        f"- **G4 run:** `g4_v1` (model SHA-256: `{ms['runs']['g4_v1']['model_sha256']}`, predictions SHA-256: `{ms['runs']['g4_v1']['prediction_sha256']}`)",
        "- **Signed error convention:** `e_m_i = actual_delay_i - predicted_delay_m_i` (positive = arrived later than predicted; unclipped).",
        "",
        "---",
        "",
        "## 2. Overall Leaderboard (Individual Models, Predefined Ensembles & Shortlisted Exploratory Candidates)",
        "",
        _df_to_markdown(
            leaderboard[
                [
                    c
                    for c in (
                        "rank",
                        "candidate_id",
                        "category",
                        "is_exploratory_tuned",
                        "pair_mae",
                        "journey_mae",
                        "train_mae",
                        "rmse",
                        "bias",
                        "p50_ae",
                        "p90_ae",
                        "p95_ae",
                        "p99_ae",
                        "gain_vs_h4_min",
                        "gain_vs_h4_sec",
                        "practical_gain_band",
                    )
                    if c in leaderboard.columns
                ]
            ],
            max_rows=30,
        ),
        "",
        "---",
        "",
        "## 3. Experiment A — Residual Correlations & Prediction Disagreement",
        "",
        "### Why prediction correlation alone is insufficient",
        "",
        "High correlation between raw model predictions (`pred_A` vs `pred_B`) largely reflects the shared "
        "signal of `current_delay_min` and scheduled corridor delay trends—two models can have prediction "
        "correlation > 0.95 simply because both track the same starting delay. What governs ensemble "
        "variance reduction is the correlation between **signed residuals** (`e_A` vs `e_B`) and the "
        "magnitude of prediction disagreement (`|pred_A - pred_B|`). Low or imperfect signed-error "
        "correlation indicates independent errors that can partially cancel under averaging.",
        "",
        "### Signed Residual Pearson Correlation (`e = actual - predicted`)",
        "",
        _df_to_markdown(corr_signed_p.reset_index()),
        "",
        "### Absolute Residual Pearson Correlation (`|e|`)",
        "",
        _df_to_markdown(corr_abs_p.reset_index()),
        "",
        "### Pairwise Prediction Disagreement (`|pred_A - pred_B|` in minutes)",
        "",
        _df_to_markdown(disagreement),
        "",
        "---",
        "",
        "## 4. Experiment B — Complementarity & Error Cancellation",
        "",
        _df_to_markdown(complementarity.loc[complementarity["scope"] == "pairwise"]),
        "",
    ]

    if three_way:
        bp = three_way["best_model_partition"]
        cv = three_way["catboost_vs_h4_partition"]
        lines.extend(
            [
                f"### Three-Way Mutually Exclusive Breakdown (denominator = `{three_way['denominator']:,}`, tie tol = `{three_way['tie_tolerance_min']}` min)",
                "",
                f"- **H4 uniquely best:** `{bp['h4_uniquely_best_count']:,}` ({bp['h4_uniquely_best_pct']:.2f}%)",
                f"- **G1 uniquely best:** `{bp['g1_uniquely_best_count']:,}` ({bp['g1_uniquely_best_pct']:.2f}%)",
                f"- **G4 uniquely best:** `{bp['g4_uniquely_best_count']:,}` ({bp['g4_uniquely_best_pct']:.2f}%)",
                f"- **Ties for best:** `{bp['ties_count']:,}` ({bp['ties_pct']:.2f}%)",
                f"- **Both G1 & G4 improve upon H4:** `{cv['both_g1_g4_improve_h4_count']:,}` ({cv['both_g1_g4_improve_h4_pct']:.2f}%)",
                f"- **G1 improves upon H4, G4 does not:** `{cv['g1_only_improves_h4_count']:,}` ({cv['g1_only_improves_h4_pct']:.2f}%)",
                f"- **G4 improves upon H4, G1 does not:** `{cv['g4_only_improves_h4_count']:,}` ({cv['g4_only_improves_h4_pct']:.2f}%)",
                f"- **Both G1 & G4 underperform H4:** `{cv['both_g1_g4_underperform_h4_count']:,}` ({cv['both_g1_g4_underperform_h4_pct']:.2f}%)",
                f"- **Neither improves (involves tie with H4):** `{cv['neither_improves_with_tie_count']:,}` ({cv['neither_improves_with_tie_pct']:.2f}%)",
                "",
            ]
        )

    lines.extend(
        [
            "---",
            "",
            "## 5. Experiment C — Predefined Ensembles (E1–E10)",
            "",
            _df_to_markdown(
                fixed_results[
                    [
                        c
                        for c in (
                            "rank",
                            "candidate_id",
                            "label",
                            "pair_mae",
                            "journey_mae",
                            "train_mae",
                            "p90_ae",
                            "p95_ae",
                            "within_5_min_pct",
                            "within_10_min_pct",
                            "within_15_min_pct",
                            "within_30_min_pct",
                            "gain_vs_h4_min",
                            "gain_vs_h4_sec",
                            "gain_vs_h4_pct",
                        )
                        if c in fixed_results.columns
                    ]
                ],
                max_rows=20,
            ),
            "",
            "---",
            "",
            "## 6. Experiment D — Exploratory Convex Weight Search (Validation-Tuned)",
            "",
        ]
    )

    if weight_search_summary is not None and weight_top10 is not None:
        bp = weight_search_summary["best_by_pair_mae"]
        bj = weight_search_summary["best_by_journey_mae"]
        bt = weight_search_summary["best_by_train_mae"]
        bq = weight_search_summary["best_by_p90_ae"]
        lines.extend(
            [
                f"- **Status:** Exploratory validation-tuned grid search (`step={weight_search_summary['step']}`, `{weight_search_summary['n_combinations']}` unique simplex points).",
                f"- **Best by Pair MAE:** `w=(H4={bp['w_H4']:.2f}, G1={bp['w_G1']:.2f}, G4={bp['w_G4']:.2f})` → Pair MAE `{bp['pair_mae']:.6f}` min (gain vs H4: `{bp['gain_vs_h4_min']:+.6f}` min / `{bp['gain_vs_h4_sec']:+.2f}` s)",
                f"- **Best by Equal-Journey MAE:** `w=(H4={bj['w_H4']:.2f}, G1={bj['w_G1']:.2f}, G4={bj['w_G4']:.2f})` → Journey MAE `{bj['journey_mae']:.6f}` min",
                f"- **Best by Equal-Train MAE:** `w=(H4={bt['w_H4']:.2f}, G1={bt['w_G1']:.2f}, G4={bt['w_G4']:.2f})` → Train MAE `{bt['train_mae']:.6f}` min",
                f"- **Best by P90 AE:** `w=(H4={bq['w_H4']:.2f}, G1={bq['w_G1']:.2f}, G4={bq['w_G4']:.2f})` → P90 AE `{bq['p90_ae']:.6f}` min",
                f"- **Indistinguishability assessment:** {weight_search_summary['indistinguishable_note']}",
                "",
                "### Top 10 Pair-MAE Combinations (Validation-Tuned)",
                "",
                _df_to_markdown(
                    weight_top10[
                        [
                            "rank",
                            "w_H4",
                            "w_G1",
                            "w_G4",
                            "pair_mae",
                            "journey_mae",
                            "train_mae",
                            "p90_ae",
                            "gain_vs_h4_min",
                            "gain_vs_h4_sec",
                        ]
                    ],
                    max_rows=10,
                ),
                "",
            ]
        )
    else:
        lines.append("_Weight search was skipped in this execution mode._\n")

    lines.extend(["---", "", "## 7. Experiment E — Temporal Robustness (Early vs Late Validation)", ""])
    if temporal_meta.get("available"):
        lines.extend(
            [
                f"- **Cutoff (IST):** `{temporal_meta['cutoff_ist']}`",
                f"- **Early selection cohort:** `{temporal_meta['early_pairs']:,}` pairs / `{temporal_meta['early_journeys']:,}` journeys (max `destination_reported_at_ist` < cutoff)",
                f"- **Late evaluation cohort:** `{temporal_meta['late_pairs']:,}` pairs / `{temporal_meta['late_journeys']:,}` journeys (min `prediction_timestamp_ist` >= cutoff)",
                f"- **Boundary-crossing journeys excluded:** `{temporal_meta['boundary_crossing_journeys_excluded']:,}` journeys (`{temporal_meta['boundary_crossing_pairs_excluded']:,}` pairs)",
                f"- **Early-selected weights:** `{temporal_meta['early_selected_weights']}`",
                f"- **Late ex-post reference weights:** `{temporal_meta['late_expost_weights']}`",
                f"- **Caveat:** {temporal_meta['caveat']}",
                "",
                _df_to_markdown(
                    temporal_df[
                        [
                            c
                            for c in (
                                "period",
                                "candidate",
                                "w_H4",
                                "w_G1",
                                "w_G4",
                                "pair_mae",
                                "journey_mae",
                                "gain_vs_h4_min",
                                "gain_vs_h4_sec",
                            )
                            if c in temporal_df.columns
                        ]
                    ],
                    max_rows=20,
                ),
                "",
            ]
        )
    else:
        lines.append(f"_Unavailable:_ {temporal_meta.get('reason', 'Not computed in this mode.')}\n")

    lines.extend(
        [
            "---",
            "",
            "## 8. Experiment F — Oracle Diagnostic (Strictly Non-Deployable)",
            "",
            "The oracle uses the ground-truth arrival delay to select the minimum-error model among `{H4, G1, G4}`. "
            "Note that a continuous convex blend can outperform discrete selection on samples where two models have "
            "opposite-sign residuals (error cancellation), whereas discrete selection chooses a single endpoint.",
            "",
            _df_to_markdown(
                oracle_df[
                    [
                        c
                        for c in (
                            "row_type",
                            "oracle_level",
                            "candidate_id",
                            "oracle_pair_mae",
                            "gain_vs_h4_min",
                            "gain_vs_h4_sec",
                            "pct_of_sample_oracle_captured",
                            "pct_of_journey_oracle_captured",
                            "pct_of_train_oracle_captured",
                        )
                        if c in oracle_df.columns
                    ]
                ],
                max_rows=25,
            ),
            "",
            "---",
            "",
            "## 9. Experiment G — Subgroup Analysis Availability & Flagging",
            "",
            "- Full subgroup metrics are saved in `subgroup_metrics.csv`. Cohorts with `<10` journeys or `<100` pairs are flagged with `small_group_flag=True`.",
        ]
    )
    if subgroup_unavailable:
        lines.append("- **Unavailable subgroup dimensions:**")
        for dim, reason in subgroup_unavailable.items():
            lines.append(f"  - `{dim}`: {reason}")
    else:
        lines.append("- All requested subgroup dimensions (train category, delay buckets, severe delay >=120, duration buckets, zones, L1 support, zero support, journey pairs, regular services >=10, trains 12004/12003, top station pairs) were verified and computed.")

    lines.extend(["", "---", "", "## 10. Experiment H — Service-Level Regressions", ""])
    if service_reg_summary is not None and not service_reg_summary.empty:
        lines.append(
            _df_to_markdown(
                service_reg_summary[
                    [
                        c
                        for c in (
                            "candidate_id",
                            "recovered_of_h4_regressed_all",
                            "recovered_of_h4_regressed_ge10",
                            "new_regressions_vs_m0_all",
                            "services_improved_vs_h4_all",
                            "services_deteriorated_vs_h4_all",
                            "pairs_improved_vs_h4_pct",
                            "largest_deterioration_vs_h4_min",
                            "largest_deterioration_train_no",
                            "largest_improvement_vs_h4_min",
                            "largest_improvement_train_no",
                        )
                        if c in service_reg_summary.columns
                    ]
                ],
                max_rows=20,
            )
        )
    else:
        lines.append("_Service-level regression breakdown skipped in this mode._")

    lines.extend(["", "---", "", "## 11. Experiment I — Paired Journey-Clustered 95% Bootstrap Intervals", ""])
    if bootstrap_df is not None and not bootstrap_df.empty:
        lines.append(
            _df_to_markdown(
                bootstrap_df[
                    [
                        "candidate_id",
                        "is_validation_tuned",
                        "point_pair_gain_sec",
                        "pair_ci_low_sec",
                        "pair_ci_high_sec",
                        "pair_ci_includes_zero",
                        "point_journey_gain_sec",
                        "journey_ci_low_sec",
                        "journey_ci_high_sec",
                        "journey_ci_includes_zero",
                    ]
                ],
                max_rows=20,
            )
        )
        lines.extend(
            [
                "",
                "> **Uncertainty caveats:** Intervals account for within-journey clustering only. They do not "
                "adjust for multiple comparisons, correlated railway services, shared corridor disruptions, "
                "or validation-set reuse. Rows marked `is_validation_tuned=True` are conditional on "
                "validation-selected weights and ignore weight-selection uncertainty.",
            ]
        )
    else:
        lines.append("_Bootstrap analysis skipped in this mode._")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 12. Practical Significance & Operational Decision Summary",
            "",
            _df_to_markdown(practical_table, max_rows=20),
            "",
            "_Provisional descriptive bands for overall Pair MAE gain vs H4: `<0.10m (<6s)`, `0.10–0.25m (6–15s)`, "
            "`0.25–0.50m (15–30s)`, `0.50–1.00m (30–60s)`, `>=1.00m (>=60s)`. No model is automatically promoted._",
            "",
        ]
    )

    return "\n".join(lines)


def publish_outputs_atomically(
    *,
    output_dir: Path,
    experiment_id: str,
    mode: str,
    config_dict: Mapping[str, Any],
    audit: Mapping[str, Any],
    leaderboard: pd.DataFrame,
    fixed_results: pd.DataFrame,
    signed_pearson: pd.DataFrame,
    signed_spearman: pd.DataFrame,
    absolute_pearson: pd.DataFrame,
    absolute_spearman: pd.DataFrame,
    prediction_disagreement: pd.DataFrame,
    subgroup_correlations: pd.DataFrame,
    complementarity: pd.DataFrame,
    three_way: Mapping[str, Any],
    weight_search_df: pd.DataFrame | None,
    weight_search_top10: pd.DataFrame | None,
    weight_search_summary: Mapping[str, Any] | None,
    temporal_df: pd.DataFrame,
    temporal_meta: Mapping[str, Any],
    oracle_df: pd.DataFrame,
    subgroup_df: pd.DataFrame,
    subgroup_unavailable: Mapping[str, str],
    per_train_df: pd.DataFrame,
    service_reg_df: pd.DataFrame,
    largest_changes_df: pd.DataFrame,
    bootstrap_df: pd.DataFrame,
    practical_df: pd.DataFrame,
    runtime_sec: float,
    seed: int,
    generate_plots: bool = True,
    allow_overwrite: bool = False,
) -> Path:
    """Write all artifacts to a sibling staging directory, hash them, write manifest.json last, and atomically rename."""
    final_dir = Path(output_dir)
    check_output_dir_safe(final_dir, allow_overwrite=allow_overwrite)
    final_dir.parent.mkdir(parents=True, exist_ok=True)

    stage_dir = Path(
        tempfile.mkdtemp(prefix=f".staging_{final_dir.name}_", dir=str(final_dir.parent))
    )
    plots_dir = stage_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    try:
        # 1. Required tabular CSV outputs (write placeholder schema if a step was skipped so file list is always complete).
        leaderboard.to_csv(stage_dir / "leaderboard.csv", index=False)
        signed_pearson.to_csv(stage_dir / "signed_error_pearson.csv")
        signed_spearman.to_csv(stage_dir / "signed_error_spearman.csv")
        absolute_pearson.to_csv(stage_dir / "absolute_error_pearson.csv")
        absolute_spearman.to_csv(stage_dir / "absolute_error_spearman.csv")
        prediction_disagreement.to_csv(stage_dir / "prediction_disagreement.csv", index=False)
        if not subgroup_correlations.empty:
            subgroup_correlations.to_csv(stage_dir / "subgroup_correlations.csv", index=False)
        complementarity.to_csv(stage_dir / "complementarity.csv", index=False)
        fixed_results.to_csv(stage_dir / "fixed_ensemble_results.csv", index=False)

        if weight_search_df is not None and not weight_search_df.empty:
            weight_search_df.to_csv(stage_dir / "weight_search.csv", index=False)
        else:
            pd.DataFrame([{"status": "skipped", "reason": f"Skipped in mode={mode}"}]).to_csv(
                stage_dir / "weight_search.csv", index=False
            )

        if weight_search_top10 is not None and not weight_search_top10.empty:
            weight_search_top10.to_csv(stage_dir / "weight_search_top10.csv", index=False)
        else:
            pd.DataFrame([{"status": "skipped", "reason": f"Skipped in mode={mode}"}]).to_csv(
                stage_dir / "weight_search_top10.csv", index=False
            )

        temporal_df.to_csv(stage_dir / "temporal_robustness.csv", index=False)
        oracle_df.to_csv(stage_dir / "oracle_diagnostics.csv", index=False)

        if not subgroup_df.empty:
            subgroup_df.to_csv(stage_dir / "subgroup_metrics.csv", index=False)
        else:
            pd.DataFrame([{"status": "skipped", "reason": f"Skipped in mode={mode}"}]).to_csv(
                stage_dir / "subgroup_metrics.csv", index=False
            )

        if not per_train_df.empty:
            per_train_df.to_csv(stage_dir / "per_train.csv", index=False)
        else:
            pd.DataFrame([{"status": "skipped", "reason": f"Skipped in mode={mode}"}]).to_csv(
                stage_dir / "per_train.csv", index=False
            )

        if not service_reg_df.empty:
            service_reg_df.to_csv(stage_dir / "service_regressions.csv", index=False)
        else:
            pd.DataFrame([{"status": "skipped", "reason": f"Skipped in mode={mode}"}]).to_csv(
                stage_dir / "service_regressions.csv", index=False
            )

        if not largest_changes_df.empty:
            largest_changes_df.to_csv(stage_dir / "service_largest_changes.csv", index=False)

        if not bootstrap_df.empty:
            bootstrap_df.to_csv(stage_dir / "bootstrap_intervals.csv", index=False)
        else:
            pd.DataFrame([{"status": "skipped", "reason": f"Skipped in mode={mode}"}]).to_csv(
                stage_dir / "bootstrap_intervals.csv", index=False
            )

        practical_df.to_csv(stage_dir / "practical_decision_summary.csv", index=False)

        # 2. Plots
        generated_plots: list[str] = []
        if generate_plots:
            _plot_correlation_heatmap(
                signed_pearson,
                title="Signed Residual Pearson Correlation (e = actual - predicted)",
                subtitle="H4_s1_k10, G1 (g1_v1), G4 (g4_v1) on V2.2 validation",
                output_path=plots_dir / "signed_error_correlation_heatmap.png",
            )
            generated_plots.append("plots/signed_error_correlation_heatmap.png")

            _plot_correlation_heatmap(
                absolute_pearson,
                title="Absolute Residual Pearson Correlation (|e|)",
                subtitle="H4_s1_k10, G1 (g1_v1), G4 (g4_v1) on V2.2 validation",
                output_path=plots_dir / "absolute_error_correlation_heatmap.png",
            )
            generated_plots.append("plots/absolute_error_correlation_heatmap.png")

            _plot_candidate_mae_comparison(
                leaderboard,
                plots_dir / "candidate_mae_comparison.png",
            )
            generated_plots.append("plots/candidate_mae_comparison.png")

            _plot_gain_vs_h4_seconds(
                leaderboard,
                bootstrap_df if not bootstrap_df.empty else None,
                plots_dir / "improvement_over_h4_seconds.png",
            )
            generated_plots.append("plots/improvement_over_h4_seconds.png")

            if weight_search_df is not None and not weight_search_df.empty:
                _plot_weight_search_simplex(
                    weight_search_df,
                    plots_dir / "weight_search_simplex.png",
                )
                generated_plots.append("plots/weight_search_simplex.png")

            if not subgroup_df.empty:
                # Choose best non-baseline, non-H4 candidate present in subgroup_df.
                sub_cands = [
                    str(c)
                    for c in leaderboard["candidate_id"].tolist()
                    if str(c) not in {"M0", "H4_s1_k10"} and str(c) in set(subgroup_df["candidate_id"])
                ]
                if sub_cands:
                    _plot_subgroup_improvements(
                        subgroup_df,
                        focus_candidate=sub_cands[0],
                        output_path=plots_dir / "subgroup_improvements.png",
                    )
                    generated_plots.append("plots/subgroup_improvements.png")

        # 3. input_audit.json
        write_json_strict(stage_dir / "input_audit.json", audit)

        # 4. analysis_report.md
        report_md = build_analysis_report_markdown(
            experiment_id=experiment_id,
            mode=mode,
            audit=audit,
            leaderboard=leaderboard,
            fixed_results=fixed_results,
            corr_signed_p=signed_pearson,
            corr_abs_p=absolute_pearson,
            disagreement=prediction_disagreement,
            complementarity=complementarity,
            three_way=three_way,
            weight_search_summary=weight_search_summary,
            weight_top10=weight_search_top10,
            temporal_meta=temporal_meta,
            temporal_df=temporal_df,
            oracle_df=oracle_df,
            subgroup_unavailable=subgroup_unavailable,
            service_reg_summary=service_reg_df,
            bootstrap_df=bootstrap_df,
            practical_table=practical_df,
            runtime_sec=runtime_sec,
        )
        (stage_dir / "analysis_report.md").write_text(report_md, encoding="utf-8")

        # 5. summary.json
        best_overall = leaderboard.iloc[0].to_dict()
        fixed_only = leaderboard.loc[leaderboard["category"] == "predefined_ensemble"]
        best_fixed = fixed_only.iloc[0].to_dict() if not fixed_only.empty else None
        h4_row = leaderboard.loc[leaderboard["candidate_id"] == "H4_s1_k10"].iloc[0].to_dict()

        summary_payload: dict[str, Any] = {
            "contract_version": ENSEMBLE_CONTRACT_VERSION,
            "upstream_contract_version": CONTRACT_VERSION,
            "release": RELEASE_NAME,
            "experiment_id": experiment_id,
            "mode": mode,
            "split": "validation",
            "test_and_quarantine_untouched": True,
            "no_automatic_promotion": True,
            "population": audit["comparison_schema"]["population"],
            "incumbent_h4": {
                "candidate_id": "H4_s1_k10",
                "pair_mae": float(h4_row["pair_mae"]),
                "journey_mae": float(h4_row["journey_mae"]),
                "train_mae": float(h4_row["train_mae"]),
                "p90_ae": float(h4_row["p90_ae"]),
                "p95_ae": float(h4_row["p95_ae"]),
            },
            "best_overall_row": {
                "candidate_id": str(best_overall["candidate_id"]),
                "category": str(best_overall["category"]),
                "is_exploratory_tuned": bool(best_overall["is_exploratory_tuned"]),
                "pair_mae": float(best_overall["pair_mae"]),
                "gain_vs_h4_min": float(best_overall["gain_vs_h4_min"]),
                "gain_vs_h4_sec": float(best_overall["gain_vs_h4_sec"]),
                "practical_gain_band": str(best_overall["practical_gain_band"]),
            },
            "best_predefined_ensemble": (
                {
                    "candidate_id": str(best_fixed["candidate_id"]),
                    "label": str(best_fixed["label"]),
                    "pair_mae": float(best_fixed["pair_mae"]),
                    "gain_vs_h4_min": float(best_fixed["gain_vs_h4_min"]),
                    "gain_vs_h4_sec": float(best_fixed["gain_vs_h4_sec"]),
                    "practical_gain_band": str(best_fixed["practical_gain_band"]),
                }
                if best_fixed is not None
                else None
            ),
            "three_way_complementarity": three_way,
            "weight_search": weight_search_summary,
            "temporal_robustness": temporal_meta,
            "unavailable_subgroups": dict(subgroup_unavailable),
            "generated_plots": generated_plots,
            "runtime_seconds": float(runtime_sec),
            "seed": int(seed),
        }
        write_json_strict(stage_dir / "summary.json", summary_payload)

        # 6. Compute SHA-256 of every generated output file and write manifest.json LAST.
        output_hashes: dict[str, str] = {}
        for file_path in sorted(stage_dir.rglob("*")):
            if file_path.is_file():
                rel = file_path.relative_to(stage_dir).as_posix()
                output_hashes[rel] = sha256_file(file_path)

        manifest_payload: dict[str, Any] = {
            "contract_version": ENSEMBLE_CONTRACT_VERSION,
            "upstream_contract_version": CONTRACT_VERSION,
            "release": RELEASE_NAME,
            "experiment_id": experiment_id,
            "mode": mode,
            "status": "complete",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "runtime_seconds": float(runtime_sec),
            "seed": int(seed),
            "software_versions": collect_software_versions(),
            "configuration": dict(config_dict),
            "input_digests": {
                "data_id": audit["manifest_summary"]["data_id"],
                "comparison_parquet_sha256": audit["manifest_summary"]["comparison_parquet_sha256"],
                "h4_model_manifest_sha256": audit["manifest_summary"]["h4_model_manifest_sha256"],
                "g1_model_sha256": audit["manifest_summary"]["runs"]["g1_v1"]["model_sha256"],
                "g1_prediction_sha256": audit["manifest_summary"]["runs"]["g1_v1"]["prediction_sha256"],
                "g4_model_sha256": audit["manifest_summary"]["runs"]["g4_v1"]["model_sha256"],
                "g4_prediction_sha256": audit["manifest_summary"]["runs"]["g4_v1"]["prediction_sha256"],
            },
            "unavailable_diagnostics": {
                "temporal_robustness": None if temporal_meta.get("available") else temporal_meta.get("reason"),
                "subgroups": dict(subgroup_unavailable),
            },
            "output_hashes": output_hashes,
        }
        write_json_strict(stage_dir / "manifest.json", manifest_payload)

        # Atomic publication into final_dir.
        if final_dir.exists() and allow_overwrite:
            shutil.rmtree(final_dir)
        os.replace(stage_dir, final_dir)
        return final_dir
    except Exception:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise


def package_results_zip(
    output_dir: Path,
    zip_path: Path | None = None,
) -> Path:
    """Package lightweight CSV, JSON, Markdown, and PNG analysis outputs into a clean return ZIP.

    Explicitly excludes any `.parquet`, `.cbm`, `.bin`, `.duckdb`, `.tmp`, or staging files.
    """
    out = Path(output_dir)
    manifest_path = out / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Cannot package {out}: manifest.json not found (run may be incomplete or missing)."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise ValueError(
            f"Cannot package {out}: manifest status={manifest.get('status')!r} != 'complete'."
        )

    allowed_exts = {".csv", ".json", ".md", ".png", ".txt"}
    if zip_path is None:
        zip_path = out.parent / f"{out.name}_results_bundle.zip"
    zip_path = Path(zip_path)
    zip_path.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(out.rglob("*")):
            if not file_path.is_file():
                continue
            if file_path.suffix.lower() not in allowed_exts:
                continue
            arcname = f"{out.name}/{file_path.relative_to(out).as_posix()}"
            zf.write(file_path, arcname=arcname)
    return zip_path
