#!/usr/bin/env python3
"""
ablation/plot_perturbation_robustness.py

Two-panel robustness figure (one per dataset) showing how macro-AUROC
degrades under increasing scalar perturbation for three models:
  - JANUS GatedFusion
  - ScalarFusion (additive baseline)
  - ViT-Baseline (no scalars, flat reference line)

Reads directly from ablation_summary_merlin/duke.csv produced by
collect_ablation_results.py.

Usage:
    python ablation/plot_perturbation_robustness.py --help
"""

import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import roc_auc_score

# ── Style — consistent with plot_gate_aaa.py ──────────────────────────────────
plt.rcParams.update({
    'font.family'      : 'sans-serif',
    'font.sans-serif'  : ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size'        : 16,
    'axes.labelsize'   : 18,
    'axes.titlesize'   : 19,
    'legend.fontsize'  : 12,
    'xtick.labelsize'  : 16,
    'ytick.labelsize'  : 16,
    'figure.dpi'       : 300,
    'savefig.dpi'      : 300,
    'axes.linewidth'   : 1.2,
    'axes.spines.top'  : False,
    'axes.spines.right': False,
})

COLOR_GATED  = '#1976D2'   # blue  — GatedFusion (JANUS)
COLOR_SCALAR = '#D32F2F'   # red   — ScalarFusion
COLOR_VIT    = '#F57C00'   # amber — ViT-Baseline (no scalars)

PANEL_TITLES = {
    "merlin": "Internal Dataset (MERLIN)",
    "duke"  : "External Dataset (Duke-Abdomen)",
}


def compute_macro_auroc(preds_csv: str, labels_csv: str) -> float:
    probs  = pd.read_csv(preds_csv, index_col="case_id")
    df_lbl = pd.read_csv(labels_csv)
    id_col = "case_id" if "case_id" in df_lbl.columns else "study id"
    df_lbl = df_lbl.set_index(id_col).reindex(probs.index)

    aurocs = []
    for disease in probs.columns:
        if disease not in df_lbl.columns:
            continue
        mask = df_lbl[disease].notna() & (df_lbl[disease] != -1)
        if mask.sum() < 10:
            continue
        y_true  = df_lbl[disease][mask].values.astype(int)
        y_score = probs[disease][mask].values
        if len(np.unique(y_true)) < 2:
            continue
        try:
            aurocs.append(roc_auc_score(y_true, y_score))
        except Exception:
            pass
    return float(np.mean(aurocs)) if aurocs else np.nan


def plot_panel(ax, df: pd.DataFrame, vit_auroc: float, title: str, ylim: tuple = None):
    pcts = sorted(df["pct"].unique())

    for model, color, label, ls, marker in [
        ("GatedFusion",  COLOR_GATED,  "JANUS (Gated Fusion)",    "-",  "o"),
        ("ScalarFusion", COLOR_SCALAR, "ORACLE-CT + OSF",         "--", "s"),
    ]:
        sub = df[df["model"] == model].sort_values("pct")
        means = sub["macro_auroc_mean"].values
        stds  = sub["macro_auroc_std"].values
        xs    = sub["pct"].values

        ax.plot(xs, means, color=color, linewidth=2.5, linestyle=ls,
                marker=marker, markersize=8, zorder=4, label=label)

        # Shaded std band (visible once >1 seed)
        if stds.max() > 0:
            ax.fill_between(xs, means - stds, means + stds,
                            color=color, alpha=0.15, zorder=3)

        # Annotate 50% value
        ax.annotate(f"{means[-1]:.2f}",
                    xy=(xs[-1], means[-1]),
                    xytext=(5, 4 if model == "GatedFusion" else -14),
                    textcoords="offset points",
                    fontsize=11, color=color, fontweight="bold")

    # ViT-Baseline flat reference
    ax.axhline(vit_auroc, color=COLOR_VIT, linewidth=2.0,
               linestyle=":", zorder=2,
               label=f"ViT-Baseline ({vit_auroc:.2f})")

    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Scalar Perturbation (%)", fontweight="bold")
    ax.set_ylabel("AUROC", fontweight="bold")
    ax.set_xticks(pcts)
    ax.set_xlim(-3, 55)

    if ylim is None:
        all_vals = df["macro_auroc_mean"].values
        ylim = (min(all_vals.min(), vit_auroc) - 0.015,
                max(all_vals.max(), vit_auroc) + 0.015)
    ax.set_ylim(*ylim)

    ax.legend(loc="lower left", framealpha=0.95,
              edgecolor="#CCCCCC", fancybox=True)
    ax.grid(True, axis="y", alpha=0.3, linestyle="--", linewidth=0.6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ablation-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    for dataset in ("merlin", "duke"):
        parser.add_argument(f"--{dataset}-predictions", type=Path, required=True)
        parser.add_argument(f"--{dataset}-labels", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), facecolor="white")

    # Collect data for both datasets first to compute a shared y-axis range
    dataset_data = {}
    for dataset in ["merlin", "duke"]:
        csv_path = args.ablation_root / f"ablation_summary_{dataset}.csv"
        if not csv_path.exists():
            print(f"WARNING: {csv_path} not found — skipping {dataset}")
            continue
        df = pd.read_csv(csv_path)
        vit_auroc = compute_macro_auroc(getattr(args, f"{dataset}_predictions"), getattr(args, f"{dataset}_labels"))
        print(f"{dataset} ViT-Baseline AUROC: {vit_auroc:.2f}")
        dataset_data[dataset] = (df, vit_auroc)

    if not dataset_data:
        parser.error("No ablation summary files were found.")

    # Global y-axis limits across both panels
    all_means = np.concatenate([df["macro_auroc_mean"].values for df, _ in dataset_data.values()])
    all_vits  = [vit for _, vit in dataset_data.values()]
    global_ymin = min(all_means.min(), min(all_vits)) - 0.015
    global_ymax = max(all_means.max(), max(all_vits)) + 0.015
    shared_ylim = (global_ymin, global_ymax)

    for ax, dataset in zip(axes, ["merlin", "duke"]):
        if dataset not in dataset_data:
            continue
        df, vit_auroc = dataset_data[dataset]
        plot_panel(ax, df, vit_auroc, PANEL_TITLES[dataset], ylim=shared_ylim)

    plt.tight_layout(pad=2.5)

    for fmt in ["pdf", "png", "svg"]:
        p = args.output_dir / f"perturbation_robustness.{fmt}"
        fig.savefig(p, format=fmt, bbox_inches="tight", facecolor="white",
                    **({"dpi": 300} if fmt == "png" else {}))
        print(f"Saved: {p}")

    plt.close(fig)


if __name__ == "__main__":
    main()
