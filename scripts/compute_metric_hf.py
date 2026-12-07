"""
Compute per-disease and macro AUROC for Janus HF inference predictions.

Usage:
    python scripts/compute_metric_hf.py \
        --labels  path/to/labels.csv \
        --preds   path/to/predictions.csv \
        [--split  test]          # label CSV split to evaluate (default: test)
        [--out    metrics.csv]   # optional path to save per-disease CSV
"""

import argparse
import sys

from typing import Optional

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def compute_aurocs(labels_csv: str, preds_csv: str, split: str, out_csv: Optional[str]):
    labels = pd.read_csv(labels_csv)
    preds  = pd.read_csv(preds_csv)

    # Filter to the requested split if a split column exists
    if "split" in labels.columns:
        labels = labels[labels["split"] == split].copy()

    labels = labels.set_index("case_id")
    preds  = preds.set_index("case_id")

    # Align on common cases
    common = labels.index.intersection(preds.index)
    if len(common) == 0:
        sys.exit("ERROR: No case_id overlap between labels and predictions.")
    labels = labels.loc[common]
    preds  = preds.loc[common]

    # Disease columns = prediction columns (all float columns)
    disease_cols = list(preds.columns)

    # Drop non-disease columns from labels if present
    label_disease_cols = [c for c in disease_cols if c in labels.columns]
    missing = set(disease_cols) - set(label_disease_cols)
    if missing:
        print(f"WARNING: {len(missing)} prediction columns not found in labels CSV — skipped: {missing}")
        disease_cols = label_disease_cols

    results = []
    skipped = []

    for col in disease_cols:
        y_true = labels[col].to_numpy()
        y_score = preds[col].to_numpy()

        # Mask out -1 (unknown/unrated)
        valid = y_true != -1
        y_true_v  = y_true[valid]
        y_score_v = y_score[valid]

        n_pos = int((y_true_v == 1).sum())
        n_neg = int((y_true_v == 0).sum())

        if n_pos == 0 or n_neg == 0:
            skipped.append(col)
            continue

        auc = roc_auc_score(y_true_v, y_score_v)
        results.append({"disease": col, "auroc": auc, "n_pos": n_pos, "n_neg": n_neg, "n_valid": n_pos + n_neg})

    if not results:
        sys.exit("ERROR: No disease column had both positive and negative examples.")

    df_res = pd.DataFrame(results).sort_values("auroc", ascending=False).reset_index(drop=True)
    macro_auc = df_res["auroc"].mean()

    # ── Print table ───────────────────────────────────────────────────────────
    col_w = max(len(c) for c in df_res["disease"]) + 2
    header = f"{'Disease':<{col_w}}  {'AUROC':>6}  {'N+':>6}  {'N-':>6}  {'N_valid':>8}"
    print(header)
    print("─" * len(header))
    for _, row in df_res.iterrows():
        print(f"{row['disease']:<{col_w}}  {row['auroc']:.4f}  {int(row['n_pos']):>6}  {int(row['n_neg']):>6}  {int(row['n_valid']):>8}")
    print("─" * len(header))
    print(f"{'Macro AUROC':<{col_w}}  {macro_auc:.4f}  ({len(df_res)} diseases)")

    if skipped:
        print(f"\nSkipped (single class in valid labels): {skipped}")

    print(f"\nCases evaluated: {len(common)}  |  Split: '{split}'")

    if out_csv:
        df_res.to_csv(out_csv, index=False)
        print(f"Per-disease metrics saved → {out_csv}")

    return macro_auc, df_res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", required=True)
    parser.add_argument("--preds",  required=True)
    parser.add_argument("--split",  default="test", help="Which split to evaluate from the labels CSV")
    parser.add_argument("--out",    default=None,   help="Optional output CSV path for per-disease metrics")
    args = parser.parse_args()

    compute_aurocs(args.labels, args.preds, args.split, args.out)


if __name__ == "__main__":
    main()
