#!/usr/bin/env python3
"""
Publication-Style Accuracy, Precision, and Recall Figures (Figures 4–6)
=======================================================================

Generates Arial-font, journal-ready Accuracy(%), Precision(%), and Recall(%)
figures matching the exact visual style of Figures 4–6 in the manuscript,
using the CORRECTED experimental mapping:
  - `cancer_class.csv`  (`classify1-5` / `mc1-5`) -> Constant (Fixed prompt)
  - `cancer_prompt.csv` (`prompt1-5`)             -> Varied (Different prompts)

Outputs both PNG (300 DPI) and vector PDF to `recomputed_outputs/figures/`.

Run from the repository root:
    python scripts/plot_paper_figures.py
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, MultipleLocator
import pandas as pd
from sklearn.metrics import precision_score, recall_score

PKG_ROOT = Path(__file__).resolve().parent.parent
ARCHIVED_DIR = PKG_ROOT / "archived_inputs"
OUT_DIR = PKG_ROOT / "recomputed_outputs" / "figures"

# Exact Arial typography matching manuscript Figures 4-6
plt.rcParams["font.family"] = "Arial"
plt.rcParams["axes.linewidth"] = 0.85

# Series definitions (order matches 2-column legend layout:
#   Col 1: Context (Constant), Context (Varied)
#   Col 2: Without Context (Constant), Without Context (Varied))
SERIES_SPEC = [
    {
        "folder": "csvs_context",
        "filename": "cancer_class.csv",
        "label": "Context (Constant)",
        "color": "#ef2929",
        "marker": "o",
        "markersize": 7.5,
        "zorder": 6,
    },
    {
        "folder": "csvs_context",
        "filename": "cancer_prompt.csv",
        "label": "Context (Varied)",
        "color": "#228b22",
        "marker": "D",
        "markersize": 7.0,
        "zorder": 3,
    },
    {
        "folder": "csvs_no_context",
        "filename": "cancer_class.csv",
        "label": "Without Context (Constant)",
        "color": "#1a33ff",
        "marker": "s",
        "markersize": 7.0,
        "zorder": 5,
    },
    {
        "folder": "csvs_no_context",
        "filename": "cancer_prompt.csv",
        "label": "Without Context (Varied)",
        "color": "#9b26b6",
        "marker": "X",
        "markersize": 8.0,
        "zorder": 2,
    },
]


def _find_pred_cols(df: pd.DataFrame) -> List[str]:
    cols_lower = {c.lower().strip(): c for c in df.columns}
    for prefix in ("classify", "prompt", "mc"):
        found = [cols_lower[f"{prefix}{i}"] for i in range(1, 6) if f"{prefix}{i}" in cols_lower]
        if len(found) == 5:
            return found
    raise ValueError(f"Cannot find 5 prediction columns in {list(df.columns)}")


def _find_actual_col(df: pd.DataFrame) -> str:
    for candidate in ("Actual", "actual", "Actual Stage", "actual stage"):
        if candidate in df.columns:
            return candidate
    raise ValueError(f"Cannot find actual column in {list(df.columns)}")


def _load_metrics(folder: str, filename: str) -> Tuple[List[float], List[float], List[float]]:
    df = pd.read_csv(ARCHIVED_DIR / folder / filename)
    df.columns = [c.strip() for c in df.columns]
    pred_cols = _find_pred_cols(df)
    actual_col = _find_actual_col(df)

    actual = df[actual_col].astype(str).str.strip()
    accs, precs, recs = [], [], []
    for c in pred_cols:
        pred = df[c].astype(str).str.strip()
        accs.append(float((pred == actual).mean() * 100.0))
        precs.append(float(precision_score(actual, pred, pos_label="1", zero_division=0) * 100.0))
        recs.append(float(recall_score(actual, pred, pos_label="1", zero_division=0) * 100.0))
    return accs, precs, recs


def plot_metric_figure(
    series_values: List[Tuple[dict, List[float]]],
    ylabel: str,
    legend_bbox: Tuple[float, float],
    out_stem: str,
) -> None:
    fig, ax = plt.subplots(figsize=(7.8, 4.5))
    trials = [1, 2, 3, 4, 5]

    for spec, vals in series_values:
        ax.plot(
            trials,
            vals,
            color=spec["color"],
            marker=spec["marker"],
            markersize=spec["markersize"],
            markerfacecolor=spec["color"],
            markeredgecolor="black",
            markeredgewidth=0.8,
            linewidth=0.95,
            label=spec["label"],
            zorder=spec["zorder"],
        )

    ax.set_xlabel("Trials", fontsize=18, labelpad=8)
    ax.set_ylabel(ylabel, fontsize=18, labelpad=8)

    ax.set_xlim(0.5, 5.5)
    ax.set_ylim(68, 100.5)

    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_yticks([70, 75, 80, 85, 90, 95, 100])
    ax.xaxis.set_minor_locator(AutoMinorLocator(5))
    ax.yaxis.set_minor_locator(MultipleLocator(2.5))

    ax.tick_params(axis="both", which="major", direction="out", length=7, width=0.85, labelsize=17, pad=5)
    ax.tick_params(axis="both", which="minor", direction="out", length=3.5, width=0.75)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_bounds(68, 100)
    ax.spines["bottom"].set_bounds(0.5, 5.5)

    ax.legend(
        loc="center",
        bbox_to_anchor=legend_bbox,
        ncol=2,
        frameon=False,
        fontsize=13.5,
        handlelength=2.6,
        handletextpad=1.0,
        columnspacing=3.0,
        labelspacing=0.35,
    )

    fig.tight_layout()
    for ext in ("png", "pdf"):
        out_path = OUT_DIR / f"{out_stem}.{ext}"
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        print(f"Saved -> {out_path.relative_to(PKG_ROOT)}")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    acc_series, prec_series, rec_series = [], [], []
    for spec in SERIES_SPEC:
        accs, precs, recs = _load_metrics(spec["folder"], spec["filename"])
        acc_series.append((spec, accs))
        prec_series.append((spec, precs))
        rec_series.append((spec, recs))

    # Legend positions chosen to match paper Figures 4-6 cleanly without overlapping lines
    plot_metric_figure(acc_series, "Accuracy(%)", legend_bbox=(0.50, 0.80), out_stem="combined_accuracy_cancer")
    plot_metric_figure(prec_series, "Precision(%)", legend_bbox=(0.50, 0.43), out_stem="combined_precision_cancer")
    plot_metric_figure(rec_series, "Recall(%)", legend_bbox=(0.50, 0.82), out_stem="combined_recall_cancer")


if __name__ == "__main__":
    main()
