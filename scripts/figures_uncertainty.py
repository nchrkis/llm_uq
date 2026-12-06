#!/usr/bin/env python3
"""
Performance Figures & Confusion Matrices (Corrected Fixed/Varied Mapping)
=========================================================================

Generates per-run accuracy/precision/recall plots, summary CSVs, and aggregated
confusion matrices from `archived_inputs/csvs_context/` and
`archived_inputs/csvs_no_context/`.

Corrected mapping (Requirement 5, unified with `uncertainty_measurer.py` & `auroc.py`):
  - `cancer_class.csv`  (`classify1-5` / `mc1-5`) -> Fixed Prompts (Repeat runs)
  - `cancer_prompt.csv` (`prompt1-5`)             -> Varied Prompts (Different prompts)

Run from the repository root:
    python scripts/figures_uncertainty.py
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, precision_score, recall_score

PKG_ROOT = Path(__file__).resolve().parent.parent
ARCHIVED_DIR = PKG_ROOT / "archived_inputs"
OUT_DIR = PKG_ROOT / "recomputed_outputs" / "figures"
DATA_DIR = PKG_ROOT / "recomputed_outputs" / "figures_data"

CSV_SOURCES: list[Tuple[str, str]] = [
    ("csvs_context", "cancer_class.csv"),
    ("csvs_context", "cancer_prompt.csv"),
    ("csvs_no_context", "cancer_class.csv"),
    ("csvs_no_context", "cancer_prompt.csv"),
]

PLOT_FMT = "png"
DPI = 200
FONT_SIZE = 14


def _nice_label(folder: str, filename: str) -> str:
    """Human-readable label with CORRECTED Fixed/Varied mapping."""
    ctx = "without Context" if "no_context" in folder else "with Context"
    task = "PDAC Prediction" if "cancer" in filename else "Survival Prediction"
    if "class" in filename:
        method = "Fixed Prompts"   # classify1-5 / mc1-5 = repeated runs of fixed prompt
    elif "prompt" in filename:
        method = "Varied Prompts"  # prompt1-5 = varied/different prompt variants
    else:
        method = "MC"
    return f"{task} {ctx} ({method})"


def _find_pred_columns(df: pd.DataFrame) -> List[str]:
    cols_lower = {c.lower().strip(): c for c in df.columns}
    for prefix in ("classify", "prompt", "mc"):
        found = [cols_lower[f"{prefix}{i}"] for i in range(1, 6) if f"{prefix}{i}" in cols_lower]
        if len(found) == 5:
            return found
    raise ValueError(f"Cannot find 5 prediction columns in {list(df.columns)}")


def _find_actual_column(df: pd.DataFrame) -> str:
    for candidate in ("Actual Stage", "Actual Survival", "Actual", "actual stage", "actual survival", "actual"):
        if candidate in df.columns:
            return candidate
    raise ValueError(f"Cannot find actual/ground-truth column in {list(df.columns)}")


def _load(folder: str, filename: str) -> Tuple[pd.DataFrame, List[str], str]:
    path = ARCHIVED_DIR / folder / filename
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype(str).str.strip().str.lower()
    pred_cols = _find_pred_columns(df)
    actual_col = _find_actual_column(df)
    for c in pred_cols + [actual_col]:
        df[c] = df[c].astype(str).str.strip()
    return df, pred_cols, actual_col


def per_run_accuracy(df: pd.DataFrame, pred_cols: List[str], actual_col: str) -> List[float]:
    actual = df[actual_col]
    return [float((df[c] == actual).mean() * 100) for c in pred_cols]


def per_run_precision(df: pd.DataFrame, pred_cols: List[str], actual_col: str) -> List[float]:
    actual = df[actual_col]
    return [float(precision_score(actual, df[c], pos_label="1", zero_division=0) * 100) for c in pred_cols]


def per_run_recall(df: pd.DataFrame, pred_cols: List[str], actual_col: str) -> List[float]:
    actual = df[actual_col]
    return [float(recall_score(actual, df[c], pos_label="1", zero_division=0) * 100) for c in pred_cols]


def _plot_combined(all_data, metric: str, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    cmap = plt.cm.get_cmap("tab10")
    markers = ["o", "s", "D", "^"]
    for idx, (label, vals) in enumerate(all_data):
        ax.plot(range(1, 6), vals, marker=markers[idx % len(markers)], color=cmap(idx % 10),
                linewidth=2, markersize=8, label=label, alpha=0.85)
    ax.set_xlabel("Trial", fontsize=FONT_SIZE)
    ax.set_ylabel(f"{metric} (%)", fontsize=FONT_SIZE)
    ax.set_xticks(range(1, 6))
    ax.set_ylim(70, 100)
    ax.legend(fontsize=FONT_SIZE - 3, loc="lower left", framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out_dir / f"combined_{metric.lower()}_cancer.{PLOT_FMT}", dpi=DPI)
    plt.close(fig)


def _safe_tag(folder: str, filename: str) -> str:
    ctx = "no_context" if "no_context" in folder else "context"
    return f"{filename.replace('.csv', '')}_{ctx}"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    all_acc, all_prec, all_rec = [], [], []

    for folder, filename in CSV_SOURCES:
        label = _nice_label(folder, filename)
        tag = _safe_tag(folder, filename)
        df, pred_cols, actual_col = _load(folder, filename)

        accs = per_run_accuracy(df, pred_cols, actual_col)
        precs = per_run_precision(df, pred_cols, actual_col)
        recs = per_run_recall(df, pred_cols, actual_col)
        all_acc.append((label, accs))
        all_prec.append((label, precs))
        all_rec.append((label, recs))

        actual_all, pred_all = [], []
        for c in pred_cols:
            actual_all.extend(df[actual_col].tolist())
            pred_all.extend(df[c].tolist())

        cm = confusion_matrix(actual_all, pred_all, labels=["0", "1"])
        tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

        fig, ax = plt.subplots(figsize=(5, 4.5))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm.T, display_labels=["0", "1"])
        disp.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False, text_kw={"fontsize": FONT_SIZE})
        ax.set_ylabel("Predicted", fontsize=FONT_SIZE)
        ax.set_xlabel("Actual", fontsize=FONT_SIZE)
        fig.tight_layout()
        fig.savefig(OUT_DIR / f"confusion_{tag}.{PLOT_FMT}", dpi=DPI)
        plt.close(fig)

        summary_rows.append({
            "source": f"{folder}/{filename}",
            "corrected_label": label,
            "acc_mean": np.mean(accs),
            "acc_std": np.std(accs, ddof=1),
            "prec_mean": np.mean(precs),
            "prec_std": np.std(precs, ddof=1),
            "rec_mean": np.mean(recs),
            "rec_std": np.std(recs, ddof=1),
            "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        })

    _plot_combined(all_acc, "Accuracy", OUT_DIR)
    _plot_combined(all_prec, "Precision", OUT_DIR)
    _plot_combined(all_rec, "Recall", OUT_DIR)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(DATA_DIR / "performance_and_confusion_summary.csv", index=False)
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
