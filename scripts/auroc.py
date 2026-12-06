"""
AUROC & Risk-Coverage Analysis (Reproducibility Package)
========================================================

Computes error-detection AUROC and risk-coverage curves from recomputed
`uncertainty_metrics2.csv` files, retaining FULL floating-point AUROC precision
in CSV outputs and applying consistent 3-decimal rounding only when rendering
manuscript tables and figure legends.

Documented Conventions (Requirement 6):
1. Prediction-correctness convention:
   - For each patient and regime (`diff` = Varied/prompt1-5; `repeat` = Fixed/classify1-5),
     the 5-run majority vote predicts positive (`1`) iff the fraction of positive votes >= 0.5.
   - `majority_correct = 1` iff the majority vote equals ground truth `Actual`, else `0`.
   - `is_error = 1 - majority_correct` (positive class for error-detection AUROC is `is_error == 1`).
2. Risk-coverage tie-breaking convention:
   - Patients are sorted in ascending order of uncertainty using a deterministic stable sort
     (`np.argsort(uncertainty, kind="mergesort")`).
   - Ties in uncertainty preserve the original ascending `Patient` ID order from the CSV.
   - At retained count `k` (from `N` down to `1`), `coverage = k / N` and `risk = mean(is_error[:k])`.

Run from the repository root:
    python scripts/auroc.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

PKG_ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = PKG_ROOT / "recomputed_outputs"

EXPERIMENTS = {
    "cancer_context": {
        "metrics_csv": OUT_ROOT / "uncertainty_cancer_context" / "uncertainty_metrics2.csv",
        "out_dir": OUT_ROOT / "uncertainty_cancer_context",
    },
    "cancer_no_context": {
        "metrics_csv": OUT_ROOT / "uncertainty_cancer_no_context" / "uncertainty_metrics2.csv",
        "out_dir": OUT_ROOT / "uncertainty_cancer_no_context",
    },
}

PLOT_FMT = "pdf"

UNCERTAINTY_METRICS = [
    ("aleatoric_entropy", "Aleatoric"),
    ("epistemic_entropy", "Epistemic"),
    ("diff_semantic_entropy", "Diff. Semantic"),
    ("repeat_semantic_entropy", "Repeat Semantic"),
]

CORRECT_COLS = {
    "aleatoric_entropy": "diff_majority_correct",
    "epistemic_entropy": "repeat_majority_correct",
    "diff_semantic_entropy": "diff_majority_correct",
    "repeat_semantic_entropy": "repeat_majority_correct",
}

_STYLES = [
    {"color": "#1f77b4", "linestyle": "-", "lw": 2.5},
    {"color": "#ff7f0e", "linestyle": "--", "lw": 2.5},
    {"color": "#2ca02c", "linestyle": "-.", "lw": 2.5},
    {"color": "#d62728", "linestyle": ":", "lw": 3.0},
]


def compute_risk_coverage(uncertainty: np.ndarray, is_error: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Deterministic risk-coverage curve using stable ascending sort (`kind="mergesort"`).
    Ties preserve ascending Patient ID order. Returns (n_retained, coverage, risk).
    """
    order = np.argsort(uncertainty, kind="mergesort")
    sorted_errors = is_error[order]
    n = len(sorted_errors)

    n_retained = []
    coverages = []
    risks = []
    for k in range(n, 0, -1):
        n_retained.append(k)
        coverages.append(k / n)
        risks.append(float(np.mean(sorted_errors[:k])))

    n_retained.append(0)
    coverages.append(0.0)
    risks.append(0.0)
    return np.array(n_retained, dtype=int), np.array(coverages, dtype=float), np.array(risks, dtype=float)


def plot_roc_curves(roc_data, outpath: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    for i, (label, fpr, tpr, auc_val) in enumerate(roc_data):
        sty = _STYLES[i % len(_STYLES)]
        ax.plot(fpr, tpr, label=f"{label} (AUROC = {auc_val:.3f})", **sty)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate", fontsize=14)
    ax.set_ylabel("True Positive Rate", fontsize=14)
    ax.tick_params(axis="both", labelsize=14)
    ax.legend(loc="lower right", fontsize=11, frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(outpath, dpi=300, bbox_inches="tight")
    plt.close()


def plot_risk_coverage(rc_data, outpath: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    for i, (label, _, cov, risk) in enumerate(rc_data):
        sty = _STYLES[i % len(_STYLES)]
        ax.plot(cov, risk, label=label, **sty)
    ax.set_xlabel("Coverage (fraction of patients retained)", fontsize=14)
    ax.set_ylabel("Risk (error rate on retained set)", fontsize=14)
    ax.tick_params(axis="both", labelsize=14)
    ax.legend(loc="upper right", fontsize=11, frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.1)
    plt.tight_layout()
    plt.savefig(outpath, dpi=300, bbox_inches="tight")
    plt.close()


def main() -> None:
    all_auroc_rows = []
    for exp_name, cfg in EXPERIMENTS.items():
        metrics = pd.read_csv(cfg["metrics_csv"]).sort_values("Patient", kind="mergesort").reset_index(drop=True)
        roc_data = []
        rc_data = []

        for col, label in UNCERTAINTY_METRICS:
            correct_col = CORRECT_COLS[col]
            unc = metrics[col].to_numpy(dtype=float)
            correct = metrics[correct_col].to_numpy(dtype=float)
            mask = ~(np.isnan(unc) | np.isnan(correct))
            unc_clean = unc[mask]
            is_error = 1.0 - correct[mask]

            auc_val = float(roc_auc_score(is_error, unc_clean))
            fpr, tpr, _ = roc_curve(is_error, unc_clean)
            roc_data.append((label, fpr, tpr, auc_val))

            n_ret, cov, risk = compute_risk_coverage(unc_clean, is_error)
            rc_data.append((label, n_ret, cov, risk))

            all_auroc_rows.append({
                "experiment": exp_name,
                "uncertainty_metric": label,
                "AUROC_full": auc_val,
                "AUROC_3dp": f"{auc_val:.3f}",
                "n_patients": int(len(unc_clean)),
                "n_errors": int(np.sum(is_error)),
            })

        plot_roc_curves(roc_data, cfg["out_dir"] / f"roc_curves.{PLOT_FMT}")
        plot_risk_coverage(rc_data, cfg["out_dir"] / f"risk_coverage.{PLOT_FMT}")

        rc_rows = []
        for label, n_ret, cov, risk in rc_data:
            for k_val, c_val, r_val in zip(n_ret, cov, risk):
                rc_rows.append({"metric": label, "n_retained": int(k_val), "coverage": float(c_val), "risk": float(r_val)})
        pd.DataFrame(rc_rows).to_csv(cfg["out_dir"] / "risk_coverage_data.csv", index=False)

    auroc_df = pd.DataFrame(all_auroc_rows)
    out_csv = OUT_ROOT / "auroc_summary_full_precision.csv"
    auroc_df.to_csv(out_csv, index=False)
    print(f"Saved full-precision AUROC summary -> {out_csv.relative_to(PKG_ROOT)}")
    print(auroc_df.to_string(index=False))


if __name__ == "__main__":
    main()
