"""
coverage_tie_average.py

Selective-prediction error at fixed coverage when many patients share the same
uncertainty score.

Patients are retained in ascending order of uncertainty; the retained count at
coverage c is floor(c * N) (as in scripts/calculate_coverage_table.py). When the
cut-off falls inside a group of tied scores, the published scripts keep tied
patients in patient-number order. This script reports, for every measure:

  * ordered   : the value under that patient-number rule (as published by the scripts),
  * tie_avg   : the exact expected error over all orderings of tied patients
                (each ordering equally likely; no simulation),
  * min / max : the lowest and highest error any ordering of tied patients can give.

Inputs (no model calls, no embeddings needed):
  archived_inputs/historical_uncertainty_metrics/cancer_context_uncertainty_metrics2.csv
  archived_inputs/historical_uncertainty_metrics/cancer_no_context_uncertainty_metrics2.csv
  recomputed_outputs/sensitivity_common_threshold/**/uncertainty_metrics2.csv  (optional)

Outputs:
  recomputed_outputs/coverage_tie_sensitivity.csv        (Table 13)
  recomputed_outputs/sensitivity_tie_sensitivity.csv     (error column of Table 12)
  recomputed_outputs/figures/risk_coverage_context.pdf    (Figure 12a, tie-averaged curves)
  recomputed_outputs/figures/risk_coverage_no_context.pdf (Figure 12b, tie-averaged curves)

Run from the repository root:  python scripts/coverage_tie_average.py
"""
from __future__ import annotations
import math
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MAIN = {
    "cancer_context": ROOT / "archived_inputs/historical_uncertainty_metrics/cancer_context_uncertainty_metrics2.csv",
    "cancer_no_context": ROOT / "archived_inputs/historical_uncertainty_metrics/cancer_no_context_uncertainty_metrics2.csv",
}
SENS_DIR = ROOT / "recomputed_outputs/sensitivity_common_threshold"
OUT = ROOT / "recomputed_outputs"
MEASURES = [
    ("Aleatoric", "aleatoric_entropy", "diff_majority_correct"),
    ("Epistemic", "epistemic_entropy", "repeat_majority_correct"),
    ("Diff. Semantic", "diff_semantic_entropy", "diff_majority_correct"),
    ("Repeat Semantic", "repeat_semantic_entropy", "repeat_majority_correct"),
]
COVERAGES = [1.0, 0.9, 0.8, 0.7]


def coverage_stats(score: np.ndarray, err: np.ndarray, cov: float):
    n = len(score)
    k = math.floor(cov * n + 1e-9)
    ordered = err[np.argsort(score, kind="mergesort")][:k].mean() * 100
    b = np.sort(score)[k - 1]
    below = score < b - 1e-12
    tie = np.abs(score - b) <= 1e-12
    need = k - int(below.sum())
    m, e_tie, e_below = int(tie.sum()), int(err[tie].sum()), int(err[below].sum())
    avg = (e_below + need * e_tie / m) / k * 100
    lo = (e_below + max(0, need - (m - e_tie))) / k * 100
    hi = (e_below + min(e_tie, need)) / k * 100
    return k, ordered, avg, lo, hi


def plot_tie_averaged_curves(cond: str, d: pd.DataFrame) -> None:
    """Expected risk over all orderings of tied patients, at every retained count k = 1..N."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams["pdf.fonttype"] = 42
    styles = [dict(color="#1f77b4", linestyle="-", lw=2.5), dict(color="#ff7f0e", linestyle="--", lw=2.5),
              dict(color="#2ca02c", linestyle="-.", lw=2.5), dict(color="#d62728", linestyle=":", lw=3.0)]
    fig, ax = plt.subplots(figsize=(7, 6))
    rows = []
    for (name, sc, cc), sty in zip(MEASURES, styles):
        score = d[sc].to_numpy(float)
        err = 1 - d[cc].to_numpy(int)
        n = len(score)
        cov, risk = [], []
        for k in range(n, 0, -1):
            _, _, avg, lo, hi = coverage_stats(score, err, k / n)
            cov.append(k / n)
            risk.append(avg / 100)
            rows.append(dict(measure=name, n_retained=k, coverage=k / n, risk_tie_avg=avg / 100,
                             risk_min=lo / 100, risk_max=hi / 100))
        ax.plot(cov, risk, label=name.replace("Semantic", "Semantic"), **sty)
    ax.set_xlabel("Coverage (fraction of patients retained)", fontsize=14)
    ax.set_ylabel("Risk (expected error rate on retained set)", fontsize=14)
    ax.tick_params(axis="both", labelsize=14)
    ax.legend(loc="upper right", fontsize=11, frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.1)
    plt.tight_layout()
    fig_dir = OUT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tag = "context" if cond == "cancer_context" else "no_context"
    plt.savefig(fig_dir / f"risk_coverage_{tag}.pdf", dpi=300, bbox_inches="tight")
    plt.savefig(fig_dir / f"risk_coverage_{tag}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(rows).to_csv(fig_dir / f"risk_coverage_tie_averaged_{tag}.csv", index=False)


def load(path: Path) -> pd.DataFrame:
    return pd.read_csv(path).sort_values("Patient", kind="mergesort").reset_index(drop=True)


def main() -> None:
    rows = []
    for cond, path in MAIN.items():
        d = load(path)
        plot_tie_averaged_curves(cond, d)
        for name, sc, cc in MEASURES:
            score = d[sc].to_numpy(float)
            err = 1 - d[cc].to_numpy(int)
            for cov in COVERAGES:
                k, o, a, lo, hi = coverage_stats(score, err, cov)
                rows.append(dict(condition=cond, measure=name, coverage_pct=int(cov * 100), n_retained=k,
                                 ordered=round(o, 1), tie_avg=round(a, 1), min=round(lo, 1), max=round(hi, 1)))
    t13 = pd.DataFrame(rows)
    t13.to_csv(OUT / "coverage_tie_sensitivity.csv", index=False)
    print("Table 13 (error % on retained patients):")
    print(t13.to_string(index=False))

    files = sorted(SENS_DIR.rglob("uncertainty_metrics2.csv")) if SENS_DIR.exists() else []
    if not files:
        print(f"\nNo per-threshold files under {SENS_DIR}; run scripts/uncertainty_measurer.py first.")
        return
    rows = []
    for f in files:
        d = load(f)
        cond = "cancer_no_context" if "no_context" in str(f) else "cancer_context"
        tau = float(d["semantic_threshold"].iloc[0])
        for name, sc, cc in MEASURES[2:]:
            score = d[sc].to_numpy(float)
            err = 1 - d[cc].to_numpy(int)
            k, o, a, lo, hi = coverage_stats(score, err, 0.8)
            const = bool(np.allclose(score, score[0]))
            rows.append(dict(threshold=tau, condition=cond, measure=name, n_retained=k,
                             ordered="n.d." if const else round(o, 1), tie_avg=round(a, 1),
                             min=round(lo, 1), max=round(hi, 1), constant_score=const))
    t12 = pd.DataFrame(rows).sort_values(["measure", "threshold", "condition"])
    t12.to_csv(OUT / "sensitivity_tie_sensitivity.csv", index=False)
    print("\nTable 12, error % at 80% coverage:")
    print(t12.to_string(index=False))


if __name__ == "__main__":
    main()
