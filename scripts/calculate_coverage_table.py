"""
Coverage-Risk Table Generator (Floor-Based Retained Counts — Requirement 7)
===========================================================================

Reads `risk_coverage_data.csv` produced by `scripts/auroc.py` and extracts
risk (diagnostic error rate on the retained set) using floor-based retained
patient counts `k = math.floor(threshold * N)`:
  - 100% of N=63 -> 63 retained patients
  -  90% of N=63 -> 56 retained patients (floor(56.7))
  -  80% of N=63 -> 50 retained patients (floor(50.4))
  -  70% of N=63 -> 44 retained patients (floor(44.1))

Run from the repository root:
    python scripts/calculate_coverage_table.py
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

PKG_ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = PKG_ROOT / "recomputed_outputs"

THRESHOLDS = [1.0, 0.9, 0.8, 0.7]
METRIC_ORDER = ["Aleatoric", "Epistemic", "Diff. Semantic", "Repeat Semantic"]

DATA_FILES = {
    "cancer_context": OUT_ROOT / "uncertainty_cancer_context" / "risk_coverage_data.csv",
    "cancer_no_context": OUT_ROOT / "uncertainty_cancer_no_context" / "risk_coverage_data.csv",
}


def main() -> None:
    rows = []
    for exp_key, csv_path in DATA_FILES.items():
        df = pd.read_csv(csv_path)
        n_total = int(df["n_retained"].max())
        retained_targets = [math.floor(thr * n_total) for thr in THRESHOLDS]
        print(f"\n=== {exp_key} (N={n_total}, floor retained counts={retained_targets}) ===")

        for metric_name in METRIC_ORDER:
            mdf = df[df["metric"] == metric_name]
            row = {"condition": exp_key, "metric": metric_name}
            for thr, k_target in zip(THRESHOLDS, retained_targets):
                hit = mdf[mdf["n_retained"] == k_target]
                if hit.empty:
                    raise ValueError(f"Missing n_retained={k_target} for {exp_key} / {metric_name}")
                risk_pct = float(hit["risk"].iloc[0]) * 100.0
                row[f"cov_{int(thr*100)}_n"] = k_target
                row[f"cov_{int(thr*100)}_risk_pct"] = round(risk_pct, 1)
            rows.append(row)

    out_df = pd.DataFrame(rows)
    out_csv = OUT_ROOT / "coverage_table.csv"
    out_df.to_csv(out_csv, index=False)
    print(f"\nSaved -> {out_csv.relative_to(PKG_ROOT)}")
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
