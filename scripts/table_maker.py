#!/usr/bin/env python3
"""
Uncertainty Summary Table Maker (Reproducibility Package)
=========================================================

Summarises mean uncertainty metrics from `recomputed_outputs/uncertainty_cancer_context/`
and `recomputed_outputs/uncertainty_cancer_no_context/` into
`recomputed_outputs/uncertainty_means_summary.csv`.

Run from the repository root:
    python scripts/table_maker.py
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd

PKG_ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = PKG_ROOT / "recomputed_outputs"

FOLDERS = [
    ("cancer_context", OUT_ROOT / "uncertainty_cancer_context" / "uncertainty_metrics2.csv"),
    ("cancer_no_context", OUT_ROOT / "uncertainty_cancer_no_context" / "uncertainty_metrics2.csv"),
]

USE_COLS = [
    "aleatoric_entropy",
    "aleatoric_VR",
    "epistemic_entropy",
    "epistemic_VR",
    "diff_semantic_entropy",
    "repeat_semantic_entropy",
]


def main() -> None:
    rows = []
    for name, csv_path in FOLDERS:
        df = pd.read_csv(csv_path)
        means = df[USE_COLS].apply(pd.to_numeric, errors="coerce").mean()
        thr = float(df["semantic_threshold"].iloc[0]) if "semantic_threshold" in df.columns else float("nan")  # archived files have no threshold column
        row = {"condition": name, "semantic_threshold": thr}
        for col in USE_COLS:
            row[col] = float(means[col])
            row[f"{col}_3dp"] = f"{means[col]:.3f}"
        rows.append(row)

    summary = pd.DataFrame(rows)
    out_csv = OUT_ROOT / "uncertainty_means_summary.csv"
    summary.to_csv(out_csv, index=False)
    print(f"Saved -> {out_csv.relative_to(PKG_ROOT)}")
    print(summary[["condition", "semantic_threshold"] + [f"{c}_3dp" for c in USE_COLS]].to_string(index=False))


if __name__ == "__main__":
    main()
