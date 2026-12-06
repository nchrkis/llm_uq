"""
Output-confidence calibration from the archived model outputs.

Reproduces the reliability diagrams (Figure 14), the expected calibration
error (ECE) and the Brier score reported in the paper. Reads only the two
archived workbooks; no model or API calls are made.

Definitions (Section 7 of the paper):
  - ECE: 10 equal-width bins of the reported confidence (0-1), weighted mean
    of |accuracy - mean confidence| over non-empty bins.
  - Brier: mean of (pi - y)^2, where pi is the implied PDAC probability:
    pi = confidence if the predicted label is 1, otherwise 1 - confidence.

As in the paper, the published values use all ten output sheets
(prompt1-prompt5 and classify1-classify5), i.e. 630 decisions per condition.
The Prompt 1 output is also stored as classify1, so it is counted twice.
The summary table also reports the values for the nine distinct outputs per
patient (classify1 excluded) for comparison.

Usage (from any folder):
    python analysis/calibration.py
"""

from __future__ import annotations

import re
import urllib.request
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "archived_inputs" / "workbooks"
FIG_DIR = ROOT / "recomputed_outputs" / "calibration"
TABLE_DIR = ROOT / "recomputed_outputs" / "calibration"

RAW_BASE = "https://raw.githubusercontent.com/nchrkis/llm_uq/main/data"
CONDITIONS = {
    "With context": "Results_with_context.xlsx",
    "Without context": "Results_no_context.xlsx",
}
FIGURE_FILES = {
    "With context": "reliability_diagram_context.pdf",
    "Without context": "reliability_diagram_no_context.pdf",
}


def download_if_needed(url: str, path: Path) -> None:
    if path.exists():
        print(f"Found existing file: {path.relative_to(ROOT)}")
        return
    print(f"Downloading: {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, path)


def norm_text(x: object) -> str:
    return re.sub(r"\s+", " ", str(x).strip().lower().replace("_", " "))


def find_col_opt(df: pd.DataFrame, include: Iterable[str], exclude: Iterable[str] = ()) -> str | None:
    include_norm = [norm_text(x) for x in include]
    exclude_norm = [norm_text(x) for x in exclude]
    for col in df.columns:
        name = norm_text(col)
        if any(k in name for k in include_norm) and not any(b in name for b in exclude_norm):
            return col
    return None


def find_col(df: pd.DataFrame, include: Iterable[str], exclude: Iterable[str] = ()) -> str:
    col = find_col_opt(df, include, exclude)
    if col is None:
        raise KeyError(f"Could not find a column containing {list(include)}. Columns: {list(df.columns)}")
    return col


def load_actual(xlsx_path: Path) -> pd.DataFrame:
    actual = pd.read_excel(xlsx_path, sheet_name="Actual").dropna(how="all")
    actual.columns = [str(c).strip() for c in actual.columns]
    patient_col = find_col(actual, ["patient"])
    label_col = find_col(actual, ["actual", "ground", "diagnosis", "label", "target"], exclude=["patient", "id"])
    out = actual[[patient_col, label_col]].copy()
    out.columns = ["Patient", "Actual"]
    out = out.apply(pd.to_numeric, errors="coerce").dropna().astype(int)
    return out


def load_archived_outputs(xlsx_path: Path, condition: str) -> pd.DataFrame:
    actual = load_actual(xlsx_path)
    frames = []
    for sheet in [f"prompt{i}" for i in range(1, 6)] + [f"classify{i}" for i in range(1, 6)]:
        df = pd.read_excel(xlsx_path, sheet_name=sheet).dropna(how="all")
        df.columns = [str(c).strip() for c in df.columns]
        patient_col = find_col(df, ["patient"])
        pred_col = find_col(df, ["cancer prediction", "prediction"])
        conf_col = find_col(df, ["confidence"])

        tmp = df[[patient_col, pred_col, conf_col]].copy()
        tmp.columns = ["Patient", "Prediction", "Confidence"]
        tmp = tmp.apply(pd.to_numeric, errors="coerce").dropna()
        tmp["Patient"] = tmp["Patient"].astype(int)
        tmp["Prediction"] = tmp["Prediction"].astype(int)
        if tmp["Confidence"].max() > 1.0:
            tmp["Confidence"] = tmp["Confidence"] / 100.0
        tmp["Confidence"] = tmp["Confidence"].clip(0.0, 1.0)

        tmp = tmp.merge(actual, on="Patient", how="inner")
        tmp["Correct"] = (tmp["Prediction"] == tmp["Actual"]).astype(int)
        tmp["PositiveProbability"] = np.where(tmp["Prediction"] == 1, tmp["Confidence"], 1.0 - tmp["Confidence"])
        tmp["Condition"] = condition
        tmp["Sheet"] = sheet
        tmp["Regime"] = "Prompt variation" if sheet.startswith("prompt") else "Stochastic repeat"
        frames.append(tmp)

    out = pd.concat(frames, ignore_index=True)

    p1 = out[out["Sheet"] == "prompt1"].sort_values("Patient")[["Patient", "Prediction", "Confidence"]]
    c1 = out[out["Sheet"] == "classify1"].sort_values("Patient")[["Patient", "Prediction", "Confidence"]]
    shared = p1.reset_index(drop=True).equals(c1.reset_index(drop=True))
    print(f"{condition}: {len(out)} decisions; prompt1 identical to classify1: {shared}")
    return out


def calibration_statistics(df: pd.DataFrame, n_bins: int = 10) -> tuple[pd.DataFrame, dict]:
    conf = df["Confidence"].to_numpy()
    correct = df["Correct"].to_numpy()
    actual = df["Actual"].to_numpy()
    p_pos = df["PositiveProbability"].to_numpy()

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    ece = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (conf >= lo) & (conf < hi) if b < n_bins - 1 else (conf >= lo) & (conf <= hi)
        n = int(mask.sum())
        if n == 0:
            continue
        mean_conf = float(conf[mask].mean())
        acc = float(correct[mask].mean())
        ece += (n / len(df)) * abs(acc - mean_conf)
        rows.append({"bin_low": lo, "bin_high": hi, "n": n, "mean_confidence": mean_conf,
                     "accuracy": acc, "gap": acc - mean_conf})

    summary = {
        "decisions": int(len(df)),
        "accuracy": float(correct.mean()),
        "mean_confidence": float(conf.mean()),
        "ece": float(ece),
        "brier": float(np.mean((p_pos - actual) ** 2)),
    }
    return pd.DataFrame(rows), summary


def plot_reliability_on_axis(ax, df: pd.DataFrame, title: str, n_bins: int = 10) -> dict:
    bins, summary = calibration_statistics(df, n_bins=n_bins)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.0)
    if not bins.empty:
        sizes = 25 + 2.0 * bins["n"].to_numpy()
        ax.scatter(bins["mean_confidence"], bins["accuracy"], s=sizes, color="#1f77b4",
                   edgecolor="black", linewidth=0.5, zorder=3)
        ax.plot(bins["mean_confidence"], bins["accuracy"], color="#1f77b4", linewidth=1.2, alpha=0.8)
        for _, row in bins.iterrows():
            ax.text(row["mean_confidence"], min(row["accuracy"] + 0.04, 1.02), str(int(row["n"])),
                    ha="center", va="bottom", fontsize=7)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Mean reported confidence")
    ax.set_ylabel("Empirical accuracy")
    ax.set_title(f"{title} ECE={summary['ece']:.3f}, Brier={summary['brier']:.3f}", fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return summary


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    frames = []
    for condition, filename in CONDITIONS.items():
        path = DATA_DIR / filename
        download_if_needed(f"{RAW_BASE}/{filename}", path)
        frames.append(load_archived_outputs(path, condition))
    all_outputs = pd.concat(frames, ignore_index=True)

    selections = {
        "All outputs (published)": lambda d: d,
        "Prompt variation": lambda d: d[d["Regime"] == "Prompt variation"],
        "Stochastic repeat": lambda d: d[d["Regime"] == "Stochastic repeat"],
        "Distinct outputs (classify1 excluded)": lambda d: d[d["Sheet"] != "classify1"],
    }
    summary_rows = []
    for condition in CONDITIONS:
        sub = all_outputs[all_outputs["Condition"] == condition]
        for name, select in selections.items():
            bins, s = calibration_statistics(select(sub))
            summary_rows.append({
                "Condition": condition, "Selection": name, "Decisions": s["decisions"],
                "Accuracy": s["accuracy"], "Mean confidence": s["mean_confidence"],
                "ECE": s["ece"], "Brier score": s["brier"],
                "Bin counts": " ".join(str(n) for n in bins["n"]),
            })
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(TABLE_DIR / "calibration_summary.csv", index=False)
    (TABLE_DIR / "calibration_summary_table.tex").write_text(
        summary_df.drop(columns="Bin counts").to_latex(index=False, float_format=lambda x: f"{x:.3f}", escape=False),
        encoding="utf-8",
    )

    for condition, filename in FIGURE_FILES.items():
        sub = all_outputs[all_outputs["Condition"] == condition]
        fig, ax = plt.subplots(figsize=(4.8, 4.2))
        plot_reliability_on_axis(ax, sub, condition)
        fig.tight_layout()
        fig.savefig(FIG_DIR / filename, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), sharex=True, sharey=True)
    for ax, condition in zip(axes, CONDITIONS):
        plot_reliability_on_axis(ax, all_outputs[all_outputs["Condition"] == condition], condition)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "reliability_diagrams_combined.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "reliability_diagrams_combined.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    published = summary_df[summary_df["Selection"] == "All outputs (published)"]
    print()
    for _, r in published.iterrows():
        print(f"{r['Condition']}: ECE={r['ECE']:.3f}, Brier={r['Brier score']:.3f}, "
              f"decisions={r['Decisions']}, bin counts: {r['Bin counts']}")
    print("Expected (paper, Figure 14): with context ECE=0.038, Brier=0.125 (bins 34 74 82 240 200); "
          "without context ECE=0.033, Brier=0.126 (bins 27 165 182 256).")
    print(f"Written: recomputed_outputs/calibration/calibration_summary.csv, calibration_summary_table.tex, "
          f"{FIGURE_FILES['With context']}, figures/{FIGURE_FILES['Without context']}")


if __name__ == "__main__":
    main()
