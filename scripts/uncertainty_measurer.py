"""
Uncertainty Measurer (Reproducibility Package)
==============================================

Computes per-patient aleatoric, epistemic, and semantic uncertainty metrics from
archived CSVs using the verified experimental mapping:
  - `cancer_prompt.csv` (`prompt1..5`)   -> Varied / Different prompts (Aleatoric / Diff)
  - `cancer_class.csv`  (`classify1..5` or `mc1..5`) -> Fixed prompt / Repeat runs (Epistemic / Repeat)

Preserves:
  - Embedding model: `sentence-transformers/all-mpnet-base-v2`
  - Clustering rule: greedy first-unvisited-anchor cosine-similarity grouping (`sim[i][j] >= threshold`)

Enhancements for reproducibility:
  - Configurable cosine-similarity threshold per retrieval condition (default: 0.90 for both
    with-context and without-context conditions).
  - Also computes a common-threshold sensitivity comparison across both conditions at
    {0.75, 0.80, 0.85, 0.90, 0.95} saved to `recomputed_outputs/sensitivity_common_threshold/`.

Run from the repository root:
    python scripts/uncertainty_measurer.py
"""

from __future__ import annotations

import argparse
import math
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

PKG_ROOT = Path(__file__).resolve().parent.parent
ARCHIVED_DIR = PKG_ROOT / "archived_inputs"
OUT_ROOT = PKG_ROOT / "recomputed_outputs"

MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
POSITIVE_LABEL = "1"
NEGATIVE_LABEL = "0"

_sbert_model = None


def _get_sbert_model():
    global _sbert_model
    if _sbert_model is not None:
        return _sbert_model
    from sentence_transformers import SentenceTransformer

    _sbert_model = SentenceTransformer(MODEL_NAME)
    return _sbert_model


HEDGE_WORDS = [
    "might", "may", "could", "possibly", "perhaps", "unclear", "uncertain", "uncertainty", "likely",
    "suggests", "suggest", "borderline", "approx", "approximately", "potential", "seems", "appear", "appears",
    "cannot", "can't", "hard", "difficult", "ambiguous", "mixed", "inconclusive", "lean", "leans",
]
HEDGE_RE = re.compile(r"\b(" + "|".join(map(re.escape, HEDGE_WORDS)) + r")\b", re.IGNORECASE)

CONFLICT_WORDS = [
    "but", "however", "although", "though", "yet", "nevertheless", "nonetheless",
    "mixed", "both", "either", "neither", "borderline", "equivocal",
    "conflicting", "contradict", "contradictory", "inconsistent", "unclear", "ambiguous",
    "overlap", "overlapping", "balance", "tradeoff", "on the other hand",
    "leans", "lean", "vs", "versus",
]
CONFLICT_RE = re.compile(
    r"\b(" + "|".join(map(re.escape, [w for w in CONFLICT_WORDS if " " not in w])) + r")\b",
    re.IGNORECASE,
)
ON_OTHER_HAND_RE = re.compile(r"\bon the other hand\b", re.IGNORECASE)


def norm_label(x) -> str:
    if pd.isna(x):
        return ""
    return str(x).strip().lower()


def find_pred_cols(df: pd.DataFrame) -> list[str]:
    cols_lower = {c.lower(): c for c in df.columns}
    for prefix in ["prompt", "classify", "mc"]:
        cols = [cols_lower[f"{prefix}{i}"] for i in range(1, 6) if f"{prefix}{i}" in cols_lower]
        if len(cols) == 5:
            return cols
    raise ValueError("Need prompt1..prompt5 OR classify1..classify5 OR mc1..mc5 columns")


def find_expl_cols(df: pd.DataFrame) -> list[str]:
    cols_lower = {c.lower(): c for c in df.columns}
    for prefix in ["explain", "reasoning", "explanation"]:
        cols = [cols_lower[f"{prefix}{i}"] for i in range(1, 6) if f"{prefix}{i}" in cols_lower]
        if len(cols) == 5:
            return cols
    return []


def vote_stats(preds_5, positive: str = POSITIVE_LABEL):
    votes = [norm_label(x) for x in preds_5]
    p = sum(1 for v in votes if v == positive) / 5.0
    eps = 1e-12
    H = 0.0 if (p < eps or p > 1 - eps) else float(-(p * np.log(p) + (1 - p) * np.log(1 - p)))
    vr = 1.0 - max(p, 1.0 - p)
    maj = positive if p >= 0.5 else NEGATIVE_LABEL
    return p, H, vr, maj


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text.lower())


def hedging_rate(texts) -> float:
    joined = " ".join([t for t in texts if isinstance(t, str)])
    if not joined.strip():
        return np.nan
    tokens = _tokenize(joined)
    return len(HEDGE_RE.findall(joined)) / len(tokens) if tokens else np.nan


def conflict_rate(texts) -> float:
    joined = " ".join([t for t in texts if isinstance(t, str)])
    if not joined.strip():
        return np.nan
    tokens = _tokenize(joined)
    if not tokens:
        return np.nan
    count = len(CONFLICT_RE.findall(joined)) + len(ON_OTHER_HAND_RE.findall(joined))
    return count / len(tokens)


def semantic_entropy_from_sim(sim: np.ndarray, threshold: float) -> tuple[float, int]:
    """Greedy first-unvisited-anchor clustering on pairwise cosine similarity matrix."""
    n = sim.shape[0]
    visited = [False] * n
    clusters = []
    for i in range(n):
        if visited[i]:
            continue
        cluster = [i]
        visited[i] = True
        for j in range(i + 1, n):
            if not visited[j] and sim[i][j] >= threshold:
                cluster.append(j)
                visited[j] = True
        clusters.append(cluster)

    probs = [len(c) / n for c in clusters]
    entropy = float(-sum(p * np.log(p) for p in probs if p > 0))
    return entropy, len(clusters)


def compute_sim_matrices(df: pd.DataFrame) -> list[np.ndarray | None]:
    """Pre-compute pairwise cosine similarity matrices for all patients using all-mpnet-base-v2."""
    from sentence_transformers import util as st_util

    expl_cols = find_expl_cols(df)
    if not expl_cols:
        return [None] * len(df)

    model = _get_sbert_model()
    sims = []
    for _, row in df.iterrows():
        cleaned = [row[c] if isinstance(row[c], str) and row[c].strip() else "" for c in expl_cols]
        non_empty = [t for t in cleaned if t]
        if len(non_empty) < 2:
            sims.append(None)
            continue
        emb = model.encode(cleaned, convert_to_tensor=True, show_progress_bar=False)
        sims.append(st_util.cos_sim(emb, emb).cpu().numpy())
    return sims


def compute_per_patient(df: pd.DataFrame, label: str, sims: list[np.ndarray | None], threshold: float) -> pd.DataFrame:
    patient_col = next((c for c in df.columns if c.lower() == "patient"), None)
    if patient_col is None:
        raise ValueError(f"{label}: Missing 'Patient' column")

    actual_col = next((c for c in df.columns if c.lower() in ("actual stage", "actual_stage", "actual")), None)
    pred_cols = find_pred_cols(df)
    expl_cols = find_expl_cols(df)

    rows = []
    for idx, (_, row) in enumerate(df.iterrows()):
        pid = row[patient_col]
        preds = [row[c] for c in pred_cols]
        p_pos, ent, vr, maj = vote_stats(preds, positive=POSITIVE_LABEL)

        maj_correct = np.nan
        if actual_col is not None:
            maj_correct = 1 if norm_label(row[actual_col]) == norm_label(maj) else 0

        hedge = conflict = sem_ent = np.nan
        n_clusters = np.nan
        if expl_cols:
            texts = [row[c] for c in expl_cols]
            hedge = hedging_rate(texts)
            conflict = conflict_rate(texts)
            if sims[idx] is not None:
                sem_ent, n_clusters = semantic_entropy_from_sim(sims[idx], threshold)

        rows.append({
            "Patient": pid,
            f"{label}_p_late": p_pos,
            f"{label}_entropy": ent,
            f"{label}_variation_ratio": vr,
            f"{label}_majority": maj,
            f"{label}_majority_correct": maj_correct,
            f"{label}_hedging_rate": hedge,
            f"{label}_conflict_rate": conflict,
            f"{label}_semantic_entropy": sem_ent,
            f"{label}_semantic_clusters": n_clusters,
        })
    return pd.DataFrame(rows)


def run_condition(condition: str, diff_csv: Path, rep_csv: Path, threshold: float, out_dir: Path,
                  diff_sims: list[np.ndarray | None], rep_sims: list[np.ndarray | None]) -> pd.DataFrame:
    df_diff = pd.read_csv(diff_csv)
    df_rep = pd.read_csv(rep_csv)

    diff = compute_per_patient(df_diff, "diff", diff_sims, threshold)
    rep = compute_per_patient(df_rep, "repeat", rep_sims, threshold)
    merged = pd.merge(diff, rep, on="Patient", how="inner")

    # Verified mapping: diff (prompt1-5) = Aleatoric; repeat (classify1-5 / mc1-5) = Epistemic
    merged["aleatoric_entropy"] = merged["diff_entropy"]
    merged["aleatoric_VR"] = merged["diff_variation_ratio"]
    merged["epistemic_entropy"] = merged["repeat_entropy"]
    merged["epistemic_VR"] = merged["repeat_variation_ratio"]
    merged["semantic_threshold"] = threshold
    merged["embedding_model"] = MODEL_NAME

    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "uncertainty_metrics2.csv"
    merged.to_csv(out_csv, index=False)
    print(f"[{condition} | tau={threshold:.2f}] Saved -> {out_csv.relative_to(PKG_ROOT)}")
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute uncertainty metrics with per-condition semantic thresholds.")
    parser.add_argument("--context-threshold", type=float, default=0.90, help="Cosine similarity threshold for with-context (default: 0.90)")
    parser.add_argument("--no-context-threshold", type=float, default=0.90, help="Cosine similarity threshold for without-context (default: 0.90)")
    parser.add_argument("--sensitivity-thresholds", type=float, nargs="+", default=[0.75, 0.80, 0.85, 0.90, 0.95],
                        help="Common thresholds to evaluate across BOTH conditions")
    args = parser.parse_args()

    conditions = {
        "cancer_context": (
            ARCHIVED_DIR / "csvs_context" / "cancer_prompt.csv",
            ARCHIVED_DIR / "csvs_context" / "cancer_class.csv",
            args.context_threshold,
            OUT_ROOT / "uncertainty_cancer_context",
        ),
        "cancer_no_context": (
            ARCHIVED_DIR / "csvs_no_context" / "cancer_prompt.csv",
            ARCHIVED_DIR / "csvs_no_context" / "cancer_class.csv",
            args.no_context_threshold,
            OUT_ROOT / "uncertainty_cancer_no_context",
        ),
    }

    # Pre-compute embeddings once per condition for speed and exact consistency
    sim_cache: dict[str, tuple[list, list]] = {}
    for cond, (diff_csv, rep_csv, thr, out_dir) in conditions.items():
        df_diff = pd.read_csv(diff_csv)
        df_rep = pd.read_csv(rep_csv)
        diff_sims = compute_sim_matrices(df_diff)
        rep_sims = compute_sim_matrices(df_rep)
        sim_cache[cond] = (diff_sims, rep_sims)
        run_condition(cond, diff_csv, rep_csv, thr, out_dir, diff_sims, rep_sims)

    # Common-threshold sensitivity comparison across BOTH conditions
    sens_dir = OUT_ROOT / "sensitivity_common_threshold"
    sens_dir.mkdir(parents=True, exist_ok=True)
    sens_rows = []
    for thr in args.sensitivity_thresholds:
        for cond, (diff_csv, rep_csv, _, _) in conditions.items():
            diff_sims, rep_sims = sim_cache[cond]
            merged = run_condition(cond, diff_csv, rep_csv, thr, sens_dir / f"{cond}_tau_{thr:.2f}", diff_sims, rep_sims)
            merged_sorted = merged.sort_values("Patient", kind="mergesort").reset_index(drop=True)
            diff_err = 1 - merged_sorted["diff_majority_correct"].to_numpy(dtype=float)
            rep_err = 1 - merged_sorted["repeat_majority_correct"].to_numpy(dtype=float)
            diff_se = merged_sorted["diff_semantic_entropy"].to_numpy(dtype=float)
            rep_se = merged_sorted["repeat_semantic_entropy"].to_numpy(dtype=float)

            # Floor-based 80% coverage (50 of 63 patients); "n.d." if uncertainty is constant
            if len(np.unique(rep_se)) < 2:
                err_at_80: str | float = "n.d."
            else:
                order = np.argsort(rep_se, kind="mergesort")
                k_80 = math.floor(0.80 * len(rep_err))
                err_at_80 = round(float(np.mean(rep_err[order][:k_80]) * 100.0), 1)

            sens_rows.append({
                "threshold": thr,
                "condition": cond,
                "diff_mean_clusters": float(merged_sorted["diff_semantic_clusters"].mean()),
                "diff_mean_semantic_entropy": float(np.mean(diff_se)),
                "diff_semantic_auroc": float(roc_auc_score(diff_err, diff_se)),
                "repeat_mean_clusters": float(merged_sorted["repeat_semantic_clusters"].mean()),
                "repeat_mean_semantic_entropy": float(np.mean(rep_se)),
                "repeat_semantic_auroc": float(roc_auc_score(rep_err, rep_se)),
                "repeat_error_at_80_coverage": err_at_80,
            })

    sens_df = pd.DataFrame(sens_rows)
    sens_csv = sens_dir / "common_threshold_sensitivity.csv"
    sens_df.to_csv(sens_csv, index=False)
    print(f"\nSaved common-threshold sensitivity comparison -> {sens_csv.relative_to(PKG_ROOT)}")
    print(sens_df.to_string(index=False))


if __name__ == "__main__":
    main()
