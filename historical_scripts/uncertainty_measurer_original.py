"""
Uncertainty Measurer
====================

Computes per-patient uncertainty metrics from two CSV experiments:
  - "different prompts" CSV  → aleatoric uncertainty  (input-noise variability)
  - "repeat runs" CSV        → epistemic uncertainty  (model stochasticity)

Optionally computes:
  - Semantic uncertainty via sentence-transformer embeddings (if explanation
    columns are present and sentence-transformers is installed)
  - Hedging rate and conflict-language rate as supplementary linguistic features

Edit the SIMPLE VARIABLES section and run.
"""

import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------
# SIMPLE VARIABLES (EDIT THESE)
# -----------------------------

fi = "csvs_context"

mode = "cancer"

different_prompts_csv = f"{fi}/{mode}_prompt.csv"
repeat_runs_csv = f"{fi}/{mode}_class.csv"

out_dir = f"""output_uncertainties_{'cancer' if 'cancer' in different_prompts_csv else 'surv'}_{'context' if 'csvs_context/' in different_prompts_csv else 'no_context'}"""
out_csv = os.path.join(out_dir, "uncertainty_metrics2.csv")
values = "1" if "cancer" in different_prompts_csv else "long"
values2 = "0" if "cancer" in different_prompts_csv else "short"

plot_fmt = "png"

use_semantic_entropy = True   # needs sentence-transformers + torch
SEMANTIC_THRESHOLD = 0.9     # cosine-similarity threshold for clustering normally 75


# -----------------------------
# SENTENCE-TRANSFORMER SETUP
# -----------------------------
_sbert_model = None

def _get_sbert_model():
    """Lazy-load the sentence-transformer model (once)."""
    global _sbert_model
    if _sbert_model is not None:
        return _sbert_model
    try:
        from sentence_transformers import SentenceTransformer
        _sbert_model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")
        return _sbert_model
    except Exception as e:
        print(f"[WARN] Could not load sentence-transformers model: {e}")
        return None


# -----------------------------
# LEXICONS / REGEX
# -----------------------------
HEDGE_WORDS = [
    "might","may","could","possibly","perhaps","unclear","uncertain","uncertainty","likely",
    "suggests","suggest","borderline","approx","approximately","potential","seems","appear","appears",
    "cannot","can't","hard","difficult","ambiguous","mixed","inconclusive","lean","leans"
]
HEDGE_RE = re.compile(r"\b(" + "|".join(map(re.escape, HEDGE_WORDS)) + r")\b", re.IGNORECASE)

CONFLICT_WORDS = [
    "but", "however", "although", "though", "yet", "nevertheless", "nonetheless",
    "mixed", "both", "either", "neither", "borderline", "equivocal",
    "conflicting", "contradict", "contradictory", "inconsistent", "unclear", "ambiguous",
    "overlap", "overlapping", "balance", "tradeoff", "on the other hand",
    "leans", "lean", "vs", "versus"
]
CONFLICT_RE = re.compile(r"\b(" + "|".join(map(re.escape, [w for w in CONFLICT_WORDS if " " not in w])) + r")\b",
                         re.IGNORECASE)
ON_OTHER_HAND_RE = re.compile(r"\bon the other hand\b", re.IGNORECASE)


def norm_stage(x):
    if pd.isna(x):
        return ""
    return str(x).strip().lower()


def find_pred_cols(df):
    cols_lower = {c.lower(): c for c in df.columns}
    for prefix in ["prompt", "classify", "mc"]:
        cols = []
        for i in range(1, 6):
            if f"{prefix}{i}" in cols_lower:
                cols.append(cols_lower[f"{prefix}{i}"])
        if len(cols) == 5:
            return cols
    raise ValueError("Need prompt1..prompt5 OR classify1..classify5 OR mc1..mc5 columns")


def find_expl_cols(df):
    cols_lower = {c.lower(): c for c in df.columns}
    e1, e2, e3 = [], [], []
    for i in range(1, 6):
        if f"explain{i}" in cols_lower:
            e1.append(cols_lower[f"explain{i}"])
        if f"reasoning{i}" in cols_lower:
            e2.append(cols_lower[f"reasoning{i}"])
        if f"explanation{i}" in cols_lower:
            e3.append(cols_lower[f"explanation{i}"])
    if len(e1) == 5:
        return e1
    if len(e2) == 5:
        return e2
    if len(e3) == 5:
        return e3
    return []


def vote_stats(preds_5, positive=values):
    votes = [norm_stage(x) for x in preds_5]
    p = sum(1 for v in votes if v == positive) / 5.0

    eps = 1e-12
    if p < eps or p > 1 - eps:
        H = 0.0
    else:
        H = float(-(p*np.log(p) + (1-p)*np.log(1-p)))

    vr = 1.0 - max(p, 1.0 - p)
    maj = positive if p >= 0.5 else (values2 if positive == values else values)
    return p, H, vr, maj


def _tokenize(text: str):
    return re.findall(r"\b\w+\b", text.lower())


def hedging_rate(texts):
    """Linguistic feature: fraction of tokens that are hedge words."""
    joined = " ".join([t for t in texts if isinstance(t, str)])
    if not joined.strip():
        return np.nan
    tokens = _tokenize(joined)
    if not tokens:
        return np.nan
    hedge_count = len(HEDGE_RE.findall(joined))
    return hedge_count / len(tokens)


def conflict_rate(texts):
    """Linguistic feature: fraction of tokens that are conflict/borderline cues."""
    joined = " ".join([t for t in texts if isinstance(t, str)])
    if not joined.strip():
        return np.nan
    tokens = _tokenize(joined)
    if not tokens:
        return np.nan

    count = len(CONFLICT_RE.findall(joined))
    count += len(ON_OTHER_HAND_RE.findall(joined))
    return count / len(tokens)


# -------------------------------------------------
# SEMANTIC UNCERTAINTY (embedding-based)
# -------------------------------------------------
def semantic_entropy_from_texts(texts, threshold=SEMANTIC_THRESHOLD):
    """
    Compute semantic entropy from a list of reasoning texts.

    1. Encode each text with a sentence-transformer model.
    2. Cluster texts by pairwise cosine similarity >= threshold.
    3. Compute Shannon entropy over cluster-size proportions.

    Returns NaN if fewer than 2 non-empty texts or model unavailable.
    """
    if not use_semantic_entropy:
        return np.nan

    model = _get_sbert_model()
    if model is None:
        return np.nan

    from sentence_transformers import util as st_util

    cleaned = [t if isinstance(t, str) and t.strip() else "" for t in texts]
    non_empty = [t for t in cleaned if t]
    if len(non_empty) < 2:
        return np.nan

    try:
        emb = model.encode(cleaned, convert_to_tensor=True)
        sim = st_util.cos_sim(emb, emb).cpu().numpy()

        n = len(cleaned)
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
        entropy = -sum(p * np.log(p) for p in probs if p > 0)
        return float(entropy)

    except Exception:
        return np.nan


def compute_per_patient(df, label):
    patient_col = next((c for c in df.columns if c.lower() == "patient"), None)
    if patient_col is None:
        raise ValueError(f"{label}: Missing 'Patient' column")

    actual_col = None
    for c in df.columns:
        if c.lower() in ("actual stage", "actual_stage", "actual"):
            actual_col = c
            break

    pred_cols = find_pred_cols(df)
    expl_cols = find_expl_cols(df)

    rows = []
    for _, row in df.iterrows():
        pid = row[patient_col]
        preds = [row[c] for c in pred_cols]
        p_late, ent, vr, maj = vote_stats(preds, positive=values)

        maj_correct = np.nan
        if actual_col is not None:
            maj_correct = 1 if norm_stage(row[actual_col]) == norm_stage(maj) else 0

        hedge = np.nan
        conflict = np.nan
        sem_ent = np.nan
        if expl_cols:
            texts = [row[c] for c in expl_cols]
            hedge = hedging_rate(texts)
            conflict = conflict_rate(texts)
            sem_ent = semantic_entropy_from_texts(texts)

        rows.append({
            "Patient": pid,
            f"{label}_p_late": p_late,
            f"{label}_entropy": ent,
            f"{label}_variation_ratio": vr,
            f"{label}_majority": maj,
            f"{label}_majority_correct": maj_correct,
            f"{label}_hedging_rate": hedge,
            f"{label}_conflict_rate": conflict,
            f"{label}_semantic_entropy": sem_ent,
        })

    return pd.DataFrame(rows)


# -----------------------------
# PLOTTING HELPERS
# -----------------------------
def savefig(path):
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def plot_hist_two(a, b, title, xlabel, outpath):
    plt.figure()
    plt.hist(a[~np.isnan(a)], bins=10, alpha=0.7, label="different prompts (aleatoric)")
    plt.hist(b[~np.isnan(b)], bins=10, alpha=0.7, label="repeat runs (epistemic)")
    plt.xlabel(xlabel)
    plt.ylabel("Count")
    plt.title(title)
    plt.legend()
    savefig(outpath)


def plot_uncertainty_vs_correctness(x, correct, title, xlabel, outpath):
    if np.all(np.isnan(correct)):
        return
    mask = ~np.isnan(x) & ~np.isnan(correct)
    x = x[mask]
    y = correct[mask]
    if len(x) == 0:
        return

    rng = np.random.default_rng(0)
    yj = y + (rng.random(len(y)) - 0.5) * 0.08

    plt.figure()
    plt.scatter(x, yj)
    plt.yticks([0, 1], ["Wrong", "Correct"])
    plt.xlabel(xlabel)
    plt.title(title)
    savefig(outpath)


# -----------------------------
# MAIN
# -----------------------------
os.makedirs(out_dir, exist_ok=True)

df_diff = pd.read_csv(different_prompts_csv)
df_rep = pd.read_csv(repeat_runs_csv)

diff = compute_per_patient(df_diff, "diff")
rep = compute_per_patient(df_rep, "repeat")
merged = pd.merge(diff, rep, on="Patient", how="inner")

# -------------------------------------------------------
# CORRECTLY LABELLED UNCERTAINTY PROXIES
# -------------------------------------------------------
# Aleatoric = variability from different input prompts (input noise)
merged["aleatoric_entropy"] = merged["diff_entropy"]
merged["aleatoric_VR"] = merged["diff_variation_ratio"]

# Epistemic = variability from repeated same-prompt runs (model stochasticity)
merged["epistemic_entropy"] = merged["repeat_entropy"]
merged["epistemic_VR"] = merged["repeat_variation_ratio"]

# Semantic = embedding-based semantic entropy of reasoning texts
# (NaN when explanation columns are absent)
merged["diff_semantic_entropy"] = merged["diff_semantic_entropy"]
merged["repeat_semantic_entropy"] = merged["repeat_semantic_entropy"]

merged.to_csv(out_csv, index=False)
print(merged)
print("Saved uncertainty table:", out_csv)

# -----------------------------
# PLOTS (SAVED TO out_dir)
# -----------------------------
# Entropy comparison: aleatoric vs epistemic
plot_hist_two(
    merged["aleatoric_entropy"].to_numpy(),
    merged["epistemic_entropy"].to_numpy(),
    title="Entropy: Aleatoric (Diff Prompts) vs Epistemic (Repeat Runs)",
    xlabel="Binary entropy",
    outpath=os.path.join(out_dir, f"entropy_aleatoric_vs_epistemic.{plot_fmt}")
)

# Variation ratio comparison
plot_hist_two(
    merged["aleatoric_VR"].to_numpy(),
    merged["epistemic_VR"].to_numpy(),
    title="Variation Ratio: Aleatoric vs Epistemic",
    xlabel="Variation ratio",
    outpath=os.path.join(out_dir, f"VR_aleatoric_vs_epistemic.{plot_fmt}")
)

# Conflict rate distributions (linguistic feature)
if not np.all(np.isnan(merged["diff_conflict_rate"].to_numpy())):
    plot_hist_two(
        merged["diff_conflict_rate"].to_numpy(),
        merged["repeat_conflict_rate"].to_numpy(),
        title="Conflict Language Rate (Diff Prompts vs Repeat Runs)",
        xlabel="Conflict cue rate (count per token)",
        outpath=os.path.join(out_dir, f"conflict_rate_hist.{plot_fmt}")
    )

# Hedging rate distributions (linguistic feature)
if not np.all(np.isnan(merged["diff_hedging_rate"].to_numpy())):
    plot_hist_two(
        merged["diff_hedging_rate"].to_numpy(),
        merged["repeat_hedging_rate"].to_numpy(),
        title="Hedging Rate (Diff Prompts vs Repeat Runs)",
        xlabel="Hedge-word rate (fraction of tokens)",
        outpath=os.path.join(out_dir, f"hedging_hist.{plot_fmt}")
    )

# Semantic entropy distributions (if available)
if not np.all(np.isnan(merged["diff_semantic_entropy"].to_numpy())):
    plot_hist_two(
        merged["diff_semantic_entropy"].to_numpy(),
        merged["repeat_semantic_entropy"].to_numpy(),
        title="Semantic Entropy (Embedding-Based)",
        xlabel="Semantic entropy (nats)",
        outpath=os.path.join(out_dir, f"semantic_entropy_hist.{plot_fmt}")
    )

# Epistemic entropy vs correctness
plot_uncertainty_vs_correctness(
    merged["epistemic_entropy"].to_numpy(),
    merged["repeat_majority_correct"].to_numpy(),
    title="Epistemic Entropy vs Majority Correctness (Repeat Runs)",
    xlabel="Epistemic entropy",
    outpath=os.path.join(out_dir, f"epistemic_entropy_vs_correct.{plot_fmt}")
)

# Aleatoric entropy vs correctness
plot_uncertainty_vs_correctness(
    merged["aleatoric_entropy"].to_numpy(),
    merged["diff_majority_correct"].to_numpy(),
    title="Aleatoric Entropy vs Majority Correctness (Diff Prompts)",
    xlabel="Aleatoric entropy",
    outpath=os.path.join(out_dir, f"aleatoric_entropy_vs_correct.{plot_fmt}")
)

print("Saved plots in:", out_dir)

# -----------------------------
# QUICK DEMO on your 3 examples
# -----------------------------
examples = [
    "Moderate late-stage clinical pattern (symptoms + risk factors) but survival drivers (treatment type, age, activity, metabolic profile) align strongly with >12-month survivors.",
    "Very strong Stage III/IV-like signal (jaundice, pain, weight loss, risk clustering). Survival sits near the median but leans toward ≤12 months.",
    "Late-stage symptom pattern with limited protective survival factors, pushing outcome below the cohort median."
]

for i, t in enumerate(examples, start=1):
    hr = hedging_rate([t])
    cr = conflict_rate([t])
    se = semantic_entropy_from_texts([t])  # single text -> NaN (need >=2)
    safe_text = t.encode("ascii", errors="replace").decode("ascii")
    print(f"Example {i}: hedging_rate={hr:.4f}, conflict_rate={cr:.4f}, semantic_entropy={se} | '{safe_text}'")
