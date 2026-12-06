"""
K-Nearest Neighbours (KNN) Patient Retrieval Script
===================================================

1. Load all reference patient records (`new_data/data/context_ready.csv`).
2. Exclude `Patient` ID and `patient_diagnosis` from the similarity calculation.
3. Standardise the 7 numerical features using `StandardScaler` fitted on the 146-patient reference pool.
4. Compute Euclidean distance between each test patient and all 146 reference patients.
5. Retrieve the K most similar reference patients and their confirmed diagnoses.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

FEATURE_COLS = [
    "age",
    "plasma_CA19_9",
    "creatinine",
    "LYVE1",
    "REG1B",
    "TFF1",
    "REG1A",
]
TARGET_COL = "patient_diagnosis"


def build_retriever(
    context_csv: str | Path,
    k: int = 5,
) -> tuple[pd.DataFrame, StandardScaler, NearestNeighbors]:
    """Load the 146-patient context pool, fit StandardScaler, and fit Euclidean KNN."""
    context_df = pd.read_csv(context_csv)

    scaler = StandardScaler()
    X_context_scaled = scaler.fit_transform(context_df[FEATURE_COLS])

    knn = NearestNeighbors(n_neighbors=k, metric="euclidean")
    knn.fit(X_context_scaled)
    return context_df, scaler, knn


def retrieve_neighbors(
    test_row: pd.Series,
    context_df: pd.DataFrame,
    scaler: StandardScaler,
    knn: NearestNeighbors,
) -> pd.DataFrame:
    """Return the K nearest reference patients and their Euclidean distances."""
    X_query = pd.DataFrame([test_row[FEATURE_COLS]], columns=FEATURE_COLS)
    X_query_scaled = scaler.transform(X_query)

    distances, indices = knn.kneighbors(X_query_scaled)
    neighbors = context_df.iloc[indices[0]].copy()
    neighbors.insert(0, "euclidean_distance", distances[0])
    return neighbors


def format_retrieved_context(neighbors: pd.DataFrame) -> str:
    """Format retrieved reference cases as a plain-text block for prompting."""
    lines = []
    for rank, (_, row) in enumerate(neighbors.iterrows(), start=1):
        diag_label = "1 (PDAC)" if int(row[TARGET_COL]) == 1 else "0 (Benign/Control)"
        lines.append(
            f"Reference Case {rank} (dist={row['euclidean_distance']:.3f}): "
            f"Age={row['age']}, Plasma CA19-9={row['plasma_CA19_9']}, "
            f"Creatinine={row['creatinine']}, LYVE1={row['LYVE1']}, "
            f"REG1B={row['REG1B']}, TFF1={row['TFF1']}, REG1A={row['REG1A']} "
            f"-> Diagnosis={diag_label}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Euclidean KNN patient retriever")
    parser.add_argument(
        "--context",
        default="data/context_ready.csv",
        help="Path to the 146-record reference pool CSV",
    )
    parser.add_argument(
        "--test",
        default="data/test_ready.csv",
        help="Path to the 63-record test set CSV",
    )
    parser.add_argument("--k", type=int, default=5, help="Number of neighbors to retrieve")
    parser.add_argument(
        "--patient-index",
        type=int,
        default=0,
        help="0-based row index in test CSV to inspect",
    )
    args = parser.parse_args()

    context_df, scaler, knn = build_retriever(args.context, k=args.k)
    test_df = pd.read_csv(args.test)

    row = test_df.iloc[args.patient_index]
    neighbors = retrieve_neighbors(row, context_df, scaler, knn)

    print(f"Test Patient ID: {int(row['Patient'])} (k={args.k}, pool={len(context_df)})")
    print(format_retrieved_context(neighbors))


if __name__ == "__main__":
    main()
