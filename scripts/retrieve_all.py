"""
Write the five retrieved reference records for every test patient.

Uses the retriever of scripts/retrieval_script.py (StandardScaler fitted on the
146-record pool, Euclidean distance, k = 5) and writes
recomputed_outputs/retrieved_cases.csv (63 x 5 = 315 rows), with the line that
was inserted into the prompt for each retrieved record (Appendix A.6).

Run from the repository root:  python scripts/retrieve_all.py
"""
from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import retrieval_script as rs  # noqa: E402

F = ["age", "plasma_CA19_9", "creatinine", "LYVE1", "REG1B", "TFF1", "REG1A"]


def main() -> None:
    pool = pd.read_csv(ROOT / "data" / "context_ready.csv")
    test = pd.read_csv(ROOT / "data" / "test_ready.csv")
    scaler = rs.StandardScaler().fit(pool[F])
    nn = rs.NearestNeighbors(n_neighbors=5, metric="euclidean").fit(scaler.transform(pool[F]))
    dist, idx = nn.kneighbors(scaler.transform(test[F]))
    rows = []
    for t, (ds, ix) in enumerate(zip(dist, idx)):
        for rank, (d, j) in enumerate(zip(ds, ix), start=1):
            r = pool.iloc[j]
            dx = "1 (PDAC)" if int(r["patient_diagnosis"]) == 1 else "0 (Benign/Control)"
            line = (f"Reference Case {rank} (dist={d:.3f}): Age={r['age']}, Plasma CA19-9={r['plasma_CA19_9']}, "
                    f"Creatinine={r['creatinine']}, LYVE1={r['LYVE1']}, REG1B={r['REG1B']}, TFF1={r['TFF1']}, "
                    f"REG1A={r['REG1A']} -> Diagnosis={dx}")
            rows.append({"test_patient": int(test.iloc[t]["Patient"]), "rank": rank, "pool_row": int(j),
                         "distance": round(float(d), 6), **{v: r[v] for v in F},
                         "pool_diagnosis": int(r["patient_diagnosis"]), "prompt_line": line})
    out = ROOT / "recomputed_outputs" / "retrieved_cases.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Saved {len(rows)} rows -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
