"""
Check the retrieval-pool / test-set split against the paper (Tables 2 and 3).

Checks: record and class counts (146 = 93 PDAC + 53 non-PDAC; 63 = 41 + 22),
no missing values, no record in both partitions, the means and standard
deviations of Table 3 (one decimal place), and that every record of both
partitions is one of the 209 complete-case records of the source dataset,
in the partition given by data/split_identifiers.csv.

Run from the repository root:  python scripts/check_split.py
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data"
F = ["age", "plasma_CA19_9", "creatinine", "LYVE1", "REG1B", "TFF1", "REG1A"]
TABLE3 = {  # mean, SD (sample SD) as printed in Table 3
    "pool": {"age": (60.4, 12.6), "plasma_CA19_9": (940.7, 2423.6), "creatinine": (0.9, 0.6), "LYVE1": (4.3, 3.5),
             "REG1B": (137.2, 184.2), "TFF1": (821.5, 991.7), "REG1A": (896.7, 1644.9)},
    "test": {"age": (61.3, 12.8), "plasma_CA19_9": (1095.9, 4172.5), "creatinine": (1.2, 0.8), "LYVE1": (5.1, 3.9),
             "REG1B": (134.3, 176.9), "TFF1": (957.5, 899.4), "REG1A": (710.4, 1204.2)},
}
ok = True


def report(cond, msg):
    global ok
    ok &= bool(cond)
    print(("PASS  " if cond else "FAIL  ") + msg)


pool = pd.read_csv(D / "context_ready.csv")
test = pd.read_csv(D / "test_ready.csv").merge(pd.read_csv(D / "actual.csv"), on="Patient")
for name, df, n, n1 in [("pool", pool, 146, 93), ("test", test, 63, 41)]:
    report(len(df) == n and int(df["patient_diagnosis"].sum()) == n1,
           f"{name}: {len(df)} records, {int(df['patient_diagnosis'].sum())} PDAC (expected {n}, {n1})")
    report(not df[F].isna().any().any(), f"{name}: no missing values in the seven input variables")
    for v, (m, s) in TABLE3[name].items():
        report(round(df[v].mean(), 1) == m and round(df[v].std(ddof=1), 1) == s,
               f"{name}: {v} mean/SD {df[v].mean():.1f}/{df[v].std(ddof=1):.1f} (Table 3: {m}/{s})")

key = lambda df: set(map(tuple, df[F].round(4).to_numpy()))
report(not (key(pool) & key(test)), "no record appears in both the retrieval pool and the test set")

cohort = pd.read_csv(D / "complete_case_cohort_209.csv")
ids = pd.read_csv(D / "split_identifiers.csv").merge(cohort[["sample_id"] + F], on="sample_id")
report(len(cohort) == 209 and int(cohort["PDAC"].sum()) == 134, "complete-case cohort: 209 records, 134 PDAC (Table 2)")
for part, df in [("pool", pool), ("test", test)]:
    report(key(ids[ids["partition"] == {"pool": "retrieval_pool"}.get(part, part)]) == key(df),
           f"{part}: records equal the '{part}' rows of split_identifiers.csv (source sample IDs)")
print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
