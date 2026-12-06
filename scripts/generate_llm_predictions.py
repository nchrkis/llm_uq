"""
NOTE ADDED FOR THE PUBLIC REPOSITORY: this reconstruction was NOT used to produce the
archived outputs. Its settings (temperature 0.5, top-p 1.0, seed 42) are reuse defaults,
not the settings of the archived runs; see README, section "What is and is not archived".

UPDATED LLM Prediction Generation Script (NOT an Unchanged Historical Script)
=============================================================================

IMPORTANT PROVENANCE NOTICE:
This is an updated, reproducible implementation authored for the revision
package—NOT an unchanged copy of the historical script used during the
original archived runs (the redacted original no-context script is preserved
separately in `historical_scripts/llm_predictions_original_redacted.py`).

Verified experimental filename mapping (consistent with `uncertainty_measurer.py`,
`figures_uncertainty.py`, and `auroc.py`):
  - Fixed prompt / repeated stochastic runs (Epistemic / Repeat):
      5 repeats of `prompt_1` (unshuffled) -> `classify1.csv` .. `classify5.csv`
  - Varied / different prompt runs (Aleatoric / Diff):
      `prompt_1` .. `prompt_5` with biomarker-order shuffling (seed=42) ->
      `prompt1.csv` .. `prompt5.csv`

Run from the repository root. Does NOT execute API calls
when run directly as `__main__`.
"""

from __future__ import annotations

import csv
import io
import json
import os
import random
import sys
import time
from pathlib import Path

import pandas as pd
from openai import AzureOpenAI

SCRIPT_DIR = Path(__file__).resolve().parent
PKG_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from retrieval_script import build_retriever, format_retrieved_context, retrieve_neighbors

###############################################################
# ----------- A Z U R E   O P E N A I   S E T U P ------------
###############################################################

AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT", "YOUR_AZURE_ENDPOINT")
AZURE_OPENAI_KEY = os.getenv("AZURE_OPENAI_KEY", "YOUR_AZURE_API_KEY")
AZURE_OPENAI_DEPLOYMENT = "gpt-5.2"
AZURE_OPENAI_API_VERSION = "2025-04-01-preview"

TEMPERATURE = 0.5
TOP_P = 1.0
N_FIXED_RUNS = 5
RANDOM_SEED = 42
K_NEIGHBORS = 5

TEMPLATES_PATH = SCRIPT_DIR / "prompt_templates.json"
CONTEXT_CSV = PKG_ROOT / "data" / "context_ready.csv"
TEST_CSV = PKG_ROOT / "data" / "test_ready.csv"


def load_prompt_templates(path: Path = TEMPLATES_PATH) -> dict:
    """Load prompt templates and context block template from external JSON."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def format_patient_record(row: pd.Series, shuffle: bool = False, rng: random.Random | None = None) -> str:
    """Format a patient's key-value fields, optionally shuffling biomarker order."""
    biomarker_lines = [
        f"Age: {row['age']}",
        f"Plasma CA19-9: {row['plasma_CA19_9']}",
        f"Creatinine: {row['creatinine']}",
        f"LYVE1: {row['LYVE1']}",
        f"REG1B: {row['REG1B']}",
        f"TFF1: {row['TFF1']}",
        f"REG1A: {row['REG1A']}",
    ]
    if shuffle:
        shuffler = rng if rng is not None else random.Random(RANDOM_SEED)
        shuffler.shuffle(biomarker_lines)

    return "\n".join([f"Patient ID: {int(row['Patient'])}"] + biomarker_lines)


def build_prompt(
    row: pd.Series,
    prompt_key: str,
    templates: dict,
    closest_patients: list[str] | None = None,
    shuffle_biomarkers: bool = False,
    rng: random.Random | None = None,
) -> str:
    """Render one prompt from external templates with optional retrieved context."""
    patient_record = format_patient_record(row, shuffle=shuffle_biomarkers, rng=rng)
    if closest_patients:
        context_block = templates["context_block_template"].format(
            closest_patient_1=closest_patients[0],
            closest_patient_2=closest_patients[1],
            closest_patient_3=closest_patients[2],
            closest_patient_4=closest_patients[3],
            closest_patient_5=closest_patients[4],
        )
    else:
        context_block = ""

    return templates["prompts"][prompt_key].format(
        context_block=context_block,
        patient_record=patient_record,
    )


def parse_csv_response(raw_text: str, patient_id: int) -> dict:
    """Parse a single-row CSV LLM response into structured fields."""
    lines = [ln.strip() for ln in raw_text.strip().splitlines() if ln.strip() and not ln.strip().startswith("```")]
    data_lines = [ln for ln in lines if not ln.lower().startswith("patient_id,")]
    if not data_lines:
        return {"Patient": patient_id, "cancer_prediction": -1, "confidence": -1, "reasoning": "parse error"}

    reader = csv.reader(io.StringIO(data_lines[0]))
    row = next(reader, None)
    if not row or len(row) < 4:
        return {"Patient": patient_id, "cancer_prediction": -1, "confidence": -1, "reasoning": "malformed CSV"}

    return {
        "Patient": patient_id,
        "cancer_prediction": int(row[1].strip()),
        "confidence": int(float(row[2].strip())),
        "reasoning": ",".join(row[3:]).strip(),
    }


def call_azure_llm(client: AzureOpenAI, prompt: str, patient_id: int) -> dict:
    """Call Azure OpenAI chat completions API and parse CSV output."""
    max_retries = 3
    for attempt in range(1, max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=AZURE_OPENAI_DEPLOYMENT,
                temperature=TEMPERATURE,
                top_p=TOP_P,
                messages=[{"role": "user", "content": prompt}],
            )
            content = response.choices[0].message.content or ""
            return parse_csv_response(content, patient_id)
        except Exception as e:
            if attempt == max_retries:
                return {"Patient": patient_id, "cancer_prediction": -1, "confidence": -1, "reasoning": f"API error: {e}"}
            time.sleep(5)


def run_experiment(use_context: bool = True, out_dir: str | Path = "outputs") -> None:
    """
    Run fixed and varied prompt evaluations using the verified filename mapping:
      - Fixed / Repeat stochastic runs (prompt_1 x 5, unshuffled) -> classify1..5.csv
      - Varied / Different prompt runs (prompt_1..5, seed=42)     -> prompt1..5.csv
    """
    client = AzureOpenAI(
        azure_endpoint=AZURE_OPENAI_ENDPOINT,
        api_key=AZURE_OPENAI_KEY,
        api_version=AZURE_OPENAI_API_VERSION,
    )
    templates = load_prompt_templates()
    test_df = pd.read_csv(TEST_CSV)

    context_df = scaler = knn = None
    if use_context:
        context_df, scaler, knn = build_retriever(CONTEXT_CSV, k=K_NEIGHBORS)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Pre-compute retrieved context per patient (shared across all 10 runs)
    retrieved_map: dict[int, list[str] | None] = {}
    for _, row in test_df.iterrows():
        pid = int(row["Patient"])
        if use_context and context_df is not None and scaler is not None and knn is not None:
            neighbors = retrieve_neighbors(row, context_df, scaler, knn)
            retrieved_map[pid] = format_retrieved_context(neighbors).splitlines()
        else:
            retrieved_map[pid] = None

    # 1. Fixed / Repeat prompt regime: 5 stochastic runs of prompt_1 -> classify1..5.csv
    for run_idx in range(1, N_FIXED_RUNS + 1):
        rows_out = []
        for _, row in test_df.iterrows():
            pid = int(row["Patient"])
            prompt = build_prompt(row, "prompt_1", templates, retrieved_map[pid], shuffle_biomarkers=False)
            rows_out.append(call_azure_llm(client, prompt, pid))
        pd.DataFrame(rows_out).to_csv(out_path / f"classify{run_idx}.csv", index=False)

    # 2. Varied / Different prompt regime: prompts 1-5 with seed-42 shuffling -> prompt1..5.csv
    rng = random.Random(RANDOM_SEED)
    for run_idx in range(1, 6):
        prompt_key = f"prompt_{run_idx}"
        rows_out = []
        for _, row in test_df.iterrows():
            pid = int(row["Patient"])
            prompt = build_prompt(
                row,
                prompt_key,
                templates,
                retrieved_map[pid],
                shuffle_biomarkers=(run_idx > 1),
                rng=rng,
            )
            rows_out.append(call_azure_llm(client, prompt, pid))
        pd.DataFrame(rows_out).to_csv(out_path / f"prompt{run_idx}.csv", index=False)


if __name__ == "__main__":
    print(
        "Updated generation script configured for offline inspection. "
        "Fixed/Repeat -> classify1..5.csv; Varied/Diff -> prompt1..5.csv. "
        "Call run_experiment(use_context=True/False) with valid Azure credentials to run."
    )
