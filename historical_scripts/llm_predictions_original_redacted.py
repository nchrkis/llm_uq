import pandas as pd
import numpy as np
import json
import random
import time
from openai import AzureOpenAI

###############################################################
# ----------- A Z U R E   O P E N A I   S E T U P ------------
###############################################################



AZURE_OPENAI_ENDPOINT = "my_endpoint"
AZURE_OPENAI_KEY = "my_key"
AZURE_OPENAI_DEPLOYMENT = "gpt-5.2"
AZURE_OPENAI_API_VERSION = "2025-04-01-preview"

client = AzureOpenAI(
    azure_endpoint=AZURE_OPENAI_ENDPOINT,
    api_key=AZURE_OPENAI_KEY,
    api_version=AZURE_OPENAI_API_VERSION
)

# Sampling settings
N_MC_SAMPLES = 12
PERTURB_SAMPLES = 4

###############################################################
# --------------------  PROMPT  ------------------------------
###############################################################

def create_prompt(row):
    prompt = f"""You are a clinical assistant analyzing records of patients undergoing evaluation for pancreatic cancer. Your role is to assess whether each patient is likely to have pancreatic cancer based on biomarkers and clinical features.

You must assign:

1. **Cancer Status (0 = no cancer, 1 = cancer)**
2. **Confidence Score (0–100)**
3. **Reasoning for your decision**

Be decisive. Do NOT default to the safer-sounding label.
Use the full confidence range (0–100).

-----------------------------------------------------
PATIENT RECORD
-----------------------------------------------------
Patient ID: {row['Patient']}
Age: {row['age']}
Plasma CA19-9: {row['plasma_CA19_9']}
Creatinine: {row['creatinine']}
LYVE1: {row['LYVE1']}
REG1B: {row['REG1B']}
TFF1: {row['TFF1']}
REG1A: {row['REG1A']}

-----------------------------------------------------
TASK – CANCER STATUS CLASSIFICATION
-----------------------------------------------------
Choose one:
- "0" = No pancreatic cancer detected
- "1" = Pancreatic cancer likely present

-----------------------------------------------------
STRICT JSON RESPONSE ONLY
-----------------------------------------------------
{{
  "cancer_prediction": 0 or 1,
  "confidence": number 0–100,
  "reasoning": "brief explanation of the biomarker and clinical logic used"
}}
"""
    return prompt


def perturb_prompt(prompt):
    """ Shuffle only the PATIENT FEATURES section of the prompt. """
    lines = prompt.split("\n")
    start = None
    end = None
    for i, line in enumerate(lines):
        if "PATIENT FEATURES" in line:
            start = i + 1
        if start is not None and "TASK A" in line:
            end = i
            break
    # Safety fallback: if anything goes wrong, return original prompt
    if start is None or end is None or end <= start:
        return prompt
    feature_lines = [l for l in lines[start:end] if l.strip() != ""]
    random.shuffle(feature_lines)
    new_lines = lines[:start] + feature_lines + lines[end:]
    return "\n".join(new_lines)


###############################################################
# ------------------ LLM CALL (ROBUST) ------------------------
###############################################################

def placeholder_result(reason):
    """ Standard placeholder object returned when any error occurs. """
    return {
        "cancer_pred": "none",
        "cancer_conf": -1,
        "reasoning": reason
    }


def call_azure_llm(prompt):
    """Call Azure OpenAI safely with exception handling."""
    try:
        response = client.chat.completions.create(
            model=AZURE_OPENAI_DEPLOYMENT,
            temperature=0.7,
            response_format={"type": "json_object"},
            messages=[{"role": "user", "content": prompt}]
        )
    except Exception as e:
        print("[ERROR] Azure API failure:", e)
        return placeholder_result("placeholder – API error")

    # Try parse model response
    content = response.choices[0].message.content
    try:
        data = json.loads(content)
    except Exception:
        print("[WARN] JSON parse failed. Raw content:", content)
        return placeholder_result("placeholder – JSON parse error")

    # Extract safely with defaults
    try:
        return {
            "cancer_pred": data.get("cancer_prediction", "none"),
            "cancer_conf": float(data.get("confidence", -1)),
            "reasoning": data.get("reasoning", "")
        }
    except Exception:
        return placeholder_result("placeholder – malformed JSON fields")

def call_azure_llm_5(prompt):
    """Call Azure OpenAI safely with exception handling."""
    max_retries = 3
    for attempt in range(1, max_retries + 1):
        try:
            response = client.responses.create(
                model=AZURE_OPENAI_DEPLOYMENT,
                input=[
                    {
                        "role": "user",
                        "content": [{"type": "input_text", "text": prompt}],
                    }
                ],
            )
            break  # success
        except Exception as e:
            if attempt == max_retries:
                print("[ERROR] Azure API failure after retries:", e)
                return placeholder_result("placeholder – API error")
            print(f"[WARN] Azure API failure (attempt {attempt}/{max_retries}): {e}. Retrying in 5s...")
            time.sleep(5)

    # Try parse model response — find the message output dynamically
    content = None
    for item in response.output:
        if hasattr(item, 'content') and item.content:
            content = item.content[0].text
            break
    if content is None:
        print("[WARN] Could not find content in response output:", response.output)
        return placeholder_result("placeholder – no content in response")
    try:
        data = json.loads(content)
    except Exception:
        print("[WARN] JSON parse failed. Raw content:", content)
        return placeholder_result("placeholder – JSON parse error")

    # Extract safely with defaults
    try:
        return {
            "cancer_pred": data.get("cancer_prediction", "none"),
            "cancer_conf": float(data.get("confidence", -1)),
            "reasoning": data.get("reasoning", "")
        }
    except Exception:
        return placeholder_result("placeholder – malformed JSON fields")
###############################################################
# --------------------- MAIN PIPELINE -------------------------
###############################################################

def run_prediction_collection(csv_path, output_file="raw_llm_outputs.jsonl"):
    df = pd.read_csv(csv_path)

    with open(output_file, "w") as fout:

        for idx, row in df.iterrows():
            start_time = time.time()
            print(f"Processing patient {idx}...")

            prompt = create_prompt(row)

            # ---- MC SAMPLES ----
            for k in range(N_MC_SAMPLES):
                raw = call_azure_llm_5(prompt)

                # Rebuild dict with correct ordering
                result = {
                    "id": int(idx),
                    "type": "mc",
                    "cancer_pred": raw.get("cancer_pred"),
                    "cancer_conf": raw.get("cancer_conf"),
                    "reasoning": raw.get("reasoning"),
                }

                fout.write(json.dumps(result) + "\n")

            # ---- PERTURBATION SAMPLES ----
            for k in range(PERTURB_SAMPLES):
                p2 = perturb_prompt(prompt)
                raw = call_azure_llm_5(p2)

                result = {
                    "id": int(idx),
                    "type": "perturb",
                    "cancer_pred": raw.get("cancer_pred"),
                    "cancer_conf": raw.get("cancer_conf"),
                    "reasoning": raw.get("reasoning"),
                }

                fout.write(json.dumps(result) + "\n")
            print(f"  → Done in {time.time() - start_time:.1f} sec.")
            start_time = time.time()

    print(f"[OK] Saved → {output_file}")



###############################################################
# ---------------------- ENTRYPOINT ---------------------------
###############################################################

if __name__ == "__main__":
    run_prediction_collection("data/data_predict.csv","gpt5_predictions.jsonl")
