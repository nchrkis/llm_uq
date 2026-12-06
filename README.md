# llm_uq: code and archived outputs for the AIIM paper on an uncertainty-aware LLM reliability layer

This repository accompanies

> P. Tirchas, N. Christakis, D. Drikakis. *Uncertainty-Aware Reliability Layer for Retrieval-Augmented LLM Clinical Decision Support in Pancreatic Cancer Biomarker Triage.* Artificial Intelligence in Medicine (manuscript AIIM-D-26-01836R1).

It contains the data split, the retrieval code, the archived model outputs and the scripts that recompute every reported uncertainty, calibration, error-detection and deferral result **from the archived outputs, without any call to a language model**. Table and figure numbers refer to the revised manuscript.

## 1. Quick start

```bash
pip install -r requirements.txt
python scripts/check_split.py                 # Tables 2 and 3: split, class counts, means and SDs
python scripts/retrieve_all.py                # Section 3.4: the five retrieved records of every test patient
python scripts/figures_uncertainty.py         # Tables 5 to 8 and Figure 7: per-run metrics and confusion counts
python scripts/plot_paper_figures.py          # Figures 4 to 6
python scripts/uncertainty_measurer.py        # Tables 9, 10 and 12 (needs sentence-transformers; downloads all-mpnet-base-v2 once)
python scripts/table_maker.py                 # Tables 9 and 10: mean uncertainty values
python scripts/auroc.py                       # Table 11 and Figure 13
python scripts/calculate_coverage_table.py    # coverage values with ties in patient-number order
python scripts/coverage_tie_average.py        # Tables 12 (error column) and 13, and Figure 12: tie-averaged deferral results
python scripts/calibration.py                 # Figure 14: reliability diagrams, ECE and Brier score
```

Run every command from the repository root. Only `uncertainty_measurer.py` needs `sentence-transformers` and `torch`; all other scripts need only `pandas`, `numpy`, `scikit-learn`, `matplotlib` and `openpyxl`. The outputs of `uncertainty_measurer.py` are already included in `recomputed_outputs/`, so the later scripts also run without it.

## 2. Contents

| Path | Content |
|---|---|
| `data/context_ready.csv` | Retrieval pool: 146 records (93 PDAC, 53 non-PDAC), seven input variables and diagnosis. Original file used for retrieval. |
| `data/test_ready.csv`, `data/actual.csv` | Held-out test set: 63 patients (41 PDAC, 22 non-PDAC) and their diagnoses. Original files. |
| `data/complete_case_cohort_209.csv` | The 209 complete-case records of the source dataset (Table 2), with source sample IDs. |
| `data/split_identifiers.csv` | Source sample ID and partition (retrieval pool or test) of each of the 209 records. |
| `prompts/prompt1.txt` to `prompt5.txt`, `retrieval_block.txt` | The five templates and the retrieval block used in the runs with retrieval (Appendix A). |
| `prompts/no_retrieval_prompt_historical.txt` | The single template of the archived generation script for the runs without retrieval (Appendix A.7; see Section 5). |
| `archived_inputs/csvs_context/`, `csvs_no_context/` | Archived predictions and rationales. `cancer_prompt.csv` (`prompt1` to `prompt5`): varied-prompt regime ("Diff.", aleatoric). `cancer_class.csv` (`classify1` to `classify5`, or `mc1` to `mc5`): fixed-prompt repeat runs ("Repeat", epistemic). These files are the source of Tables 5 to 13. |
| `archived_inputs/workbooks/` | The two archived Excel workbooks, which also hold the confidence scores used for Figure 14 (see Section 6). |
| `archived_inputs/historical_uncertainty_metrics/` | Per-patient uncertainty scores as archived after the original analysis. |
| `historical_scripts/` | The original generation script for the runs without retrieval (credentials removed) and the original uncertainty script, kept unchanged for provenance. |
| `scripts/` | The scripts listed in Section 1, plus `retrieval_script.py` (single-patient retrieval) and `generate_llm_predictions.py` (a reconstruction for reuse; see Section 5). |
| `recomputed_outputs/` | All outputs written by the scripts, so that every reported value can be checked without running anything. |
| `LICENCE` | GNU General Public Licence v3.0 (code). |

The output of Prompt 1 is also the first stochastic repeat (`prompt1` equals `classify1`/`mc1` for every patient), so each patient has nine distinct outputs per retrieval condition.

## 3. Semantic uncertainty

- **Embedding model:** `sentence-transformers/all-mpnet-base-v2`, run locally; no rationale text is sent to an external service.
- **Clustering:** greedy anchor-based grouping. The first unassigned rationale (in run order) becomes an anchor, and every later unassigned rationale with cosine similarity to the anchor of at least τ joins its cluster. Semantic entropy uses natural logarithms.
- **Threshold:** τ = 0.90 for both retrieval conditions. The archived per-patient scores of both conditions correspond to τ = 0.90; `uncertainty_measurer.py` at τ = 0.90 reproduces them exactly (`recomputed_outputs/uncertainty_cancer_*`).
- **Threshold history.** In the previous version of the manuscript, the semantic values with retrieval (mean repeat entropy 0.196, AUROC 0.638) came from an earlier run at τ = 0.75. The values without retrieval (0.148, AUROC 0.640) came from τ = 0.90. Both appear as rows of `recomputed_outputs/sensitivity_common_threshold/common_threshold_sensitivity.csv`. τ = 0.90 was fixed after the archived results were available, and it gives the highest repeat-semantic AUROC with retrieval among the evaluated thresholds; results at this threshold may therefore be optimistic.
- **Threshold sensitivity (Table 12):** `uncertainty_measurer.py` evaluates τ ∈ {0.75, 0.80, 0.85, 0.90, 0.95}. The per-threshold folders in `recomputed_outputs/sensitivity_common_threshold/` contain the columns used by `coverage_tie_average.py`. Running `uncertainty_measurer.py` rewrites them with all columns and the same values.
- Results can depend slightly on library versions for rationale pairs whose similarity lies very close to τ. Please record your `sentence-transformers` and `torch` versions when you report a reproduction.

## 4. Deferral at fixed coverage: tied scores

At coverage c, the ⌊c × 63⌋ patients with the lowest uncertainty are retained (56, 50 and 44 at 90%, 80% and 70%). Many patients share the same score; with retrieval, 60 of 63 patients have zero label-level entropy. The error on the retained set therefore depends on how tied patients are ordered.

- `calculate_coverage_table.py` and `auroc.py` keep tied patients in patient-number order (column `ordered`). This is the rule of the original analysis scripts; it is reported for transparency, not used in the paper.
- `coverage_tie_average.py` reports the **expected error over all orderings of tied patients** (`tie_avg`; exact, no simulation), and the lowest and highest values any ordering can give (`min`, `max`). The paper reports `tie_avg` in Tables 12 and 13 and plots it in Figure 12.

Example: with retrieval, repeat semantic entropy, 80% coverage: patient-number order 8.0%; tie-averaged 10.9%; range over tie orders 6.0% to 18.0%. Averaged over tie orders, label-level entropy with retrieval gives 15.0% at every coverage level, against 15.9% at full coverage.

AUROC treats ties by the standard convention (equivalent to averaging over tie orders) and does not depend on patient order.

## 5. What is and is not archived (generation step)

All runs used the Azure OpenAI deployment `gpt-5.2` (API version 2025-04-01-preview), one patient per request.

- **Runs without retrieval:** `historical_scripts/llm_predictions_original_redacted.py` is the archived generation script. It
  - calls the Responses API without setting temperature, top-p or an output limit, so the deployment defaults applied;
  - uses one template that requests JSON output (`prompts/no_retrieval_prompt_historical.txt`);
  - contains a biomarker-reordering step that looks for headings ("PATIENT FEATURES", "TASK A") that do not occur in the template, so it returns the prompt unchanged. All outputs without retrieval therefore came from the same prompt, and the "varied-prompt" measures without retrieval reflect sampling variability only;
  - reads an input file (`data/data_predict.csv`) that is not part of this repository. For several patients (for example 15, 18, 29, 35, 59, 62 and 63) the rationales quote creatinine at about 100 times the value in `data/test_ready.csv`, and for patient 19 at about 10 times. The input file therefore contained differently scaled or uncleaned creatinine values for some patients.
- **Runs with retrieval:** the generation script was not archived. The five templates and the retrieval block are in `prompts/`; the retrieved records are reproduced by `scripts/retrieve_all.py` from the original split files. The rationales with retrieval do not mention creatinine, so the creatinine values they received cannot be checked. Sampling settings are not known and are not reported in the paper.
- **`scripts/generate_llm_predictions.py`** is a reconstruction written during the revision for reuse with new data. It was **not** used to produce the archived outputs. Its temperature (0.5), top-p (1.0) and seed (42) are reuse defaults, not the settings of the archived runs. It needs the `openai` package and the environment variables `AZURE_OPENAI_ENDPOINT` and `AZURE_OPENAI_KEY`. No credentials are stored in this repository.

## 6. Known differences between archived files

- `archived_inputs/workbooks/Results_no_context.xlsx` differs from `archived_inputs/csvs_no_context/` in six individual decisions: `classify2`, patients 9, 21 and 29; `prompt2`, patient 45; `classify4`, patients 10 and 45. The CSV files reproduce Tables 5 to 13 and are the reference. The with-retrieval workbook agrees with `csvs_context/` in every decision.
- The CSV files contain no confidence scores. Figure 14 is therefore computed from the workbooks (`scripts/calibration.py`). It uses all ten output sheets (630 decisions per condition), so the Prompt 1 output is counted twice. `recomputed_outputs/calibration/calibration_summary.csv` also gives the values for the nine distinct outputs.
- The `classify5` sheet of the with-retrieval workbook contains rows after patient 63; the scripts use patients 1 to 63 only.

## 7. Verifying a reproduction

| Reported result | Script | Output to compare |
|---|---|---|
| Tables 2 and 3 | `check_split.py` | prints PASS for every check |
| Tables 5 to 8, Figure 7 | `figures_uncertainty.py` | `recomputed_outputs/figures_data/performance_and_confusion_summary.csv` |
| Tables 9 and 10 | `table_maker.py` | `recomputed_outputs/uncertainty_means_summary.csv` |
| Table 11, Figure 13 | `auroc.py` | `recomputed_outputs/auroc_summary_full_precision.csv` |
| Table 12 | `uncertainty_measurer.py`, `coverage_tie_average.py` | `recomputed_outputs/sensitivity_common_threshold/common_threshold_sensitivity.csv`, `recomputed_outputs/sensitivity_tie_sensitivity.csv` |
| Table 13, Figure 12 | `coverage_tie_average.py` | `recomputed_outputs/coverage_tie_sensitivity.csv` (`tie_avg`), `recomputed_outputs/figures/risk_coverage_*` |
| Figure 14 | `calibration.py` | `recomputed_outputs/calibration/calibration_summary.csv` |

Table 12 was reproduced on a local machine by running `uncertainty_measurer.py`: all values agreed with the archived `common_threshold_sensitivity.csv` to six decimals, and the τ = 0.90 rows reproduce the archived per-patient scores in `archived_inputs/historical_uncertainty_metrics/`.

## 8. Data source, licence and citation

The biomarker data come from Debernardi et al., *PLOS Medicine* 17(12): e1003489 (2020), published under the Creative Commons Attribution (CC BY 4.0) licence; please cite the original article when using them.

Code: GNU General Public Licence v3.0 (see `LICENCE`).

If you use this repository, please cite the paper above and the source study:

> Debernardi S, O'Brien H, Algahmdi AS, et al. A combination of urinary biomarker panel and PancRISK score for earlier detection of pancreatic cancer: A case-control study. *PLOS Medicine* 2020;17(12):e1003489.
