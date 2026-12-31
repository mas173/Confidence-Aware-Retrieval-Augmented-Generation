# Phase 11 — Evaluation, Calibration & Research Experiments (Beginner's Guide)

## What is Phase 11?

So far we built three different RAG strategies (**E1 Traditional**, **E2 Fixed Threshold**, **E3 Confidence-Aware**). Phase 11 builds the **fair scoreboard** that tests *all three* in the exact same way and saves everything needed to reproduce any experiment later!

Think of it like running an Olympic track meet:
- **One shared harness (`evaluation.py`)**: every strategy runs the exact same questions, and metrics are computed from saved `predictions.jsonl` files (never separate custom scripts per strategy!).
- **Calibration lab (`calibration.py`)**: turns raw confidence scores into honest probabilities *before* calculating `ECE` or `Brier Score`.
- **Lab notebook (`experiments/runs/<run_id>/`)**: automatically saves `config.yaml`, `environment.txt`, `predictions.jsonl`, `retrieved_evidence.jsonl`, `references.jsonl`, `metrics.json`, `timings.json`, and `notes.md`.

---

## 1. Config & Schemas

- **[config.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/app/core/config.py#L75-L82)**: adds and creates `EXPERIMENTS_CONFIGS_DIR`, `EXPERIMENTS_RUNS_DIR`, and `EXPERIMENTS_REPORTS_DIR`.
- **[experiment.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/app/schemas/experiment.py)**:
  - `ExperimentConfig`: records every setting needed to reproduce a run (strategy, dataset, split, embedding model, LLM model, prompt version, chunking, `top_k`, thresholds, random seed).
  - `ExperimentRunSummary`: compact summary returned after executing a run (`experiment_id`, `status`, `run_dir`, `num_examples`, `metrics`, `timings`).

---

## 2. Calibration Module: `backend/app/services/calibration.py`

Source: [calibration.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/app/services/calibration.py)

### Modules Imported

| Import | Type | Why it is imported |
| --- | --- | --- |
| `from dataclasses import dataclass` | Python built-in | Creates the lightweight `Calibrator` container. |
| `import numpy as np` | Third-party (`numpy`) | Fast vector math for binning, averages, and clipping. |
| `LogisticRegression` (`sklearn.linear_model`) | Third-party (`scikit-learn`) | Implements **Platt scaling** (logistic calibration). |
| `IsotonicRegression` (`sklearn.isotonic`) | Third-party (`scikit-learn`) | Implements **isotonic calibration** (non-decreasing curve). |

### Key Functions

| Function | Plain-English explanation |
| --- | --- |
| `brier_score(probabilities, labels)` | Mean squared error between predicted probabilities and `0`/`1` outcomes (`0.0` = perfect, lower is better). |
| `expected_calibration_error(probabilities, labels, n_bins=10)` | Splits probabilities into `n_bins` buckets (e.g., `0.0–0.1`, ..., `0.9–1.0`) and computes the weighted average gap between predicted confidence and actual accuracy. |
| `fit_calibrator(scores, labels, method="platt")` | Learns a mapping from raw confidence scores to calibrated probabilities on **validation/calibration data only**. Supports `"platt"` and `"isotonic"`. |
| `evaluate_calibration(test_scores, test_labels, calibrator=None, n_bins=10)` | Applies the fitted calibrator on untouched **test data** and returns `ece`, `brier_score`, and per-bin details. **Explicitly warns** if no calibrator was supplied! |

> **Why never skip calibration before ECE / Brier?**
> A raw weighted score like `0.72` might actually be right 95% of the time (or 40% of the time!). Fitting `Platt` or `Isotonic` calibration on a separate validation set translates it into a true probability before testing.

---

## 3. Evaluation Harness: `backend/app/services/evaluation.py`

Source: [evaluation.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/app/services/evaluation.py)

### Modules Imported

| Import | Type | Why it is imported |
| --- | --- | --- |
| `json`, `math`, `platform`, `re`, `string`, `sys`, `Counter`, `datetime`, `Path` | Python built-in | Serialization, text normalization, token counting, environment info, and paths. |
| `numpy as np` | Third-party (`numpy`) | Mean, sample standard deviation (`ddof=1`), and `p95` latency percentiles. |
| `yaml` (`PyYAML`) | Third-party | Saves reproducible `config.yaml` files inside each run folder. |
| `from scipy import stats` | Third-party (`scipy`) | Exact paired statistical tests (`ttest_rel`, `wilcoxon`). |
| `validate_weights`, `evaluate_query_grounding`, `evaluate_retrieval` | Our project | Reuses Phases 5, 8, and 10 inside one unified harness! |

### Answer-Quality Metrics

| Function | How it works |
| --- | --- |
| `normalize_answer(text)` | Strips inline `[E#]` tags, lowercases, removes punctuation and articles (`a`, `an`, `the`), collapses spaces (standard SQuAD normalization). |
| `exact_match_score(prediction, references)` | `1.0` if the normalized prediction equals *any* accepted gold answer, else `0.0`. |
| `token_f1_score(prediction, references)` | Counts shared words with `Counter` and returns the highest F1 overlap across all accepted gold answers. |

### Ablation & Statistical Helpers

- **`build_ablation_weights(drop_indicator, base_weights)`**: zeroes out one indicator (`"S"`, `"R"`, `"A"`, `"C"`, or `"Q"`) and renormalizes the other four so they still sum to `1.0`!
- **`summarize_runs(values)`**: returns `{"n", "mean", "std"}` (uses sample std `ddof=1` when `n > 1`).
- **`paired_comparison(scores_a, scores_b, test="ttest")`**: runs a paired **t-test** or **Wilcoxon signed-rank test** on identical queries so we only claim statistical significance when backed by a proper test.

### Shared Harness Functions

#### `evaluate_saved_predictions(predictions_path, references_path, evidence_labels_path=None, k_values=(1, 3, 5))`
Reads saved JSONL files and computes **all 4 metric groups** fairly:
1. **Retrieval:** `Recall@K`, `Precision@K`, `MRR` (only on queries with ground-truth passage IDs).
2. **Answer quality:** `exact_match` and `token_f1` (both overall across answerable questions and among only *answered* ones).
3. **Reliability:**
   - `abstention_rate`: fraction of all questions declined.
   - `selective_risk`: error rate (`1 - EM`) among answerable questions the system *chose* to answer.
   - `answer_support_rate`: mean claim-level support rate from Phase 10 (`grounding.py`).
   - `citation_valid_rate`: fraction of queries passing `CitationAudit.is_valid`.
   - `unanswerable_abstention_rate`: fraction of unanswerable questions correctly declined.
4. **Efficiency & timings:** mean `retrieval_rounds`, mean `context_chars`, and mean/`p95` `retrieval_ms`, `generation_ms`, and `total_ms`.

#### `run_experiment(examples, strategy, retriever, generator, config, runs_dir=..., run_id=None, notes="", k_values=(1, 3, 5))`
Executes one strategy across all examples and writes the full Handbook §14.8 directory:
```text
experiments/runs/<run_id>/
├── config.yaml
├── environment.txt
├── predictions.jsonl
├── retrieved_evidence.jsonl
├── references.jsonl
├── metrics.json
├── timings.json
└── notes.md
```
Notice it calls `evaluate_saved_predictions(...)` on the saved files — guaranteeing saved outputs and reported metrics always match!

---

## Tests Covering Phase 11

See [test_evaluation_and_calibration.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/tests/test_evaluation_and_calibration.py) (5 tests):
- `test_qa_metrics_normalization_em_and_f1`
- `test_calibration_ece_brier_platt_and_isotonic`
- `test_ablation_weights_and_statistical_helpers`
- `test_run_experiment_writes_all_artifacts_and_metrics`
- `test_srs_robustness_scenarios` (irrelevant context, contradiction, duplicates, high-similarity non-answering trap comparing E1 vs E3, and threshold sensitivity)
