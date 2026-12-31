# Phase 7 — Fixed Similarity-Threshold RAG (Beginner's Guide)

## What is Phase 7?

In Phase 6 (`TraditionalRAG`), we passed **every** top-`K` chunk straight to the LLM — even if the chunk was totally unrelated to the question!

Phase 7 builds **E2 — Fixed Similarity-Threshold RAG**, our second baseline. It adds one simple rule (a **bouncer at the door**):

> *"Only let a retrieved chunk reach the LLM if its similarity score is at least `SIMILARITY_THRESHOLD`. If zero chunks pass, refuse to answer (`abstained=True`)."*

Why keep E2 so simple?
- So our research experiment can fairly measure what a **similarity-only gate** can (and cannot!) achieve before we introduce our five-indicator **Confidence-Aware RAG (E3)**.

---

## How E1 vs E2 Differ

```text
E1 Traditional RAG:
  question ──► retrieve top K ──────────────────────────────► LLM ──► answer

E2 Fixed Threshold RAG:
  question ──► retrieve top K ──► keep score >= threshold ──► any left?
                                                               ├── yes ──► LLM ──► answer
                                                               └── no  ──► abstain (no LLM call!)
```

Notice both E1 and E2 share the **exact same** `SemanticRetriever`, `Generator`, prompt, and `QueryResult` schema. Only the similarity gate changes!

---

## 1. Config Addition: `backend/app/core/config.py`

Source: [config.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/app/core/config.py#L61-L63)

| Constant | Default | Env variable | What it controls |
| --- | --- | --- | --- |
| `SIMILARITY_THRESHOLD` | `0.55` | `SIMILARITY_THRESHOLD` | Starting placeholder cutoff (matching `experiments/configs/base.yaml`). **Not universal** — tune it on validation data before running test experiments! |

---

## 2. Strategy & Tuning Helpers: `backend/app/strategies/threshold.py`

Source: [threshold.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/app/strategies/threshold.py)

### Modules Imported

| Import | Type | Why it is imported |
| --- | --- | --- |
| `import math` | Python built-in | `math.isfinite(...)` rejects broken values like `NaN` or `inf` as thresholds. |
| `import time` | Python built-in | Measures retrieval, generation, and total latency accurately in milliseconds. |
| `import uuid` | Python built-in | Creates a unique `query_id` for every `QueryResult`. |
| `from typing import Any, Sequence` | Python built-in | Clean type annotations. |
| `INITIAL_TOP_K`, `SIMILARITY_THRESHOLD` | Our project (`config.py`) | Default `top_k` and starting threshold. |
| `QueryResult`, `TimingsMs`, `Evidence` | Our project (`schemas/`) | Unified input/output data models. |
| `INSUFFICIENT_EVIDENCE_ANSWER`, `Generator` | Our project (`services/generation.py`) | Standard abstention text and replaceable LLM interface. |
| `SemanticRetriever` | Our project (`services/retrieval.py`) | Fetches top-`K` evidence chunks. |
| `RetrievalStrategy` | Our project (`strategies/base.py`) | Standard interface shared by E1, E2, and E3. |

### Helper Function: `_validate_threshold(value: float, name: str = "similarity_threshold") -> float`

Rejects booleans (`True`/`False` count as ints in Python!), strings, `NaN`, and `inf`, then returns a clean Python `float`.

### Class: `ThresholdRAG(RetrievalStrategy)`

- `name = "threshold_rag"`

#### `__init__(self, similarity_threshold=SIMILARITY_THRESHOLD, top_k=INITIAL_TOP_K, metric="cosine_ip")`

| Parameter | Type | Default | What it represents |
| --- | --- | --- | --- |
| `similarity_threshold` | `float` | `0.55` | Minimum similarity score needed for a chunk to be accepted (`>=`). |
| `top_k` | `int` | `5` | How many candidate chunks are retrieved before filtering. |
| `metric` | `str` | `"cosine_ip"` | Score definition expected from the retriever. |

**Important safety check:** `ThresholdRAG` refuses `metric="l2_distance"`! Why? Because for L2 distance, **lower** means closer — so checking `distance >= 0.55` would accidentally *keep the worst chunks and throw away the best ones*!

#### `_filter_evidence(self, evidence: Sequence[Evidence]) -> tuple[list[Evidence], list[Evidence]]`

Checks each chunk's `metadata["metric"]` matches `self.metric` (catching accidental index mismatches at runtime), then splits the list into:
- `accepted`: chunks where `item.score >= self.similarity_threshold` (exact boundary `==` **is accepted!**)
- `rejected`: chunks below the threshold.

#### `run(self, question, retriever, generator) -> QueryResult`

**Step-by-step walkthrough:**
1. Rejects empty/whitespace questions.
2. Runs `evidence = retriever.search(clean_question, top_k=self.top_k)` and records `retrieval_ms`.
3. Calls `accepted, rejected = self._filter_evidence(evidence)`.
4. Records diagnostic counts inside `metadata` (`top_k`, `similarity_threshold`, `metric`, `retrieved_count`, `accepted_count`, `rejected_count`, `rejected_chunk_ids`).
5. **If `accepted` is empty (every chunk failed the gate):**
   - Immediately returns `QueryResult` with `abstained=True`, `answer=INSUFFICIENT_EVIDENCE_ANSWER`, `sources=[]`, `generation=0.0` ms, and **never calls the LLM**!
   - Still keeps `evidence=evidence` so researchers can inspect *which* low-scoring chunks were rejected.
6. **If at least one chunk passed:**
   - Sends **only `accepted`** to `generator.generate(clean_question, accepted)` (rejected text never enters the prompt!).
   - Returns `QueryResult` with `evidence=accepted`, verified `sources`, citation audit lists, and separate timings.

---

### Threshold-Selection Helpers (For Validation Tuning)

Instead of guessing `0.55`, the handbook tells us to **test a grid of thresholds on validation data**, pick the best one for our objective, and **freeze it before touching the test set**.

#### `evaluate_threshold_grid(labeled_passages, thresholds) -> list[dict]`

| Parameter | Type | What it represents |
| --- | --- | --- |
| `labeled_passages` | `Sequence[dict]` | Validation passages, each with `"score"` (`float`) and `"is_relevant"` (`bool`). |
| `thresholds` | `Sequence[float]` | List of candidate cutoff values to test (e.g., `[0.3, 0.4, 0.5, 0.6, 0.7]`). |

For every candidate threshold, counts the 4 classic confusion-matrix boxes:
- **`tp` (True Positive):** relevant chunk that we accepted (good!)
- **`fp` (False Positive):** irrelevant chunk that we accidentally accepted (risk of hallucination!)
- **`tn` (True Negative):** irrelevant chunk that we correctly rejected (good!)
- **`fn` (False Negative):** relevant chunk that we accidentally threw away (missed answer!)

And computes:
- `precision = tp / (tp + fp)` — of the chunks we accepted, how many were truly relevant?
- `recall = tp / (tp + fn)` — of all truly relevant chunks, how many did we keep?
- `f1 = 2 * precision * recall / (precision + recall)` — balance between precision and recall.
- `acceptance_rate = (tp + fp) / total` and `rejection_rate = (tn + fn) / total`.

#### `select_best_threshold(grid_results, metric_key="f1") -> dict`

Picks the row from `evaluate_threshold_grid(...)` with the highest `f1`, `precision`, or `recall`. Ties break cleanly in favor of the **higher** (slightly stricter) threshold.

---

## Tests Covering Phase 7

See [test_threshold_rag.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/tests/test_threshold_rag.py) (7 tests, all offline):
- `test_threshold_rag_filters_out_low_similarity_chunks`: confirms rejected chunk text never appears in the LLM prompt.
- `test_threshold_rag_exact_boundary_is_inclusive`: confirms `score == threshold` is accepted (`>=`).
- `test_threshold_rag_abstains_without_calling_llm`: confirms `abstained=True`, `sources=[]`, `generation=0.0`, and LLM never loaded/called.
- `test_threshold_rag_rejects_l2_distance_metric`: catches both invalid init metric and runtime `IndexFlatL2` mismatch.
- `test_threshold_rag_validation_errors`: rejects bad `top_k`, `NaN`, `inf`, `bool` threshold, and blank questions.
- `test_fair_comparison_traditional_vs_threshold`: runs E1 and E2 side-by-side on the exact same retriever and generator.
- `test_evaluate_threshold_grid_and_select_best`: hand-verifies `tp`, `fp`, `tn`, `fn`, `precision`, `recall`, `f1`, `acceptance_rate`, `rejection_rate`, and best-threshold selection.
