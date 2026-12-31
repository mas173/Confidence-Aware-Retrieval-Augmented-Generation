# Phase 9 — Adaptive Retrieval, Abstention & E3 Strategy (Beginner's Guide)

## What is Phase 9?

In Phase 8, we built `ConfidenceEngine` to *grade* how good our retrieved evidence is. Now Phase 9 gives the system a **decision-maker (`AdaptiveController`)** and wires everything together into **E3 — Confidence-Aware RAG**, our proposed research method!

Think of a careful student answering a question:
1. Pull the first batch of notes (`initial_k` chunks).
2. Grade them with `ConfidenceEngine` (`S, R, A, C, Q`).
3. Ask: **"Is this good enough?"**
   - **YES (`accept`)** → send the accepted notes to the LLM to write an answer.
   - **NO, and we still have budget (`retrieve_more`)** → pull more notes (bigger `K`), merge only *new* chunks, and re-grade!
   - **NO, and we hit `max_k`, `max_rounds`, or no new chunks exist (`abstain`)** → stop safely and say *"I cannot answer reliably because the available evidence is insufficient."* (**without** calling the LLM!).

---

## E1 vs E2 vs E3 Side by Side

```text
E1 Traditional RAG:      retrieve K ────────────────────────────────► LLM
E2 Fixed Threshold RAG:  retrieve K ──► score >= T? ─────────────────► LLM or abstain
E3 Confidence-Aware RAG: retrieve K ──► 5 indicators + guards ──► accept ──► LLM
                                             │
                                             ├── retrieve more (bounded by max_k & max_rounds)
                                             └── abstain (no LLM call!)
```

---

## 1. Config & Schema Updates

### `backend/app/core/config.py`
Source: [config.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/app/core/config.py#L61-L66)

| Constant | Default | What it controls |
| --- | --- | --- |
| `MAX_TOP_K` | `20` | Hard ceiling on how many chunks adaptive retrieval may accumulate. |
| `MAX_RETRIEVAL_ROUNDS` | `3` | Maximum number of *expansion* rounds after the initial search (so at most `max_rounds + 1` evaluations). |
| `RETRIEVAL_STEP` | `5` | Minimum chunk-count increase per expansion round. |

### `backend/app/schemas/query.py`
Source: [query.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/app/schemas/query.py#L41-L58)

Added three optional fields to `QueryResult` (default `None` so E1 and E2 stay unchanged):
- `confidence: ConfidenceResult | None` — full 5-indicator breakdown for E3.
- `evidence_status: str | None` — `"sufficient"` or `"insufficient"`.
- `abstention_reason: str | None` — human-readable explanation when abstaining.

---

## 2. Adaptive Controller: `backend/app/services/adaptive.py`

Source: [adaptive.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/app/services/adaptive.py)

### Modules Imported

| Import | Type | Why it is imported |
| --- | --- | --- |
| `import math` | Python built-in | `math.isfinite(...)` checks dynamic thresholds and configuration bounds. |
| `from typing import Any, Callable, Literal, Sequence` | Python built-in | Type hints including the optional `threshold_adjuster` callback. |
| `from pydantic import BaseModel, Field` | Third-party (`pydantic`) | Validates `AdaptiveAction` and `AdaptiveOutcome`. |
| `INITIAL_TOP_K`, `MAX_TOP_K`, `MAX_RETRIEVAL_ROUNDS`, `RETRIEVAL_STEP` | Our project (`config.py`) | Default bounds for the loop. |
| `ConfidenceResult`, `Evidence`, `ConfidenceEngine`, `SemanticRetriever` | Our project | Connects retrieval and confidence scoring. |

### Schemas

- **`AdaptiveAction`**: one step's decision (`action`: `"accept" | "retrieve_more" | "abstain"`, `next_k`, `effective_threshold`, `reason`).
- **`AdaptiveOutcome`**: final loop result (`accepted`, `action`, `evidence_status`, `evidence`, `confidence`, `retrieval_rounds`, `reason`, `round_history`).

### Helper: `_merge_and_rerank(existing, candidates, seen_ids)`

Some indexes return the **entire top `K` from scratch** (not just new chunks). This helper:
1. Filters out every chunk whose `chunk_id` is already in `seen_ids` (no duplicate passages!).
2. Returns `[]` for `new_items` if nothing new appeared — the signal that stops the loop safely!
3. Combines old + new, sorts by score (highest first for `cosine_ip`, lowest first for `l2_distance`), and re-assigns clean ranks `1, 2, 3, ...` using Pydantic's `.model_copy(update={"rank": rank})`.

### Class: `AdaptiveController`

#### `__init__` Parameters

| Parameter | Default | What it represents |
| --- | --- | --- |
| `initial_k` | `5` | Starting `top_k` on round 1. |
| `max_k` | `20` | Hard maximum number of chunks allowed (`>= initial_k`). |
| `max_rounds` | `3` | Max expansion rounds (`>= 0`). |
| `step` | `5` | Minimum expansion step when computing `next_k`. |
| `base_threshold` | `None` | Optional override for `confidence.threshold`. |
| `min_relevance` | `0.35` | Safeguard floor for **R** (prevents high `S` from masking irrelevant text). |
| `min_coverage` | `0.40` | Safeguard floor for **C** (prevents partial answers from slipping through). |
| `allow_contradiction` | `False` | When `False`, detected contradictions always block acceptance. |
| `threshold_adjuster` | `None` | Optional callback `(question, confidence, round_number, base) -> float` for future dynamic-threshold experiments. |
| `min_threshold` / `max_threshold` | `0.40` / `0.90` | Hard clamp bounds preventing unstable dynamic thresholds. |

#### Key Methods

| Method | What it does |
| --- | --- |
| `effective_threshold(question, confidence, round_number)` | Returns the fixed base threshold, or applies `threshold_adjuster` clamped strictly into `[min_threshold, max_threshold]`. |
| `is_evidence_sufficient(confidence, threshold)` | Enforces **all four checks**: `overall >= threshold`, no contradiction, `R >= min_relevance`, and `C >= min_coverage`. Returns `(bool, failure_reasons)`. |
| `decide(question, confidence, current_count, round_number)` | Returns `"abstain"` if empty, `"accept"` if sufficient, `"abstain"` if `current_count >= max_k` or `round_number >= max_rounds`, otherwise `"retrieve_more"` with `next_k = min(max_k, max(current_count + step, current_count * 2))`. |
| `run(question, retriever, confidence_engine)` | Runs the bounded loop, passing `retrieval_runs` (chunk IDs per round) so **Retrieval Consistency (`Q`)** is computed across real rounds! Stops immediately if no new unique chunks arrive, enforces `len(evidence) <= max_k`, and records full `round_history`. |

---

## 3. E3 Strategy: `backend/app/strategies/confidence_aware.py`

Source: [confidence_aware.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/app/strategies/confidence_aware.py)

### Class: `ConfidenceAwareRAG(RetrievalStrategy)`

- `name = "confidence_aware"`
- **`__init__(self, confidence_engine=None, controller=None)`**: plugs in a `ConfidenceEngine` and `AdaptiveController` (uses defaults if omitted).
- **`run(self, question, retriever, generator) -> QueryResult`**:
  1. Validates `question` is non-empty.
  2. Times `outcome = self.controller.run(...)` as `retrieval_ms`.
  3. Saves `initial_k`, `max_k`, `max_rounds`, and `round_history` in `metadata`.
  4. **If `not outcome.accepted`:** returns `abstained=True`, `evidence_status="insufficient"`, `abstention_reason=outcome.reason`, `sources=[]`, `generation=0.0` ms (**LLM never called!**), while keeping `outcome.evidence` and `outcome.confidence` for inspection.
  5. **If `outcome.accepted`:** passes **only** `outcome.evidence` to `generator.generate(...)`, returning `evidence_status="sufficient"`, `confidence=outcome.confidence`, verified `sources`, and separate timings.

---

## Tests Covering Phase 9

See [test_adaptive_and_confidence_aware.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/tests/test_adaptive_and_confidence_aware.py) (9 tests, covering all 7 mandatory tests from Handbook §12.6):
- `test_sufficient_evidence_accepted_on_first_round`
- `test_low_quality_triggers_expansion_and_accepts_when_confidence_rises`
- `test_low_confidence_at_max_k_abstains`
- `test_duplicate_results_stop_without_infinite_loop`
- `test_max_rounds_and_max_k_are_strictly_respected`
- `test_contradiction_and_low_coverage_block_acceptance_even_with_high_similarity`
- `test_bounded_dynamic_threshold_is_clamped`
- `test_confidence_aware_rag_accept_and_abstain_paths`
- `test_controller_validation_errors`
