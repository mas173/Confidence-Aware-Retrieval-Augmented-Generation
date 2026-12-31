# Phase 8 — Five-Indicator Confidence Engine (Beginner's Guide)

## What is Phase 8?

Phase 8 is the **heart of our research project**.

In Phase 7 (`ThresholdRAG`), the system only checked *one* number: semantic similarity. The problem is that two passages can be **semantically similar** to a question and still fail to answer it — for example:
- It talks about the same topic without answering the question (**low relevance**).
- Two sources **contradict** each other (*"Paris is the capital"* vs *"Paris is not the capital"*).
- A two-part question is only **half answered** (**low coverage**).
- The exact same paragraph is copied twice — pretending to be two "agreeing" sources (**duplicates**).

Phase 8 replaces that single similarity check with **five separate, normalized indicators** (each scaled to `[0.0, 1.0]`), combines them with non-negative weights summing to `1.0`, and explains *why* a score is high or low!

```text
Confidence(E, q) = w1·S + w2·R + w3·A + w4·C + w5·Q
```

| Symbol | Indicator | Question it answers |
| --- | --- | --- |
| **`S`** | Semantic similarity | Are the retrieved passages close in meaning to the question? |
| **`R`** | Evidence relevance | Do the passages actually help answer *this specific* question? |
| **`A`** | Evidence agreement | Do **independent** (non-duplicate) passages agree, or conflict? |
| **`C`** | Evidence coverage | Are *all* important parts of a multi-part question addressed? |
| **`Q`** | Retrieval consistency | Do we get similar chunks across controlled retrieval runs? |

> **Important safeguard:** `0.71` does **NOT** automatically mean "71% probability of being correct." Until calibrated against labeled correctness outcomes (Phase 11), it is a **composite confidence indicator**, which is why `ConfidenceResult.is_calibrated_probability` is explicitly `False`.

---

## 1. Config Additions: `backend/app/core/config.py`

Source: [config.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/app/core/config.py#L61-L66)

| Constant | Default | What it controls |
| --- | --- | --- |
| `CONFIDENCE_THRESHOLD` | `0.65` | Starting acceptance cutoff (placeholder matching `base.yaml`; tune on validation data only). |
| `CONFIDENCE_WEIGHTS` | `(0.2, 0.2, 0.2, 0.2, 0.2)` | Equal starting weights for `(S, R, A, C, Q)` summing to `1.0`. |

---

## 2. Schemas: `backend/app/schemas/confidence.py`

Source: [confidence.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/app/schemas/confidence.py)

| Class | Purpose | Key fields |
| --- | --- | --- |
| `IndicatorScore` | Full diagnostic report for **one** indicator (`S`, `R`, `A`, `C`, or `Q`). | `name`, `score` (`0..1`), `raw_score`, `method`, `is_missing`, `details`, `warnings` |
| `ConfidenceComponents` | Compact numeric summary of all five scores + `overall`. | `semantic_similarity`, `relevance`, `agreement`, `coverage`, `consistency`, `overall` |
| `ConfidenceResult` | Complete output returned by `ConfidenceEngine.score()`. | `overall`, `components`, `indicator_details`, `weights`, `threshold`, `status`, `has_contradiction`, `reasons`, `is_calibrated_probability` |

---

## 3. Confidence Engine: `backend/app/services/confidence.py`

Source: [confidence.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/app/services/confidence.py)

### Modules Imported

| Import | Type | Why it is imported |
| --- | --- | --- |
| `import hashlib` | Python built-in | Generates text hashes when collapsing duplicate passages. |
| `import math` | Python built-in | `math.isfinite(...)` checks valid floats; `math.ceil(...)` rounds facet token thresholds up. |
| `import re` | Python built-in | Tokenizes words/numbers and splits multi-part questions into facets. |
| `from itertools import combinations` | Python built-in | Cleanly creates every unique pair `(A, B)` of independent passages or retrieval runs (never pairing an item with itself!). |
| `from typing import Any, Callable, Sequence` | Python built-in | Type hints for injectable model hooks (cross-encoder, NLI, facet extractor). |
| `CONFIDENCE_THRESHOLD`, `CONFIDENCE_WEIGHTS` | Our project (`config.py`) | Starting defaults. |
| `ConfidenceComponents`, `ConfidenceResult`, `IndicatorScore`, `Evidence` | Our project (`schemas/`) | Validated input and output schemas. |

> **Why are negation words NOT in `_STOPWORDS`?**
> Common filler words like `"the"`, `"is"`, `"and"` carry little topic meaning, so we ignore them in lexical overlap. **Negation words** (`"not"`, `"no"`, `"never"`, `"cannot"`, `"false"`) completely flip the meaning of a sentence — so we deliberately keep them!

---

### Shared Helper Functions

| Function | What it does in plain English |
| --- | --- |
| `clip01(value)` | Rejects booleans, `NaN`, and `inf`, then clamps the number into `[0.0, 1.0]`. |
| `jaccard_overlap(items_a, items_b)` | Measures overlap between two sets: `|A ∩ B| / |A ∪ B|` (`0.0` = nothing shared, `1.0` = identical sets). |
| `validate_weights(weights)` | Ensures there are **exactly 5** non-negative finite weights summing to `1.0` (accepts a list/tuple or a dict). |
| `combine(S, R, A, C, Q, weights)` | Computes `w1*S + w2*R + w3*A + w4*C + w5*Q` after validating all 5 scores are in `[0, 1]`. |
| `collapse_duplicates(evidence, near_dup_jaccard=0.85)` | Removes exact duplicates (same hash) and near-duplicates (token Jaccard `>= 0.85`) so repeated copies cannot fake "independent agreement." Returns `(kept, num_collapsed)`. |

---

### The Five Indicators (Each Implemented Separately!)

#### 1. `compute_semantic_similarity(evidence, top_n=3, aggregation="mean", metric="cosine_ip")` → **`S`**

- Takes the top `top_n` similarity scores, clips negative cosines to `0.0` (`clip_0_1` normalization), and computes either `"mean"` or `"max"`.
- Refuses `"l2_distance"` directly so distances are never misread as similarities.
- Also records `top_score`, `mean_top_n`, and `score_spread` (`max - min`) inside `details`.

#### 2. `compute_relevance(question, evidence, relevance_scorer=None)` → **`R`**

- Scores each passage on how well it actually answers the question (**separate** from FAISS embedding similarity!).
- **Swappable hook:** pass any learned cross-encoder or classifier as `relevance_scorer(question, passage) -> float`.
- **Default starter prototype** (`method="lexical_overlap_prototype"`): measures what fraction of the question's content tokens appear in each passage, averaged across all passages — and attaches a warning reminding researchers to validate/replace it with a cross-encoder for final runs.

#### 3. `compute_agreement(evidence, pair_agreement_scorer=None, single_passage_policy=0.5, near_dup_jaccard=0.85)` → **`A`**

- **Step 1:** Calls `collapse_duplicates(...)` so exact or near-duplicate passages never inflate agreement!
- **Step 2:** If **only 1 independent passage** remains, it does **NOT** pretend agreement is `1.0`! Instead it returns `single_passage_policy` (`0.5` neutral unknown) with `is_missing=True` and a clear warning.
- **Step 3:** With 2+ independent passages, scores every unique pair via `combinations(independent, 2)`:
  - **Swappable hook:** pass an NLI model via `pair_agreement_scorer(text_a, text_b) -> {"score": float, "contradiction": bool}`.
  - **Default prototype** (`method="proposition_overlap_with_negation_check"`): checks topic overlap, detects **negation conflicts** (one passage says `"not"`/`"never"` while the other doesn't) and **numeric conflicts** (shared context but disjoint numbers), sets `contradiction=True`, and drops that pair's score to `0.0`.

#### 4. `compute_coverage(question, evidence, facet_extractor=None, facet_support_fn=None)` → **`C`**

- Measures what fraction of the question's distinct requirements (**facets**) are supported:
  ```text
  C = supported_facets / total_facets
  ```
- Example: *"Where is Paris located and what is its population?"* splits into 2 facets:
  1. `"Where is Paris located"`
  2. `"what is its population"`
  If evidence mentions Paris's location but not its population → `C = 1 / 2 = 0.5`!
- Supports injectable `facet_extractor` and `facet_support_fn` for future LLM/NLP decomposition.

#### 5. `compute_consistency(evidence, retrieval_runs=None, missing_policy=0.5)` → **`Q`**

- Given 2+ retrieval runs (lists of chunk IDs, e.g., from `K=3`, `K=5`, `K=7` or query paraphrases), computes the **mean pairwise Jaccard overlap**.
- If fewer than 2 runs were supplied, marks `is_missing=True` and returns the documented `missing_policy` (`0.5`) instead of faking stability.

---

### Class: `ConfidenceEngine`

Runs all 5 indicators separately, combines them via `combine()`, collects human-readable `reasons`, and picks `status`:

| `status` | When it is assigned |
| --- | --- |
| `"insufficient"` | No evidence passages were retrieved. |
| `"sufficient"` | `overall >= threshold` **AND** no contradiction **AND** `R >= low_relevance_guard` (`0.35`) **AND** `C >= low_coverage_guard` (`0.40`). |
| `"review_or_retrieve_more"` | Anything else (e.g., high similarity masked by a contradiction, low relevance, or incomplete coverage!). |

> **Why have extra guards (`has_contradiction`, `R`, `C`)?**
> Without them, a very high similarity score could trick the average into passing even when passages directly contradict each other or miss half the question!

---

### Weight-Selection Helper: `select_confidence_weights(validation_records, candidate_weights)`

Tests a **small predeclared list** of candidate weight tuples on **validation** records (`{"components": (S, R, A, C, Q), "label": 0 or 1}`) and selects the vector with the lowest Mean Squared Error (MSE), avoiding overfitting on a tiny set and keeping test data completely untouched.

---

## Tests Covering Phase 8

See [test_confidence.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/tests/test_confidence.py) (9 tests):
- `test_semantic_similarity_indicator_and_edge_cases`
- `test_relevance_indicator_prototype_and_custom_scorer`
- `test_duplicate_passages_do_not_inflate_agreement`
- `test_agreement_detects_contradiction_and_supports_custom_nli`
- `test_coverage_multi_part_question`
- `test_consistency_indicator_jaccard_overlap`
- `test_combine_and_validate_weights`
- `test_confidence_engine_accepts_and_blocks_contradiction`
- `test_select_confidence_weights_picks_lowest_mse`
