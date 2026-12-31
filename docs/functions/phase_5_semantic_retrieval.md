# Phase 5 — Semantic Retrieval & Evaluation (Beginner's Guide)

## What is Phase 5?

In Phase 4, we built two separate tools:
- `EmbeddingService` (turns text into vectors), and
- `FaissVectorStore` (stores vectors and searches using raw numbers).

Phase 5 connects them into **one clean, friendly search tool** called `SemanticRetriever` — so the rest of our app (and all three RAG strategies in later phases) can simply ask:

```python
evidence = retriever.search("What is FAISS?", top_k=5)
```

and immediately receive a list of standardized `Evidence` objects containing the text, similarity score, rank, page number, and metadata.

Phase 5 also adds **retrieval evaluation metrics** (`Recall@K`, `Precision@K`, and `MRR`) so we can *measure* how good our search is **before** we even plug in an LLM!

Think of Phase 5 like a librarian + report card:
- **`SemanticRetriever`** is the librarian who takes your plain-English question, translates it into library coordinates, pulls the top `K` cards, and hands them to you neatly labeled.
- **`retrieval_metrics.py`** is the grading rubric checking whether the librarian actually found the right pages (and how close to the top they were).

---

## How the Files Fit Together

```text
User Question ("What is FAISS?")
        │
        ▼
SemanticRetriever.search(query, top_k=5)
        │  1. Reject blank queries & invalid top_k (BEFORE embedding!)
        │  2. EmbeddingService.embed_query(query)  ──► [1, dim] float32 vector
        │  3. FaissVectorStore.search_vector(vec, k) ──► raw row matches
        │  4. Wrap each match in Evidence(...) with metric/index_type metadata
        ▼
list[Evidence]  ──►  retrieval_metrics.py (Recall@K, Precision@K, MRR)
```

---

## 1. Schema: `backend/app/schemas/retrieval.py`

Source: [retrieval.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/app/schemas/retrieval.py)

### Modules Imported

| Import | Type | Why it is imported |
| --- | --- | --- |
| `from typing import Any` | Python built-in | Lets `metadata` hold any JSON-like extra values (strings, numbers, booleans, nested dicts). |
| `from pydantic import BaseModel, Field` | Third-party (`pydantic`) | Creates a validated data blueprint and ensures `rank >= 1`. |

### Class: `Evidence(BaseModel)`

The **universal return object** shared across uploaded documents, benchmark corpora, Traditional RAG, Fixed-Threshold RAG, and Confidence-Aware RAG.

| Field | Type | Default | What it represents |
| --- | --- | --- | --- |
| `chunk_id` | `str` | *(required)* | Unique ID of the retrieved chunk. |
| `document_id` | `str` | *(required)* | Unique ID of the document this chunk belongs to. |
| `text` | `str` | *(required)* | The actual passage text returned as evidence. |
| `score` | `float` | *(required)* | Similarity/distance score from FAISS (check `metadata["metric"]` for direction!). |
| `rank` | `int` (`>= 1`) | *(required)* | Position in the result list (`1` = best match, `2` = second best, etc.). |
| `page_number` | `int \| None` | `None` | PDF page number (1-indexed), or `None` for TXT/non-paged text. |
| `metadata` | `dict[str, Any]` | `{}` | Extra provenance details (including `metric`, `index_type`, `document_name`, `content_hash`, offsets). |

---

## 2. Retrieval Service: `backend/app/services/retrieval.py`

Source: [retrieval.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/app/services/retrieval.py)

### Modules Imported

| Import | Type | Why it is imported |
| --- | --- | --- |
| `from pathlib import Path` | Python built-in | Clean path type annotation for `index_dir`. |
| `DEFAULT_INDEX_NAME`, `INDEXES_DIR` | Our project (`config.py`) | Default folder and index name for `from_artifacts()`. |
| `Evidence` | Our project (`schemas/retrieval.py`) | The standardized output model returned by `search()`. |
| `EmbeddingService`, `get_embedding_service` | Our project (`services/embeddings.py`) | Turns query text into a vector (and gives access to the shared singleton model). |
| `FaissVectorStore` | Our project (`services/vector_store.py`) | Stores/loads the FAISS index and runs vector search. |

### Class: `SemanticRetriever`

#### `__init__(self, embedding_service: EmbeddingService, vector_store: FaissVectorStore, default_top_k: int = 5)`

| Parameter | Type | Default | What it represents |
| --- | --- | --- | --- |
| `embedding_service` | `EmbeddingService` | *(required)* | Service used to encode user questions into vectors. |
| `vector_store` | `FaissVectorStore` | *(required)* | Index holding the document chunk vectors and metadata. |
| `default_top_k` | `int` | `5` | How many chunks to retrieve when callers don't specify `top_k`. |

**Safety checks run immediately in `__init__`:**
1. **`default_top_k` must be a real positive integer** — notice `not isinstance(default_top_k, bool)`! In Python, `bool` is secretly a subclass of `int` (`True == 1`), so this check catches accidental `top_k=True`.
2. **Matching normalization** — blocks pairing a normalized embedder with an unnormalized vector store (or vice versa).
3. **Matching model name** — if the vector store has a `manifest`, refuses to query an index built with Model A using Model B (mixing models produces meaningless garbage scores!).
4. **Matching revision** — if both specify a Hugging Face commit revision, ensures they match.

#### `@classmethod from_artifacts(cls, embedding_service=None, index_dir=INDEXES_DIR, index_name=DEFAULT_INDEX_NAME, default_top_k=5) -> SemanticRetriever`

**What it does:** A convenient shortcut that loads a saved FAISS index from disk (`artifacts/indexes/<index_name>.*`), grabs the shared `EmbeddingService` if you didn't pass one, and returns a ready-to-use `SemanticRetriever`.

| Parameter | Type | Default | What it represents |
| --- | --- | --- | --- |
| `embedding_service` | `EmbeddingService \| None` | `None` | Optional custom embedder; defaults to `get_embedding_service()`. |
| `index_dir` | `str \| Path` | `INDEXES_DIR` | Folder containing `.faiss`, `.chunks.jsonl`, and `.manifest.json`. |
| `index_name` | `str` | `DEFAULT_INDEX_NAME` (`"main"`) | Filename prefix of the saved index. |
| `default_top_k` | `int` | `5` | Default number of results returned by `search()`. |

#### `search(self, query: str, top_k: int | None = None) -> list[Evidence]`

**What it does:** Takes a plain-English question and returns the top `K` matching `Evidence` passages.

| Parameter | Type | Default | What it represents | Example |
| --- | --- | --- | --- | --- |
| `query` | `str` | *(required)* | The user's natural-language question. | `"What is FAISS?"` |
| `top_k` | `int \| None` | `None` | Overrides `default_top_k` for this call. | `3` |

**Returns:** `list[Evidence]` ordered from best match (`rank=1`) to worst. Returns `[]` if the index has zero vectors.

**Line-by-line walkthrough:**
1. **Validate `query` *before* embedding:** if `query` is not a string or is blank (`""`, `"   "`), raise `ValueError` immediately — saves time and avoids wasting compute embedding nothing.
2. **Validate `k`:** picks `self.default_top_k` if `top_k is None`; rejects `0`, negative numbers, floats, and booleans (`True`/`False`).
3. **Check index health:** calls `self.vector_store.validate_consistency()`. If `ntotal == 0`, returns `[]` right away without calling the embedding model.
4. **Embed the question:** `self.embedding_service.embed_query(query.strip())` produces shape `(1, dim)` `float32`.
5. **Search FAISS:** `self.vector_store.search_vector(query_vector, top_k=k)` clamps `k` to `ntotal`, ignores `-1` padding rows, and raises `IndexConsistencyError` if an out-of-range row ID ever appears.
6. **Attach score meaning & wrap in `Evidence`:** adds `"metric"` (`"cosine_ip"` or `"l2_distance"`) and `"index_type"` to `metadata` via `.setdefault(...)` so downstream strategies always know whether higher or lower scores are better!

---

## 3. Retrieval Metrics: `backend/app/services/retrieval_metrics.py`

Source: [retrieval_metrics.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/app/services/retrieval_metrics.py)

### Modules Imported

| Import | Type | Why it is imported |
| --- | --- | --- |
| `from typing import AbstractSet, Any, Sequence` | Python built-in | Flexible type hints (`AbstractSet` accepts `set` or `frozenset`; `Sequence` accepts `list` or `tuple`). |

### Why Measure Retrieval First?

If the retriever fails to find the right passage, **no LLM can answer reliably** — it's like asking a brilliant student to answer an open-book question after handing them the wrong chapter. These three metrics measure retrieval quality on labeled test questions.

### Helper Functions

#### `_validate_k(k: int) -> None`
Ensures `k` is a real positive integer (rejects `0`, negative values, and `bool`).

#### `_unique_top_k(retrieved_ids: Sequence[str], k: int) -> list[str]`
Takes the first `k` IDs and removes duplicates **while keeping rank order** (`dict.fromkeys(...)` preserves insertion order in modern Python!). This guarantees returning the same chunk twice cannot artificially inflate Recall or Precision.

### Metric Functions

#### 1. `recall_at_k(retrieved_ids, relevant_ids, k) -> float`

**Plain-English question:** *"Out of all the right passages that exist for this question, what fraction did we find in the top `K`?"*

```text
Recall@K = (# unique relevant items in top K) / (total # relevant items)
```

| Parameter | Type | What it represents |
| --- | --- | --- |
| `retrieved_ids` | `Sequence[str]` | Ordered list of chunk IDs returned by the retriever (best first). |
| `relevant_ids` | `AbstractSet[str] \| Sequence[str]` | Ground-truth relevant chunk IDs for this question (must not be empty). |
| `k` | `int` | Cutoff rank (`1`, `3`, `5`, etc.). |

**Example:** `retrieved = ["a", "b", "c", "d"]`, `relevant = {"b", "d"}`:
- `Recall@1 = 0 / 2 = 0.0` (neither `"b"` nor `"d"` is at rank 1)
- `Recall@2 = 1 / 2 = 0.5` (found `"b"`)
- `Recall@4 = 2 / 2 = 1.0` (found both `"b"` and `"d"`)

#### 2. `precision_at_k(retrieved_ids, relevant_ids, k) -> float`

**Plain-English question:** *"Out of the `K` slots we showed, what fraction were actually relevant?"*

```text
Precision@K = (# unique relevant items in top K) / K
```

Using the same example (`retrieved = ["a", "b", "c", "d"]`, `relevant = {"b", "d"}`):
- `Precision@1 = 0 / 1 = 0.0`
- `Precision@2 = 1 / 2 = 0.5`
- `Precision@4 = 2 / 4 = 0.5`

#### 3. `reciprocal_rank(retrieved_ids, relevant_ids, k=None) -> float`

**Plain-English question:** *"How close to the very top was the FIRST relevant passage?"*

```text
Reciprocal Rank = 1 / (rank of first relevant item)    # or 0.0 if none found
```

- Relevant at rank 1 → `1 / 1 = 1.0`
- Relevant at rank 2 → `1 / 2 = 0.5`
- Relevant at rank 4 → `1 / 4 = 0.25`
- Not found → `0.0`

**MRR (Mean Reciprocal Rank)** is simply the average of `reciprocal_rank` across all evaluated questions!

#### 4. `evaluate_retrieval(queries_results, k_values=(1, 3, 5), include_per_query=False) -> dict`

**What it does:** Evaluates an entire batch of labeled queries and returns average `mrr`, `recall_at_k`, and `precision_at_k` for each requested `K`.

| Parameter | Type | Default | What it represents |
| --- | --- | --- | --- |
| `queries_results` | `Sequence[dict[str, Any]]` | *(required)* | Each dict has `"retrieved_ids"`, `"relevant_ids"`, and optional `"query_id"`. |
| `k_values` | `Sequence[int]` | `(1, 3, 5)` | Which cutoff ranks to evaluate. |
| `include_per_query` | `bool` | `False` | If `True`, includes individual scores per query for debugging failures. |

**Important research safeguard:** If a query has empty `relevant_ids` (no ground-truth passage label, e.g., some NQ-Open items), it is **skipped** instead of falsely counted as `0.0`, and reported in `num_skipped` alongside `num_evaluated`.

---

## Quick Math Note: `IndexFlatIP` vs `IndexFlatL2`

With unit-length vectors (`length = 1.0`):

| Relationship | `IndexFlatIP` (`cosine_ip`, higher = better) | `IndexFlatL2` (`l2_distance`, **squared** L2, lower = better) |
| --- | ---: | ---: |
| Identical (`[1,0,0]` vs `[1,0,0]`) | `1.0` | `0.0` |
| Orthogonal (`[1,0,0]` vs `[0,1,0]`) | `0.0` | `2.0` |
| Opposite (`[1,0,0]` vs `[-1,0,0]`) | `-1.0` | `4.0` |

Notice FAISS's `IndexFlatL2` returns **squared** Euclidean distance ($\|a - b\|^2$), not $\sqrt{\|a - b\|^2}$ — another reason to always check `metadata["metric"]` before applying any threshold!

---

## Tests Covering Phase 5

See [test_retrieval.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/tests/test_retrieval.py):
- `test_known_query_returns_expected_evidence`: verifies `Evidence` fields, rank, score, and metadata.
- `test_empty_query_rejected_before_embedding`: confirms the embedder is **never called** for blank queries.
- `test_invalid_top_k_rejected`: tests `0`, `-1`, `-10`, and `True` (bool).
- `test_large_top_k_and_empty_index`: verifies clamping and empty-index handling.
- `test_score_direction_and_scale_hand_checkable`: verifies exact `[1.0, 0.0, -1.0]` (`IndexFlatIP`) and `[0.0, 2.0, 4.0]` (`IndexFlatL2`) scores.
- `test_unknown_and_out_of_range_faiss_row_ids`: `-1` ignored; `99` raises `IndexConsistencyError`.
- `test_retriever_rejects_mismatched_model_or_normalization`: catches incompatible embedder/index pairs.
- `test_from_artifacts_loads_and_searches`: loads a saved Phase 4 index and searches it.
- `test_retrieval_metrics_hand_calculated` & `test_evaluate_retrieval_skips_unlabeled_queries`: verifies exact metric formulas, duplicate-ID immunity, and unlabeled-query skipping.
