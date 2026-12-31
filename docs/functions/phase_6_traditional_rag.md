# Phase 6 — Traditional RAG Baseline (Beginner's Guide)

## What is Phase 6?

Phase 6 builds **E1 — Traditional RAG**, our first complete end-to-end question-answering pipeline!

Why is it called a **baseline**?
- It simply retrieves the top `K` chunks and sends **all** of them straight to the language model (no threshold filter, no confidence scoring, no adaptive extra retrieval).
- Later, we will compare **E2 (Fixed-Threshold RAG)** and **E3 (Confidence-Aware RAG)** against this exact baseline using the *same* retriever, prompt, and LLM — so any difference in results comes fairly from the strategy itself!

Think of it like an open-book quiz:
1. **Retriever (`SemanticRetriever`, Phase 5)**: grabs the top `K` pages from the library.
2. **Prompt builder (`format_context`, `build_prompt`)**: numbers those pages `[E1]`, `[E2]`, ... and puts strict rules on top (*"only use these pages; do not guess"*).
3. **Answer writer (`HuggingFaceGenerator`)**: a replaceable LLM adapter that reads the prompt and writes an answer.
4. **Fact-checker for citations (`extract_and_validate_citations`)**: verifies every `[E#]` citation the LLM wrote actually existed in the prompt!
5. **Coordinator (`TraditionalRAG`)**: ties retrieval and generation together and measures how many milliseconds each step took.

---

## How the Files Fit Together

```text
Question ("What is the capital of France?")
        │
        ▼
TraditionalRAG.run(question, retriever, generator)
        │  1. Validate question & start timer
        │  2. retriever.search(question, top_k=K)   ──► list[Evidence]   (measure retrieval_ms)
        │  3. generator.generate(question, evidence)
        │        ├── format_context()               ──► "[E1] ...", {"E1": Evidence}
        │        ├── build_prompt()                 ──► system_prompt + user_prompt
        │        ├── HuggingFaceGenerator pipeline  ──► raw answer text
        │        └── extract_and_validate_citations() ─► valid sources + flagged unknown IDs
        ▼
QueryResult (answer, abstained, sources, evidence, citations, timings_ms)
```

---

## 1. Config Additions: `backend/app/core/config.py`

Source: [config.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/app/core/config.py#L61-L66)

| Constant | Default | Env variable | What it controls |
| --- | --- | --- | --- |
| `INITIAL_TOP_K` | `5` | `INITIAL_TOP_K` | Default number of chunks retrieved for a question. |
| `LLM_MODEL` | `"google/flan-t5-small"` | `LLM_MODEL` | Starter CPU-friendly pretrained Hugging Face model. |
| `LLM_TASK` | `"text2text-generation"` | `LLM_TASK` | Hugging Face pipeline type (`"text2text-generation"` for T5/encoder-decoder models, `"text-generation"` for decoder-only models like Qwen/Llama). |
| `LLM_MAX_NEW_TOKENS` | `256` | `LLM_MAX_NEW_TOKENS` | Maximum answer length the model may generate. |
| `LLM_TEMPERATURE` | `0.0` | `LLM_TEMPERATURE` | Randomness (`0.0` = deterministic greedy decoding, easiest to reproduce in research). |

---

## 2. Schemas: `backend/app/schemas/query.py`

Source: [query.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/app/schemas/query.py)

### Modules Imported

| Import | Type | Why it is imported |
| --- | --- | --- |
| `from typing import Any` | Python built-in | Flexible extra metadata dictionary. |
| `from pydantic import BaseModel, Field` | Third-party (`pydantic`) | Validates response models and enforces `>= 0.0` timings and `rank >= 1`. |
| `from backend.app.schemas.retrieval import Evidence` | Our project | Embeds the exact retrieved evidence passages inside `QueryResult`. |

### Classes

| Class | What it represents | Key fields |
| --- | --- | --- |
| `SourceReference` | One **verified** citation built from our own `Evidence` object (never from LLM-invented filenames!). | `evidence_id` (`"E1"`), `chunk_id`, `document_id`, `page_number`, `score`, `rank`, `filename`, `passage` |
| `TimingsMs` | Separate latency measurements in milliseconds. | `retrieval`, `generation`, `total` |
| `AnswerResult` | What *any* `Generator` adapter returns. | `answer`, `abstained`, `sources`, `cited_evidence_ids`, `unknown_citations`, `prompt_version`, `model_name`, `generation_ms` |
| `QueryResult` | Unified response returned by **all** RAG strategies (E1, E2, E3). | `query_id`, `question`, `strategy`, `answer`, `abstained`, `sources`, `evidence`, `cited_evidence_ids`, `unknown_citations`, `prompt_version`, `model_name`, `retrieval_rounds`, `timings_ms`, `metadata` |

---

## 3. Generation Service: `backend/app/services/generation.py`

Source: [generation.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/app/services/generation.py)

### Modules Imported

| Import | Type | Why it is imported |
| --- | --- | --- |
| `import re` | Python built-in | Regex `r"\[(E\d+)\]"` extracts citation tags like `[E1]`, `[E2]`. |
| `import time` | Python built-in | `time.perf_counter()` measures generation time accurately in milliseconds. |
| `from abc import ABC, abstractmethod` | Python built-in | Defines `Generator` as an **abstract base class** (a contract forcing every adapter to implement `.generate()`). |
| `from typing import Any, Callable, Sequence` | Python built-in | Type hints for sequences of `Evidence` and injectable `pipeline_factory`. |
| `config.py` constants | Our project | Default LLM model, task, max tokens, and temperature. |
| `AnswerResult`, `SourceReference`, `Evidence` | Our project | Input and output schemas. |
| `from transformers import pipeline` *(lazy import)* | Third-party (`transformers`) | Loaded **only when actually generating** with a real model so startup and unit tests stay fast. |

### Prompt Constants

- `PROMPT_VERSION = "grounding_v1"` — saved on every result so experiment logs record the exact prompt used.
- `SYSTEM_PROMPT` — instructs the model to use **only** supplied evidence, abstain if insufficient, cite evidence IDs, and never invent sources. *(Remember: a prompt is a helpful guardrail, not a 100% guarantee!)*
- `USER_PROMPT_TEMPLATE` — inserts the question and formatted evidence blocks.
- `INSUFFICIENT_EVIDENCE_ANSWER` — safe fallback message returned when no evidence exists or the model outputs nothing.

### Helper Functions

#### `format_context(evidence: Sequence[Evidence]) -> tuple[str, dict[str, Evidence]]`
Formats each chunk as a numbered block:
```text
[E1] document=doc1, page=2, chunk=doc1_c0
Paris is the capital of France.
```
Returns **two values**:
1. `context_text` (`str`): all blocks joined with blank lines.
2. `evidence_map` (`dict[str, Evidence]`): lookup table `{"E1": <Evidence>, "E2": <Evidence>, ...}` used later to verify citations.

#### `build_prompt(question: str, evidence: Sequence[Evidence]) -> tuple[str, str, dict[str, Evidence]]`
Rejects blank questions (`ValueError`), calls `format_context()`, fills `USER_PROMPT_TEMPLATE`, and returns `(SYSTEM_PROMPT, user_prompt, evidence_map)`. If `evidence` is empty, inserts `"(no evidence provided)"`.

#### `to_source_reference(item: Evidence, evidence_id: str | None = None) -> SourceReference`
Builds a safe `SourceReference` strictly from our own `Evidence` object (pulls `filename` from `metadata["document_name"]` or `metadata["filename"]`).

#### `extract_and_validate_citations(answer_text: str, evidence_map: dict[str, Evidence])`
Finds every `[E#]` marker in the model's answer (skipping duplicates while keeping first-seen order):
- If the ID **exists** in `evidence_map` (e.g., `"E1"`) → adds to `valid_ids` and `valid_sources`.
- If it **does not exist** (e.g., `"E99"` or `"E0"`) → adds to `unknown_ids` and **never** includes it in `valid_sources`!

Returns `(valid_sources, valid_ids, unknown_ids)`.

#### `_looks_like_abstention(answer_text: str) -> bool`
Returns `True` if the answer is blank or contains known insufficient-evidence phrases (like `"evidence is insufficient"` or `"cannot answer reliably"`).

### Classes

#### `Generator(ABC)`
Abstract base class defining the small replaceable interface:
```python
class Generator(ABC):
    def generate(self, question: str, evidence: Sequence[Evidence]) -> AnswerResult:
        raise NotImplementedError
```
Later, you can swap in Ollama, OpenAI, vLLM, or any other model just by writing a new subclass of `Generator` — without touching `TraditionalRAG`, `ThresholdRAG`, or `ConfidenceAwareRAG`!

#### `HuggingFaceGenerator(Generator)`

| `__init__` Parameter | Type | Default | What it represents |
| --- | --- | --- | --- |
| `model_name` | `str` | `LLM_MODEL` | Hugging Face model ID. |
| `task` | `str` | `LLM_TASK` | `"text2text-generation"` or `"text-generation"`. |
| `max_new_tokens` | `int` | `LLM_MAX_NEW_TOKENS` (`256`) | Max tokens the model may generate. |
| `temperature` | `float` | `LLM_TEMPERATURE` (`0.0`) | `0.0` sets `do_sample=False` (deterministic); `> 0` enables sampling. |
| `device` | `int \| str \| None` | `None` | Optional device selector (`"cpu"`, `"cuda"`, `0`, etc.). |
| `prompt_version` | `str` | `PROMPT_VERSION` | Prompt identifier recorded on every `AnswerResult`. |
| `pipeline_factory` | `Callable \| None` | `None` | Optional fake loader for fast offline testing. |

**`generate(question, evidence) -> AnswerResult` walkthrough:**
1. Validates `question` is non-empty and starts `time.perf_counter()`.
2. **Zero-evidence safeguard:** if `evidence` is empty, immediately returns `abstained=True` with `INSUFFICIENT_EVIDENCE_ANSWER` and `sources=[]` — **without even loading or calling the LLM**.
3. Calls `build_prompt()` to create the grounding prompt + `evidence_map`.
4. Lazy-loads the Hugging Face pipeline once via `_load_pipeline()`.
5. Sets `return_full_text=False` for causal `"text-generation"` models so the prompt isn't echoed back as part of the answer.
6. Calls the pipeline and extracts `generated_text`.
7. Checks `_looks_like_abstention(answer_text)`:
   - If abstained → clears `sources`, `cited_evidence_ids`, and `unknown_citations` (no fabricated citations!).
   - Otherwise → validates `[E#]` tags via `extract_and_validate_citations()`. Uses `valid_sources` when citations exist; if the model wrote no `[E#]` tags and invented zero bad IDs, keeps the real supplied evidence in `sources`.
8. Computes `generation_ms` and returns `AnswerResult`.

---

## 4. Strategy Interface & Traditional RAG (`backend/app/strategies/`)

### `backend/app/strategies/base.py`

Source: [base.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/app/strategies/base.py)

Defines `RetrievalStrategy(ABC)` with:
- `name: str = "base"`
- Abstract method `run(self, question: str, retriever: SemanticRetriever, generator: Generator) -> QueryResult`

Think of this as a **standard wall plug**: E1 (`TraditionalRAG`), E2 (`ThresholdRAG`), and E3 (`ConfidenceAwareRAG`) all fit into the exact same socket so our evaluation harness and FastAPI endpoint can swap between them in one line!

### `backend/app/strategies/traditional.py`

Source: [traditional.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/app/strategies/traditional.py)

#### Class: `TraditionalRAG(RetrievalStrategy)`

- `name = "traditional_rag"`
- **`__init__(self, top_k: int = INITIAL_TOP_K)`**: stores how many top chunks to retrieve (rejects `0`, negatives, and `bool`).
- **`run(self, question, retriever, generator) -> QueryResult`**:
  1. Rejects empty/whitespace questions.
  2. Starts `total_start` timer.
  3. Times `evidence = retriever.search(clean_question, top_k=self.top_k)` as `retrieval_ms`.
  4. Calls `answer_result = generator.generate(clean_question, evidence)` (tracks `generation_ms` internally).
  5. Computes `total_ms` and returns a complete `QueryResult` with `retrieval_rounds=1`, full `evidence`, verified `sources`, citation audit lists, `prompt_version`, `model_name`, and `timings_ms`.

---

## Tests Covering Phase 6

See [test_traditional_rag.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/tests/test_traditional_rag.py) (8 tests, all offline with fake pipeline):
- `test_format_context_and_build_prompt`: verifies `[E1]`/`[E2]` blocks and prompt formatting.
- `test_extract_and_validate_citations_filters_unknown_ids`: verifies deduplication and rejection of `[E99]` / `[E0]`.
- `test_generator_empty_evidence_abstains_without_calling_llm`: verifies zero LLM call and empty sources.
- `test_generator_abstention_text_drops_fabricated_citations`: verifies abstaining answers never carry fake citations.
- `test_generator_lazy_loads_and_supports_causal_task`: verifies single load and `return_full_text=False`.
- `test_generator_validation_errors`: checks bad task, `max_new_tokens`, `temperature`, and blank question.
- `test_traditional_rag_end_to_end_with_phase3_to_5`: full **Phase 3 → 4 → 5 → 6** pipeline check including separate timings and real source mapping.
- `test_traditional_rag_rejects_invalid_inputs`: rejects `top_k=0`, `top_k=True`, and blank questions.
