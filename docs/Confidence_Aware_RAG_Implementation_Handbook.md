# Confidence-Aware Retrieval-Augmented Generation

## Complete Implementation Handbook

*A practical, beginner-friendly build guide from an empty repository to a tested research prototype*

| Project detail | Specification |
| --- | --- |
| Project duration | 16 weeks (as defined in the SRS) |
| Team size | 5 members |
| Core approaches | Traditional RAG • Fixed similarity-threshold RAG • Confidence-Aware RAG |
| Core stack | Python • PyTorch • Sentence Transformers • FAISS • Hugging Face • FastAPI • React • Tailwind |
| Research output | Reproducible experiments, ablation study, evaluation report, 6–8 page manuscript |

*Prepared from the project's SRS, Version 1.0 (Academic Year 2026–2027)*

*Implementation guidance, code skeletons, tests, checkpoints and research safeguards*

---

## How to use this handbook

This handbook turns the project SRS into an implementation sequence. Follow the phases in order. Do not begin by building the dashboard or tuning confidence weights. First establish a reproducible dataset and a working retrieval baseline; then add the research contribution.

> **Important:** The guide specifies a buildable starting design. It does not claim that any model, threshold, metric or research improvement has already been validated. Run the experiments and report the measured results.
> **Important:** The guide specifies a buildable starting design. It does not claim that any model, threshold, metric or research improvement has already been validated. Run the experiments and report the measured results.

### What you should have at the end

- A working document ingestion pipeline for PDF and TXT files.
- A chunking, embedding and FAISS indexing pipeline with persistent metadata.
- Three comparable retrieval strategies: traditional, fixed-threshold and confidence-aware.
- A confidence engine exposing five component scores and one composite score.
- Bounded adaptive retrieval and explicit insufficient-evidence abstention.
- A grounded answer-generation module that returns source references.
- Evaluation scripts, experiment logs, plots, ablation results and reproducible configurations.
- A FastAPI backend and React/Tailwind web application.
- A documented GitHub repository, research manuscript and final demonstration.

### Recommended build order

| Stage | Build and verify before moving on |
| --- | --- |
| 1. Foundations | Environment, Git, project layout, dataset and research protocol |
| 2. Retrieval core | Document extraction, chunking, embeddings, FAISS and retrieval tests |
| 3. Baselines | Traditional RAG and fixed similarity-threshold RAG |
| 4. Research contribution | Five indicators, confidence score, adaptive retrieval and abstention |
| 5. Evidence | Evaluation, calibration, robustness, ablation and statistical reporting |
| 6. Product | FastAPI, React, integration, testing and final documentation |

### Reading conventions

- **Required:** A feature or check needed to satisfy the SRS.
- **Recommended starting value:** A reasonable initial setting to test, not a proven optimum.
- **Research decision:** A choice that must be recorded and justified in the methodology.
- **Checkpoint:** Evidence that the phase works, such as a test result, output file or experiment log.

---

## Contents

1. Project definition and technical decisions
2. System architecture and end-to-end flow
3. Phase 0 — Prepare the development environment
4. Phase 1 — Create the repository and project structure
5. Phase 2 — Understand, download and prepare datasets
6. Phase 3 — Build document ingestion and chunking
7. Phase 4 — Generate embeddings and build the FAISS index
8. Phase 5 — Implement and test semantic retrieval
9. Phase 6 — Build Traditional RAG
10. Phase 7 — Build fixed similarity-threshold RAG
11. Phase 8 — Design the confidence-scoring engine
12. Phase 9 — Implement adaptive retrieval and abstention
13. Phase 10 — Grounded LLM generation and citations
14. Phase 11 — Evaluation and research experiments
15. Phase 12 — FastAPI backend
16. Phase 13 — React frontend and integration
17. Phase 14 — Testing, optimization and reproducibility
18. Phase 15 — Research paper, demo and final delivery
19. Five-member work division and 16-week schedule
20. API contract, configuration and acceptance checklist
- Appendices — Code skeletons, troubleshooting and glossary

---

## 1. Project definition and technical decisions

The system is not simply a chatbot that searches documents. Its central research question is: does the retrieved evidence contain enough relevant and reliable information to support an answer? The LLM should generate only after the retrieval strategy has evaluated the evidence.

### Three approaches that must be compared

| Approach | Procedure | Purpose |
| --- | --- | --- |
| E1 — Traditional RAG | Retrieve top-K chunks and pass them to the LLM. | Baseline without an evidence acceptance gate. |
| E2 — Fixed threshold | Retrieve top-K, compare similarity with a fixed threshold, then answer or abstain. | Measure what a similarity-only gate achieves. |
| E3 — Confidence-aware | Score multiple evidence properties, retrieve more when appropriate, and abstain if evidence remains insufficient. | Evaluate the proposed multi-indicator method. |

### The five indicators

| Symbol | Indicator | Question it answers |
| --- | --- | --- |
| S | Semantic similarity | Are the retrieved passages semantically close to the question? |
| R | Evidence relevance | Does each passage actually help answer this particular question? |
| A | Evidence agreement | Do independent passages support compatible facts, or do they conflict? |
| C | Evidence coverage | Are all important parts of the question addressed? |
| Q | Retrieval consistency | Does retrieval remain reasonably stable under controlled retrieval changes? |

### Composite score

Use the SRS's initial weighted form:

```text
Confidence(E, q) = w1·S + w2·R + w3·A + w4·C + w5·Q
```

Each component must be on a compatible normalized scale, normally 0 to 1. Weights are non-negative and sum to 1. Determine them using a documented validation procedure. Do not choose weights after looking at test results.

> **Critical research safeguard:** This weighted score is a composite confidence indicator, not automatically a probability. ECE and Brier Score require a defined correctness target and a calibration procedure that maps the score to a probability.

### Technical choices for the first working version

| Layer | Starting choice | Why / caution |
| --- | --- | --- |
| Language | Python 3.10+ | Use a supported version consistently across team machines. |
| Embeddings | Sentence Transformers; start with `all-MiniLM-L6-v2` | Small and practical for a first CPU-capable prototype. |
| Vector search | FAISS `IndexFlatIP` or `IndexFlatL2` | Exact search is easier to debug and reproduce at small scale. |
| LLM | Small pretrained instruction model through a replaceable adapter | Benchmark CPU memory, context window and latency before selecting. |
| Backend | FastAPI | Typed request/response models and REST endpoints. |
| Frontend | React + Tailwind CSS | Separate UI from retrieval and research logic. |
| Evaluation | scikit-learn + custom scripts | Keep metric definitions and preprocessing explicit. |
| Tests | pytest | Unit and integration tests for every major module. |

---

## 2. System architecture and end-to-end flow

```text
                          USER
                            |
                            v
                      React Web App
                            |
                       HTTP / JSON
                            |
                            v
                       FastAPI API
                            |
               +------------+-------------+
               |                          |
         Document Service           Query Service
               |                          |
         PDF / TXT parsing          Query validation
               |                          |
         Text cleaning              Query embedding
               |                          |
         Chunking                         v
               |                     FAISS search
         Chunk metadata                   |
               |                          v
         Embedding model           Retrieved chunks
               |                          |
               v                          v
           FAISS index <---------- Confidence engine
                                          |
                                 Adaptive controller
                               /          |           \
                           accept    retrieve more   abstain
                              |           |             |
                              |      FAISS search       |
                              |           |             |
                              +-----------+-------------+
                                          |
                                  Accepted evidence
                                          |
                                     LLM adapter
                                          |
                                 Answer + citations
                                          |
                                React response view
```

### Separate research logic from application code

The three strategies should be Python classes or functions that share the same retrieval service and answer-generation interface. Do not write three unrelated pipelines. Shared components make the comparison fair and reduce duplicated bugs.

```text
Retriever.search(query, top_k) -> list[Evidence]
Strategy.run(query, retriever, generator) -> QueryResult
ConfidenceEngine.score(query, evidence) -> ConfidenceResult
AdaptiveController.decide(confidence, state) -> Action
Generator.generate(query, accepted_evidence) -> AnswerResult
Evaluator.evaluate(predictions, references, evidence) -> Metrics
```

### Main data objects

| Object | Minimum fields |
| --- | --- |
| Document | `document_id`, `filename`, `file_type`, `content_hash`, `status`, `created_at` |
| Chunk | `chunk_id`, `document_id`, `text`, `page_number`, `offsets`, `metadata` |
| Evidence | `chunk_id`, `text`, `similarity`, `source`, `rank`, `metadata` |
| ConfidenceResult | `overall_score`, `S`, `R`, `A`, `C`, `Q`, `threshold`, `decision_reason` |
| QueryResult | `question`, `strategy`, `answer`, `abstained`, `evidence`, `confidence`, `timings` |
| Experiment | `experiment_id`, `dataset`, `split`, `model versions`, `parameters`, `seed`, `metrics` |

---

## 3. Phase 0 — Prepare the development environment

### 3.1 Hardware and operating system

The SRS requires CPU operation and recommends a 16 GB RAM development machine; a compatible NVIDIA GPU is optional. Keep the initial corpus and model small enough to run without a GPU. A GPU does not remove the need to measure memory and latency.

- Install Ubuntu or Windows with a consistent Python environment.
- Install Git, a code editor, and a current Node.js LTS release.
- Keep at least 15–20 GB free while downloading models, datasets, caches and experiment outputs; actual needs depend on model and corpus selection.

### 3.2 Create a Python environment

```bash
# Check Python and Git
python3 --version
git --version

# Create and enter the repository directory
mkdir confidence-aware-rag
cd confidence-aware-rag

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate            # Ubuntu / macOS
# .venv\Scripts\activate             # Windows PowerShell

python -m pip install --upgrade pip
```

### 3.3 Install core Python dependencies

```bash
pip install torch
pip install sentence-transformers
pip install faiss-cpu
pip install transformers accelerate
pip install fastapi uvicorn[standard] python-multipart
pip install pydantic pydantic-settings
pip install pymupdf
pip install numpy pandas scikit-learn
pip install matplotlib plotly
pip install datasets evaluate
pip install pytest httpx python-dotenv
pip freeze > requirements-lock.txt
```

Install PyTorch using the official selector for the machine's CPU/CUDA configuration. Do not copy a CUDA-specific command blindly. If a package fails, record the Python version, OS, command and full error before changing versions.

### 3.4 Verify imports

```bash
python - <<'PY'
import torch, faiss
import sentence_transformers
import fastapi
print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
print("faiss:", faiss.__version__ if hasattr(faiss, "__version__") else "loaded")
print("Environment OK")
PY
```

### 3.5 Create the frontend environment

```bash
# From repository root
npm create vite@latest frontend -- --template react
cd frontend
npm install
npm install axios react-router-dom
npm install -D tailwindcss postcss autoprefixer
```

Follow the Tailwind installation instructions for the Tailwind version you select. Commit the package lock file so all team members install the same frontend dependencies.

### Checkpoint

- Python environment activates and all core imports work.
- PyTorch reports whether CUDA is available; CPU mode still works.
- React starter page runs locally.
- Python and Node dependency versions are recorded.

---

## 4. Phase 1 — Create the repository and project structure

### 4.1 Initialize Git

```bash
git init
git branch -M main
git checkout -b develop
```

Use `main` for stable releases, `develop` for integration, and feature branches such as `feature/faiss-retrieval`. Every contribution should include tests and a short description. Do not commit datasets, model weights, virtual environments, secrets or generated indexes.

### 4.2 Recommended directory layout

```text
confidence-aware-rag/
├── backend/
│   ├── app/
│   │   ├── main.py
│   │   ├── api/
│   │   │   ├── routes_documents.py
│   │   │   ├── routes_query.py
│   │   │   └── routes_experiments.py
│   │   ├── core/
│   │   │   ├── config.py
│   │   │   └── logging_config.py
│   │   ├── schemas/
│   │   ├── services/
│   │   │   ├── ingestion.py
│   │   │   ├── chunking.py
│   │   │   ├── embeddings.py
│   │   │   ├── vector_store.py
│   │   │   ├── retrieval.py
│   │   │   ├── confidence.py
│   │   │   ├── adaptive.py
│   │   │   └── generation.py
│   │   └── strategies/
│   │       ├── traditional.py
│   │       ├── threshold.py
│   │       └── confidence_aware.py
│   ├── tests/
│   └── requirements.txt
├── frontend/
├── data/
│   ├── raw/                  # ignored by Git
│   ├── processed/            # ignored by Git
│   └── samples/              # tiny permitted examples only
├── artifacts/
│   ├── indexes/              # ignored by Git
│   ├── embeddings/           # ignored by Git
│   └── models/               # ignored by Git
├── experiments/
│   ├── configs/
│   ├── runs/
│   └── reports/
├── scripts/
├── docs/
├── .env.example
├── .gitignore
└── README.md
```

### 4.3 `.gitignore`

```gitignore
.venv/
__pycache__/
*.py[cod]
.env
data/raw/
data/processed/
artifacts/
experiments/runs/
frontend/node_modules/
frontend/dist/
.pytest_cache/
.DS_Store
```

### 4.4 Configuration instead of hard-coded values

```yaml
# Example experiments/configs/base.yaml
embedding_model: sentence-transformers/all-MiniLM-L6-v2
chunk_size: 500
chunk_overlap: 80
initial_top_k: 5
max_top_k: 20
similarity_threshold: 0.55
confidence_threshold: 0.65
random_seed: 42
```

The values above are placeholders for the first pipeline run, not final research settings. Tune them on validation data and freeze them before test evaluation.

---

## 5. Phase 2 — Understand, download and prepare datasets

### 5.1 What each benchmark contributes

| Dataset | Contains | Use in this project | Important limitation |
| --- | --- | --- | --- |
| SQuAD 2.0 | Questions, Wikipedia context paragraphs, answers and unanswerable examples. | Start here: context provides an initial evidence corpus; answerability supports abstention tests. | Avoid placing the exact answer paragraph in the index for a query if the experiment is meant to test retrieval on unseen passages. |
| Natural Questions Open | Natural questions and short answer annotations in its open format. | Evaluate questions that resemble naturally occurring information needs. | It does not provide a complete passage corpus. Pair it with a separately documented corpus, such as a compatible Wikipedia snapshot. |

Do not confuse dataset size with corpus size. A question-answer dataset is an evaluation set. A retrieval system also needs a collection of searchable passages. NQ-Open questions alone are not a searchable knowledge base.

### 5.2 Obtain the official data

- **SQuAD 2.0:** use the official Stanford SQuAD explorer/download page. Keep the original train and dev JSON files.
- **NQ-Open:** use the `natural-questions/nq_open` folder in Google's research dataset repository. Start with `NQ-open.train.jsonl` and `NQ-open.dev.jsonl`; do not download the EfficientQA sample/no-annotation variants unless a specific experiment requires them.
- Read the dataset README and license. Record source URL, access date, version/commit, license and file checksum.

### 5.3 Store raw data unchanged

```text
data/
├── raw/
│   ├── squad_v2/
│   │   ├── train-v2.0.json
│   │   └── dev-v2.0.json
│   └── nq_open/
│       ├── NQ-open.train.jsonl
│       └── NQ-open.dev.jsonl
└── processed/
    ├── squad_v2/
    └── nq_open/
```

Never edit the downloaded raw files. Write scripts that transform raw data into normalized records. This makes preprocessing repeatable.

### 5.4 Define one normalized question format

```json
{
    "example_id": "source-specific-id",
    "dataset": "squad_v2",
    "split": "train",
    "question": "Who wrote ...?",
    "answers": ["..."],
    "is_answerable": true,
    "evidence_ids": ["paragraph-or-passage-id"],
    "source_metadata": {"article_title": "..."}
}
```

For SQuAD, preserve the question ID, paragraph/context text, answer strings and the impossible/unanswerable flag. For NQ-Open, preserve its original ID if present, question and all accepted answer strings. Do not invent a passage ID where the source has none.

### 5.5 Split policy

- Preserve official train and development/validation files.
- Create a test set only through a documented split policy or use a clearly identified official test set when one exists for the chosen dataset configuration.
- Never tune thresholds, weights, chunk size or prompts on the final test set.
- If you create a subset, use a fixed random seed and save the selected record IDs.

### 5.6 Dataset validation

```python
# Pseudocode for every normalized record
assert record["example_id"]
assert record["question"].strip()
assert isinstance(record["answers"], list)
assert record["split"] in {"train", "validation", "test"}
```

Produce a dataset report containing record counts per split, answerable/unanswerable counts where available, empty records removed, duplicate IDs, average question length and license/source information.

### 5.7 Prevent evaluation leakage

For SQuAD, a question is paired with a known context paragraph. If the goal is to evaluate retrieval, build the corpus from permitted contexts and record exactly how the query's supporting paragraph is included. A useful strict test is to index the full permitted corpus and measure whether the supporting paragraph is retrieved. Do not silently give the generator the gold paragraph when retrieval failed.

For NQ-Open, select and freeze a separate passage corpus. Document its snapshot/version, extraction rules, chunking and mapping from answer annotations to supporting evidence. If no reliable gold passage mapping is available, report answer quality separately from evidence retrieval metrics.

### Checkpoint

- Raw files are preserved and have recorded checksums.
- Normalized JSONL records validate against a schema.
- Splits and IDs are reproducible.
- Dataset limitations and corpus construction are documented.

---

## 6. Phase 3 — Build document ingestion and chunking

### 6.1 Define the ingestion pipeline

```text
file upload
   -> validate extension, MIME type and size
   -> generate safe internal document ID
   -> extract text (PDF or TXT)
   -> normalize whitespace and control characters
   -> detect empty / unreadable output
   -> split into chunks with overlap
   -> attach metadata
   -> return processing report
```

### 6.2 File validation and safety

- Accept only PDF and TXT initially, matching the SRS.
- Set a configurable upload size limit. Reject unsupported extensions and mismatched file content.
- Generate your own document ID and safe storage name; never trust a user-supplied path.
- Do not execute or interpret uploaded content as code.
- For PDFs, detect image-only/scanned pages. OCR is a future enhancement unless explicitly added to scope.

### 6.3 Extract PDF text with PyMuPDF

```python
import fitz

def extract_pdf(path: str) -> list[dict]:
    doc = fitz.open(path)
    pages = []
    for page_number, page in enumerate(doc, start=1):
        text = page.get_text("text")
        pages.append({
            "page_number": page_number,
            "text": text or ""
        })
    return pages
```

For TXT, read using an explicit encoding policy such as UTF-8 and handle decoding errors clearly. Keep page numbers as null for plain text.

### 6.4 Normalize without changing meaning

```python
import re

def clean_text(text: str) -> str:
    text = text.replace("\\x00", " ")
    text = text.replace("\\r\\n", "\\n")
    text = re.sub(r"[ \\t]+", " ", text)
    text = re.sub(r"\\n{3,}", "\\n\\n", text)
    return text.strip()
```

*(Note: The source PDF prints double backslashes in the string and regex literals above; in Python source code, single backslashes `\x00`, `\r\n`, `\n`, `\t` are typically intended.)*

Do not remove punctuation, numbers, headings, units, negation words or table labels indiscriminately. These may carry answer-critical meaning.

### 6.5 Chunking

A chunk should be small enough for retrieval and the LLM context window, but large enough to preserve the meaning of the passage. Start with a character-based or token-aware chunker and compare settings on validation data.

| Setting | Initial trial range | How to choose |
| --- | --- | --- |
| Chunk size | 300–700 tokens | Measure retrieval recall and answer support. |
| Overlap | 50–120 tokens | Preserve boundary context without excessive duplication. |
| Separators | Paragraph, newline, sentence | Prefer natural boundaries before forced splitting. |
| Metadata | `document_id`, `chunk_id`, `page`, `offsets`, `title` | Preserve traceability to the original source. |

```python
def make_chunks(text, max_chars=2200, overlap=300):
    # Simple starter implementation. A token-aware chunker is preferable
    # once the baseline works.
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        piece = text[start:end].strip()
        if piece:
            chunks.append({"text": piece, "start": start, "end": end})
        if end == len(text):
            break
        start = max(0, end - overlap)
    return chunks
```

The code is intentionally a simple first implementation. Improve it to split on paragraph/sentence boundaries and avoid creating chunks that contain only whitespace. Record the exact chunker version and parameters in every experiment.

### 6.6 Deduplication

Compute a stable hash of normalized chunk text. Exact duplicates can be removed or linked to one canonical chunk, but retain source provenance. Near-duplicate detection is a separate experiment; do not let duplicate copies artificially inflate evidence agreement.

### 6.7 Ingestion tests

- A valid PDF produces page text and page numbers.
- A TXT file produces text with null page numbers.
- An empty or scanned-only PDF produces a clear warning/status.
- Invalid file type, oversized file and corrupt PDF are rejected safely.
- Chunk metadata points back to the correct document and page.

---

## 7. Phase 4 — Generate embeddings and build the FAISS index

### 7.1 Load one embedding model

```python
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
model = SentenceTransformer(MODEL_NAME)

def embed_texts(texts: list[str]):
    vectors = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )
    return vectors.astype("float32")
```

Use the same model and preprocessing for both document chunks and questions. Save the exact model identifier and revision. Do not mix vectors from different embedding models in one index.

### 7.2 Understand cosine similarity and FAISS

With L2-normalized vectors, inner product equals cosine similarity. This is a convenient setup for a cosine-like score:

```python
import faiss
import numpy as np

vectors = embed_texts(chunk_texts)
dimension = vectors.shape[1]

index = faiss.IndexFlatIP(dimension)
index.add(vectors)

query_vector = embed_texts([question])
scores, ids = index.search(query_vector, k=5)
```

If you use `IndexFlatL2` instead, the returned values are distances (lower is closer), not cosine similarities (higher is better). Do not compare an L2 distance directly to a similarity threshold.

### 7.3 Keep a stable mapping from vector row to chunk

```python
# Save alongside the FAISS index, in exactly the same row order.
chunk_store = [
    {
      "chunk_id": "doc123_chunk004",
      "document_id": "doc123",
      "text": "...",
      "page_number": 4,
      "metadata": {}
    }
]
```

FAISS returns integer row IDs. Your application must map each row ID to the matching chunk record. Validate that `index.ntotal` equals the metadata record count before serving queries.

### 7.4 Persist the index and metadata

```python
faiss.write_index(index, "artifacts/indexes/main.faiss")

# Store chunk metadata in JSONL or a database.
# Keep the index and metadata versioned together.
```

On startup, load the matching index and metadata. Store an index manifest containing embedding model/revision, vector dimension, normalization setting, chunker version, corpus checksum, creation timestamp and number of vectors.

### 7.5 Deletion and rebuild

FAISS Flat indexes are straightforward for a first version but do not automatically solve document-level deletion with arbitrary metadata. For reliable document deletion, either use an ID-mapped index with supported removal semantics or rebuild the index from all remaining chunks. The SRS requires that deleted documents cannot continue appearing in retrieval.

### Checkpoint

- Embedding output shape is `[number_of_chunks, embedding_dimension]`.
- All vectors are float32 and normalized if using `IndexFlatIP` for cosine similarity.
- A query retrieves expected chunk IDs and text.
- Saved index can be loaded in a new process with the correct metadata.

---

## 8. Phase 5 — Implement and test semantic retrieval

### 8.1 Retrieval contract

Make retrieval return a consistent object, regardless of whether the source is an uploaded document or a benchmark corpus.

```python
Evidence = {
  "chunk_id": str,
  "document_id": str,
  "text": str,
  "score": float,
  "rank": int,
  "page_number": int | None,
  "metadata": dict
}
```

### 8.2 Implement search

```python
def search(query: str, top_k: int = 5) -> list[dict]:
    q = embed_texts([query])
    scores, row_ids = index.search(q, top_k)

    results = []
    for rank, (score, row_id) in enumerate(
        zip(scores[0], row_ids[0]), start=1
    ):
        if row_id < 0:
            continue
        chunk = chunk_store[int(row_id)]
        results.append({
            **chunk,
            "score": float(score),
            "rank": rank
        })
    return results
```

### 8.3 Evaluate retrieval before adding an LLM

Use known relevant passage IDs where the dataset provides them. For each query, calculate whether one or more gold evidence passages appear in the top K. Report Recall@K, Precision@K and MRR where relevance labels are available.

Recall@K = relevant retrieved items in top K / all relevant items. Precision@K = relevant retrieved items in top K / K. Reciprocal rank = 1 / rank of first relevant item; MRR is the mean reciprocal rank over queries.

### 8.4 Retrieval unit tests

- Known query returns its expected evidence in top K.
- Empty query is rejected before embedding.
- K=0, negative K and K larger than index size are handled safely.
- Unknown FAISS row IDs are ignored or treated as index corruption.
- The score direction and scale are verified with hand-checkable vectors.

---

## 9. Phase 6 — Build Traditional RAG

### 9.1 Pipeline

```text
question
  -> embed question
  -> retrieve top K chunks
  -> format retrieved chunks as context
  -> send question + context + grounding instructions to LLM
  -> return answer and source chunk IDs
```

### 9.2 LLM adapter

Keep the model behind a small interface so you can change models without changing retrieval logic. Select a small pretrained instruction model only after measuring its RAM/VRAM, context length, output quality and latency on your hardware.

```python
class Generator:
    def generate(self, question: str, evidence: list[dict]) -> dict:
        raise NotImplementedError
```

### 9.3 Grounding prompt

```text
SYSTEM:
You answer questions using only the evidence supplied below.
If the evidence does not contain the answer, say that the available
evidence is insufficient. Do not use outside knowledge.
Cite supporting evidence IDs for factual statements.
Do not invent sources.

USER:
Question: {question}

Evidence:
[E1] {passage_1}
[E2] {passage_2}
...
```

The prompt is a guardrail, not a guarantee. Evaluate whether generated claims are actually supported. Keep the exact prompt version in experiment logs.

### 9.4 Response schema

```json
{
    "answer": "The answer text...",
    "abstained": false,
    "sources": [
       {"chunk_id": "doc123_chunk004", "page_number": 4}
    ],
    "strategy": "traditional_rag",
    "timings_ms": {
       "retrieval": 12,
       "generation": 850,
       "total": 870
    }
}
```

### 9.5 Baseline checks

- The model receives only retrieved context, not hidden gold answers.
- Every source ID maps to a real retrieved chunk.
- The response handles insufficient evidence without fabricating a citation.
- Measure generation latency separately from retrieval latency.

---

## 10. Phase 7 — Build fixed similarity-threshold RAG

This is the second baseline. It must remain simple and fixed so that the experiment isolates the effect of similarity-only filtering.

### 10.1 Decision rule

```python
evidence = retrieve(question, top_k=K)
accepted = [e for e in evidence if e["score"] >= SIMILARITY_THRESHOLD]

if len(accepted) == 0:
    return insufficient_evidence_result()
else:
    return generate_answer(question, accepted)
```

### 10.2 Select a threshold correctly

- Collect similarity scores for relevant and irrelevant retrieved passages on the validation split.
- Evaluate a threshold grid rather than guessing one value.
- Choose a threshold based on a predeclared validation objective, such as answer support vs coverage trade-off.
- Freeze the selected threshold before the test set.

Similarity scores depend on the embedding model, normalization, index metric and corpus. A threshold of 0.55 is not universal. Record the score definition and metric.

### 10.3 Compare fairly

Traditional RAG and fixed-threshold RAG must use the same corpus, embeddings, LLM, prompt, context budget, query set and test split. The only intended difference is the fixed similarity gate.

---

## 11. Phase 8 — Design the confidence-scoring engine

This phase is the core research contribution. Implement each indicator separately, write unit tests for each, and expose its score and diagnostic explanation. Avoid one large function that hides the reasoning.

### 11.1 Semantic similarity (S)

Aggregate normalized query-to-evidence similarity scores. A simple initial feature is the mean or weighted mean of the top retrieved similarities. Test alternatives such as top score, mean top-3 and score spread. Normalize and document the chosen function.

```text
S = mean(top_n_normalized_similarity_scores)
```

### 11.2 Evidence relevance (R)

Similarity is not relevance. A passage can discuss the same subject but fail to answer the question. Start with a relevance classifier or cross-encoder that scores query-passage pairs. If a learned model is unavailable, use a documented LLM-based evaluator only as a prototype and validate its judgments against human-labelled examples.

```text
R = mean(relevance_score(question, passage) for passage in evidence)
```

### 11.3 Evidence agreement (A)

Measure whether independent passages support compatible answer facts. A basic prototype can compare extracted answer propositions or use a natural-language inference model to identify entailment/contradiction between evidence pairs. Do not count duplicate passages as independent agreement.

- Exact duplicate and near-duplicate passages should be collapsed or down-weighted.
- Contradictory passages should reduce agreement or trigger a conflict flag.
- When only one passage exists, agreement is unknown or handled by an explicitly documented policy—not automatically perfect.

### 11.4 Evidence coverage (C)

Coverage measures whether the evidence addresses the distinct requirements of the question. For multi-part questions, identify the required facets and estimate which are supported. A simple first implementation may decompose a question into sub-questions or required entities/relations, then calculate the fraction supported by retrieved evidence.

```text
C = supported_question_facets / total_required_question_facets
```

### 11.5 Retrieval consistency (Q)

Test whether relevant evidence remains stable under controlled retrieval changes, such as small variations in K or a fixed query paraphrase set. One possible measure is Jaccard overlap of retrieved chunk-ID sets. High consistency alone is not proof of correctness, so it should be interpreted alongside relevance and coverage.

```text
J(A, B) = size(intersection(A, B)) / size(union(A, B))
Q = mean pairwise Jaccard overlap across controlled retrieval runs
```

### 11.6 Normalize all indicators

Every component must have a documented range, direction and missing-value policy. Convert raw values to [0,1] using validation-set transformations or model outputs with known bounds. Never normalize using test-set statistics.

### 11.7 Composite confidence

```python
def combine(S, R, A, C, Q, weights):
    assert all(0.0 <= x <= 1.0 for x in [S, R, A, C, Q])
    assert all(w >= 0.0 for w in weights)
    assert abs(sum(weights) - 1.0) < 1e-6
    return (
        weights[0] * S +
        weights[1] * R +
        weights[2] * A +
        weights[3] * C +
        weights[4] * Q
    )
```

### 11.8 Weight selection

- Define a validation target, such as whether evidence is sufficient to answer correctly with support.
- Compare equal weights with a small, predeclared set of alternatives or a constrained validation procedure.
- Avoid overfitting many weights to a small validation set.
- Freeze weights and all component transformations before final test evaluation.

### 11.9 Confidence result object

```json
{
    "overall": 0.71,
    "components": {
       "semantic_similarity": 0.82,
       "relevance": 0.75,
       "agreement": 0.70,
       "coverage": 0.60,
       "consistency": 0.68
    },
    "status": "review_or_retrieve_more",
    "reasons": [
       "Question coverage is incomplete",
       "One evidence pair is contradictory"
    ]
}
```

Do not display a score such as 0.71 as '71% probability of being correct' unless you have calibrated it against a clearly defined correctness event and validated that calibration.

---

## 12. Phase 9 — Implement adaptive retrieval and abstention

### 12.1 Controller inputs

- Current evidence set and confidence result.
- Current retrieved count `K` and maximum `Kmax`.
- Acceptance threshold `T`, selected on validation data.
- Maximum retrieval rounds and a set of already-seen chunk IDs.
- Optional bounded threshold adjustment rule.

### 12.2 Decision logic

```python
evidence = retrieve(question, top_k=initial_k)
seen = {item["chunk_id"] for item in evidence}

for round_number in range(max_rounds + 1):
    confidence = confidence_engine.score(question, evidence)

    if evidence_is_sufficient(confidence):
        return accept(evidence, confidence)

    if len(evidence) >= max_k or round_number == max_rounds:
        return abstain(evidence, confidence)

    new_k = min(max_k, max(len(evidence) + step, len(evidence) * 2))
    candidates = retrieve(question, top_k=new_k)

    new_items = [x for x in candidates if x["chunk_id"] not in seen]
    if not new_items:
        return abstain(evidence, confidence)

    evidence.extend(new_items)
    seen.update(x["chunk_id"] for x in new_items)

return abstain(evidence, confidence)
```

This is a bounded controller outline. Implement the exact retrieval API carefully: some indexes return the top K from scratch rather than only new items. Merge by chunk ID, maintain rank/score and prevent duplicates.

### 12.3 Evidence sufficiency is not only one number

Use a documented acceptance rule. For example, require overall confidence above T and impose minimum safeguards for relevance and coverage. This prevents a very high similarity score from masking poor coverage or contradictory evidence. Tune the rule only on validation data.

### 12.4 Threshold adaptation

Start with a fixed acceptance threshold plus bounded retrieval expansion. Add dynamic threshold adjustment only after the fixed controller works. If a dynamic threshold is added, specify exactly which evidence/query characteristics change it, the minimum and maximum bounds, and why. Compare it experimentally against fixed thresholds.

### 12.5 Abstention response

```json
{
    "answer": "I cannot answer reliably from the available evidence.",
    "abstained": true,
    "evidence_status": "insufficient",
    "confidence": {...},
    "sources": [...],
    "reason": "The retrieved passages do not cover all parts of the question."
}
```

### 12.6 Mandatory controller tests

- High-quality sufficient evidence is accepted.
- Low-quality evidence triggers another retrieval round.
- Additional evidence raises confidence and allows acceptance.
- Confidence remains low at `Kmax` and causes abstention.
- Duplicate retrieval results do not cause an infinite loop.
- Maximum rounds and maximum `K` are always respected.
- A contradiction or poor coverage can block acceptance even when similarity is high.

---

## 13. Phase 10 — Grounded LLM generation and citations

### 13.1 Only accepted evidence reaches the answer generator

Traditional RAG passes its top-K context by design. Fixed-threshold RAG passes only accepted passages. Confidence-aware RAG passes evidence only after its sufficiency decision. Keep these differences explicit in the code and experiment logs.

### 13.2 Build source-aware context

```python
def format_context(evidence):
    blocks = []
    for i, item in enumerate(evidence, start=1):
        source = (
            f"document={item['document_id']}, "
            f"page={item.get('page_number')}, "
            f"chunk={item['chunk_id']}"
        )
        blocks.append(f"[E{i}] {source}\n{item['text']}")
    return "\n\n".join(blocks)
```

### 13.3 Validate citations

- The model may cite only evidence IDs included in its prompt.
- Reject or flag unknown citation IDs.
- Return source metadata from your own evidence objects, not from model-generated filenames.
- For every answer, preserve the retrieved passages used for generation in the query result.

### 13.4 Measure answer support

A generated answer may be fluent and still unsupported. Create a support evaluation procedure: split answers into factual claims and check whether each claim is entailed by at least one cited passage. Use human review for a sample and report the method/limitations of any automated evaluator.

---

## 14. Phase 11 — Evaluation and research experiments

### 14.1 Build one shared evaluation harness

The evaluator should take a dataset split, strategy name and experiment configuration, run every query, save raw predictions and evidence, then compute metrics. Do not implement a different evaluator for each strategy.

```python
for example in test_examples:
    result = selected_strategy.run(example["question"])
    save_prediction(example_id=example["example_id"], result=result)

metrics = evaluate_saved_predictions(
    predictions_path=...,
    references_path=...,
    evidence_labels_path=...
)
```

### 14.2 Metric groups

| Group | Metric | Interpretation / caution |
| --- | --- | --- |
| Retrieval | Recall@K | Fraction of known relevant evidence retrieved in top K. |
| Retrieval | Precision@K | Fraction of top K retrieved evidence that is relevant. |
| Retrieval | MRR | Rewards a relevant passage appearing near the top. |
| Answer quality | Exact Match | Strict normalized answer equality; can under-credit valid paraphrases. |
| Answer quality | Token F1 | Token overlap between prediction and reference. |
| Reliability | Abstention rate | Fraction of questions where system refuses to answer. |
| Reliability | Selective risk | Error rate among questions the system chose to answer. |
| Reliability | Answer support rate | Fraction of answer claims supported by retrieved evidence. |
| Calibration | ECE / Brier | Use only after defining correctness target and calibrating confidence. |
| Efficiency | Latency / context size | Measure retrieval, embedding, generation and total time separately. |

### 14.3 Three main experiments

| Experiment | Configuration | Keep identical |
| --- | --- | --- |
| E1 Traditional | Top-K retrieval, then generation. | Corpus, model, prompt, query set, context budget, hardware. |
| E2 Fixed threshold | Top-K retrieval, filter with fixed threshold, then generation/abstention. | Same as E1 plus same retrieval score definition. |
| E3 Confidence-aware | Five indicators, adaptive retrieval, sufficiency gate and abstention. | Same corpus, embedding model, LLM and evaluation queries. |

### 14.4 Ablation studies

Run the full confidence-aware method, then remove one component at a time while keeping the rest fixed:

- Without semantic similarity (S).
- Without evidence relevance (R).
- Without evidence agreement (A).
- Without evidence coverage (C).
- Without retrieval consistency (Q).
- Without adaptive thresholding/retrieval expansion.
- Without evidence-based abstention.

### 14.5 Robustness tests from the SRS

- Irrelevant retrieved context.
- Contradictory evidence.
- Insufficient evidence.
- Highly similar but non-answering passages.
- Duplicate passages.
- Unanswerable questions.
- Different retrieval thresholds.

### 14.6 Calibration procedure

Define a binary target such as `answer_supported_and_correct = 1` only when a predeclared correctness and support rule is satisfied. Fit a calibration mapping (for example, logistic/Platt or isotonic calibration) on a dedicated calibration/validation portion. Evaluate ECE and Brier on untouched test data. Report binning choices, sample counts and calibration method.

### 14.7 Statistical reporting

- Use multiple runs when randomness exists; record every seed.
- Report mean, standard deviation, number of runs and exact split.
- Use an appropriate paired statistical test if claiming significance.
- Report negative or inconclusive results honestly.

### 14.8 Experiment output structure

```text
experiments/runs/2026-01-01_run-001/
├── config.yaml
├── environment.txt
├── predictions.jsonl
├── retrieved_evidence.jsonl
├── metrics.json
├── timings.json
└── notes.md
```

---

## 15. Phase 12 — Build the FastAPI backend

### 15.1 Start the application

```python
# backend/app/main.py
from fastapi import FastAPI
from app.api.routes_documents import router as documents_router
from app.api.routes_query import router as query_router
from app.api.routes_experiments import router as experiments_router

app = FastAPI(title="Confidence-Aware RAG API", version="1.0.0")

@app.get("/api/health")
def health():
    return {"status": "ok"}

app.include_router(documents_router, prefix="/api")
app.include_router(query_router, prefix="/api")
app.include_router(experiments_router, prefix="/api")

# Run from backend directory after package setup
# uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

### 15.2 API endpoints required by the SRS

| Method | Endpoint | Expected purpose |
| --- | --- | --- |
| GET | `/api/health` | Health check. |
| POST | `/api/documents/upload` | Validate and upload PDF/TXT. |
| GET | `/api/documents` | List documents and processing status. |
| DELETE | `/api/documents/{id}` | Delete document and its searchable chunks. |
| POST | `/api/documents/index` | Process selected documents and build/update index. |
| POST | `/api/query` | Run a question using selected retrieval strategy. |
| GET | `/api/experiments` | List recorded experiments. |
| POST | `/api/experiments/run` | Start an evaluation run. |
| GET | `/api/experiments/{id}` | Fetch experiment status/results. |

### 15.3 Query request schema

```json
{
    "question": "What does the document say about ...?",
    "strategy": "confidence_aware",
    "collection_id": "default",
    "top_k": 5,
    "include_debug": true
}
```

### 15.4 Query response schema

```json
{
    "query_id": "uuid",
    "strategy": "confidence_aware",
    "answer": "...",
    "abstained": false,
    "confidence": {
       "overall": 0.72,
       "semantic_similarity": 0.80,
       "relevance": 0.74,
       "agreement": 0.70,
       "coverage": 0.65,
       "consistency": 0.69
    },
    "sources": [
       {
         "document_id": "doc1",
         "filename": "guide.pdf",
         "page_number": 2,
         "chunk_id": "doc1_chunk_03",
         "passage": "..."
       }
    ],
    "retrieval_rounds": 2,
    "timings_ms": {"retrieval": 30, "generation": 900, "total": 950}
}
```

*Numbers above are illustrative schema examples, not benchmark results.*

### 15.5 Error handling

- Return `400` for invalid input, `404` for unknown document/experiment, `413` for oversized upload and `500` only for unexpected server errors.
- Return a safe, understandable error message; keep stack traces in server logs, not API responses.
- Validate strategy names and numeric bounds.
- Avoid loading the embedding model or LLM for every request; initialize reusable services once at application startup.

### 15.6 Persistence

PostgreSQL is optional in the SRS. For a prototype, JSON/SQLite may be enough, but the data model should preserve documents, chunks, experiments, experiment results and query logs. If using PostgreSQL, define migrations and indexes. Apply a configurable retention policy to user questions and documents.

---

## 16. Phase 13 — Build the React frontend and integrate

### 16.1 Required pages/sections

| Page | Required content |
| --- | --- |
| Dashboard | Project overview, available collections, recent activity and system status. |
| Document management | Upload PDF/TXT, list files, status, delete and indexing status. |
| Question-answer interface | Question field, strategy selector, answer, abstention state, confidence and sources. |
| Research dashboard | Retrieval, answer quality, confidence, latency, threshold and ablation charts. |

### 16.2 Query experience

- Let the user choose Traditional RAG, Fixed Similarity Threshold or Confidence-Aware RAG.
- Display loading and error states. Disable duplicate submissions while a query is running.
- Show an explicit abstention state; do not display an empty answer as if it were successful.
- Show the overall score and each component score, with a short explanation.
- Show evidence passages with document name, page and chunk ID.
- Keep debug details optional so normal users are not overwhelmed.

### 16.3 Confidence visualization

Use a neutral visual scale with labels such as High, Medium, Low and Insufficient Evidence. The cut-offs must be selected and documented using validation data. Always make the numeric score available for research inspection. Do not use a green 'high confidence' indicator as proof that the answer is factually correct.

### 16.4 Integration sequence

1. Start FastAPI and verify `/api/health`.
2. Connect document upload and display returned document ID.
3. Trigger indexing and display processing status.
4. Submit a query using Traditional RAG.
5. Add fixed-threshold strategy selection.
6. Add confidence-aware strategy and component score display.
7. Add experiment list and results charts.
8. Test failure states and empty collections.

### 16.5 Research dashboard charts

- Recall@K / Precision@K / MRR by strategy.
- Exact Match and token F1 by strategy.
- Abstention rate and selective risk.
- Latency and context size.
- Confidence distribution and calibration plot.
- Ablation comparison and threshold sensitivity.

---

## 17. Phase 14 — Testing, optimization and reproducibility

### 17.1 Unit tests

| Module | Test examples |
| --- | --- |
| Extraction | Valid PDF, TXT, corrupt PDF, empty PDF, unsupported type. |
| Chunking | No empty chunks, overlap correct, metadata preserved. |
| Embedding | Correct dimension, float32, normalized when configured. |
| FAISS | Correct row-to-chunk mapping, save/load, invalid K. |
| Confidence | Each component range, weight sum, missing evidence policy. |
| Adaptive | Accept, expand, stop at `Kmax`, deduplicate, abstain. |
| Generation | Prompt contains accepted evidence; unknown citations rejected. |
| Metrics | Hand-calculated examples match implementation. |

### 17.2 Integration tests

- Upload → extraction → chunking → embedding → index → query.
- Query → retrieval → confidence → adaptive decision → generation.
- Backend response → frontend rendering.
- Document deletion → index rebuild/removal → deleted content no longer retrievable.

### 17.3 System tests

Test valid and invalid documents, relevant/unanswerable questions, irrelevant and contradictory context, duplicates, large collections, model failures, retrieval timeouts and malformed configurations.

### 17.4 Performance optimization

- Cache document embeddings and avoid re-embedding unchanged content.
- Load the embedding model and LLM once per process where feasible.
- Persist FAISS indexes and avoid rebuilding on every query.
- Measure retrieval, embedding, generation and total latency separately.
- Limit context length and retrieval rounds.
- Benchmark CPU mode; add GPU acceleration only when the environment supports it.

### 17.5 Reproducibility checklist

- Pin package versions and record Python, OS and hardware.
- Record dataset source/version, checksums, IDs and split.
- Record embedding model, LLM, prompt, chunker and index settings.
- Record random seeds, thresholds, weights and calibration method.
- Save raw predictions, retrieved evidence, configs, metrics and plots.
- Never edit raw experiment output manually.

---

## 18. Phase 15 — Research paper, demo and final delivery

### 18.1 Suggested research paper structure (6–8 pages)

| Section | What to write |
| --- | --- |
| Abstract | Problem, proposed method, experiment setup, measured result and limitation. |
| Introduction | Why similarity-only retrieval can fail; project motivation and research question. |
| Related work | RAG, retrieval evaluation, evidence quality, uncertainty, abstention and calibration. |
| Methodology | Three strategies, five indicators, score formula, adaptive controller and calibration. |
| Experimental setup | Datasets, corpus, splits, models, chunking, parameters, hardware and metrics. |
| Results | Comparative tables, confidence/latency plots, ablation and robustness. |
| Discussion | What improved, what did not, failure cases and limitations. |
| Conclusion | Evidence-based summary and carefully bounded future work. |

### 18.2 Final demonstration sequence

- Show the document upload and indexing workflow.
- Ask a question with clear supporting evidence and compare all three strategies.
- Show a high-similarity but non-answering or irrelevant passage example.
- Show a multi-part question with incomplete coverage.
- Show contradictory or duplicate evidence handling.
- Show an unanswerable question and the abstention response.
- Open the research dashboard and explain the measured comparisons.

### 18.3 Required final deliverables

- Complete working application.
- Dataset collection and preprocessing scripts.
- FAISS retrieval system and persisted index creation scripts.
- Traditional RAG and fixed-threshold baselines.
- Five-indicator confidence engine.
- Adaptive retrieval and evidence-based abstention.
- Comparative evaluation, ablation study and performance visualizations.
- Reproducible experiment configs and raw outputs.
- GitHub repository with technical documentation.
- Research manuscript of approximately 6–8 pages.
- Final demonstration and presentation.

---

## 19. Five-member work division and 16-week schedule

| Member | Ownership | Deliverables |
| --- | --- | --- |
| 1 — Dataset & research | Literature review, dataset acquisition, schema, preprocessing and corpus documentation. | Dataset scripts, clean splits, data card, research background. |
| 2 — Embeddings & retrieval | Chunking, Sentence Transformers, FAISS, metadata mapping and retrieval metrics. | Embedding/index pipeline, retrieval tests, Recall@K/Precision@K/MRR. |
| 3 — RAG & LLM | LLM selection/adapter, prompts, answer generation and citations. | Traditional RAG, grounded generation, generation tests. |
| 4 — Confidence engine | Five indicators, composite score, adaptive retrieval and abstention. | Confidence module, thresholds/weights procedure, unit tests. |
| 5 — Evaluation & integration | Evaluation harness, FastAPI, React and integration coordination. | Metrics, API, frontend, dashboards, end-to-end tests. |

The division is based on the SRS. All members still participate in methodology discussions, code reviews, integration tests, analysis, manuscript writing and the final presentation.

### 16-week schedule

| Weeks | Focus | Exit checkpoint |
| --- | --- | --- |
| 1–2 | Research foundation and system planning. | Research question, literature review, architecture, repository and configs. |
| 3–4 | Dataset preparation. | Validated dataset scripts, preserved splits and corpus plan. |
| 5–6 | Baseline implementation. | Embeddings, FAISS, retrieval evaluation and Traditional RAG. |
| 7–9 | Proposed methodology. | Five indicators, confidence score, adaptive retrieval and abstention. |
| 10–12 | Research experiments. | Three-way comparison, robustness, ablation and metrics. |
| 13–14 | Application integration. | FastAPI, React, dashboard and integration tests. |
| 15–16 | Final validation. | Reproducible runs, paper, demo and final release. |

### Team integration rules

- Agree on shared data schemas before parallel implementation.
- Each module owner publishes function signatures and sample inputs/outputs.
- Merge into `develop` frequently; avoid one large last-minute merge.
- Do not let frontend/API work block core experiments; use mocked API responses until services are ready.
- Assign one integration owner to resolve interface conflicts, not to rewrite everyone else's modules.

---

## 20. API contract, configuration and acceptance checklist

### 20.1 Shared configuration fields

| Group | Fields to record |
| --- | --- |
| Data | `dataset_name`, `dataset_version`, `split`, `corpus_id`, `corpus_checksum`, `sample_ids` |
| Chunking | `chunker_version`, `chunk_size`, `overlap`, `separators`, `token_limit` |
| Embedding | `model_id`, `revision`, `normalize_embeddings`, `dimension` |
| Index | FAISS index type, metric, build timestamp, vector count |
| Generation | LLM ID/revision, prompt version, max tokens, temperature, context budget |
| Strategy | strategy name, `top_k`, similarity threshold, confidence threshold, `max_k`, max rounds |
| Confidence | indicator implementations, normalization, weights, missing-value policy |
| Calibration | target definition, calibration method, calibration split and parameters |
| Runtime | Python/package versions, OS, CPU/GPU, random seed |

### 20.2 Functional acceptance checklist

- [ ] Users can upload and process supported PDF and TXT documents.
- [ ] Text extraction failures are reported.
- [ ] Chunks retain document/page/chunk metadata.
- [ ] Embeddings are generated and stored in FAISS.
- [ ] Index persistence and loading work.
- [ ] Users can submit natural-language questions.
- [ ] All three retrieval approaches execute.
- [ ] The confidence engine reports five component scores and the composite score.
- [ ] Adaptive retrieval performs bounded expansion.
- [ ] Insufficient evidence triggers abstention.
- [ ] Generated answers include verifiable source references.
- [ ] Evaluation scripts produce required metrics.
- [ ] Experiment configurations and results can be reproduced.

### 20.3 Research quality checklist

- [ ] Same benchmark queries, corpus, models and context limits are used for fair comparison.
- [ ] Validation data is used for parameter selection; test data is held out.
- [ ] Retrieval metrics are reported only where relevance labels exist.
- [ ] Calibration is performed before ECE/Brier interpretation.
- [ ] Duplicate evidence does not inflate agreement.
- [ ] Contradictions, incomplete coverage and unanswerable questions are tested.
- [ ] Every research claim is supported by actual experimental output.

---

## Appendix A — Minimal code contracts

### A.1 Evidence and result models

```python
from pydantic import BaseModel, Field
from typing import Any

class Evidence(BaseModel):
    chunk_id: str
    document_id: str
    text: str
    score: float
    rank: int
    page_number: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

class ConfidenceComponents(BaseModel):
    semantic_similarity: float
    relevance: float
    agreement: float
    coverage: float
    consistency: float
    overall: float

class QueryResult(BaseModel):
    question: str
    strategy: str
    answer: str
    abstained: bool
    sources: list[Evidence]
    confidence: ConfidenceComponents | None = None
```

### A.2 Strategy interface

```python
class RetrievalStrategy:
    name = "base"

    def run(self, question, retriever, generator):
        raise NotImplementedError

class TraditionalRAG(RetrievalStrategy):
    name = "traditional_rag"

    def run(self, question, retriever, generator):
        evidence = retriever.search(question, top_k=5)
        return generator.generate(question, evidence)

class ThresholdRAG(RetrievalStrategy):
    name = "threshold_rag"

    def __init__(self, threshold):
        self.threshold = threshold

    def run(self, question, retriever, generator):
        evidence = retriever.search(question, top_k=5)
        accepted = [e for e in evidence if e.score >= self.threshold]
        if not accepted:
            return {"answer": "", "abstained": True, "sources": evidence}
        return generator.generate(question, accepted)
```

### A.3 Suggested pytest test names

```python
def test_pdf_extraction_returns_page_numbers(): ...
def test_chunker_preserves_source_metadata(): ...
def test_embedding_dimension_matches_index(): ...
def test_faiss_row_maps_to_correct_chunk(): ...
def test_similarity_score_direction_is_correct(): ...
def test_confidence_weights_sum_to_one(): ...
def test_duplicate_passages_do_not_inflate_agreement(): ...
def test_low_coverage_blocks_acceptance(): ...
def test_adaptive_retrieval_stops_at_max_k(): ...
def test_insufficient_evidence_abstains(): ...
def test_unknown_citation_is_rejected(): ...
def test_deleted_document_is_not_retrievable(): ...
```

---

## Appendix B — Common problems and troubleshooting

| Problem | Likely cause | What to check |
| --- | --- | --- |
| FAISS scores look reversed | L2 distance used as if it were similarity. | Confirm index metric; for cosine-like inner product, normalize vectors and use `IndexFlatIP`. |
| Retrieved text does not match returned ID | Metadata order differs from FAISS vector order. | Rebuild index and metadata together; verify `index.ntotal`. |
| Model runs out of RAM | Embedding batch too large or LLM too large. | Reduce batch size, use smaller model, CPU-safe settings and shorter context. |
| All confidence scores are high | Normalization is wrong or indicators are not discriminative. | Inspect raw values and labeled validation examples; test irrelevant/non-answering evidence. |
| Duplicates inflate agreement | Agreement treats repeated copies as independent evidence. | Deduplicate or group by canonical source before scoring. |
| Threshold rejects almost everything | Threshold is not calibrated for current score distribution. | Plot validation score distributions and select on validation data. |
| Adaptive loop never ends | No max-round bound or duplicate detection. | Enforce max rounds, max K and seen chunk IDs. |
| NQ-Open retrieval quality is poor | Question-answer file has no full passage corpus. | Build and document a separate corpus and evidence mapping. |
| Answer cites nonexistent source | Model-generated IDs are trusted without validation. | Validate IDs against evidence supplied to the generator. |
| Results cannot be reproduced | Missing versions, configs, seeds or data IDs. | Save full run manifest and raw predictions for every run. |

---

## Appendix C — Glossary

| Term | Meaning |
| --- | --- |
| RAG | Retrieval-Augmented Generation: retrieve external evidence and condition an LLM answer on it. |
| Embedding | A numerical vector representing text meaning in a learned vector space. |
| FAISS | A library for efficient similarity search over vectors. |
| Evidence | A retrieved passage used to support or evaluate an answer. |
| Abstention | The system declines to answer because evidence is insufficient or unreliable. |
| Calibration | Mapping a model score to probabilities that match observed correctness frequencies. |
| ECE | Expected Calibration Error; summarizes the gap between confidence and accuracy across bins. |
| Brier Score | Mean squared error between predicted probabilities and binary outcomes. |
| Ablation | An experiment that removes one component to measure its contribution. |
| Selective risk | Error rate among only the examples for which the system chose to answer. |
| MRR | Mean Reciprocal Rank; evaluates how early the first relevant result appears. |

---

## Appendix D — Source specification and implementation notes

Primary requirements source: **Software Requirements Specification (SRS), Confidence-Aware Retrieval-Augmented Generation (RAG), Version 1.0, 32 pages, Academic Year 2026–2027.** This handbook follows its stated scope, functional and non-functional requirements, research methodology, dataset requirements, metrics, API endpoints, technology stack, testing requirements, schedule, team responsibilities and final deliverables.

Where the SRS leaves a method open—such as the exact confidence indicator algorithms, weights, thresholds, LLM selection or chunking values—this handbook provides an initial implementation path. Those choices must be validated and documented by the research team; they are not fixed facts from the SRS.

Dataset note: use the official dataset documentation and licenses when downloading SQuAD 2.0 and Natural Questions Open. Preserve official splits and identify any team-created subset or corpus separately.

> **Final principle:** Build a correct, testable retrieval pipeline first. Add the confidence mechanism only after the baselines work. Make every research claim traceable to a saved experiment, configuration and evaluation result.
