# Confidence-Aware Retrieval-Augmented Generation (RAG)

A research prototype for a question-answering system that evaluates the relevance and reliability of retrieved evidence **before** generating an answer. Rather than relying solely on semantic similarity, the system scores evidence across multiple indicators, performs bounded adaptive retrieval, and abstains when evidence is insufficient.

> **Status:** Early repository setup (scaffolding complete; backend pipeline and experiments not yet implemented).

## Core Approaches Compared

| Strategy | Description |
| --- | --- |
| **E1 — Traditional RAG** | Retrieves top-K chunks and passes them directly to the LLM. |
| **E2 — Fixed Threshold RAG** | Filters retrieved chunks with a fixed similarity threshold before generating or abstaining. |
| **E3 — Confidence-Aware RAG** | Scores retrieved evidence on five indicators, expands retrieval adaptively when needed, and abstains if evidence remains insufficient. |

The five confidence indicators are **Semantic Similarity (`S`)**, **Evidence Relevance (`R`)**, **Evidence Agreement (`A`)**, **Evidence Coverage (`C`)**, and **Retrieval Consistency (`Q`)**, combined as:

```text
Confidence(E, q) = w1·S + w2·R + w3·A + w4·C + w5·Q
```

with non-negative weights summing to `1` (tuned on validation data).

## Tech Stack

- **Backend / ML:** Python 3.10+, PyTorch, Sentence Transformers (`all-MiniLM-L6-v2` starter), FAISS, Hugging Face Transformers, FastAPI
- **Frontend:** React (Vite), Tailwind CSS
- **Evaluation & Testing:** scikit-learn, Evaluate, Matplotlib, Plotly, pytest

## Project Structure

```text
confidence-aware-rag/
├── backend/
│   ├── app/
│   │   ├── api/            # FastAPI route modules
│   │   ├── core/           # Configuration and logging
│   │   ├── schemas/        # Pydantic request/response models
│   │   ├── services/       # Ingestion, chunking, embeddings, retrieval, confidence, adaptive, generation
│   │   └── strategies/     # Traditional, threshold, and confidence-aware pipelines
│   └── tests/              # Unit and integration tests
├── frontend/               # React + Vite + Tailwind web app
├── data/
│   ├── raw/                # Raw benchmark datasets (git-ignored)
│   ├── processed/          # Normalized splits (git-ignored)
│   └── samples/            # Small permitted sample files
├── artifacts/
│   ├── indexes/            # Persisted FAISS indexes (git-ignored)
│   ├── embeddings/         # Cached embeddings (git-ignored)
│   └── models/             # Local model weights/caches (git-ignored)
├── experiments/
│   ├── configs/            # Experiment YAML configs (e.g., base.yaml)
│   ├── runs/               # Raw run outputs (git-ignored)
│   └── reports/            # Summary tables and plots
├── scripts/                # Dataset download, preprocessing, and build scripts
├── docs/                   # Project documentation
├── .gitignore
├── requirements-lock.txt
└── readme.md
```

## Quick Setup

### Python Environment

```bash
source .venv/bin/activate          # Ubuntu / macOS
# .venv\Scripts\activate           # Windows PowerShell
```

Initial placeholder configuration is defined in [experiments/configs/base.yaml](experiments/configs/base.yaml). Do not commit raw datasets, model weights, generated indexes, or `.env` files.

### Frontend

```bash
cd frontend
npm install
npm run dev
```

## Datasets & Evaluation

- **Benchmarks:** SQuAD 2.0 and Natural Questions Open (downloaded separately from official sources; not committed to Git).
- **Metrics:** Recall@K, Precision@K, MRR, Exact Match, Token F1, Abstention Rate, Selective Risk, Answer Support Rate, ECE / Brier Score (after calibration), and latency.

## Documentation

- [Software Requirements Specification (SRS)](docs/SRS_RAG.md)
- [Complete Implementation Handbook](docs/Confidence_Aware_RAG_Implementation_Handbook.md)

## Project Info

- **Duration:** 16 weeks (Academic Year 2026–2027)
- **Team Size:** 5 members
