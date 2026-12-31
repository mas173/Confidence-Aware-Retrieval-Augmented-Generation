# Phase 12 — FastAPI Backend & Persistence (Beginner's Guide)

## What is Phase 12?

Up to Phase 11, our RAG pipeline worked inside Python code and tests. Phase 12 wraps the entire system inside a **complete REST API** with **SQLite persistence** so the React website (Phase 13) — or any tool like `curl` or Postman — can upload documents, build indexes, run all three strategies, and execute experiments!

Think of the backend like a **restaurant**:
- **`main.py` (`create_app`)**: opens the restaurant and sets up CORS so the React app can talk to it.
- **`state.py` (`AppState`)**: keeps the expensive kitchen appliances (embedding model, LLM, FAISS index, database connection) turned **on once** instead of rebuilding them for every single customer!
- **`repository.py` (`MetadataRepository`)**: the restaurant's filing cabinet (SQLite database) storing documents, chunks, experiments, experiment results, and query logs.
- **`routes_documents.py`, `routes_query.py`, `routes_experiments.py`**: the waiters taking HTTP requests and returning clean JSON.

---

## All 9 Required SRS Endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Quick alive/healthy check. |
| `POST` | `/api/documents/upload` | Validate, ingest, store in SQLite, return processing report. |
| `GET` | `/api/documents` | List all uploaded documents + `is_indexed` status. |
| `DELETE` | `/api/documents/{id}` | Delete document, chunks, raw file, AND rebuild FAISS index so deleted content can never appear in search! |
| `POST` | `/api/documents/index` | Embed & index selected (or all) documents into FAISS and mark `is_indexed=True`. |
| `POST` | `/api/query` | Run `traditional_rag`, `threshold_rag`, or `confidence_aware` and log the query. |
| `GET` | `/api/experiments` | List all recorded experiment runs. |
| `POST` | `/api/experiments/run` | Execute an evaluation run, save artifacts, and store summary/metrics in SQLite. |
| `GET` | `/api/experiments/{id}` | Fetch one experiment's config, metrics, and timings (`404` if unknown). |

---

## Files Added / Updated

### 1. Logging: `backend/app/core/logging_config.py`
Source: [logging_config.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/app/core/logging_config.py)

Configures Python's built-in `logging` module with timestamp, level, logger name, and message so detailed stack traces stay safely in **server logs** instead of leaking to users in HTTP responses.

### 2. Shared State: `backend/app/core/state.py`
Source: [state.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/app/core/state.py)

- **`AppState`**: initialized **once** when the app starts (`application.state.rag`). Holds `repository`, `embedding_service`, `generator`, and `vector_store` (automatically loads existing FAISS artifacts if present).
- **`get_retriever()`**: returns a `SemanticRetriever` reusing the loaded model and index, or raises a clear `ValueError` asking the user to upload and index documents first.
- **`get_app_state(request)`**: FastAPI dependency (`Depends(get_app_state)`) handing `AppState` to every route — making it easy for tests to plug in a temporary DB and fake models!

### 3. SQLite Repository: `backend/app/services/repository.py`
Source: [repository.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/app/services/repository.py)

Uses Python's built-in `sqlite3` (zero extra installation!) with `PRAGMA foreign_keys = ON` and parameterized `?` queries (protects against SQL injection!). Creates **5 tables matching SRS §9**:
1. `documents` — file metadata, hashes, warnings, `is_indexed`.
2. `chunks` — chunk text & metadata (`ON DELETE CASCADE` deletes chunks automatically when their document is deleted!).
3. `experiments` — experiment config, dataset, split, strategy, run directory.
4. `experiment_results` — saved `metrics_json` and `timings_json`.
5. `query_logs` — question, strategy, abstention, confidence score, answer, timestamp (supports `prune_old_query_logs(retention_days)` for privacy retention!).

### 4. API Schemas: `backend/app/schemas/api.py`
Source: [api.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/app/schemas/api.py)

Validates incoming requests and outgoing responses:
- `DocumentSummary`, `IndexDocumentsRequest`, `IndexDocumentsResponse`, `DeleteDocumentResponse`
- `QueryRequest` (`question` max 2000 chars, valid `strategy`, `1 <= top_k <= 50`, optional thresholds, `include_debug`)
- `QueryResponse` (clean summary by default; adds `debug` with full evidence + indicator details only when `include_debug=True`!)
- `ExperimentExample`, `ExperimentRunRequest`

### 5. Route Modules (`backend/app/api/`)
- **[routes_documents.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/app/api/routes_documents.py)**: `upload_document`, `list_documents`, `index_documents` (reuses Phase 4's disk embedding cache!), and `delete_document` (removes DB rows, FAISS vectors, and raw file).
- **[routes_query.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/app/api/routes_query.py)**: `_build_strategy()` + `run_query()` returning `400` for blank questions/empty index, logging queries, and translating exceptions cleanly.
- **[routes_experiments.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/app/api/routes_experiments.py)**: `list_experiments`, `start_experiment_run` (reuses Phase 11's `run_experiment()`), and `get_experiment` (`404` if missing).

### 6. App Factory: `backend/app/main.py`
Source: [main.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/app/main.py)

Uses `create_app(state=None)` so production starts `app = create_app()` while tests can inject isolated temp directories and fake models. Enables `CORSMiddleware` for Vite (`http://localhost:5173`).

---

## How to Run the Backend Server

```bash
source .venv/bin/activate
uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

Then open interactive API docs in your browser at `http://127.0.0.1:8000/docs`!

---

## Tests Covering Phase 12

- **[conftest.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/tests/conftest.py)**: isolates the default `app` state to temporary folders so running `pytest` never pollutes `artifacts/`.
- **[test_api.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/tests/test_api.py)** (3 integration tests):
  - Full lifecycle: health → query-before-index `400` → upload 2 docs → list → index → query E1/E2/E3 (with `include_debug=False`/`True`) → check SQLite query logs → delete doc1 → verify doc1 never appears in retrieval → unknown delete `404`.
  - Experiments lifecycle: `POST /api/experiments/run` → `GET /api/experiments` → `GET /api/experiments/{id}` → unknown `404` → `prune_old_query_logs()`.
  - Validation errors: invalid strategy (`422`) and blank question (`400`).
