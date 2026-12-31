# Phase 0 — Development Environment (Beginner's Guide)

## What is Phase 0?

Phase 0 does not contain custom application functions yet. Instead, it sets up the **kitchen** before we start cooking: Python, Git, Node.js, a virtual environment (`.venv`), and all the libraries the project depends on.

Think of it like this:
- **Python** is the language our backend understands.
- **`.venv` (virtual environment)** is a private toolbox just for this project, so installing a tool here will not break other projects on your computer.
- **`requirements-lock.txt`** is a receipt listing the exact version of every Python library installed, so every teammate gets the exact same setup.
- **`frontend/` (`package.json` & `package-lock.json`)** is the separate toolbox for the website built with React and Vite.

---

## Core Python Packages Installed (and Why)

Even though Phase 0 has no `.py` files written by us, every later phase imports these installed packages:

| Package | What it is in plain English | Where we use it |
| --- | --- | --- |
| `torch` (PyTorch) | The math engine that runs neural networks on CPU or GPU. | Powering embedding models and (later) LLMs. |
| `sentence-transformers` | A helper library that turns sentences into lists of numbers ("embeddings") representing meaning. | Phase 4 (`embeddings.py`). |
| `faiss-cpu` (`faiss`) | Facebook AI Similarity Search — a super-fast search engine for finding similar number lists. | Phase 4 (`vector_store.py`). |
| `transformers` / `accelerate` | Hugging Face libraries for downloading and running pretrained AI language models. | Later phases (LLM generation, relevance/NLI models). |
| `fastapi` | A modern Python framework for building web APIs (URLs that accept and return JSON). | Phase 3 (`main.py`, `routes_documents.py`) and later APIs. |
| `uvicorn` | The server program that actually runs FastAPI and listens for HTTP requests. | Starting the backend server. |
| `python-multipart` | Teaches FastAPI how to read uploaded files (`UploadFile`). | Phase 3 (`POST /api/documents/upload`). |
| `pydantic` / `pydantic-settings` | Checks that data has the right shape and types (like a strict form validator). | All schemas (`question.py`, `document.py`, `index.py`). |
| `pymupdf` | Reads PDF files and extracts text and image info page by page. | Phase 3 (`extractors.py`). |
| `python-magic` (`magic`) | Looks at the *inside* bytes of a file to guess its real type (so a fake `.pdf` cannot fool us). | Phase 3 (`validators.py`). |
| `numpy` | Fast math arrays in Python (especially for vectors). | Phase 4 (`embeddings.py`, `vector_store.py`). |
| `pandas` / `scikit-learn` | Data tables and machine-learning evaluation metrics. | Later phases (evaluation & calibration). |
| `matplotlib` / `plotly` | Creates charts and graphs for research results. | Later phases (reports & dashboard). |
| `datasets` / `evaluate` | Hugging Face tools for datasets and standard NLP metrics. | Later phases (evaluation). |
| `pytest` | Automatic test runner that checks whether our code still works. | `backend/tests/`. |
| `httpx` | Lets tests send fake HTTP requests to FastAPI (`TestClient`). | Phase 3 API tests. |
| `python-dotenv` (`dotenv`) | Loads secret/config variables from a `.env` file. | Local configuration. |

---

## Frontend Packages (`frontend/package.json`)

| Package | What it does |
| --- | --- |
| `react` / `react-dom` | Builds the interactive web interface out of reusable pieces ("components"). |
| `vite` | Fast development server and bundler that turns React code into browser-ready files. |
| `axios` | Sends HTTP requests from React to the FastAPI backend. |
| `react-router-dom` | Lets the React app switch between pages (Dashboard, Upload, Q&A, Research). |
| `tailwindcss` / `postcss` / `autoprefixer` | Utility CSS styling system for designing the UI cleanly. |
| `eslint` | Checks JavaScript/React files for common mistakes and style issues. |

---

## Helpful Verification Commands

```bash
# Activate the Python virtual environment
source .venv/bin/activate

# Confirm Python version and key imports
python --version
python -c "import torch, faiss, sentence_transformers, fastapi; print('OK')"

# Verify frontend builds cleanly
cd frontend && npm run build
```

---

## Key Beginner Takeaways

1. Always activate `.venv` (or call `.venv/bin/python` directly) before running project commands so you use the project's libraries instead of the system Python.
2. `torch.cuda.is_available()` being `False` is completely fine — this project is designed to work on CPU.
3. Never commit `.venv/` or `frontend/node_modules/` to Git; they are huge and recreated from `requirements-lock.txt` and `frontend/package-lock.json`.
