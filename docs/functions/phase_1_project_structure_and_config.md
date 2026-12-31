# Phase 1 — Project Structure & Configuration (Beginner's Guide)

## What is Phase 1?

Phase 1 organizes the repository into clean folders and puts all important settings in **one central place** instead of scattering magic numbers like `2200` or `"all-MiniLM-L6-v2"` across dozens of files.

Think of `config.py` like the **settings menu** of a video game:
- If you want to change the chunk size or switch embedding models, you change it in **one place** (or set an environment variable), and every module automatically reads the new value.

---

## Key Non-Code Files in Phase 1

| File | Purpose |
| --- | --- |
| `.gitignore` | Tells Git which folders/files **not** to upload (`.venv/`, `data/raw/`, `data/processed/`, `artifacts/`, `node_modules/`, `.env`, caches). |
| `readme.md` | Short front-page introduction to the repository, tech stack, and setup steps. |
| `experiments/configs/base.yaml` | Placeholder YAML config for reproducible experiments (model name, chunk size, thresholds, random seed). |

---

## Code File: `backend/app/core/config.py`

Source: [config.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/app/core/config.py)

This file has **no custom functions** — it defines shared **constants** (values used by other files) and makes sure required folders exist when imported.

### Modules Imported

| Import | Type | Why it is imported |
| --- | --- | --- |
| `os` | Python built-in | Reads environment variables via `os.getenv(...)` so settings can be changed without editing Python code. |
| `from pathlib import Path` | Python built-in | Represents folder and file paths cleanly across Linux, macOS, and Windows. Lets us join paths using `/` (like `DATA_DIR / "raw"`). |

### Line-by-Line Explanation of Code

#### 1. Finding the Project Root Folder

```python
BASE_DIR = Path(__file__).resolve().parents[3]
```

- `__file__` is the path to `config.py` itself: `.../confidence-aware-rag/backend/app/core/config.py`.
- `.resolve()` converts it into a clean, absolute path.
- `.parents[3]` walks **up 4 folders**:
  - `parents[0]` → `core/`
  - `parents[1]` → `app/`
  - `parents[2]` → `backend/`
  - `parents[3]` → `confidence-aware-rag/` (the project root!)

Now every other folder path works no matter what directory you run Python from.

#### 2. Data & Upload Directories

```python
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
UPLOAD_DIR = RAW_DATA_DIR / "uploads"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
```

- Builds paths to `data/`, `data/raw/`, and `data/raw/uploads/`.
- `.mkdir(parents=True, exist_ok=True)` creates the folder if it is missing:
  - `parents=True`: also create any missing parent folders.
  - `exist_ok=True`: do **not** crash if the folder already exists.

#### 3. Upload Validation Settings

```python
MAX_UPLOAD_SIZE = int(
    os.getenv("MAX_UPLOAD_SIZE", 10 * 1024 * 1024)
)
ALLOWED_EXTENSIONS = {".pdf", ".txt"}
ALLOWED_MIME_TYPES = {
    ".pdf": {"application/pdf"},
    ".txt": {"text/plain", "text/plain; charset=utf-8"}
}
```

- `os.getenv("MAX_UPLOAD_SIZE", 10 * 1024 * 1024)` checks if the user set an environment variable called `MAX_UPLOAD_SIZE`. If not, it defaults to `10 * 1024 * 1024` bytes = **10 MB**.
- `int(...)` converts the environment variable (which is always text, like `"5242880"`) into an integer number.
- `ALLOWED_EXTENSIONS` is a Python **set** (`{...}`), which makes checking `"if ext in ALLOWED_EXTENSIONS"` fast and clear.
- `ALLOWED_MIME_TYPES` is a Python **dictionary** mapping each file extension to the legal content-type labels a browser is allowed to send.

#### 4. Chunking Settings

```python
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 2200))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 300))
CHUNKER_VERSION = "character_v1"
```

- `CHUNK_SIZE`: maximum number of characters allowed inside one chunk (default `2200`).
- `CHUNK_OVERLAP`: how many characters from the end of one chunk are repeated at the start of the next chunk so sentences near a cut aren't lost (default `300`).
- `CHUNKER_VERSION`: a label saved with every chunk so later experiments know *which* chunking algorithm produced the data.

#### 5. Artifact Directories (Added in Phase 4)

```python
ARTIFACTS_DIR = BASE_DIR / "artifacts"
INDEXES_DIR = ARTIFACTS_DIR / "indexes"
EMBEDDINGS_DIR = ARTIFACTS_DIR / "embeddings"
MODELS_DIR = ARTIFACTS_DIR / "models"

for _directory in (INDEXES_DIR, EMBEDDINGS_DIR, MODELS_DIR):
    _directory.mkdir(parents=True, exist_ok=True)
```

- Defines and creates folders for saved FAISS indexes (`indexes/`), cached embedding files (`embeddings/`), and downloaded Hugging Face models (`models/`).
- The leading underscore `_directory` is a Python convention meaning "temporary loop variable, not meant to be imported by other files."

#### 6. Embedding & FAISS Settings (Added in Phase 4)

```python
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2"
)
EMBEDDING_REVISION = os.getenv("EMBEDDING_REVISION") or None
EMBEDDING_BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", 32))
NORMALIZE_EMBEDDINGS = os.getenv(
    "NORMALIZE_EMBEDDINGS",
    "true"
).strip().lower() in {"1", "true", "yes"}

FAISS_INDEX_TYPE = os.getenv("FAISS_INDEX_TYPE", "IndexFlatIP")
DEFAULT_INDEX_NAME = os.getenv("DEFAULT_INDEX_NAME", "main")
```

- `EMBEDDING_MODEL`: which Sentence Transformers model converts text into vectors.
- `EMBEDDING_REVISION`: optional exact Git commit hash on Hugging Face (`or None` turns an empty string `""` into `None`).
- `EMBEDDING_BATCH_SIZE`: how many chunks are embedded at once (32 is gentle on CPU RAM).
- `NORMALIZE_EMBEDDINGS`: converts text like `"true"`, `"TRUE"`, `"1"`, or `"yes"` into Python boolean `True`, and anything else into `False`.
- `FAISS_INDEX_TYPE`: `"IndexFlatIP"` (cosine similarity when vectors are normalized) or `"IndexFlatL2"` (Euclidean distance).
- `DEFAULT_INDEX_NAME`: default filename prefix (`main.faiss`, `main.chunks.jsonl`, `main.manifest.json`).

---

## Key Beginner Takeaways

- **Why keep `config.py`?** Changing one setting updates every file that imports it.
- **Why `Path` instead of string concatenation?** `Path` never messes up `/` vs `\` or double slashes.
- **Why `os.getenv`?** In production or experiments, you can override defaults without changing code.
