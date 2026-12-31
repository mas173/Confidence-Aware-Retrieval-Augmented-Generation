# Phase 4 — Embeddings & FAISS Vector Store (Beginner's Guide)

## What is Phase 4?

Computers cannot search "meaning" using plain text directly. If you ask *"What library searches dense vectors?"*, simple keyword matching misses a passage that says *"FAISS finds similar embeddings quickly."*

Phase 4 solves this in two steps:
1. **Embeddings (`embeddings.py`)**: A neural network (`sentence-transformers/all-MiniLM-L6-v2`) converts every chunk of text into a **list of 384 numbers** (a "vector") capturing its meaning. Texts with similar meaning end up pointing in similar directions.
2. **Vector Store (`vector_store.py`)**: **FAISS** stores those vectors and finds the closest ones to a question's vector in milliseconds. We also store the original chunk text/metadata in the **exact same row order** and a **manifest** describing how the index was built.

Think of it like a smart library:
- Every note card (chunk) gets **384 GPS coordinates for meaning** (its vector).
- **FAISS** is the high-speed map that finds the nearest cards to your question's coordinates.
- **`chunks.jsonl`** holds the actual note cards in row order (`row 0`, `row 1`, `row 2`, ...).
- **`manifest.json`** is the label on the filing cabinet saying which map model, dimension, and settings created it.

---

## How the Files Fit Together

```text
Chunks (from Phase 3)
        │
        ▼
EmbeddingService.embed_with_cache() ──► float32 vectors [N, 384] (normalized)
        │
        ▼
FaissVectorStore.build_from_chunks()
   ├── <name>.faiss          (FAISS vectors)
   ├── <name>.chunks.jsonl   (chunk metadata in exact same row order)
   └── <name>.manifest.json  (model, revision, dim, metric, checksum, count)
        │
        ▼
FaissVectorStore.search_vector(query_vector, top_k) ──► ranked hits with chunk text + score
```

---

## 1. Schemas: `backend/app/schemas/index.py`

Source: [index.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/app/schemas/index.py)

### Modules Imported

| Import | Type | Why it is imported |
| --- | --- | --- |
| `from typing import Any, Literal` | Python built-in | `Literal` restricts index types and metrics to valid choices; `Any` allows flexible extra metadata values. |
| `from pydantic import BaseModel, Field` | Third-party (`pydantic`) | Validates manifest and search-hit structures and enforces constraints like `gt=0` (greater than 0) and `ge=0` (greater than or equal to 0). |

### Classes

#### `IndexManifest(BaseModel)`
The "birth certificate" saved next to every FAISS index so experiments are reproducible and mismatched models can never be mixed accidentally.

| Field | Type | What it represents |
| --- | --- | --- |
| `index_name` | `str` | Name prefix of the index files (e.g., `"main"`). |
| `embedding_model` | `str` | Model ID used to encode vectors (e.g., `"sentence-transformers/all-MiniLM-L6-v2"`). |
| `model_revision` | `str \| None` | Optional Hugging Face commit hash. |
| `dimension` | `int` (`> 0`) | Length of each vector (e.g., `384`). |
| `normalize_embeddings` | `bool` | Whether vectors were scaled to length `1.0`. |
| `index_type` | `Literal["IndexFlatIP", "IndexFlatL2"]` | Exact FAISS index class used. |
| `metric` | `Literal["cosine_ip", "l2_distance"]` | Meaning of returned scores (`higher = better` for `cosine_ip`, `lower = better` for `l2_distance`). |
| `chunker_version` | `str \| None` | Version of chunking used to produce the chunks. |
| `corpus_checksum` | `str` | SHA-256 checksum summarizing all indexed chunks. |
| `created_at` | `str` | UTC ISO-8601 creation timestamp. |
| `num_vectors` | `int` (`>= 0`) | Number of vectors saved in the index. |

#### `SearchHit(BaseModel)`
Standard shape describing one search result: `row_id`, `chunk_id`, `document_id`, `text`, `score`, `rank` (starting at `1`), `page_number`, and `metadata`.

---

## 2. Embedding Service: `backend/app/services/embeddings.py`

Source: [embeddings.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/app/services/embeddings.py)

### Modules Imported

| Import | Type | Why it is imported |
| --- | --- | --- |
| `import hashlib` | Python built-in | Hashes each text into a cache key so identical text is never embedded twice. |
| `import json` | Python built-in | Saves/loads embedding cache metadata (`.meta.json`). |
| `from pathlib import Path` | Python built-in | Clean path operations for cache files. |
| `from typing import Any, Callable, Sequence` | Python built-in | Type hints (`Sequence` accepts lists or tuples; `Callable` represents a function passed in, like `model_factory`). |
| `import numpy as np` | Third-party (`numpy`) | Stores vectors efficiently as `float32` 2D arrays and computes vector lengths (norms). |
| `config.py` constants | Our project | `EMBEDDING_BATCH_SIZE`, `EMBEDDING_MODEL`, `EMBEDDING_REVISION`, `MODELS_DIR`, `NORMALIZE_EMBEDDINGS`. |
| `SentenceTransformer` *(imported lazily inside `_load_model`)* | Third-party (`sentence-transformers`) | Loaded **only when needed** so unit tests and startup stay fast. |

### Helper Functions

#### `_compute_text_hash(text: str) -> str`
Returns the SHA-256 hex digest of `text` (used as the default cache key).

#### `_l2_normalize(vectors: np.ndarray) -> np.ndarray`
Scales every row vector to length `1.0` (unit length) so inner product equals **cosine similarity** (a score between `-1` and `1` measuring angle similarity).
- `norms = np.linalg.norm(vectors, axis=1, keepdims=True)` computes the length of each row.
- `safe_norms = np.where(norms > 0.0, norms, 1.0)` prevents dividing by zero if a vector were all zeros.
- Returns `(vectors / safe_norms).astype(np.float32, copy=False)`.

### Class: `EmbeddingService`

Wraps Sentence Transformers so the rest of our code never cares about loading, batching, dtype conversion, or caching.

#### `__init__(self, model_name=..., revision=..., normalize_embeddings=..., batch_size=..., device=None, cache_dir=MODELS_DIR, model_factory=None)`

| Parameter | Type | Default | What it represents |
| --- | --- | --- | --- |
| `model_name` | `str` | `EMBEDDING_MODEL` | Hugging Face / Sentence Transformers model name. |
| `revision` | `str \| None` | `EMBEDDING_REVISION` | Optional exact model version/commit. |
| `normalize_embeddings` | `bool` | `NORMALIZE_EMBEDDINGS` (`True`) | Whether output vectors are scaled to length `1.0`. |
| `batch_size` | `int` | `EMBEDDING_BATCH_SIZE` (`32`) | Number of texts encoded per batch. |
| `device` | `str \| None` | `None` | Optional `"cpu"` or `"cuda"` override (`None` lets PyTorch auto-pick). |
| `cache_dir` | `str \| Path \| None` | `MODELS_DIR` | Folder where downloaded models are stored (`artifacts/models/`). |
| `model_factory` | `Callable \| None` | `None` | Optional custom loader function — lets tests plug in a tiny fake model instead of downloading 90 MB! |

Validates `model_name` is non-empty and `batch_size > 0`. Notice it sets `self._model = None`: **it does not load the model yet** (lazy loading!).

#### `_load_model(self) -> Any`
If `self._model` is already loaded, returns it immediately. Otherwise loads it once (using `self._model_factory` if provided, or `SentenceTransformer(...)`) and stores it in `self._model` so future calls reuse it.

#### Property `is_loaded -> bool`
Returns `True` if the model has already been loaded into memory, else `False`.

#### Property `dimension -> int`
Returns the vector size (e.g., `384`). Checks cached `self._dimension`, then asks the model's `get_sentence_embedding_dimension()`, and as a last resort embeds `"dimension probe"` and measures its width.

#### Property `model_revision -> str | None`
Returns the pinned `self.revision` if provided; otherwise tries to read the Hugging Face commit hash from the loaded model's metadata (`None` if unavailable).

#### `embed_texts(self, texts: Sequence[str], show_progress_bar: bool = False) -> np.ndarray`

**What it does:** Turns a list of text strings into a 2D `float32` NumPy array of shape `(len(texts), dimension)`.

| Parameter | Type | Default | What it represents |
| --- | --- | --- | --- |
| `texts` | `Sequence[str]` | *(required)* | List/tuple of non-empty strings to embed. |
| `show_progress_bar` | `bool` | `False` | Shows a progress bar for large batches. |

**Code walkthrough:**
1. If `texts` is empty, returns an empty `(0, dimension)` `float32` array.
2. Checks every text is a non-empty string (`ValueError` otherwise).
3. Encodes using `model.encode(...)` with `convert_to_numpy=True`.
4. Forces contiguous `np.float32` (**FAISS requires `float32`!**) and verifies shape is `(len(texts), dim)`.
5. Applies `_l2_normalize` if `self.normalize_embeddings` is `True`.
6. Remembers `self._dimension` and verifies it never unexpectedly changes.

#### `embed_query(self, query: str) -> np.ndarray`

**What it does:** Convenience method for embedding **one question**. Rejects empty/whitespace queries and returns shape `(1, dimension)` `float32`.

| Parameter | Type | What it represents |
| --- | --- | --- |
| `query` | `str` | The user's natural-language question. |

#### `embed_with_cache(self, texts, content_hashes=None, cache_path=None, show_progress_bar=False) -> np.ndarray`

**What it does:** Reuses previously computed vectors saved on disk so unchanged chunks are **not re-embedded** every time you rebuild an index!

| Parameter | Type | Default | What it represents |
| --- | --- | --- | --- |
| `texts` | `Sequence[str]` | *(required)* | Texts to embed (in exact order). |
| `content_hashes` | `Sequence[str] \| None` | `None` | Optional precomputed SHA-256 hashes (e.g., from Phase 3 deduplication). If omitted, hashes each text automatically. |
| `cache_path` | `str \| Path \| None` | `None` | Path to the `.npz` cache file. If `None`, skips disk caching and embeds directly. |
| `show_progress_bar` | `bool` | `False` | Progress bar toggle for encoding misses. |

**Code walkthrough:**
1. If cache `.npz` and `.meta.json` both exist, checks that `embedding_model`, `revision`, and `normalize_embeddings` **match** the current service (raises `ValueError` if mismatched — prevents mixing incompatible vectors!).
2. Loads existing `{key: vector}` pairs into `cached_map`.
3. Collects only **missing** unique keys into `missing_key_to_text` (so duplicate texts inside one batch are also encoded only once!).
4. Encodes only the misses, adds them to `cached_map`, and saves atomically via a temporary `.tmp.npz` file renamed into place (`replace(...)`).
5. Stacks vectors back in the **exact original order** of `texts` and returns `float32`.

### Module Function: `get_embedding_service() -> EmbeddingService`

Creates one shared default `EmbeddingService` instance the first time it is called and returns that same object every time afterwards (**singleton pattern** — avoids wasting RAM loading the model twice).

---

## 3. FAISS Vector Store: `backend/app/services/vector_store.py`

Source: [vector_store.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/app/services/vector_store.py)

### Modules Imported

| Import | Type | Why it is imported |
| --- | --- | --- |
| `import hashlib`, `import json` | Python built-in | Corpus checksum calculation and saving/loading JSONL chunks + manifest JSON. |
| `from datetime import datetime, timezone` | Python built-in | Records the UTC creation timestamp in the manifest. |
| `from pathlib import Path` | Python built-in | File path handling and directory creation. |
| `from typing import Any, Literal, Sequence` | Python built-in | Clean type annotations. |
| `import faiss` | Third-party (`faiss-cpu`) | Vector index storage, fast similarity search, reconstruction, and disk save/load. |
| `import numpy as np` | Third-party (`numpy`) | Array validation, stacking, and `float32` contiguous memory layout. |
| `from pydantic import BaseModel` | Third-party (`pydantic`) | Detects Pydantic chunk objects (like Phase 3's `DocumentChunk`) and converts them via `.model_dump()`. |
| `config.py` constants, `IndexManifest`, `EmbeddingService` | Our project | Defaults, manifest validation, and embedding calls. |

### Custom Exceptions

- `VectorStoreError(Exception)` — base exception for vector store errors.
- `IndexConsistencyError(VectorStoreError)` — raised when FAISS vector count, `chunk_store` length, dimensions, or manifest disagree (prevents silently returning the *wrong* chunk text!).

### Helper Functions

#### `_create_flat_index(index_type: IndexType, dimension: int) -> faiss.Index`
Creates either `faiss.IndexFlatIP(dimension)` (inner product = cosine similarity on unit vectors) or `faiss.IndexFlatL2(dimension)` (Euclidean distance). "Flat" means **exact search** (compares every vector — simple, accurate, reproducible).

#### `_chunk_to_dict(chunk: dict | BaseModel) -> dict`
Converts a `DocumentChunk` model (or plain dict) into a dictionary and verifies required fields `"chunk_id"`, `"document_id"`, and `"text"` are present and non-empty.

#### `compute_corpus_checksum(chunks: Sequence[dict]) -> str`
Builds one SHA-256 fingerprint across all chunks in row order (using `chunk_id` + `content_hash` or `text`). If even one chunk changes or moves, the checksum changes.

### Class: `FaissVectorStore`

#### `__init__(self, embedding_model=..., model_revision=None, dimension=None, normalize_embeddings=..., index_type=..., chunker_version=..., index_name=...)`

| Parameter | Type | Default | What it represents |
| --- | --- | --- | --- |
| `embedding_model` | `str` | `EMBEDDING_MODEL` | Recorded model name. |
| `model_revision` | `str \| None` | `None` | Optional model commit hash. |
| `dimension` | `int \| None` | `None` | Vector width. If `None`, automatically inferred on the first `add_chunks` or `build_from_chunks`. |
| `normalize_embeddings` | `bool` | `NORMALIZE_EMBEDDINGS` (`True`) | Must be `True` when `index_type="IndexFlatIP"` (enforced with `ValueError`!). |
| `index_type` | `"IndexFlatIP" \| "IndexFlatL2"` | `FAISS_INDEX_TYPE` (`"IndexFlatIP"`) | Sets metric to `"cosine_ip"` or `"l2_distance"`. |
| `chunker_version` | `str \| None` | `CHUNKER_VERSION` | Recorded in manifest. |
| `index_name` | `str` | `DEFAULT_INDEX_NAME` (`"main"`) | Filename prefix used when saving/loading. |

#### Property `ntotal -> int`
Returns how many vectors are currently inside the FAISS index (`0` if uninitialized).

#### `validate_consistency(self) -> None`
Verifies three invariants:
1. If the index is `None`, `chunk_store` must also be empty.
2. `self.index.ntotal == len(self.chunk_store)` (every vector has a matching chunk record).
3. `self.index.d == self.dimension`.

Raises `IndexConsistencyError` if any invariant fails.

#### `_validate_vectors(self, vectors: np.ndarray, expected_count: int) -> np.ndarray`
Safety gate checking vectors are: 2D, `float32`, matching row count, matching dimension, free of `NaN`/`inf`, and L2-normalized (length ≈ `1.0`) when `normalize_embeddings=True`.

#### `add_chunks(self, chunks, vectors) -> int`
Adds chunks and their precomputed vectors in lockstep:
- Rejects duplicate `chunk_id`s so IDs remain unique.
- Validates vectors with `_validate_vectors(...)`.
- Initializes the FAISS index on first insert if needed.
- Calls `self.index.add(...)`, appends dicts to `self.chunk_store` in the exact same order, updates `_chunk_ids`, and refreshes `self.manifest`.
- Returns how many chunks were added.

#### `build_from_chunks(self, chunks, embedding_service, *, chunker_version=None, cache_path=None, show_progress_bar=False) -> IndexManifest`
One-call convenience builder that:
1. Checks `embedding_service.normalize_embeddings == self.normalize_embeddings`.
2. Extracts texts (and precomputed `content_hash` values if all chunks have them).
3. Calls `embedding_service.embed_with_cache(...)`.
4. Builds a fresh FAISS index from scratch, adds all chunks/vectors, and returns the new `IndexManifest`.

#### `search_vector(self, query_vector: np.ndarray, top_k: int = 5) -> list[dict]`

**What it does:** Finds the `top_k` closest chunks to a query vector and maps FAISS integer row IDs back to full chunk records.

| Parameter | Type | Default | What it represents |
| --- | --- | --- | --- |
| `query_vector` | `np.ndarray` | *(required)* | `float32` vector of shape `(1, dimension)` (or `(dimension,)`). |
| `top_k` | `int` | `5` | How many top results to return (must be `> 0`; automatically clamped to `ntotal` if larger). |

**Returns:** List of ranked dicts (`row_id`, `chunk_id`, `document_id`, `text`, `page_number`, `score`, `rank`, `metadata`). Returns `[]` if the index is empty.

**Code walkthrough:**
- Validates `top_k > 0`, consistency, shape, `float32` dtype, and matching dimension.
- Calls `scores, row_ids = self.index.search(q, k)`.
- Skips `-1` padding IDs returned by FAISS; raises `IndexConsistencyError` if a row ID is out of range.
- Merges any extra chunk fields (like `content_hash`, `start_offset`, `chunker_version`) into `metadata`.

#### `delete_document(self, document_id: str) -> int`

**What it does:** Removes every chunk belonging to `document_id` so deleted documents can **never** show up in search results again (required by SRS FR-20).

| Parameter | Type | What it represents |
| --- | --- | --- |
| `document_id` | `str` | UUID/ID of the document to delete. |

**Returns:** Number of removed chunks (`0` if the document wasn't present).

**Clever detail:** Instead of paying to re-embed all remaining documents, it reads surviving vectors straight back out of the FAISS Flat index using `self.index.reconstruct(i)`, builds a fresh index with only those vectors, rebuilds `chunk_store` in the same order, and updates `self.manifest`!

#### `_build_manifest(self) -> IndexManifest`
Builds an up-to-date `IndexManifest` with current timestamp, `ntotal`, and `compute_corpus_checksum`.

#### `artifact_paths(index_dir=INDEXES_DIR, index_name=DEFAULT_INDEX_NAME) -> dict[str, Path]` *(static method)*
Returns the three file paths that always travel together:
- `<index_dir>/<index_name>.faiss`
- `<index_dir>/<index_name>.chunks.jsonl`
- `<index_dir>/<index_name>.manifest.json`

#### `save(self, index_dir=INDEXES_DIR, index_name=None) -> dict[str, Path]`
Checks consistency, writes the FAISS binary index via `faiss.write_index`, and atomically writes `.chunks.jsonl` and `.manifest.json` (via `.tmp` files renamed into place so a crash cannot leave half-written JSON).

#### `load(cls, index_dir=INDEXES_DIR, index_name=DEFAULT_INDEX_NAME) -> FaissVectorStore` *(class method)*
Loads all three artifacts back into a working `FaissVectorStore` (even in a brand-new Python process!). Verifies:
- All three files exist (`FileNotFoundError` otherwise).
- `index.d == manifest.dimension`.
- `index.ntotal == len(chunks) == manifest.num_vectors`.

If any check fails, raises `IndexConsistencyError`.

---

## Tests Covering Phase 4

See [test_embeddings_and_faiss.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/tests/test_embeddings_and_faiss.py) (13 tests using a fast deterministic fake encoder so tests run offline in <1s):
- Embedding shape, `float32`, normalization, lazy singleton load, empty-input rejection
- Disk cache reuse and config-mismatch rejection
- `IndexFlatIP` normalization enforcement & `IndexFlatL2` distance ordering
- Search row-to-chunk mapping, empty index, invalid `top_k`, oversized `top_k`, dimension mismatch
- Saving and reloading in a **separate Python subprocess**
- Detecting corrupted/drifted metadata counts
- Document deletion removing all matching chunks and surviving save/load
- Duplicate `chunk_id` rejection
- End-to-end integration with Phase 3 `ingest_document()`
