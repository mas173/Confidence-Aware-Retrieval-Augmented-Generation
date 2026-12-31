# Phase 3 — Document Ingestion, Chunking & Upload API (Beginner's Guide)

## What is Phase 3?

Phase 3 lets a user upload a **PDF** or **TXT** file and turns it into clean, searchable pieces called **chunks** — safely checking the file first so dangerous, fake, or broken files cannot crash the system.

Think of it like processing a printed book for a library study group:
1. **Security guard (`validators.py`)**: checks the file is really a PDF/TXT, not empty, and not too big.
2. **Reader (`extractors.py`)**: reads the words off each page (and notices if a page is just an image).
3. **Editor (`normalizer.py`)**: fixes weird spacing and line endings without changing meaning.
4. **Card-cutter (`chunking.py`)**: splits long pages into overlapping note cards ("chunks") that fit inside an AI model's reading window.
5. **Duplicate detector (`deduplication.py`)**: stamps every card with a digital fingerprint so exact copies are flagged.
6. **Manager (`ingestion.py`)**: runs steps 1–5 in order, saves the original file under a safe random ID, and returns a full report.
7. **Reception desk (`routes_documents.py` & `main.py`)**: exposes the web URL (`POST /api/documents/upload`) so users and the React app can send files.

---

## End-to-End Pipeline

```text
HTTP POST /api/documents/upload (PDF or TXT)
        │
        ▼
validate_document()  ──(bad file? 400 / too big? 413)
        │
        ▼
extract_pdf() / extract_txt()  ──(corrupt/locked PDF? 422)
        │
        ▼
clean_text()
        │
        ▼
make_chunks()
        │
        ▼
mark_duplicate_chunks()
        │
        ▼
Save file safely as <uuid>.<ext>  ──►  Return DocumentProcessingReport (JSON)
```

---

## 1. Schemas: `backend/app/schemas/document.py`

Source: [document.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/app/schemas/document.py)

### Modules Imported

| Import | Type | Why it is imported |
| --- | --- | --- |
| `from pydantic import BaseModel, Field` | Third-party (`pydantic`) | Validates field types and constraints automatically. |
| `from typing import Literal` | Python built-in | Allows `file_type` to only be `"pdf"` or `"txt"`. |

### Classes

#### `DocumentChunk(BaseModel)`
Represents **one single chunk** produced from a document.

| Field | Type | Default | What it represents |
| --- | --- | --- | --- |
| `chunk_id` | `str` | *(required)* | Unique UUID for this chunk. |
| `document_id` | `str` | *(required)* | UUID of the parent document this chunk came from. |
| `document_name` | `str` | *(required)* | Clean original filename (without folder paths). |
| `page_number` | `int \| None` | `None` | PDF page number (1, 2, 3...), or `None` for TXT files. |
| `start_offset` | `int` | *(required)* | Character index where the chunk starts in the cleaned page text. |
| `end_offset` | `int` | *(required)* | Character index where the chunk ends. |
| `text` | `str` (`min_length=1`) | *(required)* | The chunk text (cannot be empty). |
| `content_hash` | `str` | *(required)* | SHA-256 fingerprint of the chunk text. |
| `canonical_chunk_id` | `str` | *(required)* | Points to the *first* identical chunk seen (same as `chunk_id` if unique). |
| `is_duplicate` | `bool` | `False` | `True` if this chunk repeats an earlier chunk exactly. |
| `chunker_version` | `str` | *(required)* | Version label of the chunker (`"character_v1"`). |
| `chunk_size` | `int` | *(required)* | Configured maximum chunk size used. |
| `chunk_overlap` | `int` | *(required)* | Configured overlap used. |

#### `DocumentProcessingReport(BaseModel)`
The complete summary returned after ingesting one file.

| Field | Type | What it represents |
| --- | --- | --- |
| `document_id` | `str` | Unique UUID generated for the uploaded document. |
| `original_filename` | `str` | Safe base filename (no directory traversal paths). |
| `storage_name` | `str` | Filename stored on disk (`<document_id>.pdf` or `<document_id>.txt`). |
| `file_type` | `Literal["pdf", "txt"]` | File format. |
| `file_size_bytes` | `int` | Size of the uploaded file in bytes. |
| `file_sha256` | `str` | Digital fingerprint of the entire raw file. |
| `status` | `str` | `"processed"`, `"warning_partial_text"`, or `"warning_no_extractable_text"`. |
| `total_pages` | `int \| None` | Page count for PDFs, `None` for TXT. |
| `total_text_characters` | `int` | Total extracted character count after cleaning. |
| `empty_pages` | `list[int \| None]` | Page numbers that contained no readable text. |
| `image_only_pages` | `list[int]` | PDF pages with images but no extractable text (likely scanned). |
| `total_chunks` | `int` | Number of chunks created. |
| `duplicate_chunks` | `int` | How many chunks were exact duplicates of earlier chunks. |
| `warnings` | `list[str]` | Human-readable warnings (e.g., scanned PDF notice). |
| `chunks` | `list[DocumentChunk]` | All generated chunks. |

---

## 2. File Validator: `backend/app/services/data_processing/validators.py`

Source: [validators.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/app/services/data_processing/validators.py)

### Modules Imported

| Import | Type | Why it is imported |
| --- | --- | --- |
| `from pathlib import Path` | Python built-in | Extracts just the file extension cleanly (`Path(filename).suffix.lower()`). |
| `import magic` | Third-party (`python-magic`) | Inspects the actual *bytes* of the file to detect its true MIME type (not just trusting its name). |
| `from backend.app.core.config import MAX_UPLOAD_SIZE, ALLOWED_EXTENSIONS, ALLOWED_MIME_TYPES` | Our project | Reads upload rules from the central config file. |

### Custom Exceptions

- `DocumentValidationError(Exception)` — raised for invalid uploads (maps to HTTP `400 Bad Request`).
- `FileTooLargeError(DocumentValidationError)` — a **child class** of `DocumentValidationError` raised specifically when a file exceeds `MAX_UPLOAD_SIZE` (maps to HTTP `413 Payload Too Large`, while still being caught by tests expecting `DocumentValidationError`).

### Function: `validate_document(filename: str, file_bytes: bytes, declared_mime: str | None = None) -> dict`

**What it does:** Runs a 6-step security and sanity check on an uploaded file *before* saving or parsing it.

#### Parameters

| Parameter | Type | Default | What it represents | Example |
| --- | --- | --- | --- | --- |
| `filename` | `str` | *(required)* | Filename provided by the user/browser. | `"notes.pdf"` |
| `file_bytes` | `bytes` | *(required)* | Raw binary contents of the uploaded file. | `b"%PDF-1.7..."` |
| `declared_mime` | `str \| None` | `None` | Optional MIME type reported by the browser. | `"application/pdf"` |

**Returns:** A dictionary:
```python
{"extension": ".pdf", "detected_mime": "application/pdf", "size_bytes": 12345}
```

#### Code Walkthrough

1. **Reject blank filenames** and read only the lowercase extension (`Path("evil.PDF").suffix.lower()` → `".pdf"`).
2. **Check extension allow-list:** only `.pdf` and `.txt` pass.
3. **Reject empty files (`not file_bytes`)** and **oversized files (`len(file_bytes) > MAX_UPLOAD_SIZE`)** (raises `FileTooLargeError`).
4. **Compare browser-declared MIME type:** strips extra parameters like `; charset=utf-8` using `.split(";")[0]` and checks it matches the extension.
5. **Inspect actual bytes with `magic.from_buffer(file_bytes[:8192], mime=True)`:** looks at only the first 8 KB (fast!) to determine what the file truly is.
6. **Format-specific deep checks:**
   - **PDF:** requires the magic header `b"%PDF-"` in the first 1024 bytes **and** `detected_mime == "application/pdf"`.
   - **TXT:** forbids binary null bytes (`b"\x00"`), requires valid UTF-8 decoding (`"utf-8-sig"` handles optional Excel/Windows BOM markers), and checks `detected_mime` is `"text/plain"` or `"application/octet-stream"`.

---

## 3. Text Extractors: `backend/app/services/data_processing/extractors.py`

Source: [extractors.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/app/services/data_processing/extractors.py)

### Modules Imported

| Import | Type | Why it is imported |
| --- | --- | --- |
| `import pymupdf` | Third-party (`pymupdf`) | Opens PDFs directly from memory bytes and extracts text and embedded image lists per page. |

### Custom Exception

- `DocumentExtractionError(Exception)` — raised when a file passes validation but cannot be read (e.g., password-protected or corrupt PDF; maps to HTTP `422 Unprocessable Entity`).

### Function 1: `extract_pdf(file_bytes: bytes) -> list[dict]`

**What it does:** Opens a PDF directly from memory (`stream=file_bytes`) and pulls out text and image info for every page.

| Parameter | Type | What it represents |
| --- | --- | --- |
| `file_bytes` | `bytes` | Raw bytes of a validated PDF file. |

**Returns:** A list of page dicts, one per page:
```python
[{"page_number": 1, "text": "...", "has_images": False}, ...]
```

#### Code Walkthrough
- `with pymupdf.open(stream=file_bytes, filetype="pdf") as doc:` opens the PDF in memory without needing to save a temp file first, and automatically closes it afterwards.
- Checks `doc.needs_pass` (password-protected PDFs) and `len(doc) == 0` (0-page PDFs), raising `DocumentExtractionError`.
- Loops `for page_number, page in enumerate(doc, start=1):` (humans count PDF pages from `1`, not `0`).
- `page.get_text("text") or ""` safely turns `None` into `""`.
- `bool(page.get_images(full=True))` records `True` if the page contains embedded images (helps detect scanned pages later).
- Notice `except DocumentExtractionError: raise` re-raises our own clean errors directly, while `except Exception as exc:` wraps unexpected PyMuPDF crashes cleanly.

### Function 2: `extract_txt(file_bytes: bytes) -> list[dict]`

**What it does:** Decodes plain-text bytes into a Python string and returns it in the exact same list-of-dicts shape as `extract_pdf` (so downstream code treats PDF and TXT identically!).

| Parameter | Type | What it represents |
| --- | --- | --- |
| `file_bytes` | `bytes` | Raw bytes of a validated UTF-8 TXT file. |

**Returns:** `[{"page_number": None, "text": "<decoded text>", "has_images": False}]`.

- Uses `"utf-8-sig"` with `errors="strict"` so a file with invalid byte sequences raises `DocumentExtractionError` instead of silently garbling text.

---

## 4. Text Normalizer: `backend/app/services/data_processing/normalizer.py`

Source: [normalizer.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/app/services/data_processing/normalizer.py)

### Modules Imported

| Import | Type | Why it is imported |
| --- | --- | --- |
| `import re` | Python built-in | Regular expressions for finding and collapsing repeated spaces/tabs/blank lines. |

### Function: `clean_text(text: str) -> str`

**What it does:** Tidies messy whitespace and control characters while carefully keeping punctuation, numbers, headings, and meaning untouched.

| Parameter | Type | What it represents | Example |
| --- | --- | --- | --- |
| `text` | `str` | Raw extracted text from a PDF page or TXT file. | `"Hello   World\r\n\r\n\r\nPython"` |

**Returns:** Cleaned string (e.g., `"Hello World\n\nPython"`).

#### Code Walkthrough
- `text.replace("\x00", " ")` — replaces invisible null characters with spaces.
- `text.replace("\r\n", "\n")` and `text.replace("\r", "\n")` — converts Windows/old-Mac line endings to standard `\n`.
- `re.sub(r"[ \t]+", " ", text)` — collapses runs of spaces/tabs (`"   "`) into a single space (`" "`).
- `re.sub(r"\n{3,}", "\n\n", text)` — collapses 3 or more newlines into a single blank line (`"\n\n"`), keeping paragraph breaks intact.
- `text.strip()` — removes extra whitespace from the very start and end.

---

## 5. Chunker: `backend/app/services/data_processing/chunking.py`

Source: [chunking.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/app/services/data_processing/chunking.py)

### Modules Imported

| Import | Type | Why it is imported |
| --- | --- | --- |
| `import re` | Python built-in | Splits text into paragraphs and sentences while remembering each piece's exact starting character position (`match.start()`). |
| `from backend.app.core.config import CHUNK_SIZE, CHUNK_OVERLAP` | Our project | Default chunk size (`2200`) and overlap (`300`). |

### Function: `make_chunks(text: str, max_chars: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[dict]`

**What it does:** Breaks a long string into smaller overlapping pieces, **preferring natural boundaries** (paragraphs first, then sentences, and forced character cuts only if a single sentence is longer than `max_chars`), while guaranteeing **no chunk exceeds `max_chars`**.

#### Parameters

| Parameter | Type | Default | What it represents |
| --- | --- | --- | --- |
| `text` | `str` | *(required)* | Normalized text to split into chunks. |
| `max_chars` | `int` | `CHUNK_SIZE` (`2200`) | Hard maximum character length of each chunk. |
| `overlap` | `int` | `CHUNK_OVERLAP` (`300`) | Target number of characters carried over from the end of the previous chunk to preserve boundary context. |

**Returns:** List of dictionaries:
```python
[{"text": "...", "start": 0, "end": 284}, ...]
```

#### Code Walkthrough

1. **Validate arguments:** rejects `max_chars <= 0`, negative overlap, or `overlap >= max_chars` (otherwise overlap would prevent forward progress!). Returns `[]` if `text.strip()` is empty.
2. **Stage 1 — Break into natural "units":**
   - `re.finditer(r"\S(?:.*?\S)?(?=\n\s*\n|\Z)", text, re.S)` finds every paragraph and remembers its start position.
   - If a paragraph fits in `max_chars`, keep it whole.
   - If a paragraph is too long, split it into sentences using `re.finditer(r"\S.*?(?:[.!?](?=\s|$)|$)", paragraph, re.S)`.
3. **Helper `add_chunk(content, start)`:** a tiny nested function that strips whitespace and appends `{"text": content, "start": start, "end": start + len(content)}` only if `content` is non-empty.
4. **Stage 2 — Pack units into chunks:**
   - **Oversized single unit (`len(unit) > max_chars`):** flushes any pending chunk, then slices the huge unit every `step = max_chars - overlap` characters.
   - **Fits in current chunk:** glues it onto `current_text` (with `"\n\n"` if not the first unit).
   - **Would overflow current chunk:** saves `current_text`, then calculates how much overlap actually fits:
     ```python
     available = max_chars - len("\n\n") - len(unit)
     overlap_text = (
         current_text[-min(overlap, available):].lstrip()
         if available > 0 else ""
     )
     ```
     That clamp guarantees the new chunk (`overlap_text + "\n\n" + unit`) **never exceeds `max_chars`**! If no room remains (`available <= 0`), it cleanly drops the overlap for that boundary.
5. **Flush the final chunk** after the loop finishes, and return `chunks`.

---

## 6. Deduplication: `backend/app/services/data_processing/deduplication.py`

Source: [deduplication.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/app/services/data_processing/deduplication.py)

### Modules Imported

| Import | Type | Why it is imported |
| --- | --- | --- |
| `import hashlib` | Python built-in | Computes SHA-256 cryptographic hashes (unique digital fingerprints) of text. |

### Function 1: `calculate_chunk_hash(text: str) -> str`

**What it does:** Turns any chunk text into a fixed-length 64-character fingerprint (two identical strings always produce the exact same hash).

| Parameter | Type | What it represents |
| --- | --- | --- |
| `text` | `str` | Chunk text to fingerprint. |

**Returns:** Hexadecimal SHA-256 string.

### Function 2: `mark_duplicate_chunks(chunks: list[dict]) -> list[dict]`

**What it does:** Walks through chunks in order and tags exact duplicates **without deleting them**, so we keep provenance while later preventing duplicate copies from inflating "evidence agreement" scores.

| Parameter | Type | What it represents |
| --- | --- | --- |
| `chunks` | `list[dict]` | Chunk dicts (each must contain `"chunk_id"` and `"text"`). |

**Returns:** The same list of dicts, with three fields added to each chunk: `content_hash`, `is_duplicate`, and `canonical_chunk_id`.

#### Code Walkthrough
- Keeps a dictionary `seen = {}` mapping `{hash: first_chunk_id}`.
- First time a hash appears → `is_duplicate = False`, `canonical_chunk_id = chunk["chunk_id"]`, record in `seen`.
- Any later chunk with the same hash → `is_duplicate = True`, `canonical_chunk_id = seen[content_hash]`.

---

## 7. Ingestion Orchestrator: `backend/app/services/data_processing/ingestion.py`

Source: [ingestion.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/app/services/data_processing/ingestion.py)

### Modules Imported

| Import | Type | Why it is imported |
| --- | --- | --- |
| `import uuid` | Python built-in | Generates globally unique random IDs (`uuid.uuid4()`) for documents and chunks — safer than trusting user filenames. |
| `import hashlib` | Python built-in | Computes `file_sha256` for the raw uploaded bytes. |
| `from pathlib import Path` | Python built-in | Uses `Path(original_filename).name` to strip sneaky folder paths like `../../evil.txt` down to `evil.txt`. |
| `config.py` constants | Our project | `UPLOAD_DIR`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `CHUNKER_VERSION`. |
| `validators`, `extractors`, `normalizer`, `chunking`, `deduplication` | Our project | All the specialist helpers described above. |
| `DocumentProcessingReport` | Our project | Validates and formats the returned report. |

### Function: `ingest_document(file_bytes: bytes, original_filename: str, declared_mime: str | None = None) -> DocumentProcessingReport`

**What it does:** Runs the **entire 10-step ingestion pipeline** from raw uploaded bytes to saved file + structured report.

#### Parameters

| Parameter | Type | Default | What it represents |
| --- | --- | --- | --- |
| `file_bytes` | `bytes` | *(required)* | Raw contents of the uploaded PDF or TXT file. |
| `original_filename` | `str` | *(required)* | Original filename reported by the client. |
| `declared_mime` | `str \| None` | `None` | Optional browser content-type header. |

**Returns:** `DocumentProcessingReport`.

#### Step-by-Step Walkthrough
1. **Validate** using `validate_document(...)`.
2. **Generate safe internal ID & path:** `document_id = str(uuid.uuid4())`, `storage_name = f"{document_id}{extension}"`.
3. **Extract pages** (`extract_pdf` or `extract_txt`).
4. **Normalize text** per page with `clean_text(...)`; record `empty_pages` and `image_only_pages` (if a page is blank *and* has images).
5. **Chunk each page** using `make_chunks(...)` and attach metadata (`chunk_id`, `document_id`, `document_name`, `page_number`, offsets, chunker settings).
6. **Flag duplicates** with `mark_duplicate_chunks(chunks)`.
7. **Pick status & warnings:**
   - `total_text_characters == 0` → `"warning_no_extractable_text"`
   - `image_only_pages` non-empty → `"warning_partial_text"`
   - otherwise → `"processed"`
8. **Save raw bytes safely** using mode `"xb"` (**exclusive binary create** — fails rather than overwriting an existing file!). Notice this happens *after* extraction, so corrupt PDFs are never saved to disk!
9. **Compute SHA-256 hash** of the whole raw file.
10. **Return `DocumentProcessingReport`**.

---

## 8. API Route: `backend/app/api/routes_documents.py`

Source: [routes_documents.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/app/api/routes_documents.py)

### Modules Imported

| Import | Type | Why it is imported |
| --- | --- | --- |
| `APIRouter`, `UploadFile`, `File`, `HTTPException` | Third-party (`fastapi`) | `APIRouter` groups related URLs; `UploadFile`/`File` accept uploaded files; `HTTPException` returns proper HTTP error codes. |
| `MAX_UPLOAD_SIZE` | Our project (`config.py`) | Bounds how many bytes we read into memory. |
| `ingest_document`, `DocumentValidationError`, `FileTooLargeError`, `DocumentExtractionError` | Our project | Calls the pipeline and translates Python errors into HTTP status codes. |

### Function: `async def upload_document(file: UploadFile = File(...))`

**Endpoint:** `POST /api/documents/upload` (prefix `/api` is added in `main.py`, `/documents` is set on `router`, `/upload` on the route).

| Parameter | Type | What it represents |
| --- | --- | --- |
| `file` | `UploadFile` | Uploaded file object streamed from the HTTP multipart request (`File(...)` means required). |

**Returns:** JSON dictionary (`result.model_dump()`).

#### Code Walkthrough
- **`async def` / `await`:** lets FastAPI handle other users while waiting to read uploaded file bytes from the network.
- **Memory safety:** `await file.read(MAX_UPLOAD_SIZE + 1)` reads **at most** the limit plus 1 byte, so an attacker uploading a 5 GB file cannot blow up server RAM! That extra 1 byte guarantees `validate_document` notices it's oversized.
- **Error translation (`try / except / finally`):**
  - `FileTooLargeError` → HTTP **`413`** (Payload Too Large) — caught *first* because it is a subclass of `DocumentValidationError`.
  - `DocumentValidationError` → HTTP **`400`** (Bad Request).
  - `DocumentExtractionError` → HTTP **`422`** (Unprocessable Entity).
  - Any unexpected `Exception` → HTTP **`500`** with a generic safe message (no internal stack trace leaked to the user).
  - `finally: await file.close()` always closes the upload stream even when an error happens.

---

## 9. FastAPI Entry Point: `backend/app/main.py`

Source: [main.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/app/main.py)

### Modules Imported

| Import | Type | Why it is imported |
| --- | --- | --- |
| `from fastapi import FastAPI` | Third-party (`fastapi`) | Creates the main web application object (`app`). |
| `from backend.app.api.routes_documents import router as documents_router` | Our project | Imports the document upload routes (`as` gives it a clear local nickname). |

### Setup & Functions

- `app = FastAPI(...)` creates the API app (also auto-generates interactive Swagger docs at `/docs`!).
- `app.include_router(documents_router, prefix="/api")` attaches the document routes under `/api/...`.
- **`root()` (`GET /`)**: returns `{"message": "Confidence-Aware RAG API is running"}` as a friendly landing message.
- **`health()` (`GET /health` and `GET /api/health`)**: returns `{"status": "healthy"}` so monitoring tools and the frontend can quickly check if the backend is alive.

---

## Tests Covering Phase 3

See [test_ingestion.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/tests/test_ingestion.py) (14 tests):
- `test_text_normalization`, `test_chunking`, `test_chunking_respects_max_chars_with_overlap`
- `test_valid_txt_ingestion`, `test_valid_pdf_ingestion`, `test_duplicate_detection`
- `test_invalid_extension`, `test_empty_upload`, `test_fake_pdf`, `test_corrupt_pdf`, `test_mismatched_mime`, `test_oversized_upload`
- `test_api_health_endpoint`, `test_api_upload_valid_and_error_codes` (`200`, `400`, `422`, `413`)
