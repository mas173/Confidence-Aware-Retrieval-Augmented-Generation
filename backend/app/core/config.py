
import os
from pathlib import Path

# Project root directory
BASE_DIR = Path(__file__).resolve().parents[3]

# Data directories
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
UPLOAD_DIR = RAW_DATA_DIR / "uploads"

# Create upload directory
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# Upload configuration
MAX_UPLOAD_SIZE = int(
    os.getenv("MAX_UPLOAD_SIZE", 10 * 1024 * 1024)
)

ALLOWED_EXTENSIONS = {".pdf", ".txt"}

# MIME configuration
ALLOWED_MIME_TYPES = {
    ".pdf": {"application/pdf"},
    ".txt": {"text/plain", "text/plain; charset=utf-8"}
}

# Chunking configuration
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 2200))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 300))

# Chunker version
CHUNKER_VERSION = "character_v1"

# Artifact directories
ARTIFACTS_DIR = BASE_DIR / "artifacts"
INDEXES_DIR = ARTIFACTS_DIR / "indexes"
EMBEDDINGS_DIR = ARTIFACTS_DIR / "embeddings"
MODELS_DIR = ARTIFACTS_DIR / "models"

for _directory in (INDEXES_DIR, EMBEDDINGS_DIR, MODELS_DIR):
    _directory.mkdir(parents=True, exist_ok=True)

# Embedding configuration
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

# Vector store / FAISS configuration
FAISS_INDEX_TYPE = os.getenv("FAISS_INDEX_TYPE", "IndexFlatIP")
DEFAULT_INDEX_NAME = os.getenv("DEFAULT_INDEX_NAME", "main")
