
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
