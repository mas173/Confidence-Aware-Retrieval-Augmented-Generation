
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

# Retrieval & generation configuration
INITIAL_TOP_K = int(os.getenv("INITIAL_TOP_K", 5))
MAX_TOP_K = int(os.getenv("MAX_TOP_K", 20))
MAX_RETRIEVAL_ROUNDS = int(os.getenv("MAX_RETRIEVAL_ROUNDS", 3))
RETRIEVAL_STEP = int(os.getenv("RETRIEVAL_STEP", 5))
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", 0.55))
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", 0.65))
# Starting equal weights for (S, R, A, C, Q); tune on validation data only.
CONFIDENCE_WEIGHTS = (0.2, 0.2, 0.2, 0.2, 0.2)
LLM_MODEL = os.getenv("LLM_MODEL", "google/flan-t5-small")
LLM_TASK = os.getenv("LLM_TASK", "text2text-generation")
LLM_MAX_NEW_TOKENS = int(os.getenv("LLM_MAX_NEW_TOKENS", 256))
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", 0.0))

# Experiment directories
EXPERIMENTS_DIR = BASE_DIR / "experiments"
EXPERIMENTS_CONFIGS_DIR = EXPERIMENTS_DIR / "configs"
EXPERIMENTS_RUNS_DIR = EXPERIMENTS_DIR / "runs"
EXPERIMENTS_REPORTS_DIR = EXPERIMENTS_DIR / "reports"

for _exp_dir in (EXPERIMENTS_CONFIGS_DIR, EXPERIMENTS_RUNS_DIR, EXPERIMENTS_REPORTS_DIR):
    _exp_dir.mkdir(parents=True, exist_ok=True)

# Persistence & API configuration
DB_PATH = Path(os.getenv("DB_PATH", str(ARTIFACTS_DIR / "metadata.db")))
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_QUERIES = os.getenv("LOG_QUERIES", "true").strip().lower() in {"1", "true", "yes"}
QUERY_LOG_RETENTION_DAYS = int(os.getenv("QUERY_LOG_RETENTION_DAYS", 30))
CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if origin.strip()
]
