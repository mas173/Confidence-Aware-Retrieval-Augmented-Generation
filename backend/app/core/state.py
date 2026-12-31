from pathlib import Path

from fastapi import Request

from backend.app.core.config import (
    DB_PATH,
    DEFAULT_INDEX_NAME,
    EMBEDDINGS_DIR,
    EXPERIMENTS_RUNS_DIR,
    INDEXES_DIR,
    LOG_QUERIES,
)
from backend.app.services.embeddings import EmbeddingService, get_embedding_service
from backend.app.services.generation import Generator, HuggingFaceGenerator
from backend.app.services.repository import MetadataRepository
from backend.app.services.retrieval import SemanticRetriever
from backend.app.services.vector_store import FaissVectorStore


class AppState:
    """Reusable backend services initialized once per process (no per-request reload)."""

    def __init__(
        self,
        db_path: str | Path = DB_PATH,
        index_dir: str | Path = INDEXES_DIR,
        embeddings_dir: str | Path = EMBEDDINGS_DIR,
        runs_dir: str | Path = EXPERIMENTS_RUNS_DIR,
        index_name: str = DEFAULT_INDEX_NAME,
        embedding_service: EmbeddingService | None = None,
        generator: Generator | None = None,
        log_queries: bool = LOG_QUERIES,
    ) -> None:
        self.db_path = Path(db_path)
        self.index_dir = Path(index_dir)
        self.embeddings_dir = Path(embeddings_dir)
        self.runs_dir = Path(runs_dir)
        self.index_name = index_name
        self.log_queries = log_queries

        self.repository = MetadataRepository(self.db_path)
        self.embedding_service = embedding_service or get_embedding_service()
        self.generator: Generator = generator or HuggingFaceGenerator()
        self.vector_store: FaissVectorStore | None = None

        self._try_load_index()

    def _try_load_index(self) -> None:
        paths = FaissVectorStore.artifact_paths(
            index_dir=self.index_dir,
            index_name=self.index_name,
        )
        if all(path.exists() for path in paths.values()):
            self.vector_store = FaissVectorStore.load(
                index_dir=self.index_dir,
                index_name=self.index_name,
            )

    def get_retriever(self, default_top_k: int = 5) -> SemanticRetriever:
        if self.vector_store is None:
            self._try_load_index()
        if self.vector_store is None or self.vector_store.ntotal == 0:
            raise ValueError(
                "No indexed documents are available. Upload and index documents first."
            )
        return SemanticRetriever(
            embedding_service=self.embedding_service,
            vector_store=self.vector_store,
            default_top_k=default_top_k,
        )


def get_app_state(request: Request) -> AppState:
    return request.app.state.rag
