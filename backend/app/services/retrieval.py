from pathlib import Path

from backend.app.core.config import DEFAULT_INDEX_NAME, INDEXES_DIR
from backend.app.schemas.retrieval import Evidence
from backend.app.services.embeddings import (
    EmbeddingService,
    get_embedding_service,
)
from backend.app.services.vector_store import FaissVectorStore


class SemanticRetriever:
    """Semantic retriever combining an EmbeddingService and a FaissVectorStore."""

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: FaissVectorStore,
        default_top_k: int = 5,
    ) -> None:
        if (
            not isinstance(default_top_k, int)
            or isinstance(default_top_k, bool)
            or default_top_k <= 0
        ):
            raise ValueError("default_top_k must be a positive integer.")

        if embedding_service.normalize_embeddings != vector_store.normalize_embeddings:
            raise ValueError(
                "EmbeddingService normalization "
                f"({embedding_service.normalize_embeddings}) does not match "
                "FaissVectorStore normalization "
                f"({vector_store.normalize_embeddings})."
            )

        if (
            vector_store.manifest is not None
            and embedding_service.model_name != vector_store.embedding_model
        ):
            raise ValueError(
                "EmbeddingService model "
                f"('{embedding_service.model_name}') does not match "
                f"vector store model ('{vector_store.embedding_model}')."
            )

        if (
            vector_store.manifest is not None
            and embedding_service.revision is not None
            and vector_store.model_revision is not None
            and embedding_service.revision != vector_store.model_revision
        ):
            raise ValueError(
                "EmbeddingService revision "
                f"('{embedding_service.revision}') does not match "
                f"vector store revision ('{vector_store.model_revision}')."
            )

        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.default_top_k = default_top_k

    @classmethod
    def from_artifacts(
        cls,
        embedding_service: EmbeddingService | None = None,
        index_dir: str | Path = INDEXES_DIR,
        index_name: str = DEFAULT_INDEX_NAME,
        default_top_k: int = 5,
    ) -> "SemanticRetriever":
        store = FaissVectorStore.load(index_dir=index_dir, index_name=index_name)
        service = embedding_service or get_embedding_service()
        return cls(
            embedding_service=service,
            vector_store=store,
            default_top_k=default_top_k,
        )

    def search(
        self,
        query: str,
        top_k: int | None = None,
    ) -> list[Evidence]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must not be empty.")

        k = self.default_top_k if top_k is None else top_k
        if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
            raise ValueError("top_k must be a positive integer.")

        self.vector_store.validate_consistency()
        if self.vector_store.ntotal == 0:
            return []

        query_vector = self.embedding_service.embed_query(query.strip())
        raw_hits = self.vector_store.search_vector(query_vector, top_k=k)

        evidence_list: list[Evidence] = []
        for hit in raw_hits:
            metadata = dict(hit.get("metadata") or {})
            metadata.setdefault("metric", self.vector_store.metric)
            metadata.setdefault("index_type", self.vector_store.index_type)
            evidence_list.append(
                Evidence(
                    chunk_id=hit["chunk_id"],
                    document_id=hit["document_id"],
                    text=hit["text"],
                    score=float(hit["score"]),
                    rank=hit["rank"],
                    page_number=hit.get("page_number"),
                    metadata=metadata,
                )
            )

        return evidence_list
