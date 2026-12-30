import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Sequence

import faiss
import numpy as np
from pydantic import BaseModel

from backend.app.core.config import (
    CHUNKER_VERSION,
    DEFAULT_INDEX_NAME,
    EMBEDDING_MODEL,
    FAISS_INDEX_TYPE,
    INDEXES_DIR,
    NORMALIZE_EMBEDDINGS,
)
from backend.app.schemas.index import IndexManifest
from backend.app.services.embeddings import EmbeddingService

IndexType = Literal["IndexFlatIP", "IndexFlatL2"]

_METRIC_BY_INDEX_TYPE: dict[str, Literal["cosine_ip", "l2_distance"]] = {
    "IndexFlatIP": "cosine_ip",
    "IndexFlatL2": "l2_distance",
}


class VectorStoreError(Exception):
    """Base error for FAISS vector store operations."""


class IndexConsistencyError(VectorStoreError):
    """Raised when FAISS index vectors, metadata, and manifest disagree."""


def _create_flat_index(index_type: IndexType, dimension: int) -> faiss.Index:
    if dimension <= 0:
        raise ValueError("Vector dimension must be positive.")
    if index_type == "IndexFlatIP":
        return faiss.IndexFlatIP(dimension)
    if index_type == "IndexFlatL2":
        return faiss.IndexFlatL2(dimension)
    raise ValueError(
        f"Unsupported FAISS index type '{index_type}'. "
        "Supported types: IndexFlatIP, IndexFlatL2."
    )


def _chunk_to_dict(chunk: dict[str, Any] | BaseModel) -> dict[str, Any]:
    record = chunk.model_dump() if isinstance(chunk, BaseModel) else dict(chunk)
    for required in ("chunk_id", "document_id", "text"):
        if required not in record or not str(record[required]).strip():
            raise ValueError(f"Chunk record is missing required field '{required}'.")
    return record


def compute_corpus_checksum(chunks: Sequence[dict[str, Any]]) -> str:
    hasher = hashlib.sha256()
    for chunk in chunks:
        chunk_id = str(chunk["chunk_id"])
        content = chunk.get("content_hash") or chunk["text"]
        hasher.update(chunk_id.encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(str(content).encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()


class FaissVectorStore:
    """FAISS Flat vector store with aligned JSONL chunk metadata and manifest."""

    def __init__(
        self,
        embedding_model: str = EMBEDDING_MODEL,
        model_revision: str | None = None,
        dimension: int | None = None,
        normalize_embeddings: bool = NORMALIZE_EMBEDDINGS,
        index_type: IndexType = FAISS_INDEX_TYPE,  # type: ignore[assignment]
        chunker_version: str | None = CHUNKER_VERSION,
        index_name: str = DEFAULT_INDEX_NAME,
    ) -> None:
        if index_type not in _METRIC_BY_INDEX_TYPE:
            raise ValueError(
                f"Unsupported FAISS index type '{index_type}'. "
                "Supported types: IndexFlatIP, IndexFlatL2."
            )
        if index_type == "IndexFlatIP" and not normalize_embeddings:
            raise ValueError(
                "IndexFlatIP requires normalize_embeddings=True so inner product "
                "equals cosine similarity."
            )

        self.index_name = index_name
        self.embedding_model = embedding_model
        self.model_revision = model_revision
        self.dimension = dimension
        self.normalize_embeddings = normalize_embeddings
        self.index_type: IndexType = index_type
        self.metric: Literal["cosine_ip", "l2_distance"] = _METRIC_BY_INDEX_TYPE[index_type]
        self.chunker_version = chunker_version

        self.index: faiss.Index | None = (
            _create_flat_index(index_type, dimension) if dimension is not None else None
        )
        self.chunk_store: list[dict[str, Any]] = []
        self._chunk_ids: set[str] = set()
        self.manifest: IndexManifest | None = None

    @property
    def ntotal(self) -> int:
        return int(self.index.ntotal) if self.index is not None else 0

    def validate_consistency(self) -> None:
        if self.index is None:
            if self.chunk_store:
                raise IndexConsistencyError(
                    "chunk_store is non-empty while FAISS index is uninitialized."
                )
            return
        if self.index.ntotal != len(self.chunk_store):
            raise IndexConsistencyError(
                f"FAISS index vector count ({self.index.ntotal}) does not match "
                f"chunk_store length ({len(self.chunk_store)})."
            )
        if self.dimension is not None and self.index.d != self.dimension:
            raise IndexConsistencyError(
                f"FAISS index dimension ({self.index.d}) does not match "
                f"configured dimension ({self.dimension})."
            )

    def _validate_vectors(self, vectors: np.ndarray, expected_count: int) -> np.ndarray:
        if vectors.ndim != 2:
            raise ValueError(f"Expected 2D vector array, got shape {vectors.shape}.")
        if vectors.dtype != np.float32:
            raise ValueError(f"Vectors must have dtype float32, got {vectors.dtype}.")
        if vectors.shape[0] != expected_count:
            raise ValueError(
                f"Vector count ({vectors.shape[0]}) does not match "
                f"chunk count ({expected_count})."
            )
        if self.dimension is not None and vectors.shape[1] != self.dimension:
            raise ValueError(
                f"Vector dimension ({vectors.shape[1]}) does not match "
                f"index dimension ({self.dimension})."
            )
        if not np.isfinite(vectors).all():
            raise ValueError("Vectors contain NaN or infinite values.")
        if self.normalize_embeddings and expected_count > 0:
            norms = np.linalg.norm(vectors, axis=1)
            if not np.allclose(norms, 1.0, atol=1e-3):
                raise ValueError(
                    "Vectors must be L2-normalized when normalize_embeddings=True."
                )
        return np.ascontiguousarray(vectors, dtype=np.float32)

    def add_chunks(
        self,
        chunks: Sequence[dict[str, Any] | BaseModel],
        vectors: np.ndarray,
    ) -> int:
        self.validate_consistency()
        chunk_dicts = [_chunk_to_dict(chunk) for chunk in chunks]

        if not chunk_dicts:
            return 0

        new_ids: set[str] = set()
        for record in chunk_dicts:
            cid = str(record["chunk_id"])
            if cid in self._chunk_ids or cid in new_ids:
                raise ValueError(f"Duplicate chunk_id '{cid}' cannot be added.")
            new_ids.add(cid)

        clean_vectors = self._validate_vectors(vectors, len(chunk_dicts))

        if self.index is None:
            self.dimension = int(clean_vectors.shape[1])
            self.index = _create_flat_index(self.index_type, self.dimension)

        self.index.add(clean_vectors)
        self.chunk_store.extend(chunk_dicts)
        self._chunk_ids.update(new_ids)
        self.manifest = self._build_manifest()
        return len(chunk_dicts)

    def build_from_chunks(
        self,
        chunks: Sequence[dict[str, Any] | BaseModel],
        embedding_service: EmbeddingService,
        *,
        chunker_version: str | None = None,
        cache_path: str | Path | None = None,
        show_progress_bar: bool = False,
    ) -> IndexManifest:
        if embedding_service.normalize_embeddings != self.normalize_embeddings:
            raise ValueError(
                "embedding_service.normalize_embeddings "
                f"({embedding_service.normalize_embeddings}) does not match "
                f"vector store normalize_embeddings ({self.normalize_embeddings})."
            )

        chunk_dicts = [_chunk_to_dict(chunk) for chunk in chunks]
        texts = [c["text"] for c in chunk_dicts]
        hashes = (
            [c["content_hash"] for c in chunk_dicts]
            if chunk_dicts and all(c.get("content_hash") for c in chunk_dicts)
            else None
        )

        vectors = embedding_service.embed_with_cache(
            texts,
            content_hashes=hashes,
            cache_path=cache_path,
            show_progress_bar=show_progress_bar,
        )

        self.embedding_model = embedding_service.model_name
        self.model_revision = embedding_service.model_revision
        self.dimension = int(vectors.shape[1]) if vectors.ndim == 2 else embedding_service.dimension
        if chunker_version is not None:
            self.chunker_version = chunker_version
        elif chunk_dicts and chunk_dicts[0].get("chunker_version"):
            self.chunker_version = str(chunk_dicts[0]["chunker_version"])

        self.index = _create_flat_index(self.index_type, self.dimension)
        self.chunk_store = []
        self._chunk_ids = set()

        if chunk_dicts:
            self.add_chunks(chunk_dicts, vectors)
        else:
            self.manifest = self._build_manifest()

        return self.manifest

    def search_vector(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        self.validate_consistency()

        if self.index is None or self.index.ntotal == 0:
            return []

        if query_vector.ndim == 1:
            query_vector = query_vector.reshape(1, -1)
        if query_vector.ndim != 2 or query_vector.shape[0] != 1:
            raise ValueError(
                f"Expected query_vector shape (1, {self.dimension}), "
                f"got {query_vector.shape}."
            )
        if query_vector.dtype != np.float32:
            raise ValueError(
                f"query_vector must have dtype float32, got {query_vector.dtype}."
            )
        if query_vector.shape[1] != self.index.d:
            raise ValueError(
                f"query_vector dimension ({query_vector.shape[1]}) does not match "
                f"index dimension ({self.index.d})."
            )

        q = np.ascontiguousarray(query_vector, dtype=np.float32)
        k = min(int(top_k), int(self.index.ntotal))
        scores, row_ids = self.index.search(q, k)

        results: list[dict[str, Any]] = []
        for rank, (score, row_id) in enumerate(
            zip(scores[0], row_ids[0]),
            start=1,
        ):
            idx = int(row_id)
            if idx < 0:
                continue
            if idx >= len(self.chunk_store):
                raise IndexConsistencyError(
                    f"FAISS returned out-of-range row_id {idx} "
                    f"(chunk_store length {len(self.chunk_store)})."
                )
            chunk = self.chunk_store[idx]
            extra_metadata = dict(chunk.get("metadata") or {})
            for key, value in chunk.items():
                if key not in {
                    "chunk_id",
                    "document_id",
                    "text",
                    "page_number",
                    "metadata",
                }:
                    extra_metadata.setdefault(key, value)
            results.append({
                "row_id": idx,
                "chunk_id": chunk["chunk_id"],
                "document_id": chunk["document_id"],
                "text": chunk["text"],
                "page_number": chunk.get("page_number"),
                "score": float(score),
                "rank": rank,
                "metadata": extra_metadata,
            })

        return results

    def delete_document(self, document_id: str) -> int:
        self.validate_consistency()
        if not document_id or not str(document_id).strip():
            raise ValueError("document_id must not be empty.")

        keep_indices: list[int] = []
        kept_chunks: list[dict[str, Any]] = []
        removed = 0

        for idx, chunk in enumerate(self.chunk_store):
            if chunk["document_id"] == document_id:
                removed += 1
            else:
                keep_indices.append(idx)
                kept_chunks.append(chunk)

        if removed == 0:
            return 0

        assert self.index is not None and self.dimension is not None
        new_index = _create_flat_index(self.index_type, self.dimension)

        if keep_indices:
            reconstructed = np.ascontiguousarray(
                np.stack([self.index.reconstruct(i) for i in keep_indices], axis=0),
                dtype=np.float32,
            )
            new_index.add(reconstructed)

        self.index = new_index
        self.chunk_store = kept_chunks
        self._chunk_ids = {str(c["chunk_id"]) for c in kept_chunks}
        self.manifest = self._build_manifest()
        return removed

    def _build_manifest(self) -> IndexManifest:
        if self.dimension is None:
            raise VectorStoreError(
                "Cannot build manifest before vector dimension is known."
            )
        return IndexManifest(
            index_name=self.index_name,
            embedding_model=self.embedding_model,
            model_revision=self.model_revision,
            dimension=self.dimension,
            normalize_embeddings=self.normalize_embeddings,
            index_type=self.index_type,
            metric=self.metric,
            chunker_version=self.chunker_version,
            corpus_checksum=compute_corpus_checksum(self.chunk_store),
            created_at=datetime.now(timezone.utc).isoformat(),
            num_vectors=self.ntotal,
        )

    @staticmethod
    def artifact_paths(
        index_dir: str | Path = INDEXES_DIR,
        index_name: str = DEFAULT_INDEX_NAME,
    ) -> dict[str, Path]:
        base_dir = Path(index_dir)
        return {
            "index": base_dir / f"{index_name}.faiss",
            "chunks": base_dir / f"{index_name}.chunks.jsonl",
            "manifest": base_dir / f"{index_name}.manifest.json",
        }

    def save(
        self,
        index_dir: str | Path = INDEXES_DIR,
        index_name: str | None = None,
    ) -> dict[str, Path]:
        self.validate_consistency()
        if self.index is None or self.dimension is None:
            raise VectorStoreError("Cannot save an uninitialized vector store.")

        target_name = index_name or self.index_name
        self.index_name = target_name
        paths = self.artifact_paths(index_dir=index_dir, index_name=target_name)
        paths["index"].parent.mkdir(parents=True, exist_ok=True)

        manifest = self._build_manifest()
        faiss.write_index(self.index, str(paths["index"]))

        tmp_chunks = paths["chunks"].with_name(paths["chunks"].name + ".tmp")
        with tmp_chunks.open("w", encoding="utf-8") as handle:
            for chunk in self.chunk_store:
                json.dump(chunk, handle, ensure_ascii=False)
                handle.write("\n")
        tmp_chunks.replace(paths["chunks"])

        tmp_manifest = paths["manifest"].with_name(paths["manifest"].name + ".tmp")
        tmp_manifest.write_text(
            manifest.model_dump_json(indent=2),
            encoding="utf-8",
        )
        tmp_manifest.replace(paths["manifest"])

        self.manifest = manifest
        return paths

    @classmethod
    def load(
        cls,
        index_dir: str | Path = INDEXES_DIR,
        index_name: str = DEFAULT_INDEX_NAME,
    ) -> "FaissVectorStore":
        paths = cls.artifact_paths(index_dir=index_dir, index_name=index_name)
        for label, path in paths.items():
            if not path.exists():
                raise FileNotFoundError(
                    f"Missing FAISS {label} artifact: {path}"
                )

        manifest = IndexManifest.model_validate_json(
            paths["manifest"].read_text(encoding="utf-8")
        )

        index = faiss.read_index(str(paths["index"]))

        chunks: list[dict[str, Any]] = []
        with paths["chunks"].open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    chunks.append(json.loads(line))

        if index.d != manifest.dimension:
            raise IndexConsistencyError(
                f"Loaded FAISS index dimension ({index.d}) does not match "
                f"manifest dimension ({manifest.dimension})."
            )
        if index.ntotal != len(chunks):
            raise IndexConsistencyError(
                f"Loaded FAISS index vector count ({index.ntotal}) does not match "
                f"chunk metadata count ({len(chunks)})."
            )
        if index.ntotal != manifest.num_vectors:
            raise IndexConsistencyError(
                f"Loaded FAISS index vector count ({index.ntotal}) does not match "
                f"manifest num_vectors ({manifest.num_vectors})."
            )

        store = cls(
            embedding_model=manifest.embedding_model,
            model_revision=manifest.model_revision,
            dimension=manifest.dimension,
            normalize_embeddings=manifest.normalize_embeddings,
            index_type=manifest.index_type,
            chunker_version=manifest.chunker_version,
            index_name=manifest.index_name,
        )
        store.index = index
        store.chunk_store = chunks
        store._chunk_ids = {str(c["chunk_id"]) for c in chunks}
        store.manifest = manifest
        store.validate_consistency()
        return store
