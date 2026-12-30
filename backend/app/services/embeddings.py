import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from backend.app.core.config import (
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_MODEL,
    EMBEDDING_REVISION,
    MODELS_DIR,
    NORMALIZE_EMBEDDINGS,
)


def _compute_text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    return (vectors / safe_norms).astype(np.float32, copy=False)


class EmbeddingService:
    """Lazy-loading Sentence Transformers wrapper with optional disk caching."""

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL,
        revision: str | None = EMBEDDING_REVISION,
        normalize_embeddings: bool = NORMALIZE_EMBEDDINGS,
        batch_size: int = EMBEDDING_BATCH_SIZE,
        device: str | None = None,
        cache_dir: str | Path | None = MODELS_DIR,
        model_factory: Callable[..., Any] | None = None,
    ) -> None:
        if not model_name or not model_name.strip():
            raise ValueError("Embedding model_name must not be empty.")
        if batch_size <= 0:
            raise ValueError("Embedding batch_size must be positive.")

        self.model_name = model_name
        self.revision = revision
        self.normalize_embeddings = normalize_embeddings
        self.batch_size = batch_size
        self.device = device
        self.cache_dir = str(cache_dir) if cache_dir is not None else None
        self._model_factory = model_factory
        self._model: Any = None
        self._dimension: int | None = None

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model

        if self._model_factory is not None:
            self._model = self._model_factory(
                self.model_name,
                revision=self.revision,
                device=self.device,
                cache_folder=self.cache_dir,
            )
            return self._model

        from sentence_transformers import SentenceTransformer

        kwargs: dict[str, Any] = {}
        if self.revision is not None:
            kwargs["revision"] = self.revision
        if self.device is not None:
            kwargs["device"] = self.device
        if self.cache_dir is not None:
            kwargs["cache_folder"] = self.cache_dir

        self._model = SentenceTransformer(self.model_name, **kwargs)
        return self._model

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def dimension(self) -> int:
        if self._dimension is not None:
            return self._dimension

        model = self._load_model()
        getter = getattr(model, "get_sentence_embedding_dimension", None)
        if callable(getter):
            dim = getter()
            if dim is not None:
                self._dimension = int(dim)
                return self._dimension

        sample = self.embed_texts(["dimension probe"])
        self._dimension = int(sample.shape[1])
        return self._dimension

    @property
    def model_revision(self) -> str | None:
        if self.revision is not None:
            return self.revision
        if self._model is None:
            return None
        for attr in ("_model_card_vars", "model_card_data"):
            card = getattr(self._model, attr, None)
            if isinstance(card, dict) and card.get("revision"):
                return str(card["revision"])
        first_module = None
        try:
            first_module = self._model[0]
        except Exception:
            first_module = None
        auto_model = getattr(first_module, "auto_model", None)
        config = getattr(auto_model, "config", None)
        commit_hash = getattr(config, "_commit_hash", None)
        return str(commit_hash) if commit_hash else None

    def embed_texts(
        self,
        texts: Sequence[str],
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        text_list = list(texts)

        if not text_list:
            dim = self.dimension
            return np.empty((0, dim), dtype=np.float32)

        for idx, text in enumerate(text_list):
            if not isinstance(text, str) or not text.strip():
                raise ValueError(
                    f"Cannot embed empty text at index {idx}."
                )

        model = self._load_model()
        raw_vectors = model.encode(
            text_list,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=self.normalize_embeddings,
            show_progress_bar=show_progress_bar,
        )

        vectors = np.ascontiguousarray(raw_vectors, dtype=np.float32)
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        if vectors.ndim != 2 or vectors.shape[0] != len(text_list):
            raise ValueError(
                f"Unexpected embedding output shape {vectors.shape} "
                f"for {len(text_list)} texts."
            )

        if self.normalize_embeddings:
            vectors = _l2_normalize(vectors)

        if self._dimension is None:
            self._dimension = int(vectors.shape[1])
        elif vectors.shape[1] != self._dimension:
            raise ValueError(
                f"Embedding dimension changed from {self._dimension} "
                f"to {vectors.shape[1]}."
            )

        return np.ascontiguousarray(vectors, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must not be empty.")
        return self.embed_texts([query.strip()], show_progress_bar=False)

    def embed_with_cache(
        self,
        texts: Sequence[str],
        content_hashes: Sequence[str] | None = None,
        cache_path: str | Path | None = None,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        text_list = list(texts)
        if not text_list:
            return self.embed_texts([])

        if content_hashes is not None:
            keys = list(content_hashes)
            if len(keys) != len(text_list):
                raise ValueError(
                    "content_hashes must have the same length as texts."
                )
        else:
            keys = [_compute_text_hash(t) for t in text_list]

        if cache_path is None:
            return self.embed_texts(
                text_list,
                show_progress_bar=show_progress_bar,
            )

        cache_file = Path(cache_path)
        meta_file = cache_file.with_suffix(cache_file.suffix + ".meta.json")
        cached_map: dict[str, np.ndarray] = {}

        if cache_file.exists() and meta_file.exists():
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            if (
                meta.get("embedding_model") == self.model_name
                and meta.get("revision") == self.revision
                and meta.get("normalize_embeddings") == self.normalize_embeddings
            ):
                loaded = np.load(cache_file, allow_pickle=False)
                cached_keys = meta.get("keys", [])
                cached_vectors = loaded["vectors"].astype(np.float32, copy=False)
                if len(cached_keys) == cached_vectors.shape[0]:
                    for key, vec in zip(cached_keys, cached_vectors):
                        cached_map[key] = vec
            else:
                raise ValueError(
                    "Embedding cache configuration does not match the current "
                    "model, revision, or normalization setting."
                )

        # Deduplicate misses so repeated texts are encoded only once.
        missing_key_to_text: dict[str, str] = {}
        for key, text in zip(keys, text_list):
            if key not in cached_map and key not in missing_key_to_text:
                missing_key_to_text[key] = text

        if missing_key_to_text:
            new_keys = list(missing_key_to_text.keys())
            new_texts = [missing_key_to_text[k] for k in new_keys]
            new_vectors = self.embed_texts(
                new_texts,
                show_progress_bar=show_progress_bar,
            )
            for key, vec in zip(new_keys, new_vectors):
                cached_map[key] = vec

            cache_file.parent.mkdir(parents=True, exist_ok=True)
            ordered_keys = list(cached_map.keys())
            ordered_vectors = np.ascontiguousarray(
                np.stack([cached_map[k] for k in ordered_keys], axis=0),
                dtype=np.float32,
            )
            tmp_npz = cache_file.with_name(cache_file.name + ".tmp.npz")
            np.savez(tmp_npz, vectors=ordered_vectors)
            tmp_npz.replace(cache_file)

            meta_payload = {
                "embedding_model": self.model_name,
                "revision": self.revision,
                "normalize_embeddings": self.normalize_embeddings,
                "dimension": int(ordered_vectors.shape[1]),
                "keys": ordered_keys,
            }
            meta_file.write_text(
                json.dumps(meta_payload, indent=2),
                encoding="utf-8",
            )

        result = np.ascontiguousarray(
            np.stack([cached_map[k] for k in keys], axis=0),
            dtype=np.float32,
        )
        if self._dimension is None:
            self._dimension = int(result.shape[1])
        return result


_default_embedding_service: EmbeddingService | None = None


def get_embedding_service() -> EmbeddingService:
    global _default_embedding_service
    if _default_embedding_service is None:
        _default_embedding_service = EmbeddingService()
    return _default_embedding_service
