import json
import subprocess
import sys

import numpy as np
import pytest

from backend.app.services.data_processing import ingestion
from backend.app.services.embeddings import EmbeddingService
from backend.app.services.vector_store import (
    FaissVectorStore,
    IndexConsistencyError,
)


class _FakeSentenceTransformer:
    """Deterministic keyword-based encoder for fast offline tests."""

    _VOCAB = ("ai", "ml", "python", "faiss", "paris", "france", "rag", "evidence")

    def __init__(self, model_name, revision=None, device=None, cache_folder=None):
        self.model_name = model_name
        self.revision = revision
        self.encode_calls = []

    def get_sentence_embedding_dimension(self):
        return len(self._VOCAB)

    def encode(
        self,
        texts,
        batch_size=32,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ):
        self.encode_calls.append(list(texts))
        rows = []
        for text in texts:
            lowered = text.lower()
            vec = np.array(
                [float(lowered.count(term)) for term in self._VOCAB],
                dtype=np.float32,
            )
            if np.linalg.norm(vec) == 0.0:
                vec[0] = 1.0
            if normalize_embeddings:
                vec = vec / np.linalg.norm(vec)
            rows.append(vec)
        return np.stack(rows, axis=0).astype(np.float32)


def _make_fake_service(normalize_embeddings=True):
    instances = []

    def factory(*args, **kwargs):
        model = _FakeSentenceTransformer(*args, **kwargs)
        instances.append(model)
        return model

    service = EmbeddingService(
        model_name="fake/test-embedder",
        revision="rev-1",
        normalize_embeddings=normalize_embeddings,
        model_factory=factory,
    )
    return service, instances


def _sample_chunks():
    return [
        {
            "chunk_id": "doc1_c0",
            "document_id": "doc1",
            "text": "Python and AI power modern RAG systems with evidence.",
            "page_number": 1,
            "chunker_version": "character_v1",
        },
        {
            "chunk_id": "doc1_c1",
            "document_id": "doc1",
            "text": "FAISS enables fast vector search for RAG evidence.",
            "page_number": 2,
            "chunker_version": "character_v1",
        },
        {
            "chunk_id": "doc2_c0",
            "document_id": "doc2",
            "text": "Paris is the capital of France.",
            "page_number": 1,
            "chunker_version": "character_v1",
        },
    ]


def test_embedding_shape_dtype_norm_and_lazy_load():
    service, instances = _make_fake_service(normalize_embeddings=True)
    assert service.is_loaded is False

    vectors = service.embed_texts(["Python AI", "Paris France"])
    assert service.is_loaded is True
    assert len(instances) == 1
    assert vectors.shape == (2, 8)
    assert vectors.dtype == np.float32
    norms = np.linalg.norm(vectors, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)

    # Reuses loaded model instance on subsequent calls.
    q = service.embed_query("FAISS RAG")
    assert len(instances) == 1
    assert q.shape == (1, 8)
    assert q.dtype == np.float32


def test_embedding_rejects_empty_inputs():
    service, _ = _make_fake_service()
    with pytest.raises(ValueError):
        service.embed_query("   ")
    with pytest.raises(ValueError):
        service.embed_texts(["valid text", "   "])


def test_embedding_cache_avoids_reembedding_unchanged_texts(tmp_path):
    service, instances = _make_fake_service()
    cache_path = tmp_path / "emb_cache.npz"

    first = service.embed_with_cache(
        ["Python AI", "Paris France"],
        cache_path=cache_path,
    )
    assert len(instances[0].encode_calls) == 1
    assert len(instances[0].encode_calls[0]) == 2

    # Second call with one unchanged and one new text only embeds the new text.
    second = service.embed_with_cache(
        ["Paris France", "FAISS RAG", "Python AI"],
        cache_path=cache_path,
    )
    assert len(instances[0].encode_calls) == 2
    assert instances[0].encode_calls[1] == ["FAISS RAG"]
    assert np.allclose(second[0], first[1])
    assert np.allclose(second[2], first[0])


def test_embedding_cache_rejects_mismatched_config(tmp_path):
    service_a, _ = _make_fake_service(normalize_embeddings=True)
    cache_path = tmp_path / "emb_cache.npz"
    service_a.embed_with_cache(["Python AI"], cache_path=cache_path)

    service_b, _ = _make_fake_service(normalize_embeddings=False)
    with pytest.raises(ValueError, match="does not match"):
        service_b.embed_with_cache(["Python AI"], cache_path=cache_path)


def test_index_flat_ip_requires_normalized_embeddings():
    with pytest.raises(ValueError, match="normalize_embeddings=True"):
        FaissVectorStore(index_type="IndexFlatIP", normalize_embeddings=False)


def test_build_search_and_row_mapping():
    service, _ = _make_fake_service()
    store = FaissVectorStore(index_type="IndexFlatIP", normalize_embeddings=True)
    manifest = store.build_from_chunks(_sample_chunks(), service)

    assert manifest.num_vectors == 3
    assert manifest.dimension == 8
    assert manifest.index_type == "IndexFlatIP"
    assert manifest.metric == "cosine_ip"
    assert manifest.embedding_model == "fake/test-embedder"
    assert manifest.model_revision == "rev-1"
    assert manifest.chunker_version == "character_v1"

    hits = store.search_vector(service.embed_query("Paris France"), top_k=2)
    assert len(hits) == 2
    assert hits[0]["chunk_id"] == "doc2_c0"
    assert hits[0]["document_id"] == "doc2"
    assert hits[0]["page_number"] == 1
    assert hits[0]["rank"] == 1
    assert np.isclose(hits[0]["score"], 1.0, atol=1e-5)
    assert "Paris" in hits[0]["text"]


def test_index_flat_l2_distance_direction():
    service, _ = _make_fake_service(normalize_embeddings=True)
    store = FaissVectorStore(index_type="IndexFlatL2", normalize_embeddings=True)
    store.build_from_chunks(_sample_chunks(), service)

    hits = store.search_vector(service.embed_query("Paris France"), top_k=3)
    assert hits[0]["chunk_id"] == "doc2_c0"
    assert np.isclose(hits[0]["score"], 0.0, atol=1e-5)
    assert hits[0]["score"] <= hits[1]["score"] <= hits[2]["score"]


def test_search_edge_cases():
    empty_store = FaissVectorStore(index_type="IndexFlatIP", dimension=4)
    q = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    assert empty_store.search_vector(q, top_k=5) == []

    with pytest.raises(ValueError):
        empty_store.search_vector(q, top_k=0)

    service, _ = _make_fake_service()
    store = FaissVectorStore()
    store.build_from_chunks(_sample_chunks(), service)
    hits = store.search_vector(service.embed_query("FAISS"), top_k=100)
    assert len(hits) == 3

    with pytest.raises(ValueError, match="dimension"):
        store.search_vector(np.array([[1.0, 0.0]], dtype=np.float32), top_k=1)


def test_save_and_load_in_new_process(tmp_path):
    service, _ = _make_fake_service()
    store = FaissVectorStore(index_name="test_main")
    store.build_from_chunks(_sample_chunks(), service)
    paths = store.save(index_dir=tmp_path)

    assert paths["index"].exists()
    assert paths["chunks"].exists()
    assert paths["manifest"].exists()

    query_vec = service.embed_query("Paris France")[0].tolist()
    script = (
        "import json, numpy as np\n"
        "from backend.app.services.vector_store import FaissVectorStore\n"
        f"store = FaissVectorStore.load({str(tmp_path)!r}, index_name='test_main')\n"
        f"q = np.array([{query_vec!r}], dtype=np.float32)\n"
        "hits = store.search_vector(q, top_k=1)\n"
        "print(json.dumps({'ntotal': store.ntotal, 'top_chunk': hits[0]['chunk_id'], "
        "'model': store.manifest.embedding_model, 'dim': store.manifest.dimension}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(proc.stdout.strip())
    assert payload == {
        "ntotal": 3,
        "top_chunk": "doc2_c0",
        "model": "fake/test-embedder",
        "dim": 8,
    }


def test_load_detects_metadata_mismatch(tmp_path):
    service, _ = _make_fake_service()
    store = FaissVectorStore(index_name="corrupt_idx")
    store.build_from_chunks(_sample_chunks(), service)
    paths = store.save(index_dir=tmp_path)

    # Drop one metadata line to simulate drift between FAISS and chunk store.
    lines = paths["chunks"].read_text(encoding="utf-8").splitlines()
    paths["chunks"].write_text("\n".join(lines[:2]) + "\n", encoding="utf-8")

    with pytest.raises(IndexConsistencyError):
        FaissVectorStore.load(index_dir=tmp_path, index_name="corrupt_idx")


def test_delete_document_removes_chunks_and_persists(tmp_path):
    service, _ = _make_fake_service()
    store = FaissVectorStore(index_name="del_idx")
    store.build_from_chunks(_sample_chunks(), service)

    removed = store.delete_document("doc1")
    assert removed == 2
    assert store.ntotal == 1
    assert len(store.chunk_store) == 1

    hits = store.search_vector(service.embed_query("FAISS RAG evidence"), top_k=5)
    assert all(h["document_id"] != "doc1" for h in hits)
    assert hits[0]["chunk_id"] == "doc2_c0"

    # Deleting a missing document is a safe no-op.
    assert store.delete_document("doc_missing") == 0

    store.save(index_dir=tmp_path)
    reloaded = FaissVectorStore.load(index_dir=tmp_path, index_name="del_idx")
    assert reloaded.ntotal == 1
    assert reloaded.chunk_store[0]["document_id"] == "doc2"


def test_duplicate_chunk_id_rejected():
    service, _ = _make_fake_service()
    store = FaissVectorStore()
    chunk = _sample_chunks()[0]
    vec = service.embed_texts([chunk["text"]])
    store.add_chunks([chunk], vec)

    with pytest.raises(ValueError, match="Duplicate chunk_id"):
        store.add_chunks([chunk], vec)


def test_integration_with_phase3_ingestion(tmp_path, monkeypatch):
    monkeypatch.setattr(ingestion, "UPLOAD_DIR", tmp_path / "uploads")
    (tmp_path / "uploads").mkdir()

    report = ingestion.ingest_document(
        file_bytes=b"FAISS vector search stores normalized RAG evidence embeddings.",
        original_filename="faiss_notes.txt",
        declared_mime="text/plain",
    )

    service, _ = _make_fake_service()
    store = FaissVectorStore(index_name="ingested")
    manifest = store.build_from_chunks(report.chunks, service)

    assert manifest.num_vectors == report.total_chunks
    hits = store.search_vector(service.embed_query("FAISS evidence"), top_k=1)
    assert hits[0]["document_id"] == report.document_id
    assert hits[0]["chunk_id"] == report.chunks[0].chunk_id
