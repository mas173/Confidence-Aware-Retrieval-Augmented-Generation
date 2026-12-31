import numpy as np
import pytest

from backend.app.schemas.retrieval import Evidence
from backend.app.services.embeddings import EmbeddingService
from backend.app.services.retrieval import SemanticRetriever
from backend.app.services.retrieval_metrics import (
    evaluate_retrieval,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from backend.app.services.vector_store import (
    FaissVectorStore,
    IndexConsistencyError,
)


class _HandCheckEmbedder:
    """Maps fixed phrases to exact 3D unit vectors for hand-verifiable math."""

    _VECTORS = {
        "north": np.array([1.0, 0.0, 0.0], dtype=np.float32),
        "east": np.array([0.0, 1.0, 0.0], dtype=np.float32),
        "south": np.array([-1.0, 0.0, 0.0], dtype=np.float32),
        "diag": np.array([1.0, 1.0, 0.0], dtype=np.float32),
    }

    def __init__(self, model_name, revision=None, device=None, cache_folder=None):
        self.encode_calls = []

    def get_sentence_embedding_dimension(self):
        return 3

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
            vec = self._VECTORS[text.lower()].copy()
            if normalize_embeddings:
                vec = vec / np.linalg.norm(vec)
            rows.append(vec)
        return np.stack(rows, axis=0).astype(np.float32)


def _make_service(model_name="fake/hand-check", normalize_embeddings=True, revision=None):
    holder = []

    def factory(*args, **kwargs):
        model = _HandCheckEmbedder(*args, **kwargs)
        holder.append(model)
        return model

    service = EmbeddingService(
        model_name=model_name,
        revision=revision,
        normalize_embeddings=normalize_embeddings,
        model_factory=factory,
    )
    return service, holder


def _chunks():
    return [
        {"chunk_id": "c_north", "document_id": "doc1", "text": "north", "page_number": 1},
        {"chunk_id": "c_east", "document_id": "doc1", "text": "east", "page_number": 2},
        {"chunk_id": "c_south", "document_id": "doc2", "text": "south", "page_number": None},
    ]


def test_known_query_returns_expected_evidence():
    service, _ = _make_service()
    store = FaissVectorStore(index_type="IndexFlatIP", normalize_embeddings=True)
    store.build_from_chunks(_chunks(), service)

    retriever = SemanticRetriever(service, store, default_top_k=2)
    results = retriever.search("north")

    assert len(results) == 2
    assert all(isinstance(item, Evidence) for item in results)
    assert results[0].chunk_id == "c_north"
    assert results[0].document_id == "doc1"
    assert results[0].page_number == 1
    assert results[0].rank == 1
    assert np.isclose(results[0].score, 1.0, atol=1e-5)
    assert results[0].metadata["metric"] == "cosine_ip"
    assert results[0].metadata["index_type"] == "IndexFlatIP"

    assert results[1].chunk_id == "c_east"
    assert results[1].rank == 2
    assert np.isclose(results[1].score, 0.0, atol=1e-5)


def test_empty_query_rejected_before_embedding():
    service, holder = _make_service()
    store = FaissVectorStore(index_type="IndexFlatIP", normalize_embeddings=True)
    store.build_from_chunks(_chunks(), service)
    calls_before = len(holder[0].encode_calls)

    retriever = SemanticRetriever(service, store)
    for bad_query in ("", "   \n\t "):
        with pytest.raises(ValueError, match="Query must not be empty"):
            retriever.search(bad_query)

    assert len(holder[0].encode_calls) == calls_before


@pytest.mark.parametrize("bad_k", [0, -1, -10, True])
def test_invalid_top_k_rejected(bad_k):
    service, _ = _make_service()
    store = FaissVectorStore(index_type="IndexFlatIP", normalize_embeddings=True)
    store.build_from_chunks(_chunks(), service)
    retriever = SemanticRetriever(service, store)

    with pytest.raises(ValueError, match="top_k"):
        retriever.search("north", top_k=bad_k)


def test_large_top_k_and_empty_index():
    service, _ = _make_service()
    empty_store = FaissVectorStore(index_type="IndexFlatIP", dimension=3)
    empty_retriever = SemanticRetriever(service, empty_store)
    assert empty_retriever.search("north", top_k=5) == []

    store = FaissVectorStore(index_type="IndexFlatIP", normalize_embeddings=True)
    store.build_from_chunks(_chunks(), service)
    retriever = SemanticRetriever(service, store)
    results = retriever.search("north", top_k=50)
    assert len(results) == 3
    assert [r.chunk_id for r in results] == ["c_north", "c_east", "c_south"]


def test_score_direction_and_scale_hand_checkable():
    service, _ = _make_service()

    # Cosine inner product on unit vectors: identical=1.0, orthogonal=0.0, opposite=-1.0
    ip_store = FaissVectorStore(index_type="IndexFlatIP", normalize_embeddings=True)
    ip_store.build_from_chunks(_chunks(), service)
    ip_hits = SemanticRetriever(service, ip_store).search("north", top_k=3)
    assert np.isclose([h.score for h in ip_hits], [1.0, 0.0, -1.0], atol=1e-5).all()

    # Squared L2 distance on unit vectors: identical=0.0, orthogonal=2.0, opposite=4.0
    l2_store = FaissVectorStore(index_type="IndexFlatL2", normalize_embeddings=True)
    l2_store.build_from_chunks(_chunks(), service)
    l2_hits = SemanticRetriever(service, l2_store).search("north", top_k=3)
    assert [h.chunk_id for h in l2_hits] == ["c_north", "c_east", "c_south"]
    assert np.isclose([h.score for h in l2_hits], [0.0, 2.0, 4.0], atol=1e-5).all()
    assert l2_hits[0].metadata["metric"] == "l2_distance"


def test_unknown_and_out_of_range_faiss_row_ids():
    service, _ = _make_service()
    store = FaissVectorStore(index_type="IndexFlatIP", normalize_embeddings=True)
    store.build_from_chunks(_chunks(), service)

    class _FakeIndex:
        ntotal = 3
        d = 3

        def search(self, q, k):
            scores = np.array([[0.9, 0.5, 0.1]], dtype=np.float32)
            ids = np.array([[0, -1, 2]], dtype=np.int64)
            return scores, ids

    store.index = _FakeIndex()
    hits = SemanticRetriever(service, store).search("north", top_k=3)
    assert [h.chunk_id for h in hits] == ["c_north", "c_south"]

    class _BadRowIndex:
        ntotal = 3
        d = 3

        def search(self, q, k):
            scores = np.array([[0.9]], dtype=np.float32)
            ids = np.array([[99]], dtype=np.int64)
            return scores, ids

    store.index = _BadRowIndex()
    with pytest.raises(IndexConsistencyError, match="out-of-range row_id"):
        SemanticRetriever(service, store).search("north", top_k=1)


def test_retriever_rejects_mismatched_model_or_normalization():
    service_a, _ = _make_service(model_name="model/a", normalize_embeddings=True)
    store = FaissVectorStore(index_type="IndexFlatIP", normalize_embeddings=True)
    store.build_from_chunks(_chunks(), service_a)

    service_b, _ = _make_service(model_name="model/b", normalize_embeddings=True)
    with pytest.raises(ValueError, match="model"):
        SemanticRetriever(service_b, store)

    service_unnorm, _ = _make_service(model_name="model/a", normalize_embeddings=False)
    with pytest.raises(ValueError, match="normalization"):
        SemanticRetriever(service_unnorm, store)


def test_from_artifacts_loads_and_searches(tmp_path):
    service, _ = _make_service()
    store = FaissVectorStore(index_name="phase5_idx")
    store.build_from_chunks(_chunks(), service)
    store.save(index_dir=tmp_path)

    retriever = SemanticRetriever.from_artifacts(
        embedding_service=service,
        index_dir=tmp_path,
        index_name="phase5_idx",
        default_top_k=1,
    )
    hits = retriever.search("east")
    assert len(hits) == 1
    assert hits[0].chunk_id == "c_east"
    assert hits[0].page_number == 2


def test_retrieval_metrics_hand_calculated():
    retrieved = ["a", "b", "c", "d"]
    relevant = {"b", "d"}

    assert np.isclose(recall_at_k(retrieved, relevant, k=1), 0.0)
    assert np.isclose(recall_at_k(retrieved, relevant, k=2), 0.5)
    assert np.isclose(recall_at_k(retrieved, relevant, k=4), 1.0)

    assert np.isclose(precision_at_k(retrieved, relevant, k=1), 0.0)
    assert np.isclose(precision_at_k(retrieved, relevant, k=2), 0.5)
    assert np.isclose(precision_at_k(retrieved, relevant, k=4), 0.5)

    assert np.isclose(reciprocal_rank(retrieved, relevant), 0.5)
    assert np.isclose(reciprocal_rank(["x", "y"], relevant), 0.0)
    assert np.isclose(reciprocal_rank(retrieved, relevant, k=1), 0.0)

    # Duplicate retrieved IDs must not double-count relevance.
    assert np.isclose(recall_at_k(["b", "b", "a"], relevant, k=3), 0.5)
    assert np.isclose(precision_at_k(["b", "b", "a"], relevant, k=3), 1.0 / 3.0)


def test_evaluate_retrieval_skips_unlabeled_queries():
    results = [
        {"query_id": "q1", "retrieved_ids": ["a", "b"], "relevant_ids": ["a"]},
        {"query_id": "q2", "retrieved_ids": ["x", "b"], "relevant_ids": ["b", "c"]},
        {"query_id": "q3", "retrieved_ids": ["x"], "relevant_ids": []},
    ]

    summary = evaluate_retrieval(results, k_values=(1, 2), include_per_query=True)

    assert summary["num_evaluated"] == 2
    assert summary["num_skipped"] == 1
    assert np.isclose(summary["mrr"], (1.0 + 0.5) / 2.0)
    assert np.isclose(summary["recall_at_k"]["1"], (1.0 + 0.0) / 2.0)
    assert np.isclose(summary["recall_at_k"]["2"], (1.0 + 0.5) / 2.0)
    assert np.isclose(summary["precision_at_k"]["1"], (1.0 + 0.0) / 2.0)
    assert np.isclose(summary["precision_at_k"]["2"], (0.5 + 0.5) / 2.0)
    assert len(summary["per_query"]) == 2
