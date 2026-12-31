import numpy as np
import pytest

from backend.app.schemas.retrieval import Evidence
from backend.app.services.embeddings import EmbeddingService
from backend.app.services.generation import (
    INSUFFICIENT_EVIDENCE_ANSWER,
    HuggingFaceGenerator,
)
from backend.app.services.retrieval import SemanticRetriever
from backend.app.services.vector_store import FaissVectorStore
from backend.app.strategies.threshold import (
    ThresholdRAG,
    evaluate_threshold_grid,
    select_best_threshold,
)
from backend.app.strategies.traditional import TraditionalRAG


class _FakePipeline:
    def __init__(self, response_text: str):
        self.response_text = response_text
        self.prompts = []

    def __call__(self, prompt: str, **kwargs):
        self.prompts.append(prompt)
        return [{"generated_text": self.response_text}]


class _ExactEmbedder:
    """Maps phrases to hand-crafted unit vectors for exact cosine scores."""

    _VECTORS = {
        "paris france": np.array([1.0, 0.0, 0.0], dtype=np.float32),
        "paris partial": np.array([0.6, 0.8, 0.0], dtype=np.float32),
        "unrelated topic": np.array([0.0, 1.0, 0.0], dtype=np.float32),
    }

    def __init__(self, *args, **kwargs):
        pass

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
        rows = []
        for text in texts:
            vec = self._VECTORS[text.lower()].copy()
            if normalize_embeddings:
                vec = vec / np.linalg.norm(vec)
            rows.append(vec)
        return np.stack(rows, axis=0).astype(np.float32)


def _setup(index_type="IndexFlatIP"):
    emb = EmbeddingService(
        model_name="fake/exact",
        normalize_embeddings=True,
        model_factory=lambda *a, **kw: _ExactEmbedder(),
    )
    store = FaissVectorStore(index_type=index_type, normalize_embeddings=True)
    store.build_from_chunks(
        [
            {"chunk_id": "c_high", "document_id": "d1", "text": "paris france", "page_number": 1},
            {"chunk_id": "c_mid", "document_id": "d1", "text": "paris partial", "page_number": 2},
            {"chunk_id": "c_low", "document_id": "d2", "text": "unrelated topic", "page_number": 1},
        ],
        emb,
    )
    retriever = SemanticRetriever(emb, store, default_top_k=3)

    pipes = []

    def pipe_factory(task, model, device=None):
        pipe = _FakePipeline("Paris is in France [E1].")
        pipes.append(pipe)
        return pipe

    generator = HuggingFaceGenerator(
        model_name="fake/llm",
        pipeline_factory=pipe_factory,
    )
    return retriever, generator, pipes


def test_threshold_rag_filters_out_low_similarity_chunks():
    retriever, generator, pipes = _setup()
    strategy = ThresholdRAG(similarity_threshold=0.55, top_k=3)

    result = strategy.run("paris france", retriever, generator)

    assert result.strategy == "threshold_rag"
    assert result.abstained is False
    assert [e.chunk_id for e in result.evidence] == ["c_high", "c_mid"]
    assert result.metadata["accepted_count"] == 2
    assert result.metadata["rejected_count"] == 1
    assert result.metadata["rejected_chunk_ids"] == ["c_low"]
    # Rejected passage must not reach the LLM prompt.
    assert "unrelated topic" not in pipes[0].prompts[0]
    assert "paris france" in pipes[0].prompts[0]
    assert "paris partial" in pipes[0].prompts[0]


def test_threshold_rag_exact_boundary_is_inclusive():
    retriever, generator, _ = _setup()
    # c_mid has exact cosine similarity 0.6 with "paris france".
    strategy = ThresholdRAG(similarity_threshold=0.6, top_k=3)

    result = strategy.run("paris france", retriever, generator)
    assert [e.chunk_id for e in result.evidence] == ["c_high", "c_mid"]


def test_threshold_rag_abstains_without_calling_llm():
    retriever, generator, pipes = _setup()
    # Use a threshold higher than the max possible cosine score (1.0).
    strategy = ThresholdRAG(similarity_threshold=1.01, top_k=3)

    result = strategy.run("paris france", retriever, generator)

    assert result.abstained is True
    assert result.answer == INSUFFICIENT_EVIDENCE_ANSWER
    assert result.sources == []
    assert result.cited_evidence_ids == []
    assert result.timings_ms.generation == 0.0
    assert result.metadata["accepted_count"] == 0
    assert result.metadata["rejected_count"] == 3
    assert generator.is_loaded is False
    assert pipes == []


def test_threshold_rag_rejects_l2_distance_metric():
    with pytest.raises(ValueError, match="cosine_ip"):
        ThresholdRAG(similarity_threshold=0.5, metric="l2_distance")

    retriever, generator, _ = _setup(index_type="IndexFlatL2")
    strategy = ThresholdRAG(similarity_threshold=0.5, top_k=3)

    with pytest.raises(ValueError, match="does not match"):
        strategy.run("paris france", retriever, generator)


def test_threshold_rag_validation_errors():
    with pytest.raises(ValueError, match="top_k"):
        ThresholdRAG(top_k=0)
    with pytest.raises(ValueError, match="top_k"):
        ThresholdRAG(top_k=True)
    with pytest.raises(ValueError, match="finite"):
        ThresholdRAG(similarity_threshold=float("nan"))
    with pytest.raises(ValueError, match="finite"):
        ThresholdRAG(similarity_threshold=float("inf"))
    with pytest.raises(ValueError, match="finite"):
        ThresholdRAG(similarity_threshold=True)  # type: ignore[arg-type]

    retriever, generator, _ = _setup()
    with pytest.raises(ValueError, match="Question"):
        ThresholdRAG().run("   ", retriever, generator)


def test_fair_comparison_traditional_vs_threshold():
    retriever, generator, pipes = _setup()
    trad_result = TraditionalRAG(top_k=3).run("paris france", retriever, generator)
    thresh_result = ThresholdRAG(similarity_threshold=0.7, top_k=3).run(
        "paris france",
        retriever,
        generator,
    )

    assert trad_result.strategy == "traditional_rag"
    assert thresh_result.strategy == "threshold_rag"
    assert len(trad_result.evidence) == 3
    assert len(thresh_result.evidence) == 1
    assert thresh_result.evidence[0].chunk_id == "c_high"
    assert len(pipes[0].prompts) == 2


def test_evaluate_threshold_grid_and_select_best():
    samples = [
        {"score": 0.9, "is_relevant": True},
        {"score": 0.7, "is_relevant": True},
        {"score": 0.5, "is_relevant": False},
        {"score": 0.2, "is_relevant": False},
    ]

    grid = evaluate_threshold_grid(samples, thresholds=[0.3, 0.6, 0.95])
    assert len(grid) == 3

    # At 0.3: accepts 0.9 (TP), 0.7 (TP), 0.5 (FP); rejects 0.2 (TN)
    assert grid[0]["tp"] == 2 and grid[0]["fp"] == 1 and grid[0]["tn"] == 1 and grid[0]["fn"] == 0
    assert np.isclose(grid[0]["precision"], 2.0 / 3.0)
    assert np.isclose(grid[0]["recall"], 1.0)
    assert np.isclose(grid[0]["acceptance_rate"], 0.75)

    # At 0.6: perfect separation (TP=2, TN=2, FP=0, FN=0)
    assert np.isclose(grid[1]["f1"], 1.0)
    assert np.isclose(grid[1]["acceptance_rate"], 0.5)

    # At 0.95: rejects everything (FN=2, TN=2)
    assert np.isclose(grid[2]["f1"], 0.0)
    assert np.isclose(grid[2]["rejection_rate"], 1.0)

    best = select_best_threshold(grid, metric_key="f1")
    assert best["threshold"] == 0.6

    with pytest.raises(ValueError, match="metric_key"):
        select_best_threshold(grid, metric_key="accuracy")
