import numpy as np
import pytest

from backend.app.schemas.query import QueryResult
from backend.app.schemas.retrieval import Evidence
from backend.app.services.data_processing import ingestion
from backend.app.services.embeddings import EmbeddingService
from backend.app.services.generation import (
    INSUFFICIENT_EVIDENCE_ANSWER,
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    HuggingFaceGenerator,
    build_prompt,
    extract_and_validate_citations,
    format_context,
)
from backend.app.services.retrieval import SemanticRetriever
from backend.app.services.vector_store import FaissVectorStore
from backend.app.strategies.traditional import TraditionalRAG


class _FakePipeline:
    def __init__(self, response_text: str):
        self.response_text = response_text
        self.calls = []

    def __call__(self, prompt: str, **kwargs):
        self.calls.append({"prompt": prompt, "kwargs": kwargs})
        return [{"generated_text": self.response_text}]


class _KeywordEmbedder:
    _VOCAB = ("paris", "france", "faiss", "vector", "python", "rag")

    def __init__(self, *args, **kwargs):
        pass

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
        rows = []
        for text in texts:
            low = text.lower()
            vec = np.array([float(low.count(t)) for t in self._VOCAB], dtype=np.float32)
            if np.linalg.norm(vec) == 0.0:
                vec[0] = 1.0
            if normalize_embeddings:
                vec = vec / np.linalg.norm(vec)
            rows.append(vec)
        return np.stack(rows, axis=0).astype(np.float32)


def _make_evidence():
    return [
        Evidence(
            chunk_id="doc1_c0",
            document_id="doc1",
            text="Paris is the capital of France.",
            score=0.92,
            rank=1,
            page_number=2,
            metadata={"document_name": "geography.pdf"},
        ),
        Evidence(
            chunk_id="doc2_c0",
            document_id="doc2",
            text="FAISS stores normalized dense vectors.",
            score=0.15,
            rank=2,
            page_number=None,
            metadata={"document_name": "rag.txt"},
        ),
    ]


def _make_generator(response_text: str, task: str = "text2text-generation"):
    holder = []

    def factory(selected_task, model, device=None):
        pipe = _FakePipeline(response_text)
        holder.append({"task": selected_task, "model": model, "pipe": pipe})
        return pipe

    gen = HuggingFaceGenerator(
        model_name="fake/small-instruct",
        task=task,
        pipeline_factory=factory,
    )
    return gen, holder


def test_format_context_and_build_prompt():
    evidence = _make_evidence()
    context, ev_map = format_context(evidence)

    assert "[E1] document=doc1, page=2, chunk=doc1_c0" in context
    assert "Paris is the capital of France." in context
    assert "[E2] document=doc2, page=None, chunk=doc2_c0" in context
    assert list(ev_map.keys()) == ["E1", "E2"]

    sys_prompt, user_prompt, _ = build_prompt("What is the capital of France?", evidence)
    assert sys_prompt == SYSTEM_PROMPT
    assert "Question: What is the capital of France?" in user_prompt
    assert context in user_prompt


def test_extract_and_validate_citations_filters_unknown_ids():
    _, ev_map = format_context(_make_evidence())
    sources, valid_ids, unknown_ids = extract_and_validate_citations(
        "Paris is the capital [E1], repeated [E1], and fake [E99] [E0].",
        ev_map,
    )

    assert valid_ids == ["E1"]
    assert unknown_ids == ["E99", "E0"]
    assert len(sources) == 1
    assert sources[0].chunk_id == "doc1_c0"
    assert sources[0].document_id == "doc1"
    assert sources[0].page_number == 2
    assert sources[0].filename == "geography.pdf"


def test_generator_empty_evidence_abstains_without_calling_llm():
    gen, holder = _make_generator("Paris is the capital [E1].")
    result = gen.generate("What is the capital of France?", [])

    assert result.abstained is True
    assert result.answer == INSUFFICIENT_EVIDENCE_ANSWER
    assert result.sources == []
    assert result.cited_evidence_ids == []
    assert result.prompt_version == PROMPT_VERSION
    assert gen.is_loaded is False
    assert holder == []


def test_generator_abstention_text_drops_fabricated_citations():
    gen, _ = _make_generator("The available evidence is insufficient [E1].")
    result = gen.generate("Who won the 2099 World Cup?", _make_evidence())

    assert result.abstained is True
    assert result.sources == []
    assert result.cited_evidence_ids == []


def test_generator_lazy_loads_and_supports_causal_task():
    gen, holder = _make_generator(
        "Paris is the capital of France [E1].",
        task="text-generation",
    )
    assert gen.is_loaded is False

    r1 = gen.generate("Capital of France?", _make_evidence())
    r2 = gen.generate("Capital of France?", _make_evidence())

    assert len(holder) == 1
    assert holder[0]["pipe"].calls[0]["kwargs"]["return_full_text"] is False
    assert r1.abstained is False
    assert r1.cited_evidence_ids == ["E1"]
    assert r1.sources[0].chunk_id == "doc1_c0"
    assert r1.generation_ms >= 0.0
    assert r2.model_name == "fake/small-instruct"


def test_generator_validation_errors():
    with pytest.raises(ValueError, match="task"):
        HuggingFaceGenerator(task="unsupported-task")
    with pytest.raises(ValueError, match="max_new_tokens"):
        HuggingFaceGenerator(max_new_tokens=0)
    with pytest.raises(ValueError, match="temperature"):
        HuggingFaceGenerator(temperature=-0.5)

    gen, _ = _make_generator("ok")
    with pytest.raises(ValueError, match="Question"):
        gen.generate("   ", _make_evidence())


def test_traditional_rag_end_to_end_with_phase3_to_5(tmp_path, monkeypatch):
    monkeypatch.setattr(ingestion, "UPLOAD_DIR", tmp_path / "uploads")
    (tmp_path / "uploads").mkdir()

    report = ingestion.ingest_document(
        file_bytes=b"Paris is the capital of France.\n\nFAISS searches vectors fast.",
        original_filename="facts.txt",
        declared_mime="text/plain",
    )

    emb_service = EmbeddingService(
        model_name="fake/kw",
        model_factory=lambda *a, **kw: _KeywordEmbedder(),
    )
    store = FaissVectorStore(index_name="trad_test")
    store.build_from_chunks(report.chunks, emb_service)
    retriever = SemanticRetriever(emb_service, store, default_top_k=2)

    generator, holder = _make_generator("The capital of France is Paris [E1].")
    strategy = TraditionalRAG(top_k=2)

    result = strategy.run("What is the capital of France?", retriever, generator)

    assert isinstance(result, QueryResult)
    assert result.strategy == "traditional_rag"
    assert result.abstained is False
    assert result.retrieval_rounds == 1
    assert result.prompt_version == PROMPT_VERSION
    assert result.cited_evidence_ids == ["E1"]
    assert result.unknown_citations == []
    assert result.sources[0].chunk_id == result.evidence[0].chunk_id
    assert result.sources[0].document_id == report.document_id
    assert result.timings_ms.retrieval >= 0.0
    assert result.timings_ms.generation >= 0.0
    assert result.timings_ms.total >= 0.0
    assert "Paris is the capital of France." in holder[0]["pipe"].calls[0]["prompt"]
    assert "gold_answer" not in holder[0]["pipe"].calls[0]["prompt"]


def test_traditional_rag_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="top_k"):
        TraditionalRAG(top_k=0)
    with pytest.raises(ValueError, match="top_k"):
        TraditionalRAG(top_k=True)

    strategy = TraditionalRAG(top_k=2)
    gen, _ = _make_generator("ok")
    emb = EmbeddingService(model_name="fake/kw", model_factory=lambda *a, **kw: _KeywordEmbedder())
    store = FaissVectorStore(dimension=6)
    retriever = SemanticRetriever(emb, store)

    with pytest.raises(ValueError, match="Question"):
        strategy.run("  ", retriever, gen)
