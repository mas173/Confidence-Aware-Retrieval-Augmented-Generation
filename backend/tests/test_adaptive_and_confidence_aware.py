import pytest

from backend.app.schemas.retrieval import Evidence
from backend.app.services.adaptive import AdaptiveController
from backend.app.services.confidence import ConfidenceEngine
from backend.app.services.generation import (
    INSUFFICIENT_EVIDENCE_ANSWER,
    HuggingFaceGenerator,
)
from backend.app.strategies.confidence_aware import ConfidenceAwareRAG


class _FakeRetriever:
    """Returns the top-k items from a fixed ranked list, recording all calls."""

    def __init__(self, items: list[Evidence]):
        self.items = items
        self.calls: list[int] = []

    def search(self, query: str, top_k: int | None = None) -> list[Evidence]:
        k = top_k or 5
        self.calls.append(k)
        return [item.model_copy() for item in self.items[:k]]


class _FakePipeline:
    def __init__(self, response_text: str):
        self.response_text = response_text
        self.prompts: list[str] = []

    def __call__(self, prompt: str, **kwargs):
        self.prompts.append(prompt)
        return [{"generated_text": self.response_text}]


def _ev(chunk_id: str, text: str, score: float = 0.9, rank: int = 1, doc_id: str = "d1"):
    return Evidence(
        chunk_id=chunk_id,
        document_id=doc_id,
        text=text,
        score=score,
        rank=rank,
        metadata={"metric": "cosine_ip"},
    )


def _make_generator(answer: str = "Paris is located in France [E1]."):
    pipes = []

    def factory(task, model, device=None):
        pipe = _FakePipeline(answer)
        pipes.append(pipe)
        return pipe

    gen = HuggingFaceGenerator(model_name="fake/llm", pipeline_factory=factory)
    return gen, pipes


def test_sufficient_evidence_accepted_on_first_round():
    retriever = _FakeRetriever([
        _ev("c1", "Paris is the capital of France.", score=0.92, rank=1, doc_id="d1"),
        _ev("c2", "France's capital city is Paris.", score=0.88, rank=2, doc_id="d2"),
    ])
    engine = ConfidenceEngine(threshold=0.55)
    controller = AdaptiveController(initial_k=2, max_k=6, max_rounds=2, step=2)

    outcome = controller.run("What is the capital of France?", retriever, engine)

    assert outcome.accepted is True
    assert outcome.action == "accept"
    assert outcome.evidence_status == "sufficient"
    assert outcome.retrieval_rounds == 1
    assert retriever.calls == [2]


def test_low_quality_triggers_expansion_and_accepts_when_confidence_rises():
    # First 2 chunks miss the population facet; expanding to 4 finds it!
    retriever = _FakeRetriever([
        _ev("c1", "Paris is located in northern France.", score=0.85, rank=1, doc_id="d1"),
        _ev("c2", "The Seine river flows through Paris.", score=0.70, rank=2, doc_id="d2"),
        _ev("c3", "The population of Paris is over two million.", score=0.68, rank=3, doc_id="d3"),
        _ev("c4", "Paris is famous for art museums.", score=0.62, rank=4, doc_id="d4"),
    ])
    engine = ConfidenceEngine(threshold=0.50)
    controller = AdaptiveController(
        initial_k=2,
        max_k=4,
        max_rounds=2,
        step=2,
        min_coverage=0.8,
        min_relevance=0.25,
    )

    outcome = controller.run(
        "Where is Paris located and what is its population?",
        retriever,
        engine,
    )

    assert outcome.accepted is True
    assert outcome.retrieval_rounds == 2
    assert len(retriever.calls) == 2
    assert retriever.calls[0] == 2
    assert retriever.calls[1] == 4
    assert len(outcome.round_history) == 2
    assert outcome.round_history[0]["action"] == "retrieve_more"
    assert outcome.round_history[1]["action"] == "accept"


def test_low_confidence_at_max_k_abstains():
    retriever = _FakeRetriever([
        _ev("c1", "Bananas grow on tropical plants.", score=0.30, rank=1),
        _ev("c2", "Oranges are citrus fruits.", score=0.25, rank=2),
    ])
    engine = ConfidenceEngine(threshold=0.70)
    controller = AdaptiveController(initial_k=2, max_k=2, max_rounds=3, step=2)

    outcome = controller.run("Who invented quantum computing?", retriever, engine)

    assert outcome.accepted is False
    assert outcome.action == "abstain"
    assert outcome.evidence_status == "insufficient"
    assert outcome.retrieval_rounds == 1
    assert "maximum retrieval count" in outcome.reason.lower()


def test_duplicate_results_stop_without_infinite_loop():
    # Always returns the exact same 2 chunks even when asked for higher K.
    class _StuckRetriever:
        def __init__(self):
            self.calls = 0

        def search(self, query, top_k=None):
            self.calls += 1
            return [
                _ev("c1", "Unrelated text about gardening.", score=0.3, rank=1),
                _ev("c2", "Unrelated text about cooking.", score=0.25, rank=2),
            ]

    retriever = _StuckRetriever()
    engine = ConfidenceEngine(threshold=0.80)
    controller = AdaptiveController(initial_k=2, max_k=20, max_rounds=5, step=2)

    outcome = controller.run("What is dark matter?", retriever, engine)

    assert outcome.accepted is False
    assert outcome.action == "abstain"
    assert retriever.calls == 2
    assert "no new unique passages" in outcome.reason.lower()


def test_max_rounds_and_max_k_are_strictly_respected():
    items = [
        _ev(f"c{i}", f"Unrelated item {i}", score=0.2, rank=i + 1, doc_id=f"d{i}")
        for i in range(30)
    ]
    retriever = _FakeRetriever(items)
    engine = ConfidenceEngine(threshold=0.90)
    controller = AdaptiveController(initial_k=2, max_k=6, max_rounds=1, step=2)

    outcome = controller.run("What is the speed of light?", retriever, engine)

    assert outcome.accepted is False
    assert outcome.retrieval_rounds == 2  # initial round + 1 expansion
    assert len(outcome.evidence) <= 6
    assert max(retriever.calls) <= 6


def test_contradiction_and_low_coverage_block_acceptance_even_with_high_similarity():
    # High similarity (0.95) + contradiction
    conflict_retriever = _FakeRetriever([
        _ev("c1", "Paris is the capital of France.", score=0.95, rank=1, doc_id="d1"),
        _ev("c2", "Paris is not the capital of France.", score=0.95, rank=2, doc_id="d2"),
    ])
    engine = ConfidenceEngine(threshold=0.40)
    controller = AdaptiveController(initial_k=2, max_k=2, max_rounds=1, step=1)
    conflict_outcome = controller.run("What is the capital of France?", conflict_retriever, engine)
    assert conflict_outcome.accepted is False
    assert "contradictory" in conflict_outcome.reason.lower()

    # High similarity (0.95) + incomplete coverage on 2-part question
    partial_retriever = _FakeRetriever([
        _ev("c1", "Paris is located in France.", score=0.95, rank=1, doc_id="d1"),
        _ev("c2", "France is located in Europe.", score=0.92, rank=2, doc_id="d2"),
    ])
    partial_controller = AdaptiveController(
        initial_k=2,
        max_k=2,
        max_rounds=1,
        step=1,
        min_coverage=0.9,
        min_relevance=0.1,
    )
    partial_outcome = partial_controller.run(
        "Where is Paris located and what is its population?",
        partial_retriever,
        engine,
    )
    assert partial_outcome.accepted is False
    assert "coverage" in partial_outcome.reason.lower()


def test_bounded_dynamic_threshold_is_clamped():
    controller = AdaptiveController(
        threshold_adjuster=lambda q, conf, rnd, base: 5.0,
        min_threshold=0.45,
        max_threshold=0.80,
    )
    engine = ConfidenceEngine(threshold=0.65)
    conf = engine.score("Paris?", [_ev("c1", "Paris is in France.")])

    assert controller.effective_threshold("Paris?", conf, 0) == 0.80

    low_controller = AdaptiveController(
        threshold_adjuster=lambda q, conf, rnd, base: -1.0,
        min_threshold=0.45,
        max_threshold=0.80,
    )
    assert low_controller.effective_threshold("Paris?", conf, 0) == 0.45


def test_confidence_aware_rag_accept_and_abstain_paths():
    engine = ConfidenceEngine(threshold=0.55)
    controller = AdaptiveController(initial_k=2, max_k=4, max_rounds=1, step=2)
    strategy = ConfidenceAwareRAG(confidence_engine=engine, controller=controller)

    # Accept path -> calls LLM and attaches confidence + evidence_status
    good_retriever = _FakeRetriever([
        _ev("c1", "Paris is the capital of France.", score=0.92, rank=1, doc_id="d1"),
        _ev("c2", "France's capital city is Paris.", score=0.88, rank=2, doc_id="d2"),
    ])
    gen_ok, pipes_ok = _make_generator("Paris is the capital of France [E1].")
    res_ok = strategy.run("What is the capital of France?", good_retriever, gen_ok)

    assert res_ok.strategy == "confidence_aware"
    assert res_ok.abstained is False
    assert res_ok.evidence_status == "sufficient"
    assert res_ok.confidence is not None
    assert res_ok.confidence.is_calibrated_probability is False
    assert len(pipes_ok) == 1
    assert res_ok.timings_ms.generation >= 0.0

    # Abstain path (empty index) -> NEVER calls LLM
    empty_retriever = _FakeRetriever([])
    gen_no, pipes_no = _make_generator("Should never be generated")
    res_no = strategy.run("What is the capital of France?", empty_retriever, gen_no)

    assert res_no.abstained is True
    assert res_no.answer == INSUFFICIENT_EVIDENCE_ANSWER
    assert res_no.evidence_status == "insufficient"
    assert res_no.abstention_reason is not None
    assert res_no.sources == []
    assert res_no.timings_ms.generation == 0.0
    assert gen_no.is_loaded is False
    assert pipes_no == []


def test_controller_validation_errors():
    with pytest.raises(ValueError, match="max_k"):
        AdaptiveController(initial_k=10, max_k=5)
    with pytest.raises(ValueError, match="max_rounds"):
        AdaptiveController(max_rounds=-1)
    with pytest.raises(ValueError, match="min_threshold"):
        AdaptiveController(min_threshold=0.9, max_threshold=0.4)

    strategy = ConfidenceAwareRAG()
    gen, _ = _make_generator()
    with pytest.raises(ValueError, match="Question"):
        strategy.run("   ", _FakeRetriever([]), gen)
