import numpy as np

from backend.app.schemas.query import QueryResult, SourceReference, TimingsMs
from backend.app.schemas.retrieval import Evidence
from backend.app.services.grounding import (
    evaluate_claim_support,
    evaluate_query_grounding,
    split_into_claims,
    validate_answer_citations,
)


def _ev(chunk_id: str, text: str, doc_id: str = "d1", page: int | None = 1):
    return Evidence(
        chunk_id=chunk_id,
        document_id=doc_id,
        text=text,
        score=0.9,
        rank=1,
        page_number=page,
    )


def _src(eid: str, chunk_id: str, text: str, doc_id: str = "d1"):
    return SourceReference(
        evidence_id=eid,
        chunk_id=chunk_id,
        document_id=doc_id,
        page_number=1,
        passage=text,
    )


def _result(**overrides):
    base = dict(
        query_id="q-1",
        question="Where is Paris?",
        strategy="confidence_aware",
        answer="Paris is the capital of France [E1].",
        abstained=False,
        sources=[_src("E1", "c1", "Paris is the capital of France.")],
        evidence=[_ev("c1", "Paris is the capital of France.")],
        cited_evidence_ids=["E1"],
        unknown_citations=[],
        timings_ms=TimingsMs(retrieval=5.0, generation=20.0, total=25.0),
    )
    base.update(overrides)
    return QueryResult(**base)


def test_split_into_claims_handles_bullets_and_bare_citations():
    text = (
        "- Paris is the capital of France [E1].\n"
        "- The Seine flows through Paris [E2].\n"
        "[E1]"
    )
    claims = split_into_claims(text)
    assert claims == [
        "Paris is the capital of France [E1].",
        "The Seine flows through Paris [E2].",
    ]
    assert split_into_claims("   ") == []


def test_validate_answer_citations_catches_fabricated_and_unknown_sources():
    clean = validate_answer_citations(_result())
    assert clean.is_valid is True
    assert clean.missing_evidence_chunk_ids == []
    assert clean.unknown_citations == []
    assert clean.abstention_clean is True

    # Source chunk ID not present in retrieved evidence
    bad_src = validate_answer_citations(
        _result(sources=[_src("E1", "c_fake", "Invented source")])
    )
    assert bad_src.is_valid is False
    assert bad_src.missing_evidence_chunk_ids == ["c_fake"]

    # Unknown inline citation flagged
    bad_cite = validate_answer_citations(_result(unknown_citations=["E99"]))
    assert bad_cite.is_valid is False
    assert bad_cite.unknown_citations == ["E99"]

    # Abstention with leftover sources is flagged
    dirty_abstain = validate_answer_citations(
        _result(abstained=True, cited_evidence_ids=["E1"])
    )
    assert dirty_abstain.is_valid is False
    assert dirty_abstain.abstention_clean is False


def test_evaluate_claim_support_partial_and_negation_safeguard():
    sources = [
        _src("E1", "c1", "Paris is the capital of France."),
        _src("E2", "c2", "FAISS searches dense vectors efficiently."),
    ]
    answer = (
        "Paris is the capital of France [E1]. "
        "Mars has three underground oceans [E1]. "
        "Paris is not the capital of France [E1]."
    )

    report = evaluate_claim_support(answer, sources)
    assert report.total_claims == 3
    assert report.supported_count == 1
    assert np.isclose(report.support_rate, 1.0 / 3.0)
    assert report.claims[0].supported is True
    assert report.claims[0].supporting_chunk_ids == ["c1"]
    assert report.claims[1].supported is False
    assert report.claims[2].supported is False
    assert "negation" in report.claims[2].reason.lower()
    assert report.limitations


def test_evaluate_claim_support_respects_inline_citation_scope():
    sources = [
        _src("E1", "c1", "Paris is the capital of France."),
        _src("E2", "c2", "Berlin is the capital of Germany."),
    ]
    # Citing [E1] for a Berlin fact should fail even though E2 has the fact.
    report = evaluate_claim_support("Berlin is the capital of Germany [E1].", sources)
    assert report.supported_count == 0
    assert report.claims[0].supported is False

    # Citing an unknown inline ID fails immediately.
    bad = evaluate_claim_support("Paris is the capital of France [E9].", sources)
    assert bad.claims[0].supported is False
    assert "not present" in bad.claims[0].reason.lower()


def test_evaluate_claim_support_accepts_custom_entailment_evaluator():
    sources = [_src("E1", "c1", "The capital of France is the city of Paris.")]
    report = evaluate_claim_support(
        "France's main administrative city is Paris [E1].",
        sources,
        claim_entailment_fn=lambda claim, passage: True,
    )
    assert report.method == "custom_claim_entailment"
    assert report.support_rate == 1.0
    assert report.limitations == []


def test_evaluate_query_grounding_handles_answered_and_abstained():
    answered = evaluate_query_grounding(_result())
    assert answered.citation_audit.is_valid is True
    assert answered.support is not None
    assert answered.support.support_rate == 1.0

    abstained = evaluate_query_grounding(
        _result(
            abstained=True,
            answer="I cannot answer reliably.",
            sources=[],
            cited_evidence_ids=[],
        )
    )
    assert abstained.citation_audit.is_valid is True
    assert abstained.support is None
