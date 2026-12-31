import numpy as np
import pytest

from backend.app.schemas.retrieval import Evidence
from backend.app.services.confidence import (
    ConfidenceEngine,
    collapse_duplicates,
    combine,
    compute_agreement,
    compute_consistency,
    compute_coverage,
    compute_relevance,
    compute_semantic_similarity,
    jaccard_overlap,
    select_confidence_weights,
    validate_weights,
)


def _ev(chunk_id: str, text: str, score: float = 0.8, rank: int = 1, doc_id: str = "d1"):
    return Evidence(
        chunk_id=chunk_id,
        document_id=doc_id,
        text=text,
        score=score,
        rank=rank,
        metadata={"metric": "cosine_ip"},
    )


def test_semantic_similarity_indicator_and_edge_cases():
    empty = compute_semantic_similarity([])
    assert empty.score == 0.0 and empty.is_missing is True

    evidence = [
        _ev("c1", "alpha", score=0.9, rank=1),
        _ev("c2", "beta", score=0.6, rank=2),
        _ev("c3", "gamma", score=-0.2, rank=3),
    ]
    res = compute_semantic_similarity(evidence, top_n=2, aggregation="mean")
    assert np.isclose(res.score, 0.75)
    assert np.isclose(res.details["score_spread"], 0.3)

    res_all = compute_semantic_similarity(evidence, top_n=3, aggregation="mean")
    # Negative score -0.2 clips to 0.0 -> (0.9 + 0.6 + 0.0) / 3 = 0.5
    assert np.isclose(res_all.score, 0.5)

    res_max = compute_semantic_similarity(evidence, top_n=3, aggregation="max")
    assert np.isclose(res_max.score, 0.9)

    with pytest.raises(ValueError, match="cosine_ip"):
        compute_semantic_similarity(evidence, metric="l2_distance")


def test_relevance_indicator_prototype_and_custom_scorer():
    q = "What is the capital of France?"
    rel = _ev("c1", "Paris is the capital of France.", score=0.8)
    irrel = _ev("c2", "Bananas are yellow tropical fruit.", score=0.8)

    high = compute_relevance(q, [rel])
    low = compute_relevance(q, [irrel])
    assert high.score > low.score
    assert np.isclose(high.score, 1.0)
    assert np.isclose(low.score, 0.0)

    # Custom cross-encoder hook overrides prototype.
    custom = compute_relevance(q, [rel, irrel], relevance_scorer=lambda q, p: 0.7 if "Paris" in p else 0.1)
    assert custom.method == "custom_relevance_scorer"
    assert np.isclose(custom.score, 0.4)


def test_duplicate_passages_do_not_inflate_agreement():
    ev1 = _ev("c1", "Paris is the capital of France in Europe.")
    ev_dup = _ev("c2", "Paris is the capital of France in Europe.", doc_id="d2")
    ev_near = _ev("c3", "Paris is the capital of France in Europe today.")

    kept, collapsed = collapse_duplicates([ev1, ev_dup, ev_near], near_dup_jaccard=0.8)
    assert len(kept) == 1
    assert collapsed == 2

    res = compute_agreement([ev1, ev_dup], single_passage_policy=0.5)
    assert res.is_missing is True
    assert res.method == "single_passage_policy"
    assert np.isclose(res.score, 0.5)
    assert res.details["duplicates_collapsed"] == 1


def test_agreement_detects_contradiction_and_supports_custom_nli():
    p1 = _ev("c1", "Paris is the capital of France.")
    p2 = _ev("c2", "Paris is not the capital of France.", doc_id="d2")

    conflict = compute_agreement([p1, p2])
    assert conflict.details["has_contradiction"] is True
    assert conflict.details["contradiction_pairs"] == 1
    assert np.isclose(conflict.score, 0.0)

    custom = compute_agreement(
        [p1, p2],
        pair_agreement_scorer=lambda a, b: {"score": 0.9, "contradiction": False},
    )
    assert custom.method == "custom_pair_agreement_scorer"
    assert np.isclose(custom.score, 0.9)
    assert custom.details["has_contradiction"] is False


def test_coverage_multi_part_question():
    question = "Where is Paris located and what is its population?"
    partial = [_ev("c1", "Paris is located in northern France.")]
    full = [
        _ev("c1", "Paris is located in northern France."),
        _ev("c2", "The population of Paris exceeds two million.", doc_id="d2"),
    ]

    cov_partial = compute_coverage(question, partial)
    cov_full = compute_coverage(question, full)
    assert np.isclose(cov_partial.score, 0.5)
    assert cov_partial.details["unsupported_facets"]
    assert np.isclose(cov_full.score, 1.0)


def test_consistency_indicator_jaccard_overlap():
    assert np.isclose(jaccard_overlap(["c1", "c2"], ["c2", "c3"]), 1.0 / 3.0)
    assert np.isclose(jaccard_overlap([], []), 0.0)

    single = compute_consistency([_ev("c1", "text")], retrieval_runs=None, missing_policy=0.5)
    assert single.is_missing is True
    assert np.isclose(single.score, 0.5)

    stable = compute_consistency(
        [],
        retrieval_runs=[["c1", "c2", "c3"], ["c1", "c2", "c3"]],
    )
    assert np.isclose(stable.score, 1.0)

    disjoint = compute_consistency(
        [],
        retrieval_runs=[["c1", "c2"], ["c3", "c4"]],
    )
    assert np.isclose(disjoint.score, 0.0)

    mixed = compute_consistency(
        [],
        retrieval_runs=[["c1", "c2"], ["c2", "c3"]],
    )
    assert np.isclose(mixed.score, 1.0 / 3.0)


def test_combine_and_validate_weights():
    assert np.isclose(combine(1.0, 0.5, 0.5, 0.0, 1.0, (0.2, 0.2, 0.2, 0.2, 0.2)), 0.6)

    with pytest.raises(ValueError, match="sum to 1.0"):
        validate_weights((0.5, 0.5, 0.5, 0.0, 0.0))
    with pytest.raises(ValueError, match="non-negative"):
        validate_weights((1.2, -0.2, 0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="5 weights"):
        validate_weights((0.5, 0.5))
    with pytest.raises(ValueError, match=r"\[0.0, 1.0\]"):
        combine(1.5, 0.5, 0.5, 0.5, 0.5, (0.2, 0.2, 0.2, 0.2, 0.2))


def test_confidence_engine_accepts_and_blocks_contradiction():
    engine = ConfidenceEngine(threshold=0.6)
    question = "What is the capital of France?"

    good_evidence = [
        _ev("c1", "Paris is the capital of France.", score=0.92, rank=1, doc_id="d1"),
        _ev("c2", "France's capital city is Paris.", score=0.88, rank=2, doc_id="d2"),
    ]
    good_res = engine.score(
        question,
        good_evidence,
        retrieval_runs=[["c1", "c2"], ["c1", "c2"]],
    )
    assert good_res.status == "sufficient"
    assert good_res.is_calibrated_probability is False
    assert good_res.has_contradiction is False
    assert good_res.overall >= 0.6

    # Even with very high similarity, contradiction blocks "sufficient".
    conflicting = [
        _ev("c1", "Paris is the capital of France.", score=0.95, rank=1, doc_id="d1"),
        _ev("c2", "Paris is not the capital of France.", score=0.95, rank=2, doc_id="d2"),
    ]
    bad_res = engine.score(
        question,
        conflicting,
        retrieval_runs=[["c1", "c2"], ["c1", "c2"]],
    )
    assert bad_res.has_contradiction is True
    assert bad_res.status == "review_or_retrieve_more"
    assert any("contradictory" in r.lower() for r in bad_res.reasons)

    empty_res = engine.score(question, [])
    assert empty_res.status == "insufficient"
    assert empty_res.overall == 0.0


def test_select_confidence_weights_picks_lowest_mse():
    val_records = [
        {"components": (0.9, 0.9, 0.8, 0.9, 0.8), "label": 1},
        {"components": (0.9, 0.1, 0.2, 0.1, 0.8), "label": 0},  # high S, low R/C -> unsupported!
    ]
    candidates = [
        (0.2, 0.2, 0.2, 0.2, 0.2),  # equal
        (0.05, 0.4, 0.1, 0.4, 0.05),  # R & C heavy
    ]

    result = select_confidence_weights(val_records, candidates)
    assert np.isclose(result["best"]["weights"]["relevance"], 0.4)
    assert result["candidates"][1]["mse"] < result["candidates"][0]["mse"]
