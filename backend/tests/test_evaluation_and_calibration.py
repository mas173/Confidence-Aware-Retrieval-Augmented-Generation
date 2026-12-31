import json
import numpy as np
import pytest

from backend.app.schemas.experiment import ExperimentConfig
from backend.app.schemas.retrieval import Evidence
from backend.app.services.adaptive import AdaptiveController
from backend.app.services.calibration import (
    brier_score,
    evaluate_calibration,
    expected_calibration_error,
    fit_calibrator,
)
from backend.app.services.confidence import ConfidenceEngine
from backend.app.services.evaluation import (
    build_ablation_weights,
    exact_match_score,
    normalize_answer,
    paired_comparison,
    run_experiment,
    summarize_runs,
    token_f1_score,
)
from backend.app.services.generation import HuggingFaceGenerator
from backend.app.strategies.confidence_aware import ConfidenceAwareRAG
from backend.app.strategies.threshold import ThresholdRAG
from backend.app.strategies.traditional import TraditionalRAG


class _FakePipeline:
    def __init__(self, text: str):
        self.text = text

    def __call__(self, prompt: str, **kwargs):
        return [{"generated_text": self.text}]


class _StaticRetriever:
    def __init__(self, mapping: dict[str, list[Evidence]]):
        self.mapping = mapping

    def search(self, query: str, top_k: int | None = None) -> list[Evidence]:
        items = self.mapping.get(query, [])
        return [item.model_copy() for item in items[: (top_k or 5)]]


def _ev(chunk_id: str, text: str, score: float = 0.85, rank: int = 1, doc_id: str = "d1"):
    return Evidence(
        chunk_id=chunk_id,
        document_id=doc_id,
        text=text,
        score=score,
        rank=rank,
        metadata={"metric": "cosine_ip"},
    )


def test_qa_metrics_normalization_em_and_f1():
    assert normalize_answer("The Paris, France! [E1]") == "paris france"
    assert exact_match_score("The Paris! [E1]", ["Paris", "Paris, France"]) == 1.0
    assert exact_match_score("Lyon", ["Paris"]) == 0.0

    # pred: ["paris", "france"] (2), ref: ["paris", "capital", "france"] (3), overlap=2
    # P = 2/2 = 1.0, R = 2/3, F1 = 2 * 1 * (2/3) / (5/3) = 0.8
    assert np.isclose(token_f1_score("Paris, France", ["Paris capital France"]), 0.8)
    assert token_f1_score("completely wrong", ["Paris"]) == 0.0


def test_calibration_ece_brier_platt_and_isotonic():
    # Perfect probabilities -> ECE = 0, Brier = 0
    assert np.isclose(brier_score([1.0, 0.0], [1, 0]), 0.0)
    assert np.isclose(expected_calibration_error([1.0, 0.0], [1, 0], n_bins=5)["ece"], 0.0)

    # Uncalibrated evaluation must warn clearly
    uncal = evaluate_calibration([0.8, 0.2], [1, 0])
    assert uncal["calibrated"] is False
    assert uncal["warnings"]

    cal_scores = [0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9]
    cal_labels = [0, 0, 0, 0, 1, 1, 1, 1]

    platt = fit_calibrator(cal_scores, cal_labels, method="platt")
    platt_eval = evaluate_calibration([0.15, 0.85], [0, 1], calibrator=platt, n_bins=5)
    assert platt_eval["calibrated"] is True
    assert platt_eval["method"] == "platt"
    assert platt_eval["brier_score"] < 0.25

    iso = fit_calibrator(cal_scores, cal_labels, method="isotonic")
    iso_eval = evaluate_calibration([0.15, 0.85], [0, 1], calibrator=iso, n_bins=5)
    assert iso_eval["calibrated"] is True
    assert np.isclose(iso_eval["brier_score"], 0.0)

    with pytest.raises(ValueError, match="both positive"):
        fit_calibrator([0.5, 0.7], [1, 1], method="platt")


def test_ablation_weights_and_statistical_helpers():
    no_s = build_ablation_weights("S", (0.2, 0.2, 0.2, 0.2, 0.2))
    assert no_s[0] == 0.0
    assert np.isclose(sum(no_s), 1.0)
    assert all(np.isclose(w, 0.25) for w in no_s[1:])

    with pytest.raises(ValueError, match="Unknown indicator"):
        build_ablation_weights("Z")

    stats_summary = summarize_runs([0.6, 0.8, 1.0])
    assert stats_summary["n"] == 3
    assert np.isclose(stats_summary["mean"], 0.8)
    assert np.isclose(stats_summary["std"], 0.2)

    same = paired_comparison([0.5, 0.7, 0.9], [0.5, 0.7, 0.9])
    assert same["p_value"] == 1.0

    diff = paired_comparison([0.9, 0.95, 0.85, 0.92], [0.5, 0.52, 0.48, 0.51], test="ttest")
    assert diff["mean_diff"] > 0.3
    assert diff["p_value"] < 0.01


def test_run_experiment_writes_all_artifacts_and_metrics(tmp_path):
    retriever = _StaticRetriever({
        "What is the capital of France?": [
            _ev("c1", "Paris is the capital of France.", score=0.92, rank=1, doc_id="d1"),
            _ev("c2", "France's capital city is Paris.", score=0.88, rank=2, doc_id="d2"),
        ],
        "Who built the Mars elevator?": [
            _ev("c3", "Bananas grow on tropical trees.", score=0.15, rank=1, doc_id="d3"),
        ],
    })
    gen = HuggingFaceGenerator(
        model_name="fake/llm",
        pipeline_factory=lambda *a, **kw: _FakePipeline("Paris [E1]"),
    )
    examples = [
        {
            "example_id": "q1",
            "question": "What is the capital of France?",
            "answers": ["Paris"],
            "is_answerable": True,
            "evidence_ids": ["c1"],
        },
        {
            "example_id": "q2",
            "question": "Who built the Mars elevator?",
            "answers": [],
            "is_answerable": False,
            "evidence_ids": [],
        },
    ]
    config = ExperimentConfig(
        experiment_name="e3_smoke",
        strategy="confidence_aware",
        dataset="synthetic",
        split="validation",
        embedding_model="fake/emb",
        llm_model="fake/llm",
        prompt_version="grounding_v1",
        confidence_threshold=0.55,
    )
    strategy = ConfidenceAwareRAG(
        confidence_engine=ConfidenceEngine(threshold=0.55),
        controller=AdaptiveController(initial_k=2, max_k=2, max_rounds=0, step=1),
    )

    summary = run_experiment(
        examples=examples,
        strategy=strategy,
        retriever=retriever,
        generator=gen,
        config=config,
        runs_dir=tmp_path,
        run_id="run-001",
        k_values=(1, 2),
    )

    run_dir = tmp_path / "run-001"
    for filename in (
        "config.yaml",
        "environment.txt",
        "predictions.jsonl",
        "retrieved_evidence.jsonl",
        "references.jsonl",
        "metrics.json",
        "timings.json",
        "notes.md",
    ):
        assert (run_dir / filename).exists(), f"Missing {filename}"

    assert summary.num_examples == 2
    assert summary.metrics["answer_quality"]["exact_match_answered"] == 1.0
    assert summary.metrics["reliability"]["abstention_rate"] == 0.5
    assert summary.metrics["reliability"]["unanswerable_abstention_rate"] == 1.0
    assert summary.metrics["reliability"]["selective_risk"] == 0.0
    assert summary.metrics["retrieval"]["mrr"] == 1.0
    assert summary.metrics["retrieval"]["num_skipped"] == 1

    saved_metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert saved_metrics == summary.metrics


def test_srs_robustness_scenarios():
    """Verify E3 handles key SRS robustness scenarios safely."""
    engine = ConfidenceEngine(threshold=0.60)
    ctrl = AdaptiveController(initial_k=2, max_k=2, max_rounds=0, step=1)
    e3 = ConfidenceAwareRAG(confidence_engine=engine, controller=ctrl)
    gen = HuggingFaceGenerator(
        model_name="fake/llm",
        pipeline_factory=lambda *a, **kw: _FakePipeline("Answer [E1]"),
    )

    # 1. Irrelevant context -> abstain
    r_irrel = e3.run(
        "What is quantum entanglement?",
        _StaticRetriever({"What is quantum entanglement?": [_ev("c1", "Oranges are citrus.", 0.25)]}),
        gen,
    )
    assert r_irrel.abstained is True

    # 2. Contradictory evidence (even high similarity) -> abstain
    r_conflict = e3.run(
        "What is the capital of France?",
        _StaticRetriever({
            "What is the capital of France?": [
                _ev("c1", "Paris is the capital of France.", 0.95, 1, "d1"),
                _ev("c2", "Paris is not the capital of France.", 0.95, 2, "d2"),
            ]
        }),
        gen,
    )
    assert r_conflict.abstained is True
    assert r_conflict.confidence.has_contradiction is True

    # 3. Duplicate passages do not inflate agreement
    r_dup = e3.run(
        "What is the capital of France?",
        _StaticRetriever({
            "What is the capital of France?": [
                _ev("c1", "Paris is the capital of France.", 0.85, 1, "d1"),
                _ev("c2", "Paris is the capital of France.", 0.85, 2, "d2"),
            ]
        }),
        gen,
    )
    assert r_dup.confidence.indicator_details["agreement"].is_missing is True

    # 4. High-similarity but non-answering passage -> Traditional answers, E3 checks R/C
    r_sim_trap_e1 = TraditionalRAG(top_k=1).run(
        "Who won the Nobel Prize in Chemistry in 1999?",
        _StaticRetriever({
            "Who won the Nobel Prize in Chemistry in 1999?": [
                _ev("c1", "The banquet menu featured French desserts.", 0.90, 1, "d1"),
            ]
        }),
        gen,
    )
    r_sim_trap_e3 = e3.run(
        "Who won the Nobel Prize in Chemistry in 1999?",
        _StaticRetriever({
            "Who won the Nobel Prize in Chemistry in 1999?": [
                _ev("c1", "The banquet menu featured French desserts.", 0.90, 1, "d1"),
            ]
        }),
        gen,
    )
    assert r_sim_trap_e1.abstained is False
    assert r_sim_trap_e3.abstained is True

    # 5. Fixed threshold sensitivity check (0.5 vs 0.95)
    t_retriever = _StaticRetriever({
        "What is RAG?": [_ev("c1", "RAG uses retrieved evidence.", 0.75, 1, "d1")]
    })
    assert ThresholdRAG(similarity_threshold=0.5, top_k=1).run("What is RAG?", t_retriever, gen).abstained is False
    assert ThresholdRAG(similarity_threshold=0.95, top_k=1).run("What is RAG?", t_retriever, gen).abstained is True
