import math
import time
import uuid
from typing import Any, Sequence

from backend.app.core.config import INITIAL_TOP_K, SIMILARITY_THRESHOLD
from backend.app.schemas.query import QueryResult, TimingsMs
from backend.app.schemas.retrieval import Evidence
from backend.app.services.generation import (
    INSUFFICIENT_EVIDENCE_ANSWER,
    Generator,
)
from backend.app.services.retrieval import SemanticRetriever
from backend.app.strategies.base import RetrievalStrategy


def _validate_threshold(value: float, name: str = "similarity_threshold") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number.")
    float_val = float(value)
    if not math.isfinite(float_val):
        raise ValueError(f"{name} must be finite.")
    return float_val


class ThresholdRAG(RetrievalStrategy):
    """E2 Baseline: retrieve top-K chunks, filter by a fixed similarity gate."""

    name: str = "threshold_rag"

    def __init__(
        self,
        similarity_threshold: float = SIMILARITY_THRESHOLD,
        top_k: int = INITIAL_TOP_K,
        metric: str = "cosine_ip",
    ) -> None:
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer.")
        if metric != "cosine_ip":
            raise ValueError(
                f"Unsupported metric '{metric}' for fixed similarity gating. "
                "Only 'cosine_ip' (higher = more similar) can be compared with '>='."
            )

        self.similarity_threshold = _validate_threshold(similarity_threshold)
        self.top_k = top_k
        self.metric = metric

    def _filter_evidence(
        self,
        evidence: Sequence[Evidence],
    ) -> tuple[list[Evidence], list[Evidence]]:
        accepted: list[Evidence] = []
        rejected: list[Evidence] = []

        for item in evidence:
            item_metric = (item.metadata or {}).get("metric")
            if item_metric is not None and item_metric != self.metric:
                raise ValueError(
                    f"Evidence metric '{item_metric}' does not match "
                    f"ThresholdRAG metric '{self.metric}'."
                )
            if item.score >= self.similarity_threshold:
                accepted.append(item)
            else:
                rejected.append(item)

        return accepted, rejected

    def run(
        self,
        question: str,
        retriever: SemanticRetriever,
        generator: Generator,
    ) -> QueryResult:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question must not be empty.")

        clean_question = question.strip()
        total_start = time.perf_counter()

        retrieval_start = time.perf_counter()
        evidence = retriever.search(clean_question, top_k=self.top_k)
        retrieval_ms = (time.perf_counter() - retrieval_start) * 1000.0

        accepted, rejected = self._filter_evidence(evidence)

        base_metadata: dict[str, Any] = {
            "top_k": self.top_k,
            "similarity_threshold": self.similarity_threshold,
            "metric": self.metric,
            "retrieved_count": len(evidence),
            "accepted_count": len(accepted),
            "rejected_count": len(rejected),
            "rejected_chunk_ids": [item.chunk_id for item in rejected],
        }

        if not accepted:
            total_ms = (time.perf_counter() - total_start) * 1000.0
            base_metadata["reason"] = (
                "No retrieved passage met the fixed similarity threshold."
            )
            return QueryResult(
                query_id=str(uuid.uuid4()),
                question=clean_question,
                strategy=self.name,
                answer=INSUFFICIENT_EVIDENCE_ANSWER,
                abstained=True,
                sources=[],
                evidence=evidence,
                cited_evidence_ids=[],
                unknown_citations=[],
                prompt_version=None,
                model_name=generator.model_name,
                retrieval_rounds=1,
                timings_ms=TimingsMs(
                    retrieval=retrieval_ms,
                    generation=0.0,
                    total=total_ms,
                ),
                metadata=base_metadata,
            )

        answer_result = generator.generate(clean_question, accepted)
        total_ms = (time.perf_counter() - total_start) * 1000.0

        return QueryResult(
            query_id=str(uuid.uuid4()),
            question=clean_question,
            strategy=self.name,
            answer=answer_result.answer,
            abstained=answer_result.abstained,
            sources=answer_result.sources,
            evidence=accepted,
            cited_evidence_ids=answer_result.cited_evidence_ids,
            unknown_citations=answer_result.unknown_citations,
            prompt_version=answer_result.prompt_version,
            model_name=answer_result.model_name,
            retrieval_rounds=1,
            timings_ms=TimingsMs(
                retrieval=retrieval_ms,
                generation=answer_result.generation_ms,
                total=total_ms,
            ),
            metadata=base_metadata,
        )


def evaluate_threshold_grid(
    labeled_passages: Sequence[dict[str, Any]],
    thresholds: Sequence[float],
) -> list[dict[str, Any]]:
    """Evaluate a grid of similarity thresholds on validation-split passages.

    Each item in labeled_passages must contain:
      - "score": float cosine-like similarity score
      - "is_relevant": bool ground-truth relevance label
    """
    if not labeled_passages:
        raise ValueError("labeled_passages must not be empty.")
    if not thresholds:
        raise ValueError("thresholds must not be empty.")

    total = len(labeled_passages)
    results: list[dict[str, Any]] = []

    for raw_threshold in thresholds:
        threshold = _validate_threshold(raw_threshold, name="threshold")
        tp = fp = tn = fn = 0

        for item in labeled_passages:
            score = _validate_threshold(item["score"], name="score")
            is_rel = bool(item["is_relevant"])
            predicted_accept = score >= threshold

            if predicted_accept and is_rel:
                tp += 1
            elif predicted_accept and not is_rel:
                fp += 1
            elif not predicted_accept and is_rel:
                fn += 1
            else:
                tn += 1

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (
            (2.0 * precision * recall / (precision + recall))
            if (precision + recall)
            else 0.0
        )

        results.append({
            "threshold": threshold,
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "acceptance_rate": (tp + fp) / total,
            "rejection_rate": (tn + fn) / total,
        })

    return results


def select_best_threshold(
    grid_results: Sequence[dict[str, Any]],
    metric_key: str = "f1",
) -> dict[str, Any]:
    """Select the threshold entry maximizing metric_key (ties prefer higher threshold)."""
    if not grid_results:
        raise ValueError("grid_results must not be empty.")
    if metric_key not in {"f1", "precision", "recall"}:
        raise ValueError(
            f"Unsupported metric_key '{metric_key}'. Choose from f1, precision, recall."
        )
    return max(
        grid_results,
        key=lambda row: (row[metric_key], row["threshold"]),
    )
