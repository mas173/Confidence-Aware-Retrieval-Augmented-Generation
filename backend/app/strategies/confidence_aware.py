import time
import uuid

from backend.app.schemas.query import QueryResult, TimingsMs
from backend.app.services.adaptive import AdaptiveController
from backend.app.services.confidence import ConfidenceEngine
from backend.app.services.generation import (
    INSUFFICIENT_EVIDENCE_ANSWER,
    Generator,
)
from backend.app.services.retrieval import SemanticRetriever
from backend.app.strategies.base import RetrievalStrategy


class ConfidenceAwareRAG(RetrievalStrategy):
    """E3 Proposed Method: multi-indicator scoring, bounded expansion, and abstention."""

    name: str = "confidence_aware"

    def __init__(
        self,
        confidence_engine: ConfidenceEngine | None = None,
        controller: AdaptiveController | None = None,
    ) -> None:
        self.confidence_engine = confidence_engine or ConfidenceEngine()
        self.controller = controller or AdaptiveController()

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
        outcome = self.controller.run(
            question=clean_question,
            retriever=retriever,
            confidence_engine=self.confidence_engine,
        )
        retrieval_ms = (time.perf_counter() - retrieval_start) * 1000.0

        metadata = {
            "initial_k": self.controller.initial_k,
            "max_k": self.controller.max_k,
            "max_rounds": self.controller.max_rounds,
            "round_history": outcome.round_history,
        }

        if not outcome.accepted:
            total_ms = (time.perf_counter() - total_start) * 1000.0
            return QueryResult(
                query_id=str(uuid.uuid4()),
                question=clean_question,
                strategy=self.name,
                answer=INSUFFICIENT_EVIDENCE_ANSWER,
                abstained=True,
                sources=[],
                evidence=outcome.evidence,
                cited_evidence_ids=[],
                unknown_citations=[],
                prompt_version=None,
                model_name=generator.model_name,
                retrieval_rounds=outcome.retrieval_rounds,
                confidence=outcome.confidence,
                evidence_status=outcome.evidence_status,
                abstention_reason=outcome.reason,
                timings_ms=TimingsMs(
                    retrieval=retrieval_ms,
                    generation=0.0,
                    total=total_ms,
                ),
                metadata=metadata,
            )

        answer_result = generator.generate(clean_question, outcome.evidence)
        total_ms = (time.perf_counter() - total_start) * 1000.0

        return QueryResult(
            query_id=str(uuid.uuid4()),
            question=clean_question,
            strategy=self.name,
            answer=answer_result.answer,
            abstained=answer_result.abstained,
            sources=answer_result.sources,
            evidence=outcome.evidence,
            cited_evidence_ids=answer_result.cited_evidence_ids,
            unknown_citations=answer_result.unknown_citations,
            prompt_version=answer_result.prompt_version,
            model_name=answer_result.model_name,
            retrieval_rounds=outcome.retrieval_rounds,
            confidence=outcome.confidence,
            evidence_status=outcome.evidence_status,
            abstention_reason=None,
            timings_ms=TimingsMs(
                retrieval=retrieval_ms,
                generation=answer_result.generation_ms,
                total=total_ms,
            ),
            metadata=metadata,
        )
