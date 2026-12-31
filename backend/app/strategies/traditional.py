import time
import uuid

from backend.app.core.config import INITIAL_TOP_K
from backend.app.schemas.query import QueryResult, TimingsMs
from backend.app.services.generation import Generator
from backend.app.services.retrieval import SemanticRetriever
from backend.app.strategies.base import RetrievalStrategy


class TraditionalRAG(RetrievalStrategy):
    """E1 Baseline: retrieve top-K chunks and pass them straight to the LLM."""

    name: str = "traditional_rag"

    def __init__(self, top_k: int = INITIAL_TOP_K) -> None:
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer.")
        self.top_k = top_k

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

        answer_result = generator.generate(clean_question, evidence)
        total_ms = (time.perf_counter() - total_start) * 1000.0

        return QueryResult(
            query_id=str(uuid.uuid4()),
            question=clean_question,
            strategy=self.name,
            answer=answer_result.answer,
            abstained=answer_result.abstained,
            sources=answer_result.sources,
            evidence=evidence,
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
            metadata={"top_k": self.top_k},
        )
