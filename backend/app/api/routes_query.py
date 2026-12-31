import logging

from fastapi import APIRouter, Depends, HTTPException

from backend.app.core.config import (
    CONFIDENCE_THRESHOLD,
    MAX_TOP_K,
    SIMILARITY_THRESHOLD,
)
from backend.app.core.state import AppState, get_app_state
from backend.app.schemas.api import QueryRequest, QueryResponse
from backend.app.services.adaptive import AdaptiveController
from backend.app.services.confidence import ConfidenceEngine
from backend.app.strategies.confidence_aware import ConfidenceAwareRAG
from backend.app.strategies.threshold import ThresholdRAG
from backend.app.strategies.traditional import TraditionalRAG

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Query"])


def _build_strategy(payload: QueryRequest):
    if payload.strategy == "traditional_rag":
        return TraditionalRAG(top_k=payload.top_k)

    if payload.strategy == "threshold_rag":
        threshold = (
            payload.similarity_threshold
            if payload.similarity_threshold is not None
            else SIMILARITY_THRESHOLD
        )
        return ThresholdRAG(
            similarity_threshold=threshold,
            top_k=payload.top_k,
        )

    if payload.strategy == "confidence_aware":
        conf_threshold = (
            payload.confidence_threshold
            if payload.confidence_threshold is not None
            else CONFIDENCE_THRESHOLD
        )
        engine = ConfidenceEngine(threshold=conf_threshold)
        controller = AdaptiveController(
            initial_k=payload.top_k,
            max_k=max(MAX_TOP_K, payload.top_k),
            base_threshold=conf_threshold,
        )
        return ConfidenceAwareRAG(
            confidence_engine=engine,
            controller=controller,
        )

    raise ValueError(f"Unsupported strategy '{payload.strategy}'.")


@router.post("/query", response_model=QueryResponse)
def run_query(
    payload: QueryRequest,
    state: AppState = Depends(get_app_state),
):
    if not payload.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Question must not be empty.",
        )

    try:
        retriever = state.get_retriever(default_top_k=payload.top_k)
        strategy = _build_strategy(payload)
        result = strategy.run(
            question=payload.question.strip(),
            retriever=retriever,
            generator=state.generator,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.exception("Unexpected error while handling query")
        raise HTTPException(
            status_code=500,
            detail="Query execution failed.",
        ) from exc

    if state.log_queries:
        try:
            state.repository.log_query(result, collection_id=payload.collection_id)
        except Exception:
            logger.exception("Failed to record query log")

    confidence_payload = None
    if result.confidence is not None:
        confidence_payload = result.confidence.components.model_dump()
        confidence_payload["status"] = result.confidence.status
        confidence_payload["has_contradiction"] = result.confidence.has_contradiction
        confidence_payload["reasons"] = result.confidence.reasons
        confidence_payload["is_calibrated_probability"] = (
            result.confidence.is_calibrated_probability
        )

    debug_payload = None
    if payload.include_debug:
        debug_payload = {
            "prompt_version": result.prompt_version,
            "model_name": result.model_name,
            "metadata": result.metadata,
            "evidence": [ev.model_dump() for ev in result.evidence],
        }
        if result.confidence is not None:
            debug_payload["indicator_details"] = {
                name: detail.model_dump()
                for name, detail in result.confidence.indicator_details.items()
            }

    return QueryResponse(
        query_id=result.query_id,
        strategy=result.strategy,
        answer=result.answer,
        abstained=result.abstained,
        evidence_status=result.evidence_status,
        abstention_reason=result.abstention_reason,
        confidence=confidence_payload,
        sources=result.sources,
        cited_evidence_ids=result.cited_evidence_ids,
        unknown_citations=result.unknown_citations,
        retrieval_rounds=result.retrieval_rounds,
        timings_ms=result.timings_ms,
        debug=debug_payload,
    )
