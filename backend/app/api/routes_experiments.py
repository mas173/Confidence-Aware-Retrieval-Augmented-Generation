import logging

from fastapi import APIRouter, Depends, HTTPException

from backend.app.core.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    CONFIDENCE_THRESHOLD,
    MAX_TOP_K,
    SIMILARITY_THRESHOLD,
)
from backend.app.core.state import AppState, get_app_state
from backend.app.schemas.api import ExperimentRunRequest
from backend.app.schemas.experiment import ExperimentConfig
from backend.app.services.adaptive import AdaptiveController
from backend.app.services.confidence import ConfidenceEngine
from backend.app.services.evaluation import run_experiment
from backend.app.services.generation import PROMPT_VERSION
from backend.app.strategies.confidence_aware import ConfidenceAwareRAG
from backend.app.strategies.threshold import ThresholdRAG
from backend.app.strategies.traditional import TraditionalRAG

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/experiments", tags=["Experiments"])


def _build_experiment_strategy(payload: ExperimentRunRequest):
    if payload.strategy == "traditional_rag":
        return TraditionalRAG(top_k=payload.top_k)

    if payload.strategy == "threshold_rag":
        return ThresholdRAG(
            similarity_threshold=(
                payload.similarity_threshold
                if payload.similarity_threshold is not None
                else SIMILARITY_THRESHOLD
            ),
            top_k=payload.top_k,
        )

    conf_threshold = (
        payload.confidence_threshold
        if payload.confidence_threshold is not None
        else CONFIDENCE_THRESHOLD
    )
    return ConfidenceAwareRAG(
        confidence_engine=ConfidenceEngine(threshold=conf_threshold),
        controller=AdaptiveController(
            initial_k=payload.top_k,
            max_k=max(MAX_TOP_K, payload.top_k),
            base_threshold=conf_threshold,
        ),
    )


@router.get("")
def list_experiments(state: AppState = Depends(get_app_state)):
    return state.repository.list_experiments()


@router.post("/run")
def start_experiment_run(
    payload: ExperimentRunRequest,
    state: AppState = Depends(get_app_state),
):
    try:
        retriever = state.get_retriever(default_top_k=payload.top_k)
        strategy = _build_experiment_strategy(payload)
        config = ExperimentConfig(
            experiment_name=payload.experiment_name,
            strategy=payload.strategy,
            dataset=payload.dataset,
            split=payload.split,
            embedding_model=state.embedding_service.model_name,
            llm_model=state.generator.model_name,
            prompt_version=PROMPT_VERSION,
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            initial_top_k=payload.top_k,
            max_top_k=max(MAX_TOP_K, payload.top_k),
            similarity_threshold=(
                payload.similarity_threshold
                if payload.similarity_threshold is not None
                else (SIMILARITY_THRESHOLD if payload.strategy == "threshold_rag" else None)
            ),
            confidence_threshold=(
                payload.confidence_threshold
                if payload.confidence_threshold is not None
                else (CONFIDENCE_THRESHOLD if payload.strategy == "confidence_aware" else None)
            ),
            random_seed=payload.random_seed,
        )
        summary = run_experiment(
            examples=[ex.model_dump() for ex in payload.examples],
            strategy=strategy,
            retriever=retriever,
            generator=state.generator,
            config=config,
            runs_dir=state.runs_dir,
            notes=payload.notes,
        )
        state.repository.save_experiment(summary, config)
        return summary.model_dump()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.exception("Unexpected error while running experiment")
        raise HTTPException(
            status_code=500,
            detail="Experiment run failed.",
        ) from exc


@router.get("/{experiment_id}")
def get_experiment(
    experiment_id: str,
    state: AppState = Depends(get_app_state),
):
    record = state.repository.get_experiment(experiment_id)
    if record is None:
        raise HTTPException(
            status_code=404,
            detail=f"Experiment '{experiment_id}' not found.",
        )
    return record
