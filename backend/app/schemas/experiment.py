from typing import Any, Literal
from pydantic import BaseModel, Field


class ExperimentConfig(BaseModel):
    """Serializable experiment configuration saved alongside every run."""

    experiment_name: str
    strategy: Literal["traditional_rag", "threshold_rag", "confidence_aware"]
    dataset: str
    split: str
    embedding_model: str
    llm_model: str
    prompt_version: str
    chunk_size: int | None = None
    chunk_overlap: int | None = None
    initial_top_k: int = Field(default=5, ge=1)
    max_top_k: int = Field(default=20, ge=1)
    similarity_threshold: float | None = None
    confidence_threshold: float | None = None
    random_seed: int = 42
    extra: dict[str, Any] = Field(default_factory=dict)


class ExperimentRunSummary(BaseModel):
    """Summary returned after running or loading a saved experiment."""

    experiment_id: str
    experiment_name: str
    strategy: str
    dataset: str
    split: str
    status: Literal["completed", "failed"]
    created_at: str
    run_dir: str
    num_examples: int = Field(ge=0)
    metrics: dict[str, Any] = Field(default_factory=dict)
    timings: dict[str, Any] = Field(default_factory=dict)
