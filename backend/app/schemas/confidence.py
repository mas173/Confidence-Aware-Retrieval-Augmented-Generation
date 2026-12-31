from typing import Any, Literal
from pydantic import BaseModel, Field


class IndicatorScore(BaseModel):
    """Diagnostic output for a single normalized confidence indicator."""

    name: str
    score: float = Field(ge=0.0, le=1.0)
    raw_score: float | None = None
    method: str
    is_missing: bool = False
    details: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class ConfidenceComponents(BaseModel):
    """Five normalized component scores plus their composite weighted score."""

    semantic_similarity: float = Field(ge=0.0, le=1.0)
    relevance: float = Field(ge=0.0, le=1.0)
    agreement: float = Field(ge=0.0, le=1.0)
    coverage: float = Field(ge=0.0, le=1.0)
    consistency: float = Field(ge=0.0, le=1.0)
    overall: float = Field(ge=0.0, le=1.0)


class ConfidenceResult(BaseModel):
    """Full output returned by the multi-indicator ConfidenceEngine."""

    overall: float = Field(ge=0.0, le=1.0)
    components: ConfidenceComponents
    indicator_details: dict[str, IndicatorScore] = Field(default_factory=dict)
    weights: dict[str, float]
    threshold: float = Field(ge=0.0, le=1.0)
    status: Literal["sufficient", "review_or_retrieve_more", "insufficient"]
    has_contradiction: bool = False
    reasons: list[str] = Field(default_factory=list)
    # Explicitly marks the composite indicator as uncalibrated until fitted
    # on a dedicated calibration/validation split.
    is_calibrated_probability: bool = False
