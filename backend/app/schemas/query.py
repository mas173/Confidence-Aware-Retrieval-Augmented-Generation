from typing import Any
from pydantic import BaseModel, Field

from backend.app.schemas.confidence import ConfidenceResult
from backend.app.schemas.retrieval import Evidence


class SourceReference(BaseModel):
    """Verified reference pointing back to a real retrieved chunk."""

    evidence_id: str | None = None
    chunk_id: str
    document_id: str
    page_number: int | None = None
    score: float | None = None
    rank: int | None = Field(default=None, ge=1)
    filename: str | None = None
    passage: str | None = None


class TimingsMs(BaseModel):
    """Latency breakdown in milliseconds."""

    retrieval: float = Field(ge=0.0)
    generation: float = Field(ge=0.0)
    total: float = Field(ge=0.0)


class AnswerResult(BaseModel):
    """Output returned by any Generator adapter."""

    answer: str
    abstained: bool = False
    sources: list[SourceReference] = Field(default_factory=list)
    cited_evidence_ids: list[str] = Field(default_factory=list)
    unknown_citations: list[str] = Field(default_factory=list)
    prompt_version: str = "grounding_v1"
    model_name: str
    generation_ms: float = Field(ge=0.0)


class QueryResult(BaseModel):
    """Unified response returned by every RAG strategy."""

    query_id: str
    question: str
    strategy: str
    answer: str
    abstained: bool
    sources: list[SourceReference] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    cited_evidence_ids: list[str] = Field(default_factory=list)
    unknown_citations: list[str] = Field(default_factory=list)
    prompt_version: str | None = None
    model_name: str | None = None
    retrieval_rounds: int = Field(default=1, ge=0)
    confidence: ConfidenceResult | None = None
    evidence_status: str | None = None
    abstention_reason: str | None = None
    timings_ms: TimingsMs
    metadata: dict[str, Any] = Field(default_factory=dict)
