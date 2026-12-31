from typing import Any
from pydantic import BaseModel, Field


class CitationAudit(BaseModel):
    """Audit verifying that all returned sources trace back to real evidence."""

    is_valid: bool
    num_sources: int = Field(ge=0)
    num_evidence: int = Field(ge=0)
    missing_evidence_chunk_ids: list[str] = Field(default_factory=list)
    unknown_citations: list[str] = Field(default_factory=list)
    abstention_clean: bool = True
    warnings: list[str] = Field(default_factory=list)


class ClaimSupport(BaseModel):
    """Support decision for one factual claim extracted from an answer."""

    claim: str
    supported: bool
    cited_ids: list[str] = Field(default_factory=list)
    supporting_chunk_ids: list[str] = Field(default_factory=list)
    best_overlap: float = Field(default=0.0, ge=0.0, le=1.0)
    reason: str = ""


class SupportEvaluation(BaseModel):
    """Claim-level answer support summary across an entire generated answer."""

    method: str
    support_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    supported_count: int = Field(default=0, ge=0)
    total_claims: int = Field(default=0, ge=0)
    claims: list[ClaimSupport] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class GroundingReport(BaseModel):
    """Combined citation integrity and claim-support report for one QueryResult."""

    query_id: str
    strategy: str
    abstained: bool
    citation_audit: CitationAudit
    support: SupportEvaluation | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
