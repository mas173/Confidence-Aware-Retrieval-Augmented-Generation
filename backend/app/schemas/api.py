from typing import Any, Literal
from pydantic import BaseModel, Field

from backend.app.schemas.query import SourceReference, TimingsMs
from backend.app.schemas.retrieval import Evidence

StrategyName = Literal["traditional_rag", "threshold_rag", "confidence_aware"]


class DocumentSummary(BaseModel):
    document_id: str
    filename: str
    storage_name: str
    file_type: str
    file_size_bytes: int
    file_sha256: str
    status: str
    total_pages: int | None = None
    total_text_characters: int
    total_chunks: int
    duplicate_chunks: int
    is_indexed: bool
    warnings: list[str] = Field(default_factory=list)
    created_at: str


class IndexDocumentsRequest(BaseModel):
    document_ids: list[str] | None = None


class IndexDocumentsResponse(BaseModel):
    index_name: str
    indexed_documents: list[str]
    total_chunks: int = Field(ge=0)
    num_vectors: int = Field(ge=0)
    dimension: int = Field(ge=0)


class DeleteDocumentResponse(BaseModel):
    document_id: str
    deleted: bool
    removed_vectors: int = Field(ge=0)


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    strategy: StrategyName = "confidence_aware"
    collection_id: str = "default"
    top_k: int = Field(default=5, ge=1, le=50)
    similarity_threshold: float | None = Field(default=None, ge=-1.0, le=1.0)
    confidence_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    include_debug: bool = False


class QueryResponse(BaseModel):
    query_id: str
    strategy: str
    answer: str
    abstained: bool
    evidence_status: str | None = None
    abstention_reason: str | None = None
    confidence: dict[str, Any] | None = None
    sources: list[SourceReference] = Field(default_factory=list)
    cited_evidence_ids: list[str] = Field(default_factory=list)
    unknown_citations: list[str] = Field(default_factory=list)
    retrieval_rounds: int = Field(default=1, ge=0)
    timings_ms: TimingsMs
    debug: dict[str, Any] | None = None


class ExperimentExample(BaseModel):
    example_id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    answers: list[str] = Field(default_factory=list)
    is_answerable: bool = True
    evidence_ids: list[str] = Field(default_factory=list)


class ExperimentRunRequest(BaseModel):
    experiment_name: str = Field(min_length=1, max_length=120)
    strategy: StrategyName = "confidence_aware"
    dataset: str = "custom"
    split: str = "validation"
    examples: list[ExperimentExample] = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)
    similarity_threshold: float | None = Field(default=None, ge=-1.0, le=1.0)
    confidence_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    random_seed: int = 42
    notes: str = ""
