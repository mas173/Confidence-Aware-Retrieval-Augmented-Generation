from typing import Any
from pydantic import BaseModel, Field


class Evidence(BaseModel):
    """Consistent retrieval result shared across all RAG strategies."""

    chunk_id: str
    document_id: str
    text: str
    score: float
    rank: int = Field(ge=1)
    page_number: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
