from typing import Any, Literal
from pydantic import BaseModel, Field


class IndexManifest(BaseModel):
    index_name: str
    embedding_model: str
    model_revision: str | None = None
    dimension: int = Field(gt=0)
    normalize_embeddings: bool
    index_type: Literal["IndexFlatIP", "IndexFlatL2"]
    metric: Literal["cosine_ip", "l2_distance"]
    chunker_version: str | None = None
    corpus_checksum: str
    created_at: str
    num_vectors: int = Field(ge=0)


class SearchHit(BaseModel):
    row_id: int = Field(ge=0)
    chunk_id: str
    document_id: str
    text: str
    score: float
    rank: int = Field(ge=1)
    page_number: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
