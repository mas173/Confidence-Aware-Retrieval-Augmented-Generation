
from pydantic import BaseModel, Field
from typing import Literal


class DocumentChunk(BaseModel):
    chunk_id: str
    document_id: str
    document_name: str

    page_number: int | None = None

    start_offset: int
    end_offset: int

    text: str = Field(min_length=1)

    content_hash: str
    canonical_chunk_id: str
    is_duplicate: bool = False

    chunker_version: str
    chunk_size: int
    chunk_overlap: int


class DocumentProcessingReport(BaseModel):
    document_id: str
    original_filename: str
    storage_name: str

    file_type: Literal["pdf", "txt"]
    file_size_bytes: int
    file_sha256: str

    status: str

    total_pages: int | None = None
    total_text_characters: int

    empty_pages: list[int | None] = Field(default_factory=list)
    image_only_pages: list[int] = Field(default_factory=list)

    total_chunks: int
    duplicate_chunks: int

    warnings: list[str] = Field(default_factory=list)

    chunks: list[DocumentChunk] = Field(default_factory=list)
