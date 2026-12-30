
from pydantic import BaseModel, Field
from typing import Literal


class QuestionRecord(BaseModel):
    example_id: str = Field(min_length=1)
    dataset: Literal["squad_v2", "nq_open"]
    split: Literal["train", "validation", "test"]
    question: str = Field(min_length=1)
    context: str | None = None
    answers: list[str] = Field(default_factory=list)
    is_answerable: bool
    evidence_ids: list[str] = Field(default_factory=list)
    source_metadata: dict = Field(default_factory=dict)
