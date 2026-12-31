from abc import ABC, abstractmethod

from backend.app.schemas.query import QueryResult
from backend.app.services.generation import Generator
from backend.app.services.retrieval import SemanticRetriever


class RetrievalStrategy(ABC):
    """Shared interface implemented by E1, E2, and E3 RAG strategies."""

    name: str = "base"

    @abstractmethod
    def run(
        self,
        question: str,
        retriever: SemanticRetriever,
        generator: Generator,
    ) -> QueryResult:
        raise NotImplementedError
