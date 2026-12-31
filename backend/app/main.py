from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.routes_documents import router as documents_router
from backend.app.api.routes_experiments import router as experiments_router
from backend.app.api.routes_query import router as query_router
from backend.app.core.config import CORS_ORIGINS
from backend.app.core.logging_config import configure_logging
from backend.app.core.state import AppState


def create_app(state: AppState | None = None) -> FastAPI:
    """Create and configure the FastAPI application with reusable services."""
    configure_logging()

    application = FastAPI(
        title="Confidence-Aware RAG API",
        description="Document ingestion, adaptive retrieval, and RAG research backend",
        version="1.0.0",
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.state.rag = state or AppState()

    application.include_router(documents_router, prefix="/api")
    application.include_router(query_router, prefix="/api")
    application.include_router(experiments_router, prefix="/api")

    @application.get("/")
    def root():
        return {"message": "Confidence-Aware RAG API is running"}

    @application.get("/health")
    @application.get("/api/health")
    def health():
        return {"status": "healthy"}

    return application


app = create_app()
