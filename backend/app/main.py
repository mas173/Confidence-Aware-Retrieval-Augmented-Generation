
from fastapi import FastAPI

from backend.app.api.routes_documents import (
    router as documents_router
)

app = FastAPI(
    title="Confidence-Aware RAG API",
    description="Document ingestion and RAG research backend",
    version="1.0.0"
)

app.include_router(documents_router, prefix="/api")


@app.get("/")
def root():
    return {
        "message": "Confidence-Aware RAG API is running"
    }


@app.get("/health")
@app.get("/api/health")
def health():
    return {
        "status": "healthy"
    }
