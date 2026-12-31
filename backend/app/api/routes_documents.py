import logging
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from backend.app.core.config import MAX_UPLOAD_SIZE, UPLOAD_DIR
from backend.app.core.state import AppState, get_app_state
from backend.app.schemas.api import (
    DeleteDocumentResponse,
    DocumentSummary,
    IndexDocumentsRequest,
    IndexDocumentsResponse,
)
from backend.app.services.data_processing import ingestion as ingestion_service
from backend.app.services.data_processing.extractors import DocumentExtractionError
from backend.app.services.data_processing.validators import (
    DocumentValidationError,
    FileTooLargeError,
)
from backend.app.services.vector_store import FaissVectorStore

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["Documents"])


@router.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    state: AppState = Depends(get_app_state),
):
    try:
        # Read at most the configured limit plus one byte.
        file_bytes = await file.read(MAX_UPLOAD_SIZE + 1)

        result = ingestion_service.ingest_document(
            file_bytes=file_bytes,
            original_filename=file.filename or "",
            declared_mime=file.content_type,
        )
        state.repository.save_document(result)
        return result.model_dump()

    except FileTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc))

    except DocumentValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    except DocumentExtractionError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    except Exception as exc:
        logger.exception("Unexpected error during document upload")
        raise HTTPException(
            status_code=500,
            detail="Document processing failed.",
        ) from exc

    finally:
        await file.close()


@router.get("", response_model=list[DocumentSummary])
def list_documents(state: AppState = Depends(get_app_state)):
    return state.repository.list_documents()


@router.post("/index", response_model=IndexDocumentsResponse)
def index_documents(
    payload: IndexDocumentsRequest | None = None,
    state: AppState = Depends(get_app_state),
):
    selected_ids = payload.document_ids if payload and payload.document_ids else None

    if selected_ids:
        known_docs = []
        missing_ids = []
        for doc_id in selected_ids:
            doc = state.repository.get_document(doc_id)
            if doc is None:
                missing_ids.append(doc_id)
            else:
                known_docs.append(doc)
        if missing_ids:
            raise HTTPException(
                status_code=404,
                detail=f"Unknown document ID(s): {', '.join(missing_ids)}",
            )
        target_ids = [d["document_id"] for d in known_docs]
    else:
        docs = state.repository.list_documents()
        target_ids = [d["document_id"] for d in docs]

    if not target_ids:
        raise HTTPException(
            status_code=400,
            detail="No documents are available to index.",
        )

    chunks = state.repository.get_chunks(document_ids=target_ids)
    if not chunks:
        raise HTTPException(
            status_code=400,
            detail="Selected documents contain no extractable chunks to index.",
        )

    try:
        store = FaissVectorStore(
            embedding_model=state.embedding_service.model_name,
            model_revision=state.embedding_service.model_revision,
            normalize_embeddings=state.embedding_service.normalize_embeddings,
            index_name=state.index_name,
        )
        cache_path = state.embeddings_dir / f"{state.index_name}.npz"
        manifest = store.build_from_chunks(
            chunks,
            state.embedding_service,
            cache_path=cache_path,
        )
        store.save(index_dir=state.index_dir, index_name=state.index_name)

        state.vector_store = store
        all_docs = state.repository.list_documents()
        unselected_ids = [
            d["document_id"] for d in all_docs if d["document_id"] not in set(target_ids)
        ]
        state.repository.mark_documents_indexed(target_ids, indexed=True)
        if unselected_ids:
            state.repository.mark_documents_indexed(unselected_ids, indexed=False)

        return IndexDocumentsResponse(
            index_name=state.index_name,
            indexed_documents=target_ids,
            total_chunks=len(chunks),
            num_vectors=manifest.num_vectors,
            dimension=manifest.dimension,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Unexpected error while indexing documents")
        raise HTTPException(
            status_code=500,
            detail="Document indexing failed.",
        ) from exc


@router.delete("/{document_id}", response_model=DeleteDocumentResponse)
def delete_document(
    document_id: str,
    state: AppState = Depends(get_app_state),
):
    doc = state.repository.delete_document(document_id)
    if doc is None:
        raise HTTPException(
            status_code=404,
            detail=f"Document '{document_id}' not found.",
        )

    removed_vectors = 0
    if state.vector_store is not None:
        removed_vectors = state.vector_store.delete_document(document_id)
        if removed_vectors > 0:
            state.vector_store.save(
                index_dir=state.index_dir,
                index_name=state.index_name,
            )

    # Remove stored raw upload file if present.
    storage_name = Path(doc["storage_name"]).name
    file_path = ingestion_service.UPLOAD_DIR / storage_name
    if file_path.exists():
        try:
            file_path.unlink()
        except OSError:
            logger.warning("Could not delete raw file %s", file_path)

    return DeleteDocumentResponse(
        document_id=document_id,
        deleted=True,
        removed_vectors=removed_vectors,
    )
