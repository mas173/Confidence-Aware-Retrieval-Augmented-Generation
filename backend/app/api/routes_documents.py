
from fastapi import (
    APIRouter,
    UploadFile,
    File,
    HTTPException
)

from backend.app.core.config import MAX_UPLOAD_SIZE

from backend.app.services.data_processing.ingestion import (
    ingest_document
)

from backend.app.services.data_processing.validators import (
    DocumentValidationError,
    FileTooLargeError
)

from backend.app.services.data_processing.extractors import (
    DocumentExtractionError
)


router = APIRouter(
    prefix="/documents",
    tags=["Documents"]
)


@router.post("/upload")
async def upload_document(
    file: UploadFile = File(...)
):

    try:

        # Read at most the configured limit plus one byte.
        file_bytes = await file.read(
            MAX_UPLOAD_SIZE + 1
        )

        result = ingest_document(
            file_bytes=file_bytes,
            original_filename=file.filename or "",
            declared_mime=file.content_type
        )

        return result.model_dump()

    except FileTooLargeError as exc:

        raise HTTPException(
            status_code=413,
            detail=str(exc)
        )

    except DocumentValidationError as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc)
        )

    except DocumentExtractionError as exc:

        raise HTTPException(
            status_code=422,
            detail=str(exc)
        )

    except Exception as exc:

        raise HTTPException(
            status_code=500,
            detail="Document processing failed."
        ) from exc

    finally:

        await file.close()
