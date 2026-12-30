
import uuid
import hashlib
from pathlib import Path

from backend.app.core.config import (
    UPLOAD_DIR,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    CHUNKER_VERSION
)

from backend.app.services.data_processing.validators import (
    validate_document
)

from backend.app.services.data_processing.extractors import (
    extract_pdf,
    extract_txt
)

from backend.app.services.data_processing.normalizer import clean_text

from backend.app.services.data_processing.chunking import make_chunks

from backend.app.services.data_processing.deduplication import (
    mark_duplicate_chunks
)

from backend.app.schemas.document import (
    DocumentProcessingReport
)


def ingest_document(
    file_bytes: bytes,
    original_filename: str,
    declared_mime: str | None = None
) -> DocumentProcessingReport:

    # STEP 1: Validate uploaded file.
    validation = validate_document(
        filename=original_filename,
        file_bytes=file_bytes,
        declared_mime=declared_mime
    )

    extension = validation["extension"]

    # STEP 2: Generate internal document ID.
    document_id = str(uuid.uuid4())

    storage_name = f"{document_id}{extension}"

    storage_path = UPLOAD_DIR / storage_name

    # STEP 3: Extract document content.
    if extension == ".pdf":
        pages = extract_pdf(file_bytes)
    else:
        pages = extract_txt(file_bytes)

    # STEP 4: Normalize text.
    extracted_pages = []
    empty_pages = []
    image_only_pages = []

    for page in pages:

        cleaned_text = clean_text(page["text"])

        if not cleaned_text:
            empty_pages.append(page["page_number"])

            if page.get("has_images"):
                image_only_pages.append(
                    page["page_number"]
                )

        extracted_pages.append({
            "page_number": page["page_number"],
            "text": cleaned_text
        })

    total_text_characters = sum(
        len(page["text"])
        for page in extracted_pages
    )

    # STEP 5: Create chunks with metadata.
    chunks = []

    for page in extracted_pages:

        page_chunks = make_chunks(page["text"])

        for index, chunk in enumerate(page_chunks):

            chunk_id = str(uuid.uuid4())

            chunks.append({
                "chunk_id": chunk_id,
                "document_id": document_id,
                "document_name": Path(
                    original_filename
                ).name,
                "page_number": page["page_number"],
                "start_offset": chunk["start"],
                "end_offset": chunk["end"],
                "text": chunk["text"],
                "chunker_version": CHUNKER_VERSION,
                "chunk_size": CHUNK_SIZE,
                "chunk_overlap": CHUNK_OVERLAP
            })

    # STEP 6: Detect exact duplicate chunks.
    chunks = mark_duplicate_chunks(chunks)

    # STEP 7: Determine processing status.
    warnings = []

    if total_text_characters == 0:

        status = "warning_no_extractable_text"

        warnings.append(
            "No extractable text was found. "
            "The PDF may be scanned or image-only."
        )

    elif image_only_pages:

        status = "warning_partial_text"

        warnings.append(
            "Some pages contain images without extractable text. "
            "OCR is not currently supported."
        )

    else:

        status = "processed"

    # STEP 8: Save the original file safely.
    try:

        with storage_path.open("xb") as file:
            file.write(file_bytes)

    except OSError as exc:

        raise RuntimeError(
            f"Could not store uploaded document: {exc}"
        ) from exc

    # STEP 9: Add hashes and duplicate metadata.
    file_hash = hashlib.sha256(file_bytes).hexdigest()

    # STEP 10: Build processing report.
    report = DocumentProcessingReport(
        document_id=document_id,
        original_filename=Path(original_filename).name,
        storage_name=storage_name,
        file_type=extension.lstrip("."),
        file_size_bytes=validation["size_bytes"],
        file_sha256=file_hash,
        status=status,
        total_pages=(
            len(pages) if extension == ".pdf" else None
        ),
        total_text_characters=total_text_characters,
        empty_pages=empty_pages,
        image_only_pages=image_only_pages,
        total_chunks=len(chunks),
        duplicate_chunks=sum(
            1 for chunk in chunks
            if chunk["is_duplicate"]
        ),
        warnings=warnings,
        chunks=chunks
    )

    return report
