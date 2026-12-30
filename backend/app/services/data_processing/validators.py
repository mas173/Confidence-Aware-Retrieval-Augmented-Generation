
from pathlib import Path
import magic

from backend.app.core.config import (
    MAX_UPLOAD_SIZE,
    ALLOWED_EXTENSIONS,
    ALLOWED_MIME_TYPES
)


class DocumentValidationError(Exception):
    pass


class FileTooLargeError(DocumentValidationError):
    pass


def validate_document(
    filename: str,
    file_bytes: bytes,
    declared_mime: str | None = None
) -> dict:

    if not filename or not filename.strip():
        raise DocumentValidationError("Filename is required.")

    # Extract extension only; never trust the supplied path.
    extension = Path(filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise DocumentValidationError(
            "Only PDF and TXT files are supported."
        )

    if not file_bytes:
        raise DocumentValidationError("Uploaded file is empty.")

    if len(file_bytes) > MAX_UPLOAD_SIZE:
        raise FileTooLargeError(
            f"File exceeds the {MAX_UPLOAD_SIZE} byte upload limit."
        )

    # Validate browser-provided MIME type when available.
    if declared_mime:
        declared_mime = declared_mime.split(";")[0].strip().lower()

        if declared_mime not in {
            mime.split(";")[0].lower()
            for mime in ALLOWED_MIME_TYPES[extension]
        }:
            raise DocumentValidationError(
                "Declared MIME type does not match the extension."
            )

    # Detect actual file content.
    detected_mime = magic.from_buffer(
        file_bytes[:8192],
        mime=True
    )

    if extension == ".pdf":

        if b"%PDF-" not in file_bytes[:1024]:
            raise DocumentValidationError(
                "Invalid PDF file signature."
            )

        if detected_mime != "application/pdf":
            raise DocumentValidationError(
                "File content is not recognized as PDF."
            )

    elif extension == ".txt":

        if b"\x00" in file_bytes:
            raise DocumentValidationError(
                "TXT file contains binary null characters."
            )

        try:
            file_bytes.decode("utf-8-sig", errors="strict")
        except UnicodeDecodeError as exc:
            raise DocumentValidationError(
                "TXT files must use UTF-8 encoding."
            ) from exc

        if detected_mime not in {
            "text/plain",
            "application/octet-stream"
        }:
            raise DocumentValidationError(
                "File content is not recognized as plain text."
            )

    return {
        "extension": extension,
        "detected_mime": detected_mime,
        "size_bytes": len(file_bytes)
    }
