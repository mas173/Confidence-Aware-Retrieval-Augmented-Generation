
import pymupdf


class DocumentExtractionError(Exception):
    pass


def extract_pdf(file_bytes: bytes) -> list[dict]:
    pages = []

    try:
        with pymupdf.open(
            stream=file_bytes,
            filetype="pdf"
        ) as doc:

            if doc.needs_pass:
                raise DocumentExtractionError(
                    "Password-protected PDFs are not supported."
                )

            if len(doc) == 0:
                raise DocumentExtractionError(
                    "PDF contains no pages."
                )

            for page_number, page in enumerate(doc, start=1):

                text = page.get_text("text") or ""

                pages.append({
                    "page_number": page_number,
                    "text": text,
                    "has_images": bool(page.get_images(full=True))
                })

    except DocumentExtractionError:
        raise

    except Exception as exc:
        raise DocumentExtractionError(
            f"PDF extraction failed: {str(exc)}"
        ) from exc

    return pages


def extract_txt(file_bytes: bytes) -> list[dict]:

    try:
        text = file_bytes.decode(
            "utf-8-sig",
            errors="strict"
        )

    except UnicodeDecodeError as exc:
        raise DocumentExtractionError(
            "Unable to decode TXT file using UTF-8."
        ) from exc

    return [{
        "page_number": None,
        "text": text,
        "has_images": False
    }]
