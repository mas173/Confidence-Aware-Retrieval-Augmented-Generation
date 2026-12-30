
import pymupdf
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app

import backend.app.services.data_processing.ingestion as ingestion

from backend.app.services.data_processing.ingestion import ingest_document

from backend.app.services.data_processing.validators import (
    validate_document,
    DocumentValidationError
)

from backend.app.services.data_processing.normalizer import clean_text

from backend.app.services.data_processing.chunking import make_chunks

from backend.app.services.data_processing.deduplication import (
    mark_duplicate_chunks
)


@pytest.fixture
def upload_directory(tmp_path, monkeypatch):

    monkeypatch.setattr(
        ingestion,
        "UPLOAD_DIR",
        tmp_path
    )

    return tmp_path


def create_pdf():

    doc = pymupdf.open()

    page = doc.new_page()

    page.insert_text(
        (50, 50),
        "Artificial Intelligence is an important field."
    )

    page2 = doc.new_page()

    page2.insert_text(
        (50, 50),
        "Machine Learning is a branch of Artificial Intelligence."
    )

    content = doc.tobytes()

    doc.close()

    return content


def test_text_normalization():

    text = "Hello   World\r\n\r\n\r\nPython"

    result = clean_text(text)

    assert result == "Hello World\n\nPython"


def test_chunking():

    text = (
        "Artificial Intelligence is important. "
        * 100
    )

    chunks = make_chunks(
        text,
        max_chars=300,
        overlap=50
    )

    assert len(chunks) > 1

    for chunk in chunks:

        assert chunk["text"].strip()

        assert len(chunk["text"]) <= 300

        assert chunk["end"] > chunk["start"]


def test_valid_txt_ingestion(upload_directory):

    content = (
        "Artificial Intelligence is important.\n\n"
        "Machine Learning is a part of AI."
    )

    result = ingest_document(
        file_bytes=content.encode("utf-8"),
        original_filename="sample.txt",
        declared_mime="text/plain"
    )

    assert result.status == "processed"

    assert result.total_chunks > 0

    assert result.total_pages is None

    assert result.chunks[0].page_number is None

    assert result.chunks[0].document_id == result.document_id

    assert (upload_directory / result.storage_name).exists()


def test_valid_pdf_ingestion(upload_directory):

    result = ingest_document(
        file_bytes=create_pdf(),
        original_filename="sample.pdf",
        declared_mime="application/pdf"
    )

    assert result.status == "processed"

    assert result.total_pages == 2

    assert result.total_chunks > 0

    assert result.chunks[0].page_number in {1, 2}

    assert result.chunks[0].document_id == result.document_id


def test_invalid_extension():

    with pytest.raises(DocumentValidationError):

        validate_document(
            "malware.exe",
            b"some content",
            "application/octet-stream"
        )


def test_empty_upload():

    with pytest.raises(DocumentValidationError):

        validate_document(
            "empty.txt",
            b"",
            "text/plain"
        )


def test_fake_pdf():

    with pytest.raises(DocumentValidationError):

        validate_document(
            "fake.pdf",
            b"This is not a PDF",
            "application/pdf"
        )


def test_corrupt_pdf(upload_directory):

    corrupt_pdf = (
        b"%PDF-1.7\n"
        b"This is not a valid PDF document."
    )

    with pytest.raises(Exception):

        ingest_document(
            file_bytes=corrupt_pdf,
            original_filename="corrupt.pdf",
            declared_mime="application/pdf"
        )

    # A corrupt document should not be stored.
    assert list(upload_directory.iterdir()) == []


def test_duplicate_detection():

    chunks = [
        {
            "chunk_id": "chunk_1",
            "text": "Same content"
        },
        {
            "chunk_id": "chunk_2",
            "text": "Same content"
        },
        {
            "chunk_id": "chunk_3",
            "text": "Different content"
        }
    ]

    result = mark_duplicate_chunks(chunks)

    assert result[0]["is_duplicate"] is False

    assert result[1]["is_duplicate"] is True

    assert (
        result[1]["canonical_chunk_id"] == "chunk_1"
    )

    assert result[2]["is_duplicate"] is False


def test_mismatched_mime():

    with pytest.raises(DocumentValidationError):

        validate_document(
            "sample.pdf",
            create_pdf(),
            "text/plain"
        )


def test_oversized_upload(monkeypatch):

    import backend.app.services.data_processing.validators as validators

    monkeypatch.setattr(
        validators,
        "MAX_UPLOAD_SIZE",
        10
    )

    with pytest.raises(DocumentValidationError):

        validate_document(
            "sample.txt",
            b"A" * 100,
            "text/plain"
        )


def test_chunking_respects_max_chars_with_overlap():

    text = ("word " * 50).strip() + "\n\n" + ("other " * 45).strip()

    chunks = make_chunks(
        text,
        max_chars=300,
        overlap=50
    )

    assert len(chunks) >= 2

    for chunk in chunks:
        assert len(chunk["text"]) <= 300


def test_api_health_endpoint():

    client = TestClient(app)

    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_api_upload_valid_and_error_codes(upload_directory, monkeypatch):

    import backend.app.services.data_processing.validators as validators

    client = TestClient(app)

    ok = client.post(
        "/api/documents/upload",
        files={"file": ("notes.txt", b"Hello RAG world.", "text/plain")}
    )
    assert ok.status_code == 200
    assert ok.json()["status"] == "processed"

    bad_ext = client.post(
        "/api/documents/upload",
        files={"file": ("bad.exe", b"abc", "application/octet-stream")}
    )
    assert bad_ext.status_code == 400

    corrupt = client.post(
        "/api/documents/upload",
        files={"file": ("corrupt.pdf", b"%PDF-1.7\ngarbage", "application/pdf")}
    )
    assert corrupt.status_code == 422

    monkeypatch.setattr(validators, "MAX_UPLOAD_SIZE", 10)
    too_large = client.post(
        "/api/documents/upload",
        files={"file": ("big.txt", b"A" * 50, "text/plain")}
    )
    assert too_large.status_code == 413
