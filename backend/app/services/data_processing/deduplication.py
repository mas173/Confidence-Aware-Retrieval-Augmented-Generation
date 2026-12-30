
import hashlib


def calculate_chunk_hash(text: str) -> str:

    return hashlib.sha256(
        text.strip().encode("utf-8")
    ).hexdigest()


def mark_duplicate_chunks(chunks: list[dict]) -> list[dict]:

    seen = {}

    for chunk in chunks:

        content_hash = calculate_chunk_hash(
            chunk["text"]
        )

        chunk["content_hash"] = content_hash

        if content_hash in seen:

            chunk["is_duplicate"] = True

            chunk["canonical_chunk_id"] = (
                seen[content_hash]
            )

        else:

            chunk["is_duplicate"] = False

            chunk["canonical_chunk_id"] = (
                chunk["chunk_id"]
            )

            seen[content_hash] = chunk["chunk_id"]

    return chunks
