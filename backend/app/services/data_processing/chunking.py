
import re

from backend.app.core.config import (
    CHUNK_SIZE,
    CHUNK_OVERLAP
)


def make_chunks(
    text: str,
    max_chars: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP
) -> list[dict]:

    if max_chars <= 0:
        raise ValueError("Chunk size must be positive.")

    if overlap < 0 or overlap >= max_chars:
        raise ValueError(
            "Overlap must be non-negative and smaller than chunk size."
        )

    text = text.strip()

    if not text:
        return []

    # Preserve positions in the normalized text.
    paragraphs = list(re.finditer(r"\S(?:.*?\S)?(?=\n\s*\n|\Z)", text, re.S))

    units = []

    for paragraph_match in paragraphs:

        paragraph = paragraph_match.group()
        paragraph_start = paragraph_match.start()

        if len(paragraph) <= max_chars:
            units.append((paragraph, paragraph_start))
            continue

        # Split long paragraphs into sentences.
        sentences = list(
            re.finditer(r"\S.*?(?:[.!?](?=\s|$)|$)", paragraph, re.S)
        )

        for sentence_match in sentences:

            sentence = sentence_match.group().strip()

            if sentence:
                sentence_start = (
                    paragraph_start + sentence_match.start()
                )
                units.append((sentence, sentence_start))

    chunks = []
    current_text = ""
    current_start = 0

    def add_chunk(content, start):
        content = content.strip()

        if content:
            chunks.append({
                "text": content,
                "start": start,
                "end": start + len(content)
            })

    for unit, unit_start in units:

        if len(unit) > max_chars:

            if current_text:
                add_chunk(current_text, current_start)
                current_text = ""

            # Forced split for oversized sentences.
            step = max_chars - overlap

            for position in range(0, len(unit), step):

                piece = unit[position:position + max_chars]

                if piece.strip():
                    add_chunk(piece, unit_start + position)

            continue

        separator = "\n\n" if current_text else ""

        if len(current_text) + len(separator) + len(unit) <= max_chars:

            if not current_text:
                current_start = unit_start

            current_text += separator + unit

        else:

            add_chunk(current_text, current_start)

            # Preserve the end of the previous chunk without exceeding max_chars.
            if overlap:
                available = max_chars - len("\n\n") - len(unit)
                overlap_text = (
                    current_text[-min(overlap, available):].lstrip()
                    if available > 0 else ""
                )
            else:
                overlap_text = ""

            if overlap_text:
                current_text = overlap_text + "\n\n" + unit
                current_start = max(
                    0,
                    unit_start - len(overlap_text)
                )
            else:
                current_text = unit
                current_start = unit_start

    if current_text:
        add_chunk(current_text, current_start)

    return chunks
