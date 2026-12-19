"""
Text chunking — splitting extracted pages into retrievable passages.

The chunker tries to break on paragraph boundaries rather than mid-sentence,
which keeps each chunk self-contained and easier for the retriever to score.
Chunks get a deterministic SHA-256 ID so re-ingesting the same document always
produces the same chunk IDs (useful for detecting what has actually changed).

Author: Ravikumarburagapu
"""

import hashlib
import re

from app.models import Chunk, PageText, SourceMetadata


def _split_paragraphs(text: str) -> list[str]:
    """Split on blank lines, keeping Markdown headings and table rows intact."""
    return [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]


def chunk_pages(
    metadata: SourceMetadata,
    pages: list[PageText],
    chunk_size: int = 900,
    overlap: int = 120,
) -> list[Chunk]:
    """Split a list of pages into overlapping text chunks.

    chunk_size: target character length for each chunk
    overlap: how many characters of the previous chunk to repeat at the start
             of the next one (preserves context across chunk boundaries)

    Returns an empty list if all pages are empty.
    """
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("chunk_size must be > overlap >= 0.")

    chunks: list[Chunk] = []

    for page in pages:
        if not page.text.strip():
            continue

        # Re-join so we always have canonical double-newline paragraph separators
        text = "\n\n".join(_split_paragraphs(page.text))
        page_chunks: list[str] = []

        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))

            # Prefer to break at a paragraph boundary inside the target window
            if end < len(text):
                boundary = text.rfind("\n\n", start + chunk_size // 2, end)
                if boundary > start:
                    end = boundary

            content = text[start:end].strip()
            if content:
                page_chunks.append(content)

            if end >= len(text):
                break
            start = max(start + 1, end - overlap)

        for idx, content in enumerate(page_chunks):
            # Build a stable chunk ID from source, page, position, and content
            identity = f"{metadata.source_id}:{page.page_number}:{idx}:{content}"
            chunk_id = hashlib.sha256(identity.encode()).hexdigest()

            chunks.append(Chunk(
                chunk_id=chunk_id,
                text=content,
                metadata=metadata,
                page_number=page.page_number,
                chunk_index=idx,
            ))

    return chunks
