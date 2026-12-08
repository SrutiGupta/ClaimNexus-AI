"""Page-aware, sentence-boundary text chunking for RAG.

Chunks never span page boundaries so every chunk keeps a single, exact
``page_number`` for citations. Long paragraphs/sentences are hard-split as a
fallback, and adjacent chunks share a configurable character overlap.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.rag.pdf_extraction import PdfPage


@dataclass
class TextChunk:
    chunk_index: int
    page_number: int
    text: str
    char_start: int
    char_end: int


# Split on sentence terminators and paragraph breaks while keeping the text.
_SEGMENT_RE = re.compile(r"[^.!?\n]+[.!?]?[ \t]*|\n+")
_WHITESPACE_RE = re.compile(r"[ \t]+")


def _normalize(text: str) -> str:
    text = text.replace("\x00", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _WHITESPACE_RE.sub(" ", text)
    # Collapse 3+ newlines into a paragraph break.
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _segments(text: str) -> list[str]:
    return [segment for segment in _SEGMENT_RE.findall(text) if segment.strip()]


def _split_oversized(segment: str, chunk_size: int, overlap: int) -> list[str]:
    step = max(1, chunk_size - overlap)
    return [segment[i : i + chunk_size] for i in range(0, len(segment), step)]


def chunk_page(
    page: PdfPage,
    *,
    chunk_size: int,
    chunk_overlap: int,
    start_index: int = 0,
) -> list[TextChunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be non-negative")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    text = _normalize(page.text)
    if not text:
        return []

    expanded: list[str] = []
    for segment in _segments(text):
        if len(segment) <= chunk_size:
            expanded.append(segment)
        else:
            expanded.extend(_split_oversized(segment, chunk_size, chunk_overlap))

    packed: list[str] = []
    current: list[str] = []
    current_len = 0

    for segment in expanded:
        if current and current_len + len(segment) > chunk_size:
            packed.append("".join(current).strip())
            # Build overlap from the trailing segments of the finished chunk,
            # keeping room for the segment that starts the next chunk so the
            # resulting chunk never exceeds chunk_size.
            max_tail = max(0, chunk_size - len(segment))
            tail_budget = min(chunk_overlap, max_tail)
            tail: list[str] = []
            tail_len = 0
            for previous in reversed(current):
                if tail_len + len(previous) > tail_budget:
                    break
                tail.insert(0, previous)
                tail_len += len(previous)
            current = list(tail)
            current_len = tail_len
        current.append(segment)
        current_len += len(segment)

    if current:
        final = "".join(current).strip()
        if final:
            packed.append(final)

    chunks: list[TextChunk] = []
    cursor = 0
    seen: set[str] = set()
    for raw_chunk in packed:
        chunk_text = raw_chunk.strip()
        if not chunk_text or chunk_text in seen:
            continue
        seen.add(chunk_text)
        found = text.find(chunk_text, cursor)
        if found < 0:
            found = text.find(chunk_text)
        if found < 0:
            found = cursor
        chunks.append(
            TextChunk(
                chunk_index=start_index + len(chunks),
                page_number=page.page_number,
                text=chunk_text,
                char_start=found,
                char_end=found + len(chunk_text),
            )
        )
        cursor = found + 1
    return chunks


def chunk_document(
    pages: list[PdfPage],
    *,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[TextChunk]:
    """Chunk every page, keeping a single continuous chunk index."""
    all_chunks: list[TextChunk] = []
    for page in pages:
        page_chunks = chunk_page(
            page,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            start_index=len(all_chunks),
        )
        all_chunks.extend(page_chunks)
    return all_chunks
