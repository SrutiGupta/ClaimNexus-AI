"""FAISS retrieval joined back to PostgreSQL chunk/document metadata."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.models import Document, DocumentChunk, DocumentStatus
from app.rag.embeddings import embed_query
from app.rag.vector_store import FaissVectorStore

logger = logging.getLogger("claims.rag.retrieval")


class RetrievalError(Exception):
    """Raised when a retrieval query cannot be completed."""


@dataclass
class RetrievedChunk:
    faiss_row: int
    score: float
    chunk_id: str
    document_id: str
    file_name: str
    title: str
    page_number: int
    chunk_index: int
    text: str

    def as_evidence(self) -> dict:
        """Shape a hit like the other investigation evidence items."""
        return {
            "source_type": "rag.document",
            "source_id": f"{self.file_name} p.{self.page_number}",
            "snippet": self.text,
            "document_id": self.document_id,
            "document_title": self.title,
            "file_name": self.file_name,
            "page_number": self.page_number,
            "chunk_index": self.chunk_index,
            "score": round(self.score, 4),
        }


def retrieve(
    db: Session,
    query: str,
    *,
    top_k: int | None = None,
    min_score: float | None = None,
) -> list[RetrievedChunk]:
    """Embed ``query`` and return the most similar indexed document chunks.

    Returns an empty list when no document has been indexed yet. Orphan FAISS
    rows (vectors without a matching metadata row) are skipped with a warning.
    """
    settings = get_settings()
    question = (query or "").strip()
    if not question:
        return []

    store = FaissVectorStore()
    if store.size == 0:
        return []

    query_vector = embed_query(question)
    k = max(1, int(top_k if top_k is not None else settings.rag_top_k))
    hits = store.search(query_vector, k=k)
    if not hits:
        return []

    scores = {row: score for row, score in hits}
    rows = list(scores)
    try:
        joined = db.execute(
            select(DocumentChunk, Document)
            .join(Document, DocumentChunk.document_id == Document.id)
            .where(DocumentChunk.faiss_row.in_(rows))
        ).all()
    except Exception as exc:  # noqa: BLE001 - surface a clear retrieval error
        raise RetrievalError(f"Could not load chunk metadata: {exc}") from exc

    by_row = {chunk.faiss_row: (chunk, document) for chunk, document in joined}
    threshold = settings.rag_min_score if min_score is None else min_score

    results: list[RetrievedChunk] = []
    for row, score in hits:
        pair = by_row.get(row)
        if pair is None:
            logger.warning("FAISS row %s has no document chunk metadata", row)
            continue
        chunk, document = pair
        if document.status != DocumentStatus.INDEXED.value:
            continue
        if score < threshold:
            continue
        results.append(
            RetrievedChunk(
                faiss_row=row,
                score=score,
                chunk_id=chunk.id,
                document_id=document.id,
                file_name=document.file_name,
                title=document.title or "",
                page_number=chunk.page_number,
                chunk_index=chunk.chunk_index,
                text=chunk.text,
            )
        )

    results.sort(key=lambda hit: hit.score, reverse=True)
    logger.info(
        "Retrieved %d document chunks (query=%r, top_k=%d, min_score=%.3f)",
        len(results),
        question[:120],
        k,
        threshold,
    )
    return results
