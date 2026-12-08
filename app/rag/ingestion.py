"""End-to-end PDF ingestion: extract -> chunk -> embed -> FAISS + PostgreSQL."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.models import Base, Document, DocumentChunk, DocumentStatus
from app.rag.chunking import chunk_document
from app.rag.embeddings import embed_texts
from app.rag.pdf_extraction import PdfExtractionError, extract_pdf
from app.rag.vector_store import FaissVectorStore

logger = logging.getLogger("claims.rag.ingestion")


class IngestionError(Exception):
    """Raised when a PDF cannot be fully indexed."""


@dataclass
class IngestionResult:
    document: Document
    duplicate: bool = False
    chunks_created: int = 0


def ensure_tables(db: Session) -> None:
    """Create ORM tables (including RAG tables) if they do not exist yet."""
    Base.metadata.create_all(bind=db.get_bind(), checkfirst=True)


def _document_from_extraction(extracted, stored_path: Path, uploaded_by: str) -> Document:
    metadata = extracted.metadata or {}
    return Document(
        file_name=extracted.file_name,
        stored_path=str(stored_path),
        sha256=extracted.sha256,
        file_size=extracted.file_size,
        num_pages=extracted.num_pages,
        title=metadata.get("title", ""),
        author=metadata.get("author", ""),
        subject=metadata.get("subject", ""),
        creator=metadata.get("creator", ""),
        producer=metadata.get("producer", ""),
        doc_metadata=metadata,
        status=DocumentStatus.PROCESSING.value,
        uploaded_by=uploaded_by or "",
    )


def ingest_pdf(
    db: Session,
    pdf_path: str | Path,
    *,
    original_name: str | None = None,
    uploaded_by: str = "",
) -> IngestionResult:
    """Index a single PDF, skipping files that were already indexed by hash."""
    settings = get_settings()
    path = Path(pdf_path)
    ensure_tables(db)

    try:
        extracted = extract_pdf(path, file_name=original_name or path.name)
    except PdfExtractionError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise IngestionError(f"PDF extraction failed: {exc}") from exc

    existing = db.execute(
        select(Document).where(Document.sha256 == extracted.sha256)
    ).scalar_one_or_none()
    if existing is not None:
        if existing.status == DocumentStatus.INDEXED.value:
            logger.info(
                "Skipping duplicate PDF %s (already indexed as %s)",
                extracted.file_name,
                existing.id,
            )
            return IngestionResult(existing, duplicate=True, chunks_created=0)
        # A previous attempt failed or was interrupted: replace it cleanly.
        logger.info("Replacing non-indexed document %s for %s", existing.id, extracted.file_name)
        db.delete(existing)
        db.flush()

    chunks = chunk_document(
        extracted.pages,
        chunk_size=settings.rag_chunk_size,
        chunk_overlap=settings.rag_chunk_overlap,
    )
    if not chunks:
        raise IngestionError("PDF produced no text chunks after extraction")

    document = _document_from_extraction(extracted, path, uploaded_by)
    db.add(document)
    db.commit()
    db.refresh(document)

    start_row: int | None = None
    vector_count = 0
    try:
        vectors = embed_texts([chunk.text for chunk in chunks])
        vector_count = int(vectors.shape[0])

        store = FaissVectorStore()
        start_row = store.add(vectors)

        for offset, chunk in enumerate(chunks):
            db.add(
                DocumentChunk(
                    document_id=document.id,
                    chunk_index=chunk.chunk_index,
                    page_number=chunk.page_number,
                    text=chunk.text,
                    char_start=chunk.char_start,
                    char_end=chunk.char_end,
                    faiss_row=start_row + offset,
                    embedding_model=settings.gemini_embedding_model,
                )
            )

        document.status = DocumentStatus.INDEXED.value
        document.chunk_count = len(chunks)
        document.embedding_model = settings.gemini_embedding_model
        document.error = ""
        db.commit()
        db.refresh(document)
    except Exception as exc:  # noqa: BLE001
        db.rollback()
        logger.exception("Failed to index PDF %s", extracted.file_name)
        if start_row is not None:
            logger.warning(
                "FAISS index received %d vectors (rows %d+) but DB commit failed; "
                "these rows are unreferenced and can be cleaned by a future reindex",
                vector_count,
                start_row,
            )
        failed = db.get(Document, document.id)
        if failed is not None:
            failed.status = DocumentStatus.FAILED.value
            failed.error = str(exc)[:2000]
            db.commit()
        raise IngestionError(f"Failed to index '{extracted.file_name}': {exc}") from exc

    logger.info(
        "Indexed PDF %s id=%s pages=%d chunks=%d faiss_rows=%d..%d",
        document.file_name,
        document.id,
        document.num_pages,
        document.chunk_count,
        start_row,
        (start_row or 0) + len(chunks) - 1,
    )
    return IngestionResult(document, duplicate=False, chunks_created=len(chunks))
