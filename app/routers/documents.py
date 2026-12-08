from __future__ import annotations

import logging
import re
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db import get_db
from app.models import Document, DocumentChunk
from app.rag.ingestion import IngestionError, ensure_tables, ingest_pdf
from app.rag.pdf_extraction import PdfExtractionError, is_pdf_file
from app.rag.vector_store import FaissVectorStore

logger = logging.getLogger("claims.rag.documents")

router = APIRouter(prefix="/documents", tags=["documents"])

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_filename(name: str) -> str:
    base = Path(name).name
    cleaned = _SAFE_NAME_RE.sub("_", base).strip("._")
    return cleaned[:160] or "document.pdf"


def _serialize(document: Document) -> dict:
    return {
        "id": document.id,
        "file_name": document.file_name,
        "status": document.status,
        "sha256": document.sha256,
        "file_size": document.file_size,
        "num_pages": document.num_pages,
        "chunk_count": document.chunk_count,
        "embedding_model": document.embedding_model,
        "title": document.title,
        "author": document.author,
        "subject": document.subject,
        "creator": document.creator,
        "producer": document.producer,
        "metadata": document.doc_metadata or {},
        "uploaded_by": document.uploaded_by,
        "error": document.error,
        "created_at": document.created_at,
        "updated_at": document.updated_at,
    }


@router.get("/status")
def rag_status(db: Session = Depends(get_db)):
    ensure_tables(db)
    document_count = db.execute(select(func.count(Document.id))).scalar_one()
    chunk_count = db.execute(select(func.count(DocumentChunk.id))).scalar_one()
    settings = get_settings()
    return {
        "documents": int(document_count),
        "chunks": int(chunk_count),
        "embedding_model": settings.gemini_embedding_model,
        "embedding_dim": settings.gemini_embedding_dim,
        "chunk_size": settings.rag_chunk_size,
        "chunk_overlap": settings.rag_chunk_overlap,
        "vector_index": FaissVectorStore().stats(),
    }


@router.get("")
def list_documents(db: Session = Depends(get_db)):
    ensure_tables(db)
    documents = (
        db.execute(select(Document).order_by(Document.created_at.desc()))
        .scalars()
        .all()
    )
    return {"count": len(documents), "items": [_serialize(document) for document in documents]}


@router.get("/{document_id}")
def get_document(document_id: str, db: Session = Depends(get_db)):
    ensure_tables(db)
    document = db.get(Document, document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")
    return _serialize(document)


@router.get("/{document_id}/chunks")
def get_document_chunks(
    document_id: str,
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
):
    ensure_tables(db)
    document = db.get(Document, document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")
    rows = (
        db.execute(
            select(DocumentChunk)
            .where(DocumentChunk.document_id == document_id)
            .order_by(DocumentChunk.chunk_index)
            .offset(offset)
            .limit(limit)
        )
        .scalars()
        .all()
    )
    return {
        "document_id": document_id,
        "file_name": document.file_name,
        "count": len(rows),
        "items": [
            {
                "id": row.id,
                "chunk_index": row.chunk_index,
                "page_number": row.page_number,
                "char_start": row.char_start,
                "char_end": row.char_end,
                "faiss_row": row.faiss_row,
                "embedding_model": row.embedding_model,
                "text": row.text,
            }
            for row in rows
        ],
    }


@router.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    uploaded_by: str = Form(""),
    db: Session = Depends(get_db),
):
    settings = get_settings()
    if not file.filename:
        raise HTTPException(status_code=400, detail="A PDF file is required")
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are supported")

    upload_dir = Path(settings.rag_upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    safe_name = _safe_filename(file.filename)
    stored_path = upload_dir / f"{uuid.uuid4().hex}_{safe_name}"
    max_bytes = max(1, settings.rag_max_upload_mb) * 1024 * 1024

    size = 0
    try:
        with stored_path.open("wb") as handle:
            while True:
                block = await file.read(1024 * 1024)
                if not block:
                    break
                size += len(block)
                if size > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"PDF exceeds the {settings.rag_max_upload_mb} MB upload limit",
                    )
                handle.write(block)
    except HTTPException:
        stored_path.unlink(missing_ok=True)
        raise
    except Exception as exc:  # noqa: BLE001
        stored_path.unlink(missing_ok=True)
        logger.exception("Failed to save uploaded PDF")
        raise HTTPException(status_code=400, detail=f"Could not save upload: {exc}") from exc
    finally:
        await file.close()

    if size == 0:
        stored_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    if not is_pdf_file(stored_path):
        stored_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid PDF")

    try:
        result = ingest_pdf(
            db,
            stored_path,
            original_name=safe_name,
            uploaded_by=uploaded_by or "api",
        )
    except PdfExtractionError as exc:
        logger.warning("PDF extraction rejected for %s: %s", safe_name, exc)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except IngestionError as exc:
        logger.error("PDF ingestion failed for %s: %s", safe_name, exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    if result.duplicate:
        # Content already indexed; the existing file on disk is authoritative.
        stored_path.unlink(missing_ok=True)

    return {
        "duplicate": result.duplicate,
        "chunks_created": result.chunks_created,
        "document": _serialize(result.document),
    }
