"""Tests for the RAG document ingestion pipeline.

Embeddings are stubbed so the suite is deterministic and makes no network
calls; a separate manual check exercises the live Gemini embedding API.
"""

from __future__ import annotations

import shutil

import numpy as np
import pytest
import pymupdf
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import get_settings
from app.models import Base, DocumentChunk, DocumentStatus
from app.rag.chunking import chunk_document
from app.rag.pdf_extraction import PdfPage, extract_pdf
from app.rag.vector_store import FaissVectorStore


def _make_pdf(path, page_texts):
    document = pymupdf.open()
    for text in page_texts:
        page = document.new_page()
        page.insert_text((72, 72), text, fontsize=9)
    document.set_metadata({"title": "Test Claim", "author": "QA Team", "subject": "Unit test"})
    document.save(str(path))
    document.close()
    return path


def _fake_embed(texts, **_kwargs):
    vectors = []
    for text in texts:
        seed = sum(text.encode("utf-8")) % 97 + 1
        vectors.append([float((seed + index) % 13 + 1) for index in range(8)])
    return np.asarray(vectors, dtype="float32")


@pytest.fixture
def db_session():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        future=True,
    )
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, autoflush=False, future=True)
    session = session_factory()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


@pytest.fixture
def rag_settings(tmp_path):
    settings = get_settings()
    original = (
        settings.rag_faiss_dir,
        settings.rag_upload_dir,
        settings.rag_chunk_size,
        settings.rag_chunk_overlap,
    )
    settings.rag_faiss_dir = str(tmp_path / "faiss")
    settings.rag_upload_dir = str(tmp_path / "uploads")
    settings.rag_chunk_size = 240
    settings.rag_chunk_overlap = 40
    try:
        yield settings
    finally:
        (
            settings.rag_faiss_dir,
            settings.rag_upload_dir,
            settings.rag_chunk_size,
            settings.rag_chunk_overlap,
        ) = original


def test_chunk_document_respects_pages_and_size():
    pages = [
        PdfPage(page_number=1, text="The vehicle was damaged in a collision. " * 40),
        PdfPage(page_number=2, text="The policy covers accidental damage. " * 30),
    ]
    chunks = chunk_document(pages, chunk_size=200, chunk_overlap=40)
    assert chunks
    assert {chunk.page_number for chunk in chunks} == {1, 2}
    assert all(len(chunk.text) <= 200 for chunk in chunks)
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))


def test_chunk_document_rejects_bad_overlap():
    with pytest.raises(ValueError):
        chunk_document([PdfPage(1, "text")], chunk_size=100, chunk_overlap=100)


def test_extract_pdf_preserves_pages_and_metadata(tmp_path):
    pdf = _make_pdf(
        tmp_path / "sample.pdf",
        ["Page one claim narrative.", "Page two policy information."],
    )
    extracted = extract_pdf(pdf)
    assert extracted.num_pages == 2
    assert [page.page_number for page in extracted.pages] == [1, 2]
    assert "Page one" in extracted.pages[0].text
    assert "Page two" in extracted.pages[1].text
    assert extracted.metadata.get("title") == "Test Claim"
    assert len(extracted.sha256) == 64


def test_vector_store_add_and_search(rag_settings):
    store = FaissVectorStore()
    store.reset()
    start = store.add(np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype="float32"))
    assert start == 0
    assert store.size == 2
    hits = store.search(np.array([0.9, 0.1, 0.0, 0.0], dtype="float32"), k=2)
    assert hits[0][0] == 0
    assert hits[0][1] > hits[1][1]


def test_ingest_pdf_end_to_end(db_session, rag_settings, tmp_path, monkeypatch):
    monkeypatch.setattr("app.rag.ingestion.embed_texts", _fake_embed)
    from app.rag.ingestion import ingest_pdf

    pdf = _make_pdf(
        tmp_path / "claim.pdf",
        ["Auto insurance claim narrative. " * 30, "Policy and coverage details. " * 20],
    )
    result = ingest_pdf(db_session, pdf, original_name="claim.pdf", uploaded_by="qa")

    document = result.document
    assert result.duplicate is False
    assert document.status == DocumentStatus.INDEXED.value
    assert document.num_pages == 2
    assert document.chunk_count > 0
    assert document.embedding_model

    chunks = (
        db_session.execute(
            select(DocumentChunk).where(DocumentChunk.document_id == document.id)
        )
        .scalars()
        .all()
    )
    assert len(chunks) == document.chunk_count
    assert {chunk.page_number for chunk in chunks} == {1, 2}
    rows = sorted(chunk.faiss_row for chunk in chunks)
    assert rows == list(range(rows[0], rows[0] + len(rows)))
    assert FaissVectorStore().size == document.chunk_count

    duplicate = ingest_pdf(db_session, pdf, original_name="claim.pdf")
    assert duplicate.duplicate is True
    assert duplicate.document.id == document.id
    assert FaissVectorStore().size == document.chunk_count


def test_multiple_documents_and_hash_dedupe(db_session, rag_settings, tmp_path, monkeypatch):
    monkeypatch.setattr("app.rag.ingestion.embed_texts", _fake_embed)
    from app.rag.ingestion import ingest_pdf

    first = _make_pdf(tmp_path / "first.pdf", ["First document text. " * 30])
    second = _make_pdf(tmp_path / "second.pdf", ["Second document text. " * 30])

    first_result = ingest_pdf(db_session, first, original_name="first.pdf")
    second_result = ingest_pdf(db_session, second, original_name="second.pdf")
    assert first_result.document.id != second_result.document.id

    total_chunks = first_result.document.chunk_count + second_result.document.chunk_count
    assert FaissVectorStore().size == total_chunks

    copy_path = tmp_path / "first-copy.pdf"
    shutil.copyfile(first, copy_path)
    duplicate = ingest_pdf(db_session, copy_path, original_name="first-copy.pdf")
    assert duplicate.duplicate is True
    assert duplicate.document.id == first_result.document.id
    assert FaissVectorStore().size == total_chunks


def test_documents_upload_endpoint(db_session, rag_settings, tmp_path, monkeypatch):
    monkeypatch.setattr("app.rag.ingestion.embed_texts", _fake_embed)
    from fastapi.testclient import TestClient

    from app.db import get_db
    from app.main import app

    def _override_db():
        yield db_session

    app.dependency_overrides[get_db] = _override_db
    try:
        client = TestClient(app)
        pdf = _make_pdf(tmp_path / "upload.pdf", ["Claim narrative text. " * 25])
        payload = pdf.read_bytes()

        response = client.post(
            "/documents/upload",
            files={"file": ("upload.pdf", payload, "application/pdf")},
            data={"uploaded_by": "qa"},
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["duplicate"] is False
        assert body["document"]["status"] == "indexed"
        assert body["chunks_created"] >= 1
        document_id = body["document"]["id"]

        duplicate = client.post(
            "/documents/upload",
            files={"file": ("upload.pdf", payload, "application/pdf")},
        )
        assert duplicate.status_code == 200
        assert duplicate.json()["duplicate"] is True

        listing = client.get("/documents")
        assert listing.status_code == 200
        assert listing.json()["count"] >= 1

        chunks = client.get(f"/documents/{document_id}/chunks")
        assert chunks.status_code == 200
        assert chunks.json()["count"] >= 1

        status = client.get("/documents/status")
        assert status.status_code == 200
        assert status.json()["documents"] >= 1

        rejected = client.post(
            "/documents/upload",
            files={"file": ("notes.txt", b"not a pdf", "text/plain")},
        )
        assert rejected.status_code == 400
    finally:
        app.dependency_overrides.clear()
