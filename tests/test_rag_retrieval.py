"""Offline tests for FAISS retrieval and investigation RAG integration.

Embeddings and the LLM are stubbed so no network calls are made.
"""

from __future__ import annotations

import numpy as np
import pymupdf
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import get_settings
from app.models import Base
from app.rag.vector_store import FaissVectorStore

KEYWORDS = ("repair", "policy", "collision", "theft", "injury", "flood")


def _vector(text: str) -> np.ndarray:
    lowered = text.lower()
    vector = np.zeros(len(KEYWORDS) + 1, dtype="float32")
    for index, keyword in enumerate(KEYWORDS):
        if keyword in lowered:
            vector[index] = 1.0
    if not vector.any():
        vector[-1] = 1.0
    return vector


def _fake_embed(texts, **_kwargs):
    return np.vstack([_vector(text) for text in texts]).astype("float32")


def _make_pdf(path, page_texts):
    document = pymupdf.open()
    for text in page_texts:
        page = document.new_page()
        page.insert_text((72, 72), text, fontsize=9)
    document.save(str(path))
    document.close()
    return path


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
        settings.rag_chunk_size,
        settings.rag_chunk_overlap,
        settings.rag_top_k,
        settings.rag_min_score,
        settings.rag_max_evidence,
        settings.gemini_api_key,
    )
    settings.rag_faiss_dir = str(tmp_path / "faiss")
    settings.rag_chunk_size = 300
    settings.rag_chunk_overlap = 40
    settings.rag_top_k = 3
    settings.rag_min_score = 0.0
    settings.rag_max_evidence = 12
    settings.gemini_api_key = "test-key"
    try:
        yield settings
    finally:
        (
            settings.rag_faiss_dir,
            settings.rag_chunk_size,
            settings.rag_chunk_overlap,
            settings.rag_top_k,
            settings.rag_min_score,
            settings.rag_max_evidence,
            settings.gemini_api_key,
        ) = original


@pytest.fixture
def investigation_client(monkeypatch, db_session):
    from fastapi.testclient import TestClient

    from app.db import get_db
    from app.main import app

    claim = {
        "claim_id": "1",
        "claim_number": "CLM-1",
        "policy_number": "POL-1",
        "claimant_id": "C-1",
        "claim_type": "auto",
        "claim_date": "2025-01-01",
        "incident_date": "2025-01-01",
        "amount": 8500.0,
        "paid_amount": 0.0,
        "status": "open",
        "vehicle_id": "V-1",
        "repair_shop": "Shop",
        "description": "Collision repair claim.",
    }
    monkeypatch.setattr("app.routers.investigation._get_claim", lambda db, number: claim)
    monkeypatch.setattr(
        "app.routers.investigation._evidence",
        lambda db, c: [
            {
                "source_type": "warehouse.fact_claim",
                "source_id": claim["claim_number"],
                "snippet": "Claim summary",
            }
        ],
    )
    app.dependency_overrides[get_db] = lambda: db_session
    try:
        yield TestClient(app), claim
    finally:
        app.dependency_overrides.clear()


def test_retrieve_finds_relevant_document_chunk(db_session, rag_settings, tmp_path, monkeypatch):
    monkeypatch.setattr("app.rag.ingestion.embed_texts", _fake_embed)
    monkeypatch.setattr("app.rag.retrieval.embed_query", _vector)
    from app.rag.ingestion import ingest_pdf
    from app.rag.retrieval import retrieve

    pdf = _make_pdf(
        tmp_path / "claim.pdf",
        ["The repair estimate is 8500 dollars.", "The policy covers collision damage."],
    )
    ingest_pdf(db_session, pdf, original_name="claim.pdf")

    hits = retrieve(db_session, "repair estimate", top_k=2)
    assert hits
    assert "repair" in hits[0].text.lower()
    assert hits[0].page_number == 1
    evidence = hits[0].as_evidence()
    assert evidence["source_type"] == "rag.document"
    assert evidence["page_number"] == 1
    assert evidence["score"] > 0


def test_retrieve_policy_question_returns_correct_page(
    db_session, rag_settings, tmp_path, monkeypatch
):
    monkeypatch.setattr("app.rag.ingestion.embed_texts", _fake_embed)
    monkeypatch.setattr("app.rag.retrieval.embed_query", _vector)
    from app.rag.ingestion import ingest_pdf
    from app.rag.retrieval import retrieve

    pdf = _make_pdf(
        tmp_path / "policy.pdf",
        ["The policy covers collision damage.", "The policy excludes theft."],
    )
    ingest_pdf(db_session, pdf, original_name="policy.pdf")

    hits = retrieve(db_session, "Does the policy cover theft?", top_k=2)
    assert hits
    assert hits[0].page_number == 2
    assert "theft" in hits[0].text.lower()
    assert hits[0].as_evidence()["source_id"] == "policy.pdf p.2"


def test_retrieve_without_index_returns_empty(db_session, rag_settings, monkeypatch):
    monkeypatch.setattr("app.rag.retrieval.embed_query", _vector)
    from app.rag.retrieval import retrieve

    assert retrieve(db_session, "repair estimate") == []
    assert FaissVectorStore().size == 0


def test_investigation_local_mode_includes_document_evidence(
    investigation_client, db_session, rag_settings, tmp_path, monkeypatch
):
    client, claim = investigation_client
    monkeypatch.setattr("app.rag.ingestion.embed_texts", _fake_embed)
    monkeypatch.setattr("app.rag.retrieval.embed_query", _vector)
    from app.rag.ingestion import ingest_pdf

    pdf = _make_pdf(tmp_path / "claim.pdf", ["The repair estimate is 8500 dollars."])
    ingest_pdf(db_session, pdf, original_name="claim.pdf")

    settings = get_settings()
    monkeypatch.setattr(settings, "llm_provider", "openai")
    monkeypatch.setattr(settings, "openai_api_key", None)
    monkeypatch.setattr("app.routers.investigation.get_settings", lambda: settings)

    response = client.post(
        "/api/investigation/ask",
        json={"claim_number": claim["claim_number"], "question": "What is the repair estimate?"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["mode"] == "local_evidence"
    assert any(item["source_type"] == "rag.document" for item in body["evidence"])
    assert any(citation.get("page_number") == 1 for citation in body["citations"])
    assert "Retrieved document evidence" in body["answer"]


def test_investigation_llm_mode_returns_citations(
    investigation_client, db_session, rag_settings, tmp_path, monkeypatch
):
    client, claim = investigation_client
    monkeypatch.setattr("app.rag.ingestion.embed_texts", _fake_embed)
    monkeypatch.setattr("app.rag.retrieval.embed_query", _vector)
    from app.rag.ingestion import ingest_pdf

    pdf = _make_pdf(tmp_path / "claim.pdf", ["The repair estimate is 8500 dollars."])
    ingest_pdf(db_session, pdf, original_name="claim.pdf")

    settings = get_settings()
    monkeypatch.setattr(settings, "llm_provider", "gemini")
    monkeypatch.setattr(settings, "gemini_api_key", "test-key")
    monkeypatch.setattr("app.routers.investigation.get_settings", lambda: settings)

    captured: dict = {}

    def _stub_chat(**kwargs):
        captured.update(kwargs)
        return "The repair estimate is 8500 [2]."

    monkeypatch.setattr("app.agents.llm_client.chat_completion", _stub_chat)

    response = client.post(
        "/api/investigation/ask",
        json={"claim_number": claim["claim_number"], "question": "What is the repair estimate?"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["mode"] == "llm_rag"

    # Combined SQL + document evidence is sent to the model.
    assert "warehouse.fact_claim" in captured["user_prompt"]
    assert "claim.pdf p.1 chunk 0" in captured["user_prompt"]
    assert "8500" in captured["user_prompt"]
    assert "insufficient" in captured["system_prompt"].lower()
    assert "cite" in captured["system_prompt"].lower()

    # Citations carry document name, page, chunk reference, and score.
    document_citation = next(
        citation for citation in body["citations"] if citation["source_type"] == "rag.document"
    )
    assert document_citation["file_name"] == "claim.pdf"
    assert document_citation["page_number"] == 1
    assert document_citation["chunk_index"] is not None
    assert "claim.pdf p.1 chunk" in document_citation["citation"]
    assert document_citation["score"] is not None


def test_investigation_falls_back_when_llm_fails(
    investigation_client, db_session, rag_settings, tmp_path, monkeypatch
):
    client, claim = investigation_client
    monkeypatch.setattr("app.rag.ingestion.embed_texts", _fake_embed)
    monkeypatch.setattr("app.rag.retrieval.embed_query", _vector)
    from app.rag.ingestion import ingest_pdf

    pdf = _make_pdf(tmp_path / "claim.pdf", ["The repair estimate is 8500 dollars."])
    ingest_pdf(db_session, pdf, original_name="claim.pdf")

    settings = get_settings()
    monkeypatch.setattr(settings, "llm_provider", "gemini")
    monkeypatch.setattr(settings, "gemini_api_key", "test-key")
    monkeypatch.setattr("app.routers.investigation.get_settings", lambda: settings)

    def _failing_chat(**kwargs):
        raise RuntimeError("Gemini unavailable")

    monkeypatch.setattr("app.agents.llm_client.chat_completion", _failing_chat)

    response = client.post(
        "/api/investigation/ask",
        json={"claim_number": claim["claim_number"], "question": "What is the repair estimate?"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["mode"] == "local_evidence"
    assert any(item["source_type"] == "rag.document" for item in body["evidence"])
    assert body["citations"]
    assert "Retrieved document evidence" in body["answer"]
