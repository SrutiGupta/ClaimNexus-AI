"""Retrieval-Augmented Generation (RAG) building blocks.

Implements the document ingestion and retrieval halves of RAG: PDF extraction
(PyMuPDF), page-aware chunking, Gemini embeddings, a FAISS vector index,
PostgreSQL metadata persistence, and similarity retrieval joined back to
document chunks for grounded answers.
"""

from app.rag.chunking import TextChunk, chunk_document
from app.rag.pdf_extraction import ExtractedPdf, PdfPage, extract_pdf
from app.rag.retrieval import RetrievedChunk, retrieve
from app.rag.vector_store import FaissVectorStore

__all__ = [
    "TextChunk",
    "chunk_document",
    "ExtractedPdf",
    "PdfPage",
    "extract_pdf",
    "FaissVectorStore",
    "RetrievedChunk",
    "retrieve",
]
