"""PDF text extraction using PyMuPDF, preserving page numbers and metadata."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path

try:  # PyMuPDF 1.24+ recommends the ``pymupdf`` import name.
    import pymupdf
except ImportError:  # pragma: no cover - older installs expose ``fitz`` only.
    import fitz as pymupdf  # type: ignore

logger = logging.getLogger("claims.rag.pdf")

PDF_MAGIC = b"%PDF-"


class PdfExtractionError(Exception):
    """Raised when a PDF cannot be read, is encrypted, or has no text."""


@dataclass
class PdfPage:
    page_number: int  # 1-based, matches how users read documents
    text: str


@dataclass
class ExtractedPdf:
    file_name: str
    sha256: str
    file_size: int
    num_pages: int
    metadata: dict[str, str] = field(default_factory=dict)
    pages: list[PdfPage] = field(default_factory=list)

    @property
    def full_text(self) -> str:
        return "\n\n".join(page.text for page in self.pages if page.text.strip())


def sha256_file(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Stable content hash used to avoid re-indexing the same PDF."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def is_pdf_file(path: str | Path) -> bool:
    """Cheap validation: the file must start with the PDF magic bytes."""
    try:
        with Path(path).open("rb") as handle:
            header = handle.read(len(PDF_MAGIC))
    except OSError:
        return False
    return header == PDF_MAGIC


def _stringify_metadata(raw: dict) -> dict[str, str]:
    cleaned: dict[str, str] = {}
    for key, value in (raw or {}).items():
        if value is None:
            continue
        text = str(value).strip()
        if text:
            cleaned[str(key)] = text
    return cleaned


def extract_pdf(path: str | Path, *, file_name: str | None = None) -> ExtractedPdf:
    """Extract page text and document metadata from a PDF.

    Page numbers are 1-based and preserved so retrieved chunks can be cited
    with an exact page. Raises :class:`PdfExtractionError` for unreadable,
    encrypted, or empty documents.
    """
    pdf_path = Path(path)
    if not pdf_path.is_file():
        raise PdfExtractionError(f"PDF not found: {pdf_path}")
    if not is_pdf_file(pdf_path):
        raise PdfExtractionError("File is not a valid PDF (missing %PDF header)")

    try:
        document = pymupdf.open(pdf_path)
    except Exception as exc:  # noqa: BLE001 - PyMuPDF raises varied types
        raise PdfExtractionError(f"Could not open PDF: {exc}") from exc

    try:
        if document.needs_pass:
            raise PdfExtractionError("PDF is password-protected; provide an unlocked copy")
        if document.page_count == 0:
            raise PdfExtractionError("PDF has no pages")

        metadata = _stringify_metadata(document.metadata or {})
        pages: list[PdfPage] = []
        for index in range(document.page_count):
            try:
                page_text = document.load_page(index).get_text("text") or ""
            except Exception as exc:  # noqa: BLE001
                raise PdfExtractionError(f"Failed to extract page {index + 1}: {exc}") from exc
            pages.append(PdfPage(page_number=index + 1, text=page_text))

        extracted = ExtractedPdf(
            file_name=file_name or pdf_path.name,
            sha256=sha256_file(pdf_path),
            file_size=pdf_path.stat().st_size,
            num_pages=document.page_count,
            metadata=metadata,
            pages=pages,
        )
    finally:
        document.close()

    if not extracted.full_text.strip():
        raise PdfExtractionError(
            "PDF contains no extractable text (it may be a scanned image without OCR)"
        )

    logger.info(
        "Extracted PDF %s pages=%d chars=%d",
        extracted.file_name,
        extracted.num_pages,
        len(extracted.full_text),
    )
    return extracted
