"""FAISS-backed vector index with a small JSON sidecar for metadata.

Vectors are L2-normalised and stored in an inner-product index, which is
equivalent to cosine similarity. The index is persisted to disk after every
write so it survives process restarts and can be shared across workers.
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path

import numpy as np

from app.config import get_settings

logger = logging.getLogger("claims.rag.vectors")

_LOCK = threading.Lock()


class VectorStoreError(Exception):
    """Raised for index dimension mismatches or corrupt index files."""


class FaissVectorStore:
    def __init__(self, directory: str | Path | None = None):
        settings = get_settings()
        self.directory = Path(directory or settings.rag_faiss_dir)
        self.index_path = self.directory / "index.faiss"
        self.meta_path = self.directory / "index.meta.json"
        self._index = None

    # -- internals ---------------------------------------------------------
    def _load(self):
        import faiss

        if self.index_path.exists():
            try:
                self._index = faiss.read_index(str(self.index_path))
            except Exception as exc:  # noqa: BLE001
                raise VectorStoreError(f"Could not read FAISS index: {exc}") from exc
        else:
            self._index = None

    def _save(self):
        import faiss

        self.directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(self.index_path))
        meta = {
            "metric": "inner_product",
            "dimension": int(self._index.d),
            "count": int(self._index.ntotal),
        }
        self.meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # -- public API --------------------------------------------------------
    @property
    def size(self) -> int:
        with _LOCK:
            self._load()
            return 0 if self._index is None else int(self._index.ntotal)

    @property
    def dimension(self) -> int | None:
        with _LOCK:
            self._load()
            return None if self._index is None else int(self._index.d)

    def add(self, vectors: np.ndarray) -> int:
        """Append vectors and return the first FAISS row index used.

        Row indices are stable and stored on each ``DocumentChunk`` so a
        retrieval hit can be joined back to its document and page.
        """
        import faiss

        array = np.ascontiguousarray(vectors, dtype="float32")
        if array.size == 0:
            return self.size
        if array.ndim != 2:
            raise VectorStoreError("Vectors must be a 2-D array")

        with _LOCK:
            self._load()
            dimension = int(array.shape[1])
            if self._index is None:
                self._index = faiss.IndexFlatIP(dimension)
            elif int(self._index.d) != dimension:
                raise VectorStoreError(
                    f"Embedding dimension {dimension} does not match existing "
                    f"FAISS index dimension {int(self._index.d)}"
                )

            faiss.normalize_L2(array)
            start = int(self._index.ntotal)
            self._index.add(array)
            self._save()
            logger.info("Added %d vectors to FAISS (rows %d-%d)", len(array), start, start + len(array) - 1)
            return start

    def search(self, query_vector: np.ndarray, k: int = 5) -> list[tuple[int, float]]:
        """Return ``(faiss_row, cosine_score)`` pairs, highest score first."""
        import faiss

        with _LOCK:
            self._load()
            if self._index is None or self._index.ntotal == 0:
                return []
            query = np.ascontiguousarray([query_vector], dtype="float32")
            if query.shape[1] != int(self._index.d):
                raise VectorStoreError(
                    f"Query dimension {query.shape[1]} does not match index dimension {int(self._index.d)}"
                )
            faiss.normalize_L2(query)
            scores, indices = self._index.search(query, min(k, int(self._index.ntotal)))
            return [
                (int(index), float(score))
                for score, index in zip(scores[0], indices[0])
                if int(index) >= 0
            ]

    def stats(self) -> dict:
        with _LOCK:
            self._load()
            return {
                "index_path": str(self.index_path),
                "exists": self._index is not None,
                "count": 0 if self._index is None else int(self._index.ntotal),
                "dimension": None if self._index is None else int(self._index.d),
            }

    def reset(self) -> None:
        """Delete the persisted index (metadata rows are not touched)."""
        with _LOCK:
            self._index = None
            if self.index_path.exists():
                self.index_path.unlink()
            if self.meta_path.exists():
                self.meta_path.unlink()
            logger.warning("FAISS index reset at %s", self.index_path)
