"""Gemini embedding generation for document chunks and retrieval queries."""

from __future__ import annotations

import logging

import numpy as np

from app.config import get_settings

logger = logging.getLogger("claims.rag.embeddings")


class EmbeddingError(Exception):
    """Raised when embeddings cannot be generated."""


_client = None


def _get_client():
    global _client
    settings = get_settings()
    if not settings.gemini_api_key:
        raise EmbeddingError(
            "GEMINI_API_KEY is required to generate embeddings (set it in .env)"
        )
    if _client is None:
        from google import genai

        _client = genai.Client(api_key=settings.gemini_api_key)
    return _client


def _embed_batch(client, *, model: str, texts: list[str], task_type: str, dimensionality: int | None):
    from google.genai import types

    config = types.EmbedContentConfig(task_type=task_type)
    if dimensionality:
        config.output_dimensionality = dimensionality
    try:
        return client.models.embed_content(model=model, contents=texts, config=config)
    except Exception as exc:  # noqa: BLE001 - fall back if model rejects dimensionality
        if dimensionality and "dimensionality" in str(exc).lower():
            logger.warning(
                "Embedding model %s rejected output_dimensionality=%s; retrying without it",
                model,
                dimensionality,
            )
            fallback = types.EmbedContentConfig(task_type=task_type)
            return client.models.embed_content(model=model, contents=texts, config=fallback)
        raise


def embed_texts(
    texts: list[str],
    *,
    task_type: str = "RETRIEVAL_DOCUMENT",
    batch_size: int = 64,
) -> np.ndarray:
    """Embed a list of strings, returning an ``(n, dim)`` float32 array.

    ``task_type`` should be ``RETRIEVAL_DOCUMENT`` when indexing chunks and
    ``RETRIEVAL_QUERY`` when embedding a user's question.
    """
    settings = get_settings()
    if not texts:
        return np.zeros((0, settings.gemini_embedding_dim), dtype="float32")

    client = _get_client()
    model = settings.gemini_embedding_model
    free_batches = [
        text for text in texts if isinstance(text, str) and text.strip()
    ]
    if len(free_batches) != len(texts):
        raise EmbeddingError("Refusing to embed empty chunk text")

    vectors: list[list[float]] = []
    for offset in range(0, len(texts), batch_size):
        batch = texts[offset : offset + batch_size]
        response = _embed_batch(
            client,
            model=model,
            texts=batch,
            task_type=task_type,
            dimensionality=settings.gemini_embedding_dim or None,
        )
        embeddings = getattr(response, "embeddings", None) or []
        batch_vectors = [list(getattr(item, "values", []) or []) for item in embeddings]
        if len(batch_vectors) != len(batch):
            raise EmbeddingError(
                f"Expected {len(batch)} embeddings from Gemini, received {len(batch_vectors)}"
            )
        if any(len(vector) == 0 for vector in batch_vectors):
            raise EmbeddingError("Gemini returned an empty embedding vector")
        vectors.extend(batch_vectors)
        logger.debug("Embedded %d/%d chunks", offset + len(batch), len(texts))

    array = np.asarray(vectors, dtype="float32")
    logger.info("Generated embeddings shape=%s model=%s", array.shape, model)
    return array


def embed_query(text: str) -> np.ndarray:
    """Embed a single retrieval question using the query task type."""
    vectors = embed_texts([text], task_type="RETRIEVAL_QUERY")
    if vectors.shape[0] != 1:
        raise EmbeddingError("Failed to embed query")
    return vectors[0]
