"""Embedding utilities used by the vector store layer."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Literal

from langchain.embeddings import HuggingFaceEmbeddings, OpenAIEmbeddings


DEFAULT_OPENAI_MODEL = "text-embedding-3-small"
DEFAULT_SBERT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class MissingAPIKeyError(RuntimeError):
    """Raised when an OpenAI backend is requested without credentials."""


def _create_openai_embeddings(model: str) -> OpenAIEmbeddings:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise MissingAPIKeyError(
            "OPENAI_API_KEY is required when using the OpenAI embeddings backend"
        )

    api_base = os.getenv("OPENAI_API_BASE")
    return OpenAIEmbeddings(
        model=model,
        openai_api_key=api_key,
        openai_api_base=api_base,
    )


def _create_sbert_embeddings(model: str) -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name=model)


@lru_cache(maxsize=1)
def create_embeddings() -> object:
    """Instantiate and memoise an embeddings model.

    The function respects the ``EMBEDDINGS_BACKEND`` environment variable and
    defaults to OpenAI's embedding models to provide strong retrieval
    performance.  SentenceTransformers is offered as an offline-friendly
    alternative that requires no external services.
    """

    backend: Literal["openai", "sbert"] = os.getenv(
        "EMBEDDINGS_BACKEND", "openai"
    ).lower()

    if backend not in {"openai", "sbert"}:
        raise ValueError(
            "Unsupported embeddings backend: {backend}. Choose 'openai' or 'sbert'."
            .format(backend=backend)
        )

    if backend == "openai":
        model = os.getenv("EMBEDDINGS_MODEL", DEFAULT_OPENAI_MODEL)
        return _create_openai_embeddings(model)

    model = os.getenv("EMBEDDINGS_MODEL", DEFAULT_SBERT_MODEL)
    return _create_sbert_embeddings(model)

