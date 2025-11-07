"""Helpers for working with the persistent Chroma vector store."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

from langchain.vectorstores import Chroma


DEFAULT_COLLECTION = "homematch"


def _resolve_persist_dir(persist_dir: str | os.PathLike[str] | None) -> str:
    directory = Path(persist_dir or "./vectordb")
    directory.mkdir(parents=True, exist_ok=True)
    return str(directory.resolve())


def build_or_load_store(embeddings, persist_dir: str | os.PathLike[str] | None = None):
    """Create or load a persistent Chroma collection."""

    directory = _resolve_persist_dir(
        persist_dir or os.getenv("VECTORDIR", "./vectordb")
    )
    return Chroma(
        collection_name=DEFAULT_COLLECTION,
        embedding_function=embeddings,
        persist_directory=directory,
    )


def add_documents(store: Chroma, docs: Sequence) -> None:
    """Add *docs* to *store* and persist the collection."""

    if not docs:
        return

    store.add_documents(list(docs))
    store.persist()

