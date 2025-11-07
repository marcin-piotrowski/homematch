"""Retriever configuration utilities."""

from __future__ import annotations

from typing import List

from langchain.schema import Document

from .schemas import RetrievalQuery


def get_retriever(store, k: int = 5):
    """Return a LangChain retriever with sensible defaults."""

    return store.as_retriever(search_kwargs={"k": k})


def _build_query_string(query: RetrievalQuery | str) -> str:
    if isinstance(query, RetrievalQuery):
        fragments = [query.query]
        if query.city:
            fragments.append(f"Preferred city: {query.city}")
        if query.min_price is not None:
            fragments.append(f"Budget minimum: {query.min_price}")
        if query.max_price is not None:
            fragments.append(f"Budget maximum: {query.max_price}")
        if query.min_bedrooms is not None:
            fragments.append(f"Bedrooms at least: {query.min_bedrooms}")
        for key, value in query.preferences.items():
            fragments.append(f"Preference - {key}: {value}")
        return " \n".join(fragments)
    return str(query)


def retrieve_docs(retriever, query: RetrievalQuery | str) -> List[Document]:
    """Execute a semantic search and return the supporting documents."""

    normalized_query = _build_query_string(query)
    return retriever.get_relevant_documents(normalized_query)

