"""Build and execute the HomeMatch Retrieval-Augmented Generation chain."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

from langchain.chat_models import ChatOpenAI
from langchain.schema import AIMessage, Document, HumanMessage, SystemMessage

from .schemas import DocumentChunk, RetrievalResult


SYSTEM_PROMPT_TEMPLATE = (
    "You are HomeMatch, an expert real estate assistant. Use the provided "
    "property listings to answer user questions succinctly. Reference listing "
    "IDs when recommending properties. {profile_instructions} "
    "Explicitly emphasize the exact elements mentioned in the user's "
    "question—repeat them verbatim or highlight them in bold—to confirm "
    "understanding, and do not introduce information beyond the given "
    "context."
)


def _format_profile(profile: Optional[Dict[str, object]]) -> str:
    if not profile:
        return "No specific user preferences were supplied."

    parts = ["User preferences:"]
    for key, value in profile.items():
        parts.append(f"- {key}: {value}")
    return "\n".join(parts)


def _render_context(documents: Iterable[Document]) -> str:
    rendered: List[str] = []
    for index, doc in enumerate(documents, start=1):
        metadata = {k: v for k, v in doc.metadata.items() if v is not None}
        identifier = metadata.get("id", f"doc-{index}")
        title = metadata.get("title")
        header = f"Listing {index} (ID: {identifier})"
        if title and title != identifier:
            header += f" — {title}"
        rendered.append(
            "\n".join(
                [
                    header,
                    doc.page_content,
                    "Metadata: " + ", ".join(f"{k}={v}" for k, v in metadata.items()),
                ]
            )
        )
    return "\n\n".join(rendered) if rendered else "No supporting context was retrieved."


def _document_to_chunk(doc: Document) -> DocumentChunk:
    metadata = dict(doc.metadata)
    identifier = metadata.get("id")
    chunk_id = identifier if identifier else f"chunk-{abs(hash(doc.page_content))}"
    return DocumentChunk(
        id=str(chunk_id),
        text=doc.page_content,
        source=metadata.get("source", ""),
        metadata=metadata,
    )


@dataclass
class HomeMatchChain:
    """Thin callable wrapper around the retrieval + generation pipeline."""

    retriever: object
    llm: ChatOpenAI

    def __call__(self, query: str, profile: Optional[Dict[str, object]] = None) -> RetrievalResult:
        retrieval_query = query
        if profile:
            profile_clauses = [f"{key}: {value}" for key, value in profile.items()]
            retrieval_query = " \n".join([query, *profile_clauses])

        documents = self.retriever.get_relevant_documents(retrieval_query)
        profile_text = _format_profile(profile)

        system_prompt = SYSTEM_PROMPT_TEMPLATE.format(
            profile_instructions=profile_text
        )
        context = _render_context(documents)

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(
                content=(
                    "Answer the following question using the provided context.\n"
                    f"Question: {query}\n\nContext:\n{context}"
                )
            ),
        ]

        response: AIMessage = self.llm.predict_messages(messages)  # type: ignore[assignment]
        return RetrievalResult(
            query=query,
            answer=response.content,
            documents=[_document_to_chunk(doc) for doc in documents],
        )


def build_chain(retriever) -> HomeMatchChain:
    """Instantiate the RAG chain given a configured *retriever*."""

    model_name = os.getenv("LLM_MODEL", "gpt-3.5-turbo")
    temperature = float(os.getenv("LLM_TEMPERATURE", "0.2"))
    max_tokens_env = os.getenv("MAX_TOKENS")
    max_tokens = int(max_tokens_env) if max_tokens_env else None

    llm_kwargs = {
        "model_name": model_name,
        "temperature": temperature,
    }
    if max_tokens is not None:
        llm_kwargs["max_tokens"] = max_tokens

    llm = ChatOpenAI(**llm_kwargs)

    return HomeMatchChain(retriever=retriever, llm=llm)


def answer(chain: HomeMatchChain, query: str, profile: Optional[Dict[str, object]] = None) -> RetrievalResult:
    """Execute *chain* for a given query and optional user profile."""

    return chain(query, profile=profile)

