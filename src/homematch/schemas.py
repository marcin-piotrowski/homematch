"""Pydantic data models used across the pipeline.

The schema module contains *only* light-weight models so that it can be shared
between the CLI, ingest helpers and potential web backends without pulling in
heavy optional dependencies such as LangChain or the OpenAI SDK.  These models
provide type-safety and a canonical representation of the data we move through
the Retrieval-Augmented Generation (RAG) pipeline.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class Listing(BaseModel):
    """Normalized view of a property listing.

    The model mirrors the information we expect from the sample datasets while
    remaining intentionally permissive.  Any additional fields supplied by a
    data source are stored inside :attr:`extra`, ensuring we never silently drop
    information that could be useful for downstream consumers.
    """

    id: str = Field(..., description="Stable identifier for the listing")
    title: str = Field(..., description="Human readable summary")
    description: str = Field(..., description="Long-form description")
    location: Optional[str] = Field(
        None, description="High level location such as a city or neighbourhood"
    )
    price: Optional[float] = Field(
        None, description="Listing price in the provider's currency"
    )
    bedrooms: Optional[float] = Field(
        None, description="Number of bedrooms (supports studios via fractions)"
    )
    bathrooms: Optional[float] = Field(
        None, description="Number of bathrooms or washrooms"
    )
    square_feet: Optional[float] = Field(
        None, description="Approximate property size"
    )
    url: Optional[str] = Field(None, description="Canonical URL of the listing")
    source: Optional[str] = Field(None, description="Originating file or feed")
    extra: Dict[str, Any] = Field(
        default_factory=dict,
        description="Arbitrary key-value metadata that should be preserved",
    )


class DocumentChunk(BaseModel):
    """Portable representation of a text chunk sent to the vector store."""

    id: str = Field(..., description="Stable chunk identifier")
    text: str = Field(..., description="Normalized text content")
    source: str = Field(..., description="Where the chunk originated from")
    metadata: Dict[str, Any] = Field(
        default_factory=dict, description="Additional metadata used for search"
    )


class RetrievalQuery(BaseModel):
    """Rich query structure for semantic search requests."""

    query: str = Field(..., description="Natural language information need")
    city: Optional[str] = Field(None, description="Preferred city")
    min_price: Optional[float] = Field(
        None, description="Lower bound for acceptable listing price"
    )
    max_price: Optional[float] = Field(
        None, description="Upper bound for acceptable listing price"
    )
    min_bedrooms: Optional[float] = Field(
        None, description="Minimum number of bedrooms"
    )
    preferences: Dict[str, Any] = Field(
        default_factory=dict,
        description="Free-form preferences not covered by dedicated fields",
    )


class RetrievalResult(BaseModel):
    """Structured answer returned by the RAG pipeline."""

    query: str = Field(..., description="Original natural language query")
    answer: str = Field(..., description="LLM generated response")
    documents: List[DocumentChunk] = Field(
        default_factory=list,
        description="Supporting documents surfaced by the retriever",
    )

