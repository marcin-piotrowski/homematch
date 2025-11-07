"""Utilities to ingest source data into normalized LangChain documents."""

from __future__ import annotations

import json
import re
from html import unescape
from pathlib import Path
from typing import Iterable, List

from langchain.schema import Document
from langchain.vectorstores.utils import filter_complex_metadata

from .schemas import DocumentChunk, Listing


_SUPPORTED_SUFFIXES = {".json", ".txt", ".md", ".markdown"}


def _clean_text(value: str) -> str:
    """Return a lightweight normalized representation of *value*.

    The function keeps the implementation intentionally light-weight to avoid
    pulling in HTML parsing libraries.  It removes common HTML tags, decodes
    entities and collapses whitespace to ensure the downstream embedding step
    receives stable input.
    """

    text = unescape(value)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _coerce_square_feet(value: object) -> float | None:
    """Convert the ``house_size`` style values into a numeric square footage."""

    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        cleaned = value.strip().lower()
        if not cleaned:
            return None
        multiplier = 1.0
        if cleaned.endswith("m"):
            multiplier = 1_000_000.0
            cleaned = cleaned[:-1]
        elif cleaned.endswith("k"):
            multiplier = 1_000.0
            cleaned = cleaned[:-1]
        digits = re.sub(r"[^0-9.]+", "", cleaned)
        if digits:
            try:
                return float(digits) * multiplier
            except ValueError:
                return None
    return None


def _listing_to_chunk(listing: Listing, source: Path) -> DocumentChunk:
    """Convert a :class:`Listing` into a :class:`DocumentChunk`."""

    parts: List[str] = [listing.title.strip()]
    if listing.location:
        parts.append(f"Location: {listing.location}")
    if listing.price is not None:
        parts.append(f"Price: {listing.price}")
    if listing.bedrooms is not None:
        parts.append(f"Bedrooms: {listing.bedrooms}")
    if listing.bathrooms is not None:
        parts.append(f"Bathrooms: {listing.bathrooms}")
    if listing.square_feet is not None:
        parts.append(f"Size: {listing.square_feet} sqft")
    parts.append(listing.description.strip())
    text = _clean_text("\n".join(parts))

    metadata = {
        "id": listing.id,
        "title": listing.title,
        "location": listing.location,
        "price": listing.price,
        "bedrooms": listing.bedrooms,
        "bathrooms": listing.bathrooms,
        "square_feet": listing.square_feet,
        "url": listing.url,
        "source": str(source),
        "type": "listing",
    }
    metadata.update(listing.extra)

    return DocumentChunk(
        id=listing.id,
        text=text,
        source=str(source),
        metadata={k: v for k, v in metadata.items() if v is not None},
    )


def _text_to_chunk(text: str, source: Path) -> DocumentChunk:
    """Create a document chunk for free-form text/markdown content."""

    return DocumentChunk(
        id=source.stem,
        text=_clean_text(text),
        source=str(source),
        metadata={
            "id": source.stem,
            "title": source.name,
            "type": "note",
            "source": str(source),
        },
    )


def _chunk_to_document(chunk: DocumentChunk) -> Document:
    """Map an internal :class:`DocumentChunk` to a LangChain document."""

    document = Document(page_content=chunk.text, metadata=dict(chunk.metadata))
    filter_complex_metadata([document])
    return document


def _iter_source_files(data_dir: Path) -> Iterable[Path]:
    for path in sorted(data_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in _SUPPORTED_SUFFIXES:
            yield path


def load_documents(data_dir: str | Path) -> List[Document]:
    """Load supported files under *data_dir* into LangChain documents."""

    data_path = Path(data_dir)
    if not data_path.exists():
        raise FileNotFoundError(f"Data directory does not exist: {data_dir}")

    chunks: List[DocumentChunk] = []

    for file_path in _iter_source_files(data_path):
        suffix = file_path.suffix.lower()
        if suffix == ".json":
            with file_path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)

            if isinstance(payload, dict):
                payload = [payload]

            for entry in payload or []:
                if not isinstance(entry, dict):
                    continue
                normalized_entry = dict(entry)
                if "square_feet" not in normalized_entry and "house_size" in normalized_entry:
                    size_value = _coerce_square_feet(normalized_entry["house_size"])
                    if size_value is not None:
                        normalized_entry["square_feet"] = size_value
                listing = Listing(
                    **{
                        **normalized_entry,
                        "source": str(file_path),
                        "extra": {
                            key: value
                            for key, value in normalized_entry.items()
                            if key
                            not in {
                                "id",
                                "title",
                                "description",
                                "location",
                                "price",
                                "bedrooms",
                                "bathrooms",
                                "square_feet",
                                "url",
                                "source",
                                "extra",
                            }
                        },
                    }
                )
                chunks.append(_listing_to_chunk(listing, file_path))
        else:
            with file_path.open("r", encoding="utf-8") as handle:
                chunks.append(_text_to_chunk(handle.read(), file_path))

    return [_chunk_to_document(chunk) for chunk in chunks]

