"""Command-line entry points for HomeMatch."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict

try: 
    from dotenv import load_dotenv
except ImportError: 
    def load_dotenv(*_args, **_kwargs): 
        """Fallback no-op when python-dotenv is unavailable."""

        return False

from .embed import MissingAPIKeyError, create_embeddings
from .ingest import load_documents
from .pref_synth import run_interactive_session
from .rag_chain import answer as run_chain_answer
from .rag_chain import build_chain
from .retriever import get_retriever
from .schemas import RetrievalResult
from .vectorstore import add_documents, build_or_load_store


def _load_env_if_present() -> None:
    env_path = Path(".env")
    if env_path.exists():
        load_dotenv(env_path)


def _handle_ingest(args: argparse.Namespace) -> None:
    data_dir = args.data_dir
    embeddings = create_embeddings()
    store = build_or_load_store(embeddings, persist_dir=args.persist_dir)

    documents = load_documents(data_dir)
    add_documents(store, documents)

    print(f"Ingested {len(documents)} documents from {data_dir}.")


def _build_profile_from_args(args: argparse.Namespace) -> Dict[str, Any]:
    profile: Dict[str, Any] = {}
    if args.city:
        profile["city"] = args.city
    if args.budget:
        profile["budget"] = args.budget
    if args.bedrooms:
        profile["bedrooms"] = args.bedrooms
    if args.preferences:
        for item in args.preferences:
            if "=" in item:
                key, value = item.split("=", 1)
                profile[key.strip()] = value.strip()
    return profile


def _handle_query(args: argparse.Namespace) -> None:
    embeddings = create_embeddings()
    store = build_or_load_store(embeddings, persist_dir=args.persist_dir)
    retriever = get_retriever(store, k=args.k)
    chain = build_chain(retriever)

    profile = _build_profile_from_args(args)
    query = args.query

    result = run_chain_answer(chain, query, profile=profile or None)

    _print_retrieval_result(result)


def _handle_guided_query(args: argparse.Namespace) -> None:
    embeddings = create_embeddings()
    store = build_or_load_store(embeddings, persist_dir=args.persist_dir)
    retriever = get_retriever(store, k=args.k)
    chain = build_chain(retriever)

    session = run_interactive_session()
    query = session["query"]
    profile = session["profile"]

    result = run_chain_answer(chain, query, profile=profile)

    print("\n=== Generated search query ===")
    print(query)

    _print_retrieval_result(result)


def _print_retrieval_result(result: RetrievalResult) -> None:
    print("\n=== HomeMatch Answer ===")
    print(result.answer)
    print("\n--- Supporting Listings ---")
    for doc in result.documents:
        summary = {
            "id": doc.id,
            "source": doc.source,
            **{k: v for k, v in doc.metadata.items() if k != "id"},
        }
        print(json.dumps(summary, ensure_ascii=False))


def _handle_generate_data(args: argparse.Namespace) -> None:
    from scripts import generate_sample_data

    output_path = generate_sample_data.generate_samples(
        count=args.n,
        output_path=args.out,
    )
    print(f"Dataset written to {output_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="HomeMatch RAG pipeline")
    parser.add_argument(
        "--persist-dir",
        default=os.getenv("VECTORDIR", "./vectordb"),
        help="Directory used by the persistent vector store",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", help="Load data into the vector store")
    ingest_parser.add_argument(
        "--data-dir",
        default=os.getenv("DATA_DIR", "./data"),
        help="Directory containing source data",
    )
    ingest_parser.set_defaults(func=_handle_ingest)

    query_parser = subparsers.add_parser("query", help="Query the vector store")
    query_parser.add_argument("query", help="Natural language question to answer")
    query_parser.add_argument(
        "--city",
        help="Preferred city or location",
    )
    query_parser.add_argument(
        "--budget",
        type=float,
        help="Budget ceiling",
    )
    query_parser.add_argument(
        "--bedrooms",
        type=float,
        help="Minimum number of bedrooms",
    )
    query_parser.add_argument(
        "--k",
        type=int,
        default=5,
        help="Number of documents to retrieve",
    )
    query_parser.add_argument(
        "--preferences",
        nargs="*",
        help="Additional preferences in key=value form",
    )
    query_parser.set_defaults(func=_handle_query)

    guided_parser = subparsers.add_parser(
        "guided-query",
        help="Run an interactive session to collect preferences before querying",
    )
    guided_parser.add_argument(
        "--k",
        type=int,
        default=5,
        help="Number of documents to retrieve",
    )
    guided_parser.set_defaults(func=_handle_guided_query)

    generate_parser = subparsers.add_parser(
        "generate-data", help="Generate synthetic listing data using an LLM"
    )
    generate_parser.add_argument(
        "--n",
        type=int,
        default=50,
        help="Number of listings to generate (default: %(default)s)",
    )
    generate_parser.add_argument(
        "--out",
        default="data/samples/listings.json",
        help="Output JSON file for generated listings",
    )
    generate_parser.set_defaults(func=_handle_generate_data)

    return parser


def main() -> None:
    _load_env_if_present()
    parser = build_parser()

    try:
        args = parser.parse_args()
        args.func(args)
    except MissingAPIKeyError as exc:  # pragma: no cover - CLI messaging
        parser.error(str(exc))


if __name__ == "__main__":  # pragma: no cover - manual invocation
    main()

