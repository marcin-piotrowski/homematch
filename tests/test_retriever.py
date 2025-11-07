from unittest.mock import Mock

from homematch.retriever import _build_query_string, retrieve_docs
from homematch.schemas import RetrievalQuery


def test_build_query_string_from_schema():
    query = RetrievalQuery(
        query="Find lofts",
        city="Portland",
        min_price=1200,
        max_price=2500,
        min_bedrooms=2,
        preferences={"pet_policy": "cat friendly"},
    )

    result = _build_query_string(query)
    expected_lines = {
        "Find lofts",
        "Preferred city: Portland",
        "Budget minimum: 1200.0",
        "Budget maximum: 2500.0",
        "Bedrooms at least: 2.0",
        "Preference - pet_policy: cat friendly",
    }

    parts = {line.strip() for line in result.split("\n")}
    assert expected_lines.issubset(parts)


def test_retrieve_docs_uses_normalized_query():
    retriever = Mock()
    retriever.get_relevant_documents.return_value = ["doc1"]

    result = retrieve_docs(retriever, "Simple query")

    retriever.get_relevant_documents.assert_called_once_with("Simple query")
    assert result == ["doc1"]
