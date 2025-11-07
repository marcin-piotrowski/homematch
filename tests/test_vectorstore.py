from pathlib import Path
from unittest.mock import Mock

from homematch.vectorstore import _resolve_persist_dir, add_documents


def test_resolve_persist_dir_creates_directory(tmp_path):
    target = tmp_path / "nested" / "store"
    result = _resolve_persist_dir(target)

    assert Path(result).is_dir()
    assert Path(result) == target.resolve()


def test_add_documents_persists_non_empty_iterable():
    store = Mock()
    docs = ["a", "b"]

    add_documents(store, docs)

    store.add_documents.assert_called_once_with(docs)
    store.persist.assert_called_once_with()


def test_add_documents_noop_for_empty_input():
    store = Mock()

    add_documents(store, [])

    store.add_documents.assert_not_called()
    store.persist.assert_not_called()
