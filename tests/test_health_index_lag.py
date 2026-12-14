"""Index lag comes from the loaded collection's optional native metrics."""

from types import SimpleNamespace

import pytest

from fidelis.server import _chroma_index_lag


def _memory(collection):
    return SimpleNamespace(vector_store=SimpleNamespace(collection=collection))


@pytest.mark.parametrize("pending", [0, 23])
def test_health_uses_native_compaction_lag(pending):
    collection = SimpleNamespace(
        get_indexing_status=lambda: SimpleNamespace(num_unindexed_ops=pending),
    )
    assert _chroma_index_lag(_memory(collection)) == pending


@pytest.mark.parametrize("pending", [None, -1, True, "23"])
def test_invalid_native_compaction_lag_is_unknown(pending):
    collection = SimpleNamespace(
        get_indexing_status=lambda: SimpleNamespace(num_unindexed_ops=pending),
    )
    assert _chroma_index_lag(_memory(collection)) is None


@pytest.mark.parametrize("error", [NotImplementedError, RuntimeError])
def test_unavailable_native_compaction_lag_is_unknown(error):
    def unavailable():
        raise error("indexing status unavailable")

    assert _chroma_index_lag(_memory(SimpleNamespace(get_indexing_status=unavailable))) is None


def test_old_backend_or_missing_collection_returns_unknown():
    assert _chroma_index_lag(_memory(object())) is None
    assert _chroma_index_lag(object()) is None
