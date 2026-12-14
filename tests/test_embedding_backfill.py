"""Exercise the offline backfill against disposable Chroma and a fake Ollama."""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import sys
from contextlib import closing, contextmanager
from types import SimpleNamespace

import chromadb
import ollama
import pytest

from fidelis import embedding_backfill
from fidelis.chroma_offline import offline_settings
from fidelis.cli import main
from fidelis.embedding_backfill import BackfillError, run_embedding_backfill
from fidelis.embedding_windows import OllamaWindows, Window, WindowVector
from fidelis.passage_index import PassageIndex, PassageVectorStore, dense_coverage, lexical_gap_collection_name
from fidelis.passage_lexical import LexicalPassages
from fidelis.store_lease import StoreBusyError, store_lease

MODEL = "model-for-tests"
DIGEST = "a" * 64
USER = "migration-test"
COLLECTION = "canonical_test"
LONG = ("original line " * 380) + "tail sentinel"
RETRY = ("retry marker " * 390) + "retry tail"


@contextmanager
def _client(store):
    client = chromadb.PersistentClient(
        path=str(store), settings=offline_settings(migrations="apply"),
    )
    try:
        yield client
    finally:
        embedding_backfill._close_persistent_client(client)


def _insert(collection, record_id, text, *, vector=(1.0, 0.0), user=USER):
    collection.add(
        ids=[record_id],
        embeddings=[list(vector)],
        documents=[text],
        metadatas=[{
            "data": text,
            "user_id": user,
            "source": f"fixture:{record_id}",
            "recorded_at": "2019-07-01T00:00:00Z",
            "event_at": "2018-06-01T00:00:00Z",
            "valid_from": "2018-05-01T00:00:00Z",
            "valid_to": "2020-05-01T00:00:00Z",
            "supersedes_json": '["earlier"]',
            "content_sha256": hashlib.sha256(text.encode()).hexdigest(),
        }],
    )


class FakeOllama:
    def __init__(self):
        self.calls = []
        self.digest = DIGEST
        self.fail_on = None
        self.retag_during_embed = False

    def list(self):
        return {"models": [{"model": MODEL + ":latest", "digest": self.digest}]}

    def embed(self, *, model, input, truncate):
        assert model == MODEL
        assert truncate is False
        self.calls.extend(input)
        if self.fail_on and any(self.fail_on in passage for passage in input):
            raise TimeoutError("synthetic failure")
        if self.retag_during_embed:
            self.digest = "b" * 64
        return {
            "embeddings": [
                [0.25, 1.0] if "tail sentinel" in passage else [0.0, 1.0]
                for passage in input
            ],
        }


@pytest.fixture
def backend(monkeypatch):
    fake = FakeOllama()

    def client(**kwargs):
        assert kwargs["host"] == "http://127.0.0.1:11434"
        assert kwargs["trust_env"] is False
        assert kwargs["follow_redirects"] is False
        return fake

    monkeypatch.setattr(ollama, "Client", client)
    return fake


@pytest.fixture
def store(tmp_path):
    path = tmp_path / "store with spaces"
    with _client(path) as client:
        collection = client.create_collection(COLLECTION, embedding_function=None)
        _insert(collection, "first", LONG)
        _insert(collection, "second", RETRY)
        _insert(collection, "third", "short exact vector", vector=(0.0, 1.0))
        _insert(collection, "unrelated-user", "not authorized for this namespace", user="other")
    return path


def _backfill(store, **kwargs):
    return run_embedding_backfill(
        store, collection=COLLECTION, model=MODEL, user_id=USER,
        model_digest=kwargs.pop("model_digest", DIGEST), **kwargs,
    )


def _apply(store, collection_id, **kwargs):
    return _backfill(store, apply=True, expected_collection_id=collection_id, **kwargs)


def _bytes(path):
    return {
        item.relative_to(path): hashlib.sha256(item.read_bytes()).hexdigest()
        for item in path.rglob("*") if item.is_file()
    }


def _canonical_rows(path):
    with _client(path) as client:
        collection = client.get_collection(COLLECTION, embedding_function=None)
        rows = collection.get(include=["metadatas", "documents", "embeddings"])
        return {
            key: (metadata, doc, list(vector))
            for key, metadata, doc, vector in zip(
                rows["ids"], rows["metadatas"], rows["documents"], rows["embeddings"],
            )
        }


def test_inspection_is_bounded_read_only_and_offline(store, backend):
    before = _bytes(store)
    result = _backfill(store, batch_size=1)
    assert result["store_path"] == str(store.resolve())
    assert result["batch_candidates"] == 1
    assert result["has_more"] is True
    assert result["coverage"] == "legacy_unverified"
    assert result["progress"]["cursor"] == 0
    assert "tail sentinel" not in json.dumps(result)
    assert _bytes(store) == before
    assert backend.calls == []
    with pytest.raises(ValueError, match="must be an integer"):
        _backfill(store, batch_size=0)
    with pytest.raises(ValueError, match="must be an integer"):
        _backfill(store, batch_size=101)
    with pytest.raises(ValueError, match="store path must be explicit"):
        _backfill("")
    with pytest.raises(ValueError, match="apply must be explicitly"):
        _backfill(store, apply="false")
    with pytest.raises(ValueError, match="loopback"):
        _backfill(store, ollama_url="http://192.0.2.1:11434")
    with pytest.raises(BackfillError, match="does not exist"):
        run_embedding_backfill(
            store, collection="unknown", model=MODEL, user_id=USER, model_digest=DIGEST,
        )
    with pytest.raises(BackfillError, match="no records"):
        run_embedding_backfill(
            store, collection=COLLECTION, model=MODEL, user_id="unknown", model_digest=DIGEST,
        )


def test_apply_resume_preserves_source_and_namespace(store, backend, monkeypatch):
    before = _canonical_rows(store)
    inspection = _backfill(store)
    collection_id = inspection["collection_id"]
    backend.fail_on = "retry marker"
    first = _apply(store, collection_id, batch_size=3)

    assert first["indexed"] == 1
    assert first["coverage"] == "partial"
    assert first["progress"]["checked"] == 1
    assert first["failure"] == {"record_id": "second", "kind": "TimeoutError"}
    assert first["has_more"]
    assert any("tail sentinel" in window for window in backend.calls)
    assert _backfill(store)["progress"] == first["progress"]

    backend.fail_on = None
    second = _apply(store, collection_id, batch_size=1)
    assert second["indexed"] == 1
    assert second["has_more"]
    final = _apply(store, collection_id)
    assert final["indexed"] == 1 and final["verified_canonical"] == 0
    assert final["coverage"] == "complete_proven_at_backfill"
    assert final["progress"]["checked"] == 3
    assert final["has_more"] is False
    assert _canonical_rows(store) == before
    assert not any("not authorized" in window for window in backend.calls)
    lexical = LexicalPassages(store, collection_id)
    matches = lexical.search("tail sentinel", USER, 5)
    assert any(
        record_id == "first" and start > 0 and end == len(LONG)
        for record_id, _, start, end, _ in matches
    )
    assert lexical.search("tail sentinel", "other", 5) == []
    sidecar, = store.glob(".fidelis-lexical-*.sqlite3")
    assert sidecar.stat().st_mode & 0o777 == 0o600
    assert b"tail sentinel" not in sidecar.read_bytes()

    calls = list(backend.calls)
    assert _apply(store, collection_id)["progress"] == final["progress"]
    assert backend.calls == calls
    with _client(store) as client:
        children = client.get_collection(inspection["passage_collection"], embedding_function=None)
        metadata = children.get(include=["metadatas"])["metadatas"]
        assert {row["parent_id"] for row in metadata} == {"first", "second", "third"}
        assert {row["user_id"] for row in metadata} == {USER}
        assert any(row["end"] == len(LONG) for row in metadata if row["parent_id"] == "first")
        index = _active_index(client)
        with monkeypatch.context() as patch:
            patch.setattr(
                sqlite3, "connect",
                lambda *_args, **_kwargs: pytest.fail("live proof must never open Chroma SQLite"),
            )
            assert embedding_backfill.historical_embedding_coverage(
                store, index, USER,
            ) == "complete_proven_at_backfill"
        # Text changes at the same collection size invalidate the old proof.
        canonical = index.vector_store.collection
        count = canonical.count()
        canonical.update(ids=["third"], metadatas=[{"data": "replacement", "user_id": USER}])
        assert canonical.count() == count
        assert embedding_backfill.historical_embedding_coverage(
            store, index, USER,
        ) == "legacy_unverified"
    stale = _backfill(store)
    assert stale["coverage"] == "legacy_unverified"
    assert stale["progress"]["cursor"] == 0


def _active_index(client):
    canonical = client.get_collection(COLLECTION, embedding_function=None)
    windows = OllamaWindows(None, MODEL, model_revision=DIGEST)
    return PassageIndex(SimpleNamespace(client=client, collection=canonical), windows)


def test_untagged_short_vector_requires_active_passage_and_refreshes_old_receipt(store, backend):
    before = _canonical_rows(store)
    checked = _backfill(store)
    scope = checked["collection_id"]
    query_vector = [[1.0, 0.0]]
    with _client(store) as client:
        index = _active_index(client)
        assert index.search(query_vector, USER, 10).hits == []
        assert index.search(query_vector, USER, 10).canonical_unverified
    assert _apply(store, scope)["coverage"] == "complete_proven_at_backfill"

    # Simulate a previous release receipt that accepted the vector by value
    # and left no short passage sibling.
    checkpoint = embedding_backfill._checkpoint_path(store, scope, USER, index.windows.revision)
    version_one = json.loads(checkpoint.read_text())
    version_one["version"] = 1
    checkpoint.write_text(json.dumps(version_one))
    assert _backfill(store)["progress"]["checked"] == 0
    with _client(store) as client:
        index = _active_index(client)
        index.collection.delete(where={"parent_id": "third"})
    assert _apply(store, scope)["coverage"] == "complete_proven_at_backfill"
    with _client(store) as client:
        index = _active_index(client)
        result = index.search(query_vector, USER, 10)
        chosen = next(hit for hit in result.hits if hit.id == "third")
        assert chosen.score_source == "dense"
        assert chosen.matched_spans[0]["text"] == chosen.payload["data"]
        assert result.canonical_unverified
        windows = WindowVector([Window(0, 5, query_vector[0])], DIGEST)
        adapter = PassageVectorStore(index.vector_store, index)
        inferred_context = adapter.search("query", windows, top_k=10, filters={"user_id": USER})
        historical_hit = next(hit for hit in inferred_context if hit.id == "third")
        assert historical_hit.payload == chosen.payload
        assert historical_hit.score == chosen.score
        assert adapter.search("query", windows, filters={"user_id": USER, "run_id": "other"}) == []
        assert embedding_backfill.historical_embedding_coverage(
            store, index, USER,
        ) == "complete_proven_at_backfill"
    assert _canonical_rows(store) == before


def test_live_and_offline_proof_survive_an_unrelated_collection_write(store, backend):
    scope = _backfill(store)["collection_id"]
    assert _apply(store, scope)["coverage"] == "complete_proven_at_backfill"
    with _client(store) as client:
        index = _active_index(client)
        assert embedding_backfill.historical_embedding_coverage(
            store, index, USER,
        ) == "complete_proven_at_backfill"
        client.create_collection("sibling", embedding_function=None)
        assert embedding_backfill.historical_embedding_coverage(
            store, index, USER,
        ) == "complete_proven_at_backfill"

    calls = list(backend.calls)
    result = _apply(store, scope)
    assert result["coverage"] == "complete_proven_at_backfill"
    assert result["batch_candidates"] == 0
    assert backend.calls == calls
    with _client(store) as client:
        assert embedding_backfill.historical_embedding_coverage(
            store, _active_index(client), USER,
        ) == "complete_proven_at_backfill"


def test_alternating_shared_namespace_backfills_resume_their_own_cursors(store, backend):
    collection_id = _backfill(store)["collection_id"]
    other = {
        "collection": COLLECTION, "user_id": "other", "model": MODEL, "model_digest": DIGEST,
        "expected_collection_id": collection_id,
    }
    first = _apply(store, collection_id, batch_size=1)
    assert first["progress"]["checked"] == 1
    assert run_embedding_backfill(store, apply=True, **other)["indexed"] == 1
    assert _backfill(store)["progress"] == first["progress"]

    with _client(store) as client:
        canonical = client.get_collection(COLLECTION, embedding_function=None)
        canonical.update(ids=["unrelated-user"], metadatas=[{"data": "replacement for other"}])
    second = _apply(store, collection_id, batch_size=1)
    assert second["progress"]["checked"] == 2
    assert run_embedding_backfill(store, apply=True, **other)["indexed"] == 1
    assert _backfill(store)["progress"] == second["progress"]

    final = _apply(store, collection_id, batch_size=1)
    assert final["progress"]["checked"] == 3
    assert final["coverage"] == "complete_proven_at_backfill"
    with _client(store) as client:
        index = _active_index(client)
        verify = embedding_backfill.historical_embedding_coverage
        assert verify(store, index, USER) == "complete_proven_at_backfill"
        assert verify(store, index, "other") == "complete_proven_at_backfill"
        # Test both the canonical and shared passage generation boundary.
        index.vector_store.collection.update(
            ids=["unrelated-user"], metadatas=[{"data": "another replacement for other"}],
        )
        index.collection.delete(where={"user_id": "other"})
        assert verify(store, index, "other") == "legacy_unverified"
        assert verify(store, index, USER) == "complete_proven_at_backfill"
    assert _backfill(store)["progress"] == final["progress"]


def test_startup_revalidation_discards_a_generation_if_file_changes(store, backend, monkeypatch):
    scope = _backfill(store)["collection_id"]
    assert _apply(store, scope)["coverage"] == "complete_proven_at_backfill"
    with _client(store) as client:
        index = _active_index(client)
        client.create_collection("before_stored_check", embedding_function=None)
        original_run = embedding_backfill.subprocess.run
        attempts = []

        def run_then_change(*args, **kwargs):
            attempts.append(1)
            result = original_run(*args, **kwargs)
            if len(attempts) == 1:
                client.create_collection("after_stored_check", embedding_function=None)
            return result

        monkeypatch.setattr(embedding_backfill.subprocess, "run", run_then_change)
        assert embedding_backfill.historical_embedding_coverage(
            store, index, USER,
        ) == "legacy_unverified"
        for _ in range(2):
            assert embedding_backfill.historical_embedding_coverage(
                store, index, USER,
            ) == "complete_proven_at_backfill"
        assert len(attempts) == 2


def test_historical_proof_requires_the_active_store_and_matching_generation(store, backend):
    scope = _backfill(store)["collection_id"]
    assert _apply(store, scope)["coverage"] == "complete_proven_at_backfill"
    copy = store.parent / "restored_copy"
    shutil.copytree(store, copy)
    with _client(store) as client:
        index = _active_index(client)
        assert embedding_backfill.historical_embedding_coverage(
            copy, index, USER,
        ) == "legacy_unverified"
        index.vector_store.collection.update(
            ids=["third"], metadatas=[{"data": "replacement before first lookup", "user_id": USER}],
        )
        assert embedding_backfill.historical_embedding_coverage(
            store, index, USER,
        ) == "legacy_unverified"


@pytest.mark.parametrize("missing_sidecar", [False, True])
def test_backfill_repairs_sparse_scope_in_resumable_batches(store, backend, missing_sidecar):
    scope = _backfill(store)["collection_id"]
    before = _canonical_rows(store)
    assert _apply(store, scope)["coverage"] == "complete_proven_at_backfill"
    lexical = LexicalPassages(store, scope)
    if missing_sidecar:
        sidecar, = store.glob(".fidelis-lexical-*.sqlite3")
        sidecar.rename(store.parent / "old-lexical-backup.sqlite3")
    else:
        text = "orphan marker"
        lexical.replace("orphan", USER, "old-digest", text, [(0, len(text))])
        lexical.mark_incomplete(USER)
        assert lexical.search(text, USER, 5)

    before_preview = _bytes(store)
    assert _backfill(store)["progress"]["cursor"] == 0
    assert _bytes(store) == before_preview
    first = _apply(store, scope, batch_size=1)
    assert first["already_indexed"] == 1
    assert first["has_more"]
    gap = lexical.gap_generation(USER)
    assert gap is not None
    assert not lexical.search("orphan marker", USER, 5)
    second = _apply(store, scope, batch_size=1)
    assert second["already_indexed"] == 1
    assert second["has_more"]
    assert lexical.gap_generation(USER) == gap
    assert lexical.search("tail sentinel", USER, 5)
    final = _apply(store, scope, batch_size=1)
    assert final["coverage"] == "complete_proven_at_backfill"
    assert lexical.gap_generation(USER) is None
    assert lexical.search("tail sentinel", USER, 5)
    assert _canonical_rows(store) == before


def test_abandoned_native_lexical_marker_rebuilds_only_its_namespace(store, backend, monkeypatch):
    scope = _backfill(store)["collection_id"]
    assert _apply(store, scope)["coverage"] == "complete_proven_at_backfill"
    before = _canonical_rows(store)
    lexical = LexicalPassages(store, scope)
    lexical.remove("first", USER)
    assert all(row[0] != "first" for row in lexical.search("tail sentinel", USER, 5))

    def unavailable(_user_id):
        raise OSError("synthetic unavailable journal")

    marker_name = lexical_gap_collection_name(scope, USER)
    sibling_name = lexical_gap_collection_name(scope, "other")
    with _client(store) as client:
        index = _active_index(client)
        monkeypatch.setattr(index.lexical, "begin_pending", unavailable)
        assert index.begin_lexical_maintenance((USER, "other")) == {}
        marker_id = client.get_collection(name=marker_name).id
        sibling_id = client.get_collection(name=sibling_name).id
    assert lexical.gap_generation(USER) is None

    with _client(store) as client:
        index = _active_index(client)
        with dense_coverage() as coverage:
            index.search([[0.0, 1.0]], USER, 3, query="tail sentinel")
        assert coverage.public()["sparse_search"] == "incomplete"
    file_bytes = _bytes(store)
    preview = _backfill(store, batch_size=1)
    assert preview["progress"]["cursor"] == 0
    assert preview["lexical_repair_pending"] is True
    assert _bytes(store) == file_bytes

    first = _apply(store, scope, batch_size=1)
    assert first["has_more"] and first["lexical_repair_pending"]
    with _client(store) as client:
        assert client.get_collection(name=marker_name).id == marker_id
    assert any(row[0] == "first" for row in lexical.search("tail sentinel", USER, 5))
    final = _apply(store, scope)
    assert final["progress"]["checked"] == 3
    assert final["coverage"] == "complete_proven_at_backfill"
    assert final["lexical_repair_pending"] is False
    assert _canonical_rows(store) == before

    with _client(store) as client:
        assert client.get_collection(name=sibling_name).id == sibling_id
        index = _active_index(client)
        with dense_coverage() as coverage:
            index.search([[0.0, 1.0]], USER, 3, query="tail sentinel")
        assert coverage.public()["sparse_search"] == "ok"
        assert embedding_backfill.historical_embedding_coverage(
            store, index, USER,
        ) == "complete_proven_at_backfill"


def test_backfill_clears_abandoned_marker_for_an_empty_namespace(store, backend):
    scope = _backfill(store)["collection_id"]
    user_id = "abandoned_empty_namespace"
    marker_name = lexical_gap_collection_name(scope, user_id)
    with _client(store) as client:
        client.create_collection(marker_name, embedding_function=None)
    kwargs = {"collection": COLLECTION, "user_id": user_id, "model": MODEL, "model_digest": DIGEST}
    preview = run_embedding_backfill(store, **kwargs)
    assert preview["batch_candidates"] == 0
    assert preview["lexical_repair_pending"] and preview["has_more"]
    result = run_embedding_backfill(store, apply=True, expected_collection_id=scope, **kwargs)
    assert result["progress"]["complete"]
    assert not result["has_more"] and not result["lexical_repair_pending"]
    repeated = run_embedding_backfill(store, apply=True, expected_collection_id=scope, **kwargs)
    assert repeated["progress"] == result["progress"]
    assert not repeated["has_more"] and not repeated["lexical_repair_pending"]
    assert backend.calls == []
    with _client(store) as client:
        names = {item if isinstance(item, str) else item.name for item in client.list_collections()}
        assert marker_name not in names


def test_nonempty_native_marker_is_preserved(store, backend):
    scope = _backfill(store)["collection_id"]
    marker_name = lexical_gap_collection_name(scope, USER)
    with _client(store) as client:
        marker = client.create_collection(marker_name, embedding_function=None)
        marker.add(ids=["unexpected-record"], embeddings=[[1.0, 0.0]])
    with pytest.raises(BackfillError, match="marker changed or contains records"):
        _apply(store, scope)
    with _client(store) as client:
        assert client.get_collection(name=marker_name).get(include=[])["ids"] == ["unexpected-record"]
    assert backend.calls == []


@pytest.mark.parametrize("already_complete", [False, True])
def test_partial_dense_coverage_does_not_strand_sparse_repair(store, backend, already_complete):
    scope = _backfill(store)["collection_id"]
    with _client(store) as client:
        canonical = client.get_collection(COLLECTION, embedding_function=None)
        _insert(canonical, "blank", "  ")
        canonical.add(
            ids=["missing_text"], embeddings=[[1.0, 0.0]], metadatas=[{"user_id": USER}],
        )
    before = _canonical_rows(store)
    if already_complete:
        assert _apply(store, scope)["coverage"] == "partial"

    lexical = LexicalPassages(store, scope)
    lexical.mark_incomplete(USER)
    marker_name = lexical_gap_collection_name(scope, USER)
    with _client(store) as client:
        marker = client.create_collection(marker_name, embedding_function=None)
        marker_id = str(marker.id)
    if already_complete:
        # Reproduce a completed older receipt that still names both markers.
        checkpoint, = store.glob(".fidelis-embedding-backfill-*.json")
        receipt = json.loads(checkpoint.read_text())
        receipt["sparse_gap"] = lexical.gap_generation(USER)
        receipt["native_sparse_gap"] = marker_id
        checkpoint.write_text(json.dumps(receipt))

    before_apply_calls = list(backend.calls)
    result = _apply(store, scope)
    assert result["coverage"] == "partial"
    assert result["progress"]["complete"]
    assert result["progress"]["unindexable"] == 2
    assert not result["has_more"] and not result["lexical_repair_pending"]
    assert lexical.gap_generation(USER) is None
    if already_complete:
        assert result["batch_candidates"] == 0
        assert backend.calls == before_apply_calls
    with _client(store) as client:
        names = {item if isinstance(item, str) else item.name for item in client.list_collections()}
        assert marker_name not in names
        assert embedding_backfill.historical_embedding_coverage(
            store, _active_index(client), USER,
        ) == "partial"
    assert _canonical_rows(store) == before


def test_unreadable_lexical_file_is_preserved_for_scoped_recovery(store, backend):
    inspected = _backfill(store)
    scope = inspected["collection_id"]
    before = _canonical_rows(store)
    assert _apply(store, scope)["coverage"] == "complete_proven_at_backfill"
    lexical = LexicalPassages(store, scope)
    sidecar, = store.glob(".fidelis-lexical-*.sqlite3")
    assert inspected["lexical_sidecar"] == str(sidecar)
    sidecar.write_bytes(b"damaged synthetic lexical database")
    lexical.mark_incomplete(USER)
    with pytest.raises(sqlite3.DatabaseError):
        _apply(store, scope)
    assert sidecar.read_bytes() == b"damaged synthetic lexical database"
    preserved = store.parent / "preserved-damaged-lexical.sqlite3"
    sidecar.rename(preserved)
    assert _apply(store, scope)["coverage"] == "complete_proven_at_backfill"
    assert lexical.gap_generation(USER) is None
    assert lexical.search("tail sentinel", USER, 5)
    assert preserved.read_bytes() == b"damaged synthetic lexical database"
    assert _canonical_rows(store) == before


def test_conflict_and_identity_mismatch_cannot_commit(store, backend):
    collection_id = _backfill(store)["collection_id"]
    before = _bytes(store)
    with store_lease(store, exclusive=False):
        with pytest.raises(StoreBusyError):
            _backfill(store)
        with pytest.raises(StoreBusyError):
            _apply(store, collection_id)
    with pytest.raises(ValueError, match="requires the canonical collection ID"):
        _backfill(store, apply=True)
    with pytest.raises(BackfillError, match="does not match"):
        _apply(store, "wrong-collection")
    with pytest.raises(BackfillError, match="model digest differs"):
        _apply(store, collection_id, model_digest="c" * 64)
    assert backend.calls == []
    assert _bytes(store) == before

    journal = store / "chroma.sqlite3-wal"
    journal.write_bytes(b"uncheckpointed")
    with pytest.raises(BackfillError, match="active SQLite journal"):
        _backfill(store)
    assert journal.read_bytes() == b"uncheckpointed"


def test_server_entrypoint_holds_and_releases_store_lease(store, monkeypatch):
    from fidelis import server

    def serve(cfg, host, *, keep_lease):
        assert host == "127.0.0.1"
        assert cfg["store_path"] == str(store.resolve())
        assert not keep_lease.is_set()
        with pytest.raises(StoreBusyError), store_lease(store, exclusive=False):
            pytest.fail("the writable server must hold an exclusive lease")
        with pytest.raises(StoreBusyError):
            _backfill(store)

    monkeypatch.setattr(sys, "argv", ["fidelis-server"])
    monkeypatch.setattr(server, "load", lambda _path: {"store_path": str(store)})
    monkeypatch.setattr(server, "_serve", serve)
    server.main()
    assert _backfill(store)["coverage"] == "legacy_unverified"
    server.main()
    assert _backfill(store)["coverage"] == "legacy_unverified"


def test_preview_refuses_a_pending_canonical_queue_entry(store, backend):
    collection_id = _backfill(store)["collection_id"]
    with closing(sqlite3.connect(store / "chroma.sqlite3")) as con:
        con.execute(
            "INSERT INTO embeddings_queue(operation, topic, id) VALUES (?, ?, ?)",
            (0, f"persistent://default/default/{collection_id}", "pending"),
        )
        con.commit()
    before = _bytes(store)
    with pytest.raises(BackfillError, match="behind its write queue"):
        _backfill(store)
    assert _bytes(store) == before
    assert backend.calls == []


def test_deleted_passages_invalidate_complete_checkpoint(store, backend):
    inspected = _backfill(store)
    collection_id = inspected["collection_id"]
    complete = _apply(store, collection_id)
    assert complete["coverage"] == "complete_proven_at_backfill"
    with _client(store) as client:
        passages = client.get_collection(inspected["passage_collection"], embedding_function=None)
        passages.delete(where={"parent_id": "first"})
    assert _backfill(store)["coverage"] == "legacy_unverified"
    repaired = _apply(store, collection_id)
    assert repaired["coverage"] == "complete_proven_at_backfill"
    assert repaired["indexed"] == 1
    assert repaired["already_indexed"] == 2


def test_restarts_reuse_committed_passages_without_checkpoint(store, backend, monkeypatch):
    inspected = _backfill(store)
    with monkeypatch.context() as patch:
        def fail_checkpoint(*args):
            raise OSError("synthetic interruption")

        patch.setattr(embedding_backfill, "_save_progress", fail_checkpoint)
        with pytest.raises(OSError, match="synthetic interruption"):
            _apply(store, inspected["collection_id"], batch_size=1)

    calls = list(backend.calls)
    result = _apply(store, inspected["collection_id"], batch_size=1)
    assert result["already_indexed"] == 1
    assert result["indexed"] == 0
    assert result["progress"]["checked"] == 1
    assert backend.calls == calls


def test_changed_digest_cannot_stage_passages(store, backend):
    inspected = _backfill(store)
    backend.retag_during_embed = True
    result = _apply(store, inspected["collection_id"], batch_size=1)
    assert result["failure"] == {"record_id": "first", "kind": "EmbeddingModelChanged"}
    assert result["progress"]["checked"] == 0
    backend.digest = DIGEST
    backend.retag_during_embed = False
    result = _apply(store, inspected["collection_id"], batch_size=1)
    assert result["indexed"] == 1
    assert result["already_indexed"] == 0


def test_cli_requires_target_and_reports_structured_progress(store, backend, monkeypatch, capsys):
    argv = [
        "fidelis", "embedding-backfill",
        "--store", str(store), "--collection", COLLECTION, "--user-id", USER,
        "--model", MODEL, "--model-digest", DIGEST, "--batch-size", "1",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    main()
    inspection = json.loads(capsys.readouterr().out)
    assert inspection["mode"] == "inspect"
    backend.fail_on = "original line"
    monkeypatch.setattr(sys, "argv", argv + ["--apply", "--expect-collection-id", inspection["collection_id"]])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1
    failure = json.loads(capsys.readouterr().out)
    assert failure["failure"]["kind"] == "TimeoutError"
    assert failure["progress"]["cursor"] == 0
