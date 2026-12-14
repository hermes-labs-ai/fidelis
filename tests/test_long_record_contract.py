"""Long-record write and recall against real Chroma with an offline embedder."""

from __future__ import annotations

import io
import json
import random
import urllib.request
from types import SimpleNamespace

import pytest

from fidelis import budget, degrade, server
from fidelis.embedding_windows import configure_ollama_embeddings
from fidelis.passage_index import _CANONICAL_MODEL, PassageIndex, passage_index
from fidelis.relation_envelope import FEATURE_ENV

USER = "field-notes"
OTHER_USER = "other-field-notes"
COLLECTION = "long-record-contract"
MODEL = "test-context-bounded"
OLLAMA_URL = "http://127.0.0.1:9"
SOURCE = "synthetic expedition log"

# The shared lead-in exceeds every prefix the old write path tried. The
# subjects of the questions are absent from the stored evidence, so lexical
# matching cannot pass the semantic assertions on its own.
PREFIX = "  \n" + ("The équipe recorded wind speed and cloud cover.\n" * 180)
CAVE_EVIDENCE = "The deepest limestone aquifer is the winter refuge."
MARSH_EVIDENCE = "The brackish estuary is the nursery habitat."
FOREST_EVIDENCE = "The rhododendron thickets provide summer shade."
CAVE_QUERY = "Which shelter do the blindfish prefer?"
MARSH_QUERY = "Where do the first-year mudskippers overwinter?"
FOREST_QUERY = "What covers the saplings in July?"
LEGACY_TEXT = "The amphibian survey remains inconclusive."
LEGACY_QUERY = "What did the amphibian survey conclude?"


class BoundedEmbedder:
    """A semantic mapping with a hard input limit and a controllable outage."""

    def __init__(self):
        self.config = SimpleNamespace(model=MODEL, embedding_dims=4)
        self.client = SimpleNamespace(embed=self.embed_batch, list=self.list_models)
        self.fail_on = None
        self.digest = "synthetic-revision"
        self.semantic_vectors = {}

    def list_models(self):
        return {"models": [{"model": MODEL, "name": MODEL, "digest": self.digest}]}

    def embed(self, text, memory_action=None):
        return self.embed_input(text)

    def embed_input(self, text):
        from ollama import ResponseError

        if len(text) > 2000:
            raise ResponseError("the input length exceeds the context length", 400)
        if self.fail_on and self.fail_on in text:
            raise ConnectionError("simulated embedding outage")
        for marker, vector in self.semantic_vectors.items():
            if marker in text:
                return vector
        if "aquifer" in text or "blindfish" in text:
            return [1.0, 0.0, 0.0, 0.0]
        if "estuary" in text or "mudskippers" in text:
            return [0.0, 1.0, 0.0, 0.0]
        if "rhododendron" in text or "saplings" in text:
            return [0.0, 0.0, 1.0, 0.0]
        if "amphibian" in text:
            return [0.5, 0.5, 0.5, 0.5]
        return [0.0, 0.0, 0.0, 1.0]

    def embed_batch(self, *, model, input, truncate=False):
        assert model == MODEL
        assert truncate is False
        texts = [input] if isinstance(input, str) else input
        return {"embeddings": [self.embed_input(text) for text in texts]}


class Harness:
    def __init__(self, memory, cfg):
        self.memory = memory
        self.handlers = {
            name: server.make_handler(memory, {**cfg, "user_id": name})
            for name in (USER, OTHER_USER)
        }

    def post(self, endpoint, *, namespace=USER, **body):
        request_body = json.dumps(body).encode()
        handler_cls = self.handlers[namespace]
        handler = handler_cls.__new__(handler_cls)
        handler.path = endpoint
        handler.command = "POST"
        handler.headers = {"Content-Length": str(len(request_body))}
        handler.rfile = io.BytesIO(request_body)
        handler.wfile = io.BytesIO()
        status_codes = []
        handler.send_response = status_codes.append
        handler.send_header = lambda *_: None
        handler.end_headers = lambda: None
        handler.do_POST()
        assert len(status_codes) == 1
        return status_codes[0], json.loads(handler.wfile.getvalue())

    def ok(self, endpoint, **body):
        status, response = self.post(endpoint, **body)
        assert status == 200, (endpoint, status, response)
        return response

    def store(self, text, **body):
        response = self.ok("/store", text=text, **body)
        assert response["status"] == "stored", response.get("reason", response["status"])
        return response

    def recall(self, endpoint, query, *, limit=10, **body):
        return self.ok(endpoint, text=query, limit=limit, top_k=limit, **body)["memories"]


@pytest.fixture
def harness(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("FIDELIS_QUEUE_DIR", str(tmp_path / "queue"))
    monkeypatch.setenv("FIDELIS_RETRIEVAL_TELEMETRY", "0")
    monkeypatch.setenv("MEM0_TELEMETRY", "False")
    monkeypatch.setenv("ANONYMIZED_TELEMETRY", "False")
    monkeypatch.setenv("COGITO_TEMPORAL_V1", "1")
    monkeypatch.delenv(FEATURE_ENV, raising=False)
    monkeypatch.delenv("COGITO_SITE_PACKAGES", raising=False)

    from mem0 import Memory
    from mem0.vector_stores.chroma import ChromaDB

    store_path = tmp_path / "store"
    embedder = BoundedEmbedder()
    memory = SimpleNamespace(
        embedding_model=embedder,
        vector_store=ChromaDB(collection_name=COLLECTION, path=str(store_path)),
        add=lambda *args, **kwargs: {"results": []},
    )
    monkeypatch.setattr(Memory, "from_config", lambda cfg: memory)

    def ollama_transport(request, *, timeout):
        assert request.full_url == f"{OLLAMA_URL}/api/embed"
        data = json.loads(request.data)
        result = {"embeddings": [embedder.embed_input(t) for t in data["input"]]}
        return io.BytesIO(json.dumps(result).encode())

    monkeypatch.setattr(urllib.request, "urlopen", ollama_transport)
    cfg = {
        "user_id": USER,
        "collection": COLLECTION,
        "store_path": str(store_path),
        "recall_limit": 25,
        "ephemera_filter": False,
        "supersession_pointers_path": None,
        "ollama_url": OLLAMA_URL,
        "embed_model": MODEL,
        "llm_model": "unused",
        "filter_endpoint": "",
    }
    degrade.configure_temporal(store_path, cfg)
    try:
        yield Harness(server._boot(cfg), cfg)
    finally:
        degrade.configure_temporal(None)


@pytest.mark.parametrize("endpoint", ["/query", "/recall", "/recall_b", "/recall_hybrid"])
def test_semantic_recall_recovers_distinct_late_evidence_once(harness, endpoint):
    cave_text = (
        PREFIX
        + FOREST_EVIDENCE
        + "\n"
        + PREFIX
        + CAVE_EVIDENCE
        + "\n"
        + PREFIX
        + CAVE_EVIDENCE
        + "  \n"
    )
    marsh_text = PREFIX + MARSH_EVIDENCE
    cave = harness.store(cave_text, source=SOURCE)
    marsh = harness.store(marsh_text)
    decoy = harness.store(LEGACY_TEXT)
    foreign = harness.store(PREFIX + CAVE_EVIDENCE, namespace=OTHER_USER)

    for query, expected, text, evidence in (
        (CAVE_QUERY, cave, cave_text, CAVE_EVIDENCE),
        (MARSH_QUERY, marsh, marsh_text, MARSH_EVIDENCE),
        (FOREST_QUERY, cave, cave_text, FOREST_EVIDENCE),
    ):
        hits = harness.recall(endpoint, query, limit=3)
        ids = [item["id"] for item in hits]
        assert ids and ids[0] == expected["id"], ids
        assert len(ids) == len(set(ids))
        assert set(ids) == {cave["id"], marsh["id"], decoy["id"]}
        assert hits[0]["text"] == text
        spans = hits[0]["matched_spans"]
        assert any(evidence in span["text"] for span in spans)
        for span in spans:
            assert 0 <= span["start"] < span["end"] <= len(text)
            assert span["text"] == text[span["start"] : span["end"]]

    stored = harness.ok("/get", id=cave["id"])
    assert stored["text"] == cave_text
    assert stored["source"] == SOURCE
    assert stored["recorded_at"] == cave["recorded_at"]
    status, _ = harness.post("/get", id=foreign["id"])
    assert status == 404
    recent = harness.ok("/recent", limit=20)["records"]
    assert sorted(row["id"] for row in recent) == sorted([cave["id"], marsh["id"], decoy["id"]])


def test_seeded_marker_positions_preserve_canonical_unicode(harness):
    rng = random.Random(7325)
    embedder = harness.memory.embedding_model
    filler_line = "Clouds and rain over the field site. E\u0301coute. 🪶\n"

    def filler(size):
        return (filler_line * (size // len(filler_line) + 1))[:size]

    def nonce():
        return "".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=7))

    locations = (
        (rng.randrange(20, 80), rng.randrange(8000, 9000)),
        (rng.randrange(3940, 3980), rng.randrange(7000, 8000)),
        (rng.randrange(10100, 11500), rng.randrange(0, 20)),
    )
    cases = []
    for axis, (before, after) in enumerate(locations):
        marker = (
            f"météore-cafe\u0301-海🪸-{nonce()}-observations-données-association-{nonce()}-preuve"
        )
        query = f"Which specimen matches label {nonce()}?"
        vector = [float(axis == i) for i in range(4)]
        embedder.semantic_vectors[marker] = vector
        embedder.semantic_vectors[query] = vector
        # The middle occurrence straddles a nominal bounded-span edge.
        text = "\n" + filler(before) + marker + filler(after) + "  \n"
        cases.append((query, text, harness.store(text)["id"]))

    distractors = [
        harness.store(f"The amphibian field observation is cataloged as {nonce()}.")["id"]
        for _ in range(2)
    ]
    expected_ids = {record_id for _, _, record_id in cases} | set(distractors)
    for query, text, record_id in cases:
        hits = harness.recall("/query", query, limit=len(expected_ids))
        ids = [hit["id"] for hit in hits]
        assert ids and ids[0] == record_id, ids
        assert len(ids) == len(expected_ids)
        assert set(ids) == expected_ids
        assert hits[0]["text"].encode("utf-8") == text.encode("utf-8")


@pytest.mark.parametrize("endpoint", ["/query", "/recall", "/recall_hybrid"])
def test_temporal_filters_use_canonical_long_records(harness, endpoint):
    first = harness.store(PREFIX + CAVE_EVIDENCE, source=SOURCE, valid_from="2020-01-02")
    second_text = PREFIX + CAVE_EVIDENCE + " The protected habitat now includes nearby springs."
    second = harness.store(second_text, supersedes=[first["id"]])

    current = harness.recall(endpoint, CAVE_QUERY)
    assert [hit["id"] for hit in current] == [second["id"], first["id"]]
    assert current[0]["text"] == second_text
    assert current[0]["temporal"]["status"] == "current"
    assert current[1]["temporal"]["status"] == "superseded"
    assert current[1]["temporal"]["superseded_by"] == [second["id"]]

    history = harness.recall(endpoint, CAVE_QUERY, as_of=first["recorded_at"])
    assert [hit["id"] for hit in history] == [first["id"]]
    assert history[0]["text"] == PREFIX + CAVE_EVIDENCE
    assert history[0]["temporal"]["status"] == "current"
    assert history[0]["temporal"]["recorded_at"] == first["recorded_at"]
    assert history[0]["temporal"]["valid_from"] == first["valid_from"]


def test_legacy_vector_remains_recallable_alongside_new_long_record(harness):
    memory = harness.memory
    memory.vector_store.insert(
        vectors=[memory.embedding_model.embed(LEGACY_TEXT)],
        payloads=[{"data": LEGACY_TEXT, "user_id": USER}],
        ids=["old-vector-only"],
    )
    harness.store(PREFIX + CAVE_EVIDENCE)

    hit, *_ = harness.recall("/query", LEGACY_QUERY)
    assert hit["id"] == "old-vector-only"
    assert hit["text"] == LEGACY_TEXT
    assert hit["temporal"]["recorded_at_known"] is False


def test_add_verbatim_fallback_indexes_late_evidence(harness):
    harness.store(LEGACY_TEXT)
    text = PREFIX + CAVE_EVIDENCE
    added = harness.ok("/add", text=text)

    assert added["status"] == "stored"
    assert added["degraded"] == "verbatim-fallback-empty-extraction"
    assert added["embedding_coverage"] == "verified_at_write"
    hits = harness.recall("/query", CAVE_QUERY, limit=1)
    assert [hit["id"] for hit in hits] == [added["id"]]
    assert hits[0]["text"] == text


def test_late_embedding_failure_queues_and_replay_recovers_late_evidence(harness):
    baseline = harness.store(LEGACY_TEXT)
    memory = harness.memory
    text = PREFIX + CAVE_EVIDENCE
    memory.embedding_model.fail_on = "aquifer"

    response = harness.ok("/store", text=text, source=SOURCE)
    assert response["status"] == "queued"
    assert response["queued_total"] == 1
    status, _ = harness.post("/get", id=response["id"])
    assert status == 404
    hits = harness.recall("/query", CAVE_QUERY)
    assert [hit["id"] for hit in hits] == [baseline["id"]]

    memory.embedding_model.fail_on = None
    replay = degrade.replay_queue(memory, USER)
    assert replay["replayed"] == 1
    assert replay["remaining"] == 0
    hits = harness.recall("/query", CAVE_QUERY)
    assert [hit["id"] for hit in hits] == [response["id"], baseline["id"]]
    assert hits[0]["text"] == text
    stored = harness.ok("/get", id=response["id"])
    assert stored["source"] == SOURCE
    assert stored["text"] == text


def test_corrupt_lexical_store_does_not_block_canonical_write_or_replay(harness):
    harness.store(LEGACY_TEXT)
    memory = harness.memory
    index = passage_index(memory)
    index.lexical._path(USER).write_bytes(b"broken sqlite file")

    text = PREFIX + CAVE_EVIDENCE
    stored = harness.store(text)
    assert stored["queued_total"] == 0
    assert harness.ok("/get", id=stored["id"])["text"] == text
    recalled = harness.ok("/query", text=CAVE_QUERY, limit=1)
    assert recalled["memories"][0]["id"] == stored["id"]
    assert recalled["retrieval_coverage"]["candidate_search"] == "ok"
    assert recalled["retrieval_coverage"]["sparse_search"] == "failed"
    assert recalled["retrieval_coverage"]["query_coverage"] == "partial"

    replay_text = PREFIX + MARSH_EVIDENCE
    memory.embedding_model.fail_on = "estuary"
    queued = harness.ok("/store", text=replay_text)
    assert queued["status"] == "queued"
    memory.embedding_model.fail_on = None
    replayed = degrade.replay_queue(memory, USER)
    assert replayed["replayed"] == 1 and replayed["remaining"] == 0
    assert harness.ok("/get", id=queued["id"])["text"] == replay_text
    assert harness.recall("/query", MARSH_QUERY, limit=1)[0]["id"] == queued["id"]


def test_skipped_lexical_write_reports_incomplete_after_reopen(harness, monkeypatch):
    harness.store(PREFIX + CAVE_EVIDENCE)
    memory = harness.memory
    index = passage_index(memory)

    def refuse(*args, **kwargs):
        raise PermissionError("synthetic read-only postings")

    monkeypatch.setattr(index.lexical, "replace", refuse)
    second = harness.store(PREFIX + MARSH_EVIDENCE)
    assert index.lexical.gap_generation(USER) is not None

    reopened = PassageIndex(index.vector_store, index.windows)
    assert reopened.lexical.search("limestone aquifer", USER, 5)
    memory.vector_store.passage_index = reopened
    recall = harness.ok("/query", text=MARSH_QUERY, limit=1)
    assert recall["memories"][0]["id"] == second["id"]
    assert recall["retrieval_coverage"]["sparse_search"] == "incomplete"
    assert recall["retrieval_coverage"]["query_coverage"] == "partial"


def test_lexical_maintenance_failure_does_not_block_dense_update_delete_or_reset(
    harness, monkeypatch,
):
    memory = harness.memory
    first_text = PREFIX + CAVE_EVIDENCE
    first = harness.store(first_text)
    index = passage_index(memory)
    record_id = first["id"]
    original = {"data": first_text, "user_id": USER}

    def refuse(*args, **kwargs):
        raise PermissionError("synthetic unwritable postings")

    monkeypatch.setattr(index.lexical, "replace", refuse)
    replacement = PREFIX + MARSH_EVIDENCE
    memory.vector_store.update(record_id, payload={"data": replacement})
    assert index.window_count(record_id, original) is None
    assert harness.ok("/get", id=record_id)["text"] == replacement
    assert harness.recall("/query", MARSH_QUERY, limit=1)[0]["id"] == record_id

    monkeypatch.setattr(index.lexical, "remove", refuse)
    memory.vector_store.delete(record_id)
    assert index.collection.count() == 0
    assert harness.post("/get", id=record_id)[0] == 404
    assert not harness.recall("/query", CAVE_QUERY)

    monkeypatch.setattr(index.lexical, "drop", refuse)
    memory.vector_store.reset()
    assert passage_index(memory).collection_name != index.collection_name
    new = harness.store(PREFIX + FOREST_EVIDENCE)
    assert harness.recall("/query", FOREST_QUERY, limit=1)[0]["id"] == new["id"]


def test_failed_required_dense_passage_write_queues_without_starting_lexical_work(
    harness, monkeypatch,
):
    memory = harness.memory
    index = passage_index(memory)

    def refuse(*args, **kwargs):
        raise ConnectionError("synthetic mandatory passage index failure")

    monkeypatch.setattr(index.collection, "upsert", refuse)
    queued = harness.ok("/store", text=PREFIX + CAVE_EVIDENCE)
    assert queued["status"] == "queued"
    assert harness.post("/get", id=queued["id"])[0] == 404
    assert index.collection.count() == 0
    assert not index.lexical.exists(USER)
    assert index.lexical.gap_generation(USER) is None


@pytest.mark.parametrize("operation", ["insert", "update", "delete"])
def test_postcommit_interruption_preserves_scoped_sparse_gap(harness, monkeypatch, operation):
    memory = harness.memory
    index = passage_index(memory)
    baseline = harness.store(PREFIX + CAVE_EVIDENCE)
    record_id = baseline["id"]
    text = PREFIX + MARSH_EVIDENCE

    def stop_after_canonical_commit(*args, **kwargs):
        raise SystemExit("simulated interruption before lexical maintenance")

    with monkeypatch.context() as interrupted, pytest.raises(SystemExit):
        if operation == "delete":
            interrupted.setattr(index, "_remove_lexical", stop_after_canonical_commit)
            memory.vector_store.delete(record_id)
        elif operation == "update":
            interrupted.setattr(index, "_stage_lexical", stop_after_canonical_commit)
            memory.vector_store.update(record_id, payload={"data": text})
        else:
            interrupted.setattr(index, "_stage_lexical", stop_after_canonical_commit)
            record_id = "interrupted-write"
            memory.vector_store.insert(
                ids=[record_id], vectors=[memory.embedding_model.embed(text)],
                payloads=[{"data": text, "user_id": USER}],
            )

    token, = index.lexical._pending_paths(USER)
    assert not token.read_bytes() and USER not in token.name
    reopened = PassageIndex(index.vector_store, index.windows)
    memory.vector_store.passage_index = reopened
    if operation == "delete":
        assert harness.post("/get", id=record_id)[0] == 404
    else:
        assert harness.ok("/get", id=record_id)["text"] == text
        assert harness.recall("/query", MARSH_QUERY, limit=1)[0]["id"] == record_id
    coverage = harness.ok("/query", text=MARSH_QUERY)["retrieval_coverage"]
    assert coverage["sparse_search"] == "incomplete"
    assert coverage["query_coverage"] == "partial"
    harness.store(PREFIX + FOREST_EVIDENCE)
    assert list(reopened.lexical._pending_paths(USER)) == [token]
    assert reopened.lexical.gap_generation(OTHER_USER) is None


def test_unavailable_pending_directory_has_native_noncanonical_fallback(harness, monkeypatch):
    index = passage_index(harness.memory)

    def refuse(*args, **kwargs):
        raise PermissionError("synthetic marker write denial")

    monkeypatch.setattr(index.lexical, "begin_pending", refuse)
    stored = harness.store(PREFIX + CAVE_EVIDENCE)
    assert index.lexical.gap_generation(USER) is None
    assert harness.ok("/get", id=stored["id"])["text"] == PREFIX + CAVE_EVIDENCE
    harness.memory.vector_store.passage_index = PassageIndex(index.vector_store, index.windows)
    coverage = harness.ok("/query", text=CAVE_QUERY)["retrieval_coverage"]
    assert coverage["sparse_search"] == "incomplete"
    assert coverage["query_coverage"] == "partial"


@pytest.mark.parametrize("canonical_commits", [False, True])
def test_canonical_insert_exception_retains_pending_only_if_parent_may_have_landed(
    harness, monkeypatch, canonical_commits,
):
    memory = harness.memory
    index = passage_index(memory)
    native_insert = index.vector_store.insert
    record_id = "ambiguous-canonical"
    text = PREFIX + CAVE_EVIDENCE

    def fail_insert(*args, **kwargs):
        assert index.lexical.gap_generation(USER) is not None
        if canonical_commits:
            native_insert(*args, **kwargs)
        raise ConnectionError("synthetic canonical write exception")

    monkeypatch.setattr(index.vector_store, "insert", fail_insert)
    with pytest.raises(ConnectionError):
        memory.vector_store.insert(
            ids=[record_id], vectors=[memory.embedding_model.embed(text)],
            payloads=[{"data": text, "user_id": USER}],
        )

    assert (memory.vector_store.get(record_id) is not None) is canonical_commits
    assert (index.lexical.gap_generation(USER) is not None) is canonical_commits
    assert not index.lexical.exists(USER)


def test_query_execution_and_historical_scope_coverage_are_independent(harness):
    memory = harness.memory
    index = passage_index(memory)
    index.vector_store.insert(
        vectors=[[1.0, 0.0, 0.0, 0.0]],
        payloads=[{"data": LEGACY_TEXT, "user_id": OTHER_USER}], ids=["foreign-legacy"],
    )
    text = PREFIX + CAVE_EVIDENCE
    stored = harness.store(text)
    assert stored["embedding_coverage"] == "verified_at_write"
    fresh = harness.ok("/query", text=CAVE_QUERY)
    assert fresh["memories"][0]["id"] == stored["id"]
    assert fresh["retrieval_coverage"]["query_coverage"] == "complete"
    assert fresh["retrieval_coverage"]["historical_index"] == "legacy_unverified"
    assert fresh["retrieval_coverage"]["aggregate_coverage"] == "partial"
    index.vector_store.insert(
        vectors=[[0.0, 0.0, 0.0, 1.0]],
        payloads=[{"data": LEGACY_TEXT, "user_id": USER}], ids=["external-writer"],
    )
    assert harness.ok("/query", text=CAVE_QUERY)["retrieval_coverage"]["aggregate_coverage"] == "partial"

    memory.vector_store.passage_index = PassageIndex(index.vector_store, index.windows)
    reopened = harness.ok("/query", text=CAVE_QUERY)
    assert reopened["memories"][0]["text"] == text
    assert reopened["retrieval_coverage"]["query_coverage"] == "partial"
    assert reopened["retrieval_coverage"]["canonical_embedding"] == "unverified"
    assert reopened["retrieval_coverage"]["historical_index"] == "legacy_unverified"
    assert reopened["retrieval_coverage"]["aggregate_coverage"] == "partial"


@pytest.mark.parametrize("prefix", ["", PREFIX])
def test_verified_stable_id_retry_relearns_after_model_revision_changes(harness, monkeypatch, prefix):
    monkeypatch.setenv(FEATURE_ENV, "1")
    record_id = "verbatim-model-transition"
    text = prefix + CAVE_EVIDENCE
    harness.store(text, id=record_id)
    memory = harness.memory
    old_index = passage_index(memory)
    native = old_index.vector_store.collection
    before = native.get(ids=[record_id], include=["metadatas", "embeddings"])

    memory.embedding_model.digest = "updated-revision"
    windows = configure_ollama_embeddings(memory.embedding_model)
    current = PassageIndex(old_index.vector_store, windows)
    memory.vector_store.passage_index = current
    assert current.collection_name != old_index.collection_name
    payload = before["metadatas"][0]
    assert current.window_count(record_id, payload) is None
    status = harness.ok("/query", text=CAVE_QUERY)["retrieval_coverage"]
    assert status["query_coverage"] == "partial"
    assert status["canonical_embedding"] == "unverified"
    assert status["aggregate_coverage"] == "partial"

    retry = harness.ok("/store", text=text, id=record_id)
    assert retry["status"] == "duplicate" and retry["id"] == record_id
    assert retry["embedding_coverage"] == "verified_at_write"
    assert current.window_count(record_id, payload) is not None
    hits = harness.recall("/query", CAVE_QUERY, limit=1)
    assert hits[0]["id"] == record_id and hits[0]["text"] == text
    assert any(CAVE_EVIDENCE in span["text"] for span in hits[0]["matched_spans"])
    after = native.get(ids=[record_id], include=["metadatas", "embeddings"])
    assert before["metadatas"] == after["metadatas"]
    assert list(map(list, before["embeddings"])) == list(map(list, after["embeddings"]))


def test_short_lexical_scope_ignores_foreign_long_records_and_model_revision(harness):
    lexical = harness.store("The confirmation code is meteorquartz.")
    semantic = harness.store(CAVE_EVIDENCE)
    memory = harness.memory
    index = passage_index(memory)
    assert index.collection.count() == 0

    def lookup():
        result = harness.ok("/query", text="Where is meteorquartz?", limit=2)
        assert result["retrieval_coverage"]["sparse_search"] == "ok"
        assert result["memories"][0]["id"] == lexical["id"]
        assert result["memories"][0]["matched_spans"][0]["source"] == "lexical"
        assert harness.recall("/query", CAVE_QUERY, limit=1)[0]["id"] == semantic["id"]
        return ([
            (item["id"], item["text"], item["score"], item.get("score_source"), item.get("matched_spans"))
            for item in result["memories"]
        ], result["retrieval_coverage"])

    original = lookup()
    foreign = harness.ok(
        "/store", namespace=OTHER_USER, text=PREFIX + "A foreign team uses meteorquartz.",
    )
    assert index.collection.count() > 0
    assert lookup() == original
    ids = {item[0] for item in original[0]}
    assert ids == {lexical["id"], semantic["id"]}
    assert foreign["id"] not in ids

    memory.embedding_model.digest = "rotated"
    windows = configure_ollama_embeddings(memory.embedding_model)
    current = PassageIndex(index.vector_store, windows)
    memory.vector_store.passage_index = current
    assert current.collection.count() == 0
    rotated = harness.ok("/query", text="Where is meteorquartz?", limit=2)
    assert [item["id"] for item in rotated["memories"]] == [lexical["id"]]
    assert rotated["memories"][0]["score_source"] == "lexical"
    assert rotated["retrieval_coverage"]["canonical_embedding"] == "unverified"
    assert not harness.recall("/query", CAVE_QUERY)


def test_guarded_writes_rank_only_matching_same_dimension_embeddings(harness, monkeypatch):
    monkeypatch.setenv(FEATURE_ENV, "1")
    memory = harness.memory
    budget.configure(memory, {
        "store_path": memory.vector_store.client.get_settings().persist_directory,
        "collection": COLLECTION,
    }, degrade._queue_dir())
    old = harness.store(CAVE_EVIDENCE, id="old-model")
    assert memory.vector_store.get(old["id"]).payload[_CANONICAL_MODEL] == "synthetic-revision"

    previous = passage_index(memory)
    memory.embedding_model.digest = "replacement-revision"
    memory.embedding_model.semantic_vectors["rhododendron"] = [0.8, 0.2, 0.0, 0.0]
    windows = configure_ollama_embeddings(memory.embedding_model)
    index = PassageIndex(previous.vector_store, windows)
    memory.vector_store.passage_index = index
    new = harness.store(FOREST_EVIDENCE, id="new-model")
    native = index.vector_store.collection
    assert native.get(ids=[new["id"]])["metadatas"][0][_CANONICAL_MODEL] == "replacement-revision"

    # The old model's vector is a numerically perfect match for the new
    # query. Neither normal ANN nor exact rescue may rank it.
    for limit in (1, 5):
        response = harness.ok("/query", text=CAVE_QUERY, limit=limit)
        assert [item["id"] for item in response["memories"]] == [new["id"]]
        assert response["retrieval_coverage"]["canonical_embedding"] == "unverified"
    query_vector = memory.embedding_model.embed(CAVE_QUERY)
    inferred_context = memory.vector_store.search(CAVE_QUERY, query_vector, filters={"user_id": USER})
    assert [item.id for item in inferred_context] == [new["id"]]
    assert memory.vector_store.get(old["id"]).payload["data"] == CAVE_EVIDENCE

    _, guard = memory._fidelis_budget.guard(memory)
    guard.update(old["id"], payload={"source": "metadata-only", _CANONICAL_MODEL: "replacement-revision"})
    assert native.get(ids=[old["id"]])["metadatas"][0][_CANONICAL_MODEL] == "synthetic-revision"
    guard.update(old["id"], payload={"data": MARSH_EVIDENCE})
    updated = native.get(ids=[old["id"]], include=["metadatas", "embeddings"])
    assert updated["metadatas"][0][_CANONICAL_MODEL] == "replacement-revision"
    assert updated["metadatas"][0]["data"] == MARSH_EVIDENCE
    assert list(updated["embeddings"][0]) == [0.0, 1.0, 0.0, 0.0]
    assert harness.recall("/query", MARSH_QUERY, limit=1)[0]["id"] == old["id"]
    assert not guard.unknown and not memory._fidelis_budget.uncertain.exists()

    guard.update(old["id"], vector=[1.0, 0.0, 0.0, 0.0])
    assert native.get(ids=[old["id"]])["metadatas"][0][_CANONICAL_MODEL] == ""
    assert [item["id"] for item in harness.recall("/query", CAVE_QUERY, limit=5)] == [new["id"]]


def test_scoped_lexical_hit_survives_canonical_dimension_mismatch(harness, monkeypatch):
    record = harness.store("The confirmation code is meteorquartz.")
    memory = harness.memory
    index = passage_index(memory)
    embedder = memory.embedding_model
    prior_embed = embedder.client.embed

    def embed(**kwargs):
        return {"embeddings": [vector[:3] for vector in prior_embed(**kwargs)["embeddings"]]}

    monkeypatch.setattr(embedder.client, "embed", embed)
    embedder.digest = "new-dimensions"
    windows = configure_ollama_embeddings(embedder)
    memory.vector_store.passage_index = PassageIndex(index.vector_store, windows)
    result = harness.ok("/query", text="Where is meteorquartz?", limit=1)
    assert result["memories"][0]["id"] == record["id"]
    assert result["memories"][0]["score_source"] == "lexical"
    coverage = result["retrieval_coverage"]
    assert coverage["canonical_embedding"] == "incompatible"
    assert coverage["sparse_search"] == "ok"
    assert coverage["query_coverage"] == "partial"


@pytest.mark.parametrize("failure", ["open", "count", "exact", "ann", "shadow"])
def test_unavailable_passage_sibling_preserves_canonical_recall(harness, monkeypatch, failure):
    expected = harness.store(CAVE_EVIDENCE)
    harness.store(PREFIX + MARSH_EVIDENCE)
    memory = harness.memory
    index = passage_index(memory)

    def unavailable(*args, **kwargs):
        raise ConnectionError("synthetic sibling unavailable")

    if failure == "open":
        monkeypatch.setattr(index.vector_store.client, "get_or_create_collection", unavailable)
        memory.vector_store.passage_index = PassageIndex(index.vector_store, index.windows)
        queued = harness.ok("/store", text=PREFIX + FOREST_EVIDENCE)
        assert queued["status"] == "queued"
        assert "embedding_coverage" not in queued
        assert harness.post("/get", id=queued["id"])[0] == 404
    elif failure == "count":
        monkeypatch.setattr(index.collection, "count", unavailable)
    elif failure == "exact":
        monkeypatch.setattr(index, "_exact_passages", unavailable)
    elif failure == "ann":
        monkeypatch.setattr(index.collection, "count", lambda: 1000)
        monkeypatch.setattr(index.collection, "query", unavailable)
    else:
        monkeypatch.setattr(index, "_shadowed", unavailable)

    result = harness.ok("/query", text=CAVE_QUERY, limit=1)
    assert result["memories"][0]["id"] == expected["id"]
    assert result["retrieval_coverage"]["candidate_search"] == "ok"
    assert result["retrieval_coverage"]["passage_search"] == "unavailable"
    assert result["retrieval_coverage"]["query_coverage"] == "partial"


@pytest.mark.parametrize(
    ("endpoint", "force_timeout"),
    [("/recall", False), ("/recall", True), ("/recall_b", False), ("/recall_hybrid", False)],
)
def test_legacy_routes_admit_late_passages(harness, monkeypatch, endpoint, force_timeout):
    if force_timeout:
        from concurrent.futures import Future, TimeoutError

        waiting = Future()
        waiting.set_exception(TimeoutError())
        monkeypatch.setattr(server._RECALL_POOL, "submit", lambda *args, **kwargs: waiting)

    text = PREFIX + CAVE_EVIDENCE
    target = harness.store(text)
    for number in range(24):
        harness.store(f"{LEGACY_TEXT} Field reference {number}.")

    response = harness.ok(endpoint, text=CAVE_QUERY, limit=1, top_k=1)
    assert response["memories"][0]["id"] == target["id"]
    assert response["memories"][0]["text"] == text
    if force_timeout:
        assert response["method"] == "vector-only-fallback"
