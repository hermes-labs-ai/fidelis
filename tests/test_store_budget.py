"""Capacity and partial extraction on synthetic stores; no model or owner data."""

from __future__ import annotations

import argparse
import io
import json
import multiprocessing
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from fidelis import budget, cli, degrade, mcp_server, server
from tests.test_write_fallback_contract import _post_to_handler


class Store:
    def __init__(self):
        self.rows = {}
        self.vectors = {}
        self.collection = SimpleNamespace(count=lambda: len(self.rows), get=self.full_get)

    def full_get(self, *, ids, include):
        found = [rid for rid in ids if rid in self.rows]
        return {"ids": found, "metadatas": [self.rows[rid] for rid in found],
                "embeddings": [self.vectors.get(rid, [1.0, 0.0, 0.0]) for rid in found]}

    def insert(self, *, vectors, ids, payloads):
        for rid, payload, vector in zip(ids, payloads, vectors):
            self.rows.setdefault(rid, dict(payload))
            self.vectors.setdefault(rid, list(vector))

    def get(self, vector_id):
        payload = self.rows.get(vector_id)
        return SimpleNamespace(payload=payload) if payload is not None else None

    def search(self, **kwargs):
        return [SimpleNamespace(id=rid, payload=p) for rid, p in self.rows.items()]

    def update(self, vector_id, vector=None, payload=None):
        if payload is not None:
            self.rows[vector_id] = dict(payload)
        if vector is not None:
            self.vectors[vector_id] = list(vector)

    def delete(self, vector_id):
        self.rows.pop(vector_id, None)
        self.vectors.pop(vector_id, None)


class Embedder:
    fail = False

    def embed(self, *args, **kwargs):
        # True is an outage. A string fails only the notes that contain it.
        if self.fail is True or (self.fail and self.fail in args[0]):
            if self.fail is not True:
                raise ValueError("synthetic text that cannot be embedded")
            raise ConnectionError("synthetic embedding outage")
        return [1.0, 0.0, 0.0]


class RejectingStore(Store):
    def insert(self, **kwargs):
        if any(p["data"] == "Synthetic rejected fact" for p in kwargs["payloads"]):
            raise OSError("synthetic clean persistence rejection")
        super().insert(**kwargs)


class History:
    fail = False

    def add_history(self, *args, **kwargs):
        if self.fail:
            raise OSError("synthetic post-insert history failure")

    def get_last_messages(self, *args, **kwargs):
        return []

    def save_messages(self, *args, **kwargs):
        self.add_history()

    def batch_add_history(self, *args, **kwargs):
        self.add_history()


class FixedLLM:
    def __init__(self, actions):
        self.actions = actions
        self.calls = 0

    def generate_response(self, **kwargs):
        self.calls += 1
        return json.dumps({"facts": [a["text"] for a in self.actions], "memory": self.actions})


def memory_for(tmp_path, limit=2, actions=None, store=None):
    from mem0.memory.main import Memory

    memory = Memory.__new__(Memory)
    memory.vector_store = store or Store()
    memory.embedding_model = Embedder()
    memory.llm = FixedLLM(actions or [{"event": "ADD", "text": "Synthetic alpha"},
                                     {"event": "ADD", "text": "Synthetic beta"},
                                     {"event": "ADD", "text": "Synthetic gamma"}])
    memory.db = History()
    memory.enable_graph = False
    memory.custom_instructions = None
    memory._entity_store = None
    memory.api_version = "v1.1"
    memory.config = SimpleNamespace(llm=SimpleNamespace(config={}),
                                    custom_fact_extraction_prompt=None, custom_update_memory_prompt=None)
    budget.configure(memory, {"store_path": str(tmp_path / "store"), "max_records": limit},
                     degrade._queue_dir())
    return memory


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    import mem0.memory.main

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("FIDELIS_QUEUE_DIR", str(tmp_path / "queue"))
    monkeypatch.setenv("MEM0_TELEMETRY", "False")
    monkeypatch.setenv("COGITO_RELATION_ENVELOPES_V1", "0")
    monkeypatch.setenv("COGITO_TEMPORAL_V1", "1")
    # Entity discovery is independent of the primary collection under test.
    monkeypatch.setattr(mem0.memory.main, "extract_entities", lambda _: [])
    monkeypatch.setattr(mem0.memory.main, "extract_entities_batch", lambda texts: [[] for _ in texts])
    degrade.configure_temporal(None)
    yield
    degrade.configure_temporal(None)


def test_real_mem0_worker_reports_partial_and_no_new_source(tmp_path):
    memory = memory_for(tmp_path)
    original = memory.vector_store
    result = degrade.safe_add(memory, "Synthetic raw extraction", "agent", kind="add")
    assert result["status"] == "partial"
    assert result["accepted_count"] == 2 and result["rejected_count"] == 1
    assert {a["id"] for a in result["actions"]} == set(original.rows)
    assert [a["event"] for a in result["actions"]] == ["ADD", "ADD"]
    assert memory.vector_store is original
    assert not list(tmp_path.rglob("queue/**/*.json"))
    memory.llm.actions = [{"event": "ADD", "text": f"Synthetic later {n}"} for n in range(3)]
    refused = degrade.safe_add(memory, "Synthetic second raw extraction", "agent", kind="add")
    assert refused["status"] == "rejected" and refused["rejected_count"] == 3
    assert len(original.rows) == 2
    assert not list((tmp_path / "queue").rglob("*.json"))


def test_history_failure_after_insert_is_not_empty_extraction(tmp_path):
    memory = memory_for(tmp_path, actions=[{"event": "ADD", "text": "Synthetic extracted fact"}])
    memory.db.fail = True
    result = degrade.safe_add(memory, "Synthetic original input", "agent", kind="add")
    assert result["status"] == "partial" and result["accepted_count"] == 1
    assert result["reason"] == "action_acknowledgement_incomplete"
    assert [p["data"] for p in memory.vector_store.rows.values()] == ["Synthetic extracted fact"]
    assert not list((tmp_path / "queue").rglob("*.json"))


def test_real_mem0_batch_retry_audits_each_verified_insert_once(tmp_path):
    class InterruptedStore(Store):
        calls = 0

        def insert(self, **kwargs):
            self.calls += 1
            if self.calls == 2:
                raise OSError("synthetic interrupted second batch insert")
            super().insert(**kwargs)

    store = InterruptedStore()
    memory = memory_for(tmp_path, 2, [{"event": "ADD", "text": "Synthetic alpha"},
                                     {"event": "ADD", "text": "Synthetic beta"}], store)
    guarded, audit = memory._fidelis_budget.guard(memory)
    result = guarded.add("Synthetic extraction input", user_id="agent")
    assert len(store.rows) == len(audit.actions) == 2
    assert {a["id"] for a in audit.actions} == set(store.rows)
    assert audit.refused == 0 and budget.outcome(audit, result) is None
    assert store.calls == 3  # A persisted, B interrupted, then A read back and B retried.


@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("replay", [False, True])
def test_native_acknowledgement_requires_actual_add_persistence(tmp_path, partial, replay):
    actions = [{"event": "ADD", "text": "Synthetic rejected fact"}]
    if partial:
        actions.append({"event": "ADD", "text": "Synthetic persisted fact"})
    memory = memory_for(tmp_path, 10, actions, RejectingStore())
    text = "Synthetic original source containing a durable retrieval fact."
    if replay:
        queued_source(memory, text, kind="add", record_id="source")
        result = degrade.replay_queue(memory, "agent")
        assert result["replayed"] == 0 and result["remaining"] == int(not partial)
        assert result["partial"] == result["dead_lettered"] == int(partial)
        if partial:
            terminal = json.loads(next((degrade._queue_dir() / "dead").glob("*.json")).read_text())
            assert {a["id"] for a in terminal["actions"]} == set(memory.vector_store.rows)
        else:
            assert json.loads(next(degrade._queue_dir().glob("*.json")).read_text())["attempts"] == 1
            for _ in range(degrade.MAX_ATTEMPTS - 1):
                result = degrade.replay_queue(memory, "agent")
            assert result["dead_lettered"] == 1 and degrade.queued_count() == 0
    else:
        result = degrade.safe_add(memory, text, "agent", kind="add")
        assert result["status"] == ("partial" if partial else "queued")
        if partial:
            assert result["extracted"] == ["Synthetic persisted fact"]
            assert {a["id"] for a in result["actions"]} == set(memory.vector_store.rows)
        else:
            assert json.loads(next(degrade._queue_dir().glob("*.json")).read_text())["text"] == text
    assert len(memory.vector_store.rows) == int(partial)


@pytest.mark.parametrize("event", ["NONE", "ADD"])
def test_unattempted_mutation_claims_are_not_noops(tmp_path, event):
    memory = memory_for(tmp_path, 2)
    _, audit = memory._fidelis_budget.guard(memory)
    result = budget.outcome(audit, {"results": [{"id": "unverified", "event": event, "memory": "Synthetic claim"}]})
    if event == "NONE":
        assert result is None
    else:
        assert result["status"] == "unknown" and result["accepted_count"] == 0
        assert result["unverified_ids"] == ["unverified"] and not audit.attempts


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("readback", ["count", "id"])
def test_native_suppressed_prewrite_hold_recovers_without_consuming_source(tmp_path, replay, readback):
    memory = memory_for(tmp_path, 10, [{"event": "ADD", "text": "Synthetic requested fact"}])
    text = "Synthetic retained source containing a durable retrieval fact."
    if replay:
        queued_source(memory, text, kind="add")
    calls = 0

    def unavailable():
        nonlocal calls
        calls += 1
        if readback == "count" and replay and calls == 1:
            return 0  # Replay inventory succeeds before the guarded insert fails.
        raise OSError("synthetic inventory outage before mutation")

    original_get = memory.vector_store.get
    if readback == "count":
        memory.vector_store.collection.count = unavailable
    else:
        memory.vector_store.get = lambda _: unavailable()
    if replay:
        for _ in range(degrade.MAX_ATTEMPTS + 1):
            result = degrade.replay_queue(memory, "agent")
            assert result["remaining"] == 1 and result["dead_lettered"] == result["partial"] == 0
        source = json.loads(next(degrade._queue_dir().glob("*.json")).read_text())
        assert source["attempts"] == 0 and not source.get("_budget_attempts")
    else:
        result = degrade.safe_add(memory, text, "agent", kind="add")
        assert result["status"] == "rejected" and result["reason"] == "budget_unavailable"
        assert not list(degrade._queue_dir().rglob("*.json"))
    assert not memory.vector_store.rows
    memory.vector_store.collection.count = lambda: len(memory.vector_store.rows)
    memory.vector_store.get = original_get
    result = degrade.replay_queue(memory, "agent") if replay else degrade.safe_add(memory, text, "agent", kind="add")
    assert result["replayed"] == 1 if replay else result["status"] == "stored"
    assert [p["data"] for p in memory.vector_store.rows.values()] == ["Synthetic requested fact"]


@pytest.mark.parametrize("claim", ["held", "unrelated", "wrong_event", "wrong_text", "partial"])
def test_prewrite_hold_matches_claim_and_preserves_verified_prefix(tmp_path, claim):
    memory = memory_for(tmp_path, 10)
    _, audit = memory._fidelis_budget.guard(memory)
    payload = {"data": "Synthetic held fact", "user_id": "agent"}
    if claim == "partial":
        audit.insert(vectors=[[1.0]], ids=["prefix"], payloads=[payload])
    memory.vector_store.collection.count = lambda: (_ for _ in ()).throw(OSError("synthetic inventory outage"))
    with pytest.raises(budget.BudgetHeld):
        audit.insert(vectors=[[1.0]], ids=["held"], payloads=[payload])
    result = budget.outcome(audit, {"results": [{"id": "held" if claim != "unrelated" else "other",
                                               "event": "UPDATE" if claim == "wrong_event" else "ADD",
                                               "memory": "Synthetic other fact" if claim == "wrong_text"
                                               else payload["data"]}, *audit.actions]})
    unknown = claim in {"unrelated", "wrong_event", "wrong_text"}
    assert result["status"] == ("unknown" if unknown else "partial" if claim == "partial" else "rejected")
    assert result["reason"] == ("write_outcome_unknown" if unknown else "budget_unavailable")
    assert result["accepted_count"] == int(claim == "partial")


@pytest.mark.parametrize("same_payload", [False, True])
def test_failed_insert_resolves_only_for_same_requested_payload(tmp_path, same_payload):
    memory = memory_for(tmp_path, 3, store=RejectingStore())
    _, audit = memory._fidelis_budget.guard(memory)
    rejected = {"data": "Synthetic rejected fact", "user_id": "agent"}
    with pytest.raises(OSError):
        audit.insert(vectors=[[1.0]], ids=["target"], payloads=[rejected])
    wanted = rejected if same_payload else {"data": "Synthetic other fact", "user_id": "agent"}
    memory.vector_store.rows["target"] = wanted
    audit.insert(vectors=[[1.0]], ids=["target"], payloads=[wanted])
    result = budget.outcome(audit, {"results": [{"id": "target", "event": "ADD", "memory": wanted["data"]}]})
    assert (result is None) is same_payload
    if not same_payload:
        assert result["status"] == "partial" and result["rejected_count"] == 1


def test_http_memory_holder_cannot_bypass_budget(tmp_path, monkeypatch):
    memory = memory_for(tmp_path, 1)
    cfg = {"user_id": "agent", "store_path": str(tmp_path / "store"), "max_records": 1}
    holder = server.MemoryHolder(cfg)
    monkeypatch.setattr(server, "_boot", lambda _: memory)
    monkeypatch.setattr(server, "reconcile_temporal_index", lambda _: None)
    handler = server.make_handler(holder, cfg)
    response = _post_to_handler(handler, "/add", {"text": "Synthetic HTTP extraction"})
    assert response["status"] == "partial" and response["count"] == 1
    assert response["actions"][0]["id"] in memory.vector_store.rows
    rejected = _post_to_handler(handler, "/store", {"text": "Synthetic over-cap record"})
    assert rejected["status"] == "rejected" and rejected["reason"] == "budget_exceeded"
    assert len(memory.vector_store.rows) == 1


def test_all_users_concurrent_writers_and_lowered_limit(tmp_path):
    memory = memory_for(tmp_path)
    with ThreadPoolExecutor(max_workers=12) as pool:
        results = list(pool.map(lambda n: degrade.safe_add(memory, f"Synthetic writer {n}", f"user-{n}", kind="store"), range(12)))
    assert [r["status"] for r in results].count("stored") == 2
    assert len(memory.vector_store.rows) == 2
    memory._fidelis_budget.limit = 1
    assert degrade.safe_add(memory, "Synthetic later", "agent", kind="store")["status"] == "rejected"
    assert len(memory.vector_store.rows) == 2


def test_concurrent_exact_duplicates_use_one_slot(tmp_path):
    memory = memory_for(tmp_path, 2)
    degrade.configure_temporal(tmp_path / "store", {})
    with ThreadPoolExecutor(max_workers=12) as pool:
        results = list(pool.map(lambda _: degrade.safe_add(memory, "Synthetic same record", "agent", kind="store"), range(12)))
    assert [r["status"] for r in results].count("stored") == 1
    assert [r["status"] for r in results].count("duplicate") == 11
    assert len({r["id"] for r in results}) == 1
    assert len(memory.vector_store.rows) == 1


@pytest.mark.parametrize("queue_name", ["queue", "dead"])
def test_pending_dedup_dead_sources_and_stable_verbatim_transfer(tmp_path, monkeypatch, queue_name):
    monkeypatch.setenv("FIDELIS_QUEUE_DIR", str(tmp_path / queue_name))
    memory = memory_for(tmp_path)
    memory.embedding_model.fail = True
    first = degrade.safe_add(memory, "Synthetic pending one", "agent", kind="store")
    repeated = degrade.safe_add(memory, "Synthetic pending one", "agent", kind="store")
    assert first["status"] == "queued" and repeated["id"] == first["id"]
    second = degrade.safe_add(memory, "Synthetic pending two", "other", kind="store")
    assert second["status"] == "queued"
    path = next(p for p in degrade._queue_dir().glob("*.json") if json.loads(p.read_text())["id"] == second["id"])
    degrade._move_to_dead(path)
    assert degrade.safe_add(memory, "Synthetic refused", "agent", kind="store")["status"] == "rejected"
    memory.embedding_model.fail = False
    still_pending = degrade.safe_add(memory, "Synthetic pending one", "agent", kind="store")
    assert still_pending["status"] == "queued" and still_pending["id"] == first["id"]
    assert memory.vector_store.rows == {}
    replay = degrade.replay_queue(memory, "agent")
    assert replay["replayed"] == 1 and first["id"] in memory.vector_store.rows
    assert memory._fidelis_budget.retained(memory.vector_store) == 2


def test_curated_seed_can_read_managed_dead_letter(tmp_path):
    from fidelis.budget import seed_destination
    from fidelis.seed import _curated_dead_letter

    memory = memory_for(tmp_path)
    text = "Synthetic curated fact for a recoverable seed."
    memory.embedding_model.fail = text
    result = degrade.safe_add(memory, text, "agent", kind="store")
    assert result["status"] == "queued"
    for _ in range(degrade.MAX_ATTEMPTS):
        replay = degrade.replay_queue(memory, "agent")
    assert replay["dead_lettered"] == 1
    owner = memory._fidelis_budget.owner
    destination = seed_destination(owner, "agent")
    assert _curated_dead_letter(result["id"], "agent", destination) == text
    assert _curated_dead_letter(result["id"], "agent", seed_destination("0" * 64, "agent")) is None
    assert _curated_dead_letter(result["id"], "other", seed_destination(owner, "other")) is None


def test_corrupt_legacy_source_retains_its_slot_without_blocking_healthy_replay(tmp_path):
    memory = memory_for(tmp_path, 2)
    record_id, _ = queued_source(memory, "A healthy synthetic source awaiting replay.")
    corrupt = degrade._queue_dir() / "legacy-broken.json"
    corrupt.write_bytes(b"{truncated")
    overflow = degrade.safe_add(memory, "Synthetic overflow needs a free slot.", "agent", kind="store")
    assert overflow["status"] == "rejected" and overflow["reason"] == "budget_exceeded"
    replay = degrade.replay_queue(memory, "agent")
    assert replay["replayed"] == replay["dead_lettered"] == 1
    assert (degrade._dead_dir() / corrupt.name).read_bytes() == b"{truncated"
    assert not corrupt.exists() and record_id in memory.vector_store.rows
    assert memory._fidelis_budget.retained(memory.vector_store) == 2


@pytest.mark.parametrize("blocked_directory", ["active", "dead"])
def test_inaccessible_queue_inventory_does_not_approve_excess_growth(tmp_path, monkeypatch, blocked_directory):
    from pathlib import Path

    memory = memory_for(tmp_path, 2)
    assert degrade.safe_add(memory, "Synthetic persisted record.", "agent", kind="store")["status"] == "stored"
    _, source = queued_source(memory, "Synthetic retained source already reserved the final slot.")
    if blocked_directory == "dead":
        degrade._move_to_dead(source)
    blocked = degrade._queue_dir() if blocked_directory == "active" else degrade._dead_dir()
    original = Path.iterdir

    def iterdir(path):
        if path == blocked:
            raise PermissionError("synthetic directory read denial")
        return original(path)

    monkeypatch.setattr(Path, "iterdir", iterdir)
    refusal = degrade.safe_add(memory, "Synthetic growth must be denied.", "agent", kind="store")
    assert refusal["status"] == "rejected" and refusal["reason"] == "budget_unavailable"
    assert len(memory.vector_store.rows) == 1


def test_replay_keeps_metadata_in_an_overlapping_store_directory(tmp_path):
    with pytest.raises(budget.BudgetHeld, match="separate from the store"):
        budget.StoreBudget(tmp_path / "own", tmp_path / "own")
    memory = memory_for(tmp_path / "first")
    queue = degrade._queue_dir()
    other = budget.StoreBudget(queue, tmp_path / "other-queue")
    evidence = {"events": [{"id": "unresolved-id", "event": "ADD", "hash": "expected"}]}
    budget._atomic(other.uncertain, evidence)
    metadata = queue / "store-metadata.json"
    metadata.write_text('{"data":"synthetic store metadata"}')

    refusal = degrade.safe_add(memory, "Synthetic excess write.", "agent", kind="store")
    assert refusal["reason"] == "budget_unavailable"
    assert degrade.replay_queue(memory, "agent")["replayed"] == 0
    assert json.loads(other.uncertain.read_text()) == evidence and metadata.exists()


def test_interrupted_verbatim_replay_settles_at_capacity_during_outage(tmp_path):
    memory = memory_for(tmp_path, 1)
    degrade.configure_temporal(tmp_path / "store")
    text = "The synthetic verbatim source already committed before interruption."
    record_id, source = queued_source(memory, text)
    run, _ = memory._fidelis_budget.guard(memory, source=source, verbatim=True)
    degrade._replay_verbatim(run, json.loads(source.read_text()))
    assert source.exists() and record_id in memory.vector_store.rows
    memory.embedding_model.fail = True

    replay = degrade.replay_queue(memory, "agent")

    assert replay["replayed"] == 1 and replay["remaining"] == 0
    assert not source.exists() and memory._fidelis_budget.retained(memory.vector_store) == 1


def test_extraction_queue_retains_source_slot_and_terminal_partial(tmp_path):
    memory = memory_for(tmp_path, 2)
    memory.embedding_model.fail = True
    queued = degrade.safe_add(memory, "Synthetic queued extraction", "agent", kind="add")
    assert queued["status"] == "queued"
    memory.embedding_model.fail = False
    result = degrade.replay_queue(memory, "agent")
    assert result["partial"] == 1 and len(memory.vector_store.rows) == 1
    assert memory._fidelis_budget.retained(memory.vector_store) == 2
    assert len(list((tmp_path / "queue" / "dead").glob("*.json"))) == 1
    calls = memory.llm.calls
    assert degrade.replay_queue(memory, "agent")["replayed"] == 0
    assert memory.llm.calls == calls


def test_queued_empty_extraction_can_use_its_reserved_slot(tmp_path):
    memory = memory_for(tmp_path, 1)
    text = "Synthetic raw input retained verbatim when extraction is empty."
    record_id, source = queued_source(memory, text, kind="add")
    memory.llm.actions = []

    replay = degrade.replay_queue(memory, "agent")

    assert replay["replayed"] == replay["replayed_verbatim"] == 1
    assert not source.exists() and memory.vector_store.rows[record_id]["data"] == text
    assert memory._fidelis_budget.retained(memory.vector_store) == 1


def test_queued_extraction_retries_after_fallback_embedding_outage(tmp_path):
    fact = "The synthetic gauge accepts a 24 V supply."
    memory = memory_for(tmp_path, 2, actions=[{"event": "ADD", "text": fact}])
    text = "Synthetic commissioning notes contain a gauge specification."
    memory.embedding_model.fail = True
    ack = degrade.safe_add(memory, text, "agent", kind="add")
    assert ack["status"] == "queued"
    source, = degrade._queue_dir().glob("*.json")

    failed = degrade.replay_queue(memory, "agent")

    assert failed["failed"] == failed["remaining"] == 1
    record = json.loads(source.read_text())
    assert record["id"] == ack["id"] and record["kind"] == "add"
    assert "original_kind" not in record and not memory.vector_store.rows

    memory.embedding_model.fail = False
    replayed = degrade.replay_queue(memory, "agent")

    assert replayed["replayed"] == 1 and replayed["replayed_verbatim"] == 0
    assert not source.exists()
    assert [row["data"] for row in memory.vector_store.rows.values()] == [fact]


def test_queued_verbatim_decision_survives_failed_canonical_insert(tmp_path, monkeypatch):
    memory = memory_for(tmp_path, 1)
    text = "Synthetic input chosen for verbatim fallback."
    record_id, source = queued_source(memory, text, kind="add")
    memory.llm.actions = []
    decisions_at_insert = []

    def fail_insert(**kwargs):
        record = json.loads(source.read_text())
        decisions_at_insert.append((record["kind"], record.get("original_kind")))
        raise OSError("synthetic Chroma outage after embedding")

    with monkeypatch.context() as outage:
        outage.setattr(memory.vector_store, "insert", fail_insert)
        failed = degrade.replay_queue(memory, "agent")

    assert failed["failed"] == failed["remaining"] == 1
    assert json.loads(source.read_text())["last_error"] == "OSError"
    assert decisions_at_insert == [("store", "add")]
    extraction_calls = memory.llm.calls
    assert extraction_calls > 0
    memory.llm.actions = [{"event": "ADD", "text": "Synthetic newer extraction"}]

    replayed = degrade.replay_queue(memory, "agent")

    assert replayed["replayed"] == 1 and replayed["remaining"] == 0
    assert memory.llm.calls == extraction_calls
    assert memory.vector_store.rows[record_id]["data"] == text


def test_delete_only_extraction_does_not_store_raw_input(tmp_path, monkeypatch):
    memory = memory_for(tmp_path, 1)
    first = degrade.safe_add(memory, "Synthetic record to be removed.", "agent", kind="store")
    target = first["id"]

    def delete_only(self, text, user_id):
        self.delete(target)
        return {"results": [{"id": target, "event": "DELETE", "memory": ""}]}

    monkeypatch.setattr(type(memory), "add", delete_only)
    result = _post_to_handler(server.make_handler(memory, {"user_id": "agent"}), "/add",
                              {"text": "Synthetic extraction input."})
    assert result == {"status": "applied", "count": 0, "memories": [],
                      "actions": [{"id": target, "event": "DELETE", "memory": ""}]}
    assert memory.vector_store.rows == {}


@pytest.mark.parametrize("replay", [False, True])
def test_unknown_extraction_envelope_does_not_acknowledge_unwritten_facts(tmp_path, monkeypatch, replay):
    memory = memory_for(tmp_path, 1)
    text = "Synthetic original source survives unverifiable extraction."
    monkeypatch.setattr(type(memory), "add", lambda *args, **kwargs: {
        "results": [{"id": "present-in-model-response-only", "memory": "Synthetic unverified claim"}],
    })
    if replay:
        receipt, _ = queued_source(memory, text, kind="add")
        result = degrade.replay_queue(memory, "agent")
        assert result["replayed_verbatim"] == result["replayed"] == 1
    else:
        result = degrade.safe_add(memory, text, "agent", kind="add")
        receipt = result["id"]
        assert result["degraded"] == "verbatim-fallback-empty-extraction"
    assert {rid: row["data"] for rid, row in memory.vector_store.rows.items()} == {receipt: text}


@pytest.mark.parametrize("state", ["match", "absent", "unknown"])
def test_interrupted_extraction_attempt_readback(tmp_path, state, monkeypatch):
    memory = memory_for(tmp_path, 2)
    source = {"id": "queued-source", "text": "Synthetic original", "user_id": "agent", "kind": "add"}
    payload = {"data": "Synthetic accepted", "user_id": "agent"}
    source["_budget_attempts"] = [{"id": "attempted-id", "event": "ADD", "hash": budget._hash(payload)}]
    qdir = degrade._queue_dir()
    qdir.mkdir(exist_ok=True)
    path = qdir / "source.json"
    path.write_text(json.dumps(source))
    if state == "match":
        memory.vector_store.rows["attempted-id"] = payload
    elif state == "unknown":
        monkeypatch.setattr(memory.vector_store, "get", lambda _: (_ for _ in ()).throw(OSError("synthetic read unavailable")))
    result = degrade.replay_queue(memory, "agent")
    if state == "match":
        assert result["partial"] == 1 and memory.llm.calls == 0
    elif state == "absent":
        assert memory.llm.calls == 1 and result["partial"] == 1
    else:
        assert memory.llm.calls == 0 and result["failed"] == 1
        assert memory._fidelis_budget.uncertain.exists()
        refused = degrade.safe_add(memory, "Synthetic new", "agent", kind="store")
        assert refused["status"] == "rejected" and len(list(qdir.rglob("*.json"))) == 1


def test_updates_and_deletes_remain_available_at_cap(tmp_path):
    memory = memory_for(tmp_path, 1)
    memory.vector_store.rows["existing-id"] = {"data": "Synthetic old", "user_id": "agent"}
    guarded, audit = memory._fidelis_budget.guard(memory)
    assert guarded.update("existing-id", text="Synthetic updated")["message"]
    assert memory.vector_store.rows["existing-id"]["data"] == "Synthetic updated"
    assert guarded.delete("existing-id")["message"]
    assert [(a["id"], a["event"]) for a in audit.actions] == [
        ("existing-id", "UPDATE"), ("existing-id", "DELETE"),
    ]
    assert memory.vector_store.rows == {}


def test_duplicate_and_correction_capacity(tmp_path):
    memory = memory_for(tmp_path, 1)
    degrade.configure_temporal(tmp_path / "store", {})
    first = degrade.safe_add(memory, "Synthetic current record", "agent", kind="store")
    assert degrade.safe_add(memory, "Synthetic current record", "agent", kind="store")["status"] == "duplicate"
    correction = degrade.safe_add(memory, "Synthetic corrected record", "agent", kind="store", metadata={"supersedes": [first["id"]]})
    assert correction["status"] == "rejected" and len(memory.vector_store.rows) == 1


@pytest.mark.parametrize("limit", [1, 2])
def test_native_update_cannot_make_old_text_a_false_duplicate(tmp_path, limit):
    old_text, new_text = "Synthetic original fact", "Synthetic updated fact"
    memory = memory_for(tmp_path, limit, [{"event": "UPDATE", "id": "0", "text": new_text}])
    degrade.configure_temporal(tmp_path / "store", {})
    first = degrade.safe_add(memory, old_text, "agent", kind="store")
    assert first["status"] == "stored"
    assert degrade.safe_add(memory, old_text, "agent", kind="store") == {
        "status": "duplicate", "id": first["id"], "extracted": [],
    }

    guarded, audit = memory._fidelis_budget.guard(memory)
    assert guarded._update_memory(first["id"], new_text, {new_text: [1.0, 0.0, 0.0]}) == first["id"]
    assert audit.actions == [{"id": first["id"], "event": "UPDATE", "memory": new_text}]
    assert memory.vector_store.rows[first["id"]]["data"] == new_text
    # Native mem0 keeps the old temporal metadata; it cannot prove the text is unchanged.
    old_hash = memory.vector_store.rows[first["id"]]["content_sha256"]
    assert degrade.temporal_index().ids_by_sha(old_hash) == [first["id"]]

    repeated = degrade.safe_add(memory, old_text, "agent", kind="store")
    if limit == 1:
        assert repeated["status"] == "rejected" and repeated["reason"] == "budget_exceeded"
        assert list(memory.vector_store.rows.values())[0]["data"] == new_text
    else:
        assert repeated["status"] == "stored" and repeated["id"] != first["id"]
        assert {p["data"] for p in memory.vector_store.rows.values()} == {old_text, new_text}
    assert not list((tmp_path / "queue").rglob("*.json"))


@pytest.mark.parametrize("stale", ["updated", "missing", "wrong_user"])
def test_duplicate_lookup_continues_to_later_valid_copy(tmp_path, stale):
    text = "Synthetic repeated fact"
    memory = memory_for(tmp_path, 2)
    degrade.configure_temporal(tmp_path / "store", {})
    first = degrade.safe_add(memory, text, "agent", kind="store")
    second = degrade.safe_add(memory, text, "agent", kind="store",
                              metadata={"event_at": "2026-01-01T00:00:00Z"})
    assert first["status"] == second["status"] == "stored"
    _, audit = memory._fidelis_budget.guard(memory)
    if stale == "missing":
        audit.delete(first["id"])
    else:
        payload = dict(memory.vector_store.rows[first["id"]])
        payload.update(data="Synthetic other fact" if stale == "updated" else text,
                       user_id="other" if stale == "wrong_user" else "agent")
        audit.update(first["id"], payload=payload)
    assert len(audit.actions) == 1

    repeated = degrade.safe_add(memory, text, "agent", kind="store")
    assert repeated == {"status": "duplicate", "id": second["id"], "extracted": []}
    assert not list((tmp_path / "queue").rglob("*.json"))


def test_native_update_preserves_duplicate_detection_for_indexed_new_text(tmp_path):
    old_text, new_text = "Synthetic original fact", "Synthetic updated fact"
    memory = memory_for(tmp_path, 2, [{"event": "UPDATE", "id": "0", "text": new_text}])
    degrade.configure_temporal(tmp_path / "store", {})
    first = degrade.safe_add(memory, old_text, "agent", kind="store")
    second = degrade.safe_add(memory, new_text, "agent", kind="store")
    guarded, audit = memory._fidelis_budget.guard(memory)
    assert guarded._update_memory(first["id"], new_text, {new_text: [1.0, 0.0, 0.0]}) == first["id"]
    assert audit.actions == [{"id": first["id"], "event": "UPDATE", "memory": new_text}]
    assert memory.vector_store.rows[first["id"]]["data"] == new_text
    assert degrade.safe_add(memory, new_text, "agent", kind="store") == {
        "status": "duplicate", "id": second["id"], "extracted": [],
    }
    assert len(memory.vector_store.rows) == 2


def test_unknown_insert_readback_survives_budget_restart(tmp_path, monkeypatch):
    memory = memory_for(tmp_path, 2)
    original = memory.vector_store.get

    def unavailable_after_insert(rid):
        if rid in memory.vector_store.rows:
            raise OSError("synthetic post-insert readback outage")
        return original(rid)

    monkeypatch.setattr(memory.vector_store, "get", unavailable_after_insert)
    unknown = degrade.safe_add(memory, "Synthetic uncertain write", "agent", kind="store")
    assert unknown["status"] == "unknown" and unknown["reason"] == "write_outcome_unknown"
    assert unknown["attempted_ids"] == list(memory.vector_store.rows)
    assert not list((tmp_path / "queue").rglob("*.json"))
    budget.configure(memory, {"store_path": str(tmp_path / "store"), "max_records": 2}, degrade._queue_dir())
    blocked = degrade.safe_add(memory, "Synthetic subsequent write", "agent", kind="store")
    assert blocked["status"] == "rejected" and memory._fidelis_budget.uncertain.exists()
    monkeypatch.setattr(memory.vector_store, "get", original)
    recovered = degrade.safe_add(memory, "Synthetic subsequent write", "agent", kind="store")
    assert recovered["status"] == "stored" and len(memory.vector_store.rows) == 2
    assert not memory._fidelis_budget.uncertain.exists()


@pytest.mark.parametrize("operation", ["UPDATE", "DELETE"])
@pytest.mark.parametrize("change", ["unchanged", "applied", "vector_only", "metadata_only", "missing", "unavailable", "applied_unavailable"])
def test_mutation_failure_readback_proves_full_original_state(tmp_path, monkeypatch, operation, change):
    memory = memory_for(tmp_path, 4)
    store = memory.vector_store
    original = {"data": "Synthetic original A", "user_id": "agent"}
    desired = {"data": "Synthetic requested B", "user_id": "agent"}
    store.insert(vectors=[[0.1, 0.2, 0.3]], ids=["target"], payloads=[original])
    full_get = store.collection.get

    def failing_backend(**kwargs):
        if change in {"applied", "applied_unavailable"}:
            if operation == "UPDATE":
                store.rows["target"], store.vectors["target"] = desired, [0.3, 0.2, 0.1]
            else:
                store.rows.pop("target")
                store.vectors.pop("target")
        elif change == "vector_only":
            store.vectors["target"] = [0.3, 0.2, 0.1]
        elif change == "metadata_only":
            store.rows["target"] = desired
        elif change == "missing":
            store.rows.pop("target")
            store.vectors.pop("target")
        if change in {"unavailable", "applied_unavailable"}:
            monkeypatch.setattr(store.collection, "get", lambda **k: (_ for _ in ()).throw(OSError("synthetic readback outage")))
        raise OSError("synthetic backend failure")

    monkeypatch.setattr(store, operation.lower(), failing_backend)
    _, audit = memory._fidelis_budget.guard(memory)
    with pytest.raises((OSError, budget.BudgetUnavailable)):
        if operation == "UPDATE":
            audit.update("target", vector=[0.3, 0.2, 0.1], payload=desired)
        else:
            audit.delete("target")
    applied = change == "applied" or (operation == "DELETE" and change == "missing")
    assert len(audit.actions) == int(applied)
    ambiguous = change in {"vector_only", "metadata_only", "unavailable", "applied_unavailable"} or (operation == "UPDATE" and change == "missing")
    assert audit.unknown is ambiguous
    assert memory._fidelis_budget.uncertain.exists() is ambiguous
    monkeypatch.setattr(store.collection, "get", full_get)
    budget.configure(memory, {"store_path": str(tmp_path / "store"), "max_records": 4}, degrade._queue_dir())
    result = degrade.safe_add(memory, "Synthetic subsequent admission", "agent", kind="store")
    assert result["status"] == ("rejected" if ambiguous and change not in {"unavailable", "applied_unavailable"} else "stored")


def test_failed_latest_mutation_preserves_verified_queue_prefix(tmp_path, monkeypatch):
    memory = memory_for(tmp_path, 4)
    source = {"id": "source", "text": "Synthetic queued correction source", "user_id": "agent", "kind": "add"}
    path = degrade._queue_dir() / "source.json"
    path.write_text(json.dumps(source))
    old = {"data": "Synthetic A", "user_id": "agent"}
    middle = {"data": "Synthetic B", "user_id": "agent"}
    memory.vector_store.insert(vectors=[[0.1]], ids=["target"], payloads=[old])
    _, audit = memory._fidelis_budget.guard(memory, source=path)
    audit.update("target", vector=[0.2], payload=middle)

    def unchanged(**kwargs):
        event = json.loads(path.read_text())["_budget_attempts"][-1]
        assert event["before"] and event["after"]  # Durable before the backend call.
        raise OSError("synthetic failed C update")

    monkeypatch.setattr(memory.vector_store, "update", unchanged)
    with pytest.raises(OSError):
        audit.update("target", vector=[0.3], payload={"data": "Synthetic C", "user_id": "agent"})
    assert not memory._fidelis_budget.uncertain.exists()
    assert degrade.replay_queue(memory, "agent")["partial"] == 1
    terminal = json.loads(next((degrade._queue_dir() / "dead").glob("*.json")).read_text())
    assert terminal["actions"] == [{"id": "target", "event": "UPDATE", "memory": "Synthetic B"}]
    assert memory.llm.calls == 0


@pytest.mark.parametrize("operation", ["UPDATE", "DELETE"])
def test_direct_mutation_proof_is_durable_before_backend_call(tmp_path, monkeypatch, operation):
    memory = memory_for(tmp_path, 3)
    memory.vector_store.insert(vectors=[[0.1]], ids=["target"],
                               payloads=[{"data": "Synthetic A", "user_id": "agent"}])
    marker = memory._fidelis_budget.uncertain
    seen = []

    def failed(**kwargs):
        seen.append(json.loads(marker.read_text()) if marker.exists() else None)
        raise OSError("synthetic unchanged backend failure")

    monkeypatch.setattr(memory.vector_store, operation.lower(), failed)
    _, audit = memory._fidelis_budget.guard(memory)
    with pytest.raises(OSError):
        if operation == "UPDATE":
            audit.update("target", vector=[0.2], payload={"data": "Synthetic B", "user_id": "agent"})
        else:
            audit.delete("target")
    assert seen[0] is not None and seen[0]["events"][0]["before"]["vector"]
    assert "after" in seen[0]["events"][0]
    assert not marker.exists() and not audit.actions and not audit.unknown


@pytest.mark.parametrize("block", ["inventory", "headroom", "readback"])
def test_store_level_replay_holds_do_not_exhaust_sources(tmp_path, monkeypatch, block):
    memory = memory_for(tmp_path, 2)
    for number in range(2):
        queued_source(memory, f"Synthetic retained source {number} with a durable retrieval fact.",
                      kind="add" if block == "headroom" else "store", record_id=f"source-{number}")
    count, get = memory.vector_store.collection.count, memory.vector_store.get
    if block == "inventory":
        monkeypatch.setattr(memory.vector_store.collection, "count", lambda: (_ for _ in ()).throw(OSError("synthetic count outage")))
    elif block == "readback":
        budget._atomic(memory._fidelis_budget.uncertain, {"events": [{"id": "uncertain", "event": "ADD", "hash": "pending"}]})
        monkeypatch.setattr(memory.vector_store, "get", lambda _: (_ for _ in ()).throw(OSError("synthetic read outage")))
    for _ in range(7):
        result = degrade.replay_queue(memory, "agent")
        assert result["remaining"] == 2 and result["dead_lettered"] == 0
    for path in degrade._queue_dir().glob("*.json"):
        rec = json.loads(path.read_text())
        assert rec["attempts"] == 0 and not rec.get("_budget_attempts")
    monkeypatch.setattr(memory.vector_store.collection, "count", count)
    monkeypatch.setattr(memory.vector_store, "get", get)
    memory._fidelis_budget.limit = 10
    assert degrade.replay_queue(memory, "agent")["replayed"] == 2
    assert degrade.queued_count() == degrade.dead_count() == 0


def test_managed_replay_waits_for_temporal_and_preserves_source(tmp_path, monkeypatch):
    memory = memory_for(tmp_path, 2)
    degrade.configure_temporal(tmp_path / "store")
    first = degrade.safe_add(
        memory, "The synthetic north trail opens on Tuesday.", "agent", kind="store",
        metadata={"source": "fixture register"},
    )
    assert first["status"] == "stored" and first["source"] == "fixture register"
    memory.embedding_model.fail = True
    queued = degrade.safe_add(
        memory, "The synthetic north trail opens on Wednesday.", "agent", kind="store",
        metadata={"source": "fixture correction", "supersedes": [first["id"]]},
    )
    assert queued["status"] == "queued"
    memory.embedding_model.fail = False
    source, = degrade._queue_dir().glob("*.json")
    retained = source.read_bytes()
    with monkeypatch.context() as disabled:
        disabled.setenv("COGITO_TEMPORAL_V1", "0")
        outcome = degrade.replay_queue(memory, "agent")
        assert outcome["replayed"] == outcome["failed"] == outcome["dead_lettered"] == 0
        assert outcome["remaining"] == outcome["deferred_temporal"] == 1
        assert source.read_bytes() == retained
        assert len(memory.vector_store.rows) == 1

    outcome = degrade.replay_queue(memory, "agent")
    assert outcome["replayed"] == 1 and outcome["remaining"] == 0
    replacement = memory.vector_store.rows[queued["id"]]
    assert replacement["source"] == "fixture correction"
    assert json.loads(replacement["supersedes_json"]) == [first["id"]]


@pytest.mark.parametrize("failure", ["embedding", "id_conflict", "add_id_conflict"])
def test_genuine_replay_execution_failures_still_exhaust_attempts(tmp_path, monkeypatch, failure):
    memory = memory_for(tmp_path, 3)
    queued_source(memory, "Synthetic retained source with a durable retrieval fact.",
                  kind="add" if failure == "add_id_conflict" else "store", record_id="source")
    if failure == "embedding":
        memory.embedding_model.fail = "Synthetic retained source"
    else:
        rid = "collision" if failure == "add_id_conflict" else "source"
        memory.vector_store.rows[rid] = {"data": "Synthetic conflicting identity", "user_id": "other"}
        if failure == "add_id_conflict":
            memory.llm.actions = [{"event": "ADD", "text": "Synthetic fact"}]
            monkeypatch.setattr("mem0.memory.main.uuid.uuid4", lambda: "collision")
    for _ in range(degrade.MAX_ATTEMPTS):
        result = degrade.replay_queue(memory, "agent")
    assert result["dead_lettered"] == 1 and degrade.queued_count() == 0
    assert json.loads(next((degrade._queue_dir() / "dead").glob("*.json")).read_text())["attempts"] == degrade.MAX_ATTEMPTS


def test_an_embedding_outage_keeps_managed_notes_and_their_retries(tmp_path):
    memory = memory_for(tmp_path, 3)
    memory.embedding_model.fail = True
    for text in ("Synthetic first waiting note.", "Synthetic second waiting note."):
        assert degrade.safe_add(memory, text, "agent", kind="store")["status"] == "queued"
    for _ in range(degrade.MAX_ATTEMPTS + 1):
        result = degrade.replay_queue(memory, "agent")
        assert (result["status"], result["remaining"], result["dead_lettered"]) == ("waiting", 2, 0)
    assert all(json.loads(path.read_text())["attempts"] == 0 for path in degrade._queue_dir().glob("*.json"))
    memory.embedding_model.fail = False
    assert degrade.replay_queue(memory, "agent")["replayed"] == 2


def test_stable_replay_does_not_accept_foreign_payload(tmp_path):
    memory = memory_for(tmp_path, 2)
    memory.embedding_model.fail = True
    queued = degrade.safe_add(memory, "Synthetic queued source", "agent", kind="store")
    memory.embedding_model.fail = False
    memory.vector_store.rows[queued["id"]] = {"data": "Synthetic foreign source", "user_id": "other"}
    result = degrade.replay_queue(memory, "agent")
    assert result["replayed"] == 0 and result["remaining"] == 1
    assert memory.vector_store.rows[queued["id"]]["data"] == "Synthetic foreign source"


def test_shared_queue_does_not_replay_another_collection_source(tmp_path):
    memory = memory_for(tmp_path, 2)
    memory.embedding_model.fail = True
    queued = degrade.safe_add(memory, "Synthetic collection alpha", "agent", kind="store")
    other = memory_for(tmp_path, 2)
    budget.configure(other, {"store_path": str(tmp_path / "store"), "max_records": 2,
                             "collection": "other-collection"}, degrade._queue_dir())
    assert other._fidelis_budget.uncertain != memory._fidelis_budget.uncertain
    result = degrade.replay_queue(other, "agent")
    assert result["replayed"] == 0 and other.vector_store.rows == {}
    assert result["remaining"] == 1
    assert memory._fidelis_budget.retained(memory.vector_store) == 1
    memory.embedding_model.fail = False
    assert degrade.replay_queue(memory, "agent")["replayed"] == 1
    assert queued["id"] in memory.vector_store.rows


def test_restored_store_identity_recognizes_retained_queue(tmp_path, monkeypatch):
    memory = memory_for(tmp_path, 1)
    memory.embedding_model.fail = True
    queued = degrade.safe_add(memory, "Synthetic portable source", "agent", kind="store")
    restored_path, restored_queue = tmp_path / "restored", tmp_path / "restored_queue"
    shutil.copytree(tmp_path / "store", restored_path)
    shutil.copytree(degrade._queue_dir(), restored_queue)
    monkeypatch.setenv("FIDELIS_QUEUE_DIR", str(restored_queue))
    restored = SimpleNamespace(vector_store=Store(), embedding_model=Embedder())
    budget.configure(restored, {"store_path": str(restored_path), "max_records": 1}, restored_queue)
    assert restored._fidelis_budget.owner == memory._fidelis_budget.owner
    assert degrade.replay_queue(restored, "agent")["replayed"] == 1
    assert queued["id"] in restored.vector_store.rows


def test_lowered_limit_does_not_stop_no_growth_verbatim_replay(tmp_path):
    memory = memory_for(tmp_path, 2)
    memory.embedding_model.fail = True
    for text in ("Synthetic retained alpha", "Synthetic retained beta"):
        assert degrade.safe_add(memory, text, "agent", kind="store")["status"] == "queued"
    memory.embedding_model.fail = False
    memory._fidelis_budget.limit = 1
    assert degrade.replay_queue(memory, "agent")["replayed"] == 2
    assert len(memory.vector_store.rows) == 2
    assert degrade.safe_add(memory, "Synthetic new record", "agent", kind="store")["status"] == "rejected"


def test_interrupted_repeated_update_uses_final_expected_payload(tmp_path):
    memory = memory_for(tmp_path, 2)
    first = {"data": "Synthetic intermediate", "user_id": "agent"}
    final = {"data": "Synthetic final", "user_id": "agent"}
    memory.vector_store.insert(vectors=[[0.1]], ids=["updated-id"], payloads=[first])
    qdir = degrade._queue_dir()
    qdir.mkdir(exist_ok=True)
    path = qdir / "source.json"
    path.write_text(json.dumps({
        "id": "source-id", "kind": "add", "text": "Synthetic raw", "user_id": "agent",
    }))
    _, audit = memory._fidelis_budget.guard(memory, source=path)
    audit.update("updated-id", vector=[0.2], payload=first)
    audit.update("updated-id", vector=[0.3], payload=final)
    assert degrade.replay_queue(memory, "agent")["partial"] == 1
    assert not memory._fidelis_budget.uncertain.exists()
    assert memory.llm.calls == 0


def test_legacy_update_journal_without_full_proof_remains_held(tmp_path):
    memory = memory_for(tmp_path, 2)
    payload = {"data": "Synthetic current", "user_id": "agent"}
    memory.vector_store.rows["target"] = payload
    path = degrade._queue_dir() / "source.json"
    path.write_text(json.dumps({"id": "source", "kind": "add", "text": "Synthetic retained source",
                               "user_id": "agent", "attempts": 0,
                               "_budget_attempts": [{"id": "target", "event": "UPDATE", "hash": budget._hash(payload)}]}))
    result = degrade.replay_queue(memory, "agent")
    assert result["remaining"] == 1 and result["partial"] == 0
    assert memory._fidelis_budget.uncertain.exists() and memory.llm.calls == 0
    assert json.loads(path.read_text())["attempts"] == 0


def test_chroma_mutation_proof_normalizes_float32_and_rejects_clean_failure(tmp_path, monkeypatch):
    from mem0.vector_stores.chroma import ChromaDB

    store = ChromaDB(collection_name="synthetic_proof", path=str(tmp_path / "chroma"))
    memory = memory_for(tmp_path, 3, store=store)
    _, audit = memory._fidelis_budget.guard(memory)
    audit.insert(vectors=[[0.1, 0.2, 0.3]], ids=["target"], payloads=[
        {"data": "Synthetic A", "user_id": "agent", "source": "synthetic source", "expired": True},
    ])
    audit.update("target", vector=[0.3, 0.2, 0.1], payload={"data": "Synthetic B", "expired": None})
    assert audit.actions[-1]["event"] == "UPDATE"
    state, payload = budget._snapshot(store, "target")
    assert state == audit.attempts[-1]["after"]
    assert payload == {"data": "Synthetic B", "user_id": "agent", "source": "synthetic source"}
    monkeypatch.setattr(store, "update", lambda **k: (_ for _ in ()).throw(OSError("synthetic unchanged failure")))
    with pytest.raises(OSError):
        audit.update("target", vector=[0.4, 0.2, 0.1], payload={"data": "Synthetic C", "user_id": "agent"})
    assert not audit.unknown and not memory._fidelis_budget.uncertain.exists()


def test_get_replay_consumes_admitted_source_through_memory_holder(tmp_path, monkeypatch):
    memory = memory_for(tmp_path, 2)
    cfg = {"user_id": "agent", "store_path": str(tmp_path / "store"), "max_records": 2}
    holder = server.MemoryHolder(cfg)
    monkeypatch.setattr(server, "_boot", lambda _: memory)
    monkeypatch.setattr(server, "reconcile_temporal_index", lambda _: None)
    queued_source(memory, "Synthetic retained source with a durable retrieval fact.",
                  kind="store", record_id="source")
    handler_cls = server.make_handler(holder, cfg)
    handler = handler_cls.__new__(handler_cls)
    handler.wfile, handler.path = io.BytesIO(), "/replay"
    handler.command, handler.requestline = "GET", "GET /replay HTTP/1.1"
    handler.client_address = ("127.0.0.1", 12345)
    handler.send_response = handler.send_header = lambda *a, **k: None
    handler.end_headers = lambda: None
    handler.do_GET()
    result = json.loads(handler.wfile.getvalue())
    assert result["replayed"] == 1 and result["remaining"] == 0
    assert memory.vector_store.rows["source"]["user_id"] == "agent"


def test_cli_partial_does_not_claim_complete(tmp_path, monkeypatch, capsys):
    partial = {"status": "partial", "reason": "budget_exceeded", "accepted_count": 1,
               "actions": [{"id": "accepted-id", "event": "ADD"}], "count": 1,
               "memories": ["Synthetic accepted"]}
    monkeypatch.setattr(cli, "_post", lambda *a, **k: partial)
    with pytest.raises(SystemExit) as exited:
        cli.cmd_add(argparse.Namespace(text=["Synthetic raw"], extract=True))
    assert exited.value.code == 1
    output = capsys.readouterr()
    assert "partial" in output.err and "accepted-id" in output.err and "Added" not in output.out


@pytest.mark.parametrize("route", ["store", "add", "extract"])
@pytest.mark.parametrize("status", ["queued", "rejected", "unknown"])
def test_cli_queue_acknowledgement_and_failures(monkeypatch, capsys, route, status):
    calls = []

    def response(path, payload):
        calls.append((path, payload))
        return {"status": status, "id": "pending-source-id", "reason": "synthetic dependency outage",
                "attempted_ids": ["attempted-id"]}

    monkeypatch.setattr(cli, "_post", response)
    args = argparse.Namespace(text=["Synthetic", "pending input"], extract=route == "extract")
    command = cli.cmd_store if route == "store" else cli.cmd_add
    if status == "queued":
        assert command(args) is None
    else:
        with pytest.raises(SystemExit) as exited:
            command(args)
        assert exited.value.code == 1
    assert calls == [("/add" if route == "extract" else "/store", {"text": "Synthetic pending input"})]
    output = capsys.readouterr()
    assert "Added" not in output.out and "Stored 1 memory" not in output.out
    if status == "queued":
        assert "Queued" in output.out and "pending-source-id" in output.out
        if route == "extract":
            assert output.out == "Queued (awaiting replay): pending-source-id\n" and not output.err
    else:
        assert status in output.err.lower() and "attempted-id" in output.err and not output.out


def test_mcp_unknown_does_not_claim_nothing_written(monkeypatch):
    monkeypatch.setattr(mcp_server, "_http_post", lambda *a, **k: {
        "status": "unknown", "reason": "write_outcome_unknown", "attempted_ids": ["uncertain-id"],
    })
    response = mcp_server._tool_store({"text": "Synthetic uncertain original"})
    assert "unknown" in response.lower() and "uncertain-id" in response
    assert "Nothing was written" not in response


def _process_write(store_path, queue_path, number, results):
    os.environ["FIDELIS_QUEUE_DIR"] = queue_path
    os.environ["COGITO_RELATION_ENVELOPES_V1"] = "0"
    os.environ["MEM0_TELEMETRY"] = "False"
    from mem0.vector_stores.chroma import ChromaDB

    store = ChromaDB(collection_name="synthetic_budget", path=store_path)
    memory = SimpleNamespace(vector_store=store, embedding_model=Embedder())
    budget.configure(memory, {"store_path": store_path, "max_records": 2}, degrade._queue_dir())
    results.put(degrade.safe_add(memory, f"Synthetic process {number}", "agent", kind="store")["status"])


def test_two_processes_share_collection_cap(tmp_path):
    from mem0.vector_stores.chroma import ChromaDB

    path = str(tmp_path / "persistent")
    ChromaDB(collection_name="synthetic_budget", path=path)
    ctx = multiprocessing.get_context("spawn")
    results = ctx.Queue()
    processes = [ctx.Process(target=_process_write, args=(path, str(tmp_path / "queue"), n, results)) for n in range(3)]
    for process in processes:
        process.start()
    for process in processes:
        process.join(30)
        assert process.exitcode == 0
    outcomes = [results.get(timeout=5) for _ in processes]
    assert outcomes.count("stored") == 2 and outcomes.count("rejected") == 1
    assert ChromaDB(collection_name="synthetic_budget", path=path).collection.count() == 2


@pytest.mark.parametrize("fault", ["write", "before_link", "after_link", "directory_fsync"])
def test_identity_publication_never_leaves_empty_final_file(tmp_path, fault):
    import subprocess
    import sys
    import uuid

    code = '''
import errno, os, stat, sys
from pathlib import Path
from types import SimpleNamespace
from fidelis import budget
root, fault = Path(sys.argv[1]), sys.argv[2]
link, fdopen, fsync = budget.os.link, budget.os.fdopen, budget.os.fsync
def publish(*args):
    if fault == "before_link": os._exit(77)
    link(*args)
    if fault == "after_link": os._exit(77)
def sync(fd):
    if fault == "directory_fsync" and stat.S_ISDIR(os.fstat(fd).st_mode):
        raise OSError(errno.ENOSPC, "synthetic directory fsync failure")
    fsync(fd)
class BrokenWriter:
    def __init__(self, wrapped): self.wrapped = wrapped
    def __enter__(self): return self
    def __exit__(self, *args): self.wrapped.close()
    def write(self, text): raise OSError(errno.ENOSPC, "synthetic identity write failure")
budget.os.link, budget.os.fsync = publish, sync
if fault == "write": budget.os.fdopen = lambda *a, **k: BrokenWriter(fdopen(*a, **k))
memory = SimpleNamespace(vector_store=SimpleNamespace(collection=SimpleNamespace(name="synthetic")))
try: budget.configure(memory, {"store_path": str(root / "store")}, root / "queue")
except OSError:
    assert isinstance(memory._fidelis_budget, budget.UnavailableBudget)
    sys.exit(78)
'''
    child = subprocess.run([sys.executable, "-c", code, str(tmp_path), fault],
                           env=dict(os.environ), capture_output=True, timeout=10)
    assert child.returncode == (77 if fault in {"before_link", "after_link"} else 78)
    identity = tmp_path / "store/.fidelis-store-id"
    published = identity.read_bytes() if identity.exists() else None
    assert (published is not None) == (fault in {"after_link", "directory_fsync"})
    if published is not None:
        assert uuid.UUID(published.decode()).hex == published.decode()
    controller = budget.StoreBudget(tmp_path / "store", tmp_path / "queue")
    recovered = identity.read_bytes()
    assert uuid.UUID(recovered.decode()).hex == recovered.decode()
    assert published is None or recovered == published
    assert budget.StoreBudget(tmp_path / "store", tmp_path / "queue").owner == controller.owner


@pytest.mark.parametrize("fault", ["invalid_cap", "invalid_identity", "permission"])
def test_managed_admission_failure_keeps_reads_and_denies_all_execution(tmp_path, monkeypatch, fault):
    from fidelis.config import _DEFAULTS

    memory = memory_for(tmp_path, 3)
    original_identity = (tmp_path / "store/.fidelis-store-id").read_bytes()
    queued_source(memory, "Synthetic pending source with a verification condition.", kind="store")
    memory.vector_store.rows["read-id"] = {"data": "Synthetic existing readable record", "user_id": "agent"}
    cfg = {**_DEFAULTS, "user_id": "agent", "store_path": str(tmp_path / "store"),
           "max_records": 0 if fault == "invalid_cap" else 3}
    if fault == "invalid_identity":
        (tmp_path / "store/.fidelis-store-id").write_text("")
    boots, attempts = [], []
    configure = server.configure_budget
    denied = True

    def admission(*args):
        attempts.append(1)
        if fault == "permission" and denied:
            raise PermissionError("synthetic metadata permission failure")
        configure(*args)

    monkeypatch.setattr(server, "_boot", lambda _: boots.append(1) or memory)
    monkeypatch.setattr(server, "configure_budget", admission)
    monkeypatch.setattr(server, "configure_temporal", lambda *a: None)
    monkeypatch.setattr(server, "reconcile_temporal_index", lambda _: None)
    holder = server.MemoryHolder(cfg)
    handler = server.make_handler(holder, cfg)
    read = _post_to_handler(handler, "/get", {"id": "read-id"})
    assert read["text"] == "Synthetic existing readable record" and holder.ready and not holder.write_available
    monkeypatch.setattr(memory.embedding_model, "embed", lambda *a, **k: pytest.fail("denied admission embedded"))
    before = {p: p.read_bytes() for p in (tmp_path / "queue").rglob("*.json")}
    for route in ("/store", "/add"):
        result = _post_to_handler(handler, route, {"text": "Synthetic denied write with a verification condition."})
        assert result["status"] == "rejected" and result["reason"] == "budget_unavailable"
    status, manual = _get_to_handler(handler, "/replay")
    assert status == 503 and manual["status"] == "rejected" and manual["remaining"] is None
    with monkeypatch.context() as direct:
        direct.setattr(degrade, "_queue_dir", lambda: pytest.fail("denied replay accessed queue"))
        direct.setattr(degrade, "_ensure_queue", lambda: pytest.fail("denied write accessed queue"))
        assert degrade.replay_queue(memory, "agent")["remaining"] is None
        with pytest.raises(budget.BudgetHeld):
            degrade.queue_write("Synthetic denied source", "agent", budget=memory._fidelis_budget)
        with pytest.raises(budget.BudgetHeld):
            memory._fidelis_budget.guard(memory)
    for _ in range(degrade.MAX_ATTEMPTS + 1):
        assert degrade.replay_queue(holder.get_for_write(), "agent")["status"] == "rejected"
    assert {p: p.read_bytes() for p in (tmp_path / "queue").rglob("*.json")} == before and memory.llm.calls == 0
    assert len(attempts) == len(boots) == 1 and len(memory.vector_store.rows) == 1
    denied = False
    cfg["max_records"] = 3
    if fault == "invalid_identity":
        assert (tmp_path / "store/.fidelis-store-id").read_bytes() == b""
        (tmp_path / "store/.fidelis-store-id").write_bytes(original_identity)
    holder._admission_attempt_at -= holder._retry_cooldown_s + 1
    assert holder.get_for_write() is memory and holder.write_available
    assert len(boots) == 1 and len(attempts) == 2


def test_admission_recovery_never_holds_cached_read_lock(tmp_path, monkeypatch):
    import threading

    memory = memory_for(tmp_path)
    started, release = threading.Event(), threading.Event()
    configure = server.configure_budget
    attempts = []

    def admission(*args):
        attempts.append(1)
        if len(attempts) == 1:
            raise PermissionError("synthetic first setup failure")
        started.set()
        assert release.wait(5)
        configure(*args)

    monkeypatch.setattr(server, "_boot", lambda _: memory)
    monkeypatch.setattr(server, "configure_budget", admission)
    monkeypatch.setattr(server, "configure_temporal", lambda *a: None)
    monkeypatch.setattr(server, "reconcile_temporal_index", lambda _: None)
    holder = server.MemoryHolder({"store_path": str(tmp_path / "store")})
    assert holder.get() is memory and not holder.write_available
    holder._admission_attempt_at = None
    with ThreadPoolExecutor(2) as pool:
        recovery = pool.submit(holder.get_for_write)
        try:
            assert started.wait(2)
            assert pool.submit(holder.get).result(timeout=1) is memory
            assert not holder.write_available
        finally:
            release.set()
        assert recovery.result(timeout=2) is memory and holder.write_available


@pytest.mark.parametrize("explicit", [False, True])
def test_pending_dedup_preserves_original_caller_id_intent(tmp_path, monkeypatch, explicit):
    monkeypatch.setenv("COGITO_RELATION_ENVELOPES_V1", "1")
    memory = memory_for(tmp_path, 4)
    memory.embedding_model.fail = True
    text = "Synthetic stable-ID input with a verification condition."
    first = degrade.safe_add(memory, text, "agent", kind="store", record_id="requested-a" if explicit else None)
    second = degrade.safe_add(memory, text, "agent", kind="store", record_id="requested-b" if explicit else None)
    assert first["status"] == second["status"] == "queued"
    assert (first["id"] != second["id"]) == explicit
    assert degrade.queued_count() == (2 if explicit else 1)
    if explicit:
        repeated = degrade.safe_add(memory, text, "agent", kind="store", record_id="requested-b")
        assert repeated["id"] == "requested-b" and degrade.queued_count() == 2


def test_explicit_id_does_not_collapse_into_another_stored_duplicate(tmp_path, monkeypatch):
    monkeypatch.setenv("COGITO_RELATION_ENVELOPES_V1", "1")
    memory = memory_for(tmp_path, 2)
    degrade.configure_temporal(tmp_path / "store")
    text = "Synthetic identical text with separately requested stable identity."
    ordinary = degrade.safe_add(memory, text, "agent", kind="store")
    explicit = degrade.safe_add(memory, text, "agent", kind="store", record_id="requested-id")
    assert ordinary["status"] == explicit["status"] == "stored"
    assert ordinary["id"] != explicit["id"] == "requested-id" and len(memory.vector_store.rows) == 2
    repeated = degrade.safe_add(memory, text, "agent", kind="store", record_id="requested-id")
    assert repeated["status"] == "duplicate" and repeated["id"] == "requested-id"


@pytest.mark.parametrize("terminal", ["dead", "partial"])
def test_pending_matches_prefer_live_and_hold_terminal_sources(tmp_path, monkeypatch, terminal):
    memory = memory_for(tmp_path, 5)
    controller = memory._fidelis_budget
    rec = {"text": "Synthetic pending duplicate source", "user_id": "agent", "kind": "store",
           "metadata": {}, "id": "live-id", "_budget_owner": controller.owner}
    held = dict(rec, id="held-id", status="partial")
    held_path = tmp_path / "queue" / ("dead/held.json" if terminal == "dead" else "held.json")
    live = (tmp_path / "queue/live.json", rec)
    for entries in ([(held_path, held), live], [live, (held_path, held)]):
        monkeypatch.setattr(controller, "sources", lambda: entries)
        assert controller.pending_normal(rec["text"], "agent", {}) == "live-id"
        assert controller.enqueue(memory.vector_store, dict(rec, id="new-id"), lambda _: pytest.fail("duplicate queued")) == "live-id"
        with pytest.raises(budget.BudgetUnavailable):
            controller.pending_normal(rec["text"], "agent", {}, "held-id")
        with pytest.raises(budget.BudgetUnavailable):
            controller.enqueue(memory.vector_store, dict(held), lambda _: pytest.fail("terminal retried"), record_id="held-id")


def _get_to_handler(handler_cls, path):
    handler = handler_cls.__new__(handler_cls)
    handler.wfile, handler.path = io.BytesIO(), path
    handler.command, handler.requestline = "GET", f"GET {path} HTTP/1.1"
    handler.client_address = ("127.0.0.1", 12345)
    statuses = []
    handler.send_response = statuses.append
    handler.send_header = handler.end_headers = lambda *a: None
    handler.do_GET()
    return statuses[0], json.loads(handler.wfile.getvalue())


@pytest.mark.parametrize("queue_unreadable", [False, True])
def test_health_keeps_admission_failure_after_successful_async_read_probe(tmp_path, monkeypatch, queue_unreadable):
    import time

    memory = memory_for(tmp_path)
    memory.vector_store.rows["read-id"] = {"data": "Synthetic readable existing record", "user_id": "agent"}
    cfg = {"store_path": str(tmp_path / "store"), "max_records": 0, "user_id": "agent"}
    monkeypatch.setattr(server, "_boot", lambda _: memory)
    monkeypatch.setattr(server, "configure_temporal", lambda *a: None)
    monkeypatch.setattr(server, "reconcile_temporal_index", lambda _: None)
    holder = server.MemoryHolder(cfg)
    handler = server.make_handler(holder, cfg)
    if queue_unreadable:
        monkeypatch.setattr(server, "queued_count", lambda: (_ for _ in ()).throw(PermissionError("synthetic queue read denial")))
    _, unloaded = _get_to_handler(handler, "/health")
    assert not unloaded["read_ready"] and not unloaded["write_available"] and not holder.ready
    assert _post_to_handler(handler, "/get", {"id": "read-id"})["text"] == "Synthetic readable existing record"
    handler.prime_health()
    deadline = time.monotonic() + 2
    while True:
        _, loaded = _get_to_handler(handler, "/health")
        assert loaded["status"] == "degraded" and not loaded["write_available"]
        if loaded["read_ready"]:
            break
        assert time.monotonic() < deadline
        time.sleep(0.01)
    assert loaded["count"] == 1 and holder.ready
    assert loaded["queued"] == (None if queue_unreadable else 0)


def test_deliberately_unbudgeted_legacy_holder_stays_defined(tmp_path, monkeypatch):
    memory = SimpleNamespace(vector_store=Store(), embedding_model=Embedder())
    budget.configure(memory, {}, tmp_path / "queue")
    monkeypatch.setattr(server, "_boot", lambda _: memory)
    monkeypatch.setattr(server, "configure_temporal", lambda *a: None)
    monkeypatch.setattr(server, "reconcile_temporal_index", lambda _: None)
    holder = server.MemoryHolder({"user_id": "agent"})
    assert holder.get() is memory and holder.write_available
    assert not hasattr(memory, "_fidelis_budget")
    result = _post_to_handler(server.make_handler(holder, {"user_id": "agent"}), "/store",
                              {"text": "Synthetic explicitly unbudgeted legacy write."})
    assert result["status"] == "stored" and len(memory.vector_store.rows) == 1


@pytest.mark.parametrize("existing", ["malformed", "symlink"])
def test_existing_identity_is_never_replaced_or_deleted(tmp_path, existing):
    identity = tmp_path / "store/.fidelis-store-id"
    identity.parent.mkdir()
    target = tmp_path / "preserved-metadata"
    target.write_text("synthetic malformed metadata")
    if existing == "symlink":
        identity.symlink_to(target)
    else:
        identity.write_bytes(target.read_bytes())
    with pytest.raises(budget.BudgetUnavailable):
        budget.StoreBudget(identity.parent, tmp_path / "queue")
    assert identity.read_bytes() == target.read_bytes()
    assert identity.is_symlink() == (existing == "symlink")


@pytest.mark.parametrize("change", ["text", "user", "source", "terminal"])
@pytest.mark.parametrize("available", [False, True])
def test_pending_explicit_identity_never_discards_original(tmp_path, monkeypatch, change, available):
    monkeypatch.setenv("COGITO_RELATION_ENVELOPES_V1", "1")
    monkeypatch.setattr(degrade.time, "time", lambda: 1234.5)
    memory = memory_for(tmp_path, 5)
    memory.embedding_model.fail = True
    text, metadata = "Synthetic retained evidence with a verification condition.", {"source": "origin-A"}
    first = degrade.safe_add(memory, text, "agent", kind="store", record_id="same", metadata=metadata)
    retry = degrade.safe_add(memory, text, "agent", kind="store", record_id="same", metadata=metadata)
    assert first["status"] == retry["status"] == "queued" and first["id"] == retry["id"] == "same"
    if change == "terminal":
        path = next(degrade._queue_dir().glob("*.json"))
        path.write_text(json.dumps(dict(json.loads(path.read_text()), status="partial")))
    before = {p: p.read_bytes() for p in degrade._queue_dir().rglob("*.json")}
    memory.embedding_model.fail = not available
    result = degrade.safe_add(memory, text + (" Changed." if change == "text" else ""),
                             "other" if change == "user" else "agent", kind="store", record_id="same",
                             metadata={"source": "origin-B"} if change == "source" else metadata)
    assert result["status"] == "rejected"
    assert result["reason"] == ("budget_unavailable" if change == "terminal" else "id_conflict")
    assert {p: p.read_bytes() for p in degrade._queue_dir().rglob("*.json")} == before
    assert not memory.vector_store.rows


def test_managed_publication_preserves_other_owner_and_legacy_sources(tmp_path, monkeypatch):
    monkeypatch.setattr(degrade.time, "time", lambda: 1234.5)
    legacy_id = degrade.queue_write("Synthetic legacy source", "agent", kind="store", record_id="same")
    left, right = memory_for(tmp_path / "left", 5), memory_for(tmp_path / "right", 5)
    before = {p: p.read_bytes() for p in degrade._queue_dir().glob("*.json")}
    for memory in (left, right):
        assert degrade.queue_write("Synthetic managed source", "agent", kind="store", record_id="same",
                                   budget=memory._fidelis_budget, store=memory.vector_store) == "same"
    records = [json.loads(p.read_text()) for p in degrade._queue_dir().glob("*.json")]
    assert len(records) == 3 and all(rec["id"] == legacy_id for rec in records)
    assert {rec.get("_budget_owner") for rec in records} == {None, left._fidelis_budget.owner, right._fidelis_budget.owner}
    assert all(p.read_bytes() == data for p, data in before.items())
    with pytest.raises(FileExistsError):
        budget.publish_exclusive(next(iter(before)), b"replacement")
    assert all(p.read_bytes() == data for p, data in before.items())


@pytest.mark.parametrize("change", ["source", "validity", "relations", "ignored"])
def test_explicit_retry_uses_persisted_envelope_and_declared_time(tmp_path, monkeypatch, change):
    monkeypatch.setenv("COGITO_RELATION_ENVELOPES_V1", "1")
    memory = memory_for(tmp_path, 2)
    degrade.configure_temporal(tmp_path / "store")
    text = "Synthetic retained evidence with a verification condition."
    relation = {"type": "follows", "target_record_id": "prior-A", "support_text": "retained evidence"}
    metadata = {"source": "origin-A", "valid_from": "2026-01-01T00:00:00Z",
                "valid_to": "2027-01-01T00:00:00Z", "relation_declarations_v2": [relation]}
    assert degrade.safe_add(memory, text, "agent", kind="store", record_id="same", metadata=metadata)["status"] == "stored"
    before = dict(memory.vector_store.rows["same"])
    assert degrade.safe_add(memory, text, "agent", kind="store", record_id="same", metadata=metadata)["status"] == "duplicate"
    changed = dict(metadata)
    changed.update({"source": "origin-B"} if change == "source" else {"valid_to": "2028-01-01T00:00:00Z"}
                   if change == "validity" else {"relation_declarations_v2": [dict(relation, target_record_id="prior-B")]}
                   if change == "relations" else {"ignored_hint": "not persisted"})
    result = degrade.safe_add(memory, text, "agent", kind="store", record_id="same", metadata=changed)
    assert result["status"] == ("duplicate" if change == "ignored" else "rejected")
    if change != "ignored":
        assert result["reason"] == "id_conflict"
    assert memory.vector_store.rows["same"] == before and len(memory.vector_store.rows) == 1


def queued_source(memory, text, *, kind="store", **kwargs):
    rid = degrade.queue_write(text, "agent", kind=kind, budget=memory._fidelis_budget,
                              store=memory.vector_store, **kwargs)
    path = next(p for p in degrade._queue_dir().glob("*.json") if json.loads(p.read_text())["id"] == rid)
    return rid, path


def test_pending_retry_compares_only_retained_metadata(tmp_path):
    memory = memory_for(tmp_path, 3)
    text = "Synthetic pending record with a retained source and ignored client label."
    metadata = {"source": "first", "label": "ignored"}
    memory.embedding_model.fail = True
    queued = degrade.safe_add(memory, text, "agent", kind="store", metadata=metadata)
    memory.embedding_model.fail = False
    retry = degrade.safe_add(memory, text, "agent", kind="store", metadata=metadata)
    assert retry["status"] == "queued" and retry["id"] == queued["id"]
    assert not memory.vector_store.rows
    other = degrade.safe_add(memory, text, "agent", kind="store", metadata={"source": "second"})
    assert other["status"] == "stored"
    assert degrade.replay_queue(memory, "agent")["replayed"] == 1
    assert set(memory.vector_store.rows) == {queued["id"], other["id"]}


def test_retirement_conflict_does_not_block_next_source(tmp_path):
    memory = memory_for(tmp_path, 4, store=RejectingStore())
    _, first = queued_source(memory, "Synthetic rejected fact")
    rec = json.loads(first.read_text())
    first.unlink()
    first = first.with_name("000-first.json")
    first.write_text(json.dumps(dict(rec, attempts=degrade.MAX_ATTEMPTS - 1)))
    dead = degrade._dead_dir() / first.name
    dead.parent.mkdir(exist_ok=True)
    dead.write_bytes(b"previous dead letter")
    rid, second = queued_source(memory, "Synthetic unrelated healthy retained source.")
    second.rename(second.with_name("zzz-second.json"))
    stats = degrade.replay_queue(memory, "agent")
    assert stats["failed"] == stats["remaining"] == stats["replayed"] == 1
    assert first.exists() and dead.read_bytes() == b"previous dead letter"
    assert list(memory.vector_store.rows) == [rid]


def test_interrupted_verbatim_nonwrite_releases_attempt_and_target(tmp_path):
    memory = memory_for(tmp_path)
    rid, path = queued_source(memory, "Synthetic interrupted store before persistence.")
    rec = json.loads(path.read_text())
    rec["_budget_attempts"] = [{"id": rid, "event": "ADD", "hash": "target"}]
    rec["_budget_target"] = "target"
    path.write_text(json.dumps(rec))
    assert memory._fidelis_budget.prior_actions(memory.vector_store, path) == []
    assert budget._unapplied_store(json.loads(path.read_text()))


@pytest.mark.parametrize("limit", [1, 3])
@pytest.mark.parametrize("failure", ["embedding", "insert"])
def test_dead_plain_source_client_retry_and_original_recovery(tmp_path, limit, failure, monkeypatch):
    memory = memory_for(tmp_path, limit)
    degrade.configure_temporal(tmp_path / "store")
    text = "Synthetic plain source with a durable verification condition."
    memory.embedding_model.fail = text
    original = degrade.safe_add(memory, text, "agent", kind="store")
    with monkeypatch.context() as patch:
        if failure == "insert":
            memory.embedding_model.fail = False
            patch.setattr(memory.vector_store, "insert", lambda **kwargs: None)
        for _ in range(degrade.MAX_ATTEMPTS):
            degrade.replay_queue(memory, "agent")
    memory.embedding_model.fail = True
    dead = next((degrade._queue_dir() / "dead").glob("*.json"))
    before = dead.read_bytes()
    held = degrade.safe_add(memory, text, "agent", kind="store")
    assert held["retained_ids"] == [original["id"]] and "retained source" in held["next_action"]
    assert degrade.queued_count() == 0 and dead.read_bytes() == before
    memory.embedding_model.fail = False
    fresh = degrade.safe_add(memory, text, "agent", kind="store")
    assert fresh["status"] == ("stored" if limit == 3 else "rejected")
    if limit == 3:
        assert fresh["id"] != original["id"] and len(memory.vector_store.rows) == 1
    else:
        assert fresh["reason"] == "budget_exceeded" and not memory.vector_store.rows
        active = degrade._queue_dir() / dead.name
        occupied = json.dumps(dict(json.loads(before), text="Synthetic other active destination")).encode()
        active.write_bytes(occupied)
        with pytest.raises(FileExistsError):
            memory._fidelis_budget.restore_source(memory.vector_store, dead)
        assert active.read_bytes() == occupied and dead.read_bytes() == before
        active.unlink()
        assert memory._fidelis_budget.restore_source(memory.vector_store, dead) == original["id"]
        assert active.read_bytes() == before
        code, replay = _get_to_handler(server.make_handler(memory, {"user_id": "agent"}), "/replay")
        assert code == 200 and replay["replayed"] == 1 and replay["remaining"] == 0
        assert list(memory.vector_store.rows) == [original["id"]]
        assert degrade.safe_add(memory, text, "agent", kind="store")["status"] == "duplicate"
    assert limit == 1 or dead.read_bytes() == before


@pytest.mark.parametrize("evidence", ["attempt", "action", "partial", "unknown", "explicit", "present"])
def test_terminal_source_inspection_is_not_an_automatic_retry(tmp_path, monkeypatch, evidence):
    memory = memory_for(tmp_path, 3)
    text = "Synthetic retained source requiring deliberate inspection."
    rid, path = queued_source(memory, text)
    rec = json.loads(path.read_text())
    if evidence == "attempt":
        rec["_budget_attempts"] = [{"id": rid, "event": "ADD", "hash": "unknown"}]
    elif evidence == "action":
        rec["actions"] = [{"id": rid, "event": "ADD"}]
    elif evidence in {"partial", "unknown"}:
        rec["status"] = evidence
    elif evidence == "present":
        memory.vector_store.rows[rid] = {"data": text, "user_id": "agent"}
    path.write_text(json.dumps(rec))
    degrade._move_to_dead(path)
    dead = degrade._dead_dir() / path.name
    before = dead.read_bytes()
    monkeypatch.setenv("COGITO_RELATION_ENVELOPES_V1", "1" if evidence == "explicit" else "0")
    result = degrade.safe_add(memory, text, "agent", kind="store",
                              record_id=rid if evidence == "explicit" else None)
    assert result["status"] == "rejected" and result["retained_ids"] == [rid]
    assert dead.read_bytes() == before and degrade.queued_count() == 0
    if evidence != "explicit":
        with pytest.raises(budget.RetainedSource):
            memory._fidelis_budget.restore_source(memory.vector_store, dead)


def interrupted_source(memory, kind, monkeypatch):
    rid, path = queued_source(memory, "Synthetic source interrupted after verified persistence.", kind=kind)
    path = path.resolve()
    unlink = type(path).unlink

    class Crash(BaseException):
        pass

    def crash(candidate, *args, **kwargs):
        if candidate == path:
            raise Crash()
        return unlink(candidate, *args, **kwargs)

    with monkeypatch.context() as crashing:
        crashing.setattr(type(path), "unlink", crash)
        with pytest.raises(Crash):
            degrade.replay_queue(memory, "agent")
    rec = json.loads(path.read_text())
    target = rec["_budget_attempts"][0]["id"]
    assert target in memory.vector_store.rows
    return target, path


@pytest.mark.parametrize("kind", ["store", "add"])
@pytest.mark.parametrize("operation", ["UPDATE", "DELETE"])
def test_native_mutation_settles_other_interrupted_source(tmp_path, monkeypatch, kind, operation):
    memory = memory_for(tmp_path, 5, [{"event": "ADD", "text": "Synthetic extracted original"}])
    degrade.configure_temporal(tmp_path / "store")
    target, path = interrupted_source(memory, kind, monkeypatch)
    guarded, audit = memory._fidelis_budget.guard(memory)
    if operation == "UPDATE":
        guarded.update(target, text="Synthetic legitimate replacement")
    else:
        guarded.delete(target)
    assert audit.actions[0]["event"] == operation and not path.exists()
    assert not memory._fidelis_budget.uncertain.exists()
    if kind == "add":
        terminal = json.loads((degrade._dead_dir() / path.name).read_text())
        assert terminal["actions"][0]["id"] == target and terminal["_budget_history"]
        assert "_budget_attempts" not in terminal
    result = degrade.replay_queue(memory, "agent")
    assert result["remaining"] == result["failed"] == 0
    assert (target in memory.vector_store.rows) == (operation == "UPDATE")
    if operation == "UPDATE":
        assert memory.vector_store.rows[target]["data"] == "Synthetic legitimate replacement"
    assert degrade.safe_add(memory, "Synthetic unrelated later admission.", "agent", kind="store")["status"] == "stored"


@pytest.mark.parametrize("failure", ["index", "directory"])
def test_source_finalization_failure_prevents_native_mutation(tmp_path, monkeypatch, failure):
    memory = memory_for(tmp_path, 3)
    degrade.configure_temporal(tmp_path / "store")
    target, path = interrupted_source(memory, "store", monkeypatch)
    original = dict(memory.vector_store.rows[target])

    def unavailable(*args, **kwargs):
        raise OSError("synthetic durable finalization failure")

    with monkeypatch.context() as broken:
        if failure == "index":
            broken.setattr(degrade.temporal_index(), "record_write", unavailable)
        else:
            broken.setattr(budget, "_sync_directory", unavailable)
        guarded, audit = memory._fidelis_budget.guard(memory)
        with pytest.raises(OSError):
            guarded.update(target, text="Synthetic replacement after durable cleanup")
        assert memory.vector_store.rows[target] == original and not audit.actions
        assert not memory._fidelis_budget.uncertain.exists()
        assert failure != "index" or path.exists()
    guarded, _ = memory._fidelis_budget.guard(memory)
    guarded.update(target, text="Synthetic replacement after durable cleanup")
    assert not path.exists() and memory.vector_store.rows[target]["data"].endswith("durable cleanup")


@pytest.mark.parametrize("operation", ["UPDATE", "DELETE"])
@pytest.mark.parametrize("queue_layout", ["absolute", "relative", "named-dead"])
def test_mutation_during_replay_preserves_current_journal_and_skips_settled_path(
    tmp_path, monkeypatch, operation, queue_layout,
):
    if queue_layout == "relative":
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("FIDELIS_QUEUE_DIR", "queue")
    elif queue_layout == "named-dead":
        monkeypatch.setenv("FIDELIS_QUEUE_DIR", str(tmp_path / "dead"))
    memory = memory_for(tmp_path, 5)
    degrade.configure_temporal(tmp_path / "store")
    target, old_path = interrupted_source(memory, "store", monkeypatch)
    future = old_path.with_name("z-future.json")
    old_path.rename(future)
    _, current = queued_source(memory, "Synthetic current replay mutation.", kind="add")
    os.utime(future, (current.stat().st_mtime + 1,) * 2)  # Its turn comes after the current one.
    seen = []

    def mutate(self, text, user_id):
        if operation == "UPDATE":
            self.update(target, text="Synthetic intermediate value")
            self.update(target, text="Synthetic replay replacement")
        else:
            self.delete(target)
        seen.append(json.loads(current.read_text())["_budget_attempts"])
        assert not future.exists() and current.exists()
        return {"results": [{"id": target, "event": item["event"], "memory": item["memory"]}
                            for item in self.vector_store.actions]}

    monkeypatch.setattr(type(memory), "add", mutate)
    with ThreadPoolExecutor(1) as pool:
        result = pool.submit(degrade.replay_queue, memory, "agent").result(timeout=5)
    assert result["replayed"] == 1 and result["remaining"] == result["failed"] == 0
    assert seen[0][-1]["event"] == operation and not memory._fidelis_budget.uncertain.exists()
    assert (target in memory.vector_store.rows) == (operation == "UPDATE")


@pytest.mark.parametrize("path", ["/store", "/add"])
@pytest.mark.parametrize("status", ["rejected", "unknown"])
def test_http_acknowledgement_survives_queue_count_failure(tmp_path, monkeypatch, path, status):
    memory = memory_for(tmp_path)
    ack = {"status": status, "reason": "budget_unavailable" if status == "rejected" else "write_outcome_unknown",
           "attempted_ids": ["attempted-id"], "actions": [{"id": "verified-id", "event": "ADD"}]}
    monkeypatch.setattr(server, "safe_add", lambda *a, **k: ack)
    monkeypatch.setattr(server, "queued_count", lambda: (_ for _ in ()).throw(PermissionError("synthetic denial")))
    result = _post_to_handler(server.make_handler(memory, {"user_id": "agent"}), path, {"text": "Synthetic HTTP input"})
    assert result == {**ack, "queued_total": None}
