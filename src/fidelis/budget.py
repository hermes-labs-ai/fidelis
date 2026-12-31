"""Record-count admission around the existing store and durable write queue."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import struct
import tempfile
import uuid
from contextlib import contextmanager, nullcontext
from itertools import chain
from pathlib import Path
from types import SimpleNamespace

from filelock import FileLock

DEFAULT_MAX_RECORDS = 10_000


class BudgetExceeded(Exception):
    """A write would exceed the configured record count."""


class BudgetUnavailable(Exception):
    """Admission cannot establish the current retained count."""


class BudgetHeld(BudgetUnavailable):
    """Store-wide inventory or readback is unavailable; retain pending sources."""


class IdConflict(BudgetUnavailable):
    """An explicit identity already owns incompatible evidence."""


class RetainedSource(BudgetUnavailable):
    def __init__(self, matches):
        self.ids = sorted({rec["id"] for _, rec in matches})


class UnavailableBudget:
    """Managed admission failed; this is distinct from an unbudgeted SDK path."""

    def guard(self, *args, **kwargs):
        raise BudgetHeld("managed write admission is unavailable")


def _pending_match(matches, dead):
    live = [rec for path, rec in matches
            if path.parent != dead and rec.get("status") != "partial"]
    if live:
        return live[0]["id"]
    if matches:
        raise RetainedSource(matches)
    return None


def _source_semantics(rec):
    metadata = dict(rec.get("metadata") or {})
    metadata.pop("_pending_supersedes_check", None)
    return rec.get("text"), rec.get("user_id"), rec.get("kind"), metadata


def _unapplied_store(rec):
    return (rec.get("kind") == "store" and rec.get("status") not in {"partial", "unknown"}
            and not any(rec.get(key) for key in
                        ("_budget_attempts", "_budget_target", "_budget_history", "actions")))


class DuplicateRecord(Exception):
    def __init__(self, record_id: str):
        self.record_id = record_id


class PendingRecord(DuplicateRecord):
    """An identical source already has a durable queue reservation."""


def rejection(reason: str, cause=None) -> dict:
    if isinstance(cause, RetainedSource):
        return {"status": "rejected", "reason": reason, "retained_ids": cause.ids,
                "next_action": "Inspect retained source IDs " + ", ".join(cause.ids)
                + "; see full-reference.md#recovering-a-plain-dead-source. Do not repeat partial or unknown writes."}
    return {"status": "rejected", "reason": reason,
            "next_action": "Inspect retained records and queue sources; deliberately raise max_records if more capacity is needed."
            if reason == "budget_exceeded" else "Restore verified store/queue readback and inspect attempted IDs before retrying."}


def _hash(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False).encode()).hexdigest()


def _attempt_key(event: dict) -> tuple:
    after = event.get("after")
    return event["id"], event["event"], event["hash"], _hash(after) if after is not None else None


def _claim(action: dict) -> tuple:
    memory = action.get("memory")
    return action.get("id"), action.get("event"), (
        memory if action.get("event") != "DELETE" and isinstance(memory, str) else None)


def _atomic(path: Path, payload: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as output:
        json.dump(payload, output)
        output.flush()
        os.fsync(output.fileno())
    os.replace(temp, path)
    _sync_directory(path.parent)


def _sync_directory(path):
    if os.name == "nt":
        # The Windows CRT cannot open directories for fsync. The files are
        # flushed before publication and link/rename operations are atomic.
        return
    directory = os.open(path, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def publish_exclusive(path: Path, data: bytes) -> None:
    """Publish durable complete bytes without replacing any existing path."""
    descriptor, staging = tempfile.mkstemp(prefix=f".{path.name}-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(data)
            output.flush()
            os.fsync(output.fileno())
        os.link(staging, path)
        _sync_directory(path.parent)
    finally:
        Path(staging).unlink(missing_ok=True)


def _get(store, record_id):
    try:
        return store.get(record_id)
    except IndexError:
        # mem0 2.0's Chroma adapter indexes the first result even when the
        # ID is absent. Confirm absence through Chroma's bounded ID lookup.
        result = store.collection.get(ids=[record_id], include=["metadatas"])
        if not result["ids"]:
            return None
        return SimpleNamespace(payload=result["metadatas"][0])


def _vector_hash(vector) -> str:
    # Chroma stores float32; normalize requested and returned embeddings alike.
    return hashlib.sha256(b"".join(struct.pack("!f", float(v)) for v in vector)).hexdigest()


def _snapshot(store, record_id):
    try:
        result = store.collection.get(ids=[record_id], include=["metadatas", "embeddings"])
        if not result["ids"]:
            return None, None
        if result["ids"] != [record_id]:
            raise ValueError("readback identity differs")
        payload = dict(result["metadatas"][0])
        return {"payload": _hash(payload), "vector": _vector_hash(result["embeddings"][0])}, payload
    except Exception as exc:
        raise BudgetHeld("full mutation readback is unavailable") from exc


def _event_state(store, event):
    if event["event"] == "ADD":
        row = _get(store, event["id"])
        payload = dict(row.payload) if row is not None else None
        return ("original" if payload is None else
                "applied" if _hash(payload) == event["hash"] else "unknown"), payload
    snapshot, payload = _snapshot(store, event["id"])
    if event["event"] == "DELETE" and snapshot is None:
        return "applied", payload
    if "after" in event and snapshot == event["after"]:
        return "applied", payload
    if "before" in event and snapshot == event["before"]:
        return "original", payload
    return "unknown", payload


def seed_destination(owner: str, user_id: str) -> str:
    """Derive the import scope from the persistent store and collection owner."""
    return hashlib.sha256(f"fidelis-seed\0{owner}\0{user_id}".encode()).hexdigest()


class StoreBudget:
    """Serialize admission, keeping Chroma and retained queue files authoritative.

    The queue lock precedes the store lock everywhere. No admission lock may be
    held while invoking mem0.add: mem0 performs its inserts on a worker thread.
    """

    def __init__(self, store_path: str | Path, queue_dir: str | Path,
                 max_records: int = DEFAULT_MAX_RECORDS, collection_name: str = "cogito_memory"):
        if isinstance(max_records, bool) or not isinstance(max_records, int) or max_records < 1:
            raise ValueError("max_records must be a positive integer")
        self.root = Path(store_path).expanduser().resolve()
        self.queue = Path(queue_dir).expanduser().resolve()
        self.dead = self.queue / "dead"
        self.limit = max_records
        self._check_queue_layout()
        # A whole-store backup carries this identity to its restored path.
        # Paths alone would strand its previously admitted queue sources.
        with self.locked():
            # Health must distinguish this queue from a replacement at the
            # same path. Failure to sample it does not change admission.
            try:
                self.queue_identity = self.queue.stat()
            except OSError:
                self.queue_identity = None
            identity_path = self.root / ".fidelis-store-id"
            if identity_path.is_symlink() or (identity_path.exists() and not identity_path.is_file()):
                raise BudgetUnavailable("store identity must be a regular metadata file")
            if not identity_path.exists():
                try:
                    publish_exclusive(identity_path, uuid.uuid4().hex.encode())
                except FileExistsError:
                    pass  # An independently published identity must never be replaced.
            if identity_path.is_symlink() or not identity_path.is_file():
                raise BudgetUnavailable("store identity must be a regular metadata file")
            try:
                identity = uuid.UUID(identity_path.read_text()).hex
            except (OSError, ValueError) as exc:
                raise BudgetUnavailable("store identity is unavailable; restore its metadata with the store") from exc
        self.owner = hashlib.sha256(f"{identity}\0{collection_name}".encode()).hexdigest()
        self.uncertain = self.root / f".fidelis-budget-uncertain-{self.owner[:16]}.journal"

    @contextmanager
    def locked(self):
        self.queue.mkdir(parents=True, exist_ok=True)
        self.root.mkdir(parents=True, exist_ok=True)
        with FileLock(str(self.queue / ".admission.lock")), FileLock(
            str(self.root / ".fidelis-admission.lock")
        ):
            yield

    @contextmanager
    def replay_claim(self):
        with FileLock(str(self.queue / ".replay.lock")):
            yield

    def _check_queue_layout(self) -> None:
        if self.dead.is_symlink():
            raise BudgetHeld("dead-letter directory must be owned by the queue")
        for path in (self.queue, self.dead):
            if (path == self.root or (path / ".fidelis-store-id").exists()
                    or (path / "chroma.sqlite3").exists()):
                raise BudgetHeld("use a FIDELIS_QUEUE_DIR separate from the store directory")

    def sources(self) -> list[tuple[Path, dict]]:
        self._check_queue_layout()
        try:
            try:
                dead_paths = list(self.dead.iterdir())
            except FileNotFoundError:
                dead_paths = []
            paths = chain(self.queue.iterdir(), dead_paths)
            return [(path, self.read_source(path)) for path in paths if path.suffix == ".json"]
        except OSError as exc:
            raise BudgetHeld("retained queue inventory is unavailable") from exc

    @staticmethod
    def read_source(path: Path) -> dict:
        if path.is_symlink() or not path.is_file():
            raise BudgetHeld("queue source is not a regular file")
        try:
            rec = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            return {}
        if (not isinstance(rec, dict)
                or not all(isinstance(rec.get(key), str) and rec[key] for key in ("id", "text", "user_id"))
                or not isinstance(rec.get("metadata", {}), (dict, type(None)))):
            return {}
        return rec

    def check_uncertain(self, store) -> None:
        if not self.uncertain.exists():
            return
        try:
            events = json.loads(self.uncertain.read_text())["events"]
            for event in events:
                state, payload = _event_state(store, event)
                if state == "unknown":
                    raise ValueError("write outcome conflicts with expected payload")
                if state == "applied" and payload is not None and payload.get("content_sha256"):
                    from fidelis.degrade import _index_write
                    _index_write(event["id"], payload)
            self.uncertain.unlink()
        except Exception as exc:
            raise BudgetHeld("a previous write outcome needs verified readback") from exc

    def retained(self, store, *, sources=None) -> int:
        self.check_uncertain(store)
        try:
            count = store.collection.count()
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise ValueError("invalid store count")
            for _, rec in self.sources() if sources is None else sources:
                # A stable-ID verbatim replay and its source are one logical
                # record only after exact readback confirms that identity.
                target = rec.get("_budget_target")
                if (rec.get("kind") == "store" and isinstance(target, str)
                        and rec.get("_budget_owner") in {None, self.owner}):
                    row = _get(store, rec["id"])
                    if row is not None and _hash(dict(row.payload)) == target:
                        continue
                count += 1
            return count
        except BudgetUnavailable:
            raise
        except Exception as exc:
            raise BudgetHeld("store inventory is unavailable") from exc

    def _check_pending_id(self, sources, record_id, semantic):
        if record_id is not None and any(
            old.get("id") == record_id and old.get("_budget_owner") == self.owner
            and semantic != _source_semantics(old) for _, old in sources
        ):
            raise IdConflict("pending record ID already holds different evidence")

    def enqueue(self, store, rec: dict, write, *, record_id: str | None = None) -> str:
        with self.locked():
            self.check_uncertain(store)
            rec["_budget_owner"] = self.owner
            semantic = _source_semantics(rec)
            correction = any((rec.get("metadata") or {}).get(k)
                             for k in ("event_at", "valid_from", "valid_to", "supersedes"))
            sources = self.sources()
            self._check_pending_id(sources, record_id, semantic)
            matches = [(path, old) for path, old in sources
                       if semantic == _source_semantics(old)
                       and old.get("_budget_owner") == self.owner
                       and (not (correction or record_id is not None) or old["id"] == rec["id"])]
            pending = _pending_match(matches, self.dead)
            if pending is not None:
                _sync_directory(self.queue)
                return pending
            if self.retained(store, sources=sources) >= self.limit:
                raise BudgetExceeded("record budget reached; raise max_records or inspect retained data")
            write(rec)
            return rec["id"]

    def pending_normal(self, text: str, user_id: str, metadata, record_id: str | None = None, *,
                       store=None, proofs=None) -> str | None:
        from fidelis.degrade import _confirm

        _confirm(store, proofs or {})
        metadata = dict(metadata or {})
        sources = self.sources()
        semantic = _source_semantics({"text": text, "user_id": user_id, "kind": "store", "metadata": metadata})
        self._check_pending_id(sources, record_id, semantic)
        if record_id is None and any(metadata.get(k) for k in ("event_at", "valid_from", "valid_to", "supersedes")):
            return None
        matches = [(path, rec) for path, rec in sources
                   if _source_semantics(rec) == semantic
                   and rec.get("_budget_owner") == self.owner
                   and (record_id is None or rec["id"] == record_id)]
        if record_id is None and store is not None:
            try:
                matches = [(path, rec) for path, rec in matches
                           if not (path.parent == self.dead and _unapplied_store(rec)
                                   and _get(store, rec["id"]) is None)]
            except Exception as exc:
                raise BudgetHeld("retained source readback is unavailable") from exc
        pending = _pending_match(matches, self.dead)
        if pending is not None:
            _sync_directory(self.queue)
        return pending

    def guard(self, memory, *, source: Path | None = None, verbatim: bool = False):
        run = copy.copy(memory)
        audit = GuardedStore(memory.vector_store, self, source=source.resolve() if source else None,
                             verbatim=verbatim)
        run.vector_store = audit
        return run, audit

    def prior_actions(self, store, path: Path) -> list[dict]:
        """Reconcile a replay interrupted after its durable attempted-ID note."""
        with self.locked():
            return self._prior_actions(store, path)

    def _prior_actions(self, store, path):
        self.check_uncertain(store)
        rec = json.loads(path.read_text())
        verified = []
        attempts = rec.get("_budget_attempts", [])
        latest = {event["id"]: event for event in attempts}
        for event in latest.values():
            try:
                state, payload = _event_state(store, event)
            except Exception as exc:
                _atomic(self.uncertain, {"events": [event]})
                raise BudgetHeld("interrupted replay readback is unavailable") from exc
            if state == "unknown":
                _atomic(self.uncertain, {"events": [event]})
                raise BudgetHeld("interrupted replay readback conflicts")
            if state == "original":
                # A later failed mutation must not erase an earlier verified prefix.
                for previous in reversed(attempts):
                    if previous is event or previous["id"] != event["id"]:
                        continue
                    previous_state, previous_payload = _event_state(store, previous)
                    if previous_state == "unknown":
                        _atomic(self.uncertain, {"events": [previous]})
                        raise BudgetHeld("earlier replay mutation needs verified readback")
                    if previous_state == "applied":
                        event, payload, state = previous, previous_payload, previous_state
                        break
            if state == "applied":
                verified.append({"id": event["id"], "event": event["event"],
                                 "memory": payload.get("data", "") if payload else ""})
        if not verified and attempts:
            rec.pop("_budget_attempts", None)
            rec.pop("_budget_target", None)
            _atomic(path, rec)
        return verified

    def terminal(self, path, actions, reason):
        """Caller holds admission locks; preserve proof before retiring a source."""
        rec = json.loads(path.read_text())
        history = rec.pop("_budget_attempts", [])
        if history:
            rec.setdefault("_budget_history", []).extend(history)
        rec.update(status="partial", actions=actions, last_error=reason)
        _atomic(path, rec)
        self.retire(path)

    def retire(self, path):
        """Move a retained source to inspection without replacing a dead letter."""
        if self.dead.is_symlink():
            raise BudgetHeld("dead-letter directory must be owned by the queue")
        self.dead.mkdir(exist_ok=True)
        target = self.dead / path.name
        try:
            os.link(path, target)
        except FileExistsError:
            if target.read_bytes() != path.read_bytes():
                raise BudgetHeld("terminal destination requires inspection")
        _sync_directory(self.dead)
        path.unlink()
        _sync_directory(path.parent)

    def complete(self, store, path):
        from fidelis.degrade import _index_write

        rec = json.loads(path.read_text())
        row = _get(store, rec["id"])
        if row is None or _hash(dict(row.payload)) != rec.get("_budget_target"):
            raise BudgetHeld("completed source needs exact readback")
        _index_write(rec["id"], dict(row.payload), strict=True)
        path.unlink()
        _sync_directory(path.parent)

    def settle_before_mutation(self, store, record_id, current):
        for path, rec in self.sources():
            if (not rec or path == current or path.parent == self.dead
                    or rec.get("_budget_owner") not in {None, self.owner}):
                continue
            if rec.get("status") == "partial":
                if any(a["id"] == record_id for a in rec.get("actions", [])):
                    self.terminal(path, rec["actions"], rec.get("last_error", "inspect accepted IDs"))
                continue
            if not any(a["id"] == record_id for a in rec.get("_budget_attempts", [])):
                continue
            actions = self._prior_actions(store, path)
            if actions:
                if rec.get("kind") == "store" and actions[0]["event"] == "ADD":
                    self.complete(store, path)
                else:
                    self.terminal(path, actions, "accepted prefix before native mutation; inspect IDs")

    def restore_source(self, store, path):
        """With writers stopped, reactivate only an unmutated owned verbatim source."""
        path = Path(path)
        with self.replay_claim(), self.locked():
            self.check_uncertain(store)
            matches = [(p, rec) for p, rec in self.sources() if p == path]
            if not matches:
                raise BudgetUnavailable("source is not in this queue")
            _, rec = matches[0]
            if not rec:
                raise BudgetUnavailable("the selected source is malformed")
            if (path.parent != self.dead or rec.get("_budget_owner") != self.owner
                    or not _unapplied_store(rec) or _get(store, rec["id"]) is not None):
                raise RetainedSource(matches)
            os.link(path, self.queue / path.name)  # Never replace an active source.
            _sync_directory(self.queue)
            path.unlink()
            _sync_directory(path.parent)
            return rec["id"]


class GuardedStore:
    def __init__(self, inner, budget: StoreBudget, *, source=None, verbatim=False):
        self.inner, self.budget = inner, budget
        self.source, self.verbatim = source, verbatim
        self.actions: list[dict] = []
        self._refused_ids: set[str] = set()
        self._accepted_inserts: set[str] = set()
        self.unknown = False
        self.failed = False
        self.unpersisted: dict[tuple, tuple[dict, str]] = {}
        self.held: set[tuple] = set()
        self.reason = None
        self.attempts: list[dict] = []
        self.duplicate_check = None
        self.on_insert = None
        self.pending_check = None

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def get(self, vector_id):
        return _get(self.inner, vector_id)

    @property
    def refused(self) -> int:
        return len(self._refused_ids)

    @contextmanager
    def _preserve_hold(self, event, ids, payloads):
        before = len(self.attempts)
        try:
            yield
        except BudgetHeld:
            if len(self.attempts) == before:
                self.held.update(_claim({"id": rid, "event": event,
                                         "memory": payload.get("data") if payload else None})
                                 for rid, payload in zip(ids, payloads))
            raise

    def _accept_insert(self, rid: str, payload: dict) -> None:
        if self.source is not None and self.verbatim:
            rec = json.loads(self.source.read_text())
            rec["_budget_target"] = _hash(payload)
            _atomic(self.source, rec)
        self.unpersisted.pop(_attempt_key({"id": rid, "event": "ADD", "hash": _hash(payload)}), None)
        self._refused_ids.discard(rid)
        if rid not in self._accepted_inserts:
            self._accepted_inserts.add(rid)
            self.actions.append({"id": rid, "event": "ADD", "memory": payload.get("data", "")})

    def _attempt(self, rid: str, event: str, payload: dict | None, **proof):
        attempt = {"id": rid, "event": event, "hash": _hash(payload) if payload is not None else None}
        attempt.update(proof)
        self.attempts.append(attempt)
        if self.source is not None:
            rec = json.loads(self.source.read_text())
            rec.setdefault("_budget_attempts", []).append(attempt)
            if self.verbatim:
                if rid != rec["id"] or payload["user_id"] != rec["user_id"] or payload["data"] != rec["text"]:
                    raise BudgetUnavailable("verbatim replay identity differs from retained source")
                rec["_budget_target"] = attempt["hash"]
            _atomic(self.source, rec)
        if event in {"UPDATE", "DELETE"}:
            # Direct mutations also need restart-safe proof before the backend call.
            _atomic(self.budget.uncertain, {"events": [attempt]})
        return attempt

    def _readback(self, attempt: dict, payload: dict | None):
        try:
            state, actual = _event_state(self.inner, attempt)
        except Exception as exc:
            self.unknown = True
            _atomic(self.budget.uncertain, {"events": [attempt]})
            raise BudgetHeld("write outcome is unknown; admission is blocked") from exc
        if state != "unknown" and attempt["event"] in {"UPDATE", "DELETE"}:
            self.budget.uncertain.unlink(missing_ok=True)
        if state != "applied":
            self.failed = True
            if state == "unknown":
                self.unknown = True
                _atomic(self.budget.uncertain, {"events": [attempt]})
                raise BudgetHeld("write readback conflicts with expected payload")
            # A final failed replay may go straight to dead letters. Clear
            # only this verified non-write, never ambiguous or earlier work.
            if self.source is not None and self.verbatim and attempt["event"] == "ADD":
                rec = json.loads(self.source.read_text())
                if rec.get("_budget_attempts") == [attempt] and rec.get("_budget_target") == attempt["hash"]:
                    rec.pop("_budget_attempts")
                    rec.pop("_budget_target")
                    _atomic(self.source, rec)
            self.unpersisted[_attempt_key(attempt)] = (attempt, payload.get("data", "") if payload else "")
            raise OSError("write did not persist")
        self.unpersisted.pop(_attempt_key(attempt), None)
        if attempt["event"] == "ADD":
            self._accept_insert(attempt["id"], payload)
        else:
            self.actions.append({"id": attempt["id"], "event": attempt["event"],
                                 "memory": payload.get("data", "") if payload else ""})

    def insert(self, *, vectors, ids, payloads):
        from fidelis.passage_index import ExistingRecords, PassageVectorStore, same_record_payload

        with self.budget.locked(), self._preserve_hold("ADD", ids, payloads):
            if self.pending_check is not None:
                pending = self.pending_check()
                if pending is not None:
                    raise PendingRecord(pending)
            if self.duplicate_check is not None:
                duplicate = self.duplicate_check()
                if duplicate is not None:
                    raise DuplicateRecord(duplicate)
            self.budget.check_uncertain(self.inner)
            new = []
            persisted = {}
            for rid, vector, payload in zip(ids, vectors, payloads):
                try:
                    existing = _get(self.inner, rid)
                except Exception as exc:
                    raise BudgetHeld("admission ID readback is unavailable") from exc
                if existing is not None:
                    actual = dict(existing.payload)
                    if isinstance(self.inner, PassageVectorStore) and same_record_payload(actual, payload):
                        # This can rebuild a passage representation after a
                        # model change without spending a canonical slot.
                        self.inner.insert(vectors=[vector], ids=[rid], payloads=[payload])
                    elif _hash(actual) != _hash(payload):
                        self._refused_ids.add(rid)
                        self.reason = "id_conflict"
                        raise BudgetUnavailable("record ID already holds different data")
                    persisted[rid] = actual
                    self._accept_insert(rid, actual)
                    continue
                if isinstance(self.inner, PassageVectorStore):
                    payload = self.inner.prepare_insert(vector, payload)
                new.append((rid, vector, payload))
            credit = 1 if self.verbatim and new else 0
            growth = len(new) - credit
            if growth > 0 and self.budget.retained(self.inner) + growth > self.budget.limit:
                self._refused_ids.update(rid for rid, _, _ in new)
                raise BudgetExceeded("record budget reached")
            for rid, vector, payload in new:
                attempt = self._attempt(rid, "ADD", payload)
                try:
                    self.inner.insert(vectors=[vector], ids=[rid], payloads=[payload])
                except Exception:
                    # A raised insert may still have persisted. Readback, not
                    # the exception or mem0's result list, decides the outcome.
                    self._readback(attempt, payload)
                else:
                    self._readback(attempt, payload)
                if self.on_insert is not None:
                    self.on_insert(rid)
            if not new and persisted:
                return ExistingRecords(persisted)

    @contextmanager
    def _mutation(self, vector_id, event, payload):
        claim = self.budget.replay_claim() if self.source is None else nullcontext()
        with self._preserve_hold(event, [vector_id], [payload]), claim, self.budget.locked():
            self.budget.check_uncertain(self.inner)
            self.budget.settle_before_mutation(self.inner, vector_id, self.source)
            yield

    def update(self, vector_id, vector=None, payload=None, **kwargs):
        from mem0.vector_stores.chroma import ChromaDB

        from fidelis.passage_index import PassageVectorStore

        with self._mutation(vector_id, "UPDATE", payload):
            before, original = _snapshot(self.inner, vector_id)
            if before is None:
                raise BudgetUnavailable("update target is absent")
            if isinstance(self.inner, PassageVectorStore):
                vector, payload = self.inner.prepare_update(original, vector, payload)
            expected = dict(payload) if payload is not None else original
            if isinstance(self.inner, (ChromaDB, PassageVectorStore)):
                # Chroma merges metadata and interprets nulls as removals.
                expected = {key: value for key, value in {**original, **expected}.items() if value is not None}
            after = {"payload": _hash(expected),
                     "vector": _vector_hash(vector) if vector is not None else before["vector"]}
            attempt = self._attempt(vector_id, "UPDATE", expected, before=before, after=after)
            try:
                self.inner.update(vector_id=vector_id, vector=vector, payload=payload, **kwargs)
            finally:
                self._readback(attempt, expected)

    def delete(self, vector_id, **kwargs):
        with self._mutation(vector_id, "DELETE", None):
            before, _ = _snapshot(self.inner, vector_id)
            attempt = self._attempt(vector_id, "DELETE", None, before=before, after=None)
            try:
                self.inner.delete(vector_id=vector_id, **kwargs)
            finally:
                self._readback(attempt, None)


def configure(memory, cfg: dict, queue_dir: Path) -> None:
    if cfg.get("store_path"):
        memory._fidelis_budget = UnavailableBudget()
        collection = cfg.get("collection") or getattr(memory.vector_store.collection, "name", "cogito_memory")
        memory._fidelis_budget = StoreBudget(cfg["store_path"], queue_dir,
                                            cfg.get("max_records", DEFAULT_MAX_RECORDS), str(collection))


def outcome(audit: GuardedStore, result: dict | None = None) -> dict | None:
    actions = audit.actions
    acknowledged = {_claim(r) for r in (result or {}).get("results", [])
                    if isinstance(r, dict) and r.get("event") in {"ADD", "UPDATE", "DELETE"}}
    verified = {_claim(a) for a in actions}
    failed_claims = {_claim({"id": e["id"], "event": e["event"], "memory": text})
                     for e, text in audit.unpersisted.values()}
    held = audit.held - verified
    unverified = {claim for claim in acknowledged - verified - failed_claims - held
                  if claim[0] not in audit._refused_ids}
    missing = verified - acknowledged
    unknown = audit.unknown or bool(unverified)
    if not (audit.refused or unknown or missing or audit.unpersisted or held):
        return None
    reason = ("write_outcome_unknown" if unknown else "budget_unavailable" if held
              else "backend_write_failed" if audit.unpersisted
              else audit.reason or "budget_exceeded" if audit.refused
              else "action_acknowledgement_incomplete")
    counts = {"accepted_count": len(actions), "rejected_count": audit.refused + len(audit.unpersisted),
              "actions": actions, "attempted_ids": [a["id"] for a in audit.attempts],
              "unverified_ids": sorted({c[0] for c in unverified if isinstance(c[0], str)})}
    if not actions:
        return {**rejection(reason), **counts, "status": "unknown" if unknown else "rejected"}
    return {"status": "partial", "reason": reason, **counts,
            "extracted": [a["memory"] for a in actions],
            "next_action": "Inspect the returned IDs; do not retry the whole extraction input."}
