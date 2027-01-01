"""Graceful-degradation layer for fidelis writes.

When the upstream LLM (Ollama / mem0) is unreachable, we MUST NOT lose the
write. Instead, queue it locally as JSONL and let a sync job replay later.

This module exists because of the 2026-04-19 incident: Ollama's socket layer
broke under Python 3.14, every `cogito add` returned HTTP 500, and a full
session of memory was silently lost. The Hermes Seal v1 made this gap explicit.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
import uuid
from collections.abc import Mapping
from contextlib import contextmanager, nullcontext, suppress
from datetime import datetime, timezone
from pathlib import Path
from stat import S_ISREG

from filelock import FileLock

from fidelis import write_gate
from fidelis.budget import (
    BudgetExceeded,
    BudgetHeld,
    BudgetUnavailable,
    DuplicateRecord,
    IdConflict,
    PendingRecord,
    UnavailableBudget,
    _get,
    _sync_directory,
    outcome,
    publish_exclusive,
    rejection,
)
from fidelis.embedding_windows import WindowVector
from fidelis.passage_index import ExistingRecords, RecordIDConflict, passage_index, record_digest, same_record_payload
from fidelis.relation_envelope import (
    TRANSPORT_FIELDS_FIELD,
    ingestion_payload,
    relation_envelopes_enabled,
)
from fidelis.temporal import (
    DECLARATION_FIELDS, TEMPORAL_FIELDS, build_temporal_fields, content_sha256,
)
from fidelis.temporal_index import TemporalIndex, open_index

MAX_ATTEMPTS = 5

TEMPORAL_ENV = "COGITO_TEMPORAL_V1"
_FALSE = {"0", "false", "no", "off"}

# Set once by the server after config load. None means no sidecar: writes are
# still stamped, but exact-duplicate detection and the supersession index are
# skipped (the payload fields stay the source of truth; the index is rebuildable).
_temporal_index: TemporalIndex | None = None
_gate_config: dict[str, object] = {}


def temporal_enabled() -> bool:
    return os.environ.get(TEMPORAL_ENV, "1").strip().lower() not in _FALSE


def configure_temporal(
    store_path: str | Path | None,
    cfg: Mapping[str, object] | None = None,
) -> TemporalIndex | None:
    """Bind the write path to a store's temporal sidecar and gate config."""
    global _temporal_index, _gate_config
    if _temporal_index is not None:
        _temporal_index.close()
    _temporal_index = open_index(store_path) if store_path and temporal_enabled() else None
    _gate_config = {"write_gate": (cfg or {}).get("write_gate", True)}
    return _temporal_index


def temporal_index() -> TemporalIndex | None:
    return _temporal_index


def reconcile_temporal_index(memory) -> int | None:
    """Full sidecar reconcile. Call at server boot ONLY, before writer threads
    exist — it may rebuild. See temporal_recall.reconcile_index."""
    from fidelis.temporal_recall import reconcile_index

    return reconcile_index(memory, _temporal_index, full=True)


def _declared_temporal(metadata: Mapping[str, object] | None) -> dict[str, object]:
    if not isinstance(metadata, Mapping):
        return {}
    declared = {
        key: metadata[key]
        for key in DECLARATION_FIELDS
        if metadata.get(key) is not None
    }
    # ``source`` is also a relation-envelope provenance field and may be a
    # non-string there; only a plain string is a temporal declaration.
    if not isinstance(declared.get("source"), str):
        declared.pop("source", None)
    return declared


def _supersedes_targets_exist(
    memory, user_id: str, ids: list[str], *, observed=None,
) -> tuple[list[str], list[str]]:
    """``(unknown_ids, already_superseded_ids)`` for a declared ``supersedes``
    list, checked against the SAME user's records only (docs/TIME-AWARE-SPEC.md).

    ``memory.vector_store.get(id)`` returns ``None`` (mem0's Chroma wrapper)
    for a missing id; a record found for a different ``user_id`` is treated
    as unknown too, rather than leaking cross-user existence. Superseding an
    already-superseded record is allowed (chains/branches); its id is
    reported back so the caller can say so.

    Propagates any exception the lookup itself raises, UNCHANGED, so the
    caller can tell "definitely missing" (empty/non-empty list, no raise)
    from "could not check right now" (raise) -- these get different
    treatment (reject vs. fall through to the queue).
    """
    unknown: list[str] = []
    already: list[str] = []
    for target_id in ids:
        row = memory.vector_store.get(target_id)
        payload = dict(getattr(row, "payload", None) or {})
        if not payload.get("data") or payload.get("user_id") != user_id:
            unknown.append(target_id)
            continue
        if observed is not None:
            try:
                observed[target_id] = record_digest(payload)
            except (TypeError, ValueError, OverflowError, RecursionError):
                observed[target_id] = None  # Unverifiable payloads cannot match.
        if _temporal_index is not None:
            try:
                if _temporal_index.is_superseded(target_id):
                    already.append(target_id)
            except Exception:  # noqa: fail-open -- a broken index must not block a write
                pass
    return unknown, already


def _pre_write(
    text: str,
    metadata: Mapping[str, object] | None,
    record_id: str | None,
    *,
    memory,
    user_id: str,
    observed: dict | None = None,
) -> tuple[dict | None, dict[str, str], list[str] | None, list[str]]:
    """Gate and validate a write BEFORE any dependency call.

    Runs outside safe_add's try-block on purpose: a rejected write must never
    be queued, and an invalid temporal declaration must surface as ValueError
    (HTTP 400), not be swallowed into the dependency-failure queue path.

    Returns ``(rejection_result_or_None, temporal_fields,
    pending_supersedes_check, already_superseded_targets)``.

    ``pending_supersedes_check`` is the declared ``supersedes`` id list when
    their existence could not be verified because the lookup itself raised
    (store unavailable) -- the write must NOT be rejected for that; the ids
    ride along on a queued record so ``replay_queue`` can re-validate them
    and dead-letter with a clear reason if they still do not exist.
    ``already_superseded_targets`` lists declared ``supersedes`` ids that
    exist but are themselves already superseded -- allowed (chains/
    branches), reported so the caller can say so truthfully.

    Raises ``ValueError`` when a declared ``supersedes`` id definitely does
    not exist for this user (mapped to HTTP 400 by the caller), exactly like
    any other invalid temporal declaration.
    """
    decision = write_gate.evaluate(text, config=_gate_config)
    if not decision.accept:
        return (
            {"status": "rejected", "reason": decision.reason, "detail": decision.detail},
            {}, None, [],
        )
    declared = _declared_temporal(metadata)
    if not temporal_enabled():
        if any(key in declared for key in TEMPORAL_FIELDS):
            raise ValueError(f"Temporal declarations require {TEMPORAL_ENV}=1 on the server")
        return None, {}, None, []
    fields = build_temporal_fields(
        text,
        now=datetime.now(timezone.utc),
        declared=declared,
        record_id=record_id,
    )
    pending_check: list[str] | None = None
    already_superseded: list[str] = []
    supersedes_json = fields.get("supersedes_json")
    if supersedes_json:
        ids = json.loads(supersedes_json)
        try:
            unknown, already_superseded = _supersedes_targets_exist(memory, user_id, ids, observed=observed)
        except Exception:  # noqa: fail-open -- store unavailable; re-verify on replay
            pending_check = ids
        else:
            if unknown:
                raise ValueError(
                    "supersedes: unknown record id(s) for this user: "
                    + ", ".join(unknown)
                )
    return None, fields, pending_check, already_superseded


def _find_duplicate(memory, user_id: str, fields: Mapping[str, str],
                    metadata: Mapping[str, object] | None, record_id: str | None = None,
                    text: str | None = None) -> str | None:
    """Existing record id holding byte-identical text and any declared source.

    The sidecar is a cache, so a hit only counts when the store still holds
    the same current text for this user. Native updates can leave old hash
    metadata in both the payload and sidecar, so hash the persisted text.
    """
    if record_id is not None:
        try:
            row = _get(memory.vector_store, record_id)
        except Exception as exc:
            raise BudgetHeld("explicit identity readback is unavailable") from exc
        if row is None:
            return None
        actual = dict(row.payload)
        expected, _ = ingestion_payload(text=text, user_id=user_id, record_id=record_id, metadata=metadata)
        expected.update(fields)
        try:
            owned = set(expected) | set(json.loads(actual.get(TRANSPORT_FIELDS_FIELD, "[]")))
        except (TypeError, ValueError) as exc:
            raise IdConflict("stored identity has invalid envelope metadata") from exc
        owned.update(("event_at", "valid_from", "valid_to", "supersedes_json", "source"))
        owned.difference_update(("recorded_at", "recorded_at_source"))
        if any(actual.get(key) != expected.get(key) for key in owned):
            raise IdConflict("record ID already holds different evidence")
        return record_id
    if _temporal_index is None or not fields:
        return None
    declared = _declared_temporal(metadata)
    # Reasserted dates or correction links give identical text new meaning.
    if any(key in declared for key in TEMPORAL_FIELDS):
        return None
    source = fields.get("source")
    try:
        # Only a record that is still CURRENT makes a new write redundant.
        # If every copy of this text has since been superseded, storing it
        # again is a re-assertion (A -> B -> back to A), not a duplicate.
        candidates = _temporal_index.ids_by_sha(fields["content_sha256"])
    except Exception:  # An index fault cannot prove a duplicate.
        return None
    for existing in candidates:
        try:
            if _temporal_index.is_superseded(existing):
                continue
            row = memory.vector_store.get(existing)
            payload = dict(getattr(row, "payload", None) or {})
            data = payload.get("data")
            if (isinstance(data, str) and payload.get("user_id") == user_id
                    and content_sha256(data) == fields["content_sha256"]
                    and (source is None or payload.get("source") == source)):
                return existing
        except Exception:  # A stale cache hit cannot prove a duplicate.
            continue
    return None


def _index_write(mid: str, fields: Mapping[str, str], result: dict | None = None, *, strict=False) -> None:
    if _temporal_index is None or not fields:
        if strict and fields.get("content_sha256") and temporal_enabled():
            raise BudgetHeld("temporal index unavailable; retain completed source")
        return
    if not fields.get("content_sha256"):
        return
    try:
        _temporal_index.record_write(
            mid,
            fields["content_sha256"],
            fields["recorded_at"],
            json.loads(fields.get("supersedes_json") or "[]"),
            valid_from=fields.get("valid_from"),
            valid_to=fields.get("valid_to"),
        )
        if strict:
            for path in (_temporal_index.path, Path(str(_temporal_index.path) + "-wal")):
                if path.exists():
                    with path.open("rb") as handle:
                        os.fsync(handle.fileno())
            _sync_directory(_temporal_index.path.parent)
    except Exception:  # noqa: the vector is already persisted; the index is rebuildable
        if strict:
            raise
        if result is not None:
            result["temporal_index"] = "failed"


def _queue_dir() -> Path:
    """Resolve queue directory from env at call time so tests can isolate."""
    env = os.environ.get("FIDELIS_QUEUE_DIR") or os.environ.get("COGITO_QUEUE_DIR")
    if env:
        return Path(env).expanduser()
    return Path.home() / ".cogito" / "queue"


def _dead_dir() -> Path:
    return _queue_dir() / "dead"


# Backwards-compat module-level paths. These resolve at import time and are kept
# so existing callers / scripts that reference QUEUE_DIR still work, but the
# functions below always use _queue_dir() to honour env overrides set after
# import (test isolation).
QUEUE_DIR = _queue_dir()
DEAD_DIR = _dead_dir()


def _ensure_queue() -> Path:
    qdir = _queue_dir()
    qdir.mkdir(parents=True, exist_ok=True)
    return qdir


def _ensure_dead() -> Path:
    ddir = _dead_dir()
    ddir.mkdir(parents=True, exist_ok=True)
    return ddir


def _atomic_write_json(path: Path, payload: dict) -> None:
    """Write JSON atomically: write to sibling tmp then os.replace.

    SIGKILL between write and replace leaves either the old file (if it
    existed) or no file — never a half-written corrupt JSON.
    """
    tmp = path.parent / (path.name + ".tmp")
    data = json.dumps(payload).encode("utf-8")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def queue_write(
    text: str,
    user_id: str,
    kind: str = "add",
    *,
    record_id: str | None = None,
    metadata: Mapping[str, object] | None = None,
    budget=None,
    store=None,
    explicit_id: bool | None = None,
) -> str:
    """Append a memory write to the local queue and return its id."""
    if isinstance(budget, UnavailableBudget):
        raise BudgetHeld("managed write admission is unavailable")
    qdir = budget.queue if budget is not None else _ensure_queue()
    mid = record_id or str(uuid.uuid4())
    rec = {
        "id": mid, "ts": time.time(), "kind": kind, "user_id": user_id,
        "text": text, "attempts": 0,
    }
    if metadata is not None:
        rec["metadata"] = dict(metadata)
    qfile = qdir / f"{int(rec['ts'])}-{mid}.json"
    if budget is not None:
        requested = record_id if explicit_id is not False else None
        # Seed recovers matching dead letters by receipt suffix. A distinct
        # nonce also keeps simultaneous sources in a shared queue separate.
        nonce = uuid.uuid4().hex
        receipt = f"-{mid}" if re.fullmatch(r"[A-Za-z0-9_-]{1,128}", mid) else ""
        qfile = qdir / f"{int(rec['ts'])}-{nonce}{receipt}.json"
        return budget.enqueue(
            store, rec, lambda value: publish_exclusive(qfile, json.dumps(value).encode()),
            record_id=requested,
        )
    _atomic_write_json(qfile, rec)
    return mid


def _count_notes(folder: Path) -> int:
    try:
        return sum(1 for path in folder.iterdir() if path.suffix == ".json" and path.is_file())
    except FileNotFoundError:
        return 0


def _inventory_sources(directory_fd: int):
    """Inspect one open queue directory without following moved paths."""
    if not os.access(".", os.R_OK | os.X_OK, dir_fd=directory_fd):
        raise PermissionError("queue cannot be listed and searched")
    for name in os.listdir(directory_fd):
        if Path(name).suffix != ".json":
            continue
        info = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        # A linked file may be moving between folders. Its two names
        # cannot establish that a note is both pending and retired.
        if not S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise OSError("uncertain queue source")
        if not os.access(name, os.R_OK, dir_fd=directory_fd):
            raise PermissionError("queue source cannot be read")
        yield name


def queued_count(directory_fd: int | None = None) -> int:
    if directory_fd is not None:
        return sum(1 for _ in _inventory_sources(directory_fd))
    return _count_notes(_queue_dir())


def dead_count(directory_fd: int | None = None) -> int:
    if directory_fd is not None:
        return sum(1 for _ in _inventory_sources(directory_fd))
    return _count_notes(_dead_dir())


QUEUE_LOCATION = "FIDELIS_QUEUE_DIR (default ~/.cogito/queue)"


def dead_letter_note(count: int) -> str:
    records = "1 record remains" if count == 1 else f"{count} records remain"
    return (
        f"{records} in `dead` under {QUEUE_LOCATION}. "
        "Check the original store for notes that could not be saved completely. "
        "Let the store finish moves before archiving."
    )


def waiting_note(count: int) -> str:
    records = "1 record remains" if count == 1 else f"{count} records remain"
    return f"{records} in the queue. Check Ollama and the original store for unfinished writes."


def _embed_bounded(embedding_model, text: str, **kwargs):
    """Use the configured embedder's complete representation or propagate failure."""
    return embedding_model.embed(text, **kwargs)


def _usable_extracted_memories(result) -> list[str]:
    """Return only non-blank facts from mem0's optional result envelope."""
    if not isinstance(result, dict):
        return []
    extracted = []
    for item in result.get("results") or []:
        if not isinstance(item, dict):
            continue
        value = item.get("memory")
        if isinstance(value, str) and value.strip():
            extracted.append(value)
    return extracted


def _confirm(store, proofs):
    """Recheck target identity under admission, after embedding."""
    try:
        if all(record_digest(_get(store, key).payload) == proof for key, proof in proofs.items()):
            return
    except Exception:
        pass
    raise BudgetHeld("recheck correction targets")


@contextmanager
def _live_admission():
    """Lock a plain correction without turning lock failure into another enqueue."""
    try:
        lock = FileLock(str(_ensure_queue() / ".admission.lock"))
        lock.acquire(timeout=5)
    except (OSError, NotImplementedError) as exc:
        raise BudgetHeld("correction admission unavailable") from exc
    try:
        yield
    finally:
        # Unlocking cannot undo a commit or turn a refusal into a queue request.
        try:
            lock.release()
        except (OSError, NotImplementedError):
            logging.getLogger(__name__).warning("correction lock release failed")
            if lock.is_locked:
                with suppress(OSError, NotImplementedError):
                    lock.release()


def safe_add(
    memory,
    text: str,
    user_id: str,
    kind: str = "add",
    *,
    record_id: str | None = None,
    metadata: Mapping[str, object] | None = None,
) -> dict:
    """Try to write through mem0; on dependency failure, queue locally.

    Returns:
      {"status": "stored", "extracted": [...]}  — happy path
      {"status": "queued", "id": "...", "reason": "..."}  — fallback path
      {"status": "rejected", "reason": code}  — write gate; nothing written or queued
      {"status": "duplicate", "id": existing}  — identical text already stored

    Raises ValueError for an invalid temporal declaration (caller maps to 400) --
    including a declared ``supersedes`` id that does not exist for this user.
    """
    source_memory = memory
    budget = getattr(memory, "_fidelis_budget", None)
    if isinstance(budget, UnavailableBudget):
        return rejection("budget_unavailable")
    audit = None
    if budget is not None:
        memory, audit = budget.guard(memory)
    relation_enabled = relation_envelopes_enabled()
    # Pending identity must match exactly what the queue will preserve.
    queue_metadata = metadata if relation_enabled else (_declared_temporal(metadata) or None)
    requested_id = record_id if relation_enabled else None
    managed_passages = passage_index(source_memory) if requested_id and audit is not None else None
    store_mid = record_id if relation_enabled and record_id else str(uuid.uuid4())
    proofs = {}
    rejected, temporal_fields, pending_supersedes_check, already_superseded = _pre_write(
        text, metadata, store_mid if kind == "store" else None,
        memory=memory, user_id=user_id, observed=proofs if kind == "store" else None,
    )
    if rejected is not None:
        return rejected
    try:
        if audit is not None and pending_supersedes_check:
            raise OSError("supersession targets await store readback")
        if kind == "store":
            if audit is not None:
                if not managed_passages:
                    audit.duplicate_check = lambda: _find_duplicate(
                        source_memory, user_id, temporal_fields, metadata, requested_id, text,
                    )
                audit.on_insert = lambda rid: _index_write(rid, temporal_fields)
                audit.pending_check = lambda: budget.pending_normal(
                    text, user_id, queue_metadata, requested_id, store=audit.inner, proofs=proofs,
                )
            duplicate_of = None
            if requested_id is None or (audit is not None and not managed_passages):
                duplicate_of = _find_duplicate(memory, user_id, temporal_fields, metadata, requested_id, text)
            if duplicate_of is not None:
                return {"status": "duplicate", "id": duplicate_of, "extracted": []}
        if kind == "store":
            mid = store_mid
            vector = _embed_bounded(memory.embedding_model, text)
            envelope = None
            if relation_enabled:
                payload, envelope = ingestion_payload(
                    text=text,
                    user_id=user_id,
                    record_id=mid,
                    metadata=metadata,
                )
            else:
                # Exact legacy payload when the feature is disabled.
                payload = {"data": text, "user_id": user_id}
            payload.update(temporal_fields)
            store = memory.vector_store
            # A partial initial lookup still follows the existing outage path.
            check = audit is None and not pending_supersedes_check and bool(proofs)
            with _live_admission() if check else nullcontext():
                if check:
                    _confirm(store, proofs)
                inserted = store.insert(vectors=[vector], payloads=[payload], ids=[mid])
            result = {"status": "stored", "id": mid, "extracted": [text]}
            if isinstance(vector, WindowVector) and passage_index(source_memory) is not None:
                result["embedding_coverage"] = "verified_at_write"
            if isinstance(inserted, ExistingRecords):
                prior = inserted.payloads[mid]
                temporal_fields = {key: prior[key] for key in temporal_fields if key in prior}
                result.update(status="duplicate", extracted=[])
            if temporal_fields:
                result["recorded_at"] = temporal_fields["recorded_at"]
                # Echo exactly what was recorded, normalised, so a caller can
                # confirm without a recall (docs/TIME-AWARE-SPEC.md, F1b).
                for key in ("valid_from", "valid_to", "event_at", "source"):
                    if key in temporal_fields:
                        result[key] = temporal_fields[key]
                if "supersedes_json" in temporal_fields:
                    result["supersedes"] = json.loads(temporal_fields["supersedes_json"])
            if already_superseded:
                result["superseded_targets_already_superseded"] = already_superseded
            if envelope is not None:
                result["relation_envelope"] = envelope
            _index_write(mid, temporal_fields, result)
            return result
        result = memory.add(text, user_id=user_id)
        if audit is not None:
            actual = outcome(audit, result)
            if actual is not None:
                if actual["reason"] == "backend_write_failed" and not audit.actions:
                    raise OSError("backend writes did not persist")
                return actual
        if audit is None:
            extracted = _usable_extracted_memories(result)
        else:
            extracted = [action["memory"] for action in audit.actions
                         if action["event"] != "DELETE" and action["memory"].strip()]
        if audit is not None and audit.actions and not extracted:
            return {"status": "applied", "extracted": [], "actions": audit.actions}
        if not extracted:
            # mem0 swallows LLM-extraction failures internally (logs "LLM
            # extraction failed", returns [] instead of raising) — e.g. when
            # llm_model points at a missing Ollama model. Without this fallback
            # the caller gets {"status": "stored"} while nothing was written:
            # silent loss on the live /add path, the exact failure this module
            # exists to prevent. Degrade to the same verbatim insert the
            # kind=="store" path and replay_queue() already use.
            mid = str(uuid.uuid4())
            vector = _embed_bounded(memory.embedding_model, text)
            memory.vector_store.insert(
                vectors=[vector],
                payloads=[{"data": text, "user_id": user_id, **temporal_fields}],
                ids=[mid],
            )
            result = {"status": "stored", "id": mid, "extracted": [text],
                      "degraded": "verbatim-fallback-empty-extraction"}
            if isinstance(vector, WindowVector) and passage_index(source_memory) is not None:
                result["embedding_coverage"] = "verified_at_write"
            _index_write(mid, temporal_fields, result)
            return result
        return {"status": "stored", "extracted": extracted}
    except RecordIDConflict:
        raise
    except IdConflict:
        return rejection("id_conflict")
    except PendingRecord as duplicate:
        return {"status": "queued", "id": duplicate.record_id, "reason": "already_pending"}
    except DuplicateRecord as duplicate:
        return {"status": "duplicate", "id": duplicate.record_id, "extracted": []}
    except (BudgetExceeded, BudgetUnavailable) as exc:
        if audit is not None and (audit.actions or audit.unknown or audit.refused):
            return outcome(audit) or {"status": "rejected", "reason": "write_outcome_unknown"}
        return rejection("budget_exceeded" if isinstance(exc, BudgetExceeded) else "budget_unavailable", exc)
    except Exception as e:
        if audit is not None and (audit.actions or audit.unknown or audit.held or (audit.refused and not audit.unpersisted)):
            return outcome(audit) or {"status": "rejected", "reason": "write_outcome_unknown"}
        if pending_supersedes_check:
            # The existence check could not be completed (store unavailable);
            # carry the ids forward so replay_queue re-validates them before
            # inserting, instead of writing an unverified supersession.
            queue_metadata = dict(queue_metadata or {})
            queue_metadata["_pending_supersedes_check"] = pending_supersedes_check
        try:
            mid = queue_write(
                text, user_id, kind=kind,
                record_id=store_mid if kind == "store" else record_id if relation_enabled else None,
                metadata=queue_metadata, budget=budget,
                store=audit.inner if audit is not None else None,
                explicit_id=requested_id is not None,
            )
        except IdConflict:
            return rejection("id_conflict")
        except (BudgetExceeded, BudgetUnavailable) as exc:
            return rejection("budget_exceeded" if isinstance(exc, BudgetExceeded) else "budget_unavailable", exc)
        return {"status": "queued", "id": mid, "reason": f"{type(e).__name__}: {e}"}


def replay_queue(memory, user_id: str) -> dict:
    budget = getattr(memory, "_fidelis_budget", None)
    if isinstance(budget, UnavailableBudget):
        return {**rejection("budget_unavailable"), "replayed": 0, "remaining": None,
                "replayed_verbatim": 0, "failed": 0, "dead_lettered": 0, "partial": 0}
    if budget is not None:
        with budget.replay_claim():
            return _replay_budgeted(memory, user_id, budget)
    return _replay_queue(memory, user_id)


def _replay_budgeted(memory, user_id: str, budget) -> dict:
    del user_id  # Each retained item preserves its original namespace.
    qdir = budget.queue
    stats = {"replayed": 0, "remaining": 0, "replayed_verbatim": 0,
             "failed": 0, "dead_lettered": 0, "partial": 0}
    if not qdir.exists():
        return stats
    try:
        pending_files = sorted(path for path in qdir.iterdir() if path.suffix == ".json")
    except OSError:
        return {**stats, **rejection("budget_unavailable"), "remaining": None}
    if pending_files:
        try:
            with budget.locked():
                budget.retained(memory.vector_store)
        except BudgetHeld:
            return {**stats, "failed": len(pending_files), "remaining": len(pending_files)}
    for qfile in pending_files:
        try:
            with budget.locked():
                if not qfile.exists():  # Another completed source may have settled it.
                    continue
                rec = budget.read_source(qfile)
                if not rec:
                    budget.retire(qfile)
                    stats["dead_lettered"] += 1
                    continue
            if rec.get("_budget_owner") not in {None, budget.owner}:
                continue
            if rec.get("status") == "partial":
                with budget.locked():
                    budget.terminal(qfile, rec.get("actions", []), rec.get("last_error", "inspect accepted IDs"))
                stats["partial"] += 1
                stats["dead_lettered"] += 1
                continue
            previous = budget.prior_actions(memory.vector_store, qfile)
            if previous:
                with budget.locked():
                    if rec.get("kind") == "store" and previous[0]["event"] == "ADD":
                        budget.complete(memory.vector_store, qfile)
                        stats["replayed"] += 1
                    else:
                        # Re-running extraction could duplicate or change an
                        # already accepted subset. Keep its original source.
                        budget.terminal(qfile, previous, "interrupted extraction; inspect accepted IDs before retrying")
                        stats["partial"] += 1
                        stats["dead_lettered"] += 1
                continue
            declarations = _declared_temporal(rec.get("metadata"))
            if not temporal_enabled() and any(key in declarations for key in TEMPORAL_FIELDS):
                stats["deferred_temporal"] = stats.get("deferred_temporal", 0) + 1
                continue
            decision = write_gate.evaluate(str(rec.get("text") or ""), config=_gate_config)
            if not decision.accept:
                with budget.locked():
                    rec["last_error"] = f"rejected: {decision.reason}"
                    _atomic_write_json(qfile, rec)
                    budget.retire(qfile)
                stats["dead_lettered"] += 1
                continue
            pending = (rec.get("metadata") or {}).get("_pending_supersedes_check")
            if pending:
                verification, _ = budget.guard(memory)
                unknown, _ = _supersedes_targets_exist(verification, rec["user_id"], pending)
                if unknown:
                    with budget.locked():
                        rec["last_error"] = "rejected: supersession target is absent"
                        _atomic_write_json(qfile, rec)
                        budget.retire(qfile)
                    stats["dead_lettered"] += 1
                    continue
            run, audit = budget.guard(memory, source=qfile, verbatim=rec.get("kind") == "store")
            if rec.get("kind") == "store":
                _replay_verbatim(run, rec)
                actual = None
            else:
                result = None
                try:
                    result = run.add(rec["text"], user_id=rec["user_id"])
                except Exception:
                    if audit.actions or audit.unknown or audit.refused or audit.unpersisted or audit.held:
                        actual = outcome(audit)
                    else:
                        actual = None
                else:
                    actual = outcome(audit, result)
                if actual is None and not audit.actions:
                    # A failed embedding leaves the extraction request intact.
                    # Once the fallback can write, commit the verbatim decision
                    # before using the reserved slot.
                    vector = _embed_bounded(run.embedding_model, rec["text"])
                    with budget.locked():
                        rec.update(kind="store", original_kind="add")
                        _atomic_write_json(qfile, rec)
                        _sync_directory(qfile.parent)
                    audit.verbatim = True
                    _replay_verbatim(run, rec, vector=vector)
                    stats["replayed_verbatim"] += 1
            if actual is not None:
                if actual.get("accepted_count") or audit.unknown or actual.get("status") == "unknown":
                    with budget.locked():
                        budget.terminal(qfile, audit.actions, actual["reason"])
                    stats["partial"] += 1
                    stats["dead_lettered"] += 1
                    continue
                if actual["reason"] == "budget_exceeded":
                    raise BudgetExceeded(actual["reason"])
                if actual["reason"] == "budget_unavailable" and audit.held:
                    raise BudgetHeld(actual["reason"])
                if actual["reason"] == "backend_write_failed":
                    raise OSError(actual["reason"])
                raise BudgetUnavailable(actual["reason"])
            with budget.locked():
                qfile.unlink()
                _sync_directory(qfile.parent)
            stats["replayed"] += 1
        except (BudgetHeld, BudgetExceeded):
            # Store-wide holds are not execution failures of an admitted source.
            stats["failed"] += 1
        except Exception as exc:
            stats["failed"] += 1
            if not qfile.exists():
                continue
            with budget.locked():
                rec = json.loads(qfile.read_text())
                rec["attempts"] = int(rec.get("attempts", 0)) + 1
                rec["last_error"] = type(exc).__name__
                _atomic_write_json(qfile, rec)
                if rec["attempts"] >= MAX_ATTEMPTS:
                    try:
                        budget.retire(qfile)
                    except BudgetHeld:
                        # Leave both sources for inspection and continue the sweep.
                        continue
                    stats["dead_lettered"] += 1
    stats["remaining"] = queued_count()
    return stats


def _replay_queue(memory, user_id: str) -> dict:
    """Replay queued writes through mem0. Removes successfully replayed records.

    Two-stage fallback for "add"-kind items: first try the full mem0.add() path
    (which uses the LLM for fact extraction). If that fails (most commonly
    because the configured LLM model is not available on Ollama), fall back to
    a direct verbatim vector insert — equivalent to /store. The user gets
    something recallable instead of a write that's stuck in the queue forever.

    Per-item retry budget: each failure increments rec["attempts"]. After
    MAX_ATTEMPTS the record is moved to the dead-letter queue so a permanently
    poisoned write cannot keep the replay loop hot forever.
    """
    qdir = _queue_dir()
    if not qdir.exists():
        return {"replayed": 0, "remaining": 0, "replayed_verbatim": 0, "failed": 0, "dead_lettered": 0}
    replayed = 0
    replayed_verbatim = 0
    failed = 0
    dead_lettered = 0
    deferred_temporal = 0
    ddir = _dead_dir()
    for qfile in sorted(qdir.glob("*.json")):
        if not qfile.is_file():
            continue
        try:
            rec = json.loads(qfile.read_text())
        except Exception:  # noqa: silent — corrupted queue file moved to dead-letter for inspection
            _move_to_dead(qfile)
            dead_lettered += 1
            continue
        declarations = _declared_temporal(rec.get("metadata"))
        if not temporal_enabled() and any(key in declarations for key in TEMPORAL_FIELDS):
            deferred_temporal += 1
            continue
        # Writes queued before the gate existed (or by another client) are
        # gated here. A rejected record is dead-lettered for inspection, never
        # inserted and never silently unlinked.
        decision = write_gate.evaluate(str(rec.get("text") or ""), config=_gate_config)
        if not decision.accept:
            rec["last_error"] = f"rejected: {decision.reason}"
            _ensure_dead()
            _atomic_write_json(ddir / qfile.name, rec)
            try:
                qfile.unlink()
            except OSError:  # noqa: silent — file already moved
                pass
            dead_lettered += 1
            continue
        # A record queued because its declared supersedes ids could not be
        # verified (store was unavailable, docs/TIME-AWARE-SPEC.md F1a) is
        # re-checked here, now that we are attempting replay. If the store is
        # reachable and the id(s) still do not exist, dead-letter with a
        # clear reason instead of writing an unverified supersession or
        # retrying forever. If verification itself still fails (store still
        # down), fall through to the normal replay attempt below, which will
        # fail the same way and count against the ordinary retry budget.
        rec_metadata = rec.get("metadata")
        pending_ids = (
            rec_metadata.get("_pending_supersedes_check")
            if isinstance(rec_metadata, dict)
            else None
        )
        if pending_ids:
            try:
                unknown, _ = _supersedes_targets_exist(memory, rec.get("user_id"), pending_ids)
            except Exception:  # noqa: fail-open -- still unverifiable; try the normal replay path
                unknown = None
            if unknown:
                rec["last_error"] = (
                    "rejected: supersedes id(s) not found: " + ", ".join(unknown)
                )
                _ensure_dead()
                _atomic_write_json(ddir / qfile.name, rec)
                try:
                    qfile.unlink()
                except OSError:  # noqa: silent — file already moved
                    pass
                dead_lettered += 1
                continue
        try:
            if rec.get("kind") == "store":
                _replay_verbatim(memory, rec)
            else:
                # The extraction LLM can fail two ways: raise (model unreachable)
                # OR return zero facts without raising (e.g. llm_model=noop:0b).
                # Both must trigger the verbatim fallback, else the queued write
                # is silently dropped on replay — the exact loss this layer exists
                # to prevent.
                add_result = None
                try:
                    add_result = memory.add(rec["text"], user_id=rec["user_id"])
                except Exception:
                    add_result = None
                if not _usable_extracted_memories(add_result):
                    _replay_verbatim(memory, rec)
                    replayed_verbatim += 1
            qfile.unlink()
            replayed += 1
        except Exception as e:
            attempts = int(rec.get("attempts", 0)) + 1
            rec["attempts"] = attempts
            rec["last_error"] = f"{type(e).__name__}: {e}"
            if attempts >= MAX_ATTEMPTS or isinstance(e, RecordIDConflict):
                _ensure_dead()
                _atomic_write_json(ddir / qfile.name, rec)
                try:
                    qfile.unlink()
                except OSError:  # noqa: silent — file already moved
                    pass
                dead_lettered += 1
            else:
                _atomic_write_json(qfile, rec)
                failed += 1
    remaining = len([p for p in qdir.glob("*.json") if p.is_file()])
    return {
        "replayed": replayed,
        "replayed_verbatim": replayed_verbatim,
        "failed": failed,
        "dead_lettered": dead_lettered,
        "remaining": remaining,
        **({"deferred_temporal": deferred_temporal} if deferred_temporal else {}),
    }


def _move_to_dead(qfile: Path) -> None:
    _ensure_dead()
    target = _dead_dir() / qfile.name
    try:
        qfile.rename(target)
    except OSError:  # noqa: silent — best-effort dead-letter; if rename fails the file stays for next sweep
        pass


def _replay_temporal_fields(rec: dict, mid: str) -> dict[str, str]:
    """Temporal fields for a replayed record.

    ``recorded_at`` is the ORIGINAL enqueue time (``ts``), so a write delayed
    by an outage does not look newer than it is. A record with no usable
    ``ts`` is stamped at replay time and says so.
    """
    declared = _declared_temporal(rec.get("metadata"))
    if not temporal_enabled():
        # A queued provenance-only write can still preserve its source.
        source = declared.get("source")
        return {"source": source} if isinstance(source, str) and source else {}
    try:
        queued_at = datetime.fromtimestamp(float(rec["ts"]), timezone.utc)
        origin = "queue"
    except (KeyError, TypeError, ValueError, OverflowError, OSError):
        queued_at = datetime.now(timezone.utc)
        origin = "replay"
    return build_temporal_fields(
        rec["text"],
        now=queued_at,
        declared=declared,
        record_id=mid,
        recorded_at=queued_at,
        recorded_at_source=origin,
    )


def _replay_verbatim(memory, rec: dict, *, vector: list[float] | None = None) -> None:
    """Insert a queued record without extraction, reusing its vector if prepared.

    Idempotent under retry: chroma's insert with a duplicate id raises; we
    catch and treat as success because the prior partial-attempt already
    persisted the vector.
    """
    mid = rec.get("id") or str(uuid.uuid4())
    if vector is None:
        vector = _embed_bounded(memory.embedding_model, rec["text"])
    if relation_envelopes_enabled():
        payload, _ = ingestion_payload(
            text=rec["text"],
            user_id=rec["user_id"],
            record_id=mid,
            metadata=rec.get("metadata"),
        )
    else:
        payload = {"data": rec["text"], "user_id": rec["user_id"]}
    temporal_fields = _replay_temporal_fields(rec, mid)
    payload.update(temporal_fields)
    try:
        inserted = memory.vector_store.insert(
            vectors=[vector],
            payloads=[payload],
            ids=[mid],
        )
        if isinstance(inserted, ExistingRecords):
            # A verified replay may have found the canonical write already
            # committed. Its recorded time takes precedence over the queue.
            stored = inserted.payloads[mid]
            if stored.get("recorded_at"):
                temporal_fields = {key: stored[key] for key in temporal_fields if key in stored}
        _index_write(mid, temporal_fields)
    except Exception as e:
        # chromadb raises on duplicate ids — that's a successful prior insert.
        # For relation records with caller-stable IDs, verify the prior payload
        # before calling the retry idempotent.  Otherwise an ID collision could
        # silently discard different raw evidence.
        from chromadb.errors import DuplicateIDError
        duplicate_markers = ("existing embedding id", "duplicate embedding id",
                             "duplicate id", "id already exists")
        if isinstance(e, DuplicateIDError) or any(marker in str(e).lower() for marker in duplicate_markers):
            if relation_envelopes_enabled() and rec.get("metadata") is not None:
                existing = memory.vector_store.get(mid)
                existing_payload = dict(getattr(existing, "payload", None) or {})
                expected_payload, _ = ingestion_payload(
                    text=rec["text"],
                    user_id=rec["user_id"],
                    record_id=mid,
                    metadata=rec.get("metadata"),
                )
                expected_payload.update(temporal_fields)
                if not same_record_payload(existing_payload, expected_payload):
                    raise RuntimeError(
                        "duplicate relation record id has different raw evidence"
                    ) from e
            return
        raise
