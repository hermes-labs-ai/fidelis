"""Offline, bounded migration of existing records into the current passage index."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import re
import sqlite3
import stat
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

from fidelis.store_lease import store_lease

DEFAULT_BATCH_SIZE = 10
MAX_BATCH_SIZE = 100
_LOCAL_OLLAMA = "http://127.0.0.1:11434"


class BackfillError(RuntimeError):
    """The target could not be inspected or safely backfilled."""


@dataclass(frozen=True)
class _Generation:
    collection_id: str
    segment_id: str
    sequence: int


@dataclass
class _Progress:
    cursor: int = 0
    checked: int = 0
    unindexable: int = 0
    complete: bool = False


@dataclass
class _Checkpoint:
    snapshot: dict
    database_stamp: list[int] | None
    progress: _Progress
    sparse_gap: int | None = None
    native_sparse_gap: str | None = None


def _digest(value: str) -> str:
    match = re.fullmatch(r"(?:sha256:)?([0-9a-fA-F]{64})", value)
    if not match:
        raise ValueError("model digest must be a full SHA-256 digest")
    return match[1].lower()


def _validate_ollama_url(value: str) -> None:
    url = urlsplit(value)
    try:
        loopback = ipaddress.ip_address(url.hostname or "").is_loopback
    except ValueError:
        loopback = False
    if (
        url.scheme != "http" or not loopback or url.username is not None or url.path not in ("", "/")
        or url.query or url.fragment or not url.port
    ):
        raise ValueError("Ollama URL must use an explicit loopback IP address and port")


def _check_journal(db: Path) -> None:
    for suffix in ("-wal", "-journal"):
        journal = db.with_name(db.name + suffix)
        try:
            pending = journal.stat().st_size > 0
        except FileNotFoundError:
            pending = False
        if pending:
            raise BackfillError("Chroma has an active SQLite journal; close it cleanly before backfill")


@contextmanager
def _offline_db(store: Path) -> Iterator[tuple[sqlite3.Connection, list[int]]]:
    # An immutable read never creates journals. The migration caller holds
    # the exclusive store lease. Startup revalidation is isolated in a child
    # and rejects any write observed around this scan.
    db = store / "chroma.sqlite3"
    stamp = _database_stamp(db)
    try:
        with closing(sqlite3.connect(db.as_uri() + "?mode=ro&immutable=1", uri=True)) as con:
            yield con, stamp
    except sqlite3.Error as exc:
        raise BackfillError("unsupported or unreadable Chroma metadata schema") from exc
    if _database_stamp(db) != stamp:
        raise BackfillError("Chroma database changed during offline inspection")


def _database_stamp(db: Path) -> list[int]:
    """Scope a receipt to a journal-free file without opening the database."""
    _check_journal(db)
    try:
        info = db.lstat()
    except FileNotFoundError as exc:
        raise BackfillError("target must contain an existing local chroma.sqlite3 file") from exc
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise BackfillError("target must contain an existing local chroma.sqlite3 file")
    _check_journal(db)
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def _sequence(value: int | bytes | None) -> int:
    if value is None:
        return 0
    if isinstance(value, bytes) and len(value) in (8, 24):
        return int.from_bytes(value, "big")
    if isinstance(value, int) and value >= 0:
        return value
    raise BackfillError("unsupported Chroma sequence format")


def _generation(con: sqlite3.Connection, collection: str) -> _Generation | None:
    records = con.execute(
        """
        SELECT c.id, s.id, m.seq_id
        FROM collections c JOIN databases d ON c.database_id = d.id
        JOIN segments s ON s.collection = c.id
        LEFT JOIN max_seq_id m ON m.segment_id = s.id
        WHERE c.name = ? AND d.name = 'default_database' AND d.tenant_id = 'default_tenant'
            AND s.scope = 'METADATA'
        """,
        (collection,),
    ).fetchall()
    if not records:
        return None
    if len(records) != 1:
        raise BackfillError("ambiguous Chroma metadata segment")
    collection_id, segment_id, sequence = records[0]
    sequence = _sequence(sequence)
    pending = con.execute(
        "SELECT 1 FROM embeddings_queue WHERE seq_id > ? AND topic LIKE ? LIMIT 1",
        (sequence, f"%/{collection_id}"),
    ).fetchone()
    if pending:
        raise BackfillError("Chroma metadata is behind its write queue; close the store cleanly")
    return _Generation(collection_id, segment_id, sequence)


def _page(
    con: sqlite3.Connection, source: _Generation, user_id: str, cursor: int, limit: int,
) -> list[tuple[int, str, str | None]]:
    return con.execute(
        """
        SELECT e.id, e.embedding_id, content.string_value
        FROM embeddings e
        JOIN embedding_metadata owner ON owner.id = e.id AND owner.key = 'user_id'
        LEFT JOIN embedding_metadata content ON content.id = e.id AND content.key = 'data'
        WHERE e.segment_id = ? AND e.id > ? AND owner.string_value = ?
        ORDER BY e.id LIMIT ?
        """,
        (source.segment_id, cursor, user_id, limit),
    ).fetchall()


def _checkpoint_path(store: Path, collection_id: str, user_id: str, revision: str) -> Path:
    scope = json.dumps([collection_id, user_id, revision], separators=(",", ":")).encode()
    return store / f".fidelis-embedding-backfill-{hashlib.sha256(scope).hexdigest()}.json"


def _namespace_generation(
    con: sqlite3.Connection, collection: _Generation, user_id: str,
) -> dict:
    # Chroma updates each row's operation sequence on update/upsert. Bind
    # the checkpoint to the ordered row identities and sequences in its
    # own namespace, even when other namespaces share these collections.
    digest = hashlib.sha256()
    rows = con.execute(
        """
        SELECT e.id, e.seq_id
        FROM embeddings e
        JOIN embedding_metadata owner ON owner.id = e.id AND owner.key = 'user_id'
        WHERE e.segment_id = ? AND owner.string_value = ?
        ORDER BY e.id
        """,
        (collection.segment_id, user_id),
    )
    for row_id, seq_id in rows:
        digest.update(row_id.to_bytes(8, "big", signed=True))
        digest.update(_sequence(seq_id).to_bytes(24, "big"))
    return {
        "collection_id": collection.collection_id,
        "segment_id": collection.segment_id,
        "namespace_digest": digest.hexdigest(),
    }


def _snapshot(
    con: sqlite3.Connection, source: _Generation, index: _Generation | None, user_id: str,
) -> dict:
    return {
        "source": _namespace_generation(con, source, user_id),
        "index": _namespace_generation(con, index, user_id) if index is not None else None,
    }


def _coverage(progress: _Progress) -> str:
    if progress.complete and not progress.unindexable:
        return "complete_proven_at_backfill"
    return "partial" if progress.checked else "legacy_unverified"


def _load_checkpoint(path: Path) -> _Checkpoint | None:
    if path.is_symlink():
        raise BackfillError("backfill checkpoint must not be a symbolic link")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise BackfillError("unreadable backfill checkpoint") from exc
    try:
        if raw["version"] != 1:
            raise ValueError("checkpoint version")
        progress = _Progress(**raw["progress"])
        counts = (progress.cursor, progress.checked, progress.unindexable)
        if (
            any(type(value) is not int or value < 0 for value in counts)
            or type(progress.complete) is not bool
            or progress.unindexable > progress.checked
        ):
            raise ValueError("checkpoint progress")
        return _Checkpoint(
            raw["snapshot"], raw.get("database_stamp"), progress, raw.get("sparse_gap"),
            raw.get("native_sparse_gap"),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise BackfillError("invalid backfill checkpoint") from exc


def _save_progress(path: Path, checkpoint: _Checkpoint) -> None:
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=".embedding-backfill-", mode="w", encoding="utf-8", delete=False,
    ) as file:
        temp = Path(file.name)
        try:
            json.dump({"version": 1, **asdict(checkpoint)}, file)
            file.flush()
            os.fsync(file.fileno())
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


@contextmanager
def _open_passages(
    store: Path, collection: str, collection_id: str, model: str, digest: str, ollama_url: str,
):
    import chromadb
    import ollama
    from fidelis.chroma_offline import offline_settings
    from fidelis.embedding_windows import OllamaWindows
    from fidelis.passage_index import PassageIndex

    ollama_client = ollama.Client(
        host=ollama_url, timeout=10, trust_env=False, follow_redirects=False,
    )
    windows = OllamaWindows(ollama_client, model)
    if windows.model_digest != digest:
        raise BackfillError("the installed Ollama model digest differs from --model-digest")
    settings = offline_settings()
    if settings.chroma_api_impl not in {
        "chromadb.api.rust.RustBindingsAPI", "chromadb.api.segment.SegmentAPI",
    }:
        raise BackfillError("backfill requires a local persistent Chroma backend")
    client = chromadb.PersistentClient(path=str(store), settings=settings)
    try:
        canonical = client.get_collection(name=collection, embedding_function=None)
        if str(canonical.id) != collection_id:
            raise BackfillError("the canonical collection changed before apply")
        yield PassageIndex(SimpleNamespace(client=client, collection=canonical), windows), canonical
    finally:
        close = getattr(client, "close", None)
        if close is not None:
            close()
        else:
            # Chroma 0.5 lacks Client.close(). Remove just this stopped
            # persistent system, leaving unrelated in-process clients alone.
            client._system.stop()
            client._identifier_to_system.pop(client._identifier, None)


def _apply_page(index, canonical, user_id: str, rows, progress: _Progress, report: dict) -> None:
    for cursor, record_id, text in rows:
        if not text or not text.strip():
            progress.unindexable += 1
        else:
            try:
                result = canonical.get(ids=[record_id], include=["metadatas"])
                metadatas = result.get("metadatas") or []
                payload = metadatas[0] if metadatas else None
                if not payload or payload.get("data") != text or payload.get("user_id") != user_id:
                    raise BackfillError("canonical text or namespace changed")
                existing = index.window_count(record_id, payload)
                # index_legacy stages lexical writes with required=True. A failed
                # replacement raises before the cursor advances, so gap cleanup
                # cannot acknowledge an incomplete page under our exclusive lease.
                if index.index_legacy(record_id, payload) <= 0:
                    raise BackfillError("passage materialization was not committed")
                if existing is not None:
                    report["already_indexed"] += 1
                elif index.window_count(record_id, payload) is None:
                    report["verified_canonical"] += 1
                else:
                    report["indexed"] += 1
            except Exception as exc:
                report["failure"] = {"record_id": record_id, "kind": type(exc).__name__}
                break
        progress.checked += 1
        progress.cursor = cursor


def run_embedding_backfill(
    store_path: str | Path,
    *,
    collection: str,
    user_id: str,
    model: str,
    model_digest: str,
    batch_size: int = DEFAULT_BATCH_SIZE,
    apply: bool = False,
    expected_collection_id: str | None = None,
    ollama_url: str = _LOCAL_OLLAMA,
) -> dict:
    """Inspect or apply one resumable batch, preserving all canonical records."""
    from fidelis.embedding_windows import OllamaWindows
    from fidelis.passage_index import lexical_gap_collection_name, passage_collection_name
    from fidelis.passage_lexical import LexicalPassages

    if isinstance(store_path, str) and not store_path.strip():
        raise ValueError("store path must be explicit and nonempty")
    if type(apply) is not bool:
        raise ValueError("apply must be explicitly true or false")
    if type(batch_size) is not int or not 1 <= batch_size <= MAX_BATCH_SIZE:
        raise ValueError(f"batch size must be an integer from 1 to {MAX_BATCH_SIZE}")
    if any(not isinstance(value, str) or not value.strip() for value in (collection, user_id, model)):
        raise ValueError("collection, user ID, and model must be explicit and nonempty")
    if apply and not expected_collection_id:
        raise ValueError("--apply requires the canonical collection ID from inspection")
    _validate_ollama_url(ollama_url)
    digest = _digest(model_digest)
    revision = OllamaWindows(None, model, model_revision=digest).revision
    with store_lease(store_path, exclusive=True) as store:
        with _offline_db(store) as (con, database_stamp):
            source = _generation(con, collection)
            if source is None:
                raise BackfillError("canonical collection does not exist")
            if expected_collection_id and source.collection_id != expected_collection_id:
                raise BackfillError("target collection ID does not match the expected collection ID")
            index_name = passage_collection_name(source.collection_id, revision)
            checkpoint = _checkpoint_path(store, source.collection_id, user_id, revision)
            snapshot = _snapshot(con, source, _generation(con, index_name), user_id)
            saved = _load_checkpoint(checkpoint)
            lexical = LexicalPassages(store, source.collection_id)
            sparse_gap = lexical.gap_generation(user_id)
            native_gap_name = lexical_gap_collection_name(source.collection_id, user_id)
            native_generation = _generation(con, native_gap_name)
            native_gap = native_generation.collection_id if native_generation is not None else None
            has_gap = sparse_gap is not None or native_gap is not None
            restart_gap = has_gap and (
                saved is None or (sparse_gap, native_gap) != (saved.sparse_gap, saved.native_sparse_gap)
            )
            missing_lexical = False
            progress = _Progress()
            if saved is not None and saved.snapshot == snapshot:
                missing_lexical = (
                    saved.progress.checked > saved.progress.unindexable and not lexical.exists(user_id)
                )
                if not missing_lexical and not restart_gap:
                    progress = saved.progress
            page = _page(con, source, user_id, progress.cursor, batch_size + 1)
        if not page and not progress.checked and not progress.complete and not has_gap:
            raise BackfillError("target collection has no records for this user ID")

        rows, has_more = page[:batch_size], len(page) > batch_size
        report = {
            "mode": "apply" if apply else "inspect",
            "store_path": str(store),
            "collection": collection,
            "collection_id": source.collection_id,
            "user_id": user_id,
            "model": model,
            "model_digest": digest,
            "revision": revision,
            "passage_collection": index_name,
            "lexical_sidecar": str(lexical._path(user_id)),
            "batch_size": batch_size,
            "batch_candidates": len(rows),
            "batch_unindexable": sum(not text or not text.strip() for _, _, text in rows),
            "indexed": 0,
            "already_indexed": 0,
            "verified_canonical": 0,
            "failure": None,
        }
        if apply and (rows or (has_gap and (not progress.complete or native_gap is not None))):
            with _open_passages(store, collection, source.collection_id, model, digest, ollama_url) as (
                index, canonical,
            ):
                client = index.vector_store.client
                if native_gap is not None:
                    marker = client.get_collection(name=native_gap_name, embedding_function=None)
                    if str(marker.id) != native_gap or marker.count():
                        raise BackfillError("native lexical gap marker changed or contains records")
                if restart_gap:
                    lexical.reset_namespace(user_id)
                if missing_lexical and not has_gap:
                    lexical.mark_incomplete(user_id)
                _apply_page(index, canonical, user_id, rows, progress, report)
                progress.complete = not has_more and report["failure"] is None
                if progress.complete and native_gap is not None:
                    client.delete_collection(name=native_gap_name)
                    native_gap = None
            with _offline_db(store) as (con, database_stamp):
                current = _generation(con, collection)
                if current is None:
                    raise BackfillError("canonical collection changed during backfill; retry offline")
                updated = _snapshot(con, current, _generation(con, index_name), user_id)
                if updated["source"] != snapshot["source"]:
                    raise BackfillError("canonical collection changed during backfill; retry offline")
                snapshot = updated
            sparse_gap = lexical.gap_generation(user_id)
            _save_progress(
                checkpoint, _Checkpoint(snapshot, database_stamp, progress, sparse_gap, native_gap),
            )
        elif apply and saved is not None and saved.database_stamp != database_stamp:
            # An unrelated collection write or restored copy can change file
            # identity without changing the verified collection generations.
            _save_progress(
                checkpoint, _Checkpoint(snapshot, database_stamp, progress, sparse_gap, native_gap),
            )
        if apply and progress.complete and sparse_gap is not None:
            lexical.clear_incomplete(user_id)
            sparse_gap = None
        report["progress"] = asdict(progress)
        report["lexical_repair_pending"] = (
            sparse_gap is not None or native_gap is not None or (not apply and missing_lexical)
        )
        report["has_more"] = (bool(rows) or has_gap) and not progress.complete
        report["coverage"] = _coverage(progress)
        return report


def _probe_live_generations() -> None:
    """Read generations in a dedicated process that has no Chroma connection."""
    store_path, canonical, derived, user_id = json.load(sys.stdin)
    with _offline_db(Path(store_path)) as (con, stamp):
        source = _generation(con, canonical)
        if source is None:
            return
        snapshot = _snapshot(con, source, _generation(con, derived), user_id)
    print(json.dumps({"database_stamp": stamp, "snapshot": snapshot}))


def _revalidate_generations(
    store: Path, index, user_id: str, saved: _Checkpoint, stamp: list[int],
) -> bool | None:
    command = (
        "import sys; sys.path.insert(0, sys.argv.pop(1)); "
        "from fidelis.embedding_backfill import _probe_live_generations; _probe_live_generations()"
    )
    # Closing a Chroma-file descriptor here could drop Chroma's SQLite
    # locks. An independent exec has its own descriptors and POSIX locks.
    try:
        result = subprocess.run(
            [
                sys.executable, "-I", "-B", "-c", command, str(Path(__file__).resolve().parents[1]),
            ],
            input=json.dumps(
                [str(store), index.vector_store.collection.name, index.collection.name, user_id],
            ),
            capture_output=True, text=True, check=True, timeout=1.0,
        )
        checked = json.loads(result.stdout)
        if checked["database_stamp"] == stamp and _database_stamp(store / "chroma.sqlite3") == stamp:
            return checked["snapshot"] == saved.snapshot
    except (OSError, BackfillError, subprocess.SubprocessError, KeyError, TypeError, ValueError):
        pass
    return None


def historical_embedding_coverage(store_path: str | Path, index, user_id: str) -> str:
    """Recognize an offline receipt without opening the live DB in this process."""
    try:
        store = Path(store_path).expanduser().resolve()
        canonical_id = str(index.vector_store.collection.id)
        checkpoint = _checkpoint_path(store, canonical_id, user_id, index.windows.revision)
        saved = _load_checkpoint(checkpoint)
        if saved is None or saved.database_stamp is None or (
            saved.snapshot["source"]["collection_id"] != canonical_id
            or saved.snapshot["index"]["collection_id"] != str(index.collection.id)
        ):
            return "legacy_unverified"
        settings = index.vector_store.client.get_settings()
        if not settings.is_persistent or Path(settings.persist_directory).resolve() != store:
            return "legacy_unverified"
        with index._lock:
            stamp = _database_stamp(store / "chroma.sqlite3")
            cached = getattr(index, "_historical_proof", None)
            if cached is None:
                cached = index._historical_proof = {}
            previous = cached.get(user_id)
            if previous is not None and previous[0] == saved:
                _, checked_stamp, verdict = previous
                if verdict is False:
                    return "legacy_unverified"
                if checked_stamp == stamp:
                    return _coverage(saved.progress) if verdict is True else "legacy_unverified"
            # Only a changed file stamp needs isolated revalidation. A
            # verified scoped mismatch makes this receipt stale for this run.
            verdict = saved.database_stamp == stamp or _revalidate_generations(
                store, index, user_id, saved, stamp,
            )
            cached[user_id] = (saved, stamp, verdict)
            if verdict is True:
                return _coverage(saved.progress)
    except (OSError, RuntimeError, KeyError, TypeError, AttributeError, ValueError):
        pass
    return "legacy_unverified"
