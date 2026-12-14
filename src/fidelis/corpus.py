"""Offline inspection and verified recovery of a local Fidelis corpus."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sqlite3
import stat
import tempfile
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path

from fidelis.chroma_metadata import (
    OfflineChromaError,
    collection_generation,
    database_stamp,
    open_metadata,
)
from fidelis.store_lease import store_lease
from fidelis.temporal import SupersessionIndex, declared_supersedes, temporal_status
from fidelis.temporal_index import sidecar_path

_FORMAT = "fidelis-corpus-backup-v1"
_MANIFEST = "manifest.json"
_BUFFER_SIZE = 1024 * 1024


class CorpusError(RuntimeError):
    """The selected corpus or backup could not be verified."""


def _existing_directory(path: str | Path) -> Path:
    path = Path(path).expanduser().absolute()
    if not stat.S_ISDIR(path.lstat().st_mode):
        raise CorpusError(f"Expected a local directory: {path}")
    return path.resolve(strict=True)


def _future_directory(path: str | Path) -> Path:
    path = Path(path).expanduser().absolute()
    return path.parent.resolve(strict=True) / path.name


def _inside(output: Path, root: Path) -> bool:
    # Compare directory identities even on case-insensitive volumes.
    return any(parent.samefile(root) for parent in output.parents)


def inspect_corpus(
    store: str | Path, *, collection: str, user_id: str, after: int = 0, limit: int = 50,
) -> dict:
    """Return a bounded page of original records from the stopped store."""
    if not collection or not user_id:
        raise CorpusError("Collection and user ID must be non-empty")
    if not 1 <= limit <= 200 or not 0 <= after <= 2**63 - 1:
        raise CorpusError("Use a limit from 1 to 200 and a non-negative SQLite cursor")
    store = _existing_directory(store)
    with store_lease(store, exclusive=False), open_metadata(store) as (db, _):
        generation = collection_generation(db, collection)
        if generation is None:
            raise CorpusError(f"Collection does not exist: {collection}")
        scope = """
            SELECT e.id, e.embedding_id
            FROM embeddings e JOIN embedding_metadata owner
                ON owner.id = e.id AND owner.key = 'user_id'
            WHERE e.segment_id = ? AND owner.string_value = ?
        """
        params = (generation.segment_id, user_id)
        count = db.execute(f"SELECT COUNT(*) FROM ({scope})", params).fetchone()[0]
        rows = db.execute(
            f"SELECT id, embedding_id FROM ({scope}) WHERE id > ? ORDER BY id LIMIT ?",
            (*params, after, limit + 1),
        ).fetchall()
        records = {}
        for row_id, record_id in rows[:limit]:
            metadata = {}
            for key, text, integer, floating, boolean in db.execute(
                """
                SELECT key, string_value, int_value, float_value, bool_value
                FROM embedding_metadata WHERE id = ?
                """,
                (row_id,),
            ):
                if key != "chroma:document":
                    values = (text, integer, floating, None if boolean is None else bool(boolean))
                    metadata[key] = next((value for value in values if value is not None), None)
            records[record_id] = metadata

        index = SupersessionIndex()
        if records:
            # The canonical declaration lives on the correcting record. A
            # missed/stale sidecar entry must not hide it during inspection.
            for record_id, supersedes, recorded_at in db.execute(
                f"""
                SELECT ids.embedding_id, s.string_value, t.string_value
                FROM ({scope}) ids
                JOIN embedding_metadata s ON s.id = ids.id AND s.key = 'supersedes_json'
                LEFT JOIN embedding_metadata t ON t.id = ids.id AND t.key = 'recorded_at'
                """,
                params,
            ):
                for target in declared_supersedes({"supersedes_json": supersedes}):
                    if target in records:
                        index.add(target, record_id, recorded_at)

        now = datetime.now(timezone.utc)
        return {
            "collection": collection,
            "user_id": user_id,
            "count": count,
            "next_cursor": rows[limit - 1][0] if len(rows) > limit else None,
            "records": [
                {
                    "id": record_id,
                    "text": metadata.get("data"),
                    "metadata": {key: value for key, value in metadata.items() if key != "data"},
                    "supersedes": declared_supersedes(metadata),
                    "temporal": temporal_status(metadata, record_id, index=index, now=now),
                }
                for record_id, metadata in records.items()
            ],
        }


def _stamp(info: os.stat_result) -> tuple[int, ...]:
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise CorpusError("Corpus files must be regular files with one link")
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _snapshot_files(store: Path) -> dict[str, tuple[Path, tuple[int, ...]]]:
    """List native files by their names in a portable backup."""
    database_stamp(store / "chroma.sqlite3")
    temporal = sidecar_path(store)
    entries = {}

    def scan(path: Path, relative: Path) -> None:
        info = path.lstat()
        if stat.S_ISDIR(info.st_mode):
            for child in path.iterdir():
                scan(child, relative / child.name)
        else:
            entries[relative.as_posix()] = (path, _stamp(info))

    scan(store, Path("store"))
    journal = temporal.with_name(temporal.name + "-journal")
    wal = temporal.with_name(temporal.name + "-wal")
    if os.path.lexists(journal) and _stamp(journal.lstat())[2]:
        raise OfflineChromaError("An active SQLite rollback journal exists for the temporal index")
    if os.path.lexists(temporal):
        entries["store.temporal.sqlite"] = (temporal, _stamp(temporal.lstat()))
        if os.path.lexists(wal):
            entries["store.temporal.sqlite-wal"] = (wal, _stamp(wal.lstat()))
    elif os.path.lexists(wal):
        raise CorpusError("The temporal WAL exists without its database")
    return entries


def _private_file(path: Path):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    return os.fdopen(fd, "wb")


def _hash_file(source: Path, stamp: tuple[int, ...], target: Path | None = None) -> str:
    digest = hashlib.sha256()
    fd = os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as reader:
        if _stamp(os.fstat(reader.fileno())) != stamp:
            raise CorpusError(f"File changed during verification: {source.name}")
        if target is None:
            for block in iter(lambda: reader.read(_BUFFER_SIZE), b""):
                digest.update(block)
        else:
            target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            with _private_file(target) as writer:
                for block in iter(lambda: reader.read(_BUFFER_SIZE), b""):
                    writer.write(block)
                    digest.update(block)
                writer.flush()
                os.fsync(writer.fileno())
        if _stamp(os.fstat(reader.fileno())) != stamp:
            raise CorpusError(f"File changed during verification: {source.name}")
    return digest.hexdigest()


def _copy_verified(store: Path, destination: Path) -> bytes:
    entries = _snapshot_files(store)
    files = {}
    for relative, (source, stamp) in sorted(entries.items()):
        target = destination / relative
        digest = _hash_file(source, stamp, target)
        if target.stat().st_size != stamp[2] or _hash_file(target, _stamp(target.lstat())) != digest:
            raise CorpusError(f"Copied file failed verification: {relative}")
        files[relative] = {"size": stamp[2], "sha256": digest}
    if entries != _snapshot_files(store):
        raise CorpusError("The corpus changed during backup or restore")
    return (json.dumps({"format": _FORMAT, "files": files}, sort_keys=True, indent=2) + "\n").encode()


def _verify_database(connection: sqlite3.Connection, tables: set[str], name: str) -> None:
    connection.execute("PRAGMA trusted_schema=OFF")
    existing = {
        row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    if not tables <= existing or connection.execute("PRAGMA quick_check(1)").fetchone() != ("ok",):
        raise CorpusError(f"Backup failed the integrity or schema check for {name}")


def _verify_store(store: Path) -> None:
    with open_metadata(store) as (connection, _):
        _verify_database(
            connection, {"collections", "segments", "embeddings", "embedding_metadata",
                         "databases", "max_seq_id", "embeddings_queue"},
            "chroma.sqlite3",
        )
    temporal = sidecar_path(store)
    if temporal.is_file():
        wal = temporal.with_name(temporal.name + "-wal")
        had_wal = wal.exists()
        try:
            # Validate committed WAL frames on the staged copy. A read-only
            # connection can create its transient -shm file here.
            with closing(sqlite3.connect(temporal.as_uri() + "?mode=ro", uri=True)) as connection:
                _verify_database(connection, {"records", "supersedes"}, temporal.name)
        except sqlite3.Error as exc:
            raise CorpusError("Backup failed to read the temporal index") from exc
        finally:
            temporal.with_name(temporal.name + "-shm").unlink(missing_ok=True)
            if not had_wal:
                wal.unlink(missing_ok=True)


def _sync_directory(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _seal_manifest(data: Path, manifest: bytes) -> None:
    with _private_file(data / _MANIFEST) as file:
        file.write(manifest)
        file.flush()
        os.fsync(file.fileno())
    for directory, _, _ in os.walk(data, topdown=False):
        _sync_directory(Path(directory))


@contextmanager
def _new_workspace(output: Path) -> Iterator[Path]:
    """Reserve a fresh name, then publish a verified data directory all at once."""
    try:
        output.mkdir(mode=0o700)
    except FileExistsError as exc:
        raise CorpusError(f"Choose a new output directory: {output}") from exc
    stage = None
    try:
        stage = Path(tempfile.mkdtemp(prefix=".partial-", dir=output))
        yield stage
        stage.rename(output / "data")
        stage = None
        _sync_directory(output)
        _sync_directory(output.parent)
    finally:
        if stage is not None:
            shutil.rmtree(stage)
        if not (output / "data").exists():
            output.rmdir()


def backup_corpus(store: str | Path, output: str | Path) -> dict:
    """Copy the stopped native store and temporal sidecar to a new backup."""
    store = _existing_directory(store)
    output = _future_directory(output)
    if _inside(output, store):
        raise CorpusError("Choose a backup directory outside the source store")
    with store_lease(store, exclusive=False), _new_workspace(output) as stage:
        manifest = _copy_verified(store, stage)
        _verify_store(stage / "store")
        _seal_manifest(stage, manifest)
    return {
        "backup": str(output),
        "files": len(json.loads(manifest)["files"]),
        "sha256": hashlib.sha256(manifest).hexdigest(),
    }


def restore_corpus(backup: str | Path, output: str | Path, *, expected_sha256: str) -> dict:
    """Restore the exact backup into a fresh workspace."""
    if re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256) is None:
        raise CorpusError("Supply the 64-character SHA-256 printed by backup")
    backup = _existing_directory(backup)
    data = _existing_directory(backup / "data")
    store = _existing_directory(data / "store")
    output = _future_directory(output)
    if _inside(output, backup):
        raise CorpusError("Choose a restore directory outside the backup")

    with store_lease(store, exclusive=False):
        manifest_path = data / _MANIFEST
        stamp = _stamp(manifest_path.lstat())
        if _hash_file(manifest_path, stamp) != expected_sha256.lower():
            raise CorpusError("Backup manifest digest differs from the expected SHA-256")
        with _new_workspace(output) as stage:
            manifest = _copy_verified(store, stage)
            if hashlib.sha256(manifest).hexdigest() != expected_sha256.lower():
                raise CorpusError("Backup files differ from the verified manifest")
            _verify_store(stage / "store")
            _seal_manifest(stage, manifest)

    return {
        "store": str(output / "data" / "store"),
        "files": len(json.loads(manifest)["files"]),
        "sha256": expected_sha256.lower(),
    }
