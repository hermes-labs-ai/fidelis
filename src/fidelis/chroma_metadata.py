"""Read the native Chroma metadata of a locally selected store without writes."""

from __future__ import annotations

import sqlite3
import stat
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path


class OfflineChromaError(RuntimeError):
    """The on-disk view cannot safely be read as a complete generation."""


@dataclass(frozen=True)
class CollectionGeneration:
    collection_id: str
    segment_id: str
    sequence: int


def check_journal(db: Path) -> None:
    for suffix in ("-wal", "-journal"):
        journal = db.with_name(db.name + suffix)
        try:
            pending = journal.stat().st_size > 0
        except FileNotFoundError:
            pending = False
        if pending:
            raise OfflineChromaError("An active SQLite journal exists; close the store cleanly")


@contextmanager
def open_metadata(store: Path) -> Iterator[tuple[sqlite3.Connection, list[int]]]:
    # Callers stop writers or compare this stamp against a live generation.
    # An immutable read never creates journals.
    db = store / "chroma.sqlite3"
    stamp = database_stamp(db)
    try:
        with closing(sqlite3.connect(db.as_uri() + "?mode=ro&immutable=1", uri=True)) as con:
            yield con, stamp
    except sqlite3.Error as exc:
        raise OfflineChromaError("unsupported or unreadable Chroma metadata schema") from exc
    if database_stamp(db) != stamp:
        raise OfflineChromaError("Chroma database changed during offline inspection")


def database_stamp(db: Path) -> list[int]:
    """Scope a receipt to a journal-free file without opening the database."""
    check_journal(db)
    try:
        info = db.lstat()
    except FileNotFoundError as exc:
        raise OfflineChromaError("target must contain an existing local chroma.sqlite3 file") from exc
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise OfflineChromaError("target must contain an existing local chroma.sqlite3 file")
    check_journal(db)
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def decode_sequence(value: int | bytes | None) -> int:
    if value is None:
        return 0
    if isinstance(value, bytes) and len(value) in (8, 24):
        return int.from_bytes(value, "big")
    if isinstance(value, int) and value >= 0:
        return value
    raise OfflineChromaError("unsupported Chroma sequence format")


def collection_generation(con: sqlite3.Connection, collection: str) -> CollectionGeneration | None:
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
        raise OfflineChromaError("ambiguous Chroma metadata segment")
    collection_id, segment_id, sequence = records[0]
    sequence = decode_sequence(sequence)
    pending = con.execute(
        "SELECT 1 FROM embeddings_queue WHERE seq_id > ? AND topic LIKE ? LIMIT 1",
        (sequence, f"%/{collection_id}"),
    ).fetchone()
    if pending:
        raise OfflineChromaError("Chroma metadata is behind its write queue; close the store cleanly")
    return CollectionGeneration(collection_id, segment_id, sequence)
