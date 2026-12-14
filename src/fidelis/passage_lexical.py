"""A rebuildable lexical index over canonical passage ranges.

The index stores scoped, salted feature digests and canonical pointers. It
never sends source text, query text, or plaintext tokens to SQLite.
"""

from __future__ import annotations

import hashlib
import os
import re
import sqlite3
import stat
import tempfile
import threading
import unicodedata
import uuid
from collections.abc import Iterable, Iterator
from contextlib import closing, contextmanager
from pathlib import Path

_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff\U00020000-\U000323af]")
_STOP = frozenset({
    "a", "an", "about", "and", "are", "as", "at", "be", "by", "can", "could", "did",
    "do", "does", "for", "from", "had", "has", "have", "how", "i", "in", "is", "it",
    "me", "my", "of", "on", "or", "our", "should", "tell", "that", "the", "their", "them",
    "there", "these", "they", "this", "to", "us", "was", "we", "were", "what", "when",
    "where", "which", "who", "why", "will", "with", "would", "you", "your",
})
_MAX_QUERY_FEATURES = 512
_SEARCH_VM_STEPS = 10_000_000
_PROGRESS_INTERVAL = 10_000
_SCHEMA = """
CREATE TABLE IF NOT EXISTS key_material (
    only_row INTEGER PRIMARY KEY CHECK (only_row = 1), salt BLOB NOT NULL
);
INSERT OR IGNORE INTO key_material VALUES (1, randomblob(16));
CREATE TABLE IF NOT EXISTS passages (
    passage_id INTEGER PRIMARY KEY, record_id TEXT NOT NULL,
    digest TEXT NOT NULL, start INTEGER NOT NULL, end INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS passages_record ON passages(record_id);
CREATE TABLE IF NOT EXISTS postings (
    feature BLOB NOT NULL, passage_id INTEGER NOT NULL
        REFERENCES passages(passage_id) ON DELETE CASCADE,
    PRIMARY KEY (feature, passage_id)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS postings_passage ON postings(passage_id);
PRAGMA user_version = 1;
"""


class LexicalSearchLimit(RuntimeError):
    """A query exceeded the number of features or the SQLite work budget."""


def _words(text: str) -> Iterator[str]:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    for match in _WORD.finditer(normalized):
        word = match[0]
        start = 0
        for marker in _CJK.finditer(word):
            if start < marker.start():
                yield word[start:marker.start()]
            yield marker[0]
            start = marker.end()
        if start < len(word):
            yield word[start:]


def _features(text: str, salt: bytes, *, limit: int | None = None) -> dict[bytes, bool]:
    features: dict[bytes, bool] = {}
    previous = None
    for word in _words(text):
        if word in _STOP or (len(word) < 2 and not _CJK.fullmatch(word)):
            previous = None
            continue
        term = word.encode("utf-8")
        features[hashlib.blake2b(term, key=salt, digest_size=16).digest()] = False
        if previous is not None:
            phrase = previous + b"\0" + term
            features[hashlib.blake2b(phrase, key=salt, digest_size=16).digest()] = True
        if limit is not None and len(features) > limit:
            raise LexicalSearchLimit("lexical query has too many distinct features")
        previous = term
    return features


def _file_component(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:32]


class LexicalPassages:
    """Local postings for one canonical collection and index revision."""

    def __init__(self, path: str | Path, index_id: str):
        self.path = Path(path).absolute()
        self.prefix = f".fidelis-lexical-v1-{_file_component(index_id)}-"
        self._lock = threading.RLock()

    def _path(self, user_id: str) -> Path:
        return self.path / f"{self.prefix}{_file_component(user_id)}.sqlite3"

    def exists(self, user_id: str) -> bool:
        return self._path(user_id).is_file()

    def _gap_path(self, user_id: str) -> Path:
        return self._path(user_id).with_suffix(".incomplete")

    def _pending_paths(self, user_id: str) -> Iterator[Path]:
        scope = self._gap_path(user_id).stem
        for path in self.path.glob(f"{scope}.pending-*"):
            if re.fullmatch(r"[0-9a-f]{32}", path.name.removeprefix(f"{scope}.pending-")):
                yield path

    def gap_generation(self, user_id: str) -> int | None:
        """Identify a recorded indexing gap without opening the lexical database."""
        generations = []
        for path in (*self._pending_paths(user_id), self._gap_path(user_id)):
            try:
                generations.append(path.lstat().st_mtime_ns)
            except FileNotFoundError:
                continue
        return max(generations, default=None)

    def _sync_directory(self) -> None:
        directory = os.open(self.path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)

    def _publish_marker(self, path: Path) -> bool:
        created = False
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        except FileExistsError:
            pass
        else:
            created = True
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        self._sync_directory()
        return created

    def begin_pending(self, user_id: str) -> Path:
        scope = self._gap_path(user_id).stem
        token = self.path / f"{scope}.pending-{uuid.uuid4().hex}"
        if not self._publish_marker(token):
            raise FileExistsError("lexical journal token already exists")
        return token

    def finish_pending(self, token: Path) -> None:
        token.unlink(missing_ok=True)

    def mark_incomplete(self, user_id: str) -> None:
        self._publish_marker(self._gap_path(user_id))

    def clear_incomplete(self, user_id: str) -> None:
        for token in self._pending_paths(user_id):
            self.finish_pending(token)
        self._gap_path(user_id).unlink(missing_ok=True)
        self._sync_directory()

    def has_record(self, record_id: str, user_id: str, digest: str) -> bool:
        """Whether a matching revision has already produced lexical postings."""
        try:
            with self._lock, self._connect(user_id) as conn:
                row = conn.execute(
                    "SELECT 1 FROM passages WHERE record_id = ? AND digest = ? LIMIT 1",
                    (record_id, digest),
                ).fetchone()
                return row is not None
        except FileNotFoundError:
            return False

    @contextmanager
    def _connect(self, user_id: str, *, create: bool = False) -> Iterator[sqlite3.Connection]:
        path = self._path(user_id)
        try:
            info = path.lstat()
        except FileNotFoundError:
            if not create:
                raise
            # Close the unpublished inode before SQLite can open the file.
            # A separate open/close on an active inode can release another
            # connection's process-owned POSIX SQLite locks.
            fd, temporary = tempfile.mkstemp(prefix=".fidelis-lexical-create-", dir=self.path)
            os.close(fd)
            try:
                os.link(temporary, path)
            except FileExistsError:
                pass
            finally:
                Path(temporary).unlink()
            info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077:
            raise RuntimeError("lexical index requires a private regular file")
        # Use the same format on SQLite versions that predate FTS5
        # contentless deletes. Canonical text never becomes a database value.
        with closing(sqlite3.connect(path.as_uri() + "?mode=rw", uri=True, timeout=2)) as conn:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA secure_delete = ON")
            conn.execute("PRAGMA temp_store = MEMORY")
            if create and conn.execute("PRAGMA user_version").fetchone()[0] == 0:
                conn.executescript(_SCHEMA)
            yield conn

    def replace(
        self, record_id: str, user_id: str, digest: str, text: str,
        spans: Iterable[tuple[int, int]], *, preserve_other_versions: bool = False,
    ) -> None:
        """Replace this record's postings in one transaction."""
        ranges = list(dict.fromkeys(spans))
        if any(not 0 <= start < end <= len(text) for start, end in ranges):
            raise ValueError("lexical passage offsets are outside the canonical text")
        if not ranges and not preserve_other_versions:
            self.remove(record_id, user_id)
            return
        with self._lock, self._connect(user_id, create=True) as conn, conn:
            salt, = conn.execute("SELECT salt FROM key_material").fetchone()
            if preserve_other_versions:
                conn.execute(
                    "DELETE FROM passages WHERE record_id = ? AND digest = ?", (record_id, digest),
                )
            else:
                conn.execute("DELETE FROM passages WHERE record_id = ?", (record_id,))
            for start, end in ranges:
                features = _features(text[start:end], salt)
                if not features:
                    continue
                passage_id = conn.execute(
                    "INSERT INTO passages(record_id, digest, start, end) VALUES (?, ?, ?, ?)",
                    (record_id, digest, start, end),
                ).lastrowid
                conn.executemany(
                    "INSERT INTO postings(feature, passage_id) VALUES (?, ?)",
                    ((feature, passage_id) for feature in features),
                )

    def remove(self, record_id: str, user_id: str, *, retain_digest: str | None = None) -> None:
        try:
            with self._lock, self._connect(user_id) as conn, conn:
                if retain_digest is None:
                    conn.execute("DELETE FROM passages WHERE record_id = ?", (record_id,))
                else:
                    conn.execute(
                        "DELETE FROM passages WHERE record_id = ? AND digest <> ?",
                        (record_id, retain_digest),
                    )
        except FileNotFoundError:
            return

    def reset_namespace(self, user_id: str) -> None:
        """Clear rebuildable postings in the one scope being repaired."""
        try:
            with self._lock, self._connect(user_id) as conn, conn:
                conn.execute("DELETE FROM passages")
        except FileNotFoundError:
            return

    def drop(self) -> None:
        """Remove all namespace files for this canonical index after reset."""
        with self._lock:
            for path in self.path.glob(f"{self.prefix}*"):
                namespace_file = path.name.removeprefix(self.prefix)
                if re.fullmatch(
                    r"[0-9a-f]{32}\.(?:sqlite3(?:-(?:journal|wal|shm))?|incomplete|pending-[0-9a-f]{32})",
                    namespace_file,
                ):
                    path.unlink(missing_ok=True)

    def search(self, query: str, user_id: str, k: int) -> list[tuple[str, str, int, int, float]]:
        """Return the best passage per record version for canonical validation."""
        if k <= 0:
            return []
        try:
            with self._lock, self._connect(user_id) as conn:
                salt, = conn.execute("SELECT salt FROM key_material").fetchone()
                features = _features(query, salt, limit=_MAX_QUERY_FEATURES)
                if not features:
                    return []
                return self._search(conn, features, k)
        except FileNotFoundError:
            return []

    @staticmethod
    def _search(conn, features: dict[bytes, bool], k: int) -> list[tuple[str, str, int, int, float]]:
        remaining = _SEARCH_VM_STEPS // _PROGRESS_INTERVAL

        def progress() -> int:
            nonlocal remaining
            remaining -= 1
            return int(remaining <= 0)

        conn.set_progress_handler(progress, _PROGRESS_INTERVAL)
        placeholders = ", ".join("(?, 1)" if phrase else "(?, 0)" for phrase in features.values())
        try:
            return conn.execute(
                f"""
                WITH query_features(feature, phrase) AS (VALUES {placeholders}),
                frequency AS (
                    SELECT q.feature, q.phrase, COUNT(DISTINCT s.record_id) AS frequency
                    FROM query_features q JOIN postings p USING(feature)
                    JOIN passages s USING(passage_id)
                    GROUP BY q.feature
                ), scored AS (
                    SELECT p.passage_id,
                        SUM((1.0 + f.phrase) / (1.0 + f.frequency)) AS score,
                        SUM(1 - f.phrase) AS terms,
                        MIN(CASE WHEN f.phrase = 0 THEN f.frequency END) AS rarest
                    FROM frequency f JOIN postings p USING(feature)
                    GROUP BY p.passage_id
                ), ranked AS (
                    SELECT p.record_id, p.digest, p.start, p.end, s.score,
                        ROW_NUMBER() OVER (
                            PARTITION BY p.record_id, p.digest
                            ORDER BY s.score DESC, p.start, p.end
                        ) AS parent_rank
                    FROM scored s JOIN passages p USING(passage_id)
                    WHERE s.terms >= 2 OR (s.terms = 1 AND s.rarest = 1)
                )
                SELECT record_id, digest, start, end, score FROM ranked
                WHERE parent_rank = 1 ORDER BY score DESC, record_id, digest LIMIT ?
                """,
                (*features, k),
            ).fetchall()
        except sqlite3.OperationalError as exc:
            if remaining <= 0:
                raise LexicalSearchLimit("lexical query exceeded its work budget") from exc
            raise
