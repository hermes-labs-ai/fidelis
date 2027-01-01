"""Rebuildable Chroma passage vectors tied to unchanged canonical records."""

from __future__ import annotations

import hashlib
import logging
import os
import threading
from collections import Counter
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path

from fidelis.embedding_windows import EmbeddingModelChanged, OllamaWindows, WindowVector, configured_windows
from fidelis.passage_lexical import LexicalPassages, LexicalSearchLimit
from fidelis.relation_envelope import LEGACY_PAYLOAD_FIELD, PAYLOAD_FIELD, _SOURCE_FIELDS

logger = logging.getLogger(__name__)
_MAX_CANDIDATES = 2048
_MAX_QUERY_HITS = 16_384
_QUERY_BATCH = 16
_EXACT_SCAN_LIMIT = 256
_CANONICAL_MODEL = "_fidelis_embedding_model_digest"


def _text_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _collection_prefix(canonical_uuid: str) -> str:
    source_key = hashlib.sha256(canonical_uuid.encode()).hexdigest()[:22]
    return f"fidelis-passages-{source_key}-"


def passage_collection_name(canonical_uuid: str, revision: str) -> str:
    return _collection_prefix(canonical_uuid) + revision[:22]


def lexical_gap_collection_name(canonical_uuid: str, user_id: str) -> str:
    scope = hashlib.sha256(user_id.encode()).hexdigest()[:16]
    return _collection_prefix(canonical_uuid) + f"gap-{scope}"


def _scope(metadata: dict, record_id: str) -> dict:
    return {"$and": [
        {"parent_id": record_id}, {"user_id": metadata["user_id"]},
    ]}


@dataclass
class PassageHit:
    id: str
    score: float
    payload: dict
    matched_spans: list[dict]
    score_source: str = "dense"


@dataclass
class DenseSearch:
    hits: list
    limited: bool = False
    canonical_incompatible: bool = False
    passage_unavailable: bool = False
    canonical_unverified: bool = False


class RecordIDConflict(ValueError):
    """A caller-stable record ID already belongs to different evidence."""


@dataclass
class ExistingRecords:
    """A verified retry where every canonical row had already committed."""

    payloads: dict[str, dict]


_IDENTITY_FIELDS = (
    "data", "user_id", PAYLOAD_FIELD, LEGACY_PAYLOAD_FIELD, *_SOURCE_FIELDS,
    "event_at", "valid_from", "valid_to", "supersedes_json",
)


def record_digest(payload: dict) -> str:
    """Snapshot the declared evidence before a dependency call."""
    from fidelis.budget import _hash

    return _hash({key: payload.get(key) for key in _IDENTITY_FIELDS})


def same_record_payload(current: dict, expected: dict) -> bool:
    """Recognize immutable raw evidence and caller-declared applicability."""
    return all(current.get(key) == expected.get(key) for key in _IDENTITY_FIELDS)


class DenseCoverage:
    def __init__(self, accept, historical_index: str):
        self.accept = accept
        self.historical_index = historical_index
        self.statuses: Counter[str] = Counter()

    def public(self) -> dict:
        statuses = self.statuses
        succeeded = bool(statuses["ok"] or statuses["candidate_budget_exhausted"])
        if "candidate_budget_exhausted" in statuses:
            candidate_status, coverage = "candidate_budget_exhausted", "partial"
        elif "failed" in statuses:
            candidate_status, coverage = "failed", "partial" if succeeded else "failed"
        else:
            candidate_status, coverage = ("ok", "complete") if succeeded else ("not_run", "not_run")
        rerank = next(
            (status for status in ("failed", "partial", "ok") if f"rerank_{status}" in statuses),
            "not_run",
        )
        if coverage == "complete" and (
            rerank in {"failed", "partial"} or statuses["canonical_embedding_incompatible"]
            or (statuses["canonical_embedding_unverified"]
                and self.historical_index != "complete_proven_at_backfill")
            or statuses["passage_unavailable"]
            or statuses["sparse_budget_exhausted"] or statuses["sparse_failed"]
            or statuses["sparse_incomplete"]
        ):
            coverage = "partial"
        historical = self.historical_index
        aggregate = (
            "partial" if coverage == "complete" and historical in {"legacy_unverified", "partial"}
            else coverage
        )
        return {
            "query_coverage": coverage, "candidate_search": candidate_status,
            "aggregate_coverage": aggregate, "rerank": rerank, "historical_index": historical,
            "failed_probes": statuses["failed"],
            "passage_search": (
                "unavailable" if statuses["passage_unavailable"] else
                "available" if statuses["passage_available"] else "not_run"
            ),
            "canonical_embedding": (
                "incompatible" if statuses["canonical_embedding_incompatible"] else
                "unverified" if statuses["canonical_embedding_unverified"] else "available"
            ),
            "sparse_search": next(
                (status for status in ("failed", "incomplete", "budget_exhausted", "ok")
                 if statuses[f"sparse_{status}"]), "not_run",
            ),
        }


_coverage: ContextVar[DenseCoverage | None] = ContextVar("fidelis_dense_coverage", default=None)


@contextmanager
def dense_coverage(accept=None, *, historical_index=None):
    parent = _coverage.get()
    outcome = DenseCoverage(
        accept if accept is not None or parent is None else parent.accept,
        historical_index or (parent.historical_index if parent else "legacy_unverified"),
    )
    token = _coverage.set(outcome)
    try:
        yield outcome
    finally:
        _coverage.reset(token)
        if parent is not None:
            parent.statuses.update(outcome.statuses)


def note_dense_status(status: str) -> None:
    coverage = _coverage.get()
    if coverage is not None:
        coverage.statuses[status] += 1


def dense_payload_allowed(payload: dict) -> bool:
    coverage = _coverage.get()
    return coverage is None or coverage.accept is None or coverage.accept(payload)


class PassageIndex:
    """Store offsets and vectors in a sibling collection, never raw text."""

    def __init__(self, vector_store, windows: OllamaWindows):
        self.vector_store = vector_store
        self.windows = windows
        self._lock = threading.RLock()
        # A deleted and re-created canonical collection cannot inherit old hits.
        source_id = str(getattr(vector_store.collection, "id", vector_store.collection.name))
        self.source_id = source_id
        storage_settings = vector_store.client.get_settings()
        self.lexical = (
            LexicalPassages(Path(storage_settings.persist_directory).resolve(), source_id)
            if storage_settings.is_persistent and hasattr(os, "O_NOFOLLOW") else None
        )
        self._lexical_gaps: set[str] = set()
        self.collection_prefix = _collection_prefix(source_id)
        self.collection_name = passage_collection_name(source_id, windows.revision)
        metadata = vector_store.collection.metadata or {}
        configuration = getattr(vector_store.collection, "configuration", None) or {}
        settings = configuration.get("hnsw") or configuration.get("spann") or {}
        self.metric = settings.get("space") or metadata.get("hnsw:space") or "l2"
        self.collection = None
        self._has_passages = self._has_shadows = False
        try:
            self._open_collection()
        except Exception as exc:
            logger.warning("Fidelis passage index unavailable (%s)", type(exc).__name__)

    def _open_collection(self):
        if self.collection is None:
            collection = self.vector_store.client.get_or_create_collection(
                name=self.collection_name, embedding_function=None,
                metadata={"hnsw:space": self.metric},
            )
            # The server and offline backfill each hold an exclusive store_lease
            # for their lifetime. Only this writer can add passages until reopen.
            self._has_passages = collection.count() > 0
            self._has_shadows = self._has_passages and bool(collection.get(
                where={"shadow_canonical": True}, limit=1, include=[],
            )["ids"])
            self.collection = collection
        return self.collection

    def _stage(self, record_id: str, payload: dict, windows, *, shadow_canonical=False) -> None:
        digest = _text_digest(payload["data"])
        namespace = payload["user_id"]
        identity = f"{namespace}\0{record_id}\0{digest}"
        unique = {}
        for window in windows:
            unique.setdefault(tuple(window.vector), window)
        distinct = list(unique.values())
        self._open_collection().upsert(
            ids=[
                hashlib.sha256(f"{identity}\0{window.start}\0{window.end}".encode()).hexdigest()
                for window in distinct
            ],
            embeddings=[window.vector for window in distinct],
            metadatas=[
                {
                    "user_id": namespace, "parent_id": record_id, "sha256": digest,
                    "start": window.start, "end": window.end, "window_count": len(distinct),
                    "source_windows": len(windows),
                    "shadow_canonical": shadow_canonical and position == 0,
                }
                for position, window in enumerate(distinct)
            ],
        )
        self._has_passages = True
        self._has_shadows |= shadow_canonical

    def begin_lexical_maintenance(self, users) -> dict[str, Path]:
        if self.lexical is None:
            return {}
        pending = {}
        try:
            for user_id in dict.fromkeys(user for user in users if user):
                try:
                    pending[user_id] = self.lexical.begin_pending(user_id)
                except OSError as exc:
                    # The lexical database and its filesystem journal are
                    # optional. Persist conservative scope state in the
                    # existing Chroma backend if the journal is unavailable.
                    name = lexical_gap_collection_name(self.source_id, user_id)
                    self.vector_store.client.get_or_create_collection(name=name, embedding_function=None)
                    logger.warning("Fidelis lexical journal unavailable (%s)", type(exc).__name__)
        except Exception:
            self.finish_lexical_maintenance(pending, dict.fromkeys(pending, True))
            raise
        return pending

    def finish_lexical_maintenance(self, pending: dict[str, Path], completed: dict[str, bool]) -> None:
        if self.lexical is None:
            return
        for user_id, token in pending.items():
            if not completed.get(user_id):
                continue
            try:
                self.lexical.finish_pending(token)
            except OSError as exc:
                logger.warning("Fidelis could not settle a lexical journal entry (%s)", type(exc).__name__)

    def _record_lexical_gap(self, user_id: str, operation: str, exc: Exception) -> bool:
        self._lexical_gaps.add(user_id)
        logger.warning("Fidelis lexical %s failed (%s)", operation, type(exc).__name__)
        if self.lexical is not None:
            try:
                self.lexical.mark_incomplete(user_id)
            except OSError as marker_error:
                logger.warning("Fidelis could not persist a lexical gap (%s)", type(marker_error).__name__)
            else:
                return True
        return False

    def _stage_lexical(self, record_id: str, payload: dict, windows, *, required=False) -> bool:
        user_id = payload.get("user_id")
        if self.lexical is None or not user_id:
            return True
        try:
            self.lexical.replace(
                record_id, user_id, _text_digest(payload["data"]), payload["data"],
                [(window.start, window.end) for window in windows if window.end > window.start],
            )
        except Exception as exc:
            accounted_for = self._record_lexical_gap(user_id, "write", exc)
            if required:
                raise
            return accounted_for
        return True

    def _remove_lexical(self, record_id: str, payload: dict) -> bool:
        user_id = payload.get("user_id")
        if self.lexical is None or not user_id:
            return True
        try:
            self.lexical.remove(record_id, user_id)
        except Exception as exc:
            return self._record_lexical_gap(user_id, "cleanup", exc)
        return True

    def _remove(
        self, record_id: str, payload: dict, *,
        retain_digest: str | None = None, current_revision_only: bool = False,
    ) -> None:
        if not payload.get("user_id"):
            return
        where = _scope(payload, record_id)
        for item in self.vector_store.client.list_collections():
            name = item if isinstance(item, str) else item.name
            if not name.startswith(self.collection_prefix):
                continue
            if name.startswith(self.collection_prefix + "gap-"):
                continue
            if current_revision_only and name != self.collection_name:
                continue
            if name == self.collection_name and retain_digest:
                filters = where["$and"] + [{"sha256": {"$ne": retain_digest}}]
            else:
                filters = where["$and"]
            col = self.vector_store.client.get_collection(name=name, embedding_function=None)
            col.delete(where={"$and": filters})

    def window_count(self, record_id: str, payload: dict) -> int | None:
        text = payload.get("data")
        if not isinstance(text, str) or not payload.get("user_id"):
            return None
        filters = _scope(payload, record_id)["$and"] + [{"sha256": _text_digest(text)}]
        rows = self._open_collection().get(where={"$and": filters}, include=["metadatas"])
        metadata = rows["metadatas"] or []
        if metadata and all(row.get("window_count") == len(metadata) for row in metadata):
            return metadata[0].get("source_windows", len(metadata))
        return None

    def index_legacy(self, record_id: str, payload: dict, *, materialize_short: bool = False) -> int:
        """Check strict coverage and stage any new vectors for an unchanged row."""
        text = payload.get("data")
        if not isinstance(text, str) or not text or not payload.get("user_id"):
            return 0
        existing = self.window_count(record_id, payload)
        if existing is not None:
            if self.lexical is None:
                return existing
            try:
                if self.lexical.has_record(record_id, payload["user_id"], _text_digest(text)):
                    return existing
            except Exception as exc:
                self._record_lexical_gap(payload["user_id"], "inspection", exc)
        windows = self.windows.embed_many([text])[0]
        with self._lock:
            rows = self.vector_store.collection.get(
                ids=[record_id], where={"user_id": payload["user_id"]},
                include=["metadatas", "embeddings"],
            )
            metadata = rows["metadatas"] or []
            if not metadata or metadata[0].get("data") != text:
                return 0
            old_vector = rows["embeddings"][0]
            attributed = metadata[0].get(_CANONICAL_MODEL) == self.windows.model_digest
            # Re-embedding cannot prove the origin of a preexisting vector,
            # even if its values agree. Keep its verified sibling instead.
            different_vector = len(old_vector) != len(windows[0].vector) or any(
                abs(float(a) - b) > 1e-5 for a, b in zip(old_vector, windows[0].vector)
            )
            if existing is None and (not attributed or materialize_short or len(windows) > 1 or different_vector):
                # Long records commonly have an older, differently split
                # head even in the same space. Once reindexed, the strict
                # passage positions become the authority for that ranking.
                self._stage(record_id, payload, windows, shadow_canonical=different_vector)
            self._stage_lexical(record_id, payload, windows, required=True)
        return len(windows)

    def _canonical_scope(self, user_id: str) -> dict:
        return {"$and": [{"user_id": user_id}, {_CANONICAL_MODEL: self.windows.model_digest}]}

    def _canonical_unverified(self, collection, user_id: str) -> bool:
        scope = {
            "$and": [{"user_id": user_id}, {_CANONICAL_MODEL: {"$ne": self.windows.model_digest}}],
        }
        if collection.get(where=scope, limit=1, include=[])["ids"]:
            return True

        import chromadb

        if not chromadb.__version__.startswith("0."):
            return False
        # Older Chroma can omit missing metadata from inequality filters.
        # Prove attribution for a bounded scope using the ranking filter.
        scoped = collection.get(
            where={"user_id": user_id}, limit=_EXACT_SCAN_LIMIT + 1, include=[],
        )["ids"]
        if len(scoped) > _EXACT_SCAN_LIMIT:
            return True
        if not scoped:
            return False
        verified = collection.get(ids=scoped, where=self._canonical_scope(user_id), include=[])["ids"]
        return len(verified) != len(scoped)

    def _query(self, collection, vectors, user_id: str, fetch: int, *, passages: bool):
        where = {"user_id": user_id} if passages else self._canonical_scope(user_id)
        for start in range(0, len(vectors), _QUERY_BATCH):
            yield collection.query(
                query_embeddings=vectors[start:start + _QUERY_BATCH],
                where=where, n_results=fetch,
                include=["distances", "metadatas"] if passages else ["distances"],
            )

    def _exact_passages(self, vectors, user_id):
        """Small scoped collections can bypass approximate graph admission."""
        rows = self.collection.get(
            where={"user_id": user_id}, limit=_EXACT_SCAN_LIMIT + 1,
            include=["metadatas", "embeddings"],
        )
        if len(rows["ids"]) > _EXACT_SCAN_LIMIT:
            return None
        if not rows["ids"]:
            return []
        return list(zip(self._exact_distances(vectors, rows["embeddings"]), rows["metadatas"]))

    def _exact_canonical(self, vectors, user_id):
        """Recover an underfilled ANN result only when the namespace fits."""
        collection = self.vector_store.collection
        scope = self._canonical_scope(user_id)
        ids = collection.get(where=scope, limit=_EXACT_SCAN_LIMIT + 1, include=[])["ids"]
        if len(ids) > _EXACT_SCAN_LIMIT:
            return None
        if not ids:
            return {}
        rows = collection.get(ids=ids, where=scope, include=["embeddings"])
        if not rows["ids"]:
            return {}
        return dict(zip(rows["ids"], self._exact_distances(vectors, rows["embeddings"])))

    def _exact_distances(self, vectors, embeddings) -> list[float]:
        import numpy as np

        docs = np.asarray(embeddings, dtype=float)
        minima = np.full(len(docs), np.inf)
        if self.metric == "cosine":
            doc_norms = np.linalg.norm(docs, axis=1)[None, :]
        elif self.metric != "ip":
            doc_squares = np.square(docs).sum(axis=1)[None, :]
        for start in range(0, len(vectors), _QUERY_BATCH):
            queries = np.asarray(vectors[start:start + _QUERY_BATCH], dtype=float)
            dot = queries @ docs.T
            if self.metric == "cosine":
                norms = np.linalg.norm(queries, axis=1)[:, None] * doc_norms
                distances = 1.0 - dot / np.maximum(norms, 1e-30)
            elif self.metric == "ip":
                distances = 1.0 - dot
            else:
                distances = np.square(queries).sum(axis=1)[:, None] + doc_squares - 2 * dot
            np.minimum(minima, distances.min(axis=0), out=minima)
        return minima.tolist()

    def _canonical_payloads(self, ids: set[str], user_id: str, cache: dict) -> None:
        missing = sorted(ids - cache.keys())
        for start in range(0, len(missing), _MAX_CANDIDATES):
            batch = missing[start:start + _MAX_CANDIDATES]
            rows = self.vector_store.collection.get(
                ids=batch, where={"user_id": user_id}, include=["metadatas"],
            )
            cache.update(dict.fromkeys(batch))
            cache.update(zip(rows["ids"], rows["metadatas"] or []))

    def _shadowed(self, ids, user_id, cache, digests, verdicts) -> None:
        if not self._has_shadows:
            return
        missing = sorted(ids - verdicts.keys())
        for start in range(0, len(missing), _MAX_CANDIDATES):
            batch = missing[start:start + _MAX_CANDIDATES]
            rows = self.collection.get(
                where={"$and": [
                    {"user_id": user_id}, {"shadow_canonical": True}, {"parent_id": {"$in": batch}},
                ]},
                include=["metadatas"],
            )
            verdicts.update(dict.fromkeys(batch, False))
            for row in rows["metadatas"] or []:
                record_id = row["parent_id"]
                payload = cache.get(record_id)
                if payload and payload.get("data"):
                    if record_id not in digests:
                        digests[record_id] = _text_digest(payload["data"])
                    verdicts[record_id] |= digests[record_id] == row["sha256"]

    def _sparse(self, query: str, user_id: str, top_k: int):
        if self.lexical is None or not query:
            return []
        try:
            if not self.lexical.exists(user_id):
                return []
            fetch = min(max(top_k * 4, 20), _MAX_CANDIDATES)
            rows = self.lexical.search(query, user_id, fetch)
        except LexicalSearchLimit:
            note_dense_status("sparse_budget_exhausted")
            return []
        except Exception:
            note_dense_status("sparse_failed")
            return []
        note_dense_status("sparse_budget_exhausted" if len(rows) == fetch else "sparse_ok")
        return [row for row in rows if row[4] >= 0.45]

    def _note_sparse_gap(self, user_id: str) -> None:
        if self.lexical is None:
            return
        try:
            native_gap = lexical_gap_collection_name(self.source_id, user_id)
            if (
                user_id in self._lexical_gaps
                or self.lexical.gap_generation(user_id) is not None
                or any(
                    (item if isinstance(item, str) else item.name) == native_gap
                    for item in self.vector_store.client.list_collections()
                )
            ):
                note_dense_status("sparse_incomplete")
        except Exception:
            note_dense_status("sparse_failed")

    def search(self, vectors, user_id: str, top_k: int, accept=None, *, query="") -> DenseSearch:
        if top_k <= 0:
            return DenseSearch([])
        fetch_limit = min(_MAX_CANDIDATES, max(1, _MAX_QUERY_HITS // len(vectors)))
        fetch = min(top_k, fetch_limit)
        cache: dict[str, dict | None] = {}
        digests: dict[str, str] = {}
        decisions: dict[str, bool] = {}
        shadows: dict[str, bool] = {}
        incompatible = False
        canonical = self.vector_store.collection
        canonical_unverified = self._canonical_unverified(canonical, user_id)
        canonical_scope_checked = False
        exact_direct = None
        exact = None
        passage_count = 0
        passage_unavailable = False
        try:
            collection = self._open_collection()
            if self._has_passages:
                passage_count = collection.count()
                if 0 < passage_count <= _EXACT_SCAN_LIMIT:
                    exact = self._exact_passages(vectors, user_id)
        except Exception:
            passage_unavailable = True
            passage_count = 0
        approximate_underfill = False
        self._note_sparse_gap(user_id)
        sparse = self._sparse(query, user_id, top_k)
        while True:
            direct = {}
            spans = []
            alternatives = {}
            frontier = float("inf")
            if exact_direct is not None:
                direct = exact_direct
            elif not incompatible:
                direct_underfilled = False
                try:
                    for batch in self._query(canonical, vectors, user_id, fetch, passages=False):
                        for ids, distances in zip(batch["ids"], batch["distances"]):
                            if len(ids) >= fetch:
                                frontier = min(frontier, distances[-1])
                            else:
                                direct_underfilled = True
                            for record_id, distance in zip(ids, distances):
                                direct[record_id] = min(distance, direct.get(record_id, distance))
                except Exception as exc:
                    incompatible = (
                        type(exc).__module__.startswith("chromadb.")
                        and "embedding" in str(exc).lower()
                        and "dimension" in str(exc).lower()
                    )
                    if not incompatible:
                        raise
                    frontier = float("inf")
                    direct.clear()
                if direct_underfilled and not incompatible:
                    if not canonical_scope_checked:
                        exact_direct = self._exact_canonical(vectors, user_id)
                        canonical_scope_checked = True
                    if exact_direct is not None:
                        # An exact read has no unseen canonical frontier.
                        direct = exact_direct
                        frontier = float("inf")
                    else:
                        approximate_underfill = True
            if exact is not None:
                spans.extend(exact)
            elif passage_count:
                underfilled = False
                canonical_frontier = frontier
                try:
                    for batch in self._query(self.collection, vectors, user_id, fetch, passages=True):
                        for ids, distances, metadata in zip(
                            batch["ids"], batch["distances"], batch["metadatas"],
                        ):
                            if len(ids) >= fetch:
                                frontier = min(frontier, distances[-1])
                            elif len(ids) < min(fetch, passage_count):
                                underfilled = True
                            spans.extend(zip(distances, metadata))
                    if underfilled:
                        exact = self._exact_passages(vectors, user_id)
                        if exact is not None:
                            # Recompute the frontier without the ANN passages.
                            continue
                        approximate_underfill = True
                except Exception:
                    passage_unavailable = True
                    passage_count = 0
                    spans.clear()
                    shadows.clear()
                    frontier = canonical_frontier
            parent_ids = set(direct) | {row["parent_id"] for _, row in spans} | {
                row[0] for row in sparse
            }
            self._canonical_payloads(parent_ids, user_id, cache)
            if not passage_unavailable:
                try:
                    self._shadowed(set(direct), user_id, cache, digests, shadows)
                except Exception:
                    passage_unavailable = True
                    shadows.clear()
            for record_id in parent_ids - decisions.keys():
                payload = cache.get(record_id)
                decisions[record_id] = bool(
                    payload and payload.get("user_id") == user_id and payload.get("data")
                    and (accept is None or accept(payload))
                )

            ranked = {
                record_id: (distance, None) for record_id, distance in direct.items()
                if decisions[record_id] and not shadows.get(record_id)
            }
            for distance, row in spans:
                record_id = row["parent_id"]
                if not decisions[record_id] or row["user_id"] != user_id:
                    continue
                text = cache[record_id]["data"]
                if record_id not in digests:
                    digests[record_id] = _text_digest(text)
                start, end = row["start"], row["end"]
                if digests[record_id] != row["sha256"] or not 0 <= start < end <= len(text):
                    continue
                span_distances = alternatives.setdefault(record_id, {})
                span_distances[start, end] = min(distance, span_distances.get((start, end), distance))
                current = ranked.get(record_id)
                if current is None or distance <= current[0] + 1e-6:
                    ranked[record_id] = (
                        min(distance, current[0]) if current else distance,
                        {"start": start, "end": end, "text": text[start:end]},
                    )

            lexical_matches = {}
            for record_id, digest, start, end, specificity in sparse:
                if not decisions[record_id]:
                    continue
                text = cache[record_id]["data"]
                if record_id not in digests:
                    digests[record_id] = _text_digest(text)
                if digest != digests[record_id] or not 0 <= start < end <= len(text):
                    continue
                lexical_matches.setdefault(record_id, (
                    specificity,
                    {"start": start, "end": end, "text": text[start:end], "source": "lexical"},
                ))

            # Each Chroma run is distance-ordered, but distinct-parent and
            # visibility filters can leave fewer usable rows than requested.
            ordered = sorted(ranked.items(), key=lambda item: (item[1][0], item[0]))
            enough = len(ordered) >= top_k and ordered[top_k - 1][1][0] <= frontier
            exhausted = frontier == float("inf")
            if enough or exhausted or fetch >= fetch_limit:
                break
            fetch = min(fetch_limit, fetch * 2)

        dense_ranks = {record_id: n for n, (record_id, _) in enumerate(ordered, 1)}
        sparse_ranks = {record_id: n for n, record_id in enumerate(lexical_matches, 1)}
        candidates = dense_ranks.keys() | sparse_ranks.keys()

        def fusion_key(record_id):
            dense_rank = dense_ranks.get(record_id, float("inf"))
            sparse_rank = sparse_ranks.get(record_id, float("inf"))
            return (-(1 / (20 + dense_rank) + 1 / (20 + sparse_rank)), dense_rank, record_id)

        hits = []
        for record_id in sorted(candidates, key=fusion_key)[:top_k]:
            distance, span = ranked.get(record_id, (None, None))
            lexical_score, lexical_span = lexical_matches.get(record_id, (0, None))
            evidence = lexical_span or span
            matched = [evidence] if evidence else []
            possible = alternatives.get(record_id, {})
            for start, end in sorted(possible, key=lambda positions: (possible[positions], positions)):
                if evidence is None or start >= evidence["end"] or end <= evidence["start"]:
                    matched.append({"start": start, "end": end, "text": cache[record_id]["data"][start:end]})
                    break
            if distance is not None:
                score = 1.0 / (1.0 + max(distance, 0.0))
                source = "dense"
            else:
                score = lexical_score / (1.0 + lexical_score)
                source = "lexical"
            hits.append(PassageHit(record_id, score, cache[record_id], matched, source))
        return DenseSearch(
            hits, approximate_underfill or not (enough or exhausted),
            incompatible, passage_unavailable, canonical_unverified,
        )


class PassageVectorStore:
    """Maintain the derived index for both direct writes and mem0 mutations."""

    def __init__(self, vector_store, passage_index: PassageIndex):
        self._store = vector_store
        self.passage_index = passage_index
        self._lock = passage_index._lock

    def __getattr__(self, name):
        return getattr(self._store, name)

    def get(self, vector_id):
        try:
            return self._store.get(vector_id)
        except IndexError:
            # Some Mem0 2.x versions index the first Chroma row on misses.
            if not self._store.collection.get(ids=[vector_id], include=[])["ids"]:
                return None
            raise

    def _verified_vector(self, vector) -> bool:
        return (isinstance(vector, WindowVector)
                and vector.model_digest == self.passage_index.windows.model_digest)

    def prepare_insert(self, vector, payload):
        payload = dict(payload)
        payload.pop(_CANONICAL_MODEL, None)
        if isinstance(vector, WindowVector):
            if not self._verified_vector(vector):
                raise EmbeddingModelChanged("embedding provenance differs from the active model")
            payload[_CANONICAL_MODEL] = vector.model_digest
        return payload

    def prepare_update(self, original, vector, payload):
        updated = {**original, **(payload or {})}
        changed = any(updated.get(key) != original.get(key) for key in ("user_id", "data"))
        if changed and not isinstance(vector, WindowVector) and isinstance(updated.get("data"), str):
            vector = self.passage_index.windows.embed(updated["data"])
        if payload is not None or vector is not None:
            payload = self.prepare_insert(vector, payload or {})
            if vector is not None and _CANONICAL_MODEL not in payload:
                # Chroma metadata updates merge with the previous values.
                payload[_CANONICAL_MODEL] = ""
        return vector, payload

    def search(self, query, vectors, top_k=5, filters=None):
        # Mem0 also searches before inferred writes. Apply the same guard so
        # a foreign vector cannot propose mutations against unrelated records.
        if isinstance(vectors, WindowVector):
            vectors = [vectors]
        if not isinstance(vectors, (list, tuple)) or not vectors or not all(
            self._verified_vector(vector) for vector in vectors
        ):
            raise EmbeddingModelChanged("query embedding provenance differs from the active model")
        filters = filters or {}
        user_id = filters.get("user_id")
        if user_id and user_id != "*" and all(
            key in {"user_id", "agent_id", "run_id"} and isinstance(value, str)
            for key, value in filters.items()
        ):
            from mem0.vector_stores.chroma import OutputData

            def accept(payload):
                return all(value == "*" or payload.get(key) == value for key, value in filters.items())

            windows = [window.vector for vector in vectors for window in vector.windows]
            matches = self.passage_index.search(windows, user_id, top_k, accept)
            return [OutputData(id=hit.id, score=hit.score, payload=hit.payload) for hit in matches.hits]

        # Preserve Mem0's handling of filters outside the service's namespace
        # contract while enforcing verified provenance for canonical ranking.
        filters = {**filters, _CANONICAL_MODEL: self.passage_index.windows.model_digest}
        return self._store.search(query=query, vectors=vectors, top_k=top_k, filters=filters)

    def insert(self, vectors, payloads=None, ids=None):
        with self._lock:
            if payloads is None or ids is None or not ids:
                return self._store.insert(vectors=vectors, payloads=payloads, ids=ids)
            previous = self._store.collection.get(ids=ids, include=["metadatas"])
            persisted = dict(zip(previous["ids"], previous["metadatas"] or []))
            for record_id, payload in zip(ids, payloads):
                if record_id in persisted and not same_record_payload(persisted[record_id], payload):
                    raise RecordIDConflict("memory id is already used by different evidence")
            payloads = [self.prepare_insert(vector, payload) for vector, payload in zip(vectors, payloads)]
            new = [
                (record_id, payload, list(vector) if isinstance(vector, WindowVector) else vector)
                for record_id, payload, vector in zip(ids, payloads, vectors)
                if record_id not in persisted
            ]
            pending = {}
            try:
                for record_id, payload, vector in zip(ids, payloads, vectors):
                    if isinstance(vector, WindowVector) and (len(vector.windows) > 1 or record_id in persisted):
                        # A verified stable-ID retry can have old model
                        # vectors. Use the active revision without rewriting
                        # the canonical payload or its original embedding.
                        self.passage_index._stage(
                            record_id, payload, vector.windows, shadow_canonical=record_id in persisted,
                        )
                if new:
                    pending = self.passage_index.begin_lexical_maintenance(
                        payload.get("user_id")
                        for record_id, payload, vector in zip(ids, payloads, vectors)
                        if record_id not in persisted and isinstance(vector, WindowVector)
                    )
                    new_ids, new_payloads, new_vectors = map(list, zip(*new))
                    result = self._store.insert(vectors=new_vectors, payloads=new_payloads, ids=new_ids)
                else:
                    result = ExistingRecords(persisted)
            except Exception:
                # Chroma can reject a whole write (e.g. after a model dimension
                # change). Do not retain derivatives for an uncommitted parent.
                aborted = dict.fromkeys(pending, True)
                for record_id, payload, _ in new:
                    user_id = payload.get("user_id")
                    try:
                        if self.get(record_id) is None:
                            self._clean(record_id, payload)
                        else:
                            aborted[user_id] = False
                    except Exception:
                        aborted[user_id] = False
                        logger.warning("Fidelis passage rollback could not verify a parent")
                self.passage_index.finish_lexical_maintenance(pending, aborted)
                raise
            completed = dict.fromkeys(pending, True)
            for record_id, payload, vector in zip(ids, payloads, vectors):
                if isinstance(vector, WindowVector):
                    if not self.passage_index._stage_lexical(record_id, payload, vector.windows):
                        completed[payload.get("user_id")] = False
            self.passage_index.finish_lexical_maintenance(pending, completed)
            return result

    def update(self, vector_id, vector=None, payload=None):
        with self._lock:
            old = self.get(vector_id)
            original = getattr(old, "payload", None) or {}
            vector, payload = self.prepare_update(original, vector, payload)
            updated = {**original, **(payload or {})}
            same_owner = updated.get("user_id") == original.get("user_id")
            changed = not same_owner or updated.get("data") != original.get("data")
            retain = None
            pending = {}
            try:
                if isinstance(vector, WindowVector):
                    if len(vector.windows) > 1:
                        self.passage_index._stage(vector_id, updated, vector.windows)
                    retain = _text_digest(updated["data"])
                if changed:
                    pending = self.passage_index.begin_lexical_maintenance(
                        (original.get("user_id"), updated.get("user_id")),
                    )
                result = self._store.update(
                    vector_id, vector=list(vector) if isinstance(vector, WindowVector) else vector,
                    payload=payload,
                )
            except Exception:
                if changed and self._rollback_update(vector_id, original, updated, same_owner):
                    self.passage_index.finish_lexical_maintenance(pending, dict.fromkeys(pending, True))
                raise
            completed = dict.fromkeys(pending, True)
            if isinstance(vector, WindowVector):
                if not self.passage_index._stage_lexical(vector_id, updated, vector.windows):
                    completed[updated.get("user_id")] = False
            if changed:
                self._clean(vector_id, original, retain if same_owner else None)
                if not same_owner:
                    if not self.passage_index._remove_lexical(vector_id, original):
                        completed[original.get("user_id")] = False
            self.passage_index.finish_lexical_maintenance(pending, completed)
            return result

    def _rollback_update(self, record_id, original, updated, same_owner):
        try:
            current = getattr(self.get(record_id), "payload", None) or {}
            original_text = original.get("data")
            if current.get("data") == original_text and current.get("user_id") == original.get("user_id"):
                retain = _text_digest(original_text) if same_owner and isinstance(original_text, str) else None
                self._clean(record_id, updated, retain, current_revision_only=True)
                return True
        except Exception:
            logger.warning("Fidelis passage rollback could not verify a parent")
        return False

    def _clean(self, vector_id, payload, retain=None, *, current_revision_only=False):
        try:
            self.passage_index._remove(
                vector_id, payload, retain_digest=retain,
                current_revision_only=current_revision_only,
            )
        except Exception:
            # The canonical mutation already landed. Hash/ownership checks
            # suppress the stale passages even when cleanup fails.
            logger.warning("Fidelis passage cleanup failed", exc_info=True)

    def delete(self, vector_id):
        with self._lock:
            old = self.get(vector_id)
            payload = getattr(old, "payload", None) or {}
            user_id = payload.get("user_id")
            pending = self.passage_index.begin_lexical_maintenance((user_id,))
            self._store.delete(vector_id)
            self._clean(vector_id, payload)
            completed = self.passage_index._remove_lexical(vector_id, payload)
            self.passage_index.finish_lexical_maintenance(pending, {user_id: completed})

    def delete_col(self):
        with self._lock:
            result = self._store.delete_col()
            self._delete_passage_collections()
            return result

    def _delete_passage_collections(self):
        client = self._store.client
        for item in client.list_collections():
            name = item if isinstance(item, str) else item.name
            if name.startswith(self.passage_index.collection_prefix):
                client.delete_collection(name)
        if self.passage_index.lexical is not None:
            try:
                self.passage_index.lexical.drop()
            except Exception as exc:
                logger.warning("Fidelis lexical reset cleanup failed (%s)", type(exc).__name__)

    def reset(self):
        with self._lock:
            result = self._store.reset()
            self._delete_passage_collections()
            self.passage_index = PassageIndex(self._store, self.passage_index.windows)
            self.passage_index._lock = self._lock
            return result


def configure_passage_index(memory) -> PassageIndex | None:
    windows = configured_windows(memory)
    if windows is None:
        return None
    index = PassageIndex(memory.vector_store, windows)
    memory.vector_store = PassageVectorStore(memory.vector_store, index)
    return index


def passage_index(memory) -> PassageIndex | None:
    store = getattr(memory, "vector_store", None)
    return store.passage_index if isinstance(store, PassageVectorStore) else None


def dense_search(
    memory, query: str, user_id: str, top_k: int, *, accept: Callable[[dict], bool] | None = None,
) -> DenseSearch:
    coverage = _coverage.get()
    if accept is None and coverage is not None:
        accept = coverage.accept
    try:
        vector = memory.embedding_model.embed(query, memory_action="search")
        index = passage_index(memory)
        if index is not None:
            if not isinstance(vector, WindowVector) or vector.model_digest != index.windows.model_digest:
                raise EmbeddingModelChanged("query embedding provenance differs from the active model")
            result = index.search(
                [window.vector for window in vector.windows], user_id, top_k, accept, query=query,
            )
            note_dense_status("passage_unavailable" if result.passage_unavailable else "passage_available")
        else:
            result = DenseSearch(memory.vector_store.search(
                query=query, vectors=[vector], top_k=top_k, filters={"user_id": user_id},
            ))
    except Exception:
        note_dense_status("failed")
        raise
    note_dense_status("candidate_budget_exhausted" if result.limited else "ok")
    if result.canonical_incompatible:
        note_dense_status("canonical_embedding_incompatible")
    elif result.canonical_unverified:
        note_dense_status("canonical_embedding_unverified")
    return result


def matched_fields(hit) -> dict:
    spans = getattr(hit, "matched_spans", None)
    fields = {"matched_spans": spans} if isinstance(spans, list) and spans else {}
    if getattr(hit, "score_source", None) == "lexical":
        fields["score_source"] = "lexical"
    return fields


def matched_text(candidate: dict) -> str:
    """Evidence to rerank; the outward-facing record keeps its full text."""
    spans = candidate.get("matched_spans") or []
    return spans[0]["text"] if spans else candidate.get("text") or ""
