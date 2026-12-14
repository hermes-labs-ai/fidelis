"""
recall_hybrid — BM25 + dense + RRF retrieval with optional tiered LLM escalation.

Default tier is ``zero_llm``: local BM25 + dense + RRF retrieval with no
retrieval LLM. The LLM tiers (``filter`` and ``flagship``) are experimental
and opt-in. Their historical flagship benchmark claim is retired because
documented harness defects prevent it from serving as current product
evidence.

Adaptation to production data shape
-----------------------------------
The benchmark operated over LongMemEval sessions (multi-turn dialogs with
turn-level chunking and session-date metadata). Production cogito stores
atomic memory texts — there are no session boundaries, no turns, no
haystack_dates. The components that port cleanly:

  1. BM25 + nomic dense + Reciprocal Rank Fusion over candidates.
  2. ``search_query:`` / ``search_document:`` prefix wrapping for nomic-embed-text.
  3. Regex query classifier → 2-way router (``skip`` / ``llm`` / default).
  4. Two-tier LLM escalation: cheap filter → flagship rerank on uncertainty.

Components that do NOT port (and are omitted):

  * Turn-level chunking (memories are already atomic units).
  * Session-date temporal scaffold (no session grouping in the store).
  * hardset qid list (LongMemEval-specific).

Tiers (opt-in, graceful degradation)
------------------------------------
* ``tier="zero_llm"`` — BM25+dense+RRF only. No LLM calls.
* ``tier="filter"``   — Above + cheap filter LLM (integer pointers, existing path).
* ``tier="flagship"`` — Above + flagship rerank on low-confidence cases.

If the flagship endpoint / API key is missing, the function transparently
falls back to the filter tier. If the filter endpoint is missing, it falls
back to zero_llm. Nothing crashes when keys are absent.

See :func:`recall_hybrid` for the public entry point.
"""

from __future__ import annotations

import json as _json
import os
import urllib.error
import urllib.request
from typing import Any, Callable

from fidelis.embedding_windows import (
    EmbeddingWindowLimit,
    OllamaWindows,
    Window,
    _initial_spans,
    configured_windows,
)
from fidelis.passage_index import dense_payload_allowed, matched_text, note_dense_status
from fidelis.recall import (
    _FILTER_PROMPT_BYTES,
    _FilterContext,
    _bounded_filter_context,
    _merge_filter_results,
)
from fidelis.recall_b import (
    _build_subqueries,
    _candidate_key,
    _cosine_sim,
    _pool_search,
    MAX_SUBQUERIES,
)
from fidelis.relation_envelope import (
    declared_pair_roles,
    validated_envelope_for_candidate,
)

# ---------------------------------------------------------------------------
# Constants (mirrored from longmemeval_combined_pipeline_flagship.py)
# ---------------------------------------------------------------------------
_RRF_K = 60
_RRF_DEPTH = 20
_POOL_OVERSAMPLE = 3
_MAX_OVERSAMPLED_POOL = 100
# Larger explicitly requested result sets can use half the document-window
# budget before any candidate is split into further windows.
_MAX_REQUESTED_POOL = 256
_MAX_QUERY_CHARS = 96_000
_MAX_DOCUMENT_CHARS = 1_048_576
_MAX_QUERY_WINDOWS = 256
_MAX_DOCUMENT_WINDOWS = 512
_MAX_DOCUMENT_ITEM_CHARS = _MAX_DOCUMENT_CHARS // 2
_MAX_DOCUMENT_ITEM_WINDOWS = _MAX_DOCUMENT_WINDOWS // 2
_MAX_RERANK_RECOVERY_DOCUMENTS = 32
_MAX_WINDOW_PAIRS = 32_768
# Cosine weight blends RRF rank with direct cosine similarity. 0.7 matched
# the LongMemEval benchmark. On production ``mem0`` stores the best setting
# depends on corpus density — override via cfg["hybrid_cosine_weight"] or
# ``COGITO_HYBRID_COSINE_WEIGHT``.
_COSINE_WEIGHT = 0.7
_QUERY_PREFIX = "search_query: "
_DOC_PREFIX = "search_document: "
# calibrated: 0.1 gap threshold from LongMemEval_S score distributions; fires ~15%
# of queries (escalates to flagship when top-1 and top-2 are too close to trust).
_GAP_THRESHOLD = 0.1  # top1 − top2 score gap; above = confident, below = escalate
_EMBED_MODEL = "nomic-embed-text"
_DEFAULT_FILTER_TOP_K = 5
_FILTER_SNIPPET_CHARS = 500
_FLAGSHIP_SNIPPET_CHARS = 2000

# Query classifier patterns (verbatim from flagship pipeline)
_SKIP_PATTERNS = [
    "you told me", "you suggested", "you recommended",
    "you mentioned", "you said", "you explained",
    "our previous conversation", "our last chat",
    "remind me what you",
]
_TEMPORAL_PATTERNS = [
    "which happened first", "which did i do first",
    "how many days", "how many weeks", "how many months",
    "before or after", "what order", "what was the date",
    "which event", "which trip",
    "order of the", "from earliest", "from first",
    "most recently", "a week ago", "two weeks ago",
    "a month ago", "last saturday", "last sunday",
    "last weekend", "last monday", "last tuesday",
    "graduated first", "started first", "finished first",
    "did i do first", "did i attend first",
]
_COUNTING_PATTERNS = [
    "how many", "total number", "how much total",
    "in total", "altogether", "combined",
]

_FILTER_SYSTEM = (
    "Execute this procedure:\n"
    "```\n"
    "def rank(query, candidates):\n"
    "  for each candidate:\n"
    "    keyword_match = count(query_keywords IN candidate_text)\n"
    "    fact_match = candidate contains specific answer to query (bool)\n"
    "    score = keyword_match * 2 + fact_match * 10\n"
    "  return sorted(candidates, by=score, descending)\n"
    "```\n"
    "Input: query and numbered candidates.\n"
    "Output: ONLY a JSON array of candidate numbers sorted by score.\n"
    "Example: [3, 1, 5, 2, 4]"
)


# ---------------------------------------------------------------------------
# Query classifier
# ---------------------------------------------------------------------------
def classify_query(query: str) -> str:
    """Classify a query for routing.

    Returns one of:
      * ``"skip"``    — assistant-reference queries ("you told me …").
                        LLM reranking empirically hurts — keep Stage 1 order.
      * ``"llm"``     — temporal or counting queries. LLM filter always helps.
      * ``"default"`` — every other query. Use Stage 1 order unless the
                        confidence gap is small (then escalate).
    """
    q = query.lower()
    if any(p in q for p in _SKIP_PATTERNS):
        return "skip"
    if any(p in q for p in _TEMPORAL_PATTERNS):
        return "llm"
    if any(p in q for p in _COUNTING_PATTERNS):
        return "llm"
    return "default"


# ---------------------------------------------------------------------------
# BM25 helpers. The supported package includes bm25s; the pure-dense fallback
# keeps older or manually assembled environments operational in degraded mode.
# ---------------------------------------------------------------------------
def _bm25_available() -> bool:
    """Return True if the ``bm25s`` package is importable."""
    try:
        import bm25s  # noqa: F401
        return True
    except Exception:
        return False


def _bm25_index(corpus_texts: list[str]):
    """Build a BM25 index for ``corpus_texts``. Returns the index or None."""
    try:
        import bm25s
        os.environ.setdefault("BM25S_SHOW_PROGRESS", "0")
        os.environ.setdefault("TQDM_DISABLE", "1")
        tokens = bm25s.tokenize(corpus_texts, show_progress=False)
        index = bm25s.BM25()
        index.index(tokens, show_progress=False)
        return index
    except Exception:
        return None


def _bm25_search(index, query: str, k: int) -> list[tuple[int, float]]:
    """Run a BM25 query. Returns list of (doc_idx, score)."""
    try:
        import bm25s
        q_tokens = bm25s.tokenize([query], show_progress=False)
        docs, scores = index.retrieve(q_tokens, k=k, show_progress=False)
        return [(int(i), float(s)) for i, s in zip(docs[0], scores[0])]
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Prefixed embeddings (nomic convention)
# ---------------------------------------------------------------------------
def _embed_prefixed(
    texts: list[str], cfg: dict[str, Any], *, prefix: str, max_windows: int,
) -> list[list[Window]]:
    """Use strict windowing for standalone callers without a configured client."""
    from ollama import Client

    client = Client(host=cfg.get("ollama_url", "http://localhost:11434"), timeout=30)
    model = cfg.get("embed_model", _EMBED_MODEL)
    return OllamaWindows(client, model, model_revision="standalone").embed_many(
        texts, prefix=prefix, max_windows=max_windows,
    )


def _embed_docs(texts: list[str], cfg: dict[str, Any]) -> list[list[Window]]:
    return _embed_prefixed(texts, cfg, prefix=_DOC_PREFIX, max_windows=_MAX_DOCUMENT_WINDOWS)


def _embed_queries(texts: list[str], cfg: dict[str, Any]) -> list[list[Window]]:
    return _embed_prefixed(texts, cfg, prefix=_QUERY_PREFIX, max_windows=_MAX_QUERY_WINDOWS)


def _window_groups(embedded, texts: list[str]) -> list[list[Window]]:
    if not embedded or len(embedded) != len(texts) or not all(embedded):
        raise ValueError("Embedding groups are unavailable")
    # A standalone embedder can supply one vector per text.
    return [
        group if isinstance(group[0], Window) else [Window(0, len(text), group)]
        for group, text in zip(embedded, texts)
    ]


class _RerankBudgetExhausted(Exception):
    """The full prefixed rerank would exceed the per-request work budget."""


def _document_slots(docs: list[str], window_budget: int) -> list[tuple[int, int]]:
    """Bound nominal work before an unusually large parent reaches the embedder."""
    characters = _MAX_DOCUMENT_CHARS
    slots = []
    for index, text in enumerate(docs):
        if len(text) > min(characters, _MAX_DOCUMENT_ITEM_CHARS):
            continue
        estimate = sum(1 for _ in _initial_spans(text))
        if estimate > min(window_budget, _MAX_DOCUMENT_ITEM_WINDOWS):
            continue
        slots.append((index, estimate))
        characters -= len(text)
        window_budget -= estimate
    return slots


def _recover_document_windows(
    docs: list[str],
    slots: list[tuple[int, int]],
    embed: Callable[[list[str], int], list[list[Window]]],
    limit: int,
) -> list[list[Window]]:
    """Spend one bounded retry budget on small records after unexpected splits."""
    groups: list[list[Window]] = [[] for _ in docs]
    remaining = limit
    ordered = sorted(slots, key=lambda slot: len(docs[slot[0]]))
    for index, estimate in ordered[:_MAX_RERANK_RECOVERY_DOCUMENTS]:
        allowance = min(remaining, _MAX_DOCUMENT_ITEM_WINDOWS, max(8, 4 * estimate))
        if allowance < 1:
            break
        try:
            [group] = embed([docs[index]], allowance)
        except EmbeddingWindowLimit:
            remaining -= allowance
            continue
        remaining -= len(group)
        if len(group) <= allowance:
            groups[index] = group
    return groups


def _rerank_windows(
    memory: Any, docs: list[str], queries: list[str], cfg: dict[str, Any],
) -> tuple[list[list[Window]], list[list[Window]]]:
    # The original query is also the first probe for typical requests.
    unique_queries = list(dict.fromkeys(queries))
    max_document_chars = min(_MAX_DOCUMENT_CHARS, _MAX_DOCUMENT_ITEM_CHARS)
    if (
        sum(map(len, unique_queries)) > _MAX_QUERY_CHARS
        or not any(len(doc) <= max_document_chars for doc in docs)
    ):
        raise _RerankBudgetExhausted

    windows = configured_windows(memory) if getattr(memory, "embedding_model", None) else None
    if windows is None:
        query_groups = _window_groups(_embed_queries(unique_queries, cfg), unique_queries)
    else:
        query_groups = windows.embed_many(
            unique_queries, prefix=_QUERY_PREFIX, max_windows=_MAX_QUERY_WINDOWS,
        )
    query_count = sum(map(len, query_groups))
    if query_count > _MAX_QUERY_WINDOWS:
        raise _RerankBudgetExhausted
    document_limit = min(_MAX_DOCUMENT_WINDOWS, _MAX_WINDOW_PAIRS // query_count)
    slots = _document_slots(docs, document_limit)
    if not slots:
        raise _RerankBudgetExhausted

    def embed(selected: list[str], limit: int) -> list[list[Window]]:
        if windows is None:
            return _window_groups(_embed_docs(selected, cfg), selected)
        return windows.embed_many(selected, prefix=_DOC_PREFIX, max_windows=limit)

    selected = [docs[index] for index, _ in slots]
    try:
        embedded = embed(selected, document_limit)
    except EmbeddingWindowLimit:
        doc_groups = _recover_document_windows(docs, slots, embed, document_limit)
    else:
        doc_groups = [[] for _ in docs]
        remaining = document_limit
        for (index, _), group in zip(slots, embedded):
            if len(group) <= min(remaining, _MAX_DOCUMENT_ITEM_WINDOWS):
                doc_groups[index] = group
                remaining -= len(group)
    if not any(doc_groups):
        raise _RerankBudgetExhausted

    by_query = dict(zip(unique_queries, query_groups))
    query_groups = [by_query[query] for query in queries]
    if len({len(window.vector) for group in query_groups + doc_groups for window in group}) != 1:
        raise ValueError("Query and document embedding dimensions differ")
    return doc_groups, query_groups


def _best_match(query_windows: list[Window], doc_windows: list[Window]) -> tuple[float, Window]:
    return max(
        (
            (_cosine_sim(query.vector, document.vector), document)
            for document in doc_windows
            for query in query_windows
        ),
        key=lambda match: match[0],
    )


def _lexical_span(candidate: dict) -> dict | None:
    """An independently retrieved, exact span with conservative lexical admission."""
    return next(
        (span for span in candidate.get("matched_spans", []) if span.get("source") == "lexical"),
        None,
    )


def _span_location(span: dict) -> tuple[int, int]:
    return span["start"], span["end"]


def _prefer_span(candidate: dict, span: dict) -> None:
    location = _span_location(span)
    candidate["matched_spans"] = [
        span,
        *(
            existing for existing in candidate.get("matched_spans", [])
            if _span_location(existing) != location
        ),
    ]


def _bound_pool(pool: list[dict], runs: list[list[str]], pool_size: int) -> list[dict]:
    if len(pool) <= pool_size:
        return pool
    scores: dict[str, float] = {}
    for run in runs:
        for rank, key in enumerate(run, 1):
            scores[key] = scores.get(key, 0.0) + 1.0 / (_RRF_K + rank)
    return sorted(
        pool,
        key=lambda item: (_lexical_span(item) is not None, scores[_candidate_key(item)]),
        reverse=True,
    )[:pool_size]


# ---------------------------------------------------------------------------
# Stage 1: BM25 + dense + RRF hybrid retrieval
# ---------------------------------------------------------------------------
def _admit_declared_relation_links(
    memory: Any,
    pool: list[dict],
    *,
    user_id: str,
    pool_size: int,
    evidence_needs: tuple[str, ...] | list[str],
    admission_paths: dict[str, list[str]],
    trace: Any | None = None,
) -> tuple[list[dict], int, dict[str, str]]:
    """Admit explicit raw-record links inside the canonical bounded pool.

    This is a by-ID continuation from already-admitted records, not an
    independent retriever.  It runs only for a declared prior/current need,
    validates raw-text hashes and user namespace on both records, keeps the
    total pool budget unchanged, and never changes source text or scores.
    """

    needs = {str(value) for value in evidence_needs}
    bounded = list(pool[:pool_size])
    if not {"prior", "current"}.issubset(needs) or not bounded:
        return bounded, 0, {}

    existing = {_candidate_key(candidate): candidate for candidate in bounded}
    known_pairs: dict[str, str] = {}
    protected_sources: set[str] = set()
    pending: list[tuple[str, dict]] = []
    for candidate in list(bounded):
        validated = validated_envelope_for_candidate(candidate)
        if not validated:
            continue
        source_id, envelope = validated
        if envelope.get("ambiguity_status") == "unresolved":
            continue
        linked_ids = [
            str(value)
            for value in envelope.get("linked_raw_record_ids", [])
            if value
        ]
        if not linked_ids:
            continue
        for target_id in linked_ids:
            linked = existing.get(target_id)
            if linked is None:
                try:
                    raw = memory.vector_store.get(target_id)
                    payload = dict(getattr(raw, "payload", None) or {})
                except Exception:
                    continue
                if (
                    str(payload.get("user_id") or "") != str(user_id)
                    or not dense_payload_allowed(payload)
                ):
                    continue
                text = str(payload.get("data") or "")
                if not text:
                    continue
                linked = {
                    "id": str(
                        getattr(raw, "id", None)
                        or payload.get("record_id")
                        or target_id
                    ),
                    "text": text,
                    "score": 0.0,
                    "metadata": {
                        key: value
                        for key, value in payload.items()
                        if key != "data"
                    },
                }
            target_validated = validated_envelope_for_candidate(linked)
            if not target_validated or target_validated[0] != target_id:
                continue
            target_envelope = target_validated[1]
            if target_envelope.get("ambiguity_status") == "unresolved":
                continue
            roles = declared_pair_roles(
                envelope,
                target_id,
                target_envelope,
            )
            if not {
                "may_support_prior",
                "may_support_current",
            }.issubset(roles):
                continue
            known_pairs.setdefault(target_id, source_id)
            protected_sources.add(source_id)
            if target_id not in existing:
                pending.append((source_id, linked))
                existing[target_id] = linked

    admitted = 0
    protected_targets: set[str] = set()
    for source_id, linked in pending:
        target_id = _candidate_key(linked)
        if len(bounded) >= pool_size:
            replacement = next(
                (
                    index
                    for index in range(len(bounded) - 1, -1, -1)
                    if _candidate_key(bounded[index])
                    not in protected_sources | protected_targets
                ),
                None,
            )
            if replacement is None:
                continue
            bounded.pop(replacement)
        bounded.append(linked)
        protected_targets.add(target_id)
        admission_paths.setdefault(target_id, []).append(
            f"relation:{source_id}"
        )
        admitted += 1

    if trace is not None:
        try:
            trace.event(
                "relation_link_admission",
                "ok" if admitted else "no_declared_link",
                requested_facets=sorted(needs),
                admitted_count=admitted,
                pool_count=len(bounded),
                pool_limit=pool_size,
            )
        except Exception:
            pass
    bounded_keys = {_candidate_key(candidate) for candidate in bounded}
    pairs = {
        target: source for target, source in known_pairs.items()
        if target in bounded_keys and source in bounded_keys
    }
    return bounded, admitted, pairs


def _select_results(
    ranked: list[dict],
    limit: int,
    declared_pairs: dict[str, str],
    *,
    retain_pool: bool,
    pinned_admissions: set[str],
) -> list[dict]:
    """Retain comparative links and one exact match beside the relevance ranking."""
    selected = ranked[:limit]
    if limit < 2:
        return ranked if retain_pool else selected
    selected_keys = {_candidate_key(candidate) for candidate in selected}
    pairs = {target: source for target, source in declared_pairs.items() if source in selected_keys}
    protected = set(pairs) | set(pairs.values()) | pinned_admissions
    extra = [candidate for candidate in ranked[limit:] if _candidate_key(candidate) in pairs]
    if not any(_lexical_span(candidate) for candidate in selected + extra):
        exact = next((item for item in ranked[limit:] if _lexical_span(item)), None)
        if exact is not None:
            extra.append(exact)
    for candidate in extra:
        replacement = next(
            (
                index for index in reversed(range(len(selected)))
                if _candidate_key(selected[index]) not in protected
            ),
            None,
        )
        if replacement is None:
            break
        if any(_candidate_key(item) in pinned_admissions for item in selected[replacement + 1:]):
            selected[replacement] = candidate
        else:
            selected.pop(replacement)
            selected.append(candidate)
        protected.add(_candidate_key(candidate))
    if retain_pool:
        selected_keys = {_candidate_key(candidate) for candidate in selected}
        selected.extend(
            candidate for candidate in ranked if _candidate_key(candidate) not in selected_keys
        )
    return selected


def _hybrid_stage1(
    memory: Any,
    query: str,
    user_id: str,
    cfg: dict[str, Any],
    pool_size: int,
    trace: Any | None = None,
    evidence_needs: tuple[str, ...] | list[str] = (),
) -> tuple[list[dict], list[float | None], str, dict[str, str]]:
    """Stage 1 hybrid retrieval over the existing mem0 store.

    Strategy:
      1. Search parent and passage vectors across decomposed queries and build
         a bounded, deduplicated candidate pool.
      2. Build an in-memory BM25 index over the candidate texts.
      3. For each sub-query, fuse dense-cosine and BM25 rankings with RRF.
      4. Blend RRF with the best prefixed query-window and record-window cosine.

    Returns ranked candidates, fused scores, the method tag and valid comparison pairs.
    Unassessed parents retain their admission slots and have no fused score.
    """
    vocab_map: dict[str, list[str]] = cfg.get("vocab_map") or {}
    subqueries, expanded = _build_subqueries(query, vocab_map if vocab_map else None)

    # --- Build the candidate pool independently of the returned result count ---
    by_key: dict[str, dict] = {}
    admission_paths: dict[str, list[str]] = {}
    coverage_tags: dict[str, None] = {}
    # Per-sub-query ranked lists, for RRF downstream (by stable record key).
    runs_by_key: list[list[str]] = []
    for probe_index, sq in enumerate(subqueries):
        # Share strict query windows, passage deduplication, and visibility
        # checks with the direct retrieval path.
        probe_id = (
            trace.probe_id(sq, probe_index)
            if trace is not None
            else None
        )
        if trace is None:
            raw = _pool_search(memory, sq, user_id, pool_size)
        else:
            raw = _pool_search(
                memory,
                sq,
                user_id,
                pool_size,
                trace=trace,
                probe_id=probe_id,
            )
        retrieval_status = raw.get("retrieval_status")
        if retrieval_status and retrieval_status != "ok":
            coverage_tags[f"dense_{retrieval_status}"] = None
        run_keys: list[str] = []
        run_seen: set[str] = set()
        for r in raw.get("results", []):
            text = r.get("memory", "")
            if not text:
                continue
            candidate = {"text": text, "score": round(r.get("score", 9999), 3)}
            for field in (
                "id", "metadata", "source_pointer", "created_at", "recorded_at",
                "matched_spans", "score_source",
            ):
                if r.get(field) is not None:
                    candidate[field] = r[field]
            key = _candidate_key(candidate)
            spans = candidate.get("matched_spans", [])
            exact = _lexical_span(candidate)
            if spans:
                candidate["matched_spans"] = list(spans)
            if exact:
                _prefer_span(candidate, exact)
            incumbent = by_key.setdefault(key, candidate)
            if incumbent["text"] == text:
                if exact and not _lexical_span(incumbent):
                    _prefer_span(incumbent, exact)
                if incumbent.get("score_source") == "lexical" and not candidate.get("score_source"):
                    incumbent["score"] = candidate["score"]
                    incumbent.pop("score_source")
            if key in run_seen:
                continue
            run_seen.add(key)
            run_keys.append(key)
            if probe_id is not None:
                admission_paths.setdefault(key, []).append(probe_id)
        if run_keys:
            runs_by_key.append(run_keys)

    pool = list(by_key.values())
    if len(pool) > pool_size:
        coverage_tags["candidate_budget_exhausted"] = None
        note_dense_status("candidate_budget_exhausted")
    coverage_tag = "".join(f"|{tag}" for tag in coverage_tags)
    if trace is not None:
        try:
            trace.event(
                "pool_construction",
                "partial" if coverage_tags else ("ok" if pool else "empty"),
                unique_count=len(pool),
                pool_limit=pool_size,
                saturated=len(pool) >= pool_size,
                run_count=len(runs_by_key),
            )
        except Exception:
            pass

    if not pool:
        return [], [], f"no_candidates{coverage_tag}", {}

    # Rank a saturated union using all probes before reserving room for links.
    pool, linked_admitted, declared_pairs = _admit_declared_relation_links(
        memory,
        _bound_pool(pool, runs_by_key, pool_size),
        user_id=user_id,
        pool_size=pool_size,
        evidence_needs=evidence_needs,
        admission_paths=admission_paths,
        trace=trace,
    )
    pool_texts = [c["text"] for c in pool]
    if any(_lexical_span(item) for item in pool):
        coverage_tag += "|lexical_exact"

    # --- Prefixed embeddings ---
    try:
        doc_vectors, query_vectors = _rerank_windows(
            memory, pool_texts, [query] + subqueries[:MAX_SUBQUERIES], cfg,
        )
    except Exception as exc:
        budget_exhausted = isinstance(exc, (_RerankBudgetExhausted, EmbeddingWindowLimit))
        note_dense_status("rerank_partial" if budget_exhausted else "rerank_failed")
        if trace is not None:
            try:
                trace.event(
                    "hybrid_embeddings",
                    "partial" if budget_exhausted else "error",
                    candidate_count=len(pool),
                    failure_class="window_budget" if budget_exhausted else type(exc).__name__,
                    fallback_path="pool_order",
                )
            except Exception:
                pass
        link_tag = f"_links{linked_admitted}" if linked_admitted else ""
        reason = "rerank_budget" if budget_exhausted else "no_embed"
        method = f"hybrid_fallback_{reason}_{len(runs_by_key)}{link_tag}{coverage_tag}"
        return pool, [None] * len(pool), method, declared_pairs
    scored_slots = [i for i, group in enumerate(doc_vectors) if group]
    partial_rerank = len(scored_slots) < len(pool)
    note_dense_status("rerank_partial" if partial_rerank else "rerank_ok")
    if partial_rerank:
        coverage_tag += f"|rerank_partial:{len(scored_slots)}/{len(pool)}"
        for item, group in zip(pool, doc_vectors):
            if not group:
                item.setdefault("score_source", "admission")
    if trace is not None:
        try:
            trace.event(
                "hybrid_embeddings",
                "partial" if partial_rerank else "ok",
                candidate_count=len(pool),
                returned_count=len(scored_slots),
                fallback_path="admission_rank" if partial_rerank else None,
            )
        except Exception:
            pass

    matches = {
        i: _best_match(query_vectors[0], doc_vectors[i])
        for i in scored_slots
    }
    for i, (score, window) in matches.items():
        item = pool[i]
        item["score"] = round(score, 4)
        item.pop("score_source", None)
        if len(doc_vectors[i]) > 1:
            span = {
                "start": window.start,
                "end": window.end,
                "text": item["text"][window.start:window.end],
            }
            spans = item.setdefault("matched_spans", [])
            if all(_span_location(existing) != (window.start, window.end) for existing in spans):
                spans.append(span)

    # Admission still contributes votes for unscored parents. Limit the BM25
    # corpus to the same bounded documents as the prefixed reranker.
    bm25 = _bm25_index([matched_text(pool[i]) for i in scored_slots]) if _bm25_available() else None
    if trace is not None:
        try:
            trace.event(
                "bm25",
                "ok" if bm25 is not None else "unavailable",
                available=bm25 is not None,
                candidate_count=len(pool),
            )
        except Exception:
            pass

    # --- Collect RRF runs ---
    runs: list[list[int]] = []

    # Run 1 per sub-query: dense cosine top-k
    k = min(_RRF_DEPTH, len(scored_slots))
    for probe, probe_windows in zip(subqueries, query_vectors[1:]):
        probe_matches = matches if probe == query else {
            i: _best_match(probe_windows, doc_vectors[i]) for i in scored_slots
        }
        scored = [(i, score) for i, (score, _) in probe_matches.items()]
        scored.sort(key=lambda x: x[1], reverse=True)
        runs.append([i for i, _ in scored[:k]])

    # Run 1 per sub-query: BM25 top-k
    if bm25 is not None:
        for sq in subqueries:
            bm25_hits = _bm25_search(bm25, sq, k)
            runs.append([scored_slots[i] for i, _ in bm25_hits])

    # Run: shared candidate admission (per sub-query, mapped back to pool indices)
    key_to_idx = {_candidate_key(item): i for i, item in enumerate(pool)}
    for run_keys in runs_by_key:
        runs.append([key_to_idx[key] for key in run_keys[:_RRF_DEPTH] if key in key_to_idx])

    # --- RRF merge ---
    rrf: dict[int, float] = {}
    for run in runs:
        for rank, idx in enumerate(run, 1):
            rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (_RRF_K + rank)

    # Blend with cosine to original query
    cosine_scores = {i: score for i, (score, _) in matches.items()}
    rrf_max = max(rrf.values()) if rrf else 1.0
    cosine_weight = float(cfg.get("hybrid_cosine_weight", _COSINE_WEIGHT))

    blended = []
    for i in scored_slots:
        rrf_n = rrf.get(i, 0.0) / rrf_max if rrf_max > 0 else 0.0
        score = (1.0 - cosine_weight) * rrf_n + cosine_weight * cosine_scores[i]
        blended.append((i, score))

    blended.sort(key=lambda item: item[1], reverse=True)
    reranked = iter(blended)
    # An unassessed parent keeps its admission position. Only measured
    # parents compete for the other positions.
    order = [next(reranked) if i in cosine_scores else (i, None) for i in range(len(pool))]
    ranked = [pool[i] for i, _ in order]
    scores = [score for _, score in order]

    if trace is not None:
        try:
            trace.record_candidates(
                [
                    {
                        "candidate_key": _candidate_key(item),
                        "final_rank": rank,
                        "fused_score": fused_score,
                        "vector_cosine": cosine_scores[pool_index],
                        "admission_probe_ids": admission_paths.get(
                            _candidate_key(item), []
                        ),
                    }
                    for rank, (item, (pool_index, fused_score)) in enumerate(
                        zip(ranked, order),
                        1,
                    )
                    if pool_index in cosine_scores
                ]
            )
            trace.event(
                "hybrid_ranking",
                "partial" if partial_rerank else "ok",
                run_count=len(runs),
                candidate_count=len(ranked),
            )
        except Exception:
            pass

    suffix = "_v" if expanded else ""
    bm_tag = "_bm25" if bm25 is not None else "_nobm25"
    link_tag = f"_links{linked_admitted}" if linked_admitted else ""
    method = f"hybrid_{len(runs)}{bm_tag}{suffix}{link_tag}{coverage_tag}"
    return ranked, scores, method, declared_pairs


# ---------------------------------------------------------------------------
# Stage 2: cheap filter LLM (reuses cogito.recall._filter for consistency)
# ---------------------------------------------------------------------------
def _parse_indices_1based(raw: str, n_candidates: int) -> list[int] | None:
    """Parse an LLM output to a list of 0-based indices (drop out-of-range)."""
    if "<think>" in raw:
        end = raw.rfind("</think>")
        if end >= 0:
            after = raw[end + 8:].strip()
            if after:
                raw = after
    start = raw.find("[")
    end = raw.rfind("]") + 1
    if start < 0 or end <= start:
        return None
    try:
        arr = _json.loads(raw[start:end])
    except _json.JSONDecodeError:
        return None
    if not isinstance(arr, list):
        return None
    result: list[int] = []
    for item in arr:
        try:
            idx = int(item)
        except (ValueError, TypeError):
            continue
        if 1 <= idx <= n_candidates and (idx - 1) not in result:
            result.append(idx - 1)
    return result if result else None


def _rerank_prompt(query: str, candidates: list[dict], max_chars: int) -> _FilterContext:
    return _bounded_filter_context(
        _FILTER_SYSTEM, query, candidates,
        "Rank the numbered candidates by relevance. Output JSON array.",
        preview_chars=max_chars, max_bytes=_FILTER_PROMPT_BYTES,
    )


def _filter_rerank(
    query: str,
    candidates: list[dict],
    cfg: dict[str, Any],
    top_k: int,
    snippet_chars: int,
) -> tuple[list[dict], str]:
    """Cheap filter: rerank top_k candidates via the OpenAI-compatible filter endpoint.

    Mirrors the flagship pipeline's qwen-turbo rerank but routes through
    cogito's existing filter config (``COGITO_FILTER_ENDPOINT`` + token +
    model). Returns (reranked, method). On any failure, returns candidates
    unchanged with a ``fallback_*`` method tag.
    """
    endpoint = (cfg.get("filter_endpoint") or "").rstrip("/")
    token = cfg.get("filter_token", "")
    model = cfg.get("filter_model", "")
    if not endpoint or not model:
        return candidates, "filter_no_endpoint"

    top = candidates[:top_k]
    if len(top) <= 1:
        return candidates, "filter_skip"

    context = _rerank_prompt(query, top, snippet_chars)
    if context.message is None or len(context.slots) < 2:
        return candidates, f"filter_{context.omission}"
    shown = [top[slot] for slot in context.slots]
    coverage = "|llm_snippets_partial" if context.excerpts_partial else ""

    body = _json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": _FILTER_SYSTEM},
            {"role": "user", "content": context.message},
        ],
        "temperature": 0,
        "max_tokens": 100,
    }).encode()
    timeout = cfg.get("filter_timeout_ms", 12000) / 1000

    try:
        req = urllib.request.Request(
            f"{endpoint}/v1/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {token}" if token else "",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = _json.loads(resp.read())
        raw = data.get("choices", [{}])[0].get("message", {}).get("content", "").strip()
    except urllib.error.URLError as e:
        reason = getattr(e, "reason", str(e))
        return candidates, f"filter_unreachable:{reason}{coverage}"
    except Exception as e:
        return candidates, f"filter_error:{type(e).__name__}{coverage}"

    parsed = _parse_indices_1based(raw, len(shown))
    if parsed is None:
        return candidates, f"filter_parse_fail{coverage}"

    reranked_top = [shown[i] for i in parsed]
    seen = set(parsed)
    for i in range(len(shown)):
        if i not in seen:
            reranked_top.append(shown[i])

    reranked = _merge_filter_results(top, context.slots, reranked_top)
    coverage += context.coverage_tag(len(top))
    return reranked + candidates[top_k:], f"filter{coverage}"


# ---------------------------------------------------------------------------
# Stage 3: flagship rerank (opt-in, cloud model with larger context)
# ---------------------------------------------------------------------------
def _flagship_rerank(
    query: str,
    candidates: list[dict],
    cfg: dict[str, Any],
    top_k: int,
) -> tuple[list[dict], str]:
    """Flagship rerank: larger snippets, stronger model.

    Reads credentials from (in priority order):
      1. ``COGITO_FLAGSHIP_ENDPOINT`` + ``COGITO_FLAGSHIP_TOKEN`` + ``COGITO_FLAGSHIP_MODEL``
      2. ``DASHSCOPE_API_KEY`` (uses DashScope intl endpoint with qwen-max)

    On any missing credential or network failure, returns candidates
    unchanged with a ``flagship_*`` method tag — the caller can then fall
    back to the filter tier or zero-LLM order.
    """
    endpoint = cfg.get("flagship_endpoint") or os.environ.get("COGITO_FLAGSHIP_ENDPOINT", "")
    token = cfg.get("flagship_token") or os.environ.get("COGITO_FLAGSHIP_TOKEN", "")
    model = cfg.get("flagship_model") or os.environ.get("COGITO_FLAGSHIP_MODEL", "")

    if not endpoint and os.environ.get("DASHSCOPE_API_KEY"):
        endpoint = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
        token = os.environ["DASHSCOPE_API_KEY"]
        model = model or "qwen-max"

    if not endpoint or not model:
        return candidates, "flagship_no_endpoint"

    top = candidates[:top_k]
    if len(top) <= 1:
        return candidates, "flagship_skip"

    context = _rerank_prompt(query, top, _FLAGSHIP_SNIPPET_CHARS)
    if context.message is None or len(context.slots) < 2:
        return candidates, f"flagship_{context.omission}"
    shown = [top[slot] for slot in context.slots]
    coverage = "|llm_snippets_partial" if context.excerpts_partial else ""

    body = _json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": _FILTER_SYSTEM},
            {"role": "user", "content": context.message},
        ],
        "temperature": 0,
        "max_tokens": 100,
    }).encode()
    timeout = cfg.get("flagship_timeout_ms", 30000) / 1000

    try:
        req = urllib.request.Request(
            f"{endpoint.rstrip('/')}/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {token}" if token else "",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = _json.loads(resp.read())
        raw = data.get("choices", [{}])[0].get("message", {}).get("content", "").strip()
    except urllib.error.URLError as e:
        reason = getattr(e, "reason", str(e))
        return candidates, f"flagship_unreachable:{reason}{coverage}"
    except Exception as e:
        return candidates, f"flagship_error:{type(e).__name__}{coverage}"

    parsed = _parse_indices_1based(raw, len(shown))
    if parsed is None:
        return candidates, f"flagship_parse_fail{coverage}"

    reranked_top = [shown[i] for i in parsed]
    seen = set(parsed)
    for i in range(len(shown)):
        if i not in seen:
            reranked_top.append(shown[i])

    reranked = _merge_filter_results(top, context.slots, reranked_top)
    coverage += context.coverage_tag(len(top))
    return reranked + candidates[top_k:], f"flagship{coverage}"


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def recall_hybrid(
    memory: Any,
    query: str,
    user_id: str,
    cfg: dict[str, Any],
    limit: int | None = None,
    tier: str = "zero_llm",
    top_k: int | None = None,
    trace: Any | None = None,
    evidence_needs: tuple[str, ...] | list[str] = (),
    *,
    temporal_limit: int | None = None,
) -> tuple[list[dict], str]:
    """BM25 + dense + RRF hybrid recall with optional tiered LLM escalation.

    Default tier is ``zero_llm`` and uses no retrieval LLM. The ``filter`` and
    ``flagship`` tiers are experimental. The function routes by query type,
    fuses BM25 and dense retrieval with RRF, and can optionally rerank the top
    candidates through a filter LLM or a flagship cloud model.

    Parameters
    ----------
    memory:
        mem0 ``Memory`` instance.
    query:
        User query string.
    user_id:
        Memory namespace.
    cfg:
        cogito config dict (from ``cogito.config.load()``).
    limit:
        Max candidates to return (defaults to ``cfg['recall_limit']``).
    tier:
        One of:
          * ``"zero_llm"``  — BM25+dense+RRF only, no LLM.
          * ``"filter"``    — + cheap filter on the top candidates for temporal
                              / counting queries only (default). Default-route
                              queries stay on the Stage-1 ranking because
                              reranking at small snippet sizes tends to hurt
                              rank-1 on domain queries (empirically measured).
          * ``"flagship"``  — + flagship rerank on low-confidence cases when
                              a flagship endpoint is configured.
    top_k:
        Number of top candidates considered for reranking (default 5), independent
        of the result limit. The rest of the pool keeps its Stage 1 order.
    temporal_limit:
        Internal response size for callers applying temporal visibility. A
        supplied size retains the ranked pool so temporal ordering can use a
        superseder already retrieved beyond the response window.

    Returns
    -------
    (memories, method)
        ``memories``: list of ``{"text": str, "score": float}`` ordered best-first.
        ``method``:   pipeline tag (e.g. ``"hybrid_12_bm25|filter"``,
                      ``"hybrid_6_bm25_v|flagship"``,
                      ``"hybrid_8_nobm25|skip_route"``).

    Example
    -------
    >>> from fidelis.config import load, mem0_config
    >>> from fidelis.embedding_windows import configure_ollama_embeddings
    >>> from fidelis.passage_index import configure_passage_index
    >>> from fidelis.recall_hybrid import recall_hybrid
    >>> from mem0 import Memory
    >>> cfg = load()
    >>> mem = Memory.from_config(mem0_config(cfg))
    >>> _ = configure_ollama_embeddings(mem.embedding_model)
    >>> _ = configure_passage_index(mem)
    >>> hits, method = recall_hybrid(
    ...     mem, "auth architecture decisions",
    ...     user_id=cfg["user_id"], cfg=cfg, tier="filter",
    ... )
    >>> for h in hits[:3]:
    ...     print(h["text"][:80])
    """
    limit = limit or cfg.get("recall_limit", 50)
    if limit < 1:
        return [], "no_candidates"
    top_k = top_k or _DEFAULT_FILTER_TOP_K

    # Oversample ordinary requests while allowing explicit deeper result limits.
    oversampled_pool = min(
        _MAX_OVERSAMPLED_POOL,
        max(_POOL_OVERSAMPLE * limit, cfg.get("recall_limit", 50)),
    )
    pool_size = min(max(limit, oversampled_pool), _MAX_REQUESTED_POOL)

    # --- Stage 1: hybrid retrieval ---
    ranked, scores, s1_method, declared_pairs = _hybrid_stage1(
        memory,
        query,
        user_id,
        cfg,
        pool_size=pool_size,
        trace=trace,
        evidence_needs=evidence_needs,
    )
    if limit > pool_size and len(ranked) == pool_size:
        note_dense_status("candidate_budget_exhausted")
        s1_method += "|result_budget_exhausted"
    if not ranked:
        return [], s1_method

    selected_limit = limit if temporal_limit is None else max(0, min(limit, temporal_limit))

    pinned_admissions = set()
    if any(score is not None for score in scores):
        pinned_admissions = {
            _candidate_key(candidate)
            for candidate, score in zip(ranked, scores)
            if score is None
        }

    def select(candidates: list[dict]) -> list[dict]:
        return _select_results(
            candidates, selected_limit, declared_pairs, retain_pool=temporal_limit is not None,
            pinned_admissions=pinned_admissions,
        )

    # --- Router (matches the flagship benchmark pipeline) ---
    route = classify_query(query)

    if tier == "zero_llm" or route == "skip":
        # Zero-LLM or skip route: Stage 1 order is authoritative. The skip
        # route empirically hurts when reranked (assistant-reference queries).
        method = f"{s1_method}|{'skip_route' if route == 'skip' else 'zero_llm'}"
        return select(ranked), method

    # --- Confidence gap (top1 vs top2 after cosine blend) ---
    top1 = scores[0] if scores else None
    top2 = scores[1] if len(scores) > 1 else 0.0
    confident = top1 is not None and top2 is not None and (top1 - top2) > _GAP_THRESHOLD

    # Default route: keep Stage 1 order at ``filter`` tier (mirrors the
    # benchmark pipeline's "default_s1" policy — reranking default queries
    # at small snippet sizes tends to hurt rank-1 on domain queries).
    # Only the ``llm`` route (temporal / counting) gets the cheap filter.
    if route == "default" and tier == "filter":
        method = f"{s1_method}|default_s1"
        return select(ranked), method

    # --- Stage 2: cheap filter (runs on route=='llm', or tier=='flagship') ---
    filtered, f_method = _filter_rerank(
        query, ranked, cfg, top_k=top_k, snippet_chars=_FILTER_SNIPPET_CHARS,
    )

    # --- Stage 3: flagship escalation (only at tier=='flagship') ---
    # Escalate when the cheap filter failed or stage-1 confidence is low.
    needs_flagship = (
        tier == "flagship"
        and (not confident or f_method.partition("|")[0] != "filter")
    )

    if needs_flagship:
        flagship_result, fl_method = _flagship_rerank(query, filtered, cfg, top_k=top_k)
        if fl_method.partition("|")[0] == "flagship":
            method = f"{s1_method}|{f_method}|{fl_method}"
            return select(flagship_result), method
        # Flagship failed → keep filter output (or Stage 1 if filter failed too)
        method = f"{s1_method}|{f_method}|{fl_method}"
        return select(filtered), method

    method = f"{s1_method}|{f_method}"
    return select(filtered), method


# Re-export the core helpers the tests rely on.
__all__ = [
    "recall_hybrid",
    "classify_query",
    "_parse_indices_1based",
]
