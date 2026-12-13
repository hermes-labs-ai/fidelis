"""Offline regressions for hybrid admission depth and strict passage reranking."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from ollama import ResponseError

from fidelis import recall_hybrid as hybrid
from fidelis.embedding_windows import OllamaWindows
from fidelis.passage_index import dense_coverage, note_dense_status
from fidelis.retrieval_trace import RetrievalTrace


def _row(record_id, text=None, **fields):
    return {
        "id": record_id,
        "memory": text if text is not None else f"Record {record_id}",
        "score": 0.5,
        **fields,
    }


@pytest.fixture
def dense_pool(monkeypatch):
    def install(rows, *, status="ok"):
        calls = []

        def pool_search(memory, query, user_id, top_k, **kwargs):
            calls.append((query, user_id, top_k))
            note_dense_status(status)
            return {"results": rows[:top_k], "retrieval_status": status}

        monkeypatch.setattr(hybrid, "_pool_search", pool_search)
        monkeypatch.setattr(hybrid, "_bm25_available", lambda: False)
        return calls

    return install


@pytest.fixture
def simple_rerank(monkeypatch):
    monkeypatch.setattr(
        hybrid,
        "_embed_docs",
        lambda texts, cfg: [[1.0, 0.0] if text == "relevant tail" else [0.0, 1.0] for text in texts],
    )
    monkeypatch.setattr(hybrid, "_embed_queries", lambda texts, cfg: [[1.0, 0.0] for _ in texts])


def test_hybrid_reranks_past_rank_40_and_fills_distinct_top_40(dense_pool, simple_rerank):
    rows = [_row(f"id-{i}") for i in range(100)]
    rows[45] = _row("relevant", "relevant tail")
    rows.insert(1, rows[0])
    calls = dense_pool(rows)

    hits, method = hybrid.recall_hybrid(object(), "reservoir", "field-notes", {}, limit=40)

    assert calls == [("reservoir", "field-notes", 100)]
    assert len(hits) == len({item["id"] for item in hits}) == 40
    assert hits[0] == {"id": "relevant", "text": "relevant tail", "score": 1.0}
    assert method.endswith("|zero_llm")


@pytest.mark.parametrize(("limit", "depth"), [(5, 50), (120, 120), (300, 256)])
def test_hybrid_bounds_admission_requests_and_discloses_result_cap(
    dense_pool, simple_rerank, limit, depth,
):
    calls = dense_pool([_row(f"id-{i}") for i in range(1_000)])

    with dense_coverage() as coverage:
        hits, method = hybrid.recall_hybrid(object(), "reservoir", "field-notes", {}, limit=limit)

    assert calls == [("reservoir", "field-notes", depth)]
    assert len(hits) == min(limit, depth)
    if limit > depth:
        assert "result_budget_exhausted" in method
        assert coverage.public()["query_coverage"] == "partial"
    else:
        assert "result_budget_exhausted" not in method
        assert coverage.public()["rerank"] == "ok"


def test_requested_result_cap_cannot_mask_a_failed_search(dense_pool):
    dense_pool([], status="failed")

    with dense_coverage() as coverage:
        hits, method = hybrid.recall_hybrid(object(), "reservoir", "field-notes", {}, limit=300)

    assert hits == []
    assert method == "no_candidates|dense_failed"
    assert coverage.public()["query_coverage"] == "failed"


def test_hybrid_reranks_best_pair_of_late_query_and_document_windows(dense_pool):
    doc = "préambule " * 1_000 + "preuve tardive"
    query = "querying " * 950 + "exampletarget"
    dense_pool([
        _row("decoy", "similar decoy"),
        _row("late", doc, recorded_at="2026-01-01", score_source="lexical"),
    ])
    requests = []

    def embed(*, model, input, truncate):
        assert model == "test-embedding"
        assert truncate is False
        assert len(input) <= 16
        requests.append(input)
        if any(len(text) > 512 for text in input):
            raise ResponseError("the input length exceeds the context length", 400)
        vectors = [
            [1.0, 0.0, 0.0] if "exampletarget" in text or "preuve tardive" in text
            else [0.7, 0.7, 0.0] if "similar decoy" in text
            else [0.0, 1.0, 0.0] if text.startswith("search_query: ")
            else [0.0, 0.0, 1.0]
            for text in input
        ]
        return {"embeddings": vectors}

    windows = OllamaWindows(SimpleNamespace(embed=embed), "test-embedding", model_revision="fixture")
    memory = SimpleNamespace(embedding_model=SimpleNamespace(fidelis_windows=windows))

    hits, method = hybrid.recall_hybrid(memory, query, "field-notes", {}, limit=2)

    assert method.endswith("|zero_llm")
    assert [hit["id"] for hit in hits] == ["late", "decoy"]
    assert hits[0]["text"] == doc
    assert hits[0]["recorded_at"] == "2026-01-01"
    assert hits[0]["score"] == 1.0
    assert "score_source" not in hits[0]
    [span] = hits[0]["matched_spans"]
    assert span["start"] > 2_000
    assert span["text"] == doc[span["start"]:span["end"]]
    assert span["text"].endswith("preuve tardive")
    assert any(any(text.startswith("search_query: ") for text in batch) for batch in requests)
    assert any(any(text.startswith("search_document: ") for text in batch) for batch in requests)


@pytest.mark.parametrize(
    ("failed_rerank", "method_tag", "rerank_state"),
    [(False, "rerank_budget", "partial"), (True, "no_embed", "failed")],
)
def test_hybrid_honestly_falls_back_to_dense_candidates(
    dense_pool, monkeypatch, failed_rerank, method_tag, rerank_state,
):
    text = "long introduction, followed by exact evidence"
    offset = text.index("exact")
    matches = [{"start": offset, "end": len(text), "text": text[offset:], "source": "lexical"}]
    dense_pool([
        _row("first", text, matched_spans=matches, score_source="lexical"), _row("second"),
    ])

    def embed_fail(texts, cfg):
        raise ConnectionError("simulated strict rerank outage")

    monkeypatch.setattr(hybrid, "_embed_queries", embed_fail)
    if not failed_rerank:
        monkeypatch.setattr(hybrid, "_MAX_DOCUMENT_CHARS", 2)

    with dense_coverage() as coverage:
        hits, method = hybrid.recall_hybrid(object(), "reservoir", "field-notes", {}, limit=2)

    assert [hit["id"] for hit in hits] == ["first", "second"]
    assert hits[0]["matched_spans"] == matches
    assert hits[0]["score_source"] == "lexical"
    assert f"hybrid_fallback_{method_tag}" in method
    assert coverage.public()["query_coverage"] == "partial"
    assert coverage.public()["rerank"] == rerank_state


@pytest.mark.parametrize(
    ("ann_cap", "extra_eligible", "expected_count", "expected_coverage"),
    [(None, 0, 40, "complete"), (47, 0, 40, "complete"), (47, 90, 1, "partial")],
    ids=["ordinary-ann", "bounded-ann-underfill-recovery", "ann-underfill-over-exact-budget"],
)
def test_chroma_top_40_excludes_future_ephemeral_and_foreign_parents(
    tmp_path, monkeypatch, ann_cap, extra_eligible, expected_count, expected_coverage,
):
    monkeypatch.setenv("MEM0_TELEMETRY", "False")
    monkeypatch.setenv("ANONYMIZED_TELEMETRY", "False")
    from mem0.vector_stores.chroma import ChromaDB

    from fidelis.passage_index import configure_passage_index
    from fidelis.server import request_visibility

    user = "field-notes"
    early = "2026-01-01T12:00:00Z"
    late = "2026-03-01T12:00:00Z"
    calls = []

    def embed(*, model, input, truncate):
        assert truncate is False
        calls.append(len(input))
        return {
            "embeddings": [
                [1.0, 0.0] if "reservoir" in text or "echo" in text else [0.0, 1.0]
                for text in input
            ],
        }

    windows = OllamaWindows(SimpleNamespace(embed=embed), "fixture", model_revision="fixture")
    embedder = SimpleNamespace(fidelis_windows=windows, embed=windows.embed)
    store = ChromaDB(collection_name="hybrid-test", path=str(tmp_path / "store"))
    memory = SimpleNamespace(embedding_model=embedder, vector_store=store)
    index = configure_passage_index(memory)

    def payload(text, timestamp, namespace=user):
        return {"data": text, "user_id": namespace, "recorded_at": timestamp}

    rejected = (
        [(f"future-{i}", payload(f"future record {i}", late)) for i in range(70)]
        + [(f"ephemera-{i}", payload(f"scratch noise {i}", early)) for i in range(70)]
        + [(f"foreign-{i}", payload(f"foreign record {i}", early, "other")) for i in range(10)]
    )
    eligible = [
        (f"eligible-{i}", payload(f"durable record {i}", early))
        for i in range(65 + extra_eligible)
    ]
    store.insert(
        vectors=[[1.0, 0.0]] * len(rejected) + [[0.0, 1.0]] * len(eligible),
        payloads=[metadata for _, metadata in rejected + eligible],
        ids=[record_id for record_id, _ in rejected + eligible],
    )
    long_text = "echo from repeated long passage " * 4000 + "exact final evidence"
    long_payload = payload(long_text, early)
    memory.vector_store.insert(
        vectors=[windows.embed(long_text)], payloads=[long_payload], ids=["eligible-long"],
    )
    assert index.window_count("eligible-long", long_payload) > 20

    vector_reads = []
    if ann_cap is not None:
        query = store.collection.query
        read = store.collection.get

        def read_canonical(**kwargs):
            if "embeddings" in (kwargs.get("include") or []):
                assert kwargs["where"] == {"user_id": user}
                vector_reads.append(len(kwargs["ids"]))
            return read(**kwargs)

        def underfilled_query(**kwargs):
            # Reproduce the canonical Chroma HNSW failure observed with
            # duplicate vectors. Index scans still see the real scoped rows.
            kwargs["n_results"] = min(kwargs["n_results"], ann_cap)
            return query(**kwargs)

        monkeypatch.setattr(store.collection, "query", underfilled_query)
        monkeypatch.setattr(store.collection, "get", read_canonical)

    pointers = tmp_path / "pointers.json"
    pointers.write_text('{"ephemera_patterns":["^scratch noise"]}', encoding="utf-8")
    cfg = {"supersession_pointers_path": str(pointers)}
    calls.clear()
    with dense_coverage(request_visibility(cfg, "2026-02-01T00:00:00Z")) as coverage:
        hits, method = hybrid.recall_hybrid(memory, "reservoir", user, cfg, limit=40)

    assert len(hits) == len({hit["id"] for hit in hits}) == expected_count
    assert hits[0]["id"] == "eligible-long"
    assert hits[0]["text"] == long_text
    assert all(hit["id"].startswith("eligible-") for hit in hits)
    assert all(hit["metadata"]["recorded_at"] == early for hit in hits)
    assert method.endswith("|zero_llm")
    assert coverage.public()["query_coverage"] == expected_coverage
    if ann_cap is not None:
        assert vector_reads == ([] if extra_eligible else [206])
    assert max(calls) <= 16
    assert sum(calls) < 120


def test_exact_lexical_admission_retains_a_supplementary_result_without_overriding_cosine(
    monkeypatch,
):
    text = "Unrelated introduction. The code is not NZ-878-401."
    exact_start = text.index("The code")
    exact_span = {
        "start": exact_start, "end": len(text), "text": text[exact_start:], "source": "lexical",
    }
    semantic_span = {"start": 0, "end": exact_start, "text": text[:exact_start]}
    best = _row("semantic", "best semantic answer")
    unrelated = [_row(f"frequent-{i}", f"frequent query phrase {i}") for i in range(4)]
    first_run = [best, *unrelated, _row("exact", text, matched_spans=[semantic_span])]
    second_run = [
        _row(f"popular-{i}", f"common query wording {i}") for i in range(5)
    ] + [_row("exact", text, matched_spans=[exact_span])]
    monkeypatch.setattr(hybrid, "_build_subqueries", lambda *args: (["original", "extra"], False))
    monkeypatch.setattr(
        hybrid,
        "_pool_search",
        lambda memory, query, user_id, top_k: {
            "results": (first_run if query == "original" else second_run)[:top_k],
        },
    )
    monkeypatch.setattr(hybrid, "_bm25_available", lambda: False)
    monkeypatch.setattr(
        hybrid,
        "_embed_docs",
        lambda texts, cfg: [[0.0, 1.0] if item == text else [1.0, 0.0] for item in texts],
    )
    monkeypatch.setattr(hybrid, "_embed_queries", lambda texts, cfg: [[1.0, 0.0] for _ in texts])

    hits, method = hybrid.recall_hybrid(
        object(), "original", "field-notes", {"recall_limit": 6}, limit=2,
    )

    assert [item["id"] for item in hits] == ["semantic", "exact"]
    assert hits[1]["matched_spans"] == [exact_span, semantic_span]
    assert hits[1]["score"] == 0.0
    assert "lexical_exact" in method and "candidate_budget_exhausted" in method

    pool, _ = hybrid.recall_hybrid(
        object(), "original", "field-notes", {"recall_limit": 6}, limit=2, temporal_limit=2,
    )
    assert pool[:2] == hits
    assert len(pool) == len({item["id"] for item in pool}) == 6


@pytest.mark.parametrize("limiter", ["characters", "nominal_windows"])
def test_hybrid_reranks_other_records_when_a_parent_exceeds_its_budget(
    dense_pool, simple_rerank, monkeypatch, limiter,
):
    if limiter == "characters":
        monkeypatch.setattr(hybrid, "_MAX_DOCUMENT_ITEM_CHARS", 128)
    else:
        monkeypatch.setattr(hybrid, "_MAX_DOCUMENT_ITEM_WINDOWS", 2)
    records = [_row("giant", "giant " * 2000), _row("decoy"), _row("target", "relevant tail")]
    dense_pool(records)

    with dense_coverage() as coverage:
        hits, method = hybrid.recall_hybrid(object(), "reservoir", "field-notes", {}, limit=3)

    assert hits[1]["id"] == "target" and hits[1]["score"] == 1.0
    giant = next(hit for hit in hits if hit["id"] == "giant")
    assert giant["text"] == records[0]["memory"] and giant["score"] == records[0]["score"]
    assert giant["score_source"] == "admission"
    assert "|rerank_partial:2/3|" in method
    assert coverage.public()["rerank"] == "partial"


def test_hybrid_recovers_short_parents_after_one_document_splits_past_budget(
    dense_pool, monkeypatch,
):
    monkeypatch.setattr(hybrid, "_MAX_DOCUMENT_WINDOWS", 8)
    records = [_row("split", "recursive " * 80), _row("decoy"), _row("target", "relevant tail")]
    dense_pool(records)
    asked = []

    def embed(*, model, input, truncate):
        assert truncate is False
        asked.append(len(input))
        if any(len(text) > 64 for text in input):
            raise ResponseError("the input length exceeds the context length", 400)
        return {
            "embeddings": [
                [1.0, 0.0] if "reservoir" in text or "relevant tail" in text else [0.0, 1.0]
                for text in input
            ],
        }

    windows = OllamaWindows(SimpleNamespace(embed=embed), "fixture", model_revision="fixture")
    memory = SimpleNamespace(embedding_model=SimpleNamespace(fidelis_windows=windows))

    hits, method = hybrid.recall_hybrid(memory, "reservoir", "field-notes", {}, limit=3)

    assert hits[1]["id"] == "target" and hits[1]["score"] == 1.0
    assert "|rerank_partial:2/3|" in method
    assert sum(asked) < 100


@pytest.mark.parametrize("limit", [1, 2])
def test_partial_hybrid_preserves_the_best_admission_slot_at_low_k(
    dense_pool, simple_rerank, monkeypatch, limit,
):
    monkeypatch.setattr(hybrid, "_MAX_DOCUMENT_ITEM_CHARS", 100)
    long_text = "field notes " * 80 + "Complete survey outcome."
    dense_pool([
        _row("admitted-first", long_text, score=0.94),
        _row("decoy", score=0.42),
        _row("reranked-answer", "relevant tail", score=0.38),
    ])

    trace = RetrievalTrace("reservoir")
    hits, method = hybrid.recall_hybrid(
        object(), "reservoir", "field-notes", {}, limit=limit, trace=trace,
    )

    assert [hit["id"] for hit in hits] == ["admitted-first", "reranked-answer"][:limit]
    assert hits[0]["text"] == long_text and hits[0]["score"] == 0.94
    assert hits[0]["score_source"] == "admission"
    assert "|rerank_partial:2/3|" in method
    assert [row["final_rank"] for row in trace.candidates] == [2, 3]
    assert trace.events[-1]["status"] == "partial"


def test_hybrid_lexical_supplement_does_not_evict_a_pinned_admission_slot(
    dense_pool, simple_rerank, monkeypatch,
):
    monkeypatch.setattr(hybrid, "_MAX_DOCUMENT_ITEM_CHARS", 100)
    exact = "relevant tail"
    dense_pool([
        _row("first", "first admission " * 25),
        _row("second", "second admission " * 25),
        _row("lexical", exact, matched_spans=[
            {"start": 0, "end": len(exact), "text": exact, "source": "lexical"},
        ]),
    ])

    hits, method = hybrid.recall_hybrid(object(), "reservoir", "field-notes", {}, limit=2)

    assert [item["id"] for item in hits] == ["first", "second"]
    assert "|rerank_partial:1/3|" in method


def test_hybrid_lexical_supplement_fills_a_scored_slot_without_moving_an_admission(
    dense_pool, simple_rerank, monkeypatch,
):
    monkeypatch.setattr(hybrid, "_MAX_DOCUMENT_ITEM_CHARS", 100)
    exact = "Specific lexical evidence."
    dense_pool([
        _row("scored-first", "relevant tail"),
        _row("admitted-second", "second admission " * 25),
        _row("lexical", exact, matched_spans=[
            {"start": 0, "end": len(exact), "text": exact, "source": "lexical"},
        ]),
    ])

    hits, _ = hybrid.recall_hybrid(object(), "reservoir", "field-notes", {}, limit=2)

    assert [item["id"] for item in hits] == ["lexical", "admitted-second"]
