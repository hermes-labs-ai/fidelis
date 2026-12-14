"""Regressions for semantically or lexically significant admitted passages."""

from types import SimpleNamespace

from ollama import ResponseError

from fidelis import recall_b
from fidelis.embedding_windows import OllamaWindows
from fidelis.passage_index import dense_coverage, note_dense_status


def _windows():
    def embed(*, model, input, truncate):
        assert truncate is False
        return {
            "embeddings": [
                [1.0, 0.0] if text in {"reservoir", "A14-ZXZ-48"} or "winter refuge" in text
                else [0.0, 1.0]
                for text in input
            ],
        }

    return OllamaWindows(SimpleNamespace(embed=embed), "fixture", model_revision="fixture")


def _span(text, start, end, **metadata):
    return {"start": start, "end": end, "text": text[start:end], **metadata}


def test_recall_b_scores_the_alternate_matched_passage(monkeypatch):
    early = "Field office introduction."
    late = "The deepest limestone formation is the winter refuge."
    text = early + " Body omitted from evidence. " + late
    spans = [_span(text, 0, len(early)), _span(text, text.index(late), len(text))]
    raw = {"id": "late", "memory": text, "score": 0.5, "matched_spans": spans}
    monkeypatch.setattr(recall_b, "_pool_search", lambda *args: {"results": [raw]})
    memory = SimpleNamespace(embedding_model=SimpleNamespace(fidelis_windows=_windows()))

    hits, _ = recall_b.recall_b(memory, "reservoir", "field-notes", {}, limit=5)

    assert hits == [{"id": "late", "text": text, "score": 1.0, "matched_spans": spans}]


def test_recall_b_cosine_floor_keeps_verified_exact_lexical_evidence(monkeypatch):
    text = "The expedition permit is A14-ZXZ-48."
    span = _span(text, 0, len(text), source="lexical")
    rows = [
        {"id": "ordinary", "memory": "Unrelated notes.", "score": 0.5},
        {
            "id": "exact", "memory": text, "score": 0.3, "score_source": "lexical",
            "matched_spans": [span],
        },
    ]
    monkeypatch.setattr(recall_b, "_pool_search", lambda *args: {"results": rows})
    memory = SimpleNamespace(embedding_model=SimpleNamespace(fidelis_windows=_windows()))

    hits, method = recall_b.recall_b(memory, "A14-ZXZ-48", "field-notes", {}, limit=5)

    assert hits == [{"id": "exact", "text": text, "score": 0.0, "matched_spans": [span]}]
    assert method.startswith("decompose_")


def _recall_with_rows(monkeypatch, rows, client=None):
    def pool_search(*args):
        note_dense_status("ok")
        return {"results": rows}

    monkeypatch.setattr(recall_b, "_pool_search", pool_search)
    windows = (
        _windows() if client is None
        else OllamaWindows(SimpleNamespace(embed=client), "fixture", model_revision="fixture")
    )
    return SimpleNamespace(embedding_model=SimpleNamespace(fidelis_windows=windows))


def test_malformed_span_does_not_abandon_scored_parents_or_leak_fake_evidence(monkeypatch):
    bad_text = "Canonical record with an unverifiable match."
    forged = {"start": 0, "end": 5, "text": "FAKE!", "source": "lexical"}
    rows = [
        {
            "id": "invalid", "memory": bad_text, "score": 0.91,
            "matched_spans": [forged], "score_source": "lexical",
        },
        {"id": "decoy", "memory": "Unrelated records.", "score": 0.95},
        {"id": "answer", "memory": "A winter refuge beside the reservoir.", "score": 0.3},
    ]
    embedded = []

    def embed(*, model, input, truncate):
        assert truncate is False
        embedded.extend(input)
        return {
            "embeddings": [
                [1.0, 0.0] if "reservoir" in text else [0.0, 1.0] for text in input
            ],
        }

    memory = _recall_with_rows(monkeypatch, rows, embed)
    with dense_coverage() as coverage:
        hits, method = recall_b.recall_b(memory, "reservoir", "field-notes", {}, limit=3)

    assert hits[1]["id"] == "answer" and hits[1]["score"] == 1.0
    parent = next(hit for hit in hits if hit["id"] == "invalid")
    assert parent == {
        "id": "invalid", "text": bad_text, "score": 0.91, "score_source": "admission",
        "rerank_status": "invalid_span",
    }
    assert bad_text not in embedded and forged["text"] not in embedded
    assert method.endswith("|rerank_partial:2/3")
    assert coverage.public()["rerank"] == "partial"
    assert coverage.public()["query_coverage"] == "partial"
    assert rows[0]["matched_spans"] == [forged]


def test_window_budget_reranks_fit_records_instead_of_abandoning_long_pool(monkeypatch):
    rows = [
        {"id": f"bulk-{i}", "memory": f"Ordinary field record {i}. " + "filler " * 1_500, "score": 0.5}
        for i in range(99)
    ]
    rows.append({"id": "target", "memory": "The winter refuge.", "score": 0.2})
    embedded = []

    def embed(*, model, input, truncate):
        assert truncate is False
        embedded.extend(input)
        return {
            "embeddings": [
                [1.0, 0.0] if text in {"reservoir", "The winter refuge."} else [0.0, 1.0]
                for text in input
            ],
        }

    memory = _recall_with_rows(monkeypatch, rows, embed)
    with dense_coverage() as coverage:
        hits, method = recall_b.recall_b(memory, "reservoir", "field-notes", {}, limit=100)

    assert hits[0] == {"id": "target", "text": "The winter refuge.", "score": 1.0}
    assert len(hits) == 100
    assert any(hit.get("score_source") == "admission" for hit in hits)
    assert method.split("|")[1].startswith("rerank_partial:")
    assert coverage.public()["rerank"] == "partial"
    assert len(embedded) <= recall_b._MAX_RERANK_WINDOWS


def test_one_parent_with_unexpected_context_splits_leaves_other_parents_ranked(monkeypatch):
    monkeypatch.setattr(recall_b, "_MAX_RERANK_WINDOWS", 8)
    rows = [
        {"id": "large", "memory": "recursive " * 70, "score": 0.7},
        {"id": "decoy", "memory": "Unrelated notes.", "score": 0.6},
        {"id": "answer", "memory": "The winter refuge.", "score": 0.2},
    ]
    requests = []

    def embed(*, model, input, truncate):
        assert truncate is False
        requests.append(len(input))
        if any(len(text) > 64 for text in input):
            raise ResponseError("the input length exceeds the context length", 400)
        return {
            "embeddings": [
                [1.0, 0.0] if text in {"reservoir", "The winter refuge."} else [0.0, 1.0]
                for text in input
            ],
        }

    memory = _recall_with_rows(monkeypatch, rows, embed)
    hits, method = recall_b.recall_b(memory, "reservoir", "field-notes", {}, limit=3)

    assert hits[1]["id"] == "answer" and hits[1]["score"] == 1.0
    assert method.endswith("|rerank_partial:2/3")
    assert next(hit for hit in hits if hit["id"] == "large")["score_source"] == "admission"
    assert sum(requests) < 100


def test_cosine_floor_only_rejects_assessed_weak_records(monkeypatch):
    oversized = {"id": "large", "memory": "filler " * 1_500, "score": 0.6}
    weak = {"id": "weak", "memory": "An unrelated ordinary record.", "score": 0.5}
    monkeypatch.setattr(recall_b, "_MAX_PARENT_WINDOWS", 2)
    memory = _recall_with_rows(monkeypatch, [oversized, weak])

    hits, method = recall_b.recall_b(memory, "reservoir", "field-notes", {}, limit=3)

    assert hits == [{
        "id": "large", "text": oversized["memory"], "score": 0.6,
        "score_source": "admission",
    }]
    assert method.endswith("|rerank_partial:1/2")


def test_later_probe_retains_same_parent_exact_lexical_evidence(monkeypatch):
    opening = "The field office recorded the weather."
    late = " The expedition permit is A14-ZXZ-48."
    canonical = opening + late
    dense_span = _span(canonical, 0, len(opening))
    lexical_span = _span(canonical, len(opening), len(canonical), source="lexical")
    stale = "An obsolete version using a different permit number."
    probes = {
        "original": [
            {"id": "a", "memory": canonical, "score": 0.88, "matched_spans": [dense_span]},
            {"id": "b", "memory": "Unrelated record.", "score": 0.2},
        ],
        "exact": [{
            "id": "a", "memory": canonical, "score": 0.42, "score_source": "lexical",
            "matched_spans": [lexical_span, dense_span],
        }],
        "stale": [{
            "id": "a", "memory": stale, "score": 0.1, "score_source": "lexical",
            "matched_spans": [_span(stale, 0, len(stale), source="lexical")],
        }],
    }
    monkeypatch.setattr(recall_b, "_build_subqueries", lambda *args: (list(probes), False))
    monkeypatch.setattr(
        recall_b, "_pool_search", lambda memory, query, *args: {"results": probes[query]},
    )
    memory = SimpleNamespace(embedding_model=SimpleNamespace(fidelis_windows=_windows()))

    hits, method = recall_b.recall_b(memory, "A14-ZXZ-48", "field-notes", {}, limit=5)

    assert hits == [{
        "id": "a", "text": canonical, "score": 0.0, "matched_spans": [lexical_span, dense_span],
    }]
    assert method == "decompose_3"


def test_actual_query_splits_apply_pair_budget_to_complete_parent_groups(monkeypatch):
    query = "Context from the field station. " * 7 + "reservoir"
    rows = [
        {"id": "first", "memory": "The winter refuge in the limestone.", "score": 0.7},
        {"id": "second", "memory": "The winter refuge by a cave.", "score": 0.6},
        {"id": "third", "memory": "The winter refuge below water.", "score": 0.5},
    ]

    def embed(*, model, input, truncate):
        assert truncate is False
        if any(len(text) > 64 for text in input):
            raise ResponseError("the input length exceeds the context length", 400)
        return {
            "embeddings": [
                [1.0, 0.0] if "reservoir" in text or "winter refuge" in text else [0.0, 1.0]
                for text in input
            ],
        }

    memory = _recall_with_rows(monkeypatch, rows, embed)
    windows = memory.embedding_model.fidelis_windows
    [query_windows] = windows.embed_many([query])
    assert len(query_windows) > 1
    monkeypatch.setattr(recall_b, "_MAX_RERANK_PAIRS", 2 * len(query_windows))

    hits, method = recall_b.recall_b(memory, query, "field-notes", {}, limit=3)

    assert [(hit["id"], hit["score"]) for hit in hits] == [
        ("first", 1.0), ("second", 1.0), ("third", 0.5),
    ]
    assert hits[2]["score_source"] == "admission"
    assert method.endswith("|rerank_partial:2/3")


def test_probe_merge_caps_spans_and_keeps_exact_lexical_offsets_first(monkeypatch):
    text = "First; second; permit code XX-78."
    first = _span(text, 0, 5)
    second = _span(text, 7, 13)
    start = text.index("permit")
    exact = _span(text, start, len(text), source="lexical")
    ordinary = {"id": "one", "text": text, "score": 0.8, "matched_spans": [first, second]}
    late = {
        "id": "one", "text": text, "score": 0.3, "score_source": "lexical",
        "matched_spans": [exact, first],
    }
    monkeypatch.setattr(recall_b, "_MAX_PARENT_SPANS", 2)

    [hit] = recall_b._rrf_merge([[ordinary], [late]], limit=1)

    assert hit["matched_spans"] == [exact, first]
    assert hit["rerank_status"] == "evidence_budget"
    assert hit["score"] == 0.8
    assert ordinary["matched_spans"] == [first, second]


def test_recall_b_preserves_unscored_top_admission_at_low_k(monkeypatch):
    monkeypatch.setattr(recall_b, "_MAX_PARENT_WINDOWS", 2)
    text = "early field notes " * 1_000 + "The original winter refuge."
    memory = _recall_with_rows(monkeypatch, [
        {"id": "admitted-first", "memory": text, "score": 0.94},
        {"id": "scored-answer", "memory": "A winter refuge.", "score": 0.35},
        {"id": "third", "memory": "An unrelated site.", "score": 0.31},
    ])

    hits, method = recall_b.recall_b(memory, "reservoir", "field-notes", {}, limit=2)

    assert [(item["id"], item["score"]) for item in hits] == [
        ("admitted-first", 0.94), ("scored-answer", 1.0),
    ]
    assert hits[0]["score_source"] == "admission"
    assert method.endswith("|rerank_partial:1/2")
