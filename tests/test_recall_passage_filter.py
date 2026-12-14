"""Regression tests for canonical parent identity and optional recall filtering."""

from __future__ import annotations

import importlib
import io
import json

import pytest

recall = importlib.import_module("fidelis.recall")


def _span(text, start, end):
    return {"start": start, "end": end, "text": text[start:end]}


def test_recall_preserves_different_parent_outcomes_with_the_same_match(monkeypatch):
    template = " ".join(f"Checkpoint {i} has an independently verified record." for i in range(24))
    approved = template + "\nThe release was approved."
    rejected = template + "\nThe release was rejected."
    records = [
        {"id": "approved", "text": approved, "matched_spans": [_span(approved, 0, len(template))]},
        {"id": "rejected", "text": rejected, "matched_spans": [_span(rejected, 0, len(template))]},
    ]
    monkeypatch.setattr(
        recall, "_stage1",
        lambda *args, **kwargs: ([*records, dict(records[0])], "fixture"),
    )

    hits, method = recall.recall(object(), "Who verified the report?", "notebook", {})

    assert hits == records
    assert method == "fixture|fallback_no_endpoint"


def test_recall_still_collapses_legacy_near_copy_preambles(monkeypatch):
    body = "Confirm the workspace restore and verify the incoming package hash."
    records = [
        {"id": "new", "text": f"[user] SESSION 2026-01-03 CONTINUITY: {body}"},
        {"id": "copy", "text": f"[assistant] SESSION 2026-01-02 CONTINUITY: {body}"},
        {"id": "different", "text": "The garden allotment is open on Saturdays."},
    ]
    monkeypatch.setattr(recall, "_stage1", lambda *args, **kwargs: (records, "fixture"))

    hits, _ = recall.recall(object(), "workspace restore", "notebook", {})

    assert [hit["id"] for hit in hits] == ["new", "different"]


@pytest.mark.parametrize("native", [False, True])
def test_opt_in_filter_receives_complete_matching_passages_and_returns_raw_parent(
    monkeypatch, native,
):
    prefix = "CANONICAL PREFIX OUTSIDE THE MATCH. " * 80
    support = 'The owner classified the report "ready for transfer".'
    passage = "é" * 1_580 + "\n" + support + " " + "p" * 345
    off_scope = "PRIVATE BRIDGE BETWEEN THE RANGES"
    second_passage = "A second independent excerpt."
    canonical = prefix + passage + off_scope + second_passage
    first_end = len(prefix) + len(passage)
    candidate = {
        "id": "late",
        "text": canonical,
        "matched_spans": [
            _span(canonical, len(prefix), first_end),
            _span(canonical, first_end + len(off_scope), len(canonical)),
        ],
    }
    unrelated = {"id": "unrelated", "text": "An unrelated summary."}
    calls = []

    def transport(request, *, timeout):
        calls.append(request.full_url)
        body = json.loads(request.data)
        system, user = (message["content"] for message in body["messages"])
        assert len((system + user).encode("utf-8")) <= recall._FILTER_PROMPT_BYTES
        assert prefix.rstrip() not in user and "CANONICAL PREFIX" not in user
        assert off_scope not in user
        assert json.dumps(passage, ensure_ascii=False) in user
        assert json.dumps(second_passage, ensure_ascii=False) in user
        assert f"(chars {len(prefix)}:{first_end})" in user
        assert f"(chars {first_end + len(off_scope)}:{len(canonical)})" in user
        if native:
            return io.BytesIO(b'{"message":{"content":"[2]"}}')
        return io.BytesIO(b'{"choices":[{"message":{"content":"[2]"}}]}')

    monkeypatch.setattr(recall.urllib.request, "urlopen", transport)
    cfg = {
        "filter_endpoint": "http://127.0.0.1:11434" if native else "http://unused.invalid",
        "filter_model": "qwen3" if native else "fixture",
    }
    hits, method = recall._filter("How was it classified?", [unrelated, candidate], cfg)

    assert calls == [
        "http://127.0.0.1:11434/api/chat" if native
        else "http://unused.invalid/v1/chat/completions"
    ]
    assert hits[0] is candidate
    assert hits[0]["text"] == canonical
    assert method == "filter"


@pytest.mark.parametrize("reason", ["budget", "invalid_span", "long_query"])
def test_filter_keeps_ranked_candidates_when_evidence_cannot_be_sent(monkeypatch, reason):
    text = "🌱" * 300 + "Late field evidence."
    span = _span(text, 0, len(text))
    query = "What field evidence was recorded?"
    if reason == "budget":
        monkeypatch.setattr(recall, "_FILTER_PROMPT_BYTES", 1_024)
    elif reason == "invalid_span":
        span["text"] = "Incorrect text asserted by a stale span."
    else:
        query *= 2_000
    candidates = [{"id": "match", "text": text, "matched_spans": [span]}]

    def no_transport(*args, **kwargs):
        pytest.fail("The optional filter must not receive an incomplete evidence set")

    monkeypatch.setattr(recall.urllib.request, "urlopen", no_transport)
    hits, method = recall._filter(query, candidates, {"filter_endpoint": "http://unused.invalid"})

    assert hits is candidates
    assert method == ("fallback_invalid_span" if reason == "invalid_span" else "fallback_filter_budget")


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("reply", ["[2]", "[]", "invalid"])
def test_opt_in_filter_assesses_one_bounded_subset_and_retains_unseen_ranks(
    monkeypatch, native, reply,
):
    monkeypatch.setattr(recall, "_FILTER_PROMPT_BYTES", 1_024)
    overlong = "🌿" * 400 + "opaque retained match"
    oversized = {
        "id": "large", "text": overlong,
        "matched_spans": [_span(overlong, 0, len(overlong))],
    }
    kept = {"id": "closer", "text": "The approval was conditional."}
    candidates = [{"id": "irrelevant", "text": "An unrelated routine."}, oversized, kept]
    calls = []

    def transport(request, *, timeout):
        calls.append(request.full_url)
        body = json.loads(request.data)
        system, user = (item["content"] for item in body["messages"])
        assert len((system + user).encode()) <= 1_024
        assert "opaque retained match" not in user
        assert "[1] An unrelated routine." in user
        assert "[2] The approval was conditional." in user
        if native:
            return io.BytesIO(json.dumps({"message": {"content": reply}}).encode())
        assert body["max_tokens"] == 150
        return io.BytesIO(json.dumps({
            "choices": [{"message": {"content": reply}}],
        }).encode())

    monkeypatch.setattr(recall.urllib.request, "urlopen", transport)
    cfg = {
        "filter_endpoint": "http://127.0.0.1:11434" if native else "http://unused.invalid",
        "filter_model": "qwen3" if native else "fixture",
    }
    hits, method = recall._filter("What was approved?", candidates, cfg)

    assert len(calls) == 1
    if reply == "invalid":
        assert hits is candidates
        assert method == "fallback_parse_error"
    else:
        assert hits == ([kept, oversized] if reply == "[2]" else [oversized])
        assert method == "filter|llm_candidates_partial:2/3"


def test_default_filter_budget_still_filters_several_complete_2k_passages(monkeypatch):
    records = []
    for index in range(5):
        first = f"First passage of record {index}. " + ("a" * 2_000)
        second = f"Second passage of record {index}. " + ("b" * 2_000)
        gap = "off-scope bridge"
        text = first + gap + second
        records.append({
            "id": str(index), "text": text,
            "matched_spans": [_span(text, 0, len(first)), _span(text, len(first + gap), len(text))],
        })
    calls = []

    def transport(request, *, timeout):
        calls.append(request.full_url)
        messages = json.loads(request.data)["messages"]
        prompt = "".join(item["content"] for item in messages)
        assert len(prompt.encode()) <= 16_384
        assert "off-scope bridge" not in prompt
        assert "First passage of record 2." in prompt and "Second passage of record 2." in prompt
        assert "First passage of record 3." not in prompt
        return io.BytesIO(b'{"choices":[{"message":{"content":"[3]"}}]}')

    monkeypatch.setattr(recall.urllib.request, "urlopen", transport)
    monkeypatch.setattr(recall, "_stage1", lambda *args, **kwargs: (records, "fixture"))
    hits, method = recall.recall(
        object(), "What were the outcomes?", "notebook",
        {"filter_endpoint": "http://unused.invalid"},
    )

    assert hits == records[2:]
    assert len(calls) == 1
    assert method == "fixture|filter|llm_candidates_partial:3/5"


def test_sanitized_malformed_match_does_not_grant_canonical_preview_to_optional_model(
    monkeypatch,
):
    withheld = {
        "id": "invalid", "text": "Canonical preview outside the original match.",
        "rerank_status": "invalid_span", "score_source": "admission",
    }
    assessed = {"id": "valid", "text": "The finding was approved."}
    calls = []

    def transport(request, *, timeout):
        calls.append(request.full_url)
        body = json.loads(request.data)
        user = body["messages"][1]["content"]
        assert assessed["text"] in user and withheld["text"] not in user
        return io.BytesIO(b'{"choices":[{"message":{"content":"[1]"}}]}')

    monkeypatch.setattr(recall.urllib.request, "urlopen", transport)
    monkeypatch.setattr(
        recall, "_stage1", lambda *args, **kwargs: ([withheld, assessed], "fixture|rerank_partial:1/2"),
    )
    hits, method = recall.recall(
        object(), "What was found?", "notebook", {"filter_endpoint": "http://unused.invalid"},
    )

    assert hits == [withheld, assessed]
    assert method == "fixture|rerank_partial:1/2|filter|llm_candidates_partial:1/2"
    assert len(calls) == 1
