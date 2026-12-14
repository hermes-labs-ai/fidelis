"""The bounded evidence packet credits support visible to the caller."""

import hashlib

from fidelis.evidence_status import bound_mcp_envelope, build_evidence_envelope, compact_json


def _comparison(prior: dict) -> dict:
    return build_evidence_envelope(
        query="How did the gateway change from before to now?",
        result={
            "records": [
                {"id": "old", "metadata": {"source": "old log"}, **prior},
                {"id": "new", "metadata": {"source": "new log"}, "text": "Gateway now uses TLS."},
            ],
        },
    )


def test_bounded_evidence_keeps_exact_matching_tail_and_parent_identity():
    prefix = "A long unrelated café 🔎 note. " * 2000
    excerpt = "Previously the gateway used plaintext."
    text = prefix + excerpt
    span = {"start": len(prefix), "end": len(text), "text": excerpt, "may_support": ["current"]}
    envelope = _comparison({"text": text, "matched_spans": [span]})
    assert envelope["status"] == "supported_evidence"
    assert envelope["evidence"][0]["matched_spans"][0]["may_support"] == ["prior"]

    bounded = bound_mcp_envelope(envelope, max_bytes=4096)

    assert len(compact_json(bounded).encode("utf-8")) <= 4096
    assert bounded["status"] == "supported_evidence"
    assert bounded["covered_facets"] == ["prior", "current"]
    assert bounded["bounds"]["truncated"]
    old = bounded["evidence"][0]
    assert old["id"] == "old"
    assert old["text"] == old["raw_text"] == excerpt
    assert old["raw_text_span"] == {"start": len(prefix), "end": len(text)}
    assert old["raw_text_sha256"] == hashlib.sha256(text.encode()).hexdigest()
    assert old["raw_text_bytes"] == len(text.encode())
    assert not old["raw_text_complete"]
    assert envelope["evidence"][0]["raw_text"] == text


def test_bounded_evidence_removes_facets_supported_only_by_omitted_text():
    prefix = "A long unrelated note. " * 2000
    excerpt = "Previously the gateway used plaintext."
    text = prefix + excerpt
    bad_span = {"start": 0, "end": len(excerpt), "text": excerpt}
    envelope = _comparison({"text": text, "matched_spans": [bad_span]})
    assert envelope["status"] == "supported_evidence"
    assert envelope["evidence"][0]["matched_spans"] == []

    bounded = bound_mcp_envelope(envelope, max_bytes=4096)

    assert len(compact_json(bounded).encode("utf-8")) <= 4096
    assert bounded["status"] == "incomplete_evidence"
    assert bounded["covered_facets"] == ["current"]
    assert bounded["missing_facets"] == ["prior"]
    old = bounded["evidence"][0]
    assert old["may_support"] == []
    assert excerpt not in old["raw_text"]
    assert text.startswith(old["raw_text"])


def test_bounded_evidence_removes_facet_when_its_matched_span_also_needs_clipping():
    prefix = "Unrelated note. " * 2000
    excerpt = "Details. " * 320 + "Previously the gateway used plaintext."
    text = prefix + excerpt
    span = {"start": len(prefix), "end": len(text), "text": excerpt}
    envelope = _comparison({"text": text, "matched_spans": [span]})

    bounded = bound_mcp_envelope(envelope, max_bytes=4096)

    assert bounded["status"] == "incomplete_evidence"
    assert bounded["covered_facets"] == ["current"]
    old = bounded["evidence"][0]
    assert old["may_support"] == []
    assert old["raw_text_span"]["start"] == len(prefix)
    assert old["raw_text"] == text[len(prefix):old["raw_text_span"]["end"]]


def test_query_coverage_is_preserved_when_mcp_evidence_cannot_fit():
    coverage = {"query_coverage": "partial", "candidate_search": "candidate_budget_exhausted"}
    envelope = build_evidence_envelope(
        query="What changed at the gateway?",
        result={
            "retrieval_coverage": coverage,
            "records": [{"id": "record", "text": "Gateway went live.", "metadata": {"source": "x" * 5000}}],
        },
    )

    bounded = bound_mcp_envelope(envelope, max_bytes=4096)

    assert envelope["retrieval_coverage"] == bounded["retrieval_coverage"] == coverage
    assert bounded["status"] == "degraded_evidence"
    assert bounded["evidence"] == []
    assert len(compact_json(bounded).encode("utf-8")) <= 4096


def test_candidate_budget_exhaustion_keeps_an_empty_result_incomplete():
    result = {"records": [], "retrieval_coverage": {"candidate_search": "candidate_budget_exhausted"}}

    envelope = build_evidence_envelope(query="How did the gateway change from before to now?", result=result)

    assert envelope["status"] == "incomplete_evidence"
    assert envelope["missing_facets"] == ["prior", "current"]


def test_hidden_support_yields_incomplete_even_when_no_visible_facet_remains():
    text = "Generic log notes. " * 2000 + "Previously the gateway used plaintext."
    envelope = build_evidence_envelope(
        query="How did the gateway change from before to now?",
        result={"records": [{"id": "old", "text": text, "metadata": {"source": "old log"}}]},
    )
    assert envelope["covered_facets"] == ["prior"]

    bounded = bound_mcp_envelope(envelope, max_bytes=4096)

    assert bounded["status"] == "incomplete_evidence"
    assert bounded["covered_facets"] == []
    assert bounded["missing_facets"] == ["prior", "current"]
