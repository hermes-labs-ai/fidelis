import hashlib
import json
import threading
import urllib.request
from http.server import HTTPServer

import pytest

from fidelis import mcp_server, server
from fidelis.evidence_status import FEATURE_ENV
from fidelis.passage_index import note_dense_status


@pytest.fixture
def post(monkeypatch):
    monkeypatch.setenv("FIDELIS_RETRIEVAL_TELEMETRY", "0")
    monkeypatch.setattr(server, "temporal_index", lambda: None)
    cfg = {
        "user_id": "agent",
        "ephemera_filter": False,
        "supersession_pointers_path": None,
    }
    with HTTPServer(("127.0.0.1", 0), server.make_handler(object(), cfg)) as httpd:
        worker = threading.Thread(target=httpd.serve_forever)
        worker.start()

        def send(path, **payload):
            request = urllib.request.Request(
                f"http://127.0.0.1:{httpd.server_port}{path}",
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(request, timeout=5) as response:
                return json.load(response)

        try:
            yield send
        finally:
            httpd.shutdown()
            worker.join(timeout=5)


@pytest.mark.parametrize("structured", [False, True])
def test_orient_preserves_as_of_and_incomplete_source_coverage(post, monkeypatch, structured):
    monkeypatch.setenv(FEATURE_ENV, "1" if structured else "0")
    hits = [
        {
            "id": "atlas-future",
            "text": "The Atlas build switched to a new relay.",
            "recorded_at": "2026-12-10T10:00:00Z",
            "source_pointer": "local://atlas/future",
            "score": 0.99,
        },
        {
            "id": "atlas-past",
            "text": "The Atlas build uses a permanent relay.",
            "recorded_at": "2026-12-08T10:00:00Z",
            "source_pointer": "local://atlas/past",
            "score": 0.7,
        },
    ]

    def hybrid(*args, **kwargs):
        note_dense_status("ok")
        note_dense_status("failed")
        return hits, "synthetic_hybrid"

    monkeypatch.setattr(server, "do_recall_hybrid", hybrid)
    result = post(
        "/orient", text="Tell me about the Atlas build relay", automatic=False,
        limit=1, as_of="2026-12-09T10:00:00Z",
    )
    assert result["retrieval_coverage"]["query_coverage"] == "partial"
    assert result["retrieval_coverage"]["failed_probes"] == 1
    if structured:
        assert result["status"] == "degraded_evidence"
        assert result["source_health"][0]["state"] == "degraded_fallback"
        records = result["evidence"]
    else:
        assert result["retrieval_status"] == "degraded_evidence"
        records = result["records"]
        assert result["memories"] == records
    assert [record["id"] for record in records] == ["atlas-past"]


@pytest.mark.parametrize("structured", [False, True])
@pytest.mark.parametrize("failure", ["failed", "sparse_failed", "sparse_incomplete", "passage_unavailable"])
def test_orient_failed_search_does_not_look_like_a_healthy_miss(
    post, monkeypatch, structured, failure,
):
    monkeypatch.setenv(FEATURE_ENV, "1" if structured else "0")

    def hybrid(*args, **kwargs):
        if failure != "failed":
            note_dense_status("ok")
        note_dense_status(failure)
        return [], "no_candidates"

    monkeypatch.setattr(server, "do_recall_hybrid", hybrid)
    result = post("/orient", text="Tell me about the Atlas build relay", automatic=False)
    coverage = result["retrieval_coverage"]
    assert coverage["query_coverage"] == ("failed" if failure == "failed" else "partial")
    if failure == "failed":
        assert coverage["failed_probes"] > 0
    else:
        assert coverage["failed_probes"] == 0
        if failure == "passage_unavailable":
            assert coverage["passage_search"] == "unavailable"
        else:
            assert coverage["sparse_search"] == failure.removeprefix("sparse_")
    if structured:
        assert result["status"] == "degraded_evidence"
        expected_state = "error" if failure == "failed" else "degraded_fallback"
        assert result["source_health"][0]["state"] == expected_state
        assert result["evidence"] == []
    else:
        assert result["retrieval_status"] == "degraded_evidence"
        assert result["memories"] == []


@pytest.mark.parametrize("structured", [False, True])
def test_orient_candidate_cap_cannot_look_like_a_healthy_miss(post, monkeypatch, structured):
    monkeypatch.setenv(FEATURE_ENV, "1" if structured else "0")

    def hybrid(*args, **kwargs):
        note_dense_status("candidate_budget_exhausted")
        return [], "no_candidates"

    monkeypatch.setattr(server, "do_recall_hybrid", hybrid)
    result = post("/orient", text="Tell me about the Atlas build relay", automatic=False)
    assert result["retrieval_coverage"]["candidate_search"] == "candidate_budget_exhausted"
    status = result["status"] if structured else result["retrieval_status"]
    assert status == "incomplete_evidence"


@pytest.mark.parametrize(
    "contradiction_status",
    [
        "failed", "canonical_embedding_incompatible", "sparse_failed", "sparse_incomplete",
        "passage_unavailable",
        "candidate_budget_exhausted", "sparse_budget_exhausted",
    ],
)
def test_inquiry_reports_failed_or_bounded_contradiction_search(
    post, monkeypatch, contradiction_status,
):
    prefix = "Atlas build receipt. " * 4_000
    excerpt = "The Atlas build completed."
    text = prefix + excerpt
    match = {"start": len(prefix), "end": len(text), "text": excerpt}

    def hybrid(*args, evidence_needs, **kwargs):
        if "contradiction" in evidence_needs:
            if contradiction_status.startswith("sparse_") or contradiction_status in (
                "canonical_embedding_incompatible", "passage_unavailable",
            ):
                note_dense_status("ok")
            note_dense_status(contradiction_status)
            return [], "no_candidates"
        note_dense_status("ok")
        return [{
            "id": "atlas-build-receipt",
            "text": text,
            "score": 0.91,
            "source_pointer": "local://atlas/build",
            "metadata": {"source": "build-output"},
            "matched_spans": [match],
        }], "synthetic_hybrid"

    monkeypatch.setattr(server, "do_recall_hybrid", hybrid)
    result = post(
        "/inquire", query="Confirm the Atlas build completed", include_trace=False,
        policy={"maximum_passes": 2},
    )
    assert "trace" not in result
    checks = result["structural_sufficiency"]["checks"]
    assert result["retrieval_coverage"]["query_coverage"] == "partial"
    if not contradiction_status.endswith("budget_exhausted"):
        assert checks["contradiction_searched"] is False
        assert result["stop_reason"] == "retrieval_incomplete"
        assert result["disposition"] == "partial_evidence"
    else:
        assert checks["contradiction_searched"] is True
        assert result["stop_reason"] == "structurally_sufficient"
        if contradiction_status == "sparse_budget_exhausted":
            assert result["retrieval_coverage"]["sparse_search"] == "budget_exhausted"
        else:
            assert result["retrieval_coverage"]["candidate_search"] == "candidate_budget_exhausted"
    record, = result["records"]
    assert record["text"] == text
    assert record["matched_spans"] == [match]
    assert record["text_sha256"] == hashlib.sha256(text.encode()).hexdigest()

    packet = mcp_server._bound_inquiry_mcp_result(result, max_bytes=8_192)
    projected, = packet["records"]
    assert projected["text"] == excerpt
    assert projected["record_id"] == record["record_id"]
    assert projected["raw_text_span"] == {"start": len(prefix), "end": len(text)}
    assert projected["text_sha256"] == record["text_sha256"]
    assert projected["text_complete"] is False
    assert packet["structural_sufficiency"]["sufficient"] is False
    assert "primary_evidence" in packet["structural_sufficiency"]["required_missing"]


def test_inquiry_mcp_recomputes_metadata_before_accepting_a_clipped_packet():
    prefix = "Atlas receipt. " * 200
    claim = "The Atlas build completed. "
    excerpt = claim + "e" * 350
    text = prefix + excerpt
    digest = hashlib.sha256(text.encode()).hexdigest()
    roles = ["direct_support", "primary_evidence"]
    result = {
        "ask": {"raw_ask": claim, "operation": "verify_claim"},
        "policy": {"required_evidence_roles": roles},
        "records": [{
            "record_id": "atlas-build-receipt",
            "source_pointer": "local://atlas/build",
            "text": text,
            "text_sha256": digest,
            "evidence_roles": roles,
            "matched_spans": [{"start": len(prefix), "end": len(text), "text": excerpt}],
        }],
        "covered_roles": roles,
        "missing_roles": [],
        "structural_sufficiency": {"sufficient": True, "checks": {}, "required_missing": []},
        "disposition": "supported_evidence",
        "stop_reason": "structurally_sufficient",
        "guidance": "Full.",
    }

    packet = mcp_server._bound_inquiry_mcp_result(result, max_bytes=1_200)

    assert len(mcp_server.compact_json(packet).encode()) <= 1_200
    assert packet["mcp_bounds"]["fail_closed"] is False
    assert packet["structural_sufficiency"]["sufficient"] is False
    record, = packet["records"]
    assert record["record_id"] == "atlas-build-receipt"
    assert record["text_sha256"] == digest
    assert record["text"].startswith(claim)
    assert len(record["text"]) < len(excerpt)
    start, end = record["raw_text_span"]["start"], record["raw_text_span"]["end"]
    assert start == len(prefix)
    assert record["text"] == text[start:end]


@pytest.mark.parametrize("dense_status", ["failed", "candidate_budget_exhausted"])
def test_inquiry_distinguishes_unavailable_search_from_exhausted_candidates(
    post, monkeypatch, dense_status,
):
    def hybrid(*args, **kwargs):
        note_dense_status(dense_status)
        return [], "no_candidates"

    monkeypatch.setattr(server, "do_recall_hybrid", hybrid)
    result = post("/inquire", query="Confirm the Atlas build completed")
    assert result["disposition"] == "abstain"
    assert result["stop_reason"] == (
        "retrieval_unavailable" if dense_status == "failed" else "candidate_budget_exhausted"
    )


def test_public_mcp_failed_search_is_an_error(monkeypatch):
    monkeypatch.setattr(mcp_server, "_http_post", lambda *args, **kwargs: {
        "memories": [], "retrieval_coverage": {"query_coverage": "failed"},
    })
    result = mcp_server._handle({
        "id": 1, "method": "tools/call",
        "params": {"name": "fidelis_recall", "arguments": {"query": "Atlas relay"}},
    })["result"]
    assert result["isError"] is True
    assert "search failed" in result["content"][0]["text"]


def test_public_mcp_labels_candidate_caps_and_unverified_legacy_coverage(monkeypatch):
    monkeypatch.setattr(mcp_server, "_http_post", lambda *args, **kwargs: {
        "memories": [], "retrieval_coverage": {
            "query_coverage": "partial",
            "candidate_search": "candidate_budget_exhausted",
            "historical_index": "legacy_unverified",
        },
    })
    result = mcp_server._tool_fidelis_recall({"query": "Atlas relay", "mode": "thorough"})
    assert "bounded search" in result
    assert "candidate budget" in result
    assert "Historical embedding coverage is unverified" in result


def test_public_mcp_keeps_late_matched_evidence_within_its_byte_cap(monkeypatch):
    prefix = "🪴" * 20_000
    excerpt = "The relevant relay is at site 18."
    text = prefix + excerpt
    monkeypatch.setattr(mcp_server, "_http_post", lambda *args, **kwargs: {"memories": [{
        "id": "atlas-relay",
        "text": text,
        "matched_spans": [{"start": len(prefix), "end": len(text), "text": excerpt}],
    }]})
    result = mcp_server._tool_fidelis_recall({"query": "Atlas relay"})
    assert len(result.encode()) <= mcp_server.MCP_MAX_BYTES
    assert excerpt in result
    assert "matched span at offset 20000" in result
    assert "id=atlas-relay" in result and "fidelis_get" in result


@pytest.mark.parametrize("role", ["rationale", "trigger"])
def test_clipped_packet_preserves_visible_reason_for_a_decision(role):
    prefix = "unrelated material " * 250
    excerpt = f"The {role} was an unexpected slowdown."
    text = prefix + excerpt
    required = "rationale_or_trigger"
    result = {
        "records": [{
            "text": text,
            "evidence_roles": [role],
            "matched_spans": [{"start": len(prefix), "end": len(text), "text": excerpt}],
        }],
        "policy": {"required_evidence_roles": [required]},
        "covered_roles": [role, required],
        "missing_roles": [],
        "disposition": "supported_evidence",
    }
    packet = mcp_server._bound_inquiry_mcp_result(result, max_bytes=2_048)
    assert packet["records"][0]["text"] == excerpt
    assert packet["covered_roles"] == [role, required]
    assert packet["missing_roles"] == packet["structural_sufficiency"]["required_missing"] == []
    assert packet["disposition"] == "partial_evidence"
