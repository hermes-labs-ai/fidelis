"""Contract checks for the read-only HTTP example."""

import pytest

from examples import cite_decision

TEXT = "Kestrel mobile — erase uploaded voice clips after 7 days.\nKeep the audit log."
CURRENT = {"status": "current", "index": "ok", "recorded_at": "2026-09-01T00:00:00Z"}
NOTE = {"id": "m", "text": TEXT, "temporal": CURRENT}
COVERAGE = {"query_coverage": "complete", "aggregate_coverage": "partial"}


def lookup(monkeypatch, hits, record=None, coverage=COVERAGE):
    def post(port, path, **fields):
        assert port == 32178
        if path == "/query":
            assert fields == {"text": "When do we purge audio?", "limit": 5}
            return {"memories": hits, "retrieval_coverage": coverage}
        assert path == "/get" and fields == {"id": "m"} and record is not None
        return record

    monkeypatch.setattr(cite_decision, "post", post)
    return cite_decision.find_candidates(32178, "When do we purge audio?", ["mobile", "voice clips"])


def test_cite_exact_record_after_irrelevant_and_outdated_hits(monkeypatch):
    hits = [
        {**NOTE, "id": "w", "text": TEXT.replace("mobile", "web")},
        {**NOTE, "id": "old", "temporal": {**CURRENT, "status": "superseded"}},
        {**NOTE, "matched_spans": [{"source": "lexical"}]},
    ]
    result = lookup(monkeypatch, hits, {**NOTE, "source": "adr-18.md"})
    assert result == {
        "candidates": [{
            "id": "m", "text": TEXT, "source": "adr-18.md", "recorded_at": CURRENT["recorded_at"]
        }],
        "retrieval_coverage": COVERAGE,
    }


def test_absent_or_retracted_evidence(monkeypatch):
    assert lookup(monkeypatch, [{"text": "Only mobile captions"}])["candidates"] == []
    assert lookup(monkeypatch, [{**NOTE, "supersession": {"status": "RETRACTED"}}])[
        "candidates"
    ] == []
    expired = {**NOTE, "temporal": {**CURRENT, "status": "expired"}}
    assert lookup(monkeypatch, [NOTE], expired)["candidates"] == []


@pytest.mark.parametrize("change", [
    {"id": "other"}, {"text": TEXT.strip() + " "}, {"temporal": {"index": "unavailable"}},
])
def test_unverified_evidence_is_an_error(monkeypatch, change):
    with pytest.raises(RuntimeError):
        lookup(monkeypatch, [NOTE], {**NOTE, **change})


def test_failed_search_is_not_absence(monkeypatch):
    with pytest.raises(RuntimeError, match="Search"):
        lookup(monkeypatch, [], coverage={"query_coverage": "failed"})


@pytest.mark.parametrize("change", [{"index": "unavailable"}, {"temporal": None}])
def test_correction_status_must_be_available(monkeypatch, change):
    with pytest.raises(RuntimeError, match="correction"):
        lookup(monkeypatch, [NOTE], {**NOTE, **change})


def test_contradictory_chain_cannot_establish_current(monkeypatch):
    linked = {**NOTE, "superseded_by": [{"id": "later"}]}
    assert lookup(monkeypatch, [NOTE], linked)["candidates"] == []
