"""Exercise the CLI against service replies without opening a real store."""

import json
import sys

import pytest

from fidelis import cli


def run(monkeypatch, response, *args):
    monkeypatch.setattr(cli, "_post", lambda path, payload, **kwargs: response)
    monkeypatch.setattr(sys, "argv", ["fidelis", *args])
    cli.main()


@pytest.mark.parametrize(
    "command", ["query", "recall", "recall-hybrid", "recall-legacy", "orient", "route-turn"]
)
def test_historical_copies_stay_distinguishable(monkeypatch, capsys, command):
    note = "Glacier maintenance — restart\n  at 17:00 UTC."
    instant = "2026-09-10T00:00:00Z"
    result = {"memories": [
        {"id": "new", "text": "Postponed", "score": 0.72, "metadata": {"source": "private"},
         "temporal": {"status": "current", "recorded_at": instant}},
        {"id": "old", "text": note, "temporal": {"status": "superseded", "superseded_by": ["new"]}},
        {"id": "drill", "text": note, "temporal": {"status": "expired", "valid_to": instant}},
        {"id": "future", "text": note,
         "temporal": {"status": "not_yet_valid", "valid_from": instant}},
    ]}
    run(monkeypatch, result, command, "Glacier")
    output = capsys.readouterr().out
    assert f"id=new [current] recorded={instant}  score 0.720" in output
    assert "id=old [superseded by new]" in output
    assert f"id=drill [expired (valid_to {instant})]" in output
    assert f"id=future [not_yet_valid (valid_from {instant})]" in output
    assert output.count(note) == 3
    assert "private" not in output
    run(monkeypatch, result, command, "Glacier", "--raw")
    assert json.loads(capsys.readouterr().out) == result


def test_older_hits_and_index_outage_never_assume_current(monkeypatch, capsys):
    result = {"memories": [
        {"text": "legacy"},
        {"id": "a", "text": "first", "temporal": {"status": "current", "index": "unavailable"}},
        {"id": "b", "text": "second", "temporal": {"status": "expired", "index": "unavailable"}},
        {"id": "c", "text": "third", "temporal": {"status": "current"},
         "supersession": {"status": "RETRACTED"}},
    ]}
    run(monkeypatch, result, "query", "example")
    output = capsys.readouterr().out
    assert "current" not in output
    assert "id=unknown [unknown] recorded=unknown" in output
    assert "id=a [supersession unknown" in output
    assert "id=b [expired, supersession unknown" in output
    assert "id=c [flagged RETRACTED]" in output


@pytest.mark.parametrize("raw", [True, False])
@pytest.mark.parametrize("result", [
    {"memories": [], "retrieval_coverage": {"query_coverage": "failed"}},
    {"error": "service failed"},
])
def test_search_failure_is_not_an_empty_result(monkeypatch, capsys, raw, result):
    with pytest.raises(SystemExit) as exc:
        run(monkeypatch, result, "query", "example", *(["--raw"] if raw else []))
    assert exc.value.code == 1
    output = capsys.readouterr()
    if raw:
        assert json.loads(output.out) == result
    else:
        assert not output.out
        assert "failed" in output.err


def test_evidence_envelope_preserves_partial_results_and_skip(monkeypatch, capsys):
    result = {
        "evidence": [{"id": "a", "text": "partial result"}],
        "retrieval_coverage": {
            "query_coverage": "partial", "historical_index": "legacy_unverified",
        },
    }
    run(monkeypatch, result, "recall", "example")
    output = capsys.readouterr()
    assert "id=a" in output.out and "partial result" in output.out
    assert "incomplete" in output.err and "unverified" in output.err
    run(monkeypatch, {"legacy_retrieval_status": "not_needed"}, "orient", "thanks")
    assert "not needed" in capsys.readouterr().out


def test_search_empty_success_is_distinct_from_a_failed_probe(monkeypatch, capsys):
    result = {"memories": [], "retrieval_coverage": {"query_coverage": "complete"}}
    run(monkeypatch, result, "query", "example")
    output = capsys.readouterr()
    assert "No memories returned" in output.out and not output.err
    result["retrieval_coverage"]["query_coverage"] = "failed"
    result["memories"].append({"id": "lexical", "text": "retained evidence"})
    run(monkeypatch, result, "query", "example")
    output = capsys.readouterr()
    assert "retained evidence" in output.out and "incomplete" in output.err


def test_browse_without_index_distinguishes_unknown_from_empty(monkeypatch, capsys):
    entry = {"id": "a", "text": "before", "status": "current"}
    result = {"id": "b", "text": "after", "supersedes": [entry],
              "temporal": {"status": "current", "index": "unavailable"}}
    run(monkeypatch, result, "get", "b")
    output = capsys.readouterr().out
    assert "current" not in output
    assert "supersession unknown" in output and "before" in output
    assert "(unknown)" in output and "(nothing)" not in output
    run(monkeypatch, {"index": "unavailable", "records": [entry]}, "recent")
    output = capsys.readouterr().out
    assert "supersession unknown" in output and "current" not in output
    run(monkeypatch, {"index": "unavailable", "records": []}, "recent")
    output = capsys.readouterr().out
    assert "unavailable" in output and "0 memories" not in output
