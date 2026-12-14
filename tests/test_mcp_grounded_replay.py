from __future__ import annotations

import asyncio
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).parents[1] / "bench" / "mcp_grounded" / "replay.py"
SPEC = importlib.util.spec_from_file_location("mcp_grounded_replay", SCRIPT)
replay = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(replay)


def test_source_fidelity_checks_offset_and_verbatim_text():
    original = "🦎 note\nThe code word is Thimble-29."
    visible = "The code word is Thimble-29."
    line = (
        "1 memories (mode=fast): current first\n"
        "  [1] (id=note-1; recorded 2026-12-14T00:00:00Z) "
        "[matched span at offset 7. Use fidelis_get for the full record.] " + visible
    )
    assert replay.exact_recall(line, {"note-1": original}) == [
        {"id": "note-1", "exact": True, "offset": 7, "body": visible, "state": "recorded"},
    ]
    assert not replay.exact_recall(line.replace("offset 7", "offset 8"), {"note-1": original})[0][
        "exact"
    ]
    with pytest.raises(replay.ReplayError, match="Unexpected record ID"):
        replay.exact_recall(line, {"different": visible})


def test_grade_requires_correct_evidence_source_and_visible_exact_quote():
    case = {"expected": [{"record": "target", "value": "Thimble-29"}]}
    ids = {"target": "good-id", "other": "other-id"}
    hits = [
        {"id": "good-id", "exact": True, "body": "This setting is Thimble-29."},
        {"id": "other-id", "exact": True, "body": "This setting is Thimble-29."},
    ]
    answer = [{"value": "Thimble-29", "id": "other-id", "quote": "This setting is Thimble-29."}]
    wrong = replay.grade(case, ids, answer, hits)
    assert wrong["correct"] and not wrong["grounded"] and wrong["supported_claims"] == 0
    answer[0]["id"] = "good-id"
    assert replay.grade(case, ids, answer, hits)["grounded"]
    answer[0]["quote"] = "The setting is Thimble-29."
    assert not replay.grade(case, ids, answer, hits)["grounded"]


def test_absence_counts_separately_from_failures():
    case = {"expected": []}
    valid_abstention = {"grade": replay.grade(case, {}, [], [])}
    rows = [
        {"id": "missing", "category": "unanswerable", "errors": {}, "mcp": valid_abstention},
        {"id": "error", "category": "unanswerable", "errors": {"mcp": "timeout"}},
    ]
    result = replay.summary(rows)["mcp"]
    assert result["justified_abstention"] == [1, 2]
    assert result["errors"] == 1
    assert result["misses"] == ["error"]


def test_fixture_expected_values_are_literal_and_all_categories_are_present():
    fixture = json.loads(replay.FIXTURE.read_text())
    sources = {record["key"]: record for record in fixture["records"]}
    assert len(sources) == len(fixture["records"])
    assert {q["category"] for q in fixture["questions"]} == {
        "decision", "correction", "historical", "multi-record", "long-record", "unanswerable",
    }
    for question in fixture["questions"]:
        for expected in question["expected"]:
            assert expected["value"] in sources[expected["record"]]["text"]


def test_late_reply_after_timeout_does_not_displace_the_next_question(monkeypatch):
    class Writer:
        def write(self, payload):
            return len(payload)

        async def drain(self):
            pass

    async def exercise():
        stdout = asyncio.StreamReader()
        bridge = replay.Bridge(SimpleNamespace(stdin=Writer(), stdout=stdout))
        monkeypatch.setattr(replay, "RESPONSE_TIMEOUT_SECONDS", 0.005)
        with pytest.raises(asyncio.TimeoutError):
            await bridge.rpc("tools/call", {})
        assert bridge.expired == {1}

        monkeypatch.setattr(replay, "RESPONSE_TIMEOUT_SECONDS", 1)
        stdout.feed_data(b'{"jsonrpc":"2.0","id":1,"result":"late"}\n')
        stdout.feed_data(b'{"jsonrpc":"2.0","id":2,"result":"matched"}\n')
        assert await bridge.rpc("tools/call", {}) == "matched"
        assert bridge.expired == set()

    asyncio.run(exercise())
