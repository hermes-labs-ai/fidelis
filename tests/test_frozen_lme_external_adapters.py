import socket
from unittest.mock import Mock

import pytest

from bench.frozen_lme.contracts import Hit, Session, Turn
from bench.frozen_lme.hindsight_adapter import BANK, HindsightAdapter, _UnixHTTPConnection
from bench.frozen_lme.local_ollama import verify_ollama
from bench.frozen_lme.mem0_adapter import Mem0Adapter, _check_extraction


def test_models_require_an_explicit_literal_loopback_url():
    for url in (
        "https://127.0.0.1:11434",
        "http://localhost:11434",
        "http://127.0.0.1",
        "http://127.0.0.1:11434/api",
        "http://name@127.0.0.1:11434",
        "http://8.8.8.8:11434",
    ):
        with pytest.raises(ValueError, match="Ollama"):
            verify_ollama({"ollama_url": url})


def test_mem0_uses_inference_and_returns_only_known_provenance():
    memory = Mock()
    memory.add.return_value = {"results": [{"event": "ADD"}]}
    memory.search.return_value = {
        "results": [
            {"memory": "First", "metadata": {"source_id": "s00001"}},
            {"memory": "Second", "metadata": {"source_id": "unknown"}},
        ]
    }
    adapter = Mem0Adapter(memory)
    session = Session("s00001", "2025-03-01T10:00", (Turn("user", "Hello"),))
    assert adapter.index((session,)).indexed_sessions == 1
    memory.add.assert_called_once_with(
        [{"role": "user", "content": "Session date: 2025-03-01T10:00\nHello"}],
        user_id="snapshot",
        metadata={"source_id": "s00001", "source_date": "2025-03-01T10:00"},
        infer=True,
    )
    assert adapter.search("Which?", "2025-03-02T10:00", 2) == [
        Hit("First", ("s00001",), "2025-03-01T10:00"),
        Hit("Second"),
    ]


def test_mem0_distinguishes_empty_extraction_and_provider_failure():
    def unchanged(value):
        return value

    _check_extraction('{"memory": []}', unchanged, unchanged)
    for failure in ("", '{"memory": [', '{"memory": ["unexpected"]}'):
        with pytest.raises(RuntimeError, match="malformed extraction"):
            _check_extraction(failure, unchanged, unchanged)

    memory = Mock()
    memory.add.side_effect = [{"results": []}, ConnectionError("upstream timed out")]
    adapter = Mem0Adapter(memory)
    sessions = tuple(
        Session(f"s{i}", "2025-03-01T10:00", (Turn("user", "Synthetic note"),)) for i in range(3)
    )
    report = adapter.index(sessions)
    assert report.indexed_sessions == report.details["sessions_without_new_memories"] == 1
    assert report.details["sessions_unattempted"] == 1
    assert "ConnectionError" in report.infrastructure_error


def test_mem0_tracks_extractor_failure_even_when_add_returns_empty():
    memory = Mock()
    adapter = Mem0Adapter(memory)
    failed_extraction = Mock(side_effect=TimeoutError)
    tracked = adapter.tracked_extractor(failed_extraction, Mock())

    def swallowed(*args, **kwargs):
        with pytest.raises(TimeoutError):
            tracked()
        return {"results": []}

    memory.add.side_effect = swallowed
    session = Session("s0", "2025-03-01T10:00", (Turn("user", "Synthetic note"),))
    report = adapter.index((session,))
    assert report.indexed_sessions == report.details["sessions_without_new_memories"] == 0
    assert "extractor TimeoutError" in report.infrastructure_error


def test_hindsight_connects_through_the_private_unix_socket_only(tmp_path, monkeypatch):
    open_socket = Mock()
    monkeypatch.setattr(socket, "socket", open_socket)
    path = tmp_path / "private.sock"
    connection = _UnixHTTPConnection(path, timeout=2)
    connection.connect()
    open_socket.assert_called_once_with(socket.AF_UNIX, socket.SOCK_STREAM)
    open_socket.return_value.connect.assert_called_once_with(str(path))
    connection.close()


def test_hindsight_waits_for_consolidation_and_reconstructs_fact_provenance(tmp_path):
    adapter = HindsightAdapter(Mock(), tmp_path / "api.sock", tmp_path / "unused.log")
    operation = "00000000-0000-4000-8000-000000000000"
    adapter._request = Mock(
        side_effect=[
            {"success": True, "async": False, "items_count": 1},
            {"success": True, "async": False, "items_count": 1},
            {"operation_id": operation},
            {"status": "completed"},
            {
                "results": [
                    {"text": "A combined fact", "source_fact_ids": ["f1", "f2", "f3"]},
                    {"text": "A direct fact", "document_id": "s00002"},
                ],
                "source_facts": {
                    "f1": {"document_id": "s00001"},
                    "f2": {"document_id": "s00002"},
                    "f3": {"document_id": "unknown"},
                },
            },
        ]
    )
    a = Session("s00001", "2025-01-01T10:00", (Turn("user", "First"),))
    b = Session("s00002", "2025-02-01T10:00", (Turn("user", "Second"),))
    assert adapter.index((a, b)).indexed_sessions == 2
    calls = adapter._request.call_args_list
    assert [call.args[0] for call in calls] == [
        f"{BANK}/memories",
        f"{BANK}/memories",
        f"{BANK}/consolidate",
        f"{BANK}/operations/{operation}",
    ]
    first = calls[0].args[1]
    assert first["async"] is False
    assert first["items"][0]["timestamp"] == "2025-01-01T10:00Z"
    assert first["items"][0]["document_id"] == "s00001"
    assert adapter.search("Which?", "2025-03-01T10:00", 2) == [
        Hit("A combined fact", ("s00001", "s00002")),
        Hit("A direct fact", ("s00002",), "2025-02-01T10:00"),
    ]
    assert adapter._request.call_args.args[1]["query_timestamp"] == "2025-03-01T10:00Z"
    assert adapter._request.call_args.args[1]["types"] == ["world", "experience", "observation"]


def test_verbatim_adapters_retain_the_same_canonical_text_without_extraction(tmp_path):
    memory = Mock()
    memory.add.return_value = {"results": [{"event": "ADD"}] * 3}
    memory.search.return_value = {"results": []}
    mem0 = Mem0Adapter(memory, infer=False)
    hindsight = HindsightAdapter(
        Mock(), tmp_path / "api.sock", tmp_path / "unused.log", native=False
    )
    hindsight._request = Mock(
        side_effect=[
            {"success": True, "async": False, "items_count": 3},
            {"results": [{"text": "A result", "document_id": "s00001.1"}]},
        ]
    )
    session = Session(
        "s00001",
        "2025-03-01T10:00",
        (Turn("user", "first"), Turn("assistant", "two " * 700)),
    )

    assert mem0.index((session,)).indexed_sessions == 1
    assert hindsight.index((session,)).indexed_sessions == 1
    assert memory.add.call_args.kwargs["infer"] is False
    assert hindsight._request.call_count == 1
    mem0_items = memory.add.call_args.args[0]
    hindsight_items = hindsight._request.call_args.args[1]["items"]
    assert [item["content"] for item in mem0_items] == [item["content"] for item in hindsight_items]
    assert mem0.search("Which?", "2025-03-02T10:00", 2) == []
    assert memory.search.call_args.args == ("Which?",)
    assert hindsight.search("Which?", "2025-03-02T10:00", 2) == [
        Hit("A result", ("s00001",), "2025-03-01T10:00"),
    ]
    assert hindsight._request.call_args.args[1]["max_tokens"] == 16_384
    assert "types" not in hindsight._request.call_args.args[1]
