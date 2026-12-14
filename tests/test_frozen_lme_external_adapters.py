import json
import logging
import socket
import sys
from unittest.mock import Mock

import pytest

from bench.frozen_lme.configure import main as configure
from bench.frozen_lme.contracts import Hit, Session, Turn
from bench.frozen_lme.hindsight_adapter import BANK, HindsightAdapter, _UnixHTTPConnection
from bench.frozen_lme.local_assets import fingerprints
from bench.frozen_lme.local_ollama import verify_ollama
from bench.frozen_lme.mem0_adapter import BM25_REVISION, Mem0Adapter, _bm25_identity, _check_extraction


def test_whole_session_profile_pins_each_release_version(tmp_path, monkeypatch):
    candidate, prior = (tmp_path / name for name in ("preview", "stable"))
    for source, version in ((candidate, "0.3.0rc2"), (prior, "0.2.2")):
        package = source / "fidelis"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text(f"__version__ = {version!r}")
        (package / "server.py").touch()
    config_path = tmp_path / "config.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "configure", "whole-session", "--candidate-source", str(candidate),
            "--prior-source", str(prior), "--fidelis-python", sys.executable,
            "--output", str(config_path),
        ],
    )
    configure()
    config = json.loads(config_path.read_bytes())
    assert config["systems"]["fidelis-whole"]["config"]["version"] == "0.3.0rc2"
    assert config["systems"]["fidelis-prior-whole"]["config"]["version"] == "0.2.2"


def test_source_sensitivity_holds_runtime_and_chunks_constant(tmp_path, monkeypatch):
    source = tmp_path / "src"
    package = source / "fidelis"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text('__version__ = "0.3.0"')
    (package / "server.py").touch()
    config_path = tmp_path / "config.json"
    monkeypatch.setattr(
        sys, "argv",
        [
            "configure", "matched-source-sensitivity", "--candidate-source", str(source),
            "--fidelis-python", sys.executable, "--output", str(config_path),
        ],
    )
    configure()
    config = json.loads(config_path.read_bytes())
    assert config["comparators"] == ["fidelis-chunks"]
    control = config["systems"]["fidelis-chunks"]
    source_aware = config["systems"][config["primary"]]
    assert control["config"]["ingest_mode"] == "session-chunks"
    assert source_aware["config"] == {**control["config"], "source_mode": "declared-session"}
    assert source_aware["provenance"] == "complete"


def test_staged_cache_fingerprints_reject_escaping_files_and_detect_drift(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    asset = cache / "tokenizer.json"
    asset.write_text("a")
    before = fingerprints(cache, (asset.name,))
    asset.write_text("b")
    assert fingerprints(cache, (asset.name,)) != before
    outside = tmp_path / "elsewhere"
    outside.write_text("other bytes")
    asset.unlink()
    asset.symlink_to(outside)
    with pytest.raises(ValueError, match="outside its cache"):
        fingerprints(cache, (asset.name,))


def test_mem0_requires_the_pinned_cached_bm25_snapshot(tmp_path):
    repository = tmp_path / "models--Qdrant--bm25"
    ref = repository / "refs" / "main"
    ref.parent.mkdir(parents=True)
    ref.write_text(BM25_REVISION)
    snapshot = repository / "snapshots" / BM25_REVISION
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}")
    (snapshot / "english.txt").write_text("and")
    assert len(_bm25_identity(tmp_path)) == 3
    ref.write_text("a" * 40)
    with pytest.raises(ValueError, match="pinned revision"):
        _bm25_identity(tmp_path)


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


def test_mem0_exposes_duplicate_extraction_without_inventing_a_native_source():
    memory = Mock()
    adapter = Mem0Adapter(memory)
    fact = "The atlas is violet"
    tracked = adapter.tracked_extractor(
        lambda: json.dumps({"memory": [{"text": fact}]}),
        lambda output: _check_extraction(output, str, str),
    )

    def add(_, *, metadata, **kwargs):
        tracked()
        if metadata["source_id"] == "first":
            return {"results": [{"event": "ADD", "memory": fact}]}
        logging.getLogger("mem0.memory.main").debug("Skipping duplicate memory (hash match): %s", fact)
        return {"results": []}

    memory.add.side_effect = add
    memory.search.return_value = {
        "results": [{"memory": fact, "metadata": {"source_id": "first"}}],
    }
    sessions = tuple(
        Session(source, "2025-01-01T10:00", (Turn("user", fact),))
        for source in ("first", "repeat")
    )
    report = adapter.index(sessions)
    assert report.indexed_sessions == 2
    assert report.details["native_deduplication_by_session"] == {"repeat": 1}
    assert adapter.search("Which atlas?", "2025-01-02T10:00", 2) == [
        Hit(fact, ("first",), sessions[0].date),
    ]
    assert adapter.query_diagnostics["extracted_source_ids_without_native_attribution"] == {
        "1": ["repeat"],
    }


def test_mem0_incomplete_write_receipt_fails_without_a_native_deduplication_event():
    memory = Mock()
    adapter = Mem0Adapter(memory)

    def add(*args, **kwargs):
        adapter.extracted_facts = ("first fact", "second fact")
        return {"results": [{"event": "ADD"}]}

    memory.add.side_effect = add
    session = Session("s0", "2025-01-01T10:00", (Turn("user", "Fixture"),))
    report = adapter.index((session,))
    assert report.indexed_sessions == 0
    assert "did not confirm the expected writes" in report.infrastructure_error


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


def test_hindsight_retains_confirmed_counts_and_exposes_partial_failure(tmp_path):
    adapter = HindsightAdapter(Mock(), tmp_path / "api.sock", tmp_path / "unused.log")
    adapter._request = Mock(side_effect=[
        {"success": True, "async": False, "items_count": 1, "usage": {"input_tokens": 13}},
        ConnectionError("disconnected"),
    ])
    sessions = tuple(
        Session(f"s{i}", "2025-01-01T10:00", (Turn("user", "Fixture"),))
        for i in range(3)
    )
    report = adapter.index(sessions)
    assert report.indexed_sessions == 1
    assert report.details["retain_usage"] == {"input_tokens": 13, "output_tokens": None}
    assert report.details["sessions_unattempted"] == 1
    assert "retain failed for s1: ConnectionError" in report.infrastructure_error
    assert set(adapter.sources) == {"s0"}
    assert adapter._request.call_count == 2


def test_hindsight_reports_failed_consolidation_after_confirmed_retains(tmp_path):
    adapter = HindsightAdapter(Mock(), tmp_path / "api.sock", tmp_path / "unused.log")
    adapter._request = Mock(
        return_value={"success": True, "async": False, "items_count": 1},
    )
    adapter._consolidate = Mock(side_effect=TimeoutError("elapsed"))
    session = Session("s0", "2025-01-01T10:00", (Turn("user", "Fixture"),))
    report = adapter.index((session,))
    assert report.indexed_sessions == 1
    assert report.details["sessions_unattempted"] == 0
    assert "consolidation failed: TimeoutError" in report.infrastructure_error


@pytest.mark.parametrize("kind", ["mem0", "hindsight"])
def test_model_drift_invalidates_a_completed_retrieval(tmp_path, kind):
    verify = Mock(side_effect=[None, RuntimeError("model digest changed")])
    if kind == "mem0":
        memory = Mock()
        memory.search.return_value = {"results": []}
        adapter = Mem0Adapter(memory, infer=False, verify_models=verify)
    else:
        adapter = HindsightAdapter(
            Mock(), tmp_path / "api.sock", tmp_path / "unused.log",
            native=False, verify_models=verify,
        )
        adapter._request = Mock(return_value={"results": []})
    with pytest.raises(RuntimeError, match="model digest changed"):
        adapter.search("Which atlas?", "2025-01-02T10:00", 1)
