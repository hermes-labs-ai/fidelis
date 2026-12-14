# SPDX-License-Identifier: Apache-2.0

import fcntl
import json
import os
from pathlib import Path
import py_compile
import signal
import socket
import subprocess
import sys
from textwrap import dedent
from time import monotonic, sleep

import pytest

from bench.frozen_lme import fidelis_adapter
from bench.frozen_lme.contracts import Hit, Session, Turn


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    source = tmp_path / "source"
    package = source / "fidelis"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text('__version__ = "test-version"\n')
    (package / "store_lease.py").write_text(
        dedent("""
        from contextlib import contextmanager
        import fcntl
        import os
        from pathlib import Path

        @contextmanager
        def store_lease(path, *, exclusive, create):
            assert not exclusive and create
            Path(path).mkdir()
            fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
            try:
                fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
                yield
            finally:
                os.close(fd)
    """)
    )
    (package / "server.py").write_text(
        dedent("""
        from http.server import BaseHTTPRequestHandler
        import json
        import os
        from pathlib import Path

        class MemoryHolder:
            def __init__(self, cfg):
                self.llm = self

            def get(self):
                return self

        def load(path):
            assert Path(os.environ["HOME"]) == Path.cwd()
            assert Path(os.environ["FIDELIS_QUEUE_DIR"]) == Path.cwd() / "queue"
            assert "FIDELIS_PARENT_TEST_SECRET" not in os.environ
            assert os.environ["FIDELIS_RETRIEVAL_TELEMETRY"] == "0"
            assert path == Path.cwd() / "service.json"
            return {}

        def make_handler(holder, cfg):
            assert cfg["store_path"] == str(Path.cwd() / "store")
            assert cfg["ollama_url"] == "http://127.0.0.1:11434"
            assert cfg["embed_model"] == "nomic-embed-text"
            assert cfg["user_id"] == "frozen-lme"
            records = []
            queued = 0

            class Handler(BaseHTTPRequestHandler):
                def do_POST(self):
                    nonlocal queued
                    data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                    if self.path == "/store":
                        assert set(data) in ({"text"}, {"text", "source"})
                        text = data["text"]
                        if text == "user: reject":
                            status, response = 422, {"status": "rejected"}
                        elif text == "user: unavailable":
                            status, response = 503, {"error": "synthetic outage"}
                        elif text == "user: queue":
                            queued += 1
                            status, response = 202, {"status": "queued", "queued_total": queued}
                        else:
                            record_id = f"record-{len(records)}"
                            record = {"id": record_id, "text": text}
                            if "source" in data and text != "user: source ignored":
                                record["source"] = data["source"]
                            records.append(record)
                            status, response = 200, {
                                "status": "stored", "id": record_id,
                                "extracted": [text], "queued_total": queued,
                            }
                    elif self.path == "/get":
                        assert set(data) == {"id"}
                        record = next(item for item in records if item["id"] == data["id"])
                        if record["text"] == "user: no lookup":
                            status, response = 404, {"error": "not found"}
                        else:
                            status, response = 200, record
                    else:
                        assert self.path == "/query"
                        assert set(data) == {"text", "limit"}
                        assert data["limit"] == 5
                        memory = holder.get()
                        if data["text"] == "old response":
                            hits = [{"text": item["text"]} for item in records]
                        elif data["text"] == "fabricated text":
                            hits = [{"text": "user: unrelated synthetic text"}]
                        elif data["text"] == "unknown id":
                            hits = [{**records[0], "id": "unknown"}]
                        elif data["text"] == "swapped text":
                            hits = [{**records[0], "text": records[1]["text"]}]
                        else:
                            hits = records.copy()
                        if data["text"] == "generation check":
                            try:
                                memory.llm.generate_response()
                            except AssertionError:
                                pass
                            else:
                                raise AssertionError("generation ran")
                        if data["text"] == "valid span":
                            size = len(hits[0]["text"])
                            hits[0] = {**hits[0], "matched_spans": [
                                {"start": size - 4, "end": size, "text": hits[0]["text"][-4:]},
                            ]}
                        if data["text"] == "invalid span":
                            hits[0] = {**hits[0], "matched_spans": [
                                {"start": 0, "end": 1, "text": "wrong"},
                            ]}
                        status, response = 200, {"memories": hits}
                    self.send_response(status)
                    self.end_headers()
                    self.wfile.write(json.dumps(response).encode())

            return Handler
        """)
    )
    monkeypatch.setenv("FIDELIS_PARENT_TEST_SECRET", "synthetic fixture")
    monkeypatch.setattr(
        fidelis_adapter,
        "_verified_model",
        lambda url, digest, name: {"name": name, "digest": digest},
    )
    return {
        "python": sys.executable,
        "source": str(source),
        "version": "test-version",
        "source_sha256": fidelis_adapter.source_tree_sha256(package),
        "model_digest": "b" * 64,
    }


def _session(source_id, content, date="2023-01-02T03:04"):
    return Session(source_id, date, (Turn("user", content),))


def test_declared_source_requires_verified_record_id_and_preserves_distinct_origins(tmp_path, runtime):
    state = tmp_path / "case"
    state.mkdir()
    adapter = fidelis_adapter.create(
        state, {**runtime, "source_mode": fidelis_adapter.DECLARED_SESSION_SOURCE}
    )
    try:
        report = adapter.index((_session("s1", "same café"), _session("s2", "same café")))
        assert report.infrastructure_error is None
        assert report.indexed_sessions == 2
        assert report.details["verified_source_records"] == 2
        assert report.details["shared_texts_across_verified_sources"] == 1
        assert report.details["source_readback_seconds"] > 0
        assert adapter.search("generation check", "2024-02-29T03:04", 5) == [
            Hit("user: same café", ("s1",), "2023-01-02T03:04"),
            Hit("user: same café", ("s2",), "2023-01-02T03:04"),
        ]
        assert adapter.query_diagnostics["verified_source_records_by_rank"] == [
            {"id": "record-0", "source_id": "s1"},
            {"id": "record-1", "source_id": "s2"},
        ]
        with pytest.raises(RuntimeError, match="hit without its verified source record ID"):
            adapter.search("old response", "2024-02-29T03:04", 5)
    finally:
        adapter.close()


@pytest.mark.parametrize(
    ("content", "reason"),
    (
        ("source ignored", "did not preserve the declared source"),
        ("no lookup", "could not read back the declared source: Fidelis returned HTTP 404"),
    ),
)
def test_declared_source_fails_closed_on_unsupported_runtimes(tmp_path, runtime, content, reason):
    state = tmp_path / "case"
    state.mkdir()
    adapter = fidelis_adapter.create(
        state, {**runtime, "source_mode": fidelis_adapter.DECLARED_SESSION_SOURCE}
    )
    try:
        report = adapter.index((_session("s1", content),))
        assert report.indexed_sessions == 0
        assert report.details["verified_source_records"] == 0
        assert report.details["source_readback_seconds"] > 0
        assert reason in report.infrastructure_error
    finally:
        adapter.close()


def test_native_routes_account_for_every_write_and_preserve_provenance(tmp_path, runtime):
    state = tmp_path / "case"
    state.mkdir()
    adapter = fidelis_adapter.create(state, runtime)
    try:
        report = adapter.index(
            (
                _session("s1", "café ✨"),
                _session("s2", "reject"),
                _session("s3", "queue"),
                _session("s4", "café ✨", date="2024-01-02T03:04"),
            )
        )
        assert report.indexed_sessions == 2
        assert report.details["max_observed_corpus_queue_backlog"] == 1
        assert report.details["writes_confirmed"] == 2
        assert "verified_source_records" not in report.details
        assert report.rejected_sessions == ("s2", "s3")
        assert report.details["ingestion_failures"] == {"http_422": 1, "queued": 1}
        assert report.infrastructure_error == "1 write(s) queued without confirmation"
        known = [
            Hit("user: café ✨", ("s1",), "2023-01-02T03:04"),
            Hit("user: café ✨", ("s4",), "2024-01-02T03:04"),
        ]
        assert adapter.search("generation check", "2024-02-29T03:04", 5) == known
        assert adapter.search("old response", "2024-02-29T03:04", 5) == [
            Hit("user: café ✨"),
            Hit("user: café ✨"),
        ]
        with pytest.raises(RuntimeError, match="non-verbatim"):
            adapter.search("invalid span", "2024-02-29T03:04", 5)
        for query in ("fabricated text", "unknown id"):
            with pytest.raises(RuntimeError, match="outside the acknowledged corpus"):
                adapter.search(query, "2024-02-29T03:04", 5)
    finally:
        adapter.close()


def test_native_write_outage_is_separate_from_rejection(tmp_path, runtime):
    state = tmp_path / "case"
    state.mkdir()
    adapter = fidelis_adapter.create(state, runtime)
    try:
        report = adapter.index(
            tuple(
                _session(f"s{i}", s)
                for i, s in enumerate(
                    ("kept", "reject", "unavailable", "unattempted"),
                )
            )
        )
        assert report.indexed_sessions == 1
        assert report.rejected_sessions == ("s1",)
        assert "HTTP 503" in report.infrastructure_error
        assert report.details["sessions_unattempted"] == 1
    finally:
        adapter.close()

    next_state = tmp_path / "fresh-case"
    next_state.mkdir()
    fresh = fidelis_adapter.create(next_state, runtime)
    try:
        assert fresh.index(()).indexed_sessions == 0
        assert fresh.search("generation check", "2024-02-29T03:04", 5) == []
    finally:
        fresh.close()


def test_rejects_unpinned_source_and_nonlocal_model(tmp_path, runtime):
    state = tmp_path / "case"
    state.mkdir()
    with pytest.raises(ValueError, match="127.0.0.1"):
        fidelis_adapter.create(state, {**runtime, "ollama_url": "http://example.invalid:11434"})
    assert list(state.iterdir()) == []

    initializer = Path(runtime["source"]) / "fidelis" / "__init__.py"
    initializer.write_text("open('candidate-was-imported', 'w').close()\n")
    with pytest.raises(RuntimeError, match="source digest differs"):
        fidelis_adapter.create(state, runtime)
    assert not (state / "candidate-was-imported").exists()


def test_executes_verified_source_with_shadowing_bytecode_present(tmp_path, runtime):
    initializer = Path(runtime["source"]) / "fidelis" / "__init__.py"
    source = initializer.read_bytes()
    initializer.write_text("raise RuntimeError('cached bytecode ran')\n")
    py_compile.compile(str(initializer), doraise=True,
                       invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH)
    initializer.write_bytes(source)
    state = tmp_path / "case"
    state.mkdir()
    adapter = fidelis_adapter.create(state, runtime)
    try:
        assert adapter.index((_session("s00001", "the sky is blue"),)).indexed_sessions == 1
    finally:
        adapter.close()
    assert not list(tmp_path.glob("fidelis-eval-source-*"))


def test_worker_rejects_changed_frozen_runtime(tmp_path, runtime):
    first = tmp_path / "first"
    first.mkdir()
    adapter = fidelis_adapter.create(first, runtime)
    try:
        report = adapter.index((_session("s00001", "the sky is blue"),))
    finally:
        adapter.close()
    second = tmp_path / "second"
    second.mkdir()
    observed = report.details["fidelis"]
    drifted = {**observed, "python": "0.0.0"}
    with pytest.raises(ValueError, match="runtime differs from the frozen identity"):
        fidelis_adapter.create(second, {**runtime, "runtime_identity": drifted})
    assert not list(tmp_path.glob("fidelis-eval-source-*"))


def test_rejects_embedding_tag_change_before_query(tmp_path, runtime, monkeypatch):
    state = tmp_path / "case"
    state.mkdir()
    adapter = fidelis_adapter.create(state, runtime)
    try:
        assert adapter.index((_session("s00001", "the sky is blue"),)).indexed_sessions == 1

        def reject_model(*_):
            raise ValueError("the pinned local Ollama embedding model is unavailable")

        monkeypatch.setattr(fidelis_adapter, "_verified_model", reject_model)
        with pytest.raises(ValueError, match="pinned local Ollama embedding model"):
            adapter.search("Which color is the sky?", "2024-02-29T03:04", 5)
    finally:
        adapter.close()


def test_exact_span_uses_unicode_code_points():
    fidelis_adapter._validate_spans("🎉 café", [{"start": 2, "end": 6, "text": "café"}])


def test_worker_holds_the_native_store_lease_until_it_shuts_down(tmp_path, runtime):
    state = tmp_path / "case"
    state.mkdir()
    adapter = fidelis_adapter.create(state, runtime)
    fd = os.open(state / "store", os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            with pytest.raises(BlockingIOError):
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            adapter.close()
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        os.close(fd)


def test_worker_stops_and_releases_lease_when_harness_exits(tmp_path, runtime):
    state = tmp_path / "case"
    state.mkdir()
    harness = dedent("""
        import json
        import os
        from pathlib import Path
        import sys
        from urllib.parse import urlsplit
        from bench.frozen_lme import fidelis_adapter

        fidelis_adapter._verified_model = (
            lambda url, digest, name: {"name": name, "digest": digest}
        )
        adapter = fidelis_adapter.create(Path(sys.argv[1]), json.loads(sys.argv[2]))
        print(adapter._process.pid, urlsplit(adapter._url).port, flush=True)
        os._exit(0)
    """)
    result = subprocess.run(
        [sys.executable, "-B", "-c", harness, str(state), json.dumps(runtime)],
        check=True, capture_output=True, text=True, timeout=15,
    )
    pid, port = map(int, result.stdout.split())
    deadline = monotonic() + 5
    try:
        while list(tmp_path.glob("fidelis-eval-source-*")) and monotonic() < deadline:
            sleep(0.02)
        assert not list(tmp_path.glob("fidelis-eval-source-*"))
        with pytest.raises(ConnectionRefusedError):
            socket.create_connection(("127.0.0.1", port), timeout=1).close()
        fd = os.open(state / "store", os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(fd)
    finally:
        if list(tmp_path.glob("fidelis-eval-source-*")):
            os.kill(pid, signal.SIGKILL)


def test_same_chunks_and_opt_in_span_payload(tmp_path, runtime):
    from bench.frozen_lme.baselines import session_chunks

    state = tmp_path / "chunks"
    state.mkdir()
    canonical = _session("s1", "hello " * 400 + "world " * 400)
    chunks = session_chunks(canonical)
    assert chunks[0].text != chunks[1].text
    adapter = fidelis_adapter.create(
        state, {**runtime, "ingest_mode": "session-chunks", "packing_mode": "matched-spans"}
    )
    try:
        report = adapter.index((canonical,))
        assert report.indexed_sessions == 1
        assert report.details["writes_confirmed"] == len(chunks) >= 2
        assert adapter.search("canonical", "2024-02-29T03:04", 5) == chunks
        with pytest.raises(RuntimeError, match="changed the canonical text"):
            adapter.search("swapped text", "2024-02-29T03:04", 5)
        hits = adapter.search("valid span", "2024-02-29T03:04", 5)
        assert hits[0] == Hit(chunks[0].text[-4:], chunks[0].source_ids, chunks[0].date)
        assert hits[1:] == chunks[1:]
    finally:
        adapter.close()
