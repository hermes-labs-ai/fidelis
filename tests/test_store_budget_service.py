"""Exercise record admission through a disposable server and persistent Chroma store."""

import json
import os
import socket
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from contextlib import contextmanager
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pytest

from fidelis import mcp_server, seed, server
from fidelis.temporal import format_instant


def request(base, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    query = Request(base + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urlopen(query, timeout=12) as response:
            return response.status, json.load(response)
    except HTTPError as error:
        with error:
            return error.code, json.load(error)


@pytest.fixture
def provider():
    offline = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, value):
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(value).encode())

        def do_GET(self):
            assert self.path == "/api/tags"
            model = {"name": "synthetic:latest", "model": "synthetic:latest", "digest": "f" * 64}
            self.reply(200, {"models": [model]})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/api/embed" and not offline.is_set():
                self.reply(200, {"embeddings": [[0.25, 0.5, 0.75] for _ in body["input"]]})
            else:
                self.reply(503, {"error": "synthetic provider unavailable"})

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as service:
        worker = threading.Thread(target=service.serve_forever, daemon=True)
        worker.start()
        try:
            yield f"http://127.0.0.1:{service.server_port}", offline
        finally:
            service.shutdown()
            worker.join(timeout=5)


@contextmanager
def service(tmp_path, env):
    with (tmp_path / "server.log").open("wb") as log:
        child = subprocess.Popen([sys.executable, "-m", "fidelis.server"], env=env,
                                 stdout=log, stderr=subprocess.STDOUT)
        base = f"http://127.0.0.1:{env['FIDELIS_PORT']}"
        try:
            deadline = time.monotonic() + 25
            while time.monotonic() < deadline and child.poll() is None:
                try:
                    if request(base, "/live")[0] == 200:
                        break
                except URLError:
                    time.sleep(0.05)
            else:
                pytest.fail((tmp_path / "server.log").read_text())
            yield base
        finally:
            if child.poll() is None:
                child.terminate()
            try:
                child.wait(timeout=8)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=5)


@pytest.fixture
def service_env(tmp_path, monkeypatch, provider):
    upstream, _ = provider
    home = tmp_path / "home"
    home.mkdir()
    with socket.socket() as port:
        port.bind(("127.0.0.1", 0))
        port_number = port.getsockname()[1]
    env = {
        **os.environ,
        "HOME": str(home),
        "MEM0_DIR": str(home / "mem0"),
        "FIDELIS_PORT": str(port_number),
        "COGITO_STORE_PATH": str(tmp_path / "store"),
        "FIDELIS_QUEUE_DIR": str(tmp_path / "queue"),
        "FIDELIS_MAX_RECORDS": "3",
        "COGITO_USER_ID": "agent",
        "COGITO_EMBED_MODEL": "synthetic",
        "COGITO_LLM_MODEL": "synthetic",
        "COGITO_OLLAMA_URL": upstream,
        "COGITO_TEMPORAL_V1": "1",
        "COGITO_RELATION_ENVELOPES_V1": "0",
        "ANONYMIZED_TELEMETRY": "False",
        "MEM0_TELEMETRY": "False",
        "FIDELIS_RETRIEVAL_TELEMETRY": "0",
    }
    env.pop("COGITO_SITE_PACKAGES", None)
    monkeypatch.setenv("FIDELIS_PORT", str(port_number))
    monkeypatch.setenv("HOME", str(home))
    return env


def test_admission_through_clients_outage_and_restart(tmp_path, monkeypatch, provider, service_env):
    upstream, offline = provider
    env = service_env
    baseline = "The first synthetic item confirms the orange valve designation."
    deferred = "The outage occurred while documenting a violet balancing valve."
    with service(tmp_path, env) as base:
        result = request(base, "/store", {"text": baseline})[1]
        assert result["status"] == "stored" and result["embedding_coverage"] == "verified_at_write"
        assert request(base, "/store", {"text": baseline})[1]["id"] == result["id"]
        offline.set()
        pending = request(base, "/store", {"text": deferred})[1]
        assert pending["status"] == "queued"
        assert request(base, "/store", {"text": deferred})[1]["id"] == pending["id"]
        source = next((tmp_path / "queue").glob(f"*-{pending['id']}.json"))
        recorded_at = format_instant(datetime.fromtimestamp(json.loads(source.read_text())["ts"], timezone.utc))

        texts = [f"Synthetic concurrent writer {n} documented a separate gauge." for n in range(8)]
        with ThreadPoolExecutor(max_workers=8) as pool:
            outcomes = list(pool.map(lambda text: request(base, "/store", {"text": text})[1], texts))
        assert Counter(item["status"] for item in outcomes) == {"queued": 1, "rejected": 7}
        last = next((item, text) for item, text in zip(outcomes, texts) if item["status"] == "queued")
        for path in ("/store", "/add"):
            status, refusal = request(base, path, {"text": "Synthetic overflow after reserving all slots."})
            assert status == 422 and refusal["reason"] == "budget_exceeded"

    with service(tmp_path, env) as base:
        assert request(base, "/get", {"id": result["id"]})[1]["text"] == baseline
        assert request(base, "/store", {"text": deferred})[1]["id"] == pending["id"]
        offline.clear()
        _, replay = request(base, "/replay")
        # The background worker can win the replay lock on a slow runner.
        # Verify both accepted records below whichever worker replayed them.
        assert replay["remaining"] == 0 and replay["failed"] == 0
        _, old = request(base, "/get", {"id": pending["id"]})
        assert old["text"] == deferred and old["recorded_at"] == recorded_at
        assert request(base, "/get", {"id": last[0]["id"]})[1]["text"] == last[1]

        overflow = "The synthetic post-restart note does not fit the local record budget."
        cli = subprocess.run([sys.executable, "-m", "fidelis.cli", "store", overflow], env=env,
                             capture_output=True, text=True, timeout=15)
        assert cli.returncode == 1 and "budget_exceeded" in cli.stderr
        assert "raise max_records" in cli.stderr
        mcp = mcp_server._tool_store({"text": overflow})
        assert "budget_exceeded" in mcp and "raise max_records" in mcp
        status, correction = request(base, "/store", {"text": overflow, "supersedes": [result["id"]]})
        assert status == 422 and correction["reason"] == "budget_exceeded"

        note = tmp_path / "fixture.md"
        note.write_text(overflow)
        monkeypatch.setattr(seed, "_curate", lambda *args: [overflow])
        cfg = {"filter_endpoint": upstream, "filter_token": "synthetic"}
        for _ in range(2):
            counts = seed.seed([note], base, cfg=cfg)
            assert counts["errors"] == 1 and counts["facts_written"] == 0
        _, stats = request(base, "/stats")
        assert stats["total"] == 3 and stats["queued"] == 0


def test_first_write_joins_admission_initialization_started_by_a_read(monkeypatch):
    memory = SimpleNamespace()
    budget = object()
    configuring = threading.Event()
    release = threading.Event()
    write_started = threading.Event()

    def configure(active, *_args):
        configuring.set()
        assert release.wait(5)
        active._fidelis_budget = budget

    monkeypatch.setattr(server, "_boot", lambda _cfg: memory)
    monkeypatch.setattr(server, "configure_temporal", lambda *_: None)
    monkeypatch.setattr(server, "reconcile_temporal_index", lambda *_: None)
    monkeypatch.setattr(server, "configure_budget", configure)
    holder = server.MemoryHolder({"store_path": "fixture"})

    def for_write():
        write_started.set()
        return holder.get_for_write()._fidelis_budget

    with ThreadPoolExecutor(2) as pool:
        cold_read = pool.submit(holder.get)
        try:
            assert configuring.wait(2)
            assert holder.get() is memory
            assert not holder.write_available
            write = pool.submit(for_write)
            assert write_started.wait(2)
            with pytest.raises(FutureTimeoutError):
                write.result(timeout=0.15)
        finally:
            release.set()
        assert cold_read.result(timeout=2) is memory
        assert write.result(timeout=2) is budget


def test_implicit_id_store_preserves_each_declared_source(tmp_path, provider, service_env):
    _, offline = provider
    env = {**service_env, "FIDELIS_MAX_RECORDS": "4"}
    text = "The calibration target for the synthetic gauge is 24 V."
    with service(tmp_path, env) as base:
        requests = [{"text": text, "source": f"session:{name}"} for name in ("A", "B", "C", "D")]
        _, first = request(base, "/store", requests[0])
        assert first["status"] == "stored"
        assert request(base, "/store", {"text": text})[1]["id"] == first["id"]
        _, second = request(base, "/store", requests[1])
        assert second["status"] == "stored" and second["id"] != first["id"]
        assert request(base, "/store", requests[1])[1]["id"] == second["id"]
        mcp = mcp_server._tool_store(requests[1])
        assert not isinstance(mcp, mcp_server._ToolError) and second["id"] in mcp

        offline.set()
        _, deferred = request(base, "/store", requests[2])
        assert deferred["status"] == "queued"
        assert request(base, "/store", requests[2])[1]["id"] == deferred["id"]
        assert request(base, "/store", requests[0])[1]["id"] == first["id"]
        offline.clear()
        assert request(base, "/replay")[1]["remaining"] == 0
        for ack, expected in zip((first, second, deferred), requests):
            _, record = request(base, "/get", {"id": ack["id"]})
            assert record["text"] == text and record["source"] == expected["source"]
        _, recalled = request(base, "/query", {"text": "calibration target", "limit": 5})
        assert {row["id"] for row in recalled["memories"]} == {
            ack["id"] for ack in (first, second, deferred)
        }

        _, correction = request(base, "/store", {**requests[0], "supersedes": [first["id"]]})
        assert correction["status"] == "stored" and correction["supersedes"] == [first["id"]]
        assert request(base, "/store", requests[0])[1]["id"] == correction["id"]
        status, refusal = request(base, "/store", requests[3])
        assert status == 422 and refusal["reason"] == "budget_exceeded"
        assert request(base, "/stats")[1]["total"] == 4
