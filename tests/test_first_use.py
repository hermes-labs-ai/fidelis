"""Exercise setup diagnostics and isolation through a real loopback trial."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from fidelis import __version__, diagnostics

_SRC = Path(__file__).resolve().parents[1] / "src"
_MODEL = {"name": "nomic-embed-text:latest", "model": "nomic-embed-text:latest", "digest": "a" * 64}


@contextmanager
def _server(respond):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self._respond()

        def do_POST(self):
            self._respond()

        def _respond(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"]))) if (
                self.headers.get("Content-Length")
            ) else None
            status, data = respond(self.path, body)
            out = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", server.server_port
    finally:
        server.shutdown()
        thread.join(timeout=3)
        server.server_close()


def _trial_env(tmp_path, existing_port):
    home = tmp_path / "home"
    home.mkdir()
    store = home / ".cogito" / "store"
    store.mkdir(parents=True)
    (store / "retained").write_text("Existing user state")
    (home / ".cogito" / "config.json").write_text(json.dumps({
        "store_path": str(store),
        "ollama_url": "http://127.0.0.1:1",
    }))
    watched = home / ".fidelis" / "watched.json"
    watched.parent.mkdir()
    watched.write_text('["existing"]')
    temp = tmp_path / "temp"
    temp.mkdir()
    return ({
        "PATH": os.defpath,
        "HOME": str(home),
        "TMPDIR": str(temp),
        "PYTHONPATH": str(_SRC),
        "PYTHONDONTWRITEBYTECODE": "1",
        "COGITO_STORE_PATH": str(store),
        "FIDELIS_PORT": str(existing_port),
        "FIDELIS_QUEUE_DIR": str(home / "existing-queue"),
        "MEM0_DIR": str(home / "existing-mem0"),
    }, store, watched, temp)


@pytest.mark.parametrize("fail_embedding", [False, True])
def test_demo_exercises_native_store_and_cleans_up(tmp_path, fail_embedding):
    model_requests = []
    other_requests = []

    def ollama(path, body):
        model_requests.append((path, body))
        if path == "/api/tags":
            return 200, {"models": [_MODEL]}
        if path == "/api/embed":
            if fail_embedding:
                return 500, {"error": "embedding unavailable"}
            return 200, {"embeddings": [[1.0, 0.0, 0.0] for _ in body["input"]]}
        return 404, {"error": "unexpected Ollama route"}

    def existing(path, body):
        other_requests.append((path, body))
        return 500, {}

    with _server(ollama) as (ollama_url, _), _server(existing) as (_, existing_port):
        environment, store, watched, temp = _trial_env(tmp_path, existing_port)
        result = subprocess.run(
            [sys.executable, "-m", "fidelis.cli", "demo", "--ollama-url", ollama_url],
            capture_output=True, text=True, env=environment, cwd=tmp_path, timeout=140,
        )

    if fail_embedding:
        assert result.returncode == 1, result.stdout + result.stderr
        assert "did not confirm" in result.stderr
    else:
        assert result.returncode == 0, result.stderr
        assert "Do not retry until the idempotency fix is verified." in result.stdout
    assert any(path == "/api/embed" for path, _ in model_requests)
    assert other_requests == []
    assert (store / "retained").read_text() == "Existing user state"
    assert list(store.iterdir()) == [store / "retained"]
    assert watched.read_text() == '["existing"]'
    assert not (tmp_path / "home" / "existing-queue").exists()
    assert not (tmp_path / "home" / "existing-mem0").exists()
    assert list(temp.iterdir()) == []


def test_doctor_distinguishes_cold_service_and_wrong_model(tmp_path, capsys, monkeypatch):
    def respond(path, body):
        if path == "/health":
            return 200, {"version": __version__, "status": "ok", "count": -1, "store_loaded": False}
        assert path == "/api/tags"
        return 200, {"models": [_MODEL]}

    monkeypatch.delenv("COGITO_OLLAMA_URL", raising=False)
    monkeypatch.delenv("COGITO_EMBED_MODEL", raising=False)
    with _server(respond) as (url, _):
        config = tmp_path / "config.json"
        config.write_text(json.dumps({"ollama_url": url, "embed_model": "nomic-embed-text:other"}))
        assert diagnostics.doctor(url, str(config)) == 1
        result = capsys.readouterr()
        assert "The first memory request loads its store" in result.out
        assert "ollama pull nomic-embed-text:other" in result.err

        config.write_text(json.dumps({"ollama_url": url, "embed_model": "nomic-embed-text"}))
        assert diagnostics.doctor(url, str(config)) == 0
        assert "Ollama has the embedding model" in capsys.readouterr().out


def test_doctor_distinguishes_wrong_port_and_unmatched_version(monkeypatch):
    def unreachable(_):
        raise diagnostics.EndpointUnavailable()

    monkeypatch.setattr(diagnostics, "local_json", unreachable)
    with pytest.raises(diagnostics.SetupError, match="FIDELIS_PORT=27001"):
        diagnostics._check_server("http://127.0.0.1:27002", 27001)
    with pytest.raises(diagnostics.SetupError, match="integer"):
        diagnostics._check_server("http://127.0.0.1:27002/not-a-port", 27001)

    for health in ({"status": "running"}, {"version": "1.0", "status": {"db": "ok"}, "count": 0}):
        monkeypatch.setattr(diagnostics, "local_json", lambda _, health=health: health)
        with pytest.raises(diagnostics.SetupError, match="does not expose Fidelis health"):
            diagnostics._check_server("http://127.0.0.1:27002", 27001)

    monkeypatch.setattr(diagnostics, "local_json", lambda _: {
        "version": "different", "status": "ok", "count": 0,
    })
    with pytest.raises(diagnostics.SetupError, match="different Fidelis version"):
        diagnostics._check_server("http://127.0.0.1:27002", 27001)


def test_demo_requires_a_loopback_endpoint_before_model_request(monkeypatch):
    def never_called(_):
        pytest.fail("The demo attempted to contact a remote Ollama endpoint")

    monkeypatch.setattr(diagnostics, "local_json", never_called)
    with pytest.raises(diagnostics.SetupError, match="loopback HTTP URL"):
        diagnostics.check_ollama("http://192.0.2.1:11434", "nomic-embed-text", require_loopback=True)


def test_demo_listener_stops_when_parent_pipe_closes(tmp_path):
    from fidelis.demo import _listener

    environment, _, _, _ = _trial_env(tmp_path, 19420)
    config = tmp_path / "demo-config.json"
    config.write_text(json.dumps({"store_path": str(tmp_path / "trial-store")}))
    environment.pop("COGITO_STORE_PATH")
    log_path = tmp_path / "child.log"
    with log_path.open("wb") as output, log_path.open("r") as log:
        child = subprocess.Popen(
            [
                sys.executable, "-c", "from fidelis.demo import _serve_demo; _serve_demo()",
                "--host", "127.0.0.1", "--port", "0", "--config", str(config),
            ],
            env=environment, stdin=subprocess.PIPE, stdout=output, stderr=subprocess.STDOUT,
        )
        try:
            base_url = _listener(child, log)
            assert diagnostics.local_json(f"{base_url}/health")["store_loaded"] is False
            assert child.stdin is not None
            child.stdin.close()
            assert child.wait(timeout=10) == 0
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=5)


def test_service_install_preflight_checks_requested_tag(monkeypatch, capsys):
    from fidelis.init_cmd import _ollama_preflight

    with _server(lambda path, body: (200, {"models": [_MODEL]})) as (url, _):
        monkeypatch.setenv("COGITO_OLLAMA_URL", url)
        monkeypatch.setenv("COGITO_EMBED_MODEL", "nomic-embed-text:other")
        assert _ollama_preflight() == 2
        assert "ollama pull nomic-embed-text:other" in capsys.readouterr().err
        monkeypatch.setenv("COGITO_EMBED_MODEL", "nomic-embed-text")
        assert _ollama_preflight() == 0
