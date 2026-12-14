"""fidelis-server boots and answers GET /health without reachable Ollama.

This is the container's real console-script entry point
(`pyproject.toml` [project.scripts] fidelis-server = "fidelis.server:main").
Historically `server.main()` called `_boot(cfg)` eagerly, which imports mem0
and constructs `Memory.from_config(...)`; mem0's ollama embedder backend
calls `_ensure_model_exists()` during that construction, which raises a
`ConnectionError` when Ollama is unreachable — before the HTTP server ever
binds, so GET /health was unreachable too (server.py `_boot`, called from
`main()`). Registry inspectors (Glama et al.) start this exact entry point
with no Ollama running and only probe /health, so this must succeed.

Both OLLAMA_URL and COGITO_OLLAMA_URL aliases are set to a port nothing can
ever be listening on, matching tests/test_mcp_smoke_no_ollama.py's approach
for the stdio entry point.
"""

from __future__ import annotations

import errno
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path

import pytest

from fidelis.store_lease import StoreBusyError, store_lease

SRC = str(Path(__file__).resolve().parents[1] / "src")
# Cold interpreter startup can exceed ten seconds on hosted macOS runners.
# Warm liveness probes and teardown keep their separate, shorter deadlines.
_COLD_START_SECONDS = 60.0


def _lease_env(tmp_path: Path, label: str) -> dict[str, str]:
    home = tmp_path / f"{label}-home"
    home.mkdir()
    return {
        "HOME": str(home),
        "PATH": os.defpath,
        "PYTHONPATH": SRC,
        "FIDELIS_QUEUE_DIR": str(tmp_path / f"{label}-queue"),
        "MEM0_DIR": str(home / "mem0"),
        "MEM0_TELEMETRY": "False",
        "ANONYMIZED_TELEMETRY": "False",
        "POSTHOG_DISABLED": "1",
        "CHROMA_TELEMETRY_DISABLED": "True",
        "FIDELIS_RETRIEVAL_TELEMETRY": "0",
    }


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _wait_health(port: int, timeout_s: float = 10.0):
    deadline = time.monotonic() + timeout_s
    last_exc = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                return r.status, r.read()
        except Exception as e:  # noqa: silent — server still booting, retry
            last_exc = e
            time.sleep(0.25)
    raise AssertionError(f"server not healthy on :{port} within {timeout_s}s: {last_exc}")


def test_server_health_ok_without_ollama(tmp_path: Path):
    port = _free_port()
    env = {
        "PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin",
        "PYTHONPATH": SRC,
        "FIDELIS_PORT": str(port),
        "COGITO_PORT": str(port),
        "COGITO_STORE_PATH": str(tmp_path / "store"),
        "FIDELIS_QUEUE_DIR": str(tmp_path / "queue"),
        "COGITO_QUEUE_DIR": str(tmp_path / "queue"),
        # Unreachable on purpose (both aliases): guarantees no Ollama.
        "OLLAMA_URL": "http://127.0.0.1:1",
        "COGITO_OLLAMA_URL": "http://127.0.0.1:1",
        "ANONYMIZED_TELEMETRY": "False",
        "POSTHOG_DISABLED": "1",
        "CHROMA_TELEMETRY_DISABLED": "True",
    }
    proc = subprocess.Popen(
        [sys.executable, "-m", "fidelis.server"],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        status, body = _wait_health(port, timeout_s=_COLD_START_SECONDS)
        assert status == 200
        import json
        payload = json.loads(body)
        assert payload["status"] == "ok"
        # Memory has not been constructed yet — the lazy holder reports this
        # explicitly instead of blocking /health on an unreachable Ollama.
        assert payload.get("store_loaded") is False
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)


def test_server_post_endpoint_returns_503_without_ollama(tmp_path: Path):
    """A memory-backed POST endpoint must fail cleanly (503 JSON, no crash,
    no traceback) rather than raising when Ollama is unreachable, and the
    process must still be alive and answering /health afterward."""
    port = _free_port()
    env = {
        "PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin",
        "PYTHONPATH": SRC,
        "FIDELIS_PORT": str(port),
        "COGITO_PORT": str(port),
        "COGITO_STORE_PATH": str(tmp_path / "store"),
        "FIDELIS_QUEUE_DIR": str(tmp_path / "queue"),
        "COGITO_QUEUE_DIR": str(tmp_path / "queue"),
        "OLLAMA_URL": "http://127.0.0.1:1",
        "COGITO_OLLAMA_URL": "http://127.0.0.1:1",
        "ANONYMIZED_TELEMETRY": "False",
        "POSTHOG_DISABLED": "1",
        "CHROMA_TELEMETRY_DISABLED": "True",
    }
    proc = subprocess.Popen(
        [sys.executable, "-m", "fidelis.server"],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        _wait_health(port, timeout_s=_COLD_START_SECONDS)

        import json
        data = json.dumps({"text": "some query text"}).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/query",
            data=data, headers={"Content-Type": "application/json"}, method="POST",
        )
        try:
            urllib.request.urlopen(req, timeout=10)
            raise AssertionError("expected HTTPError 503")
        except urllib.error.HTTPError as e:
            assert e.code == 503
            body = json.loads(e.read())
            assert body == {"error": "memory store unavailable"}
            # Internal dependency configuration (embed_model, ollama_url) and
            # exception text must never reach the HTTP client.
            assert "ollama_url" not in body and "embed_model" not in body and "detail" not in body
            assert "error" in body

        # Process must still be alive and healthy after the failed request.
        status, _ = _wait_health(port, timeout_s=5.0)
        assert status == 200
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)


@contextmanager
def _server_process(command, env):
    with subprocess.Popen(
        command, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True,
    ) as proc:
        try:
            yield proc
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)


@pytest.mark.skipif(os.name != "posix", reason="POSIX store lease")
def test_one_writable_server_per_resolved_store(tmp_path):
    store = tmp_path / "primary store"
    store.mkdir()
    alias = tmp_path / "primary-alias"
    alias.symlink_to(store, target_is_directory=True)
    sibling_dir = tmp_path / "independent store"

    def runtime(label, path, port):
        config = tmp_path / f"{label}.json"
        config.write_text(json.dumps({
            "store_path": str(path), "port": port, "user_id": label,
            "ollama_url": "http://127.0.0.1:1",
        }))
        command = [sys.executable, "-B", "-m", "fidelis.server", "--config", str(config)]
        return command, _lease_env(tmp_path, label)

    first_port = _free_port()
    first = runtime("primary", store, first_port)
    with _server_process(*first) as running:
        assert _wait_health(first_port, timeout_s=_COLD_START_SECONDS)[0] == 200
        blocked_port = _free_port()
        duplicate = runtime("duplicate", alias, blocked_port)
        rejected = subprocess.run(
            duplicate[0], env=duplicate[1], capture_output=True, text=True, timeout=_COLD_START_SECONDS,
        )
        assert rejected.returncode == 1
        assert f"Fidelis store is in use: {store.resolve()}" in rejected.stderr
        assert "Connect clients to the running server" in rejected.stderr
        assert "COGITO_STORE_PATH" in rejected.stderr

        # A distinct server can bind the same port that the contender
        # attempted. Additional clients still reach the first server.
        with _server_process(*runtime("sibling", sibling_dir, blocked_port)):
            assert _wait_health(blocked_port, timeout_s=_COLD_START_SECONDS)[0] == 200
            assert _wait_health(first_port, timeout_s=10)[0] == 200

        running.terminate()
        output, _ = running.communicate(timeout=5)
        assert running.returncode == 0
        assert "Stopped cleanly" in output

    with _server_process(*runtime("replacement", alias, first_port)) as replacement:
        assert _wait_health(first_port, timeout_s=_COLD_START_SECONDS)[0] == 200
        replacement.kill()
        replacement.wait(timeout=5)
    with store_lease(store, exclusive=True):
        assert list(store.iterdir()) == []


@pytest.mark.skipif(os.name != "posix", reason="POSIX store lease")
def test_failed_bind_releases_lease_in_same_process(tmp_path, monkeypatch):
    from fidelis import server

    store = tmp_path / "bind-failure-store"
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        monkeypatch.setattr(
            server, "load",
            lambda _: {"store_path": str(store), "port": port, "user_id": "test"},
        )
        monkeypatch.setattr(sys, "argv", ["fidelis-server"])
        with pytest.raises(OSError) as exc:
            server.main()
        assert exc.value.errno == errno.EADDRINUSE
        with store_lease(store, exclusive=True):
            assert list(store.iterdir()) == []


@pytest.mark.skipif(os.name != "posix", reason="POSIX store lease")
def test_attempted_native_boot_keeps_lease_until_process_exit(tmp_path):
    port = _free_port()
    store = tmp_path / "teardown-store"
    config = tmp_path / "server.json"
    marker = tmp_path / "serve-returned"
    config.write_text(json.dumps({"port": port, "store_path": str(store)}))
    script = """
import os
import sys
from pathlib import Path
from fidelis import server

def fail_boot(_cfg):
    raise ConnectionError("synthetic partial Chroma boot")

server._boot = fail_boot
server.main()
Path(os.environ["FIDELIS_TEST_TEARDOWN_MARKER"]).touch()
sys.stdin.read(1)
"""
    env = _lease_env(tmp_path, "teardown")
    env["FIDELIS_TEST_TEARDOWN_MARKER"] = str(marker)
    command = [sys.executable, "-B", "-c", script, "--config", str(config)]
    with _server_process(command, env) as proc:
        assert _wait_health(port, timeout_s=_COLD_START_SECONDS)[0] == 200
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/query", data=b'{"text":"probe"}', method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(request, timeout=5)
        assert error.value.code == 503
        error.value.close()
        proc.terminate()
        deadline = time.monotonic() + 5
        while not marker.exists() and proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.025)
        assert marker.exists() and proc.poll() is None
        with pytest.raises(StoreBusyError), store_lease(store, exclusive=True):
            pass
        proc.communicate(input="x", timeout=5)
        assert proc.returncode == 0
    with store_lease(store, exclusive=True):
        pass


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
