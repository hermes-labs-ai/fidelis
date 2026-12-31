"""Check readiness, queued identity and teardown in the local service fixture."""
import json
import socket
import subprocess
import sys
import time

import pytest

from tests.loopback_service import isolated_service, request, tool_text


def test_provider_keeps_its_port_during_outages(tmp_path):
    with isolated_service(tmp_path, ollama_up=False, start=False) as (_, provider):
        url = provider.url
        for _ in range(2):
            with socket.socket() as other, pytest.raises(OSError):
                other.bind(("127.0.0.1", provider.port))
            with pytest.raises(ConnectionError):
                request(url, "/api/tags")
            provider.start()
            assert request(url, "/api/tags")[1]["models"]
            assert provider.url == url
            provider.stop()
    assert provider._server is None and not provider._thread.is_alive()


def test_restart_keeps_the_queued_id(tmp_path, monkeypatch):
    monkeypatch.setenv("COGITO_OLLAMA_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("FIDELIS_QUEUE_DIR", str(tmp_path / "outside"))
    text = "The synthetic compass points toward the orange gate."
    with isolated_service(tmp_path) as (service, provider):
        first = service.process
        assert service.env["COGITO_OLLAMA_URL"] == provider.url
        assert service.get("/live")[1]["status"] == "alive"
        assert service.post("/store", {"text": "A separate warmup note."})[1]["status"] == "stored"
        provider.refuse = lambda texts: True
        code, ack = service.post("/store", {"text": text})
        assert (code, ack["status"]) == (200, "queued")
        service.stop()
        assert first.poll() is not None
        queued, = service.queue.glob("*.json")
        assert json.loads(queued.read_text())["id"] == ack["id"]
        provider.refuse = None
        service.start()
        second = service.process
        assert first is not second
        assert service.get("/replay")[1]["remaining"] == 0
        assert service.post("/get", {"id": ack["id"]})[1]["text"] == text
        assert not queued.exists()
        # Readiness probes run off the request path. Wait for the post-replay count.
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            code, health = service.get("/health")
            if (code == 200 and health["status"] == "ok" and health["count"] == 2
                    and not health["probe_refreshing"]):
                break
            time.sleep(0.05)
        else:
            pytest.fail("health did not report both memories after replay")
        assert service.cli("health").returncode == 0
        assert "memories: 2" in tool_text(service.mcp(("fidelis_health", {}))[0])
    assert second.poll() is not None and provider._server is None
    assert not (tmp_path / "outside").exists()


def test_startup_failure_reaps_child_and_stops_provider(tmp_path, monkeypatch):
    launch = subprocess.Popen
    children = []

    def exit_early(argv, **kwargs):
        child = launch([sys.executable, "-c", "raise SystemExit(3)"], **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(subprocess, "Popen", exit_early)
    with pytest.raises(AssertionError, match="did not start"):
        with isolated_service(tmp_path, start=False) as (service, provider):
            service.start()
    assert len(children) == 1 and children[0].returncode == 3
    assert service.process is None and provider._server is None
