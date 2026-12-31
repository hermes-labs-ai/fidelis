"""Health snapshots and CLI probe retries."""

import pytest

from fidelis import cli, diagnostics, mcp_server


@pytest.mark.parametrize(
    "health, expected",
    [
        (
            {"status": "ok", "count": -1, "store_loaded": False},
            "unknown (store not loaded at health check)",
        ),
        (
            {
                "status": "degraded",
                "count": -1,
                "probe_refreshing": True,
                "search_error": "initializing",
            },
            "unknown (health check in progress)",
        ),
        (
            {"status": "degraded", "count": 5, "probe_refreshing": True},
            "5 (cached, health check in progress)",
        ),
        ({"status": "degraded", "count": -1, "search_error": "search_failing"}, "unknown"),
        ({"status": "degraded", "count": 5, "search_error": "search_failing"}, "5"),
        ({"status": "ok", "count": 17, "version": "0.2.2"}, "17"),
        ({"status": "ok", "count": 0}, "0"),
        ({"status": "ok", "count": 5, "store_loaded": True}, "5"),
    ],
)
def test_health_snapshot(monkeypatch, capsys, health, expected):
    requests = []

    def get(path):
        requests.append(path)
        if path == "/health":
            return {"version": "0.3.0", **health}
        assert path == "/stats"
        # A subsequent stats request can load a previously unloaded store.
        return {"current": 4, "superseded": 1, "index": "ok"}

    monkeypatch.setattr(cli, "_get", get)
    monkeypatch.setattr(mcp_server, "_http_get", get)
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    if health["status"] == "ok":
        cli.cmd_health(None)
    else:
        with pytest.raises(SystemExit) as stopped:
            cli.cmd_health(None)
        assert stopped.value.code == 1
    output = capsys.readouterr().out
    assert set(requests) == {"/health"}
    assert (len(requests) > 1) is bool(health.get("probe_refreshing"))
    requests.clear()
    result = mcp_server._tool_health({})
    assert requests == ["/health", "/stats"]
    assert "current: 4 | superseded: 1" in result
    for line in (output, result):
        assert [field.strip() for field in line.splitlines()[0].split("|")[:3]] == [
            f"status: {health['status']}",
            f"memories: {expected}",
            f"version: {health.get('version', '0.3.0')}",
        ]


def _clients(monkeypatch, read, sleep):
    monkeypatch.setattr(cli, "_get", read)
    monkeypatch.setattr(diagnostics, "local_json", read)
    monkeypatch.setattr("time.sleep", sleep)


BASE = dict(version=diagnostics.__version__, count=5, store_loaded=True)
URL = "http://127.0.0.1:29471"


def test_doctor_fails_during_stalled_refresh(monkeypatch, capsys):
    health = dict(BASE, status="degraded", probe_refreshing=True, problems=[])
    _clients(monkeypatch, lambda url: health, lambda seconds: None)
    monkeypatch.setattr(diagnostics, "check_dependencies", lambda: None)
    monkeypatch.setattr(diagnostics, "check_ollama", lambda *args: None)
    assert diagnostics.doctor(URL, None) == 1
    assert "checking" in capsys.readouterr().err


@pytest.mark.parametrize("client", ["health", "doctor"])
def test_client_waits_for_probe(monkeypatch, capsys, client):
    replies = [
        dict(BASE, status="degraded", probe_refreshing=True, problems=["Ollama is unreachable"]),
        dict(BASE, status="ok", problems=[]),
    ]

    _clients(monkeypatch, lambda path: replies.pop(0), lambda seconds: None)
    if client == "health":
        cli.cmd_health(None)
        assert "status: ok" in capsys.readouterr().out
    else:
        assert "is ready" in diagnostics._check_server(URL, 29471)
    assert not replies


def test_short_cache_can_be_observed_by_both_clients(monkeypatch):
    elapsed = [0.0]

    def probe(path):
        # A successful check finishes in 10 ms and expires 200 ms later.
        if elapsed[0] >= 0.21:
            elapsed[0] = 0
        busy = elapsed[0] < 0.01
        return {"status": "degraded" if busy else "ok", "count": 5,
                "version": diagnostics.__version__, "probe_refreshing": busy}

    _clients(monkeypatch, probe, lambda s: elapsed.__setitem__(0, elapsed[0] + s))
    cli.cmd_health(None)
    elapsed[0] = 0.0
    assert "is ready" in diagnostics._check_server(URL, 29471)


def test_failed_service_probe_reaches_both_clients(tmp_path, monkeypatch, capsys):
    import time
    from unittest.mock import MagicMock

    from tests.test_liveness_endpoint import _handler, _invoke_get

    monkeypatch.setenv("FIDELIS_QUEUE_DIR", str(tmp_path / "queue"))
    memory = MagicMock()
    memory.vector_store.collection.count.return_value = 5
    memory.vector_store.search.side_effect = OSError("synthetic backend failure")
    handler = _handler(memory)

    def read(_):
        return _invoke_get(handler, "/health")

    _clients(monkeypatch, read, time.sleep)
    with pytest.raises(SystemExit) as stopped:
        cli.cmd_health(None)
    assert stopped.value.code == 1
    assert "status: degraded" in capsys.readouterr().out
    with pytest.raises(diagnostics.SetupError, match="degraded") as failed:
        diagnostics._check_server(URL, 29471)
    assert "server's log" in str(failed.value)
    assert memory.vector_store.search.called


def test_doctor_keeps_legacy_search_advice(monkeypatch):
    health = dict(BASE, status="degraded", search_error="search_failing")
    monkeypatch.setattr(diagnostics, "local_json", lambda url: health)
    with pytest.raises(diagnostics.SetupError, match="search_failing") as failed:
        diagnostics._check_server(URL, 29471)
    assert "Check Ollama and the server's log." in str(failed.value)


@pytest.mark.parametrize("stats", [
    {"index": "ok", "queued": 9, "dead_letter": 5},
    {"http_status": 404, "error": "not found"},
    {"index": "unavailable"},
])
def test_mcp_preserves_snapshot_during_stats_lookup(monkeypatch, stats):
    health = dict(BASE, status="degraded", search_error="search_failing",
                  dead_letter_note="Check the queue.", queued=2, dead_letter=None)
    responses = {"/health": health, "/stats": stats}
    monkeypatch.setattr(mcp_server, "_http_get", responses.__getitem__)
    output = mcp_server._tool_health({})
    assert "search_failing" in output and "Check the queue." in output
    assert "queued: 2" in output and "dead_letter: unknown" in output


def test_unfinished_probe_is_not_success(monkeypatch, capsys):
    health = dict(BASE, status="ok", probe_refreshing=True)
    _clients(monkeypatch, lambda path: health, lambda seconds: None)
    with pytest.raises(SystemExit) as stopped:
        cli.cmd_health(None)
    assert stopped.value.code == 1 and "in progress" in capsys.readouterr().out
    with pytest.raises(diagnostics.SetupError, match="checking"):
        diagnostics._check_server(URL, 29471)


def test_stalled_probe_limits_slow_requests(monkeypatch):
    now = [0.0]
    monkeypatch.setattr("time.monotonic", lambda: now[0])

    def read(_):
        now[0] += 3
        return dict(BASE, status="degraded", probe_refreshing=True)

    _clients(monkeypatch, read, lambda seconds: None)
    with pytest.raises(SystemExit):
        cli.cmd_health(None)
    assert now[0] == 12
