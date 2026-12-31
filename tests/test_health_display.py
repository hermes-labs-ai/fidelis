"""CLI and MCP describe the same /health snapshot. The CLI first waits for a check in progress."""

import pytest

from fidelis import cli, mcp_server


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
    monkeypatch.setattr(cli.time, "sleep", lambda seconds: None)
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


def test_cli_waits_for_a_check_in_progress(monkeypatch, capsys):
    replies = [{"status": "degraded", "count": 5, "probe_refreshing": True}, {"status": "ok", "count": 5}]
    monkeypatch.setattr(cli, "_get", lambda path: replies.pop(0))
    monkeypatch.setattr(cli.time, "sleep", lambda seconds: None)
    cli.cmd_health(None)
    assert "status: ok" in capsys.readouterr().out and not replies
