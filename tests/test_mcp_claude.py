"""Exercise user-scope Claude MCP registration without reading a real profile."""

import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from fidelis import mcp_cmd


def args(*, settings=None, force=False):
    return SimpleNamespace(client="claude", settings=settings, scope=None, force=force)


@pytest.mark.parametrize("native_legacy_profile", (False, True))
def test_native_lifecycle_uses_selected_profile_and_keeps_legacy_file(
    tmp_path, monkeypatch, native_legacy_profile,
):
    config_path = tmp_path / ".claude.json"
    if native_legacy_profile:
        config_path.write_text("{}")
        config_path = tmp_path / ".config.json"
    legacy_path = tmp_path / "settings.local.json"
    entry = {"type": "stdio", "command": sys.executable, "args": [str(mcp_cmd.MCP_SERVER_FILE)]}
    legacy_path.write_text(json.dumps({"mcpServers": {"fidelis": entry}}))
    legacy_before = legacy_path.read_bytes()
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(mcp_cmd.shutil, "which", lambda name: f"/fake/{name}")
    calls = []
    other = {"type": "stdio", "command": "other", "args": []}
    config_path.write_text(json.dumps({"mcpServers": {"other": other}}))

    def run(command, **kwargs):
        calls.append(command)
        assert kwargs["stdin"] == kwargs["stdout"] == kwargs["stderr"] == subprocess.DEVNULL
        servers = json.loads(config_path.read_text())["mcpServers"]
        if command[2] == "add":
            servers["fidelis"] = entry
        else:
            del servers["fidelis"]
        config_path.write_text(json.dumps({"mcpServers": servers}))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(mcp_cmd.subprocess, "run", run)
    assert mcp_cmd.cmd_mcp_status(args()) == 1
    assert mcp_cmd.cmd_mcp_install(args()) == 0
    assert mcp_cmd.cmd_mcp_install(args()) == 0
    assert mcp_cmd.cmd_mcp_status(args()) == 0
    assert mcp_cmd.cmd_mcp_uninstall(args()) == 0
    assert mcp_cmd.cmd_mcp_uninstall(args()) == 0
    assert mcp_cmd.cmd_mcp_status(args()) == 1
    assert calls == [
        ["/fake/claude", "mcp", "add", "--scope", "user", "--transport", "stdio", "fidelis",
         "--", sys.executable, str(mcp_cmd.MCP_SERVER_FILE)],
        ["/fake/claude", "mcp", "remove", "--scope", "user", "fidelis"],
    ]
    assert json.loads(config_path.read_text()) == {"mcpServers": {"other": other}}
    assert legacy_path.read_bytes() == legacy_before


def test_native_conflict_leaves_foreign_config_and_details_private(tmp_path, monkeypatch, capsys):
    config_path = tmp_path / ".claude.json"
    config_path.write_text(json.dumps({"mcpServers": {"fidelis": {"command": "synthetic-private-command"}}}))
    before = config_path.read_bytes()
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(mcp_cmd.shutil, "which", lambda name: None)
    assert mcp_cmd.cmd_mcp_install(args(force=True)) == 1
    assert mcp_cmd.cmd_mcp_uninstall(args()) == 1
    assert mcp_cmd.cmd_mcp_status(args()) == 1
    stdio = capsys.readouterr()
    assert "differs from this installation" in stdio.err
    assert "claude mcp remove --scope user fidelis" in stdio.err
    assert "synthetic-private-command" not in stdio.err + stdio.out
    assert config_path.read_bytes() == before


def test_native_success_without_readback_is_not_reported_installed(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(mcp_cmd.shutil, "which", lambda name: f"/fake/{name}")
    monkeypatch.setattr(mcp_cmd.subprocess, "run", lambda argv, **kw: subprocess.CompletedProcess(argv, 0))
    assert mcp_cmd.cmd_mcp_install(args()) == 1
    assert "could not confirm" in capsys.readouterr().err


def test_explicit_settings_keep_existing_file_workflow(tmp_path, monkeypatch):
    selected = tmp_path / "selected.json"
    selected.write_text(json.dumps({"mcpServers": {"other": {"command": "other"}}}))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    chosen = args(settings=str(selected))
    assert mcp_cmd.cmd_mcp_install(chosen) == 0
    assert mcp_cmd.cmd_mcp_status(chosen) == 0
    assert mcp_cmd.cmd_mcp_uninstall(chosen) == 0
    assert json.loads(selected.read_text()) == {"mcpServers": {"other": {"command": "other"}}}
    assert not (tmp_path / ".claude.json").exists()
