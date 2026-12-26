"""Read-only registration checks, using temporary configs and fake host CLIs."""

import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from types import SimpleNamespace

import pytest

from fidelis import mcp_cmd


CLIENTS = ("claude", "codex", "cursor", "copilot", "gemini", "openclaw")
SECRET = "synthetic-token-do-not-print"


def arguments(client, **kwargs):
    return SimpleNamespace(client=client, settings=None, scope=None, **kwargs)


def current_entry(client):
    entry = {"command": sys.executable, "args": [str(mcp_cmd.MCP_SERVER_FILE)]}
    if client == "cursor":
        entry["type"] = "stdio"
    if client == "copilot":
        entry.update(type="stdio", tools=["*"])
    if client == "codex":
        return {"enabled": True, "transport": {"type": "stdio", **entry}}
    return entry


def snapshot(path):
    return {
        str(p.relative_to(path)): (p.read_bytes(), p.stat().st_mtime_ns)
        if p.is_file() else None
        for p in path.rglob("*")
    }


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.delenv("COPILOT_HOME", raising=False)
    monkeypatch.delenv("OPENCLAW_CONFIG_PATH", raising=False)
    monkeypatch.setattr(mcp_cmd, "DEFAULT_SETTINGS", tmp_path / ".claude.json")
    monkeypatch.setattr(mcp_cmd, "CURSOR_SETTINGS", tmp_path / ".cursor/mcp.json")
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    monkeypatch.setattr(mcp_cmd.shutil, "which", lambda name: f"/fake/{name}")

    def forbidden(*args, **kwargs):
        pytest.fail("status attempted a configuration mutation")

    monkeypatch.setattr(mcp_cmd, "_backup", forbidden)
    monkeypatch.setattr(mcp_cmd, "_atomic_write_json", forbidden)
    monkeypatch.setattr(mcp_cmd, "cmd_mcp_install", forbidden)
    monkeypatch.setattr(mcp_cmd, "cmd_mcp_uninstall", forbidden)
    return tmp_path


def config_path(client):
    return {
        "claude": mcp_cmd.DEFAULT_SETTINGS,
        "cursor": mcp_cmd.CURSOR_SETTINGS,
        "copilot": mcp_cmd.copilot_config_path(),
        "gemini": mcp_cmd.gemini_settings_path("user"),
        "openclaw": mcp_cmd.openclaw_config_path(),
    }[client]


def write_entry(client, entry):
    path = config_path(client)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"mcpServers": {"fidelis": entry}}))
    return path


@pytest.mark.parametrize("client", CLIENTS)
@pytest.mark.parametrize("state", ("configured", "absent", "conflict", "unavailable"))
def test_registration_states_are_read_only(client, state, isolated, monkeypatch, capsys):
    entry = current_entry(client) if state == "configured" else {"command": SECRET}
    if client != "codex" and state != "absent":
        path = write_entry(client, entry)
        if state == "unavailable" and client != "openclaw":
            path.write_text(SECRET)
    calls = []

    def run(argv, **kwargs):
        calls.append(argv)
        assert kwargs["timeout"] == 5.0
        if client == "gemini":
            assert argv == ["/fake/gemini", "--version"]
            return subprocess.CompletedProcess(argv, 0, "0.1.19", "")
        if client == "codex":
            assert argv == ["/fake/codex", "mcp", "get", "fidelis", "--json"]
            if state == "absent":
                return subprocess.CompletedProcess(argv, 1, "", "No MCP server named 'fidelis' found.")
            if state == "unavailable":
                return subprocess.CompletedProcess(argv, 1, "", SECRET)
        else:
            assert argv in (["/fake/openclaw", *mcp_cmd.openclaw_show_arguments()],
                            ["/fake/openclaw", *mcp_cmd.openclaw_list_arguments()])
            assert kwargs["env"]["OPENCLAW_CONFIG_PATH"] == str(config_path(client))
            if state == "unavailable":
                return subprocess.CompletedProcess(argv, 1, SECRET, SECRET)
        return subprocess.CompletedProcess(argv, 0, json.dumps(entry), "")

    monkeypatch.setattr(mcp_cmd.subprocess, "run", run)
    before = snapshot(isolated)
    for method in ("mkdir", "write_text", "write_bytes"):
        monkeypatch.setattr(Path, method, lambda *a, **kw: pytest.fail("status attempted a filesystem write"))
    assert mcp_cmd.cmd_mcp_status(arguments(client)) == (0 if state == "configured" else 1)
    output = capsys.readouterr()
    assert output.out.startswith(f"{client}: {state}\nnext: ")
    assert not output.err
    for private in (SECRET, str(isolated), str(mcp_cmd.MCP_SERVER_FILE), sys.executable):
        assert private not in output.out
    assert snapshot(isolated) == before
    if client in ("claude", "cursor", "copilot"):
        assert calls == []


@pytest.mark.parametrize("client", CLIENTS)
@pytest.mark.parametrize("flag,value", (("enabled", False), ("enabled", "true"),
                                       ("enabled", 1), ("disabled", True), ("disabled", None)))
def test_disabled_or_noncanonical_enable_flags_conflict(client, flag, value, isolated, monkeypatch, capsys):
    entry = current_entry(client)
    entry[flag] = value
    if client not in ("codex", "openclaw"):
        write_entry(client, entry)
    elif client == "openclaw":
        write_entry(client, {})

    def run(argv, **kwargs):
        payload = "0.1.19" if client == "gemini" else json.dumps(entry)
        return subprocess.CompletedProcess(argv, 0, payload, "")

    monkeypatch.setattr(mcp_cmd.subprocess, "run", run)
    assert mcp_cmd.cmd_mcp_status(arguments(client)) == 1
    assert capsys.readouterr().out.startswith(f"{client}: conflict\n")


@pytest.mark.parametrize("entry,state", [
    (None, "unavailable"), ([], "unavailable"), ("bad", "unavailable"),
    ({"transport": None}, "conflict"), ({"transport": "bad"}, "conflict"),
    ({"transport": {"command": sys.executable, "args": None}}, "conflict"),
    ({"transport": {"command": sys.executable, "args": "bad"}}, "conflict"),
    ({"transport": {"command": sys.executable, "args": [], "type": "http"}}, "conflict"),
    ({"transport": {"command": sys.executable, "args": [str(mcp_cmd.MCP_SERVER_FILE)],
                    "type": "http"}}, "conflict"),
])
def test_codex_malformed_entries_fail_safely(entry, state, isolated, monkeypatch, capsys):
    monkeypatch.setattr(mcp_cmd.subprocess, "run", lambda argv, **kw:
                        subprocess.CompletedProcess(argv, 0, json.dumps(entry), ""))
    assert mcp_cmd.cmd_mcp_status(arguments("codex")) == 1
    assert capsys.readouterr().out.startswith(f"codex: {state}\n")


@pytest.mark.parametrize("stderr,state", (
    ("No MCP server named 'fidelis' found.", "absent"),
    ("\nError: No MCP server named 'fidelis' found.\n", "absent"),
    (f"Cannot read {SECRET}; No MCP server named 'fidelis' found.", "unavailable"),
    ("No MCP server named 'other' found.", "unavailable"),
))
def test_codex_absent_requires_the_exact_native_message(stderr, state, isolated, monkeypatch, capsys):
    monkeypatch.setattr(mcp_cmd.subprocess, "run", lambda argv, **kw:
                        subprocess.CompletedProcess(argv, 1, "", stderr))
    assert mcp_cmd.cmd_mcp_status(arguments("codex")) == 1
    output = capsys.readouterr()
    assert output.out.startswith(f"codex: {state}\n")
    assert SECRET not in output.out
    assert not output.err


def test_codex_old_venv_symlink_is_not_current_install(isolated, monkeypatch, capsys):
    old_python = isolated / "old-venv-python"
    old_python.symlink_to(sys.executable)
    entry = current_entry("codex")
    entry["transport"]["command"] = str(old_python)
    assert mcp_cmd._is_fidelis_codex_entry(entry)  # Existing mutation ownership is broader.
    monkeypatch.setattr(mcp_cmd.subprocess, "run", lambda argv, **kw:
                        subprocess.CompletedProcess(argv, 0, json.dumps(entry), ""))
    assert mcp_cmd.cmd_mcp_status(arguments("codex")) == 1
    output = capsys.readouterr().out
    assert output.startswith("codex: conflict\n")
    assert "remove it there before running fidelis mcp install --client codex" in output
    assert "--force" not in output


@pytest.mark.parametrize("client", ("claude", "cursor", "copilot", "gemini"))
@pytest.mark.parametrize("payload,expected", (
    ("[]", "unavailable"),
    ('{"mcpServers": []}', "unavailable"),
    ('{"mcpServers": null}', "unavailable"),
    ('{"mcpServers":{"fidelis":null}}', "conflict"),
))
def test_json_shape_and_present_null_are_not_absence(client, payload, expected, isolated, monkeypatch, capsys):
    path = write_entry(client, {})
    path.write_text(payload)
    monkeypatch.setattr(mcp_cmd.subprocess, "run", lambda argv, **kw:
                        subprocess.CompletedProcess(argv, 0, "0.1.19", ""))
    assert mcp_cmd.cmd_mcp_status(arguments(client)) == 1
    assert capsys.readouterr().out.startswith(f"{client}: {expected}\n")


@pytest.mark.parametrize("client", ("claude", "cursor", "copilot", "gemini", "openclaw"))
def test_unreadable_is_unavailable_not_absent(client, isolated, monkeypatch, capsys):
    monkeypatch.setattr(mcp_cmd.subprocess, "run", lambda argv, **kw:
                        subprocess.CompletedProcess(argv, 0, "0.1.19", ""))
    def denied(*args, **kwargs):
        raise PermissionError(SECRET)

    if client == "openclaw":
        monkeypatch.setattr(Path, "stat", denied)
    else:
        monkeypatch.setattr(mcp_cmd.os, "open", denied)
    assert mcp_cmd.cmd_mcp_status(arguments(client)) == 1
    output = capsys.readouterr()
    assert output.out.startswith(f"{client}: unavailable\n")
    assert SECRET not in output.out + output.err


@pytest.mark.parametrize("client", ("claude", "cursor", "copilot"))
def test_local_registration_allows_metadata_on_exact_stdio_launch(client, isolated, capsys):
    entry = {**current_entry(client), "env": {"EXAMPLE": SECRET}}
    if client == "copilot":
        entry.update(type="local", cwd=str(isolated), timeout=1000, tools=["fidelis_health"])
    if client == "cursor":
        entry.pop("type")  # Native command-based entries can omit the transport type.
    write_entry(client, entry)
    before = snapshot(isolated)
    assert mcp_cmd.cmd_mcp_status(arguments(client)) == 0
    output = capsys.readouterr()
    assert output.out.startswith(f"{client}: configured\n")
    assert SECRET not in output.out + output.err
    assert snapshot(isolated) == before


@pytest.mark.parametrize("client", ("claude", "cursor", "copilot"))
@pytest.mark.parametrize("transport", ({"url": "https://example.invalid/mcp"}, {"type": "http"}))
def test_local_registration_rejects_remote_selectors(client, transport, isolated, capsys):
    write_entry(client, {**current_entry(client), **transport})
    assert mcp_cmd.cmd_mcp_status(arguments(client)) == 1
    assert capsys.readouterr().out.startswith(f"{client}: conflict\n")


@pytest.mark.parametrize("client", ("claude", "cursor", "copilot", "gemini"))
def test_status_follows_regular_symlinks_and_rejects_fifo_replacements(client, isolated, monkeypatch, capsys):
    monkeypatch.setattr(mcp_cmd.subprocess, "run", lambda argv, **kw:
                        subprocess.CompletedProcess(argv, 0, "0.1.19", ""))
    path = write_entry(client, current_entry(client))
    regular = path.with_suffix(".real.json")
    path.rename(regular)
    path.symlink_to(regular)
    assert mcp_cmd.cmd_mcp_status(arguments(client)) == 0
    assert capsys.readouterr().out.startswith(f"{client}: configured\n")

    fifo = isolated / "fifo"
    os.mkfifo(fifo)
    native_open = os.open

    def replace_before_open(selected, flags, *args, **kwargs):
        if selected == path:
            assert flags & os.O_NONBLOCK
            path.unlink()
            path.symlink_to(fifo)
        return native_open(selected, flags, *args, **kwargs)

    monkeypatch.setattr(mcp_cmd.os, "open", replace_before_open)
    assert mcp_cmd.cmd_mcp_status(arguments(client)) == 1
    assert capsys.readouterr().out.startswith(f"{client}: unavailable\n")


@pytest.mark.parametrize("client", ("claude", "cursor", "copilot", "gemini", "openclaw"))
def test_status_config_size_limit(client, isolated, monkeypatch, capsys):
    write_entry(client, current_entry(client))
    monkeypatch.setattr(mcp_cmd, "STATUS_CONFIG_MAX_BYTES", 8)

    def run(argv, **kwargs):
        assert client == "gemini" and argv == ["/fake/gemini", "--version"]
        return subprocess.CompletedProcess(argv, 0, "0.1.19", "")

    monkeypatch.setattr(mcp_cmd.subprocess, "run", run)
    assert mcp_cmd.cmd_mcp_status(arguments(client)) == 1
    assert capsys.readouterr().out.startswith(f"{client}: unavailable\n")


def test_status_checks_actual_bytes_when_a_config_grows(isolated, monkeypatch, capsys):
    path = write_entry("claude", current_entry("claude"))
    original = path.stat()
    monkeypatch.setattr(mcp_cmd, "STATUS_CONFIG_MAX_BYTES", original.st_size)
    native_fstat = os.fstat

    def grow_after_stat(fd):
        info = native_fstat(fd)
        if (info.st_dev, info.st_ino) == (original.st_dev, original.st_ino):
            with path.open("ab") as config:
                config.write(b" ")
        return info

    monkeypatch.setattr(mcp_cmd.os, "fstat", grow_after_stat)
    assert mcp_cmd.cmd_mcp_status(arguments("claude")) == 1
    assert capsys.readouterr().out.startswith("claude: unavailable\n")


def test_openclaw_nonregular_settings_are_not_sent_to_native_cli(isolated, monkeypatch, capsys):
    path = config_path("openclaw")
    path.parent.mkdir(parents=True)
    os.mkfifo(path)
    monkeypatch.setattr(mcp_cmd.subprocess, "run", lambda *a, **kw: pytest.fail("started native CLI"))
    assert mcp_cmd.cmd_mcp_status(arguments("openclaw")) == 1
    assert capsys.readouterr().out.startswith("openclaw: unavailable\n")


@pytest.mark.parametrize("client", ("claude", "openclaw"))
def test_status_dangling_config_symlink_is_unavailable(client, isolated, monkeypatch, capsys):
    path = config_path(client)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(isolated / "missing.json")
    monkeypatch.setattr(mcp_cmd.subprocess, "run", lambda *a, **kw: pytest.fail("started native CLI"))
    assert mcp_cmd.cmd_mcp_status(arguments(client)) == 1
    assert capsys.readouterr().out.startswith(f"{client}: unavailable\n")
    assert path.is_symlink()


@pytest.mark.parametrize("client", ("codex", "gemini", "openclaw"))
@pytest.mark.parametrize("failure", (PermissionError(SECRET), UnicodeError(SECRET),
                                      subprocess.TimeoutExpired(SECRET, 5, output=SECRET)))
def test_native_failure_never_leaks_diagnostics(client, failure, isolated, monkeypatch, capsys):
    if client == "openclaw":
        write_entry(client, {})

    def fail(argv, **kwargs):
        assert kwargs["timeout"] == 5.0
        raise failure

    monkeypatch.setattr(mcp_cmd.subprocess, "run", fail)
    assert mcp_cmd.cmd_mcp_status(arguments(client)) == 1
    output = capsys.readouterr()
    assert output.out.startswith(f"{client}: unavailable\n")
    assert SECRET not in output.out + output.err


@pytest.mark.parametrize("rc,version", ((1, "0.1.19"), (0, "broken"), (0, "0.1.18")))
def test_gemini_version_must_be_confirmed_before_config_read(rc, version, isolated, monkeypatch, capsys):
    monkeypatch.setattr(mcp_cmd.subprocess, "run", lambda argv, **kw:
                        subprocess.CompletedProcess(argv, rc, version, SECRET))
    monkeypatch.setattr(mcp_cmd, "_status_json_servers", lambda *a, **kw: pytest.fail("version failure continued"))
    assert mcp_cmd.cmd_mcp_status(arguments("gemini")) == 1
    output = capsys.readouterr()
    assert output.out.startswith("gemini: unavailable\n")
    assert SECRET not in output.out + output.err


def test_openclaw_failed_show_uses_valid_list(isolated, monkeypatch, capsys):
    write_entry("openclaw", {})
    calls = []

    def run(argv, **kwargs):
        calls.append(argv)
        assert kwargs["timeout"] == 5.0
        if "show" in argv:
            return subprocess.CompletedProcess(argv, 1, json.dumps({"ok": False, "error": {"message": SECRET}}), SECRET)
        return subprocess.CompletedProcess(argv, 0, json.dumps({"fidelis": current_entry("openclaw")}), "")

    monkeypatch.setattr(mcp_cmd.subprocess, "run", run)
    assert mcp_cmd.cmd_mcp_status(arguments("openclaw")) == 0
    assert len(calls) == 2
    assert SECRET not in capsys.readouterr().out


@pytest.mark.parametrize("client", ("gemini", "openclaw"))
def test_native_strict_matchers_keep_benign_metadata(client, isolated, monkeypatch, capsys):
    entry = {**current_entry(client), "description": SECRET, "enabled": True, "disabled": False,
             "type": "stdio", "transport": "stdio"}
    write_entry(client, entry)
    monkeypatch.setattr(mcp_cmd.subprocess, "run", lambda argv, **kw:
                        subprocess.CompletedProcess(argv, 0, "0.1.19" if client == "gemini" else json.dumps(entry), ""))
    assert mcp_cmd.cmd_mcp_status(arguments(client)) == 0
    assert SECRET not in capsys.readouterr().out


@pytest.mark.parametrize("client", ("gemini", "openclaw"))
@pytest.mark.parametrize("selector", ("url", "httpUrl", "type", "transport"))
def test_native_remote_selectors_conflict_with_matching_stdio_command(
    client, selector, isolated, monkeypatch, capsys,
):
    value = f"https://example.invalid/{SECRET}" if selector in ("url", "httpUrl") else "sse"
    entry = {**current_entry(client), selector: value}
    write_entry(client, entry)
    before = snapshot(isolated)
    monkeypatch.setattr(mcp_cmd.subprocess, "run", lambda argv, **kw:
                        subprocess.CompletedProcess(argv, 0, "0.1.19" if client == "gemini" else json.dumps(entry), ""))
    assert mcp_cmd.cmd_mcp_status(arguments(client)) == 1
    output = capsys.readouterr()
    assert output.out.startswith(f"{client}: conflict\n")
    assert SECRET not in output.out
    assert not output.err
    assert snapshot(isolated) == before


@pytest.mark.parametrize("client", CLIENTS)
def test_missing_native_cli_and_option_constraints(client, isolated, monkeypatch, capsys):
    monkeypatch.setattr(mcp_cmd.shutil, "which", lambda name: None)
    args = arguments(client)
    if client not in ("codex", "gemini", "openclaw"):
        args.scope = "project"
    assert mcp_cmd.cmd_mcp_status(args) == 1
    assert capsys.readouterr().out.startswith(f"{client}: unavailable\n")


def test_gemini_scope_collision_and_unsupported_settings(isolated, monkeypatch, capsys):
    monkeypatch.chdir(isolated)
    args = arguments("gemini")
    args.scope = "project"
    assert mcp_cmd.cmd_mcp_status(args) == 1
    for client in ("gemini", "codex"):
        args = arguments(client)
        args.settings = SECRET
        assert mcp_cmd.cmd_mcp_status(args) == 1
    output = capsys.readouterr()
    assert output.out.count(": unavailable\n") == 3
    assert SECRET not in output.out + output.err


def test_existing_helper_calls_omit_timeout_by_default(isolated, monkeypatch):
    calls = []

    def run(argv, **kwargs):
        calls.append(kwargs)
        assert "timeout" not in kwargs
        payload = "0.1.19" if "--version" in argv else json.dumps(current_entry("openclaw"))
        return subprocess.CompletedProcess(argv, 0, payload, "")

    monkeypatch.setattr(mcp_cmd.subprocess, "run", run)
    mcp_cmd._codex_get("codex")
    mcp_cmd._gemini_version("gemini")
    path = write_entry("openclaw", {})
    mcp_cmd._openclaw_state("openclaw", path)
    assert len(calls) == 3


@pytest.mark.parametrize("client", ("claude", "cursor", "copilot", "openclaw"))
def test_settings_override_reads_only_selected_file(client, isolated, monkeypatch, capsys):
    selected = isolated / "selected.json"
    entry = current_entry(client)
    selected.write_text(json.dumps({"mcpServers": {"fidelis": entry}}))
    args = arguments(client)
    args.settings = str(selected)

    def run(argv, **kwargs):
        assert kwargs["env"]["OPENCLAW_CONFIG_PATH"] == str(selected)
        return subprocess.CompletedProcess(argv, 0, json.dumps(entry), "")

    monkeypatch.setattr(mcp_cmd.subprocess, "run", run)
    before = snapshot(isolated)
    assert mcp_cmd.cmd_mcp_status(args) == 0
    assert capsys.readouterr().out.startswith(f"{client}: configured\n")
    assert snapshot(isolated) == before
    assert not config_path(client).exists()


@pytest.mark.parametrize("client,variable", (("copilot", "COPILOT_HOME"),
                                            ("openclaw", "OPENCLAW_CONFIG_PATH")))
def test_status_preserves_existing_environment_path_selection(client, variable, isolated, monkeypatch, capsys):
    selected = isolated / "selected.json"
    if client == "copilot":
        monkeypatch.setenv(variable, str(isolated))
        selected = isolated / "mcp-config.json"
    else:
        monkeypatch.setenv(variable, str(selected))
    entry = current_entry(client)
    selected.write_text(json.dumps({"mcpServers": {"fidelis": entry}}))

    def run(argv, **kwargs):
        assert kwargs["env"]["OPENCLAW_CONFIG_PATH"] == str(selected)
        return subprocess.CompletedProcess(argv, 0, json.dumps(entry), "")

    monkeypatch.setattr(mcp_cmd.subprocess, "run", run)
    assert mcp_cmd.cmd_mcp_status(arguments(client)) == 0
    assert capsys.readouterr().out.startswith(f"{client}: configured\n")


def test_gemini_project_jsonc_uses_selected_scope(isolated, monkeypatch, capsys):
    write_entry("gemini", {"command": "foreign"})
    project_path = mcp_cmd.gemini_settings_path("project")
    project_path.parent.mkdir()
    project_path.write_text("// keep comments\n" + json.dumps({"mcpServers": {"fidelis": current_entry("gemini")}}))
    monkeypatch.setattr(mcp_cmd.subprocess, "run", lambda argv, **kw:
                        subprocess.CompletedProcess(argv, 0, "0.1.19", ""))
    args = arguments("gemini")
    args.scope = "project"
    before = snapshot(isolated)
    assert mcp_cmd.cmd_mcp_status(args) == 0
    assert capsys.readouterr().out.startswith("gemini: configured\n")
    assert snapshot(isolated) == before


def test_actual_cli_help_and_status_dispatch_use_only_read_commands(tmp_path):
    """The real argparse/dispatch/subprocess path, with no user host state."""
    home = tmp_path / "home"
    home.mkdir()
    project = tmp_path / "project"
    project.mkdir()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_host = tmp_path / "fake_host.py"
    fake_host.write_text("""
import json, os, pathlib, sys
name, *args = sys.argv[1:]
if name == 'gemini':
    assert args == ['--version'], args
    print('0.1.19')
else:
    assert args == ['mcp', 'get', 'fidelis', '--json'] if name == 'codex' else args == ['mcp', 'show', 'fidelis', '--json'], args
    print(pathlib.Path(os.environ['STATUS_PAYLOAD']).read_text())
""")
    for client in ("codex", "gemini", "openclaw"):
        executable = bin_dir / client
        executable.write_text(
            f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(fake_host))} {client} "$@"\n'
        )
        executable.chmod(0o700)
    payload = tmp_path / "payload.json"
    env = {**os.environ, "HOME": str(home), "PATH": str(bin_dir),
           "PYTHONPATH": str(Path(mcp_cmd.__file__).parents[1]),
           "PYTHONDONTWRITEBYTECODE": "1", "STATUS_PAYLOAD": str(payload)}
    env.pop("CLAUDE_CONFIG_DIR", None)
    env.pop("COPILOT_HOME", None)
    env.pop("OPENCLAW_CONFIG_PATH", None)

    def cli(*argv):
        return subprocess.run([sys.executable, "-m", "fidelis.cli", "mcp", *argv],
                              cwd=project, env=env, capture_output=True, text=True, timeout=10)

    discovery = cli("--help")
    assert discovery.returncode == 0 and "Inspect saved MCP registration" in discovery.stdout
    help_result = cli("status", "--help")
    assert help_result.returncode == 0
    assert all(client in help_result.stdout for client in CLIENTS)
    assert "--scope" in help_result.stdout and "--settings" in help_result.stdout
    assert "--force" not in help_result.stdout
    assert list(home.rglob("*")) == []
    for client in CLIENTS:
        entry = current_entry(client)
        path = home / {"claude": ".claude.json", "cursor": ".cursor/mcp.json",
                       "copilot": ".copilot/mcp-config.json", "gemini": ".gemini/settings.json",
                       "openclaw": ".openclaw/openclaw.json", "codex": "unused.json"}[client]
        if client != "codex":
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"mcpServers": {"fidelis": entry}}))
        payload.write_text(json.dumps(entry))
        before = snapshot(tmp_path)
        result = cli("status", "--client", client)
        assert result.returncode == 0, result.stderr + result.stdout
        assert result.stdout.startswith(f"{client}: configured\n")
        assert not result.stderr
        assert snapshot(tmp_path) == before
