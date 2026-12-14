"""Exercise the installed Fidelis first-use commands on a disposable runner."""

from __future__ import annotations

import json
import os
import platform
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from importlib.metadata import version
from pathlib import Path

import fidelis

EXPECTED_OUTPUT = (
    "Stored and recalled the exact sample note in a temporary Fidelis store.\n\n"
    "Atlas billing migration:\n"
    "Duplicate charges appeared in staging. Rolled back.\n"
    "Do not retry until the idempotency fix is verified.\n"
)
LISTENER = re.compile(r"^\[fidelis\] Listening on 127\.0\.0\.1:(\d+)$", re.M)
EMBED = re.compile(r'\bPOST\s+"/api/embed(?:dings)?"')
MISSING_MODEL = "nomic-embed-text:ubuntu-qualification-missing"


def check(condition, description):
    if not condition:
        raise RuntimeError(description)


def invoke(command, env, cwd):
    with subprocess.Popen(
        command, env=env, cwd=cwd, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        start_new_session=True,
    ) as process:
        try:
            stdout, stderr = process.communicate(timeout=140)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
            raise
        try:
            os.killpg(process.pid, 0)
        except ProcessLookupError:
            return process.returncode, stdout, stderr
        os.killpg(process.pid, signal.SIGKILL)
        raise RuntimeError(f"{Path(command[0]).name} left a running child process")


def request_health(port):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(f"http://127.0.0.1:{port}/health", timeout=2) as response:
        return json.load(response)


def doctor_checks(root, env, cli, model_url):
    store = root / "doctor-store"
    config = root / "doctor.json"
    missing_model_config = root / "doctor-missing-model.json"
    missing_provider_config = root / "doctor-missing-provider.json"
    base = {"ollama_url": model_url, "store_path": str(store)}
    config.write_text(json.dumps(base))
    missing_model_config.write_text(json.dumps({**base, "embed_model": MISSING_MODEL}))
    log_path = root / "service.log"
    check(not store.exists(), "Doctor started with persistent store artifacts")

    command = [
        cli.with_name("fidelis-server"), "--config", config, "--host", "127.0.0.1", "--port", "0",
    ]
    service_env = {
        **env, "FIDELIS_QUEUE_DIR": str(root / "doctor-queue"), "MEM0_DIR": str(root / "doctor-mem0"),
        "MEM0_TELEMETRY": "false", "ANONYMIZED_TELEMETRY": "false",
    }
    with log_path.open("wb") as output, subprocess.Popen(
        command, env=service_env, cwd=root, stdout=output, stderr=subprocess.STDOUT,
    ) as service:
        try:
            deadline = time.monotonic() + 40
            listener = None
            while service.poll() is None and time.monotonic() < deadline:
                listener = LISTENER.search(log_path.read_text())
                if listener:
                    break
                time.sleep(0.05)
            check(listener, "The temporary service failed to bind: " + log_path.read_text()[-2000:])
            port = int(listener[1])
            initial = request_health(port)
            check(initial["store_loaded"] is False, "The store was already loaded before doctor")
            check(not list(store.iterdir()), "The cold store is not empty")
            client = {**env, "FIDELIS_PORT": str(port)}
            status, output, error = invoke([cli, "doctor", "--config", config], client, root)
            check(status == 0 and not error, f"Healthy doctor failed: {output}\n{error}")
            for expected in (
                "Runtime dependencies are installed.",
                "The first memory request loads its store.",
                "Ollama has the embedding model.",
            ):
                check(expected in output, "Missing healthy diagnostic: " + expected)

            missing_status, _, missing_error = invoke(
                [cli, "doctor", "--config", missing_model_config], client, root,
            )
            check(
                missing_status == 1 and f"ollama pull {MISSING_MODEL}" in missing_error,
                f"Missing-model diagnosis returned {missing_status}: {missing_error}",
            )

            with socket.socket() as closed_provider:
                closed_provider.bind(("127.0.0.1", 0))
                closed_url = f"http://127.0.0.1:{closed_provider.getsockname()[1]}"
                missing_provider_config.write_text(json.dumps({**base, "ollama_url": closed_url}))
                unavailable_status, _, unavailable_error = invoke(
                    [cli, "doctor", "--config", missing_provider_config], client, root,
                )
                check(
                    unavailable_status == 1 and "Ollama is unreachable" in unavailable_error
                    and "ollama serve" in unavailable_error,
                    f"Unavailable Ollama diagnosis returned {unavailable_status}: {unavailable_error}",
                )
                demo_status, demo_out, demo_error = invoke(
                    [cli, "demo", "--ollama-url", closed_url], client, root,
                )
                check(
                    demo_status == 1 and not demo_out and "Ollama is unreachable" in demo_error,
                    f"Unavailable Ollama demo returned {demo_status}: {demo_out}\n{demo_error}",
                )
            final = request_health(port)
            check(final["store_loaded"] is False, "Doctor opened the store")
            check(not list(store.iterdir()), "Doctor created files in the empty store")
        finally:
            if service.poll() is None:
                service.terminate()
                try:
                    service.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    service.kill()
                    service.wait()
                    raise

    return {
        "healthy": {"exit": status, "stdout": output},
        "missing_model": {"exit": missing_status, "stderr": missing_error},
        "missing_provider": {"exit": unavailable_status, "stderr": unavailable_error},
        "store_loaded_before": initial["store_loaded"],
        "store_loaded_after": final["store_loaded"],
        "store_created_files": [],
        "demo_without_provider": {"exit": demo_status, "stderr": demo_error},
    }


def exercise(root, model_url, model_log):
    home = root / "home"
    scratch = root / "tmp"
    home.mkdir()
    scratch.mkdir()
    env = {"PATH": os.defpath, "HOME": str(home), "TMPDIR": str(scratch)}
    cli = Path(sys.executable).with_name("fidelis")
    check(Path(fidelis.__file__).is_relative_to(Path(sys.prefix)), "Fidelis import is outside the venv")
    check(not list(home.iterdir()) and not list(scratch.iterdir()), "Demo started with existing data")
    before = len(EMBED.findall(model_log.read_text()))
    status, output, error = invoke([cli, "demo", "--ollama-url", model_url], env, home)
    after = len(EMBED.findall(model_log.read_text()))
    check(status == 0 and output == EXPECTED_OUTPUT, f"Demo returned {status}: {output}\n{error}")
    check(after - before >= 2, "Fidelis did not make real Ollama store and query embedding calls")
    check(not list(scratch.iterdir()) and not list(home.iterdir()), "Demo left files")
    doctor = doctor_checks(root, env, cli, model_url)
    check(not list(scratch.iterdir()) and not list(home.iterdir()), "First-use checks left user files")
    return {
        "schema": "fidelis-ubuntu-firstuse-v1",
        "platform": platform.platform(),
        "python": platform.python_version(),
        "runtime": {name: version(name) for name in ("fidelis-memory", "chromadb", "mem0ai", "ollama")},
        "installed_module": str(Path(fidelis.__file__).relative_to(Path(sys.prefix))),
        "demo": {
            "exit": status, "stdout": output, "candidate_embedding_calls": after - before,
            "empty_home_and_temp_after": True, "background_processes_after": 0,
        },
        "doctor": doctor,
    }


if __name__ == "__main__":
    endpoint, work, model_log_name = sys.argv[1:]
    with tempfile.TemporaryDirectory(prefix="firstuse-", dir=work) as directory:
        answer = exercise(Path(directory), endpoint, Path(model_log_name))
    print(json.dumps(answer, indent=2))
