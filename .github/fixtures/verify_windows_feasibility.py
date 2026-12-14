"""Measure Windows installation and the current native service boundaries."""

from __future__ import annotations

import json
import os
import platform
import socket
import subprocess
import sys
import tempfile
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.metadata import version
from pathlib import Path

import fidelis

VERSION = "0.3.0rc2"
MODEL = "nomic-embed-text"
TEST_DIGEST = "a" * 64
STORE_EXAMPLE = "Valve position is open.\r\nRecorder's marks: \u0394 and \u03a9."
CHROMA_PROBE = """
import json
import sys

import chromadb

phase, path, text = sys.argv[1:]
client = chromadb.PersistentClient(path=path)
try:
    if phase == "write":
        collection = client.create_collection("fidelis_windows_fixture", embedding_function=None)
        collection.add(
            ids=["valve-note"], documents=[text], metadatas=[{"source": "synthetic-native"}],
            embeddings=[[1.0, 0.0, 0.0]],
        )
        print(json.dumps({"stored": collection.count()}))
    else:
        collection = client.get_collection("fidelis_windows_fixture", embedding_function=None)
        result = collection.query(query_embeddings=[[1.0, 0.0, 0.0]], n_results=1)
        print(json.dumps({"id": result["ids"][0][0], "text": result["documents"][0][0],
                          "source": result["metadatas"][0][0]["source"]}))
finally:
    client.close()
"""


def require(condition, detail):
    if not condition:
        raise RuntimeError(detail)


def capture(result):
    return {"exit": result.returncode, "stdout": result.stdout, "stderr": result.stderr}


def invoke(command, env, cwd, *, stdin=None):
    return subprocess.run(
        command, env=env, cwd=cwd, input=stdin, encoding="utf-8", errors="replace",
        capture_output=True, timeout=80,
    )


@contextmanager
def loopback_fixture():
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            requests.append(("POST", self.path))
            self.send_error(503, "No embedding or memory operation is configured")

        def do_GET(self):
            requests.append(("GET", self.path))
            if self.path == "/api/tags":
                payload = {"models": [{"model": MODEL + ":latest", "digest": TEST_DIGEST}]}
            elif self.path == "/health":
                payload = {"version": VERSION, "status": "ok", "count": -1, "store_loaded": False}
            else:
                self.send_error(404)
                return
            response = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", server.server_port, requests
        finally:
            server.shutdown()
            thread.join(timeout=4)


def probe_chroma(root, env):
    backend_store = root / "Native Chroma store"
    results = [
        invoke([sys.executable, "-I", "-c", CHROMA_PROBE, phase, backend_store, STORE_EXAMPLE], env, root)
        for phase in ("write", "read")
    ]
    require(all(run.returncode == 0 for run in results), [capture(run) for run in results])
    stored, restored = [json.loads(result.stdout) for result in results]
    require(stored == {"stored": 1}, stored)
    require(restored == {"id": "valve-note", "text": STORE_EXAMPLE, "source": "synthetic-native"}, restored)
    return backend_store, restored


def exercise(root):
    require(os.name == "nt", "An actual Windows runner is required")
    private_profile = root / "profile"
    private_temp = root / "temp"
    private_profile.mkdir()
    private_temp.mkdir()
    env = {key: os.environ[key] for key in ("PATH", "SystemRoot", "WINDIR") if key in os.environ}
    env["PATH"] = os.pathsep.join((str(Path(sys.executable).parent), env["PATH"]))
    env.update({
        "HOME": str(private_profile), "USERPROFILE": str(private_profile),
        "TMP": str(private_temp), "TEMP": str(private_temp), "PYTHONUTF8": "1",
        "MEM0_DIR": str(root / "mem0"), "FIDELIS_QUEUE_DIR": str(root / "queue"),
        "MEM0_TELEMETRY": "false", "ANONYMIZED_TELEMETRY": "false",
    })
    require(Path(fidelis.__file__).is_relative_to(Path(sys.prefix)), "Fidelis import is outside the wheel venv")
    cli = Path(sys.executable).with_name("fidelis.exe")
    help_output = invoke([cli, "--help"], env, root)
    require(
        help_output.returncode == 0 and all(item in help_output.stdout for item in ("demo", "doctor")),
        capture(help_output),
    )
    backend_store, backend_record = probe_chroma(root, env)
    native_home = invoke(
        [sys.executable, "-I", "-c", "from pathlib import Path; print(Path.home())"], env, root,
    )
    require(native_home.returncode == 0 and Path(native_home.stdout.rstrip()) == private_profile, capture(native_home))
    home_only = {key: value for key, value in env.items() if key != "USERPROFILE"}
    home_only_result = invoke(
        [sys.executable, "-I", "-c", "from pathlib import Path; print(Path.home())"], home_only, root,
    )
    require(home_only_result.returncode == 1 and "Could not determine home directory" in home_only_result.stderr,
            capture(home_only_result))

    with loopback_fixture() as (url, port, requests):
        config = root / "fidelis.json"
        store = root / "native service store"
        config.write_text(json.dumps({"ollama_url": url, "store_path": str(store)}), encoding="utf-8")
        client = {**env, "FIDELIS_PORT": str(port), "COGITO_OLLAMA_URL": url}
        server = invoke(
            [cli.with_name("fidelis-server.exe"), "--config", config, "--host", "127.0.0.1", "--port", "0"],
            env, root,
        )
        require(server.returncode == 1 and "No module named 'fcntl'" in server.stderr, capture(server))
        require("Listening on" not in server.stdout and not store.exists(), capture(server))

        backfill = invoke([
            cli, "embedding-backfill", "--store", backend_store, "--collection", "fidelis_windows_fixture",
            "--user-id", "agent", "--model", MODEL, "--model-digest", TEST_DIGEST, "--ollama-url", url,
        ], env, root)
        require(backfill.returncode == 1 and "ModuleNotFoundError" in backfill.stderr, capture(backfill))

        doctor = invoke([cli, "doctor", "--config", config], client, root)
        require(
            doctor.returncode == 0 and "The first memory request loads its store." in doctor.stdout
            and "Ollama has the embedding model." in doctor.stdout,
            capture(doctor),
        )
        with socket.socket() as closed:
            closed.bind(("127.0.0.1", 0))
            config.write_text(json.dumps({
                "ollama_url": f"http://127.0.0.1:{closed.getsockname()[1]}", "store_path": str(store),
            }), encoding="utf-8")
            missing = invoke(
                [cli, "doctor", "--config", config], {**env, "FIDELIS_PORT": str(port)}, root,
            )
        # Invoke the missing-provider case from its selected config rather than an environment override.
        require(missing.returncode == 1 and "Ollama is unreachable" in missing.stderr, capture(missing))
        demo = invoke([cli, "demo", "--ollama-url", url], env, root)
        require(demo.returncode == 1 and "Atlas billing migration" not in demo.stdout, capture(demo))
        dry_install = invoke([cli, "init", "--dry-run"], client, root)
        require(dry_install.returncode == 0 and "nohup" in dry_install.stdout, capture(dry_install))
        require(not store.exists() and not list(private_temp.iterdir()), "A failing path left fixture files")
        require(not any(method == "POST" for method, _ in requests), requests)
        require(("GET", "/api/tags") in requests and ("GET", "/health") in requests, requests)

    return {
        "schema": "fidelis-windows-native-feasibility-v1",
        "platform": platform.platform(),
        "python": platform.python_version(),
        "runtime": {name: version(name) for name in ("fidelis-memory", "chromadb", "mem0ai", "ollama")},
        "cli_help": {"exit": help_output.returncode, "demo_and_doctor_listed": True},
        "ephemeral_chroma_restart": backend_record,
        "direct_native_service_start": capture(server),
        "native_embedding_backfill": capture(backfill),
        "native_init_dry_run": capture(dry_install),
        "native_demo": capture(demo),
        "windows_home_only": capture(home_only_result),
        "doctor_simulated_health_and_tags": capture(doctor),
        "doctor_unreachable_provider": capture(missing),
        "loopback_simulated_requests": requests,
        "actual_embedding_requests": 0,
        "native_fidelis_store_created": store.exists(),
        "temporary_demo_files_after": len(list(private_temp.iterdir())),
    }


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="fit-", dir=sys.argv[1]) as scratch:
        receipt = exercise(Path(scratch))
    print(json.dumps(receipt, indent=2))
