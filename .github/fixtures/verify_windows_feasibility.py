"""Measure Windows installation and the current native service boundaries."""

from __future__ import annotations

import json
import os
import platform
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.metadata import version
from pathlib import Path

import fidelis

VERSION = "0.3.0rc2"
MODEL = "nomic-embed-text"
TEST_DIGEST = "a" * 64
LISTENER = re.compile(r"^\[fidelis\] Listening on 127\.0\.0\.1:(\d+)$", re.M)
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
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/api/embed":
                inputs = data["input"] if isinstance(data["input"], list) else [data["input"]]
                self.reply({"model": MODEL, "embeddings": [[1.0, 0.0, 0.0] for _ in inputs]})
            elif self.path == "/api/embeddings":
                self.reply({"embedding": [1.0, 0.0, 0.0]})
            else:
                self.send_error(404)

        def do_GET(self):
            requests.append(("GET", self.path))
            if self.path == "/api/tags":
                models = [MODEL + ":latest", "qwen3.5:0.8b"]
                self.reply({"models": [
                    {"model": model, "name": model, "digest": TEST_DIGEST} for model in models
                ]})
            else:
                self.send_error(404)

        def reply(self, payload):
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


def http(port, route, payload=None):
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/{route}",
        data=None if payload is None else json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with client.open(request, timeout=15) as response:
            return {"status": response.status, "body": json.load(response)}
    except urllib.error.HTTPError as error:
        return {"status": error.code, "body": json.load(error)}


@contextmanager
def native_service(cli, root, config, env, name):
    command = [cli.with_name("fidelis-server.exe"), "--config", config, "--host", "127.0.0.1", "--port", "0"]
    log = root / f"{name}.log"
    with log.open("wb") as writer, subprocess.Popen(
        command, env=env, cwd=root, stdout=writer, stderr=subprocess.STDOUT,
    ) as service:
        try:
            deadline = time.monotonic() + 35
            while service.poll() is None and time.monotonic() < deadline:
                matched = LISTENER.search(log.read_text(encoding="utf-8", errors="replace"))
                if matched:
                    yield int(matched[1]), log
                    return
                time.sleep(0.1)
            raise RuntimeError("Windows service did not bind: " + log.read_text(errors="replace")[-3000:])
        finally:
            if service.poll() is None:
                subprocess.run(
                    ["taskkill.exe", "/PID", str(service.pid), "/T", "/F"], env=env, cwd=root,
                    timeout=15, capture_output=True, check=True,
                )
                service.wait(timeout=10)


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

    with loopback_fixture() as (url, _, requests):
        config = root / "fidelis.json"
        store = root / "native service store"
        config.write_text(json.dumps({"ollama_url": url, "store_path": str(store)}), encoding="utf-8")

        with native_service(cli, root, config, env, "first-server") as (port, service_log):
            initial = http(port, "health")
            require(initial["body"]["store_loaded"] is False, initial)
            client = {**env, "FIDELIS_PORT": str(port)}
            with native_service(cli, root, config, env, "second-server") as (second_port, _):
                concurrent = http(second_port, "health")
                require(concurrent["body"]["store_loaded"] is False, concurrent)
                require(not store.exists(), "Cold health should leave the disposable store absent")
            doctor = invoke([cli, "doctor", "--config", config], client, root)
            require(
                doctor.returncode == 0 and "The first memory request loads its store." in doctor.stdout
                and "Ollama has the embedding model." in doctor.stdout,
                capture(doctor),
            )
            with socket.socket() as closed:
                closed.bind(("127.0.0.1", 0))
                missing_config = root / "missing-provider.json"
                missing_config.write_text(json.dumps({
                    "ollama_url": f"http://127.0.0.1:{closed.getsockname()[1]}", "store_path": str(store),
                }), encoding="utf-8")
                missing = invoke([cli, "doctor", "--config", missing_config], client, root)
            require(missing.returncode == 1 and "Ollama is unreachable" in missing.stderr, capture(missing))
            write = http(port, "store", {"text": STORE_EXAMPLE})
            recalled = http(port, "query", {"text": "What position is the valve in?", "limit": 1})
            hits = recalled["body"].get("memories", [])
            exact_recall = any(hit.get("id") == write["body"].get("id") and hit.get("text") == STORE_EXAMPLE
                               for hit in hits)
            service_log_tail = service_log.read_text(encoding="utf-8", errors="replace")[-6000:]

        backfill = invoke([
            cli, "embedding-backfill", "--store", backend_store, "--collection", "fidelis_windows_fixture",
            "--user-id", "agent", "--model", MODEL, "--model-digest", TEST_DIGEST, "--ollama-url", url,
        ], env, root)
        require(backfill.returncode == 1 and "ModuleNotFoundError" in backfill.stderr, capture(backfill))
        demo = invoke([cli, "demo", "--ollama-url", url], env, root)
        require(demo.returncode == 1 and "Atlas billing migration" not in demo.stdout, capture(demo))
        dry_install = invoke([cli, "init", "--dry-run"], {**env, "COGITO_OLLAMA_URL": url}, root)
        require(dry_install.returncode == 0 and "nohup" in dry_install.stdout, capture(dry_install))
        require(not list(private_temp.iterdir()), "Demo left temporary files in the isolated directory")
        require(("GET", "/api/tags") in requests, requests)

    return {
        "schema": "fidelis-windows-native-feasibility-v1",
        "platform": platform.platform(),
        "python": platform.python_version(),
        "runtime": {name: version(name) for name in ("fidelis-memory", "chromadb", "mem0ai", "ollama")},
        "cli_help": {"exit": help_output.returncode, "demo_and_doctor_listed": True},
        "ephemeral_chroma_restart": backend_record,
        "direct_native_service_cold_health": initial,
        "second_service_on_same_store_cold_health": concurrent,
        "native_service_with_simulated_embedding": {
            "write": write, "recall": recalled, "verbatim_recall": exact_recall, "log_tail": service_log_tail,
        },
        "native_embedding_backfill": capture(backfill),
        "native_init_dry_run": capture(dry_install),
        "native_demo": capture(demo),
        "windows_home_only": capture(home_only_result),
        "doctor_native_service_with_simulated_provider": capture(doctor),
        "doctor_unreachable_provider": capture(missing),
        "loopback_simulated_requests": requests,
        "genuine_ollama_inference_requests": 0,
        "native_fidelis_store_created": store.exists(),
        "temporary_demo_files_after": len(list(private_temp.iterdir())),
    }


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="fit-", dir=sys.argv[1]) as scratch:
        receipt = exercise(Path(scratch))
    print(json.dumps(receipt, indent=2))
