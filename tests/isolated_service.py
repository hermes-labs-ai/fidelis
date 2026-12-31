"""A real fidelis-server on a temporary home, with a deterministic local embedder.

Shared by tests that need real processes and real store files. Every path and port
is temporary, so no installed Fidelis service or memory is ever touched.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
MODEL = {"name": "nomic-embed-text:latest", "model": "nomic-embed-text:latest", "digest": "a" * 64}


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def embed(text: str, size: int = 64) -> list[float]:
    """A bag-of-words vector, so shared words mean higher similarity."""
    vector = [0.0] * size
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        vector[hashlib.sha256(word.encode()).digest()[0] % size] += 1.0
    vector[0] += 0.01
    norm = sum(value * value for value in vector) ** 0.5
    return [value / norm for value in vector]


class FakeOllama:
    """Ollama's model list and embedding routes, which can go down and come back."""

    def __init__(self):
        self.port = free_port()
        self.refuse = None  # refuse(texts) answers an embedding with HTTP 503, or with the status it returns
        self.refuse_list = False  # True answers the model list with HTTP 503
        self._server: ThreadingHTTPServer | None = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> None:
        ollama = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _reply(self, data, code=200):
                body = json.dumps(data).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if ollama.refuse_list:
                    self._reply({"error": "starting"}, 503)
                else:
                    self._reply({"models": [MODEL]})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                inputs = body["input"] if isinstance(body["input"], list) else [body["input"]]
                refused = ollama.refuse(inputs) if ollama.refuse is not None else False
                if refused:
                    self._reply({"error": "the runner refused"}, 503 if refused is True else refused)
                    return
                self._reply({"embeddings": [embed(text) for text in inputs]})

        self._server = ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None


class Service:
    def __init__(self, root: Path, ollama: FakeOllama):
        self.home = root / "home"
        self.store = root / "store"
        self.queue = root / "queue"
        self.port = free_port()
        self.home.mkdir(parents=True, exist_ok=True)
        self.env = {
            "PATH": os.defpath, "HOME": str(self.home), "TMPDIR": str(root),
            "PYTHONPATH": str(SRC), "PYTHONDONTWRITEBYTECODE": "1",
            "FIDELIS_PORT": str(self.port), "COGITO_STORE_PATH": str(self.store),
            "FIDELIS_QUEUE_DIR": str(self.queue), "MEM0_DIR": str(self.home / "mem0"),
            "COGITO_OLLAMA_URL": ollama.url, "MEM0_TELEMETRY": "False",
            "ANONYMIZED_TELEMETRY": "False", "CHROMA_TELEMETRY_DISABLED": "True",
            "FIDELIS_RETRIEVAL_TELEMETRY": "0", "FIDELIS_MEMORY_RETRY_COOLDOWN_SECS": "0",
            "FIDELIS_HEALTH_CACHE_TTL_SECS": "0.2",
        }
        self.process: subprocess.Popen | None = None

    def start(self) -> None:
        self.process = subprocess.Popen(
            [sys.executable, "-m", "fidelis.server"], env=self.env, cwd=self.home,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            try:
                if self.get("/live")[0] == 200:
                    return
            except OSError:
                assert self.process.poll() is None, "fidelis-server exited during startup"
                time.sleep(0.1)
        raise AssertionError("fidelis-server did not start")

    def stop(self) -> None:
        if self.process is not None:
            self.process.terminate()
            try:
                self.process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
            self.process = None

    def request(self, method: str, path: str, body=None, headers=None):
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}", data=data, method=method,
            headers={"Content-Type": "application/json", **(headers or {})},
        )
        try:
            with urllib.request.urlopen(request, timeout=40) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as error:
            with error:
                return error.code, json.loads(error.read())

    def get(self, path: str):
        return self.request("GET", path)

    def post(self, path: str, body: dict):
        return self.request("POST", path, body)

    def cli(self, *args: str, env: dict | None = None, cwd: Path | None = None):
        return subprocess.run(
            [sys.executable, "-m", "fidelis.cli", *map(str, args)],
            env={**self.env, **(env or {})}, cwd=cwd or self.home,
            capture_output=True, text=True, timeout=60,
        )

    def mcp(self, *calls: tuple[str, dict], cwd: Path | None = None, env: dict | None = None) -> list[dict]:
        """Run tools through a real stdio bridge and return each JSON-RPC reply."""
        messages = [{"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {}}]
        messages += [
            {"jsonrpc": "2.0", "id": number, "method": "tools/call",
             "params": {"name": name, "arguments": arguments}}
            for number, (name, arguments) in enumerate(calls, 1)
        ]
        result = subprocess.run(
            [sys.executable, "-c", "from fidelis.mcp_server import main; main()"],
            input="".join(json.dumps(message) + "\n" for message in messages),
            env={**self.env, **(env or {})}, cwd=cwd or self.home,
            capture_output=True, text=True, timeout=90,
        )
        replies = [json.loads(line) for line in result.stdout.splitlines()]
        assert len(replies) == len(messages), result.stderr
        return replies[1:]


def tool_text(reply: dict) -> str:
    return reply["result"]["content"][0]["text"]


@contextmanager
def isolated_service(root: Path, *, ollama_up: bool = True, start: bool = True):
    ollama = FakeOllama()
    if ollama_up:
        ollama.start()
    service = Service(root, ollama)
    try:
        if start:
            service.start()
        yield service, ollama
    finally:
        service.stop()
        ollama.stop()
