# SPDX-License-Identifier: Apache-2.0
"""Fidelis 0.2.0 with isolated local stores and default Ollama embeddings."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

from memory_bench.adapters.base import MemoryAdapter, MissingDependency, session_text


class Fidelis(MemoryAdapter):
    name = "fidelis"
    requires = ("fidelis-memory==0.2.0",)
    env = ("FIDELIS_BENCH_SCRATCH",)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._process = None
        self._directory = None
        self._namespace = None
        self._opener = build_opener(ProxyHandler({}))

    def setup(self):
        try:
            installed = version("fidelis-memory")
        except PackageNotFoundError as exc:
            raise MissingDependency("install fidelis-memory==0.2.0") from exc
        if installed != "0.2.0":
            raise MissingDependency("Fidelis adapter requires fidelis-memory==0.2.0")
        self._scratch = Path(os.environ["FIDELIS_BENCH_SCRATCH"]).resolve(strict=True)
        if not self._scratch.is_dir():
            raise ValueError("FIDELIS_BENCH_SCRATCH must be an existing directory")
        if not shutil.which("lsof"):
            raise MissingDependency("Fidelis adapter requires lsof for port ownership checks")
        try:
            with self._opener.open("http://127.0.0.1:11434/api/tags", timeout=5) as response:
                models = json.load(response).get("models", [])
        except (OSError, ValueError) as exc:
            raise MissingDependency("start local Ollama with nomic-embed-text installed") from exc
        self.model_digest = next(
            (
                item.get("digest")
                for item in models
                if item.get("name") in ("nomic-embed-text", "nomic-embed-text:latest")
            ),
            None,
        )
        if not self.model_digest:
            raise MissingDependency(
                "local Ollama must already have nomic-embed-text; no model will be pulled"
            )

    def _request(self, path, payload=None):
        if self._process is None or self._process.poll() is not None:
            raise RuntimeError("Fidelis server is not running")
        listener = subprocess.run(
            ["lsof", "-nP", f"-iTCP:{self._port}", "-sTCP:LISTEN", "-t"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if listener.returncode or listener.stdout.split() != [str(self._process.pid)]:
            raise ConnectionError("Fidelis does not own its listener")
        body = None if payload is None else json.dumps(payload).encode()
        request = Request(self._url + path, data=body, headers={"Content-Type": "application/json"})
        with self._opener.open(request, timeout=60) as response:
            return json.load(response)

    def _check(self, ns):
        if ns != self._namespace or self._process is None or self._process.poll() is not None:
            raise RuntimeError("Fidelis namespace is not active")

    def reset(self, ns):
        self._stop()
        self._directory = Path(tempfile.mkdtemp(prefix="fidelis-bench-", dir=self._scratch))
        try:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                self._port = sock.getsockname()[1]
            self._url = f"http://127.0.0.1:{self._port}"
            cfg = self._directory / "config.json"
            cfg.write_text(
                json.dumps(
                    {
                        "store_path": str(self._directory / "store"),
                        "ollama_url": "http://127.0.0.1:11434",
                        "embed_model": "nomic-embed-text",
                    }
                )
            )
            env = {
                "PATH": os.defpath,
                "HOME": str(self._directory),
                "TMPDIR": str(self._directory),
                "FIDELIS_QUEUE_DIR": str(self._directory / "queue"),
                "MEM0_DIR": str(self._directory / "mem0"),
                "MEM0_TELEMETRY": "False",
                "ANONYMIZED_TELEMETRY": "False",
            }
            self._process = subprocess.Popen(
                [
                    sys.executable,
                    "-I",
                    "-m",
                    "fidelis.server",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(self._port),
                    "--config",
                    str(cfg),
                ],
                cwd=self._directory,
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            for _ in range(150):
                if self._process.poll() is not None:
                    raise RuntimeError("Fidelis server exited during startup")
                try:
                    health = self._request("/health")
                    if health.get("version") != "0.2.0" or health.get("queued") != 0:
                        raise RuntimeError("unexpected Fidelis version or queued writes")
                    self._request("/query", {"text": "readiness", "limit": 1})
                    health = self._request("/health")
                    if health.get("status") != "ok" or health.get("count") != 0:
                        raise RuntimeError("Fidelis store is not ready and empty")
                    self._namespace = ns
                    return
                except OSError:
                    time.sleep(0.1)
            raise RuntimeError("Fidelis server did not start")
        except BaseException:
            self._stop()
            raise

    def ingest(self, ns, session, speakers):
        self._check(ns)
        for text in session_text(session):
            result = self._request("/store", {"text": text})
            if (
                result.get("status") != "stored"
                or result.get("degraded")
                or result.get("queued_total") != 0
            ):
                raise RuntimeError("Fidelis did not store the turn synchronously")

    def flush(self, ns):
        self._check(ns)
        if self._request("/health").get("queued") != 0:
            raise RuntimeError("Fidelis has queued writes")

    def retrieve(self, ns, query, k, date=""):
        self._check(ns)
        result = self._request("/query", {"text": query, "limit": k})
        health = self._request("/health")
        if health.get("status") != "ok" or health.get("queued") != 0:
            raise RuntimeError("Fidelis is degraded or has queued writes")
        return [item["text"] for item in result["memories"]]

    def config(self):
        return {
            "name": self.name,
            "embed_model": "ollama/nomic-embed-text",
            "extraction_model": None,
            "write": "verbatim per dated turn via /store",
            "search": "/query",
            "isolation": "fresh local server and store per conversation",
            "latency_note": "includes lsof ownership check and local HTTP overhead",
        }

    def _stop(self):
        self._namespace = None
        if self._process is not None:
            if self._process.poll() is None:
                self._process.terminate()
            try:
                self._process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
            self._process = None
        if self._directory is not None:
            shutil.rmtree(self._directory)
            self._directory = None

    def teardown(self):
        self._stop()
