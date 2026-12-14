# SPDX-License-Identifier: Apache-2.0
"""Fidelis's native verbatim write and default vector query on disposable state."""

from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import ExitStack
from hashlib import sha256
from http.client import HTTPConnection, HTTPException
from http.server import ThreadingHTTPServer
from importlib.metadata import version as distribution_version
from importlib.util import find_spec
import json
import os
from pathlib import Path
import platform
import re
import select
import signal
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
from time import perf_counter
from urllib.parse import urlsplit

from .baselines import session_chunks, session_hit
from .contracts import Hit, IndexReport, Session


DECLARED_SESSION_SOURCE = "declared-session"
_BOOTSTRAP = """
import sys
sys.path.insert(0, sys.argv[1])
from frozen_lme.fidelis_adapter import _serve
_serve(*sys.argv[2:])
"""


def source_tree_sha256(package: Path) -> str:
    """Fingerprint executable Python sources, independent of installation path."""
    hashes = {
        path.relative_to(package).as_posix(): sha256(path.read_bytes()).hexdigest()
        for path in sorted(package.rglob("*.py"))
    }
    if "server.py" not in hashes or "__init__.py" not in hashes:
        raise ValueError("expected the Fidelis package directory")
    return sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


class _ResponseError(RuntimeError):
    def __init__(self, status: int):
        self.status = status
        super().__init__(f"Fidelis returned HTTP {status}")


class _ProcessUnavailable(RuntimeError):
    pass


def _request(url: str, payload: dict | None = None, *, timeout: float = 60.0) -> dict:
    parsed = urlsplit(url)
    connection = HTTPConnection("127.0.0.1", parsed.port, timeout=timeout)
    body = json.dumps(payload).encode() if payload is not None else None
    try:
        connection.request(
            "POST" if body is not None else "GET",
            parsed.path,
            body=body,
            headers={"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        if not 200 <= response.status < 300:
            raise _ResponseError(response.status)
        result = json.load(response)
    finally:
        connection.close()
    if not isinstance(result, dict):
        raise ValueError("expected a JSON object")
    return result


def _loopback_url(value: str) -> str:
    url = urlsplit(value)
    if (
        url.scheme != "http"
        or url.hostname != "127.0.0.1"
        or not url.port
        or url.username is not None
        or url.password is not None
        or url.path not in {"", "/"}
        or url.query
        or url.fragment
    ):
        raise ValueError("ollama_url must be an HTTP URL on 127.0.0.1 with an explicit port")
    return f"http://127.0.0.1:{url.port}"


def _verified_model(url: str, expected: str, name: str) -> dict:
    acceptable = {name} if ":" in name else {name, f"{name}:latest"}
    for model in _request(url + "/api/tags", timeout=5)["models"]:
        if model.get("name") in acceptable and model.get("digest") == expected:
            return {key: model[key] for key in ("name", "digest")}
    raise ValueError("the pinned local Ollama embedding model is unavailable")


def _pinned_source(options: dict, resources: ExitStack) -> tuple[Path, str]:
    if options.get("source"):
        package = Path(options["source"]) / "fidelis"
    else:
        spec = find_spec("fidelis")
        if spec is None or not spec.origin or Path(spec.origin).name != "__init__.py":
            raise ValueError("expected an installed Fidelis source package")
        package = Path(spec.origin).parent
    projection = Path(resources.enter_context(
        TemporaryDirectory(prefix="fidelis-eval-source-", dir=Path.cwd().parent)
    ))
    target = projection / "fidelis"
    for path in package.rglob("*.py"):
        if path.is_symlink() or not path.is_file():
            raise ValueError("Fidelis Python sources must be regular files")
        copy = target / path.relative_to(package)
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_bytes(path.read_bytes())
    digest = source_tree_sha256(target)
    if digest != options["source_sha256"]:
        raise ValueError("Fidelis Python source digest differs from the frozen pin")
    return projection, digest


def _serve(config_path: str, listener_fd: str, ready_fd: str) -> None:
    """Serve actual product handlers in a clean interpreter and inherited listener."""
    with ExitStack() as resources:
        ready = resources.enter_context(os.fdopen(int(ready_fd), "w"))
        try:
            options = json.loads(Path(config_path).read_text())
            if "fidelis" in sys.modules:
                raise ValueError("Fidelis was imported before the frozen source was verified")
            projection, actual_sha256 = _pinned_source(options, resources)
            sys.path.insert(0, str(projection))
            import fidelis

            if Path(fidelis.__file__).resolve().parent != projection / "fidelis":
                raise ValueError("Fidelis resolved outside the frozen source projection")
            if fidelis.__version__ != options["version"]:
                raise ValueError("Fidelis version differs from the frozen pin")

            from fidelis import server

            cfg = server.load(Path(config_path).with_name("service.json"))
            cfg.update(
                store_path=str(Path.cwd() / "store"),
                ollama_url=options["ollama_url"],
                embed_model=options["embed_model"],
                user_id="frozen-lme",
                collection="frozen_lme",
            )
            if find_spec("fidelis.store_lease") is not None:
                from fidelis.store_lease import store_lease

                resources.enter_context(
                    store_lease(cfg["store_path"], exclusive=False, create=True)
                )

            def no_generation(*args, **kwargs):
                raise AssertionError("generation is disabled inside the retrieval process")

            class RetrievalMemory(server.MemoryHolder):
                def get(self):
                    memory = super().get()
                    memory.llm.generate_response = no_generation
                    memory.add = no_generation
                    return memory

            routes = {"/store", "/query"}
            if options.get("source_mode") == DECLARED_SESSION_SOURCE:
                routes.add("/get")

            class Handler(server.make_handler(RetrievalMemory(cfg), cfg)):
                def do_POST(self):
                    if self.path in routes:
                        super().do_POST()
                    else:
                        self.send_error(404)

            server_type = getattr(server, "_BoundedThreadingHTTPServer", ThreadingHTTPServer)
            httpd = resources.enter_context(
                server_type(("127.0.0.1", 0), Handler, bind_and_activate=False)
            )
            httpd.socket.close()
            httpd.socket = socket.socket(fileno=int(listener_fd))
            httpd.server_address = httpd.socket.getsockname()
            signal.signal(
                signal.SIGTERM, lambda *_: threading.Thread(target=httpd.shutdown).start()
            )

            runtime = {
                "version": fidelis.__version__,
                "source_sha256": actual_sha256,
                "python": platform.python_version(),
            }
            runtime["dependencies"] = {
                name: distribution_version(name)
                for name in ("mem0ai", "chromadb", "ollama", "filelock")
            }
            ready.write(json.dumps(runtime))
        except Exception as exc:
            ready.write(json.dumps({"error": f"{type(exc).__name__}: {exc}"}))
            return
        ready.close()

        def shutdown_on_parent_exit():
            # Only the harness holds the writer. EOF also arrives when it is killed.
            sys.stdin.buffer.read(1)
            httpd.shutdown()

        threading.Thread(target=shutdown_on_parent_exit, daemon=True).start()
        httpd.serve_forever()


class FidelisAdapter:
    def __init__(self, state: Path, config: dict):
        self._state = state.resolve(strict=True)
        if not self._state.is_dir() or any(self._state.iterdir()):
            raise ValueError("the Fidelis evaluation needs a fresh, empty state directory")
        interpreter = Path(config["python"]).expanduser()
        if not interpreter.is_absolute() or not interpreter.is_file():
            raise ValueError("python must name an absolute interpreter path")
        self._config = {
            "version": config["version"],
            "source_sha256": config["source_sha256"],
            "ollama_url": _loopback_url(config.get("ollama_url", "http://127.0.0.1:11434")),
            "embed_model": config.get("embed_model", "nomic-embed-text"),
        }
        for digest in (self._config["source_sha256"], config["model_digest"]):
            if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
                raise ValueError("source_sha256 and model_digest must be lowercase SHA-256 digests")
        if config.get("source"):
            self._config["source"] = str(Path(config["source"]).resolve(strict=True))
        self._ingest_mode = config.get("ingest_mode", "whole-session")
        if self._ingest_mode not in {"whole-session", "session-chunks"}:
            raise ValueError("unsupported Fidelis ingest_mode")
        self._packing_mode = config.get("packing_mode", "canonical")
        if self._packing_mode not in {"canonical", "matched-spans"}:
            raise ValueError("unsupported Fidelis packing_mode")
        source_mode = config.get("source_mode", "text-only")
        if source_mode not in {"text-only", DECLARED_SESSION_SOURCE}:
            raise ValueError("unsupported Fidelis source_mode")
        self._declare_source = source_mode == DECLARED_SESSION_SOURCE
        if self._declare_source:
            self._config["source_mode"] = source_mode
        self._source_readback_seconds = 0.0
        self._interpreter = interpreter
        self._model = _verified_model(
            self._config["ollama_url"], config["model_digest"], self._config["embed_model"]
        )
        self._config["embed_model"] = self._model["name"]
        self._listener: socket.socket | None = None
        self._process: subprocess.Popen | None = None
        self._by_id: dict[str, tuple[str, tuple[str, str]]] = {}
        self._by_text: dict[str, list[tuple[str, str]]] = defaultdict(list)
        self._indexed = False
        self.query_diagnostics: dict = {}
        self._runtime = self._start(config.get("runtime_identity"))

    def _start(self, expected_runtime: dict | None) -> dict:
        options_file = self._state / "runtime.json"
        options_file.write_text(json.dumps(self._config))
        (self._state / "service.json").write_text("{}")
        self._listener = socket.socket()
        try:
            self._listener.bind(("127.0.0.1", 0))
            self._listener.listen()
            self._url = f"http://127.0.0.1:{self._listener.getsockname()[1]}"
            # Keep our copy of this socket until the child ends. Requests can
            # only reach this process even if it exits between requests.
            ready_read, ready_write = os.pipe()
            with os.fdopen(ready_read) as ready:
                try:
                    env = {
                        "PATH": os.defpath,
                        "HOME": str(self._state),
                        "TMPDIR": str(self._state),
                        "FIDELIS_QUEUE_DIR": str(self._state / "queue"),
                        "MEM0_DIR": str(self._state / "mem0"),
                        "XDG_CACHE_HOME": str(self._state / "cache"),
                        "MEM0_TELEMETRY": "False",
                        "FIDELIS_RETRIEVAL_TELEMETRY": "0",
                        "ANONYMIZED_TELEMETRY": "False",
                    }
                    listener_fd = self._listener.fileno()
                    self._process = subprocess.Popen(
                        [
                            str(self._interpreter),
                            "-I",
                            "-B",
                            "-c",
                            _BOOTSTRAP,
                            str(Path(__file__).resolve().parents[1]),
                            str(options_file),
                            str(listener_fd),
                            str(ready_write),
                        ],
                        cwd=self._state,
                        env=env,
                        stdin=subprocess.PIPE,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        pass_fds=(listener_fd, ready_write),
                    )
                finally:
                    os.close(ready_write)
                if not select.select([ready], [], [], 30)[0]:
                    raise RuntimeError("Fidelis startup timed out")
                response = ready.read()
            if not response:
                raise RuntimeError("Fidelis exited before reporting its runtime identity")
            runtime = json.loads(response)
            if runtime.get("error"):
                raise RuntimeError(runtime["error"])
            if expected_runtime is not None and runtime != expected_runtime:
                raise ValueError("Fidelis runtime differs from the frozen identity")
            return runtime
        except BaseException:
            self.close()
            raise

    def _post(self, route: str, payload: dict) -> dict:
        if self._process is None or self._process.poll() is not None:
            raise _ProcessUnavailable("the disposable Fidelis process is unavailable")
        if route == "/get":
            return _request(self._url + route, payload)
        url = self._config["ollama_url"]
        _verified_model(url, self._model["digest"], self._model["name"])
        result = _request(self._url + route, payload)
        _verified_model(url, self._model["digest"], self._model["name"])
        return result

    def index(self, sessions: tuple[Session, ...]) -> IndexReport:
        if self._indexed:
            raise RuntimeError("the Fidelis adapter can index just one question's history")
        self._indexed = True
        rejected = []
        reasons: Counter[str] = Counter()
        written = attempted = partial = indexed = sessions_started = 0
        maximum_backlog = 0
        infrastructure_error = None
        for sessions_started, session in enumerate(sessions, 1):
            hits = (
                session_chunks(session)
                if self._ingest_mode == "session-chunks"
                else [session_hit(session)]
            )
            accepted = 0
            for hit in hits:
                attempted += 1
                try:
                    reason, backlog = self._write_hit(hit, session)
                except (RuntimeError, OSError, HTTPException, ValueError) as exc:
                    infrastructure_error = (
                        f"write for {session.source_id}: {type(exc).__name__}: {exc}"
                    )
                    break
                maximum_backlog = max(maximum_backlog, backlog)
                if reason:
                    reasons[reason] += 1
                else:
                    accepted += 1
            written += accepted
            if accepted == len(hits):
                indexed += 1
            else:
                partial += bool(accepted)
            if infrastructure_error:
                break
            if accepted != len(hits):
                rejected.append(session.source_id)

        if reasons["queued"] and infrastructure_error is None:
            infrastructure_error = f"{reasons['queued']} write(s) queued without confirmation"
        return IndexReport(
            indexed,
            tuple(rejected),
            {
                "fidelis": self._runtime,
                "embed_model": self._model,
                "write_route": "/store",
                "query_route": "/query",
                "record_format": self._ingest_mode,
                "writes_attempted": attempted,
                "writes_confirmed": written,
                "partially_indexed_sessions": partial,
                "sessions_unattempted": len(sessions) - sessions_started,
                "max_observed_corpus_queue_backlog": maximum_backlog,
                "ingestion_failures": dict(reasons),
                **self._source_index_details(written),
            },
            infrastructure_error,
        )

    def _source_index_details(self, written: int) -> dict:
        if not self._declare_source:
            return {}
        return {
            "verified_source_records": written,
            "shared_texts_across_verified_sources": sum(
                len({source_id for source_id, _ in sources}) > 1
                for sources in self._by_text.values()
            ),
            "source_readback_seconds": self._source_readback_seconds,
        }

    def _verify_source_record(self, record_id: str, text: str, source: str) -> None:
        started = perf_counter()
        try:
            record = self._post("/get", {"id": record_id})
        except _ResponseError as exc:
            raise RuntimeError(f"Fidelis could not read back the declared source: {exc}") from exc
        finally:
            self._source_readback_seconds += perf_counter() - started
        if (record.get("id"), record.get("text"), record.get("source")) != (record_id, text, source):
            raise RuntimeError("Fidelis did not preserve the declared source, record ID and text")

    def _write_hit(self, hit: Hit, session: Session) -> tuple[str | None, int]:
        payload = {"text": hit.text}
        if self._declare_source:
            payload["source"] = f"longmemeval-session:{session.source_id}"
        try:
            response = self._post("/store", payload)
        except _ResponseError as exc:
            if exc.status in {400, 413, 422}:
                return f"http_{exc.status}", 0
            raise
        status = response.get("status")
        record_id = response.get("id")
        backlog = response.get("queued_total", 0)
        backlog = backlog if type(backlog) is int and backlog >= 0 else 0
        if (
            status == "stored"
            and isinstance(record_id, str)
            and record_id
            and response.get("extracted") == [hit.text]
            and not response.get("degraded")
            and record_id not in self._by_id
        ):
            if self._declare_source:
                self._verify_source_record(record_id, hit.text, payload["source"])
            source = (session.source_id, session.date)
            self._by_id[record_id] = (hit.text, source)
            self._by_text[hit.text].append(source)
            return None, backlog
        if status in ("rejected", "queued", "duplicate"):
            return status, backlog
        raise RuntimeError("Fidelis did not confirm the verbatim write")

    def search(self, question: str, question_date: str, limit: int) -> list[Hit]:
        if not self._indexed:
            raise RuntimeError("index the question's history first")
        # Question date remains available to the reader. Supplying an as_of
        # would compare just-written records at historical times.
        response = self._post("/query", {"text": question, "limit": limit})
        if response.get("degraded") or not isinstance(response.get("memories"), list):
            raise RuntimeError("Fidelis query returned degraded or invalid results")
        hits = []
        verified_records = []
        span_hits = 0
        for memory in response["memories"]:
            text = memory["text"]
            spans = memory.get("matched_spans", [])
            _validate_spans(text, spans)
            span_hits += bool(spans)
            record_id = memory.get("id")
            matches = self._by_text.get(text, [])
            if record_id is not None:
                confirmed = self._by_id.get(record_id)
                if confirmed is None:
                    raise RuntimeError("Fidelis returned a record ID outside the acknowledged corpus")
                original_text, source = confirmed
                if text != original_text:
                    raise RuntimeError("Fidelis changed the canonical text of a returned record")
                if self._declare_source:
                    verified_records.append({"id": record_id, "source_id": source[0]})
            else:
                if self._declare_source:
                    raise RuntimeError("Fidelis returned a hit without its verified source record ID")
                # Stable 0.2.0 returns only text. Never award multiple session
                # IDs to one hit when identical text cannot identify its source.
                if not matches:
                    raise RuntimeError("Fidelis returned text outside the acknowledged corpus")
                source = matches[0] if len(matches) == 1 else None
            if self._packing_mode == "matched-spans" and spans:
                text = "\n".join(span["text"] for span in spans)
            hits.append(Hit(text, (source[0],), source[1]) if source else Hit(text))
        self.query_diagnostics = {
            "hits_with_verified_spans": span_hits,
            "hits_without_source_attribution": sum(not hit.source_ids for hit in hits),
        }
        if self._declare_source:
            self.query_diagnostics["verified_source_records_by_rank"] = verified_records
        return hits

    def close(self) -> None:
        if self._process is not None:
            self._process.stdin.close()
            if self._process.poll() is None:
                self._process.terminate()
            try:
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait(timeout=5)
            self._process = None
        if self._listener is not None:
            self._listener.close()
            self._listener = None


def _validate_spans(text: str, spans: list) -> None:
    if not isinstance(spans, list):
        raise RuntimeError("Fidelis matched_spans is not a list")
    for span in spans:
        if not isinstance(span, dict):
            raise RuntimeError("Fidelis returned an invalid matched span")
        start, end = span.get("start"), span.get("end")
        if (
            type(start) is not int
            or type(end) is not int
            or not 0 <= start < end <= len(text)
            or span.get("text") != text[start:end]
        ):
            raise RuntimeError("Fidelis returned a non-verbatim matched span")


def create(state: Path, config: dict) -> FidelisAdapter:
    return FidelisAdapter(state, config)
