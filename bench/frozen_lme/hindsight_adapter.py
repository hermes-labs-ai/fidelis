"""Run Hindsight OSS retain, consolidation, and recall on an embedded database."""

import json
import os
import signal
import socket
import subprocess
import time
import uuid
from http.client import HTTPConnection
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlencode

from .baselines import session_chunks
from .contracts import Hit, IndexReport, Session
from .local_assets import fingerprints
from .local_ollama import verify_ollama

VERSION = "1.3.2"
BANK = "/v1/default/banks/snapshot"
RERANKER = "ms-marco-MiniLM-L-12-v2"
PG_PORT = "5432"
PG_HANDLES = ("initdb", "postgres", "psql")
RERANKER_FILES = (
    "flashrank-MiniLM-L-12-v2_Q.onnx",
    "config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
)
PACKAGES = (
    "hindsight-api-slim", "asyncpg", "flashrank", "litellm", "onnxruntime",
    "openai", "tokenizers", "toktok-rs", "uvicorn",
)


def _utc(date: str) -> str:
    # LongMemEval has no time zones. Interpret the canonical corpus clock as UTC.
    return f"{date}Z"


class _UnixHTTPConnection(HTTPConnection):
    def __init__(self, path: Path, timeout: int):
        super().__init__("localhost", timeout=timeout)
        self.path = path

    def connect(self):
        client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            client.settimeout(self.timeout)
            client.connect(str(self.path))
        except BaseException:
            client.close()
            raise
        self.sock = client


class HindsightAdapter:
    def __init__(
        self,
        process: subprocess.Popen,
        socket_path: Path,
        log_path: Path,
        *,
        native: bool = True,
        database: subprocess.Popen | None = None,
        socket_files: TemporaryDirectory | None = None,
        runtime: dict | None = None,
        verify_models=None,
    ):
        self.process = process
        self.database = database
        self.socket_files = socket_files
        self.runtime = runtime
        self.verify_models = verify_models or (lambda: None)
        self.native = native
        self.socket_path = socket_path
        self.log_path = log_path
        self.sources: dict[str, str] = {}
        self.documents: dict[str, str] = {}

    def _request(self, path: str, payload: dict | None = None, timeout: int = 180) -> dict:
        connection = _UnixHTTPConnection(self.socket_path, timeout)
        try:
            if payload is None:
                connection.request("GET", path)
            else:
                connection.request(
                    "POST", path, json.dumps(payload), {"Content-Type": "application/json"}
                )
            response = connection.getresponse()
            if response.status != 200:
                raise RuntimeError(f"Hindsight {path} returned HTTP {response.status}")
            return json.load(response)
        finally:
            connection.close()

    def wait_ready(self) -> None:
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline and self.process.poll() is None:
            try:
                if self._request("/health/ready", timeout=2).get("status") == "healthy":
                    return
            except (OSError, RuntimeError):
                time.sleep(0.2)
        raise RuntimeError(f"Hindsight did not become ready. See {self.log_path}")

    def _consolidate(self) -> None:
        operation = self._request(f"{BANK}/consolidate", payload={})["operation_id"]
        operation = str(uuid.UUID(operation))
        deadline = time.monotonic() + 900
        while time.monotonic() < deadline:
            status = self._request(f"{BANK}/operations/{operation}", timeout=10)["status"]
            if status == "completed":
                return
            if status in {"failed", "cancelled"}:
                raise RuntimeError(f"Hindsight consolidation {status}. See {self.log_path}")
            time.sleep(1)
        raise TimeoutError(f"Hindsight consolidation timed out. See {self.log_path}")

    def index(self, sessions: tuple[Session, ...]) -> IndexReport:
        self.verify_models()
        usage = {"input_tokens": 0, "output_tokens": 0}
        completed = attempted = 0
        failure = None
        for session in sessions:
            attempted += 1
            if self.native:
                transcript = "\n".join(f"{turn.role}: {turn.content}" for turn in session.turns)
                sources = [(session.source_id, f"Session date: {session.date}\n{transcript}")]
            else:
                sources = [
                    (f"{session.source_id}.{i}", chunk.text)
                    for i, chunk in enumerate(session_chunks(session))
                ]
            items = [
                {
                    "content": text,
                    "timestamp": _utc(session.date),
                    "document_id": document_id,
                    "metadata": {"source_date": session.date},
                }
                for document_id, text in sources
            ]
            try:
                response = self._request(f"{BANK}/memories", {"async": False, "items": items})
                if (
                    response["success"] is not True
                    or response["async"] is not False
                    or type(response["items_count"]) is not int
                    or response["items_count"] != len(items)
                ):
                    raise RuntimeError("Hindsight did not confirm retaining a source session")
                reported_usage = response.get("usage")
                if not isinstance(reported_usage, dict):
                    reported_usage = {}
                for key, total in usage.items():
                    tokens = reported_usage.get(key)
                    usage[key] = (
                        total + tokens
                        if total is not None and type(tokens) is int and tokens >= 0
                        else None
                    )
            except Exception as exc:
                failure = f"Hindsight retain failed for {session.source_id}: {type(exc).__name__}: {exc}"
                break
            completed += 1
            self.sources[session.source_id] = session.date
            self.documents.update({document_id: session.source_id for document_id, _ in sources})
        if failure is None and completed and self.native:
            try:
                self._consolidate()
            except Exception as exc:
                failure = f"Hindsight consolidation failed: {type(exc).__name__}: {exc}"
        if failure is None:
            try:
                self.verify_models()
            except Exception as exc:
                failure = f"Hindsight model verification failed after indexing: {exc}"
        return IndexReport(
            completed,
            details={
                "retain_usage": usage,
                "ingest_mode": "native" if self.native else "verbatim",
                "sessions_unattempted": len(sessions) - attempted,
                **({"hindsight": self.runtime} if self.runtime is not None else {}),
            },
            infrastructure_error=failure,
        )

    def search(self, question: str, question_date: str, limit: int) -> list[Hit]:
        self.verify_models()
        response = self._request(
            f"{BANK}/memories/recall",
            {
                "query": f"{question}\nQuestion date: {question_date}" if self.native else question,
                "query_timestamp": _utc(question_date),
                "max_tokens": 16_384,
                "include": {"entities": None, "source_facts": {"max_tokens": -1}},
                **({"types": ["world", "experience", "observation"]} if self.native else {}),
            },
        )
        self.verify_models()
        facts = response.get("source_facts") or {}
        hits = []
        for result in response["results"][:limit]:
            documents = [result.get("document_id")]
            documents.extend(
                facts.get(fact_id, {}).get("document_id")
                for fact_id in result.get("source_fact_ids") or []
            )
            sources = tuple(
                dict.fromkeys(
                    self.documents[document] for document in documents if document in self.documents
                )
            )
            dates = {self.sources[source] for source in sources}
            date = next(iter(dates)) if len(dates) == 1 else None
            hits.append(Hit(result["text"], sources, date))
        return hits

    def close(self) -> None:
        try:
            try:
                _stop(self.process, signal.SIGTERM)
            finally:
                if self.database is not None:
                    _stop(self.database, signal.SIGINT)
        finally:
            if self.socket_files is not None:
                self.socket_files.cleanup()


def _stop(process: subprocess.Popen, stop_signal: signal.Signals) -> None:
    if process.poll() is None:
        process.send_signal(stop_signal)
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def _start_database(state: Path, binaries: Path, env: dict, socket_dir: Path) -> subprocess.Popen:
    data = state / "db"
    log_path = state / "postgres.log"
    with log_path.open("wb") as log:
        subprocess.run(
            [
                str(binaries / "initdb"),
                "-D",
                str(data),
                "--username=hindsight",
                "--auth-local=trust",
                "--auth-host=reject",
                "--encoding=UTF8",
                "--locale=C",
            ],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=30,
        )
        database = subprocess.Popen(
            [
                str(binaries / "postgres"),
                "-D",
                str(data),
                "-h",
                "",
                "-p",
                PG_PORT,
                "-k",
                str(socket_dir),
                "-c",
                "unix_socket_permissions=0700",
                "-c",
                "fsync=off",
            ],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    try:
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline and database.poll() is None:
            result = subprocess.run(
                [
                    str(binaries / "psql"),
                    "-h",
                    str(socket_dir),
                    "-p",
                    PG_PORT,
                    "-U",
                    "hindsight",
                    "-d",
                    "postgres",
                    "-AtXc",
                    "show data_directory",
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
                timeout=3,
            )
            if result.returncode == 0 and Path(result.stdout.strip()) == data:
                return database
            time.sleep(0.1)
        raise RuntimeError(f"Isolated Hindsight database did not become ready. See {log_path}")
    except BaseException:
        _stop(database, signal.SIGINT)
        raise


def create(state: Path, config: dict) -> HindsightAdapter:
    state = state.resolve(strict=True)
    if not state.is_dir() or any(state.iterdir()):
        raise ValueError("Hindsight evaluation requires a fresh, empty state directory")
    if config.get("version") != VERSION:
        raise ValueError(f"Hindsight OSS adapter requires hindsight-api-slim=={VERSION}")
    ingest_mode = config.get("ingest_mode", "native")
    if ingest_mode not in {"native", "verbatim"}:
        raise ValueError("Hindsight ingest_mode must be native or verbatim")
    native = ingest_mode == "native"

    def verify_models():
        return verify_ollama(config, require_llm=native)

    url = verify_models()
    bins = Path(config["postgres_bin"])
    if not bins.is_absolute() or not all((bins / handle).is_file() for handle in PG_HANDLES):
        raise ValueError("Pass the bin directory of the staged pg0 PostgreSQL 18.7.0 distribution")
    python = Path(config["server_python"])
    reranker_cache = Path(config["reranker_cache"])
    if not python.is_absolute() or not python.is_file():
        raise ValueError("Pass an absolute path to the isolated Hindsight Python executable")
    if not reranker_cache.is_absolute() or not (reranker_cache / RERANKER).is_dir():
        raise ValueError("Pass an absolute path to the staged FlashRank cache")
    socket_root = Path(config.get("socket_root", state))
    if not socket_root.is_absolute() or not socket_root.is_dir():
        raise ValueError("Pass an existing absolute short socket_root directory")
    runtime = {
        "postgres_sha256": fingerprints(bins, PG_HANDLES),
        "flashrank_sha256": fingerprints(reranker_cache / RERANKER, RERANKER_FILES),
    }
    expected = config.get("runtime_identity")
    if expected is not None and any(expected.get(name) != value for name, value in runtime.items()):
        raise ValueError("Hindsight PostgreSQL or FlashRank assets differ from the frozen identity")

    private_home = state / "home"
    private_tmp = state / "tmp"
    private_home.mkdir()
    private_tmp.mkdir()
    # Construct a child environment with its own home, temp, and configuration paths.
    scope = {
        "PATH": os.defpath,
        "HOME": str(private_home),
        "TMPDIR": str(private_tmp),
        "XDG_CONFIG_HOME": str(private_home / "config"),
        "XDG_DATA_HOME": str(private_home / "data"),
        "PGCONNECT_TIMEOUT": "1",
        "XDG_CACHE_HOME": str(state / "cache"),
        "PYTHON_DOTENV_DISABLED": "1",
        "PYTHONUNBUFFERED": "1",
        "HF_HUB_OFFLINE": "1",
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        "ORT_DISABLE_TELEMETRY": "1",
        "NO_PROXY": "*",
        "HINDSIGHT_API_LLM_PROVIDER": "ollama" if native else "none",
        "HINDSIGHT_API_LLM_BASE_URL": url,
        "HINDSIGHT_API_LLM_MODEL": config.get("llm_model", ""),
        "HINDSIGHT_API_MCP_ENABLED": "false",
        "HINDSIGHT_API_ENABLE_OBSERVATIONS": "true" if native else "false",
        "HINDSIGHT_API_RETAIN_EXTRACTION_MODE": "concise" if native else "chunks",
        "HINDSIGHT_API_LLM_TEMPERATURE": "0",
        "HINDSIGHT_API_LLM_MAX_CONCURRENT": "1",
        "HINDSIGHT_API_LLM_EXTRA_BODY": json.dumps({"think": "low", "options": {"seed": 42}}),
        "HINDSIGHT_API_EMBEDDINGS_PROVIDER": "openai",
        "HINDSIGHT_API_EMBEDDINGS_OPENAI_API_KEY": "local-ollama",
        "HINDSIGHT_API_EMBEDDINGS_OPENAI_BASE_URL": f"{url}/v1",
        "HINDSIGHT_API_EMBEDDINGS_OPENAI_MODEL": config["embedding_model"],
        "HINDSIGHT_API_EMBEDDINGS_OPENAI_DIMENSIONS": str(config["embedding_dimensions"]),
        "HINDSIGHT_API_RERANKER_PROVIDER": "flashrank",
        "HINDSIGHT_API_RERANKER_FLASHRANK_CACHE_DIR": str(reranker_cache),
        "HINDSIGHT_API_RERANKER_FLASHRANK_MODEL": RERANKER,
        "HINDSIGHT_API_ENABLE_AUTO_CONSOLIDATION": "false",
        "HINDSIGHT_API_LLM_TRACE_ENABLED": "false",
        "HINDSIGHT_API_OTEL_TRACES_ENABLED": "false",
    }
    log_path = state / "hindsight.log"
    runtime_path = state / "hindsight-runtime.json"
    verify_runtime = f"""
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path

versions = {{name: version(name) for name in {PACKAGES!r}}}
if versions["hindsight-api-slim"] != {VERSION!r}:
    raise RuntimeError("Hindsight pin mismatch")
identity = {{"python": platform.python_version(), "packages": versions}}
path = Path(sys.argv.pop(1))
expected_identity = json.loads(sys.argv.pop(1))
if expected_identity is not None and identity != expected_identity:
    raise RuntimeError("Hindsight Python environment differs from the frozen identity")
from hindsight_api.engine.token_encoding import check_encoding
from uvicorn.main import main

check_encoding("o200k_base")
check_encoding("cl100k_base")
path.write_text(json.dumps(identity))
main()
"""
    socket_files = TemporaryDirectory(prefix="hs-", dir=socket_root)
    socket_dir = Path(socket_files.name)
    socket_path = socket_dir / "api.sock"
    database = None
    try:
        if len(os.fsencode(socket_dir / f".s.PGSQL.{PG_PORT}")) >= 104:
            raise ValueError("Hindsight requires a shorter scratch socket_root for Unix sockets")
        database = _start_database(state, bins, scope, socket_dir)
        query = urlencode({"host": str(socket_dir), "port": PG_PORT})
        scope["HINDSIGHT_API_DATABASE_URL"] = f"postgresql://hindsight@/postgres?{query}"
        with log_path.open("wb") as log:
            process = subprocess.Popen(
                [
                    str(python),
                    "-I",
                    "-B",
                    "-c",
                    verify_runtime,
                    str(runtime_path),
                    json.dumps(expected["server"] if expected is not None else None),
                    "hindsight_api.server:app",
                    "--uds",
                    str(socket_path),
                    "--no-access-log",
                ],
                cwd=state,
                env=scope,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
    except BaseException:
        try:
            if database is not None:
                _stop(database, signal.SIGINT)
        finally:
            socket_files.cleanup()
        raise
    adapter = HindsightAdapter(
        process, socket_path, log_path, native=native, database=database,
        socket_files=socket_files, runtime=runtime, verify_models=verify_models,
    )
    try:
        adapter.wait_ready()
        runtime["server"] = json.loads(runtime_path.read_bytes())
    except BaseException:
        adapter.close()
        raise
    return adapter
