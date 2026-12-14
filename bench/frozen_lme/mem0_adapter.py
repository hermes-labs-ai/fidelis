"""Run the Mem0 OSS inference, deduplication, and hybrid retrieval pipeline."""

from importlib.metadata import version
import json
import logging
from os import environ
from pathlib import Path

from .baselines import session_chunks
from .contracts import Hit, IndexReport, Session
from .local_assets import fingerprints
from .local_ollama import verify_ollama

VERSION = "2.2.1"
USER_ID = "snapshot"
BM25_REVISION = "22b8d2af71a76161e18dd432d2cee0eefa66e412"
PACKAGES = ("mem0ai", "fastembed", "en-core-web-sm", "ollama", "qdrant-client", "spacy")


def _bm25_identity(cache: Path) -> dict[str, str]:
    repository = cache / "models--Qdrant--bm25"
    snapshot = f"snapshots/{BM25_REVISION}"
    hashes = fingerprints(repository, ("refs/main", f"{snapshot}/config.json", f"{snapshot}/english.txt"))
    if (repository / "refs" / "main").read_text().strip() != BM25_REVISION:
        raise ValueError("The staged Qdrant BM25 cache does not select the pinned revision")
    return hashes


def _check_extraction(response, remove_code_blocks, extract_json) -> tuple[str, ...]:
    """Distinguish valid empty extraction from output the pinned SDK drops."""
    try:
        clean = remove_code_blocks(response)
        try:
            parsed = json.loads(clean, strict=False)
        except json.JSONDecodeError:
            parsed = json.loads(extract_json(clean), strict=False)
        facts = parsed["memory"]
        if not isinstance(facts, list) or any(
            not isinstance(fact, dict)
            or not isinstance(fact.get("text"), str)
            or not fact["text"].strip()
            for fact in facts
        ):
            raise ValueError("invalid facts")
    except (AttributeError, KeyError, TypeError, ValueError):
        raise RuntimeError("Mem0 returned malformed extraction output") from None
    return tuple(fact["text"] for fact in facts)


class _WriteDiagnostics(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.failure = None
        self.deduplicated = 0

    def emit(self, record):
        message = record.getMessage()
        if message.startswith("Failed to embed memory text:"):
            self.failure = "an extracted fact could not be embedded"
        elif message.startswith("Failed to insert memory "):
            self.failure = "an extracted fact could not be persisted"
        elif message.startswith("Skipping duplicate memory (hash match):"):
            self.deduplicated += 1


class Mem0Adapter:
    def __init__(self, memory, *, infer: bool = True, runtime: dict | None = None, verify_models=None):
        self.memory = memory
        self.infer = infer
        self.runtime = runtime
        self.verify_models = verify_models or (lambda: None)
        self.sources: dict[str, str] = {}
        self.extractor_failure: str | None = None
        self.extracted_facts: tuple[str, ...] | None = None
        self._extraction_sources: dict[str, set[str]] = {}
        self.query_diagnostics: dict = {}

    def tracked_extractor(self, generate, validate):
        def tracked(*args, **kwargs):
            try:
                response = generate(*args, **kwargs)
                self.extracted_facts = validate(response)
                return response
            except Exception as exc:
                self.extractor_failure = type(exc).__name__
                raise

        return tracked

    def index(self, sessions: tuple[Session, ...]) -> IndexReport:
        self.verify_models()
        without_new_memories = 0
        completed = attempted = 0
        infrastructure_error = None
        diagnostics = _WriteDiagnostics()
        logger = logging.getLogger("mem0.memory.main")
        level = logger.level
        propagate = logger.propagate
        deduplicated_sessions = {}
        if self.infer:
            logger.addHandler(diagnostics)
            logger.setLevel(logging.DEBUG)
            logger.propagate = False
        try:
            for session in sessions:
                attempted += 1
                if self.infer:
                    messages = [
                        {"role": turn.role, "content": turn.content} for turn in session.turns
                    ]
                    messages[0]["content"] = (
                        f"Session date: {session.date}\n{messages[0]['content']}"
                    )
                else:
                    messages = [
                        {"role": "user", "content": chunk.text} for chunk in session_chunks(session)
                    ]
                try:
                    self.extractor_failure = None
                    self.extracted_facts = None
                    diagnostics.deduplicated = 0
                    results = self.memory.add(
                        messages,
                        user_id=USER_ID,
                        metadata={"source_id": session.source_id, "source_date": session.date},
                        infer=self.infer,
                    )["results"]
                    if self.extractor_failure:
                        raise RuntimeError("Mem0 extraction did not complete")
                    if diagnostics.failure:
                        raise RuntimeError(diagnostics.failure)
                    expected = len(messages) if not self.infer else None
                    if self.extracted_facts is not None:
                        expected = len(self.extracted_facts) - diagnostics.deduplicated
                    if not isinstance(results, list) or (
                        expected is not None and len(results) != expected
                    ):
                        diagnostics.failure = "Mem0 did not confirm the expected writes"
                        raise RuntimeError(diagnostics.failure)
                except Exception as exc:
                    infrastructure_error = (
                        f"Mem0 index failed for {session.source_id}: {type(exc).__name__}"
                    )
                    if self.extractor_failure:
                        infrastructure_error += f" (extractor {self.extractor_failure})"
                    elif diagnostics.failure:
                        infrastructure_error += f" ({diagnostics.failure})"
                    break
                if not results:
                    without_new_memories += 1
                if diagnostics.deduplicated:
                    deduplicated_sessions[session.source_id] = diagnostics.deduplicated
                for text in self.extracted_facts or ():
                    self._extraction_sources.setdefault(text, set()).add(session.source_id)
                completed += 1
                self.sources[session.source_id] = session.date
        finally:
            if self.infer:
                logger.removeHandler(diagnostics)
                logger.setLevel(level)
                logger.propagate = propagate
        if infrastructure_error is None:
            try:
                self.verify_models()
            except Exception as exc:
                infrastructure_error = f"Mem0 model verification failed after indexing: {exc}"
        return IndexReport(
            completed,
            details={
                "ingest_mode": "native" if self.infer else "verbatim",
                "sessions_without_new_memories": without_new_memories,
                "sessions_unattempted": len(sessions) - attempted,
                "native_deduplication_by_session": deduplicated_sessions,
                **({"mem0": self.runtime} if self.runtime is not None else {}),
            },
            infrastructure_error=infrastructure_error,
        )

    def search(self, question: str, question_date: str, limit: int) -> list[Hit]:
        self.verify_models()
        # OSS Mem0 rejects the managed platform's reference_date argument.
        query = question
        if self.infer:
            query = f"{question}\nQuestion date: {question_date}"
        results = self.memory.search(query, filters={"user_id": USER_ID}, top_k=limit)["results"]
        self.verify_models()

        hits = []
        unattributed_extractions = {}
        for result in results:
            source = (result.get("metadata") or {}).get("source_id")
            text = result["memory"]
            other_extractions = self._extraction_sources.get(text, set()) - {source}
            if other_extractions:
                unattributed_extractions[str(len(hits) + 1)] = sorted(other_extractions)
            if source in self.sources:
                hits.append(Hit(text, (source,), self.sources[source]))
            else:
                hits.append(Hit(text))
        self.query_diagnostics = {
            "extracted_source_ids_without_native_attribution": unattributed_extractions,
        }
        return hits

    def close(self) -> None:
        try:
            self.memory.close()
        finally:
            self.memory.vector_store.client.close()


def create(state: Path, config: dict) -> Mem0Adapter:
    state = state.resolve(strict=True)
    if not state.is_dir() or any(state.iterdir()):
        raise ValueError("Mem0 evaluation requires a fresh, empty state directory")
    if config.get("version") != VERSION or version("mem0ai") != VERSION:
        raise ValueError(f"Mem0 OSS adapter requires mem0ai=={VERSION}")
    if version("fastembed") != "0.8.0" or version("en-core-web-sm") != "3.8.0":
        raise ValueError("Mem0 OSS adapter requires fastembed==0.8.0 and en-core-web-sm==3.8.0")
    ingest_mode = config.get("ingest_mode", "native")
    if ingest_mode not in {"native", "verbatim"}:
        raise ValueError("Mem0 ingest_mode must be native or verbatim")
    infer = ingest_mode == "native"

    def verify_models():
        return verify_ollama(config, require_llm=infer)

    url = verify_models()
    bm25_cache = Path(config["bm25_cache"])
    if not bm25_cache.is_absolute() or not bm25_cache.is_dir():
        raise ValueError("Pass an absolute path to the staged fastembed BM25 cache")
    runtime = {
        "packages": {name: version(name) for name in PACKAGES},
        "bm25_sha256": _bm25_identity(bm25_cache),
    }
    if config.get("runtime_identity", runtime) != runtime:
        raise ValueError("Mem0 packages or BM25 cache differ from the frozen identity")

    # Mem0 captures its telemetry and state configuration during the first import.
    # The memory stores and the model endpoints are explicit for each adapter.
    scope = {
        "MEM0_TELEMETRY": "false",
        "MEM0_DIR": str(state),
        "FASTEMBED_CACHE_PATH": str(bm25_cache),
        "HF_HUB_OFFLINE": "1",
        "ORT_DISABLE_TELEMETRY": "1",
        "NO_PROXY": "*",
        "no_proxy": "*",
    }
    previous = {name: environ.get(name) for name in scope}
    environ.update(scope)
    try:
        from mem0 import Memory
        from mem0.memory.telemetry import MEM0_TELEMETRY
        from mem0.utils.spacy_models import get_nlp_full, get_nlp_lemma

        if MEM0_TELEMETRY:
            raise RuntimeError("Mem0 was initialized with telemetry enabled")
        local_config = {
            "history_db_path": str(state / "history.sqlite3"),
            "vector_store": {
                "provider": "qdrant",
                "config": {
                    "collection_name": "memories",
                    "path": str(state / "qdrant"),
                    "embedding_model_dims": config["embedding_dimensions"],
                },
            },
            "llm": {
                "provider": "ollama",
                "config": {
                    "model": config.get("llm_model", config["embedding_model"]),
                    "ollama_base_url": url,
                    "temperature": 0.0,
                    "top_p": 1.0,
                },
            },
            "embedder": {
                "provider": "ollama",
                "config": {
                    "model": config["embedding_model"],
                    "ollama_base_url": url,
                    "embedding_dims": config["embedding_dimensions"],
                },
            },
        }
        memory = Memory.from_config(local_config)
        adapter = Mem0Adapter(memory, infer=infer, runtime=runtime, verify_models=verify_models)
        try:
            if infer:
                from mem0.memory.utils import extract_json, remove_code_blocks

                memory.llm.generate_response = adapter.tracked_extractor(
                    memory.llm.generate_response,
                    lambda response: _check_extraction(response, remove_code_blocks, extract_json),
                )
            for store in (memory.vector_store, memory.entity_store):
                if store._get_bm25_encoder() is None:
                    raise RuntimeError("Could not load Mem0's staged Qdrant BM25 encoder")
            if get_nlp_full() is None or get_nlp_lemma() is None:
                raise RuntimeError("Could not load Mem0's staged spaCy model")
        except BaseException:
            adapter.close()
            raise
        return adapter
    finally:
        for name, value in previous.items():
            if value is None:
                environ.pop(name, None)
            else:
                environ[name] = value
