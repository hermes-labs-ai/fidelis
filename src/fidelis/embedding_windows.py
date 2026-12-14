"""Strict Ollama embeddings over complete, bounded spans of source text."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

_WINDOW_CHARS = 2048
_OVERLAP_CHARS = 128
_BATCH_SIZE = 16
_WINDOW_POLICY = "strict-windows-v2"
_MAX_WINDOWS_PER_INPUT = 2048


class EmbeddingWindowLimit(ValueError):
    """An input needs more embeddings than the operation can safely process."""


class EmbeddingModelChanged(RuntimeError):
    """A mutable model tag no longer identifies the configured revision."""


def normalize_model_digest(digest: str) -> str:
    return digest.lower().removeprefix("sha256:")


def _model_name(name: str) -> str:
    return name if ":" in name.rsplit("/", 1)[-1] else f"{name}:latest"


@dataclass(frozen=True)
class Window:
    start: int
    end: int
    vector: list[float]


class WindowVector(list):
    """The leading span for legacy vector consumers, with all spans attached."""

    def __init__(self, windows: list[Window], model_digest: str | None = None):
        super().__init__(windows[0].vector)
        self.windows = windows
        self.model_digest = model_digest


def _context_overflow(exc: Exception) -> bool:
    return getattr(exc, "status_code", None) in {400, 413, 500} and (
        "exceeds the context length" in str(exc).lower()
    )


def _cut(text: str, start: int, end: int) -> int:
    """Favor a paragraph, line or word boundary near the desired endpoint."""
    lower = start + 3 * (end - start) // 4
    for delimiter in ("\n\n", "\n", " "):
        hit = text.rfind(delimiter, lower, end)
        if hit != -1:
            return hit + len(delimiter)
    return end


def _initial_spans(text: str):
    start = 0
    while start + _WINDOW_CHARS < len(text):
        end = _cut(text, start, start + _WINDOW_CHARS)
        yield start, end
        start = end - _OVERLAP_CHARS
    yield start, len(text)


class OllamaWindows:
    """Use the installed Ollama endpoint as the authority on its context."""

    def __init__(self, client, model: str, *, model_revision: str | None = None):
        self.client = client
        self.model = model
        self._verify_digest = model_revision is None
        if model_revision is None:
            model_revision = self._model_digest()
        self.model_digest = normalize_model_digest(model_revision)
        identity = f"{_WINDOW_POLICY}\0{_model_name(model)}\0{self.model_digest}"
        self.revision = hashlib.sha256(identity.encode()).hexdigest()

    def _model_digest(self) -> str:
        model = _model_name(self.model)
        for entry in self.client.list().get("models", []):
            name = entry.get("model") or entry.get("name") or ""
            digest = entry.get("digest")
            if _model_name(name) == model and digest:
                return str(digest)
        raise RuntimeError("Ollama did not report an embedding model digest")

    def _check_digest(self) -> None:
        if self._verify_digest and normalize_model_digest(self._model_digest()) != self.model_digest:
            raise EmbeddingModelChanged("Ollama embedding model changed; restart Fidelis")

    def _embed_requests(self, texts, prefix, spans, cache):
        inputs = [prefix + texts[i][start:end] for i, start, end in spans]
        uncached = list(dict.fromkeys(text for text in inputs if text not in cache))
        if not uncached:
            for (i, start, end), text in zip(spans, inputs):
                yield i, Window(start, end, cache[text])
            return
        self._check_digest()
        try:
            reply = self.client.embed(model=self.model, input=uncached, truncate=False)
        except Exception as exc:
            if not _context_overflow(exc):
                raise
            if len(spans) > 1:
                middle = len(spans) // 2
                yield from self._embed_requests(texts, prefix, spans[:middle], cache)
                yield from self._embed_requests(texts, prefix, spans[middle:], cache)
                return
            i, start, end = spans[0]
            if end - start <= 1:
                raise
            middle = _cut(texts[i], start, start + (end - start) // 2)
            overlap = min(_OVERLAP_CHARS, (end - start) // 8)
            yield from self._embed_requests(
                texts, prefix, [(i, start, middle + overlap), (i, middle, end)], cache,
            )
            return
        vectors = reply.get("embeddings") or []
        self._check_digest()
        if len(vectors) != len(uncached):
            raise ValueError("Ollama returned an unexpected number of embeddings")
        for text, vector in zip(uncached, vectors):
            if not vector or not all(math.isfinite(value) for value in vector):
                raise ValueError("Ollama returned an invalid embedding")
            cache[text] = vector
        for (i, start, end), text in zip(spans, inputs):
            yield i, Window(start, end, cache[text])

    def embed_many(
        self, texts: list[str], *, prefix: str = "", max_windows: int | None = None,
    ) -> list[list[Window]]:
        """Embed every source span, keeping input and response batches bounded."""
        if not texts:
            return []
        grouped: list[list[Window]] = [[] for _ in texts]
        pending = []
        cache = {}
        dimension = None
        count = 0

        def flush() -> None:
            nonlocal dimension, count
            for i, window in self._embed_requests(texts, prefix, pending, cache):
                if len(grouped[i]) >= _MAX_WINDOWS_PER_INPUT or (
                    max_windows is not None and count >= max_windows
                ):
                    raise EmbeddingWindowLimit("input exceeds the embedding window budget")
                if dimension is not None and len(window.vector) != dimension:
                    raise ValueError("Ollama returned inconsistent embedding dimensions")
                dimension = len(window.vector)
                grouped[i].append(window)
                count += 1
            pending.clear()

        for i, text in enumerate(texts):
            for start, end in _initial_spans(text):
                pending.append((i, start, end))
                if len(pending) == _BATCH_SIZE:
                    flush()
        if pending:
            flush()
        return grouped

    def embed(self, text: str, memory_action=None) -> WindowVector:
        digest = self.model_digest if self._verify_digest else None
        return WindowVector(self.embed_many([text])[0], digest)

    def embed_batch(self, texts: list[str], memory_action=None) -> list[WindowVector]:
        digest = self.model_digest if self._verify_digest else None
        return [WindowVector(windows, digest) for windows in self.embed_many(texts)]


def configure_ollama_embeddings(embedding_model, *, model_revision: str | None = None):
    """Keep mem0's initialized, timed client and replace its truncating calls."""
    windows = OllamaWindows(
        embedding_model.client, embedding_model.config.model, model_revision=model_revision,
    )
    embedding_model.fidelis_windows = windows
    embedding_model.embed = windows.embed
    embedding_model.embed_batch = windows.embed_batch
    return windows


def configured_windows(memory) -> OllamaWindows | None:
    windows = getattr(getattr(memory, "embedding_model", None), "fidelis_windows", None)
    return windows if isinstance(windows, OllamaWindows) else None
