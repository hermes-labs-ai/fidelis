"""Matched local baselines over identical role-preserving transcript chunks."""

from collections import Counter
import json
import math
import re
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from .contracts import Hit, IndexReport, Session


CHUNK_CHARS = 2400
OLLAMA_URL = "http://127.0.0.1:11434"
NOMIC_DIGEST = "0a109f422b47e3a30ba2b10eca18548e944e8a23073ee3f3e947efcf3c45e59f"
_WORD = re.compile(r"[^\W_]+")


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def session_chunks(session: Session) -> list[Hit]:
    pieces = []
    for turn in session.turns:
        prefix = f"{turn.role}: "
        width = CHUNK_CHARS - len(prefix)
        pieces.extend(
            prefix + turn.content[start : start + width]
            for start in range(0, max(1, len(turn.content)), width)
        )
    chunks = []
    current = ""
    for piece in pieces:
        if current and len(current) + len(piece) + 1 > CHUNK_CHARS:
            chunks.append(Hit(current, (session.source_id,), session.date))
            current = ""
        current = f"{current}\n{piece}" if current else piece
    if current:
        chunks.append(Hit(current, (session.source_id,), session.date))
    return chunks


def session_hit(session: Session) -> Hit:
    text = "\n".join(f"{turn.role}: {turn.content}" for turn in session.turns)
    return Hit(text, (session.source_id,), session.date)


def _terms(text: str) -> list[str]:
    return _WORD.findall(text.casefold())


def _context_overflow(error: HTTPError) -> bool:
    if error.code not in {400, 413, 500}:
        return False
    try:
        with error:
            result = json.loads(error.read(4096))
    except (ValueError, OSError):
        return False
    message = result.get("error") if isinstance(result, dict) else None
    return isinstance(message, str) and message in {
        "input length exceeds maximum context length",
        "the input length exceeds the context length",
    }


class Baseline:
    def __init__(self, mode: str, config: dict):
        self.mode = mode
        self.hits: list[Hit] = []
        if mode == "dense":
            import numpy as np

            self.np = np
            self.origin = config.get("ollama_url", OLLAMA_URL).rstrip("/")
            address = urlsplit(self.origin)
            if (
                address.scheme != "http"
                or address.hostname not in {"127.0.0.1", "::1"}
                or address.username
                or address.password
                or address.path
                or address.query
                or address.fragment
            ):
                raise ValueError("Embedding requires an isolated loopback HTTP endpoint")
            self.model = config.get("model", "nomic-embed-text:latest")
            self.digest = config.get("model_digest", NOMIC_DIGEST)
            self.opener = build_opener(ProxyHandler({}), _NoRedirect())
            self._verify_model()

    def _verify_model(self) -> None:
        tags = self._request("/api/tags")
        if not any(
            model["name"] == self.model and model["digest"] == self.digest
            for model in tags["models"]
        ):
            raise ValueError("Dense baseline model differs from the frozen identity")

    def _request(self, path: str, body: dict | None = None) -> dict:
        data = json.dumps(body).encode() if body is not None else None
        request = Request(self.origin + path, data, {"Content-Type": "application/json"})
        with self.opener.open(request, timeout=120) as response:
            return json.load(response)

    def _embed_block(self, block: list[str]):
        self._verify_model()
        try:
            result = self._request(
                "/api/embed",
                {
                    "model": self.model,
                    "input": block,
                    "truncate": False,
                },
            )
        except HTTPError as error:
            if not _context_overflow(error):
                raise
            if len(block) > 1:
                mid = len(block) // 2
                return [*self._embed_block(block[:mid]), *self._embed_block(block[mid:])]
            text = block[0]
            mid = len(text) // 2
            if not mid:
                raise
            left, right = text[:mid], text[mid:]
            fragments = [*self._embed_block([left]), *self._embed_block([right])]
            return [self.np.average(fragments, axis=0, weights=[len(left), len(right)])]
        self._verify_model()
        vectors = self.np.asarray(result["embeddings"], dtype=self.np.float32)
        if vectors.ndim != 2 or len(vectors) != len(block):
            raise ValueError("Ollama returned an incomplete embedding batch")
        if not self.np.isfinite(vectors).all() or not self.np.any(vectors, axis=1).all():
            raise ValueError("Ollama returned an invalid embedding")
        return list(vectors)

    def _embed(self, texts: list[str]):
        vectors = []
        for start in range(0, len(texts), 32):
            vectors.extend(self._embed_block(texts[start : start + 32]))
        matrix = self.np.asarray(vectors, dtype=self.np.float32)
        norms = self.np.linalg.norm(matrix, axis=1, keepdims=True)
        if not self.np.isfinite(matrix).all() or (norms <= 0).any():
            raise ValueError("Ollama returned an invalid embedding")
        return matrix / norms

    def index(self, sessions: tuple[Session, ...]) -> IndexReport:
        if self.mode == "recent":
            self.hits = [session_hit(session) for session in reversed(sessions)]
        else:
            self.hits = [chunk for session in sessions for chunk in session_chunks(session)]
        if self.mode == "bm25":
            self.documents = [Counter(_terms(hit.text)) for hit in self.hits]
            self.lengths = [doc.total() for doc in self.documents]
            self.avg_length = max(1.0, sum(self.lengths) / max(1, len(self.lengths)))
            self.frequencies = Counter(word for doc in self.documents for word in doc)
        elif self.mode == "dense" and self.hits:
            self.matrix = self._embed([hit.text for hit in self.hits])
        return IndexReport(len(sessions), details={"index_items": len(self.hits)})

    def search(self, question: str, question_date: str, limit: int) -> list[Hit]:
        if self.mode == "recent" or not self.hits:
            return self.hits[:limit]
        if self.mode == "dense":
            scores = self.matrix @ self._embed([question])[0]
        else:
            words = set(_terms(question))
            n = len(self.hits)
            idf = {
                word: math.log1p(
                    (n - self.frequencies[word] + 0.5) / (self.frequencies[word] + 0.5)
                )
                for word in words
            }
            scores = []
            for doc, length in zip(self.documents, self.lengths, strict=True):
                norm = 1.2 * (0.25 + 0.75 * length / self.avg_length)
                scores.append(
                    sum(idf[word] * doc[word] * 2.2 / (doc[word] + norm) for word in sorted(words))
                )
        ranking = sorted(range(len(self.hits)), key=lambda index: (-scores[index], index))
        return [self.hits[index] for index in ranking[:limit]]

    def close(self) -> None:
        pass
