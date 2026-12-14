"""The memory layer receives only timestamped history and the question."""

from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class Turn:
    role: str
    content: str


@dataclass(frozen=True)
class Session:
    source_id: str
    date: str
    turns: tuple[Turn, ...]


@dataclass(frozen=True)
class Hit:
    text: str
    source_ids: tuple[str, ...] = ()
    date: str | None = None


@dataclass(frozen=True)
class IndexReport:
    indexed_sessions: int
    rejected_sessions: tuple[str, ...] = ()
    details: dict = field(default_factory=dict)
    infrastructure_error: str | None = None


class Adapter(Protocol):
    def index(self, sessions: tuple[Session, ...]) -> IndexReport: ...

    def search(self, question: str, question_date: str, limit: int) -> list[Hit]: ...

    def close(self) -> None: ...
