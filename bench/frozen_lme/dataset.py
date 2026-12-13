"""Load the published revision into reader and scorer data with distinct access paths."""

from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from pathlib import Path
import json

from .contracts import Session, Turn


DATASET_REVISION = "98d7416c24c778c2fee6e6f3006e7a073259d48f"
DATASET_SHA256 = "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"
DATASET_URL = (
    f"https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/"
    f"{DATASET_REVISION}/longmemeval_s_cleaned.json"
)
QUESTION_TYPES = {
    "knowledge-update",
    "multi-session",
    "single-session-assistant",
    "single-session-preference",
    "single-session-user",
    "temporal-reasoning",
}
PILOT_SEED = "fidelis-lme-pilot-v1"


@dataclass(frozen=True)
class Question:
    id: str
    type: str
    question: str
    date: str
    sessions: tuple[Session, ...]
    reference: str
    gold: frozenset[str]
    abstention: bool

    @property
    def stratum(self) -> str:
        return "abstention" if self.abstention else self.type


def _date(value: str) -> str:
    # The source supplies local times and weekday names, with no timezone.
    date, _, clock = value.split()
    return datetime.fromisoformat(f"{date.replace('/', '-')}T{clock}").isoformat(timespec="minutes")


def load_item(row: dict) -> Question:
    question_date = _date(row["question_date"])
    question_type = row["question_type"]
    if question_type not in QUESTION_TYPES:
        raise ValueError(f"Unexpected question type: {question_type}")
    source_rows = list(
        zip(
            row["haystack_session_ids"],
            row["haystack_dates"],
            row["haystack_sessions"],
            strict=True,
        )
    )
    source_rows.sort(key=lambda entry: _date(entry[1]))
    mapping = {}
    sessions = []
    for ordinal, (raw_id, raw_date, turns) in enumerate(source_rows):
        date = _date(raw_date)
        if date[:10] > question_date[:10] or not turns:
            raise ValueError(f"Invalid session on {row['question_id']}")
        source_id = f"s{ordinal:05d}"
        mapping.setdefault(raw_id, []).append(source_id)
        # Construct an allowlisted object. The original turn can contain has_answer.
        safe_turns = tuple(Turn(turn["role"], turn["content"]) for turn in turns)
        sessions.append(Session(source_id, date, safe_turns))
    abstention = row["question_id"].endswith("_abs")
    gold = frozenset(
        source_id for raw_id in row["answer_session_ids"] for source_id in mapping[raw_id]
    )
    if not abstention and not gold:
        raise ValueError(f"Missing gold session on {row['question_id']}")
    return Question(
        id=row["question_id"],
        type=question_type,
        question=row["question"],
        date=question_date,
        sessions=tuple(sessions),
        reference=str(row["answer"]),
        gold=frozenset() if abstention else gold,
        abstention=abstention,
    )


def load_dataset(path: Path) -> list[Question]:
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != DATASET_SHA256:
        raise ValueError(f"Expected SHA-256 {DATASET_SHA256} for {path}")
    questions = [load_item(item) for item in json.loads(raw)]
    if len(questions) != 500 or len({q.id for q in questions}) != 500:
        raise ValueError("LongMemEval-S must contain 500 distinct questions")
    if sum(question.abstention for question in questions) != 30:
        raise ValueError("LongMemEval-S must contain 30 abstention cases")
    return questions


def select_pilot(questions: list[Question]) -> list[Question]:
    selected = set()
    for stratum in sorted(QUESTION_TYPES | {"abstention"}):
        members = [question for question in questions if question.stratum == stratum]
        members.sort(key=lambda question: sha256(f"{PILOT_SEED}/{question.id}".encode()).digest())
        if len(members) < 2:
            raise ValueError(f"The pilot requires two questions for {stratum}")
        selected.update(question.id for question in members[:2])
    return [question for question in questions if question.id in selected]


def cluster_ids(questions: list[Question]) -> dict[str, str]:
    """Link answer/abstention twins and questions with shared gold transcripts."""
    parents = {question.id: question.id for question in questions}
    seen_gold: dict[bytes, str] = {}

    def root(key: str) -> str:
        while parents[key] != key:
            key = parents[key]
        return key

    def join(left: str, right: str) -> None:
        first, second = sorted((root(left), root(right)))
        parents[second] = first

    for question in questions:
        if question.abstention:
            partner = question.id.removesuffix("_abs")
            if partner in parents:
                join(question.id, partner)
        for session in question.sessions:
            if session.source_id not in question.gold:
                continue
            transcript = json.dumps([(turn.role, turn.content) for turn in session.turns])
            content_hash = sha256(transcript.encode()).digest()
            prev = seen_gold.setdefault(content_hash, question.id)
            join(question.id, prev)
    return {question.id: root(question.id) for question in questions}
