"""Read-only evidence checks for the independent Hermes Vault Memory bake-off."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path


VAULT_HEAD = "8a1a2d03ef6beeb5db0ef201dfba783efcec7a5f"
LME_SHA256 = "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"
SAMPLE_CORPUS_SHA256 = "008a34d38d8078019b01b04a4c014599221fe70c59f82674298e5443eaccf49f"
SAMPLE_QUESTIONS_SHA256 = "1491a2187419abfed9f76eae424c9793fb38b7885c13ef4a7f45e0559e30edc1"
CONTEXT_CHARS = 33_000
LABELS = {"correct", "correct_abstain", "partial", "wrong", "stale", "hallucinated", "missed"}
LME_TYPES = {
    "single-session-user": 64,
    "single-session-assistant": 56,
    "single-session-preference": 30,
    "knowledge-update": 72,
    "temporal-reasoning": 127,
    "multi-session": 121,
    "abstention": 30,
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def file_sha256(path: Path) -> str:
    with path.open("rb") as source:
        digest = hashlib.sha256()
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def read_rows(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def by_id(rows, field: str, label: str) -> dict:
    indexed = {}
    for row in rows:
        key = row[field]
        require(key not in indexed, f"{label} has duplicate rows")
        indexed[key] = row
    return indexed


def coverage(actual: dict, expected: dict, label: str) -> None:
    missing = len(expected.keys() - actual.keys())
    extra = len(actual.keys() - expected.keys())
    require(not (missing or extra), f"{label} coverage: {missing} missing, {extra} unexpected")


def is_answer(value) -> bool:
    return isinstance(value, str) and bool(value.strip()) and not value.strip().startswith("ERROR:")


def check_probe(path: Path) -> dict:
    # The pinned probe's Chroma boot message can precede its JSON on stdout.
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.startswith("{"):
                report = json.loads(line + stream.read())
                break
        else:
            raise ValueError("probe output contains no JSON receipt")
    window, store = report["window"], report["store"]
    require(
        report["packages"] == {"fidelis-memory": "0.2.0", "mem0ai": "2.2.1", "ollama": "0.6.5"},
        "unexpected probe package pins",
    )
    require(report["model"] == "nomic-embed-text:latest", "unexpected embedding model")
    sha256 = r"[a-f0-9]{64}"
    require(bool(re.fullmatch(sha256, report["digest"])), "invalid embedding model digest")
    require(bool(report["ollama_server"]), "missing Ollama version")
    require(
        window["short_suffix_equal"] is False
        and type(window["long_suffix_equal"]) is bool
        and window["dimensions"] == 768
        and window["truncate_false_status"] == 400
        and len(window["prompt_eval_counts"]) == 2
        and all(type(n) is int and n > 0 for n in window["prompt_eval_counts"]),
        "incomplete embedding window controls",
    )
    require(
        store
        == {
            "verbatim_characters": 148_006,
            "store_embeddings": 1,
            "mem0_add_calls": 0,
            "mem0_generate_response_calls": 0,
        },
        "probe did not prove the 0.2.0 synchronous verbatim write shape",
    )
    return {"check": "synthetic_probe", "vault_head": VAULT_HEAD, "probe": report}


def check_corpus(run: Path, corpus_sha: str, questions_sha: str | None):
    sample = questions_sha is None
    corpus = run / "corpus" / "episodes.jsonl"
    frozen_path = run / "corpus" / "questions_frozen.json"
    require(file_sha256(corpus) == corpus_sha, "episodes do not match the expected SHA-256")
    if not sample:
        require(
            file_sha256(frozen_path) == questions_sha,
            "frozen questions do not match the owner-supplied SHA-256",
        )
    frozen = read_json(frozen_path)
    require(frozen["corpus_episodes_sha256"] == corpus_sha, "question freeze is for another corpus")
    if sample:
        question_bytes = json.dumps(
            frozen["questions"], sort_keys=True, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
        require(
            hashlib.sha256(question_bytes).hexdigest() == SAMPLE_QUESTIONS_SHA256,
            "questions differ from the shipped synthetic sample",
        )
    questions = by_id(frozen["questions"], "id", "frozen questions")
    episodes = by_id(read_rows(corpus), "n", "episodes")
    require(
        (len(episodes), len(questions)) == ((10, 8) if sample else (375, 42)),
        "episode or question count differs from the selected frozen corpus",
    )
    if not sample:
        abstentions = sum(q["category"] == "abstain" for q in questions.values())
        require(abstentions == 5, "expected five abstention questions in the original corpus")
    return episodes, questions


def check_bakeoff(
    run: Path,
    arm: str,
    corpus_sha: str,
    questions_sha: str | None,
    version: str = "0.2.0",
) -> dict:
    sample = questions_sha is None
    episodes, questions = check_corpus(run, corpus_sha, questions_sha)
    results = run / "results"
    ingest = read_json(results / f"{arm}_ingest.json")
    require(
        ingest["system"] == arm
        and ingest["complete"] is True
        and ingest["record_unit"] == "episode"
        and ingest["corpus_episodes_sha256"] == corpus_sha
        and ingest["episodes"] == ingest["ok"] == len(episodes),
        "ingest was incomplete, used other inputs, or did not record one item per episode",
    )
    items = by_id(ingest["items"], "n", "ingest items")
    coverage(items, episodes, "ingest items")
    require(all(item["ok"] is True for item in items.values()), "ingest has failed items")
    require(ingest["version"] == version, "unexpected Fidelis ingest version")

    answers = by_id(read_rows(results / f"{arm}_answers.jsonl"), "qid", "reader answers")
    grades = by_id(
        (
            row
            for row in read_rows(results / "judged.jsonl")
            if row["system"] == arm and row["kind"] == "reader"
        ),
        "qid",
        "reader grades",
    )
    coverage(answers, questions, "reader answers")
    coverage(grades, questions, "reader grades")
    counts = Counter()
    for qid, question in questions.items():
        answer, grade = answers[qid], grades[qid]
        require(
            answer["system"] == arm
            and answer["question"] == question["question"]
            and is_answer(answer["answer"])
            and 0 <= answer["context_chars"] <= CONTEXT_CHARS,
            "an answer has wrong inputs, an error, or context over budget",
        )
        require(
            grade["label"] in LABELS
            and grade["category"] == question["category"]
            and grade["answer"] == answer["answer"][:1500]
            and (grade["why"] == "stub" or grade["why"].startswith("stub ")) == sample,
            "a grade failed, used the wrong mode, or does not bind to its reader answer",
        )
        counts[grade["label"]] += 1
    evidence = {
        "check": "synthetic_sample" if sample else "owner_frozen_bakeoff",
        "arm": arm,
        "version": ingest["version"],
        "episodes": len(episodes),
        "reader_answers": len(answers),
        "reader_grades": len(grades),
    }
    if sample:
        controls = by_id(read_rows(results / "nomem_answers.jsonl"), "qid", "no-memory answers")
        coverage(controls, questions, "no-memory answers")
        require(
            "PX12AB3" in answers["P01"]["answer"]
            and "PX12AB3" not in controls["P01"]["answer"]
            and controls["P01"]["answer"] == "I don't know.",
            "the synthetic positive or no-memory control failed",
        )
        evidence["synthetic_control_passed"] = True
    else:
        abstentions = sum(q["category"] == "abstain" for q in questions.values())
        evidence["answerable_reader_grades"] = len(grades) - abstentions
        evidence["abstention_reader_grades"] = abstentions
        evidence["raw_label_counts"] = dict(counts)
    return evidence


def lme_type(entry: dict) -> str:
    return "abstention" if "_abs" in entry["question_id"] else entry["question_type"]


def lme_context(entry: dict, ranked: list[str]) -> str:
    """Render the Round 6 canonical session history, with neutral numbered headers."""
    sessions = dict(
        zip(entry["haystack_session_ids"], zip(entry["haystack_dates"], entry["haystack_sessions"]))
    )
    remaining = CONTEXT_CHARS
    selected = []
    for session_id in ranked:
        if remaining <= 0:
            break
        date, turns = sessions[session_id]
        text = "".join(f"\n\n{turn['role']}: {turn['content'].strip()}" for turn in turns)
        selected.append((date, text[:remaining]))
        remaining -= len(text)
    return "".join(
        f"\n### Session {number}:\nSession Date: {date}\nSession Content:\n{text}\n"
        for number, (date, text) in enumerate(sorted(selected, key=lambda item: item[0]), 1)
    )


def check_lme_rows(questions: dict, run: Path, arm: str, judge: str | None) -> dict:
    context = by_id(read_rows(run / "ctx" / f"{arm}.jsonl"), "question_id", "retrieval rows")
    coverage(context, questions, "retrieval rows")
    answer_types = Counter(map(lme_type, questions.values()))
    recall = {k: Counter() for k in (1, 5, 10)}
    for qid, entry in questions.items():
        ranked = context[qid]["ranked"]
        require(
            isinstance(ranked, list)
            and len(set(ranked)) == len(ranked)
            and set(ranked) <= set(entry["haystack_session_ids"]),
            "retrieval returned duplicate, unknown, or off-haystack sessions",
        )
        require(
            context[qid]["context"] == lme_context(entry, ranked),
            "context differs from canonical Round 6 formatting or does not match the ranking",
        )
        if lme_type(entry) == "abstention":
            continue
        gold = set(entry["answer_session_ids"])
        require(bool(gold), "answerable question has no gold sessions")
        for k, stats in recall.items():
            top = set(ranked[:k])
            stats["any"] += bool(top & gold)
            stats["all"] += gold <= top

    denominator = len(questions) - answer_types["abstention"]
    evidence = {
        "check": "round6_lme",
        "arm": arm,
        "retrieval_rows": len(context),
        "recall_denominator": denominator,
        "recall_percent": {
            f"{label}@{k}": round(100 * stats[label] / denominator, 1)
            for k, stats in recall.items()
            for label in ("any", "all")
        },
    }
    if judge is None:
        return evidence

    hypotheses = by_id(
        read_rows(run / "results" / f"{arm}_hyp.jsonl"), "question_id", "reader hypotheses"
    )
    grades = by_id(read_rows(run / "results" / f"{arm}_eval.jsonl"), "question_id", "judge grades")
    coverage(hypotheses, questions, "reader hypotheses")
    coverage(grades, questions, "judge grades")
    correct = Counter()
    for qid, entry in questions.items():
        require(
            is_answer(hypotheses[qid]["hypothesis"]), "reader returned an error or empty answer"
        )
        grade = grades[qid]
        label = grade["autoeval_label"]["label"]
        raw = grade["judge_raw"].strip().lower().rstrip(".")
        require(
            grade["question_type"] == entry["question_type"]
            and grade["autoeval_label"]["model"] == judge
            and type(label) is bool
            and raw in {"yes", "no"}
            and label == (raw == "yes"),
            "judge returned an error, unexpected model or type, or ambiguous verdict",
        )
        correct[lme_type(entry)] += label

    return evidence | {
        "reader_answers": len(hypotheses),
        "judge_grades": len(grades),
        "qa_percent": round(100 * sum(correct.values()) / len(grades), 1),
        "qa_by_type": {
            kind: {"correct": correct[kind], "total": n} for kind, n in answer_types.items()
        },
    }


def lme_judge_inputs(run: Path, arm: str) -> dict:
    return {
        "vault_head": VAULT_HEAD,
        "dataset_sha256": LME_SHA256,
        "context_sha256": file_sha256(run / "ctx" / f"{arm}.jsonl"),
        "hypotheses_sha256": file_sha256(run / "results" / f"{arm}_hyp.jsonl"),
    }


def check_lme_judge_binding(run: Path, arm: str, judge: str) -> None:
    receipt_path = run / "results" / f"{arm}_qa_binding.json"
    require(receipt_path.is_file(), "QA has no input binding; run the pinned judge wrapper")
    expected = lme_judge_inputs(run, arm) | {
        "judge": judge,
        "grades_sha256": file_sha256(run / "results" / f"{arm}_eval.jsonl"),
    }
    require(
        read_json(receipt_path) == expected, "QA metadata or graded inputs changed after judging"
    )


def check_lme(dataset: Path, run: Path, arm: str, judge: str | None) -> dict:
    require(
        file_sha256(dataset) == LME_SHA256, "dataset differs from official cleaned LongMemEval-S"
    )
    questions = by_id(read_json(dataset), "question_id", "LongMemEval-S questions")
    require(
        Counter(map(lme_type, questions.values())) == LME_TYPES,
        "unexpected LongMemEval-S question type counts",
    )
    if judge is not None:
        check_lme_judge_binding(run, arm, judge)
    return check_lme_rows(questions, run, arm, judge) | {"dataset_sha256": LME_SHA256}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    probe = commands.add_parser("probe")
    probe.add_argument("json", type=Path)
    sample = commands.add_parser("sample")
    owner = commands.add_parser("owner")
    lme = commands.add_parser("lme")
    for command in (sample, owner, lme):
        command.add_argument("run", type=Path)
        command.add_argument("--arm", default="fidelis")
    for command in (sample, owner):
        command.add_argument("--expected-version", default="0.2.0")
    owner.add_argument("--corpus-sha256", required=True)
    owner.add_argument("--questions-sha256", required=True)
    lme.add_argument("--dataset", type=Path, required=True)
    lme.add_argument("--judge", default="gpt-6.1-sol")
    lme.add_argument("--retrieval-only", action="store_true")

    args = parser.parse_args(argv)
    try:
        if args.command == "probe":
            result = check_probe(args.json)
        else:
            require(bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+-]*", args.arm)), "invalid arm")
            if args.command == "sample":
                result = check_bakeoff(
                    args.run, args.arm, SAMPLE_CORPUS_SHA256, None, args.expected_version
                )
            elif args.command == "owner":
                require(
                    args.corpus_sha256.startswith("17fe023c"),
                    "expected episode hash does not match the public Round 6 hash prefix",
                )
                result = check_bakeoff(
                    args.run,
                    args.arm,
                    args.corpus_sha256,
                    args.questions_sha256,
                    args.expected_version,
                )
            else:
                judge = None if args.retrieval_only else args.judge
                result = check_lme(args.dataset, args.run, args.arm, judge)
    except (KeyError, TypeError, json.JSONDecodeError):
        parser.exit(1, "Validation failed: missing fields or malformed evidence\n")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Validation failed: {exc}\n")
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
