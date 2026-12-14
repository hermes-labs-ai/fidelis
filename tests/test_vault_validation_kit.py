import hashlib
import json

import pytest

from bench.vault_validation import candidate, judge_lme, validate


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


@pytest.fixture
def sample(tmp_path, monkeypatch):
    corpus = tmp_path / "corpus"
    results = tmp_path / "results"
    episodes = [{"n": n, "text": f"example {n}"} for n in range(10)]
    episode_file = corpus / "episodes.jsonl"
    write_rows(episode_file, episodes)
    corpus_sha = validate.file_sha256(episode_file)
    questions = [
        {"id": qid, "question": "example question", "category": "policy", "gold": "PX12AB3"}
        for qid in ["P01", *map(str, range(7))]
    ]
    frozen = {"questions": questions, "corpus_episodes_sha256": corpus_sha}
    (corpus / "questions_frozen.json").write_text(json.dumps(frozen), encoding="utf-8")
    digest = hashlib.sha256(
        json.dumps(questions, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    monkeypatch.setattr(validate, "SAMPLE_QUESTIONS_SHA256", digest)

    answers = [
        {
            "system": "fidelis",
            "qid": q["id"],
            "question": q["question"],
            "context_chars": 23,
            "answer": q["gold"],
        }
        for q in questions
    ]
    write_rows(results / "fidelis_answers.jsonl", answers)
    write_rows(
        results / "nomem_answers.jsonl",
        [{**answer, "system": "nomem", "answer": "I don't know."} for answer in answers],
    )
    write_rows(
        results / "judged.jsonl",
        [
            {
                "system": "fidelis",
                "qid": answer["qid"],
                "kind": "reader",
                "answer": answer["answer"],
                "label": "correct",
                "why": "stub 1.00",
                "category": "policy",
            }
            for answer in answers
        ],
    )
    ingest = {
        "system": "fidelis",
        "complete": True,
        "record_unit": "episode",
        "version": "0.3.0rc1",
        "corpus_episodes_sha256": corpus_sha,
        "episodes": 10,
        "ok": 10,
        "items": [{"n": ep["n"], "ok": True} for ep in episodes],
    }
    (results / "fidelis_ingest.json").write_text(json.dumps(ingest), encoding="utf-8")
    return tmp_path, corpus_sha, answers


def test_sample_checks_full_coverage_and_protocol(sample):
    run, corpus_sha, answers = sample
    with pytest.raises(ValueError, match="unexpected Fidelis ingest version"):
        validate.check_bakeoff(run, "fidelis", corpus_sha, None)
    result = validate.check_bakeoff(run, "fidelis", corpus_sha, None, "0.3.0rc1")
    assert (result["episodes"], result["reader_answers"], result["reader_grades"]) == (10, 8, 8)
    assert result["synthetic_control_passed"] is True
    assert "qa_percent" not in result
    write_rows(run / "results/fidelis_answers.jsonl", [*answers[:-1], answers[0]])
    with pytest.raises(ValueError, match="reader answers has duplicate rows"):
        validate.check_bakeoff(run, "fidelis", corpus_sha, None, "0.3.0rc1")


@pytest.fixture
def lme(tmp_path):
    questions = {
        qid: {
            "question_id": qid,
            "question_type": "multi-session",
            "haystack_session_ids": ["answer_one", "answer_two", "other"],
            "answer_session_ids": ["answer_one", "answer_two"] if "_abs" not in qid else [],
            "haystack_dates": ["2022/01/02", "2022/01/01", "2022/01/03"],
            "haystack_sessions": [
                [{"role": "user", "content": "First retrieved note."}],
                [{"role": "assistant", "content": "Earlier note."}],
                [{"role": "user", "content": "Distractor."}],
            ],
        }
        for qid in ("q1", "q2_abs")
    }
    ranked = ["answer_one", "answer_two"]
    context = [
        {
            "question_id": qid,
            "ranked": ranked,
            "context": (
                "\n### Session 1:\nSession Date: 2022/01/01\nSession Content:\n"
                "\n\nassistant: Earlier note.\n"
                "\n### Session 2:\nSession Date: 2022/01/02\nSession Content:\n"
                "\n\nuser: First retrieved note.\n"
            ),
        }
        for qid in questions
    ]
    write_rows(tmp_path / "ctx/arm.jsonl", context)
    write_rows(
        tmp_path / "results/arm_hyp.jsonl",
        [{"question_id": qid, "hypothesis": "An answer."} for qid in questions],
    )
    grades = [
        {
            "question_id": qid,
            "question_type": "multi-session",
            "judge_raw": verdict,
            "autoeval_label": {"model": "judge", "label": verdict == "Yes."},
        }
        for qid, verdict in zip(questions, ("Yes.", "No"))
    ]
    write_rows(tmp_path / "results/arm_eval.jsonl", grades)
    return tmp_path, questions, context, grades


def test_lme_validates_retrieval_and_judge_coverage(lme):
    run, questions, _, grades = lme
    result = validate.check_lme_rows(questions, run, "arm", "judge")
    assert result["recall_denominator"] == 1
    assert result["recall_percent"]["any@1"] == 100
    assert result["recall_percent"]["all@1"] == 0
    assert result["recall_percent"]["all@5"] == 100
    assert result["qa_percent"] == 50
    assert result["qa_by_type"]["abstention"] == {"correct": 0, "total": 1}
    write_rows(run / "results/arm_eval.jsonl", grades[:1])
    with pytest.raises(ValueError, match="judge grades coverage: 1 missing"):
        validate.check_lme_rows(questions, run, "arm", "judge")


def test_lme_rejects_session_id_leak_and_wrong_haystack(lme):
    run, questions, context, _ = lme
    ctx_file = run / "ctx/arm.jsonl"
    write_rows(ctx_file, [{**context[0], "context": "answer_one"}, context[1]])
    with pytest.raises(ValueError, match="canonical Round 6 formatting"):
        validate.check_lme_rows(questions, run, "arm", None)
    write_rows(ctx_file, [{**context[0], "ranked": ["outside"]}, context[1]])
    with pytest.raises(ValueError, match="off-haystack"):
        validate.check_lme_rows(questions, run, "arm", None)


def test_lme_ranks_before_cutting_then_date_sorts():
    original_budget = validate.CONTEXT_CHARS
    entry = {
        "haystack_session_ids": ["answer_one", "answer_two"],
        "haystack_sessions": [
            [{"role": "user", "content": "A" * original_budget}],
            [{"role": "user", "content": "LOOKUP"}],
        ],
        "haystack_dates": ["2022/03/05", "2022/02/01"],
    }
    result = validate.lme_context(entry, ["answer_one", "answer_two"])
    assert result.endswith("A" * (original_budget - len("\n\nuser: ")) + "\n")
    assert "LOOKUP" not in result


class FakeCandidate:
    def __init__(self, *, broken_span=False):
        self.records = {}
        self.broken_span = broken_span

    def health(self):
        return {"count": len(self.records)}

    def request(self, endpoint, payload):
        if endpoint == "/store":
            record_id = str(len(self.records) + 1)
            self.records[record_id] = payload["text"]
            return {"status": "stored", "queued_total": 0, "id": record_id}
        if endpoint == "/get":
            return {"id": payload["id"], "text": self.records[payload["id"]]}
        assert endpoint == "/query"
        record_id, text = next(
            (record_id, text) for record_id, text in self.records.items() if payload["text"] in text
        )
        start = text.index(payload["text"])
        end = len(text)
        span = {"start": start + self.broken_span, "end": end, "text": text[start:end]}
        return {"memories": [{"id": record_id, "text": text, "matched_spans": [span]}]}


def test_candidate_tail_probe_refuses_dirty_store_and_invalid_span():
    clean = FakeCandidate()
    result = candidate.check_tail(clean, "test-version")
    assert result["canonical_round_trips"] == result["top1_tail_matches"] == 2
    assert result["tail_starts_at"] > 33_000
    with pytest.raises(ValueError, match="fresh disposable store"):
        candidate.check_tail(clean, "test-version")
    with pytest.raises(ValueError, match="exact Unicode slice"):
        candidate.check_tail(FakeCandidate(broken_span=True), "test-version")


def test_released_probe_accepts_boot_preamble_and_checks_generation(tmp_path):
    path = tmp_path / "probe.log"
    report = {
        "packages": {"fidelis-memory": "0.2.0", "mem0ai": "2.2.1", "ollama": "0.6.5"},
        "model": "nomic-embed-text:latest",
        "digest": "a" * 64,
        "ollama_server": "0.40.22",
        "window": {
            "short_suffix_equal": False,
            "long_suffix_equal": True,
            "prompt_eval_counts": [2048, 2048],
            "dimensions": 768,
            "truncate_false_status": 400,
        },
        "store": {
            "verbatim_characters": 148_006,
            "store_embeddings": 1,
            "mem0_add_calls": 0,
            "mem0_generate_response_calls": 0,
        },
    }
    path.write_text("Chroma boot notice\n" + json.dumps(report), encoding="utf-8")
    assert validate.check_probe(path)["probe"]["window"]["long_suffix_equal"] is True
    report["store"]["mem0_generate_response_calls"] = 1
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="synchronous verbatim write"):
        validate.check_probe(path)


def test_judge_wrapper_binds_exact_inputs_and_refuses_stale_grades(tmp_path, monkeypatch):
    r6 = tmp_path / "r6"
    run = r6 / "lme"
    helper = r6 / "scripts/gpt_judge.py"
    helper.parent.mkdir(parents=True)
    helper.write_text("# judge helper", encoding="utf-8")
    harness = tmp_path / "vault"
    runner = harness / "bakeoff/round6/lme_run.py"
    runner.parent.mkdir(parents=True)
    runner.touch()
    runner.with_name("gpt_judge.py").write_bytes(helper.read_bytes())
    dataset = run / "data/longmemeval_s_cleaned.json"
    write_rows(dataset, [])
    monkeypatch.setattr(judge_lme, "LME_SHA256", validate.file_sha256(dataset))
    monkeypatch.setattr(judge_lme, "check_harness", lambda path: None)
    monkeypatch.delenv("BAKEOFF_DRY_RUN", raising=False)
    write_rows(run / "ctx/arm.jsonl", [{"question_id": "one", "context": "example"}])
    hypotheses = run / "results/arm_hyp.jsonl"
    write_rows(hypotheses, [{"question_id": "one", "hypothesis": "original"}])
    grades = run / "results/arm_eval.jsonl"

    def run_judge(argv, **kwargs):
        assert argv[2:] == ["judge", "arm", "2"]
        assert kwargs["env"]["R6"] == str(r6)
        assert kwargs["env"]["LME_JUDGE"] == "judge-model"
        write_rows(grades, [{"question_id": "one", "judge_raw": "yes"}])

    monkeypatch.setattr(judge_lme.subprocess, "run", run_judge)
    with pytest.raises(ValueError, match="no input binding"):
        validate.check_lme_judge_binding(run, "arm", "judge-model")
    judge_lme.judge(run, harness, "arm", "judge-model", 2)
    validate.check_lme_judge_binding(run, "arm", "judge-model")
    with pytest.raises(ValueError, match="fresh output file"):
        judge_lme.judge(run, harness, "arm", "judge-model", 2)
    write_rows(hypotheses, [{"question_id": "one", "hypothesis": "changed"}])
    with pytest.raises(ValueError, match="graded inputs changed"):
        validate.check_lme_judge_binding(run, "arm", "judge-model")


def test_candidate_waits_only_for_in_progress_health(monkeypatch):
    pending = {"version": "candidate", "queued": 0, "status": "degraded", "probe_refreshing": True}
    healthy = {**pending, "status": "ok", "probe_refreshing": False, "count": 0}
    responses = iter([pending, healthy])
    client = FakeCandidate()
    monkeypatch.setattr(client, "request", lambda path: next(responses))
    monkeypatch.setattr(candidate.time, "sleep", lambda _: None)
    assert candidate.wait_for_health(client, "candidate") == healthy

    monkeypatch.setattr(client, "request", lambda path: {**pending, "queued": 1})
    with pytest.raises(ValueError, match="queued writes"):
        candidate.wait_for_health(client, "candidate")

    monkeypatch.setattr(client, "request", lambda path: {**pending, "probe_refreshing": False})
    with pytest.raises(ValueError, match="Fidelis is degraded"):
        candidate.wait_for_health(client, "candidate")

    monkeypatch.setattr(client, "request", lambda path: pending)
    with pytest.raises(ValueError, match="did not settle"):
        candidate.wait_for_health(client, "candidate", timeout=0)


def test_owner_validation_leaves_scoring_and_abstentions_to_upstream(sample, monkeypatch):
    run, corpus_sha, _ = sample
    episodes, questions = validate.check_corpus(run, corpus_sha, None)
    questions["P01"]["category"] = "abstain"
    path = run / "results/judged.jsonl"
    grades = list(validate.read_rows(path))
    for grade in grades:
        grade["why"] = "real judge"
        if grade["qid"] == "P01":
            grade["category"] = "abstain"
            grade["label"] = "missed"
    write_rows(path, grades)
    monkeypatch.setattr(validate, "check_corpus", lambda *args: (episodes, questions))

    evidence = validate.check_bakeoff(run, "fidelis", corpus_sha, "owner-receipt", "0.3.0rc1")
    assert evidence["answerable_reader_grades"] == 7
    assert evidence["abstention_reader_grades"] == 1
    assert evidence["raw_label_counts"] == {"correct": 7, "missed": 1}
    assert "qa_percent" not in evidence


def test_equal_budget_reader_visibility():
    class ReaderCandidate(FakeCandidate):
        def request(self, endpoint, payload):
            if endpoint == "/query" and payload["text"] in candidate.QUESTIONS:
                assert payload["limit"] == 8
                i = candidate.QUESTIONS.index(payload["text"])
                return super().request(endpoint, {"text": candidate.TAILS[i]})
            return super().request(endpoint, payload)

    lengths = []

    def stub(question, text):
        lengths.append(len(text))
        tail = candidate.TAILS[candidate.QUESTIONS.index(question)]
        return tail if tail in text else "unknown"

    result = candidate.check_tail(ReaderCandidate(), "test-version", stub_reader=stub)
    rows = result["reader_visibility"]["rows"]
    assert lengths == [33_000] * 4
    assert [row["span_start"] for row in rows] == [7871, 7836]
    assert all(row["frozen_sha256"] != row["span_sha256"] for row in rows)
    with pytest.raises(ValueError, match="unexpected synthetic stub"):
        candidate.check_tail(ReaderCandidate(), "test-version", stub_reader=lambda *_: "unknown")


def test_span_context_uses_first_match_and_rejects_unverified_text():
    hit = {"text": "abcdefghij", "matched_spans": [
        {"start": 2, "end": 4, "text": "cd"},
        {"start": 7, "end": 9, "text": "hi"},
    ]}
    assert candidate.span_context(hit, 4) == ("bcde", 1)
    hit["matched_spans"][0]["text"] = "hi"
    with pytest.raises(ValueError, match="invalid reader match"):
        candidate.span_context(hit, 4)


def test_reader_comparison_requires_explicit_dry_run(monkeypatch):
    import sys

    monkeypatch.delenv("BAKEOFF_DRY_RUN", raising=False)
    monkeypatch.setattr(sys, "argv", [
        "candidate", "tail-probe", "--compare-reader", "--harness", ".",
        "--candidate-version", "0.3.0rc2", "--url", "http://127.0.0.1:1",
    ])
    with pytest.raises(SystemExit) as exc:
        candidate.main()
    assert exc.value.code == 2
