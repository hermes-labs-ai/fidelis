"""Synthetic tests for data boundaries, graded checkpoints and fair comparison."""

from dataclasses import dataclass
from io import BytesIO
import json
from math import hypot
from types import SimpleNamespace
from urllib.error import HTTPError

import pytest

from bench.frozen_lme import dataset, metrics, run
from bench.frozen_lme.baselines import Baseline, NOMIC_DIGEST
from bench.frozen_lme.contracts import Hit, IndexReport


def source_row():
    return {
        "question_id": "fixture",
        "question_type": "knowledge-update",
        "question_date": "2023/02/01 (Wed) 12:00",
        "question": "Which atlas?",
        "answer": "blue",
        "answer_session_ids": ["answer_opaque"],
        "haystack_session_ids": ["answer_opaque", "source_opaque"],
        "haystack_dates": ["2023/02/01 (Wed) 15:00", "2023/01/30 (Mon) 16:00"],
        "haystack_sessions": [
            [{"role": "user", "content": "The blue atlas", "has_answer": True}],
            [{"role": "assistant", "content": "The old map"}],
        ],
    }


@dataclass
class Usage:
    input_tokens: int = 14
    output_tokens: int = 9


class SyntheticSystem:
    def __init__(self, state):
        assert list(state.iterdir()) == []
        self.state = state
        self.calls = []

    def index(self, sessions):
        self.calls.append(sessions)
        self.sessions = sessions
        return IndexReport(len(sessions))

    def search(self, question, question_date, limit):
        self.calls.append((question, question_date, limit))
        session = self.sessions[-1]
        return [Hit(session.turns[0].content, (session.source_id,), session.date)]

    def close(self):
        self.calls.append("closed")


class SyntheticModels:
    def __init__(self):
        self.calls = []

    def read(self, *args):
        self.calls.append(args)
        return SimpleNamespace(
            answer="blue",
            included_source_ids=("s00001",),
            cited_source_ids=("s00001",),
            packed_hit_count=1,
            evidence_tokens=8,
            clipped=False,
            usage=Usage(),
            input_tokens=14,
            output_tokens=9,
        )

    def grade(self, *args):
        self.calls.append(args)
        return SimpleNamespace(correct=True, input_tokens=14, output_tokens=9, usage=Usage())


def test_ranking_and_reader_payloads_hide_all_label_fields(tmp_path, monkeypatch):
    adapters = []

    def open_system(spec, state):
        system = SyntheticSystem(state)
        adapters.append(system)
        return system

    monkeypatch.setattr(run, "_adapter", open_system)
    original = source_row()
    changed = source_row()
    changed.update(
        question_id="different_abs",
        question_type="temporal-reasoning",
        answer="red",
        answer_session_ids=["distractor"],
        haystack_session_ids=["irrelevant", "distractor"],
    )
    changed["haystack_sessions"][0][0]["has_answer"] = False
    read_payloads, judge_payloads = [], []
    for raw in (original, changed):
        question = dataset.load_item(raw)
        spec = {"adapter": "fidelis", "provenance": "complete"}
        row = run._retrieve(question, "cluster", spec, tmp_path, "published")
        models = SyntheticModels()
        row.update(run._read_answer(row, models))
        run._grade(row, models)
        reader, judge = models.calls
        read_payloads.append(reader)
        judge_payloads.append(judge)
    assert adapters[0].state != adapters[1].state
    assert not any(adapter.state.exists() for adapter in adapters)
    assert adapters[0].calls == adapters[1].calls
    assert read_payloads[0] == read_payloads[1]
    assert judge_payloads[0] != judge_payloads[1]


def test_time_boundary_keeps_published_evidence_in_primary(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "_adapter", lambda spec, state: SyntheticSystem(state))
    question = dataset.load_item(source_row())
    spec = {"adapter": "fidelis", "provenance": "complete"}
    primary = run._retrieve(question, "cluster", spec, tmp_path, "published")
    sensitivity = run._retrieve(question, "cluster", spec, tmp_path, "strict-as-of")
    assert primary["retrieval"]["hit@1"] == 1
    assert primary["unavailable_gold"] is False
    assert sensitivity["retrieval"]["hit@10"] == 0
    assert sensitivity["unavailable_gold"] is True


def test_source_readback_time_is_reported_separately(tmp_path, monkeypatch):
    def open_system(spec, state):
        system = SyntheticSystem(state)
        index = system.index

        def measured_index(sessions):
            report = index(sessions)
            details = {"source_readback_seconds": 0.02} if spec["source"] else {}
            return IndexReport(report.indexed_sessions, details=details)

        system.index = measured_index
        return system

    monkeypatch.setattr(run, "_adapter", open_system)
    question = dataset.load_item(source_row())
    spec = {"adapter": "fidelis", "provenance": "complete"}
    source = run._retrieve(question, "cluster", {**spec, "source": True}, tmp_path, "published")
    control = run._retrieve(question, "cluster", {**spec, "source": False}, tmp_path, "published")
    assert source["seconds"]["source_readback"] == 0.02
    assert metrics.cell([source])["seconds"]["source_readback"] == {
        "n": 1, "p50": 0.02, "p95": 0.02, "total": 0.02,
    }
    assert "source_readback" not in metrics.cell([control])["seconds"]


def test_stages_resume_and_keep_transport_failures_in_denominator(tmp_path, monkeypatch):
    question = dataset.load_item(source_row())
    path = tmp_path / "measurements.jsonl"
    args = SimpleNamespace(corpus="published", output=tmp_path)
    config = {
        "systems": {
            "failed": {"adapter": "fidelis", "provenance": "complete"},
            "good": {"adapter": "fidelis", "provenance": "complete"},
        }
    }
    config["systems"]["failed"]["fail"] = True
    manifest = {"manifest_sha256": "abc"}
    models = SyntheticModels()

    def adapter(spec, state):
        system = SyntheticSystem(state)
        if spec.get("fail"):
            system.index = lambda sessions: IndexReport(
                1, details={"acked": 1}, infrastructure_error="synthetic outage"
            )
        return system

    monkeypatch.setattr(run, "_adapter", adapter)
    monkeypatch.setattr(run, "_model", lambda *_: models)
    pending = [(name, question) for name in config["systems"]]
    with path.open("a+") as handle:
        with pytest.raises(ValueError, match="preceding stages"):
            run._execute_stage(
                "judge",
                pending,
                config,
                manifest,
                args,
                {},
                handle,
                {question.id: "group"},
                tmp_path,
            )
        for stage in run.STAGES:
            records = run._log_rows(path, "abc", list(config["systems"]), [question], "published")
            run._execute_stage(
                stage,
                pending,
                config,
                manifest,
                args,
                records,
                handle,
                {question.id: "group"},
                tmp_path,
            )
    records = run._log_rows(path, "abc", list(config["systems"]), [question], "published")
    ordered = [records[(args.corpus, name, question.id)] for name in config["systems"]]
    summary = metrics.cell(ordered)
    assert summary["qa_accuracy"] == 0.5
    assert summary["errors"] == {"index": 1}
    assert ordered[0]["index_details"] == {"acked": 1}
    assert summary["retrieval"]["hit@1"] == 0.5
    assert summary["all_gold_source_ids_in_packed_items"] == 0.5
    assert len(models.calls) == 2
    assert len(path.read_text().splitlines()) == 6
    args.cohort = "full"
    manifest["config"] = config | {"primary": "good", "comparators": ["failed"]}
    manifest["cohorts"] = {"full": {"published": {}}}
    assert run._report(args, manifest, [question], records)
    result = run._read(tmp_path / "published-full-summary.json")
    assert result["systems"]["failed"]["qa_accuracy"] == 0
    assert not result["comparisons"] and result["comparisons_withheld_for_errors"] == ["failed"]
    with path.open("a") as handle:
        handle.write(path.read_text().splitlines()[0] + "\n")
    with pytest.raises(ValueError, match="out-of-order"):
        run._log_rows(path, "abc", list(config["systems"]), [question], "published")


def test_checkpoint_recovers_only_an_uncommitted_tail(tmp_path, capsys):
    question = dataset.load_item(source_row())
    path = tmp_path / "measurements.jsonl"
    event = run._json_bytes({
        "manifest_sha256": "abc",
        "corpus": "published",
        "system": "good",
        "question_id": question.id,
        "stage": "retrieve",
        "values": {"answer": "café"},
    }) + b"\n"
    tail = b'{"values":{"answer":"caf\xc3'
    path.write_bytes(event + tail)

    def replay(*, recover=False):
        return run._log_rows(
            path, "abc", ["good"], [question], "published", recover_tail=recover
        )[("published", "good", question.id)]

    assert replay()["answer"] == "café"
    assert path.read_bytes() == event + tail
    assert replay(recover=True)["stages"] == ["retrieve"]
    assert path.read_bytes() == event
    assert "Discarded incomplete checkpoint" in capsys.readouterr().err
    path.write_bytes(event + b"{invalid}\n")
    with pytest.raises(ValueError):
        replay(recover=True)
    assert path.read_bytes() == event + b"{invalid}\n"


def test_rejects_missing_adapter_at_configuration(monkeypatch):
    monkeypatch.setattr(run, "find_spec", lambda _: None)
    primary = {"adapter": "mem0", "config": {}, "provenance": "partial"}
    control = {**primary, "adapter": "bm25"}
    with pytest.raises(ValueError, match="mem0 adapter is not installed"):
        run._configuration(
            {
                "primary": "primary",
                "comparators": ["bm25"],
                "systems": {"primary": primary, "bm25": control},
                "reader": {},
                "judge": {},
            }
        )


@pytest.mark.parametrize("change_timing", ["before query", "during query"])
def test_dense_baseline_rejects_model_drift(monkeypatch, change_timing):
    digest = NOMIC_DIGEST
    calls = []

    def request(self, path, body=None):
        nonlocal digest
        if path == "/api/tags":
            return {"models": [{"name": self.model, "digest": digest}]}
        assert path == "/api/embed"
        calls.append(body)
        if change_timing == "during query" and len(calls) == 2:
            digest = "c" * 64
        return {"embeddings": [[1.0, 0.0] for _ in body["input"]]}

    monkeypatch.setattr(Baseline, "_request", request)
    adapter = Baseline("dense", {})
    question = dataset.load_item(source_row())
    adapter.index(question.sessions)
    if change_timing == "before query":
        digest = "c" * 64
    with pytest.raises(ValueError, match="model differs from the frozen identity"):
        adapter.search(question.question, question.date, 2)
    assert len(calls) == (2 if change_timing == "during query" else 1)


@pytest.mark.parametrize("overflow", [
    "the input length exceeds the context length",
    "input length exceeds maximum context length",
])
def test_dense_baseline_keeps_one_vector_per_chunk_after_context_overflow(monkeypatch, overflow):
    calls = []
    vectors = {"left!": [1.0, 0.0], "right!": [0.0, 1.0], "first": [0.0, 1.0], "last": [1.0, 0.0]}

    def request(self, path, body=None):
        if path == "/api/tags":
            return {"models": [{"name": self.model, "digest": NOMIC_DIGEST}]}
        assert path == "/api/embed" and body["truncate"] is False
        block = body["input"]
        calls.append(block)
        if "left!right!" in block:
            message = json.dumps({"error": overflow}).encode()
            raise HTTPError(self.origin + path, 400, "Bad Request", {}, BytesIO(message))
        return {"embeddings": [vectors[text] for text in block]}

    monkeypatch.setattr(Baseline, "_request", request)
    result = Baseline("dense", {})._embed(["first", "left!right!", "last"])
    assert result[0].tolist() == [0, 1] and result[2].tolist() == [1, 0]
    assert result[1].tolist() == pytest.approx([5 / hypot(5, 6), 6 / hypot(5, 6)])
    assert calls[0] == ["first", "left!right!", "last"]
    assert calls[-1] == ["last"]


def test_dense_baseline_does_not_retry_unrelated_bad_requests(monkeypatch):
    calls = []

    def request(self, path, body=None):
        if path == "/api/tags":
            return {"models": [{"name": self.model, "digest": NOMIC_DIGEST}]}
        calls.append(body["input"])
        raise HTTPError(self.origin + path, 400, "Bad Request", {}, BytesIO(b'{"error":"invalid input type"}'))

    monkeypatch.setattr(Baseline, "_request", request)
    with pytest.raises(HTTPError, match="Bad Request"):
        Baseline("dense", {})._embed(["left", "right"])
    assert calls == [["left", "right"]]


def test_preflight_exercises_each_arm_in_disposable_state(tmp_path, monkeypatch):
    from bench.frozen_lme import judge, reader

    model = SimpleNamespace(verify=lambda: None)
    monkeypatch.setattr(reader, "Reader", lambda _: model)
    monkeypatch.setattr(judge, "Judge", lambda _: model)
    states = []

    def adapter(spec, state):
        states.append(state)
        if spec["adapter"] == "fidelis":
            system = SyntheticSystem(state)
            index = system.index

            def report(sessions):
                index(sessions)
                return IndexReport(1, details={"fidelis": {"python": "3.12.13"}})

            system.index = report
            return system
        return SyntheticSystem(state)

    monkeypatch.setattr(run, "_adapter", adapter)
    systems = {
        name: {"adapter": name, "config": {}} for name in ("fidelis", "bm25", "no-memory")
    }
    run._preflight({"systems": systems, "reader": {}, "judge": {}}, tmp_path)
    assert systems["fidelis"]["config"]["runtime_identity"] == {"python": "3.12.13"}
    assert systems["bm25"]["config"] == {}
    assert len(set(states)) == 2
    assert not any(state.exists() for state in states)


@pytest.mark.parametrize(
    "hit",
    [Hit("A different atlas", ("probe",)), Hit("The violet atlas", ("unexpected",))],
)
def test_preflight_requires_expected_evidence_and_provenance(tmp_path, monkeypatch, hit):
    from bench.frozen_lme import judge, reader

    model = SimpleNamespace(verify=lambda: None)
    monkeypatch.setattr(reader, "Reader", lambda _: model)
    monkeypatch.setattr(judge, "Judge", lambda _: model)
    adapter = SimpleNamespace(
        index=lambda _: IndexReport(1),
        search=lambda *_: [hit],
        close=lambda: None,
    )
    monkeypatch.setattr(run, "_adapter", lambda *_: adapter)
    config = {"systems": {"bm25": {"adapter": "bm25", "config": {}}}, "reader": {}, "judge": {}}
    with pytest.raises(ValueError, match="did not return the indexed evidence"):
        run._preflight(config, tmp_path)


@pytest.mark.parametrize("collapse_origins", [True, False])
def test_source_preflight_requires_two_verified_origins_of_the_same_text(
    tmp_path, monkeypatch, collapse_origins,
):
    from bench.frozen_lme import judge, reader

    model = SimpleNamespace(verify=lambda: None)
    monkeypatch.setattr(reader, "Reader", lambda _: model)
    monkeypatch.setattr(judge, "Judge", lambda _: model)

    def open_system(spec, state):
        system = SyntheticSystem(state)
        index = system.index

        def source_index(sessions):
            assert len(sessions) == 2
            assert sessions[0].source_id != sessions[1].source_id
            assert sessions[0].turns == sessions[1].turns
            index(sessions)
            return IndexReport(
                1 if collapse_origins else 2,
                ("probe-second-origin",) if collapse_origins else (),
                {
                    "fidelis": {"python": "3.12.13"},
                    "shared_texts_across_verified_sources": 0 if collapse_origins else 1,
                },
            )

        system.index = source_index
        return system

    monkeypatch.setattr(run, "_adapter", open_system)
    source = {"adapter": "fidelis", "config": {"source_mode": "declared-session"}}
    config = {"systems": {"source": source}, "reader": {}, "judge": {}}
    if collapse_origins:
        with pytest.raises(ValueError, match="did not retain both declared sources"):
            run._preflight(config, tmp_path)
    else:
        run._preflight(config, tmp_path)
        assert source["config"]["runtime_identity"] == {"python": "3.12.13"}


def test_cluster_sign_flip_and_provenance_metrics():
    hits = [Hit("evidence", ("gold-a", "gold-b")), Hit("duplicate", ("gold-a",))]
    result = metrics.retrieval(hits, frozenset({"gold-a", "gold-b"}))
    assert result["all@1"] == 1
    assert result["session_ndcg@10_diagnostic"] == 1
    left = {str(i): {"correct": True, "cluster": "same"} for i in range(4)}
    right = {key: {**value, "correct": False} for key, value in left.items()}
    comparison = metrics.paired(left, right)
    assert comparison["clusters"] == 1
    assert comparison["p_exact"] == 1
    assert comparison["ci95_paired_cluster_bootstrap"] == [1, 1]
