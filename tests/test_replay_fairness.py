"""One note that fails never holds up the others, and an outage never uses up retries."""
from __future__ import annotations

import json
import math
import os
from types import SimpleNamespace

import httpx
import pytest
from ollama import ResponseError

from fidelis import budget, degrade
from fidelis.diagnostics import temporary_failure
from tests.test_store_budget import Store


class Runner:
    """An embedder that a bad note can break, as a crashing model runner does."""

    def __init__(self):
        self.poison = self.rejected = None
        self.stays_down = 0  # Further calls that fail after the bad note.
        self.down = self.only_ok = False
        self._broken = 0
        self.calls = []

    def embed(self, text, *args, **kwargs):
        self.calls.append(text)
        if self.down or (self.only_ok and text != "ok"):
            raise ResponseError("the runner is busy", 503)
        if self.rejected and self.rejected in text:
            raise ResponseError("this input is not valid", 400)
        if self.poison and self.poison in text:
            self._broken = self.stays_down
            raise ResponseError("the runner stopped", 500)
        if self._broken:
            self._broken -= 1
            raise ResponseError("the runner is starting", 503)
        return [1.0, 0.0, 0.0]


@pytest.fixture(params=["plain", "budgeted"])
def memory(request, tmp_path, monkeypatch):
    monkeypatch.setenv("FIDELIS_QUEUE_DIR", str(tmp_path / "queue"))
    monkeypatch.setattr(degrade, "_temporal_index", None)
    monkeypatch.setattr(degrade, "_last_saved", 0.0)
    degrade.random.seed(1)
    result = SimpleNamespace(embedding_model=Runner(), vector_store=Store(), add=lambda *a, **k: {"results": []})
    if request.param == "budgeted":
        budget.configure(result, {"store_path": str(tmp_path / "store"), "max_records": 1000}, degrade._queue_dir())
    return result


def _queue(memory, *texts):
    memory.embedding_model.down = True
    ids = [degrade.safe_add(memory, text, "agent", kind="store")["id"] for text in texts]
    memory.embedding_model.down = False
    # Budgeted file names carry a random part. Give each note a clear age.
    for age, record_id in enumerate(ids):
        path = next(p for p in degrade._queue_dir().glob("*.json") if json.loads(p.read_text())["id"] == record_id)
        path = path.rename(path.with_name(f"{1000 + age}-{record_id}.json"))
        os.utime(path, (100 + age, 100 + age))  # A file's time is when its note was last tried.
    memory.embedding_model.calls.clear()
    return ids


def _attempts():
    return {json.loads(p.read_text())["text"]: json.loads(p.read_text())["attempts"]
            for p in degrade._queue_dir().glob("*.json")}


def _sweep(memory):
    return degrade.replay_queue(memory, "agent")


def _background_sweep(memory):
    return degrade.replay_queue(memory, "agent", due_only=True)


def test_later_notes_are_saved_in_the_same_sweep(memory):
    _, second, third = _queue(memory, "poison note", "second note", "third note")
    memory.embedding_model.poison, memory.embedding_model.stays_down = "poison", 1
    assert _sweep(memory)["replayed"] == 1 and third in memory.vector_store.rows
    # The second note failed only because of the first. Soon it comes before it.
    for _ in range(10):
        _sweep(memory)
    assert second in memory.vector_store.rows


def test_a_long_run_of_bad_notes_does_not_starve_a_good_one(memory):
    good = _queue(memory, *(f"poison {n}" for n in range(25)), "good note")[-1]
    memory.embedding_model.poison = "poison"
    for _ in range(4):
        _sweep(memory)
    assert good in memory.vector_store.rows


def test_notes_get_ahead_of_one_that_stops_the_runner_for_long(memory):
    """The runner stays down longer than a sweep waits, and is back before the next sweep."""
    ids = _queue(memory, "poison one", "good one", "good two", "poison two", "good three")
    model = memory.embedding_model
    model.poison, model.stays_down = "poison", 1000
    for _ in range(40):
        _sweep(memory)
        model._broken = 0
    assert {ids[1], ids[2], ids[4]} <= set(memory.vector_store.rows)
    assert degrade.dead_count() == 0


@pytest.fixture
def clock(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(degrade.time, "time", lambda: now[0])
    return now


def _run(memory, clock, sweeps):
    """Background sweeps ten seconds apart, as in the service."""
    for _ in range(sweeps):
        _background_sweep(memory)
        memory.embedding_model._broken = 0
        clock[0] += 10


def test_a_real_note_is_tried_even_if_the_short_check_fails(memory, clock):
    """Everything can be embedded again, except the text of the check."""
    kept, = _queue(memory, "waiting note")
    model, embed = memory.embedding_model, memory.embedding_model.embed
    model.down = True
    _run(memory, clock, 4)
    model.down = False

    def all_but_ok(text, *args, **kwargs):
        if text == "ok":
            raise ResponseError("the runner is busy", 503)
        return embed(text)

    model.embed = all_but_ok
    _run(memory, clock, 4)
    assert kept in memory.vector_store.rows


@pytest.mark.parametrize("failing", [9, 300])
def test_a_recovered_note_gets_its_turn_in_a_known_number_of_sweeps(memory, clock, failing):
    """Each sweep takes the ten notes that were tried longest ago."""
    recovered, *_ = _queue(memory, "recovered note", *(f"poison {n}" for n in range(failing)))
    model = memory.embedding_model
    model.poison, model.stays_down = "recovered", 1000
    _run(memory, clock, 8)  # It stops the runner again and again.
    assert recovered not in memory.vector_store.rows
    model.poison = "poison"
    model.stays_down = 0
    clock[0] += 30
    _run(memory, clock, math.ceil((failing + 1) / degrade.FAILURES_PER_SWEEP))
    assert recovered in memory.vector_store.rows


def test_every_note_gets_a_turn_with_a_working_runner(memory, clock):
    """Many notes stop the runner for the rest of the sweep. None of them can block a good one."""
    texts = [f"poison {n}" for n in range(12)]
    texts.insert(5, "good note")
    good = _queue(memory, *texts)[5]
    memory.embedding_model.poison, memory.embedding_model.stays_down = "poison", 1000
    for _ in range(200):
        clock[0] += 30
        _run(memory, clock, 1)
    assert good in memory.vector_store.rows


def test_a_failing_note_rests_and_its_turn_survives_a_restart(memory, clock):
    _queue(memory, "poison note")
    memory.embedding_model.poison = "poison"
    _run(memory, clock, 7)
    assert memory.embedding_model.calls.count("poison note") == 2  # At once and a minute later.
    assert degrade.failing_notes() == []  # Nothing else was saved, so nothing shows that others can be.
    path, = degrade._queue_dir().glob("*.json")
    assert path.stat().st_mtime == pytest.approx(clock[0] - 10)
    # Someone who asks for a replay gets one at once.
    memory.embedding_model.poison = None
    assert _background_sweep(memory)["replayed"] == 0
    assert _sweep(memory)["replayed"] == 1


def test_retries_are_spread_over_minutes(memory, clock):
    """A short fault of the store must not use up all retries, also when new notes arrive."""
    model = memory.embedding_model
    model.rejected = "rejected"
    _queue(memory, "rejected note")
    began = clock[0]
    for _ in range(300):
        _run(memory, clock, 1)
        if degrade.dead_count():
            break
        model.down = True
        degrade.safe_add(memory, f"new note {clock[0]}", "agent", kind="store")
        model.down = False
    assert degrade.dead_count() == 1 and clock[0] - began > 900


@pytest.mark.parametrize("gap", [0, 4])
def test_a_queued_correction_waits_for_its_queued_target(memory, monkeypatch, gap):
    """The correction must not be tried before its target, nor be rejected while it waits."""
    monkeypatch.setenv("COGITO_TEMPORAL_V1", "1")
    model, store = memory.embedding_model, memory.vector_store
    target, *_ = _queue(memory, "old fact", *(f"other {n}" for n in range(gap)))
    model.down = True
    store_get = store.get

    def unavailable(*args, **kwargs):
        raise OSError("the store is not available")

    monkeypatch.setattr(store, "get", unavailable)
    queued = degrade.safe_add(memory, "new fact", "agent", kind="store", metadata={"supersedes": [target]})
    assert queued["status"] == "queued"
    monkeypatch.setattr(store, "get", store_get)
    for _ in range(2):  # Ollama lists its models but cannot embed.
        assert _sweep(memory)["dead_lettered"] == 0
    model.down = False
    model.poison = "old fact"
    assert _sweep(memory)["dead_lettered"] == 0
    assert queued["id"] not in store.rows and degrade.queued_count() >= 2
    model.poison = None
    for _ in range(3):
        _sweep(memory)
    assert {target, queued["id"]} <= set(store.rows) and degrade.queued_count() == 0


def test_two_bad_notes_are_named_while_new_ones_are_saved(memory):
    ids = _queue(memory, "poison one", "poison two")
    memory.embedding_model.poison = "poison"
    for number in range(3):
        assert degrade.safe_add(memory, f"live note {number}", "agent", kind="store")["status"] == "stored"
        _sweep(memory)
    assert sorted(degrade.failing_notes()) == sorted(ids)


def test_an_outage_names_no_note(memory):
    _queue(memory, "first note", "second note")
    memory.embedding_model.down = True
    for _ in range(4):
        _sweep(memory)
    assert degrade.failing_notes() == []
    memory.embedding_model.down = False
    assert _sweep(memory)["replayed"] == 2


def test_server_errors_never_use_up_retries(memory):
    """Every real note gets a 503 while a short check still succeeds."""
    _queue(memory, "first note", "second note")
    memory.embedding_model.only_ok = True
    for _ in range(degrade.MAX_ATTEMPTS + 2):
        result = _sweep(memory)
        assert (result["status"], result["remaining"], result["dead_lettered"]) == ("waiting", 2, 0)
    assert _attempts() == {"first note": 0, "second note": 0}
    memory.embedding_model.only_ok = False
    assert _sweep(memory)["replayed"] == 2


def test_a_rejected_note_uses_its_own_retries_only_while_embedding_works(memory):
    _queue(memory, "rejected note")
    memory.embedding_model.rejected = "rejected"
    _sweep(memory)
    assert _attempts() == {"rejected note": 1}
    for _ in range(degrade.MAX_ATTEMPTS - 1):
        result = _sweep(memory)
    assert result["dead_lettered"] == 1 and degrade.dead_count() == 1


def test_a_note_that_keeps_failing_alone_is_named(memory):
    bad, _ = _queue(memory, "poison note", "good note")
    memory.embedding_model.poison = "poison"
    assert degrade.failing_notes() == []
    for _ in range(3):
        _sweep(memory)
    assert degrade.failing_notes() == [bad]
    assert degrade.dead_count() == 0
    memory.embedding_model.poison = None
    _sweep(memory)
    assert degrade.failing_notes() == []


def test_a_total_outage_costs_a_few_calls_not_one_per_note(memory):
    _queue(memory, *(f"note {n}" for n in range(60)))
    memory.embedding_model.down = True
    assert _sweep(memory)["status"] == "waiting"
    assert len(memory.embedding_model.calls) <= 20
    assert set(_attempts().values()) == {0}


@pytest.mark.parametrize(("error", "temporary"), [
    (ResponseError("busy", 503), True), (ResponseError("crash", 500), True),
    (ResponseError("slow down", 429), True), (ResponseError("bad input", 400), False),
    (ConnectionError("refused"), True), (TimeoutError(), True), (httpx.ReadTimeout("slow"), True),
    (RuntimeError("store write failed"), False), (ValueError("bad vector"), False),
])
def test_which_failures_are_temporary(error, temporary):
    assert temporary_failure(error) is temporary
    wrapped = RuntimeError("embedding failed")
    wrapped.__cause__ = error
    assert temporary_failure(wrapped) is temporary


def test_an_outage_right_after_a_save_names_no_note(memory):
    assert degrade.safe_add(memory, "saved note", "agent", kind="store")["status"] == "stored"
    _queue(memory, "first note", "second note")
    memory.embedding_model.down = True
    for _ in range(4):
        assert _sweep(memory)["status"] == "waiting"
    assert degrade.failing_notes() == []


def test_one_failing_note_is_not_called_an_outage(memory):
    _queue(memory, "poison note")
    memory.embedding_model.poison = "poison"
    assert "status" not in _sweep(memory)


def test_an_outage_that_starts_during_a_sweep_is_reported(memory, monkeypatch):
    _queue(memory, "first note", "second note")
    model, embed = memory.embedding_model, memory.embedding_model.embed

    def then_down(text, *args, **kwargs):
        vector = embed(text)
        model.down = True
        return vector

    monkeypatch.setattr(model, "embed", then_down)
    result = _sweep(memory)
    assert (result["replayed"], result["remaining"], result["status"]) == (1, 1, "waiting")


def test_a_free_failure_does_not_set_a_restored_note_aside_again(memory, clock):
    """A note moved back from the `dead` folder still carries its used retries."""
    _queue(memory, "restored note")
    path, = degrade._queue_dir().glob("*.json")
    path.write_text(json.dumps({**json.loads(path.read_text()), "attempts": degrade.MAX_ATTEMPTS}))
    memory.embedding_model.down = True
    assert _sweep(memory)["dead_lettered"] == 0 and path.exists()
    memory.embedding_model.down = False
    assert _sweep(memory)["replayed"] == 1


@pytest.mark.parametrize("hold", [False, True])
def test_the_notes_of_another_store_keep_their_turn(memory, clock, monkeypatch, hold):
    if getattr(memory, "_fidelis_budget", None) is None:
        pytest.skip("only a managed store shares its queue")
    _queue(memory, "note of another store")
    path, = degrade._queue_dir().glob("*.json")
    path.write_text(json.dumps({**json.loads(path.read_text()), "_budget_owner": "another store"}))
    os.utime(path, (100, 100))
    if hold:
        def held(store):
            raise degrade.BudgetHeld("synthetic")
        monkeypatch.setattr(memory._fidelis_budget, "retained", held)
    _background_sweep(memory)
    assert path.stat().st_mtime == 100


def test_held_notes_count_toward_the_limit_of_a_sweep(memory, clock, monkeypatch):
    if getattr(memory, "_fidelis_budget", None) is None:
        pytest.skip("only a managed store has limits")
    _queue(memory, *(f"held note {n}" for n in range(25)))
    tried = []

    def held(memory, budget, qfile, stats):
        tried.append(qfile)
        raise degrade.BudgetHeld("synthetic")

    monkeypatch.setattr(degrade, "_replay_one_budgeted", held)
    for expected in (10, 20, 25):
        _background_sweep(memory)
        assert len(set(tried)) == len(tried) == expected


@pytest.mark.parametrize("content", ["[]", '"text"', "3"])
def test_a_damaged_file_leaves_the_queue(memory, clock, content):
    good, = _queue(memory, "good note")
    (degrade._queue_dir() / "1-damaged.json").write_text(content)
    assert _sweep(memory)["dead_lettered"] == 1
    assert good in memory.vector_store.rows and degrade.queued_count() == 0


def test_a_failure_that_cannot_be_written_down_does_not_block_the_others(memory, clock, monkeypatch):
    ids = _queue(memory, *(f"poison {n}" for n in range(12)), "good note")
    memory.embedding_model.poison = "poison"

    def cannot_write(*args, **kwargs):
        raise PermissionError("synthetic")

    monkeypatch.setattr(degrade, "_count_failure", cannot_write)
    for _ in range(2):
        _background_sweep(memory)
    assert ids[-1] in memory.vector_store.rows


def test_a_note_that_keeps_failing_alone_is_tried_less_often(memory, clock):
    """Such a note can stop Ollama each time. An outage does not lengthen the pause."""
    _queue(memory, "poison note")
    memory.embedding_model.poison = "poison"
    _run(memory, clock, 360)  # One hour.
    assert 8 <= memory.embedding_model.calls.count("poison note") <= 12
    memory.embedding_model.calls.clear()
    memory.embedding_model.poison = None
    _run(memory, clock, 49)
    assert degrade.queued_count() == 0


def test_a_target_saved_by_another_sweep_does_not_reject_its_correction(memory, clock, monkeypatch):
    target, = _queue(memory, "old fact")
    fixed = degrade.queue_write("new fact", "agent", kind="store", metadata={
        "supersedes": [target], "_pending_supersedes_check": [target]}, record_id="correction",
        budget=getattr(memory, "_fidelis_budget", None), store=memory.vector_store)
    assert fixed
    path = next(path for path in degrade._queue_dir().glob("*.json") if "correction" in path.name)
    exist = degrade._supersedes_targets_exist

    def saved_just_after(*args, **kwargs):
        answer = exist(*args, **kwargs)
        for other in degrade._queue_dir().glob(f"*{target}.json"):
            other.unlink()  # The other sweep has saved the target.
        return answer

    monkeypatch.setattr(degrade, "_supersedes_targets_exist", saved_just_after)
    os.utime(path, (1, 1))
    assert _sweep(memory)["dead_lettered"] == 0


def test_a_working_check_does_not_show_that_other_notes_can_be_saved(memory):
    """Only the short check can be embedded. Every ordinary note fails."""
    assert degrade.safe_add(memory, "saved before", "agent", kind="store")["status"] == "stored"
    _queue(memory, "note one", "note two", "note three")
    memory.embedding_model.poison = "note"
    for _ in range(4):
        _sweep(memory)
    assert degrade.failing_notes() == []
