"""Notes written while Ollama fails are kept, retried and counted in health."""
from __future__ import annotations

import json
import time

from tests.isolated_service import isolated_service, tool_text

NOTE = "The kestrel gateway signs manifests with a cobalt key."


def _wait(check, seconds=45):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        value = check()
        if value:
            return value
        time.sleep(0.2)
    raise AssertionError("condition was not reached")


def _health(service):
    code, body = service.get("/health")
    assert code == 200
    return body


def _queued(service):
    return list(service.queue.glob("*.json"))


def test_an_embedding_outage_does_not_use_up_retries(tmp_path):
    """Ollama can list its models while every embedding call fails."""
    with isolated_service(tmp_path) as (service, ollama):
        assert service.post("/store", {"text": "Warm the store first."})[0] == 200
        ollama.refuse = lambda texts: True
        assert service.post("/store", {"text": NOTE})[1]["status"] == "queued"
        assert service.post("/store", {"text": NOTE + " Second."})[1]["status"] == "queued"
        for _ in range(8):
            code, reply = service.get("/replay")
            assert (code, reply["reason"], reply["remaining"]) == (503, "embedding_unavailable", 2)
            assert "kept" in reply["error"]
        assert [json.loads(path.read_text())["attempts"] for path in _queued(service)] == [0, 0]
        assert not list(service.queue.glob("dead/*.json"))
        ollama.refuse = None
        code, reply = service.get("/replay")
        assert (code, reply["replayed"], reply["remaining"]) == (200, 2, 0)


def test_a_note_that_cannot_be_saved_is_named_in_health(tmp_path):
    """One note that is always rejected still leaves the queue, and health says so in words."""
    with isolated_service(tmp_path) as (service, ollama):
        assert service.post("/store", {"text": "Warm the store first."})[0] == 200
        assert _health(service)["dead_letter"] == 0
        assert "dead_letter_note" not in _health(service)
        ollama.refuse = lambda texts: 400 if any("cobalt" in text for text in texts) else False
        assert service.post("/store", {"text": NOTE})[1]["status"] == "queued"
        assert service.post("/store", {"text": "An ordinary note."})[1]["status"] == "stored"
        for _ in range(5):
            assert service.get("/replay")[0] == 200
        assert not _queued(service)
        health = _health(service)
        assert health["dead_letter"] == 1 and health["status"] == "degraded"
        expected = "1 accepted note could not be saved completely and is no longer retried"
        assert expected in health["dead_letter_note"]
        assert "cobalt" not in health["dead_letter_note"]
        shown = service.cli("health")
        assert expected in shown.stdout and shown.returncode == 1
        assert expected in tool_text(service.mcp(("fidelis_health", {}))[0])
        doctor = service.cli("doctor")
        assert expected in doctor.stderr and doctor.returncode == 1 and "is ready" not in doctor.stdout


def test_waiting_and_unsaved_notes_make_health_degraded(tmp_path):
    with isolated_service(tmp_path) as (service, ollama):
        assert service.post("/store", {"text": "Warm the store first."})[0] == 200
        ollama.refuse = lambda texts: any("cobalt" in text for text in texts)
        assert service.post("/store", {"text": NOTE})[1]["status"] == "queued"
        health = _health(service)
        assert health["status"] == "degraded" and health["queued"] == 1
        assert "1 accepted note is waiting to be saved" in " ".join(health["problems"])
        for command in ("health", "doctor"):
            shown = service.cli(command)
            assert shown.returncode == 1
            assert "1 accepted note is waiting" in shown.stdout + shown.stderr
            assert "is ready" not in shown.stdout


def test_notes_are_saved_soon_after_embedding_returns(tmp_path):
    """The sweep that met the outage must not postpone the next one by a minute."""
    with isolated_service(tmp_path) as (service, ollama):
        assert service.post("/store", {"text": "Warm the store first."})[0] == 200
        ollama.refuse = lambda texts: True
        assert service.post("/store", {"text": NOTE})[1]["status"] == "queued"
        ollama.refuse = None
        _wait(lambda: not _queued(service))


def test_a_new_note_does_not_wait_for_a_failing_one(tmp_path):
    with isolated_service(tmp_path) as (service, ollama):
        assert service.post("/store", {"text": "Warm the store first."})[0] == 200
        ollama.refuse = lambda texts: any("cobalt" in text for text in texts)
        assert service.post("/store", {"text": NOTE})[1]["status"] == "queued"
        for _ in range(2):
            assert service.get("/replay")[1]["remaining"] == 1
        ollama.refuse = lambda texts: True
        assert service.post("/store", {"text": "An ordinary note."})[1]["status"] == "queued"
        ollama.refuse = lambda texts: any("cobalt" in text for text in texts)
        _wait(lambda: len(_queued(service)) == 1)
        problems = " ".join(_health(service)["problems"])
        assert "keeps failing" in problems and "cobalt" not in problems


def test_an_unsaved_note_does_not_stop_a_directory_import(monkeypatch):
    import io

    from fidelis import watch_cmd

    health = {"status": "degraded", "queued": 0, "store_loaded": True, "write_available": True,
              "problems": ["1 accepted note could not be saved completely"]}
    monkeypatch.setattr(watch_cmd.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(json.dumps(health).encode()))
    assert watch_cmd._server_pressure() == (False, 0)
    health["search_error"] = "Ollama is unreachable"
    assert watch_cmd._server_pressure() == (True, 0)


def test_a_store_that_cannot_open_is_named_and_pauses_an_import(tmp_path, monkeypatch):
    import io
    from pathlib import Path

    from fidelis import watch_cmd

    with isolated_service(tmp_path, start=False) as (service, _):
        store = Path(service.env["COGITO_STORE_PATH"])
        store.mkdir(parents=True, exist_ok=True)
        (store / "chroma.sqlite3").write_bytes(b"this is not a database" * 100)
        service.start()
        service.post("/query", {"text": NOTE})
        health = _health(service)
        assert health["status"] == "degraded" and "store could not be opened" in " ".join(health["problems"])
    monkeypatch.setattr(watch_cmd.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(json.dumps(health).encode()))
    assert watch_cmd._server_pressure()[0] is True


def test_doctor_waits_for_a_check_in_progress(monkeypatch):
    from fidelis import diagnostics

    base = {"version": diagnostics.__version__, "count": 5, "store_loaded": True}
    replies = [
        {**base, "status": "degraded", "probe_refreshing": True, "problems": ["Ollama is unreachable"]},
        {**base, "status": "ok", "problems": []},
    ]
    monkeypatch.setattr(diagnostics, "local_json", lambda url: replies.pop(0))
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    assert "is ready" in diagnostics._check_server("http://127.0.0.1:29471", 29471)


def test_a_dead_letter_folder_that_cannot_be_read_is_a_problem(tmp_path):
    with isolated_service(tmp_path) as (service, _):
        assert service.post("/store", {"text": NOTE})[0] == 200
        dead = service.queue / "dead"
        dead.mkdir(parents=True)
        dead.chmod(0)
        try:
            health = _health(service)
            assert health["status"] == "degraded" and health["dead_letter"] is None
            assert "could not be saved" in " ".join(health["problems"])
            for command in ("health", "doctor"):
                result = service.cli(command)
                assert result.returncode == 1 and "cannot be read" in result.stdout + result.stderr
        finally:
            dead.chmod(0o700)
        assert _health(service)["status"] == "ok"


def test_a_waiting_note_is_tried_even_if_only_the_short_check_fails(tmp_path):
    with isolated_service(tmp_path) as (service, ollama):
        assert service.post("/store", {"text": "Warm the store first."})[0] == 200
        ollama.refuse = lambda texts: True
        assert service.post("/store", {"text": NOTE})[1]["status"] == "queued"
        time.sleep(20)  # The service has noticed the outage.
        ollama.refuse = lambda texts: texts == ["ok"]
        _wait(lambda: not _queued(service))


def test_dead_letters_that_can_be_listed_but_not_read_are_a_problem(tmp_path):
    with isolated_service(tmp_path) as (service, _):
        assert service.post("/store", {"text": NOTE})[0] == 200
        dead = service.queue / "dead"
        dead.mkdir(parents=True)
        (dead / "1-note.json").write_text("{}")
        dead.chmod(0o400)
        try:
            health = _health(service)
            assert health["status"] == "degraded" and health["dead_letter"] is None
            for command in ("health", "doctor"):
                result = service.cli(command)
                assert result.returncode == 1 and "cannot be read" in result.stdout + result.stderr
        finally:
            dead.chmod(0o700)
        assert _health(service)["dead_letter"] == 1


def test_health_does_not_claim_that_other_notes_can_be_saved(tmp_path):
    with isolated_service(tmp_path) as (service, ollama):
        assert service.post("/store", {"text": "Warm the store first."})[0] == 200
        ollama.refuse = lambda texts: texts != ["ok"] and "health canary" not in " ".join(texts)
        for number in range(3):
            assert service.post("/store", {"text": f"{NOTE} {number}"})[1]["status"] == "queued"
        for _ in range(2):
            service.get("/replay")
        problems = " ".join(_health(service)["problems"])
        assert "3 accepted notes are waiting" in problems and "keep failing" not in problems
