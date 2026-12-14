"""Exercise the importer's HTTP response handling without touching a live store."""

import io
import json
import sys

import pytest

from fidelis import cli, seed


@pytest.fixture
def batch(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    file = tmp_path / "notes.md"
    file.write_text("An isolated batch")
    monkeypatch.setattr(seed, "_check_server", lambda url: 0)
    monkeypatch.setattr(seed, "_chunks_from_file", lambda path: ["First item", "Second item"])
    replies, sent = [], []

    def respond(request, timeout):
        sent.append(json.loads(request.data)["text"])
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return io.BytesIO(json.dumps(reply).encode())

    monkeypatch.setattr(seed.urllib.request, "urlopen", respond)
    return file, replies, sent


@pytest.mark.parametrize("mode", ["verbatim", "curated", "add"])
def test_retry_only_unconfirmed_items(batch, monkeypatch, mode):
    file, replies, sent = batch
    if mode == "curated":
        monkeypatch.setattr(seed, "_resolve_curation_endpoint", lambda cfg: ("test", "", "local"))
        monkeypatch.setattr(seed, "_curate", lambda text, *args: [text])
    replies.extend([{"status": "queued", "id": "pending"}, TimeoutError()])
    args = {"sources": [file], "base_url": "http://127.0.0.1:1", "use_add": mode == "add"}
    first = seed.seed(**args)
    assert first["facts_written"] == 0
    assert first["queued"] == first["errors"] == 1
    replies.append({"status": "stored", "id": "second", "count": 1, "memories": ["Second item"]})
    retry = seed.seed(**args)
    assert retry["errors"] == 0 and retry["facts_written"] == 1
    assert seed.seed(**args)["files_skipped"] == 1
    assert sent == ["First item", "Second item", "Second item"]


@pytest.mark.parametrize("bad", [{"id": "x"}, {"status": "queued"}, {"status": "rejected"}, {}])
def test_unconfirmed_reply_is_retryable_and_duplicate_is_not_new(batch, bad):
    file, replies, sent = batch
    replies.extend([{"status": "duplicate", "id": "old"}, bad])
    stats = seed.seed([file], "http://127.0.0.1:1")
    assert stats["facts_written"] == 0 and stats["duplicates"] == stats["errors"] == 1
    replies.append({"status": "stored", "id": "new"})
    assert seed.seed([file], "http://127.0.0.1:1")["facts_written"] == 1
    assert sent == ["First item", "Second item", "Second item"]


@pytest.mark.parametrize(("second", "code"), [({"status": "queued", "id": "q"}, 2), ({}, 1)])
def test_cli_signals_deferred_or_failed_writes(batch, monkeypatch, second, code):
    file, replies, _ = batch
    replies.extend([{"status": "stored", "id": "ok"}, second])
    monkeypatch.setattr(sys, "argv", ["fidelis", "seed", str(file)])
    monkeypatch.setattr(seed, "_resolve_curation_endpoint", lambda cfg: ("", "", ""))
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == code


def test_curator_failure_leaves_file_retryable(batch, monkeypatch):
    file, replies, sent = batch
    monkeypatch.setattr(seed, "_chunks_from_file", lambda path: ["First item"])
    monkeypatch.setattr(seed, "_resolve_curation_endpoint", lambda cfg: ("http://127.0.0.1:1", "", "local"))
    responses = iter([b"{}", b'{"choices":[{"message":{"content":"[]"}}]}'])
    monkeypatch.setattr(seed.urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(next(responses)))
    assert seed.seed([file], "http://127.0.0.1:1")["errors"] == 1
    assert seed.seed([file], "http://127.0.0.1:1")["errors"] == 0
    assert seed.seed([file], "http://127.0.0.1:1")["files_skipped"] == 1


def test_destination_and_legacy_handoff(batch):
    file, replies, sent = batch
    seed._write_checkpoint(seed._state_path(), {str(file): seed._file_hash(file)})
    seed._write_checkpoint(seed._chunk_state_path(), [seed._hash_text("First item")])
    a, b = "http://127.0.0.1:1010", "http://127.0.0.1:2020"
    assert seed.seed([file], a)["errors"] == 1
    assert not sent
    replies.extend({"status": "stored", "id": str(i)} for i in range(4))
    for url in (a, b):
        assert seed.seed([file], url, force=True)["errors"] == 1
        assert seed.seed([file], url, resend_legacy=True)["facts_written"] == 2
        assert seed.seed([file], url, force=True)["facts_written"] == 0
        assert seed.seed([file], url)["files_skipped"] == 1
    assert sent == ["First item", "Second item"] * 2


def test_overlapping_imports_share_acknowledgements(batch, monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    file, _, sent = batch
    entered, waiting = threading.Event(), threading.Event()

    def ready(url):
        if entered.is_set():
            waiting.set()
        return 0

    def write(url, text, *, use_add):
        sent.append(text)
        entered.set()
        assert waiting.wait(5)
        return "stored", [text], "confirmed"

    monkeypatch.setattr(seed, "_write", write)
    monkeypatch.setattr(seed, "_check_server", ready)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(seed.seed, [file], "http://127.0.0.1:1")
        assert entered.wait(5)
        other = pool.submit(seed.seed, [file], "http://127.0.0.1:1")
        assert first.result()["facts_written"] == 2
        assert other.result()["files_skipped"] == 1
    assert sent == ["First item", "Second item"]


@pytest.mark.parametrize(("content", "reason", "expected"), [
    ('["valid first item"]\n["lost second item"', "stop", None),
    ('["valid first item"]\n["other [2026] item"]', "stop", ["valid first item", "other [2026] item"]),
    ('["valid first item"]', "length", None),
    ('["valid first item", null]', "stop", None),
    ('```json\n["Preserve key[0]"]\n```', "stop", ["Preserve key[0]"]),
    ('<think>draft</think>["Use key[1]"]', "stop", ["Use key[1]"]),
    ('[]', "stop", []),
])
def test_curator_requires_complete_arrays(monkeypatch, content, reason, expected):
    reply = {"choices": [{"message": {"content": content}, "finish_reason": reason}]}
    monkeypatch.setattr(seed.urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(json.dumps(reply).encode()))
    args = ("sample", "http://127.0.0.1:1", "", "local", 2)
    if expected is None:
        with pytest.raises(RuntimeError, match="curation failed"):
            seed._curate(*args)
    else:
        assert seed._curate(*args) == expected


def test_recover_one_confirmed_dead_letter_without_resending_other_records(batch):
    file, replies, sent = batch
    url = "http://127.0.0.1:1"
    assert seed.seed([file], url, retry_queued="")["errors"] == 1
    assert not sent
    replies.extend([{"status": "queued", "id": "q1"}, {"status": "queued", "id": "q2"}])
    assert seed.seed([file], url)["queued"] == 2
    assert seed.seed([file], url, force=True)["facts_written"] == 0
    assert seed.seed([file], url, retry_queued="other")["errors"] == 1
    replies.extend([TimeoutError(), {"status": "stored", "id": "restored"}])
    assert seed.seed([file], url, retry_queued="q2")["errors"] == 1
    assert seed.seed([file], url, retry_queued="q2")["facts_written"] == 1
    assert seed.seed([file], url, retry_queued="q2")["errors"] == 1
    assert sent == ["First item", "Second item", "Second item", "Second item"]


def test_force_does_not_resend_legacy_chunks_from_edited_file(batch):
    file, replies, sent = batch
    seed._write_checkpoint(seed._chunk_state_path(), [seed._hash_text("First item")])
    replies.append({"status": "stored", "id": "second"})
    url = "http://127.0.0.1:1"
    stats = seed.seed([file], url, force=True)
    assert stats["errors"] == stats["facts_written"] == 1
    assert sent == ["Second item"]
    replies.append({"status": "stored", "id": "first"})
    assert seed.seed([file], url, resend_legacy=True)["facts_written"] == 1
    assert sent == ["Second item", "First item"]
