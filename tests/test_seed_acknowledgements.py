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


@pytest.mark.parametrize("use_add", [False, True])
def test_preview_is_offline_even_with_curator(tmp_path, monkeypatch, capsys, use_add):
    monkeypatch.setenv("HOME", str(tmp_path))
    file = tmp_path / "example.md"
    file.write_text("Offline private text " * 10)
    cfg = {"filter_endpoint": "http://127.0.0.1:9/private", "filter_token": "synthetic"}

    def forbidden(*args, **kwargs):
        pytest.fail("preview attempted network, configuration or curation")

    monkeypatch.setattr(seed.urllib.request, "urlopen", forbidden)
    monkeypatch.setattr(seed, "_resolve_curation_endpoint", forbidden)
    monkeypatch.setattr(seed, "_curate", forbidden)
    stats = seed.seed([file], "http://127.0.0.1:1", cfg, dry_run=True, use_add=use_add, verbose=True)
    assert stats["chunks_read"] == stats["files_processed"] == 1
    assert stats["facts_written"] == stats["errors"] == 0
    monkeypatch.setattr(sys, "argv", ["fidelis", "seed", str(file), "--dry-run", "-v"])
    cli.main()
    out, err = capsys.readouterr()
    assert "Offline preview" in out and "1 chunk(s)" in out
    assert "private" not in out + err and "127.0.0.1" not in out + err
    assert not (tmp_path / ".cogito").exists()


def test_operator_adopts_only_confirmed_legacy_destination(batch, monkeypatch):
    file, replies, sent = batch
    url = "http://127.0.0.1:1"
    seed._write_checkpoint(seed._state_path(), {str(file): seed._file_hash(file)})
    seed._write_checkpoint(seed._chunk_state_path(), [seed._hash_text("First item")])
    assert seed.seed([file], url, adopt_legacy=True)["files_skipped"] == 1
    assert seed.seed([file], url, force=True)["errors"] == 0
    assert seed.seed([file], url + "2")["errors"] == 1
    assert seed.seed([file], url, cfg={"user_id": "other"})["errors"] == 1
    assert not sent
    file.write_text("changed note")
    monkeypatch.setattr(seed, "_chunks_from_file", lambda path: ["First item", "Second item", "Third"])
    replies.append({"status": "stored", "id": "three"})
    assert seed.seed([file], url)["facts_written"] == 1
    assert sent == ["Third"]
    assert str(file) in seed._load_state()
    assert seed._hash_text("First item") in seed._load_chunk_state()


def test_legacy_chunks_can_be_adopted_after_edit(batch):
    file, replies, sent = batch
    url = "http://127.0.0.1:1"
    seed._write_checkpoint(seed._chunk_state_path(), [seed._hash_text("First item")])
    replies.append({"status": "stored", "id": "two"})
    assert seed.seed([file], url, adopt_legacy=True)["facts_written"] == 1
    assert seed.seed([file], url, force=True)["errors"] == 0
    assert sent == ["Second item"]


def test_curated_retry_needs_exact_local_dead_letter(batch, monkeypatch, capsys):
    file, replies, sent = batch
    url = "http://127.0.0.1:1"
    dead = file.parent / "queue" / "dead"
    dead.mkdir(parents=True)
    monkeypatch.setenv("FIDELIS_QUEUE_DIR", str(dead.parent))
    monkeypatch.setattr(seed, "_chunks_from_file", lambda path: ["First item"])
    cfg = {"user_id": "alice", "filter_endpoint": "http://127.0.0.1:9/private", "filter_token": "synthetic"}
    monkeypatch.setattr(seed, "_curate", lambda *args: ["original fact"])
    replies.append({"status": "queued", "id": "q1"})
    assert seed.seed([file], url, cfg)["queued"] == 1
    monkeypatch.setattr(seed, "_curate", lambda *args: pytest.fail("repeated curation"))
    letter = dead / "123-q1.json"
    record = {"id": "q1", "user_id": "alice", "kind": "store", "text": "original fact"}
    assert seed.seed([file], url, cfg, retry_queued="q1")["errors"] == 1
    for edit in [{"user_id": "other"}, {"kind": "add"}, {"id": "q2"}, {"text": "changed fact"}]:
        letter.write_text(json.dumps({**record, **edit}))
        assert seed.seed([file], url, cfg, retry_queued="q1")["errors"] == 1
    letter.write_text(json.dumps(record))
    assert seed.seed([file], url + "2", cfg, retry_queued="q1")["errors"] == 1
    assert seed.seed([file], url, {"user_id": "other"}, retry_queued="q1")["errors"] == 1
    assert sent == ["original fact"]
    replies.append({"status": "stored", "id": "success"})
    assert seed.seed([file], url, {"user_id": "alice"}, retry_queued="q1")["facts_written"] == 1
    assert seed.seed([file], url, cfg, retry_queued="q1")["errors"] == 1
    assert sent == ["original fact", "original fact"]
    out, err = capsys.readouterr()
    assert "private" not in out + err and "original fact" not in out + err


@pytest.mark.parametrize("path", [seed._state_path, seed._chunk_state_path])
def test_corrupt_checkpoint_blocks_resubmission(batch, path):
    file, _, sent = batch
    path().write_text("[broken")
    assert seed.seed([file], "http://127.0.0.1:1")["errors"] == 1
    assert not sent
    assert path().read_text() == "[broken"


@pytest.mark.parametrize("use_add", [True, False])
def test_force_preserves_file_only_adoption(batch, monkeypatch, use_add):
    file, replies, sent = batch
    seed._write_checkpoint(seed._state_path(), {str(file): seed._file_hash(file)})
    cfg = {"filter_endpoint": "http://127.0.0.1:9", "filter_token": "synthetic"}
    args = {"sources": [file], "base_url": "http://127.0.0.1:1", "cfg": cfg, "use_add": use_add}
    monkeypatch.setattr(seed, "_curate", lambda *args: pytest.fail("repeated legacy curation"))
    assert seed.seed(**args, adopt_legacy=True)["files_skipped"] == 1
    assert seed.seed(**args, force=True)["files_skipped"] == 1
    assert not sent
    file.write_text("changed after adoption")
    monkeypatch.setattr(seed, "_curate", lambda text, *args: [text])
    replies.extend({"status": "stored", "count": 1, "memories": ["fact"], "id": str(i)} for i in range(2))
    assert seed.seed(**args)["facts_written"] == 2
    assert seed.seed(**args, force=True)["facts_written"] == 0
    assert sent == ["First item", "Second item"]
