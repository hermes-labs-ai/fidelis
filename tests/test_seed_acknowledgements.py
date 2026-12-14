"""Exercise the importer's HTTP response handling without touching a live store."""

import hashlib
import io
import json
import sys
from http.client import RemoteDisconnected
from urllib.error import HTTPError, URLError

import pytest

from fidelis import cli, seed
from fidelis.budget import seed_destination


def scope(url):
    return hashlib.sha256(url.encode()).hexdigest()


@pytest.fixture
def batch(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    file = tmp_path / "notes.md"
    file.write_text("An isolated batch")
    monkeypatch.setattr(seed, "_check_server", lambda url: (scope(url), "agent"))
    monkeypatch.setattr(seed, "_chunks_from_file", lambda path: ["First item", "Second item"])
    replies, sent = [], []

    def respond(request, timeout):
        sent.append(json.loads(request.data)["text"])
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return io.BytesIO(reply if isinstance(reply, bytes) else json.dumps(reply).encode())

    monkeypatch.setattr(seed.urllib.request, "urlopen", respond)
    return file, replies, sent


@pytest.mark.parametrize("mode", ["verbatim", "curated", "add"])
def test_retry_only_unconfirmed_items(batch, monkeypatch, mode):
    file, replies, sent = batch
    if mode == "curated":
        monkeypatch.setattr(seed, "_resolve_curation_endpoint", lambda cfg: ("test", "", "local"))
        monkeypatch.setattr(seed, "_curate", lambda text, *args: [text])
    replies.extend([{"status": "queued", "id": "pending"}, URLError(ConnectionRefusedError())])
    args = {"sources": [file], "base_url": "http://127.0.0.1:1", "use_add": mode == "add"}
    first = seed.seed(**args)
    assert first["facts_written"] == 0
    assert first["queued"] == first["errors"] == 1
    replies.append({"status": "stored", "id": "second", "count": 1, "memories": ["Second item"]})
    retry = seed.seed(**args)
    assert retry["errors"] == 0 and retry["facts_written"] == 1
    assert seed.seed(**args)["files_skipped"] == 1
    assert sent == ["First item", "Second item", "Second item"]


def test_known_rejection_is_retryable_and_duplicate_is_not_new(batch):
    file, replies, sent = batch
    replies.extend([{"status": "duplicate", "id": "old"}, {"status": "rejected"}])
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
        return scope(url), "agent"

    def write(url, text, *, use_add, destination):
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
    replies.extend([URLError(ConnectionRefusedError()), {"status": "stored", "id": "restored"}])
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
    owner = "a" * 64
    destination = seed_destination(owner, "alice")
    monkeypatch.setattr(seed, "_check_server", lambda url: (
        destination if url == "http://127.0.0.1:1" else scope(url), "alice",
    ))
    monkeypatch.setattr(seed, "_curate", lambda *args: ["original fact"])
    replies.append({"status": "queued", "id": "q1"})
    assert seed.seed([file], url, cfg)["queued"] == 1
    monkeypatch.setattr(seed, "_curate", lambda *args: pytest.fail("repeated curation"))
    letter = dead / "123-q1.json"
    record = {"id": "q1", "user_id": "alice", "kind": "store", "text": "original fact",
              "_budget_owner": owner}
    assert seed.seed([file], url, cfg, retry_queued="q1")["errors"] == 1
    for edit in [{"user_id": "other"}, {"kind": "add"}, {"id": "q2"}, {"text": "changed fact"},
                 {"_budget_owner": "b" * 64}, {"status": "partial"}]:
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


@pytest.mark.parametrize("unsupported", [True, False])
def test_unverified_backend_cannot_skip_or_receive_writes(tmp_path, monkeypatch, capsys, unsupported):
    monkeypatch.setenv("HOME", str(tmp_path))
    file = tmp_path / "notes.md"
    file.write_text("An isolated batch.")
    url = "http://127.0.0.1:1"
    old_key = seed._hash_text(json.dumps([url, "agent"])) + f":{file}"
    checkpoint = {old_key: "adopted:" + seed._file_hash(file)}
    seed._write_checkpoint(seed._state_path(), checkpoint)
    def legacy_server(request, timeout):
        assert request == url + "/seed-destination"
        if unsupported:
            raise HTTPError(request, 404, "missing endpoint", {}, None)
        return io.BytesIO(b'{"status":"ok"}')

    monkeypatch.setattr(seed.urllib.request, "urlopen", legacy_server)
    result = seed.seed([file], url)
    assert result["errors"] == 1 and result["files_skipped"] == 0
    diagnostic = "matching Fidelis server" if unsupported else "invalid seed destination"
    assert diagnostic in capsys.readouterr().err
    assert seed._load_state() == checkpoint


@pytest.mark.parametrize("adopt", [False, True])
def test_old_url_checkpoint_requires_explicit_migration(batch, adopt, capsys):
    file, replies, sent = batch
    url = "http://127.0.0.1:1"
    old_scope = seed._hash_text(json.dumps([url, "agent"]))
    prior_file = f"{old_scope}:{file}"
    seed._write_checkpoint(seed._state_path(), {prior_file: "adopted:" + seed._file_hash(file)})
    seed._write_checkpoint(seed._chunk_state_path(), [f"{old_scope}:{seed._hash_text('First item')}"])
    held = seed.seed([file], url)
    assert held["errors"] == 1 and held["files_skipped"] == 0 and not sent
    assert "no verified store identity" in capsys.readouterr().err
    if adopt:
        assert seed.seed([file], url, adopt_legacy=True)["files_skipped"] == 1
        assert seed.seed([file], url, force=True)["files_skipped"] == 1
        assert not sent
    else:
        replies.extend({"status": "stored", "id": item} for item in ("one", "two"))
        assert seed.seed([file], url, resend_legacy=True)["facts_written"] == 2
        assert sent == ["First item", "Second item"]
    assert prior_file in seed._load_state()


def test_retrying_one_url_scoped_receipt_requires_adoption(batch, capsys):
    file, replies, sent = batch
    url = "http://127.0.0.1:1"
    old_scope = seed._hash_text(json.dumps([url, "agent"]))
    key = f"{old_scope}:{seed._hash_text('Second item')}"
    old_receipt = f"queued:{key}:legacy-receipt"
    files = {f"{old_scope}:{file}": seed._file_hash(file)}
    seed._write_checkpoint(seed._state_path(), files)
    seed._write_checkpoint(seed._chunk_state_path(), [key, old_receipt])
    assert seed.seed([file], url, retry_queued="legacy-receipt")["errors"] == 1
    assert not sent and "--adopt-legacy" in capsys.readouterr().err
    replies.append({"status": "stored", "id": "rescued"})
    retry = seed.seed([file], url, retry_queued="legacy-receipt", adopt_legacy=True)
    assert retry["facts_written"] == 1 and retry["errors"] == 0
    assert sent == ["Second item"]
    assert old_receipt not in seed._load_chunk_state()
    assert seed._load_state() == files


def test_restart_between_acknowledgements_keeps_the_confirmed_item(batch):
    file, replies, sent = batch
    url = "http://127.0.0.1:1"
    replies.extend([{"status": "stored", "id": "first"}, HTTPError(url, 409, "changed", {}, None)])
    first = seed.seed([file], url)
    assert first["facts_written"] == first["errors"] == 1
    replies.append({"status": "stored", "id": "second"})
    retry = seed.seed([file], url)
    assert retry["facts_written"] == 1 and retry["errors"] == 0
    assert sent == ["First item", "Second item", "Second item"]


def test_url_scoped_curated_recovery_uses_exact_retained_fact(batch, monkeypatch):
    file, replies, sent = batch
    url = "http://127.0.0.1:1"
    owner = "8" * 64
    monkeypatch.setattr(seed, "_check_server", lambda _: (seed_destination(owner, "agent"), "agent"))
    monkeypatch.setattr(seed, "_curate", lambda *args: pytest.fail("legacy recovery repeated curation"))
    fact = "Recorded synthetic curvature was seven degrees."
    old_scope = seed._hash_text(json.dumps([url, "agent"]))
    old_file = f"{old_scope}:{file}"
    old_key = "curated:" + seed._hash_text(json.dumps([old_file, seed._file_hash(file), 2, fact]))
    old_receipt = f"queued:{old_key}:q1"
    files = {old_file: seed._file_hash(file)}
    seed._write_checkpoint(seed._state_path(), files)
    seed._write_checkpoint(seed._chunk_state_path(), [old_key, old_receipt])
    dead = file.parent / "queue" / "dead"
    dead.mkdir(parents=True)
    monkeypatch.setenv("FIDELIS_QUEUE_DIR", str(dead.parent))
    letter = dead / "123-q1.json"
    letter.write_text(json.dumps({
        "id": "q1", "user_id": "agent", "kind": "store", "text": fact, "_budget_owner": owner,
    }))
    assert seed.seed([file], url, retry_queued="q1")["errors"] == 1
    assert not sent
    replies.append({"status": "stored", "id": "new-fact"})
    assert seed.seed([file], url, retry_queued="q1", adopt_legacy=True)["facts_written"] == 1
    assert old_receipt not in seed._load_chunk_state()
    assert seed._load_state() == files
    assert sent == [fact]


def test_partial_extraction_holds_force_and_legacy_until_targeted_resolution(batch, monkeypatch, capsys):
    file, replies, sent = batch
    url = "http://127.0.0.1:1"
    old_scope = seed._hash_text(json.dumps([url, "agent"]))
    replies.append({
        "status": "partial", "accepted_count": 1, "reason": "budget_exceeded",
        "actions": [{"id": "accepted-1", "event": "ADD", "memory": "extracted fact"}],
        "attempted_ids": ["accepted-1", "attempted-2"],
    })
    first = seed.seed([file], url, use_add=True)
    assert first["errors"] == 1 and first["facts_written"] == 0
    hold_id, = seed._load_write_holds()
    hold = seed._load_write_holds()[hold_id]
    assert hold["accepted_ids"] == ["accepted-1"]
    assert hold["accepted_actions"] == [{"id": "accepted-1", "event": "ADD"}]
    assert hold["attempted_ids"] == ["accepted-1", "attempted-2"]
    assert hold["accepted_count"] == 1 and not hold["resolved"]
    assert hold_id in capsys.readouterr().err
    old_key = f"{old_scope}:{file}"
    seed._write_checkpoint(seed._state_path(), {old_key: "adopted:" + seed._file_hash(file)})
    for options in ({}, {"force": True}, {"adopt_legacy": True}, {"resend_legacy": True}):
        held = seed.seed([file], url, use_add=True, **options)
        assert held["errors"] == 1 and held["files_skipped"] == 0
    assert sent == ["First item"]
    assert seed.seed([], url + "2", resolve_write=hold_id)["errors"] == 1
    monkeypatch.setenv("FIDELIS_PORT", "1")
    monkeypatch.setattr(sys, "argv", ["fidelis", "seed", "--resolve-write", hold_id])
    cli.main()
    assert seed._load_write_holds()[hold_id]["resolved"]
    assert sent == ["First item"]
    replies.append({"status": "stored", "count": 1, "memories": ["Second item"]})
    assert seed.seed([file], url, use_add=True, force=True, resend_legacy=True)["facts_written"] == 1
    assert seed.seed([file], url, use_add=True, force=True)["errors"] == 0
    assert sent == ["First item", "Second item"]


@pytest.mark.parametrize("attempted", [[], ["maybe-written"]])
def test_unknown_http_write_holds_exact_input_without_assuming_ids(batch, monkeypatch, capsys, attempted):
    file, replies, sent = batch
    url = "http://127.0.0.1:1"
    reply = {"status": "unknown", "reason": "write_outcome_unknown", "attempted_ids": attempted}
    replies.append(HTTPError(url, 503, "unknown", {}, io.BytesIO(json.dumps(reply).encode())))
    first = seed.seed([file], url)
    assert first["errors"] == 1 and first["facts_written"] == 0
    hold_id, = seed._load_write_holds()
    receipt = seed._load_write_holds()[hold_id]
    assert receipt["status"] == "unknown" and receipt["attempted_ids"] == attempted
    assert receipt["accepted_ids"] == [] and receipt["accepted_count"] is None
    assert hold_id in capsys.readouterr().err
    file.write_text("Changed mtime and content, but the fixture still returns the same chunk")
    assert seed.seed([file], url, force=True)["errors"] == 1
    moved = file.with_name("another.md")
    moved.write_text("Another source with the same submitted item.")
    monkeypatch.setattr(seed, "_chunks_from_file", lambda _: ["First item"])
    assert seed.seed([moved], url, force=True)["errors"] == 1
    assert sent == ["First item"]
    replies.append({"status": "stored", "id": "other-store"})
    assert seed.seed([file], url + "2", force=True)["facts_written"] == 1
    assert sent == ["First item", "First item"]


def test_known_http_rejection_can_be_retried(batch):
    file, replies, sent = batch
    url = "http://127.0.0.1:1"
    reply = {"status": "rejected", "reason": "budget_unavailable"}
    replies.extend([
        HTTPError(url, 503, "unavailable", {}, io.BytesIO(json.dumps(reply).encode())),
        {"status": "duplicate", "id": "existed"},
    ])
    first = seed.seed([file], url)
    assert first["errors"] == first["duplicates"] == 1
    assert not seed._write_holds_path().exists()
    replies.append({"status": "stored", "id": "first"})
    assert seed.seed([file], url)["facts_written"] == 1
    assert sent == ["First item", "Second item", "First item"]


def test_hold_survives_interrupted_batch_checkpoint(batch, monkeypatch):
    file, replies, sent = batch
    url = "http://127.0.0.1:1"
    replies.append({"status": "partial", "accepted_count": 1, "actions": [{"id": "accepted-1", "event": "UPDATE"}]})
    original = seed._write_checkpoint

    def interrupted(path, records, **kwargs):
        if path == seed._chunk_state_path():
            raise OSError("simulated interruption")
        original(path, records, **kwargs)

    with monkeypatch.context() as after_response:
        after_response.setattr(seed, "_write_checkpoint", interrupted)
        with pytest.raises(OSError, match="simulated interruption"):
            seed.seed([file], url, use_add=True)
    assert not seed._state_path().exists()
    assert seed._load_write_holds()
    assert seed.seed([file], url, use_add=True, force=True)["errors"] == 1
    assert sent == ["First item"]


@pytest.mark.parametrize(("reply", "reason", "reported_ids"), [
    (TimeoutError(), "TimeoutError", []),
    (RemoteDisconnected(), "RemoteDisconnected", []),
    (b'{"status":', "JSONDecodeError", []),
    ({"id": "maybe-written"}, "invalid_write_acknowledgement", ["maybe-written"]),
    (HTTPError("http://127.0.0.1:1", 503, "unavailable", {}, io.BytesIO(b"bad reply")), "http_503", []),
])
def test_uncertain_transport_and_malformed_reply_are_held(batch, reply, reason, reported_ids):
    file, replies, sent = batch
    url = "http://127.0.0.1:1"
    replies.append(reply)
    assert seed.seed([file], url, use_add=True)["errors"] == 1
    hold, = seed._load_write_holds().values()
    assert hold["status"] == "unknown" and hold["reason"] == reason
    assert hold["accepted_ids"] == [] and hold["unverified_ids"] == reported_ids
    assert seed.seed([file], url, use_add=True, force=True)["errors"] == 1
    assert sent == ["First item"]


def test_legacy_unknown_reason_is_held_even_when_labelled_rejected(batch):
    file, replies, sent = batch
    url = "http://127.0.0.1:1"
    legacy = b'{"status":"rejected","reason":"write_outcome_unknown"}'
    replies.append(HTTPError(url, 503, "unavailable", {}, io.BytesIO(legacy)))
    assert seed.seed([file], url, use_add=True)["errors"] == 1
    hold, = seed._load_write_holds().values()
    assert hold["status"] == "unknown" and hold["reason"] == "write_outcome_unknown"
    assert seed.seed([file], url, use_add=True, force=True)["errors"] == 1
    assert sent == ["First item"]


def test_curated_hold_retains_exact_submitted_text_after_source_edit(batch, monkeypatch, capsys):
    file, replies, sent = batch
    url = "http://127.0.0.1:1"
    first = "The first curated fact was accepted."
    pending = "The second curated fact has a reserved label [Q7]."
    later = "The third curated fact was never attempted."
    cfg = {"filter_endpoint": "http://127.0.0.1:9", "filter_token": "synthetic"}
    monkeypatch.setattr(seed, "_curate", lambda *args: [first, pending, later])
    replies.extend([{"status": "stored", "id": "first-fact"}, TimeoutError()])
    result = seed.seed([file], url, cfg=cfg)
    assert result["errors"] == result["facts_written"] == 1
    file.write_text("The original source text has since been replaced.")
    hold, = seed._load_write_holds().values()
    assert hold["accepted_ids"] == hold["attempted_ids"] == []
    assert hold["submitted_text"] == pending
    assert sent == [first, pending]
    captured = capsys.readouterr()
    assert pending not in captured.out + captured.err
    assert seed.seed([file], url, cfg=cfg, force=True)["errors"] == 1
    assert sent == [first, pending]
