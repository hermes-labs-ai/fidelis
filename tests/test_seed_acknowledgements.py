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
