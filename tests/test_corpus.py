"""The offline commands recover exact records into a clean native store."""

import hashlib
import json
import os
import socket
import stat
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import chromadb
import pytest

from fidelis import corpus
from fidelis.browse import get_record
from fidelis.chroma_metadata import OfflineChromaError
from fidelis.chroma_offline import offline_settings
from fidelis.cli import main
from fidelis.passage_lexical import LexicalPassages
from fidelis.store_lease import StoreBusyError, store_lease
from fidelis.temporal_index import open_index, sidecar_path

COLLECTION = "recovery_test"
USER = "synthetic"
ORIGINAL = "Rotate the amber latch at 10:30.\nRecorder's mark: Δ."
CORRECTION = "Rotate the amber latch at 11:30.\nRecorder's mark: Ω."
UNMODIFIED = "The marker remains cobalt.\nKeep the exact line break."


@contextmanager
def _client(path):
    client = chromadb.PersistentClient(
        path=str(path), settings=offline_settings(migrations="apply"),
    )
    try:
        yield client
    finally:
        close = getattr(client, "close", None)
        if close is None:
            client._system.stop()
            client._identifier_to_system.pop(client._identifier, None)
        else:
            close()


@pytest.fixture
def source(tmp_path):
    store = tmp_path / "original store"
    rows = [
        ("old", ORIGINAL, "2031-03-01T12:00:00Z", [], USER),
        ("fixed", CORRECTION, "2031-03-02T12:00:00Z", ["old"], USER),
        ("unchanged", UNMODIFIED, "2031-03-03T12:00:00Z", [], USER),
        ("other", "Another namespace", "2031-03-03T13:00:00Z", [], "other"),
    ]
    with _client(store) as client:
        collection = client.create_collection(COLLECTION, embedding_function=None)
        for record_id, text, recorded_at, supersedes, user in rows:
            collection.add(
                ids=[record_id],
                documents=[text],
                embeddings=[[1.0, 0.0]],
                metadatas=[{
                    "data": text, "user_id": user, "recorded_at": recorded_at,
                    "supersedes_json": json.dumps(supersedes), "source": f"fixture:{record_id}",
                    "confidence": 0.8, "mentions": 2, "verified": False,
                    "event_at": "2031-02-15T00:00:00Z", "valid_from": "2031-02-01T00:00:00Z",
                }],
            )
    index = open_index(store)
    assert index is not None
    try:
        for record_id, _, recorded_at, supersedes, _ in rows:
            index.record_write(record_id, record_id, recorded_at, supersedes)
    finally:
        index.close()
    return store


def _cli(monkeypatch, capsys, *args):
    monkeypatch.setattr(sys, "argv", ["fidelis", "corpus", *map(str, args)])
    main()
    return json.loads(capsys.readouterr().out)


def test_public_commands_restore_identical_evidence(source, tmp_path, monkeypatch, capsys):
    def no_network(*_args, **_kwargs):
        pytest.fail("Offline corpus command attempted a network connection")

    with monkeypatch.context() as offline:
        offline.setattr(socket.socket, "connect", no_network)
        selection = ("--collection", COLLECTION, "--user-id", USER)
        before = _cli(offline, capsys, "inspect", "--store", source, *selection)
        first = _cli(offline, capsys, "inspect", "--store", source, *selection, "--limit", 1)
        second = _cli(
            offline, capsys, "inspect", "--store", source, *selection,
            "--after", first["next_cursor"],
        )
        archive = _cli(offline, capsys, "backup", "--store", source, "--output", tmp_path / "backup")
        restored = _cli(
            offline, capsys, "restore", "--backup", archive["backup"],
            "--output", tmp_path / "recovered", "--expect-sha256", archive["sha256"],
        )
        after = _cli(offline, capsys, "inspect", "--store", restored["store"], *selection)
    assert before["count"] == first["count"] == after["count"] == 3
    assert second["next_cursor"] is None
    assert [r["id"] for r in first["records"] + second["records"]] == ["old", "fixed", "unchanged"]
    assert first["records"][0]["temporal"]["superseded_by"] == ["fixed"]
    assert [r["text"] for r in after["records"]] == [ORIGINAL, CORRECTION, UNMODIFIED]
    assert archive["sha256"] == restored["sha256"]
    for left, right in zip(before["records"], after["records"]):
        assert left.pop("temporal")["status"] == right.pop("temporal")["status"]
        assert left == right
    assert after["records"][0]["metadata"]["verified"] is False
    assert after["records"][0]["metadata"]["source"] == "fixture:old"

    store = Path(restored["store"])
    assert sidecar_path(source).read_bytes() == sidecar_path(store).read_bytes()
    index = open_index(store)
    assert index is not None
    try:
        with _client(store) as client:
            collection = client.get_collection(COLLECTION, embedding_function=None)

            def get(record_id):
                rows = collection.get(ids=[record_id], include=["metadatas"])
                return SimpleNamespace(payload=next(iter(rows["metadatas"]), None))

            memory = SimpleNamespace(vector_store=SimpleNamespace(get=get))
            read = get_record(memory, index, "old", USER)
            assert read["id"] == "old"
            assert read["text"] == ORIGINAL
            assert read["source"] == "fixture:old"
            assert read["temporal"]["status"] == "superseded"
            assert read["superseded_by"][0]["text"] == CORRECTION
            unchanged = get_record(memory, index, "unchanged", USER)
            assert unchanged["text"] == UNMODIFIED
            assert unchanged["supersedes"] == unchanged["superseded_by"] == []
    finally:
        index.close()


def test_backup_rejects_in_use_store_or_nonlocal_files(source, tmp_path):
    output = tmp_path / "backup"
    with store_lease(source, exclusive=True):
        with pytest.raises(StoreBusyError, match="in use"):
            corpus.backup_corpus(source, output)
        with pytest.raises(StoreBusyError, match="in use"):
            corpus.inspect_corpus(source, collection=COLLECTION, user_id=USER)
    assert not output.exists()
    (source / "external").symlink_to(sidecar_path(source))
    with pytest.raises(corpus.CorpusError, match="regular files"):
        corpus.backup_corpus(source, output)
    assert not output.exists()


def test_restore_refuses_existing_targets_and_modified_backups(source, tmp_path):
    backup = tmp_path / "backup"
    expected = corpus.backup_corpus(source, backup)["sha256"]
    with pytest.raises(corpus.CorpusError, match="outside"):
        corpus.restore_corpus(backup, backup / "inside", expected_sha256=expected)
    with pytest.raises(corpus.CorpusError, match="choose|Choose"):
        corpus.backup_corpus(source, backup)
    target = tmp_path / "target"
    target.mkdir()
    with pytest.raises(corpus.CorpusError, match="new output"):
        corpus.restore_corpus(backup, target, expected_sha256=expected)
    assert not list(target.iterdir())

    target = tmp_path / "fresh"
    with pytest.raises(corpus.CorpusError, match="manifest digest"):
        corpus.restore_corpus(backup, target, expected_sha256="0" * 64)
    assert not target.exists()
    with (backup / "data" / "store" / "chroma.sqlite3").open("ab") as file:
        file.write(b"unexpected change")
    with pytest.raises(corpus.CorpusError, match="differ"):
        corpus.restore_corpus(backup, target, expected_sha256=expected)
    assert not target.exists()


def test_backup_rejects_active_sqlite_journal(source, tmp_path):
    Path(str(sidecar_path(source)) + "-journal").write_bytes(b"pending")
    output = tmp_path / "backup"
    with pytest.raises(OfflineChromaError, match="active SQLite rollback journal"):
        corpus.backup_corpus(source, output)
    assert not output.exists()


def test_backup_aborts_if_old_client_mutates_source(source, tmp_path, monkeypatch):
    real_hash = corpus._hash_file

    def hash_and_change(path, stamp, target=None):
        digest = real_hash(path, stamp, target)
        if path.name == "chroma.sqlite3" and target is not None:
            (source / "changed").write_text("unleased write")
        return digest

    monkeypatch.setattr(corpus, "_hash_file", hash_and_change)
    output = tmp_path / "backup"
    with pytest.raises(corpus.CorpusError, match="changed during"):
        corpus.backup_corpus(source, output)
    assert not output.exists()


def test_backup_rejects_non_database_before_publication(tmp_path):
    source = tmp_path / "invalid"
    source.mkdir()
    (source / "chroma.sqlite3").write_text("an invalid database")
    output = tmp_path / "backup"
    with pytest.raises(OfflineChromaError, match="unreadable Chroma"):
        corpus.backup_corpus(source, output)
    assert not output.exists()


def test_restore_keeps_lexical_index_private(source, tmp_path):
    lexical = LexicalPassages(source, "fixture-index")
    digest = hashlib.sha256(UNMODIFIED.encode()).hexdigest()
    lexical.replace("unchanged", USER, digest, UNMODIFIED, [(0, len(UNMODIFIED))])
    mode = os.umask(0o022)
    try:
        output = tmp_path / "backup"
        receipt = corpus.backup_corpus(source, output)
        restored = corpus.restore_corpus(output, tmp_path / "target", expected_sha256=receipt["sha256"])
    finally:
        os.umask(mode)
    copied = LexicalPassages(restored["store"], "fixture-index")
    assert stat.S_IMODE(copied._path(USER).stat().st_mode) == 0o600
    assert copied.search("cobalt", USER, 1) == lexical.search("cobalt", USER, 1)
    assert copied.search("cobalt", USER, 1)


def test_cold_temporal_wal_is_preserved(source, tmp_path):
    temporal = sidecar_path(source)
    subprocess.run(
        [
            sys.executable, "-I", "-c",
            "import os,sqlite3,sys; "
            "con=sqlite3.connect(sys.argv[1]); "
            "con.execute(\"INSERT INTO supersedes VALUES ('unchanged','fixed','2031-03-04')\"); "
            "con.commit(); os._exit(0)",
            str(temporal),
        ],
        check=True, timeout=15,
    )
    wal = Path(str(temporal) + "-wal")
    assert wal.stat().st_size > 0
    original = wal.read_bytes()
    output = tmp_path / "backup"
    receipt = corpus.backup_corpus(source, output)
    check = corpus.restore_corpus(output, tmp_path / "target", expected_sha256=receipt["sha256"])
    restored_temporal = sidecar_path(check["store"])
    assert Path(str(restored_temporal) + "-wal").read_bytes() == wal.read_bytes() == original
    assert not Path(str(restored_temporal) + "-shm").exists()
    index = open_index(check["store"])
    assert index is not None
    try:
        assert index.supersession_index().superseders("unchanged") == ["fixed"]
    finally:
        index.close()
