"""The derived lexical index admits exact source ranges without copying text."""

from pathlib import Path
from stat import S_IMODE

import pytest

from fidelis.passage_lexical import LexicalPassages, LexicalSearchLimit


def _write(index, record_id, text, *, owner="agent", digest="sha", spans=None):
    if spans is None:
        spans = [(0, len(text))]
    index.replace(record_id, owner, digest, text, spans)


def test_rare_phrase_admits_the_tail_and_returns_original_unicode_range(tmp_path):
    index = LexicalPassages(tmp_path, "collection")
    prefix = "Generic status and ordinary update. " * 1000
    tail = "Après vérification, le jeton CAFE\u0301 ORQ-713 est ici. 東京駅です。"
    text = prefix + tail
    _write(index, "target", text, digest="target-hash", spans=[(0, len(prefix)), (len(prefix), len(text))])
    _write(index, "decoy", "ORQ-713 and routine status, but no café token.")

    matches = index.search("Where is ＣＡＦÉ ORQ-713?", "agent", 2)

    assert matches[0][:4] == ("target", "target-hash", len(prefix), len(text))
    assert index.search("東京駅", "agent", 2)[0][0] == "target"
    assert index.search('"\') UNION SELECT /*', "agent", 2) == []


def test_namespaces_cannot_change_rank_and_sidecar_has_no_clear_terms(tmp_path):
    index = LexicalPassages(tmp_path, "collection")
    phrase = "incontrovertible PrivateNeedle"
    _write(index, "shared-id", phrase)
    before = index.search(phrase, "agent", 4)
    for i in range(5):
        _write(index, f"visitor-{i}", phrase, owner="visitor")

    assert index.search(phrase, "agent", 4) == before
    assert [hit[0] for hit in index.search(phrase, "visitor", 2)] == ["visitor-0", "visitor-1"]
    assert index.search(phrase, "other", 3) == []
    for file in Path(tmp_path).glob("*.sqlite3"):
        assert S_IMODE(file.stat().st_mode) == 0o600
        contents = file.read_bytes()
        assert b"PrivateNeedle" not in contents
        assert b"privateneedle" not in contents
        assert b"incontrovertible" not in contents


def test_update_delete_reset_and_reopen_follow_collection_scope(tmp_path):
    index = LexicalPassages(tmp_path, "current")
    other = LexicalPassages(tmp_path, "other")
    _write(index, "record", "old codenumber", owner="agent")
    _write(index, "record", "old codenumber", owner="visitor")
    _write(other, "record", "old codenumber")
    _write(index, "record", "new challenge", digest="new-sha")

    assert index.search("old codenumber", "agent", 4) == []
    assert not index.has_record("record", "agent", "sha")
    assert index.has_record("record", "agent", "new-sha")
    assert index.has_record("record", "visitor", "sha")
    assert LexicalPassages(tmp_path, "current").search("new challenge", "agent", 4)[0][:2] == (
        "record", "new-sha",
    )
    index.remove("record", "agent")
    assert index.search("new challenge", "agent", 4) == []
    assert not index.has_record("record", "agent", "new-sha")
    assert index.search("old codenumber", "visitor", 4)
    index.drop()
    assert index.search("old codenumber", "visitor", 4) == []
    assert other.search("old codenumber", "agent", 4)


def test_query_budget_reports_incomplete_lexical_work(tmp_path):
    index = LexicalPassages(tmp_path, "collection")
    _write(index, "record", "small fact")

    with pytest.raises(LexicalSearchLimit, match="too many distinct features"):
        index.search(" ".join(f"word{i}" for i in range(300)), "agent", 4)


def test_staged_version_keeps_current_postings_until_canonical_commit(tmp_path):
    index = LexicalPassages(tmp_path, "collection")
    _write(index, "record", "gateway token old", digest="old")
    text = "gateway token new"
    index.replace("record", "agent", "new", text, [(0, len(text))], preserve_other_versions=True)

    assert {row[1] for row in index.search("gateway token", "agent", 4)} == {"old", "new"}
    assert index.has_record("record", "agent", "old")

    index.remove("record", "agent", retain_digest="new")

    assert [row[1] for row in index.search("gateway token", "agent", 4)] == ["new"]


def test_repair_resets_only_one_scope_and_keeps_gap_until_complete(tmp_path):
    index = LexicalPassages(tmp_path, "collection")
    _write(index, "old", "rincon tablet")
    _write(index, "visitor", "rincon tablet", owner="visitor")
    index.mark_incomplete("agent")
    generation = index.gap_generation("agent")
    assert generation is not None
    assert S_IMODE(index._gap_path("agent").stat().st_mode) == 0o600

    reopened = LexicalPassages(tmp_path, "collection")
    reopened.reset_namespace("missing")
    assert not reopened.exists("missing")
    reopened.reset_namespace("agent")
    assert not reopened.search("rincon tablet", "agent", 5)
    assert reopened.search("rincon tablet", "visitor", 5)
    assert reopened.gap_generation("agent") == generation
    reopened.clear_incomplete("agent")
    assert index.gap_generation("agent") is None


def test_lexical_path_rejects_symlinks_before_open(tmp_path):
    index = LexicalPassages(tmp_path, "collection")
    target = tmp_path / "untouched"
    target.write_bytes(b"untouched")
    index._path("agent").symlink_to(target)

    with pytest.raises(RuntimeError, match="private regular file"):
        _write(index, "record", "rincon tablet")

    assert target.read_bytes() == b"untouched"
