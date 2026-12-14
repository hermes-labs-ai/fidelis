"""Seed previews count local chunks without sending or printing their contents."""

from unittest.mock import Mock

import pytest

from fidelis import seed


@pytest.mark.parametrize("use_add", [False, True])
def test_preview_is_local_even_with_curation_configured(tmp_path, monkeypatch, capsys, use_add):
    monkeypatch.setenv("HOME", str(tmp_path))
    note = tmp_path / "note.md"
    note.write_text("# Section\nSynthetic violet-marker content for a local preview.\n" * 2)
    cfg = {"filter_endpoint": "https://example.invalid/private", "filter_token": "fixture"}
    request = Mock(side_effect=AssertionError("unexpected network request"))
    monkeypatch.setattr(seed.urllib.request, "urlopen", request)
    curate = Mock(return_value=[])
    monkeypatch.setattr(seed, "_curate", curate)

    stats = seed.seed(
        [note], "http://localhost:19420", cfg, dry_run=True, use_add=use_add, verbose=True
    )

    curate.assert_not_called()
    request.assert_not_called()
    assert not (tmp_path / ".cogito").exists()
    assert stats == {
        "files_processed": 1,
        "files_skipped": 0,
        "chunks_read": 2,
        "facts_written": 0,
        "errors": 0,
    }
    out, err = capsys.readouterr()
    assert "note.md" in out and "2 chunk(s)" in out
    for value in ("violet-marker", cfg["filter_endpoint"], cfg["filter_token"]):
        assert value not in out + err


def test_real_seed_still_curates_and_preview_respects_checkpoint(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HOME", str(tmp_path))
    note = tmp_path / "note.md"
    note.write_text("Synthetic violet-marker content for a local preview.")
    cfg = {"filter_endpoint": "https://example.invalid/private", "filter_token": "fixture"}
    check = Mock(return_value=0)
    curate = Mock(return_value=["One fact"])
    store = Mock()
    monkeypatch.setattr(seed, "_check_server", check)
    monkeypatch.setattr(seed, "_curate", curate)
    monkeypatch.setattr(seed, "_store", store)

    assert seed.seed([note], "http://localhost:19420", cfg)["facts_written"] == 1
    store.assert_called_once_with("http://localhost:19420", "One fact")
    checkpoint = tmp_path / ".cogito" / "seeded.json"
    before = checkpoint.read_bytes()
    note.write_text("Synthetic updated text for a local preview, with more characters.")
    assert seed.seed([note], "http://localhost:19420", cfg, dry_run=True)["chunks_read"] == 1
    assert checkpoint.read_bytes() == before
    assert check.call_count == 2
    curate.assert_called_once()
    out, err = capsys.readouterr()
    assert cfg["filter_endpoint"] not in out + err
