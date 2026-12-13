"""Exercise the standalone example without downloading code or contacting Ollama."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1] / "examples" / "landscape"


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def adapter(monkeypatch, tmp_path):
    base = ModuleType("memory_bench.adapters.base")
    base.MemoryAdapter = object
    base.MissingDependency = ImportError
    base.session_text = lambda session: session
    monkeypatch.setitem(sys.modules, base.__name__, base)
    instance = load("fidelis_adapter").Fidelis()
    instance._scratch = tmp_path
    return instance


def test_failed_server_start_removes_its_own_store(adapter, monkeypatch, tmp_path):
    marker = tmp_path / "keep"
    marker.touch()
    monkeypatch.setattr("subprocess.Popen", Mock(side_effect=OSError("failed")))
    with pytest.raises(OSError, match="failed"):
        adapter.reset("one")
    assert list(tmp_path.iterdir()) == [marker]
    assert adapter._process is None


@pytest.mark.parametrize(
    "status,degraded,queued",
    [
        ("queued", False, 1),
        ("stored", True, 0),
        ("stored", False, 1),
    ],
)
def test_failed_writes_abort_the_replay(adapter, status, degraded, queued):
    adapter._check = Mock()
    adapter._request = Mock(
        return_value={
            "status": status,
            "degraded": degraded,
            "queued_total": queued,
        }
    )
    with pytest.raises(RuntimeError, match="synchronously"):
        adapter.ingest("one", ["turn"], ("user", "assistant"))


def test_degraded_reads_are_not_empty_hits(adapter):
    adapter._check = Mock()
    adapter._request = Mock(side_effect=[{"memories": []}, {"status": "degraded", "queued": 0}])
    with pytest.raises(RuntimeError, match="degraded"):
        adapter.retrieve("one", "query", 3)


def test_fetch_rejects_a_different_revision(tmp_path, monkeypatch):
    git = Mock(side_effect=["", "", "other"])
    monkeypatch.setattr("subprocess.check_output", git)
    with pytest.raises(RuntimeError, match="revision"):
        load("replay").fetch_harness(tmp_path)
    assert git.call_count == 3


@pytest.mark.parametrize("response", [[], ["turn"], ["other"], ["turn"] * 4, None])
def test_retrieval_bounds_and_cleanup(response):
    system = Mock()
    system.retrieve.return_value = response
    conv = SimpleNamespace(sessions=["session"], speakers=("a", "b"), id="c")
    q = SimpleNamespace(id="q", conversation_id="c", text="query", date="")
    ds = SimpleNamespace(conversations={"c": conv}, questions=[q])
    replay = load("replay")
    if response in ([], ["turn"]):
        assert replay.retrieve(system, ds, ["turn"]) == {"q": response}
    else:
        with pytest.raises(ValueError):
            replay.retrieve(system, ds, ["turn"])
    system.teardown.assert_called_once()
    assert [call[0] for call in system.method_calls] == [
        "setup",
        "reset",
        "ingest",
        "flush",
        "retrieve",
        "teardown",
    ]


def test_missing_embedding_model_stops_before_startup(adapter, tmp_path, monkeypatch):
    from io import BytesIO

    monkeypatch.setenv("FIDELIS_BENCH_SCRATCH", str(tmp_path))
    monkeypatch.setitem(adapter.setup.__globals__, "version", lambda _: "0.2.0")
    monkeypatch.setattr("shutil.which", lambda _: "/usr/bin/lsof")
    adapter._opener = Mock()
    adapter._opener.open.return_value = BytesIO(b'{"models":[{"name":"other","digest":"abc"}]}')
    with pytest.raises(ImportError, match="nomic-embed-text"):
        adapter.setup()
    adapter._opener.open.assert_called_once_with("http://127.0.0.1:11434/api/tags", timeout=5)
    assert adapter._process is None
