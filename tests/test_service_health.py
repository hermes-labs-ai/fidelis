"""Queue availability is part of readiness, independent of replay policy."""
import io
import json
import os
import threading
import time
from unittest.mock import MagicMock, Mock, patch

import pytest

from fidelis import degrade, server, watch_cmd
from tests.loopback_service import isolated_service, tool_text
from tests.test_liveness_endpoint import _handler, _invoke_get

NOTE = "The kestrel gateway signs manifests with a cobalt key."
DEAD = "1 accepted note could not be saved completely"


def _pressure(health):
    def respond(*args, **kwargs):
        return io.BytesIO(json.dumps(health).encode())

    with patch("urllib.request.urlopen", side_effect=respond), patch("time.sleep"):
        return watch_cmd._server_pressure()


@pytest.fixture
def queue(tmp_path, monkeypatch):
    root = tmp_path / "queue"
    monkeypatch.setenv("FIDELIS_QUEUE_DIR", str(root))
    (root / "dead").mkdir(parents=True)
    return root


def _store():
    memory = MagicMock()
    memory.vector_store.collection.count.return_value = 5
    memory.vector_store.search.return_value = []
    memory.embedding_model.embed.return_value = [0.0]
    return memory


def _settled(handler):
    deadline = time.monotonic() + 3
    while True:
        health = _invoke_get(handler, "/health")
        if not health.get("probe_refreshing"):
            return health
        assert time.monotonic() < deadline
        time.sleep(0.01)


@pytest.mark.parametrize("missing", ["O_DIRECTORY", "O_NOFOLLOW", "directory_fds"])
def test_path_inventory_without_directory_apis(queue, monkeypatch, missing):
    class Platform:
        def __getattr__(self, name):
            if name == missing:
                raise AttributeError(name)
            return getattr(os, name)

    monkeypatch.setattr(server, "os", Platform())
    if missing == "directory_fds":
        monkeypatch.setattr(server, "_QUEUE_DIRECTORY_FDS", False, raising=False)
    monkeypatch.setattr(server, "store_stats", lambda *args: {"current": 5})
    handler = _handler(_store())
    assert _settled(handler)["status"] == "ok"

    (queue / "pending.json").write_text("{}")
    (queue / "dead" / "retired.json").write_text("{}")
    assert _invoke_get(handler, "/capabilities")["readiness"] == "degraded"
    assert _invoke_get(handler, "/live")["status"] == "alive"
    for report in (_settled(handler), _invoke_get(handler, "/stats")):
        assert (report["queued"], report["dead_letter"]) == (1, 1)

    for name, expected in (("queued_count", (None, 1)), ("dead_count", (1, None))):
        with patch.object(server, name, side_effect=PermissionError("private path")) as count:
            health = _settled(handler)
            assert health["write_available"] is False and _pressure(health)[0]
            for report in (health, _invoke_get(handler, "/stats")):
                assert (report["queued"], report["dead_letter"]) == expected
                assert "private path" not in json.dumps(report)
            count.assert_called_with()


@pytest.mark.parametrize("loaded", [False, True])
@pytest.mark.parametrize("pending, dead", [(0, 0), (1, 0), (0, 1), (2, 2)])
def test_readiness_does_not_expose_the_source(queue, loaded, pending, dead):
    for folder, count in ((queue, pending), (queue / "dead", dead)):
        for n in range(count):
            (folder / f"{n}.json").write_text(json.dumps({"id": str(n), "text": NOTE, "user_id": "agent"}))
    holder = server.MemoryHolder({})
    if loaded:
        holder._memory = _store()
    else:
        holder.get = Mock(side_effect=AssertionError("unexpected lazy store load"))
    handler = _handler(holder)
    readiness = "degraded" if pending or dead else "ok"
    health = _settled(handler)
    assert health["status"] == readiness
    assert health["store_loaded"] == loaded
    assert health["count"] == (5 if loaded else -1)
    assert (health["queued"], health["dead_letter"]) == (pending, dead)
    assert bool(health["problems"]) == bool(pending or dead)
    assert bool(health.get("dead_letter_note")) == bool(dead)
    assert health["queue_only"] is bool(pending or dead)
    assert _pressure(health) == (False, pending)
    assert "cobalt" not in json.dumps(health)
    assert _invoke_get(handler, "/capabilities")["readiness"] == readiness
    assert _invoke_get(handler, "/live")["status"] == "alive"
    if loaded:
        assert health["capabilities"]["readiness"] == readiness
    else:
        holder.get.assert_not_called()


@pytest.mark.parametrize("folder, field", [("", "queued"), ("dead", "dead_letter")])
@pytest.mark.parametrize("kind", ["directory", "symlink", "unreadable"])
def test_inaccessible_record_blocks_writes(queue, folder, field, kind):
    source = queue / folder / "sensitive.json"
    if kind == "directory":
        source.mkdir()
    elif kind == "symlink":
        source.symlink_to("missing")
    else:
        source.write_text("{}")
        source.chmod(0)
        if os.access(source, os.R_OK):
            pytest.skip("process can still read the record")
    holder = server.MemoryHolder({})
    holder._memory = _store()
    handler = _handler(holder)
    health = _settled(handler)
    assert health[field] is None and health["write_available"] is False
    assert health["status"] == _invoke_get(handler, "/capabilities")["readiness"] == "degraded"
    assert "sensitive" not in json.dumps(health)
    assert _pressure(health)[0] and not health["queue_only"]


@pytest.mark.parametrize("during", [False, True])
def test_retargeted_queue_cannot_hide_retained_records(queue, tmp_path, monkeypatch, during):
    link = tmp_path / "configured"
    link.symlink_to(queue, target_is_directory=True)
    monkeypatch.setenv("FIDELIS_QUEUE_DIR", str(link))
    holder = server.MemoryHolder({})
    holder._memory = _store()
    holder._memory._fidelis_budget = server.StoreBudget(tmp_path / "store", link)
    (queue / "pending.json").write_text("{}")
    (queue / "dead" / "retired.json").write_text("{}")
    monkeypatch.setattr(server, "store_stats", lambda *args: {"current": 5})
    handler = _handler(holder)
    health = _settled(handler)
    assert (health["queued"], health["dead_letter"]) == (1, 1)
    other = tmp_path / "empty"
    other.mkdir()
    count = server.queued_count

    def retarget(*args):
        link.unlink()
        link.symlink_to(other, target_is_directory=True)
        return count(*args)

    with monkeypatch.context() as patch_count:
        if during:
            patch_count.setattr(server, "queued_count", retarget)
        else:
            retarget()
        for endpoint in ("/health", "/stats"):
            result = _invoke_get(handler, endpoint)
            assert result["queued"] is None and result["dead_letter"] is None
    moved = _settled(handler)
    assert moved["status"] == "degraded" and moved["write_available"] is False
    assert _pressure(moved) == (True, -1)
    assert _invoke_get(handler, "/capabilities")["readiness"] == "degraded"
    assert _invoke_get(handler, "/live")["status"] == "alive"
    link.unlink()
    link.symlink_to(queue, target_is_directory=True)
    restored = _settled(handler)
    assert (restored["queued"], restored["dead_letter"]) == (1, 1)


@pytest.mark.parametrize("dead", [False, True])
@pytest.mark.parametrize("mode", ["managed", "unmanaged", "cold"])
def test_inventory_cannot_switch_queues_temporarily(queue, tmp_path, monkeypatch, dead, mode):
    link = tmp_path / "configured"
    link.symlink_to(queue, target_is_directory=True)
    monkeypatch.setenv("FIDELIS_QUEUE_DIR", str(link))
    other = tmp_path / "empty"
    other.mkdir()
    memory = _store()
    if mode == "managed":
        memory._fidelis_budget = server.StoreBudget(tmp_path / "store", link)
    service = server.MemoryHolder({}) if mode == "cold" else memory
    handler = _handler(service)
    monkeypatch.setattr(server, "store_stats", lambda *args: {"current": 5})
    folder = queue / "dead" if dead else queue
    total = 1 if dead else watch_cmd.HEALTH_QUEUE_PAUSE
    for index in range(total):
        (folder / f"{index}.json").write_text("{}")
    name = "dead_count" if dead else "queued_count"
    count = getattr(server, name)

    def during_count(*args):
        link.unlink()
        link.symlink_to(other, target_is_directory=True)
        try:
            return count(*args)
        finally:
            link.unlink()
            link.symlink_to(queue, target_is_directory=True)

    monkeypatch.setattr(server, name, during_count)
    field = "dead_letter" if dead else "queued"
    health = _settled(handler)
    if mode == "cold":
        assert not service.ready
        service._memory = memory  # A later stats request can load the store.
    assert health[field] == _invoke_get(handler, "/stats")[field] == total
    assert health["status"] == "degraded"
    assert _pressure(health)[0] is (not dead)


@pytest.mark.parametrize("dead", [False, True])
def test_temporary_directory_swap_cannot_clear_inventory(queue, tmp_path, monkeypatch, dead):
    memory = _store()
    memory._fidelis_budget = server.StoreBudget(tmp_path / "store", queue)
    service = _handler(memory)
    folder = queue / "dead" if dead else queue
    total = 1 if dead else watch_cmd.HEALTH_QUEUE_PAUSE
    for index in range(total):
        (folder / f"{index}.json").write_text("{}")
    name = "dead_count" if dead else "queued_count"
    count = getattr(server, name)
    observed = []

    def during_count(*args):
        original = folder.rename(tmp_path / "original")
        folder.mkdir()
        try:
            value = count(*args)
            observed.append(value)
            return value
        finally:
            folder.rmdir()
            original.rename(folder)

    monkeypatch.setattr(server, name, during_count)
    health = _settled(service)
    assert observed and set(observed) == {total}
    assert health["status"] == "degraded"
    assert health["dead_letter" if dead else "queued"] in (None, total)
    assert _pressure(health)[0] or dead


def test_replaced_managed_queue_needs_a_fresh_binding(queue, tmp_path, monkeypatch):
    monkeypatch.setattr(server, "store_stats", lambda *args: {"current": 5})

    def start():
        memory = _store()
        memory._fidelis_budget = server.StoreBudget(tmp_path / "store", queue)
        return _handler(memory)

    handler = start()
    (queue / "pending.json").write_text("{}")
    assert _settled(handler)["queued"] == 1
    original = queue.rename(tmp_path / "original")
    queue.mkdir()
    for endpoint in ("/health", "/stats"):
        report = _invoke_get(handler, endpoint)
        assert report["queued"] is None and report["dead_letter"] is None
    report = _settled(handler)
    assert _pressure(report) == (True, -1)
    assert "Restart" in " ".join(report["problems"])
    assert _invoke_get(handler, "/capabilities")["readiness"] == "degraded"
    # The old process recognizes its own directory when restored.
    queue.rmdir()
    original.rename(queue)
    assert _settled(handler)["queued"] == 1
    assert _settled(start())["queued"] == 1
    # After a deliberate move, a new process can bind a new directory.
    queue.rename(original)
    fresh = _settled(start())
    assert fresh["status"] == "ok" and fresh["queued"] == 0
    assert (original / "pending.json").exists()


@pytest.mark.parametrize("cold", [False, True])
def test_broken_queue_parent_is_not_an_empty_queue(tmp_path, monkeypatch, cold):
    storage = tmp_path / "storage"
    link = tmp_path / "alias"
    link.symlink_to(storage, target_is_directory=True)
    root = link / "nested" / "queue"
    monkeypatch.setenv("FIDELIS_QUEUE_DIR", str(root))
    service = server.MemoryHolder({}) if cold else _store()
    handler = _handler(service)
    broken = _settled(handler)
    assert broken["status"] == "degraded" and _pressure(broken) == (True, -1)
    assert broken["queued"] is None and broken["dead_letter"] is None
    storage.mkdir()
    recovered = _settled(handler)
    assert not root.exists() and recovered["status"] == "ok"
    assert recovered["queued"] == recovered["dead_letter"] == 0
    if cold:
        assert not service.ready


@pytest.mark.parametrize("fallback", [False, True])
def test_absent_cold_queue_is_empty_without_creation(tmp_path, monkeypatch, fallback):
    if fallback:
        monkeypatch.setattr(server, "_QUEUE_DIRECTORY_FDS", False)
    root = tmp_path / "absent"
    monkeypatch.setenv("FIDELIS_QUEUE_DIR", str(root))
    holder = server.MemoryHolder({})
    health = _settled(_handler(holder))
    assert not holder.ready and not root.exists()
    assert health["status"] == "ok" and (health["queued"], health["dead_letter"]) == (0, 0)
    tmp_path.chmod(0o555)
    try:
        if not os.access(tmp_path, os.W_OK):
            unavailable = _settled(_handler(holder))
            assert _pressure(unavailable) == (True, -1)
            assert not root.exists() and not holder.ready
    finally:
        tmp_path.chmod(0o700)


@pytest.mark.parametrize("dead", [False, True])
@pytest.mark.parametrize("cold", [False, True])
@pytest.mark.parametrize("fallback", [False, True])
def test_read_only_queue_preserves_counts_and_pauses_import(queue, dead, cold, fallback, monkeypatch):
    if fallback:
        monkeypatch.setattr(server, "_QUEUE_DIRECTORY_FDS", False)
    folder = queue / "dead" if dead else queue
    holder = server.MemoryHolder({})
    if not cold:
        holder._memory = _store()
    handler = _handler(holder)
    folder.chmod(0o555)
    try:
        if os.access(folder, os.W_OK):
            pytest.skip("process can still write to the directory")
        health = _settled(handler)
        assert (health["queued"], health["dead_letter"]) == (0, 0)
        assert health["status"] == _invoke_get(handler, "/capabilities")["readiness"] == "degraded"
        assert health["write_available"] is False and _pressure(health) == (True, 0)
        assert "read-only" in " ".join(health["problems"])
        assert _invoke_get(handler, "/live")["status"] == "alive"
        assert holder.ready is not cold
    finally:
        folder.chmod(0o700)
    assert _settled(handler)["status"] == "ok"


def test_inaccessible_queue_parent(queue):
    (queue / "pending.json").write_text("{}")
    (queue / "dead" / "retired.json").write_text("{}")
    parent = queue.parent
    mode = parent.stat().st_mode
    parent.chmod(0o400)
    try:
        if os.access(parent, os.X_OK):
            pytest.skip("process can still search the parent")
        health = _settled(_handler(_store()))
        assert health["queued"] is None and health["dead_letter"] is None
        assert _pressure(health) == (True, -1)
    finally:
        parent.chmod(mode)


def test_inaccessible_metadata_cannot_look_like_an_empty_queue(queue, monkeypatch):
    folder_type = type(queue)
    real = folder_type.stat

    def denied(folder, **kwargs):
        if folder == queue:
            raise PermissionError("simulated metadata failure")
        return real(folder, **kwargs)

    monkeypatch.setattr(folder_type, "stat", denied)
    health = _settled(_handler(_store()))
    assert health["queued"] is None and health["status"] == "degraded"
    assert _pressure(health) == (True, -1)


def test_unfinished_retirement_does_not_report_conflicting_states(queue):
    source = queue / "source.json"
    source.write_text(json.dumps({"id": "accepted", "text": NOTE, "user_id": "agent"}))
    retired = queue / "dead" / source.name
    retired.hardlink_to(source)
    handler = _handler(_store())
    interrupted = _settled(handler)
    assert interrupted["status"] == "degraded" and _pressure(interrupted)[0]
    assert interrupted["queued"] is None and interrupted["dead_letter"] is None
    assert not interrupted["queue_only"] and "dead_letter_note" not in interrupted
    assert "unfinished moves" in " ".join(interrupted["problems"])
    source.unlink()
    settled = _settled(handler)
    assert (settled["queued"], settled["dead_letter"]) == (0, 1)
    assert not _pressure(settled)[0]


def test_held_admission_is_not_ready(queue):
    holder = server.MemoryHolder({})
    holder._memory = _store()
    holder._memory._fidelis_budget = server.UnavailableBudget()
    handler = _handler(holder)
    health = _settled(handler)
    assert health["write_available"] is False and _pressure(health)[0]
    assert health["status"] == _invoke_get(handler, "/capabilities")["readiness"] == "degraded"
    assert "cannot accept" in " ".join(health["problems"])


def test_move_during_inventory_is_counted_once(queue, monkeypatch):
    source = queue / "note.json"
    source.write_text("{}")
    count = server.queued_count

    def count_then_retire(*args):
        result = count(*args)
        if source.exists():
            source.rename(queue / "dead" / source.name)
        return result

    monkeypatch.setattr(server, "queued_count", count_then_retire)
    health = _settled(_handler(_store()))
    assert (health["queued"], health["dead_letter"]) == (0, 1)


@pytest.mark.parametrize("endpoint", ["/health", "/stats"])
def test_moves_in_dead_recheck_an_uncertain_inventory(queue, monkeypatch, endpoint):
    dead = queue / "dead"
    first, second = queue / "a.json", queue / "b.json"
    first.write_text("{}")
    second.write_text("{}")
    (dead / second.name).hardlink_to(second)
    initial = queue.stat()
    listdir = os.listdir
    inventory = degrade._inventory_sources
    moved = False

    def switch(fd):
        nonlocal moved
        for name in inventory(fd):
            yield name
            if not moved and os.path.samestat(initial, os.fstat(fd)):
                assert name == first.name
                # Retire the first note and restore the second. There are
                # never two independent pending names during this scan.
                (dead / first.name).hardlink_to(first)
                (dead / second.name).unlink()
                os.utime(dead, (1, 1))
                assert initial.st_mtime_ns == queue.stat().st_mtime_ns
                moved = True

    monkeypatch.setattr(os, "listdir", lambda path=".": sorted(listdir(path)))
    monkeypatch.setattr(degrade, "_inventory_sources", switch)
    monkeypatch.setattr(server, "store_stats", lambda *args: {"current": 5})
    result = _invoke_get(_handler(_store()), endpoint)
    assert moved and (result["queued"], result["dead_letter"]) == (None, None)


def test_continuous_change_returns_unknown_counts(queue, monkeypatch):
    calls = Mock(side_effect=range(100))
    monkeypatch.setattr(server, "dead_count", calls)
    health = _invoke_get(_handler(_store()), "/health")
    assert calls.call_count <= 5
    assert health["queued"] is None and health["inventory_changing"]
    assert health["status"] == "degraded" and _pressure(health) == (True, -1)


@pytest.mark.parametrize("failed, field", [("queued_count", "queued"), ("dead_count", "dead_letter")])
def test_missing_inventory_is_not_reported_as_zero(queue, monkeypatch, failed, field):
    monkeypatch.setattr(server, failed, Mock(side_effect=PermissionError("sensitive path")))
    monkeypatch.setattr(server, "store_stats", lambda *args: {"current": 5})
    handler = _handler(_store())
    health = _settled(handler)
    assert health[field] is None and health["status"] == "degraded"
    assert health["write_available"] is False and _pressure(health)[0]
    assert "sensitive path" not in json.dumps(health)
    assert _invoke_get(handler, "/stats")[field] is None
    assert _invoke_get(handler, "/live")["status"] == "alive"


@pytest.mark.parametrize("change, expected", [
    (dict(problems=[DEAD]), (False, 0)),
    (dict(problems=[DEAD], search_error="Ollama is unreachable"), (True, 0)),
    (dict(queued=None), (True, -1)),
    (dict(count=-1), (True, 0)),
    (dict(dead_letter=None), (True, 0)),
    (dict(store_loaded=False, write_available=False, status="ok", dead_letter=0), (False, 0)),
    (dict(queued=199, dead_letter=1, problems=[DEAD]), (False, 199)),
    (dict(queued=200, dead_letter=1, problems=[DEAD]), (True, 200)),
    (dict(probe_refreshing=True, dead_letter=1, problems=[DEAD]), (True, 0)),
    (dict(write_available=False, dead_letter=1, problems=[DEAD]), (True, 0)),
    (dict(status="unavailable", problems=[DEAD]), (True, 0)),
    (dict(dead_letter=0, problems=["Unexpected failure"]), (True, 0)),
    (dict(queued=1, dead_letter=0, problems=["Unexpected failure"]), (True, 1)),
    (dict(dead_letter=1, problems=[DEAD, "Unexpected failure"]), (True, 0)),
    (dict(dead_letter=1, problems=[DEAD], queue_only=False), (True, 0)),
    (dict(queued=False), (True, -1)),
])
def test_import_pressure(change, expected):
    health = dict(version="candidate", status="degraded", count=0, queued=0,
                  store_loaded=True, write_available=True, problems=[])
    assert _pressure({**health, **change}) == expected


def test_old_service_keeps_degraded_pressure():
    assert _pressure({"status": "degraded", "queued": 2}) == (True, 2)
    assert _pressure({"status": "ok", "queued": 2}) == (False, 2)
    assert _pressure({"status": "ok", "queued": 2, "probe_refreshing": True}) == (True, 2)


def test_probe_can_finish_during_a_slow_inventory(queue, monkeypatch):
    """A 150 ms scan and the 100 ms poll delay can outlast a 200 ms cache."""
    (queue / "dead" / "retained.json").write_text("{}")
    monkeypatch.setenv("FIDELIS_HEALTH_CACHE_TTL_SECS", "0.2")
    memory = _store()
    handler = _handler(memory)
    pending = []
    start = threading.Thread.start
    now = time.time()

    def schedule(thread):
        if thread.name == "fidelis-health-refresh":
            pending.append(thread.run)
        else:
            start(thread)

    def scan(*args):
        nonlocal now
        # Finish the worker during the scan without sleeping on a real clock.
        now += 0.01
        if pending:
            pending.pop()()
        now += 0.14
        return 0

    monkeypatch.setattr(time, "time", lambda: now)
    monkeypatch.setattr(threading.Thread, "start", schedule)
    monkeypatch.setattr(server, "queued_count", scan)
    health = _invoke_get(handler, "/health")
    assert not health["probe_refreshing"] and health["count"] == 5
    assert 0.13 < health["probe_age_s"] < 0.15
    assert health["queue_only"] and not _pressure(health)[0]
    assert memory.vector_store.collection.count.call_count == 1


def test_watcher_observes_completed_short_probe(monkeypatch):
    elapsed = 0.0

    def advance(seconds):
        nonlocal elapsed
        elapsed += seconds

    def respond(*args, **kwargs):
        # A completed 10 ms check expires after another 200 ms.
        busy = not (0.01 <= elapsed < 0.21)
        data = dict(queued=0, status="degraded" if busy else "ok", probe_refreshing=busy)
        return io.BytesIO(json.dumps(data).encode())

    monkeypatch.setattr("time.sleep", advance)
    monkeypatch.setattr("urllib.request.urlopen", respond)
    assert watch_cmd._server_pressure() == (False, 0)
    assert 0.01 <= elapsed < 0.21


def test_dead_letter_only_does_not_block_next_batch(queue, monkeypatch):
    (queue / "dead" / "retained.json").write_text("{}")
    health = _settled(_handler(_store()))
    assert health["status"] == "degraded" and health["dead_letter"] == 1
    pressure = [_pressure(health), _pressure({**health, "search_error": "search_failing"})]
    monkeypatch.setattr(watch_cmd, "_server_pressure", lambda: observed)
    monkeypatch.setattr(watch_cmd, "_file_hash", lambda path: "content")
    monkeypatch.setattr(watch_cmd, "_ingest_file", lambda *args: (True, 1))
    paths = [queue / f"{i}.md" for i in range(watch_cmd.INGEST_BATCH_SIZE + 1)]
    with patch.object(watch_cmd.time, "sleep") as pause:
        for blocked, observed in enumerate(pressure):
            ingested, _ = watch_cmd._ingest_with_backpressure(paths, {}, False, 10000)
            assert ingested == len(paths) - int(blocked)
            assert pause.call_count == int(blocked)


def _health(api):
    code, body = api.get("/health")
    assert code == 200
    return body


def _check_clients(api, expected):
    for name in ("health", "doctor"):
        result = api.cli(name)
        assert result.returncode == 1 and "is ready" not in result.stdout
        assert expected in (result.stderr if name == "doctor" else result.stdout)


def test_dead_letter_reaches_all_clients(tmp_path):
    with isolated_service(tmp_path) as (api, _):
        assert api.post("/store", {"text": "An ordinary note."})[0] == 200
        dead = api.queue / "dead"
        dead.mkdir(exist_ok=True)
        (dead / "retained.json").write_text(json.dumps({"id": "held", "text": NOTE, "user_id": "agent"}))
        health = _health(api)
        assert health["status"] == "degraded" and health["dead_letter"] == 1
        message = health["dead_letter_note"]
        assert "could not be saved" in message and "cobalt" not in json.dumps(health)
        assert api.get("/stats")[1]["dead_letter"] == 1
        assert api.get("/capabilities")[1]["readiness"] == "degraded"
        _check_clients(api, "could not be saved")
        report = tool_text(api.mcp(("fidelis_health", {}))[0])
        assert "could not be saved" in report and "dead_letter: 1" in report and "cobalt" not in report


def test_unknown_record_reaches_health_and_doctor(tmp_path):
    with isolated_service(tmp_path) as (api, _):
        assert api.post("/store", {"text": "Warm the store first."})[0] == 200
        for folder, field in (("", "queued"), ("dead", "dead_letter")):
            entry = api.queue / folder / "incomplete.json"
            entry.mkdir(parents=True)
            try:
                health = _health(api)
                assert health[field] is None and _pressure(health)[0]
                _check_clients(api, "cannot be read")
            finally:
                entry.rmdir()


def test_failed_store_pauses_import(tmp_path):
    with isolated_service(tmp_path, start=False) as (api, _):
        api.store.mkdir(parents=True, exist_ok=True)
        (api.store / "chroma.sqlite3").write_bytes(b"this is not a database" * 100)
        api.start()
        api.post("/query", {"text": NOTE})
        health = _health(api)
        assert health["status"] == "degraded"
        assert "store could not be opened" in " ".join(health["problems"])
        assert api.get("/capabilities")[1]["readiness"] == "degraded"
    assert _pressure(health)[0] is True


@pytest.mark.parametrize("mode", [0, 0o400])
def test_unreadable_dead_letters_degrade_health(tmp_path, mode):
    with isolated_service(tmp_path) as (api, _):
        assert api.post("/store", {"text": "Warm the store first."})[0] == 200
        dead = api.queue / "dead"
        dead.mkdir(parents=True)
        if mode:
            (dead / "1-note.json").write_text("{}")
        dead.chmod(mode)
        try:
            if os.access(dead, os.R_OK | os.X_OK):
                pytest.skip("process can still read and search the directory")
            health = _health(api)
            assert health["status"] == "degraded" and health["dead_letter"] is None
            assert "could not be saved" in " ".join(health["problems"])
            _check_clients(api, "cannot be read")
        finally:
            dead.chmod(0o700)
        if mode:
            assert _health(api)["dead_letter"] == 1
        else:
            deadline = time.monotonic() + 5
            while _health(api)["status"] != "ok":
                assert time.monotonic() < deadline
                time.sleep(0.05)
