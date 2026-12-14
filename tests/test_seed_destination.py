"""Exercise durable seed destinations through HTTP and native storage."""

import json
import os
import shutil
import socket
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from fidelis import seed
from tests.test_store_budget_service import provider as provider
from tests.test_store_budget_service import request, service


def local_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return str(sock.getsockname()[1])


def test_seed_distinguishes_replacement_and_follows_restored_store(tmp_path, monkeypatch, provider):
    upstream, _ = provider
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    original = tmp_path / "original"
    restored = tmp_path / "restored"
    replacement = tmp_path / "replacement"
    note = tmp_path / "note.md"
    text = "The synthetic amber perimeter remains locked until 07:30."
    note.write_text(text)
    env = {
        "PATH": os.environ["PATH"],
        "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
        "HOME": str(home),
        "MEM0_DIR": str(home / "mem0"),
        "FIDELIS_PORT": local_port(),
        "COGITO_STORE_PATH": str(original),
        "FIDELIS_QUEUE_DIR": str(tmp_path / "queue"),
        "COGITO_USER_ID": "agent",
        "COGITO_EMBED_MODEL": "synthetic",
        "COGITO_LLM_MODEL": "synthetic",
        "COGITO_OLLAMA_URL": upstream,
        "MEM0_TELEMETRY": "False",
        "ANONYMIZED_TELEMETRY": "False",
        "FIDELIS_RETRIEVAL_TELEMETRY": "0",
    }
    with service(tmp_path, env) as base:
        destination, user = seed._check_server(base)
        assert user == "agent"
        assert seed.seed([note], base)["facts_written"] == 1
        assert seed.seed([note], base)["files_skipped"] == 1
        assert seed.seed([note], base, {"user_id": "wrong"})["errors"] == 1
        first = request(base, "/query", {"text": text})[1]["memories"]
        assert [item["text"] for item in first] == [text]

    shutil.copytree(original, restored)
    replacement_env = env | {"COGITO_STORE_PATH": str(replacement)}
    with service(tmp_path, replacement_env) as base:
        replacement_destination, _ = seed._check_server(base)
        assert replacement_destination != destination
        for route in ("store", "add"):
            stale = Request(
                base + f"/seed/{route}",
                data=json.dumps({"text": text}).encode(),
                headers={"Content-Type": "application/json", "Fidelis-Seed-Destination": destination},
            )
            with pytest.raises(HTTPError) as failure:
                urlopen(stale, timeout=5)
            with failure.value as response:
                assert response.code == 409
                assert "destination changed" in json.load(response)["error"]
        assert request(base, "/query", {"text": text})[1]["memories"] == []
        assert seed.seed([note], base)["facts_written"] == 1
        second = request(base, "/query", {"text": text})[1]["memories"]
        assert [item["text"] for item in second] == [text]
        assert second[0]["id"] != first[0]["id"]

    restored_env = env | {"FIDELIS_PORT": local_port(), "COGITO_STORE_PATH": str(restored)}
    with service(tmp_path, restored_env) as base:
        assert seed._check_server(base) == (destination, "agent")
        skipped = seed.seed([note], base)
        assert skipped["files_skipped"] == 1 and skipped["errors"] == 0
        reread = request(base, "/query", {"text": text})[1]["memories"]
        assert [(item["id"], item["text"]) for item in reread] == [(first[0]["id"], text)]

    different_collection = restored_env | {"COGITO_COLLECTION": "other_collection"}
    with service(tmp_path, different_collection) as base:
        assert seed._check_server(base)[0] != destination
        assert seed.seed([note], base)["facts_written"] == 1

    different_user = restored_env | {"COGITO_USER_ID": "other"}
    with service(tmp_path, different_user) as base:
        assert seed._check_server(base)[0] != destination
        assert seed.seed([note], base, {"user_id": "other"})["facts_written"] == 1
