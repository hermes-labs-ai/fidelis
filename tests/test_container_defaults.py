"""Regression guard for the Compose stack's host exposure."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest


REPOSITORY = Path(__file__).resolve().parents[1]


def test_compose_publishes_only_on_loopback():
    docker = shutil.which("docker")
    if docker is None:
        pytest.skip("Docker CLI is not installed")

    version = subprocess.run(
        [docker, "compose", "version"], capture_output=True, timeout=10, check=False
    )
    if version.returncode:
        pytest.skip("Docker Compose CLI is not installed")

    config = subprocess.run(
        [docker, "compose", "config", "--format", "json"],
        cwd=REPOSITORY,
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    services = json.loads(config.stdout)["services"]
    for name, port in (("fidelis-server", 19420), ("ollama", 11434)):
        assert [
            (entry["host_ip"], int(entry["published"]), entry["target"])
            for entry in services[name]["ports"]
        ] == [("127.0.0.1", port, port)]

    assert services["fidelis-server"]["environment"]["COGITO_OLLAMA_URL"] == "http://ollama:11434"
