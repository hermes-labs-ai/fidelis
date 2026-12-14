"""Check the public stable and prerelease MCP bridges with separate daemons."""

from __future__ import annotations

import json
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path

ORIGINAL = "The spillway opens at 09:30. The inspector's mark is Δ."
CORRECTION = "The spillway opens at 11:55. The inspector's mark is Ω."
LEGACY_TOOLS = {"fidelis_health", "fidelis_orient", "fidelis_query", "fidelis_recall"}
CANDIDATE_TOOLS = {
    "fidelis_correct", "fidelis_get", "fidelis_health",
    "fidelis_recall", "fidelis_recent", "fidelis_store",
}


def request(port, route, **data):
    message = urllib.request.Request(
        f"http://127.0.0.1:{port}/{route}",
        data=json.dumps(data).encode() if data else None,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
        message, timeout=25,
    ) as result:
        return json.load(result)


@contextmanager
def service(python, home, model_url, version):
    home.mkdir()
    config = home / "config.json"
    config.write_text(json.dumps({"store_path": str(home / "store"), "ollama_url": model_url}))
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    env = {
        "HOME": str(home), "TMPDIR": str(home), "MEM0_DIR": str(home / "mem0"),
        "FIDELIS_QUEUE_DIR": str(home / "queue"), "FIDELIS_PORT": str(port),
        "MEM0_TELEMETRY": "false", "ANONYMIZED_TELEMETRY": "false",
        "FIDELIS_RETRIEVAL_TELEMETRY": "0",
    }
    with (home / "service.log").open("w+") as log, subprocess.Popen(
        [python, "-I", "-m", "fidelis.server", "--config", str(config), "--host", "127.0.0.1"],
        env=env, cwd=home, stdout=log, stderr=log,
    ) as server:
        try:
            deadline = time.monotonic() + 30
            while server.poll() is None and time.monotonic() < deadline:
                try:
                    health = request(port, "health")
                except urllib.error.URLError:
                    time.sleep(0.2)
                    continue
                assert health.get("version") == version, health
                yield port, env
                return
            raise RuntimeError("Fidelis did not answer the isolated readiness probe")
        except Exception as exc:
            log.seek(0)
            raise RuntimeError(
                f"{version} isolated MCP service failed: {exc}\n{log.read()[-8000:]}"
            ) from exc
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
                    raise


def bridge_check(python, home, model_url, version):
    with service(python, home, model_url, version) as (port, env), subprocess.Popen(
        [python.parent / "fidelis-mcp"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env, cwd=home,
    ) as bridge:
        next_id = 0

        def rpc(method, **params):
            nonlocal next_id
            next_id += 1
            message = {"jsonrpc": "2.0", "id": next_id, "method": method, "params": params}
            bridge.stdin.write(json.dumps(message) + "\n")
            bridge.stdin.flush()
            reply = json.loads(bridge.stdout.readline())
            assert reply.get("id") == next_id and "error" not in reply, reply
            return reply["result"]

        def call(name, **arguments):
            result = rpc("tools/call", name=name, arguments=arguments)
            assert not result.get("isError"), result
            return result["content"][0]["text"]

        try:
            init = rpc(
                "initialize", protocolVersion="2024-11-05",
                clientInfo={"name": "Ubuntu wheel verifier", "version": "1"}, capabilities={},
            )
            assert init["serverInfo"]["version"] == version, init
            bridge.stdin.write('{"jsonrpc":"2.0","method":"notifications/initialized"}\n')
            bridge.stdin.flush()
            tools = {tool["name"] for tool in rpc("tools/list")["tools"]}
            expected_tools = LEGACY_TOOLS if version == "0.2.2" else CANDIDATE_TOOLS
            assert tools == expected_tools, tools
            if version == "0.2.2":
                seed = request(port, "store", text=ORIGINAL)
                assert seed["status"] == "stored", seed
                retrieved = call("fidelis_query", query=ORIGINAL, limit=1)
                assert ORIGINAL in retrieved, retrieved
                return {"version": version, "tools": sorted(tools), "verified_id": seed["id"]}

            stored = call("fidelis_store", text=ORIGINAL, source="synthetic:ubuntu")
            record_id = re.search(r"[0-9a-f-]{36}", stored)
            assert record_id and stored.startswith("stored"), stored
            original_id = record_id[0]
            hit = call("fidelis_recall", query=ORIGINAL, limit=1)
            assert ORIGINAL in hit and original_id in hit, hit
            repeated = call("fidelis_store", text=ORIGINAL, source="synthetic:ubuntu")
            assert repeated.startswith("already stored") and original_id in repeated, repeated
            independent = call("fidelis_store", text=ORIGINAL, source="synthetic:independent")
            source_id = re.search(r"[0-9a-f-]{36}", independent)
            assert source_id and source_id[0] != original_id and independent.startswith("stored"), independent
            source_record = request(port, "get", id=source_id[0])
            assert source_record["text"] == ORIGINAL and source_record["source"] == "synthetic:independent"
            corrected = call("fidelis_correct", id=original_id, text=CORRECTION)
            new_id = re.search(r"[0-9a-f-]{36}", corrected)
            assert new_id and new_id[0] != original_id and corrected.startswith("corrected"), corrected
            chain = call("fidelis_get", id=original_id)
            assert all(value in chain for value in (ORIGINAL, CORRECTION, "superseded", new_id[0])), chain
            return {
                "version": version, "tools": sorted(tools), "verified_id": original_id,
                "correction_id": new_id[0], "exact_text_and_chain": True,
                "separate_source_id": source_id[0], "same_source_retry_verified": True,
            }
        finally:
            bridge.stdin.close()
            try:
                bridge.wait(timeout=8)
            except subprocess.TimeoutExpired:
                bridge.kill()
                bridge.wait()
                raise


def main():
    old, candidate, model_url, scratch, candidate_version = sys.argv[1:]
    with tempfile.TemporaryDirectory(prefix="stdio-release-", dir=scratch) as space:
        result = [
            bridge_check(Path(old), Path(space) / "stable", model_url, "0.2.2"),
            bridge_check(Path(candidate), Path(space) / "candidate", model_url, candidate_version),
        ]
    print(json.dumps({"schema": "fidelis-ubuntu-stdio-v1", "releases": result}, indent=2))


if __name__ == "__main__":
    main()
