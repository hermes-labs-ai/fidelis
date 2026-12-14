"""Check a 0.2.2 backup, migration to a specified candidate wheel, and rollback."""

from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import os
import platform
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

SOURCE = Path(__file__).resolve().parents[1] / "src"
MODEL = "nomic-embed-text"
DIGEST = "0a109f422b47e3a30ba2b10eca18548e944e8a23073ee3f3e947efcf3c45e59f"
TAILS = (
    "The emergency iris valve opens with a puzzlebrasscompass.",
    "The quasar logbook contains a violet finch signature.",
)
NOTES = ["The weather today is warm in this region. " * 1900 + tail for tail in TAILS]
CORRECTION = "The emergency iris valve now opens with a copper dial. Recorder's mark: Δ."


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def api(url, route, **data):
    request = urllib.request.Request(
        url + "/" + route,
        data=json.dumps(data).encode() if data else None,
        headers={"Content-Type": "application/json"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=30) as response:
        return json.load(response)


def clean_env(home):
    return {
        "PATH": os.environ["PATH"], "HOME": str(home), "TMPDIR": str(home),
        "MEM0_DIR": str(home / "mem0"), "FIDELIS_QUEUE_DIR": str(home / "queue"),
        "MEM0_TELEMETRY": "false", "ANONYMIZED_TELEMETRY": "false",
        "FIDELIS_RETRIEVAL_TELEMETRY": "0",
    }


def command(python, home, *args, local_source=False):
    env = clean_env(home)
    if local_source:
        env["PYTHONPATH"] = str(SOURCE)
    result = subprocess.run(
        [python, *args], env=env, cwd=home, text=True, capture_output=True, timeout=100,
    )
    require(result.returncode == 0, result.stderr.strip() or result.stdout.strip())
    return json.loads(result.stdout)


def identity(python, home, version):
    packages = command(
        python, home, "-I", "-c",
        "import fidelis, importlib.metadata as m, json, platform; "
        "print(json.dumps({'python':platform.python_version(), 'module':fidelis.__version__, "
        "**{p:m.version(p) for p in ('fidelis-memory','chromadb','mem0ai','ollama')}}))",
    )
    require(packages["module"] == packages["fidelis-memory"] == version, f"Expected {version}")
    return packages


@contextmanager
def server(python, home, store, model_url, version):
    home.mkdir()
    config = home / "config.json"
    config.write_text(json.dumps({"store_path": str(store), "ollama_url": model_url}))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    with (home / "server.log").open("w+") as log:
        process = subprocess.Popen(
            [python, "-I", "-m", "fidelis.server", "--config", str(config),
             "--host", "127.0.0.1", "--port", str(port)],
            cwd=home, env=clean_env(home), stdout=log, stderr=log,
        )
        try:
            deadline = time.monotonic() + 35
            while process.poll() is None and time.monotonic() < deadline:
                try:
                    health = api(url, "health")
                except urllib.error.URLError:
                    time.sleep(0.2)
                    continue
                require(health.get("version") == version, "Unexpected service version")
                api(url, "query", text="synthetic readiness", limit=1)
                yield lambda route, **data: api(url, route, **data)
                break
            else:
                log.seek(0)
                raise RuntimeError(f"{version} unavailable: {log.read()[-2000:]}")
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                    raise


def exercise(root, legacy, candidate, model_url, candidate_version):
    model_url = model_url.rstrip("/")
    url = urlsplit(model_url)
    require(
        url.scheme == "http" and ipaddress.ip_address(url.hostname or "").is_loopback
        and url.port and not (url.path or url.query or url.fragment or url.username),
        "Supply an explicit loopback Ollama URL",
    )
    models = api(model_url, "api/tags")["models"]
    require(
        any(m["model"] == MODEL + ":latest" and m["digest"] == DIGEST for m in models),
        "The pinned embedding model is missing",
    )
    versions = [identity(legacy, root, "0.2.2"), identity(candidate, root, candidate_version)]

    def corpus(*args):
        return command(sys.executable, root, "-m", "fidelis.cli", "corpus", *args, local_source=True)

    def inspect(store):
        return corpus(
            "inspect", "--store", store, "--collection", "cogito_memory", "--user-id", "agent",
        )["records"]

    def snapshot(store, name):
        return corpus("backup", "--store", store, "--output", root / name)

    def recover(backup, name):
        return corpus(
            "restore", "--backup", backup["backup"], "--output", root / name,
            "--expect-sha256", backup["sha256"],
        )["store"]

    legacy_store = root / "legacy store"
    with server(legacy, root / "legacy", legacy_store, model_url, "0.2.2") as call:
        writes = [call("store", text=text) for text in NOTES]
        require(all(r["status"] == "stored" for r in writes), "Legacy write failed")
        ids = [r["id"] for r in writes]
        prior_hits = [call("query", text=tail, limit=2)["memories"] for tail in TAILS]
    before = inspect(legacy_store)
    require(
        [r["id"] for r in before] == ids and [r["text"] for r in before] == NOTES,
        "Legacy inspection disagrees with the accepted records",
    )
    baseline = snapshot(legacy_store, "baseline-backup")
    upgraded = recover(baseline, "upgrade")
    backfill_args = (
        "-m", "fidelis.cli", "embedding-backfill", "--store", upgraded,
        "--collection", "cogito_memory", "--user-id", "agent", "--model", MODEL,
        "--model-digest", DIGEST, "--batch-size", "1", "--ollama-url", model_url,
    )
    plan = command(candidate, root, *backfill_args)
    batches = [
        command(candidate, root, *backfill_args, "--apply", "--expect-collection-id",
                plan["collection_id"])
        for _ in ids
    ]
    require(
        batches[0]["has_more"] and batches[-1]["coverage"] == "complete_proven_at_backfill",
        "Expected a partial batch followed by complete historical backfill",
    )
    span_counts = []
    with server(candidate, root / "candidate", upgraded, model_url, candidate_version) as call:
        for text, tail, record_id in zip(NOTES, TAILS, ids):
            hit = call("query", text=tail, limit=1)["memories"][0]
            require(hit["id"] == record_id and hit["text"] == text, "Wrong upgraded rank-one record")
            spans = hit.get("matched_spans", [])
            require(any(tail in span["text"] for span in spans), "Deep evidence span missing")
            require(
                all(span["text"] == text[span["start"]:span["end"]] for span in spans),
                "A returned span differs from the canonical slice",
            )
            span_counts.append(len(spans))
        write = call(
            "store", text=CORRECTION, source="synthetic:upgrade", supersedes=[ids[0]],
            event_at="2025-05-06", valid_from="2025-05-07",
        )
        require(write["status"] == "stored", "Candidate correction failed")
        corrected_id = write["id"]

    saved = snapshot(upgraded, "post-upgrade-backup")
    candidate_copy = recover(saved, "candidate-recovery")
    with server(candidate, root / "recovered", candidate_copy, model_url, candidate_version) as call:
        old = call("get", id=ids[0])
        fixed = call("get", id=corrected_id)
        unchanged = call("get", id=ids[1])
        require(
            old["text"] == NOTES[0] and old["temporal"]["status"] == "superseded"
            and [record["id"] for record in old["superseded_by"]] == [corrected_id]
            and fixed["text"] == CORRECTION and fixed["source"] == "synthetic:upgrade"
            and fixed["temporal"]["event_at"] == "2025-05-06T00:00:00Z"
            and fixed["temporal"]["valid_from"] == "2025-05-07T00:00:00Z"
            and [record["id"] for record in fixed["supersedes"]] == [ids[0]]
            and unchanged["text"] == NOTES[1],
            "Recovery changed original text, source metadata, or correction links",
        )
        hit = call("query", text=TAILS[1], limit=1)["memories"][0]
        require(
            hit["id"] == ids[1] and hit["text"] == NOTES[1]
            and any(TAILS[1] in span["text"] for span in hit.get("matched_spans", [])),
            "Recovery changed the long-tail recall result",
        )

    rollback = recover(baseline, "rollback")
    with server(legacy, root / "rolled-back", rollback, model_url, "0.2.2") as call:
        rollback_hits = [call("query", text=tail, limit=2)["memories"] for tail in TAILS]
    for before_ranked, after_ranked in zip(prior_hits, rollback_hits):
        # Legacy vectors can tie because these long records share a prefix.
        # Preserve the scores and result set before comparing any strict rank.
        require(
            len(before_ranked) == 2
            and sorted((row["text"], row["score"]) for row in before_ranked)
            == sorted((row["text"], row["score"]) for row in after_ranked),
            "Rollback changed the legacy recall set or scores",
        )
        if before_ranked[0]["score"] != before_ranked[1]["score"]:
            require(
                before_ranked[0]["text"] == after_ranked[0]["text"],
                "Rollback changed a legacy ranking with distinct scores",
            )
    restored = inspect(rollback)
    require(
        [(r["id"], r["text"], r["metadata"]) for r in restored]
        == [(r["id"], r["text"], r["metadata"]) for r in before],
        "Rollback changed retained records or payload metadata",
    )
    return {
        "schema": "fidelis-corpus-upgrade-v1",
        "platform": {"system": platform.system(), "machine": platform.machine()},
        "runtime_versions": versions,
        "model_digest": DIGEST,
        "legacy_ids": ids,
        "legacy_rank_one_matches": [hits[0]["text"] == text for hits, text in zip(prior_hits, NOTES)],
        "legacy_rollback_rank_one_matches": [
            hits[0]["text"] == text for hits, text in zip(rollback_hits, NOTES)
        ],
        "legacy_scores": [[hit["score"] for hit in hits] for hits in prior_hits],
        "backfill_checked": [batch["progress"]["checked"] for batch in batches],
        "candidate_rank_one_span_counts": span_counts,
        "candidate_correction": {
            "id": corrected_id, "supersedes": ids[0], "source": fixed["source"],
            "event_at": fixed["temporal"]["event_at"], "valid_from": fixed["temporal"]["valid_from"],
        },
        "candidate_recovered_tail_id": ids[1],
        "candidate_recovered_count": len(inspect(candidate_copy)),
        "rolled_back_ids": [r["id"] for r in restored],
        "backup_manifest_digests": {"before": baseline["sha256"], "after": saved["sha256"]},
        "proof_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-python", required=True)
    parser.add_argument("--candidate-python", required=True)
    parser.add_argument("--candidate-version", default="0.3.0rc2")
    parser.add_argument("--ollama-url", required=True)
    parser.add_argument("--scratch", required=True, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="fidelis-upgrade-", dir=args.scratch.resolve()) as root:
        report = exercise(
            Path(root), Path(args.legacy_python).absolute(), Path(args.candidate_python).absolute(),
            args.ollama_url, args.candidate_version,
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
