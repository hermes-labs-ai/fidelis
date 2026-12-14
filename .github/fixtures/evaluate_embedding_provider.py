"""Measure two real providers through the same unmodified Fidelis RC2 wheel."""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib.metadata import version
from pathlib import Path

from verify_mcp_ubuntu import request, service

TAG = "nomic-embed-text:latest"
FAST_MODEL = "nomic-ai/nomic-embed-text-v1.5-Q"
FAST_REPO = "nomic-ai/nomic-embed-text-v1.5"
FAST_REVISION = "e9b6763023c676ca8431644204f50c2b100d9aab"
OLLAMA_DIGEST = "0a109f422b47e3a30ba2b10eca18548e944e8a23073ee3f3e947efcf3c45e59f"
RC = "0.3.0rc2"
LIMIT = 5
BATCH_LIMIT = 16
MATCHED_TOKEN_LIMIT = 2048
FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
         "onnx/model_quantized.onnx")
PREFIX = (
    "The monthly facilities packet contains routine planning and staffing notes. "
    "Mailboxes were checked and ordinary backup reports were archived. "
) * 26
EVIDENCE = {
    "chronometer": "The brass chronometer service interval is eleven lunar cycles.",
    "spillway": "The Redwood spillway emergency release is at 06:45 UTC.",
    "observatory": "The Polaris observatory alarm override is the phrase pale saffron.",
    "archive": "The Cádiz archive backup belongs in cabinet Ñ-17.",
}
DOCUMENTS = {key: PREFIX + "\n\n" + anchor for key, anchor in EVIDENCE.items()}
DOCUMENTS.update({
    "chronometer-distractor": "A nickel chronometer is polished once per winter.",
    "spillway-distractor": "The Bluewater spillway emergency release is at 08:30 UTC.",
    "observatory-distractor": "The observatory lobby lights use the color pale blue.",
    "archive-distractor": "The Cádiz office stationery is kept with cabinet repair supplies.",
    "ferry": "The Seabreeze ferry patrol is rescheduled for Thursday afternoon.",
    "plant": "The water plant chlorine sensor is calibrated by the afternoon operator.",
})
QUERIES = [
    ("chronometer", "What is the maintenance cadence for the brass chronometer?"),
    ("chronometer", "brass chronometer eleven lunar cycles"),
    ("spillway", "At what time should Redwood open its emergency gate?"),
    ("spillway", "Redwood spillway emergency release 06:45"),
    ("observatory", "Which code phrase overrides the Polaris Observatory alarm?"),
    ("observatory", "Polaris pale saffron alarm override"),
    ("archive", "Where should the backup from the Cádiz archive be placed?"),
    ("archive", "Cádiz archive cabinet Ñ-17"),
]


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def bundle(model_dir):
    files = {name: {"sha256": sha256(model_dir / name), "bytes": (model_dir / name).stat().st_size}
             for name in FILES}
    settings = {
        "repository": FAST_REPO, "revision": FAST_REVISION, "license": "Apache-2.0",
        "package": version("fastembed"), "onnxruntime": version("onnxruntime"),
        "vector_dimension": 768, "unit_normalized": True,
        "strict_token_limit": MATCHED_TOKEN_LIMIT, "files": files,
    }
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    return {**settings, "runtime_digest": digest, "model_bytes": sum(f["bytes"] for f in files.values())}


def serve(model_dir, ready_file, fault_file=None):
    from fastembed import TextEmbedding
    from tokenizers import Tokenizer

    config = bundle(model_dir)
    tokenizer_file = model_dir / "tokenizer.json"
    strict = Tokenizer.from_file(str(tokenizer_file))
    strict.no_truncation()
    upstream_limit = json.loads((model_dir / "tokenizer_config.json").read_text())["model_max_length"]
    truncating = Tokenizer.from_file(str(tokenizer_file))
    truncating.enable_truncation(max_length=upstream_limit)
    long_prefix = "wood " * (upstream_limit + 100)
    variants = [long_prefix + word for word in ("amber", "purple")]
    untruncated = strict.encode_batch(variants)
    truncated = truncating.encode_batch(variants)
    assert untruncated[0].ids != untruncated[1].ids
    assert truncated[0].ids == truncated[1].ids
    config["stock_tokenizer_truncation"] = {
        "max_length": upstream_limit, "input_tokens": [len(row.ids) for row in untruncated],
        "distinct_buried_suffix_has_identical_truncated_token_ids": True,
    }

    model = TextEmbedding(
        model_name=FAST_MODEL, specific_model_path=str(model_dir), local_files_only=True,
        cache_dir=str(ready_file.parent / "onnx-cache"), providers=["CPUExecutionProvider"],
        threads=2, lazy_load=True,
    )
    calls = {"successful_requests": 0, "embedded_inputs": 0, "overflow_rejections": 0}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def reply(self, body, status=200):
            payload = json.dumps(body, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            if self.path == "/api/tags":
                self.reply({"models": [{"name": TAG, "model": TAG,
                                        "digest": config["runtime_digest"]}]})
            elif self.path == "/fixture/metrics":
                self.reply({"identity": config, "calls": calls})
            else:
                self.reply({"error": "fixture route unavailable"}, 404)

        def do_POST(self):
            if self.path != "/api/embed":
                self.reply({"error": "fixture route unavailable"}, 404)
                return
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 1024 * 1024:
                self.reply({"error": "invalid fixture request size"}, 413)
                return
            data = json.loads(self.rfile.read(size))
            texts = data.get("input")
            if isinstance(texts, str):
                texts = [texts]
            if (data.get("model") not in (TAG, TAG.split(":")[0]) or data.get("truncate") is not False
                    or not isinstance(texts, list) or not 1 <= len(texts) <= BATCH_LIMIT
                    or not all(isinstance(text, str) for text in texts)):
                self.reply({"error": "unexpected embedding contract"}, 400)
                return
            if fault_file is not None and fault_file.exists():
                fault = fault_file.read_text()
                calls[fault] = calls.get(fault, 0) + 1
                if fault == "unavailable":
                    self.reply({"error": "fixture provider unavailable"}, 503)
                elif fault == "empty_embeddings":
                    self.reply({"embeddings": []})
                else:
                    self.reply({"error": "unknown fixture fault"}, 500)
                return
            if any(len(row.ids) > MATCHED_TOKEN_LIMIT for row in strict.encode_batch(texts)):
                calls["overflow_rejections"] += 1
                self.reply({"error": "input length exceeds the context length"}, 400)
                return
            vectors = [row.tolist() for row in model.embed(texts, batch_size=BATCH_LIMIT)]
            if len(vectors) != len(texts) or any(len(row) != 768 for row in vectors):
                self.reply({"error": "unexpected ONNX embedding geometry"}, 500)
                return
            normalized = []
            for vector in vectors:
                magnitude = math.sqrt(sum(item * item for item in vector))
                if not math.isfinite(magnitude) or magnitude == 0:
                    self.reply({"error": "invalid ONNX embedding norm"}, 500)
                    return
                normalized.append([item / magnitude for item in vector])
            calls["successful_requests"] += 1
            calls["embedded_inputs"] += len(texts)
            self.reply({"embeddings": normalized})

    with HTTPServer(("127.0.0.1", 0), Handler) as http:
        temporary = ready_file.with_suffix(".tmp")
        temporary.write_text(str(http.server_port))
        temporary.replace(ready_file)
        http.serve_forever()


@contextmanager
def onnx_endpoint(root, model_dir, fault_file=None):
    ready = root / "onnx-port"
    args = [sys.executable, __file__, "serve", model_dir, ready]
    if fault_file is not None:
        args.append(fault_file)
    with (root / "onnx.log").open("w+") as log, subprocess.Popen(
        args, stdout=log, stderr=log,
    ) as proc:
        try:
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                if ready.exists() and ready.stat().st_size:
                    yield int(ready.read_text()), proc.pid
                    return
                if proc.poll() is not None:
                    break
                time.sleep(0.1)
            log.seek(0)
            raise RuntimeError(log.read()[-4000:])
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                    raise


def resident_tree_bytes(root_pid):
    pending = [root_pid]
    seen = set()
    total = 0
    while pending:
        pid = pending.pop()
        if pid in seen:
            continue
        seen.add(pid)
        process = Path("/proc") / str(pid)
        try:
            lines = (process / "status").read_text().splitlines()
        except FileNotFoundError:
            continue
        for line in lines:
            if line.startswith("VmRSS:"):
                total += int(line.split()[1]) * 1024
                break
        for path in (process / "task").glob("*/children"):
            try:
                pending.extend(map(int, path.read_text().split()))
            except FileNotFoundError:
                continue
    assert total > 0
    return total


def check_exact_get(port, ids):
    for key, record_id in ids.items():
        row = request(port, "get", id=record_id)
        assert row["id"] == record_id and row["text"] == DOCUMENTS[key], key
        assert row["source"] == f"synthetic:{key}", key


def order_and_spans(port, ids, rounds):
    outcomes = []
    elapsed = []
    for repeat in range(rounds):
        for target, query in QUERIES:
            start = time.perf_counter()
            response = request(port, "query", text=query, limit=LIMIT)
            elapsed.append((time.perf_counter() - start) * 1000)
            hits = response["memories"]
            names = {record_id: key for key, record_id in ids.items()}
            ranking = [names[hit["id"]] for hit in hits]
            found = None
            for hit in hits:
                key = names[hit["id"]]
                assert hit["text"] == DOCUMENTS[key], f"Verbatim retrieval changed: {key}"
                spans = hit.get("matched_spans", [])
                for span in spans:
                    a, b = span["start"], span["end"]
                    assert 0 <= a < b <= len(DOCUMENTS[key])
                    assert span["text"] == DOCUMENTS[key][a:b], f"Invalid canonical span: {key}"
                if key == target:
                    found = hit
            offsets = [
                {"start": span["start"], "end": span["end"],
                 "source": span.get("source", "dense")}
                for span in (found or {}).get("matched_spans", [])
                if EVIDENCE[target] in span["text"]
            ]
            if repeat == 0:
                outcomes.append({
                    "target": target, "query": query, "ranking": ranking,
                    "rank": ranking.index(target) + 1 if target in ranking else None,
                    "exact_evidence_offsets": offsets,
                    "coverage": {key: value for key, value in response.items() if key != "memories"},
                })
    return {
        "queries": outcomes, "n": len(outcomes), "measured_repetitions": rounds,
        "rank_one": sum(row["rank"] == 1 for row in outcomes),
        "rank_one_with_intact_evidence_span": sum(
            row["rank"] == 1 and bool(row["exact_evidence_offsets"]) for row in outcomes
        ),
        "hits_with_intact_evidence_span": sum(bool(row["exact_evidence_offsets"]) for row in outcomes),
        "latency_ms": {"p50": statistics.median(elapsed),
                       "p95": statistics.quantiles(elapsed, n=20, method="inclusive")[18],
                       "max": max(elapsed)},
    }


def check_overflow(port):
    try:
        request(port, "api/embed", model=TAG, input=" wood" * 4000, truncate=False)
    except urllib.error.HTTPError as error:
        payload = json.load(error)
        assert error.code in (400, 413, 500) and "context length" in payload["error"].lower(), payload
        return {"http_status": error.code, "provider_rejected_without_truncation": True}
    return {"http_status": 200, "provider_rejected_without_truncation": False}


def compare(root, python, label, provider_port, provider_pid):
    home = root / label
    ids = {}
    store = {}
    with service(python, home, f"http://127.0.0.1:{provider_port}", RC) as (port, _):
        for key, text in DOCUMENTS.items():
            start = time.perf_counter()
            row = request(port, "store", text=text, source=f"synthetic:{key}")
            store[key] = (time.perf_counter() - start) * 1000
            assert row["status"] == "stored", row
            ids[key] = row["id"]
        check_exact_get(port, ids)
        result = order_and_spans(port, ids, rounds=3)
        identity = request(provider_port, "api/tags")
        expected = next(row for row in identity["models"] if row["name"] == TAG)
        if label == "ollama":
            assert expected["digest"] == OLLAMA_DIGEST, expected
            provider_version = request(provider_port, "api/version")["version"]
            assert provider_version == "0.40.22"
        else:
            provider_version = request(provider_port, "fixture/metrics")["identity"]["package"]
        result.update(
            provider_digest=expected["digest"], provider_version=provider_version,
            published_model_bytes=expected.get("size"),
            provider_resident_tree_bytes_after_queries=resident_tree_bytes(provider_pid),
            confirmed_records=len(ids), first_store_ms=store["chronometer"],
            following_stores_ms_p50=statistics.median(list(store.values())[1:]),
            over_context_control=check_overflow(provider_port),
        )
    result["store_bytes_after_stop"] = sum(path.stat().st_size for path in
                                           (home / "store").rglob("*") if path.is_file())
    return result, ids


def paired_geometry(ollama_port, onnx_port):
    texts = [EVIDENCE[key] for key in EVIDENCE]
    a = request(ollama_port, "api/embed", model=TAG, input=texts, truncate=False)["embeddings"]
    b = request(onnx_port, "api/embed", model=TAG, input=texts, truncate=False)["embeddings"]
    assert len(a) == len(b) == len(texts)
    rows = {}
    for key, x, y in zip(EVIDENCE, a, b, strict=True):
        assert len(x) == len(y) == 768
        dot = sum(p * q for p, q in zip(x, y, strict=True))
        norm = math.sqrt(sum(p * p for p in x) * sum(q * q for q in y))
        rows[key] = {"cosine": dot / norm, "dimension": len(x),
                     "max_absolute_component_delta": max(abs(p - q) for p, q in zip(x, y))}
    return rows


def apply_backfill(python, home, env, store, model_port, digest):
    args = [
        python, "-I", "-m", "fidelis.cli", "embedding-backfill", "--store", str(store),
        "--collection", "cogito_memory", "--user-id", "agent", "--model", TAG.split(":")[0],
        "--model-digest", digest, "--batch-size", "16", "--ollama-url",
        f"http://127.0.0.1:{model_port}",
    ]
    plan = json.loads(subprocess.check_output(args, env=env, cwd=home, text=True, timeout=30))
    report = json.loads(subprocess.check_output(
        [*args, "--apply", "--expect-collection-id", plan["collection_id"]],
        env=env, cwd=home, text=True, timeout=120,
    ))
    assert report["coverage"] == "complete_proven_at_backfill" and report["failure"] is None, report
    assert report["progress"]["checked"] == len(DOCUMENTS)
    return {key: report[key] for key in ("coverage", "progress", "indexed", "already_indexed",
                                        "verified_canonical", "model_digest", "revision")}


def main():
    if sys.argv[1] == "serve":
        fault_file = Path(sys.argv[4]) if len(sys.argv) > 4 else None
        serve(Path(sys.argv[2]), Path(sys.argv[3]), fault_file)
        return

    python, port, pid, model_dir, artifacts = sys.argv[1:]
    with tempfile.TemporaryDirectory(prefix="fidelis-provider-", dir=artifacts) as directory:
        root = Path(directory)
        ollama, prior_ids = compare(root, Path(python), "ollama", int(port), int(pid))
        with onnx_endpoint(root, Path(model_dir)) as (onnx_port, onnx_pid):
            onnx, _ = compare(root, Path(python), "onnx", onnx_port, onnx_pid)
            metrics = request(onnx_port, "fixture/metrics")
            assert onnx["over_context_control"]["provider_rejected_without_truncation"]
            geometry = paired_geometry(int(port), onnx_port)
            mixed_home = root / "mixed"
            mixed_store = root / "working-copy"
            shutil.copytree(root / "ollama" / "store", mixed_store)
            with service(
                Path(python), mixed_home, f"http://127.0.0.1:{onnx_port}", RC,
                store_path=mixed_store,
            ) as (mixed_port, env):
                check_exact_get(mixed_port, prior_ids)
                mixed = order_and_spans(mixed_port, prior_ids, rounds=1)
            backfill = apply_backfill(Path(python), mixed_home, env, mixed_store, onnx_port,
                                      onnx["provider_digest"])
            with service(
                Path(python), root / "reindexed", f"http://127.0.0.1:{onnx_port}", RC,
                store_path=mixed_store,
            ) as (reindexed_port, _):
                check_exact_get(reindexed_port, prior_ids)
                reindexed = order_and_spans(reindexed_port, prior_ids, rounds=1)
    receipt = {
        "schema": "fidelis-provider-evaluation-v1", "fidelis_version": RC,
        "architecture": platform.machine(), "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "corpus_sha256": hashlib.sha256(json.dumps([DOCUMENTS, QUERIES], sort_keys=True).encode()).hexdigest(),
        "documents": len(DOCUMENTS), "query_limit": LIMIT, "ollama": ollama, "fastembed": onnx,
        "fastembed_runtime": metrics, "paired_embedding_geometry": geometry,
        "same_dimension_read_without_backfill": mixed, "backfill": backfill,
        "same_dimension_read_after_backfill": reindexed,
    }
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
