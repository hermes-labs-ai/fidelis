"""Run the genuine-model provider-transition gate on isolated Ubuntu CPU stores."""

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import tempfile
import urllib.error
from pathlib import Path

from evaluate_embedding_provider import (
    DOCUMENTS,
    OLLAMA_DIGEST,
    QUERIES,
    RC,
    apply_backfill,
    check_exact_get,
    onnx_endpoint,
    order_and_spans,
    paired_geometry,
    resident_tree_bytes,
)
from verify_mcp_ubuntu import request, service

CANDIDATE = "34cdf13452eaeb6e046217891ab4ba7184368383"
CANDIDATE_VERSION = "0.3.0"
CANONICAL_MODEL = "_fidelis_embedding_model_digest"
OBSERVER = Path(__file__).with_name("observe_provider_transition.py").resolve()


def local_url(port):
    return f"http://127.0.0.1:{port}"


def seed(port):
    ids = {}
    for key, text in DOCUMENTS.items():
        result = request(port, "store", text=text, source=f"synthetic:{key}")
        assert result["status"] == "stored", result
        ids[key] = result["id"]
    check_exact_get(port, ids)
    return ids


def snapshot(python, store, target, ids, model):
    raw = subprocess.check_output(
        [python, "-I", OBSERVER, "snapshot", store], timeout=30,
        env={**os.environ, "ANONYMIZED_TELEMETRY": "false"},
    )
    target.write_bytes(raw)
    records = json.loads(raw)["records"]
    assert set(ids.values()) == set(records), records.keys()
    for key, record_id in ids.items():
        row = records[record_id]
        assert row["metadata"]["data"] == DOCUMENTS[key], key
        assert row["metadata"]["source"] == f"synthetic:{key}", key
        assert row["metadata"].get(CANONICAL_MODEL) == model, key
        assert row["embedding_dimension"] == 768, key
    return hashlib.sha256(raw).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def events(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def prove_candidates(path, ids, digest, *, phase):
    admitted = set(ids.values())
    observations = events(path)
    assert all(event["provider"] == digest for event in observations), observations
    rankings = [event for event in observations if event["phase"] == "ranked"]
    assert [event["query"] for event in rankings] == [query for _, query in QUERIES], rankings
    summary = {}
    for path_kind in ("canonical_ann", "canonical_exact", "passage_exact", "passage_ann"):
        entries = [event for event in observations if event["phase"] == path_kind]
        if path_kind.startswith("canonical"):
            assert {entry["query"] for entry in entries} == {query for _, query in QUERIES}, (
                path_kind, entries,
            )
            assert all(entry["collection"] == "cogito_memory" for entry in entries), entries
            for entry in entries:
                candidate_ids = set(entry["ids"])
                assert candidate_ids <= admitted, entry
                if phase != "fresh":
                    assert not candidate_ids, entry
        else:
            assert all(set(entry["ids"]) <= admitted for entry in entries), entries
            assert all(entry["collection"] != "cogito_memory" for entry in entries), entries
        if phase == "fresh" and path_kind == "canonical_ann":
            assert any(entry["ids"] for entry in entries), entries
        if phase == "fresh" and path_kind == "canonical_exact":
            assert all(set(entry["ids"]) == admitted for entry in entries), entries
        summary[path_kind] = {
            "calls": len(entries),
            "returned_candidates": sum(len(entry["ids"]) for entry in entries),
            "distinct_parent_ids": sorted({record_id for entry in entries for record_id in entry["ids"]}),
            "collections": sorted({entry["collection"] for entry in entries}),
        }
    exact_passages = summary["passage_exact"]
    if phase == "before":
        assert exact_passages["returned_candidates"] == summary["passage_ann"]["returned_candidates"] == 0
    elif phase == "after":
        assert exact_passages["calls"] >= len(QUERIES), summary
        assert set(exact_passages["distinct_parent_ids"]) == admitted, summary
    for event in rankings:
        expected_source = "lexical" if phase == "before" else "dense"
        hits = event["hits"]
        assert hits and all(hit["score_source"] == expected_source for hit in hits), event
        assert {hit["id"] for hit in hits} <= admitted, event
    return {**summary, "ranked_queries": len(rankings),
            "ranked_hits": sum(len(event["hits"]) for event in rankings),
            "ranked_score_source": expected_source}


def check_coverage(result, model, history=None, aggregate=None):
    for row in result["queries"]:
        coverage = row["coverage"]["retrieval_coverage"]
        assert coverage["canonical_embedding"] == model, coverage
        if history is not None:
            assert coverage["historical_index"] == history, coverage
        if aggregate is not None:
            assert coverage["aggregate_coverage"] == aggregate, coverage
        assert row["rank"] is not None and row["exact_evidence_offsets"], row


def faults(port, provider_port, ids, journal, fault_file):
    before = journal.read_bytes()
    results = {}
    for mode in ("unavailable", "empty_embeddings"):
        fault_file.write_text(mode)
        try:
            try:
                response = request(port, "query", text=QUERIES[0][1], limit=5)
            except urllib.error.HTTPError as error:
                response = json.load(error)
                assert error.code == 500 and response.get("error"), response
                assert not response.get("memories"), response
                results[mode] = {"public_status": error.code, "public_body": response}
            else:
                raise AssertionError(f"Expected failed query with {mode}: {response}")
            check_exact_get(port, ids)
            assert journal.read_bytes() == before, f"Search ran after {mode}"
            results[mode]["exact_records_still_readable"] = len(ids)
            results[mode]["search_events"] = 0
        finally:
            fault_file.unlink()
    provider = request(provider_port, "fixture/metrics")["calls"]
    for mode, row in results.items():
        assert provider[mode] >= 1, provider
        row["injected_embed_calls"] = provider[mode]
    response = request(port, "query", text=QUERIES[0][1], limit=5)
    assert response["memories"][0]["text"] == DOCUMENTS[QUERIES[0][0]], response
    assert len(journal.read_bytes()) > len(before)
    return results


def switched(root, receipts, candidate, label, store, ids, model, onnx_port, digest, fresh):
    original = snapshot(candidate, store, receipts / f"{label}-canonical-source.json", ids, model)
    working = root / f"{label}-working"
    shutil.copytree(store, working)
    home = root / f"{label}-before"
    journal = receipts / f"{label}-before-trace.jsonl"
    with service(candidate, home, local_url(onnx_port), CANDIDATE_VERSION, store_path=working,
                 launch_args=[OBSERVER, "serve", journal]) as (port, env):
        check_exact_get(port, ids)
        prior = order_and_spans(port, ids, rounds=1)
    save(receipts / f"{label}-before-queries.json", prior)
    before = prove_candidates(journal, ids, digest, phase="before")
    check_coverage(prior, "unverified", "legacy_unverified", "partial")
    prior_snapshot = snapshot(candidate, working, receipts / f"{label}-canonical-before.json", ids, model)
    backfill = apply_backfill(candidate, home, env, working, onnx_port, digest)
    save(receipts / f"{label}-offline-backfill.json", backfill)
    offline_snapshot = snapshot(candidate, working, receipts / f"{label}-canonical-offline.json", ids, model)
    journal = receipts / f"{label}-after-trace.jsonl"
    with service(candidate, root / f"{label}-after", local_url(onnx_port), CANDIDATE_VERSION, store_path=working,
                 launch_args=[OBSERVER, "serve", journal]) as (port, _):
        check_exact_get(port, ids)
        later = order_and_spans(port, ids, rounds=1)
    save(receipts / f"{label}-after-queries.json", later)
    after = prove_candidates(journal, ids, digest, phase="after")
    check_coverage(later, "unverified", "complete_proven_at_backfill", "complete")
    later_snapshot = snapshot(candidate, working, receipts / f"{label}-canonical-after.json", ids, model)
    assert original == prior_snapshot == offline_snapshot == later_snapshot
    fresh_order = [row["ranking"] for row in fresh["queries"]]
    saved_order = [row["ranking"] for row in later["queries"]]
    assert saved_order == fresh_order, {"fresh": fresh_order, "after": saved_order}
    return {
        "old_canonical_model": model, "canonical_records": len(ids),
        "canonical_snapshot_sha256": original, "backfill": backfill,
        "before": prior, "before_observations": before,
        "after": later, "after_observations": after,
        "fresh_top_five_order_restored": len(fresh_order),
    }


def qualify(root, args):
    seeds = {}
    for label, python, digest in (
        ("published-legacy", args.legacy, None),
        ("candidate-foreign", args.candidate, OLLAMA_DIGEST),
    ):
        home = root / label
        version = RC if label == "published-legacy" else CANDIDATE_VERSION
        with service(python, home, local_url(args.ollama_port), version) as (port, _):
            ids = seed(port)
        seeds[label] = (home / "store", ids, digest)

    fault_file = root / "provider-fault"
    with onnx_endpoint(root, args.model_dir, fault_file) as (onnx_port, onnx_pid):
        identity = request(onnx_port, "fixture/metrics")["identity"]
        digest = identity["runtime_digest"]
        assert digest != OLLAMA_DIGEST
        pairs = paired_geometry(args.ollama_port, onnx_port)
        home = root / "fresh"
        trace = args.receipts / "fresh-trace.jsonl"
        with service(args.candidate, home, local_url(onnx_port), CANDIDATE_VERSION,
                     launch_args=[OBSERVER, "serve", trace]) as (port, _):
            ids = seed(port)
            fresh = order_and_spans(port, ids, rounds=1)
        save(args.receipts / "fresh-queries.json", fresh)
        check_coverage(fresh, "available")
        observed = prove_candidates(trace, ids, digest, phase="fresh")
        fresh_hash = snapshot(args.candidate, home / "store",
                              args.receipts / "fresh-canonical.json", ids, digest)
        transitions = {
            label: switched(root, args.receipts, args.candidate, label, store, old_ids, old_model,
                             onnx_port, digest, fresh)
            for label, (store, old_ids, old_model) in seeds.items()
        }
        trace = args.receipts / "fault-trace.jsonl"
        with service(args.candidate, root / "fault", local_url(onnx_port), CANDIDATE_VERSION,
                     store_path=home / "store", launch_args=[OBSERVER, "serve", trace]) as (port, _):
            order_and_spans(port, ids, rounds=1)
            fault_results = faults(port, onnx_port, ids, trace, fault_file)
        assert fresh_hash == snapshot(args.candidate, home / "store",
                                      args.receipts / "fresh-canonical-after-faults.json", ids, digest)
        return {
            "schema": "fidelis-integrated-provider-transition-v1",
            "candidate_commit": CANDIDATE, "candidate_version": CANDIDATE_VERSION,
            "runner_architecture": platform.machine(), "cpu_affinity": sorted(os.sched_getaffinity(0)),
            "corpus_sha256": hashlib.sha256(json.dumps([DOCUMENTS, QUERIES], sort_keys=True).encode()).hexdigest(),
            "n": len(QUERIES), "documents": len(DOCUMENTS),
            "model_pair": pairs, "fastembed": request(onnx_port, "fixture/metrics"),
            "provider_resident_tree_bytes": {"ollama": resident_tree_bytes(args.ollama_pid),
                                             "fastembed": resident_tree_bytes(onnx_pid)},
            "fresh": fresh, "fresh_observations": observed, "fresh_canonical_sha256": fresh_hash,
            "transitions": transitions, "faults": fault_results,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--legacy", type=Path, required=True)
    parser.add_argument("--ollama-port", type=int, required=True)
    parser.add_argument("--ollama-pid", type=int, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--receipts", type=Path, required=True)
    args = parser.parse_args()
    args.receipts = args.receipts.resolve()
    with tempfile.TemporaryDirectory(prefix="transition-", dir=args.work) as directory:
        root = Path(directory)
        try:
            result = qualify(root, args)
        finally:
            for log in root.glob("*/service.log"):
                shutil.copyfile(log, args.receipts / f"{log.parent.name}-service.log")
            onnx_log = root / "onnx.log"
            if onnx_log.exists():
                shutil.copyfile(onnx_log, args.receipts / "onnx.log")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
