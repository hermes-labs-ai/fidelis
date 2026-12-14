"""Prove a temporal corpus survives the published RC1 upgrade and rollback."""
from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

from verify_corpus_upgrade import CANDIDATE_VERSIONS, DIGEST, MODEL, api, command, identity, require, server

PRIOR_VERSION = "0.3.0rc1"
TAIL = "The chronometer calibration lock opens with a quartz prism."
ORIGINAL = "The weather report describes mild clouds and a slight breeze. " * 750 + TAIL
REPLACEMENT = "The chronometer calibration lock now opens with a braided copper key. Revised Δ."
DISTRACTOR = "The tide recorder retains an amber wax seal."


def record(call, record_id):
    result = call("get", id=record_id)
    require(result["index"] == "ok", "Temporal index did not resolve the record")
    result["temporal"].pop("evaluated_at", None)
    return result


def historical(call, cutover, ids):
    original, distractor, replacement = ids
    hits = call("query", text=TAIL, limit=10, as_of=cutover)["memories"]
    by_id = {row["id"]: row for row in hits}
    require(
        set(by_id) == {original, distractor} and replacement not in by_id,
        "Historical recall included a later correction or omitted a visible record",
    )
    require(
        by_id[original]["text"] == ORIGINAL and by_id[original]["temporal"]["status"] == "current",
        "Historical recall changed the verbatim prior answer or its temporal status",
    )
    return hits


def exercise(root, prior, candidate, model_url, candidate_version):
    url = urlsplit(model_url)
    require(
        url.scheme == "http" and ipaddress.ip_address(url.hostname or "").is_loopback
        and url.port and not (url.path or url.query or url.fragment or url.username),
        "Supply an explicit loopback Ollama URL",
    )
    require(
        any(row["model"] == MODEL + ":latest" and row["digest"] == DIGEST
            for row in api(model_url, "api/tags")["models"]),
        "The pinned embedding model is missing",
    )
    runtime = [identity(prior, root, PRIOR_VERSION), identity(candidate, root, candidate_version)]

    def corpus(*args):
        return command(candidate, root, "-I", "-m", "fidelis.cli", "corpus", *args)

    def restore(name, backup):
        return corpus(
            "restore", "--backup", backup["backup"], "--expect-sha256", backup["sha256"],
            "--output", root / name,
        )["store"]

    old_store = root / "rc1-store"
    with server(prior, root / "rc1", old_store, model_url, PRIOR_VERSION) as call:
        old = call("store", text=ORIGINAL, source="synthetic:rc1-manual",
                   event_at="2024-03-01", valid_from="2024-03-02")
        distractor = call("store", text=DISTRACTOR, source="synthetic:rc1-other")
        new = call(
            "store", text=REPLACEMENT, source="synthetic:rc1-correction",
            supersedes=[old["id"]], event_at="2024-04-01", valid_from="2024-04-02",
        )
        require(
            all(row["status"] == "stored" for row in (old, distractor, new)),
            "RC1 did not confirm every fixture write",
        )
        ids = [row["id"] for row in (old, distractor, new)]
        require(len(set(ids)) == 3, "RC1 did not assign distinct stable IDs")
        before = [record(call, record_id) for record_id in ids]
        cutover = before[1]["recorded_at"]
        require(
            [row["text"] for row in before] == [ORIGINAL, DISTRACTOR, REPLACEMENT]
            and [row["source"] for row in before]
            == ["synthetic:rc1-manual", "synthetic:rc1-other", "synthetic:rc1-correction"]
            and before[0]["temporal"]["status"] == "superseded"
            and before[2]["temporal"]["event_at"] == "2024-04-01T00:00:00Z"
            and before[2]["temporal"]["valid_from"] == "2024-04-02T00:00:00Z"
            and [row["id"] for row in before[0]["superseded_by"]] == [ids[2]]
            and [row["id"] for row in before[2]["supersedes"]] == [ids[0]],
            "RC1 did not persist the exact fixture or the correction links",
        )
        before_hits = historical(call, cutover, ids)

    backup = corpus("backup", "--store", old_store, "--output", root / "rc1-backup")
    upgraded = restore("upgrade", backup)
    backfill = (
        "-I", "-m", "fidelis.cli", "embedding-backfill", "--store", upgraded,
        "--collection", "cogito_memory", "--user-id", "agent", "--model", MODEL,
        "--model-digest", DIGEST, "--batch-size", "1", "--ollama-url", model_url,
    )
    plan = command(candidate, root, *backfill)
    batches = [
        command(
            candidate, root, *backfill, "--apply", "--expect-collection-id", plan["collection_id"],
        )
        for _ in ids
    ]
    checked = [batch["progress"]["checked"] for batch in batches]
    require(
        checked == [1, 2, 3] and batches[-1]["coverage"] == "complete_proven_at_backfill",
        "RC1 backfill did not resume through the entire corpus",
    )
    with server(candidate, root / "candidate", upgraded, model_url, candidate_version) as call:
        require([record(call, x) for x in ids] == before, "The candidate changed stored evidence")
        hits = historical(call, cutover, ids)
        rank_one = hits[0]
        spans = rank_one.get("matched_spans", [])
        require(
            rank_one["id"] == ids[0]
            and any(TAIL in span["text"] for span in spans)
            and all(
                0 <= span["start"] < span["end"] <= len(ORIGINAL)
                and span["text"] == ORIGINAL[span["start"]:span["end"]]
                for span in spans
            ),
            "The candidate lost the exact buried span in historical recall",
        )

    rollback = restore("rollback", backup)
    with server(prior, root / "rc1-rollback", rollback, model_url, PRIOR_VERSION) as call:
        require([record(call, x) for x in ids] == before, "Rollback changed stored evidence")
        rollback_hits = historical(call, cutover, ids)
    def signature(rows):
        return sorted((row["id"], row["text"], row["score"]) for row in rows)

    require(signature(rollback_hits) == signature(before_hits), "Rollback changed recall scores")
    return {
        "schema": "fidelis-preview-upgrade-v1",
        "runtime_versions": runtime,
        "model_digest": DIGEST,
        "backup_sha256": backup["sha256"],
        "exact_store_get_records": len(ids),
        "original_ids": ids,
        "correction_edge": [ids[2], ids[0]],
        "historical_cutoff": cutover,
        "historical_result_counts": [len(before_hits), len(hits), len(rollback_hits)],
        "backfill_checked": checked,
        "historical_rank_one": rank_one["id"],
        "exact_matched_spans": len(spans),
        "rollback_scores_verified": True,
        "proof_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior-python", required=True, type=Path)
    parser.add_argument("--candidate-python", required=True, type=Path)
    parser.add_argument("--candidate-version", choices=CANDIDATE_VERSIONS, default="0.3.0rc2")
    parser.add_argument("--ollama-url", required=True)
    parser.add_argument("--scratch", required=True, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="fidelis-preview-upgrade-", dir=args.scratch) as path:
        receipt = exercise(
            Path(path), args.prior_python.absolute(), args.candidate_python.absolute(),
            args.ollama_url, args.candidate_version,
        )
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
