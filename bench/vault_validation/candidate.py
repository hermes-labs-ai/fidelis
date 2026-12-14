"""Run the pinned Vault Fidelis adapter against a named candidate, or probe its HTTP contract."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from importlib import import_module
from pathlib import Path

from .validate import CONTEXT_CHARS, VAULT_HEAD, require


TAILS = (
    "The superconducting quasar sensor calibration phrase is azure xylophone.",
    "The garden irrigation valve inventory phrase is saffron marigold.",
)
QUESTIONS = (
    "What is the superconducting quasar sensor calibration phrase?",
    "What is the garden irrigation valve inventory phrase?",
)
PREFIX = "  \n" + "The équipe recorded wind speed and altitude.\n" * 900


def check_harness(path: Path) -> None:
    def git(*args):
        return subprocess.check_output(
            ["git", "--no-optional-locks", "-C", str(path), *args],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()

    require(git("rev-parse", "HEAD") == VAULT_HEAD, "checkout is not the pinned Vault PR #30 head")
    require(not git("status", "--porcelain"), "the pinned Vault checkout must be clean")


def wait_for_health(client, version: str, timeout: float = 20.0) -> dict:
    """Allow the candidate to settle a readiness refresh without accepting degradation."""
    deadline = time.monotonic() + timeout
    while True:
        status = client.request("/health")
        require(status.get("version") == version, "unexpected Fidelis health version")
        require(status.get("queued") == 0, "Fidelis has queued writes")
        if status.get("status") == "ok":
            return status
        require(status.get("probe_refreshing") is True, "Fidelis is degraded")
        require(time.monotonic() < deadline, "Fidelis health refresh did not settle")
        time.sleep(0.05)


def span_context(hit: dict, budget: int) -> tuple[str, int]:
    """Center on the first returned span without using the question or expected answer."""
    text = hit["text"]
    spans = hit.get("matched_spans")
    require(bool(spans), "missing reader match")
    first = spans[0]
    a, b = first["start"], first["end"]
    require(
        type(a) is int and type(b) is int and 0 <= a < b <= len(text)
        and first["text"] == text[a:b],
        "invalid reader match",
    )
    start = max(0, min((a + b - budget) // 2, len(text) - budget))
    return text[start:start + budget], start


def reader_visibility(client, ids, records, stub_reader) -> dict:
    """Compare two slices of identical rankings on synthetic questions only."""
    rows = []
    for question, tail, record_id, record in zip(QUESTIONS, TAILS, ids, records, strict=True):
        hits = client.request("/query", {"text": question, "limit": 8})["memories"]
        require(
            bool(hits) and hits[0]["id"] == record_id and hits[0]["text"] == record,
            "reader query did not rank the intact target first",
        )
        # Reproduce the pinned adapter's join and cut, leaving its arm unchanged.
        frozen = "\n\n".join(hit["text"] for hit in hits)[:CONTEXT_CHARS]
        shifted, start = span_context(hits[0], CONTEXT_CHARS)
        require(len(frozen) == len(shifted) == CONTEXT_CHARS, "unequal reader budgets")
        phrase = tail.split(" is ")[-1].rstrip(".")
        require(phrase not in question and phrase not in frozen and tail in shifted, "visibility mismatch")
        require(
            phrase not in stub_reader(question, frozen) and phrase in stub_reader(question, shifted),
            "unexpected synthetic stub output",
        )
        rows.append({
            "frozen_start": 0, "span_start": start, "chars_each": CONTEXT_CHARS,
            "frozen_sha256": hashlib.sha256(frozen.encode()).hexdigest(),
            "span_sha256": hashlib.sha256(shifted.encode()).hexdigest(),
            "frozen_visible": False, "span_visible": True,
        })
    return {"check": "synthetic_stub_visibility", "top_k": 8, "rows": rows}


def check_tail(client, version: str, *, stub_reader=None) -> dict:
    health = client.health()
    if health.get("store_loaded") is False and health.get("count") == -1:
        client.request("/query", {"text": "synthetic bake-off readiness probe", "limit": 1})
        health = client.health()
    require(health.get("count") == 0, "tail probe requires a fresh disposable store")

    records = [PREFIX + (tail + "\n") * 5 + "  \n" for tail in TAILS]
    ids = []
    for record in records:
        result = client.request("/store", {"text": record})
        require(
            result.get("status") == "stored"
            and not result.get("degraded")
            and result.get("queued_total") == 0
            and bool(result.get("id")),
            "probe write did not settle synchronously",
        )
        record_id = result["id"]
        ids.append(record_id)
        saved = client.request("/get", {"id": record_id})
        require(saved["id"] == record_id and saved["text"] == record, "canonical text changed")

    require(len(set(ids)) == len(records), "probe did not produce distinct canonical IDs")
    require(client.health().get("count") == len(records), "expected one canonical record per write")

    span_bounds = []
    for record_id, record, tail in zip(ids, records, TAILS):
        result = client.request("/query", {"text": tail, "limit": 1})
        hits = result["memories"]
        require(
            len(hits) == 1 and hits[0]["id"] == record_id and hits[0]["text"] == record,
            "top hit does not return the correct intact record for its tail",
        )
        spans = hits[0]["matched_spans"]
        for span in spans:
            start, end = span["start"], span["end"]
            require(
                type(start) is int
                and type(end) is int
                and 0 <= start < end <= len(record)
                and span["text"] == record[start:end],
                "matched span is not an exact Unicode slice of the canonical record",
            )
        matching = next(
            (span for span in spans if span["start"] >= CONTEXT_CHARS and tail in span["text"]),
            None,
        )
        require(matching is not None, "retrieval did not surface evidence beyond the reader cap")
        span_bounds.append([matching["start"], matching["end"]])

    receipt = {
        "check": "candidate_synthetic_tail",
        "version": version,
        "vault_head": VAULT_HEAD,
        "records": len(records),
        "canonical_round_trips": len(ids),
        "top1_tail_matches": len(span_bounds),
        "matched_span_bounds": span_bounds,
        "tail_starts_at": len(PREFIX),
        "canonical_reader_cap_chars": CONTEXT_CHARS,
    }
    if stub_reader is not None:
        receipt["reader_visibility"] = reader_visibility(client, ids, records, stub_reader)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("ingest", "ask", "tail-probe"))
    parser.add_argument(
        "--harness", type=Path, required=True, help="clean checkout of Vault PR #30"
    )
    parser.add_argument("--candidate-version", required=True, help="exact candidate health version")
    parser.add_argument("--url", required=True, help="numeric loopback address of disposable store")
    parser.add_argument("--arm", default="fidelis-candidate")
    parser.add_argument("--compare-reader", action="store_true", help="tail-probe only, synthetic stub")
    args = parser.parse_args()
    if args.compare_reader and (args.phase != "tail-probe" or os.getenv("BAKEOFF_DRY_RUN") != "1"):
        parser.error("--compare-reader requires tail-probe and BAKEOFF_DRY_RUN=1")
    harness = args.harness.resolve()
    try:
        require(
            args.candidate_version != "0.2.0", "use the stock adapter for the released 0.2.0 arm"
        )
        check_harness(harness)
        run = os.environ.get("BAKEOFF_DIR")
        require(run is not None and Path(run).is_absolute(), "set BAKEOFF_DIR to an absolute path")
        root = Path(run).resolve()
        require(root.is_dir(), "BAKEOFF_DIR must be a prepared disposable directory")
        require(
            harness not in (root, *root.parents),
            "keep BAKEOFF_DIR outside the upstream checkout",
        )
        sys.path.insert(0, str(harness))
        adapter = import_module("bakeoff.adapters.fidelis")
        require(adapter.VERSION == "0.2.0", "pinned adapter has an unexpected base version")
        adapter.VERSION = args.candidate_version

        class CandidateFidelis(adapter.Fidelis):
            def health(self) -> dict:
                return wait_for_health(self, args.candidate_version)

        adapter.Fidelis = CandidateFidelis
        if args.phase == "tail-probe":
            client = adapter.Fidelis(args.url)
            stub = adapter.common._stub_reader if args.compare_reader else None
            receipt = check_tail(client, args.candidate_version, stub_reader=stub)
            print(json.dumps(receipt, indent=2, sort_keys=True))
        else:
            sys.argv = [
                "bakeoff.adapters.fidelis",
                args.phase,
                args.arm,
                "--url",
                args.url,
                "--top-k",
                "8",
                "--context-chars",
                str(CONTEXT_CHARS),
            ]
            adapter.main()
    except (KeyError, OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Candidate validation failed: {exc}\n")


if __name__ == "__main__":
    main()
