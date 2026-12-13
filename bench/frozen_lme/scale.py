"""Cold index and warm search measurements over deduplicated public transcripts."""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
from time import perf_counter

from .contracts import Session
from .dataset import load_dataset
from .run import BASELINES, CONTROLS, _adapter, _manifest, _peak_rss_bytes, _tree_bytes


SIZES = (1000, 10_000, 18_464)
PROBES = 32


def _corpus(questions, requested: int) -> tuple[Session, ...]:
    unique = {}
    for question in questions:
        for session in question.sessions:
            transcript = json.dumps([(t.role, t.content) for t in session.turns]).encode()
            identity = sha256(transcript).digest()
            unique.setdefault(identity, session)
    if len(unique) < requested:
        raise ValueError("The public corpus has fewer distinct transcripts than requested")
    selected = [unique[key] for key in sorted(unique)[:requested]]
    selected.sort(key=lambda session: session.date)
    return tuple(replace(session, source_id=f"s{i:05d}") for i, session in enumerate(selected))


def _percentile(values: list[float], index: float) -> float:
    import math

    return sorted(values)[math.ceil(index * len(values)) - 1]


def measure(args) -> None:
    manifest = _manifest(args.lock)
    spec = manifest["config"]["systems"][args.system]
    if spec["adapter"] in CONTROLS:
        raise ValueError("Reader controls have no index to scale")
    if args.output.exists():
        raise FileExistsError(args.output)
    corpus = _corpus(load_dataset(args.data), args.size)
    args.scratch.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="frozen-lme-scale-", dir=args.scratch) as directory:
        state = Path(directory)
        started = perf_counter()
        adapter = _adapter(spec, state)
        opened = perf_counter() - started
        try:
            started = perf_counter()
            indexed = adapter.index(corpus)
            index_seconds = perf_counter() - started
            if indexed.infrastructure_error:
                raise RuntimeError(indexed.infrastructure_error)
            # Evenly spaced deterministic probes drawn from the corpus, used for latency only.
            times, returned = [], []
            for i in range(PROBES):
                session = corpus[i * len(corpus) // PROBES]
                query = " ".join(session.turns[0].content.split()[:12])
                started = perf_counter()
                found = adapter.search(query, corpus[-1].date, 10)
                times.append(perf_counter() - started)
                returned.append(len(found))
            state_bytes_before_close = _tree_bytes(state)
        finally:
            adapter.close()
        state_bytes = max(state_bytes_before_close, _tree_bytes(state))
    result = {
        "manifest_sha256": manifest["manifest_sha256"],
        "system": args.system,
        "scope": "one pooled synthetic namespace using distinct public transcripts; timing only",
        "input_sessions": len(corpus),
        "indexed_sessions": indexed.indexed_sessions,
        "rejected_sessions": list(indexed.rejected_sessions),
        "index_details": indexed.details,
        "open_seconds": opened,
        "index_seconds": index_seconds,
        "queries": PROBES,
        "query_seconds_p50": _percentile(times, 0.5),
        "query_seconds_p95": _percentile(times, 0.95),
        "returned_items": returned,
        "state_bytes": state_bytes,
        "ephemeral_index": spec["adapter"] in BASELINES,
        "harness_peak_rss_bytes": _peak_rss_bytes(resource.RUSAGE_SELF),
        "reaped_child_max_rss_bytes": _peak_rss_bytes(resource.RUSAGE_CHILDREN),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as file:
        json.dump(result, file, indent=2, sort_keys=True)
        file.write("\n")
