"""
fidelis CLI

  fidelis demo                       try one note in a temporary store
  fidelis doctor                     check local setup and model availability
  fidelis init                       install + start service (launchd/systemd)
  fidelis watch  ~/notes             auto-ingest a directory
  fidelis mcp install                wire Claude Code MCP integration
  fidelis recall "query"             Cogito Hermeneutics explicit recall
  fidelis orient "message"           automatic memory-routing decision + recall
  fidelis inquire "request"          bounded evidence inquiry (opt-in)
  fidelis route-turn "message"       host orientation-first route (same /orient)
  fidelis recall-legacy "query"      legacy two-stage recall for comparison
  fidelis query  "query"             simple vector query (no filter)
  fidelis recent                     list recently recorded memories
  fidelis get    RECORD_ID            fetch a memory and its correction chain
  fidelis store  "text"              store text verbatim (preferred write path)
  fidelis add    "text"              add a memory (verbatim; --extract for legacy path)
  fidelis seed   ~/memory/ ~/notes/  bulk-seed from markdown files
  fidelis health                     check server health
  fidelis capabilities               inspect deterministic runtime capabilities
  fidelis corpus                     inspect, back up, or restore a stopped local store
  fidelis embedding-backfill         inspect or backfill an explicitly selected offline store
  fidelis relation-backfill-dry-run records.json
  fidelis server                     start the server (alias for fidelis-server)

Memory commands use the HTTP server. After `fidelis init` the service runs
under your OS service manager (launchd on macOS, systemd on Linux).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

from fidelis import __version__
from fidelis.config import DEFAULT_EMBED_MODEL, DEFAULT_OLLAMA_URL


def _base_url() -> str:
    # FIDELIS_PORT preferred; COGITO_PORT kept as backwards-compat alias.
    port = os.environ.get("FIDELIS_PORT") or os.environ.get("COGITO_PORT", "19420")
    return f"http://127.0.0.1:{port}"


def _server_error(exc: BaseException) -> None:
    """Print a clean error + exit. Catches the full family of socket-level
    failures so users never see a Python traceback for server-side issues."""
    msg = str(exc) or type(exc).__name__
    print(f"Error: fidelis-server unreachable or unhealthy at {_base_url()}", file=sys.stderr)
    print(f"  reason: {msg}", file=sys.stderr)
    print("  • If you haven't installed the service: `fidelis init`", file=sys.stderr)
    print("  • If the service is installed: `tail ~/.fidelis/server.log`", file=sys.stderr)
    sys.exit(1)


def _post(path: str, payload: dict, *, structured_errors: bool = False) -> dict:
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        f"{_base_url()}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as e:
        try:
            body = json.loads(e.read())
        except (OSError, json.JSONDecodeError):
            body = {}
        if not isinstance(body, dict):
            body = {}
        if path in {"/store", "/add"} and body.get("status") in {"rejected", "unknown"}:
            return body
        if not structured_errors:
            _server_error(e)
        body.setdefault("error", f"fidelis-server returned HTTP {e.code}")
        return body
    except (urllib.error.URLError, OSError, json.JSONDecodeError) as e:
        _server_error(e)


def _get(path: str) -> dict:
    try:
        with urllib.request.urlopen(f"{_base_url()}{path}", timeout=5) as resp:
            return json.loads(resp.read())
    except (urllib.error.URLError, OSError, json.JSONDecodeError) as e:
        _server_error(e)


def _temporal_label(temporal: dict, *, unavailable: bool = False) -> str:
    """Preserve validity warnings even when correction links can't be checked."""
    status = temporal.get("status") or "unknown"
    label = status
    if status == "superseded" and temporal.get("superseded_by"):
        label += f" by {', '.join(temporal['superseded_by'])}"
    elif status == "expired" and temporal.get("valid_to"):
        label += f" (valid_to {temporal['valid_to']})"
    elif status == "not_yet_valid" and temporal.get("valid_from"):
        label += f" (valid_from {temporal['valid_from']})"
    if unavailable or temporal.get("index") == "unavailable":
        warning = "supersession unknown (temporal index unavailable)"
        return warning if status in ("current", "unknown") else f"{label}, {warning}"
    return label


def _print_search(result: dict, *, raw: bool) -> None:
    _raise_response_error(result, raw=raw)
    status = (
        result.get("retrieval_status")
        or result.get("legacy_retrieval_status")
        or result.get("status")
    )
    # The opt-in evidence envelope carries the same hits under "evidence".
    memories = result.get("memories", result.get("evidence", []))
    coverage = result.get("retrieval_coverage") or {}
    query_coverage = coverage.get("query_coverage")
    # Older evidence envelopes report a failed retrieval without coverage.
    sources = result.get("source_health") or []
    no_path = any(
        isinstance(source, dict) and source.get("source") == "atomic_memory"
        and source.get("state") in ("error", "unavailable") and source.get("actual_path") == "none"
        for source in sources
    )
    failed = query_coverage == "failed" or status == "failed" or no_path
    if raw:
        print(json.dumps(result, indent=2))
    if failed and not memories:
        if not raw:
            print("Error: memory search failed.", file=sys.stderr)
        raise SystemExit(1)
    if raw:
        return
    if status == "not_needed":
        print("Memory retrieval not needed.")
        return
    method = result.get("method") or ""
    # A current record may still fail to support the requested comparison.
    evidence_status = result.get("status") if "evidence" in result else status
    if memories and evidence_status == "no_supported_result":
        print("Warning: no supported result for this question.", file=sys.stderr)
    incomplete = (
        evidence_status in ("degraded_evidence", "incomplete_evidence")
        or result.get("degraded")
        or method.startswith("hybrid_fallback_no_embed")
    )
    if failed or query_coverage == "partial" or incomplete:
        print("Warning: search may be incomplete. Check --raw for details.", file=sys.stderr)
    history = coverage.get("historical_index")
    if history in ("legacy_unverified", "partial"):
        state = "unverified" if history == "legacy_unverified" else "partial"
        print(f"Warning: historical embedding coverage is {state}.", file=sys.stderr)
    if not memories:
        message = "Search did not run." if query_coverage == "not_run" else "No memories returned."
        print(message + (f" (method: {method})" if method else ""))
        return
    tag = f" [{method}]" if method else ""
    print(f"{len(memories)} memories{tag}:\n")
    for i, m in enumerate(memories, 1):
        score = f"  score {m['score']:.3f}" if m.get("score") is not None else ""
        temporal = m.get("temporal") or {}
        label = _temporal_label(temporal)
        pointer = m.get("supersession") or {}
        if pointer.get("status"):
            flag = f"flagged {pointer['status']}"
            label = flag if label == "current" else f"{label}, {flag}"
        grouped = (m.get("exact_text_group") or {}).get("suppressed_count")
        if grouped:
            label += f", {grouped} more with identical text (see --raw)"
        recorded = temporal.get("recorded_at") or "unknown"
        print(f"  [{i}] id={m.get('id') or 'unknown'} [{label}] recorded={recorded}{score}")
        print(f"      {m['text']}")
        print()


def cmd_recall(args):
    payload = {
        "text": args.query,
        "limit": args.limit,
        "automatic": False,
        "session_id": getattr(args, "session_id", f"cli-process:{os.getpid()}"),
        "turn_id": getattr(args, "turn_id", "unavailable"),
    }
    if args.since:
        payload["since"] = args.since
    _print_search(_post("/orient", payload), raw=args.raw)


def cmd_recall_legacy(args):
    payload = {
        "text": args.query,
        "limit": args.limit,
        "threshold": args.threshold,
    }
    if args.since:
        payload["since"] = args.since
    _print_search(_post("/recall", payload), raw=args.raw)


def cmd_orient(args):
    result = _post(
        "/orient",
        {
            "text": args.message,
            "limit": args.limit,
            "automatic": True,
            "recent_turns": args.recent_turn or [],
            "session_id": getattr(args, "session_id", f"cli-process:{os.getpid()}"),
            "turn_id": getattr(args, "turn_id", "unavailable"),
        },
    )
    _print_search(result, raw=args.raw)


def cmd_inquire(args):
    policy: dict[str, object] = {}
    if args.max_passes is not None:
        policy["maximum_passes"] = args.max_passes
    if args.max_records is not None:
        policy["maximum_selected_records"] = args.max_records
    overrides: dict[str, object] = {}
    if args.operation is not None:
        overrides["operation"] = args.operation
    result = _post(
        "/inquire",
        {
            "query": args.query,
            "policy": policy or "auto",
            "include_trace": bool(args.trace),
            "overrides": overrides,
        },
    )
    if args.raw:
        print(json.dumps(result, indent=2))
        return
    if "error" in result:
        print(f"Error: {result['error']}", file=sys.stderr)
        raise SystemExit(1)
    print(
        f"disposition: {result.get('disposition', 'unknown')}  |  "
        f"stop: {result.get('stop_reason', 'unknown')}"
    )
    records = result.get("records", [])
    if not records:
        print("No evidence records selected.")
    for index, record in enumerate(records, 1):
        print(f"\n[{index}] {record.get('record_id', 'unknown-record')}")
        print(f"    {record.get('text', '')}")
        if record.get("source_pointer"):
            print(f"    source: {record['source_pointer']}")
    missing = result.get("missing_roles", [])
    if missing:
        print(f"\nmissing roles: {', '.join(str(role) for role in missing)}")


def cmd_recall_hybrid(args):
    payload = {
        "text": args.query,
        "limit": args.limit,
        "tier": args.tier,
        "top_k": args.top_k,
    }
    _print_search(_post("/recall_hybrid", payload), raw=args.raw)


def cmd_query(args):
    result = _post("/query", {"text": args.query, "limit": args.limit})
    _print_search(result, raw=args.raw)


def _raise_response_error(result: dict, *, raw: bool) -> None:
    error = result.get("error")
    if not error:
        return
    if raw:
        print(json.dumps(result, indent=2))
    else:
        print(f"Error: {error}", file=sys.stderr)
    raise SystemExit(1)


def _recent_limit(value: str) -> int:
    try:
        limit = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("limit must be an integer from 1 to 50") from exc
    if not 1 <= limit <= 50:
        raise argparse.ArgumentTypeError("limit must be from 1 to 50")
    return limit


def _print_chain(entries: list, label: str, *, unavailable: bool, forward: bool = False) -> None:
    print(f"{label}:")
    if not entries:
        print("  (unknown)" if unavailable and forward else "  (nothing)")
        return
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        recorded = entry.get("recorded_at") or "unknown"
        print(
            f"  {entry.get('id')} [{_temporal_label(entry, unavailable=unavailable)}] "
            f"recorded {recorded} {entry.get('text', '')}"
        )


def cmd_get(args):
    result = _post("/get", {"id": args.record_id}, structured_errors=True)
    _raise_response_error(result, raw=args.raw)
    if args.raw:
        print(json.dumps(result, indent=2))
        return

    temporal = result.get("temporal") or {}
    print(f"id: {result.get('id')}")
    print(f"text: {result.get('text', '')}")
    if result.get("source"):
        print(f"source: {result['source']}")
    unavailable = result.get("index") == "unavailable" or temporal.get("index") == "unavailable"
    print(f"status: {_temporal_label(temporal, unavailable=unavailable)}")
    print(f"recorded_at: {temporal.get('recorded_at') or 'unknown'}")
    _print_chain(
        result.get("supersedes") or [], "supersedes (oldest last)", unavailable=unavailable,
    )
    _print_chain(
        result.get("superseded_by") or [], "superseded_by (newest last)",
        unavailable=unavailable, forward=True,
    )
    if unavailable:
        print("(temporal index unavailable -- chain may be incomplete)")


def cmd_recent(args):
    payload = {"limit": args.limit, "kind": args.kind}
    if args.since is not None:
        payload["since"] = args.since
    result = _post("/recent", payload, structured_errors=True)
    _raise_response_error(result, raw=args.raw)
    if args.raw:
        print(json.dumps(result, indent=2))
        return

    records = result.get("records", [])
    unavailable = result.get("index") == "unavailable"
    if not records:
        note = result.get("note")
        message = "0 memories."
        if unavailable:
            message = "Recent memories unavailable (temporal index unavailable)."
        print(message + (f" {note}" if note else ""))
        return
    since_note = f" since {args.since}" if args.since else ""
    print(f"{len(records)} memories{since_note} (kind={args.kind}):")
    for index, record in enumerate(records, 1):
        recorded = record.get("recorded_at") or "unknown"
        source = f" source={record['source']}" if record.get("source") else ""
        supersedes = record.get("supersedes") or []
        correction = f" supersedes={','.join(supersedes)}" if supersedes else ""
        print(
            f"  [{index}] id={record.get('id')} "
            f"[{_temporal_label(record, unavailable=unavailable)}] recorded={recorded}"
            f"{source}{correction}"
        )
        print(f"      {record.get('text', '')}")


def _store_verbatim(text: str) -> None:
    # Verbatim store — no extraction LLM, the agent's text IS the memory.
    # Matches the MCP fidelis_store tool and the server's documented preferred write path.
    result = _post("/store", {"text": text})
    if "error" in result and result.get("status") not in {"rejected", "unknown"}:
        print(f"Error: {result['error']}", file=sys.stderr)
        sys.exit(1)
    if result.get("status") == "queued":
        print(f"Queued (deferred write, server dependency down): {result.get('id', '?')}")
        if result.get("reason"):
            print(f"  reason: {result['reason']}", file=sys.stderr)
        return
    status = result.get("status")
    if status == "duplicate":
        print(f"Duplicate: already stored as {result.get('id', '?')}")
        return
    if status == "rejected":
        print(f"Rejected: {result.get('reason', 'write refused')}", file=sys.stderr)
        if result.get("attempted_ids"):
            print("Attempted IDs: " + ", ".join(result["attempted_ids"]), file=sys.stderr)
        if result.get("next_action"):
            print(result["next_action"], file=sys.stderr)
        sys.exit(1)
    if status != "stored":
        print("Write outcome unknown; recall before retrying.", file=sys.stderr)
        if result.get("attempted_ids"):
            print("Attempted IDs: " + ", ".join(result["attempted_ids"]), file=sys.stderr)
        if result.get("next_action"):
            print(result["next_action"], file=sys.stderr)
        sys.exit(1)
    print(f"Stored 1 memory: {result.get('id', '?')}")


def cmd_store(args):
    _store_verbatim(" ".join(args.text))


def cmd_add(args):
    text = " ".join(args.text)
    if not args.extract:
        # Default: verbatim — same path as `fidelis store`, kept for muscle memory.
        _store_verbatim(text)
        return
    # Legacy extraction path: mem0 summarises raw text via the extraction LLM.
    # Off by default because fidelis's fidelity guarantee is verbatim storage;
    # only useful when cfg llm_model is a real (non-noop) extraction model.
    result = _post("/add", {"text": text})
    if result.get("status") == "queued":
        print(f"Queued (awaiting replay): {result.get('id', '?')}")
        return
    if result.get("status") in {"partial", "rejected", "unknown"}:
        print(f"{result['status']}: {result.get('reason', 'write incomplete')}", file=sys.stderr)
        for action in result.get("actions", []):
            print(f"  {action.get('event')} {action.get('id')}", file=sys.stderr)
        if result.get("attempted_ids"):
            print("Attempted IDs: " + ", ".join(result["attempted_ids"]), file=sys.stderr)
        print(result.get("next_action", "Inspect the outcome before retrying the input."), file=sys.stderr)
        sys.exit(1)
    if "error" in result:
        print(f"Error: {result['error']}", file=sys.stderr)
        sys.exit(1)
    if result.get("status") == "applied":
        for action in result.get("actions", []):
            print(f"Applied {action['event']}: {action['id']}")
        return
    if result.get("degraded"):
        print(
            f"status={result.get('status', 'stored')} "
            f"degraded={result['degraded']} "
            f"id={result.get('id', '?')} count={result.get('count', 0)}"
        )
        print(
            "Warning: extraction did not produce facts; the original input "
            "was stored verbatim as a durability fallback.",
            file=sys.stderr,
        )
        return
    print(f"Added {result.get('count', 0)} memories.")
    for m in result.get("memories", []):
        print(f"  → {m}")


def cmd_health(args):
    from fidelis.diagnostics import format_health_count, health_problems

    result = _get("/health")
    for _ in range(20):
        if result.get("probe_refreshing") is not True:
            break
        time.sleep(0.5)  # The status is not final while the service is checking itself.
        result = _get("/health")
    status = result.get("status", "unknown")
    count = format_health_count(result)
    version = result.get("version", "?")
    calibrated = "yes" if result.get("calibrated") else "no"
    has_snapshot = "yes" if result.get("snapshot") else "no"
    print(f"status: {status}  |  memories: {count}  |  version: {version}  |  calibrated: {calibrated}  |  snapshot: {has_snapshot}")
    for problem in health_problems(result):
        print(f"problem: {problem}")
    if status != "ok":
        raise SystemExit(1)


def cmd_doctor(args):
    from fidelis.diagnostics import doctor

    raise SystemExit(doctor(_base_url(), args.config))


def cmd_demo(args):
    from fidelis.demo import cmd_demo as run

    raise SystemExit(run(args))


def cmd_capabilities(args):
    print(json.dumps(_get("/capabilities"), indent=2, sort_keys=True))


def cmd_corpus(args):
    from fidelis.chroma_metadata import OfflineChromaError
    from fidelis.corpus import CorpusError, backup_corpus, inspect_corpus, restore_corpus
    from fidelis.store_lease import StoreBusyError

    try:
        if args.operation == "inspect":
            report = inspect_corpus(
                args.store, collection=args.collection, user_id=args.user_id,
                after=args.after, limit=args.limit,
            )
        elif args.operation == "backup":
            report = backup_corpus(args.store, args.output)
        else:
            report = restore_corpus(args.backup, args.output, expected_sha256=args.expect_sha256)
    except (CorpusError, OfflineChromaError, StoreBusyError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    print(json.dumps(report, indent=2, ensure_ascii=True))


def cmd_embedding_backfill(args):
    from fidelis.embedding_backfill import BackfillError, run_embedding_backfill
    from fidelis.store_lease import StoreBusyError

    try:
        report = run_embedding_backfill(
            args.store,
            collection=args.collection,
            user_id=args.user_id,
            model=args.model,
            model_digest=args.model_digest,
            batch_size=args.batch_size,
            apply=args.apply,
            expected_collection_id=args.expect_collection_id,
            ollama_url=args.ollama_url,
        )
    except (BackfillError, StoreBusyError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    except Exception as exc:
        print(f"Error: backfill backend unavailable ({type(exc).__name__})", file=sys.stderr)
        raise SystemExit(1) from exc
    print(json.dumps(report, indent=2, sort_keys=True))
    if report["failure"]:
        raise SystemExit(1)


def cmd_relation_backfill_dry_run(args):
    from pathlib import Path

    from fidelis.relation_envelope import dry_run_backfill_relation_envelopes

    try:
        payload = json.loads(Path(args.input_json).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"Error: cannot read input JSON: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    records = payload.get("records") if isinstance(payload, dict) else payload
    if not isinstance(records, list) or any(not isinstance(item, dict) for item in records):
        print("Error: input must be a JSON list or an object with a records list", file=sys.stderr)
        raise SystemExit(2)
    session_sidecar = (
        payload.get("session_sidecar")
        if isinstance(payload, dict)
        else None
    )
    snapshot_hashes = (
        payload.get("snapshot_hashes")
        if isinstance(payload, dict)
        else None
    )
    if session_sidecar is not None and not isinstance(session_sidecar, dict):
        print("Error: session_sidecar must be an object", file=sys.stderr)
        raise SystemExit(2)
    if snapshot_hashes is not None and not isinstance(snapshot_hashes, dict):
        print("Error: snapshot_hashes must be an object", file=sys.stderr)
        raise SystemExit(2)
    print(
        json.dumps(
            dry_run_backfill_relation_envelopes(
                records,
                session_sidecar=session_sidecar,
                snapshot_hashes=snapshot_hashes,
            ),
            indent=2,
            sort_keys=True,
        )
    )


def cmd_seed(args):
    from pathlib import Path
    from fidelis.seed import seed

    from fidelis.config import load
    sources = [Path(s) for s in args.sources]
    cfg = {} if args.dry_run else load()
    stats = seed(
        sources=sources,
        base_url=_base_url(),
        cfg=cfg,
        glob_pattern=args.glob,
        dry_run=args.dry_run,
        force=args.force,
        verbose=args.verbose,
        delay_ms=args.delay,
        use_add=args.add,
        resend_legacy=args.resend_legacy,
        adopt_legacy=args.adopt_legacy,
        retry_queued=args.retry_queued,
        resolve_write=args.resolve_write,
    )
    if stats["errors"]:
        raise SystemExit(1)
    if stats["queued"]:
        raise SystemExit(2)


def cmd_snapshot(args):
    import os
    import sys
    from fidelis.config import load, mem0_config
    from fidelis.snapshot import snapshot

    cfg = load(args.config)

    site = os.environ.get("COGITO_SITE_PACKAGES")
    if site and site not in sys.path:
        sys.path.insert(0, site)

    from mem0 import Memory  # type: ignore
    memory = Memory.from_config(mem0_config(cfg))

    snapshot(memory, cfg, n=args.sample, dry_run=args.dry_run, rebuild=args.rebuild)


def cmd_calibrate(args):
    import os
    import sys
    from fidelis.config import load, mem0_config
    from fidelis.calibrate import calibrate

    cfg = load(args.config)

    site = os.environ.get("COGITO_SITE_PACKAGES")
    if site and site not in sys.path:
        sys.path.insert(0, site)

    from mem0 import Memory  # type: ignore
    memory = Memory.from_config(mem0_config(cfg))

    calibrate(memory, cfg, n=args.sample, dry_run=args.dry_run)


def cmd_server(args):
    # Delegate to server.main(). Strip the consumed "server" subcommand
    # (and any remaining argv) so the server's own argparse doesn't see it.
    import sys as _sys
    _sys.argv = [_sys.argv[0]]
    from fidelis.server import main as server_main
    server_main()


def main():
    parser = argparse.ArgumentParser(
        prog="fidelis",
        description=(
            "Fidelis — local agent memory with deterministic automatic "
            "orientation and provenance-preserving recall"
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # recall — integrated explicit path
    p_recall = sub.add_parser("recall", help="Explicit recall through Cogito Hermeneutics")
    p_recall.add_argument("query")
    p_recall.add_argument("--limit", type=int, default=50)
    p_recall.add_argument("--threshold", type=float, default=400.0)
    p_recall.add_argument("--since", help="ISO 8601 date string to filter memories created after this date (e.g., 2026-04-01)")
    p_recall.add_argument("--raw", action="store_true")
    p_recall.add_argument("--session-id", default=f"cli-process:{os.getpid()}")
    p_recall.add_argument("--turn-id", default="unavailable")
    p_recall.set_defaults(func=cmd_recall)

    # orient — integrated automatic decision path
    p_orient = sub.add_parser("orient", help="Automatic memory-routing decision + recall")
    p_orient.add_argument("message")
    p_orient.add_argument("--limit", type=int, default=5)
    p_orient.add_argument("--recent-turn", action="append", default=[])
    p_orient.add_argument("--raw", action="store_true")
    p_orient.add_argument("--session-id", default=f"cli-process:{os.getpid()}")
    p_orient.add_argument("--turn-id", default="unavailable")
    p_orient.set_defaults(func=cmd_orient)

    p_inquire = sub.add_parser(
        "inquire",
        help=(
            "Run opt-in bounded evidence inquiry; returns evidence and "
            "missingness, never a generated answer"
        ),
    )
    p_inquire.add_argument("query")
    p_inquire.add_argument(
        "--operation",
        choices=["verify_claim", "evaluate_decision", "trace_evolution"],
        help="Explicit closed inquiry operation when deterministic parsing is insufficient",
    )
    p_inquire.add_argument("--max-passes", type=int, choices=range(1, 4))
    p_inquire.add_argument("--max-records", type=int, choices=range(1, 13))
    p_inquire.add_argument(
        "--trace",
        action="store_true",
        help="Include the bounded pass and ranking trace",
    )
    p_inquire.add_argument("--raw", action="store_true")
    p_inquire.set_defaults(func=cmd_inquire)

    p_route = sub.add_parser(
        "route-turn",
        help=(
            "Host orientation-first route for past-work/decision/history turns; "
            "the host remains responsible for invocation"
        ),
    )
    p_route.add_argument("message")
    p_route.add_argument("--limit", type=int, default=5)
    p_route.add_argument("--recent-turn", action="append", default=[])
    p_route.add_argument("--raw", action="store_true")
    p_route.add_argument("--session-id", default=f"cli-process:{os.getpid()}")
    p_route.add_argument("--turn-id", default="unavailable")
    p_route.set_defaults(func=cmd_orient)

    # legacy recall retained for rollback and same-case comparisons
    p_recall_legacy = sub.add_parser("recall-legacy", help="Legacy two-stage recall")
    p_recall_legacy.add_argument("query")
    p_recall_legacy.add_argument("--limit", type=int, default=50)
    p_recall_legacy.add_argument("--threshold", type=float, default=400.0)
    p_recall_legacy.add_argument("--since")
    p_recall_legacy.add_argument("--raw", action="store_true")
    p_recall_legacy.set_defaults(func=cmd_recall_legacy)

    # recall-hybrid (BM25 + dense + RRF + tiered LLM)
    p_hybrid = sub.add_parser(
        "recall-hybrid",
        help="Hybrid BM25+dense+RRF recall with a local zero-LLM default.",
    )
    p_hybrid.add_argument("query")
    p_hybrid.add_argument("--limit", type=int, default=50)
    p_hybrid.add_argument(
        "--tier", choices=["zero_llm", "filter", "flagship"], default="zero_llm",
        help="Retrieval tier: zero_llm (default) | filter (experimental) | flagship (experimental)",
    )
    p_hybrid.add_argument("--top-k", type=int, default=5, help="Candidates shown to reranker")
    p_hybrid.add_argument("--raw", action="store_true")
    p_hybrid.set_defaults(func=cmd_recall_hybrid)

    # query
    p_query = sub.add_parser("query", help="Simple vector query (no filter)")
    p_query.add_argument("query")
    p_query.add_argument("--limit", type=int, default=5)
    p_query.add_argument("--raw", action="store_true")
    p_query.set_defaults(func=cmd_query)

    # read-only record browsing
    p_recent = sub.add_parser("recent", help="List recently recorded memories")
    p_recent.add_argument("--limit", type=_recent_limit, default=10)
    p_recent.add_argument("--kind", choices=("all", "corrections"), default="all")
    p_recent.add_argument("--since", help="ISO 8601 lower bound for recorded_at")
    p_recent.add_argument("--raw", action="store_true")
    p_recent.set_defaults(func=cmd_recent)

    p_get = sub.add_parser("get", help="Fetch a memory and its correction chain")
    p_get.add_argument("record_id")
    p_get.add_argument("--raw", action="store_true")
    p_get.set_defaults(func=cmd_get)

    # store — explicit verbatim write (the server's preferred write path)
    p_store = sub.add_parser("store", help="Store text verbatim (no extraction LLM)")
    p_store.add_argument("text", nargs="+")
    p_store.set_defaults(func=cmd_store)

    # add
    p_add = sub.add_parser("add", help="Add a memory (verbatim store by default)")
    p_add.add_argument("text", nargs="+")
    p_add.add_argument(
        "--extract", action="store_true",
        help="Summarise text into facts via the mem0 extraction LLM (legacy /add path)",
    )
    p_add.set_defaults(func=cmd_add)

    # health
    p_health = sub.add_parser("health", help="Check server health")
    p_health.set_defaults(func=cmd_health)

    p_doctor = sub.add_parser("doctor", help="Check local service and embedding setup")
    p_doctor.add_argument("--config", help="Configuration used by the server")
    p_doctor.set_defaults(func=cmd_doctor)

    p_demo = sub.add_parser("demo", help="Try an exact store and recall in a temporary installation")
    p_demo.add_argument("--ollama-url", default=os.environ.get("COGITO_OLLAMA_URL", DEFAULT_OLLAMA_URL))
    p_demo.add_argument("--model", default=os.environ.get("COGITO_EMBED_MODEL", DEFAULT_EMBED_MODEL))
    p_demo.set_defaults(func=cmd_demo)

    p_capabilities = sub.add_parser(
        "capabilities",
        help="Show deterministic build, feature, schema, and invocation state",
    )
    p_capabilities.set_defaults(func=cmd_capabilities)

    p_corpus = sub.add_parser("corpus", help="Inspect or recover a stopped local store")
    corpus = p_corpus.add_subparsers(dest="operation", required=True)

    p_inspect = corpus.add_parser("inspect", help="Read exact records and correction status")
    p_inspect.add_argument("--store", required=True)
    p_inspect.add_argument("--collection", required=True)
    p_inspect.add_argument("--user-id", required=True)
    p_inspect.add_argument("--limit", type=int, default=50)
    p_inspect.add_argument("--after", type=int, default=0, help="Previous page's next_cursor")
    p_inspect.set_defaults(func=cmd_corpus)

    p_backup = corpus.add_parser("backup", help="Verify a copy of the local corpus")
    p_backup.add_argument("--store", required=True)
    p_backup.add_argument("--output", required=True, help="New backup directory")
    p_backup.set_defaults(func=cmd_corpus)

    p_restore = corpus.add_parser("restore", help="Verify a backup into a fresh directory")
    p_restore.add_argument("--backup", required=True)
    p_restore.add_argument("--output", required=True, help="New recovery directory")
    p_restore.add_argument("--expect-sha256", required=True, help="Digest printed by corpus backup")
    p_restore.set_defaults(func=cmd_corpus)

    from fidelis.embedding_backfill import DEFAULT_BATCH_SIZE, MAX_BATCH_SIZE

    p_embeddings = sub.add_parser(
        "embedding-backfill", help="Inspect or backfill one batch in an explicit offline store",
    )
    p_embeddings.add_argument("--store", required=True, help="Path to the existing Chroma store")
    p_embeddings.add_argument("--collection", required=True, help="Canonical Chroma collection")
    p_embeddings.add_argument("--user-id", required=True, help="Fidelis storage namespace")
    p_embeddings.add_argument("--model", required=True, help="Configured Ollama embedding model")
    p_embeddings.add_argument("--model-digest", required=True, help="Full Ollama SHA-256 model digest")
    p_embeddings.add_argument(
        "--batch-size", type=int, default=DEFAULT_BATCH_SIZE, metavar=f"1..{MAX_BATCH_SIZE}",
    )
    p_embeddings.add_argument(
        "--ollama-url", default="http://127.0.0.1:11434", help="Local Ollama embedding endpoint",
    )
    p_embeddings.add_argument("--apply", action="store_true", help="Commit one batch")
    p_embeddings.add_argument(
        "--expect-collection-id", help="Collection ID returned by inspection (required with --apply)",
    )
    p_embeddings.set_defaults(func=cmd_embedding_backfill)

    p_backfill = sub.add_parser(
        "relation-backfill-dry-run",
        help=(
            "Classify deterministic legacy provenance/relation coverage from "
            "JSON; never writes"
        ),
    )
    p_backfill.add_argument("input_json")
    p_backfill.set_defaults(func=cmd_relation_backfill_dry_run)

    # seed
    p_seed = sub.add_parser("seed", help="Bulk-seed store from markdown/text files")
    p_seed.add_argument("sources", nargs="*", help="Dirs or files to seed from")
    p_seed.add_argument("--glob", default="*.md", help="File pattern (default: *.md)")
    p_seed.add_argument("--dry-run", action="store_true", help="Preview local chunk counts and sizes offline, without curation or writes")
    p_seed.add_argument("--force", action="store_true", help="Rescan unchanged files, skipping acknowledged items")
    recovery = p_seed.add_mutually_exclusive_group()
    recovery.add_argument("--resolve-write", metavar="ID",
                          help="Acknowledge a held receipt after reconciling affected records")
    recovery.add_argument("--adopt-legacy", action="store_true",
                          help="Trust older acknowledgements for this verified destination")
    recovery.add_argument("--resend-legacy", action="store_true",
                        help="Allow resending notes whose old checkpoints lack a store identity")
    p_seed.add_argument("--retry-queued", metavar="ID",
                        help="Resubmit one receipt only after confirming replay failed")
    p_seed.add_argument("--verbose", "-v", action="store_true")
    p_seed.add_argument("--delay", type=int, default=0, help="ms between /store calls (default: 0)")
    p_seed.add_argument("--add", action="store_true", help="Use /add (mem0 extraction) instead of agent-curated /store")
    p_seed.set_defaults(func=cmd_seed)

    # snapshot
    p_snap = sub.add_parser("snapshot", help="Build compressed index (zer0dex-style MEMORY.md layer)")
    p_snap.add_argument("--sample", type=int, default=500, help="Memories to sample (default: 500)")
    p_snap.add_argument("--dry-run", action="store_true", help="Preview without writing")
    p_snap.add_argument("--rebuild", action="store_true", help="Force rebuild even if snapshot exists")
    p_snap.add_argument("--config", help="Path to .cogito.json")
    p_snap.set_defaults(func=cmd_snapshot)

    # calibrate
    p_cal = sub.add_parser("calibrate", help="Extract vocab bridge from corpus (one-time)")
    p_cal.add_argument("--sample", type=int, default=200, help="Number of memories to sample (default: 200)")
    p_cal.add_argument("--dry-run", action="store_true", help="Preview mappings, don't write config")
    p_cal.add_argument("--config", help="Path to .cogito.json")
    p_cal.set_defaults(func=cmd_calibrate)

    # server
    p_server = sub.add_parser("server", help="Start the fidelis server")
    p_server.set_defaults(func=cmd_server)

    # init — install + start fidelis-server as a system service
    p_init = sub.add_parser(
        "init",
        help="Install + start fidelis-server as a launchd/systemd service (auto-starts on reboot)",
    )
    p_init.add_argument("--uninstall", action="store_true",
                        help="Stop service + remove the unit/plist")
    p_init.add_argument("--port", type=int)
    p_init.add_argument("--label")
    p_init.add_argument("--force", action="store_true")
    p_init.add_argument("--dry-run", action="store_true")
    p_init.add_argument("--migrate", action="store_true")
    p_init.set_defaults(func=lambda a: sys.exit(_cmd_init(a)))

    # watch — auto-ingest a directory
    p_watch = sub.add_parser("watch", help="Auto-ingest markdown/text files from a directory")
    p_watch.add_argument("path", help="Directory to watch")
    p_watch.add_argument("--glob", nargs="+", default=None,
                         help="Glob patterns (default: *.md *.txt)")
    p_watch.add_argument("--max-files", type=int, default=500,
                         help="Initial-scan cap (default: 500)")
    p_watch.add_argument("--interval", type=float, default=5.0,
                         help="Poll interval in seconds (default: 5.0)")
    p_watch.add_argument("--once", action="store_true",
                         help="Initial scan only, don't poll continuously")
    p_watch.add_argument("--verbose", "-v", action="store_true")
    p_watch.set_defaults(func=lambda a: sys.exit(_cmd_watch(a)))

    # mcp — manage agent-client MCP integration
    p_mcp = sub.add_parser("mcp", help="Manage Claude Code, Codex, Cursor, GitHub Copilot CLI, Gemini CLI, or OpenClaw MCP integration")
    mcp_sub = p_mcp.add_subparsers(dest="mcp_command", required=True)
    p_mcp_serve = mcp_sub.add_parser("serve", help="Run the MCP server over stdio")
    p_mcp_serve.set_defaults(func=lambda a: sys.exit(_cmd_mcp_serve(a)))
    p_mcp_install = mcp_sub.add_parser("install", help="Install the fidelis MCP server into an agent client")
    p_mcp_install.add_argument("--client", choices=("claude", "codex", "cursor", "copilot", "gemini", "openclaw"), default="claude",
                               help="MCP client to configure (default: claude)")
    p_mcp_install.add_argument("--settings",
                               help="Config file to edit: explicit Claude MCP JSON "
                                    "(default: register through Claude Code at user scope) or Copilot CLI mcp-config.json "
                                    "(default ~/.copilot/mcp-config.json, or $COPILOT_HOME), or Cursor mcp.json "
                                    "(default ~/.cursor/mcp.json). For OpenClaw this "
                                    "is the config the delegated openclaw CLI writes, via $OPENCLAW_CONFIG_PATH "
                                    "(default ~/.openclaw/openclaw.json)")
    p_mcp_install.add_argument("--scope", choices=("user", "project"), default=None,
                               help="Gemini CLI only: which settings.json `gemini mcp` writes — "
                                    "user (~/.gemini/settings.json, the fidelis default) or "
                                    "project (./.gemini/settings.json)")
    p_mcp_install.add_argument("--force", action="store_true",
                               help="Overwrite an existing 'fidelis' entry even if it doesn't look like ours. "
                                    "Native Claude user-scope conflicts must be resolved in Claude Code.")
    p_mcp_install.set_defaults(func=lambda a: sys.exit(_cmd_mcp_install(a)))
    p_mcp_uninstall = mcp_sub.add_parser("uninstall", help="Remove the fidelis MCP server from an agent client")
    p_mcp_uninstall.add_argument("--client", choices=("claude", "codex", "cursor", "copilot", "gemini", "openclaw"), default="claude",
                                 help="MCP client to configure (default: claude)")
    p_mcp_uninstall.add_argument("--settings",
                                 help="Config file to edit (explicit Claude MCP JSON, Copilot CLI "
                                      "mcp-config.json, Cursor mcp.json, or OpenClaw openclaw.json)")
    p_mcp_uninstall.add_argument("--scope", choices=("user", "project"), default=None,
                                 help="Gemini CLI only: which settings.json to remove from "
                                      "(default: user)")
    p_mcp_uninstall.add_argument("--force", action="store_true",
                                 help="Remove an entry named 'fidelis' even if it doesn't look like ours "
                                      "(Copilot CLI, Gemini CLI, OpenClaw)")
    p_mcp_uninstall.set_defaults(func=lambda a: sys.exit(_cmd_mcp_uninstall(a)))
    p_mcp_status = mcp_sub.add_parser("status", help="Inspect saved MCP registration without changing it")
    p_mcp_status.add_argument("--client", choices=("claude", "codex", "cursor", "copilot", "gemini", "openclaw"), default="claude",
                              help="MCP client to inspect (default: claude)")
    p_mcp_status.add_argument("--settings",
                              help="Config file to read (Claude, Cursor, Copilot or OpenClaw only)")
    p_mcp_status.add_argument("--scope", choices=("user", "project"), default=None,
                              help="Gemini CLI only: settings scope to inspect (default: user)")
    p_mcp_status.set_defaults(func=lambda a: sys.exit(_cmd_mcp_status(a)))

    args = parser.parse_args()
    args.func(args)


# Lazy-imports for the new consumer-surface commands so the existing CLI startup
# isn't slowed by importing platform-specific modules.

def _cmd_init(args):
    from fidelis.init_cmd import cmd_init
    return cmd_init(args)


def _cmd_watch(args):
    from fidelis.watch_cmd import cmd_watch
    return cmd_watch(args)


def _cmd_mcp_install(args):
    from fidelis.mcp_cmd import cmd_mcp_install
    return cmd_mcp_install(args)


def _cmd_mcp_uninstall(args):
    from fidelis.mcp_cmd import cmd_mcp_uninstall
    return cmd_mcp_uninstall(args)


def _cmd_mcp_status(args):
    from fidelis.mcp_cmd import cmd_mcp_status
    return cmd_mcp_status(args)


def _cmd_sessions_ingest(args):
    from fidelis.sessions_cmd import cmd_ingest
    return cmd_ingest(args)


def _cmd_sessions_search(args):
    from fidelis.sessions_cmd import cmd_search
    return cmd_search(args)


def _cmd_sessions_list(args):
    from fidelis.sessions_cmd import cmd_list
    return cmd_list(args)


def _cmd_sessions_purge(args):
    from fidelis.sessions_cmd import cmd_purge
    return cmd_purge(args)


def _cmd_sessions_stats(args):
    from fidelis.sessions_cmd import cmd_stats
    return cmd_stats(args)


if __name__ == "__main__":
    main()


def _cmd_mcp_serve(args):
    from fidelis.mcp_server import main
    return main()
