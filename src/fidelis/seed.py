"""
cogito seed — bulk-seed the memory store from markdown/text files.

The agent (or a capable LLM) decides what to remember. Raw text is read,
a curation LLM (default: same filter endpoint as /recall) extracts a list
of atomic facts, and each fact is written verbatim via POST /store — no
mem0 extraction prompt involved.

When NO curation endpoint is configured, chunks are stored VERBATIM via POST
/store (never the noop:0b /add extraction, which silently stores zero) —
deduped by content hash in ~/.cogito/seeded_chunks.json so re-seeding an
edited file does not duplicate its unchanged sections.

Usage:
    cogito seed ~/memory/                          # seed all .md files
    cogito seed ~/memory/ ~/notes/sessions/        # multiple dirs
    cogito seed ~/memory/ --dry-run                # preview local chunk counts offline
    cogito seed ~/memory/ --force                  # rescan unchanged files, skip acknowledgements
    cogito seed ~/memory/ --glob "*.md"            # filter by pattern
    cogito seed ~/memory/ --add                    # use /add (mem0 extraction) instead

State is tracked in ~/.cogito/seeded.json (file path → mtime hash).
Checkpoints follow the store, collection and user. Verify older acknowledgements before reuse.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import sys
import time
import urllib.error
import urllib.request
from http.client import HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile

from filelock import FileLock

from fidelis.budget import _sync_directory, _unapplied_store, seed_destination


# ── chunking ───────────────────────────────────────────────────────────────

def _chunks_from_file(path: Path, max_chars: int = 3000) -> list[str]:
    """
    Split a markdown file into chunks by heading.
    Larger chunks than before — the curation LLM reads the full section
    and decides which facts matter, so we want enough context per chunk.
    """
    import re
    text = path.read_text(errors="replace")
    if not text.strip():
        return []

    sections = re.split(r"(?m)^(?=#{1,3} )", text)
    sections = [s.strip() for s in sections if s.strip()]

    chunks: list[str] = []
    for section in sections:
        if len(section) <= max_chars:
            chunks.append(section)
        else:
            paras = re.split(r"\n{2,}", section)
            buf = ""
            for para in paras:
                para = para.strip()
                if not para:
                    continue
                if buf and len(buf) + len(para) + 2 > max_chars:
                    chunks.append(buf)
                    buf = para
                else:
                    buf = (buf + "\n\n" + para).strip() if buf else para
            if buf:
                chunks.append(buf)

    return [c for c in chunks if len(c.strip()) >= 40]


# ── LLM curation ───────────────────────────────────────────────────────────

_CURATE_SYSTEM = (
    "You are a memory curator for an AI agent. "
    "Read the provided text and extract a list of atomic, self-contained facts "
    "worth remembering for future reference. Each fact must be independently "
    "understandable without the surrounding text. "
    "Focus on: decisions made, tools/versions/configs, bugs fixed, "
    "architecture choices, project names, people, deadlines, lessons learned, "
    "file paths, API shapes, and anything that would be useful weeks later. "
    "Discard: status updates that are now stale, meeting chatter with no outcome, "
    "and anything too vague to be actionable. "
    "Output ONLY a JSON array of strings — one fact per string, no explanation. "
    'Example: ["lintlang v0.3.1 published to PyPI", "mem0 v1.0.5 reads from payload[\\"data\\"]"]'
)


def _parse_facts(raw: str) -> list[str]:
    """Accept complete model replies, including fenced or consecutive arrays."""
    preamble = "here are the facts:"
    if raw.lower().startswith(preamble):
        raw = raw[len(preamble):].lstrip()
    if raw.startswith("```"):
        fence, _, rest = raw.partition("\n")
        body, _, closing = rest.rpartition("\n")
        if fence.strip().lower() not in {"```", "```json"} or closing.strip() != "```":
            raise ValueError("expected a complete JSON code block")
        raw = body.strip()
    # Some models (qwen) emit one ["fact"] per line instead of a single array.
    # Decode complete arrays, including brackets inside fact strings. Reject
    # partial output before any of its facts can mark the source complete.
    decoder = json.JSONDecoder()
    all_facts: list[str] = []
    if not raw:
        raise ValueError("empty curation response")
    while raw:
        parsed, end = decoder.raw_decode(raw)
        if not isinstance(parsed, list) or not all(
            isinstance(fact, str) and fact.strip() for fact in parsed
        ):
            raise ValueError("expected an array of nonempty strings")
        all_facts.extend(parsed)
        raw = raw[end:].lstrip()
    return all_facts


def _curate(text: str, endpoint: str, token: str, model: str, timeout: float) -> list[str]:
    """
    Call the filter LLM to extract curated facts from a text chunk.
    Returns a list of fact strings. A failed response leaves the chunk retryable.
    """
    payload = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": _CURATE_SYSTEM},
            {"role": "user", "content": f"Text to extract facts from:\n\n{text}"},
        ],
        "max_tokens": 1000,
        "temperature": 0,
    }).encode()

    req = urllib.request.Request(
        f"{endpoint}/v1/chat/completions",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            result = json.loads(resp.read())
        choice = result["choices"][0]
        if choice.get("finish_reason", "stop") != "stop":
            raise ValueError("incomplete curation response")
        # Try the intact reply first, so literal tags inside facts survive.
        # Free-form reasoning can contain quotes and draft JSON. Some models
        # omit the opening tag, so try only complete replies after a closing tag.
        raw = choice["message"]["content"].strip()
        while True:
            try:
                return _parse_facts(raw)
            except ValueError:
                _, separator, suffix = raw.partition("</think>")
                if not separator:
                    raise
                raw = suffix.lstrip()
    except (HTTPException, OSError, ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
        raise RuntimeError("curation failed; no facts were confirmed for this chunk") from exc


def _resolve_curation_endpoint(cfg: dict) -> tuple[str, str, str]:
    """Return (base_url, token, model) for the curation LLM."""
    endpoint = cfg.get("filter_endpoint", "")
    token = cfg.get("filter_token", "")
    model = cfg.get("curation_model", cfg.get("llm_model", "mistral:7b"))
    if endpoint and token:
        return endpoint.rstrip("/"), token, model

    api_key = cfg.get("anthropic_api_key", "")
    if api_key:
        return "https://api.anthropic.com", api_key, "claude-haiku-4-5-20251001"

    return "", "", model


# ── state tracking ──────────────────────────────────────────────────────────

def _state_path() -> Path:
    p = Path.home() / ".cogito" / "seeded.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _load_state() -> dict[str, str]:
    p = _state_path()
    if not p.exists():
        return {}
    state = json.loads(p.read_text())
    if not isinstance(state, dict) or not all(isinstance(v, str) for v in state.values()):
        raise ValueError("invalid file checkpoint")
    return state


def _write_checkpoint(path: Path, records: dict | list[str], *, durable: bool = False) -> None:
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(records, handle, indent=2)
            if durable:
                handle.flush()
                os.fsync(handle.fileno())
        temporary.replace(path)
        if durable:
            _sync_directory(path.parent)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _file_hash(path: Path) -> str:
    stat = path.stat()
    return f"{stat.st_size}:{stat.st_mtime_ns}"


def _chunk_state_path() -> Path:
    p = Path.home() / ".cogito" / "seeded_chunks.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _load_chunk_state() -> set[str]:
    p = _chunk_state_path()
    if not p.exists():
        return set()
    records = json.loads(p.read_text())
    if not isinstance(records, list) or not all(isinstance(v, str) for v in records):
        raise ValueError("invalid chunk checkpoint")
    return set(records)


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8", "replace")).hexdigest()[:16]


def _write_holds_path() -> Path:
    return _state_path().with_name("seeded_write_holds.json")


def _load_write_holds() -> dict:
    path = _write_holds_path()
    try:
        holds = json.loads(path.read_text())
    except FileNotFoundError:
        return {}
    if not isinstance(holds, dict) or any(
        not isinstance(hold, dict)
        or not isinstance(hold.get("destination"), str)
        or not isinstance(hold.get("source"), str)
        or not isinstance(hold.get("submitted_text"), str)
        or hold.get("status") not in ("partial", "unknown")
        or type(hold.get("resolved")) is not bool
        for hold in holds.values()
    ):
        raise ValueError("invalid seed write holds")
    return holds


def _write_hold_id(destination: str, use_add: bool, text: str) -> str:
    # File mtime and chunk position can change before an uncertain write is inspected.
    source = json.dumps([destination, use_add, text], ensure_ascii=True)
    return hashlib.sha256(source.encode()).hexdigest()[:32]


def _record_hold(
    path: Path, index: int, text: str, use_add: bool, destination: str, result: dict,
) -> dict:
    def ids(values):
        return list(dict.fromkeys(value for value in values if isinstance(value, str) and value.strip()))

    actions = result.get("actions")
    accepted = [
        {"id": a["id"], "event": a.get("event") if a.get("event") in ("ADD", "UPDATE", "DELETE") else None}
        for a in actions
        if isinstance(a, dict) and isinstance(a.get("id"), str) and a["id"].strip()
    ] if isinstance(actions, list) else []
    count = result.get("accepted_count")
    receipt = {
        "destination": destination,
        "source": str(path),
        "chunk": index,
        "route": "add" if use_add else "store",
        "submitted_text": text,
        "status": result["status"],
        "reason": result.get("reason") if isinstance(result.get("reason"), str) else None,
        "accepted_count": count if type(count) is int and count >= 0 else None,
        "accepted_ids": ids(action["id"] for action in accepted),
        "accepted_actions": accepted,
        "resolved": False,
    }
    for name in ("attempted_ids", "unverified_ids"):
        values = result.get(name)
        receipt[name] = ids(values) if isinstance(values, list) else []
    if result["status"] == "unknown":
        receipt["unverified_ids"] = ids([*receipt["unverified_ids"], result.get("id")])
    return receipt


def _report_hold(hold_id: str, hold: dict) -> None:
    print(f"      [!] {hold['status']} write held as {hold_id} in {_write_holds_path()}. "
          "Inspect the receipt and reconcile the affected records before resolving it.",
          file=sys.stderr)


def _resolve_hold(destination: str, hold_id: str) -> None:
    with FileLock(_state_path().with_name("seed.lock")):
        holds = _load_write_holds()
        hold = holds.get(hold_id)
        if hold is None or hold["destination"] != destination or hold["resolved"]:
            raise ValueError("No unresolved write receipt matches that ID and destination.")
        hold["resolved"] = True
        _write_checkpoint(_write_holds_path(), holds, durable=True)


# ── HTTP ────────────────────────────────────────────────────────────────────

class _WriteHeld(ValueError):
    def __init__(self, response: dict):
        super().__init__(f"write outcome {response['status']}")
        self.response = response


def _held_outcome(result: object) -> dict | None:
    if isinstance(result, dict):
        if result.get("status") in ("partial", "unknown"):
            return result
        if result.get("reason") == "write_outcome_unknown":
            return {**result, "status": "unknown"}
    return None


def _write(base_url: str, text: str, *, use_add: bool, destination: str) -> tuple[str, list[str], str | None]:
    """Count only explicit storage acknowledgements. A queue ID is not a fact."""
    route = "add" if use_add else "store"
    req = urllib.request.Request(
        f"{base_url}/seed/{route}", data=json.dumps({"text": text}).encode(),
        headers={"Content-Type": "application/json", "Fidelis-Seed-Destination": destination},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120 if use_add else 30) as resp:
            result = json.load(resp)
    except urllib.error.HTTPError as exc:
        result = None
        if exc.fp is not None:
            try:
                with exc:
                    result = json.load(exc)
            except (OSError, HTTPException, ValueError):
                pass
        held = _held_outcome(result)
        if held is not None:
            raise _WriteHeld(held) from exc
        refused = isinstance(result, dict) and (
            result.get("status") == "rejected"
            or (exc.code == 503 and result.get("error") in
                ("memory store unavailable", "seed destination is unavailable"))
        )
        if (exc.code >= 500 or exc.code == 408) and not refused:
            raise _WriteHeld({"status": "unknown", "reason": f"http_{exc.code}"}) from exc
        raise
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, (ConnectionRefusedError, socket.gaierror)):
            raise
        raise _WriteHeld({"status": "unknown", "reason": type(exc.reason).__name__}) from exc
    except (ConnectionRefusedError, socket.gaierror):
        raise
    except (OSError, HTTPException, ValueError) as exc:
        raise _WriteHeld({"status": "unknown", "reason": type(exc).__name__}) from exc
    if not isinstance(result, dict):
        raise _WriteHeld({"status": "unknown", "reason": "invalid_write_acknowledgement"})
    held = _held_outcome(result)
    if held is not None:
        raise _WriteHeld(held)
    status = result.get("status")
    record_id = result.get("id")
    if status == "stored" and use_add:
        memories = result.get("memories")
        if (isinstance(memories, list) and memories and type(result.get("count")) is int
                and result["count"] == len(memories)
                and all(isinstance(item, str) and item.strip() for item in memories)):
            return status, memories, None
    elif status == "applied" and use_add:
        actions = result.get("actions")
        if (result.get("count") == 0 and result.get("memories") == []
                and isinstance(actions, list) and actions and all(
                    isinstance(action, dict) and action.get("event") == "DELETE"
                    and isinstance(action.get("id"), str) and action["id"].strip()
                    for action in actions
                )):
            return status, [], None
    elif status in ("stored", "duplicate", "queued") and isinstance(record_id, str) and record_id.strip():
        return status, [text] if status == "stored" else [], record_id
    if status == "rejected":
        raise ValueError(f"/{route} rejected the write")
    raise _WriteHeld({**result, "status": "unknown", "reason": "invalid_write_acknowledgement"})


def _check_server(base_url: str) -> tuple[str, str]:
    try:
        with urllib.request.urlopen(f"{base_url}/seed-destination", timeout=30) as resp:
            result = json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise RuntimeError("Use a matching Fidelis server that reports its seed destination.") from exc
        raise RuntimeError("Seed destination is unavailable. Check the server and store.") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError("Could not reach the Fidelis server to verify the seed destination.") from exc
    except ValueError as exc:
        raise RuntimeError("Server returned an invalid seed destination.") from exc
    if isinstance(result, dict):
        destination, user_id = result.get("destination"), result.get("user_id")
        if (isinstance(destination, str) and re.fullmatch(r"[0-9a-f]{64}", destination)
                and isinstance(user_id, str) and user_id):
            return destination, user_id
    raise RuntimeError("Server returned an invalid seed destination.")


def _item_key(destination: str, file_key: str, file_hash: str, index: int, text: str, mode: str) -> str:
    if mode == "verbatim":
        return f"{destination}:{_hash_text(text)}"
    return f"{mode}:{_hash_text(json.dumps([file_key, file_hash, index, text]))}"


# ── core ────────────────────────────────────────────────────────────────────

def _curated_dead_letter(receipt: str, user_id: str, destination: str) -> str | None:
    """Read one local recovery file. The caller must also match its receipt hash."""
    from fidelis.degrade import _dead_dir

    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", receipt):
        return None
    try:
        matches = list(_dead_dir().glob(f"*-{receipt}.json"))
        if len(matches) != 1 or matches[0].is_symlink() or not matches[0].is_file():
            return None
        record = json.loads(matches[0].read_text())
        if (isinstance(record, dict) and record.get("id") == receipt
                and _unapplied_store(record) and record.get("user_id") == user_id
                and isinstance(record.get("text"), str) and record["text"].strip()):
            owner = record.get("_budget_owner")
            if owner is None or (isinstance(owner, str) and seed_destination(owner, user_id) == destination):
                return record["text"]
    except (OSError, ValueError):
        return None
    return None


def seed(
    sources: list[Path],
    base_url: str,
    cfg: dict | None = None,
    glob_pattern: str = "*.md",
    dry_run: bool = False,
    force: bool = False,
    verbose: bool = False,
    delay_ms: int = 0,
    use_add: bool = False,
    resend_legacy: bool = False,
    retry_queued: str | None = None,
    adopt_legacy: bool = False,
    resolve_write: str | None = None,
) -> dict:
    """
    Seed the cogito store from source dirs/files.

    Default path: LLM curates facts → POST /store (verbatim, no extraction).
    With use_add=True: raw chunks → POST /add (mem0 extraction, legacy path).
    """
    cfg = cfg or {}
    retry_found = False
    stats = {
        "files_processed": 0,
        "files_skipped": 0,
        "chunks_read": 0,
        "facts_written": 0,
        "queued": 0,
        "duplicates": 0,
        "errors": 0,
    }

    if retry_queued is not None and not retry_queued.strip():
        print("A queued receipt ID must not be empty.", file=sys.stderr)
        stats["errors"] += 1
        return stats

    if resolve_write is not None and any((
        sources, dry_run, force, use_add, adopt_legacy, resend_legacy, retry_queued is not None,
    )):
        print("--resolve-write selects one receipt and takes no import sources or options.", file=sys.stderr)
        stats["errors"] += 1
        return stats
    if not sources and resolve_write is None:
        print("Provide a seed file or directory.", file=sys.stderr)
        stats["errors"] += 1
        return stats

    # Collect files
    all_files: list[Path] = []
    for src in sources:
        src = src.expanduser().resolve()
        if src.is_file():
            all_files.append(src)
        elif src.is_dir():
            all_files.extend(sorted(p for p in src.rglob(glob_pattern) if p.is_file()))
        else:
            print(f"  [!] not found: {src}", file=sys.stderr)
            stats["errors"] += 1

    if not all_files and resolve_write is None:
        print("No files found to seed.")
        return stats

    if dry_run:
        print("[fidelis seed] Offline preview only. No network, curation or checkpoint checks.")
        for path in all_files:
            try:
                chunks = _chunks_from_file(path)
            except OSError:
                print(f"  [!] Cannot read {path.name}", file=sys.stderr)
                stats["errors"] += 1
                continue
            stats["files_processed"] += 1
            stats["chunks_read"] += len(chunks)
            print(f"  {path.name}: {len(chunks)} chunk(s), {sum(map(len, chunks))} characters")
        return stats

    if resend_legacy and (adopt_legacy or retry_queued is not None):
        print("--resend-legacy cannot be combined with adoption or queued recovery.", file=sys.stderr)
        stats["errors"] += 1
        return stats

    base_url = base_url.rstrip("/")
    try:
        destination, user_id = _check_server(base_url)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        stats["errors"] += 1
        return stats
    if user_id != cfg.get("user_id", "agent"):
        print("Seed user differs from the server namespace. Check COGITO_USER_ID.", file=sys.stderr)
        stats["errors"] += 1
        return stats
    if resolve_write is not None:
        try:
            _resolve_hold(destination, resolve_write)
        except (OSError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            stats["errors"] += 1
        else:
            print(f"Write receipt {resolve_write} resolved. Future seed runs skip the original input.")
        return stats

    # Curation endpoint. Without one, store chunks VERBATIM via /store — never fall
    # back to /add, whose extraction LLM is noop:0b and silently stores zero facts
    # (the same silent-loss class fixed in cmd_add and replay_queue). Verbatim is the
    # product's fidelity guarantee: a memory file stays durable even with no LLM up.
    verbatim_fallback = False
    if not use_add:
        endpoint, token, model = _resolve_curation_endpoint(cfg)
        timeout = cfg.get("filter_timeout_ms", 15000) / 1000
        if endpoint:
            print("[fidelis seed] Curation configured")
        else:
            print("[fidelis seed] No curation endpoint — storing chunks verbatim via /store (no extraction)")
            verbatim_fallback = True

    legacy_destination = _hash_text(json.dumps([base_url, user_id]))

    if use_add:
        mode = "/add (mem0 extraction)"
    elif verbatim_fallback:
        mode = "/store (verbatim chunks, no LLM)"
    else:
        mode = "/store (agent-curated, verbatim)"
    print(f"[cogito seed] {len(all_files)} file(s) — write path: {mode}\n")

    # Serialize checkpoint reads, requests and saves across importers in this home.
    with FileLock(_state_path().with_name("seed.lock")):
        try:
            state = _load_state()
            chunk_state = _load_chunk_state()
            holds = _load_write_holds()
        except (OSError, ValueError):
            print("Cannot read seed checkpoints. Inspect and restore them before retrying.", file=sys.stderr)
            stats["errors"] += 1
            return stats
        holds_by_source = {
            hold["source"]: (hold_id, hold) for hold_id, hold in holds.items()
            if hold["destination"] == destination and not hold["resolved"]
        }
        legacy_retry = False
        recovered = None
        if retry_queued and any(
            key.startswith("queued:curated:") and key.endswith(":" + retry_queued)
            for key in chunk_state
        ):
            recovered = _curated_dead_letter(retry_queued, user_id, destination)
            if not recovered or use_add:
                print("Expected one unapplied curated dead letter for this destination.", file=sys.stderr)
                stats["errors"] += 1
                return stats
            verbatim_fallback = False
        elif retry_queued:
            verbatim_fallback = not use_add
        item_mode = "verbatim" if verbatim_fallback else ("add" if use_add else "curated")
        for path in all_files:
            if str(path) in holds_by_source:
                _report_hold(*holds_by_source[str(path)])
                stats["errors"] += 1
                continue
            file_key = f"{destination}:{path}"
            legacy_file_key = f"{legacy_destination}:{path}"
            try:
                file_hash = _file_hash(path)
            except OSError as exc:
                print(f"  [!] {path.name}: {exc}", file=sys.stderr)
                stats["errors"] += 1
                continue

            # Legacy curated and /add imports have no per-item receipts to
            # consult during a forced rescan. Honour the operator's attestation.
            adopted = state.get(file_key) == f"adopted:{file_hash}"
            if not retry_queued and (adopted or (not force and state.get(file_key) == file_hash)):
                stats["files_skipped"] += 1
                if verbose:
                    print(f"  [=] {path.name}  (unchanged)")
                continue

            legacy_file = file_key not in state and (
                state.get(str(path)) == file_hash
                or state.get(legacy_file_key) in {file_hash, f"adopted:{file_hash}"}
            )
            if legacy_file and not (resend_legacy or adopt_legacy or retry_queued):
                print(f"  [!] {path.name}: legacy checkpoint has no verified store identity. "
                      "Verify before choosing --adopt-legacy or --resend-legacy.", file=sys.stderr)
                stats["errors"] += 1
                continue
            try:
                chunks = _chunks_from_file(path)
            except OSError as exc:
                print(f"  [!] {path.name}: {exc}", file=sys.stderr)
                stats["errors"] += 1
                continue
            if adopt_legacy and legacy_file and not retry_queued:
                if verbatim_fallback:
                    chunk_state.update(f"{destination}:{_hash_text(chunk)}" for chunk in chunks)
                state[file_key] = f"adopted:{file_hash}"
                stats["files_skipped"] += 1
                print(f"  [=] {path.name} (adopted legacy checkpoint)")
                continue
            if not chunks:
                if not retry_queued:
                    state[file_key] = file_hash
                continue

            print(f"  [→] {path.name}  {len(chunks)} chunk(s)")
            stats["chunks_read"] += len(chunks)

            file_facts = 0
            file_errors = 0

            for i, chunk in enumerate(chunks, 1):
                if str(path) in holds_by_source:
                    break
                if recovered is not None:
                    items = [recovered]
                elif use_add or verbatim_fallback:
                    items = [chunk]
                else:
                    try:
                        items = _curate(chunk, endpoint, token, model, timeout)
                    except RuntimeError as exc:
                        print(f"      [!] chunk {i}: {exc}", file=sys.stderr)
                        file_errors += 1
                        stats["errors"] += 1
                        continue
                for item in items:
                    hold_id = _write_hold_id(destination, use_add, item)
                    hold = holds.get(hold_id)
                    if hold is not None:
                        if not hold["resolved"]:
                            _report_hold(hold_id, hold)
                            stats["errors"] += 1
                            file_errors += 1
                        elif verbose:
                            print(f"      [{i}/{len(chunks)}] resolved write {hold_id}, skip")
                        continue
                    key = _item_key(destination, file_key, file_hash, i, item, item_mode)
                    prior_key = _item_key(
                        legacy_destination, legacy_file_key, file_hash, i, item, item_mode,
                    )
                    if retry_queued:
                        queued_keys = {f"queued:{key}:{retry_queued}"} & chunk_state
                        prior_queued = f"queued:{prior_key}:{retry_queued}"
                        if prior_queued in chunk_state:
                            legacy_retry = True
                            if adopt_legacy:
                                queued_keys.add(prior_queued)
                        if retry_found or not queued_keys:
                            continue
                        retry_found = True
                    else:
                        has_legacy = prior_key in chunk_state or (
                            verbatim_fallback and _hash_text(item) in chunk_state
                        )
                        if key not in chunk_state and has_legacy and not resend_legacy:
                            if adopt_legacy:
                                chunk_state.add(key)
                            else:
                                print(f"      [!] chunk {i}: legacy acknowledgement has no verified "
                                      "store identity. Verify before choosing --adopt-legacy or "
                                      "--resend-legacy.", file=sys.stderr)
                                stats["errors"] += 1
                                file_errors += 1
                                continue
                        if key in chunk_state:
                            if verbose:
                                print(f"      [{i}/{len(chunks)}] already acknowledged, skip")
                            continue
                    try:
                        status, written, receipt = _write(
                            base_url, item, use_add=use_add, destination=destination,
                        )
                    except _WriteHeld as exc:
                        hold = _record_hold(path, i, item, use_add, destination, exc.response)
                        if retry_queued:
                            hold["queued_receipt"] = retry_queued
                        holds[hold_id] = hold
                        holds_by_source[str(path)] = (hold_id, hold)
                        _write_checkpoint(_write_holds_path(), holds, durable=True)
                        if retry_queued:
                            chunk_state.difference_update(queued_keys)
                        _report_hold(hold_id, hold)
                        stats["errors"] += 1
                        file_errors += 1
                        break
                    except urllib.error.HTTPError as exc:
                        problem = (
                            "destination changed; verify the server and rerun"
                            if exc.code in {404, 409} else f"HTTP {exc.code}"
                        )
                        print(f"      [!] chunk {i}: write failed ({problem})", file=sys.stderr)
                        file_errors += 1
                        stats["errors"] += 1
                        continue
                    except Exception as exc:
                        print(f"      [!] chunk {i}: write failed ({type(exc).__name__})", file=sys.stderr)
                        file_errors += 1
                        stats["errors"] += 1
                        continue
                    chunk_state.add(key)
                    if retry_queued:
                        chunk_state.difference_update(queued_keys)
                    if status == "queued":
                        chunk_state.add(f"queued:{key}:{receipt}")
                        print(f"      queued receipt: {receipt}")
                        stats["queued"] += 1
                    elif status == "duplicate":
                        stats["duplicates"] += 1
                    file_facts += len(written)
                    stats["facts_written"] += len(written)
                    if verbose:
                        for fact in written:
                            print(f"      + {fact[:100]}")
                    if delay_ms:
                        time.sleep(delay_ms / 1000)

            if retry_queued:
                # A targeted replay proves nothing about the rest of this file.
                pass
            elif file_errors:
                state[file_key] = "partial"
            else:
                state[file_key] = file_hash

            stats["files_processed"] += 1
            print(f"      done — +{file_facts} facts  ({file_errors} errors)")

        if retry_queued and not retry_found:
            if legacy_retry:
                print("Legacy queued receipt has no verified store identity. Confirm replay failed on "
                      "this store before using --adopt-legacy with --retry-queued.", file=sys.stderr)
            else:
                print("No matching queued receipt for these sources and destination.", file=sys.stderr)
            stats["errors"] += 1
        _write_checkpoint(_chunk_state_path(), sorted(chunk_state))
        _write_checkpoint(_state_path(), state)
    print(f"\n  files processed : {stats['files_processed']}")
    print(f"  files skipped   : {stats['files_skipped']}  (unchanged)")
    print(f"  chunks read     : {stats['chunks_read']}")
    print(f"  facts written   : {stats['facts_written']}")
    if stats["queued"]:
        print(f"  queued          : {stats['queued']} (pending replay, check /stats before retrying)")
    if stats["duplicates"]:
        print(f"  duplicates      : {stats['duplicates']}")
    if stats["errors"]:
        print(f"  errors          : {stats['errors']}")

    return stats
