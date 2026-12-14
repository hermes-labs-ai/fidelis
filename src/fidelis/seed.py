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
Checkpoints are scoped to the server URL. Review older notes before using --resend-legacy.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from http.client import HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile

from filelock import FileLock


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


def _write_checkpoint(path: Path, records: dict[str, str] | list[str]) -> None:
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(records, handle, indent=2)
        temporary.replace(path)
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
    import hashlib
    return hashlib.sha256(text.strip().encode("utf-8", "replace")).hexdigest()[:16]


# ── HTTP ────────────────────────────────────────────────────────────────────

def _write(base_url: str, text: str, *, use_add: bool) -> tuple[str, list[str], str | None]:
    """Count only explicit storage acknowledgements. A queue ID is not a fact."""
    route = "add" if use_add else "store"
    req = urllib.request.Request(
        f"{base_url}/{route}", data=json.dumps({"text": text}).encode(),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(req, timeout=120 if use_add else 30) as resp:
        result = json.loads(resp.read())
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
    raise ValueError(f"/{route} did not acknowledge the write")


def _check_server(base_url: str) -> int:
    try:
        with urllib.request.urlopen(f"{base_url}/health", timeout=5) as resp:
            return json.loads(resp.read()).get("count", 0)
    except urllib.error.URLError as e:
        raise RuntimeError("cogito server not reachable") from e


# ── core ────────────────────────────────────────────────────────────────────

def _curated_dead_letter(receipt: str, user_id: str) -> str | None:
    """Read one local recovery file. The caller must also match its receipt hash."""
    import re

    from fidelis.degrade import _dead_dir

    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", receipt):
        return None
    try:
        matches = list(_dead_dir().glob(f"*-{receipt}.json"))
        if len(matches) != 1 or matches[0].is_symlink() or not matches[0].is_file():
            return None
        record = json.loads(matches[0].read_text())
        if (isinstance(record, dict) and record.get("id") == receipt
                and record.get("kind") == "store" and record.get("user_id") == user_id
                and isinstance(record.get("text"), str) and record["text"].strip()):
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

    if not all_files:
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

    if sum((adopt_legacy, resend_legacy, retry_queued is not None)) > 1:
        print("Choose only one recovery option.", file=sys.stderr)
        stats["errors"] += 1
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

    try:
        count_before = _check_server(base_url)
        print(f"[cogito seed] Server OK — {count_before} memories before seeding")
    except RuntimeError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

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
        except (OSError, ValueError):
            print("Cannot read seed checkpoints. Inspect and restore them before retrying.", file=sys.stderr)
            stats["errors"] += 1
            return stats
        user_id = cfg.get("user_id", "agent")
        destination = _hash_text(json.dumps([base_url.rstrip("/"), user_id]))
        recovered = None
        if retry_queued and any(
            key.startswith("queued:curated:") and key.endswith(":" + retry_queued)
            for key in chunk_state
        ):
            recovered = _curated_dead_letter(retry_queued, user_id)
            if not recovered or use_add:
                print("Expected one matching curated dead letter for this user.", file=sys.stderr)
                stats["errors"] += 1
                return stats
            verbatim_fallback = False
        elif retry_queued:
            verbatim_fallback = not use_add
        for path in all_files:
            file_key = f"{destination}:{path}"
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

            legacy_file = state.get(str(path)) == file_hash and file_key not in state
            if legacy_file and not (resend_legacy or adopt_legacy or retry_queued):
                print(f"  [!] {path.name}: legacy checkpoint has no destination. "
                      "Verify before choosing --adopt-legacy or --resend-legacy.", file=sys.stderr)
                stats["errors"] += 1
                continue
            try:
                chunks = _chunks_from_file(path)
            except OSError as exc:
                print(f"  [!] {path.name}: {exc}", file=sys.stderr)
                stats["errors"] += 1
                continue
            if adopt_legacy and legacy_file:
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
                    # Retain unscoped checkpoint entries for older installations.
                    if verbatim_fallback:
                        digest = _hash_text(item)
                        key = f"{destination}:{digest}"
                        if adopt_legacy and digest in chunk_state:
                            chunk_state.add(key)
                        if (not resend_legacy and not retry_queued
                                and key not in chunk_state and digest in chunk_state):
                            print(f"  [!] chunk {i}: legacy acknowledgement has no destination. "
                                  "Verify before choosing --adopt-legacy or --resend-legacy.", file=sys.stderr)
                            stats["errors"] += 1
                            file_errors += 1
                            continue
                    else:
                        route = "add" if use_add else "curated"
                        key = route + ":" + _hash_text(json.dumps([file_key, file_hash, i, item]))
                    queued_key = f"queued:{key}:{retry_queued}"
                    if retry_queued:
                        # Recovery is deliberately limited to one acknowledged item.
                        if retry_found or queued_key not in chunk_state:
                            continue
                        retry_found = True
                    elif key in chunk_state:
                        if verbose:
                            print(f"      [{i}/{len(chunks)}] already acknowledged, skip")
                        continue
                    try:
                        status, written, receipt = _write(base_url, item, use_add=use_add)
                    except Exception as exc:
                        print(f"      [!] chunk {i}: write failed ({type(exc).__name__})", file=sys.stderr)
                        file_errors += 1
                        stats["errors"] += 1
                        continue
                    chunk_state.add(key)
                    if retry_queued:
                        chunk_state.remove(queued_key)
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
            print("No matching queued receipt for these sources and destination.", file=sys.stderr)
            stats["errors"] += 1
        _write_checkpoint(_chunk_state_path(), sorted(chunk_state))
        _write_checkpoint(_state_path(), state)
    try:
        count_after = _check_server(base_url)
        print(f"\n[cogito seed] Done. {count_after} memories in store.")
    except Exception:  # The final count is informational.
        pass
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
