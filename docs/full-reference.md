# Fidelis Memory 0.3.0 reference

## Install and run

For a fresh installation, follow [Install Fidelis](../README.md#install-fidelis),
then choose the [disposable demo](../README.md#try-it-with-one-note) or the
[persistent service](../README.md#set-up-a-persistent-installation). For an
existing store, follow the [upgrade procedure](releases/0.3.0.md#upgrade-and-rollback).

Use `fidelis-server` for foreground operation. Default HTTP address:
`http://127.0.0.1:19420`. Both client and server honor `FIDELIS_PORT` before the
legacy `COGITO_PORT`. The MCP stdio command is `fidelis mcp serve` (or
`fidelis-mcp`). It discovers tools without loading the memory store.

## Seed acknowledgements

In 0.3.0, `fidelis seed ./notes --dry-run` lists local file names, chunk
counts and character counts. It skips network calls, curation, checkpoint
checks and writes. Counts include previously imported chunks.

Stable 0.2.2 also previews locally. It shows filenames and chunk counts,
skipping unchanged files unless you pass `--force`. It leaves the checkpoint
untouched. In 0.2.1, a dry run could send notes to a configured curator.

Run an import with `fidelis seed ./notes`. Exit 1 means a failure or ambiguous
legacy checkpoint. Exit 2 means this run queued writes without other failures.
Queued records belong to the server replay queue. Check `/stats` for pending
and dead-letter counts. An unchanged rerun can skip those submissions, so an
exit of 0 on a later run cannot prove that replay succeeded. Keep the printed
queue ID. Only after confirming that specific write failed replay and is absent
from the store, run the original import with `--retry-queued ID`. This resends
only that receipt. A successful replay followed by manual resubmission could
duplicate the record. Keep the same inputs, modification times, mode, user and
destination. For curated facts this reads the original matching local dead
letter from `$FIDELIS_QUEUE_DIR/dead` (default `~/.cogito/queue/dead`) without
calling the model again. If the file is missing or mismatched, recovery fails.
The original dead letter remains in place. Never replay it again after success.

A partial or unknown write exits 1 and records a hold in
`~/.cogito/seeded_write_holds.json`. The command prints its receipt ID.
A timeout or broken reply after possible submission also creates an unknown
hold. The private local receipt records the exact submitted text, destination,
source and chunk. It lists accepted, attempted and unverified record IDs when
the server supplied them. The source
stays on hold for that destination, including on forced and legacy reruns.
Inspect the exact receipt and look up its IDs with `fidelis get ID`. When
the server returned no IDs, use the retained text to inspect the store and queue.
Reconcile any missing facts individually before running
`fidelis seed --resolve-write RECEIPT_ID` against the same destination.
Resolution lets later imports continue and preserves the skip for the original
submitted input.

Live imports require a matching Fidelis server that reports its persistent store
identity, collection and configured namespace. Checkpoints follow that
destination when the port changes or the same store is restored. A new store on
the old port has its own checkpoints. When restoring an earlier snapshot, use the
queue, checkpoints and write holds saved at that snapshot.

Older acknowledgements can be unscoped or tied to the server URL. Verify the
destination, original notes, mode and queue. Use `--adopt-legacy` only after
confirming the matching files or chunks were accepted by the selected store.
Use `--resend-legacy` to permit repeat submission. For an older queued receipt,
confirm failed replay and use the original URL and namespace with
`--adopt-legacy --retry-queued ID`. This selects one receipt. `--force` rescans
unchanged files and skips acknowledged items. Unchanged files adopted from
older versions skip as a unit.

## Record model

A record contains original text and a stable ID. The service sets `recorded_at`;
the caller may declare `valid_from`, `valid_to`, `event_at`, `source`, and
`supersedes` IDs. Corrections create new records. Earlier records remain available
and receive temporal status such as `superseded`, `expired`, or `not_yet_valid`.
Declared dates and links are not independent verification of truth.

`as_of` excludes records with a known `recorded_at` later than the requested
instant, ignores later correction links, and evaluates validity at that instant.
Backdating validity does not backdate recording time. Legacy records with unknown
recording times remain visible and are labeled unknown; they cannot establish
what the system knew at a particular earlier time.

## HTTP endpoints

JSON POST requests use `Content-Type: application/json`.

| Endpoint | Request | Behavior |
|---|---|---|
| `GET /health` | — | Version, availability, store/queue state; does not require eager model boot |
| `POST /store` | `{"text":"fact"}` | Verbatim write with optional top-level temporal fields and `source`. Keep the returned `id`. |
| `POST /query` | `{"text":"question","limit":5}` | Fast local vector search with temporal presentation |
| `POST /get` | `{"id":"record-id"}` | Full record and correction chain |
| `POST /recent` | `{"limit":10,"kind":"all"}` | Latest recorded entries; `kind:"corrections"` selects replacements |
| `POST /recall_hybrid` | `{"text":"question","limit":5,"top_k":5,"tier":"zero_llm"}` | Explicit hybrid retrieval |
| `POST /recall_b` | `{"text":"question","limit":5}` | Legacy decomposed zero-LLM retrieval |
| `POST /recall` | `{"text":"question","limit":5}` | Legacy retrieval with optional configured LLM filtering |
| `POST /add` | `{"text":"raw material"}` | Optional model extraction; separate from verbatim store |
| `GET /replay` | — | Request queued-write replay |

Health samples `index_lag` in the background when Chroma supplies a native
pending-index count. The field is `null` while the metric is unknown or
unavailable. Fidelis's own queued writes still appear in `queued`.
A count of `-1` means the count is unknown. Check `store_loaded`,
`probe_refreshing` and `read_ready` before interpreting a startup probe.
The published 0.3.0 CLI and MCP can display this sentinel while the store loads.

### Link a correction

With the default 0.3.0 server, omit `id` from `/store`. The server ignores a
valid caller-supplied ID and reports `id_ignored: true`. Caller-selected IDs require
relation envelopes (`COGITO_RELATION_ENVELOPES_V1=1`). Check the HTTP status
and [write acknowledgement](#write-acknowledgements). For `stored` or
`duplicate`, replace `earlier-id` in this `/store` request with the returned `id`.
For `queued`, confirm replay with `/get` before linking the record.

```json
{"text":"The Atlas release window starts at 10:00 UTC.","supersedes":["earlier-id"],"valid_from":"2026-02-01T00:00:00Z"}
```

The `supersedes` target must exist in the configured namespace. A stored write echoes
the accepted validity dates, supersession links, and source. With
`COGITO_TEMPORAL_V1=0`, the server rejects new temporal declarations and
keeps queued dates and supersession declarations pending until temporal
writes are enabled. A queued source-only write preserves its source
during replay.

**Unreleased live correction checks.** When `/store` verifies every target
before embedding, it checks the same user's evidence again before insertion.
Changed or missing evidence, or an unavailable second read, returns 503
with `budget_unavailable`. This check adds no queue entry. Read each target
again before retrying.

Plain SDK corrections need a writable queue directory that supports file
locking. If the lock is unavailable or remains busy for five seconds,
the SDK rejects the write with `budget_unavailable`. Check queue access
and read the targets before trying again. A lock release warning leaves
the write result intact. Check that result before resending a correction.
Restart the writer if the lock remains stuck.

This check covers live writes. It does not change initial lookup outages,
queued replay or the behavior of adapters that write outside the admission
lock. In particular, a plain SDK adapter can still insert after a failed
first lookup if the backend accepts the insert.

Memory operations can return 503 when the backing store cannot load.
Health and discovery remain available.

### Cite a decision

The [read-only Python example](../examples/cite_decision.py) runs against a
local 0.3.0 service. [Run it with a sample note](../README.md#cite-a-decision-from-python).

1. Read `memories` from `/query` or `/recall_hybrid`. Check
   [retrieval coverage](#retrieval-coverage) and whether the text actually
   answers the question. Even a complete search can return unrelated hits.
   If no record supports the answer, leave the question unanswered.
2. Check each hit's `temporal.status`. The default view puts current records
   first and retains earlier ones. Sorting by score again can put an older
   decision back on top. Check for separate `supersession` flags too. If `temporal.index` is `unavailable`,
   supersession is unknown even when the status says `current`.
3. Use the hit's `id` with `/get` in the same store and namespace. Verify the
   exact quote against `text` and cite the ID and declared `source` when
   present. The `source` in `matched_spans` (such as `lexical`) describes the
   search method. Identical text can belong to different records.

In 0.3.0, `limit` sets the initial relevance window (`min(limit, top_k)` for
hybrid). A superseded hit can bring in a replacement already found by the
search. With `limit: 1` you can receive both records. The extra hit's
`pulled_by.supersedes` identifies the record that brought it into view.
For a fixed-size client, check status and relevance before applying your
own cap. MCP `fidelis_recall` caps its display at the requested limit.

Use `historical: true` to keep relevance order and skip extra replacements.
Use `as_of` with an ISO-8601 timestamp to [evaluate records at that
instant](#record-model). These options are independent. For a past decision,
keep the search hit's temporal status because `/get` shows the current
correction chain.

## Read-only CLI browsing

The CLI exposes the same bounded `/recent` and point-lookup `/get` paths. These
commands require a running `fidelis-server` and do not load or scan the store in
the client process.

```bash
fidelis recent
fidelis recent --limit 20 --kind corrections --since 2026-09-01T00:00:00Z
fidelis get RECORD_ID
```

`recent` accepts a limit from 1 to 50 and `kind` as `all` or `corrections`.
Human-readable output includes stable IDs, record text, timestamps, temporal
status, sources, and correction links when present. Add `--raw` to either
command to print the service JSON payload for scripting. An unavailable service,
invalid request, or unknown record exits nonzero with an explicit error.

## Inspect, back up, and recover a local corpus

Use a build that lists `corpus` in `fidelis --help`. These commands run locally
on macOS and Linux without an embedding model or server. First stop the server,
importers, and any direct Chroma clients using the store. The current Fidelis
service holds a lease that blocks the offline commands while it owns the store.

Inspect the original text, IDs, stored metadata, and correction status for a
collection and namespace. Pass the returned `next_cursor` as `--after` to
continue browsing the same stopped store. A null cursor marks the final page.

```bash
fidelis corpus inspect --store "$store_dir" --collection cogito_memory \
  --user-id agent --limit 50
```

Back up the complete native store, including its collections and temporal
sidecar, to a new directory. Keep the printed SHA-256 separately from the
backup so you can verify the copy later. The backup contains private memory
text. Store it on trusted storage.

For full installation recovery, also save the configured queue, including dead
letters and journals, seed checkpoints and write holds, watcher ledger, and
service and client configuration while writers are stopped. Use the
[upgrade checklist](releases/0.3.0.md#upgrade-and-rollback) for the file paths
and restore these from the same point in time as the native store. Keep
importers and watchers paused during a service rehearsal. A separate candidate
port and queue still share the account's checkpoint files.

```bash
fidelis corpus backup --store "$store_dir" --output "$backup_dir"
fidelis corpus restore --backup "$backup_dir" --output "$recovery_dir" \
  --expect-sha256 "$saved_sha256"
```

Restore checks the manifest and every copied file. It stages the copy privately
and publishes a complete `data` directory after verification. Both commands
require a new output directory. If the process is interrupted before it
publishes `data`, choose another new directory and retry.

Use the returned `store` path with the original collection, namespace,
compatible Fidelis environment, and embedding model. Before accepting writes,
start one server against that path and check known IDs and correction history
with `fidelis get`, then run a representative recall. Check replay status and
[verify pending receipts](#seed-acknowledgements) before retrying them. Keep the
original store and backup until those checks pass. For a release rollback, use
a pre-upgrade backup and verify the older environment against that restored
copy. Retain any post-upgrade writes and their checkpoints in a separate copy.

Run the [synthetic upgrade and rollback proof](../scripts/verify_corpus_upgrade.py)
with the published 0.2.2 wheel, a separate 0.3.0 environment, and local
`nomic-embed-text`. Pass `--candidate-version 0.3.0`. It checks exact IDs, source text, spans, and
correction links across the upgrade and restored service.
The [preview upgrade proof](../scripts/verify_preview_upgrade.py) seeds RC1
with a correction before upgrading. It checks historical recall, the buried
evidence offsets, and the earlier release's scores after rollback.

## Backfill existing embedding coverage

The command is available in builds that list `embedding-backfill` in
`fidelis --help`. To use it from a source checkout, install that checkout in
an isolated Python 3.10 or newer environment with `python -m pip install .`.
The offline command uses the macOS and Linux store lease. Use matching builds
of the service and MCP client when upgrading.

For a release upgrade, verify the restored copy with the original embedding
model first. Change models in a separate backfill and verify recall again.

New verbatim writes use strict embedding windows and record the embedding
model digest alongside their canonical vector. Recall ranks canonical vectors
attributed to the active digest. After upgrading or changing models, run the
offline backfill to generate active-revision passage vectors for existing
records, including short records with older or unknown vector provenance.
The backfill preserves canonical text, IDs, vectors, metadata, and recorded
and validity times.

Stop the Fidelis service, queue writers, and any direct Chroma clients using the
target before inspecting or applying. Back up the stopped store directory
with all Chroma files, its temporal sidecar, and the queue. Run the procedure
on a disposable copy first.
The current Fidelis server holds a lease that blocks the command while it is
using the store. Older servers and direct Chroma clients require a confirmed
shutdown. The command refuses a pending SQLite journal or metadata write queue.
Complete any required Chroma schema upgrade separately before backfilling.

Use the configured collection name, storage namespace, and Ollama embedding
model. Get the complete model digest from the local Ollama `/api/tags` response.
Supply the target path explicitly. The command reads no Fidelis configuration
and accepts a loopback Ollama URL with an explicit port. Inspection writes no
files and makes no embedding calls.

```bash
fidelis embedding-backfill --store "$store_dir" --collection "$collection" \
  --user-id "$user_id" --model "$model" --model-digest "$digest" --batch-size 10
```

Check the reported path and collection ID before using them to apply one batch.
Use `--ollama-url http://127.0.0.1:PORT` if the configured local endpoint uses a
different port than 11434.

```bash
fidelis embedding-backfill --store "$store_dir" --collection "$collection" \
  --user-id "$user_id" --model "$model" --model-digest "$digest" --batch-size 10 \
  --apply --expect-collection-id "$collection_id"
```

Inspection is the default. The default batch size is 10 records, configurable
from 1 through 100. Repeat the same apply command
until `has_more` is false. JSON output reports saved progress, newly indexed
records, existing indexed records, and verified matching canonical vectors.
If a record fails, the command exits nonzero and reports its ID and failure
class. It resumes at that record after the failure is resolved. Committed
passages can be reused after interruption. A source or derived change within
the selected namespace invalidates its checkpoint. Model revisions and
namespaces have independent checkpoints.

A recorded lexical gap or a missing sidecar from a previous scan triggers
a scoped lexical rebuild on apply. The gap clears after all rows with usable
text have been checked. Rows with blank or missing text stay in the dense
coverage count as unindexable. Inspection and apply show whether a gap remains
under `lexical_repair_pending`. If the lexical database is unreadable, stop all
clients and move the exact file reported as `lexical_sidecar` in inspection
along with any of its `-journal`, `-wal`, and `-shm` files into a separate
backup directory. Then apply again to rebuild that namespace's sidecar.

`complete_proven_at_backfill` reports that a scan verified every record in the
selected namespace for that specific source snapshot and model revision.
`partial` may include records with missing or blank text, reported under
`progress.unindexable`. When the Chroma file changes, the service can
revalidate the selected namespace from its record and passage metadata.
Changes confined to another namespace can preserve this proof. A scoped
change or an unavailable check returns live coverage to `legacy_unverified`.
Stop the service and rerun the same apply command to refresh a receipt.
When the selected scope still matches, applying can refresh the receipt
without re-embedding any record. Receipts issued before model attribution
are refreshed by a new scan. Records remain available by ID and eligible for
verified lexical search while their active-revision passage vectors are rebuilt.

On Chroma 0.x, a query can verify model attribution for at most 256 records
in a namespace. Larger namespaces conservatively report
`canonical_embedding: unverified` even when every vector has the right tag.
The offline backfill can still prove complete historical passage coverage.

If the configured model's vector dimensions differ from the existing canonical
collection, backfilled passage hits can still be retrieved and records still
open by ID. Recall reports partial coverage because the canonical vector index
is incompatible. New writes targeting that collection follow the queued-write
path on dimension errors. Continue using a compatible model for normal writes
to that collection.

Restore the complete pre-backfill backup with all clients stopped if a rollback
is required. Restoring the backup also rolls back any writes made since it was
taken. Keep the temporal sidecar and queue in sync with the store and follow
the [upgrade and rollback instructions](releases/0.3.0.md#upgrade-and-rollback)
when also changing the installed Fidelis version.

## Write acknowledgements

- `stored`: the write landed.
- `duplicate`: an identical existing record was found; no new record was written.
- `rejected`: screening or validation refused the write.
- `queued`: the write is durably awaiting replay; it has not landed in the store.
- `unknown`: persistence could not be verified; inspect the returned attempted
  IDs before retrying. Admission remains held until readback can resolve it.

Temporal declarations matter to identity: repeating text with different validity
or correction declarations is not necessarily an identical write. A rejected
secret must not be treated as safely retained elsewhere. Screening recognizes
common secret patterns and obvious noise, not all sensitive information.

Optional `/add` extraction may preserve input verbatim if extraction returns no
facts. Read `degraded` in the response; successful storage does not prove that
model extraction succeeded.

### Record-count budget

The local server defaults to 10,000 retained records. Set `FIDELIS_MAX_RECORDS`
or the `max_records` config key to a positive integer to change the limit.
Admission counts the configured Chroma collection across all user namespaces,
plus retained source records in the shared queue, including dead letters and
terminal partial extractions. If separate collections share a disk directory,
each configured collection has its own limit; shared queue sources count
conservatively against each. Newly queued records are bound to their configured
store and collection; a different server leaves those records in place. Legacy
unscoped queue records retain their existing replay behavior. Each retained
record uses one slot regardless of its size.
The store's `.fidelis-store-id` metadata must travel with a whole-store backup;
it lets the restored store recognize its queue at a new filesystem path.
Use local store and queue filesystems with advisory locks and hard links.
Give `FIDELIS_QUEUE_DIR` its own directory so replay can inspect pending files
without touching store metadata.
The server flushes files before publishing and synchronizes directory changes
on POSIX systems.

At the limit, new records and corrections receive `rejected` with
`reason: "budget_exceeded"`. Verified duplicates consume no additional slot;
their current stored text and user must match, even after a native update.
When a write declares a source, a duplicate must carry the same source.
Identical text with another declared source has its own record and counts
toward the limit.
The capacity guard permits native memory updates and deletions at the limit.
Lowering the limit preserves existing data and holds new admissions until there
is headroom. Reads remain available.

If admission configuration or metadata cannot be initialized, readable memory
stays available while managed writes and replay return `budget_unavailable`.
Restore the configuration, permissions, or original store identity before
retrying. Admission recovery is rate limited and does not block cached reads.
Health reports `read_ready` and `write_available` separately; unavailable queue
counts are `null`. A denied replay reports `remaining: null` without inspecting
or modifying the queue.

When relation envelopes honor an explicit caller ID, identical text addressed
to another ID retains its own identity. Compatible live pending sources are
preferred over dead or terminal partial matches; a terminal-only match requires
inspection rather than automatic retry.
An implicit-ID client may freshly store matching plain text after an untouched
dead source's original ID is verified absent. The old source remains counted
and unchanged; the new ID needs headroom. Dependency failure cannot requeue it.
Inspection refusals identify `retained_ids` and the recovery instructions below.

Optional extraction remains available through `/add` and `add --extract`. If only some actions persist, `/add` returns `status: "partial"`,
the verified action IDs/events, accepted and refused counts, and a next action.
Inspect those IDs before retrying the input. CLI partial outcomes exit nonzero.
If extraction only deletes a native record, `/add` returns `applied` with the
verified action and zero new memories.

A queued verbatim record retains its ID and transfers its reserved slot
through verified persistence. Queued extraction retains its original source
slot while its extracted outputs require additional headroom. If extraction
produces no facts and performs no writes, verbatim fallback uses the reserved
slot. A partial or
interrupted extraction with verified mutations becomes a retained dead-letter
record for inspection. Replay leaves these terminal sources available for review.
Unknown write readback blocks admission across restart until the actual stored
ID can be checked. No accepted source is deleted to make room. Back up the entire
configured store and queue together.

#### Recovering a plain dead source

At capacity, recover the original reservation instead of submitting a new ID.
First stop the service **and all SDK writers**, and back up the store and queue.
For the default service name, use `launchctl bootout gui/$(id -u)/ai.hermeslabs.fidelis-server`
on macOS or `systemctl --user stop ai.hermeslabs.fidelis-server.service` on Linux.
Use your installed label if customized. Inspect the selected `dead/*.json` for
the reported ID. Only an owned verbatim source with no mutation-attempt journal,
accepted action, partial or unknown evidence can be restored; its original
native ID must be absent. Failed execution counters remain intact.

With the service's exact configuration and environment, run this using its
installed Python. Pass the selected source's absolute path. If the service uses
`--config`, pass that same path to `load` below.

```bash
MEM0_TELEMETRY=False ANONYMIZED_TELEMETRY=False python - /absolute/queue/dead/SOURCE.json <<'PY'
import sys
from pathlib import Path
from mem0.vector_stores.chroma import ChromaDB
from fidelis.budget import StoreBudget
from fidelis.config import load
from fidelis.degrade import _queue_dir

cfg = load()
store = ChromaDB(collection_name=cfg["collection"], path=cfg["store_path"])
budget = StoreBudget(cfg["store_path"], _queue_dir(), cfg["max_records"], cfg["collection"])
print("Restored source:", budget.restore_source(store, Path(sys.argv[1]).expanduser().resolve()))
PY
```

This verifies readback and preserves the exact source bytes, ID and attempt
history. It never replaces an active file. If refused or interrupted, retain
both paths for inspection; do not delete proof or force a partial extraction.
Restart the default macOS service with `launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/ai.hermeslabs.fidelis-server.plist`,
or use `systemctl --user start ai.hermeslabs.fidelis-server.service` on Linux.
Once dependencies recover, request `GET /replay` and verify the original ID with
`fidelis get ID --raw`. Background replay can then process the reactivated source;
dead sources themselves are never automatically retried.

## MCP contracts

Use a client that can launch a local stdio process. The registry command
`uvx fidelis-memory==0.3.0 mcp serve` starts the bridge. It can list all
six tools while the [Fidelis service](../README.md#set-up-a-persistent-installation)
is stopped. For `fidelis-server unreachable`, check that the service is
running and that its port matches the client's `FIDELIS_PORT` (default
`19420`). Run `fidelis doctor` in the service environment to check the port
and Ollama embedding model. Test recall with a known, non-sensitive note.

**Unreleased client behavior.** If a service check is in progress,
`fidelis health` and `fidelis doctor` poll for up to ten seconds plus
any request already in flight. Both exit 1 if the check stays unfinished
or the service reports degraded health. A listening service can still
load its store on first use. The memory count is unknown until then.

The MCP tool `fidelis_health` reads one health snapshot without polling,
then requests statistics. It keeps queue counts from the snapshot, uses
statistics for missing fields and shows unavailable counts as unknown.

**Unreleased service behavior.** `GET /health` and `GET /capabilities`
report degraded readiness while the queue or its `dead` folder contains records.
Read `problems` in the health response for the reasons. A cold store
can still load on first use. `GET /live` checks the process separately.

Both `GET /health` and `GET /stats` report `queued` and `dead_letter`.
These count records across stores sharing the queue. A record may
remain after a successful write. Check its ID against the original store
before archiving anything. An unknown count is `null`. Check access to
the directories and files, including links left by unfinished moves, or
retry after activity slows. During a large replay, moves can keep both
counts temporarily `null`. A read-only queue or `dead` directory pauses
imports even when both counts are known.

A running store checks the queue directory's device and inode. Restore
access to the original queue if a configured link changes. Stop the
service before moving or replacing storage and restart it with the
intended queue. Filesystems can reuse an inode after deletion.

Stable support covers macOS and Ubuntu. On other platforms without
directory descriptor APIs, the foreground service counts each folder by
path on a best-effort basis. These two counts can reflect different
moments during a move.

Between batches of 50 files, `watch` waits briefly for a running health
check. It pauses for an unavailable service, an unfinished check, a
failed read or search, unavailable writes to a loaded store, an unknown
queue count or at least 200 queued records. A smaller backlog or a
retained dead letter by itself does not pause imports. The service marks
these warnings with `queue_only`. Older watch clients and services
without detailed health treat any degraded status as pressure.

If pressure persists on a second check after five seconds, the scan
stops early. `watch --once` still exits 0 after the scan. Check the
reported ingestion count before assuming every file was imported.

**ChatGPT** [connects to remote MCP servers](https://help.openai.com/en/articles/12584461-connecting-custom-mcp-servers-in-chatgpt).
The stdio command cannot be pasted into a server URL field. Keep the
Fidelis HTTP service local. Its API does not provide a remote MCP endpoint.

For Claude Code with the published 0.3.0 package, use the
[native registration in the setup guide](../README.md#connect-an-agent).
Check its user-scope entry in Claude Code and verify tool discovery after restart.

If an earlier Fidelis installer wrote an entry to
`~/.claude/settings.local.json`, manage that entry with the explicit
`--settings ~/.claude/settings.local.json` option. Use the native
user-scope command for new registrations.

`fidelis mcp status --client CLIENT` inspects the saved registration for Claude
Code (`claude`, the default), Codex, Cursor, Copilot CLI, Gemini CLI, or OpenClaw.
It does not write configuration, create backups, repair entries, or start an
MCP server. Codex and OpenClaw use their native read-only MCP commands; Gemini
uses its version command and the selected JSON-with-comments settings file.
Each native command has a five-second timeout. OpenClaw may use both `show`
and `list` to distinguish an absent entry from an unreadable configuration.
Fidelis makes no connectivity probe. Native inspection commands retain their
usual startup behavior.

The output includes a state and a next action:

| State | Meaning | Exit code |
| --- | --- | --- |
| `configured` | Current installation's enabled launch registration | 0 |
| `absent` | No saved `fidelis` entry in the selected configuration | 1 |
| `conflict` | A foreign, stale, disabled, or incompatible named entry | 1 |
| `unavailable` | Configuration or required client CLI could not be read or verified, or unsupported options were selected | 1 |

For a `conflict`, review the client's saved `fidelis` entry. Re-enable it if
intended, or remove it through the client before running install again with the
same settings or scope. A remote or disabled entry can conflict even when its
saved command and arguments match. Local metadata such as environment entries
or a Copilot tool filter does not affect the registration check.

Status checks registration only, not credentials, environment variables,
backend health, live connections, or tool discovery. Use `fidelis health` and
the client's tool list for those separate checks. Output excludes raw config,
native diagnostics, saved launch commands, and environment values.
Direct config inspection accepts regular files up to 16 MiB, including
symlinks to regular files. OpenClaw uses its native reader after a file check.

`--settings PATH` selects a configuration for Claude, Cursor, Copilot, or
OpenClaw, using the same defaults and environment overrides as install.
Codex uses its native configuration and does not accept `--settings`.
Gemini accepts `--scope user|project` (default `user`), requires Gemini CLI
0.1.19 or newer with a readable version, and does not accept `--settings`.
Project scope from the home directory is refused because it resolves to the
user configuration. `--scope` is unavailable for other clients.

Exactly six tools are exposed: `fidelis_recall`, `fidelis_store`,
`fidelis_correct`, `fidelis_get`, `fidelis_recent`, `fidelis_health`.

- Recall requires `query`, defaults to `limit:5`, and accepts `mode:"fast"` or
  `mode:"thorough"`. Fast calls `/query`; thorough calls `/recall_hybrid` with
  `tier:"zero_llm"`. It does not silently escalate to a generative model.
  If the rendered recall exceeds 64 KiB, the tool returns an exact matching
  excerpt with its character offset and record ID where available. A clipped
  record without a matched span is labeled as a record prefix. Use
  `fidelis_get` with the ID for the full verbatim record.
- Store accepts `text` and optional temporal/source metadata. Use a
  time-aware server for temporal writes. The MCP bridge checks support
  before sending a declaration and confirms returned fields before
  reporting it as stored. Use `fidelis_health` to verify the connected
  service and check `FIDELIS_PORT` if temporal tools are unavailable.
- Correct takes the old `id` and replacement `text`. Already-superseded IDs are
  refused unless the caller explicitly chooses `force:true`.
- Get takes `id` and returns the full record plus correction links.
- Recent accepts `limit`, `kind` (`all` or `corrections`), and optional `since`.
- Health reports availability; a lazy, unloaded store is not an empty corpus.

The old four-tool surface and `cogito_*` compatibility tool names are retired.
Reconfigure standing instructions and restart MCP clients on upgrade.
JSON-RPC batches are accepted only when the negotiated protocol supports them
(`2025-03-26`); malformed input must not terminate the stdio service.

## Retrieval architecture

The default MCP path is a bounded vector search, followed by temporal/status
handling. It uses the local `nomic-embed-text` model; zero-LLM means no generative
model, not an absence of learned embeddings or local compute.

Long records use overlapping strict embedding windows. Search groups matching
windows by record ID and returns canonical text and provenance. When present,
`matched_spans` give the exact source text and zero-based, end-exclusive Unicode
character offsets into that record.

Persistent local stores also use an exact lexical candidate search when the
requested namespace's sidecar is available. This includes short-only
namespaces and applies across embedding revisions. The private SQLite sidecar
lives inside the store directory and has one file per canonical collection
and namespace. It holds record IDs, source digests, offsets, and salted
digests of normalized terms and adjacent terms. Include it in the store
backup and protect it like other derived memory data.

Normal writes, including replayed writes, commit the canonical record and
its dense retrieval coverage before attempting lexical postings. A lexical
failure leaves the write usable through dense retrieval and records a
namespace-scoped gap for later repair. A private journal records pending
lexical work before a canonical mutation. An interruption leaves a detectable
gap even when the lexical database can still be read. The journal contains
no record text or IDs. Backfill populates postings while
checking strict windows for older records. Its embedding checkpoint tracks
vector coverage independently of the lexical files. Search validates the
returned offsets and source digest against the canonical record before
using a lexical hit.

Thorough retrieval assembles candidates using multiple dense subqueries and,
with the `hybrid` extra, applies BM25 within that candidate pool. It merges
rankings through reciprocal rank fusion; BM25 does not independently search
the entire corpus. Without
BM25 the dense path remains available. Install the extra with:

```bash
python3 -m pip install "fidelis-memory[hybrid]==0.3.0"
```

The optional legacy filter and flagship tiers can call configured model
endpoints. Use the [default MCP recall benchmark](../bench/mcp_grounded/README.md)
for measured grounded answers through the default path.

## Retrieval coverage

JSON recall responses may include a `retrieval_coverage` object. Coverage
describes the current bounded operation and, separately, the result of any
historical backfill for the active snapshot.

| Field | Values and interpretation |
| --- | --- |
| `query_coverage` | `complete` means the planned searches and ranking completed within bounds. `partial` indicates a limit or degraded step. `failed` means candidate search failed. `not_run` indicates no search ran. |
| `aggregate_coverage` | Combines query execution with the history proof. An unverified or partial historical scope makes an otherwise complete query partial overall. |
| `candidate_search` | `ok`, `candidate_budget_exhausted`, `failed`, or `not_run`. |
| `rerank` | `ok`, `partial`, `failed`, or `not_run`. |
| `failed_probes` | Number of candidate probes that failed. |
| `historical_index` | `legacy_unverified` without a current scope receipt, `partial` for an incomplete scan, or `complete_proven_at_backfill`. See the [offline backfill procedure](#backfill-existing-embedding-coverage). |
| `canonical_embedding` | `available` when scoped canonical vectors match the active digest, `unverified` when the scope contains a different or unknown digest or exceeds the verification bound on older Chroma, or `incompatible` when canonical dimensions differ. Verified active-revision passages and scoped lexical postings can still retrieve the corresponding records. |
| `passage_search` | `available`, `unavailable`, or `not_run`. If the passage index is unavailable, available canonical and lexical hits remain eligible and query coverage is partial. |
| `sparse_search` | `ok`, `incomplete`, `budget_exhausted`, `failed`, or `not_run` for exact lexical candidate search. `incomplete` records a write or cleanup gap. A gap, failure or budget limit makes query coverage partial. |

A complete bounded search may return zero hits. Treat returned evidence as
selected material and use its provenance and temporal status to assess it. MCP
recall reports search failures as tool errors and surfaces partial coverage
in its text. Structured inquiries can report `retrieval_unavailable` or
`retrieval_incomplete`.

A write with `embedding_coverage: "verified_at_write"` covered that record
with strict embeddings for the active revision. A verified retry with the
same ID refreshes its passage index and preserves its canonical record and
vector. Historical coverage requires a separate active-revision backfill
receipt for the namespace.

## Local configuration and boundaries

Environment variables override file configuration. `fidelis-server --config PATH`
selects an explicit JSON config; otherwise `.cogito.json` then
`~/.cogito/config.json` are searched.

- `COGITO_STORE_PATH`: vector store directory, default `~/.cogito/store`.
- `COGITO_COLLECTION`: Chroma collection.
- `COGITO_USER_ID`: local namespace, not authentication.
- `FIDELIS_QUEUE_DIR` / `COGITO_QUEUE_DIR`: queue directory.
- `COGITO_OLLAMA_URL`: embedding/model service endpoint.
- `COGITO_EMBED_MODEL`: embedding model; keep one model per collection.
- `FIDELIS_RETRIEVAL_TELEMETRY_LOG`: optional retrieval diagnostics location.

Run one writable Fidelis server per store directory. On macOS and Linux the
server takes an exclusive lease on the resolved path, including paths reached
through symlinks. Connect multiple CLI or MCP clients to that server. For a
separate server, choose a separate `COGITO_STORE_PATH`, `FIDELIS_QUEUE_DIR`,
and port. During restarts, wait for the old server process to exit before
starting its replacement. The operating system releases the lease on exit.
Stop older servers and direct embedded Chroma clients before opening the same
directory. [Chroma deployment constraints](https://cookbook.chromadb.dev/core/system_constraints/)

Never expose the local HTTP service to untrusted networks. Local data is not
application-encrypted. Back up the entire configured store and queue before an
upgrade; preserve the old environment for rollback. See [SECURITY.md](../SECURITY.md).

## Native Gemini extension

Run the 0.3.0 local service and put `uvx` on your PATH. Use this extension
as your only Fidelis registration in Gemini. Existing 0.2.2 users can
follow the [upgrade instructions](releases/0.3.0.md#upgrade-and-rollback).

```sh
gemini extensions install https://github.com/hermes-labs-ai/fidelis --ref=v0.3.0
```

Both `gemini-extension.json` and `server.json` pin the 0.3.0 PyPI package.

## Pi prompt-time recall

Start the [Fidelis 0.3.0 local service](../README.md#set-up-a-persistent-installation).
For an existing store, follow the
[upgrade and rollback guide](releases/0.3.0.md#upgrade-and-rollback) first.
Then install the tagged extension and restart Pi.

```sh
pi install git:github.com/hermes-labs-ai/fidelis@v0.3.0
pi list
```

The extension sends each prompt of at least three non-whitespace characters
to the local Fidelis service to find up to three matching passages. A hosted
model provider can receive those passages and record IDs. While loaded, the
extension filters earlier recall messages out of later model requests. It uses
read-only recall and lets the turn continue when the service is unavailable.

Fidelis writes the prompt's first 50 characters to its service log after a
completed recall. A saved Pi session can retain displayed passages and IDs.
Resuming that session without the extension can include those saved passages
in later model requests. Use `pi --no-session` for an ephemeral run.

For a custom port, set `FIDELIS_PORT` to the matching numeric service port in
the shell that starts Pi.
