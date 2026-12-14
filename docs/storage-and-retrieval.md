# Storage and retrieval decisions

## Keep record identity and evidence together

A canonical record has a stable ID, verbatim text, its storage namespace,
and the metadata recorded with that text. Corrections append records with
declared links to older IDs. Preserve both texts, the declarations, and
recording times when copying or backfilling a corpus. Readers resolve each
ID against canonical data and can see both sides of a correction. A record
documents a claim and when it was captured. Consumers evaluate whether the
source supports the answer.

Chroma currently stores the canonical payload and its initial dense vector
together. Keep that layout while proving recoverability and portability.
The vector can affect admission to a result set, but the canonical payload
supplies the answer evidence. Moving canonical records to another backend
requires a lossless round trip for existing IDs, text, metadata, and links
before a release can change the layout.

## Make derived state recoverable

Passage vectors and lexical postings are indexed against the canonical
record and its content revision. A matched span must equal the canonical
text slice at its reported character offsets. A backfill can add passage
coverage to existing records without replacing their text, IDs, or initial
vectors. Report the observed coverage and the ranking budget when returning
partially assessed results.

The temporal sidecar accelerates date and supersession lookups. The
declared links and recording times also live on the canonical records.
Offline inspection computes correction state from those declarations.
A native backup preserves the Chroma store and temporal sidecar together.
Recovery verifies the copied files and publishes a fresh target.

An input queue and seed checkpoints describe pending operations and import
acknowledgements. Preserve these separately when moving an installation.
The server only reports a record as persisted after it can verify the
write. Retrying an already confirmed record should resolve to its existing ID.

## Keep retrieval and providers behind their respective contracts

The default retrieval route uses local embeddings. Hybrid recall adds
lexical retrieval and bounded reranking while reusing the same evidence
IDs. Optional extraction and model-assisted ranking have their own call
paths. Inspection and verified backups operate on local stored evidence
without starting a model.

Historical passage coverage is scoped to the corpus generation and the
embedding model revision. Changing the embedding provider or model requires
a deliberate index transition and comparable recall tests. Preserve the
canonical records across that transition. Inspect which corpus, index, and
model version produced a result before attributing a regression.

### Bind vector scores to the model that produced them

The reader can trust a span only after resolving its offsets against the
canonical text. Apply the same identity check to vector scores by recording
the embedding model digest with each new canonical vector. Use canonical
vectors for dense ranking when their digest matches the query model. Keep
older records available by ID and build active-model passages from their
original text in the stopped-store backfill.

On Ubuntu CPU, Nomic v1.5 F16 through Ollama and Nomic v1.5 INT8 through
FastEmbed both ranked the expected record first for six of eight fixed
questions. Lexical postings supplied all eight exact supporting spans in
the expanded run. FastEmbed reduced warm query latency and model size in
this fixture and used more sampled provider memory. Ollama remains the
release runtime. A future native provider needs reproducible model identity,
strict overflow handling, and measured end-to-end benefit.
[Provider evaluation](https://github.com/hermes-labs-ai/fidelis/actions/runs/49374528528)

The provider-switch probe compared vectors with the same 768 dimensions.
Reading the old store under the new runtime changed the top-five order on
four of eight questions in the first run and eight of eight in the second.
The stopped-store backfill restored fresh-index ordering on all eight and
preserved all ten IDs, texts, and sources. Keep that transition repeatable
when qualifying another provider.
[Transition verification](https://github.com/hermes-labs-ai/fidelis/actions/runs/49374528528)

## Keep consumers on the same evidence contract

The CLI and MCP bridge call the HTTP service for live reads and writes.
Standard reads surface canonical text, IDs, stored time information, and
evidence ranges where available. Consumers can retrieve a full record and
correction chain by ID. MCP tools should describe what the service has
confirmed, including deferred writes and incomplete retrieval. Use the
offline corpus commands for owner-operated inspection and recovery.

Verify client interoperability by starting the published package, reaching
the actual service, writing a record, reading its ID, and checking correction
and recall behavior. Include the package version, client protocol, provider
identity, and the method used to isolate the store in the receipt.

## Qualify each operating system through its native lifecycle

The Windows Server 2025 probe installed the same wheel as Ubuntu under Python
3.13.14. A foreground server with a deterministic embedding stub stored and
returned the exact Unicode and CRLF text under the same ID. Two processes
opened the same store, the demo failed to start its child, and offline
embedding backfill failed to load the Unix lock. Sparse retrieval did not
run in the probe. [Windows runtime run](https://github.com/hermes-labs-ai/fidelis/actions/runs/49375693525)

Stable qualification covers macOS and Ubuntu. A Windows foreground workflow
requires cross-process writer exclusion, crash recovery, orderly shutdown of
an isolated child process, and real Ollama and MCP interoperability. Qualify
the native service installer after the foreground workflow demonstrates use.
