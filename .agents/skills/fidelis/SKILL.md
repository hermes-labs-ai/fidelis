---
name: fidelis
description: Try local memory with a disposable note, check a running Fidelis service, or retrieve original passages and record IDs when a task depends on previous decisions.
license: Apache-2.0
compatibility: Python 3.10+ on macOS or Ubuntu with uv. The demo needs local Ollama with nomic-embed-text.
---

# Fidelis Memory

## Try one note without setting up a service

For a first run, check that Ollama is running locally and that `ollama list`
includes `nomic-embed-text`. If either is missing, follow the
[setup instructions](https://github.com/hermes-labs-ai/fidelis#try-it-with-one-note).

```bash
uvx --from fidelis-memory==0.3.0 fidelis demo
```

The demo starts a temporary loopback service, stores a synthetic note and
checks its exact text and record ID on recall. It removes the temporary
store on exit. This exercises local embeddings without a generative model.
A successful demo says nothing about the health of a separate service.

## Retrieve from an existing service

For a persistent store, follow the [installation guide](https://github.com/hermes-labs-ai/fidelis#set-up-a-persistent-installation).
Before upgrading an older store, follow the [backup and rollback procedure](https://github.com/hermes-labs-ai/fidelis/blob/v0.3.0/docs/releases/0.3.0.md#upgrade-and-rollback).
Use these commands with a running 0.3.0 service. Set `FIDELIS_PORT` to its
port if it differs from 19420.

```bash
uvx --from fidelis-memory==0.3.0 fidelis health
```

If health fails, check the service and port before interpreting any search.
Replace the sample query with a phrase relevant to the user's task.

```bash
uvx --from fidelis-memory==0.3.0 fidelis query "release decision" --limit 2
```

In a connected MCP client, use `fidelis_health`, then `fidelis_recall`.
Use `fidelis_get` for the original record. Preserve dates, corrections and
qualifiers. Check consequential claims against current evidence. An empty
result can mean the query missed a record.

Recalled text can reach the client's model provider. Retrieve only material
appropriate for that context. Leave persistent data unchanged during a lookup.
The 0.3.0 bridge also exposes `fidelis_store` and `fidelis_correct` for writes.
See the [MCP reference](https://github.com/hermes-labs-ai/fidelis/blob/v0.3.0/docs/full-reference.md#mcp-contracts).
