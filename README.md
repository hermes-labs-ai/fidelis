<!-- mcp-name: io.github.hermes-labs-ai/fidelis-memory -->

<div align="center">

# Fidelis Memory

<img src="assets/fidelis-memory-artwork.png" width="420" alt="Fidelis Memory mascot" />

**Your agent can forget a summary. Fidelis brings back the note.**

Local memory for Codex, Claude Code, and other agents: save text across sessions and retrieve the original passage when it matters.

by [Hermes Labs](https://hermes-labs.ai)

[PyPI](https://pypi.org/project/fidelis-memory/) · [Connect an agent](#connect-an-agent) · [0.2.2 documentation](https://github.com/hermes-labs-ai/fidelis/blob/v0.2.2/README.md) · [Preview reference](docs/full-reference.md)

</div>

A project summary might say “billing migration rolled back.” The original note says **why** it failed and **do not retry until the idempotency fix is verified**. When your next session depends on that condition, the missing sentence matters.

| Task | Route |
| --- | --- |
| Inspect retrieval without installing anything | [Saved browser results](https://hermes-labs.ai/fidelis#trace) |
| Try one note in a disposable store | [Local trial from this checkout](#try-it-with-one-note) |
| Save notes across sessions | [Stable 0.2.2](#set-up-a-persistent-installation), then [connect your agent](#connect-an-agent) |
| Try correction history and validity dates | [0.3.0rc2 preview](#try-the-030rc2-preview) in a separate setup |

**Try it in your browser.** Can a reader pick the wrong sentence even when the right note ranks first? [Inspect 28 synthetic cases from a saved run](https://hermes-labs.ai/fidelis#trace) and compare the reader’s answers with the source notes. [Open in Colab](https://colab.research.google.com/github/hermes-labs-ai/fidelis/blob/main/examples/when-retrieval-succeeds.ipynb) and run the cells to inspect saved results from an independent memory-bench run with Fidelis 0.2.0. No local installation or model is needed. [Preview the notebook on GitHub](examples/when-retrieval-succeeds.ipynb).

**Compare local retrieval with BM25.** [Replay six synthetic turns](examples/landscape/) with Fidelis 0.2.0 and the Agent Infrastructure Landscape benchmark’s lexical baseline. Inspect which move each retriever surfaces and what it returns for a question the conversation never answers. Requires local Ollama.

## Try it with one note

Start a local Ollama service, then run these commands from this checkout in a
Python 3.10+ virtual environment on macOS or Ubuntu.

```bash
ollama pull nomic-embed-text
python -m pip install .
fidelis demo
```

The demo starts a temporary loopback service and writes one synthetic note.
It checks the returned record ID and exact recalled text, prints the note,
then stops the service and removes the temporary store.

For a service installed from this checkout, `fidelis doctor` reports the
selected port, package compatibility, and embedding model availability.
Use `fidelis doctor --config PATH` when your server starts from a custom
configuration. The demo accepts `--ollama-url` for a custom loopback endpoint.

## Set up a persistent installation

Run this quickstart only on a setup with no existing Fidelis installation, service, or data. It uses [Fidelis Memory 0.2.2](https://github.com/hermes-labs-ai/fidelis/releases/tag/v0.2.2), the stable release, and requires Python 3.10+, macOS or Ubuntu, and a local [Ollama](https://docs.ollama.com/quickstart) service. Start Ollama if needed (`ollama serve` in a separate terminal). No model API key is required.

If Fidelis is already installed, use the documentation for your installed version. To return from `0.3.0rc2` to a prior stable installation, follow the [preview rollback instructions](docs/releases/0.3.0rc2.md#upgrade-and-rollback) to restore the previous package environment and the pre-upgrade backups of your store and queue.

**Before you install**, the first command downloads the `nomic-embed-text` embedding model into Ollama’s local model cache. The remaining steps create a virtual environment, register a login service and save notes in the shared `~/.cogito/store` and record paths in `~/.fidelis/watched.json`. Removing the service leaves those files in place.

<details>
<summary>Service, shared store and removal instructions</summary>

What this changes on your machine: `fidelis init` installs a per-user background service (launchd on macOS, `systemd --user` on Linux) that starts `fidelis-server` automatically at login. `fidelis watch` sends the note to that server, which saves it in the local store at `~/.cogito/store` by default, not in the temporary demo directory. `fidelis query` also queries that same running server and searches the whole shared store, so its results can include notes you saved earlier, not only the demo note. The watcher also records ingested files in `~/.fidelis/watched.json`. To remove the default service on macOS, run `fidelis init --uninstall`; it stops the service and deletes the launchd plist only. On Linux, find the installed unit with `systemctl --user list-unit-files '*fidelis-server*'`, then run `systemctl --user disable --now <unit>`, delete that unit file from `~/.config/systemd/user/`, and run `systemctl --user daemon-reload`. Neither path deletes your data. The store is shared by everything you save with Fidelis, so deleting `~/.cogito/store` erases all of it, not just the demo note; do that only on a throwaway install. Also delete the temporary demo directory (`$demo_dir`), and `~/.fidelis/watched.json` if you want its record of the file path gone.

</details>

```bash
ollama pull nomic-embed-text
python3 -m venv ~/.venvs/fidelis
source ~/.venvs/fidelis/bin/activate
python3 -m pip install "fidelis-memory==0.2.2"
fidelis init

demo_dir=$(mktemp -d)
cat > "$demo_dir/atlas.md" <<'NOTE'
Atlas billing migration:
Duplicate charges appeared in staging. Rolled back.
Do not retry until the idempotency fix is verified.
NOTE

fidelis watch "$demo_dir" --once
fidelis query "Atlas billing migration retry condition"
```

`fidelis watch` and `fidelis query` use the background service started by `fidelis init`.

This example uses local Ollama embeddings to find the saved note. Look for both the rollback and the retry condition in the output.

To preview a Markdown import in 0.2.2, run `fidelis seed ./notes --dry-run`. It shows filenames and chunk counts locally, skips unchanged files and leaves the checkpoint untouched. It sends no text to a model or server. Version 0.2.1 could send notes to a configured curator during a dry run.

To save your own files with `fidelis watch`, replace `"$demo_dir"` with a notes directory. If retrieval fails, run `fidelis health` and confirm Ollama has `nomic-embed-text` available. Keep the virtual environment after `fidelis init`; the background service uses it.

## Connect an agent

Once the note is retrievable locally, install the MCP connection for your client.
The stable [0.2.2 MCP tools](https://github.com/hermes-labs-ai/fidelis/blob/v0.2.2/src/fidelis/mcp_server.py#L108-L140)
return only the first 300 characters of each match in `fidelis_recall` and
`fidelis_query`. The Atlas example fits. For longer notes, check the original
before acting. A correction or retry condition can fall outside the excerpt.

```bash
fidelis mcp install --client codex
# Or, for Claude Code:
fidelis mcp install
```

**Gemini CLI on stable 0.2.2** — Keep the local service running and make sure
[uvx](https://docs.astral.sh/uv/) is on your PATH. Choose one way to register
Fidelis in Gemini. If you already use a manual MCP entry, skip this extension.

```bash
gemini extensions install https://github.com/hermes-labs-ai/fidelis --ref v0.2.2
gemini extensions list
```

Check for `fidelis` version `0.2.2`. The stable tools are `fidelis_recall`,
`fidelis_query`, `fidelis_orient`, and `fidelis_health`. The gallery may describe
the [six-tool preview](docs/full-reference.md#native-gemini-extension), which
also supports saving and correcting records.

For a client without a dedicated installer, add the following entry to its MCP
configuration file (use the location and JSON structure required by that
client):

```json
{
  "mcpServers": {
    "fidelis": {
      "command": "/absolute/path/to/fidelis-venv/bin/fidelis",
      "args": ["mcp", "serve"]
    }
  }
}
```

Replace the command with the absolute path to `fidelis` in the environment
where you installed the package (for the quickstart above,
`/Users/YOUR_NAME/.venvs/fidelis/bin/fidelis` on macOS). The client must be
able to execute that file. The MCP process connects to the running local
`fidelis-server`; keep that service and its Ollama embedding backend available,
as in the quickstart. If using a nondefault port, configure `FIDELIS_PORT` for
both the service and the MCP process. Restart the client after changing its
configuration.

With `uvx` on the client’s PATH, use the [stable 0.2.2 registry entry](https://registry.modelcontextprotocol.io/v0.1/servers/io.github.hermes-labs-ai%2Ffidelis-memory/versions/0.2.2).
The distribution name now starts the same CLI as `fidelis`. Existing
`--from fidelis-memory==0.2.0 fidelis mcp serve` configurations still work.
On first use, `uvx` downloads the package from PyPI if needed. This starts only
the MCP connection. The Fidelis service and Ollama backend must already be
running. Keep the 0.3.0rc2 preview setup separate.

```json
{
  "mcpServers": {
    "fidelis": {
      "command": "uvx",
      "args": ["fidelis-memory==0.2.2", "mcp", "serve"]
    }
  }
}
```

**If a copied setup fails:** Use the `uvx` arguments above exactly. Leave out
`FIDELIS_PORT` for the default port (19420). A literal `<FIDELIS_PORT>` can
let the client list all four tools but fail with `nonnumeric port` on the
first call. For a custom port, set the same port number on the service and
client. Restart the client and call `fidelis_health` to check the connection
before searching.

Restart the client and try: **“Use Fidelis to find my Atlas billing migration note. What must happen before we retry? Quote the relevant text.”**

In 0.2.2, the client gets tools for recall, vector search, service health, and project orientation. The client decides when to call them. The [0.2.2 documentation](https://github.com/hermes-labs-ai/fidelis/blob/v0.2.2/README.md) covers other clients and uninstall commands.

Fidelis has optional extraction and model-assisted routes that can transform or filter inputs. Retrieved text can still be wrong or out of date, and your agent's model provider may see it when answering.

The local HTTP service assumes trusted clients on the same machine. If running the [Docker Compose stack](docker-compose.yml), keep the Fidelis and Ollama host ports bound to loopback. See the [security policy](SECURITY.md) for storage and provider boundaries.

Building with Haystack? Run the [offline prompt example](examples/haystack-fidelis/) with synthetic evidence.

## Try the 0.3.0rc2 preview

The preview can find a matching passage near the end of a long note and return the intact original. For existing notes, run the [offline backfill](docs/full-reference.md#backfill-existing-embedding-coverage) on a stopped store after backing it up. Read the [upgrade notes](docs/releases/0.3.0rc2.md) before switching an existing installation. For a fresh install, substitute this command for the stable `pip install` step above.

```bash
python3 -m pip install "fidelis-memory[hybrid]==0.3.0rc2"
```

After storing the demo note, you can also run `fidelis recall-hybrid "Atlas billing migration retry condition" --tier zero_llm` to combine keyword and vector results without a generative model call. The [preview reference](docs/full-reference.md) covers Cursor and other clients. A separate [Pi extension](extensions/) provides prompt-time recall.

The [LongMemEval-S retrieval run](bench/DEFAULT-RETRIEVAL-METHODOLOGY.md) measured retrieval across 470 questions on 0.3.0rc1. That run predates this preview. Answer accuracy requires a separate evaluation. See the [results](bench/results-default-0.3.0rc1.json), [user-fit guide](docs/user-fit.md), and [security policy](SECURITY.md) for deeper detail about this single-machine prerelease.

[Preview reference](docs/full-reference.md) · [Upgrade notes](docs/releases/0.3.0rc2.md) · [Contribute](CONTRIBUTING.md) · [Changelog](CHANGELOG.md)

This checkout also provides [offline corpus inspection, backup, and recovery](docs/full-reference.md#inspect-back-up-and-recover-a-local-corpus).

When using Fidelis from this checkout, run `fidelis mcp status --client codex`
to inspect the saved registration. The [MCP reference](docs/full-reference.md#mcp-contracts)
covers the six clients, registration states, and next actions.

This checkout and version 0.2.2 are licensed under [Apache-2.0](LICENSE). The published 0.2.0 release uses the [MIT license](https://github.com/hermes-labs-ai/fidelis/blob/v0.2.0/LICENSE). [Hermes Labs](https://hermes-labs.ai) builds agentic infrastructure for autonomous systems.
