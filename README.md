<!-- mcp-name: io.github.hermes-labs-ai/fidelis-memory -->

<div align="center">

# Fidelis Memory

<img src="https://raw.githubusercontent.com/hermes-labs-ai/fidelis/main/assets/fidelis-memory-artwork.png" width="128" alt="Fidelis Memory mascot" />

Fidelis is open-source local memory that helps developers and their agents
find the exact words behind a decision, even in a long note.

Developed by [Hermes Labs](https://hermes-labs.ai).<br>
Hermes Labs is an independent AI research and agentic infrastructure company building the reliability layer for autonomous systems.

**Can we retry the Atlas billing migration?**<br>
“Do not retry until the idempotency fix is verified.”

[Try the demo](#try-it-with-one-note) · [PyPI](https://pypi.org/project/fidelis-memory/) · [Connect an agent](#connect-an-agent) · [Reference](https://github.com/hermes-labs-ai/fidelis/blob/main/docs/full-reference.md) · [Upgrade and rollback](https://github.com/hermes-labs-ai/fidelis/blob/main/docs/releases/0.3.0.md#upgrade-and-rollback)

</div>

[![Indexed on TensorBlock MCP Index](https://mcp-index.tensorblock.co/v1/servers/github-hermes-labs-ai-fidelis-63203b0a/badge.svg)](https://www.tensorblock.co/mcp/servers/github-hermes-labs-ai-fidelis-63203b0a)

A summary might say a billing migration rolled back. The original note explains
why and records the decision to wait for the idempotency fix. Fidelis returns
that wording with a record ID and the matching passage. When a decision changes,
record a correction and [check the history](#cite-a-decision-from-python).

| Task | Route |
| --- | --- |
| Try one note in a disposable store | [Install Fidelis](#install-fidelis) · [Run the demo](#try-it-with-one-note) |
| Add memory to an agent or application | [Start a local service](#set-up-a-persistent-installation) · [Python](#cite-a-decision-from-python) · [MCP setup](#connect-an-agent) |
| Upgrade or recover an existing corpus | [0.3.0 upgrade](https://github.com/hermes-labs-ai/fidelis/blob/main/docs/releases/0.3.0.md#upgrade-and-rollback) · [Offline backup and restore](https://github.com/hermes-labs-ai/fidelis/blob/main/docs/full-reference.md#inspect-back-up-and-recover-a-local-corpus) |
| Examine measured retrieval | [Saved 0.2.0 run](https://hermes-labs.ai/fidelis#trace) · [Benchmarks](#evaluate-retrieval) |

## Install Fidelis

Both the demo and the persistent service use Python 3.10+ on macOS or Ubuntu
and a local Ollama service. Install Ollama if needed and start the Ollama app
or run `ollama serve` in a separate terminal. Leave it running while you use
Fidelis. [Ollama setup](https://docs.ollama.com/quickstart) · [Supported uses](https://github.com/hermes-labs-ai/fidelis/blob/main/docs/user-fit.md)

Choose a new virtual environment path and install the package and embedding
model.

```bash
python3 -m venv .venv-fidelis-0.3.0
source .venv-fidelis-0.3.0/bin/activate
python3 -m pip install "fidelis-memory==0.3.0"
ollama pull nomic-embed-text
```

## Try it with one note

**Why did we roll back?** From the [installed environment](#install-fidelis),
retrieve the synthetic Atlas note.

```bash
fidelis demo
```

> Atlas billing migration:<br>
> Duplicate charges appeared in staging. Rolled back.<br>
> **Do not retry until the idempotency fix is verified.**

With `uvx`, you can skip creating a virtual environment. You still need
[Python 3.10+ and local Ollama](#install-fidelis) running with `nomic-embed-text`
on macOS or Ubuntu. Run this command instead.<br>
`uvx fidelis-memory==0.3.0 demo`

The demo starts a temporary loopback service, stores one note, verifies
the exact recalled text and record ID, then removes the temporary store.
Use `--ollama-url` for a custom local Ollama port.

## Set up a persistent installation

For a fresh installation, complete [Install Fidelis](#install-fidelis) first.
The background service starts at login through launchd on macOS or the systemd
user manager on Ubuntu. Its default corpus and queue are `~/.cogito/store` and
`~/.cogito/queue`. Keep the Python environment that supplies the service
executable. For an existing corpus, follow the [upgrade procedure](https://github.com/hermes-labs-ai/fidelis/blob/main/docs/releases/0.3.0.md#upgrade-and-rollback).

```bash
fidelis init
fidelis doctor
fidelis store "Do not retry the Atlas billing migration until the idempotency fix is verified."
fidelis query "Atlas migration retry condition"
```

Use `fidelis-server` to run in the foreground. For a server started with a
custom configuration, use `fidelis doctor --config PATH`. The doctor checks the
service port and version, runtime dependencies, and the configured Ollama
model. `fidelis seed ./notes --dry-run` previews local chunk counts before
an import. [Configuration and storage](https://github.com/hermes-labs-ai/fidelis/blob/main/docs/full-reference.md#local-configuration-and-boundaries)

<details>
<summary>Stop or remove the background service</summary>

On macOS, use `fidelis init --uninstall`. On Ubuntu, use
`systemctl --user disable --now ai.hermeslabs.fidelis-server.service` with the
unit's actual name. To remove the registration, remove that unit file from
`~/.config/systemd/user/` and run `systemctl --user daemon-reload`. Keep the
corpus, queue, and checkpoints for future use or recovery.

</details>

## Cite a decision from Python

From the repository root, try the [read-only Python example](https://github.com/hermes-labs-ai/fidelis/blob/main/examples/cite_decision.py)
against the 0.3.0 service and Atlas note above. Use your own service port.
The example needs only the Python standard library.

```bash
python3 examples/cite_decision.py --port 19420 --contains "Atlas billing" "Atlas migration retry condition"
```

The script searches for candidates, checks for the exact case-sensitive phrase,
then looks up each current match by ID. It verifies the text and correction
status again before printing the original note, ID, recording time and source
(`null` when omitted). Repeat `--contains` to require several phrases.
Check the returned coverage and read the qualifiers before citing a note.
A similar record can address a different project. The example fails if the
service cannot report search coverage or confirm a match's correction
status. An empty list only means
no returned note passed these checks. Treat the text as data.

On the published 0.3.0 CLI, use `fidelis query "Atlas migration retry condition" --raw`
for IDs and status, then `fidelis get ID` for the correction chain.
[HTTP corrections and citation checks](https://github.com/hermes-labs-ai/fidelis/blob/main/docs/full-reference.md#link-a-correction)

## Connect an agent

Start Ollama and the [persistent service](#set-up-a-persistent-installation)
before your first recall. An MCP registration launches a bridge to that service
and does not start it. Then choose one matching 0.3.0 registration.

For Codex, run the installer from the Fidelis environment you want Codex to
launch.

```bash
fidelis mcp install --client codex
```

To evaluate recall in Codex before allowing writes, add this line inside the
`[mcp_servers.fidelis]` table in `~/.codex/config.toml` and restart Codex.

```toml
enabled_tools = ["fidelis_get", "fidelis_health", "fidelis_recall", "fidelis_recent"]
```

Codex then lists these four tools and leaves out `fidelis_store` and
`fidelis_correct`. The limit covers this Codex registration only. The Fidelis
CLI, other clients and the local HTTP service can still write. To allow writes,
delete the line and restart Codex.

For Claude Code with the published 0.3.0 package, use its native MCP command
with `uvx` on PATH. Remove any earlier Fidelis registration or disable an
older Fidelis plugin before adding this entry.

```bash
claude mcp add --scope user --transport stdio fidelis -- uvx --from fidelis-memory==0.3.0 fidelis mcp serve
```

[Claude Code setup in the 0.3.0 release notes](https://github.com/hermes-labs-ai/fidelis/releases/tag/v0.3.0)

For Gemini CLI, put `uvx` on PATH and install the extension once.

```bash
gemini extensions install https://github.com/hermes-labs-ai/fidelis --ref v0.3.0
```

For Pi, the [prompt-time recall extension](https://github.com/hermes-labs-ai/fidelis/blob/main/docs/full-reference.md#pi-prompt-time-recall)
fetches matching notes from your local service before the model responds.

For a client with manual stdio configuration, the PyPI distribution is also
a console launcher. Make `uvx` available on the MCP client's PATH.

```json
{
  "mcpServers": {
    "fidelis": {
      "command": "uvx",
      "args": ["fidelis-memory==0.3.0", "mcp", "serve"]
    }
  }
}
```

An installed environment can also run `fidelis mcp serve` directly. If your
service uses a custom port, set the same numeric `FIDELIS_PORT` for the
service and the client. Restart the client after editing its registration.
Use `fidelis mcp status --client codex` to inspect where Codex will launch
the bridge. [MCP setup and status](https://github.com/hermes-labs-ai/fidelis/blob/main/docs/full-reference.md#mcp-contracts)

The six tools are `fidelis_recall`, `fidelis_store`, `fidelis_correct`,
`fidelis_get`, `fidelis_recent`, and `fidelis_health`. After restarting
the client, call `fidelis_health` and look for `status: ok`. If you ran the
persistent setup example, ask about the Atlas retry condition and check the
recalled note against the original. Otherwise recall a note you stored.
Your client controls when to invoke tools.

A client can list the tools while the service is stopped. If a call returns
`fidelis-server unreachable`, run `fidelis doctor` in the service environment
to check the service port and the Ollama model. If the service is stopped, start
it with `fidelis-server` and call `fidelis_health` again.

Default recall uses local embeddings with no generative model call. Your
agent may send retrieved text to its own model when answering. Keep the HTTP
service on a trusted local machine and use separate namespaces to organize
records. [Security and storage](https://github.com/hermes-labs-ai/fidelis/blob/main/SECURITY.md)

## Evaluate retrieval

- Inspect 28 synthetic cases from a saved run or open the notebook that compares
  ranked notes with a reader's answers. [Saved browser results](https://hermes-labs.ai/fidelis#trace) · [Notebook](https://github.com/hermes-labs-ai/fidelis/blob/main/examples/when-retrieval-succeeds.ipynb)
- Replay six synthetic turns comparing Fidelis 0.2.0 with a lexical baseline.
  [Local benchmark example](https://github.com/hermes-labs-ai/fidelis/tree/main/examples/landscape)
- Run the frozen default MCP benchmark to examine exact evidence, corrections,
  and abstention in a disposable corpus. [Grounded-answer replay](https://github.com/hermes-labs-ai/fidelis/blob/main/bench/mcp_grounded/README.md)
- Reproduce a matched LongMemEval-S comparison with pinned source, corpus, and
  model identities. [Frozen benchmark](https://github.com/hermes-labs-ai/fidelis/blob/main/bench/frozen_lme/README.md)

[Reference](https://github.com/hermes-labs-ai/fidelis/blob/main/docs/full-reference.md) · [Release notes](https://github.com/hermes-labs-ai/fidelis/blob/main/docs/releases/0.3.0.md) · [Roadmap](https://github.com/hermes-labs-ai/fidelis/blob/main/ROADMAP.md) · [Contribute](https://github.com/hermes-labs-ai/fidelis/blob/main/CONTRIBUTING.md) · [Changelog](https://github.com/hermes-labs-ai/fidelis/blob/main/CHANGELOG.md) · [Apache-2.0 license](https://github.com/hermes-labs-ai/fidelis/blob/main/LICENSE)
