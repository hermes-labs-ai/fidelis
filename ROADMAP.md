# Fidelis Memory roadmap

## Qualify 0.3.0 for stable release

0.2.2 is the stable four-tool line. 0.3.0rc2 is the six-tool preview with
time-aware records and complete-text passage retrieval.

- Install the built candidate from a fresh environment on supported macOS and
  Ubuntu. Verify a no-credential first store and recall, then run the exact
  release artifact through CLI and MCP with matched client and service versions.
- Upgrade isolated stores from published 0.2.x and the earlier preview.
  Check exact IDs, original text, source metadata, correction chains, queued
  writes, and import checkpoints before and after. Resume an interrupted backfill.
  Roll back to the retained package and pre-upgrade copy, then perform normal
  reads. Preserve writes accepted after cutover in a separately verified copy.
- Exercise long records with buried evidence, nearby distractors, historical
  questions, and superseded decisions. Verify character offsets against the
  canonical text across normal retrieval paths.
- Keep release coordinates aligned across GitHub, PyPI, the MCP Registry,
  native extensions, and public setup instructions. Verify a fresh install and
  a real client invocation from the published artifacts.

## Make the local store operable

- Enforce a store-wide admission bound across direct writes, bulk imports,
  and replay. Prove concurrent admission, duplicate handling, actionable
  rejection, and capacity accounting after restart. [Issue #60](https://github.com/hermes-labs-ai/fidelis/issues/60)
- Inspect an entire namespace by stable ID, original text, metadata, and
  correction state. Recover a verified backup into a new target and prove the
  same evidence through normal reads. [Issue #66](https://github.com/hermes-labs-ai/fidelis/issues/66)
- Preserve the [storage and retrieval invariants](docs/storage-and-retrieval.md).
  Change the storage layout only when an observed operational problem and the
  recovery evidence justify it.

## Improve the first integration

- Walk through an isolated first use from a developer's clean environment.
  Use diagnostics to identify an unavailable service, model, port, data
  location, or MCP registration. Test the supported fixes through the same
  client entry points.
- Stage Windows foreground support when a reproduced Windows-only workflow
  warrants it. Require writer exclusion, crash recovery, clean shutdown, and
  live Ollama and MCP before qualifying a native installer.
  [Windows feasibility run](https://github.com/hermes-labs-ai/fidelis/actions/runs/49375693525)
- Keep the measured Ollama runtime for stable. Qualify any alternate provider
  on immutable model identity, strict overflow handling, and exact evidence
  after index transition. Repeat the frozen retrieval and resource comparisons.
  [Provider comparison](https://github.com/hermes-labs-ai/fidelis/actions/runs/49374528528)

## Measure retrieval and grounded answer quality

- Retain a runnable embedding-window probe and the Vault replay.
  [Embedding probe #104](https://github.com/hermes-labs-ai/fidelis/pull/104) ·
  [Vault replay #105](https://github.com/hermes-labs-ai/fidelis/pull/105)
- Compare frozen candidate and baseline profiles on the same question sets.
  Publish exact source and model identities, retrieval and answer denominators,
  failure behavior, run time, and resource use. Preserve unfavorable results
  and identify which conclusions depend on the exposed LongMemEval-S corpus.
  [Runner #106](https://github.com/hermes-labs-ai/fidelis/pull/106) ·
  [Adapter comparisons #107](https://github.com/hermes-labs-ai/fidelis/pull/107)
- Run fixed-reader synthetic cases through real default MCP recall. Report
  exact evidence support, corrections, historical answers, and justified
  abstention per case, including misses. [Issue #61](https://github.com/hermes-labs-ai/fidelis/issues/61)
