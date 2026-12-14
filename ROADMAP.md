# Fidelis Memory roadmap

## Stable release and upgrades

0.3.0 is the stable six-tool release. Its upgrade exercises cover 0.2.2,
0.3.0rc1, and 0.3.0rc2. They check stable IDs, original text, correction history,
buried evidence offsets, and recall after rollback. [Upgrade and rollback](docs/releases/0.3.0.md#upgrade-and-rollback) · [Release verification](docs/releases/0.3.0.md#verification) · [Publication run](https://github.com/hermes-labs-ai/fidelis/actions/runs/49389341053)

- Before the next stable release, verify the built artifact on supported macOS
  and Ubuntu. Exercise a fresh store through the CLI and an MCP client with the
  matching service. Verify that GitHub, PyPI, the MCP Registry, and native
  extension instructions agree on the release, then repeat first use from
  the published package.
- For a change to stored records, index layout, or write replay, prove upgrade
  and rollback on isolated copies. Verify exact IDs, text, sources, correction
  chains, queued writes, and import checkpoints. Resume a backfill after an
  interruption and verify the separately retained writes accepted after cutover.
- For a retrieval change, check that buried evidence and historical corrections
  resolve to exact canonical text slices through the service and MCP.

## Make the local store operable

- 0.3.0 ships a record budget across direct writes, imports, and replay. It
  also ships namespace inspection, verified backup, and restore into a fresh
  target. [Issue #60](https://github.com/hermes-labs-ai/fidelis/issues/60) ·
  [Issue #66](https://github.com/hermes-labs-ai/fidelis/issues/66) ·
  [Corpus commands](docs/full-reference.md#inspect-back-up-and-recover-a-local-corpus)
- For a new admission path, prove the bound under concurrent writes, duplicate
  retries, and restart. For a new storage layout, identify a reproduced
  operational problem and prove exact recovery through ordinary reads before
  adopting it. [Storage and retrieval decisions](docs/storage-and-retrieval.md)

## Improve the first integration

- 0.3.0 ships `fidelis demo` for isolated first use and `fidelis doctor` for
  checking the configured service, package, and model. Reproduce each reported
  integration failure from a clean environment and verify the fix through the
  affected client. [Getting started](README.md#try-it-with-one-note)
- Stage Windows foreground support when a reproduced Windows-only workflow
  warrants it. Require writer exclusion, crash recovery, clean shutdown, and
  live Ollama and MCP before qualifying a native installer.
  [Windows feasibility run](https://github.com/hermes-labs-ai/fidelis/actions/runs/49375693525)
- Qualify an alternate provider when a reproducible deployment benefit
  warrants it. Verify immutable model identity, strict overflow handling, and
  exact evidence after index transition. Repeat retrieval and resource
  comparisons against the current Ollama runtime.
  [Provider comparison](https://github.com/hermes-labs-ai/fidelis/actions/runs/49374528528)

## Measure retrieval and grounded answer quality

- Use the shipped embedding-window probe and Vault replay when changing
  passage coverage, evidence offsets, or ranking budgets.
  [Embedding probe #104](https://github.com/hermes-labs-ai/fidelis/pull/104) ·
  [Vault replay #105](https://github.com/hermes-labs-ai/fidelis/pull/105)
- Replay the fixed-reader synthetic cases through the default MCP path when
  changing recall. Keep per-case evidence support, corrections, historical
  answers, justified abstention, and misses. [Issue #61](https://github.com/hermes-labs-ai/fidelis/issues/61)
- Complete the frozen 500-question matched LongMemEval-S run pinned to 0.3.0rc2
  and verify every committed retrieval, reader, and judge row. Report tested
  package and model identities, denominators, fidelity, grounded accuracy,
  failures, elapsed time, and resource use. Compare identical cohorts and
  evidence allowances.
  Retain unfavorable results and include the published-corpus timestamp
  sensitivity. Require complete, failure-free paired inputs before reporting
  comparative inference. [Runner #106](https://github.com/hermes-labs-ai/fidelis/pull/106) ·
  [Adapter comparisons #107](https://github.com/hermes-labs-ai/fidelis/pull/107) ·
  [Reproduction](bench/frozen_lme/README.md)
- Run future stable-package comparisons under a new frozen manifest, with a
  separate paired replay for declared source identity. Check distinct source
  IDs for equal text and verify exact evidence before interpreting any score
  change.
