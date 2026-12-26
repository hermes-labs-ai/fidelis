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
- The completed 500-question LongMemEval-S run tested 0.3.0rc2 with a Qwen3.5
  9B reader, a GPT-OSS 20B judge, and a common evidence allowance. Fidelis
  answered 230 correctly, with 199 citing a visible complete marked turn.
  The corresponding counts were 234 and 198 for Mem0 raw (2.2.1), 242 and
  210 for Hindsight raw (API slim 1.3.2), and 242 and 208 for the built-in
  BM25 baseline. The dense baseline reached 218 and 187. Each count uses
  500 questions per arm. The same question received no credit after an
  incomplete judgment in all five retrieval arms. The dense baseline also
  had one indexing failure. Search p95 was 41 ms for Fidelis, 74 ms for
  Mem0, 10.56 s for Hindsight, 1.53 ms for BM25, and 17 ms for dense
  search. The run withheld paired statistical inference because of these
  failures. Compare identical cohorts and evidence allowances, check
  timestamp sensitivity, and require complete, failure-free paired inputs
  before reporting statistical comparisons. Preserve unfavorable results,
  package and model identities, denominators, failures, timing, and resource
  use.
  [Runner #106](https://github.com/hermes-labs-ai/fidelis/pull/106) ·
  [Adapter comparisons #107](https://github.com/hermes-labs-ai/fidelis/pull/107) ·
  [Reproduction](bench/frozen_lme/README.md) ·
  [Judge replay #136](https://github.com/hermes-labs-ai/fidelis/pull/136)
- The published 0.3.0 pilot verified 4,225 declared-source records, including
  11 cases of identical text from distinct sources. Both stable write modes
  answered 8 of 14 questions correctly. On a separate set of 43 selected
  disagreements, thorough search recovered three complete marked turns that
  fast search missed and lost five that fast found. Keep fast search as the
  default. Qualify ranking changes on fresh, representative cases with the
  same result and evidence budgets. Require more correct, source-supported
  answers while preserving exact evidence, correction behavior, and
  justified abstention. Use a new frozen manifest for a full stable-package
  comparison and verify declared-source behavior in a separate paired replay
  before attributing any score change to source identity.
