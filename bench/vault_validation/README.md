# Independent Vault Memory validation

Vault Memory [PR #30](https://github.com/roborick/hermes-vault-memory/pull/30) adds a synthetic storage and embedding-window probe for Fidelis 0.2.0. Its exact head is **8a1a2d03ef6beeb5db0ef201dfba783efcec7a5f**. The independent [PR #20 review](https://github.com/roborick/hermes-vault-memory/pull/20#pullrequestreview-6314726416) requested proof that the store path uses embeddings only and disclosure of the embedding window for any scored arm.

| Check | Inputs | Evidence |
|---|---|---|
| Released probe | 0.2.0 and two pairs of synthetic embedding inputs | Synchronous write, exact HTTP round trip, one embedding and vector insert, zero Mem0 extraction and generation, observed tail sensitivity |
| Released and candidate dry runs | 10 synthetic episodes and eight questions | Complete ingest, answers and stub grades, with a known ID absent in the no-memory control |
| Candidate tail probe | Two synthetic records with a common prefix longer than 33,000 characters | Exact records via /get, correct top-1 results via /query and exact matched spans beyond the reader cap |
| Owner's original bake-off | Owner-held 375 episodes and 42 frozen questions | Exact inputs and complete per-question answer and grade coverage |
| Public Round 6 LongMemEval-S | Official cleaned split and Round 6 result files | All 500 question IDs, canonical session context, recall over 470 answerable questions and 500 valid labels when QA is selected |

Run the kit from the root of the Fidelis checkout containing it. Keep run directories and upstream logs on the machine authorized to read the inputs. The upstream runner logs answer excerpts. The read-only validator emits aggregate receipts without question IDs, text or private corpus fingerprints.

## Prepare the released 0.2.0 probe

Set `SCRATCH_DIR` to an absolute local scratch path. Use an existing loopback Ollama instance with `nomic-embed-text:latest` installed. Pre-stage the pinned checkout, model and dependencies for a run without internet access.

~~~sh
RUN_ROOT=$(mktemp -d "$SCRATCH_DIR/vault-fidelis.XXXXXX")
chmod 700 "$RUN_ROOT"
mkdir "$RUN_ROOT/tmp"
VAULT="$RUN_ROOT/upstream"
VAULT_HEAD=8a1a2d03ef6beeb5db0ef201dfba783efcec7a5f
git clone --no-checkout https://github.com/roborick/hermes-vault-memory.git "$VAULT"
git -C "$VAULT" fetch origin refs/pull/30/head
git -C "$VAULT" switch --detach "$VAULT_HEAD"
test "$(git -C "$VAULT" rev-parse HEAD)" = "$VAULT_HEAD"

python3 -m venv "$RUN_ROOT/release"
RELEASE_PY="$RUN_ROOT/release/bin/python"
"$RELEASE_PY" -m pip install \
  'fidelis-memory==0.2.0' 'mem0ai==2.2.1' 'ollama==0.6.5'

(
  cd "$VAULT"
  TMPDIR="$RUN_ROOT/tmp" "$RELEASE_PY" -m bakeoff.check_fidelis
) > "$RUN_ROOT/released-probe.log"
"$RELEASE_PY" -m bench.vault_validation.validate probe "$RUN_ROOT/released-probe.log"
~~~

Record Ollama version, model tag and digest, dimensions and the two suffix controls. In the original run, changing the suffix changed the short embeddings and left the long embeddings equal at 2,048 reported tokens. The probe hooks observe the synchronous /store path. [Pinned probe source](https://github.com/roborick/hermes-vault-memory/blob/8a1a2d03ef6beeb5db0ef201dfba783efcec7a5f/bakeoff/check_fidelis.py)

## Run the synthetic adapter checks

Start a separate server for each arm, with a new service directory and an unused numeric loopback port. In a dedicated terminal, set `FIDELIS_SERVER` to `$RUN_ROOT/release/bin/fidelis-server` for 0.2.0, or the executable installed from the exact candidate artifact for the candidate. Retain the candidate Git commit and artifact hash with its receipt.

~~~sh
SERVICE=$(mktemp -d "$RUN_ROOT/service.XXXXXX")
mkdir "$SERVICE/home"
cat > "$SERVICE/fidelis.json" <<EOF
{"store_path":"$SERVICE/store","ollama_url":"http://127.0.0.1:11434","embed_model":"nomic-embed-text"}
EOF
env -i PATH="$PATH" HOME="$SERVICE/home" \
  MEM0_DIR="$SERVICE/mem0" FIDELIS_QUEUE_DIR="$SERVICE/queue" \
  MEM0_TELEMETRY=False ANONYMIZED_TELEMETRY=False \
  FIDELIS_RETRIEVAL_TELEMETRY=0 NO_PROXY=127.0.0.1 \
  "$FIDELIS_SERVER" --config "$SERVICE/fidelis.json" --port "$PORT"
~~~

In the harness terminal set `ARM=fidelis` for the release or `ARM=fidelis-candidate` for the candidate. Set `URL` to the matching loopback endpoint. Use a fresh run directory for each arm.

~~~sh
export BAKEOFF_DIR
BAKEOFF_DIR=$(mktemp -d "$RUN_ROOT/sample.XXXXXX")
export BAKEOFF_DRY_RUN=1
(
  cd "$VAULT"
  "$RELEASE_PY" -m bakeoff.build_corpus --sample
  "$RELEASE_PY" -m bakeoff.run_baselines ask nomem
)
~~~

For 0.2.0 use the unmodified upstream adapter.

~~~sh
(
  cd "$VAULT"
  "$RELEASE_PY" -m bakeoff.adapters.fidelis ingest "$ARM" --url "$URL" &&
    "$RELEASE_PY" -m bakeoff.adapters.fidelis ask "$ARM" --url "$URL"
)
VERSION=0.2.0
~~~

For a candidate, set `VERSION` to its exact /health version. The bridge verifies the clean upstream pin, configures the expected server version and waits up to 20 seconds for an explicitly pending candidate health refresh. Queued writes and settled degradation fail the check. It uses the pinned adapter's store, query, corpus checks, output schema and reader conditions. The adapter stores one verbatim record per episode and passes up to eight ranked full records to the shared reader with a 33,000-character cap.

~~~sh
for phase in ingest ask; do
  "$RELEASE_PY" -m bench.vault_validation.candidate "$phase" \
    --harness "$VAULT" --candidate-version "$VERSION" --url "$URL" --arm "$ARM" || break
done
~~~

Finish either dry run with the pinned stub judge and verify full coverage. Stop the dedicated server after collecting the receipt.

~~~sh
(
  cd "$VAULT"
  "$RELEASE_PY" -m bakeoff.judge "$ARM"
)
"$RELEASE_PY" -m bench.vault_validation.validate sample "$BAKEOFF_DIR" \
  --arm "$ARM" --expected-version "$VERSION"
~~~

Run the **candidate tail probe** on another candidate server with its own empty store, new `BAKEOFF_DIR` and dedicated `URL`. This probe runs over HTTP without a reader or judge. Stop its server when it finishes.

~~~sh
"$RELEASE_PY" -m bench.vault_validation.candidate tail-probe \
  --harness "$VAULT" --candidate-version "$VERSION" --url "$URL"
~~~

The tail probe checks whether long evidence can affect ranking and reach the caller via its exact matched span. The unchanged reader cap can still cut off the supporting tail in a correctly retrieved full record. Score a span-aware reader as a separate arm with the same reader prompt, budget and judge. Keep synthetic plumbing and tail receipts separate from QA results.

## Run the owner's original frozen corpus

The owner retains the 375 episodes and full 42 frozen questions. The [public question example](https://github.com/roborick/hermes-vault-memory/blob/3061e42b9c0da80e50cc51f79a778172d4ca70fc/report/questions_scrubbed.json) has placeholder names, identifiers and values.

Use the owner's original `episodes.jsonl` and `questions_frozen.json` in a fresh private `BAKEOFF_DIR/corpus`. Record the original, pre-run SHA-256 receipts for both files. The published corpus hash begins `17fe023c`. Unset `BAKEOFF_DRY_RUN`, configure the owner's authorized reader and judge, then run the same ingest, ask and grading sequence. Redirect the upstream output to local logs. For a scored comparison use fresh service state, same-run controls and the [Round 6 matched-budget conditions](https://github.com/roborick/hermes-vault-memory/blob/3061e42b9c0da80e50cc51f79a778172d4ca70fc/report/ROUND6.md#item-1-equal-context-budget).

~~~sh
"$RELEASE_PY" -m bench.vault_validation.validate owner "$BAKEOFF_DIR" \
  --arm "$ARM" --expected-version "$VERSION" \
  --corpus-sha256 "$OWNER_EPISODES_SHA256" \
  --questions-sha256 "$OWNER_QUESTIONS_SHA256"
~~~

The verifier checks both input hashes, writes covering every episode, all 42 answers and one real grade bound to each answer. Use the pinned upstream bake-off analyzer for the score. It uses full and half credit across 37 answerable questions, reports the five abstentions separately and applies any recorded hand overrides. The verifier reports raw label counts and coverage. Attach reader and judge versions, candidate identity, embedding settings, retrieval depth, reader budget and override or retry receipts to the aggregate result. The pinned adapter checks the final live record count after ingestion and rechecks it at ask. Runtime provenance comes from the recorded commands and run metadata.

~~~sh
(
  cd "$VAULT"
  "$RELEASE_PY" -m bakeoff.analyze
) > "$BAKEOFF_DIR/owner-analysis.log"
~~~

## Validate public LongMemEval-S results

Use the [official cleaned dataset](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/blob/main/longmemeval_s_cleaned.json) and [pinned Round 6 runner](https://github.com/roborick/hermes-vault-memory/blob/3061e42b9c0da80e50cc51f79a778172d4ca70fc/bakeoff/round6/lme_run.py). Stage the file at `$R6/lme/data/longmemeval_s_cleaned.json` and the [official evaluator](https://github.com/xiaowu0162/LongMemEval/blob/9e0b455f4ef0e2ab8f2e582289761153549043fc/src/evaluation/evaluate_qa.py) at `$R6/lme/src/LongMemEval`. Use the owner's authorized reader and judge. Round 6 used a Haiku 5.5 reader and `gpt-6.1-sol` with the official judge prompts.

The upstream runner has a Vault arm. A Fidelis arm under the same public protocol requires a ranking hook with a fresh store per question, one verbatim record per haystack session, a parent-to-session ID map and enough depth for recall at 10. Pass rank order to the same formatter. It cuts session bodies to 33,000 characters, sorts the selected bodies by date and uses neutral numbered headers. The generic bridge above runs the owner corpus protocol.

Create new QA grades through the judge wrapper. It uses the pinned upstream judge and refuses an existing verdict file. It verifies that the context and hypotheses did not change while grading and binds the verdict file to their hashes. Stage the pinned `$VAULT/bakeoff/round6/gpt_judge.py` at `$R6/scripts/gpt_judge.py` first. The owner's approved GPT judge route is required for this command.

~~~sh
unset BAKEOFF_DRY_RUN
"$RELEASE_PY" -m bench.vault_validation.judge_lme "$R6/lme" --harness "$VAULT" --arm "$ARM"
~~~

Verify the runner's `$R6/lme/ctx/ARM.jsonl` and, for QA, `results/ARM_hyp.jsonl` and `results/ARM_eval.jsonl`. The validator requires all 500 IDs in each selected stage, rejects duplicate or off-haystack ranks and recomputes the canonical context. QA checks the judge binding, question type, judge model and unambiguous yes/no labels. Historical raw verdict files without an input binding can still accompany retrieval validation. Use the same check for the canonical Vault arm. The custom session_search JSON has its own renderer.

~~~sh
"$RELEASE_PY" -m bench.vault_validation.validate lme "$R6/lme" \
  --dataset "$R6/lme/data/longmemeval_s_cleaned.json" --arm "$ARM"
~~~

Use `--retrieval-only` to verify a complete ranking run without QA files. It computes recall-any and recall-all at 1, 5 and 10 over the 470 non-abstentions. A different QA judge requires a separate result label and a common comparator. The context check follows the MIT-licensed Vault runner by roborick.

Run the offline tests with `python -m pytest tests/test_vault_validation_kit.py`. They use synthetic artifacts and a stand-in HTTP contract.
