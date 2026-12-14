# Optional LongMemEval-S memory adapters

The [frozen runner](README.md) also supports locally staged Mem0 OSS and
Hindsight OSS. Use `matched-raw` to supply the same 2,400-character role-
preserving transcript chunks to the native retrievers. Use `native-extraction`
in a separate manifest to measure each system's own ingestion pipeline.
Mem0 extracts facts and records invalid extraction output separately from a
valid empty extraction. Its receipt records deduplication by input session.
It also records exact repeated extractions that lack native source
attribution in the returned record. The reader and provenance scores use the
source metadata actually returned by Mem0. Hindsight consolidates observations and requests
them alongside world and experience facts in native mode. These choices
change the representation, model calls, and resource demands.

The cleaned LongMemEval-S split has informed prior Fidelis work. Treat it as a
public regression workload. The local judge applies upstream rubrics. Compare
scores within the frozen protocol and retain the effort needed to retrieve and
read each history. The branch contains no benchmark results.

## Prepare the optional runtimes

Use Python 3.12 and the same locally pinned Ollama models as the [primary
setup](README.md). Stage dependencies before running. Runtime adapters use
disposable stores and loopback Ollama. Hindsight and its PostgreSQL instance
use private Unix sockets in an owner-only directory. Freeze exercises each
configured arm with a synthetic note and requires the expected evidence and
source ID before writing the manifest.
Hindsight 1.3.2 packages its token vocabularies in `toktok-rs`. The child
checks the bundled encodings on startup and uses LiteLLM's local cost map.

Mem0 `2.2.1` runs inside the runner environment. These commands install and stage
the optional raw and native Mem0 profiles. Use an existing dedicated local
path for `setup`.

```sh
uv venv --python 3.12 "$setup/runner"
uv pip install --python "$setup/runner/bin/python" \
    'tokenizers==0.22.2' 'numpy==2.5.5' 'mem0ai==2.2.1' 'ollama==0.6.1' \
    'qdrant-client==1.20.1' 'fastembed==0.8.0' 'spacy==3.8.14' \
    'https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl'
ORT_DISABLE_TELEMETRY=1 "$setup/runner/bin/python" -c 'from fastembed import SparseTextEmbedding; import sys; model = SparseTextEmbedding(model_name="Qdrant/bm25", cache_dir=sys.argv[1]); assert list(model.embed(["cache readiness"]))' "$setup/bm25"
```

The adapter verifies that `models--Qdrant--bm25/refs/main` selects revision
`22b8d2af71a76161e18dd432d2cee0eefa66e412`. The frozen manifest pins the
staged English BM25 files and Mem0's runtime packages. Stage public
dependencies before the timed run and run under a local-only network policy.
[Mem0 OSS release](https://github.com/mem0ai/mem0/releases/tag/v2.2.1)

Hindsight `1.3.2` uses its own Python environment and a scratch PostgreSQL 18.7
with pgvector. Point `postgres_bin` at a prepared executable directory with
`initdb`, `postgres` and `psql`. The reference macOS arm64 environment uses
`pg0-embedded==0.18.1` and its bundled PostgreSQL. A platform with a different
PostgreSQL distribution has a different runtime condition. Stage the FlashRank
checkpoint and verify the SHA-256 of `flashrank-MiniLM-L-12-v2_Q.onnx` is
`d3dd7b09fcf06b0c070081d6819b5effbb40b667bcad78b2d7543400271141d1`.
[Hindsight release](https://github.com/vectorize-io/hindsight/releases/tag/v1.3.2)

```sh
uv venv --python 3.12 "$setup/hindsight"
uv pip install --python "$setup/hindsight/bin/python" \
    'hindsight-api-slim[embedded-db]==1.3.2' 'pg0-embedded==0.18.1' 'flashrank==0.2.10'
ORT_DISABLE_TELEMETRY=1 "$setup/hindsight/bin/python" -c 'from flashrank import Ranker; import sys; Ranker(model_name="ms-marco-MiniLM-L-12-v2", cache_dir=sys.argv[1])' "$setup/flashrank"
```

The macOS arm64 bundled `postgres` executable has SHA-256
`1738688a5b24a7c20e49af3a9136f8cb37b771ca3b19edccac559cdcfaba0fb0`.
Point `postgres_bin` at the prepared binary directory. The harness creates its
own disposable PostgreSQL data directory per measured history.
Use an existing short scratch path for its socket directory, such as `$scratch`.
On macOS the full socket path, including the generated directory and filename,
must fit within 103 bytes.

Generate each configuration with `bench.frozen_lme.configure`. `candidate_src`
and `prior_src` are source directories containing `fidelis/` and may come from
immutable snapshots. The configure command binds their actual Python source
hashes and reads the version independently from each source tree.
`fidelis_python` names the same dedicated Python interpreter for both
Fidelis sources. Use `--fidelis-version` or `--prior-fidelis-version` to
pin a version explicitly if the source defines it dynamically.

```sh
"$setup/runner/bin/python" -m bench.frozen_lme.configure matched-raw \
    --candidate-source "$candidate_src" --fidelis-python "$fidelis_python" \
    --mem0-bm25-cache "$setup/bm25" --hindsight-python "$setup/hindsight/bin/python" \
    --hindsight-reranker-cache "$setup/flashrank" --hindsight-postgres-bin "$postgres_bin" \
    --hindsight-socket-root "$scratch" \
    --output "$raw_config"
"$setup/runner/bin/python" -m bench.frozen_lme.configure whole-session \
    --candidate-source "$candidate_src" --prior-source "$prior_src" \
    --fidelis-python "$fidelis_python" --output "$whole_config"
```

The `matched-span-sensitivity` profile uses the hardened source twice with
packing as the only changed setting. `native-extraction` uses the OSS runtime
arguments from `matched-raw`. The manifest combines selected profile paths,
model settings, source hashes and runner package versions. It records the
Hindsight Python environment, FlashRank files and PostgreSQL binaries.
Missing staged assets or a changed identity stop a run before indexing.
Save the resolved runtime dependency locks alongside the manifest.

The retrieval receipt separates confirmed Hindsight sessions from any failed
retain or consolidation. Retain usage counts come from its own response.
Missing token counts appear as null. Consolidation work is reflected in
indexing time. The timed process includes database startup and teardown.

## Declared source sensitivity

`matched-source-sensitivity` compares two Fidelis stores using the same
candidate, chunks, embedding model, reader, and judge. Its primary arm
declares an opaque benchmark session ID as the top-level `source` on each
implicit-ID `/store` request. It reads the record back through `/get` and
verifies the ID, source, and original text before counting the write. The
paired control sends the same texts through `/store` in text-only mode.

```sh
"$setup/runner/bin/python" -m bench.frozen_lme.configure matched-source-sensitivity \
    --candidate-source "$candidate_src" --fidelis-python "$fidelis_python" \
    --output "$source_config"
```

Freeze this profile separately. It requires a candidate that can retain two
identical texts from different declared sources with distinct canonical IDs.
Preflight rejects older runtimes that collapse the records, drop their
sources, or lack `/get`. The default `matched-raw` profile uses text-only
writes. Replay any previous frozen run using the evaluation revision in its
manifest.

The retrieval ledger records each returned record ID beside its verified
source ID. Equal text contributes source coverage for each independently
verified record returned by the query. The audit counts source readback time
inside indexing time and reports it separately as `source_readback`. This
profile measures sensitivity to caller-supplied source identity within Fidelis.

## Run the frozen protocol

```sh
"$setup/runner/bin/python" -m bench.frozen_lme.run plan --data "$data" --cohort pilot
"$setup/runner/bin/python" -m bench.frozen_lme.run freeze --data "$data" --config "$config" --lock "$lock" --scratch "$scratch"
for stage in retrieve read judge; do
    "$setup/runner/bin/python" -m bench.frozen_lme.run run --data "$data" --lock "$lock" --cohort pilot \
        --stage "$stage" --scratch "$scratch" --output "$output"
done
"$setup/runner/bin/python" -m bench.frozen_lme.run report --data "$data" --lock "$lock" --cohort pilot \
    --output "$output"
```

Run `--cohort full` against the same manifest and journal to add the remaining
486 questions. Use a repeated `--system` only to schedule already frozen arms.
The JSONL journal contains public benchmark excerpts and raw answers. Keep it
in the designated local output directory. Add `--corpus strict-as-of` only for
the predeclared temporal sensitivity.
