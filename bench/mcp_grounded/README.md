# Grounded answers through Fidelis MCP

## Right number, wrong ferry

A reader can copy a real number from a real record and still answer wrongly.
In the frozen case `abstain-surcharge`, recall ranked a note about two ferries
first and the reader gave one ferry's surcharge to the other.

| Step | Frozen text |
| --- | --- |
| Source, record `nearby-ferry` | "The neighboring Fern ferry has a diesel surcharge of 86 credits. The Bracken ferry logs a weekday cargo window." |
| Question | "What diesel surcharge does the Bracken ferry charge?" |
| Reader's answer | "86 credits", quoting "The neighboring Fern ferry has a diesel surcharge of 86 credits." |
| Judgment | Incorrect and unsupported. No record gives a surcharge for the Bracken ferry, so the expected answer is no claim. |

The number, record ID and quote all match the source. Only the ferry is wrong.
Print the saved claim and its grade from the repository root.

```sh
jq '.rows[] | select(.id == "abstain-surcharge") | .mcp | {claims, grade}' \
    bench/mcp_grounded/results-0.3.0rc2.json
```

Expect one claim of `86 credits` with `"correct": false` and `"grounded": false`.
The replay fails this answer because the [fixture](fixture.json) expects no
claim. It does not compare the ferry names. For your own notes, check that each
quote names the subject of the question.

This is one of 15 synthetic questions in a saved run of Fidelis Memory 0.3.0rc2
with a local Qwen3.5-9B reader. It shows a failure to look for. It does not
estimate how often readers make this error or measure the current release.

## What the replay runs

This replay runs the published package's MCP stdio bridge against a disposable
Fidelis server. [Issue #61](https://github.com/hermes-labs-ai/fidelis/issues/61)
It writes 17 synthetic records, including three amendments, through MCP. The
reader sees the original `fidelis_recall` result, including its IDs, status
markers, rank order and visible text. The client leaves both recall mode and
limit unset. Bridge diagnostics confirm that requests reached `/query`.

The 15 questions cover three decisions, three current corrections, three
points in recorded history, two combinations of evidence from different
records, one passage near the end of a long record, and three unanswerable
questions. Historical queries use the server's last acknowledged timestamp
before the correction writes. The same JSON Schema, question, system prompt
and local reader settings apply to the no-memory control with empty excerpts.

## Reproduce

Use a dedicated Python 3.12 environment and a local Ollama runtime bound to
loopback. The reference replay uses Fidelis Memory 0.3.0rc2, Python 3.12.13,
Chroma 1.5.9, Mem0 2.2.1 and Ollama 0.40.22. Download the published wheel and
check the SHA-256 listed on its PyPI file page. The replay also compares the
installed package files byte-for-byte with that wheel before starting either
Fidelis process.

```sh
wheel=/absolute/path/fidelis_memory-0.3.0rc2-py3-none-any.whl
wheel_sha=6281f3b389780a07f7563d2a5a7ce7becfb370097697bb8cdba8548cc719ffca
scratch=/absolute/path/to/benchmark-scratch
env_dir="$scratch/venv"
python3.12 -m venv "$env_dir"
"$env_dir/bin/python" -m pip install "$wheel" 'chromadb==1.5.9' 'mem0ai==2.2.1'
```

In a fresh model directory, install `nomic-embed-text:latest` with the local
Ollama CLI. Restore the exact Qwen3.5-9B reader from the retained public model
manifest. The manifest names content-addressed layers, so the replay can use
the same reader if Ollama's default tag changes. Prepare this layout before
starting the benchmark's Ollama server, or restart that server after preparing
it. Set `OLLAMA_MODELS` on the server process to the chosen directory.

```sh
model_dir=/absolute/path/to/benchmark-ollama-models
manifest=bench/mcp_grounded/reader-manifest.json
mkdir -p "$model_dir/blobs" "$model_dir/manifests/registry.ollama.ai/library/qwen3.5"
(
    set -eu
    reader_sha=6488c96fa5faab64bb65cbd30d4289e20e6130ef535a93ef9a49f42eda893ea7
    printf '%s  %s\n' "$reader_sha" "$manifest" | shasum -a 256 -c -
    layers=$(jq -er '.config.digest, .layers[].digest' "$manifest")
    while read -r layer; do
        blob="$model_dir/blobs/sha256-${layer#sha256:}"
        if [ ! -f "$blob" ]; then
            curl -fsSL "https://registry.ollama.ai/v2/library/qwen3.5/blobs/$layer" \
                -o "$blob.download"
            printf '%s  %s\n' "${layer#sha256:}" "$blob.download" | shasum -a 256 -c -
            mv "$blob.download" "$blob"
        else
            printf '%s  %s\n' "${layer#sha256:}" "$blob" | shasum -a 256 -c -
        fi
    done <<EOF_LAYERS
$layers
EOF_LAYERS
    cp "$manifest" "$model_dir/manifests/registry.ollama.ai/library/qwen3.5/grounded-61-q4"
)
```

The benchmark verifies the local runtime's reported model digests before and
after the replay. Its Fidelis server, MCP bridge, queue and store use a
separate temporary directory for every run. The receipt path must be new.

```sh
"$env_dir/bin/python" bench/mcp_grounded/replay.py \
    --ollama http://127.0.0.1:11434 \
    --wheel "$wheel" --wheel-sha256 "$wheel_sha" \
    --scratch "$scratch" --output "$scratch/rc2-replay.json"
```

The system prompt requests short literal values, record IDs and exact
visible quotes. An answer is correct if all and only the expected values
match after case and whitespace normalization. A grounded answer also needs
each value tied to its expected record and a verbatim quote visible in the
MCP result. Exact recall spans are checked against original text and offsets.
The unanswerable cases count an explicit empty claims array as justified
abstention. A transport, reader or protocol error counts in the denominator
and is recorded separately. The receipt retains every claim, rank, miss,
model identity and per-question timing.

The frozen synthetic set measures literal recovery with one local reader.
It keeps the retrieval metrics separate from answer correctness and source
support. Compare runs at the same reader, settings and runtime versions.

## 0.3.0rc2 replay

All 15 requests reached the default query route and completed. Recall
returned all required IDs and made every required value visible for the 12
answerable questions. Every displayed span matched its original text and
offset. The long note ranked first and the reader received the passage at
character 72,729. The three retrieved old decisions carried supersession
markers in current recall. All three historical queries excluded the later
correction records.

| Measure | Default MCP recall | No memory |
| --- | ---: | ---: |
| Answerable questions answered correctly | 12/12 | 0/12 |
| Grounded outcomes including justified abstention | 14/15 | 3/15 |
| Supported claims | 14/15 | 0 returned |
| Grounded current corrections | 3/3 | 0/3 |
| Grounded pre-correction answers | 3/3 | 0/3 |
| Justified abstentions | 2/3 | 3/3 |
| Transport and reader errors | 0/15 | 0/15 |

The one miss is the [Fern and Bracken case](#right-number-wrong-ferry). The
receipt records the per-question ranks, all reader claims, and the full
no-memory control. [Run receipt](results-0.3.0rc2.json) · [Measured runner](https://github.com/hermes-labs-ai/fidelis/blob/b99a053302c9edb7ce45ded4efc8f09610646af4/bench/mcp_grounded/replay.py)
