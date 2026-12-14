# Fidelis embedding-window reproduction

This synthetic probe follows up on [Hermes Vault Memory PR #30](https://github.com/roborick/hermes-vault-memory/pull/30). It serves Fidelis HTTP handlers on an ephemeral loopback port with a real Chroma store and sends embedding requests to the local Ollama server. It uses invented cabinet and valve records, including two 150,000-character texts whose identifying details occur at the end.

Run with Python 3.10 or newer, a local Ollama listener on `127.0.0.1:11434`, and the `nomic-embed-text` model already installed. Install the project with the `hybrid` extra in a dedicated virtual environment. The receipt used Ollama 0.40.22, the model digest recorded in `baseline.json`, and the dependency versions recorded there. Pass an existing scratch parent outside any application data directory.

```sh
PYTHON=/path/to/venv/bin/python bench/embedding_window/run.sh release /path/to/scratch
PYTHON=/path/to/venv/bin/python bench/embedding_window/run.sh base /path/to/scratch
```

The runner extracts the exact tagged `v0.2.0` or `af3c2fe5` baseline source from Git. It gives the child process a temporary home, directs Chroma, mem0 setup, and the Fidelis write queue to scratch, disables telemetry, then removes the temporary directory. Results are JSON on standard output. The Ollama model receives only fixture text.

`baseline.json` records the original observations. The 150,085-character record returned intact by ID, but its vector matched a long record with a different suffix. The short suffixes produced different embeddings. Both full inputs consumed 2,048 tokens with truncation enabled and received HTTP 400 with truncation disabled. The default and hybrid requests missed the long record under synthetic contention, while a deeper default request found it. Changing the suffix of the long query left baseline rankings identical. An older eligible record at dense rank 46 appeared when the as-of request increased the dense admission cap from 44 to 48. Hybrid recall missed that record as well.

These observations are specific to the recorded model and synthetic fixtures. The elapsed values are single local observations with model warm-up and service activity in the measurement. They do not establish corpus-level recall or production latency.

## Inspecting a candidate

Use a checkout with the passage indexing runtime. The runner snapshots its current `src` tree, then reports the Git revision and a SHA-256 digest of the Python source files used by the process.

```sh
PYTHON=/path/to/venv/bin/python bench/embedding_window/run.sh candidate /path/to/scratch
```

The candidate probe checks verbatim storage, reciprocal suffix retrieval, source span offsets, long query handling, and an as-of query with more recent distractors. It records measured embedding inputs and reported prompt tokens for the configured local client. The probe excludes the asynchronous health canary from those counts. It emits JSON and exits with a failing status if a required candidate check fails. The one-word crowd result is diagnostic because all 24 distractors contain the same query word. The full factual query adds a candidate control. It requires the long record first when it alone contains the fact and in the first two when a short record repeats it. Compare the baseline and candidate on the shared one-word query.

## Examining the vector and admission mechanisms

```sh
/path/to/venv/bin/python bench/embedding_window/measure_windows.py
```

The window diagnostic submits 55 distinct synthetic text inputs with Ollama truncation disabled. It compares each query vector with the available window vectors for two 150,000-character records. Six clues include exact and paraphrased middle and end facts. The estimated window counts preserve every span. The diagnostic deduplicates repeated inputs when calling the model.

| Window policy | Windows for record A | Smallest correct-record cosine margin |
| --- | ---: | ---: |
| Initial 4,000-character windows | 39 | 0.020 |
| 2,000-character sentence-aware windows | 83 | 0.069 |
| 1,024-character sentence-aware windows | 172 | 0.081 |
| Initial windows plus two short, isolated-line spans | 41 | 0.152 |

The 2,000-character diagnostic is closest in size to the 0.3.0rc2 runtime. The runtime starts with 2,048-character windows, 128 characters of overlap and paragraph, line or word boundaries. The table compares diagnostic window policies.

The 512- and 384-character policies sometimes selected a span that included only part of the middle fact. Exact query terms distinguished the fixture records. The three paraphrases had no matching lexical terms under the diagnostic tokenizer.

In a separate scratch observation on Chroma 1.5.9, 78 stored passage rows shared three distinct vectors. Exact cosine search ranked each suffix span first for its corresponding query. Chroma’s approximate query returned 77 rows even with a requested 150, omitting one winning span. An isolated index of the same vectors deduplicated within each parent returned all four rows and both winning spans. This result describes a concrete admission failure and recovery for the fixture.

## Synthetic candidate follow-up

The [follow-up replay](followup/README.md) includes exact and paraphrased
queries, the model and source identities, and the measured fixture receipt.
