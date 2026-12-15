# Frozen LongMemEval-S runner

The benchmark uses the official cleaned 500-question public release with a
verified checksum, isolated per-question stores, full published histories and
a 14-question balanced pilot that resumes into the full cohort. Earlier
[Fidelis research](../BENCHMARK_INTEGRITY_AUDIT.md#5-hardset-routing--flag-disclose-not-block)
used this public split for development, so treat it as a regression set. The
local reader is pinned Qwen3.5 9B and the judge applies upstream rubrics with
pinned GPT-OSS 20B with a 512-token generation limit. Keep the judge
configuration from the manifest when reproducing an earlier run. Compare
scores within the frozen protocol. Fetch the
[MIT-licensed data](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned)
separately. The upstream rubric license and attribution are in [judge.py](judge.py).

Install `tokenizers==0.22.2` in the runner environment and prepare the pinned
models in local Ollama. Keep two Fidelis source trees, each consisting of a
`src/fidelis` package, and use one dedicated Python interpreter with Fidelis
runtime dependencies for both arms. Generate a configuration with these
commands. Supply absolute paths to the two `src` directories and interpreter.
Set each version to the value reported by its Fidelis package.

```sh
python - "$candidate_src" "$candidate_version" "$prior_src" "$prior_version" \
    "$fidelis_python" > "$config" <<'PY'
import json
from pathlib import Path
import sys
from bench.frozen_lme.baselines import NOMIC_DIGEST
from bench.frozen_lme.fidelis_adapter import source_tree_sha256

candidate, candidate_version, prior, prior_version, interpreter = sys.argv[1:]
systems = {}
for name, source, version in (('candidate', candidate, candidate_version),
                              ('prior', prior, prior_version)):
    systems[name] = {'adapter': 'fidelis', 'provenance': 'partial', 'config': {
        'python': interpreter, 'source': source, 'version': version,
        'source_sha256': source_tree_sha256(Path(source) / 'fidelis'),
        'model_digest': NOMIC_DIGEST,
    }}
print(json.dumps({'primary': 'candidate', 'comparators': ['prior'],
                  'systems': systems, 'reader': {}, 'judge': {}}, indent=2))
PY
python -m bench.frozen_lme.run freeze --data "$data" --config "$config" --lock "$lock" \
    --scratch "$scratch"
for stage in retrieve read judge; do
    python -m bench.frozen_lme.run run --data "$data" --lock "$lock" --stage "$stage" \
        --cohort pilot --output "$output" --scratch "$scratch"
done
```

Freeze verifies the reader and judge identities and exercises each configured
memory arm on a synthetic session. Reuse the same manifest and output directory
with `--cohort full`. Fidelis workers verify a temporary copy of the Python
source before importing it. Freeze records each Fidelis worker's Python
version and direct runtime dependency versions. If a run stops during a
checkpoint write, rerun the same command to resume from the last complete
entry.

The runner checks local model digests around reader and judge completions,
Fidelis writes and queries, and dense baseline embedding requests. The dense
baseline sends embeddings with truncation disabled. A context-length rejection
first splits the request batch to isolate the oversized text. It then embeds
successive subdivisions and takes a character-weighted mean before normalizing
the original chunk's vector. Ranking and evidence retain the original chunk and
its source. A different provider error remains an error for that question. A
change to this embedding policy needs a fresh manifest and measurement ledger.
[Ollama embedding API](https://docs.ollama.com/api/embed)

The summary keeps error rows in the QA denominator and withholds paired inference if an
arm in the comparison family had errors. Fidelis writes that remain queued
count as infrastructure errors.
It also reports source-aware retrieval, abstention and timings. The published corpus includes
same-day timestamp inversions. `--corpus strict-as-of` measures the cutoff
sensitivity separately with the same settings. The `scale` command measures
pooled-index throughput under a declared transcript count and no QA scoring.

See [optional memory adapters](EXTERNAL.md) for staging Mem0 and Hindsight and
generating a matched raw or native-extraction configuration.
