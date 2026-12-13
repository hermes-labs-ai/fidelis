# Frozen LongMemEval-S runner

The benchmark uses the official cleaned 500-question public release with a
verified checksum, isolated per-question stores, full published histories and
a 14-question balanced pilot that resumes into the full cohort. Earlier
[Fidelis research](../BENCHMARK_INTEGRITY_AUDIT.md#5-hardset-routing--flag-disclose-not-block)
used this public split for development, so treat it as a regression set. The
local reader is pinned Qwen3.5 9B and the judge applies upstream rubrics with
pinned GPT-OSS 20B. Compare scores only within the frozen protocol. Fetch the
[MIT-licensed data](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned)
separately. The upstream rubric license and attribution are in [judge.py](judge.py).

Install `tokenizers==0.22.2` in the runner environment and prepare the pinned
models in local Ollama. Keep two Fidelis source trees, each consisting of a
`src/fidelis` package, and use one dedicated Python interpreter with Fidelis
runtime dependencies for both arms. Generate a configuration with these
commands. Supply absolute paths to the two `src` directories and interpreter.

```sh
python - "$candidate_src" "$prior_src" "$fidelis_python" > "$config" <<'PY'
import json
from pathlib import Path
import sys
from bench.frozen_lme.baselines import NOMIC_DIGEST
from bench.frozen_lme.fidelis_adapter import source_tree_sha256

systems = {}
for name, source in zip(('candidate', 'prior'), sys.argv[1:3], strict=True):
    systems[name] = {'adapter': 'fidelis', 'provenance': 'partial', 'config': {
        'python': sys.argv[3], 'source': source, 'version': '0.3.0rc1',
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
with `--cohort full`. The summary keeps error rows in the QA denominator and
withholds paired inference if an arm in the comparison family had errors.
It also reports source-aware retrieval, abstention and timings. The published corpus includes
same-day timestamp inversions. `--corpus strict-as-of` measures the cutoff
sensitivity separately with the same settings. The `scale` command measures
pooled-index throughput under a declared transcript count and no QA scoring.

See [optional memory adapters](EXTERNAL.md) for staging Mem0 and Hindsight and
generating a matched raw or native-extraction configuration.
