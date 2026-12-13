#!/bin/sh
set -eu

if [ "$#" -ne 3 ]; then
  echo 'Usage: run.sh scratch-parent candidate-tree expected-source-digest' >&2
  exit 2
fi
scratch_parent=$(cd -- "$1" && pwd -P)
candidate_tree=$(cd -- "$2" && pwd -P)
expected_digest=$3
kit_dir=$(cd -- "$(dirname -- "$0")" && pwd -P)
probe_dir=$(cd -- "$kit_dir/.." && pwd -P)
test -f "$probe_dir/probe.py"

fixture_root=$(mktemp -d "$scratch_parent/fidelis-followup.XXXXXX")
trap 'rm -rf -- "$fixture_root"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
mkdir -p "$fixture_root/source" "$fixture_root/data/home"
unset PYTHONPATH

HOME="$fixture_root/data/home" \
MEM0_TELEMETRY=false \
ANONYMIZED_TELEMETRY=false \
OTEL_SDK_DISABLED=true \
FIDELIS_RETRIEVAL_TELEMETRY=0 \
COGITO_TEMPORAL_V1=1 \
FIDELIS_QUEUE_DIR="$fixture_root/data/queue" \
MEM0_DIR="$fixture_root/data/mem0" \
NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost \
"${PYTHON:-python3}" -I -S -B "$kit_dir/replay.py" \
  "$candidate_tree" "$fixture_root/source" "$fixture_root/data" "$expected_digest"
