#!/bin/sh
set -eu

usage() {
  echo 'Usage: run.sh base|release|candidate /path/to/scratch-parent' >&2
  exit 2
}

[ "$#" -eq 2 ] || usage
probe_mode=$1
scratch_parent=$(cd -- "$2" && pwd -P)
probe_dir=$(cd -- "$(dirname -- "$0")" && pwd -P)
repo_dir=$(git -C "$probe_dir" rev-parse --show-toplevel)

case "$probe_mode" in
  base) revision=af3c2fe5a068ed3635f68539fe1629c954146f83 ;;
  release) revision=df44890c548c113d158d1daf46425fc32af77cf3 ;;
  candidate) revision=$(git -C "$repo_dir" rev-parse HEAD) ;;
  *) usage ;;
esac

probe_scratch=$(mktemp -d "$scratch_parent/fidelis-embedding-window.XXXXXX")
trap 'rm -rf -- "$probe_scratch"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
mkdir -p "$probe_scratch/fixture/home"
probe_source="$probe_scratch/source"
mkdir "$probe_source"
if [ "$probe_mode" = candidate ]; then
  cp -R "$repo_dir/src" "$probe_source/src"
else
  git -C "$repo_dir" archive --format=tar --output="$probe_scratch/source.tar" "$revision" src
  tar -xf "$probe_scratch/source.tar" -C "$probe_source"
fi

HOME="$probe_scratch/fixture/home" \
PYTHONDONTWRITEBYTECODE=1 \
MEM0_TELEMETRY=false \
ANONYMIZED_TELEMETRY=false \
OTEL_SDK_DISABLED=true \
FIDELIS_RETRIEVAL_TELEMETRY=0 \
COGITO_TEMPORAL_V1=1 \
FIDELIS_QUEUE_DIR="$probe_scratch/fixture/queue" \
MEM0_DIR="$probe_scratch/fixture/mem0" \
NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost \
PYTHONPATH="$probe_source/src" \
"${PYTHON:-python3}" "$probe_dir/probe.py" "$probe_mode" "$probe_scratch/fixture" "$revision"
