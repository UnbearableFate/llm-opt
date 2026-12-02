#!/usr/bin/env bash
set -eu
output=${1:?supply an unused directory beneath the attempt directory}
parent=/home/yu/workspace/llm-opt-runs/tmp
mkdir -p "$parent"
export TMPDIR
TMPDIR=$(mktemp -d "$parent/T-0068-run.XXXXXXXX")
trap 'rm -rf -- "$TMPDIR"' EXIT
export TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src
mkdir -p "$TORCHINDUCTOR_CACHE_DIR"
timeout 900 /home/yu/workspace/llm-opt/.venv/bin/python -B -m physopt.experiments.n1_valley.dev_resolution "$output"
