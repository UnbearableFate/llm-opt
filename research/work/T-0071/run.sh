#!/usr/bin/env bash
set -eu
out=${1:?supply an unused directory under the attempt}
parent=/home/yu/workspace/llm-opt-runs/tmp
mkdir -p "$parent"
export TMPDIR
TMPDIR=$(mktemp -d "$parent/T-0071.XXXXXXXX")
trap 'rm -rf -- "$TMPDIR"' EXIT
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor" CUDA_VISIBLE_DEVICES=
mkdir -p "$TORCHINDUCTOR_CACHE_DIR"
project_python=/home/yu/workspace/llm-opt/.venv/bin/python
core=$("$project_python" -B -c 'import os; print(min(os.sched_getaffinity(0)))')
timeout 1800 taskset -c "$core" "$project_python" -B -m physopt.experiments.n1_valley.heldout_loss "$out"
