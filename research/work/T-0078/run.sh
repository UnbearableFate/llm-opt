#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
output=${1:?new absolute output JSON path in a durable attempt directory}
python=/home/yu/workspace/llm-opt/.venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES= PYTHONPATH=src
scratch=$(mktemp -d /home/yu/workspace/llm-opt-runs/tmp/T-0078-run.XXXXXXXX)
trap 'rm -rf -- "$scratch"' EXIT
export TMPDIR="$scratch" TORCHINDUCTOR_CACHE_DIR="$scratch/inductor"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR"
core=$("$python" -B -c 'import os; print(min(os.sched_getaffinity(0)))')
/usr/bin/time -v timeout 900 taskset -c "$core" "$python" -B -m physopt.experiments.h07_a run \
  --config research/work/T-0078/config.json --output "$output"
