#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
scratch_root=/home/yu/workspace/llm-opt-runs/tmp
mkdir -p "$scratch_root"
scratch=$(mktemp -d "$scratch_root/E-0032.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
export TMPDIR="$scratch" TORCHINDUCTOR_CACHE_DIR="$scratch/inductor"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src
python=/home/yu/workspace/llm-opt/.venv/bin/python
core=$("$python" -B -c 'import os; print(min(os.sched_getaffinity(0)))')
/usr/bin/time -v timeout --foreground --signal=KILL 1800 \
    taskset -c "$core" "$python" -B research/work/T-0081/run.py "${1:?new absolute run directory required}"
