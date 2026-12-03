#!/usr/bin/env bash
set -eu
parent=/home/yu/workspace/llm-opt-runs/tmp
mkdir -p "$parent"
export TMPDIR
TMPDIR=$(mktemp -d "$parent/T-0072-test.XXXXXXXX")
trap 'rm -rf -- "$TMPDIR"' EXIT
export TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src PYTEST_ADDOPTS= CUDA_VISIBLE_DEVICES=
mkdir -p "$TORCHINDUCTOR_CACHE_DIR"
project_python=/home/yu/workspace/llm-opt/.venv/bin/python
core=$("$project_python" -B -c 'import os; print(min(os.sched_getaffinity(0)))')
timeout 600 /usr/bin/time -f 'wall=%e peak_rss_KiB=%M' taskset -c "$core" "$project_python" -B -m pytest -q -ra -p no:cacheprovider tests/n1_valley research/work/T-0072/test_design.py
