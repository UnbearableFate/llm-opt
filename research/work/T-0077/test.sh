#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
project_python=${H07_A_PYTHON:-/home/yu/workspace/llm-opt/.venv/bin/python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES= PYTHONPATH=src PYTEST_ADDOPTS=
mkdir -p /home/yu/workspace/llm-opt-runs/tmp
scratch=$(mktemp -d /home/yu/workspace/llm-opt-runs/tmp/T-0077.XXXXXXXX)
trap 'rm -rf -- "$scratch"' EXIT
export TMPDIR="$scratch" TORCHINDUCTOR_CACHE_DIR="$scratch/inductor"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR"
core=$("$project_python" -B -c 'import os; print(min(os.sched_getaffinity(0)))')
export H07_A_FIXTURE_REPORT="$scratch/fixture.json"
timeout 300 /usr/bin/time -f 'fixture user=%U sys=%S wall=%e peak_rss_kib=%M' taskset -c "$core" \
    "$project_python" -B -m physopt.experiments.h07_a fixture --output "$H07_A_FIXTURE_REPORT"
timeout 300 /usr/bin/time -f 'tests user=%U sys=%S wall=%e peak_rss_kib=%M' taskset -c "$core" \
    "$project_python" -B -m pytest -q -p no:cacheprovider tests/h07_a
