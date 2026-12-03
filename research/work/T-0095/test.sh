#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
scratch=$(mktemp -d /home/yu/workspace/llm-opt-runs/tmp/T-0095.XXXXXXXX)
trap '/usr/bin/python3 -c "import shutil, sys; shutil.rmtree(sys.argv[1])" "$scratch"' EXIT
export TMPDIR="$scratch" TORCHINDUCTOR_CACHE_DIR="$scratch/inductor"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR"
export CUDA_VISIBLE_DEVICES= PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 H06_PYTHON=/home/yu/workspace/llm-opt/.venv/bin/python
unset PYTEST_ADDOPTS PYTEST_PLUGINS
core=$("$H06_PYTHON" -c 'import os; print(min(os.sched_getaffinity(0)))')
taskset -c "$core" bash research/work/h06-rebuild/test.sh
taskset -c "$core" "$H06_PYTHON" -B -m pytest -q -p no:cacheprovider --basetemp "$scratch/design" research/work/T-0095/test_design.py
