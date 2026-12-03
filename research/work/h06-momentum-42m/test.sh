#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
project_python=${PHYSOPT_PYTHON:-/home/yu/workspace/llm-opt/.venv/bin/python}
export CUDA_VISIBLE_DEVICES= PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
unset PYTEST_ADDOPTS PYTEST_PLUGINS
core=$("$project_python" -B -c 'import os; print(min(os.sched_getaffinity(0)))')
exec taskset -c "$core" "$project_python" -B -m pytest -q -p no:cacheprovider tests/h06_momentum_42m
