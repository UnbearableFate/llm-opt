#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."

scratch_root=/home/yu/workspace/llm-opt-runs/tmp
mkdir -p "$scratch_root"
scratch=$(mktemp -d "$scratch_root/T-0086.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
export TMPDIR="$scratch" TORCHINDUCTOR_CACHE_DIR="$scratch/inductor"
export UV_CACHE_DIR="$scratch/uv" UV_PROJECT_ENVIRONMENT=/home/yu/workspace/llm-opt/.venv
mkdir -p "$TORCHINDUCTOR_CACHE_DIR"
export PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
unset PYTEST_ADDOPTS PYTEST_PLUGINS

python="$UV_PROJECT_ENVIRONMENT/bin/python"
core=$("$python" -B -c 'import os; print(min(os.sched_getaffinity(0)))')
taskset -c "$core" uv sync --locked --offline --check --no-install-project --inexact
taskset -c "$core" "$python" -B "$@"
