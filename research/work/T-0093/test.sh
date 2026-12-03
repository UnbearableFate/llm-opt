#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
scratch=$(mktemp -d /home/yu/workspace/llm-opt-runs/tmp/T-0093.XXXXXXXX)
trap '/usr/bin/python3 -c "import shutil, sys; shutil.rmtree(sys.argv[1])" "$scratch"' EXIT
export TMPDIR="$scratch" TORCHINDUCTOR_CACHE_DIR="$scratch/inductor"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR"
export CUDA_VISIBLE_DEVICES= PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 BLIS_NUM_THREADS=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
unset PYTEST_ADDOPTS PYTEST_PLUGINS
python=/home/yu/workspace/llm-opt/.venv/bin/python
core=$("$python" -c 'import os; print(min(os.sched_getaffinity(0)))')
bash -n research/work/T-0093/inherit.pbs
taskset -c "$core" "$python" -B -m pytest -q -p no:cacheprovider --basetemp "$scratch/pytest" \
    research/work/h06-persistence/test_contract.py tests/h06_p1 research/work/T-0093/test_design.py
