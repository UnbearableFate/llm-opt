#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export CUDA_VISIBLE_DEVICES= PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
unset PYTEST_ADDOPTS PYTEST_PLUGINS
args=(-B -m pytest -q -p no:cacheprovider research/work/h06-persistence/test_contract.py tests/h06_p1)
if [[ -n "${H06_PYTHON:-}" ]]; then
    exec "$H06_PYTHON" "${args[@]}"
fi
exec uv run --frozen python "${args[@]}"
