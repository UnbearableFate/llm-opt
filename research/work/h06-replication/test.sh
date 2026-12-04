#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export CUDA_VISIBLE_DEVICES= PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
unset PYTEST_ADDOPTS PYTEST_PLUGINS
bash -n research/work/h06-replication/stage_a.pbs
root=$(git rev-parse --path-format=absolute --git-common-dir)
python=${H06_PYTHON:-"${root%/.git}/.venv/bin/python"}
args=(-B -m pytest -q -p no:cacheprovider research/work/h06-replication/test_stage_a.py)
if [[ -x "$python" ]]; then
    "$python" "${args[@]}"
else
    uv run --frozen python "${args[@]}"
fi
bash research/work/h06-rebuild/test.sh
