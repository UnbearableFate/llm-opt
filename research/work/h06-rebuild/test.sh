#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export CUDA_VISIBLE_DEVICES= PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
unset PYTEST_ADDOPTS PYTEST_PLUGINS
bash -n research/work/h06-rebuild/rebuild.pbs
args=(-B -m pytest -q -p no:cacheprovider research/work/h06-rebuild/test_moments.py research/work/h06-rebuild/test_scores.py
      research/work/h06-persistence/test_contract.py research/work/T-0093/test_design.py tests/h06_p1)
root=$(git rev-parse --path-format=absolute --git-common-dir)
python=${H06_PYTHON:-"${root%/.git}/.venv/bin/python"}
if [[ -x "$python" ]]; then
    exec "$python" "${args[@]}"
fi
exec uv run --frozen python "${args[@]}"
