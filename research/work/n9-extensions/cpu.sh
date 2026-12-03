#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

scratch_root=/home/yu/workspace/llm-opt-runs/tmp
project_python=/home/yu/workspace/llm-opt/.venv/bin/python
mkdir -p "$scratch_root"
scratch=$(mktemp -d "$scratch_root/T-0082.XXXXXXXX")
trap '"$project_python" -B -c "import shutil, sys; shutil.rmtree(sys.argv[1])" "$scratch"' EXIT
export TMPDIR="$scratch" TORCHINDUCTOR_CACHE_DIR="$scratch/inductor"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR"
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
unset PYTEST_ADDOPTS PYTEST_PLUGINS

mode=$1
shift
case "$mode" in
    test)
        limit=1800
        command=(-m pytest -q -ra -p no:cacheprovider --basetemp "$scratch/pytest" tests/n9_extensions)
        ;;
    timing)
        limit=300
        command=(-m physopt.experiments.n9_extensions timing "$@")
        ;;
    river|sharpness|adam|shape)
        limit=1800
        command=(-m physopt.experiments.n9_extensions "$mode" "$@")
        ;;
    *)
        printf 'Unknown mode %s\n' "$mode" >&2
        exit 2
        ;;
esac
core=$("$project_python" -B -c 'import os; print(min(os.sched_getaffinity(0)))')
timeout --signal=KILL "$limit" /usr/bin/time -f 'wall_s=%e cpu_user_s=%U cpu_sys_s=%S peak_rss_KiB=%M' \
    taskset -c "$core" "$project_python" -B "${command[@]}"
