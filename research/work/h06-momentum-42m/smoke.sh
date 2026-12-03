#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
parent=${1:?R4 step-100 checkpoint from RES-0360}
out=${2:?new raw output directory}
project_python=${PHYSOPT_PYTHON:-/home/yu/workspace/llm-opt/.venv/bin/python}
[[ -z $(git status --porcelain) ]] || { echo "smoke requires a clean checkout" >&2; exit 2; }
export CUDA_VISIBLE_DEVICES=${L4_DEVICE:-0} PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir "$out"
exec /usr/bin/time -o "$out/process.txt" -f 'wall_s=%e user_s=%U sys_s=%S peak_rss_kib=%M exit=%x' \
    timeout --signal=TERM --kill-after=5s 294s \
    "$project_python" -B -m physopt.experiments.h06_momentum_42m \
    --mode smoke-l4 --steps 1 --parent "$parent" --out "$out/raw" > "$out/driver.log" 2>&1
