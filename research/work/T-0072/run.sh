#!/usr/bin/env bash
set -eu
family=${1:?supply family}
out=${2:?supply new output directory}
core=${3:?supply available logical CPU}
limit=6300
if [[ $family == no_noise ]]; then limit=180; fi
parent=/home/yu/workspace/llm-opt-runs/tmp
mkdir -p "$parent"
export TMPDIR
TMPDIR=$(mktemp -d "$parent/T-0072-run.XXXXXXXX")
trap 'rm -rf -- "$TMPDIR"' EXIT
export TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src CUDA_VISIBLE_DEVICES=
mkdir -p "$TORCHINDUCTOR_CACHE_DIR"
timeout "$limit" taskset -c "$core" /home/yu/workspace/llm-opt/.venv/bin/python -B -m physopt.experiments.n1_valley.heldout_curve "$family" "$out"
