#!/usr/bin/env bash
# Run from the sealed checkout, supplying the absolute output JSON path.
set -eu
output=${1:?usage: bash research/work/T-0059/run.sh OUTPUT.json}
parent=/home/yu/workspace/llm-opt-runs/tmp
mkdir -p "$parent"
export TMPDIR
TMPDIR=$(mktemp -d "$parent/T-0059-run.XXXXXXXX")
trap 'rm -rf -- "$TMPDIR"' EXIT
export TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src
mkdir -p "$TORCHINDUCTOR_CACHE_DIR"
timeout 180 /home/yu/workspace/llm-opt/.venv/bin/python -B -m physopt.experiments.n1_scalar grid \
    --points-per-sd 16 --tol 2e-10 --max-iterations 50000 --sample-pairs 2048 --sample-seed 59 --out "$output"
